#!/usr/bin/env python3
# Numeric check of the GatedResidual equations in PLAN_QWEN4.md §3a against a
# straightforward f64 reference, before they go into engine kernels.
#   mix:     t = silu(W_down·norm(R)/hc); g = sigmoid(W_up·t);
#            y = mean_over_hc(g * norm(R))
#   combine: q = 2*sigmoid(W_inject·norm(R)/hc); R' = R + q ⊗ y
# norm is RMSNorm over each stream (eps 1e-6) times a per-stream weight [hc][hs]: the GGUF
# stores the Gemma gamma already folded to (1 + w), so the engine multiplies by it as is
# (llama.cpp build_hc_mix). The real-weight check against llama.cpp is qwen4_ref/check.py gr.
# The C++ side runs the same math in f32 with engine-style loops; both must agree.
import math, random, struct, subprocess, sys, os

HC, HS, R = 4, 2048, 256          # hc_count, hidden, hc_lowrank (Qwen4-35B-A3B)
EPS = 1e-6
random.seed(42)

def silu(x):  return x / (1.0 + math.exp(-x)) if x > -50 else 0.0
def sigmoid(x): return 1.0 / (1.0 + math.exp(-x)) if x > -50 else 0.0

def norm(R, w):                    # R [hc][hs] -> [hc][hs], w [hc*hs] per stream, folded
    out = []
    for h in range(HC):
        ss = sum(x * x for x in R[h]) / HS
        inv = 1.0 / math.sqrt(ss + EPS)
        out.append([R[h][i] * inv * w[h * HS + i] for i in range(HS)])
    return out

def mix(R, w_norm, wd, wu):
    hn = norm(R, w_norm)
    # W_down is [R][HC*HS] row-major: t[r] = silu(sum_j wd[r][j]·hn[j] / hc)
    t = []
    for r in range(R_):
        acc = 0.0
        for h in range(HC):
            base = r * (HC * HS) + h * HS
            for i in range(HS):
                acc += wd[base + i] * hn[h][i]
        t.append(silu(acc / HC))
    g = []
    for h in range(HC):
        for i in range(HS):
            acc = 0.0
            for r in range(R_):
                acc += wu[(h * HS + i) * R_ + r] * t[r]
            g.append(sigmoid(acc))
    y = [0.0] * HS
    for h in range(HC):
        for i in range(HS):
            y[i] += g[h * HS + i] * hn[h][i] / HC   # mean over streams
    return y

def combine(y, R, w_norm, wi):
    hn = norm(R, w_norm)
    q = []
    for h in range(HC):
        acc = 0.0
        base = h * (HC * HS)         # W_inject [hc][hc*hs]
        for h2 in range(HC):
            for i in range(HS):
                acc += wi[base + h2 * HS + i] * hn[h2][i]
        q.append(2.0 * sigmoid(acc / HC))
    return [[R[h][i] + q[h] * y[i] for i in range(HS)] for h in range(HC)]

# random weights and state, modest scale to keep the O(HC*HS*R) python loops sane
R_ = 32                            # reduced low rank for the f64 reference
scale = 0.02
w_norm = [random.uniform(0.5, 1.5) for _ in range(HC * HS)]
wd  = [random.uniform(-scale, scale) for _ in range(R_ * HC * HS)]
wu  = [random.uniform(-scale, scale) for _ in range(HC * HS * R_)]
wi  = [random.uniform(-scale, scale) for _ in range(HC * HC * HS)]
Rst = [[random.uniform(-1, 1) for _ in range(HS)] for h in range(HC)]

y_ref = mix(Rst, w_norm, wd, wu)
R_new = combine(y_ref, Rst, w_norm, wi)

# ---- shared inputs: python generates, C++ reads the same floats ----
import struct as _st
with open("/tmp/qwen4_gr_in.f32", "wb") as f:
    for arr in (w_norm, wd, wu, wi, [v for h in range(HC) for v in Rst[h]]):
        f.write(b"".join(_st.pack("<f", x) for x in arr))

# ---- C++ side: the same equations, f32, engine-style flat loops ----
cpp = r'''
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>
static float silu(float x){ return x / (1.f + std::exp(-x)); }
static float sigmoid(float x){ return 1.f / (1.f + std::exp(-x)); }
int main(){
    const int HC = 4, HS = 2048, R = 32; const float EPS = 1e-6f;
    FILE * in = fopen("/tmp/qwen4_gr_in.f32", "rb");
    if (!in) { printf("no input\n"); return 1; }
    std::vector<float> w_norm((size_t)HC*HS), wd((size_t)R*HC*HS), wu((size_t)HC*HS*R), wi((size_t)HC*HC*HS), Rst((size_t)HC*HS);
    auto rd = [&](std::vector<float> & v){ return fread(v.data(), 4, v.size(), in) == v.size(); };
    if (!rd(w_norm) || !rd(wd) || !rd(wu) || !rd(wi) || !rd(Rst)) { printf("short input\n"); return 1; }
    fclose(in);
    std::vector<float> hn((size_t)HC*HS), t(R), g((size_t)HC*HS), y(HS);
    // RMS norm per stream, per-stream folded weight
    for (int h = 0; h < HC; h++) {
        float ss = 0.f;
        for (int i = 0; i < HS; i++) { const float v = Rst[h*HS+i]; ss += v*v; }
        const float inv = 1.f / std::sqrt(ss / HS + EPS);
        for (int i = 0; i < HS; i++) hn[h*HS+i] = Rst[h*HS+i] * inv * w_norm[h*HS+i];
    }
    // mix: down (row-major [R][HC*HS]), silu(/hc), up ([HC*HS][R]), sigmoid, mean over hc
    for (int r = 0; r < R; r++) {
        float acc = 0.f;
        for (size_t j = 0; j < (size_t)HC*HS; j++) acc += wd[(size_t)r*HC*HS + j] * hn[j];
        t[r] = silu(acc / HC);
    }
    for (size_t j = 0; j < (size_t)HC*HS; j++) {
        float acc = 0.f;
        for (int r = 0; r < R; r++) acc += wu[j*R + r] * t[r];
        g[j] = sigmoid(acc);
    }
    for (int i = 0; i < HS; i++) { float acc = 0.f; for (int h = 0; h < HC; h++) acc += g[h*HS+i] * hn[h*HS+i]; y[i] = acc / HC; }
    // combine: q = 2*sigmoid(W_inject[h]·hn / hc), R' = R + q ⊗ y
    std::vector<float> Rnew((size_t)HC*HS);
    for (int h = 0; h < HC; h++) {
        float acc = 0.f;
        for (size_t j = 0; j < (size_t)HC*HS; j++) acc += wi[(size_t)h*HC*HS + j] * hn[j];
        const float q = 2.f * sigmoid(acc / HC);
        for (int i = 0; i < HS; i++) Rnew[h*HS+i] = Rst[h*HS+i] + q * y[i];
    }
    for (int i = 0; i < HS; i++) printf("%.6f\n", y[i]);
    for (size_t j = 0; j < (size_t)HC*HS; j++) printf("%.6f\n", Rnew[j]);
    return 0;
}
'''
open("/tmp/qwen4_gr.cpp", "w").write(cpp)
subprocess.run(["g++", "-O2", "-o", "/tmp/qwen4_gr", "/tmp/qwen4_gr.cpp"], check=True)
out = subprocess.run(["/tmp/qwen4_gr"], capture_output=True, text=True, check=True).stdout.split()
y_cpp  = [float(x) for x in out[:HS]]
R_cpp  = [float(x) for x in out[HS:]]

def maxdiff(a, b):
    return max(abs(x - z) for x, z in zip(a, b))

R_new_flat = [v for h in range(HC) for v in R_new[h]]
dy, dr = maxdiff(y_ref, y_cpp), maxdiff(R_new_flat, R_cpp)
print(f"mix    max|f64 - f32| = {dy:.3e}")
print(f"combine max|f64 - f32| = {dr:.3e}")
ok = dy < 5e-3 and dr < 5e-3
print("GR equations:", "MATCH" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
