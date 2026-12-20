// Runtime LoRA / low-rank skill adapter loader and HIP kernels for gfx906-quartz.
// Loads standard llama.cpp LoRA GGUF files (<tensor>.lora_a [K, R], <tensor>.lora_b [R, N],
// adapter.lora.alpha) with TP column/row slicing and zero-extra-AllReduce execution in both
// prefill and HIP-graph decode/verify. Inspired by Llaminar/chord (dolalin) skill adapters.
#pragma once

#include "gguf.h"
#include "mem.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace qz_lora {

static constexpr int MAX_RANK = 128;

enum slice_mode {
    SLICE_NONE = 0,   // replicated on all cards: full A[R, K], full B[N, R]
    SLICE_COL  = 1,   // output-row sharded: full A[R, K], B[off..off+N_loc, R]
    SLICE_ROW  = 2,   // input-col sharded: A[R, off..off+K_loc], full B[N, R] (linear sum merges in existing AR!)
};

__device__ __forceinline__ float wsum64(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}

// Stage 1 (FP32 input): h[m, R] = x[m, K] @ A[R, K]^T
__global__ void __launch_bounds__(256) k_qz_lora_a_f32(
        const float * __restrict__ x,
        const __half * __restrict__ A,
        float * __restrict__ h,
        int K, int R, int m) {
    __shared__ float sm[4];
    const int r = blockIdx.x, row = blockIdx.y;
    if (r >= R || row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float * xr = x + (size_t) row * K;
    const __half * ar = A + (size_t) r * K;
    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) acc += xr[k] * __half2float(ar[k]);
    acc = wsum64(acc);
    if (lane == 0) sm[wave] = acc;
    __syncthreads();
    if (tid == 0) h[(size_t) row * R + r] = sm[0] + sm[1] + sm[2] + sm[3];
}

// Stage 1 (Q8_0 32-elem block input): h[m, R] = dequant(aq, as)[m, K_off..K_off+K) @ A[R, K]^T
__global__ void __launch_bounds__(256) k_qz_lora_a_q8(
        const int8_t * __restrict__ aq,
        const float * __restrict__ as,
        const __half * __restrict__ A,
        float * __restrict__ h,
        int K, int R, int m, int K_stride = 0, int K_off = 0) {
    __shared__ float sm[4];
    const int r = blockIdx.x, row = blockIdx.y;
    if (r >= R || row >= m) return;
    const int ks = K_stride > 0 ? K_stride : K;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int8_t * qrow = aq + (size_t) row * ks + K_off;
    const float * srow = as + (size_t) row * (ks >> 5) + (K_off >> 5);
    const __half * ar = A + (size_t) r * K;
    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) {
        acc += ((float) qrow[k] * srow[k >> 5]) * __half2float(ar[k]);
    }
    acc = wsum64(acc);
    if (lane == 0) sm[wave] = acc;
    __syncthreads();
    if (tid == 0) h[(size_t) row * R + r] = sm[0] + sm[1] + sm[2] + sm[3];
}

// Stage 2: y[m, N] += scale * h[m, R] @ B[N, R]^T
__global__ void __launch_bounds__(256) k_qz_lora_b_add(
        const float * __restrict__ h,
        const __half * __restrict__ B,
        float * __restrict__ y,
        int R, int N, int m, float scale) {
    __shared__ float sh[MAX_RANK];
    const int row = blockIdx.y;
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (row >= m) return;
    const float * hr = h + (size_t) row * R;
    for (int r = threadIdx.x; r < R; r += 256) sh[r] = hr[r];
    __syncthreads();
    if (n >= N) return;
    const __half * br = B + (size_t) n * R;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) acc += sh[r] * __half2float(br[r]);
    y[(size_t) row * N + n] += scale * acc;
}

struct lora_pair {
    __half * A = nullptr;   // [R, K_loc] on GPU
    __half * B = nullptr;   // [N_loc, R] on GPU
    int K = 0, N = 0, R = 0;
    float scale = 0.0f;

    explicit operator bool() const { return A != nullptr && B != nullptr && R > 0 && scale != 0.0f; }

    void apply_f32(const float * x, float * y, float * scratch_h, int m, hipStream_t st) const {
        if (!*this || m <= 0) return;
        k_qz_lora_a_f32<<<dim3(R, m), 256, 0, st>>>(x, A, scratch_h, K, R, m);
        k_qz_lora_b_add<<<dim3((N + 255) / 256, m), 256, 0, st>>>(scratch_h, B, y, R, N, m, scale);
    }

    void apply_q8(const int8_t * aq, const float * as, float * y, float * scratch_h, int m, hipStream_t st,
                  int K_stride = 0, int K_off = 0) const {
        if (!*this || m <= 0) return;
        k_qz_lora_a_q8<<<dim3(R, m), 256, 0, st>>>(aq, as, A, scratch_h, K, R, m, K_stride, K_off);
        k_qz_lora_b_add<<<dim3((N + 255) / 256, m), 256, 0, st>>>(scratch_h, B, y, R, N, m, scale);
    }
};

// Host-side parsed LoRA GGUF file (opened once, then sliced & uploaded to each TP card).
struct lora_file {
    qz_gguf g;
    std::string path_str;
    FILE * fp = nullptr;
    float alpha = 0.0f;   // 0 means use rank (alpha / r = 1.0)
    float user_scale = 1.0f;
    mutable int n_errors = 0;
    std::unordered_map<std::string, int64_t> a_idx, b_idx;

    ~lora_file() { if (fp) { fclose(fp); fp = nullptr; } }

    bool open(const char * path, float scale) {
        if (!path || !g.open(path)) {
            fprintf(stderr, "quartz_lora: cannot open %s\n", path ? path : "(null)");
            return false;
        }
        fp = fopen(path, "rb");
        if (!fp) {
            fprintf(stderr, "quartz_lora: cannot open %s for tensor read\n", path);
            return false;
        }
        path_str = path;
        user_scale = scale;
        n_errors = 0;
        alpha = g.f32("adapter.lora.alpha", 0.0f);
        const int64_t nt = gguf_get_n_tensors(g.ctx);
        for (int64_t i = 0; i < nt; ++i) {
            const std::string nm = gguf_get_tensor_name(g.ctx, i);
            const size_t n = nm.size();
            if (n > 7 && nm.compare(n - 7, 7, ".lora_a") == 0) {
                a_idx[nm.substr(0, n - 7)] = i;
            } else if (n > 7 && nm.compare(n - 7, 7, ".lora_b") == 0) {
                b_idx[nm.substr(0, n - 7)] = i;
            }
        }
        if (a_idx.empty()) {
            fprintf(stderr, "quartz_lora: no .lora_a tensors found in %s\n", path);
            return false;
        }
        return true;
    }

    bool read_as_f16(int64_t ti, std::vector<__half> & out) const {
        if (!fp) return false;
        const int64_t * ne = gguf_get_tensor_ne(g.ctx, ti);
        const ggml_type type = gguf_get_tensor_type(g.ctx, ti);
        const size_t nel = (size_t) ne[0] * (size_t) (ne[1] > 0 ? ne[1] : 1);
        out.resize(nel);
        const uint64_t off = gguf_get_data_offset(g.ctx) + gguf_get_tensor_offset(g.ctx, ti);
        if (fseeko(fp, (off_t) off, SEEK_SET) != 0) return false;
        bool ok = false;
        if (type == GGML_TYPE_F16) {
            ok = (fread(out.data(), sizeof(__half), nel, fp) == nel);
        } else if (type == GGML_TYPE_F32) {
            std::vector<float> tmp(nel);
            ok = (fread(tmp.data(), sizeof(float), nel, fp) == nel);
            if (ok) for (size_t i = 0; i < nel; ++i) out[i] = __float2half(tmp[i]);
        } else if (type == GGML_TYPE_BF16) {
            std::vector<uint16_t> tmp(nel);
            ok = (fread(tmp.data(), sizeof(uint16_t), nel, fp) == nel);
            if (ok) {
                for (size_t i = 0; i < nel; ++i) {
                    uint32_t u = (uint32_t) tmp[i] << 16;
                    float f; memcpy(&f, &u, 4);
                    out[i] = __float2half(f);
                }
            }
        } else {
            fprintf(stderr, "quartz_lora: unsupported tensor dtype %d for %s (expected F16/F32/BF16)\n",
                    (int) type, gguf_get_tensor_name(g.ctx, ti));
            return false;
        }
        return ok;
    }

    // Load and slice <base_name>.lora_a / .lora_b onto current HIP device.
    // Returns true if tensor pair existed and loaded cleanly; false if absent (or error if dims mismatch).
    bool load_pair(const std::string & base_name, slice_mode mode, int off, int loc_dim,
                   int expect_K_loc, int expect_N_loc, lora_pair & dst, std::vector<void *> & allocs) const {
        auto ia = a_idx.find(base_name);
        auto ib = b_idx.find(base_name);
        if (ia == a_idx.end() || ib == b_idx.end()) return false;
        const int64_t * nea = gguf_get_tensor_ne(g.ctx, ia->second);
        const int64_t * neb = gguf_get_tensor_ne(g.ctx, ib->second);
        const int K_full = (int) nea[0], R = (int) nea[1];
        const int R_b = (int) neb[0], N_full = (int) neb[1];
        if (R <= 0 || R > MAX_RANK || R != R_b) {
            fprintf(stderr, "quartz_lora: bad rank for %s (R=%d, R_b=%d, max=%d)\n", base_name.c_str(), R, R_b, MAX_RANK);
            ++n_errors;
            return false;
        }
        const int K_loc = (mode == SLICE_ROW) ? loc_dim : K_full;
        const int N_loc = (mode == SLICE_COL) ? loc_dim : N_full;
        if (K_loc != expect_K_loc || N_loc != expect_N_loc) {
            fprintf(stderr, "quartz_lora: shape mismatch for %s (got %dx%d, expected %dx%d)\n",
                    base_name.c_str(), K_loc, N_loc, expect_K_loc, expect_N_loc);
            ++n_errors;
            return false;
        }
        std::vector<__half> a_full, b_full;
        if (!read_as_f16(ia->second, a_full) || !read_as_f16(ib->second, b_full)) {
            ++n_errors;
            return false;
        }

        std::vector<__half> a_loc((size_t) R * K_loc);
        if (mode == SLICE_ROW) {
            for (int r = 0; r < R; ++r)
                memcpy(&a_loc[(size_t) r * K_loc], &a_full[(size_t) r * K_full + off], (size_t) K_loc * sizeof(__half));
        } else {
            a_loc = std::move(a_full);
        }

        std::vector<__half> b_loc((size_t) N_loc * R);
        if (mode == SLICE_COL) {
            memcpy(b_loc.data(), &b_full[(size_t) off * R], (size_t) N_loc * R * sizeof(__half));
        } else {
            b_loc = std::move(b_full);
        }

        __half * dA = nullptr, * dB = nullptr;
        {
            qz_mem_scope mem("lora");
            if (qz_dmalloc(&dA, a_loc.size() * sizeof(__half), "lora_a") != hipSuccess ||
                qz_dmalloc(&dB, b_loc.size() * sizeof(__half), "lora_b") != hipSuccess) {
                if (dA) (void) qz_dfree(dA);
                if (dB) (void) qz_dfree(dB);
                ++n_errors;
                return false;
            }
        }
        if (hipMemcpy(dA, a_loc.data(), a_loc.size() * sizeof(__half), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dB, b_loc.data(), b_loc.size() * sizeof(__half), hipMemcpyHostToDevice) != hipSuccess) {
            (void) qz_dfree(dA); (void) qz_dfree(dB);
            ++n_errors;
            return false;
        }
        allocs.push_back(dA);
        allocs.push_back(dB);
        dst.A = dA; dst.B = dB; dst.K = K_loc; dst.N = N_loc; dst.R = R;
        const float eff_alpha = (alpha > 0.0f) ? alpha : (float) R;
        dst.scale = user_scale * (eff_alpha / (float) R);
        return true;
    }
};

}   // namespace qz_lora
