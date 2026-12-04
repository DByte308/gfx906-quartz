// M2b: the qwen4exp decode as one persistent launch per card per token
// (PLAN_QWEN4_ENGINE.md §5). Same operations, order and Q8 rounding as the bring-up
// engine (qwen4_ref_kernels.h), folded into phases separated by grid barriers:
//   - everything replicated and small (stream norms, the activation's Q8 rounding, the
//     top-8, the PLE gates) is recomputed by every block into its own LDS, so it costs
//     no barrier;
//   - the GEMVs spread their rows over every wave of the grid (8 rows per wave at K = 256);
//   - a block's partial output (the TP2 slices) is pushed into the peer's inbox as it is
//     made, then one system-scope flag per exchange, and the sum is taken in card order
//     (the protocol of kernels/xchg.h, on qz_xbufs).
// One block per CU (grid = CU count, 512 threads), all resident. Included inside namespace
// q40 after qwen4_ref_kernels.h.
#pragma once

constexpr int CY_T = 512, CY_W = CY_T / 64;
constexpr int CY_SC = QR_MAXCTX;              // attention scores in LDS
constexpr int CY_ACT = NE_USED * FFE / 2 + FFS / 2;   // the experts' then the shared expert's activations

struct q4c_layer {
    const float * hc_norm[2];
    qw hc_di[2], hc_up[2];
    qw qkvz, ba, ssm_out;
    const float * conv, * dt, * a, * ssm_norm;
    float * gdn_hist, * gdn_state;
    qw wq, wk, wv, wo;
    const float * qn, * kn;
    float * kc, * vc;
    const float * router, * sgw;
    qw ge, ue, de, gs, us, ds;
    int recr;
};

// per-token debug copies, the tensors M2a dumps (check.py cmp)
struct q4c_dbg {
    float * blk;      // [NL][2][D]: the attention / GDN block output, then the FFN's
    float * comb;     // [NL][2][HCD]: R after each combine
    int * ids;        // [NL][NE_USED]
    float * head;     // [D]: the head mixer's output (result_norm)
    float * mix;      // [NL][2][D]: each mixer's output
};

struct q4c_args {
    q4c_layer L[NL];
    // PLE
    qw ple_key, ple_value;
    const float * pnk, * pnq, * pnc;
    const __half * pconv;
    float * ple_hist;
    const int8_t * ple_v; const __half * ple_s; int64_t ple_ld;
    const int8_t * emb_v; const __half * emb_s; int64_t emb_ld;
    // head
    qw out_w, head_down, head_up;
    const float * head_norm;
    int nvl;
    // work
    float * R, * li, * inj, * gate, * y, * conv, * fo, * qg, * kr, * vr, * ao, * part;
    float * logits_r, * g, * u, * yd, * sg, * emb, * key, * val, * logits;
    float * best_v; int * best_i;     // [grid] per block, then [0] the card's
    // exchange
    float * xin_mine, * xin_px;
    unsigned int * xflag_mine, * xflag_px, * xseq;
    int * xerr;
    int card;
    float eps, rope_base, escale;
    q4c_dbg dbg;
};

struct q4c_rows { int r[PLE_HEADS]; };

__device__ __forceinline__ float cy_bsum(float x, float * red) {
    __syncthreads();
    x = qr_wsum(x);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = x;
    __syncthreads();
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < CY_W; i++) s += red[i];
    return s;
}
__device__ __forceinline__ float cy_bmax(float x, float * red) {
    __syncthreads();
    x = qr_wmax(x);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = x;
    __syncthreads();
    float s = -INFINITY;
    #pragma unroll
    for (int i = 0; i < CY_W; i++) s = fmaxf(s, red[i]);
    return s;
}

// the activation f(0 .. n-1) rounded to Q8 blocks of 32 into LDS (as qr_quant)
template <class F> __device__ __forceinline__ void cy_quant(int n, int8_t * aq, float * as, F f) {
    __syncthreads();
    for (int base = 0; base < n; base += CY_T) {
        const int i = base + threadIdx.x;
        const float x = i < n ? f(i) : 0.f;
        float am = fabsf(x);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
        const float d = am / 127.f;
        if (i < n) {
            aq[i] = (int8_t) qz_q8_code_div(x, am, d);
            if ((threadIdx.x & 31) == 0) as[i / 32] = qz_q8_scale(d);
        }
    }
    __syncthreads();
}

// rows [0, n) of W against the LDS activation, over every wave of the grid: map(r) gives
// the weight row and the activation offset, out(r, v) takes the result (in one lane)
template <class MAP, class OUT> __device__ __forceinline__ void cy_gemv(const qw & W, int n, const int8_t * aq, const float * as,
                                                                       MAP map, OUT out) {
    const int nu = W.K / 32, lpr = nu < 64 ? nu : 64, rpw = 64 / lpr;
    const int lane = threadIdx.x & 63, sub = lane / lpr, li = lane % lpr;
    const int gw = blockIdx.x * CY_W + (threadIdx.x >> 6), nw = gridDim.x * CY_W;
    for (int r0 = gw * rpw; r0 < n; r0 += nw * rpw) {
        const int r = r0 + sub;
        float acc = 0.f;
        if (r < n) {
            int64_t prow; int aoff;
            map(r, prow, aoff);
            const int8_t * w = W.v + prow * W.ldv;
            const __half * ws = W.s + prow * nu;
            for (int u = li; u < nu; u += lpr) {
                const uint4 w0 = *(const uint4 *) (w + u * 32), w1 = *(const uint4 *) (w + u * 32 + 16);
                const uint4 a0 = *(const uint4 *) (aq + aoff + u * 32), a1 = *(const uint4 *) (aq + aoff + u * 32 + 16);
                int d = 0;
                DOT4(d, w0.x, a0.x); DOT4(d, w0.y, a0.y); DOT4(d, w0.z, a0.z); DOT4(d, w0.w, a0.w);
                DOT4(d, w1.x, a1.x); DOT4(d, w1.y, a1.y); DOT4(d, w1.z, a1.z); DOT4(d, w1.w, a1.w);
                acc += (float) d * __half2float(ws[u]) * as[aoff / 32 + u];
            }
        }
        for (int o = lpr / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 64);
        if (r < n && li == 0) out(r, acc);
    }
}
#define CY_ID [](int r, int64_t & p, int & a) { p = r; a = 0; }

// one thread's slice of a D-wide vector: global thread index
__device__ __forceinline__ int cy_gt() { return blockIdx.x * CY_T + threadIdx.x; }

__device__ __forceinline__ void cy_wait_flag(const q4c_args & A, unsigned int xs) {
    const long long t0 = clock64();
    for (;;) {
        const unsigned int v = __hip_atomic_load(A.xflag_mine, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int) (v - xs) >= 0) return;
        if (__hip_atomic_load(&A.xerr[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
        if (clock64() - t0 > QZ_XSPIN) {
            if (atomicCAS(&A.xerr[1], 0, 1) == 0) { A.xerr[2] = 1; A.xerr[3] = (int) xs; A.xerr[4] = (int) v; }
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

__global__ void __launch_bounds__(CY_T) q4_cycle(qz_barrier_state * bst, const q4c_args * Ap, int tok, int pos, q4c_rows rows, int dbg) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[HCD > CY_ACT ? HCD : CY_ACT];
    __shared__ float s_as[HCD / 32];
    __shared__ float s_mix[D];
    __shared__ float s_red[CY_W];
    __shared__ float s_inv[HC], s_g[HC];
    __shared__ float s_p[NE], s_lp[NE_USED], s_wts[NE_USED];
    __shared__ int s_ids[NE_USED];
    __shared__ float s_sc[CY_SC];
    __shared__ float s_x[HD], s_q[SS], s_k[SS];
    const q4c_args & A = *Ap;
    const int tid = threadIdx.x, nb = gridDim.x, wave = tid >> 6, lane = tid & 63;
    int kb = 0;
    auto bar = [&]() { qz_grid_barrier(bst, ++kb); };
    unsigned int xs = *(volatile unsigned int *) A.xseq;
    const float eps = A.eps;

    // the token's embedding into the 4 streams
    for (int i = cy_gt(); i < D; i += nb * CY_T) {
        const float v = (float) A.emb_v[(int64_t) tok * A.emb_ld + i] * __half2float(A.emb_s[(int64_t) tok * (D / 32) + i / 32]);
        #pragma unroll
        for (int s = 0; s < HC; s++) A.R[s * D + i] = v;
    }
    bar();

    // ---- GatedResidual mix, phases 1 and 2. Leaves s_inv (the stream norms) for mix3.
    auto mix12 = [&](const float * nw, const qw & di, const qw & up, bool has_inj) {
        float ss[HC];
        #pragma unroll
        for (int s = 0; s < HC; s++) {
            float a = 0.f;
            for (int i = tid; i < D; i += CY_T) { const float x = A.R[s * D + i]; a += x * x; }
            ss[s] = cy_bsum(a, s_red);
        }
        if (tid < HC) s_inv[tid] = 1.f / sqrtf(ss[tid] / D + eps);
        __syncthreads();
        cy_quant(HCD, s_aq, s_as, [&](int i) { return A.R[i] * s_inv[i / D] * nw[i]; });
        cy_gemv(di, di.N, s_aq, s_as, CY_ID, [&](int r, float v) { A.li[r] = v; });
        bar();
        cy_quant(HCR, s_aq, s_as, [&](int i) { return qr_silu(A.li[i] * (1.f / HC)); });
        if (has_inj && blockIdx.x == 0 && tid < HC) A.inj[tid] = A.li[HCR + tid] * (1.f / HC);
        cy_gemv(up, HCD, s_aq, s_as, CY_ID, [&](int r, float v) { A.gate[r] = v; });
        bar();
    };
    // phase 3, in every block: mixed into s_mix and its Q8 rounding into s_aq
    auto mix3 = [&](const float * nw) {
        for (int d = tid; d < D; d += CY_T) {
            float s = 0.f;
            #pragma unroll
            for (int c = 0; c < HC; c++) s += (A.R[c * D + d] * s_inv[c] * nw[c * D + d]) * qr_sigm(A.gate[c * D + d]);
            s_mix[d] = s * (1.f / HC);
        }
        cy_quant(D, s_aq, s_as, [&](int i) { return s_mix[i]; });
    };
    auto dbg_mix = [&](int il, int slot) {
        if (dbg && blockIdx.x == 0) for (int i = tid; i < D; i += CY_T) A.dbg.mix[((size_t) il * 2 + slot) * D + i] = s_mix[i];
    };
    // the exchange after the partials were pushed (and a barrier): wait for the peer's flag,
    // sum in card order, combine into R. slot: debug block index (0 attention, 1 FFN)
    auto exch_sum = [&](int il, int slot) {
        __threadfence_system();
        bar();
        if (tid == 0) {
            if (blockIdx.x == 0) __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            cy_wait_flag(A, xs);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        const int d = cy_gt();
        if (d < D) {
            const float own = A.part[d];
            const float peer = __builtin_nontemporal_load(A.xin_mine + (size_t) (xs & 1) * D + d);
            const float v = A.card == 0 ? __fadd_rn(own, peer) : __fadd_rn(peer, own);
            #pragma unroll
            for (int s = 0; s < HC; s++) A.R[s * D + d] += 2.f * qr_sigm(A.inj[s]) * v;
            if (dbg) {
                A.dbg.blk[((size_t) il * 2 + slot) * D + d] = v;
                #pragma unroll
                for (int s = 0; s < HC; s++) A.dbg.comb[((size_t) il * 2 + slot) * HCD + s * D + d] = A.R[s * D + d];
            }
        }
        bar();
    };
    auto push = [&](int d, float v) {
        A.part[d] = v;
        A.xin_px[(size_t) (xs & 1) * D + d] = v;
    };

    for (int il = 0; il < NL; il++) {
        const q4c_layer & L = A.L[il];
        if (il == PLE_LAYER) {
            // E1: the 16 table rows
            if (blockIdx.x < PLE_HEADS && tid < PLE_DIM) {
                const int64_t r = rows.r[blockIdx.x];
                A.emb[blockIdx.x * PLE_DIM + tid] = (float) A.ple_v[r * A.ple_ld + tid] * __half2float(A.ple_s[r * (PLE_DIM / 32) + tid / 32]);
            }
            bar();
            // E2: key and value
            cy_quant(PLE_HEADS * PLE_DIM, s_aq, s_as, [&](int i) { return A.emb[i]; });
            cy_gemv(A.ple_key, HCD, s_aq, s_as, CY_ID, [&](int r, float v) { A.key[r] = v; });
            cy_gemv(A.ple_value, D, s_aq, s_as, CY_ID, [&](int r, float v) { A.val[r] = v; });
            bar();
            // E3: the 4 gates in every block, then each thread's channels: conv, R update
            {
                float vv = 0.f;
                for (int i = tid; i < D; i += CY_T) vv += A.val[i] * A.val[i];
                const float vss = cy_bsum(vv, s_red);
                #pragma unroll
                for (int s = 0; s < HC; s++) {
                    float a = 0.f, b = 0.f;
                    for (int i = tid; i < D; i += CY_T) { const float k = A.key[s * D + i], x = A.R[s * D + i]; a += k * k; b += x * x; }
                    a = cy_bsum(a, s_red); b = cy_bsum(b, s_red);
                    const float ik = 1.f / sqrtf(a / D + eps), iq = 1.f / sqrtf(b / D + eps);
                    float dt = 0.f;
                    for (int i = tid; i < D; i += CY_T)
                        dt += (A.key[s * D + i] * ik * A.pnk[s * D + i]) * (A.R[s * D + i] * iq * A.pnq[s * D + i]);
                    dt = cy_bsum(dt, s_red) * (1.f / sqrtf((float) D));
                    const float mag = sqrtf(fmaxf(fabsf(dt), 1e-6f));
                    const float g = qr_sigm(dt > 0.f ? mag : (dt < 0.f ? -mag : 0.f));
                    if (tid == 0) { s_g[s] = g; s_inv[s] = 1.f / sqrtf(g * g * vss / D + eps); }
                }
                bar();                     // every block read R for the gates before any writes it
                constexpr int DIL = NGRAM, HIST = 3 * DIL;
                for (int c = cy_gt(); c < HCD; c += nb * CY_T) {
                    const int s = c / D;
                    const float gated = A.val[c % D] * s_g[s];
                    const float xn = gated * s_inv[s] * A.pnc[c];
                    float o = __half2float(A.pconv[(size_t) c * 4 + 3]) * xn;
                    #pragma unroll
                    for (int k = 0; k < 3; k++) {
                        const int back = (3 - k) * DIL;
                        const float xh = pos >= back ? A.ple_hist[(size_t) ((pos - back) % HIST) * HCD + c] : 0.f;
                        o += __half2float(A.pconv[(size_t) c * 4 + k]) * xh;
                    }
                    A.ple_hist[(size_t) (pos % HIST) * HCD + c] = xn;
                    A.R[c] += gated + qr_silu(o);
                }
            }
            bar();
        }

        // ---- attention / GDN block
        mix12(L.hc_norm[0], L.hc_di[0], L.hc_up[0], true);
        mix3(L.hc_norm[0]);
        dbg_mix(il, 0);
        xs++;                              // this block's exchange: push() writes its parity
        if (L.recr) {
            constexpr int NQ = QR_CCHL + QR_HVL * SS;
            cy_gemv(L.qkvz, NQ, s_aq, s_as, CY_ID, [&](int r, float v) { A.y[r] = v; });
            cy_gemv(L.ba, 2 * QR_HVL, s_aq, s_as, CY_ID, [&](int r, float v) { A.y[NQ + r] = v; });
            bar();
            for (int c = cy_gt(); c < QR_CCHL; c += nb * CY_T) {
                float * h = L.gdn_hist;
                const float x = A.y[c], h0 = h[c], h1 = h[QR_CCHL + c], h2 = h[2 * QR_CCHL + c];
                const float * wc = L.conv + (size_t) c * 4;
                const float o = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x;
                h[c] = h1; h[QR_CCHL + c] = h2; h[2 * QR_CCHL + c] = x;
                A.conv[c] = qr_silu(o);
            }
            bar();
            for (int j = blockIdx.x; j < QR_HVL; j += nb) {
                const int kh = j % QR_HKL;
                const bool act = tid < SS;
                const float qv = act ? A.conv[kh * SS + tid] : 0.f, kv = act ? A.conv[QR_HKL * SS + kh * SS + tid] : 0.f;
                const float qn = cy_bsum(qv * qv, s_red), kn = cy_bsum(kv * kv, s_red);
                if (act) { s_q[tid] = qv / sqrtf(qn + eps); s_k[tid] = kv / sqrtf(kn + eps); }
                __syncthreads();
                float o = 0.f;
                if (act) {
                    const float v = A.conv[2 * QR_HKL * SS + j * SS + tid];
                    const float beta = qr_sigm(A.y[NQ + j]);
                    const float a = A.y[NQ + QR_HVL + j] + L.dt[j];
                    const float sp = a > 20.f ? a : log1pf(expf(a));
                    const float dec = expf(sp * L.a[j]);
                    float * M = L.gdn_state + (size_t) j * SS * SS + (size_t) tid * SS;
                    float sk = 0.f;
                    for (int i = 0; i < SS; i++) { M[i] *= dec; sk += M[i] * s_k[i]; }
                    const float dl = (v - sk) * beta;
                    for (int i = 0; i < SS; i++) { M[i] += s_k[i] * dl; o += M[i] * s_q[i]; }
                    o *= 1.f / sqrtf((float) SS);
                }
                const float ms = cy_bsum(o * o, s_red) / SS;
                if (act) A.fo[j * SS + tid] = o / sqrtf(ms + eps) * L.ssm_norm[tid] * qr_sigm(A.y[QR_CCHL + j * SS + tid]);
            }
            bar();
            cy_quant(QR_HVL * SS, s_aq, s_as, [&](int i) { return A.fo[i]; });
            cy_gemv(L.ssm_out, D, s_aq, s_as, CY_ID, [&](int r, float v) { push(r, v); });
        } else {
            cy_gemv(L.wq, QR_HQL * 2 * HD, s_aq, s_as, CY_ID, [&](int r, float v) { A.qg[r] = v; });
            cy_gemv(L.wk, HD, s_aq, s_as, CY_ID, [&](int r, float v) { A.kr[r] = v; });
            cy_gemv(L.wv, HD, s_aq, s_as, CY_ID, [&](int r, float v) { A.vr[r] = v; });
            bar();
            for (int h = blockIdx.x; h <= QR_HQL; h += nb) {
                const bool act = tid < HD;
                float * src = h < QR_HQL ? A.qg + (size_t) h * 2 * HD : nullptr;
                const float xv = act ? (h < QR_HQL ? src[tid] : A.kr[tid]) : 0.f;
                const float ms = cy_bsum(xv * xv, s_red) / HD;
                if (act) s_x[tid] = xv / sqrtf(ms + eps) * (h < QR_HQL ? L.qn[tid] : L.kn[tid]);
                __syncthreads();
                if (act) {
                    float o = s_x[tid];
                    if (tid < ROPE) {
                        const int i = tid % (ROPE / 2);
                        const float th = (float) pos * powf(A.rope_base, -2.f * i / ROPE);
                        const float c = cosf(th), sn = sinf(th);
                        o = tid < ROPE / 2 ? s_x[i] * c - s_x[i + ROPE / 2] * sn : s_x[i] * sn + s_x[i + ROPE / 2] * c;
                    }
                    if (h < QR_HQL) src[tid] = o;
                    else { L.kc[(size_t) pos * HD + tid] = o; L.vc[(size_t) pos * HD + tid] = A.vr[tid]; }
                }
                __syncthreads();
            }
            bar();
            for (int h = blockIdx.x; h < QR_HQL; h += nb) {
                const float * q = A.qg + (size_t) h * 2 * HD;
                const float scale = 1.f / sqrtf((float) HD);
                for (int p = wave; p <= pos; p += CY_W) {
                    float s = 0.f;
                    for (int i = lane; i < HD; i += 64) s += q[i] * L.kc[(size_t) p * HD + i];
                    s = qr_wsum(s);
                    if (lane == 0) s_sc[p] = s * scale;
                }
                __syncthreads();
                float m = -INFINITY;
                for (int p = tid; p <= pos; p += CY_T) m = fmaxf(m, s_sc[p]);
                m = cy_bmax(m, s_red);
                float sum = 0.f;
                for (int p = tid; p <= pos; p += CY_T) { const float e = expf(s_sc[p] - m); s_sc[p] = e; sum += e; }
                sum = cy_bsum(sum, s_red);
                if (tid < HD) {
                    float o = 0.f;
                    for (int p = 0; p <= pos; p++) o += s_sc[p] * L.vc[(size_t) p * HD + tid];
                    A.ao[h * HD + tid] = o / sum * qr_sigm(q[HD + tid]);
                }
                __syncthreads();
            }
            bar();
            cy_quant(QR_HQL * HD, s_aq, s_as, [&](int i) { return A.ao[i]; });
            cy_gemv(L.wo, D, s_aq, s_as, CY_ID, [&](int r, float v) { push(r, v); });
        }
        exch_sum(il, 0);

        // ---- MoE FFN
        mix12(L.hc_norm[1], L.hc_di[1], L.hc_up[1], true);
        mix3(L.hc_norm[1]);
        dbg_mix(il, 1);
        xs++;
        {
            constexpr int FL = FFE / 2, FSL = FFS / 2;
            // F1: router logits (f32), the shared expert's gate | up, its scalar gate
            {
                const int gw = blockIdx.x * CY_W + wave, nw = nb * CY_W;
                for (int r = gw; r < NE; r += nw) {
                    float acc = 0.f;
                    for (int k = lane; k < D; k += 64) acc += L.router[(size_t) r * D + k] * s_mix[k];
                    acc = qr_wsum(acc);
                    if (lane == 0) A.logits_r[r] = acc;
                }
            }
            cy_gemv(L.gs, FSL, s_aq, s_as, CY_ID, [&](int r, float v) { A.g[NE_USED * FL + r] = v; });
            cy_gemv(L.us, FSL, s_aq, s_as, CY_ID, [&](int r, float v) { A.u[NE_USED * FL + r] = v; });
            if (blockIdx.x == nb - 1) {
                float s = 0.f;
                for (int i = tid; i < D; i += CY_T) s += L.sgw[i] * s_mix[i];
                s = cy_bsum(s, s_red);
                if (tid == 0) A.sg[0] = qr_sigm(s);
            }
            bar();
            // F2: softmax top-8 in every block, the experts' gate | up
            {
                const float l = tid < NE ? A.logits_r[tid] : -INFINITY;
                const float m = cy_bmax(l, s_red);
                const float e = tid < NE ? expf(l - m) : 0.f;
                const float s = cy_bsum(e, s_red);
                if (tid < NE) s_p[tid] = e / s;
                __syncthreads();
                if (tid < NE) {
                    const float pt = s_p[tid];
                    int r = 0;
                    for (int j = 0; j < NE; j++) r += (s_p[j] > pt) | ((s_p[j] == pt) & (j < tid));
                    if (r < NE_USED) { s_ids[r] = tid; s_lp[r] = pt; }
                }
                __syncthreads();
                if (tid < NE_USED) {
                    float sum = 0.f;
                    for (int k = 0; k < NE_USED; k++) sum += s_lp[k];
                    s_wts[tid] = s_lp[tid] / sum * A.escale;
                }
                __syncthreads();
                if (dbg && blockIdx.x == 0 && tid < NE_USED) A.dbg.ids[il * NE_USED + tid] = s_ids[tid];
            }
            auto emap = [&](int r, int64_t & p, int & a) { p = (int64_t) s_ids[r / FL] * FL + r % FL; a = 0; };
            cy_gemv(L.ge, NE_USED * FL, s_aq, s_as, emap, [&](int r, float v) { A.g[r] = v; });
            cy_gemv(L.ue, NE_USED * FL, s_aq, s_as, emap, [&](int r, float v) { A.u[r] = v; });
            bar();
            // F3: the downs, experts then the shared one
            cy_quant(CY_ACT, s_aq, s_as, [&](int i) { return qr_silu(A.g[i]) * A.u[i]; });
            cy_gemv(L.de, NE_USED * D, s_aq, s_as, [&](int r, int64_t & p, int & a) { p = (int64_t) s_ids[r / D] * D + r % D; a = (r / D) * FL; },
                    [&](int r, float v) { A.yd[r] = v; });
            cy_gemv(L.ds, D, s_aq, s_as, [&](int r, int64_t & p, int & a) { p = r; a = NE_USED * FL; },
                    [&](int r, float v) { A.yd[(size_t) NE_USED * D + r] = v; });
            bar();
            // F4: the partial: weighted experts, then the gated shared expert
            const int d = cy_gt();
            if (d < D) {
                float s = 0.f;
                #pragma unroll
                for (int k = 0; k < NE_USED; k++) s += s_wts[k] * A.yd[(size_t) k * D + d];
                s += A.sg[0] * A.yd[(size_t) NE_USED * D + d];
                push(d, s);
            }
        }
        exch_sum(il, 1);
    }

    // ---- head: the mix-only mixer, the vocabulary rows, the argmax
    mix12(A.head_norm, A.head_down, A.head_up, false);
    mix3(A.head_norm);
    if (dbg && blockIdx.x == 0) for (int i = tid; i < D; i += CY_T) A.dbg.head[i] = s_mix[i];
    float bv = -INFINITY; int bi = 0x7fffffff;
    cy_gemv(A.out_w, A.nvl, s_aq, s_as, CY_ID, [&](int r, float v) {
        A.logits[r] = v;
        if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
    });
    // block argmax (ties to the lower id)
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_bv[CY_W]; __shared__ int s_bi[CY_W];
    if (lane == 0) { s_bv[wave] = bv; s_bi[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < CY_W; w++) if (s_bv[w] > s_bv[0] || (s_bv[w] == s_bv[0] && s_bi[w] < s_bi[0])) { s_bv[0] = s_bv[w]; s_bi[0] = s_bi[w]; }
        A.best_v[1 + blockIdx.x] = s_bv[0]; A.best_i[1 + blockIdx.x] = s_bi[0];
    }
    bar();
    if (blockIdx.x == 0 && tid == 0) {
        float v = A.best_v[1]; int i = A.best_i[1];
        for (int b = 2; b <= nb; b++) if (A.best_v[b] > v || (A.best_v[b] == v && A.best_i[b] < i)) { v = A.best_v[b]; i = A.best_i[b]; }
        A.best_v[0] = v; A.best_i[0] = i + A.card * A.nvl;
        *(volatile unsigned int *) A.xseq = xs;
    }
}

// ---- host: the bring-up engine's weights and state, one cycle launch per card per token
struct q4c_card {
    q4c_args h{};
    q4c_args * d = nullptr;
    qz_barrier_state * bst = nullptr;
    int ncu = 0;
};

struct q4c_engine : qr_engine {
    q4c_card Y[2];

    bool load(const char * model, const qz_gguf & g) {
        if (!qr_engine::load(model, g)) return false;
        for (int c = 0; c < 2; c++) {
            on(c);
            qr_card & K = C[c];
            q4c_card & Q = Y[c];
            q4c_args & A = Q.h;
            Q.ncu = qz_card_ncu(c);
            const qz_resident_kernel ks[] = {{(const void *) q4_cycle, 0, "q4_cycle"}};
            if (!qz_resident(K.dev, ks, 1, Q.ncu, CY_T)) return false;
            for (int il = 0; il < NL; il++) {
                const qr_layer & l = K.ly[il];
                q4c_layer & y = A.L[il];
                for (int b = 0; b < 2; b++) { y.hc_norm[b] = l.hc_norm[b]; y.hc_di[b] = l.hc_di[b]; y.hc_up[b] = l.hc_up[b]; }
                y.qkvz = l.qkvz; y.ba = l.ba; y.ssm_out = l.ssm_out;
                y.conv = l.conv; y.dt = l.dt; y.a = l.a; y.ssm_norm = l.ssm_norm;
                y.gdn_hist = K.gdn_hist[il]; y.gdn_state = K.gdn_state[il];
                y.wq = l.wq; y.wk = l.wk; y.wv = l.wv; y.wo = l.wo; y.qn = l.qn; y.kn = l.kn;
                y.kc = K.kc[il]; y.vc = K.vc[il];
                y.router = l.router; y.sgw = l.sgw;
                y.ge = l.ge; y.ue = l.ue; y.de = l.de; y.gs = l.gs; y.us = l.us; y.ds = l.ds;
                y.recr = l.recr;
            }
            const qr_layer & lp = K.ly[PLE_LAYER];
            A.ple_key = lp.ple_key; A.ple_value = lp.ple_value;
            A.pnk = lp.pnk; A.pnq = lp.pnq; A.pnc = lp.pnc; A.pconv = lp.pconv;
            A.ple_hist = K.ple_hist;
            A.ple_v = K.ple_v; A.ple_s = K.ple_s; A.ple_ld = K.ple_ld;
            A.emb_v = K.emb_v; A.emb_s = K.emb_s; A.emb_ld = K.emb_ld;
            A.out_w = K.out_w; A.head_down = K.head_down; A.head_up = K.head_up; A.head_norm = K.head_norm;
            A.nvl = nvl;
            A.R = K.R; A.li = K.li; A.inj = K.inj; A.gate = K.gate;
            A.y = qr_alloc((size_t) K.ly[0].qkvz.N + 2 * QR_HVL);
            A.conv = K.conv; A.fo = K.fo; A.qg = K.qg; A.kr = K.kr; A.vr = K.vr; A.ao = K.ao; A.part = K.part;
            A.logits_r = K.logits_r;
            A.g = qr_alloc(CY_ACT); A.u = qr_alloc(CY_ACT);
            A.yd = qr_alloc((size_t) (NE_USED + 1) * D);
            A.sg = K.sg; A.emb = K.emb; A.key = K.key; A.val = K.val; A.logits = K.logits;
            A.best_v = qr_alloc(Q.ncu + 1);
            QR_CHECK(hipMalloc(&A.best_i, (Q.ncu + 1) * sizeof(int)));
            QR_CHECK(qz_xalloc((void **) &A.xin_mine, 2 * D * sizeof(float), c, "qwen4 xin"));
            QR_CHECK(qz_xalloc((void **) &A.xflag_mine, 64, c, "qwen4 xflag"));
            QR_CHECK(hipMalloc(&A.xseq, 4)); QR_CHECK(hipMemset(A.xseq, 0, 4));
            QR_CHECK(hipMalloc(&A.xerr, 8 * sizeof(int))); QR_CHECK(hipMemset(A.xerr, 0, 8 * sizeof(int)));
            A.card = c; A.eps = hp.eps; A.rope_base = hp.rope_base; A.escale = hp.expert_scale;
            A.dbg.blk = qr_alloc((size_t) NL * 2 * D); A.dbg.comb = qr_alloc((size_t) NL * 2 * HCD);
            QR_CHECK(hipMalloc(&A.dbg.ids, NL * NE_USED * sizeof(int)));
            A.dbg.head = qr_alloc(D); A.dbg.mix = qr_alloc((size_t) NL * 2 * D);
            QR_CHECK(hipMalloc(&Q.bst, sizeof(qz_barrier_state)));
            QR_CHECK(hipMalloc(&Q.d, sizeof(q4c_args)));
        }
        for (int c = 0; c < 2; c++) {
            Y[c].h.xin_px = Y[1 - c].h.xin_mine;
            Y[c].h.xflag_px = Y[1 - c].h.xflag_mine;
        }
        for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipMemcpy(Y[c].d, &Y[c].h, sizeof(q4c_args), hipMemcpyHostToDevice)); }
        fprintf(stderr, "qwen4 m2b: cycle grids %d / %d blocks of %d\n", Y[0].ncu, Y[1].ncu, CY_T);
        return true;
    }

    int step(int tok, int pos) {
        toks.push_back(tok);
        q4c_rows rows;
        {
            const int n = (int) toks.size();
            q40_ple_rows(tok, n >= 2 ? toks[n - 2] : -1, n >= 3 ? toks[n - 3] : -1, hp, rows.r);
        }
        const int dbg = dump.on ? 1 : 0;
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipMemsetAsync(Y[c].bst, 0, sizeof(qz_barrier_state), 0));
            hipLaunchKernelGGL(q4_cycle, dim3(Y[c].ncu), dim3(CY_T), 0, 0, Y[c].bst, (const q4c_args *) Y[c].d, tok, pos, rows, dbg);
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
        }
        float bv[2]; int bi[2];
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipMemcpy(&bv[c], Y[c].h.best_v, 4, hipMemcpyDeviceToHost));
            QR_CHECK(hipMemcpy(&bi[c], Y[c].h.best_i, 4, hipMemcpyDeviceToHost));
        }
        const int best = bv[1] > bv[0] ? bi[1] : bi[0];
        if (dump.on) {
            on(0);
            const q4c_dbg & G = Y[0].h.dbg;
            for (int il = 0; il < NL; il++) {
                if (il == PLE_LAYER) dump.addf("ple_embd", 0, C[0].emb, {PLE_HEADS * PLE_DIM});
                dump.addf(nm(C[0].ly[il].recr ? "linear_attn_out" : "attn_output", il), 0, G.blk + (size_t) il * 2 * D, {D});
                dump.addf(nm("hc_mixed", il), 0, G.mix + (size_t) il * 2 * D, {D});
                dump.addf(nm("hc_mixed", il), 1, G.mix + ((size_t) il * 2 + 1) * D, {D});
                dump.addf(nm("hc_combine", il), 0, G.comb + (size_t) il * 2 * HCD, {HC, D});
                dump.addi(nm("ffn_moe_topk", il), 0, G.ids + il * NE_USED, NE_USED);
                dump.addf(nm("ffn_out", il), 0, G.blk + ((size_t) il * 2 + 1) * D, {D});
                dump.addf(nm("l_last", il), 0, G.comb + ((size_t) il * 2 + 1) * HCD, {HC, D});
            }
            dump.addf("result_norm", 0, G.head, {D});
        }
        if (dump.on) {
            last_logits.resize((size_t) 2 * nvl);
            for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipMemcpy(last_logits.data() + (size_t) c * nvl, C[c].logits, (size_t) nvl * 4, hipMemcpyDeviceToHost)); }
            dump.addh("result_output", 0, last_logits.data(), {2 * (int64_t) nvl});
        }
        return best;
    }
};

extern "C" int qz_qwen4_m2b_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir) {
    return qr_drive<q4c_engine>(model, prompt, n, n_gen, gen, dump_dir, "m2b");
}
