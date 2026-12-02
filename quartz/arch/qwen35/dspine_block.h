// DSpine drafter: the draft model's kernels, the TG / TSV tables built at load and the
// greedy chain, with qz_ds_block_round2 running one round of DS_T rows over both cards.
// Included by qwen35_model.cpp in namespace q35.
#pragma once

#include "core/link.h"
#include "dspine.h"
#include <initializer_list>

#ifndef DS_T
#define DS_T 12                  // served block rows
#endif
#define DS_C 1024               // code width
#define DS_R 512                // bridge rank
#define DS_FF 17408             // draft FF
#define DS_V 248320             // target vocab
#define DS_TOPK 16              // candidates per row

// pinned ids_h -> ids_d layout, copied H2D once at the start of every round:
//   [0..DS_T-1] token ids (ids[0] = anchor, rest 248070)
//   [DS_ID_TOK] monotonic exchange token
//   [DS_ID_P0..DS_ID_NSP] per-round scalars read on device so graph replay needs no
//   per-round SetParams (only ds_attn_split3's gridDim.x updates when nsp changes)
#define DS_ID_TOK   (DS_T + 0)
#define DS_ID_P0    (DS_T + 1)
#define DS_ID_S     (DS_T + 2)
#define DS_ID_WBASE (DS_T + 3)
#define DS_ID_APS   (DS_T + 4)
#define DS_ID_NSP   (DS_T + 5)
#define DS_ID_N     (DS_T + 6)

// ---- the draft's cross-card exchange: per-site token flags, no events ----
// Events cannot carry the exchange inside a captured graph: a wait node latches the
// peer's most recent record at launch, so a graph launched before the peer's graph
// would pass on the previous round's signal and read a stale inbox. Flags speak in
// round tokens instead (kernels/xchg.h's idiom): the producer sets the peers' flag for
// the site to this round's token after its copies, the consumer spins until the flag
// carries it. The token lives in device memory (the ids word's tail) so a captured
// replay needs no per-round argument updates for it.
#define DS_XSITES (2 * DS_FL + 1)   // two exchanges per layer, plus the head merge
#define DS_XSPIN 2000000000ll       // clock64 ticks before a wait gives up

// the flag words this card sets in its peers: px[k - 1] is peer k's array, slot NC - 1 - k
struct ds_xsig { unsigned * px[QZ_NC - 1]; };
__device__ __forceinline__ void ds_xsig_set(const ds_xsig & S, int site, unsigned tok) {
    __threadfence_system();
    #pragma unroll
    for (int k = 0; k < QZ_NC - 1; k++)
        __hip_atomic_store(S.px[k] + site, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
// one flag word until it carries tok, or DS_XSPIN ticks: then the marker and stale data
#include "kernels/xwprobe.h"
__device__ __forceinline__ void ds_xwait_one(const unsigned * __restrict__ f, unsigned tok, int * __restrict__ xerr) {
    const long long t0 = clock64();
    QZ_XWP_T0();
#ifdef QZ_XWPROBE
    unsigned xwp_v0 = ~0u, xwp_n = 0;
#endif
    for (;;) {
        const unsigned v = __hip_atomic_load(f, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#ifdef QZ_XWPROBE
        if (xwp_n++ == 0) xwp_v0 = v;
        if ((int) (v - tok) >= 0) { QZ_XWP_PUT(3, 0, tok, xwp_v0, v, xwp_n); return; }
#endif
        if ((int) (v - tok) >= 0) return;
        if (clock64() - t0 > DS_XSPIN) { *xerr = 1; return; }
    }
}

// ------------------------------------------------------------ kernels ----
// dequantize nrows Q8 rows to f32; with ids set, output row r reads source row ids[r]
__global__ void __launch_bounds__(256) ds_deq_rows(const unsigned char * qv, const unsigned short * qs,
                                                   const int * ids, float * y, int nrows, int n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) nrows * n) return;
    const int r = (int) (i / n), e = (int) (i % n);
    const int sr = ids ? ids[r] : r;
    y[i] = (float) ((int8_t) qv[(size_t) sr * n + e]) *
           __half2float(__ushort_as_half(qs[(size_t) sr * (n / 32) + e / 32]));
}

// per-head RMSNorm then rope at position *p0p + r, one 128-thread block per (row, head)
__global__ void __launch_bounds__(128) ds_norm_rope(float * x, const float * nw, const float * inv,
                                                    int hcount, int nrows, const int * p0p) {
    const int h = blockIdx.x % hcount, r = blockIdx.x / hcount;
    if (r >= nrows) return;
    __shared__ float red[4], qs[DS_HD], rinv;
    const int e = threadIdx.x;
    float * xr = x + (size_t) r * ((size_t) hcount * DS_HD) + (size_t) h * DS_HD;
    const float v = xr[e];
    float ss = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
    if ((e & 31) == 0) red[e >> 5] = ss;
    __syncthreads();
    if (e == 0) rinv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) DS_HD + DS_EPS);
    __syncthreads();
    qs[e] = v * rinv * nw[e];
    __syncthreads();
    const int p = *p0p + r;
    if (e < DS_HD / 2) {
        const float a = (float) p * inv[e];
        const float c = cosf(a), sn = sinf(a);
        const float x0 = qs[e], x1 = qs[e + DS_HD / 2];
        xr[e]               = x0 * c - x1 * sn;
        xr[e + DS_HD / 2]   = x0 * sn + x1 * c;
    }
}

// msg_t = sigmoid(q_t + s_{t-1} + b) * v_{t-1}, for t >= 1; packed rows are [q | s | v]
__global__ void __launch_bounds__(256) ds_gate_msg(const float * packed, const float * b,
                                                   float * msg, int nrows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = i / DS_R, e = i % DS_R;
    if (r < 1 || r >= nrows) return;
    const float * pr = packed + (size_t) r * (3 * DS_R);
    const float * prev = packed + (size_t) (r - 1) * (3 * DS_R);
    const float g = 1.f / (1.f + __expf(-(pr[e] + prev[DS_R + e] + b[e])));
    msg[(size_t) r * DS_R + e] = g * prev[2 * DS_R + e];
}

// out = raw + rms * delta for rows t >= 1; the anchor row (0) is unchanged
__global__ void __launch_bounds__(256) ds_out_add(float * raw, const float * delta, const float * rms,
                                                  int nrows, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((size_t) i >= (size_t) nrows * n) return;
    const int r = i / n;
    raw[i] = raw[i] + (r > 0 ? rms[r] : 0.f) * delta[i];
}

// silu(gate) * up elementwise, written back over gate
__global__ void __launch_bounds__(256) ds_silu_mul(float * g, const float * u, int tot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((size_t) i >= (size_t) tot) return;
    const float x = g[i];
    g[i] = x / (1.f + __expf(-x)) * u[i];
}

// ------------------------------------------------- fast draft kernels ----
// top-16 by value, ties to the lower id. Stage A runs per chunk, stage B merges.
#define DS_TK_CH 1024
__device__ __forceinline__ bool ds_tk_better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}
__device__ __forceinline__ void ds_tk_wave_best(float & v, int & i) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off, 64);
        const int oi = __shfl_xor(i, off, 64);
        if (ds_tk_better(ov, oi, v, i)) { v = ov; i = oi; }
    }
}
// NV candidates per thread held in registers; each block-argmax round retires its winner
template <int NV> __device__ __forceinline__ void ds_tk_select(float (&v)[NV], int (&id)[NV],
                                                                float * outv, int * outi) {
    __shared__ float wv[4];
    __shared__ int wi[4];
    __shared__ int win;
    const int t = threadIdx.x;
    for (int k = 0; k < DS_TOPK; k++) {
        float bv = -3e30f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < NV; j++)
            if (ds_tk_better(v[j], id[j], bv, bi)) { bv = v[j]; bi = id[j]; }
        ds_tk_wave_best(bv, bi);
        if ((t & 63) == 0) { wv[t >> 6] = bv; wi[t >> 6] = bi; }
        __syncthreads();
        if (t == 0) {
            float mv = wv[0];
            int mi = wi[0];
            for (int w = 1; w < 4; w++) if (ds_tk_better(wv[w], wi[w], mv, mi)) { mv = wv[w]; mi = wi[w]; }
            outv[k] = mv;
            outi[k] = mi;
            win = mi;
        }
        __syncthreads();
        const int wn = win;
        #pragma unroll
        for (int j = 0; j < NV; j++) if (id[j] == wn) { v[j] = -3e30f; id[j] = 0x7fffffff; }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(256) ds_top16_a(const float * lg, float * pv, int * pi, int V, int nch, int id0 = 0) {
    const int c = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const float * row = lg + (size_t) r * V;
    float v[DS_TK_CH / 256];
    int id[DS_TK_CH / 256];
    #pragma unroll
    for (int j = 0; j < DS_TK_CH / 256; j++) {
        const int i = c * DS_TK_CH + t + j * 256;
        v[j] = i < V ? row[i] : -3e30f;
        id[j] = i < V ? i + id0 : 0x7fffffff;
    }
    ds_tk_select(v, id, pv + ((size_t) r * nch + c) * DS_TOPK, pi + ((size_t) r * nch + c) * DS_TOPK);
}
template <int NV>
__global__ void __launch_bounds__(256) ds_top16_b(const float * pv, const int * pi, int * out, int nch,
                                                  float * outv = nullptr) {
    const int r = blockIdx.x, t = threadIdx.x, n = nch * DS_TOPK;
    float v[NV];
    int id[NV];
    #pragma unroll
    for (int j = 0; j < NV; j++) {
        const int i = t + j * 256;
        v[j] = i < n ? pv[(size_t) r * n + i] : -3e30f;
        id[j] = i < n ? pi[(size_t) r * n + i] : 0x7fffffff;
    }
    __shared__ float ov[DS_TOPK];
    __shared__ int oi[DS_TOPK];
    ds_tk_select(v, id, ov, oi);
    if (t < DS_TOPK) out[(size_t) r * DS_TOPK + t] = oi[t];
    if (outv && t < DS_TOPK) outv[(size_t) r * DS_TOPK + t] = ov[t];
}

// f32 T-row GEMV with float4 loads, K % 16 == 0; lanes walk float4 groups of a K quarter
template <int T>
__global__ void __launch_bounds__(256) ds_fgemvK4(const float * x, const float * w, float * y, int N, int K) {
    __shared__ float red[4][T][4];
    const int lane = threadIdx.x & 63, wv = threadIdx.x >> 6;
    const int n0 = (int) blockIdx.x * 4;
    const int kq = K / 4, k0 = wv * kq;
    float acc[T][4];
    #pragma unroll
    for (int t = 0; t < T; t++)
        #pragma unroll
        for (int r = 0; r < 4; r++) acc[t][r] = 0.f;
    for (int i = k0 + lane * 4; i < k0 + kq; i += 256) {
        float4 ww[4];
        #pragma unroll
        for (int r = 0; r < 4; r++)
            ww[r] = n0 + r < N ? *(const float4 *) (w + (size_t) (n0 + r) * K + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int t = 0; t < T; t++) {
            const float4 xv = *(const float4 *) (x + (size_t) t * K + i);
            #pragma unroll
            for (int r = 0; r < 4; r++)
                acc[t][r] += xv.x * ww[r].x + xv.y * ww[r].y + xv.z * ww[r].z + xv.w * ww[r].w;
        }
    }
    #pragma unroll
    for (int t = 0; t < T; t++)
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            float a = acc[t][r];
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) a += __shfl_xor(a, off, 64);
            if (lane == 0) red[wv][t][r] = a;
        }
    __syncthreads();
    if (threadIdx.x < T * 4) {
        const int t = threadIdx.x >> 2, r = threadIdx.x & 3;
        if (n0 + r < N) y[(size_t) t * N + n0 + r] = red[0][t][r] + red[1][t][r] + red[2][t][r] + red[3][t][r];
    }
}

// block-wide sum over the 256 threads (4 waves), returned to every thread
__device__ __forceinline__ float ds_bsum(float v) {
    __shared__ float r4[4];
    v = qz_wsum(v);
    __syncthreads();
    if ((threadIdx.x & 63) == 0) r4[threadIdx.x >> 6] = v;
    __syncthreads();
    return r4[0] + r4[1] + r4[2] + r4[3];
}
// one block of 256 per row (ds_rms_b / ds_bz_b / ds_code_b), the row
// reductions over the whole block (2 blocks of 4 rows -> 8 parallel rows)
__global__ void __launch_bounds__(256) ds_rms_b(const float * x, const float * w, float * y, int n, float eps) {
    const float * xr = x + (size_t) blockIdx.x * n;
    float * yr = y + (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss += xr[i] * xr[i];
    const float inv = rsqrtf(ds_bsum(ss) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = xr[i] * inv * w[i];
}
__global__ void __launch_bounds__(256) ds_bz_b(const float * raw, float * z, float * rms, int n) {
    const int r = blockIdx.x;
    const float * xr = raw + (size_t) r * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss += xr[i] * xr[i];
    const float rv = sqrtf(fmaxf(ds_bsum(ss) / (float) n, 1.18e-38f));
    if (threadIdx.x == 0) rms[r] = rv;
    const float inv = 1.f / (rv + DS_EPS);
    for (int i = threadIdx.x; i < n; i += 256) z[(size_t) r * n + i] = xr[i] * inv;
}
__global__ void __launch_bounds__(256) ds_code_b(float * proj, const unsigned char * cbv, const unsigned short * cbs,
                                                 const int * anchorp, int n) {
    const int r = blockIdx.x;
    if (r == 0) {
        const int anchor = *anchorp;
        for (int i = threadIdx.x; i < n; i += 256)
            proj[i] = 32.f * (float) ((int8_t) cbv[(size_t) anchor * n + i]) *
                      __half2float(__ushort_as_half(cbs[(size_t) anchor * (n / 32) + i / 32]));
        return;
    }
    float * pr = proj + (size_t) r * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss += pr[i] * pr[i];
    const float inv = 32.f / (sqrtf(ds_bsum(ss)) + DS_EPS);
    for (int i = threadIdx.x; i < n; i += 256) pr[i] *= inv;
}

// block attention split over positions: one block per (split, kv head), partials merged
// by ds_attn_comb3. Sliding window DS_W, causal.

// ds_gemvR: T-row GEMV, T <= 12, activations in LDS, up to 4 weight segments per launch.
// nkc K chunks write partials at y + kc * ystr.
struct ds_seg { const char * w; const __half * ws; int N; float * y; int b0; };
struct ds_segs { ds_seg s[4]; int n; };
#ifndef DS_RS
#define DS_RS 2
#endif
#ifndef DS_RW
#define DS_RW 8
#endif
#ifndef DS_RL
#define DS_RL 32
#endif
// FL: the launch knows K / nkc, so it picks the full-staging specialization (all activation
// units in LDS: no global fallback, no st branch) whenever the staging math says they fit.
#ifndef DS_PF
#define DS_PF 4
#endif
// NU > 0 (with FL): the units per K chunk as a constant, so the LDS row offsets are immediates.
template <int T, int S, int NW, int LG, bool FL, int NU = 0>
__global__ void __launch_bounds__(64 * NW) ds_gemvR(const unsigned char * a_vals, const float * a_scal, int K, int ldw,
                                                    ds_segs G, int ngr, int nkc, size_t ystr,
                                                    unsigned * ctr_cur = nullptr, unsigned * ctr_clr = nullptr) {
    QZ_XWK(8);
    constexpr int NQ = 64 / LG;
    extern __shared__ uint4 lsa[];
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6, tid = threadIdx.x;
    const int qd = lane / LG, ql = lane % LG;
    const int nb = gridDim.x / nkc, kc = blockIdx.x / nb, bl = blockIdx.x % nb;
    const int au = K / 32, lsw = ldw / 32;
    const int u0 = kc * au / nkc, n_u = NU ? NU : (kc + 1) * au / nkc - u0;
    // the activation scales: f32 at <= 8 rows (exact), f16 above (12 rows x 160 units of f32 scales do not
    // fit beside the activations; f16 costs ~2e-4 relative per output)
    constexpr bool F32 = T <= 8;
    constexpr int SCE = F32 ? 4 : 2;
    const int scb = (T * n_u * SCE + 15) & ~15;
    const int nst = NU ? NU : min(n_u, (65536 - scb) / (T * 32));
    __half * lsc = (__half *) (lsa + (size_t) T * 2 * nst);
    float * lsf = (float *) lsc;
    for (int i = tid; i < T * nst * 2; i += 64 * NW) {
        const int t = i / (nst * 2), r = i % (nst * 2);
        lsa[((size_t) t * 2 + (r & 1)) * nst + (r >> 1)] = *(const uint4 *)(a_vals + (size_t) t * K + u0 * 32 + r * 16);
    }
    for (int i = tid; i < T * n_u; i += 64 * NW) {
        const int t = i / n_u, u = i % n_u;
        if constexpr (F32) lsf[u * T + t] = a_scal[(size_t) t * au + u0 + u];
        else lsc[u * T + t] = __float2half(a_scal[(size_t) t * au + u0 + u]);
    }
    if (ctr_clr && blockIdx.x == 0 && tid < 4) ctr_clr[tid] = 0u;
    __syncthreads();
    const __amdgpu_buffer_rsrc_t ra = __builtin_amdgcn_make_buffer_rsrc((void *) a_vals, (short) 0, T * K, 0x00027000);
    const int gw = __builtin_amdgcn_readfirstlane(bl * NW + wave);
    for (int g = gw; g < ngr; ) {
        int i = 0;
        #pragma unroll
        for (int j = 1; j < 4; j++) if (j < G.n && g >= G.s[j].b0) i = j;
        const char * w_vals = G.s[i].w;
        const __half * w_scal = G.s[i].ws;
        const int N = G.s[i].N;
        float * y = G.s[i].y + (size_t) kc * ystr;
        const int r0 = (g - G.s[i].b0) * S * NQ + qd * S;
        float acc[T][S];
        #pragma unroll
        for (int t = 0; t < T; t++)
            #pragma unroll
            for (int s = 0; s < S; s++) acc[t][s] = 0.f;
        // weights through per-segment buffer descriptors (SGPR base) with 32-bit offsets:
        // the per-lane 64-bit address chains cost more VALU than the loads themselves
        const __amdgpu_buffer_rsrc_t rw = __builtin_amdgcn_make_buffer_rsrc((void *) w_vals, (short) 0, N * ldw, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) w_scal, (short) 0, N * lsw * 2, 0x00027000);
        unsigned woff[S], soff[S];
        #pragma unroll
        for (int s = 0; s < S; s++) {
            const int r = min(r0 + s, N - 1);
            woff[s] = (unsigned) r * (unsigned) ldw + (unsigned) (u0 * 32);
            soff[s] = (unsigned) r * (unsigned) lsw * 2u + (unsigned) (u0 * 2);
        }
        struct WB { qz_v4u w0[S], w1[S]; unsigned short sh[S]; };
        auto ld = [&](int u, WB & b) {
            #pragma unroll
            for (int s = 0; s < S; s++) {
                b.w0[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, woff[s] + u * 32, 0, 0));
                b.w1[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, woff[s] + u * 32 + 16, 0, 0));
                b.sh[s] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff[s] + u * 2, 0, 0);
            }
        };
        auto comp = [&](int u, const WB & b) {
            float sw[S];
            #pragma unroll
            for (int s = 0; s < S; s++) sw[s] = __half2float(__ushort_as_half(b.sh[s]));
            // the unit's T activation scales: T / 4 8-byte reads instead of T 2-byte ones
            float sav[T];
            if constexpr (F32 && T % 4 == 0) {
                const float4 * sp = (const float4 *) (lsf + (size_t) u * T);
                #pragma unroll
                for (int k = 0; k < T / 4; k++) {
                    const float4 v = sp[k];
                    sav[4 * k] = v.x; sav[4 * k + 1] = v.y; sav[4 * k + 2] = v.z; sav[4 * k + 3] = v.w;
                }
            } else if constexpr (F32) {
                #pragma unroll
                for (int t = 0; t < T; t++) sav[t] = lsf[u * T + t];
            } else if constexpr (T % 4 == 0) {
                const uint2 * sp = (const uint2 *) (lsc + (size_t) u * T);
                #pragma unroll
                for (int k = 0; k < T / 4; k++) {
                    const uint2 v = sp[k];
                    sav[4 * k + 0] = __half2float(__ushort_as_half((unsigned short) (v.x & 0xffff)));
                    sav[4 * k + 1] = __half2float(__ushort_as_half((unsigned short) (v.x >> 16)));
                    sav[4 * k + 2] = __half2float(__ushort_as_half((unsigned short) (v.y & 0xffff)));
                    sav[4 * k + 3] = __half2float(__ushort_as_half((unsigned short) (v.y >> 16)));
                }
            } else {
                #pragma unroll
                for (int t = 0; t < T; t++) sav[t] = __half2float(lsc[u * T + t]);
            }
            // NU: the rows' activations through a ring of DS_PF slots, row t + DS_PF - 1 read before row t's math
            constexpr int PF = NU ? DS_PF : 1;
            uint4 ra0[PF], ra1[PF];
            if constexpr (NU > 0) {
                #pragma unroll
                for (int t = 0; t < PF - 1; t++) { ra0[t] = lsa[((size_t) t * 2) * NU + u]; ra1[t] = lsa[((size_t) t * 2 + 1) * NU + u]; }
            }
            #pragma unroll
            for (int t = 0; t < T; t++) {
                uint4 a0, a1;
                if constexpr (NU > 0) {
                    if (t + PF - 1 < T) {
                        const int tn = t + PF - 1;
                        ra0[tn % PF] = lsa[((size_t) tn * 2) * NU + u]; ra1[tn % PF] = lsa[((size_t) tn * 2 + 1) * NU + u];
                    }
                    a0 = ra0[t % PF]; a1 = ra1[t % PF];
                } else if constexpr (FL) {                   // full staging: every unit's activations are in LDS
                    a0 = lsa[((size_t) t * 2) * nst + u]; a1 = lsa[((size_t) t * 2 + 1) * nst + u];
                } else if (u < nst) {
                    a0 = lsa[((size_t) t * 2) * nst + u]; a1 = lsa[((size_t) t * 2 + 1) * nst + u];
                } else {
                    a0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(ra, t * K + (u0 + u) * 32, 0, 0));
                    a1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(ra, t * K + (u0 + u) * 32 + 16, 0, 0));
                }
                const float sa = sav[t];
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    int d;
                    DOT4Z(d, b.w0[s].x, a0.x); DOT4(d, b.w0[s].y, a0.y); DOT4(d, b.w0[s].z, a0.z); DOT4(d, b.w0[s].w, a0.w);
                    DOT4(d, b.w1[s].x, a1.x); DOT4(d, b.w1[s].y, a1.y); DOT4(d, b.w1[s].z, a1.z); DOT4(d, b.w1[s].w, a1.w);
                    acc[t][s] += (float) d * sw[s] * sa;
                }
            }
        };
        WB A, B;
        if constexpr (NU > 0 && (NU % LG) == 0) {
            constexpr int NF = NU / LG;          // exact LG-wide iterations (5 for 160, 3 for 96, 2 for 64)
            ld(ql, A);
            int k = 0;
            // Scalar-counted 2-step loop with unconditional prefetches: LLVM tracks exact vmcnt(6)
            // and overlaps next iteration's HBM loads with all T tokens of v_dot4_i32_i8 compute.
            for (; k + 2 < NF; k += 2) {
                ld(ql + (k + 1) * LG, B);
                __builtin_amdgcn_sched_barrier(0);
                comp(ql + k * LG, A);
                ld(ql + (k + 2) * LG, A);
                __builtin_amdgcn_sched_barrier(0);
                comp(ql + (k + 1) * LG, B);
            }
            if (k + 1 < NF) {
                ld(ql + (k + 1) * LG, B);
                __builtin_amdgcn_sched_barrier(0);
                comp(ql + k * LG, A);
                comp(ql + (k + 1) * LG, B);
            } else {
                comp(ql + k * LG, A);
            }
        } else {
            int u = ql;
            if (u < n_u) ld(u, A);
            while (u < n_u) {
                int un = u + LG;
                if (un < n_u) ld(un, B);
                comp(u, A);
                u = un;
                if (u >= n_u) break;
                un = u + LG;
                if (un < n_u) ld(un, A);
                comp(u, B);
                u = un;
            }
        }
        // 32-lane tree as qz_wsum_dpp: one ds_bpermute (xor 16, crossing DPP rows) then the
        // in-row levels as DPP, which is bit-equal to the xor butterfly without its LDS traffic
        #pragma unroll
        for (int t = 0; t < T; t++)
            #pragma unroll
            for (int s = 0; s < S; s++) {
                float x = acc[t][s];
                if constexpr (LG == 32) {
                    x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));   // xor 16
                    x += qz_dpp<0x128>(x);   // row_ror:8 = xor 8
                    x += qz_dpp<0x124>(x);   // row_ror:4 = xor 4
                    x += qz_dpp<0x4E>(x);    // quad_perm [2,3,0,1] = xor 2
                    x += qz_dpp<0xB1>(x);    // quad_perm [1,0,3,2] = xor 1
                } else {
                    #pragma unroll
                    for (int off = LG / 2; off > 0; off >>= 1) x += __shfl_xor(x, off, LG);
                }
                acc[t][s] = x;
            }
        if (ql == 0)
            #pragma unroll
            for (int t = 0; t < T; t++)
                #pragma unroll
                for (int s = 0; s < S; s += 2)
                    if (r0 + s < N) {
                        if (s + 1 < S && r0 + s + 1 < N)   // the s pair is adjacent in y: one dwordx2 store
                            *(float2 *) (y + (size_t) t * N + r0 + s) = { acc[t][s], acc[t][s + 1] };
                        else
                            y[(size_t) t * N + r0 + s] = acc[t][s];
                    }
        if (ctr_cur) {
            int gn = 0;
            if (lane == 0) gn = nb * NW + (int) atomicAdd(&ctr_cur[kc], 1u);
            g = __builtin_amdgcn_readfirstlane(gn);
        } else {
            g += nb * NW;
        }
    }
}
// launch: segments {w, ws, N, y}; K is the activation width, ldw the weight row stride.
// FL pick: the staging math is known on the host, so launches whose every K chunk stages
// all of its units in LDS take the specialization without the global fallback.
template <int T>
inline bool ds_gemvR_full(int K, int nkc) {
    const int au = K / 32;
    for (int c = 0; c < nkc; c++) {
        const int u0 = c * au / nkc, n_u = (c + 1) * au / nkc - u0;
        const int scb = (T * n_u * (T <= 8 ? 4 : 2) + 15) & ~15;
        if (min(n_u, (65536 - scb) / (T * 32)) < n_u) return false;
    }
    return true;
}
// launch with the best specialization: NU-constant full staging for the known unit counts (verify 160 / 96 / 136,
// drafter 64), the runtime full-staging one, else the general kernel. The max-LDS attribute is set once per
// instantiation and device.
// Per-device 1024-slot counter ring for dynamic work-stealing (zero hipMemsetAsync; slot+512 cleared by block 0).
inline void ds_gemvR_dyn_ctrs(int dev, unsigned *& cur, unsigned *& clr) {
    static unsigned * ring[16] = {};
    static unsigned seq[16] = {};
    if (!ring[dev]) {
        DS_CHECK(qz_dmalloc((void **) &ring[dev], 1024 * 4 * sizeof(unsigned)));
        DS_CHECK(hipMemset(ring[dev], 0, 1024 * 4 * sizeof(unsigned)));
    }
    const unsigned s = seq[dev]++;
    cur = ring[dev] + (s & 1023u) * 4u;
    clr = ring[dev] + ((s + 512u) & 1023u) * 4u;
}
template <int T, int S, int NW, int LG, bool FL, int NU>
inline void ds_gemvR_go1(hipStream_t st, const unsigned char * a, const float * as, int K, int ldw, const ds_segs & G, int ngr,
                         int nkc, size_t ystr, bool dyn = false) {
    static bool attr[16] = {};
    int dev = 0;
    DS_CHECK(hipGetDevice(&dev));
    if (!attr[dev]) {
        DS_CHECK(hipFuncSetAttribute((const void *) ds_gemvR<T, S, NW, LG, FL, NU>, hipFuncAttributeMaxDynamicSharedMemorySize, 65536));
        attr[dev] = true;
    }
    unsigned * cur = nullptr, * clr = nullptr;
    static const bool allow_dyn = !qz_env_on("QZ_GEMV_STATIC");
    if (dyn && allow_dyn && ngr > (60 / nkc) * NW) ds_gemvR_dyn_ctrs(dev, cur, clr);
    ds_gemvR<T, S, NW, LG, FL, NU><<<dim3(60), dim3(64 * NW), 65536, st>>>(a, as, K, ldw, G, ngr, nkc, ystr, cur, clr);
}
template <int T, int S, int NW, int LG>
inline void ds_gemvR_go(hipStream_t st, const unsigned char * a, const float * as, int K, int ldw, const ds_segs & G, int ngr,
                        int nkc, size_t ystr, bool dyn = false) {
    if (!ds_gemvR_full<T>(K, nkc)) { ds_gemvR_go1<T, S, NW, LG, false, 0>(st, a, as, K, ldw, G, ngr, nkc, ystr, dyn); return; }
    const int au = K / 32, nu = au % nkc ? 0 : au / nkc;
    switch (nu) {
        case 160: ds_gemvR_go1<T, S, NW, LG, true, 160>(st, a, as, K, ldw, G, ngr, nkc, ystr, dyn); break;
        case 136: ds_gemvR_go1<T, S, NW, LG, true, 136>(st, a, as, K, ldw, G, ngr, nkc, ystr, dyn); break;
        case 96:  ds_gemvR_go1<T, S, NW, LG, true, 96>(st, a, as, K, ldw, G, ngr, nkc, ystr, dyn); break;
        case 64:  ds_gemvR_go1<T, S, NW, LG, true, 64>(st, a, as, K, ldw, G, ngr, nkc, ystr, dyn); break;
        default:  ds_gemvR_go1<T, S, NW, LG, true, 0>(st, a, as, K, ldw, G, ngr, nkc, ystr, dyn); break;
    }
}
template <int T>
inline void ds_gemvR_launchT(hipStream_t st, const unsigned char * a, const float * as, int K, int ldw,
                             std::initializer_list<ds_seg> segs, int nkc, size_t ystr) {
    constexpr int RPG = DS_RS * (64 / DS_RL);
    ds_segs G = {};
    int b = 0;
    for (const ds_seg & x : segs) { G.s[G.n] = x; G.s[G.n].b0 = b; b += (x.N + RPG - 1) / RPG; G.n++; }
    ds_gemvR_go<T, DS_RS, DS_RW, DS_RL>(st, a, as, K, ldw, G, b, nkc, ystr);
}
// nt: the round's live rows, 8 or DS_T. Rows past nt are stale and never read (causal).
inline void ds_gemvR_launch(int nt, hipStream_t st, const unsigned char * a, const float * as, int K, int ldw,
                            std::initializer_list<ds_seg> segs, int nkc = 1, size_t ystr = 0) {
    if (nt <= 8) ds_gemvR_launchT<8>(st, a, as, K, ldw, segs, nkc, ystr);
    else ds_gemvR_launchT<DS_T>(st, a, as, K, ldw, segs, nkc, ystr);
}
// y[i] += y[i + n], folding the K-chunk partials before an exchange
__global__ void ds_fold2(float * y, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = y[i] + y[i + n];
}

#ifndef DS_AT_PS
#define DS_AT_PS 128             // positions per split (4 tiles: a 4x shorter combine)
#endif
// ps, the positions per split, is a runtime choice and a multiple of DS_A3_TL.
#define DS_A3_TL 16
#ifndef DS_A3_W
#define DS_A3_W 3                // waves per SIMD the register budget is fitted to
#endif
__global__ void __launch_bounds__(256, DS_A3_W) ds_attn_split3(const float * q, const float * kc, const float * vc,
                                                      const float * kb, const float * vb, const int * meta,
                                                      float * part_o, float * part_ml,
                                                      int nql = DS_NQ, int hn = DS_NKV) {
    __shared__ float4 ks[DS_A3_TL][DS_HD / 4];
    __shared__ float4 vs[DS_A3_TL][DS_HD / 4];
    const int n_ctx = meta[DS_ID_P0], S = meta[DS_ID_S], wbase = meta[DS_ID_WBASE], ps = meta[DS_ID_APS];
    const int sp = blockIdx.x, h = blockIdx.y, th = threadIdx.x;
    const int qi = th >> 3, g = th & 7;
    const int qt_raw = blockIdx.z * 8 + (qi >> 2), qt = min(qt_raw, DS_T - 1), qj = qi & 3, hq = h * 4 + qj;   // blockIdx.z: group of 8 rows; rows past DS_T mirror the last
    const int ncl = n_ctx - wbase;
    const float4 * qrow = (const float4 *) (q + (size_t) qt * (nql * DS_HD) + (size_t) hq * DS_HD);
    float4 qr[4], acc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) { qr[j] = qrow[8 * j + g]; acc[j] = make_float4(0.f, 0.f, 0.f, 0.f); }
    float m = -3e30f, l = 0.f;
    const int p_lo = sp * ps, p_hi = min(S, p_lo + ps);
    const float4 * kb4 = (const float4 *) kb, * vb4 = (const float4 *) vb;
    const float4 * kc4 = (const float4 *) kc, * vc4 = (const float4 *) vc;
    float4 pk[2], pv[2];
    auto load = [&](int p0) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const int i = th + 256 * r, a = i >> 5, e4 = i & 31, p = p0 + a;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (p < p_hi) {
                const int nb = p - ncl;
                const size_t off = (size_t) h * (DS_HD / 4) + e4;
                if (nb >= 0) {
                    kv = kb4[(size_t) nb * (hn * DS_HD / 4) + off];
                    vv = vb4[(size_t) nb * (hn * DS_HD / 4) + off];
                } else {
                    const size_t sl = (size_t) ((wbase + p) % DS_RING) * (hn * DS_HD / 4);
                    kv = kc4[sl + off];
                    vv = vc4[sl + off];
                }
            }
            pk[r] = kv;
            pv[r] = vv;
        }
    };
    for (int p0 = p_lo; p0 < p_hi; p0 += DS_A3_TL) {
        load(p0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const int i = th + 256 * r;
            ks[i >> 5][i & 31] = pk[r];
            vs[i >> 5][i & 31] = pv[r];
        }
        __syncthreads();
        // positions k and 8 + k are summed together by the first reduce-scatter step,
        // with lanes g & 4 keeping 8 + k; 8 live partials remain
        float v8[8], v4[4], v2[2];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float dl = 0.f, dh = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 kl = ks[k][8 * j + g], kh = ks[8 + k][8 * j + g];
                dl += qr[j].x * kl.x + qr[j].y * kl.y + qr[j].z * kl.z + qr[j].w * kl.w;
                dh += qr[j].x * kh.x + qr[j].y * kh.y + qr[j].z * kh.z + qr[j].w * kh.w;
            }
            const bool hi = g & 4;
            v8[k] = (hi ? dh : dl) + __shfl_xor(hi ? dl : dh, 4, 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const bool hi = g & 2;
            const float mine = hi ? v8[4 + k] : v8[k], oth = hi ? v8[k] : v8[4 + k];
            v4[k] = mine + __shfl_xor(oth, 2, 8);
        }
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const bool hi = g & 1;
            const float mine = hi ? v4[2 + k] : v4[k], oth = hi ? v4[k] : v4[2 + k];
            v2[k] = mine + __shfl_xor(oth, 1, 8);
        }
        float s[2], tmax = -3e30f;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const int p = p0 + 2 * g + k;
            bool ok = p < p_hi;
            if (ok) {
                const int nb = p - ncl;
                if (nb >= 0) ok = nb <= qt;
                else ok = wbase + p > n_ctx + qt - DS_W;
            }
            s[k] = ok ? v2[k] * 0.08838834764831845f : -3e30f;
            tmax = fmaxf(tmax, s[k]);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off, 8));
        const float mn = fmaxf(m, tmax);
        const float corr = __expf(m - mn);
        float pw[2], ls = 0.f;
        #pragma unroll
        for (int k = 0; k < 2; k++) { pw[k] = s[k] > -1e30f ? __expf(s[k] - mn) : 0.f; ls += pw[k]; }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) ls += __shfl_xor(ls, off, 8);
        l = l * corr + ls;
        m = mn;
        #pragma unroll
        for (int j = 0; j < 4; j++) { acc[j].x *= corr; acc[j].y *= corr; acc[j].z *= corr; acc[j].w *= corr; }
        #pragma unroll 2
        for (int a = 0; a < DS_A3_TL; a++) {
            const float w = __shfl((a & 1) ? pw[1] : pw[0], a >> 1, 8);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 v = vs[a][8 * j + g];
                acc[j].x += w * v.x; acc[j].y += w * v.y; acc[j].z += w * v.z; acc[j].w += w * v.w;
            }
        }
    }
    const size_t qrw = (size_t) qt * nql + hq;
    float4 * po = (float4 *) (part_o + ((size_t) sp * (DS_T * nql) + qrw) * DS_HD);
    if (qt_raw >= DS_T) return;
    #pragma unroll
    for (int j = 0; j < 4; j++) po[8 * j + g] = acc[j];
    if (g == 0) {
        part_ml[((size_t) sp * (DS_T * nql) + qrw) * 2 + 0] = m;
        part_ml[((size_t) sp * (DS_T * nql) + qrw) * 2 + 1] = l;
    }
}
// merges ds_attn_split3's partials (a thread per split, then independent part_o loads)
__global__ void __launch_bounds__(128) ds_attn_comb3(const float * part_o, const float * part_ml, float * o,
                                                     const int * nspp, int nql = DS_NQ) {
    __shared__ float ws[128], red[2];
    const int nsp = *nspp;
    const int qrow = blockIdx.x, e = threadIdx.x;
    const size_t st = (size_t) DS_T * nql;
    const float ms = e < nsp ? part_ml[((size_t) e * st + qrow) * 2] : -3e30f;
    const float ls = e < nsp ? part_ml[((size_t) e * st + qrow) * 2 + 1] : 0.f;
    float M = ms;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor(M, off, 64));
    if ((e & 63) == 0) red[e >> 6] = M;
    __syncthreads();
    M = fmaxf(red[0], red[1]);
    const float w = ms > -1e30f ? __expf(ms - M) : 0.f;
    ws[e] = w;
    float L = w * ls;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) L += __shfl_xor(L, off, 64);
    __syncthreads();
    if ((e & 63) == 0) red[e >> 6] = L;
    __syncthreads();
    L = red[0] + red[1];
    float acc = 0.f;
    #pragma unroll 8
    for (int s = 0; s < nsp; s++) acc += ws[s] * part_o[((size_t) s * st + qrow) * DS_HD + e];
    o[(size_t) qrow * DS_HD + e] = L > 0.f ? acc / L : 0.f;
}
// ps for ds_attn_split3: ~3 blocks per CU over 60 CUs, at least 2 tiles, capped by at_o
static inline int ds_a3_ps(int S, int heads) {
    const int target = (180 + heads - 1) / heads;
    int ps = (S + target - 1) / target;
    ps = (ps + DS_A3_TL - 1) / DS_A3_TL * DS_A3_TL;
    return ps < 2 * DS_A3_TL ? 2 * DS_A3_TL : ps;
}

// ------------------------------------------------- the N-card round ----
// x += the cards' partials p[0..QZ_NC-1] in card order, bit-identical on every card:
// x + (p0 + p1) at two cards, x + ((p0 + p1) + (p2 + p3)) at four
struct ds_parts { const float * p[QZ_NC]; };
// the exchange's consumer side, fused: signal this card's site flag first (its copies
// for the site are stream-ordered before the kernel), then wait every peer's flag for
// the site, then the sum. Signalling before waiting keeps two cards deadlock-free.
__global__ void __launch_bounds__(256) ds_xaddn(float * x, ds_parts P, int tot, ds_xsig S, int site,
                                              const unsigned * __restrict__ xf, const unsigned * __restrict__ tokp,
                                              int * __restrict__ xerr) {
    const unsigned tok = *tokp;
    if (blockIdx.x == 0 && threadIdx.x == 0) ds_xsig_set(S, site, tok);
    if (threadIdx.x == 0)
        #pragma unroll
        for (int k = 0; k < QZ_NC - 1; k++) ds_xwait_one(xf + k * DS_XSITES + site, tok, xerr);
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tot) return;
    if constexpr (QZ_NC == 2) x[i] = x[i] + (P.p[0][i] + P.p[1][i]);
    else x[i] = x[i] + ((P.p[0][i] + P.p[1][i]) + (P.p[2][i] + P.p[3][i]));
}
// the head merge's flag, set by the non-zero cards after their list copies: the copies
// are the card's last round work, so the signal has its own one-block kernel
__global__ void __launch_bounds__(64) ds_xflag(ds_xsig S, int site, const unsigned * __restrict__ tokp) {
    if (blockIdx.x == 0 && threadIdx.x == 0) ds_xsig_set(S, site, *tokp);
}
// every card's top-16 lists on card 0, in card order: card 0's own, then the staged copies
struct ds_lists {
    const float * tkv[QZ_NC]; const int * tki[QZ_NC]; const float * bas[QZ_NC];
    const float * tg[QZ_NC], * tsv[QZ_NC], * tsva[QZ_NC];
};
// a[j] for a runtime card j, without indexing the kernel argument
template <class T> __device__ __forceinline__ T ds_sel(const T (&a)[QZ_NC], int j) {
    T p = a[0];
    #pragma unroll
    for (int k = 1; k < QZ_NC; k++) if (j == k) p = a[k];
    return p;
}
// global top-16 merge of the cards' vocab shares, ordered by value, ties to the lower id.
// Card 0 only: waits every peer's head flag first (site DS_XSITES - 1 of its own array)
__global__ void __launch_bounds__(256) ds_top16_m(ds_lists L, int * out, const unsigned * __restrict__ xf,
                                                  const unsigned * __restrict__ tokp, int * __restrict__ xerr) {
    const unsigned tok = *tokp;
    if (threadIdx.x == 0)
        #pragma unroll
        for (int k = 0; k < QZ_NC - 1; k++) ds_xwait_one(xf + k * DS_XSITES + (DS_XSITES - 1), tok, xerr);
    __syncthreads();
    const int r = blockIdx.x, t = threadIdx.x;
    float v[1];
    int id[1];
    const int j = t / DS_TOPK, k = t % DS_TOPK;
    v[0] = j < QZ_NC ? ds_sel(L.tkv, j)[r * DS_TOPK + k] : -3e30f;
    id[0] = j < QZ_NC ? ds_sel(L.tki, j)[r * DS_TOPK + k] : 0x7fffffff;
    __shared__ float ov[DS_TOPK];
    __shared__ int oi[DS_TOPK];
    ds_tk_select(v, id, ov, oi);
    if (t < DS_TOPK) out[r * DS_TOPK + t] = oi[t];
}

// a candidate's bas: <raw_{i+1} * onorm, deq(head row)>, one wave, double accumulation
__device__ __forceinline__ float ds_bas_dot(const float * rr, const float * onorm, const unsigned char * hv,
                                            const unsigned short * hs, int lane) {
    double acc = 0.0;
    for (int e = lane; e < DS_H; e += 64) {
        const float rw = rr[e] * onorm[e];
        const float hd = (float) ((int8_t) hv[e]) * __half2float(__ushort_as_half(hs[e / 32]));
        acc += (double) rw * hd;
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) acc += __shfl_down(acc, off, 64);
    return (float) acc;                               // the host's sdot_s returns float
}
// each card's bas for the top-16 of its own vocab half; ds_bas_pick merges them
__global__ void __launch_bounds__(256) ds_chain_bas_l(const float * raw, const float * onorm, const int * ids, int id0,
                                                      const unsigned char * hv, const unsigned short * hs, float * bas) {
    const int w = blockIdx.x * 4 + (threadIdx.x >> 6), lane = threadIdx.x & 63;
    if (w >= (DS_T - 1) * DS_TOPK) return;
    const int i = w / DS_TOPK;
    const size_t r = (size_t) (ids[w] - id0);
    const float b = ds_bas_dot(raw + (size_t) (i + 1) * DS_H, onorm, hv + r * DS_H, hs + r * (DS_H / 32), lane);
    if (lane == 0) bas[w] = b;
}
// this card's top-16 TG / TSV rows, and the anchor's TSV row when its id is in its half
__global__ void __launch_bounds__(256) ds_rows_l(const float * TG, const float * TSV, const int * ids, int id0,
                                                 const int * anchorp, float * tg, float * tsv, float * tsva) {
    const int w = blockIdx.x, t = threadIdx.x;
    if (w < (DS_T - 1) * DS_TOPK) {
        const size_t r = (size_t) (ids[w] - id0);
        for (int e = t; e < DS_R; e += 256) tg[(size_t) w * DS_R + e] = TG[r * DS_R + e];
        for (int e = t; e < 2 * DS_R; e += 256) tsv[(size_t) w * 2 * DS_R + e] = TSV[r * 2 * DS_R + e];
    } else {
        const int anchor = *anchorp;
        if (anchor >= id0 && anchor < id0 + DS_V / QZ_NC) {
            const size_t r = (size_t) (anchor - id0);
            for (int e = t; e < 2 * DS_R; e += 256) tsva[e] = TSV[r * 2 * DS_R + e];
        }
    }
}

// ----------------------------------------------------------------- host ----
// the block-pass state on one card; the context rings live in qz_ds_ctx
// ---- the captured round ----
// All per-round scalars (anchor, tok, p0, S, wbase, aps, nsp) ride the pinned ids_h -> ids_d
// H2D copy at the start of every round and are read on device, so steady-state replay needs
// zero hipGraphExecKernelNodeSetParams calls. Only the DS_FL ds_attn_split3 nodes are tracked,
// so their gridDim.x updates on the rare round where nsp changes.
struct ds_gnode {
    hipGraphNode_t node = nullptr;
    hipKernelNodeParams p = {};
    void * argv[12] = {};
    unsigned long long val[12] = {};
};
// one card's captured chain, one nt variant: the graph, its exec, and the split-attention nodes.
// ok only when the capture, the instantiation and the node walk all succeeded
struct qz_ds_graph {
    hipGraph_t g = nullptr;
    hipGraphExec_t ex = nullptr;
    ds_gnode split[DS_FL];   // ds_attn_split3 nodes (gridDim.x patched only when nsp changes)
    int nsp_cur = 0;         // current gridDim.x of the exec's split nodes
    bool ok = false;
};

struct qz_ds_block {
    int dev = 0, card = 0;           // HIP ordinal, and the card index that picks this card's rows
    hipStream_t st = nullptr;
    qz_loader ld;                     // the draft's block, bridge and codebook tensors
    // per-layer Q8 planes
    const unsigned char * q_v[DS_FL] = {}, * o_v[DS_FL] = {}, * g_v[DS_FL] = {}, * u_v[DS_FL] = {}, * d_v[DS_FL] = {};
    const unsigned short * q_s[DS_FL] = {}, * o_s[DS_FL] = {}, * g_s[DS_FL] = {}, * u_s[DS_FL] = {}, * d_s[DS_FL] = {};
    // f32 bridge weights (converted from BF16 at load)
    const float * anorm[DS_FL] = {}, * pnorm[DS_FL] = {}, * onorm = nullptr, * qnw[DS_FL] = {};
    const float * Rl[DS_FL] = {}, * Wl[DS_FL] = {}, * P = nullptr, * Psv = nullptr, * b_gate = nullptr;
    const unsigned char * cb_v = nullptr;
    const unsigned short * cb_s = nullptr;
    // target emb / head planes + the tables
    const unsigned char * emb_v = nullptr;
    const unsigned short * emb_s = nullptr;
    const unsigned char * hh_v = nullptr;             // this card's head rows [dev V/NC, (dev + 1) V/NC)
    const unsigned short * hh_s = nullptr;
    float * bas_l = nullptr;                          // [T-1][16] bas of this card's half top-16 (tki)
    float * pbas[QZ_NC - 1] = {};                     // card 0: card j's (j >= 1) in slot j - 1
    float * TG = nullptr, * TSV = nullptr;             // this card's rows [dev V/NC, (dev + 1) V/NC) of [V][R], [V][2R]
    float * tg_l = nullptr, * tsv_l = nullptr, * tsva_l = nullptr;   // ds_rows_l's output: this card's top-16 rows and the anchor's
    float * ptg[QZ_NC - 1] = {}, * ptsv[QZ_NC - 1] = {}, * ptsva[QZ_NC - 1] = {};   // card 0: the other cards'

    float * tg_s = nullptr, * tsv_s = nullptr, * tsva_s = nullptr;   // card 0: ds_rows_pick's staged rows
    int * ids_h = nullptr;               // pinned: [DS_ID_N] ids, token, and per-round scalars (H2D each round)
    int * ids_d = nullptr;               // [DS_ID_N + 1]: the H2D metadata block, plus the give-up marker at DS_ID_N
    unsigned * xflag_mine = nullptr;    // [(NC - 1) slots][DS_XSITES] flags the peers set, per round's token
    ds_xsig xs = {};                    // the flag words this card sets in its peers
    int * xerr = nullptr;               // ids_d's tail: nonzero when an exchange wait gave up
    qz_ds_graph gr[2];                  // the captured chain, per nt variant (0: 8 rows, 1: DS_T)
    float * x = nullptr;                               // emb rows / resid stream [T][H]
    float * t1 = nullptr, * t2 = nullptr;  // [T][H] scratch
    unsigned char * q1 = nullptr;                     // [T][H] values
    float * s1 = nullptr;                             // [T][H/32] scales
    float * xa = nullptr;                              // [T][4096] q after gemv, roped
    float * kb = nullptr, * vb = nullptr;             // [T][hn*HD] block k / v
    float * sc = nullptr;                             // [T][NQ][DS_W + DS_T] scores
    float * att = nullptr;                             // [T][4096] attention out
    unsigned char * qq2 = nullptr;                    // [T][4096] values
    float * qs2 = nullptr;                             // [T][4096/32]
    float * fg = nullptr, * fu = nullptr;             // [T][FF]
    unsigned char * q3 = nullptr;                     // [T][FF] values
    float * s3 = nullptr;                              // [T][FF/32]
    float * z = nullptr;                               // [T][H]
    float * proj = nullptr;                            // [T][C]
    float * packed = nullptr;                          // [T][3R]
    float * msg = nullptr;                             // [T][R]
    float * delta = nullptr;                           // [T][H]
    float * rmsb = nullptr;                            // [T]
    float * stash_raw = nullptr;                        // [T][H] the last layer's u, copied before the bridge; the chain's raw input
    float * logits = nullptr;                          // [T][DS_V]
    int * cand = nullptr;                              // [T][DS_TOPK] rows 1..T-1 used
    float * hist_hdr = nullptr;                       // [T][DS_TOPK][H] dequanted cand head rows
    float * at_o = nullptr, * at_ml = nullptr;        // ds_attn_split3 partials
    float * tk_v = nullptr;                           // ds_top16_a partials
    // the N-card round: the exchange inboxes and the top-16 lists
    float * xin[2][QZ_NC - 1] = {};                   // [T][H] partials, slot k - 1 from card (card + k) % NC
    float * tkv = nullptr;                            // [T-1][16] this card's share's top-16 values
    int * tki = nullptr;                              // [T-1][16] ids
    float * ptkv[QZ_NC - 1] = {};                     // card 0: the other cards' values / ids
    int * ptki[QZ_NC - 1] = {};
    int * tk_i = nullptr;
};

// read a draft tensor as f32 (BF16 converted, F32 copied); the bridge tensors and norms
inline std::vector<float> ds_read_f32(qz_loader & ld, const qz_gguf & g, const char * path,
                                      const char * name, int64_t * out_ne0 = nullptr) {
    const int64_t i = ld.find(name);
    if (i < 0) { fprintf(stderr, "draft tensor missing: %s\n", name); exit(1); }
    const qz_dev_tensor & t = ld.ts[i];
    const int64_t n = t.ne0 * t.ne1;
    std::vector<float> f(n);
    FILE * fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    if (t.type == GGML_TYPE_F32) {
        fseek(fp, (long) ld.raw_off[i], SEEK_SET);
        if (fread(f.data(), 4, n, fp) != (size_t) n) { fprintf(stderr, "short read %s\n", name); exit(1); }
    } else if (t.type == GGML_TYPE_BF16) {
        std::vector<uint16_t> b(n);
        fseek(fp, (long) ld.raw_off[i], SEEK_SET);
        if (fread(b.data(), 2, n, fp) != (size_t) n) { fprintf(stderr, "short read %s\n", name); exit(1); }
        for (int64_t j = 0; j < n; j++) {
            uint32_t u = (uint32_t) b[j] << 16;
            memcpy(&f[j], &u, 4);
        }
    } else {
        fprintf(stderr, "ds_read_f32: %s is not F32/BF16 (type %d)\n", name, (int) t.type);
        exit(1);
    }
    fclose(fp);
    (void) g;
    if (out_ne0) *out_ne0 = t.ne0;
    return f;
}

// ------------------------------------------------------------- tables ----
// builds TG / TSV: out = alpha * (deq(A) * ks) @ B, A Q8_0, B f32; N % 64, K % 32
__global__ void __launch_bounds__(256) ds_tab_gemm(const unsigned char * av, const unsigned short * as, int64_t lda,
                                                   const float * ks, const float * B, float * out,
                                                   int N, int K, float alpha) {
    __shared__ float At[32][64 + 4];
    __shared__ float Bt[32][64];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int64_t m0 = (int64_t) blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;
    const int ar = t >> 2, ak = (t & 3) * 8;          // A load: row ar, k ak .. ak + 7
    const int bk = t >> 3, bn = (t & 7) * 8;          // B load: k bk, n bn .. bn + 7
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int64_t m = m0 + ar;
        const uint2 q = *(const uint2 *) (av + m * lda + k0 + ak);
        const float sc = __half2float(__ushort_as_half(as[m * (K / 32) + k0 / 32]));
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const int8_t qv = (int8_t) (((e < 4 ? q.x : q.y) >> (8 * (e & 3))) & 0xff);
            const float d = (float) qv * sc;
            At[ak + e][ar] = ks ? d * ks[k0 + ak + e] : d;
        }
        const float4 * bp = (const float4 *) (B + (size_t) (k0 + bk) * N + n0 + bn);
        *(float4 *) &Bt[bk][bn] = bp[0];
        *(float4 *) &Bt[bk][bn + 4] = bp[1];
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < 32; k++) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) { a[i] = At[k][ty * 4 + i]; b[i] = Bt[k][tx * 4 + i]; }
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float4 o = make_float4(alpha * acc[i][0], alpha * acc[i][1], alpha * acc[i][2], alpha * acc[i][3]);
        *(float4 *) (out + (size_t) (m0 + ty * 4 + i) * N + n0 + tx * 4) = o;
    }
}

// --------------------------------------------------------- load / free ----
// loads the block-pass tensors from the draft GGUF, then this card's half of TG / TSV.
// The codebook (read once per card here, then one anchor row per round) is one pinned host
// copy: card 0's load (first null) places it, the later cards share first's.
inline int qz_ds_block_load(qz_ds_block & d, qz_ds_ctx & cx, const char * draft,
                            const qz_dev_tensor * emb, const qz_dev_tensor * head_half, int card,
                            const qz_ds_block * first = nullptr) {
    d.dev = cx.dev;
    d.card = card;
    DS_CHECK(hipSetDevice(d.dev));
    qz_mem_scope mem("dspine");
    qz_gguf g;
    if (!g.open(draft)) { fprintf(stderr, "cannot open draft %s\n", draft); return 1; }
    static auto need_blk = [](const char * n) {
        int l = -1;
        if (sscanf(n, "blk.%d.", &l) != 1 || l < 0 || l >= DS_FL) {
            return !strcmp(n, "output_norm.weight") || !strcmp(n, "dspine_gate.bias") ||
                   !strcmp(n, "dspine_codebook.weight");
        }
        const char * suf = strchr(n + 4, '.');
        if (!suf) return false;
        const char * s = suf + 1;
        return !strcmp(s, "attn_q.weight") || !strcmp(s, "attn_q_norm.weight") ||
               !strcmp(s, "attn_norm.weight") || !strcmp(s, "attn_output.weight") ||
               !strcmp(s, "ffn_norm.weight") || !strcmp(s, "ffn_gate.weight") ||
               !strcmp(s, "ffn_up.weight") || !strcmp(s, "ffn_down.weight") ||
               !strcmp(s, "dspine_read.weight") || !strcmp(s, "dspine_write.weight");
    };
    static const bool cb_host = !qz_env_on("QZ_EMB_VRAM");
    static auto is_cb = [](const char * n) { return strcmp(n, "dspine_codebook.weight") == 0; };
    if (cb_host && first) d.ld.skip = [](const char * n) { return !need_blk(n) || is_cb(n); };
    else d.ld.skip = [](const char * n) { return !need_blk(n); };
    if (cb_host && !first) d.ld.host = is_cb;
    // this card's share of each layer: q rows (its heads), the o and down contraction
    // blocks, the gate / up rows; the round reads them at offset 0 with local strides
    d.ld.slice = [](const char * n, int c, int64_t, qz_slice & s) {
        s.rows.clear(); s.cols.clear();
        const char * suf = strncmp(n, "blk.", 4) == 0 ? strchr(n + 4, '.') : nullptr;
        if (!suf) return false;
        suf++;
        const int QWl = DS_NQ / QZ_NC * DS_HD, FF2 = DS_FF / QZ_NC;
        auto range = [](std::vector<int32_t> & v, int a, int k) { for (int i = 0; i < k; i++) v.push_back(a + i); };
        if (!strcmp(suf, "attn_q.weight")) range(s.rows, c * QWl, QWl);
        else if (!strcmp(suf, "attn_output.weight")) range(s.cols, c * QWl / 32, QWl / 32);
        else if (!strcmp(suf, "ffn_gate.weight") || !strcmp(suf, "ffn_up.weight")) range(s.rows, c * FF2, FF2);
        else if (!strcmp(suf, "ffn_down.weight")) range(s.cols, c * FF2 / 32, FF2 / 32);
        else return false;
        return true;
    };
    if (!d.ld.load(draft, g, d.dev, card)) return 1;
    if ((emb->type != GGML_TYPE_Q8_0 || emb->ne0 != DS_H || emb->ne1 != DS_V || (emb->vstride && emb->vstride != DS_H))) {
        fprintf(stderr, "qz_ds_block: the shared token_embd is not the dense [%d x %d] Q8_0 the drafter reads\n", DS_H, DS_V);
        return 1;
    }
    if ((head_half->type != GGML_TYPE_Q8_0 || head_half->ne0 != DS_H || head_half->ne1 != DS_V / QZ_NC ||
                      head_half->vstride != (int64_t) DS_H)) {
        fprintf(stderr, "qz_ds_block: the shared head half is not the [%d x %d] Q8_0 (row stride %d) the drafter reads\n",
                DS_H, DS_V / QZ_NC, (int) DS_H);
        return 1;
    }

    auto fd = [&](const char * n) -> const qz_dev_tensor & {
        const int64_t i = d.ld.find(n);
        if (i < 0) { fprintf(stderr, "draft tensor missing: %s\n", n); exit(1); }
        return d.ld.ts[i];
    };
    char n[80];
    auto upload_f32 = [&](const std::vector<float> & v) -> const float * {
        void * p = nullptr;
        DS_CHECK(qz_dmalloc(&p, v.size() * 4));
        DS_CHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
        return (const float *) p;
    };
    for (int l = 0; l < DS_FL; l++) {
        snprintf(n, sizeof(n), "blk.%d.attn_q.weight", l);
        d.q_v[l] = (const unsigned char *) fd(n).vals;   d.q_s[l] = (const unsigned short *) fd(n).scal;
        snprintf(n, sizeof(n), "blk.%d.attn_output.weight", l);
        d.o_v[l] = (const unsigned char *) fd(n).vals;   d.o_s[l] = (const unsigned short *) fd(n).scal;
        snprintf(n, sizeof(n), "blk.%d.ffn_gate.weight", l);
        d.g_v[l] = (const unsigned char *) fd(n).vals;   d.g_s[l] = (const unsigned short *) fd(n).scal;
        snprintf(n, sizeof(n), "blk.%d.ffn_up.weight", l);
        d.u_v[l] = (const unsigned char *) fd(n).vals;   d.u_s[l] = (const unsigned short *) fd(n).scal;
        snprintf(n, sizeof(n), "blk.%d.ffn_down.weight", l);
        d.d_v[l] = (const unsigned char *) fd(n).vals;   d.d_s[l] = (const unsigned short *) fd(n).scal;
        snprintf(n, sizeof(n), "blk.%d.attn_norm.weight", l);
        d.anorm[l] = upload_f32(ds_read_f32(d.ld, g, draft, n));
        snprintf(n, sizeof(n), "blk.%d.ffn_norm.weight", l);
        d.pnorm[l] = upload_f32(ds_read_f32(d.ld, g, draft, n));
        snprintf(n, sizeof(n), "blk.%d.attn_q_norm.weight", l);
        d.qnw[l] = upload_f32(ds_read_f32(d.ld, g, draft, n));
        snprintf(n, sizeof(n), "blk.%d.dspine_read.weight", l);
        d.Rl[l] = upload_f32(ds_read_f32(d.ld, g, draft, n));
        snprintf(n, sizeof(n), "blk.%d.dspine_write.weight", l);
        d.Wl[l] = upload_f32(ds_read_f32(d.ld, g, draft, n));
    }
    d.onorm = upload_f32(ds_read_f32(d.ld, g, draft, "output_norm.weight"));
    d.b_gate = upload_f32(ds_read_f32(d.ld, g, draft, "dspine_gate.bias"));
    {
        std::vector<float> P((size_t) 3 * DS_R * DS_C, 0.f);
        const char * parts[3] = { "dspine_gate.weight", "dspine_pred_gate.weight", "dspine_prev.weight" };
        for (int p = 0; p < 3; p++) {
            std::vector<float> t = ds_read_f32(d.ld, g, draft, parts[p]);
            memcpy(P.data() + (size_t) p * DS_R * DS_C, t.data(), t.size() * 4);
        }
        d.P = upload_f32(P);
        // Psv^T: [C][2R] with PsvT[c][o] = P[512 + o][c]
        std::vector<float> PsvT((size_t) DS_C * 2 * DS_R);
        for (int o = 0; o < 2 * DS_R; o++)
            for (int c = 0; c < DS_C; c++)
                PsvT[(size_t) c * 2 * DS_R + o] = P[(size_t) (DS_R + o) * DS_C + c];
        d.Psv = upload_f32(PsvT);
    }
    const qz_dev_tensor & cb = fd("dspine_codebook.weight");
    d.cb_v = cb_host && first ? first->cb_v : (const unsigned char *) cb.vals;
    d.cb_s = cb_host && first ? first->cb_s : (const unsigned short *) cb.scal;
    d.emb_v = (const unsigned char *) emb->vals;
    d.emb_s = (const unsigned short *) emb->scal;
    d.hh_v = (const unsigned char *) head_half->vals;
    d.hh_s = (const unsigned short *) head_half->scal;

    // TG / TSV: this card's vocab half of each table, rows [dev V/2, (dev + 1) V/2),
    // computed here from the head half, the codebook and the bridge weights
    {
        const int64_t wne0 = fd("blk.4.dspine_write.weight").ne0;
        if (wne0 != DS_R || fd("blk.4.dspine_write.weight").ne1 != DS_H || cb.ne0 != DS_C || cb.ne1 != DS_V ||
            (cb.vstride && cb.vstride != DS_C)) {
            fprintf(stderr, "qz_ds_block: dspine_write / dspine_codebook shapes differ from the drafter's\n");
            return 1;
        }
        const int V2 = DS_V / QZ_NC;
        DS_CHECK(qz_dmalloc((void **) &d.TG, (size_t) V2 * DS_R * 4, "tables"));
        DS_CHECK(qz_dmalloc((void **) &d.TSV, (size_t) V2 * 2 * DS_R * 4, "tables"));
        ds_tab_gemm<<<dim3(DS_R / 64, V2 / 64), 256>>>(d.hh_v, d.hh_s, DS_H, d.onorm, d.Wl[DS_FL - 1], d.TG,
                                                         DS_R, DS_H, 1.f);
        const size_t cro = (size_t) d.card * V2;      // this card's codebook rows
        ds_tab_gemm<<<dim3(2 * DS_R / 64, V2 / 64), 256>>>(d.cb_v + cro * DS_C, d.cb_s + cro * (DS_C / 32), DS_C,
                                                             nullptr, d.Psv, d.TSV, 2 * DS_R, DS_C, 32.f);
        DS_CHECK(hipGetLastError());
        DS_CHECK(hipDeviceSynchronize());
    }

    auto fz = [&](void ** p, size_t b) { DS_CHECK(qz_dmalloc(p, b)); DS_CHECK(hipMemset(*p, 0, b)); };
    fz((void **) &d.ids_d, (DS_ID_N + 1) * 4);        // ids, token, round scalars, and the give-up marker
    DS_CHECK(hipHostMalloc((void **) &d.ids_h, DS_ID_N * 4, hipHostMallocPortable | hipHostMallocCoherent));
    memset(d.ids_h, 0, DS_ID_N * 4);
    DS_CHECK(qz_xalloc((void **) &d.xflag_mine, (size_t) (QZ_NC - 1) * DS_XSITES * 4, d.card, "ds xflags"));
    fz((void **) &d.x, (size_t) DS_T * DS_H * 4);
    fz((void **) &d.t1, (size_t) 2 * DS_T * DS_H * 4);       // [2][T][H], the second plane holds the down gemv's K-chunk partials
    fz((void **) &d.t2, (size_t) DS_T * DS_H * 4);
    fz((void **) &d.q1, (size_t) DS_T * DS_H);
    fz((void **) &d.s1, (size_t) DS_T * (DS_H / 32) * 4);
    fz((void **) &d.xa, (size_t) DS_T * (DS_NQ * DS_HD) * 4);
    fz((void **) &d.kb, (size_t) DS_T * (DS_NKV / QZ_NC) * DS_HD * 4);
    fz((void **) &d.vb, (size_t) DS_T * (DS_NKV / QZ_NC) * DS_HD * 4);
    fz((void **) &d.sc, (size_t) DS_T * DS_NQ * (DS_W + DS_T) * 4);
    fz((void **) &d.att, (size_t) DS_T * (DS_NQ * DS_HD) * 4);
    fz((void **) &d.qq2, (size_t) DS_T * (DS_NQ * DS_HD));
    fz((void **) &d.qs2, (size_t) DS_T * (DS_NQ * DS_HD / 32) * 4);
    fz((void **) &d.fg, (size_t) DS_T * DS_FF * 4);
    fz((void **) &d.fu, (size_t) DS_T * DS_FF * 4);
    fz((void **) &d.q3, (size_t) DS_T * DS_FF);
    fz((void **) &d.s3, (size_t) DS_T * (DS_FF / 32) * 4);
    fz((void **) &d.z, (size_t) DS_T * DS_H * 4);
    fz((void **) &d.proj, (size_t) DS_T * DS_C * 4);
    fz((void **) &d.packed, (size_t) DS_T * 3 * DS_R * 4);
    fz((void **) &d.msg, (size_t) DS_T * DS_R * 4);
    fz((void **) &d.delta, (size_t) DS_T * DS_H * 4);
    fz((void **) &d.rmsb, (size_t) DS_T * 4);
    fz((void **) &d.stash_raw, (size_t) DS_T * DS_H * 4);
    fz((void **) &d.logits, (size_t) DS_T * DS_V * 4);
    fz((void **) &d.cand, (size_t) (DS_T - 1) * DS_TOPK * 4);
    fz((void **) &d.hist_hdr, (size_t) (DS_T - 1) * DS_TOPK * DS_H * 4);
    {
        const int nsp = (DS_W + DS_T + DS_AT_PS - 1) / DS_AT_PS, nch = (DS_V + DS_TK_CH - 1) / DS_TK_CH;
        fz((void **) &d.at_o, (size_t) nsp * DS_T * DS_NQ * DS_HD * 4);
        fz((void **) &d.at_ml, (size_t) nsp * DS_T * DS_NQ * 2 * 4);
        fz((void **) &d.tk_v, (size_t) (DS_T - 1) * nch * DS_TOPK * 4);
        fz((void **) &d.tk_i, (size_t) (DS_T - 1) * nch * DS_TOPK * 4);
    }
    for (int k = 0; k < QZ_NC - 1; k++) {
        fz((void **) &d.xin[0][k], (size_t) DS_T * DS_H * 4);
        fz((void **) &d.xin[1][k], (size_t) DS_T * DS_H * 4);
    }
    fz((void **) &d.tkv, (size_t) DS_T * DS_TOPK * 4);
    fz((void **) &d.tki, (size_t) DS_T * DS_TOPK * 4);
    fz((void **) &d.bas_l, (size_t) DS_T * DS_TOPK * 4);
    const size_t nr = (size_t) (DS_T - 1) * DS_TOPK;
    for (float ** p : { &d.tg_l, &d.tg_s }) fz((void **) p, nr * DS_R * 4);
    for (float ** p : { &d.tsv_l, &d.tsv_s }) fz((void **) p, nr * 2 * DS_R * 4);
    for (float ** p : { &d.tsva_l, &d.tsva_s }) fz((void **) p, 2 * DS_R * 4);
    for (int k = 0; k < QZ_NC - 1; k++) {        // card 0's staging of the other cards' lists
        fz((void **) &d.ptkv[k], (size_t) DS_T * DS_TOPK * 4);
        fz((void **) &d.ptki[k], (size_t) DS_T * DS_TOPK * 4);
        fz((void **) &d.pbas[k], (size_t) DS_T * DS_TOPK * 4);
        fz((void **) &d.ptg[k], nr * DS_R * 4);
        fz((void **) &d.ptsv[k], nr * 2 * DS_R * 4);
        fz((void **) &d.ptsva[k], 2 * DS_R * 4);
    }
    DS_CHECK(qz_card_stream(d.card, &d.st));
    printf("qz_ds_block: dev %d, block tensors %.2f GB\n", d.dev, d.ld.need_bytes / 1e9);
    return 0;
}

// card 0's view of every card's top-16 lists (ds_lists), card order
inline ds_lists ds_lists_of(const qz_ds_block & b) {
    ds_lists L;
    L.tkv[0] = b.tkv; L.tki[0] = b.tki; L.bas[0] = b.bas_l; L.tg[0] = b.tg_l; L.tsv[0] = b.tsv_l; L.tsva[0] = b.tsva_l;
    for (int j = 1; j < QZ_NC; j++) {
        L.tkv[j] = b.ptkv[j - 1]; L.tki[j] = b.ptki[j - 1]; L.bas[j] = b.pbas[j - 1];
        L.tg[j] = b.ptg[j - 1]; L.tsv[j] = b.ptsv[j - 1]; L.tsva[j] = b.ptsva[j - 1];
    }
    return L;
}

// one card's draft round chain, anchor to its top-16 lists (and the merge on card 0),
// issued on the card's own stream only: the same launches, per card, as the interleaved
// round always issued. The current device must be the card's; D reaches the peers'
// inboxes, flags and staging, cx the rings. This is what a captured round replays: the
// only per-round scalars are the anchor, p0 and wbase below, plus the exchange's token
// which rides the pinned ids word (the wrapper writes it) and needs no node updates.
// The exchange keeps the round's site numbering: layer l ships at sites 2l and 2l + 1,
// the head merge at DS_XSITES - 1, with the inbox slot the site's parity (the rounds
// always start at parity 0: ten sites per round flip it back).
inline void qz_ds_block_round2_card(int c, qz_ds_block & d, qz_ds_ctx & cx, qz_ds_block * D,
                                    int anchor, int p0, int wbase, int nt) {
    const int S = p0 - wbase + DS_T;
    const int H = DS_H, FF2 = DS_FF / QZ_NC, QWl = DS_NQ / QZ_NC * DS_HD, KVl = DS_NKV / QZ_NC * DS_HD, V2 = DS_V / QZ_NC;
    const size_t lh = H;
    hipStream_t s = d.st;
    auto ship = [&](int site) {      // t1's partials into every peer's inbox slot
        for (int k = 1; k < QZ_NC; k++) {
            const int p = (c + k) % QZ_NC;
            // a peer copy on this card's stream under p2p, a D2H and an H2D on the peer's
            // stream under the host link (qz_xdst, so p2p is unchanged)
            DS_CHECK(qz_xcopy(D[p].xin[site & 1][QZ_NC - 1 - k], p, qz_xdst(D[p].st), d.t1, c, s, (size_t) DS_T * H * 4));
        }
    };
    auto addn = [&](int site) {     // the copies are stream-ordered before the kernel, so
        ds_parts P;                  // it signals the site's flag before waiting the peers'
        for (int j = 0; j < QZ_NC; j++) {
            const int k = (j - c + QZ_NC) % QZ_NC;
            P.p[j] = k ? d.xin[site & 1][k - 1] : d.t1;
        }
        ds_xaddn<<<((size_t) DS_T * H + 255) / 256, 256, 0, s>>>(d.x, P, DS_T * H, d.xs, site,
                                                                d.xflag_mine, (const unsigned *) (d.ids_d + DS_ID_TOK), d.xerr);
    };
    DS_CHECK(hipMemcpyAsync(d.ids_d, d.ids_h, DS_ID_N * 4, hipMemcpyHostToDevice, s));
    ds_deq_rows<<<((size_t) DS_T * H + 255) / 256, 256, 0, s>>>(d.emb_v, d.emb_s, d.ids_d, d.x, DS_T, H);
    ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, d.anorm[0], d.t2, H, DS_EPS);
    ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
    for (int l = 0; l < DS_FL; l++) {
        ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, {
            { (const char *) d.q_v[l], (const __half *) d.q_s[l], QWl, d.xa, 0 },
            { (const char *) cx.k_v[l] + (size_t) c * KVl * lh, (const __half *) cx.k_s[l] + (size_t) c * KVl * (H / 32), KVl, d.kb, 0 },
            { (const char *) cx.v_v[l] + (size_t) c * KVl * lh, (const __half *) cx.v_s[l] + (size_t) c * KVl * (H / 32), KVl, d.vb, 0 } });
        ds_norm_rope<<<DS_T * DS_NQ / QZ_NC, 128, 0, s>>>(d.xa, d.qnw[l], cx.inv, DS_NQ / QZ_NC, DS_T, d.ids_d + DS_ID_P0);
        ds_norm_rope<<<DS_T * DS_NKV / QZ_NC, 128, 0, s>>>(d.kb, cx.knw[l], cx.inv, DS_NKV / QZ_NC, DS_T, d.ids_d + DS_ID_P0);
        const int aps = ds_a3_ps(S, DS_NKV / QZ_NC);
        const int nsp = (S + aps - 1) / aps;
        ds_attn_split3<<<dim3(nsp, DS_NKV / QZ_NC, (nt + 7) / 8), 256, 0, s>>>(d.xa, cx.ring_k[l], cx.ring_v[l], d.kb, d.vb,
                                                             d.ids_d, d.at_o, d.at_ml, DS_NQ / QZ_NC, DS_NKV / QZ_NC);
        ds_attn_comb3<<<DS_T * DS_NQ / QZ_NC, 128, 0, s>>>(d.at_o, d.at_ml, d.att, d.ids_d + DS_ID_NSP, DS_NQ / QZ_NC);
        ds_qrows<<<(DS_T * QWl / 32 + 7) / 8, 256, 0, s>>>(d.att, d.qq2, d.qs2, DS_T, QWl);
        ds_gemvR_launch(nt, s, d.qq2, d.qs2, QWl, QWl, {
            { (const char *) d.o_v[l], (const __half *) d.o_s[l], H, d.t1, 0 } });
        ship(2 * l);
        addn(2 * l);
        ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, d.pnorm[l], d.t2, H, DS_EPS);
        ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
        ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, {
            { (const char *) d.g_v[l], (const __half *) d.g_s[l], FF2, d.fg, 0 },
            { (const char *) d.u_v[l], (const __half *) d.u_s[l], FF2, d.fu, 0 } });
        ds_silu_mul<<<((size_t) DS_T * FF2 + 255) / 256, 256, 0, s>>>(d.fg, d.fu, DS_T * FF2);
        ds_qrows<<<(DS_T * FF2 / 32 + 7) / 8, 256, 0, s>>>(d.fg, d.q3, d.s3, DS_T, FF2);
        ds_gemvR_launch(nt, s, d.q3, d.s3, FF2, FF2, {
            { (const char *) d.d_v[l], (const __half *) d.d_s[l], H, d.t1, 0 } },
            2, (size_t) DS_T * H);
        ds_fold2<<<(DS_T * H + 255) / 256, 256, 0, s>>>(d.t1, DS_T * H);
        ship(2 * l + 1);
        addn(2 * l + 1);
        if (l + 1 == DS_FL)
            DS_CHECK(hipMemcpyAsync(d.stash_raw, d.x, (size_t) DS_T * DS_H * 4, hipMemcpyDeviceToDevice, s));
        ds_bz_b<<<DS_T, 256, 0, s>>>(d.x, d.z, d.rmsb, H);
        if (nt <= 8) ds_fgemvK4<8><<<1024 / 4, 256, 0, s>>>(d.z, d.Rl[l], d.proj, DS_C, H);
        else ds_fgemvK4<DS_T><<<1024 / 4, 256, 0, s>>>(d.z, d.Rl[l], d.proj, DS_C, H);
        ds_code_b<<<DS_T, 256, 0, s>>>(d.proj, d.cb_v, d.cb_s, d.ids_d, DS_C);
        if (nt <= 8) ds_fgemvK4<8><<<1536 / 4, 256, 0, s>>>(d.proj, d.P, d.packed, 3 * DS_R, DS_C);
        else ds_fgemvK4<DS_T><<<1536 / 4, 256, 0, s>>>(d.proj, d.P, d.packed, 3 * DS_R, DS_C);
        DS_CHECK(hipMemsetAsync(d.msg, 0, (size_t) DS_T * DS_R * 4, s));
        ds_gate_msg<<<(DS_T * DS_R + 255) / 256, 256, 0, s>>>(d.packed, d.b_gate, d.msg, DS_T);
        if (nt <= 8) ds_fgemvK4<8><<<5120 / 4, 256, 0, s>>>(d.msg, d.Wl[l], d.delta, H, DS_R);
        else ds_fgemvK4<DS_T><<<5120 / 4, 256, 0, s>>>(d.msg, d.Wl[l], d.delta, H, DS_R);
        ds_out_add<<<((size_t) DS_T * H + 255) / 256, 256, 0, s>>>(d.x, d.delta, d.rmsb, DS_T, H);
        const float * nx = l + 1 < DS_FL ? d.anorm[l + 1] : d.onorm;
        ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, nx, d.t2, H, DS_EPS);
        ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
    }
    // the head half's top-16; the non-zero cards ship theirs to card 0's staging and
    // raise the head flag, card 0 merges (its ds_top16_m waits the peers' flags)
    const int nch = (V2 + DS_TK_CH - 1) / DS_TK_CH;
    ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, { { (const char *) d.hh_v, (const __half *) d.hh_s, V2, d.logits, 0 } });
    ds_top16_a<<<dim3(nch, DS_T - 1), 256, 0, s>>>(d.logits + V2, d.tk_v, d.tk_i, V2, nch, c * V2);
    ds_top16_b<(((DS_V / QZ_NC + DS_TK_CH - 1) / DS_TK_CH) * DS_TOPK + 255) / 256><<<DS_T - 1, 256, 0, s>>>(
        d.tk_v, d.tk_i, d.tki, nch, d.tkv);
    ds_chain_bas_l<<<((DS_T - 1) * DS_TOPK + 3) / 4, 256, 0, s>>>(d.stash_raw, d.onorm, d.tki, c * V2,
                                                                  d.hh_v, d.hh_s, d.bas_l);
    ds_rows_l<<<(DS_T - 1) * DS_TOPK + 1, 256, 0, s>>>(d.TG, d.TSV, d.tki, c * V2, d.ids_d, d.tg_l, d.tsv_l, d.tsva_l);
    if (c) {
        const size_t nr = (size_t) (DS_T - 1) * DS_TOPK;
        hipStream_t dst = qz_xdst(D[0].st);   // the host link lands the H2D on card 0's stream
        DS_CHECK(qz_xcopy(D[0].ptkv[c - 1], 0, dst, d.tkv, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].ptki[c - 1], 0, dst, d.tki, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].pbas[c - 1], 0, dst, d.bas_l, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].ptg[c - 1], 0, dst, d.tg_l, c, s, nr * DS_R * 4));
        DS_CHECK(qz_xcopy(D[0].ptsv[c - 1], 0, dst, d.tsv_l, c, s, nr * 2 * DS_R * 4));
        DS_CHECK(qz_xcopy(D[0].ptsva[c - 1], 0, dst, d.tsva_l, c, s, 2 * DS_R * 4));   // every round: ds_rows_pick picks the anchor's half on device
        // the copies are this card's last round work, so the head flag has its own kernel
        hipLaunchKernelGGL(ds_xflag, dim3(1), dim3(64), 0, s, d.xs, DS_XSITES - 1, (const unsigned *) (d.ids_d + DS_ID_TOK));
    } else {
        ds_top16_m<<<DS_T - 1, 256, 0, s>>>(ds_lists_of(d), d.cand, d.xflag_mine,
                                           (const unsigned *) (d.ids_d + DS_ID_TOK), d.xerr);
    }
}

inline void qz_ds_graph_replay(qz_ds_graph & G, qz_ds_block & d, int nsp);

// fill the pinned per-round ids + token + scalar metadata word (copied H2D once per round)
inline void qz_ds_fill_ids(qz_ds_block & d, int anchor, int p0, int wbase, unsigned tok, int * nsp_out = nullptr) {
    const int S = p0 - wbase + DS_T;
    const int aps = ds_a3_ps(S, DS_NKV / QZ_NC);
    const int nsp = (S + aps - 1) / aps;
    d.ids_h[0] = anchor;
    for (int t = 1; t < DS_T; t++) d.ids_h[t] = 248070;
    d.ids_h[DS_ID_TOK] = (int) tok;
    d.ids_h[DS_ID_P0] = p0;
    d.ids_h[DS_ID_S] = S;
    d.ids_h[DS_ID_WBASE] = wbase;
    d.ids_h[DS_ID_APS] = aps;
    d.ids_h[DS_ID_NSP] = nsp;
    if (nsp_out) *nsp_out = nsp;
}

// host-link fallback: same kernels and token-flag exchange, interleaved across cards at
// each exchange site so qz_xcopy's H2D staging on the peer's stream never queues ahead of
// the peer's producer work for an earlier site.
inline void qz_ds_block_round2_host(qz_ds_block * D, qz_ds_ctx * CX, int p0, int wbase, int nt) {
    const int S = p0 - wbase + DS_T;
    const int H = DS_H, FF2 = DS_FF / QZ_NC, QWl = DS_NQ / QZ_NC * DS_HD, KVl = DS_NKV / QZ_NC * DS_HD, V2 = DS_V / QZ_NC;
    const size_t lh = H;
    const int aps = ds_a3_ps(S, DS_NKV / QZ_NC);
    const int nsp = (S + aps - 1) / aps;
    auto ship = [&](int c, int site) {
        qz_ds_block & d = D[c];
        for (int k = 1; k < QZ_NC; k++) {
            const int p = (c + k) % QZ_NC;
            DS_CHECK(qz_xcopy(D[p].xin[site & 1][QZ_NC - 1 - k], p, qz_xdst(D[p].st), d.t1, c, d.st, (size_t) DS_T * H * 4));
        }
    };
    auto addn = [&](int c, int site) {
        qz_ds_block & d = D[c];
        ds_parts P;
        for (int j = 0; j < QZ_NC; j++) {
            const int k = (j - c + QZ_NC) % QZ_NC;
            P.p[j] = k ? d.xin[site & 1][k - 1] : d.t1;
        }
        ds_xaddn<<<((size_t) DS_T * H + 255) / 256, 256, 0, d.st>>>(d.x, P, DS_T * H, d.xs, site,
                                                                   d.xflag_mine, (const unsigned *) (d.ids_d + DS_ID_TOK), d.xerr);
    };
    for (int c = 0; c < QZ_NC; c++) {
        qz_ds_block & d = D[c]; hipStream_t s = d.st;
        DS_CHECK(hipSetDevice(d.dev));
        DS_CHECK(hipMemcpyAsync(d.ids_d, d.ids_h, DS_ID_N * 4, hipMemcpyHostToDevice, s));
        ds_deq_rows<<<((size_t) DS_T * H + 255) / 256, 256, 0, s>>>(d.emb_v, d.emb_s, d.ids_d, d.x, DS_T, H);
        ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, d.anorm[0], d.t2, H, DS_EPS);
        ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
    }
    for (int l = 0; l < DS_FL; l++) {
        for (int c = 0; c < QZ_NC; c++) {
            qz_ds_block & d = D[c]; qz_ds_ctx & cx = CX[c]; hipStream_t s = d.st;
            DS_CHECK(hipSetDevice(d.dev));
            ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, {
                { (const char *) d.q_v[l], (const __half *) d.q_s[l], QWl, d.xa, 0 },
                { (const char *) cx.k_v[l] + (size_t) c * KVl * lh, (const __half *) cx.k_s[l] + (size_t) c * KVl * (H / 32), KVl, d.kb, 0 },
                { (const char *) cx.v_v[l] + (size_t) c * KVl * lh, (const __half *) cx.v_s[l] + (size_t) c * KVl * (H / 32), KVl, d.vb, 0 } });
            ds_norm_rope<<<DS_T * DS_NQ / QZ_NC, 128, 0, s>>>(d.xa, d.qnw[l], cx.inv, DS_NQ / QZ_NC, DS_T, d.ids_d + DS_ID_P0);
            ds_norm_rope<<<DS_T * DS_NKV / QZ_NC, 128, 0, s>>>(d.kb, cx.knw[l], cx.inv, DS_NKV / QZ_NC, DS_T, d.ids_d + DS_ID_P0);
            ds_attn_split3<<<dim3(nsp, DS_NKV / QZ_NC, (nt + 7) / 8), 256, 0, s>>>(d.xa, cx.ring_k[l], cx.ring_v[l], d.kb, d.vb,
                                                                 d.ids_d, d.at_o, d.at_ml, DS_NQ / QZ_NC, DS_NKV / QZ_NC);
            ds_attn_comb3<<<DS_T * DS_NQ / QZ_NC, 128, 0, s>>>(d.at_o, d.at_ml, d.att, d.ids_d + DS_ID_NSP, DS_NQ / QZ_NC);
            ds_qrows<<<(DS_T * QWl / 32 + 7) / 8, 256, 0, s>>>(d.att, d.qq2, d.qs2, DS_T, QWl);
            ds_gemvR_launch(nt, s, d.qq2, d.qs2, QWl, QWl, {
                { (const char *) d.o_v[l], (const __half *) d.o_s[l], H, d.t1, 0 } });
        }
        for (int c = 0; c < QZ_NC; c++) { DS_CHECK(hipSetDevice(D[c].dev)); ship(c, 2 * l); }
        for (int c = 0; c < QZ_NC; c++) {
            qz_ds_block & d = D[c]; hipStream_t s = d.st;
            DS_CHECK(hipSetDevice(d.dev));
            addn(c, 2 * l);
            ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, d.pnorm[l], d.t2, H, DS_EPS);
            ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
            ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, {
                { (const char *) d.g_v[l], (const __half *) d.g_s[l], FF2, d.fg, 0 },
                { (const char *) d.u_v[l], (const __half *) d.u_s[l], FF2, d.fu, 0 } });
            ds_silu_mul<<<((size_t) DS_T * FF2 + 255) / 256, 256, 0, s>>>(d.fg, d.fu, DS_T * FF2);
            ds_qrows<<<(DS_T * FF2 / 32 + 7) / 8, 256, 0, s>>>(d.fg, d.q3, d.s3, DS_T, FF2);
            ds_gemvR_launch(nt, s, d.q3, d.s3, FF2, FF2, {
                { (const char *) d.d_v[l], (const __half *) d.d_s[l], H, d.t1, 0 } },
                2, (size_t) DS_T * H);
            ds_fold2<<<(DS_T * H + 255) / 256, 256, 0, s>>>(d.t1, DS_T * H);
        }
        for (int c = 0; c < QZ_NC; c++) { DS_CHECK(hipSetDevice(D[c].dev)); ship(c, 2 * l + 1); }
        for (int c = 0; c < QZ_NC; c++) {
            qz_ds_block & d = D[c]; hipStream_t s = d.st;
            DS_CHECK(hipSetDevice(d.dev));
            addn(c, 2 * l + 1);
            if (l + 1 == DS_FL)
                DS_CHECK(hipMemcpyAsync(d.stash_raw, d.x, (size_t) DS_T * DS_H * 4, hipMemcpyDeviceToDevice, s));
            ds_bz_b<<<DS_T, 256, 0, s>>>(d.x, d.z, d.rmsb, H);
            if (nt <= 8) ds_fgemvK4<8><<<1024 / 4, 256, 0, s>>>(d.z, d.Rl[l], d.proj, DS_C, H);
            else ds_fgemvK4<DS_T><<<1024 / 4, 256, 0, s>>>(d.z, d.Rl[l], d.proj, DS_C, H);
            ds_code_b<<<DS_T, 256, 0, s>>>(d.proj, d.cb_v, d.cb_s, d.ids_d, DS_C);
            if (nt <= 8) ds_fgemvK4<8><<<1536 / 4, 256, 0, s>>>(d.proj, d.P, d.packed, 3 * DS_R, DS_C);
            else ds_fgemvK4<DS_T><<<1536 / 4, 256, 0, s>>>(d.proj, d.P, d.packed, 3 * DS_R, DS_C);
            DS_CHECK(hipMemsetAsync(d.msg, 0, (size_t) DS_T * DS_R * 4, s));
            ds_gate_msg<<<(DS_T * DS_R + 255) / 256, 256, 0, s>>>(d.packed, d.b_gate, d.msg, DS_T);
            if (nt <= 8) ds_fgemvK4<8><<<5120 / 4, 256, 0, s>>>(d.msg, d.Wl[l], d.delta, H, DS_R);
            else ds_fgemvK4<DS_T><<<5120 / 4, 256, 0, s>>>(d.msg, d.Wl[l], d.delta, H, DS_R);
            ds_out_add<<<((size_t) DS_T * H + 255) / 256, 256, 0, s>>>(d.x, d.delta, d.rmsb, DS_T, H);
            const float * nx = l + 1 < DS_FL ? d.anorm[l + 1] : d.onorm;
            ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, nx, d.t2, H, DS_EPS);
            ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
        }
    }
    const int nch = (V2 + DS_TK_CH - 1) / DS_TK_CH;
    for (int c = 0; c < QZ_NC; c++) {
        qz_ds_block & d = D[c]; hipStream_t s = d.st;
        DS_CHECK(hipSetDevice(d.dev));
        ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, { { (const char *) d.hh_v, (const __half *) d.hh_s, V2, d.logits, 0 } });
        ds_top16_a<<<dim3(nch, DS_T - 1), 256, 0, s>>>(d.logits + V2, d.tk_v, d.tk_i, V2, nch, c * V2);
        ds_top16_b<(((DS_V / QZ_NC + DS_TK_CH - 1) / DS_TK_CH) * DS_TOPK + 255) / 256><<<DS_T - 1, 256, 0, s>>>(
            d.tk_v, d.tk_i, d.tki, nch, d.tkv);
        ds_chain_bas_l<<<((DS_T - 1) * DS_TOPK + 3) / 4, 256, 0, s>>>(d.stash_raw, d.onorm, d.tki, c * V2,
                                                                      d.hh_v, d.hh_s, d.bas_l);
        ds_rows_l<<<(DS_T - 1) * DS_TOPK + 1, 256, 0, s>>>(d.TG, d.TSV, d.tki, c * V2, d.ids_d, d.tg_l, d.tsv_l, d.tsva_l);
    }
    const size_t nr = (size_t) (DS_T - 1) * DS_TOPK;
    for (int c = 1; c < QZ_NC; c++) {
        qz_ds_block & d = D[c]; hipStream_t s = d.st;
        DS_CHECK(hipSetDevice(d.dev));
        hipStream_t dst = qz_xdst(D[0].st);
        DS_CHECK(qz_xcopy(D[0].ptkv[c - 1], 0, dst, d.tkv, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].ptki[c - 1], 0, dst, d.tki, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].pbas[c - 1], 0, dst, d.bas_l, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].ptg[c - 1], 0, dst, d.tg_l, c, s, nr * DS_R * 4));
        DS_CHECK(qz_xcopy(D[0].ptsv[c - 1], 0, dst, d.tsv_l, c, s, nr * 2 * DS_R * 4));
        DS_CHECK(qz_xcopy(D[0].ptsva[c - 1], 0, dst, d.tsva_l, c, s, 2 * DS_R * 4));
        hipLaunchKernelGGL(ds_xflag, dim3(1), dim3(64), 0, s, d.xs, DS_XSITES - 1, (const unsigned *) (d.ids_d + DS_ID_TOK));
    }
    DS_CHECK(hipSetDevice(D[0].dev));
    ds_top16_m<<<DS_T - 1, 256, 0, D[0].st>>>(ds_lists_of(D[0]), D[0].cand, D[0].xflag_mine,
                                             (const unsigned *) (D[0].ids_d + DS_ID_TOK), D[0].xerr);
}

// the N-card block round. Card c owns 1/NC of the heads, FFN rows and head rows; the
// o / down partials are summed on every card and the chain inputs end on card 0.
// tok is the round's exchange token (monotonic across rounds): the pinned ids word carries
// it and all per-round scalars to the device, so captured replays need no SetParams unless
// ds_attn_split3's grid (nsp) changes.
inline void qz_ds_block_round2(qz_ds_block * D, qz_ds_ctx * CX, int anchor, int p0, int wbase, unsigned tok,
                               int nt = DS_T) {
    int nsp = 1;
    for (int c = 0; c < QZ_NC; c++) qz_ds_fill_ids(D[c], anchor, p0, wbase, tok, &nsp);
    if (qz_link == QZ_LINK_HOST) {
        qz_ds_block_round2_host(D, CX, p0, wbase, nt);
        return;
    }
    const int v = nt <= 8 ? 0 : 1;      // the captured variant, when every card has one
    bool replay = true;
    for (int c = 0; c < QZ_NC; c++) replay = replay && D[c].gr[v].ok;
    for (int c = 0; c < QZ_NC; c++) {
        DS_CHECK(hipSetDevice(D[c].dev));
        if (replay) qz_ds_graph_replay(D[c].gr[v], D[c], nsp);
        else qz_ds_block_round2_card(c, D[c], CX[c], D, anchor, p0, wbase, nt);
    }
}

// the ids word for a warm-up round (anchor 0, position 0): the stream must be idle and
// every card runs one, since the exchange's flags must answer each other
inline void qz_ds_warm_ids(qz_ds_block & d, unsigned tok) {
    qz_ds_fill_ids(d, 0, 0, 0, tok);
}

// capture one card's chain for nt rows: the body under stream capture (it does not
// execute, so the arguments may be the warm-up's), then record the DS_FL split-attention
// nodes (the only nodes whose gridDim.x can change across rounds). The stream must be
// idle and the current device the card's. Returns G.ok.
inline bool qz_ds_graph_capture(qz_ds_graph & G, int c, qz_ds_block & d, qz_ds_ctx & cx, qz_ds_block * D, int nt) {
    auto cleanup = [&]() {
        if (G.ex) { (void) hipGraphExecDestroy(G.ex); G.ex = nullptr; }
        if (G.g) { (void) hipGraphDestroy(G.g); G.g = nullptr; }
        G.nsp_cur = 0;
        G.ok = false;
    };
    hipError_t e = hipStreamBeginCapture(d.st, hipStreamCaptureModeGlobal);
    if (e != hipSuccess) {
        fprintf(stderr, "qz_ds_block: card %d: capture begin failed: %s, the draft stays on direct launches\n", c, hipGetErrorString(e));
        return false;
    }
    qz_ds_block_round2_card(c, d, cx, D, 0, 0, 0, nt);
    e = hipStreamEndCapture(d.st, &G.g);
    if (e != hipSuccess || !G.g) {
        fprintf(stderr, "qz_ds_block: card %d: capture end failed: %s, the draft stays on direct launches\n", c, hipGetErrorString(e));
        hipGraph_t gx = nullptr;
        (void) hipStreamEndCapture(d.st, &gx);   // detach
        if (gx) (void) hipGraphDestroy(gx);
        cleanup();
        return false;
    }
    if (hipGraphInstantiateWithFlags(&G.ex, G.g, 0) != hipSuccess) {
        fprintf(stderr, "qz_ds_block: card %d: instantiate failed: %s, the draft stays on direct launches\n", c, hipGetErrorString(hipGetLastError()));
        cleanup();
        return false;
    }
    size_t nn = 0;
    if (hipGraphGetNodes(G.g, nullptr, &nn) != hipSuccess) { cleanup(); return false; }
    std::vector<hipGraphNode_t> nodes(nn);
    if (hipGraphGetNodes(G.g, nodes.data(), &nn) != hipSuccess) { cleanup(); return false; }
    int n_split = 0;
    for (size_t i = 0; i < nn; i++) {
        hipGraphNodeType ty;
        if (hipGraphNodeGetType(nodes[i], &ty) != hipSuccess || ty != hipGraphNodeTypeKernel) continue;
        hipKernelNodeParams p = {};
        void * kp[12];
        p.kernelParams = kp;
        if (hipGraphKernelNodeGetParams(nodes[i], &p) != hipSuccess) continue;
        if (p.func != (void *) ds_attn_split3) continue;
        if (n_split >= DS_FL) {
            fprintf(stderr, "qz_ds_block: card %d: too many split-attention nodes in capture, the draft stays on direct launches\n", c);
            cleanup();
            return false;
        }
        ds_gnode & n = G.split[n_split++];
        n.node = nodes[i];
        n.p = p;
        n.p.kernelParams = n.argv;
        void ** ap = p.kernelParams;   // the API's argument-pointer array, not the caller's
        for (int a = 0; a < 10; a++) {
            memcpy(&n.val[a], ap[a], sizeof(n.val[a]));
            n.argv[a] = &n.val[a];
        }
    }
    if (n_split != DS_FL) {
        fprintf(stderr, "qz_ds_block: card %d: the capture found %d split-attention nodes (want %d), "
                        "the draft stays on direct launches\n", c, n_split, DS_FL);
        cleanup();
        return false;
    }
    G.nsp_cur = (int) G.split[0].p.gridDim.x;
    G.ok = true;
    return true;
}

// replay one round on one card: zero SetParams in steady state (all scalars ride ids_h -> ids_d),
// patching ds_attn_split3's gridDim.x only on the rare round where nsp changes.
inline void qz_ds_graph_replay(qz_ds_graph & G, qz_ds_block & d, int nsp) {
    if (nsp != G.nsp_cur) {
        for (int i = 0; i < DS_FL; i++) {
            G.split[i].p.gridDim.x = nsp;
            DS_CHECK(hipGraphExecKernelNodeSetParams(G.ex, G.split[i].node, &G.split[i].p));
        }
        G.nsp_cur = nsp;
    }
    DS_CHECK(hipGraphLaunch(G.ex, d.st));
}

// ------------------------------------------------- the chain on device ----
// the greedy draft chain on card 0: sort candidates, bas, then walk the positions
__global__ void __launch_bounds__(64) ds_cand_sort(int * cand) {
    const int i = threadIdx.x;
    if (i >= DS_T - 1) return;
    int * c = cand + i * DS_TOPK;
    for (int a = 1; a < DS_TOPK; a++) {
        const int v = c[a];
        int b = a - 1;
        while (b >= 0 && c[b] > v) { c[b + 1] = c[b]; b--; }
        c[b + 1] = v;
    }
}
// each candidate's bas from the card whose share holds it; the others' lists are copied to card 0
__global__ void __launch_bounds__(128) ds_bas_pick(const int * cand, ds_lists L, float * bas) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= (DS_T - 1) * DS_TOPK) return;
    const int r = w / DS_TOPK * DS_TOPK, id = cand[w];
    float v = 0.f;
    for (int k = 0; k < DS_TOPK; k++)
        #pragma unroll
        for (int j = 0; j < QZ_NC; j++)
            if (L.tki[j][r + k] == id) v = L.bas[j][r + k];
    bas[w] = v;
}
// TG / TSV rows in sorted-candidate order, plus the anchor's TSV row, for ds_chain_walk
__global__ void __launch_bounds__(256) ds_rows_pick(const int * cand, int anchor, ds_lists L,
                                                    float * tg, float * tsv, float * tsva) {
    const int w = blockIdx.x, t = threadIdx.x;
    if (w < (DS_T - 1) * DS_TOPK) {
        const int r = w / DS_TOPK * DS_TOPK, id = cand[w];
        int k = r, src = 0;
        for (int i = 0; i < DS_TOPK; i++)
            #pragma unroll
            for (int j = 0; j < QZ_NC; j++)
                if (L.tki[j][r + i] == id) { k = r + i; src = j; }
        const float * sg = ds_sel(L.tg, src) + (size_t) k * DS_R, * ss = ds_sel(L.tsv, src) + (size_t) k * 2 * DS_R;
        for (int e = t; e < DS_R; e += 256) tg[(size_t) w * DS_R + e] = sg[e];
        for (int e = t; e < 2 * DS_R; e += 256) tsv[(size_t) w * 2 * DS_R + e] = ss[e];
    } else {
        const float * sa = ds_sel(L.tsva, min(anchor / (DS_V / QZ_NC), QZ_NC - 1));
        for (int e = t; e < 2 * DS_R; e += 256) tsva[e] = sa[e];
    }
}
// TG / TSV are ds_rows_pick's tables in candidate order and tsva the anchor's TSV row
__global__ void __launch_bounds__(512) ds_chain_walk(const float * bas, const int * cand, const float * rmsb,
                                                     const float * packed, const float * bg, const float * TG,
                                                     const float * TSV, int anchor, int * drafts,
                                                     const float * u = nullptr, float invT = 1.f,
                                                     float * qall = nullptr,
                                                     const float * tsva = nullptr) {
    // with u set, position i samples from softmax(sc / T) with u[i] and writes q to qall;
    // with u == nullptr it takes the greedy argmax.
    __shared__ float m[DS_R];
    __shared__ float sc[DS_TOPK];
    __shared__ int jsel;
    const int tid = threadIdx.x, g = tid >> 5, l = tid & 31;          // 16 groups of 32
    int jprev = 0;
    for (int i = 0; i < DS_T - 1; i++) {
        const float * tsv = i == 0 ? tsva : TSV + ((size_t) (i - 1) * DS_TOPK + jprev) * 2 * DS_R;
        const float * q = packed + (size_t) (i + 1) * 3 * DS_R;
        for (int r = tid; r < DS_R; r += 512)
            m[r] = 1.f / (1.f + expf(-(q[r] + tsv[r] + bg[r]))) * tsv[DS_R + r];
        __syncthreads();
        const float * tg = TG + ((size_t) i * DS_TOPK + g) * DS_R;
        double a = 0.0;
        for (int r = l; r < DS_R; r += 32) a += (double) m[r] * tg[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down(a, off, 32);
        if (l == 0) sc[g] = __fadd_rn(bas[i * DS_TOPK + g], __fmul_rn(rmsb[i + 1], (float) a));
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float best = sc[0];
            for (int j = 1; j < DS_TOPK; j++) if (sc[j] > best) { best = sc[j]; bj = j; }
            if (u) {
                float w[DS_TOPK];
                double sum = 0.0;
                for (int j = 0; j < DS_TOPK; j++) { w[j] = expf((sc[j] - best) * invT); sum += w[j]; }
                const double tgt = sum * u[i];
                double run = 0.0;
                bj = DS_TOPK - 1;
                for (int j = 0; j < DS_TOPK; j++) { run += w[j]; if (run >= tgt) { bj = j; break; } }
                for (int j = 0; j < DS_TOPK; j++) qall[i * DS_TOPK + j] = (float) (w[j] / sum);
            }
            jsel = bj;
            drafts[i] = cand[i * DS_TOPK + bj];
        }
        __syncthreads();
        jprev = jsel;
        __syncthreads();
    }
}

// the chain walk on card 0, after ds_cand_sort and the bas: stage table rows, then walk
inline void ds_walk(qz_ds_block & b, const float * bas, int anchor, int * drafts, const float * u = nullptr,
                    float invT = 1.f, float * qall = nullptr) {
    ds_rows_pick<<<(DS_T - 1) * DS_TOPK + 1, 256, 0, b.st>>>(b.cand, anchor, ds_lists_of(b), b.tg_s, b.tsv_s, b.tsva_s);
    ds_chain_walk<<<1, 512, 0, b.st>>>(bas, b.cand, b.rmsb, b.packed, b.b_gate, b.tg_s, b.tsv_s, anchor, drafts,
                                       u, invT, qall, b.tsva_s);
}
