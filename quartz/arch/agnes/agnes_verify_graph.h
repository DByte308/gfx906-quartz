#pragma once
#pragma clang fp contract(off)

// High-Occupancy HIP-Graph Batched Verify Engine (M = 2, 3) for Agnes-3.1-Pro (TP4 on 4x MI50).
// - Zero software qz_grid_barriers, 4-8 waves/SIMD across all weight-shared GEMVs
// - Weight-shared HC, GDN, QSA, Router, Shared-MLP (including sh_down!), and LM Head across all M tokens
// - Expert-Deduplicated Routed MoE (reads each unique active MXFP4 expert ONCE across all M tokens!)
// - 100% lossless, 100% bit-exact greedy equivalence (sha=49296e7655c8b75c).

#include "agnes_hparams.h"
#include "agnes_cycle.h"
#include "agnes_verify.h"
#include "agnes_decode_graph.h"
#include "agnes_decode_opt.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace agnes {

struct ag_vg_params {
    int32_t  toks[VER_M];
    int32_t  pos0;
    uint32_t base_xs;
    uint32_t hm_seq;
    int32_t  want_logits;
};

struct ag_vg_dedup {
    int32_t u_cnt;
    int32_t u_eids[VER_M * TOP_K];
    uint8_t u_mask[VER_M * TOP_K];
    int8_t  u_slot[VER_M * TOP_K * VER_M];
};

__device__ __forceinline__ float ag_vg_sigm_fast(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634f));
}

__device__ __forceinline__ float ag_vg_silu_fast(float x) {
    return x * ag_vg_sigm_fast(x);
}

template <int M>
__device__ __forceinline__ void ag_vg_stage_q8_2560(
    int tid,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs,
    int8_t * s_aq,
    float  * s_as
) {
    constexpr int N4 = (M * D) / 16;
    constexpr int NS = M * 96;
    const uint4 * src4 = reinterpret_cast<const uint4 *>(qv);
    uint4 * dst4 = reinterpret_cast<uint4 *>(s_aq);
    #pragma unroll 1
    for (int i = tid; i < N4; i += 256) dst4[i] = src4[i];
    #pragma unroll 1
    for (int i = tid; i < NS; i += 256) s_as[i] = qs[i];
}

// Inline bit-exact M-token weight-sharing Q8_0 row dot for K=2560 (reads weight ONCE for all M tokens!)
template <int M>
__device__ __forceinline__ void ag_vg_dot_2560_m(
    const int8_t * wv, const __half * ws, int row,
    const int8_t * aq_base, const float * as_base, int lane,
    float (&out)[M]
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * D), (short) 0, D, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (D / 32)), (short) 0, D / 16, 0x00027000);
    if constexpr (M <= 4) {
        qz_v4u w[3];
        unsigned short sh[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            w[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(c * 1024 + lane * 16), 0, 3));
            sh[c] = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((c * 32 + k32) * 2), 0, 3);
        }
        asm volatile ("" : "+v"(w[0].x) : "v"(w[2].w), "v"(sh[2]));
        float acc_lo[M] = {}, acc_hi[M] = {};
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const bool ok = (c < 2) || (lane < 32);
            if (ok) {
                const float sw = __half2float(__ushort_as_half(sh[c]));
                const int boff = c * 1024 + lane * 16;
                const int soff = c * 32 + k32;
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 a = *(const uint4 *)(aq_base + m * D + boff);
                    const float sa = as_base[m * 96 + soff];
                    int d = 0;
                    DOT4(d, w[c].x, a.x); DOT4(d, w[c].y, a.y); DOT4(d, w[c].z, a.z); DOT4(d, w[c].w, a.w);
                    d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                    const float term = float(d) * sw * sa;
                    if ((c & 1) == 0) acc_lo[m] += term;
                    else              acc_hi[m] += term;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) out[m] = qz_wsum_even32_exact(acc_lo[m] + acc_hi[m]);
    } else {
        // Low-VGPR 1-flight path for M>4: exact chunk order (0, 2, 1) -> bit-exact (term0+term2)+term1 at low VGPRs!
        float acc[M] = {};
        constexpr int c_ord[3] = { 0, 2, 1 };
        #pragma unroll 1
        for (int ci = 0; ci < 3; ++ci) {
            const int c = c_ord[ci];
            const bool ok = (c < 2) || (lane < 32);
            if (ok) {
                const int boff = c * 1024 + lane * 16;
                const int soff = c * 32 + k32;
                const qz_v4u w = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(boff), 0, 3));
                const unsigned short sh = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned(soff * 2), 0, 3);
                const float sw = __half2float(__ushort_as_half(sh));
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 a = *(const uint4 *)(aq_base + m * D + boff);
                    const float sa = as_base[m * 96 + soff];
                    int d = 0;
                    DOT4(d, w.x, a.x); DOT4(d, w.y, a.y); DOT4(d, w.z, a.z); DOT4(d, w.w, a.w);
                    d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                    acc[m] += float(d) * sw * sa;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) out[m] = qz_wsum_even32_exact(acc[m]);
    }
}

// Low-VGPR LDS-staged M-token Q8_0 row dot for K=2560 (1 chunk in flight, exact chunk order 0,2,1!)
template <int M>
__device__ __forceinline__ void ag_vg_dot_2560_m_lds(
    const int8_t * wv, const __half * ws, int row,
    const int8_t * s_aq, const float * s_as, int lane,
    float (&out)[M]
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * D), (short) 0, D, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (D / 32)), (short) 0, D / 16, 0x00027000);
    if constexpr (M <= 4) {
        qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(0 * 1024 + lane * 16), 0, 3));
        const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((0 * 32 + k32) * 2), 0, 3);
        const qz_v4u w2 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(2 * 1024 + lane * 16), 0, 3));
        const unsigned short sh2 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((2 * 32 + k32) * 2), 0, 3);
        const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(1 * 1024 + lane * 16), 0, 3));
        const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((1 * 32 + k32) * 2), 0, 3);
        asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
        const float sw0 = __half2float(__ushort_as_half(sh0));
        const float sw2 = __half2float(__ushort_as_half(sh2));
        const float sw1 = __half2float(__ushort_as_half(sh1));
        const bool ok2 = (lane < 32);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 a0 = *(const uint4 *)(s_aq + m * D + lane * 16);
            int d0 = 0;
            DOT4(d0, w0.x, a0.x); DOT4(d0, w0.y, a0.y); DOT4(d0, w0.z, a0.z); DOT4(d0, w0.w, a0.w);
            d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
            float acc = float(d0) * sw0 * s_as[m * 96 + k32];
            if (ok2) {
                const uint4 a2 = *(const uint4 *)(s_aq + m * D + 2048 + lane * 16);
                int d2 = 0;
                DOT4(d2, w2.x, a2.x); DOT4(d2, w2.y, a2.y); DOT4(d2, w2.z, a2.z); DOT4(d2, w2.w, a2.w);
                d2 += __builtin_amdgcn_update_dpp(0, d2, 0xB1, 0xF, 0xF, true);
                acc += float(d2) * sw2 * s_as[m * 96 + 64 + k32];
            }
            const uint4 a1 = *(const uint4 *)(s_aq + m * D + 1024 + lane * 16);
            int d1 = 0;
            DOT4(d1, w1.x, a1.x); DOT4(d1, w1.y, a1.y); DOT4(d1, w1.z, a1.z); DOT4(d1, w1.w, a1.w);
            d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
            acc += float(d1) * sw1 * s_as[m * 96 + 32 + k32];
            out[m] = qz_wsum_even32_exact(acc);
        }
    } else {
        float acc[M] = {};
        constexpr int c_ord[3] = { 0, 2, 1 };
        #pragma unroll 1
        for (int ci = 0; ci < 3; ++ci) {
            const int c = c_ord[ci];
            const bool ok = (c < 2) || (lane < 32);
            if (ok) {
                const int boff = c * 1024 + lane * 16;
                const int soff = c * 32 + k32;
                const qz_v4u w = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(boff), 0, 3));
                const unsigned short sh = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned(soff * 2), 0, 3);
                const float sw = __half2float(__ushort_as_half(sh));
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 a = *(const uint4 *)(s_aq + m * D + boff);
                    const float sa = s_as[m * 96 + soff];
                    int d = 0;
                    DOT4(d, w.x, a.x); DOT4(d, w.y, a.y); DOT4(d, w.z, a.z); DOT4(d, w.w, a.w);
                    d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                    acc[m] += float(d) * sw * sa;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) out[m] = qz_wsum_even32_exact(acc[m]);
    }
}

// Inline bit-exact M-token weight-sharing Q8_0 row dot for K=1536
template <int M>
__device__ __forceinline__ void ag_vg_dot_1536_m(
    const int8_t * wv, const __half * ws, int row,
    const int8_t * aq_base, const float * as_base, int lane,
    float (&out)[M]
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * 1536), (short) 0, 1536, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * 48), (short) 0, 96, 0x00027000);
    qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(lane * 16), 0, 3));
    const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned(k32 * 2), 0, 3);
    const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(1024 + lane * 16), 0, 3));
    const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((32 + k32) * 2), 0, 3);
    asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
    const float sw0 = __half2float(__ushort_as_half(sh0));
    const float sw1 = __half2float(__ushort_as_half(sh1));
    const bool ok1 = (lane < 32);
    float acc[M] = {};
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const uint4 a0 = *(const uint4 *)(aq_base + m * 1536 + lane * 16);
        int d0 = 0;
        DOT4(d0, w0.x, a0.x); DOT4(d0, w0.y, a0.y); DOT4(d0, w0.z, a0.z); DOT4(d0, w0.w, a0.w);
        d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
        acc[m] = float(d0) * sw0 * as_base[m * 64 + k32];
        if (ok1) {
            const uint4 a1 = *(const uint4 *)(aq_base + m * 1536 + 1024 + lane * 16);
            int d1 = 0;
            DOT4(d1, w1.x, a1.x); DOT4(d1, w1.y, a1.y); DOT4(d1, w1.z, a1.z); DOT4(d1, w1.w, a1.w);
            d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
            acc[m] += float(d1) * sw1 * as_base[m * 64 + 32 + k32];
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) out[m] = qz_wsum_even32_exact(acc[m]);
}

// ---------------------------------------------------------------------------
// 0. Embed + Layer 0 Pre-Norm for M tokens: Grid: (M * 4), Block: (512)
// ---------------------------------------------------------------------------
template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_emb_prenorm(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P
) {
    __shared__ float s_red[8];
    const ag_cy_args * Ap = V->cy;
    const int m = blockIdx.x >> 2, s = blockIdx.x & 3, tid = threadIdx.x;
    const int64_t tok = int64_t(P->toks[m]);
    const float eps = Ap->rms_eps;
    float * hd = qz_gp(V->h_d) + (size_t(m) * HC + s) * D;

    for (int i = tid; i < D; i += 512) {
        const float sc = __half2float(Ap->embed.s[tok * (D / 32) + (i >> 5)]);
        hd[i] = sc * float(Ap->embed.v[tok * D + i]);
    }
    __syncthreads();

    const float4 * hp4 = reinterpret_cast<const float4 *>(hd);
    float ss = 0.0f;
    for (int i = tid; i < D / 4; i += 512) {
        const float4 r = hp4[i];
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    const float inv = rsqrtf(ag_dg_bsum512(ss, s_red) / float(D) + eps);
    const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(Ap->L[0].hc[0].norm) + s * D);
    float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(V->h_norm_d) + (size_t(m) * HC + s) * D);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(V->qx_v) + (size_t(m) * HC + s) * D);
    float * qs = qz_gp(V->qx_s) + (size_t(m) * HC + s) * (D / 32);

    for (int base = 0; base < D / 4; base += 512) {
        const int i = base + tid;
        if (i < D / 4) {
            const float4 r = hp4[i], w = nw4[i];
            const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
            const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
            hn4[i] = make_float4(x0, x1, x2, x3);
            float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            qv4[i] = (unsigned(qz_q8_code(x0, id)) & 0xffu) | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                   | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
            if ((i & 7) == 0) qs[i >> 3] = qz_q8_scale(d);
        }
    }
}

// Quantize M vectors of length D into dst_qv[M, D], dst_qs[M, 96]: Grid: (M * 10), Block: (64)
template <int M>
__global__ void __launch_bounds__(64, 8) k_ag_vg_quant_2560(
    const float * __restrict__ src,
    int8_t * __restrict__ dst_qv,
    float  * __restrict__ dst_qs
) {
    const int m = blockIdx.x / 10, b = blockIdx.x - m * 10;
    const int i = b * 64 + threadIdx.x;
    const float4 v = reinterpret_cast<const float4 *>(src + size_t(m) * D)[i];
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
    reinterpret_cast<unsigned int *>(dst_qv + size_t(m) * D)[i] =
          (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
        | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
    if ((i & 7) == 0) dst_qs[size_t(m) * 96 + (i >> 3)] = qz_q8_scale(d);
    if (b == 0 && threadIdx.x < 16) dst_qs[size_t(m) * 96 + 80 + threadIdx.x] = 0.0f;
}

// ---------------------------------------------------------------------------
// 1. Layer 1 PLE (M tokens, saves rb_ple_x for exact rollback!)
// ---------------------------------------------------------------------------
template <int M>
__global__ void __launch_bounds__(256, 6) k_ag_vg_ple_gemv(
    const ag_ver_args * __restrict__ V,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    if (r >= HCD + D) return;
    const ag_cy_args * Ap = V->cy;
    const bool is_k = (r < HCD);
    const int r_loc = is_k ? r : (r - HCD);
    float acc[M];
    ag_vg_dot_2560_m<M>(is_k ? Ap->ple_key.v : Ap->ple_val.v,
                        is_k ? Ap->ple_key.s : Ap->ple_val.s,
                        r_loc, qv, qs, lane, acc);
    if (lane == 0) {
        float * dst = is_k ? qz_gp(V->ple_key_d) : qz_gp(V->ple_val_d);
        const int stride = is_k ? HCD : D;
        #pragma unroll
        for (int m = 0; m < M; ++m) dst[size_t(m) * stride + r_loc] = acc[m];
    }
}

template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_ple_apply_prenorm(
    const ag_ver_args * __restrict__ V
) {
    __shared__ float s_red[8];
    const ag_cy_args * Ap = V->cy;
    const int s = blockIdx.x, tid = threadIdx.x;
    const float eps = Ap->rms_eps;
    for (int m = 0; m < M; ++m) {
        float * hd = qz_gp(V->h_d) + (size_t(m) * HC + s) * D;
        const float * kd = qz_gp(V->ple_key_d) + (size_t(m) * HC + s) * D;
        const float * vd = qz_gp(V->ple_val_d) + size_t(m) * D;
        const float * nk = qz_gp(Ap->ple_nk) + s * D;
        const float * nq = qz_gp(Ap->ple_nq) + s * D;
        const float * nc = qz_gp(Ap->ple_nc) + s * D;
        float * gv = qz_gp(V->ple_gv_d) + (size_t(m) * HC + s) * D;

        float sk = 0.0f, sq = 0.0f;
        for (int i = tid; i < D; i += 512) { sk += kd[i] * kd[i]; sq += hd[i] * hd[i]; }
        const float ik = rsqrtf(ag_dg_bsum512(sk, s_red) / float(D) + eps);
        const float iq = rsqrtf(ag_dg_bsum512(sq, s_red) / float(D) + eps);
        float dot = 0.0f;
        for (int i = tid; i < D; i += 512) dot += (kd[i] * ik * (1.0f + nk[i])) * (hd[i] * iq * (1.0f + nq[i]));
        const float g = ag_dg_bsum512(dot, s_red) * rsqrtf(float(D));
        const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
        const float sg = ag_cy_sigm(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));

        float sgv2 = 0.0f;
        for (int i = tid; i < D; i += 512) { const float v = sg * vd[i]; gv[i] = v; sgv2 += v * v; }
        const float ic = rsqrtf(ag_dg_bsum512(sgv2, s_red) / float(D) + eps);
        #pragma unroll 1
        for (int i = tid; i < D; i += 512) {
            const int c = s * D + i;
            const float x_cur = gv[i] * ic * (1.0f + nc[i]);
            qz_gp(V->rb_ple_x)[size_t(m) * HCD + c] = x_cur;
            const float * cw = qz_gp(Ap->ple_conv_w) + c * 4;
            float * cst = qz_gp(Ap->ple_conv_state) + c;
            const float conv = cw[0] * cst[0 * HCD] + cw[1] * cst[3 * HCD] + cw[2] * cst[6 * HCD] + cw[3] * x_cur;
            hd[i] += gv[i] + ag_cy_silu(conv);
            #pragma unroll 1
            for (int k = 0; k < PLE_STATE - 1; ++k) cst[size_t(k) * HCD] = cst[size_t(k + 1) * HCD];
            cst[size_t(PLE_STATE - 1) * HCD] = x_cur;
        }
        __syncthreads();

        // Layer 1 Pre-Norm for token m, stream s
        const float4 * hp4 = reinterpret_cast<const float4 *>(hd);
        float ss = 0.0f;
        for (int i = tid; i < D / 4; i += 512) {
            const float4 r = hp4[i];
            ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        const float inv = rsqrtf(ag_dg_bsum512(ss, s_red) / float(D) + eps);
        const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(Ap->L[PLE_LAYER].hc[0].norm) + s * D);
        float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(V->h_norm_d) + (size_t(m) * HC + s) * D);
        unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(V->qx_v) + (size_t(m) * HC + s) * D);
        float * qs = qz_gp(V->qx_s) + (size_t(m) * HC + s) * (D / 32);
        for (int base = 0; base < D / 4; base += 512) {
            const int i = base + tid;
            if (i < D / 4) {
                const float4 r = hp4[i], w = nw4[i];
                const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
                const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
                hn4[i] = make_float4(x0, x1, x2, x3);
                float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                qv4[i] = (unsigned(qz_q8_code(x0, id)) & 0xffu) | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                       | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                if ((i & 7) == 0) qs[i >> 3] = qz_q8_scale(d);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. Weight-Shared HC Mixer (M tokens):
//    2a-s32) Weight-shared [K/32, N] + S32 HC Down for M tokens (reads weights ONCE, 0 dead lanes!)
template <int M, bool Q4 = false>
__global__ void __launch_bounds__(256, (M <= 4 ? 4 : 2)) k_ag_vg_hc_down_s32(
    const ag_ver_args * __restrict__ V,
    const dg_opt::rep_all * __restrict__ R,
    int l_idx, int sub_idx, float * __restrict__ qkv_part
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[M * D];
    __shared__ __attribute__((aligned(16))) float  s_as[M * 80];
    __shared__ float s_part[M][4][16];

    const ag_cy_args * Ap = V->cy;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const ag_cy_hc & hc = (l_idx >= 0) ? Ap->L[l_idx].hc[sub_idx] : Ap->final_hc;
    if (blockIdx.x >= 80) {
        if (!hc.inject) return;
        const int k = blockIdx.x - 80, s = wave;
        const float4 * wi4 = reinterpret_cast<const float4 *>(qz_gp(hc.inject) + size_t(k) * HCD + s * D);
        float sum[M] = {};
        for (int i = lane; i < D / 4; i += 64) {
            const float4 w = wi4[i];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 x = reinterpret_cast<const float4 *>(qz_gp(V->h_norm_d) + (size_t(m) * HC + s) * D)[i];
                sum[m] = __builtin_fmaf(x.x, w.x, sum[m]); sum[m] = __builtin_fmaf(x.y, w.y, sum[m]);
                sum[m] = __builtin_fmaf(x.z, w.z, sum[m]); sum[m] = __builtin_fmaf(x.w, w.w, sum[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sm = qz_wsum_dpp(sum[m]);
            if (lane == 0) qz_gp(V->inj_part_d)[(m * HC + k) * HC + s] = sm;
        }
        return;
    }

    const int s = blockIdx.x / 20;
    const int col0 = (blockIdx.x - s * 20) * 16;
    #pragma unroll 1
    for (int idx = tid; idx < M * (D / 16); idx += 256) {
        const int m = idx / (D / 16), t = idx - m * (D / 16);
        reinterpret_cast<uint4 *>(s_aq + m * D)[t] = reinterpret_cast<const uint4 *>(qz_gp(V->qx_v) + (size_t(m) * HC + s) * D)[t];
    }
    #pragma unroll 1
    for (int idx = tid; idx < M * 80; idx += 256) {
        const int m = idx / 80, t = idx - m * 80;
        s_as[m * 80 + t] = qz_gp(V->qx_s)[(size_t(m) * HC + s) * 80 + t];
    }
    __syncthreads();

    const int hp = lane & 1, cl = (lane >> 1) & 15, kh = lane >> 5;
    const int col = col0 + cl;
    const bool odd = (col & 1) != 0;

    if constexpr (!Q4) {
        const dg_opt::q8_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_dn[sub_idx] : R->final_hc_dn;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        float acc[M] = {};
        #pragma unroll 1
        for (int kb0 = 0; kb0 < 80; kb0 += 16) {
            const int k_a = kb0 + wave * 2 + kh;
            const int k_b = k_a + 8;
            const unsigned int lin_a = unsigned(s * 80 + k_a) * 320u + unsigned(col);
            const unsigned int lin_b = unsigned(s * 80 + k_b) * 320u + unsigned(col);
            qz_v4u wa = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, (lin_a << 5) | (unsigned(hp) << 4), 0, 2));
            const unsigned int sa = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin_a & ~1u) << 1, 0, 2);
            const qz_v4u wb = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, (lin_b << 5) | (unsigned(hp) << 4), 0, 2));
            const unsigned int sb = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin_b & ~1u) << 1, 0, 2);
            asm volatile("" : "+v"(wa.x) : "v"(wb.w), "v"(sb));
            const float wsa = __half2float(__ushort_as_half(odd ? (sa >> 16) : (sa & 0xFFFFu)));
            const float wsb = __half2float(__ushort_as_half(odd ? (sb >> 16) : (sb & 0xFFFFu)));
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                {
                    const uint4 a = *reinterpret_cast<const uint4 *>(s_aq + m * D + k_a * 32 + hp * 16);
                    int d = 0; DOT4(d, wa.x, a.x); DOT4(d, wa.y, a.y); DOT4(d, wa.z, a.z); DOT4(d, wa.w, a.w);
                    d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                    acc[m] += float(d) * wsa * s_as[m * 80 + k_a];
                }
                {
                    const uint4 a = *reinterpret_cast<const uint4 *>(s_aq + m * D + k_b * 32 + hp * 16);
                    int d = 0; DOT4(d, wb.x, a.x); DOT4(d, wb.y, a.y); DOT4(d, wb.z, a.z); DOT4(d, wb.w, a.w);
                    d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                    acc[m] += float(d) * wsb * s_as[m * 80 + k_b];
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float a = acc[m] + __shfl_xor(acc[m], 32, 64);
            if (hp == 0 && kh == 0) s_part[m][wave][cl] = a;
        }
    } else {
        const dg_opt::q4_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_dn_q4[sub_idx] : R->final_hc_dn_q4;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const int cl4 = lane & 15, ksub = lane >> 4;
        const bool odd4 = (cl4 & 1) != 0;
        float acc[M] = {};
        #pragma unroll 1
        for (int kb0 = 0; kb0 < 80; kb0 += 16) {
            const int ka = kb0 + wave * 4 + ksub;
            const unsigned int lin = unsigned(s * 80 + ka) * 320u + unsigned(col0 + cl4);
            const qz_v4u wv = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, lin << 4, 0, 2));
            const unsigned int s32 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin & ~1u) << 1, 0, 2);
            const float ws = __half2float(__ushort_as_half(odd4 ? (s32 >> 16) : (s32 & 0xFFFFu)));
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(s_aq + m * D + ka * 32);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(s_aq + m * D + ka * 32 + 16);
                int d = 0;
                DOT4(d, dg_opt::unpack_q4_lo(wv.x), a0.x); DOT4(d, dg_opt::unpack_q4_lo(wv.y), a0.y);
                DOT4(d, dg_opt::unpack_q4_lo(wv.z), a0.z); DOT4(d, dg_opt::unpack_q4_lo(wv.w), a0.w);
                DOT4(d, dg_opt::unpack_q4_hi(wv.x), a1.x); DOT4(d, dg_opt::unpack_q4_hi(wv.y), a1.y);
                DOT4(d, dg_opt::unpack_q4_hi(wv.z), a1.z); DOT4(d, dg_opt::unpack_q4_hi(wv.w), a1.w);
                acc[m] += float(d) * ws * s_as[m * 80 + ka];
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float a = acc[m];
            a += __shfl_xor(a, 32, 64); a += __shfl_xor(a, 16, 64);
            if (ksub == 0) s_part[m][wave][cl4] = a;
        }
    }
    __syncthreads();
    if (tid < 16) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            qkv_part[(m * HC + s) * HC_LR + col0 + tid] =
                (s_part[m][0][tid] + s_part[m][1][tid]) + (s_part[m][2][tid] + s_part[m][3][tid]);
        }
    }
}

//    2b-s32) Weight-shared [K/32, N] + S32 HC Up + FUSED Q8_0 quant_2560 for M tokens!
template <int M, bool Q4 = false>
__global__ void __launch_bounds__(256, (M <= 4 ? 6 : 4)) k_ag_vg_hc_up_s32(
    const ag_ver_args * __restrict__ V,
    const dg_opt::rep_all * __restrict__ R,
    int l_idx, int sub_idx, int tap_slot, const float * __restrict__ qkv_part,
    int8_t * __restrict__ dg_qv, float * __restrict__ dg_qs
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[M * HC_LR];
    __shared__ __attribute__((aligned(16))) float  s_as[M * 16];
    __shared__ float s_out[M][4][32];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    #pragma unroll 1
    for (int idx = tid; idx < M * (HC_LR / 4); idx += 256) {
        const int m = idx / (HC_LR / 4), t = idx - m * (HC_LR / 4);
        const float * qp = qkv_part + size_t(m * HC) * HC_LR;
        const float4 p0 = reinterpret_cast<const float4 *>(qp + 0 * HC_LR)[t];
        const float4 p1 = reinterpret_cast<const float4 *>(qp + 1 * HC_LR)[t];
        const float4 p2 = reinterpret_cast<const float4 *>(qp + 2 * HC_LR)[t];
        const float4 p3 = reinterpret_cast<const float4 *>(qp + 3 * HC_LR)[t];
        const float4 v = make_float4(
            ag_cy_silu((p0.x + p1.x + p2.x + p3.x) * 0.25f),
            ag_cy_silu((p0.y + p1.y + p2.y + p3.y) * 0.25f),
            ag_cy_silu((p0.z + p1.z + p2.z + p3.z) * 0.25f),
            ag_cy_silu((p0.w + p1.w + p2.w + p3.w) * 0.25f));
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
        reinterpret_cast<unsigned int *>(s_aq + m * HC_LR)[t] =
              (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
            | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
        if ((t & 7) == 0) s_as[m * 16 + (t >> 3)] = qz_q8_scale(d);
    }
    __syncthreads();

    const int s = wave;
    const int dd0 = blockIdx.x * 32;
    const float * hn_base = qz_gp(V->h_norm_d);

    if constexpr (!Q4) {
        const int cl = lane >> 1, hp = lane & 1, dd = dd0 + cl;
        const bool odd = (dd & 1) != 0;
        const dg_opt::q8_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_up[sub_idx] : R->final_hc_up;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        float acc[M] = {};
        #pragma unroll 1
        for (int kb0 = 0; kb0 < 10; kb0 += 2) {
            const unsigned int lin0 = unsigned(kb0) * 10240u + unsigned(s * D + dd);
            const unsigned int lin1 = lin0 + 10240u;
            qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, (lin0 << 5) | (unsigned(hp) << 4), 0, 2));
            const unsigned int s0 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin0 & ~1u) << 1, 0, 2);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, (lin1 << 5) | (unsigned(hp) << 4), 0, 2));
            const unsigned int s1 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin1 & ~1u) << 1, 0, 2);
            asm volatile("" : "+v"(w0.x) : "v"(w1.w), "v"(s1));
            const float ws0 = __half2float(__ushort_as_half(odd ? (s0 >> 16) : (s0 & 0xFFFFu)));
            const float ws1 = __half2float(__ushort_as_half(odd ? (s1 >> 16) : (s1 & 0xFFFFu)));
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                {
                    const uint4 a = *reinterpret_cast<const uint4 *>(s_aq + m * HC_LR + kb0 * 32 + hp * 16);
                    int d = 0; DOT4(d, w0.x, a.x); DOT4(d, w0.y, a.y); DOT4(d, w0.z, a.z); DOT4(d, w0.w, a.w);
                    d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                    acc[m] += float(d) * ws0 * s_as[m * 16 + kb0];
                }
                {
                    const uint4 a = *reinterpret_cast<const uint4 *>(s_aq + m * HC_LR + (kb0 + 1) * 32 + hp * 16);
                    int d = 0; DOT4(d, w1.x, a.x); DOT4(d, w1.y, a.y); DOT4(d, w1.z, a.z); DOT4(d, w1.w, a.w);
                    d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                    acc[m] += float(d) * ws1 * s_as[m * 16 + kb0 + 1];
                }
            }
        }
        if (hp == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) s_out[m][s][cl] = ag_cy_sigm(acc[m]) * hn_base[(size_t(m) * HC + s) * D + dd];
        }
    } else {
        const int cl = lane & 31, kh = lane >> 5, dd = dd0 + cl;
        const bool odd = (dd & 1) != 0;
        const dg_opt::q4_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_up_q4[sub_idx] : R->final_hc_up_q4;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        float acc[M] = {};
        #pragma unroll
        for (int kb0 = 0; kb0 < 10; kb0 += 2) {
            const int kb = kb0 + kh;
            const unsigned int lin = unsigned(kb) * 10240u + unsigned(s * D + dd);
            const qz_v4u wv = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, lin << 4, 0, 2));
            const unsigned int s32 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin & ~1u) << 1, 0, 2);
            const float ws = __half2float(__ushort_as_half(odd ? (s32 >> 16) : (s32 & 0xFFFFu)));
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(s_aq + m * HC_LR + kb * 32);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(s_aq + m * HC_LR + kb * 32 + 16);
                int d = 0;
                DOT4(d, dg_opt::unpack_q4_lo(wv.x), a0.x); DOT4(d, dg_opt::unpack_q4_lo(wv.y), a0.y);
                DOT4(d, dg_opt::unpack_q4_lo(wv.z), a0.z); DOT4(d, dg_opt::unpack_q4_lo(wv.w), a0.w);
                DOT4(d, dg_opt::unpack_q4_hi(wv.x), a1.x); DOT4(d, dg_opt::unpack_q4_hi(wv.y), a1.y);
                DOT4(d, dg_opt::unpack_q4_hi(wv.z), a1.z); DOT4(d, dg_opt::unpack_q4_hi(wv.w), a1.w);
                acc[m] += float(d) * ws * s_as[m * 16 + kb];
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float a = acc[m] + __shfl_xor(acc[m], 32, 64);
            if (kh == 0) s_out[m][s][cl] = ag_cy_sigm(a) * hn_base[(size_t(m) * HC + s) * D + dd];
        }
    }
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float xv = (s_out[m][0][tid] + s_out[m][1][tid] + s_out[m][2][tid] + s_out[m][3][tid]) * 0.25f;
            qz_gp(V->x_d)[size_t(m) * D + dd0 + tid] = xv;
            if (tap_slot >= 0 && V->tap_h_d[tap_slot] != nullptr) qz_gp(V->tap_h_d[tap_slot])[size_t(m) * D + dd0 + tid] = xv;
            float am = fabsf(xv);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            dg_qv[size_t(m) * D + dd0 + tid] = int8_t(qz_q8_code(xv, id));
            if (tid == 0) dg_qs[size_t(m) * 96 + blockIdx.x] = qz_q8_scale(d);
            if (blockIdx.x == 0 && tid < 16) dg_qs[size_t(m) * 96 + 80 + tid] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
template <int M>
__global__ void __launch_bounds__(256, (M <= 4 ? 4 : 2)) k_ag_vg_gdn_inproj(
    const ag_ver_args * __restrict__ V,
    int l_idx,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[M * D];
    __shared__ __attribute__((aligned(16))) float  s_as[M * 96];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    constexpr int TOT_DN = LOCAL_LIN_QKV + LOCAL_LIN_V + 2 * LOCAL_LIN_NV;
    ag_vg_stage_q8_2560<M>(tid, qv, qs, s_aq, s_as);
    __syncthreads();
    if (r >= TOT_DN) return;
    const ag_cy_layer * lw = &V->cy->L[l_idx];
    const int8_t * wv; const __half * ws; float * dst; int rl, stride;
    if (r < LOCAL_LIN_QKV) {
        wv = lw->in_proj_qkv.v; ws = lw->in_proj_qkv.s; dst = qz_gp(V->qkv_d); rl = r; stride = LOCAL_LIN_QKV;
    } else if (r < LOCAL_LIN_QKV + LOCAL_LIN_V) {
        wv = lw->in_proj_z.v; ws = lw->in_proj_z.s; dst = qz_gp(V->z_d); rl = r - LOCAL_LIN_QKV; stride = LOCAL_LIN_V;
    } else if (r < LOCAL_LIN_QKV + LOCAL_LIN_V + LOCAL_LIN_NV) {
        wv = lw->in_proj_a.v; ws = lw->in_proj_a.s; dst = qz_gp(V->a_d); rl = r - LOCAL_LIN_QKV - LOCAL_LIN_V; stride = LOCAL_LIN_NV;
    } else {
        wv = lw->in_proj_b.v; ws = lw->in_proj_b.s; dst = qz_gp(V->b_d); rl = r - LOCAL_LIN_QKV - LOCAL_LIN_V - LOCAL_LIN_NV; stride = LOCAL_LIN_NV;
    }
    float acc[M];
    ag_vg_dot_2560_m_lds<M>(wv, ws, rl, s_aq, s_as, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) dst[size_t(m) * stride + rl] = acc[m];
    }
}

template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_gdn_recur(
    const ag_ver_args * __restrict__ V,
    int l_idx, int di
) {
    __shared__ ag_gdn_sm gdn;
    const ag_cy_layer * lw = &V->cy->L[l_idx];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int hv = blockIdx.x >> 2, tile = blockIdx.x & 3;
    const int hk = hv / (LOCAL_LIN_NV / LOCAL_LIN_NK);
    const int vc = tile * 32 + lane;
    const bool col_ok = (lane < 32);
    const float * h_g = qz_gp(lw->delta_conv);
    const float * w_g = qz_gp(lw->conv_w);
    const float * qv_g = qz_gp(V->qkv_d);

    float s_col[16];
    float * st = qz_gp(lw->delta_S) + size_t(hv) * 128 * 128 + size_t(wave) * 16 * 128 + vc;
    if (col_ok) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_col[i] = __builtin_nontemporal_load(st + i * 128);
    }

    #pragma unroll 1
    for (int m = 0; m < M; ++m) {
        auto ld_qkv = [&](int k, int c) -> float {
            return (k >= 0) ? qv_g[size_t(k) * LOCAL_LIN_QKV + c] : h_g[size_t(3 + k) * LOCAL_LIN_QKV + c];
        };
        auto conv_ch = [&](int c) -> float {
            const float * wc = w_g + size_t(c) * 4;
            return ag_cy_silu(wc[0] * ld_qkv(m - 3, c) + wc[1] * ld_qkv(m - 2, c)
                            + wc[2] * ld_qkv(m - 1, c) + wc[3] * ld_qkv(m, c));
        };
        if (wave == 0) {
            const float q0 = conv_ch(hk * 128 + lane), q1 = conv_ch(hk * 128 + 64 + lane);
            const float qi = rsqrtf(qz_wsum_dpp(q0 * q0 + q1 * q1) + 1e-6f) * rsqrtf(128.0f);
            gdn.q[lane] = q0 * qi; gdn.q[64 + lane] = q1 * qi;
            if (tile == 0) {
                float * rq = qz_gp(V->rb_gdn_q) + (size_t(di) * VER_M + m) * LOCAL_LIN_K + hk * 128;
                rq[lane] = q0 * qi; rq[64 + lane] = q1 * qi;
            }
        } else if (wave == 1) {
            const float k0 = conv_ch(LOCAL_LIN_K + hk * 128 + lane), k1 = conv_ch(LOCAL_LIN_K + hk * 128 + 64 + lane);
            const float ki = rsqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + 1e-6f);
            gdn.k[lane] = k0 * ki; gdn.k[64 + lane] = k1 * ki;
            if (tile == 0) {
                float * rk = qz_gp(V->rb_gdn_k) + (size_t(di) * VER_M + m) * LOCAL_LIN_K + hk * 128;
                rk[lane] = k0 * ki; rk[64 + lane] = k1 * ki;
            }
        } else if (wave == 2 && lane == 0) {
            const float bt = ag_cy_sigm(qz_gp(V->b_d)[m * LOCAL_LIN_NV + hv]);
            const float dc = expf(-expf(lw->A_log[hv]) * ag_cy_softplus(qz_gp(V->a_d)[m * LOCAL_LIN_NV + hv] + lw->dt_bias[hv]));
            gdn.beta = bt; gdn.dec = dc;
            if (tile == 0) {
                qz_gp(V->rb_gdn_bt)[(size_t(di) * VER_M + m) * LOCAL_LIN_NV + hv] = bt;
                qz_gp(V->rb_gdn_dc)[(size_t(di) * VER_M + m) * LOCAL_LIN_NV + hv] = dc;
            }
        } else if (wave == 3 && col_ok) {
            const float vv = conv_ch(2 * LOCAL_LIN_K + hv * 128 + vc);
            gdn.v[lane] = vv;
            qz_gp(V->rb_gdn_v)[(size_t(di) * VER_M + m) * LOCAL_LIN_V + hv * 128 + vc] = vv;
        }
        __syncthreads();
        if (col_ok) {
            const float dec = gdn.dec;
            const float * kr = gdn.k + wave * 16;
            float sk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) { s_col[i] *= dec; sk = __builtin_fmaf(s_col[i], kr[i], sk); }
            gdn.part[wave][lane] = sk;
        }
        __syncthreads();
        if (wave == 0 && col_ok) {
            float sk = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sk += gdn.part[w][lane];
            gdn.dl[lane] = (gdn.v[lane] - sk) * gdn.beta;
        }
        __syncthreads();
        if (col_ok) {
            const float dl = gdn.dl[lane];
            const float * kr = gdn.k + wave * 16;
            const float * qr = gdn.q + wave * 16;
            float o = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_col[i] = __builtin_fmaf(kr[i], dl, s_col[i]);
                o = __builtin_fmaf(s_col[i], qr[i], o);
            }
            gdn.part[wave][lane] = o;
        }
        __syncthreads();
        if (wave == 0 && col_ok) {
            float o = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) o += gdn.part[w][lane];
            qz_gp(V->attn_out_d)[size_t(m) * LOCAL_LIN_V + hv * 128 + vc] = o;
        }
        __syncthreads();
    }
    if (col_ok) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) __builtin_nontemporal_store(s_col[i], st + i * 128);
    }
}

template <int M>
__global__ void __launch_bounds__(256, 4) k_ag_vg_gdn_conv_norm_q8(
    const ag_ver_args * __restrict__ V,
    int l_idx, int di,
    int8_t * __restrict__ dst_qv,
    float  * __restrict__ dst_qs
) {
    const ag_cy_layer * lw = &V->cy->L[l_idx];
    const int b = blockIdx.x, tid = threadIdx.x;
    const int gt = b * 256 + tid;
    if (gt < LOCAL_LIN_QKV) {
        float * dc = qz_gp(lw->delta_conv);
        const float * qv = qz_gp(V->qkv_d);
        float * rb = qz_gp(V->rb_gdn_qkv) + size_t(di) * VER_M * LOCAL_LIN_QKV;
        const float old0 = dc[0 * LOCAL_LIN_QKV + gt];
        const float old1 = dc[1 * LOCAL_LIN_QKV + gt];
        const float old2 = dc[2 * LOCAL_LIN_QKV + gt];
        #pragma unroll
        for (int m = 0; m < M; ++m) rb[size_t(m) * LOCAL_LIN_QKV + gt] = qv[size_t(m) * LOCAL_LIN_QKV + gt];
        auto pick_c = [&](int k) -> float {
            if (k >= 0) return qv[size_t(k) * LOCAL_LIN_QKV + gt];
            return (k == -3) ? old0 : ((k == -2) ? old1 : old2);
        };
        dc[0 * LOCAL_LIN_QKV + gt] = pick_c(M - 3);
        dc[1 * LOCAL_LIN_QKV + gt] = pick_c(M - 2);
        dc[2 * LOCAL_LIN_QKV + gt] = pick_c(M - 1);
    }
    if (tid < 32) {
        const float4 sn = reinterpret_cast<const float4 *>(qz_gp(lw->lin_norm))[tid];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int i = b * 32 + tid;
            const float4 o  = reinterpret_cast<const float4 *>(qz_gp(V->attn_out_d) + size_t(m) * LOCAL_LIN_V)[i];
            const float4 zv = reinterpret_cast<const float4 *>(qz_gp(V->z_d) + size_t(m) * LOCAL_LIN_V)[i];
            float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
            ss += qz_dpp<0xB1>(ss); ss += qz_dpp<0x4E>(ss);
            ss += __shfl_xor(ss, 4, 32); ss += __shfl_xor(ss, 8, 32); ss += __shfl_xor(ss, 16, 32);
            const float inv = rsqrtf(ss / 128.0f + V->cy->rms_eps);
            const float x0 = o.x * inv * sn.x * ag_cy_sigm(zv.x), x1 = o.y * inv * sn.y * ag_cy_sigm(zv.y);
            const float x2 = o.z * inv * sn.z * ag_cy_sigm(zv.z), x3 = o.w * inv * sn.w * ag_cy_sigm(zv.w);
            float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            reinterpret_cast<unsigned int *>(dst_qv + size_t(m) * LOCAL_LIN_V)[i] =
                  (unsigned(qz_q8_code(x0, id)) & 0xffu) | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
            if ((i & 7) == 0) dst_qs[size_t(m) * 64 + (i >> 3)] = qz_q8_scale(d);
        }
    }
    if (b == 0 && tid >= 48 && tid < 64) {
        #pragma unroll
        for (int m = 0; m < M; ++m) dst_qs[size_t(m) * 64 + tid] = 0.0f;
    }
}

template <int M>
__global__ void __launch_bounds__(256, 6) k_ag_vg_gemv_1536(
    const ag_ver_args * __restrict__ V,
    int l_idx,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    const ag_cy_layer * lw = &V->cy->L[l_idx];
    const ag_cy_q8 & w = lw->is_global ? lw->o_proj : lw->out_proj;
    float acc[M];
    ag_vg_dot_1536_m<M>(w.v, w.s, r, qv, qs, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) qz_gp(V->y_d)[size_t(m) * D + r] = acc[m];
    }
}

// ---------------------------------------------------------------------------
// 4. QSA Kernels (14 layers, local KV head only, weight-shared across M tokens!)
// ---------------------------------------------------------------------------
template <int M>
__global__ void __launch_bounds__(256, (M <= 4 ? 4 : 2)) k_ag_vg_qsa_qkv(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P,
    int l_idx,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    const int seq_max = P->pos0 + M;
    const bool any_sparse = ((seq_max / IDX_COMP) > IDX_TOPK);
    constexpr int NQ_G = LOCAL_NQ * 2 * HD;
    const int ni_rows = any_sparse ? ((IDX_H + 1) * IDX_D) : IDX_D;
    const int tot_qsa = NQ_G + 2 * HD + ni_rows;
    if (blockIdx.x * 4 >= tot_qsa) return;

    __shared__ __attribute__((aligned(16))) int8_t s_aq[M * D];
    __shared__ __attribute__((aligned(16))) float  s_as[M * 96];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    ag_vg_stage_q8_2560<M>(tid, qv, qs, s_aq, s_as);
    __syncthreads();
    const int r = blockIdx.x * 4 + wave;
    if (r >= tot_qsa) return;
    const int kvh = V->cy->card >> 1;
    const ag_cy_layer * lw = &V->cy->L[l_idx];
    const int8_t * wv; const __half * ws; float * dst; int rl, stride;
    if (r < NQ_G) {
        wv = lw->q_proj.v; ws = lw->q_proj.s; dst = qz_gp(V->qkv_d); rl = r; stride = NQ_G;
    } else if (r < NQ_G + HD) {
        wv = lw->k_proj.v; ws = lw->k_proj.s; dst = qz_gp(V->k_tmp_d); rl = kvh * HD + (r - NQ_G); stride = NKV * HD;
    } else if (r < NQ_G + 2 * HD) {
        wv = lw->v_proj.v; ws = lw->v_proj.s; dst = qz_gp(V->v_tmp_d); rl = kvh * HD + (r - NQ_G - HD); stride = NKV * HD;
    } else {
        const int ir = r - NQ_G - 2 * HD;
        rl = any_sparse ? ir : (IDX_H * IDX_D + ir);
        wv = lw->idx_qk_proj.v; ws = lw->idx_qk_proj.s; dst = qz_gp(V->idx_qk_d); stride = (IDX_H + 1) * IDX_D;
    }
    float acc[M];
    ag_vg_dot_2560_m_lds<M>(wv, ws, rl, s_aq, s_as, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) dst[size_t(m) * stride + rl] = acc[m];
    }
}

template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_qsa_norm_rope(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P,
    int l_idx
) {
    __shared__ float s_buf[HD];
    __shared__ float s_red[8];
    const ag_cy_args * Ap = V->cy;
    const ag_cy_layer * lw = &Ap->L[l_idx];
    const int tid = threadIdx.x;
    const float eps = Ap->rms_eps;

    auto norm_rope_blk = [&](int dim, const float * nw, int rope_pos) {
        const float xv = (tid < dim) ? s_buf[tid] : 0.0f;
        const float inv = rsqrtf(ag_dg_bsum512(xv * xv, s_red) / float(dim) + eps);
        if (tid < dim) s_buf[tid] = xv * inv * (1.0f + nw[tid]);
        __syncthreads();
        if (tid < ROPE_DIM / 2) {
            const float ang = float(rope_pos) * Ap->inv_freq_d[tid];
            const float c = cosf(ang) * Ap->yarn_mscale, s = sinf(ang) * Ap->yarn_mscale;
            const float x0 = s_buf[tid], x1 = s_buf[tid + ROPE_DIM / 2];
            s_buf[tid] = x0 * c - x1 * s;
            s_buf[tid + ROPE_DIM / 2] = x1 * c + x0 * s;
        }
        __syncthreads();
    };

    for (int m = 0; m < M; ++m) {
        const int pos = P->pos0 + m;
        const bool sp_m = ((pos + 1) / IDX_COMP > IDX_TOPK);
        if (blockIdx.x < LOCAL_NQ) {
            const int h = blockIdx.x;
            if (tid < HD) {
                s_buf[tid] = qz_gp(V->qkv_d)[(size_t(m) * LOCAL_NQ + h) * 2 * HD + tid];
                qz_gp(V->gate_tmp_d)[(size_t(m) * LOCAL_NQ + h) * HD + tid] = qz_gp(V->qkv_d)[(size_t(m) * LOCAL_NQ + h) * 2 * HD + HD + tid];
            }
            norm_rope_blk(HD, lw->q_norm, pos);
            if (tid < HD) qz_gp(V->q_tmp_d)[(size_t(m) * LOCAL_NQ + h) * HD + tid] = s_buf[tid];
        } else if (blockIdx.x == LOCAL_NQ) {
            const int h = Ap->card >> 1;
            if (tid < HD) s_buf[tid] = qz_gp(V->k_tmp_d)[(size_t(m) * NKV + h) * HD + tid];
            norm_rope_blk(HD, lw->k_norm, pos);
            if (tid < HD) {
                const __half kh = __float2half(s_buf[tid]);
                const __half vh = __float2half(qz_gp(V->v_tmp_d)[(size_t(m) * NKV + h) * HD + tid]);
                const size_t vslot = size_t(pos & Ap->kv_vram_mask) * HD + tid;
                qz_gp(lw->k_cache)[vslot] = kh;
                qz_gp(lw->v_cache)[vslot] = vh;
                if (lw->host_k_pages && ((Ap->card & 1) == 0)) {
                    const int pg = pos >> KV_PAGE_SHIFT;
                    const size_t hslot = size_t(pos & (KV_PAGE_TOKS - 1)) * HD + tid;
                    lw->host_k_pages[pg][hslot] = kh;
                    lw->host_v_pages[pg][hslot] = vh;
                }
            }
        } else if (blockIdx.x == LOCAL_NQ + 1) {
            if (tid < IDX_D) {
                qz_gp(lw->idx_k_cache)[size_t(pos & (IDX_K_RING - 1)) * IDX_D + tid] =
                    __float2half(qz_gp(V->idx_qk_d)[size_t(m) * (IDX_H + 1) * IDX_D + IDX_H * IDX_D + tid]);
            }
            __syncthreads();
            if (((pos + 1) & (IDX_COMP - 1)) == 0) {
                const int blk = pos / IDX_COMP, p0 = blk * IDX_COMP;
                if (tid < IDX_D) {
                    s_buf[tid] = 0.25f * (
                        __half2float(qz_gp(lw->idx_k_cache)[size_t((p0 + 0) & (IDX_K_RING - 1)) * IDX_D + tid]) +
                        __half2float(qz_gp(lw->idx_k_cache)[size_t((p0 + 1) & (IDX_K_RING - 1)) * IDX_D + tid]) +
                        __half2float(qz_gp(lw->idx_k_cache)[size_t((p0 + 2) & (IDX_K_RING - 1)) * IDX_D + tid]) +
                        __half2float(qz_gp(lw->idx_k_cache)[size_t((p0 + 3) & (IDX_K_RING - 1)) * IDX_D + tid]));
                }
                norm_rope_blk(IDX_D, lw->ik_norm, p0);
                if (tid < IDX_D) qz_gp(lw->idx_blk_cache)[size_t(blk) * IDX_D + tid] = __float2half(s_buf[tid]);
            }
        } else if (sp_m && blockIdx.x < LOCAL_NQ + 2 + IDX_H) {
            const int h = blockIdx.x - (LOCAL_NQ + 2);
            if (tid < IDX_D) s_buf[tid] = qz_gp(V->idx_qk_d)[(size_t(m) * (IDX_H + 1) + h) * IDX_D + tid];
            norm_rope_blk(IDX_D, lw->iq_norm, pos);
            if (tid < IDX_D) qz_gp(V->iq_d)[(size_t(m) * IDX_H + h) * IDX_D + tid] = s_buf[tid];
        }
    }
}

// 1-pass weight-shared sparse indexer scoring (reads idx_blk_cache ONCE for all M tokens! 100% bit-exact FP32!)
template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_qsa_sparse_score(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P,
    int l_idx
) {
    const int n_vis_max = (P->pos0 + M) / IDX_COMP;
    if (n_vis_max <= IDX_TOPK) return;
    __shared__ float s_q[M][IDX_H][IDX_D]; // <= 16 KB for M=8, 0 bank conflicts, 100% bit-exact FP32!
    __shared__ int   s_nvis[M];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int gw = wave * gridDim.x + blockIdx.x, nw_tot = gridDim.x * 8;
    const float * iq_g = qz_gp(V->iq_d);
    const int tot_q = M * IDX_H * IDX_D;
    for (int i = tid; i < tot_q; i += 512) {
        reinterpret_cast<float *>(s_q)[i] = iq_g[i];
    }
    if (tid < M) s_nvis[tid] = (P->pos0 + tid + 1) / IDX_COMP;
    __syncthreads();

    const __half * ibc = qz_gp(V->cy->L[l_idx].idx_blk_cache);
    const float scale = rsqrtf(float(IDX_D));
    const int max_blks = V->max_blks;
    float * out_base = qz_gp(V->blk_scores_d);
    #pragma unroll 1
    for (int blk = gw; blk < n_vis_max; blk += nw_tot) {
        const __half * kb_ptr = ibc + size_t(blk) * IDX_D;
        const float k0 = __half2float(kb_ptr[lane]);
        const float k1 = __half2float(kb_ptr[64 + lane]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int nv = s_nvis[m];
            if (nv > IDX_TOPK && blk < nv) {
                float tot = 0.0f;
                #pragma unroll
                for (int h = 0; h < IDX_H; ++h) {
                    const float dot = qz_wsum_dpp(s_q[m][h][lane] * k0 + s_q[m][h][64 + lane] * k1);
                    if (dot > 0.0f) tot += dot;
                }
                if (lane == 0) out_base[size_t(m) * max_blks + blk] = tot * scale;
            }
        }
    }
}

template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_qsa_sparse_topk(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P
) {
    const int m = blockIdx.x;
    const int n_vis_blks = (P->pos0 + m + 1) / IDX_COMP;
    if (n_vis_blks <= IDX_TOPK) return;
    __shared__ ag_qsa_radix_sm<512> radix;
    ag_qsa_topk_exact<512>(qz_gp(V->blk_scores_d) + size_t(m) * V->max_blks,
                           qz_gp(V->sel_blks_d) + size_t(m) * IDX_TOPK, n_vis_blks, radix);
}

// Grid: (60 * M), Block: (512) -> all M tokens' FlashAttention in 1 single launch!
template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_qsa_flash(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P,
    int l_idx, int nb_flash
) {
    __shared__ __attribute__((aligned(16))) __half fl_k[AG_FL_MAX_POS_PER_CU * HD];
    __shared__ __attribute__((aligned(16))) __half fl_v[AG_FL_MAX_POS_PER_CU * HD];
    const ag_cy_args * Ap = V->cy;
    const ag_cy_layer * lw = &Ap->L[l_idx];
    const int m = blockIdx.x / nb_flash, sp = blockIdx.x - m * nb_flash;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int seq_len = P->pos0 + m + 1;
    const int seq_max = P->pos0 + M;
    const int n_vis_blks = seq_len / IDX_COMP;
    const bool sp_m = (n_vis_blks > IDX_TOPK);
    const int vram_start = (seq_max > Ap->kv_vram_cap) ? (seq_max - Ap->kv_vram_cap) : 0;
    const int vram_mask = Ap->kv_vram_mask;
    const int n_blks_att = sp_m ? IDX_TOPK : n_vis_blks;
    const int tail_start = n_vis_blks * IDX_COMP;
    const int npv = n_blks_att * IDX_COMP + (seq_len - tail_start);
    const int i0 = (npv * sp) / nb_flash, i1 = (npv * (sp + 1)) / nb_flash, cnt = i1 - i0;
    const int32_t * sel_m = qz_gp(V->sel_blks_d) + size_t(m) * IDX_TOPK;

    for (int idx = tid; idx < cnt * (HD / 8); idx += 512) {
        const int s_i = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8, vi = i0 + s_i;
        const int p = (vi < n_blks_att * IDX_COMP)
                    ? ((sp_m ? sel_m[vi >> 2] : (vi >> 2)) * IDX_COMP + (vi & 3))
                    : (tail_start + (vi - n_blks_att * IDX_COMP));
        const __half * kp = ag_kv_rd(qz_gp(lw->k_cache), lw->host_k_pages, p, vram_start, vram_mask);
        const __half * vp = ag_kv_rd(qz_gp(lw->v_cache), lw->host_v_pages, p, vram_start, vram_mask);
        *reinterpret_cast<uint4 *>(fl_k + s_i * HD + c8) = *reinterpret_cast<const uint4 *>(kp + c8);
        *reinterpret_cast<uint4 *>(fl_v + s_i * HD + c8) = *reinterpret_cast<const uint4 *>(vp + c8);
    }
    __syncthreads();

    for (int lh = wave; lh < LOCAL_NQ; lh += 8) {
        const int d0 = lane * 4;
        const float4 q4 = *reinterpret_cast<const float4 *>(qz_gp(V->q_tmp_d) + (size_t(m) * LOCAL_NQ + lh) * HD + d0);
        const float sc = rsqrtf(float(HD));
        const float q0 = q4.x * sc, q1 = q4.y * sc, q2 = q4.z * sc, q3 = q4.w * sc;
        float m_max = -1e30f, l_sum = 0.0f, ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
        #pragma unroll 1
        for (int s_i = 0; s_i < cnt; ++s_i) {
            const __half * kr = fl_k + s_i * HD + d0;
            const float dot = qz_wsum_dpp(q0 * __half2float(kr[0]) + q1 * __half2float(kr[1]) + q2 * __half2float(kr[2]) + q3 * __half2float(kr[3]));
            const float mn = fmaxf(m_max, dot), al = expf(m_max - mn), w = expf(dot - mn);
            l_sum = l_sum * al + w;
            const __half * vr = fl_v + s_i * HD + d0;
            ac0 = ac0 * al + w * __half2float(vr[0]); ac1 = ac1 * al + w * __half2float(vr[1]);
            ac2 = ac2 * al + w * __half2float(vr[2]); ac3 = ac3 * al + w * __half2float(vr[3]);
            m_max = mn;
        }
        const size_t slot = (size_t(m) * LOCAL_NQ + lh) * nb_flash + sp;
        *reinterpret_cast<float4 *>(qz_gp(V->attn_part_o) + slot * HD + d0) = make_float4(ac0, ac1, ac2, ac3);
        if (lane == 0) { qz_gp(V->attn_part_m)[slot] = m_max; qz_gp(V->attn_part_l)[slot] = l_sum; }
    }
}

template <int M>
__global__ void __launch_bounds__(256, 4) k_ag_vg_qsa_reduce_q8(
    const ag_ver_args * __restrict__ V,
    int nb_flash,
    int8_t * __restrict__ dst_qv,
    float  * __restrict__ dst_qs
) {
    __shared__ float s_ws[64];
    __shared__ float s_scalar;
    const int m = blockIdx.x / LOCAL_NQ, lh = blockIdx.x - m * LOCAL_NQ, tid = threadIdx.x;
    const size_t base = (size_t(m) * LOCAL_NQ + lh) * nb_flash;
    if (tid < 64) {
        const float mi = (tid < nb_flash) ? qz_gp(V->attn_part_m)[base + tid] : -1e30f;
        const float Mx = ag_cy_wmax(mi);
        const float li = (tid < nb_flash) ? qz_gp(V->attn_part_l)[base + tid] : 0.0f;
        const float wgt = (tid < nb_flash && li > 0.0f) ? expf(mi - Mx) : 0.0f;
        s_ws[tid] = wgt;
        const float Lsum = qz_wsum_dpp(wgt * li);
        if (tid == 0) s_scalar = (Lsum > 0.0f) ? (1.0f / Lsum) : 0.0f;
    }
    __syncthreads();
    if (tid < HD) {
        float acc = 0.0f;
        for (int sp = 0; sp < nb_flash; ++sp) {
            const float w = s_ws[sp];
            if (w > 0.0f) acc += w * qz_gp(V->attn_part_o)[(base + sp) * HD + tid];
        }
        const size_t idx = (size_t(m) * LOCAL_NQ + lh) * HD + tid;
        const float xv = (acc * s_scalar) * ag_cy_sigm(qz_gp(V->gate_tmp_d)[idx]);
        const float am = qz_amax32(fabsf(xv));
        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
        dst_qv[idx] = int8_t(qz_q8_code(xv, id));
        if ((tid & 31) == 0) dst_qs[size_t(m) * 64 + lh * (HD / 32) + (tid >> 5)] = qz_q8_scale(d);
    }
    if (lh == 0 && tid >= 48 && tid < 64) dst_qs[size_t(m) * 64 + tid] = 0.0f;
}

// ---------------------------------------------------------------------------
// 5. Expert-Deduplicated Weight-Shared MoE (56 layers!):
//    5a) k_ag_vg_moe_router_sh: Grid: (209), Block: (256), weight-shared across M tokens!
// ---------------------------------------------------------------------------
template <int M>
__global__ void __launch_bounds__(256, 4) k_ag_vg_moe_router_sh(
    const ag_ver_args * __restrict__ V,
    int l_idx,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    const ag_cy_layer * lw = &V->cy->L[l_idx];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (blockIdx.x == 208) {
        for (int m = wave; m < M; m += 4) {
            const float4 * sgv4 = reinterpret_cast<const float4 *>(qz_gp(lw->sh_gate_vec));
            const float4 * x4   = reinterpret_cast<const float4 *>(qz_gp(V->x_d) + size_t(m) * D);
            float s = 0.0f;
            for (int i = lane; i < D / 4; i += 64) {
                const float4 a = sgv4[i], b = x4[i];
                s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            s = qz_wsum_dpp(s);
            if (lane == 0) qz_gp(V->sh_gate_s_d)[m] = ag_vg_sigm_fast(s);
        }
        return;
    }

    // M <= 4: stage in LDS (<=10 KB, 4 blk/CU). M > 4: 0 B LDS direct L1/L2 (keeps 4 blk/CU vs 2!)
    constexpr bool USE_LDS = (M <= 4);
    __shared__ __attribute__((aligned(16))) int8_t s_aq[USE_LDS ? (M * D) : 16];
    __shared__ __attribute__((aligned(16))) float  s_as[USE_LDS ? (M * 96) : 4];
    if constexpr (USE_LDS) {
        ag_vg_stage_q8_2560<M>(tid, qv, qs, s_aq, s_as);
        __syncthreads();
    }

    const int r = blockIdx.x * 4 + wave;
    const int8_t * wv; const __half * ws; float * dst; int rl, stride;
    if (r < N_EXP) {
        wv = lw->router.v; ws = lw->router.s; dst = qz_gp(V->router_d); rl = r; stride = N_EXP;
    } else if (r < N_EXP + LOCAL_SH_INTER) {
        wv = lw->sh_gate.v; ws = lw->sh_gate.s; dst = qz_gp(V->sh_g_d); rl = r - N_EXP; stride = LOCAL_SH_INTER;
    } else {
        wv = lw->sh_up.v; ws = lw->sh_up.s; dst = qz_gp(V->sh_u_d); rl = r - N_EXP - LOCAL_SH_INTER; stride = LOCAL_SH_INTER;
    }
    float acc[M];
    if constexpr (USE_LDS) ag_vg_dot_2560_m_lds<M>(wv, ws, rl, s_aq, s_as, lane, acc);
    else                   ag_vg_dot_2560_m<M>(wv, ws, rl, qv, qs, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) dst[size_t(m) * stride + rl] = acc[m];
    }
}

//    5b) k_ag_vg_moe_topk_dedup: Grid: (1), Block: (512) -> ALL M tokens in parallel!
//        Top-10 raw logits FIRST (10 expf vs 512) + 100% parallel __ballot ascending-eid dedup (ZERO tid==0 loop!)
template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_moe_topk_dedup(
    const ag_ver_args * __restrict__ V,
    int32_t * __restrict__ out_ids,
    float   * __restrict__ out_wts,
    ag_vg_dedup * __restrict__ Dd
) {
    __shared__ uint32_t s_eid_mask[N_EXP];
    __shared__ int8_t   s_eid_slot[N_EXP * VER_M];
    __shared__ int32_t  s_wave_cnt[8];
    __shared__ unsigned int s_ck[M][64];
    __shared__ unsigned int s_cid[M][64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    s_eid_mask[tid] = 0u;
    __syncthreads();

    if (wave < M) {
        int32_t * ids_w = out_ids + wave * TOP_K;
        dg_opt::topk512_ballot_raw(
            qz_gp(V->router_d) + size_t(wave) * N_EXP, lane,
            ids_w, out_wts + wave * TOP_K, s_ck[wave], s_cid[wave]
        );
        if (lane < TOP_K) {
            const int my_id = ids_w[lane];
            atomicOr(&s_eid_mask[my_id], 1u << wave);
            s_eid_slot[my_id * VER_M + wave] = int8_t(lane);
        }
    }
    __syncthreads();

    // 100% parallel O(1) ascending-eid compaction via wave __ballot prefix sum (ZERO tid==0 loop!)
    const uint32_t msk = s_eid_mask[tid];
    const uint64_t bal = __ballot(msk != 0u);
    if (lane == 0) s_wave_cnt[wave] = __popcll(bal);
    __syncthreads();

    if (msk != 0u) {
        int base = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wave) base += s_wave_cnt[w];
        }
        const uint64_t lo_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
        const int u = base + __popcll(bal & lo_mask);
        Dd->u_eids[u] = tid;
        Dd->u_mask[u] = uint8_t(msk);
        int8_t * dst_s = Dd->u_slot + u * VER_M;
        const int8_t * src_s = s_eid_slot + tid * VER_M;
        #pragma unroll
        for (int j = 0; j < M; ++j) dst_s[j] = (msk & (1u << j)) ? src_s[j] : int8_t(-1);
    }
    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wave_cnt[w];
        Dd->u_cnt = tot;
    }
}

//    5c) k_ag_vg_moe_gu_dedup: Reads EACH unique repacked [E, K/32, N] MXFP4 expert ONCE across all M tokens!
//        Grid: (M * TOP_K * 10), Block: (256) [100% coalesced 256B = 4 CLs, 64/64 active lanes!]
template <int M>
__global__ void __launch_bounds__(256, 3) k_ag_vg_moe_gu_dedup(
    const ag_ver_args * __restrict__ V,
    int l_idx,
    const ag_vg_dedup * __restrict__ Dd,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    __shared__ float s_g[4][2][16];
    __shared__ float s_u[4][2][16];

    const int u = blockIdx.x / 10;
    const int tile = blockIdx.x - u * 10;
    if (u >= Dd->u_cnt) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int eid = __builtin_amdgcn_readfirstlane(Dd->u_eids[u]);
    const unsigned int mask = __builtin_amdgcn_readfirstlane(unsigned(Dd->u_mask[u]));
    const int cl = lane & 15;
    const int is_up = (lane >> 4) & 1;
    const int kh = lane >> 5;
    const int n_col = is_up * LOCAL_MOE_INTER + tile * 16 + cl;

    constexpr int NB_D = D / 32, NG_U = 2 * LOCAL_MOE_INTER;
    const ag_cy_layer * lw = &V->cy->L[l_idx];
    const char * gu_v = qz_sptr((const char *) lw->exp_gate_up.v);
    const char * gu_s = qz_sptr((const char *) lw->exp_gate_up.s);
    const size_t e_off = size_t(eid) * NB_D * NG_U;
    const auto rvg = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_v + e_off * 16), (short) 0, NB_D * NG_U * 16, 0x00027000);
    const auto rsg = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_s + e_off),      (short) 0, NB_D * NG_U,      0x00027000);

    float acc[M] = {};
    #pragma unroll 1
    for (int kb0 = 0; kb0 < NB_D; kb0 += 16) {
        const int ka = kb0 + wave * 2 + kh, kb = ka + 8;
        const unsigned int oa = unsigned(ka) * NG_U + unsigned(n_col);
        const unsigned int ob = unsigned(kb) * NG_U + unsigned(n_col);
        qz_v4u wa = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, oa << 4, 0, 2));
        const unsigned ea = __builtin_amdgcn_raw_buffer_load_b8(rsg, oa, 0, 2);
        const qz_v4u wb = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, ob << 4, 0, 2));
        const unsigned eb = __builtin_amdgcn_raw_buffer_load_b8(rsg, ob, 0, 2);
        asm volatile ("" : "+v"(wa.x) : "v"(wb.w), "v"(eb));
        unsigned int rem = mask;
        while (rem != 0u) {
            const int m = __builtin_amdgcn_readfirstlane(__ffs(int(rem)) - 1);
            rem &= (rem - 1u);
            acc[m] += ag_mxfp4_dot32(wa, ea,
                *(const uint4 *)(qv + m * D + ka * 32), *(const uint4 *)(qv + m * D + ka * 32 + 16), qs[m * 96 + ka]);
            acc[m] += ag_mxfp4_dot32(wb, eb,
                *(const uint4 *)(qv + m * D + kb * 32), *(const uint4 *)(qv + m * D + kb * 32 + 16), qs[m * 96 + kb]);
        }
    }
    unsigned int rem = mask;
    while (rem != 0u) {
        const int m = __builtin_amdgcn_readfirstlane(__ffs(int(rem)) - 1);
        rem &= (rem - 1u);
        if (is_up) s_u[wave][kh][cl] = acc[m]; else s_g[wave][kh][cl] = acc[m];
        __syncthreads();
        if (tid < 16) {
            float g = 0.0f, u_val = 0.0f;
            #pragma unroll
            for (int wv = 0; wv < 4; ++wv) {
                g += s_g[wv][0][tid] + s_g[wv][1][tid];
                u_val += s_u[wv][0][tid] + s_u[wv][1][tid];
            }
            const int slot = int(Dd->u_slot[u * VER_M + m]);
            qz_gp(V->moe_act_d)[(size_t(m) * TOP_K + slot) * LOCAL_MOE_INTER + tile * 16 + tid] = ag_vg_silu_fast(g) * u_val;
        }
        __syncthreads();
    }
}

//    5d-0) k_ag_vg_moe_act_q8: Quantize moe_act_d + SiLU(sh_g)*sh_u for all M tokens into global L1-cached buffers!
//          Grid: (M * 4), Block: (128) -> 1760 floats/token -> < 10 us!
template <int M>
__global__ void __launch_bounds__(128, 8) k_ag_vg_moe_act_q8(
    const ag_ver_args * __restrict__ V,
    int8_t * __restrict__ dst_qv,
    float  * __restrict__ dst_qs
) {
    const int m = blockIdx.x >> 2;
    const int part = blockIdx.x & 3;
    const int tid = threadIdx.x;
    const int i = part * 128 + tid;
    if (i >= AG_MOE_TOT_ACT / 4) return;
    float4 v;
    if (i < (TOP_K * LOCAL_MOE_INTER) / 4) {
        v = reinterpret_cast<const float4 *>(qz_gp(V->moe_act_d) + size_t(m) * TOP_K * LOCAL_MOE_INTER)[i];
    } else {
        const int si = i - (TOP_K * LOCAL_MOE_INTER) / 4;
        const float4 g = reinterpret_cast<const float4 *>(qz_gp(V->sh_g_d) + size_t(m) * LOCAL_SH_INTER)[si];
        const float4 u = reinterpret_cast<const float4 *>(qz_gp(V->sh_u_d) + size_t(m) * LOCAL_SH_INTER)[si];
        v = make_float4(ag_vg_silu_fast(g.x) * u.x, ag_vg_silu_fast(g.y) * u.y,
                        ag_vg_silu_fast(g.z) * u.z, ag_vg_silu_fast(g.w) * u.w);
    }
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
    reinterpret_cast<unsigned int *>(dst_qv + size_t(m) * AG_MOE_TOT_ACT)[i] =
          (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
        | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
    if ((i & 7) == 0) dst_qs[size_t(m) * 64 + (i >> 3)] = qz_q8_scale(d);
}

//    5d) k_ag_vg_moe_down_dedup: Zero-LDS Split-U=4 High-Occupancy 2-Expert-Pipelined MoE Down!
//        Grid: (4 * 160 + 80 = 720), Block: (128) -> __launch_bounds__(128, 4): 0 spills across ALL M!
template <int M>
__global__ void __launch_bounds__(128, 4) k_ag_vg_moe_down_dedup(
    const ag_ver_args * __restrict__ V,
    int l_idx,
    const float * __restrict__ moe_wts,
    const ag_vg_dedup * __restrict__ Dd,
    const int8_t * __restrict__ act_qv,
    const float  * __restrict__ act_qs,
    float * __restrict__ part_y
) {
    constexpr int NB_M = LOCAL_MOE_INTER / 32; // 5
    constexpr int DN_V = LOCAL_MOE_INTER / 2;  // 80
    constexpr int R_ACT_B = TOP_K * LOCAL_MOE_INTER; // 1600 B/token
    constexpr int R_ACT_S = TOP_K * NB_M;            // 50 floats/token
    // Always read act_qv/act_qs from L1/L2 cache (A/B proven -0.26 ms faster than 640x redundant LDS staging!)
    constexpr bool USE_LDS = false;
    __shared__ __attribute__((aligned(16))) int8_t s_aq[USE_LDS ? (M * R_ACT_B) : 16];
    __shared__ __attribute__((aligned(16))) float  s_as[USE_LDS ? (M * R_ACT_S) : 4];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const ag_cy_layer * lw = &V->cy->L[l_idx];
    const int sub = lane >> 3, li = lane & 7;

    if (blockIdx.x < 640) {
        if constexpr (USE_LDS) {
            #pragma unroll 1
            for (int idx = tid; idx < M * (R_ACT_B / 16); idx += 128) {
                const int m = idx / (R_ACT_B / 16);
                const int k = idx - m * (R_ACT_B / 16);
                reinterpret_cast<uint4 *>(s_aq + m * R_ACT_B)[k] =
                    *reinterpret_cast<const uint4 *>(act_qv + size_t(m) * AG_MOE_TOT_ACT + k * 16);
            }
            #pragma unroll 1
            for (int idx = tid; idx < M * R_ACT_S; idx += 128) {
                const int m = idx / R_ACT_S;
                const int k = idx - m * R_ACT_S;
                s_as[m * R_ACT_S + k] = act_qs[size_t(m) * 64 + k];
            }
            __syncthreads();
        }

        const int sp = blockIdx.x / 160;        // 0..3
        const int cb = blockIdx.x - sp * 160;   // 0..159
        const int gw = cb * 2 + wave;           // 0..319
        const int d0 = gw * 8;
        const int cl = lane & 7, kb = lane >> 3; // COALESCED: 8 contiguous cols (128B = 2 CLs!) x 5 K-blocks!
        const int d = d0 + cl;
        const int db = __builtin_amdgcn_readfirstlane(d0);
        const char * dv_base = qz_sptr((const char *) lw->exp_down.v);
        const char * ds_base = qz_sptr((const char *) lw->exp_down.s);
        const unsigned int voff = (kb < NB_M) ? unsigned((kb * D + cl) * 16) : unsigned(NB_M * D * 16);
        const unsigned int soff = (kb < NB_M) ? unsigned(kb * D + cl)        : unsigned(NB_M * D);
        const int u_cnt = __builtin_amdgcn_readfirstlane(Dd->u_cnt);
        const int u0 = (u_cnt * sp) >> 2;
        const int u1 = (u_cnt * (sp + 1)) >> 2;

        float acc[M] = {};
        if (u0 < u1) {
            int cur_eid = __builtin_amdgcn_readfirstlane(Dd->u_eids[u0]);
            unsigned int cur_mask = __builtin_amdgcn_readfirstlane(unsigned(Dd->u_mask[u0]));
            const int64_t p0 = int64_t(cur_eid) * NB_M * D + db;
            const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(dv_base + p0 * 16), (short) 0, NB_M * D * 16, 0x00027000);
            const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(ds_base + p0),      (short) 0, NB_M * D,      0x00027000);
            qz_v4u cur_w = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 2));
            unsigned cur_e = __builtin_amdgcn_raw_buffer_load_b8(rs0, soff, 0, 2);

            #pragma unroll 1
            for (int u = u0; u < u1; ++u) {
                qz_v4u nxt_w = {0, 0, 0, 0};
                unsigned nxt_e = 0, nxt_mask = 0;
                const bool has_nxt = (u + 1 < u1);
                if (has_nxt) {
                    const int nxt_eid = __builtin_amdgcn_readfirstlane(Dd->u_eids[u + 1]);
                    nxt_mask = __builtin_amdgcn_readfirstlane(unsigned(Dd->u_mask[u + 1]));
                    const int64_t pn = int64_t(nxt_eid) * NB_M * D + db;
                    const auto rvn = __builtin_amdgcn_make_buffer_rsrc((void *)(dv_base + pn * 16), (short) 0, NB_M * D * 16, 0x00027000);
                    const auto rsn = __builtin_amdgcn_make_buffer_rsrc((void *)(ds_base + pn),      (short) 0, NB_M * D,      0x00027000);
                    nxt_w = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvn, voff, 0, 2));
                    nxt_e = __builtin_amdgcn_raw_buffer_load_b8(rsn, soff, 0, 2);
                }
                unsigned int rem = cur_mask;
                while (rem != 0u) {
                    const int m = __builtin_amdgcn_readfirstlane(__ffs(int(rem)) - 1);
                    rem &= (rem - 1u);
                    const int kk = __builtin_amdgcn_readfirstlane(int(Dd->u_slot[u * VER_M + m]));
                    float vj = 0.0f;
                    if (kb < NB_M) {
                        const uint4 alo = USE_LDS
                            ? *(const uint4 *)(s_aq + m * R_ACT_B + kk * LOCAL_MOE_INTER + kb * 32)
                            : *(const uint4 *)(act_qv + size_t(m) * AG_MOE_TOT_ACT + kk * LOCAL_MOE_INTER + kb * 32);
                        const uint4 ahi = USE_LDS
                            ? *(const uint4 *)(s_aq + m * R_ACT_B + kk * LOCAL_MOE_INTER + kb * 32 + 16)
                            : *(const uint4 *)(act_qv + size_t(m) * AG_MOE_TOT_ACT + kk * LOCAL_MOE_INTER + kb * 32 + 16);
                        const float as_v = USE_LDS ? s_as[m * R_ACT_S + kk * NB_M + kb] : act_qs[size_t(m) * 64 + kk * NB_M + kb];
                        vj = ag_mxfp4_dot32(cur_w, cur_e, alo, ahi, as_v);
                    }
                    vj += __shfl_xor(vj, 32, 64);
                    vj += __shfl_xor(vj, 16, 64);
                    vj += __shfl_xor(vj, 8,  64);
                    acc[m] += moe_wts[m * TOP_K + kk] * vj;
                }
                cur_w = nxt_w; cur_e = nxt_e; cur_mask = nxt_mask;
            }
        }
        if (kb == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) part_y[(size_t(sp) * M + m) * D + d] = acc[m];
        }
    } else {
        // Weight-shared sh_down: reads sh_down ONCE for all M tokens!
        const int sgw = (blockIdx.x - 640) * 2 + wave;
        const int k32 = li >> 1;
        const char * sv_base = qz_sptr((const char *) lw->sh_down.v);
        const __half * ss_base = qz_sptr(lw->sh_down.s);
        const unsigned int sv0 = unsigned(sub * LOCAL_SH_INTER + li * 16);
        const unsigned int ss0 = unsigned((sub * NB_M + k32) * 2);
        const unsigned int sv1 = (li < 2) ? unsigned(sub * LOCAL_SH_INTER + 128 + li * 16) : unsigned(8 * LOCAL_SH_INTER);
        const unsigned int ss1 = (li < 2) ? unsigned((sub * NB_M + 4) * 2)                 : unsigned(8 * NB_M * 2);

        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int d0 = (sgw * 2 + g) * 8, d = d0 + sub;
            const int db = __builtin_amdgcn_readfirstlane(d0);
            const auto rvs = __builtin_amdgcn_make_buffer_rsrc((void *)(sv_base + int64_t(db) * LOCAL_SH_INTER), (short) 0, 8 * LOCAL_SH_INTER, 0x00027000);
            const auto rss = __builtin_amdgcn_make_buffer_rsrc((void *)(ss_base + int64_t(db) * NB_M),           (short) 0, 8 * NB_M * 2,       0x00027000);
            qz_v4u sw0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvs, sv0, 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rss, ss0, 0, 3);
            const qz_v4u sw1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvs, sv1, 0, 3));
            const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rss, ss1, 0, 3);
            asm volatile ("" : "+v"(sw0.x) : "v"(sw1.w), "v"(sh1));
            const float fsh0 = __half2float(__ushort_as_half(sh0));
            const float fsh1 = __half2float(__ushort_as_half(sh1));

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 a0 = *(const uint4 *)(act_qv + size_t(m) * AG_MOE_TOT_ACT + TOP_K * LOCAL_MOE_INTER + li * 16);
                const uint4 a1 = (li < 2) ? *(const uint4 *)(act_qv + size_t(m) * AG_MOE_TOT_ACT + TOP_K * LOCAL_MOE_INTER + 128 + li * 16) : make_uint4(0, 0, 0, 0);
                const float sa0 = act_qs[size_t(m) * 64 + TOP_K * NB_M + k32];
                const float sa1 = (li < 2) ? act_qs[size_t(m) * 64 + TOP_K * NB_M + 4] : 0.0f;
                int dta = 0, dtb = 0;
                DOT4(dta, sw0.x, a0.x); DOT4(dta, sw0.y, a0.y); DOT4(dta, sw0.z, a0.z); DOT4(dta, sw0.w, a0.w);
                DOT4(dtb, sw1.x, a1.x); DOT4(dtb, sw1.y, a1.y); DOT4(dtb, sw1.z, a1.z); DOT4(dtb, sw1.w, a1.w);
                dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
                float v = ((li & 1) == 0) ? (float(dta) * fsh0 * sa0 + float(dtb) * fsh1 * sa1) : 0.0f;
                v += qz_dpp<0x4E>(v); v += __shfl_xor(v, 4, 8);
                if (li == 0) qz_gp(V->sh_out_d)[size_t(m) * D + d] = qz_gp(V->sh_gate_s_d)[m] * v;
            }
        }
    }
}

//    5e) k_ag_vg_moe_down_reduce: Deterministic 4-split sum -> y_d[M, D] (Grid: (M * 10), Block: (256), < 10 us!)
template <int M>
__global__ void __launch_bounds__(256, 8) k_ag_vg_moe_down_reduce(
    const ag_ver_args * __restrict__ V,
    const float * __restrict__ part_y
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const size_t stride = size_t(M) * D;
    const float s0 = part_y[0 * stride + idx];
    const float s1 = part_y[1 * stride + idx];
    const float s2 = part_y[2 * stride + idx];
    const float s3 = part_y[3 * stride + idx];
    qz_gp(V->y_d)[idx] = (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ uint2 ag_f4_to_bf16x4(float4 v) {
    auto cvt = [](float f) -> unsigned int {
        const unsigned int u = __float_as_uint(f);
        return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    };
    return make_uint2(cvt(v.x) | (cvt(v.y) << 16), cvt(v.z) | (cvt(v.w) << 16));
}
__device__ __forceinline__ float4 ag_bf16x4_to_f4(uint2 b) {
    return make_float4(
        __uint_as_float(b.x << 16),
        __uint_as_float(b.x & 0xFFFF0000u),
        __uint_as_float(b.y << 16),
        __uint_as_float(b.y & 0xFFFF0000u));
}

// Batched 1-roundtrip {c^3, c^2} NO_INV NT_STORE 2-hop P2P AllReduce ONLY (stores sum back to V->y_d!)
// BF16_WIRE=false (default): 100% lossless FP32 | BF16_WIRE=true (opt-in QZ_AGNES_P2P_BF16=1): 2x less PCIe BW!
template <int M, bool BF16_WIRE = false>
__global__ void __launch_bounds__(256, 1) k_ag_vg_ar_c3c2_only(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P,
    unsigned int * __restrict__ ar_cnt1,
    unsigned int * __restrict__ ar_cnt2,
    int xs_off, int add_sh,
    dg_opt::exch_c3_ptrs cp
) {
    constexpr int SLICE4 = (D / 4) / 4; // 160 float4s per CTA per token
    __shared__ __attribute__((aligned(16))) float4 s_own[M * SLICE4];

    const ag_cy_args * Ap = V->cy;
    const int tid = threadIdx.x, s = blockIdx.x;
    const unsigned int xs = P->base_xs + unsigned(xs_off);
    const size_t soff = size_t(xs & 1u) * size_t(Ap->slot_stride);
    float4 * y4 = reinterpret_cast<float4 *>(qz_gp(V->y_d));
    const float4 * sh4 = add_sh ? reinterpret_cast<const float4 *>(qz_gp(V->sh_out_d)) : nullptr;

    float4 * dst1 = reinterpret_cast<float4 *>(cp.xin_peer1 + soff);
    const float4 * src1 = reinterpret_cast<const float4 *>(cp.xin_mine1 + soff);
    float4 * dst2 = reinterpret_cast<float4 *>(cp.xin_peer2 + soff);
    const float4 * src2 = reinterpret_cast<const float4 *>(cp.xin_mine2 + soff);
    uint64_t * dst1_b = reinterpret_cast<uint64_t *>(cp.xin_peer1 + soff);
    const uint64_t * src1_b = reinterpret_cast<const uint64_t *>(cp.xin_mine1 + soff);
    uint64_t * dst2_b = reinterpret_cast<uint64_t *>(cp.xin_peer2 + soff);
    const uint64_t * src2_b = reinterpret_cast<const uint64_t *>(cp.xin_mine2 + soff);
    const bool rev1 = (cp.rev1 != 0), rev2 = (cp.rev2 != 0);

    // Hop 1: push all M tokens' slice s to peer c^3 (1 single flag roundtrip!)
    if (tid < SLICE4) {
        const int i4 = s * SLICE4 + tid;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int idx = m * (D / 4) + i4;
            float4 a = y4[idx];
            if (sh4) { const float4 sh = sh4[idx]; a.x += sh.x; a.y += sh.y; a.z += sh.z; a.w += sh.w; }
            s_own[m * SLICE4 + tid] = a;
            if constexpr (BF16_WIRE) {
                const uint2 b = ag_f4_to_bf16x4(a);
                __builtin_nontemporal_store(uint64_t(b.x) | (uint64_t(b.y) << 32), dst1_b + idx);
            } else {
                dg_opt::nt_store_f4(dst1 + idx, a);
            }
        }
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (tid == 0) {
        __threadfence_system();
        const unsigned int prev = __scoped_atomic_fetch_add(ar_cnt1, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev + 1u == 4u) {
            *ar_cnt1 = 0u;
            auto * gf = reinterpret_cast<unsigned int __attribute__((address_space(1))) *>(uintptr_t(cp.xflag_peer1));
            __scoped_atomic_store_n(gf, xs, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        const auto * gfm = reinterpret_cast<const unsigned int __attribute__((address_space(1))) *>(uintptr_t(cp.xflag_mine1));
        unsigned int sp = 0u;
        while ((int)(__scoped_atomic_load_n(gfm, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - xs) < 0)
            if (++sp >= 64u) __builtin_amdgcn_s_sleep(1);
    }
    dg_opt::lds_sync_fast();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // Hop 2: sum pair (own + p1), push all M tokens' slice s to peer c^2
    if (tid < SLICE4) {
        const int i4 = s * SLICE4 + tid;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int idx = m * (D / 4) + i4;
            const float4 own = s_own[m * SLICE4 + tid];
            const float4 p1 = BF16_WIRE
                ? ag_bf16x4_to_f4(__builtin_bit_cast(uint2, __builtin_nontemporal_load(src1_b + idx)))
                : dg_opt::nt_load_f4(src1 + idx);
            const float4 pair = rev1
                ? make_float4(__fadd_rn(p1.x, own.x), __fadd_rn(p1.y, own.y), __fadd_rn(p1.z, own.z), __fadd_rn(p1.w, own.w))
                : make_float4(__fadd_rn(own.x, p1.x), __fadd_rn(own.y, p1.y), __fadd_rn(own.z, p1.z), __fadd_rn(own.w, p1.w));
            s_own[m * SLICE4 + tid] = pair;
            if constexpr (BF16_WIRE) {
                const uint2 b = ag_f4_to_bf16x4(pair);
                __builtin_nontemporal_store(uint64_t(b.x) | (uint64_t(b.y) << 32), dst2_b + idx);
            } else {
                dg_opt::nt_store_f4(dst2 + idx, pair);
            }
        }
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (tid == 0) {
        __threadfence_system();
        const unsigned int prev = __scoped_atomic_fetch_add(ar_cnt2, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev + 1u == 4u) {
            *ar_cnt2 = 0u;
            auto * gf = reinterpret_cast<unsigned int __attribute__((address_space(1))) *>(uintptr_t(cp.xflag_peer2));
            __scoped_atomic_store_n(gf, xs, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        const auto * gfm = reinterpret_cast<const unsigned int __attribute__((address_space(1))) *>(uintptr_t(cp.xflag_mine2));
        unsigned int sp = 0u;
        while ((int)(__scoped_atomic_load_n(gfm, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - xs) < 0)
            if (++sp >= 64u) __builtin_amdgcn_s_sleep(1);
    }
    dg_opt::lds_sync_fast();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // Disjoint slice merge directly into V->y_d (0 global re-reads of y_d or src1!)
    if (tid < SLICE4) {
        const int i4 = s * SLICE4 + tid;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int idx = m * (D / 4) + i4;
            const float4 pair = s_own[m * SLICE4 + tid];
            const float4 p2 = BF16_WIRE
                ? ag_bf16x4_to_f4(__builtin_bit_cast(uint2, __builtin_nontemporal_load(src2_b + idx)))
                : dg_opt::nt_load_f4(src2 + idx);
            y4[idx] = rev2
                ? make_float4(__fadd_rn(p2.x, pair.x), __fadd_rn(p2.y, pair.y), __fadd_rn(p2.z, pair.z), __fadd_rn(p2.w, pair.w))
                : make_float4(__fadd_rn(pair.x, p2.x), __fadd_rn(pair.y, p2.y), __fadd_rn(pair.z, p2.z), __fadd_rn(pair.w, p2.w));
        }
    }
}

// Fully parallel Inject + Pre-Norm + Q8_0 Quant across M * 4 CTAs (8/16/32 CUs in parallel!)
template <int M>
__global__ void __launch_bounds__(512, 1) k_ag_vg_inject_prenorm_m(
    const ag_ver_args * __restrict__ V,
    int next_l_idx, int next_sub_idx
) {
    __shared__ __attribute__((aligned(16))) float4 s_mix[D / 4];
    __shared__ float s_red[8];
    const ag_cy_args * Ap = V->cy;
    const int tid = threadIdx.x, m = blockIdx.x >> 2, s = blockIdx.x & 3;
    const float * ip = qz_gp(V->inj_part_d) + (m * HC + s) * HC;
    const float inj_s = 2.0f * ag_vg_sigm_fast((ip[0] + ip[1] + ip[2] + ip[3]) * 0.25f);
    const float4 * y4 = reinterpret_cast<const float4 *>(qz_gp(V->y_d)) + size_t(m) * (D / 4);
    float4 * hp4 = reinterpret_cast<float4 *>(qz_gp(V->h_d) + (size_t(m) * HC + s) * D);
    const float * next_nw = (next_l_idx >= 0) ? Ap->L[next_l_idx].hc[next_sub_idx].norm
                          : ((next_l_idx == -1) ? Ap->final_hc.norm : nullptr);
    const bool has_hi = (tid + 512 < D / 4);
    float ss = 0.0f;
    {
        const float4 v = y4[tid];
        float4 r = hp4[tid];
        r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
        hp4[tid] = r;
        if (next_nw) { s_mix[tid] = r; ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w; }
    }
    if (has_hi) {
        const int i = tid + 512;
        const float4 v = y4[i];
        float4 r = hp4[i];
        r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
        hp4[i] = r;
        if (next_nw) { s_mix[i] = r; ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w; }
    }
    if (next_nw) {
        const float inv = rsqrtf(ag_dg_bsum512(ss, s_red) / float(D) + Ap->rms_eps);
        const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(next_nw) + s * D);
        float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(V->h_norm_d) + (size_t(m) * HC + s) * D);
        unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(V->qx_v) + (size_t(m) * HC + s) * D);
        float * qs = qz_gp(V->qx_s) + (size_t(m) * HC + s) * (D / 32);
        for (int base = 0; base < D / 4; base += 512) {
            const int i = base + tid;
            if (i < D / 4) {
                const float4 r = s_mix[i], w = nw4[i];
                const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
                const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
                hn4[i] = make_float4(x0, x1, x2, x3);
                float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                qv4[i] = (unsigned(qz_q8_code(x0, id)) & 0xffu) | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                       | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                if ((i & 7) == 0) qs[i >> 3] = qz_q8_scale(d);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Weight-Shared LM Head + Single-Roundtrip P2P Argmax for M tokens!
// ---------------------------------------------------------------------------
template <int M>
__global__ void __launch_bounds__(256, 3) k_ag_vg_lm_head(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs,
    float   * __restrict__ blk_bv,
    int32_t * __restrict__ blk_bi
) {
    __shared__ float   s_bv[M][4];
    __shared__ int32_t s_bi[M][4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    const ag_cy_args * Ap = V->cy;
    const bool wl = (P->want_logits != 0);
    float my_bv[M]; int32_t my_bi[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { my_bv[m] = -1e30f; my_bi[m] = 0x7fffffff; }

    const int r_base = blockIdx.x * 32 + wave * 8;
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const int r = r_base + k;
        float v[M];
        ag_vg_dot_2560_m<M>(Ap->lm_head.v, Ap->lm_head.s, r, qv, qs, lane, v);
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if (wl) qz_gp(V->batch_logits_d)[size_t(m) * LOCAL_VOCAB + r] = v[m];
                if (v[m] > my_bv[m] || (v[m] == my_bv[m] && r < my_bi[m])) { my_bv[m] = v[m]; my_bi[m] = r; }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) { s_bv[m][wave] = my_bv[m]; s_bi[m][wave] = my_bi[m]; }
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float bv = s_bv[m][0]; int32_t bi = s_bi[m][0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_bv[m][w] > bv || (s_bv[m][w] == bv && s_bi[m][w] < bi)) { bv = s_bv[m][w]; bi = s_bi[m][w]; }
            }
            blk_bv[size_t(m) * AG_DG_LM_BLKS + blockIdx.x] = bv;
            blk_bi[size_t(m) * AG_DG_LM_BLKS + blockIdx.x] = Ap->card * LOCAL_VOCAB + bi;
        }
    }
}

template <int M>
__global__ void __launch_bounds__(256, 1) k_ag_vg_argmax_p2p(
    const ag_ver_args * __restrict__ V,
    const ag_vg_params * __restrict__ P,
    const float   * __restrict__ blk_bv,
    const int32_t * __restrict__ blk_bi
) {
    __shared__ float   s_bv[4];
    __shared__ int32_t s_bi[4];
    __shared__ float   s_mv[M];
    __shared__ int32_t s_mi[M];
    const ag_cy_args * Ap = V->cy;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    for (int m = 0; m < M; ++m) {
        float bv = -1e30f; int32_t bi = 0x7fffffff;
        for (int i = tid; i < AG_DG_LM_BLKS; i += 256) {
            const float v = blk_bv[size_t(m) * AG_DG_LM_BLKS + i];
            const int32_t id = blk_bi[size_t(m) * AG_DG_LM_BLKS + i];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 64); const int32_t oi = __shfl_xor(bi, o, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_bv[wave] = bv; s_bi[wave] = bi; }
        __syncthreads();
        if (tid == 0) {
            float lv = s_bv[0]; int32_t li = s_bi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_bv[w] > lv || (s_bv[w] == lv && s_bi[w] < li)) { lv = s_bv[w]; li = s_bi[w]; }
            }
            s_mv[m] = lv;
            s_mi[m] = li;
        }
        __syncthreads();
    }
    // Single P2P roundtrip for ALL M tokens (uses xhm_card0[128..] so zero collision with k_ag_dg_argmax_p2p!)
    if (tid == 0) {
        const int card = Ap->card;
        const unsigned int seq = P->hm_seq;
        float * slot_base = Ap->xhm_card0 + 128 + size_t(seq & 1u) * (TP * VER_M * 2);
        float * hm = slot_base + size_t(card * VER_M) * 2;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            hm[m * 2 + 0] = s_mv[m];
            hm[m * 2 + 1] = __int_as_float(s_mi[m]);
        }
        __threadfence_system();
        __hip_atomic_store(Ap->xhm_flag_card0 + card, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (card == 0) {
            for (int c = 0; c < TP; ++c) {
                while ((int)(__hip_atomic_load(Ap->xhm_flag_card0 + c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0)
                    __builtin_amdgcn_s_sleep(1);
            }
            __builtin_amdgcn_buffer_wbinvl1();
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float wv = slot_base[m * 2 + 0];
                int32_t wi = __float_as_int(slot_base[m * 2 + 1]);
                for (int c = 1; c < TP; ++c) {
                    const float cv = slot_base[(c * VER_M + m) * 2 + 0];
                    const int32_t ci = __float_as_int(slot_base[(c * VER_M + m) * 2 + 1]);
                    if (cv > wv || (cv == wv && ci < wi)) { wv = cv; wi = ci; }
                }
                qz_gp(V->best_id_d)[m] = wi;
            }
        }
    }
}

} // namespace agnes
