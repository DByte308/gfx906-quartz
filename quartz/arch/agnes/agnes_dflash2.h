#pragma once
#pragma clang fp contract(off)

// TP4-Sharded, Fused-Head, Full-HIP-Graph DFlash2 Block-Diffusion Drafter for Agnes-3.1-Pro.
// - Compatible with Dyluhn/Agnes-3.1-Pro-DFlash2 (Q8_0 GGUF, 611.5 MB, 81 tensors)
// - tap_shift = 0 default ({6, 16, 34, 44, 54} = completed outputs of target layers [5, 15, 33, 43, 53])
// - 5-layer conv+GQA+SwiGLU backbone sharded across TP4 (~130 MB/card instead of 475 MB on Card 0!)
//     Q: 32 -> 8/card, KV: 8 -> 2/card, FF: 7680 -> 1920/card, 2x tiny 80 KB 2-hop P2P AR per layer
// - Fused Vocab LM-Head + Per-Block Bitonic Top-32 across all 4 cards (eliminates HBM logits & 3-CU scan!)
// - Entire TP4 draft round (backbone + P2P AR + fused head + top-32 gather + selector) in 1 HIP-Graph/card!
// - Tracks df_valid_begin / df_valid_end so 2048-slot KV ring never serves stale entries after prefix restore
// - Returns picked_q[0..6] (exact top-16 softmax mass) for proactive df_pick_T in {1, 2, 4, 8}
// - Supports both greedy (exact top-16 conditional codebook selector) and sampled=1 (top-32 logits for lossless temp>0!)

#include "agnes_hparams.h"
#include "agnes_cycle.h"
#include "gguf.h"
#include "loader.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace agnes {

inline constexpr int DF_L         = 5;
inline constexpr int DF_T         = 8;          // anchor + 7 mask rows
inline constexpr int DF_P         = 7;          // 7 draft proposals
inline constexpr int DF_D         = 2560;       // hidden size
inline constexpr int DF_CTX_IN    = DF_L * DF_D;// 12800 (5 concatenated 4-stream-mean taps)
inline constexpr int DF_FF        = 7680;       // global FFN intermediate
inline constexpr int DF_FF_L      = DF_FF / TP; // 1920/card
inline constexpr int DF_HQ        = 32;         // global Q heads
inline constexpr int DF_HQ_L      = DF_HQ / TP; // 8/card
inline constexpr int DF_HKV       = 8;          // global KV heads (GQA 4:1)
inline constexpr int DF_HKV_L     = DF_HKV / TP;// 2/card
inline constexpr int DF_HD        = 128;        // head dim
inline constexpr int DF_GQA       = DF_HQ / DF_HKV; // 4
inline constexpr int DF_GRP       = 16;         // conv group size
inline constexpr int DF_NG        = DF_D / DF_GRP;  // 160
inline constexpr int DF_DYN       = 4 * DF_NG;  // 640 (2 sides x 2 taps x 160 groups)
inline constexpr int DF_WIN       = 2048;       // sliding window
inline constexpr int DF_RANK      = 256;        // selector rank
inline constexpr int DF_TOP       = 16;         // selector codebook top-16
inline constexpr int DF_SAMP_K    = 16;         // exact match to selector top-16 (cuts LM sort/P2P in half!)
inline constexpr int DF_MASK      = 248077;     // <|MASK|>
inline constexpr int DF_NSPL      = 30;         // max K-splits (30 x 2 local KV heads = 60 blocks on 60 CUs!)
inline constexpr int DF_ATILE     = 16;
inline constexpr int DF_PW        = 2 + DF_HD;  // [m, l, o[0..127]]
inline constexpr int DF_CTX_TILE  = 64;
inline constexpr int DF_LM_BLKS   = 180;        // 60 CUs x 3 blocks/CU (L1/L2 cached a_qv -> no 20KB LDS bottleneck!)
inline constexpr double DF_ROPE_BASE = 10000.0;
inline constexpr float  DF_EPS       = 1e-6f;

// Input-layer indices: shift=0 -> {6, 16, 34, 44, 54} (completed outputs of target layers [5, 15, 33, 43, 53])
inline constexpr int DF_TAP_LAYERS[DF_L] = { 6, 16, 34, 44, 54 };

__host__ __device__ __forceinline__ int ag_df_tap_index(int l_in, int shift = 0) {
    #pragma unroll
    for (int i = 0; i < DF_L; ++i) {
        if (DF_TAP_LAYERS[i] + shift == l_in) return i;
    }
    return -1;
}

struct ag_df_samp_cfg {
    float    temp;
    int32_t  top_k;
    float    top_p;
    float    min_p;
    int32_t  min_keep;
    int32_t  n_order;
    int32_t  order[8];
    uint32_t seed;
};

struct ag_df_meta {
    int32_t        anchor_tok;
    int32_t        abs_pos;
    int32_t        lo;
    int32_t        n_scan;
    int32_t        nspl;
    int32_t        cks;
    uint32_t       ar_seq;
    uint32_t       lm_seq;
    int32_t        sampled;
    ag_df_samp_cfg smp;
};

struct ag_df_out {
    int32_t ids[DF_P];
    float   picked_q[DF_P];
};

struct ag_df_draft_dist {
    int32_t picked_id[DF_P];
    float   picked_q[DF_P];
    int32_t n_draft = 0;
};

// Exact mirror of core/sampler.h qz_keyed_gumbel for bit-identical Gumbel noise coupling!
__device__ __forceinline__ double ag_df_keyed_gumbel(uint32_t seed, int64_t idx, int id) {
    auto mix = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    const uint64_t h = mix(mix(mix((uint64_t) seed) ^ (uint64_t) idx) ^ (uint64_t) (uint32_t) id);
    const double u = ((double) (h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(-log(u));
}

// ---------------------------------------------------------------------------
// Bitonic sort helpers (64-lane descending, tie-break smallest token ID)
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool ag_df_tk_better(float av, int ai, float bv, int bi) {
    return (av > bv) || (av == bv && ai < bi);
}

template <int J>
__device__ __forceinline__ float ag_df_bxor_f(float x) {
    if constexpr (J == 1)       return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xB1, 0xF, 0xF, false));
    else if constexpr (J == 2)  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4E, 0xF, 0xF, false));
    else if constexpr (J == 4)  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x1F | (4 << 10)));
    else if constexpr (J == 8)  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x128, 0xF, 0xF, false));
    else if constexpr (J == 16) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));
    else                        return __shfl_xor(x, 32, 64);
}

template <int J>
__device__ __forceinline__ int ag_df_bxor_i(int x) {
    if constexpr (J == 1)       return __builtin_amdgcn_mov_dpp(x, 0xB1, 0xF, 0xF, false);
    else if constexpr (J == 2)  return __builtin_amdgcn_mov_dpp(x, 0x4E, 0xF, 0xF, false);
    else if constexpr (J == 4)  return __builtin_amdgcn_ds_swizzle(x, 0x1F | (4 << 10));
    else if constexpr (J == 8)  return __builtin_amdgcn_mov_dpp(x, 0x128, 0xF, 0xF, false);
    else if constexpr (J == 16) return __builtin_amdgcn_ds_swizzle(x, 0x401F);
    else                        return __shfl_xor(x, 32, 64);
}

template <int K, int J>
__device__ __forceinline__ void ag_df_bitonic_step(float & v, int & id, int lane) {
    const float ov = ag_df_bxor_f<J>(v);
    const int oi = ag_df_bxor_i<J>(id);
    const bool want_better = ((lane & J) == 0) ^ ((lane & K) != 0);
    const bool other_better = ag_df_tk_better(ov, oi, v, id);
    if (want_better ? other_better : !other_better) { v = ov; id = oi; }
}

__device__ __forceinline__ void ag_df_bitonic64_desc(float & v, int & id, int lane) {
    ag_df_bitonic_step<2, 1>(v, id, lane);
    ag_df_bitonic_step<4, 2>(v, id, lane);  ag_df_bitonic_step<4, 1>(v, id, lane);
    ag_df_bitonic_step<8, 4>(v, id, lane);  ag_df_bitonic_step<8, 2>(v, id, lane);  ag_df_bitonic_step<8, 1>(v, id, lane);
    ag_df_bitonic_step<16, 8>(v, id, lane); ag_df_bitonic_step<16, 4>(v, id, lane); ag_df_bitonic_step<16, 2>(v, id, lane); ag_df_bitonic_step<16, 1>(v, id, lane);
    ag_df_bitonic_step<32, 16>(v, id, lane); ag_df_bitonic_step<32, 8>(v, id, lane); ag_df_bitonic_step<32, 4>(v, id, lane); ag_df_bitonic_step<32, 2>(v, id, lane); ag_df_bitonic_step<32, 1>(v, id, lane);
    ag_df_bitonic_step<64, 32>(v, id, lane); ag_df_bitonic_step<64, 16>(v, id, lane); ag_df_bitonic_step<64, 8>(v, id, lane); ag_df_bitonic_step<64, 4>(v, id, lane); ag_df_bitonic_step<64, 2>(v, id, lane); ag_df_bitonic_step<64, 1>(v, id, lane);
}

// ---------------------------------------------------------------------------
// 0. 4-Stream Mean Tap Extraction: dst[t, slot*D + d] = 0.25 * sum_{s=0..3} h_d[t, s*D + d]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 8) k_ag_df_tap_mean(
    const float * __restrict__ h_d,
    float * __restrict__ taps_5x,
    int tap_slot,
    int n_rows
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int t = idx / DF_D;
    const int d = idx - t * DF_D;
    if (t >= n_rows) return;
    const float * h = h_d + size_t(t) * HCD + d;
    const float m = 0.25f * ((h[0 * DF_D] + h[1 * DF_D]) + (h[2 * DF_D] + h[3 * DF_D]));
    taps_5x[size_t(t) * DF_CTX_IN + size_t(tap_slot) * DF_D + d] = m;
}

// ---------------------------------------------------------------------------
// 1. Generic Q8_0 Quantizer (width % 256 == 0)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 8) k_ag_df_quant_q8(
    const float * __restrict__ src,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs
) {
    const size_t e = size_t(blockIdx.x) * 256 + threadIdx.x;
    const float v = src[e];
    const float am = qz_amax32(fabsf(v));
    const float d = am / 127.0f;
    const float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    qv[e] = int8_t(qz_q8_code(v, id));
    if ((threadIdx.x & 31) == 0) qs[e >> 5] = qz_q8_scale(d);
}

__device__ __forceinline__ void ag_df_quant32_f4(
    float x0, float x1, float x2, float x3,
    unsigned int * codes4, float * scales, size_t idx4
) {
    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    am = fmaxf(am, qz_dpp<0xB1>(am));
    am = fmaxf(am, qz_dpp<0x4E>(am));
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    codes4[idx4] = (unsigned(qz_q8_code(x0, id)) & 0xffu)
                 | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                 | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16)
                 | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
    if ((threadIdx.x & 7) == 0) scales[idx4 >> 3] = qz_q8_scale(am / 127.0f);
}

// ---------------------------------------------------------------------------
// 2. Weight-Shared Multi-Row Q8_0 GEMV (T = 1..8 rows, any K % 32 == 0)
// ---------------------------------------------------------------------------
template <int T>
__global__ void __launch_bounds__(256, 4) k_ag_df_gemv_t(
    const int8_t * __restrict__ aq,
    const float  * __restrict__ as,
    const int8_t * __restrict__ wv,
    const __half * __restrict__ ws,
    int K, int N, int n_rows,
    float * __restrict__ out
) {
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int r = blockIdx.x * 4 + wave;
    const int row0 = blockIdx.y * T;
    if (r >= N || row0 >= n_rows) return;

    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r)));
    const int k32 = lane >> 1;
    const int n_chunks = (K + 1023) >> 10;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * K), (short) 0, unsigned(K), 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (K >> 5)), (short) 0, unsigned((K >> 5) * 2), 0x00027000);
    const int ks_stride = K >> 5;

    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    #pragma unroll 1
    for (int c = 0; c < n_chunks; ++c) {
        const int boff = c * 1024 + lane * 16;
        if (boff < K) {
            const qz_v4u w = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(boff), 0, 3));
            const unsigned short sh = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((c * 32 + k32) * 2), 0, 3);
            const float sw = __half2float(__ushort_as_half(sh));
            const int soff = c * 32 + k32;
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const int rr = row0 + t;
                if (rr < n_rows) {
                    const uint4 a = *reinterpret_cast<const uint4 *>(aq + size_t(rr) * K + boff);
                    int d = 0;
                    DOT4(d, w.x, a.x); DOT4(d, w.y, a.y); DOT4(d, w.z, a.z); DOT4(d, w.w, a.w);
                    d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                    acc[t] += float(d) * sw * as[size_t(rr) * ks_stride + soff];
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = qz_wsum_even32_exact(acc[t]);
        if (lane == 0 && row0 + t < n_rows) out[size_t(row0 + t) * N + r] = sum;
    }
}

// ---------------------------------------------------------------------------
// 2b. Fast L1/L2-Cached 2-Row/Wave (8x2) Coalesced Q8_0 GEMV for DF_T=8 Draft Rows!
//     0 B LDS, 0 __syncthreads(), 3-4 blocks/CU -> eliminates 125 MB/round redundant LDS writes!
// ---------------------------------------------------------------------------
template <int K, int MIN_BLKS>
__global__ void __launch_bounds__(256, MIN_BLKS) k_ag_df_gemv8_lds(
    const int8_t * __restrict__ aq,
    const float  * __restrict__ as,
    const int8_t * __restrict__ wv,
    const __half * __restrict__ ws,
    int N,
    float * __restrict__ out
) {
    constexpr int KS = K / 32;
    constexpr int NC = (K + 1023) / 1024;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;

    const int r0 = blockIdx.x * 8 + wave * 2;
    if (r0 >= N) return;
    const int r1 = min(r0 + 1, N - 1);
    const int64_t rb0 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int64_t rb1 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r1)));
    const int k32 = lane >> 1;

    const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb0 * K), (short) 0, unsigned(K), 0x00027000);
    const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb0 * KS),               (short) 0, unsigned(KS * 2), 0x00027000);
    const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb1 * K), (short) 0, unsigned(K), 0x00027000);
    const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb1 * KS),               (short) 0, unsigned(KS * 2), 0x00027000);

    float acc0[DF_T] = {};
    float acc1[DF_T] = {};

    #pragma unroll 1
    for (int c = 0; c < NC; ++c) {
        const int boff = c * 1024 + lane * 16;
        if (boff < K) {
            const int soff = c * 32 + k32;
            const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, unsigned(boff), 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, unsigned(soff * 2), 0, 3);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, unsigned(boff), 0, 3));
            const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, unsigned(soff * 2), 0, 3);
            const float sw0 = __half2float(__ushort_as_half(sh0));
            const float sw1 = __half2float(__ushort_as_half(sh1));
            #pragma unroll
            for (int t = 0; t < DF_T; ++t) {
                const uint4 a = *reinterpret_cast<const uint4 *>(aq + t * K + boff);
                const float sa = as[t * KS + soff];
                int d0 = 0, d1 = 0;
                DOT4(d0, w0.x, a.x); DOT4(d0, w0.y, a.y); DOT4(d0, w0.z, a.z); DOT4(d0, w0.w, a.w);
                DOT4(d1, w1.x, a.x); DOT4(d1, w1.y, a.y); DOT4(d1, w1.z, a.z); DOT4(d1, w1.w, a.w);
                d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
                d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                acc0[t] = __builtin_fmaf(float(d0), sw0 * sa, acc0[t]);
                acc1[t] = __builtin_fmaf(float(d1), sw1 * sa, acc1[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < DF_T; ++t) {
        const float v0 = qz_wsum_even32_exact(acc0[t]);
        const float v1 = qz_wsum_even32_exact(acc1[t]);
        if (lane == 0) {
            out[size_t(t) * N + r0] = v0;
            if (r0 + 1 < N) out[size_t(t) * N + r0 + 1] = v1;
        }
    }
}

// Fast fused Q+K+V GEMV (N = 1024 + 256 + 256 = 1536, 0 B LDS, 3 blocks/CU!)
__global__ void __launch_bounds__(256, 3) k_ag_df_gemv8_qkv_lds(
    const int8_t * __restrict__ aq,
    const float  * __restrict__ as,
    const int8_t * __restrict__ wv,
    const __half * __restrict__ ws,
    float * __restrict__ q_out,
    float * __restrict__ k_out,
    float * __restrict__ v_out
) {
    constexpr int K  = DF_D;
    constexpr int KS = K / 32;             // 80
    constexpr int NQ = DF_HQ_L * DF_HD;    // 1024
    constexpr int NK = DF_HKV_L * DF_HD;   // 256
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;

    const int r0 = blockIdx.x * 8 + wave * 2;
    const int r1 = r0 + 1;
    const int64_t rb0 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int64_t rb1 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r1)));
    const int k32 = lane >> 1;

    const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb0 * K), (short) 0, unsigned(K), 0x00027000);
    const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb0 * KS),               (short) 0, unsigned(KS * 2), 0x00027000);
    const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb1 * K), (short) 0, unsigned(K), 0x00027000);
    const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb1 * KS),               (short) 0, unsigned(KS * 2), 0x00027000);

    float acc0[DF_T] = {};
    float acc1[DF_T] = {};

    #pragma unroll 1
    for (int c = 0; c < 3; ++c) {
        const int boff = c * 1024 + lane * 16;
        if (boff < K) {
            const int soff = c * 32 + k32;
            const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, unsigned(boff), 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, unsigned(soff * 2), 0, 3);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, unsigned(boff), 0, 3));
            const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, unsigned(soff * 2), 0, 3);
            const float sw0 = __half2float(__ushort_as_half(sh0));
            const float sw1 = __half2float(__ushort_as_half(sh1));
            #pragma unroll
            for (int t = 0; t < DF_T; ++t) {
                const uint4 a = *reinterpret_cast<const uint4 *>(aq + t * K + boff);
                const float sa = as[t * KS + soff];
                int d0 = 0, d1 = 0;
                DOT4(d0, w0.x, a.x); DOT4(d0, w0.y, a.y); DOT4(d0, w0.z, a.z); DOT4(d0, w0.w, a.w);
                DOT4(d1, w1.x, a.x); DOT4(d1, w1.y, a.y); DOT4(d1, w1.z, a.z); DOT4(d1, w1.w, a.w);
                d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
                d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                acc0[t] = __builtin_fmaf(float(d0), sw0 * sa, acc0[t]);
                acc1[t] = __builtin_fmaf(float(d1), sw1 * sa, acc1[t]);
            }
        }
    }

    float * dst = (r0 < NQ) ? (q_out + r0) : ((r0 < NQ + NK) ? (k_out + (r0 - NQ)) : (v_out + (r0 - NQ - NK)));
    const int stride = (r0 < NQ) ? NQ : NK;
    #pragma unroll
    for (int t = 0; t < DF_T; ++t) {
        const float v0 = qz_wsum_even32_exact(acc0[t]);
        const float v1 = qz_wsum_even32_exact(acc1[t]);
        if (lane == 0) {
            dst[size_t(t) * stride]     = v0;
            dst[size_t(t) * stride + 1] = v1;
        }
    }
}

// Fast fused Gate+Up GEMV (N = 1920 + 1920 = 3840, 0 B LDS, 3 blocks/CU!)
__global__ void __launch_bounds__(256, 3) k_ag_df_gemv8_gu_lds(
    const int8_t * __restrict__ aq,
    const float  * __restrict__ as,
    const int8_t * __restrict__ wv,
    const __half * __restrict__ ws,
    float * __restrict__ gate_out,
    float * __restrict__ up_out
) {
    constexpr int K  = DF_D;
    constexpr int KS = K / 32;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;

    const int r0 = blockIdx.x * 8 + wave * 2;
    const int r1 = r0 + 1;
    const int64_t rb0 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int64_t rb1 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r1)));
    const int k32 = lane >> 1;

    const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb0 * K), (short) 0, unsigned(K), 0x00027000);
    const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb0 * KS),               (short) 0, unsigned(KS * 2), 0x00027000);
    const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb1 * K), (short) 0, unsigned(K), 0x00027000);
    const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb1 * KS),               (short) 0, unsigned(KS * 2), 0x00027000);

    float acc0[DF_T] = {};
    float acc1[DF_T] = {};

    #pragma unroll 1
    for (int c = 0; c < 3; ++c) {
        const int boff = c * 1024 + lane * 16;
        if (boff < K) {
            const int soff = c * 32 + k32;
            const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, unsigned(boff), 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, unsigned(soff * 2), 0, 3);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, unsigned(boff), 0, 3));
            const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, unsigned(soff * 2), 0, 3);
            const float sw0 = __half2float(__ushort_as_half(sh0));
            const float sw1 = __half2float(__ushort_as_half(sh1));
            #pragma unroll
            for (int t = 0; t < DF_T; ++t) {
                const uint4 a = *reinterpret_cast<const uint4 *>(aq + t * K + boff);
                const float sa = as[t * KS + soff];
                int d0 = 0, d1 = 0;
                DOT4(d0, w0.x, a.x); DOT4(d0, w0.y, a.y); DOT4(d0, w0.z, a.z); DOT4(d0, w0.w, a.w);
                DOT4(d1, w1.x, a.x); DOT4(d1, w1.y, a.y); DOT4(d1, w1.z, a.z); DOT4(d1, w1.w, a.w);
                d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
                d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                acc0[t] = __builtin_fmaf(float(d0), sw0 * sa, acc0[t]);
                acc1[t] = __builtin_fmaf(float(d1), sw1 * sa, acc1[t]);
            }
        }
    }

    float * dst = (r0 < DF_FF_L) ? (gate_out + r0) : (up_out + (r0 - DF_FF_L));
    #pragma unroll
    for (int t = 0; t < DF_T; ++t) {
        const float v0 = qz_wsum_even32_exact(acc0[t]);
        const float v1 = qz_wsum_even32_exact(acc1[t]);
        if (lane == 0) {
            dst[size_t(t) * DF_FF_L]     = v0;
            dst[size_t(t) * DF_FF_L + 1] = v1;
        }
    }
}


// ---------------------------------------------------------------------------
// 2c. Row-Major Q4_0 Draft-Only Shadows (100% lossless! Target verifies Q8_0/MXFP4!)
//     1 lane = 1 complete 32-element Q4_0 block (16 B nibbles + 2 B FP16 scale)
//     -> 47% less HBM2 traffic, ZERO half-block DPP add, ~30-45% fewer VGPRs!
// ---------------------------------------------------------------------------
struct ag_df_q4 {
    uint8_t * v = nullptr; // [N, K/32, 16]
    __half  * s = nullptr; // [N, K/32]
};

__device__ __forceinline__ unsigned int ag_df_q4_lo(unsigned int w) {
    return ((w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}
__device__ __forceinline__ unsigned int ag_df_q4_hi(unsigned int w) {
    return (((w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

__global__ void k_ag_df_repack_q8_to_q4(
    const int8_t * __restrict__ src_v, const __half * __restrict__ src_s,
    uint8_t * __restrict__ dst_v, __half * __restrict__ dst_s, int N, int KB
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * KB) return;
    const int8_t * w = src_v + size_t(idx) * 32;
    const float sc = __half2float(src_s[idx]);
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(float(w[i]) * sc));
    const float qd = (am > 0.0f) ? (am / 7.0f) : 0.0f;
    const float inv = (qd > 0.0f) ? (1.0f / qd) : 0.0f;
    uint8_t * out = dst_v + size_t(idx) * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int lo = max(0, min(15, __float2int_rn(float(w[i]) * sc * inv) + 8));
        const int hi = max(0, min(15, __float2int_rn(float(w[i + 16]) * sc * inv) + 8));
        out[i] = uint8_t(lo | (hi << 4));
    }
    dst_s[idx] = __float2half(qd);
}

// 2 rows/wave (8 rows/CTA), K/32 <= 80 blocks -> 1..2 loads/lane! 0 B LDS!
template <int K, int MIN_BLKS>
__global__ void __launch_bounds__(256, MIN_BLKS) k_ag_df_gemv8_q4(
    const int8_t * __restrict__ aq, const float * __restrict__ as,
    const uint8_t * __restrict__ wv, const __half * __restrict__ ws,
    int N, float * __restrict__ out
) {
    constexpr int KS = K / 32;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int r0 = blockIdx.x * 8 + wave * 2;
    if (r0 >= N) return;
    const int r1 = min(r0 + 1, N - 1);
    const int64_t rb0 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int64_t rb1 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r1)));
    const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb0 * (KS * 16)), (short) 0, unsigned(KS * 16), 0x00027000);
    const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb0 * KS),                       (short) 0, unsigned(KS * 2),  0x00027000);
    const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb1 * (KS * 16)), (short) 0, unsigned(KS * 16), 0x00027000);
    const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb1 * KS),                       (short) 0, unsigned(KS * 2),  0x00027000);

    float acc0[DF_T] = {};
    float acc1[DF_T] = {};
    #pragma unroll 1
    for (int kb0 = 0; kb0 < KS; kb0 += 64) {
        const int kb = kb0 + lane;
        if (kb < KS) {
            const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, unsigned(kb * 16), 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, unsigned(kb * 2), 0, 3);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, unsigned(kb * 16), 0, 3));
            const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, unsigned(kb * 2), 0, 3);
            const float sw0 = __half2float(__ushort_as_half(sh0));
            const float sw1 = __half2float(__ushort_as_half(sh1));
            const uint4 l0 = make_uint4(ag_df_q4_lo(w0.x), ag_df_q4_lo(w0.y), ag_df_q4_lo(w0.z), ag_df_q4_lo(w0.w));
            const uint4 h0 = make_uint4(ag_df_q4_hi(w0.x), ag_df_q4_hi(w0.y), ag_df_q4_hi(w0.z), ag_df_q4_hi(w0.w));
            const uint4 l1 = make_uint4(ag_df_q4_lo(w1.x), ag_df_q4_lo(w1.y), ag_df_q4_lo(w1.z), ag_df_q4_lo(w1.w));
            const uint4 h1 = make_uint4(ag_df_q4_hi(w1.x), ag_df_q4_hi(w1.y), ag_df_q4_hi(w1.z), ag_df_q4_hi(w1.w));
            #pragma unroll
            for (int t = 0; t < DF_T; ++t) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(aq + t * K + kb * 32);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(aq + t * K + kb * 32 + 16);
                const float sa = as[t * KS + kb];
                int d0 = 0, d1 = 0;
                DOT4(d0, l0.x, a0.x); DOT4(d0, l0.y, a0.y); DOT4(d0, l0.z, a0.z); DOT4(d0, l0.w, a0.w);
                DOT4(d0, h0.x, a1.x); DOT4(d0, h0.y, a1.y); DOT4(d0, h0.z, a1.z); DOT4(d0, h0.w, a1.w);
                DOT4(d1, l1.x, a0.x); DOT4(d1, l1.y, a0.y); DOT4(d1, l1.z, a0.z); DOT4(d1, l1.w, a0.w);
                DOT4(d1, h1.x, a1.x); DOT4(d1, h1.y, a1.y); DOT4(d1, h1.z, a1.z); DOT4(d1, h1.w, a1.w);
                acc0[t] = __builtin_fmaf(float(d0), sw0 * sa, acc0[t]);
                acc1[t] = __builtin_fmaf(float(d1), sw1 * sa, acc1[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < DF_T; ++t) {
        const float v0 = qz_wsum_dpp(acc0[t]);
        const float v1 = qz_wsum_dpp(acc1[t]);
        if (lane == 0) {
            out[size_t(t) * N + r0] = v0;
            if (r0 + 1 < N) out[size_t(t) * N + r0 + 1] = v1;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_ag_df_gemv8_qkv_q4(
    const int8_t * __restrict__ aq, const float * __restrict__ as,
    const uint8_t * __restrict__ wv, const __half * __restrict__ ws,
    float * __restrict__ q_out, float * __restrict__ k_out, float * __restrict__ v_out
) {
    constexpr int K = DF_D, KS = K / 32, NQ = DF_HQ_L * DF_HD, NK = DF_HKV_L * DF_HD;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int r0 = blockIdx.x * 8 + wave * 2;
    const int r1 = r0 + 1;
    const int64_t rb0 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int64_t rb1 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r1)));
    const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb0 * (KS * 16)), (short) 0, unsigned(KS * 16), 0x00027000);
    const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb0 * KS),                       (short) 0, unsigned(KS * 2),  0x00027000);
    const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb1 * (KS * 16)), (short) 0, unsigned(KS * 16), 0x00027000);
    const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb1 * KS),                       (short) 0, unsigned(KS * 2),  0x00027000);

    float acc0[DF_T] = {};
    float acc1[DF_T] = {};
    #pragma unroll 1
    for (int kb0 = 0; kb0 < KS; kb0 += 64) {
        const int kb = kb0 + lane;
        if (kb < KS) {
            const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, unsigned(kb * 16), 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, unsigned(kb * 2), 0, 3);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, unsigned(kb * 16), 0, 3));
            const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, unsigned(kb * 2), 0, 3);
            const float sw0 = __half2float(__ushort_as_half(sh0));
            const float sw1 = __half2float(__ushort_as_half(sh1));
            const uint4 l0 = make_uint4(ag_df_q4_lo(w0.x), ag_df_q4_lo(w0.y), ag_df_q4_lo(w0.z), ag_df_q4_lo(w0.w));
            const uint4 h0 = make_uint4(ag_df_q4_hi(w0.x), ag_df_q4_hi(w0.y), ag_df_q4_hi(w0.z), ag_df_q4_hi(w0.w));
            const uint4 l1 = make_uint4(ag_df_q4_lo(w1.x), ag_df_q4_lo(w1.y), ag_df_q4_lo(w1.z), ag_df_q4_lo(w1.w));
            const uint4 h1 = make_uint4(ag_df_q4_hi(w1.x), ag_df_q4_hi(w1.y), ag_df_q4_hi(w1.z), ag_df_q4_hi(w1.w));
            #pragma unroll
            for (int t = 0; t < DF_T; ++t) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(aq + t * K + kb * 32);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(aq + t * K + kb * 32 + 16);
                const float sa = as[t * KS + kb];
                int d0 = 0, d1 = 0;
                DOT4(d0, l0.x, a0.x); DOT4(d0, l0.y, a0.y); DOT4(d0, l0.z, a0.z); DOT4(d0, l0.w, a0.w);
                DOT4(d0, h0.x, a1.x); DOT4(d0, h0.y, a1.y); DOT4(d0, h0.z, a1.z); DOT4(d0, h0.w, a1.w);
                DOT4(d1, l1.x, a0.x); DOT4(d1, l1.y, a0.y); DOT4(d1, l1.z, a0.z); DOT4(d1, l1.w, a0.w);
                DOT4(d1, h1.x, a1.x); DOT4(d1, h1.y, a1.y); DOT4(d1, h1.z, a1.z); DOT4(d1, h1.w, a1.w);
                acc0[t] = __builtin_fmaf(float(d0), sw0 * sa, acc0[t]);
                acc1[t] = __builtin_fmaf(float(d1), sw1 * sa, acc1[t]);
            }
        }
    }
    float * dst = (r0 < NQ) ? (q_out + r0) : ((r0 < NQ + NK) ? (k_out + (r0 - NQ)) : (v_out + (r0 - NQ - NK)));
    const int stride = (r0 < NQ) ? NQ : NK;
    #pragma unroll
    for (int t = 0; t < DF_T; ++t) {
        const float v0 = qz_wsum_dpp(acc0[t]);
        const float v1 = qz_wsum_dpp(acc1[t]);
        if (lane == 0) {
            dst[size_t(t) * stride]     = v0;
            dst[size_t(t) * stride + 1] = v1;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_ag_df_gemv8_gu_q4(
    const int8_t * __restrict__ aq, const float * __restrict__ as,
    const uint8_t * __restrict__ wv, const __half * __restrict__ ws,
    float * __restrict__ gate_out, float * __restrict__ up_out
) {
    constexpr int K = DF_D, KS = K / 32;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int r0 = blockIdx.x * 8 + wave * 2;
    const int r1 = r0 + 1;
    const int64_t rb0 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int64_t rb1 = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r1)));
    const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb0 * (KS * 16)), (short) 0, unsigned(KS * 16), 0x00027000);
    const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb0 * KS),                       (short) 0, unsigned(KS * 2),  0x00027000);
    const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb1 * (KS * 16)), (short) 0, unsigned(KS * 16), 0x00027000);
    const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb1 * KS),                       (short) 0, unsigned(KS * 2),  0x00027000);

    float acc0[DF_T] = {};
    float acc1[DF_T] = {};
    #pragma unroll 1
    for (int kb0 = 0; kb0 < KS; kb0 += 64) {
        const int kb = kb0 + lane;
        if (kb < KS) {
            const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, unsigned(kb * 16), 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, unsigned(kb * 2), 0, 3);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, unsigned(kb * 16), 0, 3));
            const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, unsigned(kb * 2), 0, 3);
            const float sw0 = __half2float(__ushort_as_half(sh0));
            const float sw1 = __half2float(__ushort_as_half(sh1));
            const uint4 l0 = make_uint4(ag_df_q4_lo(w0.x), ag_df_q4_lo(w0.y), ag_df_q4_lo(w0.z), ag_df_q4_lo(w0.w));
            const uint4 h0 = make_uint4(ag_df_q4_hi(w0.x), ag_df_q4_hi(w0.y), ag_df_q4_hi(w0.z), ag_df_q4_hi(w0.w));
            const uint4 l1 = make_uint4(ag_df_q4_lo(w1.x), ag_df_q4_lo(w1.y), ag_df_q4_lo(w1.z), ag_df_q4_lo(w1.w));
            const uint4 h1 = make_uint4(ag_df_q4_hi(w1.x), ag_df_q4_hi(w1.y), ag_df_q4_hi(w1.z), ag_df_q4_hi(w1.w));
            #pragma unroll
            for (int t = 0; t < DF_T; ++t) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(aq + t * K + kb * 32);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(aq + t * K + kb * 32 + 16);
                const float sa = as[t * KS + kb];
                int d0 = 0, d1 = 0;
                DOT4(d0, l0.x, a0.x); DOT4(d0, l0.y, a0.y); DOT4(d0, l0.z, a0.z); DOT4(d0, l0.w, a0.w);
                DOT4(d0, h0.x, a1.x); DOT4(d0, h0.y, a1.y); DOT4(d0, h0.z, a1.z); DOT4(d0, h0.w, a1.w);
                DOT4(d1, l1.x, a0.x); DOT4(d1, l1.y, a0.y); DOT4(d1, l1.z, a0.z); DOT4(d1, l1.w, a0.w);
                DOT4(d1, h1.x, a1.x); DOT4(d1, h1.y, a1.y); DOT4(d1, h1.z, a1.z); DOT4(d1, h1.w, a1.w);
                acc0[t] = __builtin_fmaf(float(d0), sw0 * sa, acc0[t]);
                acc1[t] = __builtin_fmaf(float(d1), sw1 * sa, acc1[t]);
            }
        }
    }
    float * dst = (r0 < DF_FF_L) ? (gate_out + r0) : (up_out + (r0 - DF_FF_L));
    #pragma unroll
    for (int t = 0; t < DF_T; ++t) {
        const float v0 = qz_wsum_dpp(acc0[t]);
        const float v1 = qz_wsum_dpp(acc1[t]);
        if (lane == 0) {
            dst[size_t(t) * DF_FF_L]     = v0;
            dst[size_t(t) * DF_FF_L + 1] = v1;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Context Injection Kernels (TP4-sharded fc all-gather + enc_norm + Q8, fused all-5-layer KV ring store)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) k_ag_df_fc_p2p_norm_q8(
    const float * __restrict__ fc_part,     // [n_rows, DF_D/TP = 640] local output from fc_loc
    float * __restrict__ fc_peer_buf,       // [TP][DF_T][DF_D/TP] on THIS card (written by peers via P2P)
    float * __restrict__ fc_c0,             // peer 0 fc_peer_buf
    float * __restrict__ fc_c1,             // peer 1 fc_peer_buf
    float * __restrict__ fc_c2,             // peer 2 fc_peer_buf
    float * __restrict__ fc_c3,             // peer 3 fc_peer_buf
    unsigned int * __restrict__ fc_flag,    // [TP] on THIS card
    unsigned int * __restrict__ fc_flag0,
    unsigned int * __restrict__ fc_flag1,
    unsigned int * __restrict__ fc_flag2,
    unsigned int * __restrict__ fc_flag3,
    const float * __restrict__ enc_norm,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs,
    int card, int n_rows, unsigned int seq
) {
    constexpr int D_LOC = DF_D / TP; // 640
    __shared__ float s_w[4];
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    // Broadcast this card's 640 floats (2.5 KB/row) directly into all 4 cards' mailbox slice [card][row]!
    const float4 * src4 = reinterpret_cast<const float4 *>(fc_part + size_t(row) * D_LOC);
    const size_t dst_off4 = (size_t(card) * DF_T + row) * (D_LOC / 4);
    float4 * dsts[TP] = {
        reinterpret_cast<float4 *>(fc_c0) + dst_off4,
        reinterpret_cast<float4 *>(fc_c1) + dst_off4,
        reinterpret_cast<float4 *>(fc_c2) + dst_off4,
        reinterpret_cast<float4 *>(fc_c3) + dst_off4,
    };
    if (tid < D_LOC / 4) {
        const qz_v4u v = __builtin_bit_cast(qz_v4u, src4[tid]);
        #pragma unroll
        for (int c = 0; c < TP; ++c) {
            if (c == card) dsts[c][tid] = __builtin_bit_cast(float4, v);
            else __builtin_nontemporal_store(v, reinterpret_cast<qz_v4u *>(dsts[c] + tid));
        }
    }
    __threadfence_system();
    __syncthreads();
    if (row == 0 && tid == 0) {
        // Wait for all rows? Simpler: per-row flags -> no cross-block barrier needed!
    }
    // Use per-row flag slice: fc_flag[row * TP + card]!
    if (tid == 0) {
        const int fi = row * TP + card;
        __hip_atomic_store(fc_flag0 + fi, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(fc_flag1 + fi, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(fc_flag2 + fi, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(fc_flag3 + fi, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        for (int c = 0; c < TP; ++c) {
            while ((int)(__hip_atomic_load(fc_flag + row * TP + c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    (void) n_rows;

    // Load full 2560-dim vector, RMSNorm with enc_norm, and Q8_0 quantize in one pass!
    const float4 * nw4 = reinterpret_cast<const float4 *>(enc_norm);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qv + size_t(row) * DF_D);
    float * qsr = qs + size_t(row) * (DF_D / 32);

    float ss = 0.0f;
    for (int i = tid; i < DF_D / 4; i += 256) {
        const int c = i / (D_LOC / 4);
        const int j = i - c * (D_LOC / 4);
        const float4 v = reinterpret_cast<const float4 *>(fc_peer_buf)[(size_t(c) * DF_T + row) * (D_LOC / 4) + j];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float ws = qz_wsum_dpp(ss);
    if (lane == 0) s_w[wave] = ws;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / float(DF_D) + DF_EPS);

    for (int i = tid; i < DF_D / 4; i += 256) {
        const int c = i / (D_LOC / 4);
        const int j = i - c * (D_LOC / 4);
        const float4 v = reinterpret_cast<const float4 *>(fc_peer_buf)[(size_t(c) * DF_T + row) * (D_LOC / 4) + j];
        const float4 w = nw4[i];
        ag_df_quant32_f4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w, qv4, qsr, size_t(i));
    }
}

__global__ void __launch_bounds__(256, 4) k_ag_df_ctx_norm_quant(
    float * __restrict__ x,
    const float * __restrict__ nw,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs
) {
    __shared__ float s_w[4];
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    float * xr = x + size_t(row) * DF_D;
    const float4 * xr4 = reinterpret_cast<const float4 *>(xr);
    const float4 * nw4 = reinterpret_cast<const float4 *>(nw);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qv + size_t(row) * DF_D);
    float * qsr = qs + size_t(row) * (DF_D / 32);

    float ss = 0.0f;
    for (int i = tid; i < DF_D / 4; i += 256) {
        const float4 v = xr4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float ws = qz_wsum_dpp(ss);
    if (lane == 0) s_w[wave] = ws;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / float(DF_D) + DF_EPS);

    for (int i = tid; i < DF_D / 4; i += 256) {
        const float4 v = xr4[i], w = nw4[i];
        ag_df_quant32_f4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w, qv4, qsr, size_t(i));
    }
}

// __launch_bounds__(64, 4) eliminates 8 B / 1 VGPR spill from double sincos!
__global__ void __launch_bounds__(64, 4) k_ag_df_ctx_kv_store(
    const float * __restrict__ k_in,
    const float * __restrict__ v_in,
    const float * __restrict__ knw,
    const double * __restrict__ inv_freq,
    __half * __restrict__ ring_k,
    __half * __restrict__ ring_v,
    int first_pos
) {
    const int h = blockIdx.x;   // 0..DF_HKV_L-1
    const int row = blockIdx.y; // 0..n-1
    const int r = threadIdx.x;  // 0..63
    const int pos = first_pos + row;
    const size_t src = (size_t(row) * DF_HKV_L + h) * DF_HD;
    const float a = k_in[src + r], b = k_in[src + r + 64];
    const float sum = qz_wsum_dpp(a * a + b * b);
    const float inv = rsqrtf(sum / float(DF_HD) + DF_EPS);
    const float an = a * inv * knw[r];
    const float bn = b * inv * knw[r + 64];
    const double theta = double(pos) * inv_freq[r];
    double sn, cs;
    sincos(theta, &sn, &cs);
    const float cf = float(cs), sf = float(sn);
    const size_t slot = size_t(pos & (DF_WIN - 1));
    const size_t dst = (size_t(h) * DF_WIN + slot) * DF_HD;
    ring_k[dst + r]      = __float2half_rn(an * cf - bn * sf);
    ring_k[dst + r + 64] = __float2half_rn(an * sf + bn * cf);
    ring_v[dst + r]      = __float2half_rn(v_in[src + r]);
    ring_v[dst + r + 64] = __float2half_rn(v_in[src + r + 64]);
}

// Fused all-5-layer KV ring store reading packed ctx_kv [n_rows, DF_L * 2 * DF_HKV_L * DF_HD]!
// Grid: dim3(DF_HKV_L, n_rows, DF_L), Block: (64) -> 1 launch instead of 5!
__global__ void __launch_bounds__(64, 4) k_ag_df_ctx_kv_store_all5(
    const float * __restrict__ kv_all5,
    const float * __restrict__ knw0, const float * __restrict__ knw1,
    const float * __restrict__ knw2, const float * __restrict__ knw3, const float * __restrict__ knw4,
    const double * __restrict__ inv_freq,
    __half * __restrict__ rk0, __half * __restrict__ rv0,
    __half * __restrict__ rk1, __half * __restrict__ rv1,
    __half * __restrict__ rk2, __half * __restrict__ rv2,
    __half * __restrict__ rk3, __half * __restrict__ rv3,
    __half * __restrict__ rk4, __half * __restrict__ rv4,
    int first_pos
) {
    constexpr int NKV = DF_HKV_L * DF_HD;        // 256
    constexpr int STRIDE = DF_L * 2 * NKV;       // 2560
    const int h   = blockIdx.x;                  // 0..DF_HKV_L-1
    const int row = blockIdx.y;                  // 0..n-1
    const int il  = blockIdx.z;                  // 0..DF_L-1
    const int r   = threadIdx.x;                 // 0..63
    const int pos = first_pos + row;

    const float * knw = (il == 0) ? knw0 : ((il == 1) ? knw1 : ((il == 2) ? knw2 : ((il == 3) ? knw3 : knw4)));
    __half * ring_k   = (il == 0) ? rk0  : ((il == 1) ? rk1  : ((il == 2) ? rk2  : ((il == 3) ? rk3  : rk4)));
    __half * ring_v   = (il == 0) ? rv0  : ((il == 1) ? rv1  : ((il == 2) ? rv2  : ((il == 3) ? rv3  : rv4)));

    const size_t k_off = size_t(row) * STRIDE + size_t(il) * (2 * NKV) + size_t(h) * DF_HD;
    const size_t v_off = k_off + NKV;
    const float a = kv_all5[k_off + r], b = kv_all5[k_off + r + 64];
    const double ss = qz_wsum_dpp(double(a) * double(a) + double(b) * double(b));
    const float inv = float(1.0 / sqrt(ss / double(DF_HD) + double(DF_EPS)));
    const float an = a * inv * knw[r];
    const float bn = b * inv * knw[r + 64];
    const double theta = double(pos) * inv_freq[r];
    double sn, cs;
    sincos(theta, &sn, &cs);
    const float cf = float(cs), sf = float(sn);
    const size_t slot = size_t(pos & (DF_WIN - 1));
    const size_t dst = (size_t(h) * DF_WIN + slot) * DF_HD;
    ring_k[dst + r]      = __float2half_rn(an * cf - bn * sf);
    ring_k[dst + r + 64] = __float2half_rn(an * sf + bn * cf);
    ring_v[dst + r]      = __float2half_rn(kv_all5[v_off + r]);
    ring_v[dst + r + 64] = __float2half_rn(kv_all5[v_off + r + 64]);
}

// ---------------------------------------------------------------------------
// 4. TP4 Draft Block Forward Kernels (8 rows = anchor + 7 masks)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 1) k_ag_df_rope_precomp(
    const double * __restrict__ inv_freq,
    const ag_df_meta * __restrict__ M,
    float2 * __restrict__ rope_cs
) {
    const int r = threadIdx.x;
    const int abs_pos = M->abs_pos;
    const double f = inv_freq[r];
    #pragma unroll
    for (int row = 0; row < DF_T; ++row) {
        double sn, cs;
        sincos(double(abs_pos + row) * f, &sn, &cs);
        rope_cs[row * 64 + r] = make_float2(float(cs), float(sn));
    }
}

__global__ void __launch_bounds__(256, 4) k_ag_df_embed_norm_quant(
    const int8_t * __restrict__ emb_v,
    const __half * __restrict__ emb_s,
    const ag_df_meta * __restrict__ M,
    const float * __restrict__ nw,
    float  * __restrict__ x_out,
    float  * __restrict__ norm_out,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs
) {
    __shared__ float s_w[4];
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int tok = (row == 0) ? M->anchor_tok : DF_MASK;
    const int8_t * ev = emb_v + size_t(tok) * DF_D;
    const __half * es = emb_s + size_t(tok) * (DF_D / 32);
    float4 * xr4 = reinterpret_cast<float4 *>(x_out + size_t(row) * DF_D);
    float4 * nr4 = reinterpret_cast<float4 *>(norm_out + size_t(row) * DF_D);
    const float4 * nw4 = reinterpret_cast<const float4 *>(nw);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qv + size_t(row) * DF_D);
    float * qsr = qs + size_t(row) * (DF_D / 32);

    float ss = 0.0f;
    for (int i = tid; i < DF_D / 4; i += 256) {
        const float sc = __half2float(es[i >> 3]);
        const int d = i * 4;
        const float4 v = make_float4(float(ev[d]) * sc, float(ev[d + 1]) * sc, float(ev[d + 2]) * sc, float(ev[d + 3]) * sc);
        xr4[i] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float ws = qz_wsum_dpp(ss);
    if (lane == 0) s_w[wave] = ws;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / float(DF_D) + DF_EPS);

    for (int i = tid; i < DF_D / 4; i += 256) {
        const float4 v = xr4[i], w = nw4[i];
        const float y0 = v.x * inv * w.x, y1 = v.y * inv * w.y;
        const float y2 = v.z * inv * w.z, y3 = v.w * inv * w.w;
        nr4[i] = make_float4(y0, y1, y2, y3);
        ag_df_quant32_f4(y0, y1, y2, y3, qv4, qsr, size_t(i));
    }
}

__global__ void __launch_bounds__(256, 4) k_ag_df_conv_in_quant(
    const float * __restrict__ norm,
    const float * __restrict__ dyn,
    const float * __restrict__ base,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs
) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float * drow = dyn + size_t(row) * DF_DYN;
    const float4 * cur4  = reinterpret_cast<const float4 *>(norm + size_t(row) * DF_D);
    const float4 * prev4 = (row > 0) ? reinterpret_cast<const float4 *>(norm + size_t(row - 1) * DF_D) : nullptr;
    const float4 * b0_4  = reinterpret_cast<const float4 *>(base);
    const float4 * b1_4  = reinterpret_cast<const float4 *>(base + DF_D);
    unsigned int * qv4   = reinterpret_cast<unsigned int *>(qv + size_t(row) * DF_D);
    float * qsr          = qs + size_t(row) * (DF_D / 32);

    for (int i = tid; i < DF_D / 4; i += 256) {
        const int g = i >> 2;
        const float d0 = drow[g];
        const float4 b0 = b0_4[i], c0 = cur4[i];
        float a0 = (b0.x + d0) * c0.x, a1 = (b0.y + d0) * c0.y;
        float a2 = (b0.z + d0) * c0.z, a3 = (b0.w + d0) * c0.w;
        if (row > 0) {
            const float d1 = drow[DF_NG + g];
            const float4 b1 = b1_4[i], p0 = prev4[i];
            a0 += (b1.x + d1) * p0.x; a1 += (b1.y + d1) * p0.y;
            a2 += (b1.z + d1) * p0.z; a3 += (b1.w + d1) * p0.w;
        }
        ag_df_quant32_f4(a0, a1, a2, a3, qv4, qsr, size_t(i));
    }
}

// Grid: dim3(DF_HQ_L + DF_HKV_L = 10, DF_T = 8), Block: (64)
__global__ void __launch_bounds__(64, 8) k_ag_df_qk_norm_rope(
    float * __restrict__ q, const float * __restrict__ qw,
    float * __restrict__ k, const float * __restrict__ kw,
    const float2 * __restrict__ rope_cs
) {
    const int h = blockIdx.x, row = blockIdx.y, r = threadIdx.x;
    const bool is_k = (h >= DF_HQ_L);
    float * kh = is_k ? (k + (size_t(row) * DF_HKV_L + (h - DF_HQ_L)) * DF_HD)
                      : (q + (size_t(row) * DF_HQ_L + h) * DF_HD);
    const float * w = is_k ? kw : qw;
    const float a = kh[r], b = kh[r + 64];
    const double ss = qz_wsum_dpp(double(a) * double(a) + double(b) * double(b));
    const float inv = float(1.0 / sqrt(ss / double(DF_HD) + double(DF_EPS)));
    const float an = a * inv * w[r], bn = b * inv * w[r + 64];
    const float2 cs = rope_cs[row * 64 + r];
    kh[r]      = __builtin_fmaf(an, cs.x, -(bn * cs.y));
    kh[r + 64] = __builtin_fmaf(bn, cs.x,   an * cs.y);
}

// Sharded Split-K GQA 4:1 Sliding-Window FlashAttention (2 local KV heads x 4 Q heads = 8 Q heads/card!)
// Grid: dim3(nspl, DF_HKV_L = 2), Block: (256)
__global__ void __launch_bounds__(256, 3) k_ag_df_attn_split(
    const float * __restrict__ q,
    const float * __restrict__ kb,
    const float * __restrict__ vb,
    const __half * __restrict__ ring_k,
    const __half * __restrict__ ring_v,
    const ag_df_meta * __restrict__ M,
    int non_causal,
    float * __restrict__ part
) {
    __shared__ float4 ks[DF_ATILE][DF_HD / 4];
    __shared__ float4 vs[DF_ATILE][DF_HD / 4];

    const int sp = blockIdx.x;
    const int hk = blockIdx.y; // 0..DF_HKV_L-1
    const int lo = M->lo, n_scan = M->n_scan, nspl = M->nspl, cks = M->cks;
    if (sp >= nspl) return;
    const int total = n_scan + DF_T;
    const int th = threadIdx.x;
    const int qi = th >> 3;
    const int g  = th & 7;
    const int r  = qi & 7;
    const int h  = (hk << 2) + (qi >> 3); // local Q head 0..DF_HQ_L-1
    const int grp = (h << 3) | r;

    constexpr float LOG2E_INV_SQRTD = 1.4426950408889634f / 11.313708498984761f;
    const float4 * qrow = reinterpret_cast<const float4 *>(q + (size_t(r) * DF_HQ_L + h) * DF_HD);
    float4 qr[4], acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 qv = qrow[8 * j + g];
        qr[j] = make_float4(qv.x * LOG2E_INV_SQRTD, qv.y * LOG2E_INV_SQRTD,
                            qv.z * LOG2E_INV_SQRTD, qv.w * LOG2E_INV_SQRTD);
        acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float m = -3e30f, l = 0.f;

    const __half * rk_h = ring_k + size_t(hk) * DF_WIN * DF_HD;
    const __half * rv_h = ring_v + size_t(hk) * DF_WIN * DF_HD;
    const int p_lo = sp * cks;
    const int p_hi = min(total, p_lo + cks);
    const int lt = th >> 4, lc = th & 15, e4 = lc * 2;

    auto unpack_h8 = [](uint4 h8, float4 & f0, float4 & f1) {
        const __half2 * p = reinterpret_cast<const __half2 *>(&h8);
        const float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
        const float2 c = __half22float2(p[2]), d = __half22float2(p[3]);
        f0 = make_float4(a.x, a.y, b.x, b.y);
        f1 = make_float4(c.x, c.y, d.x, d.y);
    };

    for (int p0 = p_lo; p0 < p_hi; p0 += DF_ATILE) {
        const int p = p0 + lt;
        float4 k0 = make_float4(0.f, 0.f, 0.f, 0.f), k1 = k0, v0 = k0, v1 = k0;
        if (p < p_hi) {
            const int nb = p - n_scan;
            if (nb >= 0) {
                const float4 * kb4 = reinterpret_cast<const float4 *>(kb + (size_t(nb) * DF_HKV_L + hk) * DF_HD);
                const float4 * vb4 = reinterpret_cast<const float4 *>(vb + (size_t(nb) * DF_HKV_L + hk) * DF_HD);
                auto f16r = [](float4 x) -> float4 {
                    return make_float4(__half2float(__float2half_rn(x.x)),
                                       __half2float(__float2half_rn(x.y)),
                                       __half2float(__float2half_rn(x.z)),
                                       __half2float(__float2half_rn(x.w)));
                };
                k0 = f16r(kb4[e4]); k1 = f16r(kb4[e4 + 1]);
                v0 = f16r(vb4[e4]); v1 = f16r(vb4[e4 + 1]);
            } else {
                const size_t sl = size_t((lo + p) & (DF_WIN - 1)) * DF_HD + lc * 8;
                unpack_h8(*reinterpret_cast<const uint4 *>(rk_h + sl), k0, k1);
                unpack_h8(*reinterpret_cast<const uint4 *>(rv_h + sl), v0, v1);
            }
        }
        __syncthreads();
        ks[lt][e4] = k0; ks[lt][e4 + 1] = k1;
        vs[lt][e4] = v0; vs[lt][e4 + 1] = v1;
        __syncthreads();

        float v8[8], v4[4], v2[2];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dl = 0.f, dh = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 kl = ks[k][8 * j + g], kh = ks[8 + k][8 * j + g];
                dl = __builtin_fmaf(qr[j].x, kl.x, dl); dl = __builtin_fmaf(qr[j].y, kl.y, dl);
                dl = __builtin_fmaf(qr[j].z, kl.z, dl); dl = __builtin_fmaf(qr[j].w, kl.w, dl);
                dh = __builtin_fmaf(qr[j].x, kh.x, dh); dh = __builtin_fmaf(qr[j].y, kh.y, dh);
                dh = __builtin_fmaf(qr[j].z, kh.z, dh); dh = __builtin_fmaf(qr[j].w, kh.w, dh);
            }
            const bool hi = (g & 4) != 0;
            v8[k] = (hi ? dh : dl) + __shfl_xor(hi ? dl : dh, 4, 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const bool hi = (g & 2) != 0;
            v4[k] = (hi ? v8[4 + k] : v8[k]) + __shfl_xor(hi ? v8[k] : v8[4 + k], 2, 8);
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const bool hi = (g & 1) != 0;
            v2[k] = (hi ? v4[2 + k] : v4[k]) + __shfl_xor(hi ? v4[k] : v4[2 + k], 1, 8);
        }

        float s[2], tmax = -3e30f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int p = p0 + 2 * g + k;
            bool ok = (p < p_hi);
            if (ok) {
                const int nb = p - n_scan;
                if (nb >= 0) ok = non_causal ? true : (nb <= r);
                else ok = ((M->abs_pos + r) - (lo + p) < DF_WIN);
            }
            s[k] = ok ? v2[k] : -3e30f;
            tmax = fmaxf(tmax, s[k]);
        }
        tmax = fmaxf(tmax, qz_dpp<0xB1>(tmax));
        tmax = fmaxf(tmax, qz_dpp<0x4E>(tmax));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 8));

        const float mn = fmaxf(m, tmax);
        const float corr = __builtin_amdgcn_exp2f(m - mn);
        float pw[2], ls = 0.f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            pw[k] = (s[k] > -1e30f) ? __builtin_amdgcn_exp2f(s[k] - mn) : 0.f;
            ls += pw[k];
        }
        ls += qz_dpp<0xB1>(ls);
        ls += qz_dpp<0x4E>(ls);
        ls += __shfl_xor(ls, 4, 8);
        l = l * corr + ls;
        m = mn;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j].x *= corr; acc[j].y *= corr; acc[j].z *= corr; acc[j].w *= corr;
        }
        #pragma unroll 2
        for (int a = 0; a < DF_ATILE; ++a) {
            const float w = __shfl((a & 1) ? pw[1] : pw[0], a >> 1, 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 vv = vs[a][8 * j + g];
                acc[j].x = __builtin_fmaf(w, vv.x, acc[j].x);
                acc[j].y = __builtin_fmaf(w, vv.y, acc[j].y);
                acc[j].z = __builtin_fmaf(w, vv.z, acc[j].z);
                acc[j].w = __builtin_fmaf(w, vv.w, acc[j].w);
            }
        }
    }

    float * P = part + (size_t(sp) * (DF_HQ_L * DF_T) + grp) * DF_PW;
    if (g == 0) { P[0] = m; P[1] = l; }
    float4 * po = reinterpret_cast<float4 *>(P + 2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[8 * j + g] = acc[j];
}

// Grid: dim3(DF_HQ_L = 8, DF_T = 8), Block: (128) -> writes Q8 [8, 1024]
__global__ void __launch_bounds__(128, 4) k_ag_df_attn_merge_quant(
    const float * __restrict__ part,
    const ag_df_meta * __restrict__ M,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs
) {
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const int nspl = M->nspl;
    const int grp = (h << 3) | r;
    float m = -3e30f;
    for (int sp = 0; sp < nspl; ++sp) {
        m = fmaxf(m, part[(size_t(sp) * (DF_HQ_L * DF_T) + grp) * DF_PW]);
    }
    float l = 0.f, o = 0.f;
    for (int sp = 0; sp < nspl; ++sp) {
        const float * P = part + (size_t(sp) * (DF_HQ_L * DF_T) + grp) * DF_PW;
        const float w = (P[1] > 0.f) ? __builtin_amdgcn_exp2f(P[0] - m) : 0.f;
        l += w * P[1];
        o = __builtin_fmaf(w, P[2 + d], o);
    }
    const float v = (l > 0.f) ? (o / l) : 0.f;
    const size_t idx = (size_t(r) * DF_HQ_L + h) * DF_HD + d;
    const float am = qz_amax32(fabsf(v));
    const float sc = am / 127.0f;
    const float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    qv[idx] = int8_t(qz_q8_code(v, id));
    if ((d & 31) == 0) qs[idx >> 5] = qz_q8_scale(sc);
}

// Fast 2-Hop P2P AllReduce for DF_T=8 rows x DF_D=2560 floats (80 KB total, 1 block per row!)
__global__ void __launch_bounds__(512, 1) k_ag_df_p2p_ar(
    float * __restrict__ part_d,
    float * __restrict__ xin_m1, float * __restrict__ xin_p1,
    float * __restrict__ xin_m2, float * __restrict__ xin_p2,
    unsigned int * __restrict__ xf_m1, unsigned int * __restrict__ xf_p1,
    unsigned int * __restrict__ xf_m2, unsigned int * __restrict__ xf_p2,
    const ag_df_meta * __restrict__ M,
    int card, int xs_off
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned int xs = M->ar_seq + unsigned(xs_off);
    const size_t soff = size_t(xs & 1u) * size_t(DF_T) * DF_D + size_t(m) * DF_D;

    float4 * dst1 = reinterpret_cast<float4 *>(xin_p1 + soff);
    const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(xin_m1 + soff);
    float4 * dst2 = reinterpret_cast<float4 *>(xin_p2 + soff);
    const qz_v4u * src2 = reinterpret_cast<const qz_v4u *>(xin_m2 + soff);
    float4 * y4 = reinterpret_cast<float4 *>(part_d + size_t(m) * DF_D);

    const bool has_hi = (tid + 512 < DF_D / 4);
    float4 own0 = y4[tid], own1 = {};
    __builtin_nontemporal_store(__builtin_bit_cast(qz_v4u, own0), reinterpret_cast<qz_v4u *>(dst1 + tid));
    if (has_hi) {
        own1 = y4[tid + 512];
        __builtin_nontemporal_store(__builtin_bit_cast(qz_v4u, own1), reinterpret_cast<qz_v4u *>(dst1 + tid + 512));
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(xf_p1 + m, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_m1 + m, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    const bool odd = (card & 1) != 0, hi = (card >= 2);
    float4 pair0 = {}, pair1 = {};
    {
        const float4 p1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + tid));
        pair0 = odd
            ? make_float4(__fadd_rn(p1.x, own0.x), __fadd_rn(p1.y, own0.y), __fadd_rn(p1.z, own0.z), __fadd_rn(p1.w, own0.w))
            : make_float4(__fadd_rn(own0.x, p1.x), __fadd_rn(own0.y, p1.y), __fadd_rn(own0.z, p1.z), __fadd_rn(own0.w, p1.w));
        __builtin_nontemporal_store(__builtin_bit_cast(qz_v4u, pair0), reinterpret_cast<qz_v4u *>(dst2 + tid));
    }
    if (has_hi) {
        const float4 p1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + tid + 512));
        pair1 = odd
            ? make_float4(__fadd_rn(p1.x, own1.x), __fadd_rn(p1.y, own1.y), __fadd_rn(p1.z, own1.z), __fadd_rn(p1.w, own1.w))
            : make_float4(__fadd_rn(own1.x, p1.x), __fadd_rn(own1.y, p1.y), __fadd_rn(own1.z, p1.z), __fadd_rn(own1.w, p1.w));
        __builtin_nontemporal_store(__builtin_bit_cast(qz_v4u, pair1), reinterpret_cast<qz_v4u *>(dst2 + tid + 512));
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(xf_p2 + m, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_m2 + m, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    {
        const float4 p2 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src2 + tid));
        y4[tid] = hi
            ? make_float4(__fadd_rn(p2.x, pair0.x), __fadd_rn(p2.y, pair0.y), __fadd_rn(p2.z, pair0.z), __fadd_rn(p2.w, pair0.w))
            : make_float4(__fadd_rn(pair0.x, p2.x), __fadd_rn(pair0.y, p2.y), __fadd_rn(pair0.z, p2.z), __fadd_rn(pair0.w, p2.w));
    }
    if (has_hi) {
        const float4 p2 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src2 + tid + 512));
        y4[tid + 512] = hi
            ? make_float4(__fadd_rn(p2.x, pair1.x), __fadd_rn(p2.y, pair1.y), __fadd_rn(p2.z, pair1.z), __fadd_rn(p2.w, pair1.w))
            : make_float4(__fadd_rn(pair1.x, p2.x), __fadd_rn(pair1.y, p2.y), __fadd_rn(pair1.z, p2.z), __fadd_rn(pair1.w, p2.w));
    }
}

// Fused 2-Hop P2P AllReduce + X-Add + Dynamic Conv-Out + RMSNorm + Q8_0 Quant (DF_T=8 rows!)
// Eliminates 10 kernel launches + 10 global-memory round-trips per draft round!
// Grid: (DF_T = 8), Block: (512) -> 8 blocks simultaneously resident on 60 CUs (deadlock-free!).
__global__ void __launch_bounds__(512, 1) k_ag_df_p2p_xadd_conv_norm_q8(
    float * __restrict__ part_d,
    float * __restrict__ xin1_m, float * __restrict__ xin1_p,
    float * __restrict__ xin2_m, float * __restrict__ xin2_p,
    unsigned int * __restrict__ xf_m1, unsigned int * __restrict__ xf_p1,
    unsigned int * __restrict__ xf_m2, unsigned int * __restrict__ xf_p2,
    unsigned int * __restrict__ local_done,
    const float * __restrict__ dyn,
    const float * __restrict__ base,
    float * __restrict__ x,
    const float * __restrict__ nw,
    float * __restrict__ norm_out,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs,
    const ag_df_meta * __restrict__ M,
    int card, int xs_off, int is_final
) {
    __shared__ float s_w[8];
    const int m = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const unsigned int xs = M->ar_seq + unsigned(xs_off);
    const size_t soff = size_t(xs & 1u) * (DF_T * DF_D);
    const size_t roff = size_t(m) * (DF_D / 4);
    const bool has_hi = (tid + 512 < DF_D / 4);

    float4 * y4 = reinterpret_cast<float4 *>(part_d) + roff;
    float4 * dst1 = reinterpret_cast<float4 *>(xin1_p + soff) + roff;
    const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(xin1_m + soff) + roff;
    float4 * dst2 = reinterpret_cast<float4 *>(xin2_p + soff) + roff;
    const qz_v4u * src2 = reinterpret_cast<const qz_v4u *>(xin2_m + soff) + roff;

    float4 own0 = y4[tid], own1 = {};
    __builtin_nontemporal_store(__builtin_bit_cast(qz_v4u, own0), reinterpret_cast<qz_v4u *>(dst1 + tid));
    if (has_hi) {
        own1 = y4[tid + 512];
        __builtin_nontemporal_store(__builtin_bit_cast(qz_v4u, own1), reinterpret_cast<qz_v4u *>(dst1 + tid + 512));
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(xf_p1 + m, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_m1 + m, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    const bool odd = (card & 1) != 0, hi = (card >= 2);
    {
        const float4 p1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + tid));
        own0 = odd
            ? make_float4(__fadd_rn(p1.x, own0.x), __fadd_rn(p1.y, own0.y), __fadd_rn(p1.z, own0.z), __fadd_rn(p1.w, own0.w))
            : make_float4(__fadd_rn(own0.x, p1.x), __fadd_rn(own0.y, p1.y), __fadd_rn(own0.z, p1.z), __fadd_rn(own0.w, p1.w));
        __builtin_nontemporal_store(__builtin_bit_cast(qz_v4u, own0), reinterpret_cast<qz_v4u *>(dst2 + tid));
    }
    if (has_hi) {
        const float4 p1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + tid + 512));
        own1 = odd
            ? make_float4(__fadd_rn(p1.x, own1.x), __fadd_rn(p1.y, own1.y), __fadd_rn(p1.z, own1.z), __fadd_rn(p1.w, own1.w))
            : make_float4(__fadd_rn(own1.x, p1.x), __fadd_rn(own1.y, p1.y), __fadd_rn(own1.z, p1.z), __fadd_rn(own1.w, p1.w));
        __builtin_nontemporal_store(__builtin_bit_cast(qz_v4u, own1), reinterpret_cast<qz_v4u *>(dst2 + tid + 512));
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(xf_p2 + m, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_m2 + m, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    {
        const float4 p2 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src2 + tid));
        own0 = hi
            ? make_float4(__fadd_rn(p2.x, own0.x), __fadd_rn(p2.y, own0.y), __fadd_rn(p2.z, own0.z), __fadd_rn(p2.w, own0.w))
            : make_float4(__fadd_rn(own0.x, p2.x), __fadd_rn(own0.y, p2.y), __fadd_rn(own0.z, p2.z), __fadd_rn(own0.w, p2.w));
        y4[tid] = own0;
    }
    if (has_hi) {
        const float4 p2 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src2 + tid + 512));
        own1 = hi
            ? make_float4(__fadd_rn(p2.x, own1.x), __fadd_rn(p2.y, own1.y), __fadd_rn(p2.z, own1.z), __fadd_rn(p2.w, own1.w))
            : make_float4(__fadd_rn(own1.x, p2.x), __fadd_rn(own1.y, p2.y), __fadd_rn(own1.z, p2.z), __fadd_rn(own1.w, p2.w));
        y4[tid + 512] = own1;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(local_done + m, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (m > 0) {
            while ((int)(__hip_atomic_load(local_done + m - 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - xs) < 0)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    const float4 * p_prev = (m > 0) ? (reinterpret_cast<const float4 *>(part_d) + size_t(m - 1) * (DF_D / 4)) : nullptr;
    const float  * drow   = dyn + size_t(m) * DF_DYN + 2 * DF_NG;
    const float4 * b0_4   = reinterpret_cast<const float4 *>(base + 2 * DF_D);
    const float4 * b1_4   = reinterpret_cast<const float4 *>(base + 3 * DF_D);
    float4 * xr4          = reinterpret_cast<float4 *>(x + size_t(m) * DF_D);

    float ss = 0.0f;
    {
        const int g = tid >> 2;
        const float d0 = drow[g];
        const float4 b0 = b0_4[tid];
        float a0 = (b0.x + d0) * own0.x, a1 = (b0.y + d0) * own0.y;
        float a2 = (b0.z + d0) * own0.z, a3 = (b0.w + d0) * own0.w;
        if (m > 0) {
            const float d1 = drow[DF_NG + g];
            const float4 pp = p_prev[tid], b1 = b1_4[tid];
            a0 += (b1.x + d1) * pp.x; a1 += (b1.y + d1) * pp.y;
            a2 += (b1.z + d1) * pp.z; a3 += (b1.w + d1) * pp.w;
        }
        const float4 xo = xr4[tid];
        own0 = make_float4(xo.x + a0, xo.y + a1, xo.z + a2, xo.w + a3);
        xr4[tid] = own0;
        ss += own0.x * own0.x + own0.y * own0.y + own0.z * own0.z + own0.w * own0.w;
    }
    if (has_hi) {
        const int i = tid + 512;
        const int g = i >> 2;
        const float d0 = drow[g];
        const float4 b0 = b0_4[i];
        float a0 = (b0.x + d0) * own1.x, a1 = (b0.y + d0) * own1.y;
        float a2 = (b0.z + d0) * own1.z, a3 = (b0.w + d0) * own1.w;
        if (m > 0) {
            const float d1 = drow[DF_NG + g];
            const float4 pp = p_prev[i], b1 = b1_4[i];
            a0 += (b1.x + d1) * pp.x; a1 += (b1.y + d1) * pp.y;
            a2 += (b1.z + d1) * pp.z; a3 += (b1.w + d1) * pp.w;
        }
        const float4 xo = xr4[i];
        own1 = make_float4(xo.x + a0, xo.y + a1, xo.z + a2, xo.w + a3);
        xr4[i] = own1;
        ss += own1.x * own1.x + own1.y * own1.y + own1.z * own1.z + own1.w * own1.w;
    }
    if (is_final && m == 0) return;

    const float ws = qz_wsum_dpp(ss);
    if (lane == 0) s_w[wave] = ws;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    const float inv = rsqrtf(tot / float(DF_D) + DF_EPS);

    const int qrow = is_final ? (m - 1) : m;
    float4 * nr4 = norm_out ? reinterpret_cast<float4 *>(norm_out + size_t(m) * DF_D) : nullptr;
    const float4 * nw4 = reinterpret_cast<const float4 *>(nw);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qv + size_t(qrow) * DF_D);
    float * qsr = qs + size_t(qrow) * (DF_D / 32);

    {
        const float4 w = nw4[tid];
        const float y0 = own0.x * inv * w.x, y1 = own0.y * inv * w.y;
        const float y2 = own0.z * inv * w.z, y3 = own0.w * inv * w.w;
        if (nr4) nr4[tid] = make_float4(y0, y1, y2, y3);
        ag_df_quant32_f4(y0, y1, y2, y3, qv4, qsr, size_t(tid));
    }
    if (has_hi) {
        const int i = tid + 512;
        const float4 w = nw4[i];
        const float y0 = own1.x * inv * w.x, y1 = own1.y * inv * w.y;
        const float y2 = own1.z * inv * w.z, y3 = own1.w * inv * w.w;
        if (nr4) nr4[i] = make_float4(y0, y1, y2, y3);
        ag_df_quant32_f4(y0, y1, y2, y3, qv4, qsr, size_t(i));
    }
}

__global__ void __launch_bounds__(256, 4) k_ag_df_xadd_conv_out_norm_quant(
    const float * __restrict__ part,
    const float * __restrict__ dyn,
    const float * __restrict__ base,
    float * __restrict__ x,
    const float * __restrict__ nw,
    float * __restrict__ norm_out,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs,
    int is_final
) {
    __shared__ float s_w[4];
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float4 * p_cur  = reinterpret_cast<const float4 *>(part + size_t(row) * DF_D);
    const float4 * p_prev = (row > 0) ? reinterpret_cast<const float4 *>(part + size_t(row - 1) * DF_D) : nullptr;
    const float  * drow   = dyn + size_t(row) * DF_DYN + 2 * DF_NG;
    const float4 * b0_4   = reinterpret_cast<const float4 *>(base + 2 * DF_D);
    const float4 * b1_4   = reinterpret_cast<const float4 *>(base + 3 * DF_D);
    float4 * xr4          = reinterpret_cast<float4 *>(x + size_t(row) * DF_D);

    float ss = 0.0f;
    for (int i = tid; i < DF_D / 4; i += 256) {
        const int g = i >> 2;
        const float d0 = drow[g];
        const float4 pc = p_cur[i], b0 = b0_4[i];
        float a0 = (b0.x + d0) * pc.x, a1 = (b0.y + d0) * pc.y;
        float a2 = (b0.z + d0) * pc.z, a3 = (b0.w + d0) * pc.w;
        if (row > 0) {
            const float d1 = drow[DF_NG + g];
            const float4 pp = p_prev[i], b1 = b1_4[i];
            a0 += (b1.x + d1) * pp.x; a1 += (b1.y + d1) * pp.y;
            a2 += (b1.z + d1) * pp.z; a3 += (b1.w + d1) * pp.w;
        }
        const float4 xo = xr4[i];
        const float4 xv = make_float4(xo.x + a0, xo.y + a1, xo.z + a2, xo.w + a3);
        xr4[i] = xv;
        ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    if (is_final && row == 0) return;

    const float ws = qz_wsum_dpp(ss);
    if (lane == 0) s_w[wave] = ws;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / float(DF_D) + DF_EPS);

    const int qrow = is_final ? (row - 1) : row;
    float4 * nr4 = norm_out ? reinterpret_cast<float4 *>(norm_out + size_t(row) * DF_D) : nullptr;
    const float4 * nw4 = reinterpret_cast<const float4 *>(nw);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qv + size_t(qrow) * DF_D);
    float * qsr = qs + size_t(qrow) * (DF_D / 32);

    for (int i = tid; i < DF_D / 4; i += 256) {
        const float4 v = xr4[i], w = nw4[i];
        const float y0 = v.x * inv * w.x, y1 = v.y * inv * w.y;
        const float y2 = v.z * inv * w.z, y3 = v.w * inv * w.w;
        if (nr4) nr4[i] = make_float4(y0, y1, y2, y3);
        ag_df_quant32_f4(y0, y1, y2, y3, qv4, qsr, size_t(i));
    }
}

// Grid: (DF_T * DF_FF_L / 256 = 60), Block: (256)
__global__ void __launch_bounds__(256, 8) k_ag_df_swiglu_quant(
    const float * __restrict__ gate,
    const float * __restrict__ up,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs
) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    const float g = gate[i];
    const float v = up[i] * (g / (1.0f + __builtin_amdgcn_exp2f(-g * 1.4426950408889634f)));
    const float am = qz_amax32(fabsf(v));
    const float sc = am / 127.0f;
    const float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    qv[i] = int8_t(qz_q8_code(v, id));
    if ((threadIdx.x & 31) == 0) qs[i >> 5] = qz_q8_scale(sc);
}

// ---------------------------------------------------------------------------
// 5. Fused TP4 LM-Head GEMV (DF_P=7 rows!) + Per-Block Bitonic Top-16 (L1/L2-cached a_qv!)
//    Grid: (DF_LM_BLKS = 180), Block: (256), 3 blocks/CU (no 20KB s_aq LDS bottleneck!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 3) k_ag_df_lm_gemv_top32(
    const int8_t * __restrict__ a_qv,
    const float  * __restrict__ a_qs,
    const int8_t * __restrict__ w_v,
    const __half * __restrict__ w_s,
    float   * __restrict__ pv,   // [DF_P][DF_SAMP_K][DF_LM_BLKS]
    int32_t * __restrict__ pi,   // [DF_P][DF_SAMP_K][DF_LM_BLKS]
    int id0
) {
    constexpr int CAND_CAP = 48; // up to 48 candidates before bitonic merge (rarely fills!)
    __shared__ float s_top_v[DF_P][DF_SAMP_K];
    __shared__ int   s_top_i[DF_P][DF_SAMP_K];
    __shared__ float s_thresh_v[DF_P];
    __shared__ int   s_thresh_i[DF_P];
    __shared__ float s_cand_v[DF_P][CAND_CAP];
    __shared__ int   s_cand_i[DF_P][CAND_CAP];
    __shared__ int   s_cnt[DF_P];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < DF_P * DF_SAMP_K) {
        const int r = tid >> 4, k = tid & 15;
        s_top_v[r][k] = -1e30f;
        s_top_i[r][k] = 0x7fffffff;
    }
    if (tid < DF_P) {
        s_thresh_v[tid] = -1e30f;
        s_thresh_i[tid] = 0x7fffffff;
        s_cnt[tid] = 0;
    }
    __syncthreads();

    constexpr int ROWS_PER_BLK = ((LOCAL_VOCAB + DF_LM_BLKS - 1) / DF_LM_BLKS + 3) & ~3; // 348
    constexpr int N_ITERS = ROWS_PER_BLK / 4; // 87
    const int bx = blockIdx.x;
    const int blk_r0 = bx * ROWS_PER_BLK;
    const int blk_r1 = min(blk_r0 + ROWS_PER_BLK, LOCAL_VOCAB);
    const int k32 = lane >> 1;

    auto compact_row = [&](int vt) {
        const int c = s_cnt[vt];
        if (c <= 0) return;
        float v; int id;
        if (lane < DF_SAMP_K) {
            v = s_top_v[vt][lane]; id = s_top_i[vt][lane];
        } else {
            const int ci = lane - DF_SAMP_K;
            if (ci < c) { v = s_cand_v[vt][ci]; id = s_cand_i[vt][ci]; }
            else        { v = -1e30f;           id = 0x7fffffff; }
        }
        ag_df_bitonic64_desc(v, id, lane);
        if (lane < DF_SAMP_K) { s_top_v[vt][lane] = v; s_top_i[vt][lane] = id; }
        if (lane == DF_SAMP_K - 1) { s_thresh_v[vt] = v; s_thresh_i[vt] = id; }
        if (lane == 0) s_cnt[vt] = 0;
    };

    #pragma unroll 1
    for (int it = 0; it < N_ITERS; ++it) {
        const int r = blk_r0 + it * 4 + wave;
        if (r < blk_r1) {
            const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r)));
            const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) w_v) + rb * DF_D), (short) 0, DF_D, 0x00027000);
            const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w_s) + rb * (DF_D / 32)), (short) 0, DF_D / 16, 0x00027000);

            float acc[DF_P] = {};
            qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(lane * 16), 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned(k32 * 2), 0, 3);
            const qz_v4u w2 = (lane < 32) ? __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(2048 + lane * 16), 0, 3)) : qz_v4u{0,0,0,0};
            const unsigned short sh2 = (lane < 32) ? __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((64 + k32) * 2), 0, 3) : 0;
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(1024 + lane * 16), 0, 3));
            const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((32 + k32) * 2), 0, 3);
            asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
            const float sw0 = __half2float(__ushort_as_half(sh0));
            const float sw2 = __half2float(__ushort_as_half(sh2));
            const float sw1 = __half2float(__ushort_as_half(sh1));
            #pragma unroll
            for (int t = 0; t < DF_P; ++t) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(a_qv + t * DF_D + lane * 16);
                int d0 = 0;
                DOT4(d0, w0.x, a0.x); DOT4(d0, w0.y, a0.y); DOT4(d0, w0.z, a0.z); DOT4(d0, w0.w, a0.w);
                d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
                acc[t] += float(d0) * sw0 * a_qs[t * (DF_D / 32) + k32];
                if (lane < 32) {
                    const uint4 a2 = *reinterpret_cast<const uint4 *>(a_qv + t * DF_D + 2048 + lane * 16);
                    int d2 = 0;
                    DOT4(d2, w2.x, a2.x); DOT4(d2, w2.y, a2.y); DOT4(d2, w2.z, a2.z); DOT4(d2, w2.w, a2.w);
                    d2 += __builtin_amdgcn_update_dpp(0, d2, 0xB1, 0xF, 0xF, true);
                    acc[t] += float(d2) * sw2 * a_qs[t * (DF_D / 32) + 64 + k32];
                }
                const uint4 a1 = *reinterpret_cast<const uint4 *>(a_qv + t * DF_D + 1024 + lane * 16);
                int d1 = 0;
                DOT4(d1, w1.x, a1.x); DOT4(d1, w1.y, a1.y); DOT4(d1, w1.z, a1.z); DOT4(d1, w1.w, a1.w);
                d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                acc[t] += float(d1) * sw1 * a_qs[t * (DF_D / 32) + 32 + k32];
            }
            const int rid = id0 + r;
            #pragma unroll
            for (int t = 0; t < DF_P; ++t) {
                const float val = qz_wsum_even32_exact(acc[t]);
                if (lane == 0 && ag_df_tk_better(val, rid, s_thresh_v[t], s_thresh_i[t])) {
                    const int pos = atomicAdd(&s_cnt[t], 1);
                    if (pos < CAND_CAP) {
                        s_cand_v[t][pos] = val;
                        s_cand_i[t][pos] = rid;
                    }
                }
            }
        }
        // Only compact every 12 iterations (4 * 12 = 48 <= CAND_CAP -> cuts barriers from 64 down to 14!)
        if ((it % 12) == 11) {
            __syncthreads();
            for (int vt = wave; vt < DF_P; vt += 4)
                if (s_cnt[vt] > 0) compact_row(vt);
            __syncthreads();
        }
    }

    __syncthreads();
    for (int vt = wave; vt < DF_P; vt += 4) {
        compact_row(vt);
        if (lane < DF_SAMP_K) {
            const size_t o = (size_t(vt) * DF_SAMP_K + lane) * DF_LM_BLKS + bx;
            pv[o] = s_top_v[vt][lane];
            pi[o] = s_top_i[vt][lane];
        }
    }
}


// Fused TP4 Q4_0 Draft LM-Head (DF_P=7 rows, 89 MB/card vs 169 MB Q8_0!) + Per-Block Bitonic Top-16
__global__ void __launch_bounds__(256, 4) k_ag_df_lm_gemv_q4_top32(
    const int8_t * __restrict__ a_qv, const float * __restrict__ a_qs,
    const uint8_t * __restrict__ w_v, const __half * __restrict__ w_s,
    float * __restrict__ pv, int32_t * __restrict__ pi, int id0
) {
    constexpr int CAND_CAP = 48;
    constexpr int KS = DF_D / 32; // 80
    __shared__ float s_top_v[DF_P][DF_SAMP_K];
    __shared__ int   s_top_i[DF_P][DF_SAMP_K];
    __shared__ float s_thresh_v[DF_P];
    __shared__ int   s_thresh_i[DF_P];
    __shared__ float s_cand_v[DF_P][CAND_CAP];
    __shared__ int   s_cand_i[DF_P][CAND_CAP];
    __shared__ int   s_cnt[DF_P];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < DF_P * DF_SAMP_K) {
        const int r = tid >> 4, k = tid & 15;
        s_top_v[r][k] = -1e30f;
        s_top_i[r][k] = 0x7fffffff;
    }
    if (tid < DF_P) {
        s_thresh_v[tid] = -1e30f;
        s_thresh_i[tid] = 0x7fffffff;
        s_cnt[tid] = 0;
    }
    __syncthreads();

    constexpr int ROWS_PER_BLK = ((LOCAL_VOCAB + DF_LM_BLKS - 1) / DF_LM_BLKS + 3) & ~3;
    constexpr int N_ITERS = ROWS_PER_BLK / 4;
    const int bx = blockIdx.x;
    const int blk_r0 = bx * ROWS_PER_BLK;
    const int blk_r1 = min(blk_r0 + ROWS_PER_BLK, LOCAL_VOCAB);

    auto compact_row = [&](int vt) {
        const int c = s_cnt[vt];
        if (c <= 0) return;
        float v; int id;
        if (lane < DF_SAMP_K) { v = s_top_v[vt][lane]; id = s_top_i[vt][lane]; }
        else {
            const int ci = lane - DF_SAMP_K;
            if (ci < c) { v = s_cand_v[vt][ci]; id = s_cand_i[vt][ci]; }
            else        { v = -1e30f;           id = 0x7fffffff; }
        }
        ag_df_bitonic64_desc(v, id, lane);
        if (lane < DF_SAMP_K) { s_top_v[vt][lane] = v; s_top_i[vt][lane] = id; }
        if (lane == DF_SAMP_K - 1) { s_thresh_v[vt] = v; s_thresh_i[vt] = id; }
        if (lane == 0) s_cnt[vt] = 0;
    };

    #pragma unroll 1
    for (int it = 0; it < N_ITERS; ++it) {
        const int r = blk_r0 + it * 4 + wave;
        if (r < blk_r1) {
            const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r)));
            const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) w_v) + rb * (KS * 16)), (short) 0, unsigned(KS * 16), 0x00027000);
            const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w_s) + rb * KS),                       (short) 0, unsigned(KS * 2),  0x00027000);

            qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(lane * 16), 0, 3));
            const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned(lane * 2), 0, 3);
            const bool has1 = (lane < 16);
            const qz_v4u w1 = has1 ? __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned((64 + lane) * 16), 0, 3)) : qz_v4u{0,0,0,0};
            const unsigned short sh1 = has1 ? __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((64 + lane) * 2), 0, 3) : 0;
            asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
            const float sw0 = __half2float(__ushort_as_half(sh0));
            const float sw1 = __half2float(__ushort_as_half(sh1));

            const uint4 l0 = make_uint4(ag_df_q4_lo(w0.x), ag_df_q4_lo(w0.y), ag_df_q4_lo(w0.z), ag_df_q4_lo(w0.w));
            const uint4 h0 = make_uint4(ag_df_q4_hi(w0.x), ag_df_q4_hi(w0.y), ag_df_q4_hi(w0.z), ag_df_q4_hi(w0.w));
            float acc[DF_P] = {};
            #pragma unroll
            for (int t = 0; t < DF_P; ++t) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(a_qv + t * DF_D + lane * 32);
                const uint4 a1 = *reinterpret_cast<const uint4 *>(a_qv + t * DF_D + lane * 32 + 16);
                int d0 = 0;
                DOT4(d0, l0.x, a0.x); DOT4(d0, l0.y, a0.y); DOT4(d0, l0.z, a0.z); DOT4(d0, l0.w, a0.w);
                DOT4(d0, h0.x, a1.x); DOT4(d0, h0.y, a1.y); DOT4(d0, h0.z, a1.z); DOT4(d0, h0.w, a1.w);
                acc[t] += float(d0) * sw0 * a_qs[t * KS + lane];
                if (has1) {
                    const uint4 b0 = *reinterpret_cast<const uint4 *>(a_qv + t * DF_D + (64 + lane) * 32);
                    const uint4 b1 = *reinterpret_cast<const uint4 *>(a_qv + t * DF_D + (64 + lane) * 32 + 16);
                    int d1 = 0;
                    DOT4(d1, ag_df_q4_lo(w1.x), b0.x); DOT4(d1, ag_df_q4_lo(w1.y), b0.y);
                    DOT4(d1, ag_df_q4_lo(w1.z), b0.z); DOT4(d1, ag_df_q4_lo(w1.w), b0.w);
                    DOT4(d1, ag_df_q4_hi(w1.x), b1.x); DOT4(d1, ag_df_q4_hi(w1.y), b1.y);
                    DOT4(d1, ag_df_q4_hi(w1.z), b1.z); DOT4(d1, ag_df_q4_hi(w1.w), b1.w);
                    acc[t] += float(d1) * sw1 * a_qs[t * KS + 64 + lane];
                }
            }
            const int rid = id0 + r;
            #pragma unroll
            for (int t = 0; t < DF_P; ++t) {
                const float val = qz_wsum_dpp(acc[t]);
                if (lane == 0 && ag_df_tk_better(val, rid, s_thresh_v[t], s_thresh_i[t])) {
                    const int pos = atomicAdd(&s_cnt[t], 1);
                    if (pos < CAND_CAP) {
                        s_cand_v[t][pos] = val;
                        s_cand_i[t][pos] = rid;
                    }
                }
            }
        }
        if ((it % 12) == 11) {
            __syncthreads();
            for (int vt = wave; vt < DF_P; vt += 4)
                if (s_cnt[vt] > 0) compact_row(vt);
            __syncthreads();
        }
    }
    __syncthreads();
    for (int vt = wave; vt < DF_P; vt += 4) {
        compact_row(vt);
        if (lane < DF_SAMP_K) {
            const size_t o = (size_t(vt) * DF_SAMP_K + lane) * DF_LM_BLKS + bx;
            pv[o] = s_top_v[vt][lane];
            pi[o] = s_top_i[vt][lane];
        }
    }
}

// Per-card Top-32 reduction across DF_LM_BLKS (120) -> P2P write directly into Card 0!
// Grid: (DF_P = 7), Block: (256)
__global__ void __launch_bounds__(256, 2) k_ag_df_lm_reduce_p2p(
    const float   * __restrict__ pv,      // [DF_P][DF_SAMP_K][DF_LM_BLKS]
    const int32_t * __restrict__ pi,      // [DF_P][DF_SAMP_K][DF_LM_BLKS]
    float   * __restrict__ all_v_c0,      // [TP][DF_P][DF_SAMP_K] on Card 0
    int32_t * __restrict__ all_i_c0,      // [TP][DF_P][DF_SAMP_K] on Card 0
    unsigned int * __restrict__ done_cnt, // local counter [1] to signal Card 0 once all 7 rows written
    unsigned int * __restrict__ lm_flag_c0,
    const ag_df_meta * __restrict__ M,
    int card
) {
    __shared__ float s_v[4][DF_SAMP_K];
    __shared__ int   s_i[4][DF_SAMP_K];
    const int vt = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    constexpr int N_TOT = DF_SAMP_K * DF_LM_BLKS; // 3840
    const float * pvr = pv + size_t(vt) * N_TOT;
    const int   * pir = pi + size_t(vt) * N_TOT;

    // 4 waves scan N_TOT=2880 candidates in parallel, each merging 48 new elements/iter into top-16!
    constexpr int NEW_K = 64 - DF_SAMP_K; // 48
    float tv = -1e30f; int ti = 0x7fffffff;
    if (lane < DF_SAMP_K) {
        const int idx = wave * DF_SAMP_K + lane;
        if (idx < N_TOT) { tv = pvr[idx]; ti = pir[idx]; }
    }
    ag_df_bitonic64_desc(tv, ti, lane);
    for (int base = 4 * DF_SAMP_K + wave * NEW_K; base < N_TOT; base += 4 * NEW_K) {
        if (lane >= DF_SAMP_K) {
            const int idx = base + (lane - DF_SAMP_K);
            if (idx < N_TOT) { tv = pvr[idx]; ti = pir[idx]; }
            else             { tv = -1e30f;   ti = 0x7fffffff; }
        }
        ag_df_bitonic64_desc(tv, ti, lane);
    }
    if (lane < DF_SAMP_K) {
        s_v[wave][lane] = tv;
        s_i[wave][lane] = ti;
    }
    __syncthreads();

    if (tid == 0) {
        float   * dst_v = all_v_c0 + (size_t(card) * DF_P + vt) * DF_SAMP_K;
        int32_t * dst_i = all_i_c0 + (size_t(card) * DF_P + vt) * DF_SAMP_K;
        int ptr[4] = { 0, 0, 0, 0 };
        for (int k = 0; k < DF_SAMP_K; ++k) {
            int bw = 0; float bv = -1e30f; int bi = 0x7fffffff;
            for (int w = 0; w < 4; ++w) {
                if (ptr[w] < DF_SAMP_K) {
                    const float cv = s_v[w][ptr[w]];
                    const int   ci = s_i[w][ptr[w]];
                    if (ag_df_tk_better(cv, ci, bv, bi)) { bv = cv; bi = ci; bw = w; }
                }
            }
            dst_v[k] = bv;
            dst_i[k] = bi;
            ++ptr[bw];
        }
        __threadfence_system();
        const unsigned int prev = atomicAdd(done_cnt, 1u);
        if (prev + 1u == unsigned(DF_P)) {
            atomicExch(done_cnt, 0u);
            __hip_atomic_store(lm_flag_c0 + card, M->lm_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

// Merge 4 cards' Top-32 -> Global Top-32 + Conditional Codebook Selector (greedy) or Top-32 Output (sampled=1)!
// Grid: (1), Block: (256)
__global__ void __launch_bounds__(256, 1) k_ag_df_merge_select(
    const float   * __restrict__ all_v,      // [TP][DF_P][DF_SAMP_K] on Card 0
    const int32_t * __restrict__ all_i,      // [TP][DF_P][DF_SAMP_K] on Card 0
    unsigned int  * __restrict__ lm_flag_c0, // [TP]
    const ag_df_meta * __restrict__ M,
    const float   * __restrict__ gate,       // [DF_P][DF_RANK]
    const int8_t  * __restrict__ pred_v, const __half * __restrict__ pred_s,
    const int8_t  * __restrict__ succ_v, const __half * __restrict__ succ_s,
    ag_df_out * __restrict__ out
) {
    __shared__ float   top_v[DF_P][DF_SAMP_K];
    __shared__ int32_t top_i[DF_P][DF_SAMP_K];
    __shared__ float   pg[DF_RANK];
    __shared__ float   cand_score[DF_TOP];
    __shared__ int32_t cur_prev;

    const int tid = threadIdx.x;
    __shared__ float   s_sc[DF_TOP];
    __shared__ int32_t s_cid[DF_TOP];
    __shared__ double  s_wd[DF_TOP];
    if (tid == 0) {
        const unsigned int seq = M->lm_seq;
        for (int c = 0; c < TP; ++c) {
            while ((int)(__hip_atomic_load(lm_flag_c0 + c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0)
                __builtin_amdgcn_s_sleep(1);
        }
        cur_prev = M->anchor_tok;
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Threads 0..DF_P-1 merge 4 sorted top-32 lists -> exact global top-16 per row!
    if (tid < DF_P) {
        const int row = tid;
        int ptr[TP] = { 0, 0, 0, 0 };
        for (int k = 0; k < DF_TOP; ++k) {
            int best_c = 0;
            float bv = -1e30f; int32_t bi = 0x7fffffff;
            for (int c = 0; c < TP; ++c) {
                if (ptr[c] < DF_SAMP_K) {
                    const size_t idx = (size_t(c) * DF_P + row) * DF_SAMP_K + ptr[c];
                    const float cv = all_v[idx];
                    const int32_t ci = all_i[idx];
                    if (ag_df_tk_better(cv, ci, bv, bi)) { bv = cv; bi = ci; best_c = c; }
                }
            }
            top_v[row][k] = bv;
            top_i[row][k] = bi;
            ++ptr[best_c];
        }
    }
    __syncthreads();

    // Exact DFlash2 conditional codebook selector over top-16 candidates (BOTH greedy AND sampled!)
    const int cand = tid >> 4;
    const int lane16 = tid & 15;
    for (int row = 0; row < DF_P; ++row) {
        const int prev = cur_prev;
        const float pc = float(pred_v[size_t(prev) * DF_RANK + tid]);
        const float ps = __half2float(pred_s[size_t(prev) * (DF_RANK / 32) + (tid >> 5)]);
        pg[tid] = pc * ps * gate[row * DF_RANK + tid];
        __syncthreads();

        const int t = top_i[row][cand];
        const uint4 sv4 = reinterpret_cast<const uint4 *>(succ_v + size_t(t) * DF_RANK)[lane16];
        const float ss_f = __half2float(succ_s[size_t(t) * (DF_RANK / 32) + (lane16 >> 1)]);
        const float4 * pg4 = reinterpret_cast<const float4 *>(pg + lane16 * 16);
        const int8_t * sb = reinterpret_cast<const int8_t *>(&sv4);
        float dot = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 p = pg4[q];
            dot += p.x * (float(sb[4 * q + 0]) * ss_f);
            dot += p.y * (float(sb[4 * q + 1]) * ss_f);
            dot += p.z * (float(sb[4 * q + 2]) * ss_f);
            dot += p.w * (float(sb[4 * q + 3]) * ss_f);
        }
        dot += qz_dpp<0xB1>(dot);
        dot += qz_dpp<0x4E>(dot);
        dot += qz_dpp<0x124>(dot);
        dot += qz_dpp<0x128>(dot);
        if (lane16 == 0) cand_score[cand] = top_v[row][cand] + dot;
        __syncthreads();

        if (tid == 0) {
            if (!M->sampled) {
                int best_k = 0;
                float best_s = cand_score[0];
                for (int k = 1; k < DF_TOP; ++k) {
                    if (cand_score[k] > best_s) { best_s = cand_score[k]; best_k = k; }
                }
                // Bug A1 fix: compute confidence from post-selector conditional cand_score!
                float sum_e = 0.0f;
                for (int k = 0; k < DF_TOP; ++k) sum_e += expf(cand_score[k] - best_s);
                const float pq = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                const int best_id = top_i[row][best_k];
                out->ids[row] = best_id;
                out->picked_q[row] = pq;
                cur_prev = best_id;
            } else {
                // Bug A2 fix: apply exact sampler chain (top_k, top_p, min_p, temp) + keyed Gumbel-max pick
                // on the selector-conditioned cand_score[0..DF_TOP-1]!
                for (int k = 0; k < DF_TOP; ++k) { s_sc[k] = cand_score[k]; s_cid[k] = top_i[row][k]; }
                for (int i = 1; i < DF_TOP; ++i) {
                    const float ks = s_sc[i];
                    const int ki = s_cid[i];
                    int j = i - 1;
                    while (j >= 0 && (ks > s_sc[j] || (ks == s_sc[j] && ki < s_cid[j]))) {
                        s_sc[j + 1] = s_sc[j]; s_cid[j + 1] = s_cid[j]; --j;
                    }
                    s_sc[j + 1] = ks; s_cid[j + 1] = ki;
                }
                int n = DF_TOP;
                const ag_df_samp_cfg & sp = M->smp;
                if (sp.temp <= 0.0f) {
                    n = 1;
                } else {
                    for (int oi = 0; oi < sp.n_order && n > 0; ++oi) {
                        switch (sp.order[oi]) {
                            case 2:
                                if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;
                                break;
                            case 3:
                                if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                                    const float max_l = s_sc[0];
                                    float sum = 0.0f;
                                    for (int i = 0; i < n; ++i) { s_wd[i] = double(expf(s_sc[i] - max_l)); sum += float(s_wd[i]); }
                                    float cum = 0.0f;
                                    int last = n;
                                    for (int i = 0; i < n; ++i) {
                                        cum += float(s_wd[i]) / sum;
                                        if (cum >= sp.top_p && i + 1 >= sp.min_keep) { last = i + 1; break; }
                                    }
                                    n = last;
                                }
                                break;
                            case 4:
                                if (sp.min_p > 0.0f) {
                                    const float min_logit = s_sc[0] + logf(sp.min_p);
                                    int i = 1;
                                    for (; i < n; ++i)
                                        if (s_sc[i] < min_logit && i >= sp.min_keep) break;
                                    n = i;
                                }
                                break;
                            case 7:
                                for (int i = 0; i < n; ++i) s_sc[i] /= sp.temp;
                                break;
                            default:
                                break;
                        }
                    }
                }
                if (n < 1) n = 1;
                int best_id = s_cid[0];
                float pq = 1.0f;
                if (n > 1) {
                    const float max_l = s_sc[0];
                    double sum = 0.0;
                    for (int i = 0; i < n; ++i) { s_wd[i] = double(expf(s_sc[i] - max_l)); sum += s_wd[i]; }
                    const int64_t gidx = int64_t(M->abs_pos + row);
                    int picked = 0;
                    double bv = -1e300;
                    for (int i = 0; i < n; ++i) {
                        if (!(s_wd[i] > 0.0)) continue;
                        const double v = log(s_wd[i]) + ag_df_keyed_gumbel(sp.seed, gidx, s_cid[i]);
                        if (v > bv) { bv = v; picked = i; }
                    }
                    best_id = s_cid[picked];
                    pq = (sum > 0.0) ? float(s_wd[picked] / sum) : 0.0f;
                }
                out->ids[row] = best_id;
                out->picked_q[row] = pq;
                cur_prev = best_id;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 6. Agnes TP4 DFlash2 Host Engine
// ---------------------------------------------------------------------------
struct ag_dflash2_layer {
    const float * attn_conv_base = nullptr;
    ag_cy_q8 attn_conv_proj{};
    const float * attn_norm = nullptr;
    const float * attn_q_norm = nullptr;
    const float * attn_k_norm = nullptr;
    ag_cy_q8 attn_q{}, attn_k{}, attn_v{}, attn_qkv{}, attn_o{};
    const float * ffn_conv_base = nullptr;
    ag_cy_q8 ffn_conv_proj{};
    const float * ffn_norm = nullptr;
    ag_cy_q8 ffn_gate{}, ffn_up{}, ffn_gu{}, ffn_down{};
    ag_df_q4 q4_attn_conv_proj{}, q4_attn_qkv{}, q4_attn_o{};
    ag_df_q4 q4_ffn_conv_proj{}, q4_ffn_gu{}, q4_ffn_down{};
};

struct ag_dflash2_card {
    int dev = 0;
    ag_dflash2_layer L[DF_L];
    const float * out_norm = nullptr;
    const float * enc_norm = nullptr;
    ag_cy_q8 fc_loc{};
    ag_cy_q8 ctx_kv_w{}; // Fused [DF_L * 2 * DF_HKV_L * DF_HD, DF_D] = [2560, 2560]!

    double * inv_freq_d = nullptr;
    __half * ring_k[DF_L] = {};
    __half * ring_v[DF_L] = {};

    // Per-card taps buffer (DF_T * DF_CTX_IN on Cards 1..3; tap_cap * DF_CTX_IN on Card 0)
    float  * local_taps_d = nullptr;

    // Context ingest scratch
    int8_t * ctx_qv = nullptr;
    float  * ctx_qs = nullptr;
    float  * ctx_fc_part = nullptr;
    float  * ctx_fc_peer = nullptr;
    unsigned int * ctx_fc_flag = nullptr;
    float  * ctx_kv_all5 = nullptr;

    // Draft forward scratch
    float2 * rope_cs_d = nullptr;
    float  * x_d = nullptr;
    float  * norm_d = nullptr;
    float  * dyn_d = nullptr;
    float  * q_d = nullptr;
    float  * k_d = nullptr;
    float  * v_d = nullptr;
    float  * attn_part_d = nullptr;
    float  * part_d = nullptr;
    float  * gate_d = nullptr;
    float  * up_d = nullptr;
    int8_t * aq_d = nullptr;
    float  * as_d = nullptr;

    ag_df_q4 lm_q4{};

    // Fused LM-Head scratch
    float   * lm_pv = nullptr;
    int32_t * lm_pi = nullptr;
    unsigned int * lm_done_cnt = nullptr;

    // Dedicated P2P mailboxes
    float        * xin1 = nullptr;
    float        * xin2 = nullptr;
    unsigned int * xflag1 = nullptr;
    unsigned int * xflag2 = nullptr;
    unsigned int * local_done = nullptr;

    ag_df_meta * meta_d = nullptr;
    hipEvent_t ev_ctx_copied = nullptr;
    hipGraphExec_t graph = nullptr;
};

struct ag_dflash2_engine {
    bool enabled = false;
    int dev0 = 0;
    int non_causal = 1;
    int tap_shift = 0;
    int df_valid_begin = 0;
    int df_valid_end = 0;
    uint32_t ar_seq = 1;
    uint32_t fc_seq = 1;
    uint32_t lm_seq = 1;
    qz_loader loader;

    // Card-0-only context encoder + selector weights
    ag_cy_q8 fc{};
    const float * enc_norm = nullptr;
    ag_cy_q8 sel_hid{}, sel_pred{}, sel_succ{};

    float  * ctx_taps_d = nullptr; // [MAX_CHUNK, 5*D] on Card 0
    float  * ctx_enc = nullptr;
    float  * sel_gate_d = nullptr;

    // Cross-card gather buffer & flags on Card 0
    float        * all_top_v_c0 = nullptr; // [TP][DF_P][DF_SAMP_K]
    int32_t      * all_top_i_c0 = nullptr;
    unsigned int * lm_flag_c0 = nullptr;   // [TP]
    ag_df_out    * out_d = nullptr;
    ag_df_out    * out_h = nullptr;
    ag_df_meta   * meta_h = nullptr;
    hipEvent_t     ev_ctx_q8 = nullptr;
    bool           ctx_copy_inflight = false;
    hipEvent_t     ev_prof[5] = {}; // [0]=ing0, [1]=ing1, [2]=bb0, [3]=lm0, [4]=end
    bool           df_prof = false;
    bool           df_q4_lm = false;
    bool           df_q4_bb = false;
    bool           df_p2p_c3 = false;

    ag_dflash2_card C[TP];
    bool graphs_ready = false;

    static ag_cy_q8 get_q8(const qz_loader & L, const char * name) {
        const auto * t = L.get(name);
        if (!t) { fprintf(stderr, "agnes_df2: missing %s\n", name); exit(1); }
        return { static_cast<const int8_t *>(t->vals), static_cast<const __half *>(t->scal) };
    }
    static const float * get_f32(const qz_loader & L, const char * name) {
        const auto * t = L.get(name);
        if (!t) { fprintf(stderr, "agnes_df2: missing %s\n", name); exit(1); }
        return static_cast<const float *>(t->vals);
    }

    static ag_cy_q8 copy_q8_row_shard(const ag_cy_q8 & src0, int src_dev, int dst_dev,
                                      int rows, int K, int r0, int n_loc) {
        if (src_dev == dst_dev) {
            return { src0.v + size_t(r0) * K, src0.s + size_t(r0) * (K / 32) };
        }
        const size_t vb = size_t(n_loc) * K;
        const size_t sb = size_t(n_loc) * (K / 32) * sizeof(__half);
        int8_t * dv = nullptr; __half * ds = nullptr;
        (void) hipSetDevice(dst_dev);
        (void) hipMalloc(&dv, vb);
        (void) hipMalloc(&ds, sb);
        (void) hipMemcpyPeer(dv, dst_dev, src0.v + size_t(r0) * K, src_dev, vb);
        (void) hipMemcpyPeer(ds, dst_dev, src0.s + size_t(r0) * (K / 32), src_dev, sb);
        (void) rows;
        return { dv, ds };
    }

    static ag_cy_q8 copy_q8_col_shard(const ag_cy_q8 & src0, int src_dev, int dst_dev,
                                      int N, int K, int c0, int k_loc) {
        const size_t vb = size_t(N) * k_loc;
        const size_t sb = size_t(N) * (k_loc / 32) * sizeof(__half);
        std::vector<int8_t> hv_all(size_t(N) * K);
        std::vector<__half> hs_all(size_t(N) * (K / 32));
        (void) hipSetDevice(src_dev);
        (void) hipMemcpy(hv_all.data(), src0.v, hv_all.size(), hipMemcpyDeviceToHost);
        (void) hipMemcpy(hs_all.data(), src0.s, hs_all.size() * sizeof(__half), hipMemcpyDeviceToHost);
        std::vector<int8_t> hv(vb);
        std::vector<__half> hs(size_t(N) * (k_loc / 32));
        for (int r = 0; r < N; ++r) {
            memcpy(hv.data() + size_t(r) * k_loc, hv_all.data() + size_t(r) * K + c0, size_t(k_loc));
            memcpy(hs.data() + size_t(r) * (k_loc / 32), hs_all.data() + size_t(r) * (K / 32) + (c0 / 32), size_t(k_loc / 32) * sizeof(__half));
        }
        int8_t * dv = nullptr; __half * ds = nullptr;
        (void) hipSetDevice(dst_dev);
        (void) hipMalloc(&dv, vb);
        (void) hipMalloc(&ds, sb);
        (void) hipMemcpy(dv, hv.data(), vb, hipMemcpyHostToDevice);
        (void) hipMemcpy(ds, hs.data(), sb, hipMemcpyHostToDevice);
        return { dv, ds };
    }

    static ag_cy_q8 concat_q8_rows(const std::vector<std::pair<ag_cy_q8, int>> & parts, int K, int dev) {
        int tot_rows = 0;
        for (const auto & p : parts) tot_rows += p.second;
        const size_t vb = size_t(tot_rows) * K;
        const size_t sb = size_t(tot_rows) * (K / 32) * sizeof(__half);
        int8_t * dv = nullptr; __half * ds = nullptr;
        (void) hipSetDevice(dev);
        (void) hipMalloc(&dv, vb);
        (void) hipMalloc(&ds, sb);
        size_t off_v = 0, off_s = 0;
        for (const auto & p : parts) {
            const size_t pv = size_t(p.second) * K;
            const size_t ps = size_t(p.second) * (K / 32) * sizeof(__half);
            (void) hipMemcpy(dv + off_v, p.first.v, pv, hipMemcpyDeviceToDevice);
            (void) hipMemcpy(ds + off_s, p.first.s, ps, hipMemcpyDeviceToDevice);
            off_v += pv;
            off_s += size_t(p.second) * (K / 32);
        }
        return { dv, ds };
    }

    static const float * copy_f32(const float * src0, int src_dev, int dst_dev, size_t n) {
        if (src_dev == dst_dev) return src0;
        float * d = nullptr;
        (void) hipSetDevice(dst_dev);
        (void) hipMalloc(&d, n * sizeof(float));
        (void) hipMemcpyPeer(d, dst_dev, src0, src_dev, n * sizeof(float));
        return d;
    }

    void reset_ring_validity() {
        df_valid_begin = 0;
        df_valid_end = 0;
    }

    void set_ring_validity(int pos) {
        // Bug A3 fix: preserve valid prompt KV ring entries on prefix-cache hit!
        // Ring invariant: df_valid_end - df_valid_begin <= DF_WIN, so [df_valid_begin, pos) was never overwritten.
        if (pos >= df_valid_begin && pos <= df_valid_end) {
            df_valid_end = pos;
        } else {
            df_valid_begin = pos;
            df_valid_end = pos;
        }
    }

    bool load(const char * path, const int devs[TP], int max_chunk) {
        qz_gguf g;
        if (!g.open(path)) {
            fprintf(stderr, "agnes_df2: failed to open %s\n", path);
            return false;
        }
        dev0 = devs[0];
        non_causal = (getenv("QZ_AGNES_DF_NONCAUSAL") && atoi(getenv("QZ_AGNES_DF_NONCAUSAL")) == 0) ? 0 : 1;
        // Verified exact against qwen38-dflash2-capture.patch, ktq.diff, and z-lab/dflash/model.py!
        tap_shift  = getenv("QZ_AGNES_DF_TAP_SHIFT") ? atoi(getenv("QZ_AGNES_DF_TAP_SHIFT")) : 0;
        if (!loader.load(path, g, dev0, 0)) {
            fprintf(stderr, "agnes_df2: loader.load failed\n");
            return false;
        }

        fc       = get_q8(loader, "fc.weight");
        enc_norm = get_f32(loader, "enc.output_norm.weight");
        const float * out_norm0 = get_f32(loader, "output_norm.weight");
        sel_hid  = get_q8(loader, "selector_hidden.weight");
        sel_pred = get_q8(loader, "selector_predecessor.weight");
        sel_succ = get_q8(loader, "selector_successor.weight");

        std::array<double, DF_HD / 2> freq{};
        for (int i = 0; i < DF_HD / 2; ++i) freq[i] = std::pow(DF_ROPE_BASE, -2.0 * i / double(DF_HD));

        auto dalloc = [](auto ** p, size_t n) {
            if (hipMalloc((void **) p, n * sizeof(**p)) != hipSuccess) {
                fprintf(stderr, "agnes_df2: hipMalloc failed (%zu B)\n", n * sizeof(**p));
                exit(1);
            }
        };

        // Load & shard 5 layers across all 4 cards!
        for (int il = 0; il < DF_L; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const float * acb0 = get_f32(loader, (p + "attn_conv_base").c_str());
            const ag_cy_q8 acp0 = get_q8(loader, (p + "attn_conv_proj.weight").c_str());
            const float * an0  = get_f32(loader, (p + "attn_norm.weight").c_str());
            const float * aqn0 = get_f32(loader, (p + "attn_q_norm.weight").c_str());
            const float * akn0 = get_f32(loader, (p + "attn_k_norm.weight").c_str());
            const ag_cy_q8 aq0 = get_q8(loader,  (p + "attn_q.weight").c_str());
            const ag_cy_q8 ak0 = get_q8(loader,  (p + "attn_k.weight").c_str());
            const ag_cy_q8 av0 = get_q8(loader,  (p + "attn_v.weight").c_str());
            const ag_cy_q8 ao0 = get_q8(loader,  (p + "attn_output.weight").c_str());
            const float * fcb0 = get_f32(loader, (p + "ffn_conv_base").c_str());
            const ag_cy_q8 fcp0 = get_q8(loader, (p + "ffn_conv_proj.weight").c_str());
            const float * fn0  = get_f32(loader, (p + "ffn_norm.weight").c_str());
            const ag_cy_q8 fg0 = get_q8(loader,  (p + "ffn_gate.weight").c_str());
            const ag_cy_q8 fu0 = get_q8(loader,  (p + "ffn_up.weight").c_str());
            const ag_cy_q8 fd0 = get_q8(loader,  (p + "ffn_down.weight").c_str());

            for (int c = 0; c < TP; ++c) {
                auto & dl = C[c].L[il];
                dl.attn_conv_base = copy_f32(acb0, dev0, devs[c], 4 * DF_D);
                dl.attn_conv_proj = copy_q8_row_shard(acp0, dev0, devs[c], DF_DYN, DF_D, 0, DF_DYN);
                dl.attn_norm      = copy_f32(an0,  dev0, devs[c], DF_D);
                dl.attn_q_norm    = copy_f32(aqn0, dev0, devs[c], DF_HD);
                dl.attn_k_norm    = copy_f32(akn0, dev0, devs[c], DF_HD);
                dl.attn_q         = copy_q8_row_shard(aq0, dev0, devs[c], DF_HQ * DF_HD, DF_D, c * DF_HQ_L * DF_HD, DF_HQ_L * DF_HD);
                dl.attn_k         = copy_q8_row_shard(ak0, dev0, devs[c], DF_HKV * DF_HD, DF_D, c * DF_HKV_L * DF_HD, DF_HKV_L * DF_HD);
                dl.attn_v         = copy_q8_row_shard(av0, dev0, devs[c], DF_HKV * DF_HD, DF_D, c * DF_HKV_L * DF_HD, DF_HKV_L * DF_HD);
                dl.attn_o         = copy_q8_col_shard(ao0, dev0, devs[c], DF_D, DF_HQ * DF_HD, c * DF_HQ_L * DF_HD, DF_HQ_L * DF_HD);
                dl.ffn_conv_base  = copy_f32(fcb0, dev0, devs[c], 4 * DF_D);
                dl.ffn_conv_proj  = copy_q8_row_shard(fcp0, dev0, devs[c], DF_DYN, DF_D, 0, DF_DYN);
                dl.ffn_norm       = copy_f32(fn0,  dev0, devs[c], DF_D);
                dl.ffn_gate       = copy_q8_row_shard(fg0, dev0, devs[c], DF_FF, DF_D, c * DF_FF_L, DF_FF_L);
                dl.ffn_up         = copy_q8_row_shard(fu0, dev0, devs[c], DF_FF, DF_D, c * DF_FF_L, DF_FF_L);
                dl.ffn_down       = copy_q8_col_shard(fd0, dev0, devs[c], DF_D, DF_FF, c * DF_FF_L, DF_FF_L);
            }
        }

        // Card-0-only buffers
        (void) hipSetDevice(dev0);
        const int tap_cap = std::max(max_chunk, DF_WIN);
        dalloc(&ctx_taps_d, size_t(tap_cap) * DF_CTX_IN);
        dalloc(&ctx_enc,    size_t(DF_CTX_TILE) * DF_D);
        dalloc(&sel_gate_d, size_t(DF_P) * DF_RANK);
        if (qz_xalloc((void **) &all_top_v_c0, size_t(TP) * DF_P * DF_SAMP_K * sizeof(float), dev0, "df_allv") != hipSuccess ||
            qz_xalloc((void **) &all_top_i_c0, size_t(TP) * DF_P * DF_SAMP_K * sizeof(int32_t), dev0, "df_alli") != hipSuccess ||
            qz_xalloc((void **) &lm_flag_c0,   size_t(TP) * sizeof(unsigned int), dev0, "df_lmf") != hipSuccess) {
            fprintf(stderr, "agnes_df2: qz_xalloc card0 gather failed\n");
            return false;
        }
        (void) hipMemset(lm_flag_c0, 0, size_t(TP) * sizeof(unsigned int));
        dalloc(&out_d, 1);
        (void) hipHostMalloc((void **) &out_h, sizeof(ag_df_out));
        (void) hipHostMalloc((void **) &meta_h, sizeof(ag_df_meta));
        (void) hipEventCreateWithFlags(&ev_ctx_q8, hipEventDisableTiming);
        df_prof   = (getenv("QZ_AGNES_DF_PROF")   && atoi(getenv("QZ_AGNES_DF_PROF"))   != 0);
        df_q4_lm  = (getenv("QZ_AGNES_DF_Q4_LM")  && atoi(getenv("QZ_AGNES_DF_Q4_LM"))  != 0);
        df_q4_bb  = (getenv("QZ_AGNES_DF_Q4_BB")  && atoi(getenv("QZ_AGNES_DF_Q4_BB"))  != 0);
        df_p2p_c3 = (getenv("QZ_AGNES_DF_P2P_C3") && atoi(getenv("QZ_AGNES_DF_P2P_C3")) != 0);
        if (df_prof) {
            for (int i = 0; i < 5; ++i) (void) hipEventCreate(&ev_prof[i]);
        }

        // Per-card TP4 scratch, fused QKV/GU/KV_ALL5 weights, sharded fc_loc, & P2P mailboxes
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            K.dev = devs[c];
            K.out_norm = copy_f32(out_norm0, dev0, devs[c], DF_D);
            K.enc_norm = copy_f32(enc_norm,  dev0, devs[c], DF_D);
            K.fc_loc   = copy_q8_row_shard(fc, dev0, devs[c], DF_D, DF_CTX_IN, c * (DF_D / TP), DF_D / TP);
            std::vector<std::pair<ag_cy_q8, int>> kv_parts;
            kv_parts.reserve(DF_L * 2);
            for (int il = 0; il < DF_L; ++il) {
                auto & dl = K.L[il];
                dl.attn_qkv = concat_q8_rows({ { dl.attn_q, DF_HQ_L * DF_HD }, { dl.attn_k, DF_HKV_L * DF_HD }, { dl.attn_v, DF_HKV_L * DF_HD } }, DF_D, K.dev);
                dl.ffn_gu   = concat_q8_rows({ { dl.ffn_gate, DF_FF_L }, { dl.ffn_up, DF_FF_L } }, DF_D, K.dev);
                kv_parts.push_back({ dl.attn_k, DF_HKV_L * DF_HD });
                kv_parts.push_back({ dl.attn_v, DF_HKV_L * DF_HD });
            }
            K.ctx_kv_w = concat_q8_rows(kv_parts, DF_D, K.dev);
            if (df_q4_bb) {
                (void) hipSetDevice(K.dev);
                auto make_q4 = [&](const ag_cy_q8 & src, int N, int K_dim) -> ag_df_q4 {
                    ag_df_q4 q = {};
                    const int KB = K_dim / 32;
                    (void) hipMalloc(&q.v, size_t(N) * KB * 16);
                    (void) hipMalloc(&q.s, size_t(N) * KB * sizeof(__half));
                    k_ag_df_repack_q8_to_q4<<<(N * KB + 255) / 256, 256, 0, 0>>>(src.v, src.s, q.v, q.s, N, KB);
                    return q;
                };
                for (int il = 0; il < DF_L; ++il) {
                    auto & dl = K.L[il];
                    dl.q4_attn_conv_proj = make_q4(dl.attn_conv_proj, DF_DYN, DF_D);
                    dl.q4_attn_qkv       = make_q4(dl.attn_qkv, (DF_HQ_L + 2 * DF_HKV_L) * DF_HD, DF_D);
                    dl.q4_attn_o         = make_q4(dl.attn_o, DF_D, DF_HQ_L * DF_HD);
                    dl.q4_ffn_conv_proj  = make_q4(dl.ffn_conv_proj, DF_DYN, DF_D);
                    dl.q4_ffn_gu         = make_q4(dl.ffn_gu, 2 * DF_FF_L, DF_D);
                    dl.q4_ffn_down       = make_q4(dl.ffn_down, DF_D, DF_FF_L);
                }
                (void) hipDeviceSynchronize();
            }

            (void) hipSetDevice(K.dev);
            dalloc(&K.inv_freq_d, DF_HD / 2);
            (void) hipMemcpy(K.inv_freq_d, freq.data(), sizeof(freq), hipMemcpyHostToDevice);
            for (int il = 0; il < DF_L; ++il) {
                dalloc(&K.ring_k[il], size_t(DF_HKV_L) * DF_WIN * DF_HD);
                dalloc(&K.ring_v[il], size_t(DF_HKV_L) * DF_WIN * DF_HD);
            }
            K.local_taps_d = (c == 0) ? ctx_taps_d : nullptr;
            if (c > 0) dalloc(&K.local_taps_d, size_t(DF_T) * DF_CTX_IN);
            dalloc(&K.ctx_qv,      size_t(DF_CTX_TILE) * DF_CTX_IN);
            dalloc(&K.ctx_qs,      size_t(DF_CTX_TILE) * (DF_CTX_IN / 32));
            dalloc(&K.ctx_fc_part, size_t(DF_T) * (DF_D / TP));
            dalloc(&K.ctx_kv_all5, size_t(DF_CTX_TILE) * DF_L * 2 * DF_HKV_L * DF_HD);
            if (qz_xalloc((void **) &K.ctx_fc_peer, size_t(TP) * DF_T * (DF_D / TP) * sizeof(float), K.dev, "df_fcp") != hipSuccess ||
                qz_xalloc((void **) &K.ctx_fc_flag, size_t(DF_T) * TP * sizeof(unsigned int), K.dev, "df_fcf") != hipSuccess) {
                fprintf(stderr, "agnes_df2: qz_xalloc fc mailbox failed on card %d\n", c);
                return false;
            }
            (void) hipMemset(K.ctx_fc_flag, 0, size_t(DF_T) * TP * sizeof(unsigned int));
            dalloc(&K.rope_cs_d,   size_t(DF_T) * (DF_HD / 2));
            dalloc(&K.x_d,         size_t(DF_T) * DF_D);
            dalloc(&K.norm_d,      size_t(DF_T) * DF_D);
            dalloc(&K.dyn_d,       size_t(DF_T) * DF_DYN);
            dalloc(&K.q_d,         size_t(DF_T) * DF_HQ_L * DF_HD);
            dalloc(&K.k_d,         size_t(DF_T) * DF_HKV_L * DF_HD);
            dalloc(&K.v_d,         size_t(DF_T) * DF_HKV_L * DF_HD);
            dalloc(&K.attn_part_d, size_t(DF_NSPL) * DF_HQ_L * DF_T * DF_PW);
            dalloc(&K.part_d,      size_t(DF_T) * DF_D);
            dalloc(&K.gate_d,      size_t(DF_T) * DF_FF_L);
            dalloc(&K.up_d,        size_t(DF_T) * DF_FF_L);
            constexpr int AQ_MAX = (DF_D > DF_FF_L) ? DF_D : DF_FF_L;
            dalloc(&K.aq_d,        size_t(DF_T) * AQ_MAX);
            dalloc(&K.as_d,        size_t(DF_T) * (AQ_MAX / 32));
            dalloc(&K.lm_pv,       size_t(DF_P) * DF_SAMP_K * DF_LM_BLKS);
            dalloc(&K.lm_pi,       size_t(DF_P) * DF_SAMP_K * DF_LM_BLKS);
            dalloc(&K.lm_done_cnt, 1);
            (void) hipMemset(K.lm_done_cnt, 0, sizeof(unsigned int));
            dalloc(&K.local_done,  DF_T);
            (void) hipMemset(K.local_done, 0, size_t(DF_T) * sizeof(unsigned int));
            dalloc(&K.meta_d, 1);
            if (qz_xalloc((void **) &K.xin1,   size_t(2) * DF_T * DF_D * sizeof(float), K.dev, "df_xin1") != hipSuccess ||
                qz_xalloc((void **) &K.xin2,   size_t(2) * DF_T * DF_D * sizeof(float), K.dev, "df_xin2") != hipSuccess ||
                qz_xalloc((void **) &K.xflag1, size_t(DF_T) * sizeof(unsigned int), K.dev, "df_xf1") != hipSuccess ||
                qz_xalloc((void **) &K.xflag2, size_t(DF_T) * sizeof(unsigned int), K.dev, "df_xf2") != hipSuccess) {
                fprintf(stderr, "agnes_df2: qz_xalloc failed on card %d\n", c);
                return false;
            }
            (void) hipMemset(K.xflag1, 0, size_t(DF_T) * sizeof(unsigned int));
            (void) hipMemset(K.xflag2, 0, size_t(DF_T) * sizeof(unsigned int));
            if (c > 0) (void) hipEventCreateWithFlags(&K.ev_ctx_copied, hipEventDisableTiming);
        }

        enabled = true;
        fprintf(stderr, "agnes_df2: loaded TP4-sharded DFlash2 (%s, %.1f MB, 5L Q=%d/c KV=%d/c FF=%d/c win=%d, non_causal=%d, tap_shift=%d, q4_lm=%d q4_bb=%d p2p_c3=%d)!\n",
                path, double(loader.need_bytes) / (1024.0 * 1024.0), DF_HQ_L, DF_HKV_L, DF_FF_L, DF_WIN, non_causal, tap_shift, int(df_q4_lm), int(df_q4_bb), int(df_p2p_c3));
        return true;
    }

    static void launch_gemv(const int8_t * aq, const float * as, const ag_cy_q8 & w,
                            int K, int N, int n_rows, float * out, hipStream_t st) {
        const int gx = (N + 3) / 4;
        int r = 0;
        if (n_rows >= 8) {
            const int n8 = n_rows & ~7;
            k_ag_df_gemv_t<8><<<dim3(gx, n8 / 8), 256, 0, st>>>(aq, as, w.v, w.s, K, N, n8, out);
            r = n8;
        }
        if (n_rows - r >= 4) {
            k_ag_df_gemv_t<4><<<dim3(gx, 1), 256, 0, st>>>(aq + size_t(r) * K, as + size_t(r) * (K >> 5), w.v, w.s, K, N, 4, out + size_t(r) * N);
            r += 4;
        }
        if (n_rows - r >= 2) {
            k_ag_df_gemv_t<2><<<dim3(gx, 1), 256, 0, st>>>(aq + size_t(r) * K, as + size_t(r) * (K >> 5), w.v, w.s, K, N, 2, out + size_t(r) * N);
            r += 2;
        }
        if (n_rows - r == 1) {
            k_ag_df_gemv_t<1><<<dim3(gx, 1), 256, 0, st>>>(aq + size_t(r) * K, as + size_t(r) * (K >> 5), w.v, w.s, K, N, 1, out + size_t(r) * N);
        }
    }

    // Fast Decode/Verify Ingest: all 4 cards already hold identical local_taps_d!
    // TP4-sharded fc (8.2 MB/card, ZERO ev_ctx_q8/hipMemcpyPeerAsync!) + 1 fused KV_ALL5 GEMV + 1 kv_store_all5!
    void ingest_taps_local(int n_rows, int first_pos, const hipStream_t sts[TP]) {
        if (!enabled || n_rows <= 0) return;
        const int nt = std::min(n_rows, DF_T);
        const unsigned int cur_fc_seq = fc_seq++;
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            if (df_prof && c == 0) (void) hipEventRecord(ev_prof[0], sts[0]);
            k_ag_df_quant_q8<<<(nt * DF_CTX_IN) / 256, 256, 0, sts[c]>>>(K.local_taps_d, K.ctx_qv, K.ctx_qs);
            launch_gemv(K.ctx_qv, K.ctx_qs, K.fc_loc, DF_CTX_IN, DF_D / TP, nt, K.ctx_fc_part, sts[c]);
            k_ag_df_fc_p2p_norm_q8<<<nt, 256, 0, sts[c]>>>(
                K.ctx_fc_part, K.ctx_fc_peer,
                C[0].ctx_fc_peer, C[1].ctx_fc_peer, C[2].ctx_fc_peer, C[3].ctx_fc_peer,
                K.ctx_fc_flag,
                C[0].ctx_fc_flag, C[1].ctx_fc_flag, C[2].ctx_fc_flag, C[3].ctx_fc_flag,
                K.enc_norm, K.ctx_qv, K.ctx_qs, c, nt, cur_fc_seq
            );
            launch_gemv(K.ctx_qv, K.ctx_qs, K.ctx_kv_w, DF_D, DF_L * 2 * DF_HKV_L * DF_HD, nt, K.ctx_kv_all5, sts[c]);
            k_ag_df_ctx_kv_store_all5<<<dim3(DF_HKV_L, nt, DF_L), 64, 0, sts[c]>>>(
                K.ctx_kv_all5,
                K.L[0].attn_k_norm, K.L[1].attn_k_norm, K.L[2].attn_k_norm, K.L[3].attn_k_norm, K.L[4].attn_k_norm,
                K.inv_freq_d,
                K.ring_k[0], K.ring_v[0], K.ring_k[1], K.ring_v[1], K.ring_k[2], K.ring_v[2],
                K.ring_k[3], K.ring_v[3], K.ring_k[4], K.ring_v[4],
                first_pos
            );
            if (df_prof && c == 0) (void) hipEventRecord(ev_prof[1], sts[0]);
        }
        if (first_pos > df_valid_end) {
            df_valid_begin = first_pos;
            df_valid_end = first_pos + nt;
        } else {
            if (first_pos < df_valid_begin) df_valid_begin = first_pos;
            if (first_pos + nt > df_valid_end) df_valid_end = first_pos + nt;
        }
        if (df_valid_end - df_valid_begin > DF_WIN) df_valid_begin = df_valid_end - DF_WIN;
    }

    // Ingest n_rows of [n_rows, 5*D] F32 taps on Card 0 (prefill path, upgraded to fused ctx_kv_w + kv_store_all5!)
    void ingest_taps(const float * taps_5x, int n_rows, int first_pos, const hipStream_t sts[TP]) {
        if (!enabled || n_rows <= 0) return;
        int skip = 0;
        if (n_rows > DF_WIN) {
            skip = n_rows - DF_WIN;
            taps_5x += size_t(skip) * DF_CTX_IN;
            first_pos += skip;
            n_rows = DF_WIN;
        }
        for (int off = 0; off < n_rows; off += DF_CTX_TILE) {
            const int nt = std::min(DF_CTX_TILE, n_rows - off);
            (void) hipSetDevice(dev0);
            if (ctx_copy_inflight) {
                for (int c = 1; c < TP; ++c) {
                    (void) hipStreamWaitEvent(sts[0], C[c].ev_ctx_copied, 0);
                }
            }
            k_ag_df_quant_q8<<<(nt * DF_CTX_IN) / 256, 256, 0, sts[0]>>>(taps_5x + size_t(off) * DF_CTX_IN, C[0].ctx_qv, C[0].ctx_qs);
            launch_gemv(C[0].ctx_qv, C[0].ctx_qs, fc, DF_CTX_IN, DF_D, nt, ctx_enc, sts[0]);
            k_ag_df_ctx_norm_quant<<<nt, 256, 0, sts[0]>>>(ctx_enc, enc_norm, C[0].ctx_qv, C[0].ctx_qs);
            (void) hipEventRecord(ev_ctx_q8, sts[0]);

            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                if (c > 0) {
                    (void) hipStreamWaitEvent(sts[c], ev_ctx_q8, 0);
                    (void) hipMemcpyPeerAsync(K.ctx_qv, K.dev, C[0].ctx_qv, dev0, size_t(nt) * DF_D, sts[c]);
                    (void) hipMemcpyPeerAsync(K.ctx_qs, K.dev, C[0].ctx_qs, dev0, size_t(nt) * (DF_D / 32) * sizeof(float), sts[c]);
                    (void) hipEventRecord(K.ev_ctx_copied, sts[c]);
                }
                launch_gemv(K.ctx_qv, K.ctx_qs, K.ctx_kv_w, DF_D, DF_L * 2 * DF_HKV_L * DF_HD, nt, K.ctx_kv_all5, sts[c]);
                k_ag_df_ctx_kv_store_all5<<<dim3(DF_HKV_L, nt, DF_L), 64, 0, sts[c]>>>(
                    K.ctx_kv_all5,
                    K.L[0].attn_k_norm, K.L[1].attn_k_norm, K.L[2].attn_k_norm, K.L[3].attn_k_norm, K.L[4].attn_k_norm,
                    K.inv_freq_d,
                    K.ring_k[0], K.ring_v[0], K.ring_k[1], K.ring_v[1], K.ring_k[2], K.ring_v[2],
                    K.ring_k[3], K.ring_v[3], K.ring_k[4], K.ring_v[4],
                    first_pos + off
                );
            }
            ctx_copy_inflight = true;
        }
        // Update ring validity range cleanly
        if (first_pos > df_valid_end) {
            df_valid_begin = first_pos;
            df_valid_end = first_pos + n_rows;
        } else {
            if (first_pos < df_valid_begin) df_valid_begin = first_pos;
            if (first_pos + n_rows > df_valid_end) df_valid_end = first_pos + n_rows;
        }
        if (df_valid_end - df_valid_begin > DF_WIN) df_valid_begin = df_valid_end - DF_WIN;
    }

    void ensure_lm_q4(int c, const ag_cy_q8 & lm_c, hipStream_t st) {
        if (!df_q4_lm || C[c].lm_q4.v != nullptr) return;
        (void) hipSetDevice(C[c].dev);
        constexpr int KB = DF_D / 32;
        (void) hipMalloc(&C[c].lm_q4.v, size_t(LOCAL_VOCAB) * KB * 16);
        (void) hipMalloc(&C[c].lm_q4.s, size_t(LOCAL_VOCAB) * KB * sizeof(__half));
        k_ag_df_repack_q8_to_q4<<<(LOCAL_VOCAB * KB + 255) / 256, 256, 0, st>>>(lm_c.v, lm_c.s, C[c].lm_q4.v, C[c].lm_q4.s, LOCAL_VOCAB, KB);
        (void) hipStreamSynchronize(st);
    }

    void emit_card_graph(int c, const ag_cy_q8 & emb_c, const ag_cy_q8 & lm_c, hipStream_t st) {
        auto & K = C[c];
        const int p1 = df_p2p_c3 ? (c ^ 3) : (c ^ 1);
        const int p2 = c ^ 2;
        const int c_ord = df_p2p_c3 ? (((c >= 2) ? 1 : 0) | ((c == 1 || c == 2) ? 2 : 0)) : c;
        k_ag_df_rope_precomp<<<1, 64, 0, st>>>(K.inv_freq_d, K.meta_d, K.rope_cs_d);
        k_ag_df_embed_norm_quant<<<DF_T, 256, 0, st>>>(emb_c.v, emb_c.s, K.meta_d, K.L[0].attn_norm, K.x_d, K.norm_d, K.aq_d, K.as_d);

        int xs_off = 0;
        for (int il = 0; il < DF_L; ++il) {
            auto & dl = K.L[il];
            // Attention sub-block (fused QKV + LDS 8x2 GEMV + fused P2P-AR/xadd/conv_out/norm/q8!)
            if (df_q4_bb) k_ag_df_gemv8_q4<DF_D, 4><<<DF_DYN / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.q4_attn_conv_proj.v, dl.q4_attn_conv_proj.s, DF_DYN, K.dyn_d);
            else          k_ag_df_gemv8_lds<DF_D, 3><<<DF_DYN / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.attn_conv_proj.v, dl.attn_conv_proj.s, DF_DYN, K.dyn_d);
            k_ag_df_conv_in_quant<<<DF_T, 256, 0, st>>>(K.norm_d, K.dyn_d, dl.attn_conv_base, K.aq_d, K.as_d);
            if (df_q4_bb) k_ag_df_gemv8_qkv_q4<<<(DF_HQ_L + 2 * DF_HKV_L) * DF_HD / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.q4_attn_qkv.v, dl.q4_attn_qkv.s, K.q_d, K.k_d, K.v_d);
            else          k_ag_df_gemv8_qkv_lds<<<(DF_HQ_L + 2 * DF_HKV_L) * DF_HD / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.attn_qkv.v, dl.attn_qkv.s, K.q_d, K.k_d, K.v_d);
            k_ag_df_qk_norm_rope<<<dim3(DF_HQ_L + DF_HKV_L, DF_T), 64, 0, st>>>(K.q_d, dl.attn_q_norm, K.k_d, dl.attn_k_norm, K.rope_cs_d);
            k_ag_df_attn_split<<<dim3(DF_NSPL, DF_HKV_L), 256, 0, st>>>(K.q_d, K.k_d, K.v_d, K.ring_k[il], K.ring_v[il], K.meta_d, non_causal, K.attn_part_d);
            k_ag_df_attn_merge_quant<<<dim3(DF_HQ_L, DF_T), 128, 0, st>>>(K.attn_part_d, K.meta_d, K.aq_d, K.as_d);
            if (df_q4_bb) k_ag_df_gemv8_q4<DF_HQ_L * DF_HD, 4><<<DF_D / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.q4_attn_o.v, dl.q4_attn_o.s, DF_D, K.part_d);
            else          k_ag_df_gemv8_lds<DF_HQ_L * DF_HD, 4><<<DF_D / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.attn_o.v, dl.attn_o.s, DF_D, K.part_d);
            k_ag_df_p2p_xadd_conv_norm_q8<<<DF_T, 512, 0, st>>>(
                K.part_d, K.xin1, C[p1].xin1, K.xin2, C[p2].xin2,
                K.xflag1, C[p1].xflag1, K.xflag2, C[p2].xflag2, K.local_done,
                K.dyn_d, dl.attn_conv_base, K.x_d, dl.ffn_norm, K.norm_d, K.aq_d, K.as_d, K.meta_d, c_ord, xs_off++, 0
            );

            // FFN sub-block (fused Gate+Up + LDS 8x2 GEMV + fused P2P-AR/xadd/conv_out/norm/q8!)
            if (df_q4_bb) k_ag_df_gemv8_q4<DF_D, 4><<<DF_DYN / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.q4_ffn_conv_proj.v, dl.q4_ffn_conv_proj.s, DF_DYN, K.dyn_d);
            else          k_ag_df_gemv8_lds<DF_D, 3><<<DF_DYN / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.ffn_conv_proj.v, dl.ffn_conv_proj.s, DF_DYN, K.dyn_d);
            k_ag_df_conv_in_quant<<<DF_T, 256, 0, st>>>(K.norm_d, K.dyn_d, dl.ffn_conv_base, K.aq_d, K.as_d);
            if (df_q4_bb) k_ag_df_gemv8_gu_q4<<<(2 * DF_FF_L) / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.q4_ffn_gu.v, dl.q4_ffn_gu.s, K.gate_d, K.up_d);
            else          k_ag_df_gemv8_gu_lds<<<(2 * DF_FF_L) / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.ffn_gu.v, dl.ffn_gu.s, K.gate_d, K.up_d);
            k_ag_df_swiglu_quant<<<(DF_T * DF_FF_L) / 256, 256, 0, st>>>(K.gate_d, K.up_d, K.aq_d, K.as_d);
            if (df_q4_bb) k_ag_df_gemv8_q4<DF_FF_L, 4><<<DF_D / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.q4_ffn_down.v, dl.q4_ffn_down.s, DF_D, K.part_d);
            else          k_ag_df_gemv8_lds<DF_FF_L, 4><<<DF_D / 8, 256, 0, st>>>(K.aq_d, K.as_d, dl.ffn_down.v, dl.ffn_down.s, DF_D, K.part_d);
            const bool is_last = (il == DF_L - 1);
            const float * next_nw = is_last ? K.out_norm : K.L[il + 1].attn_norm;
            k_ag_df_p2p_xadd_conv_norm_q8<<<DF_T, 512, 0, st>>>(
                K.part_d, K.xin1, C[p1].xin1, K.xin2, C[p2].xin2,
                K.xflag1, C[p1].xflag1, K.xflag2, C[p2].xflag2, K.local_done,
                K.dyn_d, dl.ffn_conv_base, K.x_d, next_nw, is_last ? nullptr : K.norm_d, K.aq_d, K.as_d, K.meta_d, c_ord, xs_off++, is_last ? 1 : 0
            );
        }

        // Card 0: selector hidden projection on rows 0..6 (kept separate so lm_gemv_top32 stays at 51 VGPRs / 2 blks/CU!)
        if (df_prof && c == 0) (void) hipEventRecord(ev_prof[3], st);
        if (c == 0) {
            k_ag_df_gemv_t<DF_P><<<dim3(DF_RANK / 4, 1), 256, 0, st>>>(K.aq_d, K.as_d, sel_hid.v, sel_hid.s, DF_D, DF_RANK, DF_P, sel_gate_d);
        }

        // Fused Vocab LM-Head (DF_P=7 rows) + Per-Block Bitonic Top-32!
        if (df_q4_lm) k_ag_df_lm_gemv_q4_top32<<<DF_LM_BLKS, 256, 0, st>>>(K.aq_d, K.as_d, K.lm_q4.v, K.lm_q4.s, K.lm_pv, K.lm_pi, c * LOCAL_VOCAB);
        else          k_ag_df_lm_gemv_top32<<<DF_LM_BLKS, 256, 0, st>>>(K.aq_d, K.as_d, lm_c.v, lm_c.s, K.lm_pv, K.lm_pi, c * LOCAL_VOCAB);
        k_ag_df_lm_reduce_p2p<<<DF_P, 256, 0, st>>>(K.lm_pv, K.lm_pi, all_top_v_c0, all_top_i_c0, K.lm_done_cnt, lm_flag_c0, K.meta_d, c);

        // Card 0: wait for all 4 cards' Top-32, merge, and run conditional codebook selector (greedy & sampled!)
        if (c == 0) {
            k_ag_df_merge_select<<<1, 256, 0, st>>>(
                all_top_v_c0, all_top_i_c0, lm_flag_c0, K.meta_d, sel_gate_d,
                sel_pred.v, sel_pred.s, sel_succ.v, sel_succ.s, out_d
            );
            if (df_prof) (void) hipEventRecord(ev_prof[4], st);
        }
    }

    void capture_all_graphs(const ag_cy_q8 embs[TP], const hipStream_t sts[TP], const ag_cy_q8 lm_heads[TP]) {
        if (graphs_ready) return;
        graphs_ready = true;
        if (df_prof) {
            fprintf(stderr, "agnes_df2: QZ_AGNES_DF_PROF=1 -> disabling graph capture for per-stage hipEvent timing!\n");
            return;
        }
        if (getenv("QZ_AGNES_DF_GRAPH") && atoi(getenv("QZ_AGNES_DF_GRAPH")) == 0) return;
        bool ok = true;
        for (int c = 0; c < TP; ++c) ensure_lm_q4(c, lm_heads[c], sts[c]);
        for (int c = 0; c < TP; ++c) {
            (void) hipSetDevice(C[c].dev);
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(sts[c], hipStreamCaptureModeRelaxed) != hipSuccess) { ok = false; continue; }
            emit_card_graph(c, embs[c], lm_heads[c], sts[c]);
            if (hipStreamEndCapture(sts[c], &g) == hipSuccess && g) {
                if (hipGraphInstantiate(&C[c].graph, g, nullptr, nullptr, 0) != hipSuccess) {
                    C[c].graph = nullptr;
                    ok = false;
                }
                (void) hipGraphDestroy(g);
            } else {
                ok = false;
            }
        }
        if (ok) fprintf(stderr, "agnes_df2: captured FULL TP4 DFlash2 HIP-Graph (backbone + 10x P2P AR + fused top32 head + selector) on all %d cards!\n", TP);
    }

    // Propose ALL 7 drafts + confidence scores (greedy OR lossless sampled w/ selector + sampler chain!) in 1 TP4 graph launch!
    void propose_dist(int anchor_tok, int abs_pos, const ag_df_samp_cfg * smp_cfg,
                      const ag_cy_q8 embs[TP], const hipStream_t sts[TP], const ag_cy_q8 lm_heads[TP],
                      ag_df_draft_dist & dist) {
        if (!graphs_ready) capture_all_graphs(embs, sts, lm_heads);
        if (df_q4_lm && C[0].lm_q4.v == nullptr) {
            for (int c = 0; c < TP; ++c) ensure_lm_q4(c, lm_heads[c], sts[c]);
        }

        const int lo = std::max(df_valid_begin, std::max(0, abs_pos - (DF_WIN - 1)));
        const int hi = std::min(abs_pos, df_valid_end);
        const int n_scan = std::max(0, hi - lo);
        const int total = n_scan + DF_T;
        const int nspl = std::min(DF_NSPL, std::max(1, (total + DF_ATILE - 1) / DF_ATILE));
        const int cks  = ((total + nspl - 1) / nspl + DF_ATILE - 1) & ~(DF_ATILE - 1);

        meta_h->anchor_tok = anchor_tok;
        meta_h->abs_pos    = abs_pos;
        meta_h->lo         = lo;
        meta_h->n_scan     = n_scan;
        meta_h->nspl       = nspl;
        meta_h->cks        = cks;
        meta_h->ar_seq     = ar_seq;
        meta_h->lm_seq     = lm_seq;
        meta_h->sampled    = (smp_cfg != nullptr) ? 1 : 0;
        if (smp_cfg) meta_h->smp = *smp_cfg;
        ar_seq += unsigned(DF_L * 2);
        lm_seq += 1u;

        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            (void) hipMemcpyAsync(K.meta_d, meta_h, sizeof(ag_df_meta), hipMemcpyHostToDevice, sts[c]);
            if (df_prof && c == 0) (void) hipEventRecord(ev_prof[2], sts[0]);
            if (K.graph) (void) hipGraphLaunch(K.graph, sts[c]);
            else         emit_card_graph(c, embs[c], lm_heads[c], sts[c]);
        }

        (void) hipSetDevice(dev0);
        (void) hipMemcpyAsync(out_h, out_d, sizeof(ag_df_out), hipMemcpyDeviceToHost, sts[0]);
        for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(sts[c]); }
        if (df_prof && !graphs_ready) {}
        if (df_prof && (meta_h->lm_seq & 15u) == 0u) {
            float ing_ms = 0, bb_ms = 0, lm_ms = 0;
            (void) hipEventElapsedTime(&ing_ms, ev_prof[0], ev_prof[1]);
            (void) hipEventElapsedTime(&bb_ms,  ev_prof[2], ev_prof[3]);
            (void) hipEventElapsedTime(&lm_ms,  ev_prof[3], ev_prof[4]);
            fprintf(stderr, "    df2 sub-ms (pos=%d n_scan=%d): ingest=%.3f backbone=%.3f lm+sel=%.3f (tot=%.3f ms)\n",
                    abs_pos, n_scan, ing_ms, bb_ms, lm_ms, ing_ms + bb_ms + lm_ms);
        }

        dist.n_draft = DF_P;
        for (int i = 0; i < DF_P; ++i) {
            dist.picked_id[i] = out_h->ids[i];
            dist.picked_q[i]  = out_h->picked_q[i];
        }
    }
};

} // namespace agnes
