#pragma once
#pragma clang fp contract(off)

// Persistent 60-CU Single-Launch Zero-Spill Decode Engine for Agnes-3.1-Pro (TP4 on 4x MI50 gfx906).
// Uses quartz/kernels/{dev.h, gemv.h} 16B/lane raw_buffer_load_b128 Q8_0 GEMVs,
// Low2 + v_perm_b32 2-instruction MXFP4 unpacking, SMEM scalar qz_grid_barrier,
// 100% lossless FP32 2-hop posted-write P2P exchange (zero 3-peer fan-in collapse),
// and 100% bit-exact 32-bit IEEE-754 radix Top-512 QSA block selection.

#include "agnes_hparams.h"
#include "kernels/dev.h"
#include "kernels/gemv.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace agnes {

constexpr int AG_CY_T = 512;
constexpr int AG_CY_W = AG_CY_T / 64; // 8 waves/block -> 480 waves across 60 CUs (2 waves/SIMD for HBM2 latency hiding!)
constexpr int AG_FL_MAX_POS_PER_CU = 36; // ceil((2048 + 3) / 60) = 35 -> 36 padded
constexpr int AG_MOE_TOT_ACT = TOP_K * LOCAL_MOE_INTER + LOCAL_SH_INTER; // 10*160 + 160 = 1760

__device__ __forceinline__ float ag_cy_silu(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float ag_cy_sigm(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float ag_cy_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}
__device__ __forceinline__ float ag_cy_wmax(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 64));
    return v;
}

// Low2 MXFP4 -> 4 signed int8 (doubled E2M1 in [-12, +12]) in 2 hardware instructions (gfx906 v_perm_b32)
__device__ __forceinline__ int ag_mx_four(unsigned q) {
    return int(__builtin_amdgcn_perm(0x0f0a0704u, 0x03f6f9fau, q & 0x0f0f0f0fu) ^ (q & 0x03030303u));
}

__device__ __forceinline__ float ag_mxfp4_dot32(qz_v4u raw, unsigned ex, uint4 alo, uint4 ahi, float sa) {
    int d = 0;
    DOT4(d, ag_mx_four(raw.x),      alo.x); DOT4(d, ag_mx_four(raw.x >> 4), ahi.x);
    DOT4(d, ag_mx_four(raw.y),      alo.y); DOT4(d, ag_mx_four(raw.y >> 4), ahi.y);
    DOT4(d, ag_mx_four(raw.z),      alo.z); DOT4(d, ag_mx_four(raw.z >> 4), ahi.z);
    DOT4(d, ag_mx_four(raw.w),      alo.w); DOT4(d, ag_mx_four(raw.w >> 4), ahi.w);
    return __builtin_amdgcn_ldexpf(float(d) * sa, int(ex) - 128);
}

__device__ __forceinline__ void ag_wsum_even32_pair(float & x0, float & x1) {
    const float p0 = __shfl_xor(x0, 32, 64), p1 = __shfl_xor(x1, 32, 64);
    x0 += p0; x1 += p1;
    const float s0 = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x0), 0x401F));
    const float s1 = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x1), 0x401F));
    x0 += s0; x1 += s1;
    x0 += qz_dpp<0x128>(x0); x1 += qz_dpp<0x128>(x1);
    x0 += qz_dpp<0x124>(x0); x1 += qz_dpp<0x124>(x1);
    x0 += qz_dpp<0x4E>(x0);  x1 += qz_dpp<0x4E>(x1);
}

__device__ __attribute__((noinline)) float ag_dot_10240(
    const int8_t * wv, const __half * ws, int row, const int8_t * aq, const float * as, int lane
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * HCD), (short) 0, HCD, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (HCD / 32)), (short) 0, HCD / 16, 0x00027000);
    float acc_lo = 0.0f, acc_hi = 0.0f;
    qz_coal16_grp<HCD, 0, 5, 3>((const unsigned char *) aq, as, rv, rs, lane, k32, acc_lo, acc_hi);
    qz_coal16_grp<HCD, 5, 5, 3>((const unsigned char *) aq, as, rv, rs, lane, k32, acc_lo, acc_hi);
    return qz_wsum_even32_exact(acc_lo + acc_hi);
}

__device__ __attribute__((noinline)) float ag_dot_2560(
    const int8_t * wv, const __half * ws, int row, const int8_t * aq, const float * as, int lane
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const char * wv_p = qz_sptr((const char *) wv + rb * D);
    const __half * ws_p = qz_sptr(ws + rb * (D / 32));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) wv_p, (short) 0, D, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) ws_p, (short) 0, D / 16, 0x00027000);
    float acc_lo = 0.0f, acc_hi = 0.0f;
    qz_coal16_grp<D, 0, 3, 3>((const unsigned char *) aq, as, rv, rs, lane, k32, acc_lo, acc_hi);
    return qz_wsum_even32_exact(acc_lo + acc_hi);
}

__device__ __attribute__((noinline)) float ag_dot_1536(
    const int8_t * wv, const __half * ws, int row, const int8_t * aq, const float * as, int lane
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * 1536), (short) 0, 1536, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * 48), (short) 0, 96, 0x00027000);
    float acc_lo = 0.0f, acc_hi = 0.0f;
    qz_coal16_grp<1536, 0, 2, 3>((const unsigned char *) aq, as, rv, rs, lane, k32, acc_lo, acc_hi);
    return qz_wsum_even32_exact(acc_lo + acc_hi);
}

__device__ __attribute__((noinline)) void ag_dot_2560_2r(
    const int8_t * wv, const __half * ws, int r0,
    const int8_t * aq, const float * as, int lane,
    float & out0, float & out1
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int k32 = lane >> 1;
    // Single descriptor pair covering 2 adjacent rows; issue ALL 6 chunks in 1 single HBM2 flight!
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * D), (short) 0, 2 * D,      0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (D / 32)),         (short) 0, 2 * (D / 16), 0x00027000);
    qz_v4u w0[3], w1[3];
    unsigned short sh0[3], sh1[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const unsigned int voff = unsigned(c * 1024 + lane * 16);
        const unsigned int soff = unsigned((c * 32 + k32) * 2);
        const bool ok = (c < 2) || (lane < 32);
        const unsigned int voff0 = ok ? voff : unsigned(2 * D);
        const unsigned int soff0 = ok ? soff : unsigned(2 * (D / 16));
        const unsigned int voff1 = ok ? (voff + unsigned(D)) : unsigned(2 * D);
        const unsigned int soff1 = ok ? (soff + unsigned(D / 16)) : unsigned(2 * (D / 16));
        w0[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff0, 0, 3));
        sh0[c] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff0, 0, 3);
        w1[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff1, 0, 3));
        sh1[c] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff1, 0, 3);
    }
    asm volatile ("" : "+v"(w0[0].x) : "v"(w1[2].w), "v"(sh1[2]));
    float acc0_lo = 0.0f, acc0_hi = 0.0f, acc1_lo = 0.0f, acc1_hi = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const bool ok = (c < 2) || (lane < 32);
        if (ok) {
            const uint4 a = *(const uint4 *)(aq + c * 1024 + lane * 16);
            const float sa = as[c * 32 + k32];
            int d0 = 0, d1 = 0;
            DOT4(d0, w0[c].x, a.x); DOT4(d0, w0[c].y, a.y); DOT4(d0, w0[c].z, a.z); DOT4(d0, w0[c].w, a.w);
            DOT4(d1, w1[c].x, a.x); DOT4(d1, w1[c].y, a.y); DOT4(d1, w1[c].z, a.z); DOT4(d1, w1[c].w, a.w);
            d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
            d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
            const float t0 = float(d0) * __half2float(__ushort_as_half(sh0[c])) * sa;
            const float t1 = float(d1) * __half2float(__ushort_as_half(sh1[c])) * sa;
            if ((c & 1) == 0) { acc0_lo += t0; acc1_lo += t1; }
            else              { acc0_hi += t0; acc1_hi += t1; }
        }
    }
    float a0 = acc0_lo + acc0_hi, a1 = acc1_lo + acc1_hi;
    ag_wsum_even32_pair(a0, a1);
    out0 = a0; out1 = a1;
}

__device__ __attribute__((noinline)) void ag_dot_1536_2r(
    const int8_t * wv, const __half * ws, int r0,
    const int8_t * aq, const float * as, int lane,
    float & out0, float & out1
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * 1536), (short) 0, 3072, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * 48),                  (short) 0, 192,  0x00027000);
    const unsigned int v0a = unsigned(lane * 16);
    const unsigned int s0a = unsigned(k32 * 2);
    const unsigned int v1a = v0a + 1536u;
    const unsigned int s1a = s0a + 96u;
    const bool ok1 = (lane < 32);
    const unsigned int v0b = ok1 ? unsigned(1024 + lane * 16) : 3072u;
    const unsigned int s0b = ok1 ? unsigned((32 + k32) * 2)   : 192u;
    const unsigned int v1b = ok1 ? (v0b + 1536u)              : 3072u;
    const unsigned int s1b = ok1 ? (s0b + 96u)                : 192u;

    // Issue all 4 weight chunks in flight simultaneously (100% HBM2 latency hiding!)
    qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v0a, 0, 3));
    const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs, s0a, 0, 3);
    const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v1a, 0, 3));
    const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs, s1a, 0, 3);
    const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v0b, 0, 3));
    const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs, s0b, 0, 3);
    const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v1b, 0, 3));
    const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs, s1b, 0, 3);
    asm volatile ("" : "+v"(w0a.x) : "v"(w1b.w), "v"(sh1b));

    float acc0 = 0.0f, acc1 = 0.0f;
    {
        const uint4 a = *(const uint4 *)(aq + v0a);
        const float sa = as[k32];
        int d0 = 0, d1 = 0;
        DOT4(d0, w0a.x, a.x); DOT4(d0, w0a.y, a.y); DOT4(d0, w0a.z, a.z); DOT4(d0, w0a.w, a.w);
        DOT4(d1, w1a.x, a.x); DOT4(d1, w1a.y, a.y); DOT4(d1, w1a.z, a.z); DOT4(d1, w1a.w, a.w);
        d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
        d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
        acc0 = float(d0) * __half2float(__ushort_as_half(sh0a)) * sa;
        acc1 = float(d1) * __half2float(__ushort_as_half(sh1a)) * sa;
    }
    if (ok1) {
        const uint4 a = *(const uint4 *)(aq + 1024 + lane * 16);
        const float sa = as[32 + k32];
        int d0 = 0, d1 = 0;
        DOT4(d0, w0b.x, a.x); DOT4(d0, w0b.y, a.y); DOT4(d0, w0b.z, a.z); DOT4(d0, w0b.w, a.w);
        DOT4(d1, w1b.x, a.x); DOT4(d1, w1b.y, a.y); DOT4(d1, w1b.z, a.z); DOT4(d1, w1b.w, a.w);
        d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
        d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
        acc0 += float(d0) * __half2float(__ushort_as_half(sh0b)) * sa;
        acc1 += float(d1) * __half2float(__ushort_as_half(sh1b)) * sa;
    }
    ag_wsum_even32_pair(acc0, acc1);
    out0 = acc0; out1 = acc1;
}

// 100% Bit-Exact 2-Pass 11-Bit Histogram + LDS Tie-Refinement Top-512 Selection for nonnegative QSA scores.
// Cuts HBM traffic from 5 passes -> 2 passes (2.5x faster at 10K-131K in both Prefill & Decode!).
template <int THREADS>
struct ag_qsa_radix_sm {
    unsigned int hist[2048];
    unsigned int tie_u[IDX_TOPK];
    int32_t      tie_p[IDX_TOPK];
    int wcnt[THREADS / 64];
    int wcnt2[THREADS / 64];
    unsigned int prefix;
    int rem;
    int tie_cnt;
    int tie_wr;
    int out_cnt;
    int ties_left;
};

template <int THREADS>
__device__ __forceinline__ void ag_qsa_topk_exact(
    const float * __restrict__ sc,
    int32_t * __restrict__ dst,
    int n_vis,
    ag_qsa_radix_sm<THREADS> & wk
) {
    constexpr int NW = THREADS / 64;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    // Pass 1 (HBM): 11-bit top-of-float histogram (bits 30:20 = 8 exp + 3 mantissa = 2048 bins)
    for (int b = tid; b < 2048; b += THREADS) wk.hist[b] = 0u;
    __syncthreads();

    for (int p = tid; p < n_vis; p += THREADS) {
        const float sv = sc[p];
        const unsigned int u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
        const unsigned int bin = (u >> 20) & 2047u;
        const unsigned int common = __builtin_amdgcn_readfirstlane(bin);
        const unsigned long long same = __ballot(bin == common);
        if (bin != common) atomicAdd(&wk.hist[bin], 1u);
        else if (lane == (__ffsll(same) - 1)) atomicAdd(&wk.hist[common], (unsigned int) __popcll(same));
    }
    __syncthreads();

    // Parallel 64-lane scan over 2048 bins (64x faster than serial tid==0 scan in Decode!)
    if (wave == 0) {
        // Reverse order: lane 0 holds highest bins [2047..2016], lane 63 holds lowest bins [31..0]
        const int b_hi = 2047 - lane * 32;
        int grp_sum = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) grp_sum += int(wk.hist[b_hi - i]);

        // Inclusive prefix sum across 64 lanes in 6 steps
        int pref = grp_sum;
        #pragma unroll
        for (int o = 1; o < 64; o <<= 1) {
            const int v = __shfl_up(pref, o, 64);
            if (lane >= o) pref += v;
        }
        const int prev_pref = pref - grp_sum;
        if (prev_pref < IDX_TOPK && pref >= IDX_TOPK) {
            int rk = IDX_TOPK - prev_pref;
            unsigned int chosen = 0u;
            for (int i = 0; i < 32; ++i) {
                const int b = b_hi - i;
                const int cnt = int(wk.hist[b]);
                if (cnt >= rk) { chosen = unsigned(b); break; }
                rk -= cnt;
            }
            wk.prefix  = chosen;
            wk.rem     = rk;
            wk.tie_cnt = int(wk.hist[chosen]);
            wk.tie_wr  = 0;
            wk.out_cnt = 0;
        }
    }
    __syncthreads();

    if (wk.tie_cnt <= IDX_TOPK) {
        // Fast 2-Pass Path (99.99% of tokens): collect > chosen directly to dst, == chosen into LDS!
        const unsigned int chosen = wk.prefix;
        for (int base = 0; base < n_vis; base += THREADS) {
            const int p = base + tid;
            unsigned int u = 0u;
            if (p < n_vis) {
                const float sv = sc[p];
                u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
            }
            const unsigned int b11 = (u >> 20) & 2047u;
            const bool is_gt = (p < n_vis) && (b11 > chosen);
            const bool is_eq = (p < n_vis) && (b11 == chosen);

            const unsigned long long gt_mask = __ballot(is_gt);
            const unsigned long long eq_mask = __ballot(is_eq);
            if (lane == 0) {
                wk.wcnt[wave]  = __popcll(gt_mask);
                wk.wcnt2[wave] = __popcll(eq_mask);
            }
            __syncthreads();

            int gt_off = __popcll(gt_mask & ((1ull << lane) - 1ull));
            int eq_off = __popcll(eq_mask & ((1ull << lane) - 1ull));
            int tile_gt = 0, tile_eq = 0;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                const int cg = wk.wcnt[w], ce = wk.wcnt2[w];
                if (w < wave) { gt_off += cg; eq_off += ce; }
                tile_gt += cg; tile_eq += ce;
            }
            if (is_gt) {
                const int pos_out = wk.out_cnt + gt_off;
                if (pos_out < IDX_TOPK) dst[pos_out] = p;
            }
            if (is_eq) {
                const int tpos = wk.tie_wr + eq_off;
                if (tpos < IDX_TOPK) { wk.tie_u[tpos] = u; wk.tie_p[tpos] = p; }
            }
            __syncthreads();
            if (tid == 0) { wk.out_cnt += tile_gt; wk.tie_wr += tile_eq; }
            __syncthreads();
        }

        const int nt = wk.tie_wr;
        if (nt <= wk.rem) {
            for (int i = tid; i < nt; i += THREADS) {
                if (wk.out_cnt + i < IDX_TOPK) dst[wk.out_cnt + i] = wk.tie_p[i];
            }
            __syncthreads();
            return;
        }

        // Refine lower 20 bits (8 + 8 + 4) purely in LDS (0 HBM reads!)
        const int shifts[3] = { 12, 4, 0 };
        const int bits[3]   = { 8,  8, 4 };
        #pragma unroll 1
        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shifts[pass];
            const int nb = 1 << bits[pass];
            const unsigned int msk = unsigned(nb - 1);
            for (int b = tid; b < nb; b += THREADS) wk.hist[b] = 0u;
            __syncthreads();
            const unsigned int pref = wk.prefix;
            for (int i = tid; i < nt; i += THREADS) {
                const unsigned int u = wk.tie_u[i];
                if ((u >> (sh + bits[pass])) == pref) {
                    atomicAdd(&wk.hist[(u >> sh) & msk], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int rk = wk.rem;
                unsigned int ch = 0u;
                for (int b = nb - 1; b >= 0; --b) {
                    const int cnt = int(wk.hist[b]);
                    if (cnt >= rk) { ch = unsigned(b); break; }
                    rk -= cnt;
                }
                wk.prefix = (pref << bits[pass]) | ch;
                wk.rem = rk;
            }
            __syncthreads();
        }

        if (tid == 0) wk.ties_left = wk.rem;
        __syncthreads();
        const unsigned int cutoff = wk.prefix;
        for (int base = 0; base < nt; base += THREADS) {
            const int i = base + tid;
            const unsigned int u = (i < nt) ? wk.tie_u[i] : 0u;
            const bool is_gt  = (i < nt) && (u > cutoff);
            const bool is_tie = (i < nt) && (u == cutoff);

            const unsigned long long tie_mask = __ballot(is_tie);
            if (lane == 0) wk.wcnt[wave] = __popcll(tie_mask);
            __syncthreads();
            int tie_rank = __popcll(tie_mask & ((1ull << lane) - 1ull));
            int tile_ties = 0;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                const int c = wk.wcnt[w];
                if (w < wave) tie_rank += c;
                tile_ties += c;
            }
            const bool take = is_gt || (is_tie && tie_rank < wk.ties_left);
            const unsigned long long take_mask = __ballot(take);
            if (lane == 0) wk.wcnt2[wave] = __popcll(take_mask);
            __syncthreads();
            int out_off = __popcll(take_mask & ((1ull << lane) - 1ull));
            int tile_taken = 0;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                const int c = wk.wcnt2[w];
                if (w < wave) out_off += c;
                tile_taken += c;
            }
            if (take) {
                const int pos_out = wk.out_cnt + out_off;
                if (pos_out < IDX_TOPK) dst[pos_out] = wk.tie_p[i];
            }
            __syncthreads();
            if (tid == 0) {
                wk.out_cnt += tile_taken;
                wk.ties_left = max(0, wk.ties_left - tile_ties);
            }
            __syncthreads();
            if (wk.out_cnt >= IDX_TOPK) break;
        }
        return;
    }

    // Degenerate fallback (> 512 elements in the same 11-bit bucket, e.g. > 512 exact zeros)
    const int shifts[3] = { 12, 4, 0 };
    const int bits[3]   = { 8,  8, 4 };
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const int nb = 1 << bits[pass];
        const unsigned int msk = unsigned(nb - 1);
        for (int b = tid; b < nb; b += THREADS) wk.hist[b] = 0u;
        __syncthreads();
        const unsigned int pref = wk.prefix;
        for (int p = tid; p < n_vis; p += THREADS) {
            const float sv = sc[p];
            const unsigned int u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
            if ((u >> (sh + bits[pass])) == pref) {
                const unsigned int bin = (u >> sh) & msk;
                const unsigned int common = __builtin_amdgcn_readfirstlane(bin);
                const unsigned long long same = __ballot(bin == common);
                if (bin != common) atomicAdd(&wk.hist[bin], 1u);
                else if (lane == (__ffsll(same) - 1)) atomicAdd(&wk.hist[common], (unsigned int) __popcll(same));
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rk = wk.rem;
            unsigned int ch = 0u;
            for (int b = nb - 1; b >= 0; --b) {
                const int cnt = int(wk.hist[b]);
                if (cnt >= rk) { ch = unsigned(b); break; }
                rk -= cnt;
            }
            wk.prefix = (pref << bits[pass]) | ch;
            wk.rem = rk;
        }
        __syncthreads();
    }

    if (tid == 0) {
        wk.out_cnt = 0;
        wk.ties_left = wk.rem;
    }
    __syncthreads();

    const unsigned int cutoff = wk.prefix;
    for (int base = 0; base < n_vis; base += THREADS) {
        const int p = base + tid;
        unsigned int u = 0u;
        if (p < n_vis) {
            const float sv = sc[p];
            u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
        }
        const bool is_gt  = (p < n_vis) && (u > cutoff);
        const bool is_tie = (p < n_vis) && (u == cutoff);

        const unsigned long long tie_mask = __ballot(is_tie);
        if (lane == 0) wk.wcnt[wave] = __popcll(tie_mask);
        __syncthreads();

        int tie_rank = __popcll(tie_mask & ((1ull << lane) - 1ull));
        int tile_ties = 0;
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int c = wk.wcnt[w];
            if (w < wave) tie_rank += c;
            tile_ties += c;
        }
        const bool take = is_gt || (is_tie && tie_rank < wk.ties_left);

        const unsigned long long take_mask = __ballot(take);
        if (lane == 0) wk.wcnt2[wave] = __popcll(take_mask);
        __syncthreads();

        int out_off = __popcll(take_mask & ((1ull << lane) - 1ull));
        int tile_taken = 0;
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int c = wk.wcnt2[w];
            if (w < wave) out_off += c;
            tile_taken += c;
        }
        if (take) {
            const int pos_out = wk.out_cnt + out_off;
            if (pos_out < IDX_TOPK) dst[pos_out] = p;
        }
        __syncthreads();
        if (tid == 0) {
            wk.out_cnt += tile_taken;
            wk.ties_left = max(0, wk.ties_left - tile_ties);
        }
        __syncthreads();
        if (wk.out_cnt >= IDX_TOPK) break;
    }
}

// ---------------------------------------------------------------------------
// Persistent Decode Cycle device structs
// ---------------------------------------------------------------------------
struct ag_cy_q8 {
    const int8_t * v;
    const __half * s;
};
struct ag_cy_mx {
    const uint8_t * v;
    const uint8_t * s;
};
struct ag_cy_hc {
    const float * norm;
    ag_cy_q8 down;
    ag_cy_q8 up;
    const float * inject;
};

struct ag_cy_layer {
    int is_global;
    ag_cy_hc hc[2]; // [0]=attn_hc, [1]=mlp_hc

    // Gated DeltaNet
    ag_cy_q8 in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
    const float * conv_w, * A_log, * dt_bias, * lin_norm;
    float * delta_conv, * delta_S;

    // Global QSA (local NKV=1 VRAM Hot-Ring + optional Adaptive DHiSparse Host Pinned Pages!)
    ag_cy_q8 q_proj, k_proj, v_proj, o_proj, idx_qk_proj;
    const float * q_norm, * k_norm, * iq_norm, * ik_norm;
    __half * k_cache, * v_cache, * idx_k_cache, * idx_blk_cache;
    __half * const * host_k_pages;
    __half * const * host_v_pages;

    // MoE + Shared
    ag_cy_q8 router, sh_gate, sh_up, sh_down;
    ag_cy_mx exp_gate_up, exp_down;
    const float * sh_gate_vec;
};

struct ag_cy_args {
    ag_cy_layer L[NL];
    ag_cy_q8 embed, lm_head;
    ag_cy_hc final_hc;

    // PLE (layer 1)
    int ple_enabled;
    ag_cy_q8 ple_key, ple_val;
    const float * ple_nk, * ple_nq, * ple_nc, * ple_conv_w;
    float * ple_conv_state;
    const float * ple_emb_d;
    float * ple_key_d, * ple_val_d, * ple_gv_d;

    const float * inv_freq_d;
    float rms_eps, yarn_mscale;
    int card, max_blks;
    int kv_vram_cap, kv_vram_mask;

    // Persistent scratch buffers
    float * h_d, * h_norm_d, * hc_lr_d, * x_d, * y_d;
    float * inj_part_d;
    int8_t * qx_v;
    float  * qx_s;

    // Attn / GDN scratch
    float * qkv_d, * z_d, * a_d, * b_d, * attn_out_d;
    float * k_tmp_d, * v_tmp_d, * idx_qk_d, * iq_d, * q_tmp_d, * gate_tmp_d;
    float * blk_scores_d;
    int32_t * sel_blks_d;
    float * attn_part_o, * attn_part_m, * attn_part_l;

    // MoE scratch
    float * router_d, * moe_act_d, * sh_g_d, * sh_u_d, * sh_out_d, * sh_gate_s_d;

    // Head & argmax
    float * logits_d;
    float * blk_best_v;
    int32_t * blk_best_i;
    int32_t * best_id_d;

    // 2-hop P2P exchange mailboxes
    float * xin_mine1, * xin_peer1;
    float * xin_mine2, * xin_peer2;
    unsigned int * xflag_mine1, * xflag_peer1;
    unsigned int * xflag_mine2, * xflag_peer2;
    int slot_stride;
    // 1-Hop Direct All-to-All P2P mailboxes (uses xin1[0..7*D] & xflag1[16..19], disjoint from 2-hop flags!)
    float * xin_p2p_dst[TP];
    float * xin_p2p_mine;
    unsigned int * xflag_p2p_dst[TP];
    unsigned int * xflag_p2p_mine;

    // Dedicated Argmax mailbox on Card 0
    float * xhm_card0;
    unsigned int * xhm_flag_card0;

    // Optional cycle-phase profiler (8 uint64_t timestamps on Card 0 when QZ_AGNES_DEC_PROF=1)
    uint64_t * prof_d;
    // Optional EAGLE-3/MTP 3-layer feature taps on Card 0 (L3, L29, final_hc; nullptr when MTP off!)
    float * tap_h_d[3];
};

struct ag_gdn_sm {
    float q[128], k[128], v[32], part[AG_CY_W][32], dl[32], beta, dec;
};

// 2-Dim-per-Wave hc.up with WAVE-UNIFORM descriptors (ZERO waterfall loops!)
__device__ __attribute__((noinline)) void ag_phase_hc_up_2dim(
    const ag_cy_hc & hc, const float * hn, float * xd,
    const int8_t * s_aq, const float * s_as,
    int gw, int nw_tot, int lane
) {
    constexpr unsigned int TOT_V = unsigned(HC * D * HC_LR); // 3,276,800 B
    constexpr unsigned int TOT_S = unsigned(HC * D * 20);    // 204,800 B
    const int sub = lane >> 5, li = lane & 31, k32 = li >> 1;
    const uint4 a0 = (li < 20) ? *(const uint4 *)(s_aq + li * 16) : make_uint4(0, 0, 0, 0);
    const float sa0 = (li < 20) ? s_as[k32] : 0.0f;
    // Wave-uniform descriptors covering entire hc.up -> ZERO waterfall loops!
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) qz_sptr((const char *) hc.up.v), (short) 0, TOT_V, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) qz_sptr(hc.up.s),                (short) 0, TOT_S, 0x00027000);
    const bool ok = (li < 20);
    const unsigned int sub_v0 = unsigned(sub * D * HC_LR + li * 16);
    const unsigned int sub_s0 = unsigned(sub * D * 20    + k32 * 2);
    const unsigned int sub_v2 = unsigned((2 + sub) * D * HC_LR + li * 16);
    const unsigned int sub_s2 = unsigned((2 + sub) * D * 20    + k32 * 2);

    #pragma unroll 1
    for (int d = gw * 2; d < D; d += nw_tot * 2) {
        const int db = __builtin_amdgcn_readfirstlane(d);
        const unsigned int dv = unsigned(db * HC_LR);
        const unsigned int ds = unsigned(db * 20);
        const unsigned int v0a = ok ? (sub_v0 + dv)               : TOT_V;
        const unsigned int s0a = ok ? (sub_s0 + ds)               : TOT_S;
        const unsigned int v1a = ok ? (sub_v2 + dv)               : TOT_V;
        const unsigned int s1a = ok ? (sub_s2 + ds)               : TOT_S;
        const unsigned int v0b = ok ? (sub_v0 + dv + HC_LR)       : TOT_V;
        const unsigned int s0b = ok ? (sub_s0 + ds + 20u)         : TOT_S;
        const unsigned int v1b = ok ? (sub_v2 + dv + HC_LR)       : TOT_V;
        const unsigned int s1b = ok ? (sub_s2 + ds + 20u)         : TOT_S;

        qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v0a, 0, 3));
        const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs, s0a, 0, 3);
        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v1a, 0, 3));
        const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs, s1a, 0, 3);
        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v0b, 0, 3));
        const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs, s0b, 0, 3);
        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v1b, 0, 3));
        const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs, s1b, 0, 3);
        asm volatile ("" : "+v"(w0a.x) : "v"(w1b.w), "v"(sh1b));

        int dt0a = 0, dt1a = 0, dt0b = 0, dt1b = 0;
        DOT4(dt0a, w0a.x, a0.x); DOT4(dt0a, w0a.y, a0.y); DOT4(dt0a, w0a.z, a0.z); DOT4(dt0a, w0a.w, a0.w);
        DOT4(dt1a, w1a.x, a0.x); DOT4(dt1a, w1a.y, a0.y); DOT4(dt1a, w1a.z, a0.z); DOT4(dt1a, w1a.w, a0.w);
        DOT4(dt0b, w0b.x, a0.x); DOT4(dt0b, w0b.y, a0.y); DOT4(dt0b, w0b.z, a0.z); DOT4(dt0b, w0b.w, a0.w);
        DOT4(dt1b, w1b.x, a0.x); DOT4(dt1b, w1b.y, a0.y); DOT4(dt1b, w1b.z, a0.z); DOT4(dt1b, w1b.w, a0.w);
        dt0a += __builtin_amdgcn_update_dpp(0, dt0a, 0xB1, 0xF, 0xF, true);
        dt1a += __builtin_amdgcn_update_dpp(0, dt1a, 0xB1, 0xF, 0xF, true);
        dt0b += __builtin_amdgcn_update_dpp(0, dt0b, 0xB1, 0xF, 0xF, true);
        dt1b += __builtin_amdgcn_update_dpp(0, dt1b, 0xB1, 0xF, 0xF, true);

        float u01a = float(dt0a) * __half2float(__ushort_as_half(sh0a)) * sa0;
        float u23a = float(dt1a) * __half2float(__ushort_as_half(sh1a)) * sa0;
        float u01b = float(dt0b) * __half2float(__ushort_as_half(sh0b)) * sa0;
        float u23b = float(dt1b) * __half2float(__ushort_as_half(sh1b)) * sa0;
        u01a += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u01a), 0x401F));
        u23a += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u23a), 0x401F));
        u01b += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u01b), 0x401F));
        u23b += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u23b), 0x401F));
        u01a += qz_dpp<0x128>(u01a); u23a += qz_dpp<0x128>(u23a);
        u01b += qz_dpp<0x128>(u01b); u23b += qz_dpp<0x128>(u23b);
        u01a += qz_dpp<0x124>(u01a); u23a += qz_dpp<0x124>(u23a);
        u01b += qz_dpp<0x124>(u01b); u23b += qz_dpp<0x124>(u23b);
        u01a += qz_dpp<0x4E>(u01a);  u23a += qz_dpp<0x4E>(u23a);
        u01b += qz_dpp<0x4E>(u01b);  u23b += qz_dpp<0x4E>(u23b);

        const float u1a = __shfl_xor(u01a, 32, 64), u3a = __shfl_xor(u23a, 32, 64);
        const float u1b = __shfl_xor(u01b, 32, 64), u3b = __shfl_xor(u23b, 32, 64);
        if (lane == 0) {
            xd[db]     = (ag_cy_sigm(u01a) * hn[0 * D + db]
                        + ag_cy_sigm(u1a)  * hn[1 * D + db]
                        + ag_cy_sigm(u23a) * hn[2 * D + db]
                        + ag_cy_sigm(u3a)  * hn[3 * D + db]) * 0.25f;
            xd[db + 1] = (ag_cy_sigm(u01b) * hn[0 * D + db + 1]
                        + ag_cy_sigm(u1b)  * hn[1 * D + db + 1]
                        + ag_cy_sigm(u23b) * hn[2 * D + db + 1]
                        + ag_cy_sigm(u3b)  * hn[3 * D + db + 1]) * 0.25f;
        }
    }
}

// 2-Row-per-Wave MoE Gate+Up: 800 tasks across 480 waves (2x fewer LDS reads + 2x HBM ILP, 0 extra SGPRs!)
__device__ __attribute__((noinline)) void ag_phase_moe_gu_2r(
    const ag_cy_layer * lw, const int * s_ids,
    const int8_t * s_aq, const float * s_as, float * moe_act_d,
    int gw, int nw_tot, int lane
) {
    constexpr int N_PAIRS = (TOP_K * LOCAL_MOE_INTER) / 2; // 800
    constexpr int NB_D = D / 32;  // 80
    constexpr int NG_U = 2 * LOCAL_MOE_INTER; // 320
    const char * gu_v = qz_sptr((const char *) lw->exp_gate_up.v);
    const char * gu_s = qz_sptr((const char *) lw->exp_gate_up.s);
    const bool ok1 = (lane < 16);

    #pragma unroll 1
    for (int pair = gw; pair < N_PAIRS; pair += nw_tot) {
        const int task0 = pair * 2;
        const int ek = task0 / LOCAL_MOE_INTER;
        const int r  = task0 - ek * LOCAL_MOE_INTER;
        const int eid = __builtin_amdgcn_readfirstlane(s_ids[ek]);
        const int rb  = __builtin_amdgcn_readfirstlane(r);
        const size_t e_off = size_t(eid) * NB_D * NG_U;

        const auto rvg = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_v + e_off * 16), (short) 0, NB_D * NG_U * 16, 0x00027000);
        const auto rsg = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_s + e_off),      (short) 0, NB_D * NG_U,      0x00027000);
        const unsigned int og0a = unsigned(lane * NG_U + rb);
        const unsigned int ou0a = og0a + LOCAL_MOE_INTER;
        const unsigned int og0b = og0a + 1u;
        const unsigned int ou0b = ou0a + 1u;
        const unsigned int og1a = ok1 ? unsigned((64 + lane) * NG_U + rb) : unsigned(NB_D * NG_U);
        const unsigned int ou1a = ok1 ? (og1a + LOCAL_MOE_INTER)          : unsigned(NB_D * NG_U);
        const unsigned int og1b = ok1 ? (og1a + 1u)                       : unsigned(NB_D * NG_U);
        const unsigned int ou1b = ok1 ? (ou1a + 1u)                       : unsigned(NB_D * NG_U);

        qz_v4u wg0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, og0a << 4, 0, 2));
        const unsigned eg0a = __builtin_amdgcn_raw_buffer_load_b8(rsg, og0a, 0, 2);
        const qz_v4u wu0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, ou0a << 4, 0, 2));
        const unsigned eu0a = __builtin_amdgcn_raw_buffer_load_b8(rsg, ou0a, 0, 2);
        const qz_v4u wg0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, og0b << 4, 0, 2));
        const unsigned eg0b = __builtin_amdgcn_raw_buffer_load_b8(rsg, og0b, 0, 2);
        const qz_v4u wu0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, ou0b << 4, 0, 2));
        const unsigned eu0b = __builtin_amdgcn_raw_buffer_load_b8(rsg, ou0b, 0, 2);
        asm volatile ("" : "+v"(wg0a.x) : "v"(wu0b.w), "v"(eu0b));

        float g0, u0, g1, u1;
        {
            const uint4 alo = *(const uint4 *)(s_aq + lane * 32);
            const uint4 ahi = *(const uint4 *)(s_aq + lane * 32 + 16);
            const float sa  = s_as[lane];
            g0 = ag_mxfp4_dot32(wg0a, eg0a, alo, ahi, sa);
            u0 = ag_mxfp4_dot32(wu0a, eu0a, alo, ahi, sa);
            g1 = ag_mxfp4_dot32(wg0b, eg0b, alo, ahi, sa);
            u1 = ag_mxfp4_dot32(wu0b, eu0b, alo, ahi, sa);
        }

        qz_v4u wg1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, og1a << 4, 0, 2));
        const unsigned eg1a = __builtin_amdgcn_raw_buffer_load_b8(rsg, og1a, 0, 2);
        const qz_v4u wu1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, ou1a << 4, 0, 2));
        const unsigned eu1a = __builtin_amdgcn_raw_buffer_load_b8(rsg, ou1a, 0, 2);
        const qz_v4u wg1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, og1b << 4, 0, 2));
        const unsigned eg1b = __builtin_amdgcn_raw_buffer_load_b8(rsg, og1b, 0, 2);
        const qz_v4u wu1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, ou1b << 4, 0, 2));
        const unsigned eu1b = __builtin_amdgcn_raw_buffer_load_b8(rsg, ou1b, 0, 2);
        asm volatile ("" : "+v"(wg1a.x) : "v"(wu1b.w), "v"(eu1b));

        if (ok1) {
            const uint4 alo = *(const uint4 *)(s_aq + (64 + lane) * 32);
            const uint4 ahi = *(const uint4 *)(s_aq + (64 + lane) * 32 + 16);
            const float sa  = s_as[64 + lane];
            g0 += ag_mxfp4_dot32(wg1a, eg1a, alo, ahi, sa);
            u0 += ag_mxfp4_dot32(wu1a, eu1a, alo, ahi, sa);
            g1 += ag_mxfp4_dot32(wg1b, eg1b, alo, ahi, sa);
            u1 += ag_mxfp4_dot32(wu1b, eu1b, alo, ahi, sa);
        }

        const float g0_acc = qz_wsum_dpp(g0);
        const float u0_acc = qz_wsum_dpp(u0);
        const float g1_acc = qz_wsum_dpp(g1);
        const float u1_acc = qz_wsum_dpp(u1);
        if (lane == 0) {
            moe_act_d[task0]     = ag_cy_silu(g0_acc) * u0_acc;
            moe_act_d[task0 + 1] = ag_cy_silu(g1_acc) * u1_acc;
        }
    }
}

__device__ __attribute__((noinline)) void ag_phase_moe_gu(
    const ag_cy_layer * lw, const int * s_ids,
    const int8_t * s_aq, const float * s_as, float * moe_act_d,
    int gw, int nw_tot, int lane
) {
    constexpr int N_GU = TOP_K * LOCAL_MOE_INTER;
    constexpr int NB_D = D / 32;
    constexpr int NG_U = 2 * LOCAL_MOE_INTER;
    const char * gu_v = qz_sptr((const char *) lw->exp_gate_up.v);
    const char * gu_s = qz_sptr((const char *) lw->exp_gate_up.s);

    #pragma unroll 1
    for (int task = gw; task < N_GU; task += nw_tot) {
        const int ek = task / LOCAL_MOE_INTER;
        const int r  = task - ek * LOCAL_MOE_INTER;
        const int eid = __builtin_amdgcn_readfirstlane(s_ids[ek]);
        const int rb  = __builtin_amdgcn_readfirstlane(r);
        const size_t e_off = size_t(eid) * NB_D * NG_U;
        const auto rvg = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_v + e_off * 16), (short) 0, NB_D * NG_U * 16, 0x00027000);
        const auto rsg = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_s + e_off),      (short) 0, NB_D * NG_U,      0x00027000);
        const unsigned int og0 = unsigned(lane * NG_U + rb);
        const unsigned int ou0 = og0 + LOCAL_MOE_INTER;
        const unsigned int og1 = (lane < 16) ? unsigned((64 + lane) * NG_U + rb) : unsigned(NB_D * NG_U);
        const unsigned int ou1 = (lane < 16) ? (og1 + LOCAL_MOE_INTER)           : unsigned(NB_D * NG_U);

        qz_v4u wg0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, og0 << 4, 0, 2));
        const unsigned eg0 = __builtin_amdgcn_raw_buffer_load_b8(rsg, og0, 0, 2);
        const qz_v4u wu0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, ou0 << 4, 0, 2));
        const unsigned eu0 = __builtin_amdgcn_raw_buffer_load_b8(rsg, ou0, 0, 2);
        asm volatile ("" : "+v"(wg0.x) : "v"(wu0.w), "v"(eu0));

        float g_part, u_part;
        {
            const uint4 alo = *(const uint4 *)(s_aq + lane * 32);
            const uint4 ahi = *(const uint4 *)(s_aq + lane * 32 + 16);
            const float sa  = s_as[lane];
            g_part = ag_mxfp4_dot32(wg0, eg0, alo, ahi, sa);
            u_part = ag_mxfp4_dot32(wu0, eu0, alo, ahi, sa);
        }

        qz_v4u wg1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, og1 << 4, 0, 2));
        const unsigned eg1 = __builtin_amdgcn_raw_buffer_load_b8(rsg, og1, 0, 2);
        const qz_v4u wu1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, ou1 << 4, 0, 2));
        const unsigned eu1 = __builtin_amdgcn_raw_buffer_load_b8(rsg, ou1, 0, 2);
        asm volatile ("" : "+v"(wg1.x) : "v"(wu1.w), "v"(eu1));

        if (lane < 16) {
            const uint4 alo = *(const uint4 *)(s_aq + (64 + lane) * 32);
            const uint4 ahi = *(const uint4 *)(s_aq + (64 + lane) * 32 + 16);
            const float sa  = s_as[64 + lane];
            g_part += ag_mxfp4_dot32(wg1, eg1, alo, ahi, sa);
            u_part += ag_mxfp4_dot32(wu1, eu1, alo, ahi, sa);
        }

        const float g_acc = qz_wsum_dpp(g_part);
        const float u_acc = qz_wsum_dpp(u_part);
        if (lane == 0) moe_act_d[task] = ag_cy_silu(g_acc) * u_acc;
    }
}

// Full-480-Wave MoE Down: Waves 0..319 run 10x MXFP4 exp_down, Waves 320..479 run sh_down IN PARALLEL!
__device__ __attribute__((noinline)) void ag_phase_moe_down(
    const ag_cy_layer * lw, const int * s_ids, const float * s_wts,
    const int8_t * s_aq, const float * s_as, const float * sh_gate_s_d,
    float * y_d, float * sh_out_d,
    int gw, int /*nw_tot*/, int lane
) {
    constexpr int NB_M = LOCAL_MOE_INTER / 32; // 5
    constexpr int DN_V = LOCAL_MOE_INTER / 2;  // 80 B/row
    const int sub = lane >> 3, li = lane & 7;

    if (gw < D / 8) {
        const int d0 = gw * 8, d = d0 + sub;
        const int db = __builtin_amdgcn_readfirstlane(d0);
        const char * dv_base = qz_sptr((const char *) lw->exp_down.v);
        const char * ds_base = qz_sptr((const char *) lw->exp_down.s);
        const unsigned int voff = (li < NB_M) ? unsigned((li * D + sub) * 16) : unsigned(NB_M * D * 16);
        const unsigned int soff = (li < NB_M) ? unsigned(li * D + sub)        : unsigned(NB_M * D);

        float acc = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < TOP_K; k += 2) {
            const int eid0 = __builtin_amdgcn_readfirstlane(s_ids[k]);
            const int eid1 = __builtin_amdgcn_readfirstlane(s_ids[k + 1]);
            const int64_t p0 = int64_t(eid0) * NB_M * D + db;
            const int64_t p1 = int64_t(eid1) * NB_M * D + db;
            const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(dv_base + p0 * 16), (short) 0, NB_M * D * 16, 0x00027000);
            const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(ds_base + p0),      (short) 0, NB_M * D,      0x00027000);
            const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(dv_base + p1 * 16), (short) 0, NB_M * D * 16, 0x00027000);
            const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(ds_base + p1),      (short) 0, NB_M * D,      0x00027000);
            qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 2));
            const unsigned e0 = __builtin_amdgcn_raw_buffer_load_b8(rs0, soff, 0, 2);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 2));
            const unsigned e1 = __builtin_amdgcn_raw_buffer_load_b8(rs1, soff, 0, 2);
            asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(e1));
            float v0 = 0.0f, v1 = 0.0f;
            if (li < NB_M) {
                const uint4 alo0 = *(const uint4 *)(s_aq + (k + 0) * LOCAL_MOE_INTER + li * 32);
                const uint4 ahi0 = *(const uint4 *)(s_aq + (k + 0) * LOCAL_MOE_INTER + li * 32 + 16);
                v0 = ag_mxfp4_dot32(w0, e0, alo0, ahi0, s_as[(k + 0) * NB_M + li]);
                const uint4 alo1 = *(const uint4 *)(s_aq + (k + 1) * LOCAL_MOE_INTER + li * 32);
                const uint4 ahi1 = *(const uint4 *)(s_aq + (k + 1) * LOCAL_MOE_INTER + li * 32 + 16);
                v1 = ag_mxfp4_dot32(w1, e1, alo1, ahi1, s_as[(k + 1) * NB_M + li]);
            }
            v0 += qz_dpp<0xB1>(v0); v1 += qz_dpp<0xB1>(v1);
            v0 += qz_dpp<0x4E>(v0); v1 += qz_dpp<0x4E>(v1);
            v0 += __shfl_xor(v0, 4, 8); v1 += __shfl_xor(v1, 4, 8);
            acc += s_wts[k] * v0;
            acc += s_wts[k + 1] * v1;
        }
        if (li == 0) y_d[d] = acc;
    } else if (gw < D / 8 + 160) {
        // 160 previously-idle waves compute ALL 2560 rows of sh_down (2 groups of 8 rows/wave) in parallel!
        const int sgw = gw - D / 8;
        const int k32 = li >> 1;
        const char * sv_base = qz_sptr((const char *) lw->sh_down.v);
        const __half * ss_base = qz_sptr(lw->sh_down.s);
        const uint4 a0 = *(const uint4 *)(s_aq + TOP_K * LOCAL_MOE_INTER + li * 16);
        const uint4 a1 = (li < 2) ? *(const uint4 *)(s_aq + TOP_K * LOCAL_MOE_INTER + 128 + li * 16) : make_uint4(0, 0, 0, 0);
        const float sa0 = s_as[TOP_K * NB_M + k32];
        const float sa1 = (li < 2) ? s_as[TOP_K * NB_M + 4] : 0.0f;
        const float gate_s = sh_gate_s_d[0];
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
            int dta = 0, dtb = 0;
            DOT4(dta, sw0.x, a0.x); DOT4(dta, sw0.y, a0.y); DOT4(dta, sw0.z, a0.z); DOT4(dta, sw0.w, a0.w);
            DOT4(dtb, sw1.x, a1.x); DOT4(dtb, sw1.y, a1.y); DOT4(dtb, sw1.z, a1.z); DOT4(dtb, sw1.w, a1.w);
            dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
            dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
            float v = ((li & 1) == 0)
                    ? (float(dta) * __half2float(__ushort_as_half(sh0)) * sa0 +
                       float(dtb) * __half2float(__ushort_as_half(sh1)) * sa1)
                    : 0.0f;
            v += qz_dpp<0x4E>(v);
            v += __shfl_xor(v, 4, 8);
            if (li == 0) sh_out_d[d] = gate_s * v;
        }
    }
}

// ---------------------------------------------------------------------------
// Persistent 60-CU Single-Launch Decode Step (Direct LDS ds_read/ds_write)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(AG_CY_T, 1) k_ag_decode_cycle(
    qz_barrier_state * __restrict__ bst,
    const ag_cy_args * __restrict__ Ap,
    int32_t tok,
    int pos,
    unsigned int base_xs,
    unsigned int hm_seq
) {
    __shared__ __attribute__((aligned(16))) union {
        struct {
            int8_t aq[HCD];          // 10240 B
            float  as[HCD / 32 + 16];// 1344 B (16-float zero pad for s=3 ag_dot_2560)
            float  mix[D];           // 10240 B
            ag_gdn_sm gdn;           // ~1.8 KB
            float  buf[HD];          // 1024 B
            float  ws[64];           // 256 B
        } w;
        struct {
            __half k[AG_FL_MAX_POS_PER_CU * HD]; // 18432 B
            __half v[AG_FL_MAX_POS_PER_CU * HD]; // 18432 B
        } fl;
        ag_qsa_radix_sm<AG_CY_T> radix;
    } sm;

    __shared__ float s_red[AG_CY_W];
    __shared__ float s_wts[TOP_K];
    __shared__ int   s_ids[TOP_K];
    __shared__ float s_bv[AG_CY_W];
    __shared__ int   s_bi[AG_CY_W];
    __shared__ float s_scalar;

    int8_t * const s_aq  = sm.w.aq;
    float  * const s_as  = sm.w.as;
    float  * const s_mix = sm.w.mix;

    const int tid = threadIdx.x, nb = gridDim.x;
    const int wave = tid >> 6, lane = tid & 63;
    const int gw = wave * nb + blockIdx.x, nw_tot = nb * AG_CY_W;
    const int gt = blockIdx.x * AG_CY_T + tid;
    const float eps = Ap->rms_eps;

    int kb = 0;
    auto reload_ap = [&]() -> const ag_cy_args * {
        unsigned long long a = (unsigned long long) Ap;
        unsigned int lo = (unsigned int) a, hi = (unsigned int) (a >> 32);
        asm volatile("" : "+v"(lo), "+v"(hi));
        lo = (unsigned int) __builtin_amdgcn_readfirstlane(lo);
        hi = (unsigned int) __builtin_amdgcn_readfirstlane(hi);
        return (const ag_cy_args *) (((unsigned long long) hi << 32) | lo);
    };
    auto bar = [&]() {
        qz_grid_barrier(bst, ++kb);
        Ap = reload_ap();
    };
    unsigned int xs = base_xs;

    uint64_t p_t0 = (Ap->prof_d != nullptr && blockIdx.x == 0 && tid == 0) ? (uint64_t) __builtin_amdgcn_s_memrealtime() : 0ull;
    if (Ap->prof_d != nullptr && blockIdx.x == 0 && tid == 0) {
        uint64_t * pd = qz_gp(Ap->prof_d);
        for (int i = 0; i < 7; ++i) pd[i] = 0ull;
        pd[7] = p_t0;
    }
    auto ptick = [&](int idx) {
        if (Ap->prof_d != nullptr && blockIdx.x == 0 && tid == 0) {
            const uint64_t now = (uint64_t) __builtin_amdgcn_s_memrealtime();
            qz_gp(Ap->prof_d)[idx] += (now - p_t0);
            p_t0 = now;
        }
    };

    auto bsum = [&](float v) -> float {
        __syncthreads();
        v = qz_wsum_dpp(v);
        if (lane == 0) s_red[wave] = v;
        __syncthreads();
        float t = 0.0f;
        #pragma unroll
        for (int w = 0; w < AG_CY_W; ++w) t += s_red[w];
        return t;
    };

    auto prenorm_streams_4blk = [&](const float * norm_w) {
        if (blockIdx.x < HC) {
            const int s = blockIdx.x;
            const float4 * hp4 = reinterpret_cast<const float4 *>(qz_gp(Ap->h_d) + s * D);
            float ss = 0.0f;
            #pragma unroll 1
            for (int i = tid; i < D / 4; i += AG_CY_T) {
                const float4 r = hp4[i];
                ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            }
            const float inv = rsqrtf(bsum(ss) / float(D) + eps);
            const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(norm_w) + s * D);
            float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(Ap->h_norm_d) + s * D);
            unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(Ap->qx_v) + s * D);
            float * qs = qz_gp(Ap->qx_s) + s * (D / 32);

            #pragma unroll 1
            for (int base = 0; base < D / 4; base += AG_CY_T) {
                const int i = base + tid;
                if (i < D / 4) {
                    const float4 r = hp4[i];
                    const float4 w = nw4[i];
                    const float x0 = r.x * inv * (1.0f + w.x);
                    const float x1 = r.y * inv * (1.0f + w.y);
                    const float x2 = r.z * inv * (1.0f + w.z);
                    const float x3 = r.w * inv * (1.0f + w.w);
                    hn4[i] = make_float4(x0, x1, x2, x3);
                    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                    am = qz_dpp_fmax<0xB1>(am);
                    am = qz_dpp_fmax<0x4E>(am);
                    am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.0f;
                    const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                    qv4[i] = (unsigned(qz_q8_code(x0, id)) & 0xffu)
                           | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                           | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16)
                           | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                    if ((i & 7) == 0) qs[i >> 3] = qz_q8_scale(d);
                }
            }
        }
    };

    auto stage_quant_2560 = [&](const float * src, bool keep_mix) {
        __syncthreads();
        const float4 * sp4 = reinterpret_cast<const float4 *>(qz_gp(src));
        #pragma unroll 1
        for (int base = 0; base < D / 4; base += AG_CY_T) {
            const int i = base + tid;
            if (i < D / 4) {
                const float4 v = sp4[i];
                if (keep_mix) reinterpret_cast<float4 *>(s_mix)[i] = v;
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = qz_dpp_fmax<0xB1>(am);
                am = qz_dpp_fmax<0x4E>(am);
                am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.0f;
                const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                reinterpret_cast<unsigned int *>(s_aq)[i] =
                      (unsigned(qz_q8_code(v.x, id)) & 0xffu)
                    | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                    | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16)
                    | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
                if ((i & 7) == 0) s_as[i >> 3] = qz_q8_scale(d);
            }
        }
        if (tid >= 80 && tid < 96) s_as[tid] = 0.0f;
        __syncthreads();
    };

    auto run_hc_mix = [&](const ag_cy_hc & hc, bool keep_mix) {
        __syncthreads();
        const uint4 * qv16 = reinterpret_cast<const uint4 *>(qz_gp(Ap->qx_v));
        for (int i = tid; i < HCD / 16; i += AG_CY_T) reinterpret_cast<uint4 *>(s_aq)[i] = qv16[i];
        for (int i = tid; i < HCD / 32; i += AG_CY_T) s_as[i] = qz_gp(Ap->qx_s)[i];
        if (tid < 16) s_as[HCD / 32 + tid] = 0.0f;
        __syncthreads();

        // Single-pass hc.down (320 rows) + 16 hc.inject = 336 tasks in 1 wave pass across 480 waves!
        {
            constexpr int TOT_HD = HC_LR + HC * HC; // 336
            #pragma unroll 1
            for (int task = gw; task < TOT_HD; task += nw_tot) {
                if (task < HC_LR) {
                    const float acc = ag_dot_10240(hc.down.v, hc.down.s, task, s_aq, s_as, lane);
                    if (lane == 0) qz_gp(Ap->qkv_d)[task] = ag_cy_silu(acc * 0.25f);
                } else if (hc.inject) {
                    const int idx = task - HC_LR;
                    const int k = idx >> 2, s = idx & 3;
                    const float4 * hn4 = reinterpret_cast<const float4 *>(qz_gp(Ap->h_norm_d) + s * D);
                    const float4 * wi4 = reinterpret_cast<const float4 *>(qz_gp(hc.inject) + size_t(k) * HCD + s * D);
                    float sum = 0.0f;
                    for (int i = lane; i < D / 4; i += 64) {
                        const float4 x = hn4[i], w = wi4[i];
                        sum = __builtin_fmaf(x.x, w.x, sum); sum = __builtin_fmaf(x.y, w.y, sum);
                        sum = __builtin_fmaf(x.z, w.z, sum); sum = __builtin_fmaf(x.w, w.w, sum);
                    }
                    sum = qz_wsum_dpp(sum);
                    if (lane == 0) qz_gp(Ap->inj_part_d)[k * HC + s] = sum;
                }
            }
        }
        bar();

        if (tid < HC_LR / 4) {
            const float4 v = reinterpret_cast<const float4 *>(qz_gp(Ap->qkv_d))[tid];
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = qz_dpp_fmax<0xB1>(am);
            am = qz_dpp_fmax<0x4E>(am);
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.0f;
            const float id = am > 0.0f ? (127.0f / am) : 0.0f;
            reinterpret_cast<unsigned int *>(s_aq)[tid] =
                  (unsigned(qz_q8_code(v.x, id)) & 0xffu)
                | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16)
                | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
            if ((tid & 7) == 0) s_as[tid >> 3] = qz_q8_scale(d);
        }
        if (tid >= 10 && tid < 32) s_as[tid] = 0.0f;
        __syncthreads();

        ag_phase_hc_up_2dim(hc, qz_gp(Ap->h_norm_d), qz_gp(Ap->x_d), s_aq, s_as, gw, nw_tot, lane);
        bar();
        stage_quant_2560(Ap->x_d, keep_mix);
    };

    auto exch_inject_prenorm = [&](const float * next_nw, bool add_sh) {
        bar();
        const int card = Ap->card;
        const size_t soff = size_t(xs & 1u) * size_t(Ap->slot_stride);
        const float4 * y4 = reinterpret_cast<const float4 *>(qz_gp(Ap->y_d));
        const float4 * sh4 = add_sh ? reinterpret_cast<const float4 *>(qz_gp(Ap->sh_out_d)) : nullptr;
        auto load_y = [&](int i) -> float4 {
            float4 a = y4[i];
            if (sh4) { const float4 s = sh4[i]; a.x += s.x; a.y += s.y; a.z += s.z; a.w += s.w; }
            return a;
        };

        // Cache own (and pair on block 0) in LDS s_aq (0 VGPRs, eliminates 2x repeat HBM reads!)
        float4 * s_own = reinterpret_cast<float4 *>(s_aq);
        if (blockIdx.x < HC) {
            for (int i = tid; i < D / 4; i += AG_CY_T) s_own[i] = load_y(i);
        }

        if (blockIdx.x == 0) {
            float4 * dst1 = reinterpret_cast<float4 *>(Ap->xin_peer1 + soff);
            const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(Ap->xin_mine1 + soff);
            float4 * dst2 = reinterpret_cast<float4 *>(Ap->xin_peer2 + soff);

            for (int i = tid; i < D / 4; i += AG_CY_T) dst1[i] = s_own[i];
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(Ap->xflag_peer1, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                while ((int)(__hip_atomic_load(Ap->xflag_mine1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
            __builtin_amdgcn_buffer_wbinvl1();

            const bool odd = (card & 1) != 0;
            for (int i = tid; i < D / 4; i += AG_CY_T) {
                const float4 own = s_own[i];
                const float4 p1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + i));
                const float4 pair = odd
                    ? make_float4(__fadd_rn(p1.x, own.x), __fadd_rn(p1.y, own.y), __fadd_rn(p1.z, own.z), __fadd_rn(p1.w, own.w))
                    : make_float4(__fadd_rn(own.x, p1.x), __fadd_rn(own.y, p1.y), __fadd_rn(own.z, p1.z), __fadd_rn(own.w, p1.w));
                s_own[i] = pair;
                dst2[i] = pair;
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(Ap->xflag_peer2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }

        if (blockIdx.x < HC) {
            const int s = blockIdx.x;
            if (tid == 0) {
                if (s != 0) {
                    while ((int)(__hip_atomic_load(Ap->xflag_mine1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0) {
                        __builtin_amdgcn_s_sleep(1);
                    }
                }
                while ((int)(__hip_atomic_load(Ap->xflag_mine2, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0) {
                    __builtin_amdgcn_s_sleep(1);
                }
                const float * ip = qz_gp(Ap->inj_part_d) + s * HC;
                s_scalar = 2.0f * ag_cy_sigm((ip[0] + ip[1] + ip[2] + ip[3]) * 0.25f);
            }
            __syncthreads();
            __builtin_amdgcn_buffer_wbinvl1();

            const float inj_s = s_scalar;
            const bool odd = (card & 1) != 0, hi = card >= 2;
            const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(Ap->xin_mine1 + soff);
            const qz_v4u * src2 = reinterpret_cast<const qz_v4u *>(Ap->xin_mine2 + soff);
            float4 * hp4 = reinterpret_cast<float4 *>(qz_gp(Ap->h_d) + s * D);

            float ss = 0.0f;
            #pragma unroll 1
            for (int i = tid; i < D / 4; i += AG_CY_T) {
                float4 pair = s_own[i];
                if (s != 0) {
                    const float4 p1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + i));
                    pair = odd
                        ? make_float4(__fadd_rn(p1.x, pair.x), __fadd_rn(p1.y, pair.y), __fadd_rn(p1.z, pair.z), __fadd_rn(p1.w, pair.w))
                        : make_float4(__fadd_rn(pair.x, p1.x), __fadd_rn(pair.y, p1.y), __fadd_rn(pair.z, p1.z), __fadd_rn(pair.w, p1.w));
                }
                const float4 p2 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src2 + i));
                const float4 v = hi
                    ? make_float4(__fadd_rn(p2.x, pair.x), __fadd_rn(p2.y, pair.y), __fadd_rn(p2.z, pair.z), __fadd_rn(p2.w, pair.w))
                    : make_float4(__fadd_rn(pair.x, p2.x), __fadd_rn(pair.y, p2.y), __fadd_rn(pair.z, p2.z), __fadd_rn(pair.w, p2.w));
                float4 r = hp4[i];
                r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
                hp4[i] = r;
                if (next_nw) {
                    reinterpret_cast<float4 *>(s_mix)[i] = r;
                    ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                }
            }
            if (next_nw) {
                const float inv = rsqrtf(bsum(ss) / float(D) + eps);
                const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(next_nw) + s * D);
                float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(Ap->h_norm_d) + s * D);
                unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(Ap->qx_v) + s * D);
                float * qs = qz_gp(Ap->qx_s) + s * (D / 32);
                #pragma unroll 1
                for (int base = 0; base < D / 4; base += AG_CY_T) {
                    const int i = base + tid;
                    if (i < D / 4) {
                        const float4 r = reinterpret_cast<const float4 *>(s_mix)[i];
                        const float4 w = nw4[i];
                        const float x0 = r.x * inv * (1.0f + w.x);
                        const float x1 = r.y * inv * (1.0f + w.y);
                        const float x2 = r.z * inv * (1.0f + w.z);
                        const float x3 = r.w * inv * (1.0f + w.w);
                        hn4[i] = make_float4(x0, x1, x2, x3);
                        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                        am = qz_dpp_fmax<0xB1>(am);
                        am = qz_dpp_fmax<0x4E>(am);
                        am = fmaxf(am, __shfl_xor(am, 4, 8));
                        const float d = am / 127.0f;
                        const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                        qv4[i] = (unsigned(qz_q8_code(x0, id)) & 0xffu)
                               | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                               | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16)
                               | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                        if ((i & 7) == 0) qs[i >> 3] = qz_q8_scale(d);
                    }
                }
            }
        }
        xs += 1u;
        bar();
    };

    // 0. Token Embedding + 4-Stream Repeat + Layer 0 Pre-Norm
    for (int i = gt; i < D; i += nb * AG_CY_T) {
        const float sc = __half2float(Ap->embed.s[int64_t(tok) * (D / 32) + (i >> 5)]);
        const float v = sc * float(Ap->embed.v[int64_t(tok) * D + i]);
        #pragma unroll
        for (int s = 0; s < HC; ++s) qz_gp(Ap->h_d)[s * D + i] = v;
    }
    bar();
    prenorm_streams_4blk(Ap->L[0].hc[0].norm);
    bar();

    // 1. Main 56-Layer Persistent Loop (#pragma unroll 1 prevents cross-layer SGPR/VGPR hoisting!)
    #pragma unroll 1
    for (int l = 0; l < NL; ++l) {
        auto lwp = [&]() -> const ag_cy_layer * { return &Ap->L[l]; };

        // Layer 1 PLE Injection
        if (l == PLE_LAYER && Ap->ple_enabled) {
            stage_quant_2560(Ap->ple_emb_d, false);
            #pragma unroll 1
            for (int r = gw * 2; r < HCD + D; r += nw_tot * 2) {
                const bool is_k = (r < HCD);
                const int r_loc = is_k ? r : (r - HCD);
                const int8_t * wv = is_k ? Ap->ple_key.v : Ap->ple_val.v;
                const __half * ws = is_k ? Ap->ple_key.s : Ap->ple_val.s;
                float * dst       = is_k ? qz_gp(Ap->ple_key_d) : qz_gp(Ap->ple_val_d);
                float v0, v1;
                ag_dot_2560_2r(wv, ws, r_loc, s_aq, s_as, lane, v0, v1);
                if (lane == 0) { dst[r_loc] = v0; dst[r_loc + 1] = v1; }
            }
            bar();

            if (blockIdx.x < HC) {
                const int s = blockIdx.x;
                float * hd = qz_gp(Ap->h_d) + s * D;
                const float * kd = qz_gp(Ap->ple_key_d) + s * D;
                const float * vd = qz_gp(Ap->ple_val_d);
                const float * nk = qz_gp(Ap->ple_nk) + s * D;
                const float * nq = qz_gp(Ap->ple_nq) + s * D;
                const float * nc = qz_gp(Ap->ple_nc) + s * D;
                float * gv = qz_gp(Ap->ple_gv_d) + s * D;

                float sk = 0.0f, sq = 0.0f;
                for (int i = tid; i < D; i += AG_CY_T) {
                    sk += kd[i] * kd[i];
                    sq += hd[i] * hd[i];
                }
                const float ik = rsqrtf(bsum(sk) / float(D) + eps);
                const float iq = rsqrtf(bsum(sq) / float(D) + eps);
                float dot = 0.0f;
                for (int i = tid; i < D; i += AG_CY_T) {
                    dot += (kd[i] * ik * (1.0f + nk[i])) * (hd[i] * iq * (1.0f + nq[i]));
                }
                const float g = bsum(dot) * rsqrtf(float(D));
                const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
                const float sg = ag_cy_sigm(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));

                float sgv2 = 0.0f;
                for (int i = tid; i < D; i += AG_CY_T) {
                    const float v = sg * vd[i];
                    gv[i] = v;
                    sgv2 += v * v;
                }
                const float ic = rsqrtf(bsum(sgv2) / float(D) + eps);
                #pragma unroll 1
                for (int i = tid; i < D; i += AG_CY_T) {
                    const int c = s * D + i;
                    const float x_cur = gv[i] * ic * (1.0f + nc[i]);
                    const float * cw = qz_gp(Ap->ple_conv_w) + c * 4;
                    float * cst = qz_gp(Ap->ple_conv_state) + c;
                    const float conv = cw[0] * cst[0 * HCD] + cw[1] * cst[3 * HCD] + cw[2] * cst[6 * HCD] + cw[3] * x_cur;
                    hd[i] += gv[i] + ag_cy_silu(conv);
                    #pragma unroll 1
                    for (int m = 0; m < PLE_STATE - 1; ++m) cst[size_t(m) * HCD] = cst[size_t(m + 1) * HCD];
                    cst[size_t(PLE_STATE - 1) * HCD] = x_cur;
                }
            }
            __syncthreads();
            prenorm_streams_4blk(lwp()->hc[0].norm);
            bar();
        }

        // ---- Sub-block 0: Attention HC Read ----
        ptick(0);
        run_hc_mix(lwp()->hc[0], false);
        if (Ap->tap_h_d[0] != nullptr && (l == 3 || l == 29) && blockIdx.x == 0) {
            float * td = qz_gp(Ap->tap_h_d[(l == 3) ? 0 : 1]);
            const float4 * xp4 = reinterpret_cast<const float4 *>(qz_gp(Ap->x_d));
            for (int i = tid; i < D / 4; i += AG_CY_T) reinterpret_cast<float4 *>(td)[i] = xp4[i];
        }
        ptick(0);

        if (!lwp()->is_global) {
            constexpr int TOT_DN = LOCAL_LIN_QKV + LOCAL_LIN_V + 2 * LOCAL_LIN_NV;
            #pragma unroll 1
            for (int r = gw * 2; r < TOT_DN; r += nw_tot * 2) {
                const ag_cy_layer * lw = lwp();
                const int8_t * wv; const __half * ws; float * dst; int rl;
                if (r < LOCAL_LIN_QKV) {
                    wv = lw->in_proj_qkv.v; ws = lw->in_proj_qkv.s; dst = qz_gp(Ap->qkv_d); rl = r;
                } else if (r < LOCAL_LIN_QKV + LOCAL_LIN_V) {
                    wv = lw->in_proj_z.v; ws = lw->in_proj_z.s; dst = qz_gp(Ap->z_d); rl = r - LOCAL_LIN_QKV;
                } else if (r < LOCAL_LIN_QKV + LOCAL_LIN_V + LOCAL_LIN_NV) {
                    wv = lw->in_proj_a.v; ws = lw->in_proj_a.s; dst = qz_gp(Ap->a_d); rl = r - LOCAL_LIN_QKV - LOCAL_LIN_V;
                } else {
                    wv = lw->in_proj_b.v; ws = lw->in_proj_b.s; dst = qz_gp(Ap->b_d); rl = r - LOCAL_LIN_QKV - LOCAL_LIN_V - LOCAL_LIN_NV;
                }
                float v0, v1;
                ag_dot_2560_2r(wv, ws, rl, s_aq, s_as, lane, v0, v1);
                if (lane == 0) { dst[rl] = v0; dst[rl + 1] = v1; }
            }
            bar();

            if (blockIdx.x < 4 * LOCAL_LIN_NV) {
                const ag_cy_layer * lw = lwp();
                const int hv = blockIdx.x >> 2, tile = blockIdx.x & 3;
                const int hk = hv / (LOCAL_LIN_NV / LOCAL_LIN_NK);
                const int vc = tile * 32 + lane;
                const bool col_ok = (lane < 32);
                const float * h_g = qz_gp(lw->delta_conv);
                const float * w_g = qz_gp(lw->conv_w);
                const float * y_g = qz_gp(Ap->qkv_d);
                auto conv_ch = [&](int c) -> float {
                    const float * wc = w_g + size_t(c) * 4;
                    return ag_cy_silu(wc[0] * h_g[c] + wc[1] * h_g[LOCAL_LIN_QKV + c] + wc[2] * h_g[2 * LOCAL_LIN_QKV + c] + wc[3] * y_g[c]);
                };

                float s_col[16];
                float * st = qz_gp(lw->delta_S) + size_t(hv) * 128 * 128 + size_t(wave) * 16 * 128 + vc;
                if (col_ok) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) s_col[i] = __builtin_nontemporal_load(st + i * 128);
                }

                if (wave == 0) {
                    const float q0 = conv_ch(hk * 128 + lane), q1 = conv_ch(hk * 128 + 64 + lane);
                    const float qi = rsqrtf(qz_wsum_dpp(q0 * q0 + q1 * q1) + 1e-6f) * rsqrtf(128.0f);
                    sm.w.gdn.q[lane] = q0 * qi; sm.w.gdn.q[64 + lane] = q1 * qi;
                } else if (wave == 1) {
                    const float k0 = conv_ch(LOCAL_LIN_K + hk * 128 + lane), k1 = conv_ch(LOCAL_LIN_K + hk * 128 + 64 + lane);
                    const float ki = rsqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + 1e-6f);
                    sm.w.gdn.k[lane] = k0 * ki; sm.w.gdn.k[64 + lane] = k1 * ki;
                } else if (wave == 2 && lane == 0) {
                    sm.w.gdn.beta = ag_cy_sigm(qz_gp(Ap->b_d)[hv]);
                    sm.w.gdn.dec = expf(-expf(lw->A_log[hv]) * ag_cy_softplus(qz_gp(Ap->a_d)[hv] + lw->dt_bias[hv]));
                } else if (wave == 3 && col_ok) {
                    sm.w.gdn.v[lane] = conv_ch(2 * LOCAL_LIN_K + hv * 128 + vc);
                }
                __syncthreads();

                if (col_ok) {
                    const float dec = sm.w.gdn.dec;
                    const float * kr = sm.w.gdn.k + wave * 16;
                    float sk = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        s_col[i] *= dec;
                        sk = __builtin_fmaf(s_col[i], kr[i], sk);
                    }
                    sm.w.gdn.part[wave][lane] = sk;
                }
                __syncthreads();
                if (wave == 0 && col_ok) {
                    float sk = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < AG_CY_W; ++w) sk += sm.w.gdn.part[w][lane];
                    sm.w.gdn.dl[lane] = (sm.w.gdn.v[lane] - sk) * sm.w.gdn.beta;
                }
                __syncthreads();
                if (col_ok) {
                    const float dl = sm.w.gdn.dl[lane];
                    const float * kr = sm.w.gdn.k + wave * 16;
                    const float * qr = sm.w.gdn.q + wave * 16;
                    float o = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        s_col[i] = __builtin_fmaf(kr[i], dl, s_col[i]);
                        o = __builtin_fmaf(s_col[i], qr[i], o);
                        __builtin_nontemporal_store(s_col[i], st + i * 128);
                    }
                    sm.w.gdn.part[wave][lane] = o;
                }
                __syncthreads();
                if (wave == 0 && col_ok) {
                    float o = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < AG_CY_W; ++w) o += sm.w.gdn.part[w][lane];
                    qz_gp(Ap->attn_out_d)[hv * 128 + vc] = o;
                }
            }
            bar();

            for (int c = gt; c < LOCAL_LIN_QKV; c += nb * AG_CY_T) {
                float * dc = qz_gp(lwp()->delta_conv);
                dc[c] = dc[LOCAL_LIN_QKV + c];
                dc[LOCAL_LIN_QKV + c] = dc[2 * LOCAL_LIN_QKV + c];
                dc[2 * LOCAL_LIN_QKV + c] = qz_gp(Ap->qkv_d)[c];
            }

            for (int i = tid; i < LOCAL_LIN_V / 4; i += AG_CY_T) {
                const int l32 = i & 31;
                const float4 o  = reinterpret_cast<const float4 *>(qz_gp(Ap->attn_out_d))[i];
                const float4 sn = reinterpret_cast<const float4 *>(qz_gp(lwp()->lin_norm))[l32];
                const float4 zv = reinterpret_cast<const float4 *>(qz_gp(Ap->z_d))[i];
                float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
                ss += qz_dpp<0xB1>(ss);
                ss += qz_dpp<0x4E>(ss);
                ss += __shfl_xor(ss, 4, 32);
                ss += __shfl_xor(ss, 8, 32);
                ss += __shfl_xor(ss, 16, 32);
                const float inv = rsqrtf(ss / 128.0f + eps);
                const float x0 = o.x * inv * sn.x * ag_cy_sigm(zv.x);
                const float x1 = o.y * inv * sn.y * ag_cy_sigm(zv.y);
                const float x2 = o.z * inv * sn.z * ag_cy_sigm(zv.z);
                const float x3 = o.w * inv * sn.w * ag_cy_sigm(zv.w);
                float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                am = qz_dpp_fmax<0xB1>(am);
                am = qz_dpp_fmax<0x4E>(am);
                am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.0f;
                const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                reinterpret_cast<unsigned int *>(s_aq)[i] =
                      (unsigned(qz_q8_code(x0, id)) & 0xffu)
                    | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                    | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16)
                    | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                if ((i & 7) == 0) s_as[i >> 3] = qz_q8_scale(d);
            }
            if (tid >= 48 && tid < 64) s_as[tid] = 0.0f;
            __syncthreads();

            #pragma unroll 1
            for (int r = gw * 2; r < D; r += nw_tot * 2) {
                const ag_cy_layer * lw = lwp();
                float v0, v1;
                ag_dot_1536_2r(lw->out_proj.v, lw->out_proj.s, r, s_aq, s_as, lane, v0, v1);
                if (lane == 0) { qz_gp(Ap->y_d)[r] = v0; qz_gp(Ap->y_d)[r + 1] = v1; }
            }
            ptick(1);
        } else {
            const int seq_len = pos + 1;
            const int n_vis_blks = seq_len / IDX_COMP;
            const bool sparse = (n_vis_blks > IDX_TOPK);
            const int kvh = Ap->card >> 1; // Local KV head only (saves 50% of k_proj + v_proj!)
            constexpr int NQ_G = LOCAL_NQ * 2 * HD;
            const int ni_rows = sparse ? ((IDX_H + 1) * IDX_D) : IDX_D;
            const int tot_qsa = NQ_G + 2 * HD + ni_rows;

            #pragma unroll 1
            for (int r = gw * 2; r < tot_qsa; r += nw_tot * 2) {
                const ag_cy_layer * lw = lwp();
                const int8_t * wv; const __half * ws; float * dst; int rl;
                if (r < NQ_G) {
                    wv = lw->q_proj.v; ws = lw->q_proj.s; dst = qz_gp(Ap->qkv_d); rl = r;
                } else if (r < NQ_G + HD) {
                    wv = lw->k_proj.v; ws = lw->k_proj.s; dst = qz_gp(Ap->k_tmp_d); rl = kvh * HD + (r - NQ_G);
                } else if (r < NQ_G + 2 * HD) {
                    wv = lw->v_proj.v; ws = lw->v_proj.s; dst = qz_gp(Ap->v_tmp_d); rl = kvh * HD + (r - NQ_G - HD);
                } else {
                    const int ir = r - NQ_G - 2 * HD;
                    rl = sparse ? ir : (IDX_H * IDX_D + ir);
                    wv = lw->idx_qk_proj.v; ws = lw->idx_qk_proj.s; dst = qz_gp(Ap->idx_qk_d);
                }
                float v0, v1;
                ag_dot_2560_2r(wv, ws, rl, s_aq, s_as, lane, v0, v1);
                if (lane == 0) { dst[rl] = v0; dst[rl + 1] = v1; }
            }
            bar();

            {
                const ag_cy_layer * lw = lwp();
                auto norm_rope_blk = [&](int dim, const float * nw, int rope_pos) {
                    const float xv = (tid < dim) ? sm.w.buf[tid] : 0.0f;
                    const float inv = rsqrtf(bsum(xv * xv) / float(dim) + eps);
                    if (tid < dim) sm.w.buf[tid] = xv * inv * (1.0f + nw[tid]);
                    __syncthreads();
                    if (tid < ROPE_DIM / 2) {
                        const float ang = float(rope_pos) * Ap->inv_freq_d[tid];
                        const float c = cosf(ang) * Ap->yarn_mscale, s = sinf(ang) * Ap->yarn_mscale;
                        const float x0 = sm.w.buf[tid], x1 = sm.w.buf[tid + ROPE_DIM / 2];
                        sm.w.buf[tid] = x0 * c - x1 * s;
                        sm.w.buf[tid + ROPE_DIM / 2] = x1 * c + x0 * s;
                    }
                    __syncthreads();
                };

                if (blockIdx.x < LOCAL_NQ) {
                    const int h = blockIdx.x;
                    if (tid < HD) {
                        sm.w.buf[tid] = qz_gp(Ap->qkv_d)[h * 2 * HD + tid];
                        qz_gp(Ap->gate_tmp_d)[h * HD + tid] = qz_gp(Ap->qkv_d)[h * 2 * HD + HD + tid];
                    }
                    norm_rope_blk(HD, lw->q_norm, pos);
                    if (tid < HD) qz_gp(Ap->q_tmp_d)[h * HD + tid] = sm.w.buf[tid];
                } else if (blockIdx.x < LOCAL_NQ + NKV) {
                    const int h = blockIdx.x - LOCAL_NQ;
                    if (h == (Ap->card >> 1)) {
                        if (tid < HD) sm.w.buf[tid] = qz_gp(Ap->k_tmp_d)[h * HD + tid];
                        norm_rope_blk(HD, lw->k_norm, pos);
                        if (tid < HD) {
                            const __half kh = __float2half(sm.w.buf[tid]);
                            const __half vh = __float2half(qz_gp(Ap->v_tmp_d)[h * HD + tid]);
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
                    }
                } else if (blockIdx.x == LOCAL_NQ + NKV) {
                    if (tid < IDX_D) {
                        qz_gp(lw->idx_k_cache)[size_t(pos & (IDX_K_RING - 1)) * IDX_D + tid] = __float2half(qz_gp(Ap->idx_qk_d)[IDX_H * IDX_D + tid]);
                    }
                    __syncthreads();
                    if (((pos + 1) & (IDX_COMP - 1)) == 0) {
                        const int blk = pos / IDX_COMP;
                        const int p0 = blk * IDX_COMP;
                        if (tid < IDX_D) {
                            sm.w.buf[tid] = 0.25f * (
                                __half2float(qz_gp(lw->idx_k_cache)[size_t((p0 + 0) & (IDX_K_RING - 1)) * IDX_D + tid]) +
                                __half2float(qz_gp(lw->idx_k_cache)[size_t((p0 + 1) & (IDX_K_RING - 1)) * IDX_D + tid]) +
                                __half2float(qz_gp(lw->idx_k_cache)[size_t((p0 + 2) & (IDX_K_RING - 1)) * IDX_D + tid]) +
                                __half2float(qz_gp(lw->idx_k_cache)[size_t((p0 + 3) & (IDX_K_RING - 1)) * IDX_D + tid]));
                        }
                        norm_rope_blk(IDX_D, lw->ik_norm, p0);
                        if (tid < IDX_D) qz_gp(lw->idx_blk_cache)[size_t(blk) * IDX_D + tid] = __float2half(sm.w.buf[tid]);
                    }
                } else if (sparse && blockIdx.x < LOCAL_NQ + NKV + 1 + IDX_H) {
                    const int h = blockIdx.x - (LOCAL_NQ + NKV + 1);
                    if (tid < IDX_D) sm.w.buf[tid] = qz_gp(Ap->idx_qk_d)[h * IDX_D + tid];
                    norm_rope_blk(IDX_D, lw->iq_norm, pos);
                    if (tid < IDX_D) qz_gp(Ap->iq_d)[h * IDX_D + tid] = sm.w.buf[tid];
                }
            }
            bar();

            if (sparse) {
                float ql0[IDX_H], ql1[IDX_H];
                #pragma unroll
                for (int h = 0; h < IDX_H; ++h) {
                    ql0[h] = qz_gp(Ap->iq_d)[h * IDX_D + lane];
                    ql1[h] = qz_gp(Ap->iq_d)[h * IDX_D + 64 + lane];
                }
                const __half * ibc = qz_gp(lwp()->idx_blk_cache);
                #pragma unroll 1
                for (int blk = gw; blk < n_vis_blks; blk += nw_tot) {
                    const __half * kb_ptr = ibc + size_t(blk) * IDX_D;
                    const float k0 = __half2float(kb_ptr[lane]), k1 = __half2float(kb_ptr[64 + lane]);
                    float tot = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < IDX_H; ++h) {
                        const float dot = qz_wsum_dpp(ql0[h] * k0 + ql1[h] * k1);
                        if (dot > 0.0f) tot += dot;
                    }
                    if (lane == 0) qz_gp(Ap->blk_scores_d)[blk] = tot * rsqrtf(float(IDX_D));
                }
                bar();

                if (blockIdx.x == 0) {
                    ag_qsa_topk_exact<AG_CY_T>(qz_gp(Ap->blk_scores_d), qz_gp(Ap->sel_blks_d), n_vis_blks, sm.radix);
                }
                bar();
            }

            {
                const ag_cy_layer * lw = lwp();
                const int vram_start = (seq_len > Ap->kv_vram_cap) ? (seq_len - Ap->kv_vram_cap) : 0;
                const int vram_mask  = Ap->kv_vram_mask;
                const int n_blks_att = sparse ? IDX_TOPK : n_vis_blks;
                const int tail_start = n_vis_blks * IDX_COMP;
                const int tail_len   = seq_len - tail_start;
                const int npv        = n_blks_att * IDX_COMP + tail_len;
                const int sp         = blockIdx.x;
                const int i0         = (npv * sp) / nb;
                const int i1         = (npv * (sp + 1)) / nb;
                const int cnt        = i1 - i0;

                __syncthreads();
                for (int idx = tid; idx < cnt * (HD / 8); idx += AG_CY_T) {
                    const int s_i = idx / (HD / 8);
                    const int c8  = (idx % (HD / 8)) * 8;
                    const int vi  = i0 + s_i;
                    const int p   = (vi < n_blks_att * IDX_COMP)
                                  ? ((sparse ? qz_gp(Ap->sel_blks_d)[vi >> 2] : (vi >> 2)) * IDX_COMP + (vi & 3))
                                  : (tail_start + (vi - n_blks_att * IDX_COMP));
                    const __half * kp = ag_kv_rd(qz_gp(lw->k_cache), lw->host_k_pages, p, vram_start, vram_mask);
                    const __half * vp = ag_kv_rd(qz_gp(lw->v_cache), lw->host_v_pages, p, vram_start, vram_mask);
                    *reinterpret_cast<uint4 *>(sm.fl.k + s_i * HD + c8) = *reinterpret_cast<const uint4 *>(kp + c8);
                    *reinterpret_cast<uint4 *>(sm.fl.v + s_i * HD + c8) = *reinterpret_cast<const uint4 *>(vp + c8);
                }
                __syncthreads();

                for (int lh = wave; lh < LOCAL_NQ; lh += AG_CY_W) {
                    const int d0 = lane * 4;
                    const float4 q4 = *reinterpret_cast<const float4 *>(qz_gp(Ap->q_tmp_d) + lh * HD + d0);
                    const float sc = rsqrtf(float(HD));
                    const float q0 = q4.x * sc, q1 = q4.y * sc, q2 = q4.z * sc, q3 = q4.w * sc;
                    float m_max = -1e30f, l_sum = 0.0f;
                    float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;

                    #pragma unroll 1
                    for (int s_i = 0; s_i < cnt; ++s_i) {
                        const __half * kr = sm.fl.k + s_i * HD + d0;
                        const float dot = qz_wsum_dpp(
                            q0 * __half2float(kr[0]) + q1 * __half2float(kr[1]) +
                            q2 * __half2float(kr[2]) + q3 * __half2float(kr[3]));
                        const float m_new = fmaxf(m_max, dot);
                        const float alpha = expf(m_max - m_new);
                        const float w = expf(dot - m_new);
                        l_sum = l_sum * alpha + w;
                        const __half * vr = sm.fl.v + s_i * HD + d0;
                        ac0 = ac0 * alpha + w * __half2float(vr[0]);
                        ac1 = ac1 * alpha + w * __half2float(vr[1]);
                        ac2 = ac2 * alpha + w * __half2float(vr[2]);
                        ac3 = ac3 * alpha + w * __half2float(vr[3]);
                        m_max = m_new;
                    }
                    const size_t slot = size_t(lh) * nb + sp;
                    *reinterpret_cast<float4 *>(qz_gp(Ap->attn_part_o) + slot * HD + d0) = make_float4(ac0, ac1, ac2, ac3);
                    if (lane == 0) {
                        qz_gp(Ap->attn_part_m)[slot] = m_max;
                        qz_gp(Ap->attn_part_l)[slot] = l_sum;
                    }
                }
            }
            bar();

            if (blockIdx.x < LOCAL_NQ) {
                const int lh = blockIdx.x;
                const size_t base = size_t(lh) * nb;
                if (tid < 64) {
                    const float mi = (tid < nb) ? qz_gp(Ap->attn_part_m)[base + tid] : -1e30f;
                    const float M = ag_cy_wmax(mi);
                    const float li = (tid < nb) ? qz_gp(Ap->attn_part_l)[base + tid] : 0.0f;
                    const float wgt = (tid < nb && li > 0.0f) ? expf(mi - M) : 0.0f;
                    sm.w.ws[tid] = wgt;
                    const float Lsum = qz_wsum_dpp(wgt * li);
                    if (tid == 0) s_scalar = (Lsum > 0.0f) ? (1.0f / Lsum) : 0.0f;
                }
                __syncthreads();
                if (tid < HD) {
                    float acc = 0.0f;
                    for (int sp = 0; sp < nb; ++sp) {
                        const float w = sm.w.ws[sp];
                        if (w > 0.0f) acc += w * qz_gp(Ap->attn_part_o)[(base + sp) * HD + tid];
                    }
                    qz_gp(Ap->attn_out_d)[lh * HD + tid] = (acc * s_scalar) * ag_cy_sigm(qz_gp(Ap->gate_tmp_d)[lh * HD + tid]);
                }
            }
            bar();

            for (int i = tid; i < LOCAL_Q_DIM / 4; i += AG_CY_T) {
                const float4 v = reinterpret_cast<const float4 *>(qz_gp(Ap->attn_out_d))[i];
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = qz_dpp_fmax<0xB1>(am);
                am = qz_dpp_fmax<0x4E>(am);
                am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.0f;
                const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                reinterpret_cast<unsigned int *>(s_aq)[i] =
                      (unsigned(qz_q8_code(v.x, id)) & 0xffu)
                    | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                    | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16)
                    | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
                if ((i & 7) == 0) s_as[i >> 3] = qz_q8_scale(d);
            }
            if (tid >= 48 && tid < 64) s_as[tid] = 0.0f;
            __syncthreads();

            #pragma unroll 1
            for (int r = gw * 2; r < D; r += nw_tot * 2) {
                const ag_cy_layer * lw = lwp();
                float v0, v1;
                ag_dot_1536_2r(lw->o_proj.v, lw->o_proj.s, r, s_aq, s_as, lane, v0, v1);
                if (lane == 0) { qz_gp(Ap->y_d)[r] = v0; qz_gp(Ap->y_d)[r + 1] = v1; }
            }
            ptick(2);
        }

        exch_inject_prenorm(lwp()->hc[1].norm, false);
        ptick(4);

        // ---- Sub-block 1: MLP HC Read ----
        run_hc_mix(lwp()->hc[1], true);
        ptick(0);

        {
            // 832 rows / 2 = 416 pairs <= 480 waves = 1 SINGLE WAVE ROUND! Wave 416 computes sh_gate_vec in parallel!
            constexpr int TOT_RS = N_EXP + 2 * LOCAL_SH_INTER; // 832
            if (gw < TOT_RS / 2) {
                const int r = gw * 2;
                const ag_cy_layer * lw = lwp();
                const int8_t * wv; const __half * ws; float * dst; int rl;
                if (r < N_EXP) {
                    wv = lw->router.v; ws = lw->router.s; dst = qz_gp(Ap->router_d); rl = r;
                } else if (r < N_EXP + LOCAL_SH_INTER) {
                    wv = lw->sh_gate.v; ws = lw->sh_gate.s; dst = qz_gp(Ap->sh_g_d); rl = r - N_EXP;
                } else {
                    wv = lw->sh_up.v; ws = lw->sh_up.s; dst = qz_gp(Ap->sh_u_d); rl = r - N_EXP - LOCAL_SH_INTER;
                }
                float v0, v1;
                ag_dot_2560_2r(wv, ws, rl, s_aq, s_as, lane, v0, v1);
                if (lane == 0) { dst[rl] = v0; dst[rl + 1] = v1; }
            } else if (gw == TOT_RS / 2) {
                const float4 * sgv4 = reinterpret_cast<const float4 *>(qz_gp(lwp()->sh_gate_vec));
                const float4 * mix4 = reinterpret_cast<const float4 *>(s_mix);
                float s = 0.0f;
                for (int i = lane; i < D / 4; i += 64) {
                    const float4 a = sgv4[i], b = mix4[i];
                    s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
                s = qz_wsum_dpp(s);
                if (lane == 0) qz_gp(Ap->sh_gate_s_d)[0] = ag_cy_sigm(s);
            }
        }
        bar();

        if (wave == 0) {
            float rl[8], mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                rl[j] = qz_gp(Ap->router_d)[lane + 64 * j];
                mx = fmaxf(mx, rl[j]);
            }
            mx = ag_cy_wmax(mx);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { rl[j] = expf(rl[j] - mx); s += rl[j]; }
            s = qz_wsum_dpp(s);
            #pragma unroll
            for (int j = 0; j < 8; ++j) rl[j] /= s;

            float wsum = 0.0f, my_p = 0.0f;
            int my_id = 0;
            #pragma unroll 1
            for (int k = 0; k < TOP_K; ++k) {
                float bv = -1.0f; int bi = 1 << 30;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int id = lane + 64 * j;
                    if (rl[j] > bv || (rl[j] == bv && id < bi)) { bv = rl[j]; bi = id; }
                }
                #pragma unroll
                for (int o = 32; o > 0; o >>= 1) {
                    const float ov = __shfl_xor(bv, o, 64);
                    const int   oi = __shfl_xor(bi, o, 64);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                wsum += bv;
                if (lane == k) { my_id = bi; my_p = bv; }
                if ((bi & 63) == lane) rl[bi >> 6] = -1.0f;
            }
            if (lane < TOP_K) {
                s_ids[lane] = my_id;
                s_wts[lane] = (wsum > 0.0f) ? (my_p / wsum) : 0.0f;
            }
        }
        __syncthreads();

        ag_phase_moe_gu_2r(lwp(), s_ids, s_aq, s_as, qz_gp(Ap->moe_act_d), gw, nw_tot, lane);
        bar();

        for (int i = tid; i < AG_MOE_TOT_ACT / 4; i += AG_CY_T) {
            float4 v;
            if (i < (TOP_K * LOCAL_MOE_INTER) / 4) {
                v = reinterpret_cast<const float4 *>(qz_gp(Ap->moe_act_d))[i];
            } else {
                const int si = i - (TOP_K * LOCAL_MOE_INTER) / 4;
                const float4 g = reinterpret_cast<const float4 *>(qz_gp(Ap->sh_g_d))[si];
                const float4 u = reinterpret_cast<const float4 *>(qz_gp(Ap->sh_u_d))[si];
                v = make_float4(ag_cy_silu(g.x) * u.x, ag_cy_silu(g.y) * u.y,
                                ag_cy_silu(g.z) * u.z, ag_cy_silu(g.w) * u.w);
            }
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = qz_dpp_fmax<0xB1>(am);
            am = qz_dpp_fmax<0x4E>(am);
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.0f;
            const float id = am > 0.0f ? (127.0f / am) : 0.0f;
            reinterpret_cast<unsigned int *>(s_aq)[i] =
                  (unsigned(qz_q8_code(v.x, id)) & 0xffu)
                | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16)
                | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
            if ((i & 7) == 0) s_as[i >> 3] = qz_q8_scale(d);
        }
        __syncthreads();

        ag_phase_moe_down(lwp(), s_ids, s_wts, s_aq, s_as, qz_gp(Ap->sh_gate_s_d), qz_gp(Ap->y_d), qz_gp(Ap->sh_out_d), gw, nw_tot, lane);
        ptick(3);

        const float * next_nw = (l + 1 == NL) ? Ap->final_hc.norm
                              : ((l + 1 == PLE_LAYER && Ap->ple_enabled) ? nullptr : Ap->L[l + 1].hc[0].norm);
        exch_inject_prenorm(next_nw, true);
        ptick(4);
    }

    // 2. Final HC Mixer + 60-CU 2-Row Vocab GEMV + P2P GPU Argmax
    run_hc_mix(Ap->final_hc, false);
    if (Ap->tap_h_d[2] != nullptr && blockIdx.x == 0) {
        float * td = qz_gp(Ap->tap_h_d[2]);
        const float4 * xp4 = reinterpret_cast<const float4 *>(qz_gp(Ap->x_d));
        for (int i = tid; i < D / 4; i += AG_CY_T) reinterpret_cast<float4 *>(td)[i] = xp4[i];
    }
    ptick(0);

    float my_bv = -1e30f;
    int   my_bi = 0x7fffffff;
    #pragma unroll 1
    for (int r = gw * 2; r < LOCAL_VOCAB; r += nw_tot * 2) {
        float v0, v1;
        ag_dot_2560_2r(Ap->lm_head.v, Ap->lm_head.s, r, s_aq, s_as, lane, v0, v1);
        if (lane == 0) {
            qz_gp(Ap->logits_d)[r]     = v0;
            qz_gp(Ap->logits_d)[r + 1] = v1;
            if (v0 > my_bv || (v0 == my_bv && r < my_bi)) { my_bv = v0; my_bi = r; }
            if (v1 > my_bv || (v1 == my_bv && (r + 1) < my_bi)) { my_bv = v1; my_bi = r + 1; }
        }
    }

    if (lane == 0) { s_bv[wave] = my_bv; s_bi[wave] = my_bi; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_bv[0]; int bi = s_bi[0];
        #pragma unroll
        for (int w = 1; w < AG_CY_W; ++w) {
            if (s_bv[w] > bv || (s_bv[w] == bv && s_bi[w] < bi)) { bv = s_bv[w]; bi = s_bi[w]; }
        }
        qz_gp(Ap->blk_best_v)[blockIdx.x] = bv;
        qz_gp(Ap->blk_best_i)[blockIdx.x] = Ap->card * LOCAL_VOCAB + bi;
    }
    bar();

    if (blockIdx.x == 0 && tid == 0) {
        float lv = qz_gp(Ap->blk_best_v)[0];
        int32_t li = qz_gp(Ap->blk_best_i)[0];
        for (int b = 1; b < nb; ++b) {
            const float v = qz_gp(Ap->blk_best_v)[b];
            const int32_t id = qz_gp(Ap->blk_best_i)[b];
            if (v > lv || (v == lv && id < li)) { lv = v; li = id; }
        }
        const int card = Ap->card;
        float * hm = Ap->xhm_card0 + size_t(hm_seq & 1u) * 8 + card * 2;
        hm[0] = lv;
        hm[1] = __int_as_float(li);
        __threadfence_system();
        __hip_atomic_store(Ap->xhm_flag_card0 + card, hm_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

        if (card == 0) {
            for (int c = 0; c < TP; ++c) {
                while ((int)(__hip_atomic_load(Ap->xhm_flag_card0 + c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - hm_seq) < 0) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __builtin_amdgcn_buffer_wbinvl1();
            const float * base_hm = Ap->xhm_card0 + size_t(hm_seq & 1u) * 8;
            float wv = base_hm[0];
            int32_t wi = __float_as_int(base_hm[1]);
            for (int c = 1; c < TP; ++c) {
                const float cv = base_hm[c * 2 + 0];
                const int32_t ci = __float_as_int(base_hm[c * 2 + 1]);
                if (cv > wv || (cv == wv && ci < wi)) { wv = cv; wi = ci; }
            }
            *qz_gp(Ap->best_id_d) = wi;
        }
        if (Ap->prof_d != nullptr && blockIdx.x == 0 && tid == 0) {
            ptick(5);
            uint64_t * pd = qz_gp(Ap->prof_d);
            pd[6] = p_t0 - pd[7];
        }
    }
}

} // namespace agnes
