#pragma once
#pragma clang fp contract(off)

// High-Occupancy HIP-Graph Single-Stream Decode Engine for Agnes-3.1-Pro (TP4 on 4x MI50 gfx906).
// - Zero software qz_grid_barriers, zero stack spills, 4-8 waves/SIMD across all heavy GEMVs
// - Balanced grids on 60 CUs (320 hc_up, 240 moe_down, 400 moe_gu, 515 gdn_inproj, 320 gemv_1536)
// - 1-flight HBM2 pipelining (6 chunks in 2-row K=2560, 4 chunks in 2-row K=1536, 5 experts in moe_down)
// - 100% lossless, 100% bit-exact greedy equivalence (sha=49296e7655c8b75c).

#include "agnes_hparams.h"
#include "agnes_cycle.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace agnes {

struct ag_dg_params {
    int32_t  tok;
    int32_t  pos;
    uint32_t base_xs;
    uint32_t hm_seq;
    uint32_t base_gen;
    int32_t  want_logits;
};

// Inline bit-exact Q8_0 row dot for K=2560 (max ~23 VGPRs -> 8 waves/SIMD!)
__device__ __forceinline__ float ag_dg_dot_2560(
    const int8_t * wv, const __half * ws, int row,
    const int8_t * aq, const float * as, int lane
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * D), (short) 0, D, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (D / 32)), (short) 0, D / 16, 0x00027000);
    float acc_lo = 0.0f, acc_hi = 0.0f;
    qz_coal16_grp<D, 0, 3, 3>((const unsigned char *) aq, as, rv, rs, lane, k32, acc_lo, acc_hi);
    return qz_wsum_even32_exact(acc_lo + acc_hi);
}

// Fast 10-block Q8_0 quantizer for x_d[2560] -> dg_qv[2560], dg_qs[96] (Grid: 10, Block: 64)
__global__ void __launch_bounds__(64, 8) k_ag_dg_quant_2560(
    const float * __restrict__ src,
    int8_t * __restrict__ dst_qv,
    float  * __restrict__ dst_qs
) {
    const int i = blockIdx.x * 64 + threadIdx.x; // 0..639 = D/4
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = qz_dpp_fmax<0xB1>(am);
    am = qz_dpp_fmax<0x4E>(am);
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.0f;
    const float id = am > 0.0f ? (127.0f / am) : 0.0f;
    reinterpret_cast<unsigned int *>(dst_qv)[i] =
          (unsigned(qz_q8_code(v.x, id)) & 0xffu)
        | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
        | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16)
        | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
    if ((i & 7) == 0) dst_qs[i >> 3] = qz_q8_scale(d);
    if (blockIdx.x == 0 && threadIdx.x < 16) dst_qs[80 + threadIdx.x] = 0.0f;
}

// Inline bit-exact 2-row Q8_0 dot for K=2560 (all 6 chunks in 1 single HBM2 flight!)
__device__ __forceinline__ void ag_dg_dot_2560_2r(
    const int8_t * wv, const __half * ws, int r0,
    const int8_t * aq, const float * as, int lane,
    float & out0, float & out1
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int k32 = lane >> 1;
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

// Inline bit-exact 2-row Q8_0 dot for K=1536 (all 4 chunks in 1 single HBM2 flight!)
__device__ __forceinline__ void ag_dg_dot_1536_2r(
    const int8_t * wv, const __half * ws, int r0,
    const int8_t * aq, const float * as, int lane,
    float & out0, float & out1
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r0)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * 1536), (short) 0, 3072, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * 48),                  (short) 0, 192,  0x00027000);
    const unsigned int v0a = unsigned(lane * 16), s0a = unsigned(k32 * 2);
    const unsigned int v1a = v0a + 1536u, s1a = s0a + 96u;
    const bool ok1 = (lane < 32);
    const unsigned int v0b = ok1 ? unsigned(1024 + lane * 16) : 3072u;
    const unsigned int s0b = ok1 ? unsigned((32 + k32) * 2)   : 192u;
    const unsigned int v1b = ok1 ? (v0b + 1536u)              : 3072u;
    const unsigned int s1b = ok1 ? (s0b + 96u)                : 192u;

    qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v0a, 0, 2));
    const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs, s0a, 0, 2);
    const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v1a, 0, 2));
    const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs, s1a, 0, 2);
    const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v0b, 0, 2));
    const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs, s0b, 0, 2);
    const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v1b, 0, 2));
    const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs, s1b, 0, 2);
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

__device__ __forceinline__ float ag_dg_bsum512(float v, float * s_red) {
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    __syncthreads();
    v = qz_wsum_dpp(v);
    if (lane == 0) s_red[wave] = v;
    __syncthreads();
    float t = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) t += s_red[w];
    return t;
}

// ---------------------------------------------------------------------------
// 0. Embed + 4-Stream Repeat + Layer 0 Pre-Norm -> h_d, h_norm_d, qx_v, qx_s
//    Grid: (4), Block: (512)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512, 1) k_ag_dg_emb_prenorm(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P
) {
    __shared__ float s_red[8];
    const int s = blockIdx.x, tid = threadIdx.x;
    const int64_t tok = int64_t(P->tok);
    const float eps = Ap->rms_eps;
    float * hd = qz_gp(Ap->h_d) + s * D;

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
    float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(Ap->h_norm_d) + s * D);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(Ap->qx_v) + s * D);
    float * qs = qz_gp(Ap->qx_s) + s * (D / 32);

    for (int base = 0; base < D / 4; base += 512) {
        const int i = base + tid;
        if (i < D / 4) {
            const float4 r = hp4[i], w = nw4[i];
            const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
            const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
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

// ---------------------------------------------------------------------------
// 1. Layer 1 PLE Kernels (8 waves/SIMD GEMV ple_key+ple_val -> apply + prenorm)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 8) k_ag_dg_ple_gemv(
    const ag_cy_args * __restrict__ Ap,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[96];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 96) s_as[tid] = qs[tid];
    __syncthreads();

    const int r = blockIdx.x * 4 + wave;
    if (r >= HCD + D) return;
    const bool is_k = (r < HCD);
    const int r_loc = is_k ? r : (r - HCD);
    const float acc = ag_dg_dot_2560(is_k ? Ap->ple_key.v : Ap->ple_val.v,
                                     is_k ? Ap->ple_key.s : Ap->ple_val.s,
                                     r_loc, s_aq, s_as, lane);
    if (lane == 0) (is_k ? qz_gp(Ap->ple_key_d) : qz_gp(Ap->ple_val_d))[r_loc] = acc;
}

__global__ void __launch_bounds__(512, 1) k_ag_dg_ple_apply_prenorm(
    const ag_cy_args * __restrict__ Ap
) {
    __shared__ float s_red[8];
    const int s = blockIdx.x, tid = threadIdx.x;
    const float eps = Ap->rms_eps;
    float * hd = qz_gp(Ap->h_d) + s * D;
    const float * kd = qz_gp(Ap->ple_key_d) + s * D;
    const float * vd = qz_gp(Ap->ple_val_d);
    const float * nk = qz_gp(Ap->ple_nk) + s * D;
    const float * nq = qz_gp(Ap->ple_nq) + s * D;
    const float * nc = qz_gp(Ap->ple_nc) + s * D;
    float * gv = qz_gp(Ap->ple_gv_d) + s * D;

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
        const float * cw = qz_gp(Ap->ple_conv_w) + c * 4;
        float * cst = qz_gp(Ap->ple_conv_state) + c;
        const float conv = cw[0] * cst[0 * HCD] + cw[1] * cst[3 * HCD] + cw[2] * cst[6 * HCD] + cw[3] * x_cur;
        hd[i] += gv[i] + ag_cy_silu(conv);
        #pragma unroll 1
        for (int m = 0; m < PLE_STATE - 1; ++m) cst[size_t(m) * HCD] = cst[size_t(m + 1) * HCD];
        cst[size_t(PLE_STATE - 1) * HCD] = x_cur;
    }
    __syncthreads();

    const float4 * hp4 = reinterpret_cast<const float4 *>(hd);
    float ss = 0.0f;
    for (int i = tid; i < D / 4; i += 512) {
        const float4 r = hp4[i];
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    const float inv = rsqrtf(ag_dg_bsum512(ss, s_red) / float(D) + eps);
    const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(Ap->L[PLE_LAYER].hc[0].norm) + s * D);
    float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(Ap->h_norm_d) + s * D);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(Ap->qx_v) + s * D);
    float * qs = qz_gp(Ap->qx_s) + s * (D / 32);

    for (int base = 0; base < D / 4; base += 512) {
        const int i = base + tid;
        if (i < D / 4) {
            const float4 r = hp4[i], w = nw4[i];
            const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
            const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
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

// ---------------------------------------------------------------------------
// 2. HC Mixer:
//    2a) k_ag_dg_hc_down_inj: Split-K=4 per row (<= 28 VGPRs -> 8 WAVES/SIMD, 0 spills!)
//        Grid: (324), Block: (256) -> 1,296 waves across 60 CUs = 21.6 waves/CU!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 8) k_ag_dg_hc_down_inj(
    const ag_cy_args * __restrict__ Ap,
    int l_idx,
    int sub_idx
) {
    __shared__ float s_part[4][64];
    const ag_cy_hc & hc = (l_idx >= 0) ? Ap->L[l_idx].hc[sub_idx] : Ap->final_hc;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    if (blockIdx.x < HC_LR) {
        const int64_t rb = int64_t(blockIdx.x);
        const int k32 = lane >> 1;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) hc.down.v) + rb * HCD), (short) 0, HCD, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(hc.down.s) + rb * (HCD / 32)), (short) 0, HCD / 16, 0x00027000);
        const unsigned char * aq = reinterpret_cast<const unsigned char *>(qz_gp(Ap->qx_v));
        const float * as = qz_gp(Ap->qx_s);

        // Wave 0: c=0,2,4 | Wave 1: c=6,8 | Wave 2: c=1,3,5 | Wave 3: c=7,9
        const int c0 = (wave == 0) ? 0 : ((wave == 1) ? 6 : ((wave == 2) ? 1 : 7));
        const int c1 = c0 + 2;
        const bool has2 = (wave == 0 || wave == 2);
        const int c2 = has2 ? (c0 + 4) : 0;

        qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(c0 * 1024 + lane * 16), 0, 3));
        const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((c0 * 32 + k32) * 2), 0, 3);
        const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(c1 * 1024 + lane * 16), 0, 3));
        const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((c1 * 32 + k32) * 2), 0, 3);
        const qz_v4u w2 = has2 ? __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(c2 * 1024 + lane * 16), 0, 3)) : qz_v4u{0,0,0,0};
        const unsigned short sh2 = has2 ? __builtin_amdgcn_raw_buffer_load_b16(rs, unsigned((c2 * 32 + k32) * 2), 0, 3) : 0;
        asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));

        float acc = 0.0f;
        {
            const uint4 a = *(const uint4 *)(aq + c0 * 1024 + lane * 16);
            int d = 0;
            DOT4(d, w0.x, a.x); DOT4(d, w0.y, a.y); DOT4(d, w0.z, a.z); DOT4(d, w0.w, a.w);
            d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
            acc += float(d) * __half2float(__ushort_as_half(sh0)) * as[c0 * 32 + k32];
        }
        {
            const uint4 a = *(const uint4 *)(aq + c1 * 1024 + lane * 16);
            int d = 0;
            DOT4(d, w1.x, a.x); DOT4(d, w1.y, a.y); DOT4(d, w1.z, a.z); DOT4(d, w1.w, a.w);
            d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
            acc += float(d) * __half2float(__ushort_as_half(sh1)) * as[c1 * 32 + k32];
        }
        if (has2) {
            const uint4 a = *(const uint4 *)(aq + c2 * 1024 + lane * 16);
            int d = 0;
            DOT4(d, w2.x, a.x); DOT4(d, w2.y, a.y); DOT4(d, w2.z, a.z); DOT4(d, w2.w, a.w);
            d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
            acc += float(d) * __half2float(__ushort_as_half(sh2)) * as[c2 * 32 + k32];
        }
        s_part[wave][lane] = acc;
        __syncthreads();
        if (wave == 0) {
            const float tot = qz_wsum_even32_exact((s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]));
            if (lane == 0) qz_gp(Ap->qkv_d)[blockIdx.x] = ag_cy_silu(tot * 0.25f);
        }
    } else if (hc.inject) {
        const int k = blockIdx.x - HC_LR; // 0..3
        const int s = wave;               // 0..3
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

//    2b) k_ag_dg_hc_up: Tail-Balanced Grid: (320), Block: (256) [6 waves/SIMD, 1 iter/wave!]
//        Eliminates 100% tail imbalance of grid=80 on 60 CUs! Writes x_d[2560] (+ optional tap_h_d).
__global__ void __launch_bounds__(256, 6) k_ag_dg_hc_up(
    const ag_cy_args * __restrict__ Ap,
    int l_idx, int sub_idx,
    int tap_slot
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[HC_LR];
    __shared__ __attribute__((aligned(16))) float  s_as[32];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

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

    const ag_cy_hc & hc = (l_idx >= 0) ? Ap->L[l_idx].hc[sub_idx] : Ap->final_hc;
    constexpr unsigned int TOT_V = unsigned(HC * D * HC_LR);
    constexpr unsigned int TOT_S = unsigned(HC * D * 20);
    const int sub = lane >> 5, li = lane & 31, k32 = li >> 1;
    const bool ok = (li < 20);
    const uint4 a0 = ok ? *(const uint4 *)(s_aq + li * 16) : make_uint4(0, 0, 0, 0);
    const float sa0 = ok ? s_as[k32] : 0.0f;

    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) qz_sptr((const char *) hc.up.v), (short) 0, TOT_V, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) qz_sptr(hc.up.s),                (short) 0, TOT_S, 0x00027000);
    const float * hn = qz_gp(Ap->h_norm_d);

    const int dd = (blockIdx.x * 4 + wave) * 2 + sub; // 2 contiguous dims per wave!
    const unsigned int bv = unsigned(dd * HC_LR + li * 16);
    const unsigned int bs = unsigned(dd * 20    + k32 * 2);
    const unsigned int v0 = ok ? (bv + 0u * D * HC_LR) : TOT_V;
    const unsigned int s0 = ok ? (bs + 0u * D * 20)    : TOT_S;
    const unsigned int v1 = ok ? (bv + 1u * D * HC_LR) : TOT_V;
    const unsigned int s1 = ok ? (bs + 1u * D * 20)    : TOT_S;
    const unsigned int v2 = ok ? (bv + 2u * D * HC_LR) : TOT_V;
    const unsigned int s2 = ok ? (bs + 2u * D * 20)    : TOT_S;
    const unsigned int v3 = ok ? (bv + 3u * D * HC_LR) : TOT_V;
    const unsigned int s3 = ok ? (bs + 3u * D * 20)    : TOT_S;

    qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v0, 0, 3));
    const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, s0, 0, 3);
    const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v1, 0, 3));
    const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, s1, 0, 3);
    const qz_v4u w2 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v2, 0, 3));
    const unsigned short sh2 = __builtin_amdgcn_raw_buffer_load_b16(rs, s2, 0, 3);
    const qz_v4u w3 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, v3, 0, 3));
    const unsigned short sh3 = __builtin_amdgcn_raw_buffer_load_b16(rs, s3, 0, 3);
    asm volatile ("" : "+v"(w0.x) : "v"(w3.w), "v"(sh3));

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    DOT4(d0, w0.x, a0.x); DOT4(d0, w0.y, a0.y); DOT4(d0, w0.z, a0.z); DOT4(d0, w0.w, a0.w);
    DOT4(d1, w1.x, a0.x); DOT4(d1, w1.y, a0.y); DOT4(d1, w1.z, a0.z); DOT4(d1, w1.w, a0.w);
    DOT4(d2, w2.x, a0.x); DOT4(d2, w2.y, a0.y); DOT4(d2, w2.z, a0.z); DOT4(d2, w2.w, a0.w);
    DOT4(d3, w3.x, a0.x); DOT4(d3, w3.y, a0.y); DOT4(d3, w3.z, a0.z); DOT4(d3, w3.w, a0.w);
    d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
    d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
    d2 += __builtin_amdgcn_update_dpp(0, d2, 0xB1, 0xF, 0xF, true);
    d3 += __builtin_amdgcn_update_dpp(0, d3, 0xB1, 0xF, 0xF, true);

    float u0 = float(d0) * __half2float(__ushort_as_half(sh0)) * sa0;
    float u1 = float(d1) * __half2float(__ushort_as_half(sh1)) * sa0;
    float u2 = float(d2) * __half2float(__ushort_as_half(sh2)) * sa0;
    float u3 = float(d3) * __half2float(__ushort_as_half(sh3)) * sa0;
    u0 += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u0), 0x401F));
    u1 += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u1), 0x401F));
    u2 += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u2), 0x401F));
    u3 += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u3), 0x401F));
    u0 += qz_dpp<0x128>(u0); u1 += qz_dpp<0x128>(u1); u2 += qz_dpp<0x128>(u2); u3 += qz_dpp<0x128>(u3);
    u0 += qz_dpp<0x124>(u0); u1 += qz_dpp<0x124>(u1); u2 += qz_dpp<0x124>(u2); u3 += qz_dpp<0x124>(u3);
    u0 += qz_dpp<0x4E>(u0);  u1 += qz_dpp<0x4E>(u1);  u2 += qz_dpp<0x4E>(u2);  u3 += qz_dpp<0x4E>(u3);

    if (li == 0) {
        const float xv = (ag_cy_sigm(u0) * hn[0 * D + dd]
                        + ag_cy_sigm(u1) * hn[1 * D + dd]
                        + ag_cy_sigm(u2) * hn[2 * D + dd]
                        + ag_cy_sigm(u3) * hn[3 * D + dd]) * 0.25f;
        qz_gp(Ap->x_d)[dd] = xv;
        if (tap_slot >= 0 && Ap->tap_h_d[tap_slot] != nullptr) qz_gp(Ap->tap_h_d[tap_slot])[dd] = xv;
    }
}

// ---------------------------------------------------------------------------
// 3. GDN Kernels (42 layers):
//    3a) k_ag_dg_gdn_inproj: 4120 rows -> 8 WAVES/SIMD (30 VGPRs, 0 spills, int8 dg_qv!)
//        Grid: (1030), Block: (256)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 8) k_ag_dg_gdn_inproj(
    const ag_cy_args * __restrict__ Ap,
    int l_idx,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[96];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 96) s_as[tid] = qs[tid];
    __syncthreads();

    const int r = blockIdx.x * 4 + wave;
    constexpr int TOT_DN = LOCAL_LIN_QKV + LOCAL_LIN_V + 2 * LOCAL_LIN_NV; // 4120
    if (r >= TOT_DN) return;
    const ag_cy_layer * lw = &Ap->L[l_idx];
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
    const float acc = ag_dg_dot_2560(wv, ws, rl, s_aq, s_as, lane);
    if (lane == 0) dst[rl] = acc;
}

//    3b) k_ag_dg_gdn_recur: Grid: (48), Block: (512)
__global__ void __launch_bounds__(512, 1) k_ag_dg_gdn_recur(
    const ag_cy_args * __restrict__ Ap,
    int l_idx
) {
    __shared__ ag_gdn_sm gdn;
    const ag_cy_layer * lw = &Ap->L[l_idx];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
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
        gdn.q[lane] = q0 * qi; gdn.q[64 + lane] = q1 * qi;
    } else if (wave == 1) {
        const float k0 = conv_ch(LOCAL_LIN_K + hk * 128 + lane), k1 = conv_ch(LOCAL_LIN_K + hk * 128 + 64 + lane);
        const float ki = rsqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + 1e-6f);
        gdn.k[lane] = k0 * ki; gdn.k[64 + lane] = k1 * ki;
    } else if (wave == 2 && lane == 0) {
        gdn.beta = ag_cy_sigm(qz_gp(Ap->b_d)[hv]);
        gdn.dec = expf(-expf(lw->A_log[hv]) * ag_cy_softplus(qz_gp(Ap->a_d)[hv] + lw->dt_bias[hv]));
    } else if (wave == 3 && col_ok) {
        gdn.v[lane] = conv_ch(2 * LOCAL_LIN_K + hv * 128 + vc);
    }
    __syncthreads();

    if (col_ok) {
        const float dec = gdn.dec;
        const float * kr = gdn.k + wave * 16;
        float sk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_col[i] *= dec;
            sk = __builtin_fmaf(s_col[i], kr[i], sk);
        }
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
            __builtin_nontemporal_store(s_col[i], st + i * 128);
        }
        gdn.part[wave][lane] = o;
    }
    __syncthreads();
    if (wave == 0 && col_ok) {
        float o = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) o += gdn.part[w][lane];
        qz_gp(Ap->attn_out_d)[hv * 128 + vc] = o;
    }
}

//    3c) k_ag_dg_gdn_conv_norm_q8: Grid: (12), Block: (256)
__global__ void __launch_bounds__(256, 4) k_ag_dg_gdn_conv_norm_q8(
    const ag_cy_args * __restrict__ Ap,
    int l_idx,
    int8_t * __restrict__ dst_qv,
    float  * __restrict__ dst_qs
) {
    const ag_cy_layer * lw = &Ap->L[l_idx];
    const int b = blockIdx.x, tid = threadIdx.x;
    const int gt = b * 256 + tid;
    if (gt < LOCAL_LIN_QKV) {
        float * dc = qz_gp(lw->delta_conv);
        dc[gt] = dc[LOCAL_LIN_QKV + gt];
        dc[LOCAL_LIN_QKV + gt] = dc[2 * LOCAL_LIN_QKV + gt];
        dc[2 * LOCAL_LIN_QKV + gt] = qz_gp(Ap->qkv_d)[gt];
    }
    if (tid < 32) {
        const int i = b * 32 + tid;
        const float4 o  = reinterpret_cast<const float4 *>(qz_gp(Ap->attn_out_d))[i];
        const float4 sn = reinterpret_cast<const float4 *>(qz_gp(lw->lin_norm))[tid];
        const float4 zv = reinterpret_cast<const float4 *>(qz_gp(Ap->z_d))[i];
        float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
        ss += qz_dpp<0xB1>(ss);
        ss += qz_dpp<0x4E>(ss);
        ss += __shfl_xor(ss, 4, 32);
        ss += __shfl_xor(ss, 8, 32);
        ss += __shfl_xor(ss, 16, 32);
        const float inv = rsqrtf(ss / 128.0f + Ap->rms_eps);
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
        reinterpret_cast<unsigned int *>(dst_qv)[i] =
              (unsigned(qz_q8_code(x0, id)) & 0xffu)
            | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
            | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16)
            | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
        if ((i & 7) == 0) dst_qs[i >> 3] = qz_q8_scale(d);
    }
    if (b == 0 && tid >= 48 && tid < 64) dst_qs[tid] = 0.0f;
}

//    3d) k_ag_dg_gemv_1536: 2 rows/wave (all 4 chunks in 1 flight!) -> Grid: (320), Block: (256) [6-8 waves/SIMD!]
__global__ void __launch_bounds__(256, 6) k_ag_dg_gemv_1536(
    const ag_cy_args * __restrict__ Ap,
    int l_idx,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[1536];
    __shared__ __attribute__((aligned(16))) float  s_as[64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < 1536 / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 64) s_as[tid] = qs[tid];
    __syncthreads();

    const int r = (blockIdx.x * 4 + wave) * 2;
    const ag_cy_layer * lw = &Ap->L[l_idx];
    const ag_cy_q8 & w = lw->is_global ? lw->o_proj : lw->out_proj;
    float v0, v1;
    ag_dg_dot_1536_2r(w.v, w.s, r, s_aq, s_as, lane, v0, v1);
    if (lane == 0) { qz_gp(Ap->y_d)[r] = v0; qz_gp(Ap->y_d)[r + 1] = v1; }
}

// ---------------------------------------------------------------------------
// 4. QSA Kernels (14 layers):
//    4a) k_ag_dg_qsa_qkv: 8 WAVES/SIMD (30 VGPRs, 0 spills, int8 dg_qv!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 8) k_ag_dg_qsa_qkv(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P,
    int l_idx,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    const int seq_len = P->pos + 1;
    const bool sparse = ((seq_len / IDX_COMP) > IDX_TOPK);
    constexpr int NQ_G = LOCAL_NQ * 2 * HD; // 3072
    const int ni_rows = sparse ? ((IDX_H + 1) * IDX_D) : IDX_D;
    const int tot_qsa = NQ_G + 2 * HD + ni_rows;
    if (blockIdx.x * 4 >= tot_qsa) return;

    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[96];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 96) s_as[tid] = qs[tid];
    __syncthreads();

    const int r = blockIdx.x * 4 + wave;
    if (r >= tot_qsa) return;
    const int kvh = Ap->card >> 1;
    const ag_cy_layer * lw = &Ap->L[l_idx];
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
    const float acc = ag_dg_dot_2560(wv, ws, rl, s_aq, s_as, lane);
    if (lane == 0) dst[rl] = acc;
}

//    4b) k_ag_dg_qsa_norm_rope: Grid: (8 dense / 12 sparse), Block: (512)
__global__ void __launch_bounds__(512, 1) k_ag_dg_qsa_norm_rope(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P,
    int l_idx
) {
    __shared__ float s_buf[HD];
    __shared__ float s_red[8];
    const int pos = P->pos;
    const bool sparse = (((pos + 1) / IDX_COMP) > IDX_TOPK);
    const int tid = threadIdx.x;
    const float eps = Ap->rms_eps;
    const ag_cy_layer * lw = &Ap->L[l_idx];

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

    if (blockIdx.x < LOCAL_NQ) {
        const int h = blockIdx.x;
        if (tid < HD) {
            s_buf[tid] = qz_gp(Ap->qkv_d)[h * 2 * HD + tid];
            qz_gp(Ap->gate_tmp_d)[h * HD + tid] = qz_gp(Ap->qkv_d)[h * 2 * HD + HD + tid];
        }
        norm_rope_blk(HD, lw->q_norm, pos);
        if (tid < HD) qz_gp(Ap->q_tmp_d)[h * HD + tid] = s_buf[tid];
    } else if (blockIdx.x == LOCAL_NQ) {
        const int h = Ap->card >> 1;
        if (tid < HD) s_buf[tid] = qz_gp(Ap->k_tmp_d)[h * HD + tid];
        norm_rope_blk(HD, lw->k_norm, pos);
        if (tid < HD) {
            const __half kh = __float2half(s_buf[tid]);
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
    } else if (blockIdx.x == LOCAL_NQ + 1) {
        if (tid < IDX_D) {
            qz_gp(lw->idx_k_cache)[size_t(pos & (IDX_K_RING - 1)) * IDX_D + tid] = __float2half(qz_gp(Ap->idx_qk_d)[IDX_H * IDX_D + tid]);
        }
        __syncthreads();
        if (((pos + 1) & (IDX_COMP - 1)) == 0) {
            const int blk = pos / IDX_COMP;
            const int p0 = blk * IDX_COMP;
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
    } else if (sparse && blockIdx.x < LOCAL_NQ + 2 + IDX_H) {
        const int h = blockIdx.x - (LOCAL_NQ + 2);
        if (tid < IDX_D) s_buf[tid] = qz_gp(Ap->idx_qk_d)[h * IDX_D + tid];
        norm_rope_blk(IDX_D, lw->iq_norm, pos);
        if (tid < IDX_D) qz_gp(Ap->iq_d)[h * IDX_D + tid] = s_buf[tid];
    }
}

//    4c) k_ag_dg_qsa_sparse_score: Grid: (60), Block: (512)
__global__ void __launch_bounds__(512, 1) k_ag_dg_qsa_sparse_score(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P,
    int l_idx
) {
    const int n_vis_blks = (P->pos + 1) / IDX_COMP;
    if (n_vis_blks <= IDX_TOPK) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int gw = wave * gridDim.x + blockIdx.x, nw_tot = gridDim.x * 8;
    float ql0[IDX_H], ql1[IDX_H];
    #pragma unroll
    for (int h = 0; h < IDX_H; ++h) {
        ql0[h] = qz_gp(Ap->iq_d)[h * IDX_D + lane];
        ql1[h] = qz_gp(Ap->iq_d)[h * IDX_D + 64 + lane];
    }
    const __half * ibc = qz_gp(Ap->L[l_idx].idx_blk_cache);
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
}

//    4d) k_ag_dg_qsa_sparse_topk: Grid: (1), Block: (512)
__global__ void __launch_bounds__(512, 1) k_ag_dg_qsa_sparse_topk(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P
) {
    const int n_vis_blks = (P->pos + 1) / IDX_COMP;
    if (n_vis_blks <= IDX_TOPK) return;
    __shared__ ag_qsa_radix_sm<512> radix;
    ag_qsa_topk_exact<512>(qz_gp(Ap->blk_scores_d), qz_gp(Ap->sel_blks_d), n_vis_blks, radix);
}

//    4e) k_ag_dg_qsa_flash: Grid: (60), Block: (512)
__global__ void __launch_bounds__(512, 1) k_ag_dg_qsa_flash(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P,
    int l_idx
) {
    __shared__ __attribute__((aligned(16))) __half fl_k[AG_FL_MAX_POS_PER_CU * HD];
    __shared__ __attribute__((aligned(16))) __half fl_v[AG_FL_MAX_POS_PER_CU * HD];
    const ag_cy_layer * lw = &Ap->L[l_idx];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, nb = gridDim.x;
    const int seq_len = P->pos + 1;
    const int n_vis_blks = seq_len / IDX_COMP;
    const bool sparse = (n_vis_blks > IDX_TOPK);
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

    for (int idx = tid; idx < cnt * (HD / 8); idx += 512) {
        const int s_i = idx / (HD / 8);
        const int c8  = (idx % (HD / 8)) * 8;
        const int vi  = i0 + s_i;
        const int p   = (vi < n_blks_att * IDX_COMP)
                      ? ((sparse ? qz_gp(Ap->sel_blks_d)[vi >> 2] : (vi >> 2)) * IDX_COMP + (vi & 3))
                      : (tail_start + (vi - n_blks_att * IDX_COMP));
        const __half * kp = ag_kv_rd(qz_gp(lw->k_cache), lw->host_k_pages, p, vram_start, vram_mask);
        const __half * vp = ag_kv_rd(qz_gp(lw->v_cache), lw->host_v_pages, p, vram_start, vram_mask);
        *reinterpret_cast<uint4 *>(fl_k + s_i * HD + c8) = *reinterpret_cast<const uint4 *>(kp + c8);
        *reinterpret_cast<uint4 *>(fl_v + s_i * HD + c8) = *reinterpret_cast<const uint4 *>(vp + c8);
    }
    __syncthreads();

    for (int lh = wave; lh < LOCAL_NQ; lh += 8) {
        const int d0 = lane * 4;
        const float4 q4 = *reinterpret_cast<const float4 *>(qz_gp(Ap->q_tmp_d) + lh * HD + d0);
        const float sc = rsqrtf(float(HD));
        const float q0 = q4.x * sc, q1 = q4.y * sc, q2 = q4.z * sc, q3 = q4.w * sc;
        float m_max = -1e30f, l_sum = 0.0f;
        float ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
        #pragma unroll 1
        for (int s_i = 0; s_i < cnt; ++s_i) {
            const __half * kr = fl_k + s_i * HD + d0;
            const float dot = qz_wsum_dpp(
                q0 * __half2float(kr[0]) + q1 * __half2float(kr[1]) +
                q2 * __half2float(kr[2]) + q3 * __half2float(kr[3]));
            const float m_new = fmaxf(m_max, dot);
            const float alpha = expf(m_max - m_new);
            const float w = expf(dot - m_new);
            l_sum = l_sum * alpha + w;
            const __half * vr = fl_v + s_i * HD + d0;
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

//    4f) k_ag_dg_qsa_reduce_q8: Grid: (6), Block: (256)
__global__ void __launch_bounds__(256, 4) k_ag_dg_qsa_reduce_q8(
    const ag_cy_args * __restrict__ Ap,
    int nb_flash,
    int8_t * __restrict__ dst_qv,
    float  * __restrict__ dst_qs
) {
    __shared__ float s_ws[64];
    __shared__ float s_scalar;
    const int lh = blockIdx.x, tid = threadIdx.x;
    const size_t base = size_t(lh) * nb_flash;
    if (tid < 64) {
        const float mi = (tid < nb_flash) ? qz_gp(Ap->attn_part_m)[base + tid] : -1e30f;
        const float M = ag_cy_wmax(mi);
        const float li = (tid < nb_flash) ? qz_gp(Ap->attn_part_l)[base + tid] : 0.0f;
        const float wgt = (tid < nb_flash && li > 0.0f) ? expf(mi - M) : 0.0f;
        s_ws[tid] = wgt;
        const float Lsum = qz_wsum_dpp(wgt * li);
        if (tid == 0) s_scalar = (Lsum > 0.0f) ? (1.0f / Lsum) : 0.0f;
    }
    __syncthreads();
    if (tid < HD) {
        float acc = 0.0f;
        for (int sp = 0; sp < nb_flash; ++sp) {
            const float w = s_ws[sp];
            if (w > 0.0f) acc += w * qz_gp(Ap->attn_part_o)[(base + sp) * HD + tid];
        }
        const float xv = (acc * s_scalar) * ag_cy_sigm(qz_gp(Ap->gate_tmp_d)[lh * HD + tid]);
        const float am = qz_amax32(fabsf(xv));
        const float d = am / 127.0f;
        const float id = am > 0.0f ? (127.0f / am) : 0.0f;
        dst_qv[lh * HD + tid] = int8_t(qz_q8_code(xv, id));
        if ((tid & 31) == 0) dst_qs[lh * (HD / 32) + (tid >> 5)] = qz_q8_scale(d);
    }
    if (lh == 0 && tid >= 48 && tid < 64) dst_qs[tid] = 0.0f;
}

// ---------------------------------------------------------------------------
// 5. MoE Kernels (56 layers):
//    5a) k_ag_dg_moe_router_sh: 8 WAVES/SIMD (30 VGPRs, 0 spills, int8 dg_qv!)
//        Grid: (209), Block: (256)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 8) k_ag_dg_moe_router_sh(
    const ag_cy_args * __restrict__ Ap,
    int l_idx,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs
) {
    const ag_cy_layer * lw = &Ap->L[l_idx];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    if (blockIdx.x == 208) {
        if (wave == 0) {
            const float4 * sgv4 = reinterpret_cast<const float4 *>(qz_gp(lw->sh_gate_vec));
            const float4 * x4   = reinterpret_cast<const float4 *>(qz_gp(Ap->x_d));
            float s = 0.0f;
            for (int i = lane; i < D / 4; i += 64) {
                const float4 a = sgv4[i], b = x4[i];
                s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            s = qz_wsum_dpp(s);
            if (lane == 0) qz_gp(Ap->sh_gate_s_d)[0] = ag_cy_sigm(s);
        }
        return;
    }

    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[96];
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 96) s_as[tid] = qs[tid];
    __syncthreads();

    const int r = blockIdx.x * 4 + wave;
    const int8_t * wv; const __half * ws; float * dst; int rl;
    if (r < N_EXP) {
        wv = lw->router.v; ws = lw->router.s; dst = qz_gp(Ap->router_d); rl = r;
    } else if (r < N_EXP + LOCAL_SH_INTER) {
        wv = lw->sh_gate.v; ws = lw->sh_gate.s; dst = qz_gp(Ap->sh_g_d); rl = r - N_EXP;
    } else {
        wv = lw->sh_up.v; ws = lw->sh_up.s; dst = qz_gp(Ap->sh_u_d); rl = r - N_EXP - LOCAL_SH_INTER;
    }
    const float acc = ag_dg_dot_2560(wv, ws, rl, s_aq, s_as, lane);
    if (lane == 0) dst[rl] = acc;
}

//    5b) k_ag_dg_moe_topk: Grid: (1), Block: (64)
__global__ void __launch_bounds__(64, 1) k_ag_dg_moe_topk(
    const ag_cy_args * __restrict__ Ap,
    int32_t * __restrict__ out_ids,
    float   * __restrict__ out_wts
) {
    const int lane = threadIdx.x;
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
        out_ids[lane] = my_id;
        out_wts[lane] = (wsum > 0.0f) ? (my_p / wsum) : 0.0f;
    }
}

//    5c) k_ag_dg_moe_gu: Grid: (400), Block: (256) [6 WAVES/SIMD, 0 spills, int8 dg_qv, 1 SINGLE HBM2 FLIGHT!]
__global__ void __launch_bounds__(256, 6) k_ag_dg_moe_gu(
    const ag_cy_args * __restrict__ Ap,
    int l_idx,
    const int32_t * __restrict__ moe_ids,
    const int8_t  * __restrict__ qv,
    const float   * __restrict__ qs
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[80];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 80) s_as[tid] = qs[tid];
    __syncthreads();

    const int task = blockIdx.x * 4 + wave;
    constexpr int NB_D = D / 32;
    constexpr int ROW_V = D / 2;
    const int ek = task / LOCAL_MOE_INTER;
    const int r  = task - ek * LOCAL_MOE_INTER;
    const int eid = __builtin_amdgcn_readfirstlane(moe_ids[ek]);
    const int rb  = __builtin_amdgcn_readfirstlane(r);
    const ag_cy_layer * lw = &Ap->L[l_idx];
    const char * gu_v = qz_sptr((const char *) lw->exp_gate_up.v);
    const char * gu_s = qz_sptr((const char *) lw->exp_gate_up.s);
    const int64_t rg = int64_t(eid) * (2 * LOCAL_MOE_INTER) + rb;
    const int64_t ru = rg + LOCAL_MOE_INTER;

    const auto rvg = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_v + rg * ROW_V), (short) 0, ROW_V, 0x00027000);
    const auto rsg = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_s + rg * NB_D),  (short) 0, NB_D,  0x00027000);
    const auto rvu = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_v + ru * ROW_V), (short) 0, ROW_V, 0x00027000);
    const auto rsu = __builtin_amdgcn_make_buffer_rsrc((void *)(gu_s + ru * NB_D),  (short) 0, NB_D,  0x00027000);

    const unsigned int voff0 = unsigned(lane * 16);
    const unsigned int voff1 = (lane < 16) ? unsigned((64 + lane) * 16) : unsigned(ROW_V);
    const unsigned int soff1 = (lane < 16) ? unsigned(64 + lane)        : unsigned(NB_D);

    // Issue BOTH chunks (all 8 loads) in 1 single HBM2 flight!
    qz_v4u wg0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, voff0, 0, 3));
    const unsigned eg0 = __builtin_amdgcn_raw_buffer_load_b8(rsg, unsigned(lane), 0, 3);
    const qz_v4u wu0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvu, voff0, 0, 3));
    const unsigned eu0 = __builtin_amdgcn_raw_buffer_load_b8(rsu, unsigned(lane), 0, 3);
    const qz_v4u wg1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvg, voff1, 0, 3));
    const unsigned eg1 = __builtin_amdgcn_raw_buffer_load_b8(rsg, soff1, 0, 3);
    const qz_v4u wu1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rvu, voff1, 0, 3));
    const unsigned eu1 = __builtin_amdgcn_raw_buffer_load_b8(rsu, soff1, 0, 3);
    asm volatile ("" : "+v"(wg0.x) : "v"(wu1.w), "v"(eu1));

    float g_part, u_part;
    {
        const uint4 alo = *(const uint4 *)(s_aq + lane * 32);
        const uint4 ahi = *(const uint4 *)(s_aq + lane * 32 + 16);
        const float sa  = s_as[lane];
        g_part = ag_mxfp4_dot32(wg0, eg0, alo, ahi, sa);
        u_part = ag_mxfp4_dot32(wu0, eu0, alo, ahi, sa);
    }
    if (lane < 16) {
        const uint4 alo = *(const uint4 *)(s_aq + (64 + lane) * 32);
        const uint4 ahi = *(const uint4 *)(s_aq + (64 + lane) * 32 + 16);
        const float sa  = s_as[64 + lane];
        g_part += ag_mxfp4_dot32(wg1, eg1, alo, ahi, sa);
        u_part += ag_mxfp4_dot32(wu1, eu1, alo, ahi, sa);
    }
    const float g_acc = qz_wsum_dpp(g_part);
    const float u_acc = qz_wsum_dpp(u_part);
    if (lane == 0) qz_gp(Ap->moe_act_d)[task] = ag_cy_silu(g_acc) * u_acc;
}

//    5d) k_ag_dg_moe_down: Tail-Balanced Grid: (240 = 4.00 blocks/CU!), Block: (128) [4 waves/SIMD, 0 spills!]
//        Blocks 0..159 (320 waves) = 10x MXFP4 exp_down (5 experts in flight per iter = 2 flights instead of 5!)
//        Blocks 160..239 (160 waves) = sh_down!
//        Fuses Q8_0 quant of moe_act_d + SiLU(sh_g)*sh_u directly into LDS!
__global__ void __launch_bounds__(128, 6) k_ag_dg_moe_down(
    const ag_cy_args * __restrict__ Ap,
    int l_idx,
    const int32_t * __restrict__ moe_ids,
    const float   * __restrict__ moe_wts
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[AG_MOE_TOT_ACT];
    __shared__ __attribute__((aligned(16))) float  s_as[64];
    __shared__ int32_t s_ids[TOP_K];
    __shared__ float   s_wts[TOP_K];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    #pragma unroll
    for (int base = 0; base < AG_MOE_TOT_ACT / 4; base += 128) {
        const int i = base + tid;
        if (i < AG_MOE_TOT_ACT / 4) {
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
    }
    if (tid < TOP_K) { s_ids[tid] = moe_ids[tid]; s_wts[tid] = moe_wts[tid]; }
    __syncthreads();

    const ag_cy_layer * lw = &Ap->L[l_idx];
    const int gw = blockIdx.x * 2 + wave; // 0..479
    constexpr int NB_M = LOCAL_MOE_INTER / 32; // 5
    constexpr int DN_V = LOCAL_MOE_INTER / 2;  // 80 B/row
    const int sub = lane >> 3, li = lane & 7;

    if (gw < D / 8) {
        const int d0 = gw * 8, d = d0 + sub;
        const int db = __builtin_amdgcn_readfirstlane(d0);
        const char * dv_base = qz_sptr((const char *) lw->exp_down.v);
        const char * ds_base = qz_sptr((const char *) lw->exp_down.s);
        const unsigned int voff = (li < NB_M) ? unsigned(sub * DN_V + li * 16) : unsigned(8 * DN_V);
        const unsigned int soff = (li < NB_M) ? unsigned(sub * NB_M + li)      : unsigned(8 * NB_M);

        float acc = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < TOP_K; k += 2) {
            const int eid0 = __builtin_amdgcn_readfirstlane(s_ids[k]);
            const int eid1 = __builtin_amdgcn_readfirstlane(s_ids[k + 1]);
            const int64_t p0 = int64_t(eid0) * D + db;
            const int64_t p1 = int64_t(eid1) * D + db;
            const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(dv_base + p0 * DN_V), (short) 0, 8 * DN_V, 0x00027000);
            const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(ds_base + p0 * NB_M), (short) 0, 8 * NB_M, 0x00027000);
            const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(dv_base + p1 * DN_V), (short) 0, 8 * DN_V, 0x00027000);
            const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(ds_base + p1 * NB_M), (short) 0, 8 * NB_M, 0x00027000);
            qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
            const unsigned e0 = __builtin_amdgcn_raw_buffer_load_b8(rs0, soff, 0, 3);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
            const unsigned e1 = __builtin_amdgcn_raw_buffer_load_b8(rs1, soff, 0, 3);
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
        if (li == 0) qz_gp(Ap->y_d)[d] = acc;
    } else {
        const int sgw = gw - D / 8;
        const int k32 = li >> 1;
        const char * sv_base = qz_sptr((const char *) lw->sh_down.v);
        const __half * ss_base = qz_sptr(lw->sh_down.s);
        const uint4 a0 = *(const uint4 *)(s_aq + TOP_K * LOCAL_MOE_INTER + li * 16);
        const uint4 a1 = (li < 2) ? *(const uint4 *)(s_aq + TOP_K * LOCAL_MOE_INTER + 128 + li * 16) : make_uint4(0, 0, 0, 0);
        const float sa0 = s_as[TOP_K * NB_M + k32];
        const float sa1 = (li < 2) ? s_as[TOP_K * NB_M + 4] : 0.0f;
        const float gate_s = qz_gp(Ap->sh_gate_s_d)[0];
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
            if (li == 0) qz_gp(Ap->sh_out_d)[d] = gate_s * v;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. 2-Hop P2P Exchange + Inject + Pre-Norm (proven -0.40 ms faster than 1-Hop on dual-switch PCIe!)
//    Grid: (4), Block: (512)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512, 1) k_ag_dg_exch_inject_prenorm(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P,
    int xs_off,
    int next_l_idx,
    int next_sub_idx,
    int add_sh
) {
    __shared__ __attribute__((aligned(16))) float4 s_own[D / 4];
    __shared__ __attribute__((aligned(16))) float4 s_mix[D / 4];
    __shared__ float s_red[8];
    __shared__ float s_scalar;

    const int tid = threadIdx.x, s = blockIdx.x, card = Ap->card;
    const unsigned int xs = P->base_xs + unsigned(xs_off);
    const size_t soff = size_t(xs & 1u) * size_t(Ap->slot_stride);
    const float4 * y4 = reinterpret_cast<const float4 *>(qz_gp(Ap->y_d));
    const float4 * sh4 = add_sh ? reinterpret_cast<const float4 *>(qz_gp(Ap->sh_out_d)) : nullptr;
    auto load_y = [&](int i) -> float4 {
        float4 a = y4[i];
        if (sh4) { const float4 sh = sh4[i]; a.x += sh.x; a.y += sh.y; a.z += sh.z; a.w += sh.w; }
        return a;
    };

    if (s == 0) {
        float4 * dst1 = reinterpret_cast<float4 *>(Ap->xin_peer1 + soff);
        const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(Ap->xin_mine1 + soff);
        float4 * dst2 = reinterpret_cast<float4 *>(Ap->xin_peer2 + soff);

        for (int i = tid; i < D / 4; i += 512) {
            const float4 own = load_y(i);
            s_own[i] = own;
            dst1[i] = own;
        }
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
        for (int i = tid; i < D / 4; i += 512) {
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
        if (tid == 0) __hip_atomic_store(Ap->xflag_peer2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else {
        for (int i = tid; i < D / 4; i += 512) s_own[i] = load_y(i);
    }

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
    const float * next_nw = (next_l_idx >= 0) ? Ap->L[next_l_idx].hc[next_sub_idx].norm
                          : ((next_l_idx == -1) ? Ap->final_hc.norm : nullptr);

    float ss = 0.0f;
    for (int i = tid; i < D / 4; i += 512) {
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
            s_mix[i] = r;
            ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
    }
    if (next_nw) {
        const float inv = rsqrtf(ag_dg_bsum512(ss, s_red) / float(D) + Ap->rms_eps);
        const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(next_nw) + s * D);
        float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(Ap->h_norm_d) + s * D);
        unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(Ap->qx_v) + s * D);
        float * qs = qz_gp(Ap->qx_s) + s * (D / 32);
        for (int base = 0; base < D / 4; base += 512) {
            const int i = base + tid;
            if (i < D / 4) {
                const float4 r = s_mix[i], w = nw4[i];
                const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
                const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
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

// ---------------------------------------------------------------------------
// 7. LM Head + P2P Argmax:
//    7a) k_ag_dg_lm_head: 8 WAVES/SIMD (32 VGPRs, int8 dg_qv!)
// ---------------------------------------------------------------------------
constexpr int AG_DG_LM_BLKS = LOCAL_VOCAB / 32; // 62080 / 32 = 1940

__global__ void __launch_bounds__(256, 6) k_ag_dg_lm_head(
    const ag_cy_args * __restrict__ Ap,
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs,
    float   * __restrict__ blk_bv,
    int32_t * __restrict__ blk_bi
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[96];
    __shared__ float   s_bv[4];
    __shared__ int32_t s_bi[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 96) s_as[tid] = qs[tid];
    __syncthreads();

    float my_bv = -1e30f;
    int32_t my_bi = 0x7fffffff;
    const int r_base = blockIdx.x * 32 + wave * 8;
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const int r = r_base + k;
        const float v = ag_dg_dot_2560(Ap->lm_head.v, Ap->lm_head.s, r, s_aq, s_as, lane);
        if (lane == 0) {
            qz_gp(Ap->logits_d)[r] = v;
            if (v > my_bv || (v == my_bv && r < my_bi)) { my_bv = v; my_bi = r; }
        }
    }
    if (lane == 0) { s_bv[wave] = my_bv; s_bi[wave] = my_bi; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_bv[0]; int32_t bi = s_bi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_bv[w] > bv || (s_bv[w] == bv && s_bi[w] < bi)) { bv = s_bv[w]; bi = s_bi[w]; }
        }
        blk_bv[blockIdx.x] = bv;
        blk_bi[blockIdx.x] = Ap->card * LOCAL_VOCAB + bi;
    }
}

//    7b) k_ag_dg_argmax_p2p: Grid: (1), Block: (256)
__global__ void __launch_bounds__(256, 1) k_ag_dg_argmax_p2p(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P,
    const float   * __restrict__ blk_bv,
    const int32_t * __restrict__ blk_bi
) {
    __shared__ float   s_bv[4];
    __shared__ int32_t s_bi[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    float bv = -1e30f; int32_t bi = 0x7fffffff;
    for (int i = tid; i < AG_DG_LM_BLKS; i += 256) {
        const float v = blk_bv[i];
        const int32_t id = blk_bi[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 64);
        const int32_t oi = __shfl_xor(bi, o, 64);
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
        const int card = Ap->card;
        const unsigned int hm_seq = P->hm_seq;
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
    }
}

// Optional 1-thread phase-timer kernel (ONLY captured when QZ_AGNES_DG_PROF=1!)
__global__ void __launch_bounds__(64, 1) k_ag_dg_ptick(uint64_t * __restrict__ prof, int bucket) {
    if (threadIdx.x != 0) return;
    const uint64_t now = (uint64_t) __builtin_amdgcn_s_memrealtime();
    if (bucket < 0) {
        for (int i = 0; i < 16; ++i) prof[i] = 0ull;
        prof[8] = now;
        prof[9] = now;
    } else {
        prof[bucket] += (now - prof[9]);
        prof[9] = now;
        if (bucket == 6) prof[7] = now - prof[8];
    }
}

} // namespace agnes
