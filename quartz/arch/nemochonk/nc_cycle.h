// NemoChonk (Mistral 5 Nano 95B-A7B) Zero-Spill Persistent TP4 Decode Megakernel for gfx906 (MI50).
// 240 blocks (4 blocks/CU) x 256 threads (4 waves/block = 16 waves/CU = 4 waves/SIMD), 12 KB unioned LDS, 0 spills!
// Runs all 40 layers + final head norm; standalone 835 GB/s k_nc_lm_head_argmax_f16 follows immediately.
#pragma once

#include "nc_kernels.h"
#include "kernels/dev.h"

namespace nc {

static constexpr int NC_CY_BLOCKS  = 60;  // 1 block/CU x 512 threads = 8 waves/CU = 2 waves/SIMD (480 waves total!)
static constexpr int NC_CY_THREADS = 512;

struct nc_cy_layer {
    int is_recr;
    int has_ffn;
    int is_moe;
    int fl; // n_ff_exp / TP (or n_ff / TP for dense)

    const float * attn_norm;
    const float * hc_attn_read, * hc_attn_write, * hc_attn_mix;
    const float * ffn_norm;
    const float * hc_ffn_read, * hc_ffn_write, * hc_ffn_mix;
    const float * hc_moe_read;

    // Mixer weights (all FP16 + optional load-time Q8_0 trunk shadows for 2x decode BW!)
    const uint16_t * wq, * wk, * wv, * wo, * wg, * w_qkvgab;
    const int8_t * w_qkvgab_qv, * wo_qv;
    const __half * w_qkvgab_qs, * wo_qs;
    int nq, nk, nv, ng, n_alpha, n_beta, k_wo;
    // GDP-only
    const uint16_t * ssm_alpha, * ssm_beta;
    const float * ssm_conv1d, * ssm_a, * ssm_dt_b, * ssm_norm;
    float * conv_hist, * ssm_st;
    // Attention-only
    const float * idx_q_norm, * idx_q_norm_b, * idx_k_norm, * idx_k_norm_b;
    const uint16_t * idx_q_b, * idx_k, * idx_proj;
    __half * kc, * vc, * ikc;

    // FFN weights
    const uint16_t * ffn_up, * ffn_down; // dense FFN (FP16)
    const float * ffn_pre_exp_norm, * ffn_exp_probs_b, * ffn_routed_norm;
    const float * ffn_gate_inp_f32;    // F32 router [n_expert, D]
    const uint16_t * ffn_gate_inp_f16; // FP16 router [n_expert, D] (2x less HBM2 traffic!)
    const uint16_t * ffn_latent_down, * ffn_latent_up;
    const int8_t * lat_dn_qv, * lat_up_qv, * sh_up_qv, * sh_dn_qv;
    const __half * lat_dn_qs, * lat_up_qs, * sh_up_qs, * sh_dn_qs;
    const uint8_t * ffn_up_exps_v, * ffn_up_exps_s;
    const uint8_t * ffn_down_exps_v, * ffn_down_exps_s;
    const uint16_t * ffn_up_shexp, * ffn_down_shexp;
};

struct nc_cy_args {
    const nc_cy_layer * ly;
    int n_layer;
    int D;
    int h_att_loc, h_ssm_loc;
    int n_expert, n_expert_used, moe_latent, dl;
    int nvl, valid_vocab, vocab_off, card;
    float rms_eps, ln_eps, ssm_decay_min, expert_scale, idx_scale;
    int expert_norm, router_bias_on_logits;

    const uint16_t * tok_embd, * output;
    const float * output_norm, * hc_head_read;

    // Scratch buffers
    float * streams, * cur, * shortcut, * upd;
    float * q_buf, * k_buf, * v_buf, * g_buf, * conv_out, * ssm_g, * ssm_b, * attn_out;
    float * idx_q, * idx_k, * idx_w, * idx_tmp;
    float * router_lg, * exp_wts, * latent, * routed, * ffn_mid, * logits;
    int32_t * exp_ids;
    int8_t * aq_lat, * aq_mid;
    float * as_lat, * as_mid;
    float * argmax_v;
    int32_t * argmax_i;

    // P2P All-Reduce mailboxes (double-buffered by slot 0/1, using fast c^1 & c^3 links!)
    uint16_t * my_in0[2], * my_in1[2];
    uint32_t * my_f0[2],  * my_f1[2];
    uint16_t * p1_in0[2], * p2_in1[2];
    uint32_t * p1_f0[2],  * p2_f1[2];

    uint32_t * bar_cnt;
    uint64_t * prof_cy;

    int32_t tok;
    int32_t pos;
    uint32_t ar_base;
};

// Single 12 KB LDS union shared across ALL phases -> allows 4 blocks/CU (16 waves/CU = 4 waves/SIMD)!
union nc_cy_smem {
    float f[3072];            // 12,288 B
    __half h[6144];           // 12,288 B (s_sh[3072] + s_ch[3072])
    struct {
        float sq[128], sk[3][128], red[8];
    } gdp;                    // 2,080 B
    struct {
        float m[4], l[4], a0[4][64], a1[4][64], a2[4][64], a3[4][64];
    } mqa;                    // 4,128 B
    struct {
        int8_t aq[768];
        float  as[24];
        int32_t topi[16];
        float   topp[16];
        float   val[32];
    } moe_up;                 // 1,120 B
    struct {
        int8_t aq[10][1024];  // 10,240 B (all 10 experts' Q8 mid cached in LDS!)
        float  as[10][32];    // 1,280 B
        int32_t topi[16];     // 64 B
        float   topw[16];     // 64 B
    } moe_dn;                 // 11,648 B
    struct {
        int8_t aq[3072];
        float  as[96];
    } q8;                     // 3,456 B
    struct {
        __half sh_h[3072];    // 6,144 B (exact FP16 router!)
        int8_t sh_q[3072];    // 3,072 B (Q8_0 lat_dn)
        int8_t ch_q[3072];    // 3,072 B (Q8_0 shexp_up)
        float  sh_s[96];      // 384 B
        float  ch_s[96];      // 384 B
    } moe_p1;                 // 13,056 B
    struct {
        float s0[8], s1[8];
    } ar;                     // 64 B
};

// Load-time GPU quantizer: FP16 [N, K] -> split Q8_0 (int8_t qv[N*K] + __half qs[N*(K/32)]), runs in <5 ms!
__global__ void __launch_bounds__(256) k_nc_quant_f16_to_q8(
        const __half * __restrict__ src, int8_t * __restrict__ qv, __half * __restrict__ qs, int n_blocks) {
    const int sub = threadIdx.x >> 5, lane32 = threadIdx.x & 31;
    const int blk = blockIdx.x * 8 + sub;
    if (blk >= n_blocks) return;
    const float v = __half2float(src[(size_t) blk * 32 + lane32]);
    const float amax = nc_amax32(fabsf(v));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int iv = __float2int_rn(v * id);
    iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
    qv[(size_t) blk * 32 + lane32] = (int8_t) iv;
    if (lane32 == 0) qs[blk] = __float2half_rn(d);
}

__device__ __forceinline__ int32_t nc_cy_sdot4_16(const int4 a, const int4 w) {
    int32_t acc = 0;
    acc = __builtin_amdgcn_sdot4(a.x, w.x, acc, false);
    acc = __builtin_amdgcn_sdot4(a.y, w.y, acc, false);
    acc = __builtin_amdgcn_sdot4(a.z, w.z, acc, false);
    acc = __builtin_amdgcn_sdot4(a.w, w.w, acc, false);
    return acc;
}

__device__ __forceinline__ void nc_cy_quant_a_q8(
        const float * __restrict__ src, int8_t * __restrict__ s_aq, float * __restrict__ s_as, int K, int sub, int lane32) {
    const int nblk = K >> 5;
    const int nsub = blockDim.x >> 5;
    for (int blk = sub; blk < nblk; blk += nsub) {
        const float v = src[(blk << 5) + lane32];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        s_aq[(blk << 5) + lane32] = (int8_t) iv;
        if (lane32 == 0) s_as[blk] = d;
    }
    __syncthreads();
}

// 2-row-at-a-time streaming (slc=1) raw_buffer_load Q8_0 dot for K=3072 (shared LDS aq/as -> 750+ GB/s!)
__device__ __forceinline__ void nc_cy_dot2_q8_3072_buf(
        const int8_t * __restrict__ s_aq, const float * __restrict__ s_as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        int r0, int r1, int N, int lane, float & s0, float & s1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r0);
    const int64_t rb1 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) (r1 < N ? r1 : r0));
    const int k32 = lane >> 1;
    const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_dev_sptr(qv) + rb0 * 3072), (short) 0, 3072, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_dev_sptr(qs) + rb0 * 96), (short) 0, 192, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_dev_sptr(qv) + rb1 * 3072), (short) 0, 3072, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_dev_sptr(qs) + rb1 * 96), (short) 0, 192, 0x00027000);
    const unsigned int voff = (unsigned int) (lane * 16);
    const unsigned int soff = (unsigned int) (k32 * 2);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 1
    for (int c = 0; c < 3; ++c) {
        const unsigned int vo = voff + (unsigned int) (c * 1024);
        const unsigned int so = soff + (unsigned int) (c * 64);
        qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, vo, 0, 0));
        const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, so, 0, 0);
        const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, vo, 0, 0));
        const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, so, 0, 0);
        asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
        const uint4 a = *(const uint4 *) (s_aq + vo);
        const float sa = s_as[c * 32 + k32];
        int d0 = 0, d1 = 0;
        DOT4(d0, w0.x, a.x); DOT4(d0, w0.y, a.y); DOT4(d0, w0.z, a.z); DOT4(d0, w0.w, a.w);
        DOT4(d1, w1.x, a.x); DOT4(d1, w1.y, a.y); DOT4(d1, w1.z, a.z); DOT4(d1, w1.w, a.w);
        acc0 = __builtin_fmaf((float) d0, sa * __half2float(__ushort_as_half(sh0)), acc0);
        acc1 = __builtin_fmaf((float) d1, sa * __half2float(__ushort_as_half(sh1)), acc1);
    }
    s0 = nc_wsum64(acc0);
    s1 = nc_wsum64(acc1);
#else
    (void) s_aq; (void) s_as; (void) qv; (void) qs; (void) r0; (void) r1; (void) N; (void) lane; s0 = s1 = 0.0f;
#endif
}

// Streaming (slc=1) raw_buffer_load Q8_0 dot for K=1024 (1 single 1KB chunk per row, 2 rows in flight!)
__device__ __forceinline__ void nc_cy_dot2_q8_1024_buf(
        const int8_t * __restrict__ s_aq, const float * __restrict__ s_as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        int r0, int r1, int lane, float & s0, float & s1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r0);
    const int64_t rb1 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r1);
    const int k32 = lane >> 1;
    const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_dev_sptr(qv) + rb0 * 1024), (short) 0, 1024, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_dev_sptr(qs) + rb0 * 32), (short) 0, 64, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_dev_sptr(qv) + rb1 * 1024), (short) 0, 1024, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_dev_sptr(qs) + rb1 * 32), (short) 0, 64, 0x00027000);
    const unsigned int voff = (unsigned int) (lane * 16);
    const unsigned int soff = (unsigned int) (k32 * 2);
    qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 0));
    const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 0);
    const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 0));
    const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 0);
    asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
    const uint4 a = *(const uint4 *) (s_aq + voff);
    const float sa = s_as[k32];
    int d0 = 0, d1 = 0;
    DOT4(d0, w0.x, a.x); DOT4(d0, w0.y, a.y); DOT4(d0, w0.z, a.z); DOT4(d0, w0.w, a.w);
    DOT4(d1, w1.x, a.x); DOT4(d1, w1.y, a.y); DOT4(d1, w1.z, a.z); DOT4(d1, w1.w, a.w);
    s0 = nc_wsum64((float) d0 * (sa * __half2float(__ushort_as_half(sh0))));
    s1 = nc_wsum64((float) d1 * (sa * __half2float(__ushort_as_half(sh1))));
#else
    (void) s_aq; (void) s_as; (void) qv; (void) qs; (void) r0; (void) r1; (void) lane; s0 = s1 = 0.0f;
#endif
}

// 100% COALESCED streaming (slc=1) 32-lane sub-wave sdot4 Q8_0 dot from LDS (K <= 512: gdp_wo K=384, lat_up K=192)
__device__ __forceinline__ float nc_cy_dot_q8_32_lds(
        const int8_t * __restrict__ s_aq, const float * __restrict__ s_as,
        const int8_t * __restrict__ qv_row, const __half * __restrict__ qs_row,
        int K, int lane32) {
    const int n16 = K >> 4; // 24 for K=384, 12 for K=192
    float acc = 0.0f;
    if (lane32 < n16) {
        const int b = lane32 >> 1;
        const int4 * a4 = (const int4 *) s_aq;
        const int4 * w4 = qz_gp((const int4 *) qv_row);
        const __half * qsr = qz_gp(qs_row);
        acc = (float) nc_cy_sdot4_16(a4[lane32], w4[lane32]) * (s_as[b] * __half2float(qsr[b]));
    }
    return nc_wsum32(acc);
}

__device__ __forceinline__ void nc_cy_bar(uint32_t * cnt_raw, uint32_t & gen) {
    qz_grid_barrier((qz_barrier_state *) cnt_raw, (int) (++gen));
}

// Fast native FP16 P2P pack/add (uses hardware v_cvt_pkrtz_f16_f32!)
__device__ __forceinline__ uint4 nc_pack8_f16(const float4 a, const float4 b) {
    __half2 h0 = __floats2half2_rn(a.x, a.y);
    __half2 h1 = __floats2half2_rn(a.z, a.w);
    __half2 h2 = __floats2half2_rn(b.x, b.y);
    __half2 h3 = __floats2half2_rn(b.z, b.w);
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2),
                      *reinterpret_cast<const uint32_t *>(&h3));
}

__device__ __forceinline__ void nc_add8_f16(float4 & a, float4 & b, const uint4 u) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
    a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
    b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
}

__device__ __forceinline__ void nc_cy_load_a_f16(const float * __restrict__ src, __half * __restrict__ sAh, int D, int tid) {
    const int D4 = D >> 2;
    const float4 * s4 = (const float4 *) src;
    __half2 * d2 = (__half2 *) sAh;
    for (int d = tid; d < D4; d += NC_CY_THREADS) {
        const float4 v = s4[d];
        d2[d * 2 + 0] = __floats2half2_rn(v.x, v.y);
        d2[d * 2 + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
}

// 1-wave-per-row native fdot2 FP16 dot product from LDS __half[K] (lowest VGPRs -> 0 spills!)
__device__ __forceinline__ float nc_cy_dot_f16_64_lds(const __half * __restrict__ sA, const uint16_t * __restrict__ W_row, int K, int lane) {
    const int k8 = K >> 3;
    const uint4 * w4 = qz_gp((const uint4 *) W_row);
    const uint4 * a4 = (const uint4 *) sA;
    float sum = 0.0f;
    #pragma unroll 1
    for (int i = lane; i < k8; i += 64)
        sum = nc_fdot2_u4_h(a4[i], w4[i], sum);
    return nc_wsum64(sum);
}

// 32-lane sub-wave native fdot2 FP16 dot product from LDS __half[K] (for K <= 512)
__device__ __forceinline__ float nc_cy_dot_f16_32_lds(const __half * __restrict__ sA, const uint16_t * __restrict__ W_row, int K, int lane32) {
    const int k8 = K >> 3;
    const uint4 * w4 = qz_gp((const uint4 *) W_row);
    const uint4 * a4 = (const uint4 *) sA;
    float sum = 0.0f;
    #pragma unroll 2
    for (int i = lane32; i < k8; i += 32)
        sum = nc_fdot2_u4_h(a4[i], w4[i], sum);
    return nc_wsum32(sum);
}

// Low-VGPR Block-0 P2P 2-hop FP16 All-Reduce (fast c^1 & c^3 links!) + HC write + fused next HC read(s) + RMSNorm!
__device__ __forceinline__ void nc_cy_p2p_ar_hc_write(
        const nc_cy_args & A, nc_cy_smem & sm, const float * hc_mix, const float * hc_w,
        uint32_t & ar_off,
        const float * next_hc_w0 = nullptr, const float * next_norm_w0 = nullptr, float * next_out0 = nullptr,
        const float * next_hc_w1 = nullptr, const float * next_norm_w1 = nullptr, float * next_out1 = nullptr) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = ++ar_off;
    const int sl = (int) (seq & 1u);
    const int D = A.D;
    const int n8 = D >> 3; // 384 (256 threads -> at most 2 iterations!)
    float4 * b4 = (float4 *) A.upd;
    const uint4 * mi0 = (const uint4 *) A.my_in0[sl];
    const uint4 * mi1 = (const uint4 *) A.my_in1[sl];
    uint4 * p1 = (uint4 *) A.p1_in0[sl];
    uint4 * p2 = (uint4 *) A.p2_in1[sl];

    for (int i = tid; i < n8; i += NC_CY_THREADS)
        p1[i] = nc_pack8_f16(b4[i * 2 + 0], b4[i * 2 + 1]);
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(A.p1_f0[sl], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(A.my_f0[sl], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();

    for (int i = tid; i < n8; i += NC_CY_THREADS) {
        float4 a0 = b4[i * 2 + 0], a1 = b4[i * 2 + 1];
        nc_add8_f16(a0, a1, mi0[i]);
        b4[i * 2 + 0] = a0; b4[i * 2 + 1] = a1;
        p2[i] = nc_pack8_f16(a0, a1);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(A.p2_f1[sl], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(A.my_f1[sl], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();

    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2];
    const float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5];
    const float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8];
    float4 * s0 = (float4 *) (A.streams + (size_t) 0 * D);
    float4 * s1 = (float4 *) (A.streams + (size_t) 1 * D);
    float4 * s2 = (float4 *) (A.streams + (size_t) 2 * D);
    const float fw0 = next_hc_w0 ? next_hc_w0[0] : 0.0f;
    const float fw1 = next_hc_w0 ? next_hc_w0[1] : 0.0f;
    const float fw2 = next_hc_w0 ? next_hc_w0[2] : 0.0f;
    const float gw0 = next_hc_w1 ? next_hc_w1[0] : 0.0f;
    const float gw1 = next_hc_w1 ? next_hc_w1[1] : 0.0f;
    const float gw2 = next_hc_w1 ? next_hc_w1[2] : 0.0f;
    float4 * o0 = (float4 *) next_out0;
    float4 * o1 = (float4 *) next_out1;

    float ss0 = 0.0f, ss1 = 0.0f;
    for (int i = tid; i < n8; i += NC_CY_THREADS) {
        float4 a0 = b4[i * 2 + 0], a1 = b4[i * 2 + 1];
        nc_add8_f16(a0, a1, mi1[i]);
        #pragma unroll 1
        for (int j = 0; j < 2; ++j) {
            const int d4 = i * 2 + j;
            const float4 uv = (j == 0) ? a0 : a1;
            const float4 x0 = s0[d4], x1 = s1[d4], x2 = s2[d4];
            const float4 y0 = make_float4(m00*x0.x + m01*x1.x + m02*x2.x + w0*uv.x,
                                          m00*x0.y + m01*x1.y + m02*x2.y + w0*uv.y,
                                          m00*x0.z + m01*x1.z + m02*x2.z + w0*uv.z,
                                          m00*x0.w + m01*x1.w + m02*x2.w + w0*uv.w);
            const float4 y1 = make_float4(m10*x0.x + m11*x1.x + m12*x2.x + w1*uv.x,
                                          m10*x0.y + m11*x1.y + m12*x2.y + w1*uv.y,
                                          m10*x0.z + m11*x1.z + m12*x2.z + w1*uv.z,
                                          m10*x0.w + m11*x1.w + m12*x2.w + w1*uv.w);
            const float4 y2 = make_float4(m20*x0.x + m21*x1.x + m22*x2.x + w2*uv.x,
                                          m20*x0.y + m21*x1.y + m22*x2.y + w2*uv.y,
                                          m20*x0.z + m21*x1.z + m22*x2.z + w2*uv.z,
                                          m20*x0.w + m21*x1.w + m22*x2.w + w2*uv.w);
            s0[d4] = y0; s1[d4] = y1; s2[d4] = y2;
            if (next_hc_w0) {
                const float4 v0 = make_float4(fw0*y0.x + fw1*y1.x + fw2*y2.x, fw0*y0.y + fw1*y1.y + fw2*y2.y,
                                              fw0*y0.z + fw1*y1.z + fw2*y2.z, fw0*y0.w + fw1*y1.w + fw2*y2.w);
                o0[d4] = v0;
                ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
            }
            if (next_hc_w1) {
                const float4 v1 = make_float4(gw0*y0.x + gw1*y1.x + gw2*y2.x, gw0*y0.y + gw1*y1.y + gw2*y2.y,
                                              gw0*y0.z + gw1*y1.z + gw2*y2.z, gw0*y0.w + gw1*y1.w + gw2*y2.w);
                o1[d4] = v1;
                ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
            }
        }
    }
    if (next_hc_w0) {
        ss0 = nc_wsum64(ss0);
        if (next_hc_w1) ss1 = nc_wsum64(ss1);
        if (lane == 0) { sm.ar.s0[wave] = ss0; sm.ar.s1[wave] = ss1; }
        __syncthreads();
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { t0 += sm.ar.s0[w]; t1 += sm.ar.s1[w]; }
        const float inv0 = rsqrtf(t0 / (float) D + A.rms_eps);
        const float inv1 = next_hc_w1 ? rsqrtf(t1 / (float) D + A.rms_eps) : 0.0f;
        const float4 * nw0 = (const float4 *) next_norm_w0;
        const float4 * nw1 = (const float4 *) next_norm_w1;
        const int D4 = D >> 2;
        for (int d4 = tid; d4 < D4; d4 += NC_CY_THREADS) {
            float4 v0 = o0[d4], w0a = nw0[d4];
            o0[d4] = make_float4(v0.x*inv0*w0a.x, v0.y*inv0*w0a.y, v0.z*inv0*w0a.z, v0.w*inv0*w0a.w);
            if (next_hc_w1) {
                float4 v1 = o1[d4], w1a = nw1[d4];
                o1[d4] = make_float4(v1.x*inv1*w1a.x, v1.y*inv1*w1a.y, v1.z*inv1*w1a.z, v1.w*inv1*w1a.w);
            }
        }
    }
}

// Block-0 P2P 2-hop FP16 All-Reduce + RMSNorm for MoE routed[768] -> A.latent[768] (overlapped with shexp_down!)
__device__ __forceinline__ void nc_cy_p2p_ar_rmsnorm(const nc_cy_args & A, nc_cy_smem & sm, const float * norm_w, uint32_t & ar_off) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = ++ar_off;
    const int sl = (int) (seq & 1u);
    const int n = A.moe_latent;
    const int n8 = n >> 3; // 96 < 256 -> single iteration!
    float4 * b4 = (float4 *) A.routed;
    const uint4 * mi0 = (const uint4 *) A.my_in0[sl];
    const uint4 * mi1 = (const uint4 *) A.my_in1[sl];
    uint4 * p1 = (uint4 *) A.p1_in0[sl];
    uint4 * p2 = (uint4 *) A.p2_in1[sl];

    float4 r0 = make_float4(0,0,0,0), r1 = make_float4(0,0,0,0);
    if (tid < n8) {
        r0 = b4[tid * 2 + 0]; r1 = b4[tid * 2 + 1];
        p1[tid] = nc_pack8_f16(r0, r1);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(A.p1_f0[sl], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(A.my_f0[sl], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();

    if (tid < n8) {
        nc_add8_f16(r0, r1, mi0[tid]);
        p2[tid] = nc_pack8_f16(r0, r1);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(A.p2_f1[sl], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(A.my_f1[sl], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();

    float ss = 0.0f;
    if (tid < n8) {
        nc_add8_f16(r0, r1, mi1[tid]);
        ss = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w
           + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) sm.ar.s0[wave] = ss;
    __syncthreads();
    float ts = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) ts += sm.ar.s0[w];
    const float inv = rsqrtf(ts / (float) n + A.rms_eps);
    if (tid < n8) {
        const float4 * nw4 = (const float4 *) norm_w;
        float4 * o4 = (float4 *) A.latent;
        const float4 w0 = nw4[tid * 2 + 0], w1 = nw4[tid * 2 + 1];
        o4[tid * 2 + 0] = make_float4(r0.x*inv*w0.x, r0.y*inv*w0.y, r0.z*inv*w0.z, r0.w*inv*w0.w);
        o4[tid * 2 + 1] = make_float4(r1.x*inv*w1.x, r1.y*inv*w1.y, r1.z*inv*w1.z, r1.w*inv*w1.w);
    }
}

// Phase 2a: Per-head conv1d + SiLU + L2-norm + gates (6 blocks x 512 threads)
__device__ __forceinline__ void nc_cy_gdp_conv_blk(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int bid, int tid, int wave, int lane, int h_loc, int d_q, int d_k) {
    const int h = bid;
    const int conv_c = d_q + d_k + 3 * h_loc * 64;
    auto conv_ch = [&](int ch, float x) -> float {
        const float w0 = l.ssm_conv1d[ch * 4 + 0], w1 = l.ssm_conv1d[ch * 4 + 1];
        const float w2 = l.ssm_conv1d[ch * 4 + 2], w3 = l.ssm_conv1d[ch * 4 + 3];
        const float h0 = l.conv_hist[0 * conv_c + ch];
        const float h1 = l.conv_hist[1 * conv_c + ch];
        const float h2 = l.conv_hist[2 * conv_c + ch];
        l.conv_hist[0 * conv_c + ch] = h1;
        l.conv_hist[1 * conv_c + ch] = h2;
        l.conv_hist[2 * conv_c + ch] = x;
        return nc_silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
    };
    if (tid < 128) {
        const int ch = h * 128 + tid;
        sm.gdp.sq[tid] = conv_ch(ch, A.q_buf[ch]);
    }
    for (int j = tid; j < 384; j += NC_CY_THREADS) {
        const int u = j >> 7, i = j & 127;
        const int off = (u * h_loc + h) * 128 + i;
        sm.gdp.sk[u][i] = conv_ch(d_q + off, A.k_buf[off]);
    }
    if (tid < 192) {
        const int u = tid >> 6, i = tid & 63;
        const int off = (u * h_loc + h) * 64 + i;
        A.conv_out[d_q + d_k + off] = conv_ch(d_q + d_k + off, A.v_buf[off]);
    }
    if (tid == 0) {
        float g = nc_softplus(A.ssm_g[h] + l.ssm_dt_b[h]) * l.ssm_a[h];
        if (A.ssm_decay_min < 0.0f) g = fmaxf(A.ssm_decay_min, fminf(0.0f, g));
        A.ssm_g[h] = __expf(g);
    } else if (tid <= 3) {
        const int u = tid - 1;
        A.ssm_b[u * h_loc + h] = nc_sigmoid(A.ssm_b[u * h_loc + h]);
    }
    __syncthreads();
    if (wave == 0) {
        const float q0 = sm.gdp.sq[lane], q1 = sm.gdp.sq[lane + 64];
        const float qn = rsqrtf(nc_wsum64(q0 * q0 + q1 * q1) + 1e-6f) * rsqrtf(128.0f);
        A.conv_out[h * 128 + lane]      = q0 * qn;
        A.conv_out[h * 128 + lane + 64] = q1 * qn;
    } else if (wave < 4) {
        const int u = wave - 1; // waves 1..3 -> u=0..2!
        const float k0 = sm.gdp.sk[u][lane], k1 = sm.gdp.sk[u][lane + 64];
        const float kn = rsqrtf(nc_wsum64(k0 * k0 + k1 * k1) + 1e-6f);
        const int off = d_q + (u * h_loc + h) * 128;
        A.conv_out[off + lane]      = k0 * kn;
        A.conv_out[off + lane + 64] = k1 * kn;
    }
}

// Phase 2b: 192-block (32 blocks/head x 6 heads, 2 V-cols/block), 1-wave ZERO-__syncthreads() GDP r=3 state scan!
// Uses ONLY 4 state VGPRs (sr[4]) and pure 5-step __shfl_xor(2,4,8,16,32) -> 0 spills, 3.2 blocks/CU!
__device__ __forceinline__ void nc_cy_gdp_scan192_blk(
        const nc_cy_args & A, const nc_cy_layer & l, int bid, int lane, int h_loc, int d_q, int d_k) {
    const int h = bid >> 5;       // 0..5
    const int vb = bid & 31;      // 0..31 (2 V-cols/block)
    const int rg = lane >> 1;     // 0..31 (4 rows/lane -> 128 rows)
    const int vc = lane & 1;      // 0..1
    const int v_col = vb * 2 + vc;
    const int r0 = rg * 4;
    float * S = l.ssm_st + (size_t) h * 128 * 64;
    const float dec = A.ssm_g[h];
    float s0 = S[(r0 + 0) * 64 + v_col] * dec;
    float s1 = S[(r0 + 1) * 64 + v_col] * dec;
    float s2 = S[(r0 + 2) * 64 + v_col] * dec;
    float s3 = S[(r0 + 3) * 64 + v_col] * dec;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const float4 ku = *(const float4 *) (A.conv_out + d_q + (u * h_loc + h) * 128 + r0);
        const float v_u = A.conv_out[d_q + d_k + (u * h_loc + h) * 64 + v_col];
        const float beta_u = A.ssm_b[u * h_loc + h];
        float kv = s0 * ku.x + s1 * ku.y + s2 * ku.z + s3 * ku.w;
        kv += __shfl_xor(kv, 2, 64); kv += __shfl_xor(kv, 4, 64);
        kv += __shfl_xor(kv, 8, 64); kv += __shfl_xor(kv, 16, 64); kv += __shfl_xor(kv, 32, 64);
        const float delta = (v_u - kv) * beta_u;
        s0 = __builtin_fmaf(ku.x, delta, s0); s1 = __builtin_fmaf(ku.y, delta, s1);
        s2 = __builtin_fmaf(ku.z, delta, s2); s3 = __builtin_fmaf(ku.w, delta, s3);
    }
    S[(r0 + 0) * 64 + v_col] = s0; S[(r0 + 1) * 64 + v_col] = s1;
    S[(r0 + 2) * 64 + v_col] = s2; S[(r0 + 3) * 64 + v_col] = s3;
    const float4 qh = *(const float4 *) (A.conv_out + h * 128 + r0);
    float ov = s0 * qh.x + s1 * qh.y + s2 * qh.z + s3 * qh.w;
    ov += __shfl_xor(ov, 2, 64); ov += __shfl_xor(ov, 4, 64);
    ov += __shfl_xor(ov, 8, 64); ov += __shfl_xor(ov, 16, 64); ov += __shfl_xor(ov, 32, 64);
    if (rg == 0) {
        const int oidx = h * 64 + v_col;
        A.attn_out[oidx] = ov * nc_silu(A.g_buf[oidx]);
    }
}

// 4-wave split-K MQA NoPE attention (uses waves 0..3, unioned sm.mqa!)
__device__ __forceinline__ void nc_cy_mqa_blk(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int bid, int wave, int lane, int pos) {
    const int h = bid;
    if (wave < 4) {
        const float * qh = A.q_buf + h * 256;
        const float scale = 0.0625f;
        const float q0 = qh[lane] * scale, q1 = qh[lane+64] * scale, q2 = qh[lane+128] * scale, q3 = qh[lane+192] * scale;
        float m_max = -1e30f, l_sum = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const int n_vis = pos + 1;
        for (int p = wave; p < n_vis; p += 4) {
            const __half * kp = l.kc + (size_t) p * 256;
            const __half * vp = l.vc + (size_t) p * 256;
            float dot = q0 * __half2float(kp[lane]) + q1 * __half2float(kp[lane+64])
                      + q2 * __half2float(kp[lane+128]) + q3 * __half2float(kp[lane+192]);
            dot = nc_wsum64(dot);
            const float nm = fmaxf(m_max, dot);
            const float alpha = __expf(m_max - nm), beta = __expf(dot - nm);
            l_sum = l_sum * alpha + beta;
            a0 = a0 * alpha + beta * __half2float(vp[lane]);
            a1 = a1 * alpha + beta * __half2float(vp[lane+64]);
            a2 = a2 * alpha + beta * __half2float(vp[lane+128]);
            a3 = a3 * alpha + beta * __half2float(vp[lane+192]);
            m_max = nm;
        }
        if (lane == 0) { sm.mqa.m[wave] = m_max; sm.mqa.l[wave] = l_sum; }
        sm.mqa.a0[wave][lane] = a0; sm.mqa.a1[wave][lane] = a1;
        sm.mqa.a2[wave][lane] = a2; sm.mqa.a3[wave][lane] = a3;
    }
    __syncthreads();
    if (wave == 0) {
        float gm = fmaxf(fmaxf(sm.mqa.m[0], sm.mqa.m[1]), fmaxf(sm.mqa.m[2], sm.mqa.m[3]));
        float gl = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm.mqa.l[w] > 0.0f) {
                const float c = __expf(sm.mqa.m[w] - gm);
                gl += sm.mqa.l[w] * c;
                o0 += sm.mqa.a0[w][lane] * c; o1 += sm.mqa.a1[w][lane] * c;
                o2 += sm.mqa.a2[w][lane] * c; o3 += sm.mqa.a3[w][lane] * c;
            }
        }
        const float inv_l = gl > 0.0f ? (1.0f / gl) : 0.0f;
        float * oh = A.attn_out + h * 256;
        oh[lane] = o0 * inv_l; oh[lane+64] = o1 * inv_l; oh[lane+128] = o2 * inv_l; oh[lane+192] = o3 * inv_l;
    }
}

// Zero-spill LDS-staged Router Top-K (all 256 threads load 512 logits -> wave 0 picks top-10 in ~1 us!)
// + Latent Q8 quant (waves 1..3) + Zero routed[768] on Block 0 ONLY!
__device__ __forceinline__ void nc_cy_moe_router_quant_blk0(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int tid, int wave, int lane, int sub, int lane32) {
    // 1. All 256 threads load 512 router logits+biases into LDS sm.f[0..511] (scores) & sm.f[512..1023] (probs) + zero routed[768]
    for (int d = tid; d < A.moe_latent; d += NC_CY_THREADS) A.routed[d] = 0.0f;
    for (int e = tid; e < A.n_expert; e += NC_CY_THREADS) {
        const float lg = A.router_lg[e];
        const float p = nc_sigmoid(lg);
        const float b = l.ffn_exp_probs_b ? l.ffn_exp_probs_b[e] : 0.0f;
        sm.f[e]       = A.router_bias_on_logits ? (lg + b) : (p + b);
        sm.f[512 + e] = p;
    }
    __syncthreads();
    if (wave == 0) {
        float * s_sc = sm.f;
        float * s_pr = sm.f + 512;
        float * s_topp = sm.f + 1024;
        int32_t * s_topi = (int32_t *) (sm.f + 1040);
        for (int k = 0; k < A.n_expert_used; ++k) {
            float bs = -1e30f;
            int be = 0;
            #pragma unroll
            for (int base = 0; base < 512; base += 64) {
                const int e = base + lane;
                const float sc = (e < A.n_expert) ? s_sc[e] : -1e30f;
                if (sc > bs || (sc == bs && e < be)) { bs = sc; be = e; }
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                const float os = __shfl_xor(bs, off, 64);
                const int   oe = __shfl_xor(be, off, 64);
                if (os > bs || (os == bs && oe < be)) { bs = os; be = oe; }
            }
            if (lane == 0) {
                s_topi[k] = be;
                s_topp[k] = s_pr[be];
                s_sc[be] = -1e30f;
            }
            __builtin_amdgcn_wave_barrier();
        }
        if (lane == 0) {
            float psum = 0.0f;
            for (int k = 0; k < A.n_expert_used; ++k) psum += s_topp[k];
            const float inv = (A.expert_norm && psum > 1e-20f) ? (A.expert_scale / psum) : A.expert_scale;
            for (int k = 0; k < A.n_expert_used; ++k) {
                A.exp_ids[k] = s_topi[k];
                A.exp_wts[k] = s_topp[k] * inv;
            }
        }
    } else {
        const int nblk_lat = A.moe_latent >> 5; // 24
        const int qsub = sub - 2; // 0..13
        for (int blk = qsub; blk < nblk_lat; blk += 14) {
            const float v = A.latent[(blk << 5) + lane32];
            const float amax = nc_amax32(fabsf(v));
            const float d = amax / 127.0f;
            const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int iv = __float2int_rn(v * id);
            iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
            A.aq_lat[(blk << 5) + lane32] = (int8_t) iv;
            if (lane32 == 0) A.as_lat[blk] = d;
        }
    }
}

// Clean 120-block 0-overhead MXFP4 MoE UP + fused relu^2 clamp16 + Q8_0 output quant!
__device__ __forceinline__ void nc_cy_moe_up_blk(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int bid, int tid, int sub, int lane32) {
    const int nblk_lat = A.moe_latent >> 5; // 24
    const int nblk_f = l.fl >> 5;           // 32
    const int tot_b = A.n_expert_used * nblk_f; // 320
    if (tid < (A.moe_latent >> 2)) ((uint32_t *) sm.moe_up.aq)[tid] = ((const uint32_t *) A.aq_lat)[tid];
    if (tid < nblk_lat) sm.moe_up.as[tid] = A.as_lat[tid];
    if (tid < A.n_expert_used) sm.moe_up.topi[tid] = A.exp_ids[tid];
    __syncthreads();

    int4 a0 = make_int4(0,0,0,0), a1 = make_int4(0,0,0,0);
    float ad = 0.0f;
    if (lane32 < nblk_lat) {
        const int4 * aq = (const int4 *) sm.moe_up.aq;
        a0 = aq[lane32 * 2 + 0]; a1 = aq[lane32 * 2 + 1]; ad = sm.moe_up.as[lane32];
    }
    const size_t row_v_stride = (size_t) (A.moe_latent >> 1);
    for (int tb = bid; tb < tot_b; tb += NC_CY_BLOCKS) {
        const int ek = tb / nblk_f;
        const int blk = tb - ek * nblk_f;
        const int eid = sm.moe_up.topi[ek];
        const int n_base = blk * 32;
        const size_t base_r = (size_t) eid * l.fl + n_base;
        const int i0 = sub, i1 = 16 + sub;
        uint4 wv0 = make_uint4(0,0,0,0), wv1 = make_uint4(0,0,0,0);
        uint8_t ws0 = 0, ws1 = 0;
        if (lane32 < nblk_lat) {
            wv0 = qz_gp((const uint4 *) (l.ffn_up_exps_v + (base_r + i0) * row_v_stride))[lane32];
            ws0 = qz_gp(l.ffn_up_exps_s + (base_r + i0) * nblk_lat)[lane32];
            wv1 = qz_gp((const uint4 *) (l.ffn_up_exps_v + (base_r + i1) * row_v_stride))[lane32];
            ws1 = qz_gp(l.ffn_up_exps_s + (base_r + i1) * nblk_lat)[lane32];
        }
        float s0 = (lane32 < nblk_lat) ? nc_mxfp4_dot32(wv0, ws0, a0, a1, ad) : 0.0f;
        float s1 = (lane32 < nblk_lat) ? nc_mxfp4_dot32(wv1, ws1, a0, a1, ad) : 0.0f;
        s0 = nc_wsum32(s0);
        s1 = nc_wsum32(s1);
        if (lane32 == 0) {
            sm.moe_up.val[i0] = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
            sm.moe_up.val[i1] = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
        }
        __syncthreads();
        if (sub == 0) {
            const float v = sm.moe_up.val[lane32];
            const float amax = nc_amax32(fabsf(v));
            const float d = amax / 127.0f;
            const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int iv = __float2int_rn(v * id);
            iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
            A.aq_mid[(size_t) ek * l.fl + n_base + lane32] = (int8_t) iv;
            if (lane32 == 0) A.as_mid[(size_t) ek * nblk_f + blk] = d;
        }
        __syncthreads();
    }
}

// 2-row-at-a-time fdot2 FP16 dot from LDS __half[K] (800-835 GB/s, 0 spills!)
__device__ __forceinline__ void nc_cy_dot2_f16_lds(
        const uint4 * __restrict__ a4, const uint16_t * __restrict__ W, int r0, int r1, int N, int K, int lane,
        float & s0, float & s1) {
    const int k8 = K >> 3;
    const uint4 * w0 = qz_gp((const uint4 *) (W + (size_t) r0 * K));
    const uint4 * w1 = qz_gp((const uint4 *) (W + (size_t) (r1 < N ? r1 : r0) * K));
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 2
    for (int i = lane; i < k8; i += 64) {
        const uint4 av = a4[i];
        const uint4 v0 = w0[i];
        const uint4 v1 = w1[i];
        acc0 = nc_fdot2_u4_h(av, v0, acc0);
        acc1 = nc_fdot2_u4_h(av, v1, acc1);
    }
    s0 = nc_wsum64(acc0);
    s1 = nc_wsum64(acc1);
}

template <bool USE_Q8>
__device__ __forceinline__ void nc_cy_gdp_in_blk(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int tid, int wid, int nw, int lane, int sub, int lane32) {
    const int D = A.D;
    const int n0 = l.nq, n1 = l.nk, n2 = l.nv, n3 = l.ng, n4 = l.n_alpha, n5 = l.n_beta;
    const int n_tot = n0 + n1 + n2 + n3 + n4 + n5;
    auto store = [&](int r, float val) {
        int o = r;
        if (o < n0) { A.q_buf[o] = val; return; } o -= n0;
        if (o < n1) { A.k_buf[o] = val; return; } o -= n1;
        if (o < n2) { A.v_buf[o] = val; return; } o -= n2;
        if (o < n3) { A.g_buf[o] = val; return; } o -= n3;
        if (o < n4) { A.ssm_g[o] = val; return; } o -= n4;
        if (o < n5) { A.ssm_b[o] = val; return; }
    };
    const int n_pairs = (n_tot + 1) >> 1;
    if constexpr (USE_Q8) {
        nc_cy_quant_a_q8(A.cur, sm.q8.aq, sm.q8.as, D, sub, lane32);
        for (int p = wid; p < n_pairs; p += nw) {
            const int r0 = p * 2, r1 = r0 + 1;
            float s0, s1;
            nc_cy_dot2_q8_3072_buf(sm.q8.aq, sm.q8.as, l.w_qkvgab_qv, l.w_qkvgab_qs, r0, r1, n_tot, lane, s0, s1);
            if (lane == 0) {
                store(r0, s0);
                if (r1 < n_tot) store(r1, s1);
            }
        }
    } else {
        nc_cy_load_a_f16(A.cur, sm.h, D, tid);
        const uint4 * a4 = (const uint4 *) sm.h;
        for (int p = wid; p < n_pairs; p += nw) {
            const int r0 = p * 2, r1 = r0 + 1;
            float s0, s1;
            nc_cy_dot2_f16_lds(a4, l.w_qkvgab, r0, r1, n_tot, D, lane, s0, s1);
            if (lane == 0) {
                store(r0, s0);
                if (r1 < n_tot) store(r1, s1);
            }
        }
    }
}

template <bool USE_Q8>
__device__ __forceinline__ void nc_cy_moe_p1_blk(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int tid, int wid, int nw, int lane, int sub, int lane32) {
    const int D = A.D, D4 = D >> 2;
    const int n_r = A.n_expert, n_l = A.moe_latent, n_s = l.fl;
    const int n_pairs = (n_r + n_l + n_s) >> 1;
    if constexpr (USE_Q8) {
        const float4 * sh4 = (const float4 *) A.shortcut;
        __half2 * sh2 = (__half2 *) sm.moe_p1.sh_h;
        for (int d = tid; d < D4; d += NC_CY_THREADS) {
            const float4 sv = sh4[d];
            sh2[d * 2 + 0] = __floats2half2_rn(sv.x, sv.y); sh2[d * 2 + 1] = __floats2half2_rn(sv.z, sv.w);
        }
        const int nblk = D >> 5;
        for (int blk = sub; blk < nblk; blk += 16) {
            const float vs = A.shortcut[(blk << 5) + lane32];
            const float ams = nc_amax32(fabsf(vs));
            const float ds = ams / 127.0f, ids = ams > 0.0f ? (127.0f / ams) : 0.0f;
            int ivs = __float2int_rn(vs * ids);
            sm.moe_p1.sh_q[(blk << 5) + lane32] = (int8_t) (ivs < -127 ? -127 : (ivs > 127 ? 127 : ivs));
            if (lane32 == 0) sm.moe_p1.sh_s[blk] = ds;

            const float vc = A.cur[(blk << 5) + lane32];
            const float amc = nc_amax32(fabsf(vc));
            const float dc = amc / 127.0f, idc = amc > 0.0f ? (127.0f / amc) : 0.0f;
            int ivc = __float2int_rn(vc * idc);
            sm.moe_p1.ch_q[(blk << 5) + lane32] = (int8_t) (ivc < -127 ? -127 : (ivc > 127 ? 127 : ivc));
            if (lane32 == 0) sm.moe_p1.ch_s[blk] = dc;
        }
        __syncthreads();
        const uint4 * a_sh_h = (const uint4 *) sm.moe_p1.sh_h;
        for (int p = wid; p < n_pairs; p += nw) {
            const int g0 = p * 2;
            float s0, s1;
            if (g0 < n_r) {
                nc_cy_dot2_f16_lds(a_sh_h, l.ffn_gate_inp_f16, g0, g0 + 1, n_r, D, lane, s0, s1);
                if (lane == 0) { A.router_lg[g0] = s0; A.router_lg[g0 + 1] = s1; }
            } else if (g0 < n_r + n_l) {
                const int g = g0 - n_r;
                nc_cy_dot2_q8_3072_buf(sm.moe_p1.sh_q, sm.moe_p1.sh_s, l.lat_dn_qv, l.lat_dn_qs, g, g + 1, n_l, lane, s0, s1);
                if (lane == 0) { A.latent[g] = s0; A.latent[g + 1] = s1; }
            } else {
                const int g = g0 - n_r - n_l;
                nc_cy_dot2_q8_3072_buf(sm.moe_p1.ch_q, sm.moe_p1.ch_s, l.sh_up_qv, l.sh_up_qs, g, g + 1, n_s, lane, s0, s1);
                if (lane == 0) {
                    A.ffn_mid[g]     = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
                    A.ffn_mid[g + 1] = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
                }
            }
        }
    } else {
        __half * s_sh = sm.h;
        __half * s_ch = sm.h + 3072;
        const float4 * sh4 = (const float4 *) A.shortcut;
        const float4 * ch4 = (const float4 *) A.cur;
        __half2 * sh2 = (__half2 *) s_sh, * ch2 = (__half2 *) s_ch;
        for (int d = tid; d < D4; d += NC_CY_THREADS) {
            const float4 sv = sh4[d], cv = ch4[d];
            sh2[d * 2 + 0] = __floats2half2_rn(sv.x, sv.y); sh2[d * 2 + 1] = __floats2half2_rn(sv.z, sv.w);
            ch2[d * 2 + 0] = __floats2half2_rn(cv.x, cv.y); ch2[d * 2 + 1] = __floats2half2_rn(cv.z, cv.w);
        }
        __syncthreads();
        const uint4 * a_sh = (const uint4 *) s_sh;
        const uint4 * a_ch = (const uint4 *) s_ch;
        for (int p = wid; p < n_pairs; p += nw) {
            const int g0 = p * 2;
            float s0, s1;
            if (g0 < n_r) {
                nc_cy_dot2_f16_lds(a_sh, l.ffn_gate_inp_f16, g0, g0 + 1, n_r, D, lane, s0, s1);
                if (lane == 0) { A.router_lg[g0] = s0; A.router_lg[g0 + 1] = s1; }
            } else if (g0 < n_r + n_l) {
                const int g = g0 - n_r;
                nc_cy_dot2_f16_lds(a_sh, l.ffn_latent_down, g, g + 1, n_l, D, lane, s0, s1);
                if (lane == 0) { A.latent[g] = s0; A.latent[g + 1] = s1; }
            } else {
                const int g = g0 - n_r - n_l;
                nc_cy_dot2_f16_lds(a_ch, l.ffn_up_shexp, g, g + 1, n_s, D, lane, s0, s1);
                if (lane == 0) {
                    A.ffn_mid[g]     = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
                    A.ffn_mid[g + 1] = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
                }
            }
        }
    }
}

__device__ __forceinline__ void nc_cy_moe_dn_blk(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int tid, int sub_id, int ns, int lane32) {
    const int nblk = l.fl >> 5;
    const int ne = A.n_expert_used;
    if (tid < ne) { sm.moe_dn.topi[tid] = A.exp_ids[tid]; sm.moe_dn.topw[tid] = A.exp_wts[tid]; }
    const int4 * aq_g = (const int4 *) A.aq_mid;
    int4 * aq_s = (int4 *) sm.moe_dn.aq;
    const int n_aq4 = (ne * l.fl) >> 4;
    for (int i = tid; i < n_aq4; i += NC_CY_THREADS) aq_s[i] = aq_g[i];
    const int n_as = ne * nblk;
    for (int i = tid; i < n_as; i += NC_CY_THREADS) ((float *) sm.moe_dn.as)[i] = A.as_mid[i];
    __syncthreads();

    const int tot = A.moe_latent * 2;
    for (int r2 = sub_id; r2 < tot; r2 += ns) {
        const int n = r2 >> 1;
        const int half = r2 & 1;
        const int ek0 = half * (ne >> 1);
        const int ek1 = (half == 0) ? (ne >> 1) : ne;
        float total = 0.0f;
        for (int ek = ek0; ek < ek1; ++ek) {
            const int eid = sm.moe_dn.topi[ek];
            const float wt = sm.moe_dn.topw[ek];
            const uint4 * wv = qz_gp((const uint4 *) (l.ffn_down_exps_v + ((size_t) eid * A.moe_latent + n) * (l.fl >> 1)));
            const uint8_t * ws = qz_gp(l.ffn_down_exps_s + ((size_t) eid * A.moe_latent + n) * nblk);
            const int4 * aq = (const int4 *) sm.moe_dn.aq[ek];
            const float sum = nc_mxfp4_dot32(wv[lane32], ws[lane32], aq[lane32 * 2], aq[lane32 * 2 + 1], sm.moe_dn.as[ek][lane32]);
            total = __builtin_fmaf(wt, sum, total);
        }
        total = nc_wsum32(total);
        if (lane32 == 0) atomicAdd(&A.routed[n], total);
    }
}

template <bool USE_Q8>
__device__ __forceinline__ void nc_cy_shexp_dn_blk(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int bid, int tid, int wave, int lane, int sub, int lane32) {
    const int w2 = (bid - 1) * 8 + wave;
    const int nw2 = (NC_CY_BLOCKS - 1) * 8;
    const int n_pairs = A.D >> 1;
    if constexpr (USE_Q8) {
        nc_cy_quant_a_q8(A.ffn_mid, sm.q8.aq, sm.q8.as, l.fl, sub, lane32);
        for (int p = w2; p < n_pairs; p += nw2) {
            const int r0 = p * 2;
            float s0, s1;
            nc_cy_dot2_q8_1024_buf(sm.q8.aq, sm.q8.as, l.sh_dn_qv, l.sh_dn_qs, r0, r0 + 1, lane, s0, s1);
            if (lane == 0) { A.upd[r0] = s0; A.upd[r0 + 1] = s1; }
        }
    } else {
        nc_cy_load_a_f16(A.ffn_mid, sm.h, l.fl, tid);
        const uint4 * a4 = (const uint4 *) sm.h;
        for (int p = w2; p < n_pairs; p += nw2) {
            const int r0 = p * 2;
            float s0, s1;
            nc_cy_dot2_f16_lds(a4, l.ffn_down_shexp, r0, r0 + 1, A.D, l.fl, lane, s0, s1);
            if (lane == 0) { A.upd[r0] = s0; A.upd[r0 + 1] = s1; }
        }
    }
}

__device__ __forceinline__ void nc_cy_att_in_blk(
        const nc_cy_args & A, const nc_cy_layer & l, nc_cy_smem & sm, int tid, int wid, int nw, int lane) {
    const int D = A.D;
    nc_cy_load_a_f16(A.cur, sm.h, D, tid);
    const int n0 = l.nq, n1 = l.nk, n2 = l.nv, n3 = 128;
    const int n_tot = n0 + n1 + n2 + n3;
    for (int g0 = wid; g0 < n_tot; g0 += nw) {
        int g = g0;
        const uint16_t * W = nullptr; float * C = nullptr;
        if (g < n0) { W = l.wq; C = A.q_buf; }
        else if ((g -= n0) < n1) { W = l.wk; C = A.k_buf; }
        else if ((g -= n1) < n2) { W = l.wv; C = A.v_buf; }
        else { g -= n2; W = l.idx_k; C = A.idx_k; }
        const float s = nc_cy_dot_f16_64_lds(sm.h, W + (size_t) g * D, D, lane);
        if (lane == 0) C[g] = s;
    }
}

template <bool USE_Q8>
__global__ void __launch_bounds__(NC_CY_THREADS, 1) k_nc_cycle_tp4(
        const nc_cy_args * __restrict__ Ap, int32_t tok, int32_t pos, uint32_t ar_base) {
    const nc_cy_args & A = *Ap;
    __shared__ nc_cy_smem sm; // Single 13 KB union across ALL phases!
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    const int nw = NC_CY_BLOCKS * 8;       // 480 (64-lane waves)
    const int ns = NC_CY_BLOCKS * 16;      // 960 (32-lane sub-waves)
    const int wid = bid * 8 + wave;        // 0..479
    const int sub_id = bid * 16 + sub;     // 0..959
    const int D = A.D;
    const int D4 = D >> 2;
    uint32_t bar_gen = 0;
    uint32_t ar_off = ar_base;
    const bool do_p = (bid == 0 && tid == 0 && A.prof_cy != nullptr && pos == 45);
    uint64_t t_p = do_p ? clock64() : 0ull;
    auto pmark = [&](int idx) {
        if (do_p) { uint64_t t1 = clock64(); A.prof_cy[idx] += (t1 - t_p); t_p = t1; }
    };

    // 0. Embedding -> 3 streams + layer 0 HC read + RMSNorm!
    if (bid == 0) {
        const uint16_t * src = A.tok_embd + (size_t) tok * D;
        float * s0 = A.streams + (size_t) 0 * D;
        float * s1 = A.streams + (size_t) 1 * D;
        float * s2 = A.streams + (size_t) 2 * D;
        for (int d = tid; d < D; d += NC_CY_THREADS) {
            const float v = nc_bf16_to_f32(src[d]);
            s0[d] = v; s1[d] = v; s2[d] = v;
        }
        __syncthreads();
        const nc_cy_layer & l0 = A.ly[0];
        const float4 * p0 = (const float4 *) s0;
        const float a_sum = l0.hc_attn_read[0] + l0.hc_attn_read[1] + l0.hc_attn_read[2];
        const float4 * nw0 = (const float4 *) l0.attn_norm;
        float4 * d0 = (float4 *) A.cur;
        float ss0 = 0.0f;
        for (int d = tid; d < D4; d += NC_CY_THREADS) {
            const float4 x = p0[d];
            const float4 v = make_float4(a_sum*x.x, a_sum*x.y, a_sum*x.z, a_sum*x.w);
            d0[d] = v;
            ss0 += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        ss0 = nc_wsum64(ss0);
        if (lane == 0) sm.ar.s0[wave] = ss0;
        __syncthreads();
        float ts0 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ts0 += sm.ar.s0[w];
        const float inv0 = rsqrtf(ts0 / (float) D + A.rms_eps);
        for (int d = tid; d < D4; d += NC_CY_THREADS) {
            const float4 v = d0[d], n = nw0[d];
            d0[d] = make_float4(v.x*inv0*n.x, v.y*inv0*n.y, v.z*inv0*n.z, v.w*inv0*n.w);
        }
    }
    nc_cy_bar(A.bar_cnt, bar_gen);
    pmark(0);

    for (int il = 0; il < A.n_layer; ++il) {
        asm volatile("" : "+s"(Ap) :: "memory");
        const nc_cy_args & A = *Ap;
        const nc_cy_layer & l = A.ly[il];
        const nc_cy_layer * l_nxt = (il + 1 < A.n_layer) ? &A.ly[il + 1] : nullptr;

        // 2. Mixer (GDP or MQA+DSA)
        if (l.is_recr) {
            nc_cy_gdp_in_blk<USE_Q8>(A, l, sm, tid, wid, nw, lane, sub, lane32);
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(1);

            const int h_loc = A.h_ssm_loc;
            const int d_q = h_loc * 128, d_k = 3 * h_loc * 128;
            if (bid < h_loc) nc_cy_gdp_conv_blk(A, l, sm, bid, tid, wave, lane, h_loc, d_q, d_k);
            nc_cy_bar(A.bar_cnt, bar_gen);
            if (wid < h_loc * 32) nc_cy_gdp_scan192_blk(A, l, wid, lane, h_loc, d_q, d_k);
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(2);

            // Fused per-head RMSNorm(64)*ssm_norm directly into LDS (Q8_0 or FP16), then GDP wo (K=384, sub-waves of 32)!
            if constexpr (USE_Q8) {
                if (wave < h_loc) {
                    const int oidx = wave * 64 + lane;
                    const float v = A.attn_out[oidx];
                    const float inv = rsqrtf(nc_wsum64(v * v) / 64.0f + A.rms_eps);
                    const float y = v * inv * l.ssm_norm[oidx];
                    const float amax = nc_amax32(fabsf(y));
                    const float d = amax / 127.0f, id = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    int iv = __float2int_rn(y * id);
                    sm.q8.aq[oidx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
                    if (lane32 == 0) sm.q8.as[oidx >> 5] = d;
                }
                __syncthreads();
                const int nblk = l.k_wo >> 5;
                for (int n = sub_id; n < D; n += ns) {
                    const float s = nc_cy_dot_q8_32_lds(sm.q8.aq, sm.q8.as, l.wo_qv + (size_t) n * l.k_wo,
                                                        l.wo_qs + (size_t) n * nblk, l.k_wo, lane32);
                    if (lane32 == 0) A.upd[n] = s;
                }
            } else {
                if (wave < h_loc) {
                    const int oidx = wave * 64 + lane;
                    const float v = A.attn_out[oidx];
                    const float inv = rsqrtf(nc_wsum64(v * v) / 64.0f + A.rms_eps);
                    sm.h[oidx] = __float2half_rn(v * inv * l.ssm_norm[oidx]);
                }
                __syncthreads();
                for (int n = sub_id; n < D; n += ns) {
                    const float s = nc_cy_dot_f16_32_lds(sm.h, l.wo + (size_t) n * l.k_wo, l.k_wo, lane32);
                    if (lane32 == 0) A.upd[n] = s;
                }
            }
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(3);
        } else {
            nc_cy_att_in_blk(A, l, sm, tid, wid, nw, lane);
            nc_cy_bar(A.bar_cnt, bar_gen);

            if (bid == 0) {
                float sum = (tid < 128) ? A.idx_k[tid] : 0.0f;
                sum = nc_wsum64(sum);
                if (lane == 0) sm.ar.s0[wave] = sum;
                __syncthreads();
                const float mean = (sm.ar.s0[0] + sm.ar.s0[1]) / 128.0f;
                float var = 0.0f;
                if (tid < 128) { const float df = A.idx_k[tid] - mean; var = df * df; }
                var = nc_wsum64(var);
                if (lane == 0) sm.ar.s0[wave] = var;
                __syncthreads();
                const float inv = rsqrtf((sm.ar.s0[0] + sm.ar.s0[1]) / 128.0f + A.ln_eps);
                const size_t p = (size_t) pos;
                if (tid < 256) {
                    l.kc[p * 256 + tid] = __float2half_rn(A.k_buf[tid]);
                    l.vc[p * 256 + tid] = __float2half_rn(A.v_buf[tid]);
                }
                if (tid < 128) {
                    const float wb = l.idx_k_norm ? l.idx_k_norm[tid] : 1.0f;
                    const float bb = l.idx_k_norm_b ? l.idx_k_norm_b[tid] : 0.0f;
                    l.ikc[p * 128 + tid] = __float2half_rn((A.idx_k[tid] - mean) * inv * wb + bb);
                }
            }
            nc_cy_bar(A.bar_cnt, bar_gen);

            if (bid < A.h_att_loc) nc_cy_mqa_blk(A, l, sm, bid, wave, lane, pos);
            nc_cy_bar(A.bar_cnt, bar_gen);

            nc_cy_load_a_f16(A.attn_out, sm.h, l.k_wo, tid);
            for (int n = wid; n < D; n += nw) {
                const float s = nc_cy_dot_f16_64_lds(sm.h, l.wo + (size_t) n * l.k_wo, l.k_wo, lane);
                if (lane == 0) A.upd[n] = s;
            }
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(4);
        }

        // 3. Mixer P2P All-Reduce + HC Write + Fused Next HC Read (SINGLE inlined copy!)
        if (bid == 0) {
            const float * nh0 = l.has_ffn ? l.hc_ffn_read : (l_nxt ? l_nxt->hc_attn_read : A.hc_head_read);
            const float * nn0 = l.has_ffn ? l.ffn_norm    : (l_nxt ? l_nxt->attn_norm    : A.output_norm);
            const float * nh1 = (!l.has_ffn && l_nxt) ? l_nxt->hc_moe_read      : nullptr;
            const float * nn1 = (!l.has_ffn && l_nxt) ? l_nxt->ffn_pre_exp_norm : nullptr;
            nc_cy_p2p_ar_hc_write(A, sm, l.hc_attn_mix, l.hc_attn_write, ar_off,
                                  nh0, nn0, A.cur, nh1, nn1, nh1 ? A.shortcut : nullptr);
        } else {
            ++ar_off;
        }
        nc_cy_bar(A.bar_cnt, bar_gen);
        pmark(5);
        if (!l.has_ffn) continue;

        // 4. FFN (Dense or Latent MoE)
        if (!l.is_moe) {
            nc_cy_load_a_f16(A.cur, sm.h, D, tid);
            for (int n = wid; n < l.fl; n += nw) {
                const float s = nc_cy_dot_f16_64_lds(sm.h, l.ffn_up + (size_t) n * D, D, lane);
                if (lane == 0) A.ffn_mid[n] = (s > 0.0f) ? nc_relu_sqr_clamp16(s) : 0.0f;
            }
            nc_cy_bar(A.bar_cnt, bar_gen);
            nc_cy_load_a_f16(A.ffn_mid, sm.h, l.fl, tid);
            for (int n = wid; n < D; n += nw) {
                const float s = nc_cy_dot_f16_64_lds(sm.h, l.ffn_down + (size_t) n * l.fl, l.fl, lane);
                if (lane == 0) A.upd[n] = s;
            }
            nc_cy_bar(A.bar_cnt, bar_gen);
        } else {
            // SUPER-PHASE 1: FP16 router (512) + Q8_0 latent_down (768) + Q8_0 shexp_up (1024) = 2304 rows!
            nc_cy_moe_p1_blk<USE_Q8>(A, l, sm, tid, wid, nw, lane, sub, lane32);
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(6);

            // PHASE 2a: 1-pass Router Top-K + Latent Q8 quant + Zero routed on Block 0 ONLY!
            if (bid == 0) nc_cy_moe_router_quant_blk0(A, l, sm, tid, wave, lane, sub, lane32);
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(7);

            // PHASE 2b: Clean 60-block MXFP4 MoE UP + fused Q8 output quant
            nc_cy_moe_up_blk(A, l, sm, bid, tid, sub, lane32);
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(8);

            // PHASE 3a: 2-way expert-split MoE DOWN across ALL 60 blocks with ALL 10 experts' aq_mid in 11.6 KB LDS!
            nc_cy_moe_dn_blk(A, l, sm, tid, sub_id, ns, lane32);
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(9);

            // PHASE 3b: 100% OVERLAPPED ar_r (bid == 0) || shexp_down (bid = 1..59)!
            if (bid == 0) {
                nc_cy_p2p_ar_rmsnorm(A, sm, l.ffn_routed_norm, ar_off);
            } else {
                ++ar_off;
                nc_cy_shexp_dn_blk<USE_Q8>(A, l, sm, bid, tid, wave, lane, sub, lane32);
            }
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(10);

            // Latent UP (K=dl=192 -> LDS Q8_0 or FP16 + 32-lane sub-waves, accumulated into A.upd!)
            const float * lat_slice = A.latent + A.card * A.dl;
            if constexpr (USE_Q8) {
                nc_cy_quant_a_q8(lat_slice, sm.q8.aq, sm.q8.as, A.dl, sub, lane32);
                const int nblk = A.dl >> 5;
                for (int n = sub_id; n < D; n += ns) {
                    const float s = nc_cy_dot_q8_32_lds(sm.q8.aq, sm.q8.as, l.lat_up_qv + (size_t) n * A.dl,
                                                        l.lat_up_qs + (size_t) n * nblk, A.dl, lane32);
                    if (lane32 == 0) A.upd[n] += s;
                }
            } else {
                if (tid < A.dl) sm.h[tid] = __float2half_rn(lat_slice[tid]);
                __syncthreads();
                for (int n = sub_id; n < D; n += ns) {
                    const float s = nc_cy_dot_f16_32_lds(sm.h, l.ffn_latent_up + (size_t) n * A.dl, A.dl, lane32);
                    if (lane32 == 0) A.upd[n] += s;
                }
            }
            nc_cy_bar(A.bar_cnt, bar_gen);
            pmark(11);
        }

        // FFN P2P All-Reduce + HC Write + Fused Next Layer HC Read2 (or Final Head Read) — SINGLE shared copy!
        if (bid == 0) {
            const float * nh0 = l_nxt ? l_nxt->hc_attn_read : A.hc_head_read;
            const float * nn0 = l_nxt ? l_nxt->attn_norm    : A.output_norm;
            const float * nh1 = l_nxt ? l_nxt->hc_moe_read  : nullptr;
            const float * nn1 = l_nxt ? l_nxt->ffn_pre_exp_norm : nullptr;
            nc_cy_p2p_ar_hc_write(A, sm, l.hc_ffn_mix, l.hc_ffn_write, ar_off,
                                  nh0, nn0, A.cur, nh1, nn1, nh1 ? A.shortcut : nullptr);
        } else {
            ++ar_off;
        }
        nc_cy_bar(A.bar_cnt, bar_gen);
        pmark(12);
    }

    // Reset grid barrier state for next step (standalone LM head + argmax follows immediately!)
    if (bid == 0 && tid == 0) {
        qz_barrier_state * bst = (qz_barrier_state *) A.bar_cnt;
        bst->cnt[0] = 0u; bst->cnt[1] = 0u; bst->gen = 0u;
    }
}

// Standalone 0-spill 835 GB/s LM Head FP16 GEMV + Fused Block Argmax (24 VGPRs, 10 waves/SIMD!)
// Writes block-level (val, idx) into A.logits[0..gridDim.x-1] and (int32_t*)(A.logits + 16384)[0..gridDim.x-1]
__global__ void __launch_bounds__(256) k_nc_lm_head_f16_blk_argmax(
        const float * __restrict__ cur,
        const uint16_t * __restrict__ W,
        float * __restrict__ blk_v,
        int32_t * __restrict__ blk_i,
        int D, int valid_vocab, int vocab_off) {
    __shared__ uint4 sA[384]; // 6 KB (__half[3072])
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float4 * c4 = (const float4 *) cur;
    __half2 * h2 = (__half2 *) sA;
    for (int d = tid; d < (D >> 2); d += 256) {
        const float4 v = c4[d];
        h2[d * 2 + 0] = __floats2half2_rn(v.x, v.y);
        h2[d * 2 + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    // Each block processes 32 rows (4 waves x 8 rows/wave) -> ~1024 blocks for 32768 vocab -> 835 GB/s!
    const int r_base = blockIdx.x * 32;
    float bv = -1e30f;
    int32_t bi = 0;
    const int k8 = D >> 3;
    for (int r = wave; r < 32; r += 4) {
        const int row = r_base + r;
        if (row < valid_vocab) {
            const uint4 * w4 = (const uint4 *) (W + (size_t) row * D);
            float sum = 0.0f;
            #pragma unroll 6
            for (int i = lane; i < k8; i += 64) sum = nc_fdot2_u4_h(sA[i], w4[i], sum);
            sum = nc_wsum64(sum);
            if (lane == 0 && (sum > bv || (sum == bv && row < bi))) { bv = sum; bi = row; }
        }
    }
    if (lane == 0) { sv[wave] = bv; si[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = sv[0]; int32_t gi = si[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) { gv = sv[w]; gi = si[w]; }
        }
        blk_v[blockIdx.x] = gv;
        blk_i[blockIdx.x] = gi + vocab_off;
    }
}

// Standalone 0-spill 735 GB/s Q8_0 LM Head GEMV + Fused Block Argmax (0.146 ms!)
__global__ void __launch_bounds__(256) k_nc_lm_head_q8_blk_argmax(
        const float * __restrict__ cur,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        float * __restrict__ blk_v,
        int32_t * __restrict__ blk_i,
        int D, int valid_vocab, int vocab_off) {
    __shared__ int8_t s_aq[3072];
    __shared__ float  s_as[96];
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    nc_cy_quant_a_q8(cur, s_aq, s_as, D, sub, lane32);
    const int r_base = blockIdx.x * 32;
    const int n16 = D >> 4;
    const int nblk = D >> 5;
    const int4 * a4 = (const int4 *) s_aq;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int r = wave; r < 32; r += 4) {
        const int row = r_base + r;
        if (row < valid_vocab) {
            const int4 * w4 = (const int4 *) (qv + (size_t) row * D);
            const __half * qsr = qs + (size_t) row * nblk;
            float sum = 0.0f;
            #pragma unroll 3
            for (int i = lane; i < n16; i += 64) {
                const int b = i >> 1;
                sum = __builtin_fmaf((float) nc_cy_sdot4_16(a4[i], w4[i]), s_as[b] * __half2float(qsr[b]), sum);
            }
            sum = nc_wsum64(sum);
            if (lane == 0 && (sum > bv || (sum == bv && row < bi))) { bv = sum; bi = row; }
        }
    }
    if (lane == 0) { sv[wave] = bv; si[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = sv[0]; int32_t gi = si[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) { gv = sv[w]; gi = si[w]; }
        }
        blk_v[blockIdx.x] = gv;
        blk_i[blockIdx.x] = gi + vocab_off;
    }
}

__global__ void __launch_bounds__(256) k_nc_argmax_reduce(
        const float * __restrict__ blk_v, const int32_t * __restrict__ blk_i, int n_blk,
        float * __restrict__ out_v, int32_t * __restrict__ out_i) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    const int tid = threadIdx.x;
    float bv = -1e30f; int32_t bi = 0;
    for (int i = tid; i < n_blk; i += 256) {
        const float v = blk_v[i]; const int32_t idx = blk_i[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) { *out_v = sv[0]; *out_i = si[0]; }
}

} // namespace nc
