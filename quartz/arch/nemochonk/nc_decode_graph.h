// NemoChonk (Mistral 5 Nano 95B-A7B) Coarse Fused Zero-Spill TP4 Decode Kernels for gfx906 (MI50).
// Every kernel is specialized for 0 VGPR/SGPR spills, 4-8 waves/SIMD, 750-835 GB/s HBM2 bandwidth,
// and captured into a single HIP Graph with overlapped ar_r || shexp_dn!
#pragma once

#include "nc_kernels.h"
#include "kernels/dev.h"

namespace nc {


__device__ __forceinline__ uint32_t nc_dg_pack_si32(float sc, int idx) {
    uint32_t u = __float_as_uint(sc);
    uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (ord & 0xfffffe00u) | ((uint32_t) (~idx) & 511u);
}
__device__ __forceinline__ uint32_t nc_dg_wmax64_u32(uint32_t v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor(v, off, 64);
        if (o > v) v = o;
    }
    return v;
}

// 12b. Fused Router Top-K + Latent Q8 + Zero routed (block 0) + 320-block MXFP4 MoE UP!
//      Eliminates 39 sequential 1-CU router_quant launches + global aq_lat/as_lat round-trips per token.
//      Grid: <<<(fl / 32) * n_used, 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_dec_moe_rtr_up_mxfp4(
        const float * __restrict__ router_lg,
        const float * __restrict__ bias,
        const float * __restrict__ latent,
        int32_t * __restrict__ exp_ids,
        float * __restrict__ exp_wts,
        float * __restrict__ routed,
        const uint8_t * __restrict__ up_v,
        const uint8_t * __restrict__ up_s,
        int8_t * __restrict__ aq_mid,
        float * __restrict__ as_mid,
        int n_exp, int n_used, int moe_latent, int fl,
        float expert_scale, int expert_norm, int bias_on_logits) {
    __shared__ union {
        struct {
            uint32_t pk[512];
            float    pr[512];
        } r;
        float val[32];
    } sm;
    __shared__ int8_t  s_aq[768];
    __shared__ float   s_as[24];
    __shared__ int32_t s_topi[16];
    __shared__ float   s_topp[16];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    const int nblk_lat = moe_latent >> 5;
    const int nblk_f = fl >> 5;

    for (int e = tid; e < 512; e += 256) {
        if (e < n_exp) {
            const float lg = router_lg[e];
            const float p = nc_sigmoid(lg);
            const float b = bias ? bias[e] : 0.0f;
            sm.r.pk[e] = nc_dg_pack_si32(bias_on_logits ? (lg + b) : (p + b), e);
            sm.r.pr[e] = p;
        } else {
            sm.r.pk[e] = 0u; sm.r.pr[e] = 0.0f;
        }
    }
    if (blockIdx.x == 0) {
        for (int d = tid; d < moe_latent; d += 256) routed[d] = 0.0f;
    }
    __syncthreads();

    if (wave == 0) {
        uint32_t m0 = sm.r.pk[lane],       m1 = sm.r.pk[lane + 64],  m2 = sm.r.pk[lane + 128], m3 = sm.r.pk[lane + 192];
        uint32_t m4 = sm.r.pk[lane + 256], m5 = sm.r.pk[lane + 320], m6 = sm.r.pk[lane + 384], m7 = sm.r.pk[lane + 448];
        for (int k = 0; k < n_used; ++k) {
            uint32_t best = max(max(max(m0, m1), max(m2, m3)), max(max(m4, m5), max(m6, m7)));
            uint32_t w = nc_dg_wmax64_u32(best);
            if (m0 == w) m0 = 0u; else if (m1 == w) m1 = 0u; else if (m2 == w) m2 = 0u; else if (m3 == w) m3 = 0u;
            else if (m4 == w) m4 = 0u; else if (m5 == w) m5 = 0u; else if (m6 == w) m6 = 0u; else if (m7 == w) m7 = 0u;
            if (lane == 0) {
                const int idx = (int) ((~w) & 511u);
                s_topi[k] = idx; s_topp[k] = sm.r.pr[idx];
            }
        }
        if (lane == 0 && blockIdx.x == 0) {
            float psum = 0.0f;
            for (int k = 0; k < n_used; ++k) psum += s_topp[k];
            const float inv = (expert_norm && psum > 1e-20f) ? (expert_scale / psum) : expert_scale;
            for (int k = 0; k < n_used; ++k) {
                exp_ids[k] = s_topi[k];
                exp_wts[k] = s_topp[k] * inv;
            }
        }
    } else {
        const int qsub = sub - 2;
        for (int blk = qsub; blk < nblk_lat; blk += 6) {
            const float v = latent[(blk << 5) + lane32];
            const float am = nc_amax32(fabsf(v));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv = __float2int_rn(v * id);
            s_aq[(blk << 5) + lane32] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if (lane32 == 0) s_as[blk] = d;
        }
    }
    __syncthreads();

    const int ek = blockIdx.x / nblk_f;
    const int blk = blockIdx.x - ek * nblk_f;
    const int eid = s_topi[ek];
    const int n_base = blk * 32;
    const size_t base_r = (size_t) eid * fl + n_base;
    const size_t row_v_stride = (size_t) (moe_latent >> 1);

    int4 a0 = make_int4(0,0,0,0), a1 = make_int4(0,0,0,0);
    float ad = 0.0f;
    if (lane32 < nblk_lat) {
        const int4 * aq = (const int4 *) s_aq;
        a0 = aq[lane32 * 2 + 0]; a1 = aq[lane32 * 2 + 1]; ad = s_as[lane32];
    }
    #pragma unroll
    for (int r2 = 0; r2 < 4; r2 += 2) {
        const int i0 = r2 * 8 + sub, i1 = (r2 + 1) * 8 + sub;
        uint4 wv0 = make_uint4(0,0,0,0), wv1 = make_uint4(0,0,0,0);
        uint8_t ws0 = 0, ws1 = 0;
        if (lane32 < nblk_lat) {
            wv0 = qz_gp((const uint4 *) (up_v + (base_r + i0) * row_v_stride))[lane32];
            ws0 = qz_gp(up_s + (base_r + i0) * nblk_lat)[lane32];
            wv1 = qz_gp((const uint4 *) (up_v + (base_r + i1) * row_v_stride))[lane32];
            ws1 = qz_gp(up_s + (base_r + i1) * nblk_lat)[lane32];
        }
        float s0 = (lane32 < nblk_lat) ? nc_mxfp4_dot32(wv0, ws0, a0, a1, ad) : 0.0f;
        float s1 = (lane32 < nblk_lat) ? nc_mxfp4_dot32(wv1, ws1, a0, a1, ad) : 0.0f;
        s0 = nc_wsum32(s0);
        s1 = nc_wsum32(s1);
        if (lane32 == 0) {
            sm.val[i0] = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
            sm.val[i1] = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
        }
    }
    __syncthreads();
    if (sub == 0) {
        const float v = sm.val[lane32];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 127.0f, id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        const size_t q_off = (size_t) ek * fl + n_base;
        aq_mid[q_off + lane32] = (int8_t) iv;
        if (lane32 == 0) as_mid[q_off >> 5] = d;
    }
}

// 14b. Fused Single-Stream mix P2P AR + HC write + next ffn_norm Q8 (bid==0) || MoE router + lat_dn Q8 (bid>=1)!
//      Hides 100% of all 39 mix 2-hop P2P All-Reduces (~0.45-0.50 ms/tok!) behind router+lat_dn (which only reads pre-mix aq_sh!).
//      Grid: <<<1 + (n_exp + moe_latent + 3) / 4, 256>>>
__global__ __launch_bounds__(256, 3) void k_nc_dec_ar_mix_rtr_lat_q8(
        // mix AR + HC write + ffn_norm Q8 args (bid == 0)
        const float * __restrict__ upd,
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_w,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int D, const uint32_t * __restrict__ base_d, uint32_t seq_off,
        const float * __restrict__ next_hc_w0, const float * __restrict__ next_norm_w0,
        float rms_eps, int8_t * __restrict__ aq0, float * __restrict__ as0,
        // router + lat_dn Q8 args (bid >= 1, reads aq_sh/as_sh!)
        const int8_t * __restrict__ aq_sh, const float * __restrict__ as_sh,
        const int8_t * __restrict__ rtr_qv, const __half * __restrict__ rtr_qs,
        const int8_t * __restrict__ lat_dn_qv, const __half * __restrict__ lat_dn_qs,
        float * __restrict__ router_lg, float * __restrict__ latent,
        int n_exp, int moe_latent) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (blockIdx.x == 0) {
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int n8 = D >> 3; // 384 for D=3072 -> 2 passes for tid < 128, 1 pass for tid >= 128
        const float4 * b4 = (const float4 *) upd;
        const uint4 * mi0 = (const uint4 *) my_in0;
        const uint4 * mi1 = (const uint4 *) my_in1;
        uint4 * p1 = (uint4 *) p1_in0;
        uint4 * p2 = (uint4 *) p2_in1;

        float4 a0[2], a1[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + p * 256;
            if (i < n8) {
                a0[p] = b4[i * 2 + 0]; a1[p] = b4[i * 2 + 1];
                p1[i] = nc_pack8_bf16(a0[p], a1[p]);
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
                __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + p * 256;
            if (i < n8) {
                nc_add8_bf16(a0[p], a1[p], mi0[i]);
                p2[i] = nc_pack8_bf16(a0[p], a1[p]);
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
                __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();

        const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
        const float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2];
        const float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5];
        const float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8];
        const float fw0 = next_hc_w0[0], fw1 = next_hc_w0[1], fw2 = next_hc_w0[2];
        float4 * s0 = (float4 *) (streams + (size_t) 0 * D);
        float4 * s1 = (float4 *) (streams + (size_t) 1 * D);
        float4 * s2 = (float4 *) (streams + (size_t) 2 * D);

        // Reuse a0/a1 in place to hold v0a/v0b -> cuts live VGPRs in half (0 spills!)
        float ss0 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + p * 256;
            if (i < n8) {
                nc_add8_bf16(a0[p], a1[p], mi1[i]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int d4 = i * 2 + j;
                    const float4 uv = (j == 0) ? a0[p] : a1[p];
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
                    const float4 v0 = make_float4(fw0*y0.x + fw1*y1.x + fw2*y2.x, fw0*y0.y + fw1*y1.y + fw2*y2.y,
                                                  fw0*y0.z + fw1*y1.z + fw2*y2.z, fw0*y0.w + fw1*y1.w + fw2*y2.w);
                    if (j == 0) a0[p] = v0; else a1[p] = v0;
                    ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
                }
            }
        }
        __shared__ float sm0[4];
        ss0 = nc_wsum64(ss0);
        if (lane == 0) sm0[wave] = ss0;
        __syncthreads();
        const float inv0 = rsqrtf((sm0[0] + sm0[1] + sm0[2] + sm0[3]) / (float) D + rms_eps);
        const float4 * nw0 = (const float4 *) next_norm_w0;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int i = tid + p * 256;
            if (i < n8) {
                const float4 wa0 = nw0[i * 2 + 0], wa1 = nw0[i * 2 + 1];
                const float4 q0 = make_float4(a0[p].x*inv0*wa0.x, a0[p].y*inv0*wa0.y, a0[p].z*inv0*wa0.z, a0[p].w*inv0*wa0.w);
                const float4 q1 = make_float4(a1[p].x*inv0*wa1.x, a1[p].y*inv0*wa1.y, a1[p].z*inv0*wa1.z, a1[p].w*inv0*wa1.w);
                float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                                 fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
                am = fmaxf(am, __shfl_xor(am, 1, 64));
                am = fmaxf(am, __shfl_xor(am, 2, 64));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                ((uint2 *) aq0)[i] = make_uint2((uint32_t) nc_q8_pack4(q0, id), (uint32_t) nc_q8_pack4(q1, id));
                if ((i & 3) == 0) as0[i >> 2] = d;
            }
        }
    } else {
        const int r = (blockIdx.x - 1) * 4 + wave;
        if (r >= n_exp + moe_latent) return;
        const int8_t * qv = (r < n_exp) ? rtr_qv : lat_dn_qv;
        const __half * qs = (r < n_exp) ? rtr_qs : lat_dn_qs;
        float * dst = (r < n_exp) ? router_lg : latent;
        const int lr = (r < n_exp) ? r : (r - n_exp);
        const int n16 = D >> 4, nblk = D >> 5;
        const int4 * a4 = (const int4 *) aq_sh;
        const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) lr * D));
        const __half * qsr = qz_gp(qs + (size_t) lr * nblk);
        float sum = 0.0f;
        #pragma unroll 3
        for (int i = lane; i < n16; i += 64) {
            const int b = i >> 1;
            const int4 av = a4[i], wv = w4[i];
            int32_t d = 0;
            d = __builtin_amdgcn_sdot4(av.x, wv.x, d, false);
            d = __builtin_amdgcn_sdot4(av.y, wv.y, d, false);
            d = __builtin_amdgcn_sdot4(av.z, wv.z, d, false);
            d = __builtin_amdgcn_sdot4(av.w, wv.w, d, false);
            sum = __builtin_fmaf((float) d, as_sh[b] * __half2float(qsr[b]), sum);
        }
        sum = nc_wsum64(sum);
        if (lane == 0) dst[lr] = sum;
    }
}

// 14c. Fused MoE router_topk + latent Q8 quant (bid==0) || Shared Expert UP + ReLU^2 + direct Q8 quant (bid=1..fl/32)!
//      Eliminates 39 kernel launches + 39x ffn_mid HBM round-trips + hides router_topk behind sh_up with 8x register activation reuse!
//      Grid: <<<1 + fl / 32, 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_dec_shup_rtr_q8(
        // router_topk + latent Q8 args (bid == 0)
        const float * __restrict__ router_lg,
        const float * __restrict__ bias,
        const float * __restrict__ latent,
        int32_t * __restrict__ exp_ids,
        float * __restrict__ exp_wts,
        int8_t * __restrict__ aq_lat,
        float * __restrict__ as_lat,
        float * __restrict__ routed,
        int n_exp, int n_used, int moe_latent,
        float expert_scale, int expert_norm, int bias_on_logits,
        // sh_up + direct Q8 quant args (bid >= 1)
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ sh_up_qv, const __half * __restrict__ sh_up_qs,
        int8_t * __restrict__ aq_sh_mid, float * __restrict__ as_sh_mid,
        int D, int fl) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (blockIdx.x == 0) {
        __shared__ uint32_t s_pk[512];
        __shared__ float s_pr[512], s_topp[16];
        __shared__ int32_t s_topi[16];
        const int sub = tid >> 5, lane32 = tid & 31;
        for (int e = tid; e < 512; e += 256) {
            if (e < n_exp) {
                const float lg = router_lg[e];
                const float p = nc_sigmoid(lg);
                const float b = bias ? bias[e] : 0.0f;
                s_pk[e] = nc_dg_pack_si32(bias_on_logits ? (lg + b) : (p + b), e);
                s_pr[e] = p;
            } else {
                s_pk[e] = 0u; s_pr[e] = 0.0f;
            }
        }
        for (int d = tid; d < moe_latent; d += 256) routed[d] = 0.0f;
        __syncthreads();
        if (wave == 0) {
            uint32_t m0 = s_pk[lane],       m1 = s_pk[lane + 64],  m2 = s_pk[lane + 128], m3 = s_pk[lane + 192];
            uint32_t m4 = s_pk[lane + 256], m5 = s_pk[lane + 320], m6 = s_pk[lane + 384], m7 = s_pk[lane + 448];
            for (int k = 0; k < n_used; ++k) {
                uint32_t best = max(max(max(m0, m1), max(m2, m3)), max(max(m4, m5), max(m6, m7)));
                uint32_t w = nc_dg_wmax64_u32(best);
                if (m0 == w) m0 = 0u; else if (m1 == w) m1 = 0u; else if (m2 == w) m2 = 0u; else if (m3 == w) m3 = 0u;
                else if (m4 == w) m4 = 0u; else if (m5 == w) m5 = 0u; else if (m6 == w) m6 = 0u; else if (m7 == w) m7 = 0u;
                if (lane == 0) {
                    int idx = (int) ((~w) & 511u);
                    s_topi[k] = idx; s_topp[k] = s_pr[idx];
                }
            }
            if (lane == 0) {
                float psum = 0.0f;
                for (int k = 0; k < n_used; ++k) psum += s_topp[k];
                const float inv = (expert_norm && psum > 1e-20f) ? (expert_scale / psum) : expert_scale;
                for (int k = 0; k < n_used; ++k) {
                    exp_ids[k] = s_topi[k];
                    exp_wts[k] = s_topp[k] * inv;
                }
            }
        } else {
            const int nblk = moe_latent >> 5;
            const int qsub = sub - 2;
            for (int blk = qsub; blk < nblk; blk += 6) {
                const float v = latent[(blk << 5) + lane32];
                const float am = nc_amax32(fabsf(v));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                int iv = __float2int_rn(v * id);
                aq_lat[(blk << 5) + lane32] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
                if (lane32 == 0) as_lat[blk] = d;
            }
        }
    } else {
        __shared__ float s_val[32];
        const int blk = blockIdx.x - 1;
        const int n_base = blk * 32;
        if (n_base >= fl) return;
        const int n16 = D >> 4, nblk = D >> 5;
        const int4 * a4 = (const int4 *) aq_cur;
        // Cache D=3072 (n16=192 -> 3 int4s/lane) in registers ONCE across all 8 rows!
        int4 ar[3]; float asr[3];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int i = lane + s * 64;
            ar[s]  = (i < n16) ? a4[i] : make_int4(0,0,0,0);
            asr[s] = (i < n16) ? as_cur[i >> 1] : 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = n_base + j * 4 + wave;
            const int4 * w4 = qz_gp((const int4 *) (sh_up_qv + (size_t) r * D));
            const __half * qsr = qz_gp(sh_up_qs + (size_t) r * nblk);
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int i = lane + s * 64;
                if (i < n16) {
                    const int4 wv = w4[i];
                    int32_t d = 0;
                    d = __builtin_amdgcn_sdot4(ar[s].x, wv.x, d, false);
                    d = __builtin_amdgcn_sdot4(ar[s].y, wv.y, d, false);
                    d = __builtin_amdgcn_sdot4(ar[s].z, wv.z, d, false);
                    d = __builtin_amdgcn_sdot4(ar[s].w, wv.w, d, false);
                    sum = __builtin_fmaf((float) d, asr[s] * __half2float(qsr[i >> 1]), sum);
                }
            }
            sum = nc_wsum64(sum);
            if (lane == 0) s_val[j * 4 + wave] = (sum > 0.0f) ? nc_relu_sqr_clamp16(sum) : 0.0f;
        }
        __syncthreads();
        if (tid < 32) {
            const float v = s_val[tid];
            const float am = nc_amax32(fabsf(v));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv = __float2int_rn(v * id);
            aq_sh_mid[n_base + tid] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if (tid == 0) as_sh_mid[blk] = d;
        }
    }
}

// ---- Hybrid Q4_0 (per-32 symmetric [-7..+7]) Zero-Spill Decode Trunk Kernels (1.89x less HBM2 BW!) ----

// Load-time FP16 -> Q4_0 (16B packed nibbles + 2B FP16 scale per 32 weights; 8 sub-warps/block = 8 blocks/CTA)
// Layout: byte k (0..15) holds lo=(q[k]+8) in bits [3:0] and hi=(q[k+16]+8) in bits [7:4].
__global__ __launch_bounds__(256) void k_nc_quant_f16_to_q4(
        const __half * __restrict__ src, uint8_t * __restrict__ q4v, __half * __restrict__ q4s, int n_blk) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blk) return;
    const float v = __half2float(src[(size_t) blk * 32 + lane]);
    const float am = nc_amax32(fabsf(v));
    const float d = am / 7.0f;
    const float id = am > 0.0f ? (7.0f / am) : 0.0f;
    int q = __float2int_rn(v * id);
    q = (q < -7 ? -7 : (q > 7 ? 7 : q)) + 8; // [1..15]
    const int q_hi = __shfl_xor(q, 16, 32);
    if (lane < 16) q4v[(size_t) blk * 16 + lane] = (uint8_t) (q | (q_hi << 4));
    if (lane == 0) q4s[blk] = __float2half_rn(d);
}

// Load-time Q8_0 -> Q4_0 (identical nibble/scale layout as k_nc_quant_f16_to_q4)
__global__ __launch_bounds__(256) void k_nc_quant_q8_to_q4(
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        uint8_t * __restrict__ q4v, __half * __restrict__ q4s, int n_blk) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blk) return;
    const float v = (float) qv[(size_t) blk * 32 + lane] * __half2float(qs[blk]);
    const float am = nc_amax32(fabsf(v));
    const float d = am / 7.0f;
    const float id = am > 0.0f ? (7.0f / am) : 0.0f;
    int q = __float2int_rn(v * id);
    q = (q < -7 ? -7 : (q > 7 ? 7 : q)) + 8; // [1..15]
    const int q_hi = __shfl_xor(q, 16, 32);
    if (lane < 16) q4v[(size_t) blk * 16 + lane] = (uint8_t) (q | (q_hi << 4));
    if (lane == 0) q4s[blk] = __float2half_rn(d);
}

__device__ __forceinline__ int32_t nc_dg_q4_dot32_i32(const int4 a0, const int4 a1, const uint4 wv, int32_t sub8) {
    const uint32_t m = 0x0F0F0F0Fu;
    int32_t d = 0;
    d = __builtin_amdgcn_sdot4(a0.x, (int32_t) (wv.x & m), d, false);
    d = __builtin_amdgcn_sdot4(a0.y, (int32_t) (wv.y & m), d, false);
    d = __builtin_amdgcn_sdot4(a0.z, (int32_t) (wv.z & m), d, false);
    d = __builtin_amdgcn_sdot4(a0.w, (int32_t) (wv.w & m), d, false);
    d = __builtin_amdgcn_sdot4(a1.x, (int32_t) ((wv.x >> 4) & m), d, false);
    d = __builtin_amdgcn_sdot4(a1.y, (int32_t) ((wv.y >> 4) & m), d, false);
    d = __builtin_amdgcn_sdot4(a1.z, (int32_t) ((wv.z >> 4) & m), d, false);
    d = __builtin_amdgcn_sdot4(a1.w, (int32_t) ((wv.w >> 4) & m), d, false);
    return d - sub8;
}

__device__ __forceinline__ int32_t nc_dg_q4_sub8(const int4 a0, const int4 a1) {
    const int32_t c8 = 0x08080808;
    int32_t s = 0;
    s = __builtin_amdgcn_sdot4(a0.x, c8, s, false);
    s = __builtin_amdgcn_sdot4(a0.y, c8, s, false);
    s = __builtin_amdgcn_sdot4(a0.z, c8, s, false);
    s = __builtin_amdgcn_sdot4(a0.w, c8, s, false);
    s = __builtin_amdgcn_sdot4(a1.x, c8, s, false);
    s = __builtin_amdgcn_sdot4(a1.y, c8, s, false);
    s = __builtin_amdgcn_sdot4(a1.z, c8, s, false);
    s = __builtin_amdgcn_sdot4(a1.w, c8, s, false);
    return s;
}

// Q4_0 GDP fused input GEMV (32-lane sub-warp RPB=8: nblk=96 -> EXACT 3 iters/lane, 0 idle lanes!)
// Grid: <<<(nq+nk+nv+ng+na+nb + 7) / 8, 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_dec_gdp_in_q4_rpb8(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const uint8_t * __restrict__ q4v, const __half * __restrict__ q4s, int D,
        float * __restrict__ q_buf, int nq,
        float * __restrict__ k_buf, int nk,
        float * __restrict__ v_buf, int nv,
        float * __restrict__ g_buf, int ng,
        float * __restrict__ a_buf, int na,
        float * __restrict__ b_buf, int nb) {
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int r = blockIdx.x * 8 + sub;
    const int n_tot = nq + nk + nv + ng + na + nb;
    if (r >= n_tot) return;
    const int nblk = D >> 5;
    const int4 * a4 = (const int4 *) aq;
    const uint4 * w4 = qz_gp((const uint4 *) (q4v + (size_t) r * (D >> 1)));
    const __half * qsr = qz_gp(q4s + (size_t) r * nblk);
    float sum = 0.0f;
    #pragma unroll 3
    for (int b = lane32; b < nblk; b += 32) {
        const int4 a0 = a4[b * 2 + 0], a1 = a4[b * 2 + 1];
        const int32_t d = nc_dg_q4_dot32_i32(a0, a1, w4[b], nc_dg_q4_sub8(a0, a1));
        sum = __builtin_fmaf((float) d, as[b] * __half2float(qsr[b]), sum);
    }
    sum = nc_wsum32(sum);
    if (lane32 == 0) {
        int o = r;
        if (o < nq) q_buf[o] = sum;
        else if ((o -= nq) < nk) k_buf[o] = sum;
        else if ((o -= nk) < nv) v_buf[o] = sum;
        else if ((o -= nv) < ng) g_buf[o] = sum;
        else if ((o -= ng) < na) a_buf[o] = sum;
        else b_buf[o - na] = sum;
    }
}

// Q4_0 4-lane/row Small-K GEMV (GDP wo K=384 -> nblk=12 -> EXACT 3 blocks/lane, 0% idle lanes, 0 spills!)
// Grid: <<<(N + 15) / 16, 64>>> (192 blocks across 60 CUs)
__global__ __launch_bounds__(64, 6) void k_nc_dec_gemv_q4_k4l(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const uint8_t * __restrict__ q4v, const __half * __restrict__ q4s,
        float * __restrict__ dst, int K, int N) {
    const int tid = threadIdx.x, grp = tid >> 2, l4 = tid & 3;
    const int r = blockIdx.x * 16 + grp;
    if (r >= N) return;
    const int nblk = K >> 5;
    const int4 * a4 = (const int4 *) aq;
    const uint4 * w4 = qz_gp((const uint4 *) (q4v + (size_t) r * (K >> 1)));
    const __half * qsr = qz_gp(q4s + (size_t) r * nblk);
    float sum = 0.0f;
    #pragma unroll 3
    for (int b = l4; b < nblk; b += 4) {
        const int4 a0 = a4[b * 2 + 0], a1 = a4[b * 2 + 1];
        const int32_t d = nc_dg_q4_dot32_i32(a0, a1, w4[b], nc_dg_q4_sub8(a0, a1));
        sum = __builtin_fmaf((float) d, as[b] * __half2float(qsr[b]), sum);
    }
    sum += __shfl_xor(sum, 2, 64);
    sum += __shfl_xor(sum, 1, 64);
    if (l4 == 0) dst[r] = sum;
}

__device__ __forceinline__ int32_t nc_dg_sdot4_16(const int4 a, const int4 w) {
    int32_t acc = 0;
    acc = __builtin_amdgcn_sdot4(a.x, w.x, acc, false);
    acc = __builtin_amdgcn_sdot4(a.y, w.y, acc, false);
    acc = __builtin_amdgcn_sdot4(a.z, w.z, acc, false);
    acc = __builtin_amdgcn_sdot4(a.w, w.w, acc, false);
    return acc;
}

// Q8_0 4-lane/row Small-K GEMV (MoE lat_up K=192 -> n16=12 -> EXACT 3 int4s/lane, 0% idle lanes, 0 spills!)
// Grid: <<<(N + 15) / 16, 64>>> (192 blocks across 60 CUs)
template <bool ACC = false>
__global__ __launch_bounds__(64, 8) void k_nc_dec_gemv_q8_k4l(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ dst, int K, int N) {
    const int tid = threadIdx.x, grp = tid >> 2, l4 = tid & 3;
    const int r = blockIdx.x * 16 + grp;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5;
    const int4 * a4 = (const int4 *) aq;
    const int4 * w4 = (const int4 *) (qv + (size_t) r * K);
    const __half * qsr = qs + (size_t) r * nblk;
    float sum = 0.0f;
    #pragma unroll 3
    for (int i = l4; i < n16; i += 4) {
        const int b = i >> 1;
        sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as[b] * __half2float(qsr[b]), sum);
    }
    sum += __shfl_xor(sum, 2, 64);
    sum += __shfl_xor(sum, 1, 64);
    if (l4 == 0) {
        if constexpr (ACC) dst[r] += sum;
        else               dst[r]  = sum;
    }
}

// Q4_0 general 0-LDS 32-lane sub-warp RPB=8 GEMV (wo GDP K=1536 nblk=48, wo Att K=1024 nblk=32 -> 0 idle lanes!)
// Grid: <<<(N + 7) / 8, 256>>>
template <bool ACT = false>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gemv_q4_rpb8(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const uint8_t * __restrict__ q4v, const __half * __restrict__ q4s,
        float * __restrict__ dst, int K, int N) {
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int r = blockIdx.x * 8 + sub;
    if (r >= N) return;
    const int nblk = K >> 5;
    const int4 * a4 = (const int4 *) aq;
    const uint4 * w4 = qz_gp((const uint4 *) (q4v + (size_t) r * (K >> 1)));
    const __half * qsr = qz_gp(q4s + (size_t) r * nblk);
    float sum = 0.0f;
    #pragma unroll 2
    for (int b = lane32; b < nblk; b += 32) {
        const int4 a0 = a4[b * 2 + 0], a1 = a4[b * 2 + 1];
        const int32_t d = nc_dg_q4_dot32_i32(a0, a1, w4[b], nc_dg_q4_sub8(a0, a1));
        sum = __builtin_fmaf((float) d, as[b] * __half2float(qsr[b]), sum);
    }
    sum = nc_wsum32(sum);
    if (lane32 == 0) {
        if constexpr (ACT) dst[r] = (sum > 0.0f) ? nc_relu_sqr_clamp16(sum) : 0.0f;
        else               dst[r] = sum;
    }
}

// Q8_0 helpers (nc_dg_sdot4_16 defined above)

__device__ __forceinline__ void nc_dg_quant_a_q8(
        const float * __restrict__ src, int8_t * __restrict__ s_aq, float * __restrict__ s_as, int K, int sub, int lane32) {
    const int nblk = K >> 5;
    for (int blk = sub; blk < nblk; blk += 8) {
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

__device__ __forceinline__ void nc_dg_dot2_q8_64_lds(
        const int8_t * __restrict__ s_aq, const float * __restrict__ s_as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        int r0, int r1, int N, int K, int lane, float & s0, float & s1) {
    const int n16 = K >> 4;
    const int nblk = K >> 5;
    const int r1c = (r1 < N) ? r1 : r0;
    const int4 * a4 = (const int4 *) s_aq;
    const int4 * w0 = (const int4 *) (qv + (size_t) r0 * K);
    const int4 * w1 = (const int4 *) (qv + (size_t) r1c * K);
    const __half * qs0 = qs + (size_t) r0 * nblk;
    const __half * qs1 = qs + (size_t) r1c * nblk;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        const int4 av = a4[i];
        const float as = s_as[b];
        acc0 = __builtin_fmaf((float) nc_dg_sdot4_16(av, w0[i]), as * __half2float(qs0[b]), acc0);
        acc1 = __builtin_fmaf((float) nc_dg_sdot4_16(av, w1[i]), as * __half2float(qs1[b]), acc1);
    }
    s0 = nc_wsum64(acc0);
    s1 = nc_wsum64(acc1);
}

// 14. 0-LDS 0-__syncthreads() RPB=4 Q8_0 Fused GDP input projection (verified 749 GB/s = 0.726 ms!)
//     Grid: <<<(n_raw + 3) / 4, 256>>>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gdp_in_q8_rpb4(
        const int8_t * __restrict__ aq_cur,
        const float * __restrict__ as_cur,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        int D,
        float * __restrict__ q_buf, int nq,
        float * __restrict__ k_buf, int nk,
        float * __restrict__ v_buf, int nv,
        float * __restrict__ g_buf, int ng,
        float * __restrict__ ssm_g, int n_alpha,
        float * __restrict__ ssm_b, int n_beta) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n_raw = nq + nk + nv + ng + n_alpha + n_beta;
    const int r = blockIdx.x * 4 + wave;
    if (r >= n_raw) return;
    const int n16 = D >> 4, nblk = D >> 5;
    const int4 * a4 = (const int4 *) aq_cur;
    const int4 * w4 = (const int4 *) (qv + (size_t) r * D);
    const __half * qsr = qs + (size_t) r * nblk;
    float sum = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as_cur[b] * __half2float(qsr[b]), sum);
    }
    sum = nc_wsum64(sum);
    if (lane == 0) {
        int o = r;
        if (o < nq) { q_buf[o] = sum; return; } o -= nq;
        if (o < nk) { k_buf[o] = sum; return; } o -= nk;
        if (o < nv) { v_buf[o] = sum; return; } o -= nv;
        if (o < ng) { g_buf[o] = sum; return; } o -= ng;
        if (o < n_alpha) { ssm_g[o] = sum; return; } o -= n_alpha;
        if (o < n_beta)  { ssm_b[o] = sum; return; }
    }
}

//     Grid: <<<(N + 15) / 16, 256>>>
template <bool ACC = false>
__global__ __launch_bounds__(256, 6) void k_nc_dec_gemv_q8_lds(
        const float * __restrict__ A,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        float * __restrict__ dst,
        int K, int N) {
    __shared__ int8_t s_aq[3072];
    __shared__ float  s_as[96];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    nc_dg_quant_a_q8(A, s_aq, s_as, K, sub, lane32);
    const int base_r = blockIdx.x * 16 + wave * 4;
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        const int r0 = base_r + j, r1 = r0 + 1;
        if (r0 >= N) break;
        float s0, s1;
        nc_dg_dot2_q8_64_lds(s_aq, s_as, qv, qs, r0, r1, N, K, lane, s0, s1);
        if (lane == 0) {
            if constexpr (ACC) { dst[r0] += s0; if (r1 < N) dst[r1] += s1; }
            else               { dst[r0]  = s0; if (r1 < N) dst[r1]  = s1; }
        }
    }
}

// 21. 0-LDS-input Pre-Quantized Q8_0 LM Head + Block Argmax (register-caches aq_cur/as_cur across all 8 rows/wave!)
//     Grid: <<<(valid_vocab + 31) / 32, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_lm_head_q8_preq_argmax(
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ blk_v, int32_t * __restrict__ blk_i,
        int D, int valid_vocab, int vocab_off) {
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r_base = blockIdx.x * 32;
    const int n16 = D >> 4, nblk = D >> 5;
    const int4 * a4 = (const int4 *) aq_cur;
    float bv = -1e30f;
    int32_t bi = 0;
    if (D == 3072) {
        // Fast path: cache all 3 int4 activations + 3 scales once in VGPRs -> 8x fewer activation loads!
        const int4 ac0 = a4[lane], ac1 = a4[lane + 64], ac2 = a4[lane + 128];
        const float sc0 = as_cur[lane >> 1], sc1 = as_cur[(lane + 64) >> 1], sc2 = as_cur[(lane + 128) >> 1];
        for (int r = wave; r < 32; r += 4) {
            const int row = r_base + r;
            if (row < valid_vocab) {
                const int4 * w4 = (const int4 *) (qv + (size_t) row * 3072);
                const __half * qsr = qs + (size_t) row * 96;
                float sum = (float) nc_dg_sdot4_16(ac0, w4[lane]) * (sc0 * __half2float(qsr[lane >> 1]));
                sum = __builtin_fmaf((float) nc_dg_sdot4_16(ac1, w4[lane + 64]), sc1 * __half2float(qsr[(lane + 64) >> 1]), sum);
                sum = __builtin_fmaf((float) nc_dg_sdot4_16(ac2, w4[lane + 128]), sc2 * __half2float(qsr[(lane + 128) >> 1]), sum);
                sum = nc_wsum64(sum);
                if (lane == 0 && (sum > bv || (sum == bv && row < bi))) { bv = sum; bi = row; }
            }
        }
    } else {
        for (int r = wave; r < 32; r += 4) {
            const int row = r_base + r;
            if (row < valid_vocab) {
                const int4 * w4 = (const int4 *) (qv + (size_t) row * D);
                const __half * qsr = qs + (size_t) row * nblk;
                float sum = 0.0f;
                #pragma unroll 3
                for (int i = lane; i < n16; i += 64) {
                    const int b = i >> 1;
                    sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as_cur[b] * __half2float(qsr[b]), sum);
                }
                sum = nc_wsum64(sum);
                if (lane == 0 && (sum > bv || (sum == bv && row < bi))) { bv = sum; bi = row; }
            }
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

// 21b. Pre-Quantized Q8_0 LM Head + Block Top-2 (for lossless MTP logit-gap early stopping, 0 extra HBM2 reads!)
//      Grid: <<<(valid_vocab + 31) / 32, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_lm_head_q8_preq_top2(
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ blk_v1, int32_t * __restrict__ blk_i1, float * __restrict__ blk_v2,
        int D, int valid_vocab, int vocab_off) {
    __shared__ float sv1[4], sv2[4];
    __shared__ int32_t si1[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r_base = blockIdx.x * 32;
    const int n16 = D >> 4, nblk = D >> 5;
    const int4 * a4 = (const int4 *) aq_cur;
    float bv1 = -1e30f, bv2 = -1e30f;
    int32_t bi1 = 0;
    for (int r = wave; r < 32; r += 4) {
        const int row = r_base + r;
        if (row < valid_vocab) {
            const int4 * w4 = (const int4 *) (qv + (size_t) row * D);
            const __half * qsr = qs + (size_t) row * nblk;
            float sum = 0.0f;
            #pragma unroll 3
            for (int i = lane; i < n16; i += 64) {
                const int b = i >> 1;
                sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as_cur[b] * __half2float(qsr[b]), sum);
            }
            sum = nc_wsum64(sum);
            if (lane == 0) {
                if (sum > bv1 || (sum == bv1 && row < bi1)) { bv2 = bv1; bv1 = sum; bi1 = row; }
                else if (sum > bv2) { bv2 = sum; }
            }
        }
    }
    if (lane == 0) { sv1[wave] = bv1; si1[wave] = bi1; sv2[wave] = bv2; }
    __syncthreads();
    if (tid == 0) {
        float gv1 = sv1[0], gv2 = sv2[0];
        int32_t gi1 = si1[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float wv1 = sv1[w], wv2 = sv2[w];
            const int32_t wi1 = si1[w];
            if (wv1 > gv1 || (wv1 == gv1 && wi1 < gi1)) {
                gv2 = fmaxf(gv1, wv2); gv1 = wv1; gi1 = wi1;
            } else {
                gv2 = fmaxf(gv2, wv1);
            }
        }
        blk_v1[blockIdx.x] = gv1;
        blk_i1[blockIdx.x] = gi1 + vocab_off;
        blk_v2[blockIdx.x] = gv2;
    }
}

// Reduce per-block Top-2 into out_v[0]=top1_v, out_v[1]=top2_v, out_i[0]=top1_i (safe for n_blk == 0!)
__global__ __launch_bounds__(256) void k_nc_top2_reduce(
        const float * __restrict__ blk_v1, const int32_t * __restrict__ blk_i1,
        const float * __restrict__ blk_v2, int n_blk,
        float * __restrict__ out_v, int32_t * __restrict__ out_i) {
    __shared__ float sv1[256], sv2[256];
    __shared__ int32_t si1[256];
    const int tid = threadIdx.x;
    float bv1 = -1e30f, bv2 = -1e30f;
    int32_t bi1 = 0;
    for (int i = tid; i < n_blk; i += 256) {
        const float v1 = blk_v1[i], v2 = blk_v2[i];
        const int32_t idx = blk_i1[i];
        if (v1 > bv1 || (v1 == bv1 && idx < bi1)) {
            bv2 = fmaxf(bv1, v2); bv1 = v1; bi1 = idx;
        } else {
            bv2 = fmaxf(bv2, v1);
        }
    }
    sv1[tid] = bv1; si1[tid] = bi1; sv2[tid] = bv2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float ov1 = sv1[tid + s], ov2 = sv2[tid + s];
            const int32_t oi1 = si1[tid + s];
            if (ov1 > sv1[tid] || (ov1 == sv1[tid] && oi1 < si1[tid])) {
                sv2[tid] = fmaxf(sv1[tid], ov2); sv1[tid] = ov1; si1[tid] = oi1;
            } else {
                sv2[tid] = fmaxf(sv2[tid], ov1);
            }
        }
        __syncthreads();
    }
    if (tid == 0) { out_v[0] = sv1[0]; out_v[1] = sv2[0]; out_i[0] = si1[0]; }
}

// 22. 0-LDS 0-__syncthreads() MXFP4 MoE DOWN (L2-hot aq_mid, per-lane weighted sum, single nc_wsum32, 2-expert prefetch!)
//     Grid: <<<(moe_latent / 8) * SPLITS, 256>>>  (SPLITS=1 -> 96 blks, 0 atomicAdd; SPLITS=2 -> 192 blks; SPLITS=5 -> 480 blks)
template <int SPLITS = 2>
__global__ __launch_bounds__(256, 8) void k_nc_dec_moe_dn_mxfp4_v2(
        const int8_t * __restrict__ aq_mid,
        const float * __restrict__ as_mid,
        const uint8_t * __restrict__ dn_v,
        const uint8_t * __restrict__ dn_s,
        const int32_t * __restrict__ exp_ids,
        const float * __restrict__ exp_wts,
        float * __restrict__ routed,
        int fl, int moe_latent, int n_used) {
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int n_rb = moe_latent >> 3;
    const int split = (SPLITS > 1) ? (blockIdx.x / n_rb) : 0;
    const int rb = (SPLITS > 1) ? (blockIdx.x - split * n_rb) : blockIdx.x;
    const int r = rb * 8 + sub;
    if (r >= moe_latent) return;
    const int per = (n_used + SPLITS - 1) / SPLITS;
    const int k0 = split * per;
    const int k1 = min(n_used, k0 + per);
    const int nblk_f = fl >> 5; // 32
    const size_t row_v_stride = (size_t) (fl >> 1);
    float acc = 0.0f;
    int k = k0;
    for (; k + 1 < k1; k += 2) {
        const int eid0 = exp_ids[k], eid1 = exp_ids[k + 1];
        const float wt0 = exp_wts[k], wt1 = exp_wts[k + 1];
        const size_t wr0 = (size_t) eid0 * moe_latent + r;
        const size_t wr1 = (size_t) eid1 * moe_latent + r;
        const uint4 wv0 = qz_gp((const uint4 *) (dn_v + wr0 * row_v_stride))[lane32];
        const uint8_t ws0 = qz_gp(dn_s + wr0 * nblk_f)[lane32];
        const uint4 wv1 = qz_gp((const uint4 *) (dn_v + wr1 * row_v_stride))[lane32];
        const uint8_t ws1 = qz_gp(dn_s + wr1 * nblk_f)[lane32];
        const int4 * aq0 = (const int4 *) (aq_mid + (size_t) k * fl);
        const int4 * aq1 = (const int4 *) (aq_mid + (size_t) (k + 1) * fl);
        const float as0 = as_mid[(size_t) k * nblk_f + lane32];
        const float as1 = as_mid[(size_t) (k + 1) * nblk_f + lane32];
        acc = __builtin_fmaf(wt0, nc_mxfp4_dot32(wv0, ws0, aq0[lane32 * 2 + 0], aq0[lane32 * 2 + 1], as0), acc);
        acc = __builtin_fmaf(wt1, nc_mxfp4_dot32(wv1, ws1, aq1[lane32 * 2 + 0], aq1[lane32 * 2 + 1], as1), acc);
    }
    if (k < k1) {
        const int eid0 = exp_ids[k];
        const float wt0 = exp_wts[k];
        const size_t wr0 = (size_t) eid0 * moe_latent + r;
        const uint4 wv0 = qz_gp((const uint4 *) (dn_v + wr0 * row_v_stride))[lane32];
        const uint8_t ws0 = qz_gp(dn_s + wr0 * nblk_f)[lane32];
        const int4 * aq0 = (const int4 *) (aq_mid + (size_t) k * fl);
        const float as0 = as_mid[(size_t) k * nblk_f + lane32];
        acc = __builtin_fmaf(wt0, nc_mxfp4_dot32(wv0, ws0, aq0[lane32 * 2 + 0], aq0[lane32 * 2 + 1], as0), acc);
    }
    acc = nc_wsum32(acc);
    if (lane32 == 0) {
        if constexpr (SPLITS == 1) routed[r] = acc;
        else                       atomicAdd(routed + r, acc);
    }
}

// 21c. Fused MoE Down MXFP4 (bid < n_moe_blks) || Q4_0 Shared Expert UP + ReLU^2 + direct Q8 quant (bid >= n_moe_blks)!
//      Fills moe_dn's 48-CU 4th-wave tail (192 + 32 = 224 blocks) and unblocks moe_up immediately after 1-block router!
//      Grid: <<<(moe_latent / 8) * SPLITS + (fl + 31) / 32, 256>>>
template <int SPLITS = 2>
__global__ __launch_bounds__(256, 4) void k_nc_dec_moe_dn_shup_q4(
        const int8_t * __restrict__ aq_mid,
        const float * __restrict__ as_mid,
        const uint8_t * __restrict__ dn_v,
        const uint8_t * __restrict__ dn_s,
        const int32_t * __restrict__ exp_ids,
        const float * __restrict__ exp_wts,
        float * __restrict__ routed,
        int fl, int moe_latent, int n_used,
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const uint8_t * __restrict__ sh_up_q4v, const __half * __restrict__ sh_up_q4s,
        int8_t * __restrict__ aq_sh_mid, float * __restrict__ as_sh_mid, int D) {
    const int tid = threadIdx.x;
    const int n_rb = moe_latent >> 3;
    const int n_moe_blks = n_rb * SPLITS;
    if (blockIdx.x < n_moe_blks) {
        const int sub = tid >> 5, lane32 = tid & 31;
        const int split = (SPLITS > 1) ? (blockIdx.x / n_rb) : 0;
        const int rb = (SPLITS > 1) ? (blockIdx.x - split * n_rb) : blockIdx.x;
        const int r = rb * 8 + sub;
        if (r >= moe_latent) return;
        const int per = (n_used + SPLITS - 1) / SPLITS;
        const int k0 = split * per;
        const int k1 = min(n_used, k0 + per);
        const int nblk_f = fl >> 5;
        const size_t row_v_stride = (size_t) (fl >> 1);
        float acc = 0.0f;
        int k = k0;
        for (; k + 1 < k1; k += 2) {
            const int eid0 = exp_ids[k], eid1 = exp_ids[k + 1];
            const float wt0 = exp_wts[k], wt1 = exp_wts[k + 1];
            const size_t wr0 = (size_t) eid0 * moe_latent + r;
            const size_t wr1 = (size_t) eid1 * moe_latent + r;
            const uint4 wv0 = qz_gp((const uint4 *) (dn_v + wr0 * row_v_stride))[lane32];
            const uint8_t ws0 = qz_gp(dn_s + wr0 * nblk_f)[lane32];
            const uint4 wv1 = qz_gp((const uint4 *) (dn_v + wr1 * row_v_stride))[lane32];
            const uint8_t ws1 = qz_gp(dn_s + wr1 * nblk_f)[lane32];
            const int4 * aq0 = (const int4 *) (aq_mid + (size_t) k * fl);
            const int4 * aq1 = (const int4 *) (aq_mid + (size_t) (k + 1) * fl);
            const float as0 = as_mid[(size_t) k * nblk_f + lane32];
            const float as1 = as_mid[(size_t) (k + 1) * nblk_f + lane32];
            acc = __builtin_fmaf(wt0, nc_mxfp4_dot32(wv0, ws0, aq0[lane32 * 2 + 0], aq0[lane32 * 2 + 1], as0), acc);
            acc = __builtin_fmaf(wt1, nc_mxfp4_dot32(wv1, ws1, aq1[lane32 * 2 + 0], aq1[lane32 * 2 + 1], as1), acc);
        }
        if (k < k1) {
            const int eid0 = exp_ids[k];
            const float wt0 = exp_wts[k];
            const size_t wr0 = (size_t) eid0 * moe_latent + r;
            const uint4 wv0 = qz_gp((const uint4 *) (dn_v + wr0 * row_v_stride))[lane32];
            const uint8_t ws0 = qz_gp(dn_s + wr0 * nblk_f)[lane32];
            const int4 * aq0 = (const int4 *) (aq_mid + (size_t) k * fl);
            const float as0 = as_mid[(size_t) k * nblk_f + lane32];
            acc = __builtin_fmaf(wt0, nc_mxfp4_dot32(wv0, ws0, aq0[lane32 * 2 + 0], aq0[lane32 * 2 + 1], as0), acc);
        }
        acc = nc_wsum32(acc);
        if (lane32 == 0) {
            if constexpr (SPLITS == 1) routed[r] = acc;
            else                       atomicAdd(routed + r, acc);
        }
    } else {
        __shared__ float s_val[32];
        const int wave = tid >> 6, lane = tid & 63;
        const int blk = blockIdx.x - n_moe_blks, n_base = blk * 32;
        if (n_base >= fl) return;
        const int nblk = D >> 5;
        const int4 * a4 = (const int4 *) aq_cur;
        int4 ar0[2], ar1[2]; float asr[2]; int32_t sub8[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int b = lane + s * 64;
            if (b < nblk) {
                ar0[s] = a4[b * 2 + 0]; ar1[s] = a4[b * 2 + 1];
                asr[s] = as_cur[b]; sub8[s] = nc_dg_q4_sub8(ar0[s], ar1[s]);
            } else {
                ar0[s] = make_int4(0,0,0,0); ar1[s] = make_int4(0,0,0,0); asr[s] = 0.0f; sub8[s] = 0;
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = n_base + j * 4 + wave;
            const uint4 * w4 = qz_gp((const uint4 *) (sh_up_q4v + (size_t) r * (D >> 1)));
            const __half * qsr = qz_gp(sh_up_q4s + (size_t) r * nblk);
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int b = lane + s * 64;
                if (b < nblk) {
                    const int32_t d = nc_dg_q4_dot32_i32(ar0[s], ar1[s], w4[b], sub8[s]);
                    sum = __builtin_fmaf((float) d, asr[s] * __half2float(qsr[b]), sum);
                }
            }
            sum = nc_wsum64(sum);
            if (lane == 0) s_val[j * 4 + wave] = (sum > 0.0f) ? nc_relu_sqr_clamp16(sum) : 0.0f;
        }
        __syncthreads();
        if (tid < 32) {
            const float v = s_val[tid];
            const float am = nc_amax32(fabsf(v));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv = __float2int_rn(v * id);
            aq_sh_mid[n_base + tid] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if (tid == 0) as_sh_mid[blk] = d;
        }
    }
}

// 22b. Graph-compatible m=1 Q8 sdot4 DSA Lightning Indexer score + fused coarse 12-bit histogram!
//      8 threads/key (1 int4 = 16 int8/thr = 128 dims) -> 32 keys/block, 2x less HBM2 + sdot4!
//      Grid: <<<240, 256>>> (exact 60 CUs x 4 blocks/CU)
__global__ __launch_bounds__(256, 4) void k_nc_dec_dsa_score_m1(
        const float * __restrict__ iq,      // [4][128]
        const float * __restrict__ iw,      // [4] (scaled by 1/sqrt(512))
        const int8_t * __restrict__ ikc_q8, // [max_ctx][128]
        const float * __restrict__ ikc_qs,  // [max_ctx]
        float * __restrict__ scores,        // [max_ctx]
        uint32_t * __restrict__ g_hist,     // [4096] pre-zeroed coarse histogram
        const int32_t * __restrict__ p0_d,
        int pos_off = 0,
        int kv_rank = 0, int kv_tp = 1,
        const int32_t * __restrict__ ptab = nullptr) {
    const int gpos = *p0_d + pos_off;
    const int pos = (kv_tp > 1) ? ((gpos >= kv_rank) ? ((gpos - kv_rank) / kv_tp) : -1) : gpos;
    const int tid = threadIdx.x, lane = tid & 63, sub = lane & 7;
    const int n_keys = (int) gridDim.x * 32;
    const int k_id = (int) blockIdx.x * 32 + (tid >> 3);
    const float w0 = iw[0], w1 = iw[1], w2 = iw[2], w3 = iw[3];
    int4 qv[4];
    float qsc[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 * qp = (const float4 *) (iq + h * 128 + sub * 16);
        const float4 v0 = qp[0], v1 = qp[1], v2 = qp[2], v3 = qp[3];
        float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                         fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        am = fmaxf(am, fmaxf(fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
                             fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))));
        am = fmaxf(am, __shfl_xor(am, 1, 64));
        am = fmaxf(am, __shfl_xor(am, 2, 64));
        am = fmaxf(am, __shfl_xor(am, 4, 64));
        qsc[h] = am / 127.0f;
        const float id = am > 0.0f ? (127.0f / am) : 0.0f;
        qv[h] = make_int4(nc_q8_pack4(v0, id), nc_q8_pack4(v1, id),
                          nc_q8_pack4(v2, id), nc_q8_pack4(v3, id));
    }
    for (int p = k_id; p <= pos; p += n_keys) {
        const int pp = nc_kv_phys(ptab, p, kv_tp);
        const int4 kv = ((const int4 *) (ikc_q8 + (size_t) pp * 128))[sub];
        const float ksc = ikc_qs[pp];
        int32_t d0 = nc_dg_sdot4_16(qv[0], kv);
        int32_t d1 = nc_dg_sdot4_16(qv[1], kv);
        int32_t d2 = nc_dg_sdot4_16(qv[2], kv);
        int32_t d3 = nc_dg_sdot4_16(qv[3], kv);
        d0 += __shfl_xor(d0, 1, 64); d0 += __shfl_xor(d0, 2, 64); d0 += __shfl_xor(d0, 4, 64);
        d1 += __shfl_xor(d1, 1, 64); d1 += __shfl_xor(d1, 2, 64); d1 += __shfl_xor(d1, 4, 64);
        d2 += __shfl_xor(d2, 1, 64); d2 += __shfl_xor(d2, 2, 64); d2 += __shfl_xor(d2, 4, 64);
        d3 += __shfl_xor(d3, 1, 64); d3 += __shfl_xor(d3, 2, 64); d3 += __shfl_xor(d3, 4, 64);
        if (sub == 0) {
            float tot = fmaxf((float) d0 * (qsc[0] * ksc), 0.0f) * w0
                      + fmaxf((float) d1 * (qsc[1] * ksc), 0.0f) * w1
                      + fmaxf((float) d2 * (qsc[2] * ksc), 0.0f) * w2
                      + fmaxf((float) d3 * (qsc[3] * ksc), 0.0f) * w3;
            scores[p] = tot;
            if (g_hist) {
                uint32_t u = __float_as_uint(tot);
                uint32_t b = ((u & 0x80000000u) ? ~u : (u ^ 0x80000000u)) >> 20;
                const unsigned long long zmask = __ballot(b == 0x800u);
                if (b == 0x800u) {
                    if (lane == (__ffsll(zmask) - 1)) atomicAdd(&g_hist[0x800u], (uint32_t) __popcll(zmask));
                } else {
                    atomicAdd(&g_hist[b], 1u);
                }
            }
        }
    }
}

// 22c. Multi-block parallel 2-level 12-bit histogram DSA Top-K (saturates all 60 CUs at 90k+ ctx!)
//      Scratch layout in g_buf (uint32_t[8196], inside K.attn_out):
//      [0..4095] = hist1, [4096..8191] = hist2, [8192] = cut1, [8193] = rem1, [8194] = cut2, [8195] = s_out
__global__ __launch_bounds__(256, 4) void k_nc_dec_zero_u32(uint32_t * __restrict__ dst, int n) {
    const int i = (int) blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = 0u;
}

static constexpr int NC_MQA_SPLITK = 15;
static constexpr float NC_LOG2E = 1.4426950408889634f;

// 22f. Sequence-Parallel KV Decode/MTP: All-Gather Q[T][4][256] -> sp_q[T][16][256] across 4 GPUs w/ 2-hop P2P barrier!
//      Grid: <<<1, 256>>>
__global__ __launch_bounds__(256) void k_nc_sp_q_ag_dec(
        const float * __restrict__ Q_loc,   // [T][4][256]
        float * __restrict__ dst0,          // [T][16][256] on card 0
        float * __restrict__ dst1,          // [T][16][256] on card 1
        float * __restrict__ dst2,          // [T][16][256] on card 2
        float * __restrict__ dst3,          // [T][16][256] on card 3
        uint32_t * __restrict__ my_f0, uint32_t * __restrict__ my_f1,
        uint32_t * __restrict__ p1_f0, uint32_t * __restrict__ p2_f1,
        const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int rank, int T) {
    const int tid = threadIdx.x;
    const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
    const int tot4 = T * 4 * 64;
    for (int i = tid; i < tot4; i += 256) {
        const int t = i >> 8;
        const int hl = (i >> 6) & 3;
        const int c4 = i & 63;
        const float4 v = ((const float4 *) (Q_loc + (size_t) (t * 4 + hl) * 256))[c4];
        const size_t off = (size_t) (t * 16 + rank * 4 + hl) * 64 + c4;
        ((float4 *) dst0)[off] = v;
        ((float4 *) dst1)[off] = v;
        ((float4 *) dst2)[off] = v;
        ((float4 *) dst3)[off] = v;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(0);
        __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}

// 22g. Sequence-Parallel KV Decode/MTP: Reduce 15 split-K partials -> PUSH (PCIe write, 0 remote reads!) (gm, gl, O[256]) to owning card `h>>2`'s sp_oml[rank][T][4][258]
//      Grid: <<<dim3(16, T), 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_sp_splitk_red_oml_dec(
        const float * __restrict__ part,    // [T][16][15][258]
        float * __restrict__ dst0,          // [4][T][4][258] on card 0 (uncached!)
        float * __restrict__ dst1,          // [4][T][4][258] on card 1 (uncached!)
        float * __restrict__ dst2,          // [4][T][4][258] on card 2 (uncached!)
        float * __restrict__ dst3,          // [4][T][4][258] on card 3 (uncached!)
        int rank, int T) {
    __shared__ float s_w[NC_MQA_SPLITK], s_gm, s_gl;
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const float * ph = part + (size_t) (t * 16 + h) * NC_MQA_SPLITK * 258;
    if (tid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int s = 0; s < NC_MQA_SPLITK; ++s) { const float m = ph[s * 258]; if (m > gm) gm = m; }
        float gl = 0.0f;
        #pragma unroll
        for (int s = 0; s < NC_MQA_SPLITK; ++s) {
            const float l = ph[s * 258 + 1];
            const float w = (l > 0.0f) ? exp2f(ph[s * 258] - gm) : 0.0f;
            s_w[s] = w;
            gl += l * w;
        }
        s_gm = gm; s_gl = gl;
    }
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < NC_MQA_SPLITK; ++s) acc += ph[s * 258 + 2 + tid] * s_w[s];
    const int owner = h >> 2;
    float * dbase = (owner == 0) ? dst0 : (owner == 1) ? dst1 : (owner == 2) ? dst2 : dst3;
    float * dst = dbase + (size_t) ((rank * T + t) * 4 + (h & 3)) * 258;
    if (tid == 0) { dst[0] = s_gm; dst[1] = s_gl; }
    dst[2 + tid] = acc;
}

// 22h. Sequence-Parallel KV Decode/MTP: 2-hop P2P barrier + 100% LOCAL exact online-softmax merge across 4 ranks + Q8 quant -> aq_att/as_att!
//      Grid: <<<1, 256>>>
__global__ __launch_bounds__(256) void k_nc_sp_mqa_merge_q8_dec(
        const float * __restrict__ sp_oml,  // local [4][T][4][258] (uncached!)
        int8_t * __restrict__ aq_att,       // [T][4*256]
        float * __restrict__ as_att,        // [T][4*8]
        uint32_t * __restrict__ my_f0, uint32_t * __restrict__ my_f1,
        uint32_t * __restrict__ p1_f0, uint32_t * __restrict__ p2_f1,
        const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int T) {
    const int tid = threadIdx.x;
    const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(0);
        __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int hl = 0; hl < 4; ++hl) {
            const float * p0 = sp_oml + (size_t) ((0 * T + t) * 4 + hl) * 258;
            const float * p1 = sp_oml + (size_t) ((1 * T + t) * 4 + hl) * 258;
            const float * p2 = sp_oml + (size_t) ((2 * T + t) * 4 + hl) * 258;
            const float * p3 = sp_oml + (size_t) ((3 * T + t) * 4 + hl) * 258;
            const float m0 = p0[0], l0 = p0[1];
            const float m1 = p1[0], l1 = p1[1];
            const float m2 = p2[0], l2 = p2[1];
            const float m3 = p3[0], l3 = p3[1];
            const float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
            const float w0 = (l0 > 0.0f) ? exp2f(m0 - gm) : 0.0f;
            const float w1 = (l1 > 0.0f) ? exp2f(m1 - gm) : 0.0f;
            const float w2 = (l2 > 0.0f) ? exp2f(m2 - gm) : 0.0f;
            const float w3 = (l3 > 0.0f) ? exp2f(m3 - gm) : 0.0f;
            const float gl = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            const float val = (p0[2 + tid] * w0 + p1[2 + tid] * w1 + p2[2 + tid] * w2 + p3[2 + tid] * w3) * inv_l;
            const float am = nc_amax32(fabsf(val));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv = __float2int_rn(val * id);
            const int idx = (t * 4 + hl) * 256 + tid;
            aq_att[idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if ((tid & 31) == 0) as_att[idx >> 5] = d;
        }
    }
}

} // namespace nc
