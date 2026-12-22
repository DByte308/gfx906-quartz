// NemoChonk (Mistral 5 Nano 95B-A7B) Coarse Fused Zero-Spill TP4 Decode Kernels for gfx906 (MI50).
// Every kernel is specialized for 0 VGPR/SGPR spills, 4-8 waves/SIMD, 750-835 GB/s HBM2 bandwidth,
// and captured into a single HIP Graph with overlapped ar_r || shexp_dn!
#pragma once

#include "nc_kernels.h"

namespace nc {

// Fast native FP16 P2P pack/unpack helpers (hardware v_cvt_pkrtz_f16_f32 / v_cvt_f32_f16)
__device__ __forceinline__ uint4 nc_dg_pack8_f16(const float4 a, const float4 b) {
    __half2 h0 = __floats2half2_rn(a.x, a.y);
    __half2 h1 = __floats2half2_rn(a.z, a.w);
    __half2 h2 = __floats2half2_rn(b.x, b.y);
    __half2 h3 = __floats2half2_rn(b.z, b.w);
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2),
                      *reinterpret_cast<const uint32_t *>(&h3));
}

__device__ __forceinline__ void nc_dg_add8_f16(float4 & a, float4 & b, const uint4 u) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
    a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
    b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
}

// 1. Fast c^1/c^3 FP16 P2P All-Reduce + HC write + fused next HC read(s) + RMSNorm + Q8 pre-quant (0 spills!)
//    Grid: <<<1, 384>>> (1 single iteration for all 384 uint4s = 3,072 floats!)
__global__ __launch_bounds__(384, 2) void k_nc_dec_p2p_ar_hc_write(
        float * __restrict__ upd,
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_w,
        const uint16_t * __restrict__ my_in0,
        const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,
        const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0,
        uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1,
        uint32_t * __restrict__ p2_f1,
        int D,
        const uint32_t * __restrict__ base_d,
        uint32_t seq_off,
        const float * __restrict__ next_hc_w0,
        const float * __restrict__ next_norm_w0,
        float * __restrict__ next_out0,
        const float * __restrict__ next_hc_w1,
        const float * __restrict__ next_norm_w1,
        float * __restrict__ next_out1,
        float rms_eps,
        int8_t * __restrict__ aq0 = nullptr,
        float * __restrict__ as0 = nullptr,
        int8_t * __restrict__ aq1 = nullptr,
        float * __restrict__ as1 = nullptr) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
    const int n8 = D >> 3;
    float4 * b4 = (float4 *) upd;
    const uint4 * mi0 = (const uint4 *) my_in0;
    const uint4 * mi1 = (const uint4 *) my_in1;
    uint4 * p1 = (uint4 *) p1_in0;
    uint4 * p2 = (uint4 *) p2_in1;

    float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
    if (tid < n8) {
        a0 = b4[tid * 2 + 0]; a1 = b4[tid * 2 + 1];
        p1[tid] = nc_pack8_bf16(a0, a1);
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

    if (tid < n8) {
        nc_add8_bf16(a0, a1, mi0[tid]);
        p2[tid] = nc_pack8_bf16(a0, a1);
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
    float4 * s0 = (float4 *) (streams + (size_t) 0 * D);
    float4 * s1 = (float4 *) (streams + (size_t) 1 * D);
    float4 * s2 = (float4 *) (streams + (size_t) 2 * D);
    const float fw0 = next_hc_w0 ? next_hc_w0[0] : 0.0f;
    const float fw1 = next_hc_w0 ? next_hc_w0[1] : 0.0f;
    const float fw2 = next_hc_w0 ? next_hc_w0[2] : 0.0f;
    const float gw0 = next_hc_w1 ? next_hc_w1[0] : 0.0f;
    const float gw1 = next_hc_w1 ? next_hc_w1[1] : 0.0f;
    const float gw2 = next_hc_w1 ? next_hc_w1[2] : 0.0f;
    float4 * o0 = (float4 *) next_out0;
    float4 * o1 = (float4 *) next_out1;

    float4 v0a = make_float4(0,0,0,0), v0b = make_float4(0,0,0,0);
    float4 v1a = make_float4(0,0,0,0), v1b = make_float4(0,0,0,0);
    float ss0 = 0.0f, ss1 = 0.0f;
    if (tid < n8) {
        nc_add8_bf16(a0, a1, mi1[tid]);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d4 = tid * 2 + j;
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
                if (j == 0) v0a = v0; else v0b = v0;
                ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
            }
            if (next_hc_w1) {
                const float4 v1 = make_float4(gw0*y0.x + gw1*y1.x + gw2*y2.x, gw0*y0.y + gw1*y1.y + gw2*y2.y,
                                              gw0*y0.z + gw1*y1.z + gw2*y2.z, gw0*y0.w + gw1*y1.w + gw2*y2.w);
                if (j == 0) v1a = v1; else v1b = v1;
                ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
            }
        }
    }
    __shared__ float sm0[6], sm1[6];
    if (next_hc_w0) {
        ss0 = nc_wsum64(ss0);
        if (next_hc_w1) ss1 = nc_wsum64(ss1);
        if (lane == 0) { sm0[wave] = ss0; sm1[wave] = ss1; }
        __syncthreads();
        const float inv0 = rsqrtf((sm0[0] + sm0[1] + sm0[2] + sm0[3] + sm0[4] + sm0[5]) / (float) D + rms_eps);
        const float inv1 = next_hc_w1 ? rsqrtf((sm1[0] + sm1[1] + sm1[2] + sm1[3] + sm1[4] + sm1[5]) / (float) D + rms_eps) : 0.0f;
        const float4 * nw0 = (const float4 *) next_norm_w0;
        const float4 * nw1 = (const float4 *) next_norm_w1;
        auto q8_pack4 = [](float4 v, float id) -> uint32_t {
            int i0 = __float2int_rn(v.x * id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
            int i1 = __float2int_rn(v.y * id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
            int i2 = __float2int_rn(v.z * id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
            int i3 = __float2int_rn(v.w * id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
            return ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                   (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
        };
        if (tid < n8) {
            const float4 wa0 = nw0[tid * 2 + 0], wa1 = nw0[tid * 2 + 1];
            v0a = make_float4(v0a.x*inv0*wa0.x, v0a.y*inv0*wa0.y, v0a.z*inv0*wa0.z, v0a.w*inv0*wa0.w);
            v0b = make_float4(v0b.x*inv0*wa1.x, v0b.y*inv0*wa1.y, v0b.z*inv0*wa1.z, v0b.w*inv0*wa1.w);
            if (o0) { o0[tid * 2 + 0] = v0a; o0[tid * 2 + 1] = v0b; }
            if (aq0) {
                float am = fmaxf(fmaxf(fmaxf(fabsf(v0a.x), fabsf(v0a.y)), fmaxf(fabsf(v0a.z), fabsf(v0a.w))),
                                 fmaxf(fmaxf(fabsf(v0b.x), fabsf(v0b.y)), fmaxf(fabsf(v0b.z), fabsf(v0b.w))));
                am = fmaxf(am, __shfl_xor(am, 1, 64));
                am = fmaxf(am, __shfl_xor(am, 2, 64));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                ((uint2 *) aq0)[tid] = make_uint2(q8_pack4(v0a, id), q8_pack4(v0b, id));
                if ((tid & 3) == 0) as0[tid >> 2] = d;
            }
            if (next_hc_w1) {
                const float4 wb0 = nw1[tid * 2 + 0], wb1 = nw1[tid * 2 + 1];
                v1a = make_float4(v1a.x*inv1*wb0.x, v1a.y*inv1*wb0.y, v1a.z*inv1*wb0.z, v1a.w*inv1*wb0.w);
                v1b = make_float4(v1b.x*inv1*wb1.x, v1b.y*inv1*wb1.y, v1b.z*inv1*wb1.z, v1b.w*inv1*wb1.w);
                if (o1) { o1[tid * 2 + 0] = v1a; o1[tid * 2 + 1] = v1b; }
                if (aq1) {
                    float am = fmaxf(fmaxf(fmaxf(fabsf(v1a.x), fabsf(v1a.y)), fmaxf(fabsf(v1a.z), fabsf(v1a.w))),
                                     fmaxf(fmaxf(fabsf(v1b.x), fabsf(v1b.y)), fmaxf(fabsf(v1b.z), fabsf(v1b.w))));
                    am = fmaxf(am, __shfl_xor(am, 1, 64));
                    am = fmaxf(am, __shfl_xor(am, 2, 64));
                    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                    ((uint2 *) aq1)[tid] = make_uint2(q8_pack4(v1a, id), q8_pack4(v1b, id));
                    if ((tid & 3) == 0) as1[tid >> 2] = d;
                }
            }
        }
    }
}

// 2. Fast c^1/c^3 FP16 P2P All-Reduce + RMSNorm for MoE routed[768] -> latent[768] (runs on st_ar overlapped with shexp_dn!)
//    Grid: <<<1, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_dec_p2p_ar_rmsnorm(
        const float * __restrict__ routed,
        const float * __restrict__ norm_w,
        float * __restrict__ out,
        const uint16_t * __restrict__ my_in0,
        const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,
        const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0,
        uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1,
        uint32_t * __restrict__ p2_f1,
        int n,
        float rms_eps,
        const uint32_t * __restrict__ base_d,
        uint32_t seq_off,
        int8_t * __restrict__ aq_out = nullptr,
        float * __restrict__ as_out = nullptr) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
    const int n8 = n >> 3; // 96 < 256 -> single iteration!
    const float4 * b4 = (const float4 *) routed;
    const uint4 * mi0 = (const uint4 *) my_in0;
    const uint4 * mi1 = (const uint4 *) my_in1;
    uint4 * p1 = (uint4 *) p1_in0;
    uint4 * p2 = (uint4 *) p2_in1;

    float4 r0 = make_float4(0,0,0,0), r1 = make_float4(0,0,0,0);
    if (tid < n8) {
        r0 = b4[tid * 2 + 0]; r1 = b4[tid * 2 + 1];
        p1[tid] = nc_pack8_bf16(r0, r1);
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

    if (tid < n8) {
        nc_add8_bf16(r0, r1, mi0[tid]);
        p2[tid] = nc_pack8_bf16(r0, r1);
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

    float ss = 0.0f;
    if (tid < n8) {
        nc_add8_bf16(r0, r1, mi1[tid]);
        ss = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w
           + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;
    }
    ss = nc_wsum64(ss);
    __shared__ float sm[4];
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float) n + rms_eps);
    if (tid < n8) {
        const float4 * nw4 = (const float4 *) norm_w;
        float4 * o4 = (float4 *) out;
        const float4 w0 = nw4[tid * 2 + 0], w1 = nw4[tid * 2 + 1];
        const float4 y0 = make_float4(r0.x*inv*w0.x, r0.y*inv*w0.y, r0.z*inv*w0.z, r0.w*inv*w0.w);
        const float4 y1 = make_float4(r1.x*inv*w1.x, r1.y*inv*w1.y, r1.z*inv*w1.z, r1.w*inv*w1.w);
        o4[tid * 2 + 0] = y0;
        o4[tid * 2 + 1] = y1;
        if (aq_out) {
            float am = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                             fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64));
            am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            auto q8p = [](float4 v, float sc) -> uint32_t {
                int i0 = __float2int_rn(v.x * sc); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
                int i1 = __float2int_rn(v.y * sc); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
                int i2 = __float2int_rn(v.z * sc); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
                int i3 = __float2int_rn(v.w * sc); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
                return ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                       (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
            };
            ((uint2 *) aq_out)[tid] = make_uint2(q8p(y0, id), q8p(y1, id));
            if ((tid & 3) == 0) as_out[tid >> 2] = d;
        }
    }
}

// Shared helper: 2-row-at-a-time fdot2 FP16 dot from LDS __half[K] (hits 800-835 GB/s, 0 spills!)
__device__ __forceinline__ void nc_dg_dot2_f16_lds(
        const uint4 * __restrict__ a4, const uint16_t * __restrict__ W, int r0, int r1, int N, int K, int lane,
        float & s0, float & s1) {
    const int k8 = K >> 3;
    const uint4 * w0 = (const uint4 *) (W + (size_t) r0 * K);
    const uint4 * w1 = (const uint4 *) (W + (size_t) (r1 < N ? r1 : r0) * K);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll 4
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

// 3. Generic 0-spill FP16 GEMV with LDS __half[K] (K <= 3072, 16 rows/block = 4 rows/wave, 800+ GB/s!)
//    Grid: <<<(N + 15) / 16, 256>>>
template <bool ACC = false, bool ACT = false>
__global__ __launch_bounds__(256, 4) void k_nc_dec_gemv_f16_lds(
        const float * __restrict__ A,
        const uint16_t * __restrict__ W,
        float * __restrict__ dst,
        int K, int N) {
    __shared__ __half sA[3072];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int k4 = K >> 2;
    const float4 * a4f = (const float4 *) A;
    __half2 * s2 = (__half2 *) sA;
    for (int d = tid; d < k4; d += 256) {
        const float4 v = a4f[d];
        s2[d * 2 + 0] = __floats2half2_rn(v.x, v.y);
        s2[d * 2 + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    const uint4 * a4 = (const uint4 *) sA;
    const int base_r = blockIdx.x * 16 + wave * 4;
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        const int r0 = base_r + j, r1 = r0 + 1;
        if (r0 >= N) break;
        float s0, s1;
        nc_dg_dot2_f16_lds(a4, W, r0, r1, N, K, lane, s0, s1);
        if (lane == 0) {
            if constexpr (ACT) {
                s0 = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
                s1 = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
            }
            if constexpr (ACC) {
                dst[r0] += s0;
                if (r1 < N) dst[r1] += s1;
            } else {
                dst[r0] = s0;
                if (r1 < N) dst[r1] = s1;
            }
        }
    }
}

// 4. Small-K (K <= 512) 0-spill FP16 GEMV with LDS __half[K] and 32-lane sub-waves (8 rows/block, high occupancy!)
//    Grid: <<<(N + 7) / 8, 256>>>
template <bool ACC = false>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gemv_f16_k32(
        const float * __restrict__ A,
        const uint16_t * __restrict__ W,
        float * __restrict__ dst,
        int K, int N) {
    __shared__ __half sA[512];
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int k4 = K >> 2;
    const float4 * a4f = (const float4 *) A;
    __half2 * s2 = (__half2 *) sA;
    for (int d = tid; d < k4; d += 256) {
        const float4 v = a4f[d];
        s2[d * 2 + 0] = __floats2half2_rn(v.x, v.y);
        s2[d * 2 + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    const int r = blockIdx.x * 8 + sub;
    if (r >= N) return;
    const int k8 = K >> 3;
    const uint4 * a4 = (const uint4 *) sA;
    const uint4 * w4 = (const uint4 *) (W + (size_t) r * K);
    float sum = 0.0f;
    #pragma unroll 2
    for (int i = lane32; i < k8; i += 32)
        sum = nc_fdot2_u4_h(a4[i], w4[i], sum);
    sum = nc_wsum32(sum);
    if (lane32 == 0) {
        if constexpr (ACC) dst[r] += sum;
        else               dst[r]  = sum;
    }
}

// 5. Fused GDP input projection using packed w_qkvgab (4,632 x 3,072 FP16, 16 rows/block, 0 spills, 830 GB/s!)
//    Grid: <<<(n_raw + 15) / 16, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_dec_gdp_in_f16(
        const float * __restrict__ cur,
        const uint16_t * __restrict__ w_qkvgab,
        int D,
        float * __restrict__ q_buf, int nq,
        float * __restrict__ k_buf, int nk,
        float * __restrict__ v_buf, int nv,
        float * __restrict__ g_buf, int ng,
        float * __restrict__ ssm_g, int n_alpha,
        float * __restrict__ ssm_b, int n_beta) {
    __shared__ __half sA[3072];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int k4 = D >> 2;
    const float4 * a4f = (const float4 *) cur;
    __half2 * s2 = (__half2 *) sA;
    for (int d = tid; d < k4; d += 256) {
        const float4 v = a4f[d];
        s2[d * 2 + 0] = __floats2half2_rn(v.x, v.y);
        s2[d * 2 + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    const int n_raw = nq + nk + nv + ng + n_alpha + n_beta;
    const uint4 * a4 = (const uint4 *) sA;
    const int base_r = blockIdx.x * 16 + wave * 4;
    auto store = [&](int r, float val) {
        int o = r;
        if (o < nq) { q_buf[o] = val; return; } o -= nq;
        if (o < nk) { k_buf[o] = val; return; } o -= nk;
        if (o < nv) { v_buf[o] = val; return; } o -= nv;
        if (o < ng) { g_buf[o] = val; return; } o -= ng;
        if (o < n_alpha) { ssm_g[o] = val; return; } o -= n_alpha;
        if (o < n_beta)  { ssm_b[o] = val; return; }
    };
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        const int r0 = base_r + j, r1 = r0 + 1;
        if (r0 >= n_raw) break;
        float s0, s1;
        nc_dg_dot2_f16_lds(a4, w_qkvgab, r0, r1, n_raw, D, lane, s0, s1);
        if (lane == 0) {
            store(r0, s0);
            if (r1 < n_raw) store(r1, s1);
        }
    }
}

// 6. Per-head GDP conv1d + SiLU + gates + L2-norm of Q & K (6 blocks x 256 threads, 0 spills!)
//    Grid: <<<h_ssm_loc, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_dec_gdp_conv_l2(
        const float * __restrict__ q_buf,
        const float * __restrict__ k_buf,
        const float * __restrict__ v_buf,
        const float * __restrict__ ssm_conv1d,
        float * __restrict__ conv_hist,
        const float * __restrict__ ssm_dt_b,
        const float * __restrict__ ssm_a,
        float * __restrict__ conv_out,
        float * __restrict__ ssm_g,
        float * __restrict__ ssm_b,
        int h_loc,
        float ssm_decay_min) {
    __shared__ float sq[128], sk[3][128];
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int d_q = h_loc * 128, d_k = 3 * h_loc * 128;
    const int conv_c = d_q + d_k + 3 * h_loc * 64;
    auto conv_ch = [&](int ch, float x) -> float {
        const float w0 = ssm_conv1d[ch * 4 + 0], w1 = ssm_conv1d[ch * 4 + 1];
        const float w2 = ssm_conv1d[ch * 4 + 2], w3 = ssm_conv1d[ch * 4 + 3];
        const float h0 = conv_hist[0 * conv_c + ch];
        const float h1 = conv_hist[1 * conv_c + ch];
        const float h2 = conv_hist[2 * conv_c + ch];
        conv_hist[0 * conv_c + ch] = h1;
        conv_hist[1 * conv_c + ch] = h2;
        conv_hist[2 * conv_c + ch] = x;
        return nc_silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
    };
    if (tid < 128) {
        const int ch = h * 128 + tid;
        sq[tid] = conv_ch(ch, q_buf[ch]);
    }
    for (int j = tid; j < 384; j += 256) {
        const int u = j >> 7, i = j & 127;
        const int off = (u * h_loc + h) * 128 + i;
        sk[u][i] = conv_ch(d_q + off, k_buf[off]);
    }
    if (tid < 192) {
        const int u = tid >> 6, i = tid & 63;
        const int off = (u * h_loc + h) * 64 + i;
        conv_out[d_q + d_k + off] = conv_ch(d_q + d_k + off, v_buf[off]);
    }
    if (tid == 0) {
        float g = nc_softplus(ssm_g[h] + ssm_dt_b[h]) * ssm_a[h];
        if (ssm_decay_min < 0.0f) g = fmaxf(ssm_decay_min, fminf(0.0f, g));
        ssm_g[h] = __expf(g);
    } else if (tid <= 3) {
        const int u = tid - 1;
        ssm_b[u * h_loc + h] = nc_sigmoid(ssm_b[u * h_loc + h]);
    }
    __syncthreads();
    if (wave == 0) {
        const float q0 = sq[lane], q1 = sq[lane + 64];
        const float qn = rsqrtf(nc_wsum64(q0 * q0 + q1 * q1) + 1e-6f) * rsqrtf(128.0f);
        conv_out[h * 128 + lane]      = q0 * qn;
        conv_out[h * 128 + lane + 64] = q1 * qn;
    } else {
        const int u = wave - 1;
        const float k0 = sk[u][lane], k1 = sk[u][lane + 64];
        const float kn = rsqrtf(nc_wsum64(k0 * k0 + k1 * k1) + 1e-6f);
        const int off = d_q + (u * h_loc + h) * 128;
        conv_out[off + lane]      = k0 * kn;
        conv_out[off + lane + 64] = k1 * kn;
    }
}

// 7. 192-block (32 blocks/head x 6 heads, 2 V-cols/block), 1-wave ZERO-__syncthreads() GDP r=3 state scan!
//    Writes raw ov to attn_out (out_norm + silu(g) is fused into k_nc_dec_gdp_wo_f16!).
//    Grid: <<<h_ssm_loc * 32, 64>>>
__global__ __launch_bounds__(64, 10) void k_nc_dec_gdp_scan192(
        const float * __restrict__ conv_out,
        const float * __restrict__ ssm_g,
        const float * __restrict__ ssm_b,
        float * __restrict__ ssm_st,
        float * __restrict__ attn_out,
        int h_loc) {
    const int bid = blockIdx.x, lane = threadIdx.x;
    const int h = bid >> 5;
    const int vb = bid & 31;
    const int rg = lane >> 1;
    const int vc = lane & 1;
    const int v_col = vb * 2 + vc;
    const int r0 = rg * 4;
    const int d_q = h_loc * 128, d_k = 3 * h_loc * 128;
    float * S = ssm_st + (size_t) h * 128 * 64;
    const float dec = ssm_g[h];
    float s0 = S[(r0 + 0) * 64 + v_col] * dec;
    float s1 = S[(r0 + 1) * 64 + v_col] * dec;
    float s2 = S[(r0 + 2) * 64 + v_col] * dec;
    float s3 = S[(r0 + 3) * 64 + v_col] * dec;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const float4 ku = *(const float4 *) (conv_out + d_q + (u * h_loc + h) * 128 + r0);
        const float v_u = conv_out[d_q + d_k + (u * h_loc + h) * 64 + v_col];
        const float beta_u = ssm_b[u * h_loc + h];
        float kv = s0 * ku.x + s1 * ku.y + s2 * ku.z + s3 * ku.w;
        kv += __shfl_xor(kv, 2, 64); kv += __shfl_xor(kv, 4, 64);
        kv += __shfl_xor(kv, 8, 64); kv += __shfl_xor(kv, 16, 64); kv += __shfl_xor(kv, 32, 64);
        const float delta = (v_u - kv) * beta_u;
        s0 = __builtin_fmaf(ku.x, delta, s0); s1 = __builtin_fmaf(ku.y, delta, s1);
        s2 = __builtin_fmaf(ku.z, delta, s2); s3 = __builtin_fmaf(ku.w, delta, s3);
    }
    S[(r0 + 0) * 64 + v_col] = s0; S[(r0 + 1) * 64 + v_col] = s1;
    S[(r0 + 2) * 64 + v_col] = s2; S[(r0 + 3) * 64 + v_col] = s3;
    const float4 qh = *(const float4 *) (conv_out + h * 128 + r0);
    float ov = s0 * qh.x + s1 * qh.y + s2 * qh.z + s3 * qh.w;
    ov += __shfl_xor(ov, 2, 64); ov += __shfl_xor(ov, 4, 64);
    ov += __shfl_xor(ov, 8, 64); ov += __shfl_xor(ov, 16, 64); ov += __shfl_xor(ov, 32, 64);
    if (rg == 0) attn_out[h * 64 + v_col] = ov;
}

// 7b. FUSED 6-block GDP conv1d + L2-norm + 100%-coalesced r=3 state scan + RMSNorm*silu(g)*ssm_norm + Q8 quant!
//     Eliminates conv_out HBM traffic, k_nc_dec_gdp_scan192 launch, and gdp_wo norm/quant (36 fewer graph nodes!)
//     Grid: <<<h_ssm_loc, 512>>>
__global__ __launch_bounds__(512, 2) void k_nc_dec_gdp_conv_scan6(
        const float * __restrict__ q_buf,
        const float * __restrict__ k_buf,
        const float * __restrict__ v_buf,
        const float * __restrict__ g_buf,
        const float * __restrict__ ssm_conv1d,
        float * __restrict__ conv_hist,
        const float * __restrict__ ssm_dt_b,
        const float * __restrict__ ssm_a,
        const float * __restrict__ ssm_norm,
        const float * __restrict__ ssm_g_in,
        const float * __restrict__ ssm_b_in,
        float * __restrict__ ssm_st,
        int8_t * __restrict__ aq_att,
        float * __restrict__ as_att,
        int h_loc, float ssm_decay_min, float rms_eps) {
    __shared__ float sq[128], sk[3][128], sv[3][64], s_red[2][8][64];
    __shared__ float s_dec, s_beta[3];
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int d_q = h_loc * 128, d_k = 3 * h_loc * 128;
    const int conv_c = d_q + d_k + 3 * h_loc * 64;
    auto conv_ch = [&](int ch, float x) -> float {
        const float w0 = ssm_conv1d[ch * 4 + 0], w1 = ssm_conv1d[ch * 4 + 1];
        const float w2 = ssm_conv1d[ch * 4 + 2], w3 = ssm_conv1d[ch * 4 + 3];
        const float h0 = conv_hist[0 * conv_c + ch];
        const float h1 = conv_hist[1 * conv_c + ch];
        const float h2 = conv_hist[2 * conv_c + ch];
        conv_hist[0 * conv_c + ch] = h1;
        conv_hist[1 * conv_c + ch] = h2;
        conv_hist[2 * conv_c + ch] = x;
        return nc_silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
    };
    if (tid < 128) {
        const int ch = h * 128 + tid;
        sq[tid] = conv_ch(ch, q_buf[ch]);
    }
    if (tid < 384) {
        const int u = tid >> 7, i = tid & 127;
        const int off = (u * h_loc + h) * 128 + i;
        sk[u][i] = conv_ch(d_q + off, k_buf[off]);
    }
    if (tid < 192) {
        const int u = tid >> 6, i = tid & 63;
        const int off = (u * h_loc + h) * 64 + i;
        sv[u][i] = conv_ch(d_q + d_k + off, v_buf[off]);
    }
    if (tid == 0) {
        float g = nc_softplus(ssm_g_in[h] + ssm_dt_b[h]) * ssm_a[h];
        if (ssm_decay_min < 0.0f) g = fmaxf(ssm_decay_min, fminf(0.0f, g));
        s_dec = __expf(g);
    } else if (tid <= 3) {
        const int u = tid - 1;
        s_beta[u] = nc_sigmoid(ssm_b_in[u * h_loc + h]);
    }
    __syncthreads();
    if (wave == 0) {
        const float q0 = sq[lane], q1 = sq[lane + 64];
        const float qn = rsqrtf(nc_wsum64(q0 * q0 + q1 * q1) + 1e-6f) * rsqrtf(128.0f);
        sq[lane] = q0 * qn; sq[lane + 64] = q1 * qn;
    } else if (wave < 4) {
        const int u = wave - 1;
        const float k0 = sk[u][lane], k1 = sk[u][lane + 64];
        const float kn = rsqrtf(nc_wsum64(k0 * k0 + k1 * k1) + 1e-6f);
        sk[u][lane] = k0 * kn; sk[u][lane + 64] = k1 * kn;
    }
    __syncthreads();

    // 100%-coalesced state scan: lane = v_col (0..63), wave = 16 rows (wave*16 .. wave*16+15)
    float * S = ssm_st + (size_t) h * 128 * 64;
    const float dec = s_dec;
    const int r_base = wave * 16;
    float sr[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) sr[j] = S[(r_base + j) * 64 + lane] * dec;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        float part = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) part = __builtin_fmaf(sr[j], sk[u][r_base + j], part);
        s_red[u & 1][wave][lane] = part;
        __syncthreads();
        float kv = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) kv += s_red[u & 1][w][lane];
        const float delta = (sv[u][lane] - kv) * s_beta[u];
        #pragma unroll
        for (int j = 0; j < 16; ++j) sr[j] = __builtin_fmaf(sk[u][r_base + j], delta, sr[j]);
    }
    float opart = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        S[(r_base + j) * 64 + lane] = sr[j];
        opart = __builtin_fmaf(sr[j], sq[r_base + j], opart);
    }
    s_red[1][wave][lane] = opart;
    __syncthreads();
    if (wave == 0) {
        float ov = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ov += s_red[1][w][lane];
        const int idx = h * 64 + lane;
        const float v = ov * nc_silu(g_buf[idx]);
        const float inv = rsqrtf(nc_wsum64(v * v) * (1.0f / 64.0f) + rms_eps);
        const float y = v * inv * ssm_norm[idx];
        const float amax = nc_amax32(fabsf(y));
        const float d = amax / 127.0f, id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(y * id);
        aq_att[idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
        if ((lane & 31) == 0) as_att[idx >> 5] = d;
    }
}

// 8. Fused GDP per-head RMSNorm * silu(g) -> LDS __half[384] + wo FP16 GEMV (3072 x 384, 0 spills!)
//    Grid: <<<D / 8, 256>>>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gdp_wo_f16(
        const float * __restrict__ attn_out,
        const float * __restrict__ g_buf,
        const float * __restrict__ ssm_norm,
        const uint16_t * __restrict__ wo,
        float * __restrict__ upd,
        int h_loc, int D, float rms_eps) {
    __shared__ __half sA[512];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    // Compute per-head 64-dim RMSNorm(attn_out * silu(g)) * ssm_norm[h*64+lane] into sA[h_loc * 64]
    for (int h = wave; h < h_loc; h += 4) {
        const int idx = h * 64 + lane;
        const float v = attn_out[idx] * nc_silu(g_buf[idx]);
        const float inv = rsqrtf(nc_wsum64(v * v) * (1.0f / 64.0f) + rms_eps);
        sA[idx] = __float2half_rn(v * inv * ssm_norm[idx]);
    }
    __syncthreads();
    const int sub = tid >> 5, lane32 = tid & 31;
    const int r = blockIdx.x * 8 + sub;
    if (r >= D) return;
    const int K = h_loc * 64;
    const int k8 = K >> 3;
    const uint4 * a4 = (const uint4 *) sA;
    const uint4 * w4 = (const uint4 *) (wo + (size_t) r * K);
    float sum = 0.0f;
    #pragma unroll 2
    for (int i = lane32; i < k8; i += 32)
        sum = nc_fdot2_u4_h(a4[i], w4[i], sum);
    sum = nc_wsum32(sum);
    if (lane32 == 0) upd[r] = sum;
}

// 9. Fused Attention input projection (wq + wk + wv + idx_k + idx_proj) for the 4 attention layers (0 spills!)
//    Grid: <<<(nq + nk + nv + n_ik + n_ip + 15) / 16, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_dec_att_qkv_f16(
        const float * __restrict__ cur, int D,
        const uint16_t * __restrict__ wq, float * __restrict__ q_buf, int nq,
        const uint16_t * __restrict__ wk, float * __restrict__ k_buf, int nk,
        const uint16_t * __restrict__ wv, float * __restrict__ v_buf, int nv,
        const uint16_t * __restrict__ w_ik, float * __restrict__ idx_k, int n_ik,
        const uint16_t * __restrict__ w_ip, float * __restrict__ idx_w, int n_ip,
        float idx_scale) {
    __shared__ __half sA[3072];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int k4 = D >> 2;
    const float4 * a4f = (const float4 *) cur;
    __half2 * s2 = (__half2 *) sA;
    for (int d = tid; d < k4; d += 256) {
        const float4 v = a4f[d];
        s2[d * 2 + 0] = __floats2half2_rn(v.x, v.y);
        s2[d * 2 + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    const uint4 * a4 = (const uint4 *) sA;
    const int n_tot = nq + nk + nv + n_ik + n_ip;
    const int base_r = blockIdx.x * 16 + wave * 4;
    auto select = [&](int r, const uint16_t *& W, float *& dst, int & lr, float & sc) {
        int o = r;
        if (o < nq) { W = wq; dst = q_buf; lr = o; sc = 1.0f; return; } o -= nq;
        if (o < nk) { W = wk; dst = k_buf; lr = o; sc = 1.0f; return; } o -= nk;
        if (o < nv) { W = wv; dst = v_buf; lr = o; sc = 1.0f; return; } o -= nv;
        if (o < n_ik) { W = w_ik; dst = idx_k; lr = o; sc = 1.0f; return; } o -= n_ik;
        W = w_ip; dst = idx_w; lr = o; sc = idx_scale;
    };
    const int k8 = D >> 3;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = base_r + j;
        if (r >= n_tot) break;
        const uint16_t * W; float * dst; int lr; float sc;
        select(r, W, dst, lr, sc);
        const uint4 * w4 = (const uint4 *) (W + (size_t) lr * D);
        float sum = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < k8; i += 64)
            sum = nc_fdot2_u4_h(a4[i], w4[i], sum);
        sum = nc_wsum64(sum);
        if (lane == 0) dst[lr] = sum * sc;
    }
}

// 10. Fused MoE Phase 1: Router (FP16) + ffn_latent_down (FP16) + ffn_up_shexp (FP16 + relu^2 clamp16)!
//     All three are K=3072 GEMVs (512 + 768 + 1024 = 2304 rows -> 144 blocks, 6 KB LDS, 0 spills, 830 GB/s!)
//     Grid: <<<(n_exp + moe_latent + fl + 15) / 16, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_dec_moe_p1_f16(
        const float * __restrict__ shortcut,
        const float * __restrict__ cur,
        const uint16_t * __restrict__ router_f16,
        const uint16_t * __restrict__ lat_dn_f16,
        const uint16_t * __restrict__ shexp_up_f16,
        float * __restrict__ router_lg,
        float * __restrict__ latent,
        float * __restrict__ ffn_mid,
        int D, int n_exp, int moe_latent, int fl) {
    __shared__ __half sA[3072];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int blk_row0 = blockIdx.x * 16;
    // n_exp (512) and moe_latent (768) are multiples of 16 -> every block cleanly belongs to one matrix!
    const bool is_shexp = (blk_row0 >= n_exp + moe_latent);
    const float4 * a4f = (const float4 *) (is_shexp ? cur : shortcut);
    const int k4 = D >> 2;
    __half2 * s2 = (__half2 *) sA;
    for (int d = tid; d < k4; d += 256) {
        const float4 v = a4f[d];
        s2[d * 2 + 0] = __floats2half2_rn(v.x, v.y);
        s2[d * 2 + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    const uint4 * a4 = (const uint4 *) sA;
    const uint16_t * W;
    float * dst;
    int lr0, N_loc;
    if (blk_row0 < n_exp) {
        W = router_f16; dst = router_lg; lr0 = blk_row0; N_loc = n_exp;
    } else if (blk_row0 < n_exp + moe_latent) {
        W = lat_dn_f16; dst = latent; lr0 = blk_row0 - n_exp; N_loc = moe_latent;
    } else {
        W = shexp_up_f16; dst = ffn_mid; lr0 = blk_row0 - n_exp - moe_latent; N_loc = fl;
    }
    const int base_r = lr0 + wave * 4;
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        const int r0 = base_r + j, r1 = r0 + 1;
        if (r0 >= N_loc) break;
        float s0, s1;
        nc_dg_dot2_f16_lds(a4, W, r0, r1, N_loc, D, lane, s0, s1);
        if (lane == 0) {
            if (is_shexp) {
                s0 = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
                s1 = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
            }
            dst[r0] = s0;
            if (r1 < N_loc) dst[r1] = s1;
        }
    }
}

// 11. Ultra-fast 32-bit packed register Top-10 Router (14-bit mantissa + 9-bit ~idx -> 1x u32 shuffle!)
//     + Latent Q8 + ffn_mid Q8 + Zero routed!
//     Grid: <<<1, 256>>>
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
__global__ __launch_bounds__(256, 8) void k_nc_dec_moe_router_quant(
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
        const float * __restrict__ ffn_mid = nullptr,
        int8_t * __restrict__ aq_sh = nullptr,
        float * __restrict__ as_sh = nullptr,
        int fl = 0) {
    __shared__ uint32_t s_pk[512];
    __shared__ float s_pr[512], s_topp[16];
    __shared__ int32_t s_topi[16];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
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
        if (ffn_mid && aq_sh) {
            const int nblk_f = fl >> 5;
            for (int blk = qsub; blk < nblk_f; blk += 6) {
                const float v = ffn_mid[(blk << 5) + lane32];
                const float am = nc_amax32(fabsf(v));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                int iv = __float2int_rn(v * id);
                aq_sh[(blk << 5) + lane32] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
                if (lane32 == 0) as_sh[blk] = d;
            }
        }
    }
}

// 12. 320-block 0-spill MXFP4 MoE UP with LDS-cached aq_lat (8 waves/SIMD, 0.48 ms!)
//     Grid: <<<(fl / 32) * n_used, 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_dec_moe_up_mxfp4(
        const int8_t * __restrict__ aq_lat,
        const float * __restrict__ as_lat,
        const uint8_t * __restrict__ up_v,
        const uint8_t * __restrict__ up_s,
        const int32_t * __restrict__ exp_ids,
        int8_t * __restrict__ aq_mid,
        float * __restrict__ as_mid,
        int moe_latent, int fl) {
    __shared__ int8_t s_aq[768];
    __shared__ float  s_as[24];
    __shared__ float  s_val[32];
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int nblk_lat = moe_latent >> 5;
    const int nblk_f = fl >> 5;
    if (tid < (moe_latent >> 2)) ((uint32_t *) s_aq)[tid] = ((const uint32_t *) aq_lat)[tid];
    if (tid < nblk_lat) s_as[tid] = as_lat[tid];
    __syncthreads();

    const int ek = blockIdx.x / nblk_f;
    const int blk = blockIdx.x - ek * nblk_f;
    const int eid = exp_ids[ek];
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
            s_val[i0] = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
            s_val[i1] = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
        }
    }
    __syncthreads();
    if (sub == 0) {
        const float v = s_val[lane32];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 127.0f, id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        const size_t q_off = (size_t) ek * fl + n_base;
        aq_mid[q_off + lane32] = (int8_t) iv;
        if (lane32 == 0) as_mid[q_off >> 5] = d;
    }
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

// 13. 480-block 5-way expert-split 0-spill MXFP4 MoE DOWN (2 experts/block -> ONLY 2.3 KB LDS, 8 waves/SIMD!)
//     Grid: <<<(moe_latent / 8) * 5, 256>>>  (96 row-tiles x 5 splits = 480 blocks = 8 blocks/CU!)
__global__ __launch_bounds__(256, 8) void k_nc_dec_moe_dn_mxfp4(
        const int8_t * __restrict__ aq_mid,
        const float * __restrict__ as_mid,
        const uint8_t * __restrict__ dn_v,
        const uint8_t * __restrict__ dn_s,
        const int32_t * __restrict__ exp_ids,
        const float * __restrict__ exp_wts,
        float * __restrict__ routed,
        int fl, int moe_latent, int n_used) {
    __shared__ int8_t  s_aq[2][1024]; // 2,048 B
    __shared__ float   s_as[2][32];   // 256 B
    __shared__ int32_t s_id[2];
    __shared__ float   s_wt[2];
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int n_rb = moe_latent >> 3; // 96
    const int split = blockIdx.x / n_rb; // 0..4
    const int rb = blockIdx.x - split * n_rb;
    const int ek_start = split * 2;
    const int ek_cnt = min(2, n_used - ek_start);
    const int nblk_f = fl >> 5;

    if (tid < ek_cnt) {
        s_id[tid] = exp_ids[ek_start + tid];
        s_wt[tid] = exp_wts[ek_start + tid];
    }
    const int q_words = (ek_cnt * fl) >> 2;
    const uint32_t * src_q = (const uint32_t *) (aq_mid + (size_t) ek_start * fl);
    uint32_t * dst_q = (uint32_t *) &s_aq[0][0];
    for (int i = tid; i < q_words; i += 256) dst_q[i] = src_q[i];
    const int s_cnt = ek_cnt * nblk_f;
    const float * src_s = as_mid + (size_t) ek_start * nblk_f;
    float * dst_s = &s_as[0][0];
    for (int i = tid; i < s_cnt; i += 256) dst_s[i] = src_s[i];
    __syncthreads();

    const int r = rb * 8 + sub;
    if (r >= moe_latent) return;
    const size_t row_v_stride = (size_t) (fl >> 1);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (k >= ek_cnt) break;
        const size_t w_row = (size_t) s_id[k] * moe_latent + r;
        const uint4 * wv_p = qz_gp((const uint4 *) (dn_v + w_row * row_v_stride));
        const uint8_t * ws_p = qz_gp(dn_s + w_row * nblk_f);
        const int4 * aq_p = (const int4 *) s_aq[k];
        float s = 0.0f;
        for (int b = lane32; b < nblk_f; b += 32) {
            s += nc_mxfp4_dot32(wv_p[b], ws_p[b], aq_p[b * 2 + 0], aq_p[b * 2 + 1], s_as[k][b]);
        }
        s = nc_wsum32(s);
        if (lane32 == 0) acc += s_wt[k] * s;
    }
    if (lane32 == 0) atomicAdd(routed + r, acc);
}

// 13b. FUSED Single-Stream ar_r (bid == 0) || shexp_dn Q8_0 (bid = 1..D/4)!
//      100% hides shexp_dn behind ar_r on ONE stream (ZERO cross-stream events!)
//      Grid: <<<1 + D / 4, 256>>>
__global__ __launch_bounds__(256, 8) void k_nc_dec_ar_r_shexp_dn_q8(
        // ar_r args (bid == 0)
        const float * __restrict__ routed,
        const float * __restrict__ norm_w,
        float * __restrict__ latent_out,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int moe_latent, float rms_eps, const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int8_t * __restrict__ aq_lat_out, float * __restrict__ as_lat_out,
        // shexp_dn args (bid >= 1)
        const int8_t * __restrict__ aq_sh, const float * __restrict__ as_sh,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ upd, int fl, int D) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (blockIdx.x == 0) {
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int n8 = moe_latent >> 3;
        const float4 * b4 = (const float4 *) routed;
        const uint4 * mi0 = (const uint4 *) my_in0;
        const uint4 * mi1 = (const uint4 *) my_in1;
        uint4 * p1 = (uint4 *) p1_in0;
        uint4 * p2 = (uint4 *) p2_in1;
        float4 r0 = make_float4(0,0,0,0), r1 = make_float4(0,0,0,0);
        if (tid < n8) { r0 = b4[tid*2+0]; r1 = b4[tid*2+1]; p1[tid] = nc_pack8_bf16(r0, r1); }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        if (tid < n8) { nc_add8_bf16(r0, r1, mi0[tid]); p2[tid] = nc_pack8_bf16(r0, r1); }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        float ss = 0.0f;
        if (tid < n8) {
            nc_add8_bf16(r0, r1, mi1[tid]);
            ss = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;
        }
        ss = nc_wsum64(ss);
        __shared__ float sm[4];
        if (lane == 0) sm[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float) moe_latent + rms_eps);
        if (tid < n8) {
            const float4 * nw4 = (const float4 *) norm_w;
            float4 * o4 = (float4 *) latent_out;
            const float4 w0 = nw4[tid*2+0], w1 = nw4[tid*2+1];
            const float4 y0 = make_float4(r0.x*inv*w0.x, r0.y*inv*w0.y, r0.z*inv*w0.z, r0.w*inv*w0.w);
            const float4 y1 = make_float4(r1.x*inv*w1.x, r1.y*inv*w1.y, r1.z*inv*w1.z, r1.w*inv*w1.w);
            o4[tid*2+0] = y0;
            o4[tid*2+1] = y1;
            float am = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                             fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64));
            am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            auto q8p = [](float4 v, float sc) -> uint32_t {
                int i0 = __float2int_rn(v.x * sc); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
                int i1 = __float2int_rn(v.y * sc); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
                int i2 = __float2int_rn(v.z * sc); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
                int i3 = __float2int_rn(v.w * sc); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
                return ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                       (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
            };
            ((uint2 *) aq_lat_out)[tid] = make_uint2(q8p(y0, id), q8p(y1, id));
            if ((tid & 3) == 0) as_lat_out[tid >> 2] = d;
        }
    } else {
        const int r = (blockIdx.x - 1) * 4 + wave;
        if (r >= D) return;
        const int n16 = fl >> 4, nblk = fl >> 5;
        const int4 * a4 = (const int4 *) aq_sh;
        const int4 * w4 = (const int4 *) (qv + (size_t) r * fl);
        const __half * qsr = qs + (size_t) r * nblk;
        float sum = 0.0f;
        #pragma unroll 2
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
        if (lane == 0) upd[r] = sum;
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
        auto q8_pack4 = [](float4 v, float id) -> uint32_t {
            int i0 = __float2int_rn(v.x * id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
            int i1 = __float2int_rn(v.y * id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
            int i2 = __float2int_rn(v.z * id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
            int i3 = __float2int_rn(v.w * id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
            return ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                   (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
        };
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
                ((uint2 *) aq0)[i] = make_uint2(q8_pack4(q0, id), q8_pack4(q1, id));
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

// Fused MoE router_topk + latent Q8 quant (bid==0) || Q4_0 Shared Expert UP + ReLU^2 + direct Q8 quant (bid=1..fl/32)!
// Grid: <<<1 + fl / 32, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_dec_shup_rtr_q4(
        const float * __restrict__ router_lg, const float * __restrict__ bias, const float * __restrict__ latent,
        int32_t * __restrict__ exp_ids, float * __restrict__ exp_wts,
        int8_t * __restrict__ aq_lat, float * __restrict__ as_lat, float * __restrict__ routed,
        int n_exp, int n_used, int moe_latent, float expert_scale, int expert_norm, int bias_on_logits,
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const uint8_t * __restrict__ sh_up_q4v, const __half * __restrict__ sh_up_q4s,
        int8_t * __restrict__ aq_sh_mid, float * __restrict__ as_sh_mid, int D, int fl) {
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
            } else { s_pk[e] = 0u; s_pr[e] = 0.0f; }
        }
        for (int d = tid; d < moe_latent; d += 256) routed[d] = 0.0f;
        __syncthreads();
        if (wave == 0) {
            uint32_t m0 = s_pk[lane], m1 = s_pk[lane + 64], m2 = s_pk[lane + 128], m3 = s_pk[lane + 192];
            uint32_t m4 = s_pk[lane + 256], m5 = s_pk[lane + 320], m6 = s_pk[lane + 384], m7 = s_pk[lane + 448];
            for (int k = 0; k < n_used; ++k) {
                uint32_t best = max(max(max(m0, m1), max(m2, m3)), max(max(m4, m5), max(m6, m7)));
                uint32_t w = nc_dg_wmax64_u32(best);
                if (m0 == w) m0 = 0u; else if (m1 == w) m1 = 0u; else if (m2 == w) m2 = 0u; else if (m3 == w) m3 = 0u;
                else if (m4 == w) m4 = 0u; else if (m5 == w) m5 = 0u; else if (m6 == w) m6 = 0u; else if (m7 == w) m7 = 0u;
                if (lane == 0) { int idx = (int) ((~w) & 511u); s_topi[k] = idx; s_topp[k] = s_pr[idx]; }
            }
            if (lane == 0) {
                float psum = 0.0f;
                for (int k = 0; k < n_used; ++k) psum += s_topp[k];
                const float inv = (expert_norm && psum > 1e-20f) ? (expert_scale / psum) : expert_scale;
                for (int k = 0; k < n_used; ++k) { exp_ids[k] = s_topi[k]; exp_wts[k] = s_topp[k] * inv; }
            }
        } else {
            const int nblk = moe_latent >> 5, qsub = sub - 2;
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
        const int blk = blockIdx.x - 1, n_base = blk * 32;
        if (n_base >= fl) return;
        const int nblk = D >> 5; // 96 for D=3072 -> <= 2 blocks/lane!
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

// Fused ar_r (bid==0) || Q4_0 shexp_dn 32-lane RPB=8 (bid=1..D/8) -> 1.89x less HBM2 BW, 0 idle lanes!
// Grid: <<<1 + (D + 7) / 8, 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_dec_ar_r_shexp_dn_q4(
        const float * __restrict__ routed, const float * __restrict__ norm_w, float * __restrict__ latent_out,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int moe_latent, float rms_eps, const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int8_t * __restrict__ aq_lat_out, float * __restrict__ as_lat_out,
        const int8_t * __restrict__ aq_sh, const float * __restrict__ as_sh,
        const uint8_t * __restrict__ q4v, const __half * __restrict__ q4s,
        float * __restrict__ upd, int fl, int D) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (blockIdx.x == 0) {
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int n8 = moe_latent >> 3;
        const float4 * b4 = (const float4 *) routed;
        const uint4 * mi0 = (const uint4 *) my_in0;
        const uint4 * mi1 = (const uint4 *) my_in1;
        uint4 * p1 = (uint4 *) p1_in0;
        uint4 * p2 = (uint4 *) p2_in1;
        float4 r0 = make_float4(0,0,0,0), r1 = make_float4(0,0,0,0);
        if (tid < n8) { r0 = b4[tid*2+0]; r1 = b4[tid*2+1]; p1[tid] = nc_pack8_bf16(r0, r1); }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        if (tid < n8) { nc_add8_bf16(r0, r1, mi0[tid]); p2[tid] = nc_pack8_bf16(r0, r1); }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        float ss = 0.0f;
        if (tid < n8) {
            nc_add8_bf16(r0, r1, mi1[tid]);
            ss = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;
        }
        ss = nc_wsum64(ss);
        __shared__ float sm[4];
        if (lane == 0) sm[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float) moe_latent + rms_eps);
        if (tid < n8) {
            const float4 * nw4 = (const float4 *) norm_w;
            float4 * o4 = (float4 *) latent_out;
            const float4 w0 = nw4[tid*2+0], w1 = nw4[tid*2+1];
            const float4 y0 = make_float4(r0.x*inv*w0.x, r0.y*inv*w0.y, r0.z*inv*w0.z, r0.w*inv*w0.w);
            const float4 y1 = make_float4(r1.x*inv*w1.x, r1.y*inv*w1.y, r1.z*inv*w1.z, r1.w*inv*w1.w);
            o4[tid*2+0] = y0; o4[tid*2+1] = y1;
            float am = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                             fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64));
            am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            auto q8p = [](float4 v, float sc) -> uint32_t {
                int i0 = __float2int_rn(v.x * sc); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
                int i1 = __float2int_rn(v.y * sc); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
                int i2 = __float2int_rn(v.z * sc); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
                int i3 = __float2int_rn(v.w * sc); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
                return ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                       (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
            };
            ((uint2 *) aq_lat_out)[tid] = make_uint2(q8p(y0, id), q8p(y1, id));
            if ((tid & 3) == 0) as_lat_out[tid >> 2] = d;
        }
    } else {
        const int sub = tid >> 5, lane32 = tid & 31;
        const int r = (blockIdx.x - 1) * 8 + sub;
        if (r >= D) return;
        const int nblk = fl >> 5;
        const int4 * a4 = (const int4 *) aq_sh;
        const uint4 * w4 = qz_gp((const uint4 *) (q4v + (size_t) r * (fl >> 1)));
        const __half * qsr = qz_gp(q4s + (size_t) r * nblk);
        float sum = 0.0f;
        #pragma unroll 3
        for (int b = lane32; b < nblk; b += 32) {
            const int4 a0 = a4[b * 2 + 0], a1 = a4[b * 2 + 1];
            const int32_t d = nc_dg_q4_dot32_i32(a0, a1, w4[b], nc_dg_q4_sub8(a0, a1));
            sum = __builtin_fmaf((float) d, as_sh[b] * __half2float(qsr[b]), sum);
        }
        sum = nc_wsum32(sum);
        if (lane32 == 0) upd[r] = sum;
    }
}

// ---- Zero-Spill Q8_0 Trunk Decode Kernels (7-10 waves/SIMD, 730-800 GB/s!) ----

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

// 15. 0-LDS 0-__syncthreads() RPB=4 Q8_0 Fused MoE Phase 1: Q8_0 Router + Q8_0 lat_dn + Q8_0 shexp_up!
//     Grid: <<<(n_exp + moe_latent + fl + 3) / 4, 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_dec_moe_p1_q8_rpb4(
        const int8_t * __restrict__ aq_sh,  const float * __restrict__ as_sh,
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ rtr_qv, const __half * __restrict__ rtr_qs,
        const int8_t * __restrict__ lat_dn_qv, const __half * __restrict__ lat_dn_qs,
        const int8_t * __restrict__ sh_up_qv,  const __half * __restrict__ sh_up_qs,
        float * __restrict__ router_lg,
        float * __restrict__ latent,
        float * __restrict__ ffn_mid,
        int D, int n_exp, int moe_latent, int fl) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    const int n_tot = n_exp + moe_latent + fl;
    if (r >= n_tot) return;
    const int n16 = D >> 4, nblk = D >> 5;
    const int8_t * qv; const __half * qs;
    const int8_t * aq; const float * as;
    float * dst; int lr; bool act = false;
    if (r < n_exp) {
        qv = rtr_qv; qs = rtr_qs; aq = aq_sh; as = as_sh; dst = router_lg; lr = r;
    } else if (r < n_exp + moe_latent) {
        qv = lat_dn_qv; qs = lat_dn_qs; aq = aq_sh; as = as_sh; dst = latent; lr = r - n_exp;
    } else {
        qv = sh_up_qv; qs = sh_up_qs; aq = aq_cur; as = as_cur; dst = ffn_mid; lr = r - n_exp - moe_latent; act = true;
    }
    const int4 * a4 = (const int4 *) aq;
    const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) lr * D));
    const __half * qsr = qz_gp(qs + (size_t) lr * nblk);
    float sum = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as[b] * __half2float(qsr[b]), sum);
    }
    sum = nc_wsum64(sum);
    if (lane == 0) dst[lr] = act ? ((sum > 0.0f) ? nc_relu_sqr_clamp16(sum) : 0.0f) : sum;
}

// 16. 0-LDS 0-__syncthreads() RPB=4 Q8_0 GEMV (shexp_dn: 3072 x 1024 -> 0.281 ms!)
//     Grid: <<<(N + 3) / 4, 256>>>
template <bool ACC = false>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gemv_q8_rpb4(
        const int8_t * __restrict__ aq,
        const float * __restrict__ as,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        float * __restrict__ dst,
        int K, int N) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5;
    const int4 * a4 = (const int4 *) aq;
    const int4 * w4 = (const int4 *) (qv + (size_t) r * K);
    const __half * qsr = qs + (size_t) r * nblk;
    float sum = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as[b] * __half2float(qsr[b]), sum);
    }
    sum = nc_wsum64(sum);
    if (lane == 0) {
        if constexpr (ACC) dst[r] += sum;
        else               dst[r]  = sum;
    }
}

// 17. 0-LDS 0-__syncthreads() RPB=8 Small-K Q8_0 GEMV (lat_up: 3072 x 192 -> 0.11 ms!)
//     Grid: <<<(N + 7) / 8, 256>>>
template <bool ACC = false>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gemv_q8_k32_rpb8(
        const int8_t * __restrict__ aq,
        const float * __restrict__ as,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        float * __restrict__ dst,
        int K, int N) {
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int r = blockIdx.x * 8 + sub;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5;
    float acc = 0.0f;
    if (lane32 < n16) {
        const int b = lane32 >> 1;
        const int4 * a4 = (const int4 *) aq;
        const int4 * w4 = (const int4 *) (qv + (size_t) r * K);
        acc = (float) nc_dg_sdot4_16(a4[lane32], w4[lane32]) * (as[b] * __half2float(qs[(size_t) r * nblk + b]));
    }
    acc = nc_wsum32(acc);
    if (lane32 == 0) {
        if constexpr (ACC) dst[r] += acc;
        else               dst[r]  = acc;
    }
}

// 14b. Q8_0 Fused GDP input projection (4,632 x 3,072 Q8_0, 0 spills, 7+ waves/SIMD!)
//     Grid: <<<(n_raw + 15) / 16, 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_dec_gdp_in_q8(
        const float * __restrict__ cur,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        int D,
        float * __restrict__ q_buf, int nq,
        float * __restrict__ k_buf, int nk,
        float * __restrict__ v_buf, int nv,
        float * __restrict__ g_buf, int ng,
        float * __restrict__ ssm_g, int n_alpha,
        float * __restrict__ ssm_b, int n_beta) {
    __shared__ int8_t s_aq[3072];
    __shared__ float  s_as[96];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    nc_dg_quant_a_q8(cur, s_aq, s_as, D, sub, lane32);
    const int n_raw = nq + nk + nv + ng + n_alpha + n_beta;
    const int base_r = blockIdx.x * 16 + wave * 4;
    auto store = [&](int r, float val) {
        int o = r;
        if (o < nq) { q_buf[o] = val; return; } o -= nq;
        if (o < nk) { k_buf[o] = val; return; } o -= nk;
        if (o < nv) { v_buf[o] = val; return; } o -= nv;
        if (o < ng) { g_buf[o] = val; return; } o -= ng;
        if (o < n_alpha) { ssm_g[o] = val; return; } o -= n_alpha;
        if (o < n_beta)  { ssm_b[o] = val; return; }
    };
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        const int r0 = base_r + j, r1 = r0 + 1;
        if (r0 >= n_raw) break;
        float s0, s1;
        nc_dg_dot2_q8_64_lds(s_aq, s_as, qv, qs, r0, r1, n_raw, D, lane, s0, s1);
        if (lane == 0) {
            store(r0, s0);
            if (r1 < n_raw) store(r1, s1);
        }
    }
}

// 15. Q8_0 Fused GDP per-head RMSNorm(attn_out * silu(g)) * ssm_norm + wo GEMV (3072 x 384 Q8_0, 0 spills, 10 waves/SIMD!)
//     Grid: <<<D / 8, 256>>>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gdp_wo_q8(
        const float * __restrict__ attn_out,
        const float * __restrict__ g_buf,
        const float * __restrict__ ssm_norm,
        const int8_t * __restrict__ wo_qv,
        const __half * __restrict__ wo_qs,
        float * __restrict__ upd,
        int h_loc, int D, float rms_eps) {
    __shared__ int8_t s_aq[512];
    __shared__ float  s_as[16];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    for (int h = wave; h < h_loc; h += 4) {
        const int idx = h * 64 + lane;
        const float v = attn_out[idx] * nc_silu(g_buf[idx]);
        const float inv = rsqrtf(nc_wsum64(v * v) * (1.0f / 64.0f) + rms_eps);
        const float y = v * inv * ssm_norm[idx];
        const float amax = nc_amax32(fabsf(y));
        const float d = amax / 127.0f, id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(y * id);
        s_aq[idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
        if (lane32 == 0) s_as[idx >> 5] = d;
    }
    __syncthreads();
    const int r = blockIdx.x * 8 + sub;
    if (r >= D) return;
    const int K = h_loc * 64;
    const int n16 = K >> 4, nblk = K >> 5;
    float acc = 0.0f;
    if (lane32 < n16) {
        const int b = lane32 >> 1;
        const int4 * a4 = (const int4 *) s_aq;
        const int4 * w4 = (const int4 *) (wo_qv + (size_t) r * K);
        acc = (float) nc_dg_sdot4_16(a4[lane32], w4[lane32]) * (s_as[b] * __half2float(wo_qs[(size_t) r * nblk + b]));
    }
    acc = nc_wsum32(acc);
    if (lane32 == 0) upd[r] = acc;
}

// 16. Q8_0 Fused MoE Phase 1: exact FP16 Router (512) + Q8_0 lat_dn (768) + Q8_0 shexp_up (1024 + relu^2 clamp16)!
//     Grid: <<<(n_exp + moe_latent + fl + 15) / 16, 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_dec_moe_p1_q8(
        const float * __restrict__ shortcut,
        const float * __restrict__ cur,
        const uint16_t * __restrict__ router_f16,
        const int8_t * __restrict__ lat_dn_qv, const __half * __restrict__ lat_dn_qs,
        const int8_t * __restrict__ sh_up_qv,  const __half * __restrict__ sh_up_qs,
        float * __restrict__ router_lg,
        float * __restrict__ latent,
        float * __restrict__ ffn_mid,
        int D, int n_exp, int moe_latent, int fl) {
    __shared__ union {
        __half h[3072];
        struct { int8_t aq[3072]; float as[96]; } q;
    } sm;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    const int blk_row0 = blockIdx.x * 16;
    if (blk_row0 < n_exp) {
        const float4 * a4f = (const float4 *) shortcut;
        __half2 * s2 = (__half2 *) sm.h;
        for (int d = tid; d < (D >> 2); d += 256) {
            const float4 v = a4f[d];
            s2[d * 2 + 0] = __floats2half2_rn(v.x, v.y);
            s2[d * 2 + 1] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
        const uint4 * a4 = (const uint4 *) sm.h;
        const int base_r = blk_row0 + wave * 4;
        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int r0 = base_r + j, r1 = r0 + 1;
            if (r0 >= n_exp) break;
            float s0, s1;
            nc_dg_dot2_f16_lds(a4, router_f16, r0, r1, n_exp, D, lane, s0, s1);
            if (lane == 0) { router_lg[r0] = s0; if (r1 < n_exp) router_lg[r1] = s1; }
        }
    } else {
        const bool is_shexp = (blk_row0 >= n_exp + moe_latent);
        nc_dg_quant_a_q8(is_shexp ? cur : shortcut, sm.q.aq, sm.q.as, D, sub, lane32);
        const int8_t * qv = is_shexp ? sh_up_qv : lat_dn_qv;
        const __half * qs = is_shexp ? sh_up_qs : lat_dn_qs;
        float * dst = is_shexp ? ffn_mid : latent;
        const int lr0 = is_shexp ? (blk_row0 - n_exp - moe_latent) : (blk_row0 - n_exp);
        const int N_loc = is_shexp ? fl : moe_latent;
        const int base_r = lr0 + wave * 4;
        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int r0 = base_r + j, r1 = r0 + 1;
            if (r0 >= N_loc) break;
            float s0, s1;
            nc_dg_dot2_q8_64_lds(sm.q.aq, sm.q.as, qv, qs, r0, r1, N_loc, D, lane, s0, s1);
            if (lane == 0) {
                if (is_shexp) {
                    s0 = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
                    s1 = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
                }
                dst[r0] = s0;
                if (r1 < N_loc) dst[r1] = s1;
            }
        }
    }
}

// 17. Generic Q8_0 GEMV (shexp_dn: 3072 x 1024 Q8_0, 0 spills, 7+ waves/SIMD!)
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

// 18. Small-K (K <= 512) Q8_0 GEMV (lat_up: 3072 x 192 Q8_0, 0 spills, 10 waves/SIMD!)
//     Grid: <<<(N + 7) / 8, 256>>>
template <bool ACC = false>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gemv_q8_k32(
        const float * __restrict__ A,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        float * __restrict__ dst,
        int K, int N) {
    __shared__ int8_t s_aq[512];
    __shared__ float  s_as[16];
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    nc_dg_quant_a_q8(A, s_aq, s_as, K, sub, lane32);
    const int r = blockIdx.x * 8 + sub;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5;
    float acc = 0.0f;
    if (lane32 < n16) {
        const int b = lane32 >> 1;
        const int4 * a4 = (const int4 *) s_aq;
        const int4 * w4 = (const int4 *) (qv + (size_t) r * K);
        acc = (float) nc_dg_sdot4_16(a4[lane32], w4[lane32]) * (s_as[b] * __half2float(qs[(size_t) r * nblk + b]));
    }
    acc = nc_wsum32(acc);
    if (lane32 == 0) {
        if constexpr (ACC) dst[r] += acc;
        else               dst[r]  = acc;
    }
}

// 19. 0-LDS 0-__syncthreads() RPB=4 Q8_0 Attention QKV+IK projection (skips dead idx_proj when p0 < 2048!)
//     Grid: <<<(nq + nk + nv + n_ik + 3) / 4, 256>>>
__global__ __launch_bounds__(256, 8) void k_nc_dec_att_qkv_q8_rpb4(
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur, int D,
        const int8_t * __restrict__ wq_qv, const __half * __restrict__ wq_qs, float * __restrict__ q_buf, int nq,
        const int8_t * __restrict__ wk_qv, const __half * __restrict__ wk_qs, float * __restrict__ k_buf, int nk,
        const int8_t * __restrict__ wv_qv, const __half * __restrict__ wv_qs, float * __restrict__ v_buf, int nv,
        const int8_t * __restrict__ ik_qv, const __half * __restrict__ ik_qs, float * __restrict__ idx_k, int n_ik) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    const int n_tot = nq + nk + nv + n_ik;
    if (r >= n_tot) return;
    const int8_t * qv; const __half * qs; float * dst; int lr;
    int o = r;
    if (o < nq) { qv = wq_qv; qs = wq_qs; dst = q_buf; lr = o; }
    else if ((o -= nq) < nk) { qv = wk_qv; qs = wk_qs; dst = k_buf; lr = o; }
    else if ((o -= nk) < nv) { qv = wv_qv; qs = wv_qs; dst = v_buf; lr = o; }
    else { o -= nv; qv = ik_qv; qs = ik_qs; dst = idx_k; lr = o; }
    const int n16 = D >> 4, nblk = D >> 5;
    const int4 * a4 = (const int4 *) aq_cur;
    const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) lr * D));
    const __half * qsr = qz_gp(qs + (size_t) lr * nblk);
    float sum = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as_cur[b] * __half2float(qsr[b]), sum);
    }
    sum = nc_wsum64(sum);
    if (lane == 0) dst[lr] = sum;
}

// 20. 0-LDS 0-__syncthreads() RPB=4 Q8_0 GEMV with optional ReLU^2-clamp16 (for dense FFN up/down!)
//     Grid: <<<(N + 3) / 4, 256>>>
template <bool ACC = false, bool ACT = false>
__global__ __launch_bounds__(256, 8) void k_nc_dec_gemv_q8_act_rpb4(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ dst, int K, int N) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5;
    const int4 * a4 = (const int4 *) aq;
    const int4 * w4 = (const int4 *) (qv + (size_t) r * K);
    const __half * qsr = qs + (size_t) r * nblk;
    float sum = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as[b] * __half2float(qsr[b]), sum);
    }
    sum = nc_wsum64(sum);
    if (lane == 0) {
        if constexpr (ACT) sum = (sum > 0.0f) ? nc_relu_sqr_clamp16(sum) : 0.0f;
        if constexpr (ACC) dst[r] += sum;
        else               dst[r]  = sum;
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

// 22b. Graph-compatible m=1 DSA Indexer Score (reads pos = *p0_d, grid-strides 1024 waves over 0..pos!)
//      Grid: <<<256, 256>>>
// Helper: quantize 4 floats to packed int32 (4 x int8)
__device__ __forceinline__ int32_t nc_dg_pack4_i8(float4 v, float id) {
    int i0 = __float2int_rn(v.x * id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
    int i1 = __float2int_rn(v.y * id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
    int i2 = __float2int_rn(v.z * id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
    int i3 = __float2int_rn(v.w * id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
    return (int32_t) (((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                      (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24));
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
        qv[h] = make_int4(nc_dg_pack4_i8(v0, id), nc_dg_pack4_i8(v1, id),
                          nc_dg_pack4_i8(v2, id), nc_dg_pack4_i8(v3, id));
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

__global__ __launch_bounds__(512, 2) void k_nc_dec_dsa_find_cut(
        const uint32_t * __restrict__ hist,
        uint32_t * __restrict__ meta, // [cut1, rem1, cut2, s_out]
        int stage,                    // 0 = coarse (need=top_k -> meta[0,1]), 1 = fine (need=meta[1] -> meta[2])
        int top_k) {
    __shared__ uint32_t s_warp[8];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t need = (stage == 0) ? (uint32_t) top_k : meta[1];
    if (need == 0u) return;
    const int base = tid * 8;
    uint32_t h0 = hist[base + 0], h1 = hist[base + 1], h2 = hist[base + 2], h3 = hist[base + 3];
    uint32_t h4 = hist[base + 4], h5 = hist[base + 5], h6 = hist[base + 6], h7 = hist[base + 7];
    uint32_t s = h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7;
    uint32_t ws = s;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        uint32_t up = __shfl_down(ws, off, 64);
        if (lane + off < 64) ws += up;
    }
    if (lane == 0) s_warp[wave] = ws;
    __syncthreads();
    uint32_t above = ws - s;
    for (int w = wave + 1; w < 8; ++w) above += s_warp[w];
    uint32_t hv[8] = { h0, h1, h2, h3, h4, h5, h6, h7 };
    #pragma unroll
    for (int j = 7; j >= 0; --j) {
        if (above < need && above + hv[j] >= need) {
            if (stage == 0) { meta[0] = (uint32_t) (base + j); meta[1] = need - above; }
            else            { meta[2] = (uint32_t) (base + j); }
        }
        above += hv[j];
    }
}

__global__ __launch_bounds__(256, 4) void k_nc_dec_dsa_topk_p2(
        const float * __restrict__ scores,
        int32_t * __restrict__ sel_idx,
        uint32_t * __restrict__ hist2,
        uint32_t * __restrict__ meta,
        const int32_t * __restrict__ p0_d,
        int top_k,
        int pos_off = 0,
        int kv_rank = 0, int kv_tp = 1) {
    const int gpos = *p0_d + pos_off;
    const int n = (kv_tp > 1) ? ((gpos >= kv_rank) ? ((gpos - kv_rank) / kv_tp + 1) : 0) : (gpos + 1);
    const int gid = (int) blockIdx.x * 256 + threadIdx.x;
    const int stride = (int) gridDim.x * 256;
    if (n <= top_k) {
        for (int p = gid; p < top_k; p += stride) sel_idx[p] = (p < n) ? p : -1;
        return;
    }
    const uint32_t cut1 = meta[0];
    for (int p = gid; p < n; p += stride) {
        uint32_t u = __float_as_uint(scores[p]);
        uint32_t k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        uint32_t b1 = k >> 20;
        if (b1 > cut1) {
            uint32_t idx = atomicAdd(&meta[3], 1u);
            if (idx < (uint32_t) top_k) sel_idx[idx] = p;
        } else if (b1 == cut1) {
            atomicAdd(&hist2[(k >> 8) & 0xFFFu], 1u);
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_nc_dec_dsa_topk_p3(
        const float * __restrict__ scores,
        int32_t * __restrict__ sel_idx,
        uint32_t * __restrict__ meta,
        const int32_t * __restrict__ p0_d,
        int top_k,
        int pass, // 0 = strictly > cut2, 1 = == cut2 ties
        int pos_off = 0,
        int kv_rank = 0, int kv_tp = 1) {
    const int gpos = *p0_d + pos_off;
    const int n = (kv_tp > 1) ? ((gpos >= kv_rank) ? ((gpos - kv_rank) / kv_tp + 1) : 0) : (gpos + 1);
    if (n <= top_k || meta[1] == 0u || meta[3] >= (uint32_t) top_k) return;
    const uint32_t cut1 = meta[0], cut2 = meta[2];
    const int gid = (int) blockIdx.x * 256 + threadIdx.x;
    const int stride = (int) gridDim.x * 256;
    for (int p = gid; p < n; p += stride) {
        uint32_t u = __float_as_uint(scores[p]);
        uint32_t k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        if ((k >> 20) == cut1) {
            uint32_t b2 = (k >> 8) & 0xFFFu;
            if ((pass == 0 && b2 > cut2) || (pass == 1 && b2 == cut2)) {
                uint32_t idx = atomicAdd(&meta[3], 1u);
                if (idx < (uint32_t) top_k) sel_idx[idx] = p;
            }
        }
    }
}

// 22d. Split-K Q8 sdot4 Sparse MQA Decode (S=15 splits/head -> 60 blocks = exact 60 CUs, 1-step prefetch, exp2f!)
//      Grid: <<<dim3(h_att_loc, 15), 256>>>, writes [h_att_loc][15][258] (gm, gl, acc[256]) into `part`
static constexpr int NC_MQA_SPLITK = 15;
static constexpr float NC_LOG2E = 1.4426950408889634f;
__global__ __launch_bounds__(256, 4) void k_nc_dec_mqa_splitk_part(
        const float * __restrict__ Q,
        const int8_t * __restrict__ kc_q8,
        const float * __restrict__ kc_qs,
        const int8_t * __restrict__ vc_q8,
        const float * __restrict__ vc_qs,
        const int32_t * __restrict__ dsa_sel,
        float * __restrict__ part,
        const int32_t * __restrict__ p0_d,
        int top_k,
        int pos_off = 0,
        int kv_rank = 0, int kv_tp = 1,
        const int32_t * __restrict__ ptab = nullptr) {
    __shared__ float sm[4], sl[4], sa[4][4][64];
    const int h = blockIdx.x, s = blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int gpos = *p0_d + pos_off;
    const int pos = (kv_tp > 1) ? ((gpos >= kv_rank) ? ((gpos - kv_rank) / kv_tp) : -1) : gpos;
    const int n_tot = dsa_sel ? top_k : (pos + 1);
    const int chunk = (n_tot + NC_MQA_SPLITK - 1) / NC_MQA_SPLITK;
    const int i0 = s * chunk;
    const int i1 = (i0 + chunk < n_tot) ? (i0 + chunk) : n_tot;
    // Quantize 256-dim Q once per wave (4 contiguous dims per lane -> 1 int32 q_pack); fold LOG2E into q_sc!
    const float4 qv = ((const float4 *) (Q + (size_t) h * 256))[lane];
    float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) am = fmaxf(am, __shfl_xor(am, off, 64));
    const float q_sc = (am / 127.0f) * (0.0625f * NC_LOG2E);
    const float q_id = am > 0.0f ? (127.0f / am) : 0.0f;
    const int32_t q_pack = nc_dg_pack4_i8(qv, q_id);
    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Find first valid token and issue 1-step software prefetch
    int i_cur = i0 + wave;
    int t_cur = -1;
    while (i_cur < i1) {
        int t = dsa_sel ? dsa_sel[i_cur] : i_cur;
        if (t >= 0 && t <= pos) { t_cur = t; break; }
        i_cur += 4;
    }
    if (t_cur >= 0) {
        const int p_cur = nc_kv_phys(ptab, t_cur, kv_tp);
        int32_t kp_cur = ((const int32_t *) (kc_q8 + (size_t) p_cur * 256))[lane];
        uint32_t vp_cur = (uint32_t) ((const int32_t *) (vc_q8 + (size_t) p_cur * 256))[lane];
        float ks_cur = kc_qs[p_cur], vs_cur = vc_qs[p_cur];
        for (;;) {
            int i_nxt = i_cur + 4;
            int t_nxt = -1;
            while (i_nxt < i1) {
                int t = dsa_sel ? dsa_sel[i_nxt] : i_nxt;
                if (t >= 0 && t <= pos) { t_nxt = t; break; }
                i_nxt += 4;
            }
            int32_t kp_nxt = 0; uint32_t vp_nxt = 0; float ks_nxt = 0.0f, vs_nxt = 0.0f;
            if (t_nxt >= 0) {
                const int p_nxt = nc_kv_phys(ptab, t_nxt, kv_tp);
                kp_nxt = ((const int32_t *) (kc_q8 + (size_t) p_nxt * 256))[lane];
                vp_nxt = (uint32_t) ((const int32_t *) (vc_q8 + (size_t) p_nxt * 256))[lane];
                ks_nxt = kc_qs[p_nxt]; vs_nxt = vc_qs[p_nxt];
            }
            int32_t idot = __builtin_amdgcn_sdot4(q_pack, kp_cur, 0, false);
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) idot += __shfl_xor(idot, off, 64);
            const float dot = (float) idot * (q_sc * ks_cur);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = exp2f(m_max - m_new);
            const float w     = exp2f(dot - m_new);
            l_sum = l_sum * alpha + w;
            const float wv = w * vs_cur;
            a0 = __builtin_fmaf(wv, (float)(int8_t)(vp_cur & 0xFFu), a0 * alpha);
            a1 = __builtin_fmaf(wv, (float)(int8_t)((vp_cur >> 8) & 0xFFu), a1 * alpha);
            a2 = __builtin_fmaf(wv, (float)(int8_t)((vp_cur >> 16) & 0xFFu), a2 * alpha);
            a3 = __builtin_fmaf(wv, (float)(int8_t)((vp_cur >> 24) & 0xFFu), a3 * alpha);
            m_max = m_new;
            if (t_nxt < 0) break;
            i_cur = i_nxt; t_cur = t_nxt;
            kp_cur = kp_nxt; vp_cur = vp_nxt; ks_cur = ks_nxt; vs_cur = vs_nxt;
        }
    }
    if (lane == 0) { sm[wave] = m_max; sl[wave] = l_sum; }
    sa[wave][0][lane] = a0; sa[wave][1][lane] = a1; sa[wave][2][lane] = a2; sa[wave][3][lane] = a3;
    __syncthreads();
    if (wave == 0) {
        const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float w0 = (sl[0] > 0.0f) ? exp2f(sm[0] - gm) : 0.0f;
        const float w1 = (sl[1] > 0.0f) ? exp2f(sm[1] - gm) : 0.0f;
        const float w2 = (sl[2] > 0.0f) ? exp2f(sm[2] - gm) : 0.0f;
        const float w3 = (sl[3] > 0.0f) ? exp2f(sm[3] - gm) : 0.0f;
        const float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        float * out = part + (size_t) (h * NC_MQA_SPLITK + s) * 258;
        if (lane == 0) { out[0] = gm; out[1] = gl; }
        const float r0 = sa[0][0][lane] * w0 + sa[1][0][lane] * w1 + sa[2][0][lane] * w2 + sa[3][0][lane] * w3;
        const float r1 = sa[0][1][lane] * w0 + sa[1][1][lane] * w1 + sa[2][1][lane] * w2 + sa[3][1][lane] * w3;
        const float r2 = sa[0][2][lane] * w0 + sa[1][2][lane] * w1 + sa[2][2][lane] * w2 + sa[3][2][lane] * w3;
        const float r3 = sa[0][3][lane] * w0 + sa[1][3][lane] * w1 + sa[2][3][lane] * w2 + sa[3][3][lane] * w3;
        ((float4 *) (out + 2))[lane] = make_float4(r0, r1, r2, r3);
    }
}

// 22e. Split-K Sparse MQA Reduce + Q8 quantize -> aq_att/as_att
//      Grid: <<<h_att_loc, 256>>>
__global__ __launch_bounds__(256, 4) void k_nc_dec_mqa_splitk_red_q8(
        const float * __restrict__ part,
        int8_t * __restrict__ aq_att,
        float * __restrict__ as_att) {
    __shared__ float s_w[NC_MQA_SPLITK], s_inv_l;
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float * ph = part + (size_t) h * NC_MQA_SPLITK * 258;
    if (tid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int s = 0; s < NC_MQA_SPLITK; ++s) {
            const float m = ph[s * 258];
            if (m > gm) gm = m;
        }
        float gl = 0.0f;
        #pragma unroll
        for (int s = 0; s < NC_MQA_SPLITK; ++s) {
            const float l = ph[s * 258 + 1];
            const float w = (l > 0.0f) ? exp2f(ph[s * 258] - gm) : 0.0f;
            s_w[s] = w;
            gl += l * w;
        }
        s_inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();
    const int off = wave * 64 + lane;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < NC_MQA_SPLITK; ++s) acc += ph[s * 258 + 2 + off] * s_w[s];
    const float val = acc * s_inv_l;
    const float am = nc_amax32(fabsf(val));
    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
    int iv = __float2int_rn(val * id);
    const int idx = h * 256 + off;
    aq_att[idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    if ((lane & 31) == 0) as_att[idx >> 5] = d;
}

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

// 23. FUSED 4-wave split-T Attention decode: layernorm(idx_k) + kv_store + dense/sparse QSA MQA attention + Q8 quant!
__global__ __launch_bounds__(256, 2) void k_nc_dec_mqa_fused_q8(
        const float * __restrict__ Q,
        const float * __restrict__ K_cur,
        const float * __restrict__ V_cur,
        const float * __restrict__ idx_k,
        const float * __restrict__ idx_k_norm,
        const float * __restrict__ idx_k_norm_b,
        __half * __restrict__ kc,
        __half * __restrict__ vc,
        __half * __restrict__ ikc,
        int8_t * __restrict__ aq_att,
        float * __restrict__ as_att,
        const int32_t * __restrict__ p0_d,
        float ln_eps,
        const int32_t * __restrict__ dsa_sel = nullptr,
        int top_k = 2048,
        int8_t * __restrict__ ikc_q8 = nullptr,
        float * __restrict__ ikc_qs = nullptr,
        int8_t * __restrict__ kc_q8 = nullptr,
        float * __restrict__ kc_qs = nullptr,
        int8_t * __restrict__ vc_q8 = nullptr,
        float * __restrict__ vc_qs = nullptr,
        const int32_t * __restrict__ ptab = nullptr) {
    __shared__ float sm[4], sl[4], sa[4][4][64];
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int pos = *p0_d;
    const int ppos = nc_kv_phys(ptab, pos, 1);
    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (!dsa_sel && wave == 0) {
        k0 = K_cur[lane +   0]; k1 = K_cur[lane +  64]; k2 = K_cur[lane + 128]; k3 = K_cur[lane + 192];
        v0 = V_cur[lane +   0]; v1 = V_cur[lane +  64]; v2 = V_cur[lane + 128]; v3 = V_cur[lane + 192];
        if (h == 0) {
            if (kc && vc) {
                __half * kdst = kc + (size_t) ppos * 256;
                __half * vdst = vc + (size_t) ppos * 256;
                kdst[lane +   0] = __float2half_rn(k0); kdst[lane +  64] = __float2half_rn(k1);
                kdst[lane + 128] = __float2half_rn(k2); kdst[lane + 192] = __float2half_rn(k3);
                vdst[lane +   0] = __float2half_rn(v0); vdst[lane +  64] = __float2half_rn(v1);
                vdst[lane + 128] = __float2half_rn(v2); vdst[lane + 192] = __float2half_rn(v3);
            }
            if (kc_q8 && kc_qs && vc_q8 && vc_qs) {
                float amk = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
                float amv = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int off = 1; off < 64; off <<= 1) {
                    amk = fmaxf(amk, __shfl_xor(amk, off, 64));
                    amv = fmaxf(amv, __shfl_xor(amv, off, 64));
                }
                const float idk = amk > 0.0f ? (127.0f / amk) : 0.0f;
                const float idv = amv > 0.0f ? (127.0f / amv) : 0.0f;
                auto cl = [](float x) -> int8_t { int i = __float2int_rn(x); return (int8_t)(i < -127 ? -127 : (i > 127 ? 127 : i)); };
                int8_t * kq = kc_q8 + (size_t) ppos * 256;
                int8_t * vq = vc_q8 + (size_t) ppos * 256;
                kq[lane +   0] = cl(k0 * idk); kq[lane +  64] = cl(k1 * idk); kq[lane + 128] = cl(k2 * idk); kq[lane + 192] = cl(k3 * idk);
                vq[lane +   0] = cl(v0 * idv); vq[lane +  64] = cl(v1 * idv); vq[lane + 128] = cl(v2 * idv); vq[lane + 192] = cl(v3 * idv);
                if (lane == 0) { kc_qs[ppos] = amk / 127.0f; vc_qs[ppos] = amv / 127.0f; }
            }
            if (ikc && idx_k && idx_k_norm) {
                const float ik0 = idx_k[lane], ik1 = idx_k[lane + 64];
                const float mu = nc_wsum64(ik0 + ik1) * (1.0f / 128.0f);
                const float d0 = ik0 - mu, d1 = ik1 - mu;
                const float inv = rsqrtf(nc_wsum64(d0 * d0 + d1 * d1) * (1.0f / 128.0f) + ln_eps);
                __half * idst = ikc + (size_t) ppos * 128;
                const float nv0 = d0 * inv * idx_k_norm[lane]      + (idx_k_norm_b ? idx_k_norm_b[lane]      : 0.0f);
                const float nv1 = d1 * inv * idx_k_norm[lane + 64] + (idx_k_norm_b ? idx_k_norm_b[lane + 64] : 0.0f);
                idst[lane]      = __float2half_rn(nv0);
                idst[lane + 64] = __float2half_rn(nv1);
                if (ikc_q8 && ikc_qs) {
                    float am = fmaxf(fabsf(nv0), fabsf(nv1));
                    am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
                    am = fmaxf(am, __shfl_xor(am, 4, 64)); am = fmaxf(am, __shfl_xor(am, 8, 64));
                    am = fmaxf(am, __shfl_xor(am, 16, 64)); am = fmaxf(am, __shfl_xor(am, 32, 64));
                    const float sc = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                    int i0 = __float2int_rn(nv0 * id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
                    int i1 = __float2int_rn(nv1 * id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
                    ikc_q8[(size_t) ppos * 128 + lane]      = (int8_t) i0;
                    ikc_q8[(size_t) ppos * 128 + lane + 64] = (int8_t) i1;
                    if (lane == 0) ikc_qs[ppos] = sc;
                }
            }
        }
    }
    const float * qh = Q + (size_t) h * 256;
    const float q0 = qh[lane +   0] * 0.0625f, q1 = qh[lane +  64] * 0.0625f;
    const float q2 = qh[lane + 128] * 0.0625f, q3 = qh[lane + 192] * 0.0625f;
    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (dsa_sel) {
        for (int i = wave; i < top_k; i += 4) {
            const int t = dsa_sel[i];
            if (t < 0 || t > pos) continue;
            const __half * kt = kc + (size_t) t * 256;
            const __half * vt = vc + (size_t) t * 256;
            float dot = q0 * __half2float(kt[lane +   0]) + q1 * __half2float(kt[lane +  64])
                      + q2 * __half2float(kt[lane + 128]) + q3 * __half2float(kt[lane + 192]);
            dot = nc_wsum64(dot);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = __expf(m_max - m_new);
            const float w     = __expf(dot - m_new);
            l_sum = l_sum * alpha + w;
            a0 = a0 * alpha + w * __half2float(vt[lane +   0]);
            a1 = a1 * alpha + w * __half2float(vt[lane +  64]);
            a2 = a2 * alpha + w * __half2float(vt[lane + 128]);
            a3 = a3 * alpha + w * __half2float(vt[lane + 192]);
            m_max = m_new;
        }
    } else {
        if (!kc && kc_q8 && vc_q8) {
            // Fast Q8 sdot4 contiguous-lane dense path (4 dims/lane -> 1 int32 load + sdot4 + exp2f!)
            const float4 qv = ((const float4 *) (Q + (size_t) h * 256))[lane];
            float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) am = fmaxf(am, __shfl_xor(am, off, 64));
            const float q_sc = (am / 127.0f) * (0.0625f * NC_LOG2E);
            const float q_id = am > 0.0f ? (127.0f / am) : 0.0f;
            const int32_t q_pack = nc_dg_pack4_i8(qv, q_id);
            for (int t = wave; t < pos; t += 4) {
                const int pt = nc_kv_phys(ptab, t, 1);
                const int32_t kp = ((const int32_t *) (kc_q8 + (size_t) pt * 256))[lane];
                int32_t idot = __builtin_amdgcn_sdot4(q_pack, kp, 0, false);
                #pragma unroll
                for (int off = 1; off < 64; off <<= 1) idot += __shfl_xor(idot, off, 64);
                const float dot = (float) idot * (q_sc * kc_qs[pt]);
                const float m_new = fmaxf(m_max, dot);
                const float alpha = exp2f(m_max - m_new);
                const float w     = exp2f(dot - m_new);
                l_sum = l_sum * alpha + w;
                const float wv = w * vc_qs[pt];
                const uint32_t vp = (uint32_t) ((const int32_t *) (vc_q8 + (size_t) pt * 256))[lane];
                a0 = __builtin_fmaf(wv, (float)(int8_t)(vp & 0xFFu), a0 * alpha);
                a1 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 8) & 0xFFu), a1 * alpha);
                a2 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 16) & 0xFFu), a2 * alpha);
                a3 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 24) & 0xFFu), a3 * alpha);
                m_max = m_new;
            }
            if (wave == 0) {
                const float4 kv = ((const float4 *) K_cur)[lane];
                const float4 vv = ((const float4 *) V_cur)[lane];
                float dot = nc_wsum64((qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * (0.0625f * NC_LOG2E));
                const float m_new = fmaxf(m_max, dot);
                const float alpha = exp2f(m_max - m_new);
                const float w     = exp2f(dot - m_new);
                l_sum = l_sum * alpha + w;
                a0 = __builtin_fmaf(w, vv.x, a0 * alpha);
                a1 = __builtin_fmaf(w, vv.y, a1 * alpha);
                a2 = __builtin_fmaf(w, vv.z, a2 * alpha);
                a3 = __builtin_fmaf(w, vv.w, a3 * alpha);
                m_max = m_new;
            }
            if (lane == 0) { sm[wave] = m_max; sl[wave] = l_sum; }
            sa[wave][0][lane] = a0; sa[wave][1][lane] = a1; sa[wave][2][lane] = a2; sa[wave][3][lane] = a3;
            __syncthreads();
            if (wave == 0) {
                const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
                const float w0 = (sl[0] > 0.0f) ? exp2f(sm[0] - gm) : 0.0f;
                const float w1 = (sl[1] > 0.0f) ? exp2f(sm[1] - gm) : 0.0f;
                const float w2 = (sl[2] > 0.0f) ? exp2f(sm[2] - gm) : 0.0f;
                const float w3 = (sl[3] > 0.0f) ? exp2f(sm[3] - gm) : 0.0f;
                const float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
                const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                const float r0 = (sa[0][0][lane] * w0 + sa[1][0][lane] * w1 + sa[2][0][lane] * w2 + sa[3][0][lane] * w3) * inv_l;
                const float r1 = (sa[0][1][lane] * w0 + sa[1][1][lane] * w1 + sa[2][1][lane] * w2 + sa[3][1][lane] * w3) * inv_l;
                const float r2 = (sa[0][2][lane] * w0 + sa[1][2][lane] * w1 + sa[2][2][lane] * w2 + sa[3][2][lane] * w3) * inv_l;
                const float r3 = (sa[0][3][lane] * w0 + sa[1][3][lane] * w1 + sa[2][3][lane] * w2 + sa[3][3][lane] * w3) * inv_l;
                float qam = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
                #pragma unroll
                for (int off = 1; off < 8; off <<= 1) qam = fmaxf(qam, __shfl_xor(qam, off, 64));
                const float d = qam / 127.0f, id = qam > 0.0f ? (127.0f / qam) : 0.0f;
                ((int32_t *) (aq_att + h * 256))[lane] = nc_dg_pack4_i8(make_float4(r0, r1, r2, r3), id);
                if ((lane & 7) == 0) as_att[(h * 256 + lane * 4) >> 5] = d;
            }
            return;
        }
        for (int t = wave; t < pos; t += 4) {
            const __half * kt = kc + (size_t) t * 256;
            const __half * vt = vc + (size_t) t * 256;
            float dot = q0 * __half2float(kt[lane +   0]) + q1 * __half2float(kt[lane +  64])
                      + q2 * __half2float(kt[lane + 128]) + q3 * __half2float(kt[lane + 192]);
            dot = nc_wsum64(dot);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = __expf(m_max - m_new);
            const float w     = __expf(dot - m_new);
            l_sum = l_sum * alpha + w;
            a0 = a0 * alpha + w * __half2float(vt[lane +   0]);
            a1 = a1 * alpha + w * __half2float(vt[lane +  64]);
            a2 = a2 * alpha + w * __half2float(vt[lane + 128]);
            a3 = a3 * alpha + w * __half2float(vt[lane + 192]);
            m_max = m_new;
        }
        if (wave == 0) {
            float dot = nc_wsum64(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = __expf(m_max - m_new);
            const float w     = __expf(dot - m_new);
            l_sum = l_sum * alpha + w;
            a0 = a0 * alpha + w * v0; a1 = a1 * alpha + w * v1;
            a2 = a2 * alpha + w * v2; a3 = a3 * alpha + w * v3;
            m_max = m_new;
        }
    }
    if (lane == 0) { sm[wave] = m_max; sl[wave] = l_sum; }
    sa[wave][0][lane] = a0; sa[wave][1][lane] = a1; sa[wave][2][lane] = a2; sa[wave][3][lane] = a3;
    __syncthreads();
    if (wave == 0) {
        const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float w0 = (sl[0] > 0.0f) ? __expf(sm[0] - gm) : 0.0f;
        const float w1 = (sl[1] > 0.0f) ? __expf(sm[1] - gm) : 0.0f;
        const float w2 = (sl[2] > 0.0f) ? __expf(sm[2] - gm) : 0.0f;
        const float w3 = (sl[3] > 0.0f) ? __expf(sm[3] - gm) : 0.0f;
        const float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        auto qstore = [&](int j, int off) {
            const float val = (sa[0][j][lane] * w0 + sa[1][j][lane] * w1 + sa[2][j][lane] * w2 + sa[3][j][lane] * w3) * inv_l;
            const float am = nc_amax32(fabsf(val));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv = __float2int_rn(val * id);
            const int idx = h * 256 + off + lane;
            aq_att[idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if ((lane & 31) == 0) as_att[idx >> 5] = d;
        };
        qstore(0,   0); qstore(1,  64);
        qstore(2, 128); qstore(3, 192);
    }
}

} // namespace nc
