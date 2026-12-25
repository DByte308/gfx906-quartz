// NemoChonk (Mistral 5 Nano 95B-A7B) HIP kernels for gfx906 (MI50).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

namespace nc {

__device__ __forceinline__ float nc_bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}

__device__ __forceinline__ uint16_t nc_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Exact GGML_E8M0_TO_FP32_HALF(x): returns 0.5 * 2^(x - 127) = 2^(x - 128).
__device__ __forceinline__ float nc_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t) (x - 1) << 23);
    return __uint_as_float(bits);
}

// Doubled E2M1 table (exact ggml kvalues_fp4): [-12, +12] int8.
__device__ __constant__ int8_t NC_FP4_LUT[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __forceinline__ float nc_relu_sqr_clamp16(float x) {
    if (x <= 0.0f) return 0.0f;
    float a = 16.0f * tanhf(x * 0.0625f);
    return a * a;
}

__device__ __forceinline__ float nc_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float nc_softplus(float x) {
    return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float nc_exp2f(float x) {
#if defined(__gfx906__)
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ int32_t nc_wsum64_i32(int32_t v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}

__device__ __forceinline__ float nc_wsum64(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}

__device__ __forceinline__ float nc_wmax64(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 64));
    return v;
}

__device__ __forceinline__ float nc_wsum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float nc_amax32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

// ---- Embedding & 3-stream Hyper-Connections ----

// Repeat BF16 token embedding into 3 residual streams: streams[m][3][D] (row-major [m*3 + s][d])
__global__ void k_nc_embd_init_bf16(const uint16_t * __restrict__ emb_w,
                                    const int32_t * __restrict__ toks,
                                    float * __restrict__ streams, int D, int m,
                                    const float * __restrict__ img_embd = nullptr,
                                    const int32_t * __restrict__ irow = nullptr) {
    const int row = blockIdx.x;
    if (row >= m) return;
    float * s0 = streams + (size_t) (row * 3 + 0) * D;
    float * s1 = streams + (size_t) (row * 3 + 1) * D;
    float * s2 = streams + (size_t) (row * 3 + 2) * D;
    const int ir = irow ? irow[row] : -1;
    if (ir >= 0 && img_embd) {
        const float * isrc = img_embd + (size_t) ir * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float v = isrc[d];
            s0[d] = v; s1[d] = v; s2[d] = v;
        }
        return;
    }
    const int tok = toks[row];
    const uint16_t * src = emb_w + (size_t) tok * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = nc_bf16_to_f32(src[d]);
        s0[d] = v; s1[d] = v; s2[d] = v;
    }
}

// Single-stream BF16 embedding lookup (for MTP head)
__global__ void k_nc_embd_bf16(const uint16_t * __restrict__ emb_w,
                               const int32_t * __restrict__ toks,
                               float * __restrict__ out, int D, int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const uint16_t * src = emb_w + (size_t) toks[row] * D;
    float * dst = out + (size_t) row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = nc_bf16_to_f32(src[d]);
}

// Fused dual HC read + RMSNorm (+ optional lossless per-row INT8 quant): reads streams[3][D] ONCE in registers!
__global__ void __launch_bounds__(256) k_nc_hc_read2_rmsnorm(
        const float * __restrict__ streams,
        const float * __restrict__ hc_w0, const float * __restrict__ norm_w0, float * __restrict__ out0,
        const float * __restrict__ hc_w1, const float * __restrict__ norm_w1, float * __restrict__ out1,
        int D, float eps, int m,
        int8_t * __restrict__ q0 = nullptr, float * __restrict__ qs0 = nullptr,
        int8_t * __restrict__ q1 = nullptr, float * __restrict__ qs1 = nullptr) {
    __shared__ float s_sum0[4], s_sum1[4], s_max0[4], s_max1[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float a0 = hc_w0[0], a1 = hc_w0[1], a2 = hc_w0[2];
    const float b0 = hc_w1[0], b1 = hc_w1[1], b2 = hc_w1[2];
    const float4 * s0 = (const float4 *) (streams + (size_t) (row * 3 + 0) * D);
    const float4 * s1 = (const float4 *) (streams + (size_t) (row * 3 + 1) * D);
    const float4 * s2 = (const float4 *) (streams + (size_t) (row * 3 + 2) * D);
    const float4 * nw0 = (const float4 *) norm_w0;
    const float4 * nw1 = (const float4 *) norm_w1;
    float4 * d0 = out0 ? (float4 *) (out0 + (size_t) row * D) : nullptr;
    float4 * d1 = out1 ? (float4 *) (out1 + (size_t) row * D) : nullptr;
    const int D4 = D >> 2;
    float ss0 = 0.0f, ss1 = 0.0f;
    if (D4 <= 768) {
        float4 r_v0[3], r_v1[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int d = tid + j * 256;
            if (d < D4) {
                const float4 x0 = s0[d], x1 = s1[d], x2 = s2[d];
                const float4 v0 = make_float4(a0*x0.x + a1*x1.x + a2*x2.x, a0*x0.y + a1*x1.y + a2*x2.y,
                                              a0*x0.z + a1*x1.z + a2*x2.z, a0*x0.w + a1*x1.w + a2*x2.w);
                const float4 v1 = make_float4(b0*x0.x + b1*x1.x + b2*x2.x, b0*x0.y + b1*x1.y + b2*x2.y,
                                              b0*x0.z + b1*x1.z + b2*x2.z, b0*x0.w + b1*x1.w + b2*x2.w);
                r_v0[j] = v0;
                r_v1[j] = v1;
                ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
                ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
            }
        }
        ss0 = nc_wsum64(ss0); ss1 = nc_wsum64(ss1);
        if (lane == 0) { s_sum0[wave] = ss0; s_sum1[wave] = ss1; }
        __syncthreads();
        const float inv0 = rsqrtf((s_sum0[0] + s_sum0[1] + s_sum0[2] + s_sum0[3]) / (float) D + eps);
        const float inv1 = rsqrtf((s_sum1[0] + s_sum1[1] + s_sum1[2] + s_sum1[3]) / (float) D + eps);
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int d = tid + j * 256;
            if (d < D4) {
                float4 v0 = r_v0[j], v1 = r_v1[j];
                const float4 n0 = nw0[d], n1 = nw1[d];
                v0.x *= inv0 * n0.x; v0.y *= inv0 * n0.y; v0.z *= inv0 * n0.z; v0.w *= inv0 * n0.w;
                v1.x *= inv1 * n1.x; v1.y *= inv1 * n1.y; v1.z *= inv1 * n1.z; v1.w *= inv1 * n1.w;
                if (d0) d0[d] = v0;
                if (d1) d1[d] = v1;
                if (q0) {
                    r_v0[j] = v0;
                    am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
                }
                if (q1) {
                    r_v1[j] = v1;
                    am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                }
            }
        }
        if (q0 || q1) {
            if (q0) am0 = nc_wmax64(am0);
            if (q1) am1 = nc_wmax64(am1);
            if (lane == 0) {
                if (q0) s_max0[wave] = am0;
                if (q1) s_max1[wave] = am1;
            }
            __syncthreads();
            auto pack4 = [](float4 v, float sc) -> uint32_t {
                int i0 = __float2int_rn(v.x * sc); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
                int i1 = __float2int_rn(v.y * sc); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
                int i2 = __float2int_rn(v.z * sc); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
                int i3 = __float2int_rn(v.w * sc); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
                return ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                       (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
            };
            if (q0) {
                const float gm0 = fmaxf(fmaxf(s_max0[0], s_max0[1]), fmaxf(s_max0[2], s_max0[3]));
                const float id0 = gm0 > 0.0f ? (127.0f / gm0) : 0.0f;
                if (tid == 0) qs0[row] = gm0 / 127.0f;
                uint32_t * dq0 = (uint32_t *) (q0 + (size_t) row * D);
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int d = tid + j * 256;
                    if (d < D4) dq0[d] = pack4(r_v0[j], id0);
                }
            }
            if (q1) {
                const float gm1 = fmaxf(fmaxf(s_max1[0], s_max1[1]), fmaxf(s_max1[2], s_max1[3]));
                const float id1 = gm1 > 0.0f ? (127.0f / gm1) : 0.0f;
                if (tid == 0) qs1[row] = gm1 / 127.0f;
                uint32_t * dq1 = (uint32_t *) (q1 + (size_t) row * D);
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int d = tid + j * 256;
                    if (d < D4) dq1[d] = pack4(r_v1[j], id1);
                }
            }
        }
        return;
    }
    for (int d = tid; d < D4; d += 256) {
        const float4 x0 = s0[d], x1 = s1[d], x2 = s2[d];
        const float4 v0 = make_float4(a0*x0.x + a1*x1.x + a2*x2.x, a0*x0.y + a1*x1.y + a2*x2.y,
                                      a0*x0.z + a1*x1.z + a2*x2.z, a0*x0.w + a1*x1.w + a2*x2.w);
        const float4 v1 = make_float4(b0*x0.x + b1*x1.x + b2*x2.x, b0*x0.y + b1*x1.y + b2*x2.y,
                                      b0*x0.z + b1*x1.z + b2*x2.z, b0*x0.w + b1*x1.w + b2*x2.w);
        d0[d] = v0; d1[d] = v1;
        ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
        ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    }
    ss0 = nc_wsum64(ss0); ss1 = nc_wsum64(ss1);
    if (lane == 0) { s_sum0[wave] = ss0; s_sum1[wave] = ss1; }
    __syncthreads();
    const float inv0 = rsqrtf((s_sum0[0] + s_sum0[1] + s_sum0[2] + s_sum0[3]) / (float) D + eps);
    const float inv1 = rsqrtf((s_sum1[0] + s_sum1[1] + s_sum1[2] + s_sum1[3]) / (float) D + eps);
    for (int d = tid; d < D4; d += 256) {
        float4 v0 = d0[d], v1 = d1[d];
        const float4 n0 = nw0[d], n1 = nw1[d];
        v0.x *= inv0 * n0.x; v0.y *= inv0 * n0.y; v0.z *= inv0 * n0.z; v0.w *= inv0 * n0.w;
        v1.x *= inv1 * n1.x; v1.y *= inv1 * n1.y; v1.z *= inv1 * n1.z; v1.w *= inv1 * n1.w;
        d0[d] = v0; d1[d] = v1;
    }
}

// Read 3 streams with constant weights w[3] and apply RMSNorm(norm_w, eps) -> out[m][D] (+ optional row INT8 quant)
__global__ void __launch_bounds__(256) k_nc_hc_read_rmsnorm(
        const float * __restrict__ streams,
        const float * __restrict__ hc_w,
        const float * __restrict__ norm_w,
        float * __restrict__ out,
        int D, float eps, int m,
        int8_t * __restrict__ q0 = nullptr, float * __restrict__ qs0 = nullptr) {
    __shared__ float s_sum[4], s_max[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const float4 * s0 = (const float4 *) (streams + (size_t) (row * 3 + 0) * D);
    const float4 * s1 = (const float4 *) (streams + (size_t) (row * 3 + 1) * D);
    const float4 * s2 = (const float4 *) (streams + (size_t) (row * 3 + 2) * D);
    const float4 * nw = (const float4 *) norm_w;
    float4 * dst = out ? (float4 *) (out + (size_t) row * D) : nullptr;
    const int D4 = D >> 2;
    float ss = 0.0f;
    if (D4 <= 768) {
        float4 r_v[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int d = tid + j * 256;
            if (d < D4) {
                const float4 a = s0[d], b = s1[d], c = s2[d];
                const float4 v = make_float4(w0*a.x + w1*b.x + w2*c.x, w0*a.y + w1*b.y + w2*c.y,
                                             w0*a.z + w1*b.z + w2*c.z, w0*a.w + w1*b.w + w2*c.w);
                r_v[j] = v;
                ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
            }
        }
        ss = nc_wsum64(ss);
        if (lane == 0) s_sum[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float) D + eps);
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int d = tid + j * 256;
            if (d < D4) {
                float4 v = r_v[j]; const float4 n = nw[d];
                v.x *= inv * n.x; v.y *= inv * n.y; v.z *= inv * n.z; v.w *= inv * n.w;
                if (dst) dst[d] = v;
                if (q0) {
                    r_v[j] = v;
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            }
        }
        if (q0) {
            am = nc_wmax64(am);
            if (lane == 0) s_max[wave] = am;
            __syncthreads();
            const float gm = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            const float id = gm > 0.0f ? (127.0f / gm) : 0.0f;
            if (tid == 0) qs0[row] = gm / 127.0f;
            uint32_t * dq = (uint32_t *) (q0 + (size_t) row * D);
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int d = tid + j * 256;
                if (d < D4) {
                    const float4 v = r_v[j];
                    int i0 = __float2int_rn(v.x * id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
                    int i1 = __float2int_rn(v.y * id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
                    int i2 = __float2int_rn(v.z * id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
                    int i3 = __float2int_rn(v.w * id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
                    dq[d] = ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                            (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
                }
            }
        }
        return;
    }
    for (int d = tid; d < D4; d += 256) {
        const float4 a = s0[d], b = s1[d], c = s2[d];
        float4 v;
        v.x = w0 * a.x + w1 * b.x + w2 * c.x;
        v.y = w0 * a.y + w1 * b.y + w2 * c.y;
        v.z = w0 * a.z + w1 * b.z + w2 * c.z;
        v.w = w0 * a.w + w1 * b.w + w2 * c.w;
        dst[d] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) s_sum[wave] = ss;
    __syncthreads();
    const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    const float inv = rsqrtf(tot / (float) D + eps);
    for (int d = tid; d < D4; d += 256) {
        float4 v = dst[d];
        const float4 n = nw[d];
        v.x *= inv * n.x; v.y *= inv * n.y; v.z *= inv * n.z; v.w *= inv * n.w;
        dst[d] = v;
    }
}

// Write update[m][D] back into 3 streams: streams_new[i] = sum_j mix[j + i*3]*streams[j] + w[i]*upd (float4 vectorized)
__global__ void __launch_bounds__(256) k_nc_hc_write(
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_w,
        const float * __restrict__ upd,
        int D, int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2];
    const float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5];
    const float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8];
    float4 * s0 = (float4 *) (streams + (size_t) (row * 3 + 0) * D);
    float4 * s1 = (float4 *) (streams + (size_t) (row * 3 + 1) * D);
    float4 * s2 = (float4 *) (streams + (size_t) (row * 3 + 2) * D);
    const float4 * u = (const float4 *) (upd + (size_t) row * D);
    const int D4 = D >> 2;
    for (int d = threadIdx.x; d < D4; d += 256) {
        const float4 x0 = s0[d], x1 = s1[d], x2 = s2[d], uv = u[d];
        s0[d] = make_float4(m00*x0.x + m01*x1.x + m02*x2.x + w0*uv.x,
                            m00*x0.y + m01*x1.y + m02*x2.y + w0*uv.y,
                            m00*x0.z + m01*x1.z + m02*x2.z + w0*uv.z,
                            m00*x0.w + m01*x1.w + m02*x2.w + w0*uv.w);
        s1[d] = make_float4(m10*x0.x + m11*x1.x + m12*x2.x + w1*uv.x,
                            m10*x0.y + m11*x1.y + m12*x2.y + w1*uv.y,
                            m10*x0.z + m11*x1.z + m12*x2.z + w1*uv.z,
                            m10*x0.w + m11*x1.w + m12*x2.w + w1*uv.w);
        s2[d] = make_float4(m20*x0.x + m21*x1.x + m22*x2.x + w2*uv.x,
                            m20*x0.y + m21*x1.y + m22*x2.y + w2*uv.y,
                            m20*x0.z + m21*x1.z + m22*x2.z + w2*uv.z,
                            m20*x0.w + m21*x1.w + m22*x2.w + w2*uv.w);
    }
}

// Fused HC write + next HC read(s) + RMSNorm(s) in ONE pass over K.streams (eliminates 79x full K.streams reads!)
__global__ void __launch_bounds__(256) k_nc_hc_write_read_rmsnorm(
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_w,
        const float * __restrict__ upd,
        const float * __restrict__ r1, const float * __restrict__ nw1, float * __restrict__ out1,
        const float * __restrict__ r2, const float * __restrict__ nw2, float * __restrict__ out2,
        int D, float eps, int m,
        int8_t * __restrict__ q1 = nullptr, float * __restrict__ qs1 = nullptr,
        int8_t * __restrict__ q2 = nullptr, float * __restrict__ qs2 = nullptr) {
    __shared__ float s_sum1[4], s_sum2[4], s_max1[4], s_max2[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2];
    const float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5];
    const float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8];
    const float a0 = r1[0], a1 = r1[1], a2 = r1[2];
    const float b0 = r2 ? r2[0] : 0.0f, b1 = r2 ? r2[1] : 0.0f, b2 = r2 ? r2[2] : 0.0f;
    float4 * s0 = (float4 *) (streams + (size_t) (row * 3 + 0) * D);
    float4 * s1 = (float4 *) (streams + (size_t) (row * 3 + 1) * D);
    float4 * s2 = (float4 *) (streams + (size_t) (row * 3 + 2) * D);
    const float4 * u = (const float4 *) (upd + (size_t) row * D);
    float4 * d1 = out1 ? (float4 *) (out1 + (size_t) row * D) : nullptr;
    float4 * d2 = (r2 && out2) ? (float4 *) (out2 + (size_t) row * D) : nullptr;
    const int D4 = D >> 2;
    float ss1 = 0.0f, ss2 = 0.0f;
    // Fast register-buffered path for D <= 3072 (D4 <= 768 = 3 float4s/thread -> zero d1/d2 HBM round-trip!)
    if (D4 <= 768) {
        float4 r_v1[3], r_v2[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int d = tid + j * 256;
            if (d < D4) {
                const float4 x0 = s0[d], x1 = s1[d], x2 = s2[d], uv = u[d];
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
                s0[d] = y0; s1[d] = y1; s2[d] = y2;
                const float4 v1 = make_float4(a0*y0.x + a1*y1.x + a2*y2.x, a0*y0.y + a1*y1.y + a2*y2.y,
                                              a0*y0.z + a1*y1.z + a2*y2.z, a0*y0.w + a1*y1.w + a2*y2.w);
                r_v1[j] = v1;
                ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
                if (r2) {
                    const float4 v2 = make_float4(b0*y0.x + b1*y1.x + b2*y2.x, b0*y0.y + b1*y1.y + b2*y2.y,
                                                  b0*y0.z + b1*y1.z + b2*y2.z, b0*y0.w + b1*y1.w + b2*y2.w);
                    r_v2[j] = v2;
                    ss2 += v2.x*v2.x + v2.y*v2.y + v2.z*v2.z + v2.w*v2.w;
                }
            }
        }
        ss1 = nc_wsum64(ss1);
        if (r2) ss2 = nc_wsum64(ss2);
        if (lane == 0) { s_sum1[wave] = ss1; if (r2) s_sum2[wave] = ss2; }
        __syncthreads();
        const float inv1 = rsqrtf((s_sum1[0] + s_sum1[1] + s_sum1[2] + s_sum1[3]) / (float) D + eps);
        const float inv2 = r2 ? rsqrtf((s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3]) / (float) D + eps) : 0.0f;
        const float4 * n1 = (const float4 *) nw1;
        const float4 * n2 = r2 ? (const float4 *) nw2 : nullptr;
        float am1 = 0.0f, am2 = 0.0f;
        const bool do_q2 = (r2 && q2);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int d = tid + j * 256;
            if (d < D4) {
                float4 v1 = r_v1[j]; const float4 g1 = n1[d];
                v1.x *= inv1 * g1.x; v1.y *= inv1 * g1.y; v1.z *= inv1 * g1.z; v1.w *= inv1 * g1.w;
                if (d1) d1[d] = v1;
                if (q1) {
                    r_v1[j] = v1;
                    am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                }
                if (r2 && (d2 || q2)) {
                    float4 v2 = r_v2[j]; const float4 g2 = n2[d];
                    v2.x *= inv2 * g2.x; v2.y *= inv2 * g2.y; v2.z *= inv2 * g2.z; v2.w *= inv2 * g2.w;
                    if (d2) d2[d] = v2;
                    if (q2) {
                        r_v2[j] = v2;
                        am2 = fmaxf(am2, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
                    }
                }
            }
        }
        if (q1 || do_q2) {
            if (q1) am1 = nc_wmax64(am1);
            if (do_q2) am2 = nc_wmax64(am2);
            if (lane == 0) {
                if (q1) s_max1[wave] = am1;
                if (do_q2) s_max2[wave] = am2;
            }
            __syncthreads();
            auto pack4 = [](float4 v, float sc) -> uint32_t {
                int i0 = __float2int_rn(v.x * sc); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
                int i1 = __float2int_rn(v.y * sc); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
                int i2 = __float2int_rn(v.z * sc); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
                int i3 = __float2int_rn(v.w * sc); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
                return ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                       (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
            };
            if (q1) {
                const float gm1 = fmaxf(fmaxf(s_max1[0], s_max1[1]), fmaxf(s_max1[2], s_max1[3]));
                const float id1 = gm1 > 0.0f ? (127.0f / gm1) : 0.0f;
                if (tid == 0) qs1[row] = gm1 / 127.0f;
                uint32_t * dq1 = (uint32_t *) (q1 + (size_t) row * D);
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int d = tid + j * 256;
                    if (d < D4) dq1[d] = pack4(r_v1[j], id1);
                }
            }
            if (do_q2) {
                const float gm2 = fmaxf(fmaxf(s_max2[0], s_max2[1]), fmaxf(s_max2[2], s_max2[3]));
                const float id2 = gm2 > 0.0f ? (127.0f / gm2) : 0.0f;
                if (tid == 0) qs2[row] = gm2 / 127.0f;
                uint32_t * dq2 = (uint32_t *) (q2 + (size_t) row * D);
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int d = tid + j * 256;
                    if (d < D4) dq2[d] = pack4(r_v2[j], id2);
                }
            }
        }
        return;
    }
    for (int d = tid; d < D4; d += 256) {
        const float4 x0 = s0[d], x1 = s1[d], x2 = s2[d], uv = u[d];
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
        s0[d] = y0; s1[d] = y1; s2[d] = y2;
        const float4 v1 = make_float4(a0*y0.x + a1*y1.x + a2*y2.x, a0*y0.y + a1*y1.y + a2*y2.y,
                                      a0*y0.z + a1*y1.z + a2*y2.z, a0*y0.w + a1*y1.w + a2*y2.w);
        d1[d] = v1;
        ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
        if (r2) {
            const float4 v2 = make_float4(b0*y0.x + b1*y1.x + b2*y2.x, b0*y0.y + b1*y1.y + b2*y2.y,
                                          b0*y0.z + b1*y1.z + b2*y2.z, b0*y0.w + b1*y1.w + b2*y2.w);
            d2[d] = v2;
            ss2 += v2.x*v2.x + v2.y*v2.y + v2.z*v2.z + v2.w*v2.w;
        }
    }
    ss1 = nc_wsum64(ss1);
    if (r2) ss2 = nc_wsum64(ss2);
    if (lane == 0) { s_sum1[wave] = ss1; if (r2) s_sum2[wave] = ss2; }
    __syncthreads();
    const float inv1 = rsqrtf((s_sum1[0] + s_sum1[1] + s_sum1[2] + s_sum1[3]) / (float) D + eps);
    const float inv2 = r2 ? rsqrtf((s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3]) / (float) D + eps) : 0.0f;
    const float4 * n1 = (const float4 *) nw1;
    const float4 * n2 = r2 ? (const float4 *) nw2 : nullptr;
    for (int d = tid; d < D4; d += 256) {
        float4 v1 = d1[d]; const float4 g1 = n1[d];
        v1.x *= inv1 * g1.x; v1.y *= inv1 * g1.y; v1.z *= inv1 * g1.z; v1.w *= inv1 * g1.w;
        d1[d] = v1;
        if (r2) {
            float4 v2 = d2[d]; const float4 g2 = n2[d];
            v2.x *= inv2 * g2.x; v2.y *= inv2 * g2.y; v2.z *= inv2 * g2.z; v2.w *= inv2 * g2.w;
            d2[d] = v2;
        }
    }
}

// Fused RMSNorm(in[m][N]) + slice [c_off .. c_off + dl) + F32->F16 directly into out_f16[m][dl]
// Eliminates hipMemcpy2DAsync (m tiny SDMA copies!) + k_nc_f32_to_f16 before ffn_latent_up!
__global__ void __launch_bounds__(256) k_nc_rmsnorm_slice_f16(
        const float * __restrict__ in,
        const float * __restrict__ norm_w,
        __half * __restrict__ out_f16,
        int N, int c_off, int dl, float eps, int m) {
    __shared__ float s_sum[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float * src = in + (size_t) row * N;
    float ss = 0.0f;
    for (int d = tid; d < N; d += 256) {
        const float v = src[d];
        ss += v * v;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) s_sum[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float) N + eps);
    __half * dst = out_f16 + (size_t) row * dl;
    for (int d = tid; d < dl; d += 256) {
        const int col = c_off + d;
        dst[d] = __float2half_rn(src[col] * inv * norm_w[col]);
    }
}

// Standard RMSNorm: out[m][D] = in[m][D] * rsqrt(mean(in^2) + eps) * norm_w[D]
__global__ void k_nc_rmsnorm(const float * __restrict__ in,
                             const float * __restrict__ norm_w,
                             float * __restrict__ out, int D, float eps, int m) {
    __shared__ float s_sum[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float * src = in + (size_t) row * D;
    float * dst = out + (size_t) row * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float v = src[d];
        ss += v * v;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) s_sum[wave] = ss;
    __syncthreads();
    const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    const float inv = rsqrtf(tot / (float) D + eps);
    for (int d = tid; d < D; d += blockDim.x) dst[d] = src[d] * inv * norm_w[d];
}

// Standard LayerNorm (mean + var + weight + bias): used by DSA indexer_q_norm / indexer_k_norm (supports in == out)
__global__ void k_nc_layernorm(const float * in,
                               const float * __restrict__ w,
                               const float * __restrict__ b,
                               float * out, int D, float eps, int m) {
    __shared__ float s_m[4], s_v[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float * src = in + (size_t) row * D;
    float * dst = out + (size_t) row * D;
    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += src[d];
    sum = nc_wsum64(sum);
    if (lane == 0) s_m[wave] = sum;
    __syncthreads();
    const float mean = (s_m[0] + s_m[1] + s_m[2] + s_m[3]) / (float) D;
    float var = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float diff = src[d] - mean;
        var += diff * diff;
    }
    var = nc_wsum64(var);
    if (lane == 0) s_v[wave] = var;
    __syncthreads();
    const float inv = rsqrtf((s_v[0] + s_v[1] + s_v[2] + s_v[3]) / (float) D + eps);
    for (int d = tid; d < D; d += blockDim.x) {
        const float wb = w ? w[d] : 1.0f;
        const float bb = b ? b[d] : 0.0f;
        dst[d] = (src[d] - mean) * inv * wb + bb;
    }
}

__global__ void k_nc_f32_to_bf16(const float * __restrict__ src, uint16_t * __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = nc_f32_to_bf16(src[i]);
}

__global__ void k_nc_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (i < n4) {
        const float4 v = ((const float4 *) src)[i];
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        ((__half2 *) dst)[i * 2 + 0] = h0;
        ((__half2 *) dst)[i * 2 + 1] = h1;
    }
    const int tail = (n4 << 2) + i;
    if (tail < n) dst[tail] = __float2half_rn(src[tail]);
}

template <bool ACC>
__global__ void k_nc_f16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (i < n4) {
        const __half2 h0 = ((const __half2 *) src)[i * 2 + 0];
        const __half2 h1 = ((const __half2 *) src)[i * 2 + 1];
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        if constexpr (ACC) {
            float4 cur = ((float4 *) dst)[i];
            cur.x += f0.x; cur.y += f0.y; cur.z += f1.x; cur.w += f1.y;
            ((float4 *) dst)[i] = cur;
        } else {
            ((float4 *) dst)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    }
    const int tail = (n4 << 2) + i;
    if (tail < n) {
        const float v = __half2float(src[tail]);
        if constexpr (ACC) dst[tail] += v;
        else dst[tail] = v;
    }
}

__global__ void k_nc_bf16_to_f16_inplace(uint16_t * __restrict__ data, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n8 = n >> 3;
    if (i < n8) {
        const uint4 w = ((const uint4 *) data)[i];
        __half2 * d2 = (__half2 *) data + i * 4;
        d2[0] = __floats2half2_rn(nc_bf16_to_f32(w.x & 0xffffu), nc_bf16_to_f32(w.x >> 16));
        d2[1] = __floats2half2_rn(nc_bf16_to_f32(w.y & 0xffffu), nc_bf16_to_f32(w.y >> 16));
        d2[2] = __floats2half2_rn(nc_bf16_to_f32(w.z & 0xffffu), nc_bf16_to_f32(w.z >> 16));
        d2[3] = __floats2half2_rn(nc_bf16_to_f32(w.w & 0xffffu), nc_bf16_to_f32(w.w >> 16));
    }
    const size_t tail = (n8 << 3) + i;
    if (tail < n) ((__half *) data)[tail] = __float2half_rn(nc_bf16_to_f32(data[tail]));
}

__global__ void k_nc_bf16_to_f16(const uint16_t * __restrict__ src, __half * __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = n >> 3;
    if (i < n8) {
        const uint4 w = ((const uint4 *) src)[i];
        __half2 * d2 = (__half2 *) dst + i * 4;
        d2[0] = __floats2half2_rn(nc_bf16_to_f32(w.x & 0xffffu), nc_bf16_to_f32(w.x >> 16));
        d2[1] = __floats2half2_rn(nc_bf16_to_f32(w.y & 0xffffu), nc_bf16_to_f32(w.y >> 16));
        d2[2] = __floats2half2_rn(nc_bf16_to_f32(w.z & 0xffffu), nc_bf16_to_f32(w.z >> 16));
        d2[3] = __floats2half2_rn(nc_bf16_to_f32(w.w & 0xffffu), nc_bf16_to_f32(w.w >> 16));
    }
    const int tail = (n8 << 3) + i;
    if (tail < n) dst[tail] = __float2half_rn(nc_bf16_to_f32(src[tail]));
}

__global__ void k_nc_add_inplace(float * __restrict__ dst, const float * __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_nc_concat2(const float * __restrict__ a, const float * __restrict__ b,
                             float * __restrict__ out, int D, int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    float * dst = out + (size_t) row * (2 * D);
    const float * sa = a + (size_t) row * D;
    const float * sb = b + (size_t) row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = sa[d];
        dst[D + d] = sb[d];
    }
}

// ---- Q8_0 Activation Quantization (for native MXFP4 sdot4 matmul) ----

__global__ void k_nc_quant_q8(const float * __restrict__ x,
                              int8_t * __restrict__ q, float * __restrict__ s,
                              int K, int m) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = K >> 5;
    if (row >= m || blk >= nblk) return;
    const float v = x[(size_t) row * K + (blk << 5) + lane];
    const float amax = nc_amax32(fabsf(v));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int iv = __float2int_rn(v * id);
    iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
    q[(size_t) row * K + (blk << 5) + lane] = (int8_t) iv;
    if (lane == 0) s[(size_t) row * nblk + blk] = d;
}

// Native gfx906 v_dot2_f32_f16 (fdot2) FP16 GEMV (1 row/wave, 4 VALU ops per 8 elements!)
typedef __fp16 nc_h2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float nc_fdot2_u4(const float4 a0, const float4 a1, const uint4 wv, float sum) {
    const nc_h2_t h0 = {(__fp16) a0.x, (__fp16) a0.y};
    const nc_h2_t h1 = {(__fp16) a0.z, (__fp16) a0.w};
    const nc_h2_t h2 = {(__fp16) a1.x, (__fp16) a1.y};
    const nc_h2_t h3 = {(__fp16) a1.z, (__fp16) a1.w};
    union { uint32_t u; nc_h2_t h; } u0 = {wv.x}, u1 = {wv.y}, u2 = {wv.z}, u3 = {wv.w};
    sum = __builtin_amdgcn_fdot2(h0, u0.h, sum, false);
    sum = __builtin_amdgcn_fdot2(h1, u1.h, sum, false);
    sum = __builtin_amdgcn_fdot2(h2, u2.h, sum, false);
    sum = __builtin_amdgcn_fdot2(h3, u3.h, sum, false);
    return sum;
}

__device__ __forceinline__ float nc_fdot2_u4_h(const uint4 av, const uint4 wv, float sum) {
    union { uint32_t u; nc_h2_t h; } a0 = {av.x}, a1 = {av.y}, a2 = {av.z}, a3 = {av.w};
    union { uint32_t u; nc_h2_t h; } w0 = {wv.x}, w1 = {wv.y}, w2 = {wv.z}, w3 = {wv.w};
    sum = __builtin_amdgcn_fdot2(a0.h, w0.h, sum, false);
    sum = __builtin_amdgcn_fdot2(a1.h, w1.h, sum, false);
    sum = __builtin_amdgcn_fdot2(a2.h, w2.h, sum, false);
    sum = __builtin_amdgcn_fdot2(a3.h, w3.h, sum, false);
    return sum;
}

template <bool ACC = false, bool ACT = false>
__global__ void __launch_bounds__(256) k_nc_gemv_f16(
        const float * __restrict__ A,
        const __half * __restrict__ W,
        float * __restrict__ C,
        int K, int N, int m, float scale = 1.0f) {
    const int row = blockIdx.y;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (row >= m || n >= N) return;
    const float * a = A + (size_t) row * K;
    const __half * w = W + (size_t) n * K;
    float sum = 0.0f;
    const bool aligned = ((((uintptr_t) w | (uintptr_t) a) & 15u) == 0) && ((K & 7) == 0);
    if (aligned) {
        const int k8 = K >> 3;
        const uint4 * w4 = (const uint4 *) w;
        const float4 * a4 = (const float4 *) a;
        #pragma unroll 2
        for (int i = lane; i < k8; i += 64)
            sum = nc_fdot2_u4(a4[i * 2 + 0], a4[i * 2 + 1], w4[i], sum);
    } else {
        for (int k = lane; k < K; k += 64)
            sum = __builtin_fmaf(a[k], __half2float(w[k]), sum);
    }
    sum = nc_wsum64(sum) * scale;
    if constexpr (ACT) sum = nc_relu_sqr_clamp16(sum);
    if (lane == 0) {
        if constexpr (ACC) C[(size_t) row * N + n] += sum;
        else               C[(size_t) row * N + n]  = sum;
    }
}

template <bool ACC = false, bool ACT = false>
__global__ void __launch_bounds__(256) k_nc_gemv_q8(
        const float * __restrict__ A,
        const int8_t * __restrict__ Wq,
        const __half * __restrict__ Ws,
        float * __restrict__ C,
        int K, int N, int m, float scale = 1.0f) {
    const int row = blockIdx.y;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (row >= m || n >= N) return;
    const float * a = A + (size_t) row * K;
    const int8_t * wq = Wq + (size_t) n * K;
    const __half * ws = Ws + (size_t) n * (K >> 5);
    float sum = 0.0f;
    const int nblk = K >> 5;
    if ((K & 31) == 0 && ((((uintptr_t) a | (uintptr_t) wq) & 3u) == 0)) {
        const float4 * a4 = (const float4 *) a;
        const int32_t * w4 = (const int32_t *) wq;
        const int k4 = K >> 2;
        for (int i = lane; i < k4; i += 64) {
            const float d = __half2float(ws[i >> 3]);
            const int32_t p = w4[i];
            const float4 av = a4[i];
            float psum = av.x * (float) (int8_t) (p & 0xFF)
                       + av.y * (float) (int8_t) ((p >> 8) & 0xFF)
                       + av.z * (float) (int8_t) ((p >> 16) & 0xFF)
                       + av.w * (float) (int8_t) ((p >> 24) & 0xFF);
            sum = __builtin_fmaf(psum, d, sum);
        }
    } else {
        for (int k = lane; k < K; k += 64) {
            const float d = __half2float(ws[k >> 5]);
            sum = __builtin_fmaf(a[k], (float) wq[k] * d, sum);
        }
    }
    (void) nblk;
    sum = nc_wsum64(sum) * scale;
    if constexpr (ACT) sum = nc_relu_sqr_clamp16(sum);
    if (lane == 0) {
        if constexpr (ACC) C[(size_t) row * N + n] += sum;
        else               C[(size_t) row * N + n]  = sum;
    }
}

template <bool ACC = false, bool ACT = false>
__global__ void __launch_bounds__(256) k_nc_gemv_f16_32(
        const float * __restrict__ A,
        const __half * __restrict__ W,
        float * __restrict__ C,
        int K, int N, int m, float scale = 1.0f) {
    const int row = blockIdx.y;
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= m || n >= N) return;
    const float * a = A + (size_t) row * K;
    const __half * w = W + (size_t) n * K;
    float sum = 0.0f;
    const bool aligned = ((((uintptr_t) w | (uintptr_t) a) & 15u) == 0) && ((K & 7) == 0);
    if (aligned) {
        const int k8 = K >> 3;
        const uint4 * w4 = (const uint4 *) w;
        const float4 * a4 = (const float4 *) a;
        #pragma unroll 2
        for (int i = lane; i < k8; i += 32)
            sum = nc_fdot2_u4(a4[i * 2 + 0], a4[i * 2 + 1], w4[i], sum);
    } else {
        for (int k = lane; k < K; k += 32)
            sum = __builtin_fmaf(a[k], __half2float(w[k]), sum);
    }
    sum = nc_wsum32(sum) * scale;
    if constexpr (ACT) sum = nc_relu_sqr_clamp16(sum);
    if (lane == 0) {
        if constexpr (ACC) C[(size_t) row * N + n] += sum;
        else               C[(size_t) row * N + n]  = sum;
    }
}

// ---- BF16 & F32 MatMul (1 row/wave, #pragma unroll 2 -> 787 GB/s on MI50, 10 waves/SIMD!) ----

template <bool ACC = false, bool ACT = false>
__global__ void __launch_bounds__(256) k_nc_gemv_bf16(
        const float * __restrict__ A,
        const uint16_t * __restrict__ W,
        float * __restrict__ C,
        int K, int N, int m, float scale = 1.0f) {
    const int row = blockIdx.y;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (row >= m || n >= N) return;
    const float * a = A + (size_t) row * K;
    const uint16_t * w = W + (size_t) n * K;
    float sum = 0.0f;
    const bool aligned = ((((uintptr_t) w | (uintptr_t) a) & 15u) == 0) && ((K & 7) == 0);
    if (aligned) {
        const int k8 = K >> 3;
        const uint4 * w4 = (const uint4 *) w;
        const float4 * a4 = (const float4 *) a;
        #pragma unroll 2
        for (int i = lane; i < k8; i += 64) {
            const uint4 wv = w4[i];
            const float4 a0 = a4[i * 2 + 0];
            const float4 a1 = a4[i * 2 + 1];
            sum = __builtin_fmaf(a0.x, nc_bf16_to_f32(wv.x & 0xffffu), sum);
            sum = __builtin_fmaf(a0.y, nc_bf16_to_f32(wv.x >> 16), sum);
            sum = __builtin_fmaf(a0.z, nc_bf16_to_f32(wv.y & 0xffffu), sum);
            sum = __builtin_fmaf(a0.w, nc_bf16_to_f32(wv.y >> 16), sum);
            sum = __builtin_fmaf(a1.x, nc_bf16_to_f32(wv.z & 0xffffu), sum);
            sum = __builtin_fmaf(a1.y, nc_bf16_to_f32(wv.z >> 16), sum);
            sum = __builtin_fmaf(a1.z, nc_bf16_to_f32(wv.w & 0xffffu), sum);
            sum = __builtin_fmaf(a1.w, nc_bf16_to_f32(wv.w >> 16), sum);
        }
    } else {
        for (int k = lane; k < K; k += 64)
            sum = __builtin_fmaf(a[k], nc_bf16_to_f32(w[k]), sum);
    }
    sum = nc_wsum64(sum) * scale;
    if constexpr (ACT) sum = nc_relu_sqr_clamp16(sum);
    if (lane == 0) {
        if constexpr (ACC) C[(size_t) row * N + n] += sum;
        else               C[(size_t) row * N + n]  = sum;
    }
}

// 32-lane sub-wave BF16 GEMV (8 output rows/block) for small K <= 512 (e.g. lat_up K=192, gdp wo K=384)!
template <bool ACC = false, bool ACT = false>
__global__ void __launch_bounds__(256) k_nc_gemv_bf16_32(
        const float * __restrict__ A,
        const uint16_t * __restrict__ W,
        float * __restrict__ C,
        int K, int N, int m, float scale = 1.0f) {
    const int row = blockIdx.y;
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= m || n >= N) return;
    const float * a = A + (size_t) row * K;
    const uint16_t * w = W + (size_t) n * K;
    float sum = 0.0f;
    const bool aligned = ((((uintptr_t) w | (uintptr_t) a) & 15u) == 0) && ((K & 7) == 0);
    if (aligned) {
        const int k8 = K >> 3;
        const uint4 * w4 = (const uint4 *) w;
        const float4 * a4 = (const float4 *) a;
        #pragma unroll 2
        for (int i = lane; i < k8; i += 32) {
            const uint4 wv = w4[i];
            const float4 a0 = a4[i * 2 + 0];
            const float4 a1 = a4[i * 2 + 1];
            sum = __builtin_fmaf(a0.x, nc_bf16_to_f32(wv.x & 0xffffu), sum);
            sum = __builtin_fmaf(a0.y, nc_bf16_to_f32(wv.x >> 16), sum);
            sum = __builtin_fmaf(a0.z, nc_bf16_to_f32(wv.y & 0xffffu), sum);
            sum = __builtin_fmaf(a0.w, nc_bf16_to_f32(wv.y >> 16), sum);
            sum = __builtin_fmaf(a1.x, nc_bf16_to_f32(wv.z & 0xffffu), sum);
            sum = __builtin_fmaf(a1.y, nc_bf16_to_f32(wv.z >> 16), sum);
            sum = __builtin_fmaf(a1.z, nc_bf16_to_f32(wv.w & 0xffffu), sum);
            sum = __builtin_fmaf(a1.w, nc_bf16_to_f32(wv.w >> 16), sum);
        }
    } else {
        for (int k = lane; k < K; k += 32)
            sum = __builtin_fmaf(a[k], nc_bf16_to_f32(w[k]), sum);
    }
    sum = nc_wsum32(sum) * scale;
    if constexpr (ACT) sum = nc_relu_sqr_clamp16(sum);
    if (lane == 0) {
        if constexpr (ACC) C[(size_t) row * N + n] += sum;
        else               C[(size_t) row * N + n]  = sum;
    }
}

// Fused 6-way GDP input BF16 GEMV (wq, wk, wv, wg, ssm_alpha, ssm_beta all reading the same A[K], m=1)!
__global__ void __launch_bounds__(256) k_nc_gemv_bf16_gdp6(
        const float * __restrict__ A, int K,
        const uint16_t * __restrict__ W0, float * __restrict__ C0, int N0,
        const uint16_t * __restrict__ W1, float * __restrict__ C1, int N1,
        const uint16_t * __restrict__ W2, float * __restrict__ C2, int N2,
        const uint16_t * __restrict__ W3, float * __restrict__ C3, int N3,
        const uint16_t * __restrict__ W4, float * __restrict__ C4, int N4,
        const uint16_t * __restrict__ W5, float * __restrict__ C5, int N5) {
    int g = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const uint16_t * W = nullptr;
    float * C = nullptr;
    if (g < N0) { W = W0; C = C0; }
    else if ((g -= N0) < N1) { W = W1; C = C1; }
    else if ((g -= N1) < N2) { W = W2; C = C2; }
    else if ((g -= N2) < N3) { W = W3; C = C3; }
    else if ((g -= N3) < N4) { W = W4; C = C4; }
    else if ((g -= N4) < N5) { W = W5; C = C5; }
    else return;
    const uint4 * w4 = (const uint4 *) (W + (size_t) g * K);
    const float4 * a4 = (const float4 *) A;
    const int k8 = K >> 3;
    float sum = 0.0f;
    #pragma unroll 2
    for (int i = lane; i < k8; i += 64) {
        const uint4 wv = w4[i];
        const float4 a0 = a4[i * 2 + 0];
        const float4 a1 = a4[i * 2 + 1];
        sum = __builtin_fmaf(a0.x, nc_bf16_to_f32(wv.x & 0xffffu), sum);
        sum = __builtin_fmaf(a0.y, nc_bf16_to_f32(wv.x >> 16), sum);
        sum = __builtin_fmaf(a0.z, nc_bf16_to_f32(wv.y & 0xffffu), sum);
        sum = __builtin_fmaf(a0.w, nc_bf16_to_f32(wv.y >> 16), sum);
        sum = __builtin_fmaf(a1.x, nc_bf16_to_f32(wv.z & 0xffffu), sum);
        sum = __builtin_fmaf(a1.y, nc_bf16_to_f32(wv.z >> 16), sum);
        sum = __builtin_fmaf(a1.z, nc_bf16_to_f32(wv.w & 0xffffu), sum);
        sum = __builtin_fmaf(a1.w, nc_bf16_to_f32(wv.w >> 16), sum);
    }
    sum = nc_wsum64(sum);
    if (lane == 0) C[g] = sum;
}

// Tiled 32x32 BF16 GEMM for prefill (m >= 8): blockDim = (16, 16) = 256 threads, 2x2 output per thread.
template <bool ACC = false>
__global__ void __launch_bounds__(256) k_nc_gemm_bf16(
        const float * __restrict__ A,
        const uint16_t * __restrict__ W,
        float * __restrict__ C,
        int K, int N, int m, float scale = 1.0f) {
    __shared__ float sA[32][33];
    __shared__ float sW[32][33];
    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 32;
    const int col0 = blockIdx.x * 32;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    const int r_ld = tid >> 3;      // 0..31
    const int k_ld = (tid & 7) * 4; // 0, 4, 8, ..., 28

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gr = row0 + r_ld;
        const int gn = col0 + r_ld;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gk = k0 + k_ld + j;
            sA[r_ld][k_ld + j] = (gr < m && gk < K) ? A[(size_t) gr * K + gk] : 0.0f;
            sW[r_ld][k_ld + j] = (gn < N && gk < K) ? nc_bf16_to_f32(W[(size_t) gn * K + gk]) : 0.0f;
        }
        __syncthreads();
        const int r0 = ty * 2, n0 = tx * 2;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float a0 = sA[r0 + 0][k];
            const float a1 = sA[r0 + 1][k];
            const float b0 = sW[n0 + 0][k];
            const float b1 = sW[n0 + 1][k];
            c00 = __builtin_fmaf(a0, b0, c00);
            c01 = __builtin_fmaf(a0, b1, c01);
            c10 = __builtin_fmaf(a1, b0, c10);
            c11 = __builtin_fmaf(a1, b1, c11);
        }
        __syncthreads();
    }
    const int gr0 = row0 + ty * 2, gn0 = col0 + tx * 2;
    auto store = [&](int gr, int gn, float v) {
        if (gr < m && gn < N) {
            v *= scale;
            if constexpr (ACC) C[(size_t) gr * N + gn] += v;
            else               C[(size_t) gr * N + gn]  = v;
        }
    };
    store(gr0 + 0, gn0 + 0, c00);
    store(gr0 + 0, gn0 + 1, c01);
    store(gr0 + 1, gn0 + 0, c10);
    store(gr0 + 1, gn0 + 1, c11);
}

// Tiled 32x32 F32 GEMM for prefill (m >= 8, e.g. ffn_gate_inp): blockDim = (16, 16) = 256 threads.
template <bool ACC = false>
__global__ void __launch_bounds__(256) k_nc_gemm_f32(
        const float * __restrict__ A,
        const float * __restrict__ W,
        float * __restrict__ C,
        int K, int N, int m, float scale = 1.0f) {
    __shared__ float sA[32][33];
    __shared__ float sW[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int row0 = blockIdx.y * 32, col0 = blockIdx.x * 32;
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    const int r_ld = tid >> 3, k_ld = (tid & 7) * 4;
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int gr = row0 + r_ld, gn = col0 + r_ld;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gk = k0 + k_ld + j;
            sA[r_ld][k_ld + j] = (gr < m && gk < K) ? A[(size_t) gr * K + gk] : 0.0f;
            sW[r_ld][k_ld + j] = (gn < N && gk < K) ? W[(size_t) gn * K + gk] : 0.0f;
        }
        __syncthreads();
        const int r0 = ty * 2, n0 = tx * 2;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float a0 = sA[r0 + 0][k], a1 = sA[r0 + 1][k];
            const float b0 = sW[n0 + 0][k], b1 = sW[n0 + 1][k];
            c00 = __builtin_fmaf(a0, b0, c00); c01 = __builtin_fmaf(a0, b1, c01);
            c10 = __builtin_fmaf(a1, b0, c10); c11 = __builtin_fmaf(a1, b1, c11);
        }
        __syncthreads();
    }
    const int gr0 = row0 + ty * 2, gn0 = col0 + tx * 2;
    auto store = [&](int gr, int gn, float v) {
        if (gr < m && gn < N) {
            v *= scale;
            if constexpr (ACC) C[(size_t) gr * N + gn] += v;
            else               C[(size_t) gr * N + gn]  = v;
        }
    };
    store(gr0 + 0, gn0 + 0, c00); store(gr0 + 0, gn0 + 1, c01);
    store(gr0 + 1, gn0 + 0, c10); store(gr0 + 1, gn0 + 1, c11);
}

template <bool ACC = false>
__global__ void __launch_bounds__(256) k_nc_gemv_f32(
        const float * __restrict__ A,
        const float * __restrict__ W,
        float * __restrict__ C,
        int K, int N, int m, float scale = 1.0f) {
    const int row = blockIdx.y;
    const int n = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (row >= m || n >= N) return;
    const float * a = A + (size_t) row * K;
    const float * w = W + (size_t) n * K;
    float sum = 0.0f;
    const int k4 = ((((uintptr_t) w | (uintptr_t) a) & 15u) == 0) ? (K >> 2) : 0;
    const float4 * a4 = (const float4 *) a;
    const float4 * w4 = (const float4 *) w;
    #pragma unroll 2
    for (int i = lane; i < k4; i += 64) {
        const float4 av = a4[i], wv = w4[i];
        sum = __builtin_fmaf(av.x, wv.x, sum);
        sum = __builtin_fmaf(av.y, wv.y, sum);
        sum = __builtin_fmaf(av.z, wv.z, sum);
        sum = __builtin_fmaf(av.w, wv.w, sum);
    }
    for (int k = (k4 << 2) + lane; k < K; k += 64)
        sum = __builtin_fmaf(a[k], w[k], sum);
    sum = nc_wsum64(sum) * scale;
    if (lane == 0) {
        if constexpr (ACC) C[(size_t) row * N + n] += sum;
        else               C[(size_t) row * N + n]  = sum;
    }
}

// ---- Native MXFP4 x Q8_0 v_dot4_i32_i8 (sdot4) MoE Expert Kernels ----

// 4-byte SIMD v_perm_b32 E2M1 doubled-int8 unpack (8 VALU ops instead of 28 -> 3.2x faster!)
__device__ __forceinline__ int nc_pack4_fp4_lo(uint32_t u) {
    const uint32_t sel  = u & 0x07070707u;
    const uint32_t mag  = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, sel);
    const uint32_t neg  = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, sel);
    const uint32_t s    = (u >> 3) & 0x01010101u;
    const uint32_t mask = (s << 8) - s;
    return (int) ((neg & mask) | (mag & ~mask));
}

__device__ __forceinline__ int nc_pack4_fp4_hi(uint32_t u) {
    return nc_pack4_fp4_lo(u >> 4);
}

// Unpack one 32-element MXFP4 block into 2x int4 (32 int8s) + float scale (hoist outside token loops!)
__device__ __forceinline__ void nc_mxfp4_unpack32(
        const uint4 wv, uint8_t we, int4 & w0, int4 & w1, float & wsc) {
    w0.x = nc_pack4_fp4_lo(wv.x); w0.y = nc_pack4_fp4_lo(wv.y);
    w0.z = nc_pack4_fp4_lo(wv.z); w0.w = nc_pack4_fp4_lo(wv.w);
    w1.x = nc_pack4_fp4_hi(wv.x); w1.y = nc_pack4_fp4_hi(wv.y);
    w1.z = nc_pack4_fp4_hi(wv.z); w1.w = nc_pack4_fp4_hi(wv.w);
    wsc = nc_e8m0_to_fp32_half(we);
}

// Pure 8x sdot4 on already-unpacked int8 weights (ZERO unpack VALU ops per token!)
__device__ __forceinline__ float nc_sdot4_32(
        const int4 w0, const int4 w1, float wsc,
        const int4 aq0, const int4 aq1, float ad) {
    int isum = 0;
    isum = __builtin_amdgcn_sdot4(aq0.x, w0.x, isum, false);
    isum = __builtin_amdgcn_sdot4(aq0.y, w0.y, isum, false);
    isum = __builtin_amdgcn_sdot4(aq0.z, w0.z, isum, false);
    isum = __builtin_amdgcn_sdot4(aq0.w, w0.w, isum, false);
    isum = __builtin_amdgcn_sdot4(aq1.x, w1.x, isum, false);
    isum = __builtin_amdgcn_sdot4(aq1.y, w1.y, isum, false);
    isum = __builtin_amdgcn_sdot4(aq1.z, w1.z, isum, false);
    isum = __builtin_amdgcn_sdot4(aq1.w, w1.w, isum, false);
    return (float) isum * (ad * wsc);
}

// One MXFP4 32-element block dot with Q8_0 activation block using v_perm_b32 + 8x sdot4!
__device__ __forceinline__ float nc_mxfp4_dot32(
        const uint4 wv, uint8_t we,
        const int4 aq0, const int4 aq1, float ad) {
    int4 w0, w1; float wsc;
    nc_mxfp4_unpack32(wv, we, w0, w1, wsc);
    return nc_sdot4_32(w0, w1, wsc, aq0, aq1, ad);
}

// Fused MoE UP (MXFP4) + ReLU^2-clamp16 + Q8_0 quantize directly into (Aq_out, As_out)!
// Each 256-thread block (8 sub-waves of 32 lanes) computes one 32-element Q8 block [blk*32 .. blk*32+31]:
// 4 iterations x 8 sub-waves = 32 outputs, reusing input Aq/As 4x in registers!
__global__ void __launch_bounds__(256) k_nc_moe_up_mxfp4_q8(
        const int8_t * __restrict__ Aq_in, const float * __restrict__ As_in,
        const uint8_t * __restrict__ Wv, const uint8_t * __restrict__ Ws,
        const int32_t * __restrict__ exp_ids,
        int8_t * __restrict__ Aq_out, float * __restrict__ As_out,
        int K, int F, int ne_used, int m) {
    __shared__ float s_val[32];
    const int row = blockIdx.z;
    const int ek = blockIdx.y;
    const int blk = blockIdx.x; // 0 .. (F/32 - 1)
    const int sub = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31; // 0..31
    if (row >= m || ek >= ne_used) return;
    const int n_base = blk * 32;
    if (n_base >= F) return;
    const int eid = exp_ids[row * ne_used + ek];
    const int nblk = K >> 5;
    const int4 * aq = (const int4 *) (Aq_in + (size_t) row * K);
    const float * as = As_in + (size_t) row * nblk;
    // Cache input Q8 block (lane < nblk, for K=768 nblk=24 <= 32 -> 1 block per lane in registers!)
    int4 a0 = make_int4(0, 0, 0, 0), a1 = make_int4(0, 0, 0, 0);
    float ad = 0.0f;
    if (lane < nblk) {
        a0 = aq[lane * 2 + 0];
        a1 = aq[lane * 2 + 1];
        ad = as[lane];
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx32 = r * 8 + sub;
        const int n = n_base + idx32;
        float sum = 0.0f;
        if (lane < nblk) {
            const uint4 * wv = (const uint4 *) (Wv + ((size_t) eid * F + n) * (K >> 1));
            const uint8_t * ws = Ws + ((size_t) eid * F + n) * nblk;
            sum = nc_mxfp4_dot32(wv[lane], ws[lane], a0, a1, ad);
        }
        sum = nc_wsum32(sum);
        if (lane == 0) s_val[idx32] = nc_relu_sqr_clamp16(sum);
    }
    __syncthreads();
    // Sub-wave 0 (32 lanes) quantizes the 32 outputs in s_val[0..31] -> Q8_0 directly!
    if (sub == 0) {
        const float v = s_val[lane];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        const size_t row_out = (size_t) row * ne_used + ek;
        Aq_out[row_out * F + n_base + lane] = (int8_t) iv;
        if (lane == 0) As_out[row_out * (F >> 5) + blk] = d;
    }
}

// MoE UP projection (MXFP4) + fused ReLU^2-clamp16:
// 32-lane sub-waves (8 output rows per 256-thread block) — optimal for K=768 (nblk=24)!
__global__ void __launch_bounds__(256) k_nc_moe_up_mxfp4(
        const int8_t * __restrict__ Aq, const float * __restrict__ As,
        const uint8_t * __restrict__ Wv, const uint8_t * __restrict__ Ws,
        const int32_t * __restrict__ exp_ids,
        float * __restrict__ out,
        int K, int F, int ne_used, int m) {
    const int row = blockIdx.z;
    const int ek = blockIdx.y;
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= m || ek >= ne_used || n >= F) return;
    const int eid = exp_ids[row * ne_used + ek];
    const int nblk = K >> 5;
    const uint4 * wv = (const uint4 *) (Wv + ((size_t) eid * F + n) * (K >> 1));
    const uint8_t * ws = Ws + ((size_t) eid * F + n) * nblk;
    const int4 * aq = (const int4 *) (Aq + (size_t) row * K);
    const float * as = As + (size_t) row * nblk;
    float sum = 0.0f;
    for (int b = lane; b < nblk; b += 32)
        sum += nc_mxfp4_dot32(wv[b], ws[b], aq[b * 2], aq[b * 2 + 1], as[b]);
    sum = nc_wsum32(sum);
    if (lane == 0) out[(size_t) (row * ne_used + ek) * F + n] = nc_relu_sqr_clamp16(sum);
}

// MoE DOWN projection (MXFP4) + weighted reduction across all ne_used experts directly into out[m][D_lat]!
// 32-lane sub-waves (8 output rows/block), LDS-cached exp_ids/wts, single nc_wsum32 at the end!
__global__ void __launch_bounds__(256) k_nc_moe_down_mxfp4(
        const int8_t * __restrict__ Aq, const float * __restrict__ As,
        const uint8_t * __restrict__ Wv, const uint8_t * __restrict__ Ws,
        const int32_t * __restrict__ exp_ids, const float * __restrict__ exp_wts,
        float * __restrict__ out,
        int K, int N, int ne_used, int m) {
    __shared__ int32_t s_eid[16];
    __shared__ float s_wt[16];
    const int row = blockIdx.y;
    if (row >= m) return;
    if (threadIdx.x < ne_used) {
        s_eid[threadIdx.x] = exp_ids[row * ne_used + threadIdx.x];
        s_wt[threadIdx.x] = exp_wts[row * ne_used + threadIdx.x];
    }
    __syncthreads();
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (n >= N) return;
    const int nblk = K >> 5;
    float total = 0.0f;
    for (int ek = 0; ek < ne_used; ++ek) {
        const int eid = s_eid[ek];
        const float wt = s_wt[ek];
        const uint4 * wv = (const uint4 *) (Wv + ((size_t) eid * N + n) * (K >> 1));
        const uint8_t * ws = Ws + ((size_t) eid * N + n) * nblk;
        const int4 * aq = (const int4 *) (Aq + (size_t) (row * ne_used + ek) * K);
        const float * as = As + (size_t) (row * ne_used + ek) * nblk;
        float sum = 0.0f;
        for (int b = lane; b < nblk; b += 32)
            sum += nc_mxfp4_dot32(wv[b], ws[b], aq[b * 2], aq[b * 2 + 1], as[b]);
        total = __builtin_fmaf(wt, sum, total);
    }
    total = nc_wsum32(total);
    if (lane == 0) out[(size_t) row * N + n] = total;
}

// ---- Expert-Grouped Batched MXFP4 MoE Prefill (20x weight reuse at M=1024!) ----

// Sort m * ne_used (tok, ek) assignments into per-expert contiguous buckets [exp_off[e] .. exp_off[e+1])
// AND build flattened BN-wide tile worklist `tiles[0..n_tiles-1]` with `exp_off[n_expert + 1] = n_tiles` (0 host sync!)
template <int BN = 16>
__global__ void __launch_bounds__(512) k_nc_moe_group_sort(
        const int32_t * __restrict__ exp_ids,
        const float * __restrict__ exp_wts,
        int32_t * __restrict__ exp_off,   // [n_expert + 2]: offsets + total + n_tiles
        int32_t * __restrict__ grp_tok,   // [m * ne_used]
        int32_t * __restrict__ grp_ek,    // [m * ne_used]
        float * __restrict__ grp_wt,      // [m * ne_used]
        int4 * __restrict__ tiles,        // [(m * ne_used) / BN + n_expert]
        int n_expert, int ne_used, int m) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_toff[512];
    __shared__ int32_t s_wc[8];
    __shared__ int32_t s_wt[8];
    const int tid = threadIdx.x;
    const int tot = m * ne_used;
    if (tid < n_expert) s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < tot; i += 512) atomicAdd(&s_cnt[exp_ids[i]], 1);
    __syncthreads();
    const int wave = tid >> 6, lane = tid & 63;
    const int32_t c_val = (tid < n_expert) ? s_cnt[tid] : 0;
    const int32_t t_val = (c_val + BN - 1) / BN;
    int32_t c_inc = c_val, t_inc = t_val;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int32_t cp = __shfl_up(c_inc, d, 64);
        const int32_t tp = __shfl_up(t_inc, d, 64);
        if (lane >= d) { c_inc += cp; t_inc += tp; }
    }
    if (lane == 63) { s_wc[wave] = c_inc; s_wt[wave] = t_inc; }
    __syncthreads();
    if (wave == 0) {
        int32_t wc = (lane < 8) ? s_wc[lane] : 0;
        int32_t wt = (lane < 8) ? s_wt[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int32_t cp = __shfl_up(wc, d, 64);
            const int32_t tp = __shfl_up(wt, d, 64);
            if (lane >= d) { wc += cp; wt += tp; }
        }
        if (lane < 8) { s_wc[lane] = wc; s_wt[lane] = wt; }
    }
    __syncthreads();
    const int32_t c_wbase = (wave > 0) ? s_wc[wave - 1] : 0;
    const int32_t t_wbase = (wave > 0) ? s_wt[wave - 1] : 0;
    const int32_t c_exc = c_wbase + c_inc - c_val;
    const int32_t t_exc = t_wbase + t_inc - t_val;
    if (tid < n_expert) {
        exp_off[tid] = c_exc;
        s_cur[tid] = c_exc;
        s_toff[tid] = t_exc;
    }
    if (tid == n_expert - 1) {
        exp_off[n_expert] = c_exc + c_val;
        exp_off[n_expert + 1] = t_exc + t_val;
    }
    __syncthreads();
    if (tid < n_expert) {
        const int a0 = exp_off[tid];
        const int c = s_cnt[tid];
        const int t0 = s_toff[tid];
        const int nt = (c + BN - 1) / BN;
        for (int j = 0; j < nt; ++j) {
            const int rem = c - j * BN;
            tiles[t0 + j] = make_int4(tid, a0 + j * BN, rem < BN ? rem : BN, 0);
        }
    }
    for (int i = tid; i < tot; i += 512) {
        const int e = exp_ids[i];
        const int pos = atomicAdd(&s_cur[e], 1);
        grp_tok[pos] = i / ne_used;
        grp_ek[pos]  = i % ne_used;
        grp_wt[pos]  = exp_wts[i];
    }
}

// 1-wave (T=64) 2D Tiled sdot4 MXFP4 MoE UP + ReLU^2-clamp16 + Q8_0 quantize:
// BM=64, BN=16, BK=64 (RR=4, NH=4 -> 16 acc/thread, 5.7 KB LDS, ZERO __syncthreads()!)
__global__ void __launch_bounds__(64) k_nc_moe_up_tiled_mxfp4_q8(
        const int8_t * __restrict__ Aq_in, const float * __restrict__ As_in,
        const uint8_t * __restrict__ Wv, const uint8_t * __restrict__ Ws,
        const int32_t * __restrict__ exp_off,
        const int4 * __restrict__ tiles,
        const int32_t * __restrict__ grp_tok,
        const int32_t * __restrict__ grp_ek,
        int8_t * __restrict__ Aq_out, float * __restrict__ As_out,
        int n_expert, int K, int F, int ne_used) {
    if ((int) blockIdx.y >= exp_off[n_expert + 1]) return;
    __shared__ union {
        struct {
            int4 wlo[64][2], whi[64][2];
            float wd[2][64];
            int4 xq[16][2][2];
            float xd[16][2];
        } g;
        float e[16][65];
    } sm;

    const int tid = threadIdx.x;
    const int tx = tid & 3, ty = tid >> 2;
    const int rb = ty * 4;
    const int4 tl = tiles[blockIdx.y];
    const int eid = tl.x, slot0 = tl.y, cnt = tl.z;
    const int row0 = blockIdx.x * 64;
    const int nkb = K >> 5;
    const int64_t e_row_base = (int64_t) eid * F;

    // Precompute gathered token row for threads 0..31 (16 slots x 2 k-blocks)
    const int x_slot = tid >> 1;
    const int x_kb   = tid & 1;
    const int x_row  = (tid < 32) ? grp_tok[slot0 + min(x_slot, cnt - 1)] : 0;

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[r][n] = 0.0f;

    uint4 pw[2]; uint8_t pe[2];
    int4 px0 = make_int4(0,0,0,0), px1 = make_int4(0,0,0,0);
    float pxd = 0.0f;

    auto prefetch = [&](int sb0) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 64;
            const int r = idx >> 1, kb = idx & 1;
            const int grow = row0 + r;
            const int64_t off = (e_row_base + grow) * (K >> 1) + ((sb0 + kb) << 4);
            pw[i] = *(const uint4 *) (Wv + off);
            pe[i] = Ws[(e_row_base + grow) * nkb + sb0 + kb];
        }
        if (tid < 32) {
            const int4 * xp = (const int4 *) (Aq_in + (int64_t) x_row * K + ((sb0 + x_kb) << 5));
            px0 = xp[0]; px1 = xp[1];
            pxd = As_in[(int64_t) x_row * nkb + sb0 + x_kb];
        }
    };

    auto store = [&]() {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 64;
            const int r = idx >> 1, kb = idx & 1;
            const int ks = kb ^ ((r >> 2) & 1);
            int4 lo, hi; float wsc;
            nc_mxfp4_unpack32(pw[i], pe[i], lo, hi, wsc);
            sm.g.wlo[r][ks] = lo;
            sm.g.whi[r][ks] = hi;
            sm.g.wd[kb][r] = wsc;
        }
        if (tid < 32) {
            sm.g.xq[x_slot][x_kb][0] = px0;
            sm.g.xq[x_slot][x_kb][1] = px1;
            sm.g.xd[x_slot][x_kb] = pxd;
        }
    };

    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 2) {
        store();
        __builtin_amdgcn_wave_barrier();
        if (sb0 + 2 < nkb) prefetch(sb0 + 2);
        #pragma unroll 1
        for (int kk = 0; kk < 2; ++kk) {
            int4 xq0[4], xq1[4];
            float dx[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                xq0[n] = sm.g.xq[tx + 4 * n][kk][0];
                xq1[n] = sm.g.xq[tx + 4 * n][kk][1];
                dx[n]  = sm.g.xd[tx + 4 * n][kk];
            }
            const int kw = kk ^ (ty & 1);
            int4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int4 lo = wlo, hi = whi;
                if (r + 1 < 4) { wlo = sm.g.wlo[rb + r + 1][kw]; whi = sm.g.whi[rb + r + 1][kw]; }
                const float d = sm.g.wd[kk][rb + r];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(xq0[n].x, lo.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].y, lo.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].z, lo.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].w, lo.w, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].x, hi.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].y, hi.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].z, hi.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].w, hi.w, isum, false);
                    acc[r][n] = __builtin_fmaf((float) isum, dx[n] * d, acc[r][n]);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
    }

    // Epilogue: ReLU^2-clamp16 + LDS transpose + fused Q8_0 quantize (2 x 32-lane sub-waves!)
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int sl = tx + 4 * n;
        #pragma unroll
        for (int r = 0; r < 4; ++r) sm.e[sl][rb + r] = nc_relu_sqr_clamp16(acc[r][n]);
    }
    __builtin_amdgcn_wave_barrier();
    const int sub = tid >> 5, lane = tid & 31;
    const int blk_out = (row0 >> 5) + sub;
    for (int s = 0; s < cnt; ++s) {
        const float v = sm.e[s][sub * 32 + lane];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        // Contiguous grouped-slot order (slot0 + s) for 100% contiguous writes here & contiguous reads in moe_down!
        const size_t gpos = (size_t) (slot0 + s);
        Aq_out[gpos * F + row0 + sub * 32 + lane] = (int8_t) iv;
        if (lane == 0) As_out[gpos * (F >> 5) + blk_out] = d;
    }
}

// 1-wave (T=64) 2D Tiled sdot4 MXFP4 MoE DOWN -> FP16 slot-major output (2x less HBM2 traffic, ZERO atomicAdd!)
__global__ void __launch_bounds__(64) k_nc_moe_down_tiled_mxfp4(
        const int8_t * __restrict__ Aq_in, const float * __restrict__ As_in,
        const uint8_t * __restrict__ Wv, const uint8_t * __restrict__ Ws,
        const int32_t * __restrict__ exp_off,
        const int4 * __restrict__ tiles,
        const int32_t * __restrict__ grp_tok,
        const int32_t * __restrict__ grp_ek,
        const float * __restrict__ grp_wt,
        __half * __restrict__ slot_out,
        int n_expert, int K, int N, int ne_used) {
    if ((int) blockIdx.y >= exp_off[n_expert + 1]) return;
    __shared__ union {
        struct {
            int4 wlo[64][2], whi[64][2];
            float wd[2][64];
            int4 xq[16][2][2];
            float xd[16][2];
        } g;
        float e[16][65];
    } sm;

    const int tid = threadIdx.x;
    const int tx = tid & 3, ty = tid >> 2;
    const int rb = ty * 4;
    const int4 tl = tiles[blockIdx.y];
    const int eid = tl.x, slot0 = tl.y, cnt = tl.z;
    const int row0 = blockIdx.x * 64;
    const int nkb = K >> 5;
    const int64_t e_row_base = (int64_t) eid * N;

    const int x_slot = tid >> 1;
    const int x_kb   = tid & 1;
    const size_t x_row = (tid < 32) ? (size_t) (slot0 + min(x_slot, cnt - 1)) : 0;

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[r][n] = 0.0f;

    uint4 pw[2]; uint8_t pe[2];
    int4 px0 = make_int4(0,0,0,0), px1 = make_int4(0,0,0,0);
    float pxd = 0.0f;

    auto prefetch = [&](int sb0) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 64;
            const int r = idx >> 1, kb = idx & 1;
            const int grow = row0 + r;
            const int64_t off = (e_row_base + grow) * (K >> 1) + ((sb0 + kb) << 4);
            pw[i] = *(const uint4 *) (Wv + off);
            pe[i] = Ws[(e_row_base + grow) * nkb + sb0 + kb];
        }
        if (tid < 32) {
            const int4 * xp = (const int4 *) (Aq_in + x_row * K + ((sb0 + x_kb) << 5));
            px0 = xp[0]; px1 = xp[1];
            pxd = As_in[x_row * nkb + sb0 + x_kb];
        }
    };

    auto store = [&]() {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 64;
            const int r = idx >> 1, kb = idx & 1;
            const int ks = kb ^ ((r >> 2) & 1);
            int4 lo, hi; float wsc;
            nc_mxfp4_unpack32(pw[i], pe[i], lo, hi, wsc);
            sm.g.wlo[r][ks] = lo;
            sm.g.whi[r][ks] = hi;
            sm.g.wd[kb][r] = wsc;
        }
        if (tid < 32) {
            sm.g.xq[x_slot][x_kb][0] = px0;
            sm.g.xq[x_slot][x_kb][1] = px1;
            sm.g.xd[x_slot][x_kb] = pxd;
        }
    };

    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 2) {
        store();
        __builtin_amdgcn_wave_barrier();
        if (sb0 + 2 < nkb) prefetch(sb0 + 2);
        #pragma unroll 1
        for (int kk = 0; kk < 2; ++kk) {
            int4 xq0[4], xq1[4];
            float dx[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                xq0[n] = sm.g.xq[tx + 4 * n][kk][0];
                xq1[n] = sm.g.xq[tx + 4 * n][kk][1];
                dx[n]  = sm.g.xd[tx + 4 * n][kk];
            }
            const int kw = kk ^ (ty & 1);
            int4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int4 lo = wlo, hi = whi;
                if (r + 1 < 4) { wlo = sm.g.wlo[rb + r + 1][kw]; whi = sm.g.whi[rb + r + 1][kw]; }
                const float d = sm.g.wd[kk][rb + r];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(xq0[n].x, lo.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].y, lo.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].z, lo.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].w, lo.w, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].x, hi.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].y, hi.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].z, hi.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].w, hi.w, isum, false);
                    acc[r][n] = __builtin_fmaf((float) isum, dx[n] * d, acc[r][n]);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
    }

    // Coalesced epilogue transpose -> weighted slot-major store
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int sl = tx + 4 * n;
        #pragma unroll
        for (int r = 0; r < 4; ++r) sm.e[sl][rb + r] = acc[r][n];
    }
    __builtin_amdgcn_wave_barrier();
    for (int s = 0; s < cnt; ++s) {
        const int gpos = slot0 + s;
        const size_t row_out = (size_t) grp_tok[gpos] * ne_used + grp_ek[gpos];
        slot_out[row_out * N + row0 + tid] = __float2half_rn(grp_wt[gpos] * sm.e[s][tid]);
    }
}

// 2-wave (T=128) BN=32 2D Tiled sdot4 MXFP4 MoE UP + ReLU^2-clamp16 + Q8_0 quantize (2x fewer weight reads for m>=1024!)
__global__ void __launch_bounds__(128) k_nc_moe_up_tiled32_mxfp4_q8(
        const int8_t * __restrict__ Aq_in, const float * __restrict__ As_in,
        const uint8_t * __restrict__ Wv, const uint8_t * __restrict__ Ws,
        const int32_t * __restrict__ exp_off,
        const int4 * __restrict__ tiles,
        const int32_t * __restrict__ grp_tok,
        const int32_t * __restrict__ grp_ek,
        int8_t * __restrict__ Aq_out, float * __restrict__ As_out,
        int n_expert, int K, int F, int ne_used) {
    if ((int) blockIdx.y >= exp_off[n_expert + 1]) return;
    __shared__ union {
        struct {
            int4 wlo[64][2], whi[64][2];
            float wd[2][64];
            int4 xq[32][5]; // +1 int4 pad (80B stride = 20 banks) -> 0 bank conflicts across tx=0..7!
            float xd[32][2];
        } g;
        float e[32][65];
    } sm;

    const int tid = threadIdx.x;
    const int tx = tid & 7, ty = tid >> 3; // NT=8, RG=16 -> RR=4, NH=4
    const int rb = ty * 4;
    const int4 tl = tiles[blockIdx.y];
    const int eid = tl.x, slot0 = tl.y, cnt = tl.z;
    const int row0 = blockIdx.x * 64;
    const int nkb = K >> 5;
    const int64_t e_row_base = (int64_t) eid * F;

    const int w_r = tid >> 1, w_kb = tid & 1;
    const int x_slot = tid >> 1, x_kb = tid & 1;
    const int x_row = (tid < 64) ? grp_tok[slot0 + min(x_slot, cnt - 1)] : 0;

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[r][n] = 0.0f;

    uint4 pw; uint8_t pe;
    int4 px0 = make_int4(0,0,0,0), px1 = make_int4(0,0,0,0);
    float pxd = 0.0f;

    auto prefetch = [&](int sb0) {
        const int grow = row0 + w_r;
        const int64_t off = (e_row_base + grow) * (K >> 1) + ((sb0 + w_kb) << 4);
        pw = *(const uint4 *) (Wv + off);
        pe = Ws[(e_row_base + grow) * nkb + sb0 + w_kb];
        if (tid < 64) {
            const int4 * xp = (const int4 *) (Aq_in + (int64_t) x_row * K + ((sb0 + x_kb) << 5));
            px0 = xp[0]; px1 = xp[1];
            pxd = As_in[(int64_t) x_row * nkb + sb0 + x_kb];
        }
    };

    auto store = [&]() {
        const int ks = w_kb ^ ((w_r >> 2) & 1);
        int4 lo, hi; float wsc;
        nc_mxfp4_unpack32(pw, pe, lo, hi, wsc);
        sm.g.wlo[w_r][ks] = lo;
        sm.g.whi[w_r][ks] = hi;
        sm.g.wd[w_kb][w_r] = wsc;
        if (tid < 64) {
            sm.g.xq[x_slot][x_kb * 2 + 0] = px0;
            sm.g.xq[x_slot][x_kb * 2 + 1] = px1;
            sm.g.xd[x_slot][x_kb] = pxd;
        }
    };

    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 2) {
        store();
        __syncthreads();
        if (sb0 + 2 < nkb) prefetch(sb0 + 2);
        #pragma unroll 1
        for (int kk = 0; kk < 2; ++kk) {
            int4 xq0[4], xq1[4];
            float dx[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                xq0[n] = sm.g.xq[tx + 8 * n][kk * 2 + 0];
                xq1[n] = sm.g.xq[tx + 8 * n][kk * 2 + 1];
                dx[n]  = sm.g.xd[tx + 8 * n][kk];
            }
            const int kw = kk ^ (ty & 1);
            int4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int4 lo = wlo, hi = whi;
                if (r + 1 < 4) { wlo = sm.g.wlo[rb + r + 1][kw]; whi = sm.g.whi[rb + r + 1][kw]; }
                const float d = sm.g.wd[kk][rb + r];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(xq0[n].x, lo.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].y, lo.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].z, lo.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].w, lo.w, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].x, hi.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].y, hi.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].z, hi.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].w, hi.w, isum, false);
                    acc[r][n] = __builtin_fmaf((float) isum, dx[n] * d, acc[r][n]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int sl = tx + 8 * n;
        #pragma unroll
        for (int r = 0; r < 4; ++r) sm.e[sl][rb + r] = nc_relu_sqr_clamp16(acc[r][n]);
    }
    __syncthreads();
    const int wave = tid >> 6, sub = (tid >> 5) & 1, lane = tid & 31;
    const int blk_out = (row0 >> 5) + sub;
    for (int s = wave; s < cnt; s += 2) {
        const float v = sm.e[s][sub * 32 + lane];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        const int gpos = slot0 + s;
        Aq_out[(size_t) gpos * F + row0 + sub * 32 + lane] = (int8_t) iv;
        if (lane == 0) As_out[(size_t) gpos * (F >> 5) + blk_out] = d;
    }
}

// 2-wave (T=128) BN=32 2D Tiled sdot4 MXFP4 MoE DOWN -> FP16 slot-major output (2x fewer weight reads for m>=1024!)
__global__ void __launch_bounds__(128) k_nc_moe_down_tiled32_mxfp4(
        const int8_t * __restrict__ Aq_in, const float * __restrict__ As_in,
        const uint8_t * __restrict__ Wv, const uint8_t * __restrict__ Ws,
        const int32_t * __restrict__ exp_off,
        const int4 * __restrict__ tiles,
        const int32_t * __restrict__ grp_tok,
        const int32_t * __restrict__ grp_ek,
        const float * __restrict__ grp_wt,
        __half * __restrict__ slot_out,
        int n_expert, int K, int N, int ne_used) {
    if ((int) blockIdx.y >= exp_off[n_expert + 1]) return;
    __shared__ union {
        struct {
            int4 wlo[64][2], whi[64][2];
            float wd[2][64];
            int4 xq[32][5]; // +1 int4 pad (80B stride = 20 banks) -> 0 bank conflicts across tx=0..7!
            float xd[32][2];
        } g;
        float e[32][65];
    } sm;

    const int tid = threadIdx.x;
    const int tx = tid & 7, ty = tid >> 3;
    const int rb = ty * 4;
    const int4 tl = tiles[blockIdx.y];
    const int eid = tl.x, slot0 = tl.y, cnt = tl.z;
    const int row0 = blockIdx.x * 64;
    const int nkb = K >> 5;
    const int64_t e_row_base = (int64_t) eid * N;

    const int w_r = tid >> 1, w_kb = tid & 1;
    const int x_slot = tid >> 1, x_kb = tid & 1;
    size_t x_row = 0;
    if (tid < 64) {
        x_row = (size_t) (slot0 + min(x_slot, cnt - 1));
    }

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[r][n] = 0.0f;

    uint4 pw; uint8_t pe;
    int4 px0 = make_int4(0,0,0,0), px1 = make_int4(0,0,0,0);
    float pxd = 0.0f;

    auto prefetch = [&](int sb0) {
        const int grow = row0 + w_r;
        const int64_t off = (e_row_base + grow) * (K >> 1) + ((sb0 + w_kb) << 4);
        pw = *(const uint4 *) (Wv + off);
        pe = Ws[(e_row_base + grow) * nkb + sb0 + w_kb];
        if (tid < 64) {
            const int4 * xp = (const int4 *) (Aq_in + x_row * K + ((sb0 + x_kb) << 5));
            px0 = xp[0]; px1 = xp[1];
            pxd = As_in[x_row * nkb + sb0 + x_kb];
        }
    };

    auto store = [&]() {
        const int ks = w_kb ^ ((w_r >> 2) & 1);
        int4 lo, hi; float wsc;
        nc_mxfp4_unpack32(pw, pe, lo, hi, wsc);
        sm.g.wlo[w_r][ks] = lo;
        sm.g.whi[w_r][ks] = hi;
        sm.g.wd[w_kb][w_r] = wsc;
        if (tid < 64) {
            sm.g.xq[x_slot][x_kb * 2 + 0] = px0;
            sm.g.xq[x_slot][x_kb * 2 + 1] = px1;
            sm.g.xd[x_slot][x_kb] = pxd;
        }
    };

    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 2) {
        store();
        __syncthreads();
        if (sb0 + 2 < nkb) prefetch(sb0 + 2);
        #pragma unroll 1
        for (int kk = 0; kk < 2; ++kk) {
            int4 xq0[4], xq1[4];
            float dx[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                xq0[n] = sm.g.xq[tx + 8 * n][kk * 2 + 0];
                xq1[n] = sm.g.xq[tx + 8 * n][kk * 2 + 1];
                dx[n]  = sm.g.xd[tx + 8 * n][kk];
            }
            const int kw = kk ^ (ty & 1);
            int4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int4 lo = wlo, hi = whi;
                if (r + 1 < 4) { wlo = sm.g.wlo[rb + r + 1][kw]; whi = sm.g.whi[rb + r + 1][kw]; }
                const float d = sm.g.wd[kk][rb + r];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(xq0[n].x, lo.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].y, lo.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].z, lo.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq0[n].w, lo.w, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].x, hi.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].y, hi.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].z, hi.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq1[n].w, hi.w, isum, false);
                    acc[r][n] = __builtin_fmaf((float) isum, dx[n] * d, acc[r][n]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int sl = tx + 8 * n;
        #pragma unroll
        for (int r = 0; r < 4; ++r) sm.e[sl][rb + r] = acc[r][n];
    }
    __syncthreads();
    const int wave = tid >> 6, lane = tid & 63;
    for (int s = wave; s < cnt; s += 2) {
        const int gpos = slot0 + s;
        const size_t row_out = (size_t) grp_tok[gpos] * ne_used + grp_ek[gpos];
        slot_out[row_out * N + row0 + lane] = __float2half_rn(grp_wt[gpos] * sm.e[s][lane]);
    }
}

// Fast FP16->FP32 slot reduction (2x less HBM2 traffic than FP32!): out[row][n] = sum_{ek} slot_out[(row*ne_used+ek)*N + n]
__global__ void __launch_bounds__(256) k_nc_moe_slot_reduce(
        const __half * __restrict__ slot_out, float * __restrict__ out, int N, int ne_used, int m) {
    const int row = blockIdx.y;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    const int N4 = N >> 2;
    if (row >= m || d4 >= N4) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ek = 0; ek < ne_used; ++ek) {
        const __half2 * hp = (const __half2 *) (slot_out + (size_t) (row * ne_used + ek) * N) + d4 * 2;
        const float2 f0 = __half22float2(hp[0]);
        const float2 f1 = __half22float2(hp[1]);
        acc.x += f0.x; acc.y += f0.y; acc.z += f1.x; acc.w += f1.y;
    }
    ((float4 *) (out + (size_t) row * N))[d4] = acc;
}

// Elementwise ReLU^2-clamp16 (for shared expert & dense FFN)
__global__ void k_nc_act_relu_sqr_clamp16(float * __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = nc_relu_sqr_clamp16(x[i]);
}

__global__ void k_nc_f16_relu_sqr_clamp16_inplace(__half * __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n2 = n >> 1;
    if (i < n2) {
        const float2 v = __half22float2(((__half2 *) x)[i]);
        ((__half2 *) x)[i] = __floats2half2_rn(nc_relu_sqr_clamp16(v.x), nc_relu_sqr_clamp16(v.y));
    }
    const int tail = (n2 << 1) + i;
    if (tail < n) x[tail] = __float2half_rn(nc_relu_sqr_clamp16(__half2float(x[tail])));
}

// ---- Latent MoE Router (64-thread parallel wave Top-K, exact smaller-index tie-breaking) ----

__global__ void __launch_bounds__(64) k_nc_router_topk(
        const float * __restrict__ logits,
        const float * __restrict__ bias,
        int32_t * __restrict__ out_ids,
        float * __restrict__ out_wts,
        int n_expert, int k_used, float scale,
        bool do_norm, bool bias_on_logits, int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int lane = threadIdx.x; // 0..63
    const float * lg = logits + (size_t) row * n_expert;

    // Each lane holds up to 16 experts (supports up to 1024 experts; NemoChonk has 512 = 8/lane)
    float ls[16], lp[16];
    const int n_loc = (n_expert + 63) >> 6;
    #pragma unroll
    for (int j = 0; j < 16; ++j) { ls[j] = -1e30f; lp[j] = 0.0f; }
    for (int j = 0; j < n_loc; ++j) {
        const int e = lane + j * 64;
        if (e < n_expert) {
            const float l = lg[e];
            const float p = nc_sigmoid(l);
            const float b = bias ? bias[e] : 0.0f;
            ls[j] = bias_on_logits ? (l + b) : (p + b);
            lp[j] = p;
        }
    }

    int top_i[16];
    float top_p[16];
    for (int k = 0; k < k_used; ++k) {
        float bs = -1e30f, bp = 0.0f;
        int be = n_expert;
        for (int j = 0; j < n_loc; ++j) {
            const int e = lane + j * 64;
            if (ls[j] > bs || (ls[j] == bs && e < be)) {
                bs = ls[j]; be = e; bp = lp[j];
            }
        }
        // Wave-64 reduction for max score (smaller index wins ties)
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float os = __shfl_xor(bs, off, 64);
            const int   oe = __shfl_xor(be, off, 64);
            const float op = __shfl_xor(bp, off, 64);
            if (os > bs || (os == bs && oe < be)) {
                bs = os; be = oe; bp = op;
            }
        }
        // Mark winner consumed in owning lane
        if ((be & 63) == lane) {
            const int j = be >> 6;
            if (j < n_loc) ls[j] = -1e30f;
        }
        if (lane == 0) {
            top_i[k] = be;
            top_p[k] = bp;
        }
    }
    if (lane == 0) {
        float psum = 0.0f;
        for (int k = 0; k < k_used; ++k) psum += top_p[k];
        const float inv = (do_norm && psum > 1e-20f) ? (scale / psum) : scale;
        for (int k = 0; k < k_used; ++k) {
            out_ids[row * k_used + k] = top_i[k];
            out_wts[row * k_used + k] = top_p[k] * inv;
        }
    }
}

// ---- GDP (Gated Delta Product, r=3 Householder updates per token) ----

// Depthwise conv1d (kernel=4) + SiLU on concatenated [Q(h*128), K(3*h*128), V(3*h*64)]
// Updates conv_hist[3][C_loc] in place; writes conv_out[m][C_loc].
__global__ void k_nc_gdp_conv1d(const float * __restrict__ q_in,
                                const float * __restrict__ k_in,
                                const float * __restrict__ v_in,
                                const float * __restrict__ conv_w,
                                float * __restrict__ conv_hist,
                                float * __restrict__ conv_out,
                                int h_loc, int m) {
    const int d_q = h_loc * 128;
    const int d_k = 3 * h_loc * 128;
    const int d_v = 3 * h_loc * 64;
    const int C = d_q + d_k + d_v;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    // conv_w is [4, C] in ggml (ne0=4 contiguous per channel)
    const float w0 = conv_w[ch * 4 + 0];
    const float w1 = conv_w[ch * 4 + 1];
    const float w2 = conv_w[ch * 4 + 2];
    const float w3 = conv_w[ch * 4 + 3];
    float h0 = conv_hist[0 * C + ch];
    float h1 = conv_hist[1 * C + ch];
    float h2 = conv_hist[2 * C + ch];
    for (int t = 0; t < m; ++t) {
        float x;
        if (ch < d_q)           x = q_in[(size_t) t * d_q + ch];
        else if (ch < d_q + d_k) x = k_in[(size_t) t * d_k + (ch - d_q)];
        else                    x = v_in[(size_t) t * d_v + (ch - d_q - d_k)];
        const float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        conv_out[(size_t) t * C + ch] = nc_silu(y);
        h0 = h1; h1 = h2; h2 = x;
    }
    conv_hist[0 * C + ch] = h0;
    conv_hist[1 * C + ch] = h1;
    conv_hist[2 * C + ch] = h2;
}

// Compute beta[m][3*h_loc] = sigmoid(beta_raw) and g[m][h_loc] = clamp(softplus(alpha + dt_b) * ssm_a, decay_min, 0) (supports in-place)
__global__ void k_nc_gdp_gates(const float * alpha_in,
                               const float * beta_in,
                               const float * __restrict__ dt_b,
                               const float * __restrict__ ssm_a,
                               float * g_out,
                               float * b_out,
                               int h_loc, float decay_min, int m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m * h_loc) {
        const int h = idx % h_loc;
        float g = nc_softplus(alpha_in[idx] + dt_b[h]) * ssm_a[h];
        if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
        g_out[idx] = g;
    }
    if (idx < m * 3 * h_loc) {
        b_out[idx] = nc_sigmoid(beta_in[idx]);
    }
}

// GDP r=3 Householder state recurrence + optional fused output gate * SiLU + RMSNorm(64) * ssm_norm!
// 4 waves (256 threads) per head: each wave owns 32 rows (sr[32]) -> 4x faster prefill & low VGPRs!
__global__ void __launch_bounds__(256) k_nc_gdp_scan(
        const float * __restrict__ conv_out,
        const float * __restrict__ g_in,
        const float * __restrict__ b_in,
        float * __restrict__ state,
        float * __restrict__ out,
        int h_loc, int m,
        const float * __restrict__ gate = nullptr,
        const float * __restrict__ ssm_norm = nullptr,
        float eps = 1e-5f) {
    __shared__ float sq[128], sk[3][128], s_kv[4][64];
    const int h = blockIdx.x;
    const int wave = threadIdx.x >> 6; // 0..3
    const int lane = threadIdx.x & 63; // 0..63 = V column index
    if (h >= h_loc) return;
    const int d_q = h_loc * 128;
    const int d_k = 3 * h_loc * 128;
    const int C = d_q + d_k + 3 * h_loc * 64;
    float * S = state + (size_t) h * 128 * 64;
    const int r0 = wave * 32;
    float sr[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) sr[i] = S[(r0 + i) * 64 + lane];

    const float qscale = rsqrtf(128.0f);
    for (int t = 0; t < m; ++t) {
        const float * co = conv_out + (size_t) t * C;
        if (wave == 0) {
            const float * qsrc = co + h * 128;
            const float q0 = qsrc[lane], q1 = qsrc[lane + 64];
            const float qn = rsqrtf(nc_wsum64(q0 * q0 + q1 * q1) + 1e-6f) * qscale;
            sq[lane] = q0 * qn; sq[lane + 64] = q1 * qn;
        } else {
            const int u = wave - 1;
            const float * ksrc = co + d_q + (u * h_loc + h) * 128;
            const float k0 = ksrc[lane], k1 = ksrc[lane + 64];
            const float kn = rsqrtf(nc_wsum64(k0 * k0 + k1 * k1) + 1e-6f);
            sk[u][lane] = k0 * kn; sk[u][lane + 64] = k1 * kn;
        }
        __syncthreads();

        const float dec = expf(g_in[t * h_loc + h]);
        #pragma unroll
        for (int i = 0; i < 32; ++i) sr[i] *= dec;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float v_u = co[d_q + d_k + (u * h_loc + h) * 64 + lane];
            const float beta_u = b_in[t * 3 * h_loc + u * h_loc + h];
            float kv = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) kv = __builtin_fmaf(sr[i], sk[u][r0 + i], kv);
            s_kv[wave][lane] = kv;
            __syncthreads();
            const float kv_tot = s_kv[0][lane] + s_kv[1][lane] + s_kv[2][lane] + s_kv[3][lane];
            const float delta = (v_u - kv_tot) * beta_u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) sr[i] = __builtin_fmaf(sk[u][r0 + i], delta, sr[i]);
            __syncthreads();
        }

        float ov = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) ov = __builtin_fmaf(sr[i], sq[r0 + i], ov);
        s_kv[wave][lane] = ov;
        __syncthreads();
        if (wave == 0) {
            const float ov_tot = s_kv[0][lane] + s_kv[1][lane] + s_kv[2][lane] + s_kv[3][lane];
            const size_t oidx = (size_t) t * (h_loc * 64) + h * 64 + lane;
            if (gate && ssm_norm) {
                const float v = ov_tot * nc_silu(gate[oidx]);
                const float ss = nc_wsum64(v * v);
                const float inv = rsqrtf(ss / 64.0f + eps);
                out[oidx] = v * inv * ssm_norm[h * 64 + lane];
            } else {
                out[oidx] = ov_tot;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 32; ++i) S[(r0 + i) * 64 + lane] = sr[i];
}

// Parallel L2-norm of Q[h][128] (scaled by 1/sqrt(128)) and K[0..2][h][128] in conv_out across all m tokens!
__global__ void __launch_bounds__(256) k_nc_gdp_l2norm_pf(
        float * __restrict__ conv_out, int h_loc, int m) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int wave = threadIdx.x >> 6; // 0: Q, 1..3: K[0..2]
    const int lane = threadIdx.x & 63;
    if (t >= m || h >= h_loc) return;
    const int d_q = h_loc * 128;
    const int C = d_q + 3 * h_loc * 128 + 3 * h_loc * 64;
    float * co = conv_out + (size_t) t * C;
    float * vec = (wave == 0) ? (co + h * 128) : (co + d_q + ((wave - 1) * h_loc + h) * 128);
    const float v0 = vec[lane], v1 = vec[lane + 64];
    float inv = rsqrtf(nc_wsum64(v0 * v0 + v1 * v1) + 1e-6f);
    if (wave == 0) inv *= rsqrtf(128.0f);
    vec[lane] = v0 * inv;
    vec[lane + 64] = v1 * inv;
}

// 96-block (16 blocks/head x 6 heads), 1-wave64/block, ZERO __syncthreads() GDP r=3 scan for prefill!
// Exact Qwen4 k4_gdn_scan layout: 4 V-cols x 16 row-groups of 8 rows (sr[8]), pure 4-step __shfl_xor(4/8/16/32) reductions!
__global__ void __launch_bounds__(64) k_nc_gdp_scan_pf(
        const float * __restrict__ conv_out,
        const float * __restrict__ g_in,
        const float * __restrict__ b_in,
        float * __restrict__ state,
        float * __restrict__ out,
        int h_loc, int m) {
    const int h = blockIdx.x >> 4;     // 0..h_loc-1
    const int vb = blockIdx.x & 15;    // 0..15 (4 V-cols per block)
    const int lane = threadIdx.x;      // 0..63
    const int rg = lane >> 2;          // 0..15 (row group of 8 rows)
    const int vc = lane & 3;           // 0..3 (local V col)
    const int v_col = vb * 4 + vc;     // 0..63
    if (h >= h_loc) return;
    const int d_q = h_loc * 128;
    const int d_k = 3 * h_loc * 128;
    const int C = d_q + d_k + 3 * h_loc * 64;
    float * S = state + (size_t) h * 128 * 64;
    const int r0 = rg * 8;
    float sr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sr[i] = S[(r0 + i) * 64 + v_col];

    for (int t = 0; t < m; ++t) {
        const float * co = conv_out + (size_t) t * C;
        const float dec = __expf(g_in[t * h_loc + h]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] *= dec;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float * ku = co + d_q + (u * h_loc + h) * 128 + r0;
            const float v_u = co[d_q + d_k + (u * h_loc + h) * 64 + v_col];
            const float beta_u = b_in[t * 3 * h_loc + u * h_loc + h];
            const float4 ka = ((const float4 *) ku)[0];
            const float4 kb = ((const float4 *) ku)[1];
            float kv = sr[0]*ka.x + sr[1]*ka.y + sr[2]*ka.z + sr[3]*ka.w
                     + sr[4]*kb.x + sr[5]*kb.y + sr[6]*kb.z + sr[7]*kb.w;
            // 4-step wave64 shuffle reduction across the 16 row-groups (0 __syncthreads()!)
            kv += __shfl_xor(kv, 4, 64);
            kv += __shfl_xor(kv, 8, 64);
            kv += __shfl_xor(kv, 16, 64);
            kv += __shfl_xor(kv, 32, 64);
            const float delta = (v_u - kv) * beta_u;
            sr[0] = __builtin_fmaf(ka.x, delta, sr[0]); sr[1] = __builtin_fmaf(ka.y, delta, sr[1]);
            sr[2] = __builtin_fmaf(ka.z, delta, sr[2]); sr[3] = __builtin_fmaf(ka.w, delta, sr[3]);
            sr[4] = __builtin_fmaf(kb.x, delta, sr[4]); sr[5] = __builtin_fmaf(kb.y, delta, sr[5]);
            sr[6] = __builtin_fmaf(kb.z, delta, sr[6]); sr[7] = __builtin_fmaf(kb.w, delta, sr[7]);
        }

        const float * qh = co + h * 128 + r0;
        const float4 qa = ((const float4 *) qh)[0];
        const float4 qb = ((const float4 *) qh)[1];
        float ov = sr[0]*qa.x + sr[1]*qa.y + sr[2]*qa.z + sr[3]*qa.w
                 + sr[4]*qb.x + sr[5]*qb.y + sr[6]*qb.z + sr[7]*qb.w;
        ov += __shfl_xor(ov, 4, 64);
        ov += __shfl_xor(ov, 8, 64);
        ov += __shfl_xor(ov, 16, 64);
        ov += __shfl_xor(ov, 32, 64);
        if (rg == 0) out[(size_t) t * (h_loc * 64) + h * 64 + v_col] = ov;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) S[(r0 + i) * 64 + v_col] = sr[i];
}

__device__ __forceinline__ float nc_raw_to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float nc_raw_to_f32(float x)  { return x; }

// Fused 2D Parallel FP16/FP32 QKVGAB -> conv1d + SiLU + gates + g_buf unpack (eliminates 17-blk conv1d + unpack + gates!)
// Grid: dim3((C + ng + na + nb + 255) / 256, m), Block: 256
template <typename RawT = __half>
__global__ void __launch_bounds__(256) k_nc_gdp_conv1d_pf_f16(
        const RawT * __restrict__ src, int n_pack,
        const float * __restrict__ conv_w,
        const float * __restrict__ conv_hist,
        const float * __restrict__ dt_b,
        const float * __restrict__ ssm_a,
        float * __restrict__ conv_out,
        float * __restrict__ g_out,
        float * __restrict__ ssm_g,
        float * __restrict__ ssm_b,
        int h_loc, float decay_min, int m) {
    const int t = blockIdx.y;
    if (t >= m) return;
    const int C = h_loc * (128 + 3 * 128 + 3 * 64);
    const int ng = h_loc * 64;
    const int na = h_loc;
    const int nb = 3 * h_loc;
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch < C) {
        const float w0 = conv_w[ch * 4 + 0];
        const float w1 = conv_w[ch * 4 + 1];
        const float w2 = conv_w[ch * 4 + 2];
        const float w3 = conv_w[ch * 4 + 3];
        const float x0 = (t >= 3) ? nc_raw_to_f32(src[(size_t) (t - 3) * n_pack + ch]) : conv_hist[t * C + ch];
        const float x1 = (t >= 2) ? nc_raw_to_f32(src[(size_t) (t - 2) * n_pack + ch]) : conv_hist[(t + 1) * C + ch];
        const float x2 = (t >= 1) ? nc_raw_to_f32(src[(size_t) (t - 1) * n_pack + ch]) : conv_hist[(t + 2) * C + ch];
        const float x3 = nc_raw_to_f32(src[(size_t) t * n_pack + ch]);
        conv_out[(size_t) t * C + ch] = nc_silu(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
    } else if (ch < C + ng) {
        g_out[(size_t) t * ng + (ch - C)] = nc_raw_to_f32(src[(size_t) t * n_pack + ch]);
    } else if (ch < C + ng + na) {
        const int h = ch - (C + ng);
        float g = nc_softplus(nc_raw_to_f32(src[(size_t) t * n_pack + ch]) + dt_b[h]) * ssm_a[h];
        if (decay_min < 0.0f) g = fmaxf(decay_min, fminf(0.0f, g));
        ssm_g[(size_t) t * na + h] = g;
    } else if (ch < C + ng + na + nb) {
        const int u = ch - (C + ng + na);
        ssm_b[(size_t) t * nb + u] = nc_sigmoid(nc_raw_to_f32(src[(size_t) t * n_pack + ch]));
    }
}

// Save last 3 rows of FP16/FP32 packed QKV into conv_hist[3][C] (assumes m >= 3)
template <typename RawT = __half>
__global__ void __launch_bounds__(256) k_nc_gdp_conv_commit_f16(
        const RawT * __restrict__ src, int n_pack,
        float * __restrict__ conv_hist, int C, int m) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= C) return;
    conv_hist[0 * C + ch] = nc_raw_to_f32(src[(size_t) (m - 3) * n_pack + ch]);
    conv_hist[1 * C + ch] = nc_raw_to_f32(src[(size_t) (m - 2) * n_pack + ch]);
    conv_hist[2 * C + ch] = nc_raw_to_f32(src[(size_t) (m - 1) * n_pack + ch]);
}

// Unpack packed FP16 [m, n_pack] -> q, k, v, g, alpha, beta in ONE coalesced pass!
__global__ void __launch_bounds__(256) k_nc_gdp_qkvgab_unpack(
        const __half * __restrict__ src, int n_pack,
        float * __restrict__ q_out, int nq,
        float * __restrict__ k_out, int nk,
        float * __restrict__ v_out, int nv,
        float * __restrict__ g_out, int ng,
        float * __restrict__ a_out, int na,
        float * __restrict__ b_out, int nb,
        int m) {
    const int row = blockIdx.y;
    if (row >= m) return;
    const int n_tot = nq + nk + nv + ng + na + nb;
    const int c0 = blockIdx.x * 256 + threadIdx.x;
    const __half * sp = src + (size_t) row * n_pack;
    for (int col = c0; col < n_tot; col += gridDim.x * 256) {
        const float val = __half2float(sp[col]);
        if (col < nq) {
            q_out[(size_t) row * nq + col] = val;
        } else if (col < nq + nk) {
            k_out[(size_t) row * nk + (col - nq)] = val;
        } else if (col < nq + nk + nv) {
            v_out[(size_t) row * nv + (col - nq - nk)] = val;
        } else if (col < nq + nk + nv + ng) {
            g_out[(size_t) row * ng + (col - nq - nk - nv)] = val;
        } else if (col < nq + nk + nv + ng + na) {
            a_out[(size_t) row * na + (col - nq - nk - nv - ng)] = val;
        } else {
            b_out[(size_t) row * nb + (col - nq - nk - nv - ng - na)] = val;
        }
    }
}

// Unpack packed Attention FP16 [m, n_pack] -> q, k, v, idx_k (and optional scaled idx_w) in ONE coalesced pass!
// Grid: <<<dim3((n_tot + 255) / 256, m), 256>>>
__global__ void __launch_bounds__(256) k_nc_att_qkv_unpack_f16(
        const __half * __restrict__ src, int n_pack,
        float * __restrict__ q_out, int nq,
        float * __restrict__ k_out, int nk,
        float * __restrict__ v_out, int nv,
        float * __restrict__ ik_out, int nik,
        float * __restrict__ iw_out, int niw, float idx_scale,
        int m) {
    const int row = blockIdx.y;
    if (row >= m) return;
    const int n_tot = nq + nk + nv + nik + (iw_out ? niw : 0);
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= n_tot) return;
    const float val = __half2float(src[(size_t) row * n_pack + col]);
    int o = col;
    if (o < nq) { q_out[(size_t) row * nq + o] = val; return; } o -= nq;
    if (o < nk) { k_out[(size_t) row * nk + o] = val; return; } o -= nk;
    if (o < nv) { v_out[(size_t) row * nv + o] = val; return; } o -= nv;
    if (o < nik) { ik_out[(size_t) row * nik + o] = val; return; } o -= nik;
    if (iw_out && o < niw) iw_out[(size_t) row * niw + o] = val * idx_scale;
}

// Fused MoE Router + Latent-Down unpack + direct Q8_0 quantization from packed FP16 [m, n_exp + moe_latent]!
// Eliminates 2nd rocBLAS GEMM, K.latent FP32 HBM write/read, and standalone k_nc_quant_q8!
// Grid: <<<m, 256>>> (8 sub-waves of 32 lanes)
__global__ void __launch_bounds__(256) k_nc_rtr_lat_unpack_q8(
        const __half * __restrict__ src, int n_exp, int moe_latent,
        float * __restrict__ router_lg,
        int8_t * __restrict__ aq, float * __restrict__ as,
        int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int n_pack = n_exp + moe_latent;
    const __half * sp = src + (size_t) row * n_pack;
    float * rdst = router_lg + (size_t) row * n_exp;
    for (int e = tid; e < n_exp; e += 256) rdst[e] = __half2float(sp[e]);
    const __half * lp = sp + n_exp;
    const int nblk = moe_latent >> 5;
    int8_t * qdst = aq + (size_t) row * moe_latent;
    float  * sdst = as + (size_t) row * nblk;
    for (int blk = sub; blk < nblk; blk += 8) {
        const float v = __half2float(lp[(blk << 5) + lane32]);
        const float am = nc_amax32(fabsf(v));
        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
        int iv = __float2int_rn(v * id);
        qdst[(blk << 5) + lane32] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
        if (lane32 == 0) sdst[blk] = d;
    }
}

// Fused MoE Router + Latent-Down unpack + direct Q8_0 quantization from packed FP32 [m, n_exp + moe_latent]!
// Eliminates 2nd pf_gemm launch, 60-CU wave-tail on rtr_qv, K.latent HBM write/read, and standalone k_nc_quant_q8!
// Grid: <<<m, 256>>> (8 sub-waves of 32 lanes)
__global__ void __launch_bounds__(256) k_nc_rtr_lat_unpack_f32_q8(
        const float * __restrict__ src, int n_exp, int moe_latent,
        float * __restrict__ router_lg,
        int8_t * __restrict__ aq, float * __restrict__ as,
        int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int n_pack = n_exp + moe_latent;
    const float * sp = src + (size_t) row * n_pack;
    float * rdst = router_lg + (size_t) row * n_exp;
    for (int e = tid; e < n_exp; e += 256) rdst[e] = sp[e];
    const float * lp = sp + n_exp;
    const int nblk = moe_latent >> 5;
    int8_t * qdst = aq + (size_t) row * moe_latent;
    float  * sdst = as + (size_t) row * nblk;
    for (int blk = sub; blk < nblk; blk += 8) {
        const float v = lp[(blk << 5) + lane32];
        const float am = nc_amax32(fabsf(v));
        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
        int iv = __float2int_rn(v * id);
        qdst[(blk << 5) + lane32] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
        if (lane32 == 0) sdst[blk] = d;
    }
}

// ---- Chunkwise WY Householder Parallel GDP Prefill (C=16 tokens -> L=48 steps/chunk, 3.6x faster!) ----
constexpr int NC_WY_C = 16;
constexpr int NC_WY_L = 48;

__global__ void __launch_bounds__(512) k_nc_gdp_wy_prep16(
        const float * __restrict__ conv_out,
        const float * __restrict__ g_in,
        const float * __restrict__ b_in,
        __half2 * __restrict__ wy_WQT,   // [n_ch, h_loc, 64, 64]
        __half2 * __restrict__ wy_Kt,    // [n_ch, h_loc, 48, 64]
        float * __restrict__ wy_U,       // [n_ch, h_loc, 48, 64]
        float * __restrict__ wy_M,       // [n_ch, h_loc, 16, 48]
        float * __restrict__ wy_ec,      // [n_ch, h_loc, 17]
        int h_loc, int m) {
    const int h = blockIdx.x, ch = blockIdx.y, tid = threadIdx.x;
    const int t0 = ch * NC_WY_C;
    const int len = min(NC_WY_C, m - t0);
    const int L = len * 3;
    const int d_q = h_loc * 128, d_k = 3 * h_loc * 128, C_tot = d_q + d_k + 3 * h_loc * 64;
    const size_t ch_id = (size_t) ch * h_loc + h;

    __shared__ __half2 s_Kh[NC_WY_L][65]; // 12.2 KB (padded +1 to avoid 16-way LDS bank conflicts)
    __shared__ __half2 s_Qh[NC_WY_C][65]; // 2.0 KB (fused L2-norm Q in LDS!)
    __shared__ float s_T[NC_WY_L][49];    // 9.4 KB
    __shared__ float s_c[NC_WY_C];
    __shared__ float s_beta[NC_WY_L];
    __shared__ float s_be[NC_WY_L];

    const int wave = tid >> 6, lane = tid & 63;
    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < len; ++t) {
            acc += g_in[(t0 + t) * h_loc + h];
            s_c[t] = acc;
            wy_ec[ch_id * (NC_WY_C + 1) + t] = __expf(acc);
        }
        wy_ec[ch_id * (NC_WY_C + 1) + NC_WY_C] = __expf(acc);
    }
    if (tid < L) {
        const int t = tid / 3, u = tid % 3;
        s_beta[tid] = b_in[(t0 + t) * 3 * h_loc + u * h_loc + h];
    }
    // Fused L2-norm of K[0..L-1] (8 waves in parallel, 1 wave64 per 128-dim vector!)
    for (int i = wave; i < L; i += 8) {
        const int t = i / 3, u = i % 3;
        const float2 kv = ((const float2 *) (conv_out + (size_t) (t0 + t) * C_tot + d_q + (u * h_loc + h) * 128))[lane];
        const float inv = rsqrtf(nc_wsum64(kv.x * kv.x + kv.y * kv.y) + 1e-6f);
        s_Kh[i][lane] = __floats2half2_rn(kv.x * inv, kv.y * inv);
    }
    // Fused L2-norm + 1/sqrt(128) scale of Q[0..len-1] -> s_Qh (coalesced WQT store happens in Step 3!)
    __half2 * WQT = wy_WQT + ch_id * 64 * 64;
    const float q_sc = rsqrtf(128.0f);
    for (int t = wave; t < NC_WY_C; t += 8) {
        if (t < len) {
            const float2 qv = ((const float2 *) (conv_out + (size_t) (t0 + t) * C_tot + h * 128))[lane];
            const float inv = rsqrtf(nc_wsum64(qv.x * qv.x + qv.y * qv.y) + 1e-6f) * q_sc;
            s_Qh[t][lane] = __floats2half2_rn(qv.x * inv, qv.y * inv);
        } else {
            s_Qh[t][lane] = __floats2half2_rn(0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (tid < L) s_be[tid] = s_beta[tid] * __expf(s_c[tid / 3]);

    // 1. Build strictly lower-triangular A[L][L] into s_T using fdot2 (only L*(L-1)/2 = 1128 pairs -> 2.2 iters/thread!)
    for (int idx = tid; idx < L * NC_WY_L; idx += 512) {
        const int i = idx / NC_WY_L, j = idx % NC_WY_L;
        if (j >= i) s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    const int n_pairs = (L * (L - 1)) >> 1;
    for (int p = tid; p < n_pairs; p += 512) {
        int i = (int) ((sqrtf(8.0f * (float) p + 1.0f) + 1.0f) * 0.5f);
        while (((i * (i - 1)) >> 1) > p) --i;
        while (((i * (i + 1)) >> 1) <= p) ++i;
        const int j = p - ((i * (i - 1)) >> 1);
        float dot = 0.0f;
        const __half2 * ki = &s_Kh[i][0];
        const __half2 * kj = &s_Kh[j][0];
        #pragma unroll 8
        for (int d = 0; d < 64; ++d) {
            dot = __builtin_amdgcn_fdot2(*reinterpret_cast<const _Float16_2 *>(&ki[d]),
                                         *reinterpret_cast<const _Float16_2 *>(&kj[d]), dot, false);
        }
        s_T[i][j] = s_beta[i] * __expf(s_c[i / 3] - s_c[j / 3]) * dot;
    }
    float * M_out = wy_M + ch_id * NC_WY_C * NC_WY_L;
    for (int idx = tid; idx < len * NC_WY_L; idx += 512) {
        const int t = idx / NC_WY_L, j = idx % NC_WY_L;
        if (j <= t * 3 + 2) {
            float dot = 0.0f;
            const __half2 * qt = &s_Qh[t][0];
            const __half2 * kj = &s_Kh[j][0];
            #pragma unroll 8
            for (int d = 0; d < 64; ++d) {
                dot = __builtin_amdgcn_fdot2(*reinterpret_cast<const _Float16_2 *>(&qt[d]),
                                             *reinterpret_cast<const _Float16_2 *>(&kj[d]), dot, false);
            }
            M_out[t * NC_WY_L + j] = __expf(s_c[t] - s_c[j / 3]) * dot;
        } else {
            M_out[t * NC_WY_L + j] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Invert (I + A) -> T: 3x(16x16) block-recursive parallel inversion for full chunks (L == 48)!
    __shared__ float s_B[32][17]; // 2.1 KB temp for off-diagonal block products
    if (L == 48) {
        // 2a. Invert 3 diagonal 16x16 blocks in parallel across waves 0, 1, 2 (15 steps instead of 47!)
        if (wave < 3) {
            const int b0 = wave * 16;
            for (int i = 1; i < 16; ++i) {
                float val = 0.0f;
                if (lane < i) {
                    for (int k = lane; k < i; ++k)
                        val = __builtin_fmaf(-s_T[b0 + i][b0 + k], s_T[b0 + k][b0 + lane], val);
                }
                __builtin_amdgcn_wave_barrier();
                if (lane < i) s_T[b0 + i][b0 + lane] = val;
                __builtin_amdgcn_wave_barrier();
            }
        }
        __syncthreads();
        // 2b. P10 = -T11 @ M10 (threads 0..255 -> s_B[0..15]) and P21 = -T22 @ M21 (threads 256..511 -> s_B[16..31])
        {
            const int blk = tid >> 8;           // 0 for (1,0), 1 for (2,1)
            const int r = (tid >> 4) & 15, c = tid & 15;
            const int rb = (blk + 1) * 16, cb = blk * 16;
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k <= r; ++k) acc = __builtin_fmaf(-s_T[rb + r][rb + k], s_T[rb + k][cb + c], acc);
            s_B[blk * 16 + r][c] = acc;
        }
        __syncthreads();
        // 2c. T10 = P10 @ T00 (threads 0..255) and T21 = P21 @ T11 (threads 256..511)
        {
            const int blk = tid >> 8;
            const int r = (tid >> 4) & 15, c = tid & 15;
            const int rb = (blk + 1) * 16, cb = blk * 16;
            float acc = 0.0f;
            #pragma unroll
            for (int k = c; k < 16; ++k) acc = __builtin_fmaf(s_B[blk * 16 + r][k], s_T[cb + k][cb + c], acc);
            s_T[rb + r][cb + c] = acc;
        }
        __syncthreads();
        // 2d. P20 = -T22 @ M20 (threads 0..255 -> s_B[0..15]; s_B[16..31] still holds P21 = -T22 @ M21!)
        if (tid < 256) {
            const int r = tid >> 4, c = tid & 15;
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k <= r; ++k) acc = __builtin_fmaf(-s_T[32 + r][32 + k], s_T[32 + k][c], acc);
            s_B[r][c] = acc;
        }
        __syncthreads();
        // 2e. T20 = P20 @ T00 + P21 @ T10 (threads 0..255 -> s_T[32..47][0..15])
        if (tid < 256) {
            const int r = tid >> 4, c = tid & 15;
            float acc = 0.0f;
            #pragma unroll
            for (int k = c; k < 16; ++k) acc = __builtin_fmaf(s_B[r][k], s_T[k][c], acc);
            #pragma unroll
            for (int k = 0; k < 16; ++k) acc = __builtin_fmaf(s_B[16 + r][k], s_T[16 + k][c], acc);
            s_T[32 + r][c] = acc;
        }
    } else if (tid < 64) {
        for (int i = 1; i < L; ++i) {
            float val = 0.0f;
            if (tid < i) {
                for (int k = tid; k < i; ++k) val = __builtin_fmaf(-s_T[i][k], s_T[k][tid], val);
            }
            __builtin_amdgcn_wave_barrier();
            if (tid < i) s_T[i][tid] = val;
            __builtin_amdgcn_wave_barrier();
        }
    }
    __syncthreads();

    // ZERO-DIVERGENCE WQT build: each wave handles 1 col across all 64 k!
    __half2 * Kt = wy_Kt + ch_id * NC_WY_L * 64;
    const float c_end = s_c[len - 1];
    for (int col = wave; col < 64; col += 8) {
        if (col < 48) {
            if (col < L) {
                float w0 = 0.0f, w1 = 0.0f;
                for (int j = 0; j <= col; ++j) {
                    const float sc = s_T[col][j] * s_be[j];
                    const float2 kj = __half22float2(s_Kh[j][lane]);
                    w0 = __builtin_fmaf(sc, kj.x, w0);
                    w1 = __builtin_fmaf(sc, kj.y, w1);
                }
                WQT[lane * 64 + col] = __floats2half2_rn(w0, w1);
            } else {
                WQT[lane * 64 + col] = __floats2half2_rn(0.0f, 0.0f);
            }
        } else {
            WQT[lane * 64 + col] = s_Qh[col - 48][lane];
        }
    }
    for (int i = wave; i < NC_WY_L; i += 8) {
        if (i < L) {
            const float dec_end = __expf(c_end - s_c[i / 3]);
            const float2 kf = __half22float2(s_Kh[i][lane]);
            Kt[i * 64 + lane] = __floats2half2_rn(kf.x * dec_end, kf.y * dec_end);
        } else {
            Kt[i * 64 + lane] = __floats2half2_rn(0.0f, 0.0f);
        }
    }
    __syncthreads();

    // 4. Reuse s_Kh (12 KB = 3072 floats!) as s_V[48][64] -> compute U[L][64] = T @ (beta * V)
    float * s_V = (float *) &s_Kh[0][0];
    for (int idx = tid; idx < L * 16; idx += 512) {
        const int i = idx >> 4, d4 = idx & 15;
        const int t = i / 3, u = i % 3;
        ((float4 *) (s_V + i * 64))[d4] = ((const float4 *) (conv_out + (size_t) (t0 + t) * C_tot + d_q + d_k + (u * h_loc + h) * 64))[d4];
    }
    __syncthreads();
    float * U_out = wy_U + ch_id * NC_WY_L * 64;
    for (int i = wave; i < L; i += 8) {
        float acc = s_beta[i] * s_V[i * 64 + lane];
        for (int j = 0; j < i; ++j) acc = __builtin_fmaf(s_T[i][j] * s_beta[j], s_V[j * 64 + lane], acc);
        U_out[i * 64 + lane] = acc;
    }
}

// 8-wave (512-thread, h_loc * 8 blocks) LDS-shared wy_scan16: loads WQT (16KB) & Kt (12KB) ONCE for 8 V-cols!
// Grid: <<<h_loc * 8, 512>>>
__global__ void __launch_bounds__(512, 2) k_nc_gdp_wy_scan16(
        const __half2 * __restrict__ wy_WQT,
        const __half2 * __restrict__ wy_Kt,
        const float * __restrict__ wy_U,
        const float * __restrict__ wy_M,
        const float * __restrict__ wy_ec,
        float * __restrict__ state,
        float * __restrict__ out,
        int h_loc, int m) {
    const int h = blockIdx.x >> 3;
    const int v_col = (blockIdx.x & 7) * 8 + (threadIdx.x >> 6);
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (h >= h_loc) return;

    // Union s_WQT (16 KB) & s_Kt (12 KB) since their lifetimes are disjoint -> 22.6 KB total LDS = 2 blocks/CU!
    __shared__ union {
        __half2 s_WQT[64][64];
        __half2 s_Kt[NC_WY_L][64];
    } sm;
    __shared__ __half2 s_Sh[8][64];
    __shared__ float   s_Uh[8][NC_WY_L + 1];
    __shared__ float   s_M[NC_WY_C][NC_WY_L];

    float * S_g = state + (size_t) h * 128 * 64;
    float s0 = S_g[(lane * 2 + 0) * 64 + v_col];
    float s1 = S_g[(lane * 2 + 1) * 64 + v_col];

    const int n_chunks = (m + NC_WY_C - 1) / NC_WY_C;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int t0 = ch * NC_WY_C;
        const int len = min(NC_WY_C, m - t0);
        const int L = len * 3;
        const size_t ch_id = (size_t) ch * h_loc + h;
        const __half2 * WQT = wy_WQT + ch_id * 64 * 64;
        const __half2 * Kt  = wy_Kt  + ch_id * NC_WY_L * 64;
        const float * U     = wy_U   + ch_id * NC_WY_L * 64;
        const float * M     = wy_M   + ch_id * NC_WY_C * NC_WY_L;
        const float * ec    = wy_ec  + ch_id * (NC_WY_C + 1);

        const uint4 * wqt4 = (const uint4 *) WQT;
        uint4 * swqt4 = (uint4 *) &sm.s_WQT[0][0];
        #pragma unroll
        for (int i = 0; i < 2; ++i) swqt4[tid + i * 512] = wqt4[tid + i * 512];

        for (int i = tid; i < NC_WY_C * NC_WY_L; i += 512) ((float *) s_M)[i] = M[i];
        s_Sh[wave][lane] = __floats2half2_rn(s0, s1);
        __syncthreads();

        float acc = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            const __half2 wqh = sm.s_WQT[k][lane];
            acc = __builtin_amdgcn_fdot2(*reinterpret_cast<const _Float16_2 *>(&wqh),
                                         *reinterpret_cast<const _Float16_2 *>(&s_Sh[wave][k]), acc, false);
        }
        if (lane < L) s_Uh[wave][lane] = U[lane * 64 + v_col] - acc;
        __syncthreads();

        const uint4 * kt4 = (const uint4 *) Kt;
        uint4 * skt4 = (uint4 *) &sm.s_Kt[0][0];
        skt4[tid] = kt4[tid];
        if (tid < 256) skt4[tid + 512] = kt4[tid + 512];

        if (lane >= 48) {
            const int t = lane - 48;
            if (t < len) {
                float res = acc * ec[t];
                const int jmax = t * 3 + 2;
                const float * Mt = &s_M[t][0];
                for (int j = 0; j <= jmax; ++j) res = __builtin_fmaf(Mt[j], s_Uh[wave][j], res);
                out[(size_t) (t0 + t) * (h_loc * 64) + h * 64 + v_col] = res;
            }
        }
        __syncthreads();

        const float dec_end = ec[NC_WY_C];
        s0 *= dec_end; s1 *= dec_end;
        #pragma unroll 4
        for (int j = 0; j < L; ++j) {
            const float u = s_Uh[wave][j];
#if defined(__gfx906__)
            const uint32_t kpack = *reinterpret_cast<const uint32_t *>(&sm.s_Kt[j][lane]);
            asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(s0) : "v"(kpack), "v"(u));
            asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(s1) : "v"(kpack), "v"(u));
#else
            const float2 kf = __half22float2(sm.s_Kt[j][lane]);
            s0 = __builtin_fmaf(kf.x, u, s0);
            s1 = __builtin_fmaf(kf.y, u, s1);
#endif
        }
        __syncthreads();
    }
    S_g[(lane * 2 + 0) * 64 + v_col] = s0;
    S_g[(lane * 2 + 1) * 64 + v_col] = s1;
}

// Output gate * SiLU(wg @ x) -> per-head RMSNorm(v=64) * ssm_norm
__global__ void k_nc_gdp_out_norm(float * __restrict__ out,
                                  const float * __restrict__ gate,
                                  const float * __restrict__ ssm_norm,
                                  int h_loc, float eps, int m) {
    const int row = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    if (row >= m || h >= h_loc) return;
    const int idx = (row * h_loc + h) * 64 + lane;
    const float v = out[idx] * nc_silu(gate[idx]);
    const float ss = nc_wsum64(v * v);
    const float inv = rsqrtf(ss / 64.0f + eps);
    out[idx] = v * inv * ssm_norm[h * 64 + lane];
}

// Fused GDP Output Gate * SiLU + per-head RMSNorm + per-row INT8 quant -> (pf_Ag, pf_sag)
// Eliminates writing/re-reading K.attn_out (25.2 MB/layer x 36 layers = 907 MB saved per 2048-tok chunk!)
// Grid: <<<m, 256>>>  (requires h_loc <= 48, i.e. K_dim = h_loc * 64 <= 3072)
__global__ void __launch_bounds__(256) k_nc_gdp_out_norm_q8_row(
        const float * __restrict__ out,
        const float * __restrict__ gate,
        const float * __restrict__ ssm_norm,
        int8_t * __restrict__ dst_q,
        float * __restrict__ dst_s,
        int h_loc, float eps, int m) {
    __shared__ float s_y[3072];
    __shared__ float sm[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int K_dim = h_loc * 64;
    const size_t base = (size_t) row * K_dim;
    float am = 0.0f;
    for (int h = wave; h < h_loc; h += 4) {
        const int off = h * 64 + lane;
        const float v = out[base + off] * nc_silu(gate[base + off]);
        const float ss = nc_wsum64(v * v);
        const float inv = rsqrtf(ss / 64.0f + eps);
        const float y = v * inv * ssm_norm[off];
        s_y[off] = y;
        am = fmaxf(am, fabsf(y));
    }
    am = nc_wmax64(am);
    if (lane == 0) sm[wave] = am;
    __syncthreads();
    const float g = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float id = g > 0.0f ? (127.0f / g) : 0.0f;
    if (tid == 0) dst_s[row] = g / 127.0f;
    int8_t * dst_row = dst_q + base;
    for (int i = tid; i < K_dim; i += 256) {
        int iv = __float2int_rn(s_y[i] * id);
        dst_row[i] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
}

// ---- MQA NoPE Attention + DSA Lightning Indexer ----

// Map local KV index `p_loc` through optional 64-position page table `ptab` (16 local slots/page when kv_tp==4).
__device__ __forceinline__ int nc_kv_phys(const int32_t * __restrict__ ptab, int p_loc, int kv_tp = 1) {
    if (!ptab) return p_loc;
    return (kv_tp == 4) ? ((ptab[p_loc >> 4] << 4) | (p_loc & 15))
                        : ((ptab[p_loc >> 6] << 6) | (p_loc & 63));
}

// Gather paged FP16 ikc[n_vis_loc][128] into contiguous buffer for rocBLAS prefill DSA when ptab is non-identity.
// Grid: <<<n_vis_loc, 64>>>
__global__ void __launch_bounds__(64) k_nc_ikc_gather_f16(
        const __half * __restrict__ src, const int32_t * __restrict__ ptab,
        __half * __restrict__ dst, int n_vis_loc, int kv_tp) {
    const int p = blockIdx.x;
    if (p >= n_vis_loc) return;
    const int pp = nc_kv_phys(ptab, p, kv_tp);
    const int lane = threadIdx.x;
    ((uint32_t *) (dst + (size_t) p * 128))[lane] = ((const uint32_t *) (src + (size_t) pp * 128))[lane];
}

// Store K[m][HD], V[m][HD], IK[m][idx_d] as FP16 (+ optional Q8 ikc_q8/ikc_qs and kc_q8/vc_q8 for fast sdot4!)
__global__ void k_nc_kv_store(const float * __restrict__ K,
                              const float * __restrict__ V,
                              const float * __restrict__ IK,
                              __half * __restrict__ kc,
                              __half * __restrict__ vc,
                              __half * __restrict__ ikc,
                              int p0, const int32_t * __restrict__ p0_d, int HD, int idx_d, int m,
                              int8_t * __restrict__ ikc_q8 = nullptr,
                              float * __restrict__ ikc_qs = nullptr,
                              int8_t * __restrict__ kc_q8 = nullptr,
                              float * __restrict__ kc_qs = nullptr,
                              int8_t * __restrict__ vc_q8 = nullptr,
                              float * __restrict__ vc_qs = nullptr,
                              int kv_rank = 0, int kv_tp = 1,
                              const int32_t * __restrict__ ptab = nullptr) {
    __shared__ float s_amk[4], s_amv[4], s_ami[2];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int gp = (p0_d ? *p0_d : p0) + row;
    if (kv_tp > 1 && (gp % kv_tp) != kv_rank) return;
    const int p = nc_kv_phys(ptab, (kv_tp > 1) ? (gp / kv_tp) : gp, kv_tp);
    const int tid = threadIdx.x;
    if (kc_q8 && kc_qs && vc_q8 && vc_qs && HD == 256 && blockDim.x == 256) {
        const float kv = K[(size_t) row * 256 + tid];
        const float vv = V[(size_t) row * 256 + tid];
        if (kc) kc[(size_t) p * 256 + tid] = __float2half_rn(kv);
        if (vc) vc[(size_t) p * 256 + tid] = __float2half_rn(vv);
        float amk = fabsf(kv), amv = fabsf(vv);
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            amk = fmaxf(amk, __shfl_xor(amk, off, 64));
            amv = fmaxf(amv, __shfl_xor(amv, off, 64));
        }
        if ((tid & 63) == 0) { s_amk[tid >> 6] = amk; s_amv[tid >> 6] = amv; }
        __syncthreads();
        const float gmk = fmaxf(fmaxf(s_amk[0], s_amk[1]), fmaxf(s_amk[2], s_amk[3]));
        const float gmv = fmaxf(fmaxf(s_amv[0], s_amv[1]), fmaxf(s_amv[2], s_amv[3]));
        const float idk = gmk > 0.0f ? (127.0f / gmk) : 0.0f;
        const float idv = gmv > 0.0f ? (127.0f / gmv) : 0.0f;
        int ik = __float2int_rn(kv * idk); ik = ik < -127 ? -127 : (ik > 127 ? 127 : ik);
        int iv = __float2int_rn(vv * idv); iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        kc_q8[(size_t) p * 256 + tid] = (int8_t) ik;
        vc_q8[(size_t) p * 256 + tid] = (int8_t) iv;
        if (tid == 0) { kc_qs[p] = gmk / 127.0f; vc_qs[p] = gmv / 127.0f; }
    } else {
        for (int d = tid; d < HD; d += blockDim.x) {
            kc[(size_t) p * HD + d] = __float2half_rn(K[(size_t) row * HD + d]);
            vc[(size_t) p * HD + d] = __float2half_rn(V[(size_t) row * HD + d]);
        }
    }
    if (IK && ikc) {
        if (ikc_q8 && ikc_qs && idx_d == 128 && blockDim.x >= 128) {
            const int d = tid;
            float v = 0.0f;
            if (d < 128) {
                v = IK[(size_t) row * 128 + d];
                ikc[(size_t) p * 128 + d] = __float2half_rn(v);
                float am = fabsf(v);
                am = fmaxf(am, __shfl_xor(am, 1, 64));
                am = fmaxf(am, __shfl_xor(am, 2, 64));
                am = fmaxf(am, __shfl_xor(am, 4, 64));
                am = fmaxf(am, __shfl_xor(am, 8, 64));
                am = fmaxf(am, __shfl_xor(am, 16, 64));
                am = fmaxf(am, __shfl_xor(am, 32, 64));
                if ((d & 63) == 0) s_ami[d >> 6] = am;
            }
            __syncthreads();
            if (d < 128) {
                const float am = fmaxf(s_ami[0], s_ami[1]);
                const float sc = am / 127.0f;
                const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                int iv = __float2int_rn(v * id);
                ikc_q8[(size_t) p * 128 + d] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
                if (d == 0) ikc_qs[p] = sc;
            }
        } else {
            for (int d = tid; d < idx_d; d += blockDim.x)
                ikc[(size_t) p * idx_d + d] = __float2half_rn(IK[(size_t) row * idx_d + d]);
        }
    }
}

// Fused 4-head ReLU-weighted reduction of rocBLAS HHS DSA dots (FP16, 64-aligned ldc) [nb][4][ldc] -> scores[nb][ldc]
// Vectorized 4-element uint2 loads/float4 stores! Grid: dim3(((n_vis + 3) / 4 + 255) / 256, nb), block: 256
__global__ void __launch_bounds__(256, 4) k_nc_dsa_reduce4(
        const __half * __restrict__ dots, // [nb][4][ldc]
        const float * __restrict__ iw,    // [nb][4]
        float * __restrict__ scores,      // [nb][ldc]
        int p0_strip, int n_vis, int ldc, int nb,
        int kv_rank = 0, int kv_tp = 1) {
    const int p4 = (int) blockIdx.x * 256 + threadIdx.x;
    const int p0 = p4 << 2;
    const int r = blockIdx.y;
    if (r >= nb || p0 >= n_vis) return;
    const int gpos = p0_strip + r;
    const int max_p = (kv_tp > 1) ? ((gpos >= kv_rank) ? ((gpos - kv_rank) / kv_tp) : -1) : gpos;
    if (p0 > max_p) return;
    const __half * dr = dots + (size_t) (r * 4) * ldc;
    const float * wr = iw + (size_t) r * 4;
    const float w0 = wr[0], w1 = wr[1], w2 = wr[2], w3 = wr[3];
    auto load4 = [&](int h) -> float4 {
        const uint2 u = ((const uint2 *) (dr + (size_t) h * ldc))[p4];
        const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    };
    const float4 d0 = load4(0), d1 = load4(1), d2 = load4(2), d3 = load4(3);
    const float4 tot = make_float4(
        fmaxf(d0.x, 0.0f) * w0 + fmaxf(d1.x, 0.0f) * w1 + fmaxf(d2.x, 0.0f) * w2 + fmaxf(d3.x, 0.0f) * w3,
        fmaxf(d0.y, 0.0f) * w0 + fmaxf(d1.y, 0.0f) * w1 + fmaxf(d2.y, 0.0f) * w2 + fmaxf(d3.y, 0.0f) * w3,
        fmaxf(d0.z, 0.0f) * w0 + fmaxf(d1.z, 0.0f) * w1 + fmaxf(d2.z, 0.0f) * w2 + fmaxf(d3.z, 0.0f) * w3,
        fmaxf(d0.w, 0.0f) * w0 + fmaxf(d1.w, 0.0f) * w1 + fmaxf(d2.w, 0.0f) * w2 + fmaxf(d3.w, 0.0f) * w3);
    ((float4 *) (scores + (size_t) r * ldc))[p4] = tot;
}

// 16x K-reuse Tiled DSA Lightning Indexer scores: 1 block (256 thr = 4 waves = 4 keys) scores 16 query rows!
// Grid: dim3((n_vis + 3) / 4, (m + 15) / 16), block: 256
__global__ void __launch_bounds__(256, 3) k_nc_dsa_score_pf16(
        const float * __restrict__ iq,   // [m][4][128]
        const float * __restrict__ iw,   // [m][4] (already scaled by 1/sqrt(512))
        const __half * __restrict__ ikc, // [max_ctx][128]
        float * __restrict__ scores,     // [m][stride]
        int p0, int stride, int m,
        const int32_t * __restrict__ ptab = nullptr) {
    __shared__ __half2 s_Q[16][4][64];   // 16 KB: pairs (d, d+64) for coalesced lane access
    __shared__ float   s_W[16][4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int q0 = blockIdx.y * 16;
    const int nq = (q0 + 16 <= m) ? 16 : (m - q0);
    const int p = blockIdx.x * 4 + wave;
    // Cooperatively load up to 16 query rows (4 heads x 128 dims) into LDS
    for (int idx = tid; idx < nq * 4 * 64; idx += 256) {
        const int r = idx >> 8;
        const int h = (idx >> 6) & 3;
        const int d = idx & 63;
        const float * qh = iq + (size_t) (q0 + r) * 512 + h * 128;
        s_Q[r][h][d] = __floats2half2_rn(qh[d], qh[d + 64]);
    }
    if (tid < nq * 4) s_W[tid >> 2][tid & 3] = iw[(size_t) q0 * 4 + tid];
    __syncthreads();
    if (p > p0 + q0 + nq - 1) return;
    const int pp = nc_kv_phys(ptab, p, 1);
    const __half * kp = ikc + (size_t) pp * 128;
    const float k0 = __half2float(kp[lane]);
    const float k1 = __half2float(kp[lane + 64]);
    for (int r = 0; r < nq; ++r) {
        const int row = q0 + r;
        if (p > p0 + row) continue;
        float tot = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 qf = __half22float2(s_Q[r][h][lane]);
            const float dot = nc_wsum64(qf.x * k0 + qf.y * k1);
            tot += fmaxf(dot, 0.0f) * s_W[r][h];
        }
        if (lane == 0) scores[(size_t) row * stride + p] = tot;
    }
}

// Fast 2-level 12-bit LDS histogram DSA Top-K selector (3 passes vs 34 passes = ~11x faster at 24k+ ctx!)
// Grid: <<<m, 512>>>
__global__ void __launch_bounds__(512, 2) k_nc_dsa_topk(
        const float * __restrict__ scores,
        int32_t * __restrict__ sel_idx,
        int p0, int stride, int top_k, int m,
        int kv_rank = 0, int kv_tp = 1) {
    __shared__ uint32_t hist[4096];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_cut, s_cum, s_out;
    const int row = blockIdx.x;
    if (row >= m) return;
    const int gpos = p0 + row;
    const int n = (kv_tp > 1) ? ((gpos >= kv_rank) ? ((gpos - kv_rank) / kv_tp + 1) : 0) : (gpos + 1);
    if (n <= top_k) return;
    const float * sc = scores + (size_t) row * stride;
    int32_t * dst = sel_idx + (size_t) row * top_k;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    auto fkey = [](float f) -> uint32_t {
        uint32_t u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    auto find_cut = [&](uint32_t need) {
        const int base = tid * 8;
        uint32_t s = hist[base] + hist[base + 1] + hist[base + 2] + hist[base + 3]
                   + hist[base + 4] + hist[base + 5] + hist[base + 6] + hist[base + 7];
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
        #pragma unroll
        for (int j = 7; j >= 0; --j) {
            const uint32_t h = hist[base + j];
            if (above < need && above + h >= need) {
                s_cut = (uint32_t) (base + j);
                s_cum = above;
            }
            above += h;
        }
        __syncthreads();
    };

    // Pass 1: 12-bit coarse histogram on bits [31:20] (warp-ballot aggregate 0.0f bin 0x800 to kill 64-way LDS atomic storm!)
    for (int b = tid; b < 4096; b += 512) hist[b] = 0u;
    __syncthreads();
    for (int p = tid; p < n; p += 512) {
        const uint32_t b = fkey(sc[p]) >> 20;
        const unsigned long long zmask = __ballot(b == 0x800u);
        if (b == 0x800u) {
            if (lane == (__ffsll(zmask) - 1)) atomicAdd(&hist[0x800u], (uint32_t) __popcll(zmask));
        } else {
            atomicAdd(&hist[b], 1u);
        }
    }
    __syncthreads();
    find_cut((uint32_t) top_k);
    const uint32_t cut1 = s_cut;
    const uint32_t rem1 = (uint32_t) top_k - s_cum;

    // Pass 2: emit b1 > cut1, build fine 12-bit histogram on bits [19:8] for b1 == cut1
    for (int b = tid; b < 4096; b += 512) hist[b] = 0u;
    if (tid == 0) s_out = 0u;
    __syncthreads();
    const int lane64 = tid & 63;
    const uint64_t lt_mask = (1ULL << lane64) - 1ULL;
    auto emit_warp = [&](bool cond, int p) {
        const uint64_t m = __ballot(cond);
        if (!m) return;
        const int cnt = __popcll((unsigned long long) m);
        const int first = __ffsll((unsigned long long) m) - 1;
        uint32_t base = 0u;
        if (lane64 == first) base = atomicAdd(&s_out, (uint32_t) cnt);
        base = __shfl(base, first, 64);
        if (cond) {
            const uint32_t idx = base + (uint32_t) __popcll((unsigned long long) (m & lt_mask));
            if (idx < (uint32_t) top_k) dst[idx] = p;
        }
    };
    const int n_round = (n + 511) & ~511;
    for (int p = tid; p < n_round; p += 512) {
        const bool valid = (p < n);
        const uint32_t k = valid ? fkey(sc[p]) : 0u;
        const uint32_t b1 = k >> 20;
        emit_warp(valid && (b1 > cut1), p);
        if (valid && b1 == cut1) atomicAdd(&hist[(k >> 8) & 0xFFFu], 1u);
    }
    __syncthreads();
    if (rem1 == 0u || s_out >= (uint32_t) top_k) return;
    find_cut(rem1);
    const uint32_t cut2 = s_cut;

    // Pass 3: emit b1 == cut1 && b2 > cut2, then fill ties
    for (int p = tid; p < n_round; p += 512) {
        const bool valid = (p < n);
        const uint32_t k = valid ? fkey(sc[p]) : 0u;
        emit_warp(valid && (k >> 20) == cut1 && ((k >> 8) & 0xFFFu) > cut2, p);
    }
    __syncthreads();
    if (s_out >= (uint32_t) top_k) return;
    for (int p = tid; p < n_round; p += 512) {
        const bool valid = (p < n);
        const uint32_t k = valid ? fkey(sc[p]) : 0u;
        emit_warp(valid && (k >> 20) == cut1 && ((k >> 8) & 0xFFFu) == cut2, p);
    }
}

// 4x K/V-reuse Double-Buffered Q8 sdot4 BKV=16 Deferred-Rescale Sparse MQA Prefill Attention (h_loc == 4, HD == 256):
// - Zero s_idx barrier + register-prefetched double-buffered LDS -> 1 barrier per 16 keys (3x fewer barriers!)
// - 2x less HBM2 traffic (Q8 kc_q8/vc_q8), 1 uint4 load/thread, 1 sdot4/lane!
__global__ void __launch_bounds__(256, 3) k_nc_mqa_attn_sparse4(
        const float * __restrict__ Q,       // [m][h_loc][256]
        const int8_t * __restrict__ kc_q8,  // [max_ctx][256]
        const float * __restrict__ kc_qs,   // [max_ctx]
        const int8_t * __restrict__ vc_q8,  // [max_ctx][256]
        const float * __restrict__ vc_qs,   // [max_ctx]
        const int32_t * __restrict__ sel,   // [m][top_k]
        float * __restrict__ out,           // [m][h_loc][256]
        int p0, int top_k, int m, int h_loc = 4,
        const int32_t * __restrict__ ptab = nullptr) {
    __shared__ int32_t s_K[2][16][64];      // 8 KB double-buffered
    __shared__ int32_t s_V[2][16][64];      // 8 KB double-buffered
    __shared__ float   s_ks[2][16], s_vs[2][16];
    const int row = blockIdx.x;
    const int hg = blockIdx.y * 4;
    if (row >= m || hg >= h_loc) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n_vis = p0 + row + 1;
    const bool sparse = (n_vis > top_k);
    const int n_it = sparse ? top_k : n_vis;
    const int32_t * srow = sparse ? (sel + (size_t) row * top_k) : nullptr;

    // Quantize this wave's 256-dim Q vector ONCE (4 contiguous dims per lane -> 1 int32 q_pack)
    const float4 qv = ((const float4 *) (Q + (size_t) (row * h_loc + hg + wave) * 256))[lane];
    float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
    am = nc_wmax64(am);
    const float q_sc = (am / 127.0f) * (0.0625f * 1.4426950408889634f);
    const float q_id = am > 0.0f ? (127.0f / am) : 0.0f;
    int i0 = __float2int_rn(qv.x * q_id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
    int i1 = __float2int_rn(qv.y * q_id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
    int i2 = __float2int_rn(qv.z * q_id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
    int i3 = __float2int_rn(qv.w * q_id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
    const int32_t q_pack = (int32_t) (((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                                      (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24));

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const int r = tid >> 4, c = tid & 15; // 16 rows x 16 uint4s = 256 threads

    // Prologue: load tile 0 directly into buffer 0
    {
        const int nb0 = (16 <= n_it) ? 16 : n_it;
        if (r < nb0) {
            const int p = nc_kv_phys(ptab, sparse ? srow[r] : r, 1);
            ((uint4 *) s_K[0][r])[c] = ((const uint4 *) (kc_q8 + (size_t) p * 256))[c];
            ((uint4 *) s_V[0][r])[c] = ((const uint4 *) (vc_q8 + (size_t) p * 256))[c];
            if (c == 0) { s_ks[0][r] = kc_qs[p]; s_vs[0][r] = vc_qs[p]; }
        }
    }
    __syncthreads();

    int buf = 0;
    for (int b = 0; b < n_it; b += 16) {
        const int nb = (b + 16 <= n_it) ? 16 : (n_it - b);
        const int b_nxt = b + 16;
        const int nb_nxt = (b_nxt < n_it) ? ((b_nxt + 16 <= n_it) ? 16 : (n_it - b_nxt)) : 0;
        // Issue global prefetch for next tile into registers BEFORE compute (hides HBM2 latency!)
        uint4 pk = make_uint4(0,0,0,0), pv = make_uint4(0,0,0,0);
        float pks = 0.0f, pvs = 0.0f;
        if (r < nb_nxt) {
            const int pn = nc_kv_phys(ptab, sparse ? srow[b_nxt + r] : (b_nxt + r), 1);
            pk = ((const uint4 *) (kc_q8 + (size_t) pn * 256))[c];
            pv = ((const uint4 *) (vc_q8 + (size_t) pn * 256))[c];
            if (c == 0) { pks = kc_qs[pn]; pvs = vc_qs[pn]; }
        }
        float dots[16];
        float m_blk = m_max;
        for (int j = 0; j < nb; ++j) {
            int32_t idot = __builtin_amdgcn_sdot4(q_pack, s_K[buf][j][lane], 0, false);
            idot = nc_wsum64_i32(idot);
            const float dot = (float) idot * (q_sc * s_ks[buf][j]);
            dots[j] = dot;
            if (dot > m_blk) m_blk = dot;
        }
        const float alpha = nc_exp2f(m_max - m_blk);
        l_sum *= alpha;
        a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
        m_max = m_blk;
        for (int j = 0; j < nb; ++j) {
            const float w = nc_exp2f(dots[j] - m_max);
            l_sum += w;
            const float wv = w * s_vs[buf][j];
            const uint32_t vp = (uint32_t) s_V[buf][j][lane];
            a0 = __builtin_fmaf(wv, (float)(int8_t)(vp & 0xFFu), a0);
            a1 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 8) & 0xFFu), a1);
            a2 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 16) & 0xFFu), a2);
            a3 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 24) & 0xFFu), a3);
        }
        const int nxt = buf ^ 1;
        if (r < nb_nxt) {
            ((uint4 *) s_K[nxt][r])[c] = pk;
            ((uint4 *) s_V[nxt][r])[c] = pv;
            if (c == 0) { s_ks[nxt][r] = pks; s_vs[nxt][r] = pvs; }
        }
        __syncthreads();
        buf = nxt;
    }
    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    ((float4 *) (out + (size_t) (row * h_loc + hg + wave) * 256))[lane] = make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
}

// 16x-reuse Q8 sdot4 Dense Causal Flash MQA Prefill Attention (h_loc % 4 == 0, HD == 256, p0 + m <= top_k):
// 4 waves = 4 query tokens x 4 Q-heads = 16 queries share ONE BKV=16 LDS load of kc_q8/vc_q8!
__global__ void __launch_bounds__(256, 4) k_nc_mqa_attn_dense4_q8(
        const float * __restrict__ Q,       // [m][h_loc][256]
        const int8_t * __restrict__ kc_q8,  // [max_ctx][256]
        const float * __restrict__ kc_qs,   // [max_ctx]
        const int8_t * __restrict__ vc_q8,  // [max_ctx][256]
        const float * __restrict__ vc_qs,   // [max_ctx]
        float * __restrict__ out,           // [m][h_loc][256]
        int p0, int m, int h_loc = 4,
        const int32_t * __restrict__ ptab = nullptr) {
    __shared__ int32_t s_K[16][64];         // 4 KB
    __shared__ int32_t s_V[16][64];         // 4 KB
    __shared__ float   s_ks[16], s_vs[16];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int hg = blockIdx.y * 4;
    // Reverse causal block order so longest rows launch FIRST (eliminates tail imbalance!)
    const int row0 = ((int) gridDim.x - 1 - (int) blockIdx.x) * 4;
    const int row = row0 + wave;
    const bool valid = (row < m && hg < h_loc);
    const int pos = p0 + row;
    const int max_vis = p0 + min(row0 + 3, m - 1) + 1;

    int32_t q_pack[4];
    float q_sc[4], m_max[4], l_sum[4], a0[4], a1[4], a2[4], a3[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        m_max[h] = -1e30f; l_sum[h] = 0.0f;
        a0[h] = a1[h] = a2[h] = a3[h] = 0.0f;
        if (valid) {
            const float4 qv = ((const float4 *) (Q + (size_t) (row * h_loc + hg + h) * 256))[lane];
            float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
            am = nc_wmax64(am);
            q_sc[h] = (am / 127.0f) * (0.0625f * 1.4426950408889634f);
            const float q_id = am > 0.0f ? (127.0f / am) : 0.0f;
            int i0 = __float2int_rn(qv.x * q_id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
            int i1 = __float2int_rn(qv.y * q_id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
            int i2 = __float2int_rn(qv.z * q_id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
            int i3 = __float2int_rn(qv.w * q_id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
            q_pack[h] = (int32_t) (((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                                   (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24));
        } else {
            q_pack[h] = 0; q_sc[h] = 0.0f;
        }
    }

    const int r = tid >> 4, c = tid & 15; // 16 rows x 16 uint4s = 256 threads
    for (int p_base = 0; p_base < max_vis; p_base += 16) {
        const int n_kv = min(16, max_vis - p_base);
        if (r < n_kv) {
            const int p = nc_kv_phys(ptab, p_base + r, 1);
            ((uint4 *) s_K[r])[c] = ((const uint4 *) (kc_q8 + (size_t) p * 256))[c];
            ((uint4 *) s_V[r])[c] = ((const uint4 *) (vc_q8 + (size_t) p * 256))[c];
            if (c == 0) { s_ks[r] = kc_qs[p]; s_vs[r] = vc_qs[p]; }
        }
        __syncthreads();

        if (valid) {
            const int j_end = min(n_kv, pos + 1 - p_base);
            if (j_end > 0) {
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float dots[16];
                    float m_blk = m_max[h];
                    for (int j = 0; j < j_end; ++j) {
                        int32_t idot = __builtin_amdgcn_sdot4(q_pack[h], s_K[j][lane], 0, false);
                        idot = nc_wsum64_i32(idot);
                        const float dot = (float) idot * (q_sc[h] * s_ks[j]);
                        dots[j] = dot;
                        if (dot > m_blk) m_blk = dot;
                    }
                    const float alpha = nc_exp2f(m_max[h] - m_blk);
                    l_sum[h] *= alpha;
                    a0[h] *= alpha; a1[h] *= alpha; a2[h] *= alpha; a3[h] *= alpha;
                    m_max[h] = m_blk;
                    for (int j = 0; j < j_end; ++j) {
                        const float w = nc_exp2f(dots[j] - m_max[h]);
                        l_sum[h] += w;
                        const float wv = w * s_vs[j];
                        const uint32_t vp = (uint32_t) s_V[j][lane];
                        a0[h] = __builtin_fmaf(wv, (float)(int8_t)(vp & 0xFFu), a0[h]);
                        a1[h] = __builtin_fmaf(wv, (float)(int8_t)((vp >> 8) & 0xFFu), a1[h]);
                        a2[h] = __builtin_fmaf(wv, (float)(int8_t)((vp >> 16) & 0xFFu), a2[h]);
                        a3[h] = __builtin_fmaf(wv, (float)(int8_t)((vp >> 24) & 0xFFu), a3[h]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float inv_l = l_sum[h] > 0.0f ? (1.0f / l_sum[h]) : 0.0f;
            ((float4 *) (out + (size_t) (row * h_loc + hg + h) * 256))[lane] =
                make_float4(a0[h] * inv_l, a1[h] * inv_l, a2[h] * inv_l, a3[h] * inv_l);
        }
    }
}

// Sequence-Parallel KV Prefill: pre-quantize this card's 4 Q-heads (FP32 -> Q8_0: 256B int8 + q_sc = 272B, 1.88x less PCIe!)
// Layout on all 4 cards: sp_q_pf[len][16][68_dwords] (dwords 0..63 = int8[256] 16B-aligned, dword 64 = q_sc)
// Grid: <<<len, 256>>> (4 waves = 4 local Q heads, 100% active lanes!)
__global__ void __launch_bounds__(256) k_nc_sp_q_scatter_pf(
        const float * __restrict__ Q_loc,   // [len][4][256]
        float * __restrict__ dst0,          // [len][16][68] on card 0 (uncached!)
        float * __restrict__ dst1,          // [len][16][68] on card 1
        float * __restrict__ dst2,          // [len][16][68] on card 2
        float * __restrict__ dst3,          // [len][16][68] on card 3
        int rank, int len) {
    const int row = blockIdx.x;
    if (row >= len) return;
    const int tid = threadIdx.x, hl = tid >> 6, lane = tid & 63;
    const float4 qv = ((const float4 *) (Q_loc + (size_t) (row * 4 + hl) * 256))[lane];
    float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
    am = nc_wmax64(am);
    const float q_sc = (am / 127.0f) * (0.0625f * 1.4426950408889634f);
    const float q_id = am > 0.0f ? (127.0f / am) : 0.0f;
    int i0 = __float2int_rn(qv.x * q_id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
    int i1 = __float2int_rn(qv.y * q_id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
    int i2 = __float2int_rn(qv.z * q_id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
    int i3 = __float2int_rn(qv.w * q_id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
    const uint32_t qp = ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                        (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
    // Pack 4 consecutive dwords into 16-byte uint4 on lanes 0..15 -> 16 x 16B = 256B full PCIe TLP!
    const int base_l = (lane & 15) * 4;
    const uint4 pk = make_uint4(__shfl(qp, base_l + 0, 64), __shfl(qp, base_l + 1, 64),
                                __shfl(qp, base_l + 2, 64), __shfl(qp, base_l + 3, 64));
    const size_t head_off = (size_t) (row * 16 + rank * 4 + hl) * 68;
    if (lane < 16) {
        ((uint4 *) (dst0 + head_off))[lane] = pk;
        ((uint4 *) (dst1 + head_off))[lane] = pk;
        ((uint4 *) (dst2 + head_off))[lane] = pk;
        ((uint4 *) (dst3 + head_off))[lane] = pk;
    }
    if (lane == 0) {
        dst0[head_off + 64] = q_sc;
        dst1[head_off + 64] = q_sc;
        dst2[head_off + 64] = q_sc;
        dst3[head_off + 64] = q_sc;
    }
}

// Sequence-Parallel KV Prefill: 16x K/V-reuse Q8 sdot4 MQA (ALL 16 Q-heads per block x local KV shard!)
// 4 waves x 4 Q-heads/wave = 16 Q-heads share ONE BKV=16 LDS load of local kc_q8/vc_q8!
// Each wave PUSHES (PCIe write, 0 remote reads!) its 4 heads' (m, l, o_sc, O_q8[256]) = 272B (1.94x less PCIe!) to owning card `wave`'s sp_oml_pf!
// Layout on each owning card: sp_oml_pf[4_ranks][len][4_heads][68_dwords] (dwords 0=m, 1=l, 2=o_sc, 4..67=O_q8[256] -> 16B aligned!)
// Grid: <<<len, 256>>>
__global__ void __launch_bounds__(256, 2) k_nc_mqa_attn_sp16_q8(
        const float * __restrict__ Q_all,   // [len][16][68] Q8_0 + q_sc (uncached!)
        const int8_t * __restrict__ kc_q8,  // [kv_cap][256]
        const float * __restrict__ kc_qs,   // [kv_cap]
        const int8_t * __restrict__ vc_q8,  // [kv_cap][256]
        const float * __restrict__ vc_qs,   // [kv_cap]
        const int32_t * __restrict__ sel,   // [len][top_k_loc] (local indices) or nullptr
        float * __restrict__ dst0,          // card 0 sp_oml_pf [4][len][4][68] (uncached!)
        float * __restrict__ dst1,          // card 1 sp_oml_pf
        float * __restrict__ dst2,          // card 2 sp_oml_pf
        float * __restrict__ dst3,          // card 3 sp_oml_pf
        int p0, int top_k_loc, int len, int kv_rank, int kv_tp,
        const int32_t * __restrict__ ptab = nullptr) {
    __shared__ int32_t s_K[2][16][64];      // 8 KB double-buffered
    __shared__ int32_t s_V[2][16][64];      // 8 KB double-buffered
    __shared__ float   s_ks[2][16], s_vs[2][16];
    __shared__ float   s_dots[4][4][16];    // 1 KB: Q@K^T dot products
    __shared__ int32_t s_wq[4][4][4];       // 256 B: quantized INT8 softmax weights (4 int32s = 16 keys)
    __shared__ float   s_wsc[4][4];         // 64 B: per-tile weight dequant scales
    __shared__ float   s_ladd[4][4];        // 64 B: per-tile l_sum increment
    __shared__ float   s_mblk[4][4];        // 64 B: per-tile max score
    const int row = blockIdx.x;
    if (row >= len) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int g16 = lane >> 4, l16 = lane & 15; // 4 parallel key groups x 16 lanes/key!
    const int gpos = p0 + row;
    const int n_vis_loc = (gpos >= kv_rank) ? ((gpos - kv_rank) / kv_tp + 1) : 0;
    const bool sparse = (sel != nullptr && n_vis_loc > top_k_loc);
    const int n_it = sparse ? top_k_loc : n_vis_loc;
    const int32_t * srow = sparse ? (sel + (size_t) row * top_k_loc) : nullptr;
    float * dst_base = (wave == 0) ? dst0 : (wave == 1) ? dst1 : (wave == 2) ? dst2 : dst3;

    if (n_it <= 0) {
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            float * dst = dst_base + (size_t) ((kv_rank * len + row) * 4 + hh) * 68;
            if (lane == 0) { dst[0] = -1e30f; dst[1] = 0.0f; dst[2] = 0.0f; }
            if (lane < 16) ((uint4 *) (dst + 4))[lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    // Load pre-quantized Q8_0 directly (zero half2float, zero wmax64, zero shfl gather!)
    int4 q_pack4[4];
    float q_sc[4], m_max[4], l_sum[4], a0[4], a1[4], a2[4], a3[4];
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        m_max[hh] = -1e30f; l_sum[hh] = 0.0f;
        a0[hh] = a1[hh] = a2[hh] = a3[hh] = 0.0f;
        const float * qp_base = Q_all + (size_t) (row * 16 + wave * 4 + hh) * 68;
        q_pack4[hh] = ((const int4 *) qp_base)[l16];
        q_sc[hh]    = qp_base[64];
    }

    const int r = tid >> 4, c = tid & 15;
    {
        const int nb0 = (16 <= n_it) ? 16 : n_it;
        if (r < nb0) {
            const int p = nc_kv_phys(ptab, sparse ? srow[r] : r, kv_tp);
            ((uint4 *) s_K[0][r])[c] = ((const uint4 *) (kc_q8 + (size_t) p * 256))[c];
            ((uint4 *) s_V[0][r])[c] = ((const uint4 *) (vc_q8 + (size_t) p * 256))[c];
            if (c == 0) { s_ks[0][r] = kc_qs[p]; s_vs[0][r] = vc_qs[p]; }
        }
    }
    __syncthreads();

    int buf = 0;
    for (int b = 0; b < n_it; b += 16) {
        const int nb = (b + 16 <= n_it) ? 16 : (n_it - b);
        const int b_nxt = b + 16;
        const int nb_nxt = (b_nxt < n_it) ? ((b_nxt + 16 <= n_it) ? 16 : (n_it - b_nxt)) : 0;
        uint4 pk = make_uint4(0,0,0,0), pv = make_uint4(0,0,0,0);
        float pks = 0.0f, pvs = 0.0f;
        if (r < nb_nxt) {
            const int pn = nc_kv_phys(ptab, sparse ? srow[b_nxt + r] : (b_nxt + r), kv_tp);
            pk = ((const uint4 *) (kc_q8 + (size_t) pn * 256))[c];
            pv = ((const uint4 *) (vc_q8 + (size_t) pn * 256))[c];
            if (c == 0) { pks = kc_qs[pn]; pvs = vc_qs[pn]; }
        }
        // Pass 1: 4-key-parallel 16-lane sdot4 Q@K^T (6x fewer shuffles, ds_read_b128!)
        for (int j0 = 0; j0 < nb; j0 += 4) {
            const int j = j0 + g16;
            if (j < nb) {
                const int4 kp4 = ((const int4 *) s_K[buf][j])[l16];
                const float ks = s_ks[buf][j];
                #pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    int32_t idot = 0;
                    idot = __builtin_amdgcn_sdot4(q_pack4[hh].x, kp4.x, idot, false);
                    idot = __builtin_amdgcn_sdot4(q_pack4[hh].y, kp4.y, idot, false);
                    idot = __builtin_amdgcn_sdot4(q_pack4[hh].z, kp4.z, idot, false);
                    idot = __builtin_amdgcn_sdot4(q_pack4[hh].w, kp4.w, idot, false);
                    idot += __shfl_xor(idot, 1, 64);
                    idot += __shfl_xor(idot, 2, 64);
                    idot += __shfl_xor(idot, 4, 64);
                    idot += __shfl_xor(idot, 8, 64);
                    if (l16 == 0) s_dots[wave][hh][j] = (float) idot * (q_sc[hh] * ks);
                }
            }
        }
        __builtin_amdgcn_wave_barrier();

        // Softmax + INT8 weight quantization on 4x16 lanes (g16 = head 0..3, l16 = key 0..15)!
        {
            const int hh = g16;
            const float d = (l16 < nb) ? s_dots[wave][hh][l16] : -1e30f;
            float mb = fmaxf(m_max[hh], d);
            mb = fmaxf(mb, __shfl_xor(mb, 1, 64));
            mb = fmaxf(mb, __shfl_xor(mb, 2, 64));
            mb = fmaxf(mb, __shfl_xor(mb, 4, 64));
            mb = fmaxf(mb, __shfl_xor(mb, 8, 64));
            const float w = (l16 < nb) ? nc_exp2f(d - mb) : 0.0f;
            float ws = w;
            ws += __shfl_xor(ws, 1, 64);
            ws += __shfl_xor(ws, 2, 64);
            ws += __shfl_xor(ws, 4, 64);
            ws += __shfl_xor(ws, 8, 64);
            const float wv = (l16 < nb) ? (w * s_vs[buf][l16]) : 0.0f;
            float wmax = wv;
            wmax = fmaxf(wmax, __shfl_xor(wmax, 1, 64));
            wmax = fmaxf(wmax, __shfl_xor(wmax, 2, 64));
            wmax = fmaxf(wmax, __shfl_xor(wmax, 4, 64));
            wmax = fmaxf(wmax, __shfl_xor(wmax, 8, 64));
            const float wid = (wmax > 0.0f) ? (127.0f / wmax) : 0.0f;
            int iw = __float2int_rn(wv * wid);
            iw = iw < 0 ? 0 : (iw > 127 ? 127 : iw);
            // Pack 4 consecutive keys (l16 & 3 == 0..3) into 1 int32
            const uint32_t b0 = (uint32_t) (uint8_t) iw;
            const uint32_t b1 = (uint32_t) (uint8_t) __shfl_xor(iw, 1, 64);
            const uint32_t b2 = (uint32_t) (uint8_t) __shfl_xor(iw, 2, 64);
            const uint32_t b3 = (uint32_t) (uint8_t) __shfl_xor(iw, 3, 64);
            if ((l16 & 3) == 0) {
                s_wq[wave][hh][l16 >> 2] = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            if (l16 == 0) {
                s_mblk[wave][hh] = mb;
                s_ladd[wave][hh] = ws;
                s_wsc[wave][hh]  = wmax / 127.0f;
            }
        }
        __builtin_amdgcn_wave_barrier();

        // Pass 2: 4x4 register byte-transpose (v_perm_b32) + INT8 sdot4 P@V (38.1 TOPS, 16x fewer FP32 FMAs!)
        int32_t ia0[4] = {0,0,0,0}, ia1[4] = {0,0,0,0}, ia2[4] = {0,0,0,0}, ia3[4] = {0,0,0,0};
        for (int j0 = 0; j0 < nb; j0 += 4) {
            const uint32_t u0 = (uint32_t) s_V[buf][j0 + 0][lane];
            const uint32_t u1 = (j0 + 1 < nb) ? (uint32_t) s_V[buf][j0 + 1][lane] : 0u;
            const uint32_t u2 = (j0 + 2 < nb) ? (uint32_t) s_V[buf][j0 + 2][lane] : 0u;
            const uint32_t u3 = (j0 + 3 < nb) ? (uint32_t) s_V[buf][j0 + 3][lane] : 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
            const uint32_t t01_lo = __builtin_amdgcn_perm(u1, u0, 0x05010400u);
            const uint32_t t01_hi = __builtin_amdgcn_perm(u1, u0, 0x07030602u);
            const uint32_t t23_lo = __builtin_amdgcn_perm(u3, u2, 0x05010400u);
            const uint32_t t23_hi = __builtin_amdgcn_perm(u3, u2, 0x07030602u);
            const int32_t vt0 = (int32_t) __builtin_amdgcn_perm(t23_lo, t01_lo, 0x05040100u);
            const int32_t vt1 = (int32_t) __builtin_amdgcn_perm(t23_lo, t01_lo, 0x07060302u);
            const int32_t vt2 = (int32_t) __builtin_amdgcn_perm(t23_hi, t01_hi, 0x05040100u);
            const int32_t vt3 = (int32_t) __builtin_amdgcn_perm(t23_hi, t01_hi, 0x07060302u);
#else
            const int32_t vt0 = (int32_t) ((u0 & 0xFFu) | ((u1 & 0xFFu) << 8) | ((u2 & 0xFFu) << 16) | ((u3 & 0xFFu) << 24));
            const int32_t vt1 = (int32_t) (((u0>>8)&0xFFu) | (((u1>>8)&0xFFu)<<8) | (((u2>>8)&0xFFu)<<16) | (((u3>>8)&0xFFu)<<24));
            const int32_t vt2 = (int32_t) (((u0>>16)&0xFFu) | (((u1>>16)&0xFFu)<<8) | (((u2>>16)&0xFFu)<<16) | (((u3>>16)&0xFFu)<<24));
            const int32_t vt3 = (int32_t) (((u0>>24)&0xFFu) | (((u1>>24)&0xFFu)<<8) | (((u2>>24)&0xFFu)<<16) | (((u3>>24)&0xFFu)<<24));
#endif
            const int jg = j0 >> 2;
            #pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                const int32_t wq = s_wq[wave][hh][jg];
                ia0[hh] = __builtin_amdgcn_sdot4(wq, vt0, ia0[hh], false);
                ia1[hh] = __builtin_amdgcn_sdot4(wq, vt1, ia1[hh], false);
                ia2[hh] = __builtin_amdgcn_sdot4(wq, vt2, ia2[hh], false);
                ia3[hh] = __builtin_amdgcn_sdot4(wq, vt3, ia3[hh], false);
            }
        }
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const float mb = s_mblk[wave][hh];
            const float alpha = nc_exp2f(m_max[hh] - mb);
            const float wsc = s_wsc[wave][hh];
            l_sum[hh] = l_sum[hh] * alpha + s_ladd[wave][hh];
            a0[hh] = __builtin_fmaf((float) ia0[hh], wsc, a0[hh] * alpha);
            a1[hh] = __builtin_fmaf((float) ia1[hh], wsc, a1[hh] * alpha);
            a2[hh] = __builtin_fmaf((float) ia2[hh], wsc, a2[hh] * alpha);
            a3[hh] = __builtin_fmaf((float) ia3[hh], wsc, a3[hh] * alpha);
            m_max[hh] = mb;
        }
        const int nxt = buf ^ 1;
        if (r < nb_nxt) {
            ((uint4 *) s_K[nxt][r])[c] = pk;
            ((uint4 *) s_V[nxt][r])[c] = pv;
            if (c == 0) { s_ks[nxt][r] = pks; s_vs[nxt][r] = pvs; }
        }
        __syncthreads();
        buf = nxt;
    }

    // Quantize normalized O_r to Q8_0 (256B int8 + o_sc = 272B, 1.94x less PCIe than 528B FP16!)
    // Write as 16 x 16-byte uint4 PCIe bursts on lanes 0..15!
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        float * dst = dst_base + (size_t) ((kv_rank * len + row) * 4 + hh) * 68;
        const float inv_l = (l_sum[hh] > 0.0f) ? (1.0f / l_sum[hh]) : 0.0f;
        const float y0 = a0[hh] * inv_l, y1 = a1[hh] * inv_l;
        const float y2 = a2[hh] * inv_l, y3 = a3[hh] * inv_l;
        float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        am = nc_wmax64(am);
        const float o_sc = am / 127.0f;
        const float o_id = am > 0.0f ? (127.0f / am) : 0.0f;
        int i0 = __float2int_rn(y0 * o_id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
        int i1 = __float2int_rn(y1 * o_id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
        int i2 = __float2int_rn(y2 * o_id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
        int i3 = __float2int_rn(y3 * o_id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
        const uint32_t op = ((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                            (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24);
        const int base_l = l16 * 4;
        const uint4 pk = make_uint4(__shfl(op, base_l + 0, 64), __shfl(op, base_l + 1, 64),
                                    __shfl(op, base_l + 2, 64), __shfl(op, base_l + 3, 64));
        if (lane == 0) { dst[0] = m_max[hh]; dst[1] = l_sum[hh]; dst[2] = o_sc; }
        if (lane < 16) ((uint4 *) (dst + 4))[lane] = pk;
    }
}

// Sequence-Parallel KV Prefill: 100% LOCAL exact online-softmax merge across 4 ranks for this card's 4 owned heads!
// Grid: <<<dim3(len, 4), 64>>>
__global__ void __launch_bounds__(64) k_nc_sp_mqa_merge_pf(
        const float * __restrict__ sp_oml,  // local [4][len][4][68] (uncached!)
        float * __restrict__ out,           // [len][4][256]
        int len) {
    const int row = blockIdx.x, hl = blockIdx.y, lane = threadIdx.x;
    if (row >= len) return;
    const float * p0 = sp_oml + (size_t) ((0 * len + row) * 4 + hl) * 68;
    const float * p1 = sp_oml + (size_t) ((1 * len + row) * 4 + hl) * 68;
    const float * p2 = sp_oml + (size_t) ((2 * len + row) * 4 + hl) * 68;
    const float * p3 = sp_oml + (size_t) ((3 * len + row) * 4 + hl) * 68;
    const float m0 = p0[0], l0 = p0[1], s0 = p0[2];
    const float m1 = p1[0], l1 = p1[1], s1 = p1[2];
    const float m2 = p2[0], l2 = p2[1], s2 = p2[2];
    const float m3 = p3[0], l3 = p3[1], s3 = p3[2];
    const float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    const float lw0 = (l0 > 0.0f) ? (l0 * nc_exp2f(m0 - gm)) : 0.0f;
    const float lw1 = (l1 > 0.0f) ? (l1 * nc_exp2f(m1 - gm)) : 0.0f;
    const float lw2 = (l2 > 0.0f) ? (l2 * nc_exp2f(m2 - gm)) : 0.0f;
    const float lw3 = (l3 > 0.0f) ? (l3 * nc_exp2f(m3 - gm)) : 0.0f;
    const float gl = lw0 + lw1 + lw2 + lw3;
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const float w0 = lw0 * inv_l * s0, w1 = lw1 * inv_l * s1;
    const float w2 = lw2 * inv_l * s2, w3 = lw3 * inv_l * s3;
    auto ld4 = [&](const float * p) -> float4 {
        const uint32_t u = ((const uint32_t *) (p + 4))[lane];
        return make_float4((float)(int8_t)(u & 0xFFu), (float)(int8_t)((u >> 8) & 0xFFu),
                           (float)(int8_t)((u >> 16) & 0xFFu), (float)(int8_t)((u >> 24) & 0xFFu));
    };
    const float4 o0 = ld4(p0), o1 = ld4(p1), o2 = ld4(p2), o3 = ld4(p3);
    ((float4 *) (out + (size_t) (row * 4 + hl) * 256))[lane] = make_float4(
        o0.x * w0 + o1.x * w1 + o2.x * w2 + o3.x * w3,
        o0.y * w0 + o1.y * w1 + o2.y * w2 + o3.y * w3,
        o0.z * w0 + o1.z * w1 + o2.z * w2 + o3.z * w3,
        o0.w * w0 + o1.w * w1 + o2.w * w2 + o3.w * w3);
}

// MQA NoPE Attention: 1 block (64 threads, 4 elems/lane = 256 HD) per (query_row, local_head)
__global__ void __launch_bounds__(64) k_nc_mqa_attn(
        const float * __restrict__ Q,       // [m][h_loc][256]
        const __half * __restrict__ kc,     // [max_ctx][256] or nullptr (use Q8)
        const __half * __restrict__ vc,     // [max_ctx][256] or nullptr (use Q8)
        const int32_t * __restrict__ sel,   // [m][top_k] or nullptr (dense)
        float * __restrict__ out,           // [m][h_loc][256]
        int p0, const int32_t * __restrict__ p0_d, int h_loc, int top_k, int m,
        const int8_t * __restrict__ kc_q8 = nullptr,
        const float * __restrict__ kc_qs = nullptr,
        const int8_t * __restrict__ vc_q8 = nullptr,
        const float * __restrict__ vc_qs = nullptr,
        const int32_t * __restrict__ ptab = nullptr) {
    const int row = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 0..63 -> handles 4 dims: lane, lane+64, lane+128, lane+192
    if (row >= m || h >= h_loc) return;
    const int pos = (p0_d ? *p0_d : p0) + row;
    const int n_vis = pos + 1;
    const bool sparse = (sel != nullptr && n_vis > top_k);
    const int n_it = sparse ? top_k : n_vis;
    const int32_t * srow = sparse ? (sel + (size_t) row * top_k) : nullptr;

    const float * qh = Q + (size_t) (row * h_loc + h) * 256;
    const float scale = 0.0625f; // 1 / sqrt(256)
    const float q0 = qh[lane +   0] * scale;
    const float q1 = qh[lane +  64] * scale;
    const float q2 = qh[lane + 128] * scale;
    const float q3 = qh[lane + 192] * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (!kc && kc_q8 && vc_q8) {
        const float4 qv = ((const float4 *) (Q + (size_t) (row * h_loc + h) * 256))[lane];
        float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) am = fmaxf(am, __shfl_xor(am, off, 64));
        const float q_sc = (am / 127.0f) * (0.0625f * 1.4426950408889634f);
        const float q_id = am > 0.0f ? (127.0f / am) : 0.0f;
        int i0 = __float2int_rn(qv.x * q_id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
        int i1 = __float2int_rn(qv.y * q_id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
        int i2 = __float2int_rn(qv.z * q_id); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
        int i3 = __float2int_rn(qv.w * q_id); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
        const int32_t q_pack = (int32_t) (((uint32_t)(uint8_t)(int8_t)i0) | (((uint32_t)(uint8_t)(int8_t)i1) << 8) |
                                          (((uint32_t)(uint8_t)(int8_t)i2) << 16) | (((uint32_t)(uint8_t)(int8_t)i3) << 24));
        for (int i = 0; i < n_it; ++i) {
            const int p = nc_kv_phys(ptab, sparse ? srow[i] : i, 1);
            const int32_t kp = ((const int32_t *) (kc_q8 + (size_t) p * 256))[lane];
            int32_t idot = __builtin_amdgcn_sdot4(q_pack, kp, 0, false);
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) idot += __shfl_xor(idot, off, 64);
            const float dot = (float) idot * (q_sc * kc_qs[p]);
            const float nm = fmaxf(m_max, dot);
            const float alpha = exp2f(m_max - nm);
            const float beta  = exp2f(dot - nm);
            l_sum = l_sum * alpha + beta;
            const float wv = beta * vc_qs[p];
            const uint32_t vp = (uint32_t) ((const int32_t *) (vc_q8 + (size_t) p * 256))[lane];
            a0 = __builtin_fmaf(wv, (float)(int8_t)(vp & 0xFFu), a0 * alpha);
            a1 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 8) & 0xFFu), a1 * alpha);
            a2 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 16) & 0xFFu), a2 * alpha);
            a3 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 24) & 0xFFu), a3 * alpha);
            m_max = nm;
        }
        const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
        ((float4 *) (out + (size_t) (row * h_loc + h) * 256))[lane] =
            make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
        return;
    }
    for (int i = 0; i < n_it; ++i) {
        const int p = sparse ? srow[i] : i;
        const __half * kp = kc + (size_t) p * 256;
        const __half * vp = vc + (size_t) p * 256;
        float dot = q0 * __half2float(kp[lane +   0]) + q1 * __half2float(kp[lane +  64])
                  + q2 * __half2float(kp[lane + 128]) + q3 * __half2float(kp[lane + 192]);
        dot = nc_wsum64(dot);
        const float nm = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - nm);
        const float beta  = __expf(dot - nm);
        l_sum = l_sum * alpha + beta;
        a0 = a0 * alpha + beta * __half2float(vp[lane +   0]);
        a1 = a1 * alpha + beta * __half2float(vp[lane +  64]);
        a2 = a2 * alpha + beta * __half2float(vp[lane + 128]);
        a3 = a3 * alpha + beta * __half2float(vp[lane + 192]);
        m_max = nm;
    }
    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    float * oh = out + (size_t) (row * h_loc + h) * 256;
    oh[lane +   0] = a0 * inv_l;
    oh[lane +  64] = a1 * inv_l;
    oh[lane + 128] = a2 * inv_l;
    oh[lane + 192] = a3 * inv_l;
}


// ---- Vectorized 16-byte (uint4 = 8 BF16s) 2-Hop P2P BF16 All-Reduce + Fused Tails ----

__device__ __forceinline__ uint4 nc_pack8_bf16(const float4 a, const float4 b) {
    return make_uint4(
        (uint32_t) nc_f32_to_bf16(a.x) | ((uint32_t) nc_f32_to_bf16(a.y) << 16),
        (uint32_t) nc_f32_to_bf16(a.z) | ((uint32_t) nc_f32_to_bf16(a.w) << 16),
        (uint32_t) nc_f32_to_bf16(b.x) | ((uint32_t) nc_f32_to_bf16(b.y) << 16),
        (uint32_t) nc_f32_to_bf16(b.z) | ((uint32_t) nc_f32_to_bf16(b.w) << 16));
}

__device__ __forceinline__ void nc_add8_bf16(float4 & a, float4 & b, const uint4 u) {
    a.x += nc_bf16_to_f32(u.x & 0xffffu); a.y += nc_bf16_to_f32(u.x >> 16);
    a.z += nc_bf16_to_f32(u.y & 0xffffu); a.w += nc_bf16_to_f32(u.y >> 16);
    b.x += nc_bf16_to_f32(u.z & 0xffffu); b.y += nc_bf16_to_f32(u.z >> 16);
    b.z += nc_bf16_to_f32(u.w & 0xffffu); b.w += nc_bf16_to_f32(u.w >> 16);
}

__global__ void __launch_bounds__(256) k_nc_p2p_allreduce_tp4(
        float * __restrict__ buf,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        uint32_t * my_f0, uint32_t * my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * p2_f1,
        int n, const uint32_t * __restrict__ seq_base_d, uint32_t seq_off) {
    const int tid = threadIdx.x;
    const uint32_t seq = (seq_base_d ? *seq_base_d : 0u) + seq_off;
    const int n8 = n >> 3;
    float4 * b4 = (float4 *) buf;
    const uint4 * mi0 = (const uint4 *) my_in0;
    const uint4 * mi1 = (const uint4 *) my_in1;
    uint4 * p1 = (uint4 *) p1_in0;
    uint4 * p2 = (uint4 *) p2_in1;

    // Hop 1 push: c -> c^1 (16-byte uint4 PCIe stores!)
    for (int i = tid; i < n8; i += 256)
        p1[i] = nc_pack8_bf16(b4[i * 2 + 0], b4[i * 2 + 1]);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

    if (tid == 0) {
        while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Hop 1 sum + Hop 2 push: c -> c^2
    for (int i = tid; i < n8; i += 256) {
        float4 a0 = b4[i * 2 + 0], a1 = b4[i * 2 + 1];
        nc_add8_bf16(a0, a1, mi0[i]);
        b4[i * 2 + 0] = a0; b4[i * 2 + 1] = a1;
        p2[i] = nc_pack8_bf16(a0, a1);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

    if (tid == 0) {
        while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Hop 2 final sum
    for (int i = tid; i < n8; i += 256) {
        float4 a0 = b4[i * 2 + 0], a1 = b4[i * 2 + 1];
        nc_add8_bf16(a0, a1, mi1[i]);
        b4[i * 2 + 0] = a0; b4[i * 2 + 1] = a1;
    }
}

// Fused 2-Hop P2P BF16 All-Reduce + 3-stream HC Write + optional next HC Read+RMSNorm (384 threads = 1 uint4/thread for D=3072)!
__global__ void __launch_bounds__(384) k_nc_p2p_allreduce_hc_write_tp4(
        float * __restrict__ buf,
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_w,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        uint32_t * my_f0, uint32_t * my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * p2_f1,
        int D, const uint32_t * __restrict__ seq_base_d, uint32_t seq_off,
        const float * __restrict__ next_hc_w = nullptr,
        const float * __restrict__ next_norm_w = nullptr,
        float * __restrict__ next_out = nullptr,
        float eps = 1e-5f) {
    __shared__ float s_sum[6];
    const int tid = threadIdx.x;
    const int wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = (seq_base_d ? *seq_base_d : 0u) + seq_off;
    const int n8 = D >> 3; // 384 for D=3072 -> 1 uint4 per thread, kept in registers across BOTH hops!
    float4 * b4 = (float4 *) buf;
    const uint4 * mi0 = (const uint4 *) my_in0;
    const uint4 * mi1 = (const uint4 *) my_in1;
    uint4 * p1 = (uint4 *) p1_in0;
    uint4 * p2 = (uint4 *) p2_in1;

    float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
    if (tid < n8) {
        a0 = b4[tid * 2 + 0];
        a1 = b4[tid * 2 + 1];
        p1[tid] = nc_pack8_bf16(a0, a1);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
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
            __builtin_amdgcn_s_sleep(1);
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

    float4 n0 = make_float4(0,0,0,0), n1 = make_float4(0,0,0,0);
    float ss = 0.0f;
    if (tid < n8) {
        nc_add8_bf16(a0, a1, mi1[tid]);
        const int d0 = tid * 2 + 0, d1 = tid * 2 + 1;
        const float4 x00 = s0[d0], x10 = s1[d0], x20 = s2[d0];
        const float4 y00 = make_float4(m00*x00.x + m01*x10.x + m02*x20.x + w0*a0.x,
                                       m00*x00.y + m01*x10.y + m02*x20.y + w0*a0.y,
                                       m00*x00.z + m01*x10.z + m02*x20.z + w0*a0.z,
                                       m00*x00.w + m01*x10.w + m02*x20.w + w0*a0.w);
        const float4 y10 = make_float4(m10*x00.x + m11*x10.x + m12*x20.x + w1*a0.x,
                                       m10*x00.y + m11*x10.y + m12*x20.y + w1*a0.y,
                                       m10*x00.z + m11*x10.z + m12*x20.z + w1*a0.z,
                                       m10*x00.w + m11*x10.w + m12*x20.w + w1*a0.w);
        const float4 y20 = make_float4(m20*x00.x + m21*x10.x + m22*x20.x + w2*a0.x,
                                       m20*x00.y + m21*x10.y + m22*x20.y + w2*a0.y,
                                       m20*x00.z + m21*x10.z + m22*x20.z + w2*a0.z,
                                       m20*x00.w + m21*x10.w + m22*x20.w + w2*a0.w);
        s0[d0] = y00; s1[d0] = y10; s2[d0] = y20;

        const float4 x01 = s0[d1], x11 = s1[d1], x21 = s2[d1];
        const float4 y01 = make_float4(m00*x01.x + m01*x11.x + m02*x21.x + w0*a1.x,
                                       m00*x01.y + m01*x11.y + m02*x21.y + w0*a1.y,
                                       m00*x01.z + m01*x11.z + m02*x21.z + w0*a1.z,
                                       m00*x01.w + m01*x11.w + m02*x21.w + w0*a1.w);
        const float4 y11 = make_float4(m10*x01.x + m11*x11.x + m12*x21.x + w1*a1.x,
                                       m10*x01.y + m11*x11.y + m12*x21.y + w1*a1.y,
                                       m10*x01.z + m11*x11.z + m12*x21.z + w1*a1.z,
                                       m10*x01.w + m11*x11.w + m12*x21.w + w1*a1.w);
        const float4 y21 = make_float4(m20*x01.x + m21*x11.x + m22*x21.x + w2*a1.x,
                                       m20*x01.y + m21*x11.y + m22*x21.y + w2*a1.y,
                                       m20*x01.z + m21*x11.z + m22*x21.z + w2*a1.z,
                                       m20*x01.w + m21*x11.w + m22*x21.w + w2*a1.w);
        s0[d1] = y01; s1[d1] = y11; s2[d1] = y21;

        if (next_hc_w) {
            const float fw0 = next_hc_w[0], fw1 = next_hc_w[1], fw2 = next_hc_w[2];
            n0 = make_float4(fw0*y00.x + fw1*y10.x + fw2*y20.x, fw0*y00.y + fw1*y10.y + fw2*y20.y,
                             fw0*y00.z + fw1*y10.z + fw2*y20.z, fw0*y00.w + fw1*y10.w + fw2*y20.w);
            n1 = make_float4(fw0*y01.x + fw1*y11.x + fw2*y21.x, fw0*y01.y + fw1*y11.y + fw2*y21.y,
                             fw0*y01.z + fw1*y11.z + fw2*y21.z, fw0*y01.w + fw1*y11.w + fw2*y21.w);
            ss = n0.x*n0.x + n0.y*n0.y + n0.z*n0.z + n0.w*n0.w
               + n1.x*n1.x + n1.y*n1.y + n1.z*n1.z + n1.w*n1.w;
        }
    }
    if (next_hc_w) {
        ss = nc_wsum64(ss);
        if (lane == 0) s_sum[wave] = ss;
        __syncthreads();
        const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + s_sum[4] + s_sum[5];
        const float inv = rsqrtf(tot / (float) D + eps);
        if (tid < n8) {
            const float4 * nw4 = (const float4 *) next_norm_w;
            float4 * o4 = (float4 *) next_out;
            const float4 nw0 = nw4[tid * 2 + 0], nw1 = nw4[tid * 2 + 1];
            o4[tid * 2 + 0] = make_float4(n0.x*inv*nw0.x, n0.y*inv*nw0.y, n0.z*inv*nw0.z, n0.w*inv*nw0.w);
            o4[tid * 2 + 1] = make_float4(n1.x*inv*nw1.x, n1.y*inv*nw1.y, n1.z*inv*nw1.z, n1.w*inv*nw1.w);
        }
    }
}

// ---- Local Q4_0 Pack/Unpack for 10-12 GB/s Hardware SDMA 2-Hop Prefill All-Reduce! ----
// Flat layout: [0 .. n/2 - 1] = uint8_t q4[n/2], [n/2 .. n/2 + (n/32)*2 - 1] = __half d[n/32] (18 B / 32 floats).

__global__ void __launch_bounds__(256) k_nc_q4_pack(const float * __restrict__ src, uint8_t * __restrict__ dst, int n) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = n >> 5;
    if (blk >= nblk) return;
    const float v = src[(blk << 5) + lane];
    const float amax = nc_amax32(fabsf(v));
    const float d = amax / 7.0f;
    const float id = amax > 0.0f ? (7.0f / amax) : 0.0f;
    int iv = __float2int_rn(v * id);
    iv = iv < -7 ? -7 : (iv > 7 ? 7 : iv);
    const uint32_t nib = (uint32_t) (iv + 8);
    const uint32_t hi = __shfl_xor(nib, 16, 32);
    if (lane < 16) dst[(blk << 4) + lane] = (uint8_t) (nib | (hi << 4));
    if (lane == 0) ((__half *) (dst + (n >> 1)))[blk] = __float2half_rn(d);
}

__global__ void __launch_bounds__(256) k_nc_q4_add_repack(
        float * __restrict__ buf, const uint8_t * __restrict__ in_q4, uint8_t * __restrict__ out_q4, int n) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = n >> 5;
    if (blk >= nblk) return;
    const int half_n = n >> 1;
    const float d0 = __half2float(((const __half *) (in_q4 + half_n))[blk]);
    const uint8_t pk = in_q4[(blk << 4) + (lane & 15)];
    const int q0 = (int) ((lane < 16) ? (pk & 0x0fu) : (pk >> 4)) - 8;
    const float s = buf[(blk << 5) + lane] + (float) q0 * d0;
    buf[(blk << 5) + lane] = s;
    const float amax = nc_amax32(fabsf(s));
    const float d = amax / 7.0f;
    const float id = amax > 0.0f ? (7.0f / amax) : 0.0f;
    int iv = __float2int_rn(s * id);
    iv = iv < -7 ? -7 : (iv > 7 ? 7 : iv);
    const uint32_t nib = (uint32_t) (iv + 8);
    const uint32_t hi = __shfl_xor(nib, 16, 32);
    if (lane < 16) out_q4[(blk << 4) + lane] = (uint8_t) (nib | (hi << 4));
    if (lane == 0) ((__half *) (out_q4 + half_n))[blk] = __float2half_rn(d);
}

__global__ void __launch_bounds__(256) k_nc_q4_add(float * __restrict__ buf, const uint8_t * __restrict__ in_q4, int n) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = n >> 5;
    if (blk >= nblk) return;
    const float d1 = __half2float(((const __half *) (in_q4 + (n >> 1)))[blk]);
    const uint8_t pk = in_q4[(blk << 4) + (lane & 15)];
    const int q1 = (int) ((lane < 16) ? (pk & 0x0fu) : (pk >> 4)) - 8;
    buf[(blk << 5) + lane] += (float) q1 * d1;
}

__global__ void __launch_bounds__(256) k_nc_q4_unpack(float * __restrict__ buf, const uint8_t * __restrict__ in_q4, int n) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = n >> 5;
    if (blk >= nblk) return;
    const float d1 = __half2float(((const __half *) (in_q4 + (n >> 1)))[blk]);
    const uint8_t pk = in_q4[(blk << 4) + (lane & 15)];
    const int q1 = (int) ((lane < 16) ? (pk & 0x0fu) : (pk >> 4)) - 8;
    buf[(blk << 5) + lane] = (float) q1 * d1;
}

// Fused Hop-2 RS kernel: add in_q4 (length h_n) into buf (length h_n), AND pack either lower (pack_hi=0) or upper (pack_hi=1)
// quarter (length q = h_n/2) into out_q4 in ONE pass!
__global__ void __launch_bounds__(256) k_nc_q4_add_pack_quarter(
        float * __restrict__ buf, const uint8_t * __restrict__ in_q4, uint8_t * __restrict__ out_q4,
        int h_n, int pack_hi) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = h_n >> 5;
    if (blk >= nblk) return;
    const float d0 = __half2float(((const __half *) (in_q4 + (h_n >> 1)))[blk]);
    const uint8_t pk = in_q4[(blk << 4) + (lane & 15)];
    const int q0 = (int) ((lane < 16) ? (pk & 0x0fu) : (pk >> 4)) - 8;
    const float s = buf[(blk << 5) + lane] + (float) q0 * d0;
    buf[(blk << 5) + lane] = s;
    const int q_nblk = nblk >> 1;
    const int in_target = pack_hi ? (blk >= q_nblk) : (blk < q_nblk);
    if (in_target) {
        const int oblk = pack_hi ? (blk - q_nblk) : blk;
        const int q_n = h_n >> 1;
        const float amax = nc_amax32(fabsf(s));
        const float d = amax / 7.0f;
        const float id = amax > 0.0f ? (7.0f / amax) : 0.0f;
        int iv = __float2int_rn(s * id);
        iv = iv < -7 ? -7 : (iv > 7 ? 7 : iv);
        const uint32_t nib = (uint32_t) (iv + 8);
        const uint32_t hi = __shfl_xor(nib, 16, 32);
        if (lane < 16) out_q4[(oblk << 4) + lane] = (uint8_t) (nib | (hi << 4));
        if (lane == 0) ((__half *) (out_q4 + (q_n >> 1)))[oblk] = __float2half_rn(d);
    }
}

// Multi-block (grid.x <= 32, deadlock-free!) Q4_0-compressed 2-Hop P2P All-Reduce for prefill (3.55x less PCIe bytes than BF16!)
// Layout in ar_in: [0 .. n/2 - 1] = uint8_t q4[n/2] (packed 2 nibbles/byte, signed [-7..+7]+8), [n/2 .. n/2 + (n/32)*2 - 1] = __half d[n/32].
__global__ void __launch_bounds__(256) k_nc_p2p_allreduce_prefill_q4_tp4(
        float * __restrict__ buf,
        const uint8_t * __restrict__ my_in0, const uint8_t * __restrict__ my_in1,
        uint32_t * my_f0, uint32_t * my_f1,
        uint8_t * __restrict__ p1_in0, uint32_t * p1_f0,
        uint8_t * __restrict__ p2_in1, uint32_t * p2_f1,
        int n, uint32_t seq) {
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const int tid = threadIdx.x;
    const int sub = tid >> 5;          // 0..7 (8 sub-waves of 32 lanes)
    const int lane = tid & 31;         // 0..31
    const int nblk = n >> 5;           // 32-element Q4 blocks
    const int chunk = (nblk + nb - 1) / nb;
    const int b0 = b * chunk;
    const int b1 = min(b0 + chunk, nblk);
    const int half_n = n >> 1;

    uint8_t * p1_q = p1_in0;
    __half * p1_d  = (__half *) (p1_in0 + half_n);
    uint8_t * p2_q = p2_in1;
    __half * p2_d  = (__half *) (p2_in1 + half_n);
    const uint8_t * m0_q = my_in0;
    const __half * m0_d  = (const __half *) (my_in0 + half_n);
    const uint8_t * m1_q = my_in1;
    const __half * m1_d  = (const __half *) (my_in1 + half_n);

    // Hop 1 push: 32 floats -> 16 bytes (packed pairs of 4-bit ints) + 1 fp16 scale (18 B/blk!)
    for (int blk = b0 + sub; blk < b1; blk += 8) {
        const float v = buf[(blk << 5) + lane];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 7.0f;
        const float id = amax > 0.0f ? (7.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -7 ? -7 : (iv > 7 ? 7 : iv);
        const uint32_t nib = (uint32_t) (iv + 8);
        const uint32_t hi = __shfl_xor(nib, 16, 32);
        if (lane < 16) p1_q[(blk << 4) + lane] = (uint8_t) (nib | (hi << 4));
        if (lane == 0) p1_d[blk] = __float2half_rn(d);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Hop 1 sum + Hop 2 push
    for (int blk = b0 + sub; blk < b1; blk += 8) {
        const float d0 = __half2float(m0_d[blk]);
        const uint8_t pk = m0_q[(blk << 4) + (lane & 15)];
        const int q0 = (int) ((lane < 16) ? (pk & 0x0fu) : (pk >> 4)) - 8;
        const float s = buf[(blk << 5) + lane] + (float) q0 * d0;
        buf[(blk << 5) + lane] = s;
        const float amax = nc_amax32(fabsf(s));
        const float d = amax / 7.0f;
        const float id = amax > 0.0f ? (7.0f / amax) : 0.0f;
        int iv = __float2int_rn(s * id);
        iv = iv < -7 ? -7 : (iv > 7 ? 7 : iv);
        const uint32_t nib = (uint32_t) (iv + 8);
        const uint32_t hi = __shfl_xor(nib, 16, 32);
        if (lane < 16) p2_q[(blk << 4) + lane] = (uint8_t) (nib | (hi << 4));
        if (lane == 0) p2_d[blk] = __float2half_rn(d);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p2_f1 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Hop 2 final sum
    for (int blk = b0 + sub; blk < b1; blk += 8) {
        const float d1 = __half2float(m1_d[blk]);
        const uint8_t pk = m1_q[(blk << 4) + (lane & 15)];
        const int q1 = (int) ((lane < 16) ? (pk & 0x0fu) : (pk >> 4)) - 8;
        buf[(blk << 5) + lane] += (float) q1 * d1;
    }
}

// Multi-block (grid.x <= 32, deadlock-free!) Q8_0-compressed 2-Hop P2P All-Reduce for prefill (44% less PCIe bytes than BF16!)
// Layout in ar_in (allocated M_MAX*D*2 bytes): [0 .. n-1] = int8_t q[n], [n .. n + (n/32)*4 - 1] = float d[n/32].
__global__ void __launch_bounds__(256) k_nc_p2p_allreduce_prefill_q8_tp4(
        float * __restrict__ buf,
        const uint8_t * __restrict__ my_in0, const uint8_t * __restrict__ my_in1,
        uint32_t * my_f0, uint32_t * my_f1,
        uint8_t * __restrict__ p1_in0, uint32_t * p1_f0,
        uint8_t * __restrict__ p2_in1, uint32_t * p2_f1,
        int n, uint32_t seq) {
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const int tid = threadIdx.x;
    const int sub = tid >> 5;          // 0..7 (8 sub-waves of 32 lanes)
    const int lane = tid & 31;         // 0..31
    const int nblk = n >> 5;           // 32-element Q8 blocks
    const int chunk = (nblk + nb - 1) / nb;
    const int b0 = b * chunk;
    const int b1 = min(b0 + chunk, nblk);

    int8_t * p1_q = (int8_t *) p1_in0;
    float * p1_d  = (float *) (p1_in0 + n);
    int8_t * p2_q = (int8_t *) p2_in1;
    float * p2_d  = (float *) (p2_in1 + n);
    const int8_t * m0_q = (const int8_t *) my_in0;
    const float * m0_d  = (const float *) (my_in0 + n);
    const int8_t * m1_q = (const int8_t *) my_in1;
    const float * m1_d  = (const float *) (my_in1 + n);

    // Hop 1 push: quantize 32 floats -> int8 + scale
    for (int blk = b0 + sub; blk < b1; blk += 8) {
        const float v = buf[(blk << 5) + lane];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        p1_q[(blk << 5) + lane] = (int8_t) iv;
        if (lane == 0) p1_d[blk] = d;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Hop 1 sum + Hop 2 push
    for (int blk = b0 + sub; blk < b1; blk += 8) {
        const float d0 = m0_d[blk];
        const float s = buf[(blk << 5) + lane] + (float) m0_q[(blk << 5) + lane] * d0;
        buf[(blk << 5) + lane] = s;
        const float amax = nc_amax32(fabsf(s));
        const float d = amax / 127.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(s * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        p2_q[(blk << 5) + lane] = (int8_t) iv;
        if (lane == 0) p2_d[blk] = d;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p2_f1 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Hop 2 final sum
    for (int blk = b0 + sub; blk < b1; blk += 8) {
        const float d1 = m1_d[blk];
        buf[(blk << 5) + lane] += (float) m1_q[(blk << 5) + lane] * d1;
    }
}

// Multi-block (grid.x <= 32, strictly < 60 CUs -> deadlock-free!) 2-Hop P2P BF16 All-Reduce for prefill!
__global__ void __launch_bounds__(256) k_nc_p2p_allreduce_prefill_tp4(
        float * __restrict__ buf,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        uint32_t * my_f0, uint32_t * my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * p2_f1,
        int n, uint32_t seq) {
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const int tid = threadIdx.x;
    const int n8 = n >> 3;
    const int chunk = (n8 + nb - 1) / nb;
    const int i0 = b * chunk;
    const int i1 = min(i0 + chunk, n8);
    float4 * b4 = (float4 *) buf;
    const uint4 * mi0 = (const uint4 *) my_in0;
    const uint4 * mi1 = (const uint4 *) my_in1;
    uint4 * p1 = (uint4 *) p1_in0;
    uint4 * p2 = (uint4 *) p2_in1;

    for (int i = i0 + tid; i < i1; i += 256)
        p1[i] = nc_pack8_bf16(b4[i * 2 + 0], b4[i * 2 + 1]);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    for (int i = i0 + tid; i < i1; i += 256) {
        float4 a0 = b4[i * 2 + 0], a1 = b4[i * 2 + 1];
        nc_add8_bf16(a0, a1, mi0[i]);
        b4[i * 2 + 0] = a0; b4[i * 2 + 1] = a1;
        p2[i] = nc_pack8_bf16(a0, a1);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p2_f1 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    for (int i = i0 + tid; i < i1; i += 256) {
        float4 a0 = b4[i * 2 + 0], a1 = b4[i * 2 + 1];
        nc_add8_bf16(a0, a1, mi1[i]);
        b4[i * 2 + 0] = a0; b4[i * 2 + 1] = a1;
    }
}

// Fused 2-Hop P2P BF16 All-Reduce + RMSNorm for MoE routed[768] -> out[768] (n <= 2048, n % 8 == 0)!
__global__ void __launch_bounds__(256) k_nc_p2p_allreduce_rmsnorm_tp4(
        float * __restrict__ buf,
        const float * __restrict__ norm_w,
        float * __restrict__ out,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        uint32_t * my_f0, uint32_t * my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * p2_f1,
        int n, float eps, const uint32_t * __restrict__ seq_base_d, uint32_t seq_off) {
    __shared__ float s_sum[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = (seq_base_d ? *seq_base_d : 0u) + seq_off;
    const int n8 = n >> 3; // 96 for n=768 -> single iteration for tid < 96!
    float4 * b4 = (float4 *) buf;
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
            __builtin_amdgcn_s_sleep(1);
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
            __builtin_amdgcn_s_sleep(1);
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
    if (lane == 0) s_sum[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float) n + eps);
    if (tid < n8) {
        const float4 * nw4 = (const float4 *) norm_w;
        float4 * o4 = (float4 *) out;
        const float4 w0 = nw4[tid * 2 + 0], w1 = nw4[tid * 2 + 1];
        o4[tid * 2 + 0] = make_float4(r0.x*inv*w0.x, r0.y*inv*w0.y, r0.z*inv*w0.z, r0.w*inv*w0.w);
        o4[tid * 2 + 1] = make_float4(r1.x*inv*w1.x, r1.y*inv*w1.y, r1.z*inv*w1.z, r1.w*inv*w1.w);
    }
}

// ---- Local Argmax over nvl logits ----

__global__ void __launch_bounds__(256) k_nc_argmax(
        const float * __restrict__ logits, int nvl, int id_off,
        float * __restrict__ out_v, int32_t * __restrict__ out_i) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    const int tid = threadIdx.x;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < nvl; i += 256) {
        const float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *out_v = sv[0];
        *out_i = si[0] + id_off;
    }
}

} // namespace nc
