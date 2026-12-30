// NemoChonk (Mistral 5 Nano 95B-A7B) TP2/TP4 bring-up & inference engine.
#pragma once

#include "nc_hparams.h"
#include "nc_kernels.h"
#include "nc_decode_graph.h"
#include "nc_mtp.h"
#include "nc_engram.h"
#include "nc_eagle3.h"

namespace nc {
// Per-row Q8_0 -> INT8 weight quantization (load-time, 1 block/row)
static __global__ void __launch_bounds__(256) k_nc_q8_to_row_i8(
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        int8_t * __restrict__ dst, float * __restrict__ sc, int K) {
    __shared__ float sm[4];
    const int r = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int8_t * rq = qv + (size_t) r * K;
    const __half * rs = qs + (size_t) r * (K >> 5);
    float am = 0.0f;
    for (int i = tid; i < K; i += 256) {
        const float v = (float) rq[i] * __half2float(rs[i >> 5]);
        am = fmaxf(am, fabsf(v));
    }
    am = nc_wmax64(am);
    if (lane == 0) sm[wave] = am;
    __syncthreads();
    const float g = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float id = g > 0.0f ? (127.0f / g) : 0.0f;
    if (tid == 0) sc[r] = g / 127.0f;
    int8_t * out = dst + (size_t) r * K;
    for (int i = tid; i < K; i += 256) {
        const float v = (float) rq[i] * __half2float(rs[i >> 5]);
        int iv = __float2int_rn(v * id);
        out[i] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
}

// Per-row FP32/FP16 -> INT8 activation quantization (optional fused ReLU^2-clamp16!)
template <bool RELU_SQR = false, typename SRC_T = float>
static __global__ void __launch_bounds__(256) k_nc_quant_row_i8(
        const SRC_T * __restrict__ src, int8_t * __restrict__ dst, float * __restrict__ sc, int K) {
    __shared__ float sm[4];
    const int r = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const SRC_T * row = src + (size_t) r * K;
    float am = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float v = nc_raw_to_f32(row[i]);
        if constexpr (RELU_SQR) v = nc_relu_sqr_clamp16(v);
        am = fmaxf(am, fabsf(v));
    }
    am = nc_wmax64(am);
    if (lane == 0) sm[wave] = am;
    __syncthreads();
    const float g = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float id = g > 0.0f ? (127.0f / g) : 0.0f;
    if (tid == 0) sc[r] = g / 127.0f;
    int8_t * out = dst + (size_t) r * K;
    for (int i = tid; i < K; i += 256) {
        float v = nc_raw_to_f32(row[i]);
        if constexpr (RELU_SQR) v = nc_relu_sqr_clamp16(v);
        int iv = __float2int_rn(v * id);
        out[i] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
}

// Fused RMSNorm(routed[m, D_tot]) + slice [slice_off .. slice_off + dl - 1] + per-row INT8 quant -> (pf_Ag, pf_sag)
static __global__ void __launch_bounds__(256) k_nc_rmsnorm_slice_q8_row(
        const float * __restrict__ x, const float * __restrict__ w,
        int8_t * __restrict__ dst_q, float * __restrict__ dst_s,
        int D_tot, int slice_off, int dl, float eps, int m) {
    __shared__ float s_sum[4], s_max[4];
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (row >= m) return;
    const float * xr = x + (size_t) row * D_tot;
    float ss = 0.0f;
    for (int i = tid; i < D_tot; i += 256) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) s_sum[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / (float) D_tot + eps);
    float am = 0.0f;
    for (int i = tid; i < dl; i += 256) {
        const int g = slice_off + i;
        am = fmaxf(am, fabsf(xr[g] * inv * w[g]));
    }
    am = nc_wmax64(am);
    if (lane == 0) s_max[wave] = am;
    __syncthreads();
    const float gam = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const float id = gam > 0.0f ? (127.0f / gam) : 0.0f;
    if (tid == 0) dst_s[row] = gam / 127.0f;
    int8_t * out = dst_q + (size_t) row * dl;
    for (int i = tid; i < dl; i += 256) {
        const int g = slice_off + i;
        int iv = __float2int_rn((xr[g] * inv * w[g]) * id);
        out[i] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    }
}

// Pure INT8->INT32 gfx906 W8A8 GEMM (BN=128: 2 waves/SIMD, 16.9 KB LDS; BN=64: 3 waves/SIMD, 12.8 KB LDS)
template <int BN = 128, typename OUT_T = float, bool RELU_SQR = false, bool ACC = false>
static __global__ void __launch_bounds__(256, BN == 64 ? 3 : 2) k_nc_pf_gemm_w8a8(
        const int8_t * __restrict__ A, const float * __restrict__ sa, int M,
        const int8_t * __restrict__ W, const float * __restrict__ sw, int N,
        int K, OUT_T * __restrict__ C) {
    constexpr int WN = (BN == 64 ? 4 : 8);
    __shared__ int32_t sW[16][BN + 4];
    __shared__ int32_t sA[16][132];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int wy = wave >> 1, wx = wave & 1, ty = lane >> 3, tx = lane & 7;
    const int w_off_lds = wy * (BN / 2) + ty * 4, a_off_lds = wx * 64 + tx * 4;
    const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = 8 * gx, fy = (lin / per) * 8;
    const int gs = min((int) gridDim.y - fy, 8), rem = lin - (fy / 8) * per;
    const int n0 = (rem / gs) * BN, m0 = (fy + rem % gs) * 128;

    int32_t acc[WN][8] = {};
    const int lr_w = (BN == 64) ? (tid >> 2) : (tid >> 1);
    const int lk_w = (BN == 64) ? ((tid & 3) * 16) : ((tid & 1) * 32);
    const int lr_a = tid >> 1, lk_a = (tid & 1) * 32;
    const int8_t * wp = W + (size_t) min(n0 + lr_w, N - 1) * K + lk_w;
    const int8_t * ap = A + (size_t) min(m0 + lr_a, M - 1) * K + lk_a;
    int4 pw0, pw1, pa0, pa1;
    auto prefetch = [&](int k0) {
        const int4 * w4 = (const int4 *) (wp + k0);
        pw0 = w4[0];
        if constexpr (BN == 128) pw1 = w4[1];
        const int4 * a4 = (const int4 *) (ap + k0);
        pa0 = a4[0]; pa1 = a4[1];
    };
    auto store = [&]() {
        if constexpr (BN == 64) {
            const int kb_w = (tid & 3) * 4;
            sW[kb_w+0][lr_w]=pw0.x; sW[kb_w+1][lr_w]=pw0.y; sW[kb_w+2][lr_w]=pw0.z; sW[kb_w+3][lr_w]=pw0.w;
        } else {
            const int kb_w = (tid & 1) * 8;
            sW[kb_w+0][lr_w]=pw0.x; sW[kb_w+1][lr_w]=pw0.y; sW[kb_w+2][lr_w]=pw0.z; sW[kb_w+3][lr_w]=pw0.w;
            sW[kb_w+4][lr_w]=pw1.x; sW[kb_w+5][lr_w]=pw1.y; sW[kb_w+6][lr_w]=pw1.z; sW[kb_w+7][lr_w]=pw1.w;
        }
        const int kb_a = (tid & 1) * 8;
        sA[kb_a+0][lr_a]=pa0.x; sA[kb_a+1][lr_a]=pa0.y; sA[kb_a+2][lr_a]=pa0.z; sA[kb_a+3][lr_a]=pa0.w;
        sA[kb_a+4][lr_a]=pa1.x; sA[kb_a+5][lr_a]=pa1.y; sA[kb_a+6][lr_a]=pa1.z; sA[kb_a+7][lr_a]=pa1.w;
    };
    prefetch(0);
    for (int k0 = 0; k0 < K; k0 += 64) {
        store();
        __syncthreads();
        if (k0 + 64 < K) prefetch(k0 + 64);
        #pragma unroll 2
        for (int k = 0; k < 16; ++k) {
            const int4 a0 = *(const int4 *) &sA[k][a_off_lds];
            const int4 a1 = *(const int4 *) &sA[k][a_off_lds + 32];
            const int4 w0 = *(const int4 *) &sW[k][w_off_lds];
            const int32_t av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            int32_t wv[WN];
            wv[0] = w0.x; wv[1] = w0.y; wv[2] = w0.z; wv[3] = w0.w;
            if constexpr (BN == 128) {
                const int4 w1 = *(const int4 *) &sW[k][w_off_lds + 32];
                wv[4] = w1.x; wv[5] = w1.y; wv[6] = w1.z; wv[7] = w1.w;
            }
            #pragma unroll
            for (int i = 0; i < WN; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __builtin_amdgcn_sdot4(av[j], wv[i], acc[i][j], false);
        }
        __syncthreads();
    }
    const float4 sw0 = (n0 + w_off_lds + 4 <= N) ? *(const float4 *)(sw + n0 + w_off_lds) : make_float4(0,0,0,0);
    float swv[WN];
    swv[0] = sw0.x; swv[1] = sw0.y; swv[2] = sw0.z; swv[3] = sw0.w;
    if constexpr (BN == 128) {
        const float4 sw1 = (n0 + w_off_lds + 36 <= N) ? *(const float4 *)(sw + n0 + w_off_lds + 32) : make_float4(0,0,0,0);
        swv[4] = sw1.x; swv[5] = sw1.y; swv[6] = sw1.z; swv[7] = sw1.w;
    }
    auto ep_act = [](float v) -> float {
        if constexpr (RELU_SQR) return nc_relu_sqr_clamp16(v);
        else return v;
    };
    auto ep_store4 = [&](OUT_T * dst, float v0, float v1, float v2, float v3) {
        if constexpr (sizeof(OUT_T) == 2) {
            const __half2 h0 = __floats2half2_rn(v0, v1);
            const __half2 h1 = __floats2half2_rn(v2, v3);
            *(uint2 *) dst = make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                                        *reinterpret_cast<const uint32_t *>(&h1));
        } else if constexpr (ACC) {
            const float4 cur = *(const float4 *) dst;
            *(float4 *) dst = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
        } else {
            *(float4 *) dst = make_float4(v0, v1, v2, v3);
        }
    };
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int mm = m0 + a_off_lds + (j < 4 ? j : (32 + j - 4));
        if (mm < M) {
            const float sj = sa[mm];
            OUT_T * row_c = C + (size_t) mm * N + n0 + w_off_lds;
            if (n0 + w_off_lds + 4 <= N)
                ep_store4(row_c, ep_act((float)acc[0][j]*(sj*swv[0])), ep_act((float)acc[1][j]*(sj*swv[1])),
                          ep_act((float)acc[2][j]*(sj*swv[2])), ep_act((float)acc[3][j]*(sj*swv[3])));
            if constexpr (BN == 128) {
                if (n0 + w_off_lds + 36 <= N)
                    ep_store4(row_c + 32, ep_act((float)acc[4][j]*(sj*swv[4])), ep_act((float)acc[5][j]*(sj*swv[5])),
                              ep_act((float)acc[6][j]*(sj*swv[6])), ep_act((float)acc[7][j]*(sj*swv[7])));
            }
        }
    }
}

// Paged 38.1-TOPS INT8->INT32 gfx906 sdot4 128x128 DSA Prefill GEMM (K=128):
// Reads ikc_q8 / ikc_qs directly via ptab_d -> eliminates FP16 K.ikc (~2.5 GB VRAM) and linear_ikc gather!
static __global__ void __launch_bounds__(256, 2) k_nc_pf_dsa_w8a8(
        const int8_t * __restrict__ A, const float * __restrict__ sa, int M,
        const int8_t * __restrict__ W, const float * __restrict__ sw, int N,
        int ldc, __half * __restrict__ C,
        const int32_t * __restrict__ ptab, int kv_tp) {
    __shared__ int32_t sW[16][132];
    __shared__ int32_t sA[16][132];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int wy = wave >> 1, wx = wave & 1, ty = lane >> 3, tx = lane & 7;
    const int w_off_lds = wy * 64 + ty * 4, a_off_lds = wx * 64 + tx * 4;
    const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = 8 * gx, fy = (lin / per) * 8;
    const int gs = min((int) gridDim.y - fy, 8), rem = lin - (fy / 8) * per;
    const int n0 = (rem / gs) * 128, m0 = (fy + rem % gs) * 128;

    int32_t acc[8][8] = {};
    const int lr_w = tid >> 1, lk_w = (tid & 1) * 32;
    const int lr_a = tid >> 1, lk_a = (tid & 1) * 32;
    const int pp_w = nc_kv_phys(ptab, min(n0 + lr_w, N - 1), kv_tp);
    const int8_t * wp = W + (size_t) pp_w * 128 + lk_w;
    const int8_t * ap = A + (size_t) min(m0 + lr_a, M - 1) * 128 + lk_a;
    int4 pw0, pw1, pa0, pa1;
    auto prefetch = [&](int k0) {
        const int4 * w4 = (const int4 *) (wp + k0);
        pw0 = w4[0]; pw1 = w4[1];
        const int4 * a4 = (const int4 *) (ap + k0);
        pa0 = a4[0]; pa1 = a4[1];
    };
    auto store = [&]() {
        const int kb = (tid & 1) * 8;
        sW[kb+0][lr_w]=pw0.x; sW[kb+1][lr_w]=pw0.y; sW[kb+2][lr_w]=pw0.z; sW[kb+3][lr_w]=pw0.w;
        sW[kb+4][lr_w]=pw1.x; sW[kb+5][lr_w]=pw1.y; sW[kb+6][lr_w]=pw1.z; sW[kb+7][lr_w]=pw1.w;
        sA[kb+0][lr_a]=pa0.x; sA[kb+1][lr_a]=pa0.y; sA[kb+2][lr_a]=pa0.z; sA[kb+3][lr_a]=pa0.w;
        sA[kb+4][lr_a]=pa1.x; sA[kb+5][lr_a]=pa1.y; sA[kb+6][lr_a]=pa1.z; sA[kb+7][lr_a]=pa1.w;
    };
    prefetch(0);
    for (int k0 = 0; k0 < 128; k0 += 64) {
        store();
        __syncthreads();
        if (k0 + 64 < 128) prefetch(k0 + 64);
        #pragma unroll 2
        for (int k = 0; k < 16; ++k) {
            const int4 a0 = *(const int4 *) &sA[k][a_off_lds];
            const int4 a1 = *(const int4 *) &sA[k][a_off_lds + 32];
            const int4 w0 = *(const int4 *) &sW[k][w_off_lds];
            const int4 w1 = *(const int4 *) &sW[k][w_off_lds + 32];
            const int32_t av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            const int32_t wv[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __builtin_amdgcn_sdot4(av[j], wv[i], acc[i][j], false);
        }
        __syncthreads();
    }
    float swv[8];
    const int c0 = n0 + w_off_lds;
    const int c1 = c0 + 32;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        swv[i]     = (c0 + i < N) ? sw[nc_kv_phys(ptab, c0 + i, kv_tp)] : 0.0f;
        swv[i + 4] = (c1 + i < N) ? sw[nc_kv_phys(ptab, c1 + i, kv_tp)] : 0.0f;
    }
    auto store4 = [&](__half * dst, float v0, float v1, float v2, float v3) {
        const __half2 h0 = __floats2half2_rn(v0, v1);
        const __half2 h1 = __floats2half2_rn(v2, v3);
        *(uint2 *) dst = make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                                    *reinterpret_cast<const uint32_t *>(&h1));
    };
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int mm = m0 + a_off_lds + (j < 4 ? j : (32 + j - 4));
        if (mm < M) {
            const float sj = sa[mm];
            __half * row0 = C + (size_t) mm * ldc + c0;
            if (c0 + 4 <= N) {
                store4(row0, (float)acc[0][j]*(sj*swv[0]), (float)acc[1][j]*(sj*swv[1]),
                             (float)acc[2][j]*(sj*swv[2]), (float)acc[3][j]*(sj*swv[3]));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (c0 + i < N) row0[i] = __float2half_rn((float)acc[i][j]*(sj*swv[i]));
            }
            __half * row1 = row0 + 32;
            if (c1 + 4 <= N) {
                store4(row1, (float)acc[4][j]*(sj*swv[4]), (float)acc[5][j]*(sj*swv[5]),
                             (float)acc[6][j]*(sj*swv[6]), (float)acc[7][j]*(sj*swv[7]));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (c1 + i < N) row1[i] = __float2half_rn((float)acc[i + 4][j]*(sj*swv[i + 4]));
            }
        }
    }
}

// Fused ReLU^2-clamp16 + row-major Q8_0 (per-32) activation quantization -> (Aq, As)
static __global__ void __launch_bounds__(256) k_nc_quant_q8_relu_sqr(
        const float * __restrict__ src, int8_t * __restrict__ dst_q, float * __restrict__ dst_s, int K, int m) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = K >> 5;
    if (row >= m || blk >= nblk) return;
    const size_t idx = (size_t) row * K + (blk << 5) + lane;
    const float v = nc_relu_sqr_clamp16(src[idx]);
    const float am = nc_amax32(fabsf(v));
    const float d = am / 127.0f;
    const float id = am > 0.0f ? (127.0f / am) : 0.0f;
    int iv = __float2int_rn(v * id);
    dst_q[idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    if (lane == 0) dst_s[(size_t) row * nblk + blk] = d;
}

// High-throughput 0-extra-VRAM Q8_0 (per-32) gfx906 prefill GEMM (22.8 TOPS, 125 VGPRs, 0 spills, 2 waves/SIMD, 14.3 KB LDS):
// - Reads EXISTING decode Q8_0 weights (0 extra VRAM, 100% lossless per-32 Q8_0!)
// - BM=128 (N) x BN=64 (M) x BK=64 (2 Q8_0 blocks), 8x4 tile, ds_read_b128, 100%-coalesced float4 epilogue!
// - Requires K % 64 == 0, N % 4 == 0; supports arbitrary M!
template <bool ACC = false>
static __global__ void __launch_bounds__(256, 2) k_nc_pf_gemm_q8_g32(
        const int8_t * __restrict__ A, const float * __restrict__ sa, int M,
        const int8_t * __restrict__ W, const __half * __restrict__ sw, int N,
        int K, float * __restrict__ C) {
    __shared__ int32_t sW[16][132]; // 8.4 KB
    __shared__ int32_t sA[16][68];  // 4.4 KB
    __shared__ float   sSw[2][128]; // 1.0 KB
    __shared__ float   sSa[2][64];  // 0.5 KB -> Total 14.3 KB LDS!
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int wy = wave >> 1, wx = wave & 1, ty = lane >> 3, tx = lane & 7;
    const int w_off_lds = wy * 64 + ty * 4, a_off_lds = wx * 32 + tx * 4;
    const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = 8 * gx, fy = (lin / per) * 8;
    const int gs = min((int) gridDim.y - fy, 8), rem = lin - (fy / 8) * per;
    const int n0 = (rem / gs) * 128, m0 = (fy + rem % gs) * 64;
    const int nkb32 = K >> 5;

    float facc[8][4] = {};
    const int lr = tid >> 1, lk = (tid & 1) * 32;
    const int w_row = min(n0 + lr, N - 1);
    const int a_row = min(m0 + (tid >> 2), M - 1);
    const int a_lk  = (tid & 3) * 16;
    const int8_t * wp = W + (size_t) w_row * K + lk;
    const int8_t * ap = A + (size_t) a_row * K + a_lk;

    int4 pw0, pw1, pa0;
    float psw = 0.0f, psa = 0.0f;
    auto prefetch = [&](int kb2) {
        const int k0 = kb2 << 5;
        const int4 * w4 = (const int4 *) (wp + k0); pw0 = w4[0]; pw1 = w4[1];
        pa0 = *(const int4 *) (ap + k0);
        psw = __half2float(sw[(size_t) w_row * nkb32 + kb2 + (tid & 1)]);
        if (tid < 128) psa = sa[(size_t) min(m0 + (tid >> 1), M - 1) * nkb32 + kb2 + (tid & 1)];
    };
    auto store = [&]() {
        const int kbi = (tid & 1) * 8;
        sW[kbi+0][lr]=pw0.x; sW[kbi+1][lr]=pw0.y; sW[kbi+2][lr]=pw0.z; sW[kbi+3][lr]=pw0.w;
        sW[kbi+4][lr]=pw1.x; sW[kbi+5][lr]=pw1.y; sW[kbi+6][lr]=pw1.z; sW[kbi+7][lr]=pw1.w;
        const int ar = tid >> 2, ak = (tid & 3) * 4;
        sA[ak+0][ar]=pa0.x; sA[ak+1][ar]=pa0.y; sA[ak+2][ar]=pa0.z; sA[ak+3][ar]=pa0.w;
        sSw[tid & 1][lr] = psw;
        if (tid < 128) sSa[tid & 1][tid >> 1] = psa;
    };

    prefetch(0);
    for (int kb2 = 0; kb2 < nkb32; kb2 += 2) {
        store();
        __syncthreads();
        if (kb2 + 2 < nkb32) prefetch(kb2 + 2);

        #pragma unroll 1
        for (int sb = 0; sb < 2; ++sb) {
            int32_t iacc[8][4] = {};
            #pragma unroll 2
            for (int k = 0; k < 8; ++k) {
                const int kk = sb * 8 + k;
                const int4 a0 = *(const int4 *) &sA[kk][a_off_lds];
                const int4 w0 = *(const int4 *) &sW[kk][w_off_lds];
                const int4 w1 = *(const int4 *) &sW[kk][w_off_lds + 32];
                const int32_t av[4] = { a0.x, a0.y, a0.z, a0.w };
                const int32_t wv[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        iacc[i][j] = __builtin_amdgcn_sdot4(av[j], wv[i], iacc[i][j], false);
            }
            const float4 sa0 = *(const float4 *) &sSa[sb][a_off_lds];
            const float4 sw0 = *(const float4 *) &sSw[sb][w_off_lds];
            const float4 sw1 = *(const float4 *) &sSw[sb][w_off_lds + 32];
            const float sav[4] = { sa0.x, sa0.y, sa0.z, sa0.w };
            const float swv[8] = { sw0.x, sw0.y, sw0.z, sw0.w, sw1.x, sw1.y, sw1.z, sw1.w };
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float wi = swv[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    facc[i][j] = __builtin_fmaf((float) iacc[i][j], wi * sav[j], facc[i][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int mm = m0 + a_off_lds + j;
        if (mm < M) {
            float * row_c = C + (size_t) mm * N + n0 + w_off_lds;
            if (n0 + w_off_lds + 4 <= N) {
                if constexpr (ACC) {
                    const float4 cur = *(const float4 *) row_c;
                    *(float4 *) row_c = make_float4(cur.x + facc[0][j], cur.y + facc[1][j], cur.z + facc[2][j], cur.w + facc[3][j]);
                } else {
                    *(float4 *) row_c = make_float4(facc[0][j], facc[1][j], facc[2][j], facc[3][j]);
                }
            }
            if (n0 + w_off_lds + 36 <= N) {
                if constexpr (ACC) {
                    const float4 cur = *(const float4 *) (row_c + 32);
                    *(float4 *) (row_c + 32) = make_float4(cur.x + facc[4][j], cur.y + facc[5][j], cur.z + facc[6][j], cur.w + facc[7][j]);
                } else {
                    *(float4 *) (row_c + 32) = make_float4(facc[4][j], facc[5][j], facc[6][j], facc[7][j]);
                }
            }
        }
    }
}
} // namespace nc

#include "core/devices.h"
#include "core/link.h"
#include "core/lora.h"
#include "core/nc.h"
#include "loader.h"
#include "mem.h"

#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nc {

struct nc_error {};

#define NC_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "nemochonk: %s failed: %s (%s:%d)\n", #x, hipGetErrorString(e_), __FILE__, __LINE__); throw nc_error{}; } } while (0)

struct nc_w {
    const void * v = nullptr;   // BF16 / F32 / MXFP4 vals
    const void * s = nullptr;   // MXFP4 E8M0 scales (nullptr for BF16/F32)
    enum ggml_type type = GGML_TYPE_BF16;
    int K = 0, N = 0;           // ne0, ne1
};

struct nc_layer {
    bool is_recr = false;
    bool has_ffn = false;
    bool is_moe  = false;
    bool is_mtp  = false;

    const float * attn_norm = nullptr;
    const float * hc_attn_read = nullptr, * hc_attn_write = nullptr, * hc_attn_mix = nullptr;

    // MTP-only
    nc_w nextn_eh_proj;
    const float * nextn_enorm = nullptr, * nextn_hnorm = nullptr, * nextn_shared_head_norm = nullptr;

    // Attention or GDP mixer
    nc_w wq, wk, wv, wo, wg;
    // GDP-only
    const float * ssm_conv1d = nullptr, * ssm_a = nullptr, * ssm_dt_b = nullptr, * ssm_norm = nullptr;
    nc_w ssm_alpha, ssm_beta;
    __half * w_qkvgab = nullptr; // packed [wq, wk, wv, wg, alpha, beta] padded to 64 rows for 1-call prefill rocBLAS!
    int n_qkvgab = 0;
    __half * w_att_qkv = nullptr; // packed [wq, wk, wv, idx_k, idx_proj] for 1-call attention prefill rocBLAS!
    int n_att_qkv = 0;
    __half * w_rtr_lat = nullptr; // packed [ffn_gate_inp_f16, ffn_latent_down] for 1-call MoE router+lat_dn prefill!
    int n_rtr_lat = 0;
    // Load-time Q8_0 trunk shadows for 2x decode HBM2 BW (~1.25 GB/card, <5 ms GPU quant!)
    int8_t * w_qkvgab_qv = nullptr, * wo_qv = nullptr;
    __half * w_qkvgab_qs = nullptr, * wo_qs = nullptr;
    int8_t * wq_qv = nullptr, * wk_qv = nullptr, * wv_qv = nullptr, * ik_qv = nullptr;
    __half * wq_qs = nullptr, * wk_qs = nullptr, * wv_qs = nullptr, * ik_qs = nullptr;
    int8_t * ffn_up_qv = nullptr, * ffn_dn_qv = nullptr;
    __half * ffn_up_qs = nullptr, * ffn_dn_qs = nullptr;
    int8_t * lat_dn_qv = nullptr, * lat_up_qv = nullptr, * sh_up_qv = nullptr, * sh_dn_qv = nullptr, * rtr_qv = nullptr;
    __half * lat_dn_qs = nullptr, * lat_up_qs = nullptr, * sh_up_qs = nullptr, * sh_dn_qs = nullptr, * rtr_qs = nullptr;
    int8_t * w_rtr_lat_qv = nullptr, * idx_q_b_qv = nullptr;
    __half * w_rtr_lat_qs = nullptr, * idx_q_b_qs = nullptr;
    int8_t * eh_proj_qv = nullptr;
    __half * eh_proj_qs = nullptr;
    uint8_t * eh_proj_q4v = nullptr;
    __half  * eh_proj_q4s = nullptr;
    // Attention DSA indexer
    const float * idx_q_norm = nullptr, * idx_q_norm_b = nullptr;
    const float * idx_k_norm = nullptr, * idx_k_norm_b = nullptr;
    nc_w idx_q_b, idx_k, idx_proj;

    // FFN
    const float * ffn_norm = nullptr;
    const float * hc_ffn_read = nullptr, * hc_ffn_write = nullptr, * hc_ffn_mix = nullptr;
    const float * hc_moe_read = nullptr;
    // Dense FFN
    nc_w ffn_up, ffn_down;
    // Latent MoE
    const float * ffn_pre_exp_norm = nullptr, * ffn_exp_probs_b = nullptr, * ffn_routed_norm = nullptr;
    nc_w ffn_gate_inp, ffn_latent_down, ffn_latent_up;
    __half * ffn_gate_inp_f16 = nullptr; // FP16 shadow for fast prefill router GEMM!
    nc_w ffn_up_exps, ffn_down_exps;
    nc_w ffn_up_shexp, ffn_down_shexp;
    // Runtime LoRA adapters (all nullptr when no --lora is attached; zero overhead)
    qz_lora::lora_pair lora_wq, lora_wk, lora_wv, lora_wo;
    qz_lora::lora_pair lora_ffn_up, lora_ffn_dn;
    qz_lora::lora_pair lora_lat_dn, lora_lat_up, lora_sh_up, lora_sh_dn;
    // Per-row INT8 shadows for 38.1-TOPS pure INT8->INT32 prefill W8A8 GEMM (QZ_NC_W8A8=1, ~0.87 GB/card on TP4)
    int8_t * w_qkvgab_r8 = nullptr, * w_att_qkv_r8 = nullptr, * wo_r8 = nullptr, * w_rtr_lat_r8 = nullptr;
    int8_t * sh_up_r8 = nullptr, * sh_dn_r8 = nullptr, * ffn_up_r8 = nullptr, * ffn_dn_r8 = nullptr;
    int8_t * idx_q_b_r8 = nullptr, * lat_up_r8 = nullptr;
    float  * w_qkvgab_rs = nullptr, * w_att_qkv_rs = nullptr, * wo_rs = nullptr, * w_rtr_lat_rs = nullptr;
    float  * sh_up_rs = nullptr, * sh_dn_rs = nullptr, * ffn_up_rs = nullptr, * ffn_dn_rs = nullptr;
    float  * idx_q_b_rs = nullptr, * lat_up_rs = nullptr;
    // Hybrid Q4_0 decode trunk shadows for 1.89x less HBM2 BW on plain decode (QZ_NC_Q4_DEC=1, ~0.62 GB/card on TP4)
    uint8_t * w_qkvgab_q4v = nullptr, * wo_q4v = nullptr, * sh_up_q4v = nullptr, * sh_dn_q4v = nullptr;
    uint8_t * ffn_up_q4v = nullptr, * ffn_dn_q4v = nullptr;
    __half  * w_qkvgab_q4s = nullptr, * wo_q4s = nullptr, * sh_up_q4s = nullptr, * sh_dn_q4s = nullptr;
    __half  * ffn_up_q4s = nullptr, * ffn_dn_q4s = nullptr;
};

struct nc_card {
    int dev = 0;
    hipStream_t st = nullptr;
    qz_loader L;

    nc_w tok_embd, output;
    qz_lora::lora_pair lora_out;
    float * lora_h = nullptr;
    std::vector<void *> lora_allocs;
    std::vector<void *> owned_bufs;
    int8_t * out_qv = nullptr;
    __half * out_qs = nullptr;
    uint8_t * out_q4v = nullptr;
    __half * out_q4s = nullptr;
    const float * output_norm = nullptr;
    const float * hc_head_read = nullptr;
    std::vector<nc_layer> ly;

    // Caches
    std::vector<__half *> ikc;               // per-layer indexer K cache (only for !is_recr)
    std::vector<int8_t *> ikc_q8;            // per-layer Q8 indexer K cache [capacity][128] for sdot4 decode
    std::vector<float *>  ikc_qs;            // per-layer Q8 indexer K scale [capacity]
    std::vector<int8_t *> kc_q8, vc_q8;      // per-layer Q8 KV cache [capacity][256] for sdot4 sparse attention
    std::vector<float *>  kc_qs, vc_qs;      // per-layer Q8 KV scale [capacity]
    int32_t * ptab_d = nullptr;              // logical->physical 64-pos KV page table [n_kv_pages]
    __half  * ikc_lin = nullptr;             // lazy contiguous FP16 ikc gather buffer for paged prefill DSA
    size_t    ikc_lin_cap = 0;               // capacity of ikc_lin in rows
    uint8_t *  kv_stage_d = nullptr;         // lazy 32 MiB VRAM staging buffer for contiguous KV page DMA
    size_t     kv_stage_bytes = 0;
    uint8_t ** kv_arr_ptrs_d = nullptr;      // [kv_n_arr] device base pointers (7 * kv_layers.size())
    uint32_t * kv_arr_bytes_d = nullptr;     // [kv_n_arr] per-page byte size of each KV array
    uint32_t * kv_arr_off_d = nullptr;       // [kv_n_arr] byte offset of each KV array within packed page
    int        kv_n_arr = 0;
    std::vector<float *> conv_hist, ssm_st;  // per-layer GDP conv_hist + state (pointers into recr_slab)
    float * recr_slab = nullptr;             // contiguous slab [n_recr * (ssm_st + conv_hist)] for 1-DMA prefix cache
    size_t  recr_slab_bytes = 0;
    std::vector<float *> snap_ch, snap_st;   // (NC_MTP_MAX_T-1) GDP rollback snapshots per GDP layer
    float ** ssm_st_ptrs_d = nullptr, ** snap_st_ptrs_d = nullptr;
    float ** conv_hist_ptrs_d = nullptr, ** snap_ch_ptrs_d = nullptr;
    int n_recr_layers = 0;

    // Scratch buffers (sized for max chunk M_MAX)
    int32_t * toks_d = nullptr;
    int32_t * irow_d = nullptr;
    float * streams = nullptr;     // [M_MAX * 3 * D]
    float * cur = nullptr;         // [M_MAX * D]
    float * shortcut = nullptr;    // [M_MAX * D]
    int8_t * shortcut_q8 = nullptr; // [M_MAX * D] pre-quantized INT8 shortcut for W8A8 router+lat_dn
    float * shortcut_qs = nullptr;  // [M_MAX] per-row INT8 scale for shortcut_q8
    float * upd = nullptr;         // [M_MAX * D]
    float * peer_buf = nullptr;    // [M_MAX * D] (for P2P All-Reduce)

    // Mixer scratch
    float * q_buf = nullptr, * k_buf = nullptr, * v_buf = nullptr, * g_buf = nullptr;
    float * conv_out = nullptr, * ssm_g = nullptr, * ssm_b = nullptr, * attn_out = nullptr;
    __half2 * wy_WQT = nullptr, * wy_Kt = nullptr;
    float * wy_U = nullptr, * wy_M = nullptr, * wy_ec = nullptr;
    float * idx_q = nullptr, * idx_k = nullptr, * idx_w = nullptr, * idx_tmp = nullptr;
    float * dsa_scores = nullptr;
    size_t dsa_cap = 0;
    int32_t * dsa_sel = nullptr;
    float * sp_q_dec = nullptr, * sp_oml_dec = nullptr; // Sequence-parallel decode/MTP Q [T][16][256] & OML [T][16][258]
    float * sp_q_pf = nullptr;                          // Sequence-parallel prefill Q8_0 Q [2048][16][68] dwords (~8.9 MB)
    float * sp_oml_pf = nullptr;                        // Sequence-parallel prefill Q8_0 OML [4][2048][4][68] dwords (~8.9 MB)

    // MoE / FFN scratch
    float * router_lg = nullptr;
    int32_t * exp_ids = nullptr;
    float * exp_wts = nullptr;
    int32_t * exp_off = nullptr, * grp_tok = nullptr, * grp_ek = nullptr;
    int4 * moe_tiles = nullptr;
    float * grp_wt = nullptr;
    float * latent = nullptr, * routed = nullptr, * routed_peer = nullptr;
    float * moe_mid = nullptr, * ffn_mid = nullptr;
    int8_t * aq = nullptr;
    float * as = nullptr;
    int8_t * aq_cur = nullptr, * aq_sh = nullptr, * aq_sh_mid = nullptr, * aq_eh = nullptr;
    float  * as_cur = nullptr, * as_sh = nullptr, * as_sh_mid = nullptr, * as_eh = nullptr;
    float  * mtp_h = nullptr, * mtp_x = nullptr; // [NC_MTP_MAX_T * D], [D]
    float  * tick_mtph_d = nullptr;              // [D] async D2D save slot for batch_tick mid-prefill
    // 3-Tap Zero-Init Residual EAGLE-3 overlay (allocated only when QZ_NC_EAGLE3 is set)
    __half * e3_fc_f16 = nullptr;                // [D, 3*D] FP16 (prefill_mtp_kv)
    int8_t * e3_fc_qv  = nullptr;                // [D, 3*D] Q8_0 (verify)
    __half * e3_fc_qs  = nullptr;                // [D, 3*D/32] FP16 scales
    uint8_t * e3_fc_q4v = nullptr;               // [D, 3*D/2] Q4_0 shadow for EAGLE-3 drafter
    __half  * e3_fc_q4s = nullptr;               // [D, 3*D/32] FP16 scales
    __half * e3_taps   = nullptr;                // [M_MAX, 2, D] FP16 (taps 0, 1)
    int8_t * e3_aq     = nullptr;                // [NC_MTP_MAX_T, 3*D] Q8_0
    float  * e3_as     = nullptr;                // [NC_MTP_MAX_T, 3*D/32] FP32 scales

    // Head / logits
    float * logits = nullptr;
    float * argmax_v = nullptr;
    int32_t * argmax_i = nullptr;

    // Pinned host staging + device metadata for zero-stall async H2D/D2H & HIP Graph replay
    int32_t * toks_h = nullptr;    // [M_MAX] pinned
    int32_t * irow_h = nullptr;    // [M_MAX] pinned
    int32_t * meta_h = nullptr;    // [16][6] pinned ring: {tok, p0, ar_base, dseq_or_didx, am_seq, eng_seq}
    uint32_t  meta_h_slot = 0;
    inline int32_t * next_meta_h() { return meta_h + ((meta_h_slot++ & 15u) * 6u); }
    int32_t * meta_d = nullptr;    // [6] device: {tok, p0, ar_base, dseq_or_didx, am_seq, eng_seq}
    float * argmax_vh = nullptr;   // [1] pinned
    int32_t * argmax_ih = nullptr; // [1] pinned
    uint64_t * dec_out_h = nullptr;
    uint64_t * dec_out_d = nullptr;
    uint2    * mtp_out_h = nullptr;
    uint2    * mtp_out_d = nullptr;
    uint64_t * ver_out_h = nullptr;
    uint64_t * ver_out_d = nullptr;
    uint8_t  * eng_dec_mbox_d = nullptr;
    hipGraphExec_t dec_exec = nullptr;
    hipGraphExec_t dec_exec_l0 = nullptr;
    hipGraphExec_t mtp_exec = nullptr;
    hipGraphExec_t mtp_exec_sparse = nullptr;
    hipGraphExec_t ver_exec[NC_MTP_MAX_T + 1] = {};
    hipGraphExec_t ver_exec_sparse[NC_MTP_MAX_T + 1] = {};
    hipGraphExec_t ver_exec_l0[NC_MTP_MAX_T + 1] = {};
    hipGraphExec_t ver_exec_sparse_l0[NC_MTP_MAX_T + 1] = {};
    hipGraphExec_t commit_exec[NC_MTP_MAX_T][2] = {};

    // Continuous multi-stream batched decode state (allocated lazily on first batch)
    static constexpr int NC_MAX_BATCH = 4;
    static constexpr int NC_BATCH_MAX_N = NC_VER_MAX_N;
    struct nc_batch_commit_meta {
        int32_t   toks[NC_VER_MAX_N];
        int32_t   pos[NC_VER_MAX_N];
        int32_t   snap_slot[NC_MAX_BATCH];
        int32_t   k_last[NC_MAX_BATCH];
        float   * recr_ptrs[NC_MAX_BATCH];
        float   * mtph_ptrs[NC_VER_MAX_N];
        float   * dst_mtph_ptrs[NC_MAX_BATCH];
        int32_t * ptab_ptrs[NC_VER_MAX_N];
    };
    struct nc_batch_draft_meta {
        int32_t   in_toks[NC_MAX_BATCH];
        int32_t   draft_toks[NC_VER_MAX_N];
        int32_t   pos[NC_MAX_BATCH];
        int32_t   meta[6];
        float   * mtph_ptrs[NC_MAX_BATCH];
        int32_t * ptab_ptrs[NC_MAX_BATCH];
    };
    float   * b_recr_slab[NC_MAX_BATCH] = {};
    float   * b_mtp_h[NC_MAX_BATCH] = {};
    int32_t * b_ptab_d[NC_MAX_BATCH] = {};
    int32_t * b_pos_d = nullptr;
    int32_t * b_pos_h = nullptr;
    int32_t * b_snap_slot_d = nullptr;
    int32_t * b_snap_slot_h = nullptr;
    int32_t * b_k_last_d = nullptr;
    int32_t * b_k_last_h = nullptr;
    float  ** b_recr_ptrs_d = nullptr;
    float  ** b_mtph_ptrs_d = nullptr;
    int32_t ** b_ptab_ptrs_d = nullptr;
    float  ** b_recr_ptrs_h = nullptr;
    float  ** b_mtph_ptrs_h = nullptr;
    int32_t ** b_ptab_ptrs_h = nullptr;
    nc_batch_commit_meta * b_commit_d = nullptr;
    nc_batch_commit_meta * b_commit_h = nullptr;
    nc_batch_draft_meta  * b_draft_h  = nullptr;
    int32_t * b_draft_toks_d = nullptr;
    int32_t * b_draft_toks_h = nullptr;
    hipGraphExec_t batch_exec[NC_MAX_BATCH + 1][5] = {};
    hipGraphExec_t batch_exec_sparse[NC_MAX_BATCH + 1][5] = {};
    hipGraphExec_t batch_mtp_exec[NC_MAX_BATCH + 1][2] = {};
    hipGraphExec_t batch_fill_exec[9] = {};

    // 2-hop P2P All-Reduce buffers (double-buffered by seq & 1)
    uint16_t * ar_in[2][2] = {};
    uint32_t * ar_flag[2][2] = {};
    uint2 * am_in[2] = {};
    uint32_t * am_flag[2] = {};
    // Hardware SDMA Q4_0 prefill All-Reduce buffers (4-slot ring by seq & 3, 4 hops for RS+AG!)
    uint8_t * sdma_out = nullptr;
    uint8_t * sdma_in[4][4] = {};
    hipEvent_t ev_ar[4][4] = {};
    hipStream_t st_ar = nullptr;
    hipEvent_t ev_r_ready = nullptr, ev_r_done = nullptr;
    hipEvent_t ev_mb_ready[2] = {}, ev_mb_done[2] = {};
    hipEvent_t ev_dsa_done = nullptr, ev_dsa_ag = nullptr;

    // NemoSand Layer-1 Engram sidecar (allocated only when QZ_NC_ENGRAM_DIR is set)
    int8_t  * eng_kv_qv = nullptr;
    __half  * eng_kv_qs = nullptr;
    float   * eng_gate  = nullptr;
    uint8_t * eng_pkt_h[2] = {};
    uint8_t * eng_pkt_d = nullptr;
    int8_t  * eng_aq = nullptr;
    float   * eng_as = nullptr;
    float   * eng_kv_out = nullptr;
    float   * eng_kv_ag  = nullptr; // uncached P2P All-Gather buffer for TP4-sharded decode/verify

    // rocBLAS prefill state
    rocblas_handle rb = nullptr;
    uint16_t * a_bf16 = nullptr;
    __half * c_f16 = nullptr;
    int8_t * pf_Ag = nullptr;
    float  * pf_sag = nullptr;
};

struct nc_engine {
    static constexpr int TP = QZ_NC;
    static constexpr int M_MAX = 4096; // 4K chunks -> 2x2048 ping-pong (40 tok/exp MoE + 100% SDMA overlap!)

    hparams hp;
    nc_card C[TP];
    void * tok_embd_bf16_host = nullptr;
    nc_engram_host engram;
    int capacity = 0;
    int kv_cap = 0;
    int n_kv_pages = 0;
    int pool_pages = 0;
    int trash_pg = 0;
    int kv_page_loc = 64;
    bool kv_sharded = false;
    bool ptab_identity = true;
    bool kv_keep = false;
    bool batch_ready = false;
    std::vector<int> kv_layers;
    int nvl = 0;       // vocab rows per card
    int h_att_loc = 0; // attention Q heads per card
    int h_ssm_loc = 0; // GDP head groups per card
    int pos_cur = 0;   // current sequence length in cache
    uint32_t ar_seq = 0;
    uint32_t am_seq = 0;
    uint32_t ver_am_seq = 0;
    uint32_t dec_seq = 0;
    uint32_t eng_mbox_seq = 0;
    bool dec_meta_valid = false;
    int32_t dec_next_tok = -1;
    int dec_next_p0 = -1;
    uint32_t dec_next_base = 0;
    uint32_t dec_next_dseq = 0;
    uint32_t dec_next_mseq = 0;
    int meta_p0_cur = -1;
    int ver_fuse_cached = -1;
    uint8_t * eng_dec_mbox_h = nullptr;
    int prof_left = 0;
    int pf_prof_left = 0;
    bool ready = false;
    bool has_eagle3 = false; // 3-Tap Zero-Init Residual EAGLE-3 MTP overlay (QZ_NC_EAGLE3)

    void invalidate_dec_meta() {
        dec_meta_valid = false;
        meta_p0_cur = -1;
    }

    static bool cfg_ver_fuse_on() {
        const char * e = getenv("QZ_NC_VER_FUSE");
        return !e || atoi(e) != 0;
    }

    static bool cfg_spin_sync_on() {
        const char * e = getenv("QZ_NC_SPIN_SYNC");
        return !e || atoi(e) != 0;
    }

    static inline void host_cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }

    // Persistent cross-chunk double-buffered async Engram prefill coordinator
    std::thread eng_pf_thr;
    std::mutex eng_pf_mtx;
    std::condition_variable eng_pf_cv_go, eng_pf_cv_done;
    uint64_t eng_pf_gen = 0;
    bool eng_pf_stop = false;
    bool eng_pf_busy = false;
    bool eng_pf_mb0_ready = false;
    bool eng_pf_valid = false;
    int eng_pf_slot = 0;
    int eng_pf_p0 = -1;
    int eng_pf_m = 0;
    int eng_pf_mb0 = 0;
    const int32_t * eng_pf_toks = nullptr;
    const int32_t * eng_pf_irow = nullptr;

    uint8_t * eng_pkt_slot(int sl = 0) const { return C[0].eng_pkt_h[sl & 1]; }

    void start_engram_pf_worker() {
        if (eng_pf_thr.joinable()) return;
        eng_pf_stop = false;
        eng_pf_thr = std::thread([this]() {
            uint64_t seen = 0;
            while (true) {
                const int32_t * t_l = nullptr, * ir_l = nullptr;
                int p0_l = 0, m_l = 0, mb0_l = 0, sl_l = 0;
                {
                    std::unique_lock<std::mutex> lk(eng_pf_mtx);
                    eng_pf_cv_go.wait(lk, [&]() { return eng_pf_gen != seen; });
                    seen = eng_pf_gen;
                    if (eng_pf_stop) return;
                    t_l = eng_pf_toks; ir_l = eng_pf_irow;
                    p0_l = eng_pf_p0; m_l = eng_pf_m; mb0_l = eng_pf_mb0; sl_l = eng_pf_slot;
                }
                engram.prepare_tokens(t_l, p0_l, m_l, eng_pkt_slot(sl_l), ir_l, mb0_l, [this]() {
                    std::unique_lock<std::mutex> lk(eng_pf_mtx);
                    eng_pf_mb0_ready = true;
                    lk.unlock();
                    eng_pf_cv_done.notify_all();
                });
                {
                    std::unique_lock<std::mutex> lk(eng_pf_mtx);
                    eng_pf_mb0_ready = true;
                    eng_pf_busy = false;
                    lk.unlock();
                    eng_pf_cv_done.notify_all();
                }
            }
        });
    }

    void stop_engram_pf_worker() {
        if (!eng_pf_thr.joinable()) return;
        {
            std::unique_lock<std::mutex> lk(eng_pf_mtx);
            eng_pf_cv_done.wait(lk, [&]() { return !eng_pf_busy; });
            eng_pf_stop = true;
            ++eng_pf_gen;
        }
        eng_pf_cv_go.notify_one();
        eng_pf_thr.join();
    }

    void launch_engram_prefetch(const int32_t * toks, int p0, int m, int mb0_split, int slot, const int32_t * irow) {
        std::unique_lock<std::mutex> lk(eng_pf_mtx);
        eng_pf_cv_done.wait(lk, [&]() { return !eng_pf_busy; });
        eng_pf_toks = toks;
        eng_pf_irow = irow;
        eng_pf_p0 = p0;
        eng_pf_m = m;
        eng_pf_mb0 = mb0_split;
        eng_pf_slot = slot & 1;
        eng_pf_mb0_ready = false;
        eng_pf_busy = true;
        eng_pf_valid = true;
        ++eng_pf_gen;
        lk.unlock();
        eng_pf_cv_go.notify_one();
    }

    void wait_engram_prefetch(bool mb0_only = false) {
        if (!eng_pf_thr.joinable()) return;
        std::unique_lock<std::mutex> lk(eng_pf_mtx);
        if (mb0_only) eng_pf_cv_done.wait(lk, [&]() { return eng_pf_mb0_ready || !eng_pf_busy; });
        else          eng_pf_cv_done.wait(lk, [&]() { return !eng_pf_busy; });
    }

    void cancel_engram_prefetch(int keep_pos = -1) {
        wait_engram_prefetch(false);
        eng_pf_valid = false;
        if (keep_pos >= 0 && (int) engram.hist.size() > keep_pos)
            engram.hist.resize((size_t) keep_pos);
    }

    void on(int c) const { NC_CHECK(hipSetDevice(C[c].dev)); }

    ~nc_engine() {
        stop_engram_pf_worker();
        for (int c = 0; c < TP; ++c) {
            if (hipSetDevice(C[c].dev) != hipSuccess) continue;
            (void) hipDeviceSynchronize();
            auto & K = C[c];
            for (auto & t : K.L.ts) {
                if (t.shared) continue;
                if (t.host) { if (t.vals) (void) qz_host_free(t.vals); if (t.scal) (void) qz_host_free(t.scal); }
                else        { if (t.vals) (void) qz_dfree(t.vals);     if (t.scal) (void) qz_dfree(t.scal); }
                t.vals = t.scal = nullptr;
            }
            for (auto & l : K.ly) {
                if (l.w_qkvgab) (void) qz_dfree(l.w_qkvgab);
                if (l.w_att_qkv) (void) qz_dfree(l.w_att_qkv);
                if (l.w_rtr_lat) (void) qz_dfree(l.w_rtr_lat);
                if (l.ffn_gate_inp_f16) (void) qz_dfree(l.ffn_gate_inp_f16);
            }
            for (void * p : K.owned_bufs) if (p) (void) qz_dfree(p);
            K.owned_bufs.clear();
            for (auto * p : K.ikc) if (p) (void) qz_dfree(p);
            for (auto * p : K.ikc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.ikc_qs) if (p) (void) qz_dfree(p);
            for (auto * p : K.kc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.kc_qs) if (p) (void) qz_dfree(p);
            for (auto * p : K.vc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.vc_qs) if (p) (void) qz_dfree(p);
            if (K.ptab_d)  (void) qz_dfree(K.ptab_d);
            if (K.ikc_lin) (void) qz_dfree(K.ikc_lin);
            if (K.kv_stage_d)     (void) qz_dfree(K.kv_stage_d);
            if (K.kv_arr_ptrs_d)  (void) qz_dfree(K.kv_arr_ptrs_d);
            if (K.kv_arr_bytes_d) (void) qz_dfree(K.kv_arr_bytes_d);
            if (K.kv_arr_off_d)   (void) qz_dfree(K.kv_arr_off_d);
            if (K.recr_slab) (void) qz_dfree(K.recr_slab);
            for (auto * p : K.snap_ch) if (p) (void) qz_dfree(p);
            for (auto * p : K.snap_st) if (p) (void) qz_dfree(p);
            void * bufs[] = {
                K.toks_d, K.irow_d, K.meta_d, K.streams, K.cur, K.shortcut, K.shortcut_q8, K.shortcut_qs, K.upd, K.peer_buf,
                K.q_buf, K.k_buf, K.v_buf, K.g_buf, K.conv_out, K.ssm_g, K.ssm_b, K.attn_out,
                K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec,
                K.idx_q, K.idx_k, K.idx_w, K.idx_tmp, K.dsa_scores, K.dsa_sel, K.sp_q_dec, K.sp_oml_dec, K.sp_q_pf, K.sp_oml_pf,
                K.router_lg, K.exp_ids, K.exp_wts, K.exp_off, K.grp_tok, K.grp_ek, K.grp_wt, K.moe_tiles,
                K.latent, K.routed, K.routed_peer,
                K.moe_mid, K.ffn_mid, K.aq, K.as,
                K.aq_cur, K.as_cur, K.aq_sh, K.as_sh, K.aq_sh_mid, K.as_sh_mid, K.aq_eh, K.as_eh, K.mtp_h, K.mtp_x, K.tick_mtph_d,
                K.e3_fc_f16, K.e3_taps, K.e3_aq, K.e3_as,
                K.ssm_st_ptrs_d, K.snap_st_ptrs_d, K.conv_hist_ptrs_d, K.snap_ch_ptrs_d,
                K.logits, K.argmax_v, K.argmax_i,
                K.a_bf16, K.c_f16, K.pf_Ag, K.pf_sag
            };
            for (void * p : bufs) if (p) (void) qz_dfree(p);
            if (K.rb) (void) rocblas_destroy_handle(K.rb);
            if (K.dec_exec) (void) hipGraphExecDestroy(K.dec_exec);
            if (K.dec_exec_l0) (void) hipGraphExecDestroy(K.dec_exec_l0);
            if (K.mtp_exec) (void) hipGraphExecDestroy(K.mtp_exec);
            if (K.mtp_exec_sparse) (void) hipGraphExecDestroy(K.mtp_exec_sparse);
            for (int t = 0; t <= NC_MTP_MAX_T; ++t) {
                if (K.ver_exec[t]) (void) hipGraphExecDestroy(K.ver_exec[t]);
                if (K.ver_exec_sparse[t]) (void) hipGraphExecDestroy(K.ver_exec_sparse[t]);
                if (K.ver_exec_l0[t]) (void) hipGraphExecDestroy(K.ver_exec_l0[t]);
                if (K.ver_exec_sparse_l0[t]) (void) hipGraphExecDestroy(K.ver_exec_sparse_l0[t]);
            }
            for (int t = 0; t < NC_MTP_MAX_T; ++t) {
                for (int r = 0; r < 2; ++r) {
                    if (K.commit_exec[t][r]) (void) hipGraphExecDestroy(K.commit_exec[t][r]);
                }
            }
            for (int b = 0; b <= nc_card::NC_MAX_BATCH; ++b) {
                for (int t = 0; t < 5; ++t) {
                    if (K.batch_exec[b][t]) (void) hipGraphExecDestroy(K.batch_exec[b][t]);
                    if (K.batch_exec_sparse[b][t]) (void) hipGraphExecDestroy(K.batch_exec_sparse[b][t]);
                }
                for (int d = 0; d < 2; ++d) {
                    if (K.batch_mtp_exec[b][d]) (void) hipGraphExecDestroy(K.batch_mtp_exec[b][d]);
                }
            }
            for (int m = 0; m < 9; ++m) {
                if (K.batch_fill_exec[m]) (void) hipGraphExecDestroy(K.batch_fill_exec[m]);
            }
            for (int s = 0; s < nc_card::NC_MAX_BATCH; ++s) {
                if (K.b_recr_slab[s]) (void) qz_dfree(K.b_recr_slab[s]);
                if (K.b_mtp_h[s])     (void) qz_dfree(K.b_mtp_h[s]);
                if (K.b_ptab_d[s])    (void) qz_dfree(K.b_ptab_d[s]);
            }
            if (K.b_pos_d)        (void) qz_dfree(K.b_pos_d);
            if (K.b_pos_h)        (void) hipHostFree(K.b_pos_h);
            if (K.b_snap_slot_d)  (void) qz_dfree(K.b_snap_slot_d);
            if (K.b_snap_slot_h)  (void) hipHostFree(K.b_snap_slot_h);
            if (K.b_k_last_d)     (void) qz_dfree(K.b_k_last_d);
            if (K.b_k_last_h)     (void) hipHostFree(K.b_k_last_h);
            if (K.b_recr_ptrs_d)  (void) qz_dfree(K.b_recr_ptrs_d);
            if (K.b_mtph_ptrs_d)  (void) qz_dfree(K.b_mtph_ptrs_d);
            if (K.b_ptab_ptrs_d)  (void) qz_dfree(K.b_ptab_ptrs_d);
            if (K.b_recr_ptrs_h)  (void) hipHostFree(K.b_recr_ptrs_h);
            if (K.b_mtph_ptrs_h)  (void) hipHostFree(K.b_mtph_ptrs_h);
            if (K.b_ptab_ptrs_h)  (void) hipHostFree(K.b_ptab_ptrs_h);
            if (K.b_commit_d)     (void) qz_dfree(K.b_commit_d);
            if (K.b_commit_h)     (void) hipHostFree(K.b_commit_h);
            if (K.b_draft_h)      (void) hipHostFree(K.b_draft_h);
            if (K.b_draft_toks_d) (void) qz_dfree(K.b_draft_toks_d);
            if (K.b_draft_toks_h) (void) hipHostFree(K.b_draft_toks_h);
            for (void * p : K.lora_allocs) if (p) (void) qz_dfree(p);
            if (K.lora_h) (void) qz_dfree(K.lora_h);
            if (K.toks_h)    (void) hipHostFree(K.toks_h);
            if (K.irow_h)    (void) hipHostFree(K.irow_h);
            if (K.meta_h)    (void) hipHostFree(K.meta_h);
            if (K.argmax_vh) (void) hipHostFree(K.argmax_vh);
            if (K.argmax_ih) (void) hipHostFree(K.argmax_ih);
            if (K.dec_out_h) (void) hipHostFree(K.dec_out_h);
            if (K.mtp_out_h) (void) hipHostFree(K.mtp_out_h);
            if (K.ver_out_h) (void) hipHostFree(K.ver_out_h);
            if (K.eng_pkt_h[0]) (void) hipHostFree(K.eng_pkt_h[0]);
            if (K.eng_pkt_h[1]) (void) hipHostFree(K.eng_pkt_h[1]);
            void * eng_ptrs[] = { K.eng_kv_qv, K.eng_kv_qs, K.eng_gate, K.eng_pkt_d,
                                  K.eng_aq, K.eng_as, K.eng_kv_out, K.eng_kv_ag };
            for (void * p : eng_ptrs) if (p) (void) qz_dfree(p);
            if (K.sdma_out) (void) qz_dfree(K.sdma_out);
            for (int h = 0; h < 2; ++h) {
                for (int s = 0; s < 2; ++s) {
                    if (K.ar_in[h][s]) (void) qz_dfree(K.ar_in[h][s]);
                    if (K.ar_flag[h][s]) (void) qz_dfree(K.ar_flag[h][s]);
                }
                if (K.am_in[h]) (void) qz_dfree(K.am_in[h]);
                if (K.am_flag[h]) (void) qz_dfree(K.am_flag[h]);
            }
            for (int h = 0; h < 4; ++h) {
                for (int s = 0; s < 4; ++s) {
                    if (K.ev_ar[h][s]) (void) hipEventDestroy(K.ev_ar[h][s]);
                    if (K.sdma_in[h][s]) (void) qz_dfree(K.sdma_in[h][s]);
                }
            }
            if (K.ev_r_ready) (void) hipEventDestroy(K.ev_r_ready);
            if (K.ev_r_done)  (void) hipEventDestroy(K.ev_r_done);
            for (int b = 0; b < 2; ++b) {
                if (K.ev_mb_ready[b]) (void) hipEventDestroy(K.ev_mb_ready[b]);
                if (K.ev_mb_done[b])  (void) hipEventDestroy(K.ev_mb_done[b]);
            }
            if (K.ev_dsa_done) (void) hipEventDestroy(K.ev_dsa_done);
            if (K.ev_dsa_ag)   (void) hipEventDestroy(K.ev_dsa_ag);
            if (K.st_ar)      (void) hipStreamDestroy(K.st_ar);
            if (K.st) (void) hipStreamDestroy(K.st);
        }
        if (eng_dec_mbox_h) { (void) hipHostFree(eng_dec_mbox_h); eng_dec_mbox_h = nullptr; }
        if (tok_embd_bf16_host) { (void) qz_host_free(tok_embd_bf16_host); tok_embd_bf16_host = nullptr; }
    }

    static bool parse_blk(const char * name, int & il, std::string & suffix) {
        if (strncmp(name, "blk.", 4) != 0) return false;
        char * end = nullptr;
        long v = strtol(name + 4, &end, 10);
        if (!end || *end != '.') return false;
        il = (int) v;
        suffix = end + 1;
        return true;
    }

    bool init(const char * path, int max_ctx) {
        qz_gguf g;
        if (!g.open(path)) return false;
        if (!hp.load(g)) return false;

        if (hp.n_head % TP != 0 || hp.ssm_n_group % TP != 0 || hp.moe_latent % TP != 0 ||
            hp.moe_latent % 32 != 0 || hp.moe_latent > 768 || hp.n_embd > 3072 || (hp.n_embd & 31) != 0 || hp.head_dim != 256 || hp.idx_n_head != 4 ||
            hp.idx_head_dim != 128 || hp.ssm_d_state != 128 || hp.ssm_d_conv != 4 ||
            hp.ssm_d_inner != 64 * hp.ssm_n_group || hp.n_expert > 512 || hp.n_expert_used > 10) {
            fprintf(stderr, "nemochonk: unsupported dimensions for TP=%d (n_head=%d hd=%d ssm_g=%d latent=%d exp_used=%d)\n",
                    TP, hp.n_head, hp.head_dim, hp.ssm_n_group, hp.moe_latent, hp.n_expert_used);
            return false;
        }
        for (int il = 0; il < hp.n_layer_all; ++il) {
            if ((hp.n_ff[il] % TP) != 0 || (hp.n_ff_exp[il] % (TP * 32)) != 0) {
                fprintf(stderr, "nemochonk: layer %d FFN not divisible by TP=%d (n_ff=%d n_ff_exp=%d)\n",
                        il, TP, hp.n_ff[il], hp.n_ff_exp[il]);
                return false;
            }
        }
        h_att_loc = hp.n_head / TP;
        h_ssm_loc = hp.ssm_n_group / TP;
        nvl = (hp.n_vocab + TP - 1) / TP;
        capacity = (max_ctx > 0) ? max_ctx : std::min(TP == 4 ? 262144 : 131072, hp.n_ctx_train);
        kv_sharded = (TP == 4 && qz_link == QZ_LINK_P2P && hp.n_head == 16 && hp.head_dim == 256);
        kv_page_loc = kv_sharded ? (64 / TP) : 64;
        n_kv_pages = (capacity + 63) / 64;
        pool_pages = n_kv_pages + 1;
        trash_pg = pool_pages - 1;
        kv_cap = pool_pages * kv_page_loc;

        fprintf(stderr, "nemochonk: TP%d | D=%d layers=%d (+%d mtp) head=%d/%d hd=%d ssm_g=%d moe=%dx%d(lat=%d,f=%d) ctx=%d%s\n",
                TP, hp.n_embd, hp.n_layer, hp.n_nextn, hp.n_head, 1, hp.head_dim,
                hp.ssm_n_group, hp.n_expert, hp.n_expert_used, hp.moe_latent,
                hp.n_layer > 0 ? hp.n_ff_exp[0] : 0, capacity,
                kv_sharded ? " [sp_kv]" : "");

        // Initialize per-card streams (high-priority st_ar so Q4 SDMA pack preempts rocBLAS!) and P2P peer access
        for (int c = 0; c < TP; ++c) {
            C[c].dev = qz_dev_of(c);
            on(c);
            int lo_p = 0, hi_p = 0;
            (void) hipDeviceGetStreamPriorityRange(&lo_p, &hi_p);
            NC_CHECK(hipStreamCreateWithFlags(&C[c].st, hipStreamNonBlocking));
            NC_CHECK(hipStreamCreateWithPriority(&C[c].st_ar, hipStreamNonBlocking, hi_p));
            NC_CHECK(hipEventCreateWithFlags(&C[c].ev_r_ready, hipEventDisableTiming));
            NC_CHECK(hipEventCreateWithFlags(&C[c].ev_r_done, hipEventDisableTiming));
            for (int b = 0; b < 2; ++b) {
                NC_CHECK(hipEventCreateWithFlags(&C[c].ev_mb_ready[b], hipEventDisableTiming));
                NC_CHECK(hipEventCreateWithFlags(&C[c].ev_mb_done[b], hipEventDisableTiming));
            }
            NC_CHECK(hipEventCreateWithFlags(&C[c].ev_dsa_done, hipEventDisableTiming));
            NC_CHECK(hipEventCreateWithFlags(&C[c].ev_dsa_ag, hipEventDisableTiming));
        }
        if (qz_link == QZ_LINK_P2P) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                for (int p = 0; p < TP; ++p) {
                    if (p == c) continue;
                    hipError_t pe = hipDeviceEnablePeerAccess(C[p].dev, 0);
                    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
                        (void) hipGetLastError();
                    }
                }
            }
        }

        // Configure TP slicing for each card (Q8_0/MXFP4 col indices are 32-element blocks, BF16/F16/F32 are elements)
        std::unordered_map<std::string, enum ggml_type> tensor_types;
        {
            const int64_t nt = gguf_get_n_tensors(g.ctx);
            tensor_types.reserve((size_t) nt * 2);
            for (int64_t ti = 0; ti < nt; ++ti)
                tensor_types.emplace(gguf_get_tensor_name(g.ctx, ti), gguf_get_tensor_type(g.ctx, ti));
        }
        auto fill_cols = [&tensor_types](const char * name, int start_el, int count_el, qz_slice & sl) {
            auto it = tensor_types.find(name);
            const int cu = (it != tensor_types.end() && it->second == GGML_TYPE_Q8_0) ? 32 : 1;
            const int s = start_el / cu;
            const int n = count_el / cu;
            sl.cols.resize(n);
            for (int i = 0; i < n; ++i) sl.cols[i] = s + i;
        };
        auto make_slice = [this, &fill_cols](const char * name, int card, int64_t ne1, qz_slice & sl) -> bool {
            if (strcmp(name, "output.weight") == 0) {
                sl.rows.resize(nvl);
                for (int i = 0; i < nvl; ++i) {
                    int r = card * nvl + i;
                    sl.rows[i] = r < hp.n_vocab ? r : QZ_SLICE_ZERO;
                }
                return true;
            }
            int il = -1;
            std::string suf;
            if (!parse_blk(name, il, suf) || il < 0 || il >= hp.n_layer_all) return false;
            const bool recr = hp.is_recr[il];
            const int H = hp.ssm_n_group, hl = h_ssm_loc, d = hp.ssm_d_state, v = hp.ssm_d_inner / H;
            if (recr) {
                if (suf == "attn_q.weight") {
                    sl.rows.resize(hl * d);
                    for (int i = 0; i < hl * d; ++i) sl.rows[i] = card * hl * d + i;
                    return true;
                }
                if (suf == "attn_k.weight") {
                    sl.rows.reserve(3 * hl * d);
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl * d; ++i) sl.rows.push_back(u * H * d + card * hl * d + i);
                    return true;
                }
                if (suf == "attn_v.weight") {
                    sl.rows.reserve(3 * hl * v);
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl * v; ++i) sl.rows.push_back(u * H * v + card * hl * v + i);
                    return true;
                }
                if (suf == "attn_gate.weight") {
                    sl.rows.resize(hl * v);
                    for (int i = 0; i < hl * v; ++i) sl.rows[i] = card * hl * v + i;
                    return true;
                }
                if (suf == "ssm_conv1d.weight") {
                    sl.rows.reserve(hl * d + 3 * hl * d + 3 * hl * v);
                    for (int i = 0; i < hl * d; ++i) sl.rows.push_back(card * hl * d + i);
                    const int off_k = H * d;
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl * d; ++i) sl.rows.push_back(off_k + u * H * d + card * hl * d + i);
                    const int off_v = H * d + 3 * H * d;
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl * v; ++i) sl.rows.push_back(off_v + u * H * v + card * hl * v + i);
                    return true;
                }
                if (suf == "ssm_alpha.weight") {
                    sl.rows.resize(hl);
                    for (int i = 0; i < hl; ++i) sl.rows[i] = card * hl + i;
                    return true;
                }
                if (suf == "ssm_beta.weight") {
                    sl.rows.reserve(3 * hl);
                    for (int u = 0; u < 3; ++u)
                        for (int i = 0; i < hl; ++i) sl.rows.push_back(u * H + card * hl + i);
                    return true;
                }
                if (suf == "ssm_a.weight" || suf == "ssm_dt.bias") {
                    sl.cols.resize(hl);
                    for (int i = 0; i < hl; ++i) sl.cols[i] = card * hl + i;
                    return true;
                }
                if (suf == "ssm_norm.weight") {
                    sl.cols.resize(hl * v);
                    for (int i = 0; i < hl * v; ++i) sl.cols[i] = card * hl * v + i;
                    return true;
                }
                if (suf == "attn_output.weight") {
                    fill_cols(name, card * hl * v, hl * v, sl);
                    return true;
                }
            } else {
                if (suf == "attn_q.weight") {
                    const int q_loc = h_att_loc * hp.head_dim;
                    sl.rows.resize(q_loc);
                    for (int i = 0; i < q_loc; ++i) sl.rows[i] = card * q_loc + i;
                    return true;
                }
                if (suf == "attn_output.weight") {
                    const int q_loc = h_att_loc * hp.head_dim;
                    fill_cols(name, card * q_loc, q_loc, sl);
                    return true;
                }
            }
            if (suf == "ffn_up.weight") {
                const int fl = hp.n_ff[il] / TP;
                sl.rows.resize(fl);
                for (int i = 0; i < fl; ++i) sl.rows[i] = card * fl + i;
                return true;
            }
            if (suf == "ffn_down.weight") {
                const int fl = hp.n_ff[il] / TP;
                fill_cols(name, card * fl, fl, sl);
                return true;
            }
            if (suf == "ffn_up_shexp.weight") {
                const int fl = hp.n_ff_exp[il] / TP;
                sl.rows.resize(fl);
                for (int i = 0; i < fl; ++i) sl.rows[i] = card * fl + i;
                return true;
            }
            if (suf == "ffn_down_shexp.weight") {
                const int fl = hp.n_ff_exp[il] / TP;
                fill_cols(name, card * fl, fl, sl);
                return true;
            }
            if (suf == "ffn_latent_up.weight") {
                const int dl = hp.moe_latent / TP;
                fill_cols(name, card * dl, dl, sl);
                return true;
            }
            if (suf == "ffn_up_exps.weight") {
                const int f = hp.n_ff_exp[il], fl = f / TP;
                sl.rows.reserve((size_t) hp.n_expert * fl);
                for (int e = 0; e < hp.n_expert; ++e)
                    for (int i = 0; i < fl; ++i) sl.rows.push_back(e * f + card * fl + i);
                return true;
            }
            if (suf == "ffn_down_exps.weight") {
                const int fl = hp.n_ff_exp[il] / TP;
                const int nb = fl / 32;
                sl.cols.resize(nb);
                for (int i = 0; i < nb; ++i) sl.cols[i] = card * nb + i;
                return true;
            }
            (void) ne1;
            return false;
        };

        std::vector<qz_load_target> targets;
        for (int c = 0; c < TP; ++c) {
            C[c].L.slice = make_slice;
            C[c].L.mxfp4_raw = true;
            qz_host_once(C[c].L, c, "token_embd.weight");
            targets.push_back({&C[c].L, C[c].dev, c});
        }
        if (!qz_load_weights(path, g, targets)) return false;
        for (int c = 1; c < TP; ++c) qz_host_share(C[c].L, C[0].L, "token_embd.weight");

        // If token_embd.weight is Q8_0, dequantize once into a shared pinned-host BF16 table (0 VRAM!).
        if (const qz_dev_tensor * te = C[0].L.get("token_embd.weight"); te && te->type == GGML_TYPE_Q8_0) {
            const size_t n_rows = (size_t) te->ne1;
            const size_t n_cols = (size_t) te->ne0;
            const size_t n_blk_row = n_cols >> 5;
            NC_CHECK(qz_host_alloc(&tok_embd_bf16_host, n_rows * n_cols * sizeof(uint16_t)));
            const int8_t * src_v = (const int8_t *) (te->host ? qz_host_cpu(te->vals) : nullptr);
            const uint16_t * src_s = (const uint16_t *) (te->host ? qz_host_cpu(te->scal) : nullptr);
            std::vector<int8_t> tmp_v;
            std::vector<uint16_t> tmp_s;
            if (!src_v || !src_s) {
                tmp_v.resize(n_rows * n_cols);
                tmp_s.resize(n_rows * n_blk_row);
                on(0);
                NC_CHECK(hipMemcpy(tmp_v.data(), te->vals, tmp_v.size(), hipMemcpyDeviceToHost));
                NC_CHECK(hipMemcpy(tmp_s.data(), te->scal, tmp_s.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
                src_v = tmp_v.data();
                src_s = tmp_s.data();
            }
            uint16_t * dst_bf16 = (uint16_t *) qz_host_cpu(tok_embd_bf16_host);
            auto fp16_to_f32 = [](uint16_t h) -> float {
                const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
                uint32_t e = (h >> 10) & 0x1Fu;
                uint32_t m = h & 0x03FFu;
                uint32_t u;
                if (e == 0) {
                    if (m == 0) u = s;
                    else {
                        e = 1;
                        while ((m & 0x0400u) == 0) { m <<= 1; --e; }
                        m &= 0x03FFu;
                        u = s | ((e + 112u) << 23) | (m << 13);
                    }
                } else if (e == 31) {
                    u = s | 0x7F800000u | (m << 13);
                } else {
                    u = s | ((e + 112u) << 23) | (m << 13);
                }
                float f;
                memcpy(&f, &u, sizeof(f));
                return f;
            };
            const unsigned n_thr = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
            std::vector<std::thread> ths;
            ths.reserve(n_thr);
            for (unsigned t = 0; t < n_thr; ++t) {
                const size_t r0 = (n_rows * t) / n_thr;
                const size_t r1 = (n_rows * (t + 1)) / n_thr;
                ths.emplace_back([&, r0, r1]() {
                    for (size_t r = r0; r < r1; ++r) {
                        const int8_t * rv = src_v + r * n_cols;
                        const uint16_t * rs = src_s + r * n_blk_row;
                        uint16_t * out = dst_bf16 + r * n_cols;
                        for (size_t b = 0; b < n_blk_row; ++b) {
                            const float sc = fp16_to_f32(rs[b]);
                            const int8_t * bv = rv + (b << 5);
                            uint16_t * bo = out + (b << 5);
                            for (int i = 0; i < 32; ++i) {
                                const float v = (float) bv[i] * sc;
                                uint32_t u;
                                memcpy(&u, &v, sizeof(u));
                                bo[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                            }
                        }
                    }
                });
            }
            for (auto & th : ths) th.join();
        }

        // Bind tensors and allocate caches & scratch
        auto get_w = [](const qz_loader & L, const std::string & name, bool req = true) -> nc_w {
            const qz_dev_tensor * t = L.get(name.c_str());
            if (!t) {
                if (req) { fprintf(stderr, "nemochonk: missing tensor %s\n", name.c_str()); throw nc_error{}; }
                return {};
            }
            return {t->vals, t->scal, t->type, (int) t->ne0, (int) t->ne1};
        };
        auto get_f = [](const qz_loader & L, const std::string & name, bool req = true) -> const float * {
            const qz_dev_tensor * t = L.get(name.c_str());
            if (!t) {
                if (req) { fprintf(stderr, "nemochonk: missing tensor %s\n", name.c_str()); throw nc_error{}; }
                return nullptr;
            }
            return (const float *) t->vals;
        };

        int max_ff_loc = 1;
        for (int il = 0; il < hp.n_layer_all; ++il) {
            max_ff_loc = std::max(max_ff_loc, hp.n_ff[il] / TP);
            max_ff_loc = std::max(max_ff_loc, hp.n_ff_exp[il] / TP);
        }

        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            K.tok_embd     = tok_embd_bf16_host
                             ? nc_w{tok_embd_bf16_host, nullptr, GGML_TYPE_BF16, hp.n_embd, hp.n_vocab}
                             : get_w(K.L, "token_embd.weight");
            K.output       = get_w(K.L, "output.weight");
            K.output_norm  = get_f(K.L, "output_norm.weight");
            K.hc_head_read = get_f(K.L, "hc_head_read.weight");
            K.ly.resize(hp.n_layer_all);
            K.ikc.resize(hp.n_layer_all, nullptr);
            K.ikc_q8.resize(hp.n_layer_all, nullptr);
            K.ikc_qs.resize(hp.n_layer_all, nullptr);
            K.kc_q8.resize(hp.n_layer_all, nullptr);
            K.kc_qs.resize(hp.n_layer_all, nullptr);
            K.vc_q8.resize(hp.n_layer_all, nullptr);
            K.vc_qs.resize(hp.n_layer_all, nullptr);
            K.conv_hist.resize(hp.n_layer_all, nullptr);
            K.ssm_st.resize(hp.n_layer_all, nullptr);
            K.snap_ch.resize(hp.n_layer_all, nullptr);
            K.snap_st.resize(hp.n_layer_all, nullptr);

            const size_t conv_c_all = (size_t) h_ssm_loc * (128 + 3 * 128 + 3 * 64);
            const size_t st_elems = (size_t) h_ssm_loc * 128 * 64;
            const size_t ch_elems = 3 * conv_c_all;
            int n_recr_cnt = 0;
            for (int il = 0; il < hp.n_layer_all; ++il) if (hp.is_recr[il]) ++n_recr_cnt;
            K.recr_slab_bytes = (size_t) n_recr_cnt * (st_elems + ch_elems) * sizeof(float);
            if (K.recr_slab_bytes > 0) NC_CHECK(qz_dmalloc(&K.recr_slab, K.recr_slab_bytes, "nc recr slab"));
            int recr_i = 0;

            for (int il = 0; il < hp.n_layer_all; ++il) {
                auto & l = K.ly[il];
                l.is_recr = hp.is_recr[il];
                l.is_mtp  = (il >= hp.n_layer);
                l.is_moe  = (hp.n_ff_exp[il] > 0);
                l.has_ffn = (hp.n_ff[il] > 0 || hp.n_ff_exp[il] > 0);
                const std::string p = "blk." + std::to_string(il) + ".";

                l.attn_norm = get_f(K.L, p + "attn_norm.weight");
                if (!l.is_mtp) {
                    l.hc_attn_read  = get_f(K.L, p + "hc_attn_read.weight");
                    l.hc_attn_write = get_f(K.L, p + "hc_attn_write.weight");
                    l.hc_attn_mix   = get_f(K.L, p + "hc_attn_mix.weight");
                } else {
                    l.nextn_eh_proj          = get_w(K.L, p + "nextn.eh_proj.weight");
                    l.nextn_enorm            = get_f(K.L, p + "nextn.enorm.weight");
                    l.nextn_hnorm            = get_f(K.L, p + "nextn.hnorm.weight");
                    l.nextn_shared_head_norm = get_f(K.L, p + "nextn.shared_head_norm.weight");
                }

                l.wq = get_w(K.L, p + "attn_q.weight");
                l.wk = get_w(K.L, p + "attn_k.weight");
                l.wv = get_w(K.L, p + "attn_v.weight");
                l.wo = get_w(K.L, p + "attn_output.weight");
                if (l.is_recr) {
                    l.wg         = get_w(K.L, p + "attn_gate.weight");
                    l.ssm_conv1d = get_f(K.L, p + "ssm_conv1d.weight");
                    l.ssm_alpha  = get_w(K.L, p + "ssm_alpha.weight");
                    l.ssm_beta   = get_w(K.L, p + "ssm_beta.weight");
                    l.ssm_a      = get_f(K.L, p + "ssm_a.weight");
                    l.ssm_dt_b   = get_f(K.L, p + "ssm_dt.bias");
                    l.ssm_norm   = get_f(K.L, p + "ssm_norm.weight");
                    const size_t conv_c = (size_t) h_ssm_loc * (128 + 3 * 128 + 3 * 64);
                    K.ssm_st[il]    = K.recr_slab + (size_t) recr_i * (st_elems + ch_elems);
                    K.conv_hist[il] = K.ssm_st[il] + st_elems;
                    ++recr_i;
                    if (il < hp.n_layer) {
                        NC_CHECK(qz_dmalloc(&K.snap_ch[il], (size_t) NC_SNAP_MAX * 3 * conv_c * sizeof(float), "nc snap"));
                        NC_CHECK(qz_dmalloc(&K.snap_st[il], (size_t) NC_SNAP_MAX * h_ssm_loc * 128 * 64 * sizeof(float), "nc snap"));
                    }
                } else {
                    l.idx_q_norm   = get_f(K.L, p + "indexer.q_norm.weight", !l.is_mtp);
                    l.idx_q_norm_b = get_f(K.L, p + "indexer.q_norm.bias",   !l.is_mtp);
                    l.idx_k_norm   = get_f(K.L, p + "indexer.k_norm.weight", !l.is_mtp);
                    l.idx_k_norm_b = get_f(K.L, p + "indexer.k_norm.bias",   !l.is_mtp);
                    l.idx_q_b      = get_w(K.L, p + "indexer.attn_q_b.weight", !l.is_mtp);
                    l.idx_k        = get_w(K.L, p + "indexer.attn_k.weight",   !l.is_mtp);
                    l.idx_proj     = get_w(K.L, p + "indexer.proj.weight",     !l.is_mtp);
                    // Sequence-parallel Q8_0 KV cache (kv_cap = capacity / TP when kv_sharded -> 4x less KV VRAM, 1M+ ctx!).
                    // FP16 K.ikc[il] eliminated: all prefill & decode DSA paths read K.ikc_q8[il] directly via ptab_d!
                    K.ikc[il] = nullptr;
                    NC_CHECK(qz_dmalloc(&K.ikc_q8[il], (size_t) kv_cap * hp.idx_head_dim * sizeof(int8_t), "nc idx q8"));
                    NC_CHECK(qz_dmalloc(&K.ikc_qs[il], (size_t) kv_cap * sizeof(float), "nc idx qs"));
                    NC_CHECK(qz_dmalloc(&K.kc_q8[il], (size_t) kv_cap * hp.head_dim * sizeof(int8_t), "nc kv q8"));
                    NC_CHECK(qz_dmalloc(&K.kc_qs[il], (size_t) kv_cap * sizeof(float), "nc kv qs"));
                    NC_CHECK(qz_dmalloc(&K.vc_q8[il], (size_t) kv_cap * hp.head_dim * sizeof(int8_t), "nc kv q8"));
                    NC_CHECK(qz_dmalloc(&K.vc_qs[il], (size_t) kv_cap * sizeof(float), "nc kv qs"));
                    if (c == 0) kv_layers.push_back(il);
                }
                if (l.has_ffn) {
                    l.ffn_norm = get_f(K.L, p + "ffn_norm.weight");
                    if (!l.is_mtp) {
                        l.hc_ffn_read  = get_f(K.L, p + "hc_ffn_read.weight");
                        l.hc_ffn_write = get_f(K.L, p + "hc_ffn_write.weight");
                        l.hc_ffn_mix   = get_f(K.L, p + "hc_ffn_mix.weight");
                    }
                    if (!l.is_moe) {
                        l.ffn_up   = get_w(K.L, p + "ffn_up.weight");
                        l.ffn_down = get_w(K.L, p + "ffn_down.weight");
                    } else {
                        if (!l.is_mtp) l.hc_moe_read = get_f(K.L, p + "hc_moe_read.weight");
                        l.ffn_pre_exp_norm = get_f(K.L, p + "ffn_pre_exp_norm.weight", !l.is_mtp);
                        l.ffn_gate_inp     = get_w(K.L, p + "ffn_gate_inp.weight");
                        l.ffn_exp_probs_b  = get_f(K.L, p + "exp_probs_b.bias");
                        l.ffn_latent_down  = get_w(K.L, p + "ffn_latent_down.weight");
                        l.ffn_latent_up    = get_w(K.L, p + "ffn_latent_up.weight");
                        l.ffn_routed_norm  = get_f(K.L, p + "ffn_routed_norm.weight");
                        l.ffn_up_exps      = get_w(K.L, p + "ffn_up_exps.weight");
                        l.ffn_down_exps    = get_w(K.L, p + "ffn_down_exps.weight");
                        l.ffn_up_shexp     = get_w(K.L, p + "ffn_up_shexp.weight");
                        l.ffn_down_shexp   = get_w(K.L, p + "ffn_down_shexp.weight");
                    }
                }
            }

            NC_CHECK(qz_dmalloc(&K.ptab_d, (size_t) n_kv_pages * sizeof(int32_t), "nc ptab"));
            {
                std::vector<int32_t> id_tab(n_kv_pages);
                for (int lp = 0; lp < n_kv_pages; ++lp) id_tab[lp] = lp;
                NC_CHECK(hipMemcpy(K.ptab_d, id_tab.data(), (size_t) n_kv_pages * sizeof(int32_t), hipMemcpyHostToDevice));
            }
            // Allocate scratch buffers
            const int D = hp.n_embd;
            const int q_max = std::max(h_att_loc * hp.head_dim, h_ssm_loc * 128);
            const int k_max = std::max(hp.head_dim, 3 * h_ssm_loc * 128);
            const int v_max = std::max(hp.head_dim, 3 * h_ssm_loc * 64);
            const int g_max = h_ssm_loc * 64;
            const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);

            NC_CHECK(qz_dmalloc(&K.toks_d,    (size_t) M_MAX * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.irow_d,    (size_t) M_MAX * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.streams,   (size_t) M_MAX * 3 * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.cur,       (size_t) M_MAX * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.shortcut,  (size_t) M_MAX * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.shortcut_q8, (size_t) M_MAX * D * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.shortcut_qs, (size_t) M_MAX * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.upd,       (size_t) M_MAX * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.peer_buf,  (size_t) M_MAX * D * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.q_buf,     (size_t) M_MAX * q_max * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.k_buf,     (size_t) M_MAX * k_max * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.v_buf,     (size_t) M_MAX * v_max * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.g_buf,     (size_t) M_MAX * g_max * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.conv_out,  (size_t) M_MAX * conv_c * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.ssm_g,     (size_t) M_MAX * h_ssm_loc * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.ssm_b,     (size_t) M_MAX * 3 * h_ssm_loc * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.attn_out,  (size_t) M_MAX * std::max(h_att_loc * hp.head_dim, g_max) * sizeof(float), "nc scratch"));
            const size_t max_wy_ch = (size_t) ((M_MAX + NC_WY_C - 1) / NC_WY_C) * h_ssm_loc;
            NC_CHECK(qz_dmalloc(&K.wy_WQT, max_wy_ch * 64 * 64 * sizeof(__half2), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.wy_Kt,  max_wy_ch * NC_WY_L * 64 * sizeof(__half2), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.wy_U,   max_wy_ch * NC_WY_L * 64 * sizeof(float), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.wy_M,   max_wy_ch * NC_WY_C * NC_WY_L * sizeof(float), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.wy_ec,  max_wy_ch * (NC_WY_C + 1) * sizeof(float), "nc wy"));
            NC_CHECK(qz_dmalloc(&K.idx_q,     (size_t) M_MAX * hp.idx_n_head * hp.idx_head_dim * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.idx_k,     (size_t) M_MAX * hp.idx_head_dim * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.idx_w,     (size_t) M_MAX * hp.idx_n_head * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.idx_tmp,   (size_t) M_MAX * D * sizeof(float), "nc scratch"));
            const size_t sp_pf_min = kv_sharded ? ((size_t) M_MAX * 16 * (128 + 258)) : 0ULL;
            const size_t dsa_lim = (TP == 2) ? 33554432ULL : 134217728ULL;
            const size_t dsa_cap = std::max<size_t>(sp_pf_min,
                                    std::max<size_t>((size_t) NC_VER_MAX_N * kv_cap,
                                                     std::min<size_t>((size_t) 768 * kv_cap, dsa_lim)));
            K.dsa_cap = dsa_cap;
            NC_CHECK(qz_dmalloc(&K.dsa_scores, dsa_cap * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.dsa_sel,   (size_t) M_MAX * hp.idx_top_k * sizeof(int32_t), "nc scratch"));
            if (kv_sharded) {
                NC_CHECK(qz_dmalloc_uncached(&K.sp_q_dec,   (size_t) NC_VER_MAX_N * 16 * 256 * sizeof(float), "nc sp dec"));
                NC_CHECK(qz_dmalloc_uncached(&K.sp_oml_dec, (size_t) 4 * NC_VER_MAX_N * 4 * 258 * sizeof(float), "nc sp dec"));
                NC_CHECK(qz_dmalloc_uncached(&K.sp_q_pf,    (size_t) 2048 * 16 * 68 * sizeof(float), "nc sp pf"));
                NC_CHECK(qz_dmalloc_uncached(&K.sp_oml_pf,  (size_t) 4 * 2048 * 4 * 68 * sizeof(float), "nc sp pf"));
            }
            NC_CHECK(qz_dmalloc(&K.router_lg, (size_t) M_MAX * hp.n_expert * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.exp_ids,   (size_t) M_MAX * hp.n_expert_used * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.exp_wts,   (size_t) M_MAX * hp.n_expert_used * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.exp_off,   (size_t) (hp.n_expert + 2) * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.grp_tok,   (size_t) M_MAX * hp.n_expert_used * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.grp_ek,    (size_t) M_MAX * hp.n_expert_used * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.grp_wt,    (size_t) M_MAX * hp.n_expert_used * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.moe_tiles, (size_t) ((M_MAX * hp.n_expert_used) / 16 + hp.n_expert + 16) * sizeof(int4), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.latent,    (size_t) M_MAX * hp.moe_latent * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.routed,    (size_t) M_MAX * hp.moe_latent * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.routed_peer,(size_t) M_MAX * hp.moe_latent * sizeof(float), "nc scratch"));
            int max_exp_ff_loc = 0;
            for (int il = 0; il < hp.n_layer_all; ++il)
                if (K.ly[il].is_moe) max_exp_ff_loc = std::max(max_exp_ff_loc, hp.n_ff_exp[il] / TP);
            if (max_exp_ff_loc == 0) max_exp_ff_loc = max_ff_loc;
            NC_CHECK(qz_dmalloc(&K.moe_mid,   (size_t) M_MAX * hp.n_expert_used * hp.moe_latent * sizeof(__half), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.ffn_mid,   (size_t) M_MAX * max_ff_loc * sizeof(float), "nc scratch"));
            const size_t lat_q_elems = (size_t) M_MAX * hp.moe_latent;
            const size_t mid_q_elems = (size_t) M_MAX * hp.n_expert_used * max_exp_ff_loc;
            const size_t max_q_elems = lat_q_elems + mid_q_elems;
            NC_CHECK(qz_dmalloc(&K.aq,        max_q_elems * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as,        (max_q_elems / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_cur,    (size_t) NC_VER_MAX_N * D * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_cur,    (size_t) NC_VER_MAX_N * (D / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_sh,     (size_t) NC_VER_MAX_N * D * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_sh,     (size_t) NC_VER_MAX_N * (D / 32) * sizeof(float), "nc scratch"));
            const int max_sh_mid = std::max(max_ff_loc, std::max(h_ssm_loc * 64, h_att_loc * hp.head_dim));
            NC_CHECK(qz_dmalloc(&K.aq_sh_mid, (size_t) NC_VER_MAX_N * max_sh_mid * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_sh_mid, (size_t) NC_VER_MAX_N * (max_sh_mid / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_eh,     (size_t) NC_VER_MAX_N * 2 * D * sizeof(int8_t), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.as_eh,     (size_t) NC_VER_MAX_N * (2 * D / 32) * sizeof(float), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.mtp_h,       (size_t) NC_VER_MAX_N * D * sizeof(float), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.mtp_x,       (size_t) NC_VER_MAX_N * D * sizeof(float), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.tick_mtph_d, (size_t) D * sizeof(float), "nc mtp"));
            {
                std::vector<float *> h_st, h_sst, h_ch, h_sch;
                for (int il = 0; il < hp.n_layer; ++il) if (K.ly[il].is_recr) {
                    h_st.push_back(K.ssm_st[il]); h_sst.push_back(K.snap_st[il]);
                    h_ch.push_back(K.conv_hist[il]); h_sch.push_back(K.snap_ch[il]);
                }
                K.n_recr_layers = (int) h_st.size();
                if (K.n_recr_layers > 0) {
                    const size_t pb = (size_t) K.n_recr_layers * sizeof(float *);
                    NC_CHECK(qz_dmalloc(&K.ssm_st_ptrs_d, pb, "nc snap ptrs"));
                    NC_CHECK(qz_dmalloc(&K.snap_st_ptrs_d, pb, "nc snap ptrs"));
                    NC_CHECK(qz_dmalloc(&K.conv_hist_ptrs_d, pb, "nc snap ptrs"));
                    NC_CHECK(qz_dmalloc(&K.snap_ch_ptrs_d, pb, "nc snap ptrs"));
                    NC_CHECK(hipMemcpy(K.ssm_st_ptrs_d, h_st.data(), pb, hipMemcpyHostToDevice));
                    NC_CHECK(hipMemcpy(K.snap_st_ptrs_d, h_sst.data(), pb, hipMemcpyHostToDevice));
                    NC_CHECK(hipMemcpy(K.conv_hist_ptrs_d, h_ch.data(), pb, hipMemcpyHostToDevice));
                    NC_CHECK(hipMemcpy(K.snap_ch_ptrs_d, h_sch.data(), pb, hipMemcpyHostToDevice));
                }
            }
            NC_CHECK(qz_dmalloc(&K.logits,    (size_t) std::max(nvl, NC_VER_MAX_N * 2048) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.argmax_v,  (size_t) NC_VER_MAX_N * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.argmax_i,  (size_t) NC_VER_MAX_N * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.meta_d,    6 * sizeof(int32_t), "nc scratch"));
            NC_CHECK(hipHostMalloc(&K.toks_h,    (size_t) M_MAX * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.irow_h,    (size_t) M_MAX * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.meta_h,    16 * 6 * sizeof(int32_t), hipHostMallocDefault));
            memset(K.meta_h, 0, 16 * 6 * sizeof(int32_t));
            K.meta_h_slot = 0;
            NC_CHECK(hipHostMalloc(&K.argmax_vh, (size_t) NC_VER_MAX_N * sizeof(float), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.argmax_ih, (size_t) NC_VER_MAX_N * sizeof(int32_t), hipHostMallocDefault));
            if (c == 0) {
                const unsigned int coh_flags = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
                if (hipHostMalloc((void **) &K.dec_out_h, 64, coh_flags) == hipSuccess) {
                    memset(K.dec_out_h, 0, 64);
                    if (hipHostGetDevicePointer((void **) &K.dec_out_d, K.dec_out_h, 0) != hipSuccess) K.dec_out_d = nullptr;
                }
                if (hipHostMalloc((void **) &K.mtp_out_h, 64, coh_flags) == hipSuccess) {
                    memset(K.mtp_out_h, 0, 64);
                    if (hipHostGetDevicePointer((void **) &K.mtp_out_d, K.mtp_out_h, 0) != hipSuccess) K.mtp_out_d = nullptr;
                }
                if (hipHostMalloc((void **) &K.ver_out_h, 64, coh_flags) == hipSuccess) {
                    memset(K.ver_out_h, 0, 64);
                    if (hipHostGetDevicePointer((void **) &K.ver_out_d, K.ver_out_h, 0) != hipSuccess) K.ver_out_d = nullptr;
                }
            }
            const size_t sdma_bytes = (size_t) M_MAX * D / 2 + ((size_t) M_MAX * D / 32) * sizeof(__half);
            NC_CHECK(qz_dmalloc(&K.sdma_out, sdma_bytes, "nc sdma"));
            for (int h = 0; h < 2; ++h) {
                for (int s = 0; s < 2; ++s) {
                    NC_CHECK(qz_dmalloc_uncached(&K.ar_in[h][s], (size_t) NC_VER_MAX_N * D * sizeof(uint16_t), "nc p2p"));
                    NC_CHECK(qz_dmalloc_uncached(&K.ar_flag[h][s], (size_t) NC_VER_MAX_N * 8 * sizeof(uint32_t), "nc p2p"));
                    NC_CHECK(hipMemset(K.ar_flag[h][s], 0, (size_t) NC_VER_MAX_N * 8 * sizeof(uint32_t)));
                }
                NC_CHECK(qz_dmalloc_uncached(&K.am_in[h], 32 * sizeof(uint2), "nc p2p am"));
                NC_CHECK(qz_dmalloc_uncached(&K.am_flag[h], 32 * sizeof(uint32_t), "nc p2p am"));
                NC_CHECK(hipMemset(K.am_flag[h], 0, 32 * sizeof(uint32_t)));
            }
            for (int h = 0; h < 4; ++h) {
                for (int s = 0; s < 4; ++s) {
                    NC_CHECK(hipEventCreateWithFlags(&K.ev_ar[h][s], hipEventDisableTiming));
                    NC_CHECK(qz_dmalloc(&K.sdma_in[h][s], sdma_bytes, "nc sdma"));
                }
            }
            // Optional 3-Tap Zero-Init Residual EAGLE-3 MTP overlay (QZ_NC_EAGLE3=/path/to/eagle3_v7_*.safetensors)
            if constexpr (TP == 4) {
                const char * e3_path = getenv("QZ_NC_EAGLE3");
                if (e3_path && e3_path[0] && hp.n_layer_all > hp.n_layer) {
                    nc_st_file st;
                    auto & ml = K.ly[hp.n_layer];
                    bool ok = st.open(e3_path);
                    if (ok) {
                        ok = ok && st.load_to_f32_gpu("mtp_norm_e.weight", const_cast<float *>(ml.nextn_enorm), D);
                        ok = ok && st.load_to_f32_gpu("mtp_norm_h.weight", const_cast<float *>(ml.nextn_hnorm), D);
                        ok = ok && st.load_to_f32_gpu("mtp_norm.weight",   const_cast<float *>(ml.nextn_shared_head_norm), D);
                        ok = ok && st.load_to_f32_gpu("mtp_layers.0.attention_norm.weight",        const_cast<float *>(ml.attn_norm), D);
                        ok = ok && st.load_to_f32_gpu("mtp_layers.0.ffn_norm.weight",              const_cast<float *>(ml.ffn_norm), D);
                        ok = ok && st.load_to_f32_gpu("mtp_layers.0.shortcut_moe_pre_norm.weight", const_cast<float *>(ml.ffn_pre_exp_norm), D);
                        ok = ok && st.load_to_f32_gpu("mtp_layers.0.routed_expert_norm.weight",    const_cast<float *>(ml.ffn_routed_norm), hp.moe_latent);
                        ok = ok && st.load_to_f32_gpu("mtp_layers.0.gate.weight", const_cast<float *>((const float *) ml.ffn_gate_inp.v), (size_t) hp.n_expert * D);
                        if (ok && st.has("mtp_layers.0.router_biases") && ml.ffn_exp_probs_b) {
                            ok = st.load_to_f32_gpu("mtp_layers.0.router_biases", const_cast<float *>(ml.ffn_exp_probs_b), hp.n_expert);
                        }
                        auto overlay_bf16 = [&](const char * key, nc_w & w, int full_N, int full_K, int r0, int rn, int c0, int cn) -> bool {
                            void * dst = const_cast<void *>(w.v);
                            if (w.type != GGML_TYPE_BF16) {
                                void * fresh = nullptr;
                                NC_CHECK(qz_dmalloc(&fresh, (size_t) rn * cn * sizeof(uint16_t), "nc e3 overlay"));
                                K.owned_bufs.push_back(fresh);
                                w.v = fresh;
                                w.s = nullptr;
                                w.type = GGML_TYPE_BF16;
                                dst = fresh;
                            }
                            return st.load_bf16_slice_gpu(key, dst, full_N, full_K, r0, rn, c0, cn);
                        };
                        ok = ok && overlay_bf16("mtp_linear.weight", ml.nextn_eh_proj, D, 2 * D, 0, D, 0, 2 * D);
                        ok = ok && overlay_bf16("mtp_layers.0.attention.wq.weight", ml.wq, hp.n_head * hp.head_dim, D, c * ml.wq.N, ml.wq.N, 0, D);
                        ok = ok && overlay_bf16("mtp_layers.0.attention.wk.weight", ml.wk, ml.wk.N, D, 0, ml.wk.N, 0, D);
                        ok = ok && overlay_bf16("mtp_layers.0.attention.wv.weight", ml.wv, ml.wv.N, D, 0, ml.wv.N, 0, D);
                        ok = ok && overlay_bf16("mtp_layers.0.attention.wo.weight", ml.wo, D, hp.n_head * hp.head_dim, 0, D, c * ml.wo.K, ml.wo.K);
                        ok = ok && overlay_bf16("mtp_layers.0.routed_expert_down_proj.weight", ml.ffn_latent_down, hp.moe_latent, D, 0, hp.moe_latent, 0, D);
                        ok = ok && overlay_bf16("mtp_layers.0.routed_expert_up_proj.weight",   ml.ffn_latent_up,   D, hp.moe_latent, 0, D, c * ml.ffn_latent_up.K, ml.ffn_latent_up.K);
                        ok = ok && overlay_bf16("mtp_layers.0.shared_experts.w1.weight", ml.ffn_up_shexp,   hp.n_ff_exp[hp.n_layer], D, c * ml.ffn_up_shexp.N, ml.ffn_up_shexp.N, 0, D);
                        ok = ok && overlay_bf16("mtp_layers.0.shared_experts.w2.weight", ml.ffn_down_shexp, D, hp.n_ff_exp[hp.n_layer], 0, D, c * ml.ffn_down_shexp.K, ml.ffn_down_shexp.K);
                        if (ok && st.has("mtp_fc_3tap.weight")) {
                            NC_CHECK(qz_dmalloc(&K.e3_fc_f16, (size_t) D * 3 * D * sizeof(__half), "nc e3 fc"));
                            NC_CHECK(qz_dmalloc(&K.e3_taps,   (size_t) M_MAX * 2 * D * sizeof(__half), "nc e3 taps"));
                            NC_CHECK(qz_dmalloc(&K.e3_aq,     (size_t) NC_VER_MAX_N * 3 * D * sizeof(int8_t), "nc e3 aq"));
                            NC_CHECK(qz_dmalloc(&K.e3_as,     (size_t) NC_VER_MAX_N * ((3 * D) / 32) * sizeof(float), "nc e3 as"));
                            ok = st.load_bf16_slice_gpu("mtp_fc_3tap.weight", K.e3_fc_f16, D, 3 * D, 0, D, 0, 3 * D);
                            if (ok) {
                                const size_t n_fc = (size_t) D * 3 * D;
                                k_nc_bf16_to_f16_inplace<<<((n_fc >> 3) + 255) / 256, 256, 0, K.st>>>((uint16_t *) K.e3_fc_f16, n_fc);
                            }
                        } else {
                            ok = false;
                        }
                    }
                    if (!ok) {
                        fprintf(stderr, "nemochonk: ERROR loading QZ_NC_EAGLE3=%s on card %d\n", e3_path, c);
                        throw nc_error{};
                    }
                    if (c == 0) {
                        has_eagle3 = true;
                        fprintf(stderr, "nemochonk: [EAGLE-3 3-Tap] overlaid 17 MTP tensors + mtp_fc_3tap [%d x %d] from %s (taps={2,20,39})\n",
                                D, 3 * D, e3_path);
                    }
                }
            }
            // In-place BF16 -> FP16 conversion of all 2D trunk weights + output (0 extra VRAM, native fdot2 + zero prefill weight convert!)
            auto conv_f16 = [&](nc_w & w) {
                if (w.v && w.type == GGML_TYPE_BF16) {
                    const size_t n = (size_t) w.K * w.N;
                    k_nc_bf16_to_f16_inplace<<<((n >> 3) + 255) / 256, 256, 0, K.st>>>((uint16_t *) w.v, n);
                    w.type = GGML_TYPE_F16;
                }
            };
            conv_f16(K.output);
            for (int il = 0; il < hp.n_layer_all; ++il) {
                auto & l = K.ly[il];
                conv_f16(l.wq); conv_f16(l.wk); conv_f16(l.wv); conv_f16(l.wo); conv_f16(l.wg);
                conv_f16(l.ssm_alpha); conv_f16(l.ssm_beta);
                conv_f16(l.idx_q_b); conv_f16(l.idx_k); conv_f16(l.idx_proj);
                conv_f16(l.ffn_up); conv_f16(l.ffn_down);
                conv_f16(l.ffn_latent_down); conv_f16(l.ffn_latent_up);
                conv_f16(l.ffn_up_shexp); conv_f16(l.ffn_down_shexp);
                conv_f16(l.nextn_eh_proj);
                // Pack GDP / Attention FP16 weights into ONE contiguous 64-aligned FP16 matrix for 1-call prefill!
                // (Skip duplicate FP16 packs on TP2 to preserve ~1.35 GB/card VRAM for KV cache!)
                if constexpr (TP == 4) {
                auto pack_f16_rows = [&](std::initializer_list<const nc_w *> ws, __half *& dst, int & n_out, const char * tag) {
                    int n_raw = 0;
                    for (const nc_w * w : ws) { if (w->type != GGML_TYPE_F16) return; n_raw += w->N; }
                    const int n_pad = (n_raw + 63) & ~63;
                    n_out = n_pad;
                    NC_CHECK(qz_dmalloc(&dst, (size_t) n_pad * D * sizeof(__half), tag));
                    NC_CHECK(hipMemsetAsync(dst, 0, (size_t) n_pad * D * sizeof(__half), K.st));
                    size_t off = 0;
                    for (const nc_w * w : ws) {
                        const size_t cnt = (size_t) w->N * D;
                        NC_CHECK(hipMemcpyAsync(dst + off, w->v, cnt * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                        off += cnt;
                    }
                };
                if (l.is_recr && il < hp.n_layer)
                    pack_f16_rows({&l.wq, &l.wk, &l.wv, &l.wg, &l.ssm_alpha, &l.ssm_beta}, l.w_qkvgab, l.n_qkvgab, "nc qkvgab");
                if (!l.is_recr && il < hp.n_layer)
                    pack_f16_rows({&l.wq, &l.wk, &l.wv, &l.idx_k, &l.idx_proj}, l.w_att_qkv, l.n_att_qkv, "nc att_qkv");
                }
                // FP16 shadow of F32 router weight + packed [router, ffn_latent_down] for 1-call prefill rocBLAS!
                if (l.is_moe && l.ffn_gate_inp.v && l.ffn_gate_inp.type == GGML_TYPE_F32) {
                    const int nw = l.ffn_gate_inp.N * l.ffn_gate_inp.K;
                    NC_CHECK(qz_dmalloc(&l.ffn_gate_inp_f16, (size_t) nw * sizeof(__half), "nc router f16"));
                    k_nc_f32_to_f16<<<((nw >> 2) + 255) / 256, 256, 0, K.st>>>((const float *) l.ffn_gate_inp.v, l.ffn_gate_inp_f16, nw);
                    if constexpr (TP == 4) {
                    if (il < hp.n_layer && l.ffn_latent_down.type == GGML_TYPE_F16 && l.ffn_latent_down.K == D) {
                        l.n_rtr_lat = l.ffn_gate_inp.N + l.ffn_latent_down.N;
                        NC_CHECK(qz_dmalloc(&l.w_rtr_lat, (size_t) l.n_rtr_lat * D * sizeof(__half), "nc rtr_lat"));
                        const size_t c0 = (size_t) l.ffn_gate_inp.N * D;
                        const size_t c1 = (size_t) l.ffn_latent_down.N * D;
                        NC_CHECK(hipMemcpyAsync(l.w_rtr_lat,      l.ffn_gate_inp_f16,  c0 * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                        NC_CHECK(hipMemcpyAsync(l.w_rtr_lat + c0, l.ffn_latent_down.v, c1 * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                    }
                    }
                }
            }
            // Load-time Q8_0 trunk shadows for 2x decode HBM2 BW + 38.1 TOPS W8A8 prefill.
            // On native Q8_0 GGUFs, Q8_0 weights are zero-copy aliased on BOTH TP=4 and TP=2 (0 extra VRAM)!
            const bool is_q8_gguf = (K.output.type == GGML_TYPE_Q8_0);
            const bool use_q8_trunk = (TP == 4);
            const char * w8e = getenv("QZ_NC_W8A8");
            const bool use_w8a8 = (!w8e || atoi(w8e) != 0);
            const char * q4de = getenv("QZ_NC_Q4_DEC");
            const bool use_q4_dec = (TP == 4) && (q4de && atoi(q4de) != 0);
            if constexpr (TP == 4 || TP == 2) {
                if (use_q8_trunk || is_q8_gguf) {
                    auto alloc_owned = [&](auto *& ptr, size_t bytes, const char * tag) {
                        NC_CHECK(qz_dmalloc(&ptr, bytes, tag));
                        K.owned_bufs.push_back(ptr);
                    };
                    auto make_q8_f16 = [&](const __half * src, int N, int K_dim, int8_t *& qv, __half *& qs) {
                        if (!src || N <= 0 || K_dim <= 0 || (K_dim & 31) != 0) return;
                        const size_t n_el = (size_t) N * K_dim;
                        const int n_blk = (int) (n_el >> 5);
                        alloc_owned(qv, n_el * sizeof(int8_t), "nc q8v");
                        alloc_owned(qs, (size_t) n_blk * sizeof(__half), "nc q8s");
                        k_nc_quant_f16_to_q8<<<(n_blk + 7) / 8, 256, 0, K.st>>>(src, qv, qs, n_blk);
                    };
                    auto bind_q8 = [&](const nc_w & w, int8_t *& qv, __half *& qs) {
                        if (w.type == GGML_TYPE_Q8_0 && w.v && w.s && (w.K & 31) == 0) {
                            qv = const_cast<int8_t *>((const int8_t *) w.v);
                            qs = const_cast<__half *>((const __half *) w.s);
                        } else if (use_q8_trunk && w.type == GGML_TYPE_F16) {
                            make_q8_f16((const __half *) w.v, w.N, w.K, qv, qs);
                        }
                    };
                    auto make_q4_f16 = [&](const __half * src, int N, int K_dim, uint8_t *& q4v, __half *& q4s) {
                        if (!use_q4_dec || !src || N <= 0 || K_dim <= 0 || (K_dim & 31) != 0) return;
                        const size_t n_el = (size_t) N * K_dim;
                        const int n_blk = (int) (n_el >> 5);
                        alloc_owned(q4v, (n_el >> 1) * sizeof(uint8_t), "nc q4v");
                        alloc_owned(q4s, (size_t) n_blk * sizeof(__half), "nc q4s");
                        k_nc_quant_f16_to_q4<<<(n_blk + 7) / 8, 256, 0, K.st>>>(src, q4v, q4s, n_blk);
                    };
                    auto make_q4_q8 = [&](const int8_t * qv, const __half * qs, int N, int K_dim, uint8_t *& q4v, __half *& q4s) {
                        if (!use_q4_dec || !qv || !qs || N <= 0 || K_dim <= 0 || (K_dim & 31) != 0) return;
                        const size_t n_el = (size_t) N * K_dim;
                        const int n_blk = (int) (n_el >> 5);
                        alloc_owned(q4v, (n_el >> 1) * sizeof(uint8_t), "nc q4v");
                        alloc_owned(q4s, (size_t) n_blk * sizeof(__half), "nc q4s");
                        k_nc_quant_q8_to_q4<<<(n_blk + 7) / 8, 256, 0, K.st>>>(qv, qs, q4v, q4s, n_blk);
                    };
                    auto build_q4 = [&](const nc_w & w, uint8_t *& q4v, __half *& q4s) {
                        if (w.type == GGML_TYPE_Q8_0) make_q4_q8((const int8_t *) w.v, (const __half *) w.s, w.N, w.K, q4v, q4s);
                        else if (w.type == GGML_TYPE_F16) make_q4_f16((const __half *) w.v, w.N, w.K, q4v, q4s);
                    };
                    auto make_r8_f16 = [&](const __half * src, int N, int K_dim, int8_t *& r8, float *& rs) {
                        if (!use_q8_trunk || !use_w8a8 || !src || N <= 0 || K_dim <= 0 || (K_dim & 63) != 0 || (N & 3) != 0) return;
                        alloc_owned(r8, (size_t) N * K_dim * sizeof(int8_t), "nc r8v");
                        alloc_owned(rs, (size_t) N * sizeof(float), "nc r8s");
                        k_nc_quant_row_i8<false, __half><<<N, 256, 0, K.st>>>(src, r8, rs, K_dim);
                    };
                    auto make_r8_q8 = [&](const int8_t * qv, const __half * qs, int N, int K_dim, int8_t *& r8, float *& rs) {
                        if (!use_q8_trunk || !use_w8a8 || !qv || !qs || N <= 0 || K_dim <= 0 || (K_dim & 63) != 0 || (N & 3) != 0) return;
                        alloc_owned(r8, (size_t) N * K_dim * sizeof(int8_t), "nc r8v");
                        alloc_owned(rs, (size_t) N * sizeof(float), "nc r8s");
                        k_nc_q8_to_row_i8<<<N, 256, 0, K.st>>>(qv, qs, r8, rs, K_dim);
                    };
                    auto build_r8 = [&](const nc_w & w, int8_t *& r8, float *& rs) {
                        if (w.type == GGML_TYPE_Q8_0) make_r8_q8((const int8_t *) w.v, (const __half *) w.s, w.N, w.K, r8, rs);
                        else if (w.type == GGML_TYPE_F16) make_r8_f16((const __half *) w.v, w.N, w.K, r8, rs);
                    };
                    if (K.e3_fc_f16) make_q8_f16(K.e3_fc_f16, D, 3 * D, K.e3_fc_qv, K.e3_fc_qs);
                    bind_q8(K.output, K.out_qv, K.out_qs);
                    // Lossless Q4_0 shadows exclusively for blk.40 EAGLE-3/MTP drafter + e3_fc (2x less HBM2, trunk verifies in Q8_0!)
                    auto make_mtp_q4 = [&](const int8_t * qv, const __half * qs, int N, int K_dim,
                                           uint8_t *& q4v, __half *& q4s, const char * tag) {
                        if (TP != 4 || !qv || !qs || N <= 0 || K_dim <= 0 || (K_dim & 31) != 0) return;
                        const size_t n_el = (size_t) N * K_dim;
                        const int n_blk = (int) (n_el >> 5);
                        alloc_owned(q4v, (n_el >> 1) * sizeof(uint8_t), tag);
                        alloc_owned(q4s, (size_t) n_blk * sizeof(__half), tag);
                        k_nc_quant_q8_to_q4<<<(n_blk + 7) / 8, 256, 0, K.st>>>(qv, qs, q4v, q4s, n_blk);
                    };
                    const bool use_mtp_q4_lm    = (!getenv("QZ_NC_MTP_Q4_LM")    || atoi(getenv("QZ_NC_MTP_Q4_LM"))    != 0);
                    const bool use_mtp_q4_dense = (!getenv("QZ_NC_MTP_Q4_DENSE") || atoi(getenv("QZ_NC_MTP_Q4_DENSE")) != 0);
                    if (use_mtp_q4_lm) make_mtp_q4(K.out_qv, K.out_qs, K.output.N, K.output.K, K.out_q4v, K.out_q4s, "nc mtp q4lm");
                    if (use_mtp_q4_dense && K.e3_fc_qv) make_mtp_q4(K.e3_fc_qv, K.e3_fc_qs, D, 3 * D, K.e3_fc_q4v, K.e3_fc_q4s, "nc mtp q4e3fc");
                    for (int il = 0; il < hp.n_layer_all; ++il) {
                        auto & l = K.ly[il];
                        if (l.is_mtp) {
                            bind_q8(l.nextn_eh_proj, l.eh_proj_qv, l.eh_proj_qs);
                            if (use_mtp_q4_dense) make_mtp_q4(l.eh_proj_qv, l.eh_proj_qs, l.nextn_eh_proj.N, l.nextn_eh_proj.K, l.eh_proj_q4v, l.eh_proj_q4s, "nc mtp q4eh");
                        }
                        if (l.is_recr) {
                            const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                            const int n_pad = (n_raw + 63) & ~63;
                            if (l.w_qkvgab) {
                                make_q8_f16(l.w_qkvgab, n_pad, D, l.w_qkvgab_qv, l.w_qkvgab_qs);
                                if (il < hp.n_layer) {
                                    make_r8_f16(l.w_qkvgab, n_pad, D, l.w_qkvgab_r8, l.w_qkvgab_rs);
                                    make_q4_f16(l.w_qkvgab, n_raw, D, l.w_qkvgab_q4v, l.w_qkvgab_q4s);
                                }
                            } else if (il < hp.n_layer && l.wq.type == GGML_TYPE_Q8_0 && l.wk.type == GGML_TYPE_Q8_0 &&
                                       l.wv.type == GGML_TYPE_Q8_0 && l.wg.type == GGML_TYPE_Q8_0 &&
                                       l.ssm_alpha.type == GGML_TYPE_Q8_0 && l.ssm_beta.type == GGML_TYPE_Q8_0) {
                                l.n_qkvgab = n_pad;
                                const int nb_row = D >> 5;
                                alloc_owned(l.w_qkvgab_qv, (size_t) n_pad * D * sizeof(int8_t), "nc qkvgab q8v");
                                alloc_owned(l.w_qkvgab_qs, (size_t) n_pad * nb_row * sizeof(__half), "nc qkvgab q8s");
                                NC_CHECK(hipMemsetAsync(l.w_qkvgab_qv, 0, (size_t) n_pad * D * sizeof(int8_t), K.st));
                                NC_CHECK(hipMemsetAsync(l.w_qkvgab_qs, 0, (size_t) n_pad * nb_row * sizeof(__half), K.st));
                                size_t off_v = 0, off_s = 0;
                                auto cp_q8 = [&](const nc_w & w) {
                                    const size_t nv = (size_t) w.N * D;
                                    const size_t ns = (size_t) w.N * nb_row;
                                    NC_CHECK(hipMemcpyAsync(l.w_qkvgab_qv + off_v, w.v, nv * sizeof(int8_t), hipMemcpyDeviceToDevice, K.st));
                                    NC_CHECK(hipMemcpyAsync(l.w_qkvgab_qs + off_s, w.s, ns * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                                    off_v += nv; off_s += ns;
                                };
                                cp_q8(l.wq); cp_q8(l.wk); cp_q8(l.wv); cp_q8(l.wg); cp_q8(l.ssm_alpha); cp_q8(l.ssm_beta);
                                if constexpr (TP == 4) {
                                    make_r8_q8(l.w_qkvgab_qv, l.w_qkvgab_qs, n_pad, D, l.w_qkvgab_r8, l.w_qkvgab_rs);
                                    make_q4_q8(l.w_qkvgab_qv, l.w_qkvgab_qs, n_raw, D, l.w_qkvgab_q4v, l.w_qkvgab_q4s);
                                }
                            }
                            bind_q8(l.wo, l.wo_qv, l.wo_qs);
                            if (il < hp.n_layer) {
                                build_r8(l.wo, l.wo_r8, l.wo_rs);
                                build_q4(l.wo, l.wo_q4v, l.wo_q4s);
                            } else if (use_mtp_q4_dense) {
                                make_mtp_q4(l.wo_qv, l.wo_qs, l.wo.N, l.wo.K, l.wo_q4v, l.wo_q4s, "nc mtp q4wo");
                            }
                        } else {
                            if (l.w_att_qkv && l.n_att_qkv > 0 && il < hp.n_layer) {
                                make_r8_f16(l.w_att_qkv, l.n_att_qkv, D, l.w_att_qkv_r8, l.w_att_qkv_rs);
                            } else if (TP == 4 && use_q8_trunk && use_w8a8 && il < hp.n_layer && (D & 63) == 0 &&
                                       l.wq.type == GGML_TYPE_Q8_0 && l.wk.type == GGML_TYPE_Q8_0 &&
                                       l.wv.type == GGML_TYPE_Q8_0 && l.idx_k.type == GGML_TYPE_Q8_0 &&
                                       l.idx_proj.v && l.idx_proj.type == GGML_TYPE_F32) {
                                const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N + l.idx_proj.N;
                                const int n_pad = (n_raw + 63) & ~63;
                                l.n_att_qkv = n_pad;
                                alloc_owned(l.w_att_qkv_r8, (size_t) n_pad * D * sizeof(int8_t), "nc att_qkv r8v");
                                alloc_owned(l.w_att_qkv_rs, (size_t) n_pad * sizeof(float), "nc att_qkv r8s");
                                NC_CHECK(hipMemsetAsync(l.w_att_qkv_r8, 0, (size_t) n_pad * D * sizeof(int8_t), K.st));
                                NC_CHECK(hipMemsetAsync(l.w_att_qkv_rs, 0, (size_t) n_pad * sizeof(float), K.st));
                                int row_off = 0;
                                auto put_q8_r8 = [&](const nc_w & w) {
                                    k_nc_q8_to_row_i8<<<w.N, 256, 0, K.st>>>(
                                        (const int8_t *) w.v, (const __half *) w.s,
                                        l.w_att_qkv_r8 + (size_t) row_off * D, l.w_att_qkv_rs + row_off, D);
                                    row_off += w.N;
                                };
                                put_q8_r8(l.wq); put_q8_r8(l.wk); put_q8_r8(l.wv); put_q8_r8(l.idx_k);
                                k_nc_quant_row_i8<false, float><<<l.idx_proj.N, 256, 0, K.st>>>(
                                    (const float *) l.idx_proj.v,
                                    l.w_att_qkv_r8 + (size_t) row_off * D, l.w_att_qkv_rs + row_off, D);
                            }
                            bind_q8(l.wq, l.wq_qv, l.wq_qs);
                            bind_q8(l.wk, l.wk_qv, l.wk_qs);
                            bind_q8(l.wv, l.wv_qv, l.wv_qs);
                            bind_q8(l.idx_k, l.ik_qv, l.ik_qs);
                            bind_q8(l.idx_q_b, l.idx_q_b_qv, l.idx_q_b_qs);
                            if (il < hp.n_layer) build_r8(l.idx_q_b, l.idx_q_b_r8, l.idx_q_b_rs);
                            bind_q8(l.wo, l.wo_qv, l.wo_qs);
                            if (il < hp.n_layer) {
                                build_r8(l.wo, l.wo_r8, l.wo_rs);
                                build_q4(l.wo, l.wo_q4v, l.wo_q4s);
                            } else if (use_mtp_q4_dense) {
                                make_mtp_q4(l.wo_qv, l.wo_qs, l.wo.N, l.wo.K, l.wo_q4v, l.wo_q4s, "nc mtp q4wo");
                            }
                        }
                        if (l.has_ffn && !l.is_moe) {
                            bind_q8(l.ffn_up, l.ffn_up_qv, l.ffn_up_qs);
                            if (il < hp.n_layer) {
                                build_r8(l.ffn_up, l.ffn_up_r8, l.ffn_up_rs);
                                build_q4(l.ffn_up, l.ffn_up_q4v, l.ffn_up_q4s);
                            }
                            bind_q8(l.ffn_down, l.ffn_dn_qv, l.ffn_dn_qs);
                            if (il < hp.n_layer) {
                                build_r8(l.ffn_down, l.ffn_dn_r8, l.ffn_dn_rs);
                                build_q4(l.ffn_down, l.ffn_dn_q4v, l.ffn_dn_q4s);
                            }
                        }
                        if (l.has_ffn && l.is_moe) {
                            if (l.ffn_gate_inp_f16)
                                make_q8_f16(l.ffn_gate_inp_f16, hp.n_expert, D, l.rtr_qv, l.rtr_qs);
                            bind_q8(l.ffn_latent_down, l.lat_dn_qv, l.lat_dn_qs);
                            if (l.w_rtr_lat && l.n_rtr_lat > 0) {
                                make_q8_f16(l.w_rtr_lat, l.n_rtr_lat, D, l.w_rtr_lat_qv, l.w_rtr_lat_qs);
                                if (il < hp.n_layer) make_r8_f16(l.w_rtr_lat, l.n_rtr_lat, D, l.w_rtr_lat_r8, l.w_rtr_lat_rs);
                            } else if (l.rtr_qv && l.lat_dn_qv && l.ffn_latent_down.K == D) {
                                l.n_rtr_lat = hp.n_expert + l.ffn_latent_down.N;
                                const int nb_row = D >> 5;
                                alloc_owned(l.w_rtr_lat_qv, (size_t) l.n_rtr_lat * D * sizeof(int8_t), "nc rtr_lat q8v");
                                alloc_owned(l.w_rtr_lat_qs, (size_t) l.n_rtr_lat * nb_row * sizeof(__half), "nc rtr_lat q8s");
                                const size_t v0 = (size_t) hp.n_expert * D, v1 = (size_t) l.ffn_latent_down.N * D;
                                const size_t s0 = (size_t) hp.n_expert * nb_row, s1 = (size_t) l.ffn_latent_down.N * nb_row;
                                NC_CHECK(hipMemcpyAsync(l.w_rtr_lat_qv,      l.rtr_qv,    v0 * sizeof(int8_t), hipMemcpyDeviceToDevice, K.st));
                                NC_CHECK(hipMemcpyAsync(l.w_rtr_lat_qv + v0, l.lat_dn_qv, v1 * sizeof(int8_t), hipMemcpyDeviceToDevice, K.st));
                                NC_CHECK(hipMemcpyAsync(l.w_rtr_lat_qs,      l.rtr_qs,    s0 * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                                NC_CHECK(hipMemcpyAsync(l.w_rtr_lat_qs + s0, l.lat_dn_qs, s1 * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                                if (il < hp.n_layer) make_r8_q8(l.w_rtr_lat_qv, l.w_rtr_lat_qs, l.n_rtr_lat, D, l.w_rtr_lat_r8, l.w_rtr_lat_rs);
                            }
                            bind_q8(l.ffn_latent_up, l.lat_up_qv, l.lat_up_qs);
                            if (il < hp.n_layer) build_r8(l.ffn_latent_up, l.lat_up_r8, l.lat_up_rs);
                            bind_q8(l.ffn_up_shexp, l.sh_up_qv, l.sh_up_qs);
                            if (il < hp.n_layer) {
                                build_r8(l.ffn_up_shexp, l.sh_up_r8, l.sh_up_rs);
                                build_q4(l.ffn_up_shexp, l.sh_up_q4v, l.sh_up_q4s);
                            }
                            bind_q8(l.ffn_down_shexp, l.sh_dn_qv, l.sh_dn_qs);
                            if (il < hp.n_layer) {
                                build_r8(l.ffn_down_shexp, l.sh_dn_r8, l.sh_dn_rs);
                                build_q4(l.ffn_down_shexp, l.sh_dn_q4v, l.sh_dn_q4s);
                            } else if (use_mtp_q4_dense) {
                                make_mtp_q4(l.sh_dn_qv, l.sh_dn_qs, l.ffn_down_shexp.N, l.ffn_down_shexp.K, l.sh_dn_q4v, l.sh_dn_q4s, "nc mtp q4shdn");
                            }
                        }
                    }
                }
            }
            NC_CHECK(hipStreamSynchronize(K.st));
            // rocBLAS handle + BF16 activation scratch for fast prefill
            if (rocblas_create_handle(&K.rb) == rocblas_status_success) {
                rocblas_set_stream(K.rb, K.st);
            } else {
                K.rb = nullptr;
            }
            const int max_k_pf = std::max(D, max_ff_loc);
            NC_CHECK(qz_dmalloc(&K.a_bf16, (size_t) M_MAX * max_k_pf * sizeof(uint16_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.c_f16,  (size_t) M_MAX * 4864 * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.pf_Ag,  (size_t) M_MAX * max_k_pf * sizeof(int8_t), "nc pf_Ag"));
            NC_CHECK(qz_dmalloc(&K.pf_sag, (size_t) M_MAX * (max_k_pf / 32) * sizeof(float), "nc pf_sag"));
        }
        // Optional NemoSand Layer-1 Engram sidecar (zero-touch when QZ_NC_ENGRAM_DIR is unset)
        if (engram.init_from_env(g)) {
            const bool sm2 = engram.smask2_only();
            const int eng_kv_rows = sm2 ? (2 * hp.n_embd) : NC_ENG_KV_ROWS;
            const int kv_row_off  = sm2 ? (2 * hp.n_embd) : 0;
            const int eng_chunk   = 2048;
            {
                on(0);
                const size_t mbox_bytes = ((size_t) 64 + (size_t) NC_VER_MAX_N * NC_ENG_PKT_BYTES + 4095ULL) & ~4095ULL;
                const unsigned int coh_flags = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
                if (hipHostMalloc((void **) &eng_dec_mbox_h, mbox_bytes, coh_flags) == hipSuccess) {
                    memset(eng_dec_mbox_h, 0, mbox_bytes);
                } else {
                    eng_dec_mbox_h = nullptr;
                }
            }
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                qz_mem_scope mem("engram");
                if (eng_dec_mbox_h) {
                    if (hipHostGetDevicePointer((void **) &K.eng_dec_mbox_d, eng_dec_mbox_h, 0) != hipSuccess)
                        K.eng_dec_mbox_d = nullptr;
                }
                if (c == 0) {
                    NC_CHECK(hipHostMalloc(&K.eng_pkt_h[0], (size_t) M_MAX * NC_ENG_PKT_BYTES, hipHostMallocDefault));
                    NC_CHECK(hipHostMalloc(&K.eng_pkt_h[1], (size_t) M_MAX * NC_ENG_PKT_BYTES, hipHostMallocDefault));
                }
                NC_CHECK(qz_dmalloc(&K.eng_pkt_d,  (size_t) M_MAX * NC_ENG_PKT_BYTES, "nc engram"));
                NC_CHECK(qz_dmalloc(&K.eng_aq,     (size_t) eng_chunk * NC_ENG_ROW_DIM, "nc engram"));
                NC_CHECK(qz_dmalloc(&K.eng_as,     (size_t) eng_chunk * (NC_ENG_ROW_DIM >> 5) * sizeof(float), "nc engram"));
                NC_CHECK(qz_dmalloc(&K.eng_kv_out, (size_t) eng_chunk * eng_kv_rows * sizeof(float), "nc engram"));
                if constexpr (TP == 4) {
                    if (qz_link == QZ_LINK_P2P) {
                        NC_CHECK(qz_dmalloc_uncached(&K.eng_kv_ag, (size_t) NC_VER_MAX_N * eng_kv_rows * sizeof(float), "nc engram ag"));
                    }
                }
                NC_CHECK(qz_dmalloc(&K.eng_gate,   (size_t) NC_ENG_N_STREAM * hp.n_embd * sizeof(float), "nc engram"));
                NC_CHECK(hipMemcpy(K.eng_gate, engram.gate_f32_host.data(),
                                   (size_t) NC_ENG_N_STREAM * hp.n_embd * sizeof(float), hipMemcpyHostToDevice));
                __half * tmp_kv = nullptr;
                const size_t kv_bytes = (size_t) eng_kv_rows * NC_ENG_ROW_DIM * sizeof(__half);
                NC_CHECK(qz_dmalloc(&tmp_kv, kv_bytes, "nc engram tmp"));
                NC_CHECK(hipMemcpy(tmp_kv, engram.kv_f16_host.data() + (size_t) kv_row_off * NC_ENG_ROW_DIM,
                                   kv_bytes, hipMemcpyHostToDevice));
                NC_CHECK(qz_dmalloc(&K.eng_kv_qv, (size_t) eng_kv_rows * NC_ENG_ROW_DIM, "nc engram"));
                NC_CHECK(qz_dmalloc(&K.eng_kv_qs, (size_t) eng_kv_rows * (NC_ENG_ROW_DIM >> 5) * sizeof(__half), "nc engram"));
                const int n_eng_blks = eng_kv_rows * (NC_ENG_ROW_DIM >> 5);
                k_nc_quant_f16_to_q8<<<(n_eng_blks + 7) / 8, 256, 0, K.st>>>(
                    tmp_kv, K.eng_kv_qv, K.eng_kv_qs, n_eng_blks);
                NC_CHECK(hipStreamSynchronize(K.st));
                (void) qz_dfree(tmp_kv);
            }
            engram.kv_f16_host.clear(); engram.kv_f16_host.shrink_to_fit();
            engram.gate_f32_host.clear(); engram.gate_f32_host.shrink_to_fit();
            start_engram_pf_worker();
        }
        reset();
        const char * pe = getenv("QZ_NC_PROF");
        if (pe && atoi(pe) > 0) { prof_left = atoi(pe); pf_prof_left = 1; }
        ready = true;
        return true;
    }

    // ---- Paged KV helpers for qz_seq_store (Phase 2 VRAM pool & host swap) ----
    size_t kv_page_bytes() const {
        const size_t per_pos = (size_t) hp.idx_head_dim * sizeof(int8_t) + sizeof(float)
                             + (size_t) hp.head_dim * sizeof(int8_t)     + sizeof(float)
                             + (size_t) hp.head_dim * sizeof(int8_t)     + sizeof(float);
        return kv_layers.size() * (size_t) kv_page_loc * per_pos;
    }

    void ensure_kv_pack_meta(int c, bool need_stage, size_t pb) {
        auto & K = C[c];
        if (!K.kv_arr_ptrs_d) {
            const int n_arr = (int) kv_layers.size() * 6;
            std::vector<uint8_t *> ptrs;
            std::vector<uint32_t> bytes, offs;
            ptrs.reserve(n_arr);
            bytes.reserve(n_arr);
            offs.reserve(n_arr);
            uint32_t off = 0;
            auto add = [&](void * base, size_t elem_bytes) {
                const uint32_t pg_bytes = (uint32_t) ((size_t) kv_page_loc * elem_bytes);
                ptrs.push_back((uint8_t *) base);
                bytes.push_back(pg_bytes);
                offs.push_back(off);
                off += pg_bytes;
            };
            for (int il : kv_layers) {
                add(K.ikc_q8[il], (size_t) hp.idx_head_dim * sizeof(int8_t));
                add(K.ikc_qs[il], sizeof(float));
                add(K.kc_q8[il],  (size_t) hp.head_dim * sizeof(int8_t));
                add(K.kc_qs[il],  sizeof(float));
                add(K.vc_q8[il],  (size_t) hp.head_dim * sizeof(int8_t));
                add(K.vc_qs[il],  sizeof(float));
            }
            NC_CHECK(qz_dmalloc(&K.kv_arr_ptrs_d,  (size_t) n_arr * sizeof(uint8_t *), "nc kv meta"));
            NC_CHECK(qz_dmalloc(&K.kv_arr_bytes_d, (size_t) n_arr * sizeof(uint32_t),  "nc kv meta"));
            NC_CHECK(qz_dmalloc(&K.kv_arr_off_d,   (size_t) n_arr * sizeof(uint32_t),  "nc kv meta"));
            NC_CHECK(hipMemcpy(K.kv_arr_ptrs_d,  ptrs.data(),  (size_t) n_arr * sizeof(uint8_t *), hipMemcpyHostToDevice));
            NC_CHECK(hipMemcpy(K.kv_arr_bytes_d, bytes.data(), (size_t) n_arr * sizeof(uint32_t),  hipMemcpyHostToDevice));
            NC_CHECK(hipMemcpy(K.kv_arr_off_d,   offs.data(),  (size_t) n_arr * sizeof(uint32_t),  hipMemcpyHostToDevice));
            K.kv_n_arr = n_arr;
        }
        if (need_stage && !K.kv_stage_d) {
            const size_t stg = std::max<size_t>((size_t) 32ULL << 20, pb);
            NC_CHECK(qz_dmalloc(&K.kv_stage_d, stg, "nc kv stage"));
            K.kv_stage_bytes = stg;
        }
    }

    void kv_copy_pages(int c, const int * phys, int np, void * host, int dir, hipStream_t stm) {
        if (np <= 0 || kv_layers.empty()) return;
        NC_CHECK(hipSetDevice(C[c].dev));
        auto & K = C[c];
        const size_t pb = kv_page_bytes();
        ensure_kv_pack_meta(c, true, pb);
        const int max_chunk = std::min(256, (int) std::max<size_t>(1, K.kv_stage_bytes / pb));
        for (int off = 0; off < np; ) {
            const int chunk = std::min(np - off, max_chunk);
            nc_kv_phys_arg pa{};
            for (int j = 0; j < chunk; ++j) pa.p[j] = phys[off + j];
            char * host_chunk = (char *) host + (size_t) off * pb;
            const size_t xfer_bytes = (size_t) chunk * pb;
            const dim3 grid((unsigned) K.kv_n_arr, (unsigned) chunk);
            if (dir == 0) {
                k_nc_kv_pack_pages<<<grid, 256, 0, stm>>>(
                    K.kv_arr_ptrs_d, K.kv_arr_bytes_d, K.kv_arr_off_d,
                    K.kv_stage_d, pa, K.kv_n_arr, (uint32_t) pb, chunk);
                NC_CHECK(hipMemcpyAsync(host_chunk, K.kv_stage_d, xfer_bytes, hipMemcpyDeviceToHost, stm));
            } else {
                NC_CHECK(hipMemcpyAsync(K.kv_stage_d, host_chunk, xfer_bytes, hipMemcpyHostToDevice, stm));
                k_nc_kv_unpack_pages<<<grid, 256, 0, stm>>>(
                    K.kv_arr_ptrs_d, K.kv_arr_bytes_d, K.kv_arr_off_d,
                    K.kv_stage_d, pa, K.kv_n_arr, (uint32_t) pb, chunk);
            }
            off += chunk;
        }
    }

    void kv_page_dup(int c, int src, int dst, hipStream_t stm) {
        if (src == dst || kv_layers.empty()) return;
        NC_CHECK(hipSetDevice(C[c].dev));
        auto & K = C[c];
        ensure_kv_pack_meta(c, false, 0);
        k_nc_kv_dup_page<<<K.kv_n_arr, 256, 0, stm>>>(
            K.kv_arr_ptrs_d, K.kv_arr_bytes_d, K.kv_n_arr, src, dst);
    }

    void bind_ptab(const std::vector<int> & tab) {
        std::vector<int32_t> host_tab(n_kv_pages, trash_pg);
        bool is_id = true;
        const int n = std::min<int>((int) tab.size(), n_kv_pages);
        for (int lp = 0; lp < n; ++lp) {
            const int ph = (tab[lp] >= 0 && tab[lp] < pool_pages) ? tab[lp] : trash_pg;
            host_tab[lp] = ph;
            if (tab[lp] >= 0 && ph != lp) is_id = false;
        }
        ptab_identity = is_id;
        invalidate_dec_meta();
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipStreamSynchronize(C[c].st));
            NC_CHECK(hipMemcpy(C[c].ptab_d, host_tab.data(), (size_t) n_kv_pages * sizeof(int32_t), hipMemcpyHostToDevice));
        }
        on(0);
    }

    __half * linear_ikc(int c, int il, int n_vis_loc) {
        auto & K = C[c];
        if (ptab_identity || !K.ptab_d || n_vis_loc <= 0) return K.ikc[il];
        if ((size_t) n_vis_loc > K.ikc_lin_cap) {
            if (K.ikc_lin) { (void) qz_dfree(K.ikc_lin); K.ikc_lin = nullptr; K.ikc_lin_cap = 0; }
            const size_t new_cap = std::max<size_t>((size_t) n_vis_loc, (size_t) 2048);
            NC_CHECK(qz_dmalloc(&K.ikc_lin, new_cap * hp.idx_head_dim * sizeof(__half), "nc ikc lin"));
            K.ikc_lin_cap = new_cap;
        }
        k_nc_ikc_gather_f16<<<n_vis_loc, 64, 0, K.st>>>(K.ikc[il], K.ptab_d, K.ikc_lin, n_vis_loc, kv_sharded ? TP : 1);
        return K.ikc_lin;
    }

    // ---- Continuous multi-stream batched decode helpers (B = 2..NC_MAX_BATCH) ----
    bool can_batch() const {
        return TP == 4 && kv_sharded && qz_link == QZ_LINK_P2P &&
               C[0].out_qv != nullptr && C[0].recr_slab_bytes > 0 && n_kv_pages > 0;
    }

    void batch_sync_ptr_tables() {
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            NC_CHECK(hipStreamSynchronize(K.st));
            NC_CHECK(hipMemcpy(K.b_recr_ptrs_d, K.b_recr_slab, nc_card::NC_MAX_BATCH * sizeof(float *), hipMemcpyHostToDevice));
            NC_CHECK(hipMemcpy(K.b_mtph_ptrs_d, K.b_mtp_h,     nc_card::NC_MAX_BATCH * sizeof(float *), hipMemcpyHostToDevice));
            NC_CHECK(hipMemcpy(K.b_ptab_ptrs_d, K.b_ptab_d,    nc_card::NC_MAX_BATCH * sizeof(int32_t *), hipMemcpyHostToDevice));
        }
        on(0);
    }

    bool init_batch_slots() {
        if (batch_ready) return true;
        if (!can_batch()) return false;
        const int D = hp.n_embd;
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            for (int s = 0; s < nc_card::NC_MAX_BATCH; ++s) {
                NC_CHECK(qz_dmalloc(&K.b_recr_slab[s], K.recr_slab_bytes, "nc batch recr"));
                NC_CHECK(qz_dmalloc(&K.b_mtp_h[s], (size_t) D * sizeof(float), "nc batch mtph"));
                NC_CHECK(qz_dmalloc(&K.b_ptab_d[s], (size_t) n_kv_pages * sizeof(int32_t), "nc batch ptab"));
            }
            NC_CHECK(qz_dmalloc(&K.b_pos_d, nc_card::NC_BATCH_MAX_N * sizeof(int32_t), "nc batch pos"));
            NC_CHECK(hipHostMalloc(&K.b_pos_h, nc_card::NC_BATCH_MAX_N * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(qz_dmalloc(&K.b_snap_slot_d, nc_card::NC_MAX_BATCH * sizeof(int32_t), "nc batch snap"));
            NC_CHECK(hipHostMalloc(&K.b_snap_slot_h, nc_card::NC_MAX_BATCH * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(qz_dmalloc(&K.b_k_last_d, nc_card::NC_MAX_BATCH * sizeof(int32_t), "nc batch klast"));
            NC_CHECK(hipHostMalloc(&K.b_k_last_h, nc_card::NC_MAX_BATCH * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(qz_dmalloc(&K.b_recr_ptrs_d, nc_card::NC_MAX_BATCH * sizeof(float *), "nc batch ptrs"));
            NC_CHECK(qz_dmalloc(&K.b_mtph_ptrs_d, (nc_card::NC_BATCH_MAX_N + nc_card::NC_MAX_BATCH) * sizeof(float *), "nc batch ptrs"));
            NC_CHECK(qz_dmalloc(&K.b_ptab_ptrs_d, nc_card::NC_BATCH_MAX_N * sizeof(int32_t *), "nc batch ptrs"));
            NC_CHECK(hipHostMalloc(&K.b_recr_ptrs_h, nc_card::NC_MAX_BATCH * sizeof(float *), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.b_mtph_ptrs_h, (nc_card::NC_BATCH_MAX_N + nc_card::NC_MAX_BATCH) * sizeof(float *), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.b_ptab_ptrs_h, nc_card::NC_BATCH_MAX_N * sizeof(int32_t *), hipHostMallocDefault));
            NC_CHECK(qz_dmalloc(&K.b_commit_d, sizeof(nc_card::nc_batch_commit_meta), "nc batch commit"));
            NC_CHECK(hipHostMalloc(&K.b_commit_h, sizeof(nc_card::nc_batch_commit_meta), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.b_draft_h, sizeof(nc_card::nc_batch_draft_meta), hipHostMallocDefault));
            NC_CHECK(qz_dmalloc(&K.b_draft_toks_d, nc_card::NC_BATCH_MAX_N * sizeof(int32_t), "nc batch draft"));
            NC_CHECK(hipHostMalloc(&K.b_draft_toks_h, nc_card::NC_BATCH_MAX_N * sizeof(int32_t), hipHostMallocDefault));
        }
        batch_sync_ptr_tables();
        batch_ready = true;
        return true;
    }

    void batch_swap_slots(int a, int b) {
        if (a == b) return;
        for (int c = 0; c < TP; ++c) {
            std::swap(C[c].b_recr_slab[a], C[c].b_recr_slab[b]);
            std::swap(C[c].b_mtp_h[a],     C[c].b_mtp_h[b]);
            std::swap(C[c].b_ptab_d[a],    C[c].b_ptab_d[b]);
        }
        batch_sync_ptr_tables();
    }

    void batch_upload_slot_ptab(int s, const std::vector<int> & tab) {
        std::vector<int32_t> host_tab(n_kv_pages, trash_pg);
        const int n = std::min<int>((int) tab.size(), n_kv_pages);
        for (int lp = 0; lp < n; ++lp)
            host_tab[lp] = (tab[lp] >= 0 && tab[lp] < pool_pages) ? tab[lp] : trash_pg;
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipStreamSynchronize(C[c].st));
            NC_CHECK(hipMemcpy(C[c].b_ptab_d[s], host_tab.data(), (size_t) n_kv_pages * sizeof(int32_t), hipMemcpyHostToDevice));
        }
        on(0);
    }

    void batch_copy_live_to_slot(int s, const std::vector<int> & tab) {
        const size_t mtph_bytes = (size_t) hp.n_embd * sizeof(float);
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            NC_CHECK(hipMemcpyAsync(K.b_recr_slab[s], K.recr_slab, K.recr_slab_bytes, hipMemcpyDeviceToDevice, K.st));
            if (K.mtp_h) NC_CHECK(hipMemcpyAsync(K.b_mtp_h[s], K.mtp_h, mtph_bytes, hipMemcpyDeviceToDevice, K.st));
        }
        batch_upload_slot_ptab(s, tab);
    }

    void batch_slot_blob_d2h(int c, int s, void * host) {
        NC_CHECK(hipSetDevice(C[c].dev));
        auto & K = C[c];
        char * dst = (char *) host;
        NC_CHECK(hipStreamSynchronize(K.st));
        NC_CHECK(hipMemcpy(dst, K.b_recr_slab[s], K.recr_slab_bytes, hipMemcpyDeviceToHost));
        dst += K.recr_slab_bytes;
        if (K.mtp_h) NC_CHECK(hipMemcpy(dst, K.b_mtp_h[s], (size_t) hp.n_embd * sizeof(float), hipMemcpyDeviceToHost));
    }

    // Host-side TP argmax winner reduction (optionally computes top1-top2 logit gap).
    int32_t reduce_tp_argmax(int idx = 0, float * out_gap = nullptr) {
        int win = 0;
        for (int c = 1; c < TP; ++c) {
            if (C[c].argmax_vh[idx] > C[win].argmax_vh[idx] ||
                (C[c].argmax_vh[idx] == C[win].argmax_vh[idx] && C[c].argmax_ih[idx] < C[win].argmax_ih[idx]))
                win = c;
        }
        if (out_gap) {
            const float v1 = C[win].argmax_vh[idx];
            float v2 = C[win].argmax_vh[idx + 1];
            for (int c = 0; c < TP; ++c) {
                if (c != win && C[c].argmax_vh[idx] > v2) v2 = C[c].argmax_vh[idx];
            }
            *out_gap = v1 - v2;
        }
        return C[win].argmax_ih[idx];
    }

    // Layer-1 Engram injection + HC read + Q8 quant helper (used by decode, verify, and batch graphs).
    void enqueue_hc_read_q8(int c, int il, int n) {
        auto & K = C[c]; const auto & l = K.ly[il]; const int D = hp.n_embd;
        if (il == 1 && engram.enabled) enqueue_engram_layer1(c, 0, n);
        if (l.hc_moe_read) {
            k_nc_hc_read2_rmsnorm<<<n, 256, 0, K.st>>>(
                K.streams, l.hc_attn_read, l.attn_norm, K.cur,
                l.hc_moe_read, l.ffn_pre_exp_norm, K.shortcut, D, hp.rms_eps, n);
            k_nc_quant_q8<<<dim3(((D / 32) + 7) / 8, n), 256, 0, K.st>>>(K.cur, K.aq_cur, K.as_cur, D, n);
            k_nc_quant_q8<<<dim3(((D / 32) + 7) / 8, n), 256, 0, K.st>>>(K.shortcut, K.aq_sh, K.as_sh, D, n);
        } else {
            k_nc_hc_read_rmsnorm<<<n, 256, 0, K.st>>>(K.streams, l.hc_attn_read, l.attn_norm, K.cur, D, hp.rms_eps, n);
            k_nc_quant_q8<<<dim3(((D / 32) + 7) / 8, n), 256, 0, K.st>>>(K.cur, K.aq_cur, K.as_cur, D, n);
        }
    }

    // m=1 Sequence-Parallel DSA Top-K helper (used by decode graph & MTP draft graph).
    void enqueue_dsa_m1_sp(int c, int il, bool need_rmsnorm) {
        auto & K = C[c]; const auto & l = K.ly[il];
        const int D = hp.n_embd, top_k_loc = hp.idx_top_k / TP;
        const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
        uint32_t * g_buf = (uint32_t *) K.attn_out;
        if (l.idx_q_b_qv && l.idx_proj.type == GGML_TYPE_F32 && D <= 3072) {
            k_nc_dec_dsa_prep<<<34, 256, 0, K.st>>>(
                need_rmsnorm ? K.mtp_x : K.cur,
                l.attn_norm, hp.rms_eps, need_rmsnorm,
                need_rmsnorm ? K.cur : nullptr,
                l.idx_q_norm, l.idx_q_norm_b, hp.ln_eps,
                K.aq_sh_mid, K.as_sh_mid,
                (const float *) l.idx_proj.v, idx_scale, K.idx_w,
                g_buf, 516, D);
            k_nc_ver_gemv_q8_rpb4<1, false, false><<<(l.idx_q_b.N + 3) / 4, 256, 0, K.st>>>(
                K.aq_sh_mid, K.as_sh_mid, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, D, l.idx_q_b.N);
        } else {
            if (need_rmsnorm) k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.mtp_x, l.attn_norm, K.cur, D, hp.rms_eps, 1);
            k_nc_layernorm<<<1, 256, 0, K.st>>>(K.cur, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, 1);
            if (l.idx_q_b_qv)
                k_nc_dec_gemv_q8_lds<false><<<(l.idx_q_b.N + 15) / 16, 256, 0, K.st>>>(
                    K.idx_tmp, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, D, l.idx_q_b.N);
            else
                gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, 1);
            gemm(c, K.cur, l.idx_proj, K.idx_w, 1, idx_scale);
            k_nc_dec_zero_u32<<<3, 256, 0, K.st>>>(g_buf, 516);
        }
        uint16_t * dsa_k16 = (uint16_t *) K.dsa_scores;
        k_nc_dec_dsa_score_m1<<<240, 256, 0, K.st>>>(K.idx_q, K.idx_w, K.ikc_q8[il], K.ikc_qs[il], dsa_k16, g_buf, K.meta_d + 1, 0, c, TP, K.ptab_d);
        k_nc_ver_dsa_find_cut<<<1, 256, 0, K.st>>>(g_buf, 0, top_k_loc);
        k_nc_ver_dsa_topk_p2<<<dim3(60, 1), 256, 0, K.st>>>(dsa_k16, K.dsa_sel, g_buf, K.meta_d + 1, kv_cap, top_k_loc, c, TP);
        k_nc_ver_dsa_find_cut<<<1, 256, 0, K.st>>>(g_buf, 1, top_k_loc);
        k_nc_ver_dsa_topk_p3<<<dim3(60, 1), 256, 0, K.st>>>(dsa_k16, K.dsa_sel, g_buf, K.meta_d + 1, kv_cap, top_k_loc, 0, c, TP);
        k_nc_ver_dsa_topk_p3_sort<<<dim3(1, 1), 512, 0, K.st>>>(dsa_k16, K.dsa_sel, g_buf, K.meta_d + 1, kv_cap, top_k_loc, c, TP);
    }

    bool has_mbox_eng() const {
        static const bool cfg_mbox_eng = (!getenv("QZ_NC_MBOX_ENG") || atoi(getenv("QZ_NC_MBOX_ENG")) != 0);
        return cfg_mbox_eng && engram.enabled && hp.n_layer > 1 &&
               TP == 4 && qz_link == QZ_LINK_P2P &&
               eng_dec_mbox_h != nullptr && C[0].eng_dec_mbox_d != nullptr;
    }

    uint8_t * eng_mbox_pkt_base() const { return eng_dec_mbox_h ? (eng_dec_mbox_h + 64) : nullptr; }

    // Unified N-token HIP-graphed TP=4 forward pass:
    //   BATCHED=false: T-token speculative verify (shared sequence, GDP rollback snapshots, chained_toks)
    //   BATCHED=true : B-stream continuous batched decode (SEQ_T=1) or batched speculative verify (SEQ_T=2..3, N=B*SEQ_T)
    template <int N, bool SPARSE = false, bool BATCHED = false, int SEQ_T = 1>
    void run_multi_tok_graph_t(const int32_t * toks, int p0, const int32_t * pos, const int * slots,
                               int32_t * pred_out, bool chained_toks = false, bool sync_mtp = false,
                               int32_t * last_eng_tok = nullptr, int last_eng_pos = 0,
                               const std::function<void(uint8_t *)> & on_eng_mbox = {},
                               const std::function<void()> & on_eng_spec = {},
                               uint32_t deferred_mtp_aseq = 0) {
        static_assert(!BATCHED || (N % SEQ_T == 0));
        constexpr int B = BATCHED ? (N / SEQ_T) : 1;
        const bool cfg_ver_fuse = cfg_ver_fuse_on();
        const int vf_key = cfg_ver_fuse ? 1 : 0;
        if constexpr (!BATCHED) {
            if (ver_fuse_cached != vf_key) {
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c];
                    for (int t = 0; t <= NC_MTP_MAX_T; ++t) {
                        if (K.ver_exec[t])           { (void) hipGraphExecDestroy(K.ver_exec[t]);           K.ver_exec[t]           = nullptr; }
                        if (K.ver_exec_sparse[t])    { (void) hipGraphExecDestroy(K.ver_exec_sparse[t]);    K.ver_exec_sparse[t]    = nullptr; }
                        if (K.ver_exec_l0[t])        { (void) hipGraphExecDestroy(K.ver_exec_l0[t]);        K.ver_exec_l0[t]        = nullptr; }
                        if (K.ver_exec_sparse_l0[t]) { (void) hipGraphExecDestroy(K.ver_exec_sparse_l0[t]); K.ver_exec_sparse_l0[t] = nullptr; }
                    }
                }
                ver_fuse_cached = vf_key;
            }
        }
        const bool use_mbox_eng = has_mbox_eng();
        static const bool cfg_ver_p2p_am = (!getenv("QZ_NC_VER_P2P_AM") || atoi(getenv("QZ_NC_VER_P2P_AM")) != 0);
        const bool use_ver_p2p_am = (!BATCHED && cfg_ver_p2p_am && TP == 4 && qz_link == QZ_LINK_P2P &&
                                     N <= NC_MTP_MAX_T && C[0].ver_out_d != nullptr && C[0].ver_out_h != nullptr);
        auto & exec0 = [&]() -> hipGraphExec_t & {
            if constexpr (BATCHED) return SPARSE ? C[0].batch_exec_sparse[B][SEQ_T] : C[0].batch_exec[B][SEQ_T];
            else                   return SPARSE ? C[0].ver_exec_sparse[N]          : C[0].ver_exec[N];
        }();
        if (!exec0) {
            const int D = hp.n_embd;
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            const size_t conv_c_all = (size_t) h_ssm_loc * (128 + 3 * 128 + 3 * 64);
            const size_t st_elems = (size_t) h_ssm_loc * 128 * 64;
            const size_t ch_elems = 3 * conv_c_all;
            const bool do_mtp = BATCHED ? (sync_mtp && has_mtp() && C[0].ly[hp.n_layer].eh_proj_qv != nullptr && C[0].ly[hp.n_layer].wk_qv != nullptr) : true;
            for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed)); }
            int ar_idx = 0;
            auto ar_hc = [&](int il, bool is_ffn) {
                const uint32_t seq_off = (uint32_t) (++ar_idx);
                const int sl = (int) (seq_off & 1u);
                const bool has_ffn = C[0].ly[il].has_ffn;
                const bool to_ffn = (!is_ffn && has_ffn);
                const bool to_next = (!to_ffn && il + 1 < hp.n_layer);
                const bool to_head = (!to_ffn && il + 1 == hp.n_layer);
                const bool skip_next_hc = (to_next && il + 1 == 1 && engram.enabled);
                const bool e3_tap = (do_mtp && has_eagle3 && to_next && (il + 1 == 3 || il + 1 == 21));
                const int e3_slot = (do_mtp && has_eagle3) ? (e3_tap ? ((il + 1 == 3) ? 0 : 1) : (to_head ? 2 : -1)) : -1;
                const bool write_f32 = (SPARSE && to_next && !skip_next_hc && !C[0].ly[il + 1].is_recr);
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c]; const auto & l = K.ly[il];
                    const float * nh0 = nullptr, * nr0 = nullptr, * nh1 = nullptr, * nr1 = nullptr;
                    if (to_ffn) { nh0 = l.hc_ffn_read; nr0 = l.ffn_norm; }
                    else if (to_next && !skip_next_hc) {
                        const auto & ln = K.ly[il + 1];
                        nh0 = ln.hc_attn_read; nr0 = ln.attn_norm;
                        if (ln.hc_moe_read) { nh1 = ln.hc_moe_read; nr1 = ln.ffn_pre_exp_norm; }
                    } else if (to_head) { nh0 = K.hc_head_read; nr0 = K.output_norm; }
                    k_nc_ver_p2p_ar_hc_write<N><<<N, 384, 0, K.st>>>(
                        K.upd, K.streams, is_ffn ? l.hc_ffn_mix : l.hc_attn_mix, is_ffn ? l.hc_ffn_write : l.hc_attn_write,
                        K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                        C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                        D, (const uint32_t *) (K.meta_d + 2), seq_off, nh0, nr0, nh1, nr1, hp.rms_eps,
                        K.aq_cur, K.as_cur, K.aq_sh, K.as_sh,
                        (to_head && do_mtp && !has_eagle3) ? K.mtp_h : nullptr,
                        (to_head && do_mtp && has_eagle3) ? K.mtp_h : (write_f32 ? K.cur : nullptr),
                        nullptr,
                        (e3_slot >= 0) ? K.e3_aq : nullptr,
                        (e3_slot >= 0) ? K.e3_as : nullptr,
                        e3_slot);
                    if (to_head && do_mtp) {
                        if (has_eagle3) {
                            if (K.e3_fc_q4v) {
                                k_nc_ver_gemv_q4_rpb8<N, true><<<(D + 7) / 8, 256, 0, K.st>>>(
                                    K.e3_aq, K.e3_as, K.e3_fc_q4v, K.e3_fc_q4s, K.mtp_h, 3 * D, D);
                            } else if constexpr (N >= 6) {
                                k_nc_ver_b32v2_q8<N, 2, true, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                                    K.e3_aq, K.e3_as, K.e3_fc_qv, K.e3_fc_qs, K.mtp_h, 3 * D, D);
                            } else {
                                k_nc_ver_gemv_q8_rpb4<N, true, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                                    K.e3_aq, K.e3_as, K.e3_fc_qv, K.e3_fc_qs, K.mtp_h, 3 * D, D);
                            }
                        }
                        if constexpr (BATCHED && SEQ_T == 1) k_nc_batch_scatter_mtp_h<<<N, 256, 0, K.st>>>(K.mtp_h, K.b_mtph_ptrs_d, D);
                    }
                }
            };
            if constexpr (BATCHED && SEQ_T == 1) {
                if (do_mtp) {
                    const int ml_idx = hp.n_layer;
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & ml = K.ly[ml_idx];
                        const bool need_ik = (!has_eagle3 && ml.ik_qv != nullptr && K.ikc_q8[ml_idx] != nullptr);
                        const int n_kv = ml.wk.N + ml.wv.N + (need_ik ? ml.idx_k.N : 0);
                        k_nc_mtp_eh_norm_q8<true><<<N, 384, 0, K.st>>>(
                            (const uint16_t *) K.tok_embd.v, K.toks_d, K.b_mtph_ptrs_d,
                            ml.nextn_enorm, ml.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                        k_nc_ver_gemv_q8_rpb4<N, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_eh, K.as_eh, ml.eh_proj_qv, ml.eh_proj_qs, K.cur, 2 * D, D);
                        k_nc_mtp_norm1_q8_batch<<<N, 384, 0, K.st>>>(
                            K.cur, ml.attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
                        k_nc_ver_att_qkv_q8_rpb4<N><<<(n_kv + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, D,
                            nullptr, nullptr, nullptr, 0,
                            ml.wk_qv, ml.wk_qs, K.k_buf, ml.wk.N,
                            ml.wv_qv, ml.wv_qs, K.v_buf, ml.wv.N,
                            need_ik ? ml.ik_qv : nullptr, need_ik ? ml.ik_qs : nullptr, K.idx_k, need_ik ? ml.idx_k.N : 0);
                        if (need_ik)
                            k_nc_layernorm<<<N, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, N);
                        k_nc_batch_kv_store<<<N, 256, 0, K.st>>>(
                            K.k_buf, K.v_buf, need_ik ? K.idx_k : nullptr,
                            need_ik ? K.ikc[ml_idx] : nullptr,
                            K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx],
                            K.b_pos_d, K.b_ptab_ptrs_d, -1, c, TP);
                    }
                }
            }
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c]; const auto & l0 = K.ly[0];
                k_nc_ver_embd_hc0_q8<N><<<N, 384, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.toks_d, K.streams,
                    l0.hc_attn_read, l0.attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
            }
            int recr_i = 0;
            for (int il = 0; il < hp.n_layer; ++il) {
                if (il == 1 && engram.enabled) {
                    if constexpr (!BATCHED) {
                        if (!use_mbox_eng && hp.n_layer > 1) {
                            for (int c = 0; c < TP; ++c) {
                                on(c); auto & K = C[c];
                                hipGraph_t g0 = nullptr;
                                NC_CHECK(hipStreamEndCapture(K.st, &g0));
                                NC_CHECK(hipGraphInstantiate(SPARSE ? &K.ver_exec_sparse_l0[N] : &K.ver_exec_l0[N], g0, nullptr, nullptr, 0));
                                NC_CHECK(hipGraphDestroy(g0));
                                NC_CHECK(hipStreamBeginCapture(K.st, hipStreamCaptureModeRelaxed));
                            }
                        }
                    }
                    enqueue_engram_layer1_tp4_dec(N, ar_idx, true, (!C[0].ly[1].is_recr && SPARSE) || has_lora, has_lora, use_mbox_eng);
                }
                const bool is_recr = C[0].ly[il].is_recr;
                const size_t recr_off = (size_t) recr_i * (st_elems + ch_elems);
                if (is_recr) ++recr_i;
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c]; const auto & l = K.ly[il];
                    if (is_recr) {
                        const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                        if constexpr (N >= 6) {
                            k_nc_ver_gdp_in_q8_b32v2<N, 2><<<(n_raw + 15) / 16, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.w_qkvgab_qv, l.w_qkvgab_qs, D,
                                K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                                K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                        } else {
                            k_nc_ver_gdp_in_q8_rpb4<N><<<(n_raw + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.w_qkvgab_qv, l.w_qkvgab_qs, D,
                                K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                                K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                        }
                        if (l.lora_wq) l.lora_wq.apply_q8(K.aq_cur, K.as_cur, K.q_buf, K.lora_h, N, K.st);
                        if (l.lora_wk) l.lora_wk.apply_q8(K.aq_cur, K.as_cur, K.k_buf, K.lora_h, N, K.st);
                        if (l.lora_wv) l.lora_wv.apply_q8(K.aq_cur, K.as_cur, K.v_buf, K.lora_h, N, K.st);
                        if constexpr (BATCHED) {
                            k_nc_ver_gdp_conv_scan6<SEQ_T, true><<<dim3(h_ssm_loc, B), 512, 0, K.st>>>(
                                K.q_buf, K.k_buf, K.v_buf, K.g_buf, l.ssm_conv1d, nullptr,
                                l.ssm_dt_b, l.ssm_a, l.ssm_norm, K.ssm_g, K.ssm_b, nullptr,
                                (SEQ_T > 1) ? K.snap_ch[il] : nullptr, (SEQ_T > 1) ? K.snap_st[il] : nullptr,
                                K.aq_sh_mid, K.as_sh_mid, h_ssm_loc, hp.ssm_decay_min, hp.rms_eps,
                                K.b_recr_ptrs_d, recr_off, st_elems);
                        } else {
                            k_nc_ver_gdp_conv_scan6<N, false><<<h_ssm_loc, 512, 0, K.st>>>(
                                K.q_buf, K.k_buf, K.v_buf, K.g_buf, l.ssm_conv1d, K.conv_hist[il],
                                l.ssm_dt_b, l.ssm_a, l.ssm_norm, K.ssm_g, K.ssm_b, K.ssm_st[il],
                                K.snap_ch[il], K.snap_st[il], K.aq_sh_mid, K.as_sh_mid, h_ssm_loc, hp.ssm_decay_min, hp.rms_eps);
                        }
                        if constexpr (N >= 6) {
                            if (h_ssm_loc * 64 <= 512) {
                                k_nc_ver_smallk_lds_q8<N, 16, 1, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                                    K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, h_ssm_loc * 64, D, h_ssm_loc * 64, 0);
                            } else {
                                k_nc_ver_gemv_q8_k32_rpb8<N, false><<<(D + 7) / 8, 256, 0, K.st>>>(
                                    K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, h_ssm_loc * 64, D, h_ssm_loc * 64, 0);
                            }
                        } else {
                            k_nc_ver_gemv_q8_k32_rpb8<N, false><<<(D + 7) / 8, 256, 0, K.st>>>(
                                K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, h_ssm_loc * 64, D, h_ssm_loc * 64, 0);
                        }
                        if (l.lora_wo) l.lora_wo.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, N, K.st);
                    } else {
                        const int n_att = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N;
                        if constexpr (N >= 6) {
                            k_nc_ver_att_qkv_q8_b32v2<N, 2><<<(n_att + 15) / 16, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, D, l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                                l.wk_qv, l.wk_qs, K.k_buf, l.wk.N, l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                                l.ik_qv, l.ik_qs, K.idx_k, l.idx_k.N);
                        } else {
                            k_nc_ver_att_qkv_q8_rpb4<N><<<(n_att + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, D, l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                                l.wk_qv, l.wk_qs, K.k_buf, l.wk.N, l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                                l.ik_qv, l.ik_qs, K.idx_k, l.idx_k.N);
                        }
                        if (l.lora_wq) l.lora_wq.apply_q8(K.aq_cur, K.as_cur, K.q_buf, K.lora_h, N, K.st);
                        if (l.lora_wk) l.lora_wk.apply_q8(K.aq_cur, K.as_cur, K.k_buf, K.lora_h, N, K.st);
                        if (l.lora_wv) l.lora_wv.apply_q8(K.aq_cur, K.as_cur, K.v_buf, K.lora_h, N, K.st);
                        const uint32_t sp_seq0 = (uint32_t) (ar_idx + 1);
                        const uint32_t sp_seq1 = (uint32_t) (ar_idx + 2);
                        const int sl0 = (int) (sp_seq0 & 1u), sl1 = (int) (sp_seq1 & 1u);
                        const int top_k_loc = hp.idx_top_k / TP;
                        if constexpr (BATCHED) {
                            if constexpr (TP == 4) {
                                k_nc_sp_q_ag_dec<<<1, 256, 0, K.st>>>(
                                    K.q_buf, C[0].sp_q_dec, C[1].sp_q_dec, C[2].sp_q_dec, C[3].sp_q_dec,
                                    K.ar_flag[0][sl0], K.ar_flag[1][sl0], C[c ^ 1].ar_flag[0][sl0], C[c ^ 3].ar_flag[1][sl0],
                                    (const uint32_t *) (K.meta_d + 2), sp_seq0, c, N);
                            }
                            k_nc_layernorm<<<N, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, N);
                            k_nc_batch_kv_store<<<N, 256, 0, K.st>>>(
                                K.k_buf, K.v_buf, K.idx_k, K.ikc[il],
                                K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il],
                                K.b_pos_d, K.b_ptab_ptrs_d, 0, c, TP);
                        } else if (TP == 4 && cfg_ver_fuse && kv_sharded && h_att_loc == 4 && hp.head_dim == 256 && hp.idx_head_dim == 128) {
                            k_nc_ver_att_ag_kv_store<N><<<1 + N, 256, 0, K.st>>>(
                                K.q_buf, C[0].sp_q_dec, C[1].sp_q_dec, C[2].sp_q_dec, C[3].sp_q_dec,
                                K.ar_flag[0][sl0], K.ar_flag[1][sl0], C[c ^ 1].ar_flag[0][sl0], C[c ^ 3].ar_flag[1][sl0],
                                (const uint32_t *) (K.meta_d + 2), sp_seq0, c,
                                K.k_buf, K.v_buf, K.idx_k, l.idx_k_norm, l.idx_k_norm_b, hp.ln_eps,
                                K.ikc[il], K.ikc_q8[il], K.ikc_qs[il],
                                K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il],
                                K.meta_d + 1, K.ptab_d);
                        } else {
                            if constexpr (TP == 4) {
                                k_nc_sp_q_ag_dec<<<1, 256, 0, K.st>>>(
                                    K.q_buf, C[0].sp_q_dec, C[1].sp_q_dec, C[2].sp_q_dec, C[3].sp_q_dec,
                                    K.ar_flag[0][sl0], K.ar_flag[1][sl0], C[c ^ 1].ar_flag[0][sl0], C[c ^ 3].ar_flag[1][sl0],
                                    (const uint32_t *) (K.meta_d + 2), sp_seq0, c, N);
                            }
                            k_nc_layernorm<<<N, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, N);
                            k_nc_kv_store<<<N, 256, 0, K.st>>>(
                                K.k_buf, K.v_buf, K.idx_k, nullptr, nullptr, K.ikc[il], 0, K.meta_d + 1,
                                hp.head_dim, hp.idx_head_dim, N, K.ikc_q8[il], K.ikc_qs[il],
                                K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], c, TP, K.ptab_d);
                        }
                        if constexpr (SPARSE) {
                            const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                            k_nc_layernorm<<<N, 256, 0, K.st>>>(K.cur, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, N);
                            if (l.idx_q_b_qv) {
                                k_nc_quant_q8<<<dim3(((D / 32) + 7) / 8, N), 256, 0, K.st>>>(K.idx_tmp, K.aq_sh_mid, K.as_sh_mid, D, N);
                                if constexpr (N >= 6) {
                                    k_nc_ver_b32v2_q8<N, 2, false, false><<<(l.idx_q_b.N + 15) / 16, 256, 0, K.st>>>(
                                        K.aq_sh_mid, K.as_sh_mid, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, D, l.idx_q_b.N);
                                } else {
                                    k_nc_ver_gemv_q8_rpb4<N, false, false><<<(l.idx_q_b.N + 3) / 4, 256, 0, K.st>>>(
                                        K.aq_sh_mid, K.as_sh_mid, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, D, l.idx_q_b.N);
                                }
                            } else {
                                gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, N);
                            }
                            gemm(c, K.cur, l.idx_proj, K.idx_w, N, idx_scale);
                            uint32_t * g_buf = (uint32_t *) K.attn_out;
                            uint16_t * dsa_k16 = (uint16_t *) K.dsa_scores;
                            k_nc_dec_zero_u32<<<(N * 516 + 255) / 256, 256, 0, K.st>>>(g_buf, N * 516);
                            k_nc_ver_dsa_score<N><<<240, 256, 0, K.st>>>(
                                K.idx_q, K.idx_w, K.ikc_q8[il], K.ikc_qs[il], dsa_k16, g_buf, K.meta_d + 1, kv_cap, c, TP,
                                BATCHED ? nullptr : K.ptab_d, BATCHED ? K.b_pos_d : nullptr, BATCHED ? K.b_ptab_ptrs_d : nullptr);
                            k_nc_ver_dsa_find_cut<<<N, 256, 0, K.st>>>(g_buf, 0, top_k_loc);
                            k_nc_ver_dsa_topk_p2<<<dim3(60, N), 256, 0, K.st>>>(dsa_k16, K.dsa_sel, g_buf, K.meta_d + 1, kv_cap, top_k_loc, c, TP, BATCHED ? K.b_pos_d : nullptr);
                            k_nc_ver_dsa_find_cut<<<N, 256, 0, K.st>>>(g_buf, 1, top_k_loc);
                            k_nc_ver_dsa_topk_p3<<<dim3(60, N), 256, 0, K.st>>>(dsa_k16, K.dsa_sel, g_buf, K.meta_d + 1, kv_cap, top_k_loc, 0, c, TP, BATCHED ? K.b_pos_d : nullptr);
                            k_nc_ver_dsa_topk_p3_sort<<<dim3(1, N), 512, 0, K.st>>>(dsa_k16, K.dsa_sel, g_buf, K.meta_d + 1, kv_cap, top_k_loc, c, TP, BATCHED ? K.b_pos_d : nullptr);
                        }
                        k_nc_ver_mqa_splitk_part<<<dim3(16, NC_MQA_SPLITK, N), 256, 0, K.st>>>(
                            K.sp_q_dec, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], SPARSE ? K.dsa_sel : nullptr, K.attn_out, K.meta_d + 1, 16, top_k_loc, c, TP,
                            BATCHED ? nullptr : K.ptab_d, BATCHED ? K.b_pos_d : nullptr, BATCHED ? K.b_ptab_ptrs_d : nullptr);
                        if constexpr (TP == 4) {
                            k_nc_sp_splitk_red_oml_dec<<<dim3(16, N), 256, 0, K.st>>>(
                                K.attn_out, C[0].sp_oml_dec, C[1].sp_oml_dec, C[2].sp_oml_dec, C[3].sp_oml_dec, c, N);
                            k_nc_sp_mqa_merge_q8_dec<<<1, 256, 0, K.st>>>(
                                K.sp_oml_dec, K.aq_sh_mid, K.as_sh_mid,
                                K.ar_flag[0][sl1], K.ar_flag[1][sl1], C[c ^ 1].ar_flag[0][sl1], C[c ^ 3].ar_flag[1][sl1],
                                (const uint32_t *) (K.meta_d + 2), sp_seq1, N);
                        }
                        if constexpr (N >= 6) {
                            k_nc_ver_b32v2_q8<N, 2, false, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                                K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                        } else {
                            k_nc_ver_gemv_q8_rpb4<N, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                                K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                        }
                        if (l.lora_wo) l.lora_wo.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, N, K.st);
                    }
                }
                if (!is_recr) ar_idx += 2;
                const bool fuse_ver_mix_rtr = (cfg_ver_fuse && TP == 4 && qz_link == QZ_LINK_P2P &&
                                               C[0].ly[il].has_ffn && C[0].ly[il].is_moe && D <= 3072 &&
                                               ((hp.n_ff_exp[il] / TP) % 32) == 0 &&
                                               hp.n_expert <= 512 && hp.n_expert_used <= 16 &&
                                               !C[0].ly[il].lora_lat_dn && !C[0].ly[il].lora_sh_up &&
                                               C[0].ly[il].hc_ffn_read && C[0].ly[il].ffn_norm);
                if (!fuse_ver_mix_rtr)
                    ar_hc(il, false);
                if (!C[0].ly[il].has_ffn) continue;
                if (!C[0].ly[il].is_moe) {
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        if (l.lora_ffn_up) {
                            if constexpr (N >= 6) {
                                k_nc_ver_b32v2_q8<N, 2, false, false><<<(l.ffn_up.N + 15) / 16, 256, 0, K.st>>>(
                                    K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                            } else {
                                k_nc_ver_gemv_q8_rpb4<N, false, false><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                                    K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                            }
                            l.lora_ffn_up.apply_q8(K.aq_cur, K.as_cur, K.ffn_mid, K.lora_h, N, K.st);
                            k_nc_act_relu_sqr_clamp16<<<(N * l.ffn_up.N + 255) / 256, 256, 0, K.st>>>(K.ffn_mid, N * l.ffn_up.N);
                        } else {
                            if constexpr (N >= 6) {
                                k_nc_ver_b32v2_q8<N, 2, false, true><<<(l.ffn_up.N + 15) / 16, 256, 0, K.st>>>(
                                    K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                            } else {
                                k_nc_ver_gemv_q8_rpb4<N, false, true><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                                    K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                            }
                        }
                        k_nc_quant_q8<<<dim3(((l.ffn_up.N / 32) + 7) / 8, N), 256, 0, K.st>>>(K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, l.ffn_up.N, N);
                        if constexpr (N >= 6) {
                            k_nc_ver_b32v2_q8<N, 2, false, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                                K.aq_sh_mid, K.as_sh_mid, l.ffn_dn_qv, l.ffn_dn_qs, K.upd, l.ffn_down.K, D);
                        } else {
                            k_nc_ver_gemv_q8_rpb4<N, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                                K.aq_sh_mid, K.as_sh_mid, l.ffn_dn_qv, l.ffn_dn_qs, K.upd, l.ffn_down.K, D);
                        }
                        if (l.lora_ffn_dn) l.lora_ffn_dn.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, N, K.st);
                    }
                    ar_hc(il, true);
                } else {
                    const int fl = hp.n_ff_exp[il] / TP, dl = hp.moe_latent / TP;
                    if (fuse_ver_mix_rtr) {
                        const uint32_t mix_seq = (uint32_t) (++ar_idx);
                        const int mix_sl = (int) (mix_seq & 1u);
                        for (int c = 0; c < TP; ++c) {
                            on(c); auto & K = C[c]; const auto & l = K.ly[il];
                            if constexpr (N >= 6) {
                                k_nc_ver_ar_mix_rtr_lat_q8_b32v2<N, 2><<<N + (hp.n_expert + hp.moe_latent + 23) / 24, 384, 0, K.st>>>(
                                    K.upd, K.streams, l.hc_attn_mix, l.hc_attn_write,
                                    K.ar_in[0][mix_sl], K.ar_in[1][mix_sl], K.ar_flag[0][mix_sl], K.ar_flag[1][mix_sl],
                                    C[c ^ 1].ar_in[0][mix_sl], C[c ^ 1].ar_flag[0][mix_sl], C[c ^ 3].ar_in[1][mix_sl], C[c ^ 3].ar_flag[1][mix_sl],
                                    D, (const uint32_t *) (K.meta_d + 2), mix_seq,
                                    l.hc_ffn_read, l.ffn_norm, hp.rms_eps, K.aq_cur, K.as_cur,
                                    K.aq_sh, K.as_sh, l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs,
                                    K.router_lg, K.latent, hp.n_expert, hp.moe_latent);
                                k_nc_ver_shup_rtr_q8_b32v2<N, false, 2><<<N + (fl + 15) / 16, 256, 0, K.st>>>(
                                    K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                                    hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                                    K.aq_cur, K.as_cur, l.sh_up_qv, l.sh_up_qs, K.ffn_mid, D, fl);
                                k_nc_quant_q8<<<dim3(((fl / 32) + 7) / 8, N), 256, 0, K.st>>>(
                                    K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl, N);
                            } else {
                                k_nc_ver_ar_mix_rtr_lat_q8<N><<<N + (hp.n_expert + hp.moe_latent + 5) / 6, 384, 0, K.st>>>(
                                    K.upd, K.streams, l.hc_attn_mix, l.hc_attn_write,
                                    K.ar_in[0][mix_sl], K.ar_in[1][mix_sl], K.ar_flag[0][mix_sl], K.ar_flag[1][mix_sl],
                                    C[c ^ 1].ar_in[0][mix_sl], C[c ^ 1].ar_flag[0][mix_sl], C[c ^ 3].ar_in[1][mix_sl], C[c ^ 3].ar_flag[1][mix_sl],
                                    D, (const uint32_t *) (K.meta_d + 2), mix_seq,
                                    l.hc_ffn_read, l.ffn_norm, hp.rms_eps, K.aq_cur, K.as_cur,
                                    K.aq_sh, K.as_sh, l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs,
                                    K.router_lg, K.latent, hp.n_expert, hp.moe_latent);
                                k_nc_ver_shup_rtr_q8<N, false><<<N + (fl / 32), 256, 0, K.st>>>(
                                    K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                                    hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                                    K.aq_cur, K.as_cur, l.sh_up_qv, l.sh_up_qs, K.aq_sh_mid, K.as_sh_mid, D, fl);
                            }
                            k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, N), 256, 0, K.st>>>(
                                K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                                K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                            if (fl == 1024) {
                                k_nc_ver_moe_dn_mxfp4_v2<5, true><<<dim3((hp.moe_latent / 8) * 5, N), 256, 0, K.st>>>(
                                    K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                            } else {
                                k_nc_ver_moe_dn_mxfp4<true><<<dim3((hp.moe_latent / 8) * 5, N), 256, 0, K.st>>>(
                                    K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                            }
                        }
                    } else {
                        for (int c = 0; c < TP; ++c) {
                            on(c); auto & K = C[c]; const auto & l = K.ly[il];
                            k_nc_ver_moe_p1_q8_rpb4<N><<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                                K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                                l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                                K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                            if (l.lora_lat_dn) l.lora_lat_dn.apply_q8(K.aq_sh, K.as_sh, K.latent, K.lora_h, N, K.st);
                            if (l.lora_sh_up)  l.lora_sh_up.apply_q8(K.aq_cur, K.as_cur, K.ffn_mid, K.lora_h, N, K.st);
                            k_nc_ver_moe_router_quant<<<N, 256, 0, K.st>>>(
                                K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                                hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                                K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl);
                            k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, N), 256, 0, K.st>>>(
                                K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                                K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                            k_nc_ver_moe_dn_mxfp4<false><<<dim3((hp.moe_latent / 8) * 5, N), 256, 0, K.st>>>(
                                K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                        }
                    }
                    const uint32_t seq_off = (uint32_t) (++ar_idx);
                    const int sl = (int) (seq_off & 1u);
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        if (fuse_ver_mix_rtr) {
                            if constexpr (N >= 6) {
                                k_nc_ver_ar_r_shexp_dn_b32v2<N, 5, 2><<<N + (D + 15) / 16, 256, 0, K.st>>>(
                                    K.routed, l.ffn_routed_norm,
                                    K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                                    hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                                    K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                            } else {
                                k_nc_ver_ar_r_shexp_dn<N, false, 5><<<N + D / 4, 256, 0, K.st>>>(
                                    K.routed, l.ffn_routed_norm,
                                    K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                                    hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                                    K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                            }
                        } else {
                            if constexpr (N >= 6) {
                                k_nc_ver_ar_r_shexp_dn_b32v2<N, 1, 2><<<N + (D + 15) / 16, 256, 0, K.st>>>(
                                    K.routed, l.ffn_routed_norm,
                                    K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                                    hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                                    K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                            } else {
                                k_nc_ver_ar_r_shexp_dn<N, false, 1><<<N + D / 4, 256, 0, K.st>>>(
                                    K.routed, l.ffn_routed_norm,
                                    K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                                    hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                                    K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                            }
                        }
                        if constexpr (N >= 6) {
                            if (dl <= 256) {
                                k_nc_ver_smallk_lds_q8<N, 8, 1, true><<<(D + 31) / 32, 256, 0, K.st>>>(
                                    K.aq, K.as, l.lat_up_qv, l.lat_up_qs, K.upd, dl, D, hp.moe_latent, c * dl);
                            } else {
                                k_nc_ver_gemv_q8_k32_rpb8<N, true><<<(D + 7) / 8, 256, 0, K.st>>>(
                                    K.aq, K.as, l.lat_up_qv, l.lat_up_qs, K.upd, dl, D, hp.moe_latent, c * dl);
                            }
                        } else {
                            k_nc_ver_gemv_q8_k32_rpb8<N, true><<<(D + 7) / 8, 256, 0, K.st>>>(
                                K.aq, K.as, l.lat_up_qv, l.lat_up_qs, K.upd, dl, D, hp.moe_latent, c * dl);
                        }
                        if (l.lora_sh_dn)  l.lora_sh_dn.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, N, K.st);
                        if (l.lora_lat_up) l.lora_lat_up.apply_q8(K.aq, K.as, K.upd, K.lora_h, N, K.st, hp.moe_latent, c * dl);
                    }
                    ar_hc(il, true);
                }
            }
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
                const int n_blk = (N >= 6) ? ((valid + 127) / 128) : ((valid + 31) / 32);
                if constexpr (N >= 6) {
                    k_nc_ver_lm_head_q8_k8r2<N, 2, 2><<<n_blk, 256, 0, K.st>>>(
                        K.aq_cur, K.as_cur, K.out_qv, K.out_qs, K.logits, (int32_t *) (K.logits + N * n_blk), D, valid, c * nvl, n_blk);
                } else {
                    k_nc_ver_lm_head_q8_preq_argmax<N><<<n_blk, 256, 0, K.st>>>(
                        K.aq_cur, K.as_cur, K.out_qv, K.out_qs, K.logits, (int32_t *) (K.logits + N * n_blk), D, valid, c * nvl, n_blk);
                }
                if constexpr (!BATCHED && TP == 4) {
                    if (use_ver_p2p_am) {
                        k_nc_ver_p2p_argmax<N><<<N, 256, 0, K.st>>>(
                            K.logits, (const int32_t *) (K.logits + N * n_blk), n_blk,
                            K.am_in[0], K.am_in[1], K.am_flag[0], K.am_flag[1],
                            C[c ^ 1].am_in[0], C[c ^ 1].am_flag[0],
                            C[c ^ 3].am_in[1], C[c ^ 3].am_flag[1],
                            K.meta_d, (c == 0) ? K.ver_out_d : nullptr);
                        hipGraph_t g = nullptr;
                        NC_CHECK(hipStreamEndCapture(K.st, &g));
                        hipGraphExec_t * dst_exec = SPARSE ? &K.ver_exec_sparse[N] : &K.ver_exec[N];
                        NC_CHECK(hipGraphInstantiate(dst_exec, g, nullptr, nullptr, 0));
                        NC_CHECK(hipGraphDestroy(g));
                        continue;
                    }
                }
                k_nc_ver_argmax_reduce<N><<<N, 256, 0, K.st>>>(
                    K.logits, (const int32_t *) (K.logits + N * n_blk), n_blk, K.argmax_v, K.argmax_i);
                NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, (size_t) N * sizeof(float), hipMemcpyDeviceToHost, K.st));
                NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, (size_t) N * sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(K.st, &g));
                hipGraphExec_t * dst_exec = BATCHED ? (SPARSE ? &K.batch_exec_sparse[B][SEQ_T] : &K.batch_exec[B][SEQ_T])
                                                    : (SPARSE ? &K.ver_exec_sparse[N]          : &K.ver_exec[N]);
                NC_CHECK(hipGraphInstantiate(dst_exec, g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
        }
        invalidate_dec_meta();
        const uint32_t base = ar_seq; ar_seq = base + 256u;
        const uint32_t vseq = use_ver_p2p_am ? (++ver_am_seq) : 0u;
        const uint32_t mbox_seq = use_mbox_eng ? (++eng_mbox_seq) : 0u;
        const bool split_ver_l0 = (!BATCHED && !use_mbox_eng && engram.enabled && (SPARSE ? C[0].ver_exec_sparse_l0[N] : C[0].ver_exec_l0[N]) != nullptr);
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            if constexpr (BATCHED) {
                for (int s = 0; s < B; ++s) {
                    const int sl = slots[s];
                    K.b_recr_ptrs_h[s] = K.b_recr_slab[sl];
                    if constexpr (SEQ_T == 1) K.b_mtph_ptrs_h[s] = K.b_mtp_h[sl];
                    for (int ti = 0; ti < SEQ_T; ++ti) {
                        const int r = s * SEQ_T + ti;
                        if (!chained_toks) K.toks_h[r] = toks[r];
                        K.b_pos_h[r] = pos[s] + ti;
                        K.b_ptab_ptrs_h[r] = K.b_ptab_d[sl];
                    }
                }
                int32_t * mh = K.next_meta_h();
                mh[0] = chained_toks ? 0 : toks[0]; mh[1] = pos[0]; mh[2] = (int32_t) base;
                if (chained_toks) {
                    NC_CHECK(hipMemcpyAsync(K.toks_d, K.b_draft_toks_d, (size_t) N * sizeof(int32_t), hipMemcpyDeviceToDevice, K.st));
                } else {
                    NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, (size_t) N * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                }
                NC_CHECK(hipMemcpyAsync(K.b_pos_d, K.b_pos_h, (size_t) N * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                NC_CHECK(hipMemcpyAsync(K.b_recr_ptrs_d, K.b_recr_ptrs_h, (size_t) B * sizeof(float *), hipMemcpyHostToDevice, K.st));
                if constexpr (SEQ_T == 1) {
                    NC_CHECK(hipMemcpyAsync(K.b_mtph_ptrs_d, K.b_mtph_ptrs_h, (size_t) B * sizeof(float *), hipMemcpyHostToDevice, K.st));
                }
                NC_CHECK(hipMemcpyAsync(K.b_ptab_ptrs_d, K.b_ptab_ptrs_h, (size_t) N * sizeof(int32_t *), hipMemcpyHostToDevice, K.st));
                mh[3] = 0; mh[4] = 0; mh[5] = (int32_t) mbox_seq;
                NC_CHECK(hipMemcpyAsync(K.meta_d, mh, 6 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            } else {
                int32_t * mh = K.next_meta_h();
                if (!chained_toks) {
                    for (int t = 0; t < N; ++t) K.toks_h[t] = toks[t];
                    mh[0] = toks[0];
                    NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, (size_t) N * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                } else {
                    mh[0] = 0;
                }
                mh[1] = p0; mh[2] = (int32_t) base;
                mh[3] = 0; mh[4] = (int32_t) vseq; mh[5] = (int32_t) mbox_seq;
                NC_CHECK(hipMemcpyAsync(K.meta_d, mh, 6 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            }
            if (split_ver_l0) {
                NC_CHECK(hipGraphLaunch(SPARSE ? K.ver_exec_sparse_l0[N] : K.ver_exec_l0[N], K.st));
            } else {
                hipGraphExec_t exec = BATCHED ? (SPARSE ? K.batch_exec_sparse[B][SEQ_T] : K.batch_exec[B][SEQ_T])
                                              : (SPARSE ? K.ver_exec_sparse[N]          : K.ver_exec[N]);
                NC_CHECK(hipGraphLaunch(exec, K.st));
            }
        }
        if constexpr (!BATCHED) meta_p0_cur = p0;
        if (use_mbox_eng) {
            if (on_eng_mbox) {
                on_eng_mbox(eng_dec_mbox_h + 64);
                __atomic_store_n((uint32_t *) eng_dec_mbox_h, mbox_seq, __ATOMIC_RELEASE);
                if (on_eng_spec) on_eng_spec();
            } else {
                if (deferred_mtp_aseq != 0 && last_eng_tok != nullptr) {
                    bool got_m = false;
                    if (cfg_spin_sync_on()) {
                        const uint32_t * seq_p = (const uint32_t *) (C[0].mtp_out_h + 1);
                        for (int sp = 0; sp < 2000000; ++sp) {
                            if (__atomic_load_n(seq_p, __ATOMIC_ACQUIRE) >= deferred_mtp_aseq) { got_m = true; break; }
                            host_cpu_pause();
                        }
                    }
                    if (!got_m) {
                        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
                    }
                    *last_eng_tok = (int32_t) C[0].mtp_out_h[0].x;
                }
                if (last_eng_tok != nullptr) {
                    engram.prepare_tokens(last_eng_tok, last_eng_pos, 1, eng_dec_mbox_h + 64 + (size_t) (N - 1) * NC_ENG_PKT_BYTES);
                } else if (toks != nullptr) {
                    engram.prepare_tokens(toks, p0, N, eng_dec_mbox_h + 64);
                }
                __atomic_store_n((uint32_t *) eng_dec_mbox_h, mbox_seq, __ATOMIC_RELEASE);
                engram.speculate_next_willneed(last_eng_tok ? last_eng_pos : (p0 + N - 1));
            }
        } else if (split_ver_l0) {
            // Overlap final draft token (or full unchained batch) Engram prep + single-copy H2D with GPU Verify Layer 0!
            if (last_eng_tok != nullptr) {
                engram.prepare_tokens(last_eng_tok, last_eng_pos, 1, eng_pkt_slot(0) + (size_t) (N - 1) * NC_ENG_PKT_BYTES);
                upload_engram_h2d(N, 0);
            } else if (toks != nullptr) {
                engram.prepare_tokens(toks, p0, N, eng_pkt_slot(0));
                upload_engram_h2d(N, 0);
            }
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                NC_CHECK(hipGraphLaunch(SPARSE ? K.ver_exec_sparse[N] : K.ver_exec[N], K.st));
            }
        }
        if (use_ver_p2p_am) {
            bool got_all = false;
            if (cfg_spin_sync_on()) {
                for (int sp = 0; sp < 4000000; ++sp) {
                    bool ok = true;
                    for (int s = 0; s < N; ++s) {
                        const uint64_t pk = __atomic_load_n(C[0].ver_out_h + s, __ATOMIC_ACQUIRE);
                        if ((uint32_t) (pk >> 32) < vseq) { ok = false; break; }
                        pred_out[s] = (int32_t) (uint32_t) pk;
                    }
                    if (ok) { got_all = true; break; }
                    host_cpu_pause();
                }
            }
            if (!got_all) {
                for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
                for (int s = 0; s < N; ++s) {
                    const uint64_t pk = __atomic_load_n(C[0].ver_out_h + s, __ATOMIC_ACQUIRE);
                    pred_out[s] = (int32_t) (uint32_t) pk;
                }
            }
            return;
        }
        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        for (int s = 0; s < N; ++s) pred_out[s] = reduce_tp_argmax(s);
    }

    void run_batch_graph(const int32_t * toks, const int32_t * pos, const int * slots, int B, int32_t * pred_out, bool sync_mtp,
                         const std::function<void(uint8_t *)> & on_eng_mbox = {},
                         const std::function<void()> & on_eng_spec = {}) {
        if constexpr (TP == 4) {
            bool sparse = false;
            for (int s = 0; s < B; ++s) if (pos[s] >= hp.idx_top_k) sparse = true;
            if (sparse) {
                if (B == 2)      run_multi_tok_graph_t<2, true, true, 1>(toks, 0, pos, slots, pred_out, false, sync_mtp, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 3) run_multi_tok_graph_t<3, true, true, 1>(toks, 0, pos, slots, pred_out, false, sync_mtp, nullptr, 0, on_eng_mbox, on_eng_spec);
                else             run_multi_tok_graph_t<4, true, true, 1>(toks, 0, pos, slots, pred_out, false, sync_mtp, nullptr, 0, on_eng_mbox, on_eng_spec);
            } else {
                if (B == 2)      run_multi_tok_graph_t<2, false, true, 1>(toks, 0, pos, slots, pred_out, false, sync_mtp, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 3) run_multi_tok_graph_t<3, false, true, 1>(toks, 0, pos, slots, pred_out, false, sync_mtp, nullptr, 0, on_eng_mbox, on_eng_spec);
                else             run_multi_tok_graph_t<4, false, true, 1>(toks, 0, pos, slots, pred_out, false, sync_mtp, nullptr, 0, on_eng_mbox, on_eng_spec);
            }
        } else {
            (void) toks; (void) pos; (void) slots; (void) B; (void) pred_out; (void) sync_mtp; (void) on_eng_mbox; (void) on_eng_spec;
        }
    }

    template <int B, bool PTR_ARR>
    void ensure_batch_eagle3_graph() {
        constexpr int step_slot = PTR_ARR ? 0 : 1;
        if (C[0].batch_mtp_exec[B][step_slot]) return;
        const int D = hp.n_embd, il = hp.n_layer;
        const int fl = hp.n_ff_exp[il] / TP, dl = hp.moe_latent / TP;
        const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
        const size_t lat_s_off = lat_q_off >> 5;
        const int top_k_loc = hp.idx_top_k / TP;
        const int d_vocab = mtp_draft_vocab();
        const bool fuse_moe = (D <= 3072 && (fl % 32) == 0 && hp.n_expert <= 512 && hp.n_expert_used <= 16);
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c]; const auto & l = K.ly[il];
            NC_CHECK(hipStreamBeginCapture(K.st, hipStreamCaptureModeRelaxed));
            k_nc_mtp_eh_norm_q8<PTR_ARR><<<B, 384, 0, K.st>>>(
                (const uint16_t *) K.tok_embd.v, K.toks_d,
                PTR_ARR ? (const void *) K.b_mtph_ptrs_d : (const void *) K.mtp_h,
                l.nextn_enorm, l.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
            k_nc_ver_gemv_q8_rpb4<B, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                K.aq_eh, K.as_eh, l.eh_proj_qv, l.eh_proj_qs, K.mtp_x, 2 * D, D);
            k_nc_mtp_norm2_q8<<<B, 384, 0, K.st>>>(
                K.mtp_x, l.attn_norm, K.aq_cur, K.as_cur, l.ffn_pre_exp_norm, K.aq_sh, K.as_sh, D, hp.rms_eps);
            const int n_att = l.wq.N + l.wk.N + l.wv.N;
            k_nc_ver_att_qkv_q8_rpb4<B><<<(n_att + 3) / 4, 256, 0, K.st>>>(
                K.aq_cur, K.as_cur, D,
                l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                l.wk_qv, l.wk_qs, K.k_buf, l.wk.N,
                l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                nullptr, nullptr, nullptr, 0);
            k_nc_sp_q_ag_dec<<<1, 256, 0, K.st>>>(
                K.q_buf, C[0].sp_q_dec, C[1].sp_q_dec, C[2].sp_q_dec, C[3].sp_q_dec,
                K.ar_flag[0][1], K.ar_flag[1][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_flag[1][1],
                (const uint32_t *) (K.meta_d + 2), 1u, c, B);
            k_nc_batch_kv_store<<<B, 256, 0, K.st>>>(
                K.k_buf, K.v_buf, nullptr, nullptr,
                K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il],
                K.b_pos_d, K.b_ptab_ptrs_d, 0, c, TP);
            const int e3_win = eagle3_draft_win();
            const int e3_wloc = (has_eagle3 && e3_win > 0) ? (e3_win / TP) : 0;
            const int e3_sloc = (e3_wloc > 0) ? (128 / TP) : 0;
            k_nc_ver_mqa_splitk_part<<<dim3(16, NC_MQA_SPLITK, B), 256, 0, K.st>>>(
                K.sp_q_dec, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], nullptr,
                K.attn_out, K.meta_d + 1, 16, top_k_loc, c, TP, nullptr, K.b_pos_d, K.b_ptab_ptrs_d, e3_wloc, e3_sloc);
            k_nc_sp_splitk_red_oml_dec<<<dim3(16, B), 256, 0, K.st>>>(
                K.attn_out, C[0].sp_oml_dec, C[1].sp_oml_dec, C[2].sp_oml_dec, C[3].sp_oml_dec, c, B);
            k_nc_sp_mqa_merge_q8_dec<<<1, 256, 0, K.st>>>(
                K.sp_oml_dec, K.aq_sh_mid, K.as_sh_mid,
                K.ar_flag[0][0], K.ar_flag[1][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_flag[1][0],
                (const uint32_t *) (K.meta_d + 2), 2u, B);
            k_nc_ver_gemv_q8_rpb4<B, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
            k_nc_mtp_p2p_ar_add_norm_q8<false><<<B, 384, 0, K.st>>>(
                K.upd, K.mtp_x, K.mtp_x, l.ffn_norm, K.aq_cur, K.as_cur,
                K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                D, (const uint32_t *) (K.meta_d + 2), 3u, hp.rms_eps);
            if (fuse_moe) {
                k_nc_ver_moe_p1_q8_rpb4<B><<<(hp.n_expert + hp.moe_latent + 3) / 4, 256, 0, K.st>>>(
                    K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                    l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                    K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, 0);
                k_nc_ver_shup_rtr_q8<B, false><<<B + (fl / 32), 256, 0, K.st>>>(
                    K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                    hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale,
                    hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                    K.aq_cur, K.as_cur, l.sh_up_qv, l.sh_up_qs, K.aq_sh_mid, K.as_sh_mid, D, fl);
                k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, B), 256, 0, K.st>>>(
                    K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                    K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                k_nc_ver_moe_dn_mxfp4<true><<<dim3((hp.moe_latent / 8) * 5, B), 256, 0, K.st>>>(
                    K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                if (l.sh_dn_q4v) {
                    k_nc_ver_ar_r_shexp_dn<B, true, 5><<<B + (D + 7) / 8, 256, 0, K.st>>>(
                        K.routed, l.ffn_routed_norm,
                        K.ar_in[0][0], K.ar_in[1][0], K.ar_flag[0][0], K.ar_flag[1][0],
                        C[c ^ 1].ar_in[0][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_in[1][0], C[c ^ 3].ar_flag[1][0],
                        hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), 4u, K.aq, K.as,
                        K.aq_sh_mid, K.as_sh_mid, l.sh_dn_q4v, l.sh_dn_q4s, K.upd, fl, D);
                } else {
                    k_nc_ver_ar_r_shexp_dn<B, false, 5><<<B + D / 4, 256, 0, K.st>>>(
                        K.routed, l.ffn_routed_norm,
                        K.ar_in[0][0], K.ar_in[1][0], K.ar_flag[0][0], K.ar_flag[1][0],
                        C[c ^ 1].ar_in[0][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_in[1][0], C[c ^ 3].ar_flag[1][0],
                        hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), 4u, K.aq, K.as,
                        K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                }
            } else {
                k_nc_ver_moe_p1_q8_rpb4<B><<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                    K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                    l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                    K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                k_nc_ver_moe_router_quant<<<B, 256, 0, K.st>>>(
                    K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                    hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale,
                    hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                    K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl);
                k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, B), 256, 0, K.st>>>(
                    K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                    K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                k_nc_ver_moe_dn_mxfp4<false><<<dim3((hp.moe_latent / 8) * 5, B), 256, 0, K.st>>>(
                    K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                if (l.sh_dn_q4v) {
                    k_nc_ver_ar_r_shexp_dn<B, true, 1><<<B + (D + 7) / 8, 256, 0, K.st>>>(
                        K.routed, l.ffn_routed_norm,
                        K.ar_in[0][0], K.ar_in[1][0], K.ar_flag[0][0], K.ar_flag[1][0],
                        C[c ^ 1].ar_in[0][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_in[1][0], C[c ^ 3].ar_flag[1][0],
                        hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), 4u, K.aq, K.as,
                        K.aq_sh_mid, K.as_sh_mid, l.sh_dn_q4v, l.sh_dn_q4s, K.upd, fl, D);
                } else {
                    k_nc_ver_ar_r_shexp_dn<B, false, 1><<<B + D / 4, 256, 0, K.st>>>(
                        K.routed, l.ffn_routed_norm,
                        K.ar_in[0][0], K.ar_in[1][0], K.ar_flag[0][0], K.ar_flag[1][0],
                        C[c ^ 1].ar_in[0][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_in[1][0], C[c ^ 3].ar_flag[1][0],
                        hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), 4u, K.aq, K.as,
                        K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                }
            }
            k_nc_ver_gemv_q8_k32_rpb8<B, true><<<(D + 7) / 8, 256, 0, K.st>>>(
                K.aq, K.as, l.lat_up_qv, l.lat_up_qs, K.upd, dl, D, hp.moe_latent, c * dl);
            k_nc_mtp_p2p_ar_add_norm_q8<true><<<B, 384, 0, K.st>>>(
                K.upd, K.mtp_x, K.mtp_h, l.nextn_shared_head_norm, K.aq_cur, K.as_cur,
                K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                D, (const uint32_t *) (K.meta_d + 2), 5u, hp.rms_eps);
            const int valid = std::min(nvl, std::max(0, d_vocab - c * nvl));
            const int n_blk = (valid + 31) / 32;
            if (n_blk > 0) {
                k_nc_ver_lm_head_q8_preq_argmax<B><<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs, K.logits, (int32_t *) (K.logits + B * n_blk), D, valid, c * nvl, n_blk);
            }
            k_nc_ver_argmax_reduce<B><<<B, 256, 0, K.st>>>(
                K.logits, (const int32_t *) (K.logits + B * n_blk), n_blk, K.argmax_v, K.argmax_i);
            k_nc_batch_p2p_argmax<B><<<1, 64, 0, K.st>>>(
                K.argmax_v, K.argmax_i,
                K.am_in[0], K.am_in[1], K.am_flag[0], K.am_flag[1],
                C[c ^ 1].am_in[0], C[c ^ 1].am_flag[0],
                C[c ^ 3].am_in[1], C[c ^ 3].am_flag[1],
                K.meta_d, K.toks_d, K.b_draft_toks_d, K.b_pos_d);
            hipGraph_t g = nullptr;
            NC_CHECK(hipStreamEndCapture(K.st, &g));
            NC_CHECK(hipGraphInstantiate(&K.batch_mtp_exec[B][step_slot], g, nullptr, nullptr, 0));
            NC_CHECK(hipGraphDestroy(g));
        }
    }

    void run_batch_eagle3_draft(const int * slots, const int32_t * pos, int32_t * draft, int B, int T, bool sync_host = true) {
        if constexpr (TP == 4) {
            if (T <= 1) return;
            if (B == 2)      { ensure_batch_eagle3_graph<2, true>(); if (T > 2) ensure_batch_eagle3_graph<2, false>(); }
            else if (B == 3) { ensure_batch_eagle3_graph<3, true>(); if (T > 2) ensure_batch_eagle3_graph<3, false>(); }
            else             { ensure_batch_eagle3_graph<4, true>(); if (T > 2) ensure_batch_eagle3_graph<4, false>(); }
            invalidate_dec_meta();
            const uint32_t base = ar_seq; ar_seq = base + (uint32_t) (T - 1) * 8u;
            const uint32_t aseq = am_seq + 1u; am_seq += (uint32_t) (T - 1);
            const int N = B * T;
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c]; auto * dh = K.b_draft_h;
                for (int s = 0; s < B; ++s) {
                    const int sl = slots[s];
                    dh->in_toks[s] = draft[s * T + 0];
                    dh->draft_toks[s * T + 0] = draft[s * T + 0];
                    dh->pos[s] = pos[s] - 1;
                    dh->ptab_ptrs[s] = K.b_ptab_d[sl];
                    dh->mtph_ptrs[s] = K.b_mtp_h[sl];
                }
                dh->meta[0] = draft[0];
                dh->meta[1] = pos[0] - 1;
                dh->meta[2] = (int32_t) base;
                dh->meta[3] = 1; // d_out = 1
                dh->meta[4] = (int32_t) aseq;
                dh->meta[5] = T;
                NC_CHECK(hipMemcpyAsync(K.toks_d, dh->in_toks, (size_t) B * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                NC_CHECK(hipMemcpyAsync(K.b_draft_toks_d, dh->draft_toks, (size_t) N * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                NC_CHECK(hipMemcpyAsync(K.b_pos_d, dh->pos, (size_t) B * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                NC_CHECK(hipMemcpyAsync(K.b_ptab_ptrs_d, dh->ptab_ptrs, (size_t) B * sizeof(int32_t *), hipMemcpyHostToDevice, K.st));
                NC_CHECK(hipMemcpyAsync(K.b_mtph_ptrs_d, dh->mtph_ptrs, (size_t) B * sizeof(float *), hipMemcpyHostToDevice, K.st));
                NC_CHECK(hipMemcpyAsync(K.meta_d, dh->meta, 6 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                NC_CHECK(hipGraphLaunch(K.batch_mtp_exec[B][0], K.st));
                for (int d = 1; d < T - 1; ++d) {
                    NC_CHECK(hipGraphLaunch(K.batch_mtp_exec[B][1], K.st));
                }
                if (c == 0) {
                    NC_CHECK(hipMemcpyAsync(K.b_draft_toks_h, K.b_draft_toks_d, (size_t) N * sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
                }
            }
            if (sync_host) {
                on(0);
                NC_CHECK(hipStreamSynchronize(C[0].st));
                memcpy(draft, C[0].b_draft_toks_h, (size_t) N * sizeof(int32_t));
            }
        } else {
            (void) slots; (void) pos; (void) draft; (void) B; (void) T; (void) sync_host;
        }
    }

    void sync_batch_eagle3_draft(int32_t * draft, int B, int T) {
        if constexpr (TP == 4) {
            if (T <= 1) return;
            on(0);
            NC_CHECK(hipStreamSynchronize(C[0].st));
            memcpy(draft, C[0].b_draft_toks_h, (size_t) (B * T) * sizeof(int32_t));
        } else {
            (void) draft; (void) B; (void) T;
        }
    }

    void run_batch_verify_graph(int32_t * toks, const int32_t * pos, const int * slots, int B, int T, int32_t * pred_out, bool chained_toks = false,
                                const std::function<void(uint8_t *)> & on_eng_mbox = {},
                                const std::function<void()> & on_eng_spec = {}) {
        if constexpr (TP == 4) {
            bool sparse = false;
            for (int s = 0; s < B; ++s) if (pos[s] + T > hp.idx_top_k) sparse = true;
            if (sparse) {
                if (B == 2 && T == 2)      run_multi_tok_graph_t<4,  true, true, 2>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 2 && T == 3) run_multi_tok_graph_t<6,  true, true, 3>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 3 && T == 2) run_multi_tok_graph_t<6,  true, true, 2>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 4 && T == 2) run_multi_tok_graph_t<8,  true, true, 2>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 2 && T == 4) run_multi_tok_graph_t<8,  true, true, 4>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 4 && T == 3) run_multi_tok_graph_t<12, true, true, 3>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else                       run_multi_tok_graph_t<12, true, true, 4>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
            } else {
                if (B == 2 && T == 2)      run_multi_tok_graph_t<4,  false, true, 2>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 2 && T == 3) run_multi_tok_graph_t<6,  false, true, 3>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 3 && T == 2) run_multi_tok_graph_t<6,  false, true, 2>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 4 && T == 2) run_multi_tok_graph_t<8,  false, true, 2>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 2 && T == 4) run_multi_tok_graph_t<8,  false, true, 4>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else if (B == 4 && T == 3) run_multi_tok_graph_t<12, false, true, 3>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
                else                       run_multi_tok_graph_t<12, false, true, 4>(toks, 0, pos, slots, pred_out, chained_toks, true, nullptr, 0, on_eng_mbox, on_eng_spec);
            }
            if (chained_toks) {
                memcpy(toks, C[0].b_draft_toks_h, (size_t) (B * T) * sizeof(int32_t));
            }
        } else {
            (void) toks; (void) pos; (void) slots; (void) B; (void) T; (void) pred_out; (void) chained_toks; (void) on_eng_mbox; (void) on_eng_spec;
        }
    }

    template <int MF>
    void enqueue_batch_commit_fill_t(int c, int off) {
        auto & K = C[c];
        const int D = hp.n_embd, ml_idx = hp.n_layer;
        const auto & ml = K.ly[ml_idx];
        const bool need_ik = (!has_eagle3 && ml.ik_qv != nullptr && K.ikc_q8[ml_idx] != nullptr);
        const int n_kv = ml.wk.N + ml.wv.N + (need_ik ? ml.idx_k.N : 0);
        auto * cm = K.b_commit_d;
        k_nc_mtp_eh_norm_q8<true><<<MF, 384, 0, K.st>>>(
            (const uint16_t *) K.tok_embd.v, cm->toks + off, cm->mtph_ptrs + off,
            ml.nextn_enorm, ml.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
        k_nc_ver_gemv_q8_rpb4<MF, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
            K.aq_eh, K.as_eh, ml.eh_proj_qv, ml.eh_proj_qs, K.cur, 2 * D, D);
        k_nc_mtp_norm1_q8_batch<<<MF, 384, 0, K.st>>>(
            K.cur, ml.attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
        k_nc_ver_att_qkv_q8_rpb4<MF><<<(n_kv + 3) / 4, 256, 0, K.st>>>(
            K.aq_cur, K.as_cur, D,
            nullptr, nullptr, nullptr, 0,
            ml.wk_qv, ml.wk_qs, K.k_buf, ml.wk.N,
            ml.wv_qv, ml.wv_qs, K.v_buf, ml.wv.N,
            need_ik ? ml.ik_qv : nullptr, need_ik ? ml.ik_qs : nullptr, K.idx_k, need_ik ? ml.idx_k.N : 0);
        if (need_ik)
            k_nc_layernorm<<<MF, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, MF);
        k_nc_batch_kv_store<<<MF, 256, 0, K.st>>>(
            K.k_buf, K.v_buf, need_ik ? K.idx_k : nullptr,
            need_ik ? K.ikc[ml_idx] : nullptr,
            K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx],
            cm->pos + off, cm->ptab_ptrs + off, 0, c, TP);
    }

    template <int MF>
    void ensure_batch_fill_graph() {
        if (C[0].batch_fill_exec[MF]) return;
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            NC_CHECK(hipStreamBeginCapture(K.st, hipStreamCaptureModeRelaxed));
            enqueue_batch_commit_fill_t<MF>(c, 0);
            hipGraph_t g = nullptr;
            NC_CHECK(hipStreamEndCapture(K.st, &g));
            NC_CHECK(hipGraphInstantiate(&K.batch_fill_exec[MF], g, nullptr, nullptr, 0));
            NC_CHECK(hipGraphDestroy(g));
        }
    }

    void batch_mtp_commit(const int * slots, const int32_t * pos, const int32_t * draft,
                          const int32_t * k_last, int B, int T) {
        if constexpr (TP == 4) {
            const int D = hp.n_embd;
            const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);
            const int st_f4 = (h_ssm_loc * 128 * 64) >> 2;
            const int ch_f4 = (3 * conv_c) >> 2;
            bool need_restore = false;
            int M_fill = 0;
            for (int s = 0; s < B; ++s) {
                if (k_last[s] + 1 < T) need_restore = true;
                M_fill += k_last[s];
            }
            if (M_fill > 0) {
                const int m0 = std::min(8, M_fill);
                if (m0 == 1)      ensure_batch_fill_graph<1>();
                else if (m0 == 2) ensure_batch_fill_graph<2>();
                else if (m0 == 3) ensure_batch_fill_graph<3>();
                else if (m0 == 4) ensure_batch_fill_graph<4>();
                else if (m0 == 5) ensure_batch_fill_graph<5>();
                else if (m0 == 6) ensure_batch_fill_graph<6>();
                else if (m0 == 7) ensure_batch_fill_graph<7>();
                else              ensure_batch_fill_graph<8>();
            }
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                auto * ch = K.b_commit_h;
                auto * cd = K.b_commit_d;
                for (int s = 0; s < B; ++s) {
                    const int sl = slots[s];
                    ch->recr_ptrs[s]     = K.b_recr_slab[sl];
                    ch->snap_slot[s]     = (k_last[s] + 1 < T) ? (s * (T - 1) + k_last[s]) : -1;
                    ch->dst_mtph_ptrs[s] = K.b_mtp_h[sl];
                    ch->k_last[s]        = k_last[s];
                }
                int idx = 0;
                if (M_fill > 0) {
                    for (int s = 0; s < B; ++s) {
                        for (int j = 0; j < k_last[s]; ++j) {
                            ch->toks[idx]      = draft[s * T + j + 1];
                            ch->mtph_ptrs[idx] = K.mtp_h + (size_t) (s * T + j) * D;
                            ch->pos[idx]       = pos[s] + j;
                            ch->ptab_ptrs[idx] = K.b_ptab_d[slots[s]];
                            ++idx;
                        }
                    }
                }
                NC_CHECK(hipMemcpyAsync(cd, ch, sizeof(nc_card::nc_batch_commit_meta), hipMemcpyHostToDevice, K.st));
                if (need_restore && K.n_recr_layers > 0) {
                    k_nc_batch_gdp_restore_snap<<<dim3(K.n_recr_layers * 8, B), 256, 0, K.st>>>(
                        cd->recr_ptrs, K.snap_st_ptrs_d, K.snap_ch_ptrs_d, cd->snap_slot,
                        K.n_recr_layers, st_f4, ch_f4);
                }
                if (M_fill > 0) {
                    const int m0 = std::min(8, M_fill);
                    NC_CHECK(hipGraphLaunch(K.batch_fill_exec[m0], K.st));
                    for (int off = 8; off < M_fill; off += 4) {
                        const int ch_m = std::min(4, M_fill - off);
                        if (ch_m == 1)      enqueue_batch_commit_fill_t<1>(c, off);
                        else if (ch_m == 2) enqueue_batch_commit_fill_t<2>(c, off);
                        else if (ch_m == 3) enqueue_batch_commit_fill_t<3>(c, off);
                        else                enqueue_batch_commit_fill_t<4>(c, off);
                    }
                }
                k_nc_batch_commit_mtp_h<<<B, 256, 0, K.st>>>(
                    K.mtp_h, cd->dst_mtph_ptrs, cd->k_last, T, D);
            }
        } else {
            (void) slots; (void) pos; (void) draft; (void) k_last; (void) B; (void) T;
        }
    }

    void reset() {
        cancel_engram_prefetch();
        invalidate_dec_meta();
        pos_cur = 0;
        engram.reset();
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            if (K.recr_slab && K.recr_slab_bytes > 0)
                NC_CHECK(hipMemsetAsync(K.recr_slab, 0, K.recr_slab_bytes, K.st));
            NC_CHECK(hipStreamSynchronize(K.st));
        }
    }

    // Single-transfer async H2D upload of unified Engram packets [off .. off+len) to all TP cards (4 calls instead of 8!).
    void upload_engram_h2d_range(int off, int len, int slot = 0) {
        if (!engram.enabled || len <= 0) return;
        const size_t byte_off = (size_t) off * NC_ENG_PKT_BYTES;
        const size_t bytes    = (size_t) len * NC_ENG_PKT_BYTES;
        const uint8_t * src   = eng_pkt_slot(slot) + byte_off;
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipMemcpyAsync(C[c].eng_pkt_d + byte_off, src, bytes, hipMemcpyHostToDevice, C[c].st));
        }
    }

    void upload_engram_h2d(int m, int slot = 0) {
        upload_engram_h2d_range(0, m, slot);
    }

    // Upload host-prepared unified Engram packets [m, 6544B] to all TP cards.
    void upload_engram_tokens(const int32_t * toks, int p0, int m, const int32_t * irow = nullptr) {
        if (!engram.enabled || m <= 0) return;
        engram.prepare_tokens(toks, p0, m, eng_pkt_slot(0), irow);
        upload_engram_h2d(m, 0);
    }

    // TP4-sharded Layer-1 Engram GEMV (1/4 HBM2 weight read/card, 0 spills, dead-token skip) + 2-hop P2P AG + fused Gate/HC/Q8!
    void enqueue_engram_layer1_tp4_dec(int len, int & ar_idx, bool use_q8, bool need_cur_f32, bool need_sh_f32, bool from_mbox = false) {
        if (!engram.enabled || len <= 0) return;
        const int D = hp.n_embd;
        const bool sm2 = engram.smask2_only();
        const int kv_rows = sm2 ? (2 * D) : NC_ENG_KV_ROWS;
        const bool do_sharded = (TP == 4 && qz_link == QZ_LINK_P2P && len <= NC_VER_MAX_N && (kv_rows % 16) == 0 && C[0].eng_kv_ag != nullptr);
        const uint32_t seq_off = do_sharded ? (uint32_t) (++ar_idx) : 0u;
        const int sl = (int) (seq_off & 1u);
        const int rows_loc = do_sharded ? (kv_rows / 4) : kv_rows;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            const auto & l = K.ly[1];
            const int row_off = do_sharded ? (c * rows_loc) : 0;
            const int8_t * w_qv = K.eng_kv_qv + (size_t) row_off * NC_ENG_ROW_DIM;
            const __half * w_qs = K.eng_kv_qs + (size_t) row_off * (NC_ENG_ROW_DIM >> 5);
            float * kv_buf = do_sharded ? K.eng_kv_ag : K.eng_kv_out;

            if (from_mbox && K.eng_dec_mbox_d != nullptr) {
                k_nc_engram_wait_unpack_q8<<<len, 256, 0, K.st>>>(
                    K.eng_dec_mbox_d, K.meta_d + 5, K.eng_pkt_d, K.eng_aq, K.eng_as, len);
            } else {
                k_nc_engram_unpack_q8_raw<<<len, 256, 0, K.st>>>(K.eng_pkt_d, K.eng_aq, K.eng_as, len);
            }
            const bool q8_on = use_q8 && (K.out_qv != nullptr);
            if constexpr (TP == 4) {
                if (len == 1 && do_sharded) {
                    k_nc_engram_gemv_q8_rpb4_batch<1><<<(rows_loc + 3) / 4, 256, 0, K.st>>>(
                        K.eng_pkt_d, K.eng_aq, K.eng_as, w_qv, w_qs, kv_buf, NC_ENG_ROW_DIM, rows_loc, kv_rows, row_off);
                    k_nc_engram_ag_gate_hc_q8_m1<<<1, 256, 0, K.st>>>(
                        K.eng_kv_ag, C[c ^ 1].eng_kv_ag, C[c ^ 3].eng_kv_ag,
                        K.ar_flag[0][sl], K.ar_flag[1][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_flag[1][sl],
                        (const uint32_t *) (K.meta_d + 2), seq_off, c, rows_loc,
                        K.streams, K.eng_gate, K.eng_pkt_d,
                        engram.alpha, engram.tau, engram.smask[0], engram.smask[1], engram.smask[2],
                        hp.rms_eps, D, sm2,
                        l.hc_attn_read, l.attn_norm, need_cur_f32 ? K.cur : nullptr,
                        q8_on ? K.aq_cur : nullptr, q8_on ? K.as_cur : nullptr,
                        l.hc_moe_read, l.ffn_pre_exp_norm, (l.hc_moe_read && need_sh_f32) ? K.shortcut : nullptr,
                        (l.hc_moe_read && q8_on) ? K.aq_sh : nullptr, (l.hc_moe_read && q8_on) ? K.as_sh : nullptr);
                    continue;
                }
            }
            auto launch_nt = [&](auto nt_tag) {
                constexpr int NT = decltype(nt_tag)::value;
                k_nc_engram_gemv_q8_rpb4_batch<NT><<<(rows_loc + 3) / 4, 256, 0, K.st>>>(
                    K.eng_pkt_d, K.eng_aq, K.eng_as, w_qv, w_qs, kv_buf, NC_ENG_ROW_DIM, rows_loc, kv_rows, row_off);
                if constexpr (TP == 4) {
                    if (do_sharded) {
                        k_nc_engram_p2p_ag_tp4<NT><<<1, 256, 0, K.st>>>(
                            K.eng_pkt_d, K.eng_kv_ag, C[c ^ 1].eng_kv_ag, C[c ^ 3].eng_kv_ag,
                            K.ar_flag[0][sl], K.ar_flag[1][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_flag[1][sl],
                            (const uint32_t *) (K.meta_d + 2), seq_off, c, rows_loc);
                    }
                }
            };
            if      (len == 1) launch_nt(std::integral_constant<int, 1>{});
            else if (len == 2) launch_nt(std::integral_constant<int, 2>{});
            else if (len == 3) launch_nt(std::integral_constant<int, 3>{});
            else if (len == 4) launch_nt(std::integral_constant<int, 4>{});
            else if (len == 5) launch_nt(std::integral_constant<int, 5>{});
            else if (len == 6) launch_nt(std::integral_constant<int, 6>{});
            else if (len == 8) launch_nt(std::integral_constant<int, 8>{});
            else               launch_nt(std::integral_constant<int, 12>{});

            k_nc_engram_gate_hc_q8<<<len, 256, 0, K.st>>>(
                K.streams, kv_buf, K.eng_gate, K.eng_pkt_d,
                engram.alpha, engram.tau, engram.smask[0], engram.smask[1], engram.smask[2],
                hp.rms_eps, D, len, sm2,
                l.hc_attn_read, l.attn_norm, need_cur_f32 ? K.cur : nullptr,
                q8_on ? K.aq_cur : nullptr, q8_on ? K.as_cur : nullptr,
                l.hc_moe_read, l.ffn_pre_exp_norm, (l.hc_moe_read && need_sh_f32) ? K.shortcut : nullptr,
                (l.hc_moe_read && q8_on) ? K.aq_sh : nullptr, (l.hc_moe_read && q8_on) ? K.as_sh : nullptr);
        }
    }

    // Inject Layer-1 Engram residual into K.streams[off..off+len-1] on card c (Prefill / non-graph path).
    void enqueue_engram_layer1(int c, int off, int len) {
        if (!engram.enabled || len <= 0) return;
        auto & K = C[c];
        const int D = hp.n_embd;
        const bool sm2 = engram.smask2_only();
        const int kv_rows = sm2 ? (2 * D) : NC_ENG_KV_ROWS;
        const int8_t * w_qv = K.eng_kv_qv;
        const __half * w_qs = K.eng_kv_qs;
        for (int s0 = 0; s0 < len; s0 += 2048) {
            const int n = std::min(2048, len - s0);
            const int goff = off + s0;
            const uint8_t * pkt_mb = K.eng_pkt_d + (size_t) goff * NC_ENG_PKT_BYTES;
            k_nc_engram_unpack_q8_raw<<<n, 256, 0, K.st>>>(pkt_mb, K.eng_aq, K.eng_as, n);
            if (n == 1) {
                k_nc_engram_gemv_q8_rpb4_batch<1><<<(kv_rows + 3) / 4, 256, 0, K.st>>>(
                    pkt_mb, K.eng_aq, K.eng_as, w_qv, w_qs, K.eng_kv_out, NC_ENG_ROW_DIM, kv_rows, kv_rows, 0);
            } else if (n == 2) {
                k_nc_engram_gemv_q8_rpb4_batch<2><<<(kv_rows + 3) / 4, 256, 0, K.st>>>(
                    pkt_mb, K.eng_aq, K.eng_as, w_qv, w_qs, K.eng_kv_out, NC_ENG_ROW_DIM, kv_rows, kv_rows, 0);
            } else if (n == 3) {
                k_nc_engram_gemv_q8_rpb4_batch<3><<<(kv_rows + 3) / 4, 256, 0, K.st>>>(
                    pkt_mb, K.eng_aq, K.eng_as, w_qv, w_qs, K.eng_kv_out, NC_ENG_ROW_DIM, kv_rows, kv_rows, 0);
            } else if (n == 4) {
                k_nc_engram_gemv_q8_rpb4_batch<4><<<(kv_rows + 3) / 4, 256, 0, K.st>>>(
                    pkt_mb, K.eng_aq, K.eng_as, w_qv, w_qs, K.eng_kv_out, NC_ENG_ROW_DIM, kv_rows, kv_rows, 0);
            } else if (n == 5) {
                k_nc_engram_gemv_q8_rpb4_batch<5><<<(kv_rows + 3) / 4, 256, 0, K.st>>>(
                    pkt_mb, K.eng_aq, K.eng_as, w_qv, w_qs, K.eng_kv_out, NC_ENG_ROW_DIM, kv_rows, kv_rows, 0);
            } else if (n == 6) {
                k_nc_engram_gemv_q8_rpb4_batch<6><<<(kv_rows + 3) / 4, 256, 0, K.st>>>(
                    pkt_mb, K.eng_aq, K.eng_as, w_qv, w_qs, K.eng_kv_out, NC_ENG_ROW_DIM, kv_rows, kv_rows, 0);
            } else {
                const dim3 grid((kv_rows + 127) / 128, (n + 63) / 64);
                k_nc_pf_gemm_q8_g32<<<grid, 256, 0, K.st>>>(
                    K.eng_aq, K.eng_as, n, w_qv, w_qs, kv_rows, NC_ENG_ROW_DIM, K.eng_kv_out);
            }
            k_nc_engram_gate_apply<<<n, 256, 0, K.st>>>(
                K.streams + (size_t) goff * 3 * D, K.eng_kv_out, K.eng_gate, pkt_mb,
                engram.alpha, engram.tau, engram.smask[0], engram.smask[1], engram.smask[2],
                hp.rms_eps, D, n, sm2);
        }
    }

    // 38.1-TOPS pure INT8->INT32 gfx906 W8A8 prefill GEMM (0 float/scale ops in K-loop!)
    template <typename OUT_T = float, bool RELU_SQR = false, bool ACC = false>
    void gemm_w8a8_pf(int c, const float * A, const int8_t * r8, const float * rs, OUT_T * dst,
                      int m, int K_dim, int N_dim, bool reuse_a = false,
                      const int8_t * Aq = nullptr, const float * As = nullptr) {
        auto & K = C[c];
        const int8_t * aq = Aq ? Aq : K.pf_Ag;
        const float  * as = As ? As : K.pf_sag;
        if (!reuse_a && !Aq) k_nc_quant_row_i8<false><<<m, 256, 0, K.st>>>(A, K.pf_Ag, K.pf_sag, K_dim);
        if (N_dim <= 1024) {
            const dim3 grid((N_dim + 63) / 64, (m + 127) / 128);
            k_nc_pf_gemm_w8a8<64, OUT_T, RELU_SQR, ACC><<<grid, 256, 0, K.st>>>(aq, as, m, r8, rs, N_dim, K_dim, dst);
        } else {
            const dim3 grid((N_dim + 127) / 128, (m + 127) / 128);
            k_nc_pf_gemm_w8a8<128, OUT_T, RELU_SQR, ACC><<<grid, 256, 0, K.st>>>(aq, as, m, r8, rs, N_dim, K_dim, dst);
        }
    }

    // 0-extra-VRAM 22.8-TOPS Q8_0 (per-32) gfx906 prefill GEMM (fallback when QZ_NC_W8A8=0)
    template <bool ACC = false>
    void gemm_q8_g32_pf(int c, const float * A, const int8_t * qv, const __half * qs, float * dst,
                        int m, int K_dim, int N_dim, bool reuse_a = false) {
        auto & K = C[c];
        if (!reuse_a) {
            const int nblk = K_dim >> 5;
            k_nc_quant_q8<<<dim3((nblk + 7) / 8, m), 256, 0, K.st>>>(A, K.pf_Ag, K.pf_sag, K_dim, m);
        }
        const dim3 grid((N_dim + 127) / 128, (m + 63) / 64);
        k_nc_pf_gemm_q8_g32<ACC><<<grid, 256, 0, K.st>>>(K.pf_Ag, K.pf_sag, m, qv, qs, N_dim, K_dim, dst);
    }

    template <bool ACC = false, bool ACT = false>
    void gemm(int c, const float * A, const nc_w & W, float * dst, int m, float scale = 1.0f, bool reuse_a = false) {
        auto & K = C[c];
        if (W.type == GGML_TYPE_Q8_0) {
            if (m >= 16 && !ACT && scale == 1.0f && (W.K & 63) == 0 && (W.N & 3) == 0) {
                gemm_q8_g32_pf<ACC>(c, A, (const int8_t *) W.v, (const __half *) W.s, dst, m, W.K, W.N, reuse_a);
            } else if (m == 1 && !ACT && scale == 1.0f && (W.K & 31) == 0) {
                if (!reuse_a) {
                    const int nblk = W.K >> 5;
                    k_nc_quant_q8<<<(nblk + 7) / 8, 256, 0, K.st>>>(A, K.pf_Ag, K.pf_sag, W.K, 1);
                }
                k_nc_ver_gemv_q8_rpb4<1, ACC, false><<<(W.N + 3) / 4, 256, 0, K.st>>>(
                    K.pf_Ag, K.pf_sag, (const int8_t *) W.v, (const __half *) W.s, dst, W.K, W.N);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_q8<ACC, ACT><<<grid, 256, 0, K.st>>>(
                    A, (const int8_t *) W.v, (const __half *) W.s, dst, W.K, W.N, m, scale);
            }
        } else if (W.type == GGML_TYPE_F16) {
            if (m >= 16 && !ACT && K.rb) {
                if (!reuse_a) {
                    const int n_a = m * W.K;
                    k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(A, (__half *) K.a_bf16, n_a);
                }
                if ((size_t) m * W.N <= (size_t) M_MAX * 4864) {
                    const __half ah = __float2half(scale), bh = __float2half(0.0f);
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    W.N, m, W.K, &ah,
                                    W.v, rocblas_datatype_f16_r, W.K,
                                    K.a_bf16, rocblas_datatype_f16_r, W.K,
                                    &bh,
                                    K.c_f16, rocblas_datatype_f16_r, W.N,
                                    K.c_f16, rocblas_datatype_f16_r, W.N,
                                    rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                    const int n_c = m * W.N;
                    k_nc_f16_to_f32<ACC><<<((n_c >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, dst, n_c);
                } else {
                    const float alpha = scale, beta = ACC ? 1.0f : 0.0f;
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    W.N, m, W.K, &alpha,
                                    W.v, rocblas_datatype_f16_r, W.K,
                                    K.a_bf16, rocblas_datatype_f16_r, W.K,
                                    &beta,
                                    dst, rocblas_datatype_f32_r, W.N,
                                    dst, rocblas_datatype_f32_r, W.N,
                                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }
            } else if (W.K <= 512) {
                const dim3 grid((W.N + 7) / 8, m);
                k_nc_gemv_w16<__half, 32, ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const __half *) W.v, dst, W.K, W.N, m, scale);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_w16<__half, 64, ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const __half *) W.v, dst, W.K, W.N, m, scale);
            }
        } else if (W.type == GGML_TYPE_BF16) {
            if (m >= 8 && !ACT) {
                const dim3 grid((W.N + 31) / 32, (m + 31) / 32);
                k_nc_gemm_tiled<uint16_t, ACC><<<grid, dim3(16, 16), 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            } else if (W.K <= 512) {
                const dim3 grid((W.N + 7) / 8, m);
                k_nc_gemv_w16<uint16_t, 32, ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_w16<uint16_t, 64, ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            }
        } else if (W.type == GGML_TYPE_F32) {
            if (m >= 8 && !ACT) {
                const dim3 grid((W.N + 31) / 32, (m + 31) / 32);
                k_nc_gemm_tiled<float, ACC><<<grid, dim3(16, 16), 0, K.st>>>(A, (const float *) W.v, dst, W.K, W.N, m, scale);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_f32<ACC><<<grid, 256, 0, K.st>>>(A, (const float *) W.v, dst, W.K, W.N, m, scale);
            }
        } else {
            fprintf(stderr, "nemochonk: unsupported dense weight dtype %s\n", qz_type_name(W.type));
            throw nc_error{};
        }
    }

    // All-reduce sum across TP cards: zero-host-sync 2-hop P2P kernel for both decode & prefill!
    void all_reduce(float * buf[TP], float * tmp[TP], int n, int * graph_ar_idx = nullptr, bool use_ar_stream = false) {
        if constexpr (TP == 4) {
            if (qz_link == QZ_LINK_P2P && (n & 7) == 0 && n <= M_MAX * hp.n_embd) {
                const uint32_t seq_off = graph_ar_idx ? (uint32_t) (++(*graph_ar_idx)) : (++ar_seq);
                const int sl = (int) (seq_off & 1u);
                if (n <= hp.n_embd) {
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const uint32_t * base_d = graph_ar_idx ? (const uint32_t *) (C[c].meta_d + 2) : nullptr;
                        k_nc_p2p_allreduce_tp4<<<1, 256, 0, st>>>(
                            buf[c], C[c].ar_in[0][sl], C[c].ar_in[1][sl],
                            C[c].ar_flag[0][sl], C[c].ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                            C[c ^ 2].ar_in[1][sl], C[c ^ 2].ar_flag[1][sl],
                            n, base_d, seq_off);
                    }
                } else if ((n & 127) == 0 && n >= 16 * hp.n_embd) {
                    // Hardware SDMA 4-hop Q4_0 Reduce-Scatter + All-Gather using fastest links c^1 (6.6 GB/s) & c^3 (5.0 GB/s)!
                    // Parity half my_h = (c&1)^((c>>1)&1) pairs {0,1}&{2,3} on c^1, then {0,3}&{1,2} on c^3!
                    const int s4 = (int) (seq_off & 3u);
                    const int q = n >> 2;
                    const int h_n = n >> 1;
                    const size_t q_bytes = (size_t) (q >> 1) + (size_t) (q >> 5) * sizeof(__half);
                    const size_t h_bytes = (size_t) (h_n >> 1) + (size_t) (h_n >> 5) * sizeof(__half);
                    const int gb_h = ((h_n >> 5) + 7) / 8;
                    const int gb_q = ((q >> 5) + 7) / 8;
                    // Hop 1 (RS along c^1): send peer's half (0.50 N)
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int peer_h = ((c & 1) ^ ((c >> 1) & 1)) ^ 1;
                        k_nc_q4_pack<<<gb_h, 256, 0, st>>>(buf[c] + (size_t) peer_h * h_n, C[c].sdma_out, h_n);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[0][s4], C[c].sdma_out, h_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[0][s4], st));
                    }
                    // Hop 2 (RS along c^3): fused add into my_h + pack peer's quarter (0.25 N) in ONE kernel!
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int my_h = (c & 1) ^ ((c >> 1) & 1);
                        const int pack_hi = (((c >> 1) & 1) ^ 1);
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 1].ev_ar[0][s4], 0));
                        k_nc_q4_add_pack_quarter<<<gb_h, 256, 0, st>>>(
                            buf[c] + (size_t) my_h * h_n, C[c].sdma_in[0][s4], C[c].sdma_out, h_n, pack_hi);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 3].sdma_in[1][s4], C[c].sdma_out, q_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[1][s4], st));
                    }
                    // Hop 3 (AG along c^3): add+repack my complete quarter (0.25 N) -> c^3
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int my_h = (c & 1) ^ ((c >> 1) & 1);
                        const int my_q = my_h * 2 + ((c >> 1) & 1);
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 3].ev_ar[1][s4], 0));
                        k_nc_q4_add_repack<<<gb_q, 256, 0, st>>>(buf[c] + (size_t) my_q * q, C[c].sdma_in[1][s4], C[c].sdma_out, q);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 3].sdma_in[2][s4], C[c].sdma_out, q_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[2][s4], st));
                    }
                    // Hop 4 (AG along c^1): send my_q (already packed in sdma_out!) & peer_q (already packed in sdma_in[2]!) directly -> 0 repack!
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int my_h = (c & 1) ^ ((c >> 1) & 1);
                        const int my_hi = (c >> 1) & 1;
                        const int peer_q = my_h * 2 + (my_hi ^ 1);
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 3].ev_ar[2][s4], 0));
                        const size_t my_off   = my_hi ? q_bytes : 0;
                        const size_t peer_off = my_hi ? 0 : q_bytes;
                        NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[3][s4] + my_off,   C[c].sdma_out,        q_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[3][s4] + peer_off, C[c].sdma_in[2][s4],  q_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[3][s4], st));
                        k_nc_q4_unpack<<<gb_q, 256, 0, st>>>(buf[c] + (size_t) peer_q * q, C[c].sdma_in[2][s4], q);
                    }
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        const int peer_h = ((c & 1) ^ ((c >> 1) & 1)) ^ 1;
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 1].ev_ar[3][s4], 0));
                        k_nc_q4_unpack<<<gb_q, 256, 0, st>>>(buf[c] + (size_t) (peer_h * 2 + 0) * q, C[c].sdma_in[3][s4],           q);
                        k_nc_q4_unpack<<<gb_q, 256, 0, st>>>(buf[c] + (size_t) (peer_h * 2 + 1) * q, C[c].sdma_in[3][s4] + q_bytes, q);
                    }
                } else if ((n & 31) == 0) {
                    // Hardware SDMA 2-hop Q4_0 All-Reduce (10-12 GB/s full 256B PCIe Gen3 TLPs, zero host sync!)
                    const int s4 = (int) (seq_off & 3u);
                    const size_t q4_bytes = (size_t) (n >> 1) + (size_t) (n >> 5) * sizeof(__half);
                    const int nblk = n >> 5;
                    const int gb = (nblk + 7) / 8;
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        k_nc_q4_pack<<<gb, 256, 0, st>>>(buf[c], C[c].sdma_out, n);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[0][s4], C[c].sdma_out, q4_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[0][s4], st));
                    }
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 1].ev_ar[0][s4], 0));
                        k_nc_q4_add_repack<<<gb, 256, 0, st>>>(buf[c], C[c].sdma_in[0][s4], C[c].sdma_out, n);
                        NC_CHECK(hipMemcpyAsync(C[c ^ 2].sdma_in[1][s4], C[c].sdma_out, q4_bytes, hipMemcpyDeviceToDevice, st));
                        NC_CHECK(hipEventRecord(C[c].ev_ar[1][s4], st));
                    }
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        NC_CHECK(hipStreamWaitEvent(st, C[c ^ 2].ev_ar[1][s4], 0));
                        k_nc_q4_add<<<gb, 256, 0, st>>>(buf[c], C[c].sdma_in[1][s4], n);
                    }
                }
                return;
            }
        }
        if constexpr (TP == 2) {
            if (qz_link == QZ_LINK_P2P && (n & 31) == 0 && n <= M_MAX * hp.n_embd) {
                const uint32_t seq_off = graph_ar_idx ? (uint32_t) (++(*graph_ar_idx)) : (++ar_seq);
                const int s4 = (int) (seq_off & 3u);
                const size_t q4_bytes = (size_t) (n >> 1) + (size_t) (n >> 5) * sizeof(__half);
                const int gb = ((n >> 5) + 7) / 8;
                for (int c = 0; c < 2; ++c) {
                    on(c);
                    hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                    k_nc_q4_pack<<<gb, 256, 0, st>>>(buf[c], C[c].sdma_out, n);
                    NC_CHECK(hipMemcpyAsync(C[c ^ 1].sdma_in[0][s4], C[c].sdma_out, q4_bytes, hipMemcpyDeviceToDevice, st));
                    NC_CHECK(hipEventRecord(C[c].ev_ar[0][s4], st));
                }
                for (int c = 0; c < 2; ++c) {
                    on(c);
                    hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                    NC_CHECK(hipStreamWaitEvent(st, C[c ^ 1].ev_ar[0][s4], 0));
                    k_nc_q4_add<<<gb, 256, 0, st>>>(buf[c], C[c].sdma_in[0][s4], n);
                }
                return;
            }
        }
        const size_t bytes = (size_t) n * sizeof(float);
        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        // Sum all cards into card 0, then broadcast to cards 1..TP-1
        on(0);
        for (int c = 1; c < TP; ++c) {
            NC_CHECK(hipMemcpyPeerAsync(tmp[0], C[0].dev, buf[c], C[c].dev, bytes, C[0].st));
            k_nc_add_inplace<<<(n + 255) / 256, 256, 0, C[0].st>>>(buf[0], tmp[0], n);
        }
        NC_CHECK(hipStreamSynchronize(C[0].st));
        for (int c = 1; c < TP; ++c) {
            on(c);
            NC_CHECK(hipMemcpyPeerAsync(buf[c], C[c].dev, buf[0], C[0].dev, bytes, C[c].st));
        }
        for (int c = 1; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
    }

    // Fused TP4 fast c^1/c^3 BF16 P2P All-Reduce + 3-stream HC write + fused next HC read(s) & RMSNorm + Q8 quant
    void all_reduce_hc_write(int il, bool is_ffn, int & ar_idx, bool write_f32 = false) {
        if constexpr (TP == 4) {
            const uint32_t seq_off = (uint32_t) (++ar_idx);
            const int sl = (int) (seq_off & 1u);
            const bool has_ffn = C[0].ly[il].has_ffn;
            const bool to_ffn = (!is_ffn && has_ffn);
            const bool to_next_layer = (!to_ffn && (il + 1 < hp.n_layer));
            const bool to_head = (!to_ffn && (il + 1 == hp.n_layer));
            for (int c = 0; c < 4; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                const float * nw0_hc = nullptr, * nw0_rms = nullptr; float * out0 = nullptr;
                const float * nw1_hc = nullptr, * nw1_rms = nullptr; float * out1 = nullptr;
                if (to_ffn) {
                    nw0_hc = l.hc_ffn_read; nw0_rms = l.ffn_norm; out0 = write_f32 ? K.cur : nullptr;
                } else if (to_next_layer && !(il + 1 == 1 && engram.enabled)) {
                    const auto & ln = K.ly[il + 1];
                    nw0_hc = ln.hc_attn_read; nw0_rms = ln.attn_norm; out0 = write_f32 ? K.cur : nullptr;
                    if (ln.hc_moe_read) {
                        nw1_hc = ln.hc_moe_read; nw1_rms = ln.ffn_pre_exp_norm; out1 = write_f32 ? K.shortcut : nullptr;
                    }
                } else if (to_head) {
                    nw0_hc = K.hc_head_read; nw0_rms = K.output_norm; out0 = write_f32 ? K.cur : nullptr;
                }
                k_nc_ver_p2p_ar_hc_write<1><<<1, 384, 0, K.st>>>(
                    K.upd, K.streams,
                    is_ffn ? l.hc_ffn_mix : l.hc_attn_mix,
                    is_ffn ? l.hc_ffn_write : l.hc_attn_write,
                    K.ar_in[0][sl], K.ar_in[1][sl],
                    K.ar_flag[0][sl], K.ar_flag[1][sl],
                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                    C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                    hp.n_embd, (const uint32_t *) (K.meta_d + 2), seq_off,
                    nw0_hc, nw0_rms, nw1_hc, nw1_rms,
                    hp.rms_eps, K.aq_cur, K.as_cur, K.aq_sh, K.as_sh,
                    nullptr, out0, out1);
            }
        }
    }

    // Enqueue one full m=1 Single-Stream Zero-Spill Q8/MXFP4 Decode Step into C[0..TP-1].st (captured into HIP Graph).
    void enqueue_dense_decode_step(bool sparse = false, int il_begin = 0, int il_end = -1, int * ar_idx_io = nullptr,
                                   bool from_mbox = false, bool p2p_am = false, int moe_splits = 2) {
        const int D = hp.n_embd;
        const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
        const size_t lat_s_off = lat_q_off >> 5;
        const int l_end = (il_end < 0) ? hp.n_layer : il_end;
        int ar_idx = ar_idx_io ? *ar_idx_io : 0;
        if (il_begin == 0) {
            const bool fuse_l0_emb = (!C[0].ly[0].hc_moe_read && !(sparse && !C[0].ly[0].is_recr) && !has_lora);
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                if (fuse_l0_emb) {
                    k_nc_dec_embd_hc0_q8<<<1, 256, 0, K.st>>>(
                        (const uint16_t *) K.tok_embd.v, K.meta_d, K.streams,
                        K.ly[0].hc_attn_read, K.ly[0].attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
                } else {
                    k_nc_embd_init_bf16<<<1, 256, 0, K.st>>>((const uint16_t *) K.tok_embd.v, K.meta_d, K.streams, D, 1);
                    enqueue_hc_read_q8(c, 0, 1);
                }
            }
        }
        for (int il = il_begin; il < l_end; ++il) {
            if (il == 1 && engram.enabled) {
                enqueue_engram_layer1_tp4_dec(1, ar_idx, true, (!C[0].ly[1].is_recr && sparse) || has_lora, has_lora, from_mbox);
            }
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                if (l.is_recr) {
                    const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                    if (l.w_qkvgab_q4v) {
                        k_nc_dec_gdp_in_q4_rpb8<<<(n_raw + 7) / 8, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.w_qkvgab_q4v, l.w_qkvgab_q4s, D,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                    } else {
                        k_nc_dec_gdp_in_q8_rpb4<<<(n_raw + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.w_qkvgab_qv, l.w_qkvgab_qs, D,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                    }
                    if (l.lora_wq) l.lora_wq.apply_q8(K.aq_cur, K.as_cur, K.q_buf, K.lora_h, 1, K.st);
                    if (l.lora_wk) l.lora_wk.apply_q8(K.aq_cur, K.as_cur, K.k_buf, K.lora_h, 1, K.st);
                    if (l.lora_wv) l.lora_wv.apply_q8(K.aq_cur, K.as_cur, K.v_buf, K.lora_h, 1, K.st);
                    k_nc_ver_gdp_conv_scan6<1, false><<<h_ssm_loc, 512, 0, K.st>>>(
                        K.q_buf, K.k_buf, K.v_buf, K.g_buf, l.ssm_conv1d, K.conv_hist[il],
                        l.ssm_dt_b, l.ssm_a, l.ssm_norm, K.ssm_g, K.ssm_b, K.ssm_st[il],
                        nullptr, nullptr, K.aq_sh_mid, K.as_sh_mid, h_ssm_loc, hp.ssm_decay_min, hp.rms_eps);
                    if (l.wo_q4v) {
                        if (h_ssm_loc * 64 <= 512) {
                            k_nc_dec_gemv_q4_k4l<<<(D + 15) / 16, 64, 0, K.st>>>(
                                K.aq_sh_mid, K.as_sh_mid, l.wo_q4v, l.wo_q4s, K.upd, h_ssm_loc * 64, D);
                        } else {
                            k_nc_dec_gemv_q4_rpb8<false><<<(D + 7) / 8, 256, 0, K.st>>>(
                                K.aq_sh_mid, K.as_sh_mid, l.wo_q4v, l.wo_q4s, K.upd, h_ssm_loc * 64, D);
                        }
                    } else {
                        k_nc_ver_gemv_q8_k32_rpb8<1, false><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, h_ssm_loc * 64, D);
                    }
                    if (l.lora_wo) l.lora_wo.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, 1, K.st);
                } else {
                    const int n_att = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N;
                    const int32_t * sp_p0_qkv = (TP == 4 && kv_sharded && !l.lora_wk && !l.lora_wv) ? (K.meta_d + 1) : nullptr;
                    k_nc_ver_att_qkv_q8_rpb4<1><<<(n_att + 3) / 4, 256, 0, K.st>>>(
                        K.aq_cur, K.as_cur, D,
                        l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                        l.wk_qv, l.wk_qs, K.k_buf, l.wk.N,
                        l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                        l.ik_qv, l.ik_qs, K.idx_k, l.idx_k.N,
                        sp_p0_qkv, c);
                    if (l.lora_wq) l.lora_wq.apply_q8(K.aq_cur, K.as_cur, K.q_buf, K.lora_h, 1, K.st);
                    if (l.lora_wk) l.lora_wk.apply_q8(K.aq_cur, K.as_cur, K.k_buf, K.lora_h, 1, K.st);
                    if (l.lora_wv) l.lora_wv.apply_q8(K.aq_cur, K.as_cur, K.v_buf, K.lora_h, 1, K.st);
                    if constexpr (TP == 4) {
                        const uint32_t sp_seq0 = (uint32_t) (ar_idx + 1);
                        const uint32_t sp_seq1 = (uint32_t) (ar_idx + 2);
                        const int sl0 = (int) (sp_seq0 & 1u), sl1 = (int) (sp_seq1 & 1u);
                        const int top_k_loc = hp.idx_top_k / TP;
                        if (kv_sharded && h_att_loc == 4 && hp.head_dim == 256 && hp.idx_head_dim == 128) {
                            k_nc_dec_att_ag_kv_store<<<2, 256, 0, K.st>>>(
                                K.q_buf, C[0].sp_q_dec, C[1].sp_q_dec, C[2].sp_q_dec, C[3].sp_q_dec,
                                K.ar_flag[0][sl0], K.ar_flag[1][sl0], C[c ^ 1].ar_flag[0][sl0], C[c ^ 3].ar_flag[1][sl0],
                                (const uint32_t *) (K.meta_d + 2), sp_seq0, c,
                                K.k_buf, K.v_buf, K.idx_k, l.idx_k_norm, l.idx_k_norm_b, hp.ln_eps,
                                K.ikc[il], K.ikc_q8[il], K.ikc_qs[il],
                                K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il],
                                K.meta_d + 1, K.ptab_d);
                        } else {
                            k_nc_sp_q_ag_dec<<<1, 256, 0, K.st>>>(
                                K.q_buf, C[0].sp_q_dec, C[1].sp_q_dec, C[2].sp_q_dec, C[3].sp_q_dec,
                                K.ar_flag[0][sl0], K.ar_flag[1][sl0], C[c ^ 1].ar_flag[0][sl0], C[c ^ 3].ar_flag[1][sl0],
                                (const uint32_t *) (K.meta_d + 2), sp_seq0, c, 1);
                            k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                            k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, nullptr, nullptr, K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], c, TP, K.ptab_d);
                        }
                        if (sparse) enqueue_dsa_m1_sp(c, il, false);
                        k_nc_ver_mqa_splitk_part<<<dim3(16, NC_MQA_SPLITK, 1), 256, 0, K.st>>>(
                            K.sp_q_dec, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], sparse ? K.dsa_sel : nullptr, K.attn_out, K.meta_d + 1, 16, top_k_loc, c, TP, K.ptab_d);
                        k_nc_sp_splitk_red_oml_dec<<<dim3(16, 1), 256, 0, K.st>>>(
                            K.attn_out, C[0].sp_oml_dec, C[1].sp_oml_dec, C[2].sp_oml_dec, C[3].sp_oml_dec, c, 1);
                        k_nc_sp_mqa_merge_q8_dec<<<1, 256, 0, K.st>>>(
                            K.sp_oml_dec, K.aq_sh_mid, K.as_sh_mid,
                            K.ar_flag[0][sl1], K.ar_flag[1][sl1], C[c ^ 1].ar_flag[0][sl1], C[c ^ 3].ar_flag[1][sl1],
                            (const uint32_t *) (K.meta_d + 2), sp_seq1, 1);
                    }
                    if (l.wo_q4v) {
                        k_nc_dec_gemv_q4_rpb8<false><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_q4v, l.wo_q4s, K.upd, l.wo.K, D);
                    } else {
                        k_nc_ver_gemv_q8_rpb4<1, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                    }
                    if (l.lora_wo) l.lora_wo.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, 1, K.st);
                }
            }
            if (!C[0].ly[il].is_recr) ar_idx += 2;
            const bool next_is_att = (il + 1 < hp.n_layer && !C[0].ly[il + 1].is_recr && !(il + 1 == 1 && engram.enabled));
            const bool write_f32 = (sparse && next_is_att);
            const bool fuse_mix_rtr = (TP == 4 && qz_link == QZ_LINK_P2P && C[0].ly[il].has_ffn && C[0].ly[il].is_moe && D <= 3072 &&
                                       ((hp.n_ff_exp[il] / TP) % 32) == 0 &&
                                       !C[0].ly[il].lora_lat_dn && !C[0].ly[il].lora_sh_up &&
                                       C[0].ly[il].hc_ffn_read && C[0].ly[il].ffn_norm);
            if (!fuse_mix_rtr)
                all_reduce_hc_write(il, false, ar_idx, write_f32);
            if (!C[0].ly[il].has_ffn) continue;
            if (!C[0].ly[il].is_moe) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    if (l.lora_ffn_up || (l.ffn_up.N & 31) != 0) {
                        if (l.lora_ffn_up) {
                            k_nc_ver_gemv_q8_rpb4<1, false, false><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                            l.lora_ffn_up.apply_q8(K.aq_cur, K.as_cur, K.ffn_mid, K.lora_h, 1, K.st);
                            k_nc_act_relu_sqr_clamp16<<<(l.ffn_up.N + 255) / 256, 256, 0, K.st>>>(K.ffn_mid, l.ffn_up.N);
                        } else if (l.ffn_up_q4v) {
                            k_nc_dec_gemv_q4_rpb8<true><<<(l.ffn_up.N + 7) / 8, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.ffn_up_q4v, l.ffn_up_q4s, K.ffn_mid, D, l.ffn_up.N);
                        } else {
                            k_nc_ver_gemv_q8_rpb4<1, false, true><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                        }
                        k_nc_quant_q8<<<((l.ffn_up.N / 32) + 7) / 8, 256, 0, K.st>>>(K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, l.ffn_up.N, 1);
                    } else if (l.ffn_up_q4v) {
                        k_nc_dec_ffn_up_q4_q8<<<(l.ffn_up.N + 31) / 32, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.ffn_up_q4v, l.ffn_up_q4s, K.aq_sh_mid, K.as_sh_mid, D, l.ffn_up.N);
                    } else {
                        k_nc_dec_ffn_up_q8_q8<<<(l.ffn_up.N + 31) / 32, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.aq_sh_mid, K.as_sh_mid, D, l.ffn_up.N);
                    }
                    if (l.ffn_dn_q4v) {
                        k_nc_dec_gemv_q4_rpb8<false><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.ffn_dn_q4v, l.ffn_dn_q4s, K.upd, l.ffn_down.K, D);
                    } else {
                        k_nc_ver_gemv_q8_rpb4<1, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.ffn_dn_qv, l.ffn_dn_qs, K.upd, l.ffn_down.K, D);
                    }
                    if (l.lora_ffn_dn) l.lora_ffn_dn.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, 1, K.st);
                }
                all_reduce_hc_write(il, true, ar_idx, write_f32);
            } else {
                const int fl = hp.n_ff_exp[il] / TP;
                const int dl = hp.moe_latent / TP;
                const int n_sp = (fuse_mix_rtr && TP == 4 && hp.n_expert <= 512 && hp.n_expert_used <= 16 && hp.moe_latent == 768)
                                 ? ((moe_splits == 5) ? 5 : 2) : 1;
                if (fuse_mix_rtr) {
                    const uint32_t mix_seq = (uint32_t) (++ar_idx);
                    const int mix_sl = (int) (mix_seq & 1u);
                    for (int c = 0; c < TP; ++c) {
                        on(c);
                        auto & K = C[c];
                        const auto & l = K.ly[il];
                        if constexpr (TP == 4) {
                            k_nc_dec_ar_mix_rtr_lat_q8<<<1 + (hp.n_expert + hp.moe_latent + 3) / 4, 256, 0, K.st>>>(
                                K.upd, K.streams, l.hc_attn_mix, l.hc_attn_write,
                                K.ar_in[0][mix_sl], K.ar_in[1][mix_sl], K.ar_flag[0][mix_sl], K.ar_flag[1][mix_sl],
                                C[c ^ 1].ar_in[0][mix_sl], C[c ^ 1].ar_flag[0][mix_sl],
                                C[c ^ 3].ar_in[1][mix_sl], C[c ^ 3].ar_flag[1][mix_sl],
                                D, (const uint32_t *) (K.meta_d + 2), mix_seq,
                                l.hc_ffn_read, l.ffn_norm, hp.rms_eps, K.aq_cur, K.as_cur,
                                K.aq_sh, K.as_sh, l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs,
                                K.router_lg, K.latent, hp.n_expert, hp.moe_latent);
                            if (l.sh_up_q4v) {
                                if (n_sp > 1) {
                                    k_nc_dec_moe_rtr_up_mxfp4<false><<<(fl / 32) * hp.n_expert_used, 256, 0, K.st>>>(
                                        K.router_lg, l.ffn_exp_probs_b, K.latent,
                                        K.exp_ids, K.exp_wts, K.routed,
                                        (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                                        K.aq + lat_q_off, K.as + lat_s_off,
                                        hp.n_expert, hp.n_expert_used, hp.moe_latent, fl,
                                        hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0);
                                } else {
                                    k_nc_ver_moe_router_quant<<<1, 256, 0, K.st>>>(
                                        K.router_lg, l.ffn_exp_probs_b, K.latent,
                                        K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                                        hp.n_expert, hp.n_expert_used, hp.moe_latent,
                                        hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0);
                                    k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, 1), 256, 0, K.st>>>(
                                        K.aq, K.as,
                                        (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                                        K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                                }
                            } else {
                                if (n_sp > 1) {
                                    k_nc_dec_shup_rtr_q8<false><<<1 + (fl + 31) / 32, 256, 0, K.st>>>(
                                        K.router_lg, l.ffn_exp_probs_b, K.latent,
                                        K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                                        hp.n_expert, hp.n_expert_used, hp.moe_latent,
                                        hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                                        K.aq_cur, K.as_cur, l.sh_up_qv, l.sh_up_qs, K.aq_sh_mid, K.as_sh_mid, D, fl);
                                } else {
                                    k_nc_dec_shup_rtr_q8<true><<<1 + (fl + 31) / 32, 256, 0, K.st>>>(
                                        K.router_lg, l.ffn_exp_probs_b, K.latent,
                                        K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                                        hp.n_expert, hp.n_expert_used, hp.moe_latent,
                                        hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                                        K.aq_cur, K.as_cur, l.sh_up_qv, l.sh_up_qs, K.aq_sh_mid, K.as_sh_mid, D, fl);
                                }
                                k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, 1), 256, 0, K.st>>>(
                                    K.aq, K.as,
                                    (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                                    K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                            }
                        }
                        if (TP == 4 && l.sh_up_q4v) {
                            if (n_sp == 5) {
                                k_nc_dec_moe_dn_shup_q4<5, true><<<(hp.moe_latent / 8) * 5 + (fl + 31) / 32, 256, 0, K.st>>>(
                                    K.aq + lat_q_off, K.as + lat_s_off,
                                    (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used,
                                    K.aq_cur, K.as_cur, l.sh_up_q4v, l.sh_up_q4s, K.aq_sh_mid, K.as_sh_mid, D);
                            } else if (n_sp == 2) {
                                k_nc_dec_moe_dn_shup_q4<2, true><<<(hp.moe_latent / 8) * 2 + (fl + 31) / 32, 256, 0, K.st>>>(
                                    K.aq + lat_q_off, K.as + lat_s_off,
                                    (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used,
                                    K.aq_cur, K.as_cur, l.sh_up_q4v, l.sh_up_q4s, K.aq_sh_mid, K.as_sh_mid, D);
                            } else {
                                k_nc_dec_moe_dn_shup_q4<2, false><<<(hp.moe_latent / 8) * 2 + (fl + 31) / 32, 256, 0, K.st>>>(
                                    K.aq + lat_q_off, K.as + lat_s_off,
                                    (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used,
                                    K.aq_cur, K.as_cur, l.sh_up_q4v, l.sh_up_q4s, K.aq_sh_mid, K.as_sh_mid, D);
                            }
                        } else if (n_sp == 5) {
                            k_nc_dec_moe_dn_mxfp4_v2<5, true><<<(hp.moe_latent / 8) * 5, 256, 0, K.st>>>(
                                K.aq + lat_q_off, K.as + lat_s_off,
                                (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                        } else if (n_sp == 2) {
                            k_nc_dec_moe_dn_mxfp4_v2<2, true><<<(hp.moe_latent / 8) * 2, 256, 0, K.st>>>(
                                K.aq + lat_q_off, K.as + lat_s_off,
                                (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                        } else {
                            k_nc_dec_moe_dn_mxfp4_v2<2, false><<<(hp.moe_latent / 8) * 2, 256, 0, K.st>>>(
                                K.aq + lat_q_off, K.as + lat_s_off,
                                (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                                K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                        }
                    }
                } else {
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        k_nc_ver_moe_p1_q8_rpb4<1><<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                            l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                        if (l.lora_lat_dn) l.lora_lat_dn.apply_q8(K.aq_sh, K.as_sh, K.latent, K.lora_h, 1, K.st);
                        if (l.lora_sh_up)  l.lora_sh_up.apply_q8(K.aq_cur, K.as_cur, K.ffn_mid, K.lora_h, 1, K.st);
                        k_nc_ver_moe_router_quant<<<1, 256, 0, K.st>>>(
                            K.router_lg, l.ffn_exp_probs_b, K.latent,
                            K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                            hp.n_expert, hp.n_expert_used, hp.moe_latent,
                            hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                            K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl);
                        k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, 1), 256, 0, K.st>>>(
                            K.aq, K.as,
                            (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                            K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                        k_nc_dec_moe_dn_mxfp4_v2<2><<<(hp.moe_latent / 8) * 2, 256, 0, K.st>>>(
                            K.aq + lat_q_off, K.as + lat_s_off,
                            (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                            K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                    }
                }
                const uint32_t seq_off = (uint32_t) (++ar_idx);
                const int sl = (int) (seq_off & 1u);
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c]; const auto & l = K.ly[il];
                    auto launch_ar_r = [&](auto sp_tag) {
                        constexpr int NSP = decltype(sp_tag)::value;
                        if (l.sh_dn_q4v) {
                            k_nc_ver_ar_r_shexp_dn<1, true, NSP><<<1 + (D + 7) / 8, 256, 0, K.st>>>(
                                K.routed, l.ffn_routed_norm,
                                K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                                C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                                C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                                hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                                K.aq_sh_mid, K.as_sh_mid, l.sh_dn_q4v, l.sh_dn_q4s, K.upd, fl, D);
                        } else {
                            k_nc_ver_ar_r_shexp_dn<1, false, NSP><<<1 + (D + 3) / 4, 256, 0, K.st>>>(
                                K.routed, l.ffn_routed_norm,
                                K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                                C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                                C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                                hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                                K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                        }
                    };
                    if      (n_sp == 5) launch_ar_r(std::integral_constant<int, 5>{});
                    else if (n_sp == 2) launch_ar_r(std::integral_constant<int, 2>{});
                    else                launch_ar_r(std::integral_constant<int, 1>{});
                    if (dl <= 256) {
                        k_nc_dec_gemv_q8_k4l<true><<<(D + 15) / 16, 64, 0, K.st>>>(
                            K.aq + c * dl, K.as + c * (dl / 32), l.lat_up_qv, l.lat_up_qs, K.upd, dl, D);
                    } else {
                        k_nc_ver_gemv_q8_k32_rpb8<1, true><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq + c * dl, K.as + c * (dl / 32), l.lat_up_qv, l.lat_up_qs, K.upd, dl, D);
                    }
                    if (l.lora_sh_dn)  l.lora_sh_dn.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, 1, K.st);
                    if (l.lora_lat_up) l.lora_lat_up.apply_q8(K.aq + c * dl, K.as + c * (dl / 32), K.upd, K.lora_h, 1, K.st);
                }
                all_reduce_hc_write(il, true, ar_idx, write_f32);
            }
        }
        if (l_end >= hp.n_layer) {
            // Final LM Head (0-LDS pre-quantized Q8_0)
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
                const int n_blk = (valid + 31) / 32;
                k_nc_lm_head_q8_preq_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    D, valid, c * nvl);
                if constexpr (TP == 4) {
                    if (p2p_am) {
                        k_nc_dec_argmax_p2p_step<<<1, 256, 0, K.st>>>(
                            K.logits, (const int32_t *) (K.logits + n_blk), n_blk,
                            K.am_in[0], K.am_in[1], K.am_flag[0], K.am_flag[1],
                            C[c ^ 1].am_in[0], C[c ^ 1].am_flag[0],
                            C[c ^ 3].am_in[1], C[c ^ 3].am_flag[1],
                            K.meta_d, (c == 0) ? K.dec_out_d : nullptr);
                        continue;
                    }
                }
                k_nc_ver_argmax_reduce<1><<<1, 256, 0, K.st>>>(
                    K.logits, (const int32_t *) (K.logits + n_blk), n_blk,
                    K.argmax_v, K.argmax_i);
                NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
                NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
            }
        }
        if (ar_idx_io) *ar_idx_io = ar_idx;
    }

    static int cfg_moe_splits() {
        static const int v = []() {
            const char * e = getenv("QZ_NC_MOE_SPLITS");
            return e ? atoi(e) : 2;
        }();
        return (v == 5) ? 5 : 2;
    }

    int dec_graph_sparse = -1;
    int run_decode_graph(int32_t tok, int p0, bool sparse = false) {
        cancel_engram_prefetch();
        static const bool cfg_mbox_eng = (!getenv("QZ_NC_MBOX_ENG") || atoi(getenv("QZ_NC_MBOX_ENG")) != 0);
        static const bool cfg_p2p_am   = (!getenv("QZ_NC_P2P_AM")   || atoi(getenv("QZ_NC_P2P_AM"))   != 0);
        const bool use_mbox_eng = (cfg_mbox_eng && engram.enabled && hp.n_layer > 1 &&
                                   TP == 4 && qz_link == QZ_LINK_P2P &&
                                   eng_dec_mbox_h != nullptr && C[0].eng_dec_mbox_d != nullptr);
        const bool use_p2p_am   = (cfg_p2p_am && TP == 4 && qz_link == QZ_LINK_P2P &&
                                   C[0].dec_out_d != nullptr && C[0].dec_out_h != nullptr && !has_lora);
        const bool split_l0     = (engram.enabled && hp.n_layer > 1 && !use_mbox_eng);
        const int  moe_sp       = cfg_moe_splits();
        const int  sp_key       = sparse ? 1 : 0;
        if (!C[0].dec_exec || dec_graph_sparse != sp_key) {
            invalidate_dec_meta();
            for (int c = 0; c < TP; ++c) {
                on(c);
                if (C[c].dec_exec)    { (void) hipGraphExecDestroy(C[c].dec_exec);    C[c].dec_exec    = nullptr; }
                if (C[c].dec_exec_l0) { (void) hipGraphExecDestroy(C[c].dec_exec_l0); C[c].dec_exec_l0 = nullptr; }
                NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed));
            }
            if (split_l0) {
                int split_ar = 0;
                enqueue_dense_decode_step(sparse, 0, 1, &split_ar, false, use_p2p_am, moe_sp);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    hipGraph_t g0 = nullptr;
                    NC_CHECK(hipStreamEndCapture(C[c].st, &g0));
                    NC_CHECK(hipGraphInstantiate(&C[c].dec_exec_l0, g0, nullptr, nullptr, 0));
                    NC_CHECK(hipGraphDestroy(g0));
                    NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed));
                }
                enqueue_dense_decode_step(sparse, 1, hp.n_layer, &split_ar, false, use_p2p_am, moe_sp);
            } else {
                enqueue_dense_decode_step(sparse, 0, -1, nullptr, use_mbox_eng, use_p2p_am, moe_sp);
            }
            for (int c = 0; c < TP; ++c) {
                on(c);
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(C[c].st, &g));
                NC_CHECK(hipGraphInstantiate(&C[c].dec_exec, g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
            dec_graph_sparse = sp_key;
        }
        const uint32_t base = ar_seq;
        ar_seq = base + 256u;
        const uint32_t dseq = use_p2p_am ? (++dec_seq) : 0u;
        const uint32_t mseq = use_mbox_eng ? (++eng_mbox_seq) : 0u;
        if (split_l0) {
            invalidate_dec_meta();
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                int32_t * mh = K.next_meta_h();
                mh[0] = tok; mh[1] = p0; mh[2] = (int32_t) base;
                mh[3] = (int32_t) dseq; mh[4] = 0; mh[5] = 0;
                NC_CHECK(hipMemcpyAsync(K.meta_d, mh, 6 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                NC_CHECK(hipGraphLaunch(K.dec_exec_l0, K.st));
            }
            engram.prepare_tokens(&tok, p0, 1, eng_pkt_slot(0));
            upload_engram_h2d(1, 0);
            for (int c = 0; c < TP; ++c) {
                on(c);
                NC_CHECK(hipGraphLaunch(C[c].dec_exec, C[c].st));
            }
            engram.speculate_next_willneed(p0);
        } else {
            if (engram.enabled && !use_mbox_eng) upload_engram_tokens(&tok, p0, 1);
            const bool skip_meta_h2d = (use_p2p_am && dec_meta_valid &&
                                        tok == dec_next_tok && p0 == dec_next_p0 &&
                                        base == dec_next_base && dseq == dec_next_dseq &&
                                        mseq == dec_next_mseq);
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                if (!skip_meta_h2d) {
                    int32_t * mh = K.next_meta_h();
                    mh[0] = tok; mh[1] = p0; mh[2] = (int32_t) base;
                    mh[3] = (int32_t) dseq; mh[4] = 0; mh[5] = (int32_t) mseq;
                    NC_CHECK(hipMemcpyAsync(K.meta_d, mh, 6 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                }
                NC_CHECK(hipGraphLaunch(K.dec_exec, K.st));
            }
            if (use_mbox_eng) {
                engram.prepare_tokens(&tok, p0, 1, eng_dec_mbox_h + 64);
                __atomic_store_n((uint32_t *) eng_dec_mbox_h, mseq, __ATOMIC_RELEASE);
                engram.speculate_next_willneed(p0);
            }
        }
        pos_cur = p0 + 1;
        if (use_p2p_am) {
            uint64_t packed = 0;
            bool got = false;
            if (!split_l0 && cfg_spin_sync_on()) {
                for (int sp = 0; sp < 4000000; ++sp) {
                    packed = __atomic_load_n(C[0].dec_out_h, __ATOMIC_ACQUIRE);
                    if ((uint32_t) (packed >> 32) == dseq) { got = true; break; }
                    host_cpu_pause();
                }
            }
            if (!got) {
                for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
                packed = __atomic_load_n(C[0].dec_out_h, __ATOMIC_ACQUIRE);
            }
            const int32_t win_tok = (int32_t) (uint32_t) packed;
            if (!split_l0) {
                dec_meta_valid = true;
                dec_next_tok   = win_tok;
                dec_next_p0    = p0 + 1;
                dec_next_base  = base + 256u;
                dec_next_dseq  = dseq + 1u;
                dec_next_mseq  = use_mbox_eng ? (mseq + 1u) : 0u;
                meta_p0_cur    = p0 + 1;
            }
            return win_tok;
        }
        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        meta_p0_cur = p0;
        return reduce_tp_argmax(0);
    }

    bool has_lora = false;

    bool attach_lora(const char * path, float scale) {
        qz_lora::lora_file lf;
        if (!lf.open(path, scale)) return false;
        int n_loaded_c0 = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            if (!K.lora_h) {
                qz_mem_scope mem("lora");
                NC_CHECK(qz_dmalloc(&K.lora_h, (size_t) M_MAX * qz_lora::MAX_RANK * sizeof(float), "lora_h"));
            }
            int cnt = 0;
            for (int il = 0; il < hp.n_layer; ++il) {
                auto & l = K.ly[il];
                const std::string p = "blk." + std::to_string(il) + ".";
                cnt += lf.load_pair(p + "attn_q.weight", qz_lora::SLICE_COL, c * l.wq.N, l.wq.N, l.wq.K, l.wq.N, l.lora_wq, K.lora_allocs);
                cnt += lf.load_pair(p + "attn_k.weight", l.is_recr ? qz_lora::SLICE_COL : qz_lora::SLICE_NONE,
                                    l.is_recr ? c * l.wk.N : 0, l.wk.N, l.wk.K, l.wk.N, l.lora_wk, K.lora_allocs);
                cnt += lf.load_pair(p + "attn_v.weight", l.is_recr ? qz_lora::SLICE_COL : qz_lora::SLICE_NONE,
                                    l.is_recr ? c * l.wv.N : 0, l.wv.N, l.wv.K, l.wv.N, l.lora_wv, K.lora_allocs);
                cnt += lf.load_pair(p + "attn_output.weight", qz_lora::SLICE_ROW, c * l.wo.K, l.wo.K, l.wo.K, l.wo.N, l.lora_wo, K.lora_allocs);
                if (l.has_ffn && !l.is_moe) {
                    cnt += lf.load_pair(p + "ffn_up.weight",   qz_lora::SLICE_COL, c * l.ffn_up.N,   l.ffn_up.N,   l.ffn_up.K,   l.ffn_up.N,   l.lora_ffn_up, K.lora_allocs);
                    cnt += lf.load_pair(p + "ffn_down.weight", qz_lora::SLICE_ROW, c * l.ffn_down.K, l.ffn_down.K, l.ffn_down.K, l.ffn_down.N, l.lora_ffn_dn, K.lora_allocs);
                } else if (l.has_ffn && l.is_moe) {
                    cnt += lf.load_pair(p + "ffn_latent_down.weight", qz_lora::SLICE_NONE, 0, l.ffn_latent_down.N, l.ffn_latent_down.K, l.ffn_latent_down.N, l.lora_lat_dn, K.lora_allocs);
                    cnt += lf.load_pair(p + "ffn_latent_up.weight",   qz_lora::SLICE_ROW,  c * l.ffn_latent_up.K, l.ffn_latent_up.K, l.ffn_latent_up.K, l.ffn_latent_up.N, l.lora_lat_up, K.lora_allocs);
                    cnt += lf.load_pair(p + "ffn_up_shexp.weight",    qz_lora::SLICE_COL,  c * l.ffn_up_shexp.N,  l.ffn_up_shexp.N,  l.ffn_up_shexp.K,  l.ffn_up_shexp.N,  l.lora_sh_up,  K.lora_allocs);
                    cnt += lf.load_pair(p + "ffn_down_shexp.weight",  qz_lora::SLICE_ROW,  c * l.ffn_down_shexp.K, l.ffn_down_shexp.K, l.ffn_down_shexp.K, l.ffn_down_shexp.N, l.lora_sh_dn, K.lora_allocs);
                }
            }
            cnt += lf.load_pair("output.weight", qz_lora::SLICE_COL, c * K.output.N, K.output.N, K.output.K, K.output.N, K.lora_out, K.lora_allocs);
            if (c == 0) n_loaded_c0 = cnt;
            if (K.dec_exec)    { (void) hipGraphExecDestroy(K.dec_exec);    K.dec_exec    = nullptr; }
            if (K.dec_exec_l0) { (void) hipGraphExecDestroy(K.dec_exec_l0); K.dec_exec_l0 = nullptr; }
            for (int t = 0; t <= NC_MTP_MAX_T; ++t) {
                if (K.ver_exec[t])           { (void) hipGraphExecDestroy(K.ver_exec[t]);           K.ver_exec[t]           = nullptr; }
                if (K.ver_exec_sparse[t])    { (void) hipGraphExecDestroy(K.ver_exec_sparse[t]);    K.ver_exec_sparse[t]    = nullptr; }
                if (K.ver_exec_l0[t])        { (void) hipGraphExecDestroy(K.ver_exec_l0[t]);        K.ver_exec_l0[t]        = nullptr; }
                if (K.ver_exec_sparse_l0[t]) { (void) hipGraphExecDestroy(K.ver_exec_sparse_l0[t]); K.ver_exec_sparse_l0[t] = nullptr; }
            }
        }
        if (lf.n_errors > 0 || n_loaded_c0 == 0) {
            fprintf(stderr, "nemochonk: LoRA %s failed (%d errors, %d matched projections)\n",
                    path, lf.n_errors, n_loaded_c0);
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                for (void * p : K.lora_allocs) if (p) (void) qz_dfree(p);
                K.lora_allocs.clear();
                for (auto & l : K.ly) {
                    l.lora_wq = {}; l.lora_wk = {}; l.lora_wv = {}; l.lora_wo = {};
                    l.lora_ffn_up = {}; l.lora_ffn_dn = {};
                    l.lora_lat_dn = {}; l.lora_lat_up = {}; l.lora_sh_up = {}; l.lora_sh_dn = {};
                }
                K.lora_out = {};
            }
            return false;
        }
        invalidate_dec_meta();
        has_lora = true;
        fprintf(stderr, "nemochonk: attached LoRA %s (scale=%.3f, %d projections/card)\n", path, scale, n_loaded_c0);
        return true;
    }

    bool has_mtp() const {
        if constexpr (TP != 4) return false;
        if (qz_link != QZ_LINK_P2P || hp.n_layer_all <= hp.n_layer || !C[0].out_qv || !C[0].rb) return false;
        const auto & ml = C[0].ly[hp.n_layer];
        return ml.eh_proj_qv && ml.wq_qv && ml.wk_qv && ml.wv_qv && ml.wo_qv &&
               ml.rtr_qv && ml.lat_dn_qv && ml.lat_up_qv && ml.sh_up_qv && ml.sh_dn_qv;
    }

    // Populate blk.40 MTP KV cache during prefill (chunked to <=512 rows so 2*D FP16 fits inside K.q_buf!).
    // Also saves final token's unnormalized hc_head_read(streams) into K.mtp_h[0..D-1] for drafting.
    void prefill_mtp_kv(const int32_t * toks, int m, int p0,
                        const float * const * img_embd = nullptr, bool has_irow = false) {
        if (!has_mtp() || m <= 0) return;
        const int D = hp.n_embd;
        const int ml_idx = hp.n_layer;
        const float af = 1.0f, bf = 0.0f;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            const auto & ml = K.ly[ml_idx];
            const float * ie = img_embd ? img_embd[c] : nullptr;
            const int32_t * ir = has_irow ? K.irow_d : nullptr;
            // h_main[0..m-1] -> K.upd (free at end of forward_chunk!)
            // EAGLE-3 3-Tap uses post-output_norm d_final_hidden_ + zero-init residual mtp_fc_3tap(concat(t0, t1, unit_rms(h2)))!
            if (has_eagle3) {
                k_nc_hc_read_rmsnorm<<<m, 256, 0, K.st>>>(K.streams, K.hc_head_read, K.output_norm, K.upd, D, hp.rms_eps, m);
                for (int off = 0; off < m; off += 1024) {
                    const int b = std::min(1024, m - off);
                    k_nc_e3_build_hcat_f16<<<b, 256, 0, K.st>>>(
                        K.e3_taps + (size_t) off * 2 * D, K.upd + (size_t) off * D, (__half *) K.a_bf16, b, D, hp.rms_eps);
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    D, b, 3 * D, &af, K.e3_fc_f16, rocblas_datatype_f16_r, 3 * D,
                                    K.a_bf16, rocblas_datatype_f16_r, 3 * D, &bf,
                                    K.c_f16, rocblas_datatype_f16_r, D, K.c_f16, rocblas_datatype_f16_r, D,
                                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                    k_nc_f16_to_f32<true><<<(((b * D) >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, K.upd + (size_t) off * D, b * D);
                }
            } else {
                k_nc_hc_read_raw<<<m, 256, 0, K.st>>>(K.streams, K.hc_head_read, K.upd, D, m);
            }
            auto fill_kv = [&](const int32_t * tok_p, const float * h_p, const int32_t * ir_p, int b, int pos_dst) {
                if (ml.nextn_eh_proj.type == GGML_TYPE_Q8_0) {
                    k_nc_mtp_eh_concat_q8<<<b, 256, 0, K.st>>>(
                        (const uint16_t *) K.tok_embd.v, tok_p, h_p,
                        ml.nextn_enorm, ml.nextn_hnorm, K.pf_Ag, K.pf_sag, D, hp.rms_eps, b, ie, ir_p);
                    if (b >= 16) {
                        const dim3 grid((D + 127) / 128, (b + 63) / 64);
                        k_nc_pf_gemm_q8_g32<false><<<grid, 256, 0, K.st>>>(
                            K.pf_Ag, K.pf_sag, b, ml.eh_proj_qv, ml.eh_proj_qs, D, 2 * D, K.cur);
                    } else {
                        for (int bi = 0; bi < b; ++bi) {
                            k_nc_ver_gemv_q8_rpb4<1, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                                K.pf_Ag + (size_t) bi * (2 * D), K.pf_sag + (size_t) bi * ((2 * D) >> 5),
                                ml.eh_proj_qv, ml.eh_proj_qs, K.cur + (size_t) bi * D, 2 * D, D);
                        }
                    }
                } else {
                    k_nc_mtp_eh_concat_f16<<<b, 256, 0, K.st>>>(
                        (const uint16_t *) K.tok_embd.v, tok_p, h_p,
                        ml.nextn_enorm, ml.nextn_hnorm, (__half *) K.a_bf16, D, hp.rms_eps, b, ie, ir_p);
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    D, b, 2 * D, &af, ml.nextn_eh_proj.v, rocblas_datatype_f16_r, 2 * D,
                                    K.a_bf16, rocblas_datatype_f16_r, 2 * D, &bf,
                                    K.c_f16, rocblas_datatype_f16_r, D, K.c_f16, rocblas_datatype_f16_r, D,
                                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                    k_nc_f16_to_f32<false><<<(((b * D) >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, K.cur, b * D);
                }
                k_nc_rmsnorm<<<b, 256, 0, K.st>>>(K.cur, ml.attn_norm, K.cur, D, hp.rms_eps, b);
                gemm(c, K.cur, ml.wk, K.k_buf, b, 1.0f, false);
                gemm(c, K.cur, ml.wv, K.v_buf, b, 1.0f, true);
                const bool need_ik = (!has_eagle3 && ml.idx_k.v != nullptr && K.ikc_q8[ml_idx] != nullptr);
                if (need_ik) {
                    gemm(c, K.cur, ml.idx_k, K.idx_k, b, 1.0f, true);
                    k_nc_layernorm<<<b, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, b);
                }
                k_nc_kv_store<<<b, 256, 0, K.st>>>(K.k_buf, K.v_buf, need_ik ? K.idx_k : nullptr, nullptr, nullptr, need_ik ? K.ikc[ml_idx] : nullptr, pos_dst, nullptr, hp.head_dim, hp.idx_head_dim, b, K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx], kv_sharded ? c : 0, kv_sharded ? TP : 1, K.ptab_d);
            };
            // If p0 > 0, populate boundary position p0-1 using saved K.mtp_h[0] and toks[0]
            if (p0 > 0 && p0 - 1 < capacity) fill_kv(K.toks_d, K.mtp_h, ir, 1, p0 - 1);
            // Populate positions p0 .. p0 + m - 2 in <=2048-row sub-batches
            const int nm = m - 1;
            for (int off = 0; off < nm && p0 + off < capacity; off += 2048) {
                const int b = std::min(2048, std::min(nm - off, capacity - (p0 + off)));
                fill_kv(K.toks_d + 1 + off, K.upd + (size_t) off * D, ir ? (ir + 1 + off) : nullptr, b, p0 + off);
            }
            // Save h_main[m-1] -> K.mtp_h[0..D-1] for next chunk or MTP draft step 0!
            NC_CHECK(hipMemcpyAsync(K.mtp_h, K.upd + (size_t) (m - 1) * D, (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, K.st));
        }
    }

    static int eagle3_draft_win() {
        static const int v = []() { const char * e = getenv("QZ_NC_EAGLE3_WIN"); return e ? atoi(e) : 8192; }();
        return v > 0 ? v : 0;
    }

    int mtp_draft_vocab() const {
        static const int v = []() { const char * e = getenv("QZ_NC_MTP_VOCAB"); return e ? atoi(e) : 0; }();
        return (v > 0 && v < hp.n_vocab) ? v : hp.n_vocab;
    }

    float mtp_draft_gap() const {
        const char * e = getenv("QZ_NC_MTP_GAP");
        const float g = e ? (float) atof(e) : (has_eagle3 ? 4.5f : 5.0f);
        return g > 0.0f ? g : 0.0f;
    }

    static float mtp_draft_cump() {
        const char * e = getenv("QZ_NC_MTP_CUMP");
        const float p = e ? (float) atof(e) : 0.0f;
        return (p > 0.0f && p < 1.0f) ? p : 0.0f;
    }

    int run_mtp_draft(int32_t tok, int p_mtp, float * out_gap = nullptr) {
        invalidate_dec_meta();
        static const bool cfg_p2p_am = (!getenv("QZ_NC_P2P_AM") || atoi(getenv("QZ_NC_P2P_AM")) != 0);
        const bool use_p2p_am = (cfg_p2p_am && TP == 4 && qz_link == QZ_LINK_P2P &&
                                 C[0].mtp_out_d != nullptr && C[0].mtp_out_h != nullptr);
        const int moe_sp = cfg_moe_splits();
        const bool sparse = (!has_eagle3 && p_mtp >= hp.idx_top_k && C[0].ly[hp.n_layer].idx_q_b.v != nullptr);
        auto & exec0 = sparse ? C[0].mtp_exec_sparse : C[0].mtp_exec;
        if (!exec0) {
            const int D = hp.n_embd, il = hp.n_layer;
            const int fl = hp.n_ff_exp[il] / TP, dl = hp.moe_latent / TP;
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            const bool fast_moe = (hp.n_expert <= 512 && hp.n_expert_used <= 16 && (fl & 31) == 0 && D <= 3072);
            const int n_sp = fast_moe ? ((moe_sp == 5) ? 5 : 2) : 1;
            for (int c = 0; c < TP; ++c) {
                on(c);
                NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed));
                auto & K = C[c]; const auto & l = K.ly[il];
                const bool need_ik = (!has_eagle3 && l.ik_qv != nullptr && K.ikc_q8[il] != nullptr);
                k_nc_mtp_eh_norm_q8<false><<<1, 384, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.meta_d, K.mtp_h,
                    l.nextn_enorm, l.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                if (l.eh_proj_q4v) {
                    k_nc_dec_gemv_q4_rpb8<false><<<(D + 7) / 8, 256, 0, K.st>>>(K.aq_eh, K.as_eh, l.eh_proj_q4v, l.eh_proj_q4s, K.mtp_x, 2 * D, D);
                } else {
                    k_nc_ver_gemv_q8_rpb4<1, false, false><<<D / 4, 256, 0, K.st>>>(K.aq_eh, K.as_eh, l.eh_proj_qv, l.eh_proj_qs, K.mtp_x, 2 * D, D);
                }
                k_nc_mtp_norm2_q8<<<1, 384, 0, K.st>>>(
                    K.mtp_x, l.attn_norm, K.aq_cur, K.as_cur, l.ffn_pre_exp_norm, K.aq_sh, K.as_sh, D, hp.rms_eps);
                const int n_att = l.wq.N + l.wk.N + l.wv.N + (need_ik ? l.idx_k.N : 0);
                k_nc_ver_att_qkv_q8_rpb4<1><<<(n_att + 3) / 4, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, D,
                    l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                    l.wk_qv, l.wk_qs, K.k_buf, l.wk.N,
                    l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                    need_ik ? l.ik_qv : nullptr, need_ik ? l.ik_qs : nullptr, K.idx_k, need_ik ? l.idx_k.N : 0,
                    (TP == 4 && kv_sharded) ? (K.meta_d + 1) : nullptr, c);
                if constexpr (TP == 4) {
                    const int top_k_loc = hp.idx_top_k / TP;
                    if (kv_sharded && h_att_loc == 4 && hp.head_dim == 256 && hp.idx_head_dim == 128) {
                        k_nc_dec_att_ag_kv_store<<<2, 256, 0, K.st>>>(
                            K.q_buf, C[0].sp_q_dec, C[1].sp_q_dec, C[2].sp_q_dec, C[3].sp_q_dec,
                            K.ar_flag[0][1], K.ar_flag[1][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_flag[1][1],
                            (const uint32_t *) (K.meta_d + 2), 1u, c,
                            K.k_buf, K.v_buf, need_ik ? K.idx_k : nullptr, l.idx_k_norm, l.idx_k_norm_b, hp.ln_eps,
                            need_ik ? K.ikc[il] : nullptr, K.ikc_q8[il], K.ikc_qs[il],
                            K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il],
                            K.meta_d + 1, K.ptab_d);
                    } else {
                        k_nc_sp_q_ag_dec<<<1, 256, 0, K.st>>>(
                            K.q_buf, C[0].sp_q_dec, C[1].sp_q_dec, C[2].sp_q_dec, C[3].sp_q_dec,
                            K.ar_flag[0][1], K.ar_flag[1][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_flag[1][1],
                            (const uint32_t *) (K.meta_d + 2), 1u, c, 1);
                        if (need_ik)
                            k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                        k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, need_ik ? K.idx_k : nullptr, nullptr, nullptr, need_ik ? K.ikc[il] : nullptr, 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], c, TP, K.ptab_d);
                    }
                    if (sparse) enqueue_dsa_m1_sp(c, il, true);
                    const int e3_win = eagle3_draft_win();
                    const int e3_wloc = (has_eagle3 && !sparse && e3_win > 0) ? (e3_win / TP) : 0;
                    const int e3_sloc = (e3_wloc > 0) ? (128 / TP) : 0;
                    k_nc_ver_mqa_splitk_part<<<dim3(16, NC_MQA_SPLITK, 1), 256, 0, K.st>>>(
                        K.sp_q_dec, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], sparse ? K.dsa_sel : nullptr, K.attn_out, K.meta_d + 1, 16, top_k_loc, c, TP, K.ptab_d, nullptr, nullptr, e3_wloc, e3_sloc);
                    k_nc_sp_splitk_red_oml_dec<<<dim3(16, 1), 256, 0, K.st>>>(
                        K.attn_out, C[0].sp_oml_dec, C[1].sp_oml_dec, C[2].sp_oml_dec, C[3].sp_oml_dec, c, 1);
                    k_nc_sp_mqa_merge_q8_dec<<<1, 256, 0, K.st>>>(
                        K.sp_oml_dec, K.aq_sh_mid, K.as_sh_mid,
                        K.ar_flag[0][0], K.ar_flag[1][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_flag[1][0],
                        (const uint32_t *) (K.meta_d + 2), 2u, 1);
                }
                if (l.wo_q4v) {
                    k_nc_dec_gemv_q4_rpb8<false><<<(D + 7) / 8, 256, 0, K.st>>>(K.aq_sh_mid, K.as_sh_mid, l.wo_q4v, l.wo_q4s, K.upd, l.wo.K, D);
                } else {
                    k_nc_ver_gemv_q8_rpb4<1, false, false><<<D / 4, 256, 0, K.st>>>(K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                }
                if (fast_moe) {
                    k_nc_mtp_ar_add_norm_rtr_lat_q8<<<1 + (hp.n_expert + hp.moe_latent + 5) / 6, 384, 0, K.st>>>(
                        K.upd, K.mtp_x, K.mtp_x, l.ffn_norm, K.aq_cur, K.as_cur,
                        K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                        C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                        D, (const uint32_t *) (K.meta_d + 2), 3u, hp.rms_eps,
                        K.aq_sh, K.as_sh, l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs,
                        K.router_lg, K.latent, hp.n_expert, hp.moe_latent);
                    k_nc_dec_shup_rtr_q8<false><<<1 + (fl / 32), 256, 0, K.st>>>(
                        K.router_lg, l.ffn_exp_probs_b, K.latent,
                        K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                        hp.n_expert, hp.n_expert_used, hp.moe_latent,
                        hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                        K.aq_cur, K.as_cur, l.sh_up_qv, l.sh_up_qs, K.aq_sh_mid, K.as_sh_mid, D, fl);
                    k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, 1), 256, 0, K.st>>>(
                        K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                    if (n_sp == 5) {
                        k_nc_dec_moe_dn_mxfp4_v2<5, true><<<(hp.moe_latent / 8) * 5, 256, 0, K.st>>>(
                            K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                            K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                    } else {
                        k_nc_dec_moe_dn_mxfp4_v2<2, true><<<(hp.moe_latent / 8) * 2, 256, 0, K.st>>>(
                            K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                            K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                    }
                } else {
                    k_nc_mtp_p2p_ar_add_norm_q8<<<1, 384, 0, K.st>>>(
                        K.upd, K.mtp_x, K.mtp_x, l.ffn_norm, K.aq_cur, K.as_cur,
                        K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                        C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                        D, (const uint32_t *) (K.meta_d + 2), 3u, hp.rms_eps);
                    k_nc_ver_moe_p1_q8_rpb4<1><<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                        K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                        l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                        K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                    k_nc_ver_moe_router_quant<<<1, 256, 0, K.st>>>(
                        K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                        hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                        K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl);
                    k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, 1), 256, 0, K.st>>>(
                        K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                    k_nc_dec_moe_dn_mxfp4_v2<2><<<(hp.moe_latent / 8) * 2, 256, 0, K.st>>>(
                        K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                        K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                }
                auto launch_ar_r = [&](auto sp_tag) {
                    constexpr int NSP = decltype(sp_tag)::value;
                    if (l.sh_dn_q4v) {
                        k_nc_ver_ar_r_shexp_dn<1, true, NSP><<<1 + (D + 7) / 8, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm,
                            K.ar_in[0][0], K.ar_in[1][0], K.ar_flag[0][0], K.ar_flag[1][0],
                            C[c ^ 1].ar_in[0][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_in[1][0], C[c ^ 3].ar_flag[1][0],
                            hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), 4u, K.aq, K.as,
                            K.aq_sh_mid, K.as_sh_mid, l.sh_dn_q4v, l.sh_dn_q4s, K.upd, fl, D);
                    } else {
                        k_nc_ver_ar_r_shexp_dn<1, false, NSP><<<1 + D / 4, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm,
                            K.ar_in[0][0], K.ar_in[1][0], K.ar_flag[0][0], K.ar_flag[1][0],
                            C[c ^ 1].ar_in[0][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_in[1][0], C[c ^ 3].ar_flag[1][0],
                            hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), 4u, K.aq, K.as,
                            K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                    }
                };
                if      (n_sp == 5) launch_ar_r(std::integral_constant<int, 5>{});
                else if (n_sp == 2) launch_ar_r(std::integral_constant<int, 2>{});
                else                launch_ar_r(std::integral_constant<int, 1>{});
                if (dl <= 256) {
                    k_nc_dec_gemv_q8_k4l<true><<<(D + 15) / 16, 64, 0, K.st>>>(
                        K.aq + c * dl, K.as + c * (dl / 32), l.lat_up_qv, l.lat_up_qs, K.upd, dl, D);
                } else {
                    k_nc_ver_gemv_q8_k32_rpb8<1, true><<<D / 8, 256, 0, K.st>>>(
                        K.aq + c * dl, K.as + c * (dl / 32), l.lat_up_qv, l.lat_up_qs, K.upd, dl, D);
                }
                // Write post-MoE residual (or post-mtp_norm for EAGLE-3) directly into K.mtp_h so depth 2..K chain with ZERO copies!
                if (has_eagle3) {
                    k_nc_mtp_p2p_ar_add_norm_q8<true><<<1, 384, 0, K.st>>>(
                        K.upd, K.mtp_x, K.mtp_h, l.nextn_shared_head_norm, K.aq_cur, K.as_cur,
                        K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                        C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                        D, (const uint32_t *) (K.meta_d + 2), 5u, hp.rms_eps);
                } else {
                    k_nc_mtp_p2p_ar_add_norm_q8<false><<<1, 384, 0, K.st>>>(
                        K.upd, K.mtp_x, K.mtp_h, l.nextn_shared_head_norm, K.aq_cur, K.as_cur,
                        K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                        C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                        D, (const uint32_t *) (K.meta_d + 2), 5u, hp.rms_eps);
                }
                const int d_vocab = mtp_draft_vocab();
                const int valid = std::min(nvl, std::max(0, d_vocab - c * nvl));
                const int n_blk = (valid + 31) / 32;
                if (n_blk > 0) {
                    if (K.out_q4v) {
                        k_nc_lm_head_q4_preq_top2<<<n_blk, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, K.out_q4v, K.out_q4s,
                            K.logits, (int32_t *) (K.logits + n_blk), K.logits + 2 * n_blk, D, valid, c * nvl);
                    } else {
                        k_nc_lm_head_q8_preq_top2<<<n_blk, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, K.out_qv, K.out_qs,
                            K.logits, (int32_t *) (K.logits + n_blk), K.logits + 2 * n_blk, D, valid, c * nvl);
                    }
                }
                if constexpr (TP == 4) {
                    if (use_p2p_am) {
                        k_nc_mtp_top2_p2p_step<<<1, 256, 0, K.st>>>(
                            K.logits, (const int32_t *) (K.logits + n_blk), K.logits + 2 * n_blk, n_blk,
                            K.am_in[0], K.am_in[1], K.am_flag[0], K.am_flag[1],
                            C[c ^ 1].am_in[0], C[c ^ 1].am_flag[0],
                            C[c ^ 3].am_in[1], C[c ^ 3].am_flag[1],
                            K.meta_d, K.toks_d, (c == 0) ? K.mtp_out_d : nullptr);
                        hipGraph_t g = nullptr;
                        NC_CHECK(hipStreamEndCapture(K.st, &g));
                        NC_CHECK(hipGraphInstantiate(sparse ? &K.mtp_exec_sparse : &K.mtp_exec, g, nullptr, nullptr, 0));
                        NC_CHECK(hipGraphDestroy(g));
                        continue;
                    }
                }
                k_nc_top2_reduce<<<1, 256, 0, K.st>>>(
                    K.logits, (const int32_t *) (K.logits + n_blk), K.logits + 2 * n_blk, n_blk, K.argmax_v, K.argmax_i);
                NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, 2 * sizeof(float), hipMemcpyDeviceToHost, K.st));
                NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(K.st, &g));
                NC_CHECK(hipGraphInstantiate(sparse ? &K.mtp_exec_sparse : &K.mtp_exec, g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
        }
        const uint32_t base = ar_seq; ar_seq = base + 8u;
        const uint32_t aseq = use_p2p_am ? (++am_seq) : 0u;
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            int32_t * mh = K.next_meta_h();
            mh[0] = tok; mh[1] = p_mtp; mh[2] = (int32_t) base;
            mh[3] = -1; mh[4] = (int32_t) aseq; mh[5] = 0;
            NC_CHECK(hipMemcpyAsync(K.meta_d, mh, 6 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipGraphLaunch(sparse ? K.mtp_exec_sparse : K.mtp_exec, K.st));
        }
        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        if (use_p2p_am) {
            const uint2 mo = *C[0].mtp_out_h;
            if (out_gap) { float g = 0.0f; memcpy(&g, &mo.y, sizeof(float)); *out_gap = g; }
            return (int32_t) mo.x;
        }
        return reduce_tp_argmax(0, out_gap);
    }

    void run_verify_graph(const int32_t * toks, int T, int p0, int32_t * pred_out, bool chained_toks = false,
                          int32_t * last_eng_tok = nullptr, int last_eng_pos = 0, uint32_t deferred_mtp_aseq = 0) {
        const bool sparse = (p0 + T > hp.idx_top_k);
        if (sparse) {
            if (T == 1)      run_multi_tok_graph_t<1, true, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else if (T == 2) run_multi_tok_graph_t<2, true, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else if (T == 3) run_multi_tok_graph_t<3, true, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else if (T == 4) run_multi_tok_graph_t<4, true, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else if (T == 5) run_multi_tok_graph_t<5, true, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else             run_multi_tok_graph_t<6, true, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
        } else {
            if (T == 1)      run_multi_tok_graph_t<1, false, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else if (T == 2) run_multi_tok_graph_t<2, false, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else if (T == 3) run_multi_tok_graph_t<3, false, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else if (T == 4) run_multi_tok_graph_t<4, false, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else if (T == 5) run_multi_tok_graph_t<5, false, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
            else             run_multi_tok_graph_t<6, false, false>(toks, p0, nullptr, nullptr, pred_out, chained_toks, false, last_eng_tok, last_eng_pos, {}, {}, deferred_mtp_aseq);
        }
    }

    // Zero-inter-draft-sync chained MTP draft + verify with lossless top1-top2 logit-gap early stopping.
    // Returns actual_k in [1, mtp_k] (number of drafted tokens verified; T_actual = actual_k + 1).
    int run_mtp_draft_and_verify(int32_t tok0, int mtp_k, int p0, int32_t * draft_out, int32_t * pred_out, float gap_override = -1.0f) {
        const int p_mtp0 = p0 - 1;
        const float gap_thr = (gap_override >= 0.0f) ? gap_override : mtp_draft_gap();
        const float cump_thr = mtp_draft_cump();
        const bool use_early_stop = (cump_thr > 0.0f || gap_thr > 0.0f);
        const bool has_idx = (!has_eagle3 && C[0].ly[hp.n_layer].idx_q_b.v != nullptr);
        const bool sparse0 = (p_mtp0 >= hp.idx_top_k && has_idx);
        const bool sparse_end = ((p_mtp0 + mtp_k - 1) >= hp.idx_top_k && has_idx);
        const bool have_mtp = ((sparse0 ? C[0].mtp_exec_sparse : C[0].mtp_exec) != nullptr);
        static const bool use_chain = (!getenv("QZ_NC_CHAIN") || atoi(getenv("QZ_NC_CHAIN")) != 0);
        static const bool cfg_mbox_eng = (!getenv("QZ_NC_MBOX_ENG") || atoi(getenv("QZ_NC_MBOX_ENG")) != 0);
        static const bool cfg_p2p_am   = (!getenv("QZ_NC_P2P_AM")   || atoi(getenv("QZ_NC_P2P_AM"))   != 0);
        const bool use_mbox_eng = (cfg_mbox_eng && engram.enabled && hp.n_layer > 1 &&
                                   TP == 4 && qz_link == QZ_LINK_P2P &&
                                   eng_dec_mbox_h != nullptr && C[0].eng_dec_mbox_d != nullptr);
        const bool use_p2p_am   = (cfg_p2p_am && TP == 4 && qz_link == QZ_LINK_P2P &&
                                   C[0].mtp_out_d != nullptr && C[0].mtp_out_h != nullptr);
        const bool can_chain = (use_chain && TP == 4 && qz_link == QZ_LINK_P2P && sparse0 == sparse_end && have_mtp);
        static const bool mtp_prof = (getenv("QZ_NC_MTP_PROF") && atoi(getenv("QZ_NC_MTP_PROF")) != 0);
        cancel_engram_prefetch();
        invalidate_dec_meta();
        if (!can_chain) {
            draft_out[0] = tok0;
            int actual_k = 0;
            float cum_p = 1.0f;
            for (int d = 0; d < mtp_k; ++d) {
                float gap = 1e30f;
                draft_out[d + 1] = run_mtp_draft(draft_out[d], p_mtp0 + d, &gap);
                actual_k = d + 1;
                if (d + 1 < mtp_k && use_early_stop) {
                    if (cump_thr > 0.0f) {
                        cum_p *= 1.0f / (1.0f + std::exp(-gap));
                        if (cum_p < cump_thr) break;
                    } else if (gap < gap_thr) {
                        break;
                    }
                }
            }
            if (engram.enabled && hp.n_layer <= 1) upload_engram_tokens(draft_out, p0, actual_k + 1);
            run_verify_graph(draft_out, actual_k + 1, p0, pred_out, false);
            return actual_k;
        }
        const auto tp0 = mtp_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint32_t base = ar_seq;
        ar_seq = base + (uint32_t) (8 * mtp_k);
        const uint32_t aseq0 = use_p2p_am ? (am_seq + 1u) : 0u;
        if (use_p2p_am) am_seq += (uint32_t) mtp_k;
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            int32_t * mh = K.next_meta_h();
            K.toks_h[0] = tok0;
            mh[0] = tok0; mh[1] = p_mtp0; mh[2] = (int32_t) base;
            mh[3] = 0; mh[4] = (int32_t) aseq0; mh[5] = 0;
            NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipMemcpyAsync(K.meta_d, mh, 6 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
        }
        uint8_t * eng_dst_base = use_mbox_eng ? (eng_dec_mbox_h + 64) : eng_pkt_slot(0);
        int actual_k = 0;
        float cum_p = 1.0f;
        draft_out[0] = tok0;
        bool have_all_host_drafts = true;
        uint32_t deferred_aseq = 0;
        for (int d = 0; d < mtp_k; ++d) {
            const uint32_t aseq = use_p2p_am ? (aseq0 + (uint32_t) d) : (++am_seq);
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                NC_CHECK(hipGraphLaunch(sparse0 ? K.mtp_exec_sparse : K.mtp_exec, K.st));
            }
            // Overlap CPU Engram lookup for slot d with GPU MTP draft step d!
            if (engram.enabled) {
                engram.prepare_tokens(
                    &draft_out[d], p0 + d, 1,
                    eng_dst_base + (size_t) d * NC_ENG_PKT_BYTES);
            }
            if (use_p2p_am) {
                const bool is_last_step = (d + 1 == mtp_k);
                const bool sp_last = (p0 + mtp_k + 1 > hp.idx_top_k);
                const bool can_defer_last = (is_last_step && use_mbox_eng && engram.enabled && hp.n_layer > 1 &&
                                             (sp_last ? C[0].ver_exec_sparse[mtp_k + 1] : C[0].ver_exec[mtp_k + 1]) != nullptr);
                if (can_defer_last) {
                    // Zero-bubble Draft->Verify: enqueue ver_exec immediately on GPU streams while final draft runs,
                    // then spin on mtp_out_h and fill the final Engram mailbox slot overlapped with GPU Layer 0!
                    deferred_aseq = aseq;
                    actual_k = d + 1;
                    break;
                }
                const bool need_step_res = (engram.enabled || (d + 1 < mtp_k && use_early_stop));
                if (need_step_res) {
                    bool got = false;
                    if (cfg_spin_sync_on()) {
                        const uint32_t * seq_p = (const uint32_t *) (C[0].mtp_out_h + 1);
                        for (int sp = 0; sp < 1000000; ++sp) {
                            if (__atomic_load_n(seq_p, __ATOMIC_ACQUIRE) >= aseq) { got = true; break; }
                            host_cpu_pause();
                        }
                    }
                    if (!got) {
                        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
                    }
                    const uint2 mo = C[0].mtp_out_h[0];
                    draft_out[d + 1] = (int32_t) mo.x;
                    actual_k = d + 1;
                    if (d + 1 < mtp_k && use_early_stop) {
                        float gap = 0.0f;
                        memcpy(&gap, &mo.y, sizeof(float));
                        if (cump_thr > 0.0f) {
                            cum_p *= 1.0f / (1.0f + std::exp(-gap));
                            if (cum_p < cump_thr) break;
                        } else if (gap < gap_thr) {
                            break;
                        }
                    }
                } else {
                    have_all_host_drafts = false;
                    actual_k = d + 1;
                }
            } else {
                have_all_host_drafts = false;
                for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c];
                    k_nc_mtp_p2p_argmax_step<<<1, 1, 0, K.st>>>(
                        K.argmax_v, K.argmax_i,
                        K.am_in[0], K.am_in[1], K.am_flag[0], K.am_flag[1],
                        C[c ^ 1].am_in[0], C[c ^ 1].am_flag[0],
                        C[c ^ 3].am_in[1], C[c ^ 3].am_flag[1],
                        aseq, K.meta_d, K.toks_d + d + 1);
                }
                actual_k = d + 1;
                if (engram.enabled || (d + 1 < mtp_k && use_early_stop)) {
                    float gap = 0.0f;
                    draft_out[d + 1] = reduce_tp_argmax(0, (d + 1 < mtp_k && use_early_stop) ? &gap : nullptr);
                    if (d + 1 < mtp_k && use_early_stop) {
                        if (cump_thr > 0.0f) {
                            cum_p *= 1.0f / (1.0f + std::exp(-gap));
                            if (cum_p < cump_thr) break;
                        } else if (gap < gap_thr) {
                            break;
                        }
                    }
                }
            }
        }
        if (!have_all_host_drafts) {
            on(0);
            NC_CHECK(hipMemcpyAsync(C[0].toks_h + 1, C[0].toks_d + 1, (size_t) actual_k * sizeof(int32_t), hipMemcpyDeviceToHost, C[0].st));
        }
        const int T_act = actual_k + 1;
        const bool sp_act = (p0 + T_act > hp.idx_top_k);
        if (!(sp_act ? C[0].ver_exec_sparse[T_act] : C[0].ver_exec[T_act])) {
            for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        }
        if (engram.enabled && hp.n_layer <= 1) {
            engram.prepare_tokens(
                &draft_out[actual_k], p0 + actual_k, 1,
                eng_pkt_slot(0) + (size_t) actual_k * NC_ENG_PKT_BYTES);
            upload_engram_h2d(T_act, 0);
        }
        const auto tp1 = mtp_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        run_verify_graph(nullptr, T_act, p0, pred_out, true,
                         (engram.enabled && hp.n_layer > 1) ? &draft_out[actual_k] : nullptr, p0 + actual_k, deferred_aseq);
        if (mtp_prof) {
            const auto tp2 = std::chrono::steady_clock::now();
            static int p_cnt = 0;
            static double s_dr = 0, s_ver = 0;
            static int s_k = 0;
            s_dr += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            s_ver += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
            s_k += actual_k;
            if (++p_cnt % 64 == 0) {
                fprintf(stderr, "mtp_prof(64 rnds): avg_k=%.2f | draft=%.3f ms/rnd (%.3f ms/tok) | verify=%.3f ms/rnd | tot=%.3f ms/rnd\n",
                        (double) s_k / 64.0, s_dr / 64.0, s_dr / std::max(1, s_k), s_ver / 64.0, (s_dr + s_ver) / 64.0);
                s_dr = s_ver = 0; s_k = 0;
            }
        }
        draft_out[0] = tok0;
        if (!have_all_host_drafts) {
            for (int d = 0; d < actual_k; ++d) draft_out[d + 1] = C[0].toks_h[d + 1];
        }
        return actual_k;
    }

    // Commit k_last (0..T-1): rollback GDP snapshots if k_last < T-1, populate exact blk.40 KV slots
    // [cur_pos .. cur_pos + k_last - 1] from K.mtp_h[0..k_last-1] + K.toks_d[1..k_last], and move K.mtp_h[k_last] -> K.mtp_h[0]!
    void mtp_commit(int k_last, int T, int cur_pos, int new_pos) {
        static const bool use_graph_commit = (!getenv("QZ_NC_GRAPH_COMMIT") || atoi(getenv("QZ_NC_GRAPH_COMMIT")) != 0);
        const int D = hp.n_embd;
        const int ml_idx = hp.n_layer;
        const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);
        const int st_f4 = (h_ssm_loc * 128 * 64) >> 2;
        const int ch_f4 = (3 * conv_c) >> 2;
        const bool need_restore = (k_last + 1 < T && C[0].n_recr_layers > 0);
        if (!need_restore && k_last <= 0) {
            pos_cur = new_pos;
            dec_meta_valid = false;
            return;
        }
        if (use_graph_commit && k_last >= 0 && k_last < NC_MTP_MAX_T && (k_last == 0 || cur_pos + k_last <= capacity)) {
            const int r_key = need_restore ? 1 : 0;
            if (!C[0].commit_exec[k_last][r_key]) {
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c];
                    NC_CHECK(hipStreamBeginCapture(K.st, hipStreamCaptureModeRelaxed));
                    if (need_restore && K.n_recr_layers > 0) {
                        k_nc_gdp_restore_snap<<<K.n_recr_layers * 8, 256, 0, K.st>>>(
                            K.ssm_st_ptrs_d, K.snap_st_ptrs_d, K.conv_hist_ptrs_d, K.snap_ch_ptrs_d,
                            K.n_recr_layers, k_last, st_f4, ch_f4);
                    }
                    if (k_last > 0) {
                        const auto & ml = K.ly[ml_idx];
                        const bool need_ik = (!has_eagle3 && ml.ik_qv != nullptr && K.ikc_q8[ml_idx] != nullptr);
                        const int n_kv = ml.wk.N + ml.wv.N + (need_ik ? ml.idx_k.N : 0);
                        auto cap_commit_q8 = [&](auto tag_k) {
                            constexpr int KL = decltype(tag_k)::value;
                            k_nc_mtp_eh_norm_q8<false><<<KL, 384, 0, K.st>>>(
                                (const uint16_t *) K.tok_embd.v, K.toks_d + 1, K.mtp_h,
                                ml.nextn_enorm, ml.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                            if (ml.eh_proj_q4v) {
                                k_nc_ver_gemv_q4_rpb8<KL, false><<<(D + 7) / 8, 256, 0, K.st>>>(
                                    K.aq_eh, K.as_eh, ml.eh_proj_q4v, ml.eh_proj_q4s, K.cur, 2 * D, D);
                            } else {
                                k_nc_ver_gemv_q8_rpb4<KL, false, false><<<D / 4, 256, 0, K.st>>>(
                                    K.aq_eh, K.as_eh, ml.eh_proj_qv, ml.eh_proj_qs, K.cur, 2 * D, D);
                            }
                            k_nc_mtp_norm1_q8_batch<<<KL, 384, 0, K.st>>>(
                                K.cur, ml.attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
                            k_nc_ver_att_qkv_q8_rpb4<KL><<<(n_kv + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, D,
                                nullptr, nullptr, nullptr, 0,
                                ml.wk_qv, ml.wk_qs, K.k_buf, ml.wk.N,
                                ml.wv_qv, ml.wv_qs, K.v_buf, ml.wv.N,
                                need_ik ? ml.ik_qv : nullptr, need_ik ? ml.ik_qs : nullptr, K.idx_k, need_ik ? ml.idx_k.N : 0,
                                (KL == 1 && kv_sharded) ? (K.meta_d + 1) : nullptr, c);
                            if (need_ik)
                                k_nc_layernorm<<<KL, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, KL);
                            k_nc_kv_store<<<KL, 256, 0, K.st>>>(
                                K.k_buf, K.v_buf, need_ik ? K.idx_k : nullptr,
                                nullptr, nullptr, need_ik ? K.ikc[ml_idx] : nullptr,
                                0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, KL,
                                K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx],
                                kv_sharded ? c : 0, kv_sharded ? TP : 1, K.ptab_d);
                        };
                        if (k_last == 1)      cap_commit_q8(std::integral_constant<int, 1>{});
                        else if (k_last == 2) cap_commit_q8(std::integral_constant<int, 2>{});
                        else if (k_last == 3) cap_commit_q8(std::integral_constant<int, 3>{});
                        else if (k_last == 4) cap_commit_q8(std::integral_constant<int, 4>{});
                        else                  cap_commit_q8(std::integral_constant<int, 5>{});
                        k_nc_copy_f32_vec<<<1, 256, 0, K.st>>>(K.mtp_h, K.mtp_h + (size_t) k_last * D, D);
                    }
                    hipGraph_t g = nullptr;
                    NC_CHECK(hipStreamEndCapture(K.st, &g));
                    NC_CHECK(hipGraphInstantiate(&K.commit_exec[k_last][r_key], g, nullptr, nullptr, 0));
                    NC_CHECK(hipGraphDestroy(g));
                }
            }
            const bool need_p0_h2d = (k_last > 0 && meta_p0_cur != cur_pos);
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                if (need_p0_h2d) {
                    int32_t * mh = K.next_meta_h();
                    mh[1] = cur_pos;
                    NC_CHECK(hipMemcpyAsync(K.meta_d + 1, mh + 1, sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                }
                NC_CHECK(hipGraphLaunch(K.commit_exec[k_last][r_key], K.st));
            }
            if (need_p0_h2d) meta_p0_cur = cur_pos;
            dec_meta_valid = false;
            pos_cur = new_pos;
            return;
        }
        invalidate_dec_meta();
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            if (k_last + 1 < T && K.n_recr_layers > 0) {
                k_nc_gdp_restore_snap<<<K.n_recr_layers * 8, 256, 0, K.st>>>(
                    K.ssm_st_ptrs_d, K.snap_st_ptrs_d, K.conv_hist_ptrs_d, K.snap_ch_ptrs_d,
                    K.n_recr_layers, k_last, st_f4, ch_f4);
            }
            if (k_last > 0) {
                // Fill exact blk.40 KV slots cur_pos .. cur_pos + k_last - 1 so blk.40 never skips slots!
                const auto & ml = K.ly[ml_idx];
                if (cur_pos + k_last <= capacity) {
                    const bool need_ik = (!has_eagle3 && ml.ik_qv != nullptr && K.ikc_q8[ml_idx] != nullptr);
                    const int n_kv = ml.wk.N + ml.wv.N + (need_ik ? ml.idx_k.N : 0);
                    auto run_commit_q8 = [&](auto tag_k) {
                        constexpr int KL = decltype(tag_k)::value;
                        k_nc_mtp_eh_norm_q8<false><<<KL, 384, 0, K.st>>>(
                            (const uint16_t *) K.tok_embd.v, K.toks_d + 1, K.mtp_h,
                            ml.nextn_enorm, ml.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                        k_nc_ver_gemv_q8_rpb4<KL, false, false><<<D / 4, 256, 0, K.st>>>(
                            K.aq_eh, K.as_eh, ml.eh_proj_qv, ml.eh_proj_qs, K.cur, 2 * D, D);
                        k_nc_mtp_norm1_q8_batch<<<KL, 384, 0, K.st>>>(
                            K.cur, ml.attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
                        k_nc_ver_att_qkv_q8_rpb4<KL><<<(n_kv + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, D,
                            nullptr, nullptr, nullptr, 0,
                            ml.wk_qv, ml.wk_qs, K.k_buf, ml.wk.N,
                            ml.wv_qv, ml.wv_qs, K.v_buf, ml.wv.N,
                            need_ik ? ml.ik_qv : nullptr, need_ik ? ml.ik_qs : nullptr, K.idx_k, need_ik ? ml.idx_k.N : 0);
                        if (need_ik)
                            k_nc_layernorm<<<KL, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, KL);
                        k_nc_kv_store<<<KL, 256, 0, K.st>>>(
                            K.k_buf, K.v_buf, need_ik ? K.idx_k : nullptr,
                            nullptr, nullptr, need_ik ? K.ikc[ml_idx] : nullptr,
                            cur_pos, nullptr, hp.head_dim, hp.idx_head_dim, KL,
                            K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx], kv_sharded ? c : 0, kv_sharded ? TP : 1, K.ptab_d);
                    };
                    if (k_last == 1)      run_commit_q8(std::integral_constant<int, 1>{});
                    else if (k_last == 2) run_commit_q8(std::integral_constant<int, 2>{});
                    else if (k_last == 3) run_commit_q8(std::integral_constant<int, 3>{});
                    else if (k_last == 4) run_commit_q8(std::integral_constant<int, 4>{});
                    else                  run_commit_q8(std::integral_constant<int, 5>{});
                }
                NC_CHECK(hipMemcpyAsync(K.mtp_h, K.mtp_h + (size_t) k_last * D, (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, K.st));
            }
        }
        pos_cur = new_pos;
    }

    // Forward pass for m tokens (1 <= m <= M_MAX) starting at position p0; returns greedy argmax of last token if want_logits.
    int forward_chunk(const int32_t * toks, int m, int p0, bool want_logits,
                      const float * const * img_embd = nullptr, const int32_t * irow_host = nullptr,
                      bool need_mtp = true,
                      const int32_t * next_toks = nullptr, int next_p0 = 0, int next_m = 0,
                      const int32_t * next_irow = nullptr) {
        const int D = hp.n_embd;
        const bool has_img = (img_embd != nullptr && irow_host != nullptr);
        const bool do_prof = (m == 1 && want_logits && prof_left > 0 && p0 >= 40) ||
                             (m >= 64 && pf_prof_left > 0);
        if (m >= 64 && pf_prof_left > 0) --pf_prof_left;
        if constexpr (TP == 4) {
            static const bool no_graphs = (getenv("QZ_NO_GRAPHS") && atoi(getenv("QZ_NO_GRAPHS")) != 0);
            if (!has_img && !do_prof && qz_link == QZ_LINK_P2P && m == 1 && want_logits && !(need_mtp && p0 > 0 && has_mtp())) {
                if (!no_graphs) return run_decode_graph(toks[0], p0, p0 >= hp.idx_top_k);
            }
            invalidate_dec_meta();
            // Fast captured Verify-Graph path for short 1..6-token tail chunks (e.g. post-[/INST]/[/TOOL_RESULTS] tail_cut & warm hits!)
            if (!no_graphs && !has_img && !do_prof && !has_lora && qz_link == QZ_LINK_P2P &&
                want_logits && m >= 1 && m <= NC_MTP_MAX_T && has_mtp() &&
                (p0 >= hp.idx_top_k) == (p0 + m > hp.idx_top_k) &&
                (m == 1 || ((p0 + m > hp.idx_top_k) ? C[0].ver_exec_sparse[m] : C[0].ver_exec[m]) != nullptr)) {
                cancel_engram_prefetch();
                if (need_mtp && p0 > 0 && p0 - 1 < capacity) {
                    const int ml_idx = hp.n_layer;
                    for (int c = 0; c < TP; ++c) {
                        on(c);
                        auto & K = C[c];
                        const auto & ml = K.ly[ml_idx];
                        const bool need_ik = (!has_eagle3 && ml.ik_qv != nullptr && K.ikc_q8[ml_idx] != nullptr);
                        K.toks_h[0] = toks[0];
                        NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, sizeof(int32_t), hipMemcpyHostToDevice, K.st));
                        const int n_kv = ml.wk.N + ml.wv.N + (need_ik ? ml.idx_k.N : 0);
                        k_nc_mtp_eh_norm_q8<false><<<1, 384, 0, K.st>>>(
                            (const uint16_t *) K.tok_embd.v, K.toks_d, K.mtp_h,
                            ml.nextn_enorm, ml.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                        k_nc_ver_gemv_q8_rpb4<1, false, false><<<D / 4, 256, 0, K.st>>>(
                            K.aq_eh, K.as_eh, ml.eh_proj_qv, ml.eh_proj_qs, K.cur, 2 * D, D);
                        k_nc_mtp_norm1_q8_batch<<<1, 384, 0, K.st>>>(
                            K.cur, ml.attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
                        k_nc_ver_att_qkv_q8_rpb4<1><<<(n_kv + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, D,
                            nullptr, nullptr, nullptr, 0,
                            ml.wk_qv, ml.wk_qs, K.k_buf, ml.wk.N,
                            ml.wv_qv, ml.wv_qs, K.v_buf, ml.wv.N,
                            need_ik ? ml.ik_qv : nullptr, need_ik ? ml.ik_qs : nullptr, K.idx_k, need_ik ? ml.idx_k.N : 0);
                        if (need_ik)
                            k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                        k_nc_kv_store<<<1, 256, 0, K.st>>>(
                            K.k_buf, K.v_buf, need_ik ? K.idx_k : nullptr,
                            nullptr, nullptr, need_ik ? K.ikc[ml_idx] : nullptr,
                            p0 - 1, nullptr, hp.head_dim, hp.idx_head_dim, 1,
                            K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx],
                            kv_sharded ? c : 0, kv_sharded ? TP : 1, K.ptab_d);
                    }
                }
                if (engram.enabled && hp.n_layer <= 1) upload_engram_tokens(toks, p0, m);
                int32_t pred[NC_MTP_MAX_T] = {};
                run_verify_graph(toks, m, p0, pred, false);
                if (need_mtp) {
                    mtp_commit(m - 1, m, p0, p0 + m);
                } else {
                    pos_cur = p0 + m;
                }
                return pred[m - 1];
            }
        }
        struct prof_t {
            std::vector<std::pair<int, hipEvent_t>> evs;
            hipEvent_t e_start = nullptr;
            double t[20] = {};
            int dev0 = 0;
            hipStream_t st0 = nullptr;
            bool on = false;
            ~prof_t() {
                if (e_start) { (void) hipSetDevice(dev0); (void) hipEventDestroy(e_start); }
                for (auto & kv : evs) { (void) hipSetDevice(dev0); (void) hipEventDestroy(kv.second); }
            }
            void init(int d, hipStream_t s, bool en) {
                dev0 = d; st0 = s; on = en;
                if (!on) return;
                evs.reserve(512);
                (void) hipSetDevice(dev0);
                (void) hipEventCreate(&e_start);
                (void) hipEventRecord(e_start, st0);
            }
            void mark(int idx) {
                if (!on) return;
                (void) hipSetDevice(dev0);
                hipEvent_t e = nullptr;
                (void) hipEventCreate(&e);
                (void) hipEventRecord(e, st0);
                evs.push_back({idx, e});
            }
            void dump(int pos) {
                if (!on || evs.empty()) return;
                (void) hipSetDevice(dev0);
                (void) hipEventSynchronize(evs.back().second);
                hipEvent_t prev = e_start;
                for (auto & kv : evs) {
                    float ms = 0.0f;
                    (void) hipEventElapsedTime(&ms, prev, kv.second);
                    t[kv.first] += ms;
                    prev = kv.second;
                }
                double tot = 0;
                for (int i = 0; i < 20; ++i) tot += t[i];
                fprintf(stderr,
                    "nc_prof pos=%d total=%.2fms | emb=%.2f hc=%.2f gdp_mv=%.2f gdp_op=%.2f att_mv=%.2f att_op=%.2f "
                    "ar_mix=%.2f router=%.2f lat_dn=%.2f moe_up=%.2f moe_dn=%.2f shexp=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f "
                    "| sp[dsa=%.2f qsc=%.2f mqa=%.2f mrg=%.2f]\n",
                    pos, tot, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12], t[13], t[14], t[15],
                    t[16], t[17], t[18], t[19]);
            }
        } P;
        if (do_prof) { if (m == 1) --prof_left; P.init(C[0].dev, C[0].st, true); }
        invalidate_dec_meta();
        const bool use_pingpong = ((TP == 4 || TP == 2) && qz_link == QZ_LINK_P2P && m >= 512);
        const int m0_split = use_pingpong ? (((m + 1) / 2 + 15) & ~15) : 0;

        // Overlap CPU/SATA Engram lookup with Layer 0 + double-buffered cross-chunk lookahead across Layers 1..39!
        int cur_eng_slot = 0;
        bool eng_async_cur = false;
        if (engram.enabled) {
            if (eng_pf_valid && eng_pf_p0 == p0 && eng_pf_m == m) {
                cur_eng_slot = eng_pf_slot;
                eng_pf_valid = false;
                eng_async_cur = true;
            } else {
                cancel_engram_prefetch();
                if (m >= 64 && eng_pf_thr.joinable()) {
                    cur_eng_slot = 0;
                    launch_engram_prefetch(toks, p0, m, m0_split, cur_eng_slot, has_img ? irow_host : nullptr);
                    eng_pf_valid = false;
                    eng_async_cur = true;
                } else {
                    upload_engram_tokens(toks, p0, m, has_img ? irow_host : nullptr);
                }
            }
        }
        auto flush_engram_mb = [&](int off, int len) {
            if (!eng_async_cur) return;
            const bool is_last_mb = (off + len >= m);
            if (use_pingpong && off == 0 && !is_last_mb) {
                wait_engram_prefetch(/*mb0_only=*/true);
                upload_engram_h2d_range(0, len, cur_eng_slot);
            } else {
                wait_engram_prefetch(/*mb0_only=*/false);
                upload_engram_h2d_range(off, len, cur_eng_slot);
                eng_async_cur = false;
                if (next_toks != nullptr && next_m >= 64 && eng_pf_thr.joinable()) {
                    const bool nxt_pp = ((TP == 4 || TP == 2) && qz_link == QZ_LINK_P2P && next_m >= 512);
                    const int nxt_m0 = nxt_pp ? (((next_m + 1) / 2 + 15) & ~15) : 0;
                    launch_engram_prefetch(next_toks, next_p0, next_m, nxt_m0, cur_eng_slot ^ 1, next_irow);
                }
            }
        };
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            memcpy(K.toks_h, toks, (size_t) m * sizeof(int32_t));
            NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, (size_t) m * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            if (has_img) {
                memcpy(K.irow_h, irow_host, (size_t) m * sizeof(int32_t));
                NC_CHECK(hipMemcpyAsync(K.irow_d, K.irow_h, (size_t) m * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            }
            k_nc_embd_init_bf16<<<m, 256, 0, K.st>>>((const uint16_t *) K.tok_embd.v, K.toks_d, K.streams, D, m,
                                                     has_img ? img_embd[c] : nullptr, has_img ? K.irow_d : nullptr);
        }
        P.mark(0);

        float * upd_ptrs[TP], * peer_ptrs[TP], * r_ptrs[TP], * rp_ptrs[TP];
        for (int c = 0; c < TP; ++c) {
            upd_ptrs[c] = C[c].upd; peer_ptrs[c] = C[c].peer_buf;
            r_ptrs[c] = C[c].routed; rp_ptrs[c] = C[c].routed_peer;
        }

        auto run_wo_pf = [&](int c, const nc_layer & l, float * upd_mb, int len, bool fuse_out_q8 = false) {
            auto & K = C[c];
            if (len >= 128 && l.wo_r8 && (l.wo.K & 63) == 0)
                gemm_w8a8_pf(c, K.attn_out, l.wo_r8, l.wo_rs, upd_mb, len, l.wo.K, D, fuse_out_q8);
            else if (len >= 128 && l.wo_qv && (l.wo.K & 63) == 0)
                gemm_q8_g32_pf(c, K.attn_out, l.wo_qv, l.wo_qs, upd_mb, len, l.wo.K, D, false);
            else
                gemm(c, K.attn_out, l.wo, upd_mb, len);
            if (l.lora_wo) l.lora_wo.apply_f32(K.attn_out, upd_mb, K.lora_h, len, K.st);
        };

        auto run_dsa_pf = [&](int c, int il, int p0_mb, int len, int kv_rank, int kv_tp) {
            auto & K = C[c];
            const int top_k_loc = hp.idx_top_k / kv_tp;
            const int gmax = p0_mb + len - 1;
            const int n_vis_max = (kv_tp > 1) ? ((gmax >= kv_rank) ? ((gmax - kv_rank) / kv_tp + 1) : 0) : (gmax + 1);
            if (n_vis_max <= top_k_loc) return;
            if (K.ikc_q8[il] != nullptr && len <= 16) {
                const size_t ldc_max = (size_t) ((n_vis_max + 63) & ~63);
                const int B_Q = std::max(1, std::min(len, (int) ((K.dsa_cap * 2ULL) / ldc_max)));
                uint16_t * scores_strip = (uint16_t *) K.dsa_scores;
                for (int r0 = 0; r0 < len; r0 += B_Q) {
                    const int nb = std::min(B_Q, len - r0);
                    const int gp_end = p0_mb + r0 + nb - 1;
                    const int n_vis_b = (kv_tp > 1) ? ((gp_end >= kv_rank) ? ((gp_end - kv_rank) / kv_tp + 1) : 0) : (gp_end + 1);
                    if (n_vis_b <= top_k_loc) continue;
                    const int ldc = (n_vis_b + 63) & ~63;
                    k_nc_dsa_score_q8_pf16<<<dim3((n_vis_b + 31) / 32, (nb + 15) / 16), 256, 0, K.st>>>(
                        K.idx_q + (size_t) r0 * hp.idx_n_head * hp.idx_head_dim,
                        K.idx_w + (size_t) r0 * hp.idx_n_head,
                        K.ikc_q8[il], K.ikc_qs[il], scores_strip,
                        p0_mb + r0, n_vis_b, ldc, nb, kv_rank, kv_tp, K.ptab_d);
                    k_nc_dsa_topk<<<nb, 256, 0, K.st>>>(
                        scores_strip, K.dsa_sel + (size_t) r0 * top_k_loc, p0_mb + r0, ldc, top_k_loc, nb, kv_rank, kv_tp);
                }
            } else if (K.ikc_q8[il] != nullptr && hp.idx_head_dim == 128) {
                k_nc_quant_row_i8<false><<<len * hp.idx_n_head, 256, 0, K.st>>>(
                    K.idx_q, K.pf_Ag, K.pf_sag, hp.idx_head_dim);
                const size_t ldc_max = (size_t) ((n_vis_max + 63) & ~63);
                const int B_Q = std::max(1, std::min(256, (int) ((K.dsa_cap * 2ULL) / (5ULL * ldc_max))));
                uint16_t * scores_strip = (uint16_t *) K.dsa_scores;
                __half * dots_f16 = (__half *) (scores_strip + (size_t) B_Q * ldc_max);
                for (int r0 = 0; r0 < len; r0 += B_Q) {
                    const int nb = std::min(B_Q, len - r0);
                    const int gp_end = p0_mb + r0 + nb - 1;
                    const int n_vis_b = (kv_tp > 1) ? ((gp_end >= kv_rank) ? ((gp_end - kv_rank) / kv_tp + 1) : 0) : (gp_end + 1);
                    if (n_vis_b <= top_k_loc) continue;
                    const int ldc = (n_vis_b + 63) & ~63;
                    const int m_q = nb * hp.idx_n_head;
                    const dim3 grid((n_vis_b + 127) / 128, (m_q + 127) / 128);
                    k_nc_pf_dsa_w8a8<<<grid, 256, 0, K.st>>>(
                        K.pf_Ag + (size_t) r0 * hp.idx_n_head * 128,
                        K.pf_sag + (size_t) r0 * hp.idx_n_head, m_q,
                        K.ikc_q8[il], K.ikc_qs[il], n_vis_b, ldc, dots_f16, K.ptab_d, kv_tp);
                    k_nc_dsa_reduce4<<<dim3(((n_vis_b + 3) / 4 + 255) / 256, nb), 256, 0, K.st>>>(
                        dots_f16, K.idx_w + (size_t) r0 * hp.idx_n_head, scores_strip, p0_mb + r0, n_vis_b, ldc, nb, kv_rank, kv_tp);
                    k_nc_dsa_topk<<<nb, 256, 0, K.st>>>(
                        scores_strip, K.dsa_sel + (size_t) r0 * top_k_loc, p0_mb + r0, ldc, top_k_loc, nb, kv_rank, kv_tp);
                }
            } else if (K.rb && K.ikc[il] != nullptr) {
                const int n_iq = len * hp.idx_n_head * hp.idx_head_dim;
                k_nc_f32_to_f16<<<((n_iq >> 2) + 255) / 256, 256, 0, K.st>>>(K.idx_q, (__half *) K.a_bf16, n_iq);
                const __half * iq_f16 = (const __half *) K.a_bf16;
                const size_t ldc_max = (size_t) ((n_vis_max + 63) & ~63);
                const int B_Q = std::max(1, std::min(256, (int) ((K.dsa_cap * 2ULL) / (5ULL * ldc_max))));
                uint16_t * scores_strip = (uint16_t *) K.dsa_scores;
                __half * dots_f16 = (__half *) (scores_strip + (size_t) B_Q * ldc_max);
                const __half * ikc_src = linear_ikc(c, il, n_vis_max);
                const float alpha = 1.0f, beta = 0.0f;
                for (int r0 = 0; r0 < len; r0 += B_Q) {
                    const int nb = std::min(B_Q, len - r0);
                    const int gp_end = p0_mb + r0 + nb - 1;
                    const int n_vis_b = (kv_tp > 1) ? ((gp_end >= kv_rank) ? ((gp_end - kv_rank) / kv_tp + 1) : 0) : (gp_end + 1);
                    if (n_vis_b <= top_k_loc) continue;
                    const int ldc = (n_vis_b + 63) & ~63;
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    n_vis_b, nb * hp.idx_n_head, hp.idx_head_dim, &alpha,
                                    ikc_src, rocblas_datatype_f16_r, hp.idx_head_dim,
                                    iq_f16 + (size_t) r0 * hp.idx_n_head * hp.idx_head_dim, rocblas_datatype_f16_r, hp.idx_head_dim,
                                    &beta,
                                    dots_f16, rocblas_datatype_f16_r, ldc,
                                    dots_f16, rocblas_datatype_f16_r, ldc,
                                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                    k_nc_dsa_reduce4<<<dim3(((n_vis_b + 3) / 4 + 255) / 256, nb), 256, 0, K.st>>>(
                        dots_f16, K.idx_w + (size_t) r0 * hp.idx_n_head, scores_strip, p0_mb + r0, n_vis_b, ldc, nb, kv_rank, kv_tp);
                    k_nc_dsa_topk<<<nb, 256, 0, K.st>>>(
                        scores_strip, K.dsa_sel + (size_t) r0 * top_k_loc, p0_mb + r0, ldc, top_k_loc, nb, kv_rank, kv_tp);
                }
            }
        };

        // Factored microbatch helpers (shared by single-chunk and 2-microbatch Ping-Pong SDMA overlap!)
        auto run_mixer_mb = [&](int il, int p0_mb, int off, int len, bool need_head_hc, bool cur_preq = false,
                                bool * out_head_sh_preq = nullptr) {
            const bool do_engram = (il == 1 && engram.enabled);
            if (do_engram) { flush_engram_mb(off, len); need_head_hc = true; cur_preq = false; }
            bool head_q0 = false, head_q1 = false;
            if (need_head_hc && D <= 3072 && (D & 63) == 0) {
                const auto & l0 = C[0].ly[il];
                if (len >= 128) {
                    const bool has_qkv_lora = (bool) l0.lora_wq || (bool) l0.lora_wk || (bool) l0.lora_wv;
                    head_q0 = !has_qkv_lora && (
                        (l0.is_recr  && l0.w_qkvgab_r8  && l0.n_qkvgab  <= 4864 && (l0.n_qkvgab  & 3) == 0) ||
                        (!l0.is_recr && l0.w_att_qkv_r8 && l0.n_att_qkv <= 4864 && (l0.n_att_qkv & 3) == 0));
                }
                if (out_head_sh_preq && m >= 128 && !(il == hp.n_layer - 1 && !need_mtp)) {
                    head_q1 = (l0.hc_moe_read != nullptr) && !l0.lora_lat_dn && (l0.w_rtr_lat_r8 != nullptr);
                }
                if (head_q0) cur_preq = true;
            }
            if (out_head_sh_preq && need_head_hc) *out_head_sh_preq = head_q1;
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * streams_mb  = K.streams  + (size_t) off * 3 * D;
                float * cur_mb      = K.cur      + (size_t) off * D;
                float * shortcut_mb = K.shortcut + (size_t) off * D;
                int8_t * sh_q8_mb   = K.shortcut_q8 + (size_t) off * D;
                float  * sh_qs_mb   = K.shortcut_qs + (size_t) off;
                float * upd_mb      = K.upd      + (size_t) off * D;
                if (do_engram) enqueue_engram_layer1(c, off, len);
                if (need_head_hc) {
                    const bool skip_cur = (head_q0 && l.is_recr && !(has_eagle3 && need_mtp && (il == 3 || il == 21)));
                    if (l.hc_moe_read) {
                        k_nc_hc_read2_rmsnorm<<<len, 256, 0, K.st>>>(
                            streams_mb, l.hc_attn_read, l.attn_norm, skip_cur ? nullptr : cur_mb,
                            l.hc_moe_read, l.ffn_pre_exp_norm, head_q1 ? nullptr : shortcut_mb, D, hp.rms_eps, len,
                            head_q0 ? K.pf_Ag : nullptr, head_q0 ? K.pf_sag : nullptr,
                            head_q1 ? sh_q8_mb : nullptr, head_q1 ? sh_qs_mb : nullptr);
                    } else {
                        k_nc_hc_read_rmsnorm<<<len, 256, 0, K.st>>>(
                            streams_mb, l.hc_attn_read, l.attn_norm, skip_cur ? nullptr : cur_mb, D, hp.rms_eps, len,
                            head_q0 ? K.pf_Ag : nullptr, head_q0 ? K.pf_sag : nullptr);
                    }
                    if (c == 0) P.mark(1);
                }
                if (has_eagle3 && need_mtp && (il == 3 || il == 21)) {
                    k_nc_e3_pack_tap_f16<<<len, 256, 0, K.st>>>(
                        cur_mb, K.e3_taps + (size_t) off * 2 * D, len, D, (il == 3) ? 0 : 1, hp.rms_eps);
                }

                if (l.is_recr) {
                    const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);
                    const bool has_qkv_lora = (bool) l.lora_wq || (bool) l.lora_wk || (bool) l.lora_wv;
                    if (!has_qkv_lora && len >= 128 && (l.w_qkvgab_r8 || l.w_qkvgab_qv) && l.n_qkvgab <= 4864 && (D & 63) == 0 && (l.n_qkvgab & 3) == 0) {
                        const int tot_ch = conv_c + h_ssm_loc * 64 + h_ssm_loc + 3 * h_ssm_loc;
                        if (l.w_qkvgab_r8) {
                            gemm_w8a8_pf<__half, false>(c, cur_mb, l.w_qkvgab_r8, l.w_qkvgab_rs, K.c_f16, len, D, l.n_qkvgab, cur_preq);
                            if (c == 0) P.mark(2);
                            k_nc_gdp_conv1d_pf_f16<<<dim3((tot_ch + 255) / 256, len), 256, 0, K.st>>>(
                                K.c_f16, l.n_qkvgab, l.ssm_conv1d, K.conv_hist[il], l.ssm_dt_b, l.ssm_a,
                                K.conv_out, K.g_buf, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min, len);
                            k_nc_gdp_conv_commit_f16<<<(conv_c + 255) / 256, 256, 0, K.st>>>(
                                K.c_f16, l.n_qkvgab, K.conv_hist[il], conv_c, len);
                        } else {
                            gemm_q8_g32_pf(c, cur_mb, l.w_qkvgab_qv, l.w_qkvgab_qs, (float *) K.c_f16, len, D, l.n_qkvgab, false);
                            if (c == 0) P.mark(2);
                            k_nc_gdp_conv1d_pf_f16<float><<<dim3((tot_ch + 255) / 256, len), 256, 0, K.st>>>(
                                (const float *) K.c_f16, l.n_qkvgab, l.ssm_conv1d, K.conv_hist[il], l.ssm_dt_b, l.ssm_a,
                                K.conv_out, K.g_buf, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min, len);
                            k_nc_gdp_conv_commit_f16<float><<<(conv_c + 255) / 256, 256, 0, K.st>>>(
                                (const float *) K.c_f16, l.n_qkvgab, K.conv_hist[il], conv_c, len);
                        }
                    } else if (!has_qkv_lora && len >= 16 && K.rb && l.w_qkvgab && l.n_qkvgab <= 4864) {
                        const int n_a = len * D;
                        k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(cur_mb, (__half *) K.a_bf16, n_a);
                        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        l.n_qkvgab, len, D, &ah,
                                        l.w_qkvgab, rocblas_datatype_f16_r, D,
                                        K.a_bf16, rocblas_datatype_f16_r, D,
                                        &bh,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_qkvgab,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_qkvgab,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        if (c == 0) P.mark(2);
                        const int tot_ch = conv_c + h_ssm_loc * 64 + h_ssm_loc + 3 * h_ssm_loc;
                        k_nc_gdp_conv1d_pf_f16<<<dim3((tot_ch + 255) / 256, len), 256, 0, K.st>>>(
                            K.c_f16, l.n_qkvgab, l.ssm_conv1d, K.conv_hist[il], l.ssm_dt_b, l.ssm_a,
                            K.conv_out, K.g_buf, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min, len);
                        k_nc_gdp_conv_commit_f16<<<(conv_c + 255) / 256, 256, 0, K.st>>>(
                            K.c_f16, l.n_qkvgab, K.conv_hist[il], conv_c, len);
                    } else {
                        gemm(c, cur_mb, l.wq, K.q_buf, len, 1.0f, false);
                        if (l.lora_wq) l.lora_wq.apply_f32(cur_mb, K.q_buf, K.lora_h, len, K.st);
                        gemm(c, cur_mb, l.wk, K.k_buf, len, 1.0f, true);
                        if (l.lora_wk) l.lora_wk.apply_f32(cur_mb, K.k_buf, K.lora_h, len, K.st);
                        gemm(c, cur_mb, l.wv, K.v_buf, len, 1.0f, true);
                        if (l.lora_wv) l.lora_wv.apply_f32(cur_mb, K.v_buf, K.lora_h, len, K.st);
                        gemm(c, cur_mb, l.wg, K.g_buf, len, 1.0f, true);
                        gemm(c, cur_mb, l.ssm_alpha, K.ssm_g, len, 1.0f, true);
                        gemm(c, cur_mb, l.ssm_beta,  K.ssm_b, len, 1.0f, true);
                        if (c == 0) P.mark(2);
                        k_nc_gdp_conv1d<<<(conv_c + 255) / 256, 256, 0, K.st>>>(
                            K.q_buf, K.k_buf, K.v_buf, l.ssm_conv1d, K.conv_hist[il], K.conv_out, h_ssm_loc, len);
                        k_nc_gdp_gates<<<(len * 3 * h_ssm_loc + 255) / 256, 256, 0, K.st>>>(
                            K.ssm_g, K.ssm_b, l.ssm_dt_b, l.ssm_a, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min, len);
                    }
                    const bool use_wo_g32 = (len >= 128 && l.wo_qv && (l.wo.K & 63) == 0);
                    const bool fuse_out_q8 = (use_wo_g32 && l.wo_r8 && !l.lora_wo && len >= 32 && h_ssm_loc <= 48 && l.wo.K == h_ssm_loc * 64);
                    if (len >= 32) {
                        const int n_ch = (len + NC_WY_C - 1) / NC_WY_C;
                        k_nc_gdp_wy_prep16<<<dim3(h_ssm_loc, n_ch), 512, 0, K.st>>>(
                            K.conv_out, K.ssm_g, K.ssm_b, K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec, h_ssm_loc, len);
                        k_nc_gdp_wy_scan16<<<h_ssm_loc * 8, 512, 0, K.st>>>(
                            K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec, K.ssm_st[il], K.attn_out, h_ssm_loc, len);
                        if (fuse_out_q8) {
                            k_nc_gdp_out_norm_q8_row<<<len, 256, 0, K.st>>>(
                                K.attn_out, K.g_buf, l.ssm_norm, K.pf_Ag, K.pf_sag, h_ssm_loc, hp.rms_eps, len);
                        } else {
                            k_nc_gdp_out_norm<<<dim3(h_ssm_loc, len), 64, 0, K.st>>>(
                                K.attn_out, K.g_buf, l.ssm_norm, h_ssm_loc, hp.rms_eps, len);
                        }
                    } else if (len >= 8) {
                        k_nc_gdp_l2norm_pf<<<dim3(h_ssm_loc, len), 256, 0, K.st>>>(K.conv_out, h_ssm_loc, len);
                        k_nc_gdp_scan_pf<<<h_ssm_loc * 16, 64, 0, K.st>>>(
                            K.conv_out, K.ssm_g, K.ssm_b, K.ssm_st[il], K.attn_out, h_ssm_loc, len);
                        k_nc_gdp_out_norm<<<dim3(h_ssm_loc, len), 64, 0, K.st>>>(
                            K.attn_out, K.g_buf, l.ssm_norm, h_ssm_loc, hp.rms_eps, len);
                    } else {
                        k_nc_gdp_scan<<<h_ssm_loc, 256, 0, K.st>>>(
                            K.conv_out, K.ssm_g, K.ssm_b, K.ssm_st[il], K.attn_out, h_ssm_loc, len,
                            K.g_buf, l.ssm_norm, hp.rms_eps);
                    }
                    if (c == 0) P.mark(3);
                    run_wo_pf(c, l, upd_mb, len, fuse_out_q8);
                    if (c == 0) P.mark(2);
                } else {
                    const bool need_sparse = (p0_mb + len > hp.idx_top_k);
                    const bool use_sp_pf = (kv_sharded && TP == 4 && len <= 2048);
                    const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                    if (len >= 128 && l.w_att_qkv_r8 && l.n_att_qkv <= 4864 && (D & 63) == 0 && (l.n_att_qkv & 3) == 0) {
                        gemm_w8a8_pf<__half, false>(c, cur_preq ? nullptr : cur_mb, l.w_att_qkv_r8, l.w_att_qkv_rs,
                                                    (__half *) K.c_f16, len, D, l.n_att_qkv, cur_preq);
                        const int n_tot = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N + (need_sparse ? l.idx_proj.N : 0);
                        k_nc_att_qkv_unpack_f16<<<dim3((n_tot + 255) / 256, len), 256, 0, K.st>>>(
                            K.c_f16, l.n_att_qkv,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.idx_k, l.idx_k.N, need_sparse ? K.idx_w : nullptr, l.idx_proj.N, idx_scale, len);
                    } else if (len >= 16 && K.rb && l.w_att_qkv && l.n_att_qkv <= 4864) {
                        const int n_a = len * D;
                        k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(cur_mb, (__half *) K.a_bf16, n_a);
                        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        l.n_att_qkv, len, D, &ah,
                                        l.w_att_qkv, rocblas_datatype_f16_r, D,
                                        K.a_bf16, rocblas_datatype_f16_r, D,
                                        &bh,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_att_qkv,
                                        K.c_f16, rocblas_datatype_f16_r, l.n_att_qkv,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        const int n_tot = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N + (need_sparse ? l.idx_proj.N : 0);
                        k_nc_att_qkv_unpack_f16<<<dim3((n_tot + 255) / 256, len), 256, 0, K.st>>>(
                            K.c_f16, l.n_att_qkv,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.idx_k, l.idx_k.N, need_sparse ? K.idx_w : nullptr, l.idx_proj.N, idx_scale, len);
                    } else {
                        gemm(c, cur_mb, l.wq, K.q_buf, len, 1.0f, false);
                        gemm(c, cur_mb, l.wk, K.k_buf, len, 1.0f, true);
                        gemm(c, cur_mb, l.wv, K.v_buf, len, 1.0f, true);
                        gemm(c, cur_mb, l.idx_k, K.idx_k, len, 1.0f, true);
                        if (need_sparse) gemm(c, cur_mb, l.idx_proj, K.idx_w, len, idx_scale, true);
                    }
                    if (l.lora_wq) l.lora_wq.apply_f32(cur_mb, K.q_buf, K.lora_h, len, K.st);
                    if (l.lora_wk) l.lora_wk.apply_f32(cur_mb, K.k_buf, K.lora_h, len, K.st);
                    if (l.lora_wv) l.lora_wv.apply_f32(cur_mb, K.v_buf, K.lora_h, len, K.st);
                    if (need_sparse) {
                        k_nc_layernorm<<<len, 256, 0, K.st>>>(cur_mb, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, len);
                        if (len >= 128 && l.idx_q_b_r8 && (D & 63) == 0)
                            gemm_w8a8_pf(c, K.idx_tmp, l.idx_q_b_r8, l.idx_q_b_rs, K.idx_q, len, D, l.idx_q_b.N, false);
                        else if (len >= 128 && l.idx_q_b_qv && (D & 63) == 0)
                            gemm_q8_g32_pf(c, K.idx_tmp, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, len, D, l.idx_q_b.N, false);
                        else
                            gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, len);
                    }
                    k_nc_layernorm<<<len, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, len);
                    if (c == 0) P.mark(4);
                    k_nc_kv_store<<<len, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, nullptr, nullptr, K.ikc[il], p0_mb, nullptr, hp.head_dim, hp.idx_head_dim, len, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], kv_sharded ? c : 0, kv_sharded ? TP : 1, K.ptab_d);
                    if (use_sp_pf) {
                        if constexpr (TP == 4) {
                            if (need_sparse) run_dsa_pf(c, il, p0_mb, len, c, TP);
                            if (c == 0) P.mark(16);
                            k_nc_sp_q_scatter_pf<<<len, 256, 0, K.st>>>(
                                K.q_buf, C[0].sp_q_pf, C[1].sp_q_pf, C[2].sp_q_pf, C[3].sp_q_pf, c, len);
                            NC_CHECK(hipEventRecord(K.ev_dsa_done, K.st));
                            if (c == 0) P.mark(17);
                        }
                    } else {
                        if (need_sparse) run_dsa_pf(c, il, p0_mb, len, 0, 1);
                        if ((h_att_loc & 3) == 0 && !need_sparse) {
                            k_nc_mqa_attn_dense4_q8<<<dim3((len + 3) / 4, h_att_loc >> 2), 256, 0, K.st>>>(
                                K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.attn_out, p0_mb, len, h_att_loc, K.ptab_d);
                        } else if ((h_att_loc & 3) == 0) {
                            k_nc_mqa_attn_sparse4<<<dim3(len, h_att_loc >> 2), 256, 0, K.st>>>(
                                K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, p0_mb, hp.idx_top_k, len, h_att_loc, K.ptab_d);
                        } else {
                            k_nc_mqa_attn<<<dim3(h_att_loc, len), 64, 0, K.st>>>(
                                K.q_buf, nullptr, nullptr, need_sparse ? K.dsa_sel : nullptr, K.attn_out, p0_mb, nullptr, h_att_loc, hp.idx_top_k, len,
                                K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.ptab_d);
                        }
                        if (c == 0) P.mark(5);
                        run_wo_pf(c, l, upd_mb, len);
                        if (c == 0) P.mark(4);
                    }
                }
            }
            // Sequence-Parallel KV Prefill: local 16-head MQA + online-softmax merge + Wo!
            if constexpr (TP == 4) {
                if (!C[0].ly[il].is_recr && kv_sharded && len <= 2048) {
                    const bool need_sparse = (p0_mb + len > hp.idx_top_k);
                    const int top_k_loc = hp.idx_top_k / TP;
                    for (int c = 0; c < TP; ++c) {
                        on(c);
                        auto & K = C[c];
                        for (int s = 0; s < TP; ++s) {
                            if (s == c) continue;
                            NC_CHECK(hipStreamWaitEvent(K.st, C[s].ev_dsa_done, 0));
                        }
                        k_nc_mqa_attn_sp16_q8<<<len, 256, 0, K.st>>>(
                            K.sp_q_pf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il],
                            need_sparse ? K.dsa_sel : nullptr,
                            C[0].sp_oml_pf, C[1].sp_oml_pf, C[2].sp_oml_pf, C[3].sp_oml_pf,
                            p0_mb, top_k_loc, len, c, TP, K.ptab_d);
                        NC_CHECK(hipEventRecord(K.ev_dsa_ag, K.st));
                        if (c == 0) P.mark(18);
                    }
                    for (int c = 0; c < TP; ++c) {
                        on(c);
                        auto & K = C[c];
                        for (int s = 0; s < TP; ++s) {
                            if (s == c) continue;
                            NC_CHECK(hipStreamWaitEvent(K.st, C[s].ev_dsa_ag, 0));
                        }
                        k_nc_sp_mqa_merge_pf<<<dim3(len, 4), 64, 0, K.st>>>(K.sp_oml_pf, K.attn_out, len);
                        NC_CHECK(hipEventRecord(K.ev_dsa_done, K.st));
                    }
                    for (int c = 0; c < TP; ++c) {
                        on(c);
                        auto & K = C[c];
                        const auto & l = K.ly[il];
                        float * upd_mb = K.upd + (size_t) off * D;
                        for (int s = 0; s < TP; ++s) {
                            if (s == c) continue;
                            NC_CHECK(hipStreamWaitEvent(K.st, C[s].ev_dsa_done, 0));
                        }
                        if (c == 0) P.mark(19);
                        run_wo_pf(c, l, upd_mb, len);
                        if (c == 0) P.mark(4);
                    }
                }
            }
        };

        auto run_hc_after_mix = [&](int il, int off, int len, bool quant_cur = false) -> bool {
            const bool has_ffn_cur = C[0].ly[il].has_ffn;
            const auto & l0 = C[0].ly[il];
            const int fl = has_ffn_cur && l0.is_moe ? (hp.n_ff_exp[il] / TP) : 0;
            const bool can_moe_q = l0.is_moe && !l0.lora_sh_up && !l0.lora_sh_dn && l0.sh_up_r8 && l0.sh_dn_r8 && (fl & 63) == 0;
            const bool can_dns_q = !l0.is_moe && !l0.lora_ffn_up && !l0.lora_ffn_dn && l0.ffn_up_r8 && l0.ffn_dn_r8 && (l0.ffn_up.N & 63) == 0;
            const bool do_q = (quant_cur && has_ffn_cur && D <= 3072 && len >= 128 && (D & 63) == 0 && (can_moe_q || can_dns_q));
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * streams_mb = K.streams + (size_t) off * 3 * D;
                float * cur_mb     = K.cur     + (size_t) off * D;
                float * upd_mb     = K.upd     + (size_t) off * D;
                if (has_ffn_cur) {
                    k_nc_hc_write_read_rmsnorm<<<len, 256, 0, K.st>>>(
                        streams_mb, l.hc_attn_mix, l.hc_attn_write, upd_mb,
                        l.hc_ffn_read, l.ffn_norm, do_q ? nullptr : cur_mb,
                        nullptr, nullptr, nullptr, D, hp.rms_eps, len,
                        do_q ? K.pf_Ag : nullptr, do_q ? K.pf_sag : nullptr);
                } else {
                    k_nc_hc_write<<<len, 256, 0, K.st>>>(streams_mb, l.hc_attn_mix, l.hc_attn_write, upd_mb, D, len);
                }
            }
            P.mark(1);
            return do_q;
        };

        auto run_moe_routed = [&](int il, int off, int len, bool sh_preq = false) -> bool {
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * shortcut_mb = K.shortcut + (size_t) off * D;
                const int8_t * sh_q8_mb = sh_preq ? (K.shortcut_q8 + (size_t) off * D) : nullptr;
                const float  * sh_qs_mb = sh_preq ? (K.shortcut_qs + (size_t) off)     : nullptr;
                if (!l.lora_lat_dn && len >= 128 && (l.w_rtr_lat_r8 || l.w_rtr_lat_qv) && (D & 63) == 0) {
                    if (l.w_rtr_lat_r8 && (l.n_rtr_lat & 3) == 0) {
                        gemm_w8a8_pf<__half, false>(c, shortcut_mb, l.w_rtr_lat_r8, l.w_rtr_lat_rs, K.c_f16, len, D, l.n_rtr_lat, false, sh_q8_mb, sh_qs_mb);
                        k_nc_rtr_lat_unpack_q8<__half><<<len, 256, 0, K.st>>>(
                            K.c_f16, hp.n_expert, hp.moe_latent, K.router_lg, K.aq, K.as, len);
                    } else if (l.w_rtr_lat_r8) {
                        gemm_w8a8_pf(c, shortcut_mb, l.w_rtr_lat_r8, l.w_rtr_lat_rs, (float *) K.c_f16, len, D, l.n_rtr_lat, false, sh_q8_mb, sh_qs_mb);
                        k_nc_rtr_lat_unpack_q8<float><<<len, 256, 0, K.st>>>(
                            (const float *) K.c_f16, hp.n_expert, hp.moe_latent, K.router_lg, K.aq, K.as, len);
                    } else {
                        gemm_q8_g32_pf(c, shortcut_mb, l.w_rtr_lat_qv, l.w_rtr_lat_qs, (float *) K.c_f16, len, D, l.n_rtr_lat, false);
                        k_nc_rtr_lat_unpack_q8<float><<<len, 256, 0, K.st>>>(
                            (const float *) K.c_f16, hp.n_expert, hp.moe_latent, K.router_lg, K.aq, K.as, len);
                    }
                    if (c == 0) P.mark(8);
                    k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                         hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                         hp.expert_norm, hp.router_bias_on_logits, len);
                    if (c == 0) P.mark(7);
                } else if (len >= 128 && l.rtr_qv && l.lat_dn_qv && (D & 63) == 0) {
                    gemm_q8_g32_pf(c, shortcut_mb, l.rtr_qv, l.rtr_qs, K.router_lg, len, D, hp.n_expert, false);
                    gemm_q8_g32_pf(c, shortcut_mb, l.lat_dn_qv, l.lat_dn_qs, K.latent, len, D, hp.moe_latent, true);
                    const int nblk_lat = hp.moe_latent / 32;
                    k_nc_quant_q8<<<dim3((nblk_lat + 7) / 8, len), 256, 0, K.st>>>(K.latent, K.aq, K.as, hp.moe_latent, len);
                    if (c == 0) P.mark(8);
                    k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                         hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                         hp.expert_norm, hp.router_bias_on_logits, len);
                    if (c == 0) P.mark(7);
                } else if (!l.lora_lat_dn && len >= 16 && K.rb && l.w_rtr_lat && l.n_rtr_lat <= 4864) {
                    const int n_a = len * D;
                    k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(shortcut_mb, (__half *) K.a_bf16, n_a);
                    const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    l.n_rtr_lat, len, D, &ah,
                                    l.w_rtr_lat, rocblas_datatype_f16_r, D,
                                    K.a_bf16, rocblas_datatype_f16_r, D,
                                    &bh,
                                    K.c_f16, rocblas_datatype_f16_r, l.n_rtr_lat,
                                    K.c_f16, rocblas_datatype_f16_r, l.n_rtr_lat,
                                    rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                    k_nc_rtr_lat_unpack_q8<__half><<<len, 256, 0, K.st>>>(
                        K.c_f16, hp.n_expert, hp.moe_latent, K.router_lg, K.aq, K.as, len);
                    if (c == 0) P.mark(8);
                    k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                         hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                         hp.expert_norm, hp.router_bias_on_logits, len);
                    if (c == 0) P.mark(7);
                } else if (len == 1 && l.rtr_qv && l.lat_dn_qv && (D & 31) == 0) {
                    k_nc_quant_q8<<<((D >> 5) + 7) / 8, 256, 0, K.st>>>(shortcut_mb, K.pf_Ag, K.pf_sag, D, 1);
                    k_nc_ver_gemv_q8_rpb4<1, false, false><<<(hp.n_expert + 3) / 4, 256, 0, K.st>>>(
                        K.pf_Ag, K.pf_sag, l.rtr_qv, l.rtr_qs, K.router_lg, D, hp.n_expert);
                    k_nc_router_topk<<<1, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                         hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                         hp.expert_norm, hp.router_bias_on_logits, 1);
                    if (c == 0) P.mark(7);
                    k_nc_ver_gemv_q8_rpb4<1, false, false><<<(hp.moe_latent + 3) / 4, 256, 0, K.st>>>(
                        K.pf_Ag, K.pf_sag, l.lat_dn_qv, l.lat_dn_qs, K.latent, D, hp.moe_latent);
                    if (l.lora_lat_dn) l.lora_lat_dn.apply_f32(shortcut_mb, K.latent, K.lora_h, 1, K.st);
                    const int nblk_lat = hp.moe_latent / 32;
                    k_nc_quant_q8<<<dim3((nblk_lat + 7) / 8, 1), 256, 0, K.st>>>(K.latent, K.aq, K.as, hp.moe_latent, 1);
                    if (c == 0) P.mark(8);
                } else {
                    if (len >= 16 && K.rb && l.ffn_gate_inp_f16) {
                        nc_w wf16 = l.ffn_gate_inp;
                        wf16.v = l.ffn_gate_inp_f16;
                        wf16.type = GGML_TYPE_F16;
                        gemm(c, shortcut_mb, wf16, K.router_lg, len, 1.0f, false);
                    } else {
                        gemm(c, shortcut_mb, l.ffn_gate_inp, K.router_lg, len, 1.0f, false);
                    }
                    k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                         hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                         hp.expert_norm, hp.router_bias_on_logits, len);
                    if (c == 0) P.mark(7);
                    gemm(c, shortcut_mb, l.ffn_latent_down, K.latent, len, 1.0f, l.ffn_latent_down.type == GGML_TYPE_F16 && len >= 16);
                    if (l.lora_lat_dn) l.lora_lat_dn.apply_f32(shortcut_mb, K.latent, K.lora_h, len, K.st);
                    const int nblk_lat = hp.moe_latent / 32;
                    k_nc_quant_q8<<<dim3((nblk_lat + 7) / 8, len), 256, 0, K.st>>>(K.latent, K.aq, K.as, hp.moe_latent, len);
                    if (c == 0) P.mark(8);
                }
                const int fl = hp.n_ff_exp[il] / TP;
                static const bool use_moe32 = (!getenv("QZ_NC_MOE32") || atoi(getenv("QZ_NC_MOE32")) != 0);
                if (use_moe32 && len >= 512 && hp.n_expert <= 512 && (fl % 64) == 0 && (hp.moe_latent % 64) == 0) {
                    const int max_tiles = (len * hp.n_expert_used) / 32 + hp.n_expert;
                    k_nc_moe_group_sort<32><<<1, 512, 0, K.st>>>(
                        K.exp_ids, K.exp_wts, K.exp_off, K.grp_tok, K.grp_ek, K.grp_wt, K.moe_tiles,
                        hp.n_expert, hp.n_expert_used, len);
                    k_nc_moe_tiled_mxfp4<32, true><<<dim3(fl / 64, max_tiles), 128, 0, K.st>>>(
                        K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, nullptr, K.aq + lat_q_off, K.as + lat_s_off,
                        hp.n_expert, hp.moe_latent, fl, hp.n_expert_used);
                    if (c == 0) P.mark(9);
                    k_nc_moe_tiled_mxfp4<32, false><<<dim3(hp.moe_latent / 64, max_tiles), 128, 0, K.st>>>(
                        K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                        K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.grp_wt, (__half *) K.moe_mid, nullptr,
                        hp.n_expert, fl, hp.moe_latent, hp.n_expert_used);
                    k_nc_moe_slot_reduce<<<dim3(((hp.moe_latent >> 2) + 255) / 256, len), 256, 0, K.st>>>(
                        (const __half *) K.moe_mid, K.routed, hp.moe_latent, hp.n_expert_used, len);
                } else if (len >= 16 && hp.n_expert <= 512 && (fl % 64) == 0 && (hp.moe_latent % 64) == 0) {
                    const int max_tiles = (len * hp.n_expert_used) / 16 + hp.n_expert;
                    k_nc_moe_group_sort<16><<<1, 512, 0, K.st>>>(
                        K.exp_ids, K.exp_wts, K.exp_off, K.grp_tok, K.grp_ek, K.grp_wt, K.moe_tiles,
                        hp.n_expert, hp.n_expert_used, len);
                    k_nc_moe_tiled_mxfp4<16, true><<<dim3(fl / 64, max_tiles), 64, 0, K.st>>>(
                        K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, nullptr, K.aq + lat_q_off, K.as + lat_s_off,
                        hp.n_expert, hp.moe_latent, fl, hp.n_expert_used);
                    if (c == 0) P.mark(9);
                    k_nc_moe_tiled_mxfp4<16, false><<<dim3(hp.moe_latent / 64, max_tiles), 64, 0, K.st>>>(
                        K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                        K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.grp_wt, (__half *) K.moe_mid, nullptr,
                        hp.n_expert, fl, hp.moe_latent, hp.n_expert_used);
                    k_nc_moe_slot_reduce<<<dim3(((hp.moe_latent >> 2) + 255) / 256, len), 256, 0, K.st>>>(
                        (const __half *) K.moe_mid, K.routed, hp.moe_latent, hp.n_expert_used, len);
                } else {
                    k_nc_moe_up_mxfp4_q8<<<dim3(fl / 32, hp.n_expert_used, len), 256, 0, K.st>>>(
                        K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used, len);
                    if (c == 0) P.mark(9);
                    k_nc_moe_down_mxfp4<<<dim3((hp.moe_latent + 7) / 8, len), 256, 0, K.st>>>(
                        K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                        K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used, len);
                }
                if (c == 0) P.mark(10);
                if constexpr (TP == 4 || TP == 2) {
                    if (qz_link == QZ_LINK_P2P && len >= 16) {
                        NC_CHECK(hipEventRecord(K.ev_r_ready, K.st));
                    }
                }
            }
            const bool ovl_ar_r = ((TP == 4 || TP == 2) && qz_link == QZ_LINK_P2P && len >= 16);
            if (ovl_ar_r) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipStreamWaitEvent(C[c].st_ar, C[c].ev_r_ready, 0));
                }
                all_reduce(r_ptrs, rp_ptrs, len * hp.moe_latent, nullptr, true);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipEventRecord(C[c].ev_r_done, C[c].st_ar));
                }
            }
            return ovl_ar_r;
        };

        auto run_moe_shexp_latup = [&](int il, int off, int len, int routed_off, int ar_mode, bool cur_preq = false) {
            // ar_mode: 1 = wait ev_r_done, 0 = sync all_reduce(len), -1 = already reduced
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * cur_mb = K.cur + (size_t) off * D;
                float * upd_mb = K.upd + (size_t) off * D;
                const int fl = hp.n_ff_exp[il] / TP;
                if (!l.lora_sh_up && !l.lora_sh_dn && len >= 128 && l.sh_up_r8 && l.sh_dn_r8 && (D & 63) == 0 && (fl & 63) == 0) {
                    gemm_w8a8_pf<__half, true>(c, cur_mb, l.sh_up_r8, l.sh_up_rs, (__half *) K.ffn_mid, len, D, fl, cur_preq);
                    k_nc_quant_row_i8<false, __half><<<len, 256, 0, K.st>>>((const __half *) K.ffn_mid, K.pf_Ag, K.pf_sag, fl);
                    gemm_w8a8_pf(c, nullptr, l.sh_dn_r8, l.sh_dn_rs, upd_mb, len, fl, D, true);
                } else if (!l.lora_sh_up && !l.lora_sh_dn && len >= 128 && l.sh_up_qv && l.sh_dn_qv && (D & 63) == 0 && (fl & 63) == 0) {
                    gemm_q8_g32_pf(c, cur_mb, l.sh_up_qv, l.sh_up_qs, K.ffn_mid, len, D, fl, false);
                    const int nblk_f = fl >> 5;
                    k_nc_quant_q8_relu_sqr<<<dim3((nblk_f + 7) / 8, len), 256, 0, K.st>>>(K.ffn_mid, K.pf_Ag, K.pf_sag, fl, len);
                    gemm_q8_g32_pf(c, nullptr, l.sh_dn_qv, l.sh_dn_qs, upd_mb, len, fl, D, true);
                } else if (!l.lora_sh_up && !l.lora_sh_dn && len >= 16 && K.rb && l.ffn_up_shexp.type == GGML_TYPE_F16 && l.ffn_down_shexp.type == GGML_TYPE_F16 &&
                    fl <= 4096 && D <= 4096) {
                    const int n_a = len * D;
                    k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(cur_mb, (__half *) K.a_bf16, n_a);
                    const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    fl, len, D, &ah,
                                    l.ffn_up_shexp.v, rocblas_datatype_f16_r, D,
                                    K.a_bf16, rocblas_datatype_f16_r, D,
                                    &bh,
                                    K.c_f16, rocblas_datatype_f16_r, fl,
                                    K.c_f16, rocblas_datatype_f16_r, fl,
                                    rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                    const int nsf = len * fl;
                    k_nc_f16_relu_sqr_clamp16_inplace<<<((nsf >> 1) + 255) / 256, 256, 0, K.st>>>(K.c_f16, nsf);
                    rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                    D, len, fl, &ah,
                                    l.ffn_down_shexp.v, rocblas_datatype_f16_r, fl,
                                    K.c_f16, rocblas_datatype_f16_r, fl,
                                    &bh,
                                    K.a_bf16, rocblas_datatype_f16_r, D,
                                    K.a_bf16, rocblas_datatype_f16_r, D,
                                    rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                    k_nc_f16_to_f32<false><<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>((const __half *) K.a_bf16, upd_mb, n_a);
                } else {
                    gemm(c, cur_mb, l.ffn_up_shexp, K.ffn_mid, len);
                    if (l.lora_sh_up) l.lora_sh_up.apply_f32(cur_mb, K.ffn_mid, K.lora_h, len, K.st);
                    const int nsf = len * fl;
                    k_nc_act_relu_sqr_clamp16<<<(nsf + 255) / 256, 256, 0, K.st>>>(K.ffn_mid, nsf);
                    gemm(c, K.ffn_mid, l.ffn_down_shexp, upd_mb, len);
                    if (l.lora_sh_dn) l.lora_sh_dn.apply_f32(K.ffn_mid, upd_mb, K.lora_h, len, K.st);
                }
                if (c == 0) P.mark(11);
            }
            if (ar_mode == 1) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipStreamWaitEvent(C[c].st, C[c].ev_r_done, 0));
                }
                P.mark(12);
            } else if (ar_mode == 0) {
                all_reduce(r_ptrs, rp_ptrs, len * hp.moe_latent);
                P.mark(12);
            }
            const int dl = hp.moe_latent / TP;
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * routed_mb = K.routed + (size_t) routed_off * hp.moe_latent;
                float * upd_mb = K.upd + (size_t) off * D;
                if (!l.lora_lat_up && len >= 128 && l.lat_up_r8 && (dl & 63) == 0 && (D & 3) == 0) {
                    k_nc_rmsnorm_slice_q8_row<<<len, 256, 0, K.st>>>(
                        routed_mb, l.ffn_routed_norm, K.pf_Ag, K.pf_sag,
                        hp.moe_latent, c * dl, dl, hp.rms_eps, len);
                    gemm_w8a8_pf<float, false, true>(c, nullptr, l.lat_up_r8, l.lat_up_rs, upd_mb, len, dl, D, true);
                } else if (!l.lora_lat_up && len >= 16 && K.rb && l.ffn_latent_up.type == GGML_TYPE_F16) {
                    k_nc_rmsnorm_slice_f16<<<len, 256, 0, K.st>>>(
                        routed_mb, l.ffn_routed_norm, (__half *) K.a_bf16,
                        hp.moe_latent, c * dl, dl, hp.rms_eps, len);
                    gemm<true>(c, nullptr, l.ffn_latent_up, upd_mb, len, 1.0f, true);
                } else if (len == 1) {
                    k_nc_rmsnorm<<<1, 256, 0, K.st>>>(routed_mb, l.ffn_routed_norm, K.latent, hp.moe_latent, hp.rms_eps, 1);
                    gemm<true>(c, K.latent + c * dl, l.ffn_latent_up, upd_mb, 1);
                    if (l.lora_lat_up) l.lora_lat_up.apply_f32(K.latent + c * dl, upd_mb, K.lora_h, 1, K.st);
                } else {
                    k_nc_rmsnorm<<<len, 256, 0, K.st>>>(routed_mb, l.ffn_routed_norm, K.latent, hp.moe_latent, hp.rms_eps, len);
                    NC_CHECK(hipMemcpy2DAsync(K.routed_peer, dl * sizeof(float),
                                              K.latent + c * dl, hp.moe_latent * sizeof(float),
                                              dl * sizeof(float), len, hipMemcpyDeviceToDevice, K.st));
                    gemm<true>(c, K.routed_peer, l.ffn_latent_up, upd_mb, len);
                    if (l.lora_lat_up) l.lora_lat_up.apply_f32(K.routed_peer, upd_mb, K.lora_h, len, K.st);
                }
                if (c == 0) P.mark(13);
            }
        };

        auto run_ffn_mb = [&](int il, int off, int len, bool sh_preq = false, bool cur_preq = false) {
            if (!C[0].ly[il].is_moe) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    float * cur_mb = K.cur + (size_t) off * D;
                    float * upd_mb = K.upd + (size_t) off * D;
                    if (!l.lora_ffn_up && !l.lora_ffn_dn && len >= 128 && l.ffn_up_r8 && l.ffn_dn_r8 && (D & 63) == 0 && (l.ffn_up.N & 63) == 0) {
                        gemm_w8a8_pf<__half, true>(c, cur_mb, l.ffn_up_r8, l.ffn_up_rs, (__half *) K.ffn_mid, len, D, l.ffn_up.N, cur_preq);
                        k_nc_quant_row_i8<false, __half><<<len, 256, 0, K.st>>>((const __half *) K.ffn_mid, K.pf_Ag, K.pf_sag, l.ffn_up.N);
                        gemm_w8a8_pf(c, nullptr, l.ffn_dn_r8, l.ffn_dn_rs, upd_mb, len, l.ffn_down.K, D, true);
                    } else if (!l.lora_ffn_up && !l.lora_ffn_dn && len >= 128 && l.ffn_up_qv && l.ffn_dn_qv && (D & 63) == 0 && (l.ffn_up.N & 63) == 0) {
                        gemm_q8_g32_pf(c, cur_mb, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, len, D, l.ffn_up.N, false);
                        const int nblk_f = l.ffn_up.N >> 5;
                        k_nc_quant_q8_relu_sqr<<<dim3((nblk_f + 7) / 8, len), 256, 0, K.st>>>(K.ffn_mid, K.pf_Ag, K.pf_sag, l.ffn_up.N, len);
                        gemm_q8_g32_pf(c, nullptr, l.ffn_dn_qv, l.ffn_dn_qs, upd_mb, len, l.ffn_down.K, D, true);
                    } else {
                        gemm(c, cur_mb, l.ffn_up, K.ffn_mid, len);
                        if (l.lora_ffn_up) l.lora_ffn_up.apply_f32(cur_mb, K.ffn_mid, K.lora_h, len, K.st);
                        const int nf = len * l.ffn_up.N;
                        k_nc_act_relu_sqr_clamp16<<<(nf + 255) / 256, 256, 0, K.st>>>(K.ffn_mid, nf);
                        gemm(c, K.ffn_mid, l.ffn_down, upd_mb, len);
                        if (l.lora_ffn_dn) l.lora_ffn_dn.apply_f32(K.ffn_mid, upd_mb, K.lora_h, len, K.st);
                    }
                    if (c == 0) P.mark(11);
                }
            } else {
                const bool ovl_ar_r = run_moe_routed(il, off, len, sh_preq);
                run_moe_shexp_latup(il, off, len, 0, ovl_ar_r ? 1 : 0, cur_preq);
            }
        };

        auto run_hc_after_ffn = [&](int il, int off, int len, bool quant_next_cur = false, bool * out_sh_preq = nullptr) -> bool {
            bool do_q = false;
            bool do_q2 = false;
            if (!(il == 0 && engram.enabled) && il + 1 < hp.n_layer && D <= 3072 && (D & 63) == 0) {
                const auto & ln0 = C[0].ly[il + 1];
                if (quant_next_cur && len >= 128) {
                    const bool has_qkv_lora = (bool) ln0.lora_wq || (bool) ln0.lora_wk || (bool) ln0.lora_wv;
                    do_q = !has_qkv_lora && (
                        (ln0.is_recr  && ln0.w_qkvgab_r8  && ln0.n_qkvgab  <= 4864 && (ln0.n_qkvgab  & 3) == 0) ||
                        (!ln0.is_recr && ln0.w_att_qkv_r8 && ln0.n_att_qkv <= 4864 && (ln0.n_att_qkv & 3) == 0));
                }
                if (out_sh_preq && m >= 128 && !(il + 1 == hp.n_layer - 1 && !need_mtp)) {
                    do_q2 = (ln0.hc_moe_read != nullptr) && !ln0.lora_lat_dn && (ln0.w_rtr_lat_r8 != nullptr);
                }
            }
            if (out_sh_preq) *out_sh_preq = do_q2;
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * streams_mb  = K.streams  + (size_t) off * 3 * D;
                float * cur_mb      = K.cur      + (size_t) off * D;
                float * shortcut_mb = K.shortcut + (size_t) off * D;
                int8_t * sh_q8_mb   = K.shortcut_q8 + (size_t) off * D;
                float  * sh_qs_mb   = K.shortcut_qs + (size_t) off;
                float * upd_mb      = K.upd      + (size_t) off * D;
                if (il + 1 < hp.n_layer) {
                    const auto & ln = K.ly[il + 1];
                    const bool skip_cur = (do_q && ln.is_recr && !(has_eagle3 && need_mtp && (il + 1 == 3 || il + 1 == 21)));
                    k_nc_hc_write_read_rmsnorm<<<len, 256, 0, K.st>>>(
                        streams_mb, l.hc_ffn_mix, l.hc_ffn_write, upd_mb,
                        ln.hc_attn_read, ln.attn_norm, skip_cur ? nullptr : cur_mb,
                        ln.hc_moe_read, ln.ffn_pre_exp_norm, do_q2 ? nullptr : shortcut_mb, D, hp.rms_eps, len,
                        do_q ? K.pf_Ag : nullptr, do_q ? K.pf_sag : nullptr,
                        do_q2 ? sh_q8_mb : nullptr, do_q2 ? sh_qs_mb : nullptr);
                } else {
                    k_nc_hc_write<<<len, 256, 0, K.st>>>(streams_mb, l.hc_ffn_mix, l.hc_ffn_write, upd_mb, D, len);
                }
            }
            P.mark(1);
            return do_q;
        };

        auto finish_last_layer_if_no_mtp = [&](int il) {
            if (!want_logits) return;
            run_hc_after_mix(il, m - 1, 1);
            if (C[0].ly[il].has_ffn) {
                run_ffn_mb(il, m - 1, 1);
                float * u_last[TP], * p_last[TP];
                for (int c = 0; c < TP; ++c) {
                    u_last[c] = C[c].upd + (size_t) (m - 1) * D;
                    p_last[c] = C[c].peer_buf + (size_t) (m - 1) * D;
                }
                all_reduce(u_last, p_last, D);
                P.mark(14);
                run_hc_after_ffn(il, m - 1, 1);
            }
        };

        if (use_pingpong) {
            const int m0 = m0_split;
            const int mb_off[2] = {0, m0};
            const int mb_len[2] = {m0, m - m0};
            auto enqueue_ar_mb = [&](int b) {
                float * up[TP], * pp[TP];
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    up[c] = C[c].upd      + (size_t) mb_off[b] * D;
                    pp[c] = C[c].peer_buf + (size_t) mb_off[b] * D;
                    NC_CHECK(hipEventRecord(C[c].ev_mb_ready[b], C[c].st));
                    NC_CHECK(hipStreamWaitEvent(C[c].st_ar, C[c].ev_mb_ready[b], 0));
                }
                all_reduce(up, pp, mb_len[b] * D, nullptr, true);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipEventRecord(C[c].ev_mb_done[b], C[c].st_ar));
                }
            };
            auto wait_ar_mb = [&](int b, int prof_idx) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipStreamWaitEvent(C[c].st, C[c].ev_mb_done[b], 0));
                }
                P.mark(prof_idx);
            };
            bool pend_ffn[2] = {false, false};
            int  pend_il[2]  = {-1, -1};
            for (int il = 0; il < hp.n_layer; ++il) {
                const bool need_head_hc = (il == 0 || !C[0].ly[il - 1].has_ffn);
                const bool force_head_hc = (need_head_hc || (il == 1 && engram.enabled));
                bool sh_preq = true;
                bool any_sh_src = false;
                for (int b = 0; b < 2; ++b) {
                    bool cur_preq = false;
                    if (pend_ffn[b]) {
                        wait_ar_mb(b, 14);
                        bool mb_sh_preq = false;
                        cur_preq = run_hc_after_ffn(pend_il[b], mb_off[b], mb_len[b], !force_head_hc, force_head_hc ? nullptr : &mb_sh_preq);
                        if (!force_head_hc) {
                            sh_preq = sh_preq && mb_sh_preq;
                            any_sh_src = true;
                        }
                        pend_ffn[b] = false;
                    }
                    bool head_sh_preq = false;
                    run_mixer_mb(il, p0 + mb_off[b], mb_off[b], mb_len[b], need_head_hc, cur_preq, force_head_hc ? &head_sh_preq : nullptr);
                    if (force_head_hc) {
                        sh_preq = sh_preq && head_sh_preq;
                        any_sh_src = true;
                    }
                    enqueue_ar_mb(b);
                }
                const bool has_ffn_cur = C[0].ly[il].has_ffn;
                if (!has_ffn_cur) {
                    for (int b = 0; b < 2; ++b) {
                        wait_ar_mb(b, 6);
                        run_hc_after_mix(il, mb_off[b], mb_len[b]);
                    }
                    continue;
                }
                if (il == hp.n_layer - 1 && !need_mtp) {
                    for (int b = 0; b < 2; ++b) wait_ar_mb(b, 6);
                    finish_last_layer_if_no_mtp(il);
                    continue;
                }
                if (C[0].ly[il].is_moe) {
                    // Parallel-shortcut: K.shortcut[0..m-1] (or pre-quantized K.shortcut_q8!) is already ready before the mixer!
                    // Run routed MoE across all m tokens at once (~80 tok/expert instead of 40 -> 2x fewer MXFP4 weight reads!)
                    // while both mixer ARs finish on st_ar in parallel.
                    const bool ovl_ar_r = run_moe_routed(il, 0, m, any_sh_src && sh_preq);
                    for (int b = 0; b < 2; ++b) {
                        wait_ar_mb(b, 6);
                        const bool cur_preq = run_hc_after_mix(il, mb_off[b], mb_len[b], true);
                        run_moe_shexp_latup(il, mb_off[b], mb_len[b], mb_off[b], (b == 0) ? (ovl_ar_r ? 1 : 0) : -1, cur_preq);
                        enqueue_ar_mb(b);
                        pend_ffn[b] = true;
                        pend_il[b]  = il;
                    }
                } else {
                    for (int b = 0; b < 2; ++b) {
                        wait_ar_mb(b, 6);
                        const bool cur_preq = run_hc_after_mix(il, mb_off[b], mb_len[b], true);
                        run_ffn_mb(il, mb_off[b], mb_len[b], false, cur_preq);
                        enqueue_ar_mb(b);
                        pend_ffn[b] = true;
                        pend_il[b]  = il;
                    }
                }
            }
            for (int b = 0; b < 2; ++b) {
                if (pend_ffn[b]) {
                    wait_ar_mb(b, 14);
                    run_hc_after_ffn(pend_il[b], mb_off[b], mb_len[b]);
                }
            }
        } else {
            bool cur_preq = false;
            bool sh_preq = false;
            for (int il = 0; il < hp.n_layer; ++il) {
                const bool need_head_hc = (il == 0 || !C[0].ly[il - 1].has_ffn);
                const bool force_head_hc = (need_head_hc || (il == 1 && engram.enabled));
                if (force_head_hc) sh_preq = false;
                run_mixer_mb(il, p0, 0, m, need_head_hc, cur_preq, force_head_hc ? &sh_preq : nullptr);
                cur_preq = false;
                all_reduce(upd_ptrs, peer_ptrs, m * D);
                P.mark(6);
                if (il == hp.n_layer - 1 && !need_mtp) {
                    sh_preq = false;
                    finish_last_layer_if_no_mtp(il);
                    continue;
                }
                const bool ffn_cur_preq = run_hc_after_mix(il, 0, m, true);
                if (!C[0].ly[il].has_ffn) { sh_preq = false; continue; }
                run_ffn_mb(il, 0, m, sh_preq, ffn_cur_preq);
                sh_preq = false;
                all_reduce(upd_ptrs, peer_ptrs, m * D);
                P.mark(14);
                cur_preq = run_hc_after_ffn(il, 0, m, true, &sh_preq);
            }
        }

        pos_cur = p0 + m;
        if (need_mtp && (m > 1 || p0 > 0) && has_mtp()) prefill_mtp_kv(toks, m, p0, has_img ? img_embd : nullptr, has_img);
        if (!want_logits) {
            for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
            P.dump(m);
            return 0;
        }

        // Final head read + output_norm on last row (m - 1), then vocab GEMV + local argmax (pinned D2H -> 4x parallel!)
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            k_nc_hc_read_rmsnorm<<<1, 256, 0, K.st>>>(
                K.streams + (size_t) (m - 1) * 3 * D, K.hc_head_read, K.output_norm, K.cur, D, hp.rms_eps, 1);
            const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
            if (K.out_qv && !K.lora_out) {
                const int n_blk = (valid + 31) / 32;
                k_nc_quant_q8<<<((D >> 5) + 7) / 8, 256, 0, K.st>>>(K.cur, K.aq_cur, K.as_cur, D, 1);
                k_nc_lm_head_q8_preq_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    D, valid, c * nvl);
                k_nc_ver_argmax_reduce<1><<<1, 256, 0, K.st>>>(
                    K.logits, (const int32_t *) (K.logits + n_blk), n_blk,
                    K.argmax_v, K.argmax_i);
            } else {
                gemm(c, K.cur, K.output, K.logits, 1);
                k_nc_argmax<<<1, 256, 0, K.st>>>(K.logits, valid, c * nvl, K.argmax_v, K.argmax_i);
            }
            NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
            NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
        }
        P.mark(15);
        P.dump(p0);
        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        return reduce_tp_argmax(0);
    }
};

} // namespace nc
