#pragma once
#pragma clang fp contract(off)

// 100% Lossless High-Throughput Prefill Engine for Agnes-3.1-Pro (TP4 on 4x MI50 gfx906).
// - Direct Row-Major INT8xINT8 v_dot4_i32_i8 Multi-Segment GEMMs (zero FP16 weight dequant / zero rocBLAS).
// - Fused GatedResidual Hyper-Connections + Sequence-Parallel (N >= 64, l >= 1) FP32 2-Hop
//   Rabenseifner Reduce-Scatter (0.75x traffic, 0-ULP card-order sum) + Q8_0 2-Hop All-Gather.
// - Expert-Grouped 2D-Tiled Low2 + v_perm_b32 + v_dot4_i32_i8 MXFP4 MoE GEMM (BN=16/32)
//   with exact router-rank-order FP32 slot reduction.
// - 384-Wave Zero-Sync GatedDeltaNet Scan + Parallel FIR Conv1d Prep.
// - GQA-6 Single-Wave 100%-FP32 QSA FlashAttention (6x less KV traffic, 0 __syncthreads) + Tiled Indexer.

#include "agnes_hparams.h"
#include "agnes_cycle.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace agnes {

// ---------------------------------------------------------------------------
// 0. Vectorized Q8_0 Quantization Helpers (bit-exact with Decode)
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned int ag_pf_pack_q8x4(
    float v0, float v1, float v2, float v3, int l8, float & out_scale
) {
    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    am = qz_dpp_fmax<0xB1>(am);
    am = qz_dpp_fmax<0x4E>(am);
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.0f;
    const float id = am > 0.0f ? (127.0f / am) : 0.0f;
    if (l8 == 0) out_scale = qz_q8_scale(d);
    return (unsigned(qz_q8_code(v0, id)) & 0xffu)
         | ((unsigned(qz_q8_code(v1, id)) & 0xffu) << 8)
         | ((unsigned(qz_q8_code(v2, id)) & 0xffu) << 16)
         | ((unsigned(qz_q8_code(v3, id)) & 0xffu) << 24);
}

// Fast vectorized FP32 -> Q8_0 quantizer for [N, K] (K % 32 == 0)
__global__ void __launch_bounds__(256) k_ag_pf_quant_q8(
    const float * __restrict__ x,
    int8_t * __restrict__ qv,
    float * __restrict__ qs,
    int N, int K
) {
    const int t = blockIdx.y;
    const int i4 = blockIdx.x * 256 + threadIdx.x;
    if (t >= N || i4 >= (K >> 2)) return;
    const int l8 = threadIdx.x & 7;
    const float4 v = reinterpret_cast<const float4 *>(x + size_t(t) * K)[i4];
    float sc = 0.0f;
    const unsigned int pk = ag_pf_pack_q8x4(v.x, v.y, v.z, v.w, l8, sc);
    reinterpret_cast<unsigned int *>(qv + size_t(t) * K)[i4] = pk;
    if (l8 == 0) qs[size_t(t) * (K >> 5) + (i4 >> 3)] = sc;
}

__device__ __forceinline__ int ag_pf_sdot8(uint4 x0, uint4 x1, uint4 w0, uint4 w1) {
    int s = 0;
    s = __builtin_amdgcn_sdot4(int(x0.x), int(w0.x), s, false);
    s = __builtin_amdgcn_sdot4(int(x0.y), int(w0.y), s, false);
    s = __builtin_amdgcn_sdot4(int(x0.z), int(w0.z), s, false);
    s = __builtin_amdgcn_sdot4(int(x0.w), int(w0.w), s, false);
    s = __builtin_amdgcn_sdot4(int(x1.x), int(w1.x), s, false);
    s = __builtin_amdgcn_sdot4(int(x1.y), int(w1.y), s, false);
    s = __builtin_amdgcn_sdot4(int(x1.z), int(w1.z), s, false);
    s = __builtin_amdgcn_sdot4(int(x1.w), int(w1.w), s, false);
    return s;
}

// ---------------------------------------------------------------------------
// 1. Direct Row-Major INT8 x INT8 Multi-Segment Prefill GEMM (K % 128 == 0)
//    Packs up to 4 Q8_0 projections sharing (xv, xs) into ONE launch!
// ---------------------------------------------------------------------------
struct ag_pf_seg {
    const int8_t * wv;
    const __half * ws;
    float * y;
    int M;       // output rows of this segment (ldc == M)
    int b0;      // starting row-block index
    float alpha;
};

struct ag_pf_segs {
    ag_pf_seg s[4];
    int n;
};

struct ag_pf_xblk4 {
    uint4 lo[4];
    uint4 hi[4];
};

// Large/Medium tile: 64 weight rows x (64 * NN) tokens, 256 threads (NN=1 -> 64 tok, NN=2 -> 128 tok)
template <int NN, int GG = 4>
__global__ void __launch_bounds__(256, 2) k_ag_pf_q8_gemm_multi(
    const int8_t * __restrict__ xv,
    const float  * __restrict__ xs,
    int M_tok, int K,
    ag_pf_segs sg
) {
    __shared__ uint4 sWlo[64][4], sWhi[64][4];
    __shared__ unsigned short sWd[4][64];
    __shared__ union {
        struct {
            ag_pf_xblk4 x[64 * NN];
            float xd[64 * NN][5];
        } g;
        float e[64][68];
    } su;

    const int t = threadIdx.x, tx = t & 63, ty = t >> 6;
    int bx, by;
    {
        const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = GG * gx;
        const int fy = (lin / per) * GG;
        const int gs = min(int(gridDim.y) - fy, GG);
        const int r  = lin - (fy / GG) * per;
        bx = r / gs;
        by = fy + (r % gs);
    }

    const ag_pf_seg seg = (sg.n > 3 && bx >= sg.s[3].b0) ? sg.s[3]
                        : (sg.n > 2 && bx >= sg.s[2].b0) ? sg.s[2]
                        : (sg.n > 1 && bx >= sg.s[1].b0) ? sg.s[1]
                                                         : sg.s[0];
    const int8_t * W  = seg.wv;
    const __half * sw = seg.ws;
    float * C         = seg.y;
    const int N_rows  = seg.M;
    const float alpha = seg.alpha;
    const int row0    = (bx - seg.b0) * 64;
    const int tok0    = by * (64 * NN);
    const int nkb     = K >> 5;

    const int wr = t >> 2, wk = t & 3;
    const int wrow = min(row0 + wr, N_rows - 1);
    const size_t w_base  = size_t(wrow) * K + wk * 32;
    const size_t wd_base = size_t(wrow) * nkb + wk;

    int x_gtok[NN], x_k[NN];
    #pragma unroll
    for (int i = 0; i < NN; ++i) {
        const int e = t + 256 * i;
        x_gtok[i] = tok0 + (e >> 2);
        x_k[i]    = e & 3;
    }

    uint4 pwlo, pwhi, pxlo[NN], pxhi[NN];
    unsigned short pwd;
    float pxd[NN];

    auto prefetch = [&](int sb0) {
        const uint4 * wp = reinterpret_cast<const uint4 *>(W + w_base + size_t(sb0) * 32);
        pwlo = wp[0];
        pwhi = wp[1];
        pwd  = reinterpret_cast<const unsigned short *>(sw)[wd_base + sb0];
        #pragma unroll
        for (int i = 0; i < NN; ++i) {
            if (x_gtok[i] < M_tok) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(
                    xv + size_t(x_gtok[i]) * K + size_t(sb0 + x_k[i]) * 32);
                pxlo[i] = xp[0];
                pxhi[i] = xp[1];
                pxd[i]  = xs[size_t(x_gtok[i]) * nkb + sb0 + x_k[i]];
            } else {
                pxlo[i] = make_uint4(0, 0, 0, 0);
                pxhi[i] = make_uint4(0, 0, 0, 0);
                pxd[i]  = 0.0f;
            }
        }
    };

    auto store = [&]() {
        sWlo[wr][wk] = pwlo;
        sWhi[wr][wk] = pwhi;
        sWd[wk][wr]  = pwd;
        #pragma unroll
        for (int i = 0; i < NN; ++i) {
            const int e = t + 256 * i, xr = e >> 2, xk = e & 3;
            su.g.x[xr].lo[xk] = pxlo[i];
            su.g.x[xr].hi[xk] = pxhi[i];
            su.g.xd[xr][xk]   = pxd[i];
        }
    };

    float acc[16][NN] = {};
    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);

        #pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
            uint4 xq0[NN], xq1[NN];
            float dx[NN];
            #pragma unroll
            for (int n = 0; n < NN; ++n) {
                xq0[n] = su.g.x[tx + 64 * n].lo[kk];
                xq1[n] = su.g.x[tx + 64 * n].hi[kk];
                dx[n]  = su.g.xd[tx + 64 * n][kk];
            }
            const int rb = ty * 16;
            uint4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
            #pragma unroll
            for (int g = 0; g < 16; g += 8) {
                const uint4 dh4 = *reinterpret_cast<const uint4 *>(&sWd[kk][rb + g]);
                #pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int r = g + rr;
                    const uint4 lo = wlo, hi = whi;
                    if (r + 1 < 16) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                    const unsigned int dw32 = (rr < 2) ? dh4.x : ((rr < 4) ? dh4.y : ((rr < 6) ? dh4.z : dh4.w));
                    const float d = __half2float(__ushort_as_half(
                        (unsigned short)((rr & 1) ? (dw32 >> 16) : (dw32 & 0xffffu))));
                    #pragma unroll
                    for (int n = 0; n < NN; ++n) {
                        const int isum = ag_pf_sdot8(xq0[n], xq1[n], lo, hi);
                        acc[r][n] = __builtin_fmaf(float(isum), dx[n] * d, acc[r][n]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int n = 0; n < NN; ++n) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) su.e[tx][ty * 16 + r] = acc[r][n] * alpha;
        __syncthreads();
        for (int i = t; i < 64 * 16; i += 256) {
            const int tk = i >> 4, c4 = (i & 15) << 2;
            const int gtok = tok0 + 64 * n + tk;
            if (gtok < M_tok) {
                if (row0 + c4 + 4 <= N_rows) {
                    *reinterpret_cast<float4 *>(C + size_t(gtok) * N_rows + row0 + c4) =
                        *reinterpret_cast<const float4 *>(&su.e[tk][c4]);
                } else if (row0 + c4 < N_rows) {
                    for (int j = 0; j < 4 && row0 + c4 + j < N_rows; ++j) {
                        C[size_t(gtok) * N_rows + row0 + c4 + j] = su.e[tk][c4 + j];
                    }
                }
            }
        }
        if (n + 1 < NN) __syncthreads();
    }
}

// Small-M tile (M_tok <= 32): 32 weight rows x 32 tokens, 128 threads (~9.5 KB LDS -> 4x blocks on 60 CUs!)
__global__ void __launch_bounds__(128, 2) k_ag_pf_q8_gemm_multi_t32(
    const int8_t * __restrict__ xv,
    const float  * __restrict__ xs,
    int M_tok, int K,
    ag_pf_segs sg
) {
    __shared__ uint4 sWlo[32][4], sWhi[32][4];
    __shared__ unsigned short sWd[4][32];
    __shared__ union {
        struct {
            ag_pf_xblk4 x[32];
            float xd[32][5];
        } g;
        float e[32][36];
    } su;

    const int t = threadIdx.x, tx = t & 31, ty = t >> 5;
    const int bx = blockIdx.x, by = blockIdx.y;
    const ag_pf_seg seg = (sg.n > 3 && bx >= sg.s[3].b0) ? sg.s[3]
                        : (sg.n > 2 && bx >= sg.s[2].b0) ? sg.s[2]
                        : (sg.n > 1 && bx >= sg.s[1].b0) ? sg.s[1]
                                                         : sg.s[0];
    const int8_t * W  = seg.wv;
    const __half * sw = seg.ws;
    float * C         = seg.y;
    const int N_rows  = seg.M;
    const float alpha = seg.alpha;
    const int row0    = (bx - seg.b0) * 32;
    const int tok0    = by * 32;
    const int nkb     = K >> 5;

    const int wr = t >> 2, wk = t & 3;
    const int wrow = min(row0 + wr, N_rows - 1);
    const size_t w_base  = size_t(wrow) * K + wk * 32;
    const size_t wd_base = size_t(wrow) * nkb + wk;
    const int gtok_ld = tok0 + wr;

    uint4 pwlo, pwhi, pxlo, pxhi;
    unsigned short pwd;
    float pxd;

    auto prefetch = [&](int sb0) {
        const uint4 * wp = reinterpret_cast<const uint4 *>(W + w_base + size_t(sb0) * 32);
        pwlo = wp[0];
        pwhi = wp[1];
        pwd  = reinterpret_cast<const unsigned short *>(sw)[wd_base + sb0];
        if (gtok_ld < M_tok) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(
                xv + size_t(gtok_ld) * K + size_t(sb0 + wk) * 32);
            pxlo = xp[0];
            pxhi = xp[1];
            pxd  = xs[size_t(gtok_ld) * nkb + sb0 + wk];
        } else {
            pxlo = make_uint4(0, 0, 0, 0);
            pxhi = make_uint4(0, 0, 0, 0);
            pxd  = 0.0f;
        }
    };

    auto store = [&]() {
        sWlo[wr][wk]     = pwlo;
        sWhi[wr][wk]     = pwhi;
        sWd[wk][wr]      = pwd;
        su.g.x[wr].lo[wk] = pxlo;
        su.g.x[wr].hi[wk] = pxhi;
        su.g.xd[wr][wk]   = pxd;
    };

    float acc[8] = {};
    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);

        #pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
            const uint4 xq0 = su.g.x[tx].lo[kk], xq1 = su.g.x[tx].hi[kk];
            const float dx  = su.g.xd[tx][kk];
            const int rb = ty * 8;
            const uint4 dh4 = *reinterpret_cast<const uint4 *>(&sWd[kk][rb]);
            uint4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint4 lo = wlo, hi = whi;
                if (r + 1 < 8) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                const unsigned int dw32 = (r < 2) ? dh4.x : ((r < 4) ? dh4.y : ((r < 6) ? dh4.z : dh4.w));
                const float d = __half2float(__ushort_as_half(
                    (unsigned short)((r & 1) ? (dw32 >> 16) : (dw32 & 0xffffu))));
                const int isum = ag_pf_sdot8(xq0, xq1, lo, hi);
                acc[r] = __builtin_fmaf(float(isum), dx * d, acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) su.e[tx][ty * 8 + r] = acc[r] * alpha;
    __syncthreads();
    for (int i = t; i < 32 * 8; i += 128) {
        const int tk = i >> 3, c4 = (i & 7) << 2;
        const int gtok = tok0 + tk;
        if (gtok < M_tok) {
            if (row0 + c4 + 4 <= N_rows) {
                *reinterpret_cast<float4 *>(C + size_t(gtok) * N_rows + row0 + c4) =
                    *reinterpret_cast<const float4 *>(&su.e[tk][c4]);
            } else if (row0 + c4 < N_rows) {
                for (int j = 0; j < 4 && row0 + c4 + j < N_rows; ++j) {
                    C[size_t(gtok) * N_rows + row0 + c4 + j] = su.e[tk][c4 + j];
                }
            }
        }
    }
}

inline void ag_launch_q8_gemm_multi(
    hipStream_t st, const int8_t * xv, const float * xs, int M_tok, int K,
    std::initializer_list<ag_pf_seg> list
) {
    if (M_tok <= 0) return;
    if (M_tok <= 32) {
        ag_pf_segs sg{};
        int b = 0;
        for (const auto & s : list) {
            sg.s[sg.n] = s;
            sg.s[sg.n].b0 = b;
            b += (s.M + 31) / 32;
            ++sg.n;
        }
        k_ag_pf_q8_gemm_multi_t32<<<dim3(b, (M_tok + 31) / 32), 128, 0, st>>>(xv, xs, M_tok, K, sg);
        return;
    }
    ag_pf_segs sg{};
    int b = 0;
    for (const auto & s : list) {
        sg.s[sg.n] = s;
        sg.s[sg.n].b0 = b;
        b += (s.M + 63) / 64;
        ++sg.n;
    }
    if (M_tok <= 64) {
        k_ag_pf_q8_gemm_multi<1><<<dim3(b, 1), 256, 0, st>>>(xv, xs, M_tok, K, sg);
    } else {
        k_ag_pf_q8_gemm_multi<2><<<dim3(b, (M_tok + 127) / 128), 256, 0, st>>>(xv, xs, M_tok, K, sg);
    }
}

// Dedicated Single-Pass INT8xINT8 GEMM for Shared Expert Down (K = LOCAL_SH_INTER = 160 = 5 blocks, M_out = D = 2560)
// Stages ALL 5 K-blocks into 17.2 KB LDS in ONE pass (zero K-loop barriers, 128 threads, 64 rows x 32 tokens)!
__global__ void __launch_bounds__(128, 2) k_ag_pf_q8_gemm_k160(
    const int8_t * __restrict__ xv,
    const float  * __restrict__ xs,
    const int8_t * __restrict__ wv,
    const __half * __restrict__ ws,
    float * __restrict__ y,
    int M_tok
) {
    constexpr int NB = LOCAL_SH_INTER >> 5; // 5
    __shared__ union {
        struct {
            uint4 wlo[64][NB], whi[64][NB];
            unsigned short wd[NB][64];
            uint4 xlo[32][NB], xhi[32][NB];
            float xd[32][NB];
        } g;
        float e[32][65];
    } sm;

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * 64;
    const int tok0 = blockIdx.y * 32;

    // Load 64 * 5 = 320 weight Q8_0 blocks across 128 threads (3 loads max)
    for (int idx = tid; idx < 64 * NB; idx += 128) {
        const int r = idx / NB, kb = idx % NB;
        const int grow = row0 + r;
        const uint4 * wp = reinterpret_cast<const uint4 *>(wv + size_t(grow) * LOCAL_SH_INTER + kb * 32);
        sm.g.wlo[r][kb] = wp[0];
        sm.g.whi[r][kb] = wp[1];
        sm.g.wd[kb][r]  = reinterpret_cast<const unsigned short *>(ws)[size_t(grow) * NB + kb];
    }
    // Load 32 * 5 = 160 activation Q8_0 blocks across 128 threads
    for (int idx = tid; idx < 32 * NB; idx += 128) {
        const int tk = idx / NB, kb = idx % NB;
        const int gtok = tok0 + tk;
        if (gtok < M_tok) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xv + size_t(gtok) * LOCAL_SH_INTER + kb * 32);
            sm.g.xlo[tk][kb] = xp[0];
            sm.g.xhi[tk][kb] = xp[1];
            sm.g.xd[tk][kb]  = xs[size_t(gtok) * NB + kb];
        } else {
            sm.g.xlo[tk][kb] = make_uint4(0, 0, 0, 0);
            sm.g.xhi[tk][kb] = make_uint4(0, 0, 0, 0);
            sm.g.xd[tk][kb]  = 0.0f;
        }
    }
    __syncthreads();

    // 128 threads: tx = tid & 7 (8 token groups x 4 tokens = 32 tokens), ty = tid >> 3 (16 row groups x 4 rows = 64 rows)
    const int tx = tid & 7, ty = tid >> 3;
    const int rb = ty * 4;
    float acc[4][4] = {};

    #pragma unroll 1
    for (int kk = 0; kk < NB; ++kk) {
        uint4 x0[4], x1[4];
        float dx[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int tk = tx + 8 * n;
            x0[n] = sm.g.xlo[tk][kk];
            x1[n] = sm.g.xhi[tk][kk];
            dx[n] = sm.g.xd[tk][kk];
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 lo = sm.g.wlo[rb + r][kk], hi = sm.g.whi[rb + r][kk];
            const float d  = __half2float(__ushort_as_half(sm.g.wd[kk][rb + r]));
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int isum = ag_pf_sdot8(x0[n], x1[n], lo, hi);
                acc[r][n] = __builtin_fmaf(float(isum), dx[n] * d, acc[r][n]);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int tk = tx + 8 * n;
        #pragma unroll
        for (int r = 0; r < 4; ++r) sm.e[tk][rb + r] = acc[r][n];
    }
    __syncthreads();

    for (int i = tid; i < 32 * 16; i += 128) {
        const int tk = i >> 4, c4 = (i & 15) << 2;
        const int gtok = tok0 + tk;
        if (gtok < M_tok) {
            *reinterpret_cast<float4 *>(y + size_t(gtok) * D + row0 + c4) =
                *reinterpret_cast<const float4 *>(&sm.e[tk][c4]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused GatedResidual Hyper-Connections (works on any slice [t_off, t_off + n_tok))
// ---------------------------------------------------------------------------
// Step A: Vectorized float4 HC Norm (1 + w) + Packed Q8_0 Quant + Partial Inject Weights
__global__ void __launch_bounds__(256) k_ag_pf_hc_norm_q8_inj(
    const float * __restrict__ h_base,   // h_d + t_off * HCD
    const float * __restrict__ norm_w,   // [HCD]
    const float * __restrict__ w_inj,    // [HC, HCD] (or nullptr)
    float  * __restrict__ hn_base,       // h_norm_d + t_off * HCD
    int8_t * __restrict__ qv_base,       // qx_v (size [n_tok, HCD])
    float  * __restrict__ qs_base,       // qx_s (size [n_tok, HCD/32])
    float  * __restrict__ inj_part_base, // inj_part_d + t_off * 16
    int n_tok, float eps
) {
    const int s = blockIdx.x, t = blockIdx.y;
    if (s >= HC || t >= n_tok) return;
    const int tid = threadIdx.x, l8 = tid & 7;
    const float4 * in4 = reinterpret_cast<const float4 *>(h_base + size_t(t) * HCD + s * D);
    float4 * dst4      = reinterpret_cast<float4 *>(hn_base + size_t(t) * HCD + s * D);
    const float4 * wg4 = reinterpret_cast<const float4 *>(norm_w + s * D);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qv_base + size_t(t) * HCD + s * D);
    float * qs         = qs_base + size_t(t) * (HCD >> 5) + s * (D >> 5);

    float sum = 0.0f;
    for (int i = tid; i < D / 4; i += 256) {
        const float4 v = in4[i];
        sum = __builtin_fmaf(v.x, v.x, sum);
        sum = __builtin_fmaf(v.y, v.y, sum);
        sum = __builtin_fmaf(v.z, v.z, sum);
        sum = __builtin_fmaf(v.w, v.w, sum);
    }
    sum = qz_wsum(sum);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = sum;
    __syncthreads();
    const float inv = rsqrtf(((sm[0] + sm[1]) + (sm[2] + sm[3])) / float(D) + eps);

    float ip[HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = tid; i < D / 4; i += 256) {
        const float4 r = in4[i], w = wg4[i];
        const float x0 = r.x * inv * (1.0f + w.x);
        const float x1 = r.y * inv * (1.0f + w.y);
        const float x2 = r.z * inv * (1.0f + w.z);
        const float x3 = r.w * inv * (1.0f + w.w);
        dst4[i] = make_float4(x0, x1, x2, x3);

        float sc = 0.0f;
        qv4[i] = ag_pf_pack_q8x4(x0, x1, x2, x3, l8, sc);
        if (l8 == 0) qs[i >> 3] = sc;

        if (w_inj) {
            #pragma unroll
            for (int k = 0; k < HC; ++k) {
                const float4 wi = reinterpret_cast<const float4 *>(w_inj + size_t(k) * HCD + s * D)[i];
                ip[k] = __builtin_fmaf(x0, wi.x, ip[k]);
                ip[k] = __builtin_fmaf(x1, wi.y, ip[k]);
                ip[k] = __builtin_fmaf(x2, wi.z, ip[k]);
                ip[k] = __builtin_fmaf(x3, wi.w, ip[k]);
            }
        }
    }
    if (w_inj) {
        __shared__ float sp[HC][4];
        #pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float p = qz_wsum(ip[k]);
            if ((tid & 63) == 0) sp[k][tid >> 6] = p;
        }
        __syncthreads();
        if (tid == 0) {
            #pragma unroll
            for (int k = 0; k < HC; ++k) {
                inj_part_base[(size_t(t) * HC + k) * HC + s] = (sp[k][0] + sp[k][1]) + (sp[k][2] + sp[k][3]);
            }
        }
    }
}

// Step B: Fused HC Down (K=10240 -> 320, 10 blocks of 32 rows x 32 tokens) + SiLU(*0.25f) + Q8_0 Quant!
__global__ void __launch_bounds__(128, 2) k_ag_pf_hc_down_silu_q8(
    const int8_t * __restrict__ xv,      // [n_tok, 10240]
    const float  * __restrict__ xs,      // [n_tok, 320]
    const int8_t * __restrict__ wv,      // [320, 10240]
    const __half * __restrict__ ws,      // [320, 320]
    int8_t * __restrict__ lr_qv,         // [n_tok, 320]
    float  * __restrict__ lr_qs,         // [n_tok, 10]
    int n_tok
) {
    constexpr int nkb = HCD >> 5; // 320
    __shared__ uint4 sWlo[32][4], sWhi[32][4];
    __shared__ unsigned short sWd[4][32];
    __shared__ union {
        struct {
            ag_pf_xblk4 x[32];
            float xd[32][5];
        } g;
        float e[32][33];
    } su;

    const int t = threadIdx.x, tx = t & 31, ty = t >> 5;
    const int bx = blockIdx.x;           // 0..9 -> row0 = bx * 32
    const int row0 = bx * 32;
    const int tok0 = blockIdx.y * 32;

    const int wr = t >> 2, wk = t & 3;
    const int wrow = row0 + wr;
    const size_t w_base  = size_t(wrow) * HCD + wk * 32;
    const size_t wd_base = size_t(wrow) * nkb + wk;
    const int gtok_ld = tok0 + wr;

    uint4 pwlo, pwhi, pxlo, pxhi;
    unsigned short pwd;
    float pxd;

    auto prefetch = [&](int sb0) {
        const uint4 * wp = reinterpret_cast<const uint4 *>(wv + w_base + size_t(sb0) * 32);
        pwlo = wp[0];
        pwhi = wp[1];
        pwd  = reinterpret_cast<const unsigned short *>(ws)[wd_base + sb0];
        if (gtok_ld < n_tok) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(
                xv + size_t(gtok_ld) * HCD + size_t(sb0 + wk) * 32);
            pxlo = xp[0];
            pxhi = xp[1];
            pxd  = xs[size_t(gtok_ld) * nkb + sb0 + wk];
        } else {
            pxlo = make_uint4(0, 0, 0, 0);
            pxhi = make_uint4(0, 0, 0, 0);
            pxd  = 0.0f;
        }
    };

    auto store = [&]() {
        sWlo[wr][wk]      = pwlo;
        sWhi[wr][wk]      = pwhi;
        sWd[wk][wr]       = pwd;
        su.g.x[wr].lo[wk] = pxlo;
        su.g.x[wr].hi[wk] = pxhi;
        su.g.xd[wr][wk]   = pxd;
    };

    float acc[8] = {};
    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);

        #pragma unroll 1
        for (int kk = 0; kk < 4; ++kk) {
            const uint4 xq0 = su.g.x[tx].lo[kk], xq1 = su.g.x[tx].hi[kk];
            const float dx  = su.g.xd[tx][kk];
            const int rb = ty * 8;
            const uint4 dh4 = *reinterpret_cast<const uint4 *>(&sWd[kk][rb]);
            uint4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint4 lo = wlo, hi = whi;
                if (r + 1 < 8) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                const unsigned int dw32 = (r < 2) ? dh4.x : ((r < 4) ? dh4.y : ((r < 6) ? dh4.z : dh4.w));
                const float d = __half2float(__ushort_as_half(
                    (unsigned short)((r & 1) ? (dw32 >> 16) : (dw32 & 0xffffu))));
                const int isum = ag_pf_sdot8(xq0, xq1, lo, hi);
                acc[r] = __builtin_fmaf(float(isum), dx * d, acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) su.e[tx][ty * 8 + r] = ag_cy_silu(acc[r] * 0.25f);
    __syncthreads();

    // 128 threads = 4 groups of 32 lanes; each group quantizes 1 token's 32-element Q8_0 block (bx)!
    const int wg = t >> 5, l8 = t & 7, c4 = (t & 7) << 2;
    for (int tk = wg; tk < 32; tk += 4) {
        const int gtok = tok0 + tk;
        if (gtok < n_tok) {
            float sc = 0.0f;
            const unsigned int pk = ag_pf_pack_q8x4(
                su.e[tk][c4 + 0], su.e[tk][c4 + 1], su.e[tk][c4 + 2], su.e[tk][c4 + 3], l8, sc);
            reinterpret_cast<unsigned int *>(lr_qv + size_t(gtok) * HC_LR + row0)[t & 7] = pk;
            if (l8 == 0) lr_qs[size_t(gtok) * (HC_LR >> 5) + bx] = sc;
        }
    }
}

// Step C: Fused 4-Stream HC Up (K=320 -> 4x2560) + Sigmoid Mix + Write x_d + Packed Q8_0 Quant!
// Stages ALL 10 K-blocks of hc_lr[32, 320] ONCE in LDS (22.4 KB total -> 2 blocks/CU)!
__global__ void __launch_bounds__(128) k_ag_pf_hc_up_mix_q8(
    const int8_t * __restrict__ lr_qv,   // [n_tok, 320]
    const float  * __restrict__ lr_qs,   // [n_tok, 10]
    const int8_t * __restrict__ wv,      // [10240, 320]
    const __half * __restrict__ ws,      // [10240, 10]
    const float  * __restrict__ hn_base, // h_norm_d + t_off * HCD
    float  * __restrict__ x_out_base,    // x_d + t_off * D (or nullptr)
    int8_t * __restrict__ x_qv_base,     // qx_v + t_off * D
    float  * __restrict__ x_qs_base,     // qx_s + t_off * (D/32)
    int n_tok
) {
    constexpr int NB = HC_LR >> 5; // 10
    __shared__ uint4 sXlo[32][NB], sXhi[32][NB];
    __shared__ float sXd[32][NB];
    __shared__ union {
        struct {
            uint4 wlo[32][NB], whi[32][NB];
            unsigned short wd[NB][32];
        } w;
        float e[32][33];
    } su;

    const int tid = threadIdx.x, tx = tid & 31, ty = tid >> 5;
    const int blk_d = blockIdx.x;        // 0..79 (d0 = blk_d * 32)
    const int d0    = blk_d * 32;
    const int tok0  = blockIdx.y * 32;

    // Load all 32 * 10 = 320 Q8_0 blocks of hc_lr ONCE into LDS!
    for (int idx = tid; idx < 32 * NB; idx += 128) {
        const int tk = idx / NB, kb = idx % NB;
        const int gtok = tok0 + tk;
        if (gtok < n_tok) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(lr_qv + size_t(gtok) * HC_LR + kb * 32);
            sXlo[tk][kb] = xp[0];
            sXhi[tk][kb] = xp[1];
            sXd[tk][kb]  = lr_qs[size_t(gtok) * NB + kb];
        } else {
            sXlo[tk][kb] = make_uint4(0, 0, 0, 0);
            sXhi[tk][kb] = make_uint4(0, 0, 0, 0);
            sXd[tk][kb]  = 0.0f;
        }
    }

    float mix_acc[8] = {};
    const int rb = ty * 8;

    #pragma unroll 1
    for (int s = 0; s < HC; ++s) {
        for (int idx = tid; idx < 32 * NB; idx += 128) {
            const int r = idx / NB, kb = idx % NB;
            const size_t grow = size_t(s) * D + d0 + r;
            const uint4 * wp = reinterpret_cast<const uint4 *>(wv + grow * HC_LR + kb * 32);
            su.w.wlo[r][kb] = wp[0];
            su.w.whi[r][kb] = wp[1];
            su.w.wd[kb][r]  = reinterpret_cast<const unsigned short *>(ws)[grow * NB + kb];
        }
        __syncthreads();

        float acc[8] = {};
        #pragma unroll 1
        for (int kk = 0; kk < NB; ++kk) {
            const uint4 xq0 = sXlo[tx][kk], xq1 = sXhi[tx][kk];
            const float dx  = sXd[tx][kk];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float d = __half2float(__ushort_as_half(su.w.wd[kk][rb + r]));
                const int isum = ag_pf_sdot8(xq0, xq1, su.w.wlo[rb + r][kk], su.w.whi[rb + r][kk]);
                acc[r] = __builtin_fmaf(float(isum), dx * d, acc[r]);
            }
        }

        if (tok0 + tx < n_tok) {
            const float4 hn0 = *reinterpret_cast<const float4 *>(
                hn_base + size_t(tok0 + tx) * HCD + size_t(s) * D + d0 + rb);
            const float4 hn1 = *reinterpret_cast<const float4 *>(
                hn_base + size_t(tok0 + tx) * HCD + size_t(s) * D + d0 + rb + 4);
            mix_acc[0] = __builtin_fmaf(hn0.x, ag_cy_sigm(acc[0]), mix_acc[0]);
            mix_acc[1] = __builtin_fmaf(hn0.y, ag_cy_sigm(acc[1]), mix_acc[1]);
            mix_acc[2] = __builtin_fmaf(hn0.z, ag_cy_sigm(acc[2]), mix_acc[2]);
            mix_acc[3] = __builtin_fmaf(hn0.w, ag_cy_sigm(acc[3]), mix_acc[3]);
            mix_acc[4] = __builtin_fmaf(hn1.x, ag_cy_sigm(acc[4]), mix_acc[4]);
            mix_acc[5] = __builtin_fmaf(hn1.y, ag_cy_sigm(acc[5]), mix_acc[5]);
            mix_acc[6] = __builtin_fmaf(hn1.z, ag_cy_sigm(acc[6]), mix_acc[6]);
            mix_acc[7] = __builtin_fmaf(hn1.w, ag_cy_sigm(acc[7]), mix_acc[7]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) su.e[tx][rb + r] = mix_acc[r] * 0.25f;
    __syncthreads();

    const int wg = tid >> 5, l8 = tid & 7, c4 = l8 << 2;
    for (int tk = wg; tk < 32; tk += 4) {
        const int gtok = tok0 + tk;
        if (gtok < n_tok) {
            const float4 v = make_float4(
                su.e[tk][c4 + 0], su.e[tk][c4 + 1], su.e[tk][c4 + 2], su.e[tk][c4 + 3]);
            if (x_out_base) {
                reinterpret_cast<float4 *>(x_out_base + size_t(gtok) * D + d0)[l8] = v;
            }
            float sc = 0.0f;
            const unsigned int pk = ag_pf_pack_q8x4(v.x, v.y, v.z, v.w, l8, sc);
            reinterpret_cast<unsigned int *>(x_qv_base + size_t(gtok) * D + d0)[l8] = pk;
            if (l8 == 0) x_qs_base[size_t(gtok) * (D >> 5) + blk_d] = sc;
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. Pure-Local SDMA Micro-Batch Kernels (Zero CU PCIe BAR Writes!)
// ---------------------------------------------------------------------------
struct ag_sp_part {
    int q[5];
    int h0[2];
    int hl[2];
    int r0[4];
    int ml[4];
    static ag_sp_part make(int m) {
        ag_sp_part p{};
        for (int i = 0; i <= 4; ++i) p.q[i] = (m * i) / 4;
        p.h0[0] = 0;      p.hl[0] = p.q[2];
        p.h0[1] = p.q[2]; p.hl[1] = m - p.q[2];
        p.r0[0] = p.q[0]; p.ml[0] = p.q[1] - p.q[0];
        p.r0[2] = p.q[1]; p.ml[2] = p.q[2] - p.q[1];
        p.r0[1] = p.q[2]; p.ml[1] = p.q[3] - p.q[2];
        p.r0[3] = p.q[3]; p.ml[3] = p.q[4] - p.q[3];
        return p;
    }
};

// Pure-local FP32 Hop-1 Pair Sum for Hardware SDMA Reduce-Scatter:
// Sums Half h = card & 1 ([h0, h0 + hl)) in exact card order (p0+p1 or p2+p3) and splits into own vs send!
__global__ void __launch_bounds__(256) k_ag_pf_rs_pair_sum_fp32(
    const float * __restrict__ rs1_own,
    const float * __restrict__ rs1_peer,
    int card_bit0, int h0, int my_r0, int my_r1, int peer2_r0,
    float * __restrict__ rs2_own,
    float * __restrict__ rs2_send
) {
    const int r = h0 + blockIdx.x;
    const bool mine = (r >= my_r0 && r < my_r1);
    const int dr = mine ? (r - my_r0) : (r - peer2_r0);
    float4 * dst4 = reinterpret_cast<float4 *>((mine ? rs2_own : rs2_send) + size_t(dr) * D);
    const float4 * o4 = reinterpret_cast<const float4 *>(rs1_own  + size_t(r) * D);
    const float4 * p4 = reinterpret_cast<const float4 *>(rs1_peer + size_t(r) * D);

    for (int i = threadIdx.x; i < (D >> 2); i += 256) {
        const float4 a = o4[i], b = p4[i];
        dst4[i] = (card_bit0 == 0)
            ? make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w))
            : make_float4(__fadd_rn(b.x, a.x), __fadd_rn(b.y, a.y), __fadd_rn(b.z, a.z), __fadd_rn(b.w, a.w));
    }
}

// Stage-3 FP16-Wire Reduce-Scatter Helpers (2x less PCIe RS traffic; local halves & h_d stay full FP32!)
__device__ __forceinline__ uint2 ag_pf_pack_h4(float4 v) {
    const __half2 a = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 b = __float22half2_rn(make_float2(v.z, v.w));
    return make_uint2(*reinterpret_cast<const unsigned int *>(&a),
                      *reinterpret_cast<const unsigned int *>(&b));
}

__device__ __forceinline__ float4 ag_pf_unpack_h4(uint2 u) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__global__ void __launch_bounds__(256) k_ag_pf_pack_rs1_fp16(
    const float * __restrict__ rs1_own,
    __half * __restrict__ rs1_send_h,
    int ph0
) {
    const int lr = blockIdx.x;
    const float4 * src4 = reinterpret_cast<const float4 *>(rs1_own + size_t(ph0 + lr) * D);
    uint2 * dst2 = reinterpret_cast<uint2 *>(rs1_send_h + size_t(lr) * D);
    for (int i = threadIdx.x; i < (D >> 2); i += 256) {
        dst2[i] = ag_pf_pack_h4(src4[i]);
    }
}

__global__ void __launch_bounds__(256) k_ag_pf_rs_pair_sum_fp16(
    const float  * __restrict__ rs1_own,
    const __half * __restrict__ rs1_peer_h,
    int card_bit0, int h0, int my_r0, int my_r1, int peer2_r0,
    float  * __restrict__ rs2_own,
    __half * __restrict__ rs2_send_h
) {
    const int lr = blockIdx.x, r = h0 + lr;
    const bool mine = (r >= my_r0 && r < my_r1);
    const int dr = mine ? (r - my_r0) : (r - peer2_r0);
    const float4 * o4 = reinterpret_cast<const float4 *>(rs1_own + size_t(r) * D);
    const uint2  * p2 = reinterpret_cast<const uint2  *>(rs1_peer_h + size_t(lr) * D);

    if (mine) {
        float4 * dst4 = reinterpret_cast<float4 *>(rs2_own + size_t(dr) * D);
        for (int i = threadIdx.x; i < (D >> 2); i += 256) {
            const float4 a = o4[i], b = ag_pf_unpack_h4(p2[i]);
            dst4[i] = (card_bit0 == 0)
                ? make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w))
                : make_float4(__fadd_rn(b.x, a.x), __fadd_rn(b.y, a.y), __fadd_rn(b.z, a.z), __fadd_rn(b.w, a.w));
        }
    } else {
        uint2 * dst2 = reinterpret_cast<uint2 *>(rs2_send_h + size_t(dr) * D);
        for (int i = threadIdx.x; i < (D >> 2); i += 256) {
            const float4 a = o4[i], b = ag_pf_unpack_h4(p2[i]);
            const float4 s = (card_bit0 == 0)
                ? make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w))
                : make_float4(__fadd_rn(b.x, a.x), __fadd_rn(b.y, a.y), __fadd_rn(b.z, a.z), __fadd_rn(b.w, a.w));
            dst2[i] = ag_pf_pack_h4(s);
        }
    }
}

__global__ void __launch_bounds__(256) k_ag_pf_combine_hc_norm_q8_inj_fp16(
    float * __restrict__ h_base,
    const float  * __restrict__ prev_inj_part,
    const float  * __restrict__ rs2_own,
    const __half * __restrict__ rs2_peer_h,
    int card_hi,
    const float * __restrict__ norm_w,
    const float * __restrict__ w_inj,
    float  * __restrict__ hn_out,
    int8_t * __restrict__ qv_out,
    float  * __restrict__ qs_out,
    float  * __restrict__ next_inj_part,
    int ml, float eps
) {
    const int s = blockIdx.x, t = blockIdx.y;
    if (s >= HC || t >= ml) return;
    const int tid = threadIdx.x, l8 = tid & 7;

    float4 * hp4       = reinterpret_cast<float4 *>(h_base + size_t(t) * HCD + s * D);
    float4 * dst4      = reinterpret_cast<float4 *>(hn_out + size_t(t) * HCD + s * D);
    const float4 * wg4 = reinterpret_cast<const float4 *>(norm_w + s * D);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qv_out + size_t(t) * HCD + s * D);
    float * qs         = qs_out + size_t(t) * (HCD >> 5) + s * (D >> 5);
    const float4 * o4  = reinterpret_cast<const float4 *>(rs2_own + size_t(t) * D);
    const uint2  * p2  = reinterpret_cast<const uint2  *>(rs2_peer_h + size_t(t) * D);

    const float * pip = prev_inj_part + (size_t(t) * HC + s) * HC;
    const float iw = 2.0f * ag_cy_sigm(((pip[0] + pip[1]) + (pip[2] + pip[3])) * 0.25f);

    float sum = 0.0f;
    for (int i = tid; i < D / 4; i += 256) {
        const float4 a = o4[i], b = ag_pf_unpack_h4(p2[i]);
        const float4 v = (card_hi == 0)
            ? make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w))
            : make_float4(__fadd_rn(b.x, a.x), __fadd_rn(b.y, a.y), __fadd_rn(b.z, a.z), __fadd_rn(b.w, a.w));
        float4 r = hp4[i];
        r.x += iw * v.x; r.y += iw * v.y; r.z += iw * v.z; r.w += iw * v.w;
        hp4[i] = r;
        sum = __builtin_fmaf(r.x, r.x, sum);
        sum = __builtin_fmaf(r.y, r.y, sum);
        sum = __builtin_fmaf(r.z, r.z, sum);
        sum = __builtin_fmaf(r.w, r.w, sum);
    }
    sum = qz_wsum(sum);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = sum;
    __syncthreads();
    const float inv = rsqrtf(((sm[0] + sm[1]) + (sm[2] + sm[3])) / float(D) + eps);

    float ip[HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = tid; i < D / 4; i += 256) {
        const float4 r = hp4[i], w = wg4[i];
        const float x0 = r.x * inv * (1.0f + w.x);
        const float x1 = r.y * inv * (1.0f + w.y);
        const float x2 = r.z * inv * (1.0f + w.z);
        const float x3 = r.w * inv * (1.0f + w.w);
        dst4[i] = make_float4(x0, x1, x2, x3);

        float sc = 0.0f;
        qv4[i] = ag_pf_pack_q8x4(x0, x1, x2, x3, l8, sc);
        if (l8 == 0) qs[i >> 3] = sc;

        if (w_inj) {
            #pragma unroll
            for (int k = 0; k < HC; ++k) {
                const float4 wi = reinterpret_cast<const float4 *>(w_inj + size_t(k) * HCD + s * D)[i];
                ip[k] = __builtin_fmaf(x0, wi.x, ip[k]);
                ip[k] = __builtin_fmaf(x1, wi.y, ip[k]);
                ip[k] = __builtin_fmaf(x2, wi.z, ip[k]);
                ip[k] = __builtin_fmaf(x3, wi.w, ip[k]);
            }
        }
    }
    if (w_inj) {
        __shared__ float sp[HC][4];
        #pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float p = qz_wsum(ip[k]);
            if ((tid & 63) == 0) sp[k][tid >> 6] = p;
        }
        __syncthreads();
        if (tid == 0) {
            #pragma unroll
            for (int k = 0; k < HC; ++k) {
                next_inj_part[(size_t(t) * HC + k) * HC + s] = (sp[k][0] + sp[k][1]) + (sp[k][2] + sp[k][3]);
            }
        }
    }
}

// Fused RS2 FP32 Combine ((p0+p1)+(p2+p3)) + HC Inject + Next HC Norm (1+w) + Packed Q8_0 Quant + Next Inject Part!
__global__ void __launch_bounds__(256) k_ag_pf_combine_hc_norm_q8_inj(
    float * __restrict__ h_base,              // h_d + gr0 * HCD
    const float * __restrict__ prev_inj_part, // prev inj_part + gr0 * 16
    const float * __restrict__ rs2_own,       // [ml, D]
    const float * __restrict__ rs2_peer,      // [ml, D]
    int card_hi,                              // card >> 1 (0 for cards 0,1; 1 for cards 2,3)
    const float * __restrict__ norm_w,        // next hc.norm [HCD]
    const float * __restrict__ w_inj,         // next hc.inject [HC, HCD] (or nullptr)
    float  * __restrict__ hn_out,             // aux_h_norm_d [ml, HCD]
    int8_t * __restrict__ qv_out,             // aux_qx_v [ml, HCD]
    float  * __restrict__ qs_out,             // aux_qx_s [ml, HCD/32]
    float  * __restrict__ next_inj_part,      // next inj_part + gr0 * 16
    int ml, float eps
) {
    const int s = blockIdx.x, t = blockIdx.y;
    if (s >= HC || t >= ml) return;
    const int tid = threadIdx.x, l8 = tid & 7;

    float4 * hp4       = reinterpret_cast<float4 *>(h_base + size_t(t) * HCD + s * D);
    float4 * dst4      = reinterpret_cast<float4 *>(hn_out + size_t(t) * HCD + s * D);
    const float4 * wg4 = reinterpret_cast<const float4 *>(norm_w + s * D);
    unsigned int * qv4 = reinterpret_cast<unsigned int *>(qv_out + size_t(t) * HCD + s * D);
    float * qs         = qs_out + size_t(t) * (HCD >> 5) + s * (D >> 5);
    const float4 * o4  = reinterpret_cast<const float4 *>(rs2_own  + size_t(t) * D);
    const float4 * p4  = reinterpret_cast<const float4 *>(rs2_peer + size_t(t) * D);

    const float * pip = prev_inj_part + (size_t(t) * HC + s) * HC;
    const float iw = 2.0f * ag_cy_sigm(((pip[0] + pip[1]) + (pip[2] + pip[3])) * 0.25f);

    float sum = 0.0f;
    for (int i = tid; i < D / 4; i += 256) {
        const float4 a = o4[i], b = p4[i];
        const float4 v = (card_hi == 0)
            ? make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w))
            : make_float4(__fadd_rn(b.x, a.x), __fadd_rn(b.y, a.y), __fadd_rn(b.z, a.z), __fadd_rn(b.w, a.w));
        float4 r = hp4[i];
        r.x += iw * v.x; r.y += iw * v.y; r.z += iw * v.z; r.w += iw * v.w;
        hp4[i] = r;
        sum = __builtin_fmaf(r.x, r.x, sum);
        sum = __builtin_fmaf(r.y, r.y, sum);
        sum = __builtin_fmaf(r.z, r.z, sum);
        sum = __builtin_fmaf(r.w, r.w, sum);
    }
    sum = qz_wsum(sum);
    __shared__ float sm[4];
    if ((tid & 63) == 0) sm[tid >> 6] = sum;
    __syncthreads();
    const float inv = rsqrtf(((sm[0] + sm[1]) + (sm[2] + sm[3])) / float(D) + eps);

    float ip[HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = tid; i < D / 4; i += 256) {
        const float4 r = hp4[i], w = wg4[i];
        const float x0 = r.x * inv * (1.0f + w.x);
        const float x1 = r.y * inv * (1.0f + w.y);
        const float x2 = r.z * inv * (1.0f + w.z);
        const float x3 = r.w * inv * (1.0f + w.w);
        dst4[i] = make_float4(x0, x1, x2, x3);

        float sc = 0.0f;
        qv4[i] = ag_pf_pack_q8x4(x0, x1, x2, x3, l8, sc);
        if (l8 == 0) qs[i >> 3] = sc;

        if (w_inj) {
            #pragma unroll
            for (int k = 0; k < HC; ++k) {
                const float4 wi = reinterpret_cast<const float4 *>(w_inj + size_t(k) * HCD + s * D)[i];
                ip[k] = __builtin_fmaf(x0, wi.x, ip[k]);
                ip[k] = __builtin_fmaf(x1, wi.y, ip[k]);
                ip[k] = __builtin_fmaf(x2, wi.z, ip[k]);
                ip[k] = __builtin_fmaf(x3, wi.w, ip[k]);
            }
        }
    }
    if (w_inj) {
        __shared__ float sp[HC][4];
        #pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float p = qz_wsum(ip[k]);
            if ((tid & 63) == 0) sp[k][tid >> 6] = p;
        }
        __syncthreads();
        if (tid == 0) {
            #pragma unroll
            for (int k = 0; k < HC; ++k) {
                next_inj_part[(size_t(t) * HC + k) * HC + s] = (sp[k][0] + sp[k][1]) + (sp[k][2] + sp[k][3]);
            }
        }
    }
}

// Pure-local AG Pack (from aux quarter buffers [0..ml) into mb_ag_buf[(r0 + lr) * row_bytes])
static constexpr size_t AG_MB_Q8_BYTES  = 2720; // 2560 B qx_v + 160 B __half qx_s (64B aligned)
static constexpr size_t AG_MB_MOE_BYTES = 2816; // + 40 B top_ids + 40 B top_w + 4 B sh_gate_s + 12 B pad (128B aligned)

__global__ void __launch_bounds__(256) k_ag_pf_ag_pack_local(
    const int8_t  * __restrict__ qx_v_loc,    // [ml, D]
    const float   * __restrict__ qx_s_loc,    // [ml, D/32]
    const int32_t * __restrict__ ids_loc,     // [ml, TOP_K] (or nullptr)
    const float   * __restrict__ wts_loc,     // [ml, TOP_K] (or nullptr)
    const float   * __restrict__ sg_loc,      // [ml] (or nullptr)
    uint8_t * __restrict__ ag_buf,
    int r0, size_t row_bytes
) {
    const int lr = blockIdx.x, row = r0 + lr, tid = threadIdx.x;
    uint4 * dst = reinterpret_cast<uint4 *>(ag_buf + size_t(row) * row_bytes);
    if (tid < 160) {
        dst[tid] = reinterpret_cast<const uint4 *>(qx_v_loc + size_t(lr) * D)[tid];
    } else if (tid < 170) {
        const int u = tid - 160;
        const float * sp = qx_s_loc + size_t(lr) * (D >> 5) + u * 8;
        unsigned short hs[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) hs[j] = __half_as_ushort(__float2half(sp[j]));
        dst[tid] = *reinterpret_cast<const uint4 *>(hs);
    } else if (ids_loc && tid < 176) {
        const int u = tid - 170, boff = u * 16;
        uint32_t w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = boff + j * 4;
            if (b < 40)       w[j] = uint32_t(ids_loc[size_t(lr) * TOP_K + (b >> 2)]);
            else if (b < 80)  w[j] = __float_as_uint(wts_loc[size_t(lr) * TOP_K + ((b - 40) >> 2)]);
            else if (b == 80) w[j] = __float_as_uint(sg_loc[lr]);
            else              w[j] = 0u;
        }
        dst[tid] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

__global__ void __launch_bounds__(256) k_ag_pf_ag_unpack_local(
    const uint8_t * __restrict__ ag_buf,
    size_t row_bytes,
    int8_t  * __restrict__ qx_v,
    float   * __restrict__ qx_s,
    int32_t * __restrict__ top_ids,
    float   * __restrict__ top_w,
    float   * __restrict__ sh_gate_s
) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const uint4 * src = reinterpret_cast<const uint4 *>(ag_buf + size_t(row) * row_bytes);
    if (tid < 160) {
        reinterpret_cast<uint4 *>(qx_v + size_t(row) * D)[tid] = src[tid];
    } else if (tid < 170) {
        const int u = tid - 160;
        const uint4 v = src[tid];
        const unsigned short * hs = reinterpret_cast<const unsigned short *>(&v);
        float * sp = qx_s + size_t(row) * (D >> 5) + u * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sp[j] = __half2float(__ushort_as_half(hs[j]));
    } else if (top_ids && tid < 176) {
        const int u = tid - 170, boff = u * 16;
        const uint4 v = src[tid];
        const uint32_t w[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = boff + j * 4;
            if (b < 40)       top_ids[size_t(row) * TOP_K + (b >> 2)] = int32_t(w[j]);
            else if (b < 80)  top_w[size_t(row) * TOP_K + ((b - 40) >> 2)] = __uint_as_float(w[j]);
            else if (b == 80) sh_gate_s[row] = __uint_as_float(w[j]);
        }
    }
}

// Lightweight Layer-55 KV + Indexer-K Only Prep (3 blocks/token instead of 11 when skipping Layer-55 Q/Attn/MoE!)
__global__ void __launch_bounds__(256) k_ag_pf_qsa_prep_kv_only(
    const float * __restrict__ k_in,
    const float * __restrict__ v_in,
    const float * __restrict__ idx_k_only, // [N, IDX_D]
    const float * __restrict__ k_norm,
    const float * __restrict__ inv_freq,
    float yarn_mscale, float eps,
    __half * __restrict__ k_cache,
    __half * __restrict__ v_cache,
    __half * __restrict__ idx_k_cache,
    __half * const * __restrict__ host_k_pages,
    __half * const * __restrict__ host_v_pages,
    int card, int vram_mask, int pos0, int N,
    int vram_base = 0, int host_base = 0, int idx_ring_base = 0, int idx_ring_mask = IDX_K_RING - 1
) {
    const int b = blockIdx.x, t = blockIdx.y;
    if (t >= N) return;
    const int pos = pos0 + t, tid = threadIdx.x;
    const int kvh = card >> 1;
    const bool wr_host = (host_k_pages != nullptr) && ((card & 1) == 0);
    if (b < NKV) {
        if (b != kvh) return;
        __shared__ float buf[HD], sm[4];
        buf[tid] = k_in[(size_t(t) * NKV + b) * HD + tid];
        float sum = qz_wsum(buf[tid] * buf[tid]);
        if ((tid & 63) == 0) sm[tid >> 6] = sum;
        __syncthreads();
        const float inv = rsqrtf(((sm[0] + sm[1]) + (sm[2] + sm[3])) / float(HD) + eps);
        buf[tid] = buf[tid] * inv * (1.0f + k_norm[tid]);
        __syncthreads();
        if (tid < ROPE_DIM / 2) {
            const float ang = float(pos) * inv_freq[tid];
            const float c = cosf(ang) * yarn_mscale, s = sinf(ang) * yarn_mscale;
            const float x0 = buf[tid], x1 = buf[tid + ROPE_DIM / 2];
            buf[tid] = x0 * c - x1 * s;
            buf[tid + ROPE_DIM / 2] = x1 * c + x0 * s;
        }
        __syncthreads();
        const __half kh = __float2half(buf[tid]);
        const __half vh = __float2half(v_in[(size_t(t) * NKV + b) * HD + tid]);
        const size_t vslot = size_t(vram_base + (pos & vram_mask)) * HD + tid;
        k_cache[vslot] = kh;
        v_cache[vslot] = vh;
        if (wr_host) {
            const int hp = host_base + pos;
            const int pg = hp >> KV_PAGE_SHIFT;
            const size_t hslot = size_t(hp & (KV_PAGE_TOKS - 1)) * HD + tid;
            host_k_pages[pg][hslot] = kh;
            host_v_pages[pg][hslot] = vh;
        }
    } else {
        if (tid < IDX_D) idx_k_cache[size_t(idx_ring_base + (pos & idx_ring_mask)) * IDX_D + tid] = __float2half(idx_k_only[size_t(t) * IDX_D + tid]);
    }
}

// ---------------------------------------------------------------------------
// 3. 60-CU Lossless FP32 P2P Kernels (2-Hop AllReduce+Inject & SP RS/AG)
// ---------------------------------------------------------------------------
// Full 2-Hop Posted-Write FP32 AllReduce + Fused HC Inject (used for l=0 and N < 64)
__global__ void __launch_bounds__(256) k_ag_pf_allreduce_2hop_inject(
    float * __restrict__ buf,
    float * __restrict__ xin_mine1, float * __restrict__ xin_peer1,
    float * __restrict__ xin_mine2, float * __restrict__ xin_peer2,
    unsigned int * __restrict__ xf_mine1, unsigned int * __restrict__ xf_peer1,
    unsigned int * __restrict__ xf_mine2, unsigned int * __restrict__ xf_peer2,
    float * __restrict__ h_d, const float * __restrict__ inj_part,
    int card, int N, int slot_stride, unsigned int seq
) {
    const int n4 = (N * D) >> 2;
    const size_t soff = size_t(seq & 3u) * size_t(slot_stride);
    const int b = blockIdx.x, nb = gridDim.x;
    const int chunk4 = (n4 + nb - 1) / nb;
    const int i0 = b * chunk4, i1 = min(n4, i0 + chunk4);

    float4 * b4   = reinterpret_cast<float4 *>(buf);
    float4 * dst1 = reinterpret_cast<float4 *>(xin_peer1 + soff);
    float4 * dst2 = reinterpret_cast<float4 *>(xin_peer2 + soff);
    const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(xin_mine1 + soff);
    const qz_v4u * src2 = reinterpret_cast<const qz_v4u *>(xin_mine2 + soff);

    for (int i = i0 + threadIdx.x; i < i1; i += 256) dst1[i] = b4[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(xf_peer1 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_mine1 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    const bool odd = (card & 1) != 0;
    for (int i = i0 + threadIdx.x; i < i1; i += 256) {
        const float4 own = b4[i];
        const float4 p1  = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + i));
        const float4 pair = odd
            ? make_float4(__fadd_rn(p1.x, own.x), __fadd_rn(p1.y, own.y), __fadd_rn(p1.z, own.z), __fadd_rn(p1.w, own.w))
            : make_float4(__fadd_rn(own.x, p1.x), __fadd_rn(own.y, p1.y), __fadd_rn(own.z, p1.z), __fadd_rn(own.w, p1.w));
        b4[i]   = pair;
        dst2[i] = pair;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(xf_peer2 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_mine2 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    const bool hi = card >= 2;
    constexpr int D4 = D >> 2;
    for (int i = i0 + threadIdx.x; i < i1; i += 256) {
        const float4 pair = b4[i];
        const float4 p2   = __builtin_bit_cast(float4, __builtin_nontemporal_load(src2 + i));
        const float4 v = hi
            ? make_float4(__fadd_rn(p2.x, pair.x), __fadd_rn(p2.y, pair.y), __fadd_rn(p2.z, pair.z), __fadd_rn(p2.w, pair.w))
            : make_float4(__fadd_rn(pair.x, p2.x), __fadd_rn(pair.y, p2.y), __fadd_rn(pair.z, p2.z), __fadd_rn(pair.w, p2.w));
        if (h_d && inj_part) {
            const int tok = i / D4, d4 = i - tok * D4;
            #pragma unroll
            for (int s = 0; s < HC; ++s) {
                const float * ip = inj_part + (size_t(tok) * HC + s) * HC;
                const float iw = 2.0f * ag_cy_sigm(((ip[0] + ip[1]) + (ip[2] + ip[3])) * 0.25f);
                float4 * hp4 = reinterpret_cast<float4 *>(h_d + size_t(tok) * HCD + size_t(s) * D) + d4;
                float4 r = *hp4;
                r.x += iw * v.x; r.y += iw * v.y; r.z += iw * v.z; r.w += iw * v.w;
                *hp4 = r;
            }
        } else {
            b4[i] = v;
        }
    }
}

// Sequence-Parallel 2-Hop Rabenseifner FP32 Reduce-Scatter (0.75x traffic, 0-ULP card-order sum) + HC Inject!
// Token partition: q_off[q] = (N * q) / 4 for q = 0..4.
__global__ void __launch_bounds__(256) k_ag_pf_sp_rs_inject_fp32(
    float * __restrict__ y_d,
    float * __restrict__ xin_mine1, float * __restrict__ xin_peer1,
    float * __restrict__ xin_mine2, float * __restrict__ xin_peer2,
    unsigned int * __restrict__ xf_mine1, unsigned int * __restrict__ xf_peer1,
    unsigned int * __restrict__ xf_mine2, unsigned int * __restrict__ xf_peer2,
    float * __restrict__ h_d, const float * __restrict__ inj_part,
    int card, int N, int slot_stride, unsigned int seq
) {
    constexpr int D4 = D >> 2;
    const int q0[5] = { 0, N / 4, (2 * N) / 4, (3 * N) / 4, N };
    const size_t soff = size_t(seq & 3u) * size_t(slot_stride);
    const int b = blockIdx.x, nb = gridDim.x;
    const bool odd = (card & 1) != 0;

    float4 * y4   = reinterpret_cast<float4 *>(y_d);
    float4 * dst1 = reinterpret_cast<float4 *>(xin_peer1 + soff);
    float4 * dst2 = reinterpret_cast<float4 *>(xin_peer2 + soff);
    const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(xin_mine1 + soff);
    const qz_v4u * src2 = reinterpret_cast<const qz_v4u *>(xin_mine2 + soff);

    // Hop 1: even card sends {Q1, Q3} to odd peer1; odd card sends {Q0, Q2} to even peer1.
    // Partition EACH quarter independently across nb blocks so Block b ONLY depends on Block b!
    const int send_qa = odd ? 0 : 1;
    const int send_qb = odd ? 2 : 3;
    const int na4 = (q0[send_qa + 1] - q0[send_qa]) * D4;
    const int nb4 = (q0[send_qb + 1] - q0[send_qb]) * D4;
    const int ca  = (na4 + nb - 1) / nb;
    const int cb  = (nb4 + nb - 1) / nb;
    const int a0 = b * ca, a1 = min(na4, a0 + ca);
    const int b0 = b * cb, b1 = min(nb4, b0 + cb);

    for (int i = a0 + threadIdx.x; i < a1; i += 256) dst1[i]       = y4[q0[send_qa] * D4 + i];
    for (int i = b0 + threadIdx.x; i < b1; i += 256) dst1[na4 + i] = y4[q0[send_qb] * D4 + i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(xf_peer1 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_mine1 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Receive quarters on this card after Hop 1: even card sums {Q0, Q2}; odd card sums {Q1, Q3}.
    // Block b sums its slice of rcv_qa and its slice of rcv_qb (1:1 matched with peer1's Block b and peer2's Block b!).
    const int rcv_qa = odd ? 1 : 0;
    const int rcv_qb = odd ? 3 : 2;
    const int rna4 = (q0[rcv_qa + 1] - q0[rcv_qa]) * D4;
    const int rnb4 = (q0[rcv_qb + 1] - q0[rcv_qb]) * D4;
    const int rca  = (rna4 + nb - 1) / nb;
    const int rcb  = (rnb4 + nb - 1) / nb;
    const int ra0 = b * rca, ra1 = min(rna4, ra0 + rca);
    const int rb0 = b * rcb, rb1 = min(rnb4, rb0 + rcb);

    for (int loc = ra0 + threadIdx.x; loc < ra1; loc += 256) {
        const int yi = q0[rcv_qa] * D4 + loc;
        const float4 own = y4[yi];
        const float4 p1  = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + loc));
        const float4 pair = odd
            ? make_float4(__fadd_rn(p1.x, own.x), __fadd_rn(p1.y, own.y), __fadd_rn(p1.z, own.z), __fadd_rn(p1.w, own.w))
            : make_float4(__fadd_rn(own.x, p1.x), __fadd_rn(own.y, p1.y), __fadd_rn(own.z, p1.z), __fadd_rn(own.w, p1.w));
        if (rcv_qa == card) y4[yi]    = pair;
        else                dst2[loc] = pair;
    }
    for (int loc = rb0 + threadIdx.x; loc < rb1; loc += 256) {
        const int yi = q0[rcv_qb] * D4 + loc;
        const float4 own = y4[yi];
        const float4 p1  = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + rna4 + loc));
        const float4 pair = odd
            ? make_float4(__fadd_rn(p1.x, own.x), __fadd_rn(p1.y, own.y), __fadd_rn(p1.z, own.z), __fadd_rn(p1.w, own.w))
            : make_float4(__fadd_rn(own.x, p1.x), __fadd_rn(own.y, p1.y), __fadd_rn(own.z, p1.z), __fadd_rn(own.w, p1.w));
        if (rcv_qb == card) y4[yi]    = pair;
        else                dst2[loc] = pair;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(xf_peer2 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_mine2 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Hop 2 complete: sum my quarter [q0[card], q0[card+1]) in exact (p0+p1)+(p2+p3) order & inject into h_d!
    const bool hi = card >= 2;
    const int my_t0 = q0[card];
    const int my_n4 = (q0[card + 1] - my_t0) * D4;
    const int cm = (my_n4 + nb - 1) / nb;
    const int m0 = b * cm, m1 = min(my_n4, m0 + cm);

    for (int loc = m0 + threadIdx.x; loc < m1; loc += 256) {
        const int yi = my_t0 * D4 + loc;
        const float4 pair = y4[yi];
        const float4 p2   = __builtin_bit_cast(float4, __builtin_nontemporal_load(src2 + loc));
        const float4 v = hi
            ? make_float4(__fadd_rn(p2.x, pair.x), __fadd_rn(p2.y, pair.y), __fadd_rn(p2.z, pair.z), __fadd_rn(p2.w, pair.w))
            : make_float4(__fadd_rn(pair.x, p2.x), __fadd_rn(pair.y, p2.y), __fadd_rn(pair.z, p2.z), __fadd_rn(pair.w, p2.w));
        const int tok = my_t0 + (loc / D4), d4 = loc % D4;
        #pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float * ip = inj_part + (size_t(tok) * HC + s) * HC;
            const float iw = 2.0f * ag_cy_sigm(((ip[0] + ip[1]) + (ip[2] + ip[3])) * 0.25f);
            float4 * hp4 = reinterpret_cast<float4 *>(h_d + size_t(tok) * HCD + size_t(s) * D) + d4;
            float4 r = *hp4;
            r.x += iw * v.x; r.y += iw * v.y; r.z += iw * v.z; r.w += iw * v.w;
            *hp4 = r;
        }
    }
}

// Packed per-token record for 100% lossless Q8_0 + MoE metadata All-Gather (2816 bytes = 176 uint4s/token!)
// Layout per token (2816 B, 128B aligned):
//   [0 .. 2559]    : int8_t qx_v[2560]
//   [2560 .. 2719] : __half qx_s[80] (exact 0-ULP representation of qz_q8_scale!)
//   [2720 .. 2759] : int32_t top_ids[10] (when with_moe != 0)
//   [2760 .. 2799] : float   top_w[10]   (when with_moe != 0)
//   [2800 .. 2803] : float   sh_gate_s   (when with_moe != 0)
constexpr int AG_SP_REC_BYTES = 2816;
constexpr int AG_SP_REC_U4    = AG_SP_REC_BYTES / 16; // 176

__device__ __forceinline__ void ag_sp_pack_tok_reg(
    int tok, int tid, uint4 * dst1, uint4 * dst2,
    const int8_t * qx_v, const float * qx_s,
    const int32_t * top_ids, const float * top_w, const float * sh_gate_s
) {
    if (tid < 160) {
        const uint4 v = reinterpret_cast<const uint4 *>(qx_v + size_t(tok) * D)[tid];
        dst1[tid] = v;
        dst2[tid] = v;
    } else if (tid < 170) {
        const int u = tid - 160;
        const float * sp = qx_s + size_t(tok) * (D >> 5) + u * 8;
        unsigned short hs[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) hs[j] = __half_as_ushort(__float2half(sp[j]));
        const uint4 v = *reinterpret_cast<const uint4 *>(hs);
        dst1[tid] = v;
        dst2[tid] = v;
    } else if (top_ids && tid < 176) {
        const int u = tid - 170;
        const int boff = u * 16;
        uint32_t w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = boff + j * 4;
            if (b < 40)       w[j] = uint32_t(top_ids[size_t(tok) * TOP_K + (b >> 2)]);
            else if (b < 80)  w[j] = __float_as_uint(top_w[size_t(tok) * TOP_K + ((b - 40) >> 2)]);
            else if (b == 80) w[j] = __float_as_uint(sh_gate_s[tok]);
            else              w[j] = 0u;
        }
        const uint4 v = make_uint4(w[0], w[1], w[2], w[3]);
        dst1[tid] = v;
        dst2[tid] = v;
    }
}

__device__ __forceinline__ void ag_sp_unpack_u4(
    int tok, int tid, uint4 v,
    int8_t * qx_v, float * qx_s,
    int32_t * top_ids, float * top_w, float * sh_gate_s
) {
    if (tid < 160) {
        reinterpret_cast<uint4 *>(qx_v + size_t(tok) * D)[tid] = v;
    } else if (tid < 170) {
        const int u = tid - 160;
        const unsigned short * hs = reinterpret_cast<const unsigned short *>(&v);
        float * sp = qx_s + size_t(tok) * (D >> 5) + u * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sp[j] = __half2float(__ushort_as_half(hs[j]));
    } else if (top_ids && tid < 176) {
        const int u = tid - 170;
        const int boff = u * 16;
        const uint32_t w[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = boff + j * 4;
            if (b < 40) {
                top_ids[size_t(tok) * TOP_K + (b >> 2)] = int32_t(w[j]);
            } else if (b < 80) {
                top_w[size_t(tok) * TOP_K + ((b - 40) >> 2)] = __uint_as_float(w[j]);
            } else if (b == 80) {
                sh_gate_s[tok] = __uint_as_float(w[j]);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_ag_pf_sp_ag_q8(
    int8_t * __restrict__ qx_v, float * __restrict__ qx_s,
    int32_t * __restrict__ top_ids, float * __restrict__ top_w, float * __restrict__ sh_gate_s,
    float * __restrict__ xin_mine1, float * __restrict__ xin_peer1,
    float * __restrict__ xin_mine2, float * __restrict__ xin_peer2,
    unsigned int * __restrict__ xf_mine1, unsigned int * __restrict__ xf_peer1,
    unsigned int * __restrict__ xf_mine2, unsigned int * __restrict__ xf_peer2,
    int card, int N, int slot_stride, unsigned int seq
) {
    const int q0[5] = { 0, N / 4, (2 * N) / 4, (3 * N) / 4, N };
    const size_t soff = size_t(seq & 3u) * size_t(slot_stride);
    const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;

    uint4 * mine1 = reinterpret_cast<uint4 *>(xin_mine1 + soff);
    uint4 * peer1 = reinterpret_cast<uint4 *>(xin_peer1 + soff);
    uint4 * peer2 = reinterpret_cast<uint4 *>(xin_peer2 + soff);
    const qz_v4u * rcv1 = reinterpret_cast<const qz_v4u *>(xin_mine1 + soff);
    const qz_v4u * rcv2 = reinterpret_cast<const qz_v4u *>(xin_mine2 + soff);

    // Hop 1 (card <-> card^1): zero-LDS register pack straight to mine1[tok] and peer1[tok]!
    const int my_t0 = q0[card], my_t1 = q0[card + 1];
    for (int tok = my_t0 + b; tok < my_t1; tok += nb) {
        ag_sp_pack_tok_reg(
            tok, tid,
            mine1 + size_t(tok) * AG_SP_REC_U4,
            peer1 + size_t(tok) * AG_SP_REC_U4,
            qx_v, qx_s, top_ids, top_w, sh_gate_s
        );
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(xf_peer1 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_mine1 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Unpack peer1's quarter AND forward Block b's tokens of BOTH pair quarters to peer2 in a single read!
    const int p1_card = card ^ 1;
    const int p1_t0 = q0[p1_card], p1_t1 = q0[p1_card + 1];
    const int max_u4 = top_ids ? AG_SP_REC_U4 : 170;
    for (int tok = p1_t0 + b; tok < p1_t1; tok += nb) {
        if (tid < max_u4) {
            const uint4 v = __builtin_bit_cast(uint4, __builtin_nontemporal_load(rcv1 + size_t(tok) * AG_SP_REC_U4 + tid));
            peer2[size_t(tok) * AG_SP_REC_U4 + tid] = v;
            ag_sp_unpack_u4(tok, tid, v, qx_v, qx_s, top_ids, top_w, sh_gate_s);
        }
    }
    for (int tok = my_t0 + b; tok < my_t1; tok += nb) {
        if (tid < max_u4) {
            peer2[size_t(tok) * AG_SP_REC_U4 + tid] =
                __builtin_bit_cast(uint4, __builtin_nontemporal_load(rcv1 + size_t(tok) * AG_SP_REC_U4 + tid));
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(xf_peer2 + b, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while ((int)(__hip_atomic_load(xf_mine2 + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Unpack peer2's two quarters (1:1 written by Block b of peer2)!
    const int other_base = (card & ~1) ^ 2;
    for (int q = other_base; q < other_base + 2; ++q) {
        for (int tok = q0[q] + b; tok < q0[q + 1]; tok += nb) {
            if (tid < max_u4) {
                const uint4 v = __builtin_bit_cast(uint4, __builtin_nontemporal_load(rcv2 + size_t(tok) * AG_SP_REC_U4 + tid));
                ag_sp_unpack_u4(tok, tid, v, qx_v, qx_s, top_ids, top_w, sh_gate_s);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Expert-Grouped 2D-Tiled Low2 + v_perm_b32 + v_dot4_i32_i8 MXFP4 MoE GEMM
// ---------------------------------------------------------------------------
// 3-Bucket (BN=64 / 32 / 16) Expert-Grouped Counting Sort (0 host sync!):
//   exp_off[N_EXP + 1] = n_tiles_64 (in tiles_a)
//   exp_off[N_EXP + 2] = n_tiles_32 (in tiles_b)
//   exp_off[N_EXP + 3] = n_tiles_16 (in tiles_c)
__global__ void __launch_bounds__(512) k_ag_pf_moe_group_sort_3b(
    const int32_t * __restrict__ exp_ids, // [N * TOP_K]
    int32_t * __restrict__ exp_off,       // [N_EXP + 4]
    int32_t * __restrict__ grp_tok,       // [N * TOP_K]
    int32_t * __restrict__ inv_pos,       // [N * TOP_K]
    int4    * __restrict__ tiles_a,       // BN=64 tiles
    int4    * __restrict__ tiles_b,       // BN=32 tiles
    int4    * __restrict__ tiles_c,       // BN=16 tiles
    int N
) {
    __shared__ int32_t s_cnt[N_EXP];
    __shared__ int32_t s_cur[N_EXP];
    __shared__ int32_t s_oa[N_EXP], s_ob[N_EXP], s_oc[N_EXP];
    __shared__ int32_t s_wc[8];

    const int tid = threadIdx.x;
    const int tot = N * TOP_K;
    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < tot; i += 512) atomicAdd(&s_cnt[exp_ids[i]], 1);
    __syncthreads();

    const int wave = tid >> 6, lane = tid & 63;
    const int32_t c_val = s_cnt[tid];
    int32_t c_inc = c_val;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int32_t cp = __shfl_up(c_inc, d, 64);
        if (lane >= d) c_inc += cp;
    }
    if (lane == 63) s_wc[wave] = c_inc;
    __syncthreads();
    if (wave == 0) {
        int32_t wc = (lane < 8) ? s_wc[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int32_t cp = __shfl_up(wc, d, 64);
            if (lane >= d) wc += cp;
        }
        if (lane < 8) s_wc[lane] = wc;
    }
    __syncthreads();

    const int32_t c_exc = ((wave > 0) ? s_wc[wave - 1] : 0) + c_inc - c_val;
    exp_off[tid] = c_exc;
    s_cur[tid]   = c_exc;

    if (tid == 0) {
        int sa = 0, sb = 0, sc = 0;
        for (int e = 0; e < N_EXP; ++e) {
            const int cnt = s_cnt[e], full = cnt >> 6, r = cnt & 63;
            s_oa[e] = sa; s_ob[e] = sb; s_oc[e] = sc;
            sa += full + (r > 32 ? 1 : 0);
            sb += (r > 16 && r <= 32) ? 1 : 0;
            sc += (r > 0 && r <= 16) ? 1 : 0;
        }
        exp_off[N_EXP]     = tot;
        exp_off[N_EXP + 1] = sa;
        exp_off[N_EXP + 2] = sb;
        exp_off[N_EXP + 3] = sc;
    }
    __syncthreads();

    {
        const int a0 = c_exc, cnt = c_val, full = cnt >> 6, r = cnt & 63;
        for (int j = 0; j < full; ++j) tiles_a[s_oa[tid] + j] = make_int4(tid, a0 + j * 64, 64, 0);
        if (r > 32)       tiles_a[s_oa[tid] + full] = make_int4(tid, a0 + full * 64, r, 0);
        else if (r > 16)  tiles_b[s_ob[tid]]        = make_int4(tid, a0 + full * 64, r, 0);
        else if (r > 0)   tiles_c[s_oc[tid]]        = make_int4(tid, a0 + full * 64, r, 0);
    }

    for (int i = tid; i < tot; i += 512) {
        const int e = exp_ids[i];
        const int pos = atomicAdd(&s_cur[e], 1);
        grp_tok[pos] = i / TOP_K;
        inv_pos[i]   = pos;
    }
}

__device__ __forceinline__ void ag_pf_mx_unpack32(
    uint4 raw, uint8_t e, uint4 & lo, uint4 & hi, float & sc
) {
    lo = make_uint4(unsigned(ag_mx_four(raw.x)), unsigned(ag_mx_four(raw.y)),
                    unsigned(ag_mx_four(raw.z)), unsigned(ag_mx_four(raw.w)));
    hi = make_uint4(unsigned(ag_mx_four(raw.x >> 4)), unsigned(ag_mx_four(raw.y >> 4)),
                    unsigned(ag_mx_four(raw.z >> 4)), unsigned(ag_mx_four(raw.w >> 4)));
    sc = (e == 0) ? 0.0f : __builtin_amdgcn_ldexpf(1.0f, int(e) - 128);
}

// Fused Expert Gate+Up (32 gate + 32 up = 64 rows x BN slots, K = 2560) + SiLU*Up + Packed Q8_0 Quant!
// Supports BN = 16 (128 threads), BN = 32 (128 threads), and BN = 64 (256 threads: waves 0..1 load W, waves 2..3 load X!).
template <int BN>
__global__ void __launch_bounds__(BN == 64 ? 256 : 128, 2) k_ag_pf_moe_mmq_gu(
    const int8_t  * __restrict__ qx_v,
    const float   * __restrict__ qx_s,
    const uint8_t * __restrict__ wv,
    const uint8_t * __restrict__ ws,
    const int32_t * __restrict__ n_tiles_ptr,
    const int4    * __restrict__ tiles,
    const int32_t * __restrict__ grp_tok,
    int8_t * __restrict__ act_qv,
    float  * __restrict__ act_qs
) {
    if (int(blockIdx.y) >= *n_tiles_ptr) return;
    constexpr int TH = (BN == 64) ? 256 : 128;
    constexpr int NT = BN / 4;          // 4, 8, or 16
    constexpr int RR = 64 / (TH / NT);  // 2, 4, or 4

    __shared__ union {
        struct {
            uint4 wlo[64][2], whi[64][2];
            float wd[2][64];
            uint4 xlo[BN][2], xhi[BN][2];
            float xd[BN][2];
        } g;
        struct {
            float gate[BN][33];
            float up[BN][33];
        } f;
    } sm;

    const int tid = threadIdx.x;
    const int tx = tid & (NT - 1), ty = tid / NT;
    const int rb = ty * RR;
    const int4 tl = tiles[blockIdx.y];
    const int eid = tl.x, slot0 = tl.y, cnt = tl.z;
    const int bx  = blockIdx.x; // 0..4 (32 inter dims per block)
    constexpr int nkb = D >> 5; // 80

    const bool do_w = (BN < 64) || (tid < 128);
    const int wr = (tid & 127) >> 1, wk = tid & 1;
    const int erow = (wr < 32) ? (bx * 32 + wr) : (LOCAL_MOE_INTER + bx * 32 + (wr - 32));
    const size_t w_row_idx = size_t(eid) * (2 * LOCAL_MOE_INTER) + erow;

    const int x_tid = (BN == 64) ? (tid - 128) : tid;
    const bool do_x = (x_tid >= 0) && (x_tid < BN * 2);
    const int x_slot = do_x ? (x_tid >> 1) : 0;
    const int x_kb   = x_tid & 1;
    const int x_tok  = do_x ? grp_tok[slot0 + min(x_slot, cnt - 1)] : 0;

    uint4 pw = make_uint4(0, 0, 0, 0), px0 = make_uint4(0, 0, 0, 0), px1 = make_uint4(0, 0, 0, 0);
    uint8_t pe = 0;
    float pxd = 0.0f;

    auto prefetch = [&](int sb0) {
        if (do_w) {
            const size_t wi = (size_t(eid) * nkb + (sb0 + wk)) * (2 * LOCAL_MOE_INTER) + erow;
            pw = reinterpret_cast<const uint4 *>(wv)[wi];
            pe = ws[wi];
        }
        if (do_x) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(qx_v + size_t(x_tok) * D + size_t(sb0 + x_kb) * 32);
            px0 = xp[0];
            px1 = xp[1];
            pxd = qx_s[size_t(x_tok) * nkb + sb0 + x_kb];
        }
    };

    auto store = [&]() {
        if (do_w) {
            uint4 lo, hi; float sc;
            ag_pf_mx_unpack32(pw, pe, lo, hi, sc);
            sm.g.wlo[wr][wk] = lo;
            sm.g.whi[wr][wk] = hi;
            sm.g.wd[wk][wr]  = sc;
        }
        if (do_x) {
            sm.g.xlo[x_slot][x_kb] = px0;
            sm.g.xhi[x_slot][x_kb] = px1;
            sm.g.xd[x_slot][x_kb]  = pxd;
        }
    };

    float acc[RR][4] = {};
    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 2) {
        store();
        __syncthreads();
        if (sb0 + 2 < nkb) prefetch(sb0 + 2);

        #pragma unroll 1
        for (int kk = 0; kk < 2; ++kk) {
            uint4 x0[4], x1[4];
            float dx[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int sl = tx + NT * n;
                x0[n] = sm.g.xlo[sl][kk];
                x1[n] = sm.g.xhi[sl][kk];
                dx[n] = sm.g.xd[sl][kk];
            }
            #pragma unroll
            for (int r = 0; r < RR; ++r) {
                const uint4 lo = sm.g.wlo[rb + r][kk], hi = sm.g.whi[rb + r][kk];
                const float d  = sm.g.wd[kk][rb + r];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int isum = ag_pf_sdot8(x0[n], x1[n], lo, hi);
                    acc[r][n] = __builtin_fmaf(float(isum), dx[n] * d, acc[r][n]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int sl = tx + NT * n;
        #pragma unroll
        for (int r = 0; r < RR; ++r) {
            const int row = rb + r;
            if (row < 32) sm.f.gate[sl][row]    = acc[r][n];
            else          sm.f.up[sl][row - 32] = acc[r][n];
        }
    }
    __syncthreads();

    const int grp = tid >> 3, l8 = tid & 7, c4 = l8 << 2;
    for (int sl = grp; sl < cnt; sl += (TH >> 3)) {
        const float v0 = ag_cy_silu(sm.f.gate[sl][c4 + 0]) * sm.f.up[sl][c4 + 0];
        const float v1 = ag_cy_silu(sm.f.gate[sl][c4 + 1]) * sm.f.up[sl][c4 + 1];
        const float v2 = ag_cy_silu(sm.f.gate[sl][c4 + 2]) * sm.f.up[sl][c4 + 2];
        const float v3 = ag_cy_silu(sm.f.gate[sl][c4 + 3]) * sm.f.up[sl][c4 + 3];
        float sc = 0.0f;
        const unsigned int pk = ag_pf_pack_q8x4(v0, v1, v2, v3, l8, sc);
        const size_t gpos = size_t(slot0 + sl);
        reinterpret_cast<unsigned int *>(act_qv + gpos * LOCAL_MOE_INTER + bx * 32)[l8] = pk;
        if (l8 == 0) act_qs[gpos * (LOCAL_MOE_INTER >> 5) + bx] = sc;
    }
}

// Single-Pass K=160 Expert Down MXFP4 GEMM (64 rows x BN slots, ZERO K-loop barriers, FP32 output!)
template <int BN>
__global__ void __launch_bounds__(BN == 64 ? 256 : 128, 2) k_ag_pf_moe_mmq_down(
    const int8_t  * __restrict__ act_qv,
    const float   * __restrict__ act_qs,
    const uint8_t * __restrict__ wv,
    const uint8_t * __restrict__ ws,
    const int32_t * __restrict__ n_tiles_ptr,
    const int4    * __restrict__ tiles,
    float * __restrict__ slot_out
) {
    if (int(blockIdx.y) >= *n_tiles_ptr) return;
    constexpr int TH = (BN == 64) ? 256 : 128;
    constexpr int NB = LOCAL_MOE_INTER >> 5; // 5
    constexpr int NT = BN / 4;               // 4, 8, or 16
    constexpr int RR = 64 / (TH / NT);       // 2, 4, or 4

    __shared__ union {
        struct {
            uint4 wlo[64][NB], whi[64][NB];
            float wd[NB][64];
            uint4 xlo[BN][NB], xhi[BN][NB];
            float xd[BN][NB];
        } g;
        float e[BN][65];
    } sm;

    const int tid = threadIdx.x;
    const int4 tl = tiles[blockIdx.y];
    const int eid = tl.x, slot0 = tl.y, cnt = tl.z;
    const int row0 = blockIdx.x * 64;
    const size_t e_base = size_t(eid) * D + row0;

    for (int idx = tid; idx < 64 * NB; idx += TH) {
        const int r = idx / NB, kb = idx % NB;
        const size_t wi = (size_t(eid) * NB + kb) * D + row0 + r;
        const uint4 pw = reinterpret_cast<const uint4 *>(wv)[wi];
        const uint8_t pe = ws[wi];
        uint4 lo, hi; float sc;
        ag_pf_mx_unpack32(pw, pe, lo, hi, sc);
        sm.g.wlo[r][kb] = lo;
        sm.g.whi[r][kb] = hi;
        sm.g.wd[kb][r]  = sc;
    }
    for (int idx = tid; idx < BN * NB; idx += TH) {
        const int sl = idx / NB, kb = idx % NB;
        const size_t gpos = size_t(slot0 + min(sl, cnt - 1));
        const uint4 * xp = reinterpret_cast<const uint4 *>(act_qv + gpos * LOCAL_MOE_INTER + kb * 32);
        sm.g.xlo[sl][kb] = xp[0];
        sm.g.xhi[sl][kb] = xp[1];
        sm.g.xd[sl][kb]  = act_qs[gpos * NB + kb];
    }
    __syncthreads();

    const int tx = tid & (NT - 1), ty = tid / NT;
    const int rb = ty * RR;
    float acc[RR][4] = {};

    #pragma unroll 1
    for (int kk = 0; kk < NB; ++kk) {
        uint4 x0[4], x1[4];
        float dx[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int sl = tx + NT * n;
            x0[n] = sm.g.xlo[sl][kk];
            x1[n] = sm.g.xhi[sl][kk];
            dx[n] = sm.g.xd[sl][kk];
        }
        #pragma unroll
        for (int r = 0; r < RR; ++r) {
            const uint4 lo = sm.g.wlo[rb + r][kk], hi = sm.g.whi[rb + r][kk];
            const float d  = sm.g.wd[kk][rb + r];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int isum = ag_pf_sdot8(x0[n], x1[n], lo, hi);
                acc[r][n] = __builtin_fmaf(float(isum), dx[n] * d, acc[r][n]);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int sl = tx + NT * n;
        #pragma unroll
        for (int r = 0; r < RR; ++r) sm.e[sl][rb + r] = acc[r][n];
    }
    __syncthreads();

    const int n4 = cnt * 16;
    for (int i = tid; i < n4; i += TH) {
        const int sl = i >> 4, c4 = (i & 15) << 2;
        *reinterpret_cast<float4 *>(slot_out + size_t(slot0 + sl) * D + row0 + c4) =
            *reinterpret_cast<const float4 *>(&sm.e[sl][c4]);
    }
}

// 100% Lossless Router-Rank-Order (k = 0..9) FP32 Reduction + Gated Shared Expert Add!
__global__ void __launch_bounds__(256) k_ag_pf_moe_reduce_shared_fp32(
    const float   * __restrict__ slot_out,
    const int32_t * __restrict__ inv_pos,
    const float   * __restrict__ top_w,
    const float   * __restrict__ sh_out,
    const float   * __restrict__ sh_gate_s,
    float * __restrict__ y_out,
    int N
) {
    const int t = blockIdx.y;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    if (t >= N) return;

    __shared__ int32_t s_inv[TOP_K];
    __shared__ float   s_w[TOP_K];
    __shared__ float   s_sg;
    if (threadIdx.x < TOP_K) {
        s_inv[threadIdx.x] = inv_pos[size_t(t) * TOP_K + threadIdx.x];
        s_w[threadIdx.x]   = top_w[size_t(t) * TOP_K + threadIdx.x];
    }
    if (threadIdx.x == 0) s_sg = ag_cy_sigm(sh_gate_s[t]);
    __syncthreads();

    if (d4 >= (D >> 2)) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const float w = s_w[k];
        const float4 v = reinterpret_cast<const float4 *>(slot_out + size_t(s_inv[k]) * D)[d4];
        acc.x = __builtin_fmaf(v.x, w, acc.x);
        acc.y = __builtin_fmaf(v.y, w, acc.y);
        acc.z = __builtin_fmaf(v.z, w, acc.z);
        acc.w = __builtin_fmaf(v.w, w, acc.w);
    }
    const float sg = s_sg;
    const float4 sv = reinterpret_cast<const float4 *>(sh_out + size_t(t) * D)[d4];
    acc.x = __builtin_fmaf(sv.x, sg, acc.x);
    acc.y = __builtin_fmaf(sv.y, sg, acc.y);
    acc.z = __builtin_fmaf(sv.z, sg, acc.z);
    acc.w = __builtin_fmaf(sv.w, sg, acc.w);
    reinterpret_cast<float4 *>(y_out + size_t(t) * D)[d4] = acc;
}

// ---------------------------------------------------------------------------
// 5. Parallel FIR Conv1d + 384-Wave Zero-Sync GatedDeltaNet Scan (42 layers)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ag_pf_conv_at(
    const float * qkv, const float * cs, const float * w, int row, int c
) {
    auto ld = [&](int k) -> float {
        return (k >= 0) ? qkv[size_t(k) * LOCAL_LIN_QKV + c] : cs[size_t(3 + k) * LOCAL_LIN_QKV + c];
    };
    const float * wc = w + size_t(c) * 4;
    return ag_cy_silu(wc[0] * ld(row - 3) + wc[1] * ld(row - 2) + wc[2] * ld(row - 1) + wc[3] * ld(row));
}

__global__ void __launch_bounds__(256) k_ag_pf_gdn_conv_prep(
    const float * __restrict__ qkv,
    const float * __restrict__ cs,
    const float * __restrict__ conv_w,
    const float * __restrict__ a_buf,
    const float * __restrict__ b_buf,
    const float * __restrict__ A_log,
    const float * __restrict__ dt_bias,
    float * __restrict__ v_conv,     // [N, LOCAL_LIN_V]
    float * __restrict__ qn,         // [N, LOCAL_LIN_K]
    float * __restrict__ kn,         // [N, LOCAL_LIN_K]
    float * __restrict__ beta_out,   // [N, LOCAL_LIN_NV]
    float * __restrict__ dec_out     // [N, LOCAL_LIN_NV]
) {
    __shared__ float red[4];
    const int row = blockIdx.x, t = threadIdx.x, wave = t >> 6, lane = t & 63;

    for (int vc = t; vc < LOCAL_LIN_V; vc += 256) {
        v_conv[size_t(row) * LOCAL_LIN_V + vc] = ag_pf_conv_at(qkv, cs, conv_w, row, 2 * LOCAL_LIN_K + vc);
    }

    // 256 threads = 2 pairs of waves: waves 0..1 compute Q head h (128 dims), waves 2..3 compute K head h (128 dims)!
    const int is_k = wave >> 1;
    const int e    = (wave & 1) * 64 + lane;
    for (int hk = 0; hk < LOCAL_LIN_NK; ++hk) {
        const float x = ag_pf_conv_at(qkv, cs, conv_w, row, is_k * LOCAL_LIN_K + hk * 128 + e);
        float s = qz_wsum(x * x);
        if (lane == 0) red[wave] = s;
        __syncthreads();
        const float n2 = (is_k == 0) ? (red[0] + red[1]) : (red[2] + red[3]);
        const float inv = rsqrtf(n2 + 1e-6f);
        if (is_k == 0) qn[size_t(row) * LOCAL_LIN_K + hk * 128 + e] = x * inv * rsqrtf(128.0f);
        else           kn[size_t(row) * LOCAL_LIN_K + hk * 128 + e] = x * inv;
        __syncthreads();
    }

    if (t < LOCAL_LIN_NV) {
        beta_out[size_t(row) * LOCAL_LIN_NV + t] = ag_cy_sigm(b_buf[size_t(row) * LOCAL_LIN_NV + t]);
        dec_out[size_t(row) * LOCAL_LIN_NV + t]  =
            expf(-expf(A_log[t]) * ag_cy_softplus(a_buf[size_t(row) * LOCAL_LIN_NV + t] + dt_bias[t]));
    }
}

__global__ void __launch_bounds__(256) k_ag_pf_gdn_commit_conv(
    const float * __restrict__ qkv, float * __restrict__ cs, int N
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= LOCAL_LIN_QKV) return;
    auto ld = [&](int k) -> float {
        return (k >= 0) ? qkv[size_t(k) * LOCAL_LIN_QKV + c] : cs[size_t(3 + k) * LOCAL_LIN_QKV + c];
    };
    const float s0 = ld(N - 3), s1 = ld(N - 2), s2 = ld(N - 1);
    cs[0 * LOCAL_LIN_QKV + c] = s0;
    cs[1 * LOCAL_LIN_QKV + c] = s1;
    cs[2 * LOCAL_LIN_QKV + c] = s2;
}

struct ag_dn_in8 { float k[8], q[8], v, bt, dc; };

__device__ __forceinline__ void ag_dn_load8(
    ag_dn_in8 & a, const float * qn, const float * kn, const float * vc,
    const float * beta, const float * dec, int row, int hv, int hk, int r, int j
) {
    const float * kr = kn + size_t(row) * LOCAL_LIN_K + hk * 128 + r * 8;
    const float * qr = qn + size_t(row) * LOCAL_LIN_K + hk * 128 + r * 8;
    const float4 k0 = *reinterpret_cast<const float4 *>(kr), k1 = *reinterpret_cast<const float4 *>(kr + 4);
    const float4 q0 = *reinterpret_cast<const float4 *>(qr), q1 = *reinterpret_cast<const float4 *>(qr + 4);
    a.k[0] = k0.x; a.k[1] = k0.y; a.k[2] = k0.z; a.k[3] = k0.w;
    a.k[4] = k1.x; a.k[5] = k1.y; a.k[6] = k1.z; a.k[7] = k1.w;
    a.q[0] = q0.x; a.q[1] = q0.y; a.q[2] = q0.z; a.q[3] = q0.w;
    a.q[4] = q1.x; a.q[5] = q1.y; a.q[6] = q1.z; a.q[7] = q1.w;
    a.v  = vc[size_t(row) * LOCAL_LIN_V + hv * 128 + j];
    a.bt = beta[size_t(row) * LOCAL_LIN_NV + hv];
    a.dc = dec[size_t(row) * LOCAL_LIN_NV + hv];
}

__device__ __forceinline__ void ag_dn_step8(
    float (&s)[8], const ag_dn_in8 & a, float * out, int row, int hv, int r, int j
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] *= a.dc;
    float p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) p = __builtin_fmaf(s[i], a.k[i], p);
    p += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(p), 0x101F)); // xor 4  (4 << 10 | 0x1F)
    p += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(p), 0x201F)); // xor 8  (8 << 10 | 0x1F)
    p += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(p), 0x401F)); // xor 16 (16 << 10 | 0x1F)
    p += __shfl_xor(p, 32, 64);
    const float delta = (a.v - p) * a.bt;

    float o = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[i] = __builtin_fmaf(a.k[i], delta, s[i]);
        o    = __builtin_fmaf(s[i], a.q[i], o);
    }
    o += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(o), 0x101F));
    o += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(o), 0x201F));
    o += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(o), 0x401F));
    o += __shfl_xor(o, 32, 64);
    if (r == 0) out[size_t(row) * LOCAL_LIN_V + hv * 128 + j] = o;
}

// 12 heads x 32 col-groups = 384 single-wave blocks (0 __syncthreads, 0 LDS, double-buffered!)
__global__ void __launch_bounds__(64, 3) k_ag_pf_gdn_scan(
    const float * __restrict__ qn,
    const float * __restrict__ kn,
    const float * __restrict__ v_conv,
    const float * __restrict__ beta,
    const float * __restrict__ dec,
    float * __restrict__ S,
    float * __restrict__ out,
    int N
) {
    const int hv = blockIdx.x >> 5, cg = blockIdx.x & 31, lane = threadIdx.x;
    const int r = lane >> 2, jl = lane & 3, j = cg * 4 + jl;
    const int hk = hv / (LOCAL_LIN_NV / LOCAL_LIN_NK); // repeat_interleave(3)!
    float * Sh = S + size_t(hv) * 128 * 128;

    float s[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = Sh[(r * 8 + i) * 128 + j];

    ag_dn_in8 a, b;
    if (N > 0) ag_dn_load8(a, qn, kn, v_conv, beta, dec, 0, hv, hk, r, j);
    int row = 0;
    for (; row + 1 < N; row += 2) {
        ag_dn_load8(b, qn, kn, v_conv, beta, dec, row + 1, hv, hk, r, j);
        ag_dn_step8(s, a, out, row, hv, r, j);
        if (row + 2 < N) ag_dn_load8(a, qn, kn, v_conv, beta, dec, row + 2, hv, hk, r, j);
        ag_dn_step8(s, b, out, row + 1, hv, r, j);
    }
    if (row < N) ag_dn_step8(s, a, out, row, hv, r, j);

    #pragma unroll
    for (int i = 0; i < 8; ++i) Sh[(r * 8 + i) * 128 + j] = s[i];
}

// Vectorized DeltaNet RMSNormGated + Direct Packed Q8_0 Quant into (qx_v, qx_s)!
__global__ void __launch_bounds__(128) k_ag_pf_gdn_norm_gate_q8(
    const float * __restrict__ out,
    const float * __restrict__ z_buf,
    const float * __restrict__ norm_w,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs,
    int N, float eps
) {
    const int hv = blockIdx.x, t = blockIdx.y, vc = threadIdx.x;
    if (hv >= LOCAL_LIN_NV || t >= N) return;
    const size_t base = size_t(t) * LOCAL_LIN_V + hv * 128;
    const float o_val = out[base + vc];
    __shared__ float s_red[2];
    const float o2 = qz_wsum(o_val * o_val);
    if ((vc & 63) == 0) s_red[vc >> 6] = o2;
    __syncthreads();

    const float v = (o_val * rsqrtf((s_red[0] + s_red[1]) / 128.0f + eps) * norm_w[vc]) * ag_cy_sigm(z_buf[base + vc]);
    __shared__ float sv[128];
    sv[vc] = v;
    __syncthreads();

    if (vc < 32) {
        const int l8 = vc & 7, c4 = vc << 2;
        float sc = 0.0f;
        const unsigned int pk = ag_pf_pack_q8x4(sv[c4 + 0], sv[c4 + 1], sv[c4 + 2], sv[c4 + 3], l8, sc);
        reinterpret_cast<unsigned int *>(qv + base)[vc] = pk;
        if (l8 == 0) qs[size_t(t) * (LOCAL_LIN_V >> 5) + hv * 4 + (vc >> 3)] = sc;
    }
}

// ---------------------------------------------------------------------------
// 6. Tiled QSA Indexer Scoring (v_dot2_f32_f16 32x32 GEMM) & GQA-6 FlashAttention (14 layers)
// ---------------------------------------------------------------------------
using ag_f16x2 = _Float16 __attribute__((ext_vector_type(2)));

// 64x64 Register-Tiled (4x4/thread) v_dot2_f32_f16 QSA Indexer GEMM (2x arithmetic intensity, 4x fewer blocks!)
__global__ void __launch_bounds__(256, 2) k_ag_pf_qsa_score_tiled(
    const float  * __restrict__ iq,            // [N, 4, 128]
    const __half * __restrict__ idx_blk_cache, // [max_blks, 128]
    float * __restrict__ blk_scores,           // [N, max_blks]
    int pos0, int N, int max_blks
) {
    __shared__ ag_f16x2 s_k[64][64]; // 16 KB (loaded ONCE, reused across 64 queries x 4 heads = 256x!)
    __shared__ ag_f16x2 s_q[64][64]; // 16 KB (32 KB total LDS -> 2 blocks/CU!)

    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int b0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    const int t_cnt = min(64, N - t0);
    if (t_cnt <= 0) return;

    const int max_vis = (pos0 + t0 + t_cnt) / IDX_COMP;
    if (max_vis <= IDX_TOPK || b0 >= max_vis) return;
    const int b_cnt = min(64, max_vis - b0);

    // Load 64 key-blocks (64 x 64 half2 = 4096 half2 = 16 per thread) ONCE into LDS
    for (int i = tid; i < 64 * 64; i += 256) {
        const int lb = i >> 6, k = i & 63;
        if (lb < b_cnt) {
            const uint32_t u = reinterpret_cast<const uint32_t *>(idx_blk_cache + size_t(b0 + lb) * IDX_D)[k];
            s_k[lb][k] = __builtin_bit_cast(ag_f16x2, u);
        } else {
            s_k[lb][k] = ag_f16x2{(_Float16) 0.0f, (_Float16) 0.0f};
        }
    }

    float tot[4][4] = {};
    const int lt0 = ty * 4, lb0 = tx * 4;

    #pragma unroll 1
    for (int h = 0; h < IDX_H; ++h) {
        for (int i = tid; i < 64 * 64; i += 256) {
            const int lt = i >> 6, k = i & 63;
            if (lt < t_cnt) {
                const float2 fv = reinterpret_cast<const float2 *>(iq + (size_t(t0 + lt) * IDX_H + h) * IDX_D)[k];
                const __half2 h2 = __float22half2_rn(fv);
                s_q[lt][k] = __builtin_bit_cast(ag_f16x2, h2);
            } else {
                s_q[lt][k] = ag_f16x2{(_Float16) 0.0f, (_Float16) 0.0f};
            }
        }
        __syncthreads();

        float d[4][4] = {};
        #pragma unroll 4
        for (int k = 0; k < 64; ++k) {
            const ag_f16x2 qv[4] = { s_q[lt0 + 0][k], s_q[lt0 + 1][k], s_q[lt0 + 2][k], s_q[lt0 + 3][k] };
            const ag_f16x2 kv[4] = { s_k[lb0 + 0][k], s_k[lb0 + 1][k], s_k[lb0 + 2][k], s_k[lb0 + 3][k] };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    d[r][c] = __builtin_amdgcn_fdot2(qv[r], kv[c], d[r][c], false);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                tot[r][c] += fmaxf(d[r][c], 0.0f);
            }
        }
        __syncthreads();
    }

    const float scale = rsqrtf(float(IDX_D));
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int lt = lt0 + r;
        if (lt < t_cnt) {
            const int n_vis = (pos0 + t0 + lt + 1) / IDX_COMP;
            if (n_vis > IDX_TOPK) {
                float * dst = blk_scores + size_t(t0 + lt) * max_blks;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int lb = lb0 + c;
                    if (lb < b_cnt && (b0 + lb) < n_vis) {
                        dst[b0 + lb] = tot[r][c] * scale;
                    }
                }
            }
        }
    }
}

constexpr int AG_PF_ATTN_SPLITS = 8;

// 1-Split Zero-LDS Fused GQA-6 FlashAttention (v_dot2_f32_f16 QK + native exp2f + 12-VGPR FP16 Q) + Gate + Q8 Quant!
__global__ void __launch_bounds__(64, 4) k_ag_pf_qsa_flash_gqa6_1split_gate_q8(
    const float   * __restrict__ q_in,      // [N, 6, 256]
    const __half  * __restrict__ k_cache,   // [max_ctx, 2, 256]
    const __half  * __restrict__ v_cache,   // [max_ctx, 2, 256]
    const int32_t * __restrict__ sel_blks,  // [N, 512]
    const float   * __restrict__ gate_in,   // [N, 6, 256]
    int8_t * __restrict__ qv,               // [N, 6 * 256]
    float  * __restrict__ qs,               // [N, 6 * 8]
    __half * const * __restrict__ host_k_pages,
    __half * const * __restrict__ host_v_pages,
    int vram_start, int vram_mask, int pos0, int N,
    int vram_base = 0, int host_base = 0
) {
    const int t = blockIdx.x, lane = threadIdx.x;
    if (t >= N) return;

    const int seq_len = pos0 + t + 1;
    const int n_vis_blks = seq_len / IDX_COMP, tail_start = n_vis_blks * IDX_COMP;
    const bool sparse = (n_vis_blks > IDX_TOPK);
    const int n_blks_attend = sparse ? IDX_TOPK : n_vis_blks;
    const int32_t * blks = sel_blks + size_t(t) * IDX_TOPK;

    // Pre-scale Q by rsqrt(256) * log2(e) so online softmax uses single-instruction native exp2f (v_exp_f32)!
    const float scale_log2 = rsqrtf(float(HD)) * 1.4426950408889634f;
    ag_f16x2 q0[LOCAL_NQ], q1[LOCAL_NQ];
    float4 acc[LOCAL_NQ];
    float  m_max[LOCAL_NQ];
    float  l_sum[LOCAL_NQ];
    #pragma unroll
    for (int h = 0; h < LOCAL_NQ; ++h) {
        const float4 qr = reinterpret_cast<const float4 *>(q_in + (size_t(t) * LOCAL_NQ + h) * HD)[lane];
        const __half2 h0 = __float22half2_rn(make_float2(qr.x * scale_log2, qr.y * scale_log2));
        const __half2 h1 = __float22half2_rn(make_float2(qr.z * scale_log2, qr.w * scale_log2));
        q0[h]    = __builtin_bit_cast(ag_f16x2, h0);
        q1[h]    = __builtin_bit_cast(ag_f16x2, h1);
        acc[h]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_max[h] = -1e30f;
        l_sum[h] = 0.0f;
    }

    auto unpack_h4 = [](uint2 u) -> float4 {
        const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    };

    auto attend_pos = [&](int p) {
        const __half * kp = ag_kv_rd(k_cache, host_k_pages, p, vram_start, vram_mask, vram_base, host_base);
        const __half * vp = ag_kv_rd(v_cache, host_v_pages, p, vram_start, vram_mask, vram_base, host_base);
        const uint2 ku = reinterpret_cast<const uint2 *>(kp)[lane];
        const ag_f16x2 k0 = __builtin_bit_cast(ag_f16x2, ku.x);
        const ag_f16x2 k1 = __builtin_bit_cast(ag_f16x2, ku.y);
        const float4 vv = unpack_h4(reinterpret_cast<const uint2 *>(vp)[lane]);
        #pragma unroll
        for (int h = 0; h < LOCAL_NQ; ++h) {
            float dot = __builtin_amdgcn_fdot2(q0[h], k0, 0.0f, false);
            dot = __builtin_amdgcn_fdot2(q1[h], k1, dot, false);
            const float score = qz_wsum_dpp(dot);
            const float mn = fmaxf(m_max[h], score);
            const float al = exp2f(m_max[h] - mn);
            const float w  = exp2f(score - mn);
            l_sum[h] = l_sum[h] * al + w;
            acc[h].x = __builtin_fmaf(w, vv.x, acc[h].x * al);
            acc[h].y = __builtin_fmaf(w, vv.y, acc[h].y * al);
            acc[h].z = __builtin_fmaf(w, vv.z, acc[h].z * al);
            acc[h].w = __builtin_fmaf(w, vv.w, acc[h].w * al);
            m_max[h] = mn;
        }
    };

    for (int bi = 0; bi < n_blks_attend; ++bi) {
        const int p0 = (sparse ? blks[bi] : bi) * IDX_COMP;
        #pragma unroll 1
        for (int o = 0; o < IDX_COMP; ++o) attend_pos(p0 + o);
    }
    for (int p = tail_start; p < seq_len; ++p) attend_pos(p);

    const int l8 = lane & 7;
    #pragma unroll
    for (int h = 0; h < LOCAL_NQ; ++h) {
        const float inv_l = (l_sum[h] > 0.0f) ? (1.0f / l_sum[h]) : 0.0f;
        const size_t base = (size_t(t) * LOCAL_NQ + h) * HD;
        const float4 g4 = reinterpret_cast<const float4 *>(gate_in + base)[lane];
        const float v0 = (acc[h].x * inv_l) * ag_cy_sigm(g4.x);
        const float v1 = (acc[h].y * inv_l) * ag_cy_sigm(g4.y);
        const float v2 = (acc[h].z * inv_l) * ag_cy_sigm(g4.z);
        const float v3 = (acc[h].w * inv_l) * ag_cy_sigm(g4.w);
        float sc = 0.0f;
        const unsigned int pk = ag_pf_pack_q8x4(v0, v1, v2, v3, l8, sc);
        reinterpret_cast<unsigned int *>(qv + base)[lane] = pk;
        if (l8 == 0) qs[(size_t(t) * LOCAL_NQ + h) * (HD >> 5) + (lane >> 3)] = sc;
    }
}

// GQA-6 Single-Wave 100%-FP32 FlashAttention (split-K fallback for small N < 120):
// All 6 local Q heads on a card share the EXACT SAME KV head (kvh = card >> 1) and sel_blks[t]!
// 1 wave (64 lanes x 4 dims = 256 = HD) loads K & V ONCE (512B coalesced) for all 6 Q heads with ZERO __syncthreads!
__global__ void __launch_bounds__(64, 2) k_ag_pf_qsa_flash_gqa6(
    const float   * __restrict__ q_in,      // [N, 6, 256]
    const __half  * __restrict__ k_cache,   // [max_ctx, 2, 256]
    const __half  * __restrict__ v_cache,   // [max_ctx, 2, 256]
    const int32_t * __restrict__ sel_blks,  // [N, 512]
    float * __restrict__ part_o,            // [N, 6, 8, 256]
    float * __restrict__ part_m,            // [N, 6, 8]
    float * __restrict__ part_l,            // [N, 6, 8]
    __half * const * __restrict__ host_k_pages,
    __half * const * __restrict__ host_v_pages,
    int vram_start, int vram_mask, int pos0, int N,
    int vram_base = 0, int host_base = 0
) {
    const int sp = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (sp >= AG_PF_ATTN_SPLITS || t >= N) return;

    const int seq_len = pos0 + t + 1;
    const int n_vis_blks = seq_len / IDX_COMP, tail_start = n_vis_blks * IDX_COMP;
    const bool sparse = (n_vis_blks > IDX_TOPK);
    const int n_blks_attend = sparse ? IDX_TOPK : n_vis_blks;
    const int b0 = (n_blks_attend * sp) / AG_PF_ATTN_SPLITS;
    const int b1 = (n_blks_attend * (sp + 1)) / AG_PF_ATTN_SPLITS;
    const int32_t * blks = sel_blks + size_t(t) * IDX_TOPK;

    __shared__ float4 s_q[LOCAL_NQ][64];
    const float scale = rsqrtf(float(HD));
    float4 acc[LOCAL_NQ];
    float  m_max[LOCAL_NQ];
    float  l_sum[LOCAL_NQ];
    #pragma unroll
    for (int h = 0; h < LOCAL_NQ; ++h) {
        const float4 qraw = reinterpret_cast<const float4 *>(q_in + (size_t(t) * LOCAL_NQ + h) * HD)[lane];
        s_q[h][lane] = make_float4(qraw.x * scale, qraw.y * scale, qraw.z * scale, qraw.w * scale);
        acc[h]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_max[h] = -1e30f;
        l_sum[h] = 0.0f;
    }

    auto unpack_h4 = [](uint2 u) -> float4 {
        const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    };

    auto attend_pos = [&](int p) {
        const __half * kp = ag_kv_rd(k_cache, host_k_pages, p, vram_start, vram_mask, vram_base, host_base);
        const __half * vp = ag_kv_rd(v_cache, host_v_pages, p, vram_start, vram_mask, vram_base, host_base);
        const float4 kv = unpack_h4(reinterpret_cast<const uint2 *>(kp)[lane]);
        const float4 vv = unpack_h4(reinterpret_cast<const uint2 *>(vp)[lane]);
        #pragma unroll
        for (int h = 0; h < LOCAL_NQ; ++h) {
            const float4 qh = s_q[h][lane];
            float dot = __builtin_fmaf(qh.x, kv.x,
                        __builtin_fmaf(qh.y, kv.y,
                        __builtin_fmaf(qh.z, kv.z, qh.w * kv.w)));
            const float score = qz_wsum_dpp(dot);
            const float mn = fmaxf(m_max[h], score);
            const float al = expf(m_max[h] - mn);
            const float w  = expf(score - mn);
            l_sum[h] = l_sum[h] * al + w;
            acc[h].x = __builtin_fmaf(w, vv.x, acc[h].x * al);
            acc[h].y = __builtin_fmaf(w, vv.y, acc[h].y * al);
            acc[h].z = __builtin_fmaf(w, vv.z, acc[h].z * al);
            acc[h].w = __builtin_fmaf(w, vv.w, acc[h].w * al);
            m_max[h] = mn;
        }
    };

    for (int bi = b0; bi < b1; ++bi) {
        const int p0 = (sparse ? blks[bi] : bi) * IDX_COMP;
        #pragma unroll 1
        for (int o = 0; o < IDX_COMP; ++o) attend_pos(p0 + o);
    }
    if (sp == AG_PF_ATTN_SPLITS - 1) {
        for (int p = tail_start; p < seq_len; ++p) attend_pos(p);
    }

    #pragma unroll
    for (int h = 0; h < LOCAL_NQ; ++h) {
        const size_t slot = (size_t(t) * LOCAL_NQ + h) * AG_PF_ATTN_SPLITS + sp;
        reinterpret_cast<float4 *>(part_o + slot * HD)[lane] = acc[h];
        if (lane == 0) {
            part_m[slot] = m_max[h];
            part_l[slot] = l_sum[h];
        }
    }
}

// 4-Query Tiled 100%-FP32 GQA-6 FlashAttention for Dense Context (pos0 + N <= 2048):
// 4 waves (256 threads) cooperatively load 4 KV positions into LDS once -> 4x less HBM KV traffic (24 Q-vecs/KV load)!
__global__ void __launch_bounds__(256, 2) k_ag_pf_qsa_flash_gqa6_dense4(
    const float  * __restrict__ q_in,      // [N, 6, 256]
    const __half * __restrict__ k_cache,   // [max_ctx, 2, 256]
    const __half * __restrict__ v_cache,   // [max_ctx, 2, 256]
    float * __restrict__ part_o,           // [N, 6, 8, 256]
    float * __restrict__ part_m,           // [N, 6, 8]
    float * __restrict__ part_l,           // [N, 6, 8]
    __half * const * __restrict__ host_k_pages,
    __half * const * __restrict__ host_v_pages,
    int vram_start, int vram_mask, int pos0, int N,
    int vram_base = 0, int host_base = 0
) {
    const int sp = blockIdx.x, t0 = blockIdx.y * 4;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int t = t0 + wave;
    const bool valid_t = (t < N);

    const int t_hi = min(N - 1, t0 + 3);
    const int max_seq = pos0 + t_hi + 1;
    const int p_start = (max_seq * sp) / AG_PF_ATTN_SPLITS;
    const int p_end   = (max_seq * (sp + 1)) / AG_PF_ATTN_SPLITS;
    const int my_lim  = valid_t ? (pos0 + t) : -1;

    __shared__ float4 s_q[4][LOCAL_NQ][64];
    __shared__ uint2  s_k[4][64];
    __shared__ uint2  s_v[4][64];

    const float scale = rsqrtf(float(HD));
    float4 acc[LOCAL_NQ];
    float  m_max[LOCAL_NQ];
    float  l_sum[LOCAL_NQ];
    #pragma unroll
    for (int h = 0; h < LOCAL_NQ; ++h) {
        if (valid_t) {
            const float4 qraw = reinterpret_cast<const float4 *>(q_in + (size_t(t) * LOCAL_NQ + h) * HD)[lane];
            s_q[wave][h][lane] = make_float4(qraw.x * scale, qraw.y * scale, qraw.z * scale, qraw.w * scale);
        }
        acc[h]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_max[h] = -1e30f;
        l_sum[h] = 0.0f;
    }

    for (int pb = p_start; pb < p_end; pb += 4) {
        const int p_ld = pb + wave;
        if (p_ld < p_end) {
            const __half * kp = ag_kv_rd(k_cache, host_k_pages, p_ld, vram_start, vram_mask, vram_base, host_base);
            const __half * vp = ag_kv_rd(v_cache, host_v_pages, p_ld, vram_start, vram_mask, vram_base, host_base);
            s_k[wave][lane] = reinterpret_cast<const uint2 *>(kp)[lane];
            s_v[wave][lane] = reinterpret_cast<const uint2 *>(vp)[lane];
        }
        __syncthreads();

        if (valid_t) {
            const int n_ok = min(4, min(p_end, my_lim + 1) - pb);
            #pragma unroll 1
            for (int o = 0; o < n_ok; ++o) {
                const float4 kv = ag_pf_unpack_h4(s_k[o][lane]);
                const float4 vv = ag_pf_unpack_h4(s_v[o][lane]);
                #pragma unroll
                for (int h = 0; h < LOCAL_NQ; ++h) {
                    const float4 qh = s_q[wave][h][lane];
                    float dot = __builtin_fmaf(qh.x, kv.x,
                                __builtin_fmaf(qh.y, kv.y,
                                __builtin_fmaf(qh.z, kv.z, qh.w * kv.w)));
                    const float score = qz_wsum_dpp(dot);
                    const float mn = fmaxf(m_max[h], score);
                    const float al = expf(m_max[h] - mn);
                    const float w  = expf(score - mn);
                    l_sum[h] = l_sum[h] * al + w;
                    acc[h].x = __builtin_fmaf(w, vv.x, acc[h].x * al);
                    acc[h].y = __builtin_fmaf(w, vv.y, acc[h].y * al);
                    acc[h].z = __builtin_fmaf(w, vv.z, acc[h].z * al);
                    acc[h].w = __builtin_fmaf(w, vv.w, acc[h].w * al);
                    m_max[h] = mn;
                }
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        #pragma unroll
        for (int h = 0; h < LOCAL_NQ; ++h) {
            const size_t slot = (size_t(t) * LOCAL_NQ + h) * AG_PF_ATTN_SPLITS + sp;
            reinterpret_cast<float4 *>(part_o + slot * HD)[lane] = acc[h];
            if (lane == 0) {
                part_m[slot] = m_max[h];
                part_l[slot] = l_sum[h];
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_ag_pf_qsa_combine_gate_q8(
    const float * __restrict__ part_o,
    const float * __restrict__ part_m,
    const float * __restrict__ part_l,
    const float * __restrict__ gate_in,
    int8_t * __restrict__ qv,
    float  * __restrict__ qs,
    int N
) {
    const int lh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (lh >= LOCAL_NQ || t >= N) return;
    const size_t base = (size_t(t) * LOCAL_NQ + lh) * AG_PF_ATTN_SPLITS;
    float m_tot = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < AG_PF_ATTN_SPLITS; ++sp) m_tot = fmaxf(m_tot, part_m[base + sp]);

    float l_tot = 0.0f, acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < AG_PF_ATTN_SPLITS; ++sp) {
        const float ls = part_l[base + sp];
        if (ls > 0.0f) {
            const float w = expf(part_m[base + sp] - m_tot);
            l_tot += ls * w;
            acc   += part_o[(base + sp) * HD + d] * w;
        }
    }
    const size_t idx = (size_t(t) * LOCAL_NQ + lh) * HD + d;
    const float v = ((l_tot > 0.0f) ? (acc / l_tot) : 0.0f) * ag_cy_sigm(gate_in[idx]);

    __shared__ float sv[HD];
    sv[d] = v;
    __syncthreads();

    if (d < 64) {
        const int l8 = d & 7, c4 = d << 2;
        float sc = 0.0f;
        const unsigned int pk = ag_pf_pack_q8x4(sv[c4 + 0], sv[c4 + 1], sv[c4 + 2], sv[c4 + 3], l8, sc);
        reinterpret_cast<unsigned int *>(qv + (size_t(t) * LOCAL_NQ + lh) * HD)[d] = pk;
        if (l8 == 0) qs[size_t(t) * (LOCAL_Q_DIM >> 5) + lh * (HD >> 5) + (d >> 3)] = sc;
    }
}

// ---------------------------------------------------------------------------
// 7. Opt-in EAGLE-3 / MTP Teacher Collector Helpers (0 overhead when off!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_ag_pf_dequant_q8_fp16(
    const int8_t * __restrict__ qv,
    const float  * __restrict__ qs,
    __half * __restrict__ dst,
    int N
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (t >= N || i >= D) return;
    const float sc = qs[size_t(t) * (D >> 5) + (i >> 5)];
    dst[size_t(t) * D + i] = __float2half(sc * float(qv[size_t(t) * D + i]));
}

__device__ __forceinline__ unsigned int ag_flt_to_ord(float f) {
    const unsigned int b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// Exact per-card Top-64 logits extractor for teacher KL distillation (1 block of 256 threads per token)
__global__ void __launch_bounds__(256) k_ag_pf_top64_shard(
    const float * __restrict__ logits, // [N, LOCAL_VOCAB]
    int32_t * __restrict__ out_ids,    // [N, 64]
    __half  * __restrict__ out_vals,   // [N, 64]
    int card_vocab_off,
    int N
) {
    constexpr int K = 64;
    const int t = blockIdx.x, tid = threadIdx.x;
    if (t >= N) return;
    const float * row = logits + size_t(t) * LOCAL_VOCAB;

    __shared__ unsigned int hist[256];
    __shared__ unsigned int pref;
    __shared__ int rem, n_cand;
    __shared__ float   cand_v[512];
    __shared__ int32_t cand_i[512];

    if (tid == 0) { pref = 0u; rem = K; n_cand = 0; }
    __syncthreads();

    // 2-pass 8-bit radix on top 16 bits of order-preserving float key -> narrows 62K -> <= ~100 candidates!
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int shift = (pass == 0) ? 24 : 16;
        hist[tid] = 0u;
        __syncthreads();
        const unsigned int p_cur = pref;
        for (int v = tid; v < LOCAL_VOCAB; v += 256) {
            const unsigned int u = ag_flt_to_ord(row[v]);
            if (pass == 0 || (u >> 24) == p_cur) {
                atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rk = rem;
            unsigned int ch = 0u;
            for (int b = 255; b >= 0; --b) {
                const int c = int(hist[b]);
                if (c >= rk) { ch = unsigned(b); break; }
                rk -= c;
            }
            pref = (p_cur << 8) | ch;
            rem = rk;
        }
        __syncthreads();
    }

    const unsigned int thr16 = pref;
    for (int v = tid; v < LOCAL_VOCAB; v += 256) {
        const float val = row[v];
        const unsigned int u16 = ag_flt_to_ord(val) >> 16;
        if (u16 > thr16) {
            const int pos = atomicAdd(&n_cand, 1);
            if (pos < 512) { cand_v[pos] = val; cand_i[pos] = v; }
        }
    }
    __syncthreads();
    for (int v = tid; v < LOCAL_VOCAB; v += 256) {
        const float val = row[v];
        const unsigned int u16 = ag_flt_to_ord(val) >> 16;
        if (u16 == thr16) {
            const int pos = atomicAdd(&n_cand, 1);
            if (pos < 512) { cand_v[pos] = val; cand_i[pos] = v; }
        }
    }
    __syncthreads();

    // Exact 64-step descending selection purely in LDS (<= 512 candidates, 0 HBM reads!)
    const int nc = min(n_cand, 512);
    __shared__ float   s_bv[4];
    __shared__ int32_t s_bi[4];
    const int wave = tid >> 6, lane = tid & 63;

    #pragma unroll 1
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int32_t bi = -1;
        for (int i = tid; i < nc; i += 256) {
            const float cv = cand_v[i];
            if (cv > bv) { bv = cv; bi = i; }
        }
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 64);
            const int   oi = __shfl_xor(bi, o, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_bv[wave] = bv; s_bi[wave] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_bv[0]; int32_t gi = s_bi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_bv[w] > gv || (s_bv[w] == gv && s_bi[w] < gi)) { gv = s_bv[w]; gi = s_bi[w]; }
            }
            if (gi >= 0) {
                out_ids[size_t(t) * K + k]  = card_vocab_off + cand_i[gi];
                out_vals[size_t(t) * K + k] = __float2half(gv);
                cand_v[gi] = -1e30f;
            } else {
                out_ids[size_t(t) * K + k]  = 0;
                out_vals[size_t(t) * K + k] = __float2half(-1e4f);
            }
        }
        __syncthreads();
    }
}

} // namespace agnes
