// NemoSand: Zero-Copy DeepSeek-V4.1 196.6B Conditional Memory (Engram) Sidecar for NemoChonk.
// Grafts Layer 1 (slot 0) from DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file via read-only mmap
// + M4-Sparse adapter (76.5 MiB Q8_0 VRAM/card, 0 P2P All-Reduce, zero-touch when disabled).
// Reference: https://github.com/RNA4219/NemoSand (MITNC-1.0)
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "unicode.h"

namespace nc {

static constexpr int NC_ENG_N_EMBD      = 3072;
static constexpr int NC_ENG_N_STREAM    = 3;
static constexpr int NC_ENG_N_GRAM      = 4;
static constexpr int NC_ENG_HEADS_PER   = 8;
static constexpr int NC_ENG_N_COLS      = (NC_ENG_N_GRAM - 1) * NC_ENG_HEADS_PER; // 24
static constexpr int NC_ENG_HEAD_DIM    = 256;
static constexpr int NC_ENG_ROW_DIM     = NC_ENG_N_COLS * NC_ENG_HEAD_DIM;        // 6144
static constexpr int NC_ENG_KV_ROWS     = NC_ENG_N_EMBD * (NC_ENG_N_STREAM + 1);  // 12288
static constexpr int NC_ENG_Q8_BLK_SZ   = 32;
static constexpr int NC_ENG_Q8_BLK_B    = 34;                                     // fp16 scale + 32 int8
static constexpr int NC_ENG_ROW_BYTES   = (NC_ENG_HEAD_DIM / NC_ENG_Q8_BLK_SZ) * NC_ENG_Q8_BLK_B; // 272
static constexpr int NC_ENG_TOK_BYTES   = NC_ENG_N_COLS * NC_ENG_ROW_BYTES;       // 6528 bytes/token raw Q8_0
static constexpr int NC_ENG_PKT_RAW_OFF = 16;                                     // 16B header: float keep at +0
static constexpr int NC_ENG_PKT_BYTES   = NC_ENG_PKT_RAW_OFF + NC_ENG_TOK_BYTES;  // 6544 bytes/token (16B-aligned)

__device__ __forceinline__ uint32_t nc_eng_pack4_i8(float4 v, float sc) {
    int i0 = __float2int_rn(v.x * sc); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
    int i1 = __float2int_rn(v.y * sc); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
    int i2 = __float2int_rn(v.z * sc); i2 = i2 < -127 ? -127 : (i2 > 127 ? 127 : i2);
    int i3 = __float2int_rn(v.w * sc); i3 = i3 < -127 ? -127 : (i3 > 127 ? 127 : i3);
    return ((uint32_t)(uint8_t)(int8_t) i0) |
           (((uint32_t)(uint8_t)(int8_t) i1) << 8) |
           (((uint32_t)(uint8_t)(int8_t) i2) << 16) |
           (((uint32_t)(uint8_t)(int8_t) i3) << 24);
}

// ---- GPU Kernels for Layer-1 Engram Injection ----

// Unpack unified Engram packets [m, 6544B] -> contiguous (aq[m, 6144], as[m, 192])
// Grid: <<<m, 256>>>
__global__ void __launch_bounds__(256) k_nc_engram_unpack_q8_raw(
        const uint8_t * __restrict__ pkt,
        int8_t * __restrict__ aq,
        float * __restrict__ as,
        int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, sub = tid >> 5, lane = tid & 31;
    const int nblk = NC_ENG_ROW_DIM >> 5; // 192 blocks of 32 per token
    const uint8_t * p = pkt + (size_t) row * NC_ENG_PKT_BYTES;
    const bool alive = (*(const float *) p > 0.0f);
    const uint8_t * rbase = p + NC_ENG_PKT_RAW_OFF;
    int8_t * qdst = aq + (size_t) row * NC_ENG_ROW_DIM;
    float  * sdst = as + (size_t) row * nblk;
    if (alive) {
        for (int b = sub; b < nblk; b += 8) {
            const uint8_t * bp = rbase + (size_t) b * NC_ENG_Q8_BLK_B;
            uint16_t h = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            __half hf;
            memcpy(&hf, &h, 2);
            qdst[(b << 5) + lane] = (int8_t) bp[2 + lane];
            if (lane == 0) sdst[b] = __half2float(hf);
        }
    } else {
        for (int b = sub; b < nblk; b += 8) {
            qdst[(b << 5) + lane] = 0;
            if (lane == 0) sdst[b] = 0.0f;
        }
    }
}

// Unified Single-Graph Decode/Verify Engram Mailbox Wait + Coalesced PCIe Read + Q8 Unpack into L2-hot (aq, as, pkt_hdr)!
// Mailbox layout: uint32_t ready_seq at +0, m * 6544B unified packets at +64. Waits for ready_seq >= (uint32_t) meta_d[3].
// Eliminates the L0/L1 HIP Graph split (4 hipGraphLaunch calls + 4 H2D hipMemcpyAsync submissions) on BOTH decode & verify!
// Grid: <<<m, 256>>>
__global__ void __launch_bounds__(256) k_nc_engram_wait_unpack_q8(
        const uint8_t * __restrict__ mbox_d,
        const int32_t * __restrict__ exp_seq_d,
        uint8_t * __restrict__ pkt_hdr_out,
        int8_t * __restrict__ aq,
        float * __restrict__ as,
        int m = 1) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, sub = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        const uint32_t exp_seq = (uint32_t) (*exp_seq_d);
        const uint32_t * seq_p = (const uint32_t *) mbox_d;
        while (__hip_atomic_load(seq_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < exp_seq)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    const uint8_t * p = mbox_d + 64 + (size_t) row * NC_ENG_PKT_BYTES;
    const float kp = *(const float *) p;
    if (tid == 0) *(float *)(pkt_hdr_out + (size_t) row * NC_ENG_PKT_BYTES) = kp;
    const int nblk = NC_ENG_ROW_DIM >> 5;
    int8_t * qdst = aq + (size_t) row * NC_ENG_ROW_DIM;
    float  * sdst = as + (size_t) row * nblk;
    if (kp > 0.0f) {
        const uint8_t * rbase = p + NC_ENG_PKT_RAW_OFF;
        for (int b = sub; b < nblk; b += 8) {
            const uint8_t * bp = rbase + (size_t) b * NC_ENG_Q8_BLK_B;
            uint16_t h = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            __half hf;
            memcpy(&hf, &h, 2);
            qdst[(b << 5) + lane] = (int8_t) bp[2 + lane];
            if (lane == 0) sdst[b] = __half2float(hf);
        }
    } else {
        for (int b = sub; b < nblk; b += 8) {
            qdst[(b << 5) + lane] = 0;
            if (lane == 0) sdst[b] = 0.0f;
        }
    }
}

// Batched 0-LDS Zero-Spill Q8_0 GEMV for Engram W_kv when n = 1..6 (supports TP4 row-sharding + dead-token skip!).
// Grid: <<<(N_loc + 3) / 4, 256>>>
template <int NT>
__global__ __launch_bounds__(256, NT <= 8 ? 4 : 3) void k_nc_engram_gemv_q8_rpb4_batch(
        const uint8_t * __restrict__ pkt,
        const int8_t * __restrict__ aq,
        const float * __restrict__ as,
        const int8_t * __restrict__ qv,
        const __half * __restrict__ qs,
        float * __restrict__ dst,
        int K, int N_loc, int dst_stride, int dst_off) {
    bool any_alive = false;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (*(const float *)(pkt + (size_t) t * NC_ENG_PKT_BYTES) > 0.0f) any_alive = true;
    }
    if (!any_alive) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    if (r >= N_loc) return;
    const int n16 = K >> 4, nblk = K >> 5;
    const int4 * w4 = (const int4 *) (qv + (size_t) r * K);
    const __half * qsr = qs + (size_t) r * nblk;
    float sum[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;
    #pragma unroll 2
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        const int4 wv = w4[i];
        const float ws = __half2float(qsr[b]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 * a4 = (const int4 *) (aq + (size_t) t * K);
            const float * ast = as + (size_t) t * nblk;
            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], wv), ast[b] * ws, sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = nc_wsum64(sum[t]);
        if (lane == 0) dst[(size_t) t * dst_stride + dst_off + r] = v;
    }
}

// 2-Hop Contention-Free TP4 P2P All-Gather (c^1 then c^3) of uncached FP32 eng_kv_ag[NT][4 * N_loc] (bit-exact!).
// Grid: <<<1, 256>>>
template <int NT>
__global__ __launch_bounds__(256) void k_nc_engram_p2p_ag_tp4(
        const uint8_t * __restrict__ pkt,
        float * __restrict__ my_ag,
        float * __restrict__ peer1_ag,
        float * __restrict__ peer2_ag,
        uint32_t * __restrict__ my_f0, uint32_t * __restrict__ my_f1,
        uint32_t * __restrict__ p1_f0, uint32_t * __restrict__ p2_f1,
        const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int rank, int N_loc) {
    const int tid = threadIdx.x;
    const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
    bool any_alive = false;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (*(const float *)(pkt + (size_t) t * NC_ENG_PKT_BYTES) > 0.0f) any_alive = true;
    }
    const int n4 = N_loc >> 2;
    float4 * my4 = (float4 *) my_ag;
    float4 * p14 = (float4 *) peer1_ag;
    float4 * p24 = (float4 *) peer2_ag;

    if (any_alive) {
        const int tot1 = NT * n4;
        for (int i = tid; i < tot1; i += 256) {
            const int t = (NT == 1) ? 0 : (i / n4);
            const int c4 = (NT == 1) ? i : (i % n4);
            const size_t off = (size_t) (t * 4 + rank) * n4 + c4;
            p14[off] = my4[off];
        }
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    if (any_alive) {
        __builtin_amdgcn_buffer_wbinvl1();
        const int s_pair = rank & ~1;
        const int pair4 = 2 * n4;
        const int tot2 = NT * pair4;
        for (int i = tid; i < tot2; i += 256) {
            const int t = (NT == 1) ? 0 : (i / pair4);
            const int c4 = (NT == 1) ? i : (i % pair4);
            const size_t off = (size_t) (t * 4 + s_pair) * n4 + c4;
            p24[off] = my4[off];
        }
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    if (any_alive) __builtin_amdgcn_buffer_wbinvl1();
}

// Layer-1 Engram contrastive gate + residual injection into streams[m][3][D] (Prefill path).
// Grid: <<<m, 256>>>
__global__ void __launch_bounds__(256) k_nc_engram_gate_apply(
        float * __restrict__ streams,
        const float * __restrict__ kv,
        const float * __restrict__ w_gate,
        const uint8_t * __restrict__ pkt,
        float alpha, float tau,
        float sm0, float sm1, float sm2,
        float rms_eps, int D, int m, bool smask2_only) {
    __shared__ float sm_x[4], sm_k[4], sm_d[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const float kp = *(const float *)(pkt + (size_t) row * NC_ENG_PKT_BYTES);
    if (kp <= 0.0f || alpha == 0.0f) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int D4 = D >> 2;
    const float smask[3] = { sm0, sm1, sm2 };
    const size_t kv_stride = smask2_only ? (size_t) (2 * D) : (size_t) (4 * D);
    const float * kv_row = kv + (size_t) row * kv_stride;
    const float4 * val4 = (const float4 *) (kv_row + (smask2_only ? (size_t) D : (size_t) (3 * D)));
    const float inv_sqrt_d = rsqrtf((float) D);

    for (int s = 0; s < 3; ++s) {
        if (smask[s] == 0.0f) continue;
        float4 * x4 = (float4 *) (streams + (size_t) (row * 3 + s) * D);
        const float4 * k4 = (const float4 *) (kv_row + (smask2_only ? (size_t) 0 : (size_t) s * D));
        const float4 * g4 = (const float4 *) (w_gate + (size_t) s * D);
        float sx = 0.0f, sk = 0.0f, sd = 0.0f;
        for (int d = tid; d < D4; d += 256) {
            const float4 xv = x4[d], kvv = k4[d], gv = g4[d];
            sx += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
            sk += kvv.x*kvv.x + kvv.y*kvv.y + kvv.z*kvv.z + kvv.w*kvv.w;
            sd += xv.x*kvv.x*gv.x + xv.y*kvv.y*gv.y + xv.z*kvv.z*gv.z + xv.w*kvv.w*gv.w;
        }
        sx = nc_wsum64(sx); sk = nc_wsum64(sk); sd = nc_wsum64(sd);
        if (lane == 0) { sm_x[wave] = sx; sm_k[wave] = sk; sm_d[wave] = sd; }
        __syncthreads();
        const float inv_x = rsqrtf((sm_x[0] + sm_x[1] + sm_x[2] + sm_x[3]) / (float) D + rms_eps);
        const float inv_k = rsqrtf((sm_k[0] + sm_k[1] + sm_k[2] + sm_k[3]) / (float) D + rms_eps);
        const float dot = (sm_d[0] + sm_d[1] + sm_d[2] + sm_d[3]) * inv_x * inv_k * inv_sqrt_d;
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float sgn = (dot < 0.0f) ? -1.0f : 1.0f;
        float gate = 1.0f / (1.0f + __expf(-(mag * sgn)));
        if (tau > 0.0f) gate = fminf(1.0f, fmaxf(0.0f, gate - tau));
        gate *= smask[s] * kp * alpha;
        if (gate != 0.0f) {
            for (int d = tid; d < D4; d += 256) {
                float4 xv = x4[d]; const float4 vv = val4[d];
                xv.x = __builtin_fmaf(vv.x, gate, xv.x);
                xv.y = __builtin_fmaf(vv.y, gate, xv.y);
                xv.z = __builtin_fmaf(vv.z, gate, xv.z);
                xv.w = __builtin_fmaf(vv.w, gate, xv.w);
                x4[d] = xv;
            }
        }
        __syncthreads();
    }
}

// Fused Layer-1 Engram gate + dual/single HC read + RMSNorm + per-32 Q8_0 quant (Decode / MTP Verify / Batch Decode).
// Eliminates 3 separate kernel launches & 3 full HBM2 round-trips while keeping 100.000% bit-exact IEEE-754 order!
// Grid: <<<m, 256>>>
__global__ void __launch_bounds__(256) k_nc_engram_gate_hc_q8(
        float * __restrict__ streams,
        const float * __restrict__ kv,
        const float * __restrict__ w_gate,
        const uint8_t * __restrict__ pkt,
        float alpha, float tau,
        float sm0, float sm1, float sm2,
        float rms_eps, int D, int m, bool smask2_only,
        const float * __restrict__ hc_w0, const float * __restrict__ nw0,
        float * __restrict__ out0, int8_t * __restrict__ aq0, float * __restrict__ as0,
        const float * __restrict__ hc_w1, const float * __restrict__ nw1,
        float * __restrict__ out1, int8_t * __restrict__ aq1, float * __restrict__ as1) {
    __shared__ float sm_x[4], sm_k[4], sm_d[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int D4 = D >> 2;
    const float kp = *(const float *)(pkt + (size_t) row * NC_ENG_PKT_BYTES);
    if (kp > 0.0f && alpha != 0.0f) {
        const float smask[3] = { sm0, sm1, sm2 };
        const size_t kv_stride = smask2_only ? (size_t) (2 * D) : (size_t) (4 * D);
        const float * kv_row = kv + (size_t) row * kv_stride;
        const float4 * val4 = (const float4 *) (kv_row + (smask2_only ? (size_t) D : (size_t) (3 * D)));
        const float inv_sqrt_d = rsqrtf((float) D);
        for (int s = 0; s < 3; ++s) {
            if (smask[s] == 0.0f) continue;
            float4 * x4 = (float4 *) (streams + (size_t) (row * 3 + s) * D);
            const float4 * k4 = (const float4 *) (kv_row + (smask2_only ? (size_t) 0 : (size_t) s * D));
            const float4 * g4 = (const float4 *) (w_gate + (size_t) s * D);
            float sx = 0.0f, sk = 0.0f, sd = 0.0f;
            for (int d = tid; d < D4; d += 256) {
                const float4 xv = x4[d], kvv = k4[d], gv = g4[d];
                sx += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
                sk += kvv.x*kvv.x + kvv.y*kvv.y + kvv.z*kvv.z + kvv.w*kvv.w;
                sd += xv.x*kvv.x*gv.x + xv.y*kvv.y*gv.y + xv.z*kvv.z*gv.z + xv.w*kvv.w*gv.w;
            }
            sx = nc_wsum64(sx); sk = nc_wsum64(sk); sd = nc_wsum64(sd);
            if (lane == 0) { sm_x[wave] = sx; sm_k[wave] = sk; sm_d[wave] = sd; }
            __syncthreads();
            const float inv_x = rsqrtf((sm_x[0] + sm_x[1] + sm_x[2] + sm_x[3]) / (float) D + rms_eps);
            const float inv_k = rsqrtf((sm_k[0] + sm_k[1] + sm_k[2] + sm_k[3]) / (float) D + rms_eps);
            const float dot = (sm_d[0] + sm_d[1] + sm_d[2] + sm_d[3]) * inv_x * inv_k * inv_sqrt_d;
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            const float sgn = (dot < 0.0f) ? -1.0f : 1.0f;
            float gate = 1.0f / (1.0f + __expf(-(mag * sgn)));
            if (tau > 0.0f) gate = fminf(1.0f, fmaxf(0.0f, gate - tau));
            gate *= smask[s] * kp * alpha;
            if (gate != 0.0f) {
                for (int d = tid; d < D4; d += 256) {
                    float4 xv = x4[d]; const float4 vv = val4[d];
                    xv.x = __builtin_fmaf(vv.x, gate, xv.x);
                    xv.y = __builtin_fmaf(vv.y, gate, xv.y);
                    xv.z = __builtin_fmaf(vv.z, gate, xv.z);
                    xv.w = __builtin_fmaf(vv.w, gate, xv.w);
                    x4[d] = xv;
                }
            }
            __syncthreads();
        }
    }

    const float a0 = hc_w0[0], a1 = hc_w0[1], a2 = hc_w0[2];
    const float b0 = hc_w1 ? hc_w1[0] : 0.0f, b1 = hc_w1 ? hc_w1[1] : 0.0f, b2 = hc_w1 ? hc_w1[2] : 0.0f;
    const float4 * s0 = (const float4 *) (streams + (size_t) (row * 3 + 0) * D);
    const float4 * s1 = (const float4 *) (streams + (size_t) (row * 3 + 1) * D);
    const float4 * s2 = (const float4 *) (streams + (size_t) (row * 3 + 2) * D);
    const float4 * n0 = (const float4 *) nw0;
    const float4 * n1 = hc_w1 ? (const float4 *) nw1 : nullptr;
    float4 * d0 = out0 ? (float4 *) (out0 + (size_t) row * D) : nullptr;
    float4 * d1 = (hc_w1 && out1) ? (float4 *) (out1 + (size_t) row * D) : nullptr;
    const int nblk = D >> 5;

    float4 r_v0[3], r_v1[3];
    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid + j * 256;
        if (d < D4) {
            const float4 x0 = s0[d], x1 = s1[d], x2 = s2[d];
            const float4 v0 = make_float4(a0*x0.x + a1*x1.x + a2*x2.x, a0*x0.y + a1*x1.y + a2*x2.y,
                                          a0*x0.z + a1*x1.z + a2*x2.z, a0*x0.w + a1*x1.w + a2*x2.w);
            r_v0[j] = v0;
            ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
            if (hc_w1) {
                const float4 v1 = make_float4(b0*x0.x + b1*x1.x + b2*x2.x, b0*x0.y + b1*x1.y + b2*x2.y,
                                              b0*x0.z + b1*x1.z + b2*x2.z, b0*x0.w + b1*x1.w + b2*x2.w);
                r_v1[j] = v1;
                ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
            }
        }
    }
    ss0 = nc_wsum64(ss0);
    if (hc_w1) ss1 = nc_wsum64(ss1);
    if (lane == 0) { sm_x[wave] = ss0; if (hc_w1) sm_k[wave] = ss1; }
    __syncthreads();
    const float inv0 = rsqrtf((sm_x[0] + sm_x[1] + sm_x[2] + sm_x[3]) / (float) D + rms_eps);
    const float inv1 = hc_w1 ? rsqrtf((sm_k[0] + sm_k[1] + sm_k[2] + sm_k[3]) / (float) D + rms_eps) : 0.0f;

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid + j * 256;
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (d < D4) {
            v0 = r_v0[j]; const float4 g0 = n0[d];
            v0.x *= inv0 * g0.x; v0.y *= inv0 * g0.y; v0.z *= inv0 * g0.z; v0.w *= inv0 * g0.w;
            if (d0) d0[d] = v0;
        }
        if (aq0) {
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, __shfl_xor(am, 1, 64));
            am = fmaxf(am, __shfl_xor(am, 2, 64));
            am = fmaxf(am, __shfl_xor(am, 4, 64));
            if (d < D4) {
                const float sc = am / 127.0f;
                const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                ((uint32_t *)(aq0 + (size_t) row * D))[d] = nc_eng_pack4_i8(v0, id);
                if ((lane & 7) == 0) as0[(size_t) row * nblk + (d >> 3)] = sc;
            }
        }
        if (hc_w1) {
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (d < D4) {
                v1 = r_v1[j]; const float4 g1 = n1[d];
                v1.x *= inv1 * g1.x; v1.y *= inv1 * g1.y; v1.z *= inv1 * g1.z; v1.w *= inv1 * g1.w;
                if (d1) d1[d] = v1;
            }
            if (aq1) {
                float am = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
                am = fmaxf(am, __shfl_xor(am, 1, 64));
                am = fmaxf(am, __shfl_xor(am, 2, 64));
                am = fmaxf(am, __shfl_xor(am, 4, 64));
                if (d < D4) {
                    const float sc = am / 127.0f;
                    const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                    ((uint32_t *)(aq1 + (size_t) row * D))[d] = nc_eng_pack4_i8(v1, id);
                    if ((lane & 7) == 0) as1[(size_t) row * nblk + (d >> 3)] = sc;
                }
            }
        }
    }
}

// Fused m=1 2-Hop TP4 P2P All-Gather + Contrastive Gate + Dual HC Read + RMSNorm + per-32 Q8_0 Quant (100% bit-exact!).
// Merges k_nc_engram_p2p_ag_tp4<1> and k_nc_engram_gate_hc_q8 into 1 single <<<1, 256>>> launch!
__global__ void __launch_bounds__(256) k_nc_engram_ag_gate_hc_q8_m1(
        float * __restrict__ my_ag,
        float * __restrict__ peer1_ag,
        float * __restrict__ peer2_ag,
        uint32_t * __restrict__ my_f0, uint32_t * __restrict__ my_f1,
        uint32_t * __restrict__ p1_f0, uint32_t * __restrict__ p2_f1,
        const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int rank, int N_loc,
        float * __restrict__ streams,
        const float * __restrict__ w_gate,
        const uint8_t * __restrict__ pkt,
        float alpha, float tau,
        float sm0, float sm1, float sm2,
        float rms_eps, int D, bool smask2_only,
        const float * __restrict__ hc_w0, const float * __restrict__ nw0,
        float * __restrict__ out0, int8_t * __restrict__ aq0, float * __restrict__ as0,
        const float * __restrict__ hc_w1, const float * __restrict__ nw1,
        float * __restrict__ out1, int8_t * __restrict__ aq1, float * __restrict__ as1) {
    __shared__ float sm_x[4], sm_k[4], sm_d[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
    const float kp = *(const float *) pkt;
    const bool any_alive = (kp > 0.0f);
    const int n4 = N_loc >> 2;
    float4 * my4 = (float4 *) my_ag;
    float4 * p14 = (float4 *) peer1_ag;
    float4 * p24 = (float4 *) peer2_ag;

    if (any_alive) {
        for (int i = tid; i < n4; i += 256) {
            const size_t off = (size_t) rank * n4 + i;
            p14[off] = my4[off];
        }
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    if (any_alive) {
        __builtin_amdgcn_buffer_wbinvl1();
        const int s_pair = rank & ~1;
        const int pair4 = 2 * n4;
        for (int i = tid; i < pair4; i += 256) {
            const size_t off = (size_t) s_pair * n4 + i;
            p24[off] = my4[off];
        }
        __threadfence_system();
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
            __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    if (any_alive) __builtin_amdgcn_buffer_wbinvl1();

    const int D4 = D >> 2;
    if (kp > 0.0f && alpha != 0.0f) {
        const float smask[3] = { sm0, sm1, sm2 };
        const float * kv_row = my_ag;
        const float4 * val4 = (const float4 *) (kv_row + (smask2_only ? (size_t) D : (size_t) (3 * D)));
        const float inv_sqrt_d = rsqrtf((float) D);
        for (int s = 0; s < 3; ++s) {
            if (smask[s] == 0.0f) continue;
            float4 * x4 = (float4 *) (streams + (size_t) s * D);
            const float4 * k4 = (const float4 *) (kv_row + (smask2_only ? (size_t) 0 : (size_t) s * D));
            const float4 * g4 = (const float4 *) (w_gate + (size_t) s * D);
            float sx = 0.0f, sk = 0.0f, sd = 0.0f;
            for (int d = tid; d < D4; d += 256) {
                const float4 xv = x4[d], kvv = k4[d], gv = g4[d];
                sx += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
                sk += kvv.x*kvv.x + kvv.y*kvv.y + kvv.z*kvv.z + kvv.w*kvv.w;
                sd += xv.x*kvv.x*gv.x + xv.y*kvv.y*gv.y + xv.z*kvv.z*gv.z + xv.w*kvv.w*gv.w;
            }
            sx = nc_wsum64(sx); sk = nc_wsum64(sk); sd = nc_wsum64(sd);
            if (lane == 0) { sm_x[wave] = sx; sm_k[wave] = sk; sm_d[wave] = sd; }
            __syncthreads();
            const float inv_x = rsqrtf((sm_x[0] + sm_x[1] + sm_x[2] + sm_x[3]) / (float) D + rms_eps);
            const float inv_k = rsqrtf((sm_k[0] + sm_k[1] + sm_k[2] + sm_k[3]) / (float) D + rms_eps);
            const float dot = (sm_d[0] + sm_d[1] + sm_d[2] + sm_d[3]) * inv_x * inv_k * inv_sqrt_d;
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            const float sgn = (dot < 0.0f) ? -1.0f : 1.0f;
            float gate = 1.0f / (1.0f + __expf(-(mag * sgn)));
            if (tau > 0.0f) gate = fminf(1.0f, fmaxf(0.0f, gate - tau));
            gate *= smask[s] * kp * alpha;
            if (gate != 0.0f) {
                for (int d = tid; d < D4; d += 256) {
                    float4 xv = x4[d]; const float4 vv = val4[d];
                    xv.x = __builtin_fmaf(vv.x, gate, xv.x);
                    xv.y = __builtin_fmaf(vv.y, gate, xv.y);
                    xv.z = __builtin_fmaf(vv.z, gate, xv.z);
                    xv.w = __builtin_fmaf(vv.w, gate, xv.w);
                    x4[d] = xv;
                }
            }
            __syncthreads();
        }
    }

    const float a0 = hc_w0[0], a1 = hc_w0[1], a2 = hc_w0[2];
    const float b0 = hc_w1 ? hc_w1[0] : 0.0f, b1 = hc_w1 ? hc_w1[1] : 0.0f, b2 = hc_w1 ? hc_w1[2] : 0.0f;
    const float4 * s0 = (const float4 *) (streams + (size_t) 0 * D);
    const float4 * s1 = (const float4 *) (streams + (size_t) 1 * D);
    const float4 * s2 = (const float4 *) (streams + (size_t) 2 * D);
    const float4 * n0 = (const float4 *) nw0;
    const float4 * n1 = hc_w1 ? (const float4 *) nw1 : nullptr;
    float4 * d0 = out0 ? (float4 *) out0 : nullptr;
    float4 * d1 = (hc_w1 && out1) ? (float4 *) out1 : nullptr;

    float4 r_v0[3], r_v1[3];
    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid + j * 256;
        if (d < D4) {
            const float4 x0 = s0[d], x1 = s1[d], x2 = s2[d];
            const float4 v0 = make_float4(a0*x0.x + a1*x1.x + a2*x2.x, a0*x0.y + a1*x1.y + a2*x2.y,
                                          a0*x0.z + a1*x1.z + a2*x2.z, a0*x0.w + a1*x1.w + a2*x2.w);
            r_v0[j] = v0;
            ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
            if (hc_w1) {
                const float4 v1 = make_float4(b0*x0.x + b1*x1.x + b2*x2.x, b0*x0.y + b1*x1.y + b2*x2.y,
                                              b0*x0.z + b1*x1.z + b2*x2.z, b0*x0.w + b1*x1.w + b2*x2.w);
                r_v1[j] = v1;
                ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
            }
        }
    }
    ss0 = nc_wsum64(ss0);
    if (hc_w1) ss1 = nc_wsum64(ss1);
    if (lane == 0) { sm_x[wave] = ss0; if (hc_w1) sm_k[wave] = ss1; }
    __syncthreads();
    const float inv0 = rsqrtf((sm_x[0] + sm_x[1] + sm_x[2] + sm_x[3]) / (float) D + rms_eps);
    const float inv1 = hc_w1 ? rsqrtf((sm_k[0] + sm_k[1] + sm_k[2] + sm_k[3]) / (float) D + rms_eps) : 0.0f;

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = tid + j * 256;
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (d < D4) {
            v0 = r_v0[j]; const float4 g0 = n0[d];
            v0.x *= inv0 * g0.x; v0.y *= inv0 * g0.y; v0.z *= inv0 * g0.z; v0.w *= inv0 * g0.w;
            if (d0) d0[d] = v0;
        }
        if (aq0) {
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, __shfl_xor(am, 1, 64));
            am = fmaxf(am, __shfl_xor(am, 2, 64));
            am = fmaxf(am, __shfl_xor(am, 4, 64));
            if (d < D4) {
                const float sc = am / 127.0f;
                const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                ((uint32_t *) aq0)[d] = nc_eng_pack4_i8(v0, id);
                if ((lane & 7) == 0) as0[d >> 3] = sc;
            }
        }
        if (hc_w1) {
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (d < D4) {
                v1 = r_v1[j]; const float4 g1 = n1[d];
                v1.x *= inv1 * g1.x; v1.y *= inv1 * g1.y; v1.z *= inv1 * g1.z; v1.w *= inv1 * g1.w;
                if (d1) d1[d] = v1;
            }
            if (aq1) {
                float am = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
                am = fmaxf(am, __shfl_xor(am, 1, 64));
                am = fmaxf(am, __shfl_xor(am, 2, 64));
                am = fmaxf(am, __shfl_xor(am, 4, 64));
                if (d < D4) {
                    const float sc = am / 127.0f;
                    const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                    ((uint32_t *) aq1)[d] = nc_eng_pack4_i8(v1, id);
                    if ((lane & 7) == 0) as1[d >> 3] = sc;
                }
            }
        }
    }
}

// ---- Host-Side Causal UTF-8 Suffix Bridge + DeepSeek-V4.1 BPE + mmap Engram Lookup ----

struct nc_ds41_bpe {
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<uint64_t, int32_t> merge_rank; // key = (id_a << 32) | id_b
    mutable std::unordered_map<std::string, std::vector<int32_t>> chunk_cache;
    std::vector<std::string> pre_re;
    bool loaded = false;

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) { out.push_back((char) cp); }
        else if (cp < 0x800) {
            out.push_back((char) (0xC0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char) (0xE0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char) (0xF0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        }
    }

    static bool parse_json_str(const std::string & s, size_t & p, std::string & out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < s.size()) {
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > s.size()) return false;
                        uint32_t cp = (uint32_t) std::strtoul(s.substr(p, 4).c_str(), nullptr, 16);
                        p += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            uint32_t lo = (uint32_t) std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                p += 6;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static void skip_ws(const std::string & s, size_t & p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }

    bool load(const std::string & path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const size_t sz = (size_t) f.tellg();
        std::string s(sz, '\0');
        f.seekg(0);
        if (!f.read(&s[0], (std::streamsize) sz)) return false;

        // DeepSeek-V4.1 exact 3 Split regexes from tokenizer.json
        pre_re = {
            "\\p{N}{1,3}",
            "[\xE4\xB8\x80-\xE9\xBE\xA5\xE3\x81\x80-\xE3\x82\x9F\xE3\x82\xA0-\xE3\x83\xBF]+",
            "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
        };

        // Parse "vocab": { ... }
        size_t vp = s.find("\"vocab\"");
        if (vp == std::string::npos) return false;
        vp = s.find('{', vp);
        if (vp == std::string::npos) return false;
        ++vp;
        vocab.reserve(131072);
        std::string key;
        while (vp < s.size()) {
            skip_ws(s, vp);
            if (vp >= s.size() || s[vp] == '}') { ++vp; break; }
            if (s[vp] == ',') { ++vp; continue; }
            if (!parse_json_str(s, vp, key)) return false;
            skip_ws(s, vp);
            if (vp >= s.size() || s[vp] != ':') return false;
            ++vp;
            skip_ws(s, vp);
            char * endp = nullptr;
            long id = std::strtol(s.c_str() + vp, &endp, 10);
            if (endp == s.c_str() + vp) return false;
            vp = (size_t) (endp - s.c_str());
            vocab.emplace(std::move(key), (int32_t) id);
        }

        // Parse "merges": [ "a b", ... ]
        size_t mp = s.find("\"merges\"", vp);
        if (mp == std::string::npos) return false;
        mp = s.find('[', mp);
        if (mp == std::string::npos) return false;
        ++mp;
        merge_rank.reserve(131072);
        int32_t rank = 0;
        std::string mstr;
        while (mp < s.size()) {
            skip_ws(s, mp);
            if (mp >= s.size() || s[mp] == ']') { ++mp; break; }
            if (s[mp] == ',') { ++mp; continue; }
            if (!parse_json_str(s, mp, mstr)) return false;
            size_t sp = mstr.find(' ');
            if (sp != std::string::npos) {
                auto ia = vocab.find(mstr.substr(0, sp));
                auto ib = vocab.find(mstr.substr(sp + 1));
                if (ia != vocab.end() && ib != vocab.end()) {
                    const uint64_t k = ((uint64_t) (uint32_t) ia->second << 32) | (uint32_t) ib->second;
                    merge_rank.emplace(k, rank);
                }
            }
            ++rank;
        }
        loaded = !vocab.empty() && !merge_rank.empty();
        return loaded;
    }

    // Fast zero-regex ASCII pre-tokenizer matching DeepSeek-V4.1's exact 3 Split regexes
    // (returns false if utf8 contains any non-ASCII byte >= 0x80, caller falls back to unicode_regex_split).
    static bool is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static bool is_ascii_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }
    static bool is_ascii_ws(unsigned char c)     { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
    static bool is_ascii_ps(unsigned char c)     { return c >= 0x21 && c <= 0x7E && !is_ascii_letter(c) && !is_ascii_digit(c); }

    static void push_byte_encoded(std::vector<std::string> & chunks, size_t & n_chunks, const std::string & s, size_t a, size_t b) {
        if (a >= b) return;
        static const std::vector<std::string> lut = []() {
            std::vector<std::string> v(256);
            for (int i = 0; i < 256; ++i) v[i] = unicode_byte_to_utf8((uint8_t) i);
            return v;
        }();
        if (n_chunks == chunks.size()) chunks.emplace_back();
        std::string & out = chunks[n_chunks++];
        out.clear();
        if (out.capacity() < (b - a) * 2) out.reserve((b - a) * 2);
        for (size_t i = a; i < b; ++i) out.append(lut[(unsigned char) s[i]]);
    }

    static bool split_ds41_ascii(const std::string & s, std::vector<std::string> & chunks, size_t & n_chunks) {
        n_chunks = 0;
        const size_t n = s.size();
        for (size_t i = 0; i < n; ++i) if ((unsigned char) s[i] >= 0x80) return false;

        // Pass 1: split on \p{N}{1,3} (digits in runs of 1..3), then apply regex 3 on each non-digit span.
        auto emit_span = [&](size_t a, size_t b) {
            size_t i = a;
            while (i < b) {
                const unsigned char c = (unsigned char) s[i];
                // Branch 1: [P/S][A-Za-z]+
                if (is_ascii_ps(c) && i + 1 < b && is_ascii_letter((unsigned char) s[i + 1])) {
                    size_t j = i + 2;
                    while (j < b && is_ascii_letter((unsigned char) s[j])) ++j;
                    push_byte_encoded(chunks, n_chunks, s, i, j);
                    i = j;
                    continue;
                }
                // Branch 2: [^\r\n L P S]?[L]+
                if (is_ascii_letter(c)) {
                    size_t j = i + 1;
                    while (j < b && is_ascii_letter((unsigned char) s[j])) ++j;
                    push_byte_encoded(chunks, n_chunks, s, i, j);
                    i = j;
                    continue;
                }
                if (c != '\r' && c != '\n' && !is_ascii_ps(c) && i + 1 < b && is_ascii_letter((unsigned char) s[i + 1])) {
                    size_t j = i + 2;
                    while (j < b && is_ascii_letter((unsigned char) s[j])) ++j;
                    push_byte_encoded(chunks, n_chunks, s, i, j);
                    i = j;
                    continue;
                }
                // Branch 3: ' '?[P/S]+[\r\n]*
                if (is_ascii_ps(c) || (c == ' ' && i + 1 < b && is_ascii_ps((unsigned char) s[i + 1]))) {
                    size_t j = (c == ' ') ? (i + 2) : (i + 1);
                    while (j < b && is_ascii_ps((unsigned char) s[j])) ++j;
                    while (j < b && (s[j] == '\r' || s[j] == '\n')) ++j;
                    push_byte_encoded(chunks, n_chunks, s, i, j);
                    i = j;
                    continue;
                }
                // Branch 4: \s*[\r\n]+
                if (is_ascii_ws(c)) {
                    size_t j = i;
                    size_t last_nl = b;
                    while (j < b && is_ascii_ws((unsigned char) s[j])) {
                        if (s[j] == '\r' || s[j] == '\n') last_nl = j + 1;
                        ++j;
                    }
                    if (last_nl != b) {
                        push_byte_encoded(chunks, n_chunks, s, i, last_nl);
                        i = last_nl;
                        continue;
                    }
                    // Branch 5: \s+(?!\S)  (if whitespace run followed by non-ws, leave 1 ws for next token)
                    if (j < b && (j - i) > 1) {
                        push_byte_encoded(chunks, n_chunks, s, i, j - 1);
                        i = j - 1;
                        continue;
                    }
                    // Branch 6: \s+
                    push_byte_encoded(chunks, n_chunks, s, i, j);
                    i = j;
                    continue;
                }
                // Fallback: single byte (shouldn't happen for ASCII)
                push_byte_encoded(chunks, n_chunks, s, i, i + 1);
                ++i;
            }
        };

        size_t pos = 0;
        while (pos < n) {
            if (is_ascii_digit((unsigned char) s[pos])) {
                size_t j = pos;
                while (j < n && (j - pos) < 3 && is_ascii_digit((unsigned char) s[j])) ++j;
                push_byte_encoded(chunks, n_chunks, s, pos, j);
                pos = j;
            } else {
                size_t j = pos;
                while (j < n && !is_ascii_digit((unsigned char) s[j])) ++j;
                emit_span(pos, j);
                pos = j;
            }
        }
        return true;
    }

    // Encode a UTF-8 string into DeepSeek-V4.1 BPE token IDs (zero-alloc when scratch vectors are reused).
    void encode(const std::string & utf8, std::vector<int32_t> & out,
                std::vector<std::string> & chunks_buf,
                std::vector<std::string> & syms, std::vector<int32_t> & ids,
                std::vector<int32_t> & tmp_ids,
                std::unordered_map<std::string, std::vector<int32_t>> * cache = nullptr) const {
        out.clear();
        if (!loaded || utf8.empty()) return;
        size_t n_chunks = 0;
        if (!split_ds41_ascii(utf8, chunks_buf, n_chunks)) {
            chunks_buf = unicode_regex_split(utf8, pre_re, /*byte_encode=*/true);
            n_chunks = chunks_buf.size();
        }
        auto * use_map = cache ? cache : &chunk_cache;
        for (size_t ci = 0; ci < n_chunks; ++ci) {
            const auto & w = chunks_buf[ci];
            if (w.empty()) continue;
            auto direct = vocab.find(w);
            if (direct != vocab.end()) {
                out.push_back(direct->second);
                continue;
            }
            if (use_map) {
                auto cit = use_map->find(w);
                if (cit != use_map->end()) {
                    out.insert(out.end(), cit->second.begin(), cit->second.end());
                    continue;
                }
            }
            syms.clear();
            ids.clear();
            for (size_t i = 0; i < w.size(); ) {
                unsigned char c = (unsigned char) w[i];
                size_t len = (c < 0x80) ? 1 : ((c < 0xE0) ? 2 : ((c < 0xF0) ? 3 : 4));
                if (i + len > w.size()) len = w.size() - i;
                std::string cp = w.substr(i, len);
                auto it = vocab.find(cp);
                if (it != vocab.end()) {
                    syms.push_back(std::move(cp));
                    ids.push_back(it->second);
                }
                i += len;
            }
            while (syms.size() >= 2) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                size_t best_i = 0;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    const uint64_t k = ((uint64_t) (uint32_t) ids[i] << 32) | (uint32_t) ids[i + 1];
                    auto it = merge_rank.find(k);
                    if (it != merge_rank.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_i = i;
                    }
                }
                if (best_rank == std::numeric_limits<int32_t>::max()) break;
                syms[best_i] += syms[best_i + 1];
                auto it = vocab.find(syms[best_i]);
                ids[best_i] = (it != vocab.end()) ? it->second : -1;
                syms.erase(syms.begin() + (ptrdiff_t) best_i + 1);
                ids.erase(ids.begin() + (ptrdiff_t) best_i + 1);
            }
            tmp_ids.clear();
            for (int32_t id : ids) if (id >= 0) tmp_ids.push_back(id);
            if (use_map && use_map->size() < 65536) {
                use_map->emplace(w, tmp_ids);
            }
            out.insert(out.end(), tmp_ids.begin(), tmp_ids.end());
        }
    }
};

struct nc_engram_host {
    bool enabled = false;
    bool prefill_only = false;
    bool shuffled = false;
    uint64_t shuffle_seed = 42;
    int window_tokens = 8;
    float alpha = 0.80f;
    float tau   = 0.05f;
    float smask[3] = { 0.0f, 0.0f, 1.0f };

    // Hash metadata (slot 0 = Layer 1)
    uint64_t mult[NC_ENG_N_GRAM] = {};
    uint32_t head_offsets[NC_ENG_N_COLS] = {};
    uint32_t head_primes[NC_ENG_N_COLS] = {};
    int64_t  pad_mapped = 2;
    uint64_t engram_ne1 = 0;
    uint64_t data_offset = 192;
    std::vector<int32_t> token_map;

    // Recipient NemoChonk vocab (tekken token_id -> raw UTF-8 bytes) + DS4.1 BPE
    std::vector<std::string> nano_pieces;
    std::vector<uint8_t>     nano_ctrl;
    nc_ds41_bpe ds_bpe;

    // Read-only mmap of DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file
    int fd = -1;
    int pidfd = -1;
    uint8_t * mmap_ptr = nullptr;
    size_t mmap_len = 0;

    // Host staging for adapter upload (freed after GPU upload)
    std::vector<uint16_t> kv_f16_host;
    std::vector<float>    gate_f32_host;

    // Causal token history for active sequence
    std::vector<int32_t> hist;

    // Exact 128-bit 4-gram host packet cache (65536 slots x ~6.5 KB = ~432 MB, lock-free seqlock for MT prefill & decode!)
    static constexpr size_t PKT_CACHE_SLOTS = 65536;
    struct alignas(64) pkt_cache_entry {
        mutable std::atomic<uint64_t> ver{0};
        uint64_t k0 = 0;
        uint64_t k1 = 0;
        uint8_t  raw[NC_ENG_TOK_BYTES];
    };
    mutable std::unique_ptr<pkt_cache_entry[]> pkt_cache;
    size_t pkt_cache_len = 0;

    inline bool pkt_cache_read(uint32_t slot, uint64_t k0, uint64_t k1, uint8_t * dst) const {
        if (!pkt_cache || pkt_cache_len != PKT_CACHE_SLOTS) return false;
        const auto & ce = pkt_cache[(size_t) slot];
        const uint64_t v1 = ce.ver.load(std::memory_order_acquire);
        if ((v1 & 1ULL) != 0ULL) return false;
        if (ce.k0 != k0 || ce.k1 != k1) return false;
        if (dst) memcpy(dst, ce.raw, NC_ENG_TOK_BYTES);
        std::atomic_thread_fence(std::memory_order_acquire);
        return ce.ver.load(std::memory_order_relaxed) == v1;
    }

    inline void pkt_cache_write(uint32_t slot, uint64_t k0, uint64_t k1, const uint8_t * src) const {
        if (!pkt_cache || pkt_cache_len != PKT_CACHE_SLOTS) return;
        auto & ce = pkt_cache[(size_t) slot];
        uint64_t v1 = ce.ver.load(std::memory_order_relaxed);
        if ((v1 & 1ULL) != 0ULL) return;
        if (!ce.ver.compare_exchange_strong(v1, v1 + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) return;
        ce.k0 = k0;
        ce.k1 = k1;
        memcpy(ce.raw, src, NC_ENG_TOK_BYTES);
        ce.ver.store(v1 + 2ULL, std::memory_order_release);
    }

    // Persistent zero-allocation worker scratch + persistent 8-worker prefill pool
    static constexpr int MAX_WORKERS = 8;
    struct worker_scratch {
        std::string utf8;
        std::vector<std::string> chunks;
        std::vector<std::string> syms;
        std::vector<int32_t> ds_ids;
        std::vector<int32_t> ids;
        std::vector<int32_t> tmp_ids;
        std::vector<int32_t> rids;
        std::vector<uint8_t> dead;
        std::vector<uint8_t> cached;
        std::vector<uint64_t> ck0, ck1;
        std::vector<uint32_t> cslot;
        std::vector<uintptr_t> pages;
        std::vector<struct iovec> iov;
        std::unordered_map<std::string, std::vector<int32_t>> bpe_cache;
        bool inited = false;

        void ensure_init() {
            if (inited) return;
            utf8.reserve(512);
            chunks.reserve(64);
            syms.reserve(64);
            ds_ids.reserve(128);
            ids.reserve(64);
            tmp_ids.reserve(64);
            pages.reserve(16384);
            iov.reserve(16384);
            bpe_cache.reserve(16384);
            inited = true;
        }
    };
    worker_scratch sc[MAX_WORKERS];
    std::vector<std::thread> workers;
    std::mutex pool_mtx;
    std::condition_variable cv_go, cv_done;
    uint64_t job_gen = 0;
    int job_p0 = 0, job_b0 = 0, job_b1 = 0, job_chunk = 0;
    bool job_skip_dec = false;
    uint8_t * job_dst_pkt = nullptr;
    int active_bg = 0;
    int done_bg = 0;
    bool stop_pool = false;

    ~nc_engram_host() { close_mmap(); }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            stop_pool = true;
            ++job_gen;
        }
        cv_go.notify_all();
        for (auto & th : workers) if (th.joinable()) th.join();
        workers.clear();
        stop_pool = false;
    }

    void close_mmap() {
        stop_workers();
        if (pidfd >= 0) { ::close(pidfd); pidfd = -1; }
        if (mmap_ptr && mmap_ptr != MAP_FAILED) { munmap(mmap_ptr, mmap_len); mmap_ptr = nullptr; }
        if (fd >= 0) { close(fd); fd = -1; }
        mmap_len = 0;
    }

    bool smask2_only() const { return smask[0] == 0.0f && smask[1] == 0.0f && smask[2] != 0.0f; }

    static bool parse_u64_field(const std::string & s, const char * key, uint64_t & out) {
        size_t p = s.find(std::string("\"") + key + "\"");
        if (p == std::string::npos) return false;
        p = s.find(':', p);
        if (p == std::string::npos) return false;
        const char * c = s.c_str() + p + 1;
        while (*c && (*c == ' ' || *c == '\t' || *c == '\n' || *c == '\r')) ++c;
        char * nxt = nullptr;
        unsigned long long v = std::strtoull(c, &nxt, 10);
        if (nxt == c) return false;
        out = (uint64_t) v;
        return true;
    }

    static bool parse_u64_array(const std::string & s, const char * key, std::vector<uint64_t> & out) {
        size_t p = s.find(std::string("\"") + key + "\"");
        if (p == std::string::npos) return false;
        p = s.find('[', p);
        if (p == std::string::npos) return false;
        size_t e = s.find(']', p);
        if (e == std::string::npos) return false;
        out.clear();
        const char * c = s.c_str() + p + 1;
        const char * end = s.c_str() + e;
        while (c < end) {
            while (c < end && (*c == ' ' || *c == '\t' || *c == '\n' || *c == '\r' || *c == ',' || *c == '"')) ++c;
            if (c >= end) break;
            char * nxt = nullptr;
            unsigned long long v = std::strtoull(c, &nxt, 10);
            if (nxt == c) break;
            out.push_back((uint64_t) v);
            c = nxt;
            if (c < end && *c == '"') ++c;
        }
        return !out.empty();
    }

    static bool read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const auto sz = f.tellg();
        if (sz <= 0) return false;
        out.resize((size_t) sz);
        f.seekg(0);
        return (bool) f.read((char *) out.data(), sz);
    }

    bool init_from_env(const qz_gguf & g) {
        const char * dir_e = getenv("QZ_NC_ENGRAM_DIR");
        if (!dir_e || !dir_e[0]) dir_e = getenv("NEMOSAND_ADAPTER_DIR");
        if (!dir_e || !dir_e[0]) return false;

        std::string dir(dir_e);
        while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
        auto parent_dir = [&](const std::string & d) -> std::string {
            size_t sl = d.rfind('/');
            return (sl == std::string::npos) ? "." : d.substr(0, sl);
        };
        const std::string pdir = parent_dir(dir);

        const char * ef = getenv("QZ_NC_ENGRAM_FILE");
        if (!ef || !ef[0]) ef = getenv("NEMOSAND_ENGRAM_FILE");
        const std::string engram_path = (ef && ef[0]) ? std::string(ef) : (pdir + "/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file");

        const char * tf = getenv("QZ_NC_ENGRAM_TOK");
        const std::string tok_path = (tf && tf[0]) ? std::string(tf) : (pdir + "/ds41_tokenizer.json");

        const std::string meta_path = dir + "/ds41_engram_meta.json";
        const std::string tmap_path = dir + "/ds41_token_map.bin";
        const std::string kv_path   = dir + "/adapter_m4mx_slot0_kv_f16.bin";
        const std::string gate_path = dir + "/adapter_m4mx_slot0_gate_f32.bin";

        if (const char * e = getenv("QZ_NC_ENGRAM_ALPHA")) alpha = (float) atof(e);
        if (const char * e = getenv("QZ_NC_ENGRAM_TAU"))   tau   = (float) atof(e);
        if (const char * e = getenv("QZ_NC_ENGRAM_SMASK")) std::sscanf(e, "%f,%f,%f", &smask[0], &smask[1], &smask[2]);
        if (const char * e = getenv("QZ_NC_ENGRAM_SHUFFLE")) shuffled = (atoi(e) != 0);
        if (const char * e = getenv("QZ_NC_ENGRAM_PREFILL_ONLY")) prefill_only = (atoi(e) != 0);
        if (const char * e = getenv("QZ_NC_ENGRAM_WINDOW")) window_tokens = std::max(1, atoi(e));

        // 1. Load metadata JSON
        std::vector<uint8_t> meta_b;
        if (!read_file_bytes(meta_path, meta_b)) {
            fprintf(stderr, "nc_engram: failed reading %s\n", meta_path.c_str());
            return false;
        }
        std::string meta_s((const char *) meta_b.data(), meta_b.size());
        std::vector<uint64_t> mult_v, off_v, prm_v;
        uint64_t pad_u = 2;
        if (!parse_u64_field(meta_s, "engram_ne1", engram_ne1) ||
            !parse_u64_field(meta_s, "engram_data_offset", data_offset) ||
            !parse_u64_array(meta_s, "layer_multipliers_u64", mult_v) ||
            !parse_u64_array(meta_s, "head_offsets", off_v) ||
            !parse_u64_array(meta_s, "head_vocab_sizes", prm_v) ||
            mult_v.size() < 4 || off_v.size() < 24 || prm_v.size() < 24) {
            fprintf(stderr, "nc_engram: invalid meta json %s\n", meta_path.c_str());
            return false;
        }
        if (parse_u64_field(meta_s, "engram_pad_mapped_id", pad_u)) pad_mapped = (int64_t) pad_u;
        for (int i = 0; i < NC_ENG_N_GRAM; ++i) mult[i] = mult_v[i];
        for (int i = 0; i < NC_ENG_N_COLS; ++i) {
            head_offsets[i] = (uint32_t) off_v[i];
            head_primes[i]  = (uint32_t) prm_v[i];
        }

        // 2. Load token_map
        std::vector<uint8_t> tmap_b;
        if (!read_file_bytes(tmap_path, tmap_b) || (tmap_b.size() % 4) != 0) {
            fprintf(stderr, "nc_engram: failed reading %s\n", tmap_path.c_str());
            return false;
        }
        token_map.resize(tmap_b.size() / 4);
        memcpy(token_map.data(), tmap_b.data(), tmap_b.size());

        // 3. Load recipient NemoChonk vocab from GGUF (byte-level tekken pieces -> raw UTF-8)
        const int64_t tk_key = g.key("tokenizer.ggml.tokens");
        const int64_t tt_key = g.key("tokenizer.ggml.token_type");
        if (tk_key < 0) {
            fprintf(stderr, "nc_engram: missing tokenizer.ggml.tokens in model GGUF\n");
            return false;
        }
        const size_t nv = gguf_get_arr_n(g.ctx, tk_key);
        nano_pieces.resize(nv);
        nano_ctrl.assign(nv, 0);
        const int32_t * ttypes = (tt_key >= 0) ? (const int32_t *) gguf_get_arr_data(g.ctx, tt_key) : nullptr;
        for (size_t id = 0; id < nv; ++id) {
            const char * piece = gguf_get_arr_str(g.ctx, tk_key, id);
            if (id < 1000 || (ttypes && ttypes[id] == 3)) {
                nano_ctrl[id] = 1;
            } else if (piece) {
                nano_pieces[id] = unicode_utf8_to_byte_decode(piece);
            }
        }

        // 4. Load DeepSeek-V4.1 BPE tokenizer
        if (!ds_bpe.load(tok_path)) {
            fprintf(stderr, "nc_engram: failed loading DS4.1 tokenizer %s\n", tok_path.c_str());
            return false;
        }

        // 5. Load Slot-0 adapter weights
        std::vector<uint8_t> kv_b, gt_b;
        const size_t exp_kv = (size_t) NC_ENG_KV_ROWS * NC_ENG_ROW_DIM * sizeof(uint16_t);
        const size_t exp_gt = (size_t) NC_ENG_N_STREAM * NC_ENG_N_EMBD * sizeof(float);
        if (!read_file_bytes(kv_path, kv_b) || kv_b.size() != exp_kv ||
            !read_file_bytes(gate_path, gt_b) || gt_b.size() != exp_gt) {
            fprintf(stderr, "nc_engram: failed reading adapter bins (%s / %s)\n", kv_path.c_str(), gate_path.c_str());
            return false;
        }
        kv_f16_host.resize(exp_kv / 2);
        memcpy(kv_f16_host.data(), kv_b.data(), exp_kv);
        gate_f32_host.resize(exp_gt / 4);
        memcpy(gate_f32_host.data(), gt_b.data(), exp_gt);

        // 6. mmap the 208.9 GB DeepSeek-V4.1 Engram Q8_0 file read-only
        fd = open(engram_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "nc_engram: cannot open %s\n", engram_path.c_str());
            return false;
        }
        struct stat st_buf = {};
        if (fstat(fd, &st_buf) != 0 || (uint64_t) st_buf.st_size < data_offset + engram_ne1 * (uint64_t) NC_ENG_ROW_BYTES) {
            fprintf(stderr, "nc_engram: %s size mismatch (%lld bytes)\n", engram_path.c_str(), (long long) st_buf.st_size);
            close_mmap();
            return false;
        }
        mmap_len = (size_t) st_buf.st_size;
        mmap_ptr = (uint8_t *) mmap(nullptr, mmap_len, PROT_READ, MAP_SHARED, fd, 0);
        if (mmap_ptr == MAP_FAILED) {
            mmap_ptr = nullptr;
            fprintf(stderr, "nc_engram: mmap failed for %s\n", engram_path.c_str());
            close_mmap();
            return false;
        }
        // Disable sequential read-ahead on random 4 KB Engram lookups (avoids 32x USB read amplification!)
        ::madvise(mmap_ptr, mmap_len, MADV_RANDOM);
#ifdef SYS_pidfd_open
        pidfd = (int) ::syscall(SYS_pidfd_open, ::getpid(), 0);
#endif
        pkt_cache.reset(new pkt_cache_entry[PKT_CACHE_SLOTS]());
        pkt_cache_len = PKT_CACHE_SLOTS;
        sc[0].ensure_init();
        enabled = true;
        fprintf(stderr, "nemochonk: NemoSand Engram ENABLED (slot0 L1 | alpha=%.2f tau=%.3f smask=%.1f,%.1f,%.1f%s%s | %.1f GB mmap)\n",
                alpha, tau, smask[0], smask[1], smask[2],
                shuffled ? " SHUFFLED" : "", prefill_only ? " PREFILL_ONLY" : "",
                (double) mmap_len / 1e9);
        return true;
    }

    // Decode GPT-2 ByteLevel-encoded GGUF piece (tekken stores raw UTF-8 or ByteLevel) -> raw UTF-8 bytes.
    static std::string unicode_utf8_to_byte_decode(const char * piece) {
        // Tekken in GGUF stores GPT-2 byte-encoded strings (Ġ = space, Ċ = newline, etc.)
        // Convert each GPT-2 byte-level codepoint back to its original byte.
        static const std::unordered_map<std::string, uint8_t> rev = []() {
            std::unordered_map<std::string, uint8_t> m;
            m.reserve(256);
            for (int b = 0; b < 256; ++b) m[unicode_byte_to_utf8((uint8_t) b)] = (uint8_t) b;
            return m;
        }();
        std::string out;
        const size_t n = std::strlen(piece);
        out.reserve(n);
        for (size_t i = 0; i < n; ) {
            unsigned char c = (unsigned char) piece[i];
            size_t len = (c < 0x80) ? 1 : ((c < 0xE0) ? 2 : ((c < 0xF0) ? 3 : 4));
            if (i + len > n) len = n - i;
            std::string cp(piece + i, len);
            auto it = rev.find(cp);
            if (it != rev.end()) out.push_back((char) it->second);
            else out.append(cp);
            i += len;
        }
        return out;
    }

    static inline int32_t shuffle_in_bucket(int32_t row_id, uint32_t offset, uint32_t prime, uint64_t seed, int col) {
        uint64_t r = (uint64_t) ((uint32_t) row_id - offset);
        uint64_t x = r + 0x9e3779b97f4a7c15ULL * (seed * 64ULL + (uint64_t) col + 1ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        return (int32_t) (offset + (uint32_t) (x % (uint64_t) prime));
    }

    void make_4gram_key(const std::vector<int32_t> & ds_ids, bool dead_cur,
                        uint64_t toks_out[NC_ENG_N_GRAM],
                        uint64_t & k0_out, uint64_t & k1_out, uint32_t & slot_out) const {
        auto cid = [&](int32_t t) -> int64_t {
            if (t < 0 || (size_t) t >= token_map.size()) return -1;
            return (int64_t) token_map[(size_t) t];
        };
        const int n_ds = (int) ds_ids.size();
        bool blocked = dead_cur || n_ds <= 0;
        int64_t c0 = blocked ? -1 : cid(ds_ids[n_ds - 1]);
        blocked = blocked || (c0 == -1);
        toks_out[0] = blocked ? (uint64_t) pad_mapped : (uint64_t) c0;
        for (int s = 1; s < NC_ENG_N_GRAM; ++s) {
            const int idx = n_ds - 1 - s;
            const int64_t c = (idx < 0) ? -1 : cid(ds_ids[idx]);
            blocked = blocked || (c == -1);
            toks_out[s] = blocked ? (uint64_t) pad_mapped : (uint64_t) c;
        }
        k0_out = ((toks_out[0] & 0xFFFFFFFFULL) | ((toks_out[1] & 0xFFFFFFFFULL) << 32)) ^ 0x9e3779b97f4a7c15ULL;
        k1_out = ((toks_out[2] & 0xFFFFFFFFULL) | ((toks_out[3] & 0xFFFFFFFFULL) << 32)) ^ 0xbf58476d1ce4e5b9ULL;
        const uint64_t roll4 = (toks_out[0] * mult[0]) ^ (toks_out[1] * mult[1]) ^
                               (toks_out[2] * mult[2]) ^ (toks_out[3] * mult[3]);
        slot_out = (uint32_t) ((roll4 ^ (roll4 >> 32)) & (PKT_CACHE_SLOTS - 1));
    }

    void hash_from_toks(const uint64_t toks[NC_ENG_N_GRAM], int32_t * out_rows) const {
        uint64_t rolling = toks[0] * mult[0];
        for (int o = 1; o < NC_ENG_N_GRAM; ++o) {
            rolling ^= toks[o] * mult[o];
            for (int h = 0; h < NC_ENG_HEADS_PER; ++h) {
                const int col = (o - 1) * NC_ENG_HEADS_PER + h;
                int32_t rid = (int32_t) (rolling % head_primes[col] + head_offsets[col]);
                if (shuffled) rid = shuffle_in_bucket(rid, head_offsets[col], head_primes[col], shuffle_seed, col);
                out_rows[col] = rid;
            }
        }
    }

    void hash_slot0(const std::vector<int32_t> & ds_ids, bool dead_cur, int32_t * out_rows) const {
        uint64_t toks[NC_ENG_N_GRAM];
        uint64_t k0 = 0, k1 = 0;
        uint32_t sl = 0;
        make_4gram_key(ds_ids, dead_cur, toks, k0, k1, sl);
        hash_from_toks(toks, out_rows);
    }

    void reset() { hist.clear(); }

    void restore_prefix(const std::vector<uint64_t> & pkeys, int n_cached) {
        hist.resize((size_t) n_cached);
        for (int i = 0; i < n_cached; ++i) hist[i] = (int32_t) (uint32_t) pkeys[i];
    }

    void batch_willneed(std::vector<uintptr_t> & pages, std::vector<struct iovec> & iov_buf) const {
        if (pages.empty()) return;
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        iov_buf.clear();
        uintptr_t run_start = pages[0];
        size_t run_len = 4096ULL;
        for (size_t i = 1; i < pages.size(); ++i) {
            if (pages[i] == run_start + run_len) {
                run_len += 4096ULL;
            } else {
                iov_buf.push_back({ (void *) run_start, run_len });
                run_start = pages[i];
                run_len = 4096ULL;
            }
        }
        iov_buf.push_back({ (void *) run_start, run_len });
#ifdef SYS_process_madvise
        if (pidfd >= 0) {
            size_t idx = 0;
            bool ok = true;
            while (idx < iov_buf.size()) {
                const size_t cnt = std::min<size_t>(1024, iov_buf.size() - idx);
                const ssize_t rc = ::syscall(SYS_process_madvise, pidfd, iov_buf.data() + idx, cnt, MADV_WILLNEED, 0u);
                if (rc < 0) { ok = false; break; }
                idx += cnt;
            }
            if (ok) return;
        }
#endif
        for (const auto & v : iov_buf) {
            ::madvise(v.iov_base, v.iov_len, MADV_WILLNEED);
        }
    }

    void work_slice(int p0, int i0, int i1, bool skip_dec, uint8_t * dst_pkt, worker_scratch & ws, bool use_pkt_cache = false) const {
        if (i0 >= i1) return;
        ws.ensure_init();
        const int n = i1 - i0;
        if ((int) ws.rids.size() < n * NC_ENG_N_COLS) ws.rids.resize((size_t) n * NC_ENG_N_COLS);
        if ((int) ws.dead.size() < n) ws.dead.resize((size_t) n);
        const bool do_cache = use_pkt_cache && (pkt_cache_len == PKT_CACHE_SLOTS);
        if (do_cache) {
            if ((int) ws.cached.size() < n) ws.cached.resize((size_t) n);
            if ((int) ws.ck0.size() < n)    ws.ck0.resize((size_t) n);
            if ((int) ws.ck1.size() < n)    ws.ck1.resize((size_t) n);
            if ((int) ws.cslot.size() < n)  ws.cslot.resize((size_t) n);
        }
        ws.pages.clear();

        const uint8_t * base = mmap_ptr + data_offset;
        const uintptr_t pmask = ~(uintptr_t) 4095ULL;

        // Phase 1: Zero-alloc BPE + exact 128-bit 4-gram packet cache lookup + 24-head hash on miss
        for (int idx = 0; idx < n; ++idx) {
            const int i = i0 + idx;
            const int pos = p0 + i;
            const int32_t tk = hist[(size_t) pos];
            const bool dead = skip_dec || tk < 0 || (size_t) tk >= nano_ctrl.size() || nano_ctrl[(size_t) tk] != 0;
            ws.dead[(size_t) idx] = dead ? 1 : 0;
            if (do_cache) ws.cached[(size_t) idx] = 0;
            *(float *)(dst_pkt + (size_t) i * NC_ENG_PKT_BYTES) = dead ? 0.0f : 1.0f;
            if (dead) continue;

            int start = std::max(0, pos - (window_tokens - 1));
            for (int k = pos; k >= start; --k) {
                const int32_t t = hist[(size_t) k];
                if (t < 0 || (size_t) t >= nano_ctrl.size() || nano_ctrl[(size_t) t] != 0) {
                    start = k + 1;
                    break;
                }
            }
            ws.utf8.clear();
            for (int k = start; k <= pos; ++k) ws.utf8.append(nano_pieces[(size_t) hist[(size_t) k]]);
            ds_bpe.encode(ws.utf8, ws.ds_ids, ws.chunks, ws.syms, ws.ids, ws.tmp_ids, &ws.bpe_cache);

            uint64_t toks[NC_ENG_N_GRAM];
            uint64_t k0 = 0, k1 = 0;
            uint32_t csl = 0;
            make_4gram_key(ws.ds_ids, false, toks, k0, k1, csl);
            if (do_cache) {
                if (pkt_cache_read(csl, k0, k1, dst_pkt + (size_t) i * NC_ENG_PKT_BYTES + NC_ENG_PKT_RAW_OFF)) {
                    ws.cached[(size_t) idx] = 1;
                    continue;
                }
                ws.ck0[(size_t) idx] = k0;
                ws.ck1[(size_t) idx] = k1;
                ws.cslot[(size_t) idx] = csl;
            }
            int32_t * r = ws.rids.data() + (size_t) idx * NC_ENG_N_COLS;
            hash_from_toks(toks, r);
            for (int c = 0; c < NC_ENG_N_COLS; ++c) {
                const int32_t rid = r[c];
                if (rid >= 0 && (uint64_t) rid < engram_ne1) {
                    const uint8_t * ptr = base + (uint64_t) rid * (uint64_t) NC_ENG_ROW_BYTES;
                    const uintptr_t pa = ((uintptr_t) ptr) & pmask;
                    const uintptr_t pe = ((uintptr_t) (ptr + NC_ENG_ROW_BYTES - 1)) & pmask;
                    ws.pages.push_back(pa);
                    if (pe != pa) ws.pages.push_back(pe);
                }
            }
        }

        // Phase 2: Sorted, deduplicated, coalesced vector MADV_WILLNEED (0 syscalls when 4-gram cache hits!)
        batch_willneed(ws.pages, ws.iov);

        // Phase 3: Zero-dequant raw Q8_0 memcpy into 16B-aligned unified pinned packet (+ populate 4-gram cache!)
        for (int idx = 0; idx < n; ++idx) {
            if (ws.dead[(size_t) idx] || (do_cache && ws.cached[(size_t) idx])) continue;
            const int i = i0 + idx;
            uint8_t * dst_tok = dst_pkt + (size_t) i * NC_ENG_PKT_BYTES + NC_ENG_PKT_RAW_OFF;
            const int32_t * r = ws.rids.data() + (size_t) idx * NC_ENG_N_COLS;
            for (int c = 0; c < NC_ENG_N_COLS; ++c) {
                const int32_t rid = r[c];
                uint8_t * dst_col = dst_tok + (size_t) c * NC_ENG_ROW_BYTES;
                if (rid >= 0 && (uint64_t) rid < engram_ne1) {
                    memcpy(dst_col, base + (uint64_t) rid * (uint64_t) NC_ENG_ROW_BYTES, NC_ENG_ROW_BYTES);
                } else {
                    memset(dst_col, 0, NC_ENG_ROW_BYTES);
                }
            }
            if (do_cache) {
                pkt_cache_write(ws.cslot[(size_t) idx], ws.ck0[(size_t) idx], ws.ck1[(size_t) idx], dst_tok);
            }
        }
    }

    // Idle-CPU Speculative Next-Token SATA MADV_WILLNEED (runs while all 4 GPUs execute Layers 1..39 in ~4.2 ms!):
    // Predicts up to 2 likely next tokens from recent 2-gram / 1-gram history suffixes and pre-warms cold SATA SSD pages
    // into Linux page cache asynchronously via AHCI NCQ (0 correctness impact on a miss, 0 SATA stall on a hit!).
    void speculate_next_willneed(int p0) {
        if (!enabled || !mmap_ptr || prefill_only || p0 < 1 || (int) hist.size() <= p0) return;
        const int32_t t_cur = hist[(size_t) p0];
        if (t_cur < 0 || (size_t) t_cur >= nano_ctrl.size() || nano_ctrl[(size_t) t_cur] != 0) return;
        const int32_t t_prev = hist[(size_t) (p0 - 1)];
        const int scan_lo = std::max(1, p0 - 4096);
        int32_t cands[2] = { -1, -1 };
        int n_cands = 0;
        for (int j = p0 - 1; j >= scan_lo && n_cands < 2; --j) {
            if (hist[(size_t) j] == t_cur && hist[(size_t) (j - 1)] == t_prev) {
                const int32_t nxt = hist[(size_t) (j + 1)];
                if (nxt >= 0 && (size_t) nxt < nano_ctrl.size() && nano_ctrl[(size_t) nxt] == 0 && nxt != cands[0]) {
                    cands[n_cands++] = nxt;
                }
            }
        }
        if (n_cands == 0) {
            for (int j = p0 - 1; j >= scan_lo; --j) {
                if (hist[(size_t) j] == t_cur) {
                    const int32_t nxt = hist[(size_t) (j + 1)];
                    if (nxt >= 0 && (size_t) nxt < nano_ctrl.size() && nano_ctrl[(size_t) nxt] == 0) {
                        cands[n_cands++] = nxt;
                        break;
                    }
                }
            }
        }
        if (n_cands == 0) return;

        auto & ws = sc[0];
        ws.ensure_init();
        ws.pages.clear();
        const uint8_t * base = mmap_ptr + data_offset;
        const uintptr_t pmask = ~(uintptr_t) 4095ULL;
        const int next_pos = p0 + 1;
        int start = std::max(0, next_pos - (window_tokens - 1));
        for (int k = p0; k >= start; --k) {
            const int32_t t = hist[(size_t) k];
            if (t < 0 || (size_t) t >= nano_ctrl.size() || nano_ctrl[(size_t) t] != 0) {
                start = k + 1;
                break;
            }
        }
        int32_t r[NC_ENG_N_COLS];
        for (int ci = 0; ci < n_cands; ++ci) {
            ws.utf8.clear();
            for (int k = start; k <= p0; ++k) ws.utf8.append(nano_pieces[(size_t) hist[(size_t) k]]);
            ws.utf8.append(nano_pieces[(size_t) cands[ci]]);
            ds_bpe.encode(ws.utf8, ws.ds_ids, ws.chunks, ws.syms, ws.ids, ws.tmp_ids, &ws.bpe_cache);
            uint64_t toks[NC_ENG_N_GRAM];
            uint64_t k0 = 0, k1 = 0;
            uint32_t csl = 0;
            make_4gram_key(ws.ds_ids, false, toks, k0, k1, csl);
            if (pkt_cache_read(csl, k0, k1, nullptr)) continue;
            hash_from_toks(toks, r);
            for (int c = 0; c < NC_ENG_N_COLS; ++c) {
                const int32_t rid = r[c];
                if (rid >= 0 && (uint64_t) rid < engram_ne1) {
                    const uint8_t * ptr = base + (uint64_t) rid * (uint64_t) NC_ENG_ROW_BYTES;
                    const uintptr_t pa = ((uintptr_t) ptr) & pmask;
                    const uintptr_t pe = ((uintptr_t) (ptr + NC_ENG_ROW_BYTES - 1)) & pmask;
                    ws.pages.push_back(pa);
                    if (pe != pa) ws.pages.push_back(pe);
                }
            }
        }
        batch_willneed(ws.pages, ws.iov);
    }

    void ensure_workers(int n_thr) {
        const int need_bg = n_thr - 1;
        if ((int) workers.size() >= need_bg) return;
        for (int t = (int) workers.size() + 1; t <= need_bg; ++t) {
            workers.emplace_back([this, t]() {
                sc[t].ensure_init();
                uint64_t seen = 0;
                while (true) {
                    int p0_l = 0, i0_l = 0, i1_l = 0;
                    bool skip_l = false, active = false;
                    uint8_t * dst_l = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(pool_mtx);
                        cv_go.wait(lk, [&]() { return job_gen != seen; });
                        seen = job_gen;
                        if (stop_pool) return;
                        if (t <= active_bg) {
                            active = true;
                            p0_l = job_p0;
                            i0_l = job_b0 + t * job_chunk;
                            i1_l = std::min(job_b1, i0_l + job_chunk);
                            skip_l = job_skip_dec;
                            dst_l = job_dst_pkt;
                        }
                    }
                    if (active) {
                        if (i0_l < i1_l) work_slice(p0_l, i0_l, i1_l, skip_l, dst_l, sc[t], /*use_pkt_cache=*/true);
                        std::unique_lock<std::mutex> lk(pool_mtx);
                        if (++done_bg == active_bg) {
                            lk.unlock();
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    void dispatch_range(int p0, int b0, int b1, bool skip_dec, uint8_t * dst_pkt, int n_thr) {
        const int len = b1 - b0;
        if (len <= 0) return;
        if (n_thr <= 1 || len < 64) {
            work_slice(p0, b0, b1, skip_dec, dst_pkt, sc[0], /*use_pkt_cache=*/true);
            return;
        }
        ensure_workers(n_thr);
        const int chunk = (len + n_thr - 1) / n_thr;
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            job_p0 = p0;
            job_b0 = b0;
            job_b1 = b1;
            job_chunk = chunk;
            job_skip_dec = skip_dec;
            job_dst_pkt = dst_pkt;
            active_bg = n_thr - 1;
            done_bg = 0;
            ++job_gen;
        }
        cv_go.notify_all();
        work_slice(p0, b0, std::min(b1, b0 + chunk), skip_dec, dst_pkt, sc[0], /*use_pkt_cache=*/true);
        {
            std::unique_lock<std::mutex> lk(pool_mtx);
            cv_done.wait(lk, [&]() { return done_bg == active_bg; });
        }
    }

    // Prepare unified Engram packets [m, 6544 B] for tokens[0..m-1] at positions p0..p0+m-1.
    void prepare_tokens(const int32_t * toks, int p0, int m,
                        uint8_t * dst_pkt,
                        const int32_t * irow = nullptr,
                        int mb0_split = 0,
                        const std::function<void()> & on_mb0_ready = {}) {
        if (!enabled || !mmap_ptr || m <= 0) return;
        if (p0 == 0) hist.clear();
        if ((int) hist.size() < p0 + m) hist.resize((size_t) (p0 + m), -1);
        for (int i = 0; i < m; ++i) {
            const bool is_img = (irow && irow[i] >= 0);
            hist[(size_t) (p0 + i)] = is_img ? -1 : toks[i];
        }

        const bool skip_dec = prefill_only && (m == 1);
        static const bool prof = (getenv("QZ_NC_ENGRAM_PROF") != nullptr && atoi(getenv("QZ_NC_ENGRAM_PROF")) != 0);
        const auto tp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int n_thr = (m >= 64) ? std::min(MAX_WORKERS, std::max(1, (int) std::thread::hardware_concurrency())) : 1;

        if (mb0_split > 0 && mb0_split < m) {
            dispatch_range(p0, 0, mb0_split, skip_dec, dst_pkt, n_thr);
            if (on_mb0_ready) on_mb0_ready();
            dispatch_range(p0, mb0_split, m, skip_dec, dst_pkt, n_thr);
        } else {
            dispatch_range(p0, 0, m, skip_dec, dst_pkt, n_thr);
            if (on_mb0_ready) on_mb0_ready();
        }

        if (prof) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            static int cnt = 0;
            if (m > 1 || (cnt++ % 32 == 0))
                fprintf(stderr, "nc_engram_prof: m=%d p0=%d thr=%d cpu=%.2f ms (%.3f ms/tok)\n", m, p0, n_thr, ms, ms / m);
        }
    }

    struct batch_eng_item {
        std::vector<int32_t> * hist;
        const int32_t * toks;
        int p0;
        int m;
        uint8_t * dst_pkt;
    };

    // Coalesced multi-stream Engram preparation: hashes ALL tokens across ALL streams first,
    // issues ONE coalesced batch_willneed (maximizing AHCI NCQ depth), then copies all packets.
    void prepare_batch(const batch_eng_item * items, int n_items) {
        if (!enabled || !mmap_ptr || n_items <= 0) return;
        int tot = 0;
        for (int k = 0; k < n_items; ++k) {
            if (items[k].m <= 0 || !items[k].hist) continue;
            auto & h = *items[k].hist;
            if (items[k].p0 == 0) h.clear();
            if ((int) h.size() < items[k].p0 + items[k].m) h.resize((size_t) (items[k].p0 + items[k].m), -1);
            for (int i = 0; i < items[k].m; ++i) h[(size_t) (items[k].p0 + i)] = items[k].toks[i];
            tot += items[k].m;
        }
        if (tot <= 0) return;

        auto & ws = sc[0];
        ws.ensure_init();
        if ((int) ws.rids.size() < tot * NC_ENG_N_COLS) ws.rids.resize((size_t) tot * NC_ENG_N_COLS);
        if ((int) ws.dead.size() < tot) ws.dead.resize((size_t) tot);
        const bool do_cache = (pkt_cache_len == PKT_CACHE_SLOTS);
        if (do_cache) {
            if ((int) ws.cached.size() < tot) ws.cached.resize((size_t) tot);
            if ((int) ws.ck0.size() < tot)    ws.ck0.resize((size_t) tot);
            if ((int) ws.ck1.size() < tot)    ws.ck1.resize((size_t) tot);
            if ((int) ws.cslot.size() < tot)  ws.cslot.resize((size_t) tot);
        }
        ws.pages.clear();

        const bool skip_dec = prefill_only;
        const uint8_t * base = mmap_ptr + data_offset;
        const uintptr_t pmask = ~(uintptr_t) 4095ULL;

        // Phase 1: Hash all tokens across all streams & collect all 4KB page addresses
        int idx = 0;
        for (int k = 0; k < n_items; ++k) {
            if (items[k].m <= 0 || !items[k].hist) continue;
            const auto & h = *items[k].hist;
            for (int i = 0; i < items[k].m; ++i, ++idx) {
                const int pos = items[k].p0 + i;
                const int32_t tk = h[(size_t) pos];
                const bool dead = skip_dec || tk < 0 || (size_t) tk >= nano_ctrl.size() || nano_ctrl[(size_t) tk] != 0;
                ws.dead[(size_t) idx] = dead ? 1 : 0;
                if (do_cache) ws.cached[(size_t) idx] = 0;
                *(float *)(items[k].dst_pkt + (size_t) i * NC_ENG_PKT_BYTES) = dead ? 0.0f : 1.0f;
                if (dead) continue;

                int start = std::max(0, pos - (window_tokens - 1));
                for (int j = pos; j >= start; --j) {
                    const int32_t t = h[(size_t) j];
                    if (t < 0 || (size_t) t >= nano_ctrl.size() || nano_ctrl[(size_t) t] != 0) {
                        start = j + 1;
                        break;
                    }
                }
                ws.utf8.clear();
                for (int j = start; j <= pos; ++j) ws.utf8.append(nano_pieces[(size_t) h[(size_t) j]]);
                ds_bpe.encode(ws.utf8, ws.ds_ids, ws.chunks, ws.syms, ws.ids, ws.tmp_ids, &ws.bpe_cache);

                uint64_t toks[NC_ENG_N_GRAM];
                uint64_t k0 = 0, k1 = 0;
                uint32_t csl = 0;
                make_4gram_key(ws.ds_ids, false, toks, k0, k1, csl);
                if (do_cache) {
                    if (pkt_cache_read(csl, k0, k1, items[k].dst_pkt + (size_t) i * NC_ENG_PKT_BYTES + NC_ENG_PKT_RAW_OFF)) {
                        ws.cached[(size_t) idx] = 1;
                        continue;
                    }
                    ws.ck0[(size_t) idx] = k0;
                    ws.ck1[(size_t) idx] = k1;
                    ws.cslot[(size_t) idx] = csl;
                }
                int32_t * r = ws.rids.data() + (size_t) idx * NC_ENG_N_COLS;
                hash_from_toks(toks, r);
                for (int c = 0; c < NC_ENG_N_COLS; ++c) {
                    const int32_t rid = r[c];
                    if (rid >= 0 && (uint64_t) rid < engram_ne1) {
                        const uint8_t * ptr = base + (uint64_t) rid * (uint64_t) NC_ENG_ROW_BYTES;
                        const uintptr_t pa = ((uintptr_t) ptr) & pmask;
                        const uintptr_t pe = ((uintptr_t) (ptr + NC_ENG_ROW_BYTES - 1)) & pmask;
                        ws.pages.push_back(pa);
                        if (pe != pa) ws.pages.push_back(pe);
                    }
                }
            }
        }

        // Phase 2: ONE coalesced MADV_WILLNEED across all streams & tokens
        batch_willneed(ws.pages, ws.iov);

        // Phase 3: Copy all missed raw Q8_0 packets + populate 4-gram cache
        idx = 0;
        for (int k = 0; k < n_items; ++k) {
            if (items[k].m <= 0 || !items[k].hist) continue;
            for (int i = 0; i < items[k].m; ++i, ++idx) {
                if (ws.dead[(size_t) idx] || (do_cache && ws.cached[(size_t) idx])) continue;
                uint8_t * dst_tok = items[k].dst_pkt + (size_t) i * NC_ENG_PKT_BYTES + NC_ENG_PKT_RAW_OFF;
                const int32_t * r = ws.rids.data() + (size_t) idx * NC_ENG_N_COLS;
                for (int c = 0; c < NC_ENG_N_COLS; ++c) {
                    const int32_t rid = r[c];
                    uint8_t * dst_col = dst_tok + (size_t) c * NC_ENG_ROW_BYTES;
                    if (rid >= 0 && (uint64_t) rid < engram_ne1) {
                        memcpy(dst_col, base + (uint64_t) rid * (uint64_t) NC_ENG_ROW_BYTES, NC_ENG_ROW_BYTES);
                    } else {
                        memset(dst_col, 0, NC_ENG_ROW_BYTES);
                    }
                }
                if (do_cache) {
                    pkt_cache_write(ws.cslot[(size_t) idx], ws.ck0[(size_t) idx], ws.ck1[(size_t) idx], dst_tok);
                }
            }
        }
    }

    // Coalesced speculative next-token SATA MADV_WILLNEED across all active batch streams
    void speculate_next_willneed_batch(const std::vector<int32_t> * const * hists, const int32_t * p0s, int n_streams) {
        if (!enabled || !mmap_ptr || prefill_only || n_streams <= 0) return;
        auto & ws = sc[0];
        ws.ensure_init();
        ws.pages.clear();
        const uint8_t * base = mmap_ptr + data_offset;
        const uintptr_t pmask = ~(uintptr_t) 4095ULL;
        int32_t r[NC_ENG_N_COLS];
        for (int s = 0; s < n_streams; ++s) {
            if (!hists[s]) continue;
            const auto & h = *hists[s];
            const int p0 = p0s[s];
            if (p0 < 1 || (int) h.size() <= p0) continue;
            const int32_t t_cur = h[(size_t) p0];
            if (t_cur < 0 || (size_t) t_cur >= nano_ctrl.size() || nano_ctrl[(size_t) t_cur] != 0) continue;
            const int32_t t_prev = h[(size_t) (p0 - 1)];
            const int scan_lo = std::max(1, p0 - 4096);
            int32_t cands[2] = { -1, -1 };
            int n_cands = 0;
            for (int j = p0 - 1; j >= scan_lo && n_cands < 2; --j) {
                if (h[(size_t) j] == t_cur && h[(size_t) (j - 1)] == t_prev) {
                    const int32_t nxt = h[(size_t) (j + 1)];
                    if (nxt >= 0 && (size_t) nxt < nano_ctrl.size() && nano_ctrl[(size_t) nxt] == 0 && nxt != cands[0]) {
                        cands[n_cands++] = nxt;
                    }
                }
            }
            if (n_cands == 0) {
                for (int j = p0 - 1; j >= scan_lo; --j) {
                    if (h[(size_t) j] == t_cur) {
                        const int32_t nxt = h[(size_t) (j + 1)];
                        if (nxt >= 0 && (size_t) nxt < nano_ctrl.size() && nano_ctrl[(size_t) nxt] == 0) {
                            cands[n_cands++] = nxt;
                            break;
                        }
                    }
                }
            }
            if (n_cands == 0) continue;
            const int next_pos = p0 + 1;
            int start = std::max(0, next_pos - (window_tokens - 1));
            for (int k = p0; k >= start; --k) {
                const int32_t t = h[(size_t) k];
                if (t < 0 || (size_t) t >= nano_ctrl.size() || nano_ctrl[(size_t) t] != 0) {
                    start = k + 1;
                    break;
                }
            }
            for (int ci = 0; ci < n_cands; ++ci) {
                ws.utf8.clear();
                for (int k = start; k <= p0; ++k) ws.utf8.append(nano_pieces[(size_t) h[(size_t) k]]);
                ws.utf8.append(nano_pieces[(size_t) cands[ci]]);
                ds_bpe.encode(ws.utf8, ws.ds_ids, ws.chunks, ws.syms, ws.ids, ws.tmp_ids, &ws.bpe_cache);
                uint64_t toks[NC_ENG_N_GRAM];
                uint64_t k0 = 0, k1 = 0;
                uint32_t csl = 0;
                make_4gram_key(ws.ds_ids, false, toks, k0, k1, csl);
                if (pkt_cache_read(csl, k0, k1, nullptr)) continue;
                hash_from_toks(toks, r);
                for (int c = 0; c < NC_ENG_N_COLS; ++c) {
                    const int32_t rid = r[c];
                    if (rid >= 0 && (uint64_t) rid < engram_ne1) {
                        const uint8_t * ptr = base + (uint64_t) rid * (uint64_t) NC_ENG_ROW_BYTES;
                        const uintptr_t pa = ((uintptr_t) ptr) & pmask;
                        const uintptr_t pe = ((uintptr_t) (ptr + NC_ENG_ROW_BYTES - 1)) & pmask;
                        ws.pages.push_back(pa);
                        if (pe != pa) ws.pages.push_back(pe);
                    }
                }
            }
        }
        batch_willneed(ws.pages, ws.iov);
    }
};

} // namespace nc
