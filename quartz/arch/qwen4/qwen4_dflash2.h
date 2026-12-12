// Fast TP2 Qwen4 DFlash2 drafter for gfx906 (2x MI50).
// Multi-row Q8_0 GEMVs with LDS activation staging, split-K GQA sliding-window
// FlashAttention reading directly from each card's FP16 ring buffer, fused
// norm/conv/swiglu/quant epilogues, on-device top-16 + conditional selector,
// and optional per-card HIP graph capture with monotonic peer flags.
#pragma once

#include "core/graph.h"
#include "core/link.h"
#include "kernels/dev.h"
#include "loader.h"
#include "qwen4_dflash2_kv_ring.h"
#include "qwen4_dflash2_taps.h"

#include <algorithm>
#include <array>
#include <deque>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace q40 {

inline constexpr int DFF_T     = 8;          // anchor + 7 mask rows
inline constexpr int DFF_P     = 7;          // proposal rows (1..7)
inline constexpr int DFF_D     = 2048;       // hidden dim
inline constexpr int DFF_FF    = 6144;       // full FFN dim
inline constexpr int DFF_FFL   = 3072;       // per-card FFN dim (TP2)
inline constexpr int DFF_HQL   = 8;          // per-card Q heads (TP2)
inline constexpr int DFF_HD    = 128;        // head dim
inline constexpr int DFF_DYN   = 512;        // 2 sides * 2 taps * 128 groups
inline constexpr int DFF_L     = 5;          // draft layers
inline constexpr int DFF_WIN   = 2048;       // sliding window
inline constexpr int DFF_RANK  = 256;        // selector rank
inline constexpr int DFF_TOP   = 32;         // selector top-k (covers top_k=20+ for lossless sampling; greedy uses top-16)
inline constexpr int DFF_V     = 248320;     // full vocab
inline constexpr int DFF_VL    = 124160;     // per-card vocab (TP2)
inline constexpr int DFF_NSPL  = 30;         // max attention K-splits (30 x 2 head-groups = 60 blocks on 60 CUs)
inline constexpr int DFF_XSITES = 2 * DFF_L + 1; // 2 all-reduces/layer + 1 top-16 push
inline constexpr long long DFF_XSPIN = 2000000000ll;

struct df_samp_cfg {
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    int min_keep = 0;
    int n_order = 0;
    int order[8] = {};
    float u[DFF_P] = {};
    float q_temp_scale = 1.0f;   // draft temperature calibration multiplier (T_q = q_temp_scale * temp)
    int q_unfiltered = 0;        // 1 = full softmax over all DFF_TOP candidates (no top_p/min_p cut on draft)
    int keyed = 0;               // 1 = keyed Gumbel-max pick on-device (matches core/sampler.h qz_keyed_gumbel)
    uint32_t seed = 0;
};

struct df_draft_dist {
    int n[DFF_P] = {};
    float picked_q[DFF_P] = {};
    int ids[DFF_P * DFF_TOP] = {};
    float q[DFF_P * DFF_TOP] = {};
};

// Per-round device metadata copied once per round (H2D) so graph replay needs no arg updates.
struct df_round_meta {
    int anchor;
    int abs_pos;       // absolute position of anchor (n_context)
    int lo;            // max(0, abs_pos - 2047): earliest visible context pos for row 0
    int n_scan;        // abs_pos - lo: number of context keys to scan
    int nspl;          // active split count (1..DFF_NSPL)
    int cks;           // keys per split
    unsigned tok;      // monotonic peer exchange token
    int sampled;       // 0 = greedy argmax, 1 = sampled with chain below
    df_samp_cfg smp;
};

// The batched proposal (propose_streams): stream z = blockIdx.z (or an interleaved block
// index) works on its own buffers at z times these strides, its own meta and ring; z = 0
// is the solo proposal, unchanged.
inline constexpr int DFF_NSB   = 8;                    // most streams in one batched proposal
inline constexpr size_t DFF_SX = (size_t)DFF_T * DFF_D;           // x, norm, part, peer_part
inline constexpr size_t DFF_SC = (size_t)DFF_T * DFF_DYN;         // coeff
inline constexpr size_t DFF_SQ = (size_t)DFF_T * DFF_HQL * DFF_HD; // q
inline constexpr size_t DFF_SK = (size_t)DFF_T * DFF_HD;          // k, v
inline constexpr size_t DFF_SG = (size_t)DFF_T * DFF_FFL;         // gate, up, aq (bytes)
inline constexpr size_t DFF_SS = DFF_SG / 32;                     // as
inline constexpr size_t DFF_SR = (size_t)DFF_T * (DFF_HD / 2);    // rope_cs

// Monotonic peer flag helpers (safe inside captured HIP graphs, works for P2P and host mailboxes).
__device__ __forceinline__ void dff_xsig_set(unsigned * peer_flag, unsigned tok) {
    __threadfence_system();
    __hip_atomic_store(peer_flag, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void dff_xwait(const unsigned * flag, unsigned tok, int * xerr) {
    const long long t0 = clock64();
    for (;;) {
        const unsigned v = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int)(v - tok) >= 0) return;
        __builtin_amdgcn_s_sleep(1);
        if (clock64() - t0 > DFF_XSPIN) { if (xerr) *xerr = 1; return; }
    }
}

// Fused coalesced 16B (float4) FP32 P2P copy + peer flag signal in ONE kernel launch!
// 1 block of 512 threads copies 64 KB (4096 float4s = 8 float4s/thread, unrolled for full
// PCIe bandwidth), then thread 0 issues __threadfence_system() + release store on peer_flag.
__global__ void __launch_bounds__(512) dff_pcopy4_xflag(
        float4 * __restrict__ dst, const float4 * __restrict__ src, int n4,
        unsigned * __restrict__ peer_flag, const df_round_meta * __restrict__ meta) {
    { const int z = blockIdx.z; dst += z * (DFF_SX / 4); src += z * (DFF_SX / 4); peer_flag += z; meta += z; }
    const int tid = threadIdx.x;
    #pragma unroll
    for (int i = tid; i < n4; i += 512) dst[i] = src[i];
    __syncthreads();
    if (tid == 0) dff_xsig_set(peer_flag, meta->tok);
}

// Q8_0 quantization of 1 value per thread within a 32-lane half-wave (exact match to df_block_quant).
__device__ __forceinline__ void dff_quant32_lane(float v, unsigned char * codes, float * scales, size_t idx) {
    const float amax = qz_amax32(fabsf(v));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    codes[idx] = (unsigned char)(int)nearbyintf(v * inv);
    if ((threadIdx.x & 31) == 0) scales[idx >> 5] = qz_q8_scale(amax / 127.f);
}

// =========================================================================
// 1. Fused Embed + Layer-0 Attn RMSNorm + Q8 Quantize
//    Grid: DFF_T (8) blocks of 256 threads (each thread handles 8 elements).
//    Writes: x[8][2048], norm[8][2048], aq[8][2048], as[8][64].
// =========================================================================
__global__ void __launch_bounds__(256) dff_embed_norm_quant(
        const char * __restrict__ emb_v, const __half * __restrict__ emb_s,
        const df_round_meta * __restrict__ meta, int mask_id,
        const float * __restrict__ nw, float eps,
        float * __restrict__ x_out, float * __restrict__ norm_out,
        unsigned char * __restrict__ aq, float * __restrict__ as) {
    { const int z = blockIdx.z; meta += z; x_out += z * DFF_SX; norm_out += z * DFF_SX; aq += z * DFF_SG; as += z * DFF_SS; }
    __shared__ double waves[4];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int tok = row == 0 ? meta->anchor : mask_id;
    const signed char * c = reinterpret_cast<const signed char *>(emb_v) + (size_t)tok * DFF_D;
    const __half * s = emb_s + (size_t)tok * (DFF_D / 32);
    float * xr = x_out + (size_t)row * DFF_D;
    float * nr = norm_out + (size_t)row * DFF_D;
    unsigned char * qr = aq + (size_t)row * DFF_D;
    float * sr = as + (size_t)row * (DFF_D / 32);

    float vals[8];
    double sum = 0.0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float v = __half2float(s[d >> 5]) * (float)c[d];
        vals[i] = v;
        xr[d] = v;
        sum += (double)__fmul_rn(v, v);
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
    if ((tid & 63) == 0) waves[tid >> 6] = sum;
    __syncthreads();
    const float mean = (float)((waves[0] + waves[1] + waves[2] + waves[3]) / (double)DFF_D);
    const float inv = 1.f / sqrtf(mean + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float y = vals[i] * inv * nw[d];
        nr[d] = y;
        dff_quant32_lane(y, qr, sr, (size_t)d);
    }
}

// Vectorized Q8_0 quantization of 4 contiguous floats per thread (8 lanes = 32 elements = 1 Q8_0 block).
// Writes 1 packed uint32 (4 int8 codes) per thread and 1 FP32 scale per 8 threads (matches df_block_quant!).
__device__ __forceinline__ void dff_quant32_f4(
        float x0, float x1, float x2, float x3,
        unsigned int * codes4, float * scales, size_t idx4) {
    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    am = fmaxf(am, qz_dpp<0xB1>(am));
    am = fmaxf(am, qz_dpp<0x4E>(am));
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    const unsigned int c0 = (unsigned int)(int)nearbyintf(x0 * inv) & 0xffu;
    const unsigned int c1 = (unsigned int)(int)nearbyintf(x1 * inv) & 0xffu;
    const unsigned int c2 = (unsigned int)(int)nearbyintf(x2 * inv) & 0xffu;
    const unsigned int c3 = (unsigned int)(int)nearbyintf(x3 * inv) & 0xffu;
    codes4[idx4] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    if ((threadIdx.x & 7) == 0) scales[idx4 >> 3] = qz_q8_scale(am / 127.f);
}

// =========================================================================
// 2. Fused Conv-In (side 0) + Vectorized float4 Q8 Quantize
//    Grid: DFF_T (8) blocks of 256 threads (2 float4s = 8 contiguous elems/thread).
// =========================================================================
__global__ void __launch_bounds__(256) dff_conv_in_quant(
        const float * __restrict__ norm, const float * __restrict__ dyn,
        const float * __restrict__ base,
        unsigned char * __restrict__ aq, float * __restrict__ as) {
    { const int z = blockIdx.z; norm += z * DFF_SX; dyn += z * DFF_SC; aq += z * DFF_SG; as += z * DFF_SS; }
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * drow = dyn + (size_t)row * DFF_DYN;  // side 0
    const float4 * cur4  = reinterpret_cast<const float4 *>(norm + (size_t)row * DFF_D);
    const float4 * prev4 = row > 0 ? reinterpret_cast<const float4 *>(norm + (size_t)(row - 1) * DFF_D) : nullptr;
    const float4 * b0_4  = reinterpret_cast<const float4 *>(base);
    const float4 * b1_4  = reinterpret_cast<const float4 *>(base + DFF_D);
    unsigned int * qr4   = reinterpret_cast<unsigned int *>(aq + (size_t)row * DFF_D);
    float * sr           = as + (size_t)row * (DFF_D / 32);

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx4 = tid + i * 256;          // 0..511 (each is 4 contiguous floats, same 16-elem group!)
        const int g = idx4 >> 2;                 // d >> 4 = (idx4 * 4) >> 4 = idx4 >> 2
        const float d0 = drow[g];
        const float4 b0 = b0_4[idx4];
        const float4 c0 = cur4[idx4];
        float a0 = (b0.x + d0) * c0.x;
        float a1 = (b0.y + d0) * c0.y;
        float a2 = (b0.z + d0) * c0.z;
        float a3 = (b0.w + d0) * c0.w;
        if (row > 0) {
            const float d1 = drow[128 + g];
            const float4 b1 = b1_4[idx4];
            const float4 p0 = prev4[idx4];
            a0 += (b1.x + d1) * p0.x;
            a1 += (b1.y + d1) * p0.y;
            a2 += (b1.z + d1) * p0.z;
            a3 += (b1.w + d1) * p0.w;
        }
        dff_quant32_f4(a0, a1, a2, a3, qr4, sr, (size_t)idx4);
    }
}

// =========================================================================
// 3. Coalesced 16B/lane Persistent Multi-Row Q8_0 GEMV (gfx906)
//    Even lane 2k loads lo-16B of Q8 block k, odd lane 2k+1 loads hi-16B:
//    100% contiguous 16B/lane buffer_load_dwordx4 (1024B = 16 full 64B lines
//    per load at LG=64!), HALF the weight VGPRs, HALF the LDS reads, 1-cycle
//    DPP 0xB1 int32 half-dot combine, persistent grid (stages LDS ONCE!).
// =========================================================================
struct dff_seg {
    const char * w;
    const __half * ws;
    float * y;
    int N;
    int b0; // starting wave-group index
};

struct dff_segs {
    dff_seg s[3];
    int n;
};

// Reduce-scatter butterfly over EVEN lanes of a wave64 (O = 32, 16, 8, 4, 2; skips O = 1
// because coal16 already combined lo+hi 16B halves via DPP 0xB1 into identical even/odd pairs).
// Value k in 0..NV-1 lands in lanes where ((lane >> (6 - log2(NV))) & (NV - 1)) == k.
template <int O> __device__ __forceinline__ float dff_vxor(float x) {
    if constexpr (O == 32) return __shfl_xor(x, 32, 64);
    else if constexpr (O == 16) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x1F | (16 << 10)));
    else if constexpr (O == 8)  return qz_dpp<0x128>(x);
    else if constexpr (O == 4)  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x1F | (4 << 10)));
    else return qz_dpp<0x4E>(x);
}
template <int N, int O, int n> __device__ __forceinline__ void dff_tsum_even_r(float (&v)[N], int lane) {
    if constexpr (n > 1) {
        const bool hi = (lane & O) != 0;
        #pragma unroll
        for (int j = 0; j < n / 2; ++j) {
            const float keep = hi ? v[j + n / 2] : v[j];
            const float send = hi ? v[j] : v[j + n / 2];
            v[j] = keep + dff_vxor<O>(send);
        }
    } else {
        v[0] += dff_vxor<O>(v[0]);
    }
    if constexpr (O > 2) dff_tsum_even_r<N, O / 2, (n > 1 ? n / 2 : 1)>(v, lane);
}
template <int NV> __device__ __forceinline__ float dff_tsum_even(float (&v)[NV], int lane) {
    static_assert((NV & (NV - 1)) == 0 && NV <= 32, "NV must be power of two <= 32");
    dff_tsum_even_r<NV, 32, NV>(v, lane);
    return v[0];
}

// and native 1-cycle v_add_u32_dpp quad_perm:[1,0,3,2] with ZERO s_nop!
// Keeps VGPRs <= 64 -> 16 waves/CU (4 waves/SIMD) with ZERO spills and ZERO LDS stalls!
template <int STRIDE_B>
__device__ __forceinline__ void dff_isa_dot8x2(
        const qz_v4u & w0, const qz_v4u & w1, float sw0, float sw1,
        unsigned int lds_a, unsigned int lds_s,
        float (&acc)[8][2], bool first) {
    uint4 s03, s47;
    uint4 a0, a1;
    asm volatile(
        "ds_read_b128 %0, %4 offset:0\n\t"
        "ds_read_b128 %1, %4 offset:16\n\t"
        "ds_read_b128 %2, %5 offset:0\n\t"
        "ds_read_b128 %3, %5 offset:%6\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        : "=&v"(s03), "=&v"(s47), "=&v"(a0), "=&v"(a1)
        : "v"(lds_s), "v"(lds_a), "n"(STRIDE_B)
        : "memory");
    const float * sp0 = reinterpret_cast<const float *>(&s03);
    const float * sp4 = reinterpret_cast<const float *>(&s47);
    const float sa[8] = {sp0[0], sp0[1], sp0[2], sp0[3], sp4[0], sp4[1], sp4[2], sp4[3]};

    auto step_t = [&](int t, const uint4 & av) {
        const float sat = sa[t];
        const float sc0 = sw0 * sat;
        const float sc1 = sw1 * sat;
        int d0, d1;
        asm volatile(
            "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
            "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
            "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
            "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
            "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            "s_nop 1\n\t"
            "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(d0), "=&v"(d1)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(av.x), "v"(av.y), "v"(av.z), "v"(av.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        if (first) {
            acc[t][0] = (float)d0 * sc0;
            acc[t][1] = (float)d1 * sc1;
        } else {
            acc[t][0] = __builtin_fmaf((float)d0, sc0, acc[t][0]);
            acc[t][1] = __builtin_fmaf((float)d1, sc1, acc[t][1]);
        }
    };

    step_t(0, a0);
    asm volatile("ds_read_b128 %0, %1 offset:%2\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a), "n"(2 * STRIDE_B) : "memory");
    step_t(1, a1);
    asm volatile("ds_read_b128 %0, %1 offset:%2\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a), "n"(3 * STRIDE_B) : "memory");
    step_t(2, a0);
    asm volatile("ds_read_b128 %0, %1 offset:%2\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a), "n"(4 * STRIDE_B) : "memory");
    step_t(3, a1);
    asm volatile("ds_read_b128 %0, %1 offset:%2\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a), "n"(5 * STRIDE_B) : "memory");
    step_t(4, a0);
    asm volatile("ds_read_b128 %0, %1 offset:%2\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a), "n"(6 * STRIDE_B) : "memory");
    step_t(5, a1);
    asm volatile("ds_read_b128 %0, %1 offset:%2\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a), "n"(7 * STRIDE_B) : "memory");
    step_t(6, a0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    step_t(7, a1);
}

// High-occupancy gfx906 ISA multi-row Q8_0 GEMV for T=8, S=2!
// Uses dff_isa_dot8x2 (<=64 VGPRs -> up to 16 waves/CU = 4 waves/SIMD, 0 spills!).
template <int NW, int NU, int CACHE = 0, int MIN_W = 2, bool DB = false>
__global__ void __launch_bounds__(64 * NW, MIN_W) dff_gemv_isa8x2(
        const unsigned char * __restrict__ a_vals, const float * __restrict__ a_scal,
        int K, dff_segs G, int ngr, int NS = 1) {
    constexpr int NC = (2 * NU) / 64;
    // streams interleaved in the block order (z = blockIdx.x % NS): the blocks of one weight
    // tile run together and share its reads in L2
    const int z = (int)blockIdx.x % NS, bx = (int)blockIdx.x / NS;
    a_vals += (size_t)z * DFF_SG;   // the activations' stride, whatever K
    a_scal += (size_t)z * DFF_SS;
    constexpr int STRIDE_B = 2 * NU * 16; // bytes between consecutive T rows in lsa

    __shared__ uint4 lsa[DFF_T * 2 * NU];
    __shared__ float lsf[NU * DFF_T];

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    const uint4 * av4 = reinterpret_cast<const uint4 *>(a_vals);
    for (int i = tid; i < DFF_T * 2 * NU; i += 64 * NW) lsa[i] = av4[i];
    for (int i = tid; i < DFF_T * NU; i += 64 * NW) {
        const int t = i / NU, u = i % NU;
        lsf[u * DFF_T + t] = a_scal[(size_t)t * NU + u];
    }
    __syncthreads();

    const unsigned lds_a_base = (unsigned)(size_t)&lsa[lane];
    const unsigned lds_s_base = (unsigned)(size_t)&lsf[(lane >> 1) * DFF_T];

    const int stride_w = ((int)gridDim.x / NS) * NW;
    for (int gw = __builtin_amdgcn_readfirstlane(bx * NW + wave); gw < ngr; gw += stride_w) {
        int seg = 0;
        #pragma unroll
        for (int j = 1; j < 3; ++j) if (j < G.n && gw >= G.s[j].b0) seg = j;
        const char * w_vals = G.s[seg].w;
        const __half * w_scal = G.s[seg].ws;
        const int N = G.s[seg].N;
        float * y = G.s[seg].y + (size_t)z * DFF_T * N;
        const int r0 = (gw - G.s[seg].b0) * 2;

        const __amdgpu_buffer_rsrc_t rw = __builtin_amdgcn_make_buffer_rsrc(
            (void *)w_vals, (short)0, (int64_t)N * K, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *)w_scal, (short)0, (int64_t)N * NU * 2, 0x00027000);

        const int rr0 = min(r0, N - 1);
        const int rr1 = min(r0 + 1, N - 1);
        const unsigned wo0 = (unsigned)rr0 * (unsigned)K;
        const unsigned wo1 = (unsigned)rr1 * (unsigned)K;
        const unsigned so0 = (unsigned)rr0 * (unsigned)(NU * 2);
        const unsigned so1 = (unsigned)rr1 * (unsigned)(NU * 2);

        struct WB { qz_v4u w0, w1; unsigned short sh0, sh1; };
        auto ld = [&](int c_idx, WB & b) {
            const int hl = c_idx * 64 + lane;
            const int u = hl >> 1;
            b.w0  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, wo0 + (unsigned)(hl * 16), 0, CACHE));
            b.w1  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, wo1 + (unsigned)(hl * 16), 0, CACHE));
            b.sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + (unsigned)(u * 2), 0, 0);
            b.sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + (unsigned)(u * 2), 0, 0);
        };

        float acc[8][2];
        if constexpr (DB && NC > 1) {
            WB cur, nxt;
            ld(0, cur);
            #pragma unroll
            for (int c_idx = 0; c_idx < NC; ++c_idx) {
                if (c_idx + 1 < NC) ld(c_idx + 1, nxt);
                dff_isa_dot8x2<STRIDE_B>(
                    cur.w0, cur.w1, __half2float(__ushort_as_half(cur.sh0)),
                    __half2float(__ushort_as_half(cur.sh1)),
                    lds_a_base + (unsigned)(c_idx * 1024),
                    lds_s_base + (unsigned)(c_idx * 32 * DFF_T * 4),
                    acc, c_idx == 0);
                if (c_idx + 1 < NC) cur = nxt;
            }
        } else {
            #pragma unroll
            for (int c_idx = 0; c_idx < NC; ++c_idx) {
                WB cur;
                ld(c_idx, cur);
                dff_isa_dot8x2<STRIDE_B>(
                    cur.w0, cur.w1, __half2float(__ushort_as_half(cur.sh0)),
                    __half2float(__ushort_as_half(cur.sh1)),
                    lds_a_base + (unsigned)(c_idx * 1024),
                    lds_s_base + (unsigned)(c_idx * 32 * DFF_T * 4),
                    acc, c_idx == 0);
            }
        }

        float fv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) fv[i] = acc[i >> 1][i & 1];
        const float val = dff_tsum_even<16>(fv, lane);
        if ((lane & 3) == 0) {
            const int k = lane >> 2;
            const int vt = k >> 1, vs = k & 1;
            if (r0 + vs < N) y[(size_t)vt * N + r0 + vs] = val;
        }
    }
}

// Multi-stream (NS >= 2) layer GEMV: ZB streams share each weight load, paired in even/odd
// lanes (dff_isa_dot8x2_pair) to halve v_cvt, v_mul, v_fma, scale reads, and dff_tsum_even.
// Exact same per-row dot + fma + reduction order as dff_gemv_isa8x2; solo kernel untouched.
template <int STRIDE_B, bool HAS_LSF>
__device__ __forceinline__ void dff_isa_dot8x2_pair(
        const qz_v4u & w0, const qz_v4u & w1, float sw0, float sw1,
        unsigned int lds_a0, unsigned int lds_a1,
        unsigned int lds_s_lo, const float * __restrict__ as_g, int nu,
        bool odd_lane, float (&acc)[8][2], bool first) {
    uint4 s4, a0, a1;
    if constexpr (HAS_LSF) {
        asm volatile(
            "ds_read_b128 %0, %3 offset:0\n\t"
            "ds_read_b128 %1, %4 offset:0\n\t"
            "ds_read_b128 %2, %5 offset:0\n\t"
            "s_waitcnt lgkmcnt(1)\n\t"
            : "=&v"(s4), "=&v"(a0), "=&v"(a1)
            : "v"(lds_s_lo), "v"(lds_a0), "v"(lds_a1)
            : "memory");
    } else {
        asm volatile(
            "ds_read_b128 %0, %2 offset:0\n\t"
            "ds_read_b128 %1, %3 offset:0\n\t"
            "s_waitcnt lgkmcnt(1)\n\t"
            : "=&v"(a0), "=&v"(a1)
            : "v"(lds_a0), "v"(lds_a1)
            : "memory");
    }

    auto step_t = [&, lds_a0, lds_a1, lds_s_lo](auto T_c, auto NEXT_OFF_c, auto LOAD_S_HI_c, float sat) {
        constexpr int T = decltype(T_c)::value;
        constexpr int NEXT_OFF = decltype(NEXT_OFF_c)::value;
        constexpr bool LOAD_S_HI = decltype(LOAD_S_HI_c)::value;
        int d0_0, d1_0, d0_1, d1_1;
        float sc0, sc1;
        asm volatile(
            "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
            "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
            "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
            "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
            "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            : "=&v"(d0_0), "=&v"(d1_0)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(a0.x), "v"(a0.y), "v"(a0.z), "v"(a0.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        if constexpr (NEXT_OFF > 0) {
            asm volatile(
                "ds_read_b128 %0, %1 offset:%2\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                : "=&v"(a0) : "v"(lds_a0), "n"(NEXT_OFF) : "memory");
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
        asm volatile(
            "v_dot4_i32_i8 %0, %6, %10, 0\n\t"
            "v_dot4_i32_i8 %1, %14, %10, 0\n\t"
            "v_dot4_i32_i8 %0, %7, %11, %0\n\t"
            "v_dot4_i32_i8 %1, %15, %11, %1\n\t"
            "v_dot4_i32_i8 %0, %8, %12, %0\n\t"
            "v_dot4_i32_i8 %1, %16, %12, %1\n\t"
            "v_dot4_i32_i8 %0, %9, %13, %0\n\t"
            "v_dot4_i32_i8 %1, %17, %13, %1\n\t"
            "v_add_u32_dpp %4, %4, %4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %5, %5, %5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_mul_f32 %2, %18, %20\n\t"
            "v_mul_f32 %3, %19, %20\n\t"
            "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(d0_1), "=&v"(d1_1), "=&v"(sc0), "=&v"(sc1),
              "+v"(d0_0), "+v"(d1_0)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(a1.x), "v"(a1.y), "v"(a1.z), "v"(a1.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w),
              "v"(sw0), "v"(sw1), "v"(sat));
        const int d0 = odd_lane ? d0_1 : d0_0;
        const int d1 = odd_lane ? d1_1 : d1_0;
        if (first) {
            acc[T][0] = (float)d0 * sc0;
            acc[T][1] = (float)d1 * sc1;
        } else {
            acc[T][0] = __builtin_fmaf((float)d0, sc0, acc[T][0]);
            acc[T][1] = __builtin_fmaf((float)d1, sc1, acc[T][1]);
        }
        if constexpr (HAS_LSF && LOAD_S_HI) {
            const unsigned lds_s_hi = lds_s_lo ^ 16u;
            asm volatile("ds_read_b128 %0, %1 offset:0\n\t" : "=&v"(s4) : "v"(lds_s_hi) : "memory");
        }
        if constexpr (NEXT_OFF > 0) {
            asm volatile(
                "ds_read_b128 %0, %1 offset:%2\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                : "=&v"(a1) : "v"(lds_a1), "n"(NEXT_OFF) : "memory");
        }
    };

    const float * sp = reinterpret_cast<const float *>(&s4);
    auto get_s = [&](int t) -> float {
        if constexpr (HAS_LSF) return sp[t & 3];
        else return as_g[(size_t)t * nu];
    };
    step_t(std::integral_constant<int, 0>{}, std::integral_constant<int, 1 * STRIDE_B>{}, std::false_type{}, get_s(0));
    step_t(std::integral_constant<int, 1>{}, std::integral_constant<int, 2 * STRIDE_B>{}, std::false_type{}, get_s(1));
    step_t(std::integral_constant<int, 2>{}, std::integral_constant<int, 3 * STRIDE_B>{}, std::false_type{}, get_s(2));
    step_t(std::integral_constant<int, 3>{}, std::integral_constant<int, 4 * STRIDE_B>{}, std::true_type{},  get_s(3));
    step_t(std::integral_constant<int, 4>{}, std::integral_constant<int, 5 * STRIDE_B>{}, std::false_type{}, get_s(4));
    step_t(std::integral_constant<int, 5>{}, std::integral_constant<int, 6 * STRIDE_B>{}, std::false_type{}, get_s(5));
    step_t(std::integral_constant<int, 6>{}, std::integral_constant<int, 7 * STRIDE_B>{}, std::false_type{}, get_s(6));
    step_t(std::integral_constant<int, 7>{}, std::integral_constant<int, 0>{},            std::false_type{}, get_s(7));
}

template <int ZB, int NW, int NU, int MIN_BLK, bool HAS_LSF>
__global__ void __launch_bounds__(64 * NW, MIN_BLK) dff_gemv_isa8x2_ms(
        const unsigned char * __restrict__ a_vals, const float * __restrict__ a_scal,
        int K, dff_segs G, int ngr, int NS) {
    static_assert((ZB & 1) == 0, "ZB must be even for lane-paired dot");
    constexpr int NC = (2 * NU) / 64;
    constexpr int STRIDE_B = 2 * NU * 16;
    const int ny = (NS + ZB - 1) / ZB;
    const int zg = (int)blockIdx.x % ny;
    const int bx = (int)blockIdx.x / ny;
    const int nb = (int)gridDim.x / ny;
    const int z0 = zg * ZB;
    const int nz = min(ZB, NS - z0);

    __shared__ uint4 lsa[ZB][DFF_T * 2 * NU];
    __shared__ float lsf[HAS_LSF ? ZB : 1][HAS_LSF ? (NU * DFF_T) : 1];

    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    for (int z = 0; z < nz; ++z) {
        const uint4 * av4 = reinterpret_cast<const uint4 *>(a_vals + (size_t)(z0 + z) * DFF_SG);
        for (int i = tid; i < DFF_T * 2 * NU; i += 64 * NW) lsa[z][i] = av4[i];
        if constexpr (HAS_LSF) {
            const float * as = a_scal + (size_t)(z0 + z) * DFF_SS;
            for (int i = tid; i < DFF_T * NU; i += 64 * NW) {
                const int t = i / NU, u = i % NU;
                const int ts = (z & 1) ? (t ^ 4) : t;
                lsf[z][u * DFF_T + ts] = as[(size_t)t * NU + u];
            }
        }
    }
    __syncthreads();

    const int zi = lane & 1;
    const bool odd_lane = zi != 0;
    const unsigned lds_a0_base = (unsigned)(size_t)&lsa[0][lane];
    const unsigned lds_s_lo_base = HAS_LSF ? (unsigned)(size_t)&lsf[zi][(lane >> 1) * DFF_T + zi * 4] : 0u;
    const int np = (nz + 1) >> 1;
    const int stride_w = nb * NW;

    for (int gw = __builtin_amdgcn_readfirstlane(bx * NW + wave); gw < ngr; gw += stride_w) {
        int seg = 0;
        #pragma unroll
        for (int j = 1; j < 3; ++j) if (j < G.n && gw >= G.s[j].b0) seg = j;
        const char * w_vals = G.s[seg].w;
        const __half * w_scal = G.s[seg].ws;
        const int N = G.s[seg].N;
        float * y_base = G.s[seg].y;
        const int r0 = (gw - G.s[seg].b0) * 2;

        const __amdgpu_buffer_rsrc_t rw = __builtin_amdgcn_make_buffer_rsrc(
            (void *)w_vals, (short)0, (int64_t)N * K, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *)w_scal, (short)0, (int64_t)N * NU * 2, 0x00027000);

        const int rr0 = min(r0, N - 1);
        const int rr1 = min(r0 + 1, N - 1);
        const unsigned wo0 = (unsigned)rr0 * (unsigned)K;
        const unsigned wo1 = (unsigned)rr1 * (unsigned)K;
        const unsigned so0 = (unsigned)rr0 * (unsigned)(NU * 2);
        const unsigned so1 = (unsigned)rr1 * (unsigned)(NU * 2);

        if constexpr (ZB == 2) {
            // Single stream pair: stream weight chunks one at a time -> <= 64 VGPRs, 0 spills!
            float acc[8][2];
            const unsigned la0 = lds_a0_base;
            const unsigned la1 = la0 + (unsigned)(DFF_T * 2 * NU * 16);
            const unsigned ls_lo = lds_s_lo_base;
            const float * as_z = a_scal + (size_t)(z0 + zi) * DFF_SS + (lane >> 1);
            #pragma unroll
            for (int c_idx = 0; c_idx < NC; ++c_idx) {
                const int hl = c_idx * 64 + lane;
                const int u = hl >> 1;
                const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, wo0 + (unsigned)(hl * 16), 0, 0));
                const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, wo1 + (unsigned)(hl * 16), 0, 0));
                const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + (unsigned)(u * 2), 0, 0);
                const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + (unsigned)(u * 2), 0, 0);
                dff_isa_dot8x2_pair<STRIDE_B, HAS_LSF>(
                    w0, w1, __half2float(__ushort_as_half(sh0)), __half2float(__ushort_as_half(sh1)),
                    la0 + (unsigned)(c_idx * 1024), la1 + (unsigned)(c_idx * 1024),
                    HAS_LSF ? (ls_lo + (unsigned)(c_idx * 32 * DFF_T * 4)) : 0u,
                    as_z + c_idx * 32, NU, odd_lane, acc, c_idx == 0);
            }
            float fv[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) fv[i] = acc[i >> 1][i & 1];
            const float val = dff_tsum_even<16>(fv, lane);
            const int z_out = z0 + zi;
            if ((lane & 2) == 0 && z_out < NS) {
                const int k = lane >> 2;
                const int vt = k >> 1, vs = k & 1;
                if (r0 + vs < N) y_base[(size_t)z_out * DFF_T * N + (size_t)vt * N + r0 + vs] = val;
            }
        } else {
            struct WB { qz_v4u w0, w1; float sw0, sw1; };
            WB wb[NC];
            #pragma unroll
            for (int c_idx = 0; c_idx < NC; ++c_idx) {
                const int hl = c_idx * 64 + lane;
                const int u = hl >> 1;
                wb[c_idx].w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, wo0 + (unsigned)(hl * 16), 0, 0));
                wb[c_idx].w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, wo1 + (unsigned)(hl * 16), 0, 0));
                const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + (unsigned)(u * 2), 0, 0);
                const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + (unsigned)(u * 2), 0, 0);
                wb[c_idx].sw0 = __half2float(__ushort_as_half(sh0));
                wb[c_idx].sw1 = __half2float(__ushort_as_half(sh1));
            }
            #pragma unroll 1
            for (int zp = 0; zp < np; ++zp) {
                float acc[8][2];
                const unsigned la0 = lds_a0_base + (unsigned)((2 * zp) * (DFF_T * 2 * NU * 16));
                const unsigned la1 = la0 + (unsigned)(DFF_T * 2 * NU * 16);
                const unsigned ls_lo = HAS_LSF ? (lds_s_lo_base + (unsigned)((2 * zp) * (NU * DFF_T * 4))) : 0u;
                const int z_s = min(z0 + 2 * zp + zi, NS - 1);
                const float * as_z = a_scal + (size_t)z_s * DFF_SS + (lane >> 1);
                #pragma unroll
                for (int c_idx = 0; c_idx < NC; ++c_idx) {
                    dff_isa_dot8x2_pair<STRIDE_B, HAS_LSF>(
                        wb[c_idx].w0, wb[c_idx].w1, wb[c_idx].sw0, wb[c_idx].sw1,
                        la0 + (unsigned)(c_idx * 1024), la1 + (unsigned)(c_idx * 1024),
                        HAS_LSF ? (ls_lo + (unsigned)(c_idx * 32 * DFF_T * 4)) : 0u,
                        as_z + c_idx * 32, NU, odd_lane, acc, c_idx == 0);
                }
                float fv[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) fv[i] = acc[i >> 1][i & 1];
                const float val = dff_tsum_even<16>(fv, lane);
                const int z_out = z0 + 2 * zp + zi;
                if ((lane & 2) == 0 && z_out < NS) {
                    const int k = lane >> 2;
                    const int vt = k >> 1, vs = k & 1;
                    if (r0 + vs < N) y_base[(size_t)z_out * DFF_T * N + (size_t)vt * N + r0 + vs] = val;
                }
            }
        }
    }
}

// =========================================================================
// 4. Fused Q (8 heads) + K (1 head) Per-Head RMSNorm + Precomputed RoPE
//    Grid: dim3(9, DFF_T) blocks of 64 threads (uses rope_cs computed ONCE!).
// =========================================================================
__global__ void __launch_bounds__(64) dff_qk_norm_rope(
        float * __restrict__ q, const float * __restrict__ qw,
        float * __restrict__ k, const float * __restrict__ kw,
        const float2 * __restrict__ rope_cs, float eps) {
    { const int z = blockIdx.z; q += z * DFF_SQ; k += z * DFF_SK; rope_cs += z * DFF_SR; }
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int r = threadIdx.x;
    const bool is_k = (h == DFF_HQL);
    float * kh = is_k ? (k + (size_t)row * DFF_HD)
                      : (q + ((size_t)row * DFF_HQL + h) * DFF_HD);
    const float * w = is_k ? kw : qw;
    const float a = kh[r];
    const float b = kh[r + 64];
    const float sum = qz_wsum_dpp(a * a + b * b);
    const float s = sqrtf(sum / 128.0f + eps);
    const float an = a / s * w[r];
    const float bn = b / s * w[r + 64];
    const float2 cs = rope_cs[row * (DFF_HD / 2) + r];
    // Match HEAD's exact FMA contraction order (0-ULP bit-identical to inline sincos).
    const float bn_sn = bn * cs.y;
    const float an_sn = an * cs.y;
    kh[r]      = __builtin_fmaf(an, cs.x, -bn_sn);
    kh[r + 64] = __builtin_fmaf(bn, cs.x,  an_sn);
}

// =========================================================================
// 5. Split-K GQA Sliding-Window FlashAttention (DSpine ds_attn_split3 pattern)
//    Grid: dim3(nspl, 2) blocks of 256 threads (__launch_bounds__(256, 3)).
//    blockIdx.y = 0 -> Q heads 0..3; blockIdx.y = 1 -> Q heads 4..7.
//    256 threads = 32 query vectors (4 heads x 8 rows) x 8 lanes (g = 0..7).
//    16-key LDS tile: computes all 16 Q*K dots, 3-step reduce-scatter gives each
//    lane 2 final scores -> 1 tmax, 2 exp2f, 1 acc rescale per 16-key tile!
// =========================================================================
inline constexpr int DFF_ATILE = 16;
inline constexpr int DFF_NQV   = DFF_HQL * DFF_T; // 64 query vectors
inline constexpr int DFF_PW    = 2 + DFF_HD;      // [m, l, o[0..127]]

__device__ __forceinline__ void dff_unpack_h8(uint4 h, float4 & f0, float4 & f1) {
    const __half2 * p = reinterpret_cast<const __half2 *>(&h);
    const float2 a = __half22float2(p[0]);
    const float2 b = __half22float2(p[1]);
    const float2 c = __half22float2(p[2]);
    const float2 d = __half22float2(p[3]);
    f0 = make_float4(a.x, a.y, b.x, b.y);
    f1 = make_float4(c.x, c.y, d.x, d.y);
}

__global__ void __launch_bounds__(256, 3) dff_attn_split(
        const float * __restrict__ q, const float * __restrict__ kb, const float * __restrict__ vb,
        const __half * __restrict__ ring_k, const __half * __restrict__ ring_v,
        const df_round_meta * __restrict__ meta, float * __restrict__ part,
        const __half * const * __restrict__ ring_tab = nullptr, size_t ring_off = 0) {
    __shared__ float4 ks[DFF_ATILE][DFF_HD / 4]; // 16 * 32 * 16B = 8 KB
    __shared__ float4 vs[DFF_ATILE][DFF_HD / 4]; // 16 * 32 * 16B = 8 KB
    {
        const int z = blockIdx.z;
        q += z * DFF_SQ; kb += z * DFF_SK; vb += z * DFF_SK; meta += z;
        part += (size_t)z * DFF_NSPL * DFF_NQV * DFF_PW;
        if (ring_tab) { ring_k = ring_tab[2 * z] + ring_off; ring_v = ring_tab[2 * z + 1] + ring_off; }
    }

    const int sp = blockIdx.x;
    const int hg = blockIdx.y;       // 0: Q heads 0..3, 1: Q heads 4..7
    const int nspl = meta->nspl;
    if (sp >= nspl) return;

    const int lo = meta->lo;
    const int n_scan = meta->n_scan;
    const int total = n_scan + DFF_T; // context keys + 8 block keys
    const int cks = meta->cks;
    const int th = threadIdx.x;
    const int qi = th >> 3;           // 0..31 query vector in this head-group
    const int g  = th & 7;            // 0..7 lane within query (4 float4s = 16 dims)
    const int r  = qi & 7;            // query row 0..7
    const int h  = (hg << 2) + (qi >> 3); // local Q head 0..7
    const int grp = (h << 3) | r;

    constexpr float LOG2E_INV_SQRTD = 1.4426950408889634f / 11.313708498984761f;
    const float4 * qrow = reinterpret_cast<const float4 *>(q + ((size_t)r * DFF_HQL + h) * DFF_HD);
    float4 qr[4], acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 qv = qrow[8 * j + g];
        qr[j] = make_float4(qv.x * LOG2E_INV_SQRTD, qv.y * LOG2E_INV_SQRTD,
                            qv.z * LOG2E_INV_SQRTD, qv.w * LOG2E_INV_SQRTD);
        acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float m = -3e30f, l = 0.f;

    const int p_lo = sp * cks;
    const int p_hi = min(total, p_lo + cks);

    // 256 threads = 16 keys (lt = th >> 4) x 16 chunks of 8 elements (lc = th & 15)
    const int lt = th >> 4;
    const int lc = th & 15;
    const int e4 = lc * 2; // 2 float4s per thread

    for (int p0 = p_lo; p0 < p_hi; p0 += DFF_ATILE) {
        const int p = p0 + lt;
        float4 k0 = make_float4(0.f, 0.f, 0.f, 0.f), k1 = k0;
        float4 v0 = k0, v1 = k0;
        if (p < p_hi) {
            const int nb = p - n_scan;
            if (nb >= 0) {
                const float4 * kb4 = reinterpret_cast<const float4 *>(kb + (size_t)nb * DFF_HD);
                const float4 * vb4 = reinterpret_cast<const float4 *>(vb + (size_t)nb * DFF_HD);
                auto f16r = [](float4 x) -> float4 {
                    return make_float4(__half2float(__float2half_rn(x.x)),
                                       __half2float(__float2half_rn(x.y)),
                                       __half2float(__float2half_rn(x.z)),
                                       __half2float(__float2half_rn(x.w)));
                };
                k0 = f16r(kb4[e4]);     k1 = f16r(kb4[e4 + 1]);
                v0 = f16r(vb4[e4]);     v1 = f16r(vb4[e4 + 1]);
            } else {
                const size_t sl = (size_t)((lo + p) & (DFF_WIN - 1)) * DFF_HD + lc * 8;
                dff_unpack_h8(*(const uint4 *)(ring_k + sl), k0, k1);
                dff_unpack_h8(*(const uint4 *)(ring_v + sl), v0, v1);
            }
        }
        __syncthreads();
        ks[lt][e4] = k0; ks[lt][e4 + 1] = k1;
        vs[lt][e4] = v0; vs[lt][e4 + 1] = v1;
        __syncthreads();

        // 16 Q*K dot products + 3-step butterfly reduce-scatter across 8 lanes
        float v8[8], v4[4], v2[2];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dl = 0.f, dh = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 kl = ks[k][8 * j + g];
                const float4 kh = ks[8 + k][8 * j + g];
                dl = __builtin_fmaf(qr[j].x, kl.x, dl);
                dl = __builtin_fmaf(qr[j].y, kl.y, dl);
                dl = __builtin_fmaf(qr[j].z, kl.z, dl);
                dl = __builtin_fmaf(qr[j].w, kl.w, dl);
                dh = __builtin_fmaf(qr[j].x, kh.x, dh);
                dh = __builtin_fmaf(qr[j].y, kh.y, dh);
                dh = __builtin_fmaf(qr[j].z, kh.z, dh);
                dh = __builtin_fmaf(qr[j].w, kh.w, dh);
            }
            const bool hi = (g & 4) != 0;
            v8[k] = (hi ? dh : dl) + __shfl_xor(hi ? dl : dh, 4, 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const bool hi = (g & 2) != 0;
            const float mine = hi ? v8[4 + k] : v8[k], oth = hi ? v8[k] : v8[4 + k];
            v4[k] = mine + __shfl_xor(oth, 2, 8);
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const bool hi = (g & 1) != 0;
            const float mine = hi ? v4[2 + k] : v4[k], oth = hi ? v4[k] : v4[2 + k];
            v2[k] = mine + __shfl_xor(oth, 1, 8);
        }

        // Masking + tile max + 2 exp2f per lane + single rescale of acc[0..3]!
        float s[2], tmax = -3e30f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int p = p0 + 2 * g + k;
            bool ok = (p < p_hi);
            if (ok) {
                const int nb = p - n_scan;
                if (nb >= 0) ok = (nb <= r);
                else ok = (lo + p >= meta->abs_pos + r - (DFF_WIN - 1));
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
            pw[k] = s[k] > -1e30f ? __builtin_amdgcn_exp2f(s[k] - mn) : 0.f;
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
        for (int a = 0; a < DFF_ATILE; ++a) {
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

    float * P = part + ((size_t)sp * DFF_NQV + grp) * DFF_PW;
    if (g == 0) { P[0] = m; P[1] = l; }
    float4 * po = reinterpret_cast<float4 *>(P + 2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) po[8 * j + g] = acc[j];
}
// =========================================================================
// 6. Merge Attention Splits + Fused Q8_0 Quantize (directly for attn_output!)
//    Grid: dim3(DFF_HQL, DFF_T) = (8, 8) blocks of 128 threads.
//    Writes: aq[8][1024], as[8][32].
// =========================================================================
__global__ void __launch_bounds__(128) dff_attn_merge_quant(
        const float * __restrict__ part, const df_round_meta * __restrict__ meta,
        unsigned char * __restrict__ aq, float * __restrict__ as) {
    { const int z = blockIdx.z; part += (size_t)z * DFF_NSPL * DFF_NQV * DFF_PW; meta += z; aq += z * DFF_SG; as += z * DFF_SS; }
    const int nspl = meta->nspl;
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;
    const int grp = (h << 3) | r;
    const float * B = part + (size_t)grp * DFF_PW;

    float M = -3e30f;
    for (int s = 0; s < nspl; ++s)
        M = fmaxf(M, B[(size_t)s * DFF_NQV * DFF_PW]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s < nspl; ++s) {
        const float * P = B + (size_t)s * DFF_NQV * DFF_PW;
        const float pm = P[0];
        if (pm <= -1e30f) continue;
        const float e = __builtin_amdgcn_exp2f(pm - M);
        L += P[1] * e;
        O += P[2 + d] * e;
    }
    const float v = O / L;
    const int col = h * DFF_HD + d;
    dff_quant32_lane(v, aq + (size_t)r * (DFF_HQL * DFF_HD),
                     as + (size_t)r * (DFF_HQL * DFF_HD / 32), (size_t)col);
}

// =========================================================================
// 7. Fused P2P All-Reduce + Conv-Out (side 1) + Residual Add + Next RMSNorm + Quant
//    Grid: DFF_T (8) blocks of 256 threads.
//    Waits on peer_flag for meta->tok, sums part + peer_part for row & row-1,
//    applies conv_out (side 1), adds to x[row], runs RMSNorm with nw,
//    writes norm_out (if non-null) and Q8 (aq, as).
//    When is_final == true, only quantizes proposal rows 1..7 into aq[0..6]!
// =========================================================================
__global__ void __launch_bounds__(256) dff_xadd_conv_out_norm_quant(
        const float * __restrict__ part, const float * __restrict__ peer_part,
        const unsigned * __restrict__ my_flag, const df_round_meta * __restrict__ meta, int * xerr,
        const float * __restrict__ dyn, const float * __restrict__ base,
        float * __restrict__ x, const float * __restrict__ nw, float eps,
        float * __restrict__ norm_out, unsigned char * __restrict__ aq, float * __restrict__ as,
        bool is_final) {
    {
        const int z = blockIdx.z;
        part += z * DFF_SX; peer_part += z * DFF_SX; meta += z; dyn += z * DFF_SC; x += z * DFF_SX;
        if (my_flag) my_flag += z;
        if (norm_out) norm_out += z * DFF_SX;
        aq += z * DFF_SG; as += z * DFF_SS;
    }
    __shared__ double waves[4];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    // Wait once per block for peer's partial write to arrive
    if (tid == 0 && my_flag) dff_xwait(my_flag, meta->tok, xerr);
    __syncthreads();
    if (my_flag) __builtin_amdgcn_buffer_wbinvl1();

    const float4 * p_cur  = reinterpret_cast<const float4 *>(part + (size_t)row * DFF_D);
    const float4 * q_cur  = reinterpret_cast<const float4 *>(peer_part + (size_t)row * DFF_D);
    const float4 * p_prev = row > 0 ? reinterpret_cast<const float4 *>(part + (size_t)(row - 1) * DFF_D) : nullptr;
    const float4 * q_prev = row > 0 ? reinterpret_cast<const float4 *>(peer_part + (size_t)(row - 1) * DFF_D) : nullptr;
    const float  * drow   = dyn + ((size_t)row * 2 + 1) * 256; // side 1
    const float4 * b0_4   = reinterpret_cast<const float4 *>(base + 4096);
    const float4 * b1_4   = reinterpret_cast<const float4 *>(base + 4096 + DFF_D);
    float4       * xr4    = reinterpret_cast<float4 *>(x + (size_t)row * DFF_D);

    float4 vals[2];
    double sum = 0.0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx4 = tid + i * 256;
        const int g = idx4 >> 2;
        const float d0 = drow[g];
        const float4 pc = p_cur[idx4], qc = q_cur[idx4], b0 = b0_4[idx4];
        float a0 = (b0.x + d0) * (pc.x + qc.x);
        float a1 = (b0.y + d0) * (pc.y + qc.y);
        float a2 = (b0.z + d0) * (pc.z + qc.z);
        float a3 = (b0.w + d0) * (pc.w + qc.w);
        if (row > 0) {
            const float d1 = drow[128 + g];
            const float4 pp = p_prev[idx4], qp = q_prev[idx4], b1 = b1_4[idx4];
            a0 += (b1.x + d1) * (pp.x + qp.x);
            a1 += (b1.y + d1) * (pp.y + qp.y);
            a2 += (b1.z + d1) * (pp.z + qp.z);
            a3 += (b1.w + d1) * (pp.w + qp.w);
        }
        const float4 xv_old = xr4[idx4];
        const float4 xv = make_float4(xv_old.x + a0, xv_old.y + a1, xv_old.z + a2, xv_old.w + a3);
        xr4[idx4] = xv;
        vals[i] = xv;
        sum += (double)__fmul_rn(xv.x, xv.x) + (double)__fmul_rn(xv.y, xv.y)
             + (double)__fmul_rn(xv.z, xv.z) + (double)__fmul_rn(xv.w, xv.w);
    }
    if (is_final && row == 0) return;

    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 64);
    if ((tid & 63) == 0) waves[tid >> 6] = sum;
    __syncthreads();
    const float mean = (float)((waves[0] + waves[1] + waves[2] + waves[3]) / (double)DFF_D);
    const float inv = 1.f / sqrtf(mean + eps);

    const int qrow = is_final ? (row - 1) : row;
    float4 * nr4 = norm_out ? reinterpret_cast<float4 *>(norm_out + (size_t)row * DFF_D) : nullptr;
    const float4 * nw4 = reinterpret_cast<const float4 *>(nw);
    unsigned int * qr4 = reinterpret_cast<unsigned int *>(aq + (size_t)qrow * DFF_D);
    float * sr = as + (size_t)qrow * (DFF_D / 32);

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx4 = tid + i * 256;
        const float4 w = nw4[idx4];
        const float y0 = vals[i].x * inv * w.x;
        const float y1 = vals[i].y * inv * w.y;
        const float y2 = vals[i].z * inv * w.z;
        const float y3 = vals[i].w * inv * w.w;
        if (nr4) nr4[idx4] = make_float4(y0, y1, y2, y3);
        dff_quant32_f4(y0, y1, y2, y3, qr4, sr, (size_t)idx4);
    }
}

// =========================================================================
// 8. Fused SwiGLU + Q8_0 Quantize (TP2 local: DFF_FFL = 3072)
//    Grid: DFF_T * (DFF_FFL / 256) = 8 * 12 = 96 blocks of 256 threads.
// =========================================================================
__global__ void __launch_bounds__(256) dff_swiglu_quant(
        const float * __restrict__ gate, const float * __restrict__ up,
        unsigned char * __restrict__ aq, float * __restrict__ as) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    const float g = gate[i];
    const float v = up[i] * (g / (1.0f + __expf(-g)));
    dff_quant32_lane(v, aq, as, i);
}

// =========================================================================
// 9. Fused Vocab Head ISA GEMV + On-Device Bitonic Top-32 per Shard
//    Eliminates logits[7][124160] HBM writes (3.48 MB) and Stage-A kernel!
//    Matches df_select_candidate tie-breaking: higher logit, ties -> lower ID.
// =========================================================================
inline constexpr int DFF_VOC_BLK = 180; // 3 blocks/CU x 256 threads = 12 waves/CU (3 waves/SIMD!)
inline constexpr int DFF_TK_CH = 4096;
inline constexpr int DFF_TK_NCH = DFF_VOC_BLK; // Stage-B consumes 180 * 32 = 5760 candidates/row

__device__ __forceinline__ bool dff_tk_better(float av, int ai, float bv, int bi) {
    return av != bv ? av > bv : ai < bi;
}

template <int J> __device__ __forceinline__ float dff_bxor_f(float x) {
    if constexpr (J == 1)       return qz_dpp<0xB1>(x);
    else if constexpr (J == 2)  return qz_dpp<0x4E>(x);
    else if constexpr (J == 4)  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x1F | (4 << 10)));
    else if constexpr (J == 8)  return qz_dpp<0x128>(x);
    else if constexpr (J == 16) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));
    else                        return __shfl_xor(x, 32, 64);
}
template <int J> __device__ __forceinline__ int dff_bxor_i(int x) {
    if constexpr (J == 1)       return __builtin_amdgcn_mov_dpp(x, 0xB1, 0xF, 0xF, false);
    else if constexpr (J == 2)  return __builtin_amdgcn_mov_dpp(x, 0x4E, 0xF, 0xF, false);
    else if constexpr (J == 4)  return __builtin_amdgcn_ds_swizzle(x, 0x1F | (4 << 10));
    else if constexpr (J == 8)  return __builtin_amdgcn_mov_dpp(x, 0x128, 0xF, 0xF, false);
    else if constexpr (J == 16) return __builtin_amdgcn_ds_swizzle(x, 0x401F);
    else                        return __shfl_xor(x, 32, 64);
}

template <int K, int J>
__device__ __forceinline__ void dff_bitonic_step(float & v, int & id, int lane) {
    const float ov = dff_bxor_f<J>(v);
    const int oi = dff_bxor_i<J>(id);
    const bool want_better = ((lane & J) == 0) ^ ((lane & K) != 0);
    const bool other_better = dff_tk_better(ov, oi, v, id);
    if (want_better ? other_better : !other_better) { v = ov; id = oi; }
}

// In-register 64-lane wave bitonic sort in descending dff_tk_better order (lane 0 = best).
__device__ __forceinline__ void dff_bitonic64_desc(float & v, int & id, int lane) {
    dff_bitonic_step<2, 1>(v, id, lane);

    dff_bitonic_step<4, 2>(v, id, lane);
    dff_bitonic_step<4, 1>(v, id, lane);

    dff_bitonic_step<8, 4>(v, id, lane);
    dff_bitonic_step<8, 2>(v, id, lane);
    dff_bitonic_step<8, 1>(v, id, lane);

    dff_bitonic_step<16, 8>(v, id, lane);
    dff_bitonic_step<16, 4>(v, id, lane);
    dff_bitonic_step<16, 2>(v, id, lane);
    dff_bitonic_step<16, 1>(v, id, lane);

    dff_bitonic_step<32, 16>(v, id, lane);
    dff_bitonic_step<32, 8>(v, id, lane);
    dff_bitonic_step<32, 4>(v, id, lane);
    dff_bitonic_step<32, 2>(v, id, lane);
    dff_bitonic_step<32, 1>(v, id, lane);

    dff_bitonic_step<64, 32>(v, id, lane);
    dff_bitonic_step<64, 16>(v, id, lane);
    dff_bitonic_step<64, 8>(v, id, lane);
    dff_bitonic_step<64, 4>(v, id, lane);
    dff_bitonic_step<64, 2>(v, id, lane);
    dff_bitonic_step<64, 1>(v, id, lane);
}

// Hand-scheduled gfx906 ISA Q8_0 dot block for T=7, S=2 with ping-pong LDS ds_read_b128 (8 VGPRs!)
// and native 1-cycle v_add_u32_dpp quad_perm:[1,0,3,2]!
// Keeps total VGPRs <= 64 -> 16 waves/CU (4 waves/SIMD) with ZERO spills and ZERO LDS stalls!
__device__ __forceinline__ void dff_isa_dot7x2(
        const qz_v4u & w0, const qz_v4u & w1, float sw0, float sw1,
        unsigned int lds_a, unsigned int lds_s,
        float (&fv)[16], bool first) {
    // Load all 7 activation scales (padded to 8 floats = 32B aligned in lsf)
    uint4 s03, s47;
    uint4 a0, a1;
    asm volatile(
        "ds_read_b128 %0, %4 offset:0\n\t"
        "ds_read_b128 %1, %4 offset:16\n\t"
        "ds_read_b128 %2, %5 offset:0\n\t"
        "ds_read_b128 %3, %5 offset:2048\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        : "=&v"(s03), "=&v"(s47), "=&v"(a0), "=&v"(a1)
        : "v"(lds_s), "v"(lds_a)
        : "memory");
    const float * sp = reinterpret_cast<const float *>(&s03);
    const float * sp4 = reinterpret_cast<const float *>(&s47);
    const float sa[7] = {sp[0], sp[1], sp[2], sp[3], sp4[0], sp4[1], sp4[2]};

    auto step_t = [&](int t, const uint4 & av) {
        int d0, d1;
        asm volatile(
            "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
            "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
            "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
            "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
            "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            "s_nop 1\n\t"
            "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(d0), "=&v"(d1)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(av.x), "v"(av.y), "v"(av.z), "v"(av.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        const float sat = sa[t];
        if (first) {
            fv[2 * t]     = (float)d0 * (sw0 * sat);
            fv[2 * t + 1] = (float)d1 * (sw1 * sat);
        } else {
            fv[2 * t]     = __builtin_fmaf((float)d0, sw0 * sat, fv[2 * t]);
            fv[2 * t + 1] = __builtin_fmaf((float)d1, sw1 * sat, fv[2 * t + 1]);
        }
    };

    step_t(0, a0);
    asm volatile("ds_read_b128 %0, %1 offset:4096\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a) : "memory");
    step_t(1, a1);
    asm volatile("ds_read_b128 %0, %1 offset:6144\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a) : "memory");
    step_t(2, a0);
    asm volatile("ds_read_b128 %0, %1 offset:8192\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a) : "memory");
    step_t(3, a1);
    asm volatile("ds_read_b128 %0, %1 offset:10240\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a) : "memory");
    step_t(4, a0);
    asm volatile("ds_read_b128 %0, %1 offset:12288\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a) : "memory");
    step_t(5, a1);
    asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    step_t(6, a0);
}

// Fused Vocab Head ISA GEMV (T=7, K=2048, N=124160) + Per-Block Top-32 + Optional Selector Gate (256 rows).
// 256 threads (4 waves/block) x 3 blocks/CU = 12 WAVES/CU (3 WAVES/SIMD!) at v=80 & 20.0 KB LDS (0 spills!).
__global__ void __launch_bounds__(256, 3) dff_vocab_gemv_top32(
        const unsigned char * __restrict__ a_vals, const float * __restrict__ a_scal,
        const char * __restrict__ out_v, const __half * __restrict__ out_s,
        const char * __restrict__ sel_v, const __half * __restrict__ sel_s,
        float * __restrict__ sel_gate,
        float * __restrict__ pv, int * __restrict__ pi, int id0, int NS = 1) {
    const int z = (int)blockIdx.x % NS, bx = (int)blockIdx.x / NS;
    a_vals += z * DFF_SG; a_scal += z * DFF_SS;
    if (sel_gate) sel_gate += (size_t)z * DFF_P * DFF_RANK;
    pv += (size_t)z * DFF_P * DFF_TK_NCH * DFF_TOP; pi += (size_t)z * DFF_P * DFF_TK_NCH * DFF_TOP;
    constexpr int CAND_CAP = 32; // 4 iters * 4 waves * 2 rows = 32 max pushes -> cannot overflow!
    __shared__ uint4 lsa[DFF_P * 128];
    __shared__ float lsf[64 * 8];
    __shared__ float s_top_v[DFF_P][DFF_TOP];
    __shared__ int   s_top_i[DFF_P][DFF_TOP];
    __shared__ float s_thresh_v[DFF_P];
    __shared__ int   s_thresh_i[DFF_P];
    __shared__ float s_cand_v[DFF_P][CAND_CAP];
    __shared__ int   s_cand_i[DFF_P][CAND_CAP];
    __shared__ int   s_cnt[DFF_P];

    const int tid  = threadIdx.x;
    const int wave = tid >> 6; // 0..3
    const int lane = tid & 63; // 0..63

    const uint4 * av4 = reinterpret_cast<const uint4 *>(a_vals);
    for (int i = tid; i < DFF_P * 128; i += 256) lsa[i] = av4[i];
    for (int i = tid; i < DFF_P * 64; i += 256) {
        const int t = i >> 6, u = i & 63;
        lsf[u * 8 + t] = a_scal[(size_t)t * 64 + u];
    }
    if (tid < DFF_P * DFF_TOP) {
        const int r = tid >> 5, k = tid & 31;
        s_top_v[r][k] = -INFINITY;
        s_top_i[r][k] = 0x7fffffff;
    }
    if (tid < DFF_P) {
        s_thresh_v[tid] = -INFINITY;
        s_thresh_i[tid] = 0x7fffffff;
        s_cnt[tid] = 0;
    }
    __syncthreads();

    const __amdgpu_buffer_rsrc_t rw = __builtin_amdgcn_make_buffer_rsrc(
        (void *)out_v, (short)0, (int64_t)DFF_VL * DFF_D, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
        (void *)out_s, (short)0, (int64_t)DFF_VL * 128, 0x00027000);

    const unsigned voff_l0 = (unsigned)(lane * 16);
    const unsigned soff_l0 = (unsigned)((lane >> 1) * 2);
    const unsigned lds_a0 = (unsigned)(size_t)&lsa[lane];
    const unsigned lds_a1 = (unsigned)(size_t)&lsa[64 + lane];
    const unsigned lds_s0 = (unsigned)(size_t)&lsf[(lane >> 1) * 8];
    const unsigned lds_s1 = (unsigned)(size_t)&lsf[(32 + (lane >> 1)) * 8];

    constexpr int ROWS_PER_BLK = ((DFF_VL + DFF_VOC_BLK - 1) / DFF_VOC_BLK + 7) & ~7; // 696
    constexpr int N_ITERS      = ROWS_PER_BLK / 8; // 87
    const int blk_r0 = bx * ROWS_PER_BLK;
    const int blk_r1 = min(blk_r0 + ROWS_PER_BLK, DFF_VL);
    const int r_init = blk_r0 + wave * 2;

    const int sh_shift = ((lane >> 1) & 1) << 4;
    const unsigned soff_b32 = (unsigned)(((lane >> 1) & ~1) * 2);
    struct WB { qz_v4u w0, w1; unsigned int sh0, sh1; };
    auto ld_c = [&](int r, int c_idx, WB & b) {
        const unsigned vo = (unsigned)(c_idx * 1024) + voff_l0;
        const unsigned so = (unsigned)(c_idx * 64) + soff_b32;
        const int r0 = min(r, DFF_VL - 1);
        const int r1 = min(r + 1, DFF_VL - 1);
        b.w0  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, (unsigned)r0 * (unsigned)DFF_D + vo, 0, 2));
        b.w1  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, (unsigned)r1 * (unsigned)DFF_D + vo, 0, 2));
        b.sh0 = __builtin_amdgcn_raw_buffer_load_b32(rs, (unsigned)r0 * 128u + so, 0, 0);
        b.sh1 = __builtin_amdgcn_raw_buffer_load_b32(rs, (unsigned)r1 * 128u + so, 0, 0);
    };

    auto compact_row = [&](int vt) {
        const int c = s_cnt[vt];
        if (c <= 0) return;
        float v;
        int id;
        if (lane < DFF_TOP) {
            v = s_top_v[vt][lane];
            id = s_top_i[vt][lane];
        } else {
            const int ci = lane - DFF_TOP;
            if (ci < c) { v = s_cand_v[vt][ci]; id = s_cand_i[vt][ci]; }
            else        { v = -INFINITY;        id = 0x7fffffff; }
        }
        dff_bitonic64_desc(v, id, lane);
        if (lane < DFF_TOP) {
            s_top_v[vt][lane] = v;
            s_top_i[vt][lane] = id;
        }
        if (lane == DFF_TOP - 1) {
            s_thresh_v[vt] = v;
            s_thresh_i[vt] = id;
        }
        if (lane == 0) s_cnt[vt] = 0;
    };

    #pragma unroll 1
    for (int it = 0; it < N_ITERS; ++it) {
        const int r = r_init + it * 8;
        if (blk_r0 + it * 8 < blk_r1) {
            WB cur, nxt;
            float fv[16];
            ld_c(r, 0, cur);
            ld_c(r, 1, nxt);
            dff_isa_dot7x2(cur.w0, cur.w1,
                           __half2float(__ushort_as_half((unsigned short) (cur.sh0 >> sh_shift))),
                           __half2float(__ushort_as_half((unsigned short) (cur.sh1 >> sh_shift))),
                           lds_a0, lds_s0, fv, true);
            dff_isa_dot7x2(nxt.w0, nxt.w1,
                           __half2float(__ushort_as_half((unsigned short) (nxt.sh0 >> sh_shift))),
                           __half2float(__ushort_as_half((unsigned short) (nxt.sh1 >> sh_shift))),
                           lds_a1, lds_s1, fv, false);
            fv[14] = 0.f; fv[15] = 0.f;

            const float val = dff_tsum_even<16>(fv, lane);
            const int k = lane >> 2;
            if ((lane & 3) == 0 && k < 14) {
                const int vt = k >> 1;
                const int vs = k & 1;
                const int rr = r + vs;
                if (rr < blk_r1) {
                    const int rid = id0 + rr;
                    if (dff_tk_better(val, rid, s_thresh_v[vt], s_thresh_i[vt])) {
                        const int pos = atomicAdd(&s_cnt[vt], 1);
                        if (pos < CAND_CAP) {
                            s_cand_v[vt][pos] = val;
                            s_cand_i[vt][pos] = rid;
                        }
                    }
                }
            }
        }
        if ((it & 3) == 3) {
            __syncthreads();
            for (int vt = wave; vt < DFF_P; vt += 4)
                if (s_cnt[vt] > 0) compact_row(vt);
            __syncthreads();
        }
    }

    __syncthreads();
    for (int vt = wave; vt < DFF_P; vt += 4) {
        compact_row(vt);
        if (lane < DFF_TOP) {
            const size_t o = ((size_t)vt * DFF_TOP + lane) * DFF_VOC_BLK + bx;
            pv[o] = s_top_v[vt][lane];
            pi[o] = s_top_i[vt][lane];
        }
    }

    // Optional fused selector_hidden GEMV (Card 0 only, 256 rows = blocks 0..31 x 4 waves x 2 rows!)
    if (sel_v && bx < (DFF_RANK / 8)) {
        const int r = bx * 8 + wave * 2;
        const __amdgpu_buffer_rsrc_t srw = __builtin_amdgcn_make_buffer_rsrc(
            (void *)sel_v, (short)0, (int64_t)DFF_RANK * DFF_D, 0x00027000);
        const __amdgpu_buffer_rsrc_t srs = __builtin_amdgcn_make_buffer_rsrc(
            (void *)sel_s, (short)0, (int64_t)DFF_RANK * 128, 0x00027000);
        auto ld_sel = [&](int c_idx, WB & b) {
            const unsigned vo = (unsigned)(c_idx * 1024) + voff_l0;
            const unsigned so = (unsigned)(c_idx * 64) + soff_l0;
            b.w0  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(srw, (unsigned)r * (unsigned)DFF_D + vo, 0, 0));
            b.w1  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(srw, (unsigned)(r + 1) * (unsigned)DFF_D + vo, 0, 0));
            b.sh0 = __builtin_amdgcn_raw_buffer_load_b16(srs, (unsigned)r * 128u + so, 0, 0);
            b.sh1 = __builtin_amdgcn_raw_buffer_load_b16(srs, (unsigned)(r + 1) * 128u + so, 0, 0);
        };
        WB cur, nxt;
        float fv[16];
        ld_sel(0, cur);
        ld_sel(1, nxt);
        dff_isa_dot7x2(cur.w0, cur.w1, __half2float(__ushort_as_half(cur.sh0)),
                       __half2float(__ushort_as_half(cur.sh1)), lds_a0, lds_s0, fv, true);
        dff_isa_dot7x2(nxt.w0, nxt.w1, __half2float(__ushort_as_half(nxt.sh0)),
                       __half2float(__ushort_as_half(nxt.sh1)), lds_a1, lds_s1, fv, false);
        fv[14] = 0.f; fv[15] = 0.f;
        const float val = dff_tsum_even<16>(fv, lane);
        const int k = lane >> 2;
        if ((lane & 3) == 0 && k < 14) {
            const int vt = k >> 1;
            const int vs = k & 1;
            sel_gate[(size_t)vt * DFF_RANK + r + vs] = val;
        }
    }
}

// The batched pass's vocab head (2+ streams): the fused kernel's GEMV, ZB streams a block on
// each weight load, into logits; then each block-chunk's top-32 (dff_logit_top32). The same
// dot sequence per row (dff_isa_dot7x2, dff_tsum_even), so the same values, and the same
// exact per-chunk top-32 lists as dff_vocab_gemv_top32.
inline constexpr int DFF_VOC_RPB = ((DFF_VL + DFF_VOC_BLK - 1) / DFF_VOC_BLK + 7) & ~7; // 696 rows a chunk

// Even/odd lane-paired variant of dff_isa_dot7x2 for batched multi-stream vocab GEMV (NS >= 2).
// Computes 2 streams (z_even in even lanes, z_odd in odd lanes) per call, cutting v_cvt, v_mul,
// v_fma, scale ds_read_b128, and dff_tsum_even reductions in HALF while remaining 100% bit-exact.
__device__ __forceinline__ void dff_isa_dot7x2_pair(
        const qz_v4u & w0, const qz_v4u & w1, float sw0, float sw1,
        unsigned int lds_a0, unsigned int lds_a1,
        unsigned int lds_s_lo,
        bool odd_lane, float (&fv)[16], bool first) {
    uint4 s4, a0, a1;
    asm volatile(
        "ds_read_b128 %0, %3 offset:0\n\t"
        "ds_read_b128 %1, %4 offset:0\n\t"
        "ds_read_b128 %2, %5 offset:0\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        : "=&v"(s4), "=&v"(a0), "=&v"(a1)
        : "v"(lds_s_lo), "v"(lds_a0), "v"(lds_a1)
        : "memory");

    auto step_t = [&, lds_a0, lds_a1, lds_s_lo](auto T_c, auto NEXT_OFF_c, auto LOAD_S_HI_c, float sat) {
        constexpr int T = decltype(T_c)::value;
        constexpr int NEXT_OFF = decltype(NEXT_OFF_c)::value;
        constexpr bool LOAD_S_HI = decltype(LOAD_S_HI_c)::value;
        int d0_0, d1_0, d0_1, d1_1;
        float sc0, sc1;
        asm volatile(
            "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
            "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
            "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
            "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
            "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            : "=&v"(d0_0), "=&v"(d1_0)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(a0.x), "v"(a0.y), "v"(a0.z), "v"(a0.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        if constexpr (NEXT_OFF > 0) {
            asm volatile(
                "ds_read_b128 %0, %1 offset:%2\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                : "=&v"(a0) : "v"(lds_a0), "n"(NEXT_OFF) : "memory");
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
        asm volatile(
            "v_dot4_i32_i8 %0, %6, %10, 0\n\t"
            "v_dot4_i32_i8 %1, %14, %10, 0\n\t"
            "v_dot4_i32_i8 %0, %7, %11, %0\n\t"
            "v_dot4_i32_i8 %1, %15, %11, %1\n\t"
            "v_dot4_i32_i8 %0, %8, %12, %0\n\t"
            "v_dot4_i32_i8 %1, %16, %12, %1\n\t"
            "v_dot4_i32_i8 %0, %9, %13, %0\n\t"
            "v_dot4_i32_i8 %1, %17, %13, %1\n\t"
            "v_add_u32_dpp %4, %4, %4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %5, %5, %5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_mul_f32 %2, %18, %20\n\t"
            "v_mul_f32 %3, %19, %20\n\t"
            "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(d0_1), "=&v"(d1_1), "=&v"(sc0), "=&v"(sc1),
              "+v"(d0_0), "+v"(d1_0)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(a1.x), "v"(a1.y), "v"(a1.z), "v"(a1.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w),
              "v"(sw0), "v"(sw1), "v"(sat));
        const int d0 = odd_lane ? d0_1 : d0_0;
        const int d1 = odd_lane ? d1_1 : d1_0;
        if (first) {
            fv[2 * T]     = (float)d0 * sc0;
            fv[2 * T + 1] = (float)d1 * sc1;
        } else {
            fv[2 * T]     = __builtin_fmaf((float)d0, sc0, fv[2 * T]);
            fv[2 * T + 1] = __builtin_fmaf((float)d1, sc1, fv[2 * T + 1]);
        }
        if constexpr (LOAD_S_HI) {
            const unsigned lds_s_hi = lds_s_lo ^ 16u;
            asm volatile("ds_read_b128 %0, %1 offset:0\n\t" : "=&v"(s4) : "v"(lds_s_hi) : "memory");
        }
        if constexpr (NEXT_OFF > 0) {
            asm volatile(
                "ds_read_b128 %0, %1 offset:%2\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                : "=&v"(a1) : "v"(lds_a1), "n"(NEXT_OFF) : "memory");
        }
        if constexpr (LOAD_S_HI) {
            // Keep s4.w live past s_waitcnt lgkmcnt(1) so RA cannot overlap a live VGPR with s4.w
            asm volatile("" :: "v"(s4.w));
        }
    };

    const float * sp = reinterpret_cast<const float *>(&s4);
    step_t(std::integral_constant<int, 0>{}, std::integral_constant<int, 2048>{},  std::false_type{}, sp[0]);
    step_t(std::integral_constant<int, 1>{}, std::integral_constant<int, 4096>{},  std::false_type{}, sp[1]);
    step_t(std::integral_constant<int, 2>{}, std::integral_constant<int, 6144>{},  std::false_type{}, sp[2]);
    step_t(std::integral_constant<int, 3>{}, std::integral_constant<int, 8192>{},  std::true_type{},  sp[3]);
    step_t(std::integral_constant<int, 4>{}, std::integral_constant<int, 10240>{}, std::false_type{}, sp[0]);
    step_t(std::integral_constant<int, 5>{}, std::integral_constant<int, 12288>{}, std::false_type{}, sp[1]);
    step_t(std::integral_constant<int, 6>{}, std::integral_constant<int, 0>{},     std::false_type{}, sp[2]);
}

template <int ZB, int NW = 4, int MIN_BLK = 1>
__global__ void __launch_bounds__(64 * NW, MIN_BLK) dff_vocab_gemv_ms(
        const unsigned char * __restrict__ a_vals, const float * __restrict__ a_scal, int NS,
        const char * __restrict__ wv, const __half * __restrict__ ws, int N,
        float * __restrict__ out, size_t out_z) {
    static_assert((ZB & 1) == 0, "ZB must be even for lane-paired dot");
    __shared__ uint4 lsa[ZB][DFF_P * 128];
    __shared__ float lsf[ZB][64 * 8];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int ny = (NS + ZB - 1) / ZB;
    const int zg = (int)blockIdx.x % ny;
    const int bx = (int)blockIdx.x / ny;
    const int nb = (int)gridDim.x / ny;
    const int z0 = zg * ZB;
    const int nz = min(ZB, NS - z0);
    for (int z = 0; z < nz; ++z) {
        const uint4 * av4 = reinterpret_cast<const uint4 *>(a_vals + (size_t)(z0 + z) * DFF_SG);
        const float * as = a_scal + (size_t)(z0 + z) * DFF_SS;
        for (int i = tid; i < DFF_P * 128; i += 64 * NW) lsa[z][i] = av4[i];
        for (int i = tid; i < DFF_P * 64; i += 64 * NW) {
            const int t = i >> 6, u = i & 63;
            const int ts = (z & 1) ? (t ^ 4) : t;
            lsf[z][u * 8 + ts] = as[(size_t)t * 64 + u];
        }
    }
    __syncthreads();

    const __amdgpu_buffer_rsrc_t rw = __builtin_amdgcn_make_buffer_rsrc(
        (void *)wv, (short)0, (int64_t)N * DFF_D, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
        (void *)ws, (short)0, (int64_t)N * 128, 0x00027000);
    const unsigned voff_l0 = (unsigned)(lane * 16);
    const unsigned soff_l0 = (unsigned)((lane >> 1) * 2);
    const int zi = lane & 1;
    const bool odd_lane = zi != 0;
    const unsigned lds_a0_base = (unsigned)(size_t)&lsa[0][lane];
    const unsigned lds_s_lo_base = (unsigned)(size_t)&lsf[zi][(lane >> 1) * 8 + zi * 4];
    const int np = (nz + 1) >> 1;

    struct WB { qz_v4u w0, w1; unsigned short sh0, sh1; };
    auto ld_c = [&](int r, int c_idx, WB & b) {
        const unsigned vo = (unsigned)(c_idx * 1024) + voff_l0;
        const unsigned so = (unsigned)(c_idx * 64) + soff_l0;
        const int r0 = min(r, N - 1);
        const int r1 = min(r + 1, N - 1);
        b.w0  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, (unsigned)r0 * (unsigned)DFF_D + vo, 0, 0));
        b.w1  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, (unsigned)r1 * (unsigned)DFF_D + vo, 0, 0));
        b.sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, (unsigned)r0 * 128u + so, 0, 0);
        b.sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, (unsigned)r1 * 128u + so, 0, 0);
    };

    for (int pr = bx * NW + wave; pr * 2 < N; pr += nb * NW) {
        const int r = pr * 2;
        WB cur, nxt;
        ld_c(r, 0, cur);
        ld_c(r, 1, nxt);
        const unsigned sh_cur = (unsigned)cur.sh0 | ((unsigned)cur.sh1 << 16);
        const unsigned sh_nxt = (unsigned)nxt.sh0 | ((unsigned)nxt.sh1 << 16);
        #pragma unroll 1
        for (int zp = 0; zp < np; ++zp) {
            float fv[16];
            const unsigned la0 = lds_a0_base + (unsigned)((2 * zp) * (DFF_P * 128 * 16));
            const unsigned la1 = la0 + (unsigned)(DFF_P * 128 * 16);
            const unsigned ls_lo = lds_s_lo_base + (unsigned)((2 * zp) * (64 * 8 * 4));
            const float sw0 = __half2float(__ushort_as_half((unsigned short)(sh_cur & 0xffffu)));
            const float sw1 = __half2float(__ushort_as_half((unsigned short)(sh_cur >> 16)));
            dff_isa_dot7x2_pair(cur.w0, cur.w1, sw0, sw1, la0, la1, ls_lo, odd_lane, fv, true);
            const float nw0 = __half2float(__ushort_as_half((unsigned short)(sh_nxt & 0xffffu)));
            const float nw1 = __half2float(__ushort_as_half((unsigned short)(sh_nxt >> 16)));
            dff_isa_dot7x2_pair(nxt.w0, nxt.w1, nw0, nw1, la0 + 64u * 16u, la1 + 64u * 16u,
                                ls_lo + 32u * 8u * 4u, odd_lane, fv, false);
            fv[14] = 0.f; fv[15] = 0.f;
            const float val = dff_tsum_even<16>(fv, lane);
            const int k = lane >> 2;
            const int z_out = z0 + 2 * zp + zi;
            if ((lane & 2) == 0 && k < 14 && z_out < NS) {
                const int vt = k >> 1, rr = r + (k & 1);
                if (rr < N) out[(size_t)z_out * out_z + (size_t)vt * N + rr] = val;
            }
        }
    }
}

// grid ((DFF_VOC_BLK+3)/4, DFF_P, NS), 4 waves/block (256 threads): each wave handles one
// chunk's exact top-32 of row blockIdx.y of stream blockIdx.z, in dff_vocab_gemv_top32's layout.
// 4 waves/block raises CU occupancy from 16 waves/CU (16-block/CU cap) to 32-40 waves/CU.
__global__ void __launch_bounds__(256) dff_logit_top32(
        const float * __restrict__ logits, float * __restrict__ pv, int * __restrict__ pi, int id0) {
    __shared__ float sc_v[4][DFF_TOP];
    __shared__ int   sc_i[4][DFF_TOP];
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int blk = blockIdx.x * 4 + wave;
    if (blk >= DFF_VOC_BLK) return;
    const int vt = blockIdx.y, z = blockIdx.z;
    const float * L = logits + ((size_t)z * DFF_P + vt) * DFF_VL;
    const int r0 = blk * DFF_VOC_RPB, r1 = min(r0 + DFF_VOC_RPB, DFF_VL);
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (r0 + lane < r1) { v = L[r0 + lane]; id = id0 + r0 + lane; }
    dff_bitonic64_desc(v, id, lane);

    int cnt = 0;
    auto flush = [&]() {
        if (lane >= DFF_TOP) {
            const int ci = lane - DFF_TOP;
            if (ci < cnt) { v = sc_v[wave][ci]; id = sc_i[wave][ci]; }
            else          { v = -INFINITY; id = 0x7fffffff; }
        }
        dff_bitonic64_desc(v, id, lane);
        cnt = 0;
    };

    for (int off = r0 + 64; off < r1; off += 64) {
        const float cutoff = __shfl(v, DFF_TOP - 1, 64);
        const int cutoff_id = __shfl(id, DFF_TOP - 1, 64);
        const int r = off + lane;
        const bool in_bounds = r < r1;
        const float val = in_bounds ? L[r] : -INFINITY;
        const int rid = id0 + r;
        const bool hit = in_bounds && dff_tk_better(val, rid, cutoff, cutoff_id);
        const uint64_t mask = __ballot(hit);
        if (!mask) continue;
        const int k = __popcll(mask);
        const int pos = __popcll(mask & ((1ULL << lane) - 1));
        if (cnt + k > DFF_TOP && cnt > 0) flush();
        if (k <= DFF_TOP) {
            if (hit) { sc_v[wave][cnt + pos] = val; sc_i[wave][cnt + pos] = rid; }
            cnt += k;
        } else {
            if (hit && pos < DFF_TOP) { sc_v[wave][pos] = val; sc_i[wave][pos] = rid; }
            cnt = DFF_TOP;
            flush();
            if (hit && pos >= DFF_TOP) { sc_v[wave][pos - DFF_TOP] = val; sc_i[wave][pos - DFF_TOP] = rid; }
            cnt = k - DFF_TOP;
        }
    }
    if (cnt > 0) flush();
    if (lane < DFF_TOP) {
        const size_t o = (size_t)z * DFF_P * DFF_TK_NCH * DFF_TOP + ((size_t)vt * DFF_TOP + lane) * DFF_VOC_BLK + blk;
        pv[o] = v;
        pi[o] = id;
    }
}

__device__ __forceinline__ void dff_tk_wave_best(float & v, int & i) {
    auto step_dpp = [&](float ov, int oi) {
        if (dff_tk_better(ov, oi, v, i)) { v = ov; i = oi; }
    };
    step_dpp(qz_dpp<0xB1>(v), __builtin_amdgcn_mov_dpp(i, 0xB1, 0xF, 0xF, false));
    step_dpp(qz_dpp<0x4E>(v), __builtin_amdgcn_mov_dpp(i, 0x4E, 0xF, 0xF, false));
    step_dpp(qz_dpp<0x124>(v), __builtin_amdgcn_mov_dpp(i, 0x124, 0xF, 0xF, false));
    step_dpp(qz_dpp<0x128>(v), __builtin_amdgcn_mov_dpp(i, 0x128, 0xF, 0xF, false));
    step_dpp(__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)),
             __builtin_amdgcn_ds_swizzle(i, 0x401F));
    step_dpp(__shfl_xor(v, 32, 64), __shfl_xor(i, 32, 64));
}

// Fast Stage B: Grid DFF_P (7), Block 256 (4 waves).
// Reduces DFF_VOC_BLK * 32 per-block sorted Top-32s -> exact shard Top-32 in ~4 us!
// Uses exact lower bound T_lb = 32nd-largest of {block[b][0] : b=0..NB-1} (guaranteed >= 32
// distinct elements >= T_lb!), then early-exits each block's sorted list as soon as < T_lb!
__global__ void __launch_bounds__(256) dff_top16_b(
        const float * __restrict__ pv, const int * __restrict__ pi,
        float * __restrict__ outv, int * __restrict__ outi,
        unsigned * __restrict__ peer_flag = nullptr,
        const df_round_meta * __restrict__ meta = nullptr,
        unsigned * __restrict__ done_ctr = nullptr) {
    {
        const int z = blockIdx.z;
        pv += (size_t)z * DFF_P * DFF_TK_NCH * DFF_TOP; pi += (size_t)z * DFF_P * DFF_TK_NCH * DFF_TOP;
        outv += (size_t)z * DFF_P * DFF_TOP; outi += (size_t)z * DFF_P * DFF_TOP;
        if (peer_flag) { peer_flag += z; meta += z; done_ctr += z; }
    }
    constexpr int TOT = DFF_VOC_BLK * DFF_TOP;
    constexpr int FILT_CAP = 1024;
    __shared__ float s_lb_v;
    __shared__ int   s_lb_i;
    __shared__ float s_lb2_v[4];
    __shared__ int   s_lb2_i[4];
    __shared__ int   s_n;
    __shared__ float s_fv[FILT_CAP];
    __shared__ int   s_fi[FILT_CAP];
    __shared__ float s_wtop_v[4][DFF_TOP];
    __shared__ int   s_wtop_i[4][DFF_TOP];

    const int row  = blockIdx.x;
    const int t    = threadIdx.x;
    const int wave = t >> 6;
    const int lane = t & 63;
    const float * rv = pv + (size_t)row * TOT;
    const int   * ri = pi + (size_t)row * TOT;

    // 1. Exact tight dual lower bound: max(32nd-largest of block[b][0], max_b(block[b][31]))!
    //    Handles BOTH frequency-clustered BPE blocks (hot block 0 -> high k=31!) and spread blocks!
    float k31_v = (t < DFF_VOC_BLK) ? rv[(DFF_TOP - 1) * DFF_VOC_BLK + t] : -INFINITY;
    int   k31_i = (t < DFF_VOC_BLK) ? ri[(DFF_TOP - 1) * DFF_VOC_BLK + t] : 0x7fffffff;
    dff_tk_wave_best(k31_v, k31_i);
    if (lane == 0) { s_lb2_v[wave] = k31_v; s_lb2_i[wave] = k31_i; }

    if (wave == 0) {
        float v = (lane < DFF_VOC_BLK) ? rv[lane] : -INFINITY;
        int  id = (lane < DFF_VOC_BLK) ? ri[lane] : 0x7fffffff;
        dff_bitonic64_desc(v, id, lane);
        for (int off = 64; off < DFF_VOC_BLK; off += DFF_TOP) {
            if (lane >= DFF_TOP) {
                const int b = off + (lane - DFF_TOP);
                if (b < DFF_VOC_BLK) { v = rv[b]; id = ri[b]; }
                else                 { v = -INFINITY; id = 0x7fffffff; }
            }
            dff_bitonic64_desc(v, id, lane);
        }
        if (lane == DFF_TOP - 1) { s_lb_v = v; s_lb_i = id; }
    }
    if (t == 0) s_n = 0;
    __syncthreads();

    if (t == 0) {
        float mv = s_lb_v; int mi = s_lb_i;
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            if (dff_tk_better(s_lb2_v[w], s_lb2_i[w], mv, mi)) { mv = s_lb2_v[w]; mi = s_lb2_i[w]; }
        s_lb_v = mv; s_lb_i = mi;
    }
    __syncthreads();

    const float lbv = s_lb_v;
    const int   lbi = s_lb_i;

    // 2. Scan each block's sorted list with early-exit as soon as < (lbv, lbi)!
    //    k-major layout: rv[k * DFF_VOC_BLK + t] is 100% contiguous coalesced across all 120 threads!
    if (t < DFF_VOC_BLK) {
        for (int k = 0; k < DFF_TOP; ++k) {
            const int idx = k * DFF_VOC_BLK + t;
            const float v = rv[idx];
            const int id = ri[idx];
            if (dff_tk_better(lbv, lbi, v, id)) break; // sorted descending -> done with this block!
            const int pos = atomicAdd(&s_n, 1);
            if (pos < FILT_CAP) { s_fv[pos] = v; s_fi[pos] = id; }
        }
    }
    __syncthreads();

    const int n_filt = s_n;
    const bool use_filt = (n_filt <= FILT_CAP);
    const int N = use_filt ? n_filt : TOT;
    const float * src_v = use_filt ? s_fv : rv;
    const int   * src_i = use_filt ? s_fi : ri;

    // 3. Fast path: if N <= 64 (common case!), Wave 0 sorts in ONE single bitonic-64 call!
    if (N <= 64) {
        if (wave == 0) {
            float v = (lane < N) ? src_v[lane] : -INFINITY;
            int  id = (lane < N) ? src_i[lane] : 0x7fffffff;
            dff_bitonic64_desc(v, id, lane);
            if (lane < DFF_TOP) {
                outv[(size_t)row * DFF_TOP + lane] = v;
                outi[(size_t)row * DFF_TOP + lane] = id;
            }
        }
    } else {
        // General path: 4 waves stream bitonic-64, then Wave 0 merges 128 -> 32
        float tv = -INFINITY;
        int ti = 0x7fffffff;
        const int base0 = wave * DFF_TOP;
        if (lane < DFF_TOP && base0 + lane < N) {
            tv = src_v[base0 + lane];
            ti = src_i[base0 + lane];
        }
        for (int off = 4 * DFF_TOP + wave * DFF_TOP; off < N; off += 4 * DFF_TOP) {
            if (lane >= DFF_TOP) {
                const int idx = off + (lane - DFF_TOP);
                if (idx < N) { tv = src_v[idx]; ti = src_i[idx]; }
                else         { tv = -INFINITY;  ti = 0x7fffffff; }
            }
            dff_bitonic64_desc(tv, ti, lane);
        }
        if (lane >= DFF_TOP) { tv = -INFINITY; ti = 0x7fffffff; }
        dff_bitonic64_desc(tv, ti, lane);
        if (lane < DFF_TOP) {
            s_wtop_v[wave][lane] = tv;
            s_wtop_i[wave][lane] = ti;
        }
        __syncthreads();
        if (wave == 0) {
            float v = (lane < DFF_TOP) ? s_wtop_v[0][lane] : s_wtop_v[1][lane - DFF_TOP];
            int  id = (lane < DFF_TOP) ? s_wtop_i[0][lane] : s_wtop_i[1][lane - DFF_TOP];
            dff_bitonic64_desc(v, id, lane);
            if (lane >= DFF_TOP) { v = s_wtop_v[2][lane - DFF_TOP]; id = s_wtop_i[2][lane - DFF_TOP]; }
            dff_bitonic64_desc(v, id, lane);
            if (lane >= DFF_TOP) { v = s_wtop_v[3][lane - DFF_TOP]; id = s_wtop_i[3][lane - DFF_TOP]; }
            dff_bitonic64_desc(v, id, lane);
            if (lane < DFF_TOP) {
                outv[(size_t)row * DFF_TOP + lane] = v;
                outi[(size_t)row * DFF_TOP + lane] = id;
            }
        }
    }

    if (peer_flag) {
        __syncthreads();
        if (t == 0) {
            __threadfence_system();
            const unsigned arrived = atomicAdd(done_ctr, 1u) + 1u;
            if (arrived == (unsigned)gridDim.x) {
                *done_ctr = 0u;
                dff_xsig_set(peer_flag, meta->tok);
            }
        }
    }
}

// =========================================================================
// 10. Single-Block Global Top-32 Merge + On-Device Conditional Selector (Card 0)
//     Grid: 1 block of 512 threads (32 candidates x 16 threads/candidate).
//     Waits for Card 1's top-32, merges 64 -> 32 per row, walks rows 0..6,
//     writes 7 final token IDs to out_ids[7] (+ normalized q to out_dist).
// =========================================================================
__device__ __forceinline__ double dff_keyed_gumbel(uint32_t seed, int64_t idx, int id) {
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

__global__ void __launch_bounds__(512) dff_merge_and_select(
        const float * __restrict__ v0, const int * __restrict__ i0,
        const float * __restrict__ v1, const int * __restrict__ i1,
        const unsigned * __restrict__ my_flag, const df_round_meta * __restrict__ meta, int * xerr,
        const float * __restrict__ gate,
        const char * __restrict__ pred_v, const __half * __restrict__ pred_s,
        const char * __restrict__ succ_v, const __half * __restrict__ succ_s,
        int * __restrict__ out_ids, df_draft_dist * __restrict__ out_dist) {
    {
        const int z = blockIdx.z;
        v0 += (size_t)z * DFF_P * DFF_TOP; i0 += (size_t)z * DFF_P * DFF_TOP;
        v1 += (size_t)z * DFF_P * DFF_TOP; i1 += (size_t)z * DFF_P * DFF_TOP;
        if (my_flag) my_flag += z;
        meta += z; gate += (size_t)z * DFF_P * DFF_RANK; out_ids += z * DFF_P;
        if (out_dist) out_dist += z;
    }
    __shared__ float  top_v[DFF_P][DFF_TOP];
    __shared__ int    top_i[DFF_P][DFF_TOP];
    __shared__ float  pg[DFF_RANK];
    __shared__ float  cand_score[DFF_TOP];
    __shared__ float  s_sc[DFF_TOP];
    __shared__ int    s_cid[DFF_TOP];
    __shared__ double s_wd[DFF_TOP];
    __shared__ double s_gumbel[DFF_TOP];
    __shared__ int    s_n;
    __shared__ int    cur_prev;

    const int tid  = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    if (tid == 0 && my_flag) dff_xwait(my_flag, meta->tok, xerr);
    __syncthreads();
    if (my_flag) __builtin_amdgcn_buffer_wbinvl1();

    // Parallel 64->32 bitonic merge across 7 waves (1 wave per row, 0.2 us!)
    if (wave < DFF_P) {
        const int r = wave;
        float v = (lane < DFF_TOP) ? v0[r * DFF_TOP + lane] : v1[r * DFF_TOP + (lane - DFF_TOP)];
        int  id = (lane < DFF_TOP) ? i0[r * DFF_TOP + lane] : i1[r * DFF_TOP + (lane - DFF_TOP)];
        dff_bitonic64_desc(v, id, lane);
        if (lane < DFF_TOP) {
            top_v[r][lane] = v;
            top_i[r][lane] = id;
        }
    }
    if (tid == 0) cur_prev = meta->anchor;
    __syncthreads();

    const int cand = tid >> 4;   // 0..31 (one candidate per 16 threads)
    const int lane16 = tid & 15; // 0..15 (16 dims each -> 256 dims total)

    for (int row = 0; row < DFF_P; ++row) {
        // Compute pg[256] = dequant(pred[cur_prev]) * gate[row]
        if (tid < DFF_RANK) {
            const int prev = cur_prev;
            const signed char pc = reinterpret_cast<const signed char *>(pred_v)[(size_t)prev * DFF_RANK + tid];
            const float ps = __half2float(pred_s[(size_t)prev * (DFF_RANK / 32) + (tid >> 5)]);
            pg[tid] = (float)pc * ps * gate[row * DFF_RANK + tid];
        }
        __syncthreads();

        // Evaluate all 32 candidates in parallel with vectorized 16B load + bit-exact per-elem scale!
        const int t = top_i[row][cand];
        const uint4 sv4 = reinterpret_cast<const uint4 *>(succ_v + (size_t)t * DFF_RANK)[lane16];
        const float ss_f = __half2float(succ_s[(size_t)t * (DFF_RANK / 32) + (lane16 >> 1)]);
        const float4 * pg4 = reinterpret_cast<const float4 *>(pg + lane16 * 16);
        const signed char * sb = reinterpret_cast<const signed char *>(&sv4);
        float dot = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 p = pg4[q];
            dot += p.x * ((float)sb[4 * q + 0] * ss_f);
            dot += p.y * ((float)sb[4 * q + 1] * ss_f);
            dot += p.z * ((float)sb[4 * q + 2] * ss_f);
            dot += p.w * ((float)sb[4 * q + 3] * ss_f);
        }
        // Reduce across 16 adjacent lanes (within a wave64: 4 DPP ops!)
        dot += qz_dpp<0xB1>(dot);
        dot += qz_dpp<0x4E>(dot);
        dot += qz_dpp<0x124>(dot);
        dot += qz_dpp<0x128>(dot);
        if (lane16 == 0) cand_score[cand] = top_v[row][cand] + dot;
        __syncthreads();

        if (meta->sampled && wave == 0) {
            float v = (lane < DFF_TOP) ? cand_score[lane] : -INFINITY;
            int  id = (lane < DFF_TOP) ? top_i[row][lane] : 0x7fffffff;
            dff_bitonic64_desc(v, id, lane);
            if (lane < DFF_TOP) { s_sc[lane] = v; s_cid[lane] = id; }
        }
        __syncthreads();

        if (tid == 0) {
            if (!meta->sampled) {
                // Keep exact top-16 greedy selector parity
                int best_k = 0;
                float best_s = cand_score[0];
                for (int k = 1; k < 16; ++k) {
                    if (cand_score[k] > best_s) { best_s = cand_score[k]; best_k = k; }
                }
                const int best_id = top_i[row][best_k];
                out_ids[row] = best_id;
                if (out_dist) {
                    float sum_e = 0.0f;
                    for (int k = 0; k < 16; ++k) sum_e += expf(cand_score[k] - best_s);
                    out_dist->picked_q[row] = 1.0f / sum_e;
                }
                cur_prev = best_id;
            } else {
                int n = DFF_TOP;
                const df_samp_cfg & sp = meta->smp;
                if (sp.temp <= 0.0f) {
                    n = 1;
                } else if (sp.q_unfiltered) {
                    const float inv_tq = 1.0f / (sp.temp * (sp.q_temp_scale > 0.0f ? sp.q_temp_scale : 1.0f));
                    for (int i = 0; i < n; ++i) s_sc[i] *= inv_tq;
                } else {
                    for (int oi = 0; oi < sp.n_order && n > 0; ++oi) {
                        switch (sp.order[oi]) {
                            case 2:
                                if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;
                                break;
                            case 3:
                                if (sp.top_p < 1.0f) {
                                    const float max_l = s_sc[0];
                                    float sum = 0.0f;
                                    for (int i = 0; i < n; ++i) { s_wd[i] = (double)expf(s_sc[i] - max_l); sum += (float)s_wd[i]; }
                                    float cum = 0.0f;
                                    int last = n;
                                    for (int i = 0; i < n; ++i) {
                                        cum += (float)s_wd[i] / sum;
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
                            case 7: {
                                const float tq = sp.temp * (sp.q_temp_scale > 0.0f ? sp.q_temp_scale : 1.0f);
                                for (int i = 0; i < n; ++i) s_sc[i] /= tq;
                                break;
                            }
                            default:
                                break;
                        }
                    }
                }
                if (n < 1) n = 1;
                s_n = n;
                out_dist->n[row] = n;
                if (n == 1) {
                    out_dist->ids[row * DFF_TOP] = s_cid[0];
                    out_dist->q[row * DFF_TOP] = 1.0f;
                    out_dist->picked_q[row] = 1.0f;
                    const int best_id = s_cid[0];
                    out_ids[row] = best_id;
                    cur_prev = best_id;
                }
            }
        }
        __syncthreads();
        if (meta->sampled && s_n > 1) {
            const int n = s_n;
            const df_samp_cfg & sp = meta->smp;
            if (tid < DFF_TOP) {
                const float max_l = s_sc[0];
                if (tid < n) {
                    s_wd[tid] = (double) expf(s_sc[tid] - max_l);
                    if (sp.keyed) {
                        const int64_t idx = (int64_t) meta->abs_pos + 1 + row;
                        s_gumbel[tid] = (double) (s_sc[tid] - max_l) + dff_keyed_gumbel(sp.seed, idx, s_cid[tid]);
                    }
                }
            }
            // All 32 threads are in wave 0 (lockstep); compiler barrier ensures s_wd/s_gumbel stores precede tid==0 reads.
            __builtin_amdgcn_wave_barrier();
            if (tid == 0) {
                double sum = 0.0;
                for (int i = 0; i < n; ++i) sum += s_wd[i];
                int picked = 0;
                if (sp.keyed) {
                    double best_v = -INFINITY;
                    for (int i = 0; i < n; ++i) {
                        const float qi = (float) (s_wd[i] / sum);
                        out_dist->ids[row * DFF_TOP + i] = s_cid[i];
                        out_dist->q[row * DFF_TOP + i] = qi;
                        const double v = s_gumbel[i];
                        if (v > best_v) { best_v = v; picked = i; }
                    }
                } else {
                    const double tgt = (double) sp.u[row] * sum;
                    double run = 0.0;
                    picked = n - 1;
                    bool found = false;
                    for (int i = 0; i < n; ++i) {
                        const float qi = (float) (s_wd[i] / sum);
                        out_dist->ids[row * DFF_TOP + i] = s_cid[i];
                        out_dist->q[row * DFF_TOP + i] = qi;
                        run += s_wd[i];
                        if (!found && run >= tgt) { picked = i; found = true; }
                    }
                }
                out_dist->picked_q[row] = out_dist->q[row * DFF_TOP + picked];
                const int best_id = s_cid[picked];
                out_ids[row] = best_id;
                cur_prev = best_id;
            }
            __syncthreads();
        }
    }
    if (tid == 0) __threadfence_system();
}
// Tiny 1-time RoPE (cos, sin) precompute for all 8 rows x 64 pairs (reused across all 5 layers!).
// Keeps F64 sincos() 100% out of dff_trunk_mega so the megakernel compiles with ZERO spills!
__global__ void __launch_bounds__(64) dff_rope_precomp(
        const double * __restrict__ inv_freq, const df_round_meta * __restrict__ meta,
        float2 * __restrict__ rope_cs) {
    { const int z = blockIdx.z; meta += z; rope_cs += z * DFF_SR; }
    const int row = blockIdx.x;
    const int r = threadIdx.x;
    const double theta = (double)(meta->abs_pos + row) * inv_freq[r];
    double sn_d, cs_d;
    sincos(theta, &sn_d, &cs_d);
    rope_cs[row * (DFF_HD / 2) + r] = make_float2((float)cs_d, (float)sn_d);
}

// =========================================================================
// 11. TP2 Fast Draft Engine Host Orchestrator
// =========================================================================
struct q4_df_fast {
    // a proposal's buffers: the solo ones (ns 1) or the batched set (stream z at z x stride)
    struct bufs {
        int ns = 1, fs = 1;   // streams; the flag / counter stride per site
        df_round_meta * meta_d = nullptr;
        float2 * rope_cs = nullptr;
        float * x = nullptr, * norm = nullptr, * coeff = nullptr, * q = nullptr, * k = nullptr, * v = nullptr;
        float * attn_part = nullptr, * part = nullptr, * gate = nullptr, * up = nullptr;
        unsigned char * aq = nullptr;
        float * as = nullptr, * sel_gate = nullptr, * tk_pv = nullptr, * tk_v = nullptr;
        int * tk_pi = nullptr, * tk_i = nullptr;
        float * peer_part[2] = {};
        float * peer_tk_v = nullptr;
        int * peer_tk_i = nullptr;
        unsigned * xflags = nullptr, * done_ctr = nullptr;
        int * xerr = nullptr, * out_ids_d = nullptr;
        df_draft_dist * out_dist_d = nullptr;
        const __half * const * ring_tab = nullptr;
        float * logits = nullptr;   // the batched vocab head's [NSB][P][VL]
    };
    static inline int card_of(int lc) { return (QZ_NC - 2) + lc; }
    static inline int dev_of(int lc) { return qz_dev_of(card_of(lc)); }
    struct card_state {
        qz_loader weights;
        hipStream_t st = nullptr;
        df_round_meta * meta_h = nullptr;
        df_round_meta * meta_d = nullptr;
        int * out_ids_h = nullptr;
        int * out_ids_d = nullptr;
        df_draft_dist * out_dist_h = nullptr;
        df_draft_dist * out_dist_d = nullptr;
        int * xerr = nullptr;
        int * xerr_h = nullptr;
        unsigned * done_ctr = nullptr;
        float2 * rope_cs = nullptr;

        // Layer activations
        float * x = nullptr;          // [8][2048]
        float * norm = nullptr;       // [8][2048]
        float * coeff = nullptr;      // [8][512]
        float * q = nullptr;          // [8][1024]
        float * k = nullptr;          // [8][128]
        float * v = nullptr;          // [8][128]
        float * attn_part = nullptr;  // [DFF_NSPL][64][130]
        float * part = nullptr;       // [8][2048] local partial
        float * gate = nullptr;       // [8][3072]
        float * up = nullptr;         // [8][3072]
        unsigned char * aq = nullptr; // [8][3072]
        float * as = nullptr;         // [8][96]

        // Vocab & selector buffers
        float * sel_gate = nullptr;   // [7][256] (card 0)
        float * tk_pv = nullptr;      // [7][122][16]
        int   * tk_pi = nullptr;      // [7][122][16]
        float * tk_v = nullptr;       // [7][16] (card 0 local)
        int   * tk_i = nullptr;       // [7][16] (card 0 local)

        // Cross-card mailboxes (uncached VRAM under P2P, pinned mapped under host link)
        float * peer_part[2] = {};    // double-buffered [8][2048] inbox on this card
        float * peer_tk_v = nullptr;  // [7][16] inbox on card 0
        int   * peer_tk_i = nullptr;  // [7][16] inbox on card 0
        unsigned * xflags = nullptr;  // [DFF_XSITES] inbox flags on this card

        // Cached tensor pointers
        struct layer_ptrs {
            const float * attn_norm, * attn_conv_base, * q_norm, * k_norm;
            const float * ffn_norm, * ffn_conv_base;
            const qz_dev_tensor * attn_conv_proj, * q, * k, * v, * o;
            const qz_dev_tensor * ffn_conv_proj, * gate, * up, * down;
        } ly[DFF_L] = {};
        const float * out_norm = nullptr;
        const qz_dev_tensor * sel_hidden = nullptr, * sel_pred = nullptr, * sel_succ = nullptr;

        // HIP graph state (keyed by nspl so split-K gridDim.x matches!)
        hipGraphExec_t graph[DFF_NSPL + 1] = {};

        // the batched proposal (propose_streams): its buffers, allocated on first use
        bufs bat;
        bool bat_on = false;
        df_round_meta * bat_meta_h = nullptr;
        const __half ** bat_ring_h = nullptr;   // [NSB][2]
        const __half ** bat_ring_d = nullptr;
        int * bat_ids_h = nullptr;
        df_draft_dist * bat_dist_h = nullptr;   // card 0: each stream's draft distribution
        hipGraphExec_t bat_graph[DFF_NSB + 1] = {};
        std::vector<void *> bat_dev, bat_x;
    } C[2];

    // graphs of the other rings (the batch slots'): the ring is a captured argument
    struct ring_graph { const void * ring; int nspl; hipGraphExec_t g[2]; };
    std::deque<ring_graph> ring_graphs;   // stable addresses
    const void * live_ring = nullptr;   // the ring C[c].graph[] were captured with
    hipGraphExec_t * graph_of(int c, const void * ring, int nspl) {
        if (!live_ring) live_ring = ring;
        if (ring == live_ring) return &C[c].graph[nspl];
        for (auto & e : ring_graphs) if (e.ring == ring && e.nspl == nspl) return &e.g[c];
        ring_graphs.push_back({ring, nspl, {nullptr, nullptr}});
        return &ring_graphs.back().g[c];
    }

    float eps = 1e-6f;
    int mask = 248077;
    unsigned xtok = 0;
    bool use_graphs = false;

    q4_df_fast() = default;
    q4_df_fast(const q4_df_fast &) = delete;
    q4_df_fast & operator=(const q4_df_fast &) = delete;

    ~q4_df_fast() {
        for (int c = 0; c < 2; ++c) {
            if (hipSetDevice(dev_of(c)) != hipSuccess) continue;
            auto & b = C[c];
            for (auto & g : b.graph) if (g) (void)hipGraphExecDestroy(g);
            for (auto & e : ring_graphs) if (e.g[c]) (void)hipGraphExecDestroy(e.g[c]);
            for (auto & g : b.bat_graph) if (g) (void)hipGraphExecDestroy(g);
            for (void * p : b.bat_dev) (void)qz_dfree(p);
            for (void * p : b.bat_x) (void)qz_xfree(p);
            if (b.bat_meta_h) (void)hipHostFree(b.bat_meta_h);
            if (b.bat_ring_h) (void)hipHostFree(b.bat_ring_h);
            if (b.bat_ids_h) (void)hipHostFree(b.bat_ids_h);
            if (b.bat_dist_h) (void)hipHostFree(b.bat_dist_h);
            if (b.st) (void)hipStreamDestroy(b.st);
            if (b.meta_h) (void)hipHostFree(b.meta_h);
            if (b.out_ids_h) (void)hipHostFree(b.out_ids_h);
            if (b.out_dist_h) (void)hipHostFree(b.out_dist_h);
            if (b.xerr_h) (void)hipHostFree(b.xerr_h);
            void * devs[] = {b.meta_d, b.done_ctr, b.rope_cs,
                             b.x, b.norm, b.coeff, b.q, b.k, b.v, b.attn_part,
                             b.part, b.gate, b.up, b.aq, b.as,
                             b.sel_gate, b.tk_pv, b.tk_pi, b.tk_v, b.tk_i};
            for (void * p : devs) if (p) (void)qz_dfree(p);
            void * xbufs[] = {b.peer_part[0], b.peer_part[1], b.peer_tk_v, b.peer_tk_i, b.xflags};
            for (void * p : xbufs) if (p) (void)qz_xfree(p);
            for (const auto & t : b.weights.ts) {
                if (t.vals) (void)qz_dfree(t.vals);
                if (t.scal) (void)qz_dfree(t.scal);
            }
        }
    }

    static std::string layer_name(int il, const char * tail) {
        return "blk." + std::to_string(il) + "." + tail;
    }

    static void set_policy(qz_loader & L, int card, bool load_kv) {
        L.skip = [card, load_kv](const char * name) {
            const std::string_view k(name);
            if (k == "fc.weight" || k == "enc.output_norm.weight") return true;
            if (k == "output_norm.weight") return false;
            if (k.compare(0, 9, "selector_") == 0) return card != 0; // card 0 only
            if (k.compare(0, 4, "blk.") != 0) return true;
            if (!load_kv) {
                if (k.size() >= 14 && (k.substr(k.size() - 14) == ".attn_k.weight" ||
                                       k.substr(k.size() - 14) == ".attn_v.weight"))
                    return true;
                if (k.size() >= 19 && k.substr(k.size() - 19) == ".attn_k_norm.weight")
                    return true;
            }
            return false;
        };
        L.slice = [](const char * name, int c, int64_t, qz_slice & s) {
            const std::string_view k(name);
            auto ends = [&](const char * suf) {
                const size_t n = strlen(suf);
                return k.size() >= n && k.substr(k.size() - n) == suf;
            };
            if (ends(".attn_q.weight")) {
                s.rows.resize(DFF_HQL * DFF_HD);
                std::iota(s.rows.begin(), s.rows.end(), c * DFF_HQL * DFF_HD);
                return true;
            }
            if (ends(".attn_k.weight") || ends(".attn_v.weight")) {
                s.rows.resize(DFF_HD);
                std::iota(s.rows.begin(), s.rows.end(), c * DFF_HD);
                return true;
            }
            if (ends(".attn_output.weight")) {
                const int nb = (DFF_HQL * DFF_HD) / 32; // 32 Q8 blocks/card
                s.cols.resize(nb);
                std::iota(s.cols.begin(), s.cols.end(), c * nb);
                return true;
            }
            if (ends(".ffn_gate.weight") || ends(".ffn_up.weight")) {
                s.rows.resize(DFF_FFL);
                std::iota(s.rows.begin(), s.rows.end(), c * DFF_FFL);
                return true;
            }
            if (ends(".ffn_down.weight")) {
                const int nb = DFF_FFL / 32; // 96 Q8 blocks/card
                s.cols.resize(nb);
                std::iota(s.cols.begin(), s.cols.end(), c * nb);
                return true;
            }
            return false;
        };
    }

    static bool estimate(const qz_gguf & g, double (&bytes)[2], bool load_kv = false) {
        for (int c = 0; c < 2; ++c) {
            qz_loader L;
            set_policy(L, c, load_kv);
            if (!L.plan(g, c)) return false;
            const size_t act =
                (size_t)(DFF_T * (2 * DFF_D + DFF_DYN + DFF_HQL * DFF_HD + 2 * DFF_HD + DFF_D + 2 * DFF_FFL)
                         + DFF_NSPL * DFF_NQV * DFF_PW
                         + DFF_P * DFF_VL + DFF_P * DFF_TK_NCH * DFF_TOP * 2 + DFF_P * DFF_RANK) * sizeof(float)
                + (size_t)DFF_T * DFF_FFL * (1 + sizeof(float) / 32)
                + (size_t)2 * DFF_T * DFF_D * sizeof(float);
            bytes[c] += (double)L.need_bytes + (double)act;
        }
        return true;
    }

    bool load(const char * path, const qz_gguf & g, bool load_kv,
              const qz_dev_tensor * const (*ext_k)[DFF_L] = nullptr,
              const qz_dev_tensor * const (*ext_v)[DFF_L] = nullptr,
              const float * const (*ext_kn)[DFF_L] = nullptr) {
        eps = g.f32("dflash.attention.layer_norm_rms_epsilon");
        mask = g.u32("tokenizer.ggml.mask_token_id");
        for (int c = 0; c < 2; ++c) {
            if (hipSetDevice(dev_of(c)) != hipSuccess) return false;
            auto & b = C[c];
            set_policy(b.weights, c, load_kv);
            if (!b.weights.load(path, g, dev_of(c), c)) return false;
            if (hipStreamCreateWithFlags(&b.st, hipStreamNonBlocking) != hipSuccess) return false;
            if (hipHostMalloc(&b.meta_h, sizeof(df_round_meta), hipHostMallocPortable) != hipSuccess) return false;
            if (hipHostMalloc(&b.xerr_h, sizeof(int), hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) return false;
            if (hipHostGetDevicePointer(reinterpret_cast<void **>(&b.xerr), b.xerr_h, 0) != hipSuccess) return false;
            *b.xerr_h = 0;
            if (c == 0) {
                if (hipHostMalloc(&b.out_ids_h, DFF_P * sizeof(int), hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) return false;
                if (hipHostGetDevicePointer(reinterpret_cast<void **>(&b.out_ids_d), b.out_ids_h, 0) != hipSuccess) return false;
                if (hipHostMalloc(&b.out_dist_h, sizeof(df_draft_dist), hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) return false;
                if (hipHostGetDevicePointer(reinterpret_cast<void **>(&b.out_dist_d), b.out_dist_h, 0) != hipSuccess) return false;
            }

            auto dalloc = [&](auto ** p, size_t n, const char * tag) -> bool {
                return qz_dmalloc(p, n * sizeof(**p), tag) == hipSuccess;
            };
            if (!dalloc(&b.meta_d, 1, "df_fast meta") ||
                !dalloc(&b.done_ctr, 2 * DFF_L + 2, "df_fast ctr") ||
                !dalloc(&b.rope_cs, (size_t)DFF_T * (DFF_HD / 2), "df_fast rope") ||
                !dalloc(&b.x, (size_t)DFF_T * DFF_D, "df_fast act") ||
                !dalloc(&b.norm, (size_t)DFF_T * DFF_D, "df_fast act") ||
                !dalloc(&b.coeff, (size_t)DFF_T * DFF_DYN, "df_fast act") ||
                !dalloc(&b.q, (size_t)DFF_T * DFF_HQL * DFF_HD, "df_fast act") ||
                !dalloc(&b.k, (size_t)DFF_T * DFF_HD, "df_fast act") ||
                !dalloc(&b.v, (size_t)DFF_T * DFF_HD, "df_fast act") ||
                !dalloc(&b.attn_part, (size_t)DFF_NSPL * DFF_NQV * DFF_PW, "df_fast attn") ||
                !dalloc(&b.part, (size_t)DFF_T * DFF_D, "df_fast act") ||
                !dalloc(&b.gate, (size_t)DFF_T * DFF_FFL, "df_fast act") ||
                !dalloc(&b.up, (size_t)DFF_T * DFF_FFL, "df_fast act") ||
                !dalloc(&b.aq, (size_t)DFF_T * DFF_FFL, "df_fast aq") ||
                !dalloc(&b.as, (size_t)DFF_T * (DFF_FFL / 32), "df_fast as") ||
                !dalloc(&b.tk_pv, (size_t)DFF_P * DFF_TK_NCH * DFF_TOP, "df_fast topk") ||
                !dalloc(&b.tk_pi, (size_t)DFF_P * DFF_TK_NCH * DFF_TOP, "df_fast topk"))
                return false;
            if (hipMemset(b.done_ctr, 0, (2 * DFF_L + 2) * sizeof(unsigned)) != hipSuccess) return false;
            if (c == 0) {
                if (!dalloc(&b.sel_gate, (size_t)DFF_P * DFF_RANK, "df_fast sel") ||
                    !dalloc(&b.tk_v, (size_t)DFF_P * DFF_TOP, "df_fast topk") ||
                    !dalloc(&b.tk_i, (size_t)DFF_P * DFF_TOP, "df_fast topk"))
                    return false;
                if (qz_xalloc((void **)&b.peer_tk_v, (size_t)DFF_P * DFF_TOP * sizeof(float), card_of(c), "df_fast xtkv") != hipSuccess ||
                    qz_xalloc((void **)&b.peer_tk_i, (size_t)DFF_P * DFF_TOP * sizeof(int), card_of(c), "df_fast xtki") != hipSuccess)
                    return false;
            }
            for (int p = 0; p < 2; ++p)
                if (qz_xalloc((void **)&b.peer_part[p], (size_t)DFF_T * DFF_D * sizeof(float), card_of(c), "df_fast xpart") != hipSuccess)
                    return false;
            if (qz_xalloc((void **)&b.xflags, DFF_XSITES * sizeof(unsigned), card_of(c), "df_fast xflags") != hipSuccess)
                return false;

            // Bind tensor pointers
            b.out_norm = static_cast<const float *>(b.weights.get("output_norm.weight")->vals);
            if (c == 0) {
                b.sel_hidden = b.weights.get("selector_hidden.weight");
                b.sel_pred   = b.weights.get("selector_predecessor.weight");
                b.sel_succ   = b.weights.get("selector_successor.weight");
            }
            for (int il = 0; il < DFF_L; ++il) {
                auto & lp = b.ly[il];
                auto get = [&](const char * tail) { return b.weights.get(layer_name(il, tail).c_str()); };
                lp.attn_norm      = static_cast<const float *>(get("attn_norm.weight")->vals);
                lp.attn_conv_base = static_cast<const float *>(get("attn_conv_base")->vals);
                lp.q_norm         = static_cast<const float *>(get("attn_q_norm.weight")->vals);
                lp.k_norm         = load_kv ? static_cast<const float *>(get("attn_k_norm.weight")->vals) : ext_kn[c][il];
                lp.ffn_norm       = static_cast<const float *>(get("ffn_norm.weight")->vals);
                lp.ffn_conv_base  = static_cast<const float *>(get("ffn_conv_base")->vals);
                lp.attn_conv_proj = get("attn_conv_proj.weight");
                lp.q              = get("attn_q.weight");
                lp.k              = load_kv ? get("attn_k.weight") : ext_k[c][il];
                lp.v              = load_kv ? get("attn_v.weight") : ext_v[c][il];
                lp.o              = get("attn_output.weight");
                lp.ffn_conv_proj  = get("ffn_conv_proj.weight");
                lp.gate           = get("ffn_gate.weight");
                lp.up             = get("ffn_up.weight");
                lp.down           = get("ffn_down.weight");
            }
        }
        return true;
    }

    static int choose_nspl(int total) {
        if (total <= 64) return 1;
        int n = (total + 63) / 64;
        if (n > DFF_NSPL) n = DFF_NSPL;
        return n;
    }

    bufs solo_bufs(int c) {
        auto & b = C[c];
        bufs B;
        B.meta_d = b.meta_d; B.rope_cs = b.rope_cs; B.x = b.x; B.norm = b.norm; B.coeff = b.coeff;
        B.q = b.q; B.k = b.k; B.v = b.v; B.attn_part = b.attn_part; B.part = b.part; B.gate = b.gate; B.up = b.up;
        B.aq = b.aq; B.as = b.as; B.sel_gate = b.sel_gate; B.tk_pv = b.tk_pv; B.tk_pi = b.tk_pi; B.tk_v = b.tk_v; B.tk_i = b.tk_i;
        B.peer_part[0] = b.peer_part[0]; B.peer_part[1] = b.peer_part[1]; B.peer_tk_v = b.peer_tk_v; B.peer_tk_i = b.peer_tk_i;
        B.xflags = b.xflags; B.done_ctr = b.done_ctr; B.xerr = b.xerr; B.out_ids_d = b.out_ids_d; B.out_dist_d = b.out_dist_d;
        return B;
    }

    // Enqueue one card's entire draft round on stream st (used for both direct launch & graph capture).
    hipError_t enqueue_card(int c, int nspl,
                            const char * emb_v, const __half * emb_s,
                            const char * out_v, const __half * out_s,
                            const double * inv_freq,
                            const __half * ring_k, const __half * ring_v) {
        const bufs B = solo_bufs(c), P = solo_bufs(1 - c);
        return enqueue_bufs(c, B, P, nspl, emb_v, emb_s, out_v, out_s, inv_freq, ring_k, ring_v);
    }

    hipError_t enqueue_bufs(int c, const bufs & B, const bufs & P, int nspl,
                            const char * emb_v, const __half * emb_s,
                            const char * out_v, const __half * out_s,
                            const double * inv_freq,
                            const __half * ring_k, const __half * ring_v) {
        const auto & b = C[c];   // weights
        hipStream_t st = b.st;
        const int NS = B.ns;
        const dim3 gT(DFF_T, 1, NS);

        // 0. Precompute RoPE (cos, sin) ONCE for all 5 layers!
        dff_rope_precomp<<<gT, DFF_HD / 2, 0, st>>>(inv_freq, B.meta_d, B.rope_cs);

        // 1. Embed + Layer 0 attn_norm + quant
        dff_embed_norm_quant<<<gT, 256, 0, st>>>(
            emb_v, emb_s, B.meta_d, mask, b.ly[0].attn_norm, eps,
            B.x, B.norm, B.aq, B.as);

        constexpr int NW = 4;
        auto make_seg = [](const qz_dev_tensor * t, float * y, int b0) -> dff_seg {
            return {static_cast<const char *>(t->vals), static_cast<const __half *>(t->scal), y, (int)t->ne1, b0};
        };
        auto launch_gemv64 = [&](const dff_segs & G, int ngr, int solo_blk) {
            if (NS > 1) {
                if (NS <= 2) {
                    const int nb = min((ngr + 15) / 16, 60);
                    dff_gemv_isa8x2_ms<2, 16, 64, 1, true><<<nb, 1024, 0, st>>>(B.aq, B.as, DFF_D, G, ngr, NS);
                } else if (ngr <= 256) {
                    const int ny = (NS + 3) / 4;
                    const int nb = min((ngr + 7) / 8, 60 / ny);
                    dff_gemv_isa8x2_ms<4, 8, 64, 1, false><<<nb * ny, 512, 0, st>>>(B.aq, B.as, DFF_D, G, ngr, NS);
                } else {
                    const int ny = (NS + 3) / 4;
                    const int nb = min((ngr + 11) / 12, 60 / ny);
                    dff_gemv_isa8x2_ms<4, 12, 64, 1, false><<<nb * ny, 768, 0, st>>>(B.aq, B.as, DFF_D, G, ngr, NS);
                }
            } else {
                dff_gemv_isa8x2<4, 64, 0, 3, true><<<solo_blk * NS, 256, 0, st>>>(B.aq, B.as, DFF_D, G, ngr, NS);
            }
        };

        int site = 0;
        for (int il = 0; il < DFF_L; ++il) {
            const auto & lp = b.ly[il];
            const size_t plane = (size_t)DFF_WIN * DFF_HD;

            // 2. Attn conv_proj: K=2048 (NU=64), N=512 -> ISA 8x2
            {
                dff_segs G{{make_seg(lp.attn_conv_proj, B.coeff, 0)}, 1};
                const int ngr = (DFF_DYN + 1) / 2;
                launch_gemv64(G, ngr, (ngr + NW - 1) / NW);
            }

            // 3. Fused attn conv_in + quant
            dff_conv_in_quant<<<gT, 256, 0, st>>>(B.norm, B.coeff, lp.attn_conv_base, B.aq, B.as);

            // 4. Fused QKV: K=2048 (NU=64), N=1280 -> ISA 8x2
            {
                const int b0 = 0;
                const int b1 = b0 + (DFF_HQL * DFF_HD) / 2;
                const int b2 = b1 + DFF_HD / 2;
                const int ngr = b2 + DFF_HD / 2;
                dff_segs G{{make_seg(lp.q, B.q, b0), make_seg(lp.k, B.k, b1), make_seg(lp.v, B.v, b2)}, 3};
                launch_gemv64(G, ngr, (ngr + NW - 1) / NW);
            }

            // 5. Fused Q/K norm + precomputed RoPE
            dff_qk_norm_rope<<<dim3(DFF_HQL + 1, DFF_T, NS), 64, 0, st>>>(
                B.q, lp.q_norm, B.k, lp.k_norm, B.rope_cs, eps);

            // 6. Split-K GQA Sliding-Window FlashAttention + Merge-Quant
            dff_attn_split<<<dim3(nspl, 2, NS), 256, 0, st>>>(
                B.q, B.k, B.v, ring_k ? ring_k + il * plane : nullptr, ring_v ? ring_v + il * plane : nullptr, B.meta_d, B.attn_part,
                B.ring_tab, il * plane);
            dff_attn_merge_quant<<<dim3(DFF_HQL, DFF_T, NS), 128, 0, st>>>(
                B.attn_part, B.meta_d, B.aq, B.as);

            // 7. Attn Output (K=1024, NU=32, N=2048) -> ISA 8x2 + FP32 coalesced P2P copy (bit-identical!)
            {
                const int pb = site & 1;
                dff_segs G{{make_seg(lp.o, B.part, 0)}, 1};
                const int ngr = (DFF_D + 1) / 2;
                if (NS > 1) {
                    const int ny = (NS + 3) / 4;
                    const int nb = min((ngr + 15) / 16, 60 / ny);
                    dff_gemv_isa8x2_ms<4, 16, 32, 1, true><<<nb * ny, 1024, 0, st>>>(
                        B.aq, B.as, DFF_HQL * DFF_HD, G, ngr, NS);
                } else {
                    dff_gemv_isa8x2<4, 32, 0, 4, false><<<(256) * NS, 256, 0, st>>>(
                        B.aq, B.as, DFF_HQL * DFF_HD, G, ngr, NS);
                }
                constexpr int N4 = (DFF_T * DFF_D) / 4;
                dff_pcopy4_xflag<<<dim3(1, 1, NS), 512, 0, st>>>(
                    reinterpret_cast<float4 *>(P.peer_part[pb]),
                    reinterpret_cast<const float4 *>(B.part), N4,
                    P.xflags + site * B.fs, B.meta_d);
                // 8. Fused All-Reduce + attn_conv_out + residual + ffn_norm + quant
                dff_xadd_conv_out_norm_quant<<<gT, 256, 0, st>>>(
                    B.part, B.peer_part[pb],
                    B.xflags + site * B.fs, B.meta_d, B.xerr,
                    B.coeff, lp.attn_conv_base, B.x, lp.ffn_norm, eps,
                    B.norm, B.aq, B.as, false);
                ++site;
            }

            // 9. FFN conv_proj: K=2048 (NU=64), N=512 -> ISA 8x2
            {
                dff_segs G{{make_seg(lp.ffn_conv_proj, B.coeff, 0)}, 1};
                const int ngr = (DFF_DYN + 1) / 2;
                launch_gemv64(G, ngr, (ngr + NW - 1) / NW);
            }

            // 10. Fused FFN conv_in + quant
            dff_conv_in_quant<<<gT, 256, 0, st>>>(B.norm, B.coeff, lp.ffn_conv_base, B.aq, B.as);

            // 11. Fused FFN Gate + Up: K=2048 (NU=64), N=6144 -> ISA 8x2 DB=true, 180 blocks x 256 threads (12 waves/CU!)
            {
                const int b0 = 0;
                const int b1 = DFF_FFL / 2;
                const int ngr = b1 + DFF_FFL / 2;
                dff_segs G{{make_seg(lp.gate, B.gate, b0), make_seg(lp.up, B.up, b1)}, 2};
                launch_gemv64(G, ngr, 180);
            }

            // 12. Fused SwiGLU + quant (3072 elems/row)
            dff_swiglu_quant<<<NS * DFF_T * (DFF_FFL / 256), 256, 0, st>>>(B.gate, B.up, B.aq, B.as);

            // 13. FFN Down (K=3072, NU=96, N=2048) -> ISA 8x2 DB=false (v=60, 16 waves/CU!) + FP32 P2P copy!
            {
                const int pb = site & 1;
                dff_segs G{{make_seg(lp.down, B.part, 0)}, 1};
                const int ngr = (DFF_D + 1) / 2;
                if (NS > 1) {
                    const int ny = (NS + 1) / 2;
                    const int nb = min((ngr + 15) / 16, 60 / ny);
                    dff_gemv_isa8x2_ms<2, 16, 96, 1, true><<<nb * ny, 1024, 0, st>>>(
                        B.aq, B.as, DFF_FFL, G, ngr, NS);
                } else {
                    dff_gemv_isa8x2<8, 96, 0, 2, false><<<(120) * NS, 512, 0, st>>>(
                        B.aq, B.as, DFF_FFL, G, ngr, NS);
                }
                constexpr int N4 = (DFF_T * DFF_D) / 4;
                dff_pcopy4_xflag<<<dim3(1, 1, NS), 512, 0, st>>>(
                    reinterpret_cast<float4 *>(P.peer_part[pb]),
                    reinterpret_cast<const float4 *>(B.part), N4,
                    P.xflags + site * B.fs, B.meta_d);
                // 14. Fused All-Reduce + ffn_conv_out + residual + (next attn_norm OR final output_norm) + quant
                const bool is_final = (il + 1 == DFF_L);
                const float * next_nw = is_final ? b.out_norm : b.ly[il + 1].attn_norm;
                dff_xadd_conv_out_norm_quant<<<gT, 256, 0, st>>>(
                    B.part, B.peer_part[pb],
                    B.xflags + site * B.fs, B.meta_d, B.xerr,
                    B.coeff, lp.ffn_conv_base, B.x, next_nw, eps,
                    is_final ? nullptr : B.norm, B.aq, B.as, is_final);
                ++site;
            }
        }

        if (prof_live) (void) hipEventRecord(prof_ev[1], st);
        // Multi-stream vocab head for NS >= 2 (one stream: the fused head)
        const bool split_vocab = NS > 1 && B.logits;
        if (prof_live) prof_split_vocab = split_vocab;
        if (split_vocab) {
            const int zb = NS <= 2 ? 2 : 4;   // streams a block
            const auto gemv = [&](const char * wv, const __half * ws, int N, float * out, size_t oz, int nb_cap) {
                if (zb >= 4) {
                    const int ny = (NS + 3) / 4;
                    const int nblks = nb_cap > 0 ? min(nb_cap, (N / 2 + 15) / 16) : 60 / ny;
                    dff_vocab_gemv_ms<4, 16, 1><<<nblks * ny, 1024, 0, st>>>(B.aq, B.as, NS, wv, ws, N, out, oz);
                } else {
                    const int ny = (NS + 1) / 2;
                    const int nblks = nb_cap > 0 ? min(nb_cap, (N / 2 + 7) / 8) : 120 / ny;
                    dff_vocab_gemv_ms<2, 8, 2><<<nblks * ny, 512, 0, st>>>(B.aq, B.as, NS, wv, ws, N, out, oz);
                }
            };
            gemv(out_v, out_s, DFF_VL, B.logits, (size_t)DFF_P * DFF_VL, 0);
            if (c == 0)
                gemv(static_cast<const char *>(b.sel_hidden->vals), static_cast<const __half *>(b.sel_hidden->scal),
                     DFF_RANK, B.sel_gate, (size_t)DFF_P * DFF_RANK, DFF_RANK / 16);
            if (prof_live) (void) hipEventRecord(prof_ev[4], st);
            dff_logit_top32<<<dim3((DFF_VOC_BLK + 3) / 4, DFF_P, NS), 256, 0, st>>>(B.logits, B.tk_pv, B.tk_pi, c * DFF_VL);
        } else {
            // 15. Fused Vocab Head ISA GEMV + Per-Block Top-32 (180 blocks x 256 threads = 12 waves/CU = 3 waves/SIMD!)
            dff_vocab_gemv_top32<<<DFF_VOC_BLK * NS, 256, 0, st>>>(
                B.aq, B.as, out_v, out_s,
                c == 0 ? static_cast<const char *>(b.sel_hidden->vals) : nullptr,
                c == 0 ? static_cast<const __half *>(b.sel_hidden->scal) : nullptr,
                c == 0 ? B.sel_gate : nullptr,
                B.tk_pv, B.tk_pi, c * DFF_VL, NS);
        }
        if (prof_live) (void) hipEventRecord(prof_ev[2], st);

        // 16. Fast Stage-B Top-32 merge (180 * 32 -> 32 per row)
        if (c == 1) {
            dff_top16_b<<<dim3(DFF_P, 1, NS), 256, 0, st>>>(
                B.tk_pv, B.tk_pi, P.peer_tk_v, P.peer_tk_i,
                P.xflags + site * B.fs, B.meta_d, B.done_ctr + site * B.fs);
        } else {
            dff_top16_b<<<dim3(DFF_P, 1, NS), 256, 0, st>>>(B.tk_pv, B.tk_pi, B.tk_v, B.tk_i);
            // 17. Global Top-32 merge + conditional selector on card 0 (writes directly to mapped host memory!)
            dff_merge_and_select<<<dim3(1, 1, NS), 512, 0, st>>>(
                B.tk_v, B.tk_i, B.peer_tk_v, B.peer_tk_i,
                B.xflags + site * B.fs, B.meta_d, B.xerr,
                B.sel_gate,
                static_cast<const char *>(b.sel_pred->vals), static_cast<const __half *>(b.sel_pred->scal),
                static_cast<const char *>(b.sel_succ->vals), static_cast<const __half *>(b.sel_succ->scal),
                B.out_ids_d, B.out_dist_d);
        }
        return hipGetLastError();
    }

    // QZ_DF_PROF: the batched pass timed on card 0 (direct launches): layers, vocab, select
    hipEvent_t prof_ev[5] = {};
    bool prof_live = false;
    bool prof_split_vocab = false;
    double prof_ms[DFF_NSB + 1][4] = {};
    int prof_n[DFF_NSB + 1] = {};

    bool bat_init() {
        for (int c = 0; c < 2; ++c) {
            auto & b = C[c];
            if (b.bat_on) continue;
            if (hipSetDevice(dev_of(c)) != hipSuccess) return false;
            bufs & B = b.bat;
            B.ns = DFF_NSB; B.fs = DFF_NSB;
            constexpr size_t N = DFF_NSB;
            auto dal = [&](auto ** p, size_t n) -> bool {
                if (qz_dmalloc(p, n * sizeof(**p), "df_fast batch") != hipSuccess) return false;
                b.bat_dev.push_back((void *) *p);
                return hipMemset(*p, 0, n * sizeof(**p)) == hipSuccess;
            };
            auto xal = [&](auto ** p, size_t n) -> bool {
                if (qz_xalloc((void **) p, n * sizeof(**p), card_of(c), "df_fast batch x") != hipSuccess) return false;
                b.bat_x.push_back((void *) *p);
                return true;
            };
            bool ok = dal(&B.meta_d, N) && dal(&B.rope_cs, N * DFF_SR) && dal(&B.x, N * DFF_SX) && dal(&B.norm, N * DFF_SX) &&
                      dal(&B.coeff, N * DFF_SC) && dal(&B.q, N * DFF_SQ) && dal(&B.k, N * DFF_SK) && dal(&B.v, N * DFF_SK) &&
                      dal(&B.attn_part, N * DFF_NSPL * DFF_NQV * DFF_PW) && dal(&B.part, N * DFF_SX) &&
                      dal(&B.gate, N * DFF_SG) && dal(&B.up, N * DFF_SG) && dal(&B.aq, N * DFF_SG) && dal(&B.as, N * DFF_SS) &&
                      dal(&B.tk_pv, N * DFF_P * DFF_TK_NCH * DFF_TOP) && dal(&B.tk_pi, N * DFF_P * DFF_TK_NCH * DFF_TOP) &&
                      dal(&B.done_ctr, N * (2 * DFF_L + 2)) && dal(&b.bat_ring_d, N * 2) &&
                      dal(&B.logits, N * DFF_P * DFF_VL) &&
                      xal(&B.peer_part[0], N * DFF_SX) && xal(&B.peer_part[1], N * DFF_SX) && xal(&B.xflags, N * DFF_XSITES);
            if (ok && c == 0)
                ok = dal(&B.sel_gate, N * DFF_P * DFF_RANK) && dal(&B.tk_v, N * DFF_P * DFF_TOP) && dal(&B.tk_i, N * DFF_P * DFF_TOP) &&
                     xal(&B.peer_tk_v, N * DFF_P * DFF_TOP) && xal(&B.peer_tk_i, N * DFF_P * DFF_TOP);
            if (!ok) return false;
            if (hipHostMalloc(&b.bat_meta_h, N * sizeof(df_round_meta), hipHostMallocPortable) != hipSuccess) return false;
            if (hipHostMalloc(&b.bat_ring_h, N * 2 * sizeof(void *), hipHostMallocPortable) != hipSuccess) return false;
            B.xerr = b.xerr;
            B.ring_tab = b.bat_ring_d;
            if (c == 0) {
                if (hipHostMalloc(&b.bat_ids_h, N * DFF_P * sizeof(int), hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) return false;
                if (hipHostGetDevicePointer(reinterpret_cast<void **>(&B.out_ids_d), b.bat_ids_h, 0) != hipSuccess) return false;
                if (hipHostMalloc(&b.bat_dist_h, N * sizeof(df_draft_dist), hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) return false;
                if (hipHostGetDevicePointer(reinterpret_cast<void **>(&B.out_dist_d), b.bat_dist_h, 0) != hipSuccess) return false;
            }
            if (hipDeviceSynchronize() != hipSuccess) return false;
            b.bat_on = true;
        }
        return true;
    }

    // NS streams' proposals in one pass (each its anchor, position and drafter ring:
    // rk[z][card], rv[z][card]); out[z] as propose_checked gives it, bit for bit. smp[z]
    // (optional, null for a greedy stream): that stream's sampling chain, and dist[z] its
    // draft distribution (as propose_checked's out_dist)
    bool propose_streams(int NS, const int * anchor, const int * abs_pos,
                         const char * const emb_v[2], const __half * const emb_s[2],
                         const char * const out_v[2], const __half * const out_s[2],
                         const double * const inv_freq[2],
                         const __half * const (*rk)[2], const __half * const (*rv)[2],
                         std::array<int, DFF_P> * out,
                         const df_samp_cfg * const * smp = nullptr, df_draft_dist * dist = nullptr,
                         const int * min_pos = nullptr) {
        if (NS < 1 || NS > DFF_NSB || !bat_init()) return false;
        const unsigned tok = ++xtok;
        for (int c = 0; c < 2; ++c) {
            if (hipSetDevice(dev_of(c)) != hipSuccess) return false;
            auto & b = C[c];
            for (int z = 0; z < NS; ++z) {
                df_round_meta m{};
                const int mp = min_pos ? min_pos[z] : 0;
                const int lo = std::min(abs_pos[z], std::max(mp, std::max(0, abs_pos[z] - (DFF_WIN - 1))));
                const int n_scan = abs_pos[z] - lo;
                const int total = n_scan + DFF_T;
                const int nspl = choose_nspl(total);
                m.anchor = anchor[z]; m.abs_pos = abs_pos[z]; m.lo = lo; m.n_scan = n_scan;
                m.nspl = nspl; m.cks = ((total + nspl - 1) / nspl + DFF_ATILE - 1) & ~(DFF_ATILE - 1);
                m.tok = tok;
                if (smp && smp[z]) { m.sampled = 1; m.smp = *smp[z]; }
                b.bat_meta_h[z] = m;
                b.bat_ring_h[2 * z] = rk[z][c];
                b.bat_ring_h[2 * z + 1] = rv[z][c];
            }
            *b.xerr_h = 0;
            if (hipMemcpyAsync(b.bat.meta_d, b.bat_meta_h, NS * sizeof(df_round_meta), hipMemcpyHostToDevice, b.st) != hipSuccess ||
                hipMemcpyAsync(b.bat_ring_d, b.bat_ring_h, NS * 2 * sizeof(void *), hipMemcpyHostToDevice, b.st) != hipSuccess)
                return false;
        }
        auto enq = [&](int c) {
            bufs B = C[c].bat, P = C[1 - c].bat;
            B.ns = P.ns = NS;
            return enqueue_bufs(c, B, P, DFF_NSPL, emb_v[c], emb_s[c], out_v[c], out_s[c], inv_freq[c], nullptr, nullptr);
        };
        static const bool prof = qz_env_on("QZ_DF_PROF");
        if (prof && !prof_ev[0]) {
            (void) hipSetDevice(dev_of(0));
            for (auto & e : prof_ev) (void) hipEventCreate(&e);
        }
        if (prof) {
            for (int c = 1; c >= 0; --c) {
                (void) hipSetDevice(dev_of(c));
                if (c == 0) (void) hipEventRecord(prof_ev[0], C[0].st);
                prof_live = c == 0;
                const hipError_t e = enq(c);
                prof_live = false;
                if (c == 0) (void) hipEventRecord(prof_ev[3], C[0].st);
                if (e != hipSuccess) return false;
            }
            for (int c = 0; c < 2; ++c) { (void) hipSetDevice(dev_of(c)); (void) hipStreamSynchronize(C[c].st); }
            float t[4] = {};
            for (int i = 0; i < 3; ++i) (void) hipEventElapsedTime(&t[i], prof_ev[i], prof_ev[i + 1]);
            if (prof_split_vocab) (void) hipEventElapsedTime(&t[3], prof_ev[4], prof_ev[2]);
            for (int i = 0; i < 4; ++i) prof_ms[NS][i] += t[i];
            if (++prof_n[NS] % 20 == 0)
                fprintf(stderr, "qwen4 dflash2 batched pass, %d streams: layers %.3f vocab %.3f (top-32 %.3f) select %.3f ms (card 0, direct)\n", NS,
                        prof_ms[NS][0] / prof_n[NS], prof_ms[NS][1] / prof_n[NS], prof_ms[NS][3] / prof_n[NS], prof_ms[NS][2] / prof_n[NS]);
            goto done;
        }
        if (use_graphs) {
            for (int c = 0; c < 2; ++c) {
                if (C[c].bat_graph[NS]) continue;
                (void) hipSetDevice(dev_of(c));
                if (qz_graph_capture(C[c].st, hipStreamCaptureModeThreadLocal, C[c].bat_graph[NS], [&] { return enq(c); }) != hipSuccess)
                    return false;
            }
        }
        for (int c = 0; c < 2; ++c) {
            (void) hipSetDevice(dev_of(c));
            const hipError_t e = use_graphs ? hipGraphLaunch(C[c].bat_graph[NS], C[c].st) : enq(c);
            if (e != hipSuccess) return false;
        }
        for (int c = 0; c < 2; ++c) {
            (void) hipSetDevice(dev_of(c));
            if (hipStreamSynchronize(C[c].st) != hipSuccess) return false;
        }
    done:
        if (*C[0].xerr_h != 0 || *C[1].xerr_h != 0) {
            fprintf(stderr, "qwen4 dflash2: batched draft peer exchange timeout\n");
            for (int c = 0; c < 2; ++c) *C[c].xerr_h = 0;
            return false;
        }
        for (int z = 0; z < NS; ++z)
            for (int i = 0; i < DFF_P; ++i) out[z][i] = C[0].bat_ids_h[z * DFF_P + i];
        if (dist)
            for (int z = 0; z < NS; ++z) dist[z] = C[0].bat_dist_h[z];
        return true;
    }

    bool propose_checked(
            int anchor, int abs_pos,
            const char * const emb_v[2], const __half * const emb_s[2],
            const char * const out_v[2], const __half * const out_s[2],
            const double * const inv_freq[2],
            const __half * const ring_k[2], const __half * const ring_v[2],
            std::array<int, DFF_P> & out,
            const df_samp_cfg * smp = nullptr,
            df_draft_dist * out_dist = nullptr,
            int min_pos = 0) {
        out.fill(-1);
        const int lo = std::min(abs_pos, std::max(min_pos, std::max(0, abs_pos - (DFF_WIN - 1))));
        const int n_scan = abs_pos - lo;
        const int total = n_scan + DFF_T;
        const int nspl = choose_nspl(total);
        // Round cks up to multiple of DFF_ATILE (16) so every non-final split does whole tiles
        const int cks = ((total + nspl - 1) / nspl + DFF_ATILE - 1) & ~(DFF_ATILE - 1);
        const unsigned tok = ++xtok;

        // Prepare both rank graphs before dispatching either card; fall back to direct on capture/instantiate failure.
        // Constant DFF_NSPL grid (dff_attn_split guards sp >= meta->nspl) avoids 30 capture stalls per request!
        hipGraphExec_t * gp[2] = {graph_of(0, ring_k[0], DFF_NSPL), graph_of(1, ring_k[0], DFF_NSPL)};
        if (use_graphs && (!*gp[0] || !*gp[1])) {
            bool cap_ok = true;
            for (int c = 0; c < 2 && cap_ok; ++c) {
                if (*gp[c]) continue;
                hipError_t err = hipSetDevice(dev_of(c));
                if (err == hipSuccess)
                    err = hipStreamSynchronize(C[c].st);
                if (err == hipSuccess)
                    err = qz_graph_capture(C[c].st, hipStreamCaptureModeThreadLocal, *gp[c], [&] {
                        return enqueue_card(c, DFF_NSPL, emb_v[c], emb_s[c], out_v[c], out_s[c],
                                            inv_freq[c], ring_k[c], ring_v[c]);
                    });
                if (err != hipSuccess) {
                    fprintf(stderr, "qwen4 dflash2: graph capture failed on card %d (nspl=%d, err=%s); falling back to direct\n",
                            c, nspl, hipGetErrorString(err));
                    cap_ok = false;
                }
            }
            if (!cap_ok) {
                for (int c = 0; c < 2; ++c) {
                    if (*gp[c]) {
                        (void)hipSetDevice(dev_of(c));
                        (void)hipGraphExecDestroy(*gp[c]);
                        *gp[c] = nullptr;
                    }
                }
                use_graphs = false;
            }
        }

        hipError_t launch_err = hipSuccess;
        int launched = 0;
        // Stage meta_d H2D on both cards first to minimize inter-card launch skew!
        for (int c = 0; c < 2; ++c) {
            hipError_t err = hipSetDevice(dev_of(c));
            auto & b = C[c];
            df_round_meta m{};
            m.anchor = anchor; m.abs_pos = abs_pos; m.lo = lo; m.n_scan = n_scan;
            m.nspl = nspl; m.cks = cks; m.tok = tok;
            if (smp) { m.sampled = 1; m.smp = *smp; }
            *b.meta_h = m;
            *b.xerr_h = 0;
            if (err == hipSuccess)
                err = hipMemcpyAsync(b.meta_d, b.meta_h, sizeof(df_round_meta), hipMemcpyHostToDevice, b.st);
            if (err != hipSuccess) {
                launch_err = err;
                fprintf(stderr, "qwen4 dflash2: draft meta copy failed on card %d (pos=%d, err=%s)\n",
                        c, abs_pos, hipGetErrorString(err));
                break;
            }
        }
        if (launch_err == hipSuccess) {
            for (int c = 0; c < 2; ++c) {
                hipError_t err = hipSetDevice(dev_of(c));
                auto & b = C[c];
                if (err == hipSuccess) {
                    if (use_graphs && *gp[c]) {
                        err = hipGraphLaunch(*gp[c], b.st);
                    } else {
                        err = enqueue_card(c, nspl, emb_v[c], emb_s[c], out_v[c], out_s[c],
                                           inv_freq[c], ring_k[c], ring_v[c]);
                    }
                }
                if (err != hipSuccess) {
                    launch_err = err;
                    fprintf(stderr, "qwen4 dflash2: draft launch failed on card %d (pos=%d, err=%s)\n",
                            c, abs_pos, hipGetErrorString(err));
                    break;
                }
                ++launched;
            }
        }

        // Always synchronize every launched card so buffers/flags are idle before returning.
        hipError_t sync_err = hipSuccess;
        for (int c = 0; c < launched; ++c) {
            hipError_t e1 = hipSetDevice(dev_of(c));
            hipError_t e2 = (e1 == hipSuccess) ? hipStreamSynchronize(C[c].st) : e1;
            if (e2 != hipSuccess && sync_err == hipSuccess) {
                sync_err = e2;
                fprintf(stderr, "qwen4 dflash2: draft sync failed on card %d (pos=%d, err=%s)\n",
                        c, abs_pos, hipGetErrorString(e2));
            }
        }
        if (launch_err != hipSuccess || sync_err != hipSuccess)
            return false;
        if (*C[0].xerr_h != 0 || *C[1].xerr_h != 0) {
            fprintf(stderr, "qwen4 dflash2: draft peer exchange timeout (card0=%d card1=%d pos=%d)\n",
                    *C[0].xerr_h, *C[1].xerr_h, abs_pos);
            for (int c = 0; c < 2; ++c) *C[c].xerr_h = 0;
            return false;
        }

        for (int i = 0; i < DFF_P; ++i) out[i] = C[0].out_ids_h[i];
        if (out_dist) *out_dist = *C[0].out_dist_h;
        return true;
    }
};

}  // namespace q40
