// Fast TP2 Qwen4 DFlash2 drafter for gfx906 (2x MI50).
// Multi-row Q8_0 GEMVs with LDS activation staging, split-K GQA sliding-window
// FlashAttention reading directly from each card's FP16 ring buffer, fused
// norm/conv/swiglu/quant epilogues, on-device top-16 + conditional selector,
// and optional per-card HIP graph capture with monotonic peer flags.
#pragma once

#include "core/link.h"
#include "kernels/dev.h"
#include "loader.h"
#include "qwen4_dflash2_kv_ring.h"
#include "qwen4_dflash2_taps.h"

#include <algorithm>
#include <array>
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
inline constexpr int DFF_NSPL  = 32;         // max attention K-splits (32 x 2 head-groups = 64 blocks on 60 CUs)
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
        if (clock64() - t0 > DFF_XSPIN) { if (xerr) *xerr = 1; return; }
    }
}

// Fused coalesced 16B (float4) P2P copy + peer flag signal in ONE kernel launch!
// 1 block of 512 threads copies 64 KB (4096 float4s = 8 float4s/thread, unrolled for full
// PCIe bandwidth), then thread 0 issues __threadfence_system() + release store on peer_flag.
__global__ void __launch_bounds__(512) dff_pcopy4_xflag(
        float4 * __restrict__ dst, const float4 * __restrict__ src, int n4,
        unsigned * __restrict__ peer_flag, const df_round_meta * __restrict__ meta) {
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

template <int T, int S, int NW, int LG, int NU, int CACHE = 0, int MIN_W = 2, bool DB = true>
__global__ void __launch_bounds__(64 * NW, MIN_W) dff_gemv_coal16(
        const unsigned char * __restrict__ a_vals, const float * __restrict__ a_scal,
        int K, dff_segs G, int ngr) {
    static_assert(LG == 64 && (2 * NU) % 64 == 0, "LG=64 and 2*NU divisible by 64");
    constexpr int NC = (2 * NU) / 64;
    constexpr int RAW_NV = T * S;
    constexpr int NV = RAW_NV <= 8 ? 8 : (RAW_NV <= 16 ? 16 : 32);

    __shared__ uint4 lsa[T * 2 * NU];
    __shared__ float lsf[NU * T];

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;

    // Flat coalesced 16B staging of all T activation rows into LDS (done ONCE per persistent block!)
    const uint4 * av4 = reinterpret_cast<const uint4 *>(a_vals);
    for (int i = tid; i < T * 2 * NU; i += 64 * NW) lsa[i] = av4[i];
    for (int i = tid; i < T * NU; i += 64 * NW) {
        const int t = i / NU, u = i % NU;
        lsf[u * T + t] = a_scal[(size_t)t * NU + u];
    }
    __syncthreads();

    const int stride_w = gridDim.x * NW;
    for (int gw = __builtin_amdgcn_readfirstlane(blockIdx.x * NW + wave); gw < ngr; gw += stride_w) {
        int seg = 0;
        #pragma unroll
        for (int j = 1; j < 3; ++j) if (j < G.n && gw >= G.s[j].b0) seg = j;
        const char * w_vals = G.s[seg].w;
        const __half * w_scal = G.s[seg].ws;
        const int N = G.s[seg].N;
        float * y = G.s[seg].y;
        const int r0 = (gw - G.s[seg].b0) * S;

        float acc[T][S];
        #pragma unroll
        for (int t = 0; t < T; ++t)
            #pragma unroll
            for (int s = 0; s < S; ++s) acc[t][s] = 0.f;

        const __amdgpu_buffer_rsrc_t rw = __builtin_amdgcn_make_buffer_rsrc(
            (void *)w_vals, (short)0, (int64_t)N * K, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *)w_scal, (short)0, (int64_t)N * NU * 2, 0x00027000);

        unsigned woff[S], soff[S];
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            const int r = min(r0 + s, N - 1);
            woff[s] = (unsigned)r * (unsigned)K;
            soff[s] = (unsigned)r * (unsigned)(NU * 2);
        }

        struct WB { qz_v4u w[S]; unsigned short sh[S]; };
        auto ld = [&](int c_idx, WB & b) {
            const int hl = c_idx * 64 + lane;
            const int u = hl >> 1;
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                b.w[s]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rw, woff[s] + hl * 16, 0, CACHE));
                // Keep scales in L1/L2 (CACHE=0): adjacent lane pairs broadcast the exact same 2B scale!
                b.sh[s] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff[s] + u * 2, 0, 0);
            }
        };
        auto comp = [&](int c_idx, const WB & b) {
            const int hl = c_idx * 64 + lane;
            const int u = hl >> 1;
            float sw[S];
            #pragma unroll
            for (int s = 0; s < S; ++s) sw[s] = __half2float(__ushort_as_half(b.sh[s]));
            float sav[T];
            if constexpr (T % 4 == 0) {
                const float4 * sp = reinterpret_cast<const float4 *>(lsf + (size_t)u * T);
                #pragma unroll
                for (int k = 0; k < T / 4; ++k) {
                    const float4 v = sp[k];
                    sav[4 * k] = v.x; sav[4 * k + 1] = v.y; sav[4 * k + 2] = v.z; sav[4 * k + 3] = v.w;
                }
            } else {
                #pragma unroll
                for (int t = 0; t < T; ++t) sav[t] = lsf[u * T + t];
            }
            uint4 a_cur = lsa[hl];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                uint4 a_nxt;
                if (t + 1 < T) a_nxt = lsa[(size_t)(t + 1) * (2 * NU) + hl];
                const float sa = sav[t];
                #pragma unroll
                for (int s = 0; s < S; ++s) {
                    int d;
                    DOT4Z(d, b.w[s].x, a_cur.x);
                    DOT4(d, b.w[s].y, a_cur.y);
                    DOT4(d, b.w[s].z, a_cur.z);
                    DOT4(d, b.w[s].w, a_cur.w);
                    d += __builtin_amdgcn_mov_dpp(d, 0xB1, 0xF, 0xF, false);
                    acc[t][s] = __builtin_fmaf((float)d, sw[s] * sa, acc[t][s]);
                }
                if (t + 1 < T) a_cur = a_nxt;
            }
        };

        if constexpr (DB && NC > 1) {
            WB cur, nxt;
            ld(0, cur);
            #pragma unroll
            for (int c_idx = 0; c_idx < NC; ++c_idx) {
                if (c_idx + 1 < NC) ld(c_idx + 1, nxt);
                comp(c_idx, cur);
                if (c_idx + 1 < NC) cur = nxt;
            }
        } else {
            #pragma unroll
            for (int c_idx = 0; c_idx < NC; ++c_idx) {
                WB cur;
                ld(c_idx, cur);
                comp(c_idx, cur);
            }
        }

        // Reduce-scatter across even lanes: 4.5x fewer reduction ops + parallel multi-lane stores!
        float fv[NV];
        #pragma unroll
        for (int i = 0; i < NV; ++i)
            fv[i] = (i < T * S) ? acc[i / S][i % S] : 0.f;
        const float val = dff_tsum_even<NV>(fv, lane);
        constexpr int STEP = 64 / NV;
        if ((lane & (STEP - 1)) == 0) {
            const int k = lane / STEP;
            const int vt = k / S, vs = k % S;
            if (vt < T && r0 + vs < N) y[(size_t)vt * N + r0 + vs] = val;
        }
    }
}

// =========================================================================
// 4. Fused Q (8 heads) + K (1 head) Per-Head RMSNorm + F64 RoPE (TP2 local)
//    Grid: dim3(9, DFF_T) blocks of 64 threads.
// =========================================================================
__global__ void __launch_bounds__(64) dff_qk_norm_rope(
        float * __restrict__ q, const float * __restrict__ qw,
        float * __restrict__ k, const float * __restrict__ kw,
        const double * __restrict__ inv_freq,
        const df_round_meta * __restrict__ meta, float eps) {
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
    const int pos = meta->abs_pos + row;
    const double theta = (double)pos * inv_freq[r];
    double sn_d, cs_d;
    sincos(theta, &sn_d, &cs_d);
    const float c = (float)cs_d, sn = (float)sn_d;
    kh[r]      = an * c - bn * sn;
    kh[r + 64] = an * sn + bn * c;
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
        const df_round_meta * __restrict__ meta, float * __restrict__ part) {
    __shared__ float4 ks[DFF_ATILE][DFF_HD / 4]; // 16 * 32 * 16B = 8 KB
    __shared__ float4 vs[DFF_ATILE][DFF_HD / 4]; // 16 * 32 * 16B = 8 KB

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
                else if (lo > 0) ok = (p >= r);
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
// 9. Two-Stage On-Device Top-16 per Shard (7 proposal rows x 124,160 vocab)
//    Matches df_select_candidate tie-breaking: higher logit, ties -> lower ID.
// =========================================================================
inline constexpr int DFF_TK_CH = 4096;
inline constexpr int DFF_TK_NCH = (DFF_VL + DFF_TK_CH - 1) / DFF_TK_CH; // 31 chunks

__device__ __forceinline__ bool dff_tk_better(float av, int ai, float bv, int bi) {
    return av != bv ? av > bv : ai < bi;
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

template <int NV>
__device__ __forceinline__ void dff_tk_select16(float (&v)[NV], int (&id)[NV],
                                                float * outv, int * outi) {
    __shared__ float wv[4];
    __shared__ int wi[4];
    __shared__ int win;
    const int t = threadIdx.x;
    const int wave = t >> 6, lane = t & 63;

    #pragma unroll
    for (int k = 0; k < DFF_TOP; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < NV; ++j)
            if (dff_tk_better(v[j], id[j], bv, bi)) { bv = v[j]; bi = id[j]; }
        dff_tk_wave_best(bv, bi);
        if (lane == 0) { wv[wave] = bv; wi[wave] = bi; }
        __syncthreads();
        if (t == 0) {
            float mv = wv[0]; int mi = wi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w)
                if (dff_tk_better(wv[w], wi[w], mv, mi)) { mv = wv[w]; mi = wi[w]; }
            outv[k] = mv;
            outi[k] = mi;
            win = mi;
        }
        __syncthreads();
        const int w = win;
        #pragma unroll
        for (int j = 0; j < NV; ++j)
            if (id[j] == w) { v[j] = -INFINITY; id[j] = 0x7fffffff; }
    }
}

// Stage A: Grid (DFF_TK_NCH=31, DFF_P=7), Block 256 (each thread holds 16 elements)
__global__ void __launch_bounds__(256) dff_top16_a(
        const float * __restrict__ lg, float * __restrict__ pv, int * __restrict__ pi, int id0) {
    const int ch = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    const int base = ch * DFF_TK_CH;
    const float * lr = lg + (size_t)row * DFF_VL;
    float v[16]; int id[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int idx = base + j * 256 + t;
        if (idx < DFF_VL) { v[j] = lr[idx]; id[j] = id0 + idx; }
        else { v[j] = -INFINITY; id[j] = 0x7fffffff; }
    }
    const size_t o = ((size_t)row * DFF_TK_NCH + ch) * DFF_TOP;
    dff_tk_select16<16>(v, id, pv + o, pi + o);
}

// Stage B: Grid DFF_P (7), Block 256 (31 * 32 = 992 candidates -> 4 per thread!)
// On card 1, writes directly to card 0's peer mailbox and signals peer_flag!
__global__ void __launch_bounds__(256) dff_top16_b(
        const float * __restrict__ pv, const int * __restrict__ pi,
        float * __restrict__ outv, int * __restrict__ outi,
        unsigned * __restrict__ peer_flag = nullptr,
        const df_round_meta * __restrict__ meta = nullptr,
        unsigned * __restrict__ done_ctr = nullptr) {
    const int row = blockIdx.x, t = threadIdx.x;
    constexpr int TOT = DFF_TK_NCH * DFF_TOP; // 992
    const float * rv = pv + (size_t)row * TOT;
    const int * ri = pi + (size_t)row * TOT;
    float v[4]; int id[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = j * 256 + t;
        if (idx < TOT) { v[j] = rv[idx]; id[j] = ri[idx]; }
        else { v[j] = -INFINITY; id[j] = 0x7fffffff; }
    }
    dff_tk_select16<4>(v, id, outv + (size_t)row * DFF_TOP, outi + (size_t)row * DFF_TOP);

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
__global__ void __launch_bounds__(512) dff_merge_and_select(
        const float * __restrict__ v0, const int * __restrict__ i0,
        const float * __restrict__ v1, const int * __restrict__ i1,
        const unsigned * __restrict__ my_flag, const df_round_meta * __restrict__ meta, int * xerr,
        const float * __restrict__ gate,
        const char * __restrict__ pred_v, const __half * __restrict__ pred_s,
        const char * __restrict__ succ_v, const __half * __restrict__ succ_s,
        int * __restrict__ out_ids, df_draft_dist * __restrict__ out_dist) {
    __shared__ float top_v[DFF_P][DFF_TOP];
    __shared__ int   top_i[DFF_P][DFF_TOP];
    __shared__ float pg[DFF_RANK];
    __shared__ float cand_score[DFF_TOP];
    __shared__ int   cur_prev;

    const int tid = threadIdx.x;
    if (tid == 0 && my_flag) dff_xwait(my_flag, meta->tok, xerr);
    __syncthreads();
    if (my_flag) __builtin_amdgcn_buffer_wbinvl1();

    // Merge 64 sorted candidates -> top-32 for each of the 7 rows (7 threads do the merge in parallel!)
    if (tid < DFF_P) {
        const int r = tid;
        int a = 0, b = 0;
        const float * va = v0 + r * DFF_TOP;
        const int * ia = i0 + r * DFF_TOP;
        const float * vb = v1 + r * DFF_TOP;
        const int * ib = i1 + r * DFF_TOP;
        for (int k = 0; k < DFF_TOP; ++k) {
            if (b >= DFF_TOP || (a < DFF_TOP && dff_tk_better(va[a], ia[a], vb[b], ib[b]))) {
                top_v[r][k] = va[a]; top_i[r][k] = ia[a]; ++a;
            } else {
                top_v[r][k] = vb[b]; top_i[r][k] = ib[b]; ++b;
            }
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

        // Evaluate all 32 candidates in parallel (16 threads per candidate, 16 dims per thread)
        const int t = top_i[row][cand];
        const signed char * sv = reinterpret_cast<const signed char *>(succ_v) + (size_t)t * DFF_RANK;
        const __half * ss = succ_s + (size_t)t * (DFF_RANK / 32);
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d = lane16 * 16 + j;
            dot += pg[d] * ((float)sv[d] * __half2float(ss[d >> 5]));
        }
        // Reduce across 16 adjacent lanes (within a wave64: 3 DPP + 1 shfl)
        dot += qz_dpp<0xB1>(dot);
        dot += qz_dpp<0x4E>(dot);
        dot += qz_dpp<0x124>(dot);
        dot += qz_dpp<0x128>(dot);
        if (lane16 == 0) cand_score[cand] = top_v[row][cand] + dot;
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
                float sc[DFF_TOP];
                int cid[DFF_TOP];
                for (int k = 0; k < DFF_TOP; ++k) { sc[k] = cand_score[k]; cid[k] = top_i[row][k]; }
                for (int i = 1; i < DFF_TOP; ++i) {
                    const float ks = sc[i];
                    const int ki = cid[i];
                    int j = i - 1;
                    while (j >= 0 && (ks > sc[j] || (ks == sc[j] && ki < cid[j]))) {
                        sc[j + 1] = sc[j]; cid[j + 1] = cid[j]; --j;
                    }
                    sc[j + 1] = ks; cid[j + 1] = ki;
                }
                int n = DFF_TOP;
                const df_samp_cfg & sp = meta->smp;
                if (sp.temp <= 0.0f) {
                    n = 1;
                } else if (sp.q_unfiltered) {
                    // Calibrated full softmax over top-32 (no top_p/min_p cutoff on draft -> zero support clipping)
                    const float inv_tq = 1.0f / (sp.temp * (sp.q_temp_scale > 0.0f ? sp.q_temp_scale : 1.0f));
                    for (int i = 0; i < n; ++i) sc[i] *= inv_tq;
                } else {
                    for (int oi = 0; oi < sp.n_order && n > 0; ++oi) {
                        switch (sp.order[oi]) {
                            case 2:
                                if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;
                                break;
                            case 3:
                                if (sp.top_p < 1.0f) {
                                    const float max_l = sc[0];
                                    float w[DFF_TOP], sum = 0.0f;
                                    for (int i = 0; i < n; ++i) { w[i] = expf(sc[i] - max_l); sum += w[i]; }
                                    float cum = 0.0f;
                                    int last = n;
                                    for (int i = 0; i < n; ++i) {
                                        cum += w[i] / sum;
                                        if (cum >= sp.top_p && i + 1 >= sp.min_keep) { last = i + 1; break; }
                                    }
                                    n = last;
                                }
                                break;
                            case 4:
                                if (sp.min_p > 0.0f) {
                                    const float min_logit = sc[0] + logf(sp.min_p);
                                    int i = 1;
                                    for (; i < n; ++i)
                                        if (sc[i] < min_logit && i >= sp.min_keep) break;
                                    n = i;
                                }
                                break;
                            case 7: {
                                const float tq = sp.temp * (sp.q_temp_scale > 0.0f ? sp.q_temp_scale : 1.0f);
                                for (int i = 0; i < n; ++i) sc[i] /= tq;
                                break;
                            }
                            default:
                                break;
                        }
                    }
                }
                if (n < 1) n = 1;
                int picked = 0;
                out_dist->n[row] = n;
                if (n == 1) {
                    out_dist->ids[row * DFF_TOP] = cid[0];
                    out_dist->q[row * DFF_TOP] = 1.0f;
                    out_dist->picked_q[row] = 1.0f;
                } else {
                    const float max_l = sc[0];
                    double w[DFF_TOP], sum = 0.0;
                    for (int i = 0; i < n; ++i) { w[i] = (double) expf(sc[i] - max_l); sum += w[i]; }
                    const double tgt = (double) sp.u[row] * sum;
                    double run = 0.0;
                    picked = n - 1;
                    bool found = false;
                    for (int i = 0; i < n; ++i) {
                        const float qi = (float) (w[i] / sum);
                        out_dist->ids[row * DFF_TOP + i] = cid[i];
                        out_dist->q[row * DFF_TOP + i] = qi;
                        run += w[i];
                        if (!found && run >= tgt) { picked = i; found = true; }
                    }
                    out_dist->picked_q[row] = out_dist->q[row * DFF_TOP + picked];
                }
                const int best_id = cid[picked];
                out_ids[row] = best_id;
                cur_prev = best_id;
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// 11. TP2 Fast Draft Engine Host Orchestrator
// =========================================================================
struct q4_df_fast {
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
        float * logits = nullptr;     // [7][124160]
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
    } C[2];

    float eps = 1e-6f;
    int mask = 248077;
    unsigned xtok = 0;
    bool use_graphs = false;

    q4_df_fast() = default;
    q4_df_fast(const q4_df_fast &) = delete;
    q4_df_fast & operator=(const q4_df_fast &) = delete;

    ~q4_df_fast() {
        for (int c = 0; c < 2; ++c) {
            if (hipSetDevice(qz_dev_of(c)) != hipSuccess) continue;
            auto & b = C[c];
            for (auto & g : b.graph) if (g) (void)hipGraphExecDestroy(g);
            if (b.st) (void)hipStreamDestroy(b.st);
            if (b.meta_h) (void)hipHostFree(b.meta_h);
            if (b.out_ids_h) (void)hipHostFree(b.out_ids_h);
            if (b.out_dist_h) (void)hipHostFree(b.out_dist_h);
            if (b.xerr_h) (void)hipHostFree(b.xerr_h);
            void * devs[] = {b.meta_d, b.out_ids_d, b.out_dist_d, b.xerr, b.done_ctr,
                             b.x, b.norm, b.coeff, b.q, b.k, b.v, b.attn_part,
                             b.part, b.gate, b.up, b.aq, b.as,
                             b.logits, b.sel_gate, b.tk_pv, b.tk_pi, b.tk_v, b.tk_i};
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
            if (hipSetDevice(qz_dev_of(c)) != hipSuccess) return false;
            auto & b = C[c];
            set_policy(b.weights, c, load_kv);
            if (!b.weights.load(path, g, qz_dev_of(c), c)) return false;
            if (hipStreamCreateWithFlags(&b.st, hipStreamNonBlocking) != hipSuccess) return false;
            if (hipHostMalloc(&b.meta_h, sizeof(df_round_meta), hipHostMallocPortable) != hipSuccess) return false;
            if (hipHostMalloc(&b.xerr_h, sizeof(int), hipHostMallocPortable) != hipSuccess) return false;
            *b.xerr_h = 0;
            if (c == 0 && hipHostMalloc(&b.out_ids_h, DFF_P * sizeof(int), hipHostMallocPortable) != hipSuccess) return false;
            if (c == 0 && hipHostMalloc(&b.out_dist_h, sizeof(df_draft_dist), hipHostMallocPortable) != hipSuccess) return false;

            auto dalloc = [&](auto ** p, size_t n, const char * tag) -> bool {
                return qz_dmalloc(p, n * sizeof(**p), tag) == hipSuccess;
            };
            if (!dalloc(&b.meta_d, 1, "df_fast meta") ||
                !dalloc(&b.xerr, 1, "df_fast xerr") ||
                !dalloc(&b.done_ctr, 2 * DFF_L + 2, "df_fast ctr") ||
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
                !dalloc(&b.logits, (size_t)DFF_P * DFF_VL, "df_fast logits") ||
                !dalloc(&b.tk_pv, (size_t)DFF_P * DFF_TK_NCH * DFF_TOP, "df_fast topk") ||
                !dalloc(&b.tk_pi, (size_t)DFF_P * DFF_TK_NCH * DFF_TOP, "df_fast topk"))
                return false;
            if (hipMemset(b.xerr, 0, sizeof(int)) != hipSuccess) return false;
            if (hipMemset(b.done_ctr, 0, (2 * DFF_L + 2) * sizeof(unsigned)) != hipSuccess) return false;
            if (c == 0) {
                if (!dalloc(&b.out_ids_d, DFF_P, "df_fast out") ||
                    !dalloc(&b.out_dist_d, 1, "df_fast dist") ||
                    !dalloc(&b.sel_gate, (size_t)DFF_P * DFF_RANK, "df_fast sel") ||
                    !dalloc(&b.tk_v, (size_t)DFF_P * DFF_TOP, "df_fast topk") ||
                    !dalloc(&b.tk_i, (size_t)DFF_P * DFF_TOP, "df_fast topk"))
                    return false;
                if (qz_xalloc((void **)&b.peer_tk_v, (size_t)DFF_P * DFF_TOP * sizeof(float), c, "df_fast xtkv") != hipSuccess ||
                    qz_xalloc((void **)&b.peer_tk_i, (size_t)DFF_P * DFF_TOP * sizeof(int), c, "df_fast xtki") != hipSuccess)
                    return false;
            }
            for (int p = 0; p < 2; ++p)
                if (qz_xalloc((void **)&b.peer_part[p], (size_t)DFF_T * DFF_D * sizeof(float), c, "df_fast xpart") != hipSuccess)
                    return false;
            if (qz_xalloc((void **)&b.xflags, DFF_XSITES * sizeof(unsigned), c, "df_fast xflags") != hipSuccess)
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

    // Enqueue one card's entire draft round on stream st (used for both direct launch & graph capture).
    hipError_t enqueue_card(int c, int nspl,
                            const char * emb_v, const __half * emb_s,
                            const char * out_v, const __half * out_s,
                            const double * inv_freq,
                            const __half * ring_k, const __half * ring_v) {
        auto & b = C[c];
        auto & peer = C[1 - c];
        hipStream_t st = b.st;

        // 1. Embed + Layer 0 attn_norm + quant
        dff_embed_norm_quant<<<DFF_T, 256, 0, st>>>(
            emb_v, emb_s, b.meta_d, mask, b.ly[0].attn_norm, eps,
            b.x, b.norm, b.aq, b.as);

        constexpr int NW = 4;
        auto make_seg = [](const qz_dev_tensor * t, float * y, int b0) -> dff_seg {
            return {static_cast<const char *>(t->vals), static_cast<const __half *>(t->scal), y, (int)t->ne1, b0};
        };

        int site = 0;
        for (int il = 0; il < DFF_L; ++il) {
            const auto & lp = b.ly[il];
            const size_t plane = (size_t)DFF_WIN * DFF_HD;

            // 2. Attn conv_proj: K=2048 (NU=64), N=512 -> S=2, LG=64 (NQ=1 -> 2 rows/wave -> 256 waves -> 64 blocks)
            {
                dff_segs G{{make_seg(lp.attn_conv_proj, b.coeff, 0)}, 1};
                const int ngr = (DFF_DYN + 1) / 2;
                dff_gemv_coal16<DFF_T, 2, NW, 64, 64><<<(ngr + NW - 1) / NW, 64 * NW, 0, st>>>(
                    b.aq, b.as, DFF_D, G, ngr);
            }

            // 3. Fused attn conv_in + quant
            dff_conv_in_quant<<<DFF_T, 256, 0, st>>>(b.norm, b.coeff, lp.attn_conv_base, b.aq, b.as);

            // 4. Fused QKV: K=2048 (NU=64), N = 1024 + 128 + 128 = 1280 -> S=2, LG=64 (2 rows/wave -> 640 waves -> 160 blocks)
            {
                const int b0 = 0;
                const int b1 = b0 + (DFF_HQL * DFF_HD) / 2;
                const int b2 = b1 + DFF_HD / 2;
                const int ngr = b2 + DFF_HD / 2;
                dff_segs G{{make_seg(lp.q, b.q, b0), make_seg(lp.k, b.k, b1), make_seg(lp.v, b.v, b2)}, 3};
                dff_gemv_coal16<DFF_T, 2, NW, 64, 64><<<(ngr + NW - 1) / NW, 64 * NW, 0, st>>>(
                    b.aq, b.as, DFF_D, G, ngr);
            }

            // 5. Fused Q/K norm + F64 RoPE
            dff_qk_norm_rope<<<dim3(DFF_HQL + 1, DFF_T), 64, 0, st>>>(
                b.q, lp.q_norm, b.k, lp.k_norm, inv_freq, b.meta_d, eps);

            // 6. Split-K GQA Sliding-Window FlashAttention (nspl x 2 head-groups = 64 blocks on 60 CUs) + Merge-Quant
            dff_attn_split<<<dim3(nspl, 2), 256, 0, st>>>(
                b.q, b.k, b.v, ring_k + il * plane, ring_v + il * plane, b.meta_d, b.attn_part);
            dff_attn_merge_quant<<<dim3(DFF_HQL, DFF_T), 128, 0, st>>>(
                b.attn_part, b.meta_d, b.aq, b.as);

            // 7. Attn Output (K=1024, NU=32, N=2048) -> LG=64 (NC=1! NO LOOP!), S=2 -> 256 blocks -> persistent 180!
            {
                const int pb = site & 1;
                dff_segs G{{make_seg(lp.o, b.part, 0)}, 1};
                const int ngr = (DFF_D + 1) / 2;
                const int nblk = std::min((ngr + NW - 1) / NW, 180);
                dff_gemv_coal16<DFF_T, 2, NW, 64, 32><<<nblk, 64 * NW, 0, st>>>(
                    b.aq, b.as, DFF_HQL * DFF_HD, G, ngr);
                constexpr int N4 = (DFF_T * DFF_D) / 4;
                dff_pcopy4_xflag<<<1, 512, 0, st>>>(
                    reinterpret_cast<float4 *>(peer.peer_part[pb]),
                    reinterpret_cast<const float4 *>(b.part), N4,
                    peer.xflags + site, b.meta_d);
                // 8. Fused All-Reduce + attn_conv_out + residual + ffn_norm + quant
                dff_xadd_conv_out_norm_quant<<<DFF_T, 256, 0, st>>>(
                    b.part, b.peer_part[pb], b.xflags + site, b.meta_d, b.xerr,
                    b.coeff, lp.attn_conv_base, b.x, lp.ffn_norm, eps,
                    b.norm, b.aq, b.as, false);
                ++site;
            }

            // 9. FFN conv_proj: K=2048 (NU=64), N=512
            {
                dff_segs G{{make_seg(lp.ffn_conv_proj, b.coeff, 0)}, 1};
                const int ngr = (DFF_DYN + 1) / 2;
                dff_gemv_coal16<DFF_T, 2, NW, 64, 64><<<(ngr + NW - 1) / NW, 64 * NW, 0, st>>>(
                    b.aq, b.as, DFF_D, G, ngr);
            }

            // 10. Fused FFN conv_in + quant
            dff_conv_in_quant<<<DFF_T, 256, 0, st>>>(b.norm, b.coeff, lp.ffn_conv_base, b.aq, b.as);

            // 11. Fused FFN Gate + Up: K=2048 (NU=64), N = 3072 + 3072 = 6144
            // S=2, LG=64 (NC=2) -> 3072 waves -> persistent 180 blocks (stages 18KB LDS ONCE per block!)
            {
                const int b0 = 0;
                const int b1 = DFF_FFL / 2;
                const int ngr = b1 + DFF_FFL / 2;
                dff_segs G{{make_seg(lp.gate, b.gate, b0), make_seg(lp.up, b.up, b1)}, 2};
                dff_gemv_coal16<DFF_T, 2, NW, 64, 64><<<180, 64 * NW, 0, st>>>(
                    b.aq, b.as, DFF_D, G, ngr);
            }

            // 12. Fused SwiGLU + quant (3072 elems/row)
            dff_swiglu_quant<<<DFF_T * (DFF_FFL / 256), 256, 0, st>>>(b.gate, b.up, b.aq, b.as);

            // 13. FFN Down (K=3072, NU=96, N=2048) -> LG=64 (NC=3), S=2 -> 1024 waves -> persistent 120 blocks (2/CU, 27KB LDS)
            {
                const int pb = site & 1;
                dff_segs G{{make_seg(lp.down, b.part, 0)}, 1};
                const int ngr = (DFF_D + 1) / 2;
                dff_gemv_coal16<DFF_T, 2, NW, 64, 96, 0, 2><<<120, 64 * NW, 0, st>>>(
                    b.aq, b.as, DFF_FFL, G, ngr);
                constexpr int N4 = (DFF_T * DFF_D) / 4;
                dff_pcopy4_xflag<<<1, 512, 0, st>>>(
                    reinterpret_cast<float4 *>(peer.peer_part[pb]),
                    reinterpret_cast<const float4 *>(b.part), N4,
                    peer.xflags + site, b.meta_d);
                // 14. Fused All-Reduce + ffn_conv_out + residual + (next attn_norm OR final output_norm) + quant
                const bool is_final = (il + 1 == DFF_L);
                const float * next_nw = is_final ? b.out_norm : b.ly[il + 1].attn_norm;
                dff_xadd_conv_out_norm_quant<<<DFF_T, 256, 0, st>>>(
                    b.part, b.peer_part[pb], b.xflags + site, b.meta_d, b.xerr,
                    b.coeff, lp.ffn_conv_base, b.x, next_nw, eps,
                    is_final ? nullptr : b.norm, b.aq, b.as, is_final);
                ++site;
            }
        }

        // 15. Vocab Head (T=7, K=2048, NU=64, N=124160) (+ selector_hidden on card 0!)
        // Coalesced 16B/lane, LG=64 (NC=2), S=4, DB=true, MIN_W=2 (zero spills!),
        // grid=120 persistent blocks (exact 2 blocks/CU x 60 CUs = zero tail wave!), CACHE=3 on weights.
        {
            const int ngr_v = (DFF_VL + 3) / 4;
            if (c == 0) {
                const int ngr = ngr_v + (DFF_RANK + 3) / 4;
                dff_segs G{{
                    {out_v, out_s, b.logits, DFF_VL, 0},
                    {static_cast<const char *>(b.sel_hidden->vals),
                     static_cast<const __half *>(b.sel_hidden->scal),
                     b.sel_gate, DFF_RANK, ngr_v}
                }, 2};
                dff_gemv_coal16<DFF_P, 4, NW, 64, 64, 3, 2, true><<<120, 64 * NW, 0, st>>>(
                    b.aq, b.as, DFF_D, G, ngr);
            } else {
                dff_segs G{{{out_v, out_s, b.logits, DFF_VL, 0}}, 1};
                dff_gemv_coal16<DFF_P, 4, NW, 64, 64, 3, 2, true><<<120, 64 * NW, 0, st>>>(
                    b.aq, b.as, DFF_D, G, ngr_v);
            }
        }

        // 16. Two-stage on-device Top-16 per shard
        dff_top16_a<<<dim3(DFF_TK_NCH, DFF_P), 256, 0, st>>>(
            b.logits, b.tk_pv, b.tk_pi, c * DFF_VL);
        if (c == 1) {
            dff_top16_b<<<DFF_P, 256, 0, st>>>(
                b.tk_pv, b.tk_pi, peer.peer_tk_v, peer.peer_tk_i,
                peer.xflags + site, b.meta_d, b.done_ctr + site);
        } else {
            dff_top16_b<<<DFF_P, 256, 0, st>>>(b.tk_pv, b.tk_pi, b.tk_v, b.tk_i);
            // 17. Global Top-32 merge + conditional selector on card 0
            dff_merge_and_select<<<1, 512, 0, st>>>(
                b.tk_v, b.tk_i, b.peer_tk_v, b.peer_tk_i,
                b.xflags + site, b.meta_d, b.xerr,
                b.sel_gate,
                static_cast<const char *>(b.sel_pred->vals), static_cast<const __half *>(b.sel_pred->scal),
                static_cast<const char *>(b.sel_succ->vals), static_cast<const __half *>(b.sel_succ->scal),
                b.out_ids_d, b.out_dist_d);
            hipError_t err = hipMemcpyAsync(b.out_ids_h, b.out_ids_d, DFF_P * sizeof(int), hipMemcpyDeviceToHost, st);
            if (err != hipSuccess) return err;
            err = hipMemcpyAsync(b.out_dist_h, b.out_dist_d, sizeof(df_draft_dist), hipMemcpyDeviceToHost, st);
            if (err != hipSuccess) return err;
        }
        hipError_t err = hipMemcpyAsync(b.xerr_h, b.xerr, sizeof(int), hipMemcpyDeviceToHost, st);
        if (err != hipSuccess) return err;
        return hipGetLastError();
    }

    bool propose_checked(
            int anchor, int abs_pos,
            const char * const emb_v[2], const __half * const emb_s[2],
            const char * const out_v[2], const __half * const out_s[2],
            const double * const inv_freq[2],
            const __half * const ring_k[2], const __half * const ring_v[2],
            std::array<int, DFF_P> & out,
            const df_samp_cfg * smp = nullptr,
            df_draft_dist * out_dist = nullptr) {
        out.fill(-1);
        const int lo = std::max(0, abs_pos - (DFF_WIN - 1));
        const int n_scan = abs_pos - lo;
        const int total = n_scan + DFF_T;
        const int nspl = choose_nspl(total);
        // Round cks up to multiple of DFF_ATILE (16) so every non-final split does whole tiles
        const int cks = ((total + nspl - 1) / nspl + DFF_ATILE - 1) & ~(DFF_ATILE - 1);
        const unsigned tok = ++xtok;

        // Prepare both rank graphs before dispatching either card; fall back to direct on capture/instantiate failure.
        if (use_graphs && (!C[0].graph[nspl] || !C[1].graph[nspl])) {
            bool cap_ok = true;
            for (int c = 0; c < 2 && cap_ok; ++c) {
                if (C[c].graph[nspl]) continue;
                hipError_t err = hipSetDevice(qz_dev_of(c));
                hipGraph_t gr = nullptr;
                if (err == hipSuccess)
                    err = hipStreamBeginCapture(C[c].st, hipStreamCaptureModeThreadLocal);
                if (err == hipSuccess) {
                    hipError_t enq = enqueue_card(c, nspl, emb_v[c], emb_s[c], out_v[c], out_s[c],
                                                  inv_freq[c], ring_k[c], ring_v[c]);
                    hipError_t end_e = hipStreamEndCapture(C[c].st, &gr);
                    err = (enq != hipSuccess) ? enq : end_e;
                }
                if (err == hipSuccess)
                    err = hipGraphInstantiate(&C[c].graph[nspl], gr, nullptr, nullptr, 0);
                if (gr) (void)hipGraphDestroy(gr);
                if (err != hipSuccess) {
                    fprintf(stderr, "qwen4 dflash2: graph capture failed on card %d (nspl=%d, err=%s); falling back to direct\n",
                            c, nspl, hipGetErrorString(err));
                    cap_ok = false;
                }
            }
            if (!cap_ok) {
                for (int c = 0; c < 2; ++c) {
                    if (C[c].graph[nspl]) {
                        (void)hipSetDevice(qz_dev_of(c));
                        (void)hipGraphExecDestroy(C[c].graph[nspl]);
                        C[c].graph[nspl] = nullptr;
                    }
                }
                use_graphs = false;
            }
        }

        hipError_t launch_err = hipSuccess;
        int launched = 0;
        for (int c = 0; c < 2; ++c) {
            hipError_t err = hipSetDevice(qz_dev_of(c));
            auto & b = C[c];
            df_round_meta m{};
            m.anchor = anchor; m.abs_pos = abs_pos; m.lo = lo; m.n_scan = n_scan;
            m.nspl = nspl; m.cks = cks; m.tok = tok;
            if (smp) { m.sampled = 1; m.smp = *smp; }
            *b.meta_h = m;
            *b.xerr_h = 0;
            if (err == hipSuccess)
                err = hipMemcpyAsync(b.meta_d, b.meta_h, sizeof(df_round_meta), hipMemcpyHostToDevice, b.st);
            if (err == hipSuccess) {
                if (use_graphs && b.graph[nspl]) {
                    err = hipGraphLaunch(b.graph[nspl], b.st);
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

        // Always synchronize every launched card so buffers/flags are idle before returning.
        hipError_t sync_err = hipSuccess;
        for (int c = 0; c < launched; ++c) {
            hipError_t e1 = hipSetDevice(qz_dev_of(c));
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
            for (int c = 0; c < 2; ++c) {
                (void)hipSetDevice(qz_dev_of(c));
                (void)hipMemset(C[c].xerr, 0, sizeof(int));
                *C[c].xerr_h = 0;
            }
            return false;
        }

        for (int i = 0; i < DFF_P; ++i) out[i] = C[0].out_ids_h[i];
        if (out_dist) *out_dist = *C[0].out_dist_h;
        return true;
    }

    std::array<int, DFF_P> propose(
            int anchor, int abs_pos,
            const char * const emb_v[2], const __half * const emb_s[2],
            const char * const out_v[2], const __half * const out_s[2],
            const double * const inv_freq[2],
            const __half * const ring_k[2], const __half * const ring_v[2]) {
        std::array<int, DFF_P> out{};
        if (!propose_checked(anchor, abs_pos, emb_v, emb_s, out_v, out_s, inv_freq, ring_k, ring_v, out))
            out.fill(-1);
        return out;
    }
};

}  // namespace q40
