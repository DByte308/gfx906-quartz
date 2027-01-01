#pragma once

// 0-AllReduce Local EAGLE-3 / MTP-1 Drafter for Agnes-3.1-Pro (runs purely on Card 0, 60 CUs).
// - Multi-layer feature fusion: fc_fuse(concat(RMSNorm(h_L3), RMSNorm(h_L29), RMSNorm(h_final)))
// - 1x Dense Llama-style Decoder Layer (D=2560, GQA 20Q/4KV, HD=128, RoPE 1e6, SwiGLU 6144)
// - FR-Spec Top-32K Shortlist draft_lm_head + d2t[32768] mapping -> ~0.28 ms/draft token!

#include "agnes_hparams.h"
#include "agnes_cycle.h"
#include "loader.h"
#include "preflight.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace agnes {

constexpr int MTP_NQ      = 20;
constexpr int MTP_NKV     = 4;
constexpr int MTP_HD      = 128;
constexpr int MTP_INTER   = 6144;
constexpr int MTP_KV_WIN  = 2048; // Ring-buffered local KV window (2 MB VRAM, O(1) draft latency even at 128K!)
constexpr int MTP_MAX_K   = 6;
constexpr int MTP_WARM_MAX = 128; // Max prompt tokens warmed into MTP KV cache (< 0.8 ms!)

struct ag_mtp_args {
    int shortlist_size;
    int max_ctx;
    float rms_eps;

    const int32_t * d2t;
    const float * norm_l, * norm_m, * norm_f;
    ag_cy_q8 fc_fuse; // [2560, 7680]
    const float * norm_h, * norm_e;
    ag_cy_q8 fc_in;   // [2560, 5120]

    const float * attn_norm;
    ag_cy_q8 q_proj;  // [2560, 2560]
    ag_cy_q8 k_proj;  // [512,  2560]
    ag_cy_q8 v_proj;  // [512,  2560]
    ag_cy_q8 o_proj;  // [2560, 2560]

    const float * mlp_norm;
    ag_cy_q8 gate_proj; // [6144, 2560]
    ag_cy_q8 up_proj;   // [6144, 2560]
    ag_cy_q8 down_proj; // [2560, 6144]

    const float * out_norm;
    ag_cy_q8 draft_lm_head; // [shortlist, 2560]

    ag_cy_q8 embed;         // shared Card 0 Agnes embed [VOCAB, 2560]
    const float * inv_freq; // [64] (theta = 1e6)

    // Local ring KV cache [MTP_KV_WIN, MTP_NKV, MTP_HD]
    __half * k_cache;
    __half * v_cache;

    // Persistent scratch on Card 0
    float * h_cur_d;    // [2560]
    float * x_d;        // [2560]
    float * q_d;        // [2560]
    float * k_d;        // [512]
    float * v_d;        // [512]
    float * attn_o_d;   // [2560]
    float * mlp_g_d;    // [6144]
    float * mlp_u_d;    // [6144]
    float * blk_bv;     // [64]
    int32_t * blk_bi;   // [64]
    int32_t * out_toks; // [MTP_MAX_K]

    // Batched Prompt-KV Warmup + Post-Verify KV Catchup scratch (Card 0, ~4.2 MB!)
    int8_t  * warm_aq;  // [MTP_WARM_MAX, 3 * D]
    float   * warm_as;  // [MTP_WARM_MAX, 3 * D / 32 + 16]
    float   * warm_h;   // [MTP_WARM_MAX, D]
    float   * warm_x;   // [MTP_WARM_MAX, D]
    float   * warm_kv;  // [MTP_WARM_MAX, 2 * MTP_NKV * MTP_HD]
    int32_t * warm_toks;// [MTP_WARM_MAX]
};

// Generic Q8_0 row dot for arbitrary K (multiple of 1024 or 512: K=7680, 5120, 6144)
template <int K_DIM>
__device__ __attribute__((noinline)) float ag_mtp_dot_k(
    const int8_t * wv, const __half * ws, int row,
    const int8_t * aq, const float * as, int lane
) {
    constexpr int N_CH = (K_DIM + 1023) / 1024;
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * K_DIM), (short) 0, K_DIM, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (K_DIM / 32)),         (short) 0, K_DIM / 16, 0x00027000);
    float acc_lo = 0.0f, acc_hi = 0.0f;
    constexpr int CH1 = (N_CH > 5) ? 5 : N_CH;
    qz_coal16_grp<K_DIM, 0, CH1, 3>((const unsigned char *) aq, as, rv, rs, lane, k32, acc_lo, acc_hi);
    if constexpr (N_CH > 5) {
        qz_coal16_grp<K_DIM, 5, N_CH - 5, 3>((const unsigned char *) aq, as, rv, rs, lane, k32, acc_lo, acc_hi);
    }
    return qz_wsum_even32_exact(acc_lo + acc_hi);
}

// Single-launch 60-CU persistent kernel:
// 1. Fuses (h_low, h_mid, h_high) -> h_cur_d via per-tap RMSNorm + fc_fuse
// 2. Runs K autoregressive 0-AllReduce draft steps starting from (anchor_tok, pos0), writing K draft IDs to out_toks[0..K-1]!
__global__ void __launch_bounds__(AG_CY_T, 1) k_ag_mtp_fuse_and_draft_k(
    qz_barrier_state * __restrict__ bst,
    const ag_mtp_args * __restrict__ A,
    const float * __restrict__ h_low,
    const float * __restrict__ h_mid,
    const float * __restrict__ h_high,
    int32_t anchor_tok,
    int pos0,
    int kv_start,
    int K_steps
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[3 * D];        // 7680 B
    __shared__ __attribute__((aligned(16))) float  s_as[3 * D / 32 + 16]; // 1024 B
    __shared__ float s_red[AG_CY_W];
    __shared__ float s_bv[AG_CY_W];
    __shared__ int32_t s_bi[AG_CY_W];
    __shared__ int32_t s_cur_tok;

    const int tid = threadIdx.x, nb = gridDim.x;
    const int wave = tid >> 6, lane = tid & 63;
    const int gw = wave * nb + blockIdx.x, nw_tot = nb * AG_CY_W;
    const float eps = A->rms_eps;
    int kb = 0;

    auto bar = [&]() { qz_grid_barrier(bst, ++kb); };
    auto bsum = [&](float v) -> float {
        __syncthreads();
        v = qz_wsum_dpp(v);
        if (lane == 0) s_red[wave] = v;
        __syncthreads();
        float t = 0.0f;
        #pragma unroll
        for (int w = 0; w < AG_CY_W; ++w) t += s_red[w];
        return t;
    };

    // Helper: RMSNorm(src, nw) -> Q8_0 packed into s_aq[dst_off..] & s_as[dst_off/32..]
    auto norm_quant_2560 = [&](const float * src, const float * nw, int dst_off) {
        const float4 * sp4 = reinterpret_cast<const float4 *>(qz_gp(src));
        float ss = 0.0f;
        #pragma unroll 1
        for (int i = tid; i < D / 4; i += AG_CY_T) {
            const float4 v = sp4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inv = rsqrtf(bsum(ss) / float(D) + eps);
        const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(nw));
        unsigned int * qv4 = reinterpret_cast<unsigned int *>(s_aq + dst_off);
        float * qs = s_as + (dst_off >> 5);
        #pragma unroll 1
        for (int base = 0; base < D / 4; base += AG_CY_T) {
            const int i = base + tid;
            if (i < D / 4) {
                const float4 r = sp4[i], w = nw4[i];
                const float x0 = r.x * inv * w.x, x1 = r.y * inv * w.y;
                const float x2 = r.z * inv * w.z, x3 = r.w * inv * w.w;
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
        __syncthreads();
    };

    // 0. Multi-Layer Feature Fusion: fc_fuse(concat(norm_l(h_low), norm_m(h_mid), norm_f(h_high))) -> h_cur_d
    norm_quant_2560(h_low,  A->norm_l, 0);
    norm_quant_2560(h_mid,  A->norm_m, D);
    norm_quant_2560(h_high, A->norm_f, 2 * D);
    if (tid < 16) s_as[(3 * D) / 32 + tid] = 0.0f;
    __syncthreads();

    #pragma unroll 1
    for (int r = gw; r < D; r += nw_tot) {
        const float acc = ag_mtp_dot_k<3 * D>(A->fc_fuse.v, A->fc_fuse.s, r, s_aq, s_as, lane);
        if (lane == 0) qz_gp(A->h_cur_d)[r] = acc;
    }
    if (tid == 0) s_cur_tok = anchor_tok;
    bar();

    // 1. K Autoregressive 0-AllReduce Draft Steps!
    #pragma unroll 1
    for (int step = 0; step < K_steps; ++step) {
        const int32_t tok = s_cur_tok;
        const int pos = pos0 + step;

        // 1a. norm_h(h_cur_d) + norm_e(embed[tok]) -> Q8_0 [5120] -> fc_in -> x_d[2560]
        norm_quant_2560(A->h_cur_d, A->norm_h, 0);
        {
            // Dequantize embed[tok] into x_d temporarily, then RMSNorm+Q8 into s_aq[D..]
            for (int i = tid; i < D; i += AG_CY_T) {
                const float sc = __half2float(A->embed.s[int64_t(tok) * (D / 32) + (i >> 5)]);
                qz_gp(A->x_d)[i] = sc * float(A->embed.v[int64_t(tok) * D + i]);
            }
            __syncthreads();
            // Note: block-local x_d is identical across all blocks, safe to read right after __syncthreads via bar
        }
        bar();
        norm_quant_2560(A->x_d, A->norm_e, D);
        if (tid < 16) s_as[(2 * D) / 32 + tid] = 0.0f;
        __syncthreads();

        #pragma unroll 1
        for (int r = gw; r < D; r += nw_tot) {
            const float acc = ag_mtp_dot_k<2 * D>(A->fc_in.v, A->fc_in.s, r, s_aq, s_as, lane);
            if (lane == 0) qz_gp(A->x_d)[r] = acc;
        }
        bar();

        // 1b. attn_norm(x_d) -> Q8_0 -> fused Q[2560] + K[512] + V[512]
        norm_quant_2560(A->x_d, A->attn_norm, 0);
        if (tid < 16) s_as[D / 32 + tid] = 0.0f;
        __syncthreads();

        constexpr int N_QKV = MTP_NQ * MTP_HD + 2 * MTP_NKV * MTP_HD; // 3584
        #pragma unroll 1
        for (int r = gw; r < N_QKV; r += nw_tot) {
            const int8_t * wv; const __half * ws; float * dst; int rl;
            if (r < MTP_NQ * MTP_HD) {
                wv = A->q_proj.v; ws = A->q_proj.s; dst = qz_gp(A->q_d); rl = r;
            } else if (r < (MTP_NQ + MTP_NKV) * MTP_HD) {
                wv = A->k_proj.v; ws = A->k_proj.s; dst = qz_gp(A->k_d); rl = r - MTP_NQ * MTP_HD;
            } else {
                wv = A->v_proj.v; ws = A->v_proj.s; dst = qz_gp(A->v_d); rl = r - (MTP_NQ + MTP_NKV) * MTP_HD;
            }
            const float acc = ag_dot_2560(wv, ws, rl, s_aq, s_as, lane);
            if (lane == 0) dst[rl] = acc;
        }
        bar();

        // 1c. RoPE (relative to kv_start so 4K..1M context stays in-distribution!) + Ring KV Write
        const int kv_slot = pos & (MTP_KV_WIN - 1);
        const int rope_pos = pos - kv_start;
        if (blockIdx.x < MTP_NQ) {
            const int h = blockIdx.x;
            if (tid < MTP_HD / 2) {
                const float ang = float(rope_pos) * A->inv_freq[tid];
                const float c = cosf(ang), s = sinf(ang);
                float * qh = qz_gp(A->q_d) + h * MTP_HD;
                const float x0 = qh[tid], x1 = qh[tid + MTP_HD / 2];
                qh[tid]              = x0 * c - x1 * s;
                qh[tid + MTP_HD / 2] = x1 * c + x0 * s;
            }
        } else if (blockIdx.x < MTP_NQ + MTP_NKV) {
            const int h = blockIdx.x - MTP_NQ;
            if (tid < MTP_HD / 2) {
                const float ang = float(rope_pos) * A->inv_freq[tid];
                const float c = cosf(ang), s = sinf(ang);
                const float * kh = qz_gp(A->k_d) + h * MTP_HD;
                const float x0 = kh[tid], x1 = kh[tid + MTP_HD / 2];
                __half * kd = qz_gp(A->k_cache) + (size_t(kv_slot) * MTP_NKV + h) * MTP_HD;
                kd[tid]              = __float2half(x0 * c - x1 * s);
                kd[tid + MTP_HD / 2] = __float2half(x1 * c + x0 * s);
            }
            if (tid < MTP_HD) {
                qz_gp(A->v_cache)[(size_t(kv_slot) * MTP_NKV + h) * MTP_HD + tid] =
                    __float2half(qz_gp(A->v_d)[h * MTP_HD + tid]);
            }
        }
        bar();

        // 1d. Causal GQA-20/4 Attention (1 block per Q head -> blocks 0..19, 8 waves/head)
        if (blockIdx.x < MTP_NQ) {
            const int h = blockIdx.x;
            const int kvh = h / (MTP_NQ / MTP_NKV);
            const int p_win_start = (pos + 1 > MTP_KV_WIN) ? (pos + 1 - MTP_KV_WIN) : 0;
            const int p_start = (kv_start > p_win_start) ? kv_start : p_win_start;
            const int win_len = pos + 1 - p_start;
            const float sc = rsqrtf(float(MTP_HD));
            const float q0 = qz_gp(A->q_d)[h * MTP_HD + lane] * sc;
            const float q1 = qz_gp(A->q_d)[h * MTP_HD + 64 + lane] * sc;

            // Split win_len across 8 waves, then merge in LDS
            const int i0 = (win_len * wave) / AG_CY_W;
            const int i1 = (win_len * (wave + 1)) / AG_CY_W;
            float m_max = -1e30f, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f;
            #pragma unroll 1
            for (int ii = i0; ii < i1; ++ii) {
                const int sl = (p_start + ii) & (MTP_KV_WIN - 1);
                const size_t base = (size_t(sl) * MTP_NKV + kvh) * MTP_HD;
                const __half * kr = qz_gp(A->k_cache) + base;
                const float dot = qz_wsum_dpp(q0 * __half2float(kr[lane]) + q1 * __half2float(kr[64 + lane]));
                const float mn = fmaxf(m_max, dot);
                const float al = expf(m_max - mn);
                const float w  = expf(dot - mn);
                l_sum = l_sum * al + w;
                const __half * vr = qz_gp(A->v_cache) + base;
                o0 = o0 * al + w * __half2float(vr[lane]);
                o1 = o1 * al + w * __half2float(vr[64 + lane]);
                m_max = mn;
            }
            // Merge 8 waves via s_aq (reused as float[8][128] = 4 KB!)
            float * sm_o = reinterpret_cast<float *>(s_aq);
            sm_o[wave * MTP_HD + lane]      = o0;
            sm_o[wave * MTP_HD + 64 + lane] = o1;
            if (lane == 0) { s_red[wave] = m_max; s_bv[wave] = l_sum; }
            __syncthreads();

            if (wave == 0) {
                float M = -1e30f;
                #pragma unroll
                for (int w = 0; w < AG_CY_W; ++w) M = fmaxf(M, s_red[w]);
                float L = 0.0f, a0 = 0.0f, a1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < AG_CY_W; ++w) {
                    const float lw = s_bv[w];
                    if (lw > 0.0f) {
                        const float wt = expf(s_red[w] - M);
                        L  += wt * lw;
                        a0 += wt * sm_o[w * MTP_HD + lane];
                        a1 += wt * sm_o[w * MTP_HD + 64 + lane];
                    }
                }
                const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
                qz_gp(A->attn_o_d)[h * MTP_HD + lane]      = a0 * inv_l;
                qz_gp(A->attn_o_d)[h * MTP_HD + 64 + lane] = a1 * inv_l;
            }
        }
        bar();

        // 1e. Quant attn_o_d -> Q8_0 -> o_proj + residual x_d
        {
            const float4 * sp4 = reinterpret_cast<const float4 *>(qz_gp(A->attn_o_d));
            #pragma unroll 1
            for (int base = 0; base < D / 4; base += AG_CY_T) {
                const int i = base + tid;
                if (i < D / 4) {
                    const float4 v = sp4[i];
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
            if (tid < 16) s_as[D / 32 + tid] = 0.0f;
            __syncthreads();
        }
        #pragma unroll 1
        for (int r = gw; r < D; r += nw_tot) {
            const float acc = ag_dot_2560(A->o_proj.v, A->o_proj.s, r, s_aq, s_as, lane);
            if (lane == 0) qz_gp(A->x_d)[r] += acc;
        }
        bar();

        // 1f. mlp_norm(x_d) -> Q8_0 -> fused gate[6144] + up[6144]
        norm_quant_2560(A->x_d, A->mlp_norm, 0);
        if (tid < 16) s_as[D / 32 + tid] = 0.0f;
        __syncthreads();

        #pragma unroll 1
        for (int r = gw; r < 2 * MTP_INTER; r += nw_tot) {
            const bool is_g = (r < MTP_INTER);
            const int rl = is_g ? r : (r - MTP_INTER);
            const int8_t * wv = is_g ? A->gate_proj.v : A->up_proj.v;
            const __half * ws = is_g ? A->gate_proj.s : A->up_proj.s;
            float * dst       = is_g ? qz_gp(A->mlp_g_d) : qz_gp(A->mlp_u_d);
            const float acc = ag_dot_2560(wv, ws, rl, s_aq, s_as, lane);
            if (lane == 0) dst[rl] = acc;
        }
        bar();

        // 1g. SiLU(g)*u -> Q8_0 [6144] in LDS -> down_proj + residual x_d -> h_cur_d!
        {
            const float4 * g4 = reinterpret_cast<const float4 *>(qz_gp(A->mlp_g_d));
            const float4 * u4 = reinterpret_cast<const float4 *>(qz_gp(A->mlp_u_d));
            #pragma unroll 1
            for (int base = 0; base < MTP_INTER / 4; base += AG_CY_T) {
                const int i = base + tid;
                if (i < MTP_INTER / 4) {
                    const float4 g = g4[i], u = u4[i];
                    const float v0 = ag_cy_silu(g.x) * u.x, v1 = ag_cy_silu(g.y) * u.y;
                    const float v2 = ag_cy_silu(g.z) * u.z, v3 = ag_cy_silu(g.w) * u.w;
                    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    am = qz_dpp_fmax<0xB1>(am);
                    am = qz_dpp_fmax<0x4E>(am);
                    am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.0f;
                    const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                    reinterpret_cast<unsigned int *>(s_aq)[i] =
                          (unsigned(qz_q8_code(v0, id)) & 0xffu)
                        | ((unsigned(qz_q8_code(v1, id)) & 0xffu) << 8)
                        | ((unsigned(qz_q8_code(v2, id)) & 0xffu) << 16)
                        | ((unsigned(qz_q8_code(v3, id)) & 0xffu) << 24);
                    if ((i & 7) == 0) s_as[i >> 3] = qz_q8_scale(d);
                }
            }
            if (tid < 16) s_as[MTP_INTER / 32 + tid] = 0.0f;
            __syncthreads();
        }
        #pragma unroll 1
        for (int r = gw; r < D; r += nw_tot) {
            const float acc = ag_mtp_dot_k<MTP_INTER>(A->down_proj.v, A->down_proj.s, r, s_aq, s_as, lane);
            if (lane == 0) qz_gp(A->h_cur_d)[r] = qz_gp(A->x_d)[r] + acc;
        }
        bar();

        // 1h. out_norm(h_cur_d) -> Q8_0 -> FR-Spec 32K draft_lm_head (2 rows/wave!) + Argmax -> d2t[winner]
        norm_quant_2560(A->h_cur_d, A->out_norm, 0);
        if (tid < 16) s_as[D / 32 + tid] = 0.0f;
        __syncthreads();

        float my_bv = -1e30f;
        int32_t my_bi = 0x7fffffff;
        const int n_short = A->shortlist_size;
        #pragma unroll 1
        for (int r = gw * 2; r < n_short; r += nw_tot * 2) {
            float v0, v1;
            ag_dot_2560_2r(A->draft_lm_head.v, A->draft_lm_head.s, r, s_aq, s_as, lane, v0, v1);
            if (lane == 0) {
                if (v0 > my_bv || (v0 == my_bv && r < my_bi)) { my_bv = v0; my_bi = r; }
                if (v1 > my_bv || (v1 == my_bv && (r + 1) < my_bi)) { my_bv = v1; my_bi = r + 1; }
            }
        }
        if (lane == 0) { s_bv[wave] = my_bv; s_bi[wave] = my_bi; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_bv[0]; int32_t bi = s_bi[0];
            #pragma unroll
            for (int w = 1; w < AG_CY_W; ++w) {
                if (s_bv[w] > bv || (s_bv[w] == bv && s_bi[w] < bi)) { bv = s_bv[w]; bi = s_bi[w]; }
            }
            qz_gp(A->blk_bv)[blockIdx.x] = bv;
            qz_gp(A->blk_bi)[blockIdx.x] = bi;
        }
        bar();

        if (tid == 0) {
            float bv = qz_gp(A->blk_bv)[0]; int32_t bi = qz_gp(A->blk_bi)[0];
            for (int b = 1; b < nb; ++b) {
                const float cv = qz_gp(A->blk_bv)[b];
                const int32_t ci = qz_gp(A->blk_bi)[b];
                if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
            }
            const int32_t next_tok = A->d2t[bi];
            s_cur_tok = next_tok;
            if (blockIdx.x == 0) qz_gp(A->out_toks)[step] = next_tok;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Fast Batched MTP KV Warmup (Prompt-KV) & Post-Verify KV Catchup (< 0.8 ms for 128 tok, < 0.15 ms for 1..3 tok!)
// Populates mtp.k_cache[pos0..pos0+N-1] and mtp.v_cache[pos0..pos0+N-1] from REAL target hidden states!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ag_mtp_tap_f32(const __half * p, size_t idx) { return __half2float(p[idx]); }
__device__ __forceinline__ float ag_mtp_tap_f32(const float  * p, size_t idx) { return p[idx]; }

template <typename TapT>
__global__ void __launch_bounds__(512, 1) k_ag_mtp_warm_prep_fuse(
    const ag_mtp_args * __restrict__ A,
    const TapT * __restrict__ h_low,
    const TapT * __restrict__ h_mid,
    const TapT * __restrict__ h_high,
    int N
) {
    __shared__ float s_red[8];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (t >= N) return;
    const float eps = A->rms_eps;
    constexpr int AS_STRIDE = (3 * D) / 32 + 16; // 256
    int8_t * dst_q = A->warm_aq + size_t(t) * (3 * D);
    float  * dst_s = A->warm_as + size_t(t) * AS_STRIDE;

    auto do_norm_q8 = [&](const TapT * src, const float * nw, int off_d) {
        float ss = 0.0f;
        for (int i = tid; i < D; i += 512) {
            const float v = ag_mtp_tap_f32(src, size_t(t) * D + i);
            ss += v * v;
        }
        ss = qz_wsum_dpp(ss);
        if (lane == 0) s_red[wave] = ss;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        const float inv = rsqrtf(tot / float(D) + eps);

        for (int base = 0; base < D; base += 512) {
            const int i = base + tid;
            if (i < D) {
                const float x = ag_mtp_tap_f32(src, size_t(t) * D + i) * inv * nw[i];
                const float am = qz_amax32(fabsf(x));
                const float d = am / 127.0f;
                const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                dst_q[off_d + i] = int8_t(qz_q8_code(x, id));
                if ((i & 31) == 0) dst_s[(off_d + i) >> 5] = qz_q8_scale(d);
            }
        }
        __syncthreads();
    };
    do_norm_q8(h_low,  A->norm_l, 0);
    do_norm_q8(h_mid,  A->norm_m, D);
    do_norm_q8(h_high, A->norm_f, 2 * D);
    if (tid < 16) dst_s[(3 * D) / 32 + tid] = 0.0f;
}

template <int K_DIM>
__global__ void __launch_bounds__(256, 4) k_ag_mtp_warm_gemm(
    const int8_t * __restrict__ wv, const __half * __restrict__ ws,
    const int8_t * __restrict__ aq_base, const float * __restrict__ as_base,
    float * __restrict__ out_base,
    int out_rows, int out_stride, int aq_stride, int as_stride, int N
) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (r >= out_rows) return;
    const int lane = threadIdx.x & 63, k32 = lane >> 1;
    constexpr int N_CH = (K_DIM + 1023) / 1024;
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(r)));
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * K_DIM), (short) 0, K_DIM, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (K_DIM / 32)),         (short) 0, K_DIM / 16, 0x00027000);

    // Tile 4 tokens at a time (reads weight row once per 4 tokens -> 4x HBM reuse, 0 spills!)
    for (int t0 = 0; t0 < N; t0 += 4) {
        const int nt = min(4, N - t0);
        float acc_lo[4] = {}, acc_hi[4] = {};
        #pragma unroll
        for (int c = 0; c < N_CH; ++c) {
            const unsigned int voff = unsigned(c * 1024 + lane * 16);
            const unsigned int soff = unsigned((c * 32 + k32) * 2);
            const bool ok = (voff < unsigned(K_DIM));
            const qz_v4u w = ok ? __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3)) : qz_v4u{0,0,0,0};
            const unsigned short sh = ok ? __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3) : 0;
            if (ok) {
                const float sw = __half2float(__ushort_as_half(sh));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < nt) {
                        const uint4 a = *(const uint4 *)(aq_base + size_t(t0 + j) * aq_stride + voff);
                        const float sa = as_base[size_t(t0 + j) * as_stride + c * 32 + k32];
                        int d = 0;
                        DOT4(d, w.x, a.x); DOT4(d, w.y, a.y); DOT4(d, w.z, a.z); DOT4(d, w.w, a.w);
                        d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                        const float term = float(d) * sw * sa;
                        if ((c & 1) == 0) acc_lo[j] += term;
                        else              acc_hi[j] += term;
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < nt) {
                const float v = qz_wsum_even32_exact(acc_lo[j] + acc_hi[j]);
                if (lane == 0) out_base[size_t(t0 + j) * out_stride + r] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(512, 1) k_ag_mtp_warm_prep_in(
    const ag_mtp_args * __restrict__ A,
    int N
) {
    __shared__ float s_red[8];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (t >= N) return;
    const float eps = A->rms_eps;
    const int64_t tok = int64_t(A->warm_toks[t]);
    constexpr int AS_STRIDE = (3 * D) / 32 + 16;
    int8_t * dst_q = A->warm_aq + size_t(t) * (2 * D);
    float  * dst_s = A->warm_as + size_t(t) * AS_STRIDE;

    // 1. norm_h(warm_h[t]) -> dst_q[0..D-1]
    {
        const float * src = A->warm_h + size_t(t) * D;
        float ss = 0.0f;
        for (int i = tid; i < D; i += 512) { const float v = src[i]; ss += v * v; }
        ss = qz_wsum_dpp(ss);
        if (lane == 0) s_red[wave] = ss;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        const float inv = rsqrtf(tot / float(D) + eps);
        for (int base = 0; base < D; base += 512) {
            const int i = base + tid;
            if (i < D) {
                const float x = src[i] * inv * A->norm_h[i];
                const float am = qz_amax32(fabsf(x));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                dst_q[i] = int8_t(qz_q8_code(x, id));
                if ((i & 31) == 0) dst_s[i >> 5] = qz_q8_scale(d);
            }
        }
        __syncthreads();
    }
    // 2. norm_e(embed[tok]) -> dst_q[D..2D-1]
    {
        float ss = 0.0f;
        for (int i = tid; i < D; i += 512) {
            const float sc = __half2float(A->embed.s[tok * (D / 32) + (i >> 5)]);
            const float v = sc * float(A->embed.v[tok * D + i]);
            ss += v * v;
        }
        ss = qz_wsum_dpp(ss);
        if (lane == 0) s_red[wave] = ss;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        const float inv = rsqrtf(tot / float(D) + eps);
        for (int base = 0; base < D; base += 512) {
            const int i = base + tid;
            if (i < D) {
                const float sc = __half2float(A->embed.s[tok * (D / 32) + (i >> 5)]);
                const float x = (sc * float(A->embed.v[tok * D + i])) * inv * A->norm_e[i];
                const float am = qz_amax32(fabsf(x));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                dst_q[D + i] = int8_t(qz_q8_code(x, id));
                if ((i & 31) == 0) dst_s[(D + i) >> 5] = qz_q8_scale(d);
            }
        }
        if (tid < 16) dst_s[(2 * D) / 32 + tid] = 0.0f;
    }
}

__global__ void __launch_bounds__(512, 1) k_ag_mtp_warm_prep_attn(
    const ag_mtp_args * __restrict__ A,
    int N
) {
    __shared__ float s_red[8];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (t >= N) return;
    const float eps = A->rms_eps;
    constexpr int AS_STRIDE = (3 * D) / 32 + 16;
    const float * src = A->warm_x + size_t(t) * D;
    int8_t * dst_q = A->warm_aq + size_t(t) * D;
    float  * dst_s = A->warm_as + size_t(t) * AS_STRIDE;

    float ss = 0.0f;
    for (int i = tid; i < D; i += 512) { const float v = src[i]; ss += v * v; }
    ss = qz_wsum_dpp(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    const float inv = rsqrtf(tot / float(D) + eps);
    for (int base = 0; base < D; base += 512) {
        const int i = base + tid;
        if (i < D) {
            const float x = src[i] * inv * A->attn_norm[i];
            const float am = qz_amax32(fabsf(x));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            dst_q[i] = int8_t(qz_q8_code(x, id));
            if ((i & 31) == 0) dst_s[i >> 5] = qz_q8_scale(d);
        }
    }
    if (tid < 16) dst_s[D / 32 + tid] = 0.0f;
}

__global__ void __launch_bounds__(256, 4) k_ag_mtp_warm_write_kv(
    const ag_mtp_args * __restrict__ A,
    int pos0, int kv_start, int N
) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (t >= N) return;
    const int pos = pos0 + t;
    const int kv_slot = pos & (MTP_KV_WIN - 1);
    const int rope_pos = pos - kv_start;
    constexpr int KV_DIM = MTP_NKV * MTP_HD; // 512
    const float * src_k = A->warm_kv + size_t(t) * (2 * KV_DIM);
    const float * src_v = src_k + KV_DIM;

    // 4 KV heads x 64 RoPE pairs = 256 threads!
    const int h = tid >> 6, i = tid & 63;
    const float ang = float(rope_pos) * A->inv_freq[i];
    const float c = cosf(ang), s = sinf(ang);
    const float x0 = src_k[h * MTP_HD + i], x1 = src_k[h * MTP_HD + i + 64];
    __half * kd = qz_gp(A->k_cache) + (size_t(kv_slot) * MTP_NKV + h) * MTP_HD;
    __half * vd = qz_gp(A->v_cache) + (size_t(kv_slot) * MTP_NKV + h) * MTP_HD;
    kd[i]      = __float2half(x0 * c - x1 * s);
    kd[i + 64] = __float2half(x1 * c + x0 * s);
    vd[i]      = __float2half(src_v[h * MTP_HD + i]);
    vd[i + 64] = __float2half(src_v[h * MTP_HD + i + 64]);
}

struct ag_mtp_engine {
    bool enabled = false;
    int dev = 0;
    int ncu = 60;
    qz_loader loader;
    qz_barrier_state * bst = nullptr;
    ag_mtp_args args_h{};
    ag_mtp_args * args_d = nullptr;
    int32_t * out_toks_h = nullptr;

    bool load(const char * path, int card0_dev, int card0_ncu, const ag_cy_q8 & card0_embed) {
        dev = card0_dev;
        ncu = card0_ncu;
        qz_gguf g;
        if (!g.open(path)) {
            fprintf(stderr, "agnes_mtp: failed to open %s\n", path);
            return false;
        }
        (void) hipSetDevice(dev);
        if (!loader.load(path, g, dev, -1)) {
            fprintf(stderr, "agnes_mtp: loader.load failed for %s\n", path);
            return false;
        }

        auto req_f32 = [&](const char * name) -> const float * {
            const auto * t = loader.get(name);
            if (!t) { fprintf(stderr, "agnes_mtp: missing tensor %s\n", name); return nullptr; }
            return reinterpret_cast<const float *>(t->vals);
        };
        auto req_q8 = [&](const char * name, ag_cy_q8 & dst) -> bool {
            const auto * t = loader.get(name);
            if (!t || t->type != GGML_TYPE_Q8_0) { fprintf(stderr, "agnes_mtp: missing Q8_0 %s\n", name); return false; }
            dst.v = reinterpret_cast<const int8_t *>(t->vals);
            dst.s = reinterpret_cast<const __half *>(t->scal);
            return true;
        };

        const auto * td2t = loader.get("mtp.d2t");
        if (!td2t) { fprintf(stderr, "agnes_mtp: missing mtp.d2t\n"); return false; }

        args_h = {};
        args_h.shortlist_size = int(td2t->ne0);
        args_h.rms_eps        = 1e-6f;
        args_h.d2t            = reinterpret_cast<const int32_t *>(td2t->vals);
        args_h.embed          = card0_embed;

        if (!(args_h.norm_l    = req_f32("mtp.norm_l.weight")) ||
            !(args_h.norm_m    = req_f32("mtp.norm_m.weight")) ||
            !(args_h.norm_f    = req_f32("mtp.norm_f.weight")) ||
            !(args_h.norm_h    = req_f32("mtp.norm_h.weight")) ||
            !(args_h.norm_e    = req_f32("mtp.norm_e.weight")) ||
            !(args_h.attn_norm = req_f32("mtp.layers.0.attn_norm.weight")) ||
            !(args_h.mlp_norm  = req_f32("mtp.layers.0.mlp_norm.weight")) ||
            !(args_h.out_norm  = req_f32("mtp.out_norm.weight"))) return false;

        if (!req_q8("mtp.fc_fuse.weight",            args_h.fc_fuse) ||
            !req_q8("mtp.fc_in.weight",              args_h.fc_in) ||
            !req_q8("mtp.layers.0.q_proj.weight",    args_h.q_proj) ||
            !req_q8("mtp.layers.0.k_proj.weight",    args_h.k_proj) ||
            !req_q8("mtp.layers.0.v_proj.weight",    args_h.v_proj) ||
            !req_q8("mtp.layers.0.o_proj.weight",    args_h.o_proj) ||
            !req_q8("mtp.layers.0.gate_proj.weight", args_h.gate_proj) ||
            !req_q8("mtp.layers.0.up_proj.weight",   args_h.up_proj) ||
            !req_q8("mtp.layers.0.down_proj.weight", args_h.down_proj) ||
            !req_q8("mtp.draft_lm_head.weight",      args_h.draft_lm_head)) return false;

        // RoPE inv_freq (theta = 1e6, HD = 128)
        float inv_f[MTP_HD / 2];
        for (int i = 0; i < MTP_HD / 2; ++i) inv_f[i] = 1.0f / powf(1000000.0f, float(2 * i) / float(MTP_HD));
        float * inv_d = nullptr;
        (void) hipMalloc(&inv_d, sizeof(inv_f));
        (void) hipMemcpy(inv_d, inv_f, sizeof(inv_f), hipMemcpyHostToDevice);
        args_h.inv_freq = inv_d;

        auto dalloc = [](auto ** p, size_t n) { (void) hipMalloc((void **) p, n * sizeof(**p)); };
        dalloc(&args_h.k_cache,  size_t(MTP_KV_WIN) * MTP_NKV * MTP_HD);
        dalloc(&args_h.v_cache,  size_t(MTP_KV_WIN) * MTP_NKV * MTP_HD);
        dalloc(&args_h.h_cur_d,  D);
        dalloc(&args_h.x_d,      D);
        dalloc(&args_h.q_d,      MTP_NQ * MTP_HD);
        dalloc(&args_h.k_d,      MTP_NKV * MTP_HD);
        dalloc(&args_h.v_d,      MTP_NKV * MTP_HD);
        dalloc(&args_h.attn_o_d, MTP_NQ * MTP_HD);
        dalloc(&args_h.mlp_g_d,  MTP_INTER);
        dalloc(&args_h.mlp_u_d,  MTP_INTER);
        dalloc(&args_h.blk_bv,   64);
        dalloc(&args_h.blk_bi,   64);
        dalloc(&args_h.out_toks, MTP_MAX_K);
        dalloc(&args_h.warm_aq,   size_t(MTP_WARM_MAX) * 3 * D);
        dalloc(&args_h.warm_as,   size_t(MTP_WARM_MAX) * ((3 * D) / 32 + 16));
        dalloc(&args_h.warm_h,    size_t(MTP_WARM_MAX) * D);
        dalloc(&args_h.warm_x,    size_t(MTP_WARM_MAX) * D);
        dalloc(&args_h.warm_kv,   size_t(MTP_WARM_MAX) * 2 * MTP_NKV * MTP_HD);
        dalloc(&args_h.warm_toks, MTP_WARM_MAX);
        dalloc(&bst, 1);
        dalloc(&args_d, 1);
        (void) hipHostMalloc((void **) &out_toks_h, MTP_MAX_K * sizeof(int32_t));
        (void) hipMemcpy(args_d, &args_h, sizeof(args_h), hipMemcpyHostToDevice);

        const qz_resident_kernel rk = { (const void *) k_ag_mtp_fuse_and_draft_k, 0, "k_ag_mtp_fuse_and_draft_k" };
        if (!qz_resident(dev, &rk, 1, ncu, AG_CY_T)) return false;

        enabled = true;
        fprintf(stderr, "agnes_mtp: loaded 0-AllReduce MTP-1 from %s (%.1f MB, shortlist=%d, KV_WIN=%d)\n",
                path, double(loader.need_bytes) / (1024.0 * 1024.0), args_h.shortlist_size, MTP_KV_WIN);
        return true;
    }

    void draft_k(hipStream_t st, const float * h_low, const float * h_mid, const float * h_high,
                 int32_t anchor_tok, int pos0, int kv_start, int K_steps, int32_t * out_drafts) {
        (void) hipSetDevice(dev);
        (void) hipMemsetAsync(bst, 0, sizeof(qz_barrier_state), st);
        hipLaunchKernelGGL(k_ag_mtp_fuse_and_draft_k, dim3(ncu), dim3(AG_CY_T), 0, st,
                           bst, args_d, h_low, h_mid, h_high, anchor_tok, pos0, kv_start, K_steps);
        (void) hipMemcpyAsync(out_toks_h, args_h.out_toks, size_t(K_steps) * sizeof(int32_t), hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);
        for (int i = 0; i < K_steps; ++i) out_drafts[i] = out_toks_h[i];
    }

    // Batched Prompt-KV Warmup (TapT=__half) or Post-Verify KV Catchup (TapT=float)
    template <typename TapT>
    void fill_kv_batch(hipStream_t st,
                       const TapT * h_low, const TapT * h_mid, const TapT * h_high,
                       const int32_t * toks_h, int pos0, int kv_start, int N) {
        if (!enabled || N <= 0) return;
        if (N > MTP_WARM_MAX) {
            const int skip = N - MTP_WARM_MAX;
            h_low  += size_t(skip) * D;
            h_mid  += size_t(skip) * D;
            h_high += size_t(skip) * D;
            toks_h += skip;
            pos0   += skip;
            N = MTP_WARM_MAX;
        }
        (void) hipSetDevice(dev);
        constexpr int AS_STRIDE = (3 * D) / 32 + 16;
        constexpr int KV_DIM = MTP_NKV * MTP_HD;
        (void) hipMemcpyAsync(args_h.warm_toks, toks_h, size_t(N) * sizeof(int32_t), hipMemcpyHostToDevice, st);
        k_ag_mtp_warm_prep_fuse<TapT><<<N, 512, 0, st>>>(args_d, h_low, h_mid, h_high, N);
        k_ag_mtp_warm_gemm<3 * D><<<D / 4, 256, 0, st>>>(
            args_h.fc_fuse.v, args_h.fc_fuse.s, args_h.warm_aq, args_h.warm_as,
            args_h.warm_h, D, D, 3 * D, AS_STRIDE, N);
        k_ag_mtp_warm_prep_in<<<N, 512, 0, st>>>(args_d, N);
        k_ag_mtp_warm_gemm<2 * D><<<D / 4, 256, 0, st>>>(
            args_h.fc_in.v, args_h.fc_in.s, args_h.warm_aq, args_h.warm_as,
            args_h.warm_x, D, D, 2 * D, AS_STRIDE, N);
        k_ag_mtp_warm_prep_attn<<<N, 512, 0, st>>>(args_d, N);
        k_ag_mtp_warm_gemm<D><<<KV_DIM / 4, 256, 0, st>>>(
            args_h.k_proj.v, args_h.k_proj.s, args_h.warm_aq, args_h.warm_as,
            args_h.warm_kv, KV_DIM, 2 * KV_DIM, D, AS_STRIDE, N);
        k_ag_mtp_warm_gemm<D><<<KV_DIM / 4, 256, 0, st>>>(
            args_h.v_proj.v, args_h.v_proj.s, args_h.warm_aq, args_h.warm_as,
            args_h.warm_kv + KV_DIM, KV_DIM, 2 * KV_DIM, D, AS_STRIDE, N);
        k_ag_mtp_warm_write_kv<<<N, 256, 0, st>>>(args_d, pos0, kv_start, N);
    }
};

} // namespace agnes
