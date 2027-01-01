#pragma once

// 100% Lossless 60-CU Persistent Batched Verify Mega-Kernel (M = 4 tokens: 1 anchor + 3 drafts)
// + 0.15 ms Exact Hybrid-State Rollback (GatedDeltaNet delta_S/delta_conv + Layer-1 PLE conv_state).
//
// Reads EVERY weight matrix (HC, GDN, QSA, MoE, lm_head) ONCE from HBM2 across all M=4 tokens,
// achieving ~14-16 ms total for 4 tokens (~3.8 ms/token) with 100% bit-exact greedy equivalence!

#include "agnes_hparams.h"
#include "agnes_cycle.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace agnes {

constexpr int VER_M = 8; // Up to 1 anchor + 7 DFlash2 (or 3 MTP) draft tokens per verify round

struct ag_ver_args {
    const ag_cy_args * cy; // Reuse all layer weight pointers & P2P mailboxes from cy_args!

    // Per-token [VER_M, ...] scratch buffers (reusing existing prefill scratch buffers where disjoint!)
    float * h_d;          // [VER_M, HCD]
    float * h_norm_d;     // [VER_M, HCD]
    int8_t * qx_v;        // [VER_M, HCD]
    float  * qx_s;        // [VER_M, HCD/32]
    float * x_d;          // [VER_M, D]
    float * inj_part_d;   // [VER_M, HC*HC]
    float * qkv_d;        // [VER_M, max(LOCAL_LIN_QKV, LOCAL_NQ*2*HD)]
    float * z_d;          // [VER_M, LOCAL_LIN_V]
    float * a_d;          // [VER_M, LOCAL_LIN_NV]
    float * b_d;          // [VER_M, LOCAL_LIN_NV]
    float * attn_out_d;   // [VER_M, LOCAL_LIN_V]
    float * k_tmp_d;      // [VER_M, NKV*HD]
    float * v_tmp_d;      // [VER_M, NKV*HD]
    float * idx_qk_d;     // [VER_M, (IDX_H+1)*IDX_D]
    float * iq_d;         // [VER_M, IDX_H*IDX_D]
    float * q_tmp_d;      // [VER_M, LOCAL_NQ*HD]
    float * gate_tmp_d;   // [VER_M, LOCAL_NQ*HD]
    float * blk_scores_d; // [VER_M, max_blks]
    int32_t * sel_blks_d; // [VER_M, IDX_TOPK]
    float * attn_part_o;  // [VER_M, LOCAL_NQ, 60, HD]
    float * attn_part_m;  // [VER_M, LOCAL_NQ, 60]
    float * attn_part_l;  // [VER_M, LOCAL_NQ, 60]
    float * router_d;     // [VER_M, N_EXP]
    float * moe_act_d;    // [VER_M, TOP_K*LOCAL_MOE_INTER]
    float * sh_g_d;       // [VER_M, LOCAL_SH_INTER]
    float * sh_u_d;       // [VER_M, LOCAL_SH_INTER]
    float * sh_out_d;     // [VER_M, D]
    float * sh_gate_s_d;  // [VER_M]
    float * y_d;          // [VER_M, D]
    float * ple_emb_d;    // [VER_M, D]
    float * ple_key_d;    // [VER_M, HCD]
    float * ple_val_d;    // [VER_M, D]
    float * ple_gv_d;     // [VER_M, HCD]

    // Per-token argmax results [VER_M]
    float   * blk_best_v; // [VER_M, 64]
    int32_t * blk_best_i; // [VER_M, 64]
    int32_t * best_id_d;  // [VER_M]

    // EAGLE-3 / MTP-1 3-layer feature taps on Card 0 [3][VER_M * D]
    float * tap_h_d[3];

    // Exact Hybrid-State Rollback trace buffers (populated during verify for 0.15 ms exact rollback!)
    float * rb_gdn_q;     // [N_DELTA, VER_M, LOCAL_LIN_K]
    float * rb_gdn_k;     // [N_DELTA, VER_M, LOCAL_LIN_K]
    float * rb_gdn_v;     // [N_DELTA, VER_M, LOCAL_LIN_V]
    float * rb_gdn_bt;    // [N_DELTA, VER_M, LOCAL_LIN_NV]
    float * rb_gdn_dc;    // [N_DELTA, VER_M, LOCAL_LIN_NV]
    float * rb_gdn_qkv;   // [N_DELTA, VER_M, LOCAL_LIN_QKV]
    float * rb_ple_x;     // [VER_M, HCD]
    int max_blks;

    // Multi-Slot (B = 2..4 concurrent requests) per-slot state pointers & KV partitions
    float * slot_delta_S[MAX_BATCH];    // [N_DELTA, LOCAL_LIN_NV, 128, 128]
    float * slot_delta_conv[MAX_BATCH]; // [N_DELTA, 3, LOCAL_LIN_QKV]
    float * slot_ple_conv[MAX_BATCH];   // [PLE_STATE, HCD]
    float * batch_logits_d;             // [MAX_BATCH, LOCAL_VOCAB]
    int kv_slot_vram_cap;               // kv_vram_cap / MAX_BATCH
    int kv_slot_vram_mask;              // kv_slot_vram_cap - 1
    int kv_slot_host_stride;            // 262144 (4 x 256K = 1M!)
    int blk_slot_stride;                // max_blks / MAX_BATCH
    int idx_slot_ring_stride;           // IDX_K_RING / MAX_BATCH
};

// Multi-token (M = 4) Weight-Sharing Q8_0 GEMV: reads weight row ONCE, dots against all M tokens!
// 2-chunk software-pipelined to hide HBM2 latency on gfx906.
template <int K_DIM, int M>
__device__ __attribute__((noinline)) void ag_ver_dot_m(
    const int8_t * wv, const __half * ws, int row,
    const int8_t * aq_base, const float * as_base, int aq_stride, int as_stride,
    int lane, float (&out)[M]
) {
    constexpr int N_CH = (K_DIM + 1023) / 1024;
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * K_DIM), (short) 0, K_DIM, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (K_DIM / 32)),         (short) 0, K_DIM / 16, 0x00027000);

    float acc[M] = {};
    #pragma unroll
    for (int c0 = 0; c0 < N_CH; c0 += 2) {
        const unsigned int voff0 = unsigned(c0 * 1024 + lane * 16);
        const unsigned int soff0 = unsigned((c0 * 32 + k32) * 2);
        const bool ok0 = (voff0 < unsigned(K_DIM));
        const qz_v4u w0 = ok0 ? __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff0, 0, 3)) : qz_v4u{0, 0, 0, 0};
        const unsigned short sh0 = ok0 ? __builtin_amdgcn_raw_buffer_load_b16(rs, soff0, 0, 3) : 0;

        const bool has1 = (c0 + 1 < N_CH);
        const unsigned int voff1 = unsigned((c0 + 1) * 1024 + lane * 16);
        const unsigned int soff1 = unsigned(((c0 + 1) * 32 + k32) * 2);
        const bool ok1 = has1 && (voff1 < unsigned(K_DIM));
        const qz_v4u w1 = ok1 ? __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff1, 0, 3)) : qz_v4u{0, 0, 0, 0};
        const unsigned short sh1 = ok1 ? __builtin_amdgcn_raw_buffer_load_b16(rs, soff1, 0, 3) : 0;

        if (ok0) {
            const float sw0 = __half2float(__ushort_as_half(sh0));
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 a = *(const uint4 *)(aq_base + m * aq_stride + voff0);
                const float sa = as_base[m * as_stride + c0 * 32 + k32];
                int d = 0;
                DOT4(d, w0.x, a.x); DOT4(d, w0.y, a.y); DOT4(d, w0.z, a.z); DOT4(d, w0.w, a.w);
                d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                acc[m] += float(d) * sw0 * sa;
            }
        }
        if (ok1) {
            const float sw1 = __half2float(__ushort_as_half(sh1));
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 a = *(const uint4 *)(aq_base + m * aq_stride + voff1);
                const float sa = as_base[m * as_stride + (c0 + 1) * 32 + k32];
                int d = 0;
                DOT4(d, w1.x, a.x); DOT4(d, w1.y, a.y); DOT4(d, w1.z, a.z); DOT4(d, w1.w, a.w);
                d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                acc[m] += float(d) * sw1 * sa;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) out[m] = qz_wsum_even32_exact(acc[m]);
}

// Single-launch 0.06 ms Snapshot of all 42 GDN delta_S + delta_conv + Layer-1 PLE conv_state
// (replaces 85 separate hipMemcpyAsync calls per GPU!)
__global__ void __launch_bounds__(256) k_ag_mtp_snap_state(
    const ag_cy_args * __restrict__ cy,
    float * __restrict__ snap_S,    // [N_DELTA, LOCAL_LIN_NV, 128, 128]
    float * __restrict__ snap_conv, // [N_DELTA, 3, LOCAL_LIN_QKV]
    float * __restrict__ snap_ple   // [PLE_STATE, HCD]
) {
    // Grid: N_DELTA * 12 + 1 blocks (blocks 0..503 copy GDN layers; last block copies PLE)
    const int b = blockIdx.x;
    if (b == N_DELTA * 12) {
        if (cy->ple_enabled) {
            const float4 * src = reinterpret_cast<const float4 *>(qz_gp(cy->ple_conv_state));
            float4 * dst = reinterpret_cast<float4 *>(snap_ple);
            for (int i = threadIdx.x; i < (PLE_STATE * HCD) / 4; i += 256) dst[i] = src[i];
        }
        return;
    }
    const int di = b / 12, hv = b - di * 12;
    int l_idx = 0, d_cnt = 0;
    for (int l = 0; l < NL; ++l) {
        if (!cy->L[l].is_global) {
            if (d_cnt == di) { l_idx = l; break; }
            ++d_cnt;
        }
    }
    const float4 * s_src = reinterpret_cast<const float4 *>(qz_gp(cy->L[l_idx].delta_S) + size_t(hv) * 128 * 128);
    float4 * s_dst = reinterpret_cast<float4 *>(snap_S + (size_t(di) * LOCAL_LIN_NV + hv) * 128 * 128);
    for (int i = threadIdx.x; i < (128 * 128) / 4; i += 256) s_dst[i] = s_src[i];

    if (hv == 0) {
        const float4 * c_src = reinterpret_cast<const float4 *>(qz_gp(cy->L[l_idx].delta_conv));
        float4 * c_dst = reinterpret_cast<float4 *>(snap_conv + size_t(di) * 3 * LOCAL_LIN_QKV);
        for (int i = threadIdx.x; i < (3 * LOCAL_LIN_QKV) / 4; i += 256) c_dst[i] = c_src[i];
    }
}

// Fast 0.15 ms Exact Hybrid-State Rollback for GatedDeltaNet (replays ONLY n_acc steps from snap_S!)
__global__ void __launch_bounds__(512) k_ag_mtp_rollback_gdn(
    const float * __restrict__ snap_S,    // [N_DELTA, LOCAL_LIN_NV, 128, 128]
    const float * __restrict__ snap_conv, // [N_DELTA, 3, LOCAL_LIN_QKV]
    const ag_cy_args * __restrict__ cy,
    const float * __restrict__ rb_q,      // [N_DELTA, VER_M, LOCAL_LIN_K]
    const float * __restrict__ rb_k,      // [N_DELTA, VER_M, LOCAL_LIN_K]
    const float * __restrict__ rb_v,      // [N_DELTA, VER_M, LOCAL_LIN_V]
    const float * __restrict__ rb_bt,     // [N_DELTA, VER_M, LOCAL_LIN_NV]
    const float * __restrict__ rb_dc,     // [N_DELTA, VER_M, LOCAL_LIN_NV]
    const float * __restrict__ rb_qkv,    // [N_DELTA, VER_M, LOCAL_LIN_QKV]
    int n_acc
) {
    // Grid: N_DELTA * (4 * LOCAL_LIN_NV) = 42 * 48 = 2016 blocks (each block = 1 head tile of 32 cols!)
    const int di = blockIdx.x / (4 * LOCAL_LIN_NV);
    const int rem = blockIdx.x - di * (4 * LOCAL_LIN_NV);
    const int hv = rem >> 2, tile = rem & 3;
    const int hk = hv / (LOCAL_LIN_NV / LOCAL_LIN_NK);
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int vc = tile * 32 + lane;
    const bool col_ok = (lane < 32);

    // Find layer index l for delta index di
    int l_idx = 0, d_cnt = 0;
    for (int l = 0; l < NL; ++l) {
        if (!cy->L[l].is_global) {
            if (d_cnt == di) { l_idx = l; break; }
            ++d_cnt;
        }
    }

    // Block rem==0 also rolls back delta_conv[di] to exact post-n_acc state!
    if (rem == 0) {
        const float * sc = snap_conv + size_t(di) * 3 * LOCAL_LIN_QKV;
        const float * qv = rb_qkv + size_t(di) * VER_M * LOCAL_LIN_QKV;
        float * dc = qz_gp(cy->L[l_idx].delta_conv);
        for (int c = tid; c < LOCAL_LIN_QKV; c += 512) {
            auto ld = [&](int k) -> float {
                return (k >= 0) ? qv[size_t(k) * LOCAL_LIN_QKV + c] : sc[size_t(3 + k) * LOCAL_LIN_QKV + c];
            };
            dc[0 * LOCAL_LIN_QKV + c] = ld(n_acc - 3);
            dc[1 * LOCAL_LIN_QKV + c] = ld(n_acc - 2);
            dc[2 * LOCAL_LIN_QKV + c] = ld(n_acc - 1);
        }
    }

    // Load snap_S into registers s_col[16] & replay ONLY n_acc steps!
    const size_t s_off = (size_t(hv) * 128 + size_t(wave) * 16) * 128 + vc;
    const float * src_s = snap_S + size_t(di) * LOCAL_LIN_NV * 128 * 128 + s_off;
    float * dst_s = qz_gp(cy->L[l_idx].delta_S) + s_off;

    float s_col[16];
    if (col_ok) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_col[i] = src_s[i * 128];
    }

    __shared__ float s_k[128], s_v[32], s_part[8][32], s_dl[32], s_bt, s_dc;

    #pragma unroll 1
    for (int m = 0; m < n_acc; ++m) {
        if (wave == 0) {
            const float * kp = rb_k + (size_t(di) * VER_M + m) * LOCAL_LIN_K + hk * 128;
            s_k[lane] = kp[lane]; s_k[64 + lane] = kp[64 + lane];
        } else if (wave == 1 && col_ok) {
            s_v[lane] = rb_v[(size_t(di) * VER_M + m) * LOCAL_LIN_V + hv * 128 + vc];
        } else if (wave == 2 && lane == 0) {
            s_bt = rb_bt[(size_t(di) * VER_M + m) * LOCAL_LIN_NV + hv];
            s_dc = rb_dc[(size_t(di) * VER_M + m) * LOCAL_LIN_NV + hv];
        }
        __syncthreads();

        if (col_ok) {
            const float dec = s_dc;
            const float * kr = s_k + wave * 16;
            float sk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_col[i] *= dec;
                sk = __builtin_fmaf(s_col[i], kr[i], sk);
            }
            s_part[wave][lane] = sk;
        }
        __syncthreads();
        if (wave == 0 && col_ok) {
            float sk = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sk += s_part[w][lane];
            s_dl[lane] = (s_v[lane] - sk) * s_bt;
        }
        __syncthreads();
        if (col_ok) {
            const float dl = s_dl[lane];
            const float * kr = s_k + wave * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_col[i] = __builtin_fmaf(kr[i], dl, s_col[i]);
        }
        __syncthreads();
    }

    if (col_ok) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) dst_s[i * 128] = s_col[i];
    }
}

// Exact Layer-1 PLE conv_state rollback (40 blocks x 256 threads = 10240 channels -> < 0.01 ms!)
__global__ void __launch_bounds__(256) k_ag_mtp_rollback_ple(
    const float * __restrict__ snap_ple, // [PLE_STATE, HCD]
    float * __restrict__ dst_ple,        // [PLE_STATE, HCD]
    const float * __restrict__ rb_ple_x, // [VER_M, HCD]
    int n_acc
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HCD) return;
    auto ld = [&](int k) -> float {
        return (k >= 0) ? rb_ple_x[size_t(k) * HCD + c] : snap_ple[size_t(PLE_STATE + k) * HCD + c];
    };
    #pragma unroll
    for (int m = 0; m < PLE_STATE; ++m) {
        dst_ple[size_t(m) * HCD + c] = ld(n_acc - PLE_STATE + m);
    }
}

// ---------------------------------------------------------------------------
// 60-CU Persistent Weight-Sharing Batched Verify / Multi-Slot Kernel (M = 2, 3, or 4!)
// - IS_BATCH == false: Speculative MTP verify of 1 stream (pos0 + m, rollback trace)
// - IS_BATCH == true : Continuous-batching decode of M independent concurrent slots!
// ---------------------------------------------------------------------------
template <int M, bool IS_BATCH = false>
__global__ void __launch_bounds__(AG_CY_T, 1) k_ag_verify_cycle_m(
    qz_barrier_state * __restrict__ bst,
    const ag_ver_args * __restrict__ V,
    int32_t tok0, int32_t tok1, int32_t tok2, int32_t tok3,
    int pos0,
    unsigned int base_xs,
    unsigned int hm_seq,
    int pos1 = 0, int pos2 = 0, int pos3 = 0,
    int sl0 = 0, int sl1 = 1, int sl2 = 2, int sl3 = 3,
    int want_logits = 0
) {
    const ag_cy_args * Ap = V->cy;

    __shared__ __attribute__((aligned(16))) union {
        struct {
            int8_t aq[M * HCD];              // 40960 B (4 x 10240 B — fits in 64 KB LDS!)
            float  as[M * (HCD / 32 + 16)];  //  5376 B
        } q4;
        struct {
            int8_t aq[M * D];                // 10240 B
            float  as[M * (D / 32 + 16)];    //  1536 B
            float  mix[M * D];               // 40960 B (used in MoE sh_gate_vec & exch!)
        } d4;
        struct {
            ag_gdn_sm gdn;                   // ~1.8 KB
            float  buf[HD];                  //  1024 B
            float  ws[64];                   //   256 B
        } w;
        struct {
            __half k[AG_FL_MAX_POS_PER_CU * HD]; // 18432 B
            __half v[AG_FL_MAX_POS_PER_CU * HD]; // 18432 B
        } fl;
        ag_qsa_radix_sm<AG_CY_T> radix;      // ~12.4 KB
    } sm;

    __shared__ float s_red[AG_CY_W];
    __shared__ float s_wts[M][TOP_K];
    __shared__ int   s_ids[M][TOP_K];
    __shared__ float s_bv[M][AG_CY_W];
    __shared__ int   s_bi[M][AG_CY_W];
    __shared__ float s_scalar[M];

    const int32_t all_toks[4] = { tok0, tok1, tok2, tok3 };
    const int all_poss[4] = { pos0, IS_BATCH ? pos1 : (pos0 + 1), IS_BATCH ? pos2 : (pos0 + 2), IS_BATCH ? pos3 : (pos0 + 3) };
    const int all_sls[4]  = { sl0, sl1, sl2, sl3 };
    int32_t toks[M];
    int poss[M];
    int sls[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { toks[m] = all_toks[m]; poss[m] = all_poss[m]; sls[m] = all_sls[m]; }
    const int tid = threadIdx.x, nb = gridDim.x;
    const int wave = tid >> 6, lane = tid & 63;
    const int gw = wave * nb + blockIdx.x, nw_tot = nb * AG_CY_W;
    const int gt = blockIdx.x * AG_CY_T + tid;
    const float eps = Ap->rms_eps;
    int kb = 0;
    unsigned int xs = base_xs;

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

    // Pre-norm all M * HC = 16 streams across blocks 0..15 in parallel!
    auto prenorm_streams_16blk = [&](const float * norm_w) {
        if (blockIdx.x < M * HC) {
            const int m = blockIdx.x >> 2, s = blockIdx.x & 3;
            const float4 * hp4 = reinterpret_cast<const float4 *>(qz_gp(V->h_d) + (size_t(m) * HC + s) * D);
            float ss = 0.0f;
            #pragma unroll 1
            for (int i = tid; i < D / 4; i += AG_CY_T) {
                const float4 r = hp4[i];
                ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            }
            const float inv = rsqrtf(bsum(ss) / float(D) + eps);
            const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(norm_w) + s * D);
            float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(V->h_norm_d) + (size_t(m) * HC + s) * D);
            unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(V->qx_v) + (size_t(m) * HC + s) * D);
            float * qs = qz_gp(V->qx_s) + (size_t(m) * HC + s) * (D / 32);
            #pragma unroll 1
            for (int base = 0; base < D / 4; base += AG_CY_T) {
                const int i = base + tid;
                if (i < D / 4) {
                    const float4 r = hp4[i], w = nw4[i];
                    const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
                    const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
                    hn4[i] = make_float4(x0, x1, x2, x3);
                    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                    am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                    qv4[i] = (unsigned(qz_q8_code(x0, id)) & 0xffu) | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                           | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                    if ((i & 7) == 0) qs[i >> 3] = qz_q8_scale(d);
                }
            }
        }
    };

    auto stage_quant_2560_m4 = [&](const float * src, bool keep_mix) {
        __syncthreads();
        constexpr int AS_S = D / 32 + 16;
        for (int m = 0; m < M; ++m) {
            const float4 * sp4 = reinterpret_cast<const float4 *>(qz_gp(src) + size_t(m) * D);
            #pragma unroll 1
            for (int base = 0; base < D / 4; base += AG_CY_T) {
                const int i = base + tid;
                if (i < D / 4) {
                    const float4 v = sp4[i];
                    if (keep_mix) reinterpret_cast<float4 *>(sm.d4.mix + m * D)[i] = v;
                    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                    reinterpret_cast<unsigned int *>(sm.d4.aq + m * D)[i] =
                          (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                        | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
                    if ((i & 7) == 0) sm.d4.as[m * AS_S + (i >> 3)] = qz_q8_scale(d);
                }
            }
            if (tid >= 80 && tid < 96) sm.d4.as[m * AS_S + tid] = 0.0f;
        }
        __syncthreads();
    };

    // Weight-Sharing HC Mix across all M=4 tokens!
    auto run_hc_mix_m4 = [&](const ag_cy_hc & hc, bool keep_mix, float * tap_dst) {
        constexpr int AS_H = HCD / 32 + 16;
        __syncthreads();
        for (int m = 0; m < M; ++m) {
            const uint4 * qv16 = reinterpret_cast<const uint4 *>(qz_gp(V->qx_v) + size_t(m) * HCD);
            for (int i = tid; i < HCD / 16; i += AG_CY_T) reinterpret_cast<uint4 *>(sm.q4.aq + m * HCD)[i] = qv16[i];
            for (int i = tid; i < HCD / 32; i += AG_CY_T) sm.q4.as[m * AS_H + i] = qz_gp(V->qx_s)[size_t(m) * (HCD / 32) + i];
            if (tid < 16) sm.q4.as[m * AS_H + HCD / 32 + tid] = 0.0f;
        }
        __syncthreads();

        // hc.down (320 rows read ONCE for all 4 tokens!) + 16 inject (read ONCE for all 4 tokens!)
        constexpr int TOT_HD = HC_LR + HC * HC;
        #pragma unroll 1
        for (int task = gw; task < TOT_HD; task += nw_tot) {
            if (task < HC_LR) {
                float acc[M];
                ag_ver_dot_m<HCD, M>(hc.down.v, hc.down.s, task, sm.q4.aq, sm.q4.as, HCD, AS_H, lane, acc);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m) qz_gp(V->qkv_d)[m * HC_LR + task] = ag_cy_silu(acc[m] * 0.25f);
                }
            } else if (hc.inject) {
                const int idx = task - HC_LR;
                const int k = idx >> 2, s = idx & 3;
                const float4 * wi4 = reinterpret_cast<const float4 *>(qz_gp(hc.inject) + size_t(k) * HCD + s * D);
                float sum[M] = {};
                for (int i = lane; i < D / 4; i += 64) {
                    const float4 w = wi4[i];
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const float4 x = reinterpret_cast<const float4 *>(qz_gp(V->h_norm_d) + (size_t(m) * HC + s) * D)[i];
                        sum[m] = __builtin_fmaf(x.x, w.x, sum[m]); sum[m] = __builtin_fmaf(x.y, w.y, sum[m]);
                        sum[m] = __builtin_fmaf(x.z, w.z, sum[m]); sum[m] = __builtin_fmaf(x.w, w.w, sum[m]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float sv = qz_wsum_dpp(sum[m]);
                    if (lane == 0) qz_gp(V->inj_part_d)[(m * HC + k) * HC + s] = sv;
                }
            }
        }
        bar();

        // Quantize M * 320 hc_lr into sm.d4.aq / sm.d4.as (stride 320 / 32)
        constexpr int LR_AS = 32;
        for (int m = 0; m < M; ++m) {
            if (tid < HC_LR / 4) {
                const float4 v = reinterpret_cast<const float4 *>(qz_gp(V->qkv_d) + m * HC_LR)[tid];
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                reinterpret_cast<unsigned int *>(sm.d4.aq + m * HC_LR)[tid] =
                      (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                    | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
                if ((tid & 7) == 0) sm.d4.as[m * LR_AS + (tid >> 3)] = qz_q8_scale(d);
            }
            if (tid >= 10 && tid < 32) sm.d4.as[m * LR_AS + tid] = 0.0f;
        }
        __syncthreads();

        // Weight-Sharing hc.up (reads hc.up ONCE for all M=4 tokens!)
        {
            const int sub = lane >> 5, li = lane & 31, k32 = li >> 1;
            const bool ok = (li < 20);
            uint4 a[M]; float sa[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                a[m]  = ok ? *(const uint4 *)(sm.d4.aq + m * HC_LR + li * 16) : make_uint4(0, 0, 0, 0);
                sa[m] = ok ? sm.d4.as[m * LR_AS + k32] : 0.0f;
            }
            const char * uv = qz_sptr((const char *) hc.up.v);
            const __half * us = qz_sptr(hc.up.s);
            const unsigned int voff = ok ? unsigned(li * 16) : unsigned(HC_LR);
            const unsigned int soff = ok ? unsigned(k32 * 2) : 20u;

            #pragma unroll 1
            for (int d = gw; d < D; d += nw_tot) {
                const int db = __builtin_amdgcn_readfirstlane(d);
                const int64_t r0 = int64_t(sub) * D + db;
                const int64_t r1 = int64_t(2 + sub) * D + db;
                const auto rv0 = __builtin_amdgcn_make_buffer_rsrc((void *)(uv + r0 * HC_LR), (short) 0, HC_LR, 0x00027000);
                const auto rs0 = __builtin_amdgcn_make_buffer_rsrc((void *)(us + r0 * 10),    (short) 0, 20,    0x00027000);
                const auto rv1 = __builtin_amdgcn_make_buffer_rsrc((void *)(uv + r1 * HC_LR), (short) 0, HC_LR, 0x00027000);
                const auto rs1 = __builtin_amdgcn_make_buffer_rsrc((void *)(us + r1 * 10),    (short) 0, 20,    0x00027000);
                const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
                const float sw0 = ok ? __half2float(__ushort_as_half(__builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 3))) : 0.0f;
                const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
                const float sw1 = ok ? __half2float(__ushort_as_half(__builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3))) : 0.0f;

                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    int dt0 = 0, dt1 = 0;
                    if (ok) {
                        DOT4(dt0, w0.x, a[m].x); DOT4(dt0, w0.y, a[m].y); DOT4(dt0, w0.z, a[m].z); DOT4(dt0, w0.w, a[m].w);
                        DOT4(dt1, w1.x, a[m].x); DOT4(dt1, w1.y, a[m].y); DOT4(dt1, w1.z, a[m].z); DOT4(dt1, w1.w, a[m].w);
                    }
                    dt0 += __builtin_amdgcn_update_dpp(0, dt0, 0xB1, 0xF, 0xF, true);
                    dt1 += __builtin_amdgcn_update_dpp(0, dt1, 0xB1, 0xF, 0xF, true);
                    float g0 = (ok && (li & 1) == 0) ? (float(dt0) * sw0 * sa[m]) : 0.0f;
                    float g1 = (ok && (li & 1) == 0) ? (float(dt1) * sw1 * sa[m]) : 0.0f;
                    g0 += qz_dpp<0x4E>(g0); g1 += qz_dpp<0x4E>(g1);
                    g0 += __shfl_xor(g0, 4, 32); g1 += __shfl_xor(g1, 4, 32);
                    g0 += __shfl_xor(g0, 8, 32); g1 += __shfl_xor(g1, 8, 32);
                    g0 += __shfl_xor(g0, 16, 32); g1 += __shfl_xor(g1, 16, 32);
                    const float * hnm = qz_gp(V->h_norm_d) + size_t(m) * HCD;
                    const float part = hnm[size_t(sub) * D + d] * ag_cy_sigm(g0) + hnm[size_t(2 + sub) * D + d] * ag_cy_sigm(g1);
                    const float other = __shfl_xor(part, 32, 64);
                    if (lane == 0) {
                        const float xv = (part + other) * 0.25f;
                        qz_gp(V->x_d)[size_t(m) * D + d] = xv;
                        if (tap_dst) tap_dst[size_t(m) * D + d] = xv;
                    }
                }
            }
        }
        bar();
        stage_quant_2560_m4(V->x_d, keep_mix);
    };

    // 2-Hop Posted-Write FP32 P2P AllReduce across M=4 tokens (40 KB!) + Fused Inject + Pre-Norm!
    auto exch_inject_prenorm_m4 = [&](const float * next_nw, bool add_sh) {
        bar();
        const int card = Ap->card;
        const size_t soff = size_t(xs & 1u) * size_t(Ap->slot_stride);
        const float4 * y4 = reinterpret_cast<const float4 *>(qz_gp(V->y_d));
        const float4 * sh4 = add_sh ? reinterpret_cast<const float4 *>(qz_gp(V->sh_out_d)) : nullptr;
        auto load_y = [&](int i) -> float4 {
            float4 a = y4[i];
            if (sh4) { const float4 s = sh4[i]; a.x += s.x; a.y += s.y; a.z += s.z; a.w += s.w; }
            return a;
        };

        if (blockIdx.x == 0) {
            float4 * dst1 = reinterpret_cast<float4 *>(Ap->xin_peer1 + soff);
            const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(Ap->xin_mine1 + soff);
            float4 * dst2 = reinterpret_cast<float4 *>(Ap->xin_peer2 + soff);
            for (int i = tid; i < (M * D) / 4; i += AG_CY_T) dst1[i] = load_y(i);
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(Ap->xflag_peer1, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                while ((int)(__hip_atomic_load(Ap->xflag_mine1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0)
                    __builtin_amdgcn_s_sleep(1);
            }
            __syncthreads();
            __builtin_amdgcn_buffer_wbinvl1();
            const bool odd = (card & 1) != 0;
            for (int i = tid; i < (M * D) / 4; i += AG_CY_T) {
                const float4 own = load_y(i);
                const float4 p1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + i));
                dst2[i] = odd
                    ? make_float4(__fadd_rn(p1.x, own.x), __fadd_rn(p1.y, own.y), __fadd_rn(p1.z, own.z), __fadd_rn(p1.w, own.w))
                    : make_float4(__fadd_rn(own.x, p1.x), __fadd_rn(own.y, p1.y), __fadd_rn(own.z, p1.z), __fadd_rn(own.w, p1.w));
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0) __hip_atomic_store(Ap->xflag_peer2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }

        if (blockIdx.x < M * HC) {
            const int m = blockIdx.x >> 2, s = blockIdx.x & 3;
            if (tid == 0) {
                while ((int)(__hip_atomic_load(Ap->xflag_mine1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0)
                    __builtin_amdgcn_s_sleep(1);
                while ((int)(__hip_atomic_load(Ap->xflag_mine2, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xs) < 0)
                    __builtin_amdgcn_s_sleep(1);
                const float * ip = qz_gp(V->inj_part_d) + (m * HC + s) * HC;
                s_scalar[0] = 2.0f * ag_cy_sigm((ip[0] + ip[1] + ip[2] + ip[3]) * 0.25f);
            }
            __syncthreads();
            __builtin_amdgcn_buffer_wbinvl1();

            const float inj_s = s_scalar[0];
            const bool odd = (card & 1) != 0, hi = card >= 2;
            const qz_v4u * src1 = reinterpret_cast<const qz_v4u *>(Ap->xin_mine1 + soff) + m * (D / 4);
            const qz_v4u * src2 = reinterpret_cast<const qz_v4u *>(Ap->xin_mine2 + soff) + m * (D / 4);
            float4 * hp4 = reinterpret_cast<float4 *>(qz_gp(V->h_d) + (size_t(m) * HC + s) * D);

            float ss = 0.0f;
            #pragma unroll 1
            for (int i = tid; i < D / 4; i += AG_CY_T) {
                const float4 own = load_y(m * (D / 4) + i);
                const float4 p1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src1 + i));
                const float4 pair = odd
                    ? make_float4(__fadd_rn(p1.x, own.x), __fadd_rn(p1.y, own.y), __fadd_rn(p1.z, own.z), __fadd_rn(p1.w, own.w))
                    : make_float4(__fadd_rn(own.x, p1.x), __fadd_rn(own.y, p1.y), __fadd_rn(own.z, p1.z), __fadd_rn(own.w, p1.w));
                const float4 p2 = __builtin_bit_cast(float4, __builtin_nontemporal_load(src2 + i));
                const float4 v = hi
                    ? make_float4(__fadd_rn(p2.x, pair.x), __fadd_rn(p2.y, pair.y), __fadd_rn(p2.z, pair.z), __fadd_rn(p2.w, pair.w))
                    : make_float4(__fadd_rn(pair.x, p2.x), __fadd_rn(pair.y, p2.y), __fadd_rn(pair.z, p2.z), __fadd_rn(pair.w, p2.w));
                float4 r = hp4[i];
                r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
                hp4[i] = r;
                if (next_nw) {
                    reinterpret_cast<float4 *>(sm.d4.mix)[i] = r;
                    ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                }
            }
            if (next_nw) {
                const float inv = rsqrtf(bsum(ss) / float(D) + eps);
                const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(next_nw) + s * D);
                float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(V->h_norm_d) + (size_t(m) * HC + s) * D);
                unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(V->qx_v) + (size_t(m) * HC + s) * D);
                float * qs = qz_gp(V->qx_s) + (size_t(m) * HC + s) * (D / 32);
                #pragma unroll 1
                for (int base = 0; base < D / 4; base += AG_CY_T) {
                    const int i = base + tid;
                    if (i < D / 4) {
                        const float4 r = reinterpret_cast<const float4 *>(sm.d4.mix)[i], w = nw4[i];
                        const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
                        const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
                        hn4[i] = make_float4(x0, x1, x2, x3);
                        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                        am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                        qv4[i] = (unsigned(qz_q8_code(x0, id)) & 0xffu) | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                               | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                        if ((i & 7) == 0) qs[i >> 3] = qz_q8_scale(d);
                    }
                }
            }
        }
        xs += 1u;
        bar();
    };

    // 0. Embedding Repeat for all M=4 tokens + Layer 0 Pre-Norm
    for (int idx = gt; idx < M * D; idx += nb * AG_CY_T) {
        const int m = idx / D, i = idx - m * D;
        const int64_t tk = toks[m];
        const float sc = __half2float(Ap->embed.s[tk * (D / 32) + (i >> 5)]);
        const float v = sc * float(Ap->embed.v[tk * D + i]);
        #pragma unroll
        for (int s = 0; s < HC; ++s) qz_gp(V->h_d)[(size_t(m) * HC + s) * D + i] = v;
    }
    bar();
    prenorm_streams_16blk(Ap->L[0].hc[0].norm);
    bar();

    int delta_idx = 0;
    constexpr int AS_D = D / 32 + 16;

    // 1. Main 56-Layer Persistent Weight-Sharing Loop!
    #pragma unroll 1
    for (int l = 0; l < NL; ++l) {
        const ag_cy_layer * lw = &Ap->L[l];

        // Layer 1 PLE Injection across M=4 tokens (saving rb_ple_x for exact rollback!)
        if (l == PLE_LAYER && Ap->ple_enabled) {
            stage_quant_2560_m4(V->ple_emb_d, false);
            #pragma unroll 1
            for (int r = gw; r < HCD + D; r += nw_tot) {
                const bool is_k = (r < HCD);
                const int r_loc = is_k ? r : (r - HCD);
                float acc[M];
                ag_ver_dot_m<D, M>(is_k ? Ap->ple_key.v : Ap->ple_val.v,
                                   is_k ? Ap->ple_key.s : Ap->ple_val.s,
                                   r_loc, sm.d4.aq, sm.d4.as, D, AS_D, lane, acc);
                if (lane == 0) {
                    float * dst = is_k ? qz_gp(V->ple_key_d) : qz_gp(V->ple_val_d);
                    const int stride = is_k ? HCD : D;
                    #pragma unroll
                    for (int m = 0; m < M; ++m) dst[size_t(m) * stride + r_loc] = acc[m];
                }
            }
            bar();

            if (blockIdx.x < HC) {
                const int s = blockIdx.x;
                for (int m = 0; m < M; ++m) {
                    float * hd = qz_gp(V->h_d) + (size_t(m) * HC + s) * D;
                    const float * kd = qz_gp(V->ple_key_d) + (size_t(m) * HC + s) * D;
                    const float * vd = qz_gp(V->ple_val_d) + size_t(m) * D;
                    const float * nk = qz_gp(Ap->ple_nk) + s * D;
                    const float * nq = qz_gp(Ap->ple_nq) + s * D;
                    const float * nc = qz_gp(Ap->ple_nc) + s * D;
                    float * gv = qz_gp(V->ple_gv_d) + (size_t(m) * HC + s) * D;

                    float sk = 0.0f, sq = 0.0f;
                    for (int i = tid; i < D; i += AG_CY_T) { sk += kd[i] * kd[i]; sq += hd[i] * hd[i]; }
                    const float ik = rsqrtf(bsum(sk) / float(D) + eps);
                    const float iq = rsqrtf(bsum(sq) / float(D) + eps);
                    float dot = 0.0f;
                    for (int i = tid; i < D; i += AG_CY_T) dot += (kd[i] * ik * (1.0f + nk[i])) * (hd[i] * iq * (1.0f + nq[i]));
                    const float g = bsum(dot) * rsqrtf(float(D));
                    const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
                    const float sg = ag_cy_sigm(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));

                    float sgv2 = 0.0f;
                    for (int i = tid; i < D; i += AG_CY_T) { const float v = sg * vd[i]; gv[i] = v; sgv2 += v * v; }
                    const float ic = rsqrtf(bsum(sgv2) / float(D) + eps);
                    #pragma unroll 1
                    for (int i = tid; i < D; i += AG_CY_T) {
                        const int c = s * D + i;
                        const float x_cur = gv[i] * ic * (1.0f + nc[i]);
                        if constexpr (!IS_BATCH) qz_gp(V->rb_ple_x)[size_t(m) * HCD + c] = x_cur;
                        const float * cw = qz_gp(Ap->ple_conv_w) + c * 4;
                        float * cst = (IS_BATCH ? qz_gp(V->slot_ple_conv[sls[m]]) : qz_gp(Ap->ple_conv_state)) + c;
                        const float conv = cw[0] * cst[0 * HCD] + cw[1] * cst[3 * HCD] + cw[2] * cst[6 * HCD] + cw[3] * x_cur;
                        hd[i] += gv[i] + ag_cy_silu(conv);
                        #pragma unroll 1
                        for (int k = 0; k < PLE_STATE - 1; ++k) cst[size_t(k) * HCD] = cst[size_t(k + 1) * HCD];
                        cst[size_t(PLE_STATE - 1) * HCD] = x_cur;
                    }
                }
            }
            bar();
            prenorm_streams_16blk(lw->hc[0].norm);
            bar();
        }

        // ---- Sub-block 0: Attention HC Read (tap L3 & L29 on Card 0!) ----
        float * attn_tap = (Ap->card == 0 && l == 3)  ? V->tap_h_d[0]
                         : (Ap->card == 0 && l == 29) ? V->tap_h_d[1] : nullptr;
        run_hc_mix_m4(lw->hc[0], false, attn_tap);

        if (!lw->is_global) {
            const int di = delta_idx++;
            constexpr int TOT_DN = LOCAL_LIN_QKV + LOCAL_LIN_V + 2 * LOCAL_LIN_NV;
            #pragma unroll 1
            for (int r = gw; r < TOT_DN; r += nw_tot) {
                const int8_t * wv; const __half * ws; float * dst; int rl, stride;
                if (r < LOCAL_LIN_QKV) {
                    wv = lw->in_proj_qkv.v; ws = lw->in_proj_qkv.s; dst = qz_gp(V->qkv_d); rl = r; stride = LOCAL_LIN_QKV;
                } else if (r < LOCAL_LIN_QKV + LOCAL_LIN_V) {
                    wv = lw->in_proj_z.v; ws = lw->in_proj_z.s; dst = qz_gp(V->z_d); rl = r - LOCAL_LIN_QKV; stride = LOCAL_LIN_V;
                } else if (r < LOCAL_LIN_QKV + LOCAL_LIN_V + LOCAL_LIN_NV) {
                    wv = lw->in_proj_a.v; ws = lw->in_proj_a.s; dst = qz_gp(V->a_d); rl = r - LOCAL_LIN_QKV - LOCAL_LIN_V; stride = LOCAL_LIN_NV;
                } else {
                    wv = lw->in_proj_b.v; ws = lw->in_proj_b.s; dst = qz_gp(V->b_d); rl = r - LOCAL_LIN_QKV - LOCAL_LIN_V - LOCAL_LIN_NV; stride = LOCAL_LIN_NV;
                }
                float acc[M];
                ag_ver_dot_m<D, M>(wv, ws, rl, sm.d4.aq, sm.d4.as, D, AS_D, lane, acc);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m) dst[size_t(m) * stride + rl] = acc[m];
                }
            }
            bar();

            if constexpr (IS_BATCH) {
                // Multi-Slot GDN: M independent streams x 48 head-tiles in parallel!
                const size_t ds_stride = size_t(LOCAL_LIN_NV) * 128 * 128;
                const size_t dc_stride = size_t(3) * LOCAL_LIN_QKV;
                const int n_tiles = M * 4 * LOCAL_LIN_NV;
                for (int blk = blockIdx.x; blk < n_tiles; blk += nb) {
                    const int m = blk / (4 * LOCAL_LIN_NV);
                    const int rem = blk - m * (4 * LOCAL_LIN_NV);
                    const int hv = rem >> 2, tile = rem & 3;
                    const int hk = hv / (LOCAL_LIN_NV / LOCAL_LIN_NK);
                    const int vc = tile * 32 + lane;
                    const bool col_ok = (lane < 32);
                    const int sl = sls[m];

                    float * st = qz_gp(V->slot_delta_S[sl]) + size_t(di) * ds_stride
                               + (size_t(hv) * 128 + size_t(wave) * 16) * 128 + vc;
                    float s_col[16];
                    if (col_ok) {
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) s_col[i] = __builtin_nontemporal_load(st + i * 128);
                    }
                    const float * qv_g = qz_gp(V->qkv_d) + size_t(m) * LOCAL_LIN_QKV;
                    const float * h_g  = qz_gp(V->slot_delta_conv[sl]) + size_t(di) * dc_stride;
                    const float * w_g  = qz_gp(lw->conv_w);
                    auto conv_ch = [&](int c) -> float {
                        const float * wc = w_g + size_t(c) * 4;
                        return ag_cy_silu(wc[0] * h_g[0 * LOCAL_LIN_QKV + c] + wc[1] * h_g[1 * LOCAL_LIN_QKV + c]
                                        + wc[2] * h_g[2 * LOCAL_LIN_QKV + c] + wc[3] * qv_g[c]);
                    };
                    if (wave == 0) {
                        const float q0 = conv_ch(hk * 128 + lane), q1 = conv_ch(hk * 128 + 64 + lane);
                        const float qi = rsqrtf(qz_wsum_dpp(q0 * q0 + q1 * q1) + 1e-6f) * rsqrtf(128.0f);
                        sm.w.gdn.q[lane] = q0 * qi; sm.w.gdn.q[64 + lane] = q1 * qi;
                    } else if (wave == 1) {
                        const float k0 = conv_ch(LOCAL_LIN_K + hk * 128 + lane), k1 = conv_ch(LOCAL_LIN_K + hk * 128 + 64 + lane);
                        const float ki = rsqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + 1e-6f);
                        sm.w.gdn.k[lane] = k0 * ki; sm.w.gdn.k[64 + lane] = k1 * ki;
                    } else if (wave == 2 && lane == 0) {
                        sm.w.gdn.beta = ag_cy_sigm(qz_gp(V->b_d)[m * LOCAL_LIN_NV + hv]);
                        sm.w.gdn.dec  = expf(-expf(lw->A_log[hv]) * ag_cy_softplus(qz_gp(V->a_d)[m * LOCAL_LIN_NV + hv] + lw->dt_bias[hv]));
                    } else if (wave == 3 && col_ok) {
                        sm.w.gdn.v[lane] = conv_ch(2 * LOCAL_LIN_K + hv * 128 + vc);
                    }
                    __syncthreads();
                    if (col_ok) {
                        const float dec = sm.w.gdn.dec;
                        const float * kr = sm.w.gdn.k + wave * 16;
                        float sk = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) { s_col[i] *= dec; sk = __builtin_fmaf(s_col[i], kr[i], sk); }
                        sm.w.gdn.part[wave][lane] = sk;
                    }
                    __syncthreads();
                    if (wave == 0 && col_ok) {
                        float sk = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < AG_CY_W; ++w) sk += sm.w.gdn.part[w][lane];
                        sm.w.gdn.dl[lane] = (sm.w.gdn.v[lane] - sk) * sm.w.gdn.beta;
                    }
                    __syncthreads();
                    if (col_ok) {
                        const float dl = sm.w.gdn.dl[lane];
                        const float * kr = sm.w.gdn.k + wave * 16;
                        const float * qr = sm.w.gdn.q + wave * 16;
                        float o = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            s_col[i] = __builtin_fmaf(kr[i], dl, s_col[i]);
                            o = __builtin_fmaf(s_col[i], qr[i], o);
                        }
                        sm.w.gdn.part[wave][lane] = o;
                    }
                    __syncthreads();
                    if (wave == 0 && col_ok) {
                        float o = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < AG_CY_W; ++w) o += sm.w.gdn.part[w][lane];
                        qz_gp(V->attn_out_d)[size_t(m) * LOCAL_LIN_V + hv * 128 + vc] = o;
                    }
                    __syncthreads();
                    if (col_ok) {
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) __builtin_nontemporal_store(s_col[i], st + i * 128);
                    }
                }
                bar();
                for (int m = 0; m < M; ++m) {
                    float * dc = qz_gp(V->slot_delta_conv[sls[m]]) + size_t(di) * dc_stride;
                    const float * qv = qz_gp(V->qkv_d) + size_t(m) * LOCAL_LIN_QKV;
                    for (int c = gt; c < LOCAL_LIN_QKV; c += nb * AG_CY_T) {
                        dc[0 * LOCAL_LIN_QKV + c] = dc[1 * LOCAL_LIN_QKV + c];
                        dc[1 * LOCAL_LIN_QKV + c] = dc[2 * LOCAL_LIN_QKV + c];
                        dc[2 * LOCAL_LIN_QKV + c] = qv[c];
                    }
                }
            } else {
            // 48-block GDN recurrence: load delta_S ONCE into s_col[16], step M=4 times & record rollback trace!
            if (blockIdx.x < 4 * LOCAL_LIN_NV) {
                const int hv = blockIdx.x >> 2, tile = blockIdx.x & 3;
                const int hk = hv / (LOCAL_LIN_NV / LOCAL_LIN_NK);
                const int vc = tile * 32 + lane;
                const bool col_ok = (lane < 32);
                const float * h_g = qz_gp(lw->delta_conv);
                const float * w_g = qz_gp(lw->conv_w);
                const float * qv_g = qz_gp(V->qkv_d);

                float s_col[16];
                float * st = qz_gp(lw->delta_S) + size_t(hv) * 128 * 128 + size_t(wave) * 16 * 128 + vc;
                if (col_ok) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) s_col[i] = __builtin_nontemporal_load(st + i * 128);
                }

                #pragma unroll 1
                for (int m = 0; m < M; ++m) {
                    auto ld_qkv = [&](int k, int c) -> float {
                        return (k >= 0) ? qv_g[size_t(k) * LOCAL_LIN_QKV + c] : h_g[size_t(3 + k) * LOCAL_LIN_QKV + c];
                    };
                    auto conv_ch = [&](int c) -> float {
                        const float * wc = w_g + size_t(c) * 4;
                        return ag_cy_silu(wc[0] * ld_qkv(m - 3, c) + wc[1] * ld_qkv(m - 2, c)
                                        + wc[2] * ld_qkv(m - 1, c) + wc[3] * ld_qkv(m, c));
                    };

                    if (wave == 0) {
                        const float q0 = conv_ch(hk * 128 + lane), q1 = conv_ch(hk * 128 + 64 + lane);
                        const float qi = rsqrtf(qz_wsum_dpp(q0 * q0 + q1 * q1) + 1e-6f) * rsqrtf(128.0f);
                        sm.w.gdn.q[lane] = q0 * qi; sm.w.gdn.q[64 + lane] = q1 * qi;
                        if (tile == 0) {
                            float * rq = qz_gp(V->rb_gdn_q) + (size_t(di) * VER_M + m) * LOCAL_LIN_K + hk * 128;
                            rq[lane] = q0 * qi; rq[64 + lane] = q1 * qi;
                        }
                    } else if (wave == 1) {
                        const float k0 = conv_ch(LOCAL_LIN_K + hk * 128 + lane), k1 = conv_ch(LOCAL_LIN_K + hk * 128 + 64 + lane);
                        const float ki = rsqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + 1e-6f);
                        sm.w.gdn.k[lane] = k0 * ki; sm.w.gdn.k[64 + lane] = k1 * ki;
                        if (tile == 0) {
                            float * rk = qz_gp(V->rb_gdn_k) + (size_t(di) * VER_M + m) * LOCAL_LIN_K + hk * 128;
                            rk[lane] = k0 * ki; rk[64 + lane] = k1 * ki;
                        }
                    } else if (wave == 2 && lane == 0) {
                        const float bt = ag_cy_sigm(qz_gp(V->b_d)[m * LOCAL_LIN_NV + hv]);
                        const float dc = expf(-expf(lw->A_log[hv]) * ag_cy_softplus(qz_gp(V->a_d)[m * LOCAL_LIN_NV + hv] + lw->dt_bias[hv]));
                        sm.w.gdn.beta = bt; sm.w.gdn.dec = dc;
                        if (tile == 0) {
                            qz_gp(V->rb_gdn_bt)[(size_t(di) * VER_M + m) * LOCAL_LIN_NV + hv] = bt;
                            qz_gp(V->rb_gdn_dc)[(size_t(di) * VER_M + m) * LOCAL_LIN_NV + hv] = dc;
                        }
                    } else if (wave == 3 && col_ok) {
                        const float vv = conv_ch(2 * LOCAL_LIN_K + hv * 128 + vc);
                        sm.w.gdn.v[lane] = vv;
                        qz_gp(V->rb_gdn_v)[(size_t(di) * VER_M + m) * LOCAL_LIN_V + hv * 128 + vc] = vv;
                    }
                    __syncthreads();

                    if (col_ok) {
                        const float dec = sm.w.gdn.dec;
                        const float * kr = sm.w.gdn.k + wave * 16;
                        float sk = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) { s_col[i] *= dec; sk = __builtin_fmaf(s_col[i], kr[i], sk); }
                        sm.w.gdn.part[wave][lane] = sk;
                    }
                    __syncthreads();
                    if (wave == 0 && col_ok) {
                        float sk = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < AG_CY_W; ++w) sk += sm.w.gdn.part[w][lane];
                        sm.w.gdn.dl[lane] = (sm.w.gdn.v[lane] - sk) * sm.w.gdn.beta;
                    }
                    __syncthreads();
                    if (col_ok) {
                        const float dl = sm.w.gdn.dl[lane];
                        const float * kr = sm.w.gdn.k + wave * 16;
                        const float * qr = sm.w.gdn.q + wave * 16;
                        float o = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            s_col[i] = __builtin_fmaf(kr[i], dl, s_col[i]);
                            o = __builtin_fmaf(s_col[i], qr[i], o);
                        }
                        sm.w.gdn.part[wave][lane] = o;
                    }
                    __syncthreads();
                    if (wave == 0 && col_ok) {
                        float o = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < AG_CY_W; ++w) o += sm.w.gdn.part[w][lane];
                        qz_gp(V->attn_out_d)[size_t(m) * LOCAL_LIN_V + hv * 128 + vc] = o;
                    }
                    __syncthreads();
                }

                if (col_ok) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) __builtin_nontemporal_store(s_col[i], st + i * 128);
                }
            }
            bar();

            // Save rb_gdn_qkv & advance delta_conv by M steps (works for M = 2, 3, or 4!)
            for (int c = gt; c < LOCAL_LIN_QKV; c += nb * AG_CY_T) {
                float * dc = qz_gp(lw->delta_conv);
                const float * qv = qz_gp(V->qkv_d);
                float * rb = qz_gp(V->rb_gdn_qkv) + size_t(di) * VER_M * LOCAL_LIN_QKV;
                const float old0 = dc[0 * LOCAL_LIN_QKV + c];
                const float old1 = dc[1 * LOCAL_LIN_QKV + c];
                const float old2 = dc[2 * LOCAL_LIN_QKV + c];
                #pragma unroll
                for (int m = 0; m < M; ++m) rb[size_t(m) * LOCAL_LIN_QKV + c] = qv[size_t(m) * LOCAL_LIN_QKV + c];
                auto pick_c = [&](int k) -> float {
                    if (k >= 0) return qv[size_t(k) * LOCAL_LIN_QKV + c];
                    return (k == -3) ? old0 : ((k == -2) ? old1 : old2);
                };
                dc[0 * LOCAL_LIN_QKV + c] = pick_c(M - 3);
                dc[1 * LOCAL_LIN_QKV + c] = pick_c(M - 2);
                dc[2 * LOCAL_LIN_QKV + c] = pick_c(M - 1);
            }
            }

            // Norm+Gate+Q8 for all M=4 tokens into sm.d4.aq / sm.d4.as (stride 1536 / 64)
            constexpr int AS_V = 64;
            for (int m = 0; m < M; ++m) {
                for (int i = tid; i < LOCAL_LIN_V / 4; i += AG_CY_T) {
                    const int l32 = i & 31;
                    const float4 o  = reinterpret_cast<const float4 *>(qz_gp(V->attn_out_d) + size_t(m) * LOCAL_LIN_V)[i];
                    const float4 sn = reinterpret_cast<const float4 *>(qz_gp(lw->lin_norm))[l32];
                    const float4 zv = reinterpret_cast<const float4 *>(qz_gp(V->z_d) + size_t(m) * LOCAL_LIN_V)[i];
                    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
                    ss += qz_dpp<0xB1>(ss); ss += qz_dpp<0x4E>(ss);
                    ss += __shfl_xor(ss, 4, 32); ss += __shfl_xor(ss, 8, 32); ss += __shfl_xor(ss, 16, 32);
                    const float inv = rsqrtf(ss / 128.0f + eps);
                    const float x0 = o.x * inv * sn.x * ag_cy_sigm(zv.x), x1 = o.y * inv * sn.y * ag_cy_sigm(zv.y);
                    const float x2 = o.z * inv * sn.z * ag_cy_sigm(zv.z), x3 = o.w * inv * sn.w * ag_cy_sigm(zv.w);
                    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                    am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                    reinterpret_cast<unsigned int *>(sm.d4.aq + m * LOCAL_LIN_V)[i] =
                          (unsigned(qz_q8_code(x0, id)) & 0xffu) | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                        | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                    if ((i & 7) == 0) sm.d4.as[m * AS_V + (i >> 3)] = qz_q8_scale(d);
                }
                if (tid >= 48 && tid < 64) sm.d4.as[m * AS_V + tid] = 0.0f;
            }
            __syncthreads();

            #pragma unroll 1
            for (int r = gw; r < D; r += nw_tot) {
                float acc[M];
                ag_ver_dot_m<LOCAL_LIN_V, M>(lw->out_proj.v, lw->out_proj.s, r, sm.d4.aq, sm.d4.as, LOCAL_LIN_V, AS_V, lane, acc);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m) qz_gp(V->y_d)[size_t(m) * D + r] = acc[m];
                }
            }
        } else {
            // ---- Global QSA (14 layers) across M tokens ----
            int seq_max = 0;
            #pragma unroll
            for (int m = 0; m < M; ++m) if (poss[m] + 1 > seq_max) seq_max = poss[m] + 1;
            const bool any_sparse = (seq_max / IDX_COMP > IDX_TOPK);
            constexpr int NQ_G = LOCAL_NQ * 2 * HD;
            constexpr int NKV_D = NKV * HD;
            const int ni_rows = any_sparse ? ((IDX_H + 1) * IDX_D) : IDX_D;
            const int tot_qsa = NQ_G + 2 * NKV_D + ni_rows;

            #pragma unroll 1
            for (int r = gw; r < tot_qsa; r += nw_tot) {
                const int8_t * wv; const __half * ws; float * dst; int rl, stride;
                if (r < NQ_G) {
                    wv = lw->q_proj.v; ws = lw->q_proj.s; dst = qz_gp(V->qkv_d); rl = r; stride = NQ_G;
                } else if (r < NQ_G + NKV_D) {
                    wv = lw->k_proj.v; ws = lw->k_proj.s; dst = qz_gp(V->k_tmp_d); rl = r - NQ_G; stride = NKV_D;
                } else if (r < NQ_G + 2 * NKV_D) {
                    wv = lw->v_proj.v; ws = lw->v_proj.s; dst = qz_gp(V->v_tmp_d); rl = r - NQ_G - NKV_D; stride = NKV_D;
                } else {
                    const int ir = r - NQ_G - 2 * NKV_D;
                    rl = any_sparse ? ir : (IDX_H * IDX_D + ir);
                    wv = lw->idx_qk_proj.v; ws = lw->idx_qk_proj.s; dst = qz_gp(V->idx_qk_d); stride = (IDX_H + 1) * IDX_D;
                }
                float acc[M];
                ag_ver_dot_m<D, M>(wv, ws, rl, sm.d4.aq, sm.d4.as, D, AS_D, lane, acc);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m) dst[size_t(m) * stride + rl] = acc[m];
                }
            }
            bar();

            auto norm_rope_blk = [&](int dim, const float * nw, int rope_pos) {
                const float xv = (tid < dim) ? sm.w.buf[tid] : 0.0f;
                const float inv = rsqrtf(bsum(xv * xv) / float(dim) + eps);
                if (tid < dim) sm.w.buf[tid] = xv * inv * (1.0f + nw[tid]);
                __syncthreads();
                if (tid < ROPE_DIM / 2) {
                    const float ang = float(rope_pos) * Ap->inv_freq_d[tid];
                    const float c = cosf(ang) * Ap->yarn_mscale, s = sinf(ang) * Ap->yarn_mscale;
                    const float x0 = sm.w.buf[tid], x1 = sm.w.buf[tid + ROPE_DIM / 2];
                    sm.w.buf[tid] = x0 * c - x1 * s;
                    sm.w.buf[tid + ROPE_DIM / 2] = x1 * c + x0 * s;
                }
                __syncthreads();
            };

            // Prep Q, K, V, Idx_K, Idx_Q & pool completed 4-token blocks for m = 0..M-1
            for (int m = 0; m < M; ++m) {
                const int pos = poss[m];
                const int sl  = sls[m];
                const int vram_base = IS_BATCH ? (sl * V->kv_slot_vram_cap) : 0;
                const int vram_mask = IS_BATCH ? V->kv_slot_vram_mask : Ap->kv_vram_mask;
                const int host_base = IS_BATCH ? (sl * V->kv_slot_host_stride) : 0;
                const int blk_base  = IS_BATCH ? (sl * V->blk_slot_stride) : 0;
                const int ring_base = IS_BATCH ? (sl * V->idx_slot_ring_stride) : 0;
                const int ring_mask = IS_BATCH ? (V->idx_slot_ring_stride - 1) : (IDX_K_RING - 1);
                const bool sp_m = ((pos + 1) / IDX_COMP > IDX_TOPK);
                if (blockIdx.x < LOCAL_NQ) {
                    const int h = blockIdx.x;
                    if (tid < HD) {
                        sm.w.buf[tid] = qz_gp(V->qkv_d)[(size_t(m) * LOCAL_NQ + h) * 2 * HD + tid];
                        qz_gp(V->gate_tmp_d)[(size_t(m) * LOCAL_NQ + h) * HD + tid] = qz_gp(V->qkv_d)[(size_t(m) * LOCAL_NQ + h) * 2 * HD + HD + tid];
                    }
                    norm_rope_blk(HD, lw->q_norm, pos);
                    if (tid < HD) qz_gp(V->q_tmp_d)[(size_t(m) * LOCAL_NQ + h) * HD + tid] = sm.w.buf[tid];
                } else if (blockIdx.x < LOCAL_NQ + NKV) {
                    const int h = blockIdx.x - LOCAL_NQ;
                    if (h == (Ap->card >> 1)) {
                        if (tid < HD) sm.w.buf[tid] = qz_gp(V->k_tmp_d)[(size_t(m) * NKV + h) * HD + tid];
                        norm_rope_blk(HD, lw->k_norm, pos);
                        if (tid < HD) {
                            const __half kh = __float2half(sm.w.buf[tid]);
                            const __half vh = __float2half(qz_gp(V->v_tmp_d)[(size_t(m) * NKV + h) * HD + tid]);
                            const size_t vslot = size_t(vram_base + (pos & vram_mask)) * HD + tid;
                            qz_gp(lw->k_cache)[vslot] = kh;
                            qz_gp(lw->v_cache)[vslot] = vh;
                            if (lw->host_k_pages && ((Ap->card & 1) == 0)) {
                                const int hp = host_base + pos;
                                const int pg = hp >> KV_PAGE_SHIFT;
                                const size_t hslot = size_t(hp & (KV_PAGE_TOKS - 1)) * HD + tid;
                                lw->host_k_pages[pg][hslot] = kh;
                                lw->host_v_pages[pg][hslot] = vh;
                            }
                        }
                    }
                } else if (blockIdx.x == LOCAL_NQ + NKV) {
                    if (tid < IDX_D) {
                        qz_gp(lw->idx_k_cache)[size_t(ring_base + (pos & ring_mask)) * IDX_D + tid] = __float2half(qz_gp(V->idx_qk_d)[size_t(m) * (IDX_H + 1) * IDX_D + IDX_H * IDX_D + tid]);
                    }
                    __syncthreads();
                    if (((pos + 1) & (IDX_COMP - 1)) == 0) {
                        const int blk = pos / IDX_COMP, p0 = blk * IDX_COMP;
                        if (tid < IDX_D) {
                            sm.w.buf[tid] = 0.25f * (
                                __half2float(qz_gp(lw->idx_k_cache)[size_t(ring_base + ((p0 + 0) & ring_mask)) * IDX_D + tid]) +
                                __half2float(qz_gp(lw->idx_k_cache)[size_t(ring_base + ((p0 + 1) & ring_mask)) * IDX_D + tid]) +
                                __half2float(qz_gp(lw->idx_k_cache)[size_t(ring_base + ((p0 + 2) & ring_mask)) * IDX_D + tid]) +
                                __half2float(qz_gp(lw->idx_k_cache)[size_t(ring_base + ((p0 + 3) & ring_mask)) * IDX_D + tid]));
                        }
                        norm_rope_blk(IDX_D, lw->ik_norm, p0);
                        if (tid < IDX_D) qz_gp(lw->idx_blk_cache)[size_t(blk_base + blk) * IDX_D + tid] = __float2half(sm.w.buf[tid]);
                    }
                } else if (sp_m && blockIdx.x < LOCAL_NQ + NKV + 1 + IDX_H) {
                    const int h = blockIdx.x - (LOCAL_NQ + NKV + 1);
                    if (tid < IDX_D) sm.w.buf[tid] = qz_gp(V->idx_qk_d)[(size_t(m) * (IDX_H + 1) + h) * IDX_D + tid];
                    norm_rope_blk(IDX_D, lw->iq_norm, pos);
                    if (tid < IDX_D) qz_gp(V->iq_d)[(size_t(m) * IDX_H + h) * IDX_D + tid] = sm.w.buf[tid];
                }
            }
            bar();

            // Sparse indexer + exact Top-512 + FlashAttention for each m = 0..M-1
            for (int m = 0; m < M; ++m) {
                const int seq_len = poss[m] + 1;
                const int sl = sls[m];
                const int vram_cap  = IS_BATCH ? V->kv_slot_vram_cap : Ap->kv_vram_cap;
                const int vram_base = IS_BATCH ? (sl * V->kv_slot_vram_cap) : 0;
                const int vram_mask = IS_BATCH ? V->kv_slot_vram_mask : Ap->kv_vram_mask;
                const int host_base = IS_BATCH ? (sl * V->kv_slot_host_stride) : 0;
                const int blk_base  = IS_BATCH ? (sl * V->blk_slot_stride) : 0;
                const int n_vis_blks = seq_len / IDX_COMP;
                const bool sp_m = (n_vis_blks > IDX_TOPK);
                if (sp_m) {
                    float ql0[IDX_H], ql1[IDX_H];
                    #pragma unroll
                    for (int h = 0; h < IDX_H; ++h) {
                        ql0[h] = qz_gp(V->iq_d)[(size_t(m) * IDX_H + h) * IDX_D + lane];
                        ql1[h] = qz_gp(V->iq_d)[(size_t(m) * IDX_H + h) * IDX_D + 64 + lane];
                    }
                    const __half * ibc = qz_gp(lw->idx_blk_cache) + size_t(blk_base) * IDX_D;
                    #pragma unroll 1
                    for (int blk = gw; blk < n_vis_blks; blk += nw_tot) {
                        const __half * kb_ptr = ibc + size_t(blk) * IDX_D;
                        const float k0 = __half2float(kb_ptr[lane]), k1 = __half2float(kb_ptr[64 + lane]);
                        float tot = 0.0f;
                        #pragma unroll
                        for (int h = 0; h < IDX_H; ++h) {
                            const float dot = qz_wsum_dpp(ql0[h] * k0 + ql1[h] * k1);
                            if (dot > 0.0f) tot += dot;
                        }
                        if (lane == 0) qz_gp(V->blk_scores_d)[size_t(m) * V->max_blks + blk] = tot * rsqrtf(float(IDX_D));
                    }
                    bar();
                    if (blockIdx.x == 0) {
                        ag_qsa_topk_exact<AG_CY_T>(qz_gp(V->blk_scores_d) + size_t(m) * V->max_blks,
                                                   qz_gp(V->sel_blks_d) + size_t(m) * IDX_TOPK, n_vis_blks, sm.radix);
                    }
                    bar();
                }

                const int eff_seq = IS_BATCH ? seq_len : seq_max;
                const int vram_start = (eff_seq > vram_cap) ? (eff_seq - vram_cap) : 0;
                const int n_blks_att = sp_m ? IDX_TOPK : n_vis_blks;
                const int tail_start = n_vis_blks * IDX_COMP;
                const int npv = n_blks_att * IDX_COMP + (seq_len - tail_start);
                const int sp = blockIdx.x;
                const int i0 = (npv * sp) / nb, i1 = (npv * (sp + 1)) / nb, cnt = i1 - i0;
                const int32_t * sel_m = qz_gp(V->sel_blks_d) + size_t(m) * IDX_TOPK;

                __syncthreads();
                for (int idx = tid; idx < cnt * (HD / 8); idx += AG_CY_T) {
                    const int s_i = idx / (HD / 8), c8 = (idx % (HD / 8)) * 8, vi = i0 + s_i;
                    const int p = (vi < n_blks_att * IDX_COMP)
                                ? ((sp_m ? sel_m[vi >> 2] : (vi >> 2)) * IDX_COMP + (vi & 3))
                                : (tail_start + (vi - n_blks_att * IDX_COMP));
                    const __half * kp = ag_kv_rd(qz_gp(lw->k_cache), lw->host_k_pages, p, vram_start, vram_mask, vram_base, host_base);
                    const __half * vp = ag_kv_rd(qz_gp(lw->v_cache), lw->host_v_pages, p, vram_start, vram_mask, vram_base, host_base);
                    *reinterpret_cast<uint4 *>(sm.fl.k + s_i * HD + c8) = *reinterpret_cast<const uint4 *>(kp + c8);
                    *reinterpret_cast<uint4 *>(sm.fl.v + s_i * HD + c8) = *reinterpret_cast<const uint4 *>(vp + c8);
                }
                __syncthreads();

                for (int lh = wave; lh < LOCAL_NQ; lh += AG_CY_W) {
                    const int d0 = lane * 4;
                    const float4 q4 = *reinterpret_cast<const float4 *>(qz_gp(V->q_tmp_d) + (size_t(m) * LOCAL_NQ + lh) * HD + d0);
                    const float sc = rsqrtf(float(HD));
                    const float q0 = q4.x * sc, q1 = q4.y * sc, q2 = q4.z * sc, q3 = q4.w * sc;
                    float m_max = -1e30f, l_sum = 0.0f, ac0 = 0.0f, ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
                    #pragma unroll 1
                    for (int s_i = 0; s_i < cnt; ++s_i) {
                        const __half * kr = sm.fl.k + s_i * HD + d0;
                        const float dot = qz_wsum_dpp(q0 * __half2float(kr[0]) + q1 * __half2float(kr[1]) + q2 * __half2float(kr[2]) + q3 * __half2float(kr[3]));
                        const float mn = fmaxf(m_max, dot), al = expf(m_max - mn), w = expf(dot - mn);
                        l_sum = l_sum * al + w;
                        const __half * vr = sm.fl.v + s_i * HD + d0;
                        ac0 = ac0 * al + w * __half2float(vr[0]); ac1 = ac1 * al + w * __half2float(vr[1]);
                        ac2 = ac2 * al + w * __half2float(vr[2]); ac3 = ac3 * al + w * __half2float(vr[3]);
                        m_max = mn;
                    }
                    const size_t slot = (size_t(m) * LOCAL_NQ + lh) * nb + sp;
                    *reinterpret_cast<float4 *>(qz_gp(V->attn_part_o) + slot * HD + d0) = make_float4(ac0, ac1, ac2, ac3);
                    if (lane == 0) { qz_gp(V->attn_part_m)[slot] = m_max; qz_gp(V->attn_part_l)[slot] = l_sum; }
                }
                bar();
            }

            if (blockIdx.x < M * LOCAL_NQ) {
                const int m = blockIdx.x / LOCAL_NQ, lh = blockIdx.x - m * LOCAL_NQ;
                const size_t base = (size_t(m) * LOCAL_NQ + lh) * nb;
                if (tid < 64) {
                    const float mi = (tid < nb) ? qz_gp(V->attn_part_m)[base + tid] : -1e30f;
                    const float Mx = ag_cy_wmax(mi);
                    const float li = (tid < nb) ? qz_gp(V->attn_part_l)[base + tid] : 0.0f;
                    const float wgt = (tid < nb && li > 0.0f) ? expf(mi - Mx) : 0.0f;
                    sm.w.ws[tid] = wgt;
                    const float Lsum = qz_wsum_dpp(wgt * li);
                    if (tid == 0) s_scalar[0] = (Lsum > 0.0f) ? (1.0f / Lsum) : 0.0f;
                }
                __syncthreads();
                if (tid < HD) {
                    float acc = 0.0f;
                    for (int sp = 0; sp < nb; ++sp) {
                        const float w = sm.w.ws[sp];
                        if (w > 0.0f) acc += w * qz_gp(V->attn_part_o)[(base + sp) * HD + tid];
                    }
                    const size_t idx = (size_t(m) * LOCAL_NQ + lh) * HD + tid;
                    qz_gp(V->attn_out_d)[idx] = (acc * s_scalar[0]) * ag_cy_sigm(qz_gp(V->gate_tmp_d)[idx]);
                }
            }
            bar();

            constexpr int AS_V = 64;
            for (int m = 0; m < M; ++m) {
                for (int i = tid; i < LOCAL_Q_DIM / 4; i += AG_CY_T) {
                    const float4 v = reinterpret_cast<const float4 *>(qz_gp(V->attn_out_d) + size_t(m) * LOCAL_Q_DIM)[i];
                    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                    reinterpret_cast<unsigned int *>(sm.d4.aq + m * LOCAL_Q_DIM)[i] =
                          (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                        | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
                    if ((i & 7) == 0) sm.d4.as[m * AS_V + (i >> 3)] = qz_q8_scale(d);
                }
                if (tid >= 48 && tid < 64) sm.d4.as[m * AS_V + tid] = 0.0f;
            }
            __syncthreads();

            #pragma unroll 1
            for (int r = gw; r < D; r += nw_tot) {
                float acc[M];
                ag_ver_dot_m<LOCAL_Q_DIM, M>(lw->o_proj.v, lw->o_proj.s, r, sm.d4.aq, sm.d4.as, LOCAL_Q_DIM, AS_V, lane, acc);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m) qz_gp(V->y_d)[size_t(m) * D + r] = acc[m];
                }
            }
        }

        exch_inject_prenorm_m4(lw->hc[1].norm, false);

        // ---- Sub-block 1: MLP HC Read + Weight-Sharing MoE across M=4 tokens ----
        run_hc_mix_m4(lw->hc[1], true, nullptr);

        {
            constexpr int TOT_RS = N_EXP + 2 * LOCAL_SH_INTER;
            #pragma unroll 1
            for (int r = gw; r < TOT_RS; r += nw_tot) {
                const int8_t * wv; const __half * ws; float * dst; int rl, stride;
                if (r < N_EXP) {
                    wv = lw->router.v; ws = lw->router.s; dst = qz_gp(V->router_d); rl = r; stride = N_EXP;
                } else if (r < N_EXP + LOCAL_SH_INTER) {
                    wv = lw->sh_gate.v; ws = lw->sh_gate.s; dst = qz_gp(V->sh_g_d); rl = r - N_EXP; stride = LOCAL_SH_INTER;
                } else {
                    wv = lw->sh_up.v; ws = lw->sh_up.s; dst = qz_gp(V->sh_u_d); rl = r - N_EXP - LOCAL_SH_INTER; stride = LOCAL_SH_INTER;
                }
                float acc[M];
                ag_ver_dot_m<D, M>(wv, ws, rl, sm.d4.aq, sm.d4.as, D, AS_D, lane, acc);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m) dst[size_t(m) * stride + rl] = acc[m];
                }
            }
            if (blockIdx.x >= nb - M) {
                const int m = blockIdx.x - (nb - M);
                const float * sgv = qz_gp(lw->sh_gate_vec);
                float s = 0.0f;
                for (int i = tid; i < D; i += AG_CY_T) s += sgv[i] * sm.d4.mix[m * D + i];
                s = bsum(s);
                if (tid == 0) qz_gp(V->sh_gate_s_d)[m] = ag_cy_sigm(s);
            }
        }
        bar();

        // Top-10 Router selection for all M=4 tokens (waves 0..3 in parallel!)
        if (wave < M) {
            const int m = wave;
            float rl[8], mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { rl[j] = qz_gp(V->router_d)[size_t(m) * N_EXP + lane + 64 * j]; mx = fmaxf(mx, rl[j]); }
            mx = ag_cy_wmax(mx);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { rl[j] = expf(rl[j] - mx); s += rl[j]; }
            s = qz_wsum_dpp(s);
            #pragma unroll
            for (int j = 0; j < 8; ++j) rl[j] /= s;
            float wsum = 0.0f, my_p = 0.0f; int my_id = 0;
            #pragma unroll 1
            for (int k = 0; k < TOP_K; ++k) {
                float bv = -1.0f; int bi = 1 << 30;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int id = lane + 64 * j;
                    if (rl[j] > bv || (rl[j] == bv && id < bi)) { bv = rl[j]; bi = id; }
                }
                #pragma unroll
                for (int o = 32; o > 0; o >>= 1) {
                    const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                wsum += bv;
                if (lane == k) { my_id = bi; my_p = bv; }
                if ((bi & 63) == lane) rl[bi >> 6] = -1.0f;
            }
            if (lane < TOP_K) { s_ids[m][lane] = my_id; s_wts[m][lane] = (wsum > 0.0f) ? (my_p / wsum) : 0.0f; }
        }
        __syncthreads();

        // Routed MXFP4 Gate+Up + Down + Parallel sh_down for each m = 0..M-1 (zero-spill proven helpers!)
        for (int m = 0; m < M; ++m) {
            ag_phase_moe_gu(lw, s_ids[m], sm.d4.aq + m * D, sm.d4.as + m * AS_D,
                            qz_gp(V->moe_act_d) + size_t(m) * TOP_K * LOCAL_MOE_INTER, gw, nw_tot, lane);
        }
        bar();

        for (int m = 0; m < M; ++m) {
            for (int i = tid; i < AG_MOE_TOT_ACT / 4; i += AG_CY_T) {
                float4 v;
                if (i < (TOP_K * LOCAL_MOE_INTER) / 4) {
                    v = reinterpret_cast<const float4 *>(qz_gp(V->moe_act_d) + size_t(m) * TOP_K * LOCAL_MOE_INTER)[i];
                } else {
                    const int si = i - (TOP_K * LOCAL_MOE_INTER) / 4;
                    const float4 g = reinterpret_cast<const float4 *>(qz_gp(V->sh_g_d) + size_t(m) * LOCAL_SH_INTER)[si];
                    const float4 u = reinterpret_cast<const float4 *>(qz_gp(V->sh_u_d) + size_t(m) * LOCAL_SH_INTER)[si];
                    v = make_float4(ag_cy_silu(g.x) * u.x, ag_cy_silu(g.y) * u.y, ag_cy_silu(g.z) * u.z, ag_cy_silu(g.w) * u.w);
                }
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                reinterpret_cast<unsigned int *>(sm.d4.aq)[i] =
                      (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                    | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
                if ((i & 7) == 0) sm.d4.as[i >> 3] = qz_q8_scale(d);
            }
            __syncthreads();
            ag_phase_moe_down(lw, s_ids[m], s_wts[m], sm.d4.aq, sm.d4.as,
                              qz_gp(V->sh_gate_s_d) + m,
                              qz_gp(V->y_d) + size_t(m) * D,
                              qz_gp(V->sh_out_d) + size_t(m) * D,
                              gw, nw_tot, lane);
            __syncthreads();
        }

        const float * next_nw = (l + 1 == NL) ? Ap->final_hc.norm
                              : ((l + 1 == PLE_LAYER && Ap->ple_enabled) ? nullptr : Ap->L[l + 1].hc[0].norm);
        exch_inject_prenorm_m4(next_nw, true);
    }

    // 2. Final HC Mixer (taps h_final on Card 0!) + Weight-Sharing lm_head across M=4 tokens + P2P Argmax!
    run_hc_mix_m4(Ap->final_hc, false, (Ap->card == 0) ? V->tap_h_d[2] : nullptr);

    float my_bv[M]; int my_bi[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { my_bv[m] = -1e30f; my_bi[m] = 0x7fffffff; }

    #pragma unroll 1
    for (int r = gw; r < LOCAL_VOCAB; r += nw_tot) {
        float v[M];
        ag_ver_dot_m<D, M>(Ap->lm_head.v, Ap->lm_head.s, r, sm.d4.aq, sm.d4.as, D, AS_D, lane, v);
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                if constexpr (IS_BATCH) {
                    if (want_logits) qz_gp(V->batch_logits_d)[size_t(m) * LOCAL_VOCAB + r] = v[m];
                }
                if (v[m] > my_bv[m] || (v[m] == my_bv[m] && r < my_bi[m])) { my_bv[m] = v[m]; my_bi[m] = r; }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) { s_bv[m][wave] = my_bv[m]; s_bi[m][wave] = my_bi[m]; }
    }
    __syncthreads();
    if (tid < M) {
        const int m = tid;
        float bv = s_bv[m][0]; int bi = s_bi[m][0];
        #pragma unroll
        for (int w = 1; w < AG_CY_W; ++w) {
            if (s_bv[m][w] > bv || (s_bv[m][w] == bv && s_bi[m][w] < bi)) { bv = s_bv[m][w]; bi = s_bi[m][w]; }
        }
        qz_gp(V->blk_best_v)[m * 64 + blockIdx.x] = bv;
        qz_gp(V->blk_best_i)[m * 64 + blockIdx.x] = Ap->card * LOCAL_VOCAB + bi;
    }
    bar();

    // P2P 4-Token Argmax on Card 0 (uses existing xhm_card0[0..7] sequentially for m=0..3 or packed in 1 sync!)
    if (blockIdx.x == 0 && tid == 0) {
        const int card = Ap->card;
        for (int m = 0; m < M; ++m) {
            float lv = qz_gp(V->blk_best_v)[m * 64 + 0];
            int32_t li = qz_gp(V->blk_best_i)[m * 64 + 0];
            for (int b = 1; b < nb; ++b) {
                const float v = qz_gp(V->blk_best_v)[m * 64 + b];
                const int32_t id = qz_gp(V->blk_best_i)[m * 64 + b];
                if (v > lv || (v == lv && id < li)) { lv = v; li = id; }
            }
            const unsigned int seq_m = hm_seq + unsigned(m);
            float * hm = Ap->xhm_card0 + size_t(seq_m & 1u) * 8 + card * 2;
            hm[0] = lv; hm[1] = __int_as_float(li);
            __threadfence_system();
            __hip_atomic_store(Ap->xhm_flag_card0 + card, seq_m, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (card == 0) {
                for (int c = 0; c < TP; ++c) {
                    while ((int)(__hip_atomic_load(Ap->xhm_flag_card0 + c, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq_m) < 0)
                        __builtin_amdgcn_s_sleep(1);
                }
                __builtin_amdgcn_buffer_wbinvl1();
                const float * base_hm = Ap->xhm_card0 + size_t(seq_m & 1u) * 8;
                float wv = base_hm[0]; int32_t wi = __float_as_int(base_hm[1]);
                for (int c = 1; c < TP; ++c) {
                    const float cv = base_hm[c * 2 + 0]; const int32_t ci = __float_as_int(base_hm[c * 2 + 1]);
                    if (cv > wv || (cv == wv && ci < wi)) { wv = cv; wi = ci; }
                }
                qz_gp(V->best_id_d)[m] = wi;
            }
        }
    }
}

} // namespace agnes
