// NemoChonk (Mistral 5 Nano 95B-A7B) TP2/TP4 bring-up & inference engine.
#pragma once

#include "nc_hparams.h"
#include "nc_kernels.h"
#include "nc_cycle.h"
#include "nc_decode_graph.h"
#include "nc_mtp.h"
#include "kernels/pf_gemm.h"

namespace nc {
// Fused GDP output gate*SiLU + per-head RMSNorm(v=64) + pf_quant directly into (Ag, sag)!
static __global__ void __launch_bounds__(64) k_nc_gdp_out_norm_pf_q8(
        const float * __restrict__ out,
        const float * __restrict__ gate,
        const float * __restrict__ ssm_norm,
        int h_loc, float eps, int m,
        int8_t * __restrict__ Ag, float * __restrict__ sag, int Mp) {
    const int row = blockIdx.y;
    const int h = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    if (row >= m || h >= h_loc) return;
    const int k = h * 64 + lane;
    const int idx = row * (h_loc * 64) + k;
    const float v = out[idx] * nc_silu(gate[idx]);
    const float ss = nc_wsum64(v * v);
    const float inv = rsqrtf(ss / 64.0f + eps);
    const float y = v * inv * ssm_norm[k];
    pf_quant_unit(y, k, row, Mp, Ag, sag, lane & 31);
}

// NemoChonk-isolated Q8 sdot4 prefill GEMM (BM=64 x BN=128, 0 register spills):
// - LDS-transposed 256B coalesced FP32 epilogue (fixes pf_gemm's 12KB-strided uncoalesced stores)
// - Optional FUSED_RELU_Q8 epilogue: ReLU^2-clamp16 + Q8_0 quant directly into (Qo, Qs) (eliminates ffn_mid round-trip!)
template <bool FUSED_RELU_Q8 = false, int NN = 2>
static __global__ void __launch_bounds__(256, 2) k_nc_pf_gemm_q8(
        const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp, int m_valid,
        const char * __restrict__ W, const __half * __restrict__ sw, int ldw, int K,
        float * __restrict__ C, int ldc, int N,
        int8_t * __restrict__ Qo = nullptr, float * __restrict__ Qs = nullptr) {
    __shared__ pf_u32x4 sWlo[64][4], sWhi[64][4];
    __shared__ unsigned short sWd[4][64];
    __shared__ pf_xrow sX[128];
    __shared__ float sXd[128][5];
    const int t = threadIdx.x, tx = t & 63, ty = t >> 6;
    int bx, by;
    {
        const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = PF_GG * gx, fy = lin / per * PF_GG;
        const int gs = min((int) gridDim.y - fy, PF_GG), r = lin - (fy / PF_GG) * per;
        bx = r / gs; by = fy + r % gs;
    }
    const int row0 = bx * 64, tok0 = by * 128;
    const int nkb = K / 32;
    float acc[16][2] = {};
    pf_u32x4 pwlo, pwhi, pxlo[2], pxhi[2];
    unsigned short pwd;
    float pxd[2];
    const unsigned wrow = (unsigned) min(row0 + t / 4, N - 1);
    const unsigned w_off = wrow * (unsigned) ldw + (t % 4) * 32u;
    const unsigned wd_off = wrow * (unsigned) nkb + t % 4;
    unsigned x_off[2], xd_off[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int e = t + 256 * i;
        x_off[i] = (unsigned) (tok0 + e / 4) * 128u + (e % 4) * 32u;
        xd_off[i] = (unsigned) (tok0 + e / 4) * 4u + e % 4;
    }
    auto prefetch = [&](int sb0) {
        const pf_u32x4 * ws = (const pf_u32x4 *) (W + w_off + (unsigned) sb0 * 32u);
        pwlo = ws[0]; pwhi = ws[1];
        pwd = ((const unsigned short *) sw)[wd_off + (unsigned) sb0];
        const unsigned grp = (unsigned) (sb0 / 4) * (unsigned) Mp;
#pragma unroll
        for (int i = 0; i < NN; i++) {
            const pf_u32x4 * xs = (const pf_u32x4 *) (Ag + grp * 128u + x_off[i]);
            pxlo[i] = xs[0]; pxhi[i] = xs[1];
            pxd[i] = sag[grp * 4u + xd_off[i]];
        }
    };
    auto store = [&]() {
        sWlo[t / 4][t % 4] = pwlo; sWhi[t / 4][t % 4] = pwhi; sWd[t % 4][t / 4] = pwd;
#pragma unroll
        for (int i = 0; i < NN; i++) {
            const int e = t + 256 * i;
            sX[e / 4].q[e % 4][0] = pxlo[i]; sX[e / 4].q[e % 4][1] = pxhi[i]; sXd[e / 4][e % 4] = pxd[i];
        }
    };
    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);
#pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
            int xq[2][8];
            float dx[2];
#pragma unroll
            for (int n = 0; n < NN; n++) {
                const pf_u32x4 q0 = sX[tx + 64 * n].q[kk][0], q1 = sX[tx + 64 * n].q[kk][1];
                xq[n][0] = q0.x; xq[n][1] = q0.y; xq[n][2] = q0.z; xq[n][3] = q0.w;
                xq[n][4] = q1.x; xq[n][5] = q1.y; xq[n][6] = q1.z; xq[n][7] = q1.w;
                dx[n] = sXd[tx + 64 * n][kk];
            }
            const int rb = ty * 16;
            pf_u32x4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
#pragma unroll
            for (int g = 0; g < 16; g += 8) {
                const pf_u32x4 dh4 = *(const pf_u32x4 *) &sWd[kk][rb + g];
#pragma unroll
                for (int rr = 0; rr < 8; rr++) {
                    const int r = g + rr;
                    const pf_u32x4 lo = wlo, hi = whi;
                    if (r + 1 < 16) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                    const unsigned dw32 = rr < 2 ? dh4.x : rr < 4 ? dh4.y : rr < 6 ? dh4.z : dh4.w;
                    const float d = __half2float(__ushort_as_half((unsigned short) ((rr & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
#pragma unroll
                    for (int n = 0; n < NN; n++) {
                        int isum = 0;
                        isum = __builtin_amdgcn_sdot4(xq[n][0], (int) lo.x, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][1], (int) lo.y, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][2], (int) lo.z, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][3], (int) lo.w, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][4], (int) hi.x, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][5], (int) hi.y, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][6], (int) hi.z, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][7], (int) hi.w, isum, false);
                        acc[r][n] = __builtin_fmaf((float) isum, dx[n] * d, acc[r][n]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Reuse sX (18.4 KB) as sAcc[64][65] (16.6 KB) for 100%-coalesced stores or fused ReLU^2+Q8 quant!
    float (*sAcc)[65] = (float (*)[65]) &sX[0];
    static_assert(sizeof(sX) >= 64 * 65 * sizeof(float), "nc pf_gemm epilogue tile");
#pragma unroll
    for (int n = 0; n < NN; n++) {
        __syncthreads();
#pragma unroll
        for (int g = 0; g < 16; g++) sAcc[tx][ty * 16 + g] = acc[g][n];
        __syncthreads();
        if constexpr (FUSED_RELU_Q8) {
            const int sub_w = t >> 5, lane32 = t & 31;
            for (int rr = sub_w; rr < 64; rr += 8) {
                const int tok = tok0 + 64 * n + rr;
                if (tok < m_valid) {
#pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        const int col = row0 + blk * 32 + lane32;
                        if (col < N) {
                            const float v = nc_relu_sqr_clamp16(sAcc[rr][blk * 32 + lane32]);
                            pf_quant_unit(v, col, tok, Mp, Qo, Qs, lane32);
                        }
                    }
                }
            }
        } else {
            const int r0 = t >> 4, c4 = (t & 15) * 4;
#pragma unroll
            for (int dr = 0; dr < 64; dr += 16) {
                const int rr = r0 + dr;
                const int tok = tok0 + 64 * n + rr;
                if (tok < m_valid) {
                    float * dst = C + (size_t) tok * ldc + row0 + c4;
                    if (row0 + c4 + 4 <= N) {
                        *(float4 *) dst = make_float4(sAcc[rr][c4], sAcc[rr][c4 + 1], sAcc[rr][c4 + 2], sAcc[rr][c4 + 3]);
                    } else {
                        for (int j = 0; j < 4; ++j)
                            if (row0 + c4 + j < N) dst[j] = sAcc[rr][c4 + j];
                    }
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
};

struct nc_card {
    int dev = 0;
    hipStream_t st = nullptr;
    qz_loader L;

    nc_w tok_embd, output;
    qz_lora::lora_pair lora_out;
    float * lora_h = nullptr;
    std::vector<void *> lora_allocs;
    int8_t * out_qv = nullptr;
    __half * out_qs = nullptr;
    const float * output_norm = nullptr;
    const float * hc_head_read = nullptr;
    std::vector<nc_layer> ly;

    // Caches
    std::vector<__half *> kc, vc, ikc;       // per-layer KV + indexer K cache (only for !is_recr)
    std::vector<int8_t *> ikc_q8;            // per-layer Q8 indexer K cache [capacity][128] for sdot4 decode
    std::vector<float *>  ikc_qs;            // per-layer Q8 indexer K scale [capacity]
    std::vector<int8_t *> kc_q8, vc_q8;      // per-layer Q8 KV cache [capacity][256] for sdot4 sparse attention
    std::vector<float *>  kc_qs, vc_qs;      // per-layer Q8 KV scale [capacity]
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
    float * upd = nullptr;         // [M_MAX * D]
    float * peer_buf = nullptr;    // [M_MAX * D] (for P2P All-Reduce)

    // Mixer scratch
    float * q_buf = nullptr, * k_buf = nullptr, * v_buf = nullptr, * g_buf = nullptr;
    float * conv_out = nullptr, * ssm_g = nullptr, * ssm_b = nullptr, * attn_out = nullptr;
    __half2 * wy_WQT = nullptr, * wy_Kt = nullptr;
    float * wy_U = nullptr, * wy_M = nullptr, * wy_ec = nullptr;
    float * idx_q = nullptr, * idx_k = nullptr, * idx_w = nullptr, * idx_tmp = nullptr;
    float * dsa_scores = nullptr;
    int32_t * dsa_sel = nullptr;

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

    // Head / logits
    float * logits = nullptr;
    float * argmax_v = nullptr;
    int32_t * argmax_i = nullptr;

    // Pinned host staging + device metadata for zero-stall async H2D/D2H & HIP Graph replay
    int32_t * toks_h = nullptr;    // [M_MAX] pinned
    int32_t * irow_h = nullptr;    // [M_MAX] pinned
    int32_t * meta_h = nullptr;    // [3] pinned: {tok, p0, ar_base}
    int32_t * meta_d = nullptr;    // [3] device: {tok, p0, ar_base}
    float * argmax_vh = nullptr;   // [1] pinned
    int32_t * argmax_ih = nullptr; // [1] pinned
    hipGraphExec_t dec_exec = nullptr;
    hipGraphExec_t mtp_exec = nullptr;
    hipGraphExec_t mtp_exec_sparse = nullptr;
    hipGraphExec_t ver_exec[NC_MTP_MAX_T + 1] = {};
    hipGraphExec_t ver_exec_sparse[NC_MTP_MAX_T + 1] = {};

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

    // Persistent megakernel & rocBLAS prefill state
    rocblas_handle rb = nullptr;
    uint16_t * a_bf16 = nullptr;
    __half * w_f16 = nullptr;
    __half * c_f16 = nullptr;
    int8_t * pf_Ag = nullptr;
    float  * pf_sag = nullptr;
    nc_cy_layer * cy_ly_d = nullptr;
    nc_cy_args * cy_args_d = nullptr;
    uint32_t * bar_cnt = nullptr;
    uint64_t * prof_cy_d = nullptr;
    nc_cy_args cy_args = {};
};

struct nc_engine {
    static constexpr int TP = QZ_NC;
    static constexpr int M_MAX = 4096; // 4K chunks -> 2x2048 ping-pong (40 tok/exp MoE + 100% SDMA overlap!)

    hparams hp;
    nc_card C[TP];
    int capacity = 0;
    int nvl = 0;       // vocab rows per card
    int h_att_loc = 0; // attention Q heads per card
    int h_ssm_loc = 0; // GDP head groups per card
    int pos_cur = 0;   // current sequence length in cache
    uint32_t ar_seq = 0;
    uint32_t am_seq = 0;
    int prof_left = 0;
    int pf_prof_left = 0;
    bool ready = false;

    void on(int c) const { NC_CHECK(hipSetDevice(C[c].dev)); }

    ~nc_engine() {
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
                void * q8p[] = { l.w_qkvgab_qv, l.w_qkvgab_qs, l.wo_qv, l.wo_qs,
                                 l.wq_qv, l.wq_qs, l.wk_qv, l.wk_qs, l.wv_qv, l.wv_qs, l.ik_qv, l.ik_qs,
                                 l.ffn_up_qv, l.ffn_up_qs, l.ffn_dn_qv, l.ffn_dn_qs,
                                 l.lat_dn_qv, l.lat_dn_qs, l.lat_up_qv, l.lat_up_qs,
                                 l.sh_up_qv, l.sh_up_qs, l.sh_dn_qv, l.sh_dn_qs, l.rtr_qv, l.rtr_qs,
                                 l.w_rtr_lat_qv, l.w_rtr_lat_qs, l.idx_q_b_qv, l.idx_q_b_qs,
                                 l.eh_proj_qv, l.eh_proj_qs };
                for (void * p : q8p) if (p) (void) qz_dfree(p);
            }
            if (K.out_qv) (void) qz_dfree(K.out_qv);
            if (K.out_qs) (void) qz_dfree(K.out_qs);
            for (auto * p : K.kc) if (p) (void) qz_dfree(p);
            for (auto * p : K.vc) if (p) (void) qz_dfree(p);
            for (auto * p : K.ikc) if (p) (void) qz_dfree(p);
            for (auto * p : K.ikc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.ikc_qs) if (p) (void) qz_dfree(p);
            for (auto * p : K.kc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.kc_qs) if (p) (void) qz_dfree(p);
            for (auto * p : K.vc_q8) if (p) (void) qz_dfree(p);
            for (auto * p : K.vc_qs) if (p) (void) qz_dfree(p);
            if (K.recr_slab) (void) qz_dfree(K.recr_slab);
            for (auto * p : K.snap_ch) if (p) (void) qz_dfree(p);
            for (auto * p : K.snap_st) if (p) (void) qz_dfree(p);
            void * bufs[] = {
                K.toks_d, K.irow_d, K.meta_d, K.streams, K.cur, K.shortcut, K.upd, K.peer_buf,
                K.q_buf, K.k_buf, K.v_buf, K.g_buf, K.conv_out, K.ssm_g, K.ssm_b, K.attn_out,
                K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec,
                K.idx_q, K.idx_k, K.idx_w, K.idx_tmp, K.dsa_scores, K.dsa_sel,
                K.router_lg, K.exp_ids, K.exp_wts, K.exp_off, K.grp_tok, K.grp_ek, K.grp_wt, K.moe_tiles,
                K.latent, K.routed, K.routed_peer,
                K.moe_mid, K.ffn_mid, K.aq, K.as,
                K.aq_cur, K.as_cur, K.aq_sh, K.as_sh, K.aq_sh_mid, K.as_sh_mid, K.aq_eh, K.as_eh, K.mtp_h, K.mtp_x,
                K.ssm_st_ptrs_d, K.snap_st_ptrs_d, K.conv_hist_ptrs_d, K.snap_ch_ptrs_d,
                K.logits, K.argmax_v, K.argmax_i,
                K.a_bf16, K.w_f16, K.c_f16, K.pf_Ag, K.pf_sag, K.cy_ly_d, K.cy_args_d, K.bar_cnt, K.prof_cy_d
            };
            for (void * p : bufs) if (p) (void) qz_dfree(p);
            if (K.rb) (void) rocblas_destroy_handle(K.rb);
            if (K.dec_exec) (void) hipGraphExecDestroy(K.dec_exec);
            if (K.mtp_exec) (void) hipGraphExecDestroy(K.mtp_exec);
            if (K.mtp_exec_sparse) (void) hipGraphExecDestroy(K.mtp_exec_sparse);
            for (int t = 0; t <= NC_MTP_MAX_T; ++t) {
                if (K.ver_exec[t]) (void) hipGraphExecDestroy(K.ver_exec[t]);
                if (K.ver_exec_sparse[t]) (void) hipGraphExecDestroy(K.ver_exec_sparse[t]);
            }
            for (void * p : K.lora_allocs) if (p) (void) qz_dfree(p);
            if (K.lora_h) (void) qz_dfree(K.lora_h);
            if (K.toks_h)    (void) hipHostFree(K.toks_h);
            if (K.irow_h)    (void) hipHostFree(K.irow_h);
            if (K.meta_h)    (void) hipHostFree(K.meta_h);
            if (K.argmax_vh) (void) hipHostFree(K.argmax_vh);
            if (K.argmax_ih) (void) hipHostFree(K.argmax_ih);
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
        capacity = std::min(max_ctx > 0 ? max_ctx : 32768, hp.n_ctx_train);

        fprintf(stderr, "nemochonk: TP%d | D=%d layers=%d (+%d mtp) head=%d/%d hd=%d ssm_g=%d moe=%dx%d(lat=%d,f=%d) ctx=%d\n",
                TP, hp.n_embd, hp.n_layer, hp.n_nextn, hp.n_head, 1, hp.head_dim,
                hp.ssm_n_group, hp.n_expert, hp.n_expert_used, hp.moe_latent,
                hp.n_layer > 0 ? hp.n_ff_exp[0] : 0, capacity);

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

        // Configure TP slicing for each card
        auto make_slice = [this](const char * name, int card, int64_t ne1, qz_slice & sl) -> bool {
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
                    sl.cols.resize(hl * v);
                    for (int i = 0; i < hl * v; ++i) sl.cols[i] = card * hl * v + i;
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
                    sl.cols.resize(q_loc);
                    for (int i = 0; i < q_loc; ++i) sl.cols[i] = card * q_loc + i;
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
                sl.cols.resize(fl);
                for (int i = 0; i < fl; ++i) sl.cols[i] = card * fl + i;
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
                sl.cols.resize(fl);
                for (int i = 0; i < fl; ++i) sl.cols[i] = card * fl + i;
                return true;
            }
            if (suf == "ffn_latent_up.weight") {
                const int dl = hp.moe_latent / TP;
                sl.cols.resize(dl);
                for (int i = 0; i < dl; ++i) sl.cols[i] = card * dl + i;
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
            targets.push_back({&C[c].L, C[c].dev, c});
        }
        if (!qz_load_weights(path, g, targets)) return false;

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
            K.tok_embd     = get_w(K.L, "token_embd.weight");
            K.output       = get_w(K.L, "output.weight");
            K.output_norm  = get_f(K.L, "output_norm.weight");
            K.hc_head_read = get_f(K.L, "hc_head_read.weight");
            K.ly.resize(hp.n_layer_all);
            K.kc.resize(hp.n_layer_all, nullptr);
            K.vc.resize(hp.n_layer_all, nullptr);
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
                        NC_CHECK(qz_dmalloc(&K.snap_ch[il], (size_t) (NC_MTP_MAX_T - 1) * 3 * conv_c * sizeof(float), "nc snap"));
                        NC_CHECK(qz_dmalloc(&K.snap_st[il], (size_t) (NC_MTP_MAX_T - 1) * h_ssm_loc * 128 * 64 * sizeof(float), "nc snap"));
                    }
                } else {
                    l.idx_q_norm   = get_f(K.L, p + "indexer.q_norm.weight", !l.is_mtp);
                    l.idx_q_norm_b = get_f(K.L, p + "indexer.q_norm.bias",   !l.is_mtp);
                    l.idx_k_norm   = get_f(K.L, p + "indexer.k_norm.weight", !l.is_mtp);
                    l.idx_k_norm_b = get_f(K.L, p + "indexer.k_norm.bias",   !l.is_mtp);
                    l.idx_q_b      = get_w(K.L, p + "indexer.attn_q_b.weight", !l.is_mtp);
                    l.idx_k        = get_w(K.L, p + "indexer.attn_k.weight",   !l.is_mtp);
                    l.idx_proj     = get_w(K.L, p + "indexer.proj.weight",     !l.is_mtp);
                    // Q8_0 KV cache only (drops duplicate FP16 K/V buffers: saves 5.5 GiB/card at 512k ctx!).
                    // FP16 ikc (128-dim) is retained for 16 TFLOPS rocBLAS prefill DSA scoring.
                    NC_CHECK(qz_dmalloc(&K.ikc[il], (size_t) capacity * hp.idx_head_dim * sizeof(__half), "nc idx"));
                    NC_CHECK(qz_dmalloc(&K.ikc_q8[il], (size_t) capacity * hp.idx_head_dim * sizeof(int8_t), "nc idx q8"));
                    NC_CHECK(qz_dmalloc(&K.ikc_qs[il], (size_t) capacity * sizeof(float), "nc idx qs"));
                    NC_CHECK(qz_dmalloc(&K.kc_q8[il], (size_t) capacity * hp.head_dim * sizeof(int8_t), "nc kv q8"));
                    NC_CHECK(qz_dmalloc(&K.kc_qs[il], (size_t) capacity * sizeof(float), "nc kv qs"));
                    NC_CHECK(qz_dmalloc(&K.vc_q8[il], (size_t) capacity * hp.head_dim * sizeof(int8_t), "nc kv q8"));
                    NC_CHECK(qz_dmalloc(&K.vc_qs[il], (size_t) capacity * sizeof(float), "nc kv qs"));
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
            const size_t dsa_cap = std::max<size_t>((size_t) 4 * capacity,
                                                    std::min<size_t>((size_t) 768 * capacity, 134217728ULL));
            NC_CHECK(qz_dmalloc(&K.dsa_scores, dsa_cap * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.dsa_sel,   (size_t) M_MAX * hp.idx_top_k * sizeof(int32_t), "nc scratch"));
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
            NC_CHECK(qz_dmalloc(&K.moe_mid,   (size_t) M_MAX * hp.n_expert_used * max_ff_loc * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.ffn_mid,   (size_t) M_MAX * max_ff_loc * sizeof(float), "nc scratch"));
            const size_t lat_q_elems = (size_t) M_MAX * hp.moe_latent;
            const size_t mid_q_elems = (size_t) M_MAX * hp.n_expert_used * max_ff_loc;
            const size_t max_q_elems = lat_q_elems + mid_q_elems;
            NC_CHECK(qz_dmalloc(&K.aq,        max_q_elems * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as,        (max_q_elems / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_cur,    (size_t) NC_MTP_MAX_T * D * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_cur,    (size_t) NC_MTP_MAX_T * (D / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_sh,     (size_t) NC_MTP_MAX_T * D * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_sh,     (size_t) NC_MTP_MAX_T * (D / 32) * sizeof(float), "nc scratch"));
            const int max_sh_mid = std::max(max_ff_loc, std::max(h_ssm_loc * 64, h_att_loc * hp.head_dim));
            NC_CHECK(qz_dmalloc(&K.aq_sh_mid, (size_t) NC_MTP_MAX_T * max_sh_mid * sizeof(int8_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.as_sh_mid, (size_t) NC_MTP_MAX_T * (max_sh_mid / 32) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.aq_eh,     (size_t) 2 * D * sizeof(int8_t), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.as_eh,     (size_t) (2 * D / 32) * sizeof(float), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.mtp_h,     (size_t) NC_MTP_MAX_T * D * sizeof(float), "nc mtp"));
            NC_CHECK(qz_dmalloc(&K.mtp_x,     (size_t) D * sizeof(float), "nc mtp"));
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
            NC_CHECK(qz_dmalloc(&K.logits,    (size_t) std::max(nvl, NC_MTP_MAX_T * 2048) * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.argmax_v,  (size_t) NC_MTP_MAX_T * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.argmax_i,  (size_t) NC_MTP_MAX_T * sizeof(int32_t), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.meta_d,    3 * sizeof(int32_t), "nc scratch"));
            NC_CHECK(hipHostMalloc(&K.toks_h,    (size_t) M_MAX * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.irow_h,    (size_t) M_MAX * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.meta_h,    3 * sizeof(int32_t), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.argmax_vh, (size_t) NC_MTP_MAX_T * sizeof(float), hipHostMallocDefault));
            NC_CHECK(hipHostMalloc(&K.argmax_ih, (size_t) NC_MTP_MAX_T * sizeof(int32_t), hipHostMallocDefault));
            const size_t sdma_bytes = (size_t) M_MAX * D / 2 + ((size_t) M_MAX * D / 32) * sizeof(__half);
            NC_CHECK(qz_dmalloc(&K.sdma_out, sdma_bytes, "nc sdma"));
            for (int h = 0; h < 2; ++h) {
                for (int s = 0; s < 2; ++s) {
                    NC_CHECK(qz_dmalloc_uncached(&K.ar_in[h][s], (size_t) NC_MTP_MAX_T * D * sizeof(uint16_t), "nc p2p"));
                    NC_CHECK(qz_dmalloc_uncached(&K.ar_flag[h][s], 32 * sizeof(uint32_t), "nc p2p"));
                    NC_CHECK(hipMemset(K.ar_flag[h][s], 0, 32 * sizeof(uint32_t)));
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
                // Pack GDP [wq, wk, wv, wg, ssm_alpha, ssm_beta] into ONE contiguous 64-aligned FP16 matrix for 1-call prefill!
                if (l.is_recr && il < hp.n_layer && l.wq.type == GGML_TYPE_F16 && l.wk.type == GGML_TYPE_F16 &&
                    l.wv.type == GGML_TYPE_F16 && l.wg.type == GGML_TYPE_F16 &&
                    l.ssm_alpha.type == GGML_TYPE_F16 && l.ssm_beta.type == GGML_TYPE_F16) {
                    const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                    const int n_pad = (n_raw + 63) & ~63;
                    l.n_qkvgab = n_pad;
                    NC_CHECK(qz_dmalloc(&l.w_qkvgab, (size_t) n_pad * D * sizeof(__half), "nc qkvgab"));
                    NC_CHECK(hipMemsetAsync(l.w_qkvgab, 0, (size_t) n_pad * D * sizeof(__half), K.st));
                    size_t off = 0;
                    auto cp = [&](const nc_w & w) {
                        const size_t cnt = (size_t) w.N * D;
                        NC_CHECK(hipMemcpyAsync(l.w_qkvgab + off, w.v, cnt * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                        off += cnt;
                    };
                    cp(l.wq); cp(l.wk); cp(l.wv); cp(l.wg); cp(l.ssm_alpha); cp(l.ssm_beta);
                }
                // Pack Attention [wq, wk, wv, idx_k, idx_proj] into ONE contiguous FP16 matrix for 1-call prefill rocBLAS!
                if (!l.is_recr && il < hp.n_layer && l.wq.type == GGML_TYPE_F16 && l.wk.type == GGML_TYPE_F16 &&
                    l.wv.type == GGML_TYPE_F16 && l.idx_k.type == GGML_TYPE_F16 && l.idx_proj.type == GGML_TYPE_F16) {
                    const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N + l.idx_proj.N;
                    const int n_pad = (n_raw + 63) & ~63;
                    l.n_att_qkv = n_pad;
                    NC_CHECK(qz_dmalloc(&l.w_att_qkv, (size_t) n_pad * D * sizeof(__half), "nc att_qkv"));
                    NC_CHECK(hipMemsetAsync(l.w_att_qkv, 0, (size_t) n_pad * D * sizeof(__half), K.st));
                    size_t off = 0;
                    auto cp = [&](const nc_w & w) {
                        const size_t cnt = (size_t) w.N * D;
                        NC_CHECK(hipMemcpyAsync(l.w_att_qkv + off, w.v, cnt * sizeof(__half), hipMemcpyDeviceToDevice, K.st));
                        off += cnt;
                    };
                    cp(l.wq); cp(l.wk); cp(l.wv); cp(l.idx_k); cp(l.idx_proj);
                }
                // FP16 shadow of F32 router weight + packed [router, ffn_latent_down] for 1-call prefill rocBLAS!
                if (l.is_moe && l.ffn_gate_inp.v && l.ffn_gate_inp.type == GGML_TYPE_F32) {
                    const int nw = l.ffn_gate_inp.N * l.ffn_gate_inp.K;
                    NC_CHECK(qz_dmalloc(&l.ffn_gate_inp_f16, (size_t) nw * sizeof(__half), "nc router f16"));
                    k_nc_f32_to_f16<<<((nw >> 2) + 255) / 256, 256, 0, K.st>>>((const float *) l.ffn_gate_inp.v, l.ffn_gate_inp_f16, nw);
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
            // Optional load-time Q8_0 trunk shadows for 2x decode HBM2 BW (default ON; set QZ_NC_Q8_TRUNK=0 for pure FP16!)
            const char * q8e = getenv("QZ_NC_Q8_TRUNK");
            const bool use_q8_trunk = (!q8e || atoi(q8e) != 0);
            if constexpr (TP == 4) {
                if (use_q8_trunk) {
                    auto make_q8 = [&](const __half * src, int N, int K_dim, int8_t *& qv, __half *& qs) {
                        if (!src || N <= 0 || K_dim <= 0 || (K_dim & 31) != 0) return;
                        const size_t n_el = (size_t) N * K_dim;
                        const int n_blk = (int) (n_el >> 5);
                        NC_CHECK(qz_dmalloc(&qv, n_el * sizeof(int8_t), "nc q8v"));
                        NC_CHECK(qz_dmalloc(&qs, (size_t) n_blk * sizeof(__half), "nc q8s"));
                        k_nc_quant_f16_to_q8<<<(n_blk + 7) / 8, 256, 0, K.st>>>(src, qv, qs, n_blk);
                    };
                    if (K.output.type == GGML_TYPE_F16)
                        make_q8((const __half *) K.output.v, K.output.N, K.output.K, K.out_qv, K.out_qs);
                    for (int il = 0; il < hp.n_layer_all; ++il) {
                        auto & l = K.ly[il];
                        if (l.is_mtp && l.nextn_eh_proj.type == GGML_TYPE_F16)
                            make_q8((const __half *) l.nextn_eh_proj.v, l.nextn_eh_proj.N, l.nextn_eh_proj.K, l.eh_proj_qv, l.eh_proj_qs);
                        if (l.is_recr && l.w_qkvgab) {
                            const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                            make_q8(l.w_qkvgab, n_raw, D, l.w_qkvgab_qv, l.w_qkvgab_qs);
                            if (l.wo.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.wo.v, l.wo.N, l.wo.K, l.wo_qv, l.wo_qs);
                        } else if (!l.is_recr) {
                            if (l.wq.type == GGML_TYPE_F16)    make_q8((const __half *) l.wq.v, l.wq.N, l.wq.K, l.wq_qv, l.wq_qs);
                            if (l.wk.type == GGML_TYPE_F16)    make_q8((const __half *) l.wk.v, l.wk.N, l.wk.K, l.wk_qv, l.wk_qs);
                            if (l.wv.type == GGML_TYPE_F16)    make_q8((const __half *) l.wv.v, l.wv.N, l.wv.K, l.wv_qv, l.wv_qs);
                            if (l.idx_k.type == GGML_TYPE_F16) make_q8((const __half *) l.idx_k.v, l.idx_k.N, l.idx_k.K, l.ik_qv, l.ik_qs);
                            if (l.idx_q_b.type == GGML_TYPE_F16) make_q8((const __half *) l.idx_q_b.v, l.idx_q_b.N, l.idx_q_b.K, l.idx_q_b_qv, l.idx_q_b_qs);
                            if (l.wo.type == GGML_TYPE_F16)    make_q8((const __half *) l.wo.v, l.wo.N, l.wo.K, l.wo_qv, l.wo_qs);
                        }
                        if (l.has_ffn && !l.is_moe) {
                            if (l.ffn_up.type == GGML_TYPE_F16)   make_q8((const __half *) l.ffn_up.v, l.ffn_up.N, l.ffn_up.K, l.ffn_up_qv, l.ffn_up_qs);
                            if (l.ffn_down.type == GGML_TYPE_F16) make_q8((const __half *) l.ffn_down.v, l.ffn_down.N, l.ffn_down.K, l.ffn_dn_qv, l.ffn_dn_qs);
                        }
                        if (l.has_ffn && l.is_moe) {
                            if (l.ffn_gate_inp_f16)
                                make_q8(l.ffn_gate_inp_f16, hp.n_expert, D, l.rtr_qv, l.rtr_qs);
                            if (l.w_rtr_lat && l.n_rtr_lat > 0)
                                make_q8(l.w_rtr_lat, l.n_rtr_lat, D, l.w_rtr_lat_qv, l.w_rtr_lat_qs);
                            if (l.ffn_latent_down.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.ffn_latent_down.v, l.ffn_latent_down.N, l.ffn_latent_down.K, l.lat_dn_qv, l.lat_dn_qs);
                            if (l.ffn_latent_up.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.ffn_latent_up.v, l.ffn_latent_up.N, l.ffn_latent_up.K, l.lat_up_qv, l.lat_up_qs);
                            if (l.ffn_up_shexp.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.ffn_up_shexp.v, l.ffn_up_shexp.N, l.ffn_up_shexp.K, l.sh_up_qv, l.sh_up_qs);
                            if (l.ffn_down_shexp.type == GGML_TYPE_F16)
                                make_q8((const __half *) l.ffn_down_shexp.v, l.ffn_down_shexp.N, l.ffn_down_shexp.K, l.sh_dn_qv, l.sh_dn_qs);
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
            NC_CHECK(qz_dmalloc(&K.w_f16,  (size_t) 12 * 1024 * 1024 * sizeof(__half), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.c_f16,  (size_t) M_MAX * 4864 * sizeof(float), "nc scratch"));
            NC_CHECK(qz_dmalloc(&K.pf_Ag,  (size_t) M_MAX * D * sizeof(int8_t), "nc pf_Ag"));
            NC_CHECK(qz_dmalloc(&K.pf_sag, (size_t) M_MAX * (D / 32) * sizeof(float), "nc pf_sag"));
            NC_CHECK(qz_dmalloc(&K.bar_cnt, 4 * sizeof(uint32_t), "nc scratch"));
            NC_CHECK(hipMemset(K.bar_cnt, 0, 4 * sizeof(uint32_t)));
            NC_CHECK(qz_dmalloc(&K.prof_cy_d, 16 * sizeof(uint64_t), "nc scratch"));
            NC_CHECK(hipMemset(K.prof_cy_d, 0, 16 * sizeof(uint64_t)));
            NC_CHECK(qz_dmalloc(&K.cy_ly_d, (size_t) hp.n_layer * sizeof(nc_cy_layer), "nc cycle"));
            std::vector<nc_cy_layer> hly(hp.n_layer);
            for (int il = 0; il < hp.n_layer; ++il) {
                const auto & l = K.ly[il];
                auto & cl = hly[il];
                memset(&cl, 0, sizeof(cl));
                cl.is_recr = l.is_recr ? 1 : 0;
                cl.has_ffn = l.has_ffn ? 1 : 0;
                cl.is_moe  = l.is_moe  ? 1 : 0;
                cl.fl = l.is_moe ? (hp.n_ff_exp[il] / TP) : (hp.n_ff[il] / TP);
                cl.attn_norm = l.attn_norm;
                cl.hc_attn_read = l.hc_attn_read; cl.hc_attn_write = l.hc_attn_write; cl.hc_attn_mix = l.hc_attn_mix;
                cl.ffn_norm = l.ffn_norm;
                cl.hc_ffn_read = l.hc_ffn_read; cl.hc_ffn_write = l.hc_ffn_write; cl.hc_ffn_mix = l.hc_ffn_mix;
                cl.hc_moe_read = l.hc_moe_read;
                cl.wq = (const uint16_t *) l.wq.v; cl.nq = l.wq.N;
                cl.wk = (const uint16_t *) l.wk.v; cl.nk = l.wk.N;
                cl.wv = (const uint16_t *) l.wv.v; cl.nv = l.wv.N;
                cl.wo = (const uint16_t *) l.wo.v; cl.k_wo = l.wo.K;
                if (l.is_recr) {
                    cl.wg = (const uint16_t *) l.wg.v; cl.ng = l.wg.N;
                    cl.w_qkvgab = (const uint16_t *) l.w_qkvgab;
                    cl.w_qkvgab_qv = l.w_qkvgab_qv; cl.w_qkvgab_qs = l.w_qkvgab_qs;
                    cl.wo_qv = l.wo_qv; cl.wo_qs = l.wo_qs;
                    cl.ssm_alpha = (const uint16_t *) l.ssm_alpha.v; cl.n_alpha = l.ssm_alpha.N;
                    cl.ssm_beta  = (const uint16_t *) l.ssm_beta.v;  cl.n_beta  = l.ssm_beta.N;
                    cl.ssm_conv1d = l.ssm_conv1d; cl.ssm_a = l.ssm_a; cl.ssm_dt_b = l.ssm_dt_b; cl.ssm_norm = l.ssm_norm;
                    cl.conv_hist = K.conv_hist[il]; cl.ssm_st = K.ssm_st[il];
                } else {
                    cl.idx_q_norm = l.idx_q_norm; cl.idx_q_norm_b = l.idx_q_norm_b;
                    cl.idx_k_norm = l.idx_k_norm; cl.idx_k_norm_b = l.idx_k_norm_b;
                    cl.idx_q_b = (const uint16_t *) l.idx_q_b.v;
                    cl.idx_k   = (const uint16_t *) l.idx_k.v;
                    cl.idx_proj = (const uint16_t *) l.idx_proj.v;
                    cl.kc = K.kc[il]; cl.vc = K.vc[il]; cl.ikc = K.ikc[il];
                }
                if (l.has_ffn) {
                    if (!l.is_moe) {
                        cl.ffn_up = (const uint16_t *) l.ffn_up.v;
                        cl.ffn_down = (const uint16_t *) l.ffn_down.v;
                    } else {
                        cl.ffn_pre_exp_norm = l.ffn_pre_exp_norm;
                        cl.ffn_exp_probs_b = l.ffn_exp_probs_b;
                        cl.ffn_routed_norm = l.ffn_routed_norm;
                        cl.ffn_gate_inp_f32 = (const float *) l.ffn_gate_inp.v;
                        cl.ffn_gate_inp_f16 = (const uint16_t *) l.ffn_gate_inp_f16;
                        cl.ffn_latent_down = (const uint16_t *) l.ffn_latent_down.v;
                        cl.ffn_latent_up   = (const uint16_t *) l.ffn_latent_up.v;
                        cl.lat_dn_qv = l.lat_dn_qv; cl.lat_dn_qs = l.lat_dn_qs;
                        cl.lat_up_qv = l.lat_up_qv; cl.lat_up_qs = l.lat_up_qs;
                        cl.sh_up_qv  = l.sh_up_qv;  cl.sh_up_qs  = l.sh_up_qs;
                        cl.sh_dn_qv  = l.sh_dn_qv;  cl.sh_dn_qs  = l.sh_dn_qs;
                        cl.ffn_up_exps_v   = (const uint8_t *) l.ffn_up_exps.v;
                        cl.ffn_up_exps_s   = (const uint8_t *) l.ffn_up_exps.s;
                        cl.ffn_down_exps_v = (const uint8_t *) l.ffn_down_exps.v;
                        cl.ffn_down_exps_s = (const uint8_t *) l.ffn_down_exps.s;
                        cl.ffn_up_shexp    = (const uint16_t *) l.ffn_up_shexp.v;
                        cl.ffn_down_shexp  = (const uint16_t *) l.ffn_down_shexp.v;
                    }
                }
            }
            NC_CHECK(hipMemcpy(K.cy_ly_d, hly.data(), (size_t) hp.n_layer * sizeof(nc_cy_layer), hipMemcpyHostToDevice));
        }
        // Populate persistent megakernel args (needs all cards' ar_in/ar_flag allocated first!)
        if constexpr (TP == 4) {
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            for (int c = 0; c < 4; ++c) {
                auto & K = C[c];
                auto & A = K.cy_args;
                A.ly = K.cy_ly_d; A.n_layer = hp.n_layer; A.D = hp.n_embd;
                A.h_att_loc = h_att_loc; A.h_ssm_loc = h_ssm_loc;
                A.n_expert = hp.n_expert; A.n_expert_used = hp.n_expert_used;
                A.moe_latent = hp.moe_latent; A.dl = hp.moe_latent / TP;
                A.nvl = nvl; A.valid_vocab = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
                A.vocab_off = c * nvl; A.card = c;
                A.rms_eps = hp.rms_eps; A.ln_eps = hp.ln_eps;
                A.ssm_decay_min = hp.ssm_decay_min; A.expert_scale = hp.expert_scale;
                A.idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                A.expert_norm = hp.expert_norm ? 1 : 0;
                A.router_bias_on_logits = hp.router_bias_on_logits ? 1 : 0;
                A.tok_embd = (const uint16_t *) K.tok_embd.v;
                A.output = (const uint16_t *) K.output.v;
                A.output_norm = K.output_norm; A.hc_head_read = K.hc_head_read;
                A.streams = K.streams; A.cur = K.cur; A.shortcut = K.shortcut; A.upd = K.upd;
                A.q_buf = K.q_buf; A.k_buf = K.k_buf; A.v_buf = K.v_buf; A.g_buf = K.g_buf;
                A.conv_out = K.conv_out; A.ssm_g = K.ssm_g; A.ssm_b = K.ssm_b; A.attn_out = K.attn_out;
                A.idx_q = K.idx_q; A.idx_k = K.idx_k; A.idx_w = K.idx_w; A.idx_tmp = K.idx_tmp;
                A.router_lg = K.router_lg; A.exp_wts = K.exp_wts; A.latent = K.latent;
                A.routed = K.routed; A.ffn_mid = K.ffn_mid; A.logits = K.logits;
                A.exp_ids = K.exp_ids;
                A.aq_lat = K.aq; A.aq_mid = K.aq + lat_q_off;
                A.as_lat = K.as; A.as_mid = K.as + lat_s_off;
                A.argmax_v = K.argmax_v; A.argmax_i = K.argmax_i;
                A.bar_cnt = K.bar_cnt;
                A.prof_cy = (c == 0) ? K.prof_cy_d : nullptr;
                for (int sl = 0; sl < 2; ++sl) {
                    A.my_in0[sl] = K.ar_in[0][sl]; A.my_in1[sl] = K.ar_in[1][sl];
                    A.my_f0[sl]  = K.ar_flag[0][sl]; A.my_f1[sl]  = K.ar_flag[1][sl];
                    A.p1_in0[sl] = C[c ^ 1].ar_in[0][sl]; A.p1_f0[sl] = C[c ^ 1].ar_flag[0][sl];
                    A.p2_in1[sl] = C[c ^ 3].ar_in[1][sl]; A.p2_f1[sl] = C[c ^ 3].ar_flag[1][sl];
                }
                on(c);
                NC_CHECK(qz_dmalloc(&K.cy_args_d, sizeof(nc_cy_args), "nc cycle"));
                NC_CHECK(hipMemcpy(K.cy_args_d, &A, sizeof(nc_cy_args), hipMemcpyHostToDevice));
            }
        }
        reset();
        const char * pe = getenv("QZ_NC_PROF");
        if (pe && atoi(pe) > 0) { prof_left = atoi(pe); pf_prof_left = 1; }
        ready = true;
        return true;
    }

    void reset() {
        pos_cur = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            if (K.recr_slab && K.recr_slab_bytes > 0)
                NC_CHECK(hipMemsetAsync(K.recr_slab, 0, K.recr_slab_bytes, K.st));
            NC_CHECK(hipStreamSynchronize(K.st));
        }
    }

    // Native gfx906 sdot4 Q8_0 prefill GEMM (isolated to NemoChonk, coalesced 256B stores + optional fused ReLU^2+Q8!).
    void gemm_q8_pf(int c, const float * A, const int8_t * qv, const __half * qs, float * dst,
                    int m, int K_dim, int N_dim, bool reuse_a = false,
                    const int8_t * ext_Ag = nullptr, const float * ext_sag = nullptr) {
        auto & K = C[c];
        const int Mp = (m + PF_MT - 1) & ~(PF_MT - 1);
        const int ntiles = Mp / PF_MT;
        const int8_t * Ag = ext_Ag ? ext_Ag : K.pf_Ag;
        const float * sag = ext_sag ? ext_sag : K.pf_sag;
        if (!reuse_a && !ext_Ag)
            pf_quant<<<m, 256, 0, K.st>>>(A, K_dim, K_dim, K.pf_Ag, K.pf_sag, Mp);
        const dim3 grid((N_dim + 63) / 64, ntiles);
        if (ntiles == 1 && m <= 64)
            k_nc_pf_gemm_q8<false, 1><<<grid, 256, 0, K.st>>>(
                Ag, sag, Mp, m, (const char *) qv, qs, K_dim, K_dim, dst, N_dim, N_dim);
        else
            k_nc_pf_gemm_q8<false, 2><<<grid, 256, 0, K.st>>>(
                Ag, sag, Mp, m, (const char *) qv, qs, K_dim, K_dim, dst, N_dim, N_dim);
    }

    // Fused Up+ReLU^2+Q8_0 quant -> Down Q8_0 GEMM (eliminates ffn_mid FP32 HBM round-trip!)
    void gemm_q8_pf_relu_q8(int c, const float * A, const int8_t * qv, const __half * qs,
                            int8_t * Qo, float * Qs, int m, int K_dim, int N_dim, bool reuse_a = false) {
        auto & K = C[c];
        const int Mp = (m + PF_MT - 1) & ~(PF_MT - 1);
        const int ntiles = Mp / PF_MT;
        if (!reuse_a) pf_quant<<<m, 256, 0, K.st>>>(A, K_dim, K_dim, K.pf_Ag, K.pf_sag, Mp);
        const dim3 grid((N_dim + 63) / 64, ntiles);
        if (ntiles == 1 && m <= 64)
            k_nc_pf_gemm_q8<true, 1><<<grid, 256, 0, K.st>>>(
                K.pf_Ag, K.pf_sag, Mp, m, (const char *) qv, qs, K_dim, K_dim, nullptr, N_dim, N_dim, Qo, Qs);
        else
            k_nc_pf_gemm_q8<true, 2><<<grid, 256, 0, K.st>>>(
                K.pf_Ag, K.pf_sag, Mp, m, (const char *) qv, qs, K_dim, K_dim, nullptr, N_dim, N_dim, Qo, Qs);
    }

    template <bool ACC = false, bool ACT = false>
    void gemm(int c, const float * A, const nc_w & W, float * dst, int m, float scale = 1.0f, bool reuse_a = false) {
        auto & K = C[c];
        if (W.type == GGML_TYPE_F16) {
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
                k_nc_gemv_f16_32<ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const __half *) W.v, dst, W.K, W.N, m, scale);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_f16<ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const __half *) W.v, dst, W.K, W.N, m, scale);
            }
        } else if (W.type == GGML_TYPE_BF16) {
            if (m >= 16 && !ACT && K.rb && (size_t) W.N * W.K <= 12ULL * 1024 * 1024) {
                const int n_a = m * W.K;
                const int n_w = W.N * W.K;
                k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(A, (__half *) K.a_bf16, n_a);
                k_nc_bf16_to_f16<<<((n_w >> 3) + 255) / 256, 256, 0, K.st>>>((const uint16_t *) W.v, K.w_f16, n_w);
                const float alpha = scale, beta = ACC ? 1.0f : 0.0f;
                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                W.N, m, W.K, &alpha,
                                K.w_f16, rocblas_datatype_f16_r, W.K,
                                K.a_bf16, rocblas_datatype_f16_r, W.K,
                                &beta,
                                dst, rocblas_datatype_f32_r, W.N,
                                dst, rocblas_datatype_f32_r, W.N,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            } else if (m >= 8 && !ACT) {
                const dim3 grid((W.N + 31) / 32, (m + 31) / 32);
                k_nc_gemm_bf16<ACC><<<grid, dim3(16, 16), 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            } else if (W.K <= 512) {
                const dim3 grid((W.N + 7) / 8, m);
                k_nc_gemv_bf16_32<ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            } else {
                const dim3 grid((W.N + 3) / 4, m);
                k_nc_gemv_bf16<ACC, ACT><<<grid, 256, 0, K.st>>>(A, (const uint16_t *) W.v, dst, W.K, W.N, m, scale);
            }
        } else if (W.type == GGML_TYPE_F32) {
            if (m >= 16 && W.N >= 64 && !ACT && K.rb && (size_t) W.N * W.K <= 12ULL * 1024 * 1024) {
                const int m_pad = std::min(M_MAX, (m + 63) & ~63);
                if (!reuse_a) {
                    const int n_a = m * W.K;
                    k_nc_f32_to_f16<<<((n_a >> 2) + 255) / 256, 256, 0, K.st>>>(A, (__half *) K.a_bf16, n_a);
                }
                const int n_w = W.N * W.K;
                k_nc_f32_to_f16<<<((n_w >> 2) + 255) / 256, 256, 0, K.st>>>((const float *) W.v, K.w_f16, n_w);
                const float alpha = scale, beta = ACC ? 1.0f : 0.0f;
                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                W.N, m_pad, W.K, &alpha,
                                K.w_f16, rocblas_datatype_f16_r, W.K,
                                K.a_bf16, rocblas_datatype_f16_r, W.K,
                                &beta,
                                dst, rocblas_datatype_f32_r, W.N,
                                dst, rocblas_datatype_f32_r, W.N,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            } else if (m >= 8 && !ACT) {
                const dim3 grid((W.N + 31) / 32, (m + 31) / 32);
                k_nc_gemm_f32<ACC><<<grid, dim3(16, 16), 0, K.st>>>(A, (const float *) W.v, dst, W.K, W.N, m, scale);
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
                } else if ((n & 127) == 0 && n >= 64 * hp.n_embd) {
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
                } else {
                    const int nb = std::min(32, std::max(1, (n >> 3) / 128));
                    for (int c = 0; c < 4; ++c) {
                        on(c);
                        hipStream_t st = use_ar_stream ? C[c].st_ar : C[c].st;
                        k_nc_p2p_allreduce_prefill_tp4<<<nb, 256, 0, st>>>(
                            buf[c], C[c].ar_in[0][sl], C[c].ar_in[1][sl],
                            C[c].ar_flag[0][sl], C[c].ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                            C[c ^ 2].ar_in[1][sl], C[c ^ 2].ar_flag[1][sl],
                            n, seq_off);
                    }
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

    // Fused TP4 fast c^1/c^3 FP16 P2P All-Reduce + 3-stream HC write + fused next HC read(s) & RMSNorm
    void all_reduce_hc_write(int il, bool is_ffn, int & ar_idx, bool use_q8 = true, bool write_f32 = false) {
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
                } else if (to_next_layer) {
                    const auto & ln = K.ly[il + 1];
                    nw0_hc = ln.hc_attn_read; nw0_rms = ln.attn_norm; out0 = write_f32 ? K.cur : nullptr;
                    if (ln.hc_moe_read) {
                        nw1_hc = ln.hc_moe_read; nw1_rms = ln.ffn_pre_exp_norm; out1 = write_f32 ? K.shortcut : nullptr;
                    }
                } else if (to_head) {
                    nw0_hc = K.hc_head_read; nw0_rms = K.output_norm; out0 = write_f32 ? K.cur : nullptr;
                }
                const bool q8_on = use_q8 && (K.out_qv != nullptr);
                k_nc_dec_p2p_ar_hc_write<<<1, 384, 0, K.st>>>(
                    K.upd, K.streams,
                    is_ffn ? l.hc_ffn_mix : l.hc_attn_mix,
                    is_ffn ? l.hc_ffn_write : l.hc_attn_write,
                    K.ar_in[0][sl], K.ar_in[1][sl],
                    K.ar_flag[0][sl], K.ar_flag[1][sl],
                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                    C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                    hp.n_embd, (const uint32_t *) (K.meta_d + 2), seq_off,
                    nw0_hc, nw0_rms, out0,
                    nw1_hc, nw1_rms, out1,
                    hp.rms_eps,
                    q8_on ? K.aq_cur : nullptr, q8_on ? K.as_cur : nullptr,
                    q8_on ? K.aq_sh  : nullptr, q8_on ? K.as_sh  : nullptr);
            }
        }
    }

    // Fused TP4 fast c^1/c^3 FP16 P2P All-Reduce + RMSNorm for MoE routed[768] -> K.latent[768] (overlapped on st_ar!)
    void all_reduce_rmsnorm(int il, int & ar_idx, bool on_ar_stream = false) {
        if constexpr (TP == 4) {
            const uint32_t seq_off = (uint32_t) (++ar_idx);
            const int sl = (int) (seq_off & 1u);
            for (int c = 0; c < 4; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                hipStream_t st = on_ar_stream ? K.st_ar : K.st;
                k_nc_dec_p2p_ar_rmsnorm<<<1, 256, 0, st>>>(
                    K.routed, l.ffn_routed_norm, K.latent,
                    K.ar_in[0][sl], K.ar_in[1][sl],
                    K.ar_flag[0][sl], K.ar_flag[1][sl],
                    C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                    C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                    hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off);
            }
        }
    }

    // Enqueue one full m=1 Single-Stream Zero-Spill Decode Step into C[0..TP-1].st (captured into HIP Graph).
    void enqueue_dense_decode_step(bool use_q8_override = true, bool use_q8_rtr = true, bool sparse = false) {
        const int D = hp.n_embd;
        const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
        const size_t lat_s_off = lat_q_off >> 5;
        const bool use_q8 = (C[0].out_qv != nullptr) && use_q8_override;
        int ar_idx = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            const auto & l0 = K.ly[0];
            k_nc_embd_init_bf16<<<1, 256, 0, K.st>>>((const uint16_t *) K.tok_embd.v, K.meta_d, K.streams, D, 1);
            if (l0.hc_moe_read) {
                k_nc_hc_read2_rmsnorm<<<1, 256, 0, K.st>>>(
                    K.streams, l0.hc_attn_read, l0.attn_norm, K.cur,
                    l0.hc_moe_read, l0.ffn_pre_exp_norm, K.shortcut, D, hp.rms_eps, 1);
                if (use_q8) {
                    k_nc_quant_q8<<<((D / 32) + 7) / 8, 256, 0, K.st>>>(K.cur, K.aq_cur, K.as_cur, D, 1);
                    k_nc_quant_q8<<<((D / 32) + 7) / 8, 256, 0, K.st>>>(K.shortcut, K.aq_sh, K.as_sh, D, 1);
                }
            } else {
                k_nc_hc_read_rmsnorm<<<1, 256, 0, K.st>>>(K.streams, l0.hc_attn_read, l0.attn_norm, K.cur, D, hp.rms_eps, 1);
                if (use_q8) {
                    k_nc_quant_q8<<<((D / 32) + 7) / 8, 256, 0, K.st>>>(K.cur, K.aq_cur, K.as_cur, D, 1);
                }
            }
        }
        for (int il = 0; il < hp.n_layer; ++il) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                if (l.is_recr) {
                    const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                    if (use_q8 && l.w_qkvgab_qv && l.wo_qv) {
                        k_nc_dec_gdp_in_q8_rpb4<<<(n_raw + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.w_qkvgab_qv, l.w_qkvgab_qs, D,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                        if (l.lora_wq) l.lora_wq.apply_q8(K.aq_cur, K.as_cur, K.q_buf, K.lora_h, 1, K.st);
                        if (l.lora_wk) l.lora_wk.apply_q8(K.aq_cur, K.as_cur, K.k_buf, K.lora_h, 1, K.st);
                        if (l.lora_wv) l.lora_wv.apply_q8(K.aq_cur, K.as_cur, K.v_buf, K.lora_h, 1, K.st);
                        k_nc_dec_gdp_conv_scan6<<<h_ssm_loc, 512, 0, K.st>>>(
                            K.q_buf, K.k_buf, K.v_buf, K.g_buf, l.ssm_conv1d, K.conv_hist[il],
                            l.ssm_dt_b, l.ssm_a, l.ssm_norm, K.ssm_g, K.ssm_b, K.ssm_st[il],
                            K.aq_sh_mid, K.as_sh_mid, h_ssm_loc, hp.ssm_decay_min, hp.rms_eps);
                        k_nc_dec_gemv_q8_k32_rpb8<false><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, h_ssm_loc * 64, D);
                        if (l.lora_wo) l.lora_wo.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, 1, K.st);
                    } else {
                        k_nc_dec_gdp_in_f16<<<(n_raw + 15) / 16, 256, 0, K.st>>>(
                            K.cur, (const uint16_t *) l.w_qkvgab, D,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                        k_nc_dec_gdp_conv_l2<<<h_ssm_loc, 256, 0, K.st>>>(
                            K.q_buf, K.k_buf, K.v_buf, l.ssm_conv1d, K.conv_hist[il],
                            l.ssm_dt_b, l.ssm_a, K.conv_out, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min);
                        k_nc_dec_gdp_scan192<<<h_ssm_loc * 32, 64, 0, K.st>>>(
                            K.conv_out, K.ssm_g, K.ssm_b, K.ssm_st[il], K.attn_out, h_ssm_loc);
                        k_nc_dec_gdp_wo_f16<<<D / 8, 256, 0, K.st>>>(
                            K.attn_out, K.g_buf, l.ssm_norm, (const uint16_t *) l.wo.v, K.upd,
                            h_ssm_loc, D, hp.rms_eps);
                    }
                } else {
                    if (use_q8 && l.wq_qv && l.wk_qv && l.wv_qv && l.ik_qv && l.wo_qv && hp.head_dim == 256 && hp.idx_head_dim == 128) {
                        const int n_att = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N;
                        k_nc_dec_att_qkv_q8_rpb4<<<(n_att + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, D,
                            l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                            l.wk_qv, l.wk_qs, K.k_buf, l.wk.N,
                            l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                            l.ik_qv, l.ik_qs, K.idx_k, l.idx_k.N);
                        if (l.lora_wq) l.lora_wq.apply_q8(K.aq_cur, K.as_cur, K.q_buf, K.lora_h, 1, K.st);
                        if (l.lora_wk) l.lora_wk.apply_q8(K.aq_cur, K.as_cur, K.k_buf, K.lora_h, 1, K.st);
                        if (l.lora_wv) l.lora_wv.apply_q8(K.aq_cur, K.as_cur, K.v_buf, K.lora_h, 1, K.st);
                        if (sparse) {
                            const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                            k_nc_layernorm<<<1, 256, 0, K.st>>>(K.cur, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, 1);
                            if (l.idx_q_b_qv)
                                k_nc_dec_gemv_q8_lds<false><<<(l.idx_q_b.N + 15) / 16, 256, 0, K.st>>>(
                                    K.idx_tmp, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, D, l.idx_q_b.N);
                            else if (l.idx_q_b.type == GGML_TYPE_F16)
                                k_nc_dec_gemv_f16_lds<false, false><<<(l.idx_q_b.N + 15) / 16, 256, 0, K.st>>>(
                                    K.idx_tmp, (const uint16_t *) l.idx_q_b.v, K.idx_q, D, l.idx_q_b.N);
                            else
                                gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, 1);
                            gemm(c, K.cur, l.idx_proj, K.idx_w, 1, idx_scale);
                            k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                            k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                            uint32_t * g_hist1 = (uint32_t *) K.attn_out;
                            uint32_t * g_hist2 = g_hist1 + 4096;
                            uint32_t * g_meta  = g_hist1 + 8192;
                            k_nc_dec_zero_u32<<<33, 256, 0, K.st>>>(g_hist1, 8196);
                            k_nc_dec_dsa_score_m1<<<240, 256, 0, K.st>>>(K.idx_q, K.idx_w, K.ikc_q8[il], K.ikc_qs[il], K.dsa_scores, g_hist1, K.meta_d + 1);
                            k_nc_dec_dsa_find_cut<<<1, 512, 0, K.st>>>(g_hist1, g_meta, 0, hp.idx_top_k);
                            k_nc_dec_dsa_topk_p2<<<60, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_hist2, g_meta, K.meta_d + 1, hp.idx_top_k);
                            k_nc_dec_dsa_find_cut<<<1, 512, 0, K.st>>>(g_hist2, g_meta, 1, hp.idx_top_k);
                            k_nc_dec_dsa_topk_p3<<<60, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_meta, K.meta_d + 1, hp.idx_top_k, 0);
                            k_nc_dec_dsa_topk_p3<<<60, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_meta, K.meta_d + 1, hp.idx_top_k, 1);
                            k_nc_dec_mqa_splitk_part<<<dim3(h_att_loc, NC_MQA_SPLITK), 256, 0, K.st>>>(
                                K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, K.meta_d + 1, hp.idx_top_k);
                            k_nc_dec_mqa_splitk_red_q8<<<h_att_loc, 256, 0, K.st>>>(
                                K.attn_out, K.aq_sh_mid, K.as_sh_mid);
                        } else {
                            k_nc_dec_mqa_fused_q8<<<h_att_loc, 256, 0, K.st>>>(
                                K.q_buf, K.k_buf, K.v_buf, K.idx_k, l.idx_k_norm, l.idx_k_norm_b,
                                K.kc[il], K.vc[il], K.ikc[il], K.aq_sh_mid, K.as_sh_mid, K.meta_d + 1, hp.ln_eps,
                                nullptr, hp.idx_top_k, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        }
                        k_nc_dec_gemv_q8_rpb4<false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                        if (l.lora_wo) l.lora_wo.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, 1, K.st);
                    } else {
                        const int n_att = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N + l.idx_proj.N;
                        const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                        k_nc_dec_att_qkv_f16<<<(n_att + 15) / 16, 256, 0, K.st>>>(
                            K.cur, D,
                            (const uint16_t *) l.wq.v, K.q_buf, l.wq.N,
                            (const uint16_t *) l.wk.v, K.k_buf, l.wk.N,
                            (const uint16_t *) l.wv.v, K.v_buf, l.wv.N,
                            (const uint16_t *) l.idx_k.v, K.idx_k, l.idx_k.N,
                            (const uint16_t *) l.idx_proj.v, K.idx_w, l.idx_proj.N, idx_scale);
                        k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                        k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        k_nc_mqa_attn<<<dim3(h_att_loc, 1), 64, 0, K.st>>>(
                            K.q_buf, K.kc[il], K.vc[il], nullptr, K.attn_out, 0, K.meta_d + 1, h_att_loc, hp.idx_top_k, 1,
                            K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        k_nc_dec_gemv_f16_lds<false, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                            K.attn_out, (const uint16_t *) l.wo.v, K.upd, l.wo.K, D);
                    }
                }
            }
            const bool next_is_att = (il + 1 < hp.n_layer && !C[0].ly[il + 1].is_recr);
            const bool write_f32 = (!use_q8 || !use_q8_rtr) || (sparse && next_is_att);
            all_reduce_hc_write(il, false, ar_idx, use_q8, write_f32);
            if (!C[0].ly[il].has_ffn) continue;
            if (!C[0].ly[il].is_moe) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    if (use_q8 && l.ffn_up_qv && l.ffn_dn_qv) {
                        if (l.lora_ffn_up) {
                            k_nc_dec_gemv_q8_act_rpb4<false, false><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                            l.lora_ffn_up.apply_q8(K.aq_cur, K.as_cur, K.ffn_mid, K.lora_h, 1, K.st);
                            k_nc_act_relu_sqr_clamp16<<<(l.ffn_up.N + 255) / 256, 256, 0, K.st>>>(K.ffn_mid, l.ffn_up.N);
                        } else {
                            k_nc_dec_gemv_q8_act_rpb4<false, true><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                        }
                        k_nc_quant_q8<<<((l.ffn_up.N / 32) + 7) / 8, 256, 0, K.st>>>(K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, l.ffn_up.N, 1);
                        k_nc_dec_gemv_q8_rpb4<false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.ffn_dn_qv, l.ffn_dn_qs, K.upd, l.ffn_down.K, D);
                        if (l.lora_ffn_dn) l.lora_ffn_dn.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, 1, K.st);
                    } else {
                        k_nc_dec_gemv_f16_lds<false, true><<<(l.ffn_up.N + 15) / 16, 256, 0, K.st>>>(
                            K.cur, (const uint16_t *) l.ffn_up.v, K.ffn_mid, D, l.ffn_up.N);
                        k_nc_dec_gemv_f16_lds<false, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                            K.ffn_mid, (const uint16_t *) l.ffn_down.v, K.upd, l.ffn_down.K, D);
                    }
                }
                all_reduce_hc_write(il, true, ar_idx, use_q8, write_f32);
            } else {
                const int fl = hp.n_ff_exp[il] / TP;
                const int dl = hp.moe_latent / TP;
                const bool q8_moe = (use_q8 && C[0].ly[il].rtr_qv && C[0].ly[il].lat_dn_qv &&
                                     C[0].ly[il].sh_up_qv && C[0].ly[il].sh_dn_qv && C[0].ly[il].lat_up_qv);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    if (q8_moe && use_q8_rtr) {
                        k_nc_dec_moe_p1_q8_rpb4<<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                            l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                        if (l.lora_lat_dn) l.lora_lat_dn.apply_q8(K.aq_sh, K.as_sh, K.latent, K.lora_h, 1, K.st);
                        if (l.lora_sh_up)  l.lora_sh_up.apply_q8(K.aq_cur, K.as_cur, K.ffn_mid, K.lora_h, 1, K.st);
                    } else if (q8_moe) {
                        k_nc_dec_moe_p1_q8<<<(hp.n_expert + hp.moe_latent + fl + 15) / 16, 256, 0, K.st>>>(
                            K.shortcut, K.cur,
                            (const uint16_t *) l.ffn_gate_inp_f16,
                            l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                    } else {
                        k_nc_dec_moe_p1_f16<<<(hp.n_expert + hp.moe_latent + fl + 15) / 16, 256, 0, K.st>>>(
                            K.shortcut, K.cur,
                            (const uint16_t *) l.ffn_gate_inp_f16,
                            (const uint16_t *) l.ffn_latent_down.v,
                            (const uint16_t *) l.ffn_up_shexp.v,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                    }
                    k_nc_dec_moe_router_quant<<<1, 256, 0, K.st>>>(
                        K.router_lg, l.ffn_exp_probs_b, K.latent,
                        K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                        hp.n_expert, hp.n_expert_used, hp.moe_latent,
                        hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                        q8_moe ? K.ffn_mid : nullptr, q8_moe ? K.aq_sh_mid : nullptr, q8_moe ? K.as_sh_mid : nullptr, fl);
                    k_nc_dec_moe_up_mxfp4<<<(fl / 32) * hp.n_expert_used, 256, 0, K.st>>>(
                        K.aq, K.as,
                        (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl);
                    k_nc_dec_moe_dn_mxfp4_v2<2><<<(hp.moe_latent / 8) * 2, 256, 0, K.st>>>(
                        K.aq + lat_q_off, K.as + lat_s_off,
                        (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                        K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                    if (!q8_moe) {
                        k_nc_dec_gemv_f16_lds<false, false><<<(D + 15) / 16, 256, 0, K.st>>>(
                            K.ffn_mid, (const uint16_t *) l.ffn_down_shexp.v, K.upd, fl, D);
                    }
                }
                const uint32_t seq_off = (uint32_t) (++ar_idx);
                const int sl = (int) (seq_off & 1u);
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    if (q8_moe) {
                        // Single-stream fused ar_r (bid==0) || shexp_dn Q8_0 (bid=1..D/4) — 0 cross-stream events!
                        k_nc_dec_ar_r_shexp_dn_q8<<<1 + (D + 3) / 4, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm, K.latent,
                            K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                            C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                            hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                            K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                        k_nc_dec_gemv_q8_k32_rpb8<true><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq + c * dl, K.as + c * (dl / 32), l.lat_up_qv, l.lat_up_qs, K.upd, dl, D);
                        if (l.lora_sh_dn)  l.lora_sh_dn.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, 1, K.st);
                        if (l.lora_lat_up) l.lora_lat_up.apply_q8(K.aq + c * dl, K.as + c * (dl / 32), K.upd, K.lora_h, 1, K.st);
                    } else {
                        k_nc_dec_p2p_ar_rmsnorm<<<1, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm, K.latent,
                            K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl],
                            C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                            hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off);
                        k_nc_dec_gemv_f16_k32<true><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.latent + c * dl, (const uint16_t *) l.ffn_latent_up.v, K.upd, dl, D);
                    }
                }
                all_reduce_hc_write(il, true, ar_idx, use_q8, write_f32);
            }
        }
        // Final LM Head (0-LDS pre-quantized Q8_0 or FP16!)
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
            const int n_blk = (valid + 31) / 32;
            if (use_q8 && K.out_qv) {
                k_nc_lm_head_q8_preq_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    D, valid, c * nvl);
            } else {
                k_nc_lm_head_f16_blk_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.cur, (const uint16_t *) K.output.v,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    D, valid, c * nvl);
            }
            k_nc_argmax_reduce<<<1, 256, 0, K.st>>>(
                K.logits, (const int32_t *) (K.logits + n_blk), n_blk,
                K.argmax_v, K.argmax_i);
            NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
            NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
        }
    }

    int dec_graph_mode = -1;
    int run_decode_graph(int32_t tok, int p0, int mode = 0) {
        if (!C[0].dec_exec || dec_graph_mode != mode) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                if (C[c].dec_exec) { (void) hipGraphExecDestroy(C[c].dec_exec); C[c].dec_exec = nullptr; }
                NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed));
            }
            enqueue_dense_decode_step(mode != 1, mode == 0 || mode == 3, mode == 3);
            for (int c = 0; c < TP; ++c) {
                on(c);
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(C[c].st, &g));
                NC_CHECK(hipGraphInstantiate(&C[c].dec_exec, g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
            dec_graph_mode = mode;
        }
        const uint32_t base = ar_seq;
        ar_seq = base + 256u;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            K.meta_h[0] = tok;
            K.meta_h[1] = p0;
            K.meta_h[2] = (int32_t) base;
            NC_CHECK(hipMemcpyAsync(K.meta_d, K.meta_h, 3 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipGraphLaunch(K.dec_exec, K.st));
        }
        pos_cur = p0 + 1;
        int win = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipStreamSynchronize(C[c].st));
            if (c > 0 && (C[c].argmax_vh[0] > C[win].argmax_vh[0] ||
                          (C[c].argmax_vh[0] == C[win].argmax_vh[0] && C[c].argmax_ih[0] < C[win].argmax_ih[0])))
                win = c;
        }
        static bool cy_prof_dumped = false;
        if (!cy_prof_dumped && p0 == 45 && getenv("QZ_NC_PROF")) {
            cy_prof_dumped = true;
            uint64_t cy[16] = {};
            on(0);
            NC_CHECK(hipMemcpy(cy, C[0].prof_cy_d, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost));
            uint64_t tot = 0; for (int i = 0; i < 14; ++i) tot += cy[i];
            if (tot > 0) {
                // Convert clock64 ticks to percentage & approx ms (MI50 sclk ~1.725 GHz -> 1.725e6 ticks/ms)
                const double div = 1.725e6;
                fprintf(stderr,
                    "nc_cy_prof pos=45 tot=%.2fms | hc=%.2f gdp_mv=%.2f gdp_op=%.2f gdp_wo=%.2f att=%.2f ar_mix=%.2f "
                    "moe_p1=%.2f moe_p2=%.2f moe_up=%.2f moe_p3=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f\n",
                    tot/div, cy[0]/div, cy[1]/div, cy[2]/div, cy[3]/div, cy[4]/div, cy[5]/div,
                    cy[6]/div, cy[7]/div, cy[8]/div, cy[9]/div, cy[10]/div, cy[11]/div, cy[12]/div, cy[13]/div);
            }
        }
        return C[win].argmax_ih[0];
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
            if (K.dec_exec) { (void) hipGraphExecDestroy(K.dec_exec); K.dec_exec = nullptr; }
            for (int t = 0; t <= NC_MTP_MAX_T; ++t) {
                if (K.ver_exec[t]) { (void) hipGraphExecDestroy(K.ver_exec[t]); K.ver_exec[t] = nullptr; }
                if (K.ver_exec_sparse[t]) { (void) hipGraphExecDestroy(K.ver_exec_sparse[t]); K.ver_exec_sparse[t] = nullptr; }
            }
        }
        if (n_loaded_c0 == 0) {
            fprintf(stderr, "nemochonk: LoRA %s matched 0 projections\n", path);
            return false;
        }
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
        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            const auto & ml = K.ly[ml_idx];
            const float * ie = img_embd ? img_embd[c] : nullptr;
            const int32_t * ir = has_irow ? K.irow_d : nullptr;
            // Unnormalized h_main[0..m-1] -> K.upd (free at end of forward_chunk!)
            k_nc_hc_read_raw<<<m, 256, 0, K.st>>>(K.streams, K.hc_head_read, K.upd, D, m);
            // If p0 > 0, populate boundary position p0-1 using saved K.mtp_h[0] and toks[0]
            if (p0 > 0 && p0 - 1 < capacity) {
                k_nc_mtp_eh_concat_f16<<<1, 256, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.toks_d, K.mtp_h,
                    ml.nextn_enorm, ml.nextn_hnorm, (__half *) K.q_buf, D, hp.rms_eps, 1, ie, ir);
                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                D, 1, 2 * D, &ah, ml.nextn_eh_proj.v, rocblas_datatype_f16_r, 2 * D,
                                K.q_buf, rocblas_datatype_f16_r, 2 * D, &bh,
                                K.c_f16, rocblas_datatype_f16_r, D, K.c_f16, rocblas_datatype_f16_r, D,
                                rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                k_nc_f16_to_f32<false><<<((D >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, K.mtp_x, D);
                k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.mtp_x, ml.attn_norm, K.mtp_x, D, hp.rms_eps, 1);
                gemm(c, K.mtp_x, ml.wk, K.k_buf, 1, 1.0f, false);
                gemm(c, K.mtp_x, ml.wv, K.v_buf, 1, 1.0f, true);
                if (ml.idx_k.v && K.ikc[ml_idx]) {
                    gemm(c, K.mtp_x, ml.idx_k, K.idx_k, 1, 1.0f, true);
                    k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                }
                k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, (ml.idx_k.v && K.ikc[ml_idx]) ? K.idx_k : nullptr, K.kc[ml_idx], K.vc[ml_idx], (ml.idx_k.v && K.ikc[ml_idx]) ? K.ikc[ml_idx] : nullptr, p0 - 1, nullptr, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx]);
            }
            // Populate positions p0 .. p0 + m - 2 in <=512-row sub-batches (512 * 2*D*2B = 6 MB <= 8 MB K.q_buf)
            const int nm = m - 1;
            for (int off = 0; off < nm && p0 + off < capacity; off += 512) {
                const int b = std::min(512, std::min(nm - off, capacity - (p0 + off)));
                k_nc_mtp_eh_concat_f16<<<b, 256, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.toks_d + 1 + off, K.upd + (size_t) off * D,
                    ml.nextn_enorm, ml.nextn_hnorm, (__half *) K.q_buf, D, hp.rms_eps, b,
                    ie, ir ? (ir + 1 + off) : nullptr);
                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                D, b, 2 * D, &ah, ml.nextn_eh_proj.v, rocblas_datatype_f16_r, 2 * D,
                                K.q_buf, rocblas_datatype_f16_r, 2 * D, &bh,
                                K.c_f16, rocblas_datatype_f16_r, D, K.c_f16, rocblas_datatype_f16_r, D,
                                rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                k_nc_f16_to_f32<false><<<(((b * D) >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, K.cur, b * D);
                k_nc_rmsnorm<<<b, 256, 0, K.st>>>(K.cur, ml.attn_norm, K.cur, D, hp.rms_eps, b);
                gemm(c, K.cur, ml.wk, K.k_buf, b, 1.0f, false);
                gemm(c, K.cur, ml.wv, K.v_buf, b, 1.0f, true);
                if (ml.idx_k.v && K.ikc[ml_idx]) {
                    gemm(c, K.cur, ml.idx_k, K.idx_k, b, 1.0f, true);
                    k_nc_layernorm<<<b, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, b);
                }
                k_nc_kv_store<<<b, 256, 0, K.st>>>(K.k_buf, K.v_buf, (ml.idx_k.v && K.ikc[ml_idx]) ? K.idx_k : nullptr, K.kc[ml_idx], K.vc[ml_idx], (ml.idx_k.v && K.ikc[ml_idx]) ? K.ikc[ml_idx] : nullptr, p0 + off, nullptr, hp.head_dim, hp.idx_head_dim, b, K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx]);
            }
            // Save h_main[m-1] -> K.mtp_h[0..D-1] for next chunk or MTP draft step 0!
            NC_CHECK(hipMemcpyAsync(K.mtp_h, K.upd + (size_t) (m - 1) * D, (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, K.st));
        }
    }

    int run_mtp_draft(int32_t tok, int p_mtp) {
        const bool sparse = (p_mtp >= hp.idx_top_k && C[0].ly[hp.n_layer].idx_q_b.v != nullptr);
        auto & exec0 = sparse ? C[0].mtp_exec_sparse : C[0].mtp_exec;
        if (!exec0) {
            const int D = hp.n_embd, il = hp.n_layer;
            const int fl = hp.n_ff_exp[il] / TP, dl = hp.moe_latent / TP;
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            for (int c = 0; c < TP; ++c) {
                on(c);
                NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed));
                auto & K = C[c]; const auto & l = K.ly[il];
                k_nc_mtp_eh_norm_q8<<<1, 384, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.meta_d, K.mtp_h,
                    l.nextn_enorm, l.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                k_nc_dec_gemv_q8_rpb4<false><<<D / 4, 256, 0, K.st>>>(K.aq_eh, K.as_eh, l.eh_proj_qv, l.eh_proj_qs, K.mtp_x, 2 * D, D);
                k_nc_mtp_norm2_q8<<<1, 384, 0, K.st>>>(
                    K.mtp_x, l.attn_norm, K.aq_cur, K.as_cur, l.ffn_pre_exp_norm, K.aq_sh, K.as_sh, D, hp.rms_eps);
                const int n_att = l.wq.N + l.wk.N + l.wv.N + (l.ik_qv ? l.idx_k.N : 0);
                k_nc_dec_att_qkv_q8_rpb4<<<(n_att + 3) / 4, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, D,
                    l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                    l.wk_qv, l.wk_qs, K.k_buf, l.wk.N,
                    l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                    l.ik_qv, l.ik_qs, K.idx_k, l.ik_qv ? l.idx_k.N : 0);
                if (sparse) {
                    const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                    k_nc_rmsnorm<<<1, 256, 0, K.st>>>(K.mtp_x, l.attn_norm, K.cur, D, hp.rms_eps, 1);
                    k_nc_layernorm<<<1, 256, 0, K.st>>>(K.cur, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, 1);
                    if (l.idx_q_b_qv)
                        k_nc_dec_gemv_q8_lds<false><<<(l.idx_q_b.N + 15) / 16, 256, 0, K.st>>>(
                            K.idx_tmp, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, D, l.idx_q_b.N);
                    else if (l.idx_q_b.type == GGML_TYPE_F16)
                        k_nc_dec_gemv_f16_lds<false, false><<<(l.idx_q_b.N + 15) / 16, 256, 0, K.st>>>(
                            K.idx_tmp, (const uint16_t *) l.idx_q_b.v, K.idx_q, D, l.idx_q_b.N);
                    else
                        gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, 1);
                    gemm(c, K.cur, l.idx_proj, K.idx_w, 1, idx_scale);
                    k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                    k_nc_kv_store<<<1, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, 1, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                    uint32_t * g_hist1 = (uint32_t *) K.attn_out;
                    uint32_t * g_hist2 = g_hist1 + 4096;
                    uint32_t * g_meta  = g_hist1 + 8192;
                    k_nc_dec_zero_u32<<<33, 256, 0, K.st>>>(g_hist1, 8196);
                    k_nc_dec_dsa_score_m1<<<240, 256, 0, K.st>>>(K.idx_q, K.idx_w, K.ikc_q8[il], K.ikc_qs[il], K.dsa_scores, g_hist1, K.meta_d + 1);
                    k_nc_dec_dsa_find_cut<<<1, 512, 0, K.st>>>(g_hist1, g_meta, 0, hp.idx_top_k);
                    k_nc_dec_dsa_topk_p2<<<60, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_hist2, g_meta, K.meta_d + 1, hp.idx_top_k);
                    k_nc_dec_dsa_find_cut<<<1, 512, 0, K.st>>>(g_hist2, g_meta, 1, hp.idx_top_k);
                    k_nc_dec_dsa_topk_p3<<<60, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_meta, K.meta_d + 1, hp.idx_top_k, 0);
                    k_nc_dec_dsa_topk_p3<<<60, 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_meta, K.meta_d + 1, hp.idx_top_k, 1);
                    k_nc_dec_mqa_splitk_part<<<dim3(h_att_loc, NC_MQA_SPLITK), 256, 0, K.st>>>(
                        K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, K.meta_d + 1, hp.idx_top_k);
                    k_nc_dec_mqa_splitk_red_q8<<<h_att_loc, 256, 0, K.st>>>(
                        K.attn_out, K.aq_sh_mid, K.as_sh_mid);
                } else {
                    k_nc_dec_mqa_fused_q8<<<h_att_loc, 256, 0, K.st>>>(
                        K.q_buf, K.k_buf, K.v_buf, K.idx_k, l.idx_k_norm, l.idx_k_norm_b,
                        K.kc[il], K.vc[il], K.ikc[il], K.aq_sh_mid, K.as_sh_mid, K.meta_d + 1, hp.ln_eps,
                        nullptr, hp.idx_top_k, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                }
                k_nc_dec_gemv_q8_rpb4<false><<<D / 4, 256, 0, K.st>>>(K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                k_nc_mtp_p2p_ar_add_norm_q8<<<1, 384, 0, K.st>>>(
                    K.upd, K.mtp_x, K.mtp_x, l.ffn_norm, K.aq_cur, K.as_cur,
                    K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                    C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                    D, (const uint32_t *) (K.meta_d + 2), 1u, hp.rms_eps);
                k_nc_dec_moe_p1_q8_rpb4<<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                    K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                    l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                    K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                k_nc_dec_moe_router_quant<<<1, 256, 0, K.st>>>(
                    K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                    hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                    K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl);
                k_nc_dec_moe_up_mxfp4<<<(fl / 32) * hp.n_expert_used, 256, 0, K.st>>>(
                    K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                    K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl);
                k_nc_dec_moe_dn_mxfp4<<<(hp.moe_latent / 8) * 5, 256, 0, K.st>>>(
                    K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                    K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                k_nc_dec_ar_r_shexp_dn_q8<<<1 + D / 4, 256, 0, K.st>>>(
                    K.routed, l.ffn_routed_norm, K.latent,
                    K.ar_in[0][0], K.ar_in[1][0], K.ar_flag[0][0], K.ar_flag[1][0],
                    C[c ^ 1].ar_in[0][0], C[c ^ 1].ar_flag[0][0], C[c ^ 3].ar_in[1][0], C[c ^ 3].ar_flag[1][0],
                    hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), 2u, K.aq, K.as,
                    K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                k_nc_dec_gemv_q8_k32_rpb8<true><<<D / 8, 256, 0, K.st>>>(
                    K.aq + c * dl, K.as + c * (dl / 32), l.lat_up_qv, l.lat_up_qs, K.upd, dl, D);
                // Write post-MoE residual directly into K.mtp_h so depth 2 & 3 chain with ZERO copies!
                k_nc_mtp_p2p_ar_add_norm_q8<<<1, 384, 0, K.st>>>(
                    K.upd, K.mtp_x, K.mtp_h, l.nextn_shared_head_norm, K.aq_cur, K.as_cur,
                    K.ar_in[0][1], K.ar_in[1][1], K.ar_flag[0][1], K.ar_flag[1][1],
                    C[c ^ 1].ar_in[0][1], C[c ^ 1].ar_flag[0][1], C[c ^ 3].ar_in[1][1], C[c ^ 3].ar_flag[1][1],
                    D, (const uint32_t *) (K.meta_d + 2), 3u, hp.rms_eps);
                const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
                const int n_blk = (valid + 31) / 32;
                k_nc_lm_head_q8_preq_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs, K.logits, (int32_t *) (K.logits + n_blk), D, valid, c * nvl);
                k_nc_argmax_reduce<<<1, 256, 0, K.st>>>(K.logits, (const int32_t *) (K.logits + n_blk), n_blk, K.argmax_v, K.argmax_i);
                NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
                NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(K.st, &g));
                NC_CHECK(hipGraphInstantiate(sparse ? &K.mtp_exec_sparse : &K.mtp_exec, g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
        }
        const uint32_t base = ar_seq; ar_seq = base + 8u;
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            K.meta_h[0] = tok; K.meta_h[1] = p_mtp; K.meta_h[2] = (int32_t) base;
            NC_CHECK(hipMemcpyAsync(K.meta_d, K.meta_h, 3 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipGraphLaunch(sparse ? K.mtp_exec_sparse : K.mtp_exec, K.st));
        }
        int win = 0;
        for (int c = 0; c < TP; ++c) {
            on(c); NC_CHECK(hipStreamSynchronize(C[c].st));
            if (c > 0 && (C[c].argmax_vh[0] > C[win].argmax_vh[0] ||
                          (C[c].argmax_vh[0] == C[win].argmax_vh[0] && C[c].argmax_ih[0] < C[win].argmax_ih[0])))
                win = c;
        }
        return C[win].argmax_ih[0];
    }

    template <int T, bool SPARSE = false>
    void run_verify_graph_t(const int32_t * toks, int p0, int32_t * pred_out, bool chained_toks = false) {
        auto & exec0 = SPARSE ? C[0].ver_exec_sparse[T] : C[0].ver_exec[T];
        if (!exec0) {
            const int D = hp.n_embd;
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamBeginCapture(C[c].st, hipStreamCaptureModeRelaxed)); }
            int ar_idx = 0;
            auto ar_hc = [&](int il, bool is_ffn) {
                const uint32_t seq_off = (uint32_t) (++ar_idx);
                const int sl = (int) (seq_off & 1u);
                const bool has_ffn = C[0].ly[il].has_ffn;
                const bool to_ffn = (!is_ffn && has_ffn);
                const bool to_next = (!to_ffn && il + 1 < hp.n_layer);
                const bool to_head = (!to_ffn && il + 1 == hp.n_layer);
                const bool write_f32 = (SPARSE && to_next && !C[0].ly[il + 1].is_recr);
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c]; const auto & l = K.ly[il];
                    const float * nh0 = nullptr, * nr0 = nullptr, * nh1 = nullptr, * nr1 = nullptr;
                    if (to_ffn) { nh0 = l.hc_ffn_read; nr0 = l.ffn_norm; }
                    else if (to_next) {
                        const auto & ln = K.ly[il + 1];
                        nh0 = ln.hc_attn_read; nr0 = ln.attn_norm;
                        if (ln.hc_moe_read) { nh1 = ln.hc_moe_read; nr1 = ln.ffn_pre_exp_norm; }
                    } else if (to_head) { nh0 = K.hc_head_read; nr0 = K.output_norm; }
                    k_nc_ver_p2p_ar_hc_write<T><<<T, 384, 0, K.st>>>(
                        K.upd, K.streams, is_ffn ? l.hc_ffn_mix : l.hc_attn_mix, is_ffn ? l.hc_ffn_write : l.hc_attn_write,
                        K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                        C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                        D, (const uint32_t *) (K.meta_d + 2), seq_off, nh0, nr0, nh1, nr1, hp.rms_eps,
                        K.aq_cur, K.as_cur, K.aq_sh, K.as_sh, to_head ? K.mtp_h : nullptr,
                        write_f32 ? K.cur : nullptr);
                }
            };
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c]; const auto & l0 = K.ly[0];
                k_nc_ver_embd_hc0_q8<T><<<T, 384, 0, K.st>>>(
                    (const uint16_t *) K.tok_embd.v, K.toks_d, K.streams,
                    l0.hc_attn_read, l0.attn_norm, K.aq_cur, K.as_cur, D, hp.rms_eps);
            }
            for (int il = 0; il < hp.n_layer; ++il) {
                for (int c = 0; c < TP; ++c) {
                    on(c); auto & K = C[c]; const auto & l = K.ly[il];
                    if (l.is_recr) {
                        const int n_raw = l.wq.N + l.wk.N + l.wv.N + l.wg.N + l.ssm_alpha.N + l.ssm_beta.N;
                        k_nc_ver_gdp_in_q8_rpb4<T><<<(n_raw + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, l.w_qkvgab_qv, l.w_qkvgab_qs, D,
                            K.q_buf, l.wq.N, K.k_buf, l.wk.N, K.v_buf, l.wv.N,
                            K.g_buf, l.wg.N, K.ssm_g, l.ssm_alpha.N, K.ssm_b, l.ssm_beta.N);
                        if (l.lora_wq) l.lora_wq.apply_q8(K.aq_cur, K.as_cur, K.q_buf, K.lora_h, T, K.st);
                        if (l.lora_wk) l.lora_wk.apply_q8(K.aq_cur, K.as_cur, K.k_buf, K.lora_h, T, K.st);
                        if (l.lora_wv) l.lora_wv.apply_q8(K.aq_cur, K.as_cur, K.v_buf, K.lora_h, T, K.st);
                        k_nc_ver_gdp_conv_scan6<T><<<h_ssm_loc, 512, 0, K.st>>>(
                            K.q_buf, K.k_buf, K.v_buf, K.g_buf, l.ssm_conv1d, K.conv_hist[il],
                            l.ssm_dt_b, l.ssm_a, l.ssm_norm, K.ssm_g, K.ssm_b, K.ssm_st[il],
                            K.snap_ch[il], K.snap_st[il], K.aq_sh_mid, K.as_sh_mid, h_ssm_loc, hp.ssm_decay_min, hp.rms_eps);
                        k_nc_ver_gemv_q8_k32_rpb8<T, false><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, h_ssm_loc * 64, D, h_ssm_loc * 64, 0);
                        if (l.lora_wo) l.lora_wo.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, T, K.st);
                    } else {
                        const int n_att = l.wq.N + l.wk.N + l.wv.N + l.idx_k.N;
                        k_nc_ver_att_qkv_q8_rpb4<T><<<(n_att + 3) / 4, 256, 0, K.st>>>(
                            K.aq_cur, K.as_cur, D, l.wq_qv, l.wq_qs, K.q_buf, l.wq.N,
                            l.wk_qv, l.wk_qs, K.k_buf, l.wk.N, l.wv_qv, l.wv_qs, K.v_buf, l.wv.N,
                            l.ik_qv, l.ik_qs, K.idx_k, l.idx_k.N);
                        if (l.lora_wq) l.lora_wq.apply_q8(K.aq_cur, K.as_cur, K.q_buf, K.lora_h, T, K.st);
                        if (l.lora_wk) l.lora_wk.apply_q8(K.aq_cur, K.as_cur, K.k_buf, K.lora_h, T, K.st);
                        if (l.lora_wv) l.lora_wv.apply_q8(K.aq_cur, K.as_cur, K.v_buf, K.lora_h, T, K.st);
                        if constexpr (SPARSE) {
                            const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                            k_nc_layernorm<<<T, 256, 0, K.st>>>(K.cur, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, T);
                            if (l.idx_q_b_qv) {
                                k_nc_quant_q8<<<dim3(((D / 32) + 7) / 8, T), 256, 0, K.st>>>(K.idx_tmp, K.aq_sh_mid, K.as_sh_mid, D, T);
                                k_nc_ver_gemv_q8_rpb4<T, false, false><<<(l.idx_q_b.N + 3) / 4, 256, 0, K.st>>>(
                                    K.aq_sh_mid, K.as_sh_mid, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, D, l.idx_q_b.N);
                            } else {
                                gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, T);
                            }
                            gemm(c, K.cur, l.idx_proj, K.idx_w, T, idx_scale);
                            k_nc_layernorm<<<T, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, T);
                            k_nc_kv_store<<<T, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], 0, K.meta_d + 1, hp.head_dim, hp.idx_head_dim, T, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                            uint32_t * g_buf = (uint32_t *) K.attn_out;
                            k_nc_dec_zero_u32<<<(T * 8196 + 255) / 256, 256, 0, K.st>>>(g_buf, T * 8196);
                            k_nc_ver_dsa_score<T><<<240, 256, 0, K.st>>>(K.idx_q, K.idx_w, K.ikc_q8[il], K.ikc_qs[il], K.dsa_scores, g_buf, K.meta_d + 1, capacity);
                            k_nc_ver_dsa_find_cut<<<T, 512, 0, K.st>>>(g_buf, 0, hp.idx_top_k);
                            k_nc_ver_dsa_topk_p2<<<dim3(60, T), 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_buf, K.meta_d + 1, capacity, hp.idx_top_k);
                            k_nc_ver_dsa_find_cut<<<T, 512, 0, K.st>>>(g_buf, 1, hp.idx_top_k);
                            k_nc_ver_dsa_topk_p3<<<dim3(60, T), 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_buf, K.meta_d + 1, capacity, hp.idx_top_k, 0);
                            k_nc_ver_dsa_topk_p3<<<dim3(60, T), 256, 0, K.st>>>(K.dsa_scores, K.dsa_sel, g_buf, K.meta_d + 1, capacity, hp.idx_top_k, 1);
                            k_nc_ver_mqa_splitk_part<<<dim3(h_att_loc, NC_MQA_SPLITK, T), 256, 0, K.st>>>(
                                K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, K.meta_d + 1, h_att_loc, hp.idx_top_k);
                            k_nc_ver_mqa_splitk_red_q8<<<dim3(h_att_loc, T), 256, 0, K.st>>>(
                                K.attn_out, K.aq_sh_mid, K.as_sh_mid, h_att_loc);
                        } else {
                            k_nc_ver_mqa_fused_q8<T><<<dim3(h_att_loc, T), 256, 0, K.st>>>(
                                K.q_buf, K.k_buf, K.v_buf, K.idx_k, l.idx_k_norm, l.idx_k_norm_b,
                                K.kc[il], K.vc[il], K.ikc[il], K.aq_sh_mid, K.as_sh_mid, K.meta_d + 1, h_att_loc, hp.ln_eps,
                                K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        }
                        k_nc_ver_gemv_q8_rpb4<T, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.wo_qv, l.wo_qs, K.upd, l.wo.K, D);
                        if (l.lora_wo) l.lora_wo.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, T, K.st);
                    }
                }
                ar_hc(il, false);
                if (!C[0].ly[il].has_ffn) continue;
                if (!C[0].ly[il].is_moe) {
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        if (l.lora_ffn_up) {
                            k_nc_ver_gemv_q8_rpb4<T, false, false><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                            l.lora_ffn_up.apply_q8(K.aq_cur, K.as_cur, K.ffn_mid, K.lora_h, T, K.st);
                            k_nc_act_relu_sqr_clamp16<<<(T * l.ffn_up.N + 255) / 256, 256, 0, K.st>>>(K.ffn_mid, T * l.ffn_up.N);
                        } else {
                            k_nc_ver_gemv_q8_rpb4<T, false, true><<<(l.ffn_up.N + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, l.ffn_up_qv, l.ffn_up_qs, K.ffn_mid, D, l.ffn_up.N);
                        }
                        k_nc_quant_q8<<<dim3(((l.ffn_up.N / 32) + 7) / 8, T), 256, 0, K.st>>>(K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, l.ffn_up.N, T);
                        k_nc_ver_gemv_q8_rpb4<T, false, false><<<(D + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh_mid, K.as_sh_mid, l.ffn_dn_qv, l.ffn_dn_qs, K.upd, l.ffn_down.K, D);
                        if (l.lora_ffn_dn) l.lora_ffn_dn.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, T, K.st);
                    }
                    ar_hc(il, true);
                } else {
                    const int fl = hp.n_ff_exp[il] / TP, dl = hp.moe_latent / TP;
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        k_nc_ver_moe_p1_q8_rpb4<T><<<(hp.n_expert + hp.moe_latent + fl + 3) / 4, 256, 0, K.st>>>(
                            K.aq_sh, K.as_sh, K.aq_cur, K.as_cur,
                            l.rtr_qv, l.rtr_qs, l.lat_dn_qv, l.lat_dn_qs, l.sh_up_qv, l.sh_up_qs,
                            K.router_lg, K.latent, K.ffn_mid, D, hp.n_expert, hp.moe_latent, fl);
                        if (l.lora_lat_dn) l.lora_lat_dn.apply_q8(K.aq_sh, K.as_sh, K.latent, K.lora_h, T, K.st);
                        if (l.lora_sh_up)  l.lora_sh_up.apply_q8(K.aq_cur, K.as_cur, K.ffn_mid, K.lora_h, T, K.st);
                        k_nc_ver_moe_router_quant<<<T, 256, 0, K.st>>>(
                            K.router_lg, l.ffn_exp_probs_b, K.latent, K.exp_ids, K.exp_wts, K.aq, K.as, K.routed,
                            hp.n_expert, hp.n_expert_used, hp.moe_latent, hp.expert_scale, hp.expert_norm ? 1 : 0, hp.router_bias_on_logits ? 1 : 0,
                            K.ffn_mid, K.aq_sh_mid, K.as_sh_mid, fl);
                        k_nc_ver_moe_up_mxfp4<<<dim3((fl / 32) * hp.n_expert_used, T), 256, 0, K.st>>>(
                            K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                            K.exp_ids, K.aq + lat_q_off, K.as + lat_s_off, hp.moe_latent, fl, hp.n_expert_used);
                        k_nc_ver_moe_dn_mxfp4<<<dim3((hp.moe_latent / 8) * 5, T), 256, 0, K.st>>>(
                            K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                            K.exp_ids, K.exp_wts, K.routed, fl, hp.moe_latent, hp.n_expert_used);
                    }
                    const uint32_t seq_off = (uint32_t) (++ar_idx);
                    const int sl = (int) (seq_off & 1u);
                    for (int c = 0; c < TP; ++c) {
                        on(c); auto & K = C[c]; const auto & l = K.ly[il];
                        k_nc_ver_ar_r_shexp_dn_q8<T><<<T + D / 4, 256, 0, K.st>>>(
                            K.routed, l.ffn_routed_norm,
                            K.ar_in[0][sl], K.ar_in[1][sl], K.ar_flag[0][sl], K.ar_flag[1][sl],
                            C[c ^ 1].ar_in[0][sl], C[c ^ 1].ar_flag[0][sl], C[c ^ 3].ar_in[1][sl], C[c ^ 3].ar_flag[1][sl],
                            hp.moe_latent, hp.rms_eps, (const uint32_t *) (K.meta_d + 2), seq_off, K.aq, K.as,
                            K.aq_sh_mid, K.as_sh_mid, l.sh_dn_qv, l.sh_dn_qs, K.upd, fl, D);
                        k_nc_ver_gemv_q8_k32_rpb8<T, true><<<(D + 7) / 8, 256, 0, K.st>>>(
                            K.aq, K.as, l.lat_up_qv, l.lat_up_qs, K.upd, dl, D, hp.moe_latent, c * dl);
                        if (l.lora_sh_dn)  l.lora_sh_dn.apply_q8(K.aq_sh_mid, K.as_sh_mid, K.upd, K.lora_h, T, K.st);
                        if (l.lora_lat_up) l.lora_lat_up.apply_q8(K.aq, K.as, K.upd, K.lora_h, T, K.st, hp.moe_latent, c * dl);
                    }
                    ar_hc(il, true);
                }
            }
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
                const int n_blk = (valid + 31) / 32;
                k_nc_ver_lm_head_q8_preq_argmax<T><<<n_blk, 256, 0, K.st>>>(
                    K.aq_cur, K.as_cur, K.out_qv, K.out_qs, K.logits, (int32_t *) (K.logits + T * n_blk), D, valid, c * nvl, n_blk);
                k_nc_ver_argmax_reduce<T><<<T, 256, 0, K.st>>>(
                    K.logits, (const int32_t *) (K.logits + T * n_blk), n_blk, K.argmax_v, K.argmax_i);
                NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, (size_t) T * sizeof(float), hipMemcpyDeviceToHost, K.st));
                NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, (size_t) T * sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
                hipGraph_t g = nullptr;
                NC_CHECK(hipStreamEndCapture(K.st, &g));
                NC_CHECK(hipGraphInstantiate(SPARSE ? &K.ver_exec_sparse[T] : &K.ver_exec[T], g, nullptr, nullptr, 0));
                NC_CHECK(hipGraphDestroy(g));
            }
        }
        const uint32_t base = ar_seq; ar_seq = base + 256u;
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            if (!chained_toks) {
                for (int t = 0; t < T; ++t) K.toks_h[t] = toks[t];
                K.meta_h[0] = toks[0];
                NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, (size_t) T * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            } else {
                K.meta_h[0] = 0;
            }
            K.meta_h[1] = p0; K.meta_h[2] = (int32_t) base;
            NC_CHECK(hipMemcpyAsync(K.meta_d, K.meta_h, 3 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipGraphLaunch(SPARSE ? K.ver_exec_sparse[T] : K.ver_exec[T], K.st));
        }
        for (int c = 0; c < TP; ++c) { on(c); NC_CHECK(hipStreamSynchronize(C[c].st)); }
        for (int t = 0; t < T; ++t) {
            int win = 0;
            for (int c = 1; c < TP; ++c) {
                if (C[c].argmax_vh[t] > C[win].argmax_vh[t] ||
                    (C[c].argmax_vh[t] == C[win].argmax_vh[t] && C[c].argmax_ih[t] < C[win].argmax_ih[t]))
                    win = c;
            }
            pred_out[t] = C[win].argmax_ih[t];
        }
    }

    void run_verify_graph(const int32_t * toks, int T, int p0, int32_t * pred_out, bool chained_toks = false) {
        const bool sparse = (p0 + T > hp.idx_top_k);
        if (sparse) {
            if (T == 2)      run_verify_graph_t<2, true>(toks, p0, pred_out, chained_toks);
            else if (T == 3) run_verify_graph_t<3, true>(toks, p0, pred_out, chained_toks);
            else             run_verify_graph_t<4, true>(toks, p0, pred_out, chained_toks);
        } else {
            if (T == 2)      run_verify_graph_t<2, false>(toks, p0, pred_out, chained_toks);
            else if (T == 3) run_verify_graph_t<3, false>(toks, p0, pred_out, chained_toks);
            else             run_verify_graph_t<4, false>(toks, p0, pred_out, chained_toks);
        }
    }

    // Zero-inter-draft-sync chained MTP draft + verify (1 single 4-GPU sync per round!)
    void run_mtp_draft_and_verify(int32_t tok0, int mtp_k, int p0, int32_t * draft_out, int32_t * pred_out) {
        const int T = mtp_k + 1;
        const int p_mtp0 = p0 - 1;
        const bool has_idx = (C[0].ly[hp.n_layer].idx_q_b.v != nullptr);
        const bool sparse0 = (p_mtp0 >= hp.idx_top_k && has_idx);
        const bool sparse_end = ((p_mtp0 + mtp_k - 1) >= hp.idx_top_k && has_idx);
        const bool ver_sparse = (p0 + T > hp.idx_top_k);
        const bool have_mtp = ((sparse0 ? C[0].mtp_exec_sparse : C[0].mtp_exec) != nullptr);
        const bool have_ver = ((ver_sparse ? C[0].ver_exec_sparse[T] : C[0].ver_exec[T]) != nullptr);
        static const bool use_chain = (!getenv("QZ_NC_CHAIN") || atoi(getenv("QZ_NC_CHAIN")) != 0);
        const bool can_chain = (use_chain && TP == 4 && qz_link == QZ_LINK_P2P && sparse0 == sparse_end && have_mtp && have_ver);
        if (!can_chain) {
            draft_out[0] = tok0;
            for (int d = 0; d < mtp_k; ++d) draft_out[d + 1] = run_mtp_draft(draft_out[d], p_mtp0 + d);
            run_verify_graph(draft_out, T, p0, pred_out, false);
            return;
        }
        const uint32_t base = ar_seq;
        ar_seq = base + (uint32_t) (8 * mtp_k);
        for (int c = 0; c < TP; ++c) {
            on(c); auto & K = C[c];
            K.toks_h[0] = tok0;
            K.meta_h[0] = tok0; K.meta_h[1] = p_mtp0; K.meta_h[2] = (int32_t) base;
            NC_CHECK(hipMemcpyAsync(K.toks_d, K.toks_h, sizeof(int32_t), hipMemcpyHostToDevice, K.st));
            NC_CHECK(hipMemcpyAsync(K.meta_d, K.meta_h, 3 * sizeof(int32_t), hipMemcpyHostToDevice, K.st));
        }
        for (int d = 0; d < mtp_k; ++d) {
            const uint32_t aseq = ++am_seq;
            for (int c = 0; c < TP; ++c) {
                on(c); auto & K = C[c];
                NC_CHECK(hipGraphLaunch(sparse0 ? K.mtp_exec_sparse : K.mtp_exec, K.st));
            }
            // 4-card stream barrier before p2p_argmax_step is required on gfx906/ROCm 7.14 for both
            // dense and sparse captured graphs; still eliminates all D2H/H2D argmax and toks_d round-trips.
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
        }
        // Copy draft[1..mtp_k] back to host async while verify runs on GPU
        on(0);
        NC_CHECK(hipMemcpyAsync(C[0].toks_h + 1, C[0].toks_d + 1, (size_t) mtp_k * sizeof(int32_t), hipMemcpyDeviceToHost, C[0].st));
        run_verify_graph(nullptr, T, p0, pred_out, true);
        draft_out[0] = tok0;
        for (int d = 0; d < mtp_k; ++d) draft_out[d + 1] = C[0].toks_h[d + 1];
    }

    // Commit k_last (0..T-1): rollback GDP snapshots if k_last < T-1, populate exact blk.40 KV slots
    // [cur_pos .. cur_pos + k_last - 1] from K.mtp_h[0..k_last-1] + K.toks_d[1..k_last], and move K.mtp_h[k_last] -> K.mtp_h[0]!
    void mtp_commit(int k_last, int T, int cur_pos, int new_pos) {
        const int D = hp.n_embd;
        const int ml_idx = hp.n_layer;
        const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);
        const int st_f4 = (h_ssm_loc * 128 * 64) >> 2;
        const int ch_f4 = (3 * conv_c) >> 2;
        const __half ah = __float2half(1.0f), bh = __float2half(0.0f);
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
                    if (ml.eh_proj_qv && ml.wk_qv && ml.wv_qv) {
                        const int n_kv = ml.wk.N + ml.wv.N + (ml.ik_qv ? ml.idx_k.N : 0);
                        for (int i = 0; i < k_last; ++i) {
                            k_nc_mtp_eh_norm_q8<<<1, 384, 0, K.st>>>(
                                (const uint16_t *) K.tok_embd.v, K.toks_d + 1 + i, K.mtp_h + (size_t) i * D,
                                ml.nextn_enorm, ml.nextn_hnorm, K.aq_eh, K.as_eh, D, hp.rms_eps);
                            k_nc_dec_gemv_q8_rpb4<false><<<D / 4, 256, 0, K.st>>>(K.aq_eh, K.as_eh, ml.eh_proj_qv, ml.eh_proj_qs, K.mtp_x, 2 * D, D);
                            k_nc_mtp_norm2_q8<<<1, 384, 0, K.st>>>(
                                K.mtp_x, ml.attn_norm, K.aq_cur, K.as_cur, ml.ffn_pre_exp_norm, K.aq_sh, K.as_sh, D, hp.rms_eps);
                            k_nc_dec_att_qkv_q8_rpb4<<<(n_kv + 3) / 4, 256, 0, K.st>>>(
                                K.aq_cur, K.as_cur, D,
                                nullptr, nullptr, nullptr, 0,
                                ml.wk_qv, ml.wk_qs, K.k_buf, ml.wk.N,
                                ml.wv_qv, ml.wv_qs, K.v_buf, ml.wv.N,
                                ml.ik_qv, ml.ik_qs, K.idx_k, ml.ik_qv ? ml.idx_k.N : 0);
                            if (ml.ik_qv && K.ikc[ml_idx])
                                k_nc_layernorm<<<1, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, 1);
                            k_nc_kv_store<<<1, 256, 0, K.st>>>(
                                K.k_buf, K.v_buf, (ml.ik_qv && K.ikc[ml_idx]) ? K.idx_k : nullptr,
                                K.kc[ml_idx], K.vc[ml_idx], (ml.ik_qv && K.ikc[ml_idx]) ? K.ikc[ml_idx] : nullptr,
                                cur_pos + i, nullptr, hp.head_dim, hp.idx_head_dim, 1,
                                K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx]);
                        }
                    } else {
                        k_nc_mtp_eh_concat_f16<<<k_last, 256, 0, K.st>>>(
                            (const uint16_t *) K.tok_embd.v, K.toks_d + 1, K.mtp_h,
                            ml.nextn_enorm, ml.nextn_hnorm, (__half *) K.q_buf, D, hp.rms_eps, k_last);
                        rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                        D, k_last, 2 * D, &ah, ml.nextn_eh_proj.v, rocblas_datatype_f16_r, 2 * D,
                                        K.q_buf, rocblas_datatype_f16_r, 2 * D, &bh,
                                        K.c_f16, rocblas_datatype_f16_r, D, K.c_f16, rocblas_datatype_f16_r, D,
                                        rocblas_datatype_f16_r, rocblas_gemm_algo_standard, 0, 0);
                        k_nc_f16_to_f32<false><<<(((k_last * D) >> 2) + 255) / 256, 256, 0, K.st>>>(K.c_f16, K.cur, k_last * D);
                        k_nc_rmsnorm<<<k_last, 256, 0, K.st>>>(K.cur, ml.attn_norm, K.cur, D, hp.rms_eps, k_last);
                        gemm(c, K.cur, ml.wk, K.k_buf, k_last, 1.0f, false);
                        gemm(c, K.cur, ml.wv, K.v_buf, k_last, 1.0f, true);
                        if (ml.idx_k.v && K.ikc[ml_idx]) {
                            gemm(c, K.cur, ml.idx_k, K.idx_k, k_last, 1.0f, true);
                            k_nc_layernorm<<<k_last, 256, 0, K.st>>>(K.idx_k, ml.idx_k_norm, ml.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, k_last);
                        }
                        k_nc_kv_store<<<k_last, 256, 0, K.st>>>(K.k_buf, K.v_buf, (ml.idx_k.v && K.ikc[ml_idx]) ? K.idx_k : nullptr, K.kc[ml_idx], K.vc[ml_idx], (ml.idx_k.v && K.ikc[ml_idx]) ? K.ikc[ml_idx] : nullptr, cur_pos, nullptr, hp.head_dim, hp.idx_head_dim, k_last, K.ikc_q8[ml_idx], K.ikc_qs[ml_idx], K.kc_q8[ml_idx], K.kc_qs[ml_idx], K.vc_q8[ml_idx], K.vc_qs[ml_idx]);
                    }
                }
                NC_CHECK(hipMemcpyAsync(K.mtp_h, K.mtp_h + (size_t) k_last * D, (size_t) D * sizeof(float), hipMemcpyDeviceToDevice, K.st));
            }
        }
        pos_cur = new_pos;
    }

    int run_decode_cycle(int32_t tok, int p0) {
        const uint32_t base = ar_seq;
        ar_seq = base + 256u;
        for (int c = 0; c < TP; ++c) {
            on(c);
            auto & K = C[c];
            if (K.out_qv) {
                k_nc_cycle_tp4<true><<<NC_CY_BLOCKS, NC_CY_THREADS, 0, K.st>>>(K.cy_args_d, tok, p0, base);
            } else {
                k_nc_cycle_tp4<false><<<NC_CY_BLOCKS, NC_CY_THREADS, 0, K.st>>>(K.cy_args_d, tok, p0, base);
            }
            const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
            const int n_blk = (valid + 31) / 32;
            if (K.out_qv) {
                k_nc_lm_head_q8_blk_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.cur, K.out_qv, K.out_qs,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    hp.n_embd, valid, c * nvl);
            } else {
                k_nc_lm_head_f16_blk_argmax<<<n_blk, 256, 0, K.st>>>(
                    K.cur, (const uint16_t *) K.output.v,
                    K.logits, (int32_t *) (K.logits + n_blk),
                    hp.n_embd, valid, c * nvl);
            }
            k_nc_argmax_reduce<<<1, 256, 0, K.st>>>(
                K.logits, (const int32_t *) (K.logits + n_blk), n_blk,
                K.argmax_v, K.argmax_i);
            NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
            NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
        }
        pos_cur = p0 + 1;
        int win = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipStreamSynchronize(C[c].st));
            if (c > 0 && (C[c].argmax_vh[0] > C[win].argmax_vh[0] ||
                          (C[c].argmax_vh[0] == C[win].argmax_vh[0] && C[c].argmax_ih[0] < C[win].argmax_ih[0])))
                win = c;
        }
        static bool cy_prof_dumped = false;
        if (!cy_prof_dumped && p0 == 45 && getenv("QZ_NC_PROF")) {
            cy_prof_dumped = true;
            uint64_t cy[16] = {};
            on(0);
            NC_CHECK(hipMemcpy(cy, C[0].prof_cy_d, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost));
            uint64_t tot = 0; for (int i = 0; i < 14; ++i) tot += cy[i];
            if (tot > 0) {
                // Convert clock64 ticks to percentage & approx ms (MI50 sclk ~1.725 GHz -> 1.725e6 ticks/ms)
                const double div = 1.725e6;
                fprintf(stderr,
                    "nc_cy_prof pos=45 tot=%.2fms | hc=%.2f gdp_mv=%.2f gdp_op=%.2f gdp_wo=%.2f att=%.2f ar_mix=%.2f "
                    "moe_p1=%.2f moe_p2=%.2f moe_up=%.2f moe_p3=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f\n",
                    tot/div, cy[0]/div, cy[1]/div, cy[2]/div, cy[3]/div, cy[4]/div, cy[5]/div,
                    cy[6]/div, cy[7]/div, cy[8]/div, cy[9]/div, cy[10]/div, cy[11]/div, cy[12]/div, cy[13]/div);
            }
        }
        return C[win].argmax_ih[0];
    }

    // Forward pass for m tokens (1 <= m <= M_MAX) starting at position p0; returns greedy argmax of last token if want_logits.
    int forward_chunk(const int32_t * toks, int m, int p0, bool want_logits,
                      const float * const * img_embd = nullptr, const int32_t * irow_host = nullptr,
                      bool need_mtp = true) {
        const int D = hp.n_embd;
        const bool has_img = (img_embd != nullptr && irow_host != nullptr);
        const bool do_prof = (m == 1 && want_logits && prof_left > 0 && p0 >= 40) ||
                             (m >= 64 && pf_prof_left > 0);
        if (m >= 64 && pf_prof_left > 0) --pf_prof_left;
        if constexpr (TP == 4) {
            static const bool use_cycle = (getenv("QZ_USE_CYCLE") && atoi(getenv("QZ_USE_CYCLE")) != 0);
            static const bool no_graphs = (getenv("QZ_NO_GRAPHS") && atoi(getenv("QZ_NO_GRAPHS")) != 0);
            if (!has_img && !do_prof && qz_link == QZ_LINK_P2P && m == 1 && want_logits) {
                if (use_cycle && p0 < hp.idx_top_k) return run_decode_cycle(toks[0], p0);
                if (!no_graphs) return run_decode_graph(toks[0], p0, p0 >= hp.idx_top_k ? 3 : 0);
            }
        }
        struct prof_t {
            std::vector<std::pair<int, hipEvent_t>> evs;
            hipEvent_t e_start = nullptr;
            double t[16] = {};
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
                for (int i = 0; i < 16; ++i) tot += t[i];
                fprintf(stderr,
                    "nc_prof pos=%d total=%.2fms | emb=%.2f hc=%.2f gdp_mv=%.2f gdp_op=%.2f att_mv=%.2f att_op=%.2f "
                    "ar_mix=%.2f router=%.2f lat_dn=%.2f moe_up=%.2f moe_dn=%.2f shexp=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f\n",
                    pos, tot, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12], t[13], t[14], t[15]);
            }
        } P;
        if (do_prof) { if (m == 1) --prof_left; P.init(C[0].dev, C[0].st, true); }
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

        // Factored microbatch helpers (shared by single-chunk and 2-microbatch Ping-Pong SDMA overlap!)
        auto run_mixer_mb = [&](int il, int p0_mb, int off, int len, bool need_head_hc) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * streams_mb  = K.streams  + (size_t) off * 3 * D;
                float * cur_mb      = K.cur      + (size_t) off * D;
                float * shortcut_mb = K.shortcut + (size_t) off * D;
                float * upd_mb      = K.upd      + (size_t) off * D;
                if (need_head_hc) {
                    if (l.hc_moe_read) {
                        k_nc_hc_read2_rmsnorm<<<len, 256, 0, K.st>>>(
                            streams_mb, l.hc_attn_read, l.attn_norm, cur_mb,
                            l.hc_moe_read, l.ffn_pre_exp_norm, shortcut_mb, D, hp.rms_eps, len);
                    } else {
                        k_nc_hc_read_rmsnorm<<<len, 256, 0, K.st>>>(streams_mb, l.hc_attn_read, l.attn_norm, cur_mb, D, hp.rms_eps, len);
                    }
                    if (c == 0) P.mark(1);
                }

                if (l.is_recr) {
                    const int conv_c = h_ssm_loc * (128 + 3 * 128 + 3 * 64);
                    const bool has_qkv_lora = (bool) l.lora_wq || (bool) l.lora_wk || (bool) l.lora_wv;
                    if (!has_qkv_lora && len >= 128 && l.w_qkvgab_qv && l.n_qkvgab <= 4864 && (D % 128) == 0) {
                        gemm_q8_pf(c, cur_mb, l.w_qkvgab_qv, l.w_qkvgab_qs, (float *) K.c_f16, len, D, l.n_qkvgab, false);
                        if (c == 0) P.mark(2);
                        const int tot_ch = conv_c + h_ssm_loc * 64 + h_ssm_loc + 3 * h_ssm_loc;
                        k_nc_gdp_conv1d_pf_f16<float><<<dim3((tot_ch + 255) / 256, len), 256, 0, K.st>>>(
                            (const float *) K.c_f16, l.n_qkvgab, l.ssm_conv1d, K.conv_hist[il], l.ssm_dt_b, l.ssm_a,
                            K.conv_out, K.g_buf, K.ssm_g, K.ssm_b, h_ssm_loc, hp.ssm_decay_min, len);
                        k_nc_gdp_conv_commit_f16<float><<<(conv_c + 255) / 256, 256, 0, K.st>>>(
                            (const float *) K.c_f16, l.n_qkvgab, K.conv_hist[il], conv_c, len);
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
                    const bool use_wo_q8 = (len >= 128 && l.wo_qv && (l.wo.K % 128) == 0);
                    bool wo_preq = false;
                    if (len >= 32) {
                        const int n_ch = (len + NC_WY_C - 1) / NC_WY_C;
                        k_nc_gdp_wy_prep16<<<dim3(h_ssm_loc, n_ch), 512, 0, K.st>>>(
                            K.conv_out, K.ssm_g, K.ssm_b, K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec, h_ssm_loc, len);
                        k_nc_gdp_wy_scan16<<<h_ssm_loc * 8, 512, 0, K.st>>>(
                            K.wy_WQT, K.wy_Kt, K.wy_U, K.wy_M, K.wy_ec, K.ssm_st[il], K.attn_out, h_ssm_loc, len);
                        if (use_wo_q8) {
                            const int Mp = (len + PF_MT - 1) & ~(PF_MT - 1);
                            k_nc_gdp_out_norm_pf_q8<<<dim3(h_ssm_loc, len), 64, 0, K.st>>>(
                                K.attn_out, K.g_buf, l.ssm_norm, h_ssm_loc, hp.rms_eps, len, K.pf_Ag, K.pf_sag, Mp);
                            wo_preq = true;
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
                    if (use_wo_q8)
                        gemm_q8_pf(c, K.attn_out, l.wo_qv, l.wo_qs, upd_mb, len, l.wo.K, D, wo_preq);
                    else
                        gemm(c, K.attn_out, l.wo, upd_mb, len);
                    if (l.lora_wo) l.lora_wo.apply_f32(K.attn_out, upd_mb, K.lora_h, len, K.st);
                    if (c == 0) P.mark(2);
                } else {
                    const bool need_sparse = (p0_mb + len > hp.idx_top_k);
                    const bool shard_dsa = (need_sparse && p0_mb + len > 65536 && TP == 4 && qz_link == QZ_LINK_P2P && len >= 64 && K.rb != nullptr);
                    const float idx_scale = 1.0f / std::sqrt((float) (hp.idx_n_head * hp.idx_head_dim));
                    if (len >= 16 && K.rb && l.w_att_qkv && l.n_att_qkv <= 4864) {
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
                    const int dsa_r_beg = shard_dsa ? (len * c) / TP : 0;
                    const int dsa_r_end = shard_dsa ? (len * (c + 1)) / TP : len;
                    const int dsa_r_len = dsa_r_end - dsa_r_beg;
                    if (need_sparse && dsa_r_len > 0) {
                        k_nc_layernorm<<<dsa_r_len, 256, 0, K.st>>>(
                            cur_mb + (size_t) dsa_r_beg * D, l.idx_q_norm, l.idx_q_norm_b, K.idx_tmp, D, hp.ln_eps, dsa_r_len);
                        if (dsa_r_len >= 128 && l.idx_q_b_qv && (D % 128) == 0 && (l.idx_q_b.N % 64) == 0)
                            gemm_q8_pf(c, K.idx_tmp, l.idx_q_b_qv, l.idx_q_b_qs, K.idx_q, dsa_r_len, D, l.idx_q_b.N, false);
                        else
                            gemm(c, K.idx_tmp, l.idx_q_b, K.idx_q, dsa_r_len);
                    }
                    k_nc_layernorm<<<len, 256, 0, K.st>>>(K.idx_k, l.idx_k_norm, l.idx_k_norm_b, K.idx_k, hp.idx_head_dim, hp.ln_eps, len);
                    if (c == 0) P.mark(4);
                    k_nc_kv_store<<<len, 256, 0, K.st>>>(K.k_buf, K.v_buf, K.idx_k, K.kc[il], K.vc[il], K.ikc[il], p0_mb, nullptr, hp.head_dim, hp.idx_head_dim, len, K.ikc_q8[il], K.ikc_qs[il], K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                    if (need_sparse && dsa_r_len > 0) {
                        if (K.rb) {
                            const int n_iq = dsa_r_len * hp.idx_n_head * hp.idx_head_dim;
                            k_nc_f32_to_f16<<<((n_iq >> 2) + 255) / 256, 256, 0, K.st>>>(K.idx_q, (__half *) K.a_bf16, n_iq);
                            const __half * iq_f16 = (const __half *) K.a_bf16;
                            const size_t dsa_cap = std::max<size_t>((size_t) 4 * capacity,
                                                                    std::min<size_t>((size_t) 768 * capacity, 134217728ULL));
                            const size_t ldc_max = (size_t) (((p0_mb + dsa_r_end) + 63) & ~63);
                            const int B_Q = std::max(1, std::min(256, (int) (dsa_cap / (3ULL * ldc_max))));
                            float * scores_strip = K.dsa_scores;
                            __half * dots_f16 = (__half *) (K.dsa_scores + (size_t) B_Q * ldc_max);
                            const float alpha = 1.0f, beta = 0.0f;
                            for (int r0 = 0; r0 < dsa_r_len; r0 += B_Q) {
                                const int nb = std::min(B_Q, dsa_r_len - r0);
                                const int g_r0 = dsa_r_beg + r0;
                                const int n_vis_b = p0_mb + g_r0 + nb;
                                if (n_vis_b <= hp.idx_top_k) continue;
                                const int ldc = (n_vis_b + 63) & ~63;
                                rocblas_gemm_ex(K.rb, rocblas_operation_transpose, rocblas_operation_none,
                                                n_vis_b, nb * hp.idx_n_head, hp.idx_head_dim, &alpha,
                                                K.ikc[il], rocblas_datatype_f16_r, hp.idx_head_dim,
                                                iq_f16 + (size_t) r0 * hp.idx_n_head * hp.idx_head_dim, rocblas_datatype_f16_r, hp.idx_head_dim,
                                                &beta,
                                                dots_f16, rocblas_datatype_f16_r, ldc,
                                                dots_f16, rocblas_datatype_f16_r, ldc,
                                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                                k_nc_dsa_reduce4<<<dim3(((n_vis_b + 3) / 4 + 255) / 256, nb), 256, 0, K.st>>>(
                                    dots_f16, K.idx_w + (size_t) g_r0 * hp.idx_n_head, scores_strip, p0_mb + g_r0, n_vis_b, ldc, nb);
                                k_nc_dsa_topk<<<nb, 512, 0, K.st>>>(
                                    scores_strip, K.dsa_sel + (size_t) g_r0 * hp.idx_top_k, p0_mb + g_r0, ldc, hp.idx_top_k, nb);
                            }
                        } else {
                            const int n_vis = p0_mb + len;
                            k_nc_dsa_score_pf16<<<dim3((n_vis + 3) / 4, (len + 15) / 16), 256, 0, K.st>>>(
                                K.idx_q, K.idx_w, K.ikc[il], K.dsa_scores, p0_mb, capacity, len);
                            k_nc_dsa_topk<<<len, 512, 0, K.st>>>(
                                K.dsa_scores, K.dsa_sel, p0_mb, capacity, hp.idx_top_k, len);
                        }
                    }
                    if (!shard_dsa) {
                        if (h_att_loc == 4 && !need_sparse) {
                            k_nc_mqa_attn_dense4_q8<<<(len + 3) / 4, 256, 0, K.st>>>(
                                K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.attn_out, p0_mb, len);
                        } else if (h_att_loc == 4) {
                            k_nc_mqa_attn_sparse4<<<len, 256, 0, K.st>>>(
                                K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, p0_mb, hp.idx_top_k, len);
                        } else {
                            k_nc_mqa_attn<<<dim3(h_att_loc, len), 64, 0, K.st>>>(
                                K.q_buf, K.kc[il], K.vc[il], need_sparse ? K.dsa_sel : nullptr, K.attn_out, p0_mb, nullptr, h_att_loc, hp.idx_top_k, len,
                                K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                        }
                        if (c == 0) P.mark(5);
                        if (len >= 128 && l.wo_qv && (l.wo.K % 128) == 0)
                            gemm_q8_pf(c, K.attn_out, l.wo_qv, l.wo_qs, upd_mb, len, l.wo.K, D, false);
                        else
                            gemm(c, K.attn_out, l.wo, upd_mb, len);
                        if (l.lora_wo) l.lora_wo.apply_f32(K.attn_out, upd_mb, K.lora_h, len, K.st);
                        if (c == 0) P.mark(4);
                    }
                }
            }
            // TP4 data-parallel DSA All-Gather + MQA + Wo (only at >64k ctx where DSA compute >> P2P All-Gather)
            if (!C[0].ly[il].is_recr && p0_mb + len > 65536 && p0_mb + len > hp.idx_top_k && TP == 4 && qz_link == QZ_LINK_P2P && len >= 64 && C[0].rb != nullptr) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    NC_CHECK(hipEventRecord(C[c].ev_dsa_done, C[c].st));
                }
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    for (int s = 0; s < TP; ++s) {
                        if (s == c) continue;
                        const int s_beg = (len * s) / TP;
                        const int s_len = (len * (s + 1)) / TP - s_beg;
                        NC_CHECK(hipStreamWaitEvent(C[c].st, C[s].ev_dsa_done, 0));
                        NC_CHECK(hipMemcpyPeerAsync(
                            C[c].dsa_sel + (size_t) s_beg * hp.idx_top_k, C[c].dev,
                            C[s].dsa_sel + (size_t) s_beg * hp.idx_top_k, C[s].dev,
                            (size_t) s_len * hp.idx_top_k * sizeof(int32_t), C[c].st));
                    }
                    NC_CHECK(hipEventRecord(C[c].ev_dsa_ag, C[c].st));
                }
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    float * upd_mb = K.upd + (size_t) off * D;
                    for (int s = 0; s < TP; ++s) {
                        if (s == c) continue;
                        NC_CHECK(hipStreamWaitEvent(K.st, C[s].ev_dsa_ag, 0));
                    }
                    if (h_att_loc == 4) {
                        k_nc_mqa_attn_sparse4<<<len, 256, 0, K.st>>>(
                            K.q_buf, K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il], K.dsa_sel, K.attn_out, p0_mb, hp.idx_top_k, len);
                    } else {
                        k_nc_mqa_attn<<<dim3(h_att_loc, len), 64, 0, K.st>>>(
                            K.q_buf, K.kc[il], K.vc[il], K.dsa_sel, K.attn_out, p0_mb, nullptr, h_att_loc, hp.idx_top_k, len,
                            K.kc_q8[il], K.kc_qs[il], K.vc_q8[il], K.vc_qs[il]);
                    }
                    if (c == 0) P.mark(5);
                    if (len >= 128 && l.wo_qv && (l.wo.K % 128) == 0)
                        gemm_q8_pf(c, K.attn_out, l.wo_qv, l.wo_qs, upd_mb, len, l.wo.K, D, false);
                    else
                        gemm(c, K.attn_out, l.wo, upd_mb, len);
                    if (l.lora_wo) l.lora_wo.apply_f32(K.attn_out, upd_mb, K.lora_h, len, K.st);
                    if (c == 0) P.mark(4);
                }
            }
        };

        auto run_hc_after_mix = [&](int il, int off, int len) {
            const bool has_ffn_cur = C[0].ly[il].has_ffn;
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
                        l.hc_ffn_read, l.ffn_norm, cur_mb,
                        nullptr, nullptr, nullptr, D, hp.rms_eps, len);
                } else {
                    k_nc_hc_write<<<len, 256, 0, K.st>>>(streams_mb, l.hc_attn_mix, l.hc_attn_write, upd_mb, D, len);
                }
            }
            P.mark(1);
        };

        auto run_moe_routed = [&](int il, int off, int len) -> bool {
            const size_t lat_q_off = (size_t) M_MAX * hp.moe_latent;
            const size_t lat_s_off = lat_q_off >> 5;
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * shortcut_mb = K.shortcut + (size_t) off * D;
                if (!l.lora_lat_dn && len >= 128 && l.w_rtr_lat_qv && (D % 128) == 0 && (l.n_rtr_lat % 64) == 0) {
                    gemm_q8_pf(c, shortcut_mb, l.w_rtr_lat_qv, l.w_rtr_lat_qs, (float *) K.c_f16, len, D, l.n_rtr_lat, false);
                    k_nc_rtr_lat_unpack_f32_q8<<<len, 256, 0, K.st>>>(
                        (const float *) K.c_f16, hp.n_expert, hp.moe_latent, K.router_lg, K.aq, K.as, len);
                    if (c == 0) P.mark(8);
                    k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                         hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                         hp.expert_norm, hp.router_bias_on_logits, len);
                    if (c == 0) P.mark(7);
                } else if (len >= 128 && l.rtr_qv && l.lat_dn_qv && (D % 128) == 0) {
                    gemm_q8_pf(c, shortcut_mb, l.rtr_qv, l.rtr_qs, K.router_lg, len, D, hp.n_expert, false);
                    gemm_q8_pf(c, shortcut_mb, l.lat_dn_qv, l.lat_dn_qs, K.latent, len, D, hp.moe_latent, true);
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
                    k_nc_rtr_lat_unpack_q8<<<len, 256, 0, K.st>>>(
                        K.c_f16, hp.n_expert, hp.moe_latent, K.router_lg, K.aq, K.as, len);
                    if (c == 0) P.mark(8);
                    k_nc_router_topk<<<len, 64, 0, K.st>>>(K.router_lg, l.ffn_exp_probs_b, K.exp_ids, K.exp_wts,
                                                         hp.n_expert, hp.n_expert_used, hp.expert_scale,
                                                         hp.expert_norm, hp.router_bias_on_logits, len);
                    if (c == 0) P.mark(7);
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
                    gemm(c, shortcut_mb, l.ffn_latent_down, K.latent, len, 1.0f, true);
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
                    k_nc_moe_up_tiled32_mxfp4_q8<<<dim3(fl / 64, max_tiles), 128, 0, K.st>>>(
                        K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.aq + lat_q_off, K.as + lat_s_off,
                        hp.n_expert, hp.moe_latent, fl, hp.n_expert_used);
                    if (c == 0) P.mark(9);
                    k_nc_moe_down_tiled32_mxfp4<<<dim3(hp.moe_latent / 64, max_tiles), 128, 0, K.st>>>(
                        K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                        K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.grp_wt, (__half *) K.moe_mid,
                        hp.n_expert, fl, hp.moe_latent, hp.n_expert_used);
                    k_nc_moe_slot_reduce<<<dim3(((hp.moe_latent >> 2) + 255) / 256, len), 256, 0, K.st>>>(
                        (const __half *) K.moe_mid, K.routed, hp.moe_latent, hp.n_expert_used, len);
                } else if (len >= 16 && hp.n_expert <= 512 && (fl % 64) == 0 && (hp.moe_latent % 64) == 0) {
                    const int max_tiles = (len * hp.n_expert_used) / 16 + hp.n_expert;
                    k_nc_moe_group_sort<16><<<1, 512, 0, K.st>>>(
                        K.exp_ids, K.exp_wts, K.exp_off, K.grp_tok, K.grp_ek, K.grp_wt, K.moe_tiles,
                        hp.n_expert, hp.n_expert_used, len);
                    k_nc_moe_up_tiled_mxfp4_q8<<<dim3(fl / 64, max_tiles), 64, 0, K.st>>>(
                        K.aq, K.as, (const uint8_t *) l.ffn_up_exps.v, (const uint8_t *) l.ffn_up_exps.s,
                        K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.aq + lat_q_off, K.as + lat_s_off,
                        hp.n_expert, hp.moe_latent, fl, hp.n_expert_used);
                    if (c == 0) P.mark(9);
                    k_nc_moe_down_tiled_mxfp4<<<dim3(hp.moe_latent / 64, max_tiles), 64, 0, K.st>>>(
                        K.aq + lat_q_off, K.as + lat_s_off, (const uint8_t *) l.ffn_down_exps.v, (const uint8_t *) l.ffn_down_exps.s,
                        K.exp_off, K.moe_tiles, K.grp_tok, K.grp_ek, K.grp_wt, (__half *) K.moe_mid,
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
                if constexpr (TP == 4) {
                    if (qz_link == QZ_LINK_P2P && len >= 16) {
                        NC_CHECK(hipEventRecord(K.ev_r_ready, K.st));
                    }
                }
            }
            const bool ovl_ar_r = (TP == 4 && qz_link == QZ_LINK_P2P && len >= 16);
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

        auto run_moe_shexp_latup = [&](int il, int off, int len, int routed_off, int ar_mode) {
            // ar_mode: 1 = wait ev_r_done, 0 = sync all_reduce(len), -1 = already reduced
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * cur_mb = K.cur + (size_t) off * D;
                float * upd_mb = K.upd + (size_t) off * D;
                const int fl = hp.n_ff_exp[il] / TP;
                if (!l.lora_sh_up && !l.lora_sh_dn && len >= 128 && l.sh_up_qv && l.sh_dn_qv && (D % 128) == 0 && (fl % 128) == 0) {
                    const int Mp = (len + PF_MT - 1) & ~(PF_MT - 1);
                    int8_t * mid_q = (int8_t *) K.ffn_mid;
                    float * mid_s = (float *) (mid_q + (((size_t) Mp * fl + 255) & ~255ULL));
                    gemm_q8_pf_relu_q8(c, cur_mb, l.sh_up_qv, l.sh_up_qs, mid_q, mid_s, len, D, fl, false);
                    gemm_q8_pf(c, nullptr, l.sh_dn_qv, l.sh_dn_qs, upd_mb, len, fl, D, true, mid_q, mid_s);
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
                if (!l.lora_lat_up && len >= 16 && K.rb && l.ffn_latent_up.type == GGML_TYPE_F16) {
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

        auto run_ffn_mb = [&](int il, int off, int len) {
            if (!C[0].ly[il].is_moe) {
                for (int c = 0; c < TP; ++c) {
                    on(c);
                    auto & K = C[c];
                    const auto & l = K.ly[il];
                    float * cur_mb = K.cur + (size_t) off * D;
                    float * upd_mb = K.upd + (size_t) off * D;
                    if (!l.lora_ffn_up && !l.lora_ffn_dn && len >= 128 && l.ffn_up_qv && l.ffn_dn_qv && (D % 128) == 0 && (l.ffn_up.N % 128) == 0) {
                        const int Mp = (len + PF_MT - 1) & ~(PF_MT - 1);
                        int8_t * mid_q = (int8_t *) K.ffn_mid;
                        float * mid_s = (float *) (mid_q + (((size_t) Mp * l.ffn_up.N + 255) & ~255ULL));
                        gemm_q8_pf_relu_q8(c, cur_mb, l.ffn_up_qv, l.ffn_up_qs, mid_q, mid_s, len, D, l.ffn_up.N, false);
                        gemm_q8_pf(c, nullptr, l.ffn_dn_qv, l.ffn_dn_qs, upd_mb, len, l.ffn_down.K, D, true, mid_q, mid_s);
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
                const bool ovl_ar_r = run_moe_routed(il, off, len);
                run_moe_shexp_latup(il, off, len, 0, ovl_ar_r ? 1 : 0);
            }
        };

        auto run_hc_after_ffn = [&](int il, int off, int len) {
            for (int c = 0; c < TP; ++c) {
                on(c);
                auto & K = C[c];
                const auto & l = K.ly[il];
                float * streams_mb  = K.streams  + (size_t) off * 3 * D;
                float * cur_mb      = K.cur      + (size_t) off * D;
                float * shortcut_mb = K.shortcut + (size_t) off * D;
                float * upd_mb      = K.upd      + (size_t) off * D;
                if (il + 1 < hp.n_layer) {
                    const auto & ln = K.ly[il + 1];
                    k_nc_hc_write_read_rmsnorm<<<len, 256, 0, K.st>>>(
                        streams_mb, l.hc_ffn_mix, l.hc_ffn_write, upd_mb,
                        ln.hc_attn_read, ln.attn_norm, cur_mb,
                        ln.hc_moe_read, ln.ffn_pre_exp_norm, shortcut_mb, D, hp.rms_eps, len);
                } else {
                    k_nc_hc_write<<<len, 256, 0, K.st>>>(streams_mb, l.hc_ffn_mix, l.hc_ffn_write, upd_mb, D, len);
                }
            }
            P.mark(1);
        };

        const bool use_pingpong = (TP == 4 && qz_link == QZ_LINK_P2P && m >= 1536);
        if (use_pingpong) {
            const int m0 = (m / 2) & ~15;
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
                for (int b = 0; b < 2; ++b) {
                    if (pend_ffn[b]) {
                        wait_ar_mb(b, 14);
                        run_hc_after_ffn(pend_il[b], mb_off[b], mb_len[b]);
                        pend_ffn[b] = false;
                    }
                    run_mixer_mb(il, p0 + mb_off[b], mb_off[b], mb_len[b], need_head_hc);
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
                    if (want_logits) {
                        run_hc_after_mix(il, m - 1, 1);
                        if (has_ffn_cur) {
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
                    }
                    continue;
                }
                if (C[0].ly[il].is_moe) {
                    // Parallel-shortcut: K.shortcut[0..m-1] is already ready before the mixer!
                    // Run routed MoE across all m tokens at once (~80 tok/expert instead of 40 -> 2x fewer MXFP4 weight reads!)
                    // while both mixer ARs finish on st_ar in parallel.
                    const bool ovl_ar_r = run_moe_routed(il, 0, m);
                    for (int b = 0; b < 2; ++b) {
                        wait_ar_mb(b, 6);
                        run_hc_after_mix(il, mb_off[b], mb_len[b]);
                        run_moe_shexp_latup(il, mb_off[b], mb_len[b], mb_off[b], (b == 0) ? (ovl_ar_r ? 1 : 0) : -1);
                        enqueue_ar_mb(b);
                        pend_ffn[b] = true;
                        pend_il[b]  = il;
                    }
                } else {
                    for (int b = 0; b < 2; ++b) {
                        wait_ar_mb(b, 6);
                        run_hc_after_mix(il, mb_off[b], mb_len[b]);
                        run_ffn_mb(il, mb_off[b], mb_len[b]);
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
            for (int il = 0; il < hp.n_layer; ++il) {
                const bool need_head_hc = (il == 0 || !C[0].ly[il - 1].has_ffn);
                run_mixer_mb(il, p0, 0, m, need_head_hc);
                all_reduce(upd_ptrs, peer_ptrs, m * D);
                P.mark(6);
                if (il == hp.n_layer - 1 && !need_mtp) {
                    if (want_logits) {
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
                    }
                    continue;
                }
                run_hc_after_mix(il, 0, m);
                if (!C[0].ly[il].has_ffn) continue;
                run_ffn_mb(il, 0, m);
                all_reduce(upd_ptrs, peer_ptrs, m * D);
                P.mark(14);
                run_hc_after_ffn(il, 0, m);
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
            gemm(c, K.cur, K.output, K.logits, 1);
            const int valid = std::min(nvl, std::max(0, hp.n_vocab - c * nvl));
            k_nc_argmax<<<1, 256, 0, K.st>>>(K.logits, valid, c * nvl, K.argmax_v, K.argmax_i);
            NC_CHECK(hipMemcpyAsync(K.argmax_vh, K.argmax_v, sizeof(float), hipMemcpyDeviceToHost, K.st));
            NC_CHECK(hipMemcpyAsync(K.argmax_ih, K.argmax_i, sizeof(int32_t), hipMemcpyDeviceToHost, K.st));
        }
        P.mark(15);
        P.dump(p0);
        int win = 0;
        for (int c = 0; c < TP; ++c) {
            on(c);
            NC_CHECK(hipStreamSynchronize(C[c].st));
            if (c > 0 && (C[c].argmax_vh[0] > C[win].argmax_vh[0] ||
                          (C[c].argmax_vh[0] == C[win].argmax_vh[0] && C[c].argmax_ih[0] < C[win].argmax_ih[0])))
                win = c;
        }
        static bool cy_prof_dumped = false;
        if (!cy_prof_dumped && p0 == 45 && getenv("QZ_NC_PROF")) {
            cy_prof_dumped = true;
            uint64_t cy[16] = {};
            on(0);
            NC_CHECK(hipMemcpy(cy, C[0].prof_cy_d, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost));
            uint64_t tot = 0; for (int i = 0; i < 14; ++i) tot += cy[i];
            if (tot > 0) {
                // Convert clock64 ticks to percentage & approx ms (MI50 sclk ~1.725 GHz -> 1.725e6 ticks/ms)
                const double div = 1.725e6;
                fprintf(stderr,
                    "nc_cy_prof pos=45 tot=%.2fms | hc=%.2f gdp_mv=%.2f gdp_op=%.2f gdp_wo=%.2f att=%.2f ar_mix=%.2f "
                    "moe_p1=%.2f moe_p2=%.2f moe_up=%.2f moe_p3=%.2f ar_r=%.2f lat_up=%.2f ar_ffn=%.2f head=%.2f\n",
                    tot/div, cy[0]/div, cy[1]/div, cy[2]/div, cy[3]/div, cy[4]/div, cy[5]/div,
                    cy[6]/div, cy[7]/div, cy[8]/div, cy[9]/div, cy[10]/div, cy[11]/div, cy[12]/div, cy[13]/div);
            }
        }
        return C[win].argmax_ih[0];
    }
};

} // namespace nc
