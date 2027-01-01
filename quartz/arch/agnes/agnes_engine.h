#pragma once

#include "agnes_hparams.h"
#include "agnes_kernels.h"
#include "agnes_prefill.h"
#include "agnes_ple.h"
#include "core/cards.h"
#include "core/devices.h"
#include "core/env.h"
#include "core/sampler.h"
#include "core/spec_accept.h"
#include "kernels/topk.h"
#include "gguf.h"
#include "loader.h"
#include "preflight.h"
#include "agnes_mtp.h"
#include "agnes_verify.h"
#include "agnes_decode_graph.h"
#include "agnes_decode_opt.h"
#include "agnes_verify_graph.h"
#include "agnes_dflash2.h"
#include <thread>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <string>
#include <vector>

namespace agnes {

struct q8_w {
    const int8_t * v = nullptr;
    const __half * s = nullptr;
};

struct mxfp4_w {
    const uint8_t * v = nullptr;
    const uint8_t * s = nullptr;
};

struct hc_weights {
    const float * norm = nullptr;
    q8_w down;
    q8_w up;
    const float * inject = nullptr;
};

struct ple_weights {
    q8_w key_proj;
    q8_w value_proj;
    const float * norm_key = nullptr;
    const float * norm_query = nullptr;
    const float * norm_conv = nullptr;
    const float * conv_w = nullptr;
};

struct layer_weights {
    bool is_global = false;
    hc_weights attn_hc;
    hc_weights mlp_hc;

    // Linear attention (Gated DeltaNet)
    q8_w in_proj_qkv;
    q8_w in_proj_z;
    q8_w in_proj_a;
    q8_w in_proj_b;
    q8_w out_proj;
    const float * conv_w = nullptr;
    const float * A_log = nullptr;
    const float * dt_bias = nullptr;
    const float * lin_norm = nullptr;

    // Global attention (QSA Sparse-DSA)
    q8_w q_proj;
    q8_w k_proj;
    q8_w v_proj;
    q8_w o_proj;
    const float * q_norm = nullptr;
    const float * k_norm = nullptr;
    q8_w idx_qk_proj;
    const float * idx_q_norm = nullptr;
    const float * idx_k_norm = nullptr;

    // MoE + Shared Expert
    q8_w router;
    mxfp4_w exp_gate_up;
    mxfp4_w exp_down;
    q8_w sh_gate;
    q8_w sh_up;
    q8_w sh_down;
    const float * sh_gate_vec = nullptr;
};

struct card_state {
    int card = 0;
    int dev = 0;
    hipStream_t st = nullptr;
    hipStream_t aux = nullptr;
    hipStream_t xst = nullptr;
    hipStream_t xst2 = nullptr;
    qz_loader loader;

    q8_w embed;
    q8_w lm_head;
    hc_weights final_hc;
    ple_weights ple;
    layer_weights layers[NL];

    float * inv_freq_d = nullptr;

    // Recurrent states
    float * delta_conv[N_DELTA] = {};
    float * delta_S[N_DELTA] = {};
    float * ple_conv_state = nullptr;

    // Multi-checkpoint VRAM prefix cache (12 x 34.7 MB = 416 MB/card; ~0.05 ms restore!)
    static constexpr int MAX_PREFIX_CPS = 12;
    float * cp_delta_conv[MAX_PREFIX_CPS] = {};
    float * cp_delta_S[MAX_PREFIX_CPS] = {};
    float * cp_ple_conv[MAX_PREFIX_CPS] = {};

    // KV caches (14 global layers, local NKV=1 VRAM Hot-Ring + optional Adaptive DHiSparse Host Pinned Pages)
    __half * k_cache[N_GLOBAL] = {};
    __half * v_cache[N_GLOBAL] = {};
    __half * idx_k_cache[N_GLOBAL] = {};
    __half * idx_blk_cache[N_GLOBAL] = {};
    __half ** host_k_ptrs_d[N_GLOBAL] = {};
    __half ** host_v_ptrs_d[N_GLOBAL] = {};

    // Scratch buffers (MAX_CHUNK = 4096 -> 2x 2048 microbatches -> 40 tok/expert BN=64 MoE!)
    static constexpr int MAX_CHUNK = 4096;
    static constexpr int AR_MAX_BLKS = 32;
    static constexpr int PF_AR_BLKS = 64;

    int32_t * ids_d = nullptr;

    float * h_d = nullptr;
    float * h_norm_d = nullptr;
    float * hc_lr_d = nullptr;
    float * x_d = nullptr;
    float * inj_part_d = nullptr;
    float * inj_part2_d = nullptr;
    int8_t * qx_v = nullptr;
    float  * qx_s = nullptr;
    int8_t * hc_lr_qv = nullptr;
    float  * hc_lr_qs = nullptr;
    int8_t * sh_qv = nullptr;
    float  * sh_qs = nullptr;
    int32_t * winner_h = nullptr;

    // Dedicated private scratch for K.aux stream + 2-Microbatch Hardware SDMA buffers & events
    float   * aux_h_norm_d = nullptr;
    int8_t  * aux_qx_v = nullptr;
    float   * aux_qx_s = nullptr;
    int8_t  * aux_lr_qv = nullptr;
    float   * aux_lr_qs = nullptr;
    float   * aux_x_d = nullptr;
    int8_t  * aux_x_qv = nullptr;
    float   * aux_x_qs = nullptr;
    float   * aux_router_d = nullptr;
    int32_t * aux_top_ids_d = nullptr;
    float   * aux_top_w_d = nullptr;
    float   * aux_sh_gate_s_d = nullptr;

    uint8_t * mb_ag_d[2] = {};
    float   * mb_rs1_own_d[2] = {};
    float   * mb_rs1_peer_d[2] = {};
    __half  * mb_rs1_send_h[2] = {};
    float   * mb_rs2_own_d[2][2] = {};
    float   * mb_rs2_send_d[2][2] = {};
    float   * mb_rs2_peer_d[2][2] = {};

    hipEvent_t ev_sync = nullptr;
    hipEvent_t ev_ple_h2d[2] = {};
    hipEvent_t ev_mb_ag_rdy[2] = {}, ev_mb_ag_h1[2] = {}, ev_mb_ag_h2[2] = {}, ev_mb_ag_done[2] = {}, ev_mb_ag_free[2] = {};
    hipEvent_t ev_mb_rs1_rdy[2] = {}, ev_mb_rs1_done[2] = {}, ev_mb_rs1_free[2] = {};
    hipEvent_t ev_mb_rs2_rdy[2][2] = {}, ev_mb_rs2_done[2][2] = {}, ev_mb_rs2_free[2][2] = {};

    // PLE scratch (double-buffered host pinned on card 0 for async CPU/GPU chunk overlap + dedicated decode buf!)
    float * ple_emb_h = nullptr;
    float * ple_emb_h2 = nullptr;
    float * ple_dec_h = nullptr;
    float * ple_emb_d = nullptr;
    float * ple_key_d = nullptr;
    float * ple_val_d = nullptr;
    float * ple_gv_d  = nullptr;
    float * ple_gvn_d = nullptr;

    // Attention & GDN prefill scratch
    float * qkv_d = nullptr;
    float * z_d = nullptr;
    float * a_d = nullptr;
    float * b_d = nullptr;
    float * gdn_qn_d = nullptr;
    float * gdn_kn_d = nullptr;
    float * gdn_vc_d = nullptr;
    float * gdn_bt_d = nullptr;
    float * gdn_dc_d = nullptr;
    float * attn_out_d = nullptr;
    float * k_tmp_d = nullptr;
    float * v_tmp_d = nullptr;
    float * idx_qk_d = nullptr;
    float * iq_d = nullptr;
    float * q_tmp_d = nullptr;
    float * gate_tmp_d = nullptr;
    float * blk_scores_d = nullptr;
    int32_t * sel_blks_d = nullptr;
    float * attn_part_o = nullptr;
    float * attn_part_m = nullptr;
    float * attn_part_l = nullptr;

    // MoE + Expert-Grouped GEMM scratch
    float * router_d = nullptr;
    int32_t * top_ids_d = nullptr;
    float * top_w_d = nullptr;
    int32_t * moe_exp_off_d = nullptr;
    int32_t * moe_grp_tok_d = nullptr;
    int32_t * moe_inv_pos_d = nullptr;
    int4    * moe_tiles_d   = nullptr;
    float   * moe_slot_out_d = nullptr;
    float * moe_act_d = nullptr;
    int8_t * moe_act_qv = nullptr;
    float  * moe_act_qs = nullptr;
    float * sh_g_d = nullptr;
    float * sh_u_d = nullptr;
    float * sh_out_d = nullptr;
    float * sh_gate_s_d = nullptr;
    float * y_d = nullptr;

    // Logits & argmax
    float * logits_d = nullptr;
    float * best_val_d = nullptr;
    int32_t * best_id_d = nullptr;
    float * blk_best_v = nullptr;
    int32_t * blk_best_i = nullptr;

    // 2-Hop P2P AllReduce mailboxes (4-slot ring in xin1/xin2, decoupled pf_xflag1/2)
    float * xin1 = nullptr;
    float * xin2 = nullptr;
    unsigned int * xflag1 = nullptr;
    unsigned int * xflag2 = nullptr;
    unsigned int * pf_xflag1 = nullptr;
    unsigned int * pf_xflag2 = nullptr;
    float * xhm = nullptr;
    unsigned int * xhm_flag = nullptr;

    // Persistent 60-CU Decode Mega-Kernel state
    int ncu = 60;
    qz_barrier_state * bst = nullptr;
    ag_cy_args cy_args_h{};
    ag_cy_args * cy_args_d = nullptr;
    uint64_t * dec_prof_d = nullptr;

    // High-Occupancy HIP-Graph Single-Stream Decode state (< 24 KB VRAM/card!)
    ag_dg_params * dg_params_d = nullptr;
    ag_dg_params * dg_params_h = nullptr;
    int8_t  * dg_qv = nullptr;
    float   * dg_qs = nullptr;
    int32_t * dg_moe_ids = nullptr;
    float   * dg_moe_wts = nullptr;
    float   * dg_lm_bv = nullptr;
    int32_t * dg_lm_bi = nullptr;
    uint64_t * dg_prof_d = nullptr;
    dg_opt::rep_all * dg_rep_d = nullptr;
    float * dg_qkv_part = nullptr;
    unsigned int * dg_ret_ctr = nullptr;
    dg_opt::exch_c3_ptrs dg_c3{};
    hipGraphExec_t dec_graph_dense = nullptr;
    hipGraphExec_t dec_graph_sparse = nullptr;

    // High-Occupancy HIP-Graph Batched Verify state (M = 2, 3; < 96 KB VRAM/card!)
    ag_vg_params * vg_params_d = nullptr;
    ag_vg_params * vg_params_h = nullptr;
    int8_t       * vg_qv = nullptr;
    float        * vg_qs = nullptr;
    int32_t      * vg_moe_ids = nullptr;
    float        * vg_moe_wts = nullptr;
    ag_vg_dedup  * vg_dedup_d = nullptr;
    float        * vg_lm_bv = nullptr;
    int32_t      * vg_lm_bi = nullptr;
    unsigned int * vg_ar_cnt1 = nullptr;
    unsigned int * vg_ar_cnt2 = nullptr;
    hipGraphExec_t ver_graph_l0[VER_M + 1]     = {};
    hipGraphExec_t ver_graph_dense[VER_M + 1]  = {};
    hipGraphExec_t ver_graph_sparse[VER_M + 1] = {};

    // Opt-in EAGLE-3 / MTP Teacher Collector scratch (ONLY allocated when QZ_AGNES_MTP_DUMP is set!)
    __half  * mtp_tap_d[3] = {};
    int32_t * mtp_top64_id_d = nullptr;
    __half  * mtp_top64_val_d = nullptr;

    // Opt-in 0-AllReduce MTP-1 + K=3 Batched Verify & Rollback scratch (ONLY when QZ_AGNES_MTP is set!)
    ag_ver_args ver_args_h{};
    ag_ver_args * ver_args_d = nullptr;
    float   * ver_tap_h_d[3] = {};
    float   * snap_delta_S = nullptr;
    float   * snap_delta_conv = nullptr;
    float   * snap_ple_conv = nullptr;
    float   * rb_gdn_q = nullptr;
    float   * rb_gdn_k = nullptr;
    float   * rb_gdn_v = nullptr;
    float   * rb_gdn_bt = nullptr;
    float   * rb_gdn_dc = nullptr;
    float   * rb_gdn_qkv = nullptr;
    float   * rb_ple_x = nullptr;
    float   * ver_blk_bv = nullptr;
    int32_t * ver_blk_bi = nullptr;
    int32_t * ver_best_id_d = nullptr;
    int32_t * ver_best_id_h = nullptr;
    float   * ver_moe_act_d = nullptr;
    // Multi-Slot (B = 1..4 concurrent requests) per-slot recurrent states + batch logits
    float   * slot_delta_S[MAX_BATCH] = {};
    float   * slot_delta_conv[MAX_BATCH] = {};
    float   * slot_ple_conv[MAX_BATCH] = {};
    float   * batch_logits_d = nullptr;
    float2  * topk_d = nullptr;
};

static inline bool agnes_slice(const char * name, int card, int64_t ne1, qz_slice & s) {
    auto ends_with = [](const char * str, const char * suf) {
        size_t ls = strlen(str), lf = strlen(suf);
        return ls >= lf && strcmp(str + ls - lf, suf) == 0;
    };
    if (strcmp(name, "lm_head.weight") == 0) {
        s.rows.resize(LOCAL_VOCAB);
        for (int i = 0; i < LOCAL_VOCAB; ++i) s.rows[i] = card * LOCAL_VOCAB + i;
        return true;
    }
    if (ends_with(name, ".self_attn.q_proj.weight")) {
        const int nr = LOCAL_NQ * 2 * HD;
        s.rows.resize(nr);
        for (int i = 0; i < nr; ++i) s.rows[i] = card * nr + i;
        return true;
    }
    if (ends_with(name, ".self_attn.o_proj.weight") || ends_with(name, ".linear_attn.out_proj.weight")) {
        const int nb = LOCAL_LIN_V / 32;
        s.cols.resize(nb);
        for (int i = 0; i < nb; ++i) s.cols[i] = card * nb + i;
        return true;
    }
    if (ends_with(name, ".linear_attn.in_proj_qkv.weight") || ends_with(name, ".linear_attn.conv1d.weight")) {
        s.rows.reserve(LOCAL_LIN_QKV);
        for (int i = 0; i < LOCAL_LIN_K; ++i) s.rows.push_back(card * LOCAL_LIN_K + i);
        for (int i = 0; i < LOCAL_LIN_K; ++i) s.rows.push_back(LIN_K_TOT + card * LOCAL_LIN_K + i);
        for (int i = 0; i < LOCAL_LIN_V; ++i) s.rows.push_back(2 * LIN_K_TOT + card * LOCAL_LIN_V + i);
        return true;
    }
    if (ends_with(name, ".linear_attn.in_proj_z.weight")) {
        s.rows.resize(LOCAL_LIN_V);
        for (int i = 0; i < LOCAL_LIN_V; ++i) s.rows[i] = card * LOCAL_LIN_V + i;
        return true;
    }
    if (ends_with(name, ".linear_attn.in_proj_a.weight") ||
        ends_with(name, ".linear_attn.in_proj_b.weight")) {
        s.rows.resize(LOCAL_LIN_NV);
        for (int i = 0; i < LOCAL_LIN_NV; ++i) s.rows[i] = card * LOCAL_LIN_NV + i;
        return true;
    }
    if (ends_with(name, ".mlp.shared_expert.gate_proj.weight") ||
        ends_with(name, ".mlp.shared_expert.up_proj.weight")) {
        s.rows.resize(LOCAL_SH_INTER);
        for (int i = 0; i < LOCAL_SH_INTER; ++i) s.rows[i] = card * LOCAL_SH_INTER + i;
        return true;
    }
    if (ends_with(name, ".mlp.shared_expert.down_proj.weight") ||
        ends_with(name, ".mlp.experts.down_proj")) {
        const int nb = LOCAL_MOE_INTER / 32;
        s.cols.resize(nb);
        for (int i = 0; i < nb; ++i) s.cols[i] = card * nb + i;
        return true;
    }
    if (ends_with(name, ".mlp.experts.gate_up_proj")) {
        s.rows.reserve(size_t(N_EXP) * 2 * LOCAL_MOE_INTER);
        for (int e = 0; e < N_EXP; ++e) {
            const int base = e * (2 * MOE_INTER);
            for (int i = 0; i < LOCAL_MOE_INTER; ++i) s.rows.push_back(base + card * LOCAL_MOE_INTER + i);
            for (int i = 0; i < LOCAL_MOE_INTER; ++i) s.rows.push_back(base + MOE_INTER + card * LOCAL_MOE_INTER + i);
        }
        return true;
    }
    return false;
}

struct agnes_engine {
    hparams hp;
    card_state C[TP];
    ple_mmap_store ple_store;
    unsigned int ar_seq = 1;
    unsigned int pf_seq = 1;
    unsigned int hm_seq = 1;
    uint32_t     sb_gen = 0;
    int cur_pos = 0;
    int pooled_blks = 0;
    bool loaded = false;
    bool prefix_cache_enabled = true;
    std::string mtp_dump_path;
    FILE * mtp_dump_fp = nullptr;
    ag_mtp_engine mtp;
    ag_dflash2_engine df2;

    struct prefix_cp {
        int pos = -1;
        int32_t ple_prev[2] = { 0, 0 };
    };
    prefix_cp cps[card_state::MAX_PREFIX_CPS];
    std::vector<int32_t> cached_tokens;

    // Adaptive DHiSparse 2-Tier KV Hierarchy (131K VRAM Hot-Ring + Lazy On-Demand 64K Host Pinned Pages up to 1M!)
    int kv_vram_cap = KV_VRAM_WIN;
    int kv_vram_mask = KV_VRAM_WIN - 1;
    bool use_dhisparse = false;
    int alloc_kv_pages = 0;
    __half * host_k_pages[NKV][N_GLOBAL][KV_MAX_PAGES] = {};
    __half * host_v_pages[NKV][N_GLOBAL][KV_MAX_PAGES] = {};

    // Multi-Slot (B = 1..4) state: active_batch_slot == -1 -> Solo 1M; 0..3 -> Batch Slot s (250K/slot!)
    int active_batch_slot = -1;
    int32_t slot_ple_prev[MAX_BATCH][2] = {};
    int kv_slot_vram_cap = 0;
    int kv_slot_vram_mask = 0;
    int kv_slot_host_stride = 0;
    int blk_slot_stride = 0;
    int idx_slot_ring_stride = IDX_K_RING / MAX_BATCH;

    int slot_max_ctx() const {
        return std::min(hp.max_ctx / MAX_BATCH, kv_slot_host_stride > 0 ? kv_slot_host_stride : (hp.max_ctx / MAX_BATCH));
    }

    void ensure_kv_pages(int pos_lo, int pos_hi) {
        if (!use_dhisparse || pos_hi <= pos_lo) return;
        const int pg_lo = std::max(0, pos_lo / KV_PAGE_TOKS);
        const int pg_hi = std::min(KV_MAX_PAGES - 1, (pos_hi - 1) / KV_PAGE_TOKS);
        const size_t page_bytes = size_t(KV_PAGE_TOKS) * HD * sizeof(__half); // 32 MiB/layer/head
        bool did_any = false;
        for (int pg = pg_lo; pg <= pg_hi; ++pg) {
            if (host_k_pages[0][0][pg] != nullptr) continue;
            if (!did_any) { (void) hipSetDevice(C[0].dev); did_any = true; }
            for (int kvh = 0; kvh < NKV; ++kvh) {
                for (int gi = 0; gi < N_GLOBAL; ++gi) {
                    if (hipHostMalloc((void **) &host_k_pages[kvh][gi][pg], page_bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess ||
                        hipHostMalloc((void **) &host_v_pages[kvh][gi][pg], page_bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
                        fprintf(stderr, "agnes: DHiSparse hipHostMalloc failed at page %d (%zu MB)\n", pg, page_bytes >> 20);
                        exit(1);
                    }
                }
            }
            for (int c = 0; c < TP; ++c) {
                const int kvh = c >> 1;
                (void) hipSetDevice(C[c].dev);
                for (int gi = 0; gi < N_GLOBAL; ++gi) {
                    __half * dpk = nullptr, * dpv = nullptr;
                    (void) hipHostGetDevicePointer((void **) &dpk, host_k_pages[kvh][gi][pg], 0);
                    (void) hipHostGetDevicePointer((void **) &dpv, host_v_pages[kvh][gi][pg], 0);
                    (void) hipMemcpy(C[c].host_k_ptrs_d[gi] + pg, &dpk, sizeof(__half *), hipMemcpyHostToDevice);
                    (void) hipMemcpy(C[c].host_v_ptrs_d[gi] + pg, &dpv, sizeof(__half *), hipMemcpyHostToDevice);
                }
            }
            ++alloc_kv_pages;
            fprintf(stderr, "agnes_dhisparse: committed page %d (%d/%d active, %.2f GiB pinned)\n",
                    pg, alloc_kv_pages, KV_MAX_PAGES, double(alloc_kv_pages) * 1.75);
        }
    }

    static q8_w get_q8(const qz_loader & L, const std::string & name) {
        const qz_dev_tensor * t = L.get(name.c_str());
        if (!t) { fprintf(stderr, "agnes: missing Q8_0 tensor %s\n", name.c_str()); exit(1); }
        return { (const int8_t *) t->vals, (const __half *) t->scal };
    }
    static mxfp4_w get_mx(const qz_loader & L, const std::string & name) {
        const qz_dev_tensor * t = L.get(name.c_str());
        if (!t) { fprintf(stderr, "agnes: missing MXFP4 tensor %s\n", name.c_str()); exit(1); }
        return { (const uint8_t *) t->vals, (const uint8_t *) t->scal };
    }
    static const float * get_f32(const qz_loader & L, const std::string & name) {
        const qz_dev_tensor * t = L.get(name.c_str());
        if (!t) { fprintf(stderr, "agnes: missing F32 tensor %s\n", name.c_str()); exit(1); }
        return (const float *) t->vals;
    }

    bool load(const char * path, int req_ctx) {
        qz_gguf g;
        if (!g.open(path)) return false;
        if (!hp.load(g, req_ctx)) return false;
        if (qz_link_check()) return false;

        auto read_i64_tensor = [&](const char * name, int64_t * dst, int n) -> bool {
            const int64_t nt = gguf_get_n_tensors(g.ctx);
            int64_t tid = -1;
            for (int64_t i = 0; i < nt; ++i) {
                if (strcmp(gguf_get_tensor_name(g.ctx, i), name) == 0) { tid = i; break; }
            }
            if (tid < 0) return false;
            const uint64_t off = (uint64_t) gguf_get_tensor_abs_offset(g.ctx, tid);
            FILE * f = fopen(path, "rb");
            if (!f) return false;
            fseeko(f, (off_t) off, SEEK_SET);
            const size_t got = fread(dst, sizeof(int64_t), n, f);
            fclose(f);
            return int(got) == n;
        };
        read_i64_tensor("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", ple_store.multipliers, PLE_NGRAM);
        read_i64_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", ple_store.head_vocab_sizes, PLE_HEADS);
        read_i64_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", ple_store.head_offsets, PLE_HEADS);

        std::string ple_path;
        if (const char * ep = qz_env_str("QZ_AGNES_PLE")) ple_path = ep;
        else ple_path = (std::filesystem::path(path).parent_path() / "Agnes-3.1-Pro-PLE-Q8_0.gguf").string();
        if (qz_env_int("QZ_AGNES_NO_PLE", 0) == 0) ple_store.open(ple_path, hp.eos_id);

        std::vector<qz_load_target> targets;
        for (int c = 0; c < TP; ++c) {
            C[c].card = c;
            C[c].dev = qz_dev_of(c);
            auto & L = C[c].loader;
            L.slice = agnes_slice;
            L.skip = [](const char * name) { return strstr(name, "ple_embedding.") != nullptr; };
            qz_host_once(L, c, "model.language_model.embed_tokens.weight");
            targets.push_back({ &L, C[c].dev, c });
        }
        if (!qz_load_weights(path, g, targets)) return false;
        for (int c = 1; c < TP; ++c) qz_host_share(C[c].loader, C[0].loader, "model.language_model.embed_tokens.weight");

        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            (void) hipStreamCreateWithFlags(&K.st, hipStreamNonBlocking);
            (void) hipStreamCreateWithFlags(&K.aux, hipStreamNonBlocking);
            (void) hipStreamCreateWithFlags(&K.xst, hipStreamNonBlocking);
            (void) hipStreamCreateWithFlags(&K.xst2, hipStreamNonBlocking);
            (void) hipEventCreateWithFlags(&K.ev_sync, hipEventDisableTiming);
            for (int j = 0; j < 2; ++j) {
                (void) hipEventCreateWithFlags(&K.ev_ple_h2d[j], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&K.ev_mb_ag_rdy[j], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&K.ev_mb_ag_h1[j], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&K.ev_mb_ag_h2[j], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&K.ev_mb_ag_done[j], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&K.ev_mb_ag_free[j], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&K.ev_mb_rs1_rdy[j], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&K.ev_mb_rs1_done[j], hipEventDisableTiming);
                (void) hipEventCreateWithFlags(&K.ev_mb_rs1_free[j], hipEventDisableTiming);
                for (int k = 0; k < 2; ++k) {
                    (void) hipEventCreateWithFlags(&K.ev_mb_rs2_rdy[j][k], hipEventDisableTiming);
                    (void) hipEventCreateWithFlags(&K.ev_mb_rs2_done[j][k], hipEventDisableTiming);
                    (void) hipEventCreateWithFlags(&K.ev_mb_rs2_free[j][k], hipEventDisableTiming);
                }
            }

            K.embed = get_q8(K.loader, "model.language_model.embed_tokens.weight");
            K.lm_head = get_q8(K.loader, "lm_head.weight");
            K.final_hc = {
                get_f32(K.loader, "model.language_model.hyper_connection_mixer.hc_norm.weight"),
                get_q8(K.loader,  "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"),
                get_q8(K.loader,  "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"),
                nullptr
            };
            K.ple = {
                get_q8(K.loader,  "model.language_model.layers.1.ple.key_proj.weight"),
                get_q8(K.loader,  "model.language_model.layers.1.ple.value_proj.weight"),
                get_f32(K.loader, "model.language_model.layers.1.ple.norm_key.weight"),
                get_f32(K.loader, "model.language_model.layers.1.ple.norm_query.weight"),
                get_f32(K.loader, "model.language_model.layers.1.ple.norm_conv.weight"),
                get_f32(K.loader, "model.language_model.layers.1.ple.conv1d.weight"),
            };

            for (int l = 0; l < NL; ++l) {
                const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
                auto & lw = K.layers[l];
                lw.is_global = is_global_layer(l);
                lw.attn_hc = {
                    get_f32(K.loader, p + "attn_hyper_connection.hc_norm.weight"),
                    get_q8(K.loader,  p + "attn_hyper_connection.input_mix_weight_down.weight"),
                    get_q8(K.loader,  p + "attn_hyper_connection.input_mix_weight_up.weight"),
                    get_f32(K.loader, p + "attn_hyper_connection.block_inject_weight.weight"),
                };
                lw.mlp_hc = {
                    get_f32(K.loader, p + "mlp_hyper_connection.hc_norm.weight"),
                    get_q8(K.loader,  p + "mlp_hyper_connection.input_mix_weight_down.weight"),
                    get_q8(K.loader,  p + "mlp_hyper_connection.input_mix_weight_up.weight"),
                    get_f32(K.loader, p + "mlp_hyper_connection.block_inject_weight.weight"),
                };
                if (lw.is_global) {
                    lw.q_proj = get_q8(K.loader, p + "self_attn.q_proj.weight");
                    lw.k_proj = get_q8(K.loader, p + "self_attn.k_proj.weight");
                    lw.v_proj = get_q8(K.loader, p + "self_attn.v_proj.weight");
                    lw.o_proj = get_q8(K.loader, p + "self_attn.o_proj.weight");
                    lw.q_norm = get_f32(K.loader, p + "self_attn.q_norm.weight");
                    lw.k_norm = get_f32(K.loader, p + "self_attn.k_norm.weight");
                    lw.idx_qk_proj = get_q8(K.loader, p + "self_attn.indexer.index_qk_proj.weight");
                    lw.idx_q_norm = get_f32(K.loader, p + "self_attn.indexer.q_layernorm.weight");
                    lw.idx_k_norm = get_f32(K.loader, p + "self_attn.indexer.k_layernorm.weight");
                } else {
                    lw.in_proj_qkv = get_q8(K.loader, p + "linear_attn.in_proj_qkv.weight");
                    lw.in_proj_z   = get_q8(K.loader, p + "linear_attn.in_proj_z.weight");
                    lw.in_proj_a   = get_q8(K.loader, p + "linear_attn.in_proj_a.weight");
                    lw.in_proj_b   = get_q8(K.loader, p + "linear_attn.in_proj_b.weight");
                    lw.out_proj    = get_q8(K.loader, p + "linear_attn.out_proj.weight");
                    lw.conv_w      = get_f32(K.loader, p + "linear_attn.conv1d.weight");
                    lw.A_log       = get_f32(K.loader, p + "linear_attn.A_log") + c * LOCAL_LIN_NV;
                    lw.dt_bias     = get_f32(K.loader, p + "linear_attn.dt_bias") + c * LOCAL_LIN_NV;
                    lw.lin_norm    = get_f32(K.loader, p + "linear_attn.norm.weight");
                }
                lw.router      = get_q8(K.loader, p + "mlp.gate.weight");
                lw.exp_gate_up = get_mx(K.loader, p + "mlp.experts.gate_up_proj");
                lw.exp_down    = get_mx(K.loader, p + "mlp.experts.down_proj");
                lw.sh_gate     = get_q8(K.loader, p + "mlp.shared_expert.gate_proj.weight");
                lw.sh_up       = get_q8(K.loader, p + "mlp.shared_expert.up_proj.weight");
                lw.sh_down     = get_q8(K.loader, p + "mlp.shared_expert.down_proj.weight");
                lw.sh_gate_vec = get_f32(K.loader, p + "mlp.shared_expert_gate.weight");
            }

            auto dalloc = [](auto ** ptr, size_t n) {
                if (hipMalloc((void **) ptr, n * sizeof(**ptr)) != hipSuccess) {
                    fprintf(stderr, "agnes: hipMalloc failed (%zu bytes)\n", n * sizeof(**ptr));
                    exit(1);
                }
            };
            dalloc(&K.inv_freq_d, ROPE_DIM / 2);
            (void) hipMemcpy(K.inv_freq_d, hp.inv_freq, sizeof(hp.inv_freq), hipMemcpyHostToDevice);

            for (int i = 0; i < N_DELTA; ++i) {
                dalloc(&K.delta_conv[i], 3 * LOCAL_LIN_QKV);
                dalloc(&K.delta_S[i], size_t(LOCAL_LIN_NV) * 128 * 128);
            }
            dalloc(&K.ple_conv_state, size_t(PLE_STATE) * HCD);

            prefix_cache_enabled = (qz_env_int("QZ_AGNES_PREFIX_CACHE", 1) != 0);
            if (prefix_cache_enabled) {
                for (int s = 0; s < card_state::MAX_PREFIX_CPS; ++s) {
                    dalloc(&K.cp_delta_conv[s], size_t(N_DELTA) * 3 * LOCAL_LIN_QKV);
                    dalloc(&K.cp_delta_S[s],    size_t(N_DELTA) * size_t(LOCAL_LIN_NV) * 128 * 128);
                    dalloc(&K.cp_ple_conv[s],   size_t(PLE_STATE) * HCD);
                }
            }

            // Adaptive DHiSparse 2-Tier KV sizing:
            // - <= kv_win (default 131K): 100% pure VRAM (0 Host RAM!), power-of-2 ring >= max_ctx
            // - > kv_win (up to 1,048,576!): kv_win VRAM Hot-Ring (1.75 GiB/card) + lazy 64K Host Pinned Pages!
            const int env_win = qz_env_int("QZ_AGNES_KV_VRAM_WIN", KV_VRAM_WIN);
            if (hp.max_ctx > env_win) {
                kv_vram_cap = env_win;
                use_dhisparse = true;
            } else {
                int cap = 4096;
                while (cap < hp.max_ctx && cap < env_win) cap <<= 1;
                kv_vram_cap = cap;
                use_dhisparse = false;
            }
            kv_vram_mask = kv_vram_cap - 1;

            const int max_blks = (hp.max_ctx + IDX_COMP - 1) / IDX_COMP;
            for (int i = 0; i < N_GLOBAL; ++i) {
                dalloc(&K.k_cache[i], size_t(kv_vram_cap) * HD);
                dalloc(&K.v_cache[i], size_t(kv_vram_cap) * HD);
                dalloc(&K.idx_k_cache[i], size_t(IDX_K_RING) * IDX_D);
                dalloc(&K.idx_blk_cache[i], size_t(max_blks) * IDX_D);
                if (use_dhisparse) {
                    dalloc(&K.host_k_ptrs_d[i], KV_MAX_PAGES);
                    dalloc(&K.host_v_ptrs_d[i], KV_MAX_PAGES);
                    (void) hipMemset(K.host_k_ptrs_d[i], 0, KV_MAX_PAGES * sizeof(__half *));
                    (void) hipMemset(K.host_v_ptrs_d[i], 0, KV_MAX_PAGES * sizeof(__half *));
                }
            }

            const int MC = card_state::MAX_CHUNK;
            dalloc(&K.ids_d, MC);
            dalloc(&K.h_d, size_t(MC) * HCD);
            dalloc(&K.h_norm_d, size_t(MC) * HCD);
            dalloc(&K.hc_lr_d, HC_LR);
            dalloc(&K.x_d, size_t(MC) * D);
            dalloc(&K.inj_part_d, size_t(MC) * HC * HC);
            dalloc(&K.inj_part2_d, size_t(MC) * HC * HC);
            dalloc(&K.qx_v, size_t(MC) * HCD);
            dalloc(&K.qx_s, size_t(MC) * (HCD / 32));
            dalloc(&K.hc_lr_qv, size_t(MC) * HC_LR);
            dalloc(&K.hc_lr_qs, size_t(MC) * (HC_LR / 32));
            dalloc(&K.sh_qv, size_t(MC) * LOCAL_SH_INTER);
            dalloc(&K.sh_qs, size_t(MC) * (LOCAL_SH_INTER / 32));
            (void) hipHostMalloc((void **) &K.winner_h, sizeof(int32_t));

            const size_t mb_max  = MC / 2 + 16;
            const size_t mb_qmax = mb_max / 4 + 16;
            dalloc(&K.aux_h_norm_d, mb_qmax * HCD);
            dalloc(&K.aux_qx_v,     mb_qmax * HCD);
            dalloc(&K.aux_qx_s,     mb_qmax * (HCD / 32));
            dalloc(&K.aux_lr_qv,    mb_qmax * HC_LR);
            dalloc(&K.aux_lr_qs,    mb_qmax * (HC_LR / 32));
            dalloc(&K.aux_x_d,      mb_qmax * D);
            dalloc(&K.aux_x_qv,     mb_qmax * D);
            dalloc(&K.aux_x_qs,     mb_qmax * (D / 32));
            dalloc(&K.aux_router_d, mb_qmax * N_EXP);
            dalloc(&K.aux_top_ids_d, mb_qmax * TOP_K);
            dalloc(&K.aux_top_w_d,   mb_qmax * TOP_K);
            dalloc(&K.aux_sh_gate_s_d, mb_qmax);
            for (int j = 0; j < 2; ++j) {
                if (qz_xalloc((void **) &K.mb_ag_d[j],       mb_max * AG_MB_MOE_BYTES, c, "agnes_mb_ag") != hipSuccess ||
                    qz_xalloc((void **) &K.mb_rs1_peer_d[j], mb_max * D * sizeof(float), c, "agnes_mb_rs1p") != hipSuccess) {
                    fprintf(stderr, "agnes: qz_xalloc mb failed on card %d\n", c);
                    return false;
                }
                dalloc(&K.mb_rs1_own_d[j], mb_max * D);
                dalloc(&K.mb_rs1_send_h[j], (mb_max / 2 + 16) * D);
                for (int k = 0; k < 2; ++k) {
                    dalloc(&K.mb_rs2_own_d[j][k],  mb_qmax * D);
                    dalloc(&K.mb_rs2_send_d[j][k], mb_qmax * D);
                    if (qz_xalloc((void **) &K.mb_rs2_peer_d[j][k], mb_qmax * D * sizeof(float), c, "agnes_mb_rs2p") != hipSuccess) {
                        fprintf(stderr, "agnes: qz_xalloc mb_rs2p failed on card %d\n", c);
                        return false;
                    }
                }
            }

            if (c == 0) {
                (void) hipHostMalloc((void **) &K.ple_emb_h,  size_t(MC) * D * sizeof(float));
                (void) hipHostMalloc((void **) &K.ple_emb_h2, size_t(MC) * D * sizeof(float));
                (void) hipHostMalloc((void **) &K.ple_dec_h,  size_t(VER_M) * D * sizeof(float));
            }
            dalloc(&K.ple_emb_d, size_t(MC) * D);
            dalloc(&K.ple_val_d, size_t(MC) * D);
            // Alias transient Layer-1 PLE HCD buffers with MoE slot_out / h_norm (disjoint lifetimes, saves 168 MB/card!)
            dalloc(&K.moe_slot_out_d, size_t(MC) * TOP_K * D);
            K.ple_key_d = K.moe_slot_out_d;
            K.ple_gv_d  = K.moe_slot_out_d + size_t(MC) * HCD;
            dalloc(&K.ple_gvn_d, size_t(MC) * HCD);

            dalloc(&K.qkv_d, size_t(MC) * std::max(LOCAL_LIN_QKV, LOCAL_NQ * 2 * HD));
            dalloc(&K.z_d, size_t(MC) * LOCAL_LIN_V);
            dalloc(&K.a_d, size_t(MC) * LOCAL_LIN_NV);
            dalloc(&K.b_d, size_t(MC) * LOCAL_LIN_NV);
            dalloc(&K.gdn_qn_d, size_t(MC) * LOCAL_LIN_K);
            dalloc(&K.gdn_kn_d, size_t(MC) * LOCAL_LIN_K);
            dalloc(&K.gdn_vc_d, size_t(MC) * LOCAL_LIN_V);
            dalloc(&K.gdn_bt_d, size_t(MC) * LOCAL_LIN_NV);
            dalloc(&K.gdn_dc_d, size_t(MC) * LOCAL_LIN_NV);
            dalloc(&K.attn_out_d, size_t(MC) * LOCAL_LIN_V);
            dalloc(&K.k_tmp_d, size_t(MC) * NKV * HD);
            dalloc(&K.v_tmp_d, size_t(MC) * NKV * HD);
            dalloc(&K.idx_qk_d, size_t(MC) * (IDX_H + 1) * IDX_D);
            dalloc(&K.iq_d, size_t(MC) * IDX_H * IDX_D);
            dalloc(&K.q_tmp_d, size_t(MC) * LOCAL_NQ * HD);
            dalloc(&K.gate_tmp_d, size_t(MC) * LOCAL_NQ * HD);
            dalloc(&K.blk_scores_d, size_t(SCORE_TILE) * max_blks);
            dalloc(&K.sel_blks_d, mb_max * IDX_TOPK);
            const size_t attn_part_slots = std::max(mb_max * LOCAL_NQ * AG_PF_ATTN_SPLITS, size_t(LOCAL_NQ) * 128);
            dalloc(&K.attn_part_o, attn_part_slots * HD);
            dalloc(&K.attn_part_m, attn_part_slots);
            dalloc(&K.attn_part_l, attn_part_slots);

            dalloc(&K.router_d, size_t(MC) * N_EXP);
            dalloc(&K.top_ids_d, size_t(MC) * TOP_K);
            dalloc(&K.top_w_d, size_t(MC) * TOP_K);
            dalloc(&K.moe_exp_off_d, N_EXP + 4);
            dalloc(&K.moe_grp_tok_d, size_t(MC) * TOP_K);
            dalloc(&K.moe_inv_pos_d, size_t(MC) * TOP_K);
            const size_t max_b_tiles = (size_t(MC) * TOP_K) / 16 + N_EXP + 16;
            dalloc(&K.moe_tiles_d,   3 * max_b_tiles);
            dalloc(&K.moe_act_d, TOP_K * LOCAL_MOE_INTER);
            dalloc(&K.moe_act_qv, size_t(MC) * TOP_K * LOCAL_MOE_INTER);
            dalloc(&K.moe_act_qs, size_t(MC) * TOP_K * (LOCAL_MOE_INTER / 32));
            dalloc(&K.sh_g_d, size_t(MC) * LOCAL_SH_INTER);
            dalloc(&K.sh_u_d, size_t(MC) * LOCAL_SH_INTER);
            dalloc(&K.sh_out_d, size_t(MC) * D);
            dalloc(&K.sh_gate_s_d, MC);
            dalloc(&K.y_d, size_t(MC) * D);

            dalloc(&K.logits_d, LOCAL_VOCAB);
            dalloc(&K.best_val_d, 1);
            dalloc(&K.best_id_d, 1);
            (void) hipDeviceGetAttribute(&K.ncu, hipDeviceAttributeMultiprocessorCount, K.dev);
            dalloc(&K.blk_best_v, std::max(K.ncu, 128));
            dalloc(&K.blk_best_i, std::max(K.ncu, 128));
            dalloc(&K.bst, 1);
            dalloc(&K.cy_args_d, 1);
            if (c == 0 && qz_env_on("QZ_AGNES_DEC_PROF")) dalloc(&K.dec_prof_d, 8);
            dalloc(&K.dg_params_d, 1);
            (void) hipHostMalloc((void **) &K.dg_params_h, sizeof(ag_dg_params));
            dalloc(&K.dg_qv, D);
            dalloc(&K.dg_qs, 96);
            dalloc(&K.dg_moe_ids, 16);
            dalloc(&K.dg_moe_wts, 16);
            dalloc(&K.dg_lm_bv, AG_DG_LM_BLKS);
            dalloc(&K.dg_lm_bi, AG_DG_LM_BLKS);
            if (c == 0 && qz_env_on("QZ_AGNES_DG_PROF")) dalloc(&K.dg_prof_d, 20);
            const char * dump_env = getenv("QZ_AGNES_MTP_DUMP");
            const char * mtp_env_pre = getenv("QZ_AGNES_MTP");
            if ((dump_env && dump_env[0]) || (mtp_env_pre && mtp_env_pre[0])) {
                if (c == 0) {
                    for (int ti = 0; ti < 3; ++ti) dalloc(&K.mtp_tap_d[ti], size_t(MC) * D);
                }
            }
            if (dump_env && dump_env[0]) {
                dalloc(&K.mtp_top64_id_d,  size_t(256) * 64);
                dalloc(&K.mtp_top64_val_d, size_t(256) * 64);
            }

            if (qz_xalloc((void **) &K.xin1,      size_t(4) * MC * D * sizeof(float), c, "agnes_xin1") != hipSuccess ||
                qz_xalloc((void **) &K.xin2,      size_t(4) * MC * D * sizeof(float), c, "agnes_xin2") != hipSuccess ||
                qz_xalloc((void **) &K.xflag1,    card_state::AR_MAX_BLKS * sizeof(unsigned int), c, "agnes_xf1") != hipSuccess ||
                qz_xalloc((void **) &K.xflag2,    card_state::AR_MAX_BLKS * sizeof(unsigned int), c, "agnes_xf2") != hipSuccess ||
                qz_xalloc((void **) &K.pf_xflag1, card_state::PF_AR_BLKS * sizeof(unsigned int), c, "agnes_pf_xf1") != hipSuccess ||
                qz_xalloc((void **) &K.pf_xflag2, card_state::PF_AR_BLKS * sizeof(unsigned int), c, "agnes_pf_xf2") != hipSuccess) {
                fprintf(stderr, "agnes: qz_xalloc failed on card %d\n", c);
                return false;
            }
            if (c == 0) {
                if (qz_xalloc((void **) &K.xhm, (16 * 8 + 2 * TP * VER_M * 2) * sizeof(float), 0, "agnes_xhm") != hipSuccess ||
                    qz_xalloc((void **) &K.xhm_flag, 4 * sizeof(unsigned int), 0, "agnes_xhmf") != hipSuccess) {
                    fprintf(stderr, "agnes: qz_xalloc argmax failed\n");
                    return false;
                }
            }

            const qz_resident_kernel rk = { (const void *) k_ag_decode_cycle, 0, "k_ag_decode_cycle" };
            if (!qz_resident(K.dev, &rk, 1, K.ncu, AG_CY_T)) return false;
        }

        if (!init_cycle_args()) return false;
        const char * df2_env = getenv("QZ_AGNES_DFLASH2");
        if (df2_env && df2_env[0]) {
            int devs[TP];
            for (int c = 0; c < TP; ++c) devs[c] = C[c].dev;
            df2.load(df2_env, devs, card_state::MAX_CHUNK);
        }
        const char * mtp_env = getenv("QZ_AGNES_MTP");
        if (mtp_env && mtp_env[0]) {
            ag_cy_q8 emb0 = { C[0].embed.v, C[0].embed.s };
            mtp.load(mtp_env, C[0].dev, C[0].ncu, emb0);
        }
        if (!init_decode_repack()) return false;
        if (!init_decode_graph()) return false;
        if (!init_verify_args()) return false;
        if (!init_verify_graph()) return false;
        const char * dump_env = getenv("QZ_AGNES_MTP_DUMP");
        if (dump_env && dump_env[0]) {
            mtp_dump_path = dump_env;
            mtp_dump_fp = fopen(mtp_dump_path.c_str(), "ab");
            fprintf(stderr, "agnes: EAGLE-3/MTP Teacher Collector ENABLED -> %s\n", mtp_dump_path.c_str());
        }
        reset_states();
        loaded = true;
        fprintf(stderr, "agnes: TP4 ready | D=%d layers=%d (%d delta + %d global) moe=%dx%d(inter=%d) ctx=%d ple=%s [s32-hc%s+mxfp4-rep+ballot-rtr+c3c2-nt+lm0]\n",
                D, NL, N_DELTA, N_GLOBAL, N_EXP, TOP_K, MOE_INTER, hp.max_ctx,
                ple_store.enabled ? "ssd-mmap" : "off", dg_q4_hc ? "-Q4OPTIN" : "");
        return true;
    }

    bool dg_q4_hc = false;

    bool init_decode_repack() {
        dg_q4_hc = qz_env_on("QZ_AGNES_Q4_HC");
        if (dg_q4_hc) {
            fprintf(stderr, "agnes: QZ_AGNES_Q4_HC=1 enabled (OPT-IN lossy Q4_0 HC decode shadow!)\n");
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<bool> ok{true};
        std::thread ts[TP];
        for (int c = 0; c < TP; ++c) {
            ts[c] = std::thread([&, c]() {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                const int p1 = c ^ 3, p2 = c ^ 2;
                K.dg_c3 = dg_opt::exch_c3_ptrs{
                    C[c].xin1, C[p1].xin1, C[c].xin2, C[p2].xin2,
                    C[c].xflag1, C[p1].xflag1, C[c].xflag2, C[p2].xflag2,
                    (c >= 2) ? 1 : 0, (c == 1 || c == 2) ? 1 : 0
                };
                if (hipMalloc(&K.dg_qkv_part, size_t(VER_M) * HC * HC_LR * sizeof(float)) != hipSuccess ||
                    hipMalloc(&K.dg_ret_ctr, 16 * sizeof(unsigned int)) != hipSuccess) {
                    ok.store(false); return;
                }
                (void) hipMemsetAsync(K.dg_ret_ctr, 0, 16 * sizeof(unsigned int), K.st);

                auto rep_q8 = [&](const q8_w & src, int N, int KB) -> dg_opt::q8_s32_w {
                    dg_opt::q8_s32_w w = {};
                    if (hipMalloc(&w.v, size_t(N) * KB * 32) != hipSuccess ||
                        hipMalloc(&w.s, size_t(KB) * (N / 2) * sizeof(uint32_t)) != hipSuccess) {
                        ok.store(false); return w;
                    }
                    dg_opt::k_repack_q8_s32<<<(N * KB + 255) / 256, 256, 0, K.st>>>(src.v, src.s, w.v, w.s, N, KB);
                    return w;
                };
                auto rep_q4 = [&](const q8_w & src, int N, int KB) -> dg_opt::q4_s32_w {
                    dg_opt::q4_s32_w w = {};
                    if (hipMalloc(&w.v, size_t(N) * KB * 16) != hipSuccess ||
                        hipMalloc(&w.s, size_t(KB) * (N / 2) * sizeof(uint32_t)) != hipSuccess) {
                        ok.store(false); return w;
                    }
                    dg_opt::k_repack_q8_to_q4_s32_exact<<<((N / 2) * KB + 255) / 256, 256, 0, K.st>>>(src.v, src.s, w.v, w.s, N, KB);
                    return w;
                };

                dg_opt::rep_all R = {};
                for (int l = 0; l < NL; ++l) {
                    if (dg_q4_hc) {
                        R.L[l].hc_dn_q4[0] = rep_q4(K.layers[l].attn_hc.down, HC_LR, HCD / 32);
                        R.L[l].hc_up_q4[0] = rep_q4(K.layers[l].attn_hc.up,   HCD,   HC_LR / 32);
                        R.L[l].hc_dn_q4[1] = rep_q4(K.layers[l].mlp_hc.down,  HC_LR, HCD / 32);
                        R.L[l].hc_up_q4[1] = rep_q4(K.layers[l].mlp_hc.up,    HCD,   HC_LR / 32);
                    } else {
                        R.L[l].hc_dn[0] = rep_q8(K.layers[l].attn_hc.down, HC_LR, HCD / 32);
                        R.L[l].hc_up[0] = rep_q8(K.layers[l].attn_hc.up,   HCD,   HC_LR / 32);
                        R.L[l].hc_dn[1] = rep_q8(K.layers[l].mlp_hc.down,  HC_LR, HCD / 32);
                        R.L[l].hc_up[1] = rep_q8(K.layers[l].mlp_hc.up,    HCD,   HC_LR / 32);
                    }
                    R.L[l].sh_dn  = rep_q8(K.layers[l].sh_down, D, LOCAL_SH_INTER / 32);
                    R.L[l].exp_gu = dg_opt::mx_rep_w{ const_cast<uint8_t *>(K.layers[l].exp_gate_up.v), const_cast<uint8_t *>(K.layers[l].exp_gate_up.s) };
                    R.L[l].exp_dn = dg_opt::mx_rep_w{ const_cast<uint8_t *>(K.layers[l].exp_down.v),    const_cast<uint8_t *>(K.layers[l].exp_down.s) };
                }
                if (dg_q4_hc) {
                    R.final_hc_dn_q4 = rep_q4(K.final_hc.down, HC_LR, HCD / 32);
                    R.final_hc_up_q4 = rep_q4(K.final_hc.up,   HCD,   HC_LR / 32);
                } else {
                    R.final_hc_dn = rep_q8(K.final_hc.down, HC_LR, HCD / 32);
                    R.final_hc_up = rep_q8(K.final_hc.up,   HCD,   HC_LR / 32);
                }
                if (hipMalloc(&K.dg_rep_d, sizeof(R)) != hipSuccess) { ok.store(false); return; }
                (void) hipMemcpyAsync(K.dg_rep_d, &R, sizeof(R), hipMemcpyHostToDevice, K.st);

                // In-place MXFP4 repack [E, K/32, N] (0 extra VRAM, shared by decode + verify + prefill!)
                const size_t gu_eb = size_t(2 * LOCAL_MOE_INTER) * (D / 32);
                const size_t dn_eb = size_t(D) * (LOCAL_MOE_INTER / 32);
                const size_t max_eb = std::max(gu_eb, dn_eb);
                uint8_t * tv = nullptr; uint8_t * ts_buf = nullptr;
                if (hipMalloc(&tv, max_eb * 16) != hipSuccess || hipMalloc(&ts_buf, max_eb) != hipSuccess) {
                    ok.store(false); return;
                }
                for (int l = 0; l < NL; ++l) {
                    for (int e = 0; e < N_EXP; ++e) {
                        uint8_t * gv = const_cast<uint8_t *>(K.layers[l].exp_gate_up.v) + size_t(e) * gu_eb * 16;
                        uint8_t * gs = const_cast<uint8_t *>(K.layers[l].exp_gate_up.s) + size_t(e) * gu_eb;
                        dg_opt::k_repack_mx_one<<<(int(gu_eb) + 255) / 256, 256, 0, K.st>>>(gv, gs, tv, ts_buf, 2 * LOCAL_MOE_INTER, D / 32);
                        (void) hipMemcpyAsync(gv, tv, gu_eb * 16, hipMemcpyDeviceToDevice, K.st);
                        (void) hipMemcpyAsync(gs, ts_buf, gu_eb,  hipMemcpyDeviceToDevice, K.st);
                        uint8_t * dv = const_cast<uint8_t *>(K.layers[l].exp_down.v) + size_t(e) * dn_eb * 16;
                        uint8_t * ds = const_cast<uint8_t *>(K.layers[l].exp_down.s) + size_t(e) * dn_eb;
                        dg_opt::k_repack_mx_one<<<(int(dn_eb) + 255) / 256, 256, 0, K.st>>>(dv, ds, tv, ts_buf, D, LOCAL_MOE_INTER / 32);
                        (void) hipMemcpyAsync(dv, tv, dn_eb * 16, hipMemcpyDeviceToDevice, K.st);
                        (void) hipMemcpyAsync(ds, ts_buf, dn_eb,  hipMemcpyDeviceToDevice, K.st);
                    }
                }
                (void) hipStreamSynchronize(K.st);
                (void) hipFree(tv); (void) hipFree(ts_buf);
            });
        }
        for (int c = 0; c < TP; ++c) ts[c].join();
        if (!ok.load()) { fprintf(stderr, "agnes: init_decode_repack failed\n"); return false; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "agnes: repacked hc/sh_dn (%s shadow) + MXFP4 [E,K/32,N] in-place in %.1f ms\n",
                dg_q4_hc ? "Q4_0 opt-in" : "Q8_0 lossless", ms);
        return true;
    }

    void invalidate_prefix() {
        cached_tokens.clear();
        for (int s = 0; s < card_state::MAX_PREFIX_CPS; ++s) cps[s].pos = -1;
    }

    void reset_states() {
        cur_pos = 0;
        pooled_blks = 0;
        ple_store.reset();
        if (df2.enabled) df2.reset_ring_validity();
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            for (int i = 0; i < N_DELTA; ++i) {
                (void) hipMemsetAsync(K.delta_conv[i], 0, 3 * LOCAL_LIN_QKV * sizeof(float), K.st);
                (void) hipMemsetAsync(K.delta_S[i], 0, size_t(LOCAL_LIN_NV) * 128 * 128 * sizeof(float), K.st);
            }
            (void) hipMemsetAsync(K.ple_conv_state, 0, size_t(PLE_STATE) * HCD * sizeof(float), K.st);
        }
    }

    void save_checkpoint(int pos, const int32_t * toks_up_to_pos) {
        if (!prefix_cache_enabled || pos <= 0) return;
        int slot = -1;
        for (int s = 0; s < card_state::MAX_PREFIX_CPS; ++s) {
            if (cps[s].pos == pos) { slot = s; break; }
        }
        if (slot < 0) {
            for (int s = 0; s < card_state::MAX_PREFIX_CPS; ++s) {
                if (cps[s].pos < 0) { slot = s; break; }
            }
        }
        if (slot < 0) {
            // Keep the earliest checkpoint (e.g. system prompt) and evict the second-smallest pos
            int min0 = -1, min1 = -1;
            for (int s = 0; s < card_state::MAX_PREFIX_CPS; ++s) {
                if (min0 < 0 || cps[s].pos < cps[min0].pos) { min1 = min0; min0 = s; }
                else if (min1 < 0 || cps[s].pos < cps[min1].pos) { min1 = s; }
            }
            slot = (min1 >= 0) ? min1 : 0;
        }
        const size_t dc_stride = size_t(3) * LOCAL_LIN_QKV;
        const size_t ds_stride = size_t(LOCAL_LIN_NV) * 128 * 128;
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            for (int i = 0; i < N_DELTA; ++i) {
                (void) hipMemcpyAsync(K.cp_delta_conv[slot] + size_t(i) * dc_stride, K.delta_conv[i],
                                      dc_stride * sizeof(float), hipMemcpyDeviceToDevice, K.st);
                (void) hipMemcpyAsync(K.cp_delta_S[slot] + size_t(i) * ds_stride, K.delta_S[i],
                                      ds_stride * sizeof(float), hipMemcpyDeviceToDevice, K.st);
            }
            (void) hipMemcpyAsync(K.cp_ple_conv[slot], K.ple_conv_state,
                                  size_t(PLE_STATE) * HCD * sizeof(float), hipMemcpyDeviceToDevice, K.st);
        }
        cps[slot].pos = pos;
        cps[slot].ple_prev[0] = (pos >= 2) ? toks_up_to_pos[pos - 2] : hp.eos_id;
        cps[slot].ple_prev[1] = (pos >= 1) ? toks_up_to_pos[pos - 1] : hp.eos_id;
    }

    int restore_prefix(const int32_t * prompt, int n_prompt) {
        if (!prefix_cache_enabled || n_prompt <= 1 || cached_tokens.empty()) {
            reset_states();
            invalidate_prefix();
            return 0;
        }
        const int max_lcp = std::min(n_prompt - 1, (int) cached_tokens.size());
        int lcp = 0;
        while (lcp < max_lcp && prompt[lcp] == cached_tokens[lcp]) ++lcp;

        int best_slot = -1;
        for (int s = 0; s < card_state::MAX_PREFIX_CPS; ++s) {
            if (cps[s].pos > 0 && cps[s].pos <= lcp) {
                if (best_slot < 0 || cps[s].pos > cps[best_slot].pos) best_slot = s;
            }
        }
        if (best_slot < 0) {
            reset_states();
            invalidate_prefix();
            return 0;
        }

        const int cp_pos = cps[best_slot].pos;
        const size_t dc_stride = size_t(3) * LOCAL_LIN_QKV;
        const size_t ds_stride = size_t(LOCAL_LIN_NV) * 128 * 128;
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            for (int i = 0; i < N_DELTA; ++i) {
                (void) hipMemcpyAsync(K.delta_conv[i], K.cp_delta_conv[best_slot] + size_t(i) * dc_stride,
                                      dc_stride * sizeof(float), hipMemcpyDeviceToDevice, K.st);
                (void) hipMemcpyAsync(K.delta_S[i], K.cp_delta_S[best_slot] + size_t(i) * ds_stride,
                                      ds_stride * sizeof(float), hipMemcpyDeviceToDevice, K.st);
            }
            (void) hipMemcpyAsync(K.ple_conv_state, K.cp_ple_conv[best_slot],
                                  size_t(PLE_STATE) * HCD * sizeof(float), hipMemcpyDeviceToDevice, K.st);
        }
        cur_pos = cp_pos;
        pooled_blks = cp_pos / IDX_COMP;
        ple_store.prev_tok[0] = cps[best_slot].ple_prev[0];
        ple_store.prev_tok[1] = cps[best_slot].ple_prev[1];
        if (df2.enabled) df2.set_ring_validity(cp_pos);

        for (int s = 0; s < card_state::MAX_PREFIX_CPS; ++s) {
            if (cps[s].pos > cp_pos) cps[s].pos = -1;
        }
        cached_tokens.resize(cp_pos);
        return cp_pos;
    }

    // Fused 3-kernel INT8 GatedResidual HC on token slice [t_off, t_off + n_tok)
    void launch_hc_slice_pf(card_state & K, const hc_weights & hc, int t_off, int n_tok, bool with_inject, bool need_x_f32) {
        k_ag_pf_hc_norm_q8_inj<<<dim3(HC, n_tok), 256, 0, K.st>>>(
            K.h_d + size_t(t_off) * HCD,
            hc.norm,
            with_inject ? hc.inject : nullptr,
            K.h_norm_d + size_t(t_off) * HCD,
            K.qx_v,
            K.qx_s,
            K.inj_part_d + size_t(t_off) * (HC * HC),
            n_tok, hp.rms_eps
        );
        k_ag_pf_hc_down_silu_q8<<<dim3(HC_LR / 32, (n_tok + 31) / 32), 128, 0, K.st>>>(
            K.qx_v, K.qx_s, hc.down.v, hc.down.s, K.hc_lr_qv, K.hc_lr_qs, n_tok
        );
        k_ag_pf_hc_up_mix_q8<<<dim3(D / 32, (n_tok + 31) / 32), 128, 0, K.st>>>(
            K.hc_lr_qv, K.hc_lr_qs, hc.up.v, hc.up.s,
            K.h_norm_d + size_t(t_off) * HCD,
            need_x_f32 ? (K.x_d + size_t(t_off) * D) : nullptr,
            K.qx_v + size_t(t_off) * D,
            K.qx_s + size_t(t_off) * (D / 32),
            n_tok
        );
    }

    static void launch_moe_grouped_3b_pf(card_state & K, const layer_weights & lw, int N) {
        const size_t stride = (size_t(card_state::MAX_CHUNK) * TOP_K) / 16 + N_EXP + 16;
        int4 * ta = K.moe_tiles_d;
        int4 * tb = K.moe_tiles_d + stride;
        int4 * tc = K.moe_tiles_d + 2 * stride;
        const int tot = N * TOP_K;
        const int max_a = std::min(tot, (tot + 31 * N_EXP) / 64 + N_EXP);
        const int max_b = std::min(N_EXP, (tot + 16) / 17);
        const int max_c = std::min(N_EXP, tot);

        k_ag_pf_moe_group_sort_3b<<<1, 512, 0, K.st>>>(
            K.top_ids_d, K.moe_exp_off_d, K.moe_grp_tok_d, K.moe_inv_pos_d, ta, tb, tc, N
        );
        if (tot > 32) {
            k_ag_pf_moe_mmq_gu<64><<<dim3(LOCAL_MOE_INTER / 32, max_a), 256, 0, K.st>>>(
                K.qx_v, K.qx_s, lw.exp_gate_up.v, lw.exp_gate_up.s,
                K.moe_exp_off_d + N_EXP + 1, ta, K.moe_grp_tok_d, K.moe_act_qv, K.moe_act_qs
            );
        }
        if (tot > 16) {
            k_ag_pf_moe_mmq_gu<32><<<dim3(LOCAL_MOE_INTER / 32, max_b), 128, 0, K.st>>>(
                K.qx_v, K.qx_s, lw.exp_gate_up.v, lw.exp_gate_up.s,
                K.moe_exp_off_d + N_EXP + 2, tb, K.moe_grp_tok_d, K.moe_act_qv, K.moe_act_qs
            );
        }
        k_ag_pf_moe_mmq_gu<16><<<dim3(LOCAL_MOE_INTER / 32, max_c), 128, 0, K.st>>>(
            K.qx_v, K.qx_s, lw.exp_gate_up.v, lw.exp_gate_up.s,
            K.moe_exp_off_d + N_EXP + 3, tc, K.moe_grp_tok_d, K.moe_act_qv, K.moe_act_qs
        );

        if (tot > 32) {
            k_ag_pf_moe_mmq_down<64><<<dim3(D / 64, max_a), 256, 0, K.st>>>(
                K.moe_act_qv, K.moe_act_qs, lw.exp_down.v, lw.exp_down.s,
                K.moe_exp_off_d + N_EXP + 1, ta, K.moe_slot_out_d
            );
        }
        if (tot > 16) {
            k_ag_pf_moe_mmq_down<32><<<dim3(D / 64, max_b), 128, 0, K.st>>>(
                K.moe_act_qv, K.moe_act_qs, lw.exp_down.v, lw.exp_down.s,
                K.moe_exp_off_d + N_EXP + 2, tb, K.moe_slot_out_d
            );
        }
        k_ag_pf_moe_mmq_down<16><<<dim3(D / 64, max_c), 128, 0, K.st>>>(
            K.moe_act_qv, K.moe_act_qs, lw.exp_down.v, lw.exp_down.s,
            K.moe_exp_off_d + N_EXP + 3, tc, K.moe_slot_out_d
        );
    }

    bool init_cycle_args() {
        const int max_blks = (hp.max_ctx + IDX_COMP - 1) / IDX_COMP;
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            auto & A = K.cy_args_h;
            A = {};
            auto q8 = [](const q8_w & w) -> ag_cy_q8 { return { w.v, w.s }; };
            auto mx = [](const mxfp4_w & w) -> ag_cy_mx { return { w.v, w.s }; };
            auto hc = [&](const hc_weights & h) -> ag_cy_hc { return { h.norm, q8(h.down), q8(h.up), h.inject }; };

            int d_idx = 0, g_idx = 0;
            for (int l = 0; l < NL; ++l) {
                const auto & s = K.layers[l];
                auto & d = A.L[l];
                d.is_global = s.is_global ? 1 : 0;
                d.hc[0] = hc(s.attn_hc);
                d.hc[1] = hc(s.mlp_hc);
                if (!s.is_global) {
                    d.in_proj_qkv = q8(s.in_proj_qkv);
                    d.in_proj_z   = q8(s.in_proj_z);
                    d.in_proj_a   = q8(s.in_proj_a);
                    d.in_proj_b   = q8(s.in_proj_b);
                    d.out_proj    = q8(s.out_proj);
                    d.conv_w      = s.conv_w;
                    d.A_log       = s.A_log;
                    d.dt_bias     = s.dt_bias;
                    d.lin_norm    = s.lin_norm;
                    d.delta_conv  = K.delta_conv[d_idx];
                    d.delta_S     = K.delta_S[d_idx];
                    ++d_idx;
                } else {
                    d.q_proj      = q8(s.q_proj);
                    d.k_proj      = q8(s.k_proj);
                    d.v_proj      = q8(s.v_proj);
                    d.o_proj      = q8(s.o_proj);
                    d.idx_qk_proj = q8(s.idx_qk_proj);
                    d.q_norm      = s.q_norm;
                    d.k_norm      = s.k_norm;
                    d.iq_norm     = s.idx_q_norm;
                    d.ik_norm     = s.idx_k_norm;
                    d.k_cache       = K.k_cache[g_idx];
                    d.v_cache       = K.v_cache[g_idx];
                    d.idx_k_cache   = K.idx_k_cache[g_idx];
                    d.idx_blk_cache = K.idx_blk_cache[g_idx];
                    d.host_k_pages  = K.host_k_ptrs_d[g_idx];
                    d.host_v_pages  = K.host_v_ptrs_d[g_idx];
                    ++g_idx;
                }
                d.router      = q8(s.router);
                d.sh_gate     = q8(s.sh_gate);
                d.sh_up       = q8(s.sh_up);
                d.sh_down     = q8(s.sh_down);
                d.exp_gate_up = mx(s.exp_gate_up);
                d.exp_down    = mx(s.exp_down);
                d.sh_gate_vec = s.sh_gate_vec;
            }

            A.embed       = q8(K.embed);
            A.lm_head     = q8(K.lm_head);
            A.final_hc    = hc(K.final_hc);
            A.ple_enabled = ple_store.enabled ? 1 : 0;
            A.ple_key     = q8(K.ple.key_proj);
            A.ple_val     = q8(K.ple.value_proj);
            A.ple_nk      = K.ple.norm_key;
            A.ple_nq      = K.ple.norm_query;
            A.ple_nc      = K.ple.norm_conv;
            A.ple_conv_w  = K.ple.conv_w;
            A.ple_conv_state = K.ple_conv_state;
            A.ple_emb_d   = K.ple_emb_d;
            A.ple_key_d   = K.ple_key_d;
            A.ple_val_d   = K.ple_val_d;
            A.ple_gv_d    = K.ple_gv_d;

            A.inv_freq_d  = K.inv_freq_d;
            A.rms_eps     = hp.rms_eps;
            A.yarn_mscale = hp.yarn_mscale;
            A.card        = c;
            A.max_blks    = max_blks;
            A.kv_vram_cap  = kv_vram_cap;
            A.kv_vram_mask = kv_vram_mask;

            A.h_d         = K.h_d;
            A.h_norm_d    = K.h_norm_d;
            A.hc_lr_d     = K.hc_lr_d;
            A.x_d         = K.x_d;
            A.y_d         = K.y_d;
            A.inj_part_d  = K.inj_part_d;
            A.qx_v        = K.qx_v;
            A.qx_s        = K.qx_s;

            A.qkv_d       = K.qkv_d;
            A.z_d         = K.z_d;
            A.a_d         = K.a_d;
            A.b_d         = K.b_d;
            A.attn_out_d  = K.attn_out_d;
            A.k_tmp_d     = K.k_tmp_d;
            A.v_tmp_d     = K.v_tmp_d;
            A.idx_qk_d    = K.idx_qk_d;
            A.iq_d        = K.iq_d;
            A.q_tmp_d     = K.q_tmp_d;
            A.gate_tmp_d  = K.gate_tmp_d;
            A.blk_scores_d = K.blk_scores_d;
            A.sel_blks_d  = K.sel_blks_d;
            A.attn_part_o = K.attn_part_o;
            A.attn_part_m = K.attn_part_m;
            A.attn_part_l = K.attn_part_l;

            A.router_d    = K.router_d;
            A.moe_act_d   = K.moe_act_d;
            A.sh_g_d      = K.sh_g_d;
            A.sh_u_d      = K.sh_u_d;
            A.sh_out_d    = K.sh_out_d;
            A.sh_gate_s_d = K.sh_gate_s_d;

            A.logits_d    = K.logits_d;
            A.blk_best_v  = K.blk_best_v;
            A.blk_best_i  = K.blk_best_i;
            A.best_id_d   = K.best_id_d;

            const int p1 = c ^ 1, p2 = c ^ 2;
            A.xin_mine1   = C[c].xin1;
            A.xin_peer1   = C[p1].xin1;
            A.xin_mine2   = C[c].xin2;
            A.xin_peer2   = C[p2].xin2;
            A.xflag_mine1 = C[c].xflag1;
            A.xflag_peer1 = C[p1].xflag1;
            A.xflag_mine2 = C[c].xflag2;
            A.xflag_peer2 = C[p2].xflag2;
            A.slot_stride = card_state::MAX_CHUNK * D;
            A.xin_p2p_mine   = C[c].xin1;
            A.xflag_p2p_mine = C[c].xflag1 + 16;
            for (int p = 0; p < TP; ++p) {
                A.xin_p2p_dst[p]   = C[p].xin1;
                A.xflag_p2p_dst[p] = C[p].xflag1 + 16 + c;
            }
            A.xhm_card0      = C[0].xhm;
            A.xhm_flag_card0 = C[0].xhm_flag;
            A.prof_d         = (c == 0) ? C[0].dec_prof_d : nullptr;

            if (hipMemcpy(K.cy_args_d, &A, sizeof(A), hipMemcpyHostToDevice) != hipSuccess) return false;
        }
        return true;
    }

    bool use_dec_graph = true;
    int last_pf_tap_pos0 = -1;
    int last_pf_tap_len  = 0;

    bool init_decode_graph() {
        use_dec_graph = (qz_env_int("QZ_AGNES_GRAPH", 1) != 0);
        if (!use_dec_graph) return true;
        const bool dg_prof = qz_env_on("QZ_AGNES_DG_PROF");
        std::atomic<bool> ok{true};
        std::thread ts[TP];
        for (int c = 0; c < TP; ++c) {
            ts[c] = std::thread([&, c]() {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                auto capture_one = [&](bool is_sparse, hipGraphExec_t & out_exec) -> bool {
                    hipGraph_t graph = nullptr;
                    if (hipStreamBeginCapture(K.st, hipStreamCaptureModeRelaxed) != hipSuccess) return false;
                    const ag_cy_args * Ap = K.cy_args_d;
                    const ag_dg_params * P = K.dg_params_d;
                    auto tick = [&](int b) {
                        if (dg_prof && c == 0) k_ag_dg_ptick<<<1, 64, 0, K.st>>>(K.dg_prof_d, b);
                    };

                    tick(-1);
                    k_ag_dg_emb_prenorm<<<4, 512, 0, K.st>>>(Ap, P);

                    int xs_off = 0;
                    for (int l = 0; l < NL; ++l) {
                        if (l == PLE_LAYER && ple_store.enabled) {
                            k_ag_dg_quant_2560<<<10, 64, 0, K.st>>>(K.ple_emb_d, K.dg_qv, K.dg_qs);
                            k_ag_dg_ple_gemv<<<(HCD + D) / 4, 256, 0, K.st>>>(Ap, K.dg_qv, K.dg_qs);
                            k_ag_dg_ple_apply_prenorm<<<4, 512, 0, K.st>>>(Ap);
                        }
                        if (df2.enabled) {
                            const int df_t = ag_df_tap_index(l, df2.tap_shift);
                            if (df_t >= 0) k_ag_df_tap_mean<<<10, 256, 0, K.st>>>(K.h_d, df2.C[c].local_taps_d, df_t, 1);
                        }

                        const int tap0 = (l == 3) ? 0 : ((l == 29) ? 1 : -1);
                        if (dg_q4_hc) {
                            dg_opt::k_hc_down_q4_w8_nolds<<<80 + HC, 512, 0, K.st>>>(Ap, K.dg_rep_d, l, 0, K.dg_qkv_part);
                            tick(0);
                            dg_opt::k_hc_up_s32<true><<<D / 32, 256, 0, K.st>>>(Ap, K.dg_rep_d, l, 0, tap0, K.dg_qkv_part, K.dg_qv, K.dg_qs);
                        } else {
                            dg_opt::k_hc_down_s32<false><<<80 + HC, 256, 0, K.st>>>(Ap, K.dg_rep_d, l, 0, K.dg_qkv_part);
                            tick(0);
                            dg_opt::k_hc_up_s32<false><<<D / 32, 256, 0, K.st>>>(Ap, K.dg_rep_d, l, 0, tap0, K.dg_qkv_part, K.dg_qv, K.dg_qs);
                        }
                        tick(1);

                        if (!is_global_layer(l)) {
                            constexpr int TOT_DN = LOCAL_LIN_QKV + LOCAL_LIN_V + 2 * LOCAL_LIN_NV;
                            k_ag_dg_gdn_inproj<<<TOT_DN / 4, 256, 0, K.st>>>(Ap, l, K.dg_qv, K.dg_qs);
                            k_ag_dg_gdn_recur<<<4 * LOCAL_LIN_NV, 512, 0, K.st>>>(Ap, l);
                            k_ag_dg_gdn_conv_norm_q8<<<LOCAL_LIN_NV, 256, 0, K.st>>>(Ap, l, K.dg_qv, K.dg_qs);
                            k_ag_dg_gemv_1536<<<D / 8, 256, 0, K.st>>>(Ap, l, K.dg_qv, K.dg_qs);
                            tick(2);
                        } else {
                            const int qsa_rows = LOCAL_NQ * 2 * HD + 2 * HD + (is_sparse ? ((IDX_H + 1) * IDX_D) : IDX_D);
                            k_ag_dg_qsa_qkv<<<qsa_rows / 4, 256, 0, K.st>>>(Ap, P, l, K.dg_qv, K.dg_qs);
                            k_ag_dg_qsa_norm_rope<<<is_sparse ? (LOCAL_NQ + 2 + IDX_H) : (LOCAL_NQ + 2), 512, 0, K.st>>>(Ap, P, l);
                            if (is_sparse) {
                                k_ag_dg_qsa_sparse_score<<<K.ncu, 512, 0, K.st>>>(Ap, P, l);
                                k_ag_dg_qsa_sparse_topk<<<1, 512, 0, K.st>>>(Ap, P);
                            }
                            k_ag_dg_qsa_flash<<<K.ncu, 512, 0, K.st>>>(Ap, P, l);
                            k_ag_dg_qsa_reduce_q8<<<LOCAL_NQ, 256, 0, K.st>>>(Ap, K.ncu, K.dg_qv, K.dg_qs);
                            k_ag_dg_gemv_1536<<<D / 8, 256, 0, K.st>>>(Ap, l, K.dg_qv, K.dg_qs);
                            tick(3);
                        }

                        dg_opt::k_exch_fast<true, true, true, true><<<4, 512, 0, K.st>>>(Ap, P, xs_off++, l, 1, 0, K.dg_c3);
                        tick(5);

                        if (dg_q4_hc) {
                            dg_opt::k_hc_down_q4_w8_nolds<<<80 + HC, 512, 0, K.st>>>(Ap, K.dg_rep_d, l, 1, K.dg_qkv_part);
                            tick(0);
                            dg_opt::k_hc_up_s32<true><<<D / 32, 256, 0, K.st>>>(Ap, K.dg_rep_d, l, 1, -1, K.dg_qkv_part, K.dg_qv, K.dg_qs);
                        } else {
                            dg_opt::k_hc_down_s32<false><<<80 + HC, 256, 0, K.st>>>(Ap, K.dg_rep_d, l, 1, K.dg_qkv_part);
                            tick(0);
                            dg_opt::k_hc_up_s32<false><<<D / 32, 256, 0, K.st>>>(Ap, K.dg_rep_d, l, 1, -1, K.dg_qkv_part, K.dg_qv, K.dg_qs);
                        }
                        tick(1);

                        dg_opt::k_moe_router_only_fused<120, 256><<<120, 256, 0, K.st>>>(Ap, l, K.dg_qv, K.dg_qs, K.dg_moe_ids, K.dg_moe_wts, K.dg_ret_ctr);
                        dg_opt::k_moe_gu_sh_rep<true, false><<<180, 256, 0, K.st>>>(Ap, K.dg_rep_d, l, K.dg_moe_ids, K.dg_qv, K.dg_qs);
                        dg_opt::k_moe_down_rep<<<120, 320, 0, K.st>>>(Ap, K.dg_rep_d, l, K.dg_moe_ids, K.dg_moe_wts);
                        tick(4);

                        const int next_l = (l + 1 == NL) ? -1 : ((l + 1 == PLE_LAYER && ple_store.enabled) ? -2 : (l + 1));
                        dg_opt::k_exch_fast<true, true, true, true><<<4, 512, 0, K.st>>>(Ap, P, xs_off++, next_l, 0, 1, K.dg_c3);
                        tick(5);
                    }

                    if (dg_q4_hc) {
                        dg_opt::k_hc_down_q4_w8_nolds<<<80, 512, 0, K.st>>>(Ap, K.dg_rep_d, -1, 0, K.dg_qkv_part);
                        tick(0);
                        dg_opt::k_hc_up_s32<true><<<D / 32, 256, 0, K.st>>>(Ap, K.dg_rep_d, -1, 0, 2, K.dg_qkv_part, K.dg_qv, K.dg_qs);
                    } else {
                        dg_opt::k_hc_down_s32<false><<<80, 256, 0, K.st>>>(Ap, K.dg_rep_d, -1, 0, K.dg_qkv_part);
                        tick(0);
                        dg_opt::k_hc_up_s32<false><<<D / 32, 256, 0, K.st>>>(Ap, K.dg_rep_d, -1, 0, 2, K.dg_qkv_part, K.dg_qv, K.dg_qs);
                    }
                    tick(1);
                    dg_opt::k_lm_head_nospill<3, 3, false, true><<<AG_DG_LM_BLKS, 256, 0, K.st>>>(Ap, P, K.dg_qv, K.dg_qs, K.dg_lm_bv, K.dg_lm_bi);
                    k_ag_dg_argmax_p2p<<<1, 256, 0, K.st>>>(Ap, P, K.dg_lm_bv, K.dg_lm_bi);
                    tick(6);

                    if (hipStreamEndCapture(K.st, &graph) != hipSuccess || !graph ||
                        hipGraphInstantiate(&out_exec, graph, nullptr, nullptr, 0) != hipSuccess) {
                        if (graph) (void) hipGraphDestroy(graph);
                        return false;
                    }
                    (void) hipGraphDestroy(graph);
                    return true;
                };
                if (!capture_one(false, K.dec_graph_dense) || !capture_one(true, K.dec_graph_sparse)) {
                    fprintf(stderr, "agnes: hipGraph capture failed on card %d, falling back to persistent\n", c);
                    ok.store(false);
                }
            });
        }
        for (int c = 0; c < TP; ++c) ts[c].join();
        if (!ok.load()) { use_dec_graph = false; return true; }
        fprintf(stderr, "agnes: captured High-Occupancy HIP-Graph decode engine (dense+sparse) on all %d cards!\n", TP);
        return true;
    }

    bool init_verify_args() {
        const int max_blks = (hp.max_ctx + IDX_COMP - 1) / IDX_COMP;
        const size_t dc_stride = size_t(3) * LOCAL_LIN_QKV;
        const size_t ds_stride = size_t(LOCAL_LIN_NV) * 128 * 128;
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            auto dalloc = [](auto ** p, size_t n) { (void) hipMalloc((void **) p, n * sizeof(**p)); };
            dalloc(&K.snap_delta_S,    size_t(N_DELTA) * ds_stride);
            dalloc(&K.snap_delta_conv, size_t(N_DELTA) * dc_stride);
            dalloc(&K.snap_ple_conv,   size_t(PLE_STATE) * HCD);
            dalloc(&K.rb_gdn_q,   size_t(N_DELTA) * VER_M * LOCAL_LIN_K);
            dalloc(&K.rb_gdn_k,   size_t(N_DELTA) * VER_M * LOCAL_LIN_K);
            dalloc(&K.rb_gdn_v,   size_t(N_DELTA) * VER_M * LOCAL_LIN_V);
            dalloc(&K.rb_gdn_bt,  size_t(N_DELTA) * VER_M * LOCAL_LIN_NV);
            dalloc(&K.rb_gdn_dc,  size_t(N_DELTA) * VER_M * LOCAL_LIN_NV);
            dalloc(&K.rb_gdn_qkv, size_t(N_DELTA) * VER_M * LOCAL_LIN_QKV);
            dalloc(&K.rb_ple_x,   size_t(VER_M) * HCD);
            dalloc(&K.ver_blk_bv, size_t(VER_M) * 64);
            dalloc(&K.ver_blk_bi, size_t(VER_M) * 64);
            dalloc(&K.ver_best_id_d, VER_M);
            dalloc(&K.ver_moe_act_d, size_t(VER_M) * TOP_K * LOCAL_MOE_INTER);
            for (int s = 0; s < MAX_BATCH; ++s) {
                dalloc(&K.slot_delta_S[s],    size_t(N_DELTA) * LOCAL_LIN_NV * 128 * 128);
                dalloc(&K.slot_delta_conv[s], size_t(N_DELTA) * 3 * LOCAL_LIN_QKV);
                dalloc(&K.slot_ple_conv[s],   size_t(PLE_STATE) * HCD);
            }
            dalloc(&K.batch_logits_d, size_t(VER_M > MAX_BATCH ? VER_M : MAX_BATCH) * LOCAL_VOCAB);
            dalloc(&K.topk_d, size_t(VER_M) * QZ_TOPK_NB * QZ_TOPK);
            dalloc(&K.ver_args_d, 1);
            if (c == 0) {
                (void) hipHostMalloc((void **) &K.ver_best_id_h, VER_M * sizeof(int32_t));
                for (int ti = 0; ti < 3; ++ti) {
                    dalloc(&K.ver_tap_h_d[ti], size_t(VER_M) * D);
                    K.cy_args_h.tap_h_d[ti] = K.ver_tap_h_d[ti];
                }
                (void) hipMemcpy(K.cy_args_d, &K.cy_args_h, sizeof(K.cy_args_h), hipMemcpyHostToDevice);
            }

            auto & V = K.ver_args_h;
            V = {};
            V.cy           = K.cy_args_d;
            V.h_d          = K.h_d;
            V.h_norm_d     = K.h_norm_d;
            V.qx_v         = K.qx_v;
            V.qx_s         = K.qx_s;
            V.x_d          = K.x_d;
            V.inj_part_d   = K.inj_part_d;
            V.qkv_d        = K.qkv_d;
            V.z_d          = K.z_d;
            V.a_d          = K.a_d;
            V.b_d          = K.b_d;
            V.attn_out_d   = K.attn_out_d;
            V.k_tmp_d      = K.k_tmp_d;
            V.v_tmp_d      = K.v_tmp_d;
            V.idx_qk_d     = K.idx_qk_d;
            V.iq_d         = K.iq_d;
            V.q_tmp_d      = K.q_tmp_d;
            V.gate_tmp_d   = K.gate_tmp_d;
            V.blk_scores_d = K.blk_scores_d;
            V.sel_blks_d   = K.sel_blks_d;
            V.attn_part_o  = K.attn_part_o;
            V.attn_part_m  = K.attn_part_m;
            V.attn_part_l  = K.attn_part_l;
            V.router_d     = K.router_d;
            V.moe_act_d    = K.ver_moe_act_d;
            V.sh_g_d       = K.sh_g_d;
            V.sh_u_d       = K.sh_u_d;
            V.sh_out_d     = K.sh_out_d;
            V.sh_gate_s_d  = K.sh_gate_s_d;
            V.y_d          = K.y_d;
            V.ple_emb_d    = K.ple_emb_d;
            V.ple_key_d    = K.ple_key_d;
            V.ple_val_d    = K.ple_val_d;
            V.ple_gv_d     = K.ple_gv_d;
            V.blk_best_v   = K.ver_blk_bv;
            V.blk_best_i   = K.ver_blk_bi;
            V.best_id_d    = K.ver_best_id_d;
            for (int ti = 0; ti < 3; ++ti) V.tap_h_d[ti] = (c == 0) ? K.ver_tap_h_d[ti] : nullptr;
            V.rb_gdn_q     = K.rb_gdn_q;
            V.rb_gdn_k     = K.rb_gdn_k;
            V.rb_gdn_v     = K.rb_gdn_v;
            V.rb_gdn_bt    = K.rb_gdn_bt;
            V.rb_gdn_dc    = K.rb_gdn_dc;
            V.rb_gdn_qkv   = K.rb_gdn_qkv;
            V.rb_ple_x     = K.rb_ple_x;
            V.max_blks     = max_blks;
            kv_slot_vram_cap     = kv_vram_cap / MAX_BATCH;
            kv_slot_vram_mask    = kv_slot_vram_cap - 1;
            kv_slot_host_stride  = use_dhisparse ? ((KV_MAX_PAGES / MAX_BATCH) * KV_PAGE_TOKS) : kv_slot_vram_cap;
            blk_slot_stride      = max_blks / MAX_BATCH;
            idx_slot_ring_stride = IDX_K_RING / MAX_BATCH;
            for (int s = 0; s < MAX_BATCH; ++s) {
                V.slot_delta_S[s]    = K.slot_delta_S[s];
                V.slot_delta_conv[s] = K.slot_delta_conv[s];
                V.slot_ple_conv[s]   = K.slot_ple_conv[s];
            }
            V.batch_logits_d       = K.batch_logits_d;
            V.kv_slot_vram_cap     = kv_slot_vram_cap;
            V.kv_slot_vram_mask    = kv_slot_vram_mask;
            V.kv_slot_host_stride  = kv_slot_host_stride;
            V.blk_slot_stride      = blk_slot_stride;
            V.idx_slot_ring_stride = idx_slot_ring_stride;
            (void) hipMemcpy(K.ver_args_d, &V, sizeof(V), hipMemcpyHostToDevice);

            const qz_resident_kernel rks[7] = {
                { (const void *) k_ag_verify_cycle_m<2, false>, 0, "k_ag_verify_cycle_m<2,false>" },
                { (const void *) k_ag_verify_cycle_m<3, false>, 0, "k_ag_verify_cycle_m<3,false>" },
                { (const void *) k_ag_verify_cycle_m<4, false>, 0, "k_ag_verify_cycle_m<4,false>" },
                { (const void *) k_ag_verify_cycle_m<1, true>,  0, "k_ag_verify_cycle_m<1,true>"  },
                { (const void *) k_ag_verify_cycle_m<2, true>,  0, "k_ag_verify_cycle_m<2,true>"  },
                { (const void *) k_ag_verify_cycle_m<3, true>,  0, "k_ag_verify_cycle_m<3,true>"  },
                { (const void *) k_ag_verify_cycle_m<4, true>,  0, "k_ag_verify_cycle_m<4,true>"  },
            };
            if (!qz_resident(K.dev, rks, 7, K.ncu, AG_CY_T)) return false;

            dalloc(&K.vg_params_d, 1);
            (void) hipHostMalloc((void **) &K.vg_params_h, sizeof(ag_vg_params));
            dalloc(&K.vg_qv,      size_t(VER_M) * D);
            dalloc(&K.vg_qs,      size_t(VER_M) * 96);
            dalloc(&K.vg_moe_ids, size_t(VER_M) * TOP_K);
            dalloc(&K.vg_moe_wts, size_t(VER_M) * TOP_K);
            dalloc(&K.vg_dedup_d, 1);
            dalloc(&K.vg_lm_bv,   size_t(VER_M) * AG_DG_LM_BLKS);
            dalloc(&K.vg_lm_bi,   size_t(VER_M) * AG_DG_LM_BLKS);
            dalloc(&K.vg_ar_cnt1, VER_M);
            dalloc(&K.vg_ar_cnt2, VER_M);
            (void) hipMemset(K.vg_ar_cnt1, 0, size_t(VER_M) * sizeof(unsigned int));
            (void) hipMemset(K.vg_ar_cnt2, 0, size_t(VER_M) * sizeof(unsigned int));
        }
        return true;
    }

    bool use_ver_graph = true;
    bool vg_p2p_bf16 = false;

    template <int M>
    void emit_verify_layer_range(int c, bool is_sparse, int l_start, int l_end, int & xs_off, int & di) {
        auto & K = C[c];
        const ag_ver_args * V = K.ver_args_d;
        const ag_vg_params * P = K.vg_params_d;
        const bool vg_prof = (c == 0 && K.dg_prof_d != nullptr);
        auto tick = [&](int b) {
            if (vg_prof) k_ag_dg_ptick<<<1, 64, 0, K.st>>>(K.dg_prof_d, b);
        };
        auto m_tick = [&](int b) {
            if (vg_prof) k_ag_dg_ptick<<<1, 64, 0, K.st>>>(K.dg_prof_d, b);
        };
        auto emit_hc_down_q = [&](int l_idx, int sub_idx, int grid_n) {
            if (dg_q4_hc) k_ag_vg_hc_down_s32<M, true><<<grid_n, 256, 0, K.st>>>(V, K.dg_rep_d, l_idx, sub_idx, K.dg_qkv_part);
            else          k_ag_vg_hc_down_s32<M, false><<<grid_n, 256, 0, K.st>>>(V, K.dg_rep_d, l_idx, sub_idx, K.dg_qkv_part);
        };
        auto emit_hc_up_q = [&](int l_idx, int sub_idx, int tap_slot) {
            if (dg_q4_hc) k_ag_vg_hc_up_s32<M, true><<<D / 32, 256, 0, K.st>>>(V, K.dg_rep_d, l_idx, sub_idx, tap_slot, K.dg_qkv_part, K.vg_qv, K.vg_qs);
            else          k_ag_vg_hc_up_s32<M, false><<<D / 32, 256, 0, K.st>>>(V, K.dg_rep_d, l_idx, sub_idx, tap_slot, K.dg_qkv_part, K.vg_qv, K.vg_qs);
        };

        for (int l = l_start; l < l_end; ++l) {
            if (l == PLE_LAYER && ple_store.enabled) {
                k_ag_vg_quant_2560<M><<<M * 10, 64, 0, K.st>>>(K.ple_emb_d, K.vg_qv, K.vg_qs);
                k_ag_vg_ple_gemv<M><<<(HCD + D) / 4, 256, 0, K.st>>>(V, K.vg_qv, K.vg_qs);
                k_ag_vg_ple_apply_prenorm<M><<<4, 512, 0, K.st>>>(V);
            }
            if (df2.enabled) {
                const int df_t = ag_df_tap_index(l, df2.tap_shift);
                if (df_t >= 0) k_ag_df_tap_mean<<<M * 10, 256, 0, K.st>>>(K.h_d, df2.C[c].local_taps_d, df_t, M);
            }

            // Sub-block 0: Attention HC Read
            const int tap0 = (l == 3) ? 0 : ((l == 29) ? 1 : -1);
            emit_hc_down_q(l, 0, 80 + HC);
            tick(0);
            emit_hc_up_q(l, 0, tap0);
            tick(1);

            if (!is_global_layer(l)) {
                constexpr int TOT_DN = LOCAL_LIN_QKV + LOCAL_LIN_V + 2 * LOCAL_LIN_NV;
                k_ag_vg_gdn_inproj<M><<<TOT_DN / 4, 256, 0, K.st>>>(V, l, K.vg_qv, K.vg_qs);
                k_ag_vg_gdn_recur<M><<<4 * LOCAL_LIN_NV, 512, 0, K.st>>>(V, l, di);
                k_ag_vg_gdn_conv_norm_q8<M><<<LOCAL_LIN_NV, 256, 0, K.st>>>(V, l, di, K.vg_qv, K.vg_qs);
                k_ag_vg_gemv_1536<M><<<D / 4, 256, 0, K.st>>>(V, l, K.vg_qv, K.vg_qs);
                tick(2);
                ++di;
            } else {
                const int qsa_rows = LOCAL_NQ * 2 * HD + 2 * HD + (is_sparse ? ((IDX_H + 1) * IDX_D) : IDX_D);
                k_ag_vg_qsa_qkv<M><<<qsa_rows / 4, 256, 0, K.st>>>(V, P, l, K.vg_qv, K.vg_qs);
                k_ag_vg_qsa_norm_rope<M><<<is_sparse ? (LOCAL_NQ + 2 + IDX_H) : (LOCAL_NQ + 2), 512, 0, K.st>>>(V, P, l);
                if (is_sparse) {
                    k_ag_vg_qsa_sparse_score<M><<<K.ncu, 512, 0, K.st>>>(V, P, l);
                    k_ag_vg_qsa_sparse_topk<M><<<M, 512, 0, K.st>>>(V, P);
                }
                k_ag_vg_qsa_flash<M><<<K.ncu * M, 512, 0, K.st>>>(V, P, l, K.ncu);
                k_ag_vg_qsa_reduce_q8<M><<<M * LOCAL_NQ, 256, 0, K.st>>>(V, K.ncu, K.vg_qv, K.vg_qs);
                k_ag_vg_gemv_1536<M><<<D / 4, 256, 0, K.st>>>(V, l, K.vg_qv, K.vg_qs);
                tick(3);
            }

            if (vg_p2p_bf16) k_ag_vg_ar_c3c2_only<M, true><<<4, 256, 0, K.st>>>(V, P, K.vg_ar_cnt1, K.vg_ar_cnt2, xs_off++, 0, K.dg_c3);
            else             k_ag_vg_ar_c3c2_only<M, false><<<4, 256, 0, K.st>>>(V, P, K.vg_ar_cnt1, K.vg_ar_cnt2, xs_off++, 0, K.dg_c3);
            k_ag_vg_inject_prenorm_m<M><<<M * 4, 512, 0, K.st>>>(V, l, 1);
            tick(5);

            // Sub-block 1: MLP HC Read
            emit_hc_down_q(l, 1, 80 + HC);
            tick(0);
            emit_hc_up_q(l, 1, -1);
            tick(1);

            k_ag_vg_moe_router_sh<M><<<(N_EXP + 2 * LOCAL_SH_INTER) / 4 + 1, 256, 0, K.st>>>(V, l, K.vg_qv, K.vg_qs);
            m_tick(10);
            k_ag_vg_moe_topk_dedup<M><<<1, 512, 0, K.st>>>(V, K.vg_moe_ids, K.vg_moe_wts, K.vg_dedup_d);
            m_tick(11);
            k_ag_vg_moe_gu_dedup<M><<<M * TOP_K * 10, 256, 0, K.st>>>(V, l, K.vg_dedup_d, K.vg_qv, K.vg_qs);
            m_tick(12);
            k_ag_vg_moe_act_q8<M><<<M * 4, 128, 0, K.st>>>(V, K.moe_act_qv, K.moe_act_qs);
            m_tick(13);
            k_ag_vg_moe_down_dedup<M><<<720, 128, 0, K.st>>>(V, l, K.vg_moe_wts, K.vg_dedup_d, K.moe_act_qv, K.moe_act_qs, K.moe_slot_out_d);
            m_tick(14);
            k_ag_vg_moe_down_reduce<M><<<M * 10, 256, 0, K.st>>>(V, K.moe_slot_out_d);
            m_tick(15);
            tick(4);

            const int next_l = (l + 1 == NL) ? -1 : ((l + 1 == PLE_LAYER && ple_store.enabled) ? -2 : (l + 1));
            if (vg_p2p_bf16) k_ag_vg_ar_c3c2_only<M, true><<<4, 256, 0, K.st>>>(V, P, K.vg_ar_cnt1, K.vg_ar_cnt2, xs_off++, 1, K.dg_c3);
            else             k_ag_vg_ar_c3c2_only<M, false><<<4, 256, 0, K.st>>>(V, P, K.vg_ar_cnt1, K.vg_ar_cnt2, xs_off++, 1, K.dg_c3);
            k_ag_vg_inject_prenorm_m<M><<<M * 4, 512, 0, K.st>>>(V, next_l, 0);
            tick(5);
        }
    }

    template <int M>
    bool capture_verify_graph_l0(int c, hipGraphExec_t & out_exec) {
        auto & K = C[c];
        (void) hipSetDevice(K.dev);
        hipGraph_t graph = nullptr;
        if (hipStreamBeginCapture(K.st, hipStreamCaptureModeRelaxed) != hipSuccess) return false;
        const bool vg_prof = (c == 0 && K.dg_prof_d != nullptr);
        if (vg_prof) k_ag_dg_ptick<<<1, 64, 0, K.st>>>(K.dg_prof_d, -1);
        k_ag_vg_emb_prenorm<M><<<M * 4, 512, 0, K.st>>>(K.ver_args_d, K.vg_params_d);
        int xs_off = 0, di = 0;
        emit_verify_layer_range<M>(c, false, 0, 1, xs_off, di);
        if (hipStreamEndCapture(K.st, &graph) != hipSuccess || !graph ||
            hipGraphInstantiate(&out_exec, graph, nullptr, nullptr, 0) != hipSuccess) {
            if (graph) (void) hipGraphDestroy(graph);
            return false;
        }
        (void) hipGraphDestroy(graph);
        return true;
    }

    template <int M>
    bool capture_verify_graph_m(int c, bool is_sparse, hipGraphExec_t & out_exec) {
        auto & K = C[c];
        (void) hipSetDevice(K.dev);
        hipGraph_t graph = nullptr;
        if (hipStreamBeginCapture(K.st, hipStreamCaptureModeRelaxed) != hipSuccess) return false;
        const ag_ver_args * V = K.ver_args_d;
        const ag_vg_params * P = K.vg_params_d;
        const bool vg_prof = (c == 0 && K.dg_prof_d != nullptr);
        auto tick = [&](int b) {
            if (vg_prof) k_ag_dg_ptick<<<1, 64, 0, K.st>>>(K.dg_prof_d, b);
        };
        int xs_off = 2;
        int di = is_global_layer(0) ? 0 : 1;
        emit_verify_layer_range<M>(c, is_sparse, 1, NL, xs_off, di);

        // Final HC Mixer + Weight-Shared LM Head + P2P Argmax
        if (dg_q4_hc) {
            k_ag_vg_hc_down_s32<M, true><<<80, 256, 0, K.st>>>(V, K.dg_rep_d, -1, 0, K.dg_qkv_part);
            tick(0);
            k_ag_vg_hc_up_s32<M, true><<<D / 32, 256, 0, K.st>>>(V, K.dg_rep_d, -1, 0, 2, K.dg_qkv_part, K.vg_qv, K.vg_qs);
        } else {
            k_ag_vg_hc_down_s32<M, false><<<80, 256, 0, K.st>>>(V, K.dg_rep_d, -1, 0, K.dg_qkv_part);
            tick(0);
            k_ag_vg_hc_up_s32<M, false><<<D / 32, 256, 0, K.st>>>(V, K.dg_rep_d, -1, 0, 2, K.dg_qkv_part, K.vg_qv, K.vg_qs);
        }
        tick(1);
        k_ag_vg_lm_head<M><<<AG_DG_LM_BLKS, 256, 0, K.st>>>(V, P, K.vg_qv, K.vg_qs, K.vg_lm_bv, K.vg_lm_bi);
        k_ag_vg_argmax_p2p<M><<<1, 256, 0, K.st>>>(V, P, K.vg_lm_bv, K.vg_lm_bi);
        tick(6);

        if (hipStreamEndCapture(K.st, &graph) != hipSuccess || !graph ||
            hipGraphInstantiate(&out_exec, graph, nullptr, nullptr, 0) != hipSuccess) {
            if (graph) (void) hipGraphDestroy(graph);
            return false;
        }
        (void) hipGraphDestroy(graph);
        return true;
    }

    bool init_verify_graph() {
        use_ver_graph = (qz_env_int("QZ_AGNES_VER_GRAPH", 1) != 0) && (df2.enabled || mtp.enabled);
        vg_p2p_bf16 = qz_env_on("QZ_AGNES_P2P_BF16");
        if (!use_ver_graph) return true;
        const bool df_dyn = (qz_env_int("QZ_AGNES_DF_DYN", 1) != 0);
        const int df_m = qz_env_int("QZ_AGNES_DFLASH2_M", 8);
        const int target_m = df2.enabled ? ((df_m == 2 || df_m == 4 || df_m == 6 || df_m == 8) ? df_m : 8)
                                         : std::max(2, std::min(3, qz_env_int("QZ_AGNES_MTP_M", 3)));
        std::atomic<bool> ok{true};
        std::thread ts[TP];
        for (int c = 0; c < TP; ++c) {
            ts[c] = std::thread([&, c]() {
                bool r = true;
                if (df2.enabled && df_dyn) {
                    // Capture split L0 + L1..55 graphs for M = 2, 4, 8 (enables Layer-0 / SSD-PLE overlap!)
                    r = capture_verify_graph_l0<2>(c, C[c].ver_graph_l0[2]) &&
                        capture_verify_graph_m<2>(c, false, C[c].ver_graph_dense[2]) &&
                        capture_verify_graph_m<2>(c, true,  C[c].ver_graph_sparse[2]) &&
                        capture_verify_graph_l0<4>(c, C[c].ver_graph_l0[4]) &&
                        capture_verify_graph_m<4>(c, false, C[c].ver_graph_dense[4]) &&
                        capture_verify_graph_m<4>(c, true,  C[c].ver_graph_sparse[4]) &&
                        capture_verify_graph_l0<8>(c, C[c].ver_graph_l0[8]) &&
                        capture_verify_graph_m<8>(c, false, C[c].ver_graph_dense[8]) &&
                        capture_verify_graph_m<8>(c, true,  C[c].ver_graph_sparse[8]);
                } else if (target_m == 8) {
                    r = capture_verify_graph_l0<8>(c, C[c].ver_graph_l0[8]) &&
                        capture_verify_graph_m<8>(c, false, C[c].ver_graph_dense[8]) &&
                        capture_verify_graph_m<8>(c, true,  C[c].ver_graph_sparse[8]);
                } else if (target_m == 6) {
                    r = capture_verify_graph_l0<6>(c, C[c].ver_graph_l0[6]) &&
                        capture_verify_graph_m<6>(c, false, C[c].ver_graph_dense[6]) &&
                        capture_verify_graph_m<6>(c, true,  C[c].ver_graph_sparse[6]);
                } else if (target_m == 4) {
                    r = capture_verify_graph_l0<4>(c, C[c].ver_graph_l0[4]) &&
                        capture_verify_graph_m<4>(c, false, C[c].ver_graph_dense[4]) &&
                        capture_verify_graph_m<4>(c, true,  C[c].ver_graph_sparse[4]);
                } else if (target_m == 3) {
                    r = capture_verify_graph_l0<3>(c, C[c].ver_graph_l0[3]) &&
                        capture_verify_graph_m<3>(c, false, C[c].ver_graph_dense[3]) &&
                        capture_verify_graph_m<3>(c, true,  C[c].ver_graph_sparse[3]);
                } else {
                    r = capture_verify_graph_l0<2>(c, C[c].ver_graph_l0[2]) &&
                        capture_verify_graph_m<2>(c, false, C[c].ver_graph_dense[2]) &&
                        capture_verify_graph_m<2>(c, true,  C[c].ver_graph_sparse[2]);
                }
                if (!r) {
                    fprintf(stderr, "agnes: verify hipGraph(M=%d) capture failed on card %d\n", target_m, c);
                    ok.store(false);
                }
            });
        }
        for (int c = 0; c < TP; ++c) ts[c].join();
        if (!ok.load()) { use_ver_graph = false; return true; }
        if (df2.enabled && df_dyn) {
            fprintf(stderr, "agnes: captured split L0+Rest HIP-Graph verify engines (M=2,4,8 dense+sparse, p2p4=M<=4) on all %d cards!\n", TP);
        } else {
            fprintf(stderr, "agnes: captured split L0+Rest HIP-Graph verify engine (M=%d dense+sparse, p2p4=M<=4) on all %d cards!\n", target_m, TP);
        }
        return true;
    }

    void save_live_to_slot(int s) {
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            k_ag_mtp_snap_state<<<N_DELTA * LOCAL_LIN_NV + 1, 256, 0, K.st>>>(
                K.cy_args_d, K.slot_delta_S[s], K.slot_delta_conv[s], K.slot_ple_conv[s]
            );
        }
        slot_ple_prev[s][0] = ple_store.prev_tok[0];
        slot_ple_prev[s][1] = ple_store.prev_tok[1];
    }

    // Multi-Slot Batched Decode Step for B in {1, 2, 3, 4} independent concurrent streams!
    void batch_decode_step(const int * slots, const int32_t * toks, const int * poss, int B,
                           int32_t * out_winners, bool want_logits, std::vector<float> * out_logits) {
        for (int m = 0; m < B; ++m) {
            const int hb = slots[m] * kv_slot_host_stride;
            ensure_kv_pages(hb + poss[m], hb + poss[m] + 1);
        }
        const unsigned int base_seq = ar_seq;
        const unsigned int cur_hm   = hm_seq;
        ar_seq += unsigned(NL * 2);
        hm_seq += unsigned(B);

        if (ple_store.enabled) {
            for (int m = 0; m < B; ++m) {
                const int s = slots[m];
                ple_store.prev_tok[0] = slot_ple_prev[s][0];
                ple_store.prev_tok[1] = slot_ple_prev[s][1];
                ple_store.lookup_tokens(&toks[m], 1, C[0].ple_dec_h + size_t(m) * D);
                slot_ple_prev[s][0] = ple_store.prev_tok[0];
                slot_ple_prev[s][1] = ple_store.prev_tok[1];
            }
        }

        const int32_t t0 = toks[0], t1 = (B > 1) ? toks[1] : 0, t2 = (B > 2) ? toks[2] : 0, t3 = (B > 3) ? toks[3] : 0;
        const int p0 = poss[0], p1 = (B > 1) ? poss[1] : 0, p2 = (B > 2) ? poss[2] : 0, p3 = (B > 3) ? poss[3] : 0;
        const int s0 = slots[0], s1 = (B > 1) ? slots[1] : 0, s2 = (B > 2) ? slots[2] : 0, s3 = (B > 3) ? slots[3] : 0;
        const int wl = want_logits ? 1 : 0;

        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            if (ple_store.enabled) {
                (void) hipMemcpyAsync(K.ple_emb_d, C[0].ple_dec_h, size_t(B) * D * sizeof(float), hipMemcpyHostToDevice, K.st);
            }
            (void) hipMemsetAsync(K.bst, 0, sizeof(qz_barrier_state), K.st);
            if (B == 1) {
                hipLaunchKernelGGL((k_ag_verify_cycle_m<1, true>), dim3(K.ncu), dim3(AG_CY_T), 0, K.st,
                                   K.bst, K.ver_args_d, t0, t1, t2, t3, p0, base_seq, cur_hm, p1, p2, p3, s0, s1, s2, s3, wl);
            } else if (B == 2) {
                hipLaunchKernelGGL((k_ag_verify_cycle_m<2, true>), dim3(K.ncu), dim3(AG_CY_T), 0, K.st,
                                   K.bst, K.ver_args_d, t0, t1, t2, t3, p0, base_seq, cur_hm, p1, p2, p3, s0, s1, s2, s3, wl);
            } else if (B == 3) {
                hipLaunchKernelGGL((k_ag_verify_cycle_m<3, true>), dim3(K.ncu), dim3(AG_CY_T), 0, K.st,
                                   K.bst, K.ver_args_d, t0, t1, t2, t3, p0, base_seq, cur_hm, p1, p2, p3, s0, s1, s2, s3, wl);
            } else {
                hipLaunchKernelGGL((k_ag_verify_cycle_m<4, true>), dim3(K.ncu), dim3(AG_CY_T), 0, K.st,
                                   K.bst, K.ver_args_d, t0, t1, t2, t3, p0, base_seq, cur_hm, p1, p2, p3, s0, s1, s2, s3, wl);
            }
        }

        if (want_logits && out_logits) {
            out_logits->resize(size_t(B) * VOCAB);
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                (void) hipStreamSynchronize(K.st);
                for (int m = 0; m < B; ++m) {
                    (void) hipMemcpy(out_logits->data() + size_t(m) * VOCAB + size_t(c) * LOCAL_VOCAB,
                                     K.batch_logits_d + size_t(m) * LOCAL_VOCAB,
                                     LOCAL_VOCAB * sizeof(float), hipMemcpyDeviceToHost);
                }
            }
        }
        (void) hipSetDevice(C[0].dev);
        (void) hipMemcpyAsync(C[0].ver_best_id_h, C[0].ver_best_id_d, size_t(B) * sizeof(int32_t), hipMemcpyDeviceToHost, C[0].st);
        for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(C[c].st); }
        for (int m = 0; m < B; ++m) out_winners[m] = C[0].ver_best_id_h[m];
    }

    void get_streams(hipStream_t sts[TP]) const {
        for (int c = 0; c < TP; ++c) sts[c] = C[c].st;
    }

    int verify_m_and_rollback(const int32_t * toks, int M, int32_t * out_winners,
                              qz_sampler * smp = nullptr, int64_t key0 = 0,
                              bool ple_anchor_preloaded = false) {
        const int pos0 = cur_pos;
        ensure_kv_pages(pos0, pos0 + M);
        const unsigned int base_seq = ar_seq;
        const unsigned int cur_hm   = hm_seq;
        ar_seq += unsigned(NL * 2);
        hm_seq += unsigned(M);

        // 1. Snapshot hybrid recurrent states (0.05 ms D2D!) + PLE prev_tok[2]
        const int32_t snap_ple_prev[2] = { ple_store.prev_tok[0], ple_store.prev_tok[1] };
        const auto t_v0 = std::chrono::steady_clock::now();
        const bool run_vg = use_ver_graph && (M <= VER_M) && (C[0].ver_graph_dense[M] != nullptr);
        const bool is_sparse = (((pos0 + M) / IDX_COMP) > IDX_TOPK);

        // Bottleneck B5 fix: overlap SSD PLE lookup for toks[1..M-1] with GPU snap_state + Layer 0!
        std::future<void> ple_tail_fut;
        if (ple_store.enabled) {
            if (run_vg) {
                if (ple_anchor_preloaded) {
                    if (M > 1) {
                        const int32_t p1 = snap_ple_prev[1];
                        const int32_t a0 = toks[0];
                        ple_tail_fut = std::async(std::launch::async, [this, toks, M, p1, a0]() {
                            ple_store.lookup_tokens_with_prev(toks + 1, M - 1, C[0].ple_dec_h + D, p1, a0);
                        });
                    }
                    ple_store.prev_tok[0] = (M >= 2) ? toks[M - 2] : snap_ple_prev[1];
                    ple_store.prev_tok[1] = toks[M - 1];
                } else {
                    const int32_t p0 = snap_ple_prev[0], p1 = snap_ple_prev[1];
                    ple_tail_fut = std::async(std::launch::async, [this, toks, M, p0, p1]() {
                        ple_store.lookup_tokens_with_prev(toks, M, C[0].ple_dec_h, p0, p1);
                    });
                    ple_store.prev_tok[0] = (M >= 2) ? toks[M - 2] : snap_ple_prev[1];
                    ple_store.prev_tok[1] = toks[M - 1];
                }
            } else {
                if (ple_anchor_preloaded) {
                    if (M > 1) ple_store.lookup_tokens_with_prev(toks + 1, M - 1, C[0].ple_dec_h + D, snap_ple_prev[1], toks[0]);
                    ple_store.prev_tok[0] = (M >= 2) ? toks[M - 2] : snap_ple_prev[1];
                    ple_store.prev_tok[1] = toks[M - 1];
                } else {
                    ple_store.lookup_tokens(toks, M, C[0].ple_dec_h);
                }
            }
        }
        const auto t_v1 = std::chrono::steady_clock::now();

        const int32_t t0 = toks[0], t1 = (M > 1) ? toks[1] : 0, t2 = (M > 2) ? toks[2] : 0, t3 = (M > 3) ? toks[3] : 0;
        if (run_vg) {
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                k_ag_mtp_snap_state<<<N_DELTA * LOCAL_LIN_NV + 1, 256, 0, K.st>>>(
                    K.cy_args_d, K.snap_delta_S, K.snap_delta_conv, K.snap_ple_conv
                );
                for (int m = 0; m < M; ++m) K.vg_params_h->toks[m] = toks[m];
                for (int m = M; m < VER_M; ++m) K.vg_params_h->toks[m] = 0;
                K.vg_params_h->pos0        = pos0;
                K.vg_params_h->base_xs     = base_seq;
                K.vg_params_h->hm_seq      = cur_hm;
                K.vg_params_h->want_logits = smp ? 1 : 0;
                (void) hipMemcpyAsync(K.vg_params_d, K.vg_params_h, sizeof(ag_vg_params), hipMemcpyHostToDevice, K.st);
                (void) hipGraphLaunch(K.ver_graph_l0[M], K.st);
            }
            if (ple_tail_fut.valid()) ple_tail_fut.get();
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                if (ple_store.enabled) {
                    (void) hipMemcpyAsync(K.ple_emb_d, C[0].ple_dec_h, size_t(M) * D * sizeof(float), hipMemcpyHostToDevice, K.st);
                }
                (void) hipGraphLaunch(is_sparse ? K.ver_graph_sparse[M] : K.ver_graph_dense[M], K.st);
                if (smp) {
                    qz_topk_rows<<<dim3(QZ_TOPK_NB, M), 256, 0, K.st>>>(
                        K.batch_logits_d, LOCAL_VOCAB, c * LOCAL_VOCAB, K.topk_d
                    );
                }
            }
        } else {
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                k_ag_mtp_snap_state<<<N_DELTA * LOCAL_LIN_NV + 1, 256, 0, K.st>>>(
                    K.cy_args_d, K.snap_delta_S, K.snap_delta_conv, K.snap_ple_conv
                );
                if (ple_store.enabled) {
                    (void) hipMemcpyAsync(K.ple_emb_d, C[0].ple_dec_h, size_t(M) * D * sizeof(float), hipMemcpyHostToDevice, K.st);
                }
                (void) hipMemsetAsync(K.bst, 0, sizeof(qz_barrier_state), K.st);
                if (M == 2) {
                    hipLaunchKernelGGL(k_ag_verify_cycle_m<2>, dim3(K.ncu), dim3(AG_CY_T), 0, K.st,
                                       K.bst, K.ver_args_d, t0, t1, t2, t3, pos0, base_seq, cur_hm);
                } else if (M == 3) {
                    hipLaunchKernelGGL(k_ag_verify_cycle_m<3>, dim3(K.ncu), dim3(AG_CY_T), 0, K.st,
                                       K.bst, K.ver_args_d, t0, t1, t2, t3, pos0, base_seq, cur_hm);
                } else {
                    hipLaunchKernelGGL(k_ag_verify_cycle_m<4>, dim3(K.ncu), dim3(AG_CY_T), 0, K.st,
                                       K.bst, K.ver_args_d, t0, t1, t2, t3, pos0, base_seq, cur_hm);
                }
            }
        }

        if (smp) {
            smp->ncard = TP;
            smp->key0 = key0;
            const size_t n_cand = size_t(M) * QZ_TOPK_NB * QZ_TOPK;
            for (int c = 0; c < TP; ++c) {
                (void) hipSetDevice(C[c].dev);
                smp->tk[c].resize(n_cand);
                (void) hipMemcpyAsync(smp->tk[c].data(), C[c].topk_d, n_cand * sizeof(float2), hipMemcpyDeviceToHost, C[c].st);
            }
            for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(C[c].st); }
            for (int m = 0; m < M; ++m) out_winners[m] = smp->sample_row(m);
        } else {
            (void) hipSetDevice(C[0].dev);
            (void) hipMemcpyAsync(C[0].ver_best_id_h, C[0].ver_best_id_d, size_t(M) * sizeof(int32_t), hipMemcpyDeviceToHost, C[0].st);
            for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(C[c].st); }
            for (int m = 0; m < M; ++m) out_winners[m] = C[0].ver_best_id_h[m];
        }
        const auto t_v2 = std::chrono::steady_clock::now();

        // 2. Exact acceptance check (greedy OR keyed Gumbel-max lossless sampling!)
        int n_acc = 1;
        while (n_acc < M && out_winners[n_acc - 1] == toks[n_acc]) ++n_acc;

        // 3. Exact 0.15 ms Hybrid-State Rollback if n_acc < M!
        if (n_acc < M) {
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                k_ag_mtp_rollback_gdn<<<N_DELTA * 4 * LOCAL_LIN_NV, 512, 0, K.st>>>(
                    K.snap_delta_S, K.snap_delta_conv, K.cy_args_d,
                    K.rb_gdn_q, K.rb_gdn_k, K.rb_gdn_v, K.rb_gdn_bt, K.rb_gdn_dc, K.rb_gdn_qkv, n_acc
                );
                if (ple_store.enabled) {
                    k_ag_mtp_rollback_ple<<<HCD / 256, 256, 0, K.st>>>(
                        K.snap_ple_conv, K.ple_conv_state, K.rb_ple_x, n_acc
                    );
                }
            }
            for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(C[c].st); }
            // Restore exact PLE n-gram prev_tok[2] to post-n_acc tokens
            if (n_acc == 1) {
                ple_store.prev_tok[0] = snap_ple_prev[1];
                ple_store.prev_tok[1] = toks[0];
            } else {
                ple_store.prev_tok[0] = toks[n_acc - 2];
                ple_store.prev_tok[1] = toks[n_acc - 1];
            }
        }
        const auto t_v3 = std::chrono::steady_clock::now();
        if (qz_env_on("QZ_AGNES_PROF") && (pos0 % 32 < VER_M)) {
            const double sv_ms = std::chrono::duration<double, std::milli>(t_v2 - t_v1).count();
            fprintf(stderr, "  verify_m%d breakdown pos=%d n_acc=%d: ple=%.2f ms, snap+ver=%.2f ms, rb=%.2f ms\n",
                    M, pos0, n_acc,
                    std::chrono::duration<double, std::milli>(t_v1 - t_v0).count(),
                    sv_ms,
                    std::chrono::duration<double, std::milli>(t_v3 - t_v2).count());
            if (C[0].dg_prof_d && run_vg) {
                uint64_t ph[18] = {};
                (void) hipSetDevice(C[0].dev);
                (void) hipMemcpy(ph, C[0].dg_prof_d, 16 * sizeof(uint64_t), hipMemcpyDeviceToHost);
                const double s = (ph[7] > 0) ? (sv_ms / double(ph[7])) : 0.0;
                const double moe_tot = (ph[10] + ph[11] + ph[12] + ph[13] + ph[14] + ph[15]) * s;
                fprintf(stderr, "    vg(%d) phases: hc_dn=%.2f hc_up=%.2f gdn=%.2f qsa=%.2f moe=%.2f [rtr=%.2f tk=%.2f gu=%.2f act=%.2f dn=%.2f red=%.2f] p2p=%.2f lm=%.2f ms\n",
                        M, ph[0]*s, ph[1]*s, ph[2]*s, ph[3]*s, moe_tot,
                        ph[10]*s, ph[11]*s, ph[12]*s, ph[13]*s, ph[14]*s, ph[15]*s,
                        ph[5]*s, ph[6]*s);
            }
        }
        if (df2.enabled) {
            hipStream_t sts[TP];
            get_streams(sts);
            df2.ingest_taps_local(n_acc, pos0, sts);
        }
        cur_pos = pos0 + n_acc;
        pooled_blks = cur_pos / IDX_COMP;
        return n_acc;
    }

    int32_t decode_one_persistent(int32_t id, std::vector<float> * out_logits = nullptr,
                                  qz_sampler * smp = nullptr, int64_t key_idx = 0,
                                  bool ple_preloaded = false) {
        const int pos = cur_pos;
        ensure_kv_pages(pos, pos + 1);
        const unsigned int base_seq = ar_seq;
        const unsigned int cur_hm   = hm_seq;
        const uint32_t     cur_sb   = sb_gen;
        ar_seq += unsigned(NL * 2); // 112 exchanges per token
        hm_seq += 1u;
        sb_gen += 1024u;

        const auto t_ple0 = std::chrono::steady_clock::now();
        if (ple_store.enabled) {
            if (ple_preloaded) {
                ple_store.prev_tok[0] = ple_store.prev_tok[1];
                ple_store.prev_tok[1] = id;
            } else {
                ple_store.lookup_tokens(&id, 1, C[0].ple_dec_h);
            }
        }
        const auto t_ple1 = std::chrono::steady_clock::now();

        const bool run_graph = use_dec_graph && !C[0].dec_prof_d;
        const bool is_sparse = (((pos + 1) / IDX_COMP) > IDX_TOPK);
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            if (ple_store.enabled) {
                (void) hipMemcpyAsync(K.ple_emb_d, C[0].ple_dec_h, D * sizeof(float), hipMemcpyHostToDevice, K.st);
            }
            if (run_graph) {
                K.dg_params_h->tok         = id;
                K.dg_params_h->pos         = pos;
                K.dg_params_h->base_xs     = base_seq;
                K.dg_params_h->hm_seq      = cur_hm;
                K.dg_params_h->base_gen    = cur_sb;
                K.dg_params_h->want_logits = (out_logits || smp) ? 1 : 0;
                (void) hipMemcpyAsync(K.dg_params_d, K.dg_params_h, sizeof(ag_dg_params), hipMemcpyHostToDevice, K.st);
                (void) hipGraphLaunch(is_sparse ? K.dec_graph_sparse : K.dec_graph_dense, K.st);
            } else {
                (void) hipMemsetAsync(K.bst, 0, sizeof(qz_barrier_state), K.st);
                hipLaunchKernelGGL(k_ag_decode_cycle, dim3(K.ncu), dim3(AG_CY_T), 0, K.st,
                                   K.bst, K.cy_args_d, id, pos, base_seq, cur_hm);
            }
        }

        cur_pos += 1;
        pooled_blks = cur_pos / IDX_COMP;

        int32_t winner = 0;
        if (smp) {
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                qz_topk_rows<<<dim3(QZ_TOPK_NB, 1), 256, 0, K.st>>>(
                    K.logits_d, LOCAL_VOCAB, c * LOCAL_VOCAB, K.topk_d
                );
            }
            smp->ncard = TP;
            smp->key0 = key_idx;
            constexpr size_t n_cand = size_t(QZ_TOPK_NB) * QZ_TOPK;
            for (int c = 0; c < TP; ++c) {
                (void) hipSetDevice(C[c].dev);
                smp->tk[c].resize(n_cand);
                (void) hipMemcpyAsync(smp->tk[c].data(), C[c].topk_d, n_cand * sizeof(float2), hipMemcpyDeviceToHost, C[c].st);
            }
            for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(C[c].st); }
            winner = smp->sample_row(0);
        } else if (out_logits) {
            out_logits->resize(VOCAB);
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                (void) hipMemcpyAsync(out_logits->data() + c * LOCAL_VOCAB, K.logits_d, LOCAL_VOCAB * sizeof(float), hipMemcpyDeviceToHost, K.st);
                (void) hipStreamSynchronize(K.st);
            }
        } else {
            (void) hipSetDevice(C[0].dev);
            (void) hipMemcpyAsync(C[0].winner_h, C[0].best_id_d, sizeof(int32_t), hipMemcpyDeviceToHost, C[0].st);
            for (int c = 0; c < TP; ++c) {
                (void) hipSetDevice(C[c].dev);
                (void) hipStreamSynchronize(C[c].st);
            }
            winner = *C[0].winner_h;
        }
        if (qz_env_on("QZ_AGNES_PROF") && (pos % 64 == 0)) {
            const auto t_end = std::chrono::steady_clock::now();
            const double ple_ms = std::chrono::duration<double, std::milli>(t_ple1 - t_ple0).count();
            const double gpu_ms = std::chrono::duration<double, std::milli>(t_end - t_ple1).count();
            fprintf(stderr, "agnes prof decode pos=%d: ple=%.2f ms, gpu=%.2f ms (tot=%.2f ms -> %.1f t/s)\n",
                    pos, ple_ms, gpu_ms, ple_ms + gpu_ms, 1000.0 / (ple_ms + gpu_ms));
            if (C[0].dg_prof_d && run_graph) {
                uint64_t ph[10] = {};
                (void) hipSetDevice(C[0].dev);
                (void) hipMemcpy(ph, C[0].dg_prof_d, 8 * sizeof(uint64_t), hipMemcpyDeviceToHost);
                const double s = (ph[7] > 0) ? (gpu_ms / double(ph[7])) : 0.0;
                fprintf(stderr, "  dg breakdown pos=%d: hc_dn=%.2f hc_up=%.2f gdn=%.2f qsa=%.2f moe=%.2f p2p=%.2f lm=%.2f ms\n",
                        pos, ph[0]*s, ph[1]*s, ph[2]*s, ph[3]*s, ph[4]*s, ph[5]*s, ph[6]*s);
            }
            if (C[0].dec_prof_d) {
                uint64_t ph[8] = {};
                (void) hipSetDevice(C[0].dev);
                (void) hipMemcpy(ph, C[0].dec_prof_d, 7 * sizeof(uint64_t), hipMemcpyDeviceToHost);
                const double s = (ph[6] > 0) ? (gpu_ms / double(ph[6])) : 0.0;
                fprintf(stderr, "  decode breakdown pos=%d: hc=%.2f gdn=%.2f qsa=%.2f moe=%.2f p2p=%.2f lm=%.2f ms\n",
                        pos, ph[0]*s, ph[1]*s, ph[2]*s, ph[3]*s, ph[4]*s, ph[5]*s);
            }
        }
        if (df2.enabled) {
            hipStream_t sts[TP];
            get_streams(sts);
            df2.ingest_taps_local(1, pos, sts);
        }
        return winner;
    }

    void launch_pf_allreduce_inject(int N) {
        const unsigned int seq = pf_seq++;
        const int nb = (N >= 16) ? C[0].ncu : 1;
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            const int p1 = c ^ 1, p2 = c ^ 2;
            (void) hipSetDevice(K.dev);
            k_ag_pf_allreduce_2hop_inject<<<nb, 256, 0, K.st>>>(
                K.y_d,
                C[c].xin1, C[p1].xin1, C[c].xin2, C[p2].xin2,
                C[c].pf_xflag1, C[p1].pf_xflag1, C[c].pf_xflag2, C[p2].pf_xflag2,
                K.h_d, K.inj_part_d,
                c, N, card_state::MAX_CHUNK * D, seq
            );
        }
    }

    void launch_pf_sp_rs_inject(int N) {
        const unsigned int seq = pf_seq++;
        const int nb = C[0].ncu;
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            const int p1 = c ^ 1, p2 = c ^ 2;
            (void) hipSetDevice(K.dev);
            k_ag_pf_sp_rs_inject_fp32<<<nb, 256, 0, K.st>>>(
                K.y_d,
                C[c].xin1, C[p1].xin1, C[c].xin2, C[p2].xin2,
                C[c].pf_xflag1, C[p1].pf_xflag1, C[c].pf_xflag2, C[p2].pf_xflag2,
                K.h_d, K.inj_part_d,
                c, N, card_state::MAX_CHUNK * D, seq
            );
        }
    }

    void launch_pf_sp_ag_q8(int N, bool with_moe_meta) {
        const unsigned int seq = pf_seq++;
        const int nb = C[0].ncu;
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            const int p1 = c ^ 1, p2 = c ^ 2;
            (void) hipSetDevice(K.dev);
            k_ag_pf_sp_ag_q8<<<nb, 256, 0, K.st>>>(
                K.qx_v, K.qx_s,
                with_moe_meta ? K.top_ids_d : nullptr,
                with_moe_meta ? K.top_w_d : nullptr,
                with_moe_meta ? K.sh_gate_s_d : nullptr,
                C[c].xin1, C[p1].xin1, C[c].xin2, C[p2].xin2,
                C[c].pf_xflag1, C[p1].pf_xflag1, C[c].pf_xflag2, C[p2].pf_xflag2,
                c, N, card_state::MAX_CHUNK * D, seq
            );
        }
    }

    int32_t forward_chunk(const int32_t * ids, int N, bool compute_logits,
                          std::vector<float> * out_logits = nullptr,
                          const float * pre_ple_h = nullptr,
                          std::future<void> * pre_ple_fut = nullptr,
                          std::function<void()> on_ple_ready = nullptr) {
        if (N == 1 && compute_logits) {
            return decode_one_persistent(ids[0], out_logits);
        }

        const auto t_pf0 = std::chrono::steady_clock::now();
        const int pos0 = cur_pos;
        const int sl = active_batch_slot;
        const int eff_vram_cap  = (sl >= 0) ? kv_slot_vram_cap : kv_vram_cap;
        const int eff_vram_mask = (sl >= 0) ? kv_slot_vram_mask : kv_vram_mask;
        const int eff_vram_base = (sl >= 0) ? (sl * kv_slot_vram_cap) : 0;
        const int eff_host_base = (sl >= 0) ? (sl * kv_slot_host_stride) : 0;
        const int eff_blk_base  = (sl >= 0) ? (sl * blk_slot_stride) : 0;
        const int eff_ring_base = (sl >= 0) ? (sl * idx_slot_ring_stride) : 0;
        const int eff_ring_mask = (sl >= 0) ? (idx_slot_ring_stride - 1) : (IDX_K_RING - 1);
        ensure_kv_pages(eff_host_base + pos0, eff_host_base + pos0 + N);
        const int new_total_blks = (pos0 + N) / IDX_COMP;
        const int n_new_blks = std::max(0, new_total_blks - pooled_blks);
        const int max_blks = (hp.max_ctx + IDX_COMP - 1) / IDX_COMP;
        const bool use_sp = (N >= 64) && (qz_env_int("QZ_AGNES_NO_SP", 0) == 0);
        const int q0[5] = { 0, N / 4, (2 * N) / 4, (3 * N) / 4, N };

        // Launch token embeddings on all 4 GPUs FIRST so Layer 0 overlaps with SSD-PLE lookup!
        for (int c = 0; c < TP; ++c) {
            auto & K = C[c];
            (void) hipSetDevice(K.dev);
            (void) hipMemcpyAsync(K.ids_d, ids, size_t(N) * sizeof(int32_t), hipMemcpyHostToDevice, K.st);
            k_ag_embed_repeat<<<dim3((D + 255) / 256, N), 256, 0, K.st>>>(K.ids_d, K.embed.v, K.embed.s, K.h_d, N);
        }

        // Start async SSD-PLE lookup if not already started by caller
        std::future<void> local_ple_fut;
        const float * ple_host_ptr = pre_ple_h ? pre_ple_h : C[0].ple_emb_h;
        if (ple_store.enabled && !pre_ple_h && !(pre_ple_fut && pre_ple_fut->valid())) {
            local_ple_fut = std::async(std::launch::async, [this, ids, N]() {
                ple_store.lookup_tokens(ids, N, C[0].ple_emb_h);
            });
        }
        double ple_wait_ms = 0.0;

        const bool use_sdma_mb = !compute_logits && (N >= 128) && (qz_env_int("QZ_AGNES_NO_SDMA_MB", 0) == 0);
        if (use_sdma_mb) {
            // Run Layer 0 + Layer 1 PLE across full N, then 2-Microbatch Zero-Bubble Hardware SDMA Ping-Pong on Layers 1..55!
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                const auto & lw0 = K.layers[0];
                (void) hipSetDevice(K.dev);
                launch_hc_slice_pf(K, lw0.attn_hc, 0, N, true, false);
                ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, D, {
                    { lw0.in_proj_qkv.v, lw0.in_proj_qkv.s, K.qkv_d, LOCAL_LIN_QKV, 0, 1.0f },
                    { lw0.in_proj_z.v,   lw0.in_proj_z.s,   K.z_d,   LOCAL_LIN_V,   0, 1.0f },
                    { lw0.in_proj_a.v,   lw0.in_proj_a.s,   K.a_d,   LOCAL_LIN_NV,  0, 1.0f },
                    { lw0.in_proj_b.v,   lw0.in_proj_b.s,   K.b_d,   LOCAL_LIN_NV,  0, 1.0f },
                });
                k_ag_pf_gdn_conv_prep<<<N, 256, 0, K.st>>>(
                    K.qkv_d, K.delta_conv[0], lw0.conv_w, K.a_d, K.b_d, lw0.A_log, lw0.dt_bias,
                    K.gdn_vc_d, K.gdn_qn_d, K.gdn_kn_d, K.gdn_bt_d, K.gdn_dc_d
                );
                k_ag_pf_gdn_commit_conv<<<(LOCAL_LIN_QKV + 255) / 256, 256, 0, K.st>>>(K.qkv_d, K.delta_conv[0], N);
                k_ag_pf_gdn_scan<<<LOCAL_LIN_NV * 32, 64, 0, K.st>>>(
                    K.gdn_qn_d, K.gdn_kn_d, K.gdn_vc_d, K.gdn_bt_d, K.gdn_dc_d, K.delta_S[0], K.attn_out_d, N
                );
                k_ag_pf_gdn_norm_gate_q8<<<dim3(LOCAL_LIN_NV, N), 128, 0, K.st>>>(
                    K.attn_out_d, K.z_d, lw0.lin_norm, K.qx_v, K.qx_s, N, hp.rms_eps
                );
                ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, LOCAL_LIN_V, {
                    { lw0.out_proj.v, lw0.out_proj.s, K.y_d, D, 0, 1.0f },
                });
            }
            launch_pf_allreduce_inject(N);
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                const auto & lw0 = K.layers[0];
                (void) hipSetDevice(K.dev);
                launch_hc_slice_pf(K, lw0.mlp_hc, 0, N, true, true);
                ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, D, {
                    { lw0.router.v,  lw0.router.s,  K.router_d, N_EXP,          0, 1.0f },
                    { lw0.sh_gate.v, lw0.sh_gate.s, K.sh_g_d,   LOCAL_SH_INTER, 0, 1.0f },
                    { lw0.sh_up.v,   lw0.sh_up.s,   K.sh_u_d,   LOCAL_SH_INTER, 0, 1.0f },
                });
                k_ag_router_topk_and_sh_act<<<N, 256, 0, K.st>>>(
                    K.router_d, K.top_ids_d, K.top_w_d, K.sh_g_d, K.sh_u_d, K.sh_qv, K.sh_qs, N
                );
                k_ag_dot_vec<<<N, 256, 0, K.st>>>(K.x_d, lw0.sh_gate_vec, K.sh_gate_s_d, N);
                launch_moe_grouped_3b_pf(K, lw0, N);
                k_ag_pf_q8_gemm_k160<<<dim3(D / 64, (N + 31) / 32), 128, 0, K.st>>>(
                    K.sh_qv, K.sh_qs, lw0.sh_down.v, lw0.sh_down.s, K.sh_out_d, N
                );
                k_ag_pf_moe_reduce_shared_fp32<<<dim3(((D / 4) + 255) / 256, N), 256, 0, K.st>>>(
                    K.moe_slot_out_d, K.moe_inv_pos_d, K.top_w_d, K.sh_out_d, K.sh_gate_s_d, K.y_d, N
                );
            }
            launch_pf_allreduce_inject(N);

            if (ple_store.enabled) {
                const auto tw0 = std::chrono::steady_clock::now();
                if (pre_ple_fut && pre_ple_fut->valid()) pre_ple_fut->get();
                if (local_ple_fut.valid()) local_ple_fut.get();
                const auto tw1 = std::chrono::steady_clock::now();
                ple_wait_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
                if (on_ple_ready) on_ple_ready();

                const int ple_slot = (ple_host_ptr == C[0].ple_emb_h2) ? 1 : 0;
                for (int c = 0; c < TP; ++c) {
                    auto & K = C[c];
                    (void) hipSetDevice(K.dev);
                    (void) hipMemcpyAsync(K.ple_emb_d, ple_host_ptr, size_t(N) * D * sizeof(float), hipMemcpyHostToDevice, K.st);
                    (void) hipEventRecord(K.ev_ple_h2d[ple_slot], K.st);
                    k_ag_pf_quant_q8<<<dim3((D / 4 + 255) / 256, N), 256, 0, K.st>>>(K.ple_emb_d, K.qx_v, K.qx_s, N, D);
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, D, {
                        { K.ple.key_proj.v,   K.ple.key_proj.s,   K.ple_key_d, HCD, 0, 1.0f },
                        { K.ple.value_proj.v, K.ple.value_proj.s, K.ple_val_d, D,   0, 1.0f },
                    });
                    k_ag_hc_norm<<<dim3(HC, N), 256, 0, K.st>>>(K.ple_key_d, K.ple.norm_key, K.ple_key_d, N, hp.rms_eps);
                    k_ag_hc_norm<<<dim3(HC, N), 256, 0, K.st>>>(K.h_d, K.ple.norm_query, K.h_norm_d, N, hp.rms_eps);
                    k_ag_ple_gate<<<dim3(HC, N), 256, 0, K.st>>>(K.ple_key_d, K.h_norm_d, K.ple_val_d, K.ple_gv_d, N);
                    k_ag_hc_norm<<<dim3(HC, N), 256, 0, K.st>>>(K.ple_gv_d, K.ple.norm_conv, K.ple_gvn_d, N, hp.rms_eps);
                    k_ag_ple_conv_add<<<(HCD + 255) / 256, 256, 0, K.st>>>(
                        K.h_d, K.ple_gv_d, K.ple_gvn_d, K.ple.conv_w, K.ple_conv_state, N
                    );
                }
            }

            // 2-Microbatch Zero-Bubble Dual-SDMA Ping-Pong across Layers 1 .. NL - 1!
            const bool fp16_rs = (qz_env_int("QZ_AGNES_PF_FP16_RS", 1) != 0);
            const int m0 = (N / 2) & ~3;
            const int mb_off[2] = { 0, m0 };
            const int mb_m[2]   = { m0, N - m0 };
            const ag_sp_part sp[2] = { ag_sp_part::make(mb_m[0]), ag_sp_part::make(mb_m[1]) };
            int inj_cur[2] = { 0, 0 };
            bool ag_used[2] = { false, false };
            bool rs1_used[2] = { false, false };
            bool rs2_used[2][2] = { { false, false }, { false, false } };

            // Precompute delta_idx and global_idx for every layer l
            int l_delta[NL] = {}, l_glob[NL] = {};
            {
                int di = 0, gi = 0;
                for (int l = 0; l < NL; ++l) {
                    if (is_global_layer(l)) l_glob[l] = gi++;
                    else                    l_delta[l] = di++;
                }
            }

            auto inj_buf = [&](card_state & K, int slot) -> float * {
                return (slot == 0) ? K.inj_part_d : K.inj_part2_d;
            };

            auto launch_ag_sdma = [&](int mb, size_t row_B) {
                // Hop 1 (c -> c^2) on xst2
                for (int c = 0; c < TP; ++c) {
                    (void) hipSetDevice(C[c].dev);
                    (void) hipStreamWaitEvent(C[c].xst2, C[c].ev_mb_ag_rdy[mb], 0);
                    if (ag_used[mb]) (void) hipStreamWaitEvent(C[c].xst2, C[c ^ 2].ev_mb_ag_free[mb], 0);
                    const size_t off   = size_t(sp[mb].r0[c]) * row_B;
                    const size_t bytes = size_t(sp[mb].ml[c]) * row_B;
                    (void) hipMemcpyAsync(C[c ^ 2].mb_ag_d[mb] + off, C[c].mb_ag_d[mb] + off, bytes, hipMemcpyDeviceToDevice, C[c].xst2);
                    (void) hipEventRecord(C[c].ev_mb_ag_h1[mb], C[c].xst2);
                }
                // Hop 2 (c -> c^1) on xst (wait for both local pack AND peer2 Hop 1!)
                for (int c = 0; c < TP; ++c) {
                    const int h = c & 1;
                    (void) hipSetDevice(C[c].dev);
                    (void) hipStreamWaitEvent(C[c].xst, C[c].ev_mb_ag_rdy[mb], 0);
                    (void) hipStreamWaitEvent(C[c].xst, C[c ^ 2].ev_mb_ag_h1[mb], 0);
                    if (ag_used[mb]) (void) hipStreamWaitEvent(C[c].xst, C[c ^ 1].ev_mb_ag_free[mb], 0);
                    const size_t off   = size_t(sp[mb].h0[h]) * row_B;
                    const size_t bytes = size_t(sp[mb].hl[h]) * row_B;
                    (void) hipMemcpyAsync(C[c ^ 1].mb_ag_d[mb] + off, C[c].mb_ag_d[mb] + off, bytes, hipMemcpyDeviceToDevice, C[c].xst);
                    (void) hipEventRecord(C[c].ev_mb_ag_h2[mb], C[c].xst);
                }
                for (int c = 0; c < TP; ++c) {
                    (void) hipSetDevice(C[c].dev);
                    (void) hipStreamWaitEvent(C[c].xst, C[c ^ 1].ev_mb_ag_h2[mb], 0);
                    (void) hipEventRecord(C[c].ev_mb_ag_done[mb], C[c].xst);
                }
                ag_used[mb] = true;
            };

            auto launch_rs1_sdma = [&](int mb) {
                for (int c = 0; c < TP; ++c) {
                    const int ph = (c & 1) ^ 1;
                    (void) hipSetDevice(C[c].dev);
                    (void) hipStreamWaitEvent(C[c].xst, C[c].ev_mb_rs1_rdy[mb], 0);
                    if (rs1_used[mb]) (void) hipStreamWaitEvent(C[c].xst, C[c ^ 1].ev_mb_rs1_free[mb], 0);
                    if (fp16_rs) {
                        const size_t bytes = size_t(sp[mb].hl[ph]) * D * sizeof(__half);
                        (void) hipMemcpyAsync(C[c ^ 1].mb_rs1_peer_d[mb], C[c].mb_rs1_send_h[mb], bytes, hipMemcpyDeviceToDevice, C[c].xst);
                    } else {
                        const size_t off_f = size_t(sp[mb].h0[ph]) * D;
                        const size_t bytes = size_t(sp[mb].hl[ph]) * D * sizeof(float);
                        (void) hipMemcpyAsync(C[c ^ 1].mb_rs1_peer_d[mb] + off_f, C[c].mb_rs1_own_d[mb] + off_f, bytes, hipMemcpyDeviceToDevice, C[c].xst);
                    }
                    (void) hipEventRecord(C[c].ev_mb_rs1_done[mb], C[c].xst);
                }
                rs1_used[mb] = true;
            };

            auto launch_rs2_sdma = [&](int rxb, int mb) {
                for (int c = 0; c < TP; ++c) {
                    (void) hipSetDevice(C[c].dev);
                    (void) hipStreamWaitEvent(C[c].xst2, C[c].ev_mb_rs2_rdy[rxb][mb], 0);
                    if (rs2_used[rxb][mb]) {
                        (void) hipStreamWaitEvent(C[c].xst2, C[c ^ 2].ev_mb_rs2_free[rxb][mb], 0);
                    }
                    const size_t bytes = size_t(sp[mb].ml[c ^ 2]) * D * (fp16_rs ? sizeof(__half) : sizeof(float));
                    (void) hipMemcpyAsync(C[c ^ 2].mb_rs2_peer_d[rxb][mb], C[c].mb_rs2_send_d[rxb][mb], bytes, hipMemcpyDeviceToDevice, C[c].xst2);
                    (void) hipEventRecord(C[c].ev_mb_rs2_done[rxb][mb], C[c].xst2);
                }
                rs2_used[rxb][mb] = true;
            };

            auto run_pair_sum = [&](int rxb, int mb) {
                for (int c = 0; c < TP; ++c) {
                    auto & K = C[c];
                    const int h = c & 1;
                    (void) hipSetDevice(K.dev);
                    (void) hipStreamWaitEvent(K.aux, K.ev_mb_rs1_rdy[mb], 0);
                    (void) hipStreamWaitEvent(K.aux, C[c ^ 1].ev_mb_rs1_done[mb], 0);
                    if (rs2_used[rxb][mb]) {
                        (void) hipStreamWaitEvent(K.aux, K.ev_mb_rs2_done[rxb][mb], 0);
                    }
                    if (fp16_rs) {
                        k_ag_pf_rs_pair_sum_fp16<<<sp[mb].hl[h], 256, 0, K.aux>>>(
                            K.mb_rs1_own_d[mb], reinterpret_cast<const __half *>(K.mb_rs1_peer_d[mb]), h,
                            sp[mb].h0[h], sp[mb].r0[c], sp[mb].r0[c] + sp[mb].ml[c], sp[mb].r0[c ^ 2],
                            K.mb_rs2_own_d[rxb][mb], reinterpret_cast<__half *>(K.mb_rs2_send_d[rxb][mb])
                        );
                    } else {
                        k_ag_pf_rs_pair_sum_fp32<<<sp[mb].hl[h], 256, 0, K.aux>>>(
                            K.mb_rs1_own_d[mb], K.mb_rs1_peer_d[mb], h,
                            sp[mb].h0[h], sp[mb].r0[c], sp[mb].r0[c] + sp[mb].ml[c], sp[mb].r0[c ^ 2],
                            K.mb_rs2_own_d[rxb][mb], K.mb_rs2_send_d[rxb][mb]
                        );
                    }
                    (void) hipEventRecord(K.ev_mb_rs1_free[mb], K.aux);
                    (void) hipEventRecord(K.ev_mb_rs2_rdy[rxb][mb], K.aux);
                }
            };

            auto run_mix_pack = [&](int il, int is_moe, int mb, bool do_combine, int prev_rxb) {
                const size_t row_B = is_moe ? AG_MB_MOE_BYTES : AG_MB_Q8_BYTES;
                const int prev_inj_slot = inj_cur[mb];
                const int next_inj_slot = do_combine ? (prev_inj_slot ^ 1) : prev_inj_slot;
                inj_cur[mb] = next_inj_slot;

                for (int c = 0; c < TP; ++c) {
                    auto & K = C[c];
                    const auto & lw = K.layers[il];
                    const hc_weights & hc = is_moe ? lw.mlp_hc : lw.attn_hc;
                    const int r0 = sp[mb].r0[c], ml = sp[mb].ml[c], gr0 = mb_off[mb] + r0;
                    const bool with_inj = !(il == NL - 1 && !is_moe);
                    (void) hipSetDevice(K.dev);

                    if (do_combine) {
                        (void) hipStreamWaitEvent(K.aux, C[c ^ 2].ev_mb_rs2_done[prev_rxb][mb], 0);
                        if (fp16_rs) {
                            k_ag_pf_combine_hc_norm_q8_inj_fp16<<<dim3(HC, ml), 256, 0, K.aux>>>(
                                K.h_d + size_t(gr0) * HCD,
                                inj_buf(K, prev_inj_slot) + size_t(gr0) * (HC * HC),
                                K.mb_rs2_own_d[prev_rxb][mb],
                                reinterpret_cast<const __half *>(K.mb_rs2_peer_d[prev_rxb][mb]),
                                c >> 1,
                                hc.norm,
                                with_inj ? hc.inject : nullptr,
                                K.aux_h_norm_d, K.aux_qx_v, K.aux_qx_s,
                                inj_buf(K, next_inj_slot) + size_t(gr0) * (HC * HC),
                                ml, hp.rms_eps
                            );
                        } else {
                            k_ag_pf_combine_hc_norm_q8_inj<<<dim3(HC, ml), 256, 0, K.aux>>>(
                                K.h_d + size_t(gr0) * HCD,
                                inj_buf(K, prev_inj_slot) + size_t(gr0) * (HC * HC),
                                K.mb_rs2_own_d[prev_rxb][mb],
                                K.mb_rs2_peer_d[prev_rxb][mb],
                                c >> 1,
                                hc.norm,
                                with_inj ? hc.inject : nullptr,
                                K.aux_h_norm_d, K.aux_qx_v, K.aux_qx_s,
                                inj_buf(K, next_inj_slot) + size_t(gr0) * (HC * HC),
                                ml, hp.rms_eps
                            );
                        }
                        (void) hipEventRecord(K.ev_mb_rs2_free[prev_rxb][mb], K.aux);
                        if (!is_moe && df2.enabled) {
                            const int df_t = ag_df_tap_index(il, df2.tap_shift);
                            if (df_t >= 0) {
                                k_ag_df_tap_mean<<<ml * 10, 256, 0, K.aux>>>(
                                    K.h_d + size_t(gr0) * HCD, df2.ctx_taps_d + size_t(gr0) * DF_CTX_IN, df_t, ml
                                );
                            }
                        }
                    } else {
                        k_ag_pf_hc_norm_q8_inj<<<dim3(HC, ml), 256, 0, K.aux>>>(
                            K.h_d + size_t(gr0) * HCD,
                            hc.norm,
                            with_inj ? hc.inject : nullptr,
                            K.aux_h_norm_d, K.aux_qx_v, K.aux_qx_s,
                            inj_buf(K, next_inj_slot) + size_t(gr0) * (HC * HC),
                            ml, hp.rms_eps
                        );
                    }

                    k_ag_pf_hc_down_silu_q8<<<dim3(HC_LR / 32, (ml + 31) / 32), 128, 0, K.aux>>>(
                        K.aux_qx_v, K.aux_qx_s, hc.down.v, hc.down.s, K.aux_lr_qv, K.aux_lr_qs, ml
                    );
                    k_ag_pf_hc_up_mix_q8<<<dim3(D / 32, (ml + 31) / 32), 128, 0, K.aux>>>(
                        K.aux_lr_qv, K.aux_lr_qs, hc.up.v, hc.up.s,
                        K.aux_h_norm_d,
                        is_moe ? K.aux_x_d : nullptr,
                        K.aux_x_qv, K.aux_x_qs, ml
                    );

                    if (is_moe) {
                        ag_launch_q8_gemm_multi(K.aux, K.aux_x_qv, K.aux_x_qs, ml, D, {
                            { lw.router.v, lw.router.s, K.aux_router_d, N_EXP, 0, 1.0f },
                        });
                        k_ag_router_topk_and_sh_act<<<ml, 256, 0, K.aux>>>(
                            K.aux_router_d, K.aux_top_ids_d, K.aux_top_w_d,
                            nullptr, nullptr, nullptr, nullptr, ml
                        );
                        k_ag_dot_vec<<<ml, 256, 0, K.aux>>>(K.aux_x_d, lw.sh_gate_vec, K.aux_sh_gate_s_d, ml);
                    }

                    if (ag_used[mb]) (void) hipStreamWaitEvent(K.aux, K.ev_mb_ag_free[mb], 0);
                    k_ag_pf_ag_pack_local<<<ml, 256, 0, K.aux>>>(
                        K.aux_x_qv, K.aux_x_qs,
                        is_moe ? K.aux_top_ids_d : nullptr,
                        is_moe ? K.aux_top_w_d : nullptr,
                        is_moe ? K.aux_sh_gate_s_d : nullptr,
                        K.mb_ag_d[mb], r0, row_B
                    );
                    (void) hipEventRecord(K.ev_mb_ag_rdy[mb], K.aux);
                }
            };

            const bool pf_prof = qz_env_on("QZ_AGNES_PF_PROF") && (N == card_state::MAX_CHUNK) && (pos0 == 0 || pos0 == 4096 || pos0 == 53248);
            struct pf_ev_pair { int tag; hipEvent_t a, b; };
            std::vector<pf_ev_pair> pf_evs;
            if (pf_prof) pf_evs.reserve(1024);
            auto pf_b = [&](int tag, hipStream_t s) -> int {
                if (!pf_prof) return -1;
                hipEvent_t a = nullptr, b = nullptr;
                (void) hipEventCreate(&a);
                (void) hipEventCreate(&b);
                (void) hipEventRecord(a, s);
                pf_evs.push_back({ tag, a, b });
                return int(pf_evs.size()) - 1;
            };
            auto pf_e = [&](int idx, hipStream_t s) {
                if (idx >= 0) (void) hipEventRecord(pf_evs[idx].b, s);
            };

            auto run_attn = [&](int il, int mb) {
                const int mm_len = mb_m[mb], p0_mb = pos0 + mb_off[mb];
                const int pb0 = p0_mb / IDX_COMP, pb1 = (p0_mb + mm_len) / IDX_COMP;
                const int n_pb = std::max(0, pb1 - pb0);
                const bool glob = is_global_layer(il);
                for (int c = 0; c < TP; ++c) {
                    auto & K = C[c];
                    const auto & lw = K.layers[il];
                    (void) hipSetDevice(K.dev);
                    const int tw = (c == 0) ? pf_b(0, K.st) : -1;
                    (void) hipStreamWaitEvent(K.st, K.ev_mb_ag_done[mb], 0);
                    pf_e(tw, K.st);
                    k_ag_pf_ag_unpack_local<<<mm_len, 256, 0, K.st>>>(
                        K.mb_ag_d[mb], AG_MB_Q8_BYTES, K.qx_v, K.qx_s, nullptr, nullptr, nullptr
                    );
                    (void) hipEventRecord(K.ev_mb_ag_free[mb], K.st);
                    if ((mtp_dump_fp || mtp.enabled) && c == 0 && (il == 3 || il == 29)) {
                        const int ti = (il == 3) ? 0 : 1;
                        k_ag_pf_dequant_q8_fp16<<<dim3(D / 256, mm_len), 256, 0, K.st>>>(
                            K.qx_v, K.qx_s, K.mtp_tap_d[ti] + size_t(mb_off[mb]) * D, mm_len
                        );
                    }
                    if (!glob) {
                        const int di = l_delta[il];
                        const int t1 = (c == 0) ? pf_b(1, K.st) : -1;
                        ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, mm_len, D, {
                            { lw.in_proj_qkv.v, lw.in_proj_qkv.s, K.qkv_d, LOCAL_LIN_QKV, 0, 1.0f },
                            { lw.in_proj_z.v,   lw.in_proj_z.s,   K.z_d,   LOCAL_LIN_V,   0, 1.0f },
                            { lw.in_proj_a.v,   lw.in_proj_a.s,   K.a_d,   LOCAL_LIN_NV,  0, 1.0f },
                            { lw.in_proj_b.v,   lw.in_proj_b.s,   K.b_d,   LOCAL_LIN_NV,  0, 1.0f },
                        });
                        pf_e(t1, K.st);
                        const int t2 = (c == 0) ? pf_b(2, K.st) : -1;
                        k_ag_pf_gdn_conv_prep<<<mm_len, 256, 0, K.st>>>(
                            K.qkv_d, K.delta_conv[di], lw.conv_w, K.a_d, K.b_d, lw.A_log, lw.dt_bias,
                            K.gdn_vc_d, K.gdn_qn_d, K.gdn_kn_d, K.gdn_bt_d, K.gdn_dc_d
                        );
                        k_ag_pf_gdn_commit_conv<<<(LOCAL_LIN_QKV + 255) / 256, 256, 0, K.st>>>(
                            K.qkv_d, K.delta_conv[di], mm_len
                        );
                        k_ag_pf_gdn_scan<<<LOCAL_LIN_NV * 32, 64, 0, K.st>>>(
                            K.gdn_qn_d, K.gdn_kn_d, K.gdn_vc_d, K.gdn_bt_d, K.gdn_dc_d,
                            K.delta_S[di], K.attn_out_d, mm_len
                        );
                        k_ag_pf_gdn_norm_gate_q8<<<dim3(LOCAL_LIN_NV, mm_len), 128, 0, K.st>>>(
                            K.attn_out_d, K.z_d, lw.lin_norm, K.qx_v, K.qx_s, mm_len, hp.rms_eps
                        );
                        pf_e(t2, K.st);
                        const int t3 = (c == 0) ? pf_b(1, K.st) : -1;
                        ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, mm_len, LOCAL_LIN_V, {
                            { lw.out_proj.v, lw.out_proj.s, K.mb_rs1_own_d[mb], D, 0, 1.0f },
                        });
                        pf_e(t3, K.st);
                    } else {
                        const int gi = l_glob[il];
                        const int t1 = (c == 0) ? pf_b(3, K.st) : -1;
                        ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, mm_len, D, {
                            { lw.q_proj.v,      lw.q_proj.s,      K.qkv_d,    LOCAL_NQ * 2 * HD,   0, 1.0f },
                            { lw.k_proj.v,      lw.k_proj.s,      K.k_tmp_d,  NKV * HD,            0, 1.0f },
                            { lw.v_proj.v,      lw.v_proj.s,      K.v_tmp_d,  NKV * HD,            0, 1.0f },
                            { lw.idx_qk_proj.v, lw.idx_qk_proj.s, K.idx_qk_d, (IDX_H + 1) * IDX_D, 0, 1.0f },
                        });
                        k_ag_qsa_prep_kv<<<dim3(LOCAL_NQ + NKV + IDX_H + 1, mm_len), 256, 0, K.st>>>(
                            K.qkv_d, K.k_tmp_d, K.v_tmp_d, K.idx_qk_d,
                            lw.q_norm, lw.k_norm, lw.idx_q_norm, K.inv_freq_d, hp.yarn_mscale, hp.rms_eps,
                            K.q_tmp_d, K.gate_tmp_d, K.iq_d,
                            K.k_cache[gi], K.v_cache[gi], K.idx_k_cache[gi],
                            K.host_k_ptrs_d[gi], K.host_v_ptrs_d[gi], c, eff_vram_mask, p0_mb, mm_len,
                            eff_vram_base, eff_host_base, eff_ring_base, eff_ring_mask
                        );
                        if (n_pb > 0) {
                            k_ag_qsa_pool_blocks<<<n_pb, IDX_D, 0, K.st>>>(
                                K.idx_k_cache[gi], lw.idx_k_norm, K.inv_freq_d, hp.yarn_mscale, hp.rms_eps,
                                K.idx_blk_cache[gi] + size_t(eff_blk_base) * IDX_D, nullptr, pb0, n_pb,
                                eff_ring_base, eff_ring_mask
                            );
                        }
                        pf_e(t1, K.st);
                        const int vram_start = std::max(0, p0_mb + mm_len - eff_vram_cap);
                        if (pb1 > IDX_TOPK) {
                            const int ts = (c == 0) ? pf_b(4, K.st) : -1;
                            for (int st0 = 0; st0 < mm_len; st0 += SCORE_TILE) {
                                const int st_n = std::min(SCORE_TILE, mm_len - st0);
                                const int pb_hi = (p0_mb + st0 + st_n) / IDX_COMP;
                                k_ag_pf_qsa_score_tiled<<<dim3((pb_hi + 63) / 64, (st_n + 63) / 64), 256, 0, K.st>>>(
                                    K.iq_d + size_t(st0) * IDX_H * IDX_D, K.idx_blk_cache[gi] + size_t(eff_blk_base) * IDX_D, K.blk_scores_d, p0_mb + st0, st_n, max_blks
                                );
                                k_ag_qsa_topk_blocks<<<st_n, 256, 0, K.st>>>(
                                    K.blk_scores_d, K.sel_blks_d + size_t(st0) * IDX_TOPK, nullptr, p0_mb + st0, st_n, max_blks
                                );
                            }
                            pf_e(ts, K.st);
                            const int tf = (c == 0) ? pf_b(6, K.st) : -1;
                            if (mm_len >= 120 && p0_mb + mm_len <= eff_vram_cap) {
                                k_ag_pf_qsa_flash_gqa6_1split_gate_q8<<<mm_len, 64, 0, K.st>>>(
                                    K.q_tmp_d, K.k_cache[gi], K.v_cache[gi], K.sel_blks_d,
                                    K.gate_tmp_d, K.qx_v, K.qx_s,
                                    K.host_k_ptrs_d[gi], K.host_v_ptrs_d[gi], vram_start, eff_vram_mask, p0_mb, mm_len,
                                    eff_vram_base, eff_host_base
                                );
                            } else {
                                k_ag_pf_qsa_flash_gqa6<<<dim3(AG_PF_ATTN_SPLITS, mm_len), 64, 0, K.st>>>(
                                    K.q_tmp_d, K.k_cache[gi], K.v_cache[gi], K.sel_blks_d,
                                    K.attn_part_o, K.attn_part_m, K.attn_part_l,
                                    K.host_k_ptrs_d[gi], K.host_v_ptrs_d[gi], vram_start, eff_vram_mask, p0_mb, mm_len,
                                    eff_vram_base, eff_host_base
                                );
                                k_ag_pf_qsa_combine_gate_q8<<<dim3(LOCAL_NQ, mm_len), HD, 0, K.st>>>(
                                    K.attn_part_o, K.attn_part_m, K.attn_part_l, K.gate_tmp_d, K.qx_v, K.qx_s, mm_len
                                );
                            }
                            pf_e(tf, K.st);
                        } else {
                            const int tf = (c == 0) ? pf_b(6, K.st) : -1;
                            k_ag_pf_qsa_flash_gqa6_dense4<<<dim3(AG_PF_ATTN_SPLITS, (mm_len + 3) / 4), 256, 0, K.st>>>(
                                K.q_tmp_d, K.k_cache[gi], K.v_cache[gi],
                                K.attn_part_o, K.attn_part_m, K.attn_part_l,
                                K.host_k_ptrs_d[gi], K.host_v_ptrs_d[gi], vram_start, eff_vram_mask, p0_mb, mm_len,
                                eff_vram_base, eff_host_base
                            );
                            k_ag_pf_qsa_combine_gate_q8<<<dim3(LOCAL_NQ, mm_len), HD, 0, K.st>>>(
                                K.attn_part_o, K.attn_part_m, K.attn_part_l, K.gate_tmp_d, K.qx_v, K.qx_s, mm_len
                            );
                            pf_e(tf, K.st);
                        }
                        const int to = (c == 0) ? pf_b(3, K.st) : -1;
                        ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, mm_len, LOCAL_Q_DIM, {
                            { lw.o_proj.v, lw.o_proj.s, K.mb_rs1_own_d[mb], D, 0, 1.0f },
                        });
                        pf_e(to, K.st);
                    }
                    if (fp16_rs) {
                        const int ph = (c & 1) ^ 1;
                        k_ag_pf_pack_rs1_fp16<<<sp[mb].hl[ph], 256, 0, K.st>>>(
                            K.mb_rs1_own_d[mb], K.mb_rs1_send_h[mb], sp[mb].h0[ph]
                        );
                    }
                    (void) hipEventRecord(K.ev_mb_rs1_rdy[mb], K.st);
                }
            };

            auto run_moe = [&](int il, int mb) {
                const int mm_len = mb_m[mb];
                for (int c = 0; c < TP; ++c) {
                    auto & K = C[c];
                    const auto & lw = K.layers[il];
                    (void) hipSetDevice(K.dev);
                    const int tw = (c == 0) ? pf_b(0, K.st) : -1;
                    (void) hipStreamWaitEvent(K.st, K.ev_mb_ag_done[mb], 0);
                    pf_e(tw, K.st);
                    k_ag_pf_ag_unpack_local<<<mm_len, 256, 0, K.st>>>(
                        K.mb_ag_d[mb], AG_MB_MOE_BYTES,
                        K.qx_v, K.qx_s, K.top_ids_d, K.top_w_d, K.sh_gate_s_d
                    );
                    (void) hipEventRecord(K.ev_mb_ag_free[mb], K.st);
                    const int ts = (c == 0) ? pf_b(7, K.st) : -1;
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, mm_len, D, {
                        { lw.sh_gate.v, lw.sh_gate.s, K.sh_g_d, LOCAL_SH_INTER, 0, 1.0f },
                        { lw.sh_up.v,   lw.sh_up.s,   K.sh_u_d, LOCAL_SH_INTER, 0, 1.0f },
                    });
                    k_ag_silu_mul<<<(mm_len * LOCAL_SH_INTER + 255) / 256, 256, 0, K.st>>>(
                        K.sh_g_d, K.sh_u_d, K.sh_g_d, mm_len * LOCAL_SH_INTER
                    );
                    k_ag_pf_quant_q8<<<dim3(((LOCAL_SH_INTER / 4) + 255) / 256, mm_len), 256, 0, K.st>>>(
                        K.sh_g_d, K.sh_qv, K.sh_qs, mm_len, LOCAL_SH_INTER
                    );
                    pf_e(ts, K.st);
                    const int tm = (c == 0) ? pf_b(8, K.st) : -1;
                    launch_moe_grouped_3b_pf(K, lw, mm_len);
                    pf_e(tm, K.st);
                    const int tr = (c == 0) ? pf_b(9, K.st) : -1;
                    k_ag_pf_q8_gemm_k160<<<dim3(D / 64, (mm_len + 31) / 32), 128, 0, K.st>>>(
                        K.sh_qv, K.sh_qs, lw.sh_down.v, lw.sh_down.s, K.sh_out_d, mm_len
                    );
                    k_ag_pf_moe_reduce_shared_fp32<<<dim3(((D / 4) + 255) / 256, mm_len), 256, 0, K.st>>>(
                        K.moe_slot_out_d, K.moe_inv_pos_d, K.top_w_d, K.sh_out_d, K.sh_gate_s_d,
                        K.mb_rs1_own_d[mb], mm_len
                    );
                    if (fp16_rs) {
                        const int ph = (c & 1) ^ 1;
                        k_ag_pf_pack_rs1_fp16<<<sp[mb].hl[ph], 256, 0, K.st>>>(
                            K.mb_rs1_own_d[mb], K.mb_rs1_send_h[mb], sp[mb].h0[ph]
                        );
                    }
                    pf_e(tr, K.st);
                    (void) hipEventRecord(K.ev_mb_rs1_rdy[mb], K.st);
                }
            };

            // Sync K.aux with K.st after Layer 1 PLE
            for (int c = 0; c < TP; ++c) {
                (void) hipSetDevice(C[c].dev);
                (void) hipEventRecord(C[c].ev_sync, C[c].st);
                (void) hipStreamWaitEvent(C[c].aux, C[c].ev_sync, 0);
            }

            // Prologue: prepare & launch AG for mb=0 and mb=1 of Layer 1
            run_mix_pack(1, 0, 0, false, 0);
            launch_ag_sdma(0, AG_MB_Q8_BYTES);
            run_mix_pack(1, 0, 1, false, 0);
            launch_ag_sdma(1, AG_MB_Q8_BYTES);

            int rxb = 0;
            for (int il = 1; il < NL; ++il) {
                const int prev_rxb = rxb ^ 1;
                if (il == NL - 1 && !mtp_dump_fp) {
                    // Layer 55 (final Global QSA layer, compute_logits == false): only project & cache K, V, Idx_K + Pool!
                    run_pair_sum(prev_rxb, 1);
                    launch_rs2_sdma(prev_rxb, 1);
                    run_mix_pack(il, 0, 1, true, prev_rxb);
                    launch_ag_sdma(1, AG_MB_Q8_BYTES);

                    const int gi = l_glob[il];
                    for (int mb = 0; mb < 2; ++mb) {
                        const int mm_len = mb_m[mb], p0_mb = pos0 + mb_off[mb];
                        const int pb0 = p0_mb / IDX_COMP, pb1 = (p0_mb + mm_len) / IDX_COMP;
                        const int n_pb = std::max(0, pb1 - pb0);
                        for (int c = 0; c < TP; ++c) {
                            auto & K = C[c];
                            const auto & lw = K.layers[il];
                            (void) hipSetDevice(K.dev);
                            (void) hipStreamWaitEvent(K.st, K.ev_mb_ag_done[mb], 0);
                            k_ag_pf_ag_unpack_local<<<mm_len, 256, 0, K.st>>>(
                                K.mb_ag_d[mb], AG_MB_Q8_BYTES, K.qx_v, K.qx_s, nullptr, nullptr, nullptr
                            );
                            ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, mm_len, D, {
                                { lw.k_proj.v, lw.k_proj.s, K.k_tmp_d, NKV * HD, 0, 1.0f },
                                { lw.v_proj.v, lw.v_proj.s, K.v_tmp_d, NKV * HD, 0, 1.0f },
                                { lw.idx_qk_proj.v + size_t(IDX_H * IDX_D) * D,
                                  lw.idx_qk_proj.s + size_t(IDX_H * IDX_D) * (D / 32),
                                  K.idx_qk_d, IDX_D, 0, 1.0f },
                            });
                            k_ag_pf_qsa_prep_kv_only<<<dim3(NKV + 1, mm_len), 256, 0, K.st>>>(
                                K.k_tmp_d, K.v_tmp_d, K.idx_qk_d,
                                lw.k_norm, K.inv_freq_d, hp.yarn_mscale, hp.rms_eps,
                                K.k_cache[gi], K.v_cache[gi], K.idx_k_cache[gi],
                                K.host_k_ptrs_d[gi], K.host_v_ptrs_d[gi], c, eff_vram_mask, p0_mb, mm_len,
                                eff_vram_base, eff_host_base, eff_ring_base, eff_ring_mask
                            );
                            if (n_pb > 0) {
                                k_ag_qsa_pool_blocks<<<n_pb, IDX_D, 0, K.st>>>(
                                    K.idx_k_cache[gi], lw.idx_k_norm, K.inv_freq_d, hp.yarn_mscale, hp.rms_eps,
                                    K.idx_blk_cache[gi] + size_t(eff_blk_base) * IDX_D, nullptr, pb0, n_pb,
                                    eff_ring_base, eff_ring_mask
                                );
                            }
                        }
                    }
                    break;
                }

                // Zero-Bubble Ping-Pong Sub-layer 0 (Attention)
                run_attn(il, 0);
                if (il > 1) {
                    run_pair_sum(prev_rxb, 1);
                    launch_rs2_sdma(prev_rxb, 1);
                    run_mix_pack(il, 0, 1, true, prev_rxb);
                    launch_ag_sdma(1, AG_MB_Q8_BYTES);
                }
                launch_rs1_sdma(0);
                run_attn(il, 1);
                run_pair_sum(rxb, 0);
                launch_rs2_sdma(rxb, 0);
                run_mix_pack(il, 1, 0, true, rxb);
                launch_ag_sdma(0, AG_MB_MOE_BYTES);
                launch_rs1_sdma(1);

                // Zero-Bubble Ping-Pong Sub-layer 1 (MoE + Shared)
                run_moe(il, 0);
                run_pair_sum(rxb, 1);
                launch_rs2_sdma(rxb, 1);
                run_mix_pack(il, 1, 1, true, rxb);
                launch_ag_sdma(1, AG_MB_MOE_BYTES);
                rxb ^= 1;
                launch_rs1_sdma(0);
                run_moe(il, 1);
                run_pair_sum(rxb, 0);
                launch_rs2_sdma(rxb, 0);
                if (il + 1 < NL) {
                    run_mix_pack(il + 1, 0, 0, true, rxb);
                    launch_ag_sdma(0, AG_MB_Q8_BYTES);
                }
                launch_rs1_sdma(1);
                rxb ^= 1;
            }

            // If EAGLE-3/MTP Teacher Collector or MTP Prompt-KV Warmup is enabled, finalize Layer 55's final_hc!
            if (mtp_dump_fp || mtp.enabled) {
                const int last_rxb = rxb ^ 1;
                run_pair_sum(last_rxb, 1);
                launch_rs2_sdma(last_rxb, 1);
                // Combine final Layer 55 MoE output into h_d for both microbatches (via final_hc)
                for (int mb = 0; mb < 2; ++mb) {
                    const int use_rxb = (mb == 0) ? (last_rxb ^ 1) : last_rxb;
                    const int prev_inj_slot = inj_cur[mb];
                    const int mm_len = mb_m[mb];
                    for (int c = 0; c < TP; ++c) {
                        auto & K = C[c];
                        const int r0 = sp[mb].r0[c], ml = sp[mb].ml[c], gr0 = mb_off[mb] + r0;
                        (void) hipSetDevice(K.dev);
                        (void) hipStreamWaitEvent(K.aux, C[c ^ 2].ev_mb_rs2_done[use_rxb][mb], 0);
                        if (fp16_rs) {
                            k_ag_pf_combine_hc_norm_q8_inj_fp16<<<dim3(HC, ml), 256, 0, K.aux>>>(
                                K.h_d + size_t(gr0) * HCD,
                                inj_buf(K, prev_inj_slot) + size_t(gr0) * (HC * HC),
                                K.mb_rs2_own_d[use_rxb][mb],
                                reinterpret_cast<const __half *>(K.mb_rs2_peer_d[use_rxb][mb]),
                                c >> 1, K.final_hc.norm, nullptr,
                                K.aux_h_norm_d, K.aux_qx_v, K.aux_qx_s, nullptr, ml, hp.rms_eps
                            );
                        } else {
                            k_ag_pf_combine_hc_norm_q8_inj<<<dim3(HC, ml), 256, 0, K.aux>>>(
                                K.h_d + size_t(gr0) * HCD,
                                inj_buf(K, prev_inj_slot) + size_t(gr0) * (HC * HC),
                                K.mb_rs2_own_d[use_rxb][mb], K.mb_rs2_peer_d[use_rxb][mb],
                                c >> 1, K.final_hc.norm, nullptr,
                                K.aux_h_norm_d, K.aux_qx_v, K.aux_qx_s, nullptr, ml, hp.rms_eps
                            );
                        }
                        k_ag_pf_hc_down_silu_q8<<<dim3(HC_LR / 32, (ml + 31) / 32), 128, 0, K.aux>>>(
                            K.aux_qx_v, K.aux_qx_s, K.final_hc.down.v, K.final_hc.down.s, K.aux_lr_qv, K.aux_lr_qs, ml
                        );
                        k_ag_pf_hc_up_mix_q8<<<dim3(D / 32, (ml + 31) / 32), 128, 0, K.aux>>>(
                            K.aux_lr_qv, K.aux_lr_qs, K.final_hc.up.v, K.final_hc.up.s,
                            K.aux_h_norm_d, nullptr, K.aux_x_qv, K.aux_x_qs, ml
                        );
                        if (ag_used[mb]) (void) hipStreamWaitEvent(K.aux, K.ev_mb_ag_free[mb], 0);
                    k_ag_pf_ag_pack_local<<<ml, 256, 0, K.aux>>>(
                            K.aux_x_qv, K.aux_x_qs, nullptr, nullptr, nullptr, K.mb_ag_d[mb], r0, AG_MB_Q8_BYTES
                        );
                        (void) hipEventRecord(K.ev_mb_ag_rdy[mb], K.aux);
                    }
                    launch_ag_sdma(mb, AG_MB_Q8_BYTES);
                    for (int c = 0; c < TP; ++c) {
                        auto & K = C[c];
                        (void) hipSetDevice(K.dev);
                        (void) hipStreamWaitEvent(K.st, K.ev_mb_ag_done[mb], 0);
                        k_ag_pf_ag_unpack_local<<<mm_len, 256, 0, K.st>>>(
                            K.mb_ag_d[mb], AG_MB_Q8_BYTES,
                            K.qx_v + size_t(mb_off[mb]) * D,
                            K.qx_s + size_t(mb_off[mb]) * (D / 32),
                            nullptr, nullptr, nullptr
                        );
                    }
                }
                // Save h_high (final_hc output) on Card 0 for MTP Prompt-KV Warmup / Teacher Dump!
                (void) hipSetDevice(C[0].dev);
                k_ag_pf_dequant_q8_fp16<<<dim3(D / 256, N), 256, 0, C[0].st>>>(
                    C[0].qx_v, C[0].qx_s, C[0].mtp_tap_d[2], N
                );
                last_pf_tap_pos0 = pos0;
                last_pf_tap_len  = N;
            }
            if (mtp_dump_fp) {
                std::vector<int32_t> all_top_ids(size_t(N) * 64);
                std::vector<uint16_t> all_top_vals(size_t(N) * 64);
                std::vector<int32_t> shard_ids[TP];
                std::vector<uint16_t> shard_vals[TP];
                for (int c = 0; c < TP; ++c) { shard_ids[c].resize(256 * 64); shard_vals[c].resize(256 * 64); }

                for (int off = 0; off < N; off += 256) {
                    const int ns = std::min(256, N - off);
                    for (int c = 0; c < TP; ++c) {
                        auto & K = C[c];
                        (void) hipSetDevice(K.dev);
                        // Reuse K.moe_slot_out_d (419 MB!) for [256, 62080] = 63.5 MB logits slice!
                        ag_launch_q8_gemm_multi(K.st, K.qx_v + size_t(off) * D, K.qx_s + size_t(off) * (D / 32), ns, D, {
                            { K.lm_head.v, K.lm_head.s, K.moe_slot_out_d, LOCAL_VOCAB, 0, 1.0f },
                        });
                        k_ag_pf_top64_shard<<<ns, 256, 0, K.st>>>(
                            K.moe_slot_out_d, K.mtp_top64_id_d, K.mtp_top64_val_d, c * LOCAL_VOCAB, ns
                        );
                        (void) hipMemcpyAsync(shard_ids[c].data(), K.mtp_top64_id_d, size_t(ns) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, K.st);
                        (void) hipMemcpyAsync(shard_vals[c].data(), K.mtp_top64_val_d, size_t(ns) * 64 * sizeof(uint16_t), hipMemcpyDeviceToHost, K.st);
                    }
                    for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(C[c].st); }

                    // Merge 4 x 64 -> exact global Top-64 per token on CPU
                    for (int i = 0; i < ns; ++i) {
                        struct cand { float v; uint16_t h; int32_t id; };
                        cand buf[256];
                        int m = 0;
                        for (int c = 0; c < TP; ++c) {
                            for (int k = 0; k < 64; ++k) {
                                const uint16_t hv = shard_vals[c][i * 64 + k];
                                const float fv = __half2float(*reinterpret_cast<const __half *>(&hv));
                                buf[m++] = { fv, hv, shard_ids[c][i * 64 + k] };
                            }
                        }
                        std::partial_sort(buf, buf + 64, buf + m, [](const cand & a, const cand & b) {
                            return a.v > b.v || (a.v == b.v && a.id < b.id);
                        });
                        for (int k = 0; k < 64; ++k) {
                            all_top_ids[size_t(off + i) * 64 + k]  = buf[k].id;
                            all_top_vals[size_t(off + i) * 64 + k] = buf[k].h;
                        }
                    }
                }

                // Copy h_low, h_mid, h_high [N, 2560] FP16 from Card 0 & write binary record (0x4D545031)
                std::vector<uint16_t> hbuf(size_t(N) * D);
                const uint32_t hdr[2] = { 0x4D545031u, uint32_t(N) };
                fwrite(hdr, sizeof(uint32_t), 2, mtp_dump_fp);
                fwrite(ids, sizeof(int32_t), N, mtp_dump_fp);
                (void) hipSetDevice(C[0].dev);
                for (int ti = 0; ti < 3; ++ti) {
                    (void) hipMemcpy(hbuf.data(), C[0].mtp_tap_d[ti], size_t(N) * D * sizeof(uint16_t), hipMemcpyDeviceToHost);
                    fwrite(hbuf.data(), sizeof(uint16_t), size_t(N) * D, mtp_dump_fp);
                }
                fwrite(all_top_ids.data(), sizeof(int32_t), size_t(N) * 64, mtp_dump_fp);
                fwrite(all_top_vals.data(), sizeof(uint16_t), size_t(N) * 64, mtp_dump_fp);
                fflush(mtp_dump_fp);
            }

            // Re-join aux, xst, and xst2 back onto K.st so subsequent chunks or decode_one_persistent see all work complete!
            for (int c = 0; c < TP; ++c) {
                (void) hipSetDevice(C[c].dev);
                (void) hipEventRecord(C[c].ev_sync, C[c].aux);
                (void) hipStreamWaitEvent(C[c].st, C[c].ev_sync, 0);
                (void) hipEventRecord(C[c].ev_sync, C[c].xst);
                (void) hipStreamWaitEvent(C[c].st, C[c].ev_sync, 0);
                (void) hipEventRecord(C[c].ev_sync, C[c].xst2);
                (void) hipStreamWaitEvent(C[c].st, C[c].ev_sync, 0);
            }
            if (df2.enabled) {
                for (int c = 0; c < TP; ++c) {
                    (void) hipSetDevice(C[c].dev);
                    (void) hipEventRecord(C[c].ev_sync, C[c].aux);
                    (void) hipSetDevice(C[0].dev);
                    (void) hipStreamWaitEvent(C[0].st, C[c].ev_sync, 0);
                }
                hipStream_t sts[TP];
                get_streams(sts);
                df2.ingest_taps(df2.ctx_taps_d, N, pos0, sts);
            }

            cur_pos += N;
            pooled_blks = new_total_blks;
            if (qz_env_on("QZ_AGNES_PROF") || pf_prof) {
                for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(C[c].st); }
                const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
                fprintf(stderr, "agnes prof prefill sdma-mb(%s) N=%d pos0=%d: ple_wait=%.2f ms, tot=%.2f ms -> %.1f t/s\n",
                        fp16_rs ? "fp16-rs" : "fp32-rs", N, pos0, ple_wait_ms, tot_ms, (N * 1000.0) / tot_ms);
                if (pf_prof) {
                    (void) hipSetDevice(C[0].dev);
                    double acc[10] = {};
                    for (const auto & p : pf_evs) {
                        float ms = 0.0f;
                        (void) hipEventElapsedTime(&ms, p.a, p.b);
                        acc[p.tag] += ms;
                        (void) hipEventDestroy(p.a);
                        (void) hipEventDestroy(p.b);
                    }
                    double sum = 0.0;
                    for (int i = 0; i < 10; ++i) sum += acc[i];
                    fprintf(stderr,
                            "  pf_breakdown pos0=%d: wait_ag=%.1f gdn_proj=%.1f gdn_scan=%.1f qsa_proj=%.1f "
                            "qsa_score=%.1f qsa_topk=%.1f qsa_flash=%.1f moe_sh=%.1f moe_routed=%.1f moe_red=%.1f | sum=%.1f tot=%.1f ms\n",
                            pos0, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], sum, tot_ms);
                }
            }
            return 0;
        }

        const bool prof = qz_env_on("QZ_AGNES_PROF") && (N >= 64);
        hipEvent_t ev[NL][9];
        if (prof) {
            (void) hipSetDevice(C[0].dev);
            for (int l = 0; l < NL; ++l)
                for (int k = 0; k < 9; ++k) (void) hipEventCreate(&ev[l][k]);
        }
        auto rec0 = [&](int l, int k) {
            if (prof) { (void) hipSetDevice(C[0].dev); (void) hipEventRecord(ev[l][k], C[0].st); }
        };

        int delta_idx = 0, global_idx = 0;
        for (int l = 0; l < NL; ++l) {
            if (l == PLE_LAYER && ple_store.enabled) {
                const auto tw0 = std::chrono::steady_clock::now();
                if (pre_ple_fut && pre_ple_fut->valid()) pre_ple_fut->get();
                if (local_ple_fut.valid()) local_ple_fut.get();
                const auto tw1 = std::chrono::steady_clock::now();
                ple_wait_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

                // Kick off NEXT chunk's SSD-PLE prefetch immediately while GPUs run Layers 1..55!
                if (on_ple_ready) on_ple_ready();

                const int ple_slot = (ple_host_ptr == C[0].ple_emb_h2) ? 1 : 0;
                for (int c = 0; c < TP; ++c) {
                    auto & K = C[c];
                    (void) hipSetDevice(K.dev);
                    (void) hipMemcpyAsync(K.ple_emb_d, ple_host_ptr, size_t(N) * D * sizeof(float), hipMemcpyHostToDevice, K.st);
                    (void) hipEventRecord(K.ev_ple_h2d[ple_slot], K.st);
                    k_ag_pf_quant_q8<<<dim3((D / 4 + 255) / 256, N), 256, 0, K.st>>>(K.ple_emb_d, K.qx_v, K.qx_s, N, D);
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, D, {
                        { K.ple.key_proj.v,   K.ple.key_proj.s,   K.ple_key_d, HCD, 0, 1.0f },
                        { K.ple.value_proj.v, K.ple.value_proj.s, K.ple_val_d, D,   0, 1.0f },
                    });
                    k_ag_hc_norm<<<dim3(HC, N), 256, 0, K.st>>>(K.ple_key_d, K.ple.norm_key, K.ple_key_d, N, hp.rms_eps);
                    k_ag_hc_norm<<<dim3(HC, N), 256, 0, K.st>>>(K.h_d, K.ple.norm_query, K.h_norm_d, N, hp.rms_eps);
                    k_ag_ple_gate<<<dim3(HC, N), 256, 0, K.st>>>(K.ple_key_d, K.h_norm_d, K.ple_val_d, K.ple_gv_d, N);
                    k_ag_hc_norm<<<dim3(HC, N), 256, 0, K.st>>>(K.ple_gv_d, K.ple.norm_conv, K.ple_gvn_d, N, hp.rms_eps);
                    k_ag_ple_conv_add<<<(HCD + 255) / 256, 256, 0, K.st>>>(
                        K.h_d, K.ple_gv_d, K.ple_gvn_d, K.ple.conv_w, K.ple_conv_state, N
                    );
                }
            }

            const bool sp_layer = use_sp && (l >= PLE_LAYER);
            const bool glob = is_global_layer(l);

            rec0(l, 0);
            // 1. Attention HC (Sequence-Parallel on l >= 1 when N >= 64!)
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                (void) hipSetDevice(K.dev);
                const int t_off = sp_layer ? q0[c] : 0;
                const int n_loc = sp_layer ? (q0[c + 1] - q0[c]) : N;
                if (df2.enabled) {
                    const int df_t = ag_df_tap_index(l, df2.tap_shift);
                    if (df_t >= 0) {
                        if (sp_layer) {
                            k_ag_df_tap_mean<<<n_loc * 10, 256, 0, K.st>>>(
                                K.h_d + size_t(t_off) * HCD, df2.ctx_taps_d + size_t(t_off) * DF_CTX_IN, df_t, n_loc
                            );
                        } else if (c == 0) {
                            k_ag_df_tap_mean<<<N * 10, 256, 0, K.st>>>(K.h_d, df2.ctx_taps_d, df_t, N);
                        }
                    }
                }
                launch_hc_slice_pf(K, K.layers[l].attn_hc, t_off, n_loc, true, false);
            }
            rec0(l, 1);
            if (sp_layer) launch_pf_sp_ag_q8(N, false);
            rec0(l, 2);

            // 2. Attention Projections + Core (GatedDeltaNet or QSA Global) + Output Proj
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                const auto & lw = K.layers[l];
                (void) hipSetDevice(K.dev);

                if (!glob) {
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, D, {
                        { lw.in_proj_qkv.v, lw.in_proj_qkv.s, K.qkv_d, LOCAL_LIN_QKV, 0, 1.0f },
                        { lw.in_proj_z.v,   lw.in_proj_z.s,   K.z_d,   LOCAL_LIN_V,   0, 1.0f },
                        { lw.in_proj_a.v,   lw.in_proj_a.s,   K.a_d,   LOCAL_LIN_NV,  0, 1.0f },
                        { lw.in_proj_b.v,   lw.in_proj_b.s,   K.b_d,   LOCAL_LIN_NV,  0, 1.0f },
                    });
                    k_ag_pf_gdn_conv_prep<<<N, 256, 0, K.st>>>(
                        K.qkv_d, K.delta_conv[delta_idx], lw.conv_w, K.a_d, K.b_d, lw.A_log, lw.dt_bias,
                        K.gdn_vc_d, K.gdn_qn_d, K.gdn_kn_d, K.gdn_bt_d, K.gdn_dc_d
                    );
                    k_ag_pf_gdn_commit_conv<<<(LOCAL_LIN_QKV + 255) / 256, 256, 0, K.st>>>(
                        K.qkv_d, K.delta_conv[delta_idx], N
                    );
                    k_ag_pf_gdn_scan<<<LOCAL_LIN_NV * 32, 64, 0, K.st>>>(
                        K.gdn_qn_d, K.gdn_kn_d, K.gdn_vc_d, K.gdn_bt_d, K.gdn_dc_d,
                        K.delta_S[delta_idx], K.attn_out_d, N
                    );
                    k_ag_pf_gdn_norm_gate_q8<<<dim3(LOCAL_LIN_NV, N), 128, 0, K.st>>>(
                        K.attn_out_d, K.z_d, lw.lin_norm, K.qx_v, K.qx_s, N, hp.rms_eps
                    );
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, LOCAL_LIN_V, {
                        { lw.out_proj.v, lw.out_proj.s, K.y_d, D, 0, 1.0f },
                    });
                } else {
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, D, {
                        { lw.q_proj.v,      lw.q_proj.s,      K.qkv_d,    LOCAL_NQ * 2 * HD,   0, 1.0f },
                        { lw.k_proj.v,      lw.k_proj.s,      K.k_tmp_d,  NKV * HD,            0, 1.0f },
                        { lw.v_proj.v,      lw.v_proj.s,      K.v_tmp_d,  NKV * HD,            0, 1.0f },
                        { lw.idx_qk_proj.v, lw.idx_qk_proj.s, K.idx_qk_d, (IDX_H + 1) * IDX_D, 0, 1.0f },
                    });
                    k_ag_qsa_prep_kv<<<dim3(LOCAL_NQ + NKV + IDX_H + 1, N), 256, 0, K.st>>>(
                        K.qkv_d, K.k_tmp_d, K.v_tmp_d, K.idx_qk_d,
                        lw.q_norm, lw.k_norm, lw.idx_q_norm, K.inv_freq_d, hp.yarn_mscale, hp.rms_eps,
                        K.q_tmp_d, K.gate_tmp_d, K.iq_d,
                        K.k_cache[global_idx], K.v_cache[global_idx], K.idx_k_cache[global_idx],
                        K.host_k_ptrs_d[global_idx], K.host_v_ptrs_d[global_idx], c, eff_vram_mask, pos0, N,
                        eff_vram_base, eff_host_base, eff_ring_base, eff_ring_mask
                    );
                    if (n_new_blks > 0) {
                        k_ag_qsa_pool_blocks<<<n_new_blks, IDX_D, 0, K.st>>>(
                            K.idx_k_cache[global_idx], lw.idx_k_norm, K.inv_freq_d, hp.yarn_mscale, hp.rms_eps,
                            K.idx_blk_cache[global_idx] + size_t(eff_blk_base) * IDX_D, nullptr, pooled_blks, n_new_blks,
                            eff_ring_base, eff_ring_mask
                        );
                    }
                    const int vram_start = std::max(0, pos0 + N - eff_vram_cap);
                    if (new_total_blks > IDX_TOPK) {
                        for (int st0 = 0; st0 < N; st0 += SCORE_TILE) {
                            const int st_n = std::min(SCORE_TILE, N - st0);
                            const int pb_hi = (pos0 + st0 + st_n) / IDX_COMP;
                            k_ag_pf_qsa_score_tiled<<<dim3((pb_hi + 63) / 64, (st_n + 63) / 64), 256, 0, K.st>>>(
                                K.iq_d + size_t(st0) * IDX_H * IDX_D, K.idx_blk_cache[global_idx] + size_t(eff_blk_base) * IDX_D, K.blk_scores_d, pos0 + st0, st_n, max_blks
                            );
                            k_ag_qsa_topk_blocks<<<st_n, 256, 0, K.st>>>(
                                K.blk_scores_d, K.sel_blks_d + size_t(st0) * IDX_TOPK, nullptr, pos0 + st0, st_n, max_blks
                            );
                        }
                    }
                    k_ag_pf_qsa_flash_gqa6<<<dim3(AG_PF_ATTN_SPLITS, N), 64, 0, K.st>>>(
                        K.q_tmp_d, K.k_cache[global_idx], K.v_cache[global_idx], K.sel_blks_d,
                        K.attn_part_o, K.attn_part_m, K.attn_part_l,
                        K.host_k_ptrs_d[global_idx], K.host_v_ptrs_d[global_idx], vram_start, eff_vram_mask, pos0, N,
                        eff_vram_base, eff_host_base
                    );
                    k_ag_pf_qsa_combine_gate_q8<<<dim3(LOCAL_NQ, N), HD, 0, K.st>>>(
                        K.attn_part_o, K.attn_part_m, K.attn_part_l, K.gate_tmp_d, K.qx_v, K.qx_s, N
                    );
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, LOCAL_Q_DIM, {
                        { lw.o_proj.v, lw.o_proj.s, K.y_d, D, 0, 1.0f },
                    });
                }
            }
            if (glob) ++global_idx; else ++delta_idx;

            rec0(l, 3);
            if (sp_layer) launch_pf_sp_rs_inject(N);
            else          launch_pf_allreduce_inject(N);
            rec0(l, 4);

            // 3. MLP HC (+ SP Router + Top-10 + Shared Gate Dot on N/4 tokens!)
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                const auto & lw = K.layers[l];
                (void) hipSetDevice(K.dev);
                const int t_off = sp_layer ? q0[c] : 0;
                const int n_loc = sp_layer ? (q0[c + 1] - q0[c]) : N;
                launch_hc_slice_pf(K, lw.mlp_hc, t_off, n_loc, true, true);

                if (sp_layer) {
                    ag_launch_q8_gemm_multi(K.st, K.qx_v + size_t(t_off) * D, K.qx_s + size_t(t_off) * (D / 32), n_loc, D, {
                        { lw.router.v, lw.router.s, K.router_d + size_t(t_off) * N_EXP, N_EXP, 0, 1.0f },
                    });
                    k_ag_router_topk_and_sh_act<<<n_loc, 256, 0, K.st>>>(
                        K.router_d + size_t(t_off) * N_EXP,
                        K.top_ids_d + size_t(t_off) * TOP_K,
                        K.top_w_d + size_t(t_off) * TOP_K,
                        nullptr, nullptr, nullptr, nullptr, n_loc
                    );
                    k_ag_dot_vec<<<n_loc, 256, 0, K.st>>>(
                        K.x_d + size_t(t_off) * D, lw.sh_gate_vec, K.sh_gate_s_d + t_off, n_loc
                    );
                }
            }
            rec0(l, 5);
            if (sp_layer) launch_pf_sp_ag_q8(N, true);
            rec0(l, 6);

            // 4. Expert-Grouped MXFP4 MoE GEMM + Shared Expert + Lossless FP32 Reduce
            for (int c = 0; c < TP; ++c) {
                auto & K = C[c];
                const auto & lw = K.layers[l];
                (void) hipSetDevice(K.dev);

                if (!sp_layer) {
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, D, {
                        { lw.router.v,  lw.router.s,  K.router_d, N_EXP,          0, 1.0f },
                        { lw.sh_gate.v, lw.sh_gate.s, K.sh_g_d,   LOCAL_SH_INTER, 0, 1.0f },
                        { lw.sh_up.v,   lw.sh_up.s,   K.sh_u_d,   LOCAL_SH_INTER, 0, 1.0f },
                    });
                    k_ag_router_topk_and_sh_act<<<N, 256, 0, K.st>>>(
                        K.router_d, K.top_ids_d, K.top_w_d, K.sh_g_d, K.sh_u_d, K.sh_qv, K.sh_qs, N
                    );
                    k_ag_dot_vec<<<N, 256, 0, K.st>>>(K.x_d, lw.sh_gate_vec, K.sh_gate_s_d, N);
                } else {
                    ag_launch_q8_gemm_multi(K.st, K.qx_v, K.qx_s, N, D, {
                        { lw.sh_gate.v, lw.sh_gate.s, K.sh_g_d, LOCAL_SH_INTER, 0, 1.0f },
                        { lw.sh_up.v,   lw.sh_up.s,   K.sh_u_d, LOCAL_SH_INTER, 0, 1.0f },
                    });
                    k_ag_silu_mul<<<(N * LOCAL_SH_INTER + 255) / 256, 256, 0, K.st>>>(
                        K.sh_g_d, K.sh_u_d, K.sh_g_d, N * LOCAL_SH_INTER
                    );
                    k_ag_pf_quant_q8<<<dim3(((LOCAL_SH_INTER / 4) + 255) / 256, N), 256, 0, K.st>>>(
                        K.sh_g_d, K.sh_qv, K.sh_qs, N, LOCAL_SH_INTER
                    );
                }

                launch_moe_grouped_3b_pf(K, lw, N);

                k_ag_pf_q8_gemm_k160<<<dim3(D / 64, (N + 31) / 32), 128, 0, K.st>>>(
                    K.sh_qv, K.sh_qs, lw.sh_down.v, lw.sh_down.s, K.sh_out_d, N
                );
                k_ag_pf_moe_reduce_shared_fp32<<<dim3(((D / 4) + 255) / 256, N), 256, 0, K.st>>>(
                    K.moe_slot_out_d, K.moe_inv_pos_d, K.top_w_d, K.sh_out_d, K.sh_gate_s_d, K.y_d, N
                );
            }

            rec0(l, 7);
            if (sp_layer) launch_pf_sp_rs_inject(N);
            else          launch_pf_allreduce_inject(N);
            rec0(l, 8);
        }

        auto print_prof = [&](const char * tag, double tot_ms) {
            if (!prof) return;
            (void) hipSetDevice(C[0].dev);
            double hc_ms = 0, ag_ms = 0, gdn_ms = 0, qsa_ms = 0, moe_ms = 0, rs_ms = 0;
            for (int l = 0; l < NL; ++l) {
                float d01 = 0, d12 = 0, d23 = 0, d34 = 0, d45 = 0, d56 = 0, d67 = 0, d78 = 0;
                (void) hipEventElapsedTime(&d01, ev[l][0], ev[l][1]);
                (void) hipEventElapsedTime(&d12, ev[l][1], ev[l][2]);
                (void) hipEventElapsedTime(&d23, ev[l][2], ev[l][3]);
                (void) hipEventElapsedTime(&d34, ev[l][3], ev[l][4]);
                (void) hipEventElapsedTime(&d45, ev[l][4], ev[l][5]);
                (void) hipEventElapsedTime(&d56, ev[l][5], ev[l][6]);
                (void) hipEventElapsedTime(&d67, ev[l][6], ev[l][7]);
                (void) hipEventElapsedTime(&d78, ev[l][7], ev[l][8]);
                hc_ms  += d01 + d45;
                ag_ms  += d12 + d56;
                if (is_global_layer(l)) qsa_ms += d23; else gdn_ms += d23;
                moe_ms += d67;
                rs_ms  += d34 + d78;
                for (int k = 0; k < 9; ++k) (void) hipEventDestroy(ev[l][k]);
            }
            fprintf(stderr, "agnes prof %s N=%d pos0=%d: ple_wait=%.2f | hc+rtr=%.1f ag=%.1f gdn=%.1f qsa=%.1f moe=%.1f rs=%.1f | tot=%.1f ms -> %.1f t/s\n",
                    tag, N, pos0, ple_wait_ms, hc_ms, ag_ms, gdn_ms, qsa_ms, moe_ms, rs_ms, tot_ms, (N * 1000.0) / tot_ms);
        };

        if (df2.enabled) {
            if (use_sp) {
                for (int c = 1; c < TP; ++c) {
                    (void) hipSetDevice(C[c].dev);
                    (void) hipEventRecord(C[c].ev_sync, C[c].st);
                    (void) hipSetDevice(C[0].dev);
                    (void) hipStreamWaitEvent(C[0].st, C[c].ev_sync, 0);
                }
            }
            hipStream_t sts[TP];
            get_streams(sts);
            df2.ingest_taps(df2.ctx_taps_d, N, pos0, sts);
        }
        cur_pos += N;
        pooled_blks = new_total_blks;

        if (qz_env_on("QZ_AGNES_PROF")) {
            for (int c = 0; c < TP; ++c) { (void) hipSetDevice(C[c].dev); (void) hipStreamSynchronize(C[c].st); }
            const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
            if (prof) print_prof("prefill chunk", tot_ms);
            else fprintf(stderr, "agnes prof prefill chunk N=%d pos0=%d: ple_wait=%.2f ms, tot=%.2f ms -> %.1f t/s\n",
                         N, pos0, ple_wait_ms, tot_ms, (N * 1000.0) / tot_ms);
        }
        return 0;
    }
};

} // namespace agnes
