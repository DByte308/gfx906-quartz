// Per-card weight slices for TP2 (PLAN_QWEN4_ENGINE.md §3-4). Card c of nc owns:
//   GDN      k heads [8c, +8) with their q / k rows and conv channels, the v heads tiled on
//            them (v head h belongs to k head h % 16, as qwen35 and llama.cpp's delta net:
//            card c's v heads are (j / 8) * 16 + 8c + j % 8), their z rows, beta / alpha
//            rows, dt / a entries and ssm_out contraction blocks;
//   attention q heads [8c, +8) ([q | gate] rows), kv head c — whole GQA groups — and the
//            attn_output contraction blocks of its heads;
//   experts  1/nc of every expert's FF (gate / up rows [256c, +256) of each expert, down
//            contraction blocks [8c, +8)), the shared expert likewise;
//   head     vocabulary rows [V c / nc, +V / nc).
// Replicated: GatedResidual (every hc_* and output_hc_*), routers, norms, the BF16 indexer,
// PLE's projections and conv, the nextn head tensors. token_embd and the PLE table live in
// pinned host memory once (qwen4_model.cpp). Included inside namespace q40.
#pragma once

static inline void q40_range(std::vector<int32_t> & v, int a, int n) {
    for (int i = 0; i < n; i++) v.push_back(a + i);
}

// local v head j of card c, nc cards
static inline int q40_vhead(int card, int j, int nc) {
    const int kl = HK / nc;
    return (j / kl) * HK + kl * card + j % kl;
}

// slice of tensor `name` for card of nc. Returns false for a replicated tensor
static inline bool q40_tp_spec(const char * name, int card, int nc, int64_t ne1, qz_slice & s) {
    s.rows.clear();
    s.cols.clear();
    const int c = card, kl = HK / nc, vl = HV / nc;
    if (strcmp(name, "output.weight") == 0) {
        q40_range(s.rows, (int) (ne1 / nc) * c, (int) (ne1 / nc));
        return true;
    }
    if (strncmp(name, "blk.", 4) != 0) return false;
    const char * suf = strchr(name + 4, '.');
    if (!suf) return false;
    suf++;
    auto is = [&](const char * x) { return strcmp(suf, x) == 0; };
    auto qkv = [&]() {   // conv channel rows q | k | v
        q40_range(s.rows, kl * SS * c, kl * SS);
        q40_range(s.rows, HK * SS + kl * SS * c, kl * SS);
        for (int j = 0; j < vl; j++) q40_range(s.rows, 2 * HK * SS + q40_vhead(c, j, nc) * SS, SS);
    };
    if (is("attn_qkv_gate.weight")) {                 // rows q | k | v | z
        qkv();
        for (int j = 0; j < vl; j++) q40_range(s.rows, CCH + q40_vhead(c, j, nc) * SS, SS);
    } else if (is("ssm_conv1d.weight")) {
        qkv();
    } else if (is("ssm_beta_alpha.weight")) {         // rows beta[HV] | alpha[HV]
        for (int j = 0; j < vl; j++) s.rows.push_back(q40_vhead(c, j, nc));
        for (int j = 0; j < vl; j++) s.rows.push_back(HV + q40_vhead(c, j, nc));
    } else if (is("ssm_dt.bias") || is("ssm_a")) {
        for (int j = 0; j < vl; j++) s.cols.push_back(q40_vhead(c, j, nc));
    } else if (is("ssm_out.weight")) {                // contraction: 4 blocks of 32 per v head
        for (int j = 0; j < vl; j++) q40_range(s.cols, q40_vhead(c, j, nc) * (SS / 32), SS / 32);
    } else if (is("attn_q.weight")) {                 // 16 heads x (256 q + 256 gate)
        q40_range(s.rows, AQ / nc * c, AQ / nc);
    } else if (is("attn_k.weight") || is("attn_v.weight")) {   // 2 kv heads x 256 (pair-replicated when nc > HKV)
        const int kvn = nc > HKV ? HKV : nc;
        const int kvc = nc > HKV ? (c * HKV / nc) : c;
        q40_range(s.rows, AKV / kvn * kvc, AKV / kvn);
    } else if (is("attn_output.weight")) {            // contraction: 128 blocks of 32
        q40_range(s.cols, HQ * HD / 32 / nc * c, HQ * HD / 32 / nc);
    } else if (is("ffn_gate_exps.weight") || is("ffn_up_exps.weight")) {   // rows: expert e's FFE rows at e * FFE
        for (int e = 0; e < NE; e++) q40_range(s.rows, e * FFE + FFE / nc * c, FFE / nc);
    } else if (is("ffn_down_exps.weight")) {          // contraction: 16 blocks of 32, every expert's rows
        q40_range(s.cols, FFE / 32 / nc * c, FFE / 32 / nc);
    } else if (is("ffn_gate_shexp.weight") || is("ffn_up_shexp.weight")) {
        q40_range(s.rows, FFS / nc * c, FFS / nc);
    } else if (is("ffn_down_shexp.weight")) {
        q40_range(s.cols, FFS / 32 / nc * c, FFS / 32 / nc);
    } else {
        return false;
    }
    return true;
}

// Pipeline-parallel pairs (2x2 when QZ_NC == 4: two TP2 pairs, layers [0,21) on cards 0,1
// and layers [21,40) + MTP + LM head on cards 2,3: the head, MTP and the drafter make the
// second pair the fuller one, so the first takes layer 20). When QZ_NC == 2 (Q4_PP == 1), all
// stage helpers constant-fold away with zero overhead on the TP2 build.
// make tp4_tp (-DQZ_QWEN4_TP4): four cards as one 4-way tensor-parallel group instead
// (Q4_TP 4, Q4_PP 1, the head on all four).
#if QZ_NC == 4 && defined(QZ_QWEN4_TP4)
#define Q4_TP 4
#define Q4_PP 1
#else
#define Q4_TP 2
#define Q4_PP (QZ_NC / 2)
#endif
// The attention KV cache as Q8_0 (make kvq8 / tp4-kvq8: -DQZ_QWEN4_KV_Q8): 256 int8 and 8 f16
// scales a row (272 B) in two planes per K and V, against 512 B of f16. A build choice, so
// the f16 build's kernels carry no Q8 code.
#ifdef QZ_QWEN4_KV_Q8
constexpr bool Q4_KV_Q8 = true;
#else
constexpr bool Q4_KV_Q8 = false;
#endif
constexpr int Q4_SPLIT = 21;
constexpr int Q4_HEAD0 = Q4_PP == 1 ? 0 : QZ_NC - 2;   // first card of the head-owning group (0, or 2 for 2x2)
constexpr int Q4_PP_ROW = HCD + D;    // a row in the stage handoff: R, then DFlash2 tap 0 (layer 20, stage 0's)

static inline constexpr int  q4_stage(int c) { return Q4_PP == 1 ? 0 : (c >> 1); }
static inline constexpr int  q4_local(int c) { return Q4_PP == 1 ? c : (c & 1); }
static inline constexpr int  q4_peer(int c)  { return c ^ 1; }
static inline constexpr int  q4_layer_begin(int c) { return Q4_PP == 1 ? 0 : (c < 2 ? 0 : Q4_SPLIT); }
static inline constexpr int  q4_layer_end(int c)   { return Q4_PP == 1 ? NL : (c < 2 ? Q4_SPLIT : NL); }
static inline constexpr bool q4_owns_head(int c)   { return Q4_PP == 1 ? true : (c >= 2); }
static inline constexpr bool q4_owns_layer(int c, int il) {
    if constexpr (Q4_PP == 1) return true;
    return il == MTP ? (c >= 2) : (c < 2 ? il < Q4_SPLIT : il >= Q4_SPLIT);
}
static inline constexpr int  q4_stage_recr(int stage) {
    if constexpr (Q4_PP == 1) return NRECR;
    return stage == 0 ? (Q4_SPLIT - Q4_SPLIT / ATT_EVERY) : (NRECR - (Q4_SPLIT - Q4_SPLIT / ATT_EVERY));
}
static inline constexpr int  q4_stage_attn(int stage) {
    if constexpr (Q4_PP == 1) return NL / ATT_EVERY;
    return stage == 0 ? (Q4_SPLIT / ATT_EVERY) : (NL / ATT_EVERY - Q4_SPLIT / ATT_EVERY);
}

// the loader's hook: TP slice inside each card's group (TP2 or TP4)
static inline bool q40_tp_slice(const char * name, int card, int64_t ne1, qz_slice & s) {
    return q40_tp_spec(name, q4_local(card), Q4_TP, ne1, s);
}

// the tensors read a few rows at a time, in pinned host memory once for every card
static inline bool q40_host_tensor(const char * name) {
    return strcmp(name, "token_embd.weight") == 0 || strcmp(name, "per_layer_token_embd.weight") == 0;
}

// tensors card `c` should skip during load: host tensors on c > 0, and non-owned stage tensors in 2x2
static inline bool q40_skip_tensor(int c, const char * name) {
    if (c > 0 && q40_host_tensor(name)) return true;
    if constexpr (Q4_PP == 2) {
        if (strncmp(name, "blk.", 4) == 0) {
            const int il = (int) strtol(name + 4, nullptr, 10);
            return !q4_owns_layer(c, il);
        }
        if (strcmp(name, "output.weight") == 0 || strncmp(name, "output_hc_", 10) == 0)
            return !q4_owns_head(c);
    }
    return false;
}
