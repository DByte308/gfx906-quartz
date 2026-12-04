// Qwen4-35B-A3B (general.architecture qwen4exp): the shape quartz's engine is built for,
// checked against every GGUF key it depends on and every tensor (PLAN_QWEN4.md §4b,
// PLAN_QWEN4_ENGINE.md §1). Model-hardcoded by design, like the other archs. Included
// inside namespace q40.
#pragma once

constexpr int D = 2048;                  // hidden
constexpr int HC = 4, HCR = 256;         // GatedResidual streams, low rank
constexpr int HCD = HC * D;              // the residual: 4 streams, 8192
constexpr int NL = 40, NLA = NL + 1;     // trunk layers, + the MTP block (blk.40)
constexpr int MTP = NL;                  // the nextn block's layer index
constexpr int ATT_EVERY = 4;             // (il + 1) % 4 == 0: full attention, else GDN
constexpr int NATT = NL / ATT_EVERY + 1; // attention layers with the MTP block's: 11
constexpr int NRECR = NL - NL / ATT_EVERY;   // GDN layers: 30
constexpr int HQ = 16, HKV = 2, HD = 256, ROPE = 64;
constexpr int AQ = HQ * 2 * HD;          // attn_q rows: [q | gate] per head, 8192
constexpr int AKV = HKV * HD;            // attn_k / attn_v rows, 512
constexpr int HK = 16, HV = 32, SS = 128, NCONV = 4;   // GDN: k heads, v heads, head dim, conv
constexpr int GV = HV * SS;              // v width = z width = ssm_out K, 4096
constexpr int CCH = 2 * HK * SS + GV;    // conv channels q | k | v, 8192
constexpr int QKVZ = CCH + GV;           // attn_qkv_gate rows, 12288
constexpr int NE = 256, NE_USED = 8, FFE = 512, FFS = 512;   // experts, shared expert
constexpr int NIDX = 4, IDXD = 128, IDX_TOPK = 2048, CRATIO = 4;   // QSA indexer
constexpr int QSA_MAXCTX = 262144;        // supported single-stream serving context
constexpr int QSA_SHORT_POOLS = 2048;    // single-block sort up to 8K tokens
constexpr int QSA_FIRST = IDX_TOPK + CRATIO - 1;    // position of the first pruned group
constexpr int P4_M = 2048;                // maximum rows per prefill chunk
constexpr int PLE_LAYER = 1, PLE_DIM = 128, NGRAM = 3, PLE_HPN = 8;
constexpr int PLE_HEADS = (NGRAM - 1) * PLE_HPN;     // 16 table heads: n = 2, 3 x 8
constexpr int64_t PLE_ROWS = 160003584;              // the table, padded by the converter
constexpr int VOCAB = 248320;

inline bool is_attn(int il) { return il == MTP || (il + 1) % ATT_EVERY == 0; }

struct hparams {
    float eps = 1e-6f, rope_base = 0, expert_scale = 1.0f;
    int ctx_train = 0;
    int32_t eos = -1, ple_eos = -1, ple_img = -1;
    uint64_t ple_mul[NGRAM] = {};                    // the n-gram hash's per-position multipliers
    uint32_t ple_off[PLE_HEADS] = {}, ple_vocab[PLE_HEADS] = {};   // table row ranges per head
};

// the GGUF keys quartz depends on, and a failure message for every mismatch
static inline bool parse(const qz_gguf & g, hparams & h) {
    bool ok = true;
    auto K = [](const char * k) { return std::string("qwen4exp.") + k; };
    auto u = [&](const char * k, int64_t want) {
        const std::string s = K(k);
        const int64_t got = g.key(s.c_str()) < 0 ? -1 : (int64_t) g.u32(s.c_str());
        if (got != want) { fprintf(stderr, "qwen4: %s is %" PRId64 ", quartz supports %" PRId64 "\n", s.c_str(), got, want); ok = false; }
    };
    auto arr = [&](const char * k, const std::vector<int64_t> & want, bool required) {
        const std::string s = K(k);
        const std::vector<int64_t> got = g.ints(s.c_str());
        if (got.empty() && !required) return false;
        if (got != want) {
            fprintf(stderr, "qwen4: %s is [", s.c_str());
            for (size_t i = 0; i < got.size(); i++) fprintf(stderr, "%s%" PRId64, i ? ", " : "", got[i]);
            fprintf(stderr, "], quartz supports [");
            for (size_t i = 0; i < want.size(); i++) fprintf(stderr, "%s%" PRId64, i ? ", " : "", want[i]);
            fprintf(stderr, "]\n");
            ok = false;
        }
        return true;
    };
    auto f = [&](const char * k, float def, bool required) {
        const std::string s = K(k);
        if (g.key(s.c_str()) < 0) {
            if (required) { fprintf(stderr, "qwen4: missing %s\n", s.c_str()); ok = false; }
            return def;
        }
        return g.f32(s.c_str());
    };
    u("block_count", NLA);
    u("nextn_predict_layers", 1);
    u("embedding_length", D);
    u("attention.head_count", HQ);
    u("attention.head_count_kv", HKV);
    u("attention.key_length", HD);
    u("attention.value_length", HD);
    u("rope.dimension_count", ROPE);
    arr("rope.dimension_sections", {11, 11, 10, 0}, true);
    u("expert_count", NE);
    u("expert_used_count", NE_USED);
    u("expert_feed_forward_length", FFE);
    u("expert_shared_feed_forward_length", FFS);
    u("ssm.conv_kernel", NCONV);
    u("ssm.state_size", SS);
    u("ssm.group_count", HK);
    u("ssm.time_step_rank", HV);
    u("ssm.inner_size", GV);
    u("hyper_connection.count", HC);
    u("hyper_connection.low_rank", HCR);
    u("attention.indexer.head_count", NIDX);
    u("attention.indexer.key_length", IDXD);
    u("attention.indexer.top_k", IDX_TOPK);
    // the layer layout: recurrent_layers when present (the #33626 converter writes it),
    // else full_attention_interval (older files), as llama.cpp reads it
    std::vector<int64_t> recr(NLA), ratios(NLA);
    for (int il = 0; il < NLA; il++) { recr[il] = !is_attn(il); ratios[il] = is_attn(il) ? CRATIO : 0; }
    if (!arr("attention.recurrent_layers", recr, false)) u("full_attention_interval", ATT_EVERY);
    arr("attention.compress_ratios", ratios, true);
    // PLE: one layer, the n-gram hash constants are read, not fixed
    arr("ple.layers", {PLE_LAYER}, true);
    u("ple.ngram_size", NGRAM);
    u("ple.heads_per_ngram", PLE_HPN);
    u("ple.conv_kernel", NCONV);
    u("embedding_length_per_layer_input", PLE_DIM);
    const std::vector<int64_t> mul = g.ints(K("ple.layer_multipliers").c_str()),
                               off = g.ints(K("ple.head_offsets").c_str()),
                               voc = g.ints(K("ple.head_vocab_sizes").c_str());
    if ((int) mul.size() != NGRAM || (int) off.size() != PLE_HEADS || (int) voc.size() != PLE_HEADS) {
        fprintf(stderr, "qwen4: ple.layer_multipliers / head_offsets / head_vocab_sizes must have %d / %d / %d entries\n",
                NGRAM, PLE_HEADS, PLE_HEADS);
        ok = false;
    } else {
        for (int i = 0; i < NGRAM; i++) h.ple_mul[i] = (uint64_t) mul[i];
        for (int i = 0; i < PLE_HEADS; i++) {
            if (voc[i] <= 0 || off[i] < 0 || off[i] + voc[i] > PLE_ROWS) {
                fprintf(stderr, "qwen4: PLE head %d range [%" PRId64 ", +%" PRId64 ") is outside the %" PRId64 "-row table\n",
                        i, off[i], voc[i], PLE_ROWS);
                ok = false;
                continue;
            }
            h.ple_off[i] = (uint32_t) off[i];
            h.ple_vocab[i] = (uint32_t) voc[i];
        }
    }
    h.ple_eos = (int32_t) g.u32(K("ple.eos_token_id").c_str(), (uint32_t) -1);
    h.ple_img = (int32_t) g.u32(K("ple.image_token_id").c_str(), (uint32_t) h.ple_eos);
    if (h.ple_eos < 0) { fprintf(stderr, "qwen4: missing qwen4exp.ple.eos_token_id\n"); ok = false; }
    h.eps = f("attention.layer_norm_rms_epsilon", 0, true);
    h.rope_base = f("rope.freq_base", 0, true);
    h.expert_scale = f("expert_weights_scale", 1.0f, false);   // absent: llama.cpp's 0 means unscaled
    if (h.expert_scale == 0.0f) h.expert_scale = 1.0f;
    h.ctx_train = (int) g.u32(K("context_length").c_str(), 0);
    h.eos = (int32_t) g.u32("tokenizer.ggml.eos_token_id", (uint32_t) -1);
    const std::string pre = g.str("tokenizer.ggml.pre");
    if (pre != "qwen4" && pre != "qwen35") {
        fprintf(stderr, "qwen4: tokenizer.ggml.pre is \"%s\", quartz supports \"qwen4\" (or \"qwen35\")\n", pre.c_str());
        ok = false;
    }
    return ok;
}

// the dims and type of every tensor quartz reads, and no other tensor may be in the file
static inline bool check_tensors(const qz_gguf & g) {
    bool ok = true;
    int n = 0;
    char nm[96];
    auto t = [&](const char * name, std::initializer_list<int64_t> dims, ggml_type ty) { ok &= g.shape(name, dims, ty); n++; };
    auto b = [&](int il, const char * suf, std::initializer_list<int64_t> dims, ggml_type ty) {
        snprintf(nm, sizeof(nm), "blk.%d.%s", il, suf); t(nm, dims, ty);
    };
    const ggml_type Q = GGML_TYPE_Q8_0, F = GGML_TYPE_F32, BF = GGML_TYPE_BF16, H = GGML_TYPE_F16;
    t("token_embd.weight", {D, VOCAB}, Q);
    t("output.weight", {D, VOCAB}, Q);
    t("output_hc_norm.weight", {HCD}, F);
    t("output_hc_down.weight", {HCD, HCR}, Q);
    t("output_hc_up.weight", {HCR, HCD}, Q);
    t("per_layer_token_embd.weight", {PLE_DIM, PLE_ROWS}, Q);
    for (int il = 0; il < NLA; il++) {
        for (const char * br : {"attn", "ffn"}) {   // the two GatedResidual instances
            char s[64];
            snprintf(s, sizeof(s), "hc_%s_norm.weight", br);        b(il, s, {HCD}, F);
            snprintf(s, sizeof(s), "hc_%s_down_inject.weight", br); b(il, s, {HCD, HCR + HC}, Q);
            snprintf(s, sizeof(s), "hc_%s_up.weight", br);          b(il, s, {HCR, HCD}, Q);
        }
        b(il, "ffn_gate_inp.weight", {D, NE}, F);
        b(il, "ffn_gate_inp_shexp.weight", {D}, F);
        b(il, "ffn_gate_exps.weight", {D, FFE, NE}, Q);
        b(il, "ffn_up_exps.weight", {D, FFE, NE}, Q);
        b(il, "ffn_down_exps.weight", {FFE, D, NE}, Q);
        b(il, "ffn_gate_shexp.weight", {D, FFS}, Q);
        b(il, "ffn_up_shexp.weight", {D, FFS}, Q);
        b(il, "ffn_down_shexp.weight", {FFS, D}, Q);
        if (is_attn(il)) {
            b(il, "attn_q.weight", {D, AQ}, Q);
            b(il, "attn_k.weight", {D, AKV}, Q);
            b(il, "attn_v.weight", {D, AKV}, Q);
            b(il, "attn_q_norm.weight", {HD}, F);
            b(il, "attn_k_norm.weight", {HD}, F);
            b(il, "attn_output.weight", {HQ * HD, D}, Q);
            b(il, "indexer.q_proj.weight", {D, NIDX * IDXD}, BF);
            b(il, "indexer.k_proj.weight", {D, IDXD}, BF);
            b(il, "indexer.q_norm.weight", {IDXD}, F);
            b(il, "indexer.k_norm.weight", {IDXD}, F);
        } else {
            b(il, "attn_qkv_gate.weight", {D, QKVZ}, Q);
            b(il, "ssm_conv1d.weight", {NCONV, CCH}, F);
            b(il, "ssm_a", {HV}, F);
            b(il, "ssm_dt.bias", {HV}, F);
            b(il, "ssm_beta_alpha.weight", {D, 2 * HV}, Q);
            b(il, "ssm_norm.weight", {SS}, F);
            b(il, "ssm_out.weight", {GV, D}, Q);
        }
        if (il == PLE_LAYER) {
            b(il, "ple_key.weight", {D, HCD}, Q);
            b(il, "ple_value.weight", {D, D}, Q);
            b(il, "ple_conv1d.weight", {NCONV, HCD}, H);
            b(il, "ple_norm_key.weight", {HCD}, F);
            b(il, "ple_norm_query.weight", {HCD}, F);
            b(il, "ple_norm_conv.weight", {HCD}, F);
        }
        if (il == MTP) {
            b(il, "nextn.eh_proj.weight", {2 * D, D}, Q);
            b(il, "nextn.enorm.weight", {D}, F);
            b(il, "nextn.hnorm.weight", {HCD}, F);
            b(il, "nextn.hc_head_norm.weight", {HCD}, F);
            b(il, "nextn.hc_head_down.weight", {HCD, HCR}, Q);
            b(il, "nextn.hc_head_up.weight", {HCR, HCD}, Q);
        }
    }
    if (gguf_get_n_tensors(g.ctx) != n) {
        fprintf(stderr, "qwen4: the file has %" PRId64 " tensors, quartz knows %d\n", gguf_get_n_tensors(g.ctx), n);
        ok = false;
    }
    return ok;
}
