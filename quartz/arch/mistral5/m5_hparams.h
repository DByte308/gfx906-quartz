// NemoChonk Nano 95B A7B. Included inside namespace m5.
#pragma once

constexpr int NL = 40, NLA = NL + 1;   // trunk, then the optional NextN block
constexpr int D = 3072, VOCAB = 262144, HC = 3;
constexpr int HQ = 16, HD = 256, IDX_HEADS = 4, IDX_DIM = 128;
constexpr int GROUPS = 24, STATE = 128, INNER = 1536, CONV = 4, R = 3;  // GDP updates
constexpr int NE = 512, LATENT = 768, FF = 12288, FF_EXP = 4096;

struct layer {
    int n_head_kv = 0, n_ff = 0, n_ff_exp = 0;
    bool recurrent() const { return n_head_kv == 0; }
    const char * ffn() const { return n_ff_exp ? "MoE" : n_ff ? "dense" : "none"; }
};

struct hparams {
    std::string name, router_bias_space;
    int n_layer_all, n_nextn, ctx_train, n_embd, n_vocab, n_stream;
    int n_head, key_length, value_length, idx_heads, idx_dim, idx_top_k;
    int n_expert, n_used, n_shared, gating_func, latent;
    int ssm_conv, ssm_groups, ssm_state, ssm_dt_rank, ssm_inner;
    float rope_base, rms_eps, ln_eps, expert_scale, ssm_decay_min;
    bool expert_norm, has_mtp;
    layer layers[NLA];
};

// The file may retain all 41 metadata entries after stripping the MTP tensors.
// Any blk.40 tensor commits the file to the full draft block.
static bool parse(const qz_gguf & g, hparams & h) {
    h.name = g.str("general.name");
    h.has_mtp = false;
    for (int64_t i = 0; i < gguf_get_n_tensors(g.ctx); ++i)
        if (!strncmp(gguf_get_tensor_name(g.ctx, i), "blk.40.", 7)) h.has_mtp = true;

    bool ok = true;
    auto key = [](const char * k) { return std::string("nemochonk.") + k; };
    auto required = [&](const std::string & k, gguf_type type) {
        const int64_t id = g.key(k.c_str());
        if (id < 0) fprintf(stderr, "mistral5: missing %s\n", k.c_str());
        else if (gguf_get_kv_type(g.ctx, id) != type)
            fprintf(stderr, "mistral5: %s has GGUF type %d, expected %d\n", k.c_str(),
                    (int) gguf_get_kv_type(g.ctx, id), (int) type);
        else return true;
        ok = false;
        return false;
    };
    auto u = [&](const char * k, uint32_t want) {
        const std::string s = key(k);
        if (!required(s, GGUF_TYPE_UINT32)) return 0;
        const uint32_t got = g.u32(s.c_str());
        if (got != want) {
            fprintf(stderr, "mistral5: %s is %u, expected %u\n", s.c_str(), got, want);
            ok = false;
        }
        return (int) got;
    };
    auto f = [&](const char * k, float want) {
        const std::string s = key(k);
        if (!required(s, GGUF_TYPE_FLOAT32)) return 0.0f;
        const float got = g.f32(s.c_str());
        if (got != want) {
            fprintf(stderr, "mistral5: %s is %.9g, expected %.9g\n", s.c_str(), got, want);
            ok = false;
        }
        return got;
    };

    const bool trunk_only = !h.has_mtp && g.u32("nemochonk.block_count") == NL;
    h.n_layer_all = u("block_count", trunk_only ? NL : NLA);
    h.n_nextn = trunk_only && g.key("nemochonk.nextn_predict_layers") < 0 ? 0 :
                u("nextn_predict_layers", trunk_only ? 0 : 1);
    h.ctx_train = u("context_length", 1048576);
    h.n_embd = u("embedding_length", D);
    h.n_vocab = u("vocab_size", VOCAB);
    h.n_stream = u("hyper_connection.count", HC);
    h.n_head = u("attention.head_count", HQ);
    h.key_length = u("attention.key_length", HD);
    h.value_length = u("attention.value_length", HD);
    h.rope_base = f("rope.freq_base", 10000.0f);
    h.rms_eps = f("attention.layer_norm_rms_epsilon", 1e-5f);
    h.ln_eps = f("attention.layer_norm_epsilon", 1e-6f);
    h.idx_heads = u("attention.indexer.head_count", IDX_HEADS);
    h.idx_dim = u("attention.indexer.key_length", IDX_DIM);
    h.idx_top_k = u("attention.indexer.top_k", 2048);
    h.ssm_conv = u("ssm.conv_kernel", CONV);
    h.ssm_groups = u("ssm.group_count", GROUPS);
    h.ssm_state = u("ssm.state_size", STATE);
    h.ssm_dt_rank = u("ssm.time_step_rank", GROUPS);
    h.ssm_inner = u("ssm.inner_size", INNER);
    h.ssm_decay_min = g.key("nemochonk.ssm.decay_min") < 0 ? 0.0f : f("ssm.decay_min", 0.0f);
    h.n_expert = u("expert_count", NE);
    h.n_used = u("expert_used_count", 10);
    h.n_shared = u("expert_shared_count", 1);
    h.gating_func = u("expert_gating_func", 2);
    h.latent = u("moe_latent_size", LATENT);
    h.expert_scale = f("expert_weights_scale", 3.16f);
    if (required("nemochonk.expert_weights_norm", GGUF_TYPE_BOOL)) {
        h.expert_norm = g.flag("nemochonk.expert_weights_norm");
        if (!h.expert_norm) {
            fprintf(stderr, "mistral5: nemochonk.expert_weights_norm is false, expected true\n");
            ok = false;
        }
    }
    if (required("nemochonk.router_bias_space", GGUF_TYPE_STRING)) {
        h.router_bias_space = g.str("nemochonk.router_bias_space");
        if (h.router_bias_space != "score") {
            fprintf(stderr, "mistral5: nemochonk.router_bias_space is '%s', expected 'score'\n",
                    h.router_bias_space.c_str());
            ok = false;
        }
    }
    const int64_t tok = g.key("tokenizer.ggml.tokens");
    if (tok >= 0 && (gguf_get_arr_type(g.ctx, tok) != GGUF_TYPE_STRING || gguf_get_arr_n(g.ctx, tok) != VOCAB)) {
        fprintf(stderr, "mistral5: tokenizer.ggml.tokens has %zu entries, expected %d strings\n",
                gguf_get_arr_n(g.ctx, tok), VOCAB);
        ok = false;
    }
    if (g.key("tokenizer.ggml.pre") >= 0 && g.str("tokenizer.ggml.pre") != "tekken-num3") {
        fprintf(stderr, "mistral5: tokenizer.ggml.pre is '%s', expected 'tekken-num3'\n",
                g.str("tokenizer.ggml.pre").c_str());
        ok = false;
    }
    if (!ok) return false;

    // Derive the layout from the three arrays, checking the exact supported map.
    auto layout = [&](const char * k, int layer::* field, auto expected) {
        const std::string s = key(k);
        const auto values = g.ints(s.c_str());
        if ((int) values.size() != h.n_layer_all) {
            fprintf(stderr, "mistral5: %s has %zu entries, expected %d\n", s.c_str(), values.size(), h.n_layer_all);
            ok = false;
            return;
        }
        for (int i = 0; i < h.n_layer_all; ++i) {
            const int want = expected(i);
            if (values[i] != want) {
                fprintf(stderr, "mistral5: %s[%d] is %" PRId64 ", expected %d\n", s.c_str(), i, values[i], want);
                ok = false;
            }
            h.layers[i].*field = (int) values[i];
        }
    };
    const std::set<int> mqa = {3, 7, 12, 17, 22, 27, 32, 36, NL};
    const std::set<int> dense = {0, 1, 38, 39};
    const std::set<int> no_ffn = {2, 6, 11, 16, 21, 26, 31, 35};
    layout("attention.head_count_kv", &layer::n_head_kv, [&](int i) { return mqa.count(i); });
    layout("feed_forward_length", &layer::n_ff, [&](int i) { return dense.count(i) ? FF : 0; });
    layout("expert_feed_forward_length", &layer::n_ff_exp, [&](int i) {
        return dense.count(i) || no_ffn.count(i) ? 0 : FF_EXP;
    });
    return ok;
}

// Check in ggml dimension order. Consume each name exactly once so even a
// substitution that leaves the tensor count unchanged names the unknown tensor.
static bool check_tensors(const qz_gguf & g, const hparams & h) {
    std::set<std::string> remaining;
    for (int64_t i = 0; i < gguf_get_n_tensors(g.ctx); ++i) {
        const char * name = gguf_get_tensor_name(g.ctx, i);
        if (!remaining.insert(name).second) {
            fprintf(stderr, "mistral5: duplicate tensor %s\n", name);
            return false;
        }
    }
    bool ok = true;
    std::string prefix, missing;
    auto t = [&](const char * suffix, std::initializer_list<int64_t> dims, ggml_type type) {
        const std::string name = prefix + suffix;
        if (remaining.erase(name)) ok &= g.shape(name.c_str(), dims, type);
        else if (missing.empty()) missing = name;
    };
    const ggml_type Q = GGML_TYPE_Q8_0, F = GGML_TYPE_F32, X = GGML_TYPE_MXFP4;
    t("token_embd.weight", {D, VOCAB}, Q);
    t("output.weight", {D, VOCAB}, Q);
    t("output_norm.weight", {D}, F);
    t("hc_head_read.weight", {HC}, F);
    for (int i = 0; i < NL + h.has_mtp; ++i) {
        const layer & l = h.layers[i];
        prefix = "blk." + std::to_string(i) + ".";
        t("attn_norm.weight", {D}, F);
        if (i == NL) {
            t("nextn.eh_proj.weight", {2 * D, D}, Q);
            t("nextn.enorm.weight", {D}, F);
            t("nextn.hnorm.weight", {D}, F);
            t("nextn.shared_head_norm.weight", {D}, F);
        } else {
            t("hc_attn_read.weight", {HC}, F);
            t("hc_attn_write.weight", {HC}, F);
            t("hc_attn_mix.weight", {HC, HC}, F);
        }
        if (l.recurrent()) {
            constexpr int K = GROUPS * STATE;
            t("attn_q.weight", {D, K}, Q);
            t("attn_k.weight", {D, K * R}, Q);
            t("attn_v.weight", {D, INNER * R}, Q);
            t("attn_output.weight", {INNER, D}, Q);
            t("attn_gate.weight", {D, INNER}, Q);
            t("ssm_conv1d.weight", {CONV, K + R * (K + INNER)}, F);
            t("ssm_alpha.weight", {D, GROUPS}, Q);
            t("ssm_beta.weight", {D, GROUPS * R}, Q);
            t("ssm_a.weight", {GROUPS}, F);
            t("ssm_dt.bias", {GROUPS}, F);
            t("ssm_norm.weight", {INNER}, F);
        } else {
            t("attn_q.weight", {D, HQ * HD}, Q);
            t("attn_k.weight", {D, l.n_head_kv * HD}, Q);
            t("attn_v.weight", {D, l.n_head_kv * HD}, Q);
            t("attn_output.weight", {HQ * HD, D}, Q);
            t("indexer.q_norm.weight", {D}, F);
            t("indexer.q_norm.bias", {D}, F);
            t("indexer.k_norm.weight", {IDX_DIM}, F);
            t("indexer.k_norm.bias", {IDX_DIM}, F);
            t("indexer.attn_q_b.weight", {D, IDX_DIM * IDX_HEADS}, Q);
            t("indexer.attn_k.weight", {D, IDX_DIM}, Q);
            t("indexer.proj.weight", {D, IDX_HEADS}, F);
        }
        if (!l.n_ff && !l.n_ff_exp) continue;
        t("ffn_norm.weight", {D}, F);
        if (i != NL) {
            t("hc_ffn_read.weight", {HC}, F);
            t("hc_ffn_write.weight", {HC}, F);
            t("hc_ffn_mix.weight", {HC, HC}, F);
        }
        if (l.n_ff) {
            t("ffn_up.weight", {D, l.n_ff}, Q);
            t("ffn_down.weight", {l.n_ff, D}, Q);
        } else {
            if (i != NL) t("hc_moe_read.weight", {HC}, F);
            t("ffn_pre_exp_norm.weight", {D}, F);
            t("ffn_gate_inp.weight", {D, NE}, F);
            t("exp_probs_b.bias", {NE}, F);
            t("ffn_latent_down.weight", {D, LATENT}, Q);
            t("ffn_latent_up.weight", {LATENT, D}, Q);
            t("ffn_routed_norm.weight", {LATENT}, F);
            t("ffn_up_exps.weight", {LATENT, l.n_ff_exp, NE}, X);
            t("ffn_down_exps.weight", {l.n_ff_exp, LATENT, NE}, X);
            t("ffn_up_shexp.weight", {D, l.n_ff_exp}, Q);
            t("ffn_down_shexp.weight", {l.n_ff_exp, D}, Q);
        }
    }
    for (const auto & name : remaining) fprintf(stderr, "mistral5: unknown tensor %s\n", name.c_str());
    if (!missing.empty()) fprintf(stderr, "mistral5: missing tensor %s\n", missing.c_str());
    return ok && remaining.empty() && missing.empty();
}
