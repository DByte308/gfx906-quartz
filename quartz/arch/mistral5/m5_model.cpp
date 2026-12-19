// Mistral5 (nemochonk): validate, plan and load the weights. No forward pass yet.
#include "m5_prelude.h"
#include "core/nc.h"
#include "loader.h"

namespace m5 {

#include "m5_hparams.h"
#include "m5_tp.h"
#include "m5_preflight.h"

constexpr const char * NOT_IMPLEMENTED = "engine not implemented (step 02)";

struct context final : qz_ctx {
    hparams hp{};

    int max_ctx() const override { return hp.ctx_train; }
    void info(qz_model_info * out) const override {
        snprintf(out->arch, sizeof out->arch, "nemochonk");
        snprintf(out->name, sizeof out->name, "%s", hp.name.c_str());
        out->n_vocab = hp.n_vocab;
        out->max_ctx = max_ctx();
        out->img_pad = -1;
        out->vision = out->dspine = out->img_cache = 0;
    }
    void abort() override {}
    void clear_abort() override {}

    int generate(const int32_t * prompt, int n_prompt, const int * images, int n_images,
                 int max_new, const int32_t *, int, qz_emit_cb, void *,
                 qz_stats * out, const qz_sampling_c * smp) override {
        if (out) {
            *out = {};
            out->n_prompt = n_prompt;
            out->stop = -1;
        }
        auto fail = [](const char * what) {
            fprintf(stderr, "mistral5: %s\n", what);
            return -1;
        };
        if (!prompt || n_prompt < 1) return fail("no prompt");
        if (n_images < 0 || (n_images && !images)) return fail("invalid image arguments");
        if (max_new < 0) return fail("max_new is negative");
        if (smp) return fail("the sampler chain is not supported");
        if (n_prompt > max_ctx() || max_new > max_ctx() - n_prompt) return fail("prompt and output exceed the context");
        if (n_images) return fail("image input is not supported");
        return fail(NOT_IMPLEMENTED);
    }
};

constexpr const char * EMBEDDING = "token_embd.weight";

static void hooks(qz_loader & L, const hparams & h, int card, bool mtp) {
    auto skip_mtp = [mtp](const char * name) { return !mtp && !strncmp(name, "blk.40.", 7); };
    L.slice = [&h, skip_mtp](const char * name, int c, int64_t, qz_slice & s) {
        return !skip_mtp(name) && tp_spec(h, name, c, s);
    };
    L.host = [](const char * name) { return !strcmp(name, EMBEDDING); };
    L.skip = [card, skip_mtp](const char * name) {
        return skip_mtp(name) || (card && !strcmp(name, EMBEDDING));
    };
}

struct weights {
    qz_loader cards[QZ_NC];
    bool loaded = false;

    bool load(const char * path, const qz_gguf & g) {
        std::vector<qz_load_target> targets;
        for (int c = 0; c < QZ_NC; ++c) targets.push_back({&cards[c], qz_dev_of(c), c});
        qz_mem_baseline(QZ_NC);
        qz_mem_scope scope("mistral5");
        if (!qz_load_weights(path, g, targets)) return false;  // loader rolls back on failure
        loaded = true;
        for (int c = 1; c < QZ_NC; ++c) {
            if (!qz_host_share(cards[c], cards[0], EMBEDDING)) {
                fprintf(stderr, "mistral5: cannot share the pinned embedding with card %d\n", c);
                return false;
            }
        }
        const auto & e = *cards[0].get(EMBEDDING);
        const int64_t vals = e.vstride * e.ne1;
        qz_mem_host_add(e.vals, qz_host_cpu(e.vals), vals, "embd");
        qz_mem_host_add(e.scal, qz_host_cpu(e.scal), e.bytes() - vals, "embd");
        return true;
    }

    ~weights() {
        if (!loaded) return;
        for (int c = QZ_NC - 1; c >= 0; --c) {
            if (hipSetDevice(qz_dev_of(c)) != hipSuccess) continue;
            for (const auto & t : cards[c].ts) {
                if (t.shared) continue;
                for (void * p : {t.vals, t.scal}) {
                    if (!p) continue;
                    if (t.host) {
                        qz_mem_host_del(p);
                        (void) qz_host_free(p);
                    } else (void) qz_dfree(p);
                }
            }
        }
    }
};

static qz_ctx * create(const char * path, const qz_create_opts & o) {
    qz_gguf g;
    hparams h{};
    if (!g.open(path) || !parse(g, h) || !check_tensors(g, h)) return nullptr;

    fprintf(stderr, "mistral5: %s blocks=%d nextn=%d context=%d embedding=%d vocab=%d streams=%d\n",
            h.name.c_str(), h.n_layer_all, h.n_nextn, h.ctx_train, h.n_embd, h.n_vocab, h.n_stream);
    fprintf(stderr, "mistral5: heads=%d key=%d value=%d rope_base=%g rms_eps=%g ln_eps=%g indexer=%dx%d top_k=%d\n",
            h.n_head, h.key_length, h.value_length, h.rope_base, h.rms_eps, h.ln_eps, h.idx_heads, h.idx_dim, h.idx_top_k);
    fprintf(stderr, "mistral5: ssm conv=%d groups=%d state=%d dt_rank=%d inner=%d decay_min=%g\n",
            h.ssm_conv, h.ssm_groups, h.ssm_state, h.ssm_dt_rank, h.ssm_inner, h.ssm_decay_min);
    fprintf(stderr, "mistral5: experts=%d used=%d shared=%d scale=%g norm=%d gating=%d latent=%d bias=%s\n",
            h.n_expert, h.n_used, h.n_shared, h.expert_scale, h.expert_norm, h.gating_func, h.latent, h.router_bias_space.c_str());
    for (int i = 0; i < NL + h.has_mtp; ++i) {
        const layer & l = h.layers[i];
        fprintf(stderr, "mistral5: blk.%d %s %s %s kv=%d ff=%d ff_exp=%d\n", i, i == NL ? "MTP" : "trunk",
                l.recurrent() ? "GDP" : "MQA", l.ffn(), l.n_head_kv, l.n_ff, l.n_ff_exp);
    }
    fprintf(stderr, "mistral5: checked %" PRId64 " tensors, has_mtp = %s\n",
            gguf_get_n_tensors(g.ctx), h.has_mtp ? "true" : "false");
    if (qz_ncard != QZ_NC || qz_nphys != QZ_NC) {
        fprintf(stderr, "mistral5: this build requires %d physical cards\n", QZ_NC);
        return nullptr;
    }
    const bool mtp = h.has_mtp && qz_env_int("QZ_M5_MTP", 0) == 1;
    const int ctx = o.max_ctx > 0 ? o.max_ctx : h.ctx_train;
    const int64_t per_pos = position_bytes(h, mtp);
    fprintf(stderr, "mistral5: TP%d MTP=%d context=%d bytes/position/card=%" PRId64 "\n",
            QZ_NC, mtp, ctx, per_pos);
    weights w;
    card_plan plans[QZ_NC];
    for (int c = 0; c < QZ_NC; ++c) {
        hooks(w.cards[c], h, c, mtp);
        if (!ledger(g, w.cards[c], c, plans[c])) {
            fprintf(stderr, "mistral5: cannot plan weights on card %d\n", c);
            return nullptr;
        }
    }
    if (!preflight(plans, ctx, h.ctx_train, per_pos) || !w.load(path, g)) return nullptr;
    fprintf(stderr, "mistral5: weights loaded in %.3f s, pinned host=%" PRId64 " bytes\n",
            w.cards[0].load_seconds, w.cards[0].host_bytes);
    for (int c = 0; c < QZ_NC; ++c)
        fprintf(stderr, "mistral5: card %d free after load=%zu bytes\n", c, w.cards[c].free_after);
    qz_mem_report(stderr, QZ_NC);
    fprintf(stderr, "mistral5: %s\n", NOT_IMPLEMENTED);
    return nullptr;
}

} // namespace m5

qz_ctx * qz_mistral5_create(const char * path, const qz_create_opts & o) {
    return m5::create(path, o);
}
