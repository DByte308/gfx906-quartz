// Mistral5 (nemochonk): metadata probe only. No weights or engine state.
#include "m5_prelude.h"

namespace m5 {

#include "m5_hparams.h"

constexpr const char * NOT_IMPLEMENTED = "engine not implemented (step 01)";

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

static qz_ctx * create(const char * path, const qz_create_opts &) {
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
    fprintf(stderr, "mistral5: %s\n", NOT_IMPLEMENTED);
    return nullptr;
}

} // namespace m5

qz_ctx * qz_mistral5_create(const char * path, const qz_create_opts & o) {
    return m5::create(path, o);
}
