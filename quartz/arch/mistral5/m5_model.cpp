// NemoChonk greedy TP2 engine behind the Quartz C API.
#include "m5_prelude.h"

#if QZ_NC == 2
namespace m5 {
#include "m5_hparams.h"
#include "m5_tp.h"
#include "m5_ref_kernels.h"
#include "m5_engine.h"
#include "m5_ref.h"
#include "m5_prefill.h"
#include "m5_cycle.h"

struct context final : qz_ctx {
    ref_engine e;
    int chunk = CHUNK;
    std::atomic<bool> aborted{false};
    bool failed = false;

    int max_ctx() const override { return e.capacity; }
    void info(qz_model_info * out) const override {
        snprintf(out->arch, sizeof out->arch, "nemochonk");
        snprintf(out->name, sizeof out->name, "%s", e.hp.name.c_str());
        out->n_vocab = e.hp.n_vocab;
        out->max_ctx = max_ctx();
        out->img_pad = -1;
        out->vision = out->dspine = out->img_cache = 0;
    }
    void abort() override { aborted = true; }
    void clear_abort() override { aborted = false; }  // scheduler holds its lock

    int generate(const int32_t * prompt, int n_prompt, const int * images, int n_images,
                 int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                 qz_stats * out, const qz_sampling_c * smp) override {
        using clock = std::chrono::steady_clock;
        qz_stats st{};
        st.n_prompt = n_prompt;
        clock::time_point start{}, decode{};
        auto finish = [&](int why) {
            const auto now = clock::now();
            if (st.decode_tok)
                st.decode_ms = std::chrono::duration<double, std::milli>(now - decode).count();
            else if (start != clock::time_point{})
                st.prefill_ms = std::chrono::duration<double, std::milli>(now - start).count();
            st.stop = why;
            if (out) *out = st;
            return why == -1 ? -1 : 0;
        };
        auto fail = [&](const char * what) {
            fprintf(stderr, "mistral5: %s\n", what);
            return finish(-1);
        };
        if (!prompt || n_prompt < 1) return fail("no prompt");
        if (n_images < 0 || (n_images && !images)) return fail("invalid image arguments");
        if (max_new < 0) return fail("max_new is negative");
        if (smp) return fail("the sampler chain is not supported");
        if (n_prompt > max_ctx() || max_new > max_ctx() - n_prompt) return fail("prompt and output exceed the context");
        if (n_stop < 0 || (n_stop && !stop)) return fail("invalid stop arguments");
        if (n_images) return fail("image input is not supported");
        if (std::any_of(prompt, prompt + n_prompt, [](int id) { return id < 0 || id >= VOCAB; }))
            return fail("prompt contains an invalid token id");
        if (failed) return fail("the engine needs to be recreated after a forward error");
        if (aborted) return finish(2);

        try {
            start = clock::now();
            int32_t next = prefill(e, prompt, n_prompt, chunk, aborted, st);
            decode = clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(decode - start).count();
            if (aborted) return finish(2);
            while (st.n_gen < max_new) {
                ++st.decode_tok;
                if (n_stop && std::find(stop, stop + n_stop, next) != stop + n_stop) return finish(1);
                ++st.n_gen;
                if (cb && !cb(user, &next, 1)) return finish(3);
                if (st.n_gen == max_new) break;
                if (aborted) return finish(2);
                next = decode_token(e, next, n_prompt + st.n_gen - 1, st.n_gen);
                ++st.decode_cycles;
                if (aborted) return finish(2);
            }
            return finish(0);
        } catch (const std::exception & ex) {
            failed = true;  // never reuse a partial after a failed exchange
            return fail(ex.what());
        }
    }
};
} // namespace m5
#endif

qz_ctx * qz_mistral5_create(const char * path, const qz_create_opts & o) {
#if QZ_NC == 2
    try {
        if (qz_env_on("QZ_M5_MTP")) throw std::runtime_error("MTP is not supported");
        auto c = std::make_unique<m5::context>();
        c->chunk = qz_env_int("QZ_M5_TEST_CHUNK", m5::CHUNK);
        if (c->chunk < 1 || c->chunk > m5::CHUNK) throw std::runtime_error("invalid QZ_M5_TEST_CHUNK");
        if (const char * dir = qz_env_str("QZ_M5_TAP")) {
            c->e.tap_dir = dir;
            c->e.prompt = "generate";
            std::filesystem::create_directories(dir);
        }
        c->e.load(path, o.max_ctx);
        return c.release();
    } catch (const std::exception & ex) {
        fprintf(stderr, "mistral5: %s\n", ex.what());
        return nullptr;
    }
#else
    fprintf(stderr, "mistral5: requires the TP2 build\n");
    return nullptr;
#endif
}
