// NemoChonk TP2 engine behind the Quartz C API.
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
#include "m5_mtp.h"
#include "m5_mtp_check.h"

struct context final : qz_ctx {
    ref_engine e;
    int chunk = CHUNK;
    int proposals = 0, accepted = 0;
    std::atomic<bool> aborted{false};
    bool failed = false;
    qz_pcache prefix;
    qz_seq_store seq;
    qz_seq_swap_hooks swap_hk;
    qz_seq_resident res;
    qz_seq_window win;
    enum blob { gdp_state, conv_history, wy_pending, wy_count, mtp_hidden };
    static constexpr int decode_claim = 255;

    ~context() override;
    void store_init();
    void set_carry(int rows);
    void map_rows(bool & mapped, int a);
    int prompt_rows(const int32_t * prompt, int n, int max_new, qz_stats & st, sampling * draws);
    bool keyed_sampling() const override {
        static const bool keyed = qz_env_int("QZ_M5_KEYED", 1) != 0;
        return keyed;
    }
    bool supports_yield() const override { return seq.on; }
    void kv_stats(int & resident, int & total) const override {
        resident = seq.resident_rows();
        total = max_ctx();
    }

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
        qz_sampling spec;
        if (smp && !qz_sampling_from_c(smp, spec)) return fail("the sampler chain is not supported");
        if (n_prompt > max_ctx() || max_new > max_ctx() - n_prompt) return fail("prompt and output exceed the context");
        if (n_stop < 0 || (n_stop && !stop)) return fail("invalid stop arguments");
        if (n_images) return fail("image input is not supported");
        if (std::any_of(prompt, prompt + n_prompt, [](int id) { return id < 0 || id >= VOCAB; }))
            return fail("prompt contains an invalid token id");
        if (failed) return fail("the engine needs to be recreated after a forward error");
        if (aborted) return finish(2);

        try {
            start = clock::now();
            if (seq.npg && page_count(n_prompt + max_new) > seq.npg)
                return fail("prompt and output exceed the KV pool");
            std::unique_ptr<sampling> draws;
            if (smp) draws = std::make_unique<sampling>(spec, keyed_sampling());
            int32_t next = prompt_rows(prompt, n_prompt, max_new, st, draws.get());
            decode = clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(decode - start).count();
            if (aborted) return finish(2);
            if (next < 0) {
                res.yielded = yield_flag.load();
                return finish(res.yielded ? 5 : -1);
            }
            // Always expose exactly one committed target row per callback.
            // Only promote the second row after the first ID survived
            // stop, length, callback, cancellation and yield checks.
            proposals = accepted = 0;
            const bool taps = e.mtp && qz_env_str("QZ_M5_MTP_TAP");
            const bool check = taps || qz_env_on("QZ_M5_MSCHK");
            const int force = smp ? 0 : qz_env_int("QZ_M5_TEST_DRAFT", 0);
            if (e.mtp) st.dspine = 1;
            int why = 0, pending = -1;
            std::vector<int32_t> tail;
            while (st.n_gen < max_new) {
                ++st.decode_tok;
                tail.push_back(next); // includes the stop ID, even when it is zero
                if (n_stop && std::find(stop, stop + n_stop, next) != stop + n_stop) { why = 1; break; }
                ++st.n_gen;
                if (cb && !cb(user, &next, 1)) return finish(3);
                if (st.n_gen == max_new) break;
                if (aborted) return finish(2);
                if (yield_flag.load()) { why = 5; break; }
                const int pos = n_prompt + st.n_gen - 1;
                if (!win.grow(seq, pos, 1)) return fail("out of KV pages");
                if (pending >= 0) {
                    advance_nextn(e, next, pos, true);
                    next = pending;
                    pending = -1;
                    ++accepted;
                } else if (e.mtp && st.n_gen+2 <= max_new && (!seq.npg || pos+2 <= win.wend)) {
                    // Never grow or privatize a page just for speculation.
                    const int tap = taps && proposals < 8 ? proposals : -1;
                    const auto r = (check || force)
                        ? std::make_unique<mtp_check>()->check(e, next, pos, force, tap, draws.get())
                        : launch_mtp(e, next, pos, false, -1, draws.get());
                    ++proposals;
                    ++st.decode_cycles;
                    next = r.first;
                    if (r.accepted) pending = r.second;
                } else {
                    next = decode_one(e, next, pos, st.n_gen, draws.get());
                    ++st.decode_cycles;
                }
                if (aborted) return finish(2);
            }
            if (!prefix.slots.empty() && !tail.empty()) {
                auto commit_tail = [&] {
                    prefix.keys.insert(prefix.keys.end(), tail.begin(), tail.end());
                    const int claim = int(prefix.keys.size()) - 1;
                    seq.live_rows = claim;
                    set_carry(decode_claim);
                    prefix.take(claim);
                    return true;
                };
                if (why == 5) qz_seq_yield(prefix, res, commit_tail);
                else res.live_ok = commit_tail();
            }
            return finish(why);
        } catch (const std::exception & ex) {
            failed = true;  // never reuse a partial after a failed exchange
            return fail(ex.what());
        }
    }
};
#include "m5_session.h"
} // namespace m5
#endif

qz_ctx * qz_mistral5_create(const char * path, const qz_create_opts & o) {
#if QZ_NC == 2
    try {
        auto c = std::make_unique<m5::context>();
        c->chunk = qz_env_int("QZ_M5_TEST_CHUNK", m5::CHUNK);
        if (c->chunk < 1 || c->chunk > m5::CHUNK) throw std::runtime_error("invalid QZ_M5_TEST_CHUNK");
        if (const char * dir = qz_env_str("QZ_M5_TAP")) {
            c->e.tap_dir = dir;
            c->e.prompt = "generate";
            std::filesystem::create_directories(dir);
        }
        c->e.load(path, o.max_ctx, c->chunk, qz_env_on("QZ_M5_MTP"));
        c->store_init();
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
