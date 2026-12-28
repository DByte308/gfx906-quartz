// NemoChonk TP engine behind the Quartz C API.
#include "m5_prelude.h"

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
#include "m5_images.h"

struct context final : qz_ctx {
    ref_engine e;
    std::atomic<bool> aborted{false};
    bool failed = false;
    qz_pcache prefix;
    qz_seq_store seq;
    qz_seq_swap_hooks swap_hk;
    qz_seq_resident res;
    qz_seq_window win;
    image_store pictures;
    enum blob { gdp_state, conv_history, wy_pending, wy_count, mtp_hidden };
    static constexpr int decode_claim = 255;

    ~context() override;
    void store_init();
    void set_carry(int rows);
    void map_rows(bool & mapped, int a);
    int prompt_rows(const int32_t * prompt, const std::vector<uint64_t> & keys, int n, int max_new,
                    qz_stats & st, sampling * draws);
    bool keyed_sampling() const override { return true; }
#ifdef QZ_XGRAMMAR
    bool supports_schema() const override { return true; }
#endif
    bool supports_yield() const override { return seq.on; }
    void kv_stats(int & resident, int & total) const override {
        resident = seq.resident_rows();
        total = max_ctx();
    }

    int max_ctx() const override { return e.capacity; }
    void info(qz_model_info * out) const override {
        snprintf(out->arch, sizeof out->arch, "nemochonk");
        snprintf(out->name, sizeof out->name, "%s", e.hp.name.c_str());
        out->n_vocab = VOCAB;
        out->max_ctx = max_ctx();
        out->img_pad = IMG;
        out->vision = pictures.on;
        out->img_cache = qz_img_cache_cap();
        out->dspine = e.mtp;
    }
    int vision_attach(const char * mmproj) override { return pictures.attach(mmproj, e) ? 0 : -1; }
    bool images_on_cpu() const override { return pictures.on_cpu; }
    int image_find(const void * bytes, size_t n, int * nx, int * ny) override {
        int rows = 0;
        const int id = pictures.on ? pictures.find(image_store::hash_of(bytes, n), rows) : -1;
        if (id >= 0) { if (nx) *nx = rows; if (ny) *ny = 1; }
        return id;
    }
    int image_add(const void * bytes, size_t n, int * nx, int * ny) override {
        if (failed) return -1;
        int rows = 0, id = -1;
        try {
            id = pictures.add(bytes, n, rows, e);
        } catch (const std::exception & ex) {
            fprintf(stderr, "mistral5: image: %s\n", ex.what());
            failed = true;
        }
        if (nx) *nx = rows;
        if (ny) *ny = 1;
        return id;
    }
    double image_last_ms() const override { return pictures.last_ms; }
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
#ifdef QZ_XCHECK
            qz_xck_poll(QZ_NC);
#endif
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
        if (std::any_of(prompt, prompt + n_prompt, [](int id) { return id < 0 || id >= VOCAB; }))
            return fail("prompt contains an invalid token id");
        if (failed) return fail("the engine needs to be recreated after a forward error");
        if (aborted) return finish(2);

        try {
            start = clock::now();
            if (seq.npg && page_count(n_prompt + max_new) > seq.npg)
                return fail("prompt and output exceed the KV pool");
            std::unique_ptr<sampling> draws;
#ifdef QZ_XGRAMMAR
            std::unique_ptr<qz_schema_run> schema;
            if (req_schema) {
                schema = std::make_unique<qz_schema_run>(req_schema, req_schema_flags);
                // A resumed request: its earlier slices' tokens end the prompt.
                for (int i = n_prompt-req_emitted; i < n_prompt; ++i) schema->accept(prompt[i]);
                schema->mask();   // a state without a next token shows before any work
                if (!smp) {       // greedy: the device's own argmax knows no mask
                    spec.top_k = spec.n_order = 1;
                    spec.order[0] = 2;
                }
            }
            if (smp || schema) draws = std::make_unique<sampling>(spec);
            if (schema) draws->schema = schema.get();
#else
            if (smp) draws = std::make_unique<sampling>(spec);
#endif
            std::vector<int32_t> ids(prompt, prompt+n_prompt);
            std::vector<uint64_t> keys(prompt, prompt+n_prompt);
            if (n_images && !pictures.place(ids, keys, images, n_images)) return finish(-1);
            e.images = pictures.pinned;
            int32_t next = prompt_rows(ids.data(), keys, n_prompt, max_new, st, draws.get());
            decode = clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(decode - start).count();
            if (aborted) return finish(2);
            if (next < 0) {
                res.yielded = yield_flag.load();
                return finish(res.yielded ? 5 : -1);
            }
            if (max_new > 1) {
                qz_stamp(stderr);
                fprintf(stderr, "#%d prompt %d, %d cached, %.1f s, %.0f t/s -> decode (%s)\n",
                        req_id, st.n_prompt, st.n_cached, st.prefill_ms / 1000.0,
                        st.prefill_ms > 0.0 ? 1000.0 * (st.n_prompt - st.n_cached) / st.prefill_ms : 0.0,
                        e.mtp ? "mtp" : "plain");
            }
            // Teacher-forced decode + quality dump hook (MTP off).
            if (const char * fpath = !e.mtp ? qz_env_str("QZ_M5_FORCE_TOKENS") : nullptr) {
                std::ifstream fin(fpath, std::ios::binary | std::ios::ate);
                if (!fin) return fail("cannot open QZ_M5_FORCE_TOKENS");
                const size_t nbytes = size_t(fin.tellg());
                if (nbytes % sizeof(int32_t) != 0) return fail("invalid QZ_M5_FORCE_TOKENS size");
                std::vector<int32_t> forced(nbytes / sizeof(int32_t));
                fin.seekg(0);
                fin.read(reinterpret_cast<char *>(forced.data()), nbytes);
                const char * ddir = qz_env_str("QZ_M5_QUALITY_DUMP");
                std::ofstream flog, frot, fidx;
                if (ddir) {
                    std::filesystem::create_directories(ddir);
                    flog.open(std::filesystem::path(ddir) / "logits.f32", std::ios::binary);
                    frot.open(std::filesystem::path(ddir) / "router.i32", std::ios::binary);
                    fidx.open(std::filesystem::path(ddir) / "indexer.i32", std::ios::binary);
                    if (!flog || !frot || !fidx) return fail("cannot open QZ_M5_QUALITY_DUMP outputs");
                }
                const int n_steps = std::min<int>(max_new, int(forced.size()));
                std::vector<float> logits_buf(ddir ? VOCAB : 0);
                int32_t rbuf[USED];
                std::vector<int32_t> ibuf(ddir ? INDEX_K : 0);
                for (int s = 0; s < n_steps; ++s) {
                    const int pos = n_prompt + s;
                    if (!win.grow(seq, pos, 1)) return fail("out of KV pages");
                    next = launch_cycle(e, forced[s], pos, ddir != nullptr, nullptr);
                    ++st.decode_cycles;
                    ++st.decode_tok;
                    ++st.n_gen;
                    if (cb && !cb(user, &next, 1)) return finish(3);
                    if (ddir) {
                        for (int c = 0; c < QZ_NC; ++c) {
                            e.card[c].on();
                            ref_check(hipMemcpy(logits_buf.data() + c * LOCAL_VOCAB, e.card[c].logits,
                                                LOCAL_VOCAB * sizeof(float), hipMemcpyDeviceToHost), "dump logits");
                        }
                        flog.write(reinterpret_cast<const char *>(logits_buf.data()), VOCAB * sizeof(float));
                        e.card[0].on();
                        for (int i = 0; i < NL; ++i) {
                            if (e.hp.layers[i].n_ff_exp) {
                                ref_check(hipMemcpy(rbuf, e.card[0].cycle_rows[i+1].ids,
                                                    USED * sizeof(int32_t), hipMemcpyDeviceToHost), "dump router");
                                frot.write(reinterpret_cast<const char *>(rbuf), USED * sizeof(int32_t));
                            }
                            if (!e.hp.layers[i].recurrent() && pos + 1 > INDEX_K) {
                                ref_check(hipMemcpy(ibuf.data(), e.card[0].cycle_rows[i+1].index_ids,
                                                    INDEX_K * sizeof(int32_t), hipMemcpyDeviceToHost), "dump indexer");
                                fidx.write(reinterpret_cast<const char *>(ibuf.data()), INDEX_K * sizeof(int32_t));
                            }
                        }
                    }
                    if (aborted) return finish(2);
                }
                return finish(0);
            }
            // Always expose exactly one committed target row per callback.
            // Only promote the second row after the first ID survived
            // stop, length, callback, cancellation and yield checks.
            const bool taps = e.mtp && qz_env_str("QZ_M5_MTP_TAP");
            int tap_count = 0;
            const bool check = taps || qz_env_on("QZ_M5_MSCHK");
            const int force = draws ? 0 : qz_env_int("QZ_M5_TEST_DRAFT", 0);
            if (e.mtp) st.dspine = 1;
            int why = 0, pending = -1;
            std::vector<int32_t> tail;
            while (st.n_gen < max_new) {
                ++st.decode_tok;
                tail.push_back(next); // includes the stop ID, even when it is zero
                if (n_stop && std::find(stop, stop + n_stop, next) != stop + n_stop) { why = 1; break; }
                ++st.n_gen;
                if (cb && !cb(user, &next, 1)) {
                    if (!qz_sched::callback_cut(cb, user)) return finish(3);
                    // One token per callback. Save the same tail as a length stop.
                    why = 3;
                    break;
                }
                if (st.n_gen == max_new) break;
                if (aborted) return finish(2);
                if (yield_flag.load()) { why = 5; break; }
                const int pos = n_prompt + st.n_gen - 1;
                if (!win.grow(seq, pos, 1)) return fail("out of KV pages");
                if (pending >= 0) {
                    advance_nextn(e, next, pos, true);
                    next = pending;
                    pending = -1;
                } else if (e.mtp && st.n_gen+2 <= max_new && (!seq.npg || pos+2 <= win.wend)) {
                    // Never grow or privatize a page just for speculation.
                    const int tap = taps && tap_count < 8 ? tap_count++ : -1;
                    const auto r = (check || force)
                        ? std::make_unique<mtp_check>()->check(e, next, pos, force, tap, draws.get())
                        : launch_mtp(e, next, pos, false, -1, draws.get());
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
        } catch (const qz_schema_error & ex) {
            // Thrown between rounds, after every exchange has finished.
            return fail(ex.what());
        } catch (const std::exception & ex) {
            failed = true;  // never reuse a partial after a failed exchange
            return fail(ex.what());
        }
    }
};
#include "m5_session.h"
} // namespace m5

qz_ctx * qz_mistral5_create(const char * path, const qz_create_opts & o) {
    try {
        auto c = std::make_unique<m5::context>();
        int chunk = 0;
        if (const char * v = qz_env_str("QZ_M5_CHUNK"); v && strcmp(v, "auto")) {
            char * end;
            const long rows = strtol(v, &end, 10);
            if (*end || rows < 1 || rows > m5::CHUNK)
                throw std::runtime_error("QZ_M5_CHUNK must be auto or 1 to 4096");
            chunk = int(rows);
        }
        if (const char * dir = qz_env_str("QZ_M5_TAP")) {
            c->e.tap_dir = dir;
            c->e.prompt = "generate";
            std::filesystem::create_directories(dir);
        }
        const char * mtp = qz_env_str("QZ_M5_MTP");
        c->e.load(path, o.max_ctx, chunk, !mtp || strcmp(mtp, "0") != 0);
        c->store_init();
        return c.release();
    } catch (const std::exception & ex) {
        fprintf(stderr, "mistral5: %s\n", ex.what());
        return nullptr;
    }
}
