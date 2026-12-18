// NemoChonk (Mistral 5 Nano 95B-A7B) C API entry point (qz_nemochonk_create).
#include "arch.h"
#include "nc_engine.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

namespace {

struct nc_ctx final : qz_ctx {
    nc::nc_engine engine;
    std::string model_name;
    std::atomic<int> aborted{0};

    void info(qz_model_info * out) const override {
        snprintf(out->arch, sizeof(out->arch), "nemochonk");
        snprintf(out->name, sizeof(out->name), "%s", model_name.c_str());
        out->n_vocab = engine.hp.n_vocab;
        out->max_ctx = engine.capacity;
        out->img_pad = -1;
        out->vision = 0;
        out->dspine = 0;
    }

    int max_ctx() const override { return engine.capacity; }
    void abort() override { aborted.store(1); }
    void clear_abort() override { aborted.store(0); }

    int generate(const int32_t * prompt, int n_prompt, const int * /*images*/, int n_images,
                 int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                 qz_stats * out, const qz_sampling_c * /*smp*/) override {
        qz_stats st{};
        st.n_prompt = n_prompt;
        st.req_id = req_id;
        auto finish = [&](int why) {
            st.stop = why;
            if (out) *out = st;
            return why == -1 ? -1 : 0;
        };
        if (!prompt || n_prompt < 1) { fprintf(stderr, "nemochonk: empty prompt\n"); return finish(-1); }
        if (n_images != 0)           { fprintf(stderr, "nemochonk: images not supported yet\n"); return finish(-1); }
        if (max_new < 0)             { fprintf(stderr, "nemochonk: negative max_new\n"); return finish(-1); }
        if (n_prompt + max_new > engine.capacity) {
            fprintf(stderr, "nemochonk: prompt (%d) + max_new (%d) exceeds max_ctx (%d)\n",
                    n_prompt, max_new, engine.capacity);
            return finish(-1);
        }

        auto is_stop = [&](int32_t tok) {
            for (int i = 0; i < n_stop; ++i) if (stop[i] == tok) return true;
            return false;
        };

        try {
            engine.reset();
            const auto t0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            for (int p0 = 0; p0 < n_prompt; p0 += nc::nc_engine::M_MAX) {
                if (aborted.load()) return finish(2);
                const int m = std::min(nc::nc_engine::M_MAX, n_prompt - p0);
                const bool last = (p0 + m == n_prompt);
                next_tok = engine.forward_chunk(prompt + p0, m, p0, last);
                ++st.prefill_cycles;
            }
            const auto t1 = std::chrono::steady_clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            int why = 0;
            const int cfg_mtp_k = []() {
                const char * e = getenv("QZ_NC_MTP");
                if (!e) return -1; // default: adaptive depth 1..3 (T = 2..4)
                int v = atoi(e);
                return v < 0 ? 0 : (v > 3 ? 3 : v);
            }();
            const bool mtp_auto = (cfg_mtp_k < 0);
            const bool can_mtp = ((mtp_auto || cfg_mtp_k > 0) && n_prompt >= 2 && engine.has_mtp());
            int cur_mtp_k = mtp_auto ? 1 : cfg_mtp_k;

            if (max_new > 0) {
                ++st.decode_tok;
                if (is_stop(next_tok)) {
                    why = 1;
                } else {
                    ++st.n_gen;
                    if (cb && !cb(user, &next_tok, 1)) why = 3;
                }
            }

            int cur_pos = n_prompt;
            int32_t cur_tok = next_tok;
            while (why == 0 && st.n_gen < max_new) {
                if (aborted.load()) { why = 2; break; }
                const int rem = max_new - st.n_gen;
                const int max_k_ctx = engine.hp.idx_top_k - cur_pos - 2;
                const int mtp_k = can_mtp ? std::min(cur_mtp_k, std::min(rem - 1, max_k_ctx)) : 0;
                if (mtp_k >= 1) {
                    const int T = mtp_k + 1;
                    int32_t draft[4], pred[4], emit[4];
                    draft[0] = cur_tok;
                    for (int d = 0; d < mtp_k; ++d) {
                        draft[d + 1] = engine.run_mtp_draft(draft[d], cur_pos - 1 + d);
                    }
                    engine.run_verify_graph(draft, T, cur_pos, pred);
                    ++st.decode_cycles;
                    int n_emit = 0, n_acc = 1, k_last = 0;
                    if (is_stop(pred[0])) {
                        why = 1;
                    } else {
                        emit[n_emit++] = pred[0];
                        for (int j = 0; j < mtp_k; ++j) {
                            if (pred[j] != draft[j + 1]) break;
                            if (st.n_gen + n_emit >= max_new) break;
                            k_last = j + 1;
                            ++n_acc;
                            if (is_stop(pred[j + 1])) { why = 1; break; }
                            emit[n_emit++] = pred[j + 1];
                        }
                    }
                    st.decode_tok += n_acc;
                    if (n_emit > 0) {
                        st.n_gen += n_emit;
                        if (cb && !cb(user, emit, n_emit)) why = 3;
                    }
                    if (why == 0 && st.n_gen < max_new) {
                        engine.mtp_commit(k_last, T, cur_pos, cur_pos + n_acc);
                        cur_tok = pred[k_last];
                        cur_pos += n_acc;
                        if (mtp_auto) {
                            if (n_acc == T) cur_mtp_k = std::min(3, cur_mtp_k + 1);
                            else            cur_mtp_k = std::max(1, cur_mtp_k - 1);
                        }
                    }
                } else {
                    const int32_t tok = cur_tok;
                    cur_tok = engine.forward_chunk(&tok, 1, cur_pos, true);
                    ++cur_pos;
                    ++st.decode_cycles;
                    ++st.decode_tok;
                    if (is_stop(cur_tok)) { why = 1; break; }
                    ++st.n_gen;
                    if (cb && !cb(user, &cur_tok, 1)) { why = 3; break; }
                }
            }
            const auto t2 = std::chrono::steady_clock::now();
            st.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            return finish(why);
        } catch (const nc::nc_error &) {
            return finish(-1);
        }
    }
};

} // namespace

qz_ctx * qz_nemochonk_create(const char * path, const qz_create_opts & o) {
    auto ctx = std::make_unique<nc_ctx>();
    {
        qz_gguf g;
        if (g.open(path)) ctx->model_name = g.str("general.name");
    }
    try {
        if (!ctx->engine.init(path, o.max_ctx)) return nullptr;
    } catch (const nc::nc_error &) {
        return nullptr;
    }
    return ctx.release();
}
