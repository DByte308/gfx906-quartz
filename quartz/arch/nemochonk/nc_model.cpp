// NemoChonk (Mistral 5 Nano 95B-A7B) C API entry point (qz_nemochonk_create).
#include "arch.h"
#include "core/prefix_cache.h"
#include "nc_engine.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

struct nc_ctx final : qz_ctx {
    nc::nc_engine engine;
    qz_pcache prefix;
    std::string model_name;
    std::atomic<int> aborted{0};

    void init_prefix() {
        if (engine.C[0].recr_slab_bytes == 0) return;
        qz_blob recr{};
        recr.bytes = engine.C[0].recr_slab_bytes;
        for (int c = 0; c < nc::nc_engine::TP; ++c) recr.live[c] = engine.C[c].recr_slab;
        std::vector<qz_blob> blobs{recr};
        if (engine.C[0].mtp_h) {
            qz_blob mtph{};
            mtph.bytes = (size_t) engine.hp.n_embd * sizeof(float);
            for (int c = 0; c < nc::nc_engine::TP; ++c) mtph.live[c] = engine.C[c].mtp_h;
            blobs.push_back(mtph);
        }
        hipStream_t streams[QZ_NC_MAX] = {};
        for (int c = 0; c < nc::nc_engine::TP; ++c) streams[c] = engine.C[c].st;
        prefix.init(blobs, 16, streams, nc::nc_engine::TP);
    }

    ~nc_ctx() override {
        if (!prefix.slots.empty()) {
            for (int c = 0; c < nc::nc_engine::TP; ++c) {
                (void) hipSetDevice(qz_dev_of(c));
                (void) hipStreamSynchronize(engine.C[c].st);
                for (auto & sn : prefix.slots)
                    for (void * p : sn.host[c])
                        if (p) (void) hipHostFree(p);
            }
        }
    }

    void info(qz_model_info * out) const override {
        snprintf(out->arch, sizeof(out->arch), "nemochonk");
        snprintf(out->name, sizeof(out->name), "%s", model_name.c_str());
        out->n_vocab = engine.hp.n_vocab;
        out->max_ctx = engine.capacity;
        out->img_pad = -1;
        out->vision = 0;
        out->dspine = 0;
    }

    void kv_stats(int & resident_tokens, int & total_ctx_tokens) const override {
        resident_tokens = (int) prefix.keys.size();
        total_ctx_tokens = engine.capacity;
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
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<uint64_t> pkeys(n_prompt);
            for (int i = 0; i < n_prompt; ++i) pkeys[i] = (uint32_t) prompt[i];

            int p_start = 0;
            if (!prefix.slots.empty()) {
                int common = 0;
                while (common < (int) prefix.keys.size() && common < n_prompt && prefix.keys[common] == pkeys[common])
                    ++common;
                qz_pcache::slot * best = nullptr;
                for (auto & sn : prefix.slots) {
                    if (sn.pos <= 0 || sn.pos > common || sn.pos >= n_prompt) continue;
                    if (!best || sn.pos > best->pos) best = &sn;
                }
                if (best) {
                    p_start = best->pos;
                    prefix.forget_past(p_start);
                    prefix.restore(*best);
                    engine.pos_cur = p_start;
                    st.n_cached = p_start;
                } else {
                    engine.reset();
                    prefix.forget_all();
                }
            } else {
                engine.reset();
            }

            int next_tok = 0;
            for (int p0 = p_start; p0 < n_prompt; p0 += nc::nc_engine::M_MAX) {
                if (aborted.load()) { prefix.drop(); return finish(2); }
                const int m = std::min(nc::nc_engine::M_MAX, n_prompt - p0);
                const bool last = (p0 + m == n_prompt);
                next_tok = engine.forward_chunk(prompt + p0, m, p0, last);
                ++st.prefill_cycles;
            }
            if (!prefix.slots.empty()) {
                prefix.keys = pkeys;
                prefix.take(n_prompt);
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
                const int max_k_ctx = engine.capacity - cur_pos - 2;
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
                    // Always commit exact state at cur_pos + n_acc so decode-end prefix cache is consistent!
                    engine.mtp_commit(k_last, T, cur_pos, cur_pos + n_acc);
                    if (!prefix.slots.empty()) {
                        for (int j = 0; j < n_acc; ++j) prefix.keys.push_back((uint32_t) draft[j]);
                    }
                    cur_tok = pred[k_last];
                    cur_pos += n_acc;
                    if (mtp_auto) {
                        const int max_auto_k = (cur_pos >= 8192) ? 2 : 3;
                        if (n_acc == T) cur_mtp_k = std::min(max_auto_k, cur_mtp_k + 1);
                        else            cur_mtp_k = std::max(1, cur_mtp_k - 1);
                    }
                } else {
                    const int32_t tok = cur_tok;
                    cur_tok = engine.forward_chunk(&tok, 1, cur_pos, true);
                    if (!prefix.slots.empty()) prefix.keys.push_back((uint32_t) tok);
                    ++cur_pos;
                    ++st.decode_cycles;
                    ++st.decode_tok;
                    if (is_stop(cur_tok)) { why = 1; break; }
                    ++st.n_gen;
                    if (cb && !cb(user, &cur_tok, 1)) { why = 3; break; }
                }
            }
            if (!prefix.slots.empty()) {
                if (why == 2) prefix.drop();
                else if (cur_pos > n_prompt) prefix.take(cur_pos);
            }
            const auto t2 = std::chrono::steady_clock::now();
            st.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            return finish(why);
        } catch (const nc::nc_error &) {
            prefix.drop();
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
        ctx->init_prefix();
    } catch (const nc::nc_error &) {
        return nullptr;
    }
    return ctx.release();
}
