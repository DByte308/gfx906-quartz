// NemoChonk (Mistral 5 Nano 95B-A7B) C API entry point (qz_nemochonk_create).
#include "arch.h"
#include "core/prefix_cache.h"
#include "vision/pixtral.h"
#include "nc_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

struct nc_ctx final : qz_ctx {
    static constexpr int IMG_PAD = 10;   // [IMG]
    nc::nc_engine engine;
    qz_pcache prefix;
    std::string model_name;
    std::atomic<int> aborted{0};

    // Pixtral vision encoder (--mmproj): encoded rows cached on host by content hash,
    // uploaded to all TP cards for the active prompt.
    struct img { uint64_t hash = 0; int id = 0, nx = 0, ny = 0, nt = 0; unsigned long use = 0; std::vector<float> rows; };
    pixtral::qz_vision * vis = nullptr;
    std::vector<img> imgs;
    unsigned long img_clock = 0;
    int img_next = 0;
    float * img_dev[nc::nc_engine::TP] = {};
    size_t img_cap = 0;

    int sys_end_tok = -1;
    int inst_tok = -1;
    bool prefix_has_mtp = false;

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
        if (vis) pixtral::qz_vision_free(vis);
        for (int c = 0; c < nc::nc_engine::TP; ++c) {
            if (img_dev[c]) {
                (void) hipSetDevice(qz_dev_of(c));
                (void) qz_dfree(img_dev[c]);
                img_dev[c] = nullptr;
            }
        }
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

    int lora_attach(const char * path, float scale) override {
        return engine.attach_lora(path, scale) ? 0 : -1;
    }

    int vision_attach(const char * mmproj) override {
        if (vis) return -1;
        if (!pixtral::qz_vision_is(mmproj)) {
            fprintf(stderr, "nemochonk: %s is not a pixtral projector\n", mmproj);
            return -1;
        }
        vis = pixtral::qz_vision_load(mmproj);
        (void) hipSetDevice(qz_dev_of(0));
        if (!vis) return -1;
        if (pixtral::qz_vision_n_embd(vis) != engine.hp.n_embd) {
            fprintf(stderr, "nemochonk: projector width %d != model width %d\n",
                    pixtral::qz_vision_n_embd(vis), engine.hp.n_embd);
            pixtral::qz_vision_free(vis);
            vis = nullptr;
            return -1;
        }
        return 0;
    }

    static uint64_t fnv(const void * b, size_t n) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char *) b)[i]; h *= 1099511628211ull; }
        return h;
    }

    int image_add(const void * bytes, size_t n, int * nx, int * ny) override {
        if (!vis) return -1;
        const uint64_t h = fnv(bytes, n) ^ (uint64_t) n;
        for (auto & im : imgs) {
            if (im.hash == h) {
                im.use = ++img_clock;
                if (nx) *nx = im.nx;
                if (ny) *ny = im.ny;
                return im.id;
            }
        }
        int gx = 0, gy = 0;
        const int nt = pixtral::qz_vision_encode(vis, bytes, n, &gx, &gy);
        (void) hipSetDevice(qz_dev_of(0));
        if (nt <= 0) return -1;
        if ((int) imgs.size() >= qz_img_cache_cap())
            imgs.erase(std::min_element(imgs.begin(), imgs.end(), [](const img & a, const img & b) { return a.use < b.use; }));
        img im;
        im.hash = h; im.id = img_next++; im.nx = gx; im.ny = gy; im.nt = nt; im.use = ++img_clock;
        im.rows.resize((size_t) nt * engine.hp.n_embd);
        if (pixtral::qz_vision_copy_rows(vis, im.rows.data()) != nt) return -1;
        imgs.push_back(std::move(im));
        if (nx) *nx = gx;
        if (ny) *ny = gy;
        return imgs.back().id;
    }

    double image_last_ms() const override { return vis ? pixtral::qz_vision_last_ms(vis) : 0.0; }

    bool image_rows(const int32_t * p, int P, const int * ids, int n_images,
                    std::vector<int32_t> & irow, std::vector<uint64_t> & keys) {
        if (p[P - 1] == IMG_PAD) { fprintf(stderr, "nemochonk: prompt ends in an image row\n"); return false; }
        const int D = engine.hp.n_embd;
        std::vector<const img *> im(n_images);
        size_t R = 0;
        for (int k = 0; k < n_images; k++) {
            for (auto & e : imgs) if (e.id == ids[k]) im[k] = &e;
            if (!im[k]) { fprintf(stderr, "nemochonk: image %d not in cache\n", ids[k]); return false; }
            R += (size_t) im[k]->nt;
        }
        irow.assign(P, -1);
        int k = 0, row = 0;
        for (int q = 0; q < P;) {
            if (p[q] != IMG_PAD) { q++; continue; }
            int e = q;
            while (e < P && p[e] == IMG_PAD) e++;
            if (k >= n_images || e - q != im[k]->nt) {
                fprintf(stderr, "nemochonk: image run of %d tokens at %d != image %d (%d rows)\n",
                        e - q, q, k, k < n_images ? im[k]->nt : -1);
                return false;
            }
            for (int i = 0; i < e - q; i++) {
                irow[q + i] = row + i;
                uint64_t x = im[k]->hash + 0x9e3779b97f4a7c15ull * (uint64_t) (i + 1);
                x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29;
                keys[q + i] = x | (1ull << 63);
            }
            row += e - q;
            q = e;
            k++;
        }
        if (k != n_images) { fprintf(stderr, "nemochonk: %d images for %d image runs\n", n_images, k); return false; }
        for (int c = 0; c < nc::nc_engine::TP; c++) {
            if (hipSetDevice(qz_dev_of(c)) != hipSuccess) return false;
            if (R > img_cap) {
                if (img_dev[c]) (void) qz_dfree(img_dev[c]);
                img_dev[c] = nullptr;
                qz_mem_scope mem("images");
                if (qz_dmalloc(&img_dev[c], R * D * sizeof(float), "images") != hipSuccess) {
                    fprintf(stderr, "nemochonk: no device memory for %zu image rows\n", R);
                    img_cap = 0;
                    return false;
                }
            }
            size_t off = 0;
            for (int j = 0; j < n_images; j++) {
                const size_t n_floats = im[j]->rows.size();
                if (hipMemcpy(img_dev[c] + off, im[j]->rows.data(), n_floats * sizeof(float), hipMemcpyHostToDevice) != hipSuccess)
                    return false;
                off += n_floats;
            }
        }
        if (R > img_cap) img_cap = R;
        return true;
    }

    void info(qz_model_info * out) const override {
        snprintf(out->arch, sizeof(out->arch), "nemochonk");
        snprintf(out->name, sizeof(out->name), "%s", model_name.c_str());
        out->n_vocab = engine.hp.n_vocab;
        out->max_ctx = engine.capacity;
        out->img_pad = IMG_PAD;
        out->vision = vis ? 1 : 0;
        out->dspine = 0;
    }

    void kv_stats(int & resident_tokens, int & total_ctx_tokens) const override {
        resident_tokens = (int) prefix.keys.size();
        total_ctx_tokens = engine.capacity;
    }

    int max_ctx() const override { return engine.capacity; }
    void abort() override { aborted.store(1); }
    void clear_abort() override { aborted.store(0); }

    int generate(const int32_t * prompt, int n_prompt, const int * images, int n_images,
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
        if (n_images < 0 || (n_images > 0 && !vis)) { fprintf(stderr, "nemochonk: vision projector not attached\n"); return finish(-1); }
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
            std::vector<int32_t> irow;
            if (n_images > 0 && !image_rows(prompt, n_prompt, images, n_images, irow, pkeys))
                return finish(-1);

            const int cfg_mtp_k = []() {
                const char * e = getenv("QZ_NC_MTP");
                if (!e) return -1; // default: adaptive depth 1..3 (or 1..5 with QZ_NC_MTP=4/5)
                int v = atoi(e);
                return v < 0 ? 0 : (v > (nc::NC_MTP_MAX_T - 1) ? (nc::NC_MTP_MAX_T - 1) : v);
            }();
            const bool mtp_auto = (cfg_mtp_k < 0);
            const bool mtp_enabled = ((mtp_auto || cfg_mtp_k > 0) && engine.has_mtp());
            const bool can_mtp = (mtp_enabled && n_prompt >= 2);
            const bool need_mtp = mtp_enabled;

            int p_start = 0;
            if (!prefix.slots.empty() && (!need_mtp || prefix_has_mtp)) {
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
                    engine.engram.restore_prefix(pkeys, p_start);
                    st.n_cached = p_start;
                } else {
                    engine.reset();
                    prefix.forget_all();
                }
            } else {
                engine.reset();
                if (!prefix.slots.empty()) prefix.forget_all();
            }
            if (p_start == 0 || !need_mtp) prefix_has_mtp = need_mtp;

            // Pin a snapshot right after the system prompt / before the first user turn
            // so multi-turn chats and agent loops reuse the shared system prefix.
            int head_cut = -1;
            if (!prefix.slots.empty()) {
                if (sys_end_tok >= 0) {
                    for (int i = 0; i < n_prompt - 1; ++i) {
                        if (prompt[i] == sys_end_tok) { head_cut = i + 1; break; }
                    }
                }
                if (head_cut < 64 && inst_tok >= 0) {
                    for (int i = 64; i < n_prompt - 1; ++i) {
                        if (prompt[i] == inst_tok) { head_cut = i; break; }
                    }
                }
                if (head_cut < 64) head_cut = -1;
                if (head_cut >= 64 && head_cut < n_prompt) prefix.head = head_cut;
            }

            int next_tok = 0;
            const float * const * img_ptrs = n_images > 0 ? img_dev : nullptr;
            for (int p0 = p_start; p0 < n_prompt; ) {
                if (aborted.load()) {
                    if (!prefix.slots.empty() && p0 > 0) {
                        prefix.forget_past(p0);
                        prefix.keys.assign(pkeys.begin(), pkeys.begin() + p0);
                    } else {
                        prefix.drop();
                    }
                    return finish(2);
                }
                int m = std::min(nc::nc_engine::M_MAX, n_prompt - p0);
                if (head_cut > p0 && head_cut < p0 + m) m = head_cut - p0;
                const bool last = (p0 + m == n_prompt);
                next_tok = engine.forward_chunk(prompt + p0, m, p0, last, img_ptrs,
                                                n_images > 0 ? (irow.data() + p0) : nullptr, need_mtp);
                ++st.prefill_cycles;
                p0 += m;
                if (!prefix.slots.empty()) prefix.take(p0);
            }
            if (!prefix.slots.empty()) prefix.keys = pkeys;
            const auto t1 = std::chrono::steady_clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            int why = 0;
            const bool gap_adaptive = (engine.mtp_draft_gap() > 0.0f || engine.mtp_draft_cump() > 0.0f);
            const int auto_k_hi = (engine.has_eagle3 && engine.mtp_draft_cump() > 0.0f) ? 5 : 3;
            int cur_mtp_k = mtp_auto ? (gap_adaptive ? (n_prompt >= 8192 ? 2 : auto_k_hi) : 1) : cfg_mtp_k;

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
                if (mtp_auto && gap_adaptive) cur_mtp_k = (cur_pos >= 8192) ? 2 : auto_k_hi;
                const int mtp_k = can_mtp ? std::min(cur_mtp_k, std::min(rem - 1, max_k_ctx)) : 0;
                if (mtp_k >= 1) {
                    int32_t draft[nc::NC_MTP_MAX_T], pred[nc::NC_MTP_MAX_T], emit[nc::NC_MTP_MAX_T];
                    const int actual_k = engine.run_mtp_draft_and_verify(cur_tok, mtp_k, cur_pos, draft, pred);
                    const int T = actual_k + 1;
                    ++st.decode_cycles;
                    int n_emit = 0, n_acc = 1, k_last = 0;
                    if (is_stop(pred[0])) {
                        why = 1;
                    } else {
                        emit[n_emit++] = pred[0];
                        for (int j = 0; j < actual_k; ++j) {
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
                    if (mtp_auto && !gap_adaptive) {
                        const int max_auto_k = (cur_pos >= 8192) ? 2 : 3;
                        if (n_acc == T) cur_mtp_k = std::min(max_auto_k, cur_mtp_k + 1);
                        else            cur_mtp_k = std::max(1, cur_mtp_k - 1);
                    }
                } else {
                    const int32_t tok = cur_tok;
                    cur_tok = engine.forward_chunk(&tok, 1, cur_pos, true, nullptr, nullptr, false);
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
        if (g.open(path)) {
            ctx->model_name = g.str("general.name");
            if (const int64_t key = g.key("tokenizer.ggml.tokens"); key >= 0) {
                const size_t count = gguf_get_arr_n(g.ctx, key);
                for (size_t id = 0; id < count; ++id) {
                    const char * piece = gguf_get_arr_str(g.ctx, key, id);
                    if (!piece) continue;
                    if (ctx->sys_end_tok < 0 && strcmp(piece, "[/SYSTEM_PROMPT]") == 0) ctx->sys_end_tok = (int) id;
                    else if (ctx->inst_tok < 0 && strcmp(piece, "[INST]") == 0) ctx->inst_tok = (int) id;
                    if (ctx->sys_end_tok >= 0 && ctx->inst_tok >= 0) break;
                }
            }
        }
    }
    try {
        if (!ctx->engine.init(path, o.max_ctx)) return nullptr;
        ctx->init_prefix();
    } catch (const nc::nc_error &) {
        return nullptr;
    }
    return ctx.release();
}
