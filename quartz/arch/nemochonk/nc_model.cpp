// NemoChonk (Mistral 5 Nano 95B-A7B) C API entry point (qz_nemochonk_create).
#include "arch.h"
#include "core/batch.h"
#include "core/prefix_cache.h"
#include "core/seq_store.h"
#include "core/seq_swap.h"
#include "core/seq_rows.h"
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
    qz_seq_store seq;
    qz_seq_resident res;
    qz_seq_swap_hooks swap_hk;
    std::string model_name;
    std::atomic<int> aborted{0};

    // Continuous multi-stream batch state (core/batch.h)
    struct batch_slot {
        std::vector<int> tab;
        std::vector<int32_t> eng_hist;
    };
    batch_slot bslots[nc::nc_card::NC_MAX_BATCH];
    int cap_slot = -1;
    int32_t cap_tok = 0;
    int cap_pos = 0;
    bool cap_ok = false;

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
    int inst_end_tok = -1;
    int tool_res_end_tok = -1;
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

        swap_hk.boundary = (inst_tok >= 0) ? inst_tok : (sys_end_tok >= 0 ? sys_end_tok : 0);
        swap_hk.min_host_rows = 256;
        swap_hk.images = false;
        swap_hk.restore_blob = [this](int c, const char * blob, int /*pos*/, qz_pcache::slot & sn) {
            size_t off = 0;
            for (size_t j = 0; j < prefix.blobs.size(); ++j) {
                std::memcpy(sn.host[c][j], blob + off, prefix.blobs[j].bytes);
                off += prefix.blobs[j].bytes;
            }
        };

        qz_seq_store::hooks shk{};
        shk.kv_page_bytes = [this](int) { return engine.kv_page_bytes(); };
        shk.kv_buffers    = [](int) { return 1; };
        shk.kv_copy       = [this](int c, const int * phys, int np, void * host, int dir, hipStream_t stm) {
            engine.kv_copy_pages(c, phys, np, host, dir, stm);
        };
        shk.page_dup      = [this](int c, int src, int dst, hipStream_t stm) {
            engine.kv_page_dup(c, src, dst, stm);
        };
        shk.bind          = [this](const std::vector<int> & tab) { engine.bind_ptab(tab); };
        shk.blob_bytes    = [this](int) {
            size_t b = 0;
            for (const auto & bl : prefix.blobs) b += bl.bytes;
            return b;
        };
        shk.blob_copy     = [this](int c, void * host, int dir, hipStream_t stm) {
            (void) hipSetDevice(qz_dev_of(c));
            char * hp = (char *) host;
            const hipMemcpyKind kind = (dir == qz_seq_store::D2H) ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice;
            for (const auto & bl : prefix.blobs) {
                if (dir == qz_seq_store::D2H) (void) hipMemcpyAsync(hp, bl.live[c], bl.bytes, kind, stm);
                else                          (void) hipMemcpyAsync(bl.live[c], hp, bl.bytes, kind, stm);
                hp += bl.bytes;
            }
        };
        shk.invalidate_drafter = [](int) {};

        if (seq.init(shk, nc::nc_engine::TP, streams)) {
            seq.live_keys = &prefix.keys;
            if (qz_env_int("QZ_KV_POOL", 1) && engine.pool_pages > 1) {
                seq.init_pool(engine.pool_pages - 1, engine.n_kv_pages);
                engine.kv_keep = true;
            }
        }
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
                if (nx) *nx = im.nt;
                if (ny) *ny = 1;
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
        if (nx) *nx = nt;
        if (ny) *ny = 1;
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
        resident_tokens = seq.on ? seq.resident_rows() : (int) prefix.keys.size();
        total_ctx_tokens = engine.capacity;
    }

    int max_ctx() const override { return engine.capacity; }
    void abort() override { aborted.store(1); }
    void clear_abort() override { aborted.store(0); }
    bool supports_yield() const override { return seq.on; }
    int max_batch() const override {
        return (seq.npg > 0 && engine.can_batch()) ? nc::nc_card::NC_MAX_BATCH : 1;
    }
    bool batchable(const qz_req & r) const override {
        return max_batch() > 1 && r.n_images == 0 && r.n_prompt >= 2 && r.max_new >= 1 &&
               r.n_prompt + r.max_new <= engine.capacity;
    }

    void batch_slot_clear(int s) {
        for (int ph : bslots[s].tab) if (ph >= 0) seq.page_drop(ph);
        bslots[s].tab.clear();
        bslots[s].eng_hist.clear();
    }

    bool batch_ensure_private(int s, int pos) {
        const int lp = pos >> 6;
        if (lp < 0 || lp >= engine.n_kv_pages) return false;
        if ((int) bslots[s].tab.size() < engine.n_kv_pages)
            bslots[s].tab.resize(engine.n_kv_pages, -1);
        const int old_ph = bslots[s].tab[lp];
        if (old_ph >= 0 && seq.ref[old_ph] == 1) return true;
        const int new_ph = seq.page_fresh();
        if (new_ph < 0) return false;
        if (old_ph >= 0) {
            if ((pos & 63) != 0) {
                for (int c = 0; c < nc::nc_engine::TP; ++c) {
                    engine.kv_page_dup(c, old_ph, new_ph, engine.C[c].st);
                }
                for (int c = 0; c < nc::nc_engine::TP; ++c) {
                    (void) hipSetDevice(qz_dev_of(c));
                    (void) hipStreamSynchronize(engine.C[c].st);
                }
                (void) hipSetDevice(qz_dev_of(0));
            }
            seq.page_drop(old_ph);
        }
        bslots[s].tab[lp] = new_ph;
        engine.batch_upload_slot_ptab(s, bslots[s].tab);
        return true;
    }

    static int get_cfg_mtp_k() {
        const char * e = getenv("QZ_NC_MTP");
        if (!e) return -1; // default: adaptive depth 1..3 (or 1..5 with QZ_NC_MTP=4/5)
        int v = atoi(e);
        return v < 0 ? 0 : (v > (nc::NC_MTP_MAX_T - 1) ? (nc::NC_MTP_MAX_T - 1) : v);
    }

    void decode_batch(qz_req * const * rs, int n) override {
        if (!engine.init_batch_slots()) {
            for (int k = 0; k < n; ++k) sched.batch_requeue(rs[k]);
            return;
        }
        const int cfg_mtp_k = get_cfg_mtp_k();
        const bool sync_mtp = ((cfg_mtp_k < 0 || cfg_mtp_k > 0) && engine.has_mtp());
        static const bool cfg_batch_spec = (!getenv("QZ_NC_BATCH_SPEC") || atoi(getenv("QZ_NC_BATCH_SPEC")) != 0);
        static const bool cfg_batch4_spec = (!getenv("QZ_NC_BATCH4_SPEC") || atoi(getenv("QZ_NC_BATCH4_SPEC")) != 0);
        const bool batch_spec_avail = (cfg_batch_spec && sync_mtp && engine.has_eagle3);
        float batch_acc_ema = 0.65f;
        int batch_dyn_t2 = 3;
        int batch_dyn_t3 = 2;
        int batch_dyn_t4 = 2;
        int batch_plain_probe = 0;
        int oop_before = 0;
        bool enter_oop = false;
        const bool do_prof = qz_batch_log();
        struct prof_bucket {
            int rounds = 0;
            double draft_ms = 0.0, eng_ms = 0.0, ver_ms = 0.0, com_ms = 0.0;
        };
        prof_bucket prof_tot{};
        prof_bucket prof_bt[nc::nc_card::NC_MAX_BATCH + 1][5]{};
        auto prof_now = []() { return std::chrono::steady_clock::now(); };
        auto prof_ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::vector<qz_bstream> B;
        qz_batch_ops<qz_bstream> ops{};
        ops.min_round = 2;
        ops.no_pages = [&]() { return enter_oop || seq.out_of_pages > oop_before; };
        ops.enter = [&](qz_bstream & b, int j) -> bool {
            enter_oop = false;
            oop_before = seq.out_of_pages;
            if (seq.npg > 0 && j > 0) {
                seq.release_live(0);
                std::vector<uint8_t> pin(seq.npg, 0);
                int pinned = 0;
                for (int s = 0; s < j; ++s) {
                    for (int ph : bslots[s].tab) {
                        if (ph >= 0 && ph < seq.npg && !pin[ph]) { pin[ph] = 1; ++pinned; }
                    }
                }
                int shared_pinned = 0;
                const int plen = std::min<int>(b.r->n_prompt, (int) b.r->prompt.size());
                for (const auto & e : seq.entries) {
                    if (e.vpg.empty()) continue;
                    const int lim = std::min<int>(plen, (int) e.keys.size());
                    int lcp = 0;
                    while (lcp < lim && e.keys[lcp] == (uint64_t) (uint32_t) b.r->prompt[lcp]) ++lcp;
                    const int n_sh_pg = std::min<int>(lcp >> 6, (int) e.vpg.size());
                    int cnt = 0;
                    for (int lp = 0; lp < n_sh_pg; ++lp) {
                        const int ph = e.vpg[lp];
                        if (ph >= 0 && ph < seq.npg && pin[ph]) ++cnt;
                    }
                    if (cnt > shared_pinned) shared_pinned = cnt;
                }
                const int need_pages = (std::min(b.r->n_prompt + std::min(b.r->max_new, 1024) + 16, engine.capacity) + 63) >> 6;
                const int net_need = std::max(0, need_pages - shared_pinned);
                const int avail_pages = seq.npg - pinned - 8 * j;
                if (net_need > avail_pages) {
                    enter_oop = true;
                    fprintf(stderr, "nemochonk: deferring req %d (need %d net pages, shared %d, avail %d / %d, active %d)\n",
                            b.r->id, net_need, shared_pinned, avail_pages, seq.npg, j);
                    return false;
                }
            }
            cap_slot = j;
            cap_ok = false;
            qz_stats st{};
            const int rc = qz_batch_generate(this, *b.r, st);
            cap_slot = -1;
            if (!cap_ok) {
                if (seq.npg > 0) seq.release_live(0);
                batch_slot_clear(j);
                b.r->st = st;
                b.r->rc = rc;
                b.stop = st.stop;
                return false;
            }
            b.n_cached = st.n_cached;
            b.pos = cap_pos;
            b.anchor = cap_tok;
            b.rows = 1;
            qz_bemit(b, &cap_tok, 1);
            if (b.end) {
                const bool can_park = (seq.npg > 0 && !bslots[j].tab.empty());
                qz_seq_park(seq, swap_hk, b.r->prompt, b.r->owner, b.rid, b.gen, b.stop, b.stop_id,
                            can_park, bslots[j].tab,
                            [this, j](int c, void * host) { engine.batch_slot_blob_d2h(c, j, host); });
                batch_slot_clear(j);
                b.r->st = st;
                b.r->st.n_gen = (int) b.gen.size();
                b.r->st.decode_tok = 1;
                b.r->st.stop = b.stop;
                b.r->rc = 0;
                return false;
            }
            return true;
        };
        ops.begin = [&]() {
            if (seq.npg > 0) seq.release_live(0);
            prefix.drop();
            res = {};
        };
        ops.room = [&](qz_bstream & b) -> bool {
            if (b.pos + 2 > engine.capacity) return false;
            if (sync_mtp && b.pos > 0 && (b.pos & 63) == 0 && !batch_ensure_private(b.slot, b.pos - 1)) return false;
            if (!batch_ensure_private(b.slot, b.pos)) return false;
            if (((b.pos + 1) >> 6) != (b.pos >> 6) && !batch_ensure_private(b.slot, b.pos + 1)) return false;
            return true;
        };
        ops.round = [&](std::vector<qz_bstream *> & L) {
            const int nb = (int) L.size();
            int32_t pos[nc::nc_card::NC_MAX_BATCH];
            int     slots[nc::nc_card::NC_MAX_BATCH];
            for (int s = 0; s < nb; ++s) {
                pos[s]   = L[s]->pos;
                slots[s] = L[s]->slot;
            }
            int T = 1;
            const bool allow_spec_nb = (nb == 2 || nb == 3 || (nb == 4 && cfg_batch4_spec));
            if (batch_spec_avail && allow_spec_nb) {
                if (cfg_mtp_k < 0) {
                    const int cur_t = (nb == 2) ? batch_dyn_t2 : ((nb == 3) ? batch_dyn_t3 : batch_dyn_t4);
                    if (cur_t == 1) {
                        if (++batch_plain_probe >= 16) { batch_plain_probe = 0; T = 2; }
                        else T = 1;
                    } else {
                        T = cur_t;
                    }
                } else {
                    if (nb == 2)      T = std::min(4, cfg_mtp_k + 1);
                    else if (nb == 3) T = (cfg_mtp_k >= 3) ? 4 : 2;
                    else              T = std::min(3, cfg_mtp_k + 1);
                }
                for (int s = 0; s < nb && T > 1; ++s) {
                    const int rem = L[s]->r->max_new - (int) L[s]->gen.size();
                    if (rem < 2) { T = 1; break; }
                    if (rem < T) T = rem;
                    if (pos[s] + T + 1 > engine.capacity) {
                        T = std::max(1, engine.capacity - pos[s] - 1);
                    }
                }
                if (nb == 3 && T == 3) T = 2; // 3x3=9 not instantiated; 3x2=6 and 3x4=12 are
                if (T > 1) {
                    for (int s = 0; s < nb && T > 1; ++s) {
                        for (int p = pos[s] + 1; p <= pos[s] + T - 1; ++p) {
                            if ((p >> 6) != (pos[s] >> 6) && !batch_ensure_private(slots[s], p)) {
                                T = 1;
                                break;
                            }
                        }
                    }
                }
            }
            if (T == 1) {
                int32_t toks[nc::nc_card::NC_MAX_BATCH];
                int32_t pred[nc::nc_card::NC_MAX_BATCH];
                for (int s = 0; s < nb; ++s) toks[s] = L[s]->anchor;
                const auto te0 = do_prof ? prof_now() : std::chrono::steady_clock::time_point{};
                const bool use_mbox = engine.has_mbox_eng();
                std::function<void(uint8_t *)> on_eng_mbox;
                std::function<void()> on_eng_spec;
                if (engine.engram.enabled) {
                    engine.cancel_engram_prefetch();
                    if (use_mbox) {
                        on_eng_mbox = [&](uint8_t * dst_base) {
                            nc::nc_engram_host::batch_eng_item items[nc::nc_card::NC_MAX_BATCH];
                            for (int s = 0; s < nb; ++s) {
                                items[s] = { &bslots[slots[s]].eng_hist, &toks[s], pos[s], 1,
                                             dst_base + (size_t) s * nc::NC_ENG_PKT_BYTES };
                            }
                            engine.engram.prepare_batch(items, nb);
                        };
                        on_eng_spec = [&]() {
                            const std::vector<int32_t> * hists[nc::nc_card::NC_MAX_BATCH];
                            for (int s = 0; s < nb; ++s) hists[s] = &bslots[slots[s]].eng_hist;
                            engine.engram.speculate_next_willneed_batch(hists, pos, nb);
                        };
                    } else {
                        nc::nc_engram_host::batch_eng_item items[nc::nc_card::NC_MAX_BATCH];
                        for (int s = 0; s < nb; ++s) {
                            items[s] = { &bslots[slots[s]].eng_hist, &toks[s], pos[s], 1,
                                         engine.eng_pkt_slot(0) + (size_t) s * nc::NC_ENG_PKT_BYTES };
                        }
                        engine.engram.prepare_batch(items, nb);
                        engine.upload_engram_h2d(nb, 0);
                        (void) hipSetDevice(qz_dev_of(0));
                    }
                }
                const auto tv0 = do_prof ? prof_now() : std::chrono::steady_clock::time_point{};
                engine.run_batch_graph(toks, pos, slots, nb, pred, sync_mtp, on_eng_mbox, on_eng_spec);
                if (do_prof) {
                    const auto tv1 = prof_now();
                    const double em = prof_ms(te0, tv0), vm = prof_ms(tv0, tv1);
                    prof_tot.rounds++; prof_tot.eng_ms += em; prof_tot.ver_ms += vm;
                    auto & pb = prof_bt[nb][1];
                    pb.rounds++; pb.eng_ms += em; pb.ver_ms += vm;
                }
                for (int s = 0; s < nb; ++s) {
                    L[s]->tpos = L[s]->pos;
                    L[s]->tn = 1;
                    L[s]->pos += 1;
                    L[s]->anchor = pred[s];
                    L[s]->rounds += 1;
                    L[s]->rows += 1;
                    qz_bemit(*L[s], &pred[s], 1);
                }
                return;
            }
            int32_t draft[nc::nc_card::NC_BATCH_MAX_N];
            int32_t pred[nc::nc_card::NC_BATCH_MAX_N];
            int32_t k_last[nc::nc_card::NC_MAX_BATCH];
            for (int s = 0; s < nb; ++s) draft[s * T + 0] = L[s]->anchor;
            const bool chained_toks = !engine.engram.enabled;
            const bool use_mbox = engine.has_mbox_eng();
            const auto td0 = do_prof ? prof_now() : std::chrono::steady_clock::time_point{};
            // Launch EAGLE-3 drafting asynchronously on GPU FIRST!
            engine.run_batch_eagle3_draft(slots, pos, draft, nb, T, /*sync_host=*/false);
            if (engine.engram.enabled) {
                engine.cancel_engram_prefetch();
                // Overlap CPU Engram prep of the B known anchor tokens with GPU EAGLE-3 drafting!
                uint8_t * dst_base = use_mbox ? engine.eng_mbox_pkt_base() : engine.eng_pkt_slot(0);
                nc::nc_engram_host::batch_eng_item anchor_items[nc::nc_card::NC_MAX_BATCH];
                for (int s = 0; s < nb; ++s) {
                    anchor_items[s] = { &bslots[slots[s]].eng_hist, &draft[s * T + 0], pos[s], 1,
                                        dst_base + (size_t) (s * T) * nc::NC_ENG_PKT_BYTES };
                }
                engine.engram.prepare_batch(anchor_items, nb);
                engine.sync_batch_eagle3_draft(draft, nb, T);
            }
            const auto te0 = do_prof ? prof_now() : std::chrono::steady_clock::time_point{};
            std::function<void(uint8_t *)> on_eng_mbox;
            std::function<void()> on_eng_spec;
            if (engine.engram.enabled) {
                if (use_mbox) {
                    on_eng_mbox = [&](uint8_t * dst_base) {
                        nc::nc_engram_host::batch_eng_item draft_items[nc::nc_card::NC_MAX_BATCH];
                        for (int s = 0; s < nb; ++s) {
                            draft_items[s] = { &bslots[slots[s]].eng_hist, &draft[s * T + 1], pos[s] + 1, T - 1,
                                               dst_base + (size_t) (s * T + 1) * nc::NC_ENG_PKT_BYTES };
                        }
                        engine.engram.prepare_batch(draft_items, nb);
                    };
                    on_eng_spec = [&]() {
                        const std::vector<int32_t> * hists[nc::nc_card::NC_MAX_BATCH];
                        int32_t spec_pos[nc::nc_card::NC_MAX_BATCH];
                        for (int s = 0; s < nb; ++s) {
                            hists[s] = &bslots[slots[s]].eng_hist;
                            spec_pos[s] = pos[s] + T - 1;
                        }
                        engine.engram.speculate_next_willneed_batch(hists, spec_pos, nb);
                    };
                } else {
                    nc::nc_engram_host::batch_eng_item draft_items[nc::nc_card::NC_MAX_BATCH];
                    for (int s = 0; s < nb; ++s) {
                        draft_items[s] = { &bslots[slots[s]].eng_hist, &draft[s * T + 1], pos[s] + 1, T - 1,
                                           engine.eng_pkt_slot(0) + (size_t) (s * T + 1) * nc::NC_ENG_PKT_BYTES };
                    }
                    engine.engram.prepare_batch(draft_items, nb);
                    engine.upload_engram_h2d(nb * T, 0);
                    (void) hipSetDevice(qz_dev_of(0));
                }
            }
            const auto tv0 = do_prof ? prof_now() : std::chrono::steady_clock::time_point{};
            engine.run_batch_verify_graph(draft, pos, slots, nb, T, pred, chained_toks, on_eng_mbox, on_eng_spec);
            const auto tc0 = do_prof ? prof_now() : std::chrono::steady_clock::time_point{};
            int tot_acc_drafts = 0;
            for (int s = 0; s < nb; ++s) {
                const qz_req & r = *L[s]->r;
                const int gen_sz = (int) L[s]->gen.size();
                int kl = 0;
                for (int k = 0; k < T - 1; ++k) {
                    const int32_t tok = pred[s * T + k];
                    bool hit_stop = false;
                    for (int32_t sd : r.stop) if (tok == sd) { hit_stop = true; break; }
                    if (hit_stop || gen_sz + (k + 1) >= r.max_new) break;
                    if (tok == draft[s * T + k + 1]) kl = k + 1;
                    else break;
                }
                k_last[s] = kl;
                tot_acc_drafts += kl;
            }
            engine.batch_mtp_commit(slots, pos, draft, k_last, nb, T);
            if (do_prof) {
                const auto tc1 = prof_now();
                const double dm = prof_ms(td0, te0), em = prof_ms(te0, tv0), vm = prof_ms(tv0, tc0), cm = prof_ms(tc0, tc1);
                prof_tot.rounds++; prof_tot.draft_ms += dm; prof_tot.eng_ms += em; prof_tot.ver_ms += vm; prof_tot.com_ms += cm;
                if (T >= 1 && T <= 4) {
                    auto & pb = prof_bt[nb][T];
                    pb.rounds++; pb.draft_ms += dm; pb.eng_ms += em; pb.ver_ms += vm; pb.com_ms += cm;
                }
            }
            if (engine.engram.enabled) {
                for (int s = 0; s < nb; ++s) {
                    const size_t keep = (size_t) (pos[s] + k_last[s] + 1);
                    auto & eh = bslots[slots[s]].eng_hist;
                    if (eh.size() > keep) eh.resize(keep);
                }
            }
            for (int s = 0; s < nb; ++s) {
                const int n_acc = k_last[s] + 1;
                L[s]->tpos = L[s]->pos;
                L[s]->tn = n_acc;
                L[s]->pos += n_acc;
                L[s]->anchor = pred[s * T + k_last[s]];
                L[s]->rounds += 1;
                L[s]->rows += n_acc;
                qz_bemit(*L[s], &pred[s * T], n_acc);
            }
            if (cfg_mtp_k < 0) {
                const float round_acc_rate = (float) tot_acc_drafts / (float) (nb * (T - 1));
                batch_acc_ema = 0.25f * round_acc_rate + 0.75f * batch_acc_ema;
                if (batch_acc_ema < 0.18f) { batch_dyn_t2 = 1; batch_plain_probe = 0; }
                else if (batch_dyn_t2 == 1) { batch_dyn_t2 = 2; }
                else if (batch_dyn_t2 == 4 && batch_acc_ema < 0.52f) { batch_dyn_t2 = 3; }
                else if (batch_dyn_t2 == 3 && batch_acc_ema > 0.70f) { batch_dyn_t2 = 4; }
                else if (batch_dyn_t2 == 3 && batch_acc_ema < 0.42f) { batch_dyn_t2 = 2; }
                else if (batch_dyn_t2 == 2 && batch_acc_ema > 0.58f) { batch_dyn_t2 = 3; }

                if (batch_acc_ema < 0.25f) { batch_dyn_t3 = 1; batch_plain_probe = 0; }
                else if (batch_dyn_t3 == 1) { batch_dyn_t3 = 2; }

                if (batch_acc_ema < 0.25f) { batch_dyn_t4 = 1; batch_plain_probe = 0; }
                else if (batch_dyn_t4 == 1) { batch_dyn_t4 = 2; }
                else if (batch_dyn_t4 == 3 && batch_acc_ema < 0.55f) { batch_dyn_t4 = 2; }
                else if (batch_dyn_t4 == 2 && batch_acc_ema > 0.72f) { batch_dyn_t4 = 3; }
            }
        };
        ops.leave = [&](qz_bstream & b) {
            const int s = b.slot;
            const bool can_park = (seq.npg > 0 && !bslots[s].tab.empty() && b.stop != 2 && b.stop != -1);
            qz_seq_park(seq, swap_hk, b.r->prompt, b.r->owner, b.rid, b.gen, b.stop, b.stop_id,
                        can_park, bslots[s].tab,
                        [this, s](int c, void * host) { engine.batch_slot_blob_d2h(c, s, host); });
            batch_slot_clear(s);
        };
        ops.swap = [&](int a, int b) {
            std::swap(bslots[a], bslots[b]);
            engine.batch_swap_slots(a, b);
        };
        ops.restore = [&]() {
            if (seq.npg > 0) engine.bind_ptab(seq.tab);
        };
        ops.tag = [&]() {
            if (batch_spec_avail) return std::string("batched+e3_spec");
            return std::string(sync_mtp ? "batched+mtp_sync" : "batched");
        };
        ops.prof = [&]() -> std::string {
            if (!do_prof || prof_tot.rounds <= 0) return {};
            const double nr = (double) prof_tot.rounds;
            char buf[256];
            snprintf(buf, sizeof(buf), "; draft %.2f / eng %.2f / ver %.2f / com %.2f ms",
                     prof_tot.draft_ms / nr, prof_tot.eng_ms / nr, prof_tot.ver_ms / nr, prof_tot.com_ms / nr);
            std::string out(buf);
            for (int bb = 2; bb <= nc::nc_card::NC_MAX_BATCH; ++bb) {
                for (int tt = 1; tt <= 4; ++tt) {
                    const auto & pb = prof_bt[bb][tt];
                    if (pb.rounds <= 0) continue;
                    const double r = (double) pb.rounds;
                    snprintf(buf, sizeof(buf), " [B%dT%d(%d): %.2f/%.2f/%.2f/%.2f]",
                             bb, tt, pb.rounds, pb.draft_ms / r, pb.eng_ms / r, pb.ver_ms / r, pb.com_ms / r);
                    out += buf;
                }
            }
            return out;
        };
        qz_batch_run(this, rs, n, B, ops, [this]() { return aborted.load() != 0; });
    }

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

            const int cfg_mtp_k = get_cfg_mtp_k();
            const bool mtp_auto = (cfg_mtp_k < 0);
            const bool mtp_enabled = ((mtp_auto || cfg_mtp_k > 0) && engine.has_mtp());
            const bool can_mtp = (mtp_enabled && n_prompt >= 2);
            const bool need_mtp = mtp_enabled;

            if (req_slice == 0) res.y_prev = -1;
            if (seq.on) {
                seq.live_rows = (int) prefix.keys.size();
                qz_seq_begin(seq, prefix, swap_hk, res, pkeys, req_id);
                qz_seq_enter(seq, prefix, swap_hk, pkeys, n_prompt, owner_req);
            }

            qz_seq_window win;
            bool mapped = false;
            win.init(n_prompt, max_new, nc::NC_MTP_MAX_T + 2, engine.capacity);

            int p_start = 0;
            if (!prefix.slots.empty() && (!need_mtp || prefix_has_mtp)) {
                qz_pcache::slot * best = prefix.match(pkeys, n_prompt);
                if (best && best->pos > 0) {
                    p_start = best->pos;
                    prefix.forget_past(p_start);
                    prefix.restore(*best);
                    engine.invalidate_dec_meta();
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
            if (seq.npg > 0 && !win.map(seq, mapped, p_start)) {
                fprintf(stderr, "nemochonk: out of KV pages at p_start=%d (wend=%d)\n", p_start, win.wend);
                return finish(-1);
            }

            // Pin a snapshot right after the system prompt / before the first user turn
            // so multi-turn chats and agent loops reuse the shared system prefix.
            int head_cut = -1;
            int tail_cut = -1;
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
                // Also pin a snapshot at the last [/INST] or [/TOOL_RESULTS] (just before [THINK])
                // so multi-turn reasoning chats AND tool-call agent loops (which strip [THINK] from
                // prior turns) bind 99.99% of the previous turn instead of falling back up to 4096 tok!
                const int cut_floor = std::max(std::max(head_cut, 0) + 256, p_start + 1);
                if (inst_end_tok >= 0 || tool_res_end_tok >= 0) {
                    for (int i = n_prompt - 1; i >= cut_floor; --i) {
                        if (prompt[i] == inst_end_tok || prompt[i] == tool_res_end_tok) { tail_cut = i; break; }
                    }
                }
            }

            int next_tok = 0;
            const float * const * img_ptrs = n_images > 0 ? img_dev : nullptr;
            const int pf_sub = std::clamp(qz_env_int("QZ_NC_PF_SUB", 512), 64, nc::nc_engine::M_MAX);
            const int tick_rounds = std::clamp(qz_env_int("QZ_NC_TICK_ROUNDS", 2), 1, 8);
            auto calc_chunk_m = [&](int pos) -> int {
                int cm = std::min(batch_tick ? pf_sub : nc::nc_engine::M_MAX, n_prompt - pos);
                if (head_cut > pos && head_cut < pos + cm) cm = head_cut - pos;
                if (tail_cut > pos && tail_cut < pos + cm) cm = tail_cut - pos;
                return cm;
            };
            for (int p0 = p_start; p0 < n_prompt; ) {
                const bool ab = aborted.load() || (enter_abort && enter_abort->load());
                const bool yl = !ab && (cap_slot < 0) && yield_flag.load();
                if (ab || yl) {
                    if (engine.engram.enabled) engine.cancel_engram_prefetch(p0);
                    if (!prefix.slots.empty() && p0 > 0) {
                        prefix.forget_past(p0);
                        prefix.keys.assign(pkeys.begin(), pkeys.begin() + p0 + 1);
                    } else {
                        prefix.drop();
                    }
                    if (seq.on) seq.live_rows = (int) prefix.keys.size();
                    if (yl) {
                        res.yielded = true;
                        res.live_ok = false;
                        return finish(5);
                    }
                    return finish(2);
                }
                if (batch_tick && p0 > p_start) {
                    if (engine.engram.enabled) engine.cancel_engram_prefetch(p0);
                    const size_t mb_bytes = (size_t) engine.hp.n_embd * sizeof(float);
                    const bool save_mtph = (need_mtp && engine.C[0].mtp_h && engine.C[0].tick_mtph_d);
                    if (save_mtph) {
                        for (int c = 0; c < nc::nc_engine::TP; ++c) {
                            (void) hipSetDevice(qz_dev_of(c));
                            (void) hipMemcpyAsync(engine.C[c].tick_mtph_d, engine.C[c].mtp_h, mb_bytes, hipMemcpyDeviceToDevice, engine.C[c].st);
                        }
                        (void) hipSetDevice(qz_dev_of(0));
                    }
                    std::vector<int32_t> saved_eng;
                    if (engine.engram.enabled) saved_eng.swap(engine.engram.hist);
                    for (int tr = 0; tr < tick_rounds; ++tr) {
                        if (!batch_tick()) break;
                    }
                    if (engine.engram.enabled) saved_eng.swap(engine.engram.hist);
                    if (save_mtph) {
                        for (int c = 0; c < nc::nc_engine::TP; ++c) {
                            (void) hipSetDevice(qz_dev_of(c));
                            (void) hipMemcpyAsync(engine.C[c].mtp_h, engine.C[c].tick_mtph_d, mb_bytes, hipMemcpyDeviceToDevice, engine.C[c].st);
                        }
                        (void) hipSetDevice(qz_dev_of(0));
                    }
                }
                const int m = calc_chunk_m(p0);
                const bool last = (p0 + m == n_prompt);
                const int next_p0 = p0 + m;
                const int next_m  = (!last && !batch_tick) ? calc_chunk_m(next_p0) : 0;
                // Skip blk.40 prefill_mtp_kv on middle chunks outside EAGLE-3's sliding window + sinks (100% lossless!)
                const int e3_win = engine.has_eagle3 ? engine.eagle3_draft_win() : 0;
                const bool chunk_need_mtp = need_mtp && (e3_win <= 0 || p0 < 256 || (p0 + m + e3_win + 256 >= n_prompt));
                next_tok = engine.forward_chunk(prompt + p0, m, p0, last, img_ptrs,
                                                n_images > 0 ? (irow.data() + p0) : nullptr, chunk_need_mtp,
                                                next_m > 0 ? (prompt + next_p0) : nullptr, next_p0, next_m,
                                                (next_m > 0 && n_images > 0) ? (irow.data() + next_p0) : nullptr);
                ++st.prefill_cycles;
                p0 += m;
                if (!prefix.slots.empty() && !(last && tail_cut > 0)) prefix.take(p0);
            }
            if (engine.engram.enabled) engine.wait_engram_prefetch(false);
            if (!prefix.slots.empty()) prefix.keys = pkeys;
            if (seq.on) seq.live_rows = (int) prefix.keys.size();
            const auto t1 = std::chrono::steady_clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // Capture into batch slot if entered from decode_batch (core/batch.h)
            if (cap_slot >= 0) {
                const int last_lp = std::min(n_prompt, engine.capacity - 1) >> 6;
                batch_slot_clear(cap_slot);
                bslots[cap_slot].tab.assign(engine.n_kv_pages, -1);
                for (int lp = 0; lp <= last_lp; ++lp) {
                    const int ph = seq.tab[lp];
                    bslots[cap_slot].tab[lp] = ph;
                    if (ph >= 0) seq.ref[ph]++;
                }
                engine.batch_copy_live_to_slot(cap_slot, bslots[cap_slot].tab);
                if (engine.engram.enabled) bslots[cap_slot].eng_hist = engine.engram.hist;
                cap_tok = next_tok;
                cap_pos = n_prompt;
                cap_ok = true;
                return finish(0);
            }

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
            static const bool cfg_adapt_gap = (!getenv("QZ_NC_MTP_ADAPT_GAP") || atoi(getenv("QZ_NC_MTP_ADAPT_GAP")) != 0);
            const float base_gap = engine.mtp_draft_gap();
            const bool use_adapt_gap = (cfg_adapt_gap && engine.has_eagle3 && base_gap > 0.0f && engine.mtp_draft_cump() <= 0.0f);
            float ema_acc = 0.75f;
            while (why == 0 && st.n_gen < max_new) {
                if (aborted.load()) { why = 2; break; }
                if (yield_flag.load()) { why = 5; break; }
                if (seq.npg > 0 && !win.grow(seq, cur_pos, nc::NC_MTP_MAX_T + 2)) { why = 5; break; }
                const int rem = max_new - st.n_gen;
                const int max_k_ctx = engine.capacity - cur_pos - 2;
                if (mtp_auto && gap_adaptive) cur_mtp_k = (cur_pos >= 8192) ? 2 : auto_k_hi;
                const int mtp_k = can_mtp ? std::min(cur_mtp_k, std::min(rem - 1, max_k_ctx)) : 0;
                if (mtp_k >= 1) {
                    int32_t draft[nc::NC_MTP_MAX_T], pred[nc::NC_MTP_MAX_T], emit[nc::NC_MTP_MAX_T];
                    float gap_ov = -1.0f;
                    if (use_adapt_gap) {
                        const float d = ema_acc - 0.75f;
                        gap_ov = base_gap - ((d > 0.0f) ? (d * 8.0f) : (d * 6.0f));
                        if (gap_ov < 2.5f) gap_ov = 2.5f;
                        if (gap_ov > 6.5f) gap_ov = 6.5f;
                    }
                    const int actual_k = engine.run_mtp_draft_and_verify(cur_tok, mtp_k, cur_pos, draft, pred, gap_ov);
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
                    if (use_adapt_gap && actual_k > 0) {
                        const float r_acc = (float) (n_acc - 1) / (float) actual_k;
                        ema_acc = 0.75f * ema_acc + 0.25f * r_acc;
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
                    cur_tok = engine.forward_chunk(&tok, 1, cur_pos, true, nullptr, nullptr, need_mtp);
                    if (!prefix.slots.empty()) prefix.keys.push_back((uint32_t) tok);
                    ++cur_pos;
                    ++st.decode_cycles;
                    ++st.decode_tok;
                    if (is_stop(cur_tok)) { why = 1; break; }
                    ++st.n_gen;
                    if (cb && !cb(user, &cur_tok, 1)) { why = 3; break; }
                }
            }
            auto commit_tail = [&]() -> bool {
                if (prefix.slots.empty() || max_new == 0) return false;
                if (cur_pos < engine.capacity) {
                    prefix.keys.push_back((uint64_t) (uint32_t) cur_tok);
                    prefix.take(cur_pos);
                    return true;
                }
                return false;
            };
            if (!prefix.slots.empty()) {
                if (why == 5) {
                    qz_seq_yield(prefix, res, commit_tail);
                } else if (why == 0 || why == 1) {
                    res.live_ok = commit_tail();
                } else {
                    res.live_ok = false;
                    if (!seq.on && why == 2) prefix.drop();
                }
                if (seq.on) seq.live_rows = (int) prefix.keys.size();
            }
            const auto t2 = std::chrono::steady_clock::now();
            st.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            return finish(why);
        } catch (const nc::nc_error &) {
            res.live_ok = false;
            prefix.drop();
            if (seq.on) seq.live_rows = 0;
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
                    else if (ctx->inst_end_tok < 0 && strcmp(piece, "[/INST]") == 0) ctx->inst_end_tok = (int) id;
                    else if (ctx->tool_res_end_tok < 0 && strcmp(piece, "[/TOOL_RESULTS]") == 0) ctx->tool_res_end_tok = (int) id;
                    if (ctx->sys_end_tok >= 0 && ctx->inst_tok >= 0 && ctx->inst_end_tok >= 0 && ctx->tool_res_end_tok >= 0) break;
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
