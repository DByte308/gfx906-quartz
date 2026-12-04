// inkling2_loop, the C API model (ink2_ctx). Prefill runs in batched chunks
// (ink2_prefill.h) from the deepest prefix-cache snapshot (quartz/core/prefix_cache.h).
// Decode is one step() per token.
#include "ink2_prelude.h"
#include "core/prefix_cache.h"
#include "core/seq_store.h"
#include "core/spec_accept.h"
#include "core/round_log.h"
#include "core/switch.h"
#include "core/draft_cal.h"
#include "core/graph_check.h"
#include "core/batch.h"

#include <atomic>
#include <unordered_map>
#include <algorithm>
#include <deque>

namespace ink2 {

#include "ink2_hparams.h"
#include "ink2_tp.h"
#include "ink2_kernels.h"
#include "ink2_cycle.h"
#include "ink2_engine.h"
#include "ink2_prefill.h"
#include "ink2_wide.h"
#include "ink2_dspark.h"
#include "ink2_dsbatch.h"
#include "ink2_preflight.h"

struct ink2_ctx : qz_ctx {
    std::string name;
    ink2_engine E;
    ink2_pf EPF;
    ink2_wide EW;
    std::atomic<bool> abort_flag{false};
    // Prefix cache: the snapshot is the conv history. The full-attention rows are on the
    // page pool (the live table), the SWA rows in the positional rings: ringpos[r] is the
    // position ring row r holds (-1: none), so the snapshot at s is restorable while the
    // rings still hold its window s - WIN + 1 .. s - 1 (ring_valid).
    qz_pcache pc;
    float * shist[QZ_NC] = {}, * ehist[QZ_NC] = {};
    std::vector<int> ringpos = std::vector<int>(PF_RING, -1);
    void ring_reset() { std::fill(ringpos.begin(), ringpos.end(), -1); }
    void ring_mark(int a, int b) { for (int j = std::max(a, 0); j <= b; j++) ringpos[j & (PF_RING - 1)] = j; }
    bool ring_valid(int s) const {
        for (int j = std::max(0, s - WIN + 1); j < s; j++) if (ringpos[j & (PF_RING - 1)] != j) return false;
        return true;
    }
    // The sequence store (core/seq_store.h): sequences parked when another request takes
    // the engine. Pages: the 22 subpages of the pool. Blob: the conv history plus the SWA
    // window at the restore point ([80 ring buffers][WIN - 1 rows][KVL] f16).
    qz_seq_store seq;
    // QZ_INK_MSCHK=1: the multi-stream verify's unit test. The first request is taken into
    // batch slot 1 after 8 tokens (as a batched stream would enter) and its continuation
    // recorded; each round of a later request first runs a 2-stream verify (its rows, then
    // slot 1's anchor at its next position), checks slot 1's pick against that continuation,
    // then the solo verify, whose rows' top-K must equal the 2-stream round's bit for bit.
    // QZ_INK_MSCHK=2: the same through the wide verify (slot 1 adds 8 rows, so every round
    // is over 8 rows), with a tolerance instead: per row the largest logit difference over
    // the ids both top-Ks hold, and each top-1 flip against the solo row's margin. A flip
    // whose margin exceeds twice the row's difference is not rounding (a "clear" flip).
    struct mschk_t {
        bool on = false, active = false, wide = false;
        double dmax = 0.0, dsum = 0.0, fmax = 0.0;   // largest / summed row difference, largest flip margin
        long nrow = 0, flips = 0, clear = 0, hist[6] = {};   // rows; row maxima < 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, more
        int req = -1, bpos = 0, banc = 0, g0 = 0, bi = 0, rounds = 0, a_bad = 0, b_bad = 0;
        std::vector<int> bref, pg;
    } mk;
    bool live_ok = false;         // the resident sequence ended cleanly (its decode-end snapshot was taken)
    bool res_yielded = false;     // the resident yielded (it resumes for sure)
    int res_req = 0;              // the resident sequence's request id
    static constexpr int NSWB = 2 * (NAPP - 8);   // SWA ring buffers per card (K and V of 40 slots)
    static size_t win_bytes() { return (size_t) NSWB * (WIN - 1) * KVL * sizeof(__half); }
    static size_t hist_bytes() { return (size_t) NAPP * 3 * CHL * 4; }
    // the SWA window of a restore point at s, between card c's rings (of sequence slot sl:
    // 0 the live one, else a batch slot) and host [80][1023][KVL] (async)
    void win_copy(int c, int s, char * host, int dir, hipStream_t st, int sl = 0) {
        E.ring_copy(c, sl, s - (WIN - 1), s, host, dir == qz_seq_store::D2H ? 0 : 1, st);
    }
    // DSpark drafter (QZ_DRAFTER=<drafter gguf>) for speculative rounds. The anchor and
    // the 7 drafts are the 8 rows of the verify kernel (ink2_verify.h).
    ink2_dspark DS;
    ink2_dsbatch DSB;
    bool ds_on = false;
    static constexpr int tail = 64;
    // Images (--mmproj, inkling2v): encoded rows cached by content on the host, plus
    // each card's copy of the current prompt's rows.
    struct img { uint64_t hash = 0; int id = 0, nx = 0, ny = 0; unsigned long use = 0; std::vector<float> rows; };
    inkling2v::qz_vision * vis = nullptr;
    std::vector<img> imgs;
    unsigned long img_clock = 0;
    int img_next = 0;
    float * img_dev[QZ_NC] = {};
    size_t img_cap = 0;

    ~ink2_ctx() override { EW.free_all(); DSB.free_all(); if (vis) inkling2v::qz_vision_free(vis); }   // remaining device memory is freed at exit
    int vision_attach(const char * mmproj) override {
        if (vis) return -1;
        if (QZ_NC != 2) { fprintf(stderr, "inkling2: images are two cards only (the encoder is split in two), not QZ_TP=%d\n", QZ_NC); return -1; }
        if (!inkling2v::qz_vision_is(mmproj)) { fprintf(stderr, "inkling2: %s is not an inkling2v projector\n", mmproj); return -1; }
        vis = inkling2v::qz_vision_load(mmproj);
        ICHECK(hipSetDevice(qz_dev_of(0)));
        if (!vis) return -1;
        if (inkling2v::qz_vision_n_embd(vis) != D) {
            fprintf(stderr, "inkling2: projector width %d != model width %d\n", inkling2v::qz_vision_n_embd(vis), D);
            inkling2v::qz_vision_free(vis); vis = nullptr; return -1;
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
        for (auto & im : imgs)
            if (im.hash == h) {
                im.use = ++img_clock;
                if (nx) *nx = im.nx;
                if (ny) *ny = im.ny;
                return im.id;
            }
        int gx = 0, gy = 0;
        const int nt = inkling2v::qz_vision_encode(vis, bytes, n, &gx, &gy);
        ICHECK(hipSetDevice(qz_dev_of(0)));
        if (nt <= 0) return -1;
        if ((int) imgs.size() >= 8) imgs.erase(std::min_element(imgs.begin(), imgs.end(), [](const img & a, const img & b) { return a.use < b.use; }));
        img im;
        im.hash = h; im.id = img_next++; im.nx = gx; im.ny = gy; im.use = ++img_clock;
        im.rows.resize((size_t) nt * D);
        if (inkling2v::qz_vision_copy_rows(vis, im.rows.data()) != nt) return -1;
        imgs.push_back(std::move(im));
        if (nx) *nx = gx;
        if (ny) *ny = gy;
        return imgs.back().id;
    }
    double image_last_ms() const override { return vis ? inkling2v::qz_vision_last_ms(vis) : 0.0; }
    // The prompt's image rows. Each IMG_PAD run takes the next image, nx * ny long.
    // irow is the image row per position (-1 for a token). keys is the prefix-cache key
    // per position, for an image row its content hash mixed with the row. Uploads the
    // rows to both cards; false when a run does not match the images.
    bool image_rows(const int32_t * p, int P, const int * ids, int n_images, std::vector<int> & irow, std::vector<uint64_t> & keys) {
        if (p[P - 1] == IMG_PAD) { fprintf(stderr, "inkling2: the prompt ends in an image row\n"); return false; }
        std::vector<const img *> im(n_images);
        size_t R = 0;
        for (int k = 0; k < n_images; k++) {
            for (auto & e : imgs) if (e.id == ids[k]) im[k] = &e;
            if (!im[k]) { fprintf(stderr, "inkling2: image %d not in the cache\n", ids[k]); return false; }
            R += (size_t) im[k]->nx * im[k]->ny;
        }
        irow.assign(P, -1);
        int k = 0, row = 0;
        for (int q = 0; q < P;) {
            if (p[q] != IMG_PAD) { q++; continue; }
            int e = q;
            while (e < P && p[e] == IMG_PAD) e++;
            if (k >= n_images || e - q != im[k]->nx * im[k]->ny) {
                fprintf(stderr, "inkling2: image run of %d tokens at %d does not match image %d\n", e - q, q, k);
                return false;
            }
            for (int i = 0; i < e - q; i++) {
                irow[q + i] = row + i;
                uint64_t x = im[k]->hash + 0x9e3779b97f4a7c15ull * (uint64_t) (i + 1);
                x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29;
                keys[q + i] = x | (1ull << 63);           // never a token id
            }
            row += e - q;
            q = e;
            k++;
        }
        if (k != n_images) { fprintf(stderr, "inkling2: %d images for %d image runs\n", n_images, k); return false; }
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            if (R > img_cap) {
                if (img_dev[c]) (void) qz_dfree(img_dev[c]);
                img_dev[c] = nullptr;
                qz_mem_scope mem("images");
                if (qz_dmalloc((void **) &img_dev[c], R * D * sizeof(float)) != hipSuccess) {
                    fprintf(stderr, "inkling2: no device memory for %zu image rows\n", R);
                    img_cap = 0;
                    return false;
                }
            }
            size_t off = 0;
            for (int j = 0; j < n_images; j++) {
                const size_t b = (size_t) im[j]->nx * im[j]->ny * D;
                ICHECK(hipMemcpy(img_dev[c] + off, im[j]->rows.data(), b * sizeof(float), hipMemcpyHostToDevice));
                off += b;
            }
        }
        if (R > img_cap) img_cap = R;
        ICHECK(hipSetDevice(qz_dev_of(0)));
        return true;
    }

    void info(qz_model_info * out) const override {
        memset(out, 0, sizeof(*out));
        snprintf(out->arch, sizeof(out->arch), "inkling2_loop");
        snprintf(out->name, sizeof(out->name), "%s", name.c_str());
        out->n_vocab = VOCAB_REAL;
        out->max_ctx = E.ctx;
        out->img_pad = IMG_PAD;
        out->vision = vis != nullptr;
        out->dspine = ds_on;
    }
    int max_ctx() const override { return E.ctx; }
    void abort() override { abort_flag = true; }
    // time slicing: a text request ends its generate on the scheduler's yield flag (stop 5)
    // at the next decode round or prefill chunk; image requests run to completion
    bool supports_yield() const override { return true; }
    // the batched decode (ink2_batch.h): one plain verify row per stream, each sequence in
    // a batch slot (its own conv history, SWA rings and page table) beside the live one
    struct bslot { bool on = false; std::vector<int> tab; };   // tab: its page references (-1 none)
    bslot bs[INK_SLOTS + 1];          // 1 .. E.nslot; 0 is the live sequence's
    int ms_cap = -1;                  // >= 0: generate stops after the prefill and takes into batch slot ms_cap
    // the verify runs a chain group of CG blocks per row, so a card with fewer than VR * CG
    // blocks (a virtual card: 30) caps the rows of a round, solo or batched
    int rows_cap() const {
        int r = VR;
        for (int c = 0; c < QZ_NC; c++) r = std::min(r, E.C[c].ncu / CG);
        return r;
    }
    int max_batch() const override { return seq.npg && E.nslot >= 2 ? std::min(E.nslot, rows_cap()) : 1; }
    bool batchable(const qz_req & r) const override {
        if (r.n_images || !seq.npg) return false;
        if (std::find(r.prompt.begin(), r.prompt.end(), IMG_PAD) != r.prompt.end()) return false;
        qz_sampling m;
        return r.greedy || qz_sampling_from_c(&r.smp, m);
    }
    void decode_batch(qz_req * const * rs, int n) override;   // ink2_batch.h
    void take_slot(int sl, const int32_t * prompt, int P);
    bool grow_slot(int sl, int upto);
    void clear_slot(int sl);
    // Speculative sampling (core/spec_accept.h) of the drafts d[0 .. nd), row r testing
    // d[r], with sp.tk holding the rows 0 .. nd: each row's p is the sampler's own chain, q
    // comes from the drafter (its live state, or sn: a batch stream's saved one) at
    // invTq and the target's softcap. The round's rows' candidate ids (plus each row's
    // draft, when p does not list it) go to the cards in one launch, then row r accepts
    // d[r] or the residual ends the round. out[0 .. na) are the accepted drafts and out[na]
    // the residual (or row nd's pick when all pass), so the round emits na + 1 tokens; na
    // is returned. dprob: q of each draft (the solo calibration).
    int spec_pick(qz_sampler & sp, const int * d, int nd, float invTq, float cap,
                  const ink2_dspark::qsnap * sn, int32_t * out, float * dprob = nullptr) {
        std::vector<float> w;
        int rid[DS_BS][DS_QID], rn[DS_BS], dslot[DS_BS];
        float rw[DS_BS][DS_QID], lgt[DS_BS * DS_QID], lse[DS_BS];
        double qall[DS_BS][DS_QID];
        for (int r = 0; r < DS_BS; r++)
            for (int i = 0; i < DS_QID; i++) { rid[r][i] = -1; rw[r][i] = 0.f; }
        for (int r = 0; r < nd; r++) {
            const int nc = sp.row_chain(r, w);
            int m = 0;
            dslot[r] = -1;
            for (int i = 0; i < nc; i++) {
                rid[r][m] = sp.cand[i].second;
                rw[r][m] = nc == 1 ? 1.f : w[i];
                if (rid[r][m] == d[r]) dslot[r] = m;
                m++;
            }
            if (dslot[r] < 0) { rid[r][m] = d[r]; dslot[r] = m; m++; }   // p(d) = 0
            rn[r] = m;
        }
        DS.qlog(&rid[0][0], lgt, lse, nd, sn);
        for (int r = 0; r < nd; r++)                     // q of every candidate of every row
            for (int i = 0; i < rn[r]; i++) {
                double x = lgt[r * DS_QID + i];
                if (cap > 0.f) x = (double) cap * tanh(x / cap);
                qall[r][i] = exp(x * invTq - lse[r]);
            }
        if (dprob) for (int r = 0; r < nd; r++) dprob[r] = (float) qall[r][dslot[r]];
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        int na = 0;
        for (int r = 0; r < nd; r++) {
            const qz_spec_out o = qz_spec_row(rid[r], rw[r], rn[r], d[r], qall[r][dslot[r]], qall[r],
                                              u01(sp.rng), u01(sp.rng));
            if (!o.accepted) { out[na] = o.id; return na; }   // residual: the round ends
            out[na] = d[r];
            if (++na == nd) { out[nd] = sp.sample_row(nd); return nd; }
        }
        return na;
    }
    int y_prev = -1;      // this request's previous yield snapshot's pos
    void clear_abort() override { abort_flag = false; }
    void sync2() {
        for (int c = 0; c < QZ_NC; c++) { ICHECK(hipSetDevice(qz_dev_of(c))); ICHECK(hipStreamSynchronize(E.C[c].st)); }
        ICHECK(hipSetDevice(qz_dev_of(0)));
    }

    // ---- the sequence store (as qwen35_model.cpp's) ----
    void store_init() {
        static_assert(NSWB == 80, "40 SWA slots (8 full of 48)");
        // a page is 22 subpages, one per buffer ([buffer][page] in the pool and in host blocks)
        const size_t sb = (size_t) 64 * KVL * sizeof(__half);
        qz_seq_store::hooks sh;
        sh.kv_page_bytes = [sb](int) { return INK_KV_SUB * sb; };
        sh.kv_buffers = [](int) { return INK_KV_SUB; };
        sh.kv_copy = [this, sb](int i, const int * phys, int np, void * host, int dir, hipStream_t stm) {
            ICHECK(hipSetDevice(qz_dev_of(i)));
            const size_t bb = (size_t) E.C[i].pool_pages * sb;   // one buffer
            for (int j = 0; j < np;) {               // a run of consecutive physical pages per copy
                const int ph = phys[j];
                int n = 1;
                while (j + n < np && phys[j + n] == ph + n) n++;
                for (int b = 0; b < INK_KV_SUB; b++) {
                    char * dev = (char *) E.C[i].pool + b * bb + (size_t) ph * sb;
                    char * ho = (char *) host + ((size_t) b * np + j) * sb;
                    if (dir == qz_seq_store::D2H) ICHECK(hipMemcpyAsync(ho, dev, (size_t) n * sb, hipMemcpyDeviceToHost, stm));
                    else                          ICHECK(hipMemcpyAsync(dev, ho, (size_t) n * sb, hipMemcpyHostToDevice, stm));
                }
                j += n;
            }
        };
        sh.page_dup = [this, sb](int i, int src, int dst, hipStream_t stm) {
            const size_t bb = (size_t) E.C[i].pool_pages * sb;
            for (int b = 0; b < INK_KV_SUB; b++)
                ICHECK(hipMemcpyAsync((char *) E.C[i].pool + b * bb + (size_t) dst * sb,
                                      (char *) E.C[i].pool + b * bb + (size_t) src * sb, sb, hipMemcpyDeviceToDevice, stm));
        };
        sh.bind = [this](const std::vector<int> & tab) {
            // unmapped pages point at the pool's last page, which nothing holds
            const int trash = E.C[0].pool_pages - 1;
            for (size_t i = 0; i < tab.size(); i++) E.ptab_h[i] = tab[i] >= 0 ? tab[i] : trash;
            for (int i = 0; i < QZ_NC; i++) {
                ICHECK(hipSetDevice(qz_dev_of(i)));
                ICHECK(hipDeviceSynchronize());   // no kernel reads the table while it changes
                ICHECK(hipMemcpy(E.C[i].ptab_d, E.ptab_h.data(), tab.size() * sizeof(int), hipMemcpyHostToDevice));
            }
            ICHECK(hipSetDevice(qz_dev_of(0)));
        };
        sh.blob_bytes = [](int) { return hist_bytes() + win_bytes(); };
        sh.blob_copy = [this](int i, void * host, int dir, hipStream_t stm) {   // the live state at the claim
            const int claim = (int) pc.keys.size() - 1;
            ICHECK(hipSetDevice(qz_dev_of(i)));
            if (dir == qz_seq_store::D2H) ICHECK(hipMemcpyAsync(host, E.C[i].hist, hist_bytes(), hipMemcpyDeviceToHost, stm));
            else                          ICHECK(hipMemcpyAsync(E.C[i].hist, host, hist_bytes(), hipMemcpyHostToDevice, stm));
            win_copy(i, claim, (char *) host + hist_bytes(), dir, stm);
        };
        sh.invalidate_drafter = [](int) {};          // the drafter's context is on the pages
        sh.blob_tail = [this](int i, int pos, void * host, hipStream_t stm) { win_copy(i, pos, (char *) host, qz_seq_store::D2H, stm); };
        hipStream_t ps[QZ_NC];
        for (int i = 0; i < QZ_NC; i++) ps[i] = E.C[i].st;
        if (!seq.init(sh, QZ_NC, ps)) { fprintf(stderr, "inkling2: sequence store off (no host staging or QZ_KV_STORE=0)\n"); return; }
        for (int i = 0; i < QZ_NC; i++) seq.tail_bytes[i] = win_bytes();
        if (qz_env_int("QZ_KV_POOL", 1)) {
            const int n = E.C[0].pool_pages - 1;     // the last page is the unmapped rows' sink
            const int cap = qz_env_int("QZ_KV_POOL_PAGES", n);
            seq.init_pool(std::max(1, std::min(n, cap)), n);
            seq.live_keys = &pc.keys;
        }
    }
    // The resident sequence (pc.keys, the previous request) into the store before this
    // request overwrites its rows from the divergence on. Skipped when the store is off,
    // the resident is empty or carries image rows, or the new prompt keeps its whole history.
    void swap_out(const std::vector<uint64_t> & k) {
        if (!seq.on || pc.keys.empty()) return;
        for (uint64_t x : pc.keys)
            if (x >> 63) return;                    // image rows are not stored
        const int d = qz_seq_store::lcp(pc.keys, k);
        // a yield mid-prefill: the chunks up to its deepest snapshot are the progress its
        // resume starts from, saved even when the next prompt extends every row of it
        const bool pf_yield = res_yielded && !live_ok;
        seq.cur_req = res_req;
        seq.cur_pf = pf_yield;
        seq.min_rows = pf_yield ? 0 : res_yielded ? 1 : 256;
        if (!pf_yield && (int) pc.keys.size() - 1 - d < seq.min_rows) return;
        for (const auto & e : seq.entries)
            if (e.keys == pc.keys) return;          // an identical entry is already stored
        const int hint = res_yielded ? qz_seq_store::HINT_CONT
                       : live_ok ? qz_seq_store::HINT_DONE : qz_seq_store::HINT_ABORT;
        if (live_ok) {
            const int claim = (int) pc.keys.size() - 1;
            if (!ring_valid(claim)) return;
            // the deepest prompt snapshot below the claim, and the shallowest past the
            // divergence at a message end (the siblings' shared head); each needs its window
            const qz_pcache::slot * s2 = nullptr, * s3 = nullptr;
            for (const auto & x : pc.slots)
                if (x.pos >= d + 256 && x.pos < claim && ring_valid(x.pos) && (!s2 || x.pos > s2->pos)) s2 = &x;
            for (const auto & x : pc.slots)
                if (x.pos > d && x.pos < (s2 ? s2->pos : claim) && (int32_t) pc.keys[x.pos] == END_MESSAGE &&
                    ring_valid(x.pos) && (!s3 || x.pos < s3->pos)) s3 = &x;
            seq.save_live(pc.keys, pc.owner, hint, d, s2, &pc.blobs, s3);
            return;
        }
        // an unclean end: the deepest surviving snapshot is the state to keep
        qz_pcache::slot * sn = nullptr;
        for (auto & x : pc.slots)
            if (x.pos >= 0 && ring_valid(x.pos) && (!sn || x.pos > sn->pos)) sn = &x;
        if (!sn) return;
        if (pf_yield) {
            if (sn->pos <= 0) return;
            for (const auto & e : seq.entries)
                if (e.claim == sn->pos && qz_seq_store::lcp(e.keys, pc.keys) >= sn->pos + 1) return;
        }
        seq.save_slot(pc.keys, pc.owner, hint, pf_yield ? std::min(d, sn->pos) : d, *sn, pc.blobs);
    }
    // A store entry whose history (or restore point) is a prefix of this prompt and beats
    // the resident snapshots: its pages become the live table's, its hist goes into a
    // pcache slot at the restore point (pc.prefill's match restores it) and its SWA window
    // back into the rings. True when the swap ran.
    bool swap_in(const std::vector<uint64_t> & k, int P) {
        if (!seq.on || seq.entries.empty()) return false;
        for (uint64_t x : k)
            if (x >> 63) return false;
        qz_pcache::slot * rs = pc.keys.empty() ? nullptr : pc.match(k, P, [&](int s) { return ring_valid(s); });
        const int s_res = rs ? rs->pos : -1;
        qz_seq_store::entry * best = nullptr;
        int bs = 0, bpos = -1, bw = 1;
        for (auto & e : seq.entries) {
            const int L = qz_seq_store::lcp(e.keys, k);
            int pos = -1, w = 1;
            if (L == (int) e.keys.size()) pos = e.claim;
            else if (e.pos2 >= 0 && L >= e.pos2 + 1) { pos = e.pos2; w = 2; }
            else if (e.pos3 >= 0 && L >= e.pos3 + 1) { pos = e.pos3; w = 3; }
            if (pos < 0 || pos > P - 1) continue;
            const int s = qz_seq_store::lcp(e.keys, pc.keys);
            if (e.vpg.empty() && (s >> 6) < e.pg0) continue;
            if (pos - s_res < (e.vpg.empty() ? 256 : 1)) continue;
            if (!best || pos > bpos) { best = &e; bs = s; bpos = pos; bw = w; }
        }
        if (!best) return false;
        const auto t0 = std::chrono::steady_clock::now();
        size_t bytes = 0;
        const bool vram = !best->vpg.empty();
        seq.live_rows = std::min(seq.live_rows, bs);
        if (vram) seq.bind_entry(*best, bpos >> 6);
        else seq.load_pages(*best, bs, &bytes);
        seq.live_rows = bpos + 1;
        pc.keys.assign(best->keys.begin(), best->keys.begin() + bpos + 1);
        pc.forget_past(bs);
        qz_pcache::slot * sn = pc.pick(bpos);
        for (int i = 0; i < QZ_NC; i++) {
            char * b = (char *) (bw == 3 ? seq.entry_blob3(*best, i) : bw == 2 ? seq.entry_blob2(*best, i) : seq.entry_blob(*best, i));
            memcpy(sn->host[i][0], b, hist_bytes());
            ICHECK(hipSetDevice(qz_dev_of(i)));
            win_copy(i, bpos, b + hist_bytes(), qz_seq_store::H2D, E.C[i].st);
        }
        sync2();                                     // the host block may go with an eviction
        ring_mark(bpos - WIN + 1, bpos - 1);
        sn->pos = bpos;
        sn->owner = best->owner;
        sn->use = ++pc.clock;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        qz_stamp(stderr);
        fprintf(stderr, "kv: %s %06lx rows %d..%d%s %.0f MB %.1f ms (resident match was %d)\n",
                vram ? "bind" : "load", best->owner & 0xffffff, bs, bpos, bw == 3 ? " (shared head)" : bw == 2 ? " (prompt snapshot)" : "",
                (bytes + (hist_bytes() + win_bytes()) * QZ_NC) / 1e6, ms, s_res);
        return true;
    }

    int generate(const int32_t * prompt, int n_prompt, const int * images, int n_images, int max_new,
                 const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                 qz_stats * out, const qz_sampling_c * smp) override {
        using clk = std::chrono::steady_clock;
        qz_stats st{};
        st.n_prompt = n_prompt;
        // the abort flag is cleared by the scheduler when this request turned RUNNING (clear_abort)
        auto fin = [&](int rc) { if (out) *out = st; QZ_XCK(qz_xck_poll(QZ_NC)); return rc; };
        // the argument checks of capi.h, in its order and before anything else is touched
        if (!prompt || n_prompt < 1) { fprintf(stderr, "inkling2: no prompt\n"); st.stop = -1; return fin(-1); }
        if (n_images < 0) { fprintf(stderr, "inkling2: n_images %d < 0\n", n_images); st.stop = -1; return fin(-1); }
        if (n_images > 0 && !images) { fprintf(stderr, "inkling2: %d images, no ids\n", n_images); st.stop = -1; return fin(-1); }
        if (max_new < 0) { fprintf(stderr, "inkling2: max_new %d < 0\n", max_new); st.stop = -1; return fin(-1); }
        qz_sampling ms;
        qz_sampler sam;
        sam.ncard = QZ_NC;
        if (smp) {
            if (!qz_sampling_from_c(smp, ms)) { fprintf(stderr, "inkling2: the sampler chain is not supported\n"); st.stop = -1; return fin(-1); }
            sam.set(&ms);
        }
        if (n_prompt + max_new > max_ctx()) {
            fprintf(stderr, "inkling2: %d + %d tokens exceed the context %d\n", n_prompt, max_new, max_ctx());
            st.stop = -1;
            return fin(-1);
        }
        auto pick = [&]() {
            if (!sam.smp) return E.greedy();
            for (int c = 0; c < QZ_NC; c++) sam.tk[c] = E.tkh[c];
            return sam.sample_row(0);
        };
        // Speculative sampling of the drafts (core/spec_accept.h): with a sampler above
        // temperature 0 the drafter draws its drafts from q = softmax(logit / T) and each
        // verify row accepts its draft with probability min(1, p/q) or takes the residual.
        // At temperature 0 the row's pick is an argmax, so an exact match is the test.
        const bool dspec = ds_on && sam.smp && sam.smp->temp > 0.f;
        // q's logits go through the target's final softcap, as p's do
        dsamp dsa = { 1.f / ms.temp, ms.seed, 0, nullptr, E.hp.softcap };
        if (dspec) DS.rnd = 0;
        const auto t0 = clk::now();
        EPF.abort = &abort_flag;
        qz_pcache::hooks h;
        h.reset = [&] { E.reset(); ring_reset(); };
        h.restored = [&] { sync2(); };
        bool did_last = false;
        // a yield ends the prefill at a chunk boundary like an abort (the cache keeps the
        // chunks done); image requests never yield
        const std::atomic<int> * yfl = nullptr;
        // a resumed slice computes its last prompt row with the decode step, as the
        // unsliced run computed that row (a verify row or a step, bit-identical), so the
        // slices give the unsliced tokens
        // (only when the earlier slices emitted tokens: a yield mid-prefill resumes as the
        // unsliced prefill)
        if (req_slice == 0) y_prev = -1;
        const bool resume = req_slice > 0 && req_emitted > 0;
        // the rows this request writes go on pages private to the live table: the prompt
        // and a first stretch of the decode up front, the rest as the decode reaches it
        seq.live_rows = (int) pc.keys.size();
        const int wmax = std::min(n_prompt + max_new + VR, E.ctx) - 1;
        int wend = std::min(n_prompt + 1024, wmax);
        bool mapped = false;
        auto map_rows = [&](int a) {
            if (mapped || !seq.npg) { mapped = true; return true; }
            seq.live_rows = a;
            if (!seq.ensure(a, wend)) return false;
            seq.commit();
            mapped = true;
            return true;
        };
        h.chunk = [&](int a, int b, int mid) {
            if (yfl && yfl->load()) return -1;
            if (!map_rows(a)) return -1;
            if (!resume && b == n_prompt - 1 && n_prompt - a <= PF_M) {
                ring_mark(a, n_prompt - 1);
                did_last = true;
                return EPF.prefill(prompt, a, n_prompt, true, mid, b - a) ? 0 : -1;
            }
            ring_mark(a, b - 1);
            return EPF.prefill(prompt, a, b, false, mid) ? 0 : -1;
        };
        h.sync = [&] { sync2(); };
        h.valid = [&](int s) { return ring_valid(s); };
        h.aborted = [&] { return abort_flag.load() || (yfl && yfl->load()); };   // 0b: an abort or a yield keeps the cache
        std::vector<uint64_t> keys(prompt, prompt + n_prompt);
        std::vector<int> irow;
        if (n_images || std::find(prompt, prompt + n_prompt, IMG_PAD) != prompt + n_prompt) {
            if (!image_rows(prompt, n_prompt, images, n_images, irow, keys)) { st.stop = -1; return fin(-1); }
            EPF.irow = irow.data(); for (int c = 0; c < QZ_NC; c++) EPF.img[c] = img_dev[c];
        }
        struct unset { ink2_pf & f; ~unset() { f.irow = nullptr; } } un{EPF};
        if (irow.empty()) yfl = &yield_flag;
        // 0c: the owner of this request's snapshots, the server's session id or the
        // prompt through the end of the second message
        // the resident sequence into the store before its rows are overwritten, then the
        // deepest stored history back if it beats the resident snapshots
        swap_out(keys);
        live_ok = false;
        res_yielded = false;
        res_req = req_id;
        pc.owner = owner_req.empty() ? qz_pcache::owner_of(keys, END_MESSAGE)
                                     : qz_pcache::owner_hash(owner_req.data(), owner_req.size());
        swap_in(keys, n_prompt);
        const int start = pc.prefill(prompt, n_prompt, keys, END_MESSAGE, PF_M, tail, h);
        if (start < 0) {   // an abort or a yield is not a failure: the cache kept what was written
            st.stop = abort_flag ? 2 : yfl && yfl->load() ? 5 : -1;
            res_yielded = st.stop == 5;
            return fin(st.stop == 2 || st.stop == 5 ? 0 : -1);
        }
        if (!map_rows(n_prompt - 1)) {   // the whole prompt was cached: the last row and the decode
            pc.drop();
            st.stop = -1;
            return fin(-1);
        }
        st.n_cached = start;
        if (ms_cap >= 0) {   // a batch member: its state through row P - 2 into the batch slot
            if (!resume) { st.stop = -1; return fin(-1); }   // batchable requests continue a decode
            take_slot(ms_cap + 1, prompt, n_prompt);
            st.prefill_cycles = n_prompt - start;
            return fin(0);
        }
        ring_mark(n_prompt - 1, n_prompt - 1);
        if (did_last) {
            // Restore the full prompt's conv history after pc.prefill() queued its P - 1 snapshot.
            for (int c = 0; c < QZ_NC; c++) {
                ICHECK(hipSetDevice(qz_dev_of(c)));
                ICHECK(hipMemcpyAsync(E.C[c].hist, ehist[c], pc.blobs[0].bytes, hipMemcpyDeviceToDevice, E.C[c].st));
            }
        } else if (resume) {
            E.step(prompt[n_prompt - 1], n_prompt - 1, true);   // the step writes the conv history itself
            if (ds_on) DS.fill(DS.tap, 4 * D, n_prompt - 1, 1);
        } else {
            // The last row and its logits go through the same batched path when it did not fit the final chunk.
            if (!EPF.prefill(prompt, n_prompt - 1, n_prompt, true)) {
                if (!abort_flag) pc.drop();   // 0b: an abort keeps the cache
                st.stop = abort_flag ? 2 : -1;
                return fin(st.stop == 2 ? 0 : -1);
            }
        }
        st.prefill_cycles = n_prompt - start;
        const auto t1 = clk::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        int pos = n_prompt;
        const bool dsr = ds_on;
        int dr[DS_BS - 1];
        const long r0 = DS.rounds, a0 = DS.accepted;
        // the emitted tokens (the decode-end snapshot's keys, 0a), the stop id that cut
        // the emit, and the round whose rows are computed but not in the conv history
        std::vector<int32_t> gen;
        int32_t stop_tok = 0;
        int pend_pos = 0;
        bool pend = false;
        // One token. Returns 0 to go on, 1 to end here (the token was emitted).
        auto emit = [&](int32_t t) {
            for (int k = 0; k < n_stop; k++) if (stop[k] == t) { st.stop = 1; stop_tok = t; return 1; }
            if (cb && !cb(user, &t, 1)) { st.n_gen++; gen.push_back(t); st.stop = 3; return 1; }
            st.n_gen++;
            gen.push_back(t);
            if (st.n_gen >= max_new) return 1;
            if (abort_flag) { st.stop = 2; return 1; }
            return 0;
        };
        // DSpark rounds. The anchor anc at pos is verify row 0, the drafter's 7 greedy
        // drafts are rows 1 .. 7. Each row's pick is the target's own, greedy or one draw
        // from the row with the request's sampler as a plain step would sample, so the
        // output matches plain decode. If the n leading drafts are their rows' picks, rows
        // 0 .. n commit, dr[0 .. n-1] are emitted, and the row-n pick g[n] at pos + n + 1
        // becomes the next anchor (emitted at the top of the next round). Without the
        // drafter, or when the 8 rows do not fit, decode is one step per token.
        bool anchor = false;
        int32_t anc = 0;
        // Drafter switch, off with QZ_NO_SWITCH=1. The rounds' rate over the last sw_win
        // (QZ_SW_WIN) tokens is compared with the plain step's rate. Below SW_MARGIN
        // (QZ_SW_MARGIN) of it, decode runs SW_PROBE (QZ_SW_PROBE) plain steps, then tries
        // the rounds again; the probe doubles on a relapse within 4 windows, up to SW_CAP.
        // The plain step is timed by SW_MEAS steps when no timing is within SW_REMEAS
        // positions; the timing is kept across requests. Both paths give the same tokens,
        // and the plain path fills the drafter's context.
        static const bool sw_on = !qz_env_on("QZ_NO_SWITCH");
        static const int sw_win = qz_env_int("QZ_SW_WIN", 24);
        static const int SW_PROBE = qz_env_int("QZ_SW_PROBE", 64);
        static const double SW_MARGIN = qz_env_f("QZ_SW_MARGIN", 0.82);
        static qz_depth_cache step_cache{0.0, -(1 << 30), 2048}; // plain step time (EMA) at pos
        constexpr int SW_MEAS = 6, SW_REMEAS = 2048, SW_CAP = 2048;
        bool spec = true, meas = false;
        int plain_left = 0, ntok_plain = 0;
        qz_probe prb;
        prb.reset(SW_PROBE, SW_CAP, 4);
        double meas_buf[SW_MEAS] = {};
        int meas_n = 0;
        // Adaptive verify width. A round of n rows (the anchor and n - 1 drafts) emits
        // E(n) = (1 - a^n) / (1 - a) tokens for a per-draft acceptance a, in the round time
        // t(n), so the policy takes the n with the best E(n) / t(n). a is the accepted share
        // of the last 32 rounds' tested drafts (a rejection is one more test, the drafts
        // after it are untested), clamped to [0.05, 0.98]. t(n) is a per-n EMA of the round's
        // wall time, seeded from the measured piecewise ratio table RT_SEED (matching the
        // T=2 / T=4 / T=8 verify kernel tiers) until n has samples; the table is kept across
        // requests and reset when pos moves more than SW_REMEAS. Every 64th round probes an
        // adjacent verify tier to refresh its estimate. QZ_DS_ROWS=2..8 fixes n (read per call).
        const int rows_fixed = qz_env_int("QZ_DS_ROWS", 0);
        // the verify runs one chain group of CG blocks per row in a grid of ncu blocks, so a
        // card with fewer than VR * CG blocks (a virtual card: 30) caps the rows
        const int rows_cap = ink2_ctx::rows_cap();
        static constexpr double RT_SEED[VR + 1] = { 0.0, 0.0, 0.51, 0.61, 0.66, 0.84, 0.90, 0.95, 1.00 };
        static double rt_ms[VR + 1] = {0};               // per n round time (ms), across requests
        static int rt_n[VR + 1] = {0};                   // its samples
        static int rt_pos = -(1 << 30);                  // position of the current rt_ms table
        if (std::abs(pos - rt_pos) > SW_REMEAS) {
            for (int n = 0; n <= VR; n++) { rt_ms[n] = 0.0; rt_n[n] = 0; }
            rt_pos = pos;
        }
        int rq_a[32], rq_t[32];                          // the last rounds' accepted / tested drafts
        int rq_len = 0, rq_h = 0, rq_sa = 0, rq_st = 0;
        int last_nr = 4, nr_hist[VR + 1] = {0};
        double last_ms = 0.0;
        long nround = 0, probe_at = 64;
        auto a_est = [&]() -> double {
            if (rq_st <= 0) return 0.6;                  // nothing tested yet
            const double a = (double) rq_sa / (double) rq_st;
            return a < 0.05 ? 0.05 : a > 0.98 ? 0.98 : a;
        };
        auto t_est = [&](int n) -> double {
            if (rt_n[n]) return rt_ms[n];
            double t8 = 0.0;
            if (rt_n[last_nr]) t8 = rt_ms[last_nr] / RT_SEED[last_nr];
            else if (rt_n[4])  t8 = rt_ms[4] / RT_SEED[4];
            else if (rt_n[VR]) t8 = rt_ms[VR];
            else               t8 = last_ms / RT_SEED[last_nr];
            return t8 * RT_SEED[n];
        };
        float prev_S[DS_BS - 1] = {};
        bool has_prev_S = false;
        auto pick_rows = [&]() -> int {
            if (rows_fixed >= 2) return rows_fixed > VR ? VR : rows_fixed;
            if (last_ms <= 0.0 && !rt_n[4] && !rt_n[VR]) return 4; // first round: measure T=4 tier
            const double a = a_est(), d = 1.0 - a;
            int bn = 2;
            double bv = -1.0;
            if (has_prev_S) {
                double e = 1.0;
                for (int n = 2; n <= VR; n++) {
                    e += prev_S[n - 2];
                    const double v = e / t_est(n);
                    if (v > bv) { bv = v; bn = n; }
                }
            } else {
                for (int n = 2; n <= VR; n++) {
                    const double v = (1.0 - std::pow(a, n)) / d / t_est(n);
                    if (v > bv) { bv = v; bn = n; }
                }
            }
            if (nround >= probe_at) {
                if (bn == 2) return 4;
                if (bn <= 4) return a >= 0.70 ? VR : 2;
                return bn < VR ? VR : 4;
            }
            return bn;
        };
        auto note_round = [&](int nr, int acc, int tst, double ms) {
            if (rt_n[nr] == 0)      rt_ms[nr] = ms;
            else if (rt_n[nr] == 1) rt_ms[nr] = ms;      // drop any cold first-round spike
            else                    rt_ms[nr] = 0.75 * rt_ms[nr] + 0.25 * std::min(ms, 1.5 * rt_ms[nr]);
            rt_n[nr]++;
            rt_pos = pos;
            last_ms = ms; last_nr = nr;
            nr_hist[nr]++;
            if (rq_len == 32) { rq_sa -= rq_a[rq_h]; rq_st -= rq_t[rq_h]; } else rq_len++;
            rq_a[rq_h] = acc; rq_t[rq_h] = tst; rq_sa += acc; rq_st += tst;
            rq_h = (rq_h + 1) & 31;
            if (nround++ >= probe_at) probe_at = nround + 64;
        };
        qz_rate_win win;
        int last_kind = 0, last_n = 0;                          // previous iter: 1 plain, 2 round, 3 meas plain
        const bool sw_log = qz_sw_log_on();
        int seg_pos0 = pos, seg_t = 0, seg_r = 0;
        const char * seg_name = "dspark";
        auto seg_t0 = clk::now();
        auto log_seg = [&](const char * reason) {
            if (sw_log && dsr && sw_on && seg_t > 0) {
                const double seg_ms = std::chrono::duration<double, std::milli>(clk::now() - seg_t0).count();
                qz_sw_seg_log(seg_name, seg_pos0, seg_t, seg_r, seg_ms, reason);
            }
            seg_pos0 = pos; seg_t = 0; seg_r = 0; seg_t0 = clk::now();
        };
        if (qz_rlog_on()) qz_rlog_req("inkling2", dsr ? (sw_on ? "switch" : "dspark") : "plain", prompt, n_prompt);
        auto tlast = clk::now();
        while (st.n_gen < max_new) {
            if (sw_on && dsr && last_kind) {                    // the previous iteration's wall time
                const double ms = std::chrono::duration<double, std::milli>(clk::now() - tlast).count();
                if (last_kind == 3) {
                    if (meas_n < SW_MEAS) meas_buf[meas_n++] = ms;
                    if (meas_n == SW_MEAS) {
                        std::sort(meas_buf + 1, meas_buf + SW_MEAS);
                        step_cache.set(meas_buf[1 + (SW_MEAS - 1) / 2], pos);
                        meas_n = 0;
                    }
                } else if (last_kind == 1) {
                    step_cache.update_ema(ms, 0.2, pos, 1.5);
                } else {
                    win.add(last_n, ms, sw_win);
                    if (win.seg >= sw_win) {
                        const bool slow = step_cache.val > 0 && win.tps() < SW_MARGIN * 1000.0 / step_cache.val;
                        if (slow) {
                            log_seg("rate");
                            seg_name = "plain";
                            plain_left = prb.next(win.seg, sw_win);
                            spec = false; meas = false; prb.nsw++;
                        }
                    }
                }
            }
            if (sw_on && dsr && spec && step_cache.stale(pos) && pos + VR <= E.ctx) {
                log_seg("meas");
                seg_name = "meas";
                spec = false; meas = true; plain_left = SW_MEAS; meas_n = 0; // time the plain step here
            }
            tlast = clk::now();
            last_kind = 0;
            if (!anchor) anc = pick();
            anchor = false;
            if (emit(anc)) break;
            // a yield ends here like max_new: the anchor is emitted and its row is the
            // continuation's last prompt row, computed again by the resume's step
            if (yfl && yfl->load()) { st.stop = 5; break; }
            if (mk.on && mk.req < 0 && dsr && spec && !pend && st.n_gen >= 8) {   // QZ_INK_MSCHK: take
                const int sink = E.C[0].pool_pages - 1;
                std::vector<int> & t = E.spt_h[1];
                t.assign(INK_PTAB_MAX, sink);
                for (size_t lp = 0; lp < seq.tab.size() && lp < (size_t) INK_PTAB_MAX; lp++) {
                    const int ph = seq.npg ? seq.tab[lp] : (int) lp;
                    if (ph < 0 || (int) lp > (pos >> 6)) continue;
                    t[lp] = ph;
                    if (seq.npg) { seq.ref[ph]++; mk.pg.push_back(ph); }
                }
                E.set_slot_table(1);
                E.slot_copy_live(1, pos);
                mk.req = req_id; mk.bpos = pos; mk.banc = anc; mk.g0 = (int) gen.size(); mk.bi = 0;
                qz_stamp(stderr);
                fprintf(stderr, "mschk: slot 1 takes request %d at pos %d (anchor %d)\n", req_id, pos, anc);
            }
            const bool mk_run = mk.active && mk.req != req_id && mk.bi < (int) mk.bref.size();
            const int nr = std::min(std::min(pick_rows(), rows_cap), mk_run && !mk.wide ? VR - 2 : VR), nd = nr - 1;
            if (seq.npg && pos + VR + 64 > wend && wend < wmax) {   // the next stretch of pages
                const int to = std::min(wend + 2048, wmax);
                if (!seq.ensure(wend + 1, to)) { st.stop = -1; break; }
                seq.commit();
                wend = to;
            }
            if (!dsr || pos + nr > E.ctx || !spec) {
                const auto ts0 = clk::now();
                ring_mark(pos, pos);
                E.step(anc, pos++, true);   // the step writes the conv history itself
                pend = false;
                if (ds_on) DS.fill(DS.tap, 4 * D, pos - 1, 1);
                if (qz_rlog_on()) {
                    const double dt_ms = std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
                    qz_rlog_round(pos - 1, dsr && meas ? "meas" : "plain", 1, 1, dt_ms, &anc, 1);
                }
                seg_t++; seg_r++;
                st.decode_cycles++; st.decode_tok++;
                if (dsr && !spec) {
                    last_kind = meas ? 3 : 1; ntok_plain++;
                    if (--plain_left <= 0) {                    // back to the rounds; a timing keeps the window
                        log_seg(meas ? "meas" : "probe");
                        seg_name = "dspark";
                        if (!meas) { win.reset(); prb.nsw++; }
                        spec = true; meas = false;
                    }
                }
                continue;
            }
            const auto tr0 = clk::now();
            dsa.rnd = DS.rnd++;
            DS.draft(anc, pos, dr, dspec ? &dsa : nullptr, nd);
            int toks[VR];
            toks[0] = anc;
            for (int r = 0; r < nd; r++) toks[r + 1] = dr[r];
            std::vector<float2> mk_tk[QZ_NC];
            if (mk_run) {
                const int lp = (mk.bpos + 1) >> 6;
                if (E.spt_h[1][lp] == E.C[0].pool_pages - 1 && seq.npg) {   // slot 1's next page
                    const int ph = seq.page_fresh();
                    if (ph >= 0) { E.spt_h[1][lp] = ph; mk.pg.push_back(ph); E.set_slot_table(1); }
                }
                const int bt[8] = {mk.banc, 0, 0, 0, 0, 0, 0, 0};
                const ink2_engine::vstream S[2] = {{0, pos, nr, toks}, {1, mk.bpos, mk.wide ? 8 : 2, bt}};
                if (mk.wide) EW.verify_ms_wide(S, 2);
                else E.verify_ms(S, 2);
                const size_t rb = (size_t) QZ_TOPK_NB * QZ_TOPK;
                for (int c = 0; c < QZ_NC; c++) mk_tk[c].assign(E.vtkp[c], E.vtkp[c] + (size_t) nr * rb);
                const int gb = E.greedy_row(nr);
                E.commit_s(1, nr, 1);
                if (gb != mk.bref[mk.bi]) {
                    if (mk.b_bad++ < 4) fprintf(stderr, "mschk: slot 1 pos %d picks %d, its solo run %d\n", mk.bpos + 1, gb, mk.bref[mk.bi]);
                }
                mk.banc = mk.bref[mk.bi]; mk.bi++; mk.bpos++;
            }
            E.verify(toks, pos, nr);
            if (mk_run && mk.wide) {
                const size_t rb = (size_t) QZ_TOPK_NB * QZ_TOPK;
                for (int r = 0; r < nr; r++) {
                    std::unordered_map<int, float> w, o;   // id -> logit: wide, solo
                    int wa = -1, oa = -1; float wv = -INFINITY, ov = -INFINITY;
                    for (int c = 0; c < QZ_NC; c++)
                        for (size_t i = 0; i < rb; i++) {
                            const float2 a = mk_tk[c][(size_t) r * rb + i], b = E.vtkp[c][(size_t) r * rb + i];
                            int ia, ib; memcpy(&ia, &a.y, 4); memcpy(&ib, &b.y, 4);
                            if (ia >= 0) { w[ia] = a.x; if (a.x > wv || (a.x == wv && ia < wa)) { wv = a.x; wa = ia; } }
                            if (ib >= 0) { o[ib] = b.x; if (b.x > ov || (b.x == ov && ib < oa)) { ov = b.x; oa = ib; } }
                        }
                    double d = 0.0;
                    for (auto & kv : o) { auto it = w.find(kv.first); if (it != w.end()) d = std::max(d, (double) std::fabs(it->second - kv.second)); }
                    mk.dmax = std::max(mk.dmax, d); mk.dsum += d; mk.nrow++;
                    mk.hist[d < 1e-5 ? 0 : d < 1e-4 ? 1 : d < 1e-3 ? 2 : d < 1e-2 ? 3 : d < 1e-1 ? 4 : 5]++;
                    if (wa != oa) {
                        auto it = o.find(wa);
                        const double m = it == o.end() ? INFINITY : (double) ov - it->second;
                        mk.flips++; mk.fmax = std::max(mk.fmax, m);
                        const bool clear = m > 2.0 * d + 1e-6;
                        mk.clear += clear;
                        if (clear || mk.flips <= 4)
                            fprintf(stderr, "mschk: pos %d row %d: wide picks %d, solo %d, solo margin %.3g, row difference %.3g%s\n",
                                    pos + r, r, wa, oa, m, d, clear ? "  CLEAR FLIP" : "");
                    }
                }
                mk.rounds++;
            } else if (mk_run) {
                const size_t rb = (size_t) QZ_TOPK_NB * QZ_TOPK;
                bool same = true;
                // a top-K block's entries come in atomic order: compare each block sorted by id
                auto canon = [&](std::vector<float2> & v) {
                    for (size_t o = 0; o < v.size(); o += QZ_TOPK)
                        std::sort(v.begin() + o, v.begin() + o + QZ_TOPK, [](const float2 & x, const float2 & y) {
                            int a, b; memcpy(&a, &x.y, 4); memcpy(&b, &y.y, 4); return a < b; });
                };
                for (int c = 0; c < QZ_NC; c++) {
                    std::vector<float2> s2(E.vtkp[c], E.vtkp[c] + (size_t) nr * rb);
                    mk_tk[c].resize((size_t) nr * rb);
                    canon(mk_tk[c]); canon(s2);
                    same = same && !memcmp(mk_tk[c].data(), s2.data(), s2.size() * sizeof(float2));
                    if (!same) break;
                }
                if (!same && mk.a_bad++ < 4) fprintf(stderr, "mschk: pos %d (%d rows): batched rows differ from solo\n", pos, nr);
                mk.rounds++;
            }
            int g[VR], n = 0;
            // Without a sampler, or at temperature 0, the row's pick is an argmax, so the
            // drafts match it exactly or not at all.
            if (!sam.smp || ms.temp <= 0.f) {
                for (int r = 0; r < nr; r++) g[r] = E.greedy_row(r);
                while (n < nd && dr[n] == g[n]) n++;
            } else {                                  // sampled: speculative sampling
                const size_t rb = (size_t) QZ_TOPK_NB * QZ_TOPK;
                for (int c = 0; c < QZ_NC; c++) sam.tk[c].assign(E.vtkp[c], E.vtkp[c] + (size_t) nr * rb);
                n = spec_pick(sam, dr, nd, dsa.invTq, dsa.cap, nullptr, g, DS.dprob);
            }
            note_round(nr, n, n + (n < nd ? 1 : 0), std::chrono::duration<double, std::milli>(clk::now() - tr0).count());
            qz_survivals(DS.dprob, nd, QZ_INK_CAL_A, QZ_INK_CAL_B, prev_S);
            const float h_tail = (float) a_est();
            for (int k = nd; k < DS_BS - 1; k++) prev_S[k] = prev_S[k - 1] * h_tail;
            has_prev_S = true;
            DS.rounds++;
            DS.accepted += n;
            ring_mark(pos, pos + nr - 1);             // the SWA ring rows the verify wrote
            st.decode_cycles++; st.decode_tok += n + 1;
            st.dspine = 1;
            bool end = false;
            for (int i = 0; i < n && !end; i++) end = emit(dr[i]) != 0;
            if (end) {   // the round's rows reach the conv history only through E.commit
                pend = true;
                pend_pos = pos;
                break;
            }
            E.commit(n + 1);
            DS.fill(E.vtap, 4 * D, pos, n + 1);
            pend = false;
            if (qz_rlog_on()) {
                int32_t rtoks[DS_BS];
                rtoks[0] = anc;
                for (int i = 0; i < n; i++) rtoks[i + 1] = dr[i];
                const double rnd_ms = std::chrono::duration<double, std::milli>(clk::now() - tr0).count();
                qz_rlog_round(pos, "dspark", nr, n + 1, rnd_ms, rtoks, n + 1, DS.dprob, nd);
            }
            seg_t += n + 1; seg_r++;
            pos += n + 1;
            anc = g[n];
            anchor = true;
            last_kind = 2; last_n = n + 1;
        }
        log_seg(st.stop == 2 ? "abort" : "end");
        if (mk.on && mk.req == req_id && !mk.active) {   // QZ_INK_MSCHK: slot 1's continuation
            mk.bref.assign(gen.begin() + std::min(mk.g0, (int) gen.size()), gen.end());
            mk.active = true;
        } else if (mk.on && mk.active && mk.rounds) {
            qz_stamp(stderr);
            if (mk.wide) {
                fprintf(stderr, "mschk: request %d: %d wide rounds, %ld rows: logit difference max %.3g mean %.3g "
                        "(rows <1e-5 %ld, <1e-4 %ld, <1e-3 %ld, <1e-2 %ld, <0.1 %ld, more %ld); top-1 flips %ld "
                        "(largest margin %.3g, clear %ld); slot 1 %d / %d picks off its solo run\n",
                        req_id, mk.rounds, mk.nrow, mk.dmax, mk.nrow ? mk.dsum / mk.nrow : 0.0, mk.hist[0], mk.hist[1],
                        mk.hist[2], mk.hist[3], mk.hist[4], mk.hist[5], mk.flips, mk.fmax, mk.clear, mk.b_bad, mk.bi);
                mk.dmax = mk.dsum = mk.fmax = 0.0; mk.nrow = mk.flips = mk.clear = 0;
                for (long & h : mk.hist) h = 0;
            } else
                fprintf(stderr, "mschk: request %d: %d rounds, %d with batched rows != solo; slot 1 %d / %d picks off its solo run\n",
                        req_id, mk.rounds, mk.a_bad, mk.b_bad, mk.bi);
            mk.rounds = mk.a_bad = 0;
        }
        // 0e + 0a: the commit_tail. A round's rows reach the conv history lazily, so
        // flush the pending ones, then take the snapshot at the last row the request
        // can speak for, with keys extended by the emitted tokens (+ the stop id that
        // cut the emit: the next turn's template echoes it). The drafter's context
        // rows follow the same commit. The next turn's prefill then recomputes at
        // most one row of the output.
        if ((st.stop == 0 || st.stop == 1 || st.stop == 5) && (!gen.empty() || stop_tok)) {
            // a yield's snapshot supersedes this request's previous one, so the slices of
            // one request do not evict other sessions' snapshots
            if (st.stop == 5) {
                if (y_prev >= 0) pc.forget_owned(y_prev, pc.owner);
                y_prev = n_prompt + (int) gen.size() - 1;
            }
            const int s = n_prompt + (int) gen.size() - (st.stop == 1 ? 0 : 1);
            if (pend && s > pend_pos) {
                E.commit(s - pend_pos);
                if (ds_on) DS.fill(E.vtap, 4 * D, pend_pos, s - pend_pos);
            }
            for (int32_t t : gen) pc.keys.push_back((uint64_t) (uint32_t) t);
            if (st.stop == 1) pc.keys.push_back((uint64_t) (uint32_t) stop_tok);
            pc.take(s);
            live_ok = true;
            res_yielded = st.stop == 5;
        }
        if (dsr && DS.rounds > r0) {
            char b[160];                              // the rounds per width, as n<width>=<rounds>
            int o = 0;
            for (int n = 2; n <= VR; n++)
                if (nr_hist[n]) o += snprintf(b + o, sizeof(b) - (size_t) o, " n%d=%d", n, nr_hist[n]);
            fprintf(stderr, "dspark: %ld rounds, %.2f tok/rnd (%.2f drafts accepted of %d) rows%s\n", DS.rounds - r0,
                    (double) (DS.accepted - a0 + DS.rounds - r0) / (DS.rounds - r0), (double) (DS.accepted - a0) / (DS.rounds - r0), DS_BS - 1, b);
        }
        if (dsr && sw_on && ntok_plain)
            fprintf(stderr, "switch: %d, %d tokens plain (%.2f ms/step)\n", prb.nsw, ntok_plain, step_cache.val);
        st.decode_ms = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
        if (qz_rlog_on()) qz_rlog_end(st.n_gen, st.decode_ms, st.stop);
        return fin(0);
    }
};

static qz_ctx * create(const char * path, const qz_create_opts & o) {
    qz_gguf g;
    if (!g.open(path)) { fprintf(stderr, "inkling2: cannot open %s\n", path); return nullptr; }
    hparams hp;
    if (!parse(g, hp) || !check_tensors(g)) { fprintf(stderr, "inkling2: %s is not a supported Inkling-2-Mini GGUF\n", path); return nullptr; }
    const int ctx = std::min(o.max_ctx > 0 ? o.max_ctx : 32768, 262144);
    // Check memory and the peer link both ways before the weights.
    if (ink2_vram_check(g, ctx, qz_env_str("QZ_DRAFTER")) || qz_link_check()) return nullptr;
    ink2_ctx * c = new ink2_ctx();
    c->name = g.str("general.name");
    c->E.hp = hp;
    c->EPF.E = &c->E;
    c->E.ctx = ctx;
    qz_mem_baseline(QZ_NC);
    if (qz_ncard != QZ_NC) { fprintf(stderr, "inkling2: built for %d cards, QZ_TP=%d\n", QZ_NC, qz_ncard); delete c; return nullptr; }
    if (!qz_peer_enable()) { delete c; return nullptr; }
    for (int i = 0; i < QZ_NC; i++) {
        ink2_card & K = c->E.C[i];
        {
            qz_mem_scope mem("weights");
            K.ld.slice = ink2_tp_slice;
            if (!K.ld.load(path, g, qz_dev_of(i), i)) { fprintf(stderr, "inkling2: card %d load failed\n", i); delete c; return nullptr; }
        }
        fprintf(stderr, "inkling2: card %d weights %.2f GB in %.1f s, %.2f GB free\n", i, K.ld.need_bytes / 1e9, K.ld.load_seconds, K.ld.free_after / 1e9);
        ICHECK(hipSetDevice(qz_dev_of(i)));
        ICHECK(qz_card_stream(i, &K.st));
        c->E.bind(i);
        if (!c->E.alloc(i) || !c->EPF.alloc(i)) { delete c; return nullptr; }
    }
    {   // prefix-cache snapshots: 16 slots of the conv history in pinned host memory
        qz_mem_scope mem("snapshot staging");
        qz_blob hb;
        hb.bytes = (size_t) NAPP * 3 * CHL * 4;
        for (int i = 0; i < QZ_NC; i++) {
            ICHECK(hipSetDevice(qz_dev_of(i)));
            ICHECK(qz_dmalloc((void **) &c->shist[i], hb.bytes));
            ICHECK(qz_dmalloc((void **) &c->ehist[i], hb.bytes));
            hb.live[i] = c->E.C[i].hist; hb.stage[i] = c->shist[i];
            c->EPF.shist[i] = c->shist[i];
            c->EPF.ehist[i] = c->ehist[i];
        }
        hipStream_t ps[QZ_NC];
        for (int i = 0; i < QZ_NC; i++) ps[i] = c->E.C[i].st;
        c->pc.init({ hb }, 16, ps, QZ_NC);
    }
    if (const char * dp = qz_env_str("QZ_DRAFTER")) {   // QZ_DRAFTER from the server, a DSpark GGUF
        c->DS.E = &c->E;
        if (!c->DS.load(dp, c->E.ctx)) { delete c; return nullptr; }
        ICHECK(hipSetDevice(qz_dev_of(0)));
        ICHECK(qz_dmalloc((void **) &c->EPF.dtaps, (size_t) PF_M * 4 * D * 4, "dspark"));
        c->EPF.on_chunk = [c](int p0, int m) { c->DS.fill(c->EPF.dtaps, 4 * D, p0, m); };
        c->ds_on = true;
        c->DSB.init(&c->DS, &c->EPF);
        fprintf(stderr, "inkling2: DSpark drafter %s\n", dp);
    }
    c->EW.init(&c->E, &c->EPF);
    c->store_init();
    if (qz_env_int("QZ_INK_MSCHK", 0)) { c->mk.on = c->E.alloc_slots(1); c->mk.wide = qz_env_int("QZ_INK_MSCHK", 0) == 2; }
    else if (c->seq.npg) {   // batch slots (QZ_INK_SLOTS, 0 = no batching)
        const int ns = std::min(qz_env_int("QZ_INK_SLOTS", 8), INK_SLOTS);
        if (ns >= 2) {
            int k = 0;
            while (k < ns && c->E.alloc_slots(k + 1)) k++;
            fprintf(stderr, "inkling2: %d batch slots\n", k);
        }
    }
    ICHECK(hipSetDevice(qz_dev_of(0)));
    qz_mem_report(stderr, QZ_NC);
    return c;
}

#include "ink2_batch.h"

}   // namespace ink2

qz_ctx * qz_inkling2_create(const char * path, const qz_create_opts & o) { return ink2::create(path, o); }
