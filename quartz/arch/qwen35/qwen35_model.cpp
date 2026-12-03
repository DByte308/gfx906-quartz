// qwen35: the C API model (q35_ctx) over the engine, prefill, DSpine and vision.
#include "qwen35_prelude.h"
#include "core/round_log.h"
#include "core/switch.h"
#include "qwen35_triggers.h"

extern "C" void * qz_tok_open(const char * model);
extern "C" int qz_tok_piece(void * m, int32_t tok, char * buf, int len, int special);

namespace q35 {

#include "dspine_block.h"
#include "core/devices.h"
#include "qwen35_engine.h"
#include "qwen35_prefill.h"
// the verify at two widths, MV_T 8 for the bit-exact production rows and 12 for the
// copy-heavy rounds. One TU each, in its own namespace over shared 12-row replay rings.
#undef D
#undef FF
#undef G
#undef CCH
#undef HV
#undef S
#undef AQ
#undef AKV
#undef HQ
#undef HKV
#undef HD
#undef BLKPOS
#include <initializer_list>
#include <type_traits>
#include "qwen35_flash9.h"
#include "mvs_fl9.h"
namespace mv8 {
#define MV_T 8
#define MV_TR 12
#include "dspine_verify.h"
#include "mvs_verify.h"
#undef MV_T
#undef MV_TR
}
namespace mv12 {
#define MV_T 12
#define MV_TR 12
#include "dspine_verify.h"
#include "mvs_verify.h"
#undef MV_T
#undef MV_TR
}
#include "dspine_run.h"
#include "qwen35_preflight.h"

#include <algorithm>
#include <cstring>
#include <deque>

constexpr int32_t QZ_IM_START = 248045;   
constexpr int32_t QZ_IMG_PAD = 248056;
// Qwen3.8-27B Q8_0 on TP2: engine, batched prefill, prefix cache, DSpine and vision
struct q35_ctx : qz_ctx {
    qz_engine eng;
    std::string name;             // GGUF general.name
    qz_prefill pf;
    bool pf_ok = false;
    static constexpr int pf_min = 16;   // prompts shorter than this decode on the cycle's forced rows
    static constexpr int tail = 64;
    qz_pcache pc;                 // blobs: the GDN state dn, the conv state cs
    float * sdn[QZ_NC] = {}, * scs[QZ_NC] = {};   // mid-chunk staging of dn and cs
    int last_cached = 0;
    struct img { uint64_t hash = 0; int id = 0, nx = 0, ny = 0; unsigned long use = 0; std::vector<float> rows; };
    qwen3vl::qz_vision * vis = nullptr;
    std::vector<img> imgs;
    unsigned long img_clock = 0;
    int img_next = 0;
    float * img_dev[QZ_NC] = {};
    size_t img_cap = 0;

    qz_dsrun ds;
    qz_seq_store seq;             // saved sequences swapped to host (kv sessions phase 1)
    bool live_ok = false;         // the live state sits at pc.keys' claim row (commit_tail ran)
    int y_prev = -1;              // this request's previous yield snapshot's pos
    bool res_yielded = false;     // the resident sequence yielded and will resume (always park it)
    int res_req = 0;              // the resident sequence's request id (seq_store entry::req)
    bool plain = false;   // QZ_PLAIN: decode plain autoregressive (no MTP, no DSpine)
    // drafter switch, on with DSpine unless QZ_NO_SWITCH: DSpine or MTP, mid-answer
    struct {
        bool on = false;
        // by the trigger table (qwen35_triggers.h): decode on MTP, an open string fires
        // DSpine, its close string fires MTP. DSpine also leaves when its tok/s over the last
        // `win` tokens drops below margin x MTP's (MTP's measured rate, kept across requests).
        int ds_probe = 1024;              // MTP tokens before a blind DSpine probe
        qz_regions rg;
        std::vector<std::string> piece;   // each token's decoded bytes, for the regions
        float margin = 0.95f;
        qz_depth_cache tps[2] = {{0.0, -(1 << 30), 0}, {0.0, -(1 << 30), 0}};   // [0] DSpine, [1] MTP tok/s
        int win = 128, flush = 512;       // window tokens, and MTP feature rows per DSpine ring fill
        int cap = 1024;                   // staged MTP entries per flush
        float * hn[QZ_NC] = {};               // staged entry inputs [cap + 12][QZ_D] per card
        std::vector<int32_t> tok;         // staged entry j: position p0 + j
        int p0 = 0;
        bool last_ds = false;              // the drafter the answer ended on (commit_tail)
    } sw;
    // the batched decode's streams (mvs_batch.h): each taken after its prefill, for the multi-stream verify
    struct mvs_slot { bool on = false; int pos = 0, anchor = 0; std::vector<int> pg;
                      std::vector<int> tab;   // host logical page -> physical (-1 unmapped)
                      int * ptab_d[QZ_NC] = {}; float * dn[QZ_NC] = {}, * cs[QZ_NC] = {}; } mvs[4];
    int mvs_cap = -1;   // >= 0: qz_run stops after the prefill and captures into this slot

    ~q35_ctx() override;
    void info(qz_model_info * out) const override;
    int  max_ctx() const override { return eng.max_ctx(); }
    int  generate(const int32_t * prompt, int n_prompt, const int * images, int n_images,
                  int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                  qz_stats * out, const qz_sampling_c * smp) override;
    void abort() override { eng.abort_flag = 1; }
    void clear_abort() override { eng.abort_flag = 0; }
    // text requests yield (the decode loops and the batched prefill's chunk
    // boundaries); image requests ignore the flag (qz_run nulls eng.yflag for them).
    bool supports_yield() const override { return true; }
    // the batched decode of 2-3 text requests, greedy or sampled: the multi-stream verify (its
    // contexts: ds.vf), the p2p link, drafts from the MTP layer, and the sequence pool (a
    // stream's pages and state park from its slot).
    bool mvb_ok() const { return ds.vf && eng.C[0].m_d && !plain && seq.npg && qz_link == QZ_LINK_P2P; }
    int  max_batch() const override { return mvb_ok() ? 3 : 1; }
    bool batchable(const qz_req & r) const override {
        // a prompt the batched prefill takes (the capture never runs the engine's own path)
        // greedy, or a sampler chain the host sampler takes (the batch accepts its rows on the host)
        qz_sampling ms;
        return mvb_ok() && pf_ok && (r.greedy || qz_sampling_from_c(&r.smp, ms)) && r.images.empty() && r.n_prompt >= 32;
    }
    void decode_batch(qz_req * const * rs, int n) override;   // mvs_batch.h
    int    vision_attach(const char * mmproj) override;
    int    image_add(const void * bytes, size_t n, int * nx, int * ny) override;
    double image_last_ms() const override;
};

static size_t qz_dn_bytes(const qz_engine & e) { return (size_t) e.hp.n_recr * g2_HV * QZ_S * QZ_S * 4; }
static size_t qz_cs_bytes(const qz_engine & e) { return (size_t) e.hp.n_recr * 3 * g2_CCH * 4; }
static void qz_cache_drop(q35_ctx * c) { c->pc.drop(); }   // the engine state has left every snapshot behind, so drop the cache

static void qz_pf_setup(q35_ctx * c) {
    // plus headroom; the buffers come from the engine's scratch when it holds them
    const size_t need = (c->eng.C[0].scr_bytes >= qz_prefill::bytes(2048) ? 0 : qz_prefill::bytes(2048)) + ((size_t) 256 << 20);
    for (int i = 0; i < QZ_NC; i++) {
        size_t fr = 0, tot = 0;
        CHECK(hipSetDevice(qz_dev_of(i)));
        CHECK(hipMemGetInfo(&fr, &tot));
        if (fr < need) {
            fprintf(stderr, "quartz: batched prefill off: card %d has %zu MiB free, needs %zu\n", i, fr >> 20, need >> 20);
            CHECK(hipSetDevice(qz_dev_of(0)));
            return;
        }
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    c->pf_ok = c->pf.init(c->eng, 2048) == 0;
    // the snapshots sit in pinned host memory up front, about 75 MB per slot per card.
    // One slot cannot hold a chunk's mid-chunk snapshot and its end snapshot at once.
    qz_mem_scope mem("snapshot staging");
    if (c->pf_ok) {
        qz_blob dn, cs;
        dn.bytes = qz_dn_bytes(c->eng); cs.bytes = qz_cs_bytes(c->eng);
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            CHECK(qz_dmalloc(&c->sdn[i], dn.bytes)); CHECK(qz_dmalloc(&c->scs[i], cs.bytes));
            dn.live[i] = c->eng.C[i].dn_all; dn.stage[i] = c->sdn[i];
            cs.live[i] = c->eng.C[i].cs_all; cs.stage[i] = c->scs[i];
        }
        CHECK(hipSetDevice(qz_dev_of(0)));
        hipStream_t ps[QZ_NC];
        for (int i = 0; i < QZ_NC; i++) ps[i] = c->eng.C[i].st;
        // 12 slots (0c): the victim keeps the head plus the newest snapshot of each of
        // the last 4 owners, so a parent needs room beyond a wave of children.
        c->pc.init({ dn, cs }, 12, ps, QZ_NC);
        // the sequence store's hooks: the KV pool's pages (all 34 layer buffers of 64
        // positions, one contiguous block per physical page), the fixed state (dn, cs)
        // and the DSpine ring's validity tracker.
        const size_t qz_page_row = (size_t) g2_HKV * 64 * c->eng.hp.head_dim * 2;
        qz_seq_store::hooks sh;
        sh.kv_page_bytes = [qz_page_row](int) { return (size_t) 34 * qz_page_row; };
        sh.kv_buffers = [](int) { return 1; };   // a page is one contiguous block of the pool
        sh.kv_copy = [c, qz_page_row](int i, const int * phys, int np, void * host, int dir, hipStream_t stm) {
            qz_card & K = c->eng.C[i];
            const size_t pb = (size_t) QZ_KV_SUB * qz_page_row;
            CHECK(hipSetDevice(qz_dev_of(i)));
            // a run of consecutive physical pages per copy
            for (int j = 0; j < np;) {
                const int ph = phys[j];
                int n = 1;
                while (j + n < np && phys[j + n] == ph + n) n++;
                char * dev = (char *) K.kv_pool + (size_t) ph * pb;
                char * ho = (char *) host + (size_t) j * pb;
                if (dir == qz_seq_store::D2H) CHECK(hipMemcpyAsync(ho, dev, (size_t) n * pb, hipMemcpyDeviceToHost, stm));
                else                          CHECK(hipMemcpyAsync(dev, ho, (size_t) n * pb, hipMemcpyHostToDevice, stm));
                j += n;
            }
        };
        sh.page_dup = [c, qz_page_row](int i, int src, int dst, hipStream_t stm) {
            qz_card & K = c->eng.C[i];
            const size_t pb = (size_t) QZ_KV_SUB * qz_page_row;
            CHECK(hipMemcpyAsync((char *) K.kv_pool + (size_t) dst * pb, (char *) K.kv_pool + (size_t) src * pb,
                                 pb, hipMemcpyDeviceToDevice, stm));
        };
        sh.bind = [c](const std::vector<int> & tab) {
            // unmapped pages point at the pool's last page, which nothing holds
            qz_engine & e = c->eng;
            const int trash = e.C[0].pool_pages - 1;
            for (size_t i = 0; i < tab.size(); i++) e.ptab_h[i] = (tab[i] >= 0 ? tab[i] : trash) * QZ_KV_SUB;
            for (int i = 0; i < QZ_NC; i++) {
                CHECK(hipSetDevice(qz_dev_of(i)));
                CHECK(hipDeviceSynchronize());   // no kernel reads the table while it changes
                CHECK(hipMemcpy(e.C[i].ptab_d, e.ptab_h.data(), tab.size() * sizeof(int), hipMemcpyHostToDevice));
            }
            CHECK(hipSetDevice(qz_dev_of(0)));
        };
        sh.blob_bytes = [c](int) { return qz_dn_bytes(c->eng) + qz_cs_bytes(c->eng); };
        sh.blob_copy = [c](int i, void * host, int dir, hipStream_t stm) {
            qz_card & K = c->eng.C[i];
            const size_t dn = qz_dn_bytes(c->eng), cs = qz_cs_bytes(c->eng);
            char * hd = (char *) host, * hc = (char *) host + dn;
            CHECK(hipSetDevice(qz_dev_of(i)));
            if (dir == qz_seq_store::D2H) {
                CHECK(hipMemcpyAsync(hd, K.dn_all, dn, hipMemcpyDeviceToHost, stm));
                CHECK(hipMemcpyAsync(hc, K.cs_all, cs, hipMemcpyDeviceToHost, stm));
            } else {
                CHECK(hipMemcpyAsync(K.dn_all, hd, dn, hipMemcpyHostToDevice, stm));
                CHECK(hipMemcpyAsync(K.cs_all, hc, cs, hipMemcpyHostToDevice, stm));
            }
        };
        sh.invalidate_drafter = [c](int from) {
            if (!c->ds.on) return;
            for (int r = 0; r < DS_RING; r++)
                if (c->ds.ring_pos[r] >= from) c->ds.ring_pos[r] = -1;
        };
        if (!c->seq.init(sh, QZ_NC, ps))
            fprintf(stderr, "quartz: sequence store off (no host staging or QZ_KV_STORE=0)\n");
        else if (qz_env_int("QZ_KV_POOL", 1)) {   // phase 2: the page pool (QZ_KV_POOL=0: phase 1 only)
            const int n = c->eng.C[0].pool_pages - 1;   // the last page is the unmapped rows' sink
            // QZ_KV_POOL_PAGES caps the pages handed out (tests of the page-out path)
            const int cap = qz_env_int("QZ_KV_POOL_PAGES", n);
            c->seq.init_pool(std::max(1, std::min(n, cap)), n);
            c->seq.live_keys = &c->pc.keys;
            c->eng.kv_keep = true;   // the pool holds parked sequences: a reset must not zero it
        }
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}

// a prompt position's prefix-cache key: its token, or for an image row the image's
// content hash mixed with the row, since the image tokens all share one id
static std::vector<uint64_t> qz_keys(const std::vector<int32_t> & p, const qz_mm_view * mm, const std::vector<uint64_t> * row_hash) {
    std::vector<uint64_t> k(p.size());
    for (size_t q = 0; q < p.size(); q++) {
        const int r = mm ? mm->img((int) q) : -1;
        k[q] = r < 0 ? (uint64_t) (uint32_t) p[q] : (*row_hash)[r];
    }
    return k;
}

// Flush cycle-captured features of positions a .. b-1 from pf.feat into DSpine's rings.
static void qz_feat_fill(q35_ctx * c, int a, int b) {
    const int fcap = c->pf.Mmax;
    while (a < b) {
        const int r0 = a % fcap, n = std::min(b - a, fcap - r0);
        c->ds.fill_prefill(c->pf.feat + (size_t) r0 * QZ_D, fcap, a, n);
        a += n;
    }
}

// Run up to max_new plain autoregressive steps from (pos, anchor), updating pos and
// anchor. When ds_on, captures target features into pf.feat and flushes them into
// DSpine's rings so DSpine rounds can resume immediately via eng.sw_pc / eng.sw_pend.
static int qz_plain_run(q35_ctx * c, int & pos, int32_t & anchor, int max_new,
                        const std::vector<int32_t> & s, qz_emit_cb cb, void * user,
                        qz_gen_stats * st, bool ds_on) {
    qz_engine & e = c->eng;
    int fl = pos;
    std::function<bool(int, int)> prev_hook;
    if (ds_on) {
        prev_hook = std::move(e.sw_hook);
        e.C[0].A.fcap = c->pf.feat;
        e.C[0].A.fcap_cap = c->pf.Mmax;
        e.sw_hook = [&](int p, int n) {
            if (p + n - fl >= c->sw.flush) { qz_feat_fill(c, fl, p + n); fl = p + n; }
            return prev_hook ? prev_hook(p, n) : false;
        };
    }
    const int rc = e.decode_plain(pos, anchor, max_new, s, (qz_emit_fn) cb, user, st);
    if (ds_on) {
        if (rc == 0 && fl < pos) qz_feat_fill(c, fl, pos);
        e.C[0].A.fcap = nullptr;
        e.sw_hook = std::move(prev_hook);
    }
    return rc;
}

// decode from pos, the anchor, switching drafters. DSpine segments stage MTP entries,
// MTP segments capture DSpine features. A switch recomputes the uncommitted rows.
static int qz_switch_run(q35_ctx * c, int pos, int32_t anchor, int max_new, const std::vector<int32_t> & s,
                         qz_emit_cb cb, void * user, qz_gen_stats * st) {
    auto & w = c->sw;
    qz_engine & e = c->eng; qz_dsrun & ds = c->ds; qz_prefill & pf = c->pf;
    using clk = std::chrono::steady_clock;
    const int fcap = pf.Mmax;
    qz_gen_stats tot, g;
    tot.dspine = 1;
    int left = max_new, rc = 0, pc = pos, fl = pos, nsw = 0;
    int seg_tok[2] = {}, seg_rnd[2] = {};   // [0] DSpine, [1] MTP
    double cu_ms[2] = {};   // catch-up into [0] DSpine, [1] MTP
    auto now_ms = [&]() { return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count(); };
    bool on_ds = false;
    std::vector<int32_t> pend;
    qz_rate_win win;
    w.tok.clear();
    auto stage_flush = [&]() {
        if (w.tok.empty()) return;
        pf.mtp_rows(e, w.tok.data(), w.hn, w.p0, (int) w.tok.size());
        w.p0 += (int) w.tok.size();
        w.tok.clear();
    };
    auto feat_fill = [&](int a, int b) { qz_feat_fill(c, a, b); };
    double ds_tps = 0, mtp_est = 0;
    const bool sw_log = qz_sw_log_on();
    int seg_pos0 = pc, cur_probe = w.ds_probe;
    double seg_t0 = now_ms(), t_prev = seg_t0;
    const char * exit_reason = "end";
    char why[192] = "";                          // the exit's details, for QZ_SW_LOG
    // the regions see every emitted token before the round's hook runs
    struct emit_wrap { qz_emit_cb cb; void * user; q35_ctx * c; };
    emit_wrap ew{ cb, user, c };
    w.rg.reset();
    w.rg.feed("\n", 1);   // byte 0 of the generation counts as start-of-line, for the \n``` fence
    const qz_emit_cb wcb = [](void * u, const int32_t * t, int n) -> bool {
        auto * x = (emit_wrap *) u;
        auto & pc_ = x->c->sw.piece;
        for (int i = 0; i < n; i++)
            if (t[i] >= 0 && (size_t) t[i] < pc_.size()) x->c->sw.rg.feed(pc_[t[i]].data(), pc_[t[i]].size());
        return x->cb ? x->cb(x->user, t, n) : true;
    };
    void * const wuser = &ew;
    auto decide = [&](int k, int p) -> bool {   // after a round of drafter k (0 DSpine, 1 MTP): an open fires DSpine, a close MTP
        const int ev = w.rg.take();
        const char * ts = ev && w.rg.last >= 0 ? (ev > 0 ? w.rg.trig[w.rg.last].first : w.rg.trig[w.rg.last].second).c_str() : "";
        if (k == 1 && ev > 0) {
            exit_reason = "trigger";
            if (sw_log) {
                if (w.tps[1].val > 0) snprintf(why, sizeof why, "\"%s\" at %d (mtp %.1f t/s)", ts, p, w.tps[1].val);
                else snprintf(why, sizeof why, "\"%s\" at %d (mtp not measured yet)", ts, p);
            }
            return true;
        }
        if (k == 0 && ev < 0) {
            exit_reason = "close";
            if (sw_log) snprintf(why, sizeof why, "\"%s\" at %d (dspine %.1f t/s last window, mtp %.1f)", ts, p,
                                 win.tps(), w.tps[1].val);
            return true;
        }
        if (ev && sw_log)                    // an edge that moves nothing: open on DSpine, close on MTP
            fprintf(stderr, "  sw_ev: %s \"%s\" at %d on %s, no switch%s\n", ev > 0 ? "open" : "close", ts, p,
                    k == 0 ? "dspine" : "mtp", ev > 0 && k == 0 ? " (already DSpine)" : "");
        if (k == 1) {                        // MTP: a blind probe now and then
            if (win.seg >= w.win) w.tps[1].update_ema(win.tps(), 0.25, p);
            if (cur_probe <= 0 || win.seg < cur_probe) return false;
            exit_reason = "probe";
            if (sw_log) snprintf(why, sizeof why, "after %d mtp tok (mtp %.1f t/s, dspine last %.1f)", win.seg,
                                 w.tps[1].val, w.tps[0].val);
            return true;
        }
        if (win.seg < w.win) return false;   // DSpine: the rate rule
        ds_tps = win.tps();
        w.tps[0].update_ema(ds_tps, 0.25, p);
        mtp_est = w.tps[1].val;
        if (mtp_est > 0 && ds_tps < w.margin * mtp_est) {
            exit_reason = "rate";
            if (sw_log) snprintf(why, sizeof why, "dspine %.1f < %.2f x mtp %.1f over %d tok%s", ds_tps, w.margin, mtp_est,
                                 win.wtok, w.rg.in() ? " (inside a trigger region)" : "");
            return true;
        }
        return false;
    };
    ds.sw_hook = [&](int p, int n, int W, const int32_t * toks, const int * out) {
        if (w.tok.empty()) w.p0 = p + 1;
        for (int i = 0; i < QZ_NC; i++) {   // entries p+1 .. p+n: the token there and row j's normed hidden
            CHECK(hipSetDevice(qz_dev_of(i)));
            const float * h = W > 8 ? ds.mw[i].Ah.h_nextn : ds.mv[i].Ah.h_nextn;
            CHECK(hipMemcpy(w.hn[i] + w.tok.size() * QZ_D, h, (size_t) n * QZ_D * 4, hipMemcpyDeviceToDevice));
        }
        CHECK(hipSetDevice(qz_dev_of(0)));
        for (int j = 0; j < n; j++) w.tok.push_back(j + 1 < n ? toks[j + 1] : out[n - 1]);
        if ((int) w.tok.size() > w.cap - 12) stage_flush();
        const double t_now = now_ms();
        const double dt_ms = t_now - t_prev;
        win.add(n, dt_ms, w.win);
        t_prev = t_now;
        seg_tok[0] += n; seg_rnd[0]++;
        return decide(0, p);
    };
    e.sw_hook = [&](int p, int n) {
        if (p - fl >= w.flush) { feat_fill(fl, p); fl = p; }
        const double t_now = now_ms();
        const double dt_ms = t_now - t_prev;
        win.add(n, dt_ms, w.win);
        t_prev = t_now;
        seg_tok[1] += n; seg_rnd[1]++;
        return decide(1, p);
    };
    e.C[0].A.fcap = pf.feat;
    e.C[0].A.fcap_cap = fcap;
    // DSpine -> MTP needs no target pass of its own. The staged entries already carry
    // MTP's K/V through the anchor; one qz_mtp launch over the anchor row drafts the
    // positions after it, and the switching round's rows go into the target's state
    // (commit_rows) so the MTP decode loop starts at the anchor like any other cycle.
    const int sw_TT = e.slot_t ? e.slot_t : 4;      // the resume cycle's rows, as the engine's
    auto mtp_seed = [&]() {
        const int k = ds.sw_ln, W = ds.sw_lW;
        int32_t c3[8] = { 1, anchor, pc, 0, 0, 0, 0, 0 };   // one row: the anchor's
        float * save[QZ_NC];
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            save[i] = e.C[i].A.h_nextn;
            float * h = W > 8 ? ds.mw[i].Ah.h_nextn : ds.mv[i].Ah.h_nextn;
            e.C[i].A.h_nextn = h + (size_t) (k - 1) * QZ_D;   // the target's hidden at pc - 1
            CHECK(hipMemcpyAsync(e.C[i].ctl_d, c3, sizeof(c3), hipMemcpyHostToDevice, e.C[i].st));
        }
        e.H.pos = pc - 1;                 // the catch-up writes position pc, the anchor
        e.H.verify = 1; e.H.cycle = 0; e.H.mtp_t = 0;
        e.H.toks[0] = anchor;
        for (int t = 1; t < QZ_TMAX; t++) e.H.toks[t] = 0;
        e.H_mtp = true;
        e.launch_mtp(sw_TT);              // catch-up, then the drafts of pc+1 .. pc+TT-1
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            // the cycle reads ctl[0] as its replay rows: the hand-off committed them
            CHECK(hipMemsetD32Async((hipDeviceptr_t) e.C[i].ctl_d, 0, 1, e.C[i].st));
            CHECK(hipStreamSynchronize(e.C[i].st));
            e.C[i].A.h_nextn = save[i];
        }
        CHECK(hipSetDevice(qz_dev_of(0)));
    };
    for (;;) {
        if (e.abort_flag) { tot.stop = 2; break; }      // qz_abort: before a segment
        if (e.yflag && e.yflag->load()) {              // yield: no segment of this
            e.tail.clear(); ds.tail.clear();          // slice ran, no round is pending; the
            tot.stop = 5; break;                      // resume recomputes from the snapshots
        }
        win.reset();
        seg_pos0 = pc; seg_t0 = now_ms(); t_prev = seg_t0; exit_reason = "end"; why[0] = 0;
        int r;
        if (on_ds) {
            r = ds.generate(e, pc, anchor, left, s, (qz_emit_fn) wcb, wuser, &g);
        } else if (nsw == 0) {   // the answer starts on MTP: the engine's own start at the prompt's last token
            r = e.generate(std::vector<int32_t>{ anchor }, left, s, (qz_emit_fn) wcb, wuser, &g, pc);
        } else {
            qz_resume rs;
            rs.pos = pc; rs.anchor = anchor; rs.TT = sw_TT;   // a normal cycle at the anchor
            r = e.generate(std::vector<int32_t>(), left, s, (qz_emit_fn) wcb, wuser, &g, pc, &rs);
        }
        tot.n_gen += g.n_gen; tot.decode_ms += g.decode_ms + (on_ds ? 0 : g.prefill_ms);
        tot.decode_cycles += g.decode_cycles; tot.decode_tok += g.decode_tok; tot.wide_cycles += g.wide_cycles;
        left -= g.n_gen;
        if (sw_log && win.seg > 0) {
            const double seg_ms = now_ms() - seg_t0;
            const char * er = (r < 0 || g.stop != 4) ? (g.stop == 2 ? "abort" : "end") : exit_reason;
            qz_sw_seg_log(on_ds ? "dspine" : "mtp", seg_pos0, win.seg, win.rnds, seg_ms, er, er == exit_reason ? why : nullptr);
        }
        if (r < 0 || g.stop != 4) { tot.stop = g.stop; rc = r; break; }
        const auto t = clk::now();
        if (on_ds && w.ds_probe > 0)   // the blind probe's back-off: doubled when DSpine is left by rate soon
            cur_probe = win.seg >= 4 * w.win ? w.ds_probe
                      : (strcmp(exit_reason, "rate") == 0 ? std::min(2 * cur_probe, 8192) : cur_probe);
        if (on_ds) {   // to MTP: the round stands, and its rows commit into the target's state
            pc = ds.sw_pc; anchor = ds.sw_anchor;
            const auto ts = clk::now();
            stage_flush();                    // MTP's K/V for the staged entries, through the anchor
            const auto tc = clk::now();
            ds.commit_rows(e, ds.sw_ln, ds.sw_lpar);
            const auto tg = clk::now();
            mtp_seed();                       // the anchor row, then MTP's drafts in ctl[3..]
            if (sw_log) {
                const auto tz = clk::now();
                auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                fprintf(stderr, "  sw_out: stage %.1f commit %.1f seed %.1f ms (%d rows, W %d)\n",
                        ms(ts, tc), ms(tc, tg), ms(tg, tz), ds.sw_ln, ds.sw_lW);
            }
            fl = pc;
        } else {       // to DSpine: context to the anchor, then the uncommitted rows forced
            pend = e.sw_pend; pc = e.sw_pc;
            feat_fill(fl, pc + (int) pend.size() - 1);
            ds.forced = pend;
            anchor = pend[0];
            w.tok.clear();
        }
        cu_ms[on_ds] += std::chrono::duration<double, std::milli>(clk::now() - t).count();
        on_ds = !on_ds;
        nsw++;
        if (e.abort_flag) { tot.stop = 2; break; }      // qz_abort: after the switch's catch-up
        if (e.yflag && e.yflag->load()) {              // yield: the catch-up committed
            e.tail.clear(); ds.tail.clear();          // everything, but no round is pending
            tot.stop = 5; break;                      // in either ring; recompute on resume
        }
    }
    ds.forced.clear();
    if (!on_ds && e.tail.src == 1 && fl < e.tail.pos + e.tail.n)
        feat_fill(fl, e.tail.pos + e.tail.n);   // the trailing MTP segment's staged features
    stage_flush();      // the staged MTP entries of a trailing DSpine segment
    w.last_ds = on_ds;  // whose ring holds the pending rows for commit_tail
    ds.sw_hook = nullptr; e.sw_hook = nullptr;
    e.C[0].A.fcap = nullptr;
    qz_stamp(stderr);
    fprintf(stderr, "  switch: %d, catch-up %.1f ms to dspine, %.1f ms to mtp | dspine %d tok %.2f/rnd | mtp %d tok %.2f/rnd"
            " | last dspine %.1f t/s, mtp %.1f t/s (est %.1f)\n", nsw, cu_ms[0], cu_ms[1],
            seg_tok[0], seg_rnd[0] ? (double) seg_tok[0] / seg_rnd[0] : 0.0, seg_tok[1], seg_rnd[1] ? (double) seg_tok[1] / seg_rnd[1] : 0.0,
            ds_tps, w.tps[1].val, mtp_est);
    if (st) *st = tot;
    return rc;
}

// The engine-level commit_tail (0e): flush the last decode round's lazy state so the
// live state equals all fed rows, then take the snapshot at the last row the request
// can speak for, with keys extended by the emitted tokens (0a). tsrc: 1 the engine
// cycle's ring (plain or MTP), 2 the DSpine verify's ring. gen holds the emitted
// tokens, P the prompt length. The next turn's prompt then matches through the output,
// and its prefill recomputes exactly one row of it. Returns whether the snapshot was
// taken: false when no round ran (the tails are clear) or nothing was emitted, where
// the live state is not at a claim row and a yield's resume recomputes from the
// deepest surviving snapshot instead.
static bool qz_commit_tail(q35_ctx * c, int tsrc, const std::vector<int32_t> & gen, int P) {
    const qz_tail & t = tsrc == 2 ? c->ds.tail : c->eng.tail;
    const int32_t stop = t.stop;
    if (t.src == 0 || (gen.empty() && !stop)) return false;
    const int f = P + (int) gen.size() - (stop ? 0 : 1);   // the row of the last key's token
    // the pending rows of the last round, into the live state: rows t.pos .. f - 1
    if (t.n > 0) {
        const int m = std::min(std::max(f - t.pos, 0), t.n);
        if (m > 0) {
            if (tsrc == 2) c->ds.commit_rows(c->eng, m, t.par);
            else c->eng.commit_ring(t.par, m);
        }
    }
    // The MTP layer's K/V entry at row f pairs the token there with the hidden of f - 1.
    // The MTP path's round wrote it with a rejected draft (the bonus row), and the
    // DSpine path never writes entries at all: its last round's hook (which stages them
    // for a switch) does not run when the round ends the request. Plain decode leaves
    // no hidden rows behind (the cycle writes h_nextn only with the MTP layer on), so
    // its snapshot claims a row whose entry only a plain-decoding request reads.
    if (tsrc == 2 || (tsrc == 1 && !c->plain)) {
        const int ne = tsrc == 2 ? f - t.pos : 1;      // rows t.pos + 1 .. f
        if (ne >= 1) {
            std::vector<int32_t> toks;
            const int ng = stop ? ne - 1 : ne;         // the emitted tail of gen
            if (ng > (int) gen.size()) return false;
            toks.reserve(ne);
            for (int j = (int) gen.size() - ng; j < (int) gen.size(); j++) toks.push_back(gen[j]);
            if (stop) toks.push_back(stop);
            float * hn[QZ_NC];
            if (tsrc == 2)
                for (int i = 0; i < QZ_NC; i++)
                    hn[i] = (t.W > 8 ? c->ds.mw[i].Ah.h_nextn : c->ds.mv[i].Ah.h_nextn);
            else
                for (int i = 0; i < QZ_NC; i++)
                    hn[i] = c->eng.C[i].A.h_nextn + (size_t) (f - 1 - t.pos) * QZ_D;
            c->pf.mtp_rows(c->eng, toks.data(), hn, tsrc == 2 ? t.pos + 1 : f, ne);
        }
    }
    for (int32_t g : gen) c->pc.keys.push_back((uint64_t) (uint32_t) g);
    if (stop) c->pc.keys.push_back((uint64_t) (uint32_t) stop);
    c->pc.take(f);
    return true;
}

// The phase 1 swap-out: the resident sequence (pc.keys, the previous request) is
// saved whole into the host store before this request overwrites its rows from the
// divergence down. Skipped when the store is off, the resident is empty or carries
// image rows, or the new prompt keeps the resident's whole history (a continuation).
static void qz_seq_swap_out(q35_ctx * c, const std::vector<uint64_t> & k) {
    qz_pcache & pc = c->pc;
    if (!c->seq.on || pc.keys.empty()) return;
    for (uint64_t x : pc.keys)
        if (x >> 63) return;                    // image rows are not stored (phase 1)
    const int d = qz_seq_store::lcp(pc.keys, k);
    // a yield mid-prefill: the resident's chunks up to its deepest snapshot are the
    // progress its resume starts from. Saved even when the next prompt extends every
    // row of it (a sibling with the same head): that prompt runs past the snapshot,
    // the sibling's own entries keep no restore point there, and the resume would
    // prefill those chunks again.
    const bool pf_yield = c->res_yielded && !c->live_ok;
    c->seq.cur_req = c->res_req;
    c->seq.cur_pf = pf_yield;
    // too little of its own to be worth a save, unless it yielded: it resumes for
    // sure, and a lost snapshot means its whole prefill again
    c->seq.min_rows = pf_yield ? 0 : c->res_yielded ? 1 : 256;
    if (!pf_yield && (int) pc.keys.size() - 1 - d < c->seq.min_rows) return;
    for (const auto & e : c->seq.entries)
        if (e.keys == pc.keys) return;          // an identical entry is already stored
    // a yielded resident resumes: a continuation, whether it yielded in decode
    // (live_ok) or at a prefill chunk (its deepest snapshot below)
    const int hint = c->res_yielded ? qz_seq_store::HINT_CONT
                   : c->live_ok ? qz_seq_store::HINT_DONE : qz_seq_store::HINT_ABORT;
    if (c->live_ok) {
        // the deepest prompt snapshot below the claim, the entry's second restore point
        const qz_pcache::slot * s2 = nullptr;
        const int claim = (int) pc.keys.size() - 1;
        for (const auto & x : pc.slots)
            if (x.pos >= d + 256 && x.pos < claim && (!s2 || x.pos > s2->pos)) s2 = &x;
        // the third: the shallowest snapshot past the divergence at a message start, the
        // end of the messages this request shares with its siblings when it is a subagent
        // (the rows past it are its own task), where a new sibling restores
        const qz_pcache::slot * s3 = nullptr;
        for (const auto & x : pc.slots)
            if (x.pos > d && x.pos < (s2 ? s2->pos : claim) && (int32_t) pc.keys[x.pos] == QZ_IM_START &&
                (!s3 || x.pos < s3->pos)) s3 = &x;
        c->seq.save_live(pc.keys, pc.owner, hint, d, s2, &pc.blobs, s3);
        return;
    }
    // an unclean end (abort, refused callback): the live state is mid-decode, so the
    // deepest surviving snapshot is the state to keep and the keys stop at its row
    qz_pcache::slot * sn = nullptr;
    for (auto & x : pc.slots)
        if (x.pos >= 0 && (!sn || x.pos > sn->pos)) sn = &x;
    if (!sn) return;
    if (pf_yield) {
        if (sn->pos <= 0) return;
        for (const auto & e : c->seq.entries)   // an entry ending at this snapshot is stored
            if (e.claim == sn->pos && qz_seq_store::lcp(e.keys, pc.keys) >= sn->pos + 1) return;
    }
    c->seq.save_slot(pc.keys, pc.owner, hint, pf_yield ? std::min(d, sn->pos) : d, *sn, pc.blobs);
}

// The phase 1 swap-in: a store entry whose whole history is a prefix of this prompt
// restores deeper than the resident snapshots can. The entry's rows past the
// divergence with the resident go back into the arena, its blob into a pcache slot
// at its claim row (pc.prefill's match then restores it like any snapshot, with the
// same rings and control-word reset), and the drafter's ring rows past the
// divergence are dropped so its window starts partial. True when the swap ran.
static bool qz_seq_swap_in(q35_ctx * c, const std::vector<uint64_t> & k, int P) {
    qz_pcache & pc = c->pc;
    qz_seq_store & ss = c->seq;
    if (!ss.on || ss.entries.empty()) return false;
    for (uint64_t x : k)
        if (x >> 63) return false;               // no image restore (phase 1)
    // today's best: the deepest resident snapshot that matches this prompt. match
    // also drops the snapshots this prompt invalidates, which pc.prefill would do
    // anyway, and re-running it there changes nothing.
    qz_pcache::slot * rs = pc.keys.empty() ? nullptr : pc.match(k, P);
    const int s_res = rs ? rs->pos : -1;
    // per entry the deepest restore point this prompt allows: the claim when the prompt
    // extends the whole history, else the prompt snapshot pos2 when it extends keys[0..pos2],
    // else the siblings' head pos3 when it extends keys[0..pos3]
    qz_seq_store::entry * best = nullptr;
    int bs = 0, bpos = -1, bw = 1;
    for (auto & e : ss.entries) {
        const int L = qz_seq_store::lcp(e.keys, k);
        int pos = -1, w = 1;
        if (L == (int) e.keys.size()) pos = e.claim;
        else if (e.pos2 >= 0 && L >= e.pos2 + 1) { pos = e.pos2; w = 2; }
        else if (e.pos3 >= 0 && L >= e.pos3 + 1) { pos = e.pos3; w = 3; }
        if (pos < 0) continue;
        const int s = qz_seq_store::lcp(e.keys, pc.keys);   // rows the arena still holds
        if (e.vpg.empty() && (s >> 6) < e.pg0) continue;   // the arena misses rows below the entry's first page
        // the swap must save rows. A VRAM bind is a table swap (~8 ms), cheaper than any
        // recompute, and exact: a recompute goes through the batched prefill, whose rows
        // differ in the last bits from the decode's, so a yielded or batched sequence
        // (a yield or a batch) would not resume equal to its solo run at a near-tie.
        if (pos - s_res < (e.vpg.empty() ? 256 : 1)) continue;
        if (!best || pos > bpos) { best = &e; bs = s; bpos = pos; bw = w; }
    }
    if (!best) return false;
    const auto t0 = std::chrono::steady_clock::now();
    size_t bytes = 0;
    const bool vram = !best->vpg.empty();
    // a page-out during the load sees the live table as holding rows below bs only
    ss.live_rows = std::min(ss.live_rows, bs);
    if (vram) ss.bind_entry(*best, bpos >> 6);
    else ss.load_pages(*best, bs, &bytes);
    ss.live_rows = bpos + 1;
    pc.keys.assign(best->keys.begin(), best->keys.begin() + bpos + 1);
    pc.forget_past(bs);       // the resident's snapshots past the divergence died with its rows
    qz_pcache::slot * sn = pc.pick(bpos);
    const size_t dn = qz_dn_bytes(c->eng), cs = qz_cs_bytes(c->eng);
    for (int i = 0; i < QZ_NC; i++) {
        const char * b = (const char *) (bw == 3 ? ss.entry_blob3(*best, i) :
                                         bw == 2 ? ss.entry_blob2(*best, i) : ss.entry_blob(*best, i));
        memcpy(sn->host[i][0], b, dn);
        memcpy(sn->host[i][1], b + dn, cs);
    }
    sn->pos = bpos;
    sn->owner = best->owner;
    sn->use = ++pc.clock;
    ss.h.invalidate_drafter(bs);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    qz_stamp(stderr);
    fprintf(stderr, "kv: %s %06lx rows %d..%d%s %.0f MB %.1f ms (resident match was %d)\n",
            vram ? "bind" : "load", best->owner & 0xffffff, bs, bpos, bw == 3 ? " (shared head)" : bw == 2 ? " (prompt snapshot)" : "",
            (bytes + (dn + cs) * QZ_NC) / 1e6, ms, s_res);
    return true;
}

static bool qz_sched_log() { static const bool on = qz_env_on("QZ_SCHED_LOG"); return on; }

// prompt through the batched prefill and decode, or the engine's own path. rc as in
// generate. mm and row_hash carry the prompt's images; null means text only.
static void qz_mvs_take(q35_ctx * c, const std::vector<int32_t> & p);
static int qz_run(q35_ctx * c, const std::vector<int32_t> & p, int max_new, const std::vector<int32_t> & s,
                  qz_emit_cb cb, void * user, qz_gen_stats * st,
                  const qz_mm_view * mm = nullptr, const std::vector<uint64_t> * row_hash = nullptr) {
    const int P = (int) p.size();
    c->last_cached = 0;
    // this run yields where it reads the abort flag; image requests never do
    // (their decode is MTP-only and the vision rows pin the prefill). A fresh request
    // has no slice snapshot to supersede.
    c->eng.yflag = mm ? nullptr : &c->yield_flag;
    if (c->req_slice == 0) c->y_prev = -1;
    // generate() refused a request that does not fit the arena before this: no cache is
    // dropped for one, and nothing here may write past max_ctx()
    if (P + max_new > c->max_ctx()) { if (st) st->stop = -1; return -1; }
    c->eng.set_rope_shift(mm ? mm->shift : 0);
    if (c->ds.on) c->ds.set_rope_shift(mm ? mm->shift : 0);
    const std::vector<uint64_t> k = qz_keys(p, mm, row_hash);
    qz_seq_store & ss = c->seq;
    ss.live_rows = (int) c->pc.keys.size();
    // phase 2: the rows this request writes go on pages private to the live table: the
    // prompt and a first stretch of the decode up front, the rest as the decode reaches
    // it (clients ask for the whole context as max_new, and an up-front map of it would
    // page every parked sequence out)
    const int wmax = std::min(P + max_new + 128, c->max_ctx()) - 1;   // plus the drafts' overshoot
    int wend = std::min(P + 1024, wmax);
    struct grow_guard { qz_engine & e; ~grow_guard() { e.kv_grow = nullptr; } } gg{ c->eng };
    if (ss.npg)
        c->eng.kv_grow = [&](int pos) {
            if (pos + 512 < wend || wend >= wmax) return true;
            const int to = std::min(wend + 2048, wmax);
            if (!ss.ensure(wend + 1, to)) return false;
            ss.commit();
            wend = to;
            return true;
        };
    // phase 1: the resident sequence's rows are about to be overwritten - swap it
    // to host first (even when this request takes the engine's own path below and
    // resets the arena), then swap the deepest stored history in if it beats the
    // resident snapshots
    qz_seq_swap_out(c, k);
    c->res_yielded = false;
    c->res_req = c->req_id;
    if (!c->pf_ok || (P < c->pf_min && !mm)) {
        qz_cache_drop(c);   // the engine's own path resets the arena
        c->live_ok = false;
        if (mm) { if (st) st->stop = -1; return -1; }   // image rows need the batched prefill
        if (ss.npg) {
            ss.release_live(0);
            ss.live_rows = 0;
            if (!ss.ensure(0, wend)) { if (st) st->stop = -1; return -1; }
            ss.commit();
        }
        if (c->plain) {
            const auto tp0 = std::chrono::steady_clock::now();
            c->eng.reset_state();
            int pf_cyc = 0;
            for (int q = 0; q < P - 1; q++) {
                if (c->eng.abort_flag) { if (st) { st->stop = 2; st->n_prompt = P; } return 0; }
                int32_t dummy = 0;
                if (c->eng.step_plain(q, p[q], dummy, false) != 0) { if (st) { st->stop = -1; st->n_prompt = P; } return -1; }
                pf_cyc++;
            }
            const double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            int pos = P - 1;
            int32_t anchor = p[P - 1];
            const int rc = c->eng.decode_plain(pos, anchor, max_new, s, (qz_emit_fn) cb, user, st);
            if (st) { st->prefill_ms = p_ms; st->prefill_cycles = pf_cyc; st->n_prompt = P; }
            return rc;
        }
        return c->eng.generate(p, max_new, s, (qz_emit_fn) cb, user, st);
    }
    const auto t0 = std::chrono::steady_clock::now();
    // prompts with images decode on MTP. DSpine is exact there too, but it accepts too
    // little on image descriptions to beat MTP.
    const bool ds_on = c->ds.on && !mm;
    qz_pcache::hooks h;
    h.reset = [&] { c->eng.reset_state(); };
    h.restored = [&] {   // the decode rings and control words start clean
        for (int i = 0; i < QZ_NC; i++) {
            qz_card & K = c->eng.C[i];
            CHECK(hipSetDevice(qz_dev_of(i)));
            CHECK(hipMemsetAsync(K.ring_all, 0, (size_t) c->eng.hp.n_recr * 2 * g2_RING_PAR * 4, K.st));
            CHECK(hipMemsetAsync(K.ctl_d, 0, 8 * sizeof(int), K.st));
        }
        c->eng.sync2();
    };
    bool mapped = false;   // the request's rows are on private pages (ensure ran)
    int first_row = -1;    // the first chunk's start: the rows the caches put back
    h.chunk = [&](int a, int b, int mid) {
        if (first_row < 0) first_row = a;
        if (!mapped) {
            ss.live_rows = a;
            if (!ss.ensure(a, wend)) return -1;
            ss.commit();
            mapped = true;
        }
        float * md[QZ_NC] = {}, * mc[QZ_NC] = {};
        if (mid >= 0)
            for (int i = 0; i < QZ_NC; i++) { md[i] = c->sdn[i]; mc[i] = c->scs[i]; }
        if (c->pf.run(c->eng, p.data() + a, a, b - a, p[b], mid, md, mc, mm)) return -1;
        if (ds_on) { c->eng.sync2(); c->ds.fill_prefill(c->pf.feat, c->pf.Mmax, a, b - a); }
        return 0;
    };
    h.sync = [&] { c->eng.sync2(); };
    h.aborted = [&] { return c->eng.abort_flag != 0 ||   // 0b: an abort or a yield
                             (c->eng.yflag && c->eng.yflag->load() != 0); };   // keeps the cache
    // message boundary: <|im_start|>
    // 0c: the owner of this request's snapshots, the server's session id or the prompt
    // through the end of the second message
    c->pc.owner = c->owner_req.empty() ? qz_pcache::owner_of(k, QZ_IM_START)
                                       : qz_pcache::owner_hash(c->owner_req.data(), c->owner_req.size());
    qz_seq_swap_in(c, k, P);
    const auto tp0 = std::chrono::steady_clock::now();
    const int start = c->pc.prefill(p.data(), P, k, QZ_IM_START, 1920, c->tail, h);
    if (qz_sched_log())
        fprintf(stderr, "qz_sched: prefill P=%d cached=%d %.1f ms\n", P, start,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count());
    if (start < 0) {   // an abort or a yield is not a failure: the cache keeps its
        const bool ab = c->eng.abort_flag;   // snapshots, the live state is stale
        const bool yl = !ab && c->eng.yflag && c->eng.yflag->load() != 0;
        c->live_ok = false;
        c->res_yielded = yl;
        c->last_cached = std::max(first_row, 0);   // a yield's slice still reports its cached rows
        if (st) st->stop = ab ? 2 : yl ? 5 : -1;
        return (ab || yl) ? 0 : -1;
    }
    c->last_cached = start;
    if (!mapped) {   // the whole prompt was cached: the decode writes from P - 1 on
        ss.live_rows = P - 1;
        if (!ss.ensure(P - 1, wend)) { c->live_ok = false; c->pc.drop(); if (st) st->stop = -1; return -1; }
        ss.commit();
    }
    if (c->mvs_cap >= 0) { qz_mvs_take(c, p); c->live_ok = false; if (st) st->stop = 0; return 0; }
    const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (qz_rlog_on())
        qz_rlog_req("qwen35", c->plain ? "plain" : ds_on && c->sw.on ? "switch" : ds_on ? "dspine" : "mtp", p.data(), P);
    // greedy and sampled requests both run on DSpine. A sampled one drafts from the
    // drafter's calibrated q, with exact accept and residual.
    // the emitted tokens, for the decode-end snapshot's keys
    std::vector<int32_t> gen;
    struct gen_wrap { qz_emit_cb cb; void * user; std::vector<int32_t> * gen; } gw{ cb, user, &gen };
    const qz_emit_cb gcb = [](void * u, const int32_t * t, int n) -> bool {
        gen_wrap * w = (gen_wrap *) u;
        for (int i = 0; i < n; i++) w->gen->push_back(t[i]);
        return w->cb ? w->cb(w->user, t, n) : true;
    };
    int rc = 0, tsrc = 0;   // whose replay ring holds the last round's pending rows
    if (c->plain) {
        int pos = P - 1;
        int32_t anchor = p[P - 1];
        rc = qz_plain_run(c, pos, anchor, max_new, s, gcb, &gw, st, ds_on);
        tsrc = 1;
    } else if (ds_on && c->sw.on) {
        rc = qz_switch_run(c, P - 1, p[P - 1], max_new, s, gcb, &gw, st);
        tsrc = c->sw.last_ds ? 2 : 1;
    } else if (ds_on) {
        rc = c->ds.generate(c->eng, P - 1, p[P - 1], max_new, s, (qz_emit_fn) gcb, &gw, st);
        tsrc = 2;
    } else {
        rc = c->eng.generate(std::vector<int32_t>{ p[P - 1] }, max_new, s, (qz_emit_fn) gcb, &gw, st, P - 1);
        tsrc = 1;
    }
    // a yield (stop 5) ends like max_new for the commit and the live state, so
    // the resume is exact; the core resubmits the continuation. The new slice snapshot
    // supersedes this request's previous one (y_prev, set below), which is dropped so N
    // slices of one request do not evict other sessions' snapshots. When no round ran
    // (an early yield, the tails clear) the commit no-ops and the resume recomputes
    // from the deepest surviving snapshot.
    if (st && st->stop == 5) {
        c->res_yielded = true;
        if (c->y_prev >= 0) c->pc.forget_owned(c->y_prev, c->pc.owner);
        const auto tc0 = std::chrono::steady_clock::now();
        const bool ok = qz_commit_tail(c, tsrc, gen, P);
        c->y_prev = ok ? (int) c->pc.keys.size() - 1 : -1;
        c->live_ok = ok;
        if (qz_sched_log())
            fprintf(stderr, "qz_sched: yield snapshot pos %d %s, %.1f ms\n", c->y_prev,
                    ok ? "claimed" : "no round pending",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count());
    } else {
        if (st && (st->stop == 0 || st->stop == 1)) qz_commit_tail(c, tsrc, gen, P);
        c->live_ok = st && (st->stop == 0 || st->stop == 1);   // the live state sits at the claim row
    }
    if (st) { st->prefill_ms += pf_ms; st->n_prompt = P; }
    if (qz_rlog_on()) qz_rlog_end(st ? st->n_gen : 0, st ? st->decode_ms : 0.0, st ? st->stop : 0);
    return rc;
}


static void qz_stats_out(const q35_ctx * c, const qz_gen_stats & st, qz_stats * out) {
    if (!out) return;
    out->prefill_ms = st.prefill_ms;
    out->decode_ms = st.decode_ms;
    out->n_prompt = st.n_prompt;
    out->n_gen = st.n_gen;
    out->prefill_cycles = st.prefill_cycles;
    out->decode_cycles = st.decode_cycles;
    out->decode_tok = st.decode_tok;
    out->stop = st.stop;
    out->n_cached = c->last_cached;
    out->dspine = st.dspine;
    out->wide_cycles = st.wide_cycles;
}

// a call that failed before it ran: *out as capi.h promises, nothing but the prompt count
static int qz_fail(qz_stats * out, int n_prompt) {
    if (out) {
        memset(out, 0, sizeof(*out));
        out->n_prompt = n_prompt;
        out->stop = -1;
    }
    return -1;
}

int q35_ctx::vision_attach(const char * mmproj) {
    q35_ctx * c = this;
    if (c->vis) return -1;
    if (QZ_NC != 2) { fprintf(stderr, "quartz: images are two cards only (the encoder is split in two), not QZ_TP=%d\n", QZ_NC); return -1; }
    if (!c->pf_ok) { fprintf(stderr, "quartz: images need the batched prefill\n"); return -1; }
    // both cards, half the encoder each
    c->vis = qwen3vl::qz_vision_load(mmproj);
    if (!c->vis) return -1;
    if (qwen3vl::qz_vision_n_embd(c->vis) != QZ_D) {
        fprintf(stderr, "quartz: projector width %d != model width %d\n", qwen3vl::qz_vision_n_embd(c->vis), QZ_D);
        qwen3vl::qz_vision_free(c->vis); c->vis = nullptr; return -1;
    }
    return 0;
}

static uint64_t qz_fnv(const void * b, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char *) b)[i]; h *= 1099511628211ull; }
    return h;
}

int q35_ctx::image_add(const void * bytes, size_t n, int * nx, int * ny) {
    q35_ctx * c = this;
    if (!c->vis) return -1;
    const uint64_t h = qz_fnv(bytes, n) ^ (uint64_t) n;
    for (auto & im : c->imgs)
        if (im.hash == h) {
            im.use = ++c->img_clock;
            if (nx) *nx = im.nx;
            if (ny) *ny = im.ny;
            return im.id;
        }
    int gx = 0, gy = 0;
    const int nt = qwen3vl::qz_vision_encode(c->vis, bytes, n, &gx, &gy);
    if (nt <= 0) return -1;
    const int cap = 8;
    if ((int) c->imgs.size() >= cap) {
        auto lru = std::min_element(c->imgs.begin(), c->imgs.end(),
                                    [](const q35_ctx::img & a, const q35_ctx::img & b) { return a.use < b.use; });
        c->imgs.erase(lru);
    }
    q35_ctx::img im;
    im.hash = h; im.id = c->img_next++; im.nx = gx; im.ny = gy; im.use = ++c->img_clock;
    im.rows.resize((size_t) nt * QZ_D);
    if (qwen3vl::qz_vision_copy_rows(c->vis, im.rows.data()) != nt) return -1;
    c->imgs.push_back(std::move(im));
    if (nx) *nx = gx;
    if (ny) *ny = gy;
    return c->imgs.back().id;
}

double q35_ctx::image_last_ms() const { return vis ? qwen3vl::qz_vision_last_ms(vis) : 0.0; }

int q35_ctx::generate(const int32_t * prompt, int n_prompt, const int * images, int n_images,
                      int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user, qz_stats * out,
                      const qz_sampling_c * smp) {
    q35_ctx * c = this;
    // the abort flag is cleared by the scheduler when this request turned RUNNING (clear_abort)
    // the argument checks of capi.h, in its order and before anything else is touched
    if (!prompt || n_prompt < 1) { fprintf(stderr, "qwen35: no prompt\n"); return qz_fail(out, n_prompt); }
    if (n_images < 0) { fprintf(stderr, "qwen35: n_images %d < 0\n", n_images); return qz_fail(out, n_prompt); }
    if (n_images > 0 && !images) { fprintf(stderr, "qwen35: %d images, no ids\n", n_images); return qz_fail(out, n_prompt); }
    if (max_new < 0) { fprintf(stderr, "qwen35: max_new %d < 0\n", max_new); return qz_fail(out, n_prompt); }
    qz_sampling ms;
    if (smp && !qz_sampling_from_c(smp, ms)) { fprintf(stderr, "qwen35: the sampler chain is not supported\n"); return qz_fail(out, n_prompt); }
    if (n_prompt + max_new > max_ctx()) {
        fprintf(stderr, "qwen35: %d + %d tokens exceed the context %d\n", n_prompt, max_new, max_ctx());
        return qz_fail(out, n_prompt);
    }
    std::vector<int32_t> p(prompt, prompt + n_prompt);
    std::vector<int32_t> s;
    if (stop && n_stop > 0) s.assign(stop, stop + n_stop);
    const int P = n_prompt;

    // the image rows: each run of <|image_pad|> takes the next image, nx * ny long
    qz_mm_view mm;
    std::vector<int> irow, rpos;
    std::vector<uint64_t> row_hash;
    bool has_img = false;
    for (int q = 0; q < P; q++) has_img |= p[q] == QZ_IMG_PAD;
    if (has_img || n_images) {
        // the image checks: no cache or engine state is touched by any of them
        if (p[P - 1] == QZ_IMG_PAD) { fprintf(stderr, "qwen35: the prompt ends in an image row\n"); return qz_fail(out, n_prompt); }
        std::vector<const q35_ctx::img *> im(n_images);
        size_t R = 0;
        for (int k = 0; k < n_images; k++) {
            for (auto & e : c->imgs) if (e.id == images[k]) im[k] = &e;
            if (!im[k]) { fprintf(stderr, "qwen35: image %d not in the cache\n", images[k]); return qz_fail(out, n_prompt); }
            R += (size_t) im[k]->nx * im[k]->ny;
        }
        irow.assign(P, -1);
        rpos.resize((size_t) 3 * P);
        row_hash.resize(R);
        int r = 0, k = 0, row = 0;   // rope position, image, row
        for (int q = 0; q < P;) {
            if (p[q] != QZ_IMG_PAD) { rpos[3 * q] = rpos[3 * q + 1] = rpos[3 * q + 2] = r++; q++; continue; }
            int e = q;
            while (e < P && p[e] == QZ_IMG_PAD) e++;
            if (k >= n_images || e - q != im[k]->nx * im[k]->ny) {
                fprintf(stderr, "qwen35: image run of %d tokens at %d does not match image %d\n", e - q, q, k);
                return qz_fail(out, n_prompt);
            }
            const int nx = im[k]->nx, ny = im[k]->ny;
            for (int i = 0; i < e - q; i++) {
                irow[q + i] = row + i;
                rpos[3 * (q + i)] = r; rpos[3 * (q + i) + 1] = r + i / nx; rpos[3 * (q + i) + 2] = r + i % nx;
                uint64_t x = im[k]->hash + 0x9e3779b97f4a7c15ull * (uint64_t) (i + 1);
                x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29;
                row_hash[row + i] = x | (1ull << 63);   // never a token id
            }
            r += std::max(nx, ny);
            row += e - q;
            q = e;
            k++;
        }
        if (k != n_images) { fprintf(stderr, "qwen35: %d images for %d image runs\n", n_images, k); return qz_fail(out, n_prompt); }
        if (R > c->img_cap) {
            for (int i = 0; i < QZ_NC; i++) {
                CHECK(hipSetDevice(qz_dev_of(i)));
                if (c->img_dev[i]) (void) qz_dfree(c->img_dev[i]);
                c->img_dev[i] = nullptr;
                qz_mem_scope mem("images");
                if (qz_dmalloc(&c->img_dev[i], R * QZ_D * sizeof(float)) != hipSuccess) {
                    fprintf(stderr, "qwen35: no device memory for %zu image rows\n", R);
                    c->img_cap = 0;
                    return qz_fail(out, n_prompt);
                }
            }
            c->img_cap = R;
        }
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            size_t off = 0;
            for (int j = 0; j < n_images; j++) {
                const size_t b = (size_t) im[j]->nx * im[j]->ny * QZ_D;
                CHECK(hipMemcpy(c->img_dev[i] + off, im[j]->rows.data(), b * sizeof(float), hipMemcpyHostToDevice));
                off += b;
            }
        }
        mm.irow = irow.data(); mm.rpos = rpos.data(); mm.n_pos = P; mm.shift = r - P;
        for (int i = 0; i < QZ_NC; i++) mm.rows[i] = c->img_dev[i];
    }

    c->eng.set_sampling(smp ? &ms : nullptr);
    qz_gen_stats st;
    st.n_prompt = n_prompt;
    const int rc = qz_run(c, p, max_new, s, cb, user, &st, mm.n_pos ? &mm : nullptr, mm.n_pos ? &row_hash : nullptr);
    c->eng.set_sampling(nullptr);
    c->eng.set_rope_shift(0);
    if (c->ds.on) c->ds.set_rope_shift(0);
    qz_stats_out(c, st, out);
    QZ_XCK(qz_xck_poll(QZ_NC));
    return rc;
}

q35_ctx::~q35_ctx() { if (vis) qwen3vl::qz_vision_free(vis); }   // device memory is released at process exit

void q35_ctx::info(qz_model_info * out) const {
    snprintf(out->arch, sizeof(out->arch), "qwen35");
    snprintf(out->name, sizeof(out->name), "%s", name.c_str());
    out->n_vocab = eng.n_vocab;
    out->max_ctx = max_ctx();
    out->img_pad = QZ_IMG_PAD;
    out->vision = vis != nullptr;
    out->dspine = ds.on;
}

static qz_ctx * create(const char * model, const qz_create_opts & o) {
    const int max_ctx = o.max_ctx, slot_t = o.slot_t, adapt_slack = o.adapt_slack;
    if ( max_ctx < 1024 || (slot_t != 0 && slot_t != 3 && slot_t != 4) || adapt_slack < 0) return nullptr;
    qz_mem_scope mem("engine");
    qz_mem_baseline(QZ_NC);
    // steps, the arena positions: prompt, generated tokens and the cycle / MTP overhang
    const int steps = max_ctx + 2 * QZ_TMAX;
    // the scratch the cycle's partials share with batched prefill and the DSpine verify
    const size_t scratch = std::max(qz_prefill::bytes(2048), mv12::mv_partial_bytes());
    // before the weights: memory for this context on both cards, then the peer link
    if (qz_vram_check(model, max_ctx, steps, scratch, qz_env_str("QZ_DRAFTER"), qz_env_str("QZ_MMPROJ")) || qz_link_check())
        return nullptr;
    q35_ctx * c = new q35_ctx();
    c->eng.scratch_min = scratch;
    if (c->eng.init(model, steps, slot_t, adapt_slack)) {
        delete c;      // device buffers of a failed init are not released (one engine per process)
        return nullptr;
    }
    {
        qz_gguf g;
        if (g.open(model)) c->name = g.str("general.name");
    }
    qz_pf_setup(c);
    if (const char * dsp = qz_env_str("QZ_DRAFTER")) {
        if (!c->pf_ok) fprintf(stderr, "quartz: DSpine off: it needs the batched prefill\n");
        else if (c->pf.feat_init() || c->ds.init(c->eng, dsp)) {
            fprintf(stderr, "quartz: DSpine init failed (%s)\n", dsp);
            delete c;
            return nullptr;
        }
    }
    c->plain = qz_env_on("QZ_PLAIN");
    if (c->plain) fprintf(stderr, "quartz: plain decode on (QZ_PLAIN)\n");
    // without DSpine: the verify contexts alone, for batches drafted by MTP
    if (!c->plain && !c->ds.on && c->pf_ok && c->eng.C[0].m_d && qz_link == QZ_LINK_P2P &&
        qz_env_int("QZ_SCHED_BATCH", 1) != 0) {
        qz_mem_scope mem("batch verify");
        if (c->ds.init_verify(c->eng)) {
            fprintf(stderr, "quartz: batch verify init failed\n");
            delete c;
            return nullptr;
        }
        fprintf(stderr, "quartz: batched decode drafts with MTP (no DSpine drafter)\n");
    }
    if (!c->plain && c->ds.on && !qz_env_on("QZ_NO_SWITCH")) {
        auto & w = c->sw;
        w.margin = (float) qz_env_f("QZ_SW_MARGIN", w.margin);
        w.win = qz_env_int("QZ_SW_WIN", w.win);
        w.ds_probe = qz_env_int("QZ_SW_DSPROBE", w.ds_probe);
        void * tk = qz_tok_open(model);         // the trigger table matches each token's bytes, read once
        if (!tk) fprintf(stderr, "quartz: drafter switch off: no tokenizer (DSpine for the whole answer)\n");
        else {
            w.piece.resize(c->eng.n_vocab);
            char buf[256];
            for (int t = 0; t < c->eng.n_vocab; t++) {
                const int n = qz_tok_piece(tk, t, buf, sizeof(buf), 1);
                if (n > 0) w.piece[t].assign(buf, n);
            }
            for (const qz_trigger & x : QZ_DS_TRIGGERS) w.rg.trig.emplace_back(x.open, x.close ? x.close : "");
            fprintf(stderr, "quartz: drafter switch by triggers (%zu, qwen35_triggers.h): DSpine leaves below %.2f x MTP's"
                    " tok/s over %d tokens, blind probe after %d..8192 MTP tokens\n",
                    w.rg.trig.size(), w.margin, w.win, w.ds_probe);
            qz_mem_scope mem("drafter switch");
            for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); CHECK(qz_dmalloc(&w.hn[i], (size_t) (w.cap + 12) * QZ_D * 4)); }
            CHECK(hipSetDevice(qz_dev_of(0)));
            w.on = true;
        }
    }
    // per card: used and free, the ledger's tags, what the runtime holds beyond them
    qz_mem_report(stderr, QZ_NC);
    return c;
}

}   // namespace q35

#include "core/batch.h"
#include "mvs_batch.h"

qz_ctx * qz_qwen35_create(const char * model, const qz_create_opts & o) { return q35::create(model, o); }
