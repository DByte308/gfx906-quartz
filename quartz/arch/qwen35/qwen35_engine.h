// The engine: TP2 load, paired launches, the MTP decode loop and sampling.
#pragma once

#include <functional>
#include <algorithm>
#include <cmath>
#include <random>
#include "loader.h"
#include "core/devices.h"
#include "qwen35_hparams.h"
#include "qwen35_tp.h"
#include "qwen35_device.hip"
#include "kernels/topk.h"
#include "core/sampler.h"
#include "core/spec_accept.h"
#include "core/cards.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef CHECK
#error "CHECK already defined"
#endif
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

// Card geometry, read before the short macros below (they clash with its member
// names). Matches qwen35_device.hip's trunk shapes.
static constexpr int g2_HV = qz_geo<>::HV, g2_CCH = qz_geo<>::CCH, g2_HKV = qz_geo<>::HKV,
                     g2_RING_PAR = qz_geo<>::RING_PAR;

#define D     5120
#define FF    17408
#define G     6144
#define CCH   10240
#define HV    48
#define S     128
#define AQ    12288
#define AKV   1024
#define HQ    24
#define HKV   4
#define HD    256
#define BLKPOS 64

struct qz_card {
    int dev = 0;
    qz_loader ld;
    hipStream_t st = nullptr;
    qz_barrier_state * bst = nullptr, * bst_m = nullptr;
    qz_trunk_args A = {};
    qz_mtp_w * m_d = nullptr;
    float * dn_all = nullptr, * cs_all = nullptr, * ring_all = nullptr;
    int * ctl_d = nullptr;
    int * ctl_h = nullptr;          // pinned host bounce buffer for async ctl D2H (card 0)
#ifdef QZ_PROF
    hipEvent_t prof_ev0 = nullptr, prof_ev1 = nullptr, prof_ev_mem = nullptr, prof_ev_mtp = nullptr;
#endif
    std::vector<__half *> kvk, kvv;
    size_t arena_rows = 0;
    float2 * topk_d = nullptr;      // [QZ_TMAX][QZ_TOPK_NB][QZ_TOPK] sampled-verify candidates
    float2 * mtp_q_d = nullptr;     // [QZ_TMAX - 1][QZ_MTP_TOPK] the drafts' (q, id bits)
    float * mtp_tk_d = nullptr;     // [(QZ_NC - 1)][2][QZ_MTP_TOPK] inbox of the peers' top-K (qz_xalloc)
    std::vector<qz_trunk_w> wh;     // host copy of the per-layer weight and state pointers (prefill)
    qz_mtp_w mw = {};
    __half * kvk_m = nullptr, * kvv_m = nullptr;
    __half * kv_pool = nullptr;     // [pool_pages][QZ_KV_SUB][sub_rows] f16, the buffers point into it
    int pool_pages = 0;
    size_t sub_rows = 0;            // f16 per buffer per page: hkv * 64 * 256
    int * ptab_d = nullptr;         // this card's qz_ptab (the bound sequence's page table)
    size_t mtp_arena_rows = 0;
    qz_xbufs x;                     // exchange buffers (core/cards.h)
    // Shared scratch for the cycle, verify and prefill buffers, never live together
    char * scr = nullptr;
    size_t scr_bytes = 0;
    // 256-byte aligned buffers from scratch offset 0; on false nothing is set
    bool scr_carve(const std::vector<std::pair<void **, size_t>> & v) {
        size_t o = 0;
        for (const auto & b : v) o += (b.second + 255) / 256 * 256;
        if (!scr || o > scr_bytes) return false;
        o = 0;
        for (const auto & b : v) { *b.first = scr + o; o += (b.second + 255) / 256 * 256; }
        return true;
    }
};
inline size_t qz_scr_size(const std::vector<size_t> & v) {
    size_t o = 0;
    for (size_t b : v) o += (b + 255) / 256 * 256;
    return o;
}

// timings and counts of one generate() request
struct qz_gen_stats {
    double prefill_ms = 0, decode_ms = 0;   // wall: forced cycles with the boundary one, then the rest
    int n_prompt = 0, n_gen = 0;            // prompt tokens, emitted tokens
    int prefill_cycles = 0, decode_cycles = 0, decode_tok = 0;   // decode_tok: accepted, overshoot included
    int stop = 0;                           // 0 max_new, 1 stop id, 2 abort, 3 callback, -1 error
    int dspine = 0, wide_cycles = 0;        // decoded on DSpine; its 12-row verify rounds
};
// emit callback: n new tokens; false stops the request
typedef bool (*qz_emit_fn)(void * user, const int32_t * toks, int n);

// Drafter switch, DSpine -> MTP: the state the decode loop starts from. pos is the
// anchor's position (the first cycle's row 0), anchor its token, already emitted by the
// round that switched, and ctl[2..] on the device hold MTP's drafts from the qz_mtp
// launch that seeded them. TT is the first cycle's width.
struct qz_resume {
    int pos = 0;
    int TT = 4;
    int32_t anchor = 0;
};

// The tail of a decode: what its commit flush needs. A round's accepted rows reach
// dn_all / cs_all lazily, replayed by the next round (qz_cycle reads ctl[0]), so the
// rows of the last round sit in the replay ring when generate() returns. pos is the
// round's first row, n its accepted count, par the ring slot they sit in; stop is the
// stop id that cut the emit (0 none). src 0: no round ran; 1: the engine cycle's ring
// (plain decode commits each row at once, n stays 0); 2: the DSpine verify's ring.
struct qz_tail {
    int src = 0, pos = 0, n = 0, par = 0, W = 0;
    int32_t stop = 0;
    void clear() { src = pos = n = par = W = 0; stop = 0; }
};

class qz_engine {
public:
    qz_card C[QZ_NC];
    bool kv_keep = false;           // the pool holds other sequences' pages: reset_state leaves it
    std::vector<int> ptab_h;        // host copy of the bound page table (the same on every card)
    qz_trunk_args H = {};      // per-call fields; everything else is per card
    bool H_mtp = false;
    int cyc = 0;               // cycle parity counter for qz_cycle's replay ring
    long long n_launch = 0;
    int grid = 60;                 // persistent grid: one block per CU of the smallest card
    int xstage = QZ_XSTAGE_BYTES;  // the push stage past the cycle's LDS, for that grid
    qz_hparams hp;
    int n_vocab = 0, hrows = 0, n_layer = 64, steps = 0;
    float eps = 1e-6f;
    int slot_t = 3, adapt_slack = 0;
    size_t scratch_min = 0;    // set before init: the largest need of the other scratch users (qz_card::scr)
    // prompt + generated tokens: the arena keeps 2 * QZ_TMAX rows of cycle / MTP overhang
    int max_ctx() const { return steps - 2 * QZ_TMAX; }

    // Loads both cards and checks residency; 0 on success, nonzero with a message
    int init(const char * model, int steps, int slot_t, int adapt_slack);
    void launch_cyc(int T);
    void launch_mtp(int T);
    void sync2();           // both streams; the exchange error words must be 0
    void reset_state();     // zero all persistent device state
    // rope position is arena position + s; images move the rope behind the arena
    void set_rope_shift(int s) { for (auto & K : C) K.A.rope_shift = s; }
    // sampled decode for the next generate() calls; nullptr is greedy. Seeds the RNG.
    // The MTP draft uniforms come from their own stream (mtp_rng), as DSpine's qrng does.
    void set_sampling(const qz_sampling * s) {
        sam.set(s);
        if (s && s->temp > 0.f) mtp_rng.seed(s->seed ^ 0x5bd1e995u);
    }
    qz_sampler sam;
    std::mt19937 mtp_rng;            // the sampled MTP drafts' per-step uniforms
    float2 * mtp_q_h = nullptr;      // pinned: the last launch_mtp's (q, id) tables, card 0
    int sampled_verify(int T, bool verify, int pos);   // after launch_cyc(T): ctl[0..2] from samples
    // Runs the prompt through the cycle, then MTP decode up to max_new tokens or a stop
    // id. pos0 > 0 means prefill already left the state up to pos0. `res` starts the
    // decode loop from a switch's state instead, with no prompt and no prefill. Returns
    // 0 or -1.
    int generate(const std::vector<int32_t> & prompt, int max_new,
                 const std::vector<int32_t> & stop, qz_emit_fn emit, void * user,
                 qz_gen_stats * out, int pos0 = 0, const qz_resume * res = nullptr);
    // One plain target forward (qz_cycle<1>, no MTP) for `tok` at `pos`. Picks `next`
    // with the active sampler when `sample` is true (greedy when sam.smp is null).
    int step_plain(int pos, int32_t tok, int32_t & next, bool sample = true);
    // Plain autoregressive decode: runs up to max_new single-row steps from (pos, anchor),
    // updating pos and anchor and leaving sw_pc / sw_pend ready for a DSpine hand-off.
    int decode_plain(int & pos, int32_t & anchor, int max_new,
                     const std::vector<int32_t> & stop, qz_emit_fn emit, void * user,
                     qz_gen_stats * out);
    volatile int abort_flag = 0;          // set from another thread to end generate()
    // stage B (time slicing): the scheduler's yield request, set while this generate
    // runs; null when this run must not yield (an image request). Read where abort_flag
    // is read in the decode loops: a set flag ends the loop like max_new would, with
    // stop 5, so the decode-end snapshot makes the later resume exact.
    const std::atomic<int> * yflag = nullptr;
    qz_tail tail;                        // the last decode round, for commit_tail (0e)
    // Drafter switch, called after each decode cycle with (pos, rows). True ends
    // generate() / decode_plain() with stop 4; sw_pc / sw_pend = the rows and the next anchor.
    std::function<bool(int, int)> sw_hook;
    // optional, per decode round: rows through pos are about to be written, map pages
    // past them (the sequence store's page pool). False: out of pages, the decode stops.
    std::function<bool(int)> kv_grow;
    int sw_pc = 0;
    std::vector<int32_t> sw_pend;

    // Commits the n replay rows of ring slot `par` into the conv windows and the
    // recurrent state of both cards: the flush of a decode's last lazy rows, without a
    // round of its own. The state after it equals all rows fed so far.
    void commit_ring(int par, int n);

private:
    void put(qz_card & K);
    static bool emit_tokens(const int32_t * v, int n, int max_new, const std::vector<int32_t> & stop,
                            qz_emit_fn emit, void * user, qz_gen_stats & st);
};

// ---- implementation (header-only: qwen35_device.hip is a single-TU include) ----

#include <algorithm>
#include <chrono>


#include <algorithm>
#include <chrono>

// K / V arena pages for `steps` positions, trunk and MTP layer, and the bytes both
// take per card. The preflight sizes the load from the same numbers.
inline int qz_kv_pages(int steps) { return (steps + QZ_TMAX + 63) / 64 + 1; }
inline int qz_kv_pages_mtp(int steps) { return (steps + 2 * QZ_TMAX + 63) / 64 + 1; }
inline size_t qz_kv_bytes(int steps, int n_attn = 16) {
    (void) n_attn;   // the pool holds every layer buffer in each page (QZ_KV_SUB)
    return (size_t) (qz_kv_pages_mtp(steps) + 1) * QZ_KV_SUB * g2_HKV * BLKPOS * HD * 2;   // + the sink page
}

inline int qz_engine::init(const char * path, int steps_, int slot_t_, int adapt_slack_) {
    slot_t = slot_t_;
    adapt_slack = adapt_slack_;
    steps = steps_;

    qz_gguf g;
    if (!g.open(path)) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    if (!hp.load(g)) { fprintf(stderr, "not a qwen35 model\n"); return 1; }
    sam.ncard = QZ_NC;
    if (hp.d_model != D || hp.n_head != HQ || hp.n_kv != HKV || hp.head_dim != HD ||
        hp.q_dim != AQ || hp.n_ff != FF || hp.n_layer != 64 || hp.n_attn != 16 || hp.n_recr != 48 ||
        hp.n_vocab % 64 != 0) {
        fprintf(stderr, "model shape differs from the hardcoded trunk\n");
        return 1;
    }
    n_vocab = hp.n_vocab;
    n_layer = hp.n_layer;
    hrows = n_vocab / QZ_NC;
    eps = -1.f;
    {
        const int64_t id = g.key("qwen35.attention.layer_norm_rms_epsilon");
        if (id >= 0) eps = gguf_get_val_f32(g.ctx, id);
    }
    if (eps < 0) eps = 1e-6f;
    printf("engine: eps %g, %d layers, vocab %d (%d per card), steps %d\n",
           eps, n_layer, n_vocab, hrows, steps);

    if (qz_ncard != QZ_NC) { fprintf(stderr, "engine: built for %d cards, QZ_TP=%d\n", QZ_NC, qz_ncard); return 1; }
    if (!qz_peer_enable()) return 1;
    // every card runs the same grid (block b waits for block b of the others): one block per
    // CU of the smallest card, at most 60, with the push stage sized to its slabs per block
    grid = 60;
    for (int c = 0; c < QZ_NC; c++) grid = std::min(grid, qz_card_ncu(c));
    if (grid < 8) { fprintf(stderr, "engine: %d CUs per card is too few\n", grid); return 1; }
    xstage = std::max(QZ_XSLAB, (D / 32 + grid - 1) / grid) * QZ_TMAX * 32 * 4;
    if (grid != 60) printf("engine: persistent grid %d blocks per card\n", grid);

    const int n_pages = qz_kv_pages(steps);
    const int n_pages_m = qz_kv_pages_mtp(steps);
    for (int c = 0; c < QZ_NC; c++) {
        qz_card & K = C[c];
        K.dev = qz_dev_of(c);
        qz_mem_scope mem_target("target");
        K.ld.slice = qz_tp_slice;
        // The token embedding is read a few rows at a time (a row per decode step, a chunk's
        // rows per prefill GEMM, the drafter's 16), so it lives once in pinned host memory
        // and every card reads it over PCIe: 1.35 GB less VRAM per card. QZ_EMB_VRAM=1 keeps
        // a copy on each card.
        const bool emb_host = qz_host_once(K.ld, c, "token_embd.weight");
        if (!K.ld.load(path, g, qz_dev_of(c), c)) { fprintf(stderr, "card %d load failed\n", c); return 1; }
        if (emb_host && c > 0 && !qz_host_share(K.ld, C[0].ld, "token_embd.weight")) { fprintf(stderr, "missing embedding\n"); return 1; }
        printf("card %d: weights %.2f GB in %.1f s, %.2f GB free%s\n", c, K.ld.need_bytes / 1e9, K.ld.load_seconds, K.ld.free_after / 1e9,
               emb_host && c == 0 ? "; embedding in host memory" : "");
        CHECK(hipSetDevice(qz_dev_of(c)));
        CHECK(qz_card_stream(c, &K.st));
        auto find2 = [&](int il, const char * suf) -> const qz_dev_tensor & {
            char name[64];
            snprintf(name, sizeof(name), "blk.%d.%s", il, suf);
            const int64_t i = K.ld.find(name);
            if (i < 0) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
            return K.ld.ts[i];
        };
        auto fz = [&](void ** p, size_t b) { CHECK(qz_dmalloc(p, b)); CHECK(hipMemset(*p, 0, b)); };
        qz_mem_scope mem_cycle("cycle");
        CHECK(qz_dmalloc(&K.bst, sizeof(qz_barrier_state)));
        CHECK(hipMemset(K.bst, 0, sizeof(qz_barrier_state)));
        CHECK(qz_dmalloc(&K.bst_m, sizeof(qz_barrier_state)));
        CHECK(hipMemset(K.bst_m, 0, sizeof(qz_barrier_state)));
        qz_trunk_args & A = K.A;
        fz((void **) &A.x_rows, (size_t) QZ_TMAX * 2 * D * 4);
        fz((void **) &A.y_core, (size_t) QZ_TMAX * D * 4);
        fz((void **) &A.y_g, (size_t) QZ_TMAX * FF * 4);
        fz((void **) &A.y_u, (size_t) QZ_TMAX * FF * 4);
        fz((void **) &A.y_ffn, (size_t) QZ_TMAX * D * 4);
        fz((void **) &A.pl_vals, (size_t) QZ_TMAX * G);
        fz((void **) &A.pl_scal, (size_t) QZ_TMAX * (G / 32) * 4);
        fz((void **) &A.ffn_q, (size_t) QZ_TMAX * FF);
        fz((void **) &A.ffn_sc, (size_t) QZ_TMAX * (FF / 32) * 4);
        fz((void **) &A.nq_vals, (size_t) QZ_TMAX * D);
        fz((void **) &A.nq_scal, (size_t) QZ_TMAX * (D / 32) * 4);
        fz((void **) &A.y_gate, (size_t) QZ_TMAX * G * 4);
        fz((void **) &A.y_q, (size_t) QZ_TMAX * AQ * 4);
        fz((void **) &A.y_k, (size_t) QZ_TMAX * AKV * 4);
        fz((void **) &A.y_v, (size_t) QZ_TMAX * AKV * 4);
        fz((void **) &A.q_f16, (size_t) QZ_TMAX * HQ * HD * 2);
        {
            const size_t pmb = (size_t) QZ_TMAX * HQ * FL9_NS * 4, pab = pmb * HD;   // fl9c partials
            K.scr_bytes = std::max(qz_scr_size({ pmb, pmb, pab }), scratch_min);
            {
                qz_mem_scope mem_scr("scratch");
                fz((void **) &K.scr, K.scr_bytes);
            }
            if (!K.scr_carve({ { (void **) &A.pm, pmb }, { (void **) &A.pl, pmb }, { (void **) &A.pacc, pab } })) {
                fprintf(stderr, "card %d: cycle partials do not fit the scratch\n", c);
                return 1;
            }
        }
        fz((void **) &A.o_preg, (size_t) QZ_TMAX * HQ * HD * 4);
        fz((void **) &A.y_head, (size_t) QZ_TMAX * hrows * 4);
        fz((void **) &A.out_tok, QZ_TMAX * 4);
        fz((void **) &A.h_nextn, (size_t) QZ_TMAX * D * 4);
        fz((void **) &A.mtp_h, (size_t) QZ_TMAX * D * 4);
        fz((void **) &A.cat_vals, (size_t) QZ_TMAX * 2 * D);
        fz((void **) &A.cat_scal, (size_t) QZ_TMAX * (2 * D / 32) * 4);
        fz((void **) &A.mtp_yhead, (size_t) QZ_TMAX * hrows * 4);
        fz((void **) &A.y_part, (size_t) QZ_TMAX * D * 4);
        // persistent state, card-local geometry
        fz((void **) &K.dn_all, (size_t) hp.n_recr * g2_HV * S * S * 4);
        fz((void **) &K.cs_all, (size_t) hp.n_recr * 3 * g2_CCH * 4);
        fz((void **) &K.ring_all, (size_t) hp.n_recr * 2 * g2_RING_PAR * 4);
        fz((void **) &K.ctl_d, 8 * sizeof(int));
        if (c == 0) {
            CHECK(hipHostMalloc(&K.ctl_h, 8 * sizeof(int)));
            CHECK(hipHostMalloc(&mtp_q_h, (size_t) (QZ_TMAX - 1) * QZ_MTP_TOPK * sizeof(float2)));
        }
        fz((void **) &K.topk_d, (size_t) QZ_TMAX * QZ_TOPK_NB * QZ_TOPK * sizeof(float2));
        // the sampled MTP drafts' q tables and cross-card top-K mailbox
        fz((void **) &K.mtp_q_d, (size_t) (QZ_TMAX - 1) * QZ_MTP_TOPK * sizeof(float2));
        CHECK(qz_xalloc((void **) &K.mtp_tk_d, (size_t) (QZ_NC - 1) * 4 * QZ_MTP_TOPK * 4, c, "mtp_tk"));
        A.mtp_q = K.mtp_q_d;
        A.mtp_tk_mine = K.mtp_tk_d;
        A.mtp_invT = 0.f;
        // one KV pool of physical pages (qwen35_hparams.h): buffer b of a page sits at
        // subpage b, K of attention layer a at a, V at 16 + a, the MTP pair at 32, 33
        (void) n_pages;
        K.pool_pages = n_pages_m + 1;   // plus the page unmapped table entries point at
        K.sub_rows = (size_t) g2_HKV * BLKPOS * HD;
        K.arena_rows = K.mtp_arena_rows = (size_t) K.pool_pages * K.sub_rows;   // per buffer, as before
        if (K.pool_pages > QZ_PTAB_MAX) { fprintf(stderr, "engine: %d KV pages, the page table holds %d\n", K.pool_pages, QZ_PTAB_MAX); return 1; }
        {
            qz_mem_scope mem_kv("kv");
            fz((void **) &K.kv_pool, (size_t) K.pool_pages * QZ_KV_SUB * K.sub_rows * 2);
        }
        K.kvk.resize(hp.n_attn); K.kvv.resize(hp.n_attn);
        for (int a = 0; a < hp.n_attn; a++) {
            K.kvk[a] = K.kv_pool + (size_t) a * K.sub_rows;
            K.kvv[a] = K.kv_pool + (size_t) (16 + a) * K.sub_rows;
        }
        K.kvk_m = K.kv_pool + (size_t) 32 * K.sub_rows;
        K.kvv_m = K.kv_pool + (size_t) 33 * K.sub_rows;
        {   // the identity page table: logical page i is physical page i
            std::vector<int> id(QZ_PTAB_MAX);
            for (int i = 0; i < QZ_PTAB_MAX; i++) id[i] = i * QZ_KV_SUB;
            CHECK(hipGetSymbolAddress((void **) &K.ptab_d, HIP_SYMBOL(qz_ptab)));
            CHECK(hipMemcpy(K.ptab_d, id.data(), id.size() * sizeof(int), hipMemcpyHostToDevice));
            if (c == 0) ptab_h = id;
        }
        // exchange: inbox data, checksums, head-merge pairs, flag on its own line
        CHECK(K.x.alloc(QZ_TMAX, D, c, QZ_NC - 1));

        std::vector<qz_trunk_w> wh(n_layer);
        int nr = 0, na = 0;
        for (int il = 0; il < n_layer; il++) {
            qz_trunk_w & W = wh[il];
            W = {};
            W.recr = hp.is_recr(il) ? 1 : 0;
            auto q8 = [&](const char * suf, const char *& v, const __half *& s) {
                const qz_dev_tensor & t = find2(il, suf);
                v = (const char *) t.vals; s = (const __half *) t.scal;
            };
            W.attn_norm = (const float *) find2(il, "attn_norm.weight").vals;
            W.post_norm = (const float *) find2(il, "post_attention_norm.weight").vals;
            q8("ffn_gate.weight", W.fg_vals, W.fg_scal);
            q8("ffn_up.weight", W.fu_vals, W.fu_scal);
            q8("ffn_down.weight", W.fd_vals, W.fd_scal);
            if (W.recr) {
                q8("attn_qkv.weight", W.qkv_vals, W.qkv_scal);
                q8("attn_gate.weight", W.gat_vals, W.gat_scal);
                q8("ssm_beta.weight", W.bet_vals, W.bet_scal);
                q8("ssm_alpha.weight", W.alp_vals, W.alp_scal);
                q8("ssm_out.weight", W.out_vals, W.out_scal);
                W.conv1d = (const float *) find2(il, "ssm_conv1d.weight").vals;
                W.dt_bias = (const float *) find2(il, "ssm_dt.bias").vals;
                W.ssm_a = (const float *) find2(il, "ssm_a").vals;
                W.ssm_norm_w = (const float *) find2(il, "ssm_norm.weight").vals;
                W.dn_state = K.dn_all + (size_t) nr * g2_HV * S * S;
                W.conv_state = K.cs_all + (size_t) nr * 3 * g2_CCH;
                W.ring = K.ring_all + (size_t) nr * 2 * g2_RING_PAR;
                nr++;
            } else {
                q8("attn_q.weight", W.q_vals, W.q_scal);
                q8("attn_k.weight", W.k_vals, W.k_scal);
                q8("attn_v.weight", W.v_vals, W.v_scal);
                q8("attn_output.weight", W.out_vals, W.out_scal);
                W.q_norm_w = (const float *) find2(il, "attn_q_norm.weight").vals;
                W.k_norm_w = (const float *) find2(il, "attn_k_norm.weight").vals;
                W.kv_k = K.kvk[na];
                W.kv_v = K.kvv[na];
                na++;
            }
        }
        if (nr != hp.n_recr || na != hp.n_attn) { fprintf(stderr, "layer kind count mismatch\n"); return 1; }
        qz_trunk_w * w_d;
        CHECK(qz_dmalloc(&w_d, sizeof(qz_trunk_w) * n_layer));
        CHECK(hipMemcpy(w_d, wh.data(), sizeof(qz_trunk_w) * n_layer, hipMemcpyHostToDevice));
        K.wh = wh;

        qz_mtp_w mw = {};
        {
            const int il = n_layer;
            auto q8 = [&](const char * suf, const char *& v, const __half *& s) {
                const qz_dev_tensor & t = find2(il, suf);
                v = (const char *) t.vals; s = (const __half *) t.scal;
            };
            mw.L.recr = 0;
            mw.L.attn_norm = (const float *) find2(il, "attn_norm.weight").vals;
            mw.L.post_norm = (const float *) find2(il, "post_attention_norm.weight").vals;
            q8("ffn_gate.weight", mw.L.fg_vals, mw.L.fg_scal);
            q8("ffn_up.weight", mw.L.fu_vals, mw.L.fu_scal);
            q8("ffn_down.weight", mw.L.fd_vals, mw.L.fd_scal);
            q8("attn_q.weight", mw.L.q_vals, mw.L.q_scal);
            q8("attn_k.weight", mw.L.k_vals, mw.L.k_scal);
            q8("attn_v.weight", mw.L.v_vals, mw.L.v_scal);
            q8("attn_output.weight", mw.L.out_vals, mw.L.out_scal);
            mw.L.q_norm_w = (const float *) find2(il, "attn_q_norm.weight").vals;
            mw.L.k_norm_w = (const float *) find2(il, "attn_k_norm.weight").vals;
            q8("nextn.eh_proj.weight", mw.eh_vals, mw.eh_scal);
            mw.enorm = (const float *) find2(il, "nextn.enorm.weight").vals;
            mw.hnorm = (const float *) find2(il, "nextn.hnorm.weight").vals;
            mw.shnorm = (const float *) find2(il, "nextn.shared_head_norm.weight").vals;
            mw.L.kv_k = K.kvk_m;
            mw.L.kv_v = K.kvv_m;
        }
        CHECK(qz_dmalloc(&K.m_d, sizeof(qz_mtp_w)));
        CHECK(hipMemcpy(K.m_d, &mw, sizeof(qz_mtp_w), hipMemcpyHostToDevice));
        K.mw = mw;

        const int64_t emb_i = K.ld.find("token_embd.weight"), outn_i = K.ld.find("output_norm.weight"),
                      head_i = K.ld.find("output.weight");
        if (emb_i < 0 || outn_i < 0 || head_i < 0) { fprintf(stderr, "missing embedding, output norm or untied head\n"); return 1; }
        if (K.ld.ts[head_i].ne1 != hrows) { fprintf(stderr, "head slice rows %" PRId64 " != %d\n", K.ld.ts[head_i].ne1, hrows); return 1; }
        A.emb_vals = (const int *) K.ld.ts[emb_i].vals;
        A.emb_scal = (const __half *) K.ld.ts[emb_i].scal;
        A.out_norm = (const float *) K.ld.ts[outn_i].vals;
        A.hd_vals = (const char *) K.ld.ts[head_i].vals;
        A.hd_scal = (const __half *) K.ld.ts[head_i].scal;
        A.w = w_d;
        A.ctl = K.ctl_d;
        A.mtp = nullptr;
        A.n_layer = n_layer; A.eps = eps;
        A.tp_card = c; A.hrows = hrows;
        A.xin_mine = K.x.xin; A.xhm_mine = K.x.xhm; A.xflag_mine = K.x.xflag;
        A.xseq = K.x.xseq; A.xerr = K.x.xerr;
#ifdef QZ_PROF
        if (c == 0) {
            fz((void **) &A.prof, 64 * sizeof(uint64_t));
            CHECK(hipEventCreate(&K.prof_ev0));
            CHECK(hipEventCreate(&K.prof_ev_mem));
            CHECK(hipEventCreate(&K.prof_ev1));
            CHECK(hipEventCreate(&K.prof_ev_mtp));
        }
#endif

        // dynamic LDS opt-in per device
        const int xs_b = xstage;            // the push stage beyond the cycle's LDS
        const int sm1 = (int) qz_cycle_smem<1>() + xs_b, sm2 = (int) qz_cycle_smem<2>() + xs_b, sm3 = (int) qz_cycle_smem<3>() + xs_b, sm4 = (int) qz_cycle_smem<4>() + xs_b;
        CHECK(hipFuncSetAttribute((const void *) qz_cycle<1>, hipFuncAttributeMaxDynamicSharedMemorySize, sm1));
        CHECK(hipFuncSetAttribute((const void *) qz_cycle<2>, hipFuncAttributeMaxDynamicSharedMemorySize, sm2));
        CHECK(hipFuncSetAttribute((const void *) qz_cycle<3>, hipFuncAttributeMaxDynamicSharedMemorySize, sm3));
        CHECK(hipFuncSetAttribute((const void *) qz_cycle<4>, hipFuncAttributeMaxDynamicSharedMemorySize, sm4));
        CHECK(hipFuncSetAttribute((const void *) qz_mtp<3>, hipFuncAttributeMaxDynamicSharedMemorySize, sm3));
        CHECK(hipFuncSetAttribute((const void *) qz_mtp<4>, hipFuncAttributeMaxDynamicSharedMemorySize, sm4));
        CHECK(hipFuncSetAttribute((const void *) qz_mtp_cu_nh<1>, hipFuncAttributeMaxDynamicSharedMemorySize, sm1));
        CHECK(hipFuncSetAttribute((const void *) qz_mtp_cu_nh<2>, hipFuncAttributeMaxDynamicSharedMemorySize, sm2));
        CHECK(hipFuncSetAttribute((const void *) qz_mtp_cu_nh<3>, hipFuncAttributeMaxDynamicSharedMemorySize, sm3));
        CHECK(hipFuncSetAttribute((const void *) qz_mtp_cu_nh<4>, hipFuncAttributeMaxDynamicSharedMemorySize, sm4));
        CHECK(hipFuncSetAttribute((const void *) qz_mtp_batch_d<2>, hipFuncAttributeMaxDynamicSharedMemorySize, sm2));
        CHECK(hipFuncSetAttribute((const void *) qz_mtp_batch_d<3>, hipFuncAttributeMaxDynamicSharedMemorySize, sm3));
        // the grid barrier needs all its blocks resident, so check every specialization
        {
            const qz_resident_kernel ks[] = {
                {(const void *) qz_cycle<1>, sm1, "qz_cycle<1>"}, {(const void *) qz_cycle<2>, sm2, "qz_cycle<2>"},
                {(const void *) qz_cycle<3>, sm3, "qz_cycle<3>"}, {(const void *) qz_cycle<4>, sm4, "qz_cycle<4>"},
                {(const void *) qz_mtp<3>, sm3, "qz_mtp<3>"}, {(const void *) qz_mtp<4>, sm4, "qz_mtp<4>"},
                {(const void *) qz_mtp_cu_nh<1>, sm1, "qz_mtp_cu_nh<1>"}, {(const void *) qz_mtp_cu_nh<2>, sm2, "qz_mtp_cu_nh<2>"},
                {(const void *) qz_mtp_cu_nh<3>, sm3, "qz_mtp_cu_nh<3>"}, {(const void *) qz_mtp_cu_nh<4>, sm4, "qz_mtp_cu_nh<4>"},
                {(const void *) qz_mtp_batch_d<2>, sm2, "qz_mtp_batch_d<2>"}, {(const void *) qz_mtp_batch_d<3>, sm3, "qz_mtp_batch_d<3>"}};
            if (!qz_resident(qz_dev_of(c), ks, (int) (sizeof(ks) / sizeof(ks[0])), grid, 512)) return 1;
        }
    }
    for (int c = 0; c < QZ_NC; c++)
        for (int k = 1; k < QZ_NC; k++) {
            const qz_xbufs & P = C[qz_xpeer(QZ_NC, c, k)].x;
            const int sl = qz_xslot_in_peer(QZ_NC, k);
            C[c].A.xin_px[k - 1] = P.xin + sl * P.xin_slot;
            C[c].A.xhm_px[k - 1] = P.xhm + sl * P.xhm_slot;
            C[c].A.xflag_px[k - 1] = P.xflag + sl * P.xflag_slot;
            C[c].A.mtp_tk_px[k - 1] = C[qz_xpeer(QZ_NC, c, k)].mtp_tk_d + (size_t) sl * (4 * QZ_MTP_TOPK);
        }
    {
        hipFuncAttributes fa;
        CHECK(hipSetDevice(qz_dev_of(0)));
        CHECK(hipFuncGetAttributes(&fa, (const void *) qz_cycle<3>));
        printf("qz_cycle<3> regs %d, scratch %zu B, smem %.1f KB; ", fa.numRegs, fa.localSizeBytes, qz_cycle_smem<3>() / 1024.0);
        CHECK(hipFuncGetAttributes(&fa, (const void *) qz_mtp<3>));
        printf("qz_mtp<3> regs %d, scratch %zu B\n", fa.numRegs, fa.localSizeBytes);
        CHECK(hipFuncGetAttributes(&fa, (const void *) qz_cycle<1>));
        printf("qz_cycle<1> regs %d, scratch %zu B\n", fa.numRegs, fa.localSizeBytes);
    }
    printf("loaded\n");
    return 0;
}

// ---- paired launch helpers (one host thread, both cards, own streams) ----

inline void qz_engine::put(qz_card & K) {
    qz_trunk_args & A = K.A;
    memcpy(A.toks, H.toks, sizeof(A.toks));
    A.pos = H.pos; A.cycle = H.cycle; A.verify = H.verify; A.mtp_t = H.mtp_t;
    A.mtp = H_mtp ? K.m_d : nullptr;
    // qz_mtp's drafts: greedy argmax at temp <= 0, else the head top-K's softmax
    A.mtp_invT = H_mtp && sam.smp && sam.smp->temp > 0.f ? 1.f / sam.smp->temp : 0.f;
}

inline void qz_engine::launch_cyc(int T) {
    for (int c = 0; c < QZ_NC; c++) {
        qz_card & K = C[c];
        CHECK(hipSetDevice(qz_dev_of(c)));
        put(K);
#ifdef QZ_PROF
        if (c == 0) {
            CHECK(hipEventRecord(K.prof_ev0, K.st));
            CHECK(hipEventRecord(K.prof_ev_mem, K.st));
        }
#endif
        switch (T) {
            case 1: hipLaunchKernelGGL((qz_cycle<1>), dim3(grid), dim3(512), qz_cycle_smem<1>() + xstage, K.st, K.bst, K.A); break;
            case 2: hipLaunchKernelGGL((qz_cycle<2>), dim3(grid), dim3(512), qz_cycle_smem<2>() + xstage, K.st, K.bst, K.A); break;
            case 3: hipLaunchKernelGGL((qz_cycle<3>), dim3(grid), dim3(512), qz_cycle_smem<3>() + xstage, K.st, K.bst, K.A); break;
            default: hipLaunchKernelGGL((qz_cycle<4>), dim3(grid), dim3(512), qz_cycle_smem<4>() + xstage, K.st, K.bst, K.A); break;
        }
        CHECK(hipGetLastError());
#ifdef QZ_PROF
        if (c == 0) CHECK(hipEventRecord(K.prof_ev1, K.st));
#endif
    }
    n_launch++;
    CHECK(hipSetDevice(qz_dev_of(0)));
}

inline void qz_engine::launch_mtp(int T) {
    // sampled drafts: the per-step uniforms ride by value in K.A (the same draw on every
    // card), and its q tables come back after it, ready for the next round's sampled_verify.
    // No host round trip between the chained draft steps.
    const bool qs = H_mtp && sam.smp && sam.smp->temp > 0.f;
    float u[QZ_TMAX] = {};
    if (qs) {
        std::uniform_real_distribution<float> u01(0.f, 1.f);
        for (int i = 0; i < T - 1; i++) u[i] = u01(mtp_rng);
    }
    for (int c = 0; c < QZ_NC; c++) {
        qz_card & K = C[c];
        CHECK(hipSetDevice(qz_dev_of(c)));
        put(K);
        memcpy(K.A.mtp_u, u, sizeof(u));
        if (T == 4) hipLaunchKernelGGL((qz_mtp<4>), dim3(grid), dim3(512), qz_cycle_smem<4>() + xstage, K.st, K.bst_m, K.A);
        else        hipLaunchKernelGGL((qz_mtp<3>), dim3(grid), dim3(512), qz_cycle_smem<3>() + xstage, K.st, K.bst_m, K.A);
        CHECK(hipGetLastError());
#ifdef QZ_PROF
        if (c == 0) CHECK(hipEventRecord(K.prof_ev_mtp, K.st));
#endif
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    if (qs) CHECK(hipMemcpyAsync(mtp_q_h, C[0].mtp_q_d,
                                 (size_t) (QZ_TMAX - 1) * QZ_MTP_TOPK * sizeof(float2),
                                 hipMemcpyDeviceToHost, C[0].st));
    n_launch++;
}

inline void qz_engine::sync2() {
    for (int c = 0; c < QZ_NC; c++) { CHECK(hipSetDevice(qz_dev_of(c))); CHECK(hipStreamSynchronize(C[c].st)); }
    CHECK(hipSetDevice(qz_dev_of(0)));
    for (int c = 0; c < QZ_NC; c++) qz_xerr_check(c, C[c].x.xerr, n_launch);
}

inline void qz_engine::reset_state() {
    cyc = 0;
    for (int c = 0; c < QZ_NC; c++) {
        qz_card & K = C[c];
        CHECK(hipSetDevice(qz_dev_of(c)));
        CHECK(hipMemset(K.dn_all, 0, (size_t) hp.n_recr * g2_HV * S * S * 4));
        CHECK(hipMemset(K.cs_all, 0, (size_t) hp.n_recr * 3 * g2_CCH * 4));
        CHECK(hipMemset(K.ring_all, 0, (size_t) hp.n_recr * 2 * g2_RING_PAR * 4));
        CHECK(hipMemset(K.ctl_d, 0, 8 * sizeof(int)));
        CHECK(hipMemset(K.bst, 0, sizeof(qz_barrier_state)));
        CHECK(hipMemset(K.bst_m, 0, sizeof(qz_barrier_state)));
        if (!kv_keep) CHECK(hipMemset(K.kv_pool, 0, (size_t) K.pool_pages * QZ_KV_SUB * K.sub_rows * 2));
        CHECK(hipDeviceSynchronize());
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}

inline void qz_engine::commit_ring(int par, int n) {
    if (n < 1) return;
    const int lds = (int) sizeof(qz_dn_rows_lds<1>);
    for (int c = 0; c < QZ_NC; c++) {
        qz_card & K = C[c];
        CHECK(hipSetDevice(qz_dev_of(c)));
        for (int il = 0; il < n_layer; il++) {
            if (!K.wh[il].recr) continue;
            qz_cwin_commit<<<(g2_CCH + 255) / 256, 256, 0, K.st>>>(K.A, il, par, n);
            qz_dn_commit<<<dim3(g2_HV), dim3(512), lds, K.st>>>(K.A, il, par, n);
        }
        CHECK(hipGetLastError());
        CHECK(hipStreamSynchronize(K.st));
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}

inline bool qz_engine::emit_tokens(const int32_t * v, int n, int max_new,
                                   const std::vector<int32_t> & stop, qz_emit_fn emit, void * user,
                                   qz_gen_stats & st) {
    int k = 0;
    while (k < n && st.n_gen + k < max_new) {
        bool hit = false;
        for (int32_t s : stop) if (v[k] == s) { hit = true; break; }
        if (hit) { st.stop = 1; break; }
        k++;
    }
    if (k > 0 && emit && !emit(user, v, k)) st.stop = 3;
    st.n_gen += k;
    if (st.stop == 0 && st.n_gen >= max_new) st.stop = 0;
    return st.stop != 0 || st.n_gen >= max_new;
}

inline int qz_engine::step_plain(int pos, int32_t tok, int32_t & next, bool sample) {
    H_mtp = false;
    H.mtp_t = 0;
    H.verify = -1;
    H.toks[0] = tok;
    for (int t = 1; t < QZ_TMAX; t++) H.toks[t] = 0;
    H.pos = pos;
    H.cycle = cyc++;
    launch_cyc(1);
    if (sample && sam.smp) sampled_verify(1, false, pos);
    sync2();
    int ctl[8] = {};
    CHECK(hipMemcpy(ctl, C[0].ctl_d, 8 * sizeof(int), hipMemcpyDeviceToHost));
    if (ctl[0] != 0 || ctl[2] != pos + 1) return -1;
    next = ctl[1];
    return 0;
}

#ifdef QZ_PROF
static inline void qz_prof_dump(const char * tag, qz_card & K0, int nsteps,
                                double host_launch_ms, double gpu_mem_ms, double gpu_kern_ms,
                                double host_sync_ms, double host_xerr_ms, double host_ctl_ms, double wall_ms) {
    uint64_t p[64] = {};
    CHECK(hipSetDevice(qz_dev_of(0)));
    CHECK(hipMemcpy(p, K0.A.prof, sizeof(p), hipMemcpyDeviceToHost));
    const double cnt = p[43] ? (double) p[43] : 1.0;
    const double tot_ticks = p[42] ? (double) p[42] : 1.0;
    const double ms_per_tick = gpu_kern_ms / tot_ticks;
    fprintf(stderr, "\n=== QZ_PROF [%s] steps=%d prof_cnt=%.0f wall=%.3f ms/step ===\n", tag, nsteps, cnt, wall_ms / nsteps);
    fprintf(stderr, "  host_launch=%.3f  gpu_memset=%.3f  gpu_kern=%.3f  host_sync=%.3f  host_xerr=%.3f  host_ctl=%.3f ms/step\n",
            host_launch_ms / nsteps, gpu_mem_ms / nsteps, gpu_kern_ms / nsteps,
            host_sync_ms / nsteps, host_xerr_ms / nsteps, host_ctl_ms / nsteps);
    fprintf(stderr, "  tick_rate=%.3f MHz (tot_ticks/step=%.0f)\n", (tot_ticks / (gpu_kern_ms * 1e-3)) / 1e6, tot_ticks / cnt);
    struct row { int s; const char * name; double mb; };
    const row rows[] = {
        {0, "A_recr_work (48x)", 0}, {1, "A_recr_bar (48x)", 0}, {2, "A_recr_lds (48x)", 0},
        {3, "A_attn_work (16x)", 0}, {4, "A_attn_bar (16x)", 0}, {5, "A_attn_lds (16x)", 0},
        {6, "B_recr_qkv_conv (48x)", 48.0 * 5120 * 5120 * 1.0625 / 1e6},
        {7, "B_recr_gate (48x)", 48.0 * 3072 * 5120 * 1.0625 / 1e6},
        {8, "B_recr_bet_alp (48x)", 48.0 * 48 * 5120 * 1.0625 / 1e6},
        {9, "B_recr_bar (48x)", 0},
        {10, "B_attn_q (16x)", 16.0 * 6144 * 5120 * 1.0625 / 1e6},
        {11, "B_attn_kv (16x)", 16.0 * 1024 * 5120 * 1.0625 / 1e6},
        {12, "B_attn_bar (16x)", 0},
        {13, "D_recr_dn_rows (48x)", 48.0 * 24 * 128 * 128 * 4 * 2 / 1e6},
        {14, "D_recr_bar (48x)", 0},
        {15, "C_attn_norm_rope (16x)", 0}, {16, "C_attn_bar (16x)", 0},
        {17, "D_attn_fl9c_flash (16x)", 0}, {18, "D_attn_bar (16x)", 0},
        {19, "E_attn_fl9c_red (16x)", 0}, {20, "E_attn_bar (16x)", 0},
        {21, "F_core_out_gemv (64x)", 64.0 * 5120 * 3072 * 1.0625 / 1e6},
        {22, "F_core_out_push (64x)", 0}, {23, "F_core_out_xwait (64x)", 0},
        {24, "F_core_out_sum (64x)", 0}, {25, "F_core_out_bar (64x)", 0},
        {26, "G_post_norm_work (64x)", 0}, {27, "G_post_norm_bar (64x)", 0}, {28, "G_post_norm_lds (64x)", 0},
        {29, "HI_ffn_gu_gemv (64x)", 64.0 * 2 * 8704 * 5120 * 1.0625 / 1e6},
        {30, "HI_ffn_gu_bar (64x)", 0},
        {31, "J_ffn_down_gemv (64x)", 64.0 * 5120 * 8704 * 1.0625 / 1e6},
        {32, "J_ffn_down_push (64x)", 0}, {33, "J_ffn_down_xwait (64x)", 0},
        {34, "J_ffn_down_sum (64x)", 0}, {35, "J_ffn_down_bar (64x)", 0},
        {36, "Head_out_norm", 0},
        {37, "Head_lm_head_gemv", 124160.0 * 5120 * 1.0625 / 1e6},
        {38, "Head_lm_head_bar", 0},
        {39, "Head_argmax_loc", 0}, {40, "Head_argmax_bar", 0}, {41, "Head_argmax_xchg", 0},
    };
    double sum_ms = 0;
    for (const auto & r : rows) {
        const double ms = p[r.s] * ms_per_tick / cnt;
        sum_ms += ms;
        if (r.mb > 0)
            fprintf(stderr, "  %-24s %7.3f ms (%5.1f%%)  %7.1f MB -> %6.1f GB/s\n", r.name, ms, 100.0 * ms / (gpu_kern_ms / nsteps), r.mb, r.mb / ms);
        else
            fprintf(stderr, "  %-24s %7.3f ms (%5.1f%%)\n", r.name, ms, 100.0 * ms / (gpu_kern_ms / nsteps));
    }
    fprintf(stderr, "  SUM                      %7.3f ms (tot=%.3f ms)\n", sum_ms, gpu_kern_ms / nsteps);
}
#endif

inline int qz_engine::decode_plain(int & pos, int32_t & anchor, int max_new,
                                   const std::vector<int32_t> & stop, qz_emit_fn emit, void * user,
                                   qz_gen_stats * out) {
    qz_gen_stats st;
    if (max_new < 0 || pos < 0 || pos + max_new > max_ctx()) {
        st.stop = -1; if (out) *out = st; return -1;
    }
    using clk = std::chrono::steady_clock;
#ifdef QZ_PROF
    CHECK(hipSetDevice(qz_dev_of(0)));
    CHECK(hipMemset(C[0].A.prof, 0, 64 * sizeof(uint64_t)));
    double p_launch = 0, p_mem = 0, p_kern = 0, p_sync = 0, p_xerr = 0, p_ctl = 0;
#endif
    const auto t0 = clk::now();
    tail.clear();
    tail.src = 1;   // plain commits every fed row at once: nothing pending at the end
    sw_pend.clear();
    bool done = max_new == 0;
    while (!done) {
        const auto tr0 = clk::now();
        if (abort_flag) { st.stop = 2; break; }
        if (yflag && yflag->load()) { st.stop = 5; break; }   // stage B yield: end like max_new
        if (pos + 1 + 2 * QZ_TMAX > steps) { st.stop = 0; break; }   // arena full: end like max_new
        int32_t next = 0;
#ifdef QZ_PROF
        {
            H_mtp = false; H.mtp_t = 0; H.verify = -1; H.toks[0] = anchor;
            for (int t = 1; t < QZ_TMAX; t++) H.toks[t] = 0;
            H.pos = pos; H.cycle = cyc++;
            const auto ta = clk::now();
            launch_cyc(1);
            if (!sam.smp) CHECK(hipMemcpyAsync(C[0].ctl_h, C[0].ctl_d, 3 * sizeof(int), hipMemcpyDeviceToHost, C[0].st));
            const auto tb = clk::now();
            if (sam.smp) {
                sampled_verify(1, false, pos);
                for (int c = 0; c < QZ_NC; c++) { CHECK(hipSetDevice(qz_dev_of(c))); CHECK(hipStreamSynchronize(C[c].st)); }
                CHECK(hipSetDevice(qz_dev_of(0)));
            } else {
                CHECK(hipStreamSynchronize(C[0].st));
            }
            const auto tc = clk::now();
            if ((st.decode_cycles & 31) == 31)
                for (int c = 0; c < QZ_NC; c++) qz_xerr_check(c, C[c].x.xerr, n_launch);
            const auto td = clk::now();
            int ctl0, ctl1, ctl2;
            if (sam.smp) {
                int ctl[8] = {};
                CHECK(hipMemcpy(ctl, C[0].ctl_d, 3 * sizeof(int), hipMemcpyDeviceToHost));
                ctl0 = ctl[0]; ctl1 = ctl[1]; ctl2 = ctl[2];
            } else {
                ctl0 = C[0].ctl_h[0]; ctl1 = C[0].ctl_h[1]; ctl2 = C[0].ctl_h[2];
            }
            const auto te = clk::now();
            float em = 0, ek = 0;
            CHECK(hipEventElapsedTime(&em, C[0].prof_ev0, C[0].prof_ev_mem));
            CHECK(hipEventElapsedTime(&ek, C[0].prof_ev_mem, C[0].prof_ev1));
            auto dms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
            p_launch += dms(ta, tb); p_mem += em; p_kern += ek; p_sync += dms(tb, tc); p_xerr += dms(tc, td); p_ctl += dms(td, te);
            if (ctl0 != 0 || ctl2 != pos + 1) { st.stop = -1; break; }
            next = ctl1;
        }
#else
        if (sam.smp) {
            if (step_plain(pos, anchor, next, true) != 0) { st.stop = -1; break; }
        } else {
            H_mtp = false; H.mtp_t = 0; H.verify = -1; H.toks[0] = anchor;
            for (int t = 1; t < QZ_TMAX; t++) H.toks[t] = 0;
            H.pos = pos; H.cycle = cyc++;
            launch_cyc(1);
            CHECK(hipMemcpyAsync(C[0].ctl_h, C[0].ctl_d, 3 * sizeof(int), hipMemcpyDeviceToHost, C[0].st));
            CHECK(hipStreamSynchronize(C[0].st));
            if ((st.decode_cycles & 31) == 31)
                for (int c = 0; c < QZ_NC; c++) qz_xerr_check(c, C[c].x.xerr, n_launch);
            if (C[0].ctl_h[0] != 0 || C[0].ctl_h[2] != pos + 1) { st.stop = -1; break; }
            next = C[0].ctl_h[1];
        }
#endif
        st.decode_cycles++;
        st.decode_tok++;
        done = emit_tokens(&next, 1, max_new, stop, emit, user, st);
        if (st.stop == 1) tail.stop = next;   // the stop id, for the decode-end snapshot
        if (qz_rlog_on()) {
            const double dt_ms = std::chrono::duration<double, std::milli>(clk::now() - tr0).count();
            qz_rlog_round(pos, "plain", 1, 1, dt_ms, &next, 1);
        }
        sw_pc = pos;
        sw_pend = { anchor, next };
        const int step_pos = pos;
        pos++;
        anchor = next;
        if (!done && kv_grow && !kv_grow(pos)) { st.stop = -1; break; }
        if (!done && sw_hook && sw_hook(step_pos, 1)) { st.stop = 4; break; }
    }
    if (!sam.smp && st.decode_cycles > 0) sync2();
    st.decode_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
#ifdef QZ_PROF
    if (st.decode_cycles > 0)
        qz_prof_dump("plain T=1", C[0], st.decode_cycles, p_launch, p_mem, p_kern, p_sync, p_xerr, p_ctl, st.decode_ms);
#endif
    if (out) *out = st;
    return st.stop < 0 ? -1 : 0;
}

inline int qz_engine::generate(const std::vector<int32_t> & prompt_in, int max_new,
                               const std::vector<int32_t> & stop, qz_emit_fn emit, void * user,
                               qz_gen_stats * out, int pos0, const qz_resume * res) {
    qz_gen_stats st;
    // positions pos0 .. pos0 + size - 1; prompt[p] indexes absolute positions
    struct { const std::vector<int32_t> & v; int o; int32_t operator[](int p) const { return v[p - o]; } } prompt{prompt_in, pos0};
    const int P = pos0 + (int) prompt_in.size();
    st.n_prompt = (int) prompt_in.size();
    if (max_new < 0 || (res ? res->pos + max_new > max_ctx()
                            : (prompt_in.empty() || pos0 < 0 || P + max_new > max_ctx()))) {
        st.stop = -1; if (out) *out = st; return -1;
    }
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    tail.clear();
    const int TF = slot_t ? slot_t : 3;          // forced chunk rows
    int ctl[8] = {};
    // resume: the trunk and MTP's K/V are already up to res->pos, and ctl holds MTP's
    // drafts of the positions after the anchor
    if (res) {
        CHECK(hipSetDevice(qz_dev_of(0)));
        CHECK(hipMemcpy(ctl, C[0].ctl_d, 8 * sizeof(int), hipMemcpyDeviceToHost));
    } else if (pos0 == 0) reset_state();
    H_mtp = true;
    H.mtp_t = 0;
    int pos = res ? res->pos : pos0;
    // prefill: forced chunks; the last chunk's ctl[1] holds the token after the prompt
    while (!res && pos < P) {
        if (abort_flag) { st.stop = 2; break; }      // qz_abort: between chunks
        const int r = std::min(TF, P - pos);
        const bool last = pos + r == P;
        for (int t = 0; t < QZ_TMAX; t++) H.toks[t] = t < r ? prompt[pos + t] : 0;
        H.verify = 0;
        H.pos = pos; H.cycle = cyc++;
        // the last chunk's qz_mtp drafts the first decode cycle; earlier chunks only need
        // the MTP K/V catch-up
        H.mtp_t = slot_t ? 0 : (last ? -(r + 8 * adapt_slack) : 3);
        launch_cyc(r);
        if (last && sam.smp) sampled_verify(r, false, pos);   // the first decode token, sampled
        if (!last)
            for (int c = 0; c < QZ_NC; c++) {
                CHECK(hipSetDevice(qz_dev_of(c)));
                CHECK(hipMemsetD32Async((hipDeviceptr_t)(C[c].ctl_d + 1), prompt[pos + r], 1, C[c].st));
            }
        CHECK(hipSetDevice(qz_dev_of(0)));
        launch_mtp(slot_t ? slot_t : (last ? 4 : 3));
        sync2();
        CHECK(hipMemcpy(ctl, C[0].ctl_d, 8 * sizeof(int), hipMemcpyDeviceToHost));
        st.prefill_cycles++;
        if (ctl[0] != r || ctl[2] != pos + r) { st.stop = -1; break; }
        pos += r;
    }
    st.prefill_ms = res ? 0.0 : std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    if (st.stop == 2) { H_mtp = false; H.mtp_t = 0; if (out) *out = st; return 0; }
    if (st.stop < 0) { H_mtp = false; H.mtp_t = 0; if (out) *out = st; return -1; }
    const auto t1 = clk::now();
#ifdef QZ_PROF
    CHECK(hipSetDevice(qz_dev_of(0)));
    CHECK(hipMemset(C[0].A.prof, 0, 64 * sizeof(uint64_t)));
    double mp_launch = 0, mp_mem = 0, mp_kern = 0, mp_mtp = 0, mp_sync = 0, mp_xerr = 0, mp_ctl = 0;
#endif
    // emit tokens of v while they fit under max_new, cut at the first stop id
    auto push = [&](const int32_t * v, int n) { return emit_tokens(v, n, max_new, stop, emit, user, st); };
    int TT = res ? res->TT : (slot_t ? slot_t : ctl[7]);
    if (TT < 3 || TT > 4) TT = 3;
    bool done = max_new == 0;
    if (res) {
        H.toks[0] = res->anchor;      // the switching round emitted it already
    } else {
        // the first generated token: the last chunk's bonus
        done = done || push(&ctl[1], 1);
        if (qz_rlog_on() && max_new > 0) qz_rlog_round(pos, "mtp", 1, 1, 0.0, &ctl[1], 1);
        H.toks[0] = ctl[1];
    }
    for (int i = 1; i < TT; i++) H.toks[i] = ctl[2 + i];
    while (!done) {
        const auto tr0 = clk::now();
        if (abort_flag) { st.stop = 2; break; }
        if (yflag && yflag->load()) { st.stop = 5; break; }   // stage B yield: end like max_new
        H.verify = 1;
        H.mtp_t = slot_t ? 0 : -(TT + 8 * adapt_slack);
        H.pos = pos; H.cycle = cyc++;
        if (pos + TT + 2 * QZ_TMAX > steps) { st.stop = 0; break; }   // arena full: end like max_new
#ifdef QZ_PROF
        const auto ta = clk::now();
#endif
        launch_cyc(TT);
#ifdef QZ_PROF
        const auto tb = clk::now();
#endif
        if (sam.smp) sampled_verify(TT, true, pos);
        launch_mtp(slot_t ? TT : 4);
#ifdef QZ_PROF
        if (!sam.smp) CHECK(hipMemcpyAsync(C[0].ctl_h, C[0].ctl_d, 8 * sizeof(int), hipMemcpyDeviceToHost, C[0].st));
        const auto tc0 = clk::now();
        if (sam.smp) {
            for (int c = 0; c < QZ_NC; c++) { CHECK(hipSetDevice(qz_dev_of(c))); CHECK(hipStreamSynchronize(C[c].st)); }
            CHECK(hipSetDevice(qz_dev_of(0)));
        } else {
            CHECK(hipStreamSynchronize(C[0].st));
        }
        const auto tc = clk::now();
        if ((st.decode_cycles & 15) == 15)
            for (int c = 0; c < QZ_NC; c++) qz_xerr_check(c, C[c].x.xerr, n_launch);
        const auto td = clk::now();
        if (sam.smp) CHECK(hipMemcpy(ctl, C[0].ctl_d, 8 * sizeof(int), hipMemcpyDeviceToHost));
        else         memcpy(ctl, C[0].ctl_h, 8 * sizeof(int));
        const auto te = clk::now();
        float em = 0, ek = 0, emtp = 0;
        CHECK(hipEventElapsedTime(&em, C[0].prof_ev0, C[0].prof_ev_mem));
        CHECK(hipEventElapsedTime(&ek, C[0].prof_ev_mem, C[0].prof_ev1));
        CHECK(hipEventElapsedTime(&emtp, C[0].prof_ev1, C[0].prof_ev_mtp));
        auto dms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        mp_launch += dms(ta, tb); mp_mem += em; mp_kern += ek; mp_mtp += emtp; mp_sync += dms(tc0, tc); mp_xerr += dms(tc, td); mp_ctl += dms(td, te);
#else
        if (sam.smp) {
            sync2();
            CHECK(hipMemcpy(ctl, C[0].ctl_d, 8 * sizeof(int), hipMemcpyDeviceToHost));
        } else {
            CHECK(hipMemcpyAsync(C[0].ctl_h, C[0].ctl_d, 8 * sizeof(int), hipMemcpyDeviceToHost, C[0].st));
            CHECK(hipStreamSynchronize(C[0].st));
            if ((st.decode_cycles & 15) == 15)
                for (int c = 0; c < QZ_NC; c++) qz_xerr_check(c, C[c].x.xerr, n_launch);
            memcpy(ctl, C[0].ctl_h, 8 * sizeof(int));
        }
#endif
        st.decode_cycles++;
        const int n_acc = ctl[0];
        if (n_acc < 1 || n_acc > TT || ctl[2] != pos + n_acc) { st.stop = -1; break; }
        // the round for commit_tail: its accepted rows sit in the replay ring until the
        // next round replays them, and the next round may never come
        tail.src = 1; tail.pos = pos; tail.n = n_acc; tail.par = H.cycle & 1;
        const int nb = st.n_gen;
        int32_t acc[QZ_TMAX + 1];
        for (int t = 1; t < n_acc; t++) acc[t - 1] = H.toks[t];
        acc[n_acc - 1] = ctl[1];
        st.decode_tok += n_acc;
        done = push(acc, n_acc);
        if (st.stop == 1) tail.stop = acc[st.n_gen - nb];   // the stop id, for the snapshot
        if (qz_rlog_on()) {
            const double dt_ms = std::chrono::duration<double, std::milli>(clk::now() - tr0).count();
            qz_rlog_round(pos, "mtp", TT, n_acc, dt_ms, acc, n_acc);
        }
        if (!done && kv_grow && !kv_grow(pos + n_acc)) { st.stop = -1; break; }
        if (!done && sw_hook && sw_hook(pos, n_acc)) {
            sw_pc = pos;
            sw_pend.assign(H.toks, H.toks + n_acc);
            sw_pend.push_back(ctl[1]);
            st.stop = 4;
            break;
        }
        const int t_next = slot_t ? TT : ctl[7];
        if (t_next < 3 || t_next > 4) { st.stop = -1; break; }
        H.toks[0] = ctl[1];
        for (int i = 1; i < t_next; i++) H.toks[i] = ctl[2 + i];
        TT = t_next;
        pos += n_acc;
    }
    if (!sam.smp && st.decode_cycles > 0) sync2();
    st.decode_ms = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
#ifdef QZ_PROF
    if (st.decode_cycles > 0) {
        qz_prof_dump("mtp cycle", C[0], st.decode_cycles, mp_launch, mp_mem, mp_kern, mp_sync, mp_xerr, mp_ctl, st.decode_ms);
        fprintf(stderr, "  gpu_mtp=%.3f ms/step (cycle+mtp=%.3f ms/step)\n", mp_mtp / st.decode_cycles, (mp_kern + mp_mtp) / st.decode_cycles);
    }
#endif
    H_mtp = false;
    H.mtp_t = 0;
    if (out) *out = st;
    return st.stop < 0 ? -1 : 0;
}

inline int qz_engine::sampled_verify(int T, bool verify, int pos) {
    // candidates of rows 0 .. T - 1 on both cards, from y_head, in stream order
    for (int c = 0; c < QZ_NC; c++) {
        qz_card & K = C[c];
        CHECK(hipSetDevice(qz_dev_of(c)));
        hipLaunchKernelGGL(qz_topk_rows, dim3(QZ_TOPK_NB, T), dim3(256), 0, K.st, K.A.y_head, hrows, c * hrows, K.topk_d);
        CHECK(hipGetLastError());
    }
    for (int c = 0; c < QZ_NC; c++) {
        CHECK(hipSetDevice(qz_dev_of(c)));
        CHECK(hipStreamSynchronize(C[c].st));
        sam.tk[c].resize((size_t) QZ_TMAX * QZ_TOPK_NB * QZ_TOPK);
        CHECK(hipMemcpy(sam.tk[c].data(), C[c].topk_d, (size_t) T * QZ_TOPK_NB * QZ_TOPK * sizeof(float2), hipMemcpyDeviceToHost));
    }
    int m = 0, x = 0;
    if (verify) {
        if (sam.smp && sam.smp->temp > 0.f) {
            // Leviathan et al.: the drafts were drawn from the previous round's qz_mtp,
            // whose per-step proposal q (the head top-K's temperature softmax) is in
            // mtp_q_h. Each draft holds with p(d) / q(d), else the residual draw;
            // every draft holding leaves the bonus row to sample_row.
            std::vector<float> w;
            std::vector<int> ids;
            std::vector<float> pw;
            std::vector<double> qv;
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            for (m = 0; m < T - 1; m++) {
                const int d = H.toks[m + 1];
                const int n = sam.row_chain(m, w);
                ids.resize(n); pw.resize(n); qv.resize(n);
                for (int i = 0; i < n; i++) {
                    ids[i] = sam.cand[i].second;
                    pw[i] = n == 1 ? 1.f : w[i];   // n == 1: a point mass, row_chain clears w
                }
                const float2 * qt = mtp_q_h + (size_t) m * QZ_MTP_TOPK;
                auto q_of = [&](int id) -> double {
                    for (int j = 0; j < QZ_MTP_TOPK; j++) {
                        int ij;
                        memcpy(&ij, &qt[j].y, 4);
                        if (ij == id) return (double) qt[j].x;
                    }
                    return 0.0;                    // outside the proposal's candidates
                };
                for (int i = 0; i < n; i++) qv[i] = q_of(ids[i]);
                const qz_spec_out o = qz_spec_row(ids.data(), pw.data(), n, d, q_of(d), qv.data(),
                                                 u01(sam.rng), u01(sam.rng));
                if (o.accepted) continue;
                x = o.id;
                break;
            }
            if (m == T - 1) x = sam.sample_row(m);   // the bonus row
        } else {
            for (;; m++) {
                x = sam.sample_row(m);
                if (m < T - 1 && x == H.toks[m + 1]) continue;
                break;
            }
        }
    } else {
        m = T - 1;
        x = sam.sample_row(m);
    }
    const int c3[3] = { H.verify == -1 ? 0 : m + 1, x, pos + m + 1 };   // as the greedy verify writes them
    for (int c = 0; c < QZ_NC; c++) {
        CHECK(hipSetDevice(qz_dev_of(c)));
        CHECK(hipMemcpy(C[c].ctl_d, c3, sizeof(c3), hipMemcpyHostToDevice));
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    return m + 1;
}
