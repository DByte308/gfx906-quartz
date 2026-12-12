// Qwen4 decode workspaces, kernel dispatch, and verifier graph lifecycle.
#pragma once

#include "qwen4_cycle.h"
#include "qwen4_verify_graph.h"
#include "qwen4_wide.h"

constexpr int Q4_BMAX = 8;
constexpr int Q4_BRHIST = 256;

// ---- host: the bring-up engine's weights and state, one cycle launch per card per token
struct q4c_card {
    q4c_args h{}, rows[Q4_TMAX];
    q4c_args draft_h[Q4_MTP_TMAX];   // host copies of the draft args, for set_mm's re-upload
    q4c_args * d = nullptr, * verify = nullptr, * draft = nullptr;
    q4c_args * batch_verify = nullptr;
    q4c_args batch_rows[Q4_BMAX]{};
    float * slot_recr[Q4_BMAX] = {};
    float * slot_gdn_rep_y[Q4_BMAX][NL] = {};
    float * slot_gdn_rep_conv[Q4_BMAX][NL] = {};
    float * slot_gdn_rep_ba[Q4_BMAX][NL] = {};
    float * slot_ple_pending[Q4_BMAX] = {};
    int * slot_ptab_d[Q4_BMAX] = {};
    std::vector<int> slot_ptab_h[Q4_BMAX];
    float * slot_mtp_h[Q4_BMAX] = {};
    float * slot_R_hist[Q4_BMAX] = {};
    // the slot's image positions (an image request's rope3, copied at take): grown on
    // demand, freed with the engine
    int * slot_rope3[Q4_BMAX] = {};
    size_t slot_rope3_cap[Q4_BMAX] = {};
    q4c_batch * batch_d = nullptr;
    hparams * hp_d = nullptr;
    int * out_drafts = nullptr;
    int * xerr_h = nullptr;
    qz_barrier_state * bst = nullptr;
    q4_v8_ws * v8_ws = nullptr;
    q4_v8_meta * v8_meta_h = nullptr;
    int * v8_best_h = nullptr;
    hipStream_t v8_st = nullptr;
    hipGraphExec_t v8_graph[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}; // [0..1]=T8, [2..3]=T4, [4..5]=T6, [6..7]=T3 dense/sparse
    int ncu = 0;
    // the wide round (q4w_*, docs/continuous-batching-plan.md): allocated on first use
    q4c_args w_rows[QW_G]{};          // each row's buffers (rows 0 .. Q4_TMAX - 1: the verify rows')
    q4c_args w_args[QW_G]{};          // the bound args (row buffers + its slot's)
    int w_bound[QW_G] = {};           // the slot each row is bound to (-1 none)
    q4c_args * w_args_d = nullptr;
    q4w_ws * w_ws = nullptr;
    q4w_meta * w_meta_d = nullptr, * w_meta_h = nullptr;
    int * w_best_d = nullptr, * w_best_h = nullptr;
    float * w_taps = nullptr;         // the round's drafter taps [QW_G][5][D]
#if Q4_PP == 2
    float * pp_tap0 = nullptr;        // stage-0 scratch for DFlash2 tap-0 forwarding [max(verify_rows,QW_G)][5][D]
#endif
    q4c_args * w_commit_d = nullptr;  // a slot's args for q4_commit
    std::vector<std::pair<int, hipGraphExec_t>> w_graph;   // by shape key
};

struct q4c_engine : qr_engine {
    q4c_card Y[QZ_NC];
    bool use_verify = false;
    bool use_batch = false;
    int batch_bound_S = 0;
    int batch_bound_slots[Q4_BMAX] = {-1, -1, -1, -1, -1, -1, -1, -1};
    bool v8_use_graphs = false;
    bool v8_graph_init = false;

    std::mutex v8_mu;
    std::condition_variable v8_cv;
    std::thread v8_thr[QZ_NC - 1];
    bool v8_stop = false;
    uint64_t v8_gen = 0;
    int v8_pending = 0;
    bool v8_w_use_gr = false;
    bool v8_w_sp = false;
    bool v8_w_best = false;
    int v8_w_T = V8_T;
    float2 * v8_w_topk_d[Q4_TP] = {};
    float2 * v8_w_topk_h[Q4_TP] = {};
    hipError_t v8_w_err[QZ_NC] = {};

    static inline int v8_gi(int T, bool sp) {
        return (T == 3 ? 6 : (T == 4 ? 2 : (T == 6 ? 4 : 0))) + (sp ? 1 : 0);
    }

    static inline void vg_enqueue(int T, bool sp, const q4c_card & Q) {
        if (T == 3) {
            if (sp) q4_vg_enqueue<3, true>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
            else    q4_vg_enqueue<3, false>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
        } else if (T == 4) {
            if (sp) q4_vg_enqueue<4, true>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
            else    q4_vg_enqueue<4, false>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
        } else if (T == 6) {
            if (sp) q4_vg_enqueue<6, true>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
            else    q4_vg_enqueue<6, false>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
        } else {
            if (sp) q4_vg_enqueue<8, true>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
            else    q4_vg_enqueue<8, false>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
        }
    }

    hipError_t v8_run_card(int c, bool use_gr, bool sp, int T, bool want_best,
                           float2 * const * tk_d, float2 * const * tk_h) {
        auto & Q = Y[c];
        const int gi = v8_gi(T, sp);
        hipError_t err = hipSetDevice(qz_dev_of(c));
        if (err == hipSuccess)
            err = hipMemcpyAsync(&Q.v8_ws->meta, Q.v8_meta_h, sizeof(q4_v8_meta), hipMemcpyHostToDevice, Q.v8_st);
        if (err == hipSuccess) {
            if (use_gr) {
                err = hipGraphLaunch(Q.v8_graph[gi], Q.v8_st);
            } else {
                vg_enqueue(T, sp, Q);
                err = hipGetLastError();
            }
        }
        if (err == hipSuccess && want_best && c == Q4_HEAD0)
            err = hipMemcpyAsync(Q.v8_best_h, Q.out_drafts, (size_t) T * sizeof(int), hipMemcpyDeviceToHost, Q.v8_st);
        if (err == hipSuccess && q4_owns_head(c) && tk_d && tk_h) {
            const int lc = c - Q4_HEAD0;
            if (tk_d[lc] && tk_h[lc]) {
                qz_topk_tab tab{};
                for (int r = 0; r < T; ++r) tab.p[r] = r == 0 ? C[c].logits : Q.rows[r].logits;
                qz_topk_rows_tab<<<dim3(QZ_TOPK_NB, T), 256, 0, Q.v8_st>>>(tab, nvl, lc * nvl, tk_d[lc]);
                err = hipGetLastError();
                if (err == hipSuccess)
                    err = hipMemcpyAsync(tk_h[lc], tk_d[lc],
                                         (size_t) T * QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                         hipMemcpyDeviceToHost, Q.v8_st);
            }
        }
        if (err == hipSuccess)
            err = hipStreamSynchronize(Q.v8_st);
        return err;
    }

    void v8_start_workers() {
        for (int c = 1; c < QZ_NC; ++c) {
            if (v8_thr[c - 1].joinable()) continue;
            v8_thr[c - 1] = std::thread([this, c]() {
                (void) hipSetDevice(qz_dev_of(c));
                uint64_t seen = 0;
                std::unique_lock<std::mutex> lk(v8_mu);
                while (true) {
                    v8_cv.wait(lk, [this, seen]() { return v8_gen != seen || v8_stop; });
                    if (v8_stop) break;
                    seen = v8_gen;
                    const bool use_gr = v8_w_use_gr;
                    const bool sp = v8_w_sp;
                    const bool want_best = v8_w_best;
                    const int T = v8_w_T;
                    float2 * tk_d[Q4_TP];
                    float2 * tk_h[Q4_TP];
                    for (int lc = 0; lc < Q4_TP; ++lc) { tk_d[lc] = v8_w_topk_d[lc]; tk_h[lc] = v8_w_topk_h[lc]; }
                    lk.unlock();
                    const hipError_t err = v8_run_card(c, use_gr, sp, T, want_best, tk_d, tk_h);
                    lk.lock();
                    v8_w_err[c] = err;
                    if (--v8_pending == 0) v8_cv.notify_all();
                }
            });
        }
    }

    ~q4c_engine() {
        {
            std::lock_guard<std::mutex> lk(v8_mu);
            v8_stop = true;
        }
        v8_cv.notify_all();
        for (int c = 1; c < QZ_NC; ++c)
            if (v8_thr[c - 1].joinable()) v8_thr[c - 1].join();
        for (int c = 0; c < QZ_NC; ++c) {
            if (Y[c].v8_graph[0] || Y[c].v8_graph[1] || Y[c].v8_graph[2] || Y[c].v8_graph[3] ||
                Y[c].v8_graph[4] || Y[c].v8_graph[5] || Y[c].v8_graph[6] || Y[c].v8_graph[7] ||
                Y[c].v8_st || Y[c].v8_meta_h || Y[c].v8_best_h) {
                on(c);
                for (int gi = 0; gi < 8; ++gi) {
                    if (Y[c].v8_graph[gi]) { (void) hipGraphExecDestroy(Y[c].v8_graph[gi]); Y[c].v8_graph[gi] = nullptr; }
                }
                if (Y[c].v8_st) { (void) hipStreamDestroy(Y[c].v8_st); Y[c].v8_st = nullptr; }
                if (Y[c].v8_meta_h) { (void) hipHostFree(Y[c].v8_meta_h); Y[c].v8_meta_h = nullptr; }
                if (Y[c].v8_best_h) { (void) hipHostFree(Y[c].v8_best_h); Y[c].v8_best_h = nullptr; }
            }
            for (int sl = 0; sl < Q4_BMAX; ++sl)
                if (Y[c].slot_rope3[sl]) { on(c); (void) qz_dfree(Y[c].slot_rope3[sl]); Y[c].slot_rope3[sl] = nullptr; }
            for (auto & g : Y[c].w_graph) { on(c); (void) hipGraphExecDestroy(g.second); }
            Y[c].w_graph.clear();
            if (Y[c].w_meta_h) { (void) hipHostFree(Y[c].w_meta_h); Y[c].w_meta_h = nullptr; }
            if (Y[c].w_best_h) { (void) hipHostFree(Y[c].w_best_h); Y[c].w_best_h = nullptr; }
            if (Y[c].xerr_h) { (void) hipHostFree(Y[c].xerr_h); Y[c].xerr_h = nullptr; }
        }
    }

    static void bind(q4c_layer & y, const qr_card & K, int il) {
        const qr_layer & l = K.ly[il];
        for (int b = 0; b < 2; b++) { y.hc_norm[b] = l.hc_norm[b]; y.hc_di[b] = l.hc_di[b]; y.hc_up[b] = l.hc_up[b]; }
        y.qkvz = l.qkvz; y.ba = l.ba; y.ssm_out = l.ssm_out;
        y.conv = l.conv; y.dt = l.dt; y.a = l.a; y.ssm_norm = l.ssm_norm;
        if (l.recr) { y.gdn_hist = K.gdn_hist[il]; y.gdn_state = K.gdn_state[il]; }
        y.wq = l.wq; y.wk = l.wk; y.wv = l.wv; y.wo = l.wo; y.qn = l.qn; y.kn = l.kn;
        y.kc = K.kc[il]; y.vc = K.vc[il];
        y.kc_q = K.kc_q[il]; y.vc_q = K.vc_q[il]; y.kc_s = K.kc_s[il]; y.vc_s = K.vc_s[il];
        y.index = l.index;
        y.router = l.router; y.sgw = l.sgw;
        y.ge = l.ge; y.ue = l.ue; y.de = l.de; y.gs = l.gs; y.us = l.us; y.ds = l.ds;
        y.recr = l.recr;
    }

    bool load(const char * model, const qz_gguf & g) {
        sparse_attention = capacity > QSA_FIRST;
        if (!qr_engine::load(model, g)) return false;
        const bool need_v = use_mtp || use_verify || use_batch;
        const int verify_rows = verify_row_count();
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            qr_card & K = C[c];
            q4c_card & Q = Y[c];
            q4c_args & A = Q.h;
            Q.ncu = qz_card_ncu(c);
            std::vector<qz_resident_kernel> ks = {
                {(const void *) q4_cycle<1>, 0, "q4_cycle"},
            };
            if (need_v) {
                ks.push_back({(const void *) q4_verify<2, false>, 0, "q4_verify2"});
                ks.push_back({(const void *) q4_verify<2, true>,  0, "q4_verify2s"});
                ks.push_back({(const void *) q4_verify<3, false>, 0, "q4_verify3"});
                ks.push_back({(const void *) q4_verify<3, true>,  0, "q4_verify3s"});
            }
            if (use_verify) {
                ks.push_back({(const void *) q4_verify<4, false>, 0, "q4_verify4"});
                ks.push_back({(const void *) q4_verify<4, true>,  0, "q4_verify4s"});
            }
            if (use_batch) {
                ks.push_back({(const void *) q4_verify<2, false, true>, 0, "q4_batch2"});
                ks.push_back({(const void *) q4_verify<2, true,  true>, 0, "q4_batch2s"});
                ks.push_back({(const void *) q4_verify<3, false, true>, 0, "q4_batch3"});
                ks.push_back({(const void *) q4_verify<3, true,  true>, 0, "q4_batch3s"});
                ks.push_back({(const void *) q4_verify<4, false, true>, 0, "q4_batch4"});
                ks.push_back({(const void *) q4_verify<4, true,  true>, 0, "q4_batch4s"});
                ks.push_back({(const void *) q4_verify<5, false, true>, 0, "q4_batch5"});
                ks.push_back({(const void *) q4_verify<5, true,  true>, 0, "q4_batch5s"});
                ks.push_back({(const void *) q4_verify<6, false, true>, 0, "q4_batch6"});
                ks.push_back({(const void *) q4_verify<6, true,  true>, 0, "q4_batch6s"});
                ks.push_back({(const void *) q4_verify<7, false, true>, 0, "q4_batch7"});
                ks.push_back({(const void *) q4_verify<7, true,  true>, 0, "q4_batch7s"});
                ks.push_back({(const void *) q4_verify<8, false, true>, 0, "q4_batch8"});
                ks.push_back({(const void *) q4_verify<8, true,  true>, 0, "q4_batch8s"});
            }
            if (use_mtp && q4_owns_head(c)) {
                ks.push_back({(const void *) q4_mtp_cycle<2>, 0, "q4_mtp2"});
                ks.push_back({(const void *) q4_mtp_cycle<3>, 0, "q4_mtp3"});
            }
            if (!qz_resident(K.dev, ks.data(), (int) ks.size(), Q.ncu, CY_T)) return false;
            for (int il = 0; il < NL; il++) {
                if (!q4_owns_layer(c, il)) continue;
                bind(A.L[il], K, il);
                if (need_v && A.L[il].recr) {
                    A.L[il].gdn_rep_y = alloc<float>((size_t) (verify_rows - 1) * QR_CCHL, false);
                    A.L[il].gdn_rep_conv = alloc<float>((size_t) (verify_rows - 1) * QR_CCHL, false);
                    A.L[il].gdn_rep_ba = alloc<float>((size_t) (verify_rows - 1) * 2 * QR_HVL, false);
                }
            }
            if (q4_owns_layer(c, PLE_LAYER)) {
                const qr_layer & lp = K.ly[PLE_LAYER];
                A.ple_key = lp.ple_key; A.ple_value = lp.ple_value;
                A.pnk = lp.pnk; A.pnq = lp.pnq; A.pnc = lp.pnc; A.pconv = lp.pconv;
            }
            A.ple_hist = K.ple_hist;
            if (need_v) A.ple_pending = alloc<float>((size_t) (verify_rows - 1) * HCD, false);
            A.ple_v = K.ple_v; A.ple_s = K.ple_s; A.ple_ld = K.ple_ld;
            A.emb_v = K.emb_v; A.emb_s = K.emb_s; A.emb_ld = K.emb_ld;
            A.out_w = K.out_w; A.head_down = K.head_down; A.head_up = K.head_up; A.head_norm = K.head_norm;
            A.nvl = nvl;
            A.R = K.R; A.inv = alloc<float>(HC); A.li = K.li; A.inj = K.inj; A.gate = K.gate; A.mixed = K.mixed;
            int lr0 = q4_layer_begin(c);
            while (lr0 < q4_layer_end(c) && !K.ly[lr0].recr) ++lr0;
            A.y = alloc<float>((size_t) K.ly[lr0].qkvz.N + 2 * QR_HVL);
            A.conv = K.conv; A.fo = K.fo; A.qg = K.qg; A.kr = K.kr; A.vr = K.vr; A.ao = K.ao; A.part = K.part;
            A.aq8k = alloc<int8_t>(HCD, false);
            A.as8k = alloc<float>(HCD / 32);
            A.q16 = alloc<__half>((size_t) QR_HQL * HD);
            A.fl_pm = alloc<float>((size_t) QR_HQL * Q4_FL_NS);
            A.fl_pl = alloc<float>((size_t) QR_HQL * Q4_FL_NS);
            A.fl_pacc = alloc<float>((size_t) QR_HQL * Q4_FL_NS * HD);
            if (sparse_attention) {
                A.index_q = alloc<float>(NIDX * IDXD, false);
                A.index_scores = alloc<float>(capacity / CRATIO, false);
                A.index_keep = alloc<uint8_t>(capacity / CRATIO, false);
                A.index_list = alloc<int>(capacity / CRATIO + 1, false);
                A.index_gather = qz_env_int("QZ_QWEN4_GATHER", 1) != 0;
            }
            A.logits_r = K.logits_r;
            A.g = alloc<float>(CY_ACT); A.u = alloc<float>(CY_ACT);
            A.yd = alloc<float>((size_t) (NE_USED + 1) * D);
            A.sg = K.sg; A.emb = K.emb; A.key = K.key; A.val = K.val; A.logits = K.logits;
            A.best_v = alloc<float>(Q.ncu + 1);
            A.best_i = alloc<int>(Q.ncu + 1, false);
            A.xin_mine = mailbox<float>((Q4_XV_OFF + 2 * (size_t) (need_v ? std::max(verify_rows, QW_G) : 1) * D) * sizeof(float), c, "qwen4 xin");   // [0, 2 D) one-row kernels, then the verify's
            A.xflag_mine = mailbox<unsigned int>(64, c, "qwen4 xflag");
#if Q4_TP == 4
            A.xin_mine2 = mailbox<float>((Q4_XV_OFF + 2 * (size_t) (need_v ? std::max(verify_rows, QW_G) : 1) * D) * sizeof(float), c, "qwen4 xin2");
            A.xflag_mine2 = mailbox<unsigned int>(64, c, "qwen4 xflag2");
            A.xin_mine3 = mailbox<float>((Q4_XV_OFF + 2 * (size_t) (need_v ? std::max(verify_rows, QW_G) : 1) * D) * sizeof(float), c, "qwen4 xin3");
            A.xflag_mine3 = mailbox<unsigned int>(64, c, "qwen4 xflag3");
#endif
            A.xseq = alloc<unsigned int>(1);
            QR_CHECK(hipHostMalloc(&Q.xerr_h, 8 * sizeof(int), hipHostMallocPortable | hipHostMallocMapped));
            memset(Q.xerr_h, 0, 8 * sizeof(int));
            QR_CHECK(hipHostGetDevicePointer((void **) &A.xerr, Q.xerr_h, 0));
            A.card = q4_local(c); A.eps = hp.eps; A.rope_base = hp.rope_base; A.escale = hp.expert_scale;
#if Q4_PP == 2
            // the stage handoff: stage 0 pushes its rows' R (+ optional tap-0) into stage 1's mailbox (2 slots)
            A.stage = q4_stage(c);
            A.pp_seq = alloc<unsigned int>(1);
            if (A.stage == 1) {
                A.pp_in_mine = mailbox<float>((size_t) 2 * (need_v ? verify_rows : 1) * Q4_PP_ROW * sizeof(float), c, "qwen4 pp_in");
                A.pp_flag_mine = mailbox<unsigned int>(64, c, "qwen4 pp_flag");
            } else if (need_v && Q4_SPLIT > DF_TAP_LAYERS[0]) {
                Q.pp_tap0 = alloc<float>((size_t) std::max(verify_rows, QW_G) * 5 * D, false);
            }
#endif
            A.dbg.blk = alloc<float>((size_t) NL * 2 * D); A.dbg.comb = alloc<float>((size_t) NL * 2 * HCD);
            A.dbg.ids = alloc<int>(NL * NE_USED, false);
            A.dbg.head = alloc<float>(D); A.dbg.mix = alloc<float>((size_t) NL * 2 * D);
            Q.bst = alloc<qz_barrier_state>(1, false);
            Q.d = alloc<q4c_args>(1, false);
            A.ptab = K.ptab_d;
            if (need_v) {
                A.recurrent = K.recurrent;
                Q.rows[0] = A;
                for (int t = 1; t < verify_rows; ++t) {
                    auto & S = Q.rows[t];
                    S = A;
                    S.R = alloc<float>(HCD, false);
                    S.inv = alloc<float>(HC, false);
                    S.li = alloc<float>(HCR + HC, false);
                    S.inj = alloc<float>(HC, false);
                    S.mixed = alloc<float>(D, false);
                    S.y = alloc<float>((size_t) K.ly[lr0].qkvz.N + 2 * QR_HVL, false);
                    S.conv = alloc<float>(QR_CCHL, false);
                    S.fo = alloc<float>(QR_HVL * SS, false);
                    S.qg = alloc<float>((size_t) QR_HQL * 2 * HD, false);
                    S.kr = alloc<float>(HD, false);
                    S.vr = alloc<float>(HD, false);
                    S.ao = alloc<float>((size_t) QR_HQL * HD, false);
                    S.part = alloc<float>(D, false);
                    S.aq8k = alloc<int8_t>(HCD, false);
                    S.as8k = alloc<float>(HCD / 32, false);
                    S.q16 = alloc<__half>((size_t) QR_HQL * HD, false);
                    S.fl_pm = alloc<float>((size_t) QR_HQL * Q4_FL_NS, true);
                    S.fl_pl = alloc<float>((size_t) QR_HQL * Q4_FL_NS, true);
                    S.fl_pacc = alloc<float>((size_t) QR_HQL * Q4_FL_NS * HD, true);
                    if (sparse_attention) {
                        S.index_q = alloc<float>(NIDX * IDXD, false);
                        S.index_scores = alloc<float>(capacity / CRATIO, false);
                        S.index_keep = alloc<uint8_t>(capacity / CRATIO, false);
                        S.index_list = alloc<int>(capacity / CRATIO + 1, false);   // the row's own gather list
                    }
                    S.logits_r = alloc<float>(NE, false);
                    S.g = alloc<float>(CY_ACT, false);
                    S.u = alloc<float>(CY_ACT, false);
                    S.sg = alloc<float>(1, false);
                    S.emb = alloc<float>(D, false);
                    S.key = alloc<float>(HCD, false);
                    S.val = alloc<float>(D, false);
                    S.logits = q4_owns_head(c) ? alloc<float>(nvl, false) : nullptr;
                    S.best_v = alloc<float>(Q.ncu + 1, false);
                    S.best_i = alloc<int>(Q.ncu + 1, false);
                }
                Q.verify = alloc<q4c_args>(verify_rows, false);
                Q.batch_d = alloc<q4c_batch>(1, false);
                Q.out_drafts = alloc<int>(std::max(verify_rows, use_mtp ? 2 * Q4_MTP_TMAX : 0), false);
                if (use_verify) {
                    Q.v8_ws = alloc<q4_v8_ws>(1, true);
                    QR_CHECK(hipHostMalloc(&Q.v8_meta_h, sizeof(q4_v8_meta), hipHostMallocDefault));
                    QR_CHECK(hipHostMalloc(&Q.v8_best_h, V8_T * sizeof(int), hipHostMallocDefault));
                    QR_CHECK(hipStreamCreateWithFlags(&Q.v8_st, hipStreamNonBlocking));
                }
                if (use_mtp && q4_owns_head(c)) {
                    Q.draft = alloc<q4c_args>(Q4_MTP_TMAX, false);
                    Q.hp_d = alloc<hparams>(1, false);
                    QR_CHECK(hipMemcpy(Q.hp_d, &hp, sizeof(hparams), hipMemcpyHostToDevice));
                }
                if (use_batch) {
                    const int n_logical = (int) K.ptab_h.size();
                    const int trash = K.pool_pages - 1;
                    Q.batch_verify = alloc<q4c_args>(Q4_BMAX, false);
                    for (int sl = 0; sl < Q4_BMAX; ++sl) {
                        Q.slot_recr[sl] = alloc<float>(QR_RECURRENT, false);
                        Q.slot_ple_pending[sl] = alloc<float>((size_t) (Q4_TMAX - 1) * HCD, false);
                        for (int il = 0; il < NL; ++il) {
                            if (!q4_owns_layer(c, il) || !K.ly[il].recr) continue;
                            Q.slot_gdn_rep_y[sl][il] = alloc<float>((size_t) (Q4_TMAX - 1) * QR_CCHL, false);
                            Q.slot_gdn_rep_conv[sl][il] = alloc<float>((size_t) (Q4_TMAX - 1) * QR_CCHL, false);
                            Q.slot_gdn_rep_ba[sl][il] = alloc<float>((size_t) (Q4_TMAX - 1) * 2 * QR_HVL, false);
                        }
                        Q.slot_ptab_h[sl].assign(n_logical, trash);
                        Q.slot_ptab_d[sl] = alloc<int>(n_logical, false);
                        QR_CHECK(hipMemcpy(Q.slot_ptab_d[sl], Q.slot_ptab_h[sl].data(),
                                           (size_t) n_logical * sizeof(int), hipMemcpyHostToDevice));
                        if (use_mtp && q4_owns_head(c)) {
                            Q.slot_mtp_h[sl] = alloc<float>(HCD, false);
                            Q.slot_R_hist[sl] = alloc<float>((size_t) Q4_BRHIST * HCD, false);
                        }
                    }
                }
            }
        }
        for (int c = 0; c < QZ_NC; c++) {
            Y[c].h.xin_px = Y[q4_peer(c)].h.xin_mine;
            Y[c].h.xflag_px = Y[q4_peer(c)].h.xflag_mine;
#if Q4_TP == 4
            Y[c].h.xin_px2 = Y[c ^ 2].h.xin_mine2;
            Y[c].h.xflag_px2 = Y[c ^ 2].h.xflag_mine2;
            Y[c].h.xin_px3 = Y[c ^ 3].h.xin_mine3;
            Y[c].h.xflag_px3 = Y[c ^ 3].h.xflag_mine3;
#endif
#if Q4_PP == 2
            if (q4_stage(c) == 0) {
                Y[c].h.pp_in_dst = Y[c + 2].h.pp_in_mine;
                Y[c].h.pp_flag_dst = Y[c + 2].h.pp_flag_mine;
            }
#endif
        }
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemcpy(Q.d, &Q.h, sizeof(q4c_args), hipMemcpyHostToDevice));
            if (!need_v) continue;
            Q.rows[0] = Q.h;
            for (int t = 1; t < verify_rows; ++t) {
                Q.rows[t].xin_px = Q.h.xin_px;
                Q.rows[t].xflag_px = Q.h.xflag_px;
#if Q4_TP == 4
                Q.rows[t].xin_px2 = Q.h.xin_px2;
                Q.rows[t].xflag_px2 = Q.h.xflag_px2;
                Q.rows[t].xin_px3 = Q.h.xin_px3;
                Q.rows[t].xflag_px3 = Q.h.xflag_px3;
#endif
#if Q4_PP == 2
                Q.rows[t].pp_in_dst = Q.h.pp_in_dst;
                Q.rows[t].pp_flag_dst = Q.h.pp_flag_dst;
#endif
            }
            QR_CHECK(hipMemcpy(Q.verify, Q.rows, sizeof(q4c_args) * verify_rows, hipMemcpyHostToDevice));
            if (!use_mtp || !q4_owns_head(c)) continue;
            q4c_args M = Q.h;
            const auto & K = C[c];
            bind(M.L[0], K, MTP);
            M.R = alloc<float>(HCD, false);
            M.head_norm = K.mtp_head_norm;
            M.head_down = K.mtp_head_down;
            M.head_up = K.mtp_head_up;
            M.mtp_eh = K.mtp_eh;
            M.mtp_enorm = K.mtp_enorm;
            M.mtp_hnorm = K.mtp_hnorm;
            M.mtp_hidden = K.mtp_hidden;
            QR_CHECK(hipMemcpy(Q.draft, &M, sizeof(q4c_args), hipMemcpyHostToDevice));
            Q.draft_h[0] = M;
            for (int t = 1; t < Q4_MTP_TMAX; ++t) {
                q4c_args M_cu = M;
                M_cu.R = alloc<float>(HCD, false);
                M_cu.inv = alloc<float>(HC, false);
                M_cu.li = alloc<float>(HCR + HC, false);
                M_cu.mixed = alloc<float>(D, false);
                M_cu.emb = alloc<float>(D, false);
                M_cu.kr = alloc<float>(HD, false);
                M_cu.vr = alloc<float>(HD, false);
                QR_CHECK(hipMemcpy(Q.draft + t, &M_cu, sizeof(q4c_args), hipMemcpyHostToDevice));
                Q.draft_h[t] = M_cu;
            }
        }
        fprintf(stderr, "qwen4 m2b: cycle grids %d / %d blocks of %d\n", Y[0].ncu, Y[1].ncu, CY_T);
        return true;
    }

    int run_prompt(const int32_t * prompt, int n) { return run_prompt_as<q4c_engine>(prompt, n); }
    // Images move the rope behind the arena: decode position q ropes at q + shift, and the
    // QSA indexer's pools of prompt rows rope at rope3's (t, y, x) (rope3_n prompt rows;
    // null rope3 and shift 0 is the text-only behaviour). Set per request, reset after.
    void set_mm(int shift, const int * rope3_0, const int * rope3_1, int rope3_n) {
        const int vrows = verify_row_count();
        const int * rope3[2] = {rope3_0, rope3_1};
        for (int c = 0; c < 2; c++) {
            on(c);
            auto & Q = Y[c];
            Q.h.rope_shift = shift; Q.h.rope3 = rope3[c]; Q.h.rope3_n = rope3_n;
            QR_CHECK(hipMemcpy(Q.d, &Q.h, sizeof(q4c_args), hipMemcpyHostToDevice));
            if (Q.verify) {
                for (int t = 0; t < vrows; ++t) {
                    Q.rows[t].rope_shift = shift; Q.rows[t].rope3 = rope3[c]; Q.rows[t].rope3_n = rope3_n;
                }
                QR_CHECK(hipMemcpy(Q.verify, Q.rows, sizeof(q4c_args) * vrows, hipMemcpyHostToDevice));
            }
            if (Q.draft && use_mtp) {
                for (int t = 0; t < Q4_MTP_TMAX; ++t) {
                    Q.draft_h[t].rope_shift = shift; Q.draft_h[t].rope3 = rope3[c]; Q.draft_h[t].rope3_n = rope3_n;
                }
                QR_CHECK(hipMemcpy(Q.draft, Q.draft_h, sizeof(q4c_args) * Q4_MTP_TMAX, hipMemcpyHostToDevice));
            }
        }
        batch_bound_S = 0;
    }
    void fetch_logits() {
        last_logits.resize((size_t) Q4_TP * nvl);
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            QR_CHECK(hipMemcpy(last_logits.data() + (size_t) lc * nvl, C[c].logits, (size_t) nvl * 4, hipMemcpyDeviceToHost));
        }
    }
    template <int T, bool DRAFT = false>
    void launch(q4c_batch batch, int pos, int dbg = 0) {
        const int c0 = DRAFT ? Q4_HEAD0 : 0;   // the draft cycle runs on the head pair only
        for (int c = c0; c < QZ_NC; c++) {
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            const q4c_args * args = DRAFT ? Q.draft : (T == 1 ? Q.d : Q.verify);
            hipLaunchKernelGGL((q4_cycle<T, DRAFT>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, args, batch, pos, dbg);
            QR_CHECK(hipGetLastError());
        }
        for (int c = c0; c < QZ_NC; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos);
        }
    }

    void enqueue_mtp_steps(int lc, int n_cu, const q4c_mtp_cu & cu,
                           int draft_tok, int draft_pos, const float * draft_hidden,
                           int n_draft, int * out_drafts,
                           q4c_batch * batch_out, const hparams * hp_d,
                           int prev1, int prev2, hipStream_t st) {
        const int c = Q4_HEAD0 + lc;
        auto & Q = Y[c];
        for (int step = 0; step < n_draft; ++step) {
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), st));
            const bool need3 = (step == 0 && n_cu >= 2);
            if (!need3)
                hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, st,
                                   Q.bst, Q.draft,
                                   n_cu, cu,
                                   draft_tok, draft_pos, draft_hidden,
                                   n_draft, out_drafts,
                                   batch_out, hp_d, prev1, prev2, step);
            else
                hipLaunchKernelGGL((q4_mtp_cycle<3>), dim3(Q.ncu), dim3(CY_T), 0, st,
                                   Q.bst, Q.draft,
                                   n_cu, cu,
                                   draft_tok, draft_pos, draft_hidden,
                                   n_draft, out_drafts,
                                   batch_out, hp_d, prev1, prev2, step);
        }
    }

    void launch_mtp(int n_cu, const q4c_mtp_cu (&cu)[Q4_TP],
                    int draft_tok, int draft_pos, const float * const * draft_hidden,
                    int n_draft, int * drafts_out,
                    float2 * const * topk_d = nullptr, float2 * const * topk_h = nullptr) {
        for (int lc = 0; lc < Q4_TP; lc++) {   // the head cards (all 4 on TP4, cards 0-1 on TP2, cards 2-3 on PP2)
            const int c = Q4_HEAD0 + lc;
            on(c);
            auto & Q = Y[c];
            enqueue_mtp_steps(lc, n_cu, cu[lc], draft_tok, draft_pos, draft_hidden[lc],
                              n_draft, drafts_out ? Q.out_drafts : nullptr,
                              nullptr, nullptr, -1, -1, (hipStream_t) 0);
            if (topk_d && topk_h) {
                qz_topk_rows<<<QZ_TOPK_NB, 256, 0, 0>>>(C[c].logits, nvl, lc * nvl, topk_d[lc]);
                QR_CHECK(hipGetLastError());
                QR_CHECK(hipMemcpyAsync(topk_h[lc], topk_d[lc],
                                        (size_t) QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                        hipMemcpyDeviceToHost, 0));
            }
            QR_CHECK(hipGetLastError());
        }
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check_h(c, Y[c].xerr_h, (long long) draft_pos);
        }
        if (drafts_out) {
            on(Q4_HEAD0);
            QR_CHECK(hipMemcpy(drafts_out, Y[Q4_HEAD0].out_drafts, (size_t) n_draft * sizeof(int), hipMemcpyDeviceToHost));
        }
    }

    int best_token(int row = 0) {
        float bv[Q4_TP]; int bi[Q4_TP];
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            const auto & A = row == 0 ? Y[c].h : Y[c].rows[row];
            QR_CHECK(hipMemcpy(&bv[lc], A.best_v, sizeof(float), hipMemcpyDeviceToHost));
            QR_CHECK(hipMemcpy(&bi[lc], A.best_i, sizeof(int), hipMemcpyDeviceToHost));
        }
        int b = 0;
        for (int lc = 1; lc < Q4_TP; lc++)
            if (bv[lc] > bv[b] || (bv[lc] == bv[b] && bi[lc] < bi[b])) b = lc;
        return bi[b];
    }

    void bind_df_taps(float * t0, float * t1) {
        float * pt[2] = {t0, t1};
        for (int lc = 0; lc < 2; ++lc) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            Y[c].h.df_taps = pt[lc];
            Y[c].rows[0].df_taps = pt[lc];
            if (Y[c].verify)
                QR_CHECK(hipMemcpy(Y[c].verify, Y[c].rows, sizeof(q4c_args), hipMemcpyHostToDevice));
        }
#if Q4_PP == 2
        if constexpr (Q4_SPLIT > DF_TAP_LAYERS[0]) {
            for (int lc = 0; lc < 2; ++lc) {
                on(lc);
                float * p = pt[lc] ? Y[lc].pp_tap0 : nullptr;
                Y[lc].h.df_taps = p;
                Y[lc].rows[0].df_taps = p;
                if (Y[lc].verify)
                    QR_CHECK(hipMemcpy(Y[lc].verify, Y[lc].rows, sizeof(q4c_args), hipMemcpyHostToDevice));
            }
        }
#endif
    }

    // 4-card (Q4_PP == 2) overlap: launch Stage 0's lazy GDN+PLE commit on cards 0,1 on v8_st
    // concurrently with Stage 1's DFlash2 or MTP draft on cards 2,3.
    void commit_stage0_async(int pos0, int n_rep) {
        if constexpr (Q4_PP == 2) {
            if (n_rep <= 0) return;
            for (int c = 0; c < Q4_HEAD0; ++c) {
                on(c);
                auto & Q = Y[c];
                hipLaunchKernelGGL((q4_commit), dim3(Q.ncu), dim3(CY_T), 0, Q.v8_st, Q.d, pos0, n_rep);
                QR_CHECK(hipGetLastError());
            }
        }
    }

    void verify(int T, const int * vtoks, int pos, int n_rep, int * best_out = nullptr,
                float2 * const * topk_d = nullptr, float2 * const * topk_h = nullptr,
                int n_rep_s0 = -1) {
        const int n = (int) toks.size();
        q4c_batch batch{};
        for (int t = 0; t < T; ++t) {
            batch.tok[t] = vtoks[t];
            const int prev1 = t >= 1 ? vtoks[t - 1] : (n >= 1 ? toks[n - 1] : -1);
            const int prev2 = t >= 2 ? vtoks[t - 2] : (t == 1 ? (n >= 1 ? toks[n - 1] : -1) : (n >= 2 ? toks[n - 2] : -1));
            q40_ple_rows(vtoks[t], prev1, prev2, hp, batch.rows[t].r);
        }
        const bool sp = sparse_attention && (pos + T - 1) >= QSA_FIRST;
        static const bool no_graphs = qz_env_on("QZ_NO_GRAPHS");
        if (Q4_TP == 2 && (T == V8_T || T == 3 || T == 4 || T == 6) && Y[0].v8_ws && Y[QZ_NC - 1].v8_ws) {
            const int gi = v8_gi(T, sp);
            q4_v8_meta meta{};
            meta.pos0 = pos;
            meta.n_rep = n_rep;
            meta.write_best = best_out ? 1 : 0;
            meta.batch = batch;
            if (!v8_graph_init) {
                v8_use_graphs = !no_graphs && (qz_link == QZ_LINK_P2P);
                v8_graph_init = true;
            }
            bool need_cap = false;
            for (int c = 0; c < QZ_NC; ++c) if (!Y[c].v8_graph[gi]) need_cap = true;
            if (v8_use_graphs && need_cap) {
                bool cap_ok = true;
                for (int c = 0; c < QZ_NC && cap_ok; ++c) {
                    on(c);
                    auto & Q = Y[c];
                    if (Q.v8_graph[gi]) continue;
                    const hipError_t err = qz_graph_capture(Q.v8_st, hipStreamCaptureModeThreadLocal,
                                                             Q.v8_graph[gi], [&] {
                        vg_enqueue(T, sp, Q);
                        return hipGetLastError();
                    });
                    if (err != hipSuccess) {
                        fprintf(stderr, "qwen4 v%d: graph capture failed on card %d (sp=%d, %s); falling back to direct\n",
                                T, c, sp ? 1 : 0, hipGetErrorString(err));
                        cap_ok = false;
                    }
                }
                if (!cap_ok) {
                    for (int c = 0; c < QZ_NC; ++c) {
                        if (Y[c].v8_graph[gi]) {
                            on(c);
                            (void) hipGraphExecDestroy(Y[c].v8_graph[gi]);
                            Y[c].v8_graph[gi] = nullptr;
                        }
                    }
                    v8_use_graphs = false;
                }
            }
            bool all_gr = v8_use_graphs;
            for (int c = 0; c < QZ_NC; ++c) if (!Y[c].v8_graph[gi]) all_gr = false;
            const bool use_gr = all_gr;
            v8_start_workers();
            for (int c = 0; c < QZ_NC; ++c) {
                *Y[c].v8_meta_h = meta;
                if constexpr (Q4_PP == 2)
                    if (c < Q4_HEAD0 && n_rep_s0 >= 0) Y[c].v8_meta_h->n_rep = n_rep_s0;
            }
            {
                std::lock_guard<std::mutex> lk(v8_mu);
                v8_w_use_gr = use_gr;
                v8_w_sp = sp;
                v8_w_best = (best_out != nullptr);
                v8_w_T = T;
                for (int lc = 0; lc < Q4_TP; ++lc) {
                    v8_w_topk_d[lc] = (topk_d && topk_h) ? topk_d[lc] : nullptr;
                    v8_w_topk_h[lc] = (topk_d && topk_h) ? topk_h[lc] : nullptr;
                }
                for (int c = 0; c < QZ_NC; ++c) v8_w_err[c] = hipSuccess;
                v8_pending = QZ_NC - 1;
                ++v8_gen;
            }
            v8_cv.notify_all();
            const hipError_t err0 = v8_run_card(0, use_gr, sp, T, best_out != nullptr, topk_d, topk_h);
            {
                std::unique_lock<std::mutex> lk(v8_mu);
                v8_cv.wait(lk, [this]() { return v8_pending == 0; });
                QR_CHECK(err0);
                for (int c = 1; c < QZ_NC; ++c) QR_CHECK(v8_w_err[c]);
            }
            for (int c = 0; c < QZ_NC; ++c)
                qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos);
            if (best_out)
                memcpy(best_out, Y[Q4_HEAD0].v8_best_h, (size_t) T * sizeof(int));
            return;
        }
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            auto & Q = Y[c];
            hipStream_t st = Q.v8_st ? Q.v8_st : (hipStream_t) 0;
            int nr_c = n_rep;
            if constexpr (Q4_PP == 2) {
                if (c < Q4_HEAD0 && n_rep_s0 >= 0) nr_c = n_rep_s0;
            }
            int * ob = (best_out && q4_owns_head(c)) ? Q.out_drafts : nullptr;
            if (Q.v8_meta_h) {
                Q.v8_meta_h->batch = batch;
                QR_CHECK(hipMemcpyAsync(Q.batch_d, &Q.v8_meta_h->batch, sizeof(q4c_batch), hipMemcpyHostToDevice, st));
            } else {
                QR_CHECK(hipMemcpyAsync(Q.batch_d, &batch, sizeof(q4c_batch), hipMemcpyHostToDevice, st));
            }
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), st));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, nr_c, ob);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, nr_c, ob);
            } else if (T == 3) {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, nr_c, ob);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, nr_c, ob);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<4, true>),  dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, nr_c, ob);
                else    hipLaunchKernelGGL((q4_verify<4, false>), dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, nr_c, ob);
            }
            if (topk_d && topk_h && q4_owns_head(c)) {
                const int lc = c - Q4_HEAD0;
                qz_topk_tab tab{};
                for (int r = 0; r < T; ++r) tab.p[r] = r == 0 ? C[c].logits : Y[c].rows[r].logits;
                qz_topk_rows_tab<<<dim3(QZ_TOPK_NB, T), 256, 0, st>>>(tab, nvl, lc * nvl, topk_d[lc]);
                QR_CHECK(hipGetLastError());
                QR_CHECK(hipMemcpyAsync(topk_h[lc], topk_d[lc],
                                        (size_t) T * QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                        hipMemcpyDeviceToHost, st));
            }
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            hipStream_t st = Y[c].v8_st ? Y[c].v8_st : (hipStream_t) 0;
            QR_CHECK(hipStreamSynchronize(st));
            qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos);
        }
        if (best_out) {
            on(Q4_HEAD0);
            QR_CHECK(hipMemcpy(best_out, Y[Q4_HEAD0].out_drafts, (size_t) T * sizeof(int), hipMemcpyDeviceToHost));
        }
    }

    // the rows a verify launch can carry: the T = 8 verifier's, else the MTP round's or the
    // batch's (one row a stream)
    int verify_row_count() const {
        return use_verify ? Q4_TMAX : std::max(use_mtp ? Q4_MTP_TMAX : 1, use_batch ? Q4_BMAX : 1);
    }

    void set_slot_table(int sl) {
        const size_t n = C[0].ptab_h.size();
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            QR_CHECK(hipMemcpy(Y[c].slot_ptab_d[sl], Y[c].slot_ptab_h[sl].data(),
                               n * sizeof(int), hipMemcpyHostToDevice));
        }
    }

    // the slots' image rope (set_mm's, per slot): a text slot has shift 0 and no rope3
    int slot_rope_shift[Q4_BMAX] = {};
    int slot_rope3_n[Q4_BMAX] = {};

    void slot_copy_live(int sl) {
        // the live request's image rope (set_mm) goes with it: its decode ropes at
        // pos + shift and its pools over prompt rows at their stored (t, y, x)
        const int n3 = Y[0].h.rope3 ? Y[0].h.rope3_n : 0;
        slot_rope_shift[sl] = Y[0].h.rope_shift;
        slot_rope3_n[sl] = n3;
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            QR_CHECK(hipMemcpy(Y[c].slot_recr[sl], C[c].recurrent,
                               QR_RECURRENT * sizeof(float), hipMemcpyDeviceToDevice));
            if (use_mtp && q4_owns_head(c))
                QR_CHECK(hipMemcpy(Y[c].slot_mtp_h[sl], C[c].mtp_hidden,
                                   HCD * sizeof(float), hipMemcpyDeviceToDevice));
            if (n3 && Y[c].h.rope3) {
                const size_t need = (size_t) 3 * n3;
                if (need > Y[c].slot_rope3_cap[sl]) {
                    if (Y[c].slot_rope3[sl]) (void) qz_dfree(Y[c].slot_rope3[sl]);
                    Y[c].slot_rope3[sl] = nullptr;
                    Y[c].slot_rope3_cap[sl] = 0;
                    qz_mem_scope mem("batch image rope");
                    QR_CHECK(qz_dmalloc(&Y[c].slot_rope3[sl], need * sizeof(int)));
                    Y[c].slot_rope3_cap[sl] = need;
                }
                QR_CHECK(hipMemcpy(Y[c].slot_rope3[sl], Y[c].h.rope3, need * sizeof(int), hipMemcpyDeviceToDevice));
            }
        }
        batch_bound_S = 0;   // the rows rebind to the slot's rope
        wide_unbind();
    }

    // ---- the wide round ----
    bool wide_on = false;
    bool wide_graphs = true;

    // the 16 rows' buffers on every card: the verify rows', then QW_G - Q4_TMAX more as they
    // are allocated (the same sizes)
    void wide_init() {
        if (wide_on) return;
        wide_graphs = !qz_env_on("QZ_NO_GRAPHS") && qz_link == QZ_LINK_P2P;
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            auto & Q = Y[c];
            const auto & K = C[c];
            const int nvl = Q.h.nvl;
            for (int t = 0; t < QW_G; ++t) {
                Q.w_bound[t] = -1;
                if (t < Q4_TMAX) { Q.w_rows[t] = Q.rows[t]; continue; }
                auto & S = Q.w_rows[t];
                S = Q.rows[1];
                S.R = alloc<float>(HCD, false);
                S.inv = alloc<float>(HC, false);
                S.li = alloc<float>(HCR + HC, false);
                S.inj = alloc<float>(HC, false);
                S.mixed = alloc<float>(D, false);
                int lr_w = q4_layer_begin(c);
                while (lr_w < q4_layer_end(c) && !K.ly[lr_w].recr) ++lr_w;
                S.y = alloc<float>((size_t) K.ly[lr_w].qkvz.N + 2 * QR_HVL, false);
                S.conv = alloc<float>(QR_CCHL, false);
                S.fo = alloc<float>(QR_HVL * SS, false);
                S.qg = alloc<float>((size_t) QR_HQL * 2 * HD, false);
                S.kr = alloc<float>(HD, false);
                S.vr = alloc<float>(HD, false);
                S.ao = alloc<float>((size_t) QR_HQL * HD, false);
                S.part = alloc<float>(D, false);
                S.aq8k = alloc<int8_t>(HCD, false);
                S.as8k = alloc<float>(HCD / 32, false);
                S.q16 = alloc<__half>((size_t) QR_HQL * HD, false);
                S.fl_pm = alloc<float>((size_t) QR_HQL * Q4_FL_NS, true);
                S.fl_pl = alloc<float>((size_t) QR_HQL * Q4_FL_NS, true);
                S.fl_pacc = alloc<float>((size_t) QR_HQL * Q4_FL_NS * HD, true);
                if (sparse_attention) {
                    S.index_q = alloc<float>(NIDX * IDXD, false);
                    S.index_scores = alloc<float>(capacity / CRATIO, false);
                    S.index_keep = alloc<uint8_t>(capacity / CRATIO, false);
                    S.index_list = alloc<int>(capacity / CRATIO + 1, false);
                }
                S.logits_r = alloc<float>(NE, false);
                S.g = alloc<float>(CY_ACT, false);
                S.u = alloc<float>(CY_ACT, false);
                S.sg = alloc<float>(1, false);
                S.emb = alloc<float>(D, false);
                S.key = alloc<float>(HCD, false);
                S.val = alloc<float>(D, false);
                S.logits = q4_owns_head(c) ? alloc<float>(nvl, false) : nullptr;
                S.best_v = alloc<float>(Q.ncu + 1, false);
                S.best_i = alloc<int>(Q.ncu + 1, false);
            }
            Q.w_args_d = alloc<q4c_args>(QW_G, false);
            Q.w_ws = alloc<q4w_ws>(1, true);
            Q.w_meta_d = alloc<q4w_meta>(1, true);
            Q.w_best_d = alloc<int>(QW_G, true);
            Q.w_taps = alloc<float>((size_t) QW_G * 5 * D, false);
            Q.w_commit_d = alloc<q4c_args>(1, false);
            QR_CHECK(hipHostMalloc(&Q.w_meta_h, sizeof(q4w_meta), hipHostMallocDefault));
            QR_CHECK(hipHostMalloc(&Q.w_best_h, QW_G * sizeof(int), hipHostMallocDefault));
        }
        wide_on = true;
    }

    // slot sl's rows pos0 - n_rep .. pos0 - 1, accepted in its last wide round and staged
    // for that round's replay, into its state (as the next round's replay would)
    void commit_slot(int sl, int pos0, int n_rep) {
        if (n_rep <= 0 || !wide_on) return;
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            auto & Q = Y[c];
            q4c_args a = Q.w_rows[0];
            a.ptab = Q.slot_ptab_d[sl];
            a.rope_shift = slot_rope_shift[sl];
            a.rope3 = slot_rope3_n[sl] ? Q.slot_rope3[sl] : nullptr;
            a.rope3_n = slot_rope3_n[sl];
            bind_slot_recr(c, sl, a);
            QR_CHECK(hipMemcpy(Q.w_commit_d, &a, sizeof(q4c_args), hipMemcpyHostToDevice));
            hipLaunchKernelGGL((q4_commit), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.w_commit_d, pos0, n_rep);
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos0);
        }
    }

    // drop the wide round's bindings (a slot's table or image rope changed)
    void wide_unbind() {
        for (int c = 0; c < QZ_NC; ++c)
            for (int t = 0; t < QW_G; ++t) Y[c].w_bound[t] = -1;
    }

    // One wide round: NS streams, stream s on slot slots[s] with nrow[s] rows (its anchor
    // and drafts: toks[sb[s] ..], positions pos0[s] ..), prev1 / prev2 the two tokens before
    // its anchor, n_rep[s] its rows accepted in its previous round (replayed first). Rows
    // past nrow[s] - 1 are staged for the next round's replay. best_out: each row's argmax
    // (else each row's logits); logits: each row's logits as well. R = sum nrow <= QW_G,
    // every nrow[s] <= Q4_TMAX.
    void wide_round(int NS, const int * slots, const int * nrow, const int * toks, const int * pos0,
                    const int * prev1, const int * prev2, const int * n_rep, int * best_out, bool taps = false,
                    bool logits = false) {
        static const bool wprof = qz_env_on("QZ_Q4_WPROF");
        static double wp_ms[4] = {};
        static int wp_n = 0, wp_cap = 0, wp_re = 0;
        const auto wt0 = std::chrono::steady_clock::now();
        wide_init();
        q4w_meta & m = *Y[0].w_meta_h;
        m = q4w_meta{};
        m.NS = NS;
        int R = 0;
        bool sp_any = false;
        constexpr int NS_SP_MAX = (QSA_KEEP * CRATIO + CRATIO - 1 + Q4_FL_TP - 1) / Q4_FL_TP;
        const int ns = Y[0].ncu < Q4_FL_NS ? Y[0].ncu : Q4_FL_NS;
        int row_slot[QW_G];
        for (int s = 0; s < NS; ++s) {
            const int T = nrow[s];
            if (T < 1 || T > Q4_TMAX || R + T > QW_G) throw qr_error{};
            m.sb[s] = R;
            m.n_rep[s] = n_rep[s];
            const bool sp = sparse_attention && (pos0[s] + T - 1) >= QSA_FIRST;
            sp_any |= sp;
            const int nsr = (sp && Y[0].h.index_gather && NS_SP_MAX < ns) ? NS_SP_MAX : ns;
            for (int t = 0; t < T; ++t) {
                const int r = R + t;
                m.pos[r] = pos0[s] + t;
                m.tok[r] = toks[r];
                m.nsr[r] = nsr;
                const int p1 = t >= 1 ? toks[r - 1] : prev1[s];
                const int p2 = t >= 2 ? toks[r - 2] : (t == 1 ? prev1[s] : prev2[s]);
                q40_ple_rows(toks[r], p1, p2, hp, m.rows[r].r);
                row_slot[r] = slots[s];
            }
            R += T;
        }
        m.sb[NS] = R;
        m.R = R;
        m.write_best = best_out ? 1 : 0;
        m.write_logits = !best_out || logits;
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            auto & Q = Y[c];
            bool re = false;
            for (int r = 0; r < R; ++r) {
                if (Q.w_bound[r] == row_slot[r]) continue;
                const int sl = row_slot[r];
                q4c_args & dst = Q.w_args[r];
                dst = Q.w_rows[r];
                dst.ptab = Q.slot_ptab_d[sl];
                dst.rope_shift = slot_rope_shift[sl];
                dst.rope3 = slot_rope3_n[sl] ? Q.slot_rope3[sl] : nullptr;
                dst.rope3_n = slot_rope3_n[sl];
                bind_slot_recr(c, sl, dst);
                dst.df_taps = Q.w_taps;
                Q.w_bound[r] = sl;
                re = true;
            }
            if (re) QR_CHECK(hipMemcpy(Q.w_args_d, Q.w_args, (size_t) R * sizeof(q4c_args), hipMemcpyHostToDevice));
            if (re && c == 0) wp_re++;
            if (c > 0) *Q.w_meta_h = m;
            QR_CHECK(hipMemcpyAsync(Q.w_meta_d, Q.w_meta_h, sizeof(q4w_meta), hipMemcpyHostToDevice, Q.v8_st));
        }
        const auto launch_of = [&](int c) {
            q4w_launch k;
            k.Ah = &Y[c].h; k.Ap = Y[c].w_args_d; k.ws = Y[c].w_ws; k.wm = Y[c].w_meta_d;
            k.R = R; k.NS = NS; k.sp = sp_any; k.ncu = Y[c].ncu; k.ob = Y[c].w_best_d; k.st = Y[c].v8_st; k.taps = taps;
            return k;
        };
        const auto wt1 = std::chrono::steady_clock::now();
        const int key = R | (NS << 8) | ((sp_any ? 1 : 0) << 16) | ((taps ? 1 : 0) << 17);
        bool use_gr = wide_graphs;
        hipGraphExec_t ge[QZ_NC] = {};
        for (int c = 0; c < QZ_NC && use_gr; ++c) {
            auto & Q = Y[c];
            for (auto & g : Q.w_graph) if (g.first == key) ge[c] = g.second;
            if (ge[c]) continue;
            on(c);
            const q4w_launch k = launch_of(c);
            const hipError_t err = qz_graph_capture(Q.v8_st, hipStreamCaptureModeThreadLocal, ge[c], [&] {
                q4w_enqueue(k);
                return hipGetLastError();
            });
            if (err != hipSuccess) {
                fprintf(stderr, "qwen4 wide: graph capture failed on card %d (%s); running direct\n", c, hipGetErrorString(err));
                wide_graphs = use_gr = false;
                break;
            }
            Q.w_graph.push_back({key, ge[c]});
            if (c == 0) wp_cap++;
        }
        const auto wt2 = std::chrono::steady_clock::now();
        if (use_gr) {
            for (int c = 0; c < QZ_NC; ++c) { on(c); QR_CHECK(hipGraphLaunch(ge[c], Y[c].v8_st)); }
        } else {   // sublayer by sublayer across the cards: neither queue fills while the other waits
            q4w_launch k[QZ_NC];
            for (int c = 0; c < QZ_NC; ++c) k[c] = launch_of(c);
            for (int part = -1; part <= 2 * NL; ++part)
                for (int c = 0; c < QZ_NC; ++c) { on(c); q4w_enqueue_part(k[c], part); }
            QR_CHECK(hipGetLastError());
        }
        if (best_out) {
            on(0);
            QR_CHECK(hipMemcpyAsync(Y[0].w_best_h, Y[0].w_best_d, (size_t) R * sizeof(int), hipMemcpyDeviceToHost, Y[0].v8_st));
        }
        for (int c = 0; c < QZ_NC; ++c) { on(c); QR_CHECK(hipStreamSynchronize(Y[c].v8_st)); }
        for (int c = 0; c < QZ_NC; ++c) qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos0[0]);
        if (best_out) memcpy(best_out, Y[0].w_best_h, (size_t) R * sizeof(int));
        if (wprof) {
            const auto wt3 = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            wp_ms[0] += ms(wt0, wt1); wp_ms[1] += ms(wt1, wt2); wp_ms[2] += ms(wt2, wt3);
            if (++wp_n % 100 == 0)
                fprintf(stderr, "qwen4 wide round: %d rounds, prep %.2f capture %.2f run %.2f ms a round; %d captures, %d rebinds\n",
                        wp_n, wp_ms[0] / wp_n, wp_ms[1] / wp_n, wp_ms[2] / wp_n, wp_cap, wp_re);
        }
    }

    void bind_slot_recr(int c, int sl, q4c_args & dst) const {
        const auto & Q = Y[c];
        const auto & K = C[c];
        const ptrdiff_t ple_off = K.ple_hist - K.recurrent;
        dst.recurrent = Q.slot_recr[sl];
        dst.ple_hist = Q.slot_recr[sl] + ple_off;
        dst.ple_pending = Q.slot_ple_pending[sl];
        for (int il = 0; il < NL; ++il) {
            if (!dst.L[il].recr || !q4_owns_layer(c, il)) continue;
            dst.L[il].gdn_hist = Q.slot_recr[sl] + (K.gdn_hist[il] - K.recurrent);
            dst.L[il].gdn_state = Q.slot_recr[sl] + (K.gdn_state[il] - K.recurrent);
            dst.L[il].gdn_rep_y = Q.slot_gdn_rep_y[sl][il];
            dst.L[il].gdn_rep_conv = Q.slot_gdn_rep_conv[sl][il];
            dst.L[il].gdn_rep_ba = Q.slot_gdn_rep_ba[sl][il];
        }
    }

    void batch_step(int S, const int * slots, const int * vtoks, const int * poses,
                    const int * prev1, const int * prev2, int * best_out = nullptr) {
        q4c_batch batch{};
        bool sp = false;
        for (int t = 0; t < S; ++t) {
            batch.tok[t] = vtoks[t];
            batch.pos[t] = poses[t];
            q40_ple_rows(vtoks[t], prev1[t], prev2[t], hp, batch.rows[t].r);
            if (sparse_attention && poses[t] >= QSA_FIRST) sp = true;
        }
        bool rebind = (S != batch_bound_S);
        for (int t = 0; !rebind && t < S; ++t)
            if (slots[t] != batch_bound_slots[t]) rebind = true;
        // with the drafter and the wide round's buffers: the rows' drafter taps into w_taps
        // ([row][5][D], as the wide round writes them), for the slots' drafter rings
        for (int c = 0; c < QZ_NC && !rebind; ++c)
            if (Y[c].h.df_taps && Y[c].w_taps && Y[c].batch_rows[0].df_taps != Y[c].w_taps) rebind = true;
        if (rebind) {
            batch_bound_S = S;
            for (int t = 0; t < S; ++t) batch_bound_slots[t] = slots[t];
        }
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            auto & Q = Y[c];
            if (rebind) {
                const auto & K = C[c];
                const ptrdiff_t ple_off = K.ple_hist - K.recurrent;
                for (int t = 0; t < S; ++t) {
                    const int sl = slots[t];
                    q4c_args & dst = Q.batch_rows[t];
                    dst = Q.rows[t];
                    dst.ptab = Q.slot_ptab_d[sl];
                    dst.recurrent = Q.slot_recr[sl];
                    dst.ple_hist = Q.slot_recr[sl] + ple_off;
                    dst.rope_shift = slot_rope_shift[sl];   // not the live request's (set_mm)
                    dst.rope3 = slot_rope3_n[sl] ? Q.slot_rope3[sl] : nullptr;
                    dst.rope3_n = slot_rope3_n[sl];
                    if (Q.h.df_taps && Q.w_taps) dst.df_taps = Q.w_taps;
                    for (int il = 0; il < NL; ++il) {
                        if (!dst.L[il].recr || !q4_owns_layer(c, il)) continue;
                        dst.L[il].gdn_hist = Q.slot_recr[sl] + (K.gdn_hist[il] - K.recurrent);
                        dst.L[il].gdn_state = Q.slot_recr[sl] + (K.gdn_state[il] - K.recurrent);
                    }
                }
                QR_CHECK(hipMemcpyAsync(Q.batch_verify, Q.batch_rows, (size_t) S * sizeof(q4c_args), hipMemcpyHostToDevice, 0));
            }
            int * ob = (best_out && q4_owns_head(c)) ? Q.out_drafts : nullptr;
            QR_CHECK(hipMemcpyAsync(Q.batch_d, &batch, sizeof(q4c_batch), hipMemcpyHostToDevice, 0));
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            auto go = [&](auto tc) {
                constexpr int TT = decltype(tc)::value;
                if (sp) hipLaunchKernelGGL((q4_verify<TT, true,  true>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.batch_verify, Q.batch_d, 0, 0, ob);
                else    hipLaunchKernelGGL((q4_verify<TT, false, true>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.batch_verify, Q.batch_d, 0, 0, ob);
            };
            switch (S) {
                // one stream (a batch whose others prefill or ended): the decode step's
                // cycle over the slot-bound row, bit-equal to a verify row (QZ_Q4_MSCHK)
                case 1: hipLaunchKernelGGL((q4_cycle<1, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.batch_verify, batch, poses[0], 0); break;
                case 2: go(std::integral_constant<int, 2>{}); break;
                case 3: go(std::integral_constant<int, 3>{}); break;
                case 4: go(std::integral_constant<int, 4>{}); break;
                case 5: go(std::integral_constant<int, 5>{}); break;
                case 6: go(std::integral_constant<int, 6>{}); break;
                case 7: go(std::integral_constant<int, 7>{}); break;
                default: go(std::integral_constant<int, 8>{}); break;
            }
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check_h(c, Y[c].xerr_h, (long long) poses[0]);
        }
        if (best_out && S == 1) best_out[0] = best_token(0);   // the cycle leaves its pick in the row's best
        else if (best_out) {
            on(Q4_HEAD0);
            QR_CHECK(hipMemcpy(best_out, Y[Q4_HEAD0].out_drafts, (size_t) S * sizeof(int), hipMemcpyDeviceToHost));
        }
    }

    // the commit_tail's engine side: the last round's accepted rows (pos0 - n_rep ..
    // pos0 - 1) into the persistent state, exactly as the next verify's lazy replay would
    // commit them. The MTP layer's K/V catch-up for the same rows is launch_mtp's.
    void commit_pending(int pos0, int n_rep, bool s0_done = false) {
        if (n_rep <= 0) return;
        const int c0 = (Q4_PP == 2 && s0_done) ? Q4_HEAD0 : 0;
        if constexpr (Q4_PP == 2) {
            if (s0_done) {
                for (int c = 0; c < Q4_HEAD0; ++c) {
                    on(c);
                    QR_CHECK(hipStreamSynchronize(Y[c].v8_st));
                }
            }
        }
        for (int c = c0; c < QZ_NC; c++) {
            on(c);
            auto & Q = Y[c];
            hipLaunchKernelGGL((q4_commit), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.d, pos0, n_rep);
            QR_CHECK(hipGetLastError());
        }
        for (int c = c0; c < QZ_NC; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos0);
        }
    }

    // Back-to-back greedy MTP draft + verify with ZERO host sync or H2D copy between kernels!
    void mtp_and_verify(int T, int n_cu, const q4c_mtp_cu (&cu)[Q4_TP],
                        int anchor, int pos, const float * const * draft_hidden,
                        int * drafts_out, int * best_out) {
        if constexpr (Q4_PP == 2) {
            // Overlap Stage 0's lazy GDN+PLE commit (cards 0,1) with Stage 1's MTP draft (cards 2,3)!
            const int n_draft = T - 1;
            commit_stage0_async(pos, n_cu);
            launch_mtp(n_cu, cu, anchor, pos, draft_hidden, n_draft, drafts_out);
            int vtoks[Q4_MTP_TMAX];
            vtoks[0] = anchor;
            for (int k = 0; k < n_draft; ++k) vtoks[1 + k] = drafts_out[k];
            verify(T, vtoks, pos, n_cu, best_out, nullptr, nullptr, 0);
            return;
        }
        const int n_draft = T - 1;
        const bool sp = sparse_attention && (pos + T - 1) >= QSA_FIRST;
        const int n = (int) toks.size();
        const int prev1 = n >= 1 ? toks[n - 1] : -1;
        const int prev2 = n >= 2 ? toks[n - 2] : -1;
        // Interleaved launch: kick off q4_mtp_cycle on all cards FIRST so all GPUs start simultaneously,
        // then enqueue q4_verify while GPUs are already executing q4_mtp_cycle!
        for (int c = 0; c < Q4_TP; c++) {
            on(c);
            auto & Q = Y[c];
            hipStream_t st = Q.v8_st ? Q.v8_st : (hipStream_t) 0;
            enqueue_mtp_steps(c, n_cu, cu[c], anchor, pos, draft_hidden[c],
                              n_draft, Q.out_drafts, Q.batch_d, Q.hp_d, prev1, prev2, st);
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < Q4_TP; c++) {
            on(c);
            auto & Q = Y[c];
            hipStream_t st = Q.v8_st ? Q.v8_st : (hipStream_t) 0;
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), st));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
            }
            if (c == 0 && Q.v8_best_h)
                QR_CHECK(hipMemcpyAsync(Q.v8_best_h, Q.out_drafts, (size_t) (Q4_MTP_TMAX + T) * sizeof(int), hipMemcpyDeviceToHost, st));
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < Q4_TP; c++) {
            on(c);
            hipStream_t st = Y[c].v8_st ? Y[c].v8_st : (hipStream_t) 0;
            QR_CHECK(hipStreamSynchronize(st));
            qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos);
        }
        if (Y[0].v8_best_h) {
            for (int k = 0; k < n_draft; ++k) drafts_out[k] = Y[0].v8_best_h[k];
            for (int k = 0; k < T; ++k) best_out[k] = Y[0].v8_best_h[Q4_MTP_TMAX + k];
        } else {
            int res[2 * Q4_MTP_TMAX];
            on(0);
            QR_CHECK(hipMemcpy(res, Y[0].out_drafts, sizeof(res), hipMemcpyDeviceToHost));
            for (int k = 0; k < n_draft; ++k) drafts_out[k] = res[k];
            for (int k = 0; k < T; ++k) best_out[k] = res[Q4_MTP_TMAX + k];
        }
    }

    // On-GPU 0-ULP keyed-Gumbel sampled MTP (T=2 or T=3) + verify:
    // - Q4_PP == 1 (TP2 / TP4): zero host sync between MTP draft and verify!
    // - Q4_PP == 2 (TP2xPP2): overlaps Stage-0 q4_commit with Stage-1 MTP, skips 16 KB topk D2H & CPU sample_pinned!
    void mtp_and_verify_keyed(int T, int n_cu, const q4c_mtp_cu (&cu)[Q4_TP],
                              int anchor, int pos, const float * const * draft_hidden,
                              const q4c_samp_cfg & scfg, int * drafts_out,
                              float2 * const * topk_d, float2 * const * topk_h,
                              int * sampled_out = nullptr) {
        const int n_draft = T - 1;
        const bool sp = sparse_attention && (pos + T - 1) >= QSA_FIRST;
        if constexpr (Q4_PP == 2) {
            commit_stage0_async(pos, n_cu);
            for (int lc = 0; lc < Q4_TP; ++lc) {
                const int c = Q4_HEAD0 + lc;
                on(c);
                auto & Q = Y[c];
                hipStream_t st = Q.v8_st ? Q.v8_st : (hipStream_t) 0;
                for (int step = 0; step < n_draft; ++step) {
                    const bool need3 = (step == 0 && n_cu >= 2);
                    QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), st));
                    if (!need3)
                        hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, st,
                                           Q.bst, Q.draft, n_cu, cu[lc], anchor, pos, draft_hidden[lc],
                                           n_draft, (int *) nullptr, (q4c_batch *) nullptr, (const hparams *) nullptr,
                                           -1, -1, step, Q.out_drafts);
                    else
                        hipLaunchKernelGGL((q4_mtp_cycle<3>), dim3(Q.ncu), dim3(CY_T), 0, st,
                                           Q.bst, Q.draft, n_cu, cu[lc], anchor, pos, draft_hidden[lc],
                                           n_draft, (int *) nullptr, (q4c_batch *) nullptr, (const hparams *) nullptr,
                                           -1, -1, step, Q.out_drafts);
                    qz_topk_rows<<<QZ_TOPK_NB, 256, 0, st>>>(C[c].logits, nvl, lc * nvl, topk_d[lc]);
                    k_q4_mtp_sample_keyed<<<1, 512, 0, st>>>(Q.draft, topk_d[lc], scfg, (int64_t) (pos + 1 + step),
                                                             Q.out_drafts, nullptr, nullptr, anchor, -1, -1, step, n_draft);
                }
                if (lc == 0 && Q.v8_best_h)
                    QR_CHECK(hipMemcpyAsync(Q.v8_best_h, Q.out_drafts, (size_t) n_draft * sizeof(int), hipMemcpyDeviceToHost, st));
                QR_CHECK(hipGetLastError());
            }
            for (int lc = 0; lc < Q4_TP; ++lc) {
                const int c = Q4_HEAD0 + lc;
                on(c);
                hipStream_t st = Y[c].v8_st ? Y[c].v8_st : (hipStream_t) 0;
                QR_CHECK(hipStreamSynchronize(st));
                qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos);
            }
            if (Y[Q4_HEAD0].v8_best_h) {
                for (int k = 0; k < n_draft; ++k) drafts_out[k] = Y[Q4_HEAD0].v8_best_h[k];
            } else {
                on(Q4_HEAD0);
                QR_CHECK(hipMemcpy(drafts_out, Y[Q4_HEAD0].out_drafts, (size_t) n_draft * sizeof(int), hipMemcpyDeviceToHost));
            }
            int vtoks[Q4_MTP_TMAX];
            vtoks[0] = anchor;
            for (int k = 0; k < n_draft; ++k) vtoks[1 + k] = drafts_out[k];
            verify(T, vtoks, pos, n_cu, nullptr, topk_d, topk_h, 0);
            return;
        }
        const int n = (int) toks.size();
        const int prev1 = n >= 1 ? toks[n - 1] : -1;
        const int prev2 = n >= 2 ? toks[n - 2] : -1;
        // Interleaved launch: kick off step-0 q4_mtp_cycle on all cards FIRST so all GPUs start simultaneously,
        // hiding the remaining 24+ HIP launches completely behind q4_mtp_cycle's ~470 us execution!
        for (int c = 0; c < Q4_TP; ++c) {
            on(c);
            auto & Q = Y[c];
            hipStream_t st = Q.v8_st ? Q.v8_st : (hipStream_t) 0;
            const bool need3 = (n_cu >= 2);
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), st));
            if (!need3)
                hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, st,
                                   Q.bst, Q.draft, n_cu, cu[c], anchor, pos, draft_hidden[c],
                                   n_draft, (int *) nullptr, (q4c_batch *) nullptr, (const hparams *) nullptr,
                                   -1, -1, 0, Q.out_drafts);
            else
                hipLaunchKernelGGL((q4_mtp_cycle<3>), dim3(Q.ncu), dim3(CY_T), 0, st,
                                   Q.bst, Q.draft, n_cu, cu[c], anchor, pos, draft_hidden[c],
                                   n_draft, (int *) nullptr, (q4c_batch *) nullptr, (const hparams *) nullptr,
                                   -1, -1, 0, Q.out_drafts);
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < Q4_TP; ++c) {
            on(c);
            auto & Q = Y[c];
            hipStream_t st = Q.v8_st ? Q.v8_st : (hipStream_t) 0;
            qz_topk_rows<<<QZ_TOPK_NB, 256, 0, st>>>(C[c].logits, nvl, c * nvl, topk_d[c]);
            k_q4_mtp_sample_keyed<<<1, 512, 0, st>>>(Q.draft, topk_d[c], scfg, (int64_t) (pos + 1),
                                                     Q.out_drafts, Q.batch_d, Q.hp_d, anchor, prev1, prev2, 0, n_draft);
            for (int step = 1; step < n_draft; ++step) {
                QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), st));
                hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, st,
                                   Q.bst, Q.draft, n_cu, cu[c], anchor, pos, draft_hidden[c],
                                   n_draft, (int *) nullptr, (q4c_batch *) nullptr, (const hparams *) nullptr,
                                   -1, -1, step, Q.out_drafts);
                qz_topk_rows<<<QZ_TOPK_NB, 256, 0, st>>>(C[c].logits, nvl, c * nvl, topk_d[c]);
                k_q4_mtp_sample_keyed<<<1, 512, 0, st>>>(Q.draft, topk_d[c], scfg, (int64_t) (pos + 1 + step),
                                                         Q.out_drafts, Q.batch_d, Q.hp_d, anchor, prev1, prev2, step, n_draft);
            }
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), st));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, st, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr);
            }
            qz_topk_tab tab{};
            for (int r = 0; r < T; ++r) tab.p[r] = r == 0 ? C[c].logits : Q.rows[r].logits;
            qz_topk_rows_tab<<<dim3(QZ_TOPK_NB, T), 256, 0, st>>>(tab, nvl, c * nvl, topk_d[c]);
            if (sampled_out) {
                if (T == 2) k_q4_verify_sample_keyed<2><<<1, 512, 0, st>>>(Q.verify, topk_d[c], scfg, (int64_t) (pos + 1), Q.out_drafts + Q4_MTP_TMAX);
                else        k_q4_verify_sample_keyed<3><<<1, 512, 0, st>>>(Q.verify, topk_d[c], scfg, (int64_t) (pos + 1), Q.out_drafts + Q4_MTP_TMAX);
                if (c == 0 && Q.v8_best_h)
                    QR_CHECK(hipMemcpyAsync(Q.v8_best_h, Q.out_drafts, (size_t) (Q4_MTP_TMAX + T) * sizeof(int), hipMemcpyDeviceToHost, st));
            } else {
                QR_CHECK(hipMemcpyAsync(topk_h[c], topk_d[c],
                                        (size_t) T * QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                        hipMemcpyDeviceToHost, st));
                if (c == 0 && Q.v8_best_h)
                    QR_CHECK(hipMemcpyAsync(Q.v8_best_h, Q.out_drafts, (size_t) n_draft * sizeof(int), hipMemcpyDeviceToHost, st));
            }
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < Q4_TP; ++c) {
            on(c);
            hipStream_t st = Y[c].v8_st ? Y[c].v8_st : (hipStream_t) 0;
            QR_CHECK(hipStreamSynchronize(st));
            qz_xerr_check_h(c, Y[c].xerr_h, (long long) pos);
        }
        if (Y[0].v8_best_h) {
            for (int k = 0; k < n_draft; ++k) drafts_out[k] = Y[0].v8_best_h[k];
            if (sampled_out) for (int k = 0; k < T; ++k) sampled_out[k] = Y[0].v8_best_h[Q4_MTP_TMAX + k];
        } else {
            int res[2 * Q4_MTP_TMAX];
            on(0);
            QR_CHECK(hipMemcpy(res, Y[0].out_drafts, (size_t) (Q4_MTP_TMAX + T) * sizeof(int), hipMemcpyDeviceToHost));
            for (int k = 0; k < n_draft; ++k) drafts_out[k] = res[k];
            if (sampled_out) for (int k = 0; k < T; ++k) sampled_out[k] = res[Q4_MTP_TMAX + k];
        }
    }

    int step(int tok, int pos, bool capture_mix = false) {
        const int n = (int) toks.size();
        q4c_batch batch = {{tok, 0}, {}};
        q40_ple_rows(tok, n ? toks[n - 1] : -1, n >= 2 ? toks[n - 2] : -1, hp, batch.rows[0].r);
        toks.push_back(tok);
        launch<1>(batch, pos, dump.on || capture_mix ? 1 : 0);
        const int best = best_token();
        if (dump.dflash2_taps && dump.on) {
            for (int il : DF_TAP_LAYERS) {
                const int sc = q4_owns_layer(Q4_HEAD0, il) ? Q4_HEAD0 : 0;
                on(sc);
                dump.addf(nm("dflash2_tap", il), 0, Y[sc].h.dbg.mix + (size_t) il * 2 * D, {D});
            }
        }
        if (dump.full()) {
            on(0);
            const q4c_dbg & G = Y[0].h.dbg;
            for (int il = 0; il < NL; il++) {
                if (il == PLE_LAYER) dump.addf("ple_embd", 0, C[0].emb, {PLE_HEADS * PLE_DIM});
                dump.addf(nm(C[0].ly[il].recr ? "linear_attn_out" : "attn_output", il), 0, G.blk + (size_t) il * 2 * D, {D});
                dump.addf(nm("hc_mixed", il), 0, G.mix + (size_t) il * 2 * D, {D});
                dump.addf(nm("hc_mixed", il), 1, G.mix + ((size_t) il * 2 + 1) * D, {D});
                dump.addf(nm("hc_combine", il), 0, G.comb + (size_t) il * 2 * HCD, {HC, D});
                dump.addi(nm("ffn_moe_topk", il), 0, G.ids + il * NE_USED, NE_USED);
                dump.addf(nm("ffn_out", il), 0, G.blk + ((size_t) il * 2 + 1) * D, {D});
                dump.addf(nm("l_last", il), 0, G.comb + ((size_t) il * 2 + 1) * HCD, {HC, D});
            }
            dump.addf("result_norm", 0, G.head, {D});
        }
        if (dump.full()) {
            fetch_logits();
            dump.addh("result_output", 0, last_logits.data(), {Q4_TP * (int64_t) nvl});
        }
        return best;
    }
};

extern "C" int qz_qwen4_m2b_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir) {
    return qr_drive<q4c_engine>(model, prompt, n, n_gen, gen, dump_dir, "m2b");
}
