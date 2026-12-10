// Qwen4 decode workspaces, kernel dispatch, and verifier graph lifecycle.
#pragma once

#include "qwen4_cycle.h"
#include "qwen4_verify_graph.h"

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
    int * slot_ptab_d[Q4_BMAX] = {};
    std::vector<int> slot_ptab_h[Q4_BMAX];
    float * slot_mtp_h[Q4_BMAX] = {};
    float * slot_R_hist[Q4_BMAX] = {};
    q4c_batch * batch_d = nullptr;
    hparams * hp_d = nullptr;
    int * out_drafts = nullptr;
    q4_draft_dist * draft_dist_d = nullptr;
#if QZ_NC == 4
    unsigned int * batch_flag_mine = nullptr, * batch_flag_dst = nullptr;
    q4c_batch * batch_peer = nullptr;
#endif
    qz_barrier_state * bst = nullptr;
    q4_v8_ws * v8_ws = nullptr;
    q4_v8_meta * v8_meta_h = nullptr;
    int * v8_best_h = nullptr;
    hipStream_t v8_st = nullptr;
    hipGraphExec_t v8_graph[4] = {nullptr, nullptr, nullptr, nullptr}; // [0..1]=T8 dense/sparse, [2..3]=T4 dense/sparse
    int ncu = 0;
};

struct q4c_engine : qr_engine {
    q4c_card Y[QZ_NC];
    bool use_verify = false;
    bool use_batch = false;
    q4_draft_dist * draft_dist_h = nullptr;
#if QZ_NC == 4
    unsigned int pp_batch_seq = 0;
#endif
    int batch_bound_S = 0;
    int batch_bound_slots[Q4_BMAX] = {-1, -1, -1, -1, -1, -1, -1, -1};
    bool v8_use_graphs = false;
    bool v8_graph_init = false;

    std::mutex v8_mu;
    std::condition_variable v8_cv;
    std::thread v8_c1_thr;
    bool v8_c1_stop = false;
    bool v8_c1_work = false;
    bool v8_c1_use_gr = false;
    bool v8_c1_sp = false;
    int v8_c1_T = V8_T;
    hipError_t v8_c1_err = hipSuccess;

    static inline void vg_enqueue(int T, bool sp, const q4c_card & Q) {
        if (T == 4) {
            if (sp) q4_vg_enqueue<4, true>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
            else    q4_vg_enqueue<4, false>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
        } else {
            if (sp) q4_vg_enqueue<8, true>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
            else    q4_vg_enqueue<8, false>(Q.h, Q.verify, Q.v8_ws, Q.out_drafts, Q.ncu, Q.v8_st);
        }
    }

    void v8_start_c1_worker() {
        if (v8_c1_thr.joinable()) return;
        v8_c1_thr = std::thread([this]() {
            (void) hipSetDevice(1);
            std::unique_lock<std::mutex> lk(v8_mu);
            while (true) {
                v8_cv.wait(lk, [this]() { return v8_c1_work || v8_c1_stop; });
                if (v8_c1_stop) break;
                const bool use_gr = v8_c1_use_gr;
                const bool sp = v8_c1_sp;
                const int T = v8_c1_T;
                const int gi = (T == 4 ? 2 : 0) + (sp ? 1 : 0);
                lk.unlock();
                auto & Q = Y[1];
                hipError_t err = hipSetDevice(1);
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
                if (err == hipSuccess)
                    err = hipStreamSynchronize(Q.v8_st);
                lk.lock();
                v8_c1_err = err;
                v8_c1_work = false;
                v8_cv.notify_one();
            }
        });
    }

    ~q4c_engine() {
        if (v8_c1_thr.joinable()) {
            {
                std::lock_guard<std::mutex> lk(v8_mu);
                v8_c1_stop = true;
            }
            v8_cv.notify_all();
            v8_c1_thr.join();
        }
        if (draft_dist_h) { (void) hipHostFree(draft_dist_h); draft_dist_h = nullptr; }
        for (int c = 0; c < QZ_NC; ++c) {
            if (Y[c].v8_graph[0] || Y[c].v8_graph[1] || Y[c].v8_graph[2] || Y[c].v8_graph[3] ||
                Y[c].v8_st || Y[c].v8_meta_h || Y[c].v8_best_h) {
                on(c);
                for (int gi = 0; gi < 4; ++gi) {
                    if (Y[c].v8_graph[gi]) { (void) hipGraphExecDestroy(Y[c].v8_graph[gi]); Y[c].v8_graph[gi] = nullptr; }
                }
                if (Y[c].v8_st) { (void) hipStreamDestroy(Y[c].v8_st); Y[c].v8_st = nullptr; }
                if (Y[c].v8_meta_h) { (void) hipHostFree(Y[c].v8_meta_h); Y[c].v8_meta_h = nullptr; }
                if (Y[c].v8_best_h) { (void) hipHostFree(Y[c].v8_best_h); Y[c].v8_best_h = nullptr; }
            }
        }
    }

    static void bind(q4c_layer & y, const qr_card & K, int il) {
        const qr_layer & l = K.ly[il];
        for (int b = 0; b < 2; b++) { y.hc_norm[b] = l.hc_norm[b]; y.hc_di[b] = l.hc_di[b]; y.hc_up[b] = l.hc_up[b]; }
        y.qkvz = l.qkvz; y.ba = l.ba; y.ssm_out = l.ssm_out;
        y.conv = l.conv; y.dt = l.dt; y.a = l.a; y.ssm_norm = l.ssm_norm;
        if (l.recr) { y.gdn_hist = K.gdn_hist[il]; y.gdn_state = K.gdn_state[il]; }
        y.wq = l.wq; y.wk = l.wk; y.wv = l.wv; y.wo = l.wo; y.qn = l.qn; y.kn = l.kn;
        y.kc = K.kc[il]; y.vc = K.vc[il]; y.index = l.index;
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
            A.y = alloc<float>((size_t) K.ly[q4_layer_begin(c)].qkvz.N + 2 * QR_HVL);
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
            A.xin_mine = mailbox<float>((Q4_XV_OFF + 2 * (size_t) (need_v ? verify_rows : 1) * D) * sizeof(float), c, "qwen4 xin");   // [0, 2 D) one-row kernels, then the verify's
            A.xflag_mine = mailbox<unsigned int>(64, c, "qwen4 xflag");
            A.xseq = alloc<unsigned int>(1);
            A.xerr = alloc<int>(8);
            A.card = q4_local(c); A.eps = hp.eps; A.rope_base = hp.rope_base; A.escale = hp.expert_scale;
#if QZ_NC == 4
            // the stage handoff: stage 0 pushes its rows' R into stage 1's mailbox (2 slots)
            A.stage = q4_stage(c);
            A.pp_seq = alloc<unsigned int>(1);
            if (A.stage == 1) {
                A.pp_in_mine = mailbox<float>((size_t) 2 * (need_v ? verify_rows : 1) * HCD * sizeof(float), c, "qwen4 pp_in");
                A.pp_flag_mine = mailbox<unsigned int>(64, c, "qwen4 pp_flag");
            } else {
                Q.batch_flag_mine = mailbox<unsigned int>(64, c, "qwen4 bflag");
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
                    S.y = alloc<float>((size_t) K.ly[q4_layer_begin(c)].qkvz.N + 2 * QR_HVL, false);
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
#if QZ_NC == 4
                Q.batch_d = (A.stage == 0) ? mailbox<q4c_batch>(sizeof(q4c_batch), c, "qwen4 batch") : alloc<q4c_batch>(1, false);
#else
                Q.batch_d = alloc<q4c_batch>(1, false);
#endif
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
                    if (c == Q4_HEAD0) {
                        Q.draft_dist_d = alloc<q4_draft_dist>(1, false);
                        QR_CHECK(hipHostMalloc(&draft_dist_h, sizeof(q4_draft_dist), hipHostMallocDefault));
                    }
                }
                if (use_batch) {
                    const int n_logical = (int) K.ptab_h.size();
                    const int trash = K.pool_pages - 1;
                    Q.batch_verify = alloc<q4c_args>(Q4_BMAX, false);
                    for (int sl = 0; sl < Q4_BMAX; ++sl) {
                        Q.slot_recr[sl] = alloc<float>(QR_RECURRENT, false);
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
#if QZ_NC == 4
            if (q4_stage(c) == 0) {
                Y[c].h.pp_in_dst = Y[c + 2].h.pp_in_mine;
                Y[c].h.pp_flag_dst = Y[c + 2].h.pp_flag_mine;
            } else {
                Y[c].batch_peer = Y[c - 2].batch_d;
                Y[c].batch_flag_dst = Y[c - 2].batch_flag_mine;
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
#if QZ_NC == 4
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
        last_logits.resize((size_t) 2 * nvl);
        for (int lc = 0; lc < 2; lc++) {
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
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
        }
    }

    void launch_mtp(int n_cu, const q4c_mtp_cu (&cu)[2],
                    int draft_tok, int draft_pos, const float * const * draft_hidden,
                    int n_draft, int * drafts_out,
                    float2 * const * topk_d = nullptr, float2 * const * topk_h = nullptr) {
        const bool need3 = (n_cu >= 2) || (n_draft >= 2);
        for (int lc = 0; lc < 2; lc++) {   // the head pair (cards 0, 1 on two cards)
            const int c = Q4_HEAD0 + lc;
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (!need3)
                hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                   Q.bst, Q.draft,
                                   n_cu, cu[lc],
                                   draft_tok, draft_pos, draft_hidden[lc],
                                   n_draft, drafts_out ? Q.out_drafts : nullptr,
                                   (q4c_batch *) nullptr, (const hparams *) nullptr, -1, -1);
            else
                hipLaunchKernelGGL((q4_mtp_cycle<3>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                   Q.bst, Q.draft,
                                   n_cu, cu[lc],
                                   draft_tok, draft_pos, draft_hidden[lc],
                                   n_draft, drafts_out ? Q.out_drafts : nullptr,
                                   (q4c_batch *) nullptr, (const hparams *) nullptr, -1, -1);
            if (topk_d && topk_h) {
                qz_topk_rows<<<QZ_TOPK_NB, 256, 0, 0>>>(C[c].logits, nvl, lc * nvl, topk_d[lc]);
                QR_CHECK(hipMemcpyAsync(topk_h[lc], topk_d[lc],
                                        (size_t) QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                        hipMemcpyDeviceToHost, 0));
            }
            QR_CHECK(hipGetLastError());
        }
        for (int lc = 0; lc < 2; lc++) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) draft_pos);
        }
        if (drafts_out) {
            on(Q4_HEAD0);
            QR_CHECK(hipMemcpy(drafts_out, Y[Q4_HEAD0].out_drafts, (size_t) n_draft * sizeof(int), hipMemcpyDeviceToHost));
        }
    }

    int best_token(int row = 0) {
        float bv[2]; int bi[2];
        for (int lc = 0; lc < 2; lc++) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            const auto & A = row == 0 ? Y[c].h : Y[c].rows[row];
            QR_CHECK(hipMemcpy(&bv[lc], A.best_v, sizeof(float), hipMemcpyDeviceToHost));
            QR_CHECK(hipMemcpy(&bi[lc], A.best_i, sizeof(int), hipMemcpyDeviceToHost));
        }
        return bv[1] > bv[0] ? bi[1] : bi[0];
    }

    void bind_df_taps(float * t0, float * t1) {
        float * pt[2] = {t0, t1};
        for (int c = 0; c < 2; ++c) {
            on(c);
            Y[c].h.df_taps = pt[c];
            Y[c].rows[0].df_taps = pt[c];
            if (Y[c].verify)
                QR_CHECK(hipMemcpy(Y[c].verify, Y[c].rows, sizeof(q4c_args), hipMemcpyHostToDevice));
        }
    }

    void verify(int T, const int * vtoks, int pos, int n_rep, int * best_out = nullptr,
                float2 * const * topk_d = nullptr, float2 * const * topk_h = nullptr) {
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
        static const bool v4_use_mega = qz_env_on("QZ_QWEN4_V4_MEGA");
        if (Q4_PP == 1 && (T == V8_T || (T == 4 && !v4_use_mega)) && Y[0].v8_ws && Y[1].v8_ws) {
            const int gi = (T == 4 ? 2 : 0) + (sp ? 1 : 0);
            q4_v8_meta meta{};
            meta.pos0 = pos;
            meta.n_rep = n_rep;
            meta.write_best = best_out ? 1 : 0;
            meta.batch = batch;
            if (!v8_graph_init) {
                v8_use_graphs = !no_graphs && (qz_link == QZ_LINK_P2P);
                v8_graph_init = true;
            }
            if (v8_use_graphs && (!Y[0].v8_graph[gi] || !Y[1].v8_graph[gi])) {
                bool cap_ok = true;
                for (int c = 0; c < 2 && cap_ok; ++c) {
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
                    for (int c = 0; c < 2; ++c) {
                        if (Y[c].v8_graph[gi]) {
                            on(c);
                            (void) hipGraphExecDestroy(Y[c].v8_graph[gi]);
                            Y[c].v8_graph[gi] = nullptr;
                        }
                    }
                    v8_use_graphs = false;
                }
            }
            const bool use_gr = v8_use_graphs && Y[0].v8_graph[gi] && Y[1].v8_graph[gi];
            v8_start_c1_worker();
            *Y[0].v8_meta_h = meta;
            *Y[1].v8_meta_h = meta;
            {
                std::lock_guard<std::mutex> lk(v8_mu);
                v8_c1_use_gr = use_gr;
                v8_c1_sp = sp;
                v8_c1_T = T;
                v8_c1_err = hipSuccess;
                v8_c1_work = true;
            }
            v8_cv.notify_one();
            {
                on(0);
                auto & Q = Y[0];
                QR_CHECK(hipMemcpyAsync(&Q.v8_ws->meta, Q.v8_meta_h, sizeof(q4_v8_meta), hipMemcpyHostToDevice, Q.v8_st));
                if (use_gr) {
                    QR_CHECK(hipGraphLaunch(Q.v8_graph[gi], Q.v8_st));
                } else {
                    vg_enqueue(T, sp, Q);
                    QR_CHECK(hipGetLastError());
                }
                if (best_out)
                    QR_CHECK(hipMemcpyAsync(Q.v8_best_h, Q.out_drafts, (size_t) T * sizeof(int), hipMemcpyDeviceToHost, Q.v8_st));
                QR_CHECK(hipStreamSynchronize(Q.v8_st));
            }
            {
                std::unique_lock<std::mutex> lk(v8_mu);
                v8_cv.wait(lk, [this]() { return !v8_c1_work; });
                QR_CHECK(v8_c1_err);
            }
            for (int c = 0; c < 2; ++c) {
                on(c);
                qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
            }
            if (best_out)
                memcpy(best_out, Y[0].v8_best_h, (size_t) T * sizeof(int));
            if (topk_d && topk_h) {
                for (int lc = 0; lc < 2; ++lc) {
                    on(lc);
                    qz_topk_ptrs ptrs{};
                    for (int r = 0; r < T; ++r) ptrs.p[r] = r == 0 ? C[lc].logits : Y[lc].rows[r].logits;
                    qz_topk_rows_ptrs<<<dim3(QZ_TOPK_NB, T), 256, 0, Y[lc].v8_st>>>(ptrs, nvl, lc * nvl, topk_d[lc]);
                    QR_CHECK(hipMemcpyAsync(topk_h[lc], topk_d[lc],
                                            (size_t) T * QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                            hipMemcpyDeviceToHost, Y[lc].v8_st));
                    QR_CHECK(hipGetLastError());
                }
                for (int lc = 0; lc < 2; ++lc) {
                    on(lc);
                    QR_CHECK(hipStreamSynchronize(Y[lc].v8_st));
                }
            }
            return;
        }
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            auto & Q = Y[c];
            int * ob = (best_out && q4_owns_head(c)) ? Q.out_drafts : nullptr;
            QR_CHECK(hipMemcpyAsync(Q.batch_d, &batch, sizeof(q4c_batch), hipMemcpyHostToDevice, 0));
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_rep, ob);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_rep, ob);
            } else if (T == 3) {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_rep, ob);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_rep, ob);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<4, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_rep, ob);
                else    hipLaunchKernelGGL((q4_verify<4, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_rep, ob);
            }
            if (topk_d && topk_h && q4_owns_head(c)) {
                const int lc = c - Q4_HEAD0;
                qz_topk_ptrs ptrs{};
                for (int r = 0; r < T; ++r) ptrs.p[r] = r == 0 ? C[c].logits : Y[c].rows[r].logits;
                qz_topk_rows_ptrs<<<dim3(QZ_TOPK_NB, T), 256, 0, 0>>>(ptrs, nvl, lc * nvl, topk_d[lc]);
                QR_CHECK(hipMemcpyAsync(topk_h[lc], topk_d[lc],
                                        (size_t) T * QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                        hipMemcpyDeviceToHost, 0));
            }
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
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

    void slot_copy_live(int sl) {
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            QR_CHECK(hipMemcpy(Y[c].slot_recr[sl], C[c].recurrent,
                               QR_RECURRENT * sizeof(float), hipMemcpyDeviceToDevice));
            if (use_mtp && q4_owns_head(c))
                QR_CHECK(hipMemcpy(Y[c].slot_mtp_h[sl], C[c].mtp_hidden,
                                   HCD * sizeof(float), hipMemcpyDeviceToDevice));
        }
    }

    void batch_step(int S, const int * slots, const int * vtoks, const int * poses,
                    const int * prev1, const int * prev2, int * best_out = nullptr,
                    float2 * const * topk_d = nullptr, float2 * const * topk_h = nullptr) {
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
                case 2: go(std::integral_constant<int, 2>{}); break;
                case 3: go(std::integral_constant<int, 3>{}); break;
                case 4: go(std::integral_constant<int, 4>{}); break;
                case 5: go(std::integral_constant<int, 5>{}); break;
                case 6: go(std::integral_constant<int, 6>{}); break;
                case 7: go(std::integral_constant<int, 7>{}); break;
                default: go(std::integral_constant<int, 8>{}); break;
            }
            if (topk_d && topk_h && q4_owns_head(c)) {
                const int lc = c - Q4_HEAD0;
                qz_topk_ptrs ptrs{};
                for (int r = 0; r < S; ++r) ptrs.p[r] = r == 0 ? C[c].logits : Y[c].rows[r].logits;
                qz_topk_rows_ptrs<<<dim3(QZ_TOPK_NB, S), 256, 0, 0>>>(ptrs, nvl, lc * nvl, topk_d[lc]);
                QR_CHECK(hipMemcpyAsync(topk_h[lc], topk_d[lc],
                                        (size_t) S * QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                        hipMemcpyDeviceToHost, 0));
            }
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) poses[0]);
        }
        if (best_out) {
            on(Q4_HEAD0);
            QR_CHECK(hipMemcpy(best_out, Y[Q4_HEAD0].out_drafts, (size_t) S * sizeof(int), hipMemcpyDeviceToHost));
        }
    }

    // the commit_tail's engine side: the last round's accepted rows (pos0 - n_rep ..
    // pos0 - 1) into the persistent state, exactly as the next verify's lazy replay would
    // commit them. The MTP layer's K/V catch-up for the same rows is launch_mtp's.
    void commit_pending(int pos0, int n_rep) {
        if (n_rep <= 0) return;
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            auto & Q = Y[c];
            hipLaunchKernelGGL((q4_commit), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.d, pos0, n_rep);
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos0);
        }
    }

    // Back-to-back greedy MTP draft + verify with ZERO host sync or H2D copy between kernels!
    void mtp_and_verify(int T, int n_cu, const q4c_mtp_cu (&cu)[2],
                        int anchor, int pos, const float * const * draft_hidden,
                        int * drafts_out, int * best_out) {
        const int n_draft = T - 1;
        const bool need3 = (n_cu >= 2) || (n_draft >= 2);
        const bool sp = sparse_attention && (pos + T - 1) >= QSA_FIRST;
        const int n = (int) toks.size();
        const int prev1 = n >= 1 ? toks[n - 1] : -1;
        const int prev2 = n >= 2 ? toks[n - 2] : -1;
#if QZ_NC == 4
        if (++pp_batch_seq == 0) pp_batch_seq = 1;
        const unsigned int bseq = pp_batch_seq;
        // Stage 0 (cards 0,1): launch q4_verify waiting on P2P batch_d from stage 1
        for (int c = 0; c < 2; c++) {
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr, Q.batch_flag_mine, bseq);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr, Q.batch_flag_mine, bseq);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr, Q.batch_flag_mine, bseq);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr, Q.batch_flag_mine, bseq);
            }
            QR_CHECK(hipGetLastError());
        }
        // Stage 1 (cards 2,3): q4_mtp_cycle pushes batch_d over P2P to stage 0, then queues q4_verify back-to-back!
        for (int lc = 0; lc < 2; lc++) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (!need3)
                hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                   Q.bst, Q.draft,
                                   n_cu, cu[lc],
                                   anchor, pos, draft_hidden[lc],
                                   n_draft, Q.out_drafts,
                                   Q.batch_d, Q.hp_d, prev1, prev2,
                                   Q.batch_peer, Q.batch_flag_dst, bseq);
            else
                hipLaunchKernelGGL((q4_mtp_cycle<3>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                   Q.bst, Q.draft,
                                   n_cu, cu[lc],
                                   anchor, pos, draft_hidden[lc],
                                   n_draft, Q.out_drafts,
                                   Q.batch_d, Q.hp_d, prev1, prev2,
                                   Q.batch_peer, Q.batch_flag_dst, bseq);
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
            }
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
        }
        int res[2 * Q4_MTP_TMAX];
        on(Q4_HEAD0);
        QR_CHECK(hipMemcpy(res, Y[Q4_HEAD0].out_drafts, sizeof(res), hipMemcpyDeviceToHost));
        for (int k = 0; k < n_draft; ++k) drafts_out[k] = res[k];
        for (int k = 0; k < T; ++k) best_out[k] = res[Q4_MTP_TMAX + k];
#else
        for (int c = 0; c < 2; c++) {
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (!need3)
                hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                   Q.bst, Q.draft,
                                   n_cu, cu[c],
                                   anchor, pos, draft_hidden[c],
                                   n_draft, Q.out_drafts,
                                   Q.batch_d, Q.hp_d, prev1, prev2);
            else
                hipLaunchKernelGGL((q4_mtp_cycle<3>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                   Q.bst, Q.draft,
                                   n_cu, cu[c],
                                   anchor, pos, draft_hidden[c],
                                   n_draft, Q.out_drafts,
                                   Q.batch_d, Q.hp_d, prev1, prev2);
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, Q.out_drafts + Q4_MTP_TMAX);
            }
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
        }
        int res[2 * Q4_MTP_TMAX];
        on(0);
        QR_CHECK(hipMemcpy(res, Y[0].out_drafts, sizeof(res), hipMemcpyDeviceToHost));
        for (int k = 0; k < n_draft; ++k) drafts_out[k] = res[k];
        for (int k = 0; k < T; ++k) best_out[k] = res[Q4_MTP_TMAX + k];
#endif
    }

    // Back-to-back sampled MTP draft (1..2 steps) + verify + parallel top-K with ZERO host sync!
    void mtp_and_verify_sampled(int T, int n_cu, const q4c_mtp_cu (&cu)[2],
                                int anchor, int pos, const float * const * draft_hidden,
                                const qz_sampling & smp,
                                float2 * const * topk_d, float2 * const * topk_h) {
        const int n_draft = T - 1;
        const bool sp = sparse_attention && (pos + T - 1) >= QSA_FIRST;
        const int n = (int) toks.size();
        const int prev1 = n >= 1 ? toks[n - 1] : -1;
        const int prev2 = n >= 2 ? toks[n - 2] : -1;
#if QZ_NC == 4
        if (++pp_batch_seq == 0) pp_batch_seq = 1;
        const unsigned int bseq = pp_batch_seq;
        // Stage 0 (cards 0,1): launch q4_verify waiting on P2P batch_d from stage 1
        for (int c = 0; c < 2; c++) {
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr, Q.batch_flag_mine, bseq);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr, Q.batch_flag_mine, bseq);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr, Q.batch_flag_mine, bseq);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr, Q.batch_flag_mine, bseq);
            }
            QR_CHECK(hipGetLastError());
        }
#endif
        const q4c_mtp_cu empty_cu{};
        for (int lc = 0; lc < 2; lc++) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            auto & Q = Y[c];
            for (int step = 0; step < n_draft; ++step) {
                const int cur_cu = (step == 0) ? n_cu : 0;
                const int mt = std::max(2, 1 + cur_cu);
                const int cur_tok = (step == 0) ? anchor : -step;
                const float * cur_hid = (step == 0) ? draft_hidden[lc] : Q.draft_h[1].R;
                const q4c_mtp_cu & step_cu = (step == 0) ? cu[lc] : empty_cu;
                QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
                if (mt == 2)
                    hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                       Q.bst, Q.draft, cur_cu, step_cu,
                                       cur_tok, pos + step, cur_hid, -1, Q.out_drafts,
                                       (q4c_batch *) nullptr, (const hparams *) nullptr, -1, -1);
                else
                    hipLaunchKernelGGL((q4_mtp_cycle<3>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                       Q.bst, Q.draft, cur_cu, step_cu,
                                       cur_tok, pos + step, cur_hid, -1, Q.out_drafts,
                                       (q4c_batch *) nullptr, (const hparams *) nullptr, -1, -1);
                qz_topk_rows<<<QZ_TOPK_NB, 256, 0, 0>>>(C[c].logits, nvl, lc * nvl, topk_d[lc]);
#if QZ_NC == 4
                hipLaunchKernelGGL(q4_mtp_sample_step, dim3(1), dim3(256), 0, 0,
                                   Q.draft, topk_d[lc], smp, anchor, pos, step, n_draft,
                                   Q.out_drafts, lc == 0 ? Q.draft_dist_d : nullptr,
                                   Q.batch_d, Q.hp_d, prev1, prev2,
                                   Q.batch_peer, Q.batch_flag_dst, bseq);
#else
                hipLaunchKernelGGL(q4_mtp_sample_step, dim3(1), dim3(256), 0, 0,
                                   Q.draft, topk_d[lc], smp, anchor, pos, step, n_draft,
                                   Q.out_drafts, lc == 0 ? Q.draft_dist_d : nullptr,
                                   Q.batch_d, Q.hp_d, prev1, prev2);
#endif
            }
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            if (T == 2) {
                if (sp) hipLaunchKernelGGL((q4_verify<2, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr);
                else    hipLaunchKernelGGL((q4_verify<2, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr);
            } else {
                if (sp) hipLaunchKernelGGL((q4_verify<3, true>),  dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr);
                else    hipLaunchKernelGGL((q4_verify<3, false>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, Q.verify, Q.batch_d, pos, n_cu, (int *) nullptr);
            }
            qz_topk_ptrs ptrs{};
            for (int r = 0; r < T; ++r) ptrs.p[r] = r == 0 ? C[c].logits : Y[c].rows[r].logits;
            qz_topk_rows_ptrs<<<dim3(QZ_TOPK_NB, T), 256, 0, 0>>>(ptrs, nvl, lc * nvl, topk_d[lc]);
            QR_CHECK(hipMemcpyAsync(topk_h[lc], topk_d[lc],
                                    (size_t) T * QZ_TOPK_NB * QZ_TOPK * sizeof(float2),
                                    hipMemcpyDeviceToHost, 0));
            if (lc == 0) {
                QR_CHECK(hipMemcpyAsync(draft_dist_h, Q.draft_dist_d, sizeof(q4_draft_dist),
                                        hipMemcpyDeviceToHost, 0));
            }
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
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
            on(0);
            const float * mixed = Y[0].h.dbg.mix;
            for (int il : DF_TAP_LAYERS)
                dump.addf(nm("dflash2_tap", il), 0, mixed + (size_t) il * 2 * D, {D});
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
            dump.addh("result_output", 0, last_logits.data(), {2 * (int64_t) nvl});
        }
        return best;
    }
};

extern "C" int qz_qwen4_m2b_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir) {
    return qr_drive<q4c_engine>(model, prompt, n, n_gen, gen, dump_dir, "m2b");
}
