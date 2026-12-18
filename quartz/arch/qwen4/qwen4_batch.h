#include <map>
// Continuous batched decode for 2 .. Q4_BMAX (8) concurrent Qwen4 requests on the core
// driver (core/batch.h), included at the end of qwen4_model.cpp.
// Each stream owns a batch slot (0 .. Q4_BMAX-1) holding its per-stream recurrent state
// (GDN state/conv + PLE history), device page table, and (when MTP is enabled) its
// mtp_hidden + R history ring for batched mtp_fill catch-up on leave.
// ENTER: each request runs through generate with batch_cap = b.set (restoring from the
// sequence store / prefix cache and prefilling through row n_prompt - 2, committing any
// carried solo MTP round first), then take_slot copies live recurrent state and references
// the live page table's VRAM pages.
// RUN: q4_verify<S, SPARSE, true> steps all S active streams in one fused pass, sharing
// every dense / MoE / lm_head weight read across the batch while preserving exact
// per-stream GDN, PLE, QSA, and KV page isolation.
// LEAVE: flushes any pending MTP K/V catch-up rows via batched mtp_fill, parks the
// stream's VRAM pages + recurrent/mtp_hidden blob into qz_seq_store (zero-copy VRAM
// page transfer!), and releases the batch slot.
#pragma once

struct q4_bstream : qz_bstream {
    int prev1 = -1, prev2 = -1;       // previous two tokens for PLE n-gram hashing
    bool smp = false;
    qz_sampling ms{};                 // sampling chain for this slice
    qz_sampler sp;                    // per-stream RNG & top-k state
    int hist_p0 = 0;                  // starting position of buffered MTP catch-up rows
    std::vector<int32_t> hist_toks;   // buffered tokens awaiting batched mtp_fill
    std::vector<uint64_t> keys;       // the prompt rows' keys (an image row: its content hash), for the park
    int pend = 0;                     // its drafts accepted in its last wide round (replayed next)
    float dacc_s = 0, dacc_t = 0;     // its drafts' acceptance (decayed: accepted, tried), for its rows
};

void q4_ctx::take_slot(int sl, int end) {
    sync_prefill();
    const int n_logical = (int) engine.C[0].ptab_h.size();
    const int trash = engine.C[0].pool_pages - 1;
    const int lp_max = std::min(end >> 6, n_logical - 1);
    q4_bslot & m = bs[sl];
    m.tab.assign(n_logical, -1);
    for (int c = 0; c < QZ_NC; ++c)
        engine.Y[c].slot_ptab_h[sl].assign(n_logical, trash);
    for (int lp = 0; lp <= lp_max && lp < (int) seq.tab.size(); ++lp) {
        const int ph = seq.tab[lp];
        if (ph < 0) continue;
        m.tab[lp] = ph;
        seq.ref[ph]++;
        for (int c = 0; c < QZ_NC; ++c)
            engine.Y[c].slot_ptab_h[sl][lp] = ph;
    }
    engine.set_slot_table(sl);
    engine.slot_copy_live(sl);
    if (engine.df_cache) {   // its drafter context: the live ring's copy
        for (int lc = 0; lc < 2; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            engine.df_cache->slot_copy_live(lc, sl, 0);
            QR_CHECK(hipStreamSynchronize(0));
        }
        m.dfb = engine.df_begin;
        m.dfe = engine.df_end;
    }
    m.on = true;
    batch_resident = true;
}

bool q4_ctx::grow_slot(int sl, int upto) {
    q4_bslot & m = bs[sl];
    const int lp1 = upto >> 6;
    const int n_logical = (int) engine.C[0].ptab_h.size();
    if (lp1 < 0 || lp1 >= n_logical) return false;
    bool ch = false;
    for (int lp = 0; lp <= lp1; ++lp) {
        if (m.tab[lp] >= 0) continue;
        const int ph = seq.page_fresh();
        if (ph < 0) {
            if (ch) engine.set_slot_table(sl);
            return false;
        }
        m.tab[lp] = ph;
        for (int c = 0; c < QZ_NC; ++c)
            engine.Y[c].slot_ptab_h[sl][lp] = ph;
        ch = true;
    }
    if (ch) engine.set_slot_table(sl);
    return true;
}

void q4_ctx::clear_slot(int sl, bool upload) {
    q4_bslot & m = bs[sl];
    for (int & ph : m.tab)
        if (ph >= 0) { seq.page_drop(ph); ph = -1; }
    const int n_logical = (int) engine.C[0].ptab_h.size();
    const int trash = engine.C[0].pool_pages - 1;
    for (int c = 0; c < QZ_NC; ++c)
        engine.Y[c].slot_ptab_h[sl].assign(n_logical, trash);
    if (upload) engine.set_slot_table(sl);
    m.on = false;
}

void q4_ctx::flush_slot_mtp(q4_bstream & b) {
    if (!engine.use_mtp || b.hist_toks.empty()) return;
    const int sl = b.set;
    const int m = (int) b.hist_toks.size();
    const float * prev_ptrs[2] = {
        engine.Y[Q4_HEAD0].slot_R_hist[sl],
        engine.Y[Q4_HEAD0 + 1].slot_R_hist[sl],
    };
    const int * pt_ptrs[2] = {
        engine.Y[Q4_HEAD0].slot_ptab_d[sl],
        engine.Y[Q4_HEAD0 + 1].slot_ptab_d[sl],
    };
    if (m > 1) {
        for (int lc = 0; lc < 2; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            QR_CHECK(hipMemcpyAsync(engine.P[c].R, engine.Y[c].slot_R_hist[sl] + HCD,
                                    (size_t) (m - 1) * HCD * sizeof(float),
                                    hipMemcpyDeviceToDevice, engine.P[c].st));
        }
    }
    engine.mtp_fill(b.hist_toks.data(), b.hist_p0, m, prev_ptrs, nullptr, pt_ptrs);
    sync_prefill();
    b.hist_toks.clear();
    b.hist_p0 = b.pos;
}

bool q4_ctx::park_slot(int sl, const std::vector<int32_t> & prompt, const std::string & owner, int id,
                       const std::vector<int32_t> & gen, int stop, int32_t stop_id, bool can,
                       const std::vector<uint64_t> * keys) {
    return qz_seq_park(seq, swap_hk, prompt, owner, id, gen, stop, stop_id, can, bs[sl].tab,
                       [&](int i, void * dst) {
        QR_CHECK(hipSetDevice(qz_dev_of(i)));
        const size_t rb = QR_RECURRENT * sizeof(float);
        const size_t hb = engine.use_mtp ? HCD * sizeof(float) : 0;
        char * hd = (char *) dst;
        QR_CHECK(hipMemcpyAsync(hd, engine.Y[i].slot_recr[sl], rb, hipMemcpyDeviceToHost, engine.P[i].st));
        if (engine.use_mtp) {
            if (q4_owns_head(i))
                QR_CHECK(hipMemcpyAsync(hd + rb, engine.Y[i].slot_mtp_h[sl], hb, hipMemcpyDeviceToHost, engine.P[i].st));
            else
                memset(hd + rb, 0, hb);
        }
        if (round_dev[0]) memset(hd + rb + hb, 0, sizeof(q4_round_hdr));
        QR_CHECK(hipStreamSynchronize(engine.P[i].st));
    }, keys);
}

// the hand-off parked after all, as the stream's leave would have: another request (or a
// batch) needs the engine before its continuation came
void q4_ctx::park_hand() {
    if (!hand.on) return;
    hand.on = false;
    sync_prefill();
    const bool saved = park_slot(hand.sl, hand.prompt, hand.owner, hand.req, hand.gen, 5, 0, true, &hand.pkeys);
    if (qz_batch_log()) {
        qz_stamp(stderr);
        fprintf(stderr, "qz_sched: qwen4 hand-off of id %d parked%s\n", hand.req, saved ? "" : " - FAILED, its resume recomputes");
    }
    clear_slot(hand.sl);
}

// the continuation of the batch's last stream: the slot becomes the live state - its
// pages the live table, its recurrent state and MTP hidden copied on the cards - exactly
// what its park and the store's restore would have left, then the prompt's last row as
// any resume computes it (prefill_tail)
int q4_ctx::adopt_hand(const int32_t * prompt, int n, const std::vector<uint64_t> & k, qz_stats & st,
                       const q4_mm_view * mm) {
    const int end = n - 1, sl = hand.sl;
    hand.on = false;
    sync_prefill();
    q4_bslot & m = bs[sl];
    seq.release_live(0);
    for (int lp = 0; lp < (int) m.tab.size() && lp < (int) seq.tab.size(); ++lp)
        if (m.tab[lp] >= 0) { seq.tab[lp] = m.tab[lp]; m.tab[lp] = -1; }   // its references move
    seq.dirty = true;
    seq.commit();
    for (int c = 0; c < QZ_NC; ++c) {
        engine.on(c);
        QR_CHECK(hipMemcpy(engine.C[c].recurrent, engine.Y[c].slot_recr[sl], QR_RECURRENT * sizeof(float),
                           hipMemcpyDeviceToDevice));
        if (engine.use_mtp && q4_owns_head(c))
            QR_CHECK(hipMemcpy(engine.C[c].mtp_hidden, engine.Y[c].slot_mtp_h[sl], HCD * sizeof(float),
                               hipMemcpyDeviceToDevice));
    }
    clear_slot(sl);   // no references left in it
    batch_resident = false;
    res.live_ok = false;
    res.yielded = false;
    res.req = req_id;
    prefix.owner = owner_req.empty() ? qz_pcache::owner_of(k, swap_hk.boundary)
                                     : qz_pcache::owner_hash(owner_req.data(), owner_req.size());
    prefix.keys = k;
    const int32_t * hs = std::find(prompt + 1, prompt + n, message_start);
    prefix.head = hs < prompt + n ? (int) (hs - prompt) : -1;
    engine.toks.assign(prompt, prompt + end);
    seq.live_rows = end;
    if (engine.df_cache) engine.restore_df(end, end);
    st.n_cached = end;
    bool mapped = false;
    if (!win.map(seq, mapped, end)) { prefix.drop(); return -1; }
    if (qz_batch_log()) {
        qz_stamp(stderr);
        fprintf(stderr, "qz_sched: qwen4 id %d continues alone from its batch slot at %d (no park)\n", req_id, end);
    }
    return prefill_tail(prompt, end, st, mm);
}

void q4_ctx::decode_batch(qz_req * const * rs, int n) {
    q4_ctx * c = this;
    park_hand();   // its slot may be taken below
    qz_batch_ops<q4_bstream> ops;
    double pf_step = 0;   // QZ_SCHED_LOG: ms in batch_step, rounds
    int pf_n = 0;

    int enter_oom = 0;   // the last enter ran out of KV pages (ops.no_pages)
    ops.no_pages = [&] { return enter_oom != 0; };
    ops.enter = [&](q4_bstream & b, int j) {
        (void) j;
        qz_req & r = *b.r;
        batch_cap = b.set;
        qz_stats st = {};
        const int oom0 = seq.out_of_pages;
        const int rc = qz_batch_generate(c, r, st);
        enter_oom = seq.out_of_pages != oom0;
        b.n_cached = st.n_cached;
        batch_cap = -1;
        if (rc || !bs[b.set].on) {
            b.stop = st.stop;
            r.st = st;
            r.rc = rc;
            if (rc) r.nb = true;
            if (bs[b.set].on) clear_slot(b.set);
            return false;
        }
        b.keys = std::move(cap_keys);
        cap_keys.clear();
        b.pos = r.n_prompt - 1;
        b.anchor = r.prompt[r.n_prompt - 1];
        b.prev1 = r.n_prompt >= 2 ? r.prompt[r.n_prompt - 2] : -1;
        b.prev2 = r.n_prompt >= 3 ? r.prompt[r.n_prompt - 3] : -1;
        b.hist_p0 = b.pos;
        b.hist_toks.clear();
        if (!r.greedy && qz_sampling_from_c(&r.smp, b.ms)) {
            b.smp = true;
            b.sp.smp = &b.ms;
            b.sp.ncard = 2;
            b.sp.rng.seed(b.ms.seed);
            b.sp.keyed = q4_keyed();
        }
        return true;
    };

    ops.begin = [&] {
        seq.release_live(0);
        prefix.drop();
        res = {};
        batch_resident = false;
    };

    // Allocate pages through b.pos + 1 so both this round's row (b.pos) and the post-round
    // claim row (f = b.pos + 1) are always mapped in bs[sl].tab when qz_seq_park runs.
    ops.room = [&](q4_bstream & b) {
        return b.pos + 1 < engine.capacity &&
               grow_slot(b.set, std::min(b.pos + 1, engine.capacity - 1));
    };

    // Each stream keeps its fixed slot b.set for the whole slice; only its active row index moves.
    ops.swap = [](int, int) {};

    // QZ_Q4_WIDE_DF (on; 0 turns it off): batch streams draft with DFlash2 (each its slot's
    // drafter ring, one drafter pass for all) and a round with drafts runs wide (up to 24 rows over
    // the streams, shared by acceptance); a round without runs the batch megakernel, whose
    // taps fill the rings too
    static const bool wide_df = qz_env_int("QZ_Q4_WIDE_DF", 1) != 0;
    const bool allow24 = q4w_allow24();
    long third_group = 0;
    const bool mtp_batch = engine.batch_mtp;
    const bool df_batch = Q4_TP == 2 && Q4_PP == 1 && !mtp_batch && wide_df && engine.df_cache && fast_draft && engine.Y[0].v8_ws && engine.Y[1].v8_ws;
    double df_prop_ms = 0, df_fill_ms = 0;
    long df_fill_direct = 0, df_fill_capture = 0, df_fill_replay = 0;
    long df_props = 0, df_acc = 0, df_calls = 0, df_chk = 0, df_bad = 0, wide_rounds = 0;
    double df_ms_n[Q4_BMAX + 1] = {};
    int df_cnt_n[Q4_BMAX + 1] = {};
    // a round with a sampled stream drafts when the time model gives more tokens a ms that
    // way: a batch megakernel round of S streams, a wide round of R rows and a drafter pass
    // of n streams (ms, measured on gfx906 at short context; each scaled by what this
    // batch's rounds of that kind take, within 0.7x .. 1.5x), and the rest of each kind of
    // round (the picks: each sampled row's candidates and the host's sampling)
    double k_mega = 1, k_wide = 1, k_pass = 1;
    const auto t_mega = [](int S) { return 5.3 + 1.7 * S + 0.4; };
    const auto t_wide = [](int R, int S) { return 12.3 + 0.45 * R + 0.6 + 0.05 * R + 0.1 * S + (R > 16 ? 3.5 : 0.0); };
    const auto t_pass = [](int n) { return 1.2 + 0.42 * n; };
    long cost_mega = 0;
    double pick_read_ms = 0, pick_host_ms = 0;   // sampled wide rounds: candidates, host sampling
    long pick_n = 0, pick_chk = 0, pick_bad = 0;
    long smp_try[8] = {}, smp_acc[8] = {};   // sampled drafts: tried / accepted by index
    long mh_chk = 0, mh_bad = 0;             // QZ_Q4_MTP_HEAD=2: picks checked / differing

    ops.round = [&](std::vector<q4_bstream *> & L) {
        const auto rt0 = std::chrono::steady_clock::now();
        double pass_ms = 0;
        const int S = (int) L.size();
        int slots[Q4_BMAX], vtoks[QW_G], poses[Q4_BMAX], prev1[Q4_BMAX], prev2[Q4_BMAX];
        int nrow[Q4_BMAX], nrep[Q4_BMAX], r0[Q4_BMAX];
        bool any_smp = false;
        for (int j = 0; j < S; ++j) {
            q4_bstream & b = *L[j];
            slots[j] = b.set;
            poses[j] = b.pos;
            prev1[j] = b.prev1;
            prev2[j] = b.prev2;
            nrow[j] = 1;
            nrep[j] = b.pend;
            if (b.smp) any_smp = true;
        }
        // the rows: each stream's anchor, then its drafts when it drafts this round. The first 16
        // rows go: a first draft to every drafting stream, then draft by draft to the stream
        // whose next draft is likeliest accepted (its rate to the power of the draft's
        // index), while that is QZ_Q4_DF_MIN (0.3) or more
        static const float df_min = getenv("QZ_Q4_DF_MIN") ? (float) atof(getenv("QZ_Q4_DF_MIN")) : 0.3f;
        // a sampled stream drafts too, its drafts picked with its keyed noise (speculative
        // sampling with QZ_Q4_KEYED=0) and checked against its rows, as the solo DFlash2 path does
        int cap[Q4_BMAX];
        float rate[Q4_BMAX], gain[Q4_BMAX];
        for (int j = 0; j < S; ++j) {
            q4_bstream & b = *L[j];
            nrow[j] = 1;
            int T = df_batch ? Q4_TMAX : (mtp_batch ? 2 : 1);
            if (T >= 2) {
                const int rem = b.r->max_new - (int) b.gen.size();
                T = std::min({T, rem, engine.capacity - 1 - b.pos});
                const q4_bslot & m = bs[b.set];
                if (df_batch && (m.dfe != b.pos || m.dfe - m.dfb < 16)) T = 1;   // its ring does not hold the rows before it
            }
            cap[j] = std::max(1, T);
            rate[j] = (b.dacc_s + 0.6f * 2.f) / (b.dacc_t + 2.f);   // a prior of 0.6 over two drafts
            gain[j] = rate[j];
        }
        int left = 16 - S;
        for (int j = 0; j < S && left > 0; ++j)   // every drafting stream its first draft first
            if (cap[j] >= 2 && (mtp_batch || gain[j] >= df_min)) { nrow[j] = 2; gain[j] *= rate[j]; --left; }
        for (; left > 0; --left) {
            int bj = -1;
            for (int j = 0; j < S; ++j)
                if (nrow[j] < cap[j] && gain[j] >= df_min && (bj < 0 || gain[j] > gain[bj])) bj = j;
            if (bj < 0) break;
            nrow[bj]++;
            gain[bj] *= rate[bj];
        }
        // A partial third group pays most of the 24-row cost. For eight
        // streams keep the extra rows balanced: otherwise the fastest streams
        // finish early and leave a long tail of hard-to-predict streams.
        // At p=.85 the second draft adds p²/(1+p) = 39% expected tokens,
        // against ~7 ms more per ~22 ms round on gfx906.
        if (allow24 && df_batch && S == Q4_BMAX) {
            bool extend = true;
            for (int j = 0; j < S; ++j)
                if (nrow[j] != 2 || cap[j] < 3 || rate[j] < 0.85f || gain[j] < df_min) extend = false;
            if (extend) std::fill_n(nrow, S, 3);
        }
        // with a sampled stream (its drafts accepted less often): the drafts only when the
        // time model gives more tokens a ms with them
        if (df_batch && any_smp) {
            int Rw = 0, nd = 0;
            double e = 0;
            for (int j = 0; j < S; ++j) {
                Rw += nrow[j];
                if (nrow[j] < 2) { e += 1; continue; }
                ++nd;
                double g = 1;
                for (int k = 1; k < nrow[j]; ++k) { g *= rate[j]; e += g; }
                e += 1;
            }
            if (nd && e / (k_wide * t_wide(Rw, S) + k_pass * t_pass(nd)) <= S / (k_mega * t_mega(S))) {
                for (int j = 0; j < S; ++j) nrow[j] = 1;
                cost_mega++;
            }
        }
        int R = 0;
        for (int j = 0; j < S; ++j) {
            q4_bstream & b = *L[j];
            if (nrow[j] >= 2 && !grow_slot(b.set, std::min(b.pos + nrow[j], engine.capacity - 1))) nrow[j] = 1;
            r0[j] = R;
            vtoks[R] = b.anchor;
            R += nrow[j];
        }
        // DFlash2 keeps a proposal distribution per drafting stream for rejection sampling.
        df_draft_dist dists[Q4_BMAX];
        int zof[Q4_BMAX];
        if (mtp_batch && R > S) {
            // Batch MTP (QZ_Q4_WIDE_MTP): one proposal per drafting stream. One grid per head
            // card handles all drafting streams, including their accepted catch-up rows.
            // The DFlash2 counters (df_props, df_calls, df_prop_ms, df_acc) count MTP's here.
            const auto start = std::chrono::steady_clock::now();
            // QZ_Q4_MTP_HEAD (on; 0 turns it off): with 2 or more drafting streams each
            // stream's MTP block stops before the head and one vocabulary pass on each head
            // card picks them all (q4_mtp_head, q4_mtp_pick). QZ_Q4_MTP_HEAD=2 checks every
            // pick against the stream's own full launch
            static const int mh_mode = qz_env_int("QZ_Q4_MTP_HEAD", 1);
            int mh_t[Q4_BMAX], mh_n = 0;
            for (int j = 0; j < S; ++j) mh_t[j] = nrow[j] >= 2 ? mh_n++ : -1;
            const bool mh = mh_mode && mh_n >= 2 && engine.Y[Q4_HEAD0].mh_x;
            static const bool fuse = qz_env_int("QZ_Q4_MTP_FUSE", 1) != 0;
            const bool fused = mh && fuse && std::min(engine.Y[0].ncu, engine.Y[1].ncu) / mh_n >= HC;
            q4_mtp_round round[2]{};
            if (mh)
                for (int lc = 0; lc < 2; ++lc) {
                    engine.on(Q4_HEAD0 + lc);
                    QR_CHECK(hipMemsetAsync(engine.Y[Q4_HEAD0 + lc].mh_key, 0, Q4_BMAX * sizeof(unsigned long long), 0));
                }
            for (int j = 0; j < S; ++j) {
                if (nrow[j] == 1) continue;
                auto & b = *L[j];
                if (b.hist_toks.size() > 2) flush_slot_mtp(b);
                for (int c = 0; c < 2; ++c) {
                    engine.on(c);
                    auto & Q = engine.Y[c];
                    q4c_mtp_cu cu{};
                    const int nc = (int) b.hist_toks.size();
                    for (int i = 0; i < nc; ++i) {
                        cu.tok[i] = b.hist_toks[i];
                        cu.pos[i] = b.hist_p0 + i;
                        cu.hid[i] = Q.slot_R_hist[b.set] + (size_t) i * HCD;
                    }
                    const auto launch = [&](int * out, float * hx) {
                        QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
                        if (nc == 2)
                            hipLaunchKernelGGL((q4_mtp_cycle<3>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                               Q.bst, Q.slot_draft[b.set], nc, cu, b.anchor, b.pos,
                                               Q.slot_mtp_h[b.set], out, (q4c_batch *) nullptr, (const hparams *) nullptr, -1, -1, hx);
                        else
                            hipLaunchKernelGGL((q4_mtp_cycle<2>), dim3(Q.ncu), dim3(CY_T), 0, 0,
                                               Q.bst, Q.slot_draft[b.set], nc, cu, b.anchor, b.pos,
                                               Q.slot_mtp_h[b.set], out, (q4c_batch *) nullptr, (const hparams *) nullptr, -1, -1, hx);
                        QR_CHECK(hipGetLastError());
                    };
                    if (!mh) launch(b.smp ? nullptr : Q.out_drafts + j, nullptr);
                    else {
                        if (fused)
                            round[c].rows[mh_t[j]] = {Q.slot_draft[b.set], nc, b.anchor, b.pos, Q.slot_mtp_h[b.set], cu};
                        else launch(nullptr, Q.mh_x + (size_t) mh_t[j] * D);
                        if (mh_mode == 2) launch(Q.out_drafts + j, nullptr);   // the reference pick (its K/V writes the same)
                    }
                }
                b.hist_toks.clear();
                b.hist_p0 = b.pos + 1;   // anchor KV written, only an accepted draft needs catch-up
            }
            unsigned long long mh_keys[2][Q4_BMAX];
            if (mh) {
                for (int lc = 0; lc < 2; ++lc) {
                    const int c = Q4_HEAD0 + lc;
                    engine.on(c);
                    auto & Q = engine.Y[c];
                    if (fused) {
                        round[c].splits = std::min(Q.ncu, Q4_FL_NS);
                        QR_CHECK(hipMemsetAsync(Q.mh_bar, 0, mh_n * sizeof(qz_barrier_state), 0));
                        hipLaunchKernelGGL((q4_mtp_cycle<3, true>), dim3(Q.ncu / mh_n, mh_n), dim3(CY_T), 0, 0,
                                           Q.mh_bar, nullptr, 0, round[c], 0, 0, nullptr, nullptr,
                                           nullptr, nullptr, -1, -1, Q.mh_x);
                        QR_CHECK(hipGetLastError());
                    }
                    q4_mtp_dst dst{};
                    for (int j = 0; j < S; ++j)
                        if (mh_t[j] >= 0 && L[j]->smp) dst.p[mh_t[j]] = Q.rows[slots[j]].logits;   // the slot's draft logits (its top-k read)
                    const int ldl = Q.h.nvl;
                    switch (mh_n) {
#define Q4_MH(T) case T: hipLaunchKernelGGL((q4_mtp_head<T>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.slot_draft[slots[0]], Q.mh_x, Q.mh_lg, ldl); break;
                        Q4_MH(2) Q4_MH(3) Q4_MH(4) Q4_MH(5) Q4_MH(6) Q4_MH(7) Q4_MH(8)
#undef Q4_MH
                    }
                    QR_CHECK(hipGetLastError());
                    hipLaunchKernelGGL(q4_mtp_pick, dim3(64, mh_n), dim3(256), 0, 0, Q.mh_lg, ldl, Q.h.nvl, dst, Q.mh_key);
                    QR_CHECK(hipGetLastError());
                }
                // read after both cards' launches: a copy to pageable memory waits for its card
                for (int lc = 0; lc < 2; ++lc) {
                    engine.on(Q4_HEAD0 + lc);
                    QR_CHECK(hipMemcpyAsync(mh_keys[lc], engine.Y[Q4_HEAD0 + lc].mh_key, mh_n * sizeof(unsigned long long),
                                            hipMemcpyDeviceToHost, 0));
                }
            }
            for (int c = 0; c < 2; ++c) {
                engine.on(c);
                QR_CHECK(hipStreamSynchronize(0));
                qz_xerr_check(c, engine.Y[c].h.xerr, poses[0]);
            }
            int draft[Q4_BMAX];
            int k = 0, sr0[Q4_BMAX], sn[Q4_BMAX];
            qz_sampler * ss[Q4_BMAX];
            for (int j = 0; j < S; ++j)
                if (nrow[j] == 2 && L[j]->smp) {
                    ss[k] = &L[j]->sp;
                    sr0[k] = slots[j];
                    sn[k++] = 1;
                }
            if (k) read_topk_wide(k, ss, sr0, sn);
            if (mh) {
                int ref[Q4_BMAX];
                if (mh_mode == 2) {
                    engine.on(Q4_HEAD0);
                    QR_CHECK(hipMemcpy(ref, engine.Y[Q4_HEAD0].out_drafts, S * sizeof(int), hipMemcpyDeviceToHost));
                }
                const int nvl = engine.Y[Q4_HEAD0].h.nvl;
                for (int j = 0; j < S; ++j) {
                    if (mh_t[j] < 0) continue;
                    float v0, v1;
                    int i0, i1;
                    q4_mtp_key_dec(mh_keys[0][mh_t[j]], v0, i0);
                    q4_mtp_key_dec(mh_keys[1][mh_t[j]], v1, i1);
                    i1 += nvl;
                    draft[j] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;   // the cycle's cross-card pick
                    if (mh_mode == 2) {
                        ++mh_chk;
                        if (ref[j] != draft[j]) {
                            ++mh_bad;
                            fprintf(stderr, "qz_sched: MTP head pick differs: stream %d (slot %d, pos %d): %d vs %d\n",
                                    j, slots[j], poses[j], draft[j], ref[j]);
                        }
                    }
                }
            } else if (k < R - S) {
                engine.on(0);
                QR_CHECK(hipMemcpy(draft, engine.Y[0].out_drafts, S * sizeof(int), hipMemcpyDeviceToHost));
            }
            for (int j = 0; j < S; ++j) {
                if (nrow[j] == 1) continue;
                if (L[j]->smp) {
                    // Couple the two picks by position (or the same uniform). Only
                    // target picks consume RNG, including on mismatch.
                    auto & sp = L[j]->sp;
                    sp.key0 = poses[j] + 1;
                    const auto saved = sp.rng;
                    draft[j] = sp.sample_row(0);
                    if (!sp.keyed) sp.rng = saved;
                }
                vtoks[r0[j] + 1] = draft[j];
            }
            df_props += R - S;
            ++df_calls;
            df_prop_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        } else if (df_batch) {
            int nd = 0, dz[Q4_BMAX], anc[Q4_BMAX], dpos[Q4_BMAX];
            const __half * rk[Q4_BMAX][2], * rv[Q4_BMAX][2];
            df_samp_cfg scfg[Q4_BMAX];
            const df_samp_cfg * sc[Q4_BMAX];
            bool any_sc = false;
            for (int j = 0; j < S; ++j) {
                zof[j] = -1;
                if (nrow[j] < 2) continue;
                q4_bstream & b = *L[j];
                zof[j] = nd;
                sc[nd] = nullptr;
                if (b.smp) {
                    df_samp_cfg & f = scfg[nd];
                    f = df_samp_cfg{};
                    f.temp = b.ms.temp;
                    f.top_p = b.ms.top_p;
                    f.min_p = b.ms.min_p;
                    f.top_k = b.ms.top_k;
                    f.min_keep = b.ms.min_keep;
                    f.n_order = b.ms.n_order;
                    for (int oi = 0; oi < b.ms.n_order; ++oi) f.order[oi] = b.ms.order[oi];
                    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                    for (int r = 0; r < DFF_P; ++r) f.u[r] = uf(b.sp.rng);
                    f.q_temp_scale = 1.0f;   // the stream's temperature (0.8 and 1.25 measured no better)
                    f.q_unfiltered = 0;
                    sc[nd] = &f;
                    any_sc = true;
                }
                dz[nd] = j; anc[nd] = b.anchor; dpos[nd] = b.pos;
                for (int c = 0; c < 2; ++c) {
                    rk[nd][c] = engine.df_cache->cards[c].slot_k[b.set];
                    rv[nd][c] = engine.df_cache->cards[c].slot_v[b.set];
                }
                ++nd;
            }
            if (nd) {
                const auto p0 = std::chrono::steady_clock::now();
                const char * emb_v[2] = {reinterpret_cast<const char *>(engine.C[0].emb_v), reinterpret_cast<const char *>(engine.C[1].emb_v)};
                const __half * emb_s[2] = {engine.C[0].emb_s, engine.C[1].emb_s};
                const char * out_v[2] = {reinterpret_cast<const char *>(engine.C[0].out_w.v), reinterpret_cast<const char *>(engine.C[1].out_w.v)};
                const __half * out_s[2] = {engine.C[0].out_w.s, engine.C[1].out_w.s};
                const double * inv_freq[2] = {engine.df_cache->cards[0].freq, engine.df_cache->cards[1].freq};
                std::array<int, DFF_P> drafts[Q4_BMAX];
                if (!fast_draft->propose_streams(nd, anc, dpos, emb_v, emb_s, out_v, out_s, inv_freq, rk, rv, drafts,
                                                        any_sc ? sc : nullptr, dists)) {
                    throw qr_error{};
                }
                const double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
                pass_ms = pms;
                df_prop_ms += pms;
                if (df_cnt_n[nd]++ > 0) {   // the first: its graph's capture
                    df_ms_n[nd] += pms;
                    k_pass = std::clamp(0.9 * k_pass + 0.1 * pms / t_pass(nd), 0.7, 1.5);
                }
                df_props += nd;
                df_calls++;
                static const bool bchk = qz_env_on("QZ_DF_BCHK");
                if (bchk) {
                    for (int z = 0; z < nd; ++z) {
                        std::array<int, DFF_P> ref{};
                        df_draft_dist rd{};
                        if (!fast_draft->propose_checked(anc[z], dpos[z], emb_v, emb_s, out_v, out_s, inv_freq, rk[z], rv[z], ref, sc[z], &rd))
                            throw qr_error{};
                        df_chk++;
                        bool same = ref == drafts[z];
                        if (sc[z])   // a sampled proposal: its draft distribution too
                            for (int r = 0; r < DFF_P && same; ++r)
                                same = rd.n[r] == dists[z].n[r] && rd.picked_q[r] == dists[z].picked_q[r] &&
                                       !memcmp(rd.ids + r * DFF_TOP, dists[z].ids + r * DFF_TOP, rd.n[r] * sizeof(int)) &&
                                       !memcmp(rd.q + r * DFF_TOP, dists[z].q + r * DFF_TOP, rd.n[r] * sizeof(float));
                        if (!same) {
                            df_bad++;
                            fprintf(stderr, "qwen4 dflash2 batched: stream %d/%d pos %d differs from its solo proposal\n", z, nd, dpos[z]);
                        }
                    }
                }
                for (int z = 0; z < nd; ++z) {
                    const int j = dz[z];
                    if (L[j]->smp && L[j]->sp.keyed)   // the drafts with the stream's noise (as solo)
                        q4_keyed_drafts(L[j]->ms.seed, L[j]->pos + 1, dists[z], drafts[z].data(), DFF_P);
                    for (int k = 1; k < nrow[j]; ++k) vtoks[r0[j] + k] = drafts[z][k - 1];
                }
            }
        }
        if (engine.use_mtp) {
            for (int j = 0; j < S; ++j) {
                q4_bstream & b = *L[j];
                if (mtp_batch && nrow[j] >= 2) continue;
                if ((int) b.hist_toks.size() + nrow[j] >= Q4_BRHIST) flush_slot_mtp(b);
                if (b.hist_toks.empty()) b.hist_p0 = b.pos;
                const int hi = (int) b.hist_toks.size();
                for (int lc = 0; lc < 2; ++lc) {
                    const int card = Q4_HEAD0 + lc;
                    engine.on(card);
                    QR_CHECK(hipMemcpyAsync(engine.Y[card].slot_R_hist[b.set] + (size_t) hi * HCD,
                                            engine.Y[card].slot_mtp_h[b.set],
                                            HCD * sizeof(float), hipMemcpyDeviceToDevice, 0));
                }
                b.hist_toks.push_back(b.anchor);
            }
        }
        int best_toks[QW_G] = {};
        const auto pf0 = std::chrono::steady_clock::now();
        // QZ_Q4_WIDE=k: rounds of k streams or more run as one wide round (qwen4_wide.h),
        // each stream one row (bit-equal to the batch megakernel's rows)
        static const int wide_min = qz_env_int("QZ_Q4_WIDE", 0);
        // with drafts the round runs wide when a stream drafts, else the batch megakernel (its
        // taps fill the rings too); a stream's rows staged for replay commit first
        if (df_batch) engine.wide_init();   // its taps buffer (w_taps) for the megakernel rounds too
        bool any_draft = false;
        for (int j = 0; j < S; ++j) any_draft |= nrow[j] >= 2;
        const bool wide = (df_batch || mtp_batch) ? any_draft : (Q4_TP == 2 && Q4_PP == 1 && wide_min > 0 && S >= wide_min && engine.Y[0].v8_ws && engine.Y[1].v8_ws);
        if (wide) {
            engine.wide_round(S, slots, nrow, vtoks, poses, prev1, prev2, nrep, best_toks, df_batch, any_smp);
        } else {
            for (int j = 0; j < S; ++j)
                if (L[j]->pend > 0) { engine.commit_slot(slots[j], L[j]->pos, L[j]->pend); L[j]->pend = 0; }
            engine.batch_step(S, slots, vtoks, poses, prev1, prev2, any_smp ? nullptr : best_toks);
        }
        third_group += R > 16;
        wide_rounds += wide;
        const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf0).count();
        pf_step += step_ms;
        pf_n++;
        // each stream's accepted drafts: its rows' picks against its drafts
        int acc[Q4_BMAX] = {}, picks[QW_G] = {};
        if (any_smp && !wide) {   // the batch megakernel: one row a stream
            int k = 0, sr0[Q4_BMAX], sn[Q4_BMAX];
            qz_sampler * ss[Q4_BMAX];
            for (int j = 0; j < S; ++j)
                if (L[j]->smp) { ss[k] = &L[j]->sp; sr0[k] = j; sn[k] = 1; ++k; }
            read_topk_wide(k, ss, sr0, sn);
            for (int j = 0; j < S; ++j) {
                if (L[j]->smp) L[j]->sp.key0 = L[j]->pos + 1;
                picks[r0[j]] = L[j]->smp ? L[j]->sp.sample_row(0) : engine.best_token(j);
            }
        } else {
            if (any_smp) {   // the sampled streams' rows' candidates
                int k = 0, sr0[Q4_BMAX], sn[Q4_BMAX];
                qz_sampler * ss[Q4_BMAX];
                for (int j = 0; j < S; ++j)
                    if (L[j]->smp) { ss[k] = &L[j]->sp; sr0[k] = r0[j]; sn[k] = nrow[j]; ++k; }
                const auto c0 = std::chrono::steady_clock::now();
                read_topk_wide(k, ss, sr0, sn);
                pick_read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
                pick_n++;
                static const bool bchk = qz_env_on("QZ_DF_BCHK");
                if (bchk) {   // each sampled row's best candidate is that row's argmax (its candidates' row)
                    constexpr int RW = QZ_TOPK_NB * QZ_TOPK;
                    for (int i = 0; i < k; ++i)
                        for (int t = 0; t < sn[i]; ++t) {
                            float bv = -INFINITY;
                            int bi = -1;
                            for (int lc = 0; lc < 2; ++lc)
                                for (int q = 0; q < RW; ++q) {
                                    const float2 cd = ss[i]->tk[lc][(size_t) t * RW + q];
                                    int id;
                                    memcpy(&id, &cd.y, sizeof id);
                                    if (id >= 0 && (cd.x > bv || (cd.x == bv && id < bi))) { bv = cd.x; bi = id; }
                                }
                            pick_chk++;
                            if (bi != best_toks[sr0[i] + t]) {
                                pick_bad++;
                                fprintf(stderr, "qwen4 batch: sampled row %d's candidates' best %d, its argmax %d\n", sr0[i] + t, bi, best_toks[sr0[i] + t]);
                            }
                        }
                }
            }
            const auto h0 = std::chrono::steady_clock::now();
            for (int j = 0; j < S; ++j) {
                int m = 0;
                if (L[j]->smp) {   // coupled target picks, or rejection sampling for unkeyed DFlash2
                    qz_sampler & sp = L[j]->sp;
                    const int n_draft = nrow[j] - 1;
                    int target = 0;
                    std::uniform_real_distribution<double> uniform(0.0, 1.0);
                    std::vector<float> p;
                    int ids[QZ_TOPK];
                    double qv[QZ_TOPK];
                    const df_draft_dist * dist = df_batch && n_draft > 0 ? &dists[zof[j]] : nullptr;
                    sp.key0 = L[j]->pos + 1;
                    if (sp.keyed || mtp_batch)   // compare coupled picks
                        for (; m < n_draft; ++m) {
                            const int t = sp.sample_row(m);
                            smp_try[std::min(m, 7)]++;
                            if (t != vtoks[r0[j] + 1 + m]) { target = t; break; }
                            smp_acc[std::min(m, 7)]++;
                        }
                    for (int r = 0; r < n_draft && !sp.keyed && df_batch; ++r) {
                        const int np = sp.row_chain(r, p);
                        if (np == 1) p.assign(1, 1.0f);
                        const int nq = dist->n[r];
                        const int * qids = dist->ids + r * DFF_TOP;
                        const float * qprobs = dist->q + r * DFF_TOP;
                        auto q_of = [&](int tok) -> double {
                            for (int i = 0; i < nq; ++i)
                                if (qids[i] == tok) return (double) qprobs[i];
                            return 0.0;
                        };
                        for (int i = 0; i < np; ++i) {
                            ids[i] = sp.cand[i].second;
                            qv[i] = q_of(ids[i]);
                        }
                        const int d = vtoks[r0[j] + 1 + r];
                        const double u = uniform(sp.rng);
                        const double u2 = uniform(sp.rng);
                        const qz_spec_out out = qz_spec_row(ids, p.data(), np, d, q_of(d), qv, u, u2);
                        smp_try[std::min(r, 7)]++;
                        if (!out.accepted) {
                            target = out.id;
                            break;
                        }
                        smp_acc[std::min(r, 7)]++;
                        ++m;
                    }
                    if (m == n_draft) target = sp.sample_row(n_draft);
                    best_toks[r0[j] + m] = target;   // the pick after its accepted drafts
                } else {
                    while (m < nrow[j] - 1 && best_toks[r0[j] + m] == vtoks[r0[j] + 1 + m]) ++m;
                }
                acc[j] = m;
                if (nrow[j] >= 2) {   // drafts tried: up to the first rejected
                    L[j]->dacc_s = 0.9f * L[j]->dacc_s + (float) m;
                    L[j]->dacc_t = 0.9f * L[j]->dacc_t + (float) std::min(m + 1, nrow[j] - 1);
                }
                for (int k = 0; k < m; ++k) picks[r0[j] + k] = vtoks[r0[j] + 1 + k];
                picks[r0[j] + m] = best_toks[r0[j] + m];
                df_acc += m;
            }
            if (any_smp) pick_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h0).count();
        }
        // each stream's tokens out now: one that ends (a stop id, max_new, its callback) keeps
        // only its rows through its last key's token (the stop id's, else the last emitted),
        // as its park's claim row needs (b.pos), so its accepted count stops there too
        for (int j = 0; j < S; ++j) {
            q4_bstream & b = *L[j];
            const size_t g0 = b.gen.size();
            qz_bemit(b, &picks[r0[j]], acc[j] + 1);
            if (b.end) {
                const int e = (int) (b.gen.size() - g0) + (b.stop == 1 ? 1 : 0);
                acc[j] = std::max(0, std::min(acc[j], e - 1));
            }
        }
        if (engine.use_mtp) {   // the accepted drafts' hidden pairs, then the last row's
            for (int j = 0; j < S; ++j) {
                q4_bstream & b = *L[j];
                const int sl = slots[j];
                for (int lc = 0; lc < 2; ++lc) {
                    const int card = Q4_HEAD0 + lc;
                    engine.on(card);
                    const auto rowR = [&](int r) { return r < Q4_TMAX ? engine.Y[card].rows[r].R : engine.Y[card].w_rows[r].R; };
                    const int hi = (int) b.hist_toks.size();
                    for (int k = 0; k < acc[j]; ++k)
                        QR_CHECK(hipMemcpyAsync(engine.Y[card].slot_R_hist[sl] + (size_t) (hi + k) * HCD, rowR(r0[j] + k),
                                                HCD * sizeof(float), hipMemcpyDeviceToDevice, 0));
                    QR_CHECK(hipMemcpyAsync(engine.Y[card].slot_mtp_h[sl], rowR(r0[j] + acc[j]),
                                            HCD * sizeof(float), hipMemcpyDeviceToDevice, 0));
                }
                for (int k = 0; k < acc[j]; ++k) b.hist_toks.push_back(vtoks[r0[j] + 1 + k]);
            }
        }
        if (df_batch) {   // the accepted rows into each stream's drafter ring
            const auto f0 = std::chrono::steady_clock::now();
            int nacc[Q4_BMAX], fpos[Q4_BMAX];
            for (int j = 0; j < S; ++j) {
                const q4_bslot & m = bs[slots[j]];
                nacc[j] = m.dfe == poses[j] ? acc[j] + 1 : 0;
                fpos[j] = poses[j];
            }
            for (int lc = 0; lc < 2; ++lc) {
                const int c = Q4_HEAD0 + lc;
                engine.on(c);
                const auto mode = engine.df_cache->fill_streams(lc, engine.Y[c].w_taps, R, S, r0, nacc, fpos, slots, 0);
                df_fill_direct += mode == q4_df_cache::fill_mode::direct;
                df_fill_capture += mode == q4_df_cache::fill_mode::capture;
                df_fill_replay += mode == q4_df_cache::fill_mode::replay;
            }
            for (int lc = 0; lc < 2; ++lc) { engine.on(Q4_HEAD0 + lc); QR_CHECK(hipStreamSynchronize(0)); }
            for (int j = 0; j < S; ++j) {
                if (!nacc[j]) continue;
                q4_bslot & m = bs[slots[j]];
                m.dfe = poses[j] + nacc[j];
                m.dfb = std::max(m.dfb, m.dfe - DF_KV_WINDOW);
            }
            df_fill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count();
        }
        for (int j = 0; j < S; ++j) {
            q4_bstream & b = *L[j];
            const int m = acc[j];
            const int a = b.anchor;
            b.tpos = b.pos;
            b.tn = m + 1;
            if (m == 0) { b.prev2 = b.prev1; b.prev1 = a; }
            else if (m == 1) { b.prev2 = a; b.prev1 = vtoks[r0[j] + 1]; }
            else { b.prev2 = vtoks[r0[j] + m - 1]; b.prev1 = vtoks[r0[j] + m]; }
            b.anchor = picks[r0[j] + m];
            b.pos += m + 1;
            b.pend = wide ? m : 0;
            b.rounds++;
            b.rows += m + 1;
        }
        if (df_batch) {   // the time model's scale, from this round
            const double all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count() - pass_ms;
            double & k = wide ? k_wide : k_mega;
            const double r = std::min(2.0, all / (wide ? t_wide(R, S) : t_mega(S)));   // a slow round (a flush) counts 2x at most
            k = std::clamp(0.9 * k + 0.1 * r, 0.7, 1.5);
        }
    };

    ops.leave = [&](q4_bstream & b) {
        qz_req & r = *b.r;
        const int sl = b.set;
        if (b.pend > 0) { engine.commit_slot(sl, b.pos, b.pend); b.pend = 0; }
        if (b.stop != -1) {
            // Ensure MTP K/V catch-up is flushed before parking so any solo MTP resume is exact.
            if (engine.use_mtp) {
                for (int lc = 0; lc < 2; ++lc) {
                    engine.on(Q4_HEAD0 + lc);
                    QR_CHECK(hipDeviceSynchronize());
                }
                flush_slot_mtp(b);
            }
            const int f = r.n_prompt + (int) b.gen.size() + (b.stop == 1 ? 1 : 0) - 1;
            const int n_logical = (int) engine.C[0].ptab_h.size();
            const bool can = f == b.pos && f >= 0 && (f >> 6) < n_logical && bs[sl].tab[f >> 6] >= 0;
            if (b.hand && b.stop == 5 && can && (int) b.keys.size() == r.n_prompt) {
                // the last stream decodes on alone: its slot stays as it is and its
                // continuation takes it as the live state (adopt_hand), nothing to the host
                park_hand();
                hand.on = true;
                hand.req = r.id;
                hand.sl = sl;
                hand.f = f;
                hand.keys = b.keys;
                for (int32_t g : b.gen) hand.keys.push_back((uint64_t) (uint32_t) g);
                hand.prompt = r.prompt;
                hand.gen = b.gen;
                hand.pkeys = b.keys;
                hand.owner = r.owner;
                return;
            }
            const bool saved = park_slot(sl, r.prompt, r.owner, r.id, b.gen, b.stop, b.stop_id, can, &b.keys);
            if (!saved && qz_batch_log()) {
                qz_stamp(stderr);
                fprintf(stderr, "qz_sched: qwen4 batch id %d not parked (claim %d, pos %d)\n", r.id, f, b.pos);
            }
        }
        clear_slot(sl);
    };

    ops.restore = [&] { sync_prefill(); };

    ops.prof = [&] {
        char b[64];
        snprintf(b, sizeof b, ", %.2f batch_step", pf_n ? pf_step / pf_n : 0.0);
        std::string o(b);
        if (allow24) o += ", >16 rows " + std::to_string(third_group) + "/" + std::to_string(pf_n);
        if (mtp_batch && df_props) {
            char d[160];
            snprintf(d, sizeof d, ", MTP %ld proposals in %ld rounds (%.2f ms/round, %.2f accepted)",
                     df_props, df_calls, df_prop_ms / df_calls, (double) df_acc / df_props);
            o += d;
            if (mh_chk) {
                snprintf(d, sizeof d, ", head picks checked %ld, %ld differ", mh_chk, mh_bad);
                o += d;
            }
        } else if (df_props) {
            char d[256];
            snprintf(d, sizeof d, ", drafts %ld in %ld passes (%.2f ms a pass, %.2f accepted), %.2f fill/rnd%s",
                     df_props, df_calls, df_prop_ms / std::max(1L, df_calls), (double) df_acc / df_props, pf_n ? df_fill_ms / pf_n : 0.0,
                     df_chk ? (df_bad ? ", BATCHED PROPOSALS DIFFER" : ", batched proposals = solo") : "");
            o += d;
            snprintf(d, sizeof d, ", fill GPU calls %ld direct/%ld capture/%ld replay",
                     df_fill_direct, df_fill_capture, df_fill_replay);
            o += d;
            snprintf(d, sizeof d, ", %ld of %d rounds wide (%ld plain by the time model: x%.2f wide, x%.2f plain, x%.2f pass)",
                     wide_rounds, pf_n, cost_mega, k_wide, k_mega, k_pass);
            o += d;
            if (pick_n) {
                snprintf(d, sizeof d, ", sampled picks %.2f + %.2f ms (candidates + host) a wide round%s", pick_read_ms / pick_n, pick_host_ms / pick_n,
                         pick_chk ? (pick_bad ? ", CANDIDATE ROWS DIFFER" : ", candidate rows = argmax") : "");
                o += d;
            }
            if (smp_try[0]) {
                o += " | sampled accept by draft:";
                for (int r = 0; r < 8 && smp_try[r]; ++r) { snprintf(d, sizeof d, " %.2f", (double) smp_acc[r] / smp_try[r]); o += d; }
            }
            o += " | pass ms by streams:";
            for (int n = 1; n <= Q4_BMAX; ++n)
                if (df_cnt_n[n] > 1) { snprintf(d, sizeof d, " %d:%.2f", n, df_ms_n[n] / (df_cnt_n[n] - 1)); o += d; }
        }
        return o;
    };
    std::vector<q4_bstream> B;
    ops.tag = [&] {
        int nsmp = 0;
        for (const q4_bstream & b : B) nsmp += b.smp;
        return std::string("qwen4, ") + std::to_string(nsmp) + " sampled";
    };

    try {
        qz_batch_run(c, rs, n, B, ops, [&] { return aborted.load(); });
        batch_resident = false;
    } catch (const qr_error &) {
        batch_cap = -1;
        batch_resident = false;
        failed = true;
        for (int sl = 0; sl < Q4_BMAX; ++sl)
            if (bs[sl].on) clear_slot(sl, false);
        for (q4_bstream & b : B)   // the batch's requests, joiners included
            if (b.r && !b.r->bend) { b.r->rc = -1; b.r->st.stop = -1; }
        for (int k = 0; k < n; ++k) {
            if (!rs[k]->bend) { rs[k]->rc = -1; rs[k]->st.stop = -1; }
        }
    }
}

// ---- QZ_Q4_MSCHK=1: row exactness across round shapes (batching plan, phase B) ----
// At the decode hand-over (nothing pending, n_rep 0) the anchor row runs through every
// shape the engine has: the 1-row cycle (step), the q4_verify megakernel at T = 2 and 3,
// the graph verifier at T = 4 and 8, and the batched verify with S = 2, 3, 4 copies of
// the live sequence. Each run starts from the same saved state. Per row it compares the
// final residual R (all HCD floats, bitwise), the head pair's top logit (bitwise) and the
// picked token, and prints one line: '=' equal to the reference, else which of R / v / t
// differ. Row 0's reference is T=2 (the MTP round's verify); row k >= 1 is compared across
// the verify widths that hold it with the same drafts. The real decode then starts from
// the restored state: the check changes nothing but the time.
void q4_ctx::mschk(int anchor, int pos) {
    q4c_engine & E = engine;
    const int H = Q4_HEAD0;
    const int n = (int) E.toks.size();
    if (n < 8 || pos + 8 >= E.capacity) return;
    if (seq.npg && !seq.ensure(pos, pos + 7)) return;
    seq.commit();
    sync_prefill();
    for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipDeviceSynchronize()); }

    // the state a round reads: recurrent (GDN + PLE history), row 0's residual (the MTP
    // draft's input) and the MTP hidden
    float * rec[QZ_NC] = {}, * hr[QZ_NC] = {}, * mh[QZ_NC] = {};
    for (int c = 0; c < QZ_NC; ++c) {
        E.on(c);
        QR_CHECK(hipMalloc((void **) &rec[c], QR_RECURRENT * sizeof(float)));
        QR_CHECK(hipMemcpy(rec[c], E.C[c].recurrent, QR_RECURRENT * sizeof(float), hipMemcpyDeviceToDevice));
        QR_CHECK(hipMalloc((void **) &hr[c], HCD * sizeof(float)));
        QR_CHECK(hipMemcpy(hr[c], E.Y[c].h.R, HCD * sizeof(float), hipMemcpyDeviceToDevice));
        if (E.use_mtp && q4_owns_head(c) && E.C[c].mtp_hidden) {
            QR_CHECK(hipMalloc((void **) &mh[c], HCD * sizeof(float)));
            QR_CHECK(hipMemcpy(mh[c], E.C[c].mtp_hidden, HCD * sizeof(float), hipMemcpyDeviceToDevice));
        }
    }
    const auto restore = [&]() {
        for (int c = 0; c < QZ_NC; ++c) {
            E.on(c);
            QR_CHECK(hipMemcpy(E.C[c].recurrent, rec[c], QR_RECURRENT * sizeof(float), hipMemcpyDeviceToDevice));
            QR_CHECK(hipMemcpy(E.Y[c].h.R, hr[c], HCD * sizeof(float), hipMemcpyDeviceToDevice));
            if (mh[c]) QR_CHECK(hipMemcpy(E.C[c].mtp_hidden, mh[c], HCD * sizeof(float), hipMemcpyDeviceToDevice));
            QR_CHECK(hipDeviceSynchronize());
        }
    };

    struct sig { uint64_t h = 0; float v = 0; int tok = -1; bool on = false; };
    const auto rhash = [&](const float * dR) {
        std::vector<uint32_t> b(HCD);
        E.on(H);
        QR_CHECK(hipMemcpy(b.data(), dR, HCD * sizeof(float), hipMemcpyDeviceToHost));
        uint64_t x = 1469598103934665603ull;
        for (uint32_t w : b) { x ^= w; x *= 1099511628211ull; }
        return x;
    };
    const auto card_best = [&](int row) {   // best_v[0] of all head cards for a row's args
        float best = -INFINITY;
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = H + lc;
            E.on(c);
            float f;
            QR_CHECK(hipMemcpy(&f, (row == 0 ? E.Y[c].h.best_v : E.Y[c].rows[row].best_v),
                               sizeof(float), hipMemcpyDeviceToHost));
            best = std::max(best, f);
        }
        return best;
    };
    const auto v8_best = [&](int row) {
        float best = -INFINITY;
        for (int lc = 0; lc < 2; ++lc) {
            const int c = H + lc;
            E.on(c);
            float blk[V8_VOCAB_BLOCKS];
            const char * base = (const char *) E.Y[c].v8_ws + offsetof(q4_v8_ws, best_v);
            QR_CHECK(hipMemcpy(blk, base + (size_t) row * V8_VOCAB_BLOCKS * sizeof(float), sizeof(blk), hipMemcpyDeviceToHost));
            for (float f : blk) best = std::max(best, f);
        }
        return best;
    };

    // the rows: the anchor, then fixed drafts from the history (valid ids, any values do)
    int vt[Q4_TMAX];
    vt[0] = anchor;
    for (int k = 1; k < Q4_TMAX; ++k) vt[k] = E.toks[n - k];

    // shapes: T1 T2 T3 T4 T8, then B2 .. B<Q4_BMAX> from QB, then M2 .. M<Q4_BMAX> from QM
    constexpr int QB = 5, QM = QB + Q4_BMAX - 1, NSH = QM + Q4_BMAX - 1;
    std::string names[NSH] = {"T1", "T2", "T3", "T4", "T8"};
    for (int S = 2; S <= Q4_BMAX; ++S) { names[QB + S - 2] = "B" + std::to_string(S); names[QM + S - 2] = "M" + std::to_string(S); }
    sig s[NSH][Q4_TMAX];   // [shape][row]

    // T1: the decode step (q4_cycle<1>)
    restore();
    {
        const int t = E.step(anchor, pos);
        E.toks.pop_back();
        s[0][0] = {rhash(E.Y[H].h.R), card_best(0), t, true};
    }
    // T2, T3: q4_verify; T4, T8: the graph verifier when it is there
    const int Ts[4] = {2, 3, 4, 8};
    for (int i = 0; i < 4; ++i) {
        const int T = Ts[i];
        if (!E.Y[H].rows[T - 1].R) continue;                       // rows not allocated
        const bool v8 = Q4_TP == 2 && E.v8_rows(T) && E.Y[0].v8_ws && E.Y[QZ_NC - 1].v8_ws;
        if (T == 8 && !v8) continue;
        restore();
        int best[Q4_TMAX] = {};
        E.verify(T, vt, pos, 0, best);
        for (int r = 0; r < T; ++r)
            s[1 + i][r] = {rhash(E.Y[H].rows[r].R), v8 ? v8_best(r) : card_best(r), best[r], true};
    }
    // B2..B4: the batched verify, every slot a copy of the live sequence at the anchor
    if (E.use_batch) {
        const int p1 = E.toks[n - 1], p2 = E.toks[n - 2];
        for (int S = 2; S <= Q4_BMAX; ++S) {
            restore();
            int slots[Q4_BMAX], vtoks[Q4_BMAX], poses[Q4_BMAX], pr1[Q4_BMAX], pr2[Q4_BMAX], best[Q4_BMAX] = {};
            for (int j = 0; j < S; ++j) {
                take_slot(j, pos);
                slots[j] = j; vtoks[j] = anchor; poses[j] = pos; pr1[j] = p1; pr2[j] = p2;
            }
            E.batch_step(S, slots, vtoks, poses, pr1, pr2, best);
            for (int j = 0; j < S; ++j)
                s[QB + S - 2][j] = {rhash(E.Y[H].rows[j].R), card_best(j), best[j], true};
            for (int j = 0; j < S; ++j) clear_slot(j);
        }
        // M2..M4: slot 0 is the live sequence at the anchor; the others run rows at shorter
        // positions of the same history (pos / (j + 1): other lengths, dense next to a sparse
        // one). Their rows mean nothing; slot 0's must not move.
        for (int S = 2; S <= Q4_BMAX; ++S) {
            restore();
            int slots[Q4_BMAX], vtoks[Q4_BMAX], poses[Q4_BMAX], pr1[Q4_BMAX], pr2[Q4_BMAX], best[Q4_BMAX] = {};
            for (int j = 0; j < S; ++j) {
                take_slot(j, pos);
                const int pj = j == 0 ? pos : std::max(2, pos / (j + 1));
                if (j > 0) {   // its row's page private: its write must not touch slot 0's history
                    const int lp = pj >> 6, ph = seq.page_fresh();
                    if (ph >= 0) {
                        if (bs[j].tab[lp] >= 0) seq.page_drop(bs[j].tab[lp]);
                        bs[j].tab[lp] = ph;
                        for (int c = 0; c < QZ_NC; ++c) E.Y[c].slot_ptab_h[j][lp] = ph;
                        E.set_slot_table(j);
                    }
                }
                slots[j] = j; vtoks[j] = j == 0 ? anchor : E.toks[pj]; poses[j] = pj;
                pr1[j] = E.toks[pj - 1]; pr2[j] = E.toks[pj - 2];
            }
            E.batch_step(S, slots, vtoks, poses, pr1, pr2, best);
            s[QM + S - 2][0] = {rhash(E.Y[H].rows[0].R), card_best(0), best[0], true};
            for (int j = 0; j < S; ++j) clear_slot(j);
        }
        batch_resident = false;
        E.batch_bound_S = 0;
    }
    // QZ_Q4_MSCHK=2: the median ms of each shape (state restored before every run, not timed)
    static const int mschk_mode = qz_env_int("QZ_Q4_MSCHK", 0);
    std::string tline;
    if (mschk_mode >= 2) {
        using clk = std::chrono::steady_clock;
        const auto timed = [&](const std::function<void()> & f) {
            std::vector<double> v;
            for (int rep = 0; rep < 9; ++rep) {
                restore();
                const auto a = clk::now();
                f();
                for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipDeviceSynchronize()); }
                v.push_back(std::chrono::duration<double, std::milli>(clk::now() - a).count());
            }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        char b[64];
        snprintf(b, sizeof b, " T1 %.2f", timed([&] { E.step(anchor, pos); E.toks.pop_back(); }));
        tline += b;
        for (int i = 0; i < 4; ++i) {
            const int T = Ts[i];
            if (!s[1 + i][0].on) continue;
            int best[Q4_TMAX];
            snprintf(b, sizeof b, " T%d %.2f", T, timed([&] { E.verify(T, vt, pos, 0, best); }));
            tline += b;
        }
        if (E.use_mtp) {   // one MTP draft (no catch-up rows), as the solo loop launches it
            const q4c_mtp_cu cu[Q4_TP] = {};
            const float * dh[Q4_TP];
            for (int lc = 0; lc < Q4_TP; ++lc) dh[lc] = E.Y[H + lc].h.R;
            int dr[1];
            snprintf(b, sizeof b, " D1 %.2f", timed([&] { E.launch_mtp(0, cu, anchor, pos, dh, dr); }));
            tline += b;
        }
        // the prefill chunk's kernels at small M (the shape a wide verify would build on):
        // m rows of the history's tokens at pos, toks and the drafter's range put back after
        if (pos + 64 < E.capacity && (!seq.npg || seq.ensure(pos, pos + 63))) {
            seq.commit();
            std::vector<int32_t> ct(64);
            for (int k = 0; k < 64; ++k) ct[k] = E.toks[std::max(0, n - 64 + k)];
            const int db = engine.df_begin, de = engine.df_end;
            for (int m : {2, 4, 8, 16, 32, 48, 64}) {
                snprintf(b, sizeof b, " P%d %.2f", m, timed([&] {
                    engine.chunk(ct.data(), pos, m);
                    E.toks.resize(n);
                    engine.df_begin = db; engine.df_end = de;
                }));
                tline += b;
            }
            // the same rows through the verify rounds (QZ_Q4_PF_WIDE's path)
            if (Q4_TP == 2 && Q4_PP == 1 && E.use_verify && E.Y[0].v8_ws && E.Y[1].v8_ws)
                for (int m : {2, 4, 8, 16, 32, 48, 64}) {
                    snprintf(b, sizeof b, " V%d %.2f", m, timed([&] {
                        engine.chunk_verify(ct.data(), pos, m);
                        E.toks.resize(n);
                        engine.df_begin = db; engine.df_end = de;
                    }));
                    tline += b;
                }
        }
        if (E.use_batch) {
            const int p1 = E.toks[n - 1], p2 = E.toks[n - 2];
            for (int S = 2; S <= Q4_BMAX; ++S) {
                int slots[Q4_BMAX], vtoks[Q4_BMAX], poses[Q4_BMAX], pr1[Q4_BMAX], pr2[Q4_BMAX], best[Q4_BMAX];
                for (int j = 0; j < S; ++j) { take_slot(j, pos); slots[j] = j; vtoks[j] = anchor; poses[j] = pos; pr1[j] = p1; pr2[j] = p2; }
                snprintf(b, sizeof b, " B%d %.2f", S, timed([&] { E.batch_step(S, slots, vtoks, poses, pr1, pr2, best); }));
                tline += b;
                // the same with a different token per stream (the experts of distinct rows, as in serving)
                for (int j = 0; j < S; ++j) vtoks[j] = vt[j];
                snprintf(b, sizeof b, " Bd%d %.2f", S, timed([&] { E.batch_step(S, slots, vtoks, poses, pr1, pr2, best); }));
                tline += b;
                for (int j = 0; j < S; ++j) clear_slot(j);
            }
            batch_resident = false;
            E.batch_bound_S = 0;
        }
    }
    // QZ_Q4_MSCHK=3: where q4_verify's time goes, per section kind, for T = 2, 3 (one
    // stream) and S = 2..4 batched streams with distinct tokens (head card's grid barriers)
    if (mschk_mode == 3) {
        int khz = 0;
        E.on(H);
        QR_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, qz_dev_of(H)));
        const auto prof = [&](const char * nm, const std::function<void()> & f) {
            restore();
            E.on(H);
            int on = 1;
            QR_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(q4_prof_on), &on, sizeof on));
            f();
            for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipDeviceSynchronize()); }
            E.on(H);
            on = 0;
            QR_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(q4_prof_on), &on, sizeof on));
            int nk = 0;
            QR_CHECK(hipMemcpyFromSymbol(&nk, HIP_SYMBOL(q4_prof_n), sizeof nk));
            std::vector<unsigned long long> t(nk + 1);
            std::vector<int> sc(nk + 1);
            const int nbk = E.Y[H].ncu;
            std::vector<unsigned long long> arr((size_t) 1024 * 64);
            QR_CHECK(hipMemcpyFromSymbol(arr.data(), HIP_SYMBOL(q4_prof_arr), arr.size() * sizeof(unsigned long long)));
            QR_CHECK(hipMemcpyFromSymbol(t.data(), HIP_SYMBOL(q4_prof_t), (nk + 1) * sizeof(unsigned long long)));
            QR_CHECK(hipMemcpyFromSymbol(sc.data(), HIP_SYMBOL(q4_prof_s), (nk + 1) * sizeof(int)));
            // kinds: embed, ple, down (norm + hc_down), up (hc_up mix), exch, head, moe, and
            // the GDN / attention ops by segment between grid barriers (g0.., a0..)
            std::map<std::string, double> k, kcrit, kmean, kbar;
            std::map<std::string, std::map<int, int>> kslow;   // which block is the slowest, how often
            for (int b = 1; b <= nk; ++b) {
                const double d = (double) (t[b] - t[b - 1]) / khz;   // ms
                double amax = 0, asum = 0;
                int bmax = 0;
                if (b < 1024)
                    for (int x = 0; x < nbk; ++x) {
                        const double a = (double) ((long long) (arr[(size_t) b * 64 + x] - t[b - 1])) / khz;
                        asum += a;
                        if (a > amax) { amax = a; bmax = x; }
                    }
                const int x = sc[b];
                std::string kd;
                if (x < 0) kd = "embed";
                else {
                    const int sub = x >> 4, ph = x & 15, il = sub >> 1;
                    if (sub == 2 * NL) kd = "head";
                    else if (ph == 0) kd = "ple";
                    else if (ph == 1) kd = "down";
                    else if (ph == 4) kd = "up";
                    else if (ph == 3) kd = "exch";
                    else if (sub & 1) kd = "moe" + std::to_string(ph == 2 ? 0 : ph - 8);
                    else kd = std::string(E.Y[H].h.L[il].recr ? "g" : "a") + std::to_string(ph == 2 ? 0 : ph - 8);
                }
                k[kd] += d;
                kcrit[kd] += amax; kmean[kd] += asum / nbk; kbar[kd] += d - amax;
                kslow[kd][bmax]++;
            }
            std::string o = std::string(" ") + nm + ":";
            char b[48];
            for (const auto & kv : k) { snprintf(b, sizeof b, " %s %.2f", kv.first.c_str(), kv.second); o += b; }
            // the split: critical block's work / mean block's work / barrier, and the usual slowest block
            std::string o2;
            for (const auto & kv : k) {
                int sb = -1, sn = 0, tot = 0;
                for (const auto & q : kslow[kv.first]) { tot += q.second; if (q.second > sn) { sn = q.second; sb = q.first; } }
                char c2[96];
                snprintf(c2, sizeof c2, " %s %.2f/%.2f/%.2f(b%d %d%%)", kv.first.c_str(), kcrit[kv.first], kmean[kv.first],
                         kbar[kv.first], sb, tot ? 100 * sn / tot : 0);
                o2 += c2;
            }
            snprintf(b, sizeof b, " = %.2f", (double) (t[nk] - t[0]) / khz);
            o += b;
            qz_stamp(stderr);
            fprintf(stderr, "q4 mschk #%d pos %d prof%s\n", req_id, pos, o.c_str());
            qz_stamp(stderr);
            fprintf(stderr, "q4 mschk #%d pos %d split %s crit/mean/bar:%s\n", req_id, pos, nm, o2.c_str());
        };
        int best[Q4_TMAX];
        for (int T = 2; T <= 3; ++T) {
            char nm[8]; snprintf(nm, sizeof nm, "T%d", T);
            prof(nm, [&] { E.verify(T, vt, pos, 0, best); });
        }
        if (E.use_batch) {
            for (int S = 2; S <= Q4_BMAX; ++S) {
                int slots[Q4_BMAX], vtoks[Q4_BMAX], poses[Q4_BMAX], pr1[Q4_BMAX], pr2[Q4_BMAX];
                for (int j = 0; j < S; ++j) {
                    take_slot(j, pos);
                    slots[j] = j; vtoks[j] = vt[j]; poses[j] = pos; pr1[j] = E.toks[n - 1]; pr2[j] = E.toks[n - 2];
                }
                char nm[8]; snprintf(nm, sizeof nm, "B%d", S);
                prof(nm, [&] { E.batch_step(S, slots, vtoks, poses, pr1, pr2, best); });
                for (int j = 0; j < S; ++j) clear_slot(j);
            }
            batch_resident = false;
            E.batch_bound_S = 0;
        }
    }
    // QZ_Q4_MSCHK=5: the graph verifier's T8 round per step kind (card 0, run directly with
    // events between the steps: QZ_NO_GRAPHS=1), the median of 5 rounds
    if (mschk_mode == 5 && E.Y[0].v8_ws && E.Y[1].v8_ws && pos + 8 < E.capacity) {
        static std::vector<hipEvent_t> ev;
        static std::vector<int> kd;
        static hipStream_t st0;
        st0 = E.Y[0].v8_st;
        q4_vg_mark = [](int k, hipStream_t st) {
            if (st != st0) return;
            hipEvent_t e;
            (void) hipEventCreate(&e);
            (void) hipEventRecord(e, st);
            ev.push_back(e); kd.push_back(k);
        };
        constexpr int NK = 15;
        const char * kn[NK] = {"mix", "gdn_qkvz", "gdn_step", "gdn_out", "attn_q", "attn_kv_idx", "attn_core",
                               "attn_wo", "moe_router", "moe_topk", "moe_gu", "moe_down", "exch", "head", "ple"};
        for (int TT : {4, 8}) {
        std::vector<std::vector<double>> v(NK);
        for (int rep = 0; rep < 6; ++rep) {
            restore();
            ev.clear(); kd.clear();
            int best[Q4_TMAX];
            E.verify(TT, vt, pos, 0, best);
            for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipDeviceSynchronize()); }
            if (rep == 0) { for (hipEvent_t e : ev) (void) hipEventDestroy(e); continue; }
            double t[NK] = {};
            for (size_t i = 1; i < ev.size(); ++i) {
                float ms = 0;
                (void) hipEventElapsedTime(&ms, ev[i - 1], ev[i]);
                if (kd[i] >= 0) t[kd[i]] += ms;
            }
            for (int k = 0; k < NK; ++k) v[k].push_back(t[k]);
            for (hipEvent_t e : ev) (void) hipEventDestroy(e);
        }
        std::string pl;
        char b[64];
        double tot = 0;
        for (int k = 0; k < NK; ++k) {
            std::sort(v[k].begin(), v[k].end());
            const double med = v[k].empty() ? 0 : v[k][v[k].size() / 2];
            tot += med;
            snprintf(b, sizeof b, " %s %.2f", kn[k], med);
            pl += b;
        }
        qz_stamp(stderr);
        fprintf(stderr, "q4 vgprof #%d pos %d T%d ms: total %.2f |%s\n", req_id, pos, TT, tot, pl.c_str());
        }
        q4_vg_mark = nullptr;
    }
    // QZ_Q4_MSCHK=4: the wide verify's attention (qwen4_wide.h) against the graph verifier's.
    // A T8 round leaves the last attention layer's inputs in the row buffers; the wide
    // kernels rerun that layer's attention with the 8 rows as 1, 2 and 8 streams, each
    // stream on its own copy of the page table, and every row's ao must be bit-equal.
    if (mschk_mode == 4 && E.Y[0].v8_ws && E.Y[1].v8_ws && pos + 8 < E.capacity) {
        int il = NL - 1;
        while (il >= 0 && E.C[0].ly[il].recr) --il;
        restore();
        int best[Q4_TMAX];
        E.verify(8, vt, pos, 0, best);
        for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipDeviceSynchronize()); }
        const size_t na = (size_t) QR_HQL * HD;
        std::vector<float> ref((size_t) QZ_NC * 8 * na), got(na);
        for (int c = 0; c < QZ_NC; ++c) {
            E.on(c);
            for (int t = 0; t < 8; ++t)
                QR_CHECK(hipMemcpy(ref.data() + ((size_t) c * 8 + t) * na, E.Y[c].rows[t].ao, na * sizeof(float), hipMemcpyDeviceToHost));
        }
        const int n_logical = (int) E.C[0].ptab_h.size();
        q4c_args * wA[QZ_NC] = {};
        q4w_meta * wM[QZ_NC] = {};
        int * pt[QZ_NC][8] = {};
        for (int c = 0; c < QZ_NC; ++c) {
            E.on(c);
            QR_CHECK(hipMalloc((void **) &wA[c], 8 * sizeof(q4c_args)));
            QR_CHECK(hipMalloc((void **) &wM[c], sizeof(q4w_meta)));
            for (int k = 0; k < 8; ++k) {
                QR_CHECK(hipMalloc((void **) &pt[c][k], n_logical * sizeof(int)));
                QR_CHECK(hipMemcpy(pt[c][k], E.Y[c].h.ptab, n_logical * sizeof(int), hipMemcpyDeviceToDevice));
            }
        }
        const bool sp = E.sparse_attention && pos + 7 >= QSA_FIRST;
        const int ns = std::min(E.Y[0].ncu, Q4_FL_NS);
        constexpr int NS_SP_MAX = (QSA_KEEP * CRATIO + CRATIO - 1 + Q4_FL_TP - 1) / Q4_FL_TP;
        const int ns_sp = (sp && E.Y[0].h.index_gather && NS_SP_MAX < ns) ? NS_SP_MAX : ns;
        char b[96];
        std::string wl;
        int wbad = 0;
        for (int NS : {1, 2, 8}) {
            q4w_meta m{};
            m.R = 8; m.NS = NS;
            for (int t = 0; t < 8; ++t) m.pos[t] = pos + t;
            for (int k = 0; k <= NS; ++k) m.sb[k] = k * 8 / NS;
            double ms = 0;
            for (int c = 0; c < QZ_NC; ++c) {
                E.on(c);
                q4c_args A[8];
                for (int t = 0; t < 8; ++t) { A[t] = E.Y[c].rows[t]; A[t].ptab = pt[c][t * NS / 8]; }
                QR_CHECK(hipMemcpy(wA[c], A, sizeof A, hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(wM[c], &m, sizeof m, hipMemcpyHostToDevice));
                for (int t = 0; t < 8; ++t) QR_CHECK(hipMemset(E.Y[c].rows[t].ao, 0, na * sizeof(float)));
                QR_CHECK(hipDeviceSynchronize());
                const auto a = std::chrono::steady_clock::now();
                q4w_attn(wA[c], wM[c], m, il, sp && E.C[c].ly[il].index.raw, E.Y[c].ncu, ns_sp, 0, false);   // the query is done
                QR_CHECK(hipDeviceSynchronize());
                ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            }
            std::string r;
            for (int c = 0; c < QZ_NC; ++c) {
                E.on(c);
                for (int t = 0; t < 8; ++t) {
                    QR_CHECK(hipMemcpy(got.data(), E.Y[c].rows[t].ao, na * sizeof(float), hipMemcpyDeviceToHost));
                    const bool eq = !memcmp(got.data(), ref.data() + ((size_t) c * 8 + t) * na, na * sizeof(float));
                    if (!eq) { ++wbad; r += "c" + std::to_string(c) + "r" + std::to_string(t) + " "; }
                }
            }
            snprintf(b, sizeof b, " NS%d:%s(%.2f ms)", NS, r.empty() ? "= " : r.c_str(), ms / QZ_NC);
            wl += b;
        }
        for (int c = 0; c < QZ_NC; ++c) {
            E.on(c);
            QR_CHECK(hipFree(wA[c])); QR_CHECK(hipFree(wM[c]));
            for (int k = 0; k < 8; ++k) QR_CHECK(hipFree(pt[c][k]));
        }
        qz_stamp(stderr);
        fprintf(stderr, "q4 wide attn #%d pos %d layer %d%s: %s%s\n", req_id, pos, il, sp ? " sparse" : "",
                wbad ? "DIFF" : "ok", wl.c_str());

        // the MoE: references from the graph verifier's 8-row kernels on two sets of inputs
        // (A: the rows' mixed as the round left it, B: its negation), then 16 rows (A + B)
        // and 12 rows (A + B's first 4) in one wide launch; every row's part bit-equal
        {
            const int ilm = NL / 2;
            constexpr int FLm = FFE / 2, GU = NE_USED * FLm + FFS / 2;
            std::vector<float> mixA((size_t) QZ_NC * 8 * D), refA((size_t) QZ_NC * 8 * D), refB((size_t) QZ_NC * 8 * D), gp(D);
            q4c_args * A8[QZ_NC] = {}, * W16[QZ_NC] = {};
            q4w_ws * ws16[QZ_NC] = {};
            std::vector<void *> extra[QZ_NC];
            q4c_args hw[QZ_NC][16];
            using clk = std::chrono::steady_clock;
            double t8 = 0, t16 = 0;
            const auto runv8 = [&](int c) {
                E.on(c);
                hipLaunchKernelGGL((k_v8_quant_d<0>), dim3(8), dim3(512), 0, 0, A8[c], E.Y[c].v8_ws, -1);
                QR_CHECK(hipDeviceSynchronize());
                const auto a0 = clk::now();
                q4w_moe<8>(A8[c], E.Y[c].v8_ws, ilm, 8, 0);
                QR_CHECK(hipDeviceSynchronize());
                return std::chrono::duration<double, std::milli>(clk::now() - a0).count();
            };
            const auto setmix = [&](int c, int t, const float * src, float sign) {
                std::vector<float> v(src, src + D);
                for (float & f : v) f *= sign;
                QR_CHECK(hipMemcpy(hw[c][t].mixed, v.data(), D * sizeof(float), hipMemcpyHostToDevice));
            };
            for (int c = 0; c < QZ_NC; ++c) {
                E.on(c);
                QR_CHECK(hipMalloc((void **) &A8[c], 8 * sizeof(q4c_args)));
                QR_CHECK(hipMalloc((void **) &W16[c], 16 * sizeof(q4c_args)));
                QR_CHECK(hipMalloc((void **) &ws16[c], sizeof(q4w_ws)));
                for (int t = 0; t < 16; ++t) {
                    hw[c][t] = E.Y[c].rows[t & 7];
                    if (t < 8) continue;
                    auto al = [&](float *& f, size_t n) { QR_CHECK(hipMalloc((void **) &f, n * sizeof(float))); extra[c].push_back(f); };
                    al(hw[c][t].mixed, D); al(hw[c][t].logits_r, NE); al(hw[c][t].g, GU); al(hw[c][t].u, GU);
                    al(hw[c][t].sg, 4); al(hw[c][t].part, D);
                }
                QR_CHECK(hipMemcpy(A8[c], hw[c], 8 * sizeof(q4c_args), hipMemcpyHostToDevice));
                for (int t = 0; t < 8; ++t)
                    QR_CHECK(hipMemcpy(mixA.data() + ((size_t) c * 8 + t) * D, hw[c][t].mixed, D * sizeof(float), hipMemcpyDeviceToHost));
                t8 += runv8(c);
                for (int t = 0; t < 8; ++t)
                    QR_CHECK(hipMemcpy(refA.data() + ((size_t) c * 8 + t) * D, hw[c][t].part, D * sizeof(float), hipMemcpyDeviceToHost));
                for (int t = 0; t < 8; ++t) setmix(c, t, mixA.data() + ((size_t) c * 8 + t) * D, -1.f);
                runv8(c);
                for (int t = 0; t < 8; ++t)
                    QR_CHECK(hipMemcpy(refB.data() + ((size_t) c * 8 + t) * D, hw[c][t].part, D * sizeof(float), hipMemcpyDeviceToHost));
            }
            std::string ml;
            int mbad = 0;
            for (int nr : {16, 12}) {
                std::string r;
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    for (int t = 0; t < 16; ++t) setmix(c, t, mixA.data() + ((size_t) c * 8 + (t & 7)) * D, t < 8 ? 1.f : -1.f);
                    QR_CHECK(hipMemcpy(W16[c], hw[c], 16 * sizeof(q4c_args), hipMemcpyHostToDevice));
                    hipLaunchKernelGGL((k_v8_quant_d<0, q4w_ws>), dim3(nr), dim3(512), 0, 0, W16[c], ws16[c], -1);
                    QR_CHECK(hipDeviceSynchronize());
                    const auto a0 = clk::now();
                    q4w_moe<16>(W16[c], ws16[c], ilm, nr, 0);
                    QR_CHECK(hipDeviceSynchronize());
                    if (nr == 16) t16 += std::chrono::duration<double, std::milli>(clk::now() - a0).count();
                    for (int t = 0; t < nr; ++t) {
                        QR_CHECK(hipMemcpy(gp.data(), hw[c][t].part, D * sizeof(float), hipMemcpyDeviceToHost));
                        const float * ref = (t < 8 ? refA.data() : refB.data()) + ((size_t) c * 8 + (t & 7)) * D;
                        if (memcmp(gp.data(), ref, D * sizeof(float))) { ++mbad; r += "c" + std::to_string(c) + "r" + std::to_string(t) + " "; }
                    }
                }
                snprintf(b, sizeof b, " R%d:%s", nr, r.empty() ? "=" : r.c_str());
                ml += b;
            }
            // per kernel on card 0, over all layers' weights (each layer once), 8 rows vs 16 rows
            std::string kl;
            {
                E.on(0);
                const char * kn[5] = {"router", "topk", "gu", "quant", "down"};
                for (int VTr : {8, 16}) {
                    std::vector<hipEvent_t> ev;
                    auto mark = [&](int) { hipEvent_t e; (void) hipEventCreate(&e); (void) hipEventRecord(e, 0); ev.push_back(e); };
                    double tk[5] = {};
                    int nu_sum = 0;
                    for (int rep = 0; rep < 3; ++rep) {
                        ev.clear();
                        mark(-1);
                        for (int l = 0; l < NL; ++l) {
                            if (VTr == 8) q4w_moe<8>(A8[0], E.Y[0].v8_ws, l, 8, 0, mark);
                            else q4w_moe<16>(W16[0], ws16[0], l, 16, 0, mark);
                            if (rep == 0) {
                                int nu_l = 0;
                                QR_CHECK(hipMemcpy(&nu_l, VTr == 8 ? &E.Y[0].v8_ws->nu : &ws16[0]->nu, sizeof(int), hipMemcpyDeviceToHost));
                                nu_sum += nu_l;
                            }
                        }
                        QR_CHECK(hipDeviceSynchronize());
                        if (rep == 0) continue;
                        for (size_t i = 1; i < ev.size(); ++i) { float ms = 0; (void) hipEventElapsedTime(&ms, ev[i - 1], ev[i]); tk[(i - 1) % 5] += ms / 2; }
                        for (hipEvent_t e : ev) (void) hipEventDestroy(e);
                    }
                    kl += VTr == 8 ? " | 8 rows:" : " | 16 rows:";
                    snprintf(b, sizeof b, " nu %.1f", nu_sum / (double) NL); kl += b;
                    double tot = 0;
                    for (int k = 0; k < 5; ++k) { snprintf(b, sizeof b, " %s %.2f", kn[k], tk[k]); kl += b; tot += tk[k]; }
                    snprintf(b, sizeof b, " = %.2f ms", tot); kl += b;
                }
            }
            for (int c = 0; c < QZ_NC; ++c) {
                E.on(c);
                for (int t = 0; t < 8; ++t) setmix(c, t, mixA.data() + ((size_t) c * 8 + t) * D, 1.f);
                QR_CHECK(hipFree(A8[c])); QR_CHECK(hipFree(W16[c])); QR_CHECK(hipFree(ws16[c]));
                for (void * x : extra[c]) QR_CHECK(hipFree(x));
            }
            qz_stamp(stderr);
            fprintf(stderr, "q4 wide moe #%d layer %d: %s%s; 40 layers, card 0%s\n",
                    req_id, ilm, mbad ? "DIFF" : "ok", ml.c_str(), kl.c_str());
            (void) t8; (void) t16;
        }
    }
    // QZ_Q4_MSCHK=7: the wide round (E.wide_round) against the graph verifier, per stream.
    // Streams are slots holding copies of the live sequence at the anchor (their tail pages
    // private), each with its own rows; two rounds, the second at each stream's own accepted
    // count (n_rep, rows replayed). Every row's final residual R and picked token must equal
    // the graph verifier's T8 round on that stream's tokens (rows past the stream's are
    // causal, so the first T match), and its second round at the same n_rep. Then the
    // replay round's time per shape and the first round's for shapes of 16+ rows (graph, median of 5).
    if (Q4_TP == 2 && Q4_PP == 1 && mschk_mode == 7 && E.Y[0].v8_ws && E.Y[1].v8_ws && E.use_batch && pos + QW_G < E.capacity && n > 64) {
        const auto own_tail = [&](int j) {
            for (int lp = pos >> 6; lp <= (pos + QW_G - 1) >> 6 && lp < (int) bs[j].tab.size(); ++lp) {
                const int p = bs[j].tab[lp];
                const int q = seq.page_fresh();
                if (q < 0) return false;
                if (p >= 0) {
                    for (int c = 0; c < QZ_NC; ++c) {
                        E.on(c);
                        for (const auto & bf : seq_bufs[c])
                            QR_CHECK(hipMemcpy(bf.dev + (size_t) q * bf.slice, bf.dev + (size_t) p * bf.slice, bf.slice, hipMemcpyDeviceToDevice));
                    }
                    seq.page_drop(p);
                }
                bs[j].tab[lp] = q;
                for (int c = 0; c < QZ_NC; ++c) E.Y[c].slot_ptab_h[j][lp] = q;
            }
            E.set_slot_table(j);
            return true;
        };
        int r1[Q4_BMAX][Q4_TMAX], r2[Q4_BMAX][Q4_TMAX];
        for (int sI = 0; sI < Q4_BMAX; ++sI)
            for (int k = 0; k < Q4_TMAX; ++k) {
                r1[sI][k] = k == 0 ? anchor : E.toks[n - 1 - k - 5 * sI];
                r2[sI][k] = E.toks[n - 3 - k - 7 * sI];
            }
        struct wshape { const char * name; std::vector<int> T; };
        const wshape shapes[] = {
            {"8x3", {3, 3, 3, 3, 3, 3, 3, 3}}, {"3x8", {8, 8, 8}},
            {"2+8+6+8", {2, 8, 6, 8}}, {"8+8+1", {8, 8, 1}},
            {"2x8", {8, 8}}, {"4x4", {4, 4, 4, 4}}, {"8x2", {2, 2, 2, 2, 2, 2, 2, 2}},
            {"1+3+4+8", {1, 3, 4, 8}}, {"8x1", {1, 1, 1, 1, 1, 1, 1, 1}},
            {"2x1", {1, 1}}, {"4x1", {1, 1, 1, 1}}, {"6x1", {1, 1, 1, 1, 1, 1}},
        };
        const int p1 = E.toks[n - 1], p2 = E.toks[n - 2];
        std::string wl, wt;
        int wbad = 0;
        char b[96];
        for (const wshape & sh : shapes) {
            const int NS = (int) sh.T.size();
            int slots[Q4_BMAX], nrow[Q4_BMAX], nrow2[Q4_BMAX], pos0[Q4_BMAX], pr1[Q4_BMAX], pr2[Q4_BMAX], nrep[Q4_BMAX], acc[Q4_BMAX];
            int tk1[QW_G], tk2[QW_G], best[QW_G];
            sig w1[QW_G], w2[QW_G];
            int R = 0;
            for (int j = 0; j < NS; ++j) {
                slots[j] = j; nrow[j] = sh.T[j];
                // odd streams: all their rows accepted, then one row (n_rep >= its rows)
                acc[j] = (j & 1) ? sh.T[j] - 1 : (3 * j + 1) % sh.T[j];
                nrow2[j] = (j & 1) ? 1 : sh.T[j];
                for (int t = 0; t < sh.T[j]; ++t) tk1[R + t] = r1[j][t];
                R += sh.T[j];
            }
            int R2 = 0;
            for (int j = 0; j < NS; ++j) { for (int t = 0; t < nrow2[j]; ++t) tk2[R2 + t] = r2[j][t]; R2 += nrow2[j]; }
            // Time the full-width first round as well as the replay round. Each timed
            // launch starts from fresh slot state and private KV tail pages.
            for (int j = 0; j < NS; ++j) { pos0[j] = pos; pr1[j] = p1; pr2[j] = p2; nrep[j] = 0; }
            const int warm_reps = R >= 16 ? 5 : 0;
            std::vector<double> first_ms;
            bool ok = true;
            for (int rep = 0; rep <= warm_reps && ok; ++rep) {
                if (rep > 0)
                    for (int j = 0; j < NS; ++j) clear_slot(j);
                restore();
                for (int j = 0; j < NS && ok; ++j) { take_slot(j, pos); ok = own_tail(j); }
                if (!ok) break;
                const auto a0 = std::chrono::steady_clock::now();
                E.wide_round(NS, slots, nrow, tk1, pos0, pr1, pr2, nrep, best);
                if (rep > 0)
                    first_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count());
            }
            if (!ok) {
                for (int j = 0; j < NS; ++j) if (bs[j].on) clear_slot(j);
                ++wbad;
                wl += std::string(" ") + sh.name + ":nopages";
                continue;
            }
            if (!first_ms.empty()) {
                std::sort(first_ms.begin(), first_ms.end());
                snprintf(b, sizeof b, " %s(R%d) %.2f", sh.name, R, first_ms[first_ms.size() / 2]);
                wt += b;
            }
            for (int r = 0; r < R; ++r) w1[r] = {rhash(E.Y[H].w_rows[r].R), 0.f, best[r], true};
            // round 2: each stream at its accepted count
            for (int j = 0; j < NS; ++j) {
                pos0[j] = pos + acc[j] + 1; nrep[j] = acc[j];
                pr1[j] = r1[j][acc[j]]; pr2[j] = acc[j] >= 1 ? r1[j][acc[j] - 1] : p1;
            }
            E.wide_round(NS, slots, nrow2, tk2, pos0, pr1, pr2, nrep, best);
            for (int r = 0; r < R2; ++r) w2[r] = {rhash(E.Y[H].w_rows[r].R), 0.f, best[r], true};
            // its time, the graph's (the rounds above captured it)
            {
                std::vector<double> v;
                for (int rep = 0; rep < 5; ++rep) {
                    const auto a0 = std::chrono::steady_clock::now();
                    E.wide_round(NS, slots, nrow2, tk2, pos0, pr1, pr2, nrep, best);
                    v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count());
                }
                std::sort(v.begin(), v.end());
                snprintf(b, sizeof b, " %s(R%d) %.2f", sh.name, R2, v[2]);
                wt += b;
            }
            for (int j = 0; j < NS; ++j) clear_slot(j);
            batch_resident = false;
            E.batch_bound_S = 0;
            // the references: the graph verifier, stream by stream
            std::string r;
            int rr = 0, rr2 = 0;
            for (int j = 0; j < NS; ++j) {
                restore();
                int bb[Q4_TMAX] = {};
                E.verify(8, r1[j], pos, 0, bb);
                std::string e;
                for (int t = 0; t < sh.T[j]; ++t) {
                    const sig ref{rhash(E.Y[H].rows[t].R), 0.f, bb[t], true};
                    if (ref.h != w1[rr + t].h || ref.tok != w1[rr + t].tok) e += "1." + std::to_string(t) + (ref.h != w1[rr + t].h ? "R" : "") + (ref.tok != w1[rr + t].tok ? "t" : "") + " ";
                }
                for (int t = 0; t <= acc[j]; ++t) E.toks.push_back(r1[j][t]);
                E.verify(8, r2[j], pos + acc[j] + 1, acc[j], bb);
                for (int t = 0; t <= acc[j]; ++t) E.toks.pop_back();
                for (int t = 0; t < nrow2[j]; ++t) {
                    const sig ref{rhash(E.Y[H].rows[t].R), 0.f, bb[t], true};
                    if (ref.h != w2[rr2 + t].h || ref.tok != w2[rr2 + t].tok) e += "2." + std::to_string(t) + (ref.h != w2[rr2 + t].h ? "R" : "") + (ref.tok != w2[rr2 + t].tok ? "t" : "") + " ";
                }
                if (!e.empty()) { ++wbad; r += "s" + std::to_string(j) + "[" + e + "]"; }
                rr += sh.T[j];
                rr2 += nrow2[j];
            }
            wl += std::string(" ") + sh.name + ":" + (r.empty() ? "=" : r);
        }
        qz_stamp(stderr);
        fprintf(stderr, "q4 wide round #%d pos %d: %s%s | ms%s\n", req_id, pos, wbad ? "DIFF" : "ok", wl.c_str(), wt.c_str());
    }

    restore();
    for (int c = 0; c < QZ_NC; ++c) {
        E.on(c);
        QR_CHECK(hipFree(rec[c])); QR_CHECK(hipFree(hr[c]));
        if (mh[c]) QR_CHECK(hipFree(mh[c]));
    }
    E.on(0);

    // the report: row 0 of every shape (batch rows too) against T2's row 0, and rows
    // k >= 1 against the narrowest verify that holds them
    const sig & ref0 = s[1][0].on ? s[1][0] : s[0][0];
    const auto cmp = [](const sig & a, const sig & b) {
        std::string o;
        if (a.h != b.h) o += 'R';
        if (memcmp(&a.v, &b.v, sizeof(float))) o += 'v';
        if (a.tok != b.tok) o += 't';
        return o.empty() ? std::string("=") : o;
    };
    std::string line;
    int bad = 0;
    for (int k = 0; k < NSH; ++k) {
        if (!s[k][0].on) continue;
        line += " "; line += names[k]; line += ":";
        if (k >= QB && k < QM) {   // batch: every row is the anchor
            for (int j = 0; j < k - QB + 2; ++j) {
                const std::string c = cmp(s[k][j], ref0);
                if (c != "=") ++bad;
                line += (j ? "," : "") + c;
            }
        } else {
            const std::string c = cmp(s[k][0], ref0);
            if (c != "=") ++bad;
            line += c;
            for (int r = 1; r < Q4_TMAX && s[k][r].on; ++r) {   // later rows vs the narrowest width with them
                int kr = -1;
                for (int q = 1; q < k; ++q) if (s[q][r].on) { kr = q; break; }
                if (kr < 0) continue;
                const std::string cr = cmp(s[k][r], s[kr][r]);
                if (cr != "=") ++bad;
                line += "/r" + std::to_string(r) + cr;
            }
        }
    }
    qz_stamp(stderr);
    fprintf(stderr, "q4 mschk #%d pos %d%s: %s%s (tok %d, top %.6f)\n", req_id, pos,
            (E.sparse_attention && pos >= QSA_FIRST) ? " sparse" : "", bad ? "DIFF" : "ok",
            line.c_str(), ref0.tok, ref0.v);
    if (!tline.empty()) { qz_stamp(stderr); fprintf(stderr, "q4 mschk #%d pos %d ms:%s\n", req_id, pos, tline.c_str()); }
}
