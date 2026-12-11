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

    ops.enter = [&](q4_bstream & b, int j) {
        (void) j;
        qz_req & r = *b.r;
        batch_cap = b.set;
        qz_stats st = {};
        const int rc = qz_batch_generate(c, r, st);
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
    // drafter ring, one drafter pass for all) and a round with drafts runs wide (16 rows over
    // the streams, shared by acceptance); a round without runs the batch megakernel, whose
    // taps fill the rings too
    static const bool wide_df = qz_env_int("QZ_Q4_WIDE_DF", 1) != 0;
    const bool df_batch = wide_df && engine.df_cache && fast_draft && engine.Y[0].v8_ws && engine.Y[1].v8_ws;
    double df_prop_ms = 0, df_fill_ms = 0;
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
    const auto t_wide = [](int R, int S) { return 12.3 + 0.45 * R + 0.6 + 0.05 * R + 0.1 * S; };
    const auto t_pass = [](int n) { return 1.2 + 0.42 * n; };
    long cost_mega = 0;
    double pick_read_ms = 0, pick_host_ms = 0;   // sampled wide rounds: candidates, host sampling
    long pick_n = 0, pick_chk = 0, pick_bad = 0;
    long smp_try[8] = {}, smp_acc[8] = {};   // sampled drafts: tried / accepted by index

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
        // the rows: each stream's anchor, then its drafts when it drafts this round. The 16
        // rows go: a first draft to every drafting stream, then draft by draft to the stream
        // whose next draft is likeliest accepted (its rate to the power of the draft's
        // index), while that is QZ_Q4_DF_MIN (0.3) or more
        static const float df_min = getenv("QZ_Q4_DF_MIN") ? (float) atof(getenv("QZ_Q4_DF_MIN")) : 0.3f;
        // a sampled stream drafts too (QZ_Q4_WIDE_DFS=0: not), its drafts picked with its keyed
        // noise and kept when they equal its rows' picks, as the solo DFlash2 path keeps them
        static const bool df_smp = qz_env_int("QZ_Q4_WIDE_DFS", 1) != 0;
        int cap[Q4_BMAX];
        float rate[Q4_BMAX], gain[Q4_BMAX];
        for (int j = 0; j < S; ++j) {
            q4_bstream & b = *L[j];
            nrow[j] = 1;
            int T = df_batch && (!b.smp || df_smp) ? Q4_TMAX : 1;
            if (T >= 2) {
                const int rem = b.r->max_new - (int) b.gen.size();
                T = std::min({T, rem, engine.capacity - 1 - b.pos});
                const q4_bslot & m = bs[b.set];
                if (m.dfe != b.pos || m.dfe - m.dfb < 16) T = 1;   // its ring does not hold the rows before it
            }
            cap[j] = std::max(1, T);
            rate[j] = (b.dacc_s + 0.6f * 2.f) / (b.dacc_t + 2.f);   // a prior of 0.6 over two drafts
            gain[j] = rate[j];
        }
        // the most rows a round holds: QZ_Q4_WIDE_R, 16 (two row groups of 8) up to QW_G (24).
        // Rounds of 17 .. 24 rows are bit-exact but cost ~40% more than 16 for ~25% more tokens
        // at 8 streams (the third group: dense kernels 1.5x, MoE down's grid tail), so off.
        static const int wide_r = std::max(Q4_BMAX, std::min(QW_G, getenv("QZ_Q4_WIDE_R") ? atoi(getenv("QZ_Q4_WIDE_R")) : 16));
        int left = wide_r - S;
        for (int j = 0; j < S && left > 0; ++j)   // every drafting stream its first draft first
            if (cap[j] >= 2 && gain[j] >= df_min) { nrow[j] = 2; gain[j] *= rate[j]; --left; }
        for (; left > 0; --left) {
            int bj = -1;
            for (int j = 0; j < S; ++j)
                if (nrow[j] < cap[j] && gain[j] >= df_min && (bj < 0 || gain[j] > gain[bj])) bj = j;
            if (bj < 0) break;
            nrow[bj]++;
            gain[bj] *= rate[bj];
        }
        // with a sampled stream (its drafts accepted less often): the drafts only when the
        // time model gives more tokens a ms with them (QZ_Q4_DF_COST=0: always)
        static const bool df_cost = qz_env_int("QZ_Q4_DF_COST", 1) != 0;
        if (df_cost && any_smp) {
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
        // the drafting streams' proposals, one batched drafter pass (QZ_DF_BCHK=1: each also
        // solo, compared). A sampled stream's draws its uniforms from its RNG, as solo
        df_draft_dist dists[Q4_BMAX];
        int zof[Q4_BMAX];
        {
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
        const bool wide = df_batch ? any_draft : (wide_min > 0 && S >= wide_min && engine.Y[0].v8_ws && engine.Y[1].v8_ws);
        if (wide) {
            engine.wide_round(S, slots, nrow, vtoks, poses, prev1, prev2, nrep, best_toks, df_batch, any_smp);
        } else {
            for (int j = 0; j < S; ++j)
                if (L[j]->pend > 0) { engine.commit_slot(slots[j], L[j]->pos, L[j]->pend); L[j]->pend = 0; }
            engine.batch_step(S, slots, vtoks, poses, prev1, prev2, any_smp ? nullptr : best_toks);
        }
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
                if (L[j]->smp) {   // rejection sampling against the drafter's distribution (as solo)
                    qz_sampler & sp = L[j]->sp;
                    const int n_draft = nrow[j] - 1;
                    int target = 0;
                    std::uniform_real_distribution<double> uniform(0.0, 1.0);
                    std::vector<float> p;
                    int ids[QZ_TOPK];
                    double qv[QZ_TOPK];
                    const df_draft_dist * dist = n_draft > 0 ? &dists[zof[j]] : nullptr;
                    sp.key0 = L[j]->pos + 1;
                    if (sp.keyed)   // each row's keyed pick against its draft
                        for (; m < n_draft; ++m) {
                            const int t = sp.sample_row(m);
                            smp_try[std::min(m, 7)]++;
                            if (t != vtoks[r0[j] + 1 + m]) { target = t; break; }
                            smp_acc[std::min(m, 7)]++;
                        }
                    for (int r = 0; r < n_draft && !sp.keyed; ++r) {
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
                engine.df_cache->fill_streams(lc, engine.Y[c].w_taps, R, S, r0, nacc, fpos, slots, 0);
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
        if (df_props) {
            char d[256];
            snprintf(d, sizeof d, ", drafts %ld in %ld passes (%.2f ms a pass, %.2f accepted), %.2f fill/rnd%s",
                     df_props, df_calls, df_prop_ms / std::max(1L, df_calls), (double) df_acc / df_props, pf_n ? df_fill_ms / pf_n : 0.0,
                     df_chk ? (df_bad ? ", BATCHED PROPOSALS DIFFER" : ", batched proposals = solo") : "");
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
    const auto card_best = [&](int row) {   // best_v[0] of both head cards for a row's args
        float best = -INFINITY;
        for (int lc = 0; lc < 2; ++lc) {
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
    static const bool v4_mega = qz_env_on("QZ_QWEN4_V4_MEGA");
    const int Ts[4] = {2, 3, 4, 8};
    for (int i = 0; i < 4; ++i) {
        const int T = Ts[i];
        if (!E.Y[H].rows[T - 1].R) continue;                       // rows not allocated
        const bool v8 = Q4_PP == 1 && (T == V8_T || (T == 4 && !v4_mega)) && E.Y[0].v8_ws && E.Y[1].v8_ws;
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
            const q4c_mtp_cu cu[2] = {};
            const float * dh[2] = {E.Y[H].h.R, E.Y[H + 1].h.R};
            int dr[2];
            snprintf(b, sizeof b, " D1 %.2f", timed([&] { E.launch_mtp(0, cu, anchor, pos, dh, 1, dr); }));
            tline += b;
            snprintf(b, sizeof b, " D2 %.2f", timed([&] { E.launch_mtp(0, cu, anchor, pos, dh, 2, dr); }));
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
            if (E.use_verify && E.Y[0].v8_ws && E.Y[1].v8_ws)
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
    // QZ_Q4_MSCHK=6: wide dense kernels (Part A: 16/12 rows vs two 8-row launches) and
    // multi-stream GDN (Part B: 8x2, 4x4, 2x8, 1+3+4+8, Round 1 + Round 2 n_rep).
    if (mschk_mode == 6 && E.Y[0].v8_ws && E.Y[1].v8_ws && E.use_batch && pos + 16 < E.capacity) {
        char b[128];
        int best[Q4_TMAX];
        restore();
        E.verify(8, vt, pos, 0, best);
        for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipDeviceSynchronize()); }
        const int n_voc = E.Y[0].h.nvl;
        constexpr int NQ_G = QR_CCHL + QR_HVL * SS;
        constexpr int NQ_A = QR_HQL * 2 * HD;
        const bool sp = E.sparse_attention && pos >= QSA_FIRST;
        int il_gdn = -1, il_attn = -1;
        for (int il = 0; il < NL; ++il) {
            if (E.Y[0].h.L[il].recr && il_gdn < 0) il_gdn = il;
            if (!E.Y[0].h.L[il].recr && il_attn < 0) il_attn = il;
        }
        q4c_args * A8[QZ_NC] = {}, * W16[QZ_NC] = {};
        q4w_ws * ws16[QZ_NC] = {};
        q4w_meta * wm16[QZ_NC] = {};
        int * ob16[QZ_NC] = {};
        std::vector<void *> extra[QZ_NC];
        q4c_args hw[QZ_NC][16];
        for (int c = 0; c < QZ_NC; ++c) {
            E.on(c);
            QR_CHECK(hipMalloc((void **) &A8[c], 8 * sizeof(q4c_args)));
            QR_CHECK(hipMalloc((void **) &W16[c], 16 * sizeof(q4c_args)));
            QR_CHECK(hipMalloc((void **) &ws16[c], sizeof(q4w_ws)));
            QR_CHECK(hipMemset(ws16[c], 0, sizeof(q4w_ws)));
            QR_CHECK(hipMalloc((void **) &wm16[c], sizeof(q4w_meta)));
            QR_CHECK(hipMalloc((void **) &ob16[c], 16 * sizeof(int)));
            for (int t = 0; t < 16; ++t) {
                hw[c][t] = E.Y[c].rows[t & 7];
                if (t < 8) continue;
                auto al_f = [&](float *& f, size_t n) { QR_CHECK(hipMalloc((void **) &f, n * sizeof(float))); extra[c].push_back(f); };
                auto al_i = [&](int8_t *& p, size_t n) { QR_CHECK(hipMalloc((void **) &p, n)); extra[c].push_back(p); };
                auto al_id = [&](int *& p, size_t n) { QR_CHECK(hipMalloc((void **) &p, n * sizeof(int))); extra[c].push_back(p); };
                al_f(hw[c][t].R, HCD); al_f(hw[c][t].inv, HC); al_f(hw[c][t].li, HCR + HC);
                al_f(hw[c][t].inj, HC); al_f(hw[c][t].mixed, D);
                al_f(hw[c][t].y, (size_t) NQ_G + 2 * QR_HVL); al_f(hw[c][t].conv, QR_CCHL);
                al_f(hw[c][t].fo, QR_HVL * SS); al_f(hw[c][t].qg, NQ_A);
                al_f(hw[c][t].kr, HD); al_f(hw[c][t].vr, HD); al_f(hw[c][t].ao, (size_t) QR_HQL * HD);
                al_f(hw[c][t].part, D); al_i(hw[c][t].aq8k, HCD); al_f(hw[c][t].as8k, HCD / 32);
                al_f(hw[c][t].emb, D); al_f(hw[c][t].key, HCD); al_f(hw[c][t].val, D);
                if (E.sparse_attention) al_f(hw[c][t].index_q, NIDX * IDXD);
                if (q4_owns_head(c)) al_f(hw[c][t].logits, E.Y[c].h.nvl);
                al_f(hw[c][t].best_v, E.Y[c].ncu + 1); al_id(hw[c][t].best_i, E.Y[c].ncu + 1);
            }
            QR_CHECK(hipMemcpy(A8[c], hw[c], 8 * sizeof(q4c_args), hipMemcpyHostToDevice));
            QR_CHECK(hipMemcpy(W16[c], hw[c], 16 * sizeof(q4c_args), hipMemcpyHostToDevice));
        }

        // ---- Part A: bit-exactness of all dense groups (16 and 12 rows vs two 8-row launches) ----
        int dbad = 0;
        std::string dline;
        auto add_res = [&](const char * name, int err) {
            dbad += err;
            dline += " "; dline += name; dline += err ? ":DIFF" : ":=";
        };
        auto cmp_dev = [&](const void * p, const void * ref, size_t bytes) -> int {
            std::vector<uint8_t> tmp(bytes);
            QR_CHECK(hipMemcpy(tmp.data(), p, bytes, hipMemcpyDeviceToHost));
            return memcmp(tmp.data(), ref, bytes) != 0 ? 1 : 0;
        };

        // 1. embed (card 0)
        {
            E.on(0);
            int tokA[8], tokB[8];
            for (int t = 0; t < 8; ++t) { tokA[t] = vt[t]; tokB[t] = (vt[t] + 17) % n_voc; }
            std::vector<float> refA(8 * HCD), refB(8 * HCD);
            q4_v8_meta m8{};
            for (int t = 0; t < 8; ++t) m8.batch.tok[t] = tokA[t];
            QR_CHECK(hipMemcpy(&E.Y[0].v8_ws->meta, &m8, sizeof(m8), hipMemcpyHostToDevice));
            hipLaunchKernelGGL(k_v8_embed, dim3(D / 256, 8), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws);
            QR_CHECK(hipDeviceSynchronize());
            for (int t = 0; t < 8; ++t) QR_CHECK(hipMemcpy(refA.data() + t * HCD, hw[0][t].R, HCD * sizeof(float), hipMemcpyDeviceToHost));
            for (int t = 0; t < 8; ++t) m8.batch.tok[t] = tokB[t];
            QR_CHECK(hipMemcpy(&E.Y[0].v8_ws->meta, &m8, sizeof(m8), hipMemcpyHostToDevice));
            hipLaunchKernelGGL(k_v8_embed, dim3(D / 256, 8), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws);
            QR_CHECK(hipDeviceSynchronize());
            for (int t = 0; t < 8; ++t) QR_CHECK(hipMemcpy(refB.data() + t * HCD, hw[0][t].R, HCD * sizeof(float), hipMemcpyDeviceToHost));
            int err = 0;
            for (int nr : {16, 12}) {
                q4w_meta wm{}; wm.R = nr;
                for (int t = 0; t < 16; ++t) wm.tok[t] = t < 8 ? tokA[t] : tokB[t - 8];
                QR_CHECK(hipMemcpy(wm16[0], &wm, sizeof(wm), hipMemcpyHostToDevice));
                hipLaunchKernelGGL(k_w_embed, dim3(D / 256, nr), dim3(256), 0, 0, W16[0], ws16[0], wm16[0]);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < nr; ++t)
                    err += cmp_dev(hw[0][t].R, (t < 8 ? refA.data() : refB.data()) + (t & 7) * HCD, HCD * sizeof(float));
            }
            add_res("embed", err);
        }
        // Keep R from embed A/B loaded in hw[0][0..15].R for mix
        // 2. mix (prequant + hc_di + quant_hcr + hc_up at il_gdn, slot 0)
        std::vector<float> mixA_h(8 * D), mixB_h(8 * D), asA_h(8 * (D / 32)), asB_h(8 * (D / 32));
        std::vector<int8_t> aqA_h(8 * D), aqB_h(8 * D);
        {
            E.on(0);
            const q4c_layer & L = E.Y[0].h.L[il_gdn];
            std::vector<float> rA(8 * HCD), rB(8 * HCD), injA(8 * HC), injB(8 * HC);
            for (int t = 0; t < 8; ++t) {
                QR_CHECK(hipMemcpy(rA.data() + t * HCD, hw[0][t].R, HCD * sizeof(float), hipMemcpyDeviceToHost));
                QR_CHECK(hipMemcpy(rB.data() + t * HCD, hw[0][8 + t].R, HCD * sizeof(float), hipMemcpyDeviceToHost));
            }
            auto run_mix8 = [&](const std::vector<float> & rsrc, std::vector<float> & mout, std::vector<float> & iout,
                                std::vector<int8_t> & aqout, std::vector<float> & asout) {
                for (int t = 0; t < 8; ++t) QR_CHECK(hipMemcpy(hw[0][t].R, rsrc.data() + t * HCD, HCD * sizeof(float), hipMemcpyHostToDevice));
                hipLaunchKernelGGL(k_v8_prequant, dim3(8), dim3(512), 0, 0, A8[0], L.hc_norm[0]);
                hipLaunchKernelGGL((k_v8_hc_di<8>), dim3(120), dim3(512), 0, 0, A8[0], (const char *) L.hc_di[0].v, L.hc_di[0].s, L.hc_di[0].ldv, L.hc_di[0].N);
                hipLaunchKernelGGL((k_v8_quant_hcr<8>), dim3(1), dim3(8 * 64), 0, 0, A8[0], E.Y[0].v8_ws, 1);
                hipLaunchKernelGGL((k_v8_hc_up<8>), dim3(D / 32), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws, L.hc_norm[0],
                                   (const char *) L.hc_up[0].v, L.hc_up[0].s, L.hc_up[0].ldv, -1);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < 8; ++t) {
                    QR_CHECK(hipMemcpy(mout.data() + t * D, hw[0][t].mixed, D * sizeof(float), hipMemcpyDeviceToHost));
                    QR_CHECK(hipMemcpy(iout.data() + t * HC, hw[0][t].inj, HC * sizeof(float), hipMemcpyDeviceToHost));
                }
                QR_CHECK(hipMemcpy(aqout.data(), E.Y[0].v8_ws->aq, 8 * D, hipMemcpyDeviceToHost));
                QR_CHECK(hipMemcpy(asout.data(), E.Y[0].v8_ws->as, 8 * (D / 32) * sizeof(float), hipMemcpyDeviceToHost));
            };
            run_mix8(rA, mixA_h, injA, aqA_h, asA_h);
            run_mix8(rB, mixB_h, injB, aqB_h, asB_h);
            int err = 0;
            for (int nr : {16, 12}) {
                for (int t = 0; t < 8; ++t) {
                    QR_CHECK(hipMemcpy(hw[0][t].R, rA.data() + t * HCD, HCD * sizeof(float), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(hw[0][8 + t].R, rB.data() + t * HCD, HCD * sizeof(float), hipMemcpyHostToDevice));
                }
                hipLaunchKernelGGL(k_v8_prequant, dim3(nr), dim3(512), 0, 0, W16[0], L.hc_norm[0]);
                hipLaunchKernelGGL((k_w_hc_di<2>), dim3(120), dim3(512), 0, 0, W16[0], (const char *) L.hc_di[0].v, L.hc_di[0].s, L.hc_di[0].ldv, L.hc_di[0].N, nr);
                hipLaunchKernelGGL(k_w_quant_hcr, dim3(2), dim3(512), 0, 0, W16[0], ws16[0], 1, nr);
                hipLaunchKernelGGL((k_w_hc_up<2>), dim3(2 * (D / 32)), dim3(256), 0, 0, W16[0], ws16[0], L.hc_norm[0],
                                   (const char *) L.hc_up[0].v, L.hc_up[0].s, L.hc_up[0].ldv, -1, nr);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < nr; ++t) {
                    err += cmp_dev(hw[0][t].mixed, (t < 8 ? mixA_h.data() : mixB_h.data()) + (t & 7) * D, D * sizeof(float));
                    err += cmp_dev(hw[0][t].inj, (t < 8 ? injA.data() : injB.data()) + (t & 7) * HC, HC * sizeof(float));
                    err += cmp_dev(ws16[0]->aq + t * D, (t < 8 ? aqA_h.data() : aqB_h.data()) + (t & 7) * D, D);
                    err += cmp_dev(ws16[0]->as + t * (D / 32), (t < 8 ? asA_h.data() : asB_h.data()) + (t & 7) * (D / 32), (D / 32) * sizeof(float));
                }
            }
            add_res("mix", err);
        }
        // 3. gdn_proj (qkvz + ba + ssm_out at il_gdn)
        {
            E.on(0);
            const q4c_layer & L = E.Y[0].h.L[il_gdn];
            std::vector<float> yA(8 * (NQ_G + 2 * QR_HVL)), yB(8 * (NQ_G + 2 * QR_HVL)), pA(8 * D), pB(8 * D);
            auto run_gp8 = [&](const std::vector<int8_t> & aq, const std::vector<float> & as, std::vector<float> & yo, std::vector<float> & po) {
                QR_CHECK(hipMemcpy(E.Y[0].v8_ws->aq, aq.data(), 8 * D, hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(E.Y[0].v8_ws->as, as.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                hipLaunchKernelGGL((k_v8_gemv_2k<8, 0>), dim3(120), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, (const char *) L.qkvz.v, L.qkvz.s, NQ_G);
                hipLaunchKernelGGL((k_v8_ba<8>), dim3((2 * QR_HVL + 3) / 4), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws, il_gdn);
                hipLaunchKernelGGL((k_v8_gemv_2k<8, 1>), dim3(120), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, (const char *) L.ssm_out.v, L.ssm_out.s, D);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < 8; ++t) {
                    QR_CHECK(hipMemcpy(yo.data() + t * (NQ_G + 2 * QR_HVL), hw[0][t].y, (NQ_G + 2 * QR_HVL) * sizeof(float), hipMemcpyDeviceToHost));
                    QR_CHECK(hipMemcpy(po.data() + t * D, hw[0][t].part, D * sizeof(float), hipMemcpyDeviceToHost));
                }
            };
            run_gp8(aqA_h, asA_h, yA, pA);
            run_gp8(aqB_h, asB_h, yB, pB);
            int err = 0;
            for (int nr : {16, 12}) {
                QR_CHECK(hipMemcpy(ws16[0]->aq, aqA_h.data(), 8 * D, hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(ws16[0]->aq + 8 * D, aqB_h.data(), 8 * D, hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(ws16[0]->as, asA_h.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(ws16[0]->as + 8 * (D / 32), asB_h.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                hipLaunchKernelGGL((k_w_gemv_2k<0>), dim3(120), dim3(512), 0, 0, W16[0], ws16[0], (const char *) L.qkvz.v, L.qkvz.s, NQ_G, nr);
                hipLaunchKernelGGL((k_w_ba<2>), dim3(2 * ((2 * QR_HVL + 3) / 4)), dim3(256), 0, 0, W16[0], ws16[0], il_gdn, nr);
                hipLaunchKernelGGL((k_w_gemv_2k<1>), dim3(120), dim3(512), 0, 0, W16[0], ws16[0], (const char *) L.ssm_out.v, L.ssm_out.s, D, nr);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < nr; ++t) {
                    err += cmp_dev(hw[0][t].y, (t < 8 ? yA.data() : yB.data()) + (t & 7) * (NQ_G + 2 * QR_HVL), (NQ_G + 2 * QR_HVL) * sizeof(float));
                    err += cmp_dev(hw[0][t].part, (t < 8 ? pA.data() : pB.data()) + (t & 7) * D, D * sizeof(float));
                }
            }
            add_res("gdn_proj", err);
        }
        // 4. attn_proj (wq + wkv_idx + quant_d<2> + wo at il_attn)
        {
            E.on(0);
            const q4c_layer & L = E.Y[0].h.L[il_attn];
            const int idx_rows = L.index.raw ? (sp ? (NIDX + 1) * IDXD : IDXD) : 0;
            const int wkv_rows = 2 * HD + idx_rows;
            std::vector<float> qgA(8 * NQ_A), qgB(8 * NQ_A), krA(8 * HD), krB(8 * HD), vrA(8 * HD), vrB(8 * HD), pA(8 * D), pB(8 * D);
            std::vector<float> iqA(8 * NIDX * IDXD), iqB(8 * NIDX * IDXD);
            auto run_ap8 = [&](const std::vector<int8_t> & aq, const std::vector<float> & as, const std::vector<float> & mx,
                               int p0, std::vector<float> & qgo, std::vector<float> & kro, std::vector<float> & vro,
                               std::vector<float> & iqo, std::vector<float> & po) {
                q4_v8_meta m8{}; m8.pos0 = p0;
                QR_CHECK(hipMemcpy(&E.Y[0].v8_ws->meta, &m8, sizeof(m8), hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(E.Y[0].v8_ws->aq, aq.data(), 8 * D, hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(E.Y[0].v8_ws->as, as.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                for (int t = 0; t < 8; ++t) {
                    QR_CHECK(hipMemcpy(hw[0][t].mixed, mx.data() + t * D, D * sizeof(float), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(hw[0][t].ao, mx.data() + t * D, D * sizeof(float), hipMemcpyHostToDevice));
                }
                hipLaunchKernelGGL((k_v8_gemv_2k<8, 2>), dim3(120), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, (const char *) L.wq.v, L.wq.s, NQ_A);
                if (sp) hipLaunchKernelGGL((k_v8_wkv_idx<8, true>), dim3((wkv_rows + 3) / 4), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws, il_attn);
                else    hipLaunchKernelGGL((k_v8_wkv_idx<8, false>), dim3((wkv_rows + 3) / 4), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws, il_attn);
                hipLaunchKernelGGL((k_v8_quant_d<2>), dim3(8), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, -1);
                hipLaunchKernelGGL((k_v8_gemv_2k<8, 1>), dim3(120), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, (const char *) L.wo.v, L.wo.s, D);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < 8; ++t) {
                    QR_CHECK(hipMemcpy(qgo.data() + t * NQ_A, hw[0][t].qg, NQ_A * sizeof(float), hipMemcpyDeviceToHost));
                    QR_CHECK(hipMemcpy(kro.data() + t * HD, hw[0][t].kr, HD * sizeof(float), hipMemcpyDeviceToHost));
                    QR_CHECK(hipMemcpy(vro.data() + t * HD, hw[0][t].vr, HD * sizeof(float), hipMemcpyDeviceToHost));
                    if (sp && L.index.raw) QR_CHECK(hipMemcpy(iqo.data() + t * NIDX * IDXD, hw[0][t].index_q, NIDX * IDXD * sizeof(float), hipMemcpyDeviceToHost));
                    QR_CHECK(hipMemcpy(po.data() + t * D, hw[0][t].part, D * sizeof(float), hipMemcpyDeviceToHost));
                }
            };
            run_ap8(aqA_h, asA_h, mixA_h, pos, qgA, krA, vrA, iqA, pA);
            run_ap8(aqB_h, asB_h, mixB_h, pos + 8, qgB, krB, vrB, iqB, pB);
            int err = 0;
            for (int nr : {16, 12}) {
                q4w_meta wm{}; wm.R = nr;
                for (int t = 0; t < 16; ++t) wm.pos[t] = pos + t;
                QR_CHECK(hipMemcpy(wm16[0], &wm, sizeof(wm), hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(ws16[0]->aq, aqA_h.data(), 8 * D, hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(ws16[0]->aq + 8 * D, aqB_h.data(), 8 * D, hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(ws16[0]->as, asA_h.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                QR_CHECK(hipMemcpy(ws16[0]->as + 8 * (D / 32), asB_h.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                for (int t = 0; t < 16; ++t) {
                    const float * src = (t < 8 ? mixA_h.data() : mixB_h.data()) + (t & 7) * D;
                    QR_CHECK(hipMemcpy(hw[0][t].mixed, src, D * sizeof(float), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(hw[0][t].ao, src, D * sizeof(float), hipMemcpyHostToDevice));
                }
                hipLaunchKernelGGL((k_w_gemv_2k<2>), dim3(120), dim3(512), 0, 0, W16[0], ws16[0], (const char *) L.wq.v, L.wq.s, NQ_A, nr);
                if (sp) hipLaunchKernelGGL((k_w_wkv_idx<true>), dim3((wkv_rows + 7) / 8), dim3(512), 0, 0, W16[0], ws16[0], wm16[0], il_attn, nr);
                else    hipLaunchKernelGGL((k_w_wkv_idx<false>), dim3((wkv_rows + 7) / 8), dim3(512), 0, 0, W16[0], ws16[0], wm16[0], il_attn, nr);
                hipLaunchKernelGGL((k_v8_quant_d<2, q4w_ws>), dim3(nr), dim3(512), 0, 0, W16[0], ws16[0], -1);
                hipLaunchKernelGGL((k_w_gemv_2k<1>), dim3(120), dim3(512), 0, 0, W16[0], ws16[0], (const char *) L.wo.v, L.wo.s, D, nr);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < nr; ++t) {
                    err += cmp_dev(hw[0][t].qg, (t < 8 ? qgA.data() : qgB.data()) + (t & 7) * NQ_A, NQ_A * sizeof(float));
                    err += cmp_dev(hw[0][t].kr, (t < 8 ? krA.data() : krB.data()) + (t & 7) * HD, HD * sizeof(float));
                    err += cmp_dev(hw[0][t].vr, (t < 8 ? vrA.data() : vrB.data()) + (t & 7) * HD, HD * sizeof(float));
                    if (sp && L.index.raw) err += cmp_dev(hw[0][t].index_q, (t < 8 ? iqA.data() : iqB.data()) + (t & 7) * NIDX * IDXD, NIDX * IDXD * sizeof(float));
                    err += cmp_dev(hw[0][t].part, (t < 8 ? pA.data() : pB.data()) + (t & 7) * D, D * sizeof(float));
                }
            }
            add_res("attn_proj", err);
        }
        // 5. exch (both cards, TP2 P2P exchange + residual + prequant)
        {
            const float * nw0 = E.Y[0].h.L[0].hc_norm[1];
            std::vector<float> rA[QZ_NC], rB[QZ_NC], pA[QZ_NC], pB[QZ_NC], iA[QZ_NC], iB[QZ_NC];
            std::vector<float> outRA[QZ_NC], outRB[QZ_NC];
            for (int c = 0; c < QZ_NC; ++c) {
                E.on(c);
                rA[c].resize(8 * HCD); rB[c].resize(8 * HCD); pA[c].resize(8 * D); pB[c].resize(8 * D);
                iA[c].resize(8 * HC); iB[c].resize(8 * HC); outRA[c].resize(8 * HCD); outRB[c].resize(8 * HCD);
                for (int t = 0; t < 8; ++t) {
                    QR_CHECK(hipMemcpy(rA[c].data() + t * HCD, hw[c][t].R, HCD * sizeof(float), hipMemcpyDeviceToHost));
                    QR_CHECK(hipMemcpy(pA[c].data() + t * D, hw[c][t].part, D * sizeof(float), hipMemcpyDeviceToHost));
                    QR_CHECK(hipMemcpy(iA[c].data() + t * HC, hw[c][t].inj, HC * sizeof(float), hipMemcpyDeviceToHost));
                }
                for (size_t i = 0; i < rA[c].size(); ++i) rB[c][i] = -0.5f * rA[c][i];
                for (size_t i = 0; i < pA[c].size(); ++i) pB[c][i] = -0.75f * pA[c][i];
                for (size_t i = 0; i < iA[c].size(); ++i) iB[c][i] = -iA[c][i];
            }
            auto sync_xseq = [&](unsigned int & xs_cur) {
                E.on(0);
                QR_CHECK(hipMemcpy(&xs_cur, E.Y[0].h.xseq, sizeof(unsigned int), hipMemcpyDeviceToHost));
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    QR_CHECK(hipMemcpy(&E.Y[c].v8_ws->xseq0, &xs_cur, sizeof(unsigned int), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(&ws16[c]->xseq0, &xs_cur, sizeof(unsigned int), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemset(E.Y[c].v8_ws->px_done, 0, sizeof(E.Y[c].v8_ws->px_done)));
                    QR_CHECK(hipMemset(ws16[c]->px_done, 0, sizeof(ws16[c]->px_done)));
                }
            };
            auto adv_xseq = [&](unsigned int xs_new) {
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    QR_CHECK(hipMemcpy(E.Y[c].h.xseq, &xs_new, sizeof(unsigned int), hipMemcpyHostToDevice));
                }
            };
            unsigned int xs_cur = 0;
            auto run_exch8 = [&](std::vector<float> (&ri)[QZ_NC], std::vector<float> (&pi)[QZ_NC],
                                 std::vector<float> (&ii)[QZ_NC], std::vector<float> (&ro)[QZ_NC]) {
                sync_xseq(xs_cur);
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    for (int t = 0; t < 8; ++t) {
                        QR_CHECK(hipMemcpy(hw[c][t].R, ri[c].data() + t * HCD, HCD * sizeof(float), hipMemcpyHostToDevice));
                        QR_CHECK(hipMemcpy(hw[c][t].part, pi[c].data() + t * D, D * sizeof(float), hipMemcpyHostToDevice));
                        QR_CHECK(hipMemcpy(hw[c][t].inj, ii[c].data() + t * HC, HC * sizeof(float), hipMemcpyHostToDevice));
                    }
                }
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    hipLaunchKernelGGL((k_v8_exch_sum<8>), dim3(8 * HC), dim3(512), 0, E.Y[c].v8_st, A8[c], E.Y[c].v8_ws, E.Y[c].h.L[0].hc_norm[1], 0);
                }
                for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipStreamSynchronize(E.Y[c].v8_st)); }
                adv_xseq(xs_cur + 1);
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    for (int t = 0; t < 8; ++t) QR_CHECK(hipMemcpy(ro[c].data() + t * HCD, hw[c][t].R, HCD * sizeof(float), hipMemcpyDeviceToHost));
                }
            };
            run_exch8(rA, pA, iA, outRA);
            run_exch8(rB, pB, iB, outRB);
            int err = 0;
            for (int nr : {16, 12}) {
                sync_xseq(xs_cur);
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    for (int t = 0; t < 16; ++t) {
                        const int k = t & 7;
                        QR_CHECK(hipMemcpy(hw[c][t].R, (t < 8 ? rA[c].data() : rB[c].data()) + k * HCD, HCD * sizeof(float), hipMemcpyHostToDevice));
                        QR_CHECK(hipMemcpy(hw[c][t].part, (t < 8 ? pA[c].data() : pB[c].data()) + k * D, D * sizeof(float), hipMemcpyHostToDevice));
                        QR_CHECK(hipMemcpy(hw[c][t].inj, (t < 8 ? iA[c].data() : iB[c].data()) + k * HC, HC * sizeof(float), hipMemcpyHostToDevice));
                    }
                }
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    hipLaunchKernelGGL(k_w_exch_sum, dim3(nr * HC), dim3(512), 0, E.Y[c].v8_st, W16[c], ws16[c], E.Y[c].h.L[0].hc_norm[1], 0, nr);
                }
                for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipStreamSynchronize(E.Y[c].v8_st)); }
                adv_xseq(xs_cur + 1);
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    for (int t = 0; t < nr; ++t)
                        err += cmp_dev(hw[c][t].R, (t < 8 ? outRA[c].data() : outRB[c].data()) + (t & 7) * HCD, HCD * sizeof(float));
                }
            }
            (void) nw0;
            add_res("exch", err);
        }
        // 6. ple (at PLE_LAYER, multi-stream 2 slots of 8 rows vs two solo 8-row launches)
        {
            E.on(0);
            const auto & A0 = E.Y[0].h;
            q4c_rows rowsA[8], rowsB[8];
            for (int t = 0; t < 8; ++t) {
                q40_ple_rows(vt[t], t ? vt[t - 1] : 0, t > 1 ? vt[t - 2] : 0, E.hp, rowsA[t].r);
                const int tb = (vt[t] + 17) % n_voc;
                q40_ple_rows(tb, t ? ((vt[t - 1] + 17) % n_voc) : 0, 0, E.hp, rowsB[t].r);
            }
            std::vector<float> rA(8 * HCD), rB(8 * HCD), outRA(8 * HCD), outRB(8 * HCD);
            for (int t = 0; t < 8; ++t) QR_CHECK(hipMemcpy(rA.data() + t * HCD, hw[0][t].R, HCD * sizeof(float), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < rA.size(); ++i) rB[i] = -0.5f * rA[i];
            auto run_ple8 = [&](const q4c_rows * rws, const std::vector<float> & rsrc, std::vector<float> & rout) {
                QR_CHECK(hipMemcpy(E.C[0].recurrent, rec[0], QR_RECURRENT * sizeof(float), hipMemcpyDeviceToDevice));
                q4_v8_meta m8{}; m8.pos0 = pos; m8.n_rep = 0;
                for (int t = 0; t < 8; ++t) {
                    m8.batch.rows[t] = rws[t];
                    QR_CHECK(hipMemcpy(hw[0][t].R, rsrc.data() + t * HCD, HCD * sizeof(float), hipMemcpyHostToDevice));
                }
                QR_CHECK(hipMemcpy(&E.Y[0].v8_ws->meta, &m8, sizeof(m8), hipMemcpyHostToDevice));
                hipLaunchKernelGGL(k_v8_ple_commit, dim3(HCD / 256), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws);
                hipLaunchKernelGGL(k_v8_ple_gather, dim3(8 * PLE_HEADS), dim3(PLE_DIM), 0, 0, A8[0], E.Y[0].v8_ws);
                hipLaunchKernelGGL((k_v8_quant_d<1>), dim3(8), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, -1);
                hipLaunchKernelGGL((k_v8_gemv_2k<8, 3>), dim3(120), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, (const char *) A0.ple_key.v, A0.ple_key.s, HCD);
                hipLaunchKernelGGL((k_v8_gemv_2k<8, 4>), dim3(120), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, (const char *) A0.ple_value.v, A0.ple_value.s, D);
                hipLaunchKernelGGL(k_v8_ple_gate, dim3(8), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws);
                hipLaunchKernelGGL((k_v8_ple_conv<8>), dim3(HCD / 256), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < 8; ++t) QR_CHECK(hipMemcpy(rout.data() + t * HCD, hw[0][t].R, HCD * sizeof(float), hipMemcpyDeviceToHost));
            };
            run_ple8(rowsA, rA, outRA);
            run_ple8(rowsB, rB, outRB);
            int err = 0;
            for (int nr : {16, 12}) {
                for (int sl = 0; sl < 2; ++sl)
                    QR_CHECK(hipMemcpy(E.Y[0].slot_recr[sl], rec[0], QR_RECURRENT * sizeof(float), hipMemcpyDeviceToDevice));
                q4c_args hwp[16];
                for (int t = 0; t < 16; ++t) { hwp[t] = hw[0][t]; E.bind_slot_recr(0, t < 8 ? 0 : 1, hwp[t]); }
                QR_CHECK(hipMemcpy(W16[0], hwp, 16 * sizeof(q4c_args), hipMemcpyHostToDevice));
                q4w_meta wm{}; wm.R = nr; wm.NS = 2; wm.sb[0] = 0; wm.sb[1] = 8; wm.sb[2] = nr;
                wm.n_rep[0] = 0; wm.n_rep[1] = 0;
                for (int t = 0; t < nr; ++t) {
                    wm.pos[t] = pos + (t & 7);
                    wm.rows[t] = t < 8 ? rowsA[t] : rowsB[t - 8];
                    QR_CHECK(hipMemcpy(hw[0][t].R, (t < 8 ? rA.data() : rB.data()) + (t & 7) * HCD, HCD * sizeof(float), hipMemcpyHostToDevice));
                }
                QR_CHECK(hipMemcpy(wm16[0], &wm, sizeof(wm), hipMemcpyHostToDevice));
                hipLaunchKernelGGL(k_w_ple_commit, dim3(HCD / 256, 2), dim3(256), 0, 0, W16[0], wm16[0]);
                hipLaunchKernelGGL(k_w_ple_gather, dim3(nr * PLE_HEADS), dim3(PLE_DIM), 0, 0, W16[0], wm16[0]);
                hipLaunchKernelGGL((k_v8_quant_d<1, q4w_ws>), dim3(nr), dim3(512), 0, 0, W16[0], ws16[0], -1);
                hipLaunchKernelGGL((k_w_gemv_2k<3>), dim3(120), dim3(512), 0, 0, W16[0], ws16[0], (const char *) A0.ple_key.v, A0.ple_key.s, HCD, nr);
                hipLaunchKernelGGL((k_w_gemv_2k<4>), dim3(120), dim3(512), 0, 0, W16[0], ws16[0], (const char *) A0.ple_value.v, A0.ple_value.s, D, nr);
                hipLaunchKernelGGL(k_w_ple_gate, dim3(nr), dim3(512), 0, 0, W16[0], ws16[0]);
                hipLaunchKernelGGL(k_w_ple_conv, dim3(HCD / 256, 2), dim3(256), 0, 0, W16[0], ws16[0], wm16[0]);
                QR_CHECK(hipDeviceSynchronize());
                for (int t = 0; t < nr; ++t)
                    err += cmp_dev(hw[0][t].R, (t < 8 ? outRA.data() : outRB.data()) + (t & 7) * HCD, HCD * sizeof(float));
            }
            // Restore W16[0] to live args
            QR_CHECK(hipMemcpy(W16[0], hw[0], 16 * sizeof(q4c_args), hipMemcpyHostToDevice));
            add_res("ple", err);
        }
        // 7. head (vocab + argmax on BOTH cards)
        {
            int bestA[8] = {}, bestB[8] = {}, bestW[16] = {};
            auto run_head8 = [&](const std::vector<int8_t> & aq, const std::vector<float> & as, int * bout) {
                unsigned int xs_cur = 0;
                E.on(0); QR_CHECK(hipMemcpy(&xs_cur, E.Y[0].h.xseq, sizeof(unsigned int), hipMemcpyDeviceToHost));
                const unsigned int xs0 = xs_cur - (unsigned int) (2 * NL);
                q4_v8_meta m8{}; m8.write_best = 1;
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    QR_CHECK(hipMemcpy(&E.Y[c].v8_ws->xseq0, &xs0, sizeof(unsigned int), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(&E.Y[c].v8_ws->meta, &m8, sizeof(m8), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(E.Y[c].v8_ws->aq, aq.data(), 8 * D, hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(E.Y[c].v8_ws->as, as.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                }
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    hipLaunchKernelGGL((k_v8_vocab<8>), dim3(V8_VOCAB_BLOCKS), dim3(512), 0, E.Y[c].v8_st, A8[c], E.Y[c].v8_ws);
                    hipLaunchKernelGGL((k_v8_argmax<8>), dim3(1), dim3(8 * 64), 0, E.Y[c].v8_st, A8[c], E.Y[c].v8_ws, E.Y[c].out_drafts);
                }
                for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipStreamSynchronize(E.Y[c].v8_st)); }
                E.on(0); QR_CHECK(hipMemcpy(bout, E.Y[0].out_drafts, 8 * sizeof(int), hipMemcpyDeviceToHost));
            };
            run_head8(aqA_h, asA_h, bestA);
            run_head8(aqB_h, asB_h, bestB);
            int err = 0;
            for (int nr : {16, 12}) {
                unsigned int xs_cur = 0;
                E.on(0); QR_CHECK(hipMemcpy(&xs_cur, E.Y[0].h.xseq, sizeof(unsigned int), hipMemcpyDeviceToHost));
                const unsigned int xs0 = xs_cur - (unsigned int) (2 * NL);
                q4w_meta wm{}; wm.R = nr; wm.write_best = 1;
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    QR_CHECK(hipMemcpy(&ws16[c]->xseq0, &xs0, sizeof(unsigned int), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(wm16[c], &wm, sizeof(wm), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(ws16[c]->aq, aqA_h.data(), 8 * D, hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(ws16[c]->aq + 8 * D, aqB_h.data(), 8 * D, hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(ws16[c]->as, asA_h.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(ws16[c]->as + 8 * (D / 32), asB_h.data(), 8 * (D / 32) * sizeof(float), hipMemcpyHostToDevice));
                }
                for (int c = 0; c < QZ_NC; ++c) {
                    E.on(c);
                    hipLaunchKernelGGL(k_w_vocab, dim3(60), dim3(1024), 0, E.Y[c].v8_st, W16[c], ws16[c], wm16[c], nr);
                    hipLaunchKernelGGL(k_w_argmax, dim3(1), dim3(1024), 0, E.Y[c].v8_st, W16[c], ws16[c], wm16[c], ob16[c], nr, 60);
                }
                for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipStreamSynchronize(E.Y[c].v8_st)); }
                E.on(0); QR_CHECK(hipMemcpy(bestW, ob16[0], nr * sizeof(int), hipMemcpyDeviceToHost));
                for (int t = 0; t < nr; ++t)
                    if (bestW[t] != (t < 8 ? bestA[t] : bestB[t - 8])) ++err;
            }
            add_res("head", err);
        }

        // ---- Part A timing (card 0, full 40-layer round counts, 8 rows vs 16 rows) ----
        std::string dtline;
        double dense_tot[2] = {};
        {
            const char * gn[7] = {"embed", "ple", "mix", "gdn_proj", "attn_proj", "exch", "head"};
            const auto & Ah = E.Y[0].h;
            for (int vi = 0; vi < 2; ++vi) {
                const int VTr = vi == 0 ? 8 : 16;
                double tg[7] = {};
                for (int rep = 0; rep < 3; ++rep) {
                    auto time_one = [&](int gi, auto fn) {
                        E.on(0);
                        hipEvent_t e0, e1; (void) hipEventCreate(&e0); (void) hipEventCreate(&e1);
                        (void) hipEventRecord(e0, E.Y[0].v8_st);
                        fn();
                        E.on(0);
                        (void) hipEventRecord(e1, E.Y[0].v8_st);
                        for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipStreamSynchronize(E.Y[c].v8_st)); }
                        float ms = 0; (void) hipEventElapsedTime(&ms, e0, e1);
                        (void) hipEventDestroy(e0); (void) hipEventDestroy(e1);
                        if (rep > 0) tg[gi] += ms / 2.0;
                    };
                    // embed (1x)
                    time_one(0, [&]() {
                        E.on(0);
                        if (VTr == 8) hipLaunchKernelGGL(k_v8_embed, dim3(D / 256, 8), dim3(256), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws);
                        else          hipLaunchKernelGGL(k_w_embed, dim3(D / 256, 16), dim3(256), 0, E.Y[0].v8_st, W16[0], ws16[0], wm16[0]);
                    });
                    // ple (1x)
                    time_one(1, [&]() {
                        E.on(0);
                        if (VTr == 8) {
                            hipLaunchKernelGGL(k_v8_ple_commit, dim3(HCD / 256), dim3(256), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws);
                            hipLaunchKernelGGL(k_v8_ple_gather, dim3(8 * PLE_HEADS), dim3(PLE_DIM), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws);
                            hipLaunchKernelGGL((k_v8_quant_d<1>), dim3(8), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, -1);
                            hipLaunchKernelGGL((k_v8_gemv_2k<8, 3>), dim3(120), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, (const char *) Ah.ple_key.v, Ah.ple_key.s, HCD);
                            hipLaunchKernelGGL((k_v8_gemv_2k<8, 4>), dim3(120), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, (const char *) Ah.ple_value.v, Ah.ple_value.s, D);
                            hipLaunchKernelGGL(k_v8_ple_gate, dim3(8), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws);
                            hipLaunchKernelGGL((k_v8_ple_conv<8>), dim3(HCD / 256), dim3(256), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws);
                        } else {
                            hipLaunchKernelGGL(k_w_ple_commit, dim3(HCD / 256, 2), dim3(256), 0, E.Y[0].v8_st, W16[0], wm16[0]);
                            hipLaunchKernelGGL(k_w_ple_gather, dim3(16 * PLE_HEADS), dim3(PLE_DIM), 0, E.Y[0].v8_st, W16[0], wm16[0]);
                            hipLaunchKernelGGL((k_v8_quant_d<1, q4w_ws>), dim3(16), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], -1);
                            hipLaunchKernelGGL((k_w_gemv_2k<3>), dim3(120), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], (const char *) Ah.ple_key.v, Ah.ple_key.s, HCD, 16);
                            hipLaunchKernelGGL((k_w_gemv_2k<4>), dim3(120), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], (const char *) Ah.ple_value.v, Ah.ple_value.s, D, 16);
                            hipLaunchKernelGGL(k_w_ple_gate, dim3(16), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0]);
                            hipLaunchKernelGGL(k_w_ple_conv, dim3(HCD / 256, 2), dim3(256), 0, E.Y[0].v8_st, W16[0], ws16[0], wm16[0]);
                        }
                    });
                    // mix (81x)
                    time_one(2, [&]() {
                        E.on(0);
                        for (int sub_i = 0; sub_i <= 2 * NL; ++sub_i) {
                            const bool is_head = (sub_i == 2 * NL);
                            const int il = sub_i >> 1, sl = sub_i & 1;
                            const q4c_layer & L = Ah.L[is_head ? 0 : il];
                            const float * nw = is_head ? Ah.head_norm : L.hc_norm[sl];
                            const qw & di = is_head ? Ah.head_down : L.hc_di[sl];
                            const qw & up = is_head ? Ah.head_up   : L.hc_up[sl];
                            const bool pre_q = sub_i > 0 && sub_i != 2 * PLE_LAYER;
                            if (VTr == 8) {
                                if (!pre_q) hipLaunchKernelGGL(k_v8_prequant, dim3(8), dim3(512), 0, E.Y[0].v8_st, A8[0], nw);
                                hipLaunchKernelGGL((k_v8_hc_di<8>), dim3(120), dim3(512), 0, E.Y[0].v8_st, A8[0], (const char *) di.v, di.s, di.ldv, di.N);
                                hipLaunchKernelGGL((k_v8_quant_hcr<8>), dim3(1), dim3(8 * 64), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, !is_head ? 1 : 0);
                                hipLaunchKernelGGL((k_v8_hc_up<8>), dim3(D / 32), dim3(256), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, nw, (const char *) up.v, up.s, up.ldv, -1);
                            } else {
                                if (!pre_q) hipLaunchKernelGGL(k_v8_prequant, dim3(16), dim3(512), 0, E.Y[0].v8_st, W16[0], nw);
                                hipLaunchKernelGGL((k_w_hc_di<2>), dim3(120), dim3(512), 0, E.Y[0].v8_st, W16[0], (const char *) di.v, di.s, di.ldv, di.N, 16);
                                hipLaunchKernelGGL(k_w_quant_hcr, dim3(2), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], !is_head ? 1 : 0, 16);
                                hipLaunchKernelGGL((k_w_hc_up<2>), dim3(2 * (D / 32)), dim3(256), 0, E.Y[0].v8_st, W16[0], ws16[0], nw, (const char *) up.v, up.s, up.ldv, -1, 16);
                            }
                        }
                    });
                    // gdn_proj (30 GDN layers)
                    time_one(3, [&]() {
                        E.on(0);
                        for (int il = 0; il < NL; ++il) {
                            const q4c_layer & L = Ah.L[il];
                            if (!L.recr) continue;
                            if (VTr == 8) {
                                hipLaunchKernelGGL((k_v8_gemv_2k<8, 0>), dim3(120), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, (const char *) L.qkvz.v, L.qkvz.s, NQ_G);
                                hipLaunchKernelGGL((k_v8_ba<8>), dim3((2 * QR_HVL + 3) / 4), dim3(256), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, il);
                                hipLaunchKernelGGL((k_v8_gemv_2k<8, 1>), dim3(120), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, (const char *) L.ssm_out.v, L.ssm_out.s, D);
                            } else {
                                hipLaunchKernelGGL((k_w_gemv_2k<0>), dim3(120), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], (const char *) L.qkvz.v, L.qkvz.s, NQ_G, 16);
                                hipLaunchKernelGGL((k_w_ba<2>), dim3(2 * ((2 * QR_HVL + 3) / 4)), dim3(256), 0, E.Y[0].v8_st, W16[0], ws16[0], il, 16);
                                hipLaunchKernelGGL((k_w_gemv_2k<1>), dim3(120), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], (const char *) L.ssm_out.v, L.ssm_out.s, D, 16);
                            }
                        }
                    });
                    // attn_proj (10 attention layers)
                    time_one(4, [&]() {
                        E.on(0);
                        for (int il = 0; il < NL; ++il) {
                            const q4c_layer & L = Ah.L[il];
                            if (L.recr) continue;
                            const int idx_rows = L.index.raw ? (sp ? (NIDX + 1) * IDXD : IDXD) : 0;
                            const int wkv_rows = 2 * HD + idx_rows;
                            if (VTr == 8) {
                                hipLaunchKernelGGL((k_v8_gemv_2k<8, 2>), dim3(120), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, (const char *) L.wq.v, L.wq.s, NQ_A);
                                if (sp) hipLaunchKernelGGL((k_v8_wkv_idx<8, true>), dim3((wkv_rows + 3) / 4), dim3(256), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, il);
                                else    hipLaunchKernelGGL((k_v8_wkv_idx<8, false>), dim3((wkv_rows + 3) / 4), dim3(256), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, il);
                                hipLaunchKernelGGL((k_v8_quant_d<2>), dim3(8), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, -1);
                                hipLaunchKernelGGL((k_v8_gemv_2k<8, 1>), dim3(120), dim3(512), 0, E.Y[0].v8_st, A8[0], E.Y[0].v8_ws, (const char *) L.wo.v, L.wo.s, D);
                            } else {
                                hipLaunchKernelGGL((k_w_gemv_2k<2>), dim3(120), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], (const char *) L.wq.v, L.wq.s, NQ_A, 16);
                                if (sp) hipLaunchKernelGGL((k_w_wkv_idx<true>), dim3((wkv_rows + 7) / 8), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], wm16[0], il, 16);
                                else    hipLaunchKernelGGL((k_w_wkv_idx<false>), dim3((wkv_rows + 7) / 8), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], wm16[0], il, 16);
                                hipLaunchKernelGGL((k_v8_quant_d<2, q4w_ws>), dim3(16), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], -1);
                                hipLaunchKernelGGL((k_w_gemv_2k<1>), dim3(120), dim3(512), 0, E.Y[0].v8_st, W16[0], ws16[0], (const char *) L.wo.v, L.wo.s, D, 16);
                            }
                        }
                    });
                    // exch (80 sublayers, both cards)
                    {
                        unsigned int xs_cur = 0;
                        E.on(0); QR_CHECK(hipMemcpy(&xs_cur, E.Y[0].h.xseq, sizeof(unsigned int), hipMemcpyDeviceToHost));
                        for (int c = 0; c < QZ_NC; ++c) {
                            E.on(c);
                            QR_CHECK(hipMemcpy(&E.Y[c].v8_ws->xseq0, &xs_cur, sizeof(unsigned int), hipMemcpyHostToDevice));
                            QR_CHECK(hipMemcpy(&ws16[c]->xseq0, &xs_cur, sizeof(unsigned int), hipMemcpyHostToDevice));
                            QR_CHECK(hipMemset(E.Y[c].v8_ws->px_done, 0, sizeof(E.Y[c].v8_ws->px_done)));
                            QR_CHECK(hipMemset(ws16[c]->px_done, 0, sizeof(ws16[c]->px_done)));
                        }
                        time_one(5, [&]() {
                            for (int sub_i = 0; sub_i < 2 * NL; ++sub_i) {
                                const int next_sub = sub_i + 1;
                                for (int c = 0; c < QZ_NC; ++c) {
                                    E.on(c);
                                    const auto & Ac = E.Y[c].h;
                                    const float * next_nw = (next_sub == 2 * PLE_LAYER) ? nullptr
                                                          : (next_sub == 2 * NL ? Ac.head_norm : Ac.L[next_sub >> 1].hc_norm[next_sub & 1]);
                                    if (VTr == 8) hipLaunchKernelGGL((k_v8_exch_sum<8>), dim3(8 * HC), dim3(512), 0, E.Y[c].v8_st, A8[c], E.Y[c].v8_ws, next_nw, sub_i);
                                    else          hipLaunchKernelGGL(k_w_exch_sum, dim3(16 * HC), dim3(512), 0, E.Y[c].v8_st, W16[c], ws16[c], next_nw, sub_i, 16);
                                }
                            }
                        });
                        const unsigned int xs_new = xs_cur + (unsigned int) (2 * NL);
                        for (int c = 0; c < QZ_NC; ++c) { E.on(c); QR_CHECK(hipMemcpy(E.Y[c].h.xseq, &xs_new, sizeof(unsigned int), hipMemcpyHostToDevice)); }
                    }
                    // head (1x, both cards)
                    {
                        unsigned int xs_cur = 0;
                        E.on(0); QR_CHECK(hipMemcpy(&xs_cur, E.Y[0].h.xseq, sizeof(unsigned int), hipMemcpyDeviceToHost));
                        const unsigned int xs0 = xs_cur - (unsigned int) (2 * NL);
                        for (int c = 0; c < QZ_NC; ++c) {
                            E.on(c);
                            QR_CHECK(hipMemcpy(&E.Y[c].v8_ws->xseq0, &xs0, sizeof(unsigned int), hipMemcpyHostToDevice));
                            QR_CHECK(hipMemcpy(&ws16[c]->xseq0, &xs0, sizeof(unsigned int), hipMemcpyHostToDevice));
                        }
                        time_one(6, [&]() {
                            for (int c = 0; c < QZ_NC; ++c) {
                                E.on(c);
                                if (VTr == 8) {
                                    hipLaunchKernelGGL((k_v8_vocab<8>), dim3(V8_VOCAB_BLOCKS), dim3(512), 0, E.Y[c].v8_st, A8[c], E.Y[c].v8_ws);
                                    hipLaunchKernelGGL((k_v8_argmax<8>), dim3(1), dim3(8 * 64), 0, E.Y[c].v8_st, A8[c], E.Y[c].v8_ws, E.Y[c].out_drafts);
                                } else {
                                    hipLaunchKernelGGL(k_w_vocab, dim3(60), dim3(1024), 0, E.Y[c].v8_st, W16[c], ws16[c], wm16[c], 16);
                                    hipLaunchKernelGGL(k_w_argmax, dim3(1), dim3(1024), 0, E.Y[c].v8_st, W16[c], ws16[c], wm16[c], ob16[c], 16, 60);
                                }
                            }
                        });
                    }
                }
                dtline += VTr == 8 ? " | 8 rows:" : " | 16 rows:";
                double tot = 0;
                for (int gi = 0; gi < 7; ++gi) { snprintf(b, sizeof b, " %s %.2f", gn[gi], tg[gi]); dtline += b; tot += tg[gi]; }
                snprintf(b, sizeof b, " = %.2f ms", tot); dtline += b;
                dense_tot[vi] = tot;
            }
        }
        qz_stamp(stderr);
        fprintf(stderr, "q4 wide dense #%d:%s%s%s\n", req_id, dbad ? " DIFF" : " ok", dline.c_str(), dtline.c_str());

        // ---- Part B: multi-stream GDN (8x2, 4x4, 2x8, 1+3+4+8), Round 1 + Round 2 (per-stream n_rep) ----
        {
            E.on(0);
            constexpr int NY = NQ_G + 2 * QR_HVL;
            std::vector<float> y_base(8 * NY);
            for (int t = 0; t < 8; ++t)
                QR_CHECK(hipMemcpy(y_base.data() + t * NY, hw[0][t].y, NY * sizeof(float), hipMemcpyDeviceToHost));
            // Build 16 distinct row inputs for Round 1 and Round 2
            std::vector<float> yR1(16 * NY), yR2(16 * NY);
            for (int r = 0; r < 16; ++r) {
                const float sc1 = (r & 1 ? -1.f : 1.f) * (1.f - 0.03f * r);
                const float sc2 = (r & 1 ? 1.f : -1.f) * (0.85f + 0.02f * r);
                const float * src = y_base.data() + (r & 7) * NY;
                for (int i = 0; i < NY; ++i) { yR1[r * NY + i] = src[i] * sc1; yR2[r * NY + i] = src[i] * sc2; }
            }
            struct gshape { const char * name; std::vector<int> lens; };
            const gshape shapes[4] = {
                {"8x2", {8, 8}},
                {"4x4", {4, 4, 4, 4}},
                {"2x8", {2, 2, 2, 2, 2, 2, 2, 2}},
                {"1+3+4+8", {1, 3, 4, 8}},
            };
            auto run_solo_gdn = [&](int T, int n_rep, const float * y_in) {
                q4_v8_meta m8{}; m8.n_rep = n_rep;
                QR_CHECK(hipMemcpy(&E.Y[0].v8_ws->meta, &m8, sizeof(m8), hipMemcpyHostToDevice));
                for (int t = 0; t < T; ++t)
                    QR_CHECK(hipMemcpy(hw[0][t].y, y_in + t * NY, NY * sizeof(float), hipMemcpyHostToDevice));
                for (int il = 0; il < NL; ++il) {
                    if (!E.Y[0].h.L[il].recr) continue;
                    auto go = [&](auto tc) {
                        constexpr int TT = decltype(tc)::value;
                        hipLaunchKernelGGL((k_v8_conv1d<TT>), dim3((QR_CCHL + 255) / 256), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws, il);
                        hipLaunchKernelGGL((k_v8_gdn_step<TT>), dim3(2 * QR_HVL), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, il);
                        hipLaunchKernelGGL(k_v8_gdn_quant, dim3(TT), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, il);
                    };
                    switch (T) {
                        case 1: go(std::integral_constant<int, 1>{}); break;
                        case 2: go(std::integral_constant<int, 2>{}); break;
                        case 3: go(std::integral_constant<int, 3>{}); break;
                        case 4: go(std::integral_constant<int, 4>{}); break;
                        default: go(std::integral_constant<int, 8>{}); break;
                    }
                }
                QR_CHECK(hipDeviceSynchronize());
            };
            auto run_wide_gdn = [&](int NS, int nr, hipStream_t st) {
                for (int il = 0; il < NL; ++il) {
                    if (!E.Y[0].h.L[il].recr) continue;
                    hipLaunchKernelGGL(k_w_conv1d, dim3((QR_CCHL + 255) / 256, NS), dim3(256), 0, st, W16[0], wm16[0], il);
                    hipLaunchKernelGGL(k_w_gdn_step, dim3(2 * QR_HVL, NS), dim3(512), 0, st, W16[0], wm16[0], il);
                    hipLaunchKernelGGL(k_w_gdn_quant, dim3(nr), dim3(512), 0, st, W16[0], ws16[0], wm16[0], il);
                }
            };
            int gbad = 0;
            std::string gline, gtline;
            // Time solo 8-row GDN (30 GDN layers)
            double gdn8_ms = 0;
            {
                q4_v8_meta m8{}; m8.n_rep = 0;
                QR_CHECK(hipMemcpy(&E.Y[0].v8_ws->meta, &m8, sizeof(m8), hipMemcpyHostToDevice));
                for (int rep = 0; rep < 3; ++rep) {
                    hipEvent_t e0, e1; (void) hipEventCreate(&e0); (void) hipEventCreate(&e1);
                    (void) hipEventRecord(e0, 0);
                    for (int il = 0; il < NL; ++il) {
                        if (!E.Y[0].h.L[il].recr) continue;
                        hipLaunchKernelGGL((k_v8_conv1d<8>), dim3((QR_CCHL + 255) / 256), dim3(256), 0, 0, A8[0], E.Y[0].v8_ws, il);
                        hipLaunchKernelGGL((k_v8_gdn_step<8>), dim3(2 * QR_HVL), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, il);
                        hipLaunchKernelGGL(k_v8_gdn_quant, dim3(8), dim3(512), 0, 0, A8[0], E.Y[0].v8_ws, il);
                    }
                    (void) hipEventRecord(e1, 0);
                    QR_CHECK(hipDeviceSynchronize());
                    float ms = 0; (void) hipEventElapsedTime(&ms, e0, e1);
                    (void) hipEventDestroy(e0); (void) hipEventDestroy(e1);
                    if (rep > 0) gdn8_ms += ms / 2.0;
                }
            }
            double gdn8x2_ms = 0;
            std::vector<float> w_fo1(16 * QR_HVL * SS), w_fo2(16 * QR_HVL * SS), w_as1(16 * (D / 32)), w_as2(16 * (D / 32));
            std::vector<int8_t> w_aq1(16 * D), w_aq2(16 * D);
            std::vector<float> w_rec1, w_rec2, s_rec(QR_RECURRENT);
            for (int si = 0; si < 4; ++si) {
                const auto & sh = shapes[si];
                const int NS = (int) sh.lens.size();
                q4w_meta wm{}; wm.NS = NS; wm.sb[0] = 0;
                for (int s = 0; s < NS; ++s) wm.sb[s + 1] = wm.sb[s] + sh.lens[s];
                wm.R = wm.sb[NS];
                q4c_args hwg[16];
                for (int s = 0; s < NS; ++s) {
                    QR_CHECK(hipMemcpy(E.Y[0].slot_recr[s], rec[0], QR_RECURRENT * sizeof(float), hipMemcpyDeviceToDevice));
                    for (int r = wm.sb[s]; r < wm.sb[s + 1]; ++r) {
                        hwg[r] = hw[0][r];
                        E.bind_slot_recr(0, s, hwg[r]);
                    }
                }
                QR_CHECK(hipMemcpy(W16[0], hwg, 16 * sizeof(q4c_args), hipMemcpyHostToDevice));
                // Round 1 (n_rep = 0)
                for (int s = 0; s < NS; ++s) wm.n_rep[s] = 0;
                QR_CHECK(hipMemcpy(wm16[0], &wm, sizeof(wm), hipMemcpyHostToDevice));
                for (int r = 0; r < wm.R; ++r)
                    QR_CHECK(hipMemcpy(hw[0][r].y, yR1.data() + r * NY, NY * sizeof(float), hipMemcpyHostToDevice));
                run_wide_gdn(NS, wm.R, 0);
                QR_CHECK(hipDeviceSynchronize());
                w_rec1.resize((size_t) NS * QR_RECURRENT);
                for (int s = 0; s < NS; ++s)
                    QR_CHECK(hipMemcpy(w_rec1.data() + (size_t) s * QR_RECURRENT, E.Y[0].slot_recr[s], QR_RECURRENT * sizeof(float), hipMemcpyDeviceToHost));
                for (int r = 0; r < wm.R; ++r)
                    QR_CHECK(hipMemcpy(w_fo1.data() + r * QR_HVL * SS, hw[0][r].fo, QR_HVL * SS * sizeof(float), hipMemcpyDeviceToHost));
                QR_CHECK(hipMemcpy(w_aq1.data(), ws16[0]->aq, wm.R * D, hipMemcpyDeviceToHost));
                QR_CHECK(hipMemcpy(w_as1.data(), ws16[0]->as, wm.R * (D / 32) * sizeof(float), hipMemcpyDeviceToHost));

                // Round 2 (distinct n_rep per stream)
                for (int s = 0; s < NS; ++s) wm.n_rep[s] = (sh.lens[s] == 1) ? 0 : ((s + 1) % sh.lens[s]);
                QR_CHECK(hipMemcpy(wm16[0], &wm, sizeof(wm), hipMemcpyHostToDevice));
                for (int r = 0; r < wm.R; ++r)
                    QR_CHECK(hipMemcpy(hw[0][r].y, yR2.data() + r * NY, NY * sizeof(float), hipMemcpyHostToDevice));
                run_wide_gdn(NS, wm.R, 0);
                QR_CHECK(hipDeviceSynchronize());
                w_rec2.resize((size_t) NS * QR_RECURRENT);
                for (int s = 0; s < NS; ++s)
                    QR_CHECK(hipMemcpy(w_rec2.data() + (size_t) s * QR_RECURRENT, E.Y[0].slot_recr[s], QR_RECURRENT * sizeof(float), hipMemcpyDeviceToHost));
                for (int r = 0; r < wm.R; ++r)
                    QR_CHECK(hipMemcpy(w_fo2.data() + r * QR_HVL * SS, hw[0][r].fo, QR_HVL * SS * sizeof(float), hipMemcpyDeviceToHost));
                QR_CHECK(hipMemcpy(w_aq2.data(), ws16[0]->aq, wm.R * D, hipMemcpyDeviceToHost));
                QR_CHECK(hipMemcpy(w_as2.data(), ws16[0]->as, wm.R * (D / 32) * sizeof(float), hipMemcpyDeviceToHost));

                // Compare each stream against solo verifier Round 1 + Round 2
                int serr = 0;
                for (int s = 0; s < NS; ++s) {
                    const int r0 = wm.sb[s], Ts = sh.lens[s];
                    QR_CHECK(hipMemcpy(E.C[0].recurrent, rec[0], QR_RECURRENT * sizeof(float), hipMemcpyDeviceToDevice));
                    run_solo_gdn(Ts, 0, yR1.data() + r0 * NY);
                    QR_CHECK(hipMemcpy(s_rec.data(), E.C[0].recurrent, QR_RECURRENT * sizeof(float), hipMemcpyDeviceToHost));
                    if (memcmp(s_rec.data(), w_rec1.data() + (size_t) s * QR_RECURRENT, QR_RECURRENT * sizeof(float))) ++serr;
                    for (int t = 0; t < Ts; ++t) {
                        serr += cmp_dev(hw[0][t].fo, w_fo1.data() + (r0 + t) * QR_HVL * SS, QR_HVL * SS * sizeof(float));
                        serr += cmp_dev(E.Y[0].v8_ws->aq + t * D, w_aq1.data() + (r0 + t) * D, D);
                        serr += cmp_dev(E.Y[0].v8_ws->as + t * (D / 32), w_as1.data() + (r0 + t) * (D / 32), (D / 32) * sizeof(float));
                    }
                    run_solo_gdn(Ts, wm.n_rep[s], yR2.data() + r0 * NY);
                    QR_CHECK(hipMemcpy(s_rec.data(), E.C[0].recurrent, QR_RECURRENT * sizeof(float), hipMemcpyDeviceToHost));
                    if (memcmp(s_rec.data(), w_rec2.data() + (size_t) s * QR_RECURRENT, QR_RECURRENT * sizeof(float))) ++serr;
                    for (int t = 0; t < Ts; ++t) {
                        serr += cmp_dev(hw[0][t].fo, w_fo2.data() + (r0 + t) * QR_HVL * SS, QR_HVL * SS * sizeof(float));
                        serr += cmp_dev(E.Y[0].v8_ws->aq + t * D, w_aq2.data() + (r0 + t) * D, D);
                        serr += cmp_dev(E.Y[0].v8_ws->as + t * (D / 32), w_as2.data() + (r0 + t) * (D / 32), (D / 32) * sizeof(float));
                    }
                }
                gbad += serr;
                gline += " "; gline += sh.name; gline += serr ? ":DIFF" : ":=";

                // Time this shape (n_rep = 0, 30 GDN layers, 3 reps)
                for (int s = 0; s < NS; ++s) wm.n_rep[s] = 0;
                QR_CHECK(hipMemcpy(wm16[0], &wm, sizeof(wm), hipMemcpyHostToDevice));
                double sh_ms = 0;
                for (int rep = 0; rep < 3; ++rep) {
                    hipEvent_t e0, e1; (void) hipEventCreate(&e0); (void) hipEventCreate(&e1);
                    (void) hipEventRecord(e0, 0);
                    run_wide_gdn(NS, wm.R, 0);
                    (void) hipEventRecord(e1, 0);
                    QR_CHECK(hipDeviceSynchronize());
                    float ms = 0; (void) hipEventElapsedTime(&ms, e0, e1);
                    (void) hipEventDestroy(e0); (void) hipEventDestroy(e1);
                    if (rep > 0) sh_ms += ms / 2.0;
                }
                if (si == 0) gdn8x2_ms = sh_ms;
                snprintf(b, sizeof b, " %s %.2f", sh.name, sh_ms); gtline += b;
            }
            const double tot8 = dense_tot[0] + gdn8_ms, tot16 = dense_tot[1] + gdn8x2_ms;
            qz_stamp(stderr);
            fprintf(stderr, "q4 wide gdn #%d:%s%s | 8 rows: %.2f ms | ms%s | dense+gdn: 8r %.2f vs 16r %.2f (%.2fx)\n",
                    req_id, gbad ? " DIFF" : " ok", gline.c_str(), gdn8_ms, gtline.c_str(), tot8, tot16, tot16 / tot8);
        }

        for (int c = 0; c < QZ_NC; ++c) {
            E.on(c);
            QR_CHECK(hipFree(A8[c])); QR_CHECK(hipFree(W16[c])); QR_CHECK(hipFree(ws16[c]));
            QR_CHECK(hipFree(wm16[c])); QR_CHECK(hipFree(ob16[c]));
            for (void * x : extra[c]) QR_CHECK(hipFree(x));
        }
    }
    // QZ_Q4_MSCHK=7: the wide round (E.wide_round) against the graph verifier, per stream.
    // Streams are slots holding copies of the live sequence at the anchor (their tail pages
    // private), each with its own rows; two rounds, the second at each stream's own accepted
    // count (n_rep, rows replayed). Every row's final residual R and picked token must equal
    // the graph verifier's T8 round on that stream's tokens (rows past the stream's are
    // causal, so the first T match), and its second round at the same n_rep. Then the
    // replay round's time per shape and the first round's for 16-row shapes (graph, median of 5).
    if (mschk_mode == 7 && E.Y[0].v8_ws && E.Y[1].v8_ws && E.use_batch && pos + 24 < E.capacity && n > 64) {
        const auto own_tail = [&](int j) {
            for (int lp = pos >> 6; lp <= (pos + 23) >> 6 && lp < (int) bs[j].tab.size(); ++lp) {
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
        const wshape shapes[12] = {
            {"2x8", {8, 8}}, {"4x4", {4, 4, 4, 4}}, {"8x2", {2, 2, 2, 2, 2, 2, 2, 2}},
            {"1+3+4+8", {1, 3, 4, 8}}, {"8x1", {1, 1, 1, 1, 1, 1, 1, 1}},
            {"2x1", {1, 1}}, {"4x1", {1, 1, 1, 1}}, {"6x1", {1, 1, 1, 1, 1, 1}},
            // 17 .. 24 rows: three row groups
            {"8x3", {3, 3, 3, 3, 3, 3, 3, 3}}, {"3x8", {8, 8, 8}}, {"2+8+6+8", {2, 8, 6, 8}}, {"8+8+1", {8, 8, 1}},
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
