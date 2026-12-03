// The batched decode of 2 .. 8 requests (docs/concurrent-serving.md) on the core driver
// (core/batch.h), included at the end of ink2_model.cpp. Each stream's sequence sits in a
// batch slot (ink2_engine.h: its conv history, SWA rings and page table), slot set + 1 for
// the whole slice (its row moves down as streams leave); slot 0 stays the live sequence. ENTER: the request's continuation through generate with ms_cap (the store
// / cache restore, the prompt up to its last row), then take_slot: the live conv history
// and SWA window copied into the slot, the live table's pages referenced. RUN: rounds of
// the multi-stream verify, one row per stream (its anchor at its next position), the row's
// pick (argmax, or the stream's own sampler over the row's top-K), the row committed into
// the slot's conv history and the drafter's context (a mapped DS.fill), so a stream that
// returns to solo drafts with its whole history. A row is a plain step's: the verify row
// and the step are bit-identical, so a greedy stream's tokens are its solo run's.
// LEAVE: every row is committed each round, so the slot is the decode-end state as the
// solo commit_tail leaves it (rows through the claim row - 1): parked as a store entry
// (its page references move into it, blob = conv history + SWA window).

struct ink_bstream : qz_bstream {
    bool gok = false;                 // its drafter g holds its last committed row (after its first round)
    int qa[32] = {}, qt[32] = {}, qn = 0, qh = 0, sa = 0, st = 0;   // its last rounds' accepted / tested drafts
    double acc() const {              // its per-draft acceptance, a prior of 0.6 over 4 tests
        const double a = (sa + 2.4) / (st + 4.0);
        return a < 0.05 ? 0.05 : a > 0.98 ? 0.98 : a;
    }
    void note(int a, int t) {
        if (qn == 32) { sa -= qa[qh]; st -= qt[qh]; } else qn++;
        qa[qh] = a; qt[qh] = t; sa += a; st += t;
        qh = (qh + 1) & 31;
    }
    bool smp = false;
    qz_sampling ms;                   // its chain, with this slice's seed
    qz_sampler sp;                    // its RNG; tk holds the round's row
};

// the prefill's end state into batch slot sl: the live conv history (rows through P - 2),
// the SWA window of row P - 1, the live table's pages (each mapped page gets a reference)
void ink2_ctx::take_slot(int sl, const int32_t * prompt, int P) {
    sync2();
    bslot & m = bs[sl];
    const int sink = E.C[0].pool_pages - 1;
    std::vector<int> & t = E.spt_h[sl];
    t.assign(INK_PTAB_MAX, sink);
    m.tab.assign(INK_PTAB_MAX, -1);
    for (size_t lp = 0; lp < seq.tab.size() && lp < (size_t) INK_PTAB_MAX; lp++) {
        const int ph = seq.tab[lp];
        if (ph < 0) continue;
        t[lp] = ph;
        m.tab[lp] = ph;
        seq.ref[ph]++;
    }
    E.set_slot_table(sl);
    E.slot_copy_live(sl, P - 1);
    m.on = true;
    (void) prompt;
}

// the slot's pages for rows through upto: a fresh pool page per unmapped logical page
bool ink2_ctx::grow_slot(int sl, int upto) {
    bslot & m = bs[sl];
    const int lp1 = upto >> 6;
    if (lp1 >= INK_PTAB_MAX) return false;
    bool ch = false;
    for (int lp = 0; lp <= lp1; lp++) {
        if (m.tab[lp] >= 0) continue;
        const int ph = seq.page_fresh();
        if (ph < 0) { if (ch) E.set_slot_table(sl); return false; }
        m.tab[lp] = ph;
        E.spt_h[sl][lp] = ph;
        ch = true;
    }
    if (ch) E.set_slot_table(sl);
    return true;
}

// the slot's remaining page references dropped
void ink2_ctx::clear_slot(int sl) {
    bslot & m = bs[sl];
    for (int & ph : m.tab) if (ph >= 0) { seq.page_drop(ph); ph = -1; }
    E.spt_h[sl].assign(INK_PTAB_MAX, E.C[0].pool_pages - 1);
    E.set_slot_table(sl);
    m.on = false;
}

void ink2_ctx::decode_batch(qz_req * const * rs, int n) {
    ink2_ctx * c = this;
    qz_batch_ops<ink_bstream> ops;
    const size_t rb = (size_t) QZ_TOPK_NB * QZ_TOPK;
    ops.enter = [&](ink_bstream & b, int j) {
        qz_req & r = *b.r;
        ms_cap = b.set;
        qz_stats st = {};
        const int rc = qz_batch_generate(c, r, st);
        ms_cap = -1;
        (void) j;
        if (rc || !bs[b.set + 1].on) {   // a prefill abort / yield / failure: its result as a solo slice's
            b.stop = st.stop; r.st = st; r.rc = rc;
            if (rc) r.nb = true;
            if (bs[b.set + 1].on) clear_slot(b.set + 1);
            return false;
        }
        b.pos = r.n_prompt - 1;
        b.anchor = r.prompt[r.n_prompt - 1];
        if (!r.greedy && qz_sampling_from_c(&r.smp, b.ms)) {   // batchable() checked the chain
            b.smp = true;
            b.sp.smp = &b.ms;           // B never reallocates
            b.sp.ncard = QZ_NC;
            b.sp.rng.seed(b.ms.seed);
        }
        return true;
    };
    ops.room = [&](ink_bstream & b) { return b.pos + 1 < E.ctx && grow_slot(b.set + 1, std::min(b.pos + DS_BS - 1, E.ctx - 1)); };
    // a stream keeps its sequence slot (set + 1) for the whole slice; only its row moves
    ops.swap = [](int, int) {};
    static const bool bprof = qz_env_on("QZ_INK_BPROF");
    using bclk = std::chrono::steady_clock;
    double tp[6] = {}; int np = 0;
    auto lap = [&](bclk::time_point & t, int k) {
        if (!bprof) return;
        sync2();
        const auto u = bclk::now();
        tp[k] += std::chrono::duration<double, std::milli>(u - t).count();
        t = u;
    };
    // Rows per stream: each stream's expected tokens E(n) = (1 - a^n) / (1 - a) from its own
    // acceptance a; for every total R (S .. the row cap, 8 on a whole GPU) the extra rows go one at a time to the stream
    // whose next row adds the most (a^n), and the R with the most tokens per estimated round
    // time wins: the verify's time at R rows (an EMA per R, else the nearest measured R
    // scaled by the solo tier table) plus one draft per drafting stream (an EMA).
    // Sampled streams and a stream's first round take one row. QZ_INK_BROWS=n fixes n.
    static constexpr double RT_SEED[VR + 1] = { 0.0, 0.45, 0.51, 0.61, 0.66, 0.84, 0.90, 0.95, 1.00 };
    static double tv_ms[VR + 1] = {}, td_ms = 0.0;      // across batch slices
    static int tv_n[VR + 1] = {}, td_n = 0;
    const int rows_fixed = qz_env_int("QZ_INK_BROWS", 0);
    const int RC = rows_cap();                          // rows per round at most
    auto tv_est = [&](int R) {
        if (tv_n[R]) return tv_ms[R];
        int best = -1;
        for (int k = 1; k <= VR; k++) if (tv_n[k] && (best < 0 || std::abs(k - R) < std::abs(best - R))) best = k;
        return best < 0 ? 20.0 * RT_SEED[R] : tv_ms[best] * RT_SEED[R] / RT_SEED[best];
    };
    auto plan = [&](std::vector<ink_bstream *> & L, int * nrow) {
        const int S = (int) L.size();
        bool can[VR];
        int cap[VR];
        for (int j = 0; j < S; j++) {
            const ink_bstream & b = *L[j];
            can[j] = ds_on && !b.smp && b.gok;
            cap[j] = std::min(DS_BS, E.ctx - b.pos);
            nrow[j] = 1;
        }
        if (rows_fixed >= 2) {
            for (int j = 0; j < S; j++) if (can[j]) nrow[j] = std::min({rows_fixed, cap[j], RC - (S - 1)});
            for (int tot = 0, j = 0; j < S; j++) {   // the total stays within RC
                nrow[j] = std::max(1, std::min(nrow[j], RC - tot - (S - 1 - j)));
                tot += nrow[j];
            }
            return;
        }
        int n[VR], best[VR];
        for (int j = 0; j < S; j++) n[j] = best[j] = 1;
        double bv = -1.0;
        double e = 0.0;
        int k = 0;
        for (int j = 0; j < S; j++) e += 1.0;
        for (int R = S; R <= RC; R++) {
            if (R > S) {   // one more row to the stream it helps most
                int bj = -1;
                double bg = 0.0;
                for (int j = 0; j < S; j++) {
                    if (!can[j] || n[j] >= cap[j]) continue;
                    const double gn = std::pow(L[j]->acc(), n[j]);
                    if (gn > bg) { bg = gn; bj = j; }
                }
                if (bj < 0) break;
                if (n[bj] == 1) k++;
                n[bj]++;
                e += bg;
            }
            const double v = e / (tv_est(R) + k * td_ms);
            if (v > bv) { bv = v; for (int j = 0; j < S; j++) best[j] = n[j]; }
        }
        for (int j = 0; j < S; j++) nrow[j] = best[j];
    };
    ops.round = [&](std::vector<ink_bstream *> & L) {
        const int S = (int) L.size();
        auto tq = bclk::now();
        if (bprof) sync2(), tq = bclk::now(), np++;
        int nrow[VR], dr[VR][DS_BS] = {}, rbs[VR], sl[VR], em[VR];
        plan(L, nrow);
        // drafts, one stream at a time on its own context and g
        int nd_streams = 0;
        const auto td0 = bclk::now();
        for (int j = 0; j < S; j++) {
            ink_bstream & b = *L[j];
            dr[j][0] = b.anchor;
            if (nrow[j] < 2) continue;
            int * pts[QZ_NC];
            for (int c = 0; c < QZ_NC; c++) pts[c] = E.C[c].spt_d[b.set + 1];
            DS.use_slot(b.set + 1, pts);
            DS.draft(b.anchor, b.pos, dr[j] + 1, nullptr, nrow[j] - 1);
            nd_streams++;
        }
        if (nd_streams) {
            const double t = std::chrono::duration<double, std::milli>(bclk::now() - td0).count() / nd_streams;
            td_ms = td_n++ ? 0.8 * td_ms + 0.2 * t : t;
        }
        lap(tq, 4);
        ink2_engine::vstream vs[VR];
        int R = 0;
        for (int j = 0; j < S; j++) {
            vs[j] = {L[j]->set + 1, L[j]->pos, nrow[j], dr[j]};
            sl[j] = L[j]->set + 1; rbs[j] = R;
            R += nrow[j];
        }
        const auto tv0 = bclk::now();
        E.verify_ms(vs, S);
        {
            const double t = std::chrono::duration<double, std::milli>(bclk::now() - tv0).count();
            tv_ms[R] = tv_n[R] == 0 ? t : 0.75 * tv_ms[R] + 0.25 * std::min(t, 1.5 * tv_ms[R]);
            tv_n[R]++;
        }
        lap(tq, 0);
        // the picks: each stream accepts its leading drafts that match its rows' picks, plus
        // the pick after them (a sampled stream: its one row through its own sampler)
        for (int j = 0; j < S; j++) {
            ink_bstream & b = *L[j];
            const int nd = nrow[j] - 1;
            int32_t v[DS_BS];
            int na = 0;
            if (!b.smp) {
                int g[DS_BS];
                for (int r = 0; r < nrow[j]; r++) g[r] = E.greedy_row(rbs[j] + r);
                while (na < nd && dr[j][na + 1] == g[na]) na++;
                for (int r = 0; r < na; r++) v[r] = dr[j][r + 1];
                v[na] = g[na];
                if (nd > 0) b.note(na, std::min(nd, na + 1));
            } else {
                for (int i = 0; i < QZ_NC; i++)
                    b.sp.tk[i].assign(E.vtkp[i] + (size_t) rbs[j] * rb, E.vtkp[i] + (size_t) (rbs[j] + 1) * rb);
                v[0] = b.sp.sample_row(0);
            }
            const size_t g0 = b.gen.size();
            qz_bemit(b, v, na + 1);
            // the rows the stream's keys now cover: the emitted tokens, plus the stop id
            const int e = (int) (b.gen.size() - g0) + (b.end && b.stop == 1 ? 1 : 0);
            em[j] = e;
            b.tpos = b.pos; b.tn = e;
            b.pos += e;
            if (e > 0) b.anchor = v[e - 1];
            b.rounds++;
            b.rows += e;
        }
        lap(tq, 3);
        E.commit_ms(sl, rbs, em, S);
        lap(tq, 1);
        if (ds_on) {   // every row into its stream's drafter context (rows past a stream's
                       // commit are rewritten before its drafter reads them), then each g
            ds_rowmap rm{};
            rm.n = R;
            for (int j = 0; j < S; j++)
                for (int r = 0; r < nrow[j]; r++) {
                    const int p = L[j]->tpos + r;
                    rm.p[rbs[j] + r] = p; rm.k[rbs[j] + r] = E.kv_row_slot(sl[j], p);
                }
            DS.fill(E.vtap, 4 * D, 0, R, &rm);
            for (int j = 0; j < S; j++)
                if (em[j] > 0) { DS.g_set(sl[j], E.vtap, 4 * D, rbs[j] + em[j] - 1); L[j]->gok = true; }
        }
        lap(tq, 2);
    };
    ops.leave = [&](ink_bstream & b) {
        qz_req & r = *b.r;
        const int s = b.set + 1;
        if (b.stop != -1) {
            // the claim row f: the row of the last key's token (the stop id's, else the last
            // emitted one's); the slot's rows through f - 1 are committed
            std::vector<uint64_t> keys(r.prompt.begin(), r.prompt.begin() + r.n_prompt);
            const uint64_t owner = r.owner.empty() ? qz_pcache::owner_of(keys, END_MESSAGE)
                                                   : qz_pcache::owner_hash(r.owner.data(), r.owner.size());
            for (int32_t g : b.gen) keys.push_back((uint64_t) (uint32_t) g);
            if (b.stop == 1) keys.push_back((uint64_t) (uint32_t) b.stop_id);
            const int f = (int) keys.size() - 1;
            const int hint = b.stop == 5 ? qz_seq_store::HINT_CONT
                           : (b.stop == 0 || b.stop == 1) ? qz_seq_store::HINT_DONE : qz_seq_store::HINT_ABORT;
            bool saved = false;
            if (f == b.pos && (f >> 6) < INK_PTAB_MAX) {
                std::vector<int> vpg(bs[s].tab.begin(), bs[s].tab.begin() + (f >> 6) + 1);
                seq.min_rows = 1;   // it resumes for sure (a yield) or is the next turn's reuse
                seq.cur_req = r.id;
                seq.cur_pf = false;
                saved = seq.save_parked(keys, owner, hint, vpg, [&](int i, void * dst) {
                    ICHECK(hipSetDevice(qz_dev_of(i)));
                    ICHECK(hipMemcpyAsync(dst, E.hist_of(i, s), hist_bytes(), hipMemcpyDeviceToHost, E.C[i].st));
                    win_copy(i, f, (char *) dst + hist_bytes(), qz_seq_store::D2H, E.C[i].st, s);
                    ICHECK(hipStreamSynchronize(E.C[i].st));
                });
                ICHECK(hipSetDevice(qz_dev_of(0)));
                if (saved)   // the entry holds these references now
                    for (int lp = 0; lp <= f >> 6; lp++) bs[s].tab[lp] = -1;
            }
            if (!saved) {
                qz_stamp(stderr);
                fprintf(stderr, "qz_sched: batch id %d not parked (claim %d, pos %d): its resume recomputes\n", r.id, f, b.pos);
            }
        }
        clear_slot(s);
    };
    ops.restore = [&] { if (ds_on) DS.use_slot(0, nullptr); };   // the live tables again (its g is set by the next resume)
    std::vector<ink_bstream> B;
    ops.tag = [&] {
        int nsmp = 0;
        for (ink_bstream & b : B) nsmp += b.smp;
        return std::string(ds_on ? "dspark, " : "plain, ") + std::to_string(nsmp) + " sampled";
    };
    ops.room = [&, room = ops.room](ink_bstream & b) {
        auto t = bclk::now();
        const bool ok = room(b);
        if (bprof) tp[5] += std::chrono::duration<double, std::milli>(bclk::now() - t).count();
        return ok;
    };
    qz_batch_run(c, rs, n, B, ops, [&] { return abort_flag.load() != 0; });
    if (bprof && np)
        fprintf(stderr, "ink batch prof: %d rounds: draft %.2f verify %.2f pick %.2f commit %.2f fill %.2f room %.2f ms/round\n", np,
                tp[4] / np, tp[0] / np, tp[3] / np, tp[1] / np, tp[2] / np, tp[5] / np);
}
