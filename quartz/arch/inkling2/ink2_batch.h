// The batched decode of 2 .. 8 requests (docs/concurrent-serving.md) on the core driver
// (core/batch.h), included at the end of ink2_model.cpp. Each stream's sequence sits in a
// batch slot (ink2_engine.h: its conv history, SWA rings and page table), slot set + 1 for
// the whole slice (its row moves down as streams leave); slot 0 stays the live sequence. ENTER: the request's continuation through generate with ms_cap (the store
// / cache restore, the prompt up to its last row), then take_slot: the live conv history
// and SWA window copied into the slot, the live table's pages referenced. RUN: rounds of
// the multi-stream verify, a stream's anchor and its drafts (its own context and g), the
// picks (argmax, or speculative sampling with the stream's own chain and RNG), the rows committed into
// the slot's conv history and the drafter's context (a mapped DS.fill), so a stream that
// returns to solo drafts with its whole history. A row is a plain step's: the verify row
// and the step are bit-identical, so a greedy stream's tokens are its solo run's.
// LEAVE: every row is committed each round, so the slot is the decode-end state as the
// solo commit_tail leaves it (rows through the claim row - 1): parked as a store entry
// (its page references move into it, blob = conv history + SWA window).

struct ink_bstream : qz_bstream {
    bool gok = false;                 // its drafter g holds its last committed row (after its first round)
    std::vector<uint64_t> keys;       // its prompt rows' keys (an image row: its content hash), for the park
    int since = 0;                    // rounds since it last drafted (the planner's probe)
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
    qz_sampler sp;                    // its RNG; tk holds the round's rows
    unsigned int drnd = 0;            // sampled: its drafts' round counter (the Gumbel key with ms.seed)
    bool dspec() const { return smp && ms.temp > 0.f; }   // speculative sampling of its drafts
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

// slot sl's sequence into the store: its pages, its conv history and SWA window at f
bool ink2_ctx::park_slot(int sl, int f, const std::vector<int32_t> & prompt, const std::string & owner, int id,
                         const std::vector<int32_t> & gen, int stop, int32_t stop_id, bool can,
                         const std::vector<uint64_t> * keys) {
    return qz_seq_park(seq, swap_hk, prompt, owner, id, gen, stop, stop_id, can, bs[sl].tab, [&](int i, void * dst) {
        ICHECK(hipSetDevice(qz_dev_of(i)));
        ICHECK(hipMemcpyAsync(dst, E.hist_of(i, sl), hist_bytes(), hipMemcpyDeviceToHost, E.C[i].st));
        win_copy(i, f, (char *) dst + hist_bytes(), qz_seq_store::D2H, E.C[i].st, sl);
        ICHECK(hipStreamSynchronize(E.C[i].st));
    }, keys);
}

// the hand-off parked after all, as the stream's leave would have
void ink2_ctx::park_hand() {
    if (!hand.on) return;
    hand.on = false;
    sync2();
    const bool saved = park_slot(hand.sl, hand.f, hand.prompt, hand.owner, hand.req, hand.gen, 5, 0, true, &hand.pkeys);
    ICHECK(hipSetDevice(qz_dev_of(0)));
    if (qz_batch_log()) {
        qz_stamp(stderr);
        fprintf(stderr, "qz_sched: inkling hand-off of id %d parked%s\n", hand.req, saved ? "" : " - FAILED, its resume recomputes");
    }
    clear_slot(hand.sl);
}

// the continuation of the batch's last stream (pcache hooks::adopt): the slot becomes the
// live state - its pages the live table, its conv history and SWA window (rows f - 1023 ..
// f - 1) copied on the cards - as the park and a restore at f would have left it
bool ink2_ctx::adopt_hand(const std::vector<uint64_t> & k, int P) {
    if (!hand.on || hand.f != P - 1 || hand.keys != k) return false;
    hand.on = false;
    const int sl = hand.sl, f = hand.f;
    sync2();
    bslot & m = bs[sl];
    seq.release_live(0);
    for (size_t lp = 0; lp < m.tab.size() && lp < seq.tab.size(); lp++)
        if (m.tab[lp] >= 0) { seq.tab[lp] = m.tab[lp]; m.tab[lp] = -1; }   // its references move
    seq.dirty = true;
    seq.commit();
    for (int c = 0; c < QZ_NC; c++) {
        ICHECK(hipSetDevice(qz_dev_of(c)));
        ICHECK(hipMemcpyAsync(E.C[c].hist, E.hist_of(c, sl), hist_bytes(), hipMemcpyDeviceToDevice, E.C[c].st));
        E.ring_copy(c, sl, f - (WIN - 1), f, nullptr, 0, E.C[c].st, 0);
    }
    sync2();
    ICHECK(hipSetDevice(qz_dev_of(0)));
    ring_mark(f - WIN + 1, f - 1);
    clear_slot(sl);   // no references left in it
    seq.live_rows = f;
    if (qz_batch_log()) {
        qz_stamp(stderr);
        fprintf(stderr, "qz_sched: inkling id %d continues alone from its batch slot at %d (no park)\n", hand.req, f);
    }
    return true;
}

void ink2_ctx::decode_batch(qz_req * const * rs, int n) {
    ink2_ctx * c = this;
    park_hand();   // its slot may be taken below
    qz_batch_ops<ink_bstream> ops;
    const size_t rb = (size_t) QZ_TOPK_NB * QZ_TOPK;
    int enter_oom = 0;   // the last enter ran out of KV pages (ops.no_pages)
    ops.no_pages = [&] { return enter_oom != 0; };
    ops.enter = [&](ink_bstream & b, int j) {
        qz_req & r = *b.r;
        ms_cap = b.set;
        qz_stats st = {};
        const int oom0 = seq.out_of_pages;
        const int rc = qz_batch_generate(c, r, st);
        enter_oom = seq.out_of_pages != oom0;
        b.n_cached = st.n_cached;
        ms_cap = -1;
        (void) j;
        if (rc || !bs[b.set + 1].on) {   // a prefill abort / yield / failure: its result as a solo slice's
            b.stop = st.stop; r.st = st; r.rc = rc;
            if (rc) r.nb = true;
            if (bs[b.set + 1].on) clear_slot(b.set + 1);
            return false;
        }
        b.keys = std::move(cap_keys);
        cap_keys.clear();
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
    // acceptance a; for every total R (S .. RC: QZ_INK_WMAX, 48 by default, or rows_cap() at 8) the extra rows go one at a time to the stream
    // whose next row adds the most (a^n), and the R with the most tokens per estimated round
    // time wins: the verify's time at R rows (an EMA per R, else the nearest measured R
    // scaled by the solo tier table) plus one draft per drafting stream (an EMA).
    // A stream's first round takes one row; a sampled stream's drafts run alone (the solo
    // drafter, its q kept), one td_ms each. QZ_INK_BROWS=n fixes n.
    static constexpr double RT_SEED[VR + 1] = { 0.0, 0.45, 0.51, 0.61, 0.66, 0.84, 0.90, 0.95, 1.00 };
    static double tv_ms[VR_W + 1] = {}, td_ms = 0.0, td_bms = 4.2;    // across batch slices
    static int tv_n[VR_W + 1] = {}, td_n = 0, td_bn = 0;
    const int rows_fixed = qz_env_int("QZ_INK_BROWS", 0);
    const int wmax = std::min(VR_W, qz_env_int("QZ_INK_WMAX", 48));
    const int RC = wmax > VR ? wmax : rows_cap();       // rows per round at most
    auto rt_seed = [&](int R) { return R <= VR ? RT_SEED[R] : 1.24 + 0.022 * (R - VR); };
    auto tv_est = [&](int R) {
        if (tv_n[R]) return tv_ms[R];
        const int lo = R <= VR ? 1 : VR + 1, hi = R <= VR ? VR : VR_W;
        int best = -1;
        for (int k = lo; k <= hi; k++) if (tv_n[k] && (best < 0 || std::abs(k - R) < std::abs(best - R))) best = k;
        return best < 0 ? 29.0 * rt_seed(R) : tv_ms[best] * rt_seed(R) / rt_seed(best);
    };
    auto plan = [&](std::vector<ink_bstream *> & L, int * nrow) {
        const int S = (int) L.size();
        bool can[VR];
        int cap[VR];
        for (int j = 0; j < S; j++) {
            const ink_bstream & b = *L[j];
            can[j] = ds_on && b.gok && (!b.smp || b.dspec());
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
        int k = 0, ks = 0, max_n = 1, max_g = 1;   // drafting streams, the sampled ones, row maxima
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
                if (n[bj] == 1) { k++; if (L[bj]->smp) ks++; }
                n[bj]++;
                if (n[bj] > max_n) max_n = n[bj];
                if (!L[bj]->smp && n[bj] > max_g) max_g = n[bj];
                e += bg;
            }
            const bool wide_bucket = R <= VR || R == RC || (R <= 24 ? (R % 4 == 0) : (R % 8 == 0));
            if (wide_bucket) {
                const int kg = k - ks;   // greedy drafting streams: one solo draft, or one batched pass
                const double d_est = ks * td_ms + (kg == 0 ? 0.0 : kg == 1 ? td_ms : td_bms * (0.64 + 0.12 * (max_g - 1)));
                const double v = e / (tv_est(R) + d_est);
                if (v > bv) { bv = v; for (int j = 0; j < S; j++) best[j] = n[j]; }
            }
        }
        for (int j = 0; j < S; j++) nrow[j] = best[j];
        // Probes: a stream's acceptance is only measured on rounds it drafts, so a stream the
        // planner keeps at one row would stay at its prior (or a stale low window) for good.
        // One draft for a stream with fewer than 4 tested drafts, or none in 16 rounds.
        int tot = 0;
        for (int j = 0; j < S; j++) tot += nrow[j];
        for (int j = 0; j < S && tot < RC; j++)
            if (can[j] && nrow[j] == 1 && cap[j] >= 2 && (L[j]->st < 4 || L[j]->since >= 16)) { nrow[j] = 2; tot++; }
    };
    ops.round = [&](std::vector<ink_bstream *> & L) {
        const int S = (int) L.size();
        auto tq = bclk::now();
        if (bprof) sync2(), tq = bclk::now(), np++;
        int nrow[VR], dr[VR][DS_BS] = {}, rbs[VR], sl[VR], em[VR];
        plan(L, nrow);
        for (int j = 0; j < S; j++) L[j]->since = nrow[j] >= 2 ? 0 : L[j]->since + 1;
        // drafts: greedy streams, 1 drafting stream uses the captured solo graph and >= 2 run
        // batched in one pass; sampled streams then draw theirs from q one at a time (the
        // solo drafter with the stream's seed), each one's q state saved for its picks
        ds_bstream dbs[VR];
        int nd_streams = 0;
        const auto td0 = bclk::now();
        for (int j = 0; j < S; j++) {
            ink_bstream & b = *L[j];
            dr[j][0] = b.anchor;
            if (nrow[j] < 2 || b.smp) continue;
            ds_bstream & ds = dbs[nd_streams++];
            ds.sl = b.set + 1; ds.tok = b.anchor; ds.pos = b.pos; ds.nd = nrow[j] - 1; ds.out = dr[j] + 1;
            for (int c = 0; c < QZ_NC; c++) ds.pt[c] = E.C[c].spt_d[b.set + 1];
        }
        if (nd_streams == 1) {
            DS.use_slot(dbs[0].sl, dbs[0].pt);
            DS.draft(dbs[0].tok, dbs[0].pos, dbs[0].out, nullptr, dbs[0].nd);
            const double t = std::chrono::duration<double, std::milli>(bclk::now() - td0).count();
            td_ms = td_n++ ? 0.8 * td_ms + 0.2 * t : t;
        } else if (nd_streams >= 2) {
            int max_nd = 1;
            for (int i = 0; i < nd_streams; i++) if (dbs[i].nd > max_nd) max_nd = dbs[i].nd;
            DSB.draft_batch(dbs, nd_streams);
            const double t = std::chrono::duration<double, std::milli>(bclk::now() - td0).count();
            const double norm = t / (0.64 + 0.12 * max_nd);
            td_bms = td_bn++ ? 0.8 * td_bms + 0.2 * norm : norm;
        }
        for (int j = 0; j < S; j++) {
            ink_bstream & b = *L[j];
            if (nrow[j] < 2 || !b.smp) continue;
            const auto ts0 = bclk::now();
            int * pts[QZ_NC];
            for (int c = 0; c < QZ_NC; c++) pts[c] = E.C[c].spt_d[b.set + 1];
            DS.use_slot(b.set + 1, pts);
            const dsamp sa = { 1.f / b.ms.temp, b.ms.seed, b.drnd++, nullptr, E.hp.softcap };
            DS.draft(b.anchor, b.pos, dr[j] + 1, &sa, nrow[j] - 1);
            DS.q_save(b.set + 1, nrow[j] - 1);
            const double t = std::chrono::duration<double, std::milli>(bclk::now() - ts0).count();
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
        if (R <= VR) E.verify_ms(vs, S);
        else EW.verify_ms_wide(vs, S);
        if (R <= VR || !EW.last_captured) {
            const double t = std::chrono::duration<double, std::milli>(bclk::now() - tv0).count();
            tv_ms[R] = tv_n[R] == 0 ? t : 0.75 * tv_ms[R] + 0.25 * std::min(t, 1.5 * tv_ms[R]);
            tv_n[R]++;
        }
        lap(tq, 0);
        // the picks: each stream accepts its leading drafts that match its rows' picks, plus
        // the pick after them; a sampled stream runs the solo path's speculative sampling
        // (core/spec_accept.h) on its rows with its own chain, RNG and saved q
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
                    b.sp.tk[i].assign(E.vtkp[i] + (size_t) rbs[j] * rb, E.vtkp[i] + (size_t) (rbs[j] + nrow[j]) * rb);
                if (nd == 0) v[0] = b.sp.sample_row(0);
                else {
                    na = spec_pick(b.sp, dr[j] + 1, nd, 1.f / b.ms.temp, E.hp.softcap, &DS.qsn[b.set + 1], v);
                    b.note(na, std::min(nd, na + 1));
                }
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
            const int f = r.n_prompt + (int) b.gen.size() + (b.stop == 1 ? 1 : 0) - 1;
            const bool can = f == b.pos && (f >> 6) < INK_PTAB_MAX;
            if (b.hand && b.stop == 5 && can && (int) b.keys.size() == r.n_prompt) {
                // the last stream decodes on alone: the slot stays as it is, its
                // continuation adopts it (nothing to the host)
                park_hand();
                hand.on = true;
                hand.req = r.id;
                hand.sl = s;
                hand.f = f;
                hand.keys = b.keys;
                for (int32_t g : b.gen) hand.keys.push_back((uint64_t) (uint32_t) g);
                hand.prompt = r.prompt;
                hand.gen = b.gen;
                hand.pkeys = b.keys;
                hand.owner = r.owner;
                return;
            }
            const bool saved = park_slot(s, f, r.prompt, r.owner, r.id, b.gen, b.stop, b.stop_id, can, &b.keys);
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
