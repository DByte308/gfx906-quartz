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
    ops.room = [&](ink_bstream & b) { return b.pos + 1 < E.ctx && grow_slot(b.set + 1, b.pos); };
    // a stream keeps its sequence slot (set + 1) for the whole slice; only its row moves
    ops.swap = [](int, int) {};
    static const bool bprof = qz_env_on("QZ_INK_BPROF");
    using bclk = std::chrono::steady_clock;
    double tp[5] = {}; int np = 0;
    auto lap = [&](bclk::time_point & t, int k) {
        if (!bprof) return;
        sync2();
        const auto u = bclk::now();
        tp[k] += std::chrono::duration<double, std::milli>(u - t).count();
        t = u;
    };
    ops.round = [&](std::vector<ink_bstream *> & L) {
        const int S = (int) L.size();
        auto tq = bclk::now();
        if (bprof) sync2(), tq = bclk::now(), np++;
        ink2_engine::vstream vs[VR];
        int sl[VR], rbs[VR], m1[VR];
        for (int j = 0; j < S; j++) {
            vs[j] = {L[j]->set + 1, L[j]->pos, 1, &L[j]->anchor};
            sl[j] = L[j]->set + 1; rbs[j] = j; m1[j] = 1;
        }
        E.verify_ms(vs, S);
        lap(tq, 0);
        E.commit_ms(sl, rbs, m1, S);
        lap(tq, 1);
        if (ds_on) {   // the rows into each stream's drafter context
            ds_rowmap rm{};
            rm.n = S;
            for (int j = 0; j < S; j++) { rm.p[j] = L[j]->pos; rm.k[j] = E.kv_row_slot(L[j]->set + 1, L[j]->pos); }
            DS.fill(E.vtap, 4 * D, 0, S, &rm);
        }
        lap(tq, 2);
        for (int j = 0; j < S; j++) {
            ink_bstream & b = *L[j];
            int32_t g;
            if (!b.smp) g = E.greedy_row(j);
            else {
                for (int i = 0; i < QZ_NC; i++) b.sp.tk[i].assign(E.vtkp[i] + (size_t) j * rb, E.vtkp[i] + (size_t) (j + 1) * rb);
                g = b.sp.sample_row(0);
            }
            b.tpos = b.pos; b.tn = 1;
            qz_bemit(b, &g, 1);
            b.anchor = g;
            b.pos++;
            b.rounds++;
            b.rows++;
        }
        lap(tq, 3);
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
    ops.restore = [&] {};
    std::vector<ink_bstream> B;
    ops.tag = [&] {
        int nsmp = 0;
        for (ink_bstream & b : B) nsmp += b.smp;
        return "plain, " + std::to_string(nsmp) + " sampled";
    };
    ops.room = [&, room = ops.room](ink_bstream & b) {
        auto t = bclk::now();
        const bool ok = room(b);
        if (bprof) tp[4] += std::chrono::duration<double, std::milli>(bclk::now() - t).count();
        return ok;
    };
    qz_batch_run(c, rs, n, B, ops, [&] { return abort_flag.load() != 0; });
    if (bprof && np)
        fprintf(stderr, "ink batch prof: %d rounds: verify %.2f commit %.2f fill %.2f pick %.2f room %.2f ms/round\n", np,
                tp[0] / np, tp[1] / np, tp[2] / np, tp[3] / np, tp[4] / np);
}
