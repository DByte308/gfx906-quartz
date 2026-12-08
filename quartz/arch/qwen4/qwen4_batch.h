// Continuous batched decode for 2 .. Q4_BMAX (4) concurrent Qwen4 requests on the core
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

void q4_ctx::decode_batch(qz_req * const * rs, int n) {
    q4_ctx * c = this;
    qz_batch_ops<q4_bstream> ops;

    ops.enter = [&](q4_bstream & b, int j) {
        (void) j;
        qz_req & r = *b.r;
        batch_cap = b.set;
        qz_stats st = {};
        const int rc = qz_batch_generate(c, r, st);
        batch_cap = -1;
        if (rc || !bs[b.set].on) {
            b.stop = st.stop;
            r.st = st;
            r.rc = rc;
            if (rc) r.nb = true;
            if (bs[b.set].on) clear_slot(b.set);
            return false;
        }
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

    ops.round = [&](std::vector<q4_bstream *> & L) {
        const int S = (int) L.size();
        int slots[Q4_BMAX], vtoks[Q4_BMAX], poses[Q4_BMAX], prev1[Q4_BMAX], prev2[Q4_BMAX];
        bool any_smp = false;
        for (int j = 0; j < S; ++j) {
            q4_bstream & b = *L[j];
            slots[j] = b.set;
            vtoks[j] = b.anchor;
            poses[j] = b.pos;
            prev1[j] = b.prev1;
            prev2[j] = b.prev2;
            if (b.smp) any_smp = true;
        }
        if (engine.use_mtp) {
            for (int j = 0; j < S; ++j) {
                q4_bstream & b = *L[j];
                if ((int) b.hist_toks.size() >= Q4_BRHIST) flush_slot_mtp(b);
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
        int best_toks[Q4_BMAX] = {};
        engine.batch_step(S, slots, vtoks, poses, prev1, prev2, any_smp ? nullptr : best_toks);
        if (engine.use_mtp) {
            for (int j = 0; j < S; ++j) {
                const int sl = slots[j];
                for (int lc = 0; lc < 2; ++lc) {
                    const int card = Q4_HEAD0 + lc;
                    engine.on(card);
                    QR_CHECK(hipMemcpyAsync(engine.Y[card].slot_mtp_h[sl],
                                            engine.Y[card].rows[j].R,
                                            HCD * sizeof(float), hipMemcpyDeviceToDevice, 0));
                }
            }
        }
        int32_t picks[Q4_BMAX] = {};
        if (any_smp) {
            for (int j = 0; j < S; ++j)
                picks[j] = L[j]->smp ? sample(L[j]->sp, j) : engine.best_token(j);
        } else {
            for (int j = 0; j < S; ++j) picks[j] = best_toks[j];
        }
        for (int j = 0; j < S; ++j) {
            q4_bstream & b = *L[j];
            qz_bemit(b, &picks[j], 1);
            b.tpos = b.pos;
            b.tn = 1;
            b.prev2 = b.prev1;
            b.prev1 = b.anchor;
            b.anchor = picks[j];
            b.pos += 1;
            b.rounds++;
            b.rows += 1;
        }
    };

    ops.leave = [&](q4_bstream & b) {
        qz_req & r = *b.r;
        const int sl = b.set;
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
            const bool saved = qz_seq_park(seq, swap_hk, r.prompt, r.owner, r.id, b.gen, b.stop, b.stop_id,
                                           can, bs[sl].tab,
                                           [&](int i, void * dst) {
                QR_CHECK(hipSetDevice(qz_dev_of(i)));
                const size_t rb = QR_RECURRENT * sizeof(float);
                const size_t hb = engine.use_mtp ? HCD * sizeof(float) : 0;
                char * hd = (char *) dst;
                QR_CHECK(hipMemcpyAsync(hd, engine.Y[i].slot_recr[sl], rb,
                                        hipMemcpyDeviceToHost, engine.P[i].st));
                if (engine.use_mtp) {
                    if (q4_owns_head(i))
                        QR_CHECK(hipMemcpyAsync(hd + rb, engine.Y[i].slot_mtp_h[sl], hb,
                                                hipMemcpyDeviceToHost, engine.P[i].st));
                    else
                        memset(hd + rb, 0, hb);
                }
                if (round_dev[0]) memset(hd + rb + hb, 0, sizeof(q4_round_hdr));
                QR_CHECK(hipStreamSynchronize(engine.P[i].st));
            });
            if (!saved && qz_batch_log()) {
                qz_stamp(stderr);
                fprintf(stderr, "qz_sched: qwen4 batch id %d not parked (claim %d, pos %d)\n", r.id, f, b.pos);
            }
        }
        clear_slot(sl);
    };

    ops.restore = [&] { sync_prefill(); };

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
        for (int k = 0; k < n; ++k) {
            if (!rs[k]->bend) { rs[k]->rc = -1; rs[k]->st.stop = -1; }
        }
    }
}
