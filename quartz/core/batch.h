// The batched decode's driver (docs/concurrent-serving.md), model agnostic: one batch of
// the scheduler, from 2 up to max_batch() requests, a step loop. The arch supplies the
// pieces that touch its engine (qz_batch_ops): enter, room, round, leave, swap, restore.
// ENTER: each request goes through the arch's normal generate with a capture slot set
// (the store / cache restore or its prefill, then the end state into batch slot j instead
// of decoding). RUN: rounds over the running streams, each emitting with the solo
// semantics (qz_bemit: max_new, stop ids, a refused callback), per-stream abort, the
// arch's room check (pages, context); between rounds queued batchable requests join
// (their prefill runs in pieces with rounds between: batch_tick) and exclusive work (an
// image encode) runs. A stream that ends leaves between rounds (its request completes at
// once: sched.batch_left) and the ones above it move down a slot. LEAVE: the arch commits
// the stream's pending rows and parks the sequence (the store entry a later turn binds).
// The last stream standing leaves with hand set: the arch keeps its slot, which its
// continuation adopts as the live state, and the core resumes it solo.
#pragma once

#include "arch.h"
#include "core/env.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

inline bool qz_batch_log() { static const bool on = qz_env_on("QZ_SCHED_LOG"); return on; }

// one batch stream; an arch's stream type derives from it
struct qz_bstream {
    qz_req * r = nullptr;
    int rid = 0;                      // r->id, for the log once r may be gone
    int slot = -1, set = -1;          // its batch slot (moves down as streams leave), its index in the batch
    int pos = 0, anchor = 0;          // its next round's first row and token
    int tpos = 0, tn = 0;             // its last round: rows tpos .. tpos + tn - 1
    bool end = false;
    bool done = false;                // its request completed (during an enter), the park still to come
    bool requeued = false;            // its enter found no KV pages: back in the queue (no_pages)
    bool hand = false;                // the batch's last stream, leaving to decode alone: the arch may
                                      // keep its slot as the live state instead of parking it
    int stop = 0;                     // qz_stats::stop once end
    int32_t stop_id = 0;              // the stop id that ended it (stop 1)
    std::vector<int32_t> gen;         // emitted in this batch
    int rounds = 0, rows = 0;         // rounds run, rows accepted
    int n_cached = 0;                 // its prompt rows the store gave (the arch's enter sets it)
    double enter_ms = -1;             // its enter (prefill, with the rounds run inside it)
};

// a round's accepted tokens v[0 .. na) of stream b, as qz_engine::emit_tokens emits
// them: a stop id ends it (not emitted), max_new caps it, a refused callback ends it
// after the tokens it was given
inline void qz_bemit(qz_bstream & b, const int32_t * v, int na) {
    qz_req & r = *b.r;
    int k = 0;
    while (k < na && (int) b.gen.size() + k < r.max_new) {
        bool hit = false;
        for (int32_t sd : r.stop) if (v[k] == sd) { hit = true; break; }
        if (hit) { b.end = true; b.stop = 1; b.stop_id = v[k]; break; }
        k++;
    }
    if (k > 0) {
        b.gen.insert(b.gen.end(), v, v + k);
        if (r.cb && !r.cb(r.user, v, k)) {
            if (r.cut) b.gen.resize(b.gen.size() - (k - r.cut));
            b.end = true;
            b.stop = 3;
        }
    }
    if (!b.end && (int) b.gen.size() >= r.max_new) { b.end = true; b.stop = 0; }
}

// the request's continuation through the arch's generate, as the scheduler runs it
// (the arch's capture slot set by the caller), images included: its stats in st, its rc. No sampler: the
// capture ends before the first pick, and the batch samples a stream with its own chain
inline int qz_batch_generate(qz_ctx * c, qz_req & r, qz_stats & st) {
    c->owner_req = r.owner;
    c->req_slice = r.slice;
    c->req_id = r.id;
    c->req_emitted = (int) r.emitted.size();
    return c->generate(r.prompt.data(), r.n_prompt, r.images.empty() ? nullptr : r.images.data(), r.n_images, r.max_new,
                       r.stop.empty() ? nullptr : r.stop.data(), r.n_stop, r.cb, r.user, &st, nullptr);
}

template <class S> struct qz_batch_ops {
    // request b.r (b.set its index in the batch) into batch slot j: true when it runs in the batch, else its result
    // is in b.stop, r.st and r.rc (a prefill abort, stop or failure)
    std::function<bool(S & b, int j)> enter;
    std::function<void()> begin;                       // after the enters (optional)
    std::function<bool(S & b)> room;                   // its next round fits (pages, context); false: it leaves (stop 5) and continues solo
    std::function<bool()> no_pages;                    // the last enter failed for want of KV pages (optional): the
                                                       // request goes back to the queue and runs alone after the batch
    std::function<void(std::vector<S *> & L)> round;   // one round of the running streams, L[j] in slot j
    int min_round = 1;                                 // the fewest streams round() takes (a tick with fewer runs none)
    std::function<void(S & b)> leave;                  // commit, park, free its slot
    std::function<void(int a, int b)> swap;            // slots a and b trade their state
    std::function<void()> restore;                     // the engine as the solo path left it
    std::function<std::string()> tag;                  // the log line's kind ("mtp, 1 sampled")
    std::function<std::string()> prof;                 // QZ_SCHED_LOG: the arch's round breakdown (optional)
};

// one batch: B holds a default stream per request
template <class S>
void qz_batch_run(qz_ctx * c, qz_req * const * rs, int n, std::vector<S> & B, const qz_batch_ops<S> & ops,
                  const std::function<bool()> & aborted) {
    using clk = std::chrono::steady_clock;
    const auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = clk::now();
    for (int k = 0; k < n; k++) { memset(&rs[k]->st, 0, sizeof(qz_stats)); rs[k]->rc = 0; }
    const int mb = std::max(n, c->max_batch());
    B.clear();
    B.reserve(mb + 64);   // joiners append: L keeps pointers into B, so no reallocation
    B.assign(n, S{});
    std::vector<S *> L;   // the running streams, L[j] in slot j
    int joined = 0;
    int rounds = 0, ticks = 0;
    double rd_ms = 0;   // inside ops.round
    clk::time_point t1 = t0;   // the enters' end
    // a stream's result as its generate fills it (st, rc), at its leave
    double lv_ms = 0;
    auto fill = [&](S & b) {
        qz_req & r = *b.r;
        qz_stats & o = r.st;
        o.prefill_ms = b.enter_ms >= 0 ? b.enter_ms : ms(t0, t1) / n;
        o.n_cached = b.n_cached;
        o.decode_ms = ms(t1, clk::now()) - lv_ms;
        o.n_prompt = r.n_prompt;
        o.n_gen = (int) b.gen.size();
        o.decode_cycles = b.rounds;
        o.decode_tok = b.rows;
        o.stop = b.stop;
        o.dspine = false;
        r.rc = b.stop == -1 ? -1 : 0;
    };
    // a round during an enter (the arch's prefill calls it between its pieces) of the
    // running streams that have not ended; false when none runs. One that ends here
    // completes at once (its request held alive, sched.batch_left hold) and parks after
    // the enter; one out of room (stop 5) leaves after the enter as a whole
    auto tick = [&]() -> bool {
        std::vector<S *> R;
        const bool ab = aborted();
        for (S * b : L) {
            if (b->end) continue;
            if (b->r->abort || ab) { b->end = true; b->stop = 2; continue; }
            if (!ops.room(*b)) { b->end = true; b->stop = 5; continue; }
            R.push_back(b);
        }
        for (S * b : L)
            if (b->end && !b->done && b->stop != 5) { fill(*b); b->done = true; c->sched.batch_left(b->r, true); }
        if (R.empty() || (int) R.size() < ops.min_round) return false;
        const auto r0 = clk::now();
        ops.round(R);
        rd_ms += ms(r0, clk::now());
        rounds++;
        ticks++;
        for (S * b : R)
            if (b->end && b->stop != 5) { fill(*b); b->done = true; c->sched.batch_left(b->r, true); }
        return true;
    };
    auto enter = [&](S & b, int j) {
        c->batch_tick = tick;
        c->enter_abort = &b.r->abort;
        const auto e0 = clk::now();
        const bool ok = ops.enter(b, j);
        b.enter_ms = ms(e0, clk::now());
        c->enter_abort = nullptr;
        c->batch_tick = nullptr;
        return ok;
    };
    // ENTER: requests that decode first (a continuation is cheap), then those still in
    // their prefill (new ones, or one that stopped before its first token), whose prefill
    // then runs with the others already decoding (batch_tick)
    std::vector<int> order;
    for (int pass = 0; pass < 2; pass++)
        for (int k = 0; k < n; k++)
            if ((rs[k]->slice > 0 && !rs[k]->emitted.empty()) == (pass == 0)) order.push_back(k);
    for (int k : order) {
        S & b = B[k];
        qz_req & r = *rs[k];
        b.r = &r;
        b.rid = r.id;
        if (r.abort) { b.stop = 2; r.st.stop = 2; continue; }
        const int j = (int) L.size();
        b.set = k;
        if (!enter(b, j)) {
            b.set = -1;
            if (!r.abort && ops.no_pages && ops.no_pages()) { b.requeued = true; c->sched.batch_requeue(&r); }
            continue;
        }
        b.slot = j;
        L.push_back(&b);
    }
    if (ops.begin) ops.begin();
    t1 = clk::now();
    // leaves every ended stream (its request completes, or continues, right then); the
    // streams above move down a slot
    auto drop_ended = [&] {
        const auto a = clk::now();
        for (size_t j = 0; j < L.size();) {
            if (!L[j]->end) { j++; continue; }
            ops.leave(*L[j]);
            if (L[j]->done) c->sched.batch_release(L[j]->r);   // completed during an enter
            else { fill(*L[j]); c->sched.batch_left(L[j]->r); }
            for (size_t k = j + 1; k < L.size(); k++) {
                ops.swap((int) k - 1, (int) k);
                L[k]->slot = (int) k - 1;
            }
            L.erase(L.begin() + j);
        }
        lv_ms += ms(a, clk::now());
    };
    // between rounds: queued batchable requests join while slots are free (continuous
    // batching). A joiner takes a batch index no running stream uses; one whose enter
    // fails (a prefill abort or failure) ends at once.
    auto join = [&] {
        if ((int) L.size() >= mb || B.size() + mb > B.capacity()) return;
        const std::vector<qz_req *> J = c->sched.take_joiners(mb - (int) L.size());
        if (J.empty()) return;
        for (qz_req * rp : J) {
            memset(&rp->st, 0, sizeof(qz_stats));
            rp->rc = 0;
            B.emplace_back();
            S & b = B.back();
            b.r = rp;
            b.rid = rp->id;
            int set = 0;
            for (bool used = true; used; ) {
                used = false;
                for (S * x : L) if (x->set == set) { used = true; set++; break; }
            }
            b.set = set;
            if (rp->abort || !enter(b, (int) L.size())) {
                b.set = -1;
                if (rp->abort) { rp->st.stop = 2; rp->rc = 0; }
                else if (ops.no_pages && ops.no_pages()) { b.requeued = true; c->sched.batch_requeue(rp); continue; }
                c->sched.batch_left(rp);
                continue;
            }
            b.slot = (int) L.size();
            L.push_back(&b);
            joined++;
        }
        if (ops.begin) ops.begin();
    };
    // RUN
    for (;;) {
        // a stream out of room (pages, context) leaves with stop 5 and continues solo
        const bool ab = aborted();
        for (S * b : L) {
            if (b->r->abort || ab) { b->end = true; b->stop = 2; }
            else if (!ops.room(*b)) { b->end = true; b->stop = 5; }
        }
        drop_ended();
        c->sched.run_fns();   // an image encode between rounds
        if (!ab) {
            join();
            drop_ended();   // a stream can end in a joiner's prefill ticks (completed there:
                            // its caller may be gone), it must not run another round
        }
        if (L.size() < 2) break;
        const auto r0 = clk::now();
        ops.round(L);
        rd_ms += ms(r0, clk::now());
        rounds++;
    }
    // the last stream (or none) continues solo, from its slot (hand)
    for (S * b : L) { b->end = true; b->stop = 5; b->hand = L.size() == 1 && !aborted(); }
    drop_ended();
    ops.restore();
    const auto t2 = clk::now();
    const double run_ms = ms(t1, t2) - lv_ms;
    int ntok = 0;
    for (S & b : B)   // the joined ones were filled and ended at their leave
        if (b.set >= 0) ntok += (int) b.gen.size();
    if (qz_batch_log()) {
        fprintf(stderr, "qz_sched: batch S=%d%s (%s) ids", n,
                joined ? (std::string("+") + std::to_string(joined) + " joined").c_str() : "",
                ops.tag ? ops.tag().c_str() : "");
        for (S & b : B) fprintf(stderr, " %d", b.rid);
        fprintf(stderr, ": enter %.1f ms, %d rounds (%d in enters), tokens", ms(t0, t1), rounds, ticks);
        for (S & b : B) {
            if (b.requeued) { fprintf(stderr, " requeued"); continue; }
            fprintf(stderr, " %d(%.2f/rnd, stop %d)", (int) b.gen.size(),
                    b.rounds ? (double) b.rows / b.rounds : 0.0, b.stop);
        }
        // rounds also run inside the enters (a joiner's prefill): the rate counts the
        // whole batch, the ms per round only the run's own rounds
        const double all_ms = ms(t0, t2) - lv_ms;
        const int run_rounds = rounds - ticks;
        fprintf(stderr, ", run %.1f ms (%.1f t/s over the batch; %.2f ms/rnd, %.2f in round%s), leave %.1f ms\n", run_ms,
                all_ms > 0 ? ntok * 1000.0 / all_ms : 0.0, run_rounds ? run_ms / run_rounds : 0.0, rounds ? rd_ms / rounds : 0.0,
                ops.prof ? ops.prof().c_str() : "", lv_ms);
    }
}
