// The batched decode's driver (docs/concurrent-serving.md), model agnostic: one batch slice
// of the scheduler for 2 .. max_batch() requests. The arch supplies the pieces that touch
// its engine (qz_batch_ops): enter, room, round, leave, move, restore.
// ENTER: each request's continuation goes through the arch's normal generate with a
// capture slot set (the store / cache restore, the prompt's last rows, then the end state
// into batch slot j instead of decoding). RUN: rounds over the running streams, each
// emitting with the solo semantics (qz_bemit: max_new, stop ids, a refused callback),
// per-stream abort, a yield after the first round, the arch's room check (pages, context).
// A stream that ends leaves between rounds (its request completes at once:
// sched.batch_left) and the ones above it move down a slot. LEAVE: the arch commits the
// stream's pending rows and parks the sequence (the store entry a later solo or batched
// resume binds). The last stream standing yields: the core resumes it solo.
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
    int slot = -1, set = -1;          // its batch slot (moves down as streams leave), its index in the slice
    int pos = 0, anchor = 0;          // its next round's first row and token
    int tpos = 0, tn = 0;             // its last round: rows tpos .. tpos + tn - 1
    bool end = false;
    int stop = 0;                     // qz_stats::stop once end
    int32_t stop_id = 0;              // the stop id that ended it (stop 1)
    std::vector<int32_t> gen;         // emitted this slice
    int rounds = 0, rows = 0;         // rounds run, rows accepted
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
        if (r.cb && !r.cb(r.user, v, k)) { b.end = true; b.stop = 3; }
    }
    if (!b.end && (int) b.gen.size() >= r.max_new) { b.end = true; b.stop = 0; }
}

// the request's continuation through the arch's generate, as the scheduler runs it
// (the arch's capture slot set by the caller): its stats in st, its rc. No sampler: the
// capture ends before the first pick, and the batch samples a stream with its own chain
inline int qz_batch_generate(qz_ctx * c, qz_req & r, qz_stats & st) {
    c->owner_req = r.owner;
    c->req_slice = r.slice;
    c->req_id = r.id;
    c->req_emitted = (int) r.emitted.size();
    return c->generate(r.prompt.data(), r.n_prompt, nullptr, 0, r.max_new,
                       r.stop.empty() ? nullptr : r.stop.data(), r.n_stop, r.cb, r.user, &st, nullptr);
}

template <class S> struct qz_batch_ops {
    // request b.r (b.set its index in the slice) into batch slot j: true when it runs in the batch, else its slice result
    // is in b.stop, r.st and r.rc (a prefill abort, yield or failure)
    std::function<bool(S & b, int j)> enter;
    std::function<void()> begin;                       // after the enters (optional)
    std::function<bool(S & b)> room;                   // its next round fits (pages, context); false: it yields
    std::function<void(std::vector<S *> & L)> round;   // one round of the running streams, L[j] in slot j
    std::function<void(S & b)> leave;                  // commit, park, free its slot
    std::function<void(int a, int b)> swap;            // slots a and b trade their state
    std::function<void()> restore;                     // the engine as the solo path left it
    std::function<std::string()> tag;                  // the log line's kind ("mtp, 1 sampled")
    // continuous batching (QZ_SCHED_CONT): the arch can enter a request between rounds,
    // into the free batch slot b.set, after begin() already ran (begin runs again after it)
    bool can_join = false;
    std::function<std::string()> prof;                 // QZ_SCHED_LOG: the arch's round breakdown (optional)
};

// one batch slice: B holds a default stream per request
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
    // ENTER
    for (int k = 0; k < n; k++) {
        S & b = B[k];
        qz_req & r = *rs[k];
        b.r = &r;
        if (r.abort) { b.stop = 2; r.st.stop = 2; continue; }
        const int j = (int) L.size();
        b.set = k;
        if (!ops.enter(b, j)) { b.set = -1; continue; }
        b.slot = j;
        L.push_back(&b);
    }
    if (ops.begin) ops.begin();
    const auto t1 = clk::now();
    // a stream's result as its generate fills it (st, rc), at its leave
    double lv_ms = 0;
    auto fill = [&](S & b) {
        qz_req & r = *b.r;
        qz_stats & o = r.st;
        o.prefill_ms = ms(t0, t1) / n;
        o.decode_ms = ms(t1, clk::now()) - lv_ms;
        o.n_prompt = r.n_prompt;
        o.n_gen = (int) b.gen.size();
        o.decode_cycles = b.rounds;
        o.decode_tok = b.rows;
        o.stop = b.stop;
        o.dspine = false;
        r.rc = b.stop == -1 ? -1 : 0;
    };
    // leaves every ended stream (its request's slice ends right then); the streams above
    // move down a slot
    auto drop_ended = [&] {
        const auto a = clk::now();
        for (size_t j = 0; j < L.size();) {
            if (!L[j]->end) { j++; continue; }
            ops.leave(*L[j]);
            fill(*L[j]);
            c->sched.batch_left(L[j]->r);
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
    // fails (a prefill abort or yield) ends its slice at once.
    auto join = [&] {
        if (!ops.can_join || (int) L.size() >= mb || B.size() + mb > B.capacity()) return;
        const std::vector<qz_req *> J = c->sched.take_joiners(mb - (int) L.size());
        if (J.empty()) return;
        for (qz_req * rp : J) {
            memset(&rp->st, 0, sizeof(qz_stats));
            rp->rc = 0;
            B.emplace_back();
            S & b = B.back();
            b.r = rp;
            int set = 0;
            for (bool used = true; used; ) {
                used = false;
                for (S * x : L) if (x->set == set) { used = true; set++; break; }
            }
            b.set = set;
            if (rp->abort || !ops.enter(b, (int) L.size())) {
                b.set = -1;
                if (rp->abort) { rp->st.stop = 2; rp->rc = 0; }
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
    int rounds = 0;
    double rd_ms = 0;   // inside ops.round
    for (;;) {
        // a yield ends the slice after its first round at the earliest: a batch slice that
        // made no progress would come straight back (the members stay batchable)
        const bool ab = aborted(), yl = rounds > 0 && c->yield_flag.load() != 0;
        for (S * b : L) {
            if (b->r->abort || ab) { b->end = true; b->stop = 2; }
            else if (yl || !ops.room(*b)) { b->end = true; b->stop = 5; }
        }
        drop_ended();
        if (!ab && !(rounds > 0 && c->yield_flag.load() != 0)) join();
        if (L.size() < 2) break;
        const auto r0 = clk::now();
        ops.round(L);
        rd_ms += ms(r0, clk::now());
        rounds++;
    }
    // the last stream (or none): a yield, the core resumes it solo
    for (S * b : L) { b->end = true; b->stop = 5; }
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
        for (S & b : B) fprintf(stderr, " %d", b.r->id);
        fprintf(stderr, ": enter %.1f ms, %d rounds, tokens", ms(t0, t1), rounds);
        for (S & b : B) fprintf(stderr, " %d(%.2f/rnd, stop %d)", (int) b.gen.size(),
                                b.rounds ? (double) b.rows / b.rounds : 0.0, b.stop);
        fprintf(stderr, ", run %.1f ms (%.1f t/s; %.2f ms/rnd, %.2f in round%s), leave %.1f ms\n", run_ms,
                run_ms > 0 ? ntok * 1000.0 / run_ms : 0.0, rounds ? run_ms / rounds : 0.0, rounds ? rd_ms / rounds : 0.0,
                ops.prof ? ops.prof().c_str() : "", lv_ms);
    }
}
