// The request glue around the sequence store and the prefix cache, shared by the archs:
// the write window (the rows a request maps on private pages up front and the decode
// grows as it reaches them), and the bookkeeping around qz_seq_resident - the request's
// start (the resident swap-out, the resets, the owner, the swap-in) and its yield (the
// slice snapshot chain). The arch keeps its commit_tail (its pending rows' flush and the
// decode-end snapshot) and runs it inside qz_seq_yield.
#pragma once

#include "core/seq_store.h"   // qz_seq_store, qz_pcache
#include "core/seq_swap.h"    // qz_seq_swap_out/in, qz_seq_swap_hooks, qz_seq_resident

#include <functional>
#include <string>
#include <vector>

// The request's write window (phase 2): the rows it writes go on pages private to the
// live table - the prompt and a first stretch of the decode up front (through wend),
// the rest in stretches of 2048 as the decode reaches it, up to wmax. over: the
// drafts' overshoot past max_new (the cycle's overhang, the verify round's rows).
struct qz_seq_window {
    int wend = 0, wmax = 0;
    void init(int P, int max_new, int over, int max_ctx) {
        wmax = std::min(P + max_new + over, max_ctx) - 1;
        wend = std::min(P + 1024, wmax);
    }
    // The once-per-request mapping (mapped): the rows from a on - the prompt's first
    // chunk, or P - 1 when the whole prompt was cached - go on private pages through
    // wend. False: out of pages.
    bool map(qz_seq_store & seq, bool & mapped, int a) {
        if (mapped) return true;
        seq.live_rows = a;
        if (!seq.ensure(a, wend)) return false;
        seq.commit();
        mapped = true;
        return true;
    }
    // The next stretch when the decode at pos reaches for the window's end: margin is
    // the rows past pos it will touch (the cycle's overhang, the verify round's rows
    // and its margin); it grows once pos + margin > wend. False: out of pages; true
    // also when the window covers it, wend is wmax, or the pool is off.
    bool grow(qz_seq_store & seq, int pos, int margin) {
        if (!seq.npg || pos + margin <= wend || wend >= wmax) return true;
        const int to = std::min(wend + 2048, wmax);
        if (!seq.ensure(wend + 1, to)) return false;
        seq.commit();
        wend = to;
        return true;
    }
};

// The request's start: the resident sequence goes to the store first (qz_seq_swap_out
// reads res as the previous request left it: live_ok, yielded, req), then the resets -
// the arena is about to be overwritten, so the live state is stale (live_ok) and this
// request owns the engine (req).
inline void qz_seq_begin(qz_seq_store & seq, qz_pcache & pc, const qz_seq_swap_hooks & hk,
                         qz_seq_resident & res, const std::vector<uint64_t> & k, int req_id) {
    qz_seq_swap_out(seq, pc, hk, res, k);
    res.live_ok = false;
    res.yielded = false;
    res.req = req_id;
}

// The owner of this request's snapshots (0c: the server's session id, else the prompt
// through the end of the second message), then the deepest stored history back if it
// beats the resident snapshots.
inline void qz_seq_enter(qz_seq_store & seq, qz_pcache & pc, const qz_seq_swap_hooks & hk,
                         const std::vector<uint64_t> & k, int P, const std::string & owner_req) {
    pc.owner = owner_req.empty() ? qz_pcache::owner_of(k, hk.boundary)
                                 : qz_pcache::owner_hash(owner_req.data(), owner_req.size());
    qz_seq_swap_in(seq, pc, hk, k, P);
}

// The yield's bookkeeping around the arch's commit_tail (its pending rows' flush and
// the decode-end snapshot, which it keeps): the request's previous yield snapshot is
// forgotten first - its slot frees for the one about to be taken - and when the commit
// claims one, y_prev points at its row and the live state sits at the claim row
// (live_ok). None: y_prev -1, and the resume recomputes from the deepest surviving
// snapshot. Returns whether the commit took it.
inline bool qz_seq_yield(qz_pcache & pc, qz_seq_resident & res, const std::function<bool()> & commit) {
    res.yielded = true;
    if (res.y_prev >= 0) pc.forget_owned(res.y_prev, pc.owner);
    const bool ok = commit();
    res.y_prev = ok ? (int) pc.keys.size() - 1 : -1;
    res.live_ok = ok;
    return ok;
}
