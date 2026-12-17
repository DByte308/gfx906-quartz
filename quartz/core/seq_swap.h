// The swap policy around the sequence store (kv sessions phase 1-2), shared by the archs:
// which resident sequence is saved when a new request takes the engine (qz_seq_swap_out),
// which stored entry a prompt restores and at which restore point (qz_seq_swap_in), and
// how a batched stream's sequence parks from its slot at its leave (qz_seq_park).
// qz_seq_store's own algorithms (eviction, pages, ensure) stay in core/seq_store.h; the
// arch supplies the policy's model pieces through qz_seq_swap_hooks.
#pragma once

#include "core/seq_store.h"   // qz_seq_store, qz_pcache

#include <functional>
#include <string>
#include <vector>

// the resident sequence's status: the previous request that ran on the engine, the
// swap-out's input (the fields the archs kept one by one)
struct qz_seq_resident {
    bool live_ok = false;      // its live state sits at pc.keys' claim row (commit_tail ran)
    bool yielded = false;      // it yielded and will resume (always park it)
    int req = 0;               // its request id (seq_store entry::req)
    int y_prev = -1;           // this request's previous yield snapshot's pos
};

// the model's pieces of the swap policy
struct qz_seq_swap_hooks {
    // the message-boundary token: the owner tag's cut and the siblings' head restore point
    int32_t boundary = 0;
    // a host entry is loaded only this many rows past the resident match; below it the
    // prefill recomputes (cheaper, but its rows differ in the last bits from the decode's)
    int min_host_rows = 256;
    // image sequences go to the store and come back: the arch keys an image row by its
    // image's content (bit 63 set, never a token id) and rebuilds the image rope at the
    // resume (qwen4). Off: a sequence with image rows is neither saved nor restored
    bool images = false;
    // a snapshot / claim position still holds its state in the engine (a sliding-window
    // ring may have lost it); null: every position (qwen35)
    std::function<bool(int)> valid;
    // the entry's blob at restore point pos (the entry block's per-card base for that
    // point) into the pcache slot sn and the engine: qwen35 copies its two blobs host to
    // host, inkling2 the conv history and the SWA window back into the rings
    std::function<void(int c, const char * blob, int pos, qz_pcache::slot & sn)> restore_blob;
    // after the blobs: sync and bookkeeping (null: the blobs went to the slot, host to host)
    std::function<void(int pos)> restored;
};

// The phase 1 swap-out: the resident sequence (pc.keys, the previous request) is saved
// whole into the store before this request overwrites its rows from the divergence down.
// Skipped when the store is off, the resident is empty or carries image rows, or the new
// prompt keeps the resident's whole history (a continuation).
inline void qz_seq_swap_out(qz_seq_store & seq, qz_pcache & pc, const qz_seq_swap_hooks & hk,
                            const qz_seq_resident & res, const std::vector<uint64_t> & k) {
    if (!seq.on || pc.keys.empty()) return;
    if (!hk.images)
        for (uint64_t x : pc.keys)
            if (x >> 63) return;                // image rows are not stored
    const int d = qz_seq_store::lcp(pc.keys, k);
    // a yield mid-prefill: the resident's chunks up to its deepest snapshot are the
    // progress its resume starts from. Saved even when the next prompt extends every
    // row of it (a sibling with the same head): that prompt runs past the snapshot,
    // the sibling's own entries keep no restore point there, and the resume would
    // prefill those chunks again.
    const bool pf_yield = res.yielded && !res.live_ok;
    seq.cur_req = res.req;
    seq.cur_pf = pf_yield;
    // too little of its own to be worth a save, unless it yielded: it resumes for
    // sure, and a lost snapshot means its whole prefill again
    seq.min_rows = pf_yield ? 0 : res.yielded ? 1 : 256;
    if (!pf_yield && (int) pc.keys.size() - 1 - d < seq.min_rows) return;
    // An identical history already stored is kept only when this request saved it. Another
    // request's entry (a sibling with the same prompt, decoding greedily to the same row)
    // does not resume this one exactly: binding it in place of the request's own state
    // changed greedy output a few rounds after the resume. Replace it instead.
    for (auto & e : seq.entries)
        if (e.keys == pc.keys) {
            if (e.req == res.req) return;
            seq.evict(e);
            break;
        }
    // the saves below read pcache slots host to host: their snapshot copies must be done
    if (pc.settle() && qz_env_on("QZ_SCHED_LOG")) {
        qz_stamp(stderr);
        fprintf(stderr, "kv: swap-out waited for a snapshot copy in flight\n");
    }
    // a yielded resident resumes: a continuation, whether it yielded in decode
    // (live_ok) or at a prefill chunk (its deepest snapshot below)
    const int hint = res.yielded ? qz_seq_store::HINT_CONT
                   : res.live_ok ? qz_seq_store::HINT_DONE : qz_seq_store::HINT_ABORT;
    if (res.live_ok) {
        const int claim = (int) pc.keys.size() - 1;
        if (hk.valid && !hk.valid(claim)) return;   // the blob's window must still be there
        // the deepest prompt snapshot below the claim, the entry's second restore point
        const qz_pcache::slot * s2 = nullptr;
        for (const auto & x : pc.slots)
            if (x.pos >= d + 256 && x.pos < claim && (!hk.valid || hk.valid(x.pos)) &&
                (!s2 || x.pos > s2->pos)) s2 = &x;
        // the third: the shallowest snapshot past the divergence at a message start, the
        // end of the messages this request shares with its siblings when it is a subagent
        // (the rows past it are its own task), where a new sibling restores
        const qz_pcache::slot * s3 = nullptr;
        for (const auto & x : pc.slots)
            if (x.pos > d && x.pos < (s2 ? s2->pos : claim) && (int32_t) pc.keys[x.pos] == hk.boundary &&
                (!hk.valid || hk.valid(x.pos)) && (!s3 || x.pos < s3->pos)) s3 = &x;
        seq.save_live(pc.keys, pc.owner, hint, d, s2, &pc.blobs, s3);
        return;
    }
    // an unclean end (abort, refused callback): the live state is mid-decode, so the
    // deepest surviving snapshot is the state to keep and the keys stop at its row
    qz_pcache::slot * sn = nullptr;
    for (auto & x : pc.slots)
        if (x.pos >= 0 && (!hk.valid || hk.valid(x.pos)) && (!sn || x.pos > sn->pos)) sn = &x;
    if (!sn) return;
    if (pf_yield) {
        if (sn->pos <= 0) return;
        for (const auto & e : seq.entries)   // an entry ending at this snapshot is stored
            if (e.claim == sn->pos && qz_seq_store::lcp(e.keys, pc.keys) >= sn->pos + 1) return;
    }
    seq.save_slot(pc.keys, pc.owner, hint, pf_yield ? std::min(d, sn->pos) : d, *sn, pc.blobs);
}

// The phase 1 swap-in: a store entry whose whole history is a prefix of this prompt
// restores deeper than the resident snapshots can. The entry's rows past the
// divergence with the resident go back into the arena, its blob into a pcache slot
// at its claim row (pc.prefill's match then restores it like any snapshot, with the
// same rings and control-word reset), and the drafter's ring rows past the
// divergence are dropped so its window starts partial. True when the swap ran.
inline bool qz_seq_swap_in(qz_seq_store & seq, qz_pcache & pc, const qz_seq_swap_hooks & hk,
                          const std::vector<uint64_t> & k, int P) {
    if (!seq.on || seq.entries.empty()) return false;
    if (!hk.images)
        for (uint64_t x : k)
            if (x >> 63) return false;           // no image restore
    // today's best: the deepest resident snapshot that matches this prompt. match
    // also drops the snapshots this prompt invalidates, which pc.prefill would do
    // anyway, and re-running it there changes nothing.
    qz_pcache::slot * rs = pc.keys.empty() ? nullptr : pc.match(k, P, hk.valid);
    const int s_res = rs ? rs->pos : -1;
    // per entry the deepest restore point this prompt allows: the claim when the prompt
    // extends the whole history, else the prompt snapshot pos2 when it extends keys[0..pos2],
    // else the siblings' head pos3 when it extends keys[0..pos3]
    qz_seq_store::entry * best = nullptr;
    int bs = 0, bpos = -1, bw = 1;
    for (auto & e : seq.entries) {
        const int L = qz_seq_store::lcp(e.keys, k);
        int pos = -1, w = 1;
        if (L == (int) e.keys.size()) pos = e.claim;
        else if (e.pos2 >= 0 && L >= e.pos2 + 1) { pos = e.pos2; w = 2; }
        else if (e.pos3 >= 0 && L >= e.pos3 + 1) { pos = e.pos3; w = 3; }
        if (pos < 0 || pos > P - 1) continue;
        const int s = qz_seq_store::lcp(e.keys, pc.keys);   // rows the arena still holds
        if (e.vpg.empty() && (s >> 6) < e.pg0) continue;   // the arena misses rows below the entry's first page
        // the swap must save rows. A VRAM bind is a table swap (~8 ms), cheaper than any
        // recompute, and exact: a recompute goes through the batched prefill, whose rows
        // differ in the last bits from the decode's, so a yielded or batched sequence
        // (a yield or a batch) would not resume equal to its solo run at a near-tie.
        if (pos - s_res < (e.vpg.empty() ? hk.min_host_rows : 1)) continue;
        if (!best || pos > bpos) { best = &e; bs = s; bpos = pos; bw = w; }
    }
    if (!best) return false;
    const auto t0 = std::chrono::steady_clock::now();
    size_t bytes = 0;
    const bool vram = !best->vpg.empty();
    // a page-out during the load sees the live table as holding rows below bs only
    seq.live_rows = std::min(seq.live_rows.load(std::memory_order_relaxed), bs);
    if (vram) seq.bind_entry(*best, bpos >> 6);
    else seq.load_pages(*best, bs, &bytes);
    seq.live_rows = bpos + 1;
    pc.keys.assign(best->keys.begin(), best->keys.begin() + bpos + 1);
    pc.forget_past(bs);       // the resident's snapshots past the divergence died with its rows
    qz_pcache::slot * sn = pc.pick(bpos);
    // the blob goes into sn host to host: no snapshot copy may still be using its buffers
    if (pc.settle() && qz_env_on("QZ_SCHED_LOG")) {
        qz_stamp(stderr);
        fprintf(stderr, "kv: swap-in waited for a snapshot copy in flight\n");
    }
    for (int c = 0; c < seq.ncard; c++)
        hk.restore_blob(c, (const char *) (bw == 3 ? seq.entry_blob3(*best, c) :
                                           bw == 2 ? seq.entry_blob2(*best, c) : seq.entry_blob(*best, c)),
                        bpos, *sn);
    if (hk.restored) hk.restored(bpos);   // sync before the block may go (an eviction)
    sn->pos = bpos;
    sn->owner = best->owner;
    sn->use = ++pc.clock;
    seq.h.invalidate_drafter(bs);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    size_t bb = 0;
    for (int c = 0; c < seq.ncard; c++) bb += seq.h.blob_bytes(c);
    qz_stamp(stderr);
    fprintf(stderr, "kv: %s %06lx rows %d..%d%s %.0f MB %.1f ms (resident match was %d)\n",
            vram ? "bind" : "load", best->owner & 0xffffff, bs, bpos, bw == 3 ? " (shared head)" : bw == 2 ? " (prompt snapshot)" : "",
            (bytes + bb) / 1e6, ms, s_res);
    return true;
}

// The batch slice's LEAVE park: the stream's keys through the claim row (the prompt, the
// emitted tokens and the stop id), the owner tag as the arch's run path takes it, the
// finish hint and the slot's page references into a store entry, whose blob put_blob
// writes per card. `can`: the arch's guard (its slot holds the claim whole); on true the
// entry owns the references through the claim and the moved table entries clear, on
// false the slot keeps them and the arch logs. The keys are the prompt's tokens: batched
// requests are text only (batchable).
inline bool qz_seq_park(qz_seq_store & seq, const qz_seq_swap_hooks & hk,
                       const std::vector<int32_t> & prompt, const std::string & owner_req, int req_id,
                       const std::vector<int32_t> & gen, int stop, int32_t stop_id, bool can,
                       std::vector<int> & tab, const std::function<void(int, void *)> & put_blob,
                       const std::vector<uint64_t> * prompt_keys = nullptr) {
    if (!can) return false;
    // the prompt rows' keys: the token ids, or the arch's own (an image row: its image's
    // content hash, as its generate keys the prompt)
    std::vector<uint64_t> keys;
    keys.reserve(prompt.size() + gen.size() + 1);
    if (prompt_keys && prompt_keys->size() == prompt.size()) keys = *prompt_keys;
    else for (int32_t t : prompt) keys.push_back((uint64_t) (uint32_t) t);
    // the owner tag as the arch's run path takes it: the session id, else the prompt's head
    const uint64_t owner = owner_req.empty() ? qz_pcache::owner_of(keys, hk.boundary)
                                             : qz_pcache::owner_hash(owner_req.data(), owner_req.size());
    for (int32_t g : gen) keys.push_back((uint64_t) (uint32_t) g);
    if (stop == 1) keys.push_back((uint64_t) (uint32_t) stop_id);
    const int f = (int) keys.size() - 1;
    const int hint = stop == 5 ? qz_seq_store::HINT_CONT
                   : (stop == 0 || stop == 1) ? qz_seq_store::HINT_DONE : qz_seq_store::HINT_ABORT;
    std::vector<int> vpg(tab.begin(), tab.begin() + (f >> 6) + 1);
    seq.min_rows = 1;   // it resumes for sure (a yield) or is the next turn's reuse
    seq.cur_req = req_id;
    seq.cur_pf = false;
    const bool saved = seq.save_parked(keys, owner, hint, vpg, put_blob);
    if (saved)   // the entry holds these references now
        for (int lp = 0; lp <= f >> 6; lp++) tab[lp] = -1;
    return saved;
}
