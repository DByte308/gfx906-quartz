// Sequence store (kv sessions phases 1-2): sequences kept aside when another request
// takes the engine, and put back when a later request extends a stored history.
//
// Phase 2: the arch's KV is a pool of physical 64-position pages behind a page table
// (the live table, `tab`). Every holder of a page counts in its refcount: the live
// table and each entry kept in VRAM. Parking the live sequence is then free: its entry
// takes a reference on the live pages and only the fixed-size state (the blob) goes to
// host. Before the engine writes rows, `ensure` gives the live table private pages
// there (a shared page is copied when it holds rows below the first written one).
// Binding a VRAM entry is a table swap. When the pool runs dry the least recently used
// VRAM entry pages out to host in the phase 1 form: its pages from the divergence with
// the live sequence on, the head trusted to stay resident (the restore checks it).
//
// Core owns every byte of host memory: an unpinned pool (mmap, huge pages) for the
// entries and a pinned DMA staging ring per card; the arch only names its device
// buffers through the hooks below. No ABI change.
#pragma once

#include <hip/hip_runtime.h>

#include "core/devices.h"       // QZ_NC_MAX, qz_dev_of
#include "core/env.h"           // QZ_KV_HOST_GB, QZ_KV_STORE
#include "mem.h"                // qz_stamp
#include "prefix_cache.h"       // qz_blob (a pcache slot is one blob source)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <list>
#include <unordered_map>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>


class qz_seq_store {
public:
    enum { D2H = 0, H2D = 1 };
    enum { HINT_CONT = 0, HINT_DONE = 1, HINT_ABORT = 2 };   // the saved request's finish

    struct hooks {
        // bytes of one 64-position page across every layer buffer, per card
        std::function<size_t(int)> kv_page_bytes;
        // layer buffers per card, the host block's [buffer][page] split (qwen35: 1, a
        // physical page is one contiguous block of every layer)
        std::function<int(int)> kv_buffers;
        // physical pages ph[0 .. n) between the pool and host, host laid out
        // [buffer][page] of this call's n pages (core provides the pinned staging half)
        std::function<void(int, const int *, int, void *, int, hipStream_t)> kv_copy;
        // physical page src copied into dst on card c (every layer buffer)
        std::function<void(int, int, int, hipStream_t)> page_dup;
        // the live table into the engine's page table (-1: unmapped), cards idle after
        std::function<void(const std::vector<int> &)> bind;
        // bytes of the arch's fixed-size state at the claim row, per card
        std::function<size_t(int)> blob_bytes;
        // that state between the live buffers and host, host laid out as blob_copy
        // writes it (qwen35: dn then cs)
        std::function<void(int, void *, int, hipStream_t)> blob_copy;
        // positions >= from_pos in the drafter's ring no longer hold the resident
        // sequence's rows (a swap replaced them)
        std::function<void(int)> invalidate_drafter;
        // optional: the blob's bytes past the prefix cache's blobs for a restore point at
        // pos, D2H into host (inkling2: the SWA window, which the pcache slots do not
        // hold). Only called for a pos whose state the arch said is still in the arena.
        std::function<void(int, int, void *, hipStream_t)> blob_tail;
    };

    // One saved sequence. keys runs through the claim row (length claim + 1, the
    // pcache slot convention: a blob at pos p needs keys[0..p]), claim is the row of
    // the last key, and the blob is the state after row claim - 1. Rows [0, claim]
    // are what the entry can put back: pages [pg0, pg1] in its own host block, the
    // rows below pg0 * 64 were valid in the arena when it was saved and are not
    // duplicated (phase 1: the shared head is trusted to stay resident; the restore
    // checks it still is).
    struct entry {
        std::vector<uint64_t> keys;
        uint64_t owner = 0;
        int hint = 0;
        double last_use = 0;
        int claim = 0, pg0 = 0, pg1 = 0;
        // a second blob at pos2 (-1: none), the prompt's deepest snapshot: a request that
        // extends the prompt but not the generated output (a regenerate, a template that
        // drops old reasoning) restores there. It needs keys[0..pos2].
        int pos2 = -1;
        // a third at pos3 (-1: none), the shallowest snapshot past the divergence it was
        // saved at: the end of the messages its siblings share (an agent's subagents),
        // where a new sibling restores on top of this entry's pages
        int pos3 = -1;
        char * blk[QZ_NC_MAX] = {};   // per card: pages, then the blob
        // phase 2: kept in VRAM, physical page of every logical page 0 .. claim >> 6 (one
        // reference each); the host block then holds the blobs only. Empty: host form.
        std::vector<int> vpg;
        // the request that saved it, and whether it is that request's prefill progress
        // (a yield mid-prefill). A later entry whose keys extend a yielded request's entry
        // (pf, or hint HINT_CONT) replaces it only when the same request saved both: a
        // sibling that shares the prefix and decodes past it must not drop the rows the
        // yielded request resumes from.
        int req = 0;
        bool pf = false;
    };

    hooks h;
    bool on = false;
    int ncard = 2;
    // a swap below this saves nothing measurable; the arch lowers it to 1 for a sequence
    // that will resume for sure (a yield), whose lost snapshot costs its whole prefill
    int min_rows = 256;
    // the saving request's id and whether the save is its prefill progress (entry::req, pf)
    int cur_req = 0;
    bool cur_pf = false;
    std::list<entry> entries;      // a list: eviction must not move the other entries

    bool init(const hooks & hk, int nc, const hipStream_t * streams) {
        h = hk;
        ncard = nc;
        const char * dis = qz_env_str("QZ_KV_STORE");
        if (dis && !std::strcmp(dis, "0")) return false;
        const int gb = qz_env_int("QZ_KV_HOST_GB", 16);
        if (gb <= 0) return false;
        budget = (size_t) gb << 30;
        for (int c = 0; c < ncard; c++) {
            st[c] = streams[c];
            if (hipHostMalloc((void **) &half[c][0], half_bytes, hipHostMallocPortable) != hipSuccess ||
                hipHostMalloc((void **) &half[c][1], half_bytes, hipHostMallocPortable) != hipSuccess ||
                hipHostMalloc((void **) &blob_st[c], h.blob_bytes(c), hipHostMallocPortable) != hipSuccess)
                return false;
            // events belong to the device of the stream they are recorded on
            if (hipSetDevice(qz_dev_of(c)) != hipSuccess ||
                hipEventCreateWithFlags(&ev[c][0], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&ev[c][1], hipEventDisableTiming) != hipSuccess)
                return false;
        }
        chk(hipSetDevice(qz_dev_of(0)));
        on = true;
        qz_stamp(stderr);
        fprintf(stderr, "quartz: sequence store on: %d GB host pool, %d x %zu MiB staging per card\n",
                gb, 2, half_bytes >> 20);
        return true;
    }

    // Opt-in teardown after the engine has drained both cards. Also covers
    // partial init. The store owns the staging ring, events and mappings,
    // while the arch owns the streams, KV allocations and prefix slots.
    void close() {
        for (int c = 0; c < ncard; ++c) {
            if (ev[c][0] || ev[c][1]) (void) hipSetDevice(qz_dev_of(c));
            for (int j = 0; j < 2; ++j) {
                if (ev[c][j]) (void) hipEventDestroy(ev[c][j]);
                if (half[c][j]) (void) hipHostFree(half[c][j]);
                ev[c][j] = nullptr;
                half[c][j] = nullptr;
            }
            if (blob_st[c]) (void) hipHostFree(blob_st[c]);
            blob_st[c] = nullptr;
        }
        for (const auto & m : maps) munmap(m.first, m.second);
        for (const auto & m : spare) munmap(m.first, m.second);
        maps.clear();
        spare.clear();
        entries.clear();
        held = entry{};
        live = 0;
        on = false;
    }

    static double now_s() { return (double) time(nullptr); }
    static int lcp(const std::vector<uint64_t> & a, const std::vector<uint64_t> & b) {
        int q = 0;
        while (q < (int) a.size() && q < (int) b.size() && a[q] == b[q]) q++;
        return q;
    }
    // pages in the entry's host block
    static int host_pages(const entry & e) { return e.vpg.empty() ? e.pg1 - e.pg0 + 1 : 0; }
    size_t block_bytes(int c, const entry & e) const {
        return (size_t) host_pages(e) * h.kv_page_bytes(c) + 3 * h.blob_bytes(c);
    }
    // the entry's blob, after its pages, in its per-card block
    void * entry_blob(const entry & e, int c) const {
        return e.blk[c] + (size_t) host_pages(e) * h.kv_page_bytes(c);
    }
    void * entry_blob2(const entry & e, int c) const { return (char *) entry_blob(e, c) + h.blob_bytes(c); }
    void * entry_blob3(const entry & e, int c) const { return (char *) entry_blob(e, c) + 2 * h.blob_bytes(c); }

    // ---- save: the resident sequence, its KV rows [d0, claim] and its state ----
    // With the page pool on, the entry takes a reference on the live pages 0 .. claim
    // instead (no page copy); d0 only decides whether it is worth keeping.

    void free_held() {
        for (int c = 0; c < ncard; c++)
            if (held.blk[c]) { pool_free(held.blk[c], block_bytes(c, held)); held.blk[c] = nullptr; }
        for (int p : held.vpg) unref(p);
        held = entry{};
    }

    template <class Fn>
    void parallel_cards(Fn && fn) {
        std::exception_ptr errs[QZ_NC_MAX];
        std::thread th[QZ_NC_MAX];
        int started = 1;
        auto run_card = [&](int c) {
            try {
                fn(c);
            } catch (...) {
                errs[c] = std::current_exception();
                (void) hipSetDevice(qz_dev_of(c));
                (void) hipStreamSynchronize(st[c]);
            }
        };
        if (ncard > 1) {
            try {
                for (; started < ncard; started++) {
                    const int c = started;
                    th[c] = std::thread([&, c]() { run_card(c); });
                }
            } catch (...) {
                errs[0] = std::current_exception();
                for (int c = 1; c < started; c++) th[c].join();
                chk(hipSetDevice(qz_dev_of(0)));
                std::rethrow_exception(errs[0]);
            }
        }
        run_card(0);
        for (int c = 1; c < started; c++) th[c].join();
        chk(hipSetDevice(qz_dev_of(0)));
        for (int c = 0; c < ncard; c++) if (errs[c]) std::rethrow_exception(errs[c]);
    }

    // a clean end: the live state is at the claim row (commit_tail ran)
    bool save_live(const std::vector<uint64_t> & keys, uint64_t owner, int hint, int d0,
                   const qz_pcache::slot * sn2 = nullptr, const std::vector<qz_blob> * blobs = nullptr,
                   const qz_pcache::slot * sn3 = nullptr) {
        if (d0 < 0 || (int) keys.size() - 1 - d0 < min_rows) return false;
        const int claim = (int) keys.size() - 1;
        if (!alloc_entry(keys, owner, hint, d0, claim)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        entry & e = pending();
        const int * ph = e.vpg.empty() ? phys_of(e.pg0, e.pg1) : nullptr;
        const int np = host_pages(e);
        if (sn2 && blobs) e.pos2 = sn2->pos;
        if (sn3 && blobs) e.pos3 = sn3->pos;
        try {
            parallel_cards([&](int c) {
                chk(hipSetDevice(qz_dev_of(c)));
                if (ph) copy_pages(c, ph, np, e.blk[c], D2H);
                h.blob_copy(c, blob_st[c], D2H, st[c]);
                chk(hipStreamSynchronize(st[c]));
                memcpy(entry_blob(e, c), blob_st[c], h.blob_bytes(c));
                if (sn2 && blobs) {     // the prompt's snapshot, host to host
                    size_t off = 0;
                    for (size_t j = 0; j < blobs->size(); j++) {
                        memcpy((char *) entry_blob2(e, c) + off, sn2->host[c][j], (*blobs)[j].bytes);
                        off += (*blobs)[j].bytes;
                    }
                    tail(c, sn2->pos, (char *) entry_blob2(e, c) + off);
                }
                if (sn3 && blobs) {     // the siblings' shared head, host to host
                    size_t off = 0;
                    for (size_t j = 0; j < blobs->size(); j++) {
                        memcpy((char *) entry_blob3(e, c) + off, sn3->host[c][j], (*blobs)[j].bytes);
                        off += (*blobs)[j].bytes;
                    }
                    tail(c, sn3->pos, (char *) entry_blob3(e, c) + off);
                }
            });
        } catch (...) {
            free_held();
            throw;
        }
        insert(pending(), t0, d0);
        return true;
    }
    // an unclean end (abort, refused callback): the live state is mid-decode, so the
    // blob comes from the deepest surviving pcache slot and the keys stop at its pos
    bool save_slot(const std::vector<uint64_t> & keys, uint64_t owner, int hint, int d0,
                   qz_pcache::slot & sn, const std::vector<qz_blob> & blobs) {
        const int claim = sn.pos;
        if (claim < 0 || claim + 1 > (int) keys.size() || claim - d0 < min_rows) return false;
        if (!alloc_entry(keys, owner, hint, d0, claim)) return false;
        entry & e = pending();
        e.keys.resize(claim + 1);
        const auto t0 = std::chrono::steady_clock::now();
        const int * ph = e.vpg.empty() ? phys_of(e.pg0, e.pg1) : nullptr;
        const int np = host_pages(e);
        try {
            parallel_cards([&](int c) {
                chk(hipSetDevice(qz_dev_of(c)));
                if (ph) copy_pages(c, ph, np, e.blk[c], D2H);
                size_t off = 0;
                for (size_t j = 0; j < blobs.size(); j++) {
                    memcpy((char *) entry_blob(e, c) + off, sn.host[c][j], blobs[j].bytes);
                    off += blobs[j].bytes;
                }
                tail(c, sn.pos, (char *) entry_blob(e, c) + off);
            });
        } catch (...) {
            free_held();
            throw;
        }
        insert(pending(), t0, d0);
        return true;
    }

    // ---- batched decode: a stream's park from its mvs slot ----
    // The keys run through the claim row like every entry; the pages are the slot's
    // own (vpg, logical page -> physical, one reference each, MOVED into the entry:
    // the caller drops its claim without unref'ing) and the blob is the slot's fixed
    // state after the pending rows were committed, which `put_blob` copies per card
    // into the entry's block (the same dn-then-cs layout blob_copy writes). The
    // entry is the decode-end snapshot a later solo or batched resume binds exactly.
    // False: not worth keeping / no room, and the slot keeps its references.
    bool save_parked(const std::vector<uint64_t> & keys, uint64_t owner, int hint,
                     const std::vector<int> & vpg, const std::function<void(int, void *)> & put_blob) {
        const int claim = (int) keys.size() - 1;
        if (!npg || claim < 0 || claim < min_rows) return false;   // the caller lowers min_rows for a resume (a yield)
        if ((int) vpg.size() <= (claim >> 6)) return false;   // the history must be mapped whole
        for (int p : vpg) if (p < 0) return false;
        held = entry{};
        held.keys = keys;
        held.owner = owner;
        held.hint = hint;
        held.last_use = now_s();
        held.claim = claim;
        held.req = cur_req;
        held.pf = cur_pf;
        held.pg0 = 0; held.pg1 = claim >> 6;
        held.vpg = vpg;           // the references move: no ref++ here
        size_t need = 0;
        for (int c = 0; c < ncard; c++) need += block_bytes(c, held);
        if (!room_for(need)) {
            qz_stamp(stderr);
            fprintf(stderr, "kv: park skipped: %zu MB held + %zu MB over the %zu GB host pool\n",
                    live >> 20, need >> 20, budget >> 30);
            held = entry{};
            return false;
        }
        for (int c = 0; c < ncard; c++) {
            held.blk[c] = (char *) pool_alloc(block_bytes(c, held));
            if (!held.blk[c]) {
                for (int i = 0; i < c; i++) pool_free(held.blk[i], block_bytes(i, held));
                held = entry{};
                return false;
            }
            live += block_bytes(c, held);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int c = 0; c < ncard; c++) {
            chk(hipSetDevice(qz_dev_of(c)));
            put_blob(c, entry_blob(held, c));
        }
        chk(hipSetDevice(qz_dev_of(0)));
        insert(pending(), t0, 0);
        return true;
    }

    // ---- restore: rows [from, claim] of a host-form entry back into the arena ----
    // `from` must lie at or past the entry's first page. The live table gets fresh
    // pages from `from`'s page on (the old ones may be shared with VRAM entries). The
    // blob is not touched here: the caller copies it into a pcache slot (host to host)
    // and lets pc.prefill's match restore it with the usual reset.
    double load_pages(entry & e, int from, size_t * bytes_out = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        const int pa = from >> 6, np = e.pg1 - pa + 1;
        size_t bytes = 0;
        if (npg)
            for (int lp = pa; lp <= e.pg1; lp++) fresh(lp, &e);
        const int * ph = phys_of(pa, e.pg1);
        for (int c = 0; c < ncard; c++) bytes += (size_t) np * h.kv_page_bytes(c);
        parallel_cards([&](int c) {
            chk(hipSetDevice(qz_dev_of(c)));
            copy_pages(c, ph, np, e.blk[c] + (size_t) (pa - e.pg0) * h.kv_page_bytes(c) / h.kv_buffers(c),
                       H2D, e.pg1 - e.pg0 + 1);
        });
        e.last_use = now_s();
        if (bytes_out) *bytes_out = bytes;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // a VRAM entry's pages 0 .. lp1 become the live table (references, no copy); the
    // old live pages are released
    void bind_entry(entry & e, int lp1) {
        release_live(0);
        for (int lp = 0; lp <= lp1; lp++) { tab[lp] = e.vpg[lp]; ref[e.vpg[lp]]++; }
        dirty = true;
        e.last_use = now_s();
    }

    // ---- the VRAM page pool (phase 2) ----
    int npg = 0;                  // physical pages under management (0: pool off, identity table)
    std::vector<int> ref;         // per physical page: its holders (live table, VRAM entries)
    std::vector<int> freel;       // pages nobody holds, popped from the back
    std::atomic<int> nfree{0};    // freel.size() as an atomic mirror: the KV residency accessor
    bool freel_mixed = false;     // a page went back since freel was last sorted
    int out_of_pages = 0;         // allocations that found no page (nothing left to page out)
    std::vector<int> tab;         // the live table: logical page -> physical (-1: unmapped)
    bool dirty = false;           // tab changed since the last commit
    const std::vector<uint64_t> * live_keys = nullptr;   // the live sequence's keys
    std::atomic<int> live_rows{0};// rows of live_keys the live table really holds (atomic:
                                  // qz_kv_stats reads it while the engine thread writes it)
    // KV rows the engine physically holds right now (qz_kv_stats): with the page pool,
    // its pages under a reference (npg - free), each physical page counted once - the
    // live table, the batch slots' pages, and the entries parked in VRAM. The window
    // maps ahead of the decode (seq_rows.h), so the number reads larger than the
    // running sequences. Without the pool, the arena's committed rows stand in.
    int resident_rows() const {
        return npg ? (npg - nfree.load(std::memory_order_relaxed)) * 64   // 64 rows a page
                   : live_rows.load(std::memory_order_relaxed);
    }

    // batched decode: a mvs slot's page table grows on pages of its own, like
    // the live one does through ensure. The slot's one reference is its own (the entry
    // a stream's leave builds takes it over through save_parked); the live table is
    // not touched. -1: the pool ran dry (palloc already paged out what it could).
    int page_fresh() { return npg ? palloc(nullptr) : -1; }
    // the page a slot no longer maps (its reference dropped)
    void page_drop(int p) { if (npg && p >= 0) unref(p); }

    // npg physical pages, n_logical table entries. The table starts empty: the first
    // request maps pages in order, as the identity table had them.
    void init_pool(int pages, int n_logical) {
        npg = pages;
        ref.assign(npg, 0);
        freel.clear();
        for (int p = npg - 1; p >= 0; p--) freel.push_back(p);
        nfree = npg;
        tab.assign(n_logical, -1);
        dirty = true;
    }
    // the live table's physical pages from logical page a (through b), the identity
    // when the pool is off
    const int * phys_of(int a, int b) {
        if (npg) return tab.data() + a;
        while ((int) ident.size() <= b) ident.push_back((int) ident.size());
        return ident.data() + a;
    }
    std::vector<int> ident;
    // drop the live table's pages from logical page lp on
    void release_live(int lp) {
        for (int i = std::max(lp, 0); i < (int) tab.size(); i++)
            if (tab[i] >= 0) { unref(tab[i]); tab[i] = -1; dirty = true; }
    }
    // Rows r0 .. r1 of the live table writable: every page there private to it. A shared
    // page is copied when it holds live rows below r0 (r0's own page); the others get a
    // fresh page, their old rows are about to be rewritten. False: out of pages.
    bool ensure(int r0, int r1) {
        if (!npg) return true;
        r1 = std::min(r1, (int) tab.size() * 64 - 1);
        for (int lp = r0 >> 6; lp <= r1 >> 6; lp++) {
            const int p = tab[lp];
            if (p >= 0 && ref[p] == 1) continue;
            const bool keep = p >= 0 && lp == r0 >> 6 && (r0 & 63);
            if (keep) {
                const int q = palloc(nullptr);
                if (q < 0) return false;
                for (int c = 0; c < ncard; c++) {
                    chk(hipSetDevice(qz_dev_of(c)));
                    h.page_dup(c, p, q, st[c]);
                }
                for (int c = 0; c < ncard; c++) chk(hipStreamSynchronize(st[c]));
                chk(hipSetDevice(qz_dev_of(0)));
                unref(p);
                tab[lp] = q;
                dirty = true;
            } else if (!fresh(lp, nullptr)) return false;
        }
        return true;
    }
    // the live table into the engine, when it changed
    void commit() {
        if (!npg || !dirty) return;
        h.bind(tab);
        dirty = false;
    }

    // the entry being restored is never an eviction victim
    void evict_for(size_t need, const entry * keep, const entry * keep2 = nullptr) {
        while (live + need > budget && !entries.empty()) {
            entry * best = nullptr;
            double best_key = 0;
            for (auto & e : entries) {
                if (&e == keep || &e == keep2) continue;
                // done entries go first once they have been idle a while, then the
                // least recently used; an aborted or continuing request is likely back
                double key;
                // (the smallest key goes: idle done entries below every last_use, the
                // longest idle first)
                if (e.hint == HINT_DONE && now_s() - e.last_use > idle_done_s) key = -1e12 - (now_s() - e.last_use);
                else key = e.last_use;
                if (!best || key < best_key) { best = &e; best_key = key; }
            }
            if (!best) break;
            evict(*best);
        }
    }

    void evict(entry & e) {
        qz_stamp(stderr);
        fprintf(stderr, "kv: evict %06lx rows %d..%d %.0f MB (hint %d, idle %.0f s)\n",
                e.owner & 0xffffff, e.pg0 * 64, e.claim, entry_mb(e), e.hint, now_s() - e.last_use);
        for (int c = 0; c < ncard; c++)
            if (e.blk[c]) { pool_free(e.blk[c], block_bytes(c, e)); e.blk[c] = nullptr; }
        for (int p : e.vpg) unref(p);
        entries.erase(std::find_if(entries.begin(), entries.end(),
                                  [&](const entry & x) { return &x == &e; }));
    }

private:
    double idle_done_s = 60.0;
    size_t budget = (size_t) 16 << 30;
    size_t live = 0;                       // bytes held by entries
    size_t half_bytes = (size_t) 64 << 20;
    hipStream_t st[QZ_NC_MAX] = {};
    char * half[QZ_NC_MAX][2] = {};
    char * blob_st[QZ_NC_MAX] = {};
    hipEvent_t ev[QZ_NC_MAX][2] = {};
    entry held;                            // the entry being built, until inserted

    entry & pending() { return held; }
    // the blob_tail of a restore point, through the staging buffer (the host block is
    // pageable); current device card c
    void tail(int c, int pos, char * dst) {
        if (!h.blob_tail) return;
        h.blob_tail(c, pos, blob_st[c], st[c]);
        chk(hipStreamSynchronize(st[c]));
        memcpy(dst, blob_st[c], tail_bytes[c]);
    }
public:
    // bytes the arch's blob_tail writes per card (0: none)
    size_t tail_bytes[QZ_NC_MAX] = {};
private:

    static void chk(hipError_t e) {
        if (e != hipSuccess) {
            fprintf(stderr, "sequence store: HIP error %s\n", hipGetErrorString(e));
            exit(1);
        }
    }
    double entry_mb(const entry & e) const {
        size_t b = 0;
        for (int c = 0; c < ncard; c++) b += block_bytes(c, e);
        return (double) b / 1e6;
    }

    // ---- host pool: one mmap per block, munmap on free ----
    // A free list without coalescing and without giving pages back kept every freed
    // block resident: a growing sequence's next save is a few MB larger than its old
    // block, so each save mapped a fresh one, and RSS grew past the budget without
    // bound (103 GB anonymous on a 16 GB pool, saves then stalled for minutes in page
    // reclaim). Each block now owns its mapping, so RSS follows `live`. The mapped
    // length is kept per block: munmap never trusts the caller's size.
    // A few freed blocks are kept mapped for a block of the very same length: a batch
    // stream's park is the blobs alone, the same length every time, and a fresh mapping's
    // first touch faults in (with transparent huge pages, compacts) every page - up to a
    // second per park once host memory is tight. Exact lengths and a cap keep RSS bounded.
    std::unordered_map<void *, size_t> maps;
    std::vector<std::pair<void *, size_t>> spare;   // freed mappings, kept resident
    static constexpr int SPARE_MAX = 4;
    void * pool_alloc(size_t n) {
        const size_t hp = (size_t) 2 << 20;
        const size_t cn = (std::max<size_t>(n, 1) + hp - 1) / hp * hp;
        for (size_t i = 0; i < spare.size(); i++)
            if (spare[i].second == cn) {
                void * p = spare[i].first;
                spare.erase(spare.begin() + (long) i);
                maps[p] = cn;
                return p;
            }
        void * p = mmap(nullptr, cn, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        // no MADV_HUGEPAGE: with THP defrag "madvise" (the usual default) a fault there
        // compacts memory synchronously, and a park stalled for up to a second once host
        // memory was tight (the vision projector loaded)
        maps[p] = cn;
        return p;
    }
    void pool_free(void * p, size_t n) {
        auto it = maps.find(p);
        if (it == maps.end()) return;   // not a live block: the accounting stays as it is
        live -= n;
        if ((int) spare.size() >= SPARE_MAX) {   // the oldest spare goes back
            munmap(spare.front().first, spare.front().second);
            spare.erase(spare.begin());
        }
        spare.push_back({ p, it->second });
        maps.erase(it);
    }

    // Build the entry in `held` (host memory first, so a failed allocation leaves
    // the store untouched), evicting for room. False: not worth keeping / no room.
    bool alloc_entry(const std::vector<uint64_t> & keys, uint64_t owner, int hint, int d0, int claim) {
        held = entry{};
        held.keys = keys;
        held.owner = owner;
        held.hint = hint;
        held.last_use = now_s();
        held.claim = claim;
        held.req = cur_req;
        held.pf = cur_pf;
        held.pg0 = d0 >> 6;
        held.pg1 = claim >> 6;
        if (npg) {   // phase 2: a reference on the live pages, the block holds the blobs
            if (held.pg1 >= (int) tab.size()) return false;
            held.pg0 = 0;
            held.vpg.assign(tab.begin(), tab.begin() + held.pg1 + 1);
            for (int p : held.vpg) if (p < 0) return false;
        }
        size_t need = 0;
        for (int c = 0; c < ncard; c++) need += block_bytes(c, held);
        if (!room_for(need)) {
            qz_stamp(stderr);
            fprintf(stderr, "kv: save skipped: %zu MB held + %zu MB over the %zu GB host pool\n",
                    live >> 20, need >> 20, budget >> 30);
            return false;
        }
        for (int c = 0; c < ncard; c++) {
            held.blk[c] = (char *) pool_alloc(block_bytes(c, held));
            if (!held.blk[c]) {
                for (int i = 0; i < c; i++) pool_free(held.blk[i], block_bytes(i, held));
                return false;
            }
            live += block_bytes(c, held);
        }
        for (int p : held.vpg) ref[p]++;   // only now: a failed entry holds nothing
        return true;
    }
    // A replacing entry keeps the restore points of the one it replaces where it has none
    // of its own: a batch park (no pcache snapshots), or a resume's save whose pcache no
    // longer holds the prompt's end. The old keys are a prefix of the new ones, and the
    // new entry maps the rows below those points (VRAM form, or a host block from pg0).
    // The second point is the deepest of the old entry's own end (its claim blob: the
    // previous turn's end, under this turn's prompt) and its pos2: a next turn whose
    // prompt leaves this entry's history inside the generated rows (a client that edits
    // or re-tokenizes the answer) restores there instead of prefilling from row 0.
    void inherit(entry & e, const entry & o) {
        const auto ok = [&](int p) { return p >= 0 && p < e.claim && p >= e.pg0 * 64; };
        const bool own = ok(o.claim) && o.claim > o.pos2;   // the old end, deeper than its pos2
        const int o2 = own ? o.claim : o.pos2;
        const bool two = e.pos2 < 0 && ok(o2);
        const int p2 = two ? o2 : e.pos2;
        const bool three = e.pos3 < 0 && ok(o.pos3) && (p2 < 0 || o.pos3 < p2);
        if (!two && !three) return;
        for (int c = 0; c < ncard; c++)
            if (!e.blk[c] || !o.blk[c]) return;
        for (int c = 0; c < ncard; c++) {
            if (two) memcpy(entry_blob2(e, c), own ? entry_blob(o, c) : entry_blob2(o, c), h.blob_bytes(c));
            if (three) memcpy(entry_blob3(e, c), entry_blob3(o, c), h.blob_bytes(c));
        }
        if (two) e.pos2 = o2;
        if (three) e.pos3 = o.pos3;
    }
    // insert's rule: e replaces o when e's keys run through o's whole history (and o is
    // not another request's resume point)
    static bool replaces(const entry & e, const entry & o) {
        const bool resumes = o.pf || o.hint == HINT_CONT;
        return lcp(o.keys, e.keys) == (int) o.keys.size() && (!resumes || o.req == e.req);
    }
    // room for the held entry: the entries it will replace are freed by its insert, so
    // their bytes count as free and they are not eviction victims (an evicted previous
    // turn takes its restore points along, which inherit would keep)
    bool room_for(size_t need) {
        size_t freed = 0;
        const entry * keep = nullptr;
        for (const auto & o : entries)
            if (replaces(held, o)) {
                for (int c = 0; c < ncard; c++) if (o.blk[c]) freed += block_bytes(c, o);
                if (!keep || o.claim > keep->claim) keep = &o;
            }
        need = need > freed ? need - freed : 0;
        evict_for(need, keep);
        return live + need <= budget;
    }
    void insert(entry & e, std::chrono::steady_clock::time_point t0, int d0) {
        const double mb = entry_mb(e);
        // a later turn of a stored history replaces it: the new keys run through the old
        // entry's whole history. Not the owner tag: an agent's subagents often share the
        // first messages the tag hashes, and each must keep its own entry. The entry of a
        // request that resumes (a yield, in decode or mid-prefill) goes only to its own
        // request's later save: a sibling with the same history so far (the same prompt,
        // greedy) must not take the rows the yielded request resumes from.
        for (auto it = entries.begin(); it != entries.end();) {
            auto nx = std::next(it);
            if (replaces(e, *it)) {
                inherit(e, *it);
                evict(*it);
            }
            it = nx;
        }
        entries.push_back(std::move(e));
        held = entry{};
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        qz_stamp(stderr);
        if (entries.back().vpg.empty())
            fprintf(stderr, "kv: save %06lx rows %d..%d %.0f MB %.1f ms\n",
                    entries.back().owner & 0xffffff, d0, entries.back().claim, mb, ms);
        else
            fprintf(stderr, "kv: park %06lx rows 0..%d in VRAM (own from %d), blobs %.0f MB %.1f ms, %zu pages free\n",
                    entries.back().owner & 0xffffff, entries.back().claim, d0, mb, ms, freel.size());
    }

    // Pages between the pool and an entry's block, chunked through the staging
    // halves: the DMA of chunk j runs while the CPU moves chunk j - 1, so the copy
    // goes at the PCIe rate (the pool is not pinned, so every DMA passes a half).
    // ph[0 .. n) the physical pages; the block holds buffer b's pages at
    // blk + b * blk_np * sub (blk_np: the block's pages per buffer, n by default),
    // the staging half the same for this call's pages.
    void copy_pages(int c, const int * ph, int n, char * blk, int dir, int blk_np = -1) {
        if (n <= 0) return;
        if (blk_np < 0) blk_np = n;
        const size_t pb = h.kv_page_bytes(c), sub = pb / h.kv_buffers(c);
        const int nb = h.kv_buffers(c);
        const int per = (int) std::max<size_t>(1, half_bytes / pb);
        const int chunks = (n + per - 1) / per;
        // the CPU side of chunk (call pages f .. f + m - 1) through half `cur`
        auto cpu = [&](int f, int m, int cur) {
            for (int b = 0; b < nb; b++) {
                char * ho = half[c][cur] + (size_t) b * m * sub;
                char * po = blk + (size_t) b * blk_np * sub + (size_t) f * sub;
                if (dir == H2D) memcpy(ho, po, (size_t) m * sub);
                else            memcpy(po, ho, (size_t) m * sub);
            }
        };
        for (int j = 0; j < chunks; j++) {
            const int m = std::min(per, n - j * per), f = j * per, cur = j & 1;
            if (dir == H2D) {           // the CPU fills the half while the previous DMA runs
                if (j >= 2) chk(hipEventSynchronize(ev[c][cur]));   // its half's last reader
                cpu(f, m, cur);
                h.kv_copy(c, ph + f, m, half[c][cur], dir, st[c]);
                chk(hipEventRecord(ev[c][cur], st[c]));
            } else {                     // the GPU fills the half while the CPU drains the previous one
                h.kv_copy(c, ph + f, m, half[c][cur], dir, st[c]);
                chk(hipEventRecord(ev[c][cur], st[c]));
                if (j >= 1) {
                    const int mp = std::min(per, n - (j - 1) * per);
                    chk(hipEventSynchronize(ev[c][cur ^ 1]));
                    cpu(f - per, mp, cur ^ 1);
                }
            }
        }
        chk(hipEventSynchronize(ev[c][(chunks - 1) & 1]));   // the last DMA decides completion
        if (dir == D2H) cpu((chunks - 1) * per, std::min(per, n - (chunks - 1) * per), (chunks - 1) & 1);
    }

    // ---- page pool internals ----
    void unref(int p) {
        if (--ref[p] == 0) {
            freel.push_back(p);
            freel_mixed = true;
            nfree.fetch_add(1, std::memory_order_relaxed);
        }
    }
    // a free physical page with one reference, paging VRAM entries out to host (least
    // recently used first) until one frees; never `keep`. -1: none left.
    int palloc(const entry * keep) {
        while (freel.empty()) {
            entry * v = nullptr;
            for (auto & e : entries)
                if (!e.vpg.empty() && &e != keep && (!v || e.last_use < v->last_use)) v = &e;
            if (!v) {
                qz_stamp(stderr);
                fprintf(stderr, "kv: out of VRAM pages\n");
                out_of_pages++;
                return -1;
            }
            page_out(*v, keep);
        }
        // Lowest page first. A run of allocations then takes ascending, mostly adjacent
        // pages, which the archs' kv_copy moves in one copy per buffer and run. Popped
        // as pushed, the pages a release gave back came out descending, every run was
        // one page long, and a host load went page by page (~1 GB/s instead of ~15).
        if (freel_mixed) {
            std::sort(freel.begin(), freel.end(), std::greater<int>());
            freel_mixed = false;
        }
        const int p = freel.back();
        freel.pop_back();
        nfree.fetch_sub(1, std::memory_order_relaxed);
        ref[p] = 1;
        return p;
    }
    // logical page lp of the live table onto a fresh page (old rows not kept)
    bool fresh(int lp, const entry * keep) {
        const int q = palloc(keep);
        if (q < 0) return false;
        if (tab[lp] >= 0) unref(tab[lp]);
        tab[lp] = q;
        dirty = true;
        return true;
    }
    // A VRAM entry to the phase 1 host form: its pages from the divergence with the
    // live sequence on (the rows below are the live table's), or dropped when the
    // host pool has no room.
    void page_out(entry & e, const entry * keep) {
        const auto t0 = std::chrono::steady_clock::now();
        int d = live_keys ? std::min(lcp(e.keys, *live_keys), live_rows.load(std::memory_order_relaxed)) : 0;
        d = std::min(d, e.claim);
        entry x;
        x.pg0 = d >> 6;
        x.pg1 = e.pg1;
        size_t need = 0;
        for (int c = 0; c < ncard; c++) need += block_bytes(c, x);
        // the blobs move from the old block, which is freed after
        evict_for(need, keep, &e);
        bool ok = live + need <= budget;
        char * nb[QZ_NC_MAX] = {};
        for (int c = 0; ok && c < ncard; c++) {
            nb[c] = (char *) pool_alloc(block_bytes(c, x));
            if (!nb[c]) ok = false; else live += block_bytes(c, x);
        }
        if (!ok) {
            for (int c = 0; c < ncard; c++) if (nb[c]) pool_free(nb[c], block_bytes(c, x));
            evict(e);
            return;
        }
        try {
            parallel_cards([&](int c) {
                chk(hipSetDevice(qz_dev_of(c)));
                copy_pages(c, e.vpg.data() + x.pg0, x.pg1 - x.pg0 + 1, nb[c], D2H);
                const size_t pb = (size_t) (x.pg1 - x.pg0 + 1) * h.kv_page_bytes(c);
                memcpy(nb[c] + pb, entry_blob(e, c), 3 * h.blob_bytes(c));
            });
        } catch (...) {
            for (int c = 0; c < ncard; c++) if (nb[c]) pool_free(nb[c], block_bytes(c, x));
            throw;
        }
        for (int c = 0; c < ncard; c++) {
            pool_free(e.blk[c], block_bytes(c, e));
            e.blk[c] = nb[c];
        }
        for (int p : e.vpg) unref(p);
        e.vpg.clear();
        e.pg0 = x.pg0;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        qz_stamp(stderr);
        fprintf(stderr, "kv: page out %06lx rows %d..%d to host %.0f MB %.1f ms, %zu pages free\n",
                e.owner & 0xffffff, x.pg0 * 64, e.claim, entry_mb(e), ms, freel.size());
    }
};
