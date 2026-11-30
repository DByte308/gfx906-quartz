// Sequence store (kv sessions phase 1): whole sequences swapped out to host memory
// before another request's prefill overwrites their KV rows, and swapped back in when
// a later request extends a stored history. The engine keeps one resident sequence;
// the store is what makes the others survive. Core owns every byte of host memory:
// an unpinned pool (mmap, huge pages) for the entries and a pinned DMA staging ring
// per card; the arch only names its device buffers through the hooks below. No ABI
// change, no kernel change.
#pragma once

#include <hip/hip_runtime.h>

#include "core/devices.h"       // QZ_NC_MAX, qz_dev_of
#include "core/env.h"           // QZ_KV_HOST_GB, QZ_KV_STORE
#include "mem.h"                // qz_stamp
#include "prefix_cache.h"       // qz_blob (a pcache slot is one blob source)

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <sys/mman.h>

// Host pool: one mmap chunk per allocation that the free list cannot serve, so the
// process only touches pages an entry actually uses.
static constexpr size_t qz_seq_chunk = (size_t) 64 << 20;

class qz_seq_store {
public:
    enum { D2H = 0, H2D = 1 };
    enum { HINT_CONT = 0, HINT_DONE = 1, HINT_ABORT = 2 };   // the saved request's finish

    struct hooks {
        // bytes of one 64-position page across every layer buffer, per card
        std::function<size_t(int)> kv_page_bytes;
        // layer buffers per card (qwen35: 16 trunk K + 16 V + the MTP pair = 34)
        std::function<int(int)> kv_buffers;
        // pages [first_page, first_page + n) between the arena and host: one
        // contiguous hipMemcpyAsync per layer buffer, host laid out [buffer][page]
        // of this call's n pages (core provides the pinned staging half)
        std::function<void(int, int, int, void *, int, hipStream_t)> kv_copy;
        // bytes of the arch's fixed-size state at the claim row, per card
        std::function<size_t(int)> blob_bytes;
        // that state between the live buffers and host, host laid out as blob_copy
        // writes it (qwen35: dn then cs)
        std::function<void(int, void *, int, hipStream_t)> blob_copy;
        // positions >= from_pos in the drafter's ring no longer hold the resident
        // sequence's rows (a swap replaced them)
        std::function<void(int)> invalidate_drafter;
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
        char * blk[QZ_NC_MAX] = {};   // per card: pages, then the blob
    };

    hooks h;
    bool on = false;
    int ncard = 2;
    std::vector<entry> entries;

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

    static double now_s() { return (double) time(nullptr); }
    static int lcp(const std::vector<uint64_t> & a, const std::vector<uint64_t> & b) {
        int q = 0;
        while (q < (int) a.size() && q < (int) b.size() && a[q] == b[q]) q++;
        return q;
    }
    size_t page_bytes(int c) const { return h.kv_page_bytes(c); }
    size_t block_bytes(int c, const entry & e) const {
        return (size_t) (e.pg1 - e.pg0 + 1) * h.kv_page_bytes(c) + 2 * h.blob_bytes(c);
    }
    // the entry's blob, after its pages, in its per-card block
    void * entry_blob(const entry & e, int c) const {
        return e.blk[c] + (size_t) (e.pg1 - e.pg0 + 1) * h.kv_page_bytes(c);
    }
    void * entry_blob2(const entry & e, int c) const { return (char *) entry_blob(e, c) + h.blob_bytes(c); }

    // ---- save: the resident sequence, its KV rows [d0, claim] and its state ----

    // a clean end: the live state is at the claim row (commit_tail ran)
    bool save_live(const std::vector<uint64_t> & keys, uint64_t owner, int hint, int d0,
                   const qz_pcache::slot * sn2 = nullptr, const std::vector<qz_blob> * blobs = nullptr) {
        if (d0 < 0 || (int) keys.size() - 1 - d0 < min_rows) return false;
        const int claim = (int) keys.size() - 1;
        if (!alloc_entry(keys, owner, hint, d0, claim)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        size_t bytes = 0;
        for (int c = 0; c < ncard; c++) {
            chk(hipSetDevice(qz_dev_of(c)));
            entry & e = pending();
            copy_pages(c, e.pg0, e.pg1 - e.pg0 + 1, e.blk[c], e.pg0, e.pg1 - e.pg0 + 1, D2H);
            h.blob_copy(c, blob_st[c], D2H, st[c]);
            chk(hipStreamSynchronize(st[c]));
            memcpy(entry_blob(e, c), blob_st[c], h.blob_bytes(c));
            if (sn2 && blobs) {     // the prompt's snapshot, host to host
                size_t off = 0;
                for (size_t j = 0; j < blobs->size(); j++) {
                    memcpy((char *) entry_blob2(e, c) + off, sn2->host[c][j], (*blobs)[j].bytes);
                    off += (*blobs)[j].bytes;
                }
                e.pos2 = sn2->pos;
            }
            bytes += (size_t) (e.pg1 - e.pg0 + 1) * h.kv_page_bytes(c) + h.blob_bytes(c);
        }
        chk(hipSetDevice(qz_dev_of(0)));
        insert(pending(), bytes, t0, d0);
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
        size_t bytes = 0;
        for (int c = 0; c < ncard; c++) {
            chk(hipSetDevice(qz_dev_of(c)));
            copy_pages(c, e.pg0, e.pg1 - e.pg0 + 1, e.blk[c], e.pg0, e.pg1 - e.pg0 + 1, D2H);
            chk(hipSetDevice(qz_dev_of(c)));
            size_t off = 0;
            for (size_t j = 0; j < blobs.size(); j++) {
                memcpy((char *) entry_blob(e, c) + off, sn.host[c][j], blobs[j].bytes);
                off += blobs[j].bytes;
            }
            bytes += block_bytes(c, e);
        }
        chk(hipSetDevice(qz_dev_of(0)));
        insert(pending(), bytes, t0, d0);
        return true;
    }

    // ---- restore: rows [from, claim] of a stored entry back into the arena ----
    // `from` must lie at or past the entry's first page. The blob is not touched
    // here: the caller copies it into a pcache slot (host to host) and lets
    // pc.prefill's match restore it with the usual reset.
    double load_pages(entry & e, int from, size_t * bytes_out = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        const int pa = from >> 6, np = e.pg1 - pa + 1;
        size_t bytes = 0;
        for (int c = 0; c < ncard; c++) {
            chk(hipSetDevice(qz_dev_of(c)));
            copy_pages(c, pa, np, e.blk[c], e.pg0, e.pg1 - e.pg0 + 1, H2D);
            bytes += (size_t) np * h.kv_page_bytes(c);
        }
        chk(hipSetDevice(qz_dev_of(0)));
        e.last_use = now_s();
        if (bytes_out) *bytes_out = bytes;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // the entry being restored is never an eviction victim
    void evict_for(size_t need, const entry * keep) {
        while (live + need > budget && !entries.empty()) {
            entry * best = nullptr;
            double best_key = 0;
            for (auto & e : entries) {
                if (&e == keep) continue;
                // done entries go first once they have been idle a while, then the
                // least recently used; an aborted or continuing request is likely back
                double key;
                if (e.hint == HINT_DONE && now_s() - e.last_use > idle_done_s) key = 1e12 + (now_s() - e.last_use);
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
        entries.erase(std::find_if(entries.begin(), entries.end(),
                                  [&](const entry & x) { return &x == &e; }));
    }

private:
    static constexpr int min_rows = 256;    // a swap below this saves nothing measurable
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

    // ---- host pool: mmap chunks, first-fit free blocks ----
    struct blk { void * p; size_t n; };
    std::vector<blk> frees;
    void * pool_alloc(size_t n) {
        for (size_t i = 0; i < frees.size(); i++)
            if (frees[i].n >= n) {
                void * p = frees[i].p;
                if (frees[i].n - n < (size_t) 1 << 20) { n = frees[i].n; frees.erase(frees.begin() + i); }
                else { frees[i].p = (char *) frees[i].p + n; frees[i].n -= n; }
                return p;
            }
        const size_t cn = std::max(n, qz_seq_chunk);
        void * p = mmap(nullptr, cn, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        madvise(p, cn, MADV_HUGEPAGE);
        if (cn > n) { frees.push_back({ (char *) p + n, cn - n }); }
        return p;
    }
    void pool_free(void * p, size_t n) {
        live -= n;
        frees.push_back({ p, n });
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
        held.pg0 = d0 >> 6;
        held.pg1 = claim >> 6;
        size_t need = 0;
        for (int c = 0; c < ncard; c++) need += block_bytes(c, held);
        evict_for(need, nullptr);
        if (live + need > budget) {
            qz_stamp(stderr);
            fprintf(stderr, "kv: save skipped: %zu MB over the %zu GB host pool\n",
                    (live + need - budget) >> 20, budget >> 30);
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
        return true;
    }
    void insert(entry & e, size_t bytes, std::chrono::steady_clock::time_point t0, int d0) {
        (void) bytes;
        const double mb = entry_mb(e);
        // the same owner's newer sequence replaces its older entry in place
        for (size_t i = 0; i < entries.size(); i++)
            if (entries[i].owner == e.owner) {
                evict(entries[i]);
                break;
            }
        entries.push_back(std::move(e));
        held = entry{};
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        qz_stamp(stderr);
        fprintf(stderr, "kv: save %06lx rows %d..%d %.0f MB %.1f ms\n",
                entries.back().owner & 0xffffff, d0, entries.back().claim, mb, ms);
    }

    // Pages between the arena and an entry's block, chunked through the staging
    // halves: the DMA of chunk j runs while the CPU moves chunk j - 1, so the copy
    // goes at the PCIe rate (the pool is not pinned, so every DMA passes a half).
    // Block layout per card: buffer b's pages [blk_pg0, blk_pg0 + blk_np) at
    // blk + b * blk_np * sub; the staging half the same, for this call's pages.
    void copy_pages(int c, int fp, int n, char * blk, int blk_pg0, int blk_np, int dir) {
        const size_t pb = h.kv_page_bytes(c), sub = pb / h.kv_buffers(c);
        const int nb = h.kv_buffers(c);
        const int per = (int) std::max<size_t>(1, half_bytes / pb);
        const int chunks = (n + per - 1) / per;
        // the CPU side of chunk (f .. f + m - 1) through half `cur`
        auto cpu = [&](int f, int m, int cur) {
            for (int b = 0; b < nb; b++) {
                char * ho = half[c][cur] + (size_t) b * m * sub;
                char * po = blk + (size_t) b * blk_np * sub + (size_t) (f - blk_pg0) * sub;
                if (dir == H2D) memcpy(ho, po, (size_t) m * sub);
                else            memcpy(po, ho, (size_t) m * sub);
            }
        };
        for (int j = 0; j < chunks; j++) {
            const int m = std::min(per, n - j * per), f = fp + j * per, cur = j & 1;
            if (dir == H2D) {           // the CPU fills the half while the previous DMA runs
                if (j >= 2) chk(hipEventSynchronize(ev[c][cur]));   // its half's last reader
                cpu(f, m, cur);
                h.kv_copy(c, f, m, half[c][cur], dir, st[c]);
                chk(hipEventRecord(ev[c][cur], st[c]));
            } else {                     // the GPU fills the half while the CPU drains the previous one
                h.kv_copy(c, f, m, half[c][cur], dir, st[c]);
                chk(hipEventRecord(ev[c][cur], st[c]));
                if (j >= 1) {
                    const int mp = std::min(per, n - (j - 1) * per);
                    chk(hipEventSynchronize(ev[c][cur ^ 1]));
                    cpu(f - per, mp, cur ^ 1);
                }
            }
        }
        chk(hipEventSynchronize(ev[c][(chunks - 1) & 1]));   // the last DMA decides completion
        if (dir == D2H) cpu(fp + (chunks - 1) * per, std::min(per, n - (chunks - 1) * per), (chunks - 1) & 1);
    }
};
