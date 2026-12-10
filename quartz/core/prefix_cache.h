// Prefix cache: snapshots of an arch's fixed-size state at prompt positions, in pinned
// host memory. An arch names the state as blobs, a live and a mid-chunk staging buffer
// per card. KV arenas are positional and not copied: rows below the restored position
// are still valid in the arena.
#pragma once

#include <hip/hip_runtime.h>

#include "core/devices.h"   // QZ_NC_MAX

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include "mem.h"

struct qz_blob {
    void * live[QZ_NC_MAX] = {};    // per card: the state the engine runs on
    void * stage[QZ_NC_MAX] = {};   // per card: the prefill's mid-chunk copy (null: none)
    size_t bytes = 0;       // per card
};

class qz_pcache {
public:
    struct slot {
        int pos = -1;                  // state after prompt row pos - 1 (-1: empty)
        unsigned long use = 0;
        unsigned long owner = 0;        // the request that took it (0c)
        std::vector<void *> host[QZ_NC_MAX];   // per card, one buffer per blob
    };
    std::vector<qz_blob> blobs;
    std::vector<slot> slots;
    std::vector<uint64_t> keys;        // the prompt keys the engine state was built from
    unsigned long clock = 0;
    unsigned long owner = 0;           // the current request's owner tag (0c)
    int head = -1;                     // the first message's end: kept while prompts match it
    int ncard = 2;
    hipStream_t st[QZ_NC_MAX] = {};

    // The owner tag of a request's snapshots (0c): the server's session id when it has
    // one, else the prompt's keys through the end of the second message (the third
    // `boundary` token). The first message alone is the system prompt every request of
    // a session shares, so it cannot tell the requests apart.
    static uint64_t owner_hash(const void * b, size_t n) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char *) b)[i]; h *= 1099511628211ull; }
        return h;
    }
    static uint64_t owner_of(const std::vector<uint64_t> & k, int32_t boundary) {
        size_t end = k.size();
        int n = 0;
        for (size_t q = 0; q < k.size(); q++)
            if ((int32_t) k[q] == boundary && ++n == 3) { end = q; break; }
        return owner_hash(k.data(), end * sizeof(uint64_t));
    }

    // n slots, every blob's host buffers allocated up front
    // nc cards, s[c] the stream of card c
    void init(const std::vector<qz_blob> & b, int n, const hipStream_t * s, int nc) {
        blobs = b; ncard = nc;
        for (int c = 0; c < nc; c++) st[c] = s[c];
        slots.resize(n);
        for (auto & sn : slots) alloc(sn);
    }

    // The deepest slot whose keys 0 .. pos match k, with pos <= n - 1. Slots past the
    // matching prefix, and slots that `valid` rejects, are dropped.
    slot * match(const std::vector<uint64_t> & k, int n, const std::function<bool(int)> & valid = {}) {
        int L = 0;
        while (L < (int) keys.size() && L < n && keys[L] == k[L]) L++;
        slot * use = nullptr;
        for (auto & sn : slots) {
            if (sn.pos < 0) continue;
            if (sn.pos + 1 > L) { sn.pos = -1; continue; }   // its tokens differ from this prompt's
            if (valid && !valid(sn.pos)) { sn.pos = -1; continue; }
            if (sn.pos <= n - 1 && (!use || sn.pos > use->pos)) use = &sn;
        }
        return use;
    }
    void forget_all() { for (auto & sn : slots) sn.pos = -1; }
    // snapshots past pos describe a sequence the engine no longer holds: a swap
    // replaced the arena rows past pos under a different keys ledger
    void forget_past(int pos) { for (auto & sn : slots) if (sn.pos > pos) sn.pos = -1; }
    // the engine state no longer matches any snapshot
    void drop() { forget_all(); keys.clear(); head = -1; owner = 0; }
    // a sequence's superseded slice snapshot (the yield that just ran took a
    // deeper one of the same claim chain, and the continuation restores that). Position
    // alone is not identity, so the owner tag must match too; the prefill snapshots the
    // session shares (chunk ends, the head) sit at other positions and stay.
    void forget_owned(int pos, unsigned long own) {
        for (auto & sn : slots) if (sn.pos == pos && sn.owner == own) sn.pos = -1;
    }

    // a slot for position pos: the one already there, a free one, or a victim (never `keep`)
    slot * pick(int pos, const slot * keep = nullptr) {
        slot * best = nullptr;
        for (auto & sn : slots) if (sn.pos == pos) best = &sn;          // same position: refresh in place
        if (!best) for (auto & sn : slots) if (sn.pos < 0) { best = &sn; break; }
        if (!best) best = victim(keep);
        alloc(*best);
        best->pos = -1;
        return best;
    }
    // Live state into a new slot for pos, async on the cards' streams.
    void take(int pos, const slot * keep = nullptr) {
        slot * best = pick(pos, keep);
        for (int i = 0; i < ncard; i++) {
            chk(hipSetDevice(qz_dev_of(i)));
            for (size_t j = 0; j < blobs.size(); j++)
                chk(hipMemcpyAsync(best->host[i][j], blobs[j].live[i], blobs[j].bytes, hipMemcpyDeviceToHost, st[i]));
        }
        chk(hipSetDevice(qz_dev_of(0)));
        best->pos = pos;
        best->owner = owner;
        best->use = ++clock;
    }
    // Staged mid-chunk state into slot sn, picked before the chunk ran.
    void take_staged(slot * sn, int pos) {
        for (int i = 0; i < ncard; i++) {
            chk(hipSetDevice(qz_dev_of(i)));
            for (size_t j = 0; j < blobs.size(); j++)
                chk(hipMemcpyAsync(sn->host[i][j], blobs[j].stage[i], blobs[j].bytes, hipMemcpyDeviceToHost, st[i]));
        }
        chk(hipSetDevice(qz_dev_of(0)));
        sn->pos = pos;
        sn->owner = owner;
        sn->use = ++clock;
    }
    // take / take_staged / restore are async on the cards' streams and a slot reads as
    // valid as soon as they are queued. Wait for them before the host reads or writes a
    // slot's buffers (the sequence store copies them host to host): a yield before the
    // first decode round leaves the last chunk's snapshot in flight, and the next
    // request's save can start within the copy. True when a copy was still running.
    bool settle() {
        bool busy = false;
        for (int i = 0; i < ncard; i++) {
            chk(hipSetDevice(qz_dev_of(i)));
            if (hipStreamQuery(st[i]) == hipErrorNotReady) busy = true;
            chk(hipStreamSynchronize(st[i]));
        }
        chk(hipSetDevice(qz_dev_of(0)));
        return busy;
    }
    // Slot into live state, async. The caller resets the rest and syncs.
    void restore(slot & sn) {
        for (int i = 0; i < ncard; i++) {
            chk(hipSetDevice(qz_dev_of(i)));
            for (size_t j = 0; j < blobs.size(); j++)
                chk(hipMemcpyAsync(blobs[j].live[i], sn.host[i][j], blobs[j].bytes, hipMemcpyHostToDevice, st[i]));
        }
        chk(hipSetDevice(qz_dev_of(0)));
        sn.use = ++clock;
    }

    // the arch's side of a cached prefill
    struct hooks {
        std::function<void()> reset;      // no snapshot matched: fresh state
        std::function<void()> restored;   // blobs queued back: reset the rest, then sync
        // Prompt rows a .. b-1, where b is the next row. With mid >= 0, also stage the
        // state after row a + mid - 1 into the stage buffers. Nonzero: failed.
        std::function<int(int a, int b, int mid)> chunk;
        // Optional: the arch's own boundary for the chunk that would run [a, b): a
        // smaller return cuts the chunk there (qwen4: its message starts and P4_M
        // multiples, which the fixed chunk arithmetic cannot express). Null: b as is.
        std::function<int(int a, int b)> shrink;
        std::function<void()> sync;       // both cards idle (progress timing)
        // Optional: whether a snapshot at pos still fits the positional state, since a
        // ring-buffered window may have been overwritten.
        std::function<bool(int pos)> valid;
        // Optional: the request was aborted (the chunk never started, the state is as
        // the last chunk left it). The snapshots at or before the aborted chunk stay.
        std::function<bool()> aborted;
        // Optional: the arch takes the whole history but the last row from state it holds
        // in VRAM (a batch slot it kept: no park, no restore). True: it did, and the state
        // is as a restore of a snapshot at P - 1 leaves it before h.restored.
        std::function<bool()> adopt;
        // Optional: a per-chunk progress line (rows done, rows in the prompt, this
        // chunk's tok/s, seconds since the prefill started). Unset: the built-in line.
        std::function<void(int, int, double, double)> prog;
    };
    // Prefill prompt rows up to P - 2 from the deepest matching snapshot, in chunks, with
    // a snapshot at each chunk end, at the end of the first message (the second `boundary`
    // token) and at the last boundary mid-chunk, or `tail` rows before the end when the
    // chunk has no boundary. Returns the cached row count, -1 on failure.
    int prefill(const int32_t * p, int P, const std::vector<uint64_t> & k, int32_t boundary,
                int chunk, int tail, const hooks & h) {
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        slot * use = nullptr;
        int start = 0;
        if (h.adopt && h.adopt()) { h.restored(); start = P - 1; }
        else if ((use = match(k, P, h.valid))) { restore(*use); h.restored(); start = use->pos; }
        else { h.reset(); forget_all(); }
        keys = k;
        head = -1;
        for (int q = 1; q < P - 1; q++)
            if (p[q] == boundary) { head = q; break; }
        int cut = P - 1 - tail;
        for (int q = P - 2; q > start; q--)
            if (p[q] == boundary) { cut = q; break; }
        const bool prog = P - 1 - start > chunk;
        auto tc = t0;
        for (int a = start; a < P - 1;) {
            int b = std::min(a + chunk, P - 1);
            if (head > a && head < b) b = head;
            if (h.shrink) b = h.shrink(a, b);
            slot * mid = cut > a && cut < b ? pick(cut, use) : nullptr;
            if (h.chunk(a, b, mid ? cut - a : -1)) {
                if (h.aborted && h.aborted()) {   // 0b: an abort is not a failure; the
                    keys.resize(a + 1);          // rows past a were never written
                    return -1;
                }
                drop();
                return -1;
            }
            if (mid) take_staged(mid, cut);   // stream order: before the next chunk rewrites the stage
            take(b, mid);
            if (prog) {
                h.sync();
                const auto t = clk::now();
                const double ms = std::chrono::duration<double, std::milli>(t - tc).count();
                const double tot = std::chrono::duration<double, std::milli>(t - t0).count();
                const double tps = ms > 0.0 ? 1000.0 * (b - a) / ms : 0.0;
                if (h.prog) h.prog(b, P - 1, tps, tot / 1000.0);
                else {
                    qz_stamp(stderr);
                    fprintf(stderr, "  prefill %d/%d %.0f t/s %.1f s\n", b, P - 1, tps, tot / 1000.0);
                }
                tc = t;
            }
            a = b;
        }
        return start;
    }

private:
    static void chk(hipError_t e) {
        if (e != hipSuccess) { fprintf(stderr, "prefix cache: HIP error %s\n", hipGetErrorString(e)); exit(1); }
    }
    void alloc(slot & sn) {
        for (int i = 0; i < ncard; i++) {
            if (sn.host[i].size() == blobs.size()) continue;
            sn.host[i].assign(blobs.size(), nullptr);
            for (size_t j = 0; j < blobs.size(); j++)
                chk(hipHostMalloc(&sn.host[i][j], blobs[j].bytes, hipHostMallocPortable));
        }
    }
    // Evict the snapshot whose loss costs least: the one with the smallest gap between its
    // neighbours relative to the next position. Never the two newest, `keep`, the head, or
    // the newest snapshot of each of the last few owners (0c, by recency of use): a request
    // that comes back must find its own deepest snapshot even after a wave of others. When
    // no candidate is left, the least recently used, the pinned ones only when all are.
    slot * victim(const slot * keep) {
        std::vector<slot *> live;
        for (auto & sn : slots) if (sn.pos >= 0) live.push_back(&sn);
        std::sort(live.begin(), live.end(), [](const slot * x, const slot * y) { return x->pos < y->pos; });
        // the owners by recency of use, each with its newest snapshot
        std::vector<std::pair<unsigned long, slot *>> own;
        for (auto * sn : live) {
            size_t j = 0;
            while (j < own.size() && own[j].first != sn->owner) j++;
            if (j == own.size()) own.push_back({ sn->owner, sn });
            else if (sn->use > own[j].second->use) own[j].second = sn;
        }
        std::sort(own.begin(), own.end(), [](const auto & x, const auto & y) { return x.second->use > y.second->use; });
        std::vector<slot *> pin;   // the newest of the last 4 owners
        for (int i = 0; i < 4 && i < (int) own.size(); i++) pin.push_back(own[i].second);
        auto pinned = [&](const slot * sn) {
            return sn == keep || sn->pos == head ||
                   std::find(pin.begin(), pin.end(), sn) != pin.end();
        };
        slot * best = nullptr;
        double best_cost = 0;
        const int n = (int) live.size();
        for (int i = 0; i + 2 < n; i++) {
            slot * sn = live[i];
            if (pinned(sn)) continue;
            const int prev = i > 0 ? live[i - 1]->pos : 0, next = live[i + 1]->pos;
            const double cost = (double) (next - prev) / next;
            if (!best || cost < best_cost) { best = sn; best_cost = cost; }
        }
        if (!best) for (auto & sn : slots)
            if (&sn != keep && !pinned(&sn) && (!best || sn.use < best->use)) best = &sn;
        if (!best) for (auto & sn : slots)   // everything pinned: the least recently used
            if (&sn != keep && (!best || sn.use < best->use)) best = &sn;
        return best;
    }
};
