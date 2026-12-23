// Mistral5 weight and context ledger, in bytes per card. Included inside namespace m5.
#pragma once

// FP16 keys and values (one card's share) and index keys (all of them)
// for each loaded MQA layer.
static int64_t position_bytes(bool mtp) {
    return 2 * (MQA_LAYERS + mtp) * (2 * HD / KV_NC + IDX_DIM);
}

// Replay the loader's big-first plane allocations into mem.h's first-fit arena.
// Only first-fit allocations (including the draft index) can use pool slack.
struct allocation_plan {
    std::vector<size_t> free;
    int64_t direct = 0;
    // On MI50, hipMemGetInfo charges large allocations in 2 MiB units.
    // In particular, the 64 KiB arena guard takes a 256 MiB chunk to 258 MiB.
    static size_t charged(size_t size) {
        constexpr size_t granule = 2u << 20;
        return (size + granule - 1) / granule * granule;
    }
    void plane(size_t bytes, bool pooled = false) {
        if (!pooled && bytes >= QZ_ARENA_BIG) {
            direct += charged(bytes);
            return;
        }
        const size_t n = (bytes + QZ_ARENA_ALIGN - 1) / QZ_ARENA_ALIGN * QZ_ARENA_ALIGN;
        for (size_t & left : free) {
            if (left < n) continue;
            left -= n;
            return;
        }
        free.push_back(QZ_ARENA_CHUNK - n);
    }
    int64_t bytes() const {
        return direct + free.size() * charged(QZ_ARENA_CHUNK + QZ_ARENA_GUARD);
    }
};

struct card_plan {
    int64_t weights = 0, host = 0;
    allocation_plan arena;
    int chunk = CHUNK;
    bool mtp = false;

    int64_t need(int ctx) const {
        auto plan = arena;
        buffers layout;
        layout.visit(ctx, mtp, [&](auto & p, size_t count, const char *, bool pooled) {
            plan.plane(count * sizeof(*p), pooled);
        });
        return plan.bytes() + allocation_plan::charged(layout.layout(ctx, chunk, mtp));
    }
};

static void plan_weights(const qz_loader & L, allocation_plan & plan) {
    std::vector<size_t> order(L.ts.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return L.ts[a].bytes() > L.ts[b].bytes(); });
    for (size_t i : order) {
        const auto & t = L.ts[i];
        if (t.shared || t.host) continue;
        if (t.type == GGML_TYPE_F32) plan.plane(t.bytes());
        else {
            const int64_t vals = t.vstride * t.ne1;
            plan.plane(vals);
            plan.plane(t.bytes() - vals);
        }
    }
}

// No HIP calls. The same placement hooks serve plan() and the real load.
static bool ledger(const qz_gguf & g, qz_loader & L, int card, card_plan & p) {
    if (!L.plan(g, card)) return false;
    p = {};
    p.host = L.host_bytes;
    p.weights = L.need_bytes;
    // Measured untracked HIP startup on each MI50. The upload queue
    // costs 146 MiB, full engine creation another 2 MiB.
    // Opening a probe stream would itself consume another queue.
    constexpr int64_t startup = 148LL << 20;
    plan_weights(L, p.arena);
    p.arena.direct += startup;
    return true;
}

// Keep HIP dispatch scratch available after creation. The resident
// cycle alone uses 120 x 256 lanes with private storage on gfx906.
// This headroom is free at create, not a tracked allocation.
constexpr int64_t dispatch_reserve = 32LL << 20;

// Two virtual ranks draw from one hipMemGetInfo budget. Charge
// each its own arena, queues and dispatch reserve conservatively.
static int64_t physical_need(const card_plan * plans, int c, int ctx) {
    int64_t bytes = 0;
    for (int r = 0; r < QZ_NC; ++r)
        if (qz_card_same_gpu(c,r)) bytes += plans[r].need(ctx);
    return bytes;
}

// The largest context that fits every card.
static int context_fit(const card_plan * plans, int limit) {
    int fit = limit;
    for (int c = 0; c < QZ_NC; ++c) {
        size_t avail, total;
        if (hipSetDevice(qz_dev_of(c)) != hipSuccess || hipMemGetInfo(&avail, &total) != hipSuccess)
            throw std::runtime_error("cannot query free VRAM");
        int lo = 0, hi = fit;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (physical_need(plans, c, mid) + dispatch_reserve*qz_virt <= (int64_t) avail) lo = mid;
            else hi = mid - 1;
        }
        fit = lo;
    }
    return fit;
}

// Leave room for other uses by default. An explicit context can
// still use the full fit of the more constrained card.
static int default_context(const card_plan & p, int fit) {
    return std::min(KV_NC > 1 ? (p.mtp ? 805888 : 1048576) : p.mtp ? 499712 : 640000, fit);
}

// The larger chunk prefills faster but takes VRAM from the context, so
// the automatic choice uses it only when the context is not reduced.
static int choose_chunk(card_plan * plans, int requested, int limit, int chunk) {
    auto fit = [&](int rows) {
        for (int c = 0; c < QZ_NC; ++c) plans[c].chunk = rows;
        return context_fit(plans, limit);
    };
    const bool automatic = chunk == 0;
    const int small = fit(SMALL_CHUNK), large = fit(CHUNK);
    if (automatic) chunk = large >= (requested > 0 ? requested : default_context(plans[0], small)) ? CHUNK : SMALL_CHUNK;
    for (int c = 0; c < QZ_NC; ++c) plans[c].chunk = chunk;
    fprintf(stderr, "mistral5: prefill chunk %d rows (%s), largest context %d with %d rows, %d with %d rows\n",
            chunk, automatic ? "auto" : "set", large, CHUNK, small, SMALL_CHUNK);
    return chunk;
}

// Use the same typed allocation list for preflight and device placement.
// This includes the visible-prefix scratch and the arena space left by the weights.
static int preflight(const card_plan * plans, int requested, int limit) {
    const int fit = context_fit(plans, limit);
    const int ctx = requested > 0 ? requested : default_context(plans[0], fit);
    if (const int shown = std::min(ctx, limit); shown > 0) {
        const double weights = plans[0].weights / 1e9, need = plans[0].need(shown) / 1e9;
        const double context = double(page_count(shown)) * PAGE * position_bytes(plans[0].mtp) / 1e9;
        fprintf(stderr, "mistral5: memory per card: weights %.2f + context %.2f (ctx %d) + state and buffers %.2f = %.2f GB",
                weights, context, shown, need - weights - context, need);
        for (int c = 1; c < QZ_NC; ++c) fprintf(stderr, ", card %d %.2f GB", c, plans[c].need(shown) / 1e9);
        fprintf(stderr, "\nmistral5: pinned host memory: %.2f GB (the token embeddings)\n", plans[0].host / 1e9);
    }
    fprintf(stderr, "mistral5: free VRAM:");
    for (int c = 0; c < QZ_NC; ++c) {
        size_t avail = 0, total = 0;
        if (hipSetDevice(qz_dev_of(c)) == hipSuccess) (void) hipMemGetInfo(&avail, &total);
        fprintf(stderr, " card %d %.1f / %.1f GB", c, avail / 1e9, total / 1e9);
    }
    fprintf(stderr, "\n");
    if (!fit) throw std::runtime_error("insufficient VRAM for weights, workspace and one position");
    if (requested > fit)
        throw std::runtime_error("requested context " + std::to_string(requested) +
                                 " is too large, --max-ctx " + std::to_string(fit) + " fits" +
                                 (plans[0].chunk > SMALL_CHUNK ? " (QZ_M5_CHUNK=2048 leaves room for more)" : ""));
    return ctx;
}
