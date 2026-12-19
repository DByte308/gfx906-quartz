// Mistral5 weight and context ledger, in bytes per card. Included inside namespace m5.
#pragma once

// Replicated FP16 keys, values and index keys for each loaded MQA layer.
static int64_t position_bytes(const hparams & h, bool mtp) {
    int64_t elements = 0;
    for (int i = 0; i < NL + mtp; ++i) {
        const layer & l = h.layers[i];
        if (!l.recurrent()) elements += l.n_head_kv * (h.key_length + h.value_length) + h.idx_dim;
    }
    return 2 * elements;
}

struct card_plan {
    int64_t q8 = 0, payload = 0, e8m0 = 0, f32 = 0, host = 0;
    int64_t weights = 0, allocated = 0;
};

// Replay the loader's big-first plane allocations into mem.h's first-fit arena.
// Keep the last chunk's slack and guards out of the space offered for context.
static int64_t weight_allocation(const qz_loader & L) {
    std::vector<size_t> order(L.ts.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return L.ts[a].bytes() > L.ts[b].bytes(); });
    // On MI50, hipMemGetInfo charges large allocations in 2 MiB units.
    // In particular, the 64 KiB arena guard takes a 256 MiB chunk to 258 MiB.
    auto charged = [](size_t size) {
        constexpr size_t granule = 2u << 20;
        return (size + granule - 1) / granule * granule;
    };
    std::vector<size_t> free;
    int64_t direct = 0;
    auto plane = [&](size_t bytes) {
        if (bytes >= QZ_ARENA_BIG) {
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
    };
    for (size_t i : order) {
        const auto & t = L.ts[i];
        if (t.shared || t.host) continue;
        if (t.type == GGML_TYPE_F32) plane(t.bytes());
        else {
            const int64_t vals = t.vstride * t.ne1;
            plane(vals);
            plane(t.bytes() - vals);
        }
    }
    return direct + free.size() * charged(QZ_ARENA_CHUNK + QZ_ARENA_GUARD);
}

// No HIP calls. The same placement hooks serve plan() and the real load.
static bool ledger(const qz_gguf & g, qz_loader & L, int card, card_plan & p) {
    if (!L.plan(g, card)) return false;
    p = {};
    p.host = L.host_bytes;
    p.weights = L.need_bytes;
    for (const auto & t : L.ts) {
        if (t.shared || t.host) continue;
        switch (t.type) {
            case GGML_TYPE_Q8_0: p.q8 += t.bytes(); break;
            case GGML_TYPE_MXFP4:
                p.payload += t.vstride * t.ne1;
                p.e8m0 += t.ne0 / 32 * t.ne1;
                break;
            case GGML_TYPE_F32: p.f32 += t.bytes(); break;
            default: return false;  // check_tensors has already reported unexpected types
        }
    }
    // The first HIP upload stream costs 146 MiB per MI50 at startup (step 02).
    // A probe stream would itself consume another queue during the real load.
    constexpr int64_t upload_queue = 146LL << 20;
    p.allocated = weight_allocation(L) + upload_queue;
    return p.weights == p.q8 + p.payload + p.e8m0 + p.f32;
}

static bool preflight(const card_plan * plans, int ctx, int limit, int64_t per_pos) {
    int64_t fit = limit;
    for (int c = 0; c < QZ_NC; ++c) {
        const card_plan & p = plans[c];
        size_t avail, total;
        if (hipSetDevice(qz_dev_of(c)) != hipSuccess || hipMemGetInfo(&avail, &total) != hipSuccess) {
            fprintf(stderr, "mistral5: cannot query free VRAM on card %d\n", c);
            return false;
        }
        const int64_t room = (int64_t) avail - p.allocated;
        fit = std::min(fit, std::max<int64_t>(0, room) / per_pos);
        fprintf(stderr, "mistral5: card %d bytes: Q8_0=%" PRId64 " Low2=%" PRId64 " E8M0=%" PRId64
                " F32=%" PRId64 " weights=%" PRId64 " host=%" PRId64 " overhead=%" PRId64
                " context=%" PRId64 " need=%" PRId64 " free=%zu\n",
                c, p.q8, p.payload, p.e8m0, p.f32, p.weights, p.host, p.allocated - p.weights,
                ctx * per_pos, p.allocated + ctx * per_pos, avail);
    }
    if (ctx <= fit) return true;
    if (fit) fprintf(stderr, "mistral5: requested context %d is too large, --max-ctx %" PRId64 " fits\n", ctx, fit);
    else fprintf(stderr, "mistral5: insufficient VRAM for weights and one position on every card\n");
    return false;
}
