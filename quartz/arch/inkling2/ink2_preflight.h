// inkling2 start-up memory check, run before the weight load (as qwen35_preflight.h). It
// compares the memory each card needs for the requested context with what the card has
// free. Included inside namespace ink2, after ink2_kernels.h and ink2_dspark.h.

// what grows with the context, per card, as ink2_engine::alloc carves it: the page pool (ctx
// rows plus the sink page, rounded to 32 pages, INK_KV_SUB subpages: the 8 full-attention
// slots' K / V and the DSpark context K / V, allocated with or without the drafter), the 40
// SWA slots' rings (PF_RING rows) and the conv histories of the sequence and the batch slots.
inline double ink2_ctx_bytes(int ctx) {
    const double pages = (double) (((ctx + 63) / 64 + 1 + 31) / 32 * 32);
    double b = pages * INK_KV_SUB * 64 * KVL * 2;
    for (int s = 0; s < NAPP; s++)
        if (!is_full(slot_phys(s))) b += 2.0 * PF_RING * KVL * 2;
    return b + (double) (1 + INK_SLOTS) * NAPP * 3 * CHL * 4;
}
// the batch slots (QZ_INK_SLOTS, ink2_engine::alloc_slots): per slot, the SWA rings of
// SL_RING rows and the page table. The load allocates them after the weights from what is
// left (fewer when it runs short); the check counts all of them.
inline double ink2_slot_bytes() {
    const int ns = std::min(qz_env_int("QZ_INK_SLOTS", 8), INK_SLOTS);
    if (ns < 2) return 0;
    return ns * (2.0 * (NAPP - 8) * SL_RING * KVL * 2 + INK_PTAB_MAX * 4.0);
}
// the fixed part: the activations (VR rows, the wide verify's VR_W rows), the batched
// prefill's buffers and the HIP runtime's share. INK_PF_DS0 / DS1 cover the drafter's work
// buffers (the head fold on both cards, the Markov chain on card 0); its weight slices are
// sized from the GGUF instead. 256 MB of headroom on top.
constexpr double INK_PF_FIXED = 1.5e9, INK_PF_DS0 = 0.25e9, INK_PF_DS1 = 0.2e9, INK_PF_HEADROOM = 0.25e9;

// each card's copies of the other cards' two prefill partial slots (ink2_prefill.h PARTP),
// 2 x PF_M x D floats per other card, under either link
inline double ink2_partp_bytes() { return 2.0 * (QZ_NC - 1) * PF_M * D * 4; }

// the vision encoder (QZ_MMPROJ, set by the server's --mmproj) on card 0. Covers the weight
// file and its activations at the 4096-token image limit.
constexpr double INK_PF_VIS = 1.15e9;
inline double ink2_vis_bytes() {
    const char * p = qz_env_str("QZ_MMPROJ");
    if (!p) return 0;
    FILE * f = fopen(p, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    const double b = (double) ftell(f);
    fclose(f);
    return b + INK_PF_VIS;
}

// the drafter's weights on card c (its slices, the Markov chain on card 0), 0 if unreadable
inline double ink2_ds_weight_bytes(const char * path, int c) {
    qz_gguf g;
    if (!path || !g.open(path)) return 0;
    qz_loader L;
    L.slice = ink2_ds_tp_slice;
    if (c != 0) L.skip = ink2_dspark::chain_only;
    return L.plan(g, c) ? (double) L.need_bytes : 0;
}

// 0 when it fits or cannot be sized here (the load reports the problem), 1 when refused
inline int ink2_vram_check(const qz_gguf & g, int ctx, const char * dspark) {
    const bool ds = dspark != nullptr;
    double need[QZ_NC], free_b[QZ_NC], total_b[QZ_NC], w[QZ_NC];
    for (int c = 0; c < QZ_NC; c++) {
        qz_loader L;
        L.slice = ink2_tp_slice;
        if (!L.plan(g, c)) return 0;
        size_t fr = 0, tot = 0;
        if (hipSetDevice(qz_dev_of(c)) != hipSuccess || hipMemGetInfo(&fr, &tot) != hipSuccess) return 0;
        w[c] = (double) L.need_bytes; free_b[c] = (double) fr; total_b[c] = (double) tot;
        need[c] = w[c] + ink2_ctx_bytes(ctx) + ink2_slot_bytes() + INK_PF_FIXED + INK_PF_HEADROOM + ink2_partp_bytes() +
                  (ds ? ink2_ds_weight_bytes(dspark, c) + (c == 0 ? INK_PF_DS0 : INK_PF_DS1) : 0.0) +
                  (c == 0 ? ink2_vis_bytes() : 0.0);
    }
    (void) hipSetDevice(qz_dev_of(0));
    // GPU g carries cards g, g + nphys, ..: their needs add up against its free memory
    const int ng = qz_nphys;
    auto gneed = [&](int g, int cx) {
        double t = 0;
        for (int c = g; c < QZ_NC; c += ng) t += need[c] - ink2_ctx_bytes(ctx) + ink2_ctx_bytes(cx);
        return t;
    };
    if (QZ_NC == 2 && ng == 2) {
        // the parts card 0 adds on top: the drafter's weights and work buffers, the vision encoder
        char extra[96] = "";
        const double dsx = ds ? ink2_ds_weight_bytes(dspark, 0) + INK_PF_DS0 : 0.0, vis = ink2_vis_bytes();
        if (dsx > 0) snprintf(extra, sizeof(extra), " + DSpark %.1f", dsx / 1e9);
        if (vis > 0) snprintf(extra + strlen(extra), sizeof(extra) - strlen(extra), " + vision %.1f", vis / 1e9);
        fprintf(stderr, "inkling2: memory per card: weights %.1f + context %.1f (ctx %d) + batch slots %.1f + buffers %.1f%s = %.1f GB on card 0, %.1f on card 1; free %.1f and %.1f GB\n",
                w[0] / 1e9, ink2_ctx_bytes(ctx) / 1e9, ctx, ink2_slot_bytes() / 1e9,
                (INK_PF_FIXED + INK_PF_HEADROOM + ink2_partp_bytes()) / 1e9, extra,
                need[0] / 1e9, need[1] / 1e9, free_b[0] / 1e9, free_b[1] / 1e9);
    }
    else {
        fprintf(stderr, "inkling2: memory per card: weights %.1f + context %.1f (ctx %d) + batch slots %.1f + buffers %.1f = %.1f GB on card 0; per GPU",
                w[0] / 1e9, ink2_ctx_bytes(ctx) / 1e9, ctx, ink2_slot_bytes() / 1e9,
                (INK_PF_FIXED + INK_PF_HEADROOM + ink2_partp_bytes()) / 1e9, need[0] / 1e9);
        for (int g = 0; g < ng; g++) fprintf(stderr, " HIP %d %.1f / %.1f free", qz_dev_of(g), gneed(g, ctx) / 1e9, free_b[g] / 1e9);
        fprintf(stderr, "\n");
    }
    int bad = -1;
    for (int g = 0; g < ng; g++)
        if (gneed(g, ctx) > free_b[g] && (bad < 0 || gneed(g, ctx) - free_b[g] > gneed(bad, ctx) - free_b[bad])) bad = g;
    if (bad < 0) return 0;
    int fit = 0;                                   // the largest context that fits on every GPU
    for (int lo = 1024, hi = ctx; lo <= hi; ) {
        const int mid = lo + (hi - lo) / 2;
        bool ok = true;
        for (int g = 0; g < ng; g++) ok = ok && gneed(g, mid) <= free_b[g];
        if (ok) { fit = mid; lo = mid + 1; } else hi = mid - 1;
    }
    fit = fit / 1024 * 1024;
    if (ng == QZ_NC)
        fprintf(stderr, "inkling2: card %d (HIP %d) has %.1f of %.1f GB free and this start needs about %.1f GB\n",
                bad, qz_dev_of(bad), free_b[bad] / 1e9, total_b[bad] / 1e9, need[bad] / 1e9);
    else
        fprintf(stderr, "inkling2: HIP %d (cards %d..) has %.1f of %.1f GB free and this start needs about %.1f GB there\n",
                qz_dev_of(bad), bad, free_b[bad] / 1e9, total_b[bad] / 1e9, gneed(bad, ctx) / 1e9);
    if (total_b[bad] - free_b[bad] > 1.0e9)
        fprintf(stderr, "        %.1f GB of it is already in use: another process (an old server?) may hold it\n",
                (total_b[bad] - free_b[bad]) / 1e9);
    if (fit >= 1024) fprintf(stderr, "        --max-ctx %d fits\n", fit);
    else fprintf(stderr, "        even --max-ctx 1024 does not fit: free the card\n");
    if (qz_env_on("QZ_NO_PREFLIGHT")) {
        fprintf(stderr, "inkling2: QZ_NO_PREFLIGHT set: loading anyway\n");
        return 0;
    }
    return 1;
}
