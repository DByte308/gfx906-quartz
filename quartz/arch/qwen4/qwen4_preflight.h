// qwen4 start-up memory check (as qwen35_preflight.h / ink2_preflight.h): the per-card
// VRAM ledger from the GGUF and the context, the pinned host memory for the token
// embedding and the PLE table, and the refusal with the largest context that fits.
// q40_ledger needs no GPU (QZ_QWEN4_PLAN=1 stops there); q40_vram_check asks the cards.
// Included inside namespace q40, after qwen4_tp.h.
#pragma once

#include <sys/stat.h>

// The size of a file in bytes, 0 when it cannot be read (QZ_MMPROJ's ledger term)
inline double q40_file_bytes(const char * p) {
    struct stat st;
    return p && stat(p, &st) == 0 ? (double) st.st_size : 0.0;
}

// the drafter runs on the head pair: not in the 4-way build (make tp4_tp), MTP alone there
inline bool q40_dflash2_enabled() {
    return Q4_TP == 2 && !qz_env_on("QZ_PLAIN") && qz_env_str("QZ_DRAFTER") != nullptr &&
           qz_env_int("QZ_QWEN4_DFLASH2", 1) != 0 && qz_env_int("QWEN4_PREFILL", 1) != 0;
}

inline bool q40_switch_enabled() {
    return q40_dflash2_enabled() && qz_env_int("QZ_QWEN4_SWITCH", 1) != 0 &&
           !qz_env_on("QZ_NO_SWITCH");
}

inline bool q40_mtp_enabled() {
    return qz_env_int("QZ_QWEN4_MTP", 1) != 0 && !qz_env_on("QZ_PLAIN") &&
           (!q40_dflash2_enabled() || q40_switch_enabled()) && qz_env_int("QWEN4_PREFILL", 1) != 0;
}

// Trunk KV, and for sparse attention the replicated raw and pooled keys, converted
// indexer weights, and the query, score and keep buffers for prefill and decode.
inline double q40_ctx_bytes(int ctx) {
    // the fuller stage's attention layers (the last stage carries MTP's)
    const int s0 = q4_stage_attn(0), s1 = q4_stage_attn(Q4_PP - 1) + (q40_mtp_enabled() ? 1 : 0);
    const int layers = s0 > s1 ? s0 : s1;
    const double row_bytes = Q4_KV_Q8 ? (double) (HD * sizeof(int8_t) + (HD / 32) * sizeof(__half))
                                      : (double) (HD * sizeof(__half));
    const double kv = (double) layers * (HKV / 2) * 2 * row_bytes * ctx;
    if (ctx <= QSA_FIRST) return kv;
    const int pools = ctx / CRATIO;
    const double keys = (double) layers * (ctx + pools) * IDXD * sizeof(__half);
    const double weights = (double) layers * (NIDX + 1) * IDXD * D * sizeof(float);
    const double pf = (double) P4_M * ((NIDX + 1) * IDXD * sizeof(float) + pools * sizeof(uint8_t)
                         + (pools > IDX_TOPK / CRATIO ? pools * sizeof(float) : 0));
    const double decode = NIDX * IDXD * sizeof(float) + pools * (sizeof(float) + sizeof(uint8_t));
    return kv + keys + weights + pf + decode;
}

// The fixed part per card: the GDN state of one sequence (f32 S x S per v head, conv
// windows), then activations, prefill buffers and the HIP runtime's share. The last two are
// estimates until the engine exists (M2/M3 measure them, as qwen35 and inkling2 did).
constexpr double Q40_PF_FIXED = 1.5e9, Q40_PF_HEADROOM = 0.25e9;
inline double q40_state_bytes() {
    const int nrecr = q4_stage_recr(0) > q4_stage_recr(Q4_PP - 1) ? q4_stage_recr(0) : q4_stage_recr(Q4_PP - 1);
    const double s = (double) nrecr * (HV / Q4_TP) * SS * SS * 4;
    const double conv = (double) nrecr * (NCONV - 1) * (CCH / Q4_TP) * 4;
    const double ple = (double) (NCONV - 1) * NGRAM * HCD * 4;   // the dilated conv history
    return s + conv + ple;
}

constexpr int Q40_PREFIX_SLOTS = 6;
// the carried round's blob per card (greedy MTP): the staged GDN / PLE
// replay rows (Q4_TMAX = 3 verify rows, 2 staged per GDN layer), the round's hiddens
inline double q40_round_bytes() {
    constexpr int Q40_ROUND_ROWS = 2;   // Q4_TMAX - 1, qwen4_cycle.h
    const int nrecr = q4_stage_recr(0) > q4_stage_recr(Q4_PP - 1) ? q4_stage_recr(0) : q4_stage_recr(Q4_PP - 1);
    const double gdn = (double) nrecr * Q40_ROUND_ROWS * (2 * (CCH / Q4_TP) + 2 * (HV / Q4_TP)) * 4;
    return gdn + (double) (Q40_ROUND_ROWS + 3) * HCD * 4 + 64;
}
inline bool q40_batched_prefill() {
    const char * mode = qz_env_str("QWEN4_PREFILL");
    return !mode || strcmp(mode, "0") != 0;
}
inline bool q40_prefix_enabled() {
    const char * mode = qz_env_str("QZ_QWEN4_PREFIX");
    return q40_batched_prefill() && (!mode || strcmp(mode, "0") != 0);
}

// With --mmproj both cards grow by the projector's split weights plus scratch, and one by
// another ~0.3 GB once an image is encoded; the projector is 0.90 GB, so budget its file
// size + 1 GB, as qwen35_preflight.h does.
constexpr double Q40_PF_MMPROJ_EXTRA = 1.0e9;

struct q40_plan {
    double w[QZ_NC] = {};     // VRAM weights per card
    double host = 0;          // pinned host: token embedding, PLE table and prefix checkpoints
    double snapshots = 0;
    double ctx_b = 0, fixed = 0;
    double vision = 0;        // the --mmproj term per card (QZ_MMPROJ), 0 without one
    double need(int c) const { return w[c] + ctx_b + fixed + vision; }
};

// the loader's placement hooks for card c: the TP slice, the two host tensors on card 0
// (pinned, mapped for every GPU), skipped on the others (they share card 0's copy)
inline void q40_hooks(qz_loader & L, int c) {
    L.slice = q40_tp_slice;
    if (c == 0) L.host = q40_host_tensor;
    L.skip = [c](const char * name) { return q40_skip_tensor(c, name); };
}

// the ledger, from the GGUF alone (no GPU call); false when a plan fails
inline bool q40_ledger(const qz_gguf & g, int ctx, q40_plan & p, const double * draft_bytes, double draft_host) {
    for (int c = 0; c < QZ_NC; c++) {
        qz_loader L;
        q40_hooks(L, c);
        if (!L.plan(g, c)) return false;
        p.w[c] = (double) L.need_bytes + (draft_bytes ? draft_bytes[c] : 0);
        if (c == 0) p.host = (double) L.host_bytes + draft_host;
    }
    if (q40_prefix_enabled()) {
        p.snapshots = Q40_PREFIX_SLOTS * QZ_NC *
            (q40_state_bytes() + (q40_mtp_enabled() ? HCD * sizeof(float) : 0));
        if (q40_mtp_enabled())
            p.snapshots += Q40_PREFIX_SLOTS * QZ_NC * q40_round_bytes();
        p.host += p.snapshots;
    }
    p.ctx_b = q40_ctx_bytes(ctx);
    p.fixed = q40_state_bytes() + Q40_PF_FIXED + Q40_PF_HEADROOM;
    if (q40_mtp_enabled())
        p.fixed += q40_state_bytes() + (double) P4_M * HCD * sizeof(float) + 32e6;
    if (qz_env_int("QZ_KV_POOL", 1) != 0 && qz_env_int("QZ_SCHED_BATCH", 1) != 0)
        p.fixed += 4.0 * q40_state_bytes() + (q40_mtp_enabled() ? 4.0 * 256.0 * HCD * sizeof(float) : 0.0);
    char vterm[48] = "";
    if (p.vision > 0) snprintf(vterm, sizeof vterm, " + vision %.2f", p.vision / 1e9);
    fprintf(stderr, "qwen4: memory per card: weights %.2f + context/indexer %.2f (ctx %d) + state and buffers %.2f%s = %.2f GB",
            p.w[0] / 1e9, p.ctx_b / 1e9, ctx, p.fixed / 1e9, vterm, p.need(0) / 1e9);
    for (int c = 1; c < QZ_NC; c++) fprintf(stderr, ", card %d %.2f GB", c, p.need(c) / 1e9);
    fprintf(stderr, "\nqwen4: pinned host memory: %.2f GB (including %.2f GB of prefix checkpoints)\n",
            p.host / 1e9, p.snapshots / 1e9);
    return true;
}

// MemAvailable from /proc/meminfo in bytes, 0 when unreadable
inline double q40_host_avail() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    double kb = 0;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
    fclose(f);
    return kb * 1024;
}

// 0 when the pinned host memory fits, 1 when refused. Pinned pages cannot be swapped or
// reclaimed, so 10% of what is available stays free.
inline int q40_host_check(const q40_plan & p) {
    const double avail = q40_host_avail();
    if (avail <= 0) return 0;
    fprintf(stderr, "qwen4: host memory available %.1f GB, pinning %.1f GB\n", avail / 1e9, p.host / 1e9);
    if (p.host <= 0.9 * avail) return 0;
    fprintf(stderr, "qwen4: the model and prefix checkpoints need %.1f GB of pinned host memory, %.1f GB is available:"
                    " close other programs or add RAM\n", p.host / 1e9, avail / 1e9);
    if (qz_env_on("QZ_NO_PREFLIGHT")) { fprintf(stderr, "qwen4: QZ_NO_PREFLIGHT set: loading anyway\n"); return 0; }
    return 1;
}

// 0 when it fits on every card (or cannot be sized here), 1 when refused
inline int q40_vram_check(const q40_plan & p, int ctx) {
    double free_b[QZ_NC] = {}, total_b[QZ_NC] = {};
    for (int c = 0; c < QZ_NC; c++) {
        size_t fr = 0, tot = 0;
        if (hipSetDevice(qz_dev_of(c)) != hipSuccess || hipMemGetInfo(&fr, &tot) != hipSuccess) return 0;
        free_b[c] = (double) fr; total_b[c] = (double) tot;
    }
    (void) hipSetDevice(qz_dev_of(0));
    fprintf(stderr, "qwen4: free VRAM:");
    for (int c = 0; c < QZ_NC; c++) fprintf(stderr, " card %d %.1f / %.1f GB", c, free_b[c] / 1e9, total_b[c] / 1e9);
    fprintf(stderr, "\n");
    int bad = -1;
    for (int c = 0; c < QZ_NC; c++)
        if (p.need(c) > free_b[c] && (bad < 0 || p.need(c) - free_b[c] > p.need(bad) - free_b[bad])) bad = c;
    if (bad < 0) return 0;
    // the largest context that fits on every card
    int fit = 0;
    for (int lo = 1024, hi = ctx; lo <= hi; ) {
        const int mid = lo + (hi - lo) / 2;
        bool ok = true;
        for (int c = 0; c < QZ_NC; c++) ok = ok && p.need(c) - p.ctx_b + q40_ctx_bytes(mid) <= free_b[c];
        if (ok) { fit = mid; lo = mid + 1; } else hi = mid - 1;
    }
    fit = fit / 1024 * 1024;
    fprintf(stderr, "qwen4: card %d (HIP %d) has %.1f of %.1f GB free and this start needs about %.1f GB\n",
            bad, qz_dev_of(bad), free_b[bad] / 1e9, total_b[bad] / 1e9, p.need(bad) / 1e9);
    if (total_b[bad] - free_b[bad] > 1.0e9)
        fprintf(stderr, "        %.1f GB of it is already in use: another process (an old server?) may hold it\n",
                (total_b[bad] - free_b[bad]) / 1e9);
    if (fit >= 1024) fprintf(stderr, "        --max-ctx %d fits\n", fit);
    else fprintf(stderr, "        even --max-ctx 1024 does not fit: free the card\n");
    if (qz_env_on("QZ_NO_PREFLIGHT")) { fprintf(stderr, "qwen4: QZ_NO_PREFLIGHT set: loading anyway\n"); return 0; }
    return 1;
}
