// Per-card storage. Included in namespace m5 by m5_engine.h.
#pragma once

constexpr int GEMM_TILE = 128;
constexpr size_t mx_bytes = USED * LOCAL_EXP / 32 * (32 + sizeof(float));
constexpr int MOE_SMALL = 256;
constexpr size_t mx_up_bytes = USED * LATENT / 32 * (32 + sizeof(float));
constexpr int VERIFY_ROWS = 4; // up to three drafts plus the target
constexpr int MTP_CONTROLS = 2*VERIFY_ROWS-1; // verifier rows followed by independent draft grids
struct verify_suffix {
    router_ties ties[NL];
    struct kv_row { __half key[HD], value[HD], index[IDX_DIM]; } kv[NL];
};

// One physical charge in qz_mem. The logical ledger uses offsets, since
// several roles deliberately have the same base. Count live bytes per
// stage (including differential checks), excluding alignment and unused
// rows. Sizing, reporting and binding all walk exactly the same layout.
struct workspace {
    enum stage { gdp = 1, mqa = 2, mmq = 4, moe = 8, dense = 16, head = 32, decode = 64, verify = 128 };
    static constexpr unsigned prefill = gdp | mqa | mmq | moe | dense | head;
    unsigned char * base;
    int dev;
    size_t bytes = 0;
    size_t live[8]{}, end[8]{};

    template<class T>
    void put(size_t & at, T *& ptr, size_t count, const char * role, unsigned stages,
             size_t prefill_count = 0, size_t decode_count = 0, size_t verify_count = 0) {
        at = (at + 255) & ~size_t(255);
        if (base) ptr = reinterpret_cast<T *>(base + at);
        const size_t n = count * sizeof(T);
        for (int i = 0; i < 8; ++i) {
            const unsigned bit = 1u << i;
            if (!(stages & bit)) continue;
            const size_t used = bit == decode ? decode_count : bit == verify ? verify_count : prefill_count;
            // Each stage advances monotonically even when another
            // stage starts again at a lower offset.
            if (at < end[i] || used > count)
                throw std::logic_error(std::string("invalid workspace overlap at ") + role);
            end[i] = at + n;
            live[i] += used ? used * sizeof(T) : n;
        }
        if (dev >= 0)
            fprintf(stderr, "mistral5: card %d workspace %-19s offset=%zu bytes=%zu stages=%02x\n",
                    dev, role, at, n, stages);
        at += n;
        bytes = std::max(bytes, at);
    }

    size_t finish() const {
        if (dev >= 0)
            fprintf(stderr, "mistral5: card %d arena=%zu peak=%zu GDP=%zu MQA=%zu MMQ=%zu MoE=%zu "
                    "dense=%zu head=%zu decode=%zu verify=%zu\n", dev, bytes,
                    *std::max_element(live, live+8), live[0], live[1], live[2], live[3],
                    live[4], live[5], live[6], live[7]);
        return bytes;
    }
};

struct buffers {
    // Owning pointers. Only these are registered with the physical ledger.
    ref_layer * device_layers = nullptr;
    cycle_control * control = nullptr;
    float (*state)[NS] = nullptr, (*history)[NH] = nullptr;
    __half (*keys)[HD] = nullptr, (*values)[HD] = nullptr;
    __half (*index_keys)[IDX_DIM] = nullptr, (*draft_index)[IDX_DIM] = nullptr;
    int * pages = nullptr;
    uint8_t * carry = nullptr;
    // The prefix cache can save a message start as well as the chunk
    // end. These stage planes fit in the loader's unused pool space.
    float (*mid_state)[NS] = nullptr, (*mid_history)[NH] = nullptr;
    gdp_tail * mid_tails = nullptr;
    uint8_t * mid_carry = nullptr;
    float (*final_history)[NH] = nullptr;
    router_ties * ties = nullptr;
    unsigned char * arena = nullptr;

    // Non-owning views into arena.
    activations * rows = nullptr;
    cycle_activations * cycle_rows = nullptr;
    q8_input * packed = nullptr, * exp_input = nullptr;
    int * gemm_checks = nullptr;
    static constexpr int max_checks = 512;
    exchange_row * exchange = nullptr;
    gdp_input (*gdp_rows)[HEADS] = nullptr;
    wy_tile<WY> (*wy)[HEADS] = nullptr;
    gdp_tail * tails = nullptr;
    float (*final_state)[NS] = nullptr;
    float * gdp_snapshot = nullptr;
    float * scores = nullptr, * index_scores = nullptr, * logits = nullptr;
    float * dsa_scores = nullptr;
    // Floats a scan may use from dsa_scores on: its own tile, up to kv_part, up to kv_inbox.
    size_t dsa_floats = 0, dsa_floats_part = 0, dsa_floats_inbox = 0;
    int32_t * dsa_own = nullptr, * dsa_count = nullptr;  // selected rows on this card
    float * kv_part = nullptr, * kv_inbox = nullptr;     // [row][PART], own and from the peer
    int32_t * dsa_ids = nullptr, * stripes = nullptr;
    uint8_t * keep = nullptr;
    int32_t * index_ids = nullptr;
    moe_plan plan{};
    unsigned char * mx = nullptr;
    moe_snapshot * snapshots = nullptr;
    int * moe_errors = nullptr;
    head_result * winner = nullptr;
    float * mtp_hidden = nullptr, * draft_hidden = nullptr, * rollback = nullptr;
    float * draft_logits = nullptr, * verify_trace = nullptr;
    verify_suffix * suffix = nullptr;

    size_t layout(int ctx, int chunk, bool mtp, int dev = -1) {
        using W = workspace;
        W w{arena, dev};
        const int n = std::min(ctx, chunk);
        // Shared GEMM epilogues store every row of the last tile. This
        // applies to both activation and reduction destinations. At up
        // to 32 rows every projection takes the small-tile path.
        const int mp = (n + GEMM_TILE-1)/GEMM_TILE*GEMM_TILE;
        const int out = n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : mp;
        const unsigned verify = mtp ? W::verify : 0;
        const unsigned token = W::decode | verify;
        const int width = mtp ? VERIFY_ROWS : 2; // R1 uses slot 1 in MSCHK
        size_t at = 0, cycle = 0;
        // R1 runs to completion before MSCHK launches the persistent
        // grid. Only row zero is live in ordinary decode. Tracing writes
        // the streams in the next NL rows, after prefill has committed
        // every pending WY group and read back the GEMM check status.
        // The verifier keeps two cycle rows live in that same allocation.
        w.put(cycle, cycle_rows, NL+1, "cycle-activations", token, 0, 1, 2);
        w.put(at, rows, out, "chunk-activations", W::prefill, n);
        w.put(at, tails, GDP_LAYERS, "gdp-tail", W::prefill);
        w.put(at, gemm_checks, max_checks, "gemm-checks", W::prefill);
        at = std::max(at, cycle);
        w.put(at, logits, (mtp ? VERIFY_ROWS : 1)*LOCAL_VOCAB,
              "logits", W::head | token, LOCAL_VOCAB, LOCAL_VOCAB);
        w.put(at, winner, 1, "head-exchange", W::head | W::decode);
        if (mtp) w.put(at, mtp_hidden, VERIFY_ROWS*D, "mtp-hidden", W::prefill | token);

        // Independent cursors start at the same offset. The default stream
        // saves any unfinished WY group to tails before the output GEMM.
        size_t scan = at;
        w.put(scan, gdp_rows, n + WY-1, "gdp-input", W::gdp);
        w.put(scan, wy, (n + 2*(WY-1))/WY, "gdp-wy", W::gdp);
        w.put(scan, gdp_snapshot, NS + NH, "gdp-snapshot", W::gdp);

        // MMQ consumes its plan and both packed panels before moe_weighted.
        // Prompt IDs use the slot array only through the embedding launch.
        size_t group = at;
        const int slots = n*USED;
        // The four-bucket Up epilogue writes Down inputs while it is
        // still reading the Up panel. Small chunks reuse one panel.
        w.put(group, mx, n*(mx_bytes + (n > MOE_SMALL ? mx_up_bytes : 0)), "mx-panel", W::mmq);
        w.put(group, plan.offsets, (slots+255)/256, "moe-offsets", W::mmq);
        w.put(group, plan.slot, slots, "moe-slots", W::mmq);
        w.put(group, plan.count, 4, "moe-counts", W::mmq);
        w.put(group, plan.jobs, slots/4+NE, "moe-jobs", W::mmq);

        // Large TP2 pushes target update. TP4 has one inbox per peer.
        // Each hop waits for earlier readers before overwriting a slot,
        // then signals delivery before the consumer reads it.
        w.put(at, exchange, out, "exchange", W::dense | W::moe | token, n, 1, width);
        // The row-at-a-time reference needs only one set of packs.
        w.put(at, exp_input, USED, "expert-q8", W::moe);
        size_t gemm = at;
        w.put(gemm, packed, mp, "gemm-q8", W::dense | W::moe | W::head);
        // Q/K/V and index projections precede attention. The next pack is
        // after the last tile and any taps. Separate stripes from scores,
        // since decode reads both, but share them with prefill's tile.
        w.put(at, scores, LOCAL_Q*ctx, "attention-scores", W::mqa | token);
        w.put(at, index_scores, ctx, "index-scores", W::mqa | token);
        w.put(at, keep, ctx, "index-mask", W::mqa | token);
        w.put(at, index_ids, INDEX_K, "index-top-k", W::mqa | token);
        if (ctx > INDEX_K) {
            size_t tile = at;
            const int m = std::min(n, DSA_ROWS);
            w.put(tile, dsa_ids, size_t(n)*INDEX_K, "dsa-id-tile", W::mqa);
            dsa_floats = std::min<int64_t>(int64_t(m)*ctx, std::max(ctx, DSA_FLOATS));
            w.put(tile, dsa_scores, dsa_floats, "dsa-score-tile", W::mqa);
            dsa_floats_part = dsa_floats_inbox = dsa_floats;
        }
        if (KV_NC > 1) {
            // The scan ends before this card writes its own rows and parts, so its scores may run
            // over them. The peer can write the inbox earlier: keep that at the top of the space
            // the other stages already take, clear of the scores.
            size_t tile = w.end[1];
            const size_t scan = tile/sizeof(float);
            auto room = [&](size_t end) { return dsa_floats + (end/sizeof(float) - scan); };
            if (ctx > INDEX_K) {
                w.put(tile, dsa_own, size_t(n)*INDEX_K, "dsa-own-rows", W::mqa);
                w.put(tile, dsa_count, n, "dsa-own-counts", W::mqa);
            }
            w.put(tile, kv_part, size_t(n)*PART, "mqa-part", W::mqa);
            const size_t inbox = size_t(n)*PART*sizeof(float), part = tile - inbox;
            if (w.bytes > inbox) tile = std::max(tile, (w.bytes - inbox) & ~size_t(255));
            w.put(tile, kv_inbox, size_t(n)*PART, "mqa-inbox", W::mqa);
            if (ctx > INDEX_K) {
                dsa_floats_part = room(part);
                dsa_floats_inbox = room(tile - inbox);
            }
        }
        // Radix histograms (8 KB) during index(), reused as flash-attention partials
        // (VERIFY_ROWS * MQ * 32 * (HD + 2) floats) during attention(). Two rows are
        // live, so the joined parts of a split cache fit behind them.
        const size_t flash_words = std::max<size_t>(32*(INDEX_K+1), size_t(VERIFY_ROWS)*MQ*32*(HD+2));
        w.put(at, stripes, flash_words, "decode-stripes", token);
        // Only the fused prediction needs the state after the last
        // row while the live state still holds P-1. It lives across
        // all subsequent prefill work, but never a differential MoE
        // replay (prompt_rows runs that diagnostic unfused).
        size_t prediction = w.bytes;
        w.put(prediction, final_state, GDP_LAYERS, "gdp-final-state", W::gdp | W::mqa | W::dense | W::head);

        // A differential run retains both the original streams and R1's
        // answer across MMQ, the two reductions and the shared dense FFN.
        size_t check = std::max(group, gemm);
        w.put(check, snapshots, n, "moe-snapshot", W::mmq | W::moe);
        w.put(check, moe_errors, 10, "moe-errors", W::mmq | W::moe);

        if (mtp) {
            // The draft output and verification checkpoints must survive
            // reuse of the cycle activation, score and exchange scratch.
            w.put(at, draft_hidden, D, "mtp-output", verify);
            w.put(at, draft_logits, LOCAL_VOCAB, "draft-logits", verify);
            w.put(at, verify_trace, VERIFY_ROWS*NL*HC*D, "verify-trace", verify);
            w.put(at, suffix, VERIFY_ROWS-1, "verify-suffix", verify);
            w.put(at, rollback, (VERIFY_ROWS-1)*GDP_LAYERS*(NS+NH), "mtp-rollback", verify);
        }
        return w.finish();
    }

    // The ninth index plane fits a guarded chunk even at the training
    // limit. Use first-fit explicitly to consume the loader's unused tail.
    template<class F>
    void visit(int ctx, bool mtp, F f) {
        const size_t rows = size_t(page_count(ctx))*PAGE;
        const size_t positions = rows * (MQA_LAYERS + mtp);
        f(pages, page_count(ctx), "kv-pages", false);
        f(carry, 1, "gdp-carry", false);
        f(mid_carry, 1, "gdp-stage-carry", false);
        f(mid_state, GDP_LAYERS, "gdp-stage-state", false);
        f(mid_history, GDP_LAYERS, "gdp-stage-history", false);
        f(mid_tails, GDP_LAYERS, "gdp-stage-tail", false);
        f(final_history, GDP_LAYERS, "gdp-final-history", false);
        f(device_layers, NL + mtp, "cycle-layers", false);
        f(control, mtp ? MTP_CONTROLS : 1, "cycle-control", false);
        f(state, GDP_LAYERS, "gdp-state", false);
        f(history, GDP_LAYERS, "conv-history", false);
        f(ties, NL + mtp, "router-ties", false);
        f(keys, positions/KV_NC, "keys-f16", false);
        f(values, positions/KV_NC, "values-f16", false);
        f(index_keys, rows*MQA_LAYERS, "index-keys-f16", false);
        if (mtp) f(draft_index, rows, "mtp-index-keys-f16", rows*sizeof(*draft_index) <= QZ_ARENA_CHUNK);
    }

    // A small chunk should also shrink the physical allocation. Avoid
    // opening a 256 MiB pool for an arena just under the 64 MiB cutoff.
    void allocate_workspace(int ctx, int chunk, bool mtp, int dev) {
        const size_t bytes = layout(ctx, chunk, mtp);
        M5_HIP(hipMalloc((void **)&arena, bytes));
        qz_mem_add(arena, bytes, "workspace");
        layout(ctx, chunk, mtp, dev);
    }
};
