// Fixed-token diagnostic included inside q40 after qwen4_prefill.h. Production
// decode does not call it. Every comparison uses the same loaded target.
#pragma once

struct q4_verify_probe_diff {
    float error = 0.f, scale = 0.f;
    size_t changed = 0;

    void add(const float * have, const float * want, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(have[i]) || !std::isfinite(want[i])) {
                fprintf(stderr, "qwen4 verify probe: nonfinite tensor\n");
                throw qr_error{};
            }
            error = std::max(error, std::abs(have[i] - want[i]));
            scale = std::max(scale, std::abs(want[i]));
            changed += memcmp(have + i, want + i, sizeof(float)) != 0;
        }
    }

    float relative() const { return error / std::max(scale, 1.e-30f); }
};

struct q4_verify_probe {
    static constexpr int block = 8;
    static constexpr int widths[] = {2, 3, 4, 8};
    q4p_engine engine;
    int pick_mismatches = 0;
    float worst_logits[Q4_TMAX + 1] = {};
    float worst_state[Q4_TMAX + 1] = {};

    int reset_prompt(const int32_t * tokens, int n) {
        engine.toks.clear();
        for (int c = 0; c < 2; ++c) {
            engine.on(c);
            QR_CHECK(hipMemsetAsync(engine.C[c].recurrent, 0, QR_RECURRENT * sizeof(float), engine.P[c].st));
            QR_CHECK(hipStreamSynchronize(engine.P[c].st));
        }
        return engine.run_prompt(tokens, n);
    }

    void compare_pick(int have, int want, int width, int pos, const char * phase) {
        if (have == want) return;
        ++pick_mismatches;
        fprintf(stderr, "qwen4 verify probe: %s T=%d pos=%d picked %d, serial %d\n",
                phase, width, pos, have, want);
    }

    static void print_picks(const int * picks, int rows) {
        for (int i = 0; i < rows; ++i) printf(" %d", picks[i]);
        printf("\n");
    }

    void fixed(const int32_t * prompt, int n, const int32_t * input) {
        const int next = reset_prompt(prompt, n);
        std::array<int, block> picks{};
        std::array<std::vector<float>, Q4_TMAX> logits;
        for (int row = 0; row < block; ++row) {
            picks[row] = engine.step(input[row], n + row);
            if (row < Q4_TMAX) {
                engine.fetch_logits();
                logits[row] = engine.last_logits;
            }
        }
        int accepted = 0;
        while (accepted + 1 < block && picks[accepted] == input[accepted + 1]) ++accepted;
        printf("serial anchor %d, input anchor %d, accepted prefix %d/%d, picks",
               next, input[0], accepted, block - 1);
        print_picks(picks.data(), block);

        for (int width : widths) {
            reset_prompt(prompt, n);
            // This variant writes the logits and leaves each rank's argmax for
            // inspection. The replay check below also exercises device selection.
            engine.verify(width, input, n, 0);
            std::array<int, Q4_TMAX> got{};
            q4_verify_probe_diff diff;
            std::vector<float> card_logits(engine.nvl);
            for (int row = 0; row < width; ++row) {
                got[row] = engine.best_token(row);
                compare_pick(got[row], picks[row], width, n + row, "fixed rows");
                // Per-row diagnostic: rel error, bitwise-diff count and both
                // paths' top-1 (value, index) so near-ties are distinguishable
                // from a real forward difference.
                q4_verify_probe_diff rdiff;
                float w_top1 = -INFINITY, w_top2 = -INFINITY; int w_top1i = -1;
                float h_top1 = -INFINITY; int h_top1i = -1;
                for (int c = 0; c < 2; ++c) {
                    engine.on(c);
                    QR_CHECK(hipMemcpy(card_logits.data(), engine.Y[c].rows[row].logits,
                                       (size_t) engine.nvl * sizeof(float), hipMemcpyDeviceToHost));
                    const float * want = logits[row].data() + (size_t) c * engine.nvl;
                    rdiff.add(card_logits.data(), want, engine.nvl);
                    for (int r = 0; r < engine.nvl; ++r) {
                        if (want[r] > w_top1) { w_top2 = w_top1; w_top1 = want[r]; w_top1i = c * engine.nvl + r; }
                        else if (want[r] > w_top2) w_top2 = want[r];
                        if (card_logits[r] > h_top1) { h_top1 = card_logits[r]; h_top1i = c * engine.nvl + r; }
                    }
                    diff.add(card_logits.data(), want, engine.nvl);
                }
                printf("  row %d pos %d: rel %.6g, %zu/%d logits differ, serial top1 %d=%.5f (2nd %.5f), verify top1 %d=%.5f\n",
                       row, n + row, rdiff.relative(), rdiff.changed, 2 * engine.nvl,
                       w_top1i, w_top1, w_top2, h_top1i, h_top1);
            }
            worst_logits[width] = std::max(worst_logits[width], diff.relative());
            printf("fixed T=%d: %zu logit values differ bitwise, rel %.6g, picks",
                   width, diff.changed, diff.relative());
            print_picks(got.data(), width);
        }
    }

    void replay(const int32_t * prompt, int n, int width) {
        // The last round rejects its first candidate, so the state stored at
        // its anchor includes all earlier accepted rows without pending replay.
        const int accepts[] = {0, width - 1, width - 2, 0};
        const int count = std::accumulate(std::begin(accepts), std::end(accepts), (int) std::size(accepts));
        std::vector<int> greedy(count + 1);
        greedy[0] = reset_prompt(prompt, n);
        for (int i = 0; i < count; ++i) greedy[i + 1] = engine.step(greedy[i], n + i);
        std::vector<float> want[2] = {std::vector<float>(QR_RECURRENT), std::vector<float>(QR_RECURRENT)};
        for (int c = 0; c < 2; ++c) {
            engine.on(c);
            QR_CHECK(hipMemcpy(want[c].data(), engine.C[c].recurrent, QR_RECURRENT * sizeof(float), hipMemcpyDeviceToHost));
        }

        reset_prompt(prompt, n);
        int done = 0, pending = 0;
        for (int accept : accepts) {
            int seq[Q4_TMAX] = {}, got[Q4_TMAX] = {};
            for (int i = 0; i < width; ++i)
                seq[i] = i <= accept ? greedy[done + i] : (greedy[done + accept + 1] + i) % VOCAB;
            engine.verify(width, seq, n + done, pending, got);
            for (int i = 0; i <= accept; ++i)
                compare_pick(got[i], greedy[done + i + 1], width, n + done + i, "lazy replay");
            // Keep the oracle's acceptance schedule even after a difference so
            // subsequent rounds see the identical committed token sequence.
            engine.toks.insert(engine.toks.end(), seq, seq + accept + 1);
            done += accept + 1;
            pending = accept;
        }
        q4_verify_probe_diff conv, gdn, ple;
        std::vector<float> have(QR_RECURRENT);
        for (int c = 0; c < 2; ++c) {
            engine.on(c);
            QR_CHECK(hipMemcpy(have.data(), engine.C[c].recurrent, QR_RECURRENT * sizeof(float), hipMemcpyDeviceToHost));
            size_t offset = 0;
            for (int il = 0; il < NL; ++il) {
                if (!engine.C[c].ly[il].recr) continue;
                conv.add(have.data() + offset, want[c].data() + offset, QR_GDN_HIST);
                offset += QR_GDN_HIST;
                gdn.add(have.data() + offset, want[c].data() + offset, QR_GDN_STATE);
                offset += QR_GDN_STATE;
            }
            ple.add(have.data() + offset, want[c].data() + offset, QR_PLE_HIST);
        }
        worst_state[width] = std::max({worst_state[width], conv.relative(), gdn.relative(), ple.relative()});
        printf("replay T=%d: committed %d rows, relative state error conv %.6g (%zu values differ), "
               "GDN %.6g (%zu), PLE %.6g (%zu)\n", width, done, conv.relative(), conv.changed,
               gdn.relative(), gdn.changed, ple.relative(), ple.changed);
    }
};

extern "C" int qz_qwen4_verify_probe(const char * model, const int32_t * prompts, const int32_t * lengths,
                                     const int32_t * proposals, int cases) try {
    if (!model || !prompts || !lengths || !proposals || cases < 1 || QZ_NC != 2) return -1;
    constexpr int reserve = 4 * Q4_TMAX + q4_verify_probe::block;
    int capacity = 0;
    const auto token = [](int id) { return id >= 0 && id < VOCAB; };
    const int32_t * prompt = prompts;
    for (int i = 0; i < cases; ++i) {
        const int n = lengths[i];
        const int32_t * draft = proposals + (size_t) i * q4_verify_probe::block;
        if (n < 1 || n > QSA_MAXCTX - reserve || !std::all_of(prompt, prompt + n, token) ||
            !std::all_of(draft, draft + q4_verify_probe::block, token)) {
            fprintf(stderr, "qwen4 verify probe: invalid case %d\n", i + 1);
            return -1;
        }
        capacity = std::max(capacity, n + reserve);
        prompt += n;
    }

    qz_gguf g;
    auto probe = std::make_unique<q4_verify_probe>();
    auto & engine = probe->engine;
    if (!g.open(model) || !parse(g, engine.hp) || !check_tensors(g)) return -1;
    if (qz_dev_select() || qz_link_check()) return -1;
    engine.capacity = capacity;
    engine.use_verify = true;
    if (!engine.load(model, g) || !engine.pf_alloc()) return -1;

    prompt = prompts;
    for (int i = 0; i < cases; ++i) {
        const int n = lengths[i];
        printf("case %d, prompt %d\n", i + 1, n);
        probe->fixed(prompt, n, proposals + (size_t) i * q4_verify_probe::block);
        for (int width : probe->widths) probe->replay(prompt, n, width);
        fflush(stdout);
        prompt += n;
    }
    for (int width : probe->widths)
        printf("T=%d worst relative logit diff %.6g, recurrent diff %.6g\n",
               width, probe->worst_logits[width], probe->worst_state[width]);
    printf("qwen4 verify probe: %d token-pick mismatches\n", probe->pick_mismatches);
    return probe->pick_mismatches == 0 ? 0 : 1;
} catch (const qr_error &) {
    return -1;
}
