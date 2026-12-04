// PLE n-gram rows (PLAN_QWEN4_ENGINE.md §3.3): the 16 rows of per_layer_token_embd a token
// reads, from its n-gram context. Transcribed from llama.cpp's
// llm_graph_input_qwen4exp_ple::set_input (#33626): host and device, the engine hashes on
// the card in decode (the token is sampled there) and on the host for prefill chunks.
// Checked against a Python transcription by scripts/qwen4_ref/check.py ple-selftest, and
// against llama.cpp's gathered rows (ple_embd) by check.py ple. Included inside namespace
// q40, after qwen4_hparams.h.
#pragma once

#if defined(__HIPCC__)
#define Q40_HD __host__ __device__
#else
#define Q40_HD
#endif

// The context is [tok, prev1, prev2]: prev_s is the token s positions back, negative when
// there is none (before the sequence start). An EOS (ple.eos_token_id) or a missing token
// among the predecessors cuts the window: it and everything before it read as EOS. The
// token's own EOS does not cut its context. An image position hashes as ple.image_token_id
// (the caller substitutes tok).
// For n = 2, 3: mixed = ctx[0] * mul[0] ^ ctx[1] * mul[1] (^ ctx[2] * mul[2]), u64 wrapping;
// heads (n - 2) * 8 .. + 8 read row mixed % vocab[h] + off[h].
Q40_HD inline void q40_ple_rows(int32_t tok, int32_t prev1, int32_t prev2, const hparams & h,
                                int32_t rows[PLE_HEADS]) {
    uint64_t ctx[NGRAM];
    ctx[0] = (uint64_t) (int64_t) tok;
    bool cut = false;
    const int32_t prev[NGRAM - 1] = {prev1, prev2};
    for (int s = 1; s < NGRAM; s++) {
        const int32_t t = cut ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == h.ple_eos;
        ctx[s] = (uint64_t) (int64_t) (cut ? h.ple_eos : t);
    }
    for (int n = 2; n <= NGRAM; n++) {
        uint64_t mixed = ctx[0] * h.ple_mul[0];
        for (int j = 1; j < n; j++) mixed ^= ctx[j] * h.ple_mul[j];
        const int base = (n - 2) * PLE_HPN;
        for (int g = 0; g < PLE_HPN; g++) {
            const int hi = base + g;
            rows[hi] = (int32_t) (mixed % h.ple_vocab[hi] + h.ple_off[hi]);
        }
    }
}

// the rows of tokens [0, n) of a sequence whose first token is at position p0, with the
// two tokens before it (negative when the sequence starts at p0 or p0 - 1)
inline void q40_ple_rows_seq(const int32_t * toks, int n, int32_t before1, int32_t before2,
                             const hparams & h, int32_t * rows /* [n][PLE_HEADS] */) {
    for (int i = 0; i < n; i++) {
        const int32_t p1 = i >= 1 ? toks[i - 1] : before1;
        const int32_t p2 = i >= 2 ? toks[i - 2] : i == 1 ? before1 : before2;
        q40_ple_rows(toks[i], p1, p2, h, rows + (size_t) i * PLE_HEADS);
    }
}
