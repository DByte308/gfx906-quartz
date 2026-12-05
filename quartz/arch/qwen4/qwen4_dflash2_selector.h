#pragma once

// Minimal Qwen4 dFlash2 dynamic-fire candidate selector (host only, C++17).
//
// Input layout:
//   logits[vocab]
//   gate[256], pred_codes[256], pred_scales[8]          (each scale covers 32 positions)
//   succ_codes[vocab][256], succ_scales[vocab][8]       (row-major, contiguous)
//
// Selection: top-16 tokens by descending logit (ties -> lower token id),
// then the winner is the candidate maximizing
//   logits[t] + dot(dequant(pred) * gate, dequant(succ_row_t)),
// ties resolved by the earlier position in the top-16 ordering.

#include <cstddef>
#include <cstdint>

namespace q40 {

inline int df_select_candidate(const float * logits, const float * gate,
                              const int8_t * pred_codes, const float * pred_scales,
                              const int8_t * succ_codes, const float * succ_scales,
                              int vocab) {
    constexpr int kDim = 256;
    constexpr int kTop = 16;

    // Top-k kept as a fixed-size insertion-sorted array (best first);
    // no full-vocabulary allocation.
    int   top_id[kTop];
    float top_logit[kTop];
    int   top_n = 0;

    auto better = [](int id_a, float la, int id_b, float lb) {
        return la != lb ? la > lb : id_a < id_b;
    };

    for (int t = 0; t < vocab; ++t) {
        const float l = logits[t];
        if (top_n < kTop || better(t, l, top_id[kTop - 1], top_logit[kTop - 1])) {
            int p = (top_n < kTop) ? top_n++ : kTop - 1;
            while (p > 0 && better(t, l, top_id[p - 1], top_logit[p - 1])) {
                top_id[p] = top_id[p - 1];
                top_logit[p] = top_logit[p - 1];
                --p;
            }
            top_id[p] = t;
            top_logit[p] = l;
        }
    }

    // Precompute dequant(pred) * gate once.
    float pg[kDim];
    for (int i = 0; i < kDim; ++i) {
        pg[i] = static_cast<float>(pred_codes[i]) * pred_scales[i >> 5] * gate[i];
    }

    int   best_id = top_id[0];
    float best_score = 0.0f;
    for (int k = 0; k < top_n; ++k) {
        const int t = top_id[k];
        const int8_t * codes = succ_codes + static_cast<std::size_t>(t) * kDim;
        const float  * scales = succ_scales + static_cast<std::size_t>(t) * (kDim / 32);

        float dot = 0.0f;
        for (int i = 0; i < kDim; ++i) {
            dot += pg[i] * (static_cast<float>(codes[i]) * scales[i >> 5]);
        }

        const float score = top_logit[k] + dot;
        if (k == 0 || score > best_score) {
            best_score = score;
            best_id = t;
        }
    }
    return best_id;
}

}  // namespace q40
