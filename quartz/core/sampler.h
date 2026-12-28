// Host sampler: llama.cpp's sampler chain over the exact per-row top-K candidates of
// both cards (kernels/topk.h), plus the C API spec conversion.
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "capi.h"
#include "core/devices.h"   // QZ_NC_MAX
#include "kernels/topk.h"
#ifdef QZ_XGRAMMAR
#include "core/schema_rows.h"
#endif

// Sampled decode: llama.cpp's sampler chain, with order codes 2 top-k, 3 top-p, 4 min-p
// and 7 temperature. A draft is accepted only if it equals the sample, exactly.
struct qz_sampling {
    float temp = 1.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int min_keep = 0;
    uint32_t seed = 0;
    int n_order = 0;
    int order[8] = {};
};

// Keyed sampling (an arch opts in: keyed = true). The token at sequence index i is
// the Gumbel-max pick over the chain's candidates: argmax (log w + G(seed, i, id)),
// G from a hash of the three, no RNG state. It is a draw from the same distribution as
// sample_row's, and depends only on the seed, the index and the row's logits: a stream
// gives the same tokens however its rows are batched or drafted, and on a retry. A
// drafter that picks its drafts with the same noise (qz_keyed_pick over its q) proposes
// the target's token often; a draft is accepted only when it equals the pick.
inline double qz_keyed_gumbel(uint32_t seed, int64_t idx, int id) {
    auto mix = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    const uint64_t h = mix(mix(mix((uint64_t) seed) ^ (uint64_t) idx) ^ (uint64_t) (uint32_t) id);
    const double u = ((double) (h >> 11) + 0.5) * (1.0 / 9007199254740992.0);   // (0, 1)
    return -log(-log(u));
}
// argmax over ids[0 .. n-1] with weights w (> 0; any scale) of log w + G(seed, idx, id)
inline int qz_keyed_pick(uint32_t seed, int64_t idx, const int * ids, const float * w, int n) {
    int best = ids[0];
    double bv = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (!(w[i] > 0.0f)) continue;
        const double v = log((double) w[i]) + qz_keyed_gumbel(seed, idx, ids[i]);
        if (v > bv) { bv = v; best = ids[i]; }
    }
    return best;
}

struct qz_sampler {
    const qz_sampling * smp = nullptr;   // null: greedy
    std::mt19937 rng;
    bool keyed = false;                  // sample_row(t): the keyed pick at index key0 + t
    int64_t key0 = 0;                    // the sequence index of row 0's token
    int ncard = 2;                       // cards whose candidates tk[c] holds
    std::vector<float2> tk[QZ_NC_MAX];           // per card [rows][QZ_TOPK_NB][QZ_TOPK] (logit, id bits)
    std::vector<std::pair<float, int>> cand;
    void set(const qz_sampling * s) { smp = s; if (s) rng.seed(s->seed); }
#ifdef QZ_XGRAMMAR
    qz_schema_rows * schema = nullptr;
    bool constrained() const { return schema != nullptr; }
#else
    bool constrained() const { return false; }
#endif
    int sample_row(int t);
    int pick_row(int t);
    // Row t's chain: ids in cand, unnormalized weights in w, n candidates returned.
    int row_chain(int t, std::vector<float> & w);
};

// C spec into qz_sampling. False when the engine cannot sample this chain exactly.
inline bool qz_sampling_from_c(const qz_sampling_c * smp, qz_sampling & ms) {
    bool ok = smp->top_k >= 1 && smp->top_k <= QZ_TOPK && smp->n_order >= 1 && smp->n_order <= 8;
    bool seen_k = false;
    for (int i = 0; ok && i < smp->n_order; i++) {
        const int o = smp->order[i];
        ok = o == 2 || o == 3 || o == 4 || o == 7;
        if (o == 2) seen_k = true;
        else if (!seen_k) ok = false;   // top-k must cut first
    }
    if (!ok) return false;
    ms.temp = smp->temp; ms.top_k = smp->top_k; ms.top_p = smp->top_p; ms.min_p = smp->min_p;
    ms.min_keep = smp->min_keep; ms.seed = smp->seed; ms.n_order = smp->n_order;
    for (int i = 0; i < smp->n_order; i++) ms.order[i] = smp->order[i];
    return true;
}

inline int qz_sampler::row_chain(int t, std::vector<float> & w) {
    const qz_sampling & sp = *smp;
    cand.clear();
    for (int c = 0; c < ncard; c++) {
        const float2 * e = tk[c].data() + (size_t) t * QZ_TOPK_NB * QZ_TOPK;
        for (int j = 0; j < QZ_TOPK_NB * QZ_TOPK; j++) {
            int id;
            memcpy(&id, &e[j].y, 4);
            if (id >= 0) cand.push_back({ e[j].x, id });
        }
    }
    auto desc = [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    size_t n = std::min<size_t>(QZ_TOPK, cand.size());
    std::partial_sort(cand.begin(), cand.begin() + n, cand.end(), desc);
    cand.resize(n);
    // The chain, applied as llama-sampler.cpp does on a sorted candidate array.
    std::vector<float> & p = w;
    for (int k = 0; k < sp.n_order && n > 0; k++) {
        switch (sp.order[k]) {
            case 2:   // top-k
                if (sp.top_k > 0) n = std::min<size_t>(n, (size_t) sp.top_k);
                break;
            case 3:   // top-p: softmax over the current candidates, cumulative cut
                if (sp.top_p < 1.0f) {
                    const float max_l = cand[0].first;
                    float sum = 0.0f;
                    p.resize(n);
                    for (size_t i = 0; i < n; i++) { p[i] = expf(cand[i].first - max_l); sum += p[i]; }
                    float cum = 0.0f;
                    size_t last = n;
                    for (size_t i = 0; i < n; i++) {
                        cum += p[i] / sum;
                        if (cum >= sp.top_p && i + 1 >= (size_t) sp.min_keep) { last = i + 1; break; }
                    }
                    n = last;
                }
                break;
            case 4:   // min-p: logit >= max + log(p) (sorted path)
                if (sp.min_p > 0.0f) {
                    const float min_logit = cand[0].first + logf(sp.min_p);
                    size_t i = 1;
                    for (; i < n; i++) if (cand[i].first < min_logit && i >= (size_t) sp.min_keep) break;
                    n = i;
                }
                break;
            case 7:   // temperature
                if (sp.temp <= 0.0f) n = 1;
                else for (size_t i = 0; i < n; i++) cand[i].first /= sp.temp;
                break;
            default:
                break;
        }
    }
    if (n <= 1) { w.clear(); return (int) n; }
    const float max_l = cand[0].first;
    p.resize(n);
    for (size_t i = 0; i < n; i++) p[i] = expf(cand[i].first - max_l);
    return (int) n;
}

inline int qz_sampler::sample_row(int t) {
#ifdef QZ_XGRAMMAR
    if (schema) {
        schema->read(t, tk);
        const int id = pick_row(t);
        schema->run.accept(id);
        return id;
    }
#endif
    return pick_row(t);
}

inline int qz_sampler::pick_row(int t) {
    // Softmax in float with a double sum, one uniform draw, then a cumulative pick.
    std::vector<float> p;
    const size_t n = (size_t) row_chain(t, p);
#ifdef QZ_XGRAMMAR
    if (n == 0 && schema) throw qz_schema_error("no schema token in model vocabulary");
#endif
    if (keyed) {   // the chain's weights (exp(l - max) after temperature): log w = l - max
        const int64_t idx = key0 + t;
        int best = cand[0].second;
        double bv = -INFINITY;
        for (size_t i = 0; n > 1 && i < n; i++) {   // n == 1: the one candidate
            const double v = (double) (cand[i].first - cand[0].first) + qz_keyed_gumbel(smp->seed, idx, cand[i].second);
            if (v > bv) { bv = v; best = cand[i].second; }
        }
        return best;
    }
    std::uniform_real_distribution<double> u01(0.0f, 1.0f);
    if (n <= 1) { (void) u01(rng); return cand[0].second; }
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) sum += p[i];
    const double tgt = sum * u01(rng);
    double run = 0.0;
    for (size_t i = 0; i < n; i++) {
        run += p[i];
        if (run >= tgt) return cand[i].second;
    }
    return cand[n - 1].second;
}
