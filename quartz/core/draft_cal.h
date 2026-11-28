#pragma once
// Calibrated per-position draft acceptance hazards h_k(p_k) = sigmoid(a_k + b_k * logit(p_k))
// and cumulative survival S_k = prod_{j<=k} h_j(p_j), fitted on general prompts (Phase 2.2).

#include <algorithm>
#include <cmath>

// Inkling-2-Mini DSpark (k=0..6 fitted on general prompts; held-out code ECE=0.0425)
static constexpr float QZ_INK_CAL_A[7] = {
    -1.1186f, -1.0708f, -0.6485f, -1.0097f, -0.9347f, -1.3177f, -0.9565f
};
static constexpr float QZ_INK_CAL_B[7] = {
     0.4231f,  0.4985f,  0.4787f,  0.6115f,  0.6017f,  0.6769f,  0.4648f
};

inline void qz_survivals(const float * probs, int n, const float * a, const float * b, float * S) {
    float s = 1.f;
    for (int k = 0; k < n; k++) {
        const float p = std::clamp(probs[k], 1e-4f, 1.f - 1e-4f);
        const float lp = std::log(p / (1.f - p));
        const float h = 1.f / (1.f + std::exp(-(a[k] + b[k] * lp)));
        s *= h;
        S[k] = s;
    }
}
