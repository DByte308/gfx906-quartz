// Build from the worktree root with -DQZ_NC=2 or -DQZ_NC=4.
// hipcc -O2 -std=c++17 --offload-arch=gfx906 -Iquartz -Ithird_party -Ithird_party/llama-unicode tests/mistral5/topk.cpp -o build/topk
// Uses one device and no model. Check each chunk before the host merge.
#include <numeric>
#include <random>
#include "arch/mistral5/m5_prelude.h"
#include "core/cards.h"

namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_prefill.h"
}

int main() {
    using namespace m5;
    constexpr int chunk = LOCAL_VOCAB/QZ_TOPK_NB;
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<float> x(LOCAL_VOCAB);
    std::vector<float2> y(sampling::count);
    float * logits;
    float2 * candidates;
    ref_check(hipMalloc(&logits, x.size()*sizeof(float)), "logits");
    ref_check(hipMalloc(&candidates, y.size()*sizeof(float2)), "candidates");
    for (int t = 0; t < 32; ++t) {
        for (int i = 0; i < LOCAL_VOCAB; ++i) {
            switch (t) {
                case 0: x[i] = 1.f; break;
                case 1: x[i] = i%2 ? -0.f : 0.f; break;
                case 2: x[i] = i%chunk < QZ_TOPK-1 ? 2.f : 1.f; break;
                case 3: x[i] = -float(i%128); break;
                case 4: x[i] = -INFINITY; break;
                case 5: x[i] = float(i); break;
                case 6: x[i] = float(LOCAL_VOCAB-i); break;
                default: x[i] = t%2 ? normal(rng) : float(rng()%20)-15;
            }
        }
        ref_check(hipMemcpy(logits, x.data(), x.size()*sizeof(float), hipMemcpyHostToDevice), "upload");
        m5_topk<false><<<QZ_TOPK_NB, TOPK_THREADS>>>(logits, LOCAL_VOCAB, candidates, nullptr);
        ref_check(hipMemcpy(y.data(), candidates, y.size()*sizeof(float2), hipMemcpyDeviceToHost), "read");
        for (int b = 0; b < QZ_TOPK_NB; ++b) {
            std::vector<int> ids(chunk), got(QZ_TOPK);
            std::iota(ids.begin(), ids.end(), b*chunk);
            auto desc = [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); };
            std::partial_sort(ids.begin(), ids.begin()+QZ_TOPK, ids.end(), desc);
            for (int j = 0; j < QZ_TOPK; ++j) {
                const auto v = y[b*QZ_TOPK+j];
                int id;
                memcpy(&id, &v.y, sizeof(id));
                if (id < LOCAL_VOCAB || id >= 2*LOCAL_VOCAB ||
                    memcmp(&v.x, &x[id-LOCAL_VOCAB], sizeof(float)))
                    throw std::runtime_error("invalid top-k candidate");
                got[j] = id-LOCAL_VOCAB;
            }
            std::sort(got.begin(), got.end(), desc);
            if (!std::equal(got.begin(), got.end(), ids.begin()))
                throw std::runtime_error("top-k mismatch in case " + std::to_string(t) +
                                         " chunk " + std::to_string(b));
        }
    }
    // A masked row selects as if every forbidden id were -inf.
    std::vector<int32_t> bits(LOCAL_VOCAB/32);
    int32_t * allowed;
    std::vector<float2> want(sampling::count);
    ref_check(hipMalloc(&allowed, bits.size()*sizeof(int32_t)), "mask");
    for (int t = 0; t < 8; ++t) {
        // Every id, none, one, then ever sparser random sets.
        for (auto & w : bits) {
            w = t == 0 ? -1 : 0;
            for (int j = 0; t > 2 && j < 32; ++j) if (rng()%(1u << 2*(t-3)) == 0) w |= int32_t(1u << j);
        }
        if (t == 2) bits[1234] = int32_t(1u << 31);
        std::vector<float> masked(LOCAL_VOCAB);
        for (int i = 0; i < LOCAL_VOCAB; ++i) {
            x[i] = normal(rng);
            masked[i] = unsigned(bits[i/32]) >> i%32 & 1 ? x[i] : -INFINITY;
        }
        ref_check(hipMemcpy(allowed, bits.data(), bits.size()*sizeof(int32_t), hipMemcpyHostToDevice), "upload mask");
        ref_check(hipMemcpy(logits, x.data(), x.size()*sizeof(float), hipMemcpyHostToDevice), "upload");
        m5_topk<true><<<QZ_TOPK_NB, TOPK_THREADS>>>(logits, LOCAL_VOCAB, candidates, allowed);
        ref_check(hipMemcpy(y.data(), candidates, y.size()*sizeof(float2), hipMemcpyDeviceToHost), "read");
        ref_check(hipMemcpy(logits, masked.data(), x.size()*sizeof(float), hipMemcpyHostToDevice), "upload");
        m5_topk<false><<<QZ_TOPK_NB, TOPK_THREADS>>>(logits, LOCAL_VOCAB, candidates, nullptr);
        ref_check(hipMemcpy(want.data(), candidates, y.size()*sizeof(float2), hipMemcpyDeviceToHost), "read");
        if (memcmp(y.data(), want.data(), y.size()*sizeof(float2)))
            throw std::runtime_error("masked top-k mismatch in case " + std::to_string(t));
    }
    ref_check(hipFree(allowed), "free mask");
    ref_check(hipFree(logits), "free logits");
    ref_check(hipFree(candidates), "free candidates");
    printf("TP%d top-k PASS, %d chunks\n", QZ_NC, 32*QZ_TOPK_NB);
}
