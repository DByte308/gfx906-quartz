/* Prefill top-2048 selection against a CPU sort, and the index scan against R1, at long contexts.
   Pass --64k to limit visible positions to 65,536.
   One idle card, no model. From the worktree root, under the GPU lock:
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/index_select.cpp quartz/loader.cpp -o build/index_select && build/index_select */
#include "arch/mistral5/m5_prelude.h"
#include <algorithm>
#include <numeric>
#include <random>

namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_prefill.h"
}
using namespace m5;
#define HIP(call) ref_check(call, #call)
template<class T> T * device(size_t n) { T * p; HIP(hipMalloc((void **)&p, n*sizeof(T))); return p; }

static uint32_t key_of(float x) { uint32_t b; memcpy(&b, &x, 4); return b >> 31 ? ~b : b ^ 0x80000000u; }

int main(int argc, char ** argv) {
    const int CTX = argc == 2 && !strcmp(argv[1], "--64k") ? 65536 : 787456;
    constexpr int M = 28;
    std::mt19937 rng(906);
    std::normal_distribution<float> normal;
    int fails = 0;
    auto * scores = device<float>(size_t(M)*(CTX+32));
    auto * ids = device<int32_t>(size_t(M)*INDEX_K);

    // kind 0 wide, 1 half exact zeros, 2 one 12-bit bucket, 3 one 20-bit bucket, 4 few distinct values, 5 mostly zero
    const char * names[] = {"wide", "half zeros", "tight", "very tight", "few values", "mostly zero"};
    for (int start : {2048, 8192, 65536-M, 286700, 471850, 780001}) for (int kind = 0; kind < 6; ++kind) {
        if (start+M > CTX) continue;
        const int stride = start+M+(kind%2 ? 32 : 0);
        std::vector<float> s(size_t(M)*stride);
        for (auto & x : s) {
            const float z = normal(rng);
            x = kind == 0 ? z*4 : kind == 1 ? std::max(z, 0.f) : kind == 2 ? 3.f + z*.01f
              : kind == 3 ? 3.f + z*1e-5f : kind == 4 ? float(int(z*2)) : (z > 3.2f ? z : 0.f);
        }
        // Poison every masked key and any row padding so selecting either fails.
        for (int t = 0; t < M; ++t)
            std::fill(s.begin()+size_t(t)*stride+start+t+1, s.begin()+size_t(t+1)*stride, INFINITY);
        HIP(hipMemcpy(scores, s.data(), s.size()*4, hipMemcpyHostToDevice));
        dsa_select_wide<<<M, 512>>>(scores, ids, start, stride);
        std::vector<int32_t> got(size_t(M)*INDEX_K);
        HIP(hipMemcpy(got.data(), ids, got.size()*4, hipMemcpyDeviceToHost));
        int set = 0, order = 0;
        for (int t = 0; t < M; ++t) {
            const float * r = s.data()+size_t(t)*stride;
            std::vector<int32_t> want(start+t+1);
            std::iota(want.begin(), want.end(), 0);
            auto better = [&](int a, int b) { const auto x = key_of(r[a]), y = key_of(r[b]); return x != y ? x > y : a < b; };
            std::nth_element(want.begin(), want.begin()+INDEX_K-1, want.end(), better);
            const uint32_t cut = key_of(r[want[INDEX_K-1]]);
            want.resize(INDEX_K);
            // Strict winners in position order, then the cutoff's ties.
            std::sort(want.begin(), want.end(), [&](int a, int b) {
                const bool x = key_of(r[a]) == cut, y = key_of(r[b]) == cut; return x != y ? y : a < b; });
            std::vector<int32_t> g(got.begin()+size_t(t)*INDEX_K, got.begin()+size_t(t+1)*INDEX_K);
            order += g != want;
            std::sort(g.begin(), g.end()); std::sort(want.begin(), want.end());
            set += g != want;
        }
        fails += set + order;
        printf("select %7d %-12s: wrong sets %d/%d, wrong order %d\n", start, names[kind], set, M, order);
    }

    ref_kv cache{};
    cache.index = device<__half[IDX_DIM]>(CTX);
    auto * pages = device<int>(CTX/PAGE);
    auto * rows = device<activations>(M);
    auto * ref = device<float>(CTX);
    std::vector<__half> k(size_t(CTX)*IDX_DIM);
    for (auto & x : k) x = __float2half(normal(rng));
    HIP(hipMemcpy(cache.index, k.data(), k.size()*2, hipMemcpyHostToDevice));
    std::vector<int> table(CTX/PAGE);
    std::iota(table.begin(), table.end(), 0); std::shuffle(table.begin(), table.end(), rng);
    HIP(hipMemcpy(pages, table.data(), table.size()*4, hipMemcpyHostToDevice));
    cache.pages = pages;
    for (int t = 0; t < M; ++t) {
        float q[IDX_HEADS*IDX_DIM], w[IDX_HEADS];
        for (auto & x : q) x = normal(rng)*3.f;
        for (auto & x : w) x = normal(rng);
        HIP(hipMemcpy(rows[t].index_query, q, sizeof(q), hipMemcpyHostToDevice));
        HIP(hipMemcpy(rows[t].index_weight, w, sizeof(w), hipMemcpyHostToDevice));
    }
    for (int start : {65536-M, 286700, 471850, 524288, 780001}) {
        if (start+M > CTX) continue;
        const int stride = start+M+32;
        dsa_index_fast<32,128,true><<<dim3((M+31)/32, (start+M+127)/128), 256>>>(cache, rows, start, M, scores, stride);
        int bad = 0;
        for (int t : {0, M/2, M-1}) {
            const int n = start+t+1;
            ref_prefill_index<<<(n+255)/256, 256>>>(cache, rows+t, n, ref);
            std::vector<uint32_t> a(n), b(n);
            HIP(hipMemcpy(a.data(), ref, n*4ul, hipMemcpyDeviceToHost));
            HIP(hipMemcpy(b.data(), scores+size_t(t)*stride, n*4ul, hipMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) bad += a[i] != b[i];
        }
        fails += bad;
        printf("scan   %7d: %d scores differ from R1\n", start, bad);
    }
    puts(fails ? "FAIL" : "PASS");
    return fails != 0;
}
