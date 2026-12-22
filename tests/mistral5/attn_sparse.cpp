/* Sparse prefill attention against R1 (ref_online), bit for bit, on random K/V and selections.
   One idle card, no model. From the worktree root, under the GPU lock:
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/attn_sparse.cpp quartz/loader.cpp -o build/attn_sparse && build/attn_sparse
   Prints the time per query row. */
#include "arch/mistral5/m5_prelude.h"
#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>

namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_prefill.h"
#ifdef OLD_ATTN
#include OLD_ATTN
#endif
}
using namespace m5;
#define HIP(call) ref_check(call, #call)

__global__ void differ(const uint32_t * a, const uint32_t * b, size_t n, int * out) {
    int bad = 0;
    for (size_t i = threadIdx.x + size_t(blockIdx.x)*blockDim.x; i < n; i += size_t(blockDim.x)*gridDim.x) bad += a[i] != b[i];
    if (bad) atomicAdd(out, bad);
}

template<class T> T * device(size_t n) { T * p; HIP(hipMalloc((void **)&p, n*sizeof(T))); return p; }
template<class T> void upload(T * to, const std::vector<T> & v) { HIP(hipMemcpy(to, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice)); }
template<class F> double timed(int reps, F f) {
    f(); HIP(hipDeviceSynchronize());
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    HIP(hipDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t).count()/reps;
}

int main() {
    static_assert(KV_NC == 2);
    constexpr int CTX = 98304, ROWS = 512, CAP = CTX/2;
    std::mt19937 rng(906);
    std::normal_distribution<float> normal;
    ref_kv cache{};
    cache.key = device<__half[HD]>(CAP); cache.value = device<__half[HD]>(CAP);
    int * pages = device<int>(CTX/PAGE);
    cache.pages = pages;
    auto * rows = device<activations>(ROWS);
    auto * ids = device<int32_t>(size_t(ROWS)*INDEX_K), * own = device<int32_t>(size_t(ROWS)*INDEX_K), * count = device<int32_t>(ROWS);
    float * out[2][2];
    for (auto & side : out) for (auto & p : side) p = device<float>(size_t(ROWS)*PART);
    int * bad = device<int>(1);
    std::vector<__half> v(size_t(CAP)*HD);
    for (auto & x : v) x = __float2half(normal(rng));
    upload((__half *)cache.key, v);
    for (auto & x : v) x = __float2half(normal(rng));
    upload((__half *)cache.value, v);
    std::vector<int> table(CTX/PAGE);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    upload(pages, table);
    // Neighbouring rows share most of their selection, as in a prompt. A few rows pick the
    // positions of one card only, so the other has none, one, or a partial last tile.
    std::vector<int32_t> pick;
    std::vector<int> pool(CTX), chosen;
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (int t = 0; t < ROWS; ++t) {
        chosen.assign(pool.begin(), pool.begin()+INDEX_K);
        for (int i = 0; i < 8; ++i) std::swap(pool[rng()%INDEX_K], pool[INDEX_K + rng()%(CTX-INDEX_K)]);
        const int odd = t < 40 ? t : -1;
        if (odd >= 0) for (int i = 0; i < INDEX_K; ++i) chosen[i] = 2*i + (i < odd);
        std::sort(chosen.begin(), chosen.end());
        pick.insert(pick.end(), chosen.begin(), chosen.end());
        // Large queries give sharp softmaxes with many rescales, small ones flat ones.
        std::vector<float> q(HQ*HD);
        for (int h = 0; h < HQ; ++h) for (int i = 0; i < HD; ++i) q[h*HD+i] = normal(rng)*float(1 << (h+t)%6)*.25f;
        HIP(hipMemcpy(rows[t].query, q.data(), q.size()*4, hipMemcpyHostToDevice));
    }
    upload(ids, pick);
    HIP(hipMemset(bad, 0, 4));
    int errors = 0;
    for (int rank = 0; rank < 2; ++rank) {
        cache.rank = rank;
        for (auto & side : out) for (auto * p : side) HIP(hipMemset(p, 0, size_t(ROWS)*PART*4));
        dsa_own_rows<<<ROWS, 256>>>(cache, ids, own, count);
        ref_online<<<dim3(HQ, ROWS), 128>>>(cache, rows, ids, CTX-ROWS, nullptr, out[0][0], out[0][1]);
        dsa_sparse(cache, rows, own, CAP, count, kv_out{out[1][0], out[1][1]}, ROWS);
        for (int p = 0; p < 2; ++p) differ<<<64, 256>>>((uint32_t *)out[0][p], (uint32_t *)out[1][p], size_t(ROWS)*PART, bad);
        HIP(hipMemcpy(&errors, bad, 4, hipMemcpyDeviceToHost));
        printf("rank %d: %s, %d words differ from R1\n", rank, errors ? "FAIL" : "PASS", errors);
    }
    printf("us per row: %.2f\n", timed(40, [&] { dsa_sparse(cache, rows, own, CAP, count, kv_out{out[1][0], out[1][1]}, ROWS); })/ROWS);
#ifdef OLD_ATTN
    printf("old       : %.2f\n", timed(40, [&] {
        old_attn_sparse<<<dim3(MQ/LOCAL_Q, ROWS), 256>>>(cache, rows, own, CAP, count, kv_out{out[1][0], out[1][1]}); })/ROWS);
#endif
    return errors != 0;
}
