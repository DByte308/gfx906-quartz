/* Prefill indexer scan against R1, bit for bit, on random FP16 keys behind a shuffled page table.
   One idle card, no model. From the worktree root, under the GPU lock:
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/index_scan.cpp quartz/loader.cpp -o build/index_scan && build/index_scan
   Pass --64k to limit visible positions to 65,536.
   Prints the time per launch of the scan and of the top-k select at several launch heights. */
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
#ifdef OLD_INDEX
#include OLD_INDEX
#endif
}
using namespace m5;
#define HIP(call) ref_check(call, #call)

__global__ void differ(const float * a, const float * b, int n, int * out) {
    int bad = 0;
    for (int i = threadIdx.x + blockIdx.x*blockDim.x; i < n; i += blockDim.x*gridDim.x)
        bad += __float_as_uint(a[i]) != __float_as_uint(b[i]);
    if (bad) atomicAdd(out, bad);
}

template<class F> double timed(int reps, F f) {
    f(); HIP(hipDeviceSynchronize());
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    HIP(hipDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t).count()/reps;
}

int main(int argc, char ** argv) {
    const int CTX = argc == 2 && !strcmp(argv[1], "--64k") ? 65536 : 327680;
    constexpr int ROWS = 224;
    constexpr size_t FLOATS = 24u << 20;
    std::mt19937 rng(906);
    std::normal_distribution<float> normal;
    ref_kv cache{};
    activations * rows; float * scores, * ref; int * pages, * bad; int32_t * ids;
    HIP(hipMalloc((void **)&cache.index, size_t(CTX)*IDX_DIM*2));
    HIP(hipMalloc((void **)&rows, ROWS*sizeof(activations)));
    HIP(hipMalloc((void **)&scores, FLOATS*4));
    HIP(hipMalloc((void **)&ref, CTX*4));
    HIP(hipMalloc((void **)&pages, CTX/PAGE*4));
    HIP(hipMalloc((void **)&ids, size_t(ROWS)*INDEX_K*4));
    HIP(hipMalloc((void **)&bad, 4));
    std::vector<__half> key(size_t(CTX)*IDX_DIM);
    for (auto & k : key) k = __float2half(normal(rng));
    HIP(hipMemcpy(cache.index, key.data(), key.size()*2, hipMemcpyHostToDevice));
    std::vector<int> table(CTX/PAGE);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    HIP(hipMemcpy(pages, table.data(), table.size()*4, hipMemcpyHostToDevice));
    cache.pages = pages;
    for (int t = 0; t < ROWS; ++t) {
        float q[IDX_HEADS*IDX_DIM], w[IDX_HEADS];
        for (auto & x : q) x = normal(rng)*3.f;
        for (auto & x : w) x = normal(rng);
        HIP(hipMemcpy(rows[t].index_query, q, sizeof(q), hipMemcpyHostToDevice));
        HIP(hipMemcpy(rows[t].index_weight, w, sizeof(w), hipMemcpyHostToDevice));
    }
    HIP(hipMemset(bad, 0, 4));
    auto scan = [&](int start, int m, int pitch) {
        const int stride = start+m;
        if (stride > 32768) dsa_index_fast<32,128,true><<<dim3((m+31)/32, (stride+127)/128), 256>>>(cache, rows, start, m, scores, pitch);
        else dsa_index_fast<32,128,false><<<dim3((stride+127)/128, (m+31)/32), 256>>>(cache, rows, start, m, scores, pitch);
    };
    int cases = 0;
    for (auto [start, m] : {std::pair{2048,120}, {2049,7}, {2050,7}, {2051,7}, {4095,33}, {8191,1}, {16384,128}, {32700,100}, {65470,65}, {65472,64}, {65537,64}, {98304,45}, {320000,64}}) {
        if (start+m > CTX) continue;
        for (int pitch : {start+m, start+m+32}) {
            // A vector store may fill masked positions but never cross the last row.
            auto * guard = scores + size_t(m)*pitch;
            HIP(hipMemset(guard, 0xa5, 16));
            scan(start, m, pitch);
            unsigned tail[4];
            HIP(hipMemcpy(tail, guard, sizeof(tail), hipMemcpyDeviceToHost));
            for (unsigned u : tail) if (u != 0xa5a5a5a5u) {
                fprintf(stderr, "score overrun at start=%d m=%d pitch=%d\n", start, m, pitch);
                return 1;
            }
            for (int t : {0, m/3, m/2, m-1}) {
                const int n = start+t+1;
                ref_prefill_index<<<(n+255)/256, 256>>>(cache, rows+t, n, ref);
                differ<<<64, 256>>>(ref, scores+size_t(t)*pitch, n, bad);
                ++cases;
            }
        }
    }
    int errors;
    HIP(hipMemcpy(&errors, bad, 4, hipMemcpyDeviceToHost));
    printf("%s: %d rows, %d scores differ from R1\n", errors ? "FAIL" : "PASS", cases, errors);
    printf("visible rows | scan us/row | %sselect us/row\n",
#ifdef OLD_INDEX
           "old scan | "
#else
           ""
#endif
    );
    for (int start : {4096, 16384, 49152, 65312, 98304, 196608, 320000}) for (int m : {13, 20, 32, 64, 128, 224}) {
        const int stride = start+m;
        const int pitch = stride+32;
        if (stride > CTX || size_t(m)*pitch > FLOATS) continue;
        printf("%7d %4d | %6.2f |", start, m, timed(4, [&] { scan(start, m, pitch); })/m);
#ifdef OLD_INDEX
        printf(" %6.2f |", timed(4, [&] {
            if (stride > 32768) old_index<32,128,true><<<dim3((m+31)/32, (stride+127)/128), 256>>>(cache, rows, start, m, scores);
            else old_index<32,128,false><<<dim3((stride+127)/128, (m+31)/32), 256>>>(cache, rows, start, m, scores);
        })/m);
        scan(start, m, pitch); // old_index wrote compact rows
#endif
        printf(" %6.2f\n", timed(4, [&] { dsa_select_wide<<<m, 512>>>(scores, ids, start, pitch); })/m);
    }
    return errors != 0;
}
