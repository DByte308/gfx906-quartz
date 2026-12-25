/* Attention index stages of the decode megakernels, on one card.
   Scan: the old and new scores must be equal bit for bit. Merge: against a stable sort.
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/decode_index.cpp quartz/loader.cpp -o build/decode_index && build/decode_index */
#include "arch/mistral5/m5_prelude.h"
#include <chrono>
#include <random>
#include <algorithm>
#include <functional>
#include <numeric>
namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_prefill.h"
constexpr int CYCLE_THREADS = 256;
#include "arch/mistral5/m5_decode_gemv.h"
#include "arch/mistral5/m5_index.h"
struct arg { ref_kv c; float * iq, * w, * out; int lo, hi, n; };
template<int V, int T> __global__ void __launch_bounds__(256, 2) scan(arg a) {
    __shared__ __align__(16) __half sq[T * IDX_HEADS * IDX_DIM];
    for (int i = threadIdx.x; i < T * IDX_HEADS * IDX_DIM; i += 256) sq[i] = __float2half(a.iq[i]);
    float iw[T][IDX_HEADS];
    for (int r = 0; r < T; ++r) for (int h = 0; h < IDX_HEADS; ++h) iw[r][h] = a.w[r * IDX_HEADS + h];
    __syncthreads();
    const int tx = threadIdx.x, lane = tx & 15, lo = a.lo, n = a.n, size = gridDim.x * 256;
    if constexpr (V == 0) {
        for (int idx = (blockIdx.x * 256 + tx) >> 4; idx < a.hi - lo; idx += size >> 4) {
            const int t = lo + idx;
            const uint4 kv = *reinterpret_cast<const uint4 *>(a.c.index[a.c.phys(t)] + lane * 8);
            float score[T] = {};
            #pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                float dot[T] = {};
                #pragma unroll
                for (int r = 0; r < T; ++r) {
                    const uint4 qv = *reinterpret_cast<const uint4 *>(sq + (r * IDX_HEADS + h) * IDX_DIM + lane * 8);
                    float d = __builtin_amdgcn_fdot2(m5_to_h2(qv.x), m5_to_h2(kv.x), 0.f, false);
                    d = __builtin_amdgcn_fdot2(m5_to_h2(qv.y), m5_to_h2(kv.y), d, false);
                    d = __builtin_amdgcn_fdot2(m5_to_h2(qv.z), m5_to_h2(kv.z), d, false);
                    dot[r] = __builtin_amdgcn_fdot2(m5_to_h2(qv.w), m5_to_h2(kv.w), d, false);
                }
                #pragma unroll
                for (int r = 0; r < T; ++r) { for (int s = 8; s; s >>= 1) dot[r] += __shfl_xor(dot[r], s); score[r] += fmaxf(dot[r], 0.f) * iw[r][h]; }
            }
            if (!lane) for (int r = 0; r < T; ++r) a.out[r*n+t] = score[r]+0.f;
        }
    } else cycle_index_scan<T>(sq, iw, a.c, lo, a.hi, n, a.out, tx, blockIdx.x, gridDim.x);
}
template<int Keep> __global__ void __launch_bounds__(256, 2) merge(float * s, int * sel, const float * ps, const int * pi, int upper) {
    __shared__ unsigned hist[4096];
    cycle_index_merge<Keep != 0>(s, sel, ps, pi, upper, hist, threadIdx.x);
}
}
using namespace m5;
#define HIP(c) ref_check(c, #c)
template<class X> X * device(size_t n) { X * p; HIP(hipMalloc((void **)&p, n*sizeof(X))); return p; }
int main() {
    const int N = 160000, pages = page_count(N); std::mt19937 rng(3); std::normal_distribution<float> g;
    std::vector<__half> k(size_t(pages)*PAGE*IDX_DIM); for (auto & x : k) x = __float2half(g(rng));
    std::vector<int> pg(pages); std::iota(pg.begin(), pg.end(), 0); std::shuffle(pg.begin(), pg.end(), rng);
    std::vector<float> q(2*IDX_HEADS*IDX_DIM), w(2*IDX_HEADS); for (auto & x : q) x = g(rng); for (auto & x : w) x = std::fabs(g(rng));
    arg a{}; auto up = [&](auto & v) { auto * d = device<typename std::decay_t<decltype(v)>::value_type>(v.size()); HIP(hipMemcpy(d, v.data(), v.size()*sizeof(v[0]), hipMemcpyHostToDevice)); return d; };
    a.c.index = (decltype(a.c.index))up(k); a.c.pages = up(pg); a.iq = up(q); a.w = up(w); a.out = device<float>(2*size_t(N));
    int bad = 0; std::vector<uint64_t> want_hash;
    auto run = [&](const char * name, auto kern, int T) {
        size_t range = 0; const bool old = name[1] == '0'; if (old) want_hash.clear();
        printf("%-22s", name);
        for (auto [lo, hi] : {std::pair{0, 8193}, {8193, 16387}, {50001, 100001}, {0, 160000}}) {
            a.lo = lo; a.hi = hi; a.n = N; 
            HIP(hipMemset(a.out, 0, 2*size_t(N)*4)); kern(); HIP(hipDeviceSynchronize());
            std::vector<float> o(2*size_t(N)); HIP(hipMemcpy(o.data(), a.out, o.size()*4, hipMemcpyDeviceToHost));
            uint64_t s = 14695981039346656037ull; for (float x : o) s = (s ^ __builtin_bit_cast(uint32_t, x)) * 1099511628211ull;
            if (old) want_hash.push_back(s); else bad += want_hash[range++] != s;
            const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 200; ++i) kern(); HIP(hipDeviceSynchronize());
            printf(" %7.1f us %08x", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t0).count()/200, unsigned(s>>32));
        }
        puts(""); fflush(stdout);
    };
    #define R(V, T) run("V" #V " T" #T, [&] { scan<V, T><<<120, 256>>>(a); }, T)
    R(0,2); R(1,2); R(0,1); R(1,1);
    // Merge against a stable sort, for both cards and several tie patterns.
    const int L = 40000;
    auto * ds = device<float>(L), * dps = device<float>(INDEX_K); auto * di = device<int>(INDEX_K), * dpi = device<int>(INDEX_K);
    for (int kind = 0; kind < 7; ++kind) for (int upper = 0; upper < 2; ++upper) {
        std::vector<float> s(L); for (auto & x : s) { float v = std::fabs(g(rng));
            x = kind == 0 ? v : kind == 1 ? std::floor(v*4)/4 : kind == 2 ? 1.f : kind == 3 ? 0.f : kind == 4 ? std::floor(v*300)/300 : kind == 5 ? (v < 1.5f ? 0.f : v) : std::exp(20*g(rng)); }
        std::vector<int> half[2];
        for (int c = 0; c < 2; ++c) { std::vector<int> p(L/2); std::iota(p.begin(), p.end(), c*L/2); std::shuffle(p.begin(), p.end(), rng); p.resize(INDEX_K); std::sort(p.begin(), p.end()); half[c] = p; }
        std::vector<int> want = half[0]; want.insert(want.end(), half[1].begin(), half[1].end());
        std::stable_sort(want.begin(), want.end(), [&](int x, int y) { return s[x] > s[y]; }); want.resize(INDEX_K); std::sort(want.begin(), want.end());
        std::vector<float> ps; for (int x : half[!upper]) ps.push_back(s[x]);
        HIP(hipMemcpy(ds, s.data(), L*4, hipMemcpyHostToDevice)); HIP(hipMemcpy(dps, ps.data(), INDEX_K*4, hipMemcpyHostToDevice)); HIP(hipMemcpy(dpi, half[!upper].data(), INDEX_K*4, hipMemcpyHostToDevice));
        HIP(hipMemcpy(di, half[upper].data(), INDEX_K*4, hipMemcpyHostToDevice));
        merge<0><<<1,256>>>(ds, di, dps, dpi, upper); std::vector<int> got(INDEX_K); HIP(hipMemcpy(got.data(), di, INDEX_K*4, hipMemcpyDeviceToHost));
        // Keep fills in the peer's scores, which this card never computed.
        std::vector<float> own = s, back(L); for (int x : half[!upper]) own[x] = -1.f;
        HIP(hipMemcpy(ds, own.data(), L*4, hipMemcpyHostToDevice)); HIP(hipMemcpy(di, half[upper].data(), INDEX_K*4, hipMemcpyHostToDevice));
        merge<1><<<1,256>>>(ds, di, dps, dpi, upper); std::vector<int> kept(INDEX_K);
        HIP(hipMemcpy(kept.data(), di, INDEX_K*4, hipMemcpyDeviceToHost)); HIP(hipMemcpy(back.data(), ds, L*4, hipMemcpyDeviceToHost));
        const bool ok = got == want && kept == want && back == s; bad += !ok;
        const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 500; ++i) merge<0><<<1,256>>>(ds, di, dps, dpi, upper); HIP(hipDeviceSynchronize());
        printf("merge kind %d upper %d %s  %.1f us with launch\n", kind, upper, ok ? "ok" : "BAD", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t0).count()/500);
    }
    puts(bad ? "FAIL" : "PASS"); return bad;
}
