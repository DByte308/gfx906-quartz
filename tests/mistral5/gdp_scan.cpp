/* GDP preparation and state scan against R1, bit for bit, on random inputs and WY tiles.
   One idle card, no model. From the worktree root, under the GPU lock:
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/gdp_scan.cpp quartz/loader.cpp -o build/gdp_scan && build/gdp_scan
   Prints the time per launch of 2,048 rows. */
#include "arch/mistral5/m5_prelude.h"
#include <chrono>
#include <random>

namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_gdp.h"
#ifdef OLD_GDP
#include OLD_GDP
#endif
}
using namespace m5;
#define HIP(call) ref_check(call, #call)
using tile_row = wy_tile<WY>[HEADS];

template<class T> T * device(size_t n) { T * p; HIP(hipMalloc((void **)&p, n*sizeof(T))); HIP(hipMemset(p, 0, n*sizeof(T))); return p; }
template<class F> double timed(int reps, F f) {
    f(); HIP(hipDeviceSynchronize());
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    HIP(hipDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t).count()/reps;
}
__global__ void collect(const activations * rows, int m, float * out) {
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    for (int t = 0; t < m; ++t) if (j < VO) out[size_t(t)*VO+j] = rows[t].output[j];
}

// Check the dot-pair table and triangular solve on a full tile and
// every tail length. Initialize unwritten entries identically.
static bool check_prepare() {
    std::mt19937 rng(907);
    std::normal_distribution<float> normal;
    std::vector<gdp_input> x(2*WY*HEADS);
    for (auto & row : x) {
        for (auto & r : row.x) for (float & v : r) v = normal(rng)*.1f;
        for (auto & r : row.v) for (float & v : r) v = normal(rng);
        for (float & v : row.beta) v = (rng()%100)/100.f;
        row.decay = 1.f - (rng()%100)/1000.f;
    }
    auto * in = device<gdp_input[HEADS]>(2*WY);
    HIP(hipMemcpy(in, x.data(), x.size()*sizeof(gdp_input), hipMemcpyHostToDevice));
    auto * ref = device<tile_row>(2), * got = device<tile_row>(2);
    std::vector<unsigned char> a(2*sizeof(tile_row)), b(a.size());
    bool ok = true;
    for (int n = 1; n <= 2*WY; ++n) {
        HIP(hipMemset(ref, 0, a.size()));
        HIP(hipMemset(got, 0, b.size()));
        const dim3 grid(HEADS, (n+WY-1)/WY);
        ref_wy_factors<<<grid, 256>>>(in, n, ref);
        gdp_prepare<WY><<<grid, 192>>>(in, n, got);
        HIP(hipMemcpy(a.data(), ref, a.size(), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(b.data(), got, b.size(), hipMemcpyDeviceToHost));
        if (a != b) { printf("prepare %d rows: DIFFER\n", n); ok = false; }
    }
    HIP(hipFree(in)); HIP(hipFree(ref)); HIP(hipFree(got));
    return ok;
}

int main() {
    if (!check_prepare()) return 1;
    constexpr int ROWS = 2048, TILES = ROWS/WY + 1;
    std::mt19937 rng(906);
    std::normal_distribution<float> normal;
    std::vector<wy_tile<WY>> host(size_t(TILES)*HEADS);
    for (auto & f : host) {
        for (auto & r : f.wq) for (auto & x : r) x = normal(rng)*.1f;
        for (auto & r : f.kt) for (auto & x : r) x = normal(rng)*.1f;
        for (auto & r : f.u)  for (auto & x : r) x = normal(rng);
        for (auto & r : f.qk) for (auto & x : r) x = normal(rng)*.1f;
        float decay = 1; for (auto & x : f.prefix) x = decay *= .9f;
    }
    std::vector<float> start(NS); for (auto & x : start) x = normal(rng);
    auto * tiles = device<tile_row>(TILES);
    HIP(hipMemcpy(tiles, host.data(), host.size()*sizeof(host[0]), hipMemcpyHostToDevice));
    auto * rows = device<activations>(ROWS);
    auto * state = device<float>(NS), * final = device<float>(NS), * check = device<float>(NS), * out = device<float>(size_t(ROWS)*VO);
    using floats = std::vector<float>;
    auto get = [&](const float * p, size_t n) { floats v(n); HIP(hipMemcpy(v.data(), p, n*4, hipMemcpyDeviceToHost)); return v; };
    auto reset = [&] {
        HIP(hipMemcpy(state, start.data(), NS*4, hipMemcpyHostToDevice));
        for (float * p : {final, check}) HIP(hipMemset(p, 0, NS*4));
        HIP(hipMemset(rows, 0, ROWS*sizeof(activations)));
    };
    auto same = [](const floats & a, const floats & b) { return !memcmp(a.data(), b.data(), a.size()*4); };
    bool ok = true;
    struct test { int m, skip; bool flush, stage; int group; };
    for (const test c : {test{2048, 0, false, false, -1}, {2043, 3, false, false, -1}, {2045, 5, true, false, 7},
                         {2041, 7, true, true, 255}, {500, 1, false, true, 0}, {1, 0, true, false, -1}, {1, 2, false, false, -1}, {8, 0, false, true, 0}}) {
        const int n = c.m+c.skip, blocks = (n+WY-1)/WY;
        reset();
        floats live, mid(NS);
        for (int t = 0; t < n; t += WY) {
            const int len = std::min(n-t, WY);
            if (t/WY == c.group) mid = get(state, NS);
            if (t/WY == blocks-1) live = get(state, NS);
            ref_wy_step<<<dim3(HEADS, V), STATE>>>(tiles[t/WY], state, rows, len, t-c.skip, c.flush || len == WY);
        }
        collect<<<(VO+255)/256, 256>>>(rows, c.m, out);
        const floats y = get(out, size_t(c.m)*VO), end = get(state, NS);
        reset();
        gdp_scan<WY><<<dim3(V/16, HEADS), 512>>>(tiles, n, c.skip, c.flush, state, rows, c.stage ? final : nullptr, c.group, check);
        collect<<<(VO+255)/256, 256>>>(rows, c.m, out);
        const bool a = same(y, get(out, y.size())), b = same(end, get(c.stage ? final : state, NS)),
                   d = same(mid, get(check, NS)), e = !c.stage || same(live, get(state, NS));
        printf("rows %4d skip %d flush %d stage %d group %3d: outputs %s, state %s, checkpoint %s, live %s\n", c.m, c.skip,
               c.flush, c.stage, c.group, a ? "ok" : "DIFFER", b ? "ok" : "DIFFER", d ? "ok" : "DIFFER", e ? "ok" : "DIFFER");
        ok &= a && b && d && e;
        for (float x : end) if (!std::isfinite(x)) { puts("reference is not finite"); ok = false; break; }
    }
    reset();
    printf("%s, us per launch: %.0f\n", ok ? "PASS" : "FAIL", timed(60, [&] {
        gdp_scan<WY><<<dim3(V/16, HEADS), 512>>>(tiles, ROWS, 0, false, state, rows, nullptr, -1, nullptr); }));
#ifdef OLD_GDP
    printf("old: %.0f\n", timed(60, [&] {
        old_gdp_scan<WY, 16><<<dim3(V/16, HEADS), 512>>>(tiles, ROWS, 0, false, state, rows, nullptr, -1, nullptr); }));
#endif
    return !ok;
}
