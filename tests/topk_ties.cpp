// The shared per-row top-K (quartz/kernels/topk.h) against a CPU reference,
// on inputs full of ties. Each block must keep, from its chunk, the QZ_TOPK
// largest logits with -0 == +0 and ties broken by lower id (the host merge's
// order), with the original float bits. The order within a block is free, so
// blocks are compared as sets, and two runs must give the same sets.
// One device, no model.
// hipcc -O2 -std=c++17 --offload-arch=gfx906 -Iquartz tests/topk_ties.cpp -o build/topk_ties
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "kernels/topk.h"

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

static float norm0(float v) { return v == 0.f ? 0.f : v; }

// A block's output as a canonical set: sorted by id, pads (id -1) last.
static std::vector<float2> canon(const float2 * p) {
    std::vector<float2> v(p, p + QZ_TOPK);
    auto id = [](const float2 & x) { int i; memcpy(&i, &x.y, 4); return i < 0 ? 0x7fffffff : i; };
    std::stable_sort(v.begin(), v.end(), [&](const float2 & a, const float2 & b) { return id(a) < id(b); });
    return v;
}

// The expected block output: the chunk's top `total` by (value desc, id asc),
// then split into the ones above the cutoff value and the ones at it.
static std::vector<float2> expect(const float * row, int i0, int i1, int id0) {
    const int total = std::max(0, std::min(QZ_TOPK, i1 - i0));
    std::vector<int> idx;
    for (int i = i0; i < i1; i++) idx.push_back(i);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return norm0(row[a]) > norm0(row[b]); });
    idx.resize(total);
    std::vector<float2> out(QZ_TOPK, make_float2(-INFINITY, 0.f));
    for (int i = total; i < QZ_TOPK; i++) { int m = -1; memcpy(&out[i].y, &m, 4); }
    if (!total) return out;
    const float cut = norm0(row[idx.back()]);
    std::vector<int> gt, eq;
    for (int i : idx) (norm0(row[i]) > cut ? gt : eq).push_back(i);
    std::sort(gt.begin(), gt.end());
    std::sort(eq.begin(), eq.end());
    int o = 0;
    for (int i : gt) { out[o].x = row[i]; int id = id0 + i; memcpy(&out[o].y, &id, 4); o++; }
    for (int i : eq) { out[o].x = row[i]; int id = id0 + i; memcpy(&out[o].y, &id, 4); o++; }
    return out;
}

int main() {
    std::mt19937 rng(7);
    const int lengths[] = {124160, 75776, 131072, 1000, 900, 64 * QZ_TOPK_NB, 64 * QZ_TOPK_NB - 5, 17};
    const char * kinds[] = {"random", "few values", "all equal", "signed zeros", "infinities", "plateau at cutoff"};
    int fails = 0, cases = 0;
    for (int n : lengths)
        for (int kind = 0; kind < 6; kind++) {
            const int rows = 3;
            std::vector<float> y((size_t) rows * n);
            for (auto & v : y) {
                switch (kind) {
                    case 0: v = std::normal_distribution<float>(0.f, 3.f)(rng); break;
                    case 1: v = float(rng() % 5) - 2.f; break;
                    case 2: v = 1.25f; break;
                    case 3: v = (rng() & 1) ? 0.f : -0.f; if (rng() % 50 == 0) v = -1.f; break;
                    case 4: { const int r = rng() % 6; v = r == 0 ? INFINITY : r == 1 ? -INFINITY : float(r); } break;
                    case 5: v = rng() % 1000 == 0 ? 9.f : 3.f; break;
                }
            }
            const int id0 = 5000;
            float * d_y; float2 * d_o;
            const size_t no = (size_t) rows * QZ_TOPK_NB * QZ_TOPK;
            CHECK(hipMalloc(&d_y, y.size() * 4));
            CHECK(hipMalloc(&d_o, no * sizeof(float2)));
            CHECK(hipMemcpy(d_y, y.data(), y.size() * 4, hipMemcpyHostToDevice));
            std::vector<float2> got(no), again(no);
            hipLaunchKernelGGL(qz_topk_rows, dim3(QZ_TOPK_NB, rows), dim3(256), 0, 0, d_y, n, id0, d_o);
            CHECK(hipMemcpy(got.data(), d_o, no * sizeof(float2), hipMemcpyDeviceToHost));
            CHECK(hipMemset(d_o, 0x5a, no * sizeof(float2)));
            hipLaunchKernelGGL(qz_topk_rows, dim3(QZ_TOPK_NB, rows), dim3(256), 0, 0, d_y, n, id0, d_o);
            CHECK(hipMemcpy(again.data(), d_o, no * sizeof(float2), hipMemcpyDeviceToHost));
            bool ok = true;
            for (size_t blk = 0; blk < no / QZ_TOPK && ok; blk++)
                ok = !memcmp(canon(got.data() + blk * QZ_TOPK).data(), canon(again.data() + blk * QZ_TOPK).data(), QZ_TOPK * sizeof(float2));
            if (!ok) printf("  runs differ n=%d %s\n", n, kinds[kind]);
            const int chunk = (n + QZ_TOPK_NB - 1) / QZ_TOPK_NB;
            for (int t = 0; t < rows && ok; t++)
                for (int b = 0; b < QZ_TOPK_NB && ok; b++) {
                    const int i0 = b * chunk, i1 = std::min(n, i0 + chunk);
                    const auto want = expect(y.data() + (size_t) t * n, std::min(i0, n), std::max(std::min(i0, n), i1), id0);
                    ok = !memcmp(canon(want.data()).data(), canon(got.data() + ((size_t) t * QZ_TOPK_NB + b) * QZ_TOPK).data(),
                                 QZ_TOPK * sizeof(float2));
                    if (!ok) printf("  mismatch n=%d %s row %d block %d\n", n, kinds[kind], t, b);
                }
            cases++;
            fails += !ok;
            CHECK(hipFree(d_y));
            CHECK(hipFree(d_o));
        }
    printf("top-k ties: %d/%d cases %s\n", cases - fails, cases, fails ? "FAIL" : "PASS");
    return fails != 0;
}
