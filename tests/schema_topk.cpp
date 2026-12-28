// Exercise the masked selector on the same rows as a host top-k, including
// unaligned card offsets, ties and fewer than 64 legal ids per chunk.
#include "kernels/topk.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define HIP_OK(call) do { hipError_t rc = (call); if (rc != hipSuccess) { \
    fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(rc)); return 1; } } while (0)

int main() {
    constexpr int n = 123731, offset = 123731, rows = QZ_TOPK_NB;
    constexpr int count = rows * QZ_TOPK, chunk = (n + rows - 1) / rows;
    std::vector<float> a(n);
    std::vector<int32_t> bits((offset + n + 31) / 32);
    std::vector<float2> result(count);
    float * logits;
    float2 * out;
    int32_t * mask;
    HIP_OK(hipMalloc(&logits, n * sizeof(float)));
    HIP_OK(hipMalloc(&out, count * sizeof(float2)));
    HIP_OK(hipMalloc(&mask, bits.size() * sizeof(int32_t)));
    std::mt19937 rng(181);
    for (int test = 0; test < 32; ++test) {
        std::fill(bits.begin(), bits.end(), 0);
        for (int i = 0; i < n; ++i) {
            a[i] = test % 2 ? float(rng() % 5) : float(int(rng() % 200000) - 100000);
            int id = offset + i;
            bool legal = test == 0 ? false : test == 1 ? i == n - 1 : rng() % (1u << (test % 14)) == 0;
            if (legal) bits[id / 32] |= 1u << (id % 32);
            else a[i] = 1e6f;
        }
        HIP_OK(hipMemcpy(logits, a.data(), a.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(mask, bits.data(), bits.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        const qz_masked_logits view{logits, mask, offset};
        qz_topk_masked<<<rows, 256>>>(view, n, out);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(result.data(), out, count * sizeof(float2), hipMemcpyDeviceToHost));
        for (int b = 0; b < rows; ++b) {
            std::vector<int> want, got;
            for (int i = b * chunk; i < std::min(n, (b + 1) * chunk); ++i) {
                int id = offset + i;
                if (unsigned(bits[id / 32]) >> (id % 32) & 1) want.push_back(i);
            }
            std::sort(want.begin(), want.end(), [&](int i, int j) {
                return a[i] == a[j] ? i < j : a[i] > a[j];
            });
            if (want.size() > QZ_TOPK) want.resize(QZ_TOPK);
            for (int j = 0; j < QZ_TOPK; ++j) {
                const auto & v = result[b * QZ_TOPK + j];
                int id;
                memcpy(&id, &v.y, sizeof(id));
                if (id == -1) continue;
                assert(id >= offset && id < offset + n && a[id - offset] == v.x);
                got.push_back(id - offset);
            }
            std::sort(want.begin(), want.end());
            std::sort(got.begin(), got.end());
            assert(got == want);
        }
    }
    HIP_OK(hipFree(mask));
    HIP_OK(hipFree(out));
    HIP_OK(hipFree(logits));
    puts("masked top-k PASS, 512 chunks");
}
