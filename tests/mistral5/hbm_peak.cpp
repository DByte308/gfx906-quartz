// Measure practical HBM peak bandwidth on one MI50 at 178 W (read-only and copy).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

__global__ void hbm_read_kern(const uint4 * __restrict__ src, uint4 * __restrict__ sink, size_t n) {
    uint4 acc{0, 0, 0, 0};
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint4 v = src[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0xffffffffu) sink[blockIdx.x] = acc;
}

__global__ void hbm_copy_kern(const uint4 * __restrict__ src, uint4 * __restrict__ dst, size_t n) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = src[i];
}

static void check(hipError_t e, const char * msg) {
    if (e != hipSuccess) { fprintf(stderr, "%s: %s\n", msg, hipGetErrorString(e)); exit(1); }
}

int main() {
    const size_t bytes_read = 256ull << 20;  // 256 MiB read-only
    const size_t bytes_copy = 128ull << 20;  // 128 MiB read + 128 MiB write = 256 MiB
    const int iters = 100;
    uint4 *a = nullptr, *b = nullptr, *sink = nullptr;
    check(hipMalloc(&a, bytes_read), "malloc a");
    check(hipMalloc(&b, bytes_copy), "malloc b");
    check(hipMalloc(&sink, 4096), "malloc sink");
    check(hipMemset(a, 1, bytes_read), "memset a");
    check(hipMemset(b, 0, bytes_copy), "memset b");
    check(hipDeviceSynchronize(), "sync init");

    hipEvent_t t0, t1;
    check(hipEventCreate(&t0), "ev0");
    check(hipEventCreate(&t1), "ev1");

    const int blocks = 60 * 4;
    // Warmup
    for (int i = 0; i < 10; ++i) hbm_read_kern<<<blocks, 256>>>(a, sink, bytes_read / 16);
    check(hipDeviceSynchronize(), "warmup read");
    check(hipEventRecord(t0), "r0");
    for (int i = 0; i < iters; ++i) hbm_read_kern<<<blocks, 256>>>(a, sink, bytes_read / 16);
    check(hipEventRecord(t1), "r1");
    check(hipEventSynchronize(t1), "sync read");
    float ms_read = 0.f;
    check(hipEventElapsedTime(&ms_read, t0, t1), "elapsed read");
    const double gbps_read = (double(bytes_read) * iters) / (ms_read * 1e6);

    for (int i = 0; i < 10; ++i) hbm_copy_kern<<<blocks, 256>>>(a, b, bytes_copy / 16);
    check(hipDeviceSynchronize(), "warmup copy");
    check(hipEventRecord(t0), "c0");
    for (int i = 0; i < iters; ++i) hbm_copy_kern<<<blocks, 256>>>(a, b, bytes_copy / 16);
    check(hipEventRecord(t1), "c1");
    check(hipEventSynchronize(t1), "sync copy");
    float ms_copy = 0.f;
    check(hipEventElapsedTime(&ms_copy, t0, t1), "elapsed copy");
    const double gbps_copy = (double(bytes_copy) * 2.0 * iters) / (ms_copy * 1e6);

    printf("MI50 HBM peak (178 W): read_256MB=%.1f GB/s (%.3f ms/iter), copy_128MB=%.1f GB/s (%.3f ms/iter)\n",
           gbps_read, ms_read / iters, gbps_copy, ms_copy / iters);
    check(hipEventDestroy(t0), "d0");
    check(hipEventDestroy(t1), "d1");
    check(hipFree(a), "fa");
    check(hipFree(b), "fb");
    check(hipFree(sink), "fs");
    return 0;
}
