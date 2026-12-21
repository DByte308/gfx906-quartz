// Microtest pinning gfx906 v_dot2_f32_f16 rounding against an exact CPU model
// and verifying m5_exp2_f32 GPU == CPU bit-for-bit.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

#pragma clang fp contract(off)

typedef _Float16 m5_h2 __attribute__((ext_vector_type(2)));

__host__ __device__ __forceinline__ float m5_exp2_f32(float x) {
    if (!(x > -125.f)) return 0.f;
    const float n = nearbyintf(x);
    const float f = x - n;
    float p = 0x1.444004p-13f;
    p = fmaf(p, f, 0x1.5f0896p-10f);
    p = fmaf(p, f, 0x1.3b2a1cp-7f);
    p = fmaf(p, f, 0x1.c6af6cp-5f);
    p = fmaf(p, f, 0x1.ebfbe0p-3f);
    p = fmaf(p, f, 0x1.62e430p-1f);
    p = fmaf(p, f, 1.f);
    const int k = int(n);
    uint32_t bits = uint32_t(k + 127) << 23;
    float scale;
    __builtin_memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

__global__ void test_fdot2_kern(const uint32_t * a, const uint32_t * b, const float * c, float * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = __builtin_amdgcn_fdot2(__builtin_bit_cast(m5_h2, a[i]), __builtin_bit_cast(m5_h2, b[i]), c[i], false);
}

__global__ void test_exp2_kern(const float * x, float * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = m5_exp2_f32(x[i]);
}

static uint32_t fbits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float h16_to_f32(uint16_t h) { __half v; memcpy(&v, &h, 2); return __half2float(v); }
static uint32_t xorshift32(uint32_t & s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static uint16_t rand_f16(uint32_t & s) {
    uint16_t h = (uint16_t)(xorshift32(s) & 0xffffu);
    if ((h & 0x7c00u) == 0x7c00u) h &= ~0x7c00u;
    return h;
}

// Exact 3-term fused sum (a0*b0 + a1*b1 + c) rounded once to IEEE FP32 nearest-even.
static float cpu_fdot2_exact(uint32_t a, uint32_t b, float c) {
    __float128 a0 = h16_to_f32(a & 0xffffu), a1 = h16_to_f32(a >> 16);
    __float128 b0 = h16_to_f32(b & 0xffffu), b1 = h16_to_f32(b >> 16);
    return (float)(a0 * b0 + a1 * b1 + (__float128)c);
}

static void check(hipError_t e, const char * msg) {
    if (e != hipSuccess) { fprintf(stderr, "%s: %s\n", msg, hipGetErrorString(e)); exit(1); }
}

int main() {
    const int N = 200000;
    std::vector<uint32_t> ha(N), hb(N);
    std::vector<float> hc(N), hout(N);
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < N; ++i) {
        if (i < N / 2) {
            auto mk = [&]() {
                __half hv = __float2half(((int)(xorshift32(rng) & 0xffff) - 32768) * 1e-4f);
                uint16_t u; memcpy(&u, &hv, 2); return u;
            };
            ha[i] = (uint32_t)mk() | ((uint32_t)mk() << 16);
            hb[i] = (uint32_t)mk() | ((uint32_t)mk() << 16);
            hc[i] = ((int)(xorshift32(rng) & 0xffff) - 32768) * 1e-3f;
        } else {
            ha[i] = (uint32_t)rand_f16(rng) | ((uint32_t)rand_f16(rng) << 16);
            hb[i] = (uint32_t)rand_f16(rng) | ((uint32_t)rand_f16(rng) << 16);
            uint32_t cb = xorshift32(rng);
            int exp = (int)((cb >> 23) & 0x1f) + 112;
            cb = (cb & 0x807fffffu) | ((uint32_t)exp << 23);
            memcpy(&hc[i], &cb, 4);
        }
    }
    uint32_t *da, *db; float *dc, *dout;
    check(hipMalloc(&da, N * 4), "malloc"); check(hipMalloc(&db, N * 4), "malloc");
    check(hipMalloc(&dc, N * 4), "malloc"); check(hipMalloc(&dout, N * 4), "malloc");
    check(hipMemcpy(da, ha.data(), N * 4, hipMemcpyHostToDevice), "h2d");
    check(hipMemcpy(db, hb.data(), N * 4, hipMemcpyHostToDevice), "h2d");
    check(hipMemcpy(dc, hc.data(), N * 4, hipMemcpyHostToDevice), "h2d");
    test_fdot2_kern<<<(N + 255) / 256, 256>>>(da, db, dc, dout, N);
    check(hipDeviceSynchronize(), "sync");
    check(hipMemcpy(hout.data(), dout, N * 4, hipMemcpyDeviceToHost), "d2h");

    int fdot_diff = 0;
    for (int i = 0; i < N; ++i)
        if (fbits(hout[i]) != fbits(cpu_fdot2_exact(ha[i], hb[i], hc[i]))) ++fdot_diff;

    // Test m5_exp2_f32 GPU == CPU bit-for-bit
    std::vector<float> hx(N);
    hx[0] = 0.f; hx[1] = -0.f; hx[2] = -125.f; hx[3] = -124.9999f;
    hx[4] = -INFINITY; hx[5] = NAN; hx[6] = -1e30f; hx[7] = -0.5f;
    for (int i = 8; i < N; ++i) hx[i] = -130.f * (float)(i - 8) / (float)(N - 8);
    check(hipMemcpy(dc, hx.data(), N * 4, hipMemcpyHostToDevice), "h2d exp2");
    test_exp2_kern<<<(N + 255) / 256, 256>>>(dc, dout, N);
    check(hipDeviceSynchronize(), "sync exp2");
    check(hipMemcpy(hout.data(), dout, N * 4, hipMemcpyDeviceToHost), "d2h exp2");

    int exp2_diff = 0;
    double max_ulp = 0.0;
    for (int i = 0; i < N; ++i) {
        float ref = m5_exp2_f32(hx[i]);
        if (fbits(hout[i]) != fbits(ref)) ++exp2_diff;
        if (hx[i] > -125.f && hx[i] <= 0.f) {
            double exact = exp2((double)hx[i]);
            float exact_f = (float)exact;
            double ulp = fabs((double)hout[i] - exact) / (double)(nextafterf(exact_f, INFINITY) - exact_f);
            if (ulp > max_ulp) max_ulp = ulp;
        }
    }
    check(hipFree(da), "free"); check(hipFree(db), "free");
    check(hipFree(dc), "free"); check(hipFree(dout), "free");
    printf("fdot2_test: fdot2_diff=%d/%d exp2_diff=%d/%d exp2_max_ulp=%.2f\n",
           fdot_diff, N, exp2_diff, N, max_ulp);
    return (fdot_diff || exp2_diff || max_ulp > 2.0) ? 1 : 0;
}
