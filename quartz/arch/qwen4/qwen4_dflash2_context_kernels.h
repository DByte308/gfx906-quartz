// Qwen4 DFlash2 context-injection correctness probe for MI50 (gfx906, wave64).
// One __global__ kernel per phase of dflash2_context.py, no fusion, no host
// side. Launch contracts (the host harness owns every dim):
//
//   df_context_quant  grid(n_rows * width/256), block(256)
//                     Q8_0 quantize of one [n_rows, width] F32 plane;
//                     width = 10240 (packed taps) or 2048 (inp_g), width % 256 == 0.
//   df_context_gemv    grid(dim3((n_out+3)/4, n_rows)), block(256)
//                     4 complete waves per block, one weight row per wave,
//                     blockIdx.y the token row, lane 0 writes.
//   df_context_norm    grid(n_rows), block(256)
//                     in-place RMSNorm of one 2048-element token row per block.
//   df_context_key     grid(dim3(n_heads, n_rows)), block(64)
//                     in-place per-head RMSNorm (weight shared by both heads)
//                     plus NeoX split-half RoPE of one 128-wide K head; V untouched.
#pragma once

#include "kernels/gemv.h"

namespace q40 {

// Q8_0 quantization, the quantize half of _mm: per 32-element group
// scale d = amax/127 (F32 true division), code = roundf(x * (1/d)) clamped to
// +-127, stored scale F16-rounded. One element per thread; because the block is
// 256 threads and width % 256 == 0, every 32-element group is exactly one
// 32-lane half-wave, so qz_amax32 hands the group amax to every lane of the
// group with no barrier. codes is [n_rows, width] and scales [n_rows, width/32],
// the row-major layout qz_gemv_rows_t expects.
__global__ void df_context_quant(const float * x, unsigned char * codes, float * scales) {
    const size_t e = (size_t) blockIdx.x * 256 + threadIdx.x;      // one input element per thread
    const float v = x[e];
    const float amax = qz_amax32(fabsf(v));
    const float d = amax / 127.0f;
    const float id = qz_q8_inv(d);
    codes[e] = (unsigned char) (qz_q8_code(v, id) & 0xff);         // int8 bit pattern; code is in [-127, 127]
    if ((threadIdx.x & 31) == 0) scales[e >> 5] = qz_q8_scale(d);   // first thread of the 32-group
}

// Dequantizing GEMV over the contiguous Q8_0 repacked planes of qz_loader:
// activation row blockIdx.y against weight row r = blockIdx.x*4 + wave.
// qz_gemv_rows_t<1,1> does the Q8 dot (int8 v_dot4, per-32-block scales) and
// the 64-lane reduction; with T=1 it takes the buffer-load path
// (T <= QZ_GEMV_BUF_TMAX), which gemv.h documents as bit-equal to plain loads.
// acc[0][0] holds the row dot in lane 0. An r >= n_out tail is skipped
// uniformly per wave (the core would clamp its reads to N-1 anyway).
// Multi-row dequantizing GEMV over repacked Q8_0 planes: streams each weight row
// ONCE across T token rows (T = 1, 2, 4, 8), cutting HBM weight traffic up to 8x
// while keeping bit-exact per-row dot products.
template <int T>
__global__ void __launch_bounds__(256) df_context_gemv_t(
        const unsigned char * codes, const float * scales,
        const char * w, const __half * ws, int width, int n_out, int n_rows, float * out) {
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int r = blockIdx.x * 4 + wave;
    const int row0 = blockIdx.y * T;
    if (r < n_out && row0 < n_rows) {
        float acc[T][1];
        qz_gemv_rows_t<T, 1>(codes + (size_t) row0 * width,
                             scales + (size_t) row0 * (width >> 5),
                             width, w, ws, n_out, r, lane, acc);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t)
                if (row0 + t < n_rows) out[(size_t)(row0 + t) * n_out + r] = acc[t][0];
        }
    }
}

__global__ void df_context_gemv(const unsigned char * codes, const float * scales,
        const char * w, const __half * ws, int width, int n_out, float * out) {
    const int wave = threadIdx.x >> 6;                              // 4 complete waves per 256-thread block
    const int lane = threadIdx.x & 63;
    const int r = blockIdx.x * 4 + wave;                            // one output weight row per wave
    if (r < n_out) {
        const size_t row = blockIdx.y;                              // token row
        float acc[1][1];
        qz_gemv_rows_t<1, 1>(codes + row * (size_t) width,
                             scales + row * (size_t) (width >> 5),
                             width, w, ws, n_out, r, lane, acc);
        if (lane == 0) out[row * (size_t) n_out + r] = acc[0][0];
    }
}

// In-place RMSNorm of one token row, x / sqrt(mean(x^2) + eps) * weight, all
// F32. 2048 elements over 256 threads = 8 per thread, fixed stride order.
// Reduction pattern: per-thread partial, qz_wsum butterfly per wave (the sum
// lands in every lane of the wave), one shared slot per wave, a single
// __syncthreads as the acquire point, then every thread folds the 4 wave
// partials in a fixed order. No lane depends on another lane's shared write.
__global__ void df_context_norm(float * x, const float * weight, float eps) {
    __shared__ float ss[4];
    const int wave = threadIdx.x >> 6;
    float * xr = x + (size_t) blockIdx.x * 2048;
    float acc = 0.f;
    for (int i = threadIdx.x; i < 2048; i += 256) acc = acc + xr[i] * xr[i];
    const float wv = qz_wsum(acc);
    if ((threadIdx.x & 63) == 0) ss[wave] = wv;
    __syncthreads();
    const float total = ((ss[0] + ss[1]) + ss[2]) + ss[3];
    const float s = sqrtf(total / 2048.0f + eps);
    for (int i = threadIdx.x; i < 2048; i += 256) xr[i] = xr[i] / s * weight[i];
}

// One 128-wide KV head per workgroup: blockIdx.x the head within the token's
// [n_heads, 128] K slice, blockIdx.y the token. Lane r owns the paired
// NeoX split half (r, r+64).
// Per-head RMSNorm with the 128-length weight shared across heads: qz_wsum is
// the xor butterfly 32..1, so every lane ends with the full 128-element sum,
// no lane-0 broadcast needed. Then RoPE at positions[token] with
// theta = pos * base^(-2r/128) and the split-half rotation
// (a, b) -> (a*cos - b*sin, a*sin + b*cos). Compute the phase in F64
// so large absolute positions do not amplify rounding of the frequencies.
__global__ void df_context_key(float * k, const float * weight, const int * positions,
                               const double * inv_freq, float eps, int n_heads, int first_pos) {
    const int r = threadIdx.x;
    float * kh = k + ((size_t) blockIdx.y * n_heads + blockIdx.x) * 128;
    const float a = kh[r];
    const float b = kh[r + 64];
    const float sum = qz_wsum(a * a + b * b);
    const float s = sqrtf(sum / 128.0f + eps);
    const float an = a / s * weight[r];
    const float bn = b / s * weight[r + 64];
    const int pos = positions ? positions[blockIdx.y] : first_pos + (int) blockIdx.y;
    const double theta = pos * inv_freq[r];
    double sin_theta, cos_theta;
    sincos(theta, &sin_theta, &cos_theta);
    const float c = (float) cos_theta, sn = (float) sin_theta;
    kh[r]      = an * c - bn * sn;
    kh[r + 64] = an * sn + bn * c;
}

}  // namespace q40
