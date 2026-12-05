// Qwen4 DFlash2 single-MI50 block. Q8 GEMV and Q/K RoPE reuse the context kernels.
#pragma once

#include "kernels/dev.h"

namespace q40 {

// Match the CPU oracle's x86 Q8_0 rounding in the standalone block. The
// published scale is FP16, while the integer codes use the FP32 inverse.
__global__ void df_block_quant(const float * x, unsigned char * codes, float * scales) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float v = x[i], amax = qz_amax32(fabsf(v));
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    codes[i] = (unsigned char) (int) nearbyintf(v * inv);
    if ((threadIdx.x & 31) == 0) scales[i / 32] = qz_q8_scale(amax / 127.f);
}

// CPU ggml sums the FP32 products in F64, then applies the FP32 reciprocal
// RMS and weight. Keep the same rounding before each quantized projection.
__global__ void df_block_norm(float * x, const float * weight, float eps) {
    __shared__ double waves[4];
    float * row = x + (size_t) blockIdx.x * 2048;
    double sum = 0.0;
    for (int d = threadIdx.x; d < 2048; d += 256) sum += (double) __fmul_rn(row[d], row[d]);
    for (int off = 32; off > 0; off /= 2) sum += __shfl_xor(sum, off, 64);
    if ((threadIdx.x & 63) == 0) waves[threadIdx.x / 64] = sum;
    __syncthreads();
    const float mean = (float) ((waves[0] + waves[1] + waves[2] + waves[3]) / 2048.0);
    const float inv = 1.f / sqrtf(mean + eps);
    for (int d = threadIdx.x; d < 2048; d += 256) row[d] = row[d] * inv * weight[d];
}

// out[8][2048]: out row 0 dequantizes plane row `anchor`, rows 1..7 plane row `mask`.
// The target Q8_0 weight is repacked contiguous as codes [V][2048] (int8) and scales
// [V][64] (f16), 32 values per block: value = f16(scale) * int8(code), block = d>>5.
// Assumption: code bytes are reinterpreted as signed int8 regardless of `char`'s
// default signedness (reinterpret_cast, not value conversion).
__global__ void df_block_embed(const char * codes, const __half * scales, int anchor, int mask, float * out) {
    const int v = blockIdx.x == 0 ? anchor : mask;
    const signed char * c = reinterpret_cast<const signed char *>(codes) + (size_t) v * 2048;
    const __half       * s = scales + (size_t) v * 64;
    float              * o = out + (size_t) blockIdx.x * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = threadIdx.x + i * 256;          // d < 2048: 256 threads * 8 passes
        o[d] = __half2float(s[d >> 5]) * (float) c[d];
    }
}

// out[row][d] = (base[side][0][d] + dyn[row][side][0][d>>4]) * in[row][d]
//             + (row > 0) (base[side][1][d] + dyn[row][side][1][d>>4]) * in[row-1][d]
// dynamic [8][2 sides][2 taps][128 groups], base [2 sides][2 taps][2048 channels].
// Assumptions: tap-0 term first, tap-1 added second; both dynamic taps from the
// current row; row 0 has no tap-1 term (upstream left padding adds nothing).
__global__ void df_block_conv(const float * in, const float * dynamic, const float * base, int side, float * out) {
    const int   row  = blockIdx.x;
    const float * drow = dynamic + ((size_t) row * 2 + side) * 256;   // dyn[row][side][0][0]
    const float * brow = base + side * 4096;                          // base[side][0][0]
    float       * o    = out + (size_t) row * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = threadIdx.x + i * 256;                          // d < 2048
        float a = (brow[d] + drow[d >> 4]) * in[(size_t) row * 2048 + d];
        if (row > 0) a += (brow[2048 + d] + drow[128 + (d >> 4)]) * in[(size_t) (row - 1) * 2048 + d];
        o[d] = a;
    }
}

// One block: Q head blockIdx.x (0..15), noise query row blockIdx.y (0..7), thread d =
// head dim (0..127). KV head = head / 8. out[row][head][d] = weighted v[d] / sum.
// Visible absolute positions: max(0, n_context + row - 2047) .. n_context + row, walked
// chronologically: context planes [n_context][2][128] (f16, already rounded), then
// noise rows 0..row (never future noise). Selected noise K/V pass through
// __float2half_rn and back for cache-equivalent numerics.
// Assumptions: score = dot / sqrtf(128.0f) as one FP32 division; expf (accurate), not
// __expf; online max/sum, acc and sum rescaled by expf(m_old - m_new), p = 1 exactly on
// a max update; dot reduced by qz_wsum per 64-lane wave then sred[0] + sred[1]; two
// barriers per key so the next key cannot overwrite sred before every thread has read it.
__global__ void df_block_attn(const float * q, const float * k, const float * v,
        const __half * context_k, const __half * context_v, int n_context, float * out) {
    __shared__ float sred[2];

    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    const int kv   = head >> 3;
    const int d    = threadIdx.x;
    const int pos  = n_context + row;
    const int p0   = pos - 2047 > 0 ? pos - 2047 : 0;   // sliding window start

    const float qd    = q[((size_t) row * 16 + head) * 128 + d];
    const float sqrtd = sqrtf(128.0f);

    float m = -INFINITY, sum = 0.0f, acc = 0.0f;

    for (int p = p0; p <= pos; ++p) {
        float kh, vh;
        if (p < n_context) {
            kh = __half2float(context_k[((size_t) p * 2 + kv) * 128 + d]);
            vh = __half2float(context_v[((size_t) p * 2 + kv) * 128 + d]);
        } else {
            const int j = p - n_context;
            kh = __half2float(__float2half_rn(k[((size_t) j * 2 + kv) * 128 + d]));
            vh = __half2float(__float2half_rn(v[((size_t) j * 2 + kv) * 128 + d]));
        }

        const float wd = qz_wsum(qd * kh);              // 64-lane wave sum in every lane
        if ((threadIdx.x & 63) == 0) sred[threadIdx.x >> 6] = wd;
        __syncthreads();                                // both wave sums visible
        const float dot = sred[0] + sred[1];
        __syncthreads();                                // all threads read before next key writes

        const float score = dot / sqrtd;
        if (score > m) {                                // uniform across the block
            const float e = expf(m - score);
            sum = sum * e + 1.0f;
            acc = acc * e + vh;                         // p = expf(0) = 1 exactly
            m = score;
        } else {
            const float pw = expf(score - m);
            sum += pw;
            acc += pw * vh;
        }
    }

    out[((size_t) row * 16 + head) * 128 + d] = acc / sum;   // self is always visible: sum >= 1
}

// up[i] *= gate[i] / (1 + expf(-gate[i])), i < 8*6144, one element per thread.
// Assumption: the division is kept as written (not rewritten as a sigmoid multiply).
__global__ void df_block_swiglu(const float * gate, float * up) {
    const int i = blockIdx.x * 256 + threadIdx.x;      // grid 192 * block 256 = 8*6144
    up[i] *= gate[i] / (1.0f + expf(-gate[i]));
}

} // namespace q40
