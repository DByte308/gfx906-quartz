// Mistral5 R1, one token, all cards. Included inside namespace m5 after
// m5_hparams.h. Dot products and recurrent state are FP32. The RMS,
// softmax and router sums follow the CPU's ggml_float accumulation. Only explicit
// fmaf operations contract.
#pragma once
#pragma clang fp contract(off)
// xchg includes the decode GEMV definitions. Keep their two multiplies
// and addition separately rounded, as in the CPU replay.
#include "kernels/xchg.h"

constexpr int HEADS = GROUPS / QZ_NC, V = INNER / GROUPS;
constexpr int Q = HEADS * STATE, VO = HEADS * V;
constexpr int QK = (1 + R) * Q, CHANNELS = QK + R * VO;
constexpr int LOCAL_FF = FF / QZ_NC, WAVE = 64;
constexpr int LOCAL_EXP = FF_EXP / QZ_NC, USED = 10, LOCAL_Q = HQ / QZ_NC;
// Query heads each card scores. With a split cache that is all of them,
// and the partial softmax of the peer's heads crosses the link.
constexpr int MQ = KV_NC > 1 ? HQ : LOCAL_Q, PART = LOCAL_Q * (HD + 2);
constexpr int INDEX_K = 2048, LOCAL_VOCAB = VOCAB / QZ_NC;

constexpr int LOCAL_LATENT = LATENT / QZ_NC;
// NextN packs the full embedding and previous hidden together even at TP4.
constexpr int PACK_COLS = std::max(LOCAL_FF, 2*D);

struct q8_matrix {
    const int8_t * values;
    const __half * scales;
    int rows, cols;
};

struct q8_input {
    int8_t values[PACK_COLS];
    float scales[PACK_COLS / 32];  // exact FP32 expansion of the rounded Q8_0 scale
};

// A prompt id is a token, or image row r as image_row(r). -1 stays free: the prefix
// cache compares ids with it for "no boundary".
__host__ __device__ constexpr int image_row(int r) { return -2-r; }
__device__ __forceinline__ float prompt_embed(q8_matrix table, const float * images, int id, int j) {
    if (id < 0) return images[size_t(image_row(id))*D + j];
    const int at = id*D + j;
    return __half2float(table.scales[at/32])*float(table.values[at]);
}

// One pinned Q8_0 row. Expand each half scale, multiply by its signed byte
// in FP32 and initialize the three streams with the same value.
__global__ void ref_embed(q8_matrix table, int id, float * streams) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const int at = id * D + i;
        const float x = __half2float(table.scales[at / 32]) * float(table.values[at]);
        for (int s = 0; s < HC; ++s) streams[s * D + i] = x;
    }
}

// FMA each component in stream order 0, 1, 2 (ggml-cpu three-term dot).
__global__ void ref_read(const float * streams, const float * w, float * x, int stride = 0) {
    static_assert(order::cpu<order::hc_read>);
    streams += blockIdx.x*stride;
    x += blockIdx.x*stride;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float a = 0;
        for (int s = 0; s < HC; ++s) a = fmaf(w[s], streams[s * D + i], a);
        x[i] = a;
    }
}

// For each destination, FMA the old streams in order 0, 1, 2. Add the
// separately rounded update product last. No destination sees a new stream.
__global__ void ref_write(float * streams, const float * mix, const float * w, const float * update,
                          int stride = 0, int update_stride = 0) {
    static_assert(order::cpu<order::hc_write>);
    streams += blockIdx.x*stride;
    update += blockIdx.x*update_stride;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float next[HC];
        for (int s = 0; s < HC; ++s) {
            float a = 0;
            for (int j = 0; j < HC; ++j) a = fmaf(mix[s * HC + j], streams[j * D + i], a);
            next[s] = a + w[s] * update[i];
        }
        for (int s = 0; s < HC; ++s) streams[s * D + i] = next[s];
    }
}

// One wave per vector. Square in FP32, then sum in element order in
// ggml_float (double). Round the mean to FP32 before adding epsilon.
// Multiply x by 1/sqrt(mean+eps), then by its learned weight.
// For Q/K use llama.cpp's L2 form: RMS(eps/n), then multiply by 1/sqrt(n).
__global__ void ref_norm(const float * x, float * y, int n, float eps, const float * weight,
                         int src_stride = 0, int dst_stride = 0) {
    static_assert(order::cpu<order::rms_sum>);
    x += blockIdx.y*src_stride;
    y += blockIdx.y*dst_stride;
    const int base = blockIdx.x * n;
    double ss = 0;
    for (int i = threadIdx.x; i < n; i += WAVE) {
        const float v = x[base + i];
        const float sq = v * v;
        #pragma unroll
        for (int j = 0; j < WAVE; ++j) ss += __shfl(sq, j, WAVE);
    }
    const float mean = float(ss / n);
    const float scale = 1.f / sqrtf(mean + (weight ? eps : eps / n));
    for (int i = threadIdx.x; i < n; i += WAVE) {
        const int j = base + i;
        y[j] = (x[j] * scale) * (weight ? weight[j] : 1.f / sqrtf(float(n)));
    }
}

// Match ggml-cpu's x86 Q8_0 input conversion. One group per 32 values,
// XOR max-abs 16..1. Round max/127 to binary16. Round x*(127/max) to
// nearest even using the unrounded max, with zero multiplier for an all-zero block.
__global__ void ref_quantize(const float * x, q8_input * a, int ldx = 0, int stride = sizeof(q8_input)) {
    const int i = blockIdx.x * 32 + threadIdx.x;
    a = (q8_input *) ((char *) a + size_t(blockIdx.y) * stride);
    const float v = x[blockIdx.y * (ldx ? ldx : gridDim.x * 32) + i];
    float hi = fabsf(v);
    for (int step = 16; step; step /= 2) hi = fmaxf(hi, __shfl_xor(hi, step, 32));
    if (!threadIdx.x) a->scales[blockIdx.x] = __half2float(__float2half_rn(hi / 127.f));
    a->values[i] = (int8_t) nearbyintf(v * (hi ? 127.f / hi : 0.f));
}

// Eight lanes per output. Only integers cross lanes for block32_fma.
// The check path uses the same matvec on each independently quantized
// reference row and compares the raw bits before the next operation.
template<order::kind O = order::dense, bool Check = false>
__global__ void ref_matvec(q8_matrix w, const q8_input * a, float * y,
                           int input_stride = 0, int ldc = 0, int * mismatch = nullptr) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8, lane = threadIdx.x % 8;
    if (row >= w.rows) return;
    a = (const q8_input *) ((const char *) a + size_t(blockIdx.y) * input_stride);
    y += size_t(blockIdx.y) * ldc;
    float acc = 0;
    const int groups = w.cols / 32;
    for (int g = 0; g < groups; ++g) {
        const int b = row * groups + g;
        int dot = 0;
        for (int k = 4 * lane; k < 4 * lane + 4; ++k)
            dot += int(w.values[32 * b + k]) * int(a->values[32 * g + k]);
        if constexpr (O == order::kind::block32_fma) {
            for (int step = 4; step; step /= 2) dot += __shfl_xor(dot, step, 8);
        } else static_assert(order::cpu<O>);
        const float scale = __half2float(w.scales[b]) * a->scales[g];
        acc = fmaf(float(dot), scale, acc);
    }
    if constexpr (order::cpu<O>)
        for (int step = 4; step; step /= 2) acc += __shfl_xor(acc, step, 8);
    if (!lane) {
        if constexpr (Check) {
            if (__float_as_uint(acc) != __float_as_uint(y[row]))
                atomicMin(mismatch, int(blockIdx.y) * w.rows + row);
        } else y[row] = acc;
    }
}

// Decode GDP norm: wave-strided FP64 sum of FP32 squares, XOR 32..1.
__global__ void ref_decode_wave_norm(const float * x, float * y, int n, float eps, const float * weight,
                                     int src_stride = 0, int dst_stride = 0) {
    static_assert(order::decode_norm == order::kind::tree_f64);
    x += blockIdx.y*src_stride;
    y += blockIdx.y*dst_stride;
    const int base = blockIdx.x * n;
    double ss = 0.0;
    for (int i = threadIdx.x; i < n; i += WAVE) {
        const float v = x[base + i];
        ss += double(v * v);
    }
    for (int d = WAVE/2; d; d /= 2) ss += __shfl_xor(ss, d, WAVE);
    const float scale = 1.f / sqrtf(float(ss / n) + (weight ? eps : eps / n));
    for (int i = threadIdx.x; i < n; i += WAVE) {
        const int j = base + i;
        y[j] = (x[j] * scale) * (weight ? weight[j] : 1.f / sqrtf(float(n)));
    }
}

// Emulate four waves with one. Keep the reference independent of the
// fast path's workgroup reduction and fused HC read.
__global__ void ref_decode_norm(const float * x, float * out, int n, float eps, const float * weight,
                                int stride = 0) {
    static_assert(order::decode_rms == order::kind::tree_f64 && order::decode_rms_threads == 4*WAVE);
    x += blockIdx.x*stride;
    out += blockIdx.x*stride;
    double part[4] = {};
    for (int w = 0; w < 4; ++w) {
        for (int i = w*WAVE+threadIdx.x; i < n; i += order::decode_rms_threads)
            part[w] += double(x[i]*x[i]);
        for (int d = WAVE/2; d; d /= 2) part[w] += __shfl_xor(part[w], d, WAVE);
    }
    const double sum = (part[0]+part[2])+(part[1]+part[3]);
    const float inv = 1.f/sqrtf(float(sum/n)+eps);
    for (int i = threadIdx.x; i < n; i += WAVE) out[i] = (x[i]*inv)*weight[i];
}

// Decode oracle. One workgroup owns one output. Deliberately use
// scalar byte products here, independent of the cycle's packed dots.
__global__ void ref_decode_q8(q8_matrix w, const q8_input * a, float * y, int stride = 0) {
    a = (const q8_input *)((const char *)a + size_t(blockIdx.y)*stride*sizeof(float));
    y += blockIdx.y*stride;
    const int row = blockIdx.x, lane = threadIdx.x;
    constexpr int width = order::lanes(order::dense_decode), N = 32;
    float sum = 0;
    for (int i = lane*N; i < w.cols; i += width*N) {
        const int at = row*w.cols+i;
        int dot = 0;
        for (int j = 0; j < N; ++j) dot += int(w.values[at+j])*int(a->values[i+j]);
        sum += (float(dot)*__half2float(w.scales[at/32]))*a->scales[i/32];
    }
    for (int d = width/2; d; d /= 2) sum += __shfl_xor(sum, d, width);
    if (!lane) y[row] = sum;
}

// One row per projection/head. Add four rounded products oldest first, then
// shift raw projections into history [time][channel], never convolved values.
__global__ void ref_conv(const float * x, const float * w, float * hist, float * y) {
    static_assert(order::cpu<order::conv>);
    const int row = blockIdx.x;
    const int start_v = (1 + R) * HEADS;
    if (row >= start_v && threadIdx.x >= V) return;
    const int ch = (row < start_v ? row * STATE : QK + (row - start_v) * V) + threadIdx.x;
    float sum = 0;
    for (int t = 0; t < CONV - 1; ++t) sum += hist[t * CHANNELS + ch] * w[ch * CONV + t];
    y[ch] = sum + x[ch] * w[ch * CONV + CONV - 1];
    for (int t = 0; t < CONV - 2; ++t) hist[t * CHANNELS + ch] = hist[(t + 1) * CHANNELS + ch];
    hist[(CONV - 2) * CHANNELS + ch] = x[ch];
}

// Scalar form of ggml-cpu vec.h ggml_v_expf (AVX2). Round x/log(2)
// with the FP32 bias trick, subtract the high and low parts of n*log(2),
// evaluate the two polynomial pairs by FMA and scale back by 2^n.
__device__ inline float ref_vec_exp(float x) {
    const float z = fmaf(x, 0x1.715476p+0f, 0x1.8p23f);
    const float n = z - 0x1.8p23f;
    const float b = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, x));
    const float u = b * b;
    const float high = fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    const float low = fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    const float j = fmaf(fmaf(high, u, low), u, 0x1.ffffecp-1f * b);
    const uint32_t e = __float_as_uint(z) << 23;
    if (fabsf(n) <= 126.f) {
        const float k = __uint_as_float(e + 0x3f800000u);
        return fmaf(j, k, k);
    }
    // Split the factor to avoid premature overflow or underflow.
    const uint32_t g = n <= 0 ? 0x82000000u : 0;
    const float s1 = __uint_as_float(g + 0x7f000000u);
    const float s2 = __uint_as_float(e - g);
    return fabsf(n) > 192.f ? s1 * s1 : fmaf(s2, j, s2) * s1;
}

// Elementwise SiLU on a projection row, AVX exp before add before division.
__global__ void ref_silu(float * x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = x[i] / (1.f + ref_vec_exp(-x[i]));
}

// The P0 x86 CPU uses glibc 2.39 scalar expf for sigmoid and decay.
// Its base-2 reduction rounds 32*x/log(2) to an integer. Evaluate the
// cubic residual with double FMA, scale by 2^(k/32), then round to FP32.
// Table entries are 2^(j/32) rounded to double, j = 0..31.
__device__ constexpr double ref_pow2[32] = {
    0x1.0000000000000p+0, 0x1.059b0d3158574p+0, 0x1.0b5586cf9890fp+0, 0x1.11301d0125b51p+0,
    0x1.172b83c7d517bp+0, 0x1.1d4873168b9aap+0, 0x1.2387a6e756238p+0, 0x1.29e9df51fdee1p+0,
    0x1.306fe0a31b715p+0, 0x1.371a7373aa9cbp+0, 0x1.3dea64c123422p+0, 0x1.44e086061892dp+0,
    0x1.4bfdad5362a27p+0, 0x1.5342b569d4f82p+0, 0x1.5ab07dd485429p+0, 0x1.6247eb03a5585p+0,
    0x1.6a09e667f3bcdp+0, 0x1.71f75e8ec5f74p+0, 0x1.7a11473eb0187p+0, 0x1.82589994cce13p+0,
    0x1.8ace5422aa0dbp+0, 0x1.93737b0cdc5e5p+0, 0x1.9c49182a3f090p+0, 0x1.a5503b23e255dp+0,
    0x1.ae89f995ad3adp+0, 0x1.b7f76f2fb5e47p+0, 0x1.c199bdd85529cp+0, 0x1.cb720dcef9069p+0,
    0x1.d5818dcfba487p+0, 0x1.dfc97337b9b5fp+0, 0x1.ea4afa2a490dap+0, 0x1.f50765b6e4540p+0,
};

__device__ inline float ref_scalar_exp(float x) {
    if (x > 0x1.62e42ep+6f) return INFINITY;
    if (x < -0x1.9fe368p+6f) return 0.f;
    constexpr double inv = 0x1.71547652b82fep+5;
    const double k = fma(double(x), inv, 0x1.8p52) - 0x1.8p52;
    const double r = fma(double(x), inv, -k);
    const double a = fma(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    const double b = fma(0x1.62e42ff0c52d6p-6, r, 1.);
    return float(fma(a, r*r, b) * ldexp(ref_pow2[int(k) & 31], int(k) >> 5));
}

// The FP32 log(2) split used for log1pf and expm1f on the P0 host.
constexpr float LN2_HI = 0x1.62e300p-1f, LN2_LO = 0x1.2fefa2p-17f;

// Scalar log1pf for softplus only (0 <= x <= exp(20)). Keep the
// addition error of 1+x, reduce to 1+f near one, and evaluate the
// odd log series in f/(2+f). Each operation here rounds separately.
__device__ inline float ref_log1p(float x) {
    if (x < 0x1p-29f) return x - .5f * (x*x);
    float f = x, correction = 0;
    int k = 0;
    if (x > 0x1.a827acp-2f) {
        const float u = 1.f + x;
        const uint32_t bits = __float_as_uint(u);
        k = int(bits >> 23) - 127;
        correction = (k > 0 ? 1.f - (u - x) : x - (u - 1.f)) / u;
        const uint32_t frac = bits & 0x7fffffu;
        const bool halve = frac > 0x3504f6u;
        k += halve;
        f = __uint_as_float(frac | (halve ? 0x3f000000u : 0x3f800000u)) - 1.f;
        if (f == 0) return k * LN2_HI + (k * LN2_LO + correction);
    }
    const float s = f / (2.f + f), z = s*s, h = .5f*f*f;
    float p = 0x1.2f112ep-3f;
    p = p*z + 0x1.39a09ep-3f;
    p = p*z + 0x1.74664ap-3f;
    p = p*z + 0x1.c71c52p-3f;
    p = p*z + 0x1.24924ap-2f;
    p = p*z + 0x1.99999ap-2f;
    p = p*z + 0x1.555556p-1f;
    const float tail = s * (h + z*p);
    return k == 0 ? f - (h - tail) : k*LN2_HI - ((h - (tail + (k*LN2_LO + correction))) - f);
}

// Beta, one row per update. Sigmoid is scalar exp, add one, reciprocal.
__global__ void ref_beta(float * b) {
    const int i = blockIdx.x * HEADS + threadIdx.x;
    b[i] = 1.f / (1.f + ref_scalar_exp(-b[i]));
}

// One decay per head. Add dt bias, softplus (identity above 20), multiply
// by A, optionally clamp the log decay, then exponentiate once per token.
__global__ void ref_decay(float * alpha, const float * dt, const float * a, float minimum) {
    const int h = threadIdx.x;
    const float t = alpha[h] + dt[h];
    float g = (t > 20.f ? t : ref_log1p(ref_scalar_exp(t))) * a[h];
    if (minimum < 0.f) g = fmaxf(minimum, fminf(g, 0.f));
    alpha[h] = ref_scalar_exp(g);
}

// State [head][value][key] (contiguous 128-float column per value). Each thread
// owns one value column. Multiply by the same decay for all 128 rows before updates.
__global__ void ref_decay_state(float * state, const float * decay) {
    const int h = blockIdx.x;
    float * col = state + (h * V + threadIdx.x) * STATE;
    #pragma unroll 1
    for (int i = 0; i < STATE; ++i) col[i] *= decay[h];
}

// The R0 CPU's 128-term FP32 dot (ggml_vec_dot_f32, AVX). Each partial
// visits j, j+32, j+64, j+96 by FMA, then combine offsets 16, 8, 4, 1, 2.
__device__ inline float ref_state_dot(const float * col, const float * x) {
    static_assert(order::cpu<order::state_dot>);
    auto term = [&](int j) {
        float s = 0.f;
        #pragma unroll 1
        for (int i = 0; i < STATE; i += 32) s = fmaf(col[i + j], x[i + j], s);
        return s;
    };
    auto sum4 = [&](int j) { return (term(j) + term(j + 16)) + (term(j + 8) + term(j + 24)); };
    auto sum8 = [&](int j) { return sum4(j) + sum4(j + 4); };
    return (sum8(0) + sum8(1)) + (sum8(2) + sum8(3));
}

// One Householder step per launch. Subtract the fixed-order state dot from
// v, multiply by beta, then FMA k*delta into the column. The next launch
// observes the fully updated state.
__global__ void ref_delta(float * state, const float * k, const float * v, const float * beta) {
    const int h = blockIdx.x, j = threadIdx.x;
    float * col = state + (h * V + j) * STATE;
    const float dot = ref_state_dot(col, k + h * STATE);
    const float delta = (v[h * V + j] - dot) * beta[h];
    #pragma unroll 1
    for (int i = 0; i < STATE; ++i) col[i] = fmaf(k[h * STATE + i], delta, col[i]);
}

// After the third update, multiply the fixed-order state dot with q
// by 1/sqrt(128) exactly once.
__global__ void ref_query(const float * state, const float * q, float * y) {
    const int h = blockIdx.x, j = threadIdx.x;
    const float dot = ref_state_dot(state + (h * V + j) * STATE, q + h * STATE);
    y[h * V + j] = dot * (1.f / sqrtf(float(STATE)));
}

// Per head, multiply the query result by the already activated output gate.
__global__ void ref_gate(float * y, const float * gate) {
    const int i = blockIdx.x * V + threadIdx.x;
    y[i] *= gate[i];
}

// CPU expm1f order restricted to the two arguments used by positive
// tanhf: (-2,0] and [2,44). Reduce by log(2), retain the subtraction
// error and reconstruct 2^k*exp(r)-1 without losing the small residual.
__device__ inline float ref_expm1(float x) {
    if (fabsf(x) < 0x1p-25f) return x;
    const int k = fabsf(x) <= 0x1.62e430p-2f ? 0 :
                  int(x * 0x1.715476p+0f + copysignf(.5f, x));
    const float hi = x - k*LN2_HI, lo = k*LN2_LO;
    const float r = hi - lo, c = (hi - r) - lo;
    const float h = .5f*r, z = h*r;
    float p = -0x1.afdb76p-23f;
    p = p*z + 0x1.0cfca8p-18f;
    p = p*z - 0x1.4ce19ap-14f;
    p = p*z + 0x1.a01a02p-10f;
    p = p*z - 0x1.111112p-5f;
    p = p*z + 1.f;
    const float q = 3.f - h*p;
    const float e = z * ((p - q) / (6.f - r*q));
    if (!k) return r - (r*e - z);
    const float err = (r * (e - c) - c) - z;
    if (k == -1) return .5f * (r - err) - .5f;
    if (k < -1 || k > 56) return ldexpf(1.f - (err - r), k) - 1.f;
    const float inv = ldexpf(1.f, -k);
    return ldexpf(k <= 22 ? (1.f - inv) - (err - r) : 1.f + (r - (err + inv)), k);
}

// Positive half of the reference CPU's tanhf, expressed via expm1f.
// ReLU maps the nonpositive half to zero. Below one use expm1(-2x)
// to avoid cancellation, above it subtract the small tail from one.
__device__ inline float ref_relu_tanh(float x) {
    if (x <= 0.f) return 0.f;
    if (x < 1.f) {
        const float t = ref_expm1(-2.f * x);
        return -t / (t + 2.f);
    }
    return x >= 22.f ? 1.f : 1.f - 2.f / (ref_expm1(2.f * x) + 2.f);
}

// Per dense, shared or routed feature: divide by 16, apply positive
// tanh, multiply by 16, then square. One independent row per block.
__global__ void ref_dense_activation(float * x, int n, int stride = 0) {
    x += blockIdx.x * n + blockIdx.y*stride;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float t = 16.f * ref_relu_tanh(x[i] / 16.f);
        x[i] = t * t;
    }
}

// One FP32 addition per component, one row per block. The destination may alias either input.
template<order::kind O = order::cross_card>
__global__ void ref_sum(const float * a, const float * b, float * y, int n) {
    static_assert(order::cpu<O>);
    const int at = blockIdx.x*n;
    a += at; b += at; y += at;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = a[i] + b[i];
}

constexpr int PAGE = 64;
inline int page_count(int n) { return (n + PAGE-1)/PAGE; }

constexpr int KV_PAGE = PAGE / KV_NC;
static_assert(PAGE % (16 * KV_NC) == 0);

// Where a card leaves the partial heads of row t. The parts whose group of
// LOCAL_Q heads has this rank's parity stay here, the others go to rank^1.
struct kv_out {
    float * part, * peer;
    static constexpr int groups = KV_NC/2, stride = groups*PART; // per row and side
    __device__ __forceinline__ float * at(int rank, int t, int group) const {
        return ((group^rank)&1 ? peer : part) + (size_t(t)*groups + (group>>1))*PART;
    }
};

// Scores, masks and radix ties always refer to logical time. Only the
// final address of a half row uses the local physical page. Index keys
// live at phys(t) on every card, K and V at row(t) on the owner only.
struct ref_kv {
    __half (*key)[HD], (*value)[HD], (*index)[IDX_DIM];
    const int * pages;
    int rank;

    __host__ __device__ __forceinline__ bool owns(int t) const { return KV_NC == 1 || t % KV_NC == rank; }
    // Owned rows among the first n, and the position of the k-th one.
    __host__ __device__ __forceinline__ int owned(int n) const {
        return KV_NC == 1 ? n : (n + KV_NC-1 - rank) / KV_NC;
    }
    __host__ __device__ __forceinline__ int nth(int k) const { return KV_NC == 1 ? k : k*KV_NC + rank; }
    __device__ __forceinline__ int row(unsigned t) const {
        return pages[t / PAGE]*KV_PAGE + int(t % PAGE) / KV_NC;
    }

    __device__ __forceinline__ int phys(unsigned t) const {
        return pages[t / PAGE]*PAGE + int(t % PAGE);
    }
};

// Compact the ascending selection into this card's own entries. Thread
// tx of 256 holds eight consecutive IDs, and at is the number of owned
// IDs in lower lanes of its wave. Add the totals of the lower waves.
struct kv_scan {
    int id[8], at = 0, total = 0;
    __device__ __forceinline__ kv_scan(const ref_kv & cache, const int32_t * ids, int tx) {
        *reinterpret_cast<int4 *>(id)   = *reinterpret_cast<const int4 *>(ids + 8*tx);
        *reinterpret_cast<int4 *>(id+4) = *reinterpret_cast<const int4 *>(ids + 8*tx + 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint64_t mask = __ballot(cache.owns(id[j]));
            total += __popcll(mask);
            at += int(__builtin_amdgcn_mbcnt_hi(unsigned(mask >> 32), __builtin_amdgcn_mbcnt_lo(unsigned(mask), 0u)));
        }
    }
};

// The sole KV head serves every query head. Round each unrotated component to FP16
// (nearest even) before this position participates in attention.
__global__ void ref_store_kv(ref_kv cache, int pos, const float * k, const float * v, const float * index) {
    const int j = threadIdx.x;
    const bool copy = !cache.pages; // a one-row diagnostic copy
    if (copy || cache.owns(pos)) {
        const int at = copy ? pos : cache.row(pos);
        cache.key[at][j] = __float2half_rn(k[j]);
        cache.value[at][j] = __float2half_rn(v[j]);
    }
    if (j < IDX_DIM) cache.index[copy ? pos : cache.phys(pos)][j] = __float2half_rn(index[j]);
}

// Indexer LayerNorm. ggml_vec_sum_f32 sums in double, then rounds before
// dividing. ggml_vec_cvar_f32 reduces centered FP32 squares eight at a
// time (4,2,1), summing groups in order in double. Round the variance,
// then apply the scale, learned gain and bias as three separate operations.
__global__ void ref_layer_norm(const float * x, float * y, int n, float eps,
                               const float * weight, const float * bias, int stride = 0) {
    static_assert(order::cpu<order::layer_norm>);
    x += blockIdx.x * stride;
    y += blockIdx.x * stride;
    double sum = 0;
    for (int i = threadIdx.x; i < n; i += WAVE) {
        const float v = x[i];
        for (int j = 0; j < WAVE; ++j) sum += __shfl(v, j, WAVE);
    }
    const float mean = float(sum) / n;
    double ss = 0;
    for (int i = threadIdx.x; i < n; i += WAVE) {
        const float v = x[i] - mean;
        float sq = v * v;
        for (int step : {4, 2, 1}) sq += __shfl_xor(sq, step, 8);
        for (int j = 0; j < WAVE; j += 8) ss += __shfl(sq, j, WAVE);
    }
    const float scale = 1.f / sqrtf(float(ss / n) + eps);
    for (int i = threadIdx.x; i < n; i += WAVE)
        y[i] = ((x[i] - mean) * scale) * weight[i] + bias[i];
}

// Decode indexer LayerNorm: 4-wave stride-256 FP64 tree for mean and variance,
// matching cycle/verify/draft layer_norm() bit for bit.
__global__ void ref_decode_layer_norm(const float * x, float * y, int n, float eps,
                                      const float * weight, const float * bias, int stride = 0) {
    static_assert(order::decode_layer_norm == order::kind::tree_f64 && order::decode_rms_threads == 4*WAVE);
    x += blockIdx.x * stride;
    y += blockIdx.x * stride;
    double part[4] = {};
    for (int w = 0; w < 4; ++w) {
        for (int i = w*WAVE + threadIdx.x; i < n; i += order::decode_rms_threads)
            part[w] += double(x[i]);
        for (int d = WAVE/2; d; d /= 2) part[w] += __shfl_xor(part[w], d, WAVE);
    }
    const float mean = float((part[0]+part[2])+(part[1]+part[3])) / n;
    double sp[4] = {};
    for (int w = 0; w < 4; ++w) {
        for (int i = w*WAVE + threadIdx.x; i < n; i += order::decode_rms_threads) {
            const float v = x[i] - mean;
            sp[w] += double(v * v);
        }
        for (int d = WAVE/2; d; d /= 2) sp[w] += __shfl_xor(sp[w], d, WAVE);
    }
    const float scale = 1.f / sqrtf(float(((sp[0]+sp[2])+(sp[1]+sp[3])) / n) + eps);
    for (int i = threadIdx.x; i < n; i += WAVE)
        y[i] = ((x[i] - mean) * scale) * weight[i] + bias[i];
}

// CPU ggml_vec_dot_f32: 32 stride-32 FMA partials, then these offsets.
// Used for both the router and the indexer (including widened FP16 keys).
__device__ inline float ref_f32_dot_sum(float dot) {
    for (int step : {16, 8, 4, 1, 2}) dot += __shfl_xor(dot, step, 32);
    return dot;
}

__device__ __forceinline__ float ref_load_f32(const float * p, int i) { return p[i]; }
__device__ __forceinline__ float ref_load_f32(const uint16_t * p, int i) {
    return __uint_as_float(uint32_t(p[i]) << 16);
}

// One row per expert or indexer head. Scale after the full dot.
template<order::kind O, class W = const float *>
__global__ void ref_f32_project(W w, const float * x, float * y, float scale,
                                int stride = 0, int * mismatch = nullptr) {
    static_assert(order::cpu<O> || O == order::kind::tree32_f32);
    const int row = blockIdx.x;
    x += blockIdx.y * stride;
    y += blockIdx.y * stride;
    float dot = 0.f;
    if constexpr (O == order::kind::tree32_f32) {
        static_assert(D % 256 == 0);
        const int lane = threadIdx.x;
        #pragma unroll 1
        for (int base = 0; base < D; base += 256) {
            const int off = base + lane * 8;
            const uint4 w4 = *reinterpret_cast<const uint4 *>(w + size_t(row) * D + off);
            const float4 x0 = *reinterpret_cast<const float4 *>(x + off);
            const float4 x1 = *reinterpret_cast<const float4 *>(x + off + 4);
            dot = fmaf(__uint_as_float((w4.x & 0xffffu) << 16), x0.x, dot);
            dot = fmaf(__uint_as_float(w4.x & 0xffff0000u),     x0.y, dot);
            dot = fmaf(__uint_as_float((w4.y & 0xffffu) << 16), x0.z, dot);
            dot = fmaf(__uint_as_float(w4.y & 0xffff0000u),     x0.w, dot);
            dot = fmaf(__uint_as_float((w4.z & 0xffffu) << 16), x1.x, dot);
            dot = fmaf(__uint_as_float(w4.z & 0xffff0000u),     x1.y, dot);
            dot = fmaf(__uint_as_float((w4.w & 0xffffu) << 16), x1.z, dot);
            dot = fmaf(__uint_as_float(w4.w & 0xffff0000u),     x1.w, dot);
        }
        for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);
    } else {
        for (int i = threadIdx.x; i < D; i += 32) dot = fmaf(ref_load_f32(w, row * D + i), x[i], dot);
        dot = ref_f32_dot_sum(dot);
    }
    if (!threadIdx.x) {
        if (!mismatch) y[row] = dot * scale;
        else if (__float_as_uint(dot * scale) != __float_as_uint(y[row]))
            atomicMin(mismatch, int(blockIdx.y * gridDim.x) + row);
    }
}

typedef _Float16 m5_h2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ m5_h2 m5_to_h2(unsigned int u) { return __builtin_bit_cast(m5_h2, u); }

static constexpr int FLASH_TP = 32;
static constexpr int FLASH_TILES_PER_SPLIT = 2; // 64 keys per split, independent of T
static constexpr int FLASH_MAX_SPLITS = INDEX_K / (FLASH_TP * FLASH_TILES_PER_SPLIT); // 32
static constexpr int FLASH_PART_STRIDE = HD + 2; // 256 acc + m + l

// Fixed FMA polynomial exp2(x) for x <= 0 (range reduction + ldexp), bit-identical
// across cycle, verify, draft, R1, and CPU. Returns 0 for x <= -125 or NaN.
__host__ __device__ __forceinline__ float m5_exp2_f32(float x) {
    const bool ok = x > -125.f;
    const float xc = ok ? x : 0.f;
    const float n = nearbyintf(xc);
    const float f = xc - n;
#ifdef __HIP_DEVICE_COMPILE__
    auto lit = [](uint32_t u) { float v; asm volatile("s_mov_b32 %0, %1" : "=s"(v) : "i"(u)); return v; };
    float p = lit(0x39222002u);
    p = fmaf(p, f, lit(0x3aaf844bu));
    p = fmaf(p, f, lit(0x3c1d950eu));
    p = fmaf(p, f, lit(0x3d6357b6u));
    p = fmaf(p, f, lit(0x3e75fdf0u));
    p = fmaf(p, f, lit(0x3f317218u));
#else
    float p = 0x1.444004p-13f;
    p = fmaf(p, f, 0x1.5f0896p-10f);
    p = fmaf(p, f, 0x1.3b2a1cp-7f);
    p = fmaf(p, f, 0x1.c6af6cp-5f);
    p = fmaf(p, f, 0x1.ebfbe0p-3f);
    p = fmaf(p, f, 0x1.62e430p-1f);
#endif
    p = fmaf(p, f, 1.f);
    const int k = int(n);
    const uint32_t bits = uint32_t(k + 127) << 23;
    float scale;
    __builtin_memcpy(&scale, &bits, sizeof(scale));
    return ok ? (p * scale) : 0.f;
}

// One 16-lane group per visible position, matching cycle_grid::index() bit for bit
// (order::decode_index = kind::dot2_f16): FP16 query + FP16 key via 4 v_dot2_f32_f16,
// XOR 8,4,2,1 reduction, ReLU * weight summed in ascending head order.
__global__ void ref_index_scores(ref_kv cache, const float * q, const float * w, float * scores) {
    static_assert(order::decode_index == order::kind::dot2_f16 && IDX_DIM == 128);
    const int t = blockIdx.x, lane = threadIdx.x;
    const uint32_t * kp = reinterpret_cast<const uint32_t *>(cache.index[cache.phys(t)] + lane * 8);
    float score = 0.f;
    #pragma unroll 1
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float * qh = q + h * IDX_DIM + lane * 8;
        float d = 0.f;
        #pragma unroll 1
        for (int u = 0; u < 4; ++u) {
            const __half h0 = __float2half(qh[2 * u]), h1 = __float2half(qh[2 * u + 1]);
            const m5_h2 q2 = m5_to_h2(uint32_t(__half_as_ushort(h0)) | (uint32_t(__half_as_ushort(h1)) << 16));
            d = __builtin_amdgcn_fdot2(q2, m5_to_h2(kp[u]), d, false);
        }
        for (int s = 8; s; s >>= 1) d += __shfl_xor(d, s);
        score += fmaxf(d, 0.f) * w[h];
    }
    if (!lane) scores[t] = score + 0.f;
}

__device__ inline uint32_t ref_index_key(float score) {
    const uint32_t bits = __float_as_uint(score);
    return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}

// One thread owns P0's four histograms, most significant byte first.
// Rank is one-based within the matching prefix. Decode lists the winners
// in position order. Prefill lists strict winners, then the cutoff ties,
// each in position order. Keep the original time axis for two-pass
// attention so a masked entry never shifts a reduction lane.
template<bool TiesLast = false>
__global__ void ref_index_select(const float * scores, int n, int32_t * ids, uint8_t * keep) {
    __shared__ int count[256];
    uint32_t cutoff = 0, mask = 0;
    int rank = INDEX_K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int j = 0; j < 256; ++j) count[j] = 0;
        for (int t = 0; t < n; ++t) {
            const uint32_t key = ref_index_key(scores[t]);
            if ((key & mask) == cutoff) ++count[(key >> shift) & 255u];
        }
        int byte = 255;
        while (rank > count[byte]) rank -= count[byte--];
        cutoff |= uint32_t(byte) << shift;
        mask |= 255u << shift;
    }
    int at = 0, rem = rank, tie = INDEX_K-rank;
    for (int t = 0; t < n; ++t) {
        const uint32_t key = ref_index_key(scores[t]);
        const bool live = key > cutoff || (key == cutoff && rem > 0);
        if (key == cutoff && rem > 0) --rem;
        keep[t] = live;
        if (live) ids[TiesLast && key == cutoff ? tie++ : at++] = t;
    }
}

// ggml_vec_dot_f16_f32 on AVX: four vectors of eight partials, each
// accumulating every 32nd product. Combine adjacent vectors, then halves.
__device__ inline float ref_half_dot_sum(float x) {
    for (int step : {8, 16, 4, 2, 1}) x += __shfl_xor(x, step, 32);
    return x;
}

// One block per query head and visible position. FMA FP32 Q with widened
// FP16 K in increasing dimension, stride 32. Apply 1/sqrt(256) after reduction.
__global__ void ref_scores(ref_kv cache, const float * q, const uint8_t * keep, float * scores, int n) {
    static_assert(order::cpu<order::attention_dot>);
    const int t = blockIdx.x, h = blockIdx.y;
    float dot = 0;
    for (int i = threadIdx.x; i < HD; i += 32)
        dot = fmaf(__half2float(cache.key[cache.phys(t)][i]), q[h * HD + i], dot);
    dot = ref_half_dot_sum(dot);
    if (!threadIdx.x) scores[h * n + t] = keep && !keep[t] ? -INFINITY : dot * (1.f / 16.f);
}

// One block per head. Subtract the row maximum. Sum exponentials in groups
// of eight (4,2,1), add group totals in time order as ggml_float, then
// multiply by the FP32 reciprocal. Masked positions contribute zero.
__global__ void ref_softmax(float * scores, int n) {
    static_assert(order::cpu<order::softmax_sum>);
    float * row = scores + blockIdx.x * n;
    float hi = -INFINITY;
    for (int t = threadIdx.x; t < n; t += 8) hi = fmaxf(hi, row[t]);
    for (int step = 4; step; step /= 2) hi = fmaxf(hi, __shfl_xor(hi, step, 8));
    double sum = 0;
    for (int i = 0; i < n; i += 8) {
        const int t = i + threadIdx.x;
        float a = t < n && row[t] != -INFINITY ? ref_vec_exp(row[t] - hi) : 0.f;
        if (t < n) row[t] = a;
        for (int step = 4; step; step /= 2) a += __shfl_xor(a, step, 8);
        sum += a;
    }
    const float inv = float(1.0 / sum);
    for (int t = threadIdx.x; t < n; t += 8) row[t] *= inv;
}

// One block per head and value dimension. FMA the widened FP16 values
// with FP32 probabilities in increasing time, stride 32. Missing lanes
// contribute zero, equivalent to ggml's masked KV padding.
__global__ void ref_attend(ref_kv cache, const float * prob, int n, float * out) {
    static_assert(order::cpu<order::attention_value>);
    const int j = blockIdx.x, h = blockIdx.y;
    float dot = 0;
    for (int t = threadIdx.x; t < n; t += 32)
        dot = fmaf(__half2float(cache.value[cache.phys(t)][j]), prob[h * n + t], dot);
    dot = ref_half_dot_sum(dot);
    if (!threadIdx.x) out[h * HD + j] = dot;
}

// R1 reference for Qwen4-style split-K flash attention (order::decode_attention = kind::flash_f16).
// Bit-identical to cycle_grid::attention(): 32-key tiles, 64-key splits, FP16 v_dot2 QK/V,
// m5_exp2_f32 online softmax + FP16 probs, and ascending combine.
__global__ void ref_flash_split(ref_kv cache, const float * q, const int32_t * sel, int n, float * partials) {
    static_assert(order::decode_attention == order::kind::flash_f16 && HD == 256);
    constexpr float SC = 0.0625f * 1.4426950408889634f;
    constexpr float FBIG = -1e30f;
    const int sp = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const bool sparse = n > INDEX_K;
    // The split covers 64 consecutive entries of this card's own list.
    constexpr int span = FLASH_TP * FLASH_TILES_PER_SPLIT;
    __shared__ int rows[span], total;
    if (!lane) {
        int at = 0;
        for (int i = 0; i < (sparse ? INDEX_K : n); ++i) {
            const int pos = sparse ? sel[i] : i;
            if (!cache.owns(pos)) continue;
            if (at / span == sp) rows[at % span] = cache.row(pos);
            ++at;
        }
        total = at;
    }
    __syncthreads();
    const int count = total;
    const int ntiles = (count + FLASH_TP - 1) / FLASH_TP;
    const int tl0 = sp * FLASH_TILES_PER_SPLIT;
    const int tl1 = min(ntiles, tl0 + FLASH_TILES_PER_SPLIT);
    const float * qr = q + h * HD;

    __shared__ __half pw[FLASH_TP];
    float m_run = FBIG, l_ln = 0.f;
    float ac[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int tl = tl0; tl < tl1; ++tl) {
        const int ki = tl * FLASH_TP + lane;
        const __half * kr = cache.key[rows[min(ki, count - 1) % span]];
        float s0 = 0.f, s1 = 0.f;
        for (int c = 0; c < 32; ++c) {
            const uint4 k4 = *reinterpret_cast<const uint4 *>(kr + c * 8);
            const float4 q0 = *reinterpret_cast<const float4 *>(qr + c * 8);
            const float4 q1 = *reinterpret_cast<const float4 *>(qr + c * 8 + 4);
            const __half2 qh0 = __float22half2_rn(make_float2(q0.x, q0.y));
            const __half2 qh1 = __float22half2_rn(make_float2(q0.z, q0.w));
            const __half2 qh2 = __float22half2_rn(make_float2(q1.x, q1.y));
            const __half2 qh3 = __float22half2_rn(make_float2(q1.z, q1.w));
            s0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(m5_h2, qh0), m5_to_h2(k4.x), s0, false);
            s1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(m5_h2, qh1), m5_to_h2(k4.y), s1, false);
            s0 = __builtin_amdgcn_fdot2(__builtin_bit_cast(m5_h2, qh2), m5_to_h2(k4.z), s0, false);
            s1 = __builtin_amdgcn_fdot2(__builtin_bit_cast(m5_h2, qh3), m5_to_h2(k4.w), s1, false);
        }
        const float s = (ki < count) ? (s0 + s1) * SC : FBIG;
        float mt = s;
        #pragma unroll
        for (int d = 16; d; d >>= 1) mt = fmaxf(mt, __shfl_xor(mt, d, 32));
        const float mn = fmaxf(m_run, mt);
        if (mn > FBIG) {
            const float al = m5_exp2_f32(m_run - mn);
            const __half ph = __float2half(s > FBIG ? m5_exp2_f32(s - mn) : 0.f);
            l_ln = l_ln * al + __half2float(ph);
            pw[lane] = ph;
            if (al != 1.f) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) ac[i] *= al;
            }
            m_run = mn;
        } else {
            pw[lane] = __float2half(0.f);
        }
        __syncthreads();

        const int d0 = lane * 8;
        for (int k2 = 0; k2 < FLASH_TP / 2; ++k2) {
            const m5_h2 p2 = m5_to_h2(*reinterpret_cast<const unsigned *>(pw + k2 * 2));
            const int p0 = tl * FLASH_TP + k2 * 2;
            const int p1 = p0 + 1;
            const __half * v0 = cache.value[rows[min(p0, count - 1) % span]] + d0;
            const __half * v1 = cache.value[rows[min(p1, count - 1) % span]] + d0;
            const uint16_t m0 = p0 < count ? 0xffffu : 0u;
            const uint16_t m1 = p1 < count ? 0xffffu : 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t h0 = __half_as_ushort(v0[j]) & m0;
                const uint32_t h1 = __half_as_ushort(v1[j]) & m1;
                ac[j] = __builtin_amdgcn_fdot2(p2, m5_to_h2(h0 | (h1 << 16)), ac[j], false);
            }
        }
        __syncthreads();
    }

    float l_sum = l_ln;
    #pragma unroll
    for (int d = 16; d; d >>= 1) l_sum += __shfl_xor(l_sum, d, 32);
    float * dst = partials + (size_t(h) * FLASH_MAX_SPLITS + sp) * FLASH_PART_STRIDE;
    *reinterpret_cast<float4 *>(dst + lane * 8)     = make_float4(ac[0], ac[1], ac[2], ac[3]);
    *reinterpret_cast<float4 *>(dst + lane * 8 + 4) = make_float4(ac[4], ac[5], ac[6], ac[7]);
    if (!lane) {
        dst[HD]     = m_run;
        dst[HD + 1] = l_sum;
    }
}

// Joining two cards' partial softmaxes. Rank zero is always the first
// operand, whichever card computes it. A card with no visible row has
// the floor as its maximum and gets weight zero.
struct kv_weights {
    float a, b, m, sum, inv; // the joined maximum and sum, and 1/sum
    template<class Exp>
    __device__ __forceinline__ kv_weights(float ma, float la, float mb, float lb, float floor, Exp exp) {
        m = fmaxf(ma, mb);
        a = ma == m ? 1.f : ma > floor ? exp(ma - m) : 0.f;
        b = mb == m ? 1.f : mb > floor ? exp(mb - m) : 0.f;
        sum = a * la + b * lb;
        inv = sum > 0.f ? 1.f / sum : 0.f;
    }
    __device__ __forceinline__ float operator()(float x, float y) const { return a * x + b * y; }
};

// Values of LOCAL_Q heads, then [maximum, sum] of each. Only the last merge
// normalizes. An earlier one keeps the layout and may write over zero.
__global__ void ref_heads_merge(const float * zero, const float * one, float * out, bool last) {
    const int h = blockIdx.x, j = h * HD + threadIdx.x, m = LOCAL_Q * HD + 2 * h;
    const kv_weights w(zero[m], zero[m+1], one[m], one[m+1], -1e30f, m5_exp2_f32);
    const float x = w(zero[j], one[j]);
    __syncthreads();
    out[j] = last ? x * w.inv : x;
    if (!last && threadIdx.x < 2) out[m + threadIdx.x] = threadIdx.x ? w.sum : w.m;
}

// With a split cache, leave the sums unnormalized. Heads of rank c fill
// part c, in the layout that ref_heads_merge reads.
__global__ void ref_flash_combine(const float * partials, int nsplits, float * out) {
    constexpr float FBIG = -1e30f;
    const int hh = blockIdx.x, tx = threadIdx.x;
    const float * base = partials + (size_t(hh) * FLASH_MAX_SPLITS) * FLASH_PART_STRIDE;
    __shared__ float ws[FLASH_MAX_SPLITS + 1];
    if (tx < 32) {
        const float mi = tx < nsplits ? base[tx * FLASH_PART_STRIDE + HD] : FBIG;
        float M = mi;
        #pragma unroll
        for (int d = 16; d; d >>= 1) M = fmaxf(M, __shfl_xor(M, d, 32));
        const float wgt = (tx < nsplits && mi > FBIG) ? m5_exp2_f32(mi - M) : 0.f;
        ws[tx] = wgt;
        float lsum = tx < nsplits ? wgt * base[tx * FLASH_PART_STRIDE + HD + 1] : 0.f;
        #pragma unroll
        for (int d = 16; d; d >>= 1) lsum += __shfl_xor(lsum, d, 32);
        if (!tx) ws[FLASH_MAX_SPLITS] = lsum > 0.f ? 1.f / lsum : 0.f;
        if (KV_NC > 1 && !tx) {
            float * meta = out + hh / LOCAL_Q * PART + LOCAL_Q * HD + 2 * (hh % LOCAL_Q);
            meta[0] = M;
            meta[1] = lsum;
        }
    }
    __syncthreads();
    float os = 0.f;
    for (int s = 0; s < nsplits; ++s) {
        const float w = ws[s];
        if (w > 0.f) os += w * base[s * FLASH_PART_STRIDE + tx];
    }
    if (KV_NC > 1) out[hh / LOCAL_Q * PART + hh % LOCAL_Q * HD + tx] = os;
    else out[hh * HD + tx] = os * ws[FLASH_MAX_SPLITS];
}

// FP32 sigmoid: negate, scalar exp, add one, reciprocal. Keep the
// unbiased probability for the expert weights.
__global__ void ref_sigmoid(float * logits) {
    const int i = threadIdx.x;
    logits[i] = 1.f / (1.f + ref_scalar_exp(-logits[i]));
}

struct ref_choice {
    float score;
    int32_t id;
};

__device__ inline ref_choice better(ref_choice a, ref_choice b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

// The P0 CPU argsort compares scores only and is unstable. Mistral5
// breaks equal biased scores by lower expert ID, even for a displaced
// insertion candidate. Count adjacent equal ranks, including ranks 10/11.
struct router_ties { int inside, cutoff; };

__global__ void ref_select(const float * prob, const float * bias, int32_t * ids, router_ties * ties) {
    ref_choice top[USED + 1];
    for (auto & item : top) item = {-INFINITY, NE};
    for (int e = 0; e < NE; ++e) {
        ref_choice candidate{prob[e] + bias[e], e};
        for (int j = 0; j <= USED; ++j) {
            if (candidate.score > top[j].score ||
                (candidate.score == top[j].score && candidate.id < top[j].id)) {
                const auto old = top[j];
                top[j] = candidate;
                candidate = old;
            }
        }
    }
    for (int j = 0; j < USED; ++j) {
        if (ties && top[j].score == top[j+1].score)
            atomicAdd(j+1 == USED ? &ties->cutoff : &ties->inside, 1);
        ids[j] = top[j].id;
    }
}

// Sum the ten original sigmoid probabilities in rank order in ggml_float.
// Round to FP32, clamp to 2^-14, divide, then multiply by expert_weights_scale.
__global__ void ref_weights(const float * prob, const int32_t * ids, float scale, float * norm, float * scaled) {
    static_assert(order::cpu<order::router_sum>);
    double sum = 0;
    for (int j = 0; j < USED; ++j) sum += prob[ids[j]];
    const int r = threadIdx.x;
    norm[r] = prob[ids[r]] / fmaxf(float(sum), 0x1p-14f);
    scaled[r] = norm[r] * scale;
}

struct mx_matrix {
    const uint8_t * values, * exponents;
    int rows, cols;  // per expert on this card
};

// ggml kvalues_fp4, indexed by the Low2 permutation in repack.h. Entries
// are doubled E2M1 values, so use ggml_e8m0_to_fp32_half for the multiplier.
__device__ constexpr int8_t ref_low2[16] = {-6,-8,-12,0,4,6,8,12,-1,1,2,3,0,-2,-3,-4};

__device__ inline float ref_exponent(uint8_t e) {
    return __uint_as_float(e < 2 ? 0x00200000u << e : (uint32_t(e) - 1) << 23);
}

// Prefill: eight lanes form one exact byte dot before each FMA.
// Decode: one lane forms each full block dot, then reduce the FP32
// partials. The Low2 byte holds weights j and j+16.
template<bool Down, order::kind O = Down ? order::expert_down : order::expert_up>
__global__ void ref_expert(mx_matrix w, const int32_t * ids, const q8_input * inputs, float * out) {
    constexpr bool ordered = O == order::kind::block32_fma;
    constexpr int width = ordered ? 8 : order::lanes(O);
    static_assert(width > 0);
    const int r = blockIdx.y, lane = threadIdx.x % width;
    const int row = (blockIdx.x*blockDim.x + threadIdx.x)/width;
    if (row >= w.rows) return;
    const q8_input & a = inputs[Down ? r : 0];
    const int groups = w.cols / 32;
    const int start = (ids[r] * w.rows + row) * groups;
    float sum = 0;
    for (int g = ordered ? 0 : lane; g < groups; g += ordered ? 1 : width) {
        int dot = 0;
        for (int j = ordered ? lane*4 : 0; j < (ordered ? lane*4+4 : 32); ++j) {
            const uint8_t pair = w.values[(start + g) * 16 + j % 16];
            const int code = j < 16 ? pair & 15 : pair >> 4;
            dot += int(ref_low2[code]) * int(a.values[g * 32 + j]);
        }
        if constexpr (ordered)
            for (int step = 4; step; step /= 2) dot += __shfl_xor(dot, step, 8);
        const float scale = ref_exponent(w.exponents[start + g]) * a.scales[g];
        sum = fmaf(float(dot), scale, sum);
    }
    if constexpr (!ordered)
        for (int d = width/2; d; d /= 2) sum += __shfl_xor(sum, d, width);
    if (!lane) out[r * w.rows + row] = sum;
}

// On each card, ten weighted FMAs in router rank order before the TP sum.
__global__ void ref_expert_sum(const float * down, const float * scaled, float * partial) {
    static_assert(order::cpu<order::expert_sum>);
    for (int i = threadIdx.x; i < LATENT; i += blockDim.x) {
        float sum = 0;
        for (int r = 0; r < USED; ++r) sum = fmaf(down[r * LATENT + i], scaled[r], sum);
        partial[i] = sum;
    }
}

// Each lane scans increasing IDs in its vocabulary shard, stride 64.
// Compare XOR partners 32..1, always taking the smaller global ID on ties.
__global__ void ref_argmax(const float * logits, int base, ref_choice * winner) {
    ref_choice best{-INFINITY, VOCAB};
    for (int i = threadIdx.x; i < LOCAL_VOCAB; i += WAVE) best = better(best, {logits[i], base + i});
    for (int step = WAVE / 2; step; step /= 2)
        best = better(best, {__shfl_xor(best.score, step, WAVE), __shfl_xor(best.id, step, WAVE)});
    if (!threadIdx.x) *winner = best;
}

// Each hop compares by score, then lower token ID.
__global__ void ref_merge(const ref_choice * first, const ref_choice * second, ref_choice * result) {
    auto best = *first;
    qz_xfold(best.score, best.id, second->score, second->id);
    *result = best;
}
