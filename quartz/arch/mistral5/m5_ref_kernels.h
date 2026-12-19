// Mistral5 R1, one token and two cards. Included inside namespace m5 after
// m5_hparams.h. All reductions and all intermediate state are FP32. Only
// explicit fmaf operations contract. Each workgroup owns one row or head.
#pragma once
#pragma clang fp contract(off)

constexpr int HEADS = GROUPS / 2, V = INNER / GROUPS;
constexpr int Q = HEADS * STATE, VO = HEADS * V;
constexpr int QK = (1 + R) * Q, CHANNELS = QK + R * VO;
constexpr int LOCAL_FF = FF / 2, WAVE = 64;

struct q8_matrix {
    const int8_t * values;
    const __half * scales;
    int rows, cols;
};

struct q8_input {
    int8_t values[LOCAL_FF];
    float scales[LOCAL_FF / 32];  // exact FP32 expansion of the rounded Q8_0 scale
};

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
__global__ void ref_read(const float * streams, const float * w, float * x) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float a = 0;
        for (int s = 0; s < HC; ++s) a = fmaf(w[s], streams[s * D + i], a);
        x[i] = a;
    }
}

// For each destination, FMA the old streams in order 0, 1, 2. Add the
// separately rounded update product last. No destination sees a new stream.
__global__ void ref_write(float * streams, const float * mix, const float * w, const float * update) {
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

// One wave per vector. Sum squared values at lane + 64*j, then XOR partners
// 32,16,...,1. Multiply x by 1/sqrt(mean+eps), then by its learned weight.
// For Q/K use llama.cpp's L2 form: RMS(eps/n), then multiply by 1/sqrt(n).
__global__ void ref_norm(const float * x, float * y, int n, float eps, const float * weight) {
    const int base = blockIdx.x * n;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += WAVE) {
        const float v = x[base + i];
        ss += v * v;
    }
    for (int step = WAVE / 2; step; step /= 2) ss += __shfl_xor(ss, step, WAVE);
    const float scale = 1.f / sqrtf(ss / n + (weight ? eps : eps / n));
    for (int i = threadIdx.x; i < n; i += WAVE) {
        const int j = base + i;
        y[j] = (x[j] * scale) * (weight ? weight[j] : 1.f / sqrtf(float(n)));
    }
}

// Match ggml-cpu's x86 Q8_0 input conversion. One group per 32 values,
// XOR max-abs 16..1. Round max/127 to binary16. Round x*(127/max) to
// nearest even using the unrounded max, with zero multiplier for an all-zero block.
__global__ void ref_quantize(const float * x, q8_input * a) {
    const int i = blockIdx.x * 32 + threadIdx.x;
    const float v = x[i];
    float hi = fabsf(v);
    for (int step = 16; step; step /= 2) hi = fmaxf(hi, __shfl_xor(hi, step, 32));
    if (!threadIdx.x) a->scales[blockIdx.x] = __half2float(__float2half_rn(hi / 127.f));
    a->values[i] = (int8_t) nearbyintf(v * (hi ? 127.f / hi : 0.f));
}

// One eight-lane block per output row. Lane j sums the four exact signed
// products 4*j..4*j+3 in each Q8_0 block. Visit blocks from left to right,
// FMA each sum times (weight scale * input scale), then XOR-add 4, 2, 1.
__global__ void ref_matvec(q8_matrix w, const q8_input * a, float * y) {
    const int row = blockIdx.x, lane = threadIdx.x, groups = w.cols / 32;
    float acc = 0;
    for (int g = 0; g < groups; ++g) {
        const int b = row * groups + g;
        float dot = 0;
        for (int k = 4 * lane; k < 4 * lane + 4; ++k)
            dot += float(w.values[32 * b + k]) * float(a->values[32 * g + k]);
        const float scale = __half2float(w.scales[b]) * a->scales[g];
        acc = fmaf(dot, scale, acc);
    }
    for (int step = 4; step; step /= 2) acc += __shfl_xor(acc, step, 8);
    if (!lane) y[row] = acc;
}

// One row per projection/head. Add four rounded products oldest first, then
// shift raw projections into history [time][channel], never convolved values.
__global__ void ref_conv(const float * x, const float * w, float * hist, float * y) {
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

// Elementwise SiLU on a projection row, exp before add before division.
__global__ void ref_silu(float * x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = x[i] / (1.f + expf(-x[i]));
}

// Beta, one row per update. Sigmoid is exp, add one, reciprocal.
__global__ void ref_beta(float * b) {
    const int i = blockIdx.x * HEADS + threadIdx.x;
    b[i] = 1.f / (1.f + expf(-b[i]));
}

// One decay per head. Add dt bias, softplus (identity above 20), multiply
// by A, optionally clamp the log decay, then exponentiate once per token.
__global__ void ref_decay(float * alpha, const float * dt, const float * a, float minimum) {
    const int h = threadIdx.x;
    const float t = alpha[h] + dt[h];
    float g = (t > 20.f ? t : log1pf(expf(t))) * a[h];
    if (minimum < 0.f) g = fmaxf(minimum, fminf(g, 0.f));
    alpha[h] = expf(g);
}

// State [head][key][value]. Each thread owns one value column. Multiply
// by the same decay for all 128 rows before the first of three updates.
__global__ void ref_decay_state(float * state, const float * decay) {
    const int h = blockIdx.x;
    for (int i = 0; i < STATE; ++i) state[(h * STATE + i) * V + threadIdx.x] *= decay[h];
}

// The R0 CPU's 128-term FP32 dot (ggml_vec_dot_f32, AVX). Each partial
// visits j, j+32, j+64, j+96 by FMA, then combine offsets 16, 8, 4, 1, 2.
__device__ inline float ref_state_dot(const float * col, const float * x) {
    float sums[32] = {};
    for (int i = 0; i < STATE; i += 32)
        for (int j = 0; j < 32; ++j)
            sums[j] = fmaf(col[(i + j) * V], x[i + j], sums[j]);
    for (int step = 16; step >= 4; step /= 2)
        for (int j = 0; j < step; ++j) sums[j] += sums[j + step];
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

// One Householder step per launch. Subtract the fixed-order state dot from
// v, multiply by beta, then FMA k*delta into the column. The next launch
// observes the fully updated state.
__global__ void ref_delta(float * state, const float * k, const float * v, const float * beta) {
    const int h = blockIdx.x, j = threadIdx.x;
    float * col = state + h * STATE * V + j;
    const float dot = ref_state_dot(col, k + h * STATE);
    const float delta = (v[h * V + j] - dot) * beta[h];
    for (int i = 0; i < STATE; ++i) col[i * V] = fmaf(k[h * STATE + i], delta, col[i * V]);
}

// After the third update, multiply the fixed-order state dot with q
// by 1/sqrt(128) exactly once.
__global__ void ref_query(const float * state, const float * q, float * y) {
    const int h = blockIdx.x, j = threadIdx.x;
    const float dot = ref_state_dot(state + h * STATE * V + j, q + h * STATE);
    y[h * V + j] = dot * (1.f / sqrtf(float(STATE)));
}

// Per head, multiply the query result by the already activated output gate.
__global__ void ref_gate(float * y, const float * gate) {
    const int i = blockIdx.x * V + threadIdx.x;
    y[i] *= gate[i];
}

// For each dense feature, divide by 16, tanh, multiply by 16, ReLU, square.
__global__ void ref_dense_activation(float * x) {
    for (int i = threadIdx.x; i < LOCAL_FF; i += blockDim.x) {
        const float t = fmaxf(0.f, 16.f * tanhf(x[i] / 16.f));
        x[i] = t * t;
    }
}

// Both cards form the same FP32 vector in card order, rank 0 plus rank 1.
__global__ void ref_sum(const float * rank0, const float * rank1, float * y) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = rank0[i] + rank1[i];
}
