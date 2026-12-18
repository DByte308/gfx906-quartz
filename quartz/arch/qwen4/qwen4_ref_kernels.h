// M2 bring-up kernels (PLAN_QWEN4_ENGINE.md §5): one plain kernel per operation of
// llama.cpp's qwen4exp graph, single token, on the TP2 weight slices of qwen4_tp.h.
// Written for checking against llama.cpp's dumps (scripts/qwen4_ref), not for speed: the
// persistent decode cycle folds these phases together once they match.
//
// Activations entering a Q8_0 GEMV are rounded to Q8 blocks of 32 as llama.cpp's HIP
// quantize_q8_1 does (code x / d, the scale f16), so the products differ from the
// reference only in summation order. Included inside namespace q40.
#pragma once

constexpr int QR_TPB = 256;   // threads per block, 4 waves

// a Q8_0 weight on one card: values plane [N][ldv bytes], scales [N][K / 32] f16
struct qw {
    const int8_t * v = nullptr;
    const __half * s = nullptr;
    int64_t ldv = 0;
    int K = 0, N = 0;
};

__device__ __forceinline__ float qr_wsum(float x) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) x += __shfl_xor(x, o, 64);
    return x;
}
__device__ __forceinline__ float qr_wmax(float x) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor(x, o, 64));
    return x;
}
// sum over the block (blockDim a multiple of 64, at most 1024); every thread gets it
__device__ __forceinline__ float qr_bsum(float x) {
    __shared__ float red[16];
    __syncthreads();
    x = qr_wsum(x);
    const int w = threadIdx.x >> 6, nw = blockDim.x >> 6;
    if ((threadIdx.x & 63) == 0) red[w] = x;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; i++) s += red[i];
    return s;
}
__device__ __forceinline__ float qr_bmax(float x) {
    __shared__ float red[16];
    __syncthreads();
    x = qr_wmax(x);
    const int w = threadIdx.x >> 6, nw = blockDim.x >> 6;
    if ((threadIdx.x & 63) == 0) red[w] = x;
    __syncthreads();
    float s = -INFINITY;
    for (int i = 0; i < nw; i++) s = fmaxf(s, red[i]);
    return s;
}
__device__ __forceinline__ float qr_sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float qr_silu(float x) { return x / (1.f + expf(-x)); }

// x [n] f32 -> q [n] int8, s [n / 32]: one thread per block of 32
__global__ void qr_quant(const float * x, int n, int8_t * q, float * s) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n / 32) return;
    const float * xb = x + (size_t) b * 32;
    float amax = 0.f;
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(xb[i]));
    const float d = amax / 127.f;
    for (int i = 0; i < 32; i++) q[(size_t) b * 32 + i] = (int8_t) qz_q8_code_div(xb[i], amax, d);
    s[b] = qz_q8_scale(d);
}

// y[r] = scale * W[row(r)] . a(r): a wave per output row. With ids, output r reads weight
// row ids[r / nper] * nper + r % nper and activation r / nper (a_stride values apart).
// One Q8_0 row . the Q8 activation, summed in the order of llama.cpp's mul_mat_vec_q on GCN
// for one column (mmvq.cu, ncols_dst 1: 2 waves of 64 threads per row, VDR 2, so threads
// 4m .. 4m+3 take the four 8-value quarters of 32-block m). Thread t adds its quarters of
// blocks t/4, t/4 + 32, ... in order, tmp = fma(d_w * d_a, sumi, tmp); wave 1's tmp is added
// to wave 0's (thread t + 64 to t), and the DPP reduction is a pairwise tree over the 64
// lanes. Only that tree is fixed, not which lane computes what: here lane m plays threads
// 4m .. 4m+3 and 4m+64 .. 4m+67 (blocks m + 32 i and m + 16 + 32 i, 32-byte loads), sums
// its four leaves as the tree's first two levels, and a butterfly over lpr lanes does the
// rest. Zero leaves keep the tree exact, so K <= 256 takes K / 32 lanes, else 16.
__device__ __forceinline__ int qr_mmvq_lpr(int K) { return K <= 256 ? K / 32 : 16; }
__device__ __forceinline__ float qr_mmvq(const int8_t * w, const __half * ws, const int8_t * a, const float * as, int K, int li, int lpr) {
    #pragma clang fp contract(off)          // the accumulation's FMA is explicit; nothing else may fuse
    const int nb = K / 32;
    float t[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int h = 0; h < 2; h++)
        for (int kb = li + 16 * h; kb < nb; kb += 32) {
            const int4 w0 = *(const int4 *) (w + kb * 32), w1 = *(const int4 *) (w + kb * 32 + 16);
            const int4 a0 = *(const int4 *) (a + kb * 32), a1 = *(const int4 *) (a + kb * 32 + 16);
            const float d = __half2float(ws[kb]) * as[kb];
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            DOT4(s0, w0.x, a0.x); DOT4(s0, w0.y, a0.y);
            DOT4(s1, w0.z, a0.z); DOT4(s1, w0.w, a0.w);
            DOT4(s2, w1.x, a1.x); DOT4(s2, w1.y, a1.y);
            DOT4(s3, w1.z, a1.z); DOT4(s3, w1.w, a1.w);
            t[h][0] = __builtin_fmaf(d, (float) s0, t[h][0]);
            t[h][1] = __builtin_fmaf(d, (float) s1, t[h][1]);
            t[h][2] = __builtin_fmaf(d, (float) s2, t[h][2]);
            t[h][3] = __builtin_fmaf(d, (float) s3, t[h][3]);
        }
    float v = ((t[0][0] + t[1][0]) + (t[0][1] + t[1][1])) + ((t[0][2] + t[1][2]) + (t[0][3] + t[1][3]));
    for (int o = 1; o < lpr; o <<= 1) v += __shfl_xor(v, o, 64);
    return v;
}

__global__ void qr_gemv(qw W, const int8_t * aq, const float * as, float * y, int nout,
                        const int * ids, int nper, int a_stride, float scale) {
    const int lpr = qr_mmvq_lpr(W.K), lane = threadIdx.x & 63;
    const int r = (blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)) * (64 / lpr) + lane / lpr;
    if (r >= nout) return;
    const int sel = ids ? r / nper : 0;
    const int64_t prow = ids ? (int64_t) ids[sel] * nper + r % nper : r;
    const int8_t * a = aq + (size_t) sel * a_stride;
    const float * sa = as + (size_t) sel * (a_stride / 32);
    const float acc = qr_mmvq(W.v + prow * W.ldv, W.s + prow * (W.K / 32), a, sa, W.K, lane % lpr, lpr);
    if (lane % lpr == 0) y[r] = scale == 1.f ? acc : acc * scale;
}

// y[r] = W[r] . x, W f32 [N][K]: a wave per row (the router, f32 as llama.cpp's)
__global__ void qr_gemv_f32(const float * W, const float * x, float * y, int N, int K) {
    const int r = blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6), lane = threadIdx.x & 63;
    if (r >= N) return;
    float acc = 0.f;
    for (int k = lane; k < K; k += 64) acc += W[(size_t) r * K + k] * x[k];
    acc = qr_wsum(acc);
    if (lane == 0) y[r] = acc;
}

// RMS norm of G groups of n: y = x / sqrt(mean(x^2) + eps) * w (w [G * n], or null).
// A block per group.
__global__ void qr_rms(const float * x, const float * w, float * y, int n, float eps) {
    const float * xg = x + (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = qr_bsum(ss);
    const float sc = 1.f / sqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const size_t j = (size_t) blockIdx.x * n + i;
        y[j] = xg[i] * sc * (w ? w[j] : 1.f);
    }
}

// the token's embedding row out of the Q8_0 table (pinned host), into all HC streams
__global__ void qr_embed(const int8_t * tv, const __half * ts, int64_t ldv, int tok, float * x, float * R) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = (float) tv[(int64_t) tok * ldv + i] * __half2float(ts[(int64_t) tok * (D / 32) + i / 32]);
        x[i] = v;
        for (int s = 0; s < HC; s++) R[s * D + i] = v;
    }
}

// ---- GatedResidual
// li = [lo R | inject HC] * scale: lo -> silu(lo), inject kept
__global__ void qr_hc_lo(const float * li, float scale, int nlo, float * lo, float * inj, int ninj) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nlo) lo[i] = qr_silu(li[i] * scale);
    else if (i < nlo + ninj) inj[i - nlo] = li[i] * scale;
}
// mixed[d] = mean over the streams of xn * sigmoid(gate)
__global__ void qr_hc_mixed(const float * xn, const float * gate, float * mixed) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.f;
    for (int c = 0; c < HC; c++) s += xn[c * D + d] * qr_sigm(gate[c * D + d]);
    mixed[d] = s * (1.f / HC);
}
// R[s][d] += 2 sigmoid(inject[s]) * blk[d]
__global__ void qr_hc_combine(float * R, const float * inj, const float * blk) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HC * D) return;
    R[i] += 2.f * qr_sigm(inj[i / D]) * blk[i % D];
}

// ---- elementwise
__global__ void qr_add(float * y, const float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
// act[i] = silu(g[i]) * u[i]
__global__ void qr_swiglu(const float * g, const float * u, float * act, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) act[i] = qr_silu(g[i]) * u[i];
}

// ---- GDN (one card's heads: HK / 2 k heads, HV / 2 v heads)
constexpr int QR_HKL = HK / Q4_TP, QR_HVL = HV / Q4_TP;
constexpr int QR_CCHL = 2 * QR_HKL * SS + QR_HVL * SS;   // local conv channels q | k | v

// the causal conv over the qkv rows: out = silu(w0 h[t-3] + w1 h[t-2] + w2 h[t-1] + w3 x),
// then the history shifts. hist [3][QR_CCHL], w [QR_CCHL][4]
__global__ void qr_gdn_conv(const float * y, float * hist, const float * w, float * out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= QR_CCHL) return;
    const float x = y[c], h0 = hist[c], h1 = hist[QR_CCHL + c], h2 = hist[2 * QR_CCHL + c];
    const float * wc = w + (size_t) c * 4;
    const float o = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x;
    hist[c] = h1; hist[QR_CCHL + c] = h2; hist[2 * QR_CCHL + c] = x;
    out[c] = qr_silu(o);
}

// one local v head per block, 128 threads, thread j owns state row M[j][:] (the state of
// llama.cpp's gated_delta_net, stored transposed: M[j][i] = S[i][j]). Then the gated
// norm: rms over the head * ssm_norm * sigmoid(z). core_o (pre-norm) and fo [QR_HVL][SS].
__global__ void qr_gdn_step(const float * conv, const float * z, const float * ba, const float * dt_bias,
                            const float * ssm_a, const float * ssm_norm, float * state, float eps,
                            float * core_o, float * fo) {
    const int j = blockIdx.x, t = threadIdx.x;
    const int kh = j % QR_HKL;
    __shared__ float q[SS], k[SS];
    const float qv = conv[kh * SS + t], kv = conv[QR_HKL * SS + kh * SS + t];
    const float qn = qr_bsum(qv * qv), kn = qr_bsum(kv * kv);
    q[t] = qv / sqrtf(qn + eps);
    k[t] = kv / sqrtf(kn + eps);
    __syncthreads();
    const float v = conv[2 * QR_HKL * SS + j * SS + t];
    const float beta = qr_sigm(ba[j]);
    const float a = ba[QR_HVL + j] + dt_bias[j];
    const float sp = a > 20.f ? a : log1pf(expf(a));
    const float dec = expf(sp * ssm_a[j]);
    float * M = state + (size_t) j * SS * SS;
    float sk = 0.f;
    for (int i = 0; i < SS; i++) { M[i * SS + t] *= dec; sk += M[i * SS + t] * k[i]; }
    const float dl = (v - sk) * beta;
    float o = 0.f;
    for (int i = 0; i < SS; i++) { M[i * SS + t] += k[i] * dl; o += M[i * SS + t] * q[i]; }
    o *= 1.f / sqrtf((float) SS);
    core_o[j * SS + t] = o;
    const float ms = qr_bsum(o * o) / SS;
    fo[j * SS + t] = o / sqrtf(ms + eps) * ssm_norm[t] * qr_sigm(z[j * SS + t]);
}

// ---- attention (one card: HQ / 2 q heads, one kv head)
constexpr int QR_HQL = HQ / Q4_TP;

// Split-plane Q8_0 block-32 KV cache helpers (256 int8 values + 8 fp16 scales = 272 B/row).
__device__ __forceinline__ void q4_kv_store_q8(float v, int8_t * __restrict__ q, __half * __restrict__ s, size_t pr, int t) {
    float ax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_xor(ax, off, 32));
    const float d = ax / 127.f;
    const float id = qz_q8_inv(d);
    q[pr * HD + t] = (int8_t) qz_q8_code(v, id);
    if ((t & 31) == 0) s[pr * (HD / 32) + (t >> 5)] = __float2half(d);
}
__device__ __forceinline__ uint2 q4_kv_dequant4(unsigned q4, __half sc) {
    const float d = __half2float(sc);
    const float f0 = (float) (int8_t) (q4 & 0xffu) * d;
    const float f1 = (float) (int8_t) ((q4 >> 8) & 0xffu) * d;
    const float f2 = (float) (int8_t) ((q4 >> 16) & 0xffu) * d;
    const float f3 = (float) (int8_t) ((q4 >> 24) & 0xffu) * d;
    return make_uint2(__builtin_bit_cast(unsigned, __floats2half2_rn(f0, f1)),
                      __builtin_bit_cast(unsigned, __floats2half2_rn(f2, f3)));
}
__device__ __forceinline__ uint4 q4_kv_dequant8(uint2 q8, __half sc) {
    const uint2 lo = q4_kv_dequant4(q8.x, sc);
    const uint2 hi = q4_kv_dequant4(q8.y, sc);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// Native gfx906 INT8 (v_dot4_i32_i8) Q8_0 Q-quantization & 32-elem dot product helpers
// (adapted from llama.cpp-gfx906 fattn-q8.cuh: keeps K in INT8 in LDS, runs 53.6 TOPS sdot4).
__device__ __forceinline__ __half q4_quant_q_block32_h(const __half * __restrict__ src, uint32_t * __restrict__ dst_q) {
    float am = 0.f;
    #pragma unroll 1
    for (int i = 0; i < 32; ++i) {
        am = fmaxf(am, fabsf(__half2float(src[i])));
    }
    const float d = am / 127.f;
    const float id = qz_q8_inv(d);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst_q[i] = ((unsigned int) qz_q8_code(__half2float(src[4 * i + 0]), id) & 0xffu)
                 | (((unsigned int) qz_q8_code(__half2float(src[4 * i + 1]), id) & 0xffu) << 8)
                 | (((unsigned int) qz_q8_code(__half2float(src[4 * i + 2]), id) & 0xffu) << 16)
                 | (((unsigned int) qz_q8_code(__half2float(src[4 * i + 3]), id) & 0xffu) << 24);
    }
    return __float2half(d);
}

// Word qi (values 4qi .. 4qi+3) of src's 32-value block as q4_quant_q_block32_h rounds it,
// and the block's scale (as the f16 it stores): one lane's share without the 8-word array.
__device__ __forceinline__ unsigned int q4_quant_q_word(const __half * __restrict__ src, int qi, float & scale) {
    float am = 0.f;
    #pragma unroll 1
    for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(__half2float(src[i])));
    const float d = am / 127.f;
    const float id = qz_q8_inv(d);
    scale = __half2float(__float2half(d));
    return ((unsigned int) qz_q8_code(__half2float(src[4 * qi + 0]), id) & 0xffu)
         | (((unsigned int) qz_q8_code(__half2float(src[4 * qi + 1]), id) & 0xffu) << 8)
         | (((unsigned int) qz_q8_code(__half2float(src[4 * qi + 2]), id) & 0xffu) << 16)
         | (((unsigned int) qz_q8_code(__half2float(src[4 * qi + 3]), id) & 0xffu) << 24);
}

__device__ __forceinline__ int q4_dot32_q8(uint4 qa, uint4 qb, uint4 ka, uint4 kb) {
    int acc = 0;
    acc = __builtin_amdgcn_sdot4(qa.x, ka.x, acc, false);
    acc = __builtin_amdgcn_sdot4(qa.y, ka.y, acc, false);
    acc = __builtin_amdgcn_sdot4(qa.z, ka.z, acc, false);
    acc = __builtin_amdgcn_sdot4(qa.w, ka.w, acc, false);
    acc = __builtin_amdgcn_sdot4(qb.x, kb.x, acc, false);
    acc = __builtin_amdgcn_sdot4(qb.y, kb.y, acc, false);
    acc = __builtin_amdgcn_sdot4(qb.z, kb.z, acc, false);
    acc = __builtin_amdgcn_sdot4(qb.w, kb.w, acc, false);
    return acc;
}

// q rows [QR_HQL][q HD | gate HD], k / v [HD]: rms norm of q heads and k, rope (neox pairs
// (i, i + ROPE / 2) over the first ROPE dims), k and v into the cache at pos.
// Blocks 0 .. QR_HQL - 1 the q heads, block QR_HQL the k head. HD threads.
__global__ void qr_attn_prep(float * qg, const float * kr, const float * vr, const float * qnw, const float * knw,
                             __half * kc, __half * vc, int pos, float base, float eps) {
    const int h = blockIdx.x, t = threadIdx.x;
    __shared__ float x[HD];
    float * src = h < QR_HQL ? qg + (size_t) h * 2 * HD : nullptr;
    const float xv = h < QR_HQL ? src[t] : kr[t];
    const float ms = qr_bsum(xv * xv) / HD;
    x[t] = xv / sqrtf(ms + eps) * (h < QR_HQL ? qnw[t] : knw[t]);
    __syncthreads();
    float o = x[t];
    if (t < ROPE) {
        const int i = t % (ROPE / 2);
        const float th = (float) pos * powf(base, -2.f * i / ROPE);
        const float c = cosf(th), s = sinf(th);
        o = t < ROPE / 2 ? x[i] * c - x[i + ROPE / 2] * s : x[i] * s + x[i + ROPE / 2] * c;
    }
    if (h < QR_HQL) src[t] = o;
    else { kc[(size_t) pos * HD + t] = __float2half(o); vc[(size_t) pos * HD + t] = __float2half(vr[t]); }
}
__global__ void qr_attn_prep_q8(float * qg, const float * kr, const float * vr, const float * qnw, const float * knw,
                                int8_t * kc_q, __half * kc_s, int8_t * vc_q, __half * vc_s, int pos, float base, float eps) {
    const int h = blockIdx.x, t = threadIdx.x;
    __shared__ float x[HD];
    float * src = h < QR_HQL ? qg + (size_t) h * 2 * HD : nullptr;
    const float xv = h < QR_HQL ? src[t] : kr[t];
    const float ms = qr_bsum(xv * xv) / HD;
    x[t] = xv / sqrtf(ms + eps) * (h < QR_HQL ? qnw[t] : knw[t]);
    __syncthreads();
    float o = x[t];
    if (t < ROPE) {
        const int i = t % (ROPE / 2);
        const float th = (float) pos * powf(base, -2.f * i / ROPE);
        const float c = cosf(th), s = sinf(th);
        o = t < ROPE / 2 ? x[i] * c - x[i + ROPE / 2] * s : x[i] * s + x[i + ROPE / 2] * c;
    }
    if (h < QR_HQL) src[t] = o;
    else {
        q4_kv_store_q8(o, kc_q, kc_s, (size_t) pos, t);
        q4_kv_store_q8(vr[t], vc_q, vc_s, (size_t) pos, t);
    }
}
// a block per local q head, HD threads: softmax(q . k / sqrt(HD)) over 0 .. pos, times v,
// times sigmoid(gate). out [QR_HQL][HD]
__global__ void qr_attn(const float * qg, const __half * kc, const __half * vc, int pos, float * out) {
    extern __shared__ float sc[];   // [pos + 1]
    const int h = blockIdx.x, t = threadIdx.x;
    const float * q = qg + (size_t) h * 2 * HD;
    const float scale = 1.f / sqrtf((float) HD);
    const int w = t >> 6, lane = t & 63, nw = blockDim.x >> 6;
    for (int p = w; p <= pos; p += nw) {
        float s = 0.f;
        for (int i = lane; i < HD; i += 64) s += q[i] * __half2float(kc[(size_t) p * HD + i]);
        s = qr_wsum(s);
        if (lane == 0) sc[p] = s * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int p = t; p <= pos; p += blockDim.x) m = fmaxf(m, sc[p]);
    m = qr_bmax(m);
    float sum = 0.f;
    for (int p = t; p <= pos; p += blockDim.x) { const float e = expf(sc[p] - m); sc[p] = e; sum += e; }
    sum = qr_bsum(sum);
    float o = 0.f;
    for (int p = 0; p <= pos; p++) o += sc[p] * __half2float(vc[(size_t) p * HD + t]);
    out[h * HD + t] = o / sum * qr_sigm(q[HD + t]);
}
__global__ void qr_attn_q8(const float * qg, const int8_t * kc_q, const __half * kc_s,
                           const int8_t * vc_q, const __half * vc_s, int pos, float * out) {
    extern __shared__ float sc[];   // [pos + 1]
    const int h = blockIdx.x, t = threadIdx.x;
    const float * q = qg + (size_t) h * 2 * HD;
    const float scale = 1.f / sqrtf((float) HD);
    const int w = t >> 6, lane = t & 63, nw = blockDim.x >> 6;
    for (int p = w; p <= pos; p += nw) {
        float s = 0.f;
        for (int i = lane; i < HD; i += 64)
            s += q[i] * ((float) kc_q[(size_t) p * HD + i] * __half2float(kc_s[(size_t) p * (HD / 32) + (i >> 5)]));
        s = qr_wsum(s);
        if (lane == 0) sc[p] = s * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int p = t; p <= pos; p += blockDim.x) m = fmaxf(m, sc[p]);
    m = qr_bmax(m);
    float sum = 0.f;
    for (int p = t; p <= pos; p += blockDim.x) { const float e = expf(sc[p] - m); sc[p] = e; sum += e; }
    sum = qr_bsum(sum);
    float o = 0.f;
    const int vb = t >> 5;
    for (int p = 0; p <= pos; p++)
        o += sc[p] * ((float) vc_q[(size_t) p * HD + t] * __half2float(vc_s[(size_t) p * (HD / 32) + vb]));
    out[h * HD + t] = o / sum * qr_sigm(q[HD + t]);
}

// ---- MoE
// softmax over the NE router logits, the top NE_USED (ties to the lower id), their
// probabilities renormalised (llama.cpp build_moe_ffn, SOFTMAX, norm_w). One block of NE.
__global__ void qr_moe_pick(const float * logits, int * ids, float * wts, float scale) {
    __shared__ float p[NE], lp[NE_USED];
    const int t = threadIdx.x;
    const float l = logits[t];
    const float m = qr_bmax(l);
    const float e = expf(l - m);
    const float s = qr_bsum(e);
    p[t] = e / s;
    __syncthreads();
    int r = 0;
    for (int j = 0; j < NE; j++) r += (p[j] > p[t]) | ((p[j] == p[t]) & (j < t));
    if (r < NE_USED) { ids[r] = t; lp[r] = p[t]; }
    __syncthreads();
    if (t < NE_USED) {
        float sum = 0.f;
        for (int k = 0; k < NE_USED; k++) sum += lp[k];
        wts[t] = lp[t] / sum * scale;
    }
}
// y[d] = sum_k wts[k] * yd[k][d]
__global__ void qr_moe_sum(const float * yd, const float * wts, float * y) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.f;
    for (int k = 0; k < NE_USED; k++) s += wts[k] * yd[(size_t) k * D + d];
    y[d] = s;
}
// y[d] += sigmoid(sg . x) * ys[d]: the shared expert behind its scalar gate. One block.
__global__ void qr_shexp_add(const float * sgw, const float * x, const float * ys, float * y, float * sg_out) {
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += sgw[i] * x[i];
    s = qr_bsum(s);
    const float g = qr_sigm(s);
    if (threadIdx.x == 0 && sg_out) *sg_out = g;
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] += g * ys[i];
}

// ---- PLE (layer PLE_LAYER, before its attention mix)
// emb [PLE_HEADS][PLE_DIM] out of the Q8_0 table (pinned host) at the 16 rows
__global__ void qr_ple_gather(const int8_t * tv, const __half * ts, int64_t ldv, const int * rows, float * emb) {
    const int h = blockIdx.x, t = threadIdx.x;
    const int64_t r = rows[h];
    emb[h * PLE_DIM + t] = (float) tv[r * ldv + t] * __half2float(ts[r * (PLE_DIM / 32) + t / 32]);
}
// per stream s: gate_s = sigmoid(sgn(v) sqrt(max(|v|, 1e-6))), v = sum(keyn * queryn) / sqrt(D)
// with keyn / queryn the stream-grouped rms norms of key and R; gated[s][d] = value[d] * gate_s.
// A block per stream.
__global__ void qr_ple_gate(const float * key, const float * R, const float * nk, const float * nq,
                            const float * value, float eps, float * gate, float * gated) {
    const int s = blockIdx.x;
    const float * ks = key + (size_t) s * D, * rs = R + (size_t) s * D;
    float a = 0.f, b = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { a += ks[i] * ks[i]; b += rs[i] * rs[i]; }
    a = qr_bsum(a); b = qr_bsum(b);
    const float ik = 1.f / sqrtf(a / D + eps), iq = 1.f / sqrtf(b / D + eps);
    float dot = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        dot += (ks[i] * ik * nk[s * D + i]) * (rs[i] * iq * nq[s * D + i]);
    dot = qr_bsum(dot) * (1.f / sqrtf((float) D));
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float g = qr_sigm(dot > 0.f ? mag : (dot < 0.f ? -mag : 0.f));
    if (threadIdx.x == 0) gate[s] = g;
    for (int i = threadIdx.x; i < D; i += blockDim.x) gated[s * D + i] = value[i] * g;
}
// the dilated causal conv: conv[c] = w3 x_t + w2 x_{t-3} + w1 x_{t-6} + w0 x_{t-9} over the
// normalized values (history ring hist [9][HC * D] by position), silu; R += gated + conv.
// w f16 [HC * D][4]
__global__ void qr_ple_conv(const float * xn, float * hist, const __half * w, const float * gated, float * R,
                            float * conv_out, int pos) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HC * D) return;
    constexpr int DIL = NGRAM, HIST = 3 * DIL;
    float o = __half2float(w[(size_t) c * 4 + 3]) * xn[c];
    for (int k = 0; k < 3; k++) {
        const int back = (3 - k) * DIL;
        const float xh = pos >= back ? hist[(size_t) ((pos - back) % HIST) * HC * D + c] : 0.f;
        o += __half2float(w[(size_t) c * 4 + k]) * xh;
    }
    hist[(size_t) (pos % HIST) * HC * D + c] = xn[c];
    const float co = qr_silu(o);
    conv_out[c] = co;
    R[c] += gated[c] + co;
}
