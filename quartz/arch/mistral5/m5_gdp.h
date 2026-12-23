// FP32 compact WY scan for GDP prefill. Included in namespace m5 after R1.
// Each local head has 128 key channels, 64 independent value columns and
// three ordered Householder steps per token. No buffer here is peer-read.
#pragma once
static_assert(order::gdp_prefill == order::kind::wy_f32);
static_assert(STATE == 128 && V == 64 && R == 3 && CONV == 4);

__device__ inline float gdp_silu(float v) { return v / (1.f + ref_vec_exp(-v)); }

using gdp_v4f = float __attribute__((ext_vector_type(4)));
using gdp_v2f = float __attribute__((ext_vector_type(2)));

// All rows read the old history. A separate launch advances it once after
// the last convolution reader. Batched BT=16 tokens per 256-thread WG with
// union LDS (11.8 KB, 5 WG/CU, 0 scratch) and exact FP64 c=0..127 RMS sum.
__global__ void __launch_bounds__(256, 4)
gdp_conv(const activations * __restrict__ rows, const float * __restrict__ history,
         const float * __restrict__ weight, gdp_input (* __restrict__ out)[HEADS], int m) {
    static_assert(order::cpu<order::conv, order::rms_sum>);
    constexpr int BT = 16;
    const int t0 = blockIdx.y * BT;
    const int h = blockIdx.x % HEADS, r = blockIdx.x / HEADS;
    const bool value = r > R;
    const int offset = value ? QK + ((r - R - 1) * HEADS + h) * V : (r * HEADS + h) * STATE;
    const int dim = value ? V : STATE;
    const int tid = threadIdx.x;

    __shared__ union {
        float qkv[BT + CONV - 1][STATE];
        float sq[BT][STATE + 1];
    } sm;
    __shared__ float s_w[STATE][CONV];
    __shared__ float s_scale[BT];

    if (tid < dim) {
        const float4 w4 = *(const float4 *)(weight + (offset + tid) * CONV);
        s_w[tid][0] = w4.x; s_w[tid][1] = w4.y; s_w[tid][2] = w4.z; s_w[tid][3] = w4.w;
    }
    const int len = min(BT, m - t0);
    const int n_rows = len + (CONV - 1);
    const int f4_per_row = dim >> 2;
    for (int idx = tid; idx < n_rows * f4_per_row; idx += 256) {
        const int lr = idx / f4_per_row;
        const int c4 = (idx % f4_per_row) << 2;
        const int s = t0 + lr - (CONV - 1);
        const float4 x4 = (s < 0)
            ? *(const float4 *)(history + (s + CONV - 1) * CHANNELS + offset + c4)
            : *(const float4 *)(rows[s].qkv + offset + c4);
        *(float4 *)&sm.qkv[lr][c4] = x4;
    }
    __syncthreads();

    const int lt = tid >> 4, c4_0 = (tid & 15) << 2;
    if (value) {
        if (lt < len) {
            float4 zv;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = c4_0 + k;
                float a = 0.f;
                #pragma unroll
                for (int l = 0; l < CONV; ++l) a += sm.qkv[lt + l][c] * s_w[c][l];
                (&zv.x)[k] = gdp_silu(a);
            }
            *(float4 *)&out[t0 + lt][h].v[r - R - 1][c4_0] = zv;
        }
        return;
    }

    float4 z0, z1;
    if (lt < len) {
        auto comp4 = [&](int c4, float4 & zv) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = c4 + k;
                float a = 0.f;
                #pragma unroll
                for (int l = 0; l < CONV; ++l) a += sm.qkv[lt + l][c] * s_w[c][l];
                (&zv.x)[k] = gdp_silu(a);
            }
        };
        comp4(c4_0, z0);
        comp4(c4_0 + 64, z1);
    }
    __syncthreads();
    if (lt < len) {
        *(float4 *)&sm.sq[lt][c4_0]      = make_float4(z0.x*z0.x, z0.y*z0.y, z0.z*z0.z, z0.w*z0.w);
        *(float4 *)&sm.sq[lt][c4_0 + 64] = make_float4(z1.x*z1.x, z1.y*z1.y, z1.z*z1.z, z1.w*z1.w);
    }
    __syncthreads();
    if (tid < len) {
        double ss = 0.0;
        #pragma unroll 4
        for (int c = 0; c < STATE; c += 4) {
            const float4 q4 = *(const float4 *)&sm.sq[tid][c];
            ss += double(q4.x); ss += double(q4.y); ss += double(q4.z); ss += double(q4.w);
        }
        s_scale[tid] = 1.f / sqrtf(float(ss / STATE) + 1e-6f / STATE);
    }
    __syncthreads();
    if (lt < len) {
        const float sc = s_scale[lt];
        const float inv_s = 1.f / sqrtf(float(STATE));
        const int xslot = r ? r - 1 : R;
        *(float4 *)&out[t0 + lt][h].x[xslot][c4_0]      = make_float4((z0.x*sc)*inv_s, (z0.y*sc)*inv_s, (z0.z*sc)*inv_s, (z0.w*sc)*inv_s);
        *(float4 *)&out[t0 + lt][h].x[xslot][c4_0 + 64] = make_float4((z1.x*sc)*inv_s, (z1.y*sc)*inv_s, (z1.z*sc)*inv_s, (z1.w*sc)*inv_s);
    }
}

__global__ void gdp_history(const activations * rows, int m, float * history, float * final,
                            int mid, float * checkpoint) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= CHANNELS) return;
    // For a checkpoint close to the chunk start some taps still come
    // from the incoming history. Read them before advancing it.
    if (checkpoint) for (int j = 0; j < CONV-1; ++j) {
        const int t = mid + j - (CONV-1);
        checkpoint[j*CHANNELS+c] = t < 0 ? history[(mid+j)*CHANNELS+c] : rows[t].qkv[c];
    }
    // The fused last chunk leaves the live buffers at P-1 for
    // pcache.take(). Stage the state after the prediction row separately.
    for (int j = 0; j < CONV-1; ++j) {
        const int t = m + j - (CONV-1);
        const float x = t < 0 ? history[(m+j)*CHANNELS+c] : rows[t].qkv[c];
        if (final) {
            final[j*CHANNELS+c] = x;
            history[j*CHANNELS+c] = t < 1 ? history[(m+j-1)*CHANNELS+c] : rows[t-1].qkv[c];
        } else history[j*CHANNELS+c] = x;
    }
}

__global__ void gdp_controls(const activations * rows, int m, const float * dt, const float * a,
                             float minimum, gdp_input (*out)[HEADS]) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, t = i / HEADS, h = i % HEADS;
    if (t >= m) return;
    const float x = rows[t].alpha[h] + dt[h];
    float g = (x > 20.f ? x : ref_log1p(ref_scalar_exp(x))) * a[h];
    if (minimum < 0.f) g = fmaxf(minimum, fminf(g, 0.f));
    out[t][h].decay = ref_scalar_exp(g);
    for (int j = 0; j < R; ++j)
        out[t][h].beta[j] = 1.f / (1.f + ref_scalar_exp(-rows[t].beta[j*HEADS+h]));
}

// Batched BT=16 tokens per 256-thread WG (4.4 KB LDS, 0 scratch, exact c=0..63 FP64 sum).
// Optional fused Q8_0 packing (PackQ8=true) directly into dense_panel (V=64 = 2 Q8 blocks
// of 32 floats per head, matching 8-lane groups 0..7 and 8..15 one-for-one).
template<bool PackQ8 = false>
__global__ void __launch_bounds__(256)
gdp_finish(activations * __restrict__ rows, const float * __restrict__ norm, float eps, int m,
           int mp = 0, int8_t * __restrict__ pack_q = nullptr, float * __restrict__ pack_s = nullptr) {
    static_assert(V == 64);
    constexpr int BT = 16;
    __shared__ float s_sq[BT][V + 4];
    __shared__ float s_scale[BT];
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * BT;
    const int len = max(0, min(BT, m - t0));
    const int lt = tid >> 4;
    const int c4 = (tid & 15) << 2;

    float4 v4 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (lt < len) {
        auto & b = rows[t0 + lt];
        const float4 o4 = *(const float4 *)(b.output + h * V + c4);
        const float4 g4 = *(const float4 *)(b.gate + h * V + c4);
        v4.x = o4.x * gdp_silu(g4.x);
        v4.y = o4.y * gdp_silu(g4.y);
        v4.z = o4.z * gdp_silu(g4.z);
        v4.w = o4.w * gdp_silu(g4.w);
        *(float4 *)&s_sq[lt][c4] = make_float4(v4.x * v4.x, v4.y * v4.y, v4.z * v4.z, v4.w * v4.w);
    }
    __syncthreads();
    if (tid < len) {
        double ss = 0.0;
        #pragma unroll 4
        for (int c = 0; c < V; c += 4) {
            const float4 q4 = *(const float4 *)&s_sq[tid][c];
            ss += double(q4.x); ss += double(q4.y); ss += double(q4.z); ss += double(q4.w);
        }
        s_scale[tid] = 1.f / sqrtf(float(ss / V) + eps);
    }
    __syncthreads();
    if constexpr (!PackQ8) {
        if (lt < len) {
            const float sc = s_scale[lt];
            const float4 n4 = *(const float4 *)(norm + h * V + c4);
            *(float4 *)(rows[t0 + lt].output + h * V + c4) =
                make_float4((v4.x * sc) * n4.x, (v4.y * sc) * n4.y, (v4.z * sc) * n4.z, (v4.w * sc) * n4.w);
        }
    } else {
        const int row = t0 + lt;
        if (row >= mp) return;
        const int lane8 = tid & 7;
        const int g = h * 2 + (c4 >> 5);
        const int blk = (g >> 2) * mp + row;
        const int sub = g & 3;
        if (lt < len) {
            const float sc = s_scale[lt];
            const float4 n4 = *(const float4 *)(norm + h * V + c4);
            const float4 y = make_float4((v4.x * sc) * n4.x, (v4.y * sc) * n4.y, (v4.z * sc) * n4.z, (v4.w * sc) * n4.w);
            *(float4 *)(rows[row].output + h * V + c4) = y;
            float mx = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
            mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 1, 8));
            if (!lane8) pack_s[blk * 4 + sub] = __half2float(__float2half_rn(mx / 127.f));
            const float inv = mx ? 127.f / mx : 0.f;
            const unsigned bits = (unsigned(int(nearbyintf(y.x * inv))) & 255u)
                                | ((unsigned(int(nearbyintf(y.y * inv))) & 255u) << 8)
                                | ((unsigned(int(nearbyintf(y.z * inv))) & 255u) << 16)
                                | ((unsigned(int(nearbyintf(y.w * inv))) & 255u) << 24);
            *(unsigned *)(pack_q + size_t(blk) * 128 + sub * 32 + lane8 * 4) = bits;
        } else {
            if (!lane8) pack_s[blk * 4 + sub] = 0.f;
            *(unsigned *)(pack_q + size_t(blk) * 128 + sub * 32 + lane8 * 4) = 0u;
        }
    }
}

// Compile-time 192-entry table of dot pairs (r0, j0, r1, j1) for gdp_prepare<8>,
// covering all 384 dots (276 K-K + 108 Q-K) with 184/192 pairs sharing r0 == r1.
struct gdp_pair_table {
    uint32_t entry[192];
    constexpr gdp_pair_table() : entry{} {
        uint8_t sr[32] = {}, sj[32] = {};
        int ns = 0, out = 0;
        for (int r = 1; r < 24; ++r) {
            int j = 0;
            for (; j + 1 < r; j += 2)
                entry[out++] = uint32_t(r) | (uint32_t(j) << 8) | (uint32_t(r) << 16) | (uint32_t(j + 1) << 24);
            if (j < r) { sr[ns] = r; sj[ns] = j; ++ns; }
        }
        for (int t = 0; t < 8; ++t) {
            int r = 24 + t, cnt = 3 * (t + 1), j = 0;
            for (; j + 1 < cnt; j += 2)
                entry[out++] = uint32_t(r) | (uint32_t(j) << 8) | (uint32_t(r) << 16) | (uint32_t(j + 1) << 24);
            if (j < cnt) { sr[ns] = r; sj[ns] = j; ++ns; }
        }
        for (int k = 0; k < ns; k += 2)
            entry[out++] = uint32_t(sr[k]) | (uint32_t(sj[k]) << 8) |
                           (uint32_t(sr[k + 1]) << 16) | (uint32_t(sj[k + 1]) << 24);
    }
};
__device__ constexpr gdp_pair_table GDP_PAIR_TABLE{};

// For incoming state S, the step innovations are D = U - W S.
// Solve the unit-lower system directly for [W | U] in 19.3 KB LDS (3 WG/CU, 0 scratch),
// with 192 threads matching the 128 K + 64 V columns, 1x2 shared-row dots, in-register
// triangular solve with float4 lower reads, and direct coalesced f.wq/f.u stores.
template<int B>
__global__ void __launch_bounds__(192, 3)
gdp_prepare(const gdp_input (* __restrict__ in)[HEADS], int n, wy_tile<B> (* __restrict__ tiles)[HEADS]) {
    constexpr int L = R * B;
    static_assert(B == 8 && order::wy_chains == 2);
    __shared__ struct {
        float xk[L + B][STATE + 4];
        alignas(16) float lower[L][L];
        float a[B], beta[L];
    } sm;

    const int h = blockIdx.x, t0 = blockIdx.y * B, tid = threadIdx.x;
    const int len = min(B, n - t0), steps = R * len;
    auto & f = tiles[blockIdx.y][h];

    const float av = (tid < len) ? in[t0 + tid][h].decay : 0.f;
    const float bv = (tid < steps) ? in[t0 + tid / R][h].beta[tid % R] : 0.f;
    if (tid < len) sm.a[tid] = av;
    if (tid < steps) sm.beta[tid] = bv;
    #pragma unroll
    for (int it = 0; it < 3; ++it) (&sm.lower[0][0])[tid + it * 192] = 0.f;

    if (len == B) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 192;
            const int j = i >> 5, d4 = (i & 31) << 2;
            *(float4 *)&sm.xk[j][d4] = *(const float4 *)&in[t0 + j / R][h].x[j % R][d4];
        }
        for (int i = tid; i < 256; i += 192) {
            const int t = i >> 5, d4 = (i & 31) << 2;
            *(float4 *)&sm.xk[L + t][d4] = *(const float4 *)&in[t0 + t][h].x[R][d4];
        }
    } else {
        for (int i = tid; i < steps * (STATE / 4); i += 192) {
            const int j = i >> 5, d4 = (i & 31) << 2;
            *(float4 *)&sm.xk[j][d4] = *(const float4 *)&in[t0 + j / R][h].x[j % R][d4];
        }
        for (int i = tid; i < len * (STATE / 4); i += 192) {
            const int t = i >> 5, d4 = (i & 31) << 2;
            *(float4 *)&sm.xk[L + t][d4] = *(const float4 *)&in[t0 + t][h].x[R][d4];
        }
    }
    __syncthreads();

    if (tid < len) {
        float pr = 1.f;
        for (int j = 0; j <= tid; ++j) pr *= sm.a[j];
        f.prefix[tid] = pr;
    }
    if (tid < STATE) {
        *(float4 *)&f.wq[tid][L + 0] = make_float4(0 < len ? sm.xk[L+0][tid] : 0.f, 1 < len ? sm.xk[L+1][tid] : 0.f,
                                                   2 < len ? sm.xk[L+2][tid] : 0.f, 3 < len ? sm.xk[L+3][tid] : 0.f);
        *(float4 *)&f.wq[tid][L + 4] = make_float4(4 < len ? sm.xk[L+4][tid] : 0.f, 5 < len ? sm.xk[L+5][tid] : 0.f,
                                                   6 < len ? sm.xk[L+6][tid] : 0.f, 7 < len ? sm.xk[L+7][tid] : 0.f);
    }

    auto prod_range = [&](int lo, int hi) {
        float pr = 1.f;
        for (int k = lo; k <= hi; ++k) pr *= sm.a[k];
        return pr;
    };

    if (len == B) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 192;
            const int j = i >> 5, d4 = (i & 31) << 2;
            const float pr = prod_range(j / R + 1, B - 1);
            const float4 xv = *(const float4 *)&sm.xk[j][d4];
            *(float4 *)&f.kt[j][d4] = make_float4(xv.x * pr, xv.y * pr, xv.z * pr, xv.w * pr);
        }
    } else {
        for (int i = tid; i < steps * (STATE / 4); i += 192) {
            const int j = i >> 5, d4 = (i & 31) << 2;
            const float pr = prod_range(j / R + 1, len - 1);
            const float4 xv = *(const float4 *)&sm.xk[j][d4];
            *(float4 *)&f.kt[j][d4] = make_float4(xv.x * pr, xv.y * pr, xv.z * pr, xv.w * pr);
        }
    }

    const uint32_t code = GDP_PAIR_TABLE.entry[tid];
    const int r0 = code & 0xff, j0 = (code >> 8) & 0xff;
    const int r1 = (code >> 16) & 0xff, j1 = (code >> 24) & 0xff;
    if (tid < 184) {
        const bool q0 = r0 >= L;
        const int t0_ = q0 ? (r0 - L) : (r0 / R);
        if (t0_ < len) {
            const float * v = sm.xk[r0];
            const float * xa = sm.xk[j0];
            const float * xb = sm.xk[j1];
            float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
            #pragma unroll 4
            for (int d = 0; d < STATE; d += 4) {
                const float4 vv = *(const float4 *)(v + d);
                const float4 x0 = *(const float4 *)(xa + d);
                const float4 x1 = *(const float4 *)(xb + d);
                a0 = fmaf(vv.x, x0.x, a0); a1 = fmaf(vv.y, x0.y, a1);
                a0 = fmaf(vv.z, x0.z, a0); a1 = fmaf(vv.w, x0.w, a1);
                b0 = fmaf(vv.x, x1.x, b0); b1 = fmaf(vv.y, x1.y, b1);
                b0 = fmaf(vv.z, x1.z, b0); b1 = fmaf(vv.w, x1.w, b1);
            }
            const float g0 = (a0 + a1) * prod_range(j0 / R + 1, t0_);
            const float g1 = (b0 + b1) * prod_range(j1 / R + 1, t0_);
            if (q0) { f.qk[j0][t0_] = g0; f.qk[j1][t0_] = g1; }
            else {
                const float nb = -sm.beta[r0];
                sm.lower[r0][j0] = nb * g0;
                sm.lower[r0][j1] = nb * g1;
            }
        }
    } else {
        auto do_one = [&](int r, int j) {
            const bool q = r >= L;
            const int t = q ? (r - L) : (r / R);
            if (t >= len) return;
            const float * v = sm.xk[r];
            const float * xj = sm.xk[j];
            float d0 = 0.f, d1 = 0.f;
            #pragma unroll 4
            for (int d = 0; d < STATE; d += 4) {
                const float4 vv = *(const float4 *)(v + d);
                const float4 xx = *(const float4 *)(xj + d);
                d0 = fmaf(vv.x, xx.x, d0); d1 = fmaf(vv.y, xx.y, d1);
                d0 = fmaf(vv.z, xx.z, d0); d1 = fmaf(vv.w, xx.w, d1);
            }
            const float g = (d0 + d1) * prod_range(j / R + 1, t);
            if (q) f.qk[j][t] = g;
            else sm.lower[r][j] = -sm.beta[r] * g;
        };
        do_one(r0, j0);
        do_one(r1, j1);
    }

    float z[L];
    if (tid < STATE) {
        float pr = 1.f;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            pr = (t < len) ? (pr * sm.a[t]) : 0.f;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int i = t * R + r;
                z[i] = (t < len) ? ((sm.beta[i] * pr) * sm.xk[i][tid]) : 0.f;
            }
        }
    }
    __syncthreads();

    if (len == B) {
        const int i0 = tid, i1 = tid + 192;
        const float4 pv0 = *(const float4 *)&in[t0 + (i0 >> 4) / R][h].v[(i0 >> 4) % R][(i0 & 15) << 2];
        const float4 pv1 = *(const float4 *)&in[t0 + (i1 >> 4) / R][h].v[(i1 >> 4) % R][(i1 & 15) << 2];
        *(float4 *)&sm.xk[i0 >> 4][(i0 & 15) << 2] = pv0;
        *(float4 *)&sm.xk[i1 >> 4][(i1 & 15) << 2] = pv1;
    } else {
        for (int i = tid; i < steps * (V / 4); i += 192) {
            const int j = i >> 4, d4 = (i & 15) << 2;
            *(float4 *)&sm.xk[j][d4] = *(const float4 *)&in[t0 + j / R][h].v[j % R][d4];
        }
    }
    __syncthreads();

    if (tid >= STATE) {
        const int vc = tid - STATE;
        #pragma unroll
        for (int i = 0; i < L; ++i)
            z[i] = (i < steps) ? (sm.beta[i] * sm.xk[i][vc]) : 0.f;
    }

    #pragma unroll
    for (int i = 1; i < L; ++i) {
        if (len == B || i < steps) {
            float acc = z[i];
            #pragma unroll
            for (int j = 0; j < (i & ~3); j += 4) {
                const float4 lw = *(const float4 *)&sm.lower[i][j];
                acc = fmaf(lw.x, z[j + 0], acc);
                acc = fmaf(lw.y, z[j + 1], acc);
                acc = fmaf(lw.z, z[j + 2], acc);
                acc = fmaf(lw.w, z[j + 3], acc);
            }
            #pragma unroll
            for (int j = (i & ~3); j < i; ++j)
                acc = fmaf(sm.lower[i][j], z[j], acc);
            z[i] = acc;
        }
    }

    if (tid < STATE) {
        #pragma unroll
        for (int c = 0; c < L; c += 4)
            *(float4 *)&f.wq[tid][c] = make_float4(z[c], z[c+1], z[c+2], z[c+3]);
    } else {
        const int vc = tid - STATE;
        #pragma unroll
        for (int c = 0; c < L; c += 4) {
            if (len == B || c + 3 < steps) {
                *(float4 *)&f.u[vc][c] = make_float4(z[c], z[c+1], z[c+2], z[c+3]);
            } else {
                if (c + 0 < steps) f.u[vc][c + 0] = z[c + 0];
                if (c + 1 < steps) f.u[vc][c + 1] = z[c + 1];
                if (c + 2 < steps) f.u[vc][c + 2] = z[c + 2];
            }
        }
    }
}

// One value for lambdas that need a constant expression.
template<int N> struct gdp_int { static constexpr int value = N; };
template<int N, class F> __device__ __forceinline__ void gdp_each(F && f) {
    if constexpr (N > 0) { gdp_each<N-1>(f); f(gdp_int<N-1>{}); }
}
// Within 32 lanes: lane i receives lane (i & And) | Or.
template<int And, int Or> __device__ __forceinline__ float gdp_cast(float x) {
    return __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), Or << 5 | And));
}
// y[c][x] = fma(q[c] of lane k in this group of 4, m[x][k], y[c][x]) for k = 0..3 in order. LLVM does
// not fold the DPP move into v_fmac_f32. s_nop covers a VALU write of q just before (two wait states).
#define GDP_DPP(y, q, m, k) "v_fmac_f32_dpp %" #y ", %" #q ", %" #m " quad_perm:[" #k "," #k "," #k "," #k "] row_mask:0xf bank_mask:0xf\n"
template<int W> __device__ __forceinline__ void gdp_fma4(float (& y)[W], const float (& q)[W], const float (& m)[4]) {
    #pragma unroll
    for (int c = 0; c < W; c += 2)
        asm("s_nop 1\n"
            GDP_DPP(0, 2, 4, 0) GDP_DPP(1, 3, 4, 0) GDP_DPP(0, 2, 5, 1) GDP_DPP(1, 3, 5, 1)
            GDP_DPP(0, 2, 6, 2) GDP_DPP(1, 3, 6, 2) GDP_DPP(0, 2, 7, 3) GDP_DPP(1, 3, 7, 3)
            : "+v"(y[c]), "+v"(y[c+1]) : "v"(q[c]), "v"(q[c+1]), "v"(m[0]), "v"(m[1]), "v"(m[2]), "v"(m[3]));
}
template<int W> __device__ __forceinline__ void gdp_fma4x2(float (& y)[W][2], const float (& q)[W], const float (& m)[2][4]) {
    #pragma unroll
    for (int c = 0; c < W; c += 2)
        asm("s_nop 1\n"
            GDP_DPP(0, 4, 6, 0) GDP_DPP(1, 4, 10, 0) GDP_DPP(2, 5, 6, 0) GDP_DPP(3, 5, 10, 0)
            GDP_DPP(0, 4, 7, 1) GDP_DPP(1, 4, 11, 1) GDP_DPP(2, 5, 7, 1) GDP_DPP(3, 5, 11, 1)
            GDP_DPP(0, 4, 8, 2) GDP_DPP(1, 4, 12, 2) GDP_DPP(2, 5, 8, 2) GDP_DPP(3, 5, 12, 2)
            GDP_DPP(0, 4, 9, 3) GDP_DPP(1, 4, 13, 3) GDP_DPP(2, 5, 9, 3) GDP_DPP(3, 5, 13, 3)
            : "+v"(y[c][0]), "+v"(y[c][1]), "+v"(y[c+1][0]), "+v"(y[c+1][1]) : "v"(q[c]), "v"(q[c+1]),
              "v"(m[0][0]), "v"(m[0][1]), "v"(m[0][2]), "v"(m[0][3]), "v"(m[1][0]), "v"(m[1][1]), "v"(m[1][2]), "v"(m[1][3]));
}
#undef GDP_DPP

// 16 value columns per group, W = 2 per wave. A wave keeps its columns' state and
// innovations in registers and shares them with swizzle and DPP, so LDS holds
// only the two matrices, and a WY block needs two barriers.
// Lane = 32p+i. State: dimensions 2i+p and 64+2i+p. Dots: chain p of step i
// (i < 24) or of output token i-24. Both chains are added across the halves.
template<int B>
__global__ void __launch_bounds__(512, 2)
gdp_scan(const wy_tile<B> (* __restrict__ tiles)[HEADS], int n, int skip, bool flush,
         float * __restrict__ state, activations * __restrict__ rows,
         float * final, int group, float * checkpoint) {
    constexpr int L = R * B, T = 4 * B, W = 2, NT = 512, NW = STATE * T / 4 / NT, NK = (L * STATE / 4 + NT-1) / NT;
    static_assert(B == 8 && order::wy_chains == 2 && STATE == 128);
    __shared__ alignas(16) float wq[STATE][T];
    __shared__ alignas(16) float kt[L][2][2][32]; // step, dimension/64, parity, dimension%64/2
    __shared__ float qk[L][B];

    const int tid = threadIdx.x, lane = tid & 63, i = lane & 31, p = lane >> 5, tok = i - L;
    const int h = blockIdx.y, v = blockIdx.x * 16 + (tid >> 6) * W;
    float z[W][2];
    #pragma unroll
    for (int c = 0; c < W; ++c)
        #pragma unroll
        for (int x = 0; x < 2; ++x) z[c][x] = state[(h * V + v + c) * STATE + 64 * x + 2 * i + p];
    auto store = [&](float * dst) {
        #pragma unroll
        for (int c = 0; c < W; ++c)
            #pragma unroll
            for (int x = 0; x < 2; ++x) dst[(h * V + v + c) * STATE + 64 * x + 2 * i + p] = z[c][x];
    };

    gdp_v4f pw[NW], pk[NK];
    float pu[W], pq, pp;
    auto load = [&](int b) {
        const auto & f = tiles[b][h];
        #pragma unroll
        for (int k = 0; k < NW; ++k) pw[k] = ((const gdp_v4f *)f.wq)[tid + k * NT];
        #pragma unroll
        for (int k = 0; k < NK; ++k)
            if (tid + k * NT < L * STATE / 4) pk[k] = ((const gdp_v4f *)f.kt)[tid + k * NT];
        #pragma unroll
        for (int c = 0; c < W; ++c) pu[c] = f.u[v + c][i < L ? i : 0];
        if (tid < L * B) pq = f.qk[0][tid];
        pp = f.prefix[tid & 7];
    };

    const int blocks = (n + B - 1) / B;
    if (blocks) load(0);
    auto step = [&](int b, int len, auto whole) {
        constexpr bool Whole = decltype(whole)::value;
        if (b == group) store(checkpoint);
        if (final && b == blocks - 1) store(state); // live P-1
        #pragma unroll
        for (int k = 0; k < NW; ++k) ((gdp_v4f *)wq)[tid + k * NT] = pw[k];
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            const int at = tid + k * NT, x = at >> 4 & 1, j = at >> 5;
            if (at >= L * STATE / 4) continue;
            *(gdp_v2f *)&kt[j][x][0][2 * (at & 15)] = gdp_v2f{pk[k].x, pk[k].z};
            *(gdp_v2f *)&kt[j][x][1][2 * (at & 15)] = gdp_v2f{pk[k].y, pk[k].w};
        }
        if (tid < L * B) qk[0][tid] = pq;
        float delta[W], dot[W] = {};
        #pragma unroll
        for (int c = 0; c < W; ++c) delta[c] = pu[c];
        const float prefix = pp;
        __syncthreads();
        if (b + 1 < blocks) load(b + 1);

        // Reads run one group of 4 ahead of their use.
        float s[17][W], w[17][4];
        auto read = [&](auto g) {
            constexpr int G = decltype(g)::value;
            if constexpr (G < 16) {
                #pragma unroll
                for (int c = 0; c < W; ++c) s[G][c] = gdp_cast<3, G % 8 * 4>(z[c][G / 8]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) w[G][k] = wq[2 * (G * 4 + k)][lane];
            }
        };
        read(gdp_int<0>{});
        gdp_each<16>([&](auto g) {
            constexpr int G = decltype(g)::value;
            read(gdp_int<G + 1>{});
            gdp_fma4<W>(dot, s[G], w[G]);
        });
        #pragma unroll
        for (int c = 0; c < W; ++c) {
            dot[c] += __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 32) * 4, __float_as_uint(dot[c])));
            delta[c] -= dot[c];
        }

        // Outputs. Each half of the wave has half of its columns.
        const int row = b * B + tok - skip;
        const bool out = tok >= 0 && (Whole || tok < len) && row >= 0;
        float y[W / 2], e[W / 2];
        #pragma unroll
        for (int c = 0; c < W / 2; ++c) {
            y[c] = prefix * (p ? dot[W / 2 + c] : dot[c]);
            e[c] = p ? delta[W / 2 + c] : delta[c];
        }
        gdp_each<B>([&](auto s) {
            constexpr int J = decltype(s)::value * R;
            float d[R][W / 2], q[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) q[r] = qk[J + r][lane & 7];
            gdp_each<R>([&](auto r) {
                constexpr int K = decltype(r)::value;
                #pragma unroll
                for (int c = 0; c < W / 2; ++c) d[K][c] = gdp_cast<0, J + K>(e[c]);
            });
            if (out && J <= tok * R) {
                #pragma unroll
                for (int r = 0; r < R; ++r)
                    #pragma unroll
                    for (int c = 0; c < W / 2; ++c) y[c] = fmaf(q[r], d[r][c], y[c]);
            }
        });
        if (out) {
            #pragma unroll
            for (int c = 0; c < W / 2; ++c)
                rows[row].output[h * V + v + p * (W / 2) + c] = y[c] * (1.f / sqrtf(float(STATE)));
        }

        if (Whole || flush) {
            const float scale = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(prefix), Whole ? B - 1 : len - 1));
            #pragma unroll
            for (int c = 0; c < W; ++c) { z[c][0] *= scale; z[c][1] *= scale; }
            if (!Whole) {
                gdp_each<L>([&](auto j) {
                    constexpr int J = decltype(j)::value;
                    #pragma unroll
                    for (int c = 0; c < W; ++c) {
                        const float d = gdp_cast<0, J>(delta[c]);
                        if (J < R * len) {
                            z[c][0] = fmaf(d, kt[J][0][0][lane], z[c][0]);
                            z[c][1] = fmaf(d, kt[J][1][0][lane], z[c][1]);
                        }
                    }
                });
            } else {
                float d[L / 4 + 1][W], m[L / 4 + 1][2][4];
                auto read = [&](auto g) {
                    constexpr int G = decltype(g)::value;
                    if constexpr (G < L / 4) {
                        #pragma unroll
                        for (int c = 0; c < W; ++c) d[G][c] = gdp_cast<3, G * 4>(delta[c]);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k)
                            #pragma unroll
                            for (int x = 0; x < 2; ++x) m[G][x][k] = kt[G * 4 + k][x][0][lane];
                    }
                };
                read(gdp_int<0>{});
                gdp_each<L / 4>([&](auto g) {
                    constexpr int G = decltype(g)::value;
                    read(gdp_int<G + 1>{});
                    gdp_fma4x2<W>(z, d[G], m[G]);
                });
            }
        }
        __syncthreads();
    };
    #pragma unroll 1
    for (int b = 0; b < n / B; ++b) step(b, B, gdp_int<1>{});
    if (n % B) step(n / B, n % B, gdp_int<0>{});
    store(final ? final : state);
}

inline void fast_gdp(engine_card & k, const ref_layer & l, const hparams & hp, int m, int skip, bool last,
                     bool stage = false, int mid = -1,
                     int pack_mp = 0, int8_t * pack_q = nullptr, float * pack_s = nullptr) {
    const int n = m + skip;
    const int slot = int(l.pending - k.tails);
    if (m) {
        gdp_conv<<<dim3((1+2*R)*HEADS, (m+15)/16), 256>>>(k.rows, l.history, l.conv, k.gdp_rows+skip, m);
        gdp_history<<<(CHANNELS+255)/256, 256>>>(k.rows, m, l.history, stage ? k.final_history[slot] : nullptr,
                                                mid, mid >= 0 ? k.mid_history[slot] : nullptr);
        gdp_controls<<<(m*HEADS+255)/256, 256>>>(k.rows, m, l.dt, l.a, hp.ssm_decay_min, k.gdp_rows+skip);
    }
    if (!n) return;
    gdp_prepare<WY><<<dim3(HEADS, (n+WY-1)/WY), 192>>>(k.gdp_rows, n, k.wy);
    gdp_scan<WY><<<dim3(V/16, HEADS), 512>>>(
        k.wy, n, skip, last, l.state, k.rows, stage ? k.final_state[slot] : nullptr,
        mid >= 0 ? (skip+mid)/WY : -1, mid >= 0 ? k.mid_state[slot] : nullptr);
    if (m) {
        if (pack_q) gdp_finish<true><<<dim3(HEADS, (pack_mp+15)/16), 256>>>(k.rows, l.norm, hp.rms_eps, m, pack_mp, pack_q, pack_s);
        else        gdp_finish<false><<<dim3(HEADS, (m+15)/16), 256>>>(k.rows, l.norm, hp.rms_eps, m);
    }
}

// Preserve only the scan output across replay. The reference has its
// own state/history and consumes the same unmodified projections.
__global__ void gdp_copy_outputs(activations * rows, bool restore) {
    const int i = blockIdx.x*V + threadIdx.x;
    auto & row = rows[blockIdx.y];
    if (restore) row.output[i] = row.saved_gdp[i];
    else row.saved_gdp[i] = row.output[i];
}

__global__ void gdp_compare(activations * rows, int m, const float * state, const float * history,
                            const float * reference, int * error) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= m*VO + NS + NH) return;
    const float x = i < m*VO ? rows[i/VO].saved_gdp[i%VO] : i < m*VO+NS ? state[i-m*VO] : history[i-m*VO-NS];
    const float y = i < m*VO ? rows[i/VO].output[i%VO] : reference[i-m*VO];
    if (__float_as_uint(x) != __float_as_uint(y)) atomicMin(error, i);
}

inline ref_layer gdp_snapshot(engine_card & k, ref_layer l) {
    ref_check(hipMemcpyAsync(k.gdp_snapshot, l.state, NS*sizeof(float), hipMemcpyDeviceToDevice), "snapshot state");
    ref_check(hipMemcpyAsync(k.gdp_snapshot+NS, l.history, NH*sizeof(float), hipMemcpyDeviceToDevice), "snapshot history");
    l.state = k.gdp_snapshot;
    l.history = k.gdp_snapshot+NS;
    return l;
}
