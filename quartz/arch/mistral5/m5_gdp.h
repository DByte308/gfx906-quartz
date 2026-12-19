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

// For incoming state S, the step innovations are D = U - W S.
// Solve the unit-lower system directly for [W | U] in 21.8 KB union LDS (3 WG/CU, 0 scratch),
// with batched float4 K/Q/V loads, zero-divergence valid-pair dots, and coalesced float4 f.u/f.wq writes.
template<int B>
__global__ void __launch_bounds__(256, 3)
gdp_prepare(const gdp_input (* __restrict__ in)[HEADS], int n, wy_tile<B> (* __restrict__ tiles)[HEADS]) {
    constexpr int L = R * B;
    static_assert(B == 8 && order::wy_chains == 2);
    __shared__ struct {
        float xk[L][STATE + 4];
        union {
            struct {
                float q[B][STATE + 4];
                uint16_t pair_idx[384];
            } p1;
            float xv[L][V + 4];
        } u;
        float lower[L][L + 1];
        float a[B], beta[L], p[B], suf[B];
    } sm;

    const int h = blockIdx.x, t0 = blockIdx.y * B, tid = threadIdx.x;
    const int len = min(B, n - t0), steps = R * len;
    auto & f = tiles[blockIdx.y][h];

    const float av = (tid < len) ? in[t0 + tid][h].decay : 0.f;
    const float bv = (tid < steps) ? in[t0 + tid / R][h].beta[tid % R] : 0.f;

    if (len == B) {
        const int j0 = (tid +   0) >> 5, d0 = ((tid +   0) & 31) << 2;
        const int j1 = (tid + 256) >> 5, d1 = ((tid + 256) & 31) << 2;
        const int j2 = (tid + 512) >> 5, d2 = ((tid + 512) & 31) << 2;
        const float4 k0 = *(const float4 *)&in[t0 + j0 / R][h].x[j0 % R][d0];
        const float4 k1 = *(const float4 *)&in[t0 + j1 / R][h].x[j1 % R][d1];
        const float4 k2 = *(const float4 *)&in[t0 + j2 / R][h].x[j2 % R][d2];
        const float4 q0 = *(const float4 *)&in[t0 + j0][h].x[R][d0];
        *(float4 *)&sm.xk[j0][d0] = k0;
        *(float4 *)&sm.xk[j1][d1] = k1;
        *(float4 *)&sm.xk[j2][d2] = k2;
        *(float4 *)&sm.u.p1.q[j0][d0] = q0;
    } else {
        for (int i = tid; i < steps * (STATE / 4); i += 256) {
            const int j = i >> 5, d4 = (i & 31) << 2;
            *(float4 *)&sm.xk[j][d4] = *(const float4 *)&in[t0 + j / R][h].x[j % R][d4];
        }
        for (int i = tid; i < len * (STATE / 4); i += 256) {
            const int t = i >> 5, d4 = (i & 31) << 2;
            *(float4 *)&sm.u.p1.q[t][d4] = *(const float4 *)&in[t0 + t][h].x[R][d4];
        }
    }
    if (tid < len) sm.a[tid] = av;
    if (tid < steps) sm.beta[tid] = bv;

    if (tid < L) {
        const int base = (tid * (tid - 1)) >> 1;
        for (int j = 0; j < tid; ++j) sm.u.p1.pair_idx[base + j] = uint16_t((tid << 5) | j);
    } else if (tid < L + B) {
        const int t = tid - L;
        const int base = 276 + ((3 * t * (t + 1)) >> 1);
        for (int j = 0; j < (t + 1) * R; ++j) sm.u.p1.pair_idx[base + j] = uint16_t(((L + t) << 5) | j);
    }
    __syncthreads();

    if (tid < len) {
        float prod = 1.f;
        for (int j = 0; j <= tid; ++j) prod *= sm.a[j];
        f.prefix[tid] = sm.p[tid] = prod;
    } else if (tid < 2 * len) {
        const int t = tid - len;
        float prod = 1.f;
        for (int u = t + 1; u < len; ++u) prod *= sm.a[u];
        sm.suf[t] = prod;
    }
    {
        const int d = tid >> 1, c4 = L + ((tid & 1) << 2);
        float4 wv;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int t = (c4 - L) + k;
            (&wv.x)[k] = (t < len) ? sm.u.p1.q[t][d] : 0.f;
        }
        *(float4 *)&f.wq[d][c4] = wv;
    }
    __syncthreads();

    for (int i = tid; i < steps * (STATE / 4); i += 256) {
        const int j = i >> 5, d4 = (i & 31) << 2;
        const float pr = sm.suf[j / R];
        const float4 xv = *(const float4 *)&sm.xk[j][d4];
        *(float4 *)&f.kt[j][d4] = make_float4(xv.x * pr, xv.y * pr, xv.z * pr, xv.w * pr);
    }

    for (int pi = tid; pi < 384; pi += 256) {
        const uint16_t code = sm.u.p1.pair_idx[pi];
        const int r = code >> 5, j = code & 31;
        const bool query = r >= L;
        const int t = query ? (r - L) : (r / R);
        if (t >= len) continue;
        const float * v = query ? sm.u.p1.q[t] : sm.xk[r];
        const float * xj = sm.xk[j];
        float prod = 1.f;
        for (int k = j / R + 1; k <= t; ++k) prod *= sm.a[k];
        float d0 = 0.f, d1 = 0.f;
        #pragma unroll 1
        for (int d = 0; d < STATE; d += 4) {
            const float4 vv = *(const float4 *)(v + d);
            const float4 xx = *(const float4 *)(xj + d);
            d0 = fmaf(vv.x, xx.x, d0);
            d1 = fmaf(vv.y, xx.y, d1);
            d0 = fmaf(vv.z, xx.z, d0);
            d1 = fmaf(vv.w, xx.w, d1);
        }
        const float g = (d0 + d1) * prod;
        if (query) f.qk[j][t] = g;
        else sm.lower[r][j] = -sm.beta[r] * g;
    }
    __syncthreads();

    if (len == B) {
        const int j0 = tid >> 4, d0 = (tid & 15) << 2;
        const float4 v0 = *(const float4 *)&in[t0 + j0 / R][h].v[j0 % R][d0];
        const int idx1 = (tid < 128) ? (tid + 256) : tid;
        const int j1 = idx1 >> 4, d1 = (idx1 & 15) << 2;
        const float4 v1 = *(const float4 *)&in[t0 + j1 / R][h].v[j1 % R][d1];
        *(float4 *)&sm.u.xv[j0][d0] = v0;
        if (tid < 128) *(float4 *)&sm.u.xv[j1][d1] = v1;
    } else {
        for (int i = tid; i < steps * (V / 4); i += 256) {
            const int j = i >> 4, d4 = (i & 15) << 2;
            *(float4 *)&sm.u.xv[j][d4] = *(const float4 *)&in[t0 + j / R][h].v[j % R][d4];
        }
    }
    __syncthreads();

    if (tid < STATE) {
        for (int i = 0; i < steps; ++i) {
            float z = (sm.beta[i] * sm.p[i / R]) * sm.xk[i][tid];
            #pragma unroll 4
            for (int j = 0; j < i; ++j) z = fmaf(sm.lower[i][j], sm.xk[j][tid], z);
            sm.xk[i][tid] = z;
        }
    } else if (tid < STATE + V) {
        const int vc = tid - STATE;
        for (int i = 0; i < steps; ++i) {
            float z = sm.beta[i] * sm.u.xv[i][vc];
            #pragma unroll 4
            for (int j = 0; j < i; ++j) z = fmaf(sm.lower[i][j], sm.u.xv[j][vc], z);
            sm.u.xv[i][vc] = z;
        }
    }
    __syncthreads();

    for (int i = tid; i < V * (L / 4); i += 256) {
        const int vc = i / 6, s4 = (i % 6) << 2;
        if (s4 + 3 < steps) {
            *(float4 *)&f.u[vc][s4] = make_float4(sm.u.xv[s4+0][vc], sm.u.xv[s4+1][vc],
                                                  sm.u.xv[s4+2][vc], sm.u.xv[s4+3][vc]);
        } else {
            for (int k = 0; k < 4 && s4 + k < steps; ++k) f.u[vc][s4 + k] = sm.u.xv[s4 + k][vc];
        }
    }
    for (int i = tid; i < STATE * (L / 4); i += 256) {
        const int d = i / 6, c4 = (i % 6) << 2;
        float4 wv;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = c4 + k;
            (&wv.x)[k] = (col < steps) ? sm.xk[col][d] : 0.f;
        }
        *(float4 *)&f.wq[d][c4] = wv;
    }
}

// Keep 16 value columns per 512-thread WG (32 threads/col: 16 lane-pairs x 2 parities).
// Exact even/odd chain parity split combined via __shfl_xor(16), float2 ds_read2_b64 on wq,
// float4 ds_read_b128 on kt & delta, parallel p=0/1 output y, and zero-scratch HBM prefetch
// overlapping f.kt[b] behind wq*s and f.wq[b+1] behind kt*delta (72 VGPR, 26.9 KB LDS, 0 scratch).
template<int B, int Columns>
__global__ void __attribute__((amdgpu_flat_work_group_size(Columns * 32, Columns * 32)))
__attribute__((amdgpu_waves_per_eu(1, 2)))
gdp_scan(const wy_tile<B> (* __restrict__ tiles)[HEADS], int n, int skip, bool flush,
         float * __restrict__ state, activations * __restrict__ rows,
         float * final, int group, float * checkpoint) {
    constexpr int L = R * B, T = 4 * B, NT = Columns * 32;
    static_assert(B == 8 && Columns == 16 && order::wy_chains == 2);
    __shared__ union alignas(16) {
        float wq[STATE][T];
        float kt[L][STATE];
    } data;
    __shared__ union alignas(16) {
        float s[Columns][2][68];
        float qk[B][L + 4];
    } aux;
    __shared__ alignas(16) float delta[Columns][28];
    __shared__ float s_pref[B];

    const int tid = threadIdx.x;
    const int t32 = tid & 31, l = tid & 15, p = t32 >> 4, c = tid >> 5;
    const int h = blockIdx.y, v = blockIdx.x * Columns + c;
    const int d0 = t32 * 4;
    float z0 = state[(h * STATE + d0 + 0) * V + v];
    float z1 = state[(h * STATE + d0 + 1) * V + v];
    float z2 = state[(h * STATE + d0 + 2) * V + v];
    float z3 = state[(h * STATE + d0 + 3) * V + v];

    const int full_blocks = n / B, total_blocks = (n + B - 1) / B;
    // Both loops enter with the four FP32 state elements this lane
    // owns. Save them before applying any innovations, including when
    // the message and the prediction fall in the same WY group.
    auto store = [&](float * dst) {
        const int base = (h * STATE + d0) * V + v;
        dst[base] = z0; dst[base + V] = z1;
        dst[base + 2 * V] = z2; dst[base + 3 * V] = z3;
    };
    auto snapshot = [&](int b) {
        if (b == group) store(checkpoint);
        if (final && b == total_blocks - 1) store(state); // live P-1
    };
    if (full_blocks > 0) {
        const int u_idx = (p == 0 && l < 12) ? (2 * l) : 0;
        const int qi = tid - 256;
        const int qr = (qi >= 0 && qi < L * B) ? (qi >> 3) : 0;
        const int qt = (qi >= 0 && qi < L * B) ? (qi & 7) : 0;
        const bool qk_store = (qi >= 0 && qi < L * B && qr < (qt + 1) * R);

        const gdp_v4f * wq0_g = (const gdp_v4f *)tiles[0][h].wq;
        gdp_v4f pw0 = wq0_g[tid];
        gdp_v4f pw1 = wq0_g[tid + 512];
        gdp_v2f pu2 = *(const gdp_v2f *)&tiles[0][h].u[v][u_idx];
        float ppr = tiles[0][h].prefix[tid & 7];

        #pragma unroll 1
        for (int b = 0; b < full_blocks; ++b) {
            snapshot(b);
            const auto & f = tiles[b][h];
            *(gdp_v2f *)&aux.s[c][0][2 * t32] = gdp_v2f{z0, z2};
            *(gdp_v2f *)&aux.s[c][1][2 * t32] = gdp_v2f{z1, z3};
            ((gdp_v4f *)data.wq)[tid]       = pw0;
            ((gdp_v4f *)data.wq)[tid + 512] = pw1;
            if (tid < B) s_pref[tid] = ppr;
            __syncthreads();

            const gdp_v4f * kt_g = (const gdp_v4f *)f.kt;
            pw0 = kt_g[tid];
            pw1 = kt_g[(tid < 256) ? (tid + 512) : tid];
            ppr = f.qk[qr][qt];

            float a0 = 0.f, a1 = 0.f;
            const float * wp = &data.wq[p][2 * l];
            const gdp_v4f * sp = (const gdp_v4f *)aux.s[c][p];
            #pragma unroll 1
            for (int kg = 0; kg < 16; ++kg) {
                const gdp_v4f sv = sp[kg];
                const gdp_v2f w0 = *(const gdp_v2f *)(wp + 0 * 64);
                const gdp_v2f w1 = *(const gdp_v2f *)(wp + 1 * 64);
                const gdp_v2f w2 = *(const gdp_v2f *)(wp + 2 * 64);
                const gdp_v2f w3 = *(const gdp_v2f *)(wp + 3 * 64);
                a0 = fmaf(w0.x, sv.x, a0); a1 = fmaf(w0.y, sv.x, a1);
                a0 = fmaf(w1.x, sv.y, a0); a1 = fmaf(w1.y, sv.y, a1);
                a0 = fmaf(w2.x, sv.z, a0); a1 = fmaf(w2.y, sv.z, a1);
                a0 = fmaf(w3.x, sv.w, a0); a1 = fmaf(w3.y, sv.w, a1);
                wp += 256;
            }
            const float o0 = __shfl_xor(a0, 16), o1 = __shfl_xor(a1, 16);
            const float dot0 = p ? (o0 + a0) : (a0 + o0);
            const float dot1 = p ? (o1 + a1) : (a1 + o1);
            if (p == 0 && l < 12) *(gdp_v2f *)&delta[c][2 * l] = gdp_v2f{pu2.x - dot0, pu2.y - dot1};
            __syncthreads();

            ((gdp_v4f *)data.kt)[tid] = pw0;
            if (tid < 256) ((gdp_v4f *)data.kt)[tid + 512] = pw1;
            if (qk_store) aux.qk[qt][qr] = ppr;
            __syncthreads();

            const int bn = (b + 1 < full_blocks) ? (b + 1) : b;
            const auto & fn = tiles[bn][h];
            const gdp_v4f * wqn = (const gdp_v4f *)fn.wq;
            pw0 = wqn[tid];
            pw1 = wqn[tid + 512];
            pu2 = *(const gdp_v2f *)&fn.u[v][u_idx];
            ppr = fn.prefix[tid & 7];

            if (l >= 12) {
                const int t = (l - 12) * 2 + p, row = b * B + t - skip;
                if (row >= 0) {
                    float y = s_pref[t] * (p ? dot1 : dot0);
                    const float * qkp = aux.qk[t], * dp = delta[c];
                    const int jend = (t + 1) * R;
                    #pragma unroll 1
                    for (int j = 0; j < jend; j += 3) {
                        y = fmaf(qkp[j + 0], dp[j + 0], y);
                        y = fmaf(qkp[j + 1], dp[j + 1], y);
                        y = fmaf(qkp[j + 2], dp[j + 2], y);
                    }
                    rows[row].output[h * V + v] = y * (1.f / sqrtf(float(STATE)));
                }
            }

            const float scale = s_pref[B - 1];
            z0 *= scale; z1 *= scale; z2 *= scale; z3 *= scale;
            const gdp_v4f * dp4 = (const gdp_v4f *)delta[c];
            #pragma unroll 1
            for (int jg = 0; jg < L / 4; ++jg) {
                const gdp_v4f dv = dp4[jg];
                const int j = jg * 4;
                const gdp_v4f kt0 = *(const gdp_v4f *)&data.kt[j + 0][d0];
                const gdp_v4f kt1 = *(const gdp_v4f *)&data.kt[j + 1][d0];
                const gdp_v4f kt2 = *(const gdp_v4f *)&data.kt[j + 2][d0];
                const gdp_v4f kt3 = *(const gdp_v4f *)&data.kt[j + 3][d0];
                z0 = fmaf(kt0.x, dv.x, z0); z1 = fmaf(kt0.y, dv.x, z1); z2 = fmaf(kt0.z, dv.x, z2); z3 = fmaf(kt0.w, dv.x, z3);
                z0 = fmaf(kt1.x, dv.y, z0); z1 = fmaf(kt1.y, dv.y, z1); z2 = fmaf(kt1.z, dv.y, z2); z3 = fmaf(kt1.w, dv.y, z3);
                z0 = fmaf(kt2.x, dv.z, z0); z1 = fmaf(kt2.y, dv.z, z1); z2 = fmaf(kt2.z, dv.z, z2); z3 = fmaf(kt2.w, dv.z, z3);
                z0 = fmaf(kt3.x, dv.w, z0); z1 = fmaf(kt3.y, dv.w, z1); z2 = fmaf(kt3.z, dv.w, z2); z3 = fmaf(kt3.w, dv.w, z3);
            }
            __syncthreads();
        }
    }
    if (full_blocks < total_blocks) {
        const int b = full_blocks;
        snapshot(b);
        const auto & f = tiles[b][h];
        const int len = n - b * B, steps = R * len;
        for (int i = tid; i < STATE * B; i += NT) ((gdp_v4f *)data.wq)[i] = ((const gdp_v4f *)f.wq)[i];
        const float u0 = (p == 0 && 2*l+0 < steps) ? f.u[v][2*l+0] : 0.f;
        const float u1 = (p == 0 && 2*l+1 < steps) ? f.u[v][2*l+1] : 0.f;
        if (tid < len) s_pref[tid] = f.prefix[tid];
        *(gdp_v2f *)&aux.s[c][0][2 * t32] = gdp_v2f{z0, z2};
        *(gdp_v2f *)&aux.s[c][1][2 * t32] = gdp_v2f{z1, z3};
        __syncthreads();
        float a0 = 0.f, a1 = 0.f;
        const float * wp = &data.wq[p][2 * l];
        const gdp_v4f * sp = (const gdp_v4f *)aux.s[c][p];
        for (int kg = 0; kg < 16; ++kg) {
            const gdp_v4f sv = sp[kg];
            const gdp_v2f w0 = *(const gdp_v2f *)(wp + 0*64), w1 = *(const gdp_v2f *)(wp + 1*64);
            const gdp_v2f w2 = *(const gdp_v2f *)(wp + 2*64), w3 = *(const gdp_v2f *)(wp + 3*64);
            a0 = fmaf(w0.x, sv.x, a0); a1 = fmaf(w0.y, sv.x, a1);
            a0 = fmaf(w1.x, sv.y, a0); a1 = fmaf(w1.y, sv.y, a1);
            a0 = fmaf(w2.x, sv.z, a0); a1 = fmaf(w2.y, sv.z, a1);
            a0 = fmaf(w3.x, sv.w, a0); a1 = fmaf(w3.y, sv.w, a1);
            wp += 256;
        }
        const float o0 = __shfl_xor(a0, 16), o1 = __shfl_xor(a1, 16);
        const float dot0 = p ? (o0 + a0) : (a0 + o0), dot1 = p ? (o1 + a1) : (a1 + o1);
        if (p == 0 && 2*l+0 < steps) delta[c][2*l+0] = u0 - dot0;
        if (p == 0 && 2*l+1 < steps) delta[c][2*l+1] = u1 - dot1;
        __syncthreads();
        const int kt_cnt = steps * (STATE / 4);
        for (int i = tid; i < kt_cnt; i += NT) ((gdp_v4f *)data.kt)[i] = ((const gdp_v4f *)f.kt)[i];
        for (int i = tid; i < steps * B; i += NT) {
            const int qr = i >> 3, qt = i & 7;
            if (qt < len && qr < (qt + 1) * R) aux.qk[qt][qr] = f.qk[qr][qt];
        }
        __syncthreads();
        if (l >= 12) {
            const int t = (l - 12) * 2 + p;
            if (t < len) {
                const int row = b * B + t - skip;
                if (row >= 0) {
                    float y = s_pref[t] * (p ? dot1 : dot0);
                    for (int j = 0; j < (t + 1) * R; ++j) y = fmaf(aux.qk[t][j], delta[c][j], y);
                    rows[row].output[h * V + v] = y * (1.f / sqrtf(float(STATE)));
                }
            }
        }
        if (flush) {
            const float scale = s_pref[len - 1];
            z0 *= scale; z1 *= scale; z2 *= scale; z3 *= scale;
            for (int j = 0; j < steps; ++j) {
                const float dv = delta[c][j];
                const gdp_v4f kv = *(const gdp_v4f *)&data.kt[j][d0];
                z0 = fmaf(kv.x, dv, z0); z1 = fmaf(kv.y, dv, z1);
                z2 = fmaf(kv.z, dv, z2); z3 = fmaf(kv.w, dv, z3);
            }
        }
    }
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
    gdp_prepare<WY><<<dim3(HEADS, (n+WY-1)/WY), 256>>>(k.gdp_rows, n, k.wy);
    constexpr int columns = 16, lanes = 4*WY;
    gdp_scan<WY, columns><<<dim3(V/columns, HEADS), lanes*columns>>>(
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
