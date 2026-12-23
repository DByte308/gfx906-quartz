// FP32 compact WY scan for GDP prefill. Included in namespace m5 after R1.
// Each local head has 128 key channels, 64 independent value columns and
// three ordered Householder steps per token. No buffer here is peer-read.
#pragma once
static_assert(order::gdp_prefill == order::kind::wy_f32);
static_assert(STATE == 128 && V == 64 && R == 3 && CONV == 4);

// Bit-exact fast SiLU (v / (1 + ref_vec_exp(-v))): 4-instruction rcp+FMA div on
// [-86, 18) \ {0}, identity for v >= 18 or v == 0; verified 0-diff over all 2^32 floats.
__device__ __forceinline__ float gdp_silu(float v) {
    if (v >= -86.f) {
        if (v >= 18.f || v == 0.f) return v;
        const float x = -v;
        const float z = fmaf(x, 0x1.715476p+0f, 0x1.8p23f);
        const float n = z - 0x1.8p23f;
        const float b = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, x));
        const float u = b * b;
        const float high = fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
        const float low = fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
        const float j = fmaf(fmaf(high, u, low), u, 0x1.ffffecp-1f * b);
        const float k = __uint_as_float((__float_as_uint(z) << 23) + 0x3f800000u);
        const float d = 1.f + fmaf(j, k, k);
        const float i = __builtin_amdgcn_rcpf(d);
        const float q = v * i;
        return fmaf(fmaf(-d, q, v), i, q);
    }
    return v / (1.f + ref_vec_exp(-v));
}

using gdp_v4f = float __attribute__((ext_vector_type(4)));
using gdp_v2f = float __attribute__((ext_vector_type(2)));

// All rows read the old history. A separate launch advances it once after
// the last convolution reader. Batched BT=16 tokens per 256-thread WG with
// bank-conflict-free union LDS (12.2 KB, 5 WG/CU, 0 scratch) and exact FP64 c=0..127 RMS sum.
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
        float qkv[BT + CONV - 1][STATE + 4];
        float sq[BT][STATE + 4];
    } sm;
    __shared__ float s_w[CONV][STATE + 4];
    __shared__ float s_scale[BT];

    if (tid < dim) {
        const float4 w4 = *(const float4 *)(weight + (offset + tid) * CONV);
        s_w[0][tid] = w4.x; s_w[1][tid] = w4.y; s_w[2][tid] = w4.z; s_w[3][tid] = w4.w;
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
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int l = 0; l < CONV; ++l) {
                const float4 q = *(const float4 *)&sm.qkv[lt + l][c4_0];
                const float4 w = *(const float4 *)&s_w[l][c4_0];
                a.x += q.x * w.x; a.y += q.y * w.y; a.z += q.z * w.z; a.w += q.w * w.w;
            }
            *(float4 *)&out[t0 + lt][h].v[r - R - 1][c4_0] = make_float4(
                gdp_silu(a.x), gdp_silu(a.y), gdp_silu(a.z), gdp_silu(a.w));
        }
        return;
    }

    float4 z0, z1;
    if (lt < len) {
        auto comp4 = [&](int c4, float4 & zv) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int l = 0; l < CONV; ++l) {
                const float4 q = *(const float4 *)&sm.qkv[lt + l][c4];
                const float4 w = *(const float4 *)&s_w[l][c4];
                a.x += q.x * w.x; a.y += q.y * w.y; a.z += q.z * w.z; a.w += q.w * w.w;
            }
            zv = make_float4(gdp_silu(a.x), gdp_silu(a.y), gdp_silu(a.z), gdp_silu(a.w));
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

// Pair all 384 ordered dots without swapping FMA operands. Waves 0 and 1
// share the first vector of each pair. Wave 2 shares the second vector.
// Odd rows contribute 16 singles at column 0, giving 8 pairs. Transpose
// 28 blocks of 2x2 dots to fill the remaining 56 pairs of wave 2.
struct gdp_pair_table {
    uint32_t entry[192];
    constexpr gdp_pair_table() : entry{} {
        auto pair = [](int a, int b, int c, int d) {
            return uint32_t(a | (b << 8) | (c << 16) | (d << 24));
        };
        int row = 0, col = 128, blocks = 0, odd = 0, pending[24] = {};
        for (int r = 1; r < 32; ++r) {
            const int n = r < 24 ? r : 3 * (r - 23);
            if (n & 1) {
                if (odd) { entry[col++] = pair(odd, 0, r, 0); odd = 0; }
                else odd = r;
            }
            for (int j = n & 1; j < n; j += 2) {
                if (blocks == 28) entry[row++] = pair(r, j, r, j+1);
                else if (!pending[j]) pending[j] = r;
                else {
                    entry[col++] = pair(pending[j], j, r, j);
                    entry[col++] = pair(pending[j], j+1, r, j+1);
                    pending[j] = 0;
                    ++blocks;
                }
            }
        }
        for (int j = 0; j < 24; ++j)
            if (pending[j]) entry[row++] = pair(pending[j], j, pending[j], j+1);
    }
};
__device__ constexpr gdp_pair_table GDP_PAIR_TABLE{};

// For incoming state S, the step innovations are D = U - W S.
// Solve the unit-lower system directly for [W | U] in 19.3 KB LDS (3 WG/CU, 0 scratch),
// with 192 threads matching the 128 K + 64 V columns, paired dots, in-register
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
    if (len == B) {
        // Each wave shares one LDS read across the two independent dots.
        auto both = [&](auto by_column) {
            constexpr bool Col = decltype(by_column)::value;
            float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
            #pragma unroll 2
            for (int d = 0; d < STATE; d += 4) {
                const float4 v0 = *(const float4 *)&sm.xk[r0][d];
                const float4 v1 = Col ? *(const float4 *)&sm.xk[r1][d] : v0;
                const float4 x0 = *(const float4 *)&sm.xk[j0][d];
                const float4 x1 = Col ? x0 : *(const float4 *)&sm.xk[j1][d];
                a0 = fmaf(v0.x, x0.x, a0); a1 = fmaf(v0.y, x0.y, a1);
                a0 = fmaf(v0.z, x0.z, a0); a1 = fmaf(v0.w, x0.w, a1);
                b0 = fmaf(v1.x, x1.x, b0); b1 = fmaf(v1.y, x1.y, b1);
                b0 = fmaf(v1.z, x1.z, b0); b1 = fmaf(v1.w, x1.w, b1);
            }
            auto emit = [&](int r, int j, float dot) {
                const int t = r >= L ? r - L : r / R;
                const float g = dot * prod_range(j / R + 1, t);
                if (r >= L) f.qk[j][t] = g;
                else sm.lower[r][j] = -sm.beta[r] * g;
            };
            emit(r0, j0, a0 + a1);
            emit(Col ? r1 : r0, Col ? j0 : j1, b0 + b1);
        };
        if (__builtin_amdgcn_readfirstlane(tid) < 128) both(std::false_type{});
        else both(std::true_type{});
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
// Self-contained buffer descriptor helper so m5_gdp.h builds standalone (e.g. tests/mistral5/gdp_scan.cpp).
__device__ __forceinline__ __amdgpu_buffer_rsrc_t gdp_buf_rsrc(const void * p, uint32_t bytes) {
    const uint64_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(uint32_t(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(uint32_t(a >> 32));
    const uint32_t nb = __builtin_amdgcn_readfirstlane(bytes);
    const uintptr_t u = (uint64_t(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void *>(u), (short)0, nb, 0x00027000);
}

// Software-pipelined gfx906 ISA helpers for gdp_scan<8> (W = 2 cols/wave).
// All three helpers share 12 scratch VGPRs (v59..v70) so live state fits in v0..v58 -> <= 71 VGPRs.
#define GDP_RD_WQ(w0,w1,w2,w3, s0,s1, z0,z1, o0,o1,o2,o3, perm) \
    "ds_read2st64_b32 v[" #w0 ":" #w1 "], %[awq] offset0:" #o0 " offset1:" #o1 "\n\t" \
    "ds_read2st64_b32 v[" #w2 ":" #w3 "], %[awq] offset0:" #o2 " offset1:" #o3 "\n\t" \
    "ds_swizzle_b32 " #s0 ", " #z0 " offset:swizzle(BITMASK_PERM,\"" #perm "\")\n\t" \
    "ds_swizzle_b32 " #s1 ", " #z1 " offset:swizzle(BITMASK_PERM,\"" #perm "\")\n\t"

#define GDP_FMA2(w0,w1,w2,w3, s0,s1) \
    "v_fmac_f32_dpp %[d0], " #s0 ", " #w0 " quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[d1], " #s1 ", " #w0 " quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[d0], " #s0 ", " #w1 " quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[d1], " #s1 ", " #w1 " quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[d0], " #s0 ", " #w2 " quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[d1], " #s1 ", " #w2 " quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[d0], " #s0 ", " #w3 " quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[d1], " #s1 ", " #w3 " quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"

__device__ __forceinline__ void gdp_dot_pipe2(
    float (&d)[2], const float (&z)[2][2], unsigned addr_wq) {
    asm volatile(
        GDP_RD_WQ(59,60,61,62, v63,v64, %[z00],%[z10],  0, 1, 2, 3, 000pp)
        GDP_RD_WQ(65,66,67,68, v69,v70, %[z00],%[z10],  4, 5, 6, 7, 001pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v59,v60,v61,v62, v63,v64)
        GDP_RD_WQ(59,60,61,62, v63,v64, %[z00],%[z10],  8, 9,10,11, 010pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v65,v66,v67,v68, v69,v70)
        GDP_RD_WQ(65,66,67,68, v69,v70, %[z00],%[z10], 12,13,14,15, 011pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v59,v60,v61,v62, v63,v64)
        GDP_RD_WQ(59,60,61,62, v63,v64, %[z00],%[z10], 16,17,18,19, 100pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v65,v66,v67,v68, v69,v70)
        GDP_RD_WQ(65,66,67,68, v69,v70, %[z00],%[z10], 20,21,22,23, 101pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v59,v60,v61,v62, v63,v64)
        GDP_RD_WQ(59,60,61,62, v63,v64, %[z00],%[z10], 24,25,26,27, 110pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v65,v66,v67,v68, v69,v70)
        GDP_RD_WQ(65,66,67,68, v69,v70, %[z00],%[z10], 28,29,30,31, 111pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v59,v60,v61,v62, v63,v64)
        GDP_RD_WQ(59,60,61,62, v63,v64, %[z01],%[z11], 32,33,34,35, 000pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v65,v66,v67,v68, v69,v70)
        GDP_RD_WQ(65,66,67,68, v69,v70, %[z01],%[z11], 36,37,38,39, 001pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v59,v60,v61,v62, v63,v64)
        GDP_RD_WQ(59,60,61,62, v63,v64, %[z01],%[z11], 40,41,42,43, 010pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v65,v66,v67,v68, v69,v70)
        GDP_RD_WQ(65,66,67,68, v69,v70, %[z01],%[z11], 44,45,46,47, 011pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v59,v60,v61,v62, v63,v64)
        GDP_RD_WQ(59,60,61,62, v63,v64, %[z01],%[z11], 48,49,50,51, 100pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v65,v66,v67,v68, v69,v70)
        GDP_RD_WQ(65,66,67,68, v69,v70, %[z01],%[z11], 52,53,54,55, 101pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v59,v60,v61,v62, v63,v64)
        GDP_RD_WQ(59,60,61,62, v63,v64, %[z01],%[z11], 56,57,58,59, 110pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v65,v66,v67,v68, v69,v70)
        GDP_RD_WQ(65,66,67,68, v69,v70, %[z01],%[z11], 60,61,62,63, 111pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA2(v59,v60,v61,v62, v63,v64)
        "s_waitcnt lgkmcnt(0)\n\t" GDP_FMA2(v65,v66,v67,v68, v69,v70)
        : [d0]"+&v"(d[0]), [d1]"+&v"(d[1])
        : [z00]"v"(z[0][0]), [z10]"v"(z[1][0]), [z01]"v"(z[0][1]), [z11]"v"(z[1][1]), [awq]"v"(addr_wq)
        : "v59","v60","v61","v62","v63","v64","v65","v66","v67","v68","v69","v70"
    );
}

#define GDP_KTA(m0,m1,m2,m3, s0,s1, o0,o1,o2,o3, perm) \
    "ds_read2st64_b32 v[" #m0 ":" #m1 "], %[akt] offset0:" #o0 " offset1:" #o1 "\n\t" \
    "ds_read2st64_b32 v[" #m2 ":" #m3 "], %[akt] offset0:" #o2 " offset1:" #o3 "\n\t" \
    "ds_swizzle_b32 " #s0 ", %[e0] offset:swizzle(BITMASK_PERM,\"" #perm "\")\n\t" \
    "ds_swizzle_b32 " #s1 ", %[e1] offset:swizzle(BITMASK_PERM,\"" #perm "\")\n\t"

#define GDP_KTB(m4,m5,m6,m7, o4,o5,o6,o7) \
    "ds_read2st64_b32 v[" #m4 ":" #m5 "], %[akt] offset0:" #o4 " offset1:" #o5 "\n\t" \
    "ds_read2st64_b32 v[" #m6 ":" #m7 "], %[akt] offset0:" #o6 " offset1:" #o7 "\n\t"

#define GDP_FMA_X(z0,z1, m0,m1,m2,m3, s0,s1) \
    "v_fmac_f32_dpp %[" #z0 "], " #s0 ", " #m0 " quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[" #z1 "], " #s1 ", " #m0 " quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[" #z0 "], " #s0 ", " #m1 " quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[" #z1 "], " #s1 ", " #m1 " quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[" #z0 "], " #s0 ", " #m2 " quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[" #z1 "], " #s1 ", " #m2 " quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[" #z0 "], " #s0 ", " #m3 " quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t" \
    "v_fmac_f32_dpp %[" #z1 "], " #s1 ", " #m3 " quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"

__device__ __forceinline__ void gdp_upd_pipe2(
    float (&z)[2][2], const float (&e)[2], unsigned addr_kt) {
    asm volatile(
        GDP_KTA(59,60,61,62, v63,v64,  0, 2, 4, 6, 000pp)
        GDP_KTB(65,66,67,68,           1, 3, 5, 7)
        "s_waitcnt lgkmcnt(2)\n\t" GDP_FMA_X(z00,z10, v59,v60,v61,v62, v63,v64)
        GDP_KTA(59,60,61,62, v69,v70,  8,10,12,14, 001pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA_X(z01,z11, v65,v66,v67,v68, v63,v64)
        GDP_KTB(65,66,67,68,           9,11,13,15)
        "s_waitcnt lgkmcnt(2)\n\t" GDP_FMA_X(z00,z10, v59,v60,v61,v62, v69,v70)
        GDP_KTA(59,60,61,62, v63,v64, 16,18,20,22, 010pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA_X(z01,z11, v65,v66,v67,v68, v69,v70)
        GDP_KTB(65,66,67,68,          17,19,21,23)
        "s_waitcnt lgkmcnt(2)\n\t" GDP_FMA_X(z00,z10, v59,v60,v61,v62, v63,v64)
        GDP_KTA(59,60,61,62, v69,v70, 24,26,28,30, 011pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA_X(z01,z11, v65,v66,v67,v68, v63,v64)
        GDP_KTB(65,66,67,68,          25,27,29,31)
        "s_waitcnt lgkmcnt(2)\n\t" GDP_FMA_X(z00,z10, v59,v60,v61,v62, v69,v70)
        GDP_KTA(59,60,61,62, v63,v64, 32,34,36,38, 100pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA_X(z01,z11, v65,v66,v67,v68, v69,v70)
        GDP_KTB(65,66,67,68,          33,35,37,39)
        "s_waitcnt lgkmcnt(2)\n\t" GDP_FMA_X(z00,z10, v59,v60,v61,v62, v63,v64)
        GDP_KTA(59,60,61,62, v69,v70, 40,42,44,46, 101pp)
        "s_waitcnt lgkmcnt(4)\n\t" GDP_FMA_X(z01,z11, v65,v66,v67,v68, v63,v64)
        GDP_KTB(65,66,67,68,          41,43,45,47)
        "s_waitcnt lgkmcnt(2)\n\t" GDP_FMA_X(z00,z10, v59,v60,v61,v62, v69,v70)
        "s_waitcnt lgkmcnt(0)\n\t" GDP_FMA_X(z01,z11, v65,v66,v67,v68, v69,v70)
        : [z00]"+&v"(z[0][0]), [z01]"+&v"(z[0][1]), [z10]"+&v"(z[1][0]), [z11]"+&v"(z[1][1])
        : [e0]"v"(e[0]), [e1]"v"(e[1]), [akt]"v"(addr_kt)
        : "v59","v60","v61","v62","v63","v64","v65","v66","v67","v68","v69","v70"
    );
}
#undef GDP_RD_WQ
#undef GDP_FMA2
#undef GDP_KTA
#undef GDP_KTB
#undef GDP_FMA_X

// Runs inside `if (tok >= 0)`: quarters 0 & 2 are masked off (halving ds_read_b128 LDS traffic),
// while quads 6,7,14,15 have all 4 lanes active so direct v_fmac_f32_dpp reads d0..d5 with 0 v_mov_b32_dpp.
__device__ __forceinline__ void gdp_out_pipe1(
    float & y, float d0, float d1, float d2, float d3, float d4, float d5, unsigned addr_qk, int tok) {
    asm volatile(
        "ds_read_b128 v[59:62], %[aqk] offset:0\n\t"
        "ds_read_b128 v[63:66], %[aqk] offset:16\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        "v_fmac_f32_dpp %[y], %[d0], v59 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %[y], %[d0], v60 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp %[y], %[d0], v61 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_mov_b32_e32 v67, %[y]\n\t"
        "v_fmac_f32_dpp v67, %[d0], v62 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "ds_read_b128 v[59:62], %[aqk] offset:32\n\t"
        "v_cmp_le_i32_e32 vcc, 1, %[tok]\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        "v_fmac_f32_dpp v67, %[d1], v63 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d1], v64 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_cndmask_b32_e32 %[y], %[y], v67, vcc\n\t"
        "v_mov_b32_e32 v67, %[y]\n\t"
        "v_fmac_f32_dpp v67, %[d1], v65 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d1], v66 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "ds_read_b128 v[63:66], %[aqk] offset:48\n\t"
        "v_cmp_le_i32_e32 vcc, 2, %[tok]\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        "v_fmac_f32_dpp v67, %[d2], v59 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_cndmask_b32_e32 %[y], %[y], v67, vcc\n\t"
        "v_mov_b32_e32 v67, %[y]\n\t"
        "v_cmp_le_i32_e32 vcc, 3, %[tok]\n\t"
        "v_fmac_f32_dpp v67, %[d2], v60 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d2], v61 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d2], v62 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_cndmask_b32_e32 %[y], %[y], v67, vcc\n\t"
        "ds_read_b128 v[59:62], %[aqk] offset:64\n\t"
        "v_cmp_le_i32_e32 vcc, 4, %[tok]\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        "v_mov_b32_e32 v67, %[y]\n\t"
        "v_fmac_f32_dpp v67, %[d3], v63 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d3], v64 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d3], v65 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_cndmask_b32_e32 %[y], %[y], v67, vcc\n\t"
        "v_mov_b32_e32 v67, %[y]\n\t"
        "v_fmac_f32_dpp v67, %[d3], v66 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "ds_read_b128 v[63:66], %[aqk] offset:80\n\t"
        "v_cmp_le_i32_e32 vcc, 5, %[tok]\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        "v_fmac_f32_dpp v67, %[d4], v59 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d4], v60 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_cndmask_b32_e32 %[y], %[y], v67, vcc\n\t"
        "v_mov_b32_e32 v67, %[y]\n\t"
        "v_fmac_f32_dpp v67, %[d4], v61 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d4], v62 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_cmp_le_i32_e32 vcc, 6, %[tok]\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "v_fmac_f32_dpp v67, %[d5], v63 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf\n\t"
        "v_cndmask_b32_e32 %[y], %[y], v67, vcc\n\t"
        "v_mov_b32_e32 v67, %[y]\n\t"
        "v_cmp_le_i32_e32 vcc, 7, %[tok]\n\t"
        "v_fmac_f32_dpp v67, %[d5], v64 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d5], v65 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_fmac_f32_dpp v67, %[d5], v66 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf\n\t"
        "v_cndmask_b32_e32 %[y], %[y], v67, vcc\n\t"
        : [y]"+&v"(y)
        : [d0]"v"(d0), [d1]"v"(d1), [d2]"v"(d2), [d3]"v"(d3), [d4]"v"(d4), [d5]"v"(d5),
          [aqk]"v"(addr_qk), [tok]"v"(tok)
        : "vcc", "v59","v60","v61","v62","v63","v64","v65","v66","v67"
    );
}

// 16 value columns per group, W = 2 per wave. A wave keeps its columns' state and
// innovations in registers and shares them with swizzle and DPP, so LDS holds
// only the two matrices + bank-conflict-free transposed qk[B][L+4].
// Lane = 32p+i. State: dimensions 2i+p and 64+2i+p. Dots: chain p of step i
// (i < 24) or of output token i-24. Both chains are added across the halves.
template<int B>
__global__ void __launch_bounds__(512, 2)
gdp_scan(const wy_tile<B> (* __restrict__ tiles)[HEADS], int n, int skip, bool flush,
         float * __restrict__ state, activations * __restrict__ rows,
         float * final, int group, float * checkpoint) {
    constexpr int L = R * B, T = 4 * B, W = 2, NT = 512, NW = STATE * T / 4 / NT, NK = (L * STATE / 4 + NT-1) / NT;
    static_assert(B == 8 && order::wy_chains == 2 && STATE == 128 && NW == 2 && NK == 2);
    __shared__ alignas(16) float wq[STATE][T];
    __shared__ alignas(16) float kt[L][2][2][32]; // step, dimension/64, parity, dimension%64/2
    __shared__ alignas(16) float qk[B][L + 4];    // transposed & padded for 16-byte ds_read_b128

    const int tid = threadIdx.x, lane = tid & 63, i = lane & 31, p = lane >> 5, tok = i - L;
    const int h = blockIdx.y, v = blockIdx.x * 16 + (tid >> 6) * W;
    float z[W][2];
    #pragma unroll
    for (int c = 0; c < W; ++c)
        #pragma unroll
        for (int x = 0; x < 2; ++x) z[c][x] = state[(h * V + v + c) * STATE + 64 * x + 2 * i + p];
    const unsigned st_off = unsigned(((h * V + v) * STATE + 2 * i + p) * 4);
    auto store = [&](float * dst) {
        const auto rD = gdp_buf_rsrc(dst, 0xffffffffu);
        #pragma unroll
        for (int c = 0; c < W; ++c)
            #pragma unroll
            for (int x = 0; x < 2; ++x)
                __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(z[c][x]), rD, st_off,
                                                      unsigned((c * STATE + 64 * x) * 4), 0);
    };

    const auto rT = gdp_buf_rsrc(&tiles[0][h], 0xffffffffu);
    const unsigned tile_step = unsigned(sizeof(wy_tile<B>) * HEADS);
    const unsigned tid16 = unsigned(tid) * 16u;
    const unsigned off_u = unsigned((v * L + (i < L ? i : 0)) * 4);
    const unsigned off_q = unsigned(tid) * 4u;
    const unsigned off_p = unsigned(tid & 7) * 4u;

    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    u32x4 pw[NW], pk[NK];
    float pu[W], pq, pp;
    auto load = [&](unsigned soff) {
        pw[0] = __builtin_amdgcn_raw_buffer_load_b128(rT, tid16, soff + unsigned(offsetof(wy_tile<B>, wq)), 0);
        pw[1] = __builtin_amdgcn_raw_buffer_load_b128(rT, tid16, soff + unsigned(offsetof(wy_tile<B>, wq)) + NT * 16u, 0);
        pk[0] = __builtin_amdgcn_raw_buffer_load_b128(rT, tid16, soff + unsigned(offsetof(wy_tile<B>, kt)), 0);
        if (tid + NT < L * STATE / 4)
            pk[1] = __builtin_amdgcn_raw_buffer_load_b128(rT, tid16, soff + unsigned(offsetof(wy_tile<B>, kt)) + NT * 16u, 0);
        pu[0] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rT, off_u, soff + unsigned(offsetof(wy_tile<B>, u)), 0));
        pu[1] = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rT, off_u, soff + unsigned(offsetof(wy_tile<B>, u)) + unsigned(L * 4), 0));
        if (tid < L * B)
            pq = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rT, off_q, soff + unsigned(offsetof(wy_tile<B>, qk)), 0));
        pp = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rT, off_p, soff + unsigned(offsetof(wy_tile<B>, prefix)), 0));
    };

    const int blocks = (n + B - 1) / B;
    if (blocks) load(0u);
    auto step = [&](int b, int len, auto whole) {
        constexpr bool Whole = decltype(whole)::value;
        if (b == group) store(checkpoint);
        if (final && b == blocks - 1) store(state); // live P-1
        ((u32x4 *)&wq[0][0])[tid]      = pw[0];
        ((u32x4 *)&wq[0][0])[tid + NT] = pw[1];
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            const int at = tid + k * NT, x = at >> 4 & 1, j = at >> 5;
            if (at >= L * STATE / 4) continue;
            const float4 * v4 = (const float4 *)&pk[k];
            *(gdp_v2f *)&kt[j][x][0][2 * (at & 15)] = gdp_v2f{v4->x, v4->z};
            *(gdp_v2f *)&kt[j][x][1][2 * (at & 15)] = gdp_v2f{v4->y, v4->w};
        }
        if (tid < L * B) qk[tid & 7][tid >> 3] = pq;
        float delta[W] = {pu[0], pu[1]}, dot[W] = {};
        const float prefix = pp;
        __syncthreads();
        if (b + 1 < blocks) load(unsigned(b + 1) * tile_step);

        gdp_dot_pipe2(dot, z, (unsigned)(uintptr_t)&wq[0][lane]);

        #pragma unroll
        for (int c = 0; c < W; ++c) {
            dot[c] += __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 32) * 4, __float_as_uint(dot[c])));
            delta[c] -= dot[c];
        }

        // Outputs. Each half of the wave has half of its columns.
        const int row = b * B + tok - skip;
        const float eh = p ? delta[1] : delta[0];
        const float d0 = gdp_cast<3,  0>(eh), d1 = gdp_cast<3,  4>(eh), d2 = gdp_cast<3,  8>(eh);
        const float d3 = gdp_cast<3, 12>(eh), d4 = gdp_cast<3, 16>(eh), d5 = gdp_cast<3, 20>(eh);
        if (tok >= 0) {
            float y = prefix * (p ? dot[1] : dot[0]);
            gdp_out_pipe1(y, d0, d1, d2, d3, d4, d5, (unsigned)(uintptr_t)&qk[lane & 7][0], tok);
            if ((Whole || tok < len) && row >= 0)
                rows[row].output[h * V + v + p] = y * (1.f / sqrtf(float(STATE)));
        }

        if (Whole || flush) {
            const float scale = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(prefix), Whole ? B - 1 : len - 1));
            #pragma unroll
            for (int c = 0; c < W; ++c) { z[c][0] *= scale; z[c][1] *= scale; }
            if constexpr (Whole) {
                gdp_upd_pipe2(z, delta, (unsigned)(uintptr_t)&kt[0][0][0][lane]);
            } else {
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
