#pragma once
// ---- Qwen4 dense prefill GEMM: pf_gemm<0, NN> with LDS-transposed coalesced float4 / bf16 epilogue ----
template <int NN = 2, int GG = PF_GG, int NR = 64>
__global__ void __launch_bounds__(256, 2) p4_gemm(
        const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
        const char * __restrict__ W, const __half * __restrict__ sw, int ldw, int K,
        float * __restrict__ C, int ldc, int N, int obf16, unsigned short * __restrict__ C2 = nullptr,
        int peer_r0 = 0, int peer_r1 = 1 << 30, __half * __restrict__ Cs = nullptr, __half * __restrict__ C2s = nullptr) {
    static_assert(NR == 32 || NR == 64);
    constexpr int R = NR / 4;
    __shared__ pf_u32x4 sWlo[NR][4], sWhi[NR][4];
    __shared__ unsigned short sWd[4][NR];
    __shared__ union {
        struct { pf_xrow x[128]; float xd[128][5]; } g;
        float e[64][68];   // 64 tokens x 64 cols (+4 pad) = 17.4 KB (fits inside sX[128] = 18.4 KB)
    } su;
    const int t = threadIdx.x, tx = t & 63, ty = t >> 6;
    int bx, by;
    {
        const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = GG * gx, fy = lin / per * GG;
        const int gs = min((int) gridDim.y - fy, GG), r = lin - (fy / GG) * per;
        bx = r / gs; by = fy + r % gs;
    }
    const int row0 = bx * NR, tok0 = by * (64 * NN), nkb = K / 32;
    float acc[R][2] = {};
    pf_u32x4 pwlo, pwhi, pxlo[2], pxhi[2];
    unsigned short pwd;
    float pxd[2];
    const unsigned wrow = (unsigned) min(row0 + t / 4, N - 1);
    const unsigned w_off = wrow * (unsigned) ldw + (t % 4) * 32u;
    const unsigned wd_off = wrow * (unsigned) nkb + t % 4;
    unsigned x_off[2], xd_off[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const int e = t + 256 * i;
        x_off[i] = (unsigned) (tok0 + e / 4) * 128u + (e % 4) * 32u;
        xd_off[i] = (unsigned) (tok0 + e / 4) * 4u + e % 4;
    }
    auto prefetch = [&](int sb0) {
        const pf_u32x4 * ws = (const pf_u32x4 *) (W + w_off + (unsigned) sb0 * 32u);
        pwlo = ws[0]; pwhi = ws[1];
        pwd = ((const unsigned short *) sw)[wd_off + (unsigned) sb0];
        const unsigned grp = (unsigned) (sb0 / 4) * (unsigned) Mp;
        #pragma unroll
        for (int i = 0; i < NN; i++) {
            const pf_u32x4 * xs = (const pf_u32x4 *) (Ag + grp * 128u + x_off[i]);
            pxlo[i] = xs[0]; pxhi[i] = xs[1];
            pxd[i] = sag[grp * 4u + xd_off[i]];
        }
    };
    auto store = [&]() {
        if (t < NR * 4) {
            sWlo[t / 4][t % 4] = pwlo; sWhi[t / 4][t % 4] = pwhi; sWd[t % 4][t / 4] = pwd;
        }
        #pragma unroll
        for (int i = 0; i < NN; i++) {
            const int e = t + 256 * i;
            su.g.x[e / 4].q[e % 4][0] = pxlo[i]; su.g.x[e / 4].q[e % 4][1] = pxhi[i]; su.g.xd[e / 4][e % 4] = pxd[i];
        }
    };
    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
            int xq[2][8];
            float dx[2];
            #pragma unroll
            for (int n = 0; n < NN; n++) {
                const pf_u32x4 q0 = su.g.x[tx + 64 * n].q[kk][0], q1 = su.g.x[tx + 64 * n].q[kk][1];
                xq[n][0] = q0.x; xq[n][1] = q0.y; xq[n][2] = q0.z; xq[n][3] = q0.w;
                xq[n][4] = q1.x; xq[n][5] = q1.y; xq[n][6] = q1.z; xq[n][7] = q1.w;
                dx[n] = su.g.xd[tx + 64 * n][kk];
            }
            const int rb = ty * R;
            pf_u32x4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
            #pragma unroll
            for (int g = 0; g < R; g += 8) {
                const pf_u32x4 dh4 = *(const pf_u32x4 *) &sWd[kk][rb + g];
                #pragma unroll
                for (int rr = 0; rr < 8; rr++) {
                    const int r = g + rr;
                    const pf_u32x4 lo = wlo, hi = whi;
                    if (r + 1 < R) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                    const unsigned dw32 = rr < 2 ? dh4.x : rr < 4 ? dh4.y : rr < 6 ? dh4.z : dh4.w;
                    const float d = __half2float(__ushort_as_half((unsigned short) ((rr & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
                    #pragma unroll
                    for (int n = 0; n < NN; n++) {
                        int isum = 0;
                        isum = __builtin_amdgcn_sdot4(xq[n][0], (int) lo.x, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][1], (int) lo.y, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][2], (int) lo.z, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][3], (int) lo.w, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][4], (int) hi.x, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][5], (int) hi.y, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][6], (int) hi.z, isum, false);
                        isum = __builtin_amdgcn_sdot4(xq[n][7], (int) hi.w, isum, false);
                        acc[r][n] = __builtin_fmaf((float) isum, dx[n] * d, acc[r][n]);
                    }
                }
            }
        }
        __syncthreads();
    }
    // Coalesced epilogue via LDS transpose (64 tokens per pass x NR cols)
    #pragma unroll
    for (int n = 0; n < NN; n++) {
        #pragma unroll
        for (int g = 0; g < R; g++) su.e[tx][ty * R + g] = acc[g][n];
        __syncthreads();
#if Q4_TP == 4
        // 4-way partials: obf16 3 writes Q4_0 rows (D / 2 nibbles then D / 32 half scales), 2 writes Q8_0
        // with the scales in Cs; rows [peer_r0, peer_r1) go to the peer's C2 / C2s instead
        if (obf16 == 3 || obf16 == 2) {
            for (int i = t; i < 64 * (NR / 8); i += 256) {
                const int tk = i / (NR / 8), c8 = (i % (NR / 8)) << 3;
                const float4 a = *(const float4 *) &su.e[tk][c8];
                const float4 b = *(const float4 *) &su.e[tk][c8 + 4];
                // the 32-column block's max over the 4 lanes holding it
                float ax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
                ax = fmaxf(ax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
                ax = fmaxf(ax, __shfl_xor(ax, 1, 4));
                ax = fmaxf(ax, __shfl_xor(ax, 2, 4));
                if (row0 + c8 >= N) continue;
                const int row = tok0 + 64 * n + tk;
                if (obf16 == 3) {
                    const float d = ax / 7.f, id = (ax > 0.f) ? (7.f / ax) : 0.f;
                    auto q4 = [&](float x) -> unsigned {
                        int v = __float2int_rn(x * id);
                        v = v < -7 ? -7 : (v > 7 ? 7 : v);
                        return (unsigned) (v + 8);
                    };
                    const unsigned packed = q4(a.x) | (q4(a.y) << 4) | (q4(a.z) << 8) | (q4(a.w) << 12) |
                                            (q4(b.x) << 16) | (q4(b.y) << 20) | (q4(b.z) << 24) | (q4(b.w) << 28);
                    unsigned char * dst = (unsigned char *) C + (size_t) row * (D / 2 + (D / 32) * sizeof(__half));
                    *(unsigned *) (dst + ((row0 + c8) >> 1)) = packed;
                    if ((t & 3) == 0) ((__half *) (dst + D / 2))[(row0 + c8) >> 5] = __float2half(d);
                } else {
                    const float d = ax / 127.f, id = qz_q8_inv(d);
                    auto pk4 = [&](float x0, float x1, float x2, float x3) -> unsigned {
                        return ((unsigned) qz_q8_code(x0, id) & 0xffu) |
                               (((unsigned) qz_q8_code(x1, id) & 0xffu) << 8) |
                               (((unsigned) qz_q8_code(x2, id) & 0xffu) << 16) |
                               (((unsigned) qz_q8_code(x3, id) & 0xffu) << 24);
                    };
                    const uint2 qv = make_uint2(pk4(a.x, a.y, a.z, a.w), pk4(b.x, b.y, b.z, b.w));
                    const size_t qoff = (size_t) row * ldc + row0 + c8;
                    const size_t soff = (size_t) row * (ldc / 32) + ((row0 + c8) >> 5);
                    const bool to_peer = (C2 && row >= peer_r0 && row < peer_r1);
                    *(uint2 *) ((to_peer ? (int8_t *) C2 : (int8_t *) C) + qoff) = qv;
                    if ((t & 3) == 0) (to_peer ? C2s : Cs)[soff] = __float2half(d);
                }
            }
        } else
#endif
        if (obf16) {
            for (int i = t; i < 64 * (NR / 8); i += 256) {
                const int tk = i / (NR / 8), c8 = (i % (NR / 8)) << 3;
                if (row0 + c8 < N) {
                    const float4 a = *(const float4 *) &su.e[tk][c8];
                    const float4 b = *(const float4 *) &su.e[tk][c8 + 4];
                    auto pack2 = [](float x, float y) {
                        const unsigned u0 = __float_as_uint(x), u1 = __float_as_uint(y);
                        return ((u0 + 0x7fffu + ((u0 >> 16) & 1u)) >> 16) | (((u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16) << 16);
                    };
                    const pf_u32x4 v = { pack2(a.x, a.y), pack2(a.z, a.w), pack2(b.x, b.y), pack2(b.z, b.w) };
                    const int row = tok0 + 64 * n + tk;
                    const size_t off = (size_t) row * ldc + row0 + c8;
#if Q4_TP == 4
                    if (C2 && peer_r1 < (1 << 30)) {
                        *(pf_u32x4 *) ((row >= peer_r0 && row < peer_r1) ? C2 + off : (unsigned short *) C + off) = v;
                        continue;
                    }
#endif
                    *(pf_u32x4 *) ((unsigned short *) C + off) = v;
                    if (C2) *(pf_u32x4 *) (C2 + off) = v;
                }
            }
        } else {
            for (int i = t; i < 64 * R; i += 256) {
                const int tk = i / R, c4 = (i % R) << 2;
                if (row0 + c4 + 4 <= N) {
                    *(float4 *) (C + (size_t) (tok0 + 64 * n + tk) * ldc + row0 + c4) = *(const float4 *) &su.e[tk][c4];
                } else if (row0 + c4 < N) {
                    for (int k = 0; k < 4 && row0 + c4 + k < N; k++)
                        C[(size_t) (tok0 + 64 * n + tk) * ldc + row0 + c4 + k] = su.e[tk][c4 + k];
                }
            }
        }
        __syncthreads();
    }
}

// Mp remains the packed activation stride even for 64-token tiles.
// On gfx906 narrow projections need more blocks to fill the device.
// Group fewer token tiles for the large peer-writing projections.
struct p4_gemm_launch {
    int m;
    hipStream_t st;
    const int8_t *a;
    const float *sa;
    int mp;
    const char *w;
    const __half *sw;
    int ldw, k;
    float *c;
    int ldc, n, bf;
    unsigned short *peer;
    // 4-way only: the rows sent to the peer alone, and the Q8_0 scales
    int peer_r0 = 0, peer_r1 = 1 << 30;
    __half *cs = nullptr, *c2s = nullptr;

    template<int T, int N, int G = PF_GG>
    void run() const {
        dim3 grid((n + N - 1) / N, (m + T - 1) / T);
        p4_gemm<T / 64, G, N><<<grid, 256, 0, st>>>(a, sa, mp, w, sw, ldw, k, c, ldc, n, bf, peer, peer_r0, peer_r1, cs, c2s);
    }

    void dispatch() const {
        if (!bf && k == 2048 && (n == 32 || n == 256)) {
            if (m <= (n == 32 ? 2048 : 256)) run<64, 32>();
            else run<128, 32>();
        } else if (m <= 64) run<64, 64>();
        else if (peer && k == 2048 && n == 2048 && m >= 512) run<128, 64, 2>();
        else run<128, 64>();
    }
};
