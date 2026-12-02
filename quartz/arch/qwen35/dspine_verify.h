// qwen35 verify: MV_T rows of one speculative round through the trunk on both cards,
// then the head and mv_verify. Included by qwen35_model.cpp in namespace mv8 and mv12.
#include <initializer_list>

#include "core/devices.h"
#include <type_traits>

#ifndef MV_T
#define MV_T 8           // verify rows (the anchor + 7 drafts)
#endif
#ifndef MV_TR
#define MV_TR MV_T
#endif
#ifndef MV_LCHK
#define MV_LCHK() do { const hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) { \
    fprintf(stderr, "mv launch %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
#endif

#undef D
#undef FF
#undef G
#undef CCH
#undef HV
#undef S
#undef AQ
#undef AKV
#undef HQ
#undef HKV
#undef HD
#undef BLKPOS

// ------------------------------------------------------------ kernels ----
__global__ void __launch_bounds__(512) mv_phase_a(qz_trunk_args A, const int * toks_d, int il) {
    QZ_XWK(9);
    extern __shared__ char lds_raw[];
    float * xn = (float *) lds_raw;                              // [QZ_D]
    float * red = (float *)(lds_raw + QZ_D * 4);                // [9]
    const int tid = threadIdx.x, n_u = QZ_D / 32;
    const qz_trunk_w * W = &A.w[il];
    const int parl = (il & 1), parn = ((il + 1) & 1);
    float * xprev = A.x_rows + (size_t) parl * MV_T * QZ_D;
    float * xin = A.x_rows + (size_t) parn * MV_T * QZ_D;
    const int t0 = gridDim.y > 1 ? (int) blockIdx.y : 0, t1 = gridDim.y > 1 ? t0 + 1 : MV_T;
    for (int t = t0; t < t1; t++) {
        float ss = 0.f;
        __syncthreads();          // xin writes of row t-1 visible before row t reads
        if (il > 0) {
            float xr[QZ_D / 512];
            #pragma unroll
            for (int k = 0; k < QZ_D / 512; k++) {
                const int i = tid + 512 * k;
                xr[k] = xprev[(size_t) t * QZ_D + i] + A.y_ffn[(size_t) t * QZ_D + i];
            }
            #pragma unroll
            for (int k = 0; k < QZ_D / 512; k++) {
                const int i = tid + 512 * k;
                xn[i] = xr[k];
                ss = fmaf(xr[k], xr[k], ss);          // the rolled loop's v_fmac
                if (blockIdx.x == 0) xin[(size_t) t * QZ_D + i] = xr[k];
            }
        } else {
            const int tok = toks_d[t];
            const int * em = (const int *) A.emb_vals;
            const __half * es = A.emb_scal;
            float ss2 = 0.f;
            (void) ss2;
            for (int i = tid; i < QZ_D; i += 512) {
                const unsigned int w = em[(size_t) tok * (QZ_D / 4) + (i >> 2)];
                int b = (int) ((w >> ((i & 3) * 8)) & 0xff);
                if (b > 127) b -= 256;
                const float x = (float) b * __half2float(es[(size_t) tok * n_u + (i >> 5)]);
                xn[i] = x;
                ss += x * x;
                if (blockIdx.x == 0) xin[(size_t) t * QZ_D + i] = x;
            }
        }
        qz_norm_requant_slice<QZ_D>(xn, W->attn_norm, ss, A.eps, A.nq_vals + (size_t) t * QZ_D,
                              A.nq_scal + (size_t) t * n_u, red, tid);
    }
}

__global__ void __launch_bounds__(512) mv_phase_g(qz_trunk_args A, int il) {
    QZ_XWK(10);
    extern __shared__ char lds_raw[];
    float * xn = (float *) lds_raw;
    float * red = (float *)(lds_raw + QZ_D * 4);
    const int tid = threadIdx.x, n_u = QZ_D / 32;
    const qz_trunk_w * W = &A.w[il];
    float * xin = A.x_rows + (size_t) ((il + 1) & 1) * MV_T * QZ_D;
    const int t0 = gridDim.y > 1 ? (int) blockIdx.y : 0, t1 = gridDim.y > 1 ? t0 + 1 : MV_T;
    for (int t = t0; t < t1; t++) {
        float ss = 0.f;
        __syncthreads();
        float xr[QZ_D / 512];
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++)
            xr[k] = xin[(size_t) t * QZ_D + tid + 512 * k] + A.y_core[(size_t) t * QZ_D + tid + 512 * k];
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) {
            const int i = tid + 512 * k;
            xn[i] = xr[k];
            ss = fmaf(xr[k], xr[k], ss);
        }
        qz_norm_requant_slice<QZ_D>(xn, W->post_norm, ss, A.eps, A.nq_vals + (size_t) t * QZ_D,
                              A.nq_scal + (size_t) t * n_u, red, tid);
    }
}


__global__ void __launch_bounds__(512) mv_phase_dn(qz_trunk_args A, int il, int par, int n_rep) {
    using Gm = qz_geo<MV_T>;
    extern __shared__ char lds_raw[];
    const qz_trunk_w * W = &A.w[il];
    if (blockIdx.x >= Gm::HV) return;
    const int h = blockIdx.x;
    const int j = threadIdx.x & (QZ_S - 1), r = threadIdx.x >> 7;
    using Gr = qz_geo<MV_TR>;
    const float * rcur = W->ring + (size_t) par * Gr::RING_PAR;
    const float * rprev = W->ring + (size_t) (par ^ 1) * Gr::RING_PAR;
    qz_dn_rows<MV_T, MV_TR, MV_TR>(W->dn_state + ((size_t) h << 14) + (size_t) r * 32 * QZ_S + j, n_rep,
                              rprev, rcur, A.y_gate, W->dt_bias, W->ssm_a, W->ssm_norm_w,
                              A.pl_vals, A.pl_scal, h, A.eps, (qz_dn_rows_lds<MV_T, MV_TR> *) lds_raw, threadIdx.x);
}


// ------------------------------------------------------- verify GEMVs ----
// T-row GEMVs: mv_gemv8P for T = 8, ds_gemvR for T = 12 (dspine_block.h), up to 4 planes
// MV_GR: the verify GEMVs through ds_gemvR (12-row kernel); at 8 rows 1.22x over mv_gemv8P, a different
// summation order (MV_R8=0: mv_gemv8P, bit-equal to the old 8-row verify)
#ifndef MV_R8
#define MV_R8 1
#endif
#define MV_GR ((MV_T > 8 || (MV_R8 && MV_T == 8)) && MV_T <= 12)
#ifndef MV_RL
#define MV_RL 32
#endif
#ifndef MV_RS
#define MV_RS 2
#endif
#ifndef MV_RW
#define MV_RW 8
#endif
#ifndef MV_PS
#define MV_PS 2
#endif
#ifndef MV_PW
#define MV_PW 16
#endif
#define MV_PU (65536 / (MV_T * 32))              // units staged by mv_gemv8P: 64 KB, MV_T * 32 bytes each
template <int S, int NW>
__global__ void __launch_bounds__(64 * NW) mv_gemv8P(const unsigned char * a_vals, const float * a_scal, int K,
                                                    ds_segs G, int ngr) {
    extern __shared__ uint4 lsa[];
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6, tid = threadIdx.x;
    const int n_u = K / 32, lsw = K / 32, ldw = K;
    const int nst = min(n_u, MV_PU);           // staged units; the rest, the down layer's last 16, come from global
    for (int i = tid; i < MV_T * nst * 2; i += 64 * NW) {
        const int t = i / (nst * 2), r = i % (nst * 2);
        lsa[((size_t) t * 2 + (r & 1)) * nst + (r >> 1)] = *(const uint4 *)(a_vals + (size_t) t * K + r * 16);
    }
    __syncthreads();
    const __amdgpu_buffer_rsrc_t ra = __builtin_amdgcn_make_buffer_rsrc((void *) a_vals, (short) 0, MV_T * K, 0x00027000);
    const int gw = __builtin_amdgcn_readfirstlane(blockIdx.x * NW + wave);   // wave-uniform, so the segment state stays in SGPRs
    for (int g = gw; g < ngr; g += gridDim.x * NW) {
        int i = 0;
        #pragma unroll
        for (int j = 1; j < 4; j++) if (j < G.n && g >= G.s[j].b0) i = j;
        const char * w_vals = G.s[i].w;
        const __half * w_scal = G.s[i].ws;
        const int N = G.s[i].N;
        float * y = G.s[i].y;
        const int r0 = (g - G.s[i].b0) * S;
        float acc[MV_T][S];
        #pragma unroll
        for (int t = 0; t < MV_T; t++)
            #pragma unroll
            for (int s = 0; s < S; s++) acc[t][s] = 0.f;
        const int rb = __builtin_amdgcn_readfirstlane(r0);
        __amdgpu_buffer_rsrc_t rv[S], rs[S];
        #pragma unroll
        for (int s = 0; s < S; s++) {
            const int r = min(rb + s, N - 1);
            rv[s] = __builtin_amdgcn_make_buffer_rsrc((void *)(w_vals + (size_t) r * ldw), (short) 0, n_u * 32, 0x00027000);
            rs[s] = __builtin_amdgcn_make_buffer_rsrc((void *)(w_scal + (size_t) r * lsw), (short) 0, n_u * 2, 0x00027000);
        }
        // one unit step; GL takes the activations from global (the units past nst)
        auto step = [&](int u, auto gl) {
            float sag[MV_T];
            #pragma unroll
            for (int t = 0; t < MV_T; t++) sag[t] = a_scal[(size_t) t * (K / 32) + u];
            qz_v4u w0[S], w1[S];
            unsigned short sh[S];
            #pragma unroll
            for (int s = 0; s < S; s++) {
                w0[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv[s], u * 32, 0, 0));
                w1[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv[s], u * 32 + 16, 0, 0));
                sh[s] = __builtin_amdgcn_raw_buffer_load_b16(rs[s], u * 2, 0, 0);
            }
            float sw[S];
            #pragma unroll
            for (int s = 0; s < S; s++) sw[s] = __half2float(__ushort_as_half(sh[s]));
            #pragma unroll
            for (int t = 0; t < MV_T; t++) {
                uint4 a0, a1;
                if constexpr (decltype(gl)::value) {
                    a0 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(ra, t * K + u * 32, 0, 0));
                    a1 = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(ra, t * K + u * 32 + 16, 0, 0));
                } else {
                    a0 = lsa[((size_t) t * 2) * nst + u];
                    a1 = lsa[((size_t) t * 2 + 1) * nst + u];
                }
                const float sa = sag[t];
                #pragma unroll
                for (int s = 0; s < S; s++) {
                    int d = 0;
                    DOT4(d, w0[s].x, a0.x);
                    DOT4(d, w0[s].y, a0.y);
                    DOT4(d, w0[s].z, a0.z);
                    DOT4(d, w0[s].w, a0.w);
                    DOT4(d, w1[s].x, a1.x);
                    DOT4(d, w1[s].y, a1.y);
                    DOT4(d, w1[s].z, a1.z);
                    DOT4(d, w1[s].w, a1.w);
                    acc[t][s] += (float) d * sw[s] * sa;
                }
            }
        };

        int u = lane;
        for (; u < nst; u += 64) step(u, std::false_type{});
        for (; u < n_u; u += 64) step(u, std::true_type{});
        #pragma unroll
        for (int t = 0; t < MV_T; t++)
            #pragma unroll
            for (int s = 0; s < S; s++)
                #pragma unroll
                for (int off = 32; off > 0; off >>= 1) acc[t][s] += __shfl_down(acc[t][s], off, 64);
        if (lane == 0)
            #pragma unroll
            for (int t = 0; t < MV_T; t++)
                #pragma unroll
                for (int s = 0; s < S; s++)
                    if (r0 + s < N) y[(size_t) t * N + r0 + s] = acc[t][s];
    }
}


// mv_gemv8P stages MV_PU units per row in LDS, the rest (max 64 per lane) from global
static_assert(MV_GR || (QZ_D / 32 <= MV_PU + 64 && QZ_G / 64 <= MV_PU + 64 && QZ_FF / 64 <= MV_PU + 64),
              "verify GEMV: a K too wide for mv_gemv8P");
inline void mv_gemv8P_launch(hipStream_t st, const unsigned char * a, const float * as, int K,
                             std::initializer_list<ds_seg> segs) {
    ds_segs G = {};
    int b = 0;
    for (const ds_seg & x : segs) { G.s[G.n] = x; G.s[G.n].b0 = b; b += (x.N + MV_PS - 1) / MV_PS; G.n++; }
    if constexpr (MV_GR) {
        constexpr int RPG = MV_RS * (64 / MV_RL);
        G = {}; b = 0;
        for (const ds_seg & x : segs) { G.s[G.n] = x; G.s[G.n].b0 = b; b += (x.N + RPG - 1) / RPG; G.n++; }
        ds_gemvR_go<MV_T, MV_RS, MV_RW, MV_RL>(st, a, as, K, K, G, b, 1, 0, true);
    } else
        mv_gemv8P<MV_PS, MV_PW><<<dim3(60), dim3(64 * MV_PW), (size_t) MV_T * 32 * std::min(K / 32, MV_PU), st>>>(a, as, K, G, b);
}
// down at > 8 rows: T x 8704 activations exceed 64 KB, so MV_DKC chunks land at y + c T N
#ifndef MV_DKC
#define MV_DKC 2
#endif
inline void mv_gemv_down_launch(hipStream_t st, const unsigned char * a, const float * as, int K,
                                const char * w, const __half * ws, int N, float * y) {
    constexpr int RPG = MV_RS * (64 / MV_RL);
    ds_segs G = {};
    G.s[0] = { w, ws, N, y, 0 }; G.n = 1;
    ds_gemvR_go<MV_T, MV_RS, MV_RW, MV_RL>(st, a, as, K, K, G, (N + RPG - 1) / RPG, MV_DKC, (size_t) MV_T * N, true);
}
inline void mv_gemv8_launch(hipStream_t st, const unsigned char * a, const float * as, int K,
                            const char * w, const __half * ws, int N, float * y) {
    mv_gemv8P_launch(st, a, as, K, { { w, ws, N, y, 0 } });
}

__global__ void __launch_bounds__(256) mv_qkv_conv(const float * y_qkv, int N, float * conv_state,
                                                   const float * conv1d, float * conv_out,
                                                   const float * prev_qkv, int n_rep) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= N) return;
    const float * w = conv1d + c * 4;
    float c0_ = conv_state[c], c1_ = conv_state[N + c], c2_ = conv_state[2 * N + c];
    for (int t = 0; t < n_rep; t++) {
        c0_ = c1_; c1_ = c2_; c2_ = prev_qkv[(size_t) t * N + c];
    }
    if (n_rep > 0) {
        conv_state[c] = c0_;
        conv_state[N + c] = c1_;
        conv_state[2 * N + c] = c2_;
    }
    #pragma unroll
    for (int t = 0; t < MV_T; t++) {
        const float cur = y_qkv[(size_t) t * N + c];
        const float o = c0_ * w[0] + c1_ * w[1] + c2_ * w[2] + cur * w[3];
        conv_out[(size_t) t * N + c] = o / (1.f + expf(-o));
        c0_ = c1_; c1_ = c2_; c2_ = cur;
    }
}

// A grid barrier for one launch of gridDim.x co-resident blocks that resets itself, so a graph
// can replay it: the arrivals count up, the last one zeroes the count and bumps gen.
struct mv_gbar_st { unsigned int cnt, gen; };
__device__ __forceinline__ void mv_gbar(mv_gbar_st * s) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__) && !defined(QZ_XWPROBE)
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int * cntp = qz_dev_sptr(&s->cnt);
        unsigned int * genp = qz_dev_sptr(&s->gen);
        const unsigned int g0 = qz_s_load_glc(genp);
        if (qz_s_atomic_add(cntp, 1u) == gridDim.x - 1) {
            qz_s_store_glc(cntp, 0u);
            qz_s_atomic_add(genp, 1u);
        } else {
            while (qz_s_load_glc(genp) == g0) { __builtin_amdgcn_s_sleep(1); }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
#else
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int g0 = *(volatile unsigned int *) &s->gen;
        __threadfence();
        if (atomicAdd(&s->cnt, 1u) == gridDim.x - 1) {
            s->cnt = 0;
            __threadfence();
            atomicAdd(&s->gen, 1u);
        } else {
            QZ_XWP_T0();
#ifdef QZ_XWPROBE
            unsigned xwp_n = 0;
            while (*(volatile unsigned int *) &s->gen == g0) { xwp_n++; }
            QZ_XWP_PUT(2, 0, g0, *(volatile unsigned int *) &s->cnt, *(volatile unsigned int *) &s->gen, xwp_n);
#else
            while (*(volatile unsigned int *) &s->gen == g0) { }
#endif
            __threadfence();
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();        // the other blocks' stores, not stale L1 lines
#endif
}

// mv_phase_a (il > 0) / mv_phase_g as a tail of mv_xfin: the same per-row math, rows x MV_NSL
// slices spread over the grid. Every unit is requanted from the same xn and rs as in the phase
// kernels (any slice split gives the same bits), each half-wave taking every 16th unit of its slice.
#define MV_NSL (60 / MV_T)     // one (row, slice) per block of the 60: 7 at 8 rows, 5 at 12
template <bool PA> __device__ __forceinline__ void mv_norm_tail(const qz_trunk_args & A, int il, char * lds_raw) {
    float * xn = (float *) lds_raw;                              // [QZ_D]
    float * red = (float *)(lds_raw + QZ_D * 4);                // [9]
    const int tid = threadIdx.x, n_u = QZ_D / 32;
    const qz_trunk_w * W = &A.w[il];
    float * xin = A.x_rows + (size_t) ((il + 1) & 1) * MV_T * QZ_D;
    const float * xprev = A.x_rows + (size_t) (il & 1) * MV_T * QZ_D;
    for (int it = blockIdx.x; it < MV_T * MV_NSL; it += gridDim.x) {
        const int t = it / MV_NSL, s = it % MV_NSL;
        float ss = 0.f;
        __syncthreads();
        float xr[QZ_D / 512];
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) {
            const int i = tid + 512 * k;
            xr[k] = PA ? xprev[(size_t) t * QZ_D + i] + A.y_ffn[(size_t) t * QZ_D + i]
                       : xin[(size_t) t * QZ_D + i] + A.y_core[(size_t) t * QZ_D + i];
        }
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) {
            const int i = tid + 512 * k;
            xn[i] = xr[k];
            ss = fmaf(xr[k], xr[k], ss);
            if (PA && s == 0) xin[(size_t) t * QZ_D + i] = xr[k];
        }
        // qz_norm_requant_slice with (blockIdx.x, gridDim.x) = (s, MV_NSL)
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) ss += __shfl_down(ss, off, 64);
        const int wave = tid >> 6, lane = tid & 63;
        if (lane == 0) red[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            float ms = 0.f;
            for (int w = 0; w < 8; w++) ms += red[w];
            red[8] = 1.f / sqrtf(ms / QZ_D + A.eps);
        }
        __syncthreads();
        const float rs = red[8];
        const float * nw = PA ? W->attn_norm : W->post_norm;
        unsigned char * gq = A.nq_vals + (size_t) t * QZ_D;
        float * gs = A.nq_scal + (size_t) t * n_u;
        const int l = tid & 31;
        for (int u = s + MV_NSL * (tid >> 5); u < n_u; u += MV_NSL * 16) {
            const int i = u * 32 + l;
            const float x = xn[i] * rs * nw[i];
            const float amax = qz_amax32(fabsf(x));
            const float d = amax / 127.f;
            const float id = qz_q8_inv(d);
            int q = qz_q8_code(x, id);
            gq[i] = (unsigned char) q;
            if (l == 0) gs[u] = qz_q8_scale(d);
        }
        __syncthreads();
    }
}

static constexpr unsigned MV_XARM = 0x7f800001u;
static constexpr unsigned MV_XQNAN = 0x7fc00001u;
__global__ void __launch_bounds__(256) mv_arm_xin(unsigned * dst, size_t n) {
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) dst[i] = MV_XARM;
}

// tail: 0 none, 1 mv_phase_g(il), 2 mv_phase_a(il) (the next layer's, after the down exchange)
// snan: signaling-NaN data-as-flag lock-free P2P (eliminates __threadfence_system + flag write + flag poll)
__global__ void __launch_bounds__(512) mv_xfin(qz_trunk_args A, unsigned int tok, int down,
                                               int tail = 0, int il = 0, mv_gbar_st * gb = nullptr, int snan = 0) {
    QZ_XWK(6);
    const int par = tok & 1;
#if QZ_NC == 2
    if (snan) {
        typedef unsigned mv_v4u __attribute__((ext_vector_type(4)));
        const size_t n4 = (size_t) MV_T * (QZ_D / 4);
        unsigned * dst = (unsigned *) (qz_xhop1_px(A) + (size_t) par * MV_T * QZ_D);
        unsigned * src = (unsigned *) (A.xin_mine + (size_t) par * MV_T * QZ_D);
        float * y = down ? A.y_ffn : A.y_core;
        const mv_v4u arm4 = { MV_XARM, MV_XARM, MV_XARM, MV_XARM };
        for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n4; idx += (size_t) gridDim.x * blockDim.x) {
            const size_t o = idx * 4;
            float4 v = *(const float4 *)(A.y_part + o);
            if (MV_GR && down) {
                #pragma unroll
                for (int c = 1; c < MV_DKC; c++) {
                    const float4 w = *(const float4 *)(A.y_part + (size_t) c * MV_T * QZ_D + o);
                    v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
                }
            }
            unsigned u0 = __float_as_uint(v.x), u1 = __float_as_uint(v.y), u2 = __float_as_uint(v.z), u3 = __float_as_uint(v.w);
            if (u0 == MV_XARM) u0 = MV_XQNAN;
            if (u1 == MV_XARM) u1 = MV_XQNAN;
            if (u2 == MV_XARM) u2 = MV_XQNAN;
            if (u3 == MV_XARM) u3 = MV_XQNAN;
            QZ_XCK(qz_xck_store(A.tp_card, qz_xkpair(A), XS_VPUSH));
            *(uint4 *)(dst + o) = make_uint4(u0, u1, u2, u3);

            mv_v4u p;
            long long t0 = 0;
            for (;;) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                asm volatile("global_load_dwordx4 %0, %1, off glc\n\ts_waitcnt vmcnt(0)"
                             : "=v"(p) : "v"(src + o) : "memory");
#else
                p[0] = __hip_atomic_load(src + o + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                p[1] = __hip_atomic_load(src + o + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                p[2] = __hip_atomic_load(src + o + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                p[3] = __hip_atomic_load(src + o + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
                if (p[0] != MV_XARM && p[1] != MV_XARM && p[2] != MV_XARM && p[3] != MV_XARM) break;
                if (!t0) t0 = clock64();
                else if (clock64() - t0 > QZ_XSPIN) break;
                __builtin_amdgcn_s_sleep(1);
            }
            *(float4 *)(y + o) = make_float4(v.x + __uint_as_float(p[0]), v.y + __uint_as_float(p[1]),
                                             v.z + __uint_as_float(p[2]), v.w + __uint_as_float(p[3]));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
            asm volatile("global_store_dwordx4 %0, %1, off glc slc" :: "v"(src + o), "v"(arm4) : "memory");
#else
            __builtin_nontemporal_store(MV_XARM, src + o + 0);
            __builtin_nontemporal_store(MV_XARM, src + o + 1);
            __builtin_nontemporal_store(MV_XARM, src + o + 2);
            __builtin_nontemporal_store(MV_XARM, src + o + 3);
#endif
        }
        QZ_XCK(qz_xck_end(A.tp_card));
    } else
#endif
    {
        for (int g = blockIdx.x; g * 32 < QZ_D; g += gridDim.x)
            for (int i = threadIdx.x; i < 8 * MV_T; i += blockDim.x) {
                const int t = i >> 3, q = i & 7;
                const size_t o = (size_t) t * QZ_D + g * 32 + q * 4;
                float4 v = *(const float4 *)(A.y_part + o);
                if (MV_GR && down) {
                    #pragma unroll
                    for (int c = 1; c < MV_DKC; c++) {
                        const float4 w = *(const float4 *)(A.y_part + (size_t) c * MV_T * QZ_D + o);
                        v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
                    }
                    *(float4 *)(A.y_part + o) = v;
                }
                QZ_XCK(qz_xck_store(A.tp_card, qz_xkpair(A), XS_VPUSH));
                *(float4 *)(qz_xhop1_px(A) + (size_t) par * MV_T * QZ_D + o) = v;
            }
        __threadfence_system();
        QZ_XCK(qz_xck_end(A.tp_card));
#if QZ_NC == 2
        __syncthreads();
        if (threadIdx.x == 0) { qz_xflag_b(A, tok, blockIdx.x); qz_xwait_b(A, tok, blockIdx.x); }
        __syncthreads();
        {
            const float * src = A.xin_mine + (size_t) par * MV_T * QZ_D;
            float * y = down ? A.y_ffn : A.y_core;
            for (int g = blockIdx.x; g * 32 < QZ_D; g += gridDim.x)
                for (int i = threadIdx.x; i < 8 * MV_T; i += blockDim.x) {
                    const int t = i >> 3, q = i & 7;
                    const size_t o = (size_t) t * QZ_D + g * 32 + q * 4;
                    const float4 own = *(const float4 *)(A.y_part + o);
                    const float4 p = make_float4(
                        __builtin_nontemporal_load(src + o + 0), __builtin_nontemporal_load(src + o + 1),
                        __builtin_nontemporal_load(src + o + 2), __builtin_nontemporal_load(src + o + 3));
                    *(float4 *)(y + o) = make_float4(own.x + p.x, own.y + p.y, own.z + p.z, own.w + p.w);
                }
        }
#else
        int kb = 0;
        qz_xfinish_t<MV_T, MV_T, false>(nullptr, kb, A, tok, down ? A.y_ffn : A.y_core);
#endif
    }
    if (tail) {
        extern __shared__ char lds_raw[];
        mv_gbar(gb);
        if (tail == 1) mv_norm_tail<false>(A, il, lds_raw);
        else mv_norm_tail<true>(A, il, lds_raw);
    }
}

__global__ void __launch_bounds__(256) mv_ffn_act(qz_trunk_args A, int il, const float * yg, const float * yu, int N) {
    QZ_XWK(7);
    unsigned char * ffn_q = A.ffn_q;
    float * ffn_sc = A.ffn_sc;
    {   // the phase's residual promote, xin += y_core, vectorized float4 over the grid
        float4 * xin4 = (float4 *) (A.x_rows + (size_t) ((il + 1) & 1) * MV_T * QZ_D);
        const float4 * yc4 = (const float4 *) A.y_core;
        const int n4 = MV_T * (QZ_D / 4);
        for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) {
            const float4 a = xin4[i], b = yc4[i];
            xin4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    }
    // 8 half-waves per 256-thread block: every lane active (2x utilization over 1 unit/wave)
    const int hw = blockIdx.x * 8 + (threadIdx.x >> 5), l32 = threadIdx.x & 31;
    const int ng = N / 32;
    if (hw >= MV_T * ng) return;
    const int t = hw / ng, g = hw % ng;
    const size_t off = (size_t) t * N + g * 32 + l32;
    const float gg = yg[off];
    const float xu = (gg / (1.f + expf(-gg))) * yu[off];
    const float ax = qz_amax32(fabsf(xu));
    const float d = ax / 127.f;
    const float id = qz_q8_inv(d);
    ffn_q[off] = (unsigned char) qz_q8_code(xu, id);
    if (l32 == 0) ffn_sc[(size_t) t * ng + g] = qz_q8_scale(d);
}


__global__ void __launch_bounds__(512) mv_phase_rope(qz_trunk_args A, int il, int pos) {
    using Gm = qz_geo<MV_T>;
    extern __shared__ char lds_raw[];
    const qz_trunk_w * W = &A.w[il];
    float * red = (float *) lds_raw;                             // [9]
    __half * aq = (__half *)(red + 16);                         // [QZ_HD]
    const int tid = threadIdx.x;
    for (int it = blockIdx.x; it < MV_T * Gm::HQ; it += gridDim.x) {
        const int t = it / Gm::HQ, h = it % Gm::HQ;
        qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                          pos + t + A.rope_shift, A.eps, aq, red, tid);
        if (tid < QZ_HD)
            A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
        __syncthreads();
    }
    for (int it = blockIdx.x; it < MV_T * Gm::HKV; it += gridDim.x) {
        const int t = it / Gm::HKV, kh = it % Gm::HKV;
        const int p = pos + t;
        const size_t row = qz_kv_row(p, Gm::HKV, kh);
        qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                          p + A.rope_shift, A.eps, aq, red, tid);
        if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
        if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
        __syncthreads();
    }
}

#include "qwen35_flash9.h"
// the verify attention: qwen35_flash9.h's split-K kernel and its reduce
inline void mv_fl9_init() {
    using Gm = qz_geo<MV_T>;
    CHECK(hipFuncSetAttribute((const void *) mv_fl9_k<Gm::HQ, Gm::HKV>, hipFuncAttributeMaxDynamicSharedMemorySize, FL9_LDS));
}
inline void mv_fl9_flash(const qz_trunk_args & A, const qz_trunk_w & W, int pos, hipStream_t s) {
    using Gm = qz_geo<MV_T>;
    mv_fl9_k<Gm::HQ, Gm::HKV><<<dim3(Gm::HKV * FL9_NS, (MV_T + 7) / 8), dim3(512), FL9_LDS, s>>>(W.kv_k, W.kv_v, A.q_f16, A.pm, A.pl, A.pacc, pos, FL9_NS, MV_T);
}
inline void mv_fl9_reduce(const qz_trunk_args & A, hipStream_t s) {
    using Gm = qz_geo<MV_T>;
    mv_fl9_red<Gm::HQ, Gm::AQ, Gm::G><<<dim3(MV_T * Gm::HQ), dim3(256), 0, s>>>(A.pm, A.pl, A.pacc, FL9_NS, A.y_q, A.o_preg,
                                                                              A.pl_vals, A.pl_scal);
}
__global__ void __launch_bounds__(512) mv_head_norm(qz_trunk_args A) {
    QZ_XWK(11);
    extern __shared__ char lds_raw[];
    float * xn = (float *) lds_raw;
    float * red = (float *)(lds_raw + QZ_D * 4);
    const int tid = threadIdx.x;
    const int t = blockIdx.x;
    if (t >= MV_T) return;
    float nwr[QZ_D / 512];
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = A.out_norm[tid + 512 * k];
    float * xlast = A.x_rows + (size_t) (A.n_layer & 1) * MV_T * QZ_D;
    float ss = qz_res_row(xlast + (size_t) t * QZ_D, A.y_ffn + (size_t) t * QZ_D, xn, nullptr, tid);
    qz_norm_requant_row(xn, nwr, ss, A.eps, A.nq_vals + (size_t) t * QZ_D,
                        A.nq_scal + (size_t) t * (QZ_D / 32), red, tid);
    // the normed row: the MTP entry input when decode switches to MTP
    for (int i = tid; i < QZ_D; i += 512) A.h_nextn[(size_t) t * QZ_D + i] = xn[i];
}


__global__ void __launch_bounds__(512) mv_argmax(qz_trunk_args A, unsigned int htok) {
    QZ_XWK(12);
    extern __shared__ char lds_raw[];
    float * part = (float *) lds_raw;                  // [512] + int [512]
    const int tid = threadIdx.x;
    if (blockIdx.x >= MV_T) return;
    const float * yh = A.y_head + (size_t) blockIdx.x * A.hrows;
    float bv = -3.4028235e38f;
    int bi = A.hrows - 1;
    for (int r = tid; r < A.hrows; r += 512) {
        const float v = yh[r];
        if (v > bv) { bv = v; bi = r; }
    }
    part[tid] = bv;
    ((int *)(part + 512))[tid] = bi;
    __syncthreads();
    if (tid == 0) {
        float b0 = part[0];
        int i0 = ((int *)(part + 512))[0];
        for (int t2 = 1; t2 < 512; t2++) {
            const float v = part[t2];
            const int ix = ((int *)(part + 512))[t2];
            if (v > b0 || (v == b0 && ix < i0)) { b0 = v; i0 = ix; }
        }
        const int gid = i0 + A.tp_card * A.hrows;
        A.y_part[2 * blockIdx.x] = b0;
        A.y_part[2 * blockIdx.x + 1] = __int_as_float(gid);
#if QZ_NC == 2
        #pragma unroll
        for (int k = 0; k < QZ_NC - 1; k++) {
            QZ_XCK(qz_xck_store(A.tp_card, k + 1, XS_HM_VER));
            *(float2 *)(A.xhm_px[k] + (size_t) (htok & 1) * MV_T * 2 + 2 * blockIdx.x) = make_float2(b0, __int_as_float(gid));
        }
        __threadfence_system();
        QZ_XCK(qz_xck_end(A.tp_card));
        qz_xflag_b(A, htok, 64 + blockIdx.x);
#else   // hop 1 of qz_xhm2: the pair partner only, its flag 64 + block
        QZ_XCK(qz_xck_store(A.tp_card, qz_xkpair(A), XS_HM_VER));
        *(float2 *)(qz_xhm_pair_px(A) + (size_t) (htok & 1) * MV_T * 2 + 2 * blockIdx.x) = make_float2(b0, __int_as_float(gid));
        qz_xflag_k(A, htok, qz_xkpair(A), 64 + blockIdx.x);
#endif
    }
}

__global__ void __launch_bounds__(64) mv_verify(qz_trunk_args A, const int * toks_d,
                                               unsigned int htok, unsigned int vtok, int verify) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    (void) vtok;
#if QZ_NC == 2
    for (int b = 64; b < 64 + MV_T; b++) qz_xwait_b(A, htok, b);
    for (int t = 0; t < MV_T; t++) {
        float bv = __builtin_nontemporal_load(A.y_part + 2 * t);
        int bi = __float_as_int(__builtin_nontemporal_load(A.y_part + 2 * t + 1));
        #pragma unroll
        for (int k = 0; k < QZ_NC - 1; k++) {
            const float * mh = A.xhm_mine + (size_t) k * 4 * MV_T + (size_t) (htok & 1) * MV_T * 2;
            qz_xfold(bv, bi, __builtin_nontemporal_load(mh + 2 * t), __float_as_int(__builtin_nontemporal_load(mh + 2 * t + 1)));
        }
        A.out_tok[t] = bi;
    }
#else
    qz_xhm2(A, htok, (size_t) (htok & 1) * MV_T * 2, 4 * MV_T, MV_T, A.y_part, 64, XS_HM_VER, 2);
    for (int t = 0; t < MV_T; t++) A.out_tok[t] = __float_as_int(A.y_part[2 * t + 1]);
#endif
    int m = 0;
    if (verify) {
        while (m < MV_T - 1 && A.out_tok[m] == toks_d[m + 1]) m++;
    } else {
        m = MV_T - 1;
    }
    A.ctl[0] = m + 1;
    A.ctl[1] = A.out_tok[m];
    A.ctl[2] = A.pos + m + 1;
}

struct mv_ctx {
    int dev = 0;
    hipStream_t st = nullptr;
    qz_trunk_args Ah = {};                // host staging, passed by value per launch
    bool part_shared = false;              // pm / pl / pacc carved from the engine's scratch (not freed here)
    float * ring8 = nullptr;               // [n_recr][2 slots][qz_geo<MV_TR>::RING_PAR]
    float * xhm = nullptr;                 // head-merge inbox [QZ_NC-1 slots][2 parities][MV_T*2]
    float * g8a = nullptr, * g8b = nullptr; // ffn gate / up outputs [MV_T][FF per card]
    unsigned int * xflag = nullptr;        // [64] exchange flags
    int * ctl_d = nullptr;                // [8] ctl (both cards compute it)
    int * toks_d = nullptr;                // [MV_T] the round's row tokens
    long long * st_d = nullptr;            // the flash clock-counter dummy
    std::vector<qz_trunk_w> wh;            // host copy of the engine's per-layer weights
    qz_trunk_w * w_d = nullptr;             // ring pointers patched, device copy
    mv_gbar_st * gb = nullptr;              // mv_xfin tail barrier
};

inline void mv_b_recr_g8(mv_ctx & m, int il, int par, int n_rep) {
    using Gm = qz_geo<MV_T>;
    const qz_trunk_w & W = m.wh[il];
    const qz_trunk_args & A = m.Ah;
    using Gr = qz_geo<MV_TR>;
    float * rcur = W.ring + (size_t) par * Gr::RING_PAR;
    const float * rprev = W.ring + (size_t) (par ^ 1) * Gr::RING_PAR;
    mv_gemv8P_launch(m.st, A.nq_vals, A.nq_scal, QZ_D,
                     { { W.qkv_vals, W.qkv_scal, Gm::CCH, rcur + Gr::RING_QKV, 0 },
                       { W.gat_vals, W.gat_scal, Gm::G, A.y_gate, 0 },
                       { W.bet_vals, W.bet_scal, Gm::HV, rcur + Gr::RING_BETA, 0 },
                       { W.alp_vals, W.alp_scal, Gm::HV, rcur + Gr::RING_ALPH, 0 } });
    mv_qkv_conv<<<dim3((Gm::CCH + 255) / 256), dim3(256), 0, m.st>>>(rcur + Gr::RING_QKV, Gm::CCH, W.conv_state,
                                                                      W.conv1d, rcur + Gr::RING_CONV,
                                                                      rprev + Gr::RING_QKV, n_rep);
}
inline void mv_b_attn_g8(mv_ctx & m, int il) {
    using Gm = qz_geo<MV_T>;
    const qz_trunk_w & W = m.wh[il];
    const qz_trunk_args & A = m.Ah;
    mv_gemv8P_launch(m.st, A.nq_vals, A.nq_scal, QZ_D,
                     { { W.q_vals, W.q_scal, Gm::AQ, A.y_q, 0 },
                       { W.k_vals, W.k_scal, Gm::AKV, A.y_k, 0 },
                       { W.v_vals, W.v_scal, Gm::AKV, A.y_v, 0 } });
}
inline bool mv_fuse() { static const bool on = !qz_env_on("QZ_MV_NOFUSE"); return on; }
inline bool mv_snan() { static const bool on = !qz_env_on("QZ_MV_NOSNAN"); return on; }
inline void mv_xrow_g8(mv_ctx & m, int il, int down, unsigned int tok) {
    using Gm = qz_geo<MV_T>;
    const qz_trunk_w & W = m.wh[il];
    const qz_trunk_args & A = m.Ah;
    if (down && MV_GR) mv_gemv_down_launch(m.st, A.ffn_q, A.ffn_sc, Gm::FF, W.fd_vals, W.fd_scal, QZ_D, A.y_part);
    else if (down) mv_gemv8_launch(m.st, A.ffn_q, A.ffn_sc, Gm::FF, W.fd_vals, W.fd_scal, QZ_D, A.y_part);
    else mv_gemv8_launch(m.st, A.pl_vals, A.pl_scal, Gm::G, W.out_vals, W.out_scal, QZ_D, A.y_part);
    // the next norm rides on the exchange: phase_g after the core one, the next layer's phase_a after down
    const int tail = !mv_fuse() ? 0 : !down ? 1 : il + 1 < (int) m.wh.size() ? 2 : 0;
    mv_xfin<<<dim3(60), dim3(512), tail ? QZ_D * 4 + 12 * 4 + 64 : 0, m.st>>>(A, tok, down, tail, down ? il + 1 : il, m.gb, mv_snan() ? 1 : 0);
}

// the fl9 attention partials: FL9_NS slots per (row, head)
inline size_t mv_partial_bytes() {
    const size_t pmb = (size_t) MV_T * qz_geo<MV_T>::HQ * FL9_NS * 4;
    return qz_scr_size({ pmb, pmb, pmb * QZ_HD });
}

inline int mv_init(mv_ctx & m, qz_engine & eng, int c, float * ring_share = nullptr) {
    using Gm = qz_geo<MV_T>;
    m.dev = qz_dev_of(c);
    qz_mem_scope mem("verify");
    qz_card & K = eng.C[c];
    CHECK(hipSetDevice(qz_dev_of(c)));
    m.st = K.st;
    m.Ah = K.A;                                        // weights / state / emb / head / arenas / tp card fields
    m.wh = K.wh;
    auto fz = [&](auto * p, size_t b) { CHECK(qz_dmalloc((void **) p, b)); CHECK(hipMemset(*p, 0, b)); };
    auto fu = [&](auto * p, size_t b) { CHECK(qz_dmalloc((void **) p, b)); };
    size_t n_recr = 0;
    for (const auto & W : m.wh) n_recr += W.recr != 0;
    if (ring_share) m.ring8 = ring_share;
    else fz((void **) &m.ring8, n_recr * 2 * (size_t) qz_geo<MV_TR>::RING_PAR * 4);
    // the peers' mailboxes, one slot each (kernels/xchg.h): uncached VRAM under p2p,
    // pinned host memory under the host link, which every card reaches with one pointer
    CHECK(qz_xalloc((void **) &m.xhm, (size_t) (QZ_NC - 1) * 2 * MV_T * 2 * 4, c, "xhm"));
    CHECK(qz_xalloc((void **) &m.xflag, (size_t) (QZ_NC - 1) * QZ_XFS * 4, c, "xflag"));
    fu((void **) &m.ctl_d, 8 * 4);
    fz((void **) &m.gb, sizeof(mv_gbar_st));
    fz((void **) &m.g8a, (size_t) MV_T * Gm::FF * 4);
    fz((void **) &m.g8b, (size_t) MV_T * Gm::FF * 4);
    fu((void **) &m.toks_d, (size_t) MV_T * 4);
    fu((void **) &m.st_d, 8 * sizeof(long long));
    qz_trunk_args & A = m.Ah;
    fz(&A.x_rows, (size_t) MV_T * 2 * QZ_D * 4);
    fz(&A.y_core, (size_t) MV_T * QZ_D * 4);
    fz(&A.y_ffn, (size_t) MV_T * QZ_D * 4);
    fz(&A.y_gate, (size_t) MV_T * Gm::G * 4);
    fz((void **) &A.pl_vals, (size_t) MV_T * Gm::G);
    fz(&A.pl_scal, (size_t) MV_T * (Gm::G / 32) * 4);
    fz((void **) &A.ffn_q, (size_t) MV_T * Gm::FF);
    fz(&A.ffn_sc, (size_t) MV_T * (Gm::FF / 32) * 4);
    fz((void **) &A.nq_vals, (size_t) MV_T * QZ_D);
    fz((void **) &A.nq_scal, (size_t) MV_T * (QZ_D / 32) * 4);
    fz((void **) &A.q_f16, (size_t) MV_T * Gm::HQ * QZ_HD * 2);
    fz(&A.y_q, (size_t) MV_T * Gm::AQ * 4);
    fz(&A.y_k, (size_t) MV_T * Gm::AKV * 4);
    fz(&A.y_v, (size_t) MV_T * Gm::AKV * 4);
    {
        const size_t pmb = (size_t) MV_T * Gm::HQ * FL9_NS * 4, pab = pmb * QZ_HD;
        m.part_shared = K.scr_carve({ { (void **) &A.pm, pmb }, { (void **) &A.pl, pmb }, { (void **) &A.pacc, pab } });
        if (!m.part_shared) {
            qz_mem_scope mem_part("verify partials");
            fz(&A.pm, pmb);
            fz(&A.pl, pmb);
            fz(&A.pacc, pab);
        }
    }
    fz(&A.o_preg, (size_t) MV_T * Gm::HQ * QZ_HD * 4);
    fz(&A.h_nextn, (size_t) MV_T * QZ_D * 4);          // normed rows: MTP entries on a switch
    fz(&A.y_head, (size_t) MV_T * eng.hrows * 4);
    fz(&A.out_tok, (size_t) MV_T * 4);
    fz(&A.y_part, (size_t) MV_DKC * MV_T * QZ_D * 4);
    CHECK(qz_xalloc((void **) &A.xin_mine, (QZ_NC - 1) * qz_xin_slot<MV_T, QZ_D>() * 4, c, "xin"));
#if QZ_NC == 2
    mv_arm_xin<<<dim3(60), dim3(256), 0, m.st>>>((unsigned *) A.xin_mine, (size_t) 2 * MV_T * QZ_D);
    CHECK(hipStreamSynchronize(m.st));
#endif
    A.xhm_mine = m.xhm;
    A.xflag_mine = m.xflag;
    A.ctl = m.ctl_d;
    A.mtp = nullptr;
    A.hrows = eng.hrows;
    size_t nr = 0;
    for (auto & W : m.wh)
        if (W.recr) { W.ring = m.ring8 + nr * 2 * (size_t) qz_geo<MV_TR>::RING_PAR; nr++; }
    fu((void **) &m.w_d, m.wh.size() * sizeof(qz_trunk_w));
    CHECK(hipMemcpy(m.w_d, m.wh.data(), m.wh.size() * sizeof(qz_trunk_w), hipMemcpyHostToDevice));
    A.w = m.w_d;
    const int ls[] = { (int) (QZ_D * 4 + 12 * 4 + 64),                         // phase a
                       (int) sizeof(qz_dn_rows_lds<MV_T, MV_TR>),               // dn scan
                       (int) (512 * 4 * 2),                                    // argmax fold
                       (int) (QZ_D * 4 + 12 * 4 + 64),                         // phase g
                       (int) (QZ_D * 4 + 12 * 4 + 64) };                       // head norm
    const void * ks[] = { (const void *) mv_phase_a, (const void *) mv_phase_dn,
                         (const void *) mv_argmax,
                         (const void *) mv_phase_g, (const void *) mv_head_norm };
    static_assert(sizeof(ks) / sizeof(ks[0]) == sizeof(ls) / sizeof(ls[0]), "one LDS size per kernel");
    for (int i = 0; i < (int) (sizeof(ks) / sizeof(ks[0])); i++) {
        const hipError_t e_ = hipFuncSetAttribute(ks[i], hipFuncAttributeMaxDynamicSharedMemorySize, ls[i]);
        if (e_ != hipSuccess) { fprintf(stderr, "mv attr %d (size %d): %s\n", i, ls[i], hipGetErrorString(e_)); return 1; }
    }
    CHECK(hipFuncSetAttribute((const void *) mv_gemv8P<MV_PS, MV_PW>, hipFuncAttributeMaxDynamicSharedMemorySize, 65536));
    // (the 12-row GEMV's max-LDS attributes: ds_gemvR_go1 sets them per instantiation on first use)
    mv_fl9_init();
    return 0;
}

inline void mv_wire_peers(mv_ctx * c) {
    for (int i = 0; i < QZ_NC; i++)
        for (int k = 1; k < QZ_NC; k++) {
            const mv_ctx & P = c[qz_xpeer(QZ_NC, i, k)];
            const int sl = qz_xslot_in_peer(QZ_NC, k);
            c[i].Ah.xin_px[k - 1] = P.Ah.xin_mine + sl * qz_xin_slot<MV_T, QZ_D>();
            c[i].Ah.xhm_px[k - 1] = P.Ah.xhm_mine + (size_t) sl * 4 * MV_T;
            c[i].Ah.xflag_px[k - 1] = P.xflag + sl * QZ_XFS;
        }
}

static const int mv_ldnk[5] = { 1, 16, 31, 46, 61 };   // mirrors PF_FEAT_LAYERS

static float * mv_cap_rows = nullptr;   // [MV_T][5][QZ_D] f32, device 0
inline float * mv_feat_cap(qz_engine & eng) {
    if (!mv_cap_rows) {
        CHECK(hipSetDevice(qz_dev_of(0)));
        CHECK(qz_dmalloc(&mv_cap_rows, (size_t) MV_T * 5 * QZ_D * 4));
    }
    return mv_cap_rows;
}
static float * mv_cap_rows_c[QZ_NC] = {};  // [MV_T][5][QZ_D] f32 on card c >= 1 (slot 0 unused)
inline float * mv_feat_cap_c(int c) {
    if (!mv_cap_rows_c[c]) {
        CHECK(hipSetDevice(qz_dev_of(c)));
        CHECK(qz_dmalloc(&mv_cap_rows_c[c], (size_t) MV_T * 5 * QZ_D * 4));
        CHECK(hipSetDevice(qz_dev_of(0)));
    }
    return mv_cap_rows_c[c];
}


inline void mv_round(mv_ctx * c, int pos, int cycle, int n_rep, int verify,
                     const int32_t * toks_h, unsigned int & xtok) {
    const int par = cycle & 1;
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        m.Ah.pos = pos;
        m.Ah.cycle = cycle;
        m.Ah.verify = verify;
        CHECK(hipMemcpyAsync(m.toks_d, toks_h, (size_t) MV_T * 4, hipMemcpyHostToDevice, m.st));
    }
    const int lds_a = QZ_D * 4 + 12 * 4 + 64;
    const int lds_dn = (int) sizeof(qz_dn_rows_lds<MV_T, MV_TR>);
    const int lds_am = 512 * 4 * 2;
    unsigned int htok = ++xtok;
    for (int il = 0; il < (int) c[0].wh.size(); il++) {
        const bool recr = c[0].wh[il].recr != 0;
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            if (il == 0 || !mv_fuse())
            mv_phase_a<<<dim3(10, MV_T), dim3(512), lds_a, m.st>>>(m.Ah, m.toks_d, il);
            MV_LCHK();
            MV_LCHK();
        }
        if (mv_cap_rows) {
            int fq = -1;
            for (int q2 = 0; q2 < 5; q2++) if (mv_ldnk[q2] == il - 1) fq = q2;
            if (fq >= 0) {
                const int parn = ((il + 1) & 1);
                CHECK(hipSetDevice(qz_dev_of(0)));
                CHECK(hipMemcpy2DAsync(mv_cap_rows + (size_t) fq * QZ_D, (size_t) 5 * QZ_D * 4,
                                       c[0].Ah.x_rows + (size_t) parn * MV_T * QZ_D, (size_t) QZ_D * 4,
                                       (size_t) QZ_D * 4, MV_T, hipMemcpyDeviceToDevice, c[0].st));
                for (int j = 1; j < QZ_NC; j++)
                    if (mv_cap_rows_c[j]) {
                        CHECK(hipSetDevice(qz_dev_of(j)));
                        CHECK(hipMemcpy2DAsync(mv_cap_rows_c[j] + (size_t) fq * QZ_D, (size_t) 5 * QZ_D * 4,
                                               c[j].Ah.x_rows + (size_t) parn * MV_T * QZ_D, (size_t) QZ_D * 4,
                                               (size_t) QZ_D * 4, MV_T, hipMemcpyDeviceToDevice, c[j].st));
                        CHECK(hipSetDevice(qz_dev_of(0)));
                    }
            }
        }
        if (recr) {
            for (int i = 0; i < QZ_NC; i++) {
                mv_ctx & m = c[i];
                CHECK(hipSetDevice(m.dev));
                mv_b_recr_g8(m, il, par, n_rep);
            MV_LCHK();
            }
            for (int i = 0; i < QZ_NC; i++) {
                mv_ctx & m = c[i];
                CHECK(hipSetDevice(m.dev));
                mv_phase_dn<<<dim3(qz_geo<MV_T>::HV), dim3(512), lds_dn, m.st>>>(m.Ah, il, par, n_rep);
            MV_LCHK();
            }
            ++xtok;
            for (int i = 0; i < QZ_NC; i++) {
                mv_ctx & m = c[i];
                CHECK(hipSetDevice(m.dev));
                mv_xrow_g8(m, il, 0, xtok);
            MV_LCHK();
            }
        } else {
            for (int i = 0; i < QZ_NC; i++) {
                mv_ctx & m = c[i];
                CHECK(hipSetDevice(m.dev));
                mv_b_attn_g8(m, il);
            MV_LCHK();
            }
            for (int i = 0; i < QZ_NC; i++) {
                mv_ctx & m = c[i];
                CHECK(hipSetDevice(m.dev));
                mv_phase_rope<<<dim3(60), dim3(512), 640, m.st>>>(m.Ah, il, pos);
            MV_LCHK();
            }
            for (int i = 0; i < QZ_NC; i++) {
                mv_ctx & m = c[i];
                CHECK(hipSetDevice(m.dev));
                mv_fl9_flash(m.Ah, m.wh[il], pos, m.st);
            MV_LCHK();
            }
            for (int i = 0; i < QZ_NC; i++) {
                mv_ctx & m = c[i];
                CHECK(hipSetDevice(m.dev));
                mv_fl9_reduce(m.Ah, m.st);
            MV_LCHK();
            }
            ++xtok;
            for (int i = 0; i < QZ_NC; i++) {
                mv_ctx & m = c[i];
                CHECK(hipSetDevice(m.dev));
                mv_xrow_g8(m, il, 0, xtok);
            MV_LCHK();
            }
        }
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            if (!mv_fuse())
            mv_phase_g<<<dim3(10, MV_T), dim3(512), lds_a, m.st>>>(m.Ah, il);
            MV_LCHK();
        }
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            const qz_trunk_w & Wl = m.wh[il];
            const int N = qz_geo<>::FF;
            mv_gemv8P_launch(m.st, m.Ah.nq_vals, m.Ah.nq_scal, QZ_D,
                             { { Wl.fg_vals, Wl.fg_scal, N, m.g8a, 0 }, { Wl.fu_vals, Wl.fu_scal, N, m.g8b, 0 } });
            mv_ffn_act<<<dim3((MV_T * (N / 32) + 7) / 8), dim3(256), 0, m.st>>>(m.Ah, il, m.g8a, m.g8b, N);
            MV_LCHK();
        }
        ++xtok;
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            mv_xrow_g8(m, il, 1, xtok);
            MV_LCHK();
        }
    }
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        mv_head_norm<<<dim3(MV_T), dim3(512), lds_a, m.st>>>(m.Ah);
            MV_LCHK();
    }
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        mv_gemv8_launch(m.st, m.Ah.nq_vals, m.Ah.nq_scal, QZ_D, m.Ah.hd_vals, m.Ah.hd_scal, m.Ah.hrows, m.Ah.y_head);
            MV_LCHK();
    }
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        mv_argmax<<<dim3(MV_T), dim3(512), lds_am, m.st>>>(m.Ah, htok);
            MV_LCHK();
    }
    const unsigned int vtok = ++xtok;
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        mv_verify<<<dim3(1), dim3(64), 0, m.st>>>(m.Ah, m.toks_d, htok, vtok, verify);
            MV_LCHK();
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}
