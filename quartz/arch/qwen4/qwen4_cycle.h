// M2b: the qwen4exp decode as one persistent launch per card per token
// (PLAN_QWEN4_ENGINE.md §5). Same operations, order and Q8 rounding as the bring-up
// engine (qwen4_ref_kernels.h), folded into phases separated by grid barriers:
//   - everything replicated and small (stream norms, the activation's Q8 rounding, the
//     top-8, the PLE gates) is recomputed by every block into its own LDS, so it costs
//     no barrier;
//   - the GEMVs spread their rows over every wave of the grid (8 rows per wave at K = 256);
//   - a block's partial output (the TP2 slices) is pushed into the peer's inbox as it is
//     made, then one system-scope flag per exchange, and the sum is taken in card order
//     (the protocol of kernels/xchg.h, on qz_xbufs).
// One block per CU (grid = CU count, 512 threads), all resident. Included inside namespace
// q40 after qwen4_ref_kernels.h.
#pragma once

constexpr int CY_T = 512, CY_W = CY_T / 64;
constexpr int Q4_FL_NS = 60, Q4_FL_TP = 64;   // split-K flash-decoding: 60 splits (1/CU), 64 pos/tile
constexpr int CY_ACT = NE_USED * FFE / 2 + FFS / 2;   // the experts' then the shared expert's activations
constexpr float Q4_FBIG = -1e30f;

struct q4c_layer {
    const float * hc_norm[2];
    qw hc_di[2], hc_up[2];
    qw qkvz, ba, ssm_out;
    const float * conv, * dt, * a, * ssm_norm;
    float * gdn_hist, * gdn_state;
    qw wq, wk, wv, wo;
    const float * qn, * kn;
    __half * kc, * vc;
    const float * router, * sgw;
    qw ge, ue, de, gs, us, ds;
    int recr;
};

// per-token debug copies, the tensors M2a dumps (check.py cmp)
struct q4c_dbg {
    float * blk;      // [NL][2][D]: the attention / GDN block output, then the FFN's
    float * comb;     // [NL][2][HCD]: R after each combine
    int * ids;        // [NL][NE_USED]
    float * head;     // [D]: the head mixer's output (result_norm)
    float * mix;      // [NL][2][D]: each mixer's output
};

struct q4c_args {
    q4c_layer L[NL];
    // PLE
    qw ple_key, ple_value;
    const float * pnk, * pnq, * pnc;
    const __half * pconv;
    float * ple_hist;
    const int8_t * ple_v; const __half * ple_s; int64_t ple_ld;
    const int8_t * emb_v; const __half * emb_s; int64_t emb_ld;
    // head
    qw out_w, head_down, head_up;
    const float * head_norm;
    int nvl;
    // work
    float * R, * inv, * li, * inj, * gate, * mixed, * y, * conv, * fo, * qg, * kr, * vr, * ao, * part;
    __half * q16;
    float * fl_pm, * fl_pl, * fl_pacc;
    float * logits_r, * g, * u, * yd, * sg, * emb, * key, * val, * logits;
    float * best_v; int * best_i;     // [grid] per block, then [0] the card's
    // exchange
    float * xin_mine, * xin_px;
    unsigned int * xflag_mine, * xflag_px, * xseq;
    int * xerr;
    int card;
    float eps, rope_base, escale;
    q4c_dbg dbg;
};

struct q4c_rows { int r[PLE_HEADS]; };

__device__ __forceinline__ float cy_bsum(float x, float * red) {
    __syncthreads();
    x = qr_wsum(x);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = x;
    __syncthreads();
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < CY_W; i++) s += red[i];
    return s;
}
__device__ __forceinline__ float cy_bmax(float x, float * red) {
    __syncthreads();
    x = qr_wmax(x);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = x;
    __syncthreads();
    float s = -INFINITY;
    #pragma unroll
    for (int i = 0; i < CY_W; i++) s = fmaxf(s, red[i]);
    return s;
}

// the activation f(0 .. n-1) rounded to Q8 blocks of 32 into LDS (as qr_quant)
template <class F> __device__ __forceinline__ void cy_quant(int n, int8_t * aq, float * as, F f) {
    __syncthreads();
    for (int base = 0; base < n; base += CY_T) {
        const int i = base + threadIdx.x;
        const float x = i < n ? f(i) : 0.f;
        float am = fabsf(x);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
        const float d = am / 127.f;
        if (i < n) {
            aq[i] = (int8_t) qz_q8_code_div(x, am, d);
            if ((threadIdx.x & 31) == 0) as[i / 32] = qz_q8_scale(d);
        }
    }
    __syncthreads();
}

// ---- Fast coalesced Q8_0 GEMVs for K in {256, 2048, 8192} (16B/lane, low VGPR) ----
__device__ __forceinline__ float cy_dot_8k(const qw & W, int64_t prow, const int8_t * aq, const float * as, int lane) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                       ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
    const int k32 = lane >> 1;
    const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_sptr((const char *) W.v) + rb * W.ldv), (short) 0, 8192, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_sptr(W.s) + rb * 256), (short) 0, 512, 0x00027000);
    float acc_lo = 0.f, acc_hi = 0.f;
    #pragma unroll 1
    for (int c = 0; c < 8; c += 2) {
        const unsigned int voff0 = (unsigned int) (c * 1024 + lane * 16);
        const unsigned int soff0 = (unsigned int) ((c * 32 + k32) * 2);
        qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff0, 0, 3));
        const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, soff0, 0, 3);
        const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff0 + 1024u, 0, 3));
        const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, soff0 + 64u, 0, 3);
        asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
        {
            const uint4 a = *(const uint4 *) (aq + voff0);
            const float sa = as[c * 32 + k32];
            int d = 0;
            DOT4(d, w0.x, a.x); DOT4(d, w0.y, a.y); DOT4(d, w0.z, a.z); DOT4(d, w0.w, a.w);
            d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
            acc_lo += (float) d * __half2float(__ushort_as_half(sh0)) * sa;
        }
        {
            const uint4 a = *(const uint4 *) (aq + voff0 + 1024u);
            const float sa = as[(c + 1) * 32 + k32];
            int d = 0;
            DOT4(d, w1.x, a.x); DOT4(d, w1.y, a.y); DOT4(d, w1.z, a.z); DOT4(d, w1.w, a.w);
            d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
            acc_hi += (float) d * __half2float(__ushort_as_half(sh1)) * sa;
        }
    }
    return qz_wsum_even32_exact(acc_lo + acc_hi);
}
// Dual-row K=2048 dot (ge + ue together): 4 chunks in flight at once, shared LDS activation read
__device__ __forceinline__ void cy_dot_2k_pair(
        const qw & W1, const qw & W2, int64_t prow, const int8_t * aq, const float * as, int lane, float & out1, float & out2) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                       ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
    const int k32 = lane >> 1;
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) W1.v) + rb * W1.ldv), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr(W1.s) + rb * 64), (short) 0, 128, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) W2.v) + rb * W2.ldv), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs2 = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr(W2.s) + rb * 64), (short) 0, 128, 0x00027000);
    qz_v4u w1[2], w2[2];
    unsigned short sh1[2], sh2[2];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned int voff = (unsigned int) (c * 1024 + lane * 16);
        const unsigned int soff = (unsigned int) ((c * 32 + k32) * 2);
        w1[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
        sh1[c] = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3);
        w2[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff, 0, 3));
        sh2[c] = __builtin_amdgcn_raw_buffer_load_b16(rs2, soff, 0, 3);
    }
    asm volatile ("" : "+v"(w1[0].x) : "v"(w2[1].w), "v"(sh2[1]));
    float a1_lo = 0.f, a1_hi = 0.f, a2_lo = 0.f, a2_hi = 0.f;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const uint4 a = *(const uint4 *) (aq + c * 1024 + lane * 16);
        const float sa = as[c * 32 + k32];
        int d1 = 0, d2 = 0;
        DOT4(d1, w1[c].x, a.x); DOT4(d1, w1[c].y, a.y); DOT4(d1, w1[c].z, a.z); DOT4(d1, w1[c].w, a.w);
        DOT4(d2, w2[c].x, a.x); DOT4(d2, w2[c].y, a.y); DOT4(d2, w2[c].z, a.z); DOT4(d2, w2[c].w, a.w);
        d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
        d2 += __builtin_amdgcn_update_dpp(0, d2, 0xB1, 0xF, 0xF, true);
        const float t1 = (float) d1 * __half2float(__ushort_as_half(sh1[c])) * sa;
        const float t2 = (float) d2 * __half2float(__ushort_as_half(sh2[c])) * sa;
        if (c == 0) { a1_lo = t1; a2_lo = t2; } else { a1_hi = t1; a2_hi = t2; }
    }
    out1 = qz_wsum_even32_exact(a1_lo + a1_hi);
    out2 = qz_wsum_even32_exact(a2_lo + a2_hi);
}

template <int K_C>
__device__ __forceinline__ float cy_dot_k(const qw & W, int64_t prow, const int8_t * aq, const float * as, int lane) {
    if constexpr (K_C == 2048) {
        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                           ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
        const int k32 = lane >> 1;
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc(
                (void *) (qz_sptr((const char *) W.v) + rb * W.ldv), (short) 0, 2048, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
                (void *) (qz_sptr(W.s) + rb * 64), (short) 0, 128, 0x00027000);
        float acc_lo = 0.f, acc_hi = 0.f;
        qz_coal16_grp<2048, 0, 2, 3>((const unsigned char *) aq, as, rv, rs, lane, k32, acc_lo, acc_hi);
        return qz_wsum_even32_exact(acc_lo + acc_hi);
    } else if constexpr (K_C == 8192) {
        return cy_dot_8k(W, prow, aq, as, lane);
    } else {
        static_assert(K_C == 256, "cy_dot_k: expected K in {256, 2048, 8192}");
        const int li = lane & 15, k32 = li >> 1;
        const uint4 w = *(const uint4 *) (W.v + prow * W.ldv + li * 16);
        const uint4 a = *(const uint4 *) (aq + li * 16);
        const float sw = __half2float(W.s[prow * 8 + k32]);
        const float sa = as[k32];
        int d = 0;
        DOT4(d, w.x, a.x); DOT4(d, w.y, a.y); DOT4(d, w.z, a.z); DOT4(d, w.w, a.w);
        d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
        float v = (li & 1) == 0 ? (float) d * sw * sa : 0.f;
        v += __shfl_xor(v, 2, 16);
        v += __shfl_xor(v, 4, 16);
        v += __shfl_xor(v, 8, 16);
        return v;
    }
}

template <int K_C, class MAP, class OUT>
__device__ __forceinline__ void cy_gemv_k(const qw & W, int n, const int8_t * aq, const float * as, MAP map, OUT out) {
    const int lane = threadIdx.x & 63;
    const int gw = blockIdx.x * CY_W + (threadIdx.x >> 6), nw = gridDim.x * CY_W;
    if constexpr (K_C == 256) {
        const int sub = lane >> 4, li = lane & 15;
        for (int r0 = gw * 4; r0 < n; r0 += nw * 4) {
            const int r = r0 + sub;
            if (r < n) {
                int64_t prow; int aoff;
                map(r, prow, aoff);
                const float acc = cy_dot_k<256>(W, prow, aq + aoff, as + aoff / 32, lane);
                if (li == 0) out(r, acc);
            }
        }
    } else {
        for (int r = gw; r < n; r += nw) {
            int64_t prow; int aoff;
            map(r, prow, aoff);
            const float acc = cy_dot_k<K_C>(W, prow, aq + aoff, as + aoff / 32, lane);
            if (lane == 0) out(r, acc);
        }
    }
}
#define CY_ID [](int r, int64_t & p, int & a) { p = r; a = 0; }

// ---- Split-K flash-decoding helpers (from qwen35_flash9c.h, specialized for HKV=1, HQ=8, T=1) ----
typedef _Float16 cy_h2_t __attribute__((ext_vector_type(2)));
typedef unsigned int cy_v4 __attribute__((ext_vector_type(4)));
typedef unsigned int cy_v16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ float cy_rl(float v, int l) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l));
}
__device__ __forceinline__ float cy_fl_wmax(float v) {
    v = qz_amax32(v);
    return fmaxf(cy_rl(v, 0), cy_rl(v, 32));
}
__device__ __forceinline__ cy_h2_t cy_h2(unsigned int u) { return __builtin_bit_cast(cy_h2_t, u); }
__device__ __forceinline__ cy_v16 cy_sload16(const __half * p) {
    const unsigned long long a = (unsigned long long) p;
    const unsigned int lo = __builtin_amdgcn_readfirstlane((unsigned int) a);
    const unsigned int hi = __builtin_amdgcn_readfirstlane((unsigned int) (a >> 32));
    return *(const __attribute__((address_space(4))) cy_v16 *) (((unsigned long long) hi << 32) | lo);
}
__device__ __forceinline__ void cy_fl_pair(cy_v4 a, cy_v4 b, __half * dst) {
    cy_v4 lo, hi;
    lo.x = __builtin_amdgcn_perm(b.x, a.x, 0x05040100u); lo.y = __builtin_amdgcn_perm(b.x, a.x, 0x07060302u);
    lo.z = __builtin_amdgcn_perm(b.y, a.y, 0x05040100u); lo.w = __builtin_amdgcn_perm(b.y, a.y, 0x07060302u);
    hi.x = __builtin_amdgcn_perm(b.z, a.z, 0x05040100u); hi.y = __builtin_amdgcn_perm(b.z, a.z, 0x07060302u);
    hi.z = __builtin_amdgcn_perm(b.w, a.w, 0x05040100u); hi.w = __builtin_amdgcn_perm(b.w, a.w, 0x07060302u);
    *(cy_v4 *) dst = lo;
    *(cy_v4 *) (dst + 8) = hi;
}
__device__ __forceinline__ void cy_fl_flash(
        const __half * __restrict__ kv_k, const __half * __restrict__ kv_v, const __half * __restrict__ q16,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ pacc,
        int pos, __half * buf, __half * pw, int tid, int ns) {
    const int sp = blockIdx.x;
    if (sp >= ns) return;
    __builtin_amdgcn_s_dcache_inv();
    const int w = tid >> 6, lane = tid & 63;
    const int plim = pos + 1;
    const int ntile = (plim + Q4_FL_TP - 1) / Q4_FL_TP;
    const int per = (ntile + ns - 1) / ns;
    const int tl0 = sp * per, tl1 = min(ntile, tl0 + per);
    const int d0 = lane * 4;
    constexpr float SC = 0.0625f * 1.4426950408889634f;
    const __half * qrow = q16 + (size_t) __builtin_amdgcn_readfirstlane(w * HD);
    __half * prow = pw + (size_t) w * Q4_FL_TP;
    float m_run = Q4_FBIG, l_ln = 0.f, ac0 = 0.f, ac1 = 0.f, ac2 = 0.f, ac3 = 0.f;
    if (tl0 < tl1) {
        const int kp = tid >> 3, kc = tid & 7;
        const int vk = tid >> 4, vc = tid & 15;
        cy_v4 rk0, rk1, rk2, rk3, rv0, rv1, rv2, rv3;
#define CY_LOAD_K(tl_) do { \
            const __half * src_ = kv_k + (size_t) min((tl_) * Q4_FL_TP + kp, plim - 1) * HD + kc * 8; \
            rk0 = *(const cy_v4 *) (src_); rk1 = *(const cy_v4 *) (src_ + 64); \
            rk2 = *(const cy_v4 *) (src_ + 128); rk3 = *(const cy_v4 *) (src_ + 192); } while (0)
#define CY_STORE_K() do { \
            __half * dst_ = buf + kp * HD; const int x_ = kp & 7; \
            *(cy_v4 *) (dst_ + (((kc +  0) ^ x_) * 8)) = rk0; *(cy_v4 *) (dst_ + (((kc +  8) ^ x_) * 8)) = rk1; \
            *(cy_v4 *) (dst_ + (((kc + 16) ^ x_) * 8)) = rk2; *(cy_v4 *) (dst_ + (((kc + 24) ^ x_) * 8)) = rk3; } while (0)
#define CY_LOAD_V(tl_) do { \
            const int p_ = (tl_) * Q4_FL_TP + 2 * vk; \
            const __half * s0_ = kv_v + (size_t) min(p_, plim - 1) * HD + vc * 8; \
            const __half * s1_ = kv_v + (size_t) min(p_ + 1, plim - 1) * HD + vc * 8; \
            rv0 = *(const cy_v4 *) (s0_); rv1 = *(const cy_v4 *) (s1_); \
            rv2 = *(const cy_v4 *) (s0_ + 128); rv3 = *(const cy_v4 *) (s1_ + 128); } while (0)
#define CY_STORE_V(tl_) do { \
            const int p_ = (tl_) * Q4_FL_TP + 2 * vk; \
            const unsigned int m0_ = p_ < plim ? ~0u : 0u, m1_ = p_ + 1 < plim ? ~0u : 0u; \
            __half * dst_ = buf + ((size_t) vk * HD + vc * 8) * 2; \
            cy_fl_pair(rv0 & m0_, rv1 & m1_, dst_); cy_fl_pair(rv2 & m0_, rv3 & m1_, dst_ + 16 * 8 * 2); } while (0)
        CY_LOAD_K(tl0);
        CY_LOAD_V(tl0);
        for (int tl = tl0; tl < tl1; tl++) {
            __syncthreads();
            CY_STORE_K();
            __syncthreads();
            if (tl + 1 < tl1) CY_LOAD_K(tl + 1);
            const int p = tl * Q4_FL_TP + lane;
            float s0 = 0.f, s1 = 0.f;
            const __half * kr = buf + lane * HD;
            const int sw = lane & 7;
            #pragma unroll 1
            for (int c = 0; c < 32; c += 4) {
                const cy_v4 k0 = *(const cy_v4 *) (kr + ((c ^ sw) * 8));
                const cy_v4 k1 = *(const cy_v4 *) (kr + (((c + 1) ^ sw) * 8));
                const cy_v4 k2 = *(const cy_v4 *) (kr + (((c + 2) ^ sw) * 8));
                const cy_v4 k3 = *(const cy_v4 *) (kr + (((c + 3) ^ sw) * 8));
                const cy_v16 q = cy_sload16(qrow + c * 8);
                s0 = __builtin_amdgcn_fdot2(cy_h2(q.s0), cy_h2(k0.x), s0, false);
                s1 = __builtin_amdgcn_fdot2(cy_h2(q.s1), cy_h2(k0.y), s1, false);
                s0 = __builtin_amdgcn_fdot2(cy_h2(q.s2), cy_h2(k0.z), s0, false);
                s1 = __builtin_amdgcn_fdot2(cy_h2(q.s3), cy_h2(k0.w), s1, false);
                s0 = __builtin_amdgcn_fdot2(cy_h2(q.s4), cy_h2(k1.x), s0, false);
                s1 = __builtin_amdgcn_fdot2(cy_h2(q.s5), cy_h2(k1.y), s1, false);
                s0 = __builtin_amdgcn_fdot2(cy_h2(q.s6), cy_h2(k1.z), s0, false);
                s1 = __builtin_amdgcn_fdot2(cy_h2(q.s7), cy_h2(k1.w), s1, false);
                s0 = __builtin_amdgcn_fdot2(cy_h2(q.s8), cy_h2(k2.x), s0, false);
                s1 = __builtin_amdgcn_fdot2(cy_h2(q.s9), cy_h2(k2.y), s1, false);
                s0 = __builtin_amdgcn_fdot2(cy_h2(q.sa), cy_h2(k2.z), s0, false);
                s1 = __builtin_amdgcn_fdot2(cy_h2(q.sb), cy_h2(k2.w), s1, false);
                s0 = __builtin_amdgcn_fdot2(cy_h2(q.sc), cy_h2(k3.x), s0, false);
                s1 = __builtin_amdgcn_fdot2(cy_h2(q.sd), cy_h2(k3.y), s1, false);
                s0 = __builtin_amdgcn_fdot2(cy_h2(q.se), cy_h2(k3.z), s0, false);
                s1 = __builtin_amdgcn_fdot2(cy_h2(q.sf), cy_h2(k3.w), s1, false);
            }
            const float s = p < plim ? (s0 + s1) * SC : Q4_FBIG;
            const float mt = cy_fl_wmax(s);
            const float mn = fmaxf(m_run, mt);
            if (mn > Q4_FBIG) {
                const float al = __builtin_amdgcn_exp2f(m_run - mn);
                const __half ph = __float2half(s > Q4_FBIG ? __builtin_amdgcn_exp2f(s - mn) : 0.f);
                l_ln = l_ln * al + __half2float(ph);
                prow[lane] = ph;
                if (al != 1.f) { ac0 *= al; ac1 *= al; ac2 *= al; ac3 *= al; }
                m_run = mn;
            } else {
                prow[lane] = __float2half(0.f);
            }
            __syncthreads();
            CY_STORE_V(tl);
            __syncthreads();
            if (tl + 1 < tl1) CY_LOAD_V(tl + 1);
            #pragma unroll 2
            for (int k8 = 0; k8 < Q4_FL_TP / 8; k8++) {
                const uint4 pp = *(const uint4 *) (prow + k8 * 8);
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const uint4 vv = *(const uint4 *) (buf + ((size_t) (k8 * 4 + jj) * HD + d0) * 2);
                    const unsigned int pj = jj == 0 ? pp.x : jj == 1 ? pp.y : jj == 2 ? pp.z : pp.w;
                    const cy_h2_t p2 = cy_h2(pj);
                    ac0 = __builtin_amdgcn_fdot2(p2, cy_h2(vv.x), ac0, false);
                    ac1 = __builtin_amdgcn_fdot2(p2, cy_h2(vv.y), ac1, false);
                    ac2 = __builtin_amdgcn_fdot2(p2, cy_h2(vv.z), ac2, false);
                    ac3 = __builtin_amdgcn_fdot2(p2, cy_h2(vv.w), ac3, false);
                }
            }
        }
#undef CY_LOAD_K
#undef CY_STORE_K
#undef CY_LOAD_V
#undef CY_STORE_V
    }
    const size_t slot = (size_t) w * ns + sp;
    if (tl0 < tl1) {
        const float l = qr_wsum(l_ln);
        *(float4 *) (pacc + slot * HD + d0) = make_float4(ac0, ac1, ac2, ac3);
        if (lane == 0) { pm[slot] = m_run; pl[slot] = l; }
    } else if (lane == 0) {
        pm[slot] = Q4_FBIG; pl[slot] = 0.f;
    }
    __syncthreads();
}

// Inline coalesced 32-block GDN step (no ABI call stack frame)
struct cy_gdn_sm { float q[SS], k[SS], part[4][64], dl[64], beta, dec; };
__device__ __forceinline__ void cy_gdn_step(
        const q4c_layer & L, const float * __restrict__ conv, const float * __restrict__ y,
        float * __restrict__ fo, float eps, cy_gdn_sm * g, int tid) {
    constexpr int NQ = QR_CCHL + QR_HVL * SS;
    if (blockIdx.x >= 2 * QR_HVL) return;
    const int wave = tid >> 6, lane = tid & 63;
    const int j = blockIdx.x >> 1, half = blockIdx.x & 1, kh = j % QR_HKL;
    const int col = half * 64 + lane;
    float s[32];
    float * st = L.gdn_state + (size_t) j * SS * SS + (size_t) wave * 32 * SS + col;
    if (wave < 4) {
        #pragma unroll
        for (int i = 0; i < 32; i++) s[i] = __builtin_nontemporal_load(st + i * SS);
    } else if (wave == 4) {
        const float q0 = conv[kh * SS + lane], q1 = conv[kh * SS + 64 + lane];
        const float k0 = conv[QR_HKL * SS + kh * SS + lane], k1 = conv[QR_HKL * SS + kh * SS + 64 + lane];
        const float qn = qr_wsum(q0 * q0 + q1 * q1);
        const float kn = qr_wsum(k0 * k0 + k1 * k1);
        const float qi = 1.f / sqrtf(qn + eps), ki = 1.f / sqrtf(kn + eps);
        g->q[lane] = q0 * qi; g->q[64 + lane] = q1 * qi;
        g->k[lane] = k0 * ki; g->k[64 + lane] = k1 * ki;
        if (lane == 0) {
            g->beta = qr_sigm(y[NQ + j]);
            const float a = y[NQ + QR_HVL + j] + L.dt[j];
            const float sp = a > 20.f ? a : log1pf(expf(a));
            g->dec = expf(sp * L.a[j]);
        }
    }
    __syncthreads();
    if (wave < 4) {
        const float dec = g->dec;
        float sk = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            s[i] *= dec;
            sk = __builtin_fmaf(s[i], g->k[wave * 32 + i], sk);
        }
        g->part[wave][lane] = sk;
    }
    __syncthreads();
    if (wave == 0) {
        const float sk = (g->part[0][lane] + g->part[1][lane]) + (g->part[2][lane] + g->part[3][lane]);
        const float v = conv[2 * QR_HKL * SS + j * SS + col];
        g->dl[lane] = (v - sk) * g->beta;
    }
    __syncthreads();
    if (wave < 4) {
        const float dl = g->dl[lane];
        float o = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            s[i] = __builtin_fmaf(g->k[wave * 32 + i], dl, s[i]);
            o = __builtin_fmaf(s[i], g->q[wave * 32 + i], o);
            __builtin_nontemporal_store(s[i], st + i * SS);
        }
        g->part[wave][lane] = o;
    }
    __syncthreads();
    if (wave == 0) {
        const float o = (g->part[0][lane] + g->part[1][lane]) + (g->part[2][lane] + g->part[3][lane]);
        fo[j * SS + col] = o * (1.f / sqrtf((float) SS));
    }
}

// one thread's slice of a D-wide vector: global thread index
__device__ __forceinline__ int cy_gt() { return blockIdx.x * CY_T + threadIdx.x; }

__device__ __forceinline__ void cy_wait_flag(const q4c_args & A, unsigned int xs) {
    const long long t0 = clock64();
    for (;;) {
        const unsigned int v = __hip_atomic_load(A.xflag_mine, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int) (v - xs) >= 0) return;
        if (__hip_atomic_load(&A.xerr[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
        if (clock64() - t0 > QZ_XSPIN) {
            if (atomicCAS(&A.xerr[1], 0, 1) == 0) { A.xerr[2] = 1; A.xerr[3] = (int) xs; A.xerr[4] = (int) v; }
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

__global__ void __launch_bounds__(CY_T) q4_cycle(qz_barrier_state * bst, const q4c_args * Ap, int tok, int pos, q4c_rows rows, int dbg) {
    __shared__ __attribute__((aligned(16))) union {
        struct {
            int8_t aq[HCD > CY_ACT ? HCD : CY_ACT];
            float as[HCD / 32];
            float mix[D];
            cy_gdn_sm gdn;
            float x[HD];
            float ws[65];
        } w;
        struct {
            __half buf[Q4_FL_TP * HD];
            __half pw[QR_HQL * Q4_FL_TP];
        } fl;
    } sm;
    int8_t * const s_aq = sm.w.aq;
    float * const s_as = sm.w.as;
    float * const s_mix = sm.w.mix;
    __shared__ float s_red[CY_W];
    __shared__ float s_red4[CY_W][HC];
    __shared__ float s_inv[HC], s_g[HC];
    __shared__ float s_wts[NE_USED];
    __shared__ int s_ids[NE_USED];
    const q4c_args & A = *Ap;
    const int tid = threadIdx.x, nb = gridDim.x, wave = tid >> 6, lane = tid & 63;
    int kb = 0;
    auto bar = [&]() { qz_grid_barrier(bst, ++kb); };
    unsigned int xs = *(volatile unsigned int *) A.xseq;
    const float eps = A.eps;

    // the token's embedding into the 4 streams
    for (int i = cy_gt(); i < D; i += nb * CY_T) {
        const float v = (float) A.emb_v[(int64_t) tok * A.emb_ld + i] * __half2float(A.emb_s[(int64_t) tok * (D / 32) + i / 32]);
        #pragma unroll
        for (int s = 0; s < HC; s++) A.R[s * D + i] = v;
    }
    bar();

    // ---- GatedResidual mix: phase 1 (single-sync 4-stream norms + hc_di on active blocks only),
    // phase 2 fused with mix3 (2-stream prefetched hc_up -> A.mixed[D], zero A.gate traffic!).
    auto mix12 = [&](const float * nw, const qw & di, const qw & up, bool has_inj) {
        if (blockIdx.x * CY_W < di.N) {
            float a[HC] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int s = 0; s < HC; s++) {
                #pragma unroll
                for (int i = tid; i < D; i += CY_T) { const float x = A.R[s * D + i]; a[s] = __builtin_fmaf(x, x, a[s]); }
                a[s] = qr_wsum(a[s]);
                if (lane == 0) s_red4[wave][s] = a[s];
            }
            __syncthreads();
            if (tid < HC) {
                float ss = 0.f;
                #pragma unroll
                for (int w = 0; w < CY_W; w++) ss += s_red4[w][tid];
                const float iv = 1.f / sqrtf(ss / D + eps);
                s_inv[tid] = iv;
                if (blockIdx.x == 0) A.inv[tid] = iv;
            }
            __syncthreads();
            #pragma unroll 1
            for (int base = 0; base < HCD; base += CY_T) {
                const int i = base + tid;
                const float x = A.R[i] * s_inv[i / D] * nw[i];
                float am = fabsf(x);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
                const float d = am / 127.f;
                s_aq[i] = (int8_t) qz_q8_code_div(x, am, d);
                if ((tid & 31) == 0) s_as[i / 32] = qz_q8_scale(d);
            }
            __syncthreads();
            cy_gemv_k<HCD>(di, di.N, s_aq, s_as, CY_ID, [&](int r, float v) { A.li[r] = v; });
        }
        bar();
        cy_quant(HCR, s_aq, s_as, [&](int i) { return qr_silu(A.li[i] * (1.f / HC)); });
        if (tid < HC) s_inv[tid] = A.inv[tid];
        if (has_inj && blockIdx.x == 0 && tid < HC) A.inj[tid] = A.li[HCR + tid] * (1.f / HC);
        __syncthreads();
        // Fused hc_up + mix3: 8 dims/wave (8 lanes/dim, 1 Q8 block per lane -> 256 waves = 1 single round!)
        {
            const int sub = lane >> 3, li = lane & 7;
            const int gw = blockIdx.x * CY_W + wave, nw_g = nb * CY_W;
            const uint4 a0 = *(const uint4 *) (s_aq + li * 32);
            const uint4 a1 = *(const uint4 *) (s_aq + li * 32 + 16);
            const float sa = s_as[li];
            for (int d0 = gw * 8; d0 < D; d0 += nw_g * 8) {
                const int d = d0 + sub;
                if (d < D) {
                    float acc_m = 0.f;
                    #pragma unroll
                    for (int c0 = 0; c0 < HC; c0 += 2) {
                        const int64_t p0 = (int64_t) c0 * D + d, p1 = (int64_t) (c0 + 1) * D + d;
                        const uint4 w0a = *(const uint4 *) (up.v + p0 * up.ldv + li * 32);
                        const uint4 w0b = *(const uint4 *) (up.v + p0 * up.ldv + li * 32 + 16);
                        const uint4 w1a = *(const uint4 *) (up.v + p1 * up.ldv + li * 32);
                        const uint4 w1b = *(const uint4 *) (up.v + p1 * up.ldv + li * 32 + 16);
                        const __half sw0 = up.s[p0 * 8 + li], sw1 = up.s[p1 * 8 + li];
                        int dt0 = 0, dt1 = 0;
                        DOT4(dt0, w0a.x, a0.x); DOT4(dt0, w0a.y, a0.y); DOT4(dt0, w0a.z, a0.z); DOT4(dt0, w0a.w, a0.w);
                        DOT4(dt0, w0b.x, a1.x); DOT4(dt0, w0b.y, a1.y); DOT4(dt0, w0b.z, a1.z); DOT4(dt0, w0b.w, a1.w);
                        DOT4(dt1, w1a.x, a0.x); DOT4(dt1, w1a.y, a0.y); DOT4(dt1, w1a.z, a0.z); DOT4(dt1, w1a.w, a0.w);
                        DOT4(dt1, w1b.x, a1.x); DOT4(dt1, w1b.y, a1.y); DOT4(dt1, w1b.z, a1.z); DOT4(dt1, w1b.w, a1.w);
                        float g0 = (float) dt0 * __half2float(sw0) * sa;
                        float g1 = (float) dt1 * __half2float(sw1) * sa;
                        g0 += __shfl_xor(g0, 1, 8); g0 += __shfl_xor(g0, 2, 8); g0 += __shfl_xor(g0, 4, 8);
                        g1 += __shfl_xor(g1, 1, 8); g1 += __shfl_xor(g1, 2, 8); g1 += __shfl_xor(g1, 4, 8);
                        if (li == 0) {
                            acc_m += (A.R[p0] * s_inv[c0] * nw[p0]) * qr_sigm(g0);
                            acc_m += (A.R[p1] * s_inv[c0 + 1] * nw[p1]) * qr_sigm(g1);
                        }
                    }
                    if (li == 0) A.mixed[d] = acc_m * (1.f / HC);
                }
            }
        }
        bar();
    };
    // phase 3, in every block: load A.mixed[D] (8 KB) into s_mix and quantize into s_aq
    auto mix3 = [&](const float *) {
        for (int d = tid; d < D; d += CY_T) s_mix[d] = A.mixed[d];
        cy_quant(D, s_aq, s_as, [&](int i) { return s_mix[i]; });
    };
    auto dbg_mix = [&](int il, int slot) {
        if (dbg && blockIdx.x == 0) for (int i = tid; i < D; i += CY_T) A.dbg.mix[((size_t) il * 2 + slot) * D + i] = s_mix[i];
    };
    // the exchange after the partials were pushed (and a barrier): wait for the peer's flag,
    // sum in card order, combine into R. slot: debug block index (0 attention, 1 FFN)
    auto exch_sum = [&](int il, int slot) {
        __threadfence_system();
        bar();
        if (tid == 0) {
            if (blockIdx.x == 0) __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            cy_wait_flag(A, xs);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        const int d = cy_gt();
        if (d < D) {
            const float own = A.part[d];
            const float peer = __builtin_nontemporal_load(A.xin_mine + (size_t) (xs & 1) * D + d);
            const float v = A.card == 0 ? __fadd_rn(own, peer) : __fadd_rn(peer, own);
            #pragma unroll
            for (int s = 0; s < HC; s++) A.R[s * D + d] += 2.f * qr_sigm(A.inj[s]) * v;
            if (dbg) {
                A.dbg.blk[((size_t) il * 2 + slot) * D + d] = v;
                #pragma unroll
                for (int s = 0; s < HC; s++) A.dbg.comb[((size_t) il * 2 + slot) * HCD + s * D + d] = A.R[s * D + d];
            }
        }
        bar();
    };
    auto push = [&](int d, float v) {
        A.part[d] = v;
        A.xin_px[(size_t) (xs & 1) * D + d] = v;
    };

    for (int il = 0; il < NL; il++) {
        const q4c_layer & L = A.L[il];
        if (il == PLE_LAYER) {
            // E1: the 16 table rows
            if (blockIdx.x < PLE_HEADS && tid < PLE_DIM) {
                const int64_t r = rows.r[blockIdx.x];
                A.emb[blockIdx.x * PLE_DIM + tid] = (float) A.ple_v[r * A.ple_ld + tid] * __half2float(A.ple_s[r * (PLE_DIM / 32) + tid / 32]);
            }
            bar();
            // E2: key and value
            cy_quant(PLE_HEADS * PLE_DIM, s_aq, s_as, [&](int i) { return A.emb[i]; });
            cy_gemv_k<D>(A.ple_key, HCD, s_aq, s_as, CY_ID, [&](int r, float v) { A.key[r] = v; });
            cy_gemv_k<D>(A.ple_value, D, s_aq, s_as, CY_ID, [&](int r, float v) { A.val[r] = v; });
            bar();
            // E3: the 4 gates in every block, then each thread's channels: conv, R update
            {
                float vv = 0.f;
                for (int i = tid; i < D; i += CY_T) vv += A.val[i] * A.val[i];
                const float vss = cy_bsum(vv, s_red);
                #pragma unroll
                for (int s = 0; s < HC; s++) {
                    float a = 0.f, b = 0.f;
                    for (int i = tid; i < D; i += CY_T) { const float k = A.key[s * D + i], x = A.R[s * D + i]; a += k * k; b += x * x; }
                    a = cy_bsum(a, s_red); b = cy_bsum(b, s_red);
                    const float ik = 1.f / sqrtf(a / D + eps), iq = 1.f / sqrtf(b / D + eps);
                    float dt = 0.f;
                    for (int i = tid; i < D; i += CY_T)
                        dt += (A.key[s * D + i] * ik * A.pnk[s * D + i]) * (A.R[s * D + i] * iq * A.pnq[s * D + i]);
                    dt = cy_bsum(dt, s_red) * (1.f / sqrtf((float) D));
                    const float mag = sqrtf(fmaxf(fabsf(dt), 1e-6f));
                    const float g = qr_sigm(dt > 0.f ? mag : (dt < 0.f ? -mag : 0.f));
                    if (tid == 0) { s_g[s] = g; s_inv[s] = 1.f / sqrtf(g * g * vss / D + eps); }
                }
                bar();                     // every block read R for the gates before any writes it
                constexpr int DIL = NGRAM, HIST = 3 * DIL;
                for (int c = cy_gt(); c < HCD; c += nb * CY_T) {
                    const int s = c / D;
                    const float gated = A.val[c % D] * s_g[s];
                    const float xn = gated * s_inv[s] * A.pnc[c];
                    float o = __half2float(A.pconv[(size_t) c * 4 + 3]) * xn;
                    #pragma unroll
                    for (int k = 0; k < 3; k++) {
                        const int back = (3 - k) * DIL;
                        const float xh = pos >= back ? A.ple_hist[(size_t) ((pos - back) % HIST) * HCD + c] : 0.f;
                        o += __half2float(A.pconv[(size_t) c * 4 + k]) * xh;
                    }
                    A.ple_hist[(size_t) (pos % HIST) * HCD + c] = xn;
                    A.R[c] += gated + qr_silu(o);
                }
            }
            bar();
        }

        // ---- attention / GDN block
        mix12(L.hc_norm[0], L.hc_di[0], L.hc_up[0], true);
        mix3(L.hc_norm[0]);
        dbg_mix(il, 0);
        xs++;                              // this block's exchange: push() writes its parity
        if (L.recr) {
            constexpr int NQ = QR_CCHL + QR_HVL * SS;
            // Merged qkvz (6144) + ba (32) = 6176 rows in one wave-grid loop (no tail stall on ba)
            {
                const int gw = blockIdx.x * CY_W + wave, nw = nb * CY_W;
                for (int r = gw; r < NQ + 2 * QR_HVL; r += nw) {
                    const bool is_q = r < NQ;
                    const float acc = cy_dot_k<D>(is_q ? L.qkvz : L.ba, is_q ? r : (r - NQ), s_aq, s_as, lane);
                    if (lane == 0) A.y[r] = acc;
                }
            }
            bar();
            for (int c = cy_gt(); c < QR_CCHL; c += nb * CY_T) {
                float * h = L.gdn_hist;
                const float x = A.y[c], h0 = h[c], h1 = h[QR_CCHL + c], h2 = h[2 * QR_CCHL + c];
                const float * wc = L.conv + (size_t) c * 4;
                const float o = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x;
                h[c] = h1; h[QR_CCHL + c] = h2; h[2 * QR_CCHL + c] = x;
                A.conv[c] = qr_silu(o);
            }
            bar();
            cy_gdn_step(L, A.conv, A.y, A.fo, eps, &sm.w.gdn, tid);
            bar();
            // Fused per-head RMS norm + ssm_norm * sigmoid(z) + Q8 quant into LDS in every block (zero extra barrier)
            {
                const int g = tid >> 7, e = tid & 127;   // 4 groups of 128 threads
                for (int h = g; h < QR_HVL; h += 4) {
                    const float o = A.fo[h * SS + e];
                    float ss_ = o * o;
                    #pragma unroll
                    for (int off = 32; off > 0; off >>= 1) ss_ += __shfl_xor(ss_, off, 64);
                    if ((e & 63) == 0) s_red[g * 2 + (e >> 6)] = ss_;
                    __syncthreads();
                    const float ms = (s_red[g * 2] + s_red[g * 2 + 1]) / SS;
                    const float x = o / sqrtf(ms + eps) * L.ssm_norm[e] * qr_sigm(A.y[QR_CCHL + h * SS + e]);
                    float am = fabsf(x);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
                    const float d = am / 127.f;
                    s_aq[h * SS + e] = (int8_t) qz_q8_code_div(x, am, d);
                    if ((e & 31) == 0) s_as[h * 4 + (e >> 5)] = qz_q8_scale(d);
                    __syncthreads();
                }
            }
            cy_gemv_k<D>(L.ssm_out, D, s_aq, s_as, CY_ID, [&](int r, float v) { push(r, v); });
        } else {
            // Merged wq (4096) + wk (256) + wv (256) = 4608 rows in one loop
            {
                constexpr int NQ_A = QR_HQL * 2 * HD;
                const int gw = blockIdx.x * CY_W + wave, nw = nb * CY_W;
                for (int r = gw; r < NQ_A + 2 * HD; r += nw) {
                    if (r < NQ_A) {
                        const float acc = cy_dot_k<D>(L.wq, r, s_aq, s_as, lane);
                        if (lane == 0) A.qg[r] = acc;
                    } else if (r < NQ_A + HD) {
                        const float acc = cy_dot_k<D>(L.wk, r - NQ_A, s_aq, s_as, lane);
                        if (lane == 0) A.kr[r - NQ_A] = acc;
                    } else {
                        const float acc = cy_dot_k<D>(L.wv, r - NQ_A - HD, s_aq, s_as, lane);
                        if (lane == 0) A.vr[r - NQ_A - HD] = acc;
                    }
                }
            }
            bar();
            for (int h = blockIdx.x; h <= QR_HQL; h += nb) {
                const bool act = tid < HD;
                const float * src = h < QR_HQL ? A.qg + (size_t) h * 2 * HD : nullptr;
                const float xv = act ? (h < QR_HQL ? src[tid] : A.kr[tid]) : 0.f;
                const float ms = cy_bsum(xv * xv, s_red) / HD;
                if (act) sm.w.x[tid] = xv / sqrtf(ms + eps) * (h < QR_HQL ? L.qn[tid] : L.kn[tid]);
                __syncthreads();
                if (act) {
                    float o = sm.w.x[tid];
                    if (tid < ROPE) {
                        const int i = tid % (ROPE / 2);
                        const float th = (float) pos * powf(A.rope_base, -2.f * i / ROPE);
                        const float c = cosf(th), sn = sinf(th);
                        o = tid < ROPE / 2 ? sm.w.x[i] * c - sm.w.x[i + ROPE / 2] * sn : sm.w.x[i] * sn + sm.w.x[i + ROPE / 2] * c;
                    }
                    if (h < QR_HQL) A.q16[h * HD + tid] = __float2half(o);
                    else { L.kc[(size_t) pos * HD + tid] = __float2half(o); L.vc[(size_t) pos * HD + tid] = __float2half(A.vr[tid]); }
                }
                __syncthreads();
            }
            bar();
            // Split-K flash-decoding across all 60 blocks (1 KV head x 60 splits, 1 Q head/wave)
            const int ns = nb < Q4_FL_NS ? nb : Q4_FL_NS;
            cy_fl_flash(L.kc, L.vc, A.q16, A.fl_pm, A.fl_pl, A.fl_pacc, pos, sm.fl.buf, sm.fl.pw, tid, ns);
            bar();
            // Reduce splits for each of the 8 Q heads (8 blocks, 256 threads)
            const int ntile = (pos + 1 + Q4_FL_TP - 1) / Q4_FL_TP;
            const int ns_act = ntile < ns ? ntile : ns;
            if (blockIdx.x < QR_HQL) {
                const int h = blockIdx.x;
                const size_t base = (size_t) h * ns;
                if (tid < 64) {
                    const float mi = tid < ns_act ? A.fl_pm[base + tid] : Q4_FBIG;
                    const float M = cy_fl_wmax(mi);
                    const float wgt = tid < ns_act && mi > Q4_FBIG ? __builtin_amdgcn_exp2f(mi - M) : 0.f;
                    sm.w.ws[tid] = wgt;
                    const float Lsum = qr_wsum(tid < ns_act ? wgt * A.fl_pl[base + tid] : 0.f);
                    if (tid == 0) sm.w.ws[64] = Lsum > 0.f ? 1.f / Lsum : 0.f;
                }
                __syncthreads();
                if (tid < HD) {
                    float os = 0.f;
                    for (int s = 0; s < ns_act; s++) os += sm.w.ws[s] * A.fl_pacc[(base + s) * HD + tid];
                    os *= sm.w.ws[64];
                    const float g = A.qg[(size_t) h * 2 * HD + HD + tid];
                    A.ao[h * HD + tid] = os * qr_sigm(g);
                }
            }
            bar();
            cy_quant(QR_HQL * HD, s_aq, s_as, [&](int i) { return A.ao[i]; });
            cy_gemv_k<D>(L.wo, D, s_aq, s_as, CY_ID, [&](int r, float v) { push(r, v); });
        }
        exch_sum(il, 0);

        // ---- MoE FFN
        mix12(L.hc_norm[1], L.hc_di[1], L.hc_up[1], true);
        mix3(L.hc_norm[1]);
        dbg_mix(il, 1);
        xs++;
        {
            constexpr int FL = FFE / 2, FSL = FFS / 2;
            // F1: vectorized float4 router logits + merged shared gate|up (512 rows) + scalar gate
            {
                const int gw = blockIdx.x * CY_W + wave, nw = nb * CY_W;
                for (int r = gw; r < NE; r += nw) {
                    float acc = 0.f;
                    const float4 * wr = (const float4 *) (L.router + (size_t) r * D);
                    const float4 * xm = (const float4 *) s_mix;
                    #pragma unroll
                    for (int k = lane; k < D / 4; k += 64) {
                        const float4 w = wr[k], x = xm[k];
                        acc = __builtin_fmaf(w.x, x.x, acc);
                        acc = __builtin_fmaf(w.y, x.y, acc);
                        acc = __builtin_fmaf(w.z, x.z, acc);
                        acc = __builtin_fmaf(w.w, x.w, acc);
                    }
                    acc = qr_wsum(acc);
                    if (lane == 0) A.logits_r[r] = acc;
                }
                for (int r = gw; r < 2 * FSL; r += nw) {
                    const bool is_g = r < FSL;
                    const float acc = cy_dot_k<D>(is_g ? L.gs : L.us, is_g ? r : (r - FSL), s_aq, s_as, lane);
                    if (lane == 0) {
                        if (is_g) A.g[NE_USED * FL + r] = acc;
                        else      A.u[NE_USED * FL + r - FSL] = acc;
                    }
                }
            }
            if (blockIdx.x == nb - 1) {
                float s = 0.f;
                for (int i = tid; i < D; i += CY_T) s += L.sgw[i] * s_mix[i];
                s = cy_bsum(s, s_red);
                if (tid == 0) A.sg[0] = qr_sigm(s);
            }
            bar();
            // F2: fast wave-0 softmax + top-8 (butterfly, no O(256^2) loop), then experts' gate | up
            if (wave == 0) {
                float l[4], mx = -INFINITY;
                #pragma unroll
                for (int j = 0; j < 4; j++) { l[j] = A.logits_r[lane + 64 * j]; mx = fmaxf(mx, l[j]); }
                mx = qr_wmax(mx);
                float s = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; j++) { l[j] = expf(l[j] - mx); s += l[j]; }
                s = qr_wsum(s);
                #pragma unroll
                for (int j = 0; j < 4; j++) l[j] /= s;
                float sum = 0.f, pk = 0.f;
                int idk = 0;
                for (int k = 0; k < NE_USED; k++) {
                    float bv = -1.f; int bi = 1 << 30;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) if (l[j] > bv) { bv = l[j]; bi = lane + 64 * j; }
                    #pragma unroll
                    for (int o = 32; o > 0; o >>= 1) {
                        const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    sum += bv;
                    if (lane == k) { idk = bi; pk = bv; }
                    if ((bi & 63) == lane) l[bi >> 6] = -1.f;
                }
                if (lane < NE_USED) {
                    s_ids[lane] = idk;
                    s_wts[lane] = pk / sum * A.escale;
                    if (dbg && blockIdx.x == 0) A.dbg.ids[il * NE_USED + lane] = idk;
                }
            }
            __syncthreads();
            // Fused experts gate + up per wave: 4 chunks in flight at once, shared LDS activation read
            {
                constexpr int NEG = NE_USED * FL;
                const int gw = blockIdx.x * CY_W + wave, nw = nb * CY_W;
                for (int rr = gw; rr < NEG; rr += nw) {
                    const int64_t prow = (int64_t) s_ids[rr / FL] * FL + rr % FL;
                    float g_v, u_v;
                    cy_dot_2k_pair(L.ge, L.ue, prow, s_aq, s_as, lane, g_v, u_v);
                    if (lane == 0) { A.g[rr] = g_v; A.u[rr] = u_v; }
                }
            }
            bar();
            // F3+F4 fused: 8 dims/wave (8 lanes/dim, 1 Q8 block per lane -> 256 waves = 1 single round, zero 2nd-round tail!)
            cy_quant(CY_ACT, s_aq, s_as, [&](int i) { return qr_silu(A.g[i]) * A.u[i]; });
            {
                const int sub = lane >> 3, li = lane & 7;
                const int gw = blockIdx.x * CY_W + wave, nw = nb * CY_W;
                const float sg0 = A.sg[0];
                for (int d0 = gw * 8; d0 < D; d0 += nw * 8) {
                    const int d = d0 + sub;
                    if (d < D) {
                        float acc = 0.f;
                        #pragma unroll
                        for (int k = 0; k < NE_USED; k++) {
                            const int64_t prow = (int64_t) s_ids[k] * D + d;
                            const uint4 w0 = *(const uint4 *) (L.de.v + prow * L.de.ldv + li * 32);
                            const uint4 w1 = *(const uint4 *) (L.de.v + prow * L.de.ldv + li * 32 + 16);
                            const float sw = __half2float(L.de.s[prow * 8 + li]);
                            const uint4 a0 = *(const uint4 *) (s_aq + k * FL + li * 32);
                            const uint4 a1 = *(const uint4 *) (s_aq + k * FL + li * 32 + 16);
                            const float sa = s_as[k * (FL / 32) + li];
                            int dt = 0;
                            DOT4(dt, w0.x, a0.x); DOT4(dt, w0.y, a0.y); DOT4(dt, w0.z, a0.z); DOT4(dt, w0.w, a0.w);
                            DOT4(dt, w1.x, a1.x); DOT4(dt, w1.y, a1.y); DOT4(dt, w1.z, a1.z); DOT4(dt, w1.w, a1.w);
                            float v = (float) dt * sw * sa;
                            v += __shfl_xor(v, 1, 8);
                            v += __shfl_xor(v, 2, 8);
                            v += __shfl_xor(v, 4, 8);
                            acc += s_wts[k] * v;
                        }
                        {
                            const uint4 w0 = *(const uint4 *) (L.ds.v + (int64_t) d * L.ds.ldv + li * 32);
                            const uint4 w1 = *(const uint4 *) (L.ds.v + (int64_t) d * L.ds.ldv + li * 32 + 16);
                            const float sw = __half2float(L.ds.s[(int64_t) d * 8 + li]);
                            const uint4 a0 = *(const uint4 *) (s_aq + NE_USED * FL + li * 32);
                            const uint4 a1 = *(const uint4 *) (s_aq + NE_USED * FL + li * 32 + 16);
                            const float sa = s_as[NE_USED * (FL / 32) + li];
                            int dt = 0;
                            DOT4(dt, w0.x, a0.x); DOT4(dt, w0.y, a0.y); DOT4(dt, w0.z, a0.z); DOT4(dt, w0.w, a0.w);
                            DOT4(dt, w1.x, a1.x); DOT4(dt, w1.y, a1.y); DOT4(dt, w1.z, a1.z); DOT4(dt, w1.w, a1.w);
                            float v = (float) dt * sw * sa;
                            v += __shfl_xor(v, 1, 8);
                            v += __shfl_xor(v, 2, 8);
                            v += __shfl_xor(v, 4, 8);
                            acc += sg0 * v;
                        }
                        if (li == 0) push(d, acc);
                    }
                }
            }
        }
        exch_sum(il, 1);
    }

    // ---- head: the mix-only mixer, the vocabulary rows, the argmax
    mix12(A.head_norm, A.head_down, A.head_up, false);
    mix3(A.head_norm);
    if (dbg && blockIdx.x == 0) for (int i = tid; i < D; i += CY_T) A.dbg.head[i] = s_mix[i];
    float bv = -INFINITY; int bi = 0x7fffffff;
    cy_gemv_k<D>(A.out_w, A.nvl, s_aq, s_as, CY_ID, [&](int r, float v) {
        A.logits[r] = v;
        if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
    });
    // block argmax (ties to the lower id)
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_bv[CY_W]; __shared__ int s_bi[CY_W];
    if (lane == 0) { s_bv[wave] = bv; s_bi[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < CY_W; w++) if (s_bv[w] > s_bv[0] || (s_bv[w] == s_bv[0] && s_bi[w] < s_bi[0])) { s_bv[0] = s_bv[w]; s_bi[0] = s_bi[w]; }
        A.best_v[1 + blockIdx.x] = s_bv[0]; A.best_i[1 + blockIdx.x] = s_bi[0];
    }
    bar();
    if (blockIdx.x == 0 && tid == 0) {
        float v = A.best_v[1]; int i = A.best_i[1];
        for (int b = 2; b <= nb; b++) if (A.best_v[b] > v || (A.best_v[b] == v && A.best_i[b] < i)) { v = A.best_v[b]; i = A.best_i[b]; }
        A.best_v[0] = v; A.best_i[0] = i + A.card * A.nvl;
        *(volatile unsigned int *) A.xseq = xs;
    }
}

// ---- host: the bring-up engine's weights and state, one cycle launch per card per token
struct q4c_card {
    q4c_args h{};
    q4c_args * d = nullptr;
    qz_barrier_state * bst = nullptr;
    int ncu = 0;
};

struct q4c_engine : qr_engine {
    q4c_card Y[2];

    bool load(const char * model, const qz_gguf & g) {
        if (!qr_engine::load(model, g)) return false;
        for (int c = 0; c < 2; c++) {
            on(c);
            qr_card & K = C[c];
            q4c_card & Q = Y[c];
            q4c_args & A = Q.h;
            Q.ncu = qz_card_ncu(c);
            const qz_resident_kernel ks[] = {{(const void *) q4_cycle, 0, "q4_cycle"}};
            if (!qz_resident(K.dev, ks, 1, Q.ncu, CY_T)) return false;
            for (int il = 0; il < NL; il++) {
                const qr_layer & l = K.ly[il];
                q4c_layer & y = A.L[il];
                for (int b = 0; b < 2; b++) { y.hc_norm[b] = l.hc_norm[b]; y.hc_di[b] = l.hc_di[b]; y.hc_up[b] = l.hc_up[b]; }
                y.qkvz = l.qkvz; y.ba = l.ba; y.ssm_out = l.ssm_out;
                y.conv = l.conv; y.dt = l.dt; y.a = l.a; y.ssm_norm = l.ssm_norm;
                y.gdn_hist = K.gdn_hist[il]; y.gdn_state = K.gdn_state[il];
                y.wq = l.wq; y.wk = l.wk; y.wv = l.wv; y.wo = l.wo; y.qn = l.qn; y.kn = l.kn;
                y.kc = K.kc[il]; y.vc = K.vc[il];
                y.router = l.router; y.sgw = l.sgw;
                y.ge = l.ge; y.ue = l.ue; y.de = l.de; y.gs = l.gs; y.us = l.us; y.ds = l.ds;
                y.recr = l.recr;
            }
            const qr_layer & lp = K.ly[PLE_LAYER];
            A.ple_key = lp.ple_key; A.ple_value = lp.ple_value;
            A.pnk = lp.pnk; A.pnq = lp.pnq; A.pnc = lp.pnc; A.pconv = lp.pconv;
            A.ple_hist = K.ple_hist;
            A.ple_v = K.ple_v; A.ple_s = K.ple_s; A.ple_ld = K.ple_ld;
            A.emb_v = K.emb_v; A.emb_s = K.emb_s; A.emb_ld = K.emb_ld;
            A.out_w = K.out_w; A.head_down = K.head_down; A.head_up = K.head_up; A.head_norm = K.head_norm;
            A.nvl = nvl;
            A.R = K.R; A.inv = qr_alloc(HC); A.li = K.li; A.inj = K.inj; A.gate = K.gate; A.mixed = K.mixed;
            A.y = qr_alloc((size_t) K.ly[0].qkvz.N + 2 * QR_HVL);
            A.conv = K.conv; A.fo = K.fo; A.qg = K.qg; A.kr = K.kr; A.vr = K.vr; A.ao = K.ao; A.part = K.part;
            A.q16 = qr_alloc_h((size_t) QR_HQL * HD);
            A.fl_pm = qr_alloc((size_t) QR_HQL * Q4_FL_NS);
            A.fl_pl = qr_alloc((size_t) QR_HQL * Q4_FL_NS);
            A.fl_pacc = qr_alloc((size_t) QR_HQL * Q4_FL_NS * HD);
            A.logits_r = K.logits_r;
            A.g = qr_alloc(CY_ACT); A.u = qr_alloc(CY_ACT);
            A.yd = qr_alloc((size_t) (NE_USED + 1) * D);
            A.sg = K.sg; A.emb = K.emb; A.key = K.key; A.val = K.val; A.logits = K.logits;
            A.best_v = qr_alloc(Q.ncu + 1);
            QR_CHECK(hipMalloc(&A.best_i, (Q.ncu + 1) * sizeof(int)));
            QR_CHECK(qz_xalloc((void **) &A.xin_mine, 2 * D * sizeof(float), c, "qwen4 xin"));
            QR_CHECK(qz_xalloc((void **) &A.xflag_mine, 64, c, "qwen4 xflag"));
            QR_CHECK(hipMalloc(&A.xseq, 4)); QR_CHECK(hipMemset(A.xseq, 0, 4));
            QR_CHECK(hipMalloc(&A.xerr, 8 * sizeof(int))); QR_CHECK(hipMemset(A.xerr, 0, 8 * sizeof(int)));
            A.card = c; A.eps = hp.eps; A.rope_base = hp.rope_base; A.escale = hp.expert_scale;
            A.dbg.blk = qr_alloc((size_t) NL * 2 * D); A.dbg.comb = qr_alloc((size_t) NL * 2 * HCD);
            QR_CHECK(hipMalloc(&A.dbg.ids, NL * NE_USED * sizeof(int)));
            A.dbg.head = qr_alloc(D); A.dbg.mix = qr_alloc((size_t) NL * 2 * D);
            QR_CHECK(hipMalloc(&Q.bst, sizeof(qz_barrier_state)));
            QR_CHECK(hipMalloc(&Q.d, sizeof(q4c_args)));
        }
        for (int c = 0; c < 2; c++) {
            Y[c].h.xin_px = Y[1 - c].h.xin_mine;
            Y[c].h.xflag_px = Y[1 - c].h.xflag_mine;
        }
        for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipMemcpy(Y[c].d, &Y[c].h, sizeof(q4c_args), hipMemcpyHostToDevice)); }
        fprintf(stderr, "qwen4 m2b: cycle grids %d / %d blocks of %d\n", Y[0].ncu, Y[1].ncu, CY_T);
        return true;
    }

    int run_prompt(const int32_t * prompt, int n) { return run_prompt_as<q4c_engine>(prompt, n); }
    void fetch_logits() {
        last_logits.resize((size_t) 2 * nvl);
        for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipMemcpy(last_logits.data() + (size_t) c * nvl, C[c].logits, (size_t) nvl * 4, hipMemcpyDeviceToHost)); }
    }
    int step(int tok, int pos) {
        toks.push_back(tok);
        q4c_rows rows;
        {
            const int n = (int) toks.size();
            q40_ple_rows(tok, n >= 2 ? toks[n - 2] : -1, n >= 3 ? toks[n - 3] : -1, hp, rows.r);
        }
        const int dbg = dump.on ? 1 : 0;
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipMemsetAsync(Y[c].bst, 0, sizeof(qz_barrier_state), 0));
            hipLaunchKernelGGL(q4_cycle, dim3(Y[c].ncu), dim3(CY_T), 0, 0, Y[c].bst, (const q4c_args *) Y[c].d, tok, pos, rows, dbg);
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
        }
        float bv[2]; int bi[2];
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipMemcpy(&bv[c], Y[c].h.best_v, 4, hipMemcpyDeviceToHost));
            QR_CHECK(hipMemcpy(&bi[c], Y[c].h.best_i, 4, hipMemcpyDeviceToHost));
        }
        const int best = bv[1] > bv[0] ? bi[1] : bi[0];
        if (dump.on) {
            on(0);
            const q4c_dbg & G = Y[0].h.dbg;
            for (int il = 0; il < NL; il++) {
                if (il == PLE_LAYER) dump.addf("ple_embd", 0, C[0].emb, {PLE_HEADS * PLE_DIM});
                dump.addf(nm(C[0].ly[il].recr ? "linear_attn_out" : "attn_output", il), 0, G.blk + (size_t) il * 2 * D, {D});
                dump.addf(nm("hc_mixed", il), 0, G.mix + (size_t) il * 2 * D, {D});
                dump.addf(nm("hc_mixed", il), 1, G.mix + ((size_t) il * 2 + 1) * D, {D});
                dump.addf(nm("hc_combine", il), 0, G.comb + (size_t) il * 2 * HCD, {HC, D});
                dump.addi(nm("ffn_moe_topk", il), 0, G.ids + il * NE_USED, NE_USED);
                dump.addf(nm("ffn_out", il), 0, G.blk + ((size_t) il * 2 + 1) * D, {D});
                dump.addf(nm("l_last", il), 0, G.comb + ((size_t) il * 2 + 1) * HCD, {HC, D});
            }
            dump.addf("result_norm", 0, G.head, {D});
        }
        if (dump.on) {
            last_logits.resize((size_t) 2 * nvl);
            for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipMemcpy(last_logits.data() + (size_t) c * nvl, C[c].logits, (size_t) nvl * 4, hipMemcpyDeviceToHost)); }
            dump.addh("result_output", 0, last_logits.data(), {2 * (int64_t) nvl});
        }
        return best;
    }
};

extern "C" int qz_qwen4_m2b_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir) {
    return qr_drive<q4c_engine>(model, prompt, n, n_gen, gen, dump_dir, "m2b");
}
