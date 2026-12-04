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
    qsa_layer index;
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
    int8_t * aq8k; float * as8k;
    __half * q16;
    float * fl_pm, * fl_pl, * fl_pacc;
    float * index_q, * index_scores;
    uint8_t * index_keep;
    int * index_list;     // decode gather: [0] kept pools, [1..] the pools (qsa_compact)
    int index_gather;     // QZ_QWEN4_GATHER (default on)
    float * logits_r, * g, * u, * yd, * sg, * emb, * key, * val, * logits;
    float * best_v; int * best_i;     // [grid] per block, then [0] the card's
    qw mtp_eh;
    const float * mtp_enorm, * mtp_hnorm, * mtp_hidden;
    float * recurrent, * rollback;
    // exchange
    float * xin_mine, * xin_px;
    unsigned int * xflag_mine, * xflag_px, * xseq;
    int * xerr;
    int card;
    float eps, rope_base, escale;
    q4c_dbg dbg;
};

struct q4c_rows { int r[PLE_HEADS]; };
struct q4c_batch {
    int tok[2];
    q4c_rows rows[2];
};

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
        const float id = am > 0.f ? 127.f / am : 0.f;
        if (i < n) {
            aq[i] = (int8_t) qz_q8_code(x, id);
            if ((threadIdx.x & 31) == 0) as[i / 32] = qz_q8_scale(d);
        }
    }
    __syncthreads();
}

// ---- Fast coalesced Q8_0 GEMVs for K in {256, 2048, 8192} (16B/lane, low VGPR) ----
template <int K_C>
__device__ __forceinline__ float cy_dot_wide(const qw & W, int64_t prow, const int8_t * aq, const float * as, int lane) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                       ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
    const int k32 = lane >> 1;
    const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_sptr((const char *) W.v) + rb * W.ldv), (short) 0, K_C, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_sptr(W.s) + rb * (K_C / 32)), (short) 0, K_C / 16, 0x00027000);
    float acc_lo = 0.f, acc_hi = 0.f;
    #pragma unroll 1
    for (int c = 0; c < K_C / 1024; c += 2) {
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

// Two-row K=2048 dot in the same matrix W: 4 chunks in flight at once, shared LDS activation read
__device__ __forceinline__ void cy_dot_2k_2row(
        const qw & W, int64_t r0, int64_t r1, const int8_t * aq, const float * as, int lane, float & out1, float & out2) {
    const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r0) |
                        ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) r0 >> 32)) << 32);
    const int64_t rb1 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r1) |
                        ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) r1 >> 32)) << 32);
    const int k32 = lane >> 1;
    const char * vb = qz_sptr((const char *) W.v);
    const __half * sb = qz_sptr(W.s);
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb0 * W.ldv), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb0 * 64), (short) 0, 128, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb1 * W.ldv), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs2 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb1 * 64), (short) 0, 128, 0x00027000);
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
    } else if constexpr (K_C == 4096 || K_C == 8192) {
        return cy_dot_wide<K_C>(W, prow, aq, as, lane);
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
    const int gw = (threadIdx.x >> 6) * gridDim.x + blockIdx.x, nw = gridDim.x * CY_W;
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

template <class OUT>
__device__ __forceinline__ void cy_gemv_2k_paired(const qw & W, int n, const int8_t * aq, const float * as, OUT out) {
    const int lane = threadIdx.x & 63;
    const int gw = (threadIdx.x >> 6) * gridDim.x + blockIdx.x, nw = gridDim.x * CY_W;
    int r = gw;
    for (; r + nw < n; r += 2 * nw) {
        float v0, v1;
        cy_dot_2k_2row(W, r, r + nw, aq, as, lane, v0, v1);
        if (lane == 0) { out(r, v0); out(r + nw, v1); }
    }
    if (r < n) {
        const float v0 = cy_dot_k<2048>(W, r, aq, as, lane);
        if (lane == 0) out(r, v0);
    }
}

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
        int pos, __half * buf, __half * pw, int tid, int ns, const uint8_t * keep, const int * glist = nullptr) {
    const int sp = blockIdx.x;
    if (sp >= ns) return;
    __builtin_amdgcn_s_dcache_inv();
    const int w = tid >> 6, lane = tid & 63;
    const int plim = pos + 1;
    // With glist (QSA past the dense limit) the tiles run over the selected positions only:
    // the kept pools' 4 positions each, in order, then the incomplete trailing pool.
    const int nkp = glist ? glist[0] : 0, c4 = glist ? plim / CRATIO * CRATIO : 0;
    const int npv = glist ? nkp * CRATIO + (plim - c4) : plim;
#define CY_GPOS(i_) (glist ? ((i_) < nkp * CRATIO ? glist[1 + ((i_) >> 2)] * CRATIO + ((i_) & 3) : c4 + (i_) - nkp * CRATIO) : (i_))
    const int ntile = (npv + Q4_FL_TP - 1) / Q4_FL_TP;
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
            const __half * src_ = kv_k + (size_t) CY_GPOS(min((tl_) * Q4_FL_TP + kp, npv - 1)) * HD + kc * 8; \
            rk0 = *(const cy_v4 *) (src_); rk1 = *(const cy_v4 *) (src_ + 64); \
            rk2 = *(const cy_v4 *) (src_ + 128); rk3 = *(const cy_v4 *) (src_ + 192); } while (0)
#define CY_STORE_K() do { \
            __half * dst_ = buf + kp * HD; const int x_ = kp & 7; \
            *(cy_v4 *) (dst_ + (((kc +  0) ^ x_) * 8)) = rk0; *(cy_v4 *) (dst_ + (((kc +  8) ^ x_) * 8)) = rk1; \
            *(cy_v4 *) (dst_ + (((kc + 16) ^ x_) * 8)) = rk2; *(cy_v4 *) (dst_ + (((kc + 24) ^ x_) * 8)) = rk3; } while (0)
#define CY_LOAD_V(tl_) do { \
            const int p_ = (tl_) * Q4_FL_TP + 2 * vk; \
            const __half * s0_ = kv_v + (size_t) CY_GPOS(min(p_, npv - 1)) * HD + vc * 8; \
            const __half * s1_ = kv_v + (size_t) CY_GPOS(min(p_ + 1, npv - 1)) * HD + vc * 8; \
            rv0 = *(const cy_v4 *) (s0_); rv1 = *(const cy_v4 *) (s1_); \
            rv2 = *(const cy_v4 *) (s0_ + 128); rv3 = *(const cy_v4 *) (s1_ + 128); } while (0)
#define CY_STORE_V(tl_) do { \
            const int p_ = (tl_) * Q4_FL_TP + 2 * vk; \
            const unsigned int m0_ = p_ < npv ? ~0u : 0u, m1_ = p_ + 1 < npv ? ~0u : 0u; \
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
            const int pool = p / CRATIO;
            const bool visible = glist ? p < npv : p < plim && (!keep || pool >= plim / CRATIO || keep[pool]);
            const float s = visible ? (s0 + s1) * SC : Q4_FBIG;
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
#undef CY_GPOS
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

// Inline coalesced 32-block 8-wave GDN step (256 active waves, only 16 state VGPRs!)
struct cy_gdn_sm { float q[SS], k[SS], part[CY_W][64], dl[64], beta, dec; };
__device__ __forceinline__ void cy_gdn_step(
        const q4c_layer & L, const float * __restrict__ conv, const float * __restrict__ y,
        float * __restrict__ fo, float eps, cy_gdn_sm * g, int tid) {
    constexpr int NQ = QR_CCHL + QR_HVL * SS;
    if (blockIdx.x >= 2 * QR_HVL) return;
    const int wave = tid >> 6, lane = tid & 63;
    const int j = blockIdx.x >> 1, half = blockIdx.x & 1, kh = j % QR_HKL;
    const int col = half * 64 + lane;
    float s[16];
    float * st = L.gdn_state + (size_t) j * SS * SS + (size_t) wave * 16 * SS + col;
    #pragma unroll
    for (int i = 0; i < 16; i++) s[i] = __builtin_nontemporal_load(st + i * SS);
    if (wave == 0) {
        const float q0 = conv[kh * SS + lane], q1 = conv[kh * SS + 64 + lane];
        const float qi = 1.f / sqrtf(qr_wsum(q0 * q0 + q1 * q1) + eps);
        g->q[lane] = q0 * qi; g->q[64 + lane] = q1 * qi;
    } else if (wave == 1) {
        const float k0 = conv[QR_HKL * SS + kh * SS + lane], k1 = conv[QR_HKL * SS + kh * SS + 64 + lane];
        const float ki = 1.f / sqrtf(qr_wsum(k0 * k0 + k1 * k1) + eps);
        g->k[lane] = k0 * ki; g->k[64 + lane] = k1 * ki;
    } else if (wave == 2 && lane == 0) {
        g->beta = qr_sigm(y[NQ + j]);
        const float a = y[NQ + QR_HVL + j] + L.dt[j];
        const float sp = a > 20.f ? a : log1pf(expf(a));
        g->dec = expf(sp * L.a[j]);
    }
    __syncthreads();
    {
        const float dec = g->dec;
        float sk = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] *= dec;
            sk = __builtin_fmaf(s[i], g->k[wave * 16 + i], sk);
        }
        g->part[wave][lane] = sk;
    }
    __syncthreads();
    if (wave == 0) {
        float sk = 0.f;
        #pragma unroll
        for (int w = 0; w < CY_W; w++) sk += g->part[w][lane];
        const float v = conv[2 * QR_HKL * SS + j * SS + col];
        g->dl[lane] = (v - sk) * g->beta;
    }
    __syncthreads();
    {
        const float dl = g->dl[lane];
        float o = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] = __builtin_fmaf(g->k[wave * 16 + i], dl, s[i]);
            o = __builtin_fmaf(s[i], g->q[wave * 16 + i], o);
            __builtin_nontemporal_store(s[i], st + i * SS);
        }
        g->part[wave][lane] = o;
    }
    __syncthreads();
    if (wave == 0) {
        float o = 0.f;
        #pragma unroll
        for (int w = 0; w < CY_W; w++) o += g->part[w][lane];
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

// Single-row decode, a two-row layer-major verifier, and the nextn block use
// the same attention, expert and GatedResidual arithmetic.
template <int T, bool DRAFT = false>
__global__ void __launch_bounds__(CY_T) q4_cycle(qz_barrier_state * bst, const q4c_args * Ap,
                                                q4c_batch batch, int pos0, int dbg) {
    constexpr int layers = DRAFT ? 1 : NL;
    static_assert(!DRAFT || T == 1);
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
        qsa_sort<CY_T>::storage_type index_sort;
        qsa_radix_storage<CY_T> index_radix;
    } sm;
    int8_t * const s_aq = sm.w.aq;
    float * const s_as = sm.w.as;
    float * const s_mix = sm.w.mix;
    __shared__ float s_red[CY_W];
    __shared__ float s_red4[CY_W][HC];
    __shared__ float s_inv[HC], s_g[HC];
    __shared__ float s_wts[NE_USED];
    __shared__ int s_ids[NE_USED];
    const int tid = threadIdx.x, nb = gridDim.x, wave = tid >> 6, lane = tid & 63;
    int kb = 0;
    auto bar = [&]() { qz_grid_barrier(bst, ++kb); };
    unsigned int xs = *(volatile unsigned int *) Ap[0].xseq;

    if constexpr (DRAFT) {
        const auto & A = Ap[0];
        const int tok = batch.tok[0];
        for (int i = cy_gt(); i < D; i += nb * CY_T)
            A.emb[i] = (float) A.emb_v[(int64_t) tok * A.emb_ld + i] * __half2float(A.emb_s[(int64_t) tok * (D / 32) + i / 32]);
        bar();
        float es = 0.f;
        for (int i = tid; i < D; i += CY_T) es += A.emb[i] * A.emb[i];
        const float ei = 1.f / sqrtf(cy_bsum(es, s_red) / D + A.eps);
        for (int h = 0; h < HC; ++h) {
            const float * hidden = A.mtp_hidden + h * D;
            const float * norm = A.mtp_hnorm + h * D;
            float hs = 0.f;
            for (int i = tid; i < D; i += CY_T) hs += hidden[i] * hidden[i];
            const float hi = 1.f / sqrtf(cy_bsum(hs, s_red) / D + A.eps);
            cy_quant(2 * D, s_aq, s_as, [&](int i) {
                return i < D ? A.emb[i] * ei * A.mtp_enorm[i] : hidden[i - D] * hi * norm[i - D];
            });
            cy_gemv_k<2 * D>(A.mtp_eh, D, s_aq, s_as, CY_ID, [&](int i, float v) { A.R[h * D + i] = v; });
        }
    } else {
        for (int row = 0; row < T; ++row) {
            const auto & A = Ap[row];
            const int tok = batch.tok[row];
            for (int i = cy_gt(); i < D; i += nb * CY_T) {
                const float v = (float) A.emb_v[(int64_t) tok * A.emb_ld + i] * __half2float(A.emb_s[(int64_t) tok * (D / 32) + i / 32]);
                #pragma unroll
                for (int h = 0; h < HC; ++h) A.R[h * D + i] = v;
            }
        }
    }
    bar();

    auto phase = [&](const q4c_args & A, int row, int sub_i) {
        const int pos = pos0 + row;
        const q4c_rows & rows = batch.rows[row];
        const float eps = A.eps;
        // ---- GatedResidual mix: phase 1 (4-block parallel pre-quantized A.aq8k/A.as8k on 79/81 calls -> 16B L2 load + 4+1 hc_di),
        // phase 2 fused with mix3 (1-wave float4+DPP quant of HCR + 128B-contiguous AUX=3 hc_up -> A.mixed[D]).
        auto mix12 = [&](const float * nw, const qw & di, const qw & up, bool has_inj, bool pre_quant) {
            {
                const int base = wave * 1024 + lane * 16;
                const int k32 = lane >> 1;
                uint4 qa;
                float sa;
                if (pre_quant) {
                    qa = *(const uint4 *) (A.aq8k + base);
                    sa = A.as8k[wave * 32 + k32];
                } else {
                    const int stream = wave >> 1;
                    const float4 * rp = (const float4 *) (A.R + base);
                    const float4 * np = (const float4 *) (nw + base);
                    float4 r0 = rp[0], r1 = rp[1], r2 = rp[2], r3 = rp[3];
                    float ss = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w
                             + r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w
                             + r2.x * r2.x + r2.y * r2.y + r2.z * r2.z + r2.w * r2.w
                             + r3.x * r3.x + r3.y * r3.y + r3.z * r3.z + r3.w * r3.w;
                    ss = qr_wsum(ss);
                    if (lane == 0) s_red[wave] = ss;
                    __syncthreads();
                    const float iv = rsqrtf((s_red[stream * 2] + s_red[stream * 2 + 1]) / D + eps);
                    if (blockIdx.x == 0 && tid < HC) {
                        A.inv[tid] = rsqrtf((s_red[tid * 2] + s_red[tid * 2 + 1]) / D + eps);
                    }
                    const float4 n0 = np[0], n1 = np[1], n2 = np[2], n3 = np[3];
                    r0.x *= iv * n0.x; r0.y *= iv * n0.y; r0.z *= iv * n0.z; r0.w *= iv * n0.w;
                    r1.x *= iv * n1.x; r1.y *= iv * n1.y; r1.z *= iv * n1.z; r1.w *= iv * n1.w;
                    r2.x *= iv * n2.x; r2.y *= iv * n2.y; r2.z *= iv * n2.z; r2.w *= iv * n2.w;
                    r3.x *= iv * n3.x; r3.y *= iv * n3.y; r3.z *= iv * n3.z; r3.w *= iv * n3.w;
                    float am = fmaxf(fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w))),
                                     fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w))));
                    am = fmaxf(am, fmaxf(fmaxf(fmaxf(fabsf(r2.x), fabsf(r2.y)), fmaxf(fabsf(r2.z), fabsf(r2.w))),
                                         fmaxf(fmaxf(fabsf(r3.x), fabsf(r3.y)), fmaxf(fabsf(r3.z), fabsf(r3.w)))));
                    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
                    const float d = am / 127.f;
                    const float id = am > 0.f ? 127.f / am : 0.f;
                    sa = qz_q8_scale(d);
                    auto pk4 = [&](float4 v) -> unsigned int {
                        return ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
                             | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
                             | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
                             | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
                    };
                    qa = make_uint4(pk4(r0), pk4(r1), pk4(r2), pk4(r3));
                    __syncthreads();
                }
                const unsigned int voff = (unsigned int) base;
                const unsigned int soff = (unsigned int) ((wave * 32 + k32) * 2);
                const char * dv_base = qz_sptr((const char *) di.v);
                const __half * ds_base = qz_sptr(di.s);
                const int64_t ldv = di.ldv;
                // Branchless 4 rows in flight back-to-back + overlapped 5th row (b+240), reduced in 1 sync!
                {
                    const int b = blockIdx.x;
                    const int nlim = di.N - 1;
                    qz_v4u w[4];
                    unsigned short sh[4];
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const int rk = b + k * nb;
                        const int rkc = rk <= nlim ? rk : nlim;
                        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) rkc);
                        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dv_base + rb * ldv), (short) 0, HCD, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (ds_base + rb * 256), (short) 0, 512, 0x00027000);
                        w[k]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                        sh[k] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
                    }
                    const int r4 = b + 4 * nb;
                    qz_v4u w4;
                    unsigned short sh4 = 0;
                    if (r4 < di.N) {
                        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r4);
                        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dv_base + rb * ldv), (short) 0, HCD, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (ds_base + rb * 256), (short) 0, 512, 0x00027000);
                        w4  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                        sh4 = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
                    }
                    asm volatile ("" : "+v"(w[0].x) : "v"(w[3].w), "v"(sh[3]));
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int dt = 0;
                        DOT4(dt, w[k].x, qa.x); DOT4(dt, w[k].y, qa.y); DOT4(dt, w[k].z, qa.z); DOT4(dt, w[k].w, qa.w);
                        dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
                        const float acc = qz_wsum_even32_exact((float) dt * __half2float(__ushort_as_half(sh[k])) * sa);
                        if (lane == 0) s_red4[wave][k] = acc;
                    }
                    if (r4 < di.N) {
                        int dt = 0;
                        DOT4(dt, w4.x, qa.x); DOT4(dt, w4.y, qa.y); DOT4(dt, w4.z, qa.z); DOT4(dt, w4.w, qa.w);
                        dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
                        const float acc4 = qz_wsum_even32_exact((float) dt * __half2float(__ushort_as_half(sh4)) * sa);
                        if (lane == 0) s_red[wave] = acc4;
                    }
                    __syncthreads();
                    if (tid < 4) {
                        const int rk = b + tid * nb;
                        if (rk < di.N) {
                            float s = 0.f;
                            #pragma unroll
                            for (int wv = 0; wv < CY_W; wv++) s += s_red4[wv][tid];
                            A.li[rk] = s;
                        }
                    } else if (tid == 4 && r4 < di.N) {
                        float s = 0.f;
                        #pragma unroll
                        for (int wv = 0; wv < CY_W; wv++) s += s_red[wv];
                        A.li[r4] = s;
                    }
                }
            }
            bar();
            // 1-wave float4+DPP quant of HCR=256 (1 single sync instead of 3!)
            if (wave == 0) {
                const float4 li4 = ((const float4 *) A.li)[lane];
                const float x0 = qr_silu(li4.x * (1.f / HC)), x1 = qr_silu(li4.y * (1.f / HC));
                const float x2 = qr_silu(li4.z * (1.f / HC)), x3 = qr_silu(li4.w * (1.f / HC));
                float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
                am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
                am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.f;
                const float id = am > 0.f ? 127.f / am : 0.f;
                ((unsigned int *) s_aq)[lane] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                              | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                              | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                              | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
                if ((lane & 7) == 0) s_as[lane >> 3] = qz_q8_scale(d);
                if (lane < HC) {
                    s_inv[lane] = A.inv[lane];
                    if (has_inj && blockIdx.x == 0) A.inj[lane] = A.li[HCR + lane] * (1.f / HC);
                }
            }
            __syncthreads();
            // Fused hc_up + mix3: 8 dims/wave (1 single round!), 128B-contiguous AUX=3 loads (li*16, +128) + DPP
            {
                const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
                const int gw = wave * nb + blockIdx.x, nw_g = nb * CY_W;
                const uint4 a0 = *(const uint4 *) (s_aq + li * 16);
                const uint4 a1 = *(const uint4 *) (s_aq + 128 + li * 16);
                const float sa0 = s_as[k32], sa1 = s_as[4 + k32];
                const char * uv_base = qz_sptr((const char *) up.v);
                const __half * us_base = qz_sptr(up.s);
                const int64_t uldv = up.ldv;
                const unsigned int voff = (unsigned int) (sub * (int) uldv + li * 16);
                const unsigned int soff = (unsigned int) ((sub * 8 + k32) * 2);
                const unsigned int vlim = (unsigned int) (8 * uldv);
                for (int d0 = gw * 8; d0 < D; d0 += nw_g * 8) {
                    const int d = d0 + sub;
                    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
                    float gv[HC];
                    #pragma unroll
                    for (int c0 = 0; c0 < HC; c0 += 2) {
                        const int64_t p0 = (int64_t) c0 * D + db, p1 = (int64_t) (c0 + 1) * D + db;
                        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p0 * uldv), (short) 0, vlim, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p0 * 8), (short) 0, 128, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p1 * uldv), (short) 0, vlim, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p1 * 8), (short) 0, 128, 0x00027000);
                        qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
                        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff + 128u, 0, 3));
                        const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 3);
                        const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff + 8u, 0, 3);
                        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
                        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff + 128u, 0, 3));
                        const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3);
                        const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff + 8u, 0, 3);
                        asm volatile ("" : "+v"(w0a.x) : "v"(w1b.w), "v"(sh1b));
                        int dt0a = 0, dt0b = 0, dt1a = 0, dt1b = 0;
                        DOT4(dt0a, w0a.x, a0.x); DOT4(dt0a, w0a.y, a0.y); DOT4(dt0a, w0a.z, a0.z); DOT4(dt0a, w0a.w, a0.w);
                        DOT4(dt0b, w0b.x, a1.x); DOT4(dt0b, w0b.y, a1.y); DOT4(dt0b, w0b.z, a1.z); DOT4(dt0b, w0b.w, a1.w);
                        DOT4(dt1a, w1a.x, a0.x); DOT4(dt1a, w1a.y, a0.y); DOT4(dt1a, w1a.z, a0.z); DOT4(dt1a, w1a.w, a0.w);
                        DOT4(dt1b, w1b.x, a1.x); DOT4(dt1b, w1b.y, a1.y); DOT4(dt1b, w1b.z, a1.z); DOT4(dt1b, w1b.w, a1.w);
                        dt0a += __builtin_amdgcn_update_dpp(0, dt0a, 0xB1, 0xF, 0xF, true);
                        dt0b += __builtin_amdgcn_update_dpp(0, dt0b, 0xB1, 0xF, 0xF, true);
                        dt1a += __builtin_amdgcn_update_dpp(0, dt1a, 0xB1, 0xF, 0xF, true);
                        dt1b += __builtin_amdgcn_update_dpp(0, dt1b, 0xB1, 0xF, 0xF, true);
                        float g0 = (li & 1) == 0 ? ((float) dt0a * __half2float(__ushort_as_half(sh0a)) * sa0
                                                  + (float) dt0b * __half2float(__ushort_as_half(sh0b)) * sa1) : 0.f;
                        float g1 = (li & 1) == 0 ? ((float) dt1a * __half2float(__ushort_as_half(sh1a)) * sa0
                                                  + (float) dt1b * __half2float(__ushort_as_half(sh1b)) * sa1) : 0.f;
                        g0 += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g0), 0x4E, 0xF, 0xF, true));
                        g0 += __shfl_xor(g0, 4, 8);
                        g1 += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g1), 0x4E, 0xF, 0xF, true));
                        g1 += __shfl_xor(g1, 4, 8);
                        gv[c0] = g0; gv[c0 + 1] = g1;
                    }
                    if (li == 0 && d < D) {
                        float acc_m = 0.f;
                        #pragma unroll
                        for (int c = 0; c < HC; c++) {
                            const int64_t pc = (int64_t) c * D + d;
                            acc_m += (A.R[pc] * s_inv[c] * nw[pc]) * qr_sigm(gv[c]);
                        }
                        A.mixed[d] = acc_m * (1.f / HC);
                    }
                }
            }
            bar();
        };
        // phase 3, in every block: single-pass float4 load of A.mixed[D] -> optional s_mix + DPP Q8 quant into s_aq/s_as (1 sync!)
        auto mix3 = [&](bool need_smix) {
            const float4 v = ((const float4 *) A.mixed)[tid];
            if (need_smix) ((float4 *) s_mix)[tid] = v;
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.f;
            const float id = am > 0.f ? 127.f / am : 0.f;
            const unsigned int packed = ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
                                      | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
                                      | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
                                      | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
            ((unsigned int *) s_aq)[tid] = packed;
            if ((tid & 7) == 0) s_as[tid >> 3] = qz_q8_scale(d);
            __syncthreads();
        };
        auto dbg_mix = [&](int il, int slot) {
            if (dbg && blockIdx.x == 0) for (int i = tid; i < D; i += CY_T) A.dbg.mix[((size_t) il * 2 + slot) * D + i] = s_mix[i];
        };
        // the exchange after the partials were pushed (and a barrier): 4 blocks (1 per stream!) wait for peer,
        // do parallel float4 combine on their stream, compute A.inv[s], AND pre-quantize their stream into A.aq8k/A.as8k!
        auto exch_sum = [&](int il, int slot, const float * next_nw) {
            __threadfence_system();
            bar();
            if (blockIdx.x < HC) {
                const int s = blockIdx.x;
                if (tid == 0) {
                    if (s == 0) __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    cy_wait_flag(A, xs);
                }
                __syncthreads();
                __builtin_amdgcn_buffer_wbinvl1();
                const float inj_s = 2.f * qr_sigm(A.inj[s]);
                const float4 own = ((const float4 *) A.part)[tid];
                const float * px = A.xin_mine + (size_t) (xs & 1) * D + tid * 4;
                const float4 peer = make_float4(
                        __builtin_nontemporal_load(px + 0), __builtin_nontemporal_load(px + 1),
                        __builtin_nontemporal_load(px + 2), __builtin_nontemporal_load(px + 3));
                const float4 v = A.card == 0
                        ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
                        : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
                float4 r = ((const float4 *) (A.R + s * D))[tid];
                r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
                ((float4 *) (A.R + s * D))[tid] = r;
                if (dbg) {
                    ((float4 *) (A.dbg.comb + ((size_t) il * 2 + slot) * HCD + s * D))[tid] = r;
                    if (s == 0) ((float4 *) (A.dbg.blk + ((size_t) il * 2 + slot) * D))[tid] = v;
                }
                float ss = qr_wsum(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
                if (lane == 0) s_red[wave] = ss;
                __syncthreads();
                if (tid == 0) {
                    float tot = 0.f;
                    #pragma unroll
                    for (int wv = 0; wv < CY_W; wv++) tot += s_red[wv];
                    const float iv = rsqrtf(tot / D + eps);
                    s_inv[0] = iv;
                    A.inv[s] = iv;
                }
                if (next_nw) {
                    __syncthreads();
                    const float iv = s_inv[0];
                    const float4 nw4 = ((const float4 *) (next_nw + s * D))[tid];
                    const float x0 = r.x * iv * nw4.x, x1 = r.y * iv * nw4.y;
                    const float x2 = r.z * iv * nw4.z, x3 = r.w * iv * nw4.w;
                    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
                    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
                    am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.f;
                    const float id = am > 0.f ? 127.f / am : 0.f;
                    ((unsigned int *) (A.aq8k + s * D))[tid] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                             | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                             | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                             | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
                    if ((tid & 7) == 0) A.as8k[s * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
                }
            }
            bar();
        };
        auto push = [&](int d, float v) {
            A.part[d] = v;
            A.xin_px[(size_t) (xs & 1) * D + d] = v;
        };

        const bool is_head = (sub_i == 2 * layers);
        const int il = sub_i >> 1, slot = sub_i & 1;
        if (!DRAFT && !is_head && slot == 0 && il == PLE_LAYER) {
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

        // ---- unified GatedResidual mixer (emitted ONCE for attn, FFN, and head!)
        const q4c_layer & L = A.L[is_head ? 0 : il];
        const bool pre_q = sub_i > 0 && (DRAFT || sub_i != 2 * PLE_LAYER);
        mix12(is_head ? A.head_norm : L.hc_norm[slot],
              is_head ? A.head_down : L.hc_di[slot],
              is_head ? A.head_up   : L.hc_up[slot], !is_head, pre_q);
        const bool index = !is_head && slot == 0 && L.index.raw;
        mix3((!is_head && slot == 1) || index || dbg != 0);
        if (is_head) {
            if (dbg && blockIdx.x == 0)
                for (int i = tid; i < D; i += CY_T) A.dbg.head[i] = s_mix[i];
            if constexpr (T > 1) {
                if (blockIdx.x == 0) {
                    for (int i = tid; i < D; i += CY_T) A.aq8k[i] = s_aq[i];
                    if (tid < D / 32) A.as8k[tid] = s_as[tid];
                }
                bar();
            }
            return;
        }
        dbg_mix(il, slot);
        xs++;                              // this block's exchange: push() writes its parity
        if (slot == 0) {
        if (L.recr) {
            constexpr int NQ = QR_CCHL + QR_HVL * SS;
            // Paired 2-row qkvz (6144) + ba (32)
            cy_gemv_2k_paired(L.qkvz, NQ, s_aq, s_as, [&](int r, float v) { A.y[r] = v; });
            {
                const int gw = wave * nb + blockIdx.x;
                if (gw < 2 * QR_HVL) {
                    const float acc = cy_dot_k<D>(L.ba, gw, s_aq, s_as, lane);
                    if (lane == 0) A.y[NQ + gw] = acc;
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
            // Single-pass 16-head parallel float4 RMS norm + ssm_norm * sigmoid(z) + DPP Q8 quant (1 sync total!)
            {
                const int l32 = tid & 31;
                const float4 o  = ((const float4 *) A.fo)[tid];
                const float4 sn = ((const float4 *) L.ssm_norm)[l32];
                const float4 zv = ((const float4 *) (A.y + QR_CCHL))[tid];
                float ss_ = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
                ss_ += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(ss_), 0xB1, 0xF, 0xF, true));
                ss_ += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(ss_), 0x4E, 0xF, 0xF, true));
                ss_ += __shfl_xor(ss_, 4, 32);
                ss_ += __shfl_xor(ss_, 8, 32);
                ss_ += __shfl_xor(ss_, 16, 32);
                const float inv = rsqrtf(ss_ / SS + eps);
                const float x0 = o.x * inv * sn.x * qr_sigm(zv.x);
                const float x1 = o.y * inv * sn.y * qr_sigm(zv.y);
                const float x2 = o.z * inv * sn.z * qr_sigm(zv.z);
                const float x3 = o.w * inv * sn.w * qr_sigm(zv.w);
                float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
                am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
                am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.f;
                const float id = am > 0.f ? 127.f / am : 0.f;
                const unsigned int packed = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                          | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                          | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                          | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
                ((unsigned int *) s_aq)[tid] = packed;
                if ((tid & 7) == 0) s_as[tid >> 3] = qz_q8_scale(d);
                __syncthreads();
            }
            cy_gemv_2k_paired(L.ssm_out, D, s_aq, s_as, [&](int r, float v) { push(r, v); });
        } else {
            const bool sparse = index && pos >= QSA_FIRST;
            // Paired 2-row wq (4096) + wk (256) + wv (256)
            {
                constexpr int NQ_A = QR_HQL * 2 * HD;
                cy_gemv_2k_paired(L.wq, NQ_A, s_aq, s_as, [&](int r, float v) { A.qg[r] = v; });
                const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                for (int r = gw; r < 2 * HD; r += nw) {
                    const bool is_k = r < HD;
                    const float acc = cy_dot_k<D>(is_k ? L.wk : L.wv, is_k ? r : (r - HD), s_aq, s_as, lane);
                    if (lane == 0) { if (is_k) A.kr[r] = acc; else A.vr[r - HD] = acc; }
                }
                if (index) {
                    const int rows = sparse ? (NIDX + 1) * IDXD : IDXD;
                    for (int r = gw; r < rows; r += nw) {
                        const bool key = r < IDXD;
                        const float * weight = key ? L.index.wk + (size_t) r * D :
                                                    L.index.wq + (size_t) (r - IDXD) * D;
                        float acc = 0.f;
                        for (int i = lane; i < D; i += 64) acc = fmaf(weight[i], s_mix[i], acc);
                        acc = qr_wsum(acc);
                        if (lane == 0) {
                            if (key) L.index.raw[(size_t) pos * IDXD + r] = __float2half(acc);
                            else A.index_q[r - IDXD] = acc;
                        }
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
            const int complete = (pos + 1) / CRATIO;
            if (index && blockIdx.x == QR_HQL + 1) {
                if (wave < NIDX && sparse)
                    qsa_query(A.index_q + wave * IDXD, L.index.qnorm, pos, A.rope_base, eps);
                if (wave == NIDX && (pos + 1) % CRATIO == 0)
                    qsa_pool(L.index, complete - 1, A.rope_base, eps);
            }
            bar();
            if (sparse) {
                qsa_scores(L.index.pooled, A.index_q, A.index_scores, complete,
                           wave * nb + blockIdx.x, nb * CY_W);
                bar();
                if (blockIdx.x == 0) {
                    if (complete <= QSA_SHORT_POOLS)
                        qsa_select<CY_T>(A.index_scores, A.index_keep, complete, sm.index_sort);
                    else
                        qsa_select_large<CY_T>(A.index_scores, A.index_keep, complete, sm.index_radix);
                    if (A.index_gather) {
                        __syncthreads();
                        qsa_compact<CY_T>(A.index_keep, complete, A.index_list);
                    }
                }
                bar();
            }
            // Split-K flash-decoding across all 60 blocks (1 KV head x 60 splits, 1 Q head/wave)
            const int ns = nb < Q4_FL_NS ? nb : Q4_FL_NS;
            const bool gather = sparse && A.index_gather;
            cy_fl_flash(L.kc, L.vc, A.q16, A.fl_pm, A.fl_pl, A.fl_pacc, pos, sm.fl.buf, sm.fl.pw, tid, ns,
                        sparse ? A.index_keep : nullptr, gather ? A.index_list : nullptr);
            bar();
            // Reduce splits for each of the 8 Q heads (8 blocks, 256 threads)
            const int npv = gather ? A.index_list[0] * CRATIO + (pos + 1) % CRATIO : pos + 1;
            const int ntile = (npv + Q4_FL_TP - 1) / Q4_FL_TP;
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
            cy_gemv_2k_paired(L.wo, D, s_aq, s_as, [&](int r, float v) { push(r, v); });
        }
        } else {
            // ---- MoE FFN
            constexpr int FL = FFE / 2, FSL = FFS / 2;
            // F1: merged shared gate+up (256 paired rows!) + AUX=3 float4 router (256 rows) = 512 wave-tasks -> 1.07 rounds!
            {
                const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                for (int r = gw; r < FSL + NE; r += nw) {
                    if (r < FSL) {
                        float g_v, u_v;
                        cy_dot_2k_pair(L.gs, L.us, r, s_aq, s_as, lane, g_v, u_v);
                        if (lane == 0) { A.g[NE_USED * FL + r] = g_v; A.u[NE_USED * FL + r] = u_v; }
                    } else {
                        const int rr = r - FSL;
                        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) rr);
                        const __amdgpu_buffer_rsrc_t rbuf = __builtin_amdgcn_make_buffer_rsrc(
                                (void *) (qz_sptr((const char *) L.router) + rb * (D * 4)), (short) 0, D * 4, 0x00027000);
                        float acc = 0.f;
                        const float4 * xm = (const float4 *) s_mix;
                        #pragma unroll 1
                        for (int k = 0; k < D / 4; k += 128) {
                            const float4 w0 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, (unsigned int) ((k + lane) * 16), 0, 3));
                            const float4 w1 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, (unsigned int) ((k + 64 + lane) * 16), 0, 3));
                            const float4 x0 = xm[k + lane], x1 = xm[k + 64 + lane];
                            acc = __builtin_fmaf(w0.x, x0.x, acc); acc = __builtin_fmaf(w0.y, x0.y, acc);
                            acc = __builtin_fmaf(w0.z, x0.z, acc); acc = __builtin_fmaf(w0.w, x0.w, acc);
                            acc = __builtin_fmaf(w1.x, x1.x, acc); acc = __builtin_fmaf(w1.y, x1.y, acc);
                            acc = __builtin_fmaf(w1.z, x1.z, acc); acc = __builtin_fmaf(w1.w, x1.w, acc);
                        }
                        acc = qr_wsum(acc);
                        if (lane == 0) A.logits_r[rr] = acc;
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
                const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                for (int rr = gw; rr < NEG; rr += nw) {
                    const int64_t prow = (int64_t) s_ids[rr / FL] * FL + rr % FL;
                    float g_v, u_v;
                    cy_dot_2k_pair(L.ge, L.ue, prow, s_aq, s_as, lane, g_v, u_v);
                    if (lane == 0) { A.g[rr] = g_v; A.u[rr] = u_v; }
                }
            }
            bar();
            // F3+F4 fused: fast float4+DPP quant(CY_ACT) + 8 dims/wave 128B-contiguous AUX=3 loads (li*16, +128)
            {
                auto q4_act = [&](int idx4) {
                    const float4 gv = ((const float4 *) A.g)[idx4];
                    const float4 uv = ((const float4 *) A.u)[idx4];
                    const float x0 = qr_silu(gv.x) * uv.x, x1 = qr_silu(gv.y) * uv.y;
                    const float x2 = qr_silu(gv.z) * uv.z, x3 = qr_silu(gv.w) * uv.w;
                    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
                    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
                    am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.f;
                    const float id = am > 0.f ? 127.f / am : 0.f;
                    ((unsigned int *) s_aq)[idx4] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                  | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                  | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                  | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
                    if ((idx4 & 7) == 0) s_as[idx4 >> 3] = qz_q8_scale(d);
                };
                q4_act(tid);
                if (tid < (CY_ACT / 4 - CY_T)) q4_act(CY_T + tid);
                __syncthreads();
            }
            {
                const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
                const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                const float sg0 = A.sg[0];
                const char * dev_base = qz_sptr((const char *) L.de.v);
                const __half * des_base = qz_sptr(L.de.s);
                const int64_t deldv = L.de.ldv;
                const char * dsv_base = qz_sptr((const char *) L.ds.v);
                const __half * dss_base = qz_sptr(L.ds.s);
                const int64_t dsldv = L.ds.ldv;
                const unsigned int voff = (unsigned int) (sub * (int) deldv + li * 16);
                const unsigned int soff = (unsigned int) ((sub * 8 + k32) * 2);
                const unsigned int vlim = (unsigned int) (8 * deldv);
                for (int d0 = gw * 8; d0 < D; d0 += nw * 8) {
                    const int d = d0 + sub;
                    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
                    float acc = 0.f;
                    #pragma unroll 1
                    for (int k = 0; k < NE_USED; k += 2) {
                        const int eid0 = __builtin_amdgcn_readfirstlane(s_ids[k]);
                        const int eid1 = __builtin_amdgcn_readfirstlane(s_ids[k + 1]);
                        const int64_t p0 = (int64_t) eid0 * D + db;
                        const int64_t p1 = (int64_t) eid1 * D + db;
                        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + p0 * deldv), (short) 0, vlim, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p0 * 8), (short) 0, 128, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + p1 * deldv), (short) 0, vlim, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p1 * 8), (short) 0, 128, 0x00027000);
                        qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
                        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff + 128u, 0, 3));
                        const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 3);
                        const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff + 8u, 0, 3);
                        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
                        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff + 128u, 0, 3));
                        const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3);
                        const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff + 8u, 0, 3);
                        asm volatile ("" : "+v"(w0a.x) : "v"(w1b.w), "v"(sh1b));
                        {
                            const uint4 a0 = *(const uint4 *) (s_aq + k * FL + li * 16);
                            const uint4 a1 = *(const uint4 *) (s_aq + k * FL + 128 + li * 16);
                            const float sa0 = s_as[k * (FL / 32) + k32], sa1 = s_as[k * (FL / 32) + 4 + k32];
                            int dta = 0, dtb = 0;
                            DOT4(dta, w0a.x, a0.x); DOT4(dta, w0a.y, a0.y); DOT4(dta, w0a.z, a0.z); DOT4(dta, w0a.w, a0.w);
                            DOT4(dtb, w0b.x, a1.x); DOT4(dtb, w0b.y, a1.y); DOT4(dtb, w0b.z, a1.z); DOT4(dtb, w0b.w, a1.w);
                            dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                            dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
                            float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sh0a)) * sa0
                                                     + (float) dtb * __half2float(__ushort_as_half(sh0b)) * sa1) : 0.f;
                            v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
                            v += __shfl_xor(v, 4, 8);
                            acc += s_wts[k] * v;
                        }
                        {
                            const uint4 a0 = *(const uint4 *) (s_aq + (k + 1) * FL + li * 16);
                            const uint4 a1 = *(const uint4 *) (s_aq + (k + 1) * FL + 128 + li * 16);
                            const float sa0 = s_as[(k + 1) * (FL / 32) + k32], sa1 = s_as[(k + 1) * (FL / 32) + 4 + k32];
                            int dta = 0, dtb = 0;
                            DOT4(dta, w1a.x, a0.x); DOT4(dta, w1a.y, a0.y); DOT4(dta, w1a.z, a0.z); DOT4(dta, w1a.w, a0.w);
                            DOT4(dtb, w1b.x, a1.x); DOT4(dtb, w1b.y, a1.y); DOT4(dtb, w1b.z, a1.z); DOT4(dtb, w1b.w, a1.w);
                            dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                            dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
                            float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sh1a)) * sa0
                                                     + (float) dtb * __half2float(__ushort_as_half(sh1b)) * sa1) : 0.f;
                            v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
                            v += __shfl_xor(v, 4, 8);
                            acc += s_wts[k + 1] * v;
                        }
                    }
                    {
                        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dsv_base + db * dsldv), (short) 0, (unsigned int) (8 * dsldv), 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (dss_base + db * 8), (short) 0, 128, 0x00027000);
                        const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                        const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 128u, 0, 3));
                        const unsigned short sha = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
                        const unsigned short shb = __builtin_amdgcn_raw_buffer_load_b16(rs, soff + 8u, 0, 3);
                        const uint4 a0 = *(const uint4 *) (s_aq + NE_USED * FL + li * 16);
                        const uint4 a1 = *(const uint4 *) (s_aq + NE_USED * FL + 128 + li * 16);
                        const float sa0 = s_as[NE_USED * (FL / 32) + k32], sa1 = s_as[NE_USED * (FL / 32) + 4 + k32];
                        int dta = 0, dtb = 0;
                        DOT4(dta, w0.x, a0.x); DOT4(dta, w0.y, a0.y); DOT4(dta, w0.z, a0.z); DOT4(dta, w0.w, a0.w);
                        DOT4(dtb, w1.x, a1.x); DOT4(dtb, w1.y, a1.y); DOT4(dtb, w1.z, a1.z); DOT4(dtb, w1.w, a1.w);
                        dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                        dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
                        float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sha)) * sa0
                                                 + (float) dtb * __half2float(__ushort_as_half(shb)) * sa1) : 0.f;
                        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
                        v += __shfl_xor(v, 4, 8);
                        acc += sg0 * v;
                    }
                    if (li == 0 && d < D) push(d, acc);
                }
            }
        }
        const int next_sub = sub_i + 1;
        const float * next_nw = (!DRAFT && next_sub == 2 * PLE_LAYER) ? nullptr
                              : (next_sub == 2 * layers ? A.head_norm : A.L[next_sub >> 1].hc_norm[next_sub & 1]);
        exch_sum(il, slot, next_nw);
        if constexpr (T > 1) {
            if (row == 0 && slot == 0 && (L.recr || il == PLE_LAYER)) {
                if (L.recr) {
                    float * dst = A.rollback + (L.gdn_hist - A.recurrent);
                    for (int i = cy_gt(); i < QR_GDN_HIST + QR_GDN_STATE; i += nb * CY_T)
                        dst[i] = L.gdn_hist[i];
                }
                if (il == PLE_LAYER) {
                    float * dst = A.rollback + (A.ple_hist - A.recurrent);
                    for (int i = cy_gt(); i < QR_PLE_HIST; i += nb * CY_T)
                        dst[i] = A.ple_hist[i];
                }
                bar();
            }
        }
    };

    for (int sub_i = 0; sub_i <= 2 * layers; ++sub_i) {
        #pragma unroll 1
        for (int row = 0; row < T; ++row) phase(Ap[row], row, sub_i);
    }

    // The verifier shares each vocabulary weight load across both target rows.
    float bv[T]; int bi[T];
    #pragma unroll
    for (int row = 0; row < T; ++row) { bv[row] = -INFINITY; bi[row] = 0x7fffffff; }
    auto put = [&](int row, int r, float v) {
        Ap[row].logits[r] = v;
        if (v > bv[row] || (v == bv[row] && r < bi[row])) { bv[row] = v; bi[row] = r; }
    };
    if constexpr (T == 1) {
        cy_gemv_2k_paired(Ap[0].out_w, Ap[0].nvl, s_aq, s_as, [&](int r, float v) { put(0, r, v); });
    } else {
        for (int row = 0; row < T; ++row) {
            for (int i = tid; i < D; i += CY_T) s_aq[row * D + i] = Ap[row].aq8k[i];
            if (tid < D / 32) s_as[row * (D / 32) + tid] = Ap[row].as8k[tid];
        }
        __syncthreads();
        const int n = Ap[0].nvl;
        const qw & W = Ap[0].out_w;
        for (int r = wave * nb + blockIdx.x; r < n; r += nb * CY_W) {
            float v[T];
            qz_gemv_coal16_t<T, D>((const unsigned char *) s_aq, s_as, (const char *) W.v, W.s, n, r, lane, v);
            if (lane == 0)
                for (int row = 0; row < T; ++row) put(row, r, v[row]);
        }
    }

    __shared__ float s_bv[CY_W];
    __shared__ int s_bi[CY_W];
    for (int row = 0; row < T; ++row) {
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv[row], o, 64);
            const int oi = __shfl_xor(bi[row], o, 64);
            if (ov > bv[row] || (ov == bv[row] && oi < bi[row])) { bv[row] = ov; bi[row] = oi; }
        }
        if (lane == 0) { s_bv[wave] = bv[row]; s_bi[wave] = bi[row]; }
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < CY_W; w++)
                if (s_bv[w] > s_bv[0] || (s_bv[w] == s_bv[0] && s_bi[w] < s_bi[0])) {
                    s_bv[0] = s_bv[w]; s_bi[0] = s_bi[w];
                }
            Ap[row].best_v[1 + blockIdx.x] = s_bv[0];
            Ap[row].best_i[1 + blockIdx.x] = s_bi[0];
        }
        if (T > 1) __syncthreads();
    }
    bar();
    if (blockIdx.x == 0 && tid == 0) {
        for (int row = 0; row < T; ++row) {
            const auto & A = Ap[row];
            float v = A.best_v[1]; int i = A.best_i[1];
            for (int b = 2; b <= nb; ++b)
                if (A.best_v[b] > v || (A.best_v[b] == v && A.best_i[b] < i)) {
                    v = A.best_v[b]; i = A.best_i[b];
                }
            A.best_v[0] = v; A.best_i[0] = i + A.card * A.nvl;
        }
        *(volatile unsigned int *) Ap[0].xseq = xs;
    }
}

// ---- host: the bring-up engine's weights and state, one cycle launch per card per token
struct q4c_card {
    q4c_args h{}, second{};
    q4c_args * d = nullptr, * verify = nullptr, * draft = nullptr;
    qz_barrier_state * bst = nullptr;
    int ncu = 0;
};

struct q4c_engine : qr_engine {
    q4c_card Y[2];

    static void bind(q4c_layer & y, const qr_card & K, int il) {
        const qr_layer & l = K.ly[il];
        for (int b = 0; b < 2; b++) { y.hc_norm[b] = l.hc_norm[b]; y.hc_di[b] = l.hc_di[b]; y.hc_up[b] = l.hc_up[b]; }
        y.qkvz = l.qkvz; y.ba = l.ba; y.ssm_out = l.ssm_out;
        y.conv = l.conv; y.dt = l.dt; y.a = l.a; y.ssm_norm = l.ssm_norm;
        if (l.recr) { y.gdn_hist = K.gdn_hist[il]; y.gdn_state = K.gdn_state[il]; }
        y.wq = l.wq; y.wk = l.wk; y.wv = l.wv; y.wo = l.wo; y.qn = l.qn; y.kn = l.kn;
        y.kc = K.kc[il]; y.vc = K.vc[il]; y.index = l.index;
        y.router = l.router; y.sgw = l.sgw;
        y.ge = l.ge; y.ue = l.ue; y.de = l.de; y.gs = l.gs; y.us = l.us; y.ds = l.ds;
        y.recr = l.recr;
    }

    bool load(const char * model, const qz_gguf & g) {
        sparse_attention = capacity > QSA_FIRST;
        if (!qr_engine::load(model, g)) return false;
        for (int c = 0; c < 2; c++) {
            on(c);
            qr_card & K = C[c];
            q4c_card & Q = Y[c];
            q4c_args & A = Q.h;
            Q.ncu = qz_card_ncu(c);
            const qz_resident_kernel ks[] = {
                {(const void *) q4_cycle<1>, 0, "q4_cycle"},
                {(const void *) q4_cycle<2>, 0, "q4_verify"},
                {(const void *) q4_cycle<1, true>, 0, "q4_mtp"},
            };
            if (!qz_resident(K.dev, ks, use_mtp ? 3 : 1, Q.ncu, CY_T)) return false;
            for (int il = 0; il < NL; il++) bind(A.L[il], K, il);
            const qr_layer & lp = K.ly[PLE_LAYER];
            A.ple_key = lp.ple_key; A.ple_value = lp.ple_value;
            A.pnk = lp.pnk; A.pnq = lp.pnq; A.pnc = lp.pnc; A.pconv = lp.pconv;
            A.ple_hist = K.ple_hist;
            A.ple_v = K.ple_v; A.ple_s = K.ple_s; A.ple_ld = K.ple_ld;
            A.emb_v = K.emb_v; A.emb_s = K.emb_s; A.emb_ld = K.emb_ld;
            A.out_w = K.out_w; A.head_down = K.head_down; A.head_up = K.head_up; A.head_norm = K.head_norm;
            A.nvl = nvl;
            A.R = K.R; A.inv = alloc<float>(HC); A.li = K.li; A.inj = K.inj; A.gate = K.gate; A.mixed = K.mixed;
            A.y = alloc<float>((size_t) K.ly[0].qkvz.N + 2 * QR_HVL);
            A.conv = K.conv; A.fo = K.fo; A.qg = K.qg; A.kr = K.kr; A.vr = K.vr; A.ao = K.ao; A.part = K.part;
            A.aq8k = alloc<int8_t>(HCD, false);
            A.as8k = alloc<float>(HCD / 32);
            A.q16 = alloc<__half>((size_t) QR_HQL * HD);
            A.fl_pm = alloc<float>((size_t) QR_HQL * Q4_FL_NS);
            A.fl_pl = alloc<float>((size_t) QR_HQL * Q4_FL_NS);
            A.fl_pacc = alloc<float>((size_t) QR_HQL * Q4_FL_NS * HD);
            if (sparse_attention) {
                A.index_q = alloc<float>(NIDX * IDXD, false);
                A.index_scores = alloc<float>(capacity / CRATIO, false);
                A.index_keep = alloc<uint8_t>(capacity / CRATIO, false);
                A.index_list = alloc<int>(capacity / CRATIO + 1, false);
                A.index_gather = qz_env_int("QZ_QWEN4_GATHER", 1) != 0;
            }
            A.logits_r = K.logits_r;
            A.g = alloc<float>(CY_ACT); A.u = alloc<float>(CY_ACT);
            A.yd = alloc<float>((size_t) (NE_USED + 1) * D);
            A.sg = K.sg; A.emb = K.emb; A.key = K.key; A.val = K.val; A.logits = K.logits;
            A.best_v = alloc<float>(Q.ncu + 1);
            A.best_i = alloc<int>(Q.ncu + 1, false);
            A.xin_mine = mailbox<float>(2 * D * sizeof(float), c, "qwen4 xin");
            A.xflag_mine = mailbox<unsigned int>(64, c, "qwen4 xflag");
            A.xseq = alloc<unsigned int>(1);
            A.xerr = alloc<int>(8);
            A.card = c; A.eps = hp.eps; A.rope_base = hp.rope_base; A.escale = hp.expert_scale;
            A.dbg.blk = alloc<float>((size_t) NL * 2 * D); A.dbg.comb = alloc<float>((size_t) NL * 2 * HCD);
            A.dbg.ids = alloc<int>(NL * NE_USED, false);
            A.dbg.head = alloc<float>(D); A.dbg.mix = alloc<float>((size_t) NL * 2 * D);
            Q.bst = alloc<qz_barrier_state>(1, false);
            Q.d = alloc<q4c_args>(1, false);
            if (use_mtp) {
                A.recurrent = K.recurrent;
                A.rollback = alloc<float>(QR_RECURRENT, false);
                Q.second = A;
                Q.second.R = alloc<float>(HCD, false);
                Q.second.inv = alloc<float>(HC, false);
                Q.second.aq8k = alloc<int8_t>(HCD, false);
                Q.second.as8k = alloc<float>(HCD / 32, false);
                Q.second.logits = alloc<float>(nvl, false);
                Q.second.best_v = alloc<float>(Q.ncu + 1, false);
                Q.second.best_i = alloc<int>(Q.ncu + 1, false);
                Q.verify = alloc<q4c_args>(2, false);
                Q.draft = alloc<q4c_args>(1, false);
            }
        }
        for (int c = 0; c < 2; c++) {
            Y[c].h.xin_px = Y[1 - c].h.xin_mine;
            Y[c].h.xflag_px = Y[1 - c].h.xflag_mine;
        }
        for (int c = 0; c < 2; c++) {
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemcpy(Q.d, &Q.h, sizeof(q4c_args), hipMemcpyHostToDevice));
            if (!use_mtp) continue;
            Q.second.xin_px = Q.h.xin_px;
            Q.second.xflag_px = Q.h.xflag_px;
            QR_CHECK(hipMemcpy(Q.verify, &Q.h, sizeof(q4c_args), hipMemcpyHostToDevice));
            QR_CHECK(hipMemcpy(Q.verify + 1, &Q.second, sizeof(q4c_args), hipMemcpyHostToDevice));
            q4c_args M = Q.h;
            const auto & K = C[c];
            bind(M.L[0], K, MTP);
            M.R = alloc<float>(HCD, false);
            M.head_norm = K.mtp_head_norm;
            M.head_down = K.mtp_head_down;
            M.head_up = K.mtp_head_up;
            M.mtp_eh = K.mtp_eh;
            M.mtp_enorm = K.mtp_enorm;
            M.mtp_hnorm = K.mtp_hnorm;
            M.mtp_hidden = K.mtp_hidden;
            QR_CHECK(hipMemcpy(Q.draft, &M, sizeof(q4c_args), hipMemcpyHostToDevice));
        }
        fprintf(stderr, "qwen4 m2b: cycle grids %d / %d blocks of %d\n", Y[0].ncu, Y[1].ncu, CY_T);
        return true;
    }

    int run_prompt(const int32_t * prompt, int n) { return run_prompt_as<q4c_engine>(prompt, n); }
    void fetch_logits() {
        last_logits.resize((size_t) 2 * nvl);
        for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipMemcpy(last_logits.data() + (size_t) c * nvl, C[c].logits, (size_t) nvl * 4, hipMemcpyDeviceToHost)); }
    }
    template <int T, bool DRAFT = false>
    void launch(q4c_batch batch, int pos, int dbg = 0) {
        for (int c = 0; c < 2; c++) {
            on(c);
            auto & Q = Y[c];
            QR_CHECK(hipMemsetAsync(Q.bst, 0, sizeof(qz_barrier_state), 0));
            const q4c_args * args = DRAFT ? Q.draft : (T == 1 ? Q.d : Q.verify);
            hipLaunchKernelGGL((q4_cycle<T, DRAFT>), dim3(Q.ncu), dim3(CY_T), 0, 0, Q.bst, args, batch, pos, dbg);
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipDeviceSynchronize());
            qz_xerr_check(c, Y[c].h.xerr, (long long) pos);
        }
    }

    int best_token(int row = 0) {
        float bv[2]; int bi[2];
        for (int c = 0; c < 2; c++) {
            on(c);
            const auto & A = row == 0 ? Y[c].h : Y[c].second;
            QR_CHECK(hipMemcpy(&bv[c], A.best_v, sizeof(float), hipMemcpyDeviceToHost));
            QR_CHECK(hipMemcpy(&bi[c], A.best_i, sizeof(int), hipMemcpyDeviceToHost));
        }
        return bv[1] > bv[0] ? bi[1] : bi[0];
    }

    void verify(int anchor, int draft, int pos) {
        const int n = (int) toks.size();
        const int prev = n ? toks[n - 1] : -1;
        q4c_batch batch = {{anchor, draft}, {}};
        q40_ple_rows(anchor, prev, n >= 2 ? toks[n - 2] : -1, hp, batch.rows[0].r);
        q40_ple_rows(draft, anchor, prev, hp, batch.rows[1].r);
        launch<2>(batch, pos);
    }

    int step(int tok, int pos) {
        const int n = (int) toks.size();
        q4c_batch batch = {{tok, 0}, {}};
        q40_ple_rows(tok, n ? toks[n - 1] : -1, n >= 2 ? toks[n - 2] : -1, hp, batch.rows[0].r);
        toks.push_back(tok);
        launch<1>(batch, pos, dump.on ? 1 : 0);
        const int best = best_token();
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
