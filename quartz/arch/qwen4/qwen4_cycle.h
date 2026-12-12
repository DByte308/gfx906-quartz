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
constexpr int CY_ACT = NE_USED * (FFE / Q4_TP) + (FFS / Q4_TP);   // the experts' then the shared expert's activations
// The cross-card mailbox: the one-row kernels (step, MTP) exchange in [0, 2 D), the verify
// (q4_verify) past it. The fused MTP + verify pair runs back to back on each card with no
// host sync between them, so a card ahead could start the verify's first exchange while the
// other still reads the MTP's last one (the draft argmax at (xs & 1) * D): with shared
// regions it overwrote that read, and the two cards verified different drafts (a rare greedy
// divergence).
constexpr size_t Q4_XV_OFF = 2 * (size_t) D;
constexpr float Q4_FBIG = -1e30f;

__device__ __forceinline__ unsigned int cy_bf16_pack2(float a, float b) {
    const unsigned int ua = __float_as_uint(a), ub = __float_as_uint(b);
    const unsigned int ba = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
    const unsigned int bb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16;
    return (ba & 0xFFFFu) | (bb << 16);
}
__device__ __forceinline__ uint64_t cy_bf16_pack4(float4 v) {
    return (uint64_t) cy_bf16_pack2(v.x, v.y) | ((uint64_t) cy_bf16_pack2(v.z, v.w) << 32);
}
__device__ __forceinline__ float4 cy_bf16_unpack4(uint64_t u) {
    const unsigned int lo = (unsigned int) u, hi = (unsigned int) (u >> 32);
    return make_float4(
        __uint_as_float((lo & 0xFFFFu) << 16),
        __uint_as_float(lo & 0xFFFF0000u),
        __uint_as_float((hi & 0xFFFFu) << 16),
        __uint_as_float(hi & 0xFFFF0000u));
}
constexpr int Q4_TMAX = 8;   // verify rows: the host launches T = 2, 3, 4, and 8
constexpr int Q4_MTP_TMAX = 3;

struct q4c_layer {
    const float * hc_norm[2];
    qw hc_di[2], hc_up[2];
    qw qkvz, ba, ssm_out;
    const float * conv, * dt, * a, * ssm_norm;
    float * gdn_hist, * gdn_state;
    float * gdn_rep_y, * gdn_rep_conv, * gdn_rep_ba;
    qw wq, wk, wv, wo;
    const float * qn, * kn;
    __half * kc, * vc;
    int8_t * kc_q, * vc_q;
    __half * kc_s, * vc_s;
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
    float * ple_hist, * ple_pending;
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
    float * df_taps;
    const int * ptab;
    // exchange
    float * xin_mine, * xin_px;
    unsigned int * xflag_mine, * xflag_px, * xseq;
#if Q4_TP == 4
    float * xin_mine2, * xin_px2, * xin_mine3, * xin_px3;
    unsigned int * xflag_mine2, * xflag_px2, * xflag_mine3, * xflag_px3;
#endif
    int * xerr;
    int card;
#if Q4_PP == 2
    // 2x2 pipeline-parallel inter-pair handoff (stage 0: cards 0,1 -> stage 1: cards 2,3)
    int stage;
    float * pp_in_mine, * pp_in_dst;
    unsigned int * pp_flag_mine, * pp_flag_dst, * pp_seq;
#endif
    float eps, rope_base, escale;
    // images move the rope behind the arena: a decode position q ropes at q + rope_shift,
    // and a QSA pool of prompt rows ropes at the stored (t, y, x) (rope3, rope3_n rows;
    // pools past the prompt rope at their first member's q + rope_shift)
    int rope_shift = 0;
    const int * rope3 = nullptr;
    int rope3_n = 0;
    q4c_dbg dbg;
};

struct q4c_rows { int r[PLE_HEADS]; };
struct q4c_batch {
    int tok[Q4_TMAX];
    int pos[Q4_TMAX];
    q4c_rows rows[Q4_TMAX];
};

// The decode QSA rope positions: a query row is text, roped at pos + rope_shift on all
// three axes; a completed pool ropes at its first member's M-RoPE position - the stored
// (t, y, x) for prompt rows, q + rope_shift past them (as llama.cpp's new_pool_pos).
__device__ __forceinline__ void cy_qsa_query(const q4c_args & A, const qsa_layer & L, float * q, int pos) {
    const int r = pos + A.rope_shift;
    qsa_query(q, L.qnorm, r, r, r, A.rope_base, A.eps);
}
__device__ __forceinline__ void cy_qsa_pool(const q4c_args & A, const qsa_layer & L, int pool) {
    const int j = pool * CRATIO;
    if (A.rope3 && j < A.rope3_n) qsa_pool(L, pool, A.rope3[3 * j], A.rope3[3 * j + 1], A.rope3[3 * j + 2], A.rope_base, A.eps, A.ptab);
    else { const int r = j + A.rope_shift; qsa_pool(L, pool, r, r, r, A.rope_base, A.eps, A.ptab); }
}
struct q4c_mtp_cu {
    int tok[Q4_MTP_TMAX - 1];
    int pos[Q4_MTP_TMAX - 1];
    const float * hid[Q4_MTP_TMAX - 1];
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
    const int64_t ldv1 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) W1.ldv);
    const int64_t ldv2 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) W2.ldv);
    const int k32 = lane >> 1;
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) W1.v) + rb * ldv1), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr(W1.s) + rb * 64), (short) 0, 128, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (qz_sptr((const char *) W2.v) + rb * ldv2), (short) 0, 2048, 0x00027000);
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
    const int64_t ldv = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) W.ldv);
    const int k32 = lane >> 1;
    const char * vb = qz_sptr((const char *) W.v);
    const __half * sb = qz_sptr(W.s);
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb0 * ldv), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb0 * 64), (short) 0, 128, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb1 * ldv), (short) 0, 2048, 0x00027000);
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

// ---- Multi-row (T >= 2) weight-sharing Q8_0 GEMV primitives ----
// Batched wave-wide even-32 exact sum: issues all M ds_bpermute together (1 waitcnt),
// then all M ds_swizzle together (1 waitcnt), then DPP adds — cuts LDS stalls by Mx!
template <int M>
__device__ __forceinline__ void cy_wsum_even32_batch(float (&x)[M]) {
    float p[M];
    #pragma unroll
    for (int i = 0; i < M; ++i) p[i] = __shfl_xor(x[i], 32, 64);
    #pragma unroll
    for (int i = 0; i < M; ++i) x[i] += p[i];
    #pragma unroll
    for (int i = 0; i < M; ++i) p[i] = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x[i]), 0x401F));
    #pragma unroll
    for (int i = 0; i < M; ++i) x[i] += p[i];
    #pragma unroll
    for (int i = 0; i < M; ++i) x[i] += qz_dpp<0x128>(x[i]);
    #pragma unroll
    for (int i = 0; i < M; ++i) x[i] += qz_dpp<0x124>(x[i]);
    #pragma unroll
    for (int i = 0; i < M; ++i) x[i] += qz_dpp<0x4E>(x[i]);
}

// Pre-hoisted raw-pointer versions with compile-time K=2048 stride (eliminates per-iter W.v/W.s/W.ldv reloads & 64-bit muls!)
__device__ __forceinline__ void cy_dot_2k_pair_raw(
        const char * vb1, const __half * sb1, const char * vb2, const __half * sb2, int64_t prow,
        const int8_t * aq, const float * as, int lane, float & out1, float & out2) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                       ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
    const int k32 = lane >> 1;
    const int sh_shift = (k32 & 1) << 4;
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb1 + (rb << 11)), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb1 + (rb << 6)), (short) 0, 128, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb2 + (rb << 11)), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs2 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb2 + (rb << 6)), (short) 0, 128, 0x00027000);
    qz_v4u w1[2], w2[2];
    unsigned int sh1[2], sh2[2];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned int voff = (unsigned int) (c * 1024 + lane * 16);
        const unsigned int soff = (unsigned int) ((c * 32 + (k32 & ~1)) * 2);
        w1[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
        sh1[c] = __builtin_amdgcn_raw_buffer_load_b32(rs1, soff, 0, 3);
        w2[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff, 0, 3));
        sh2[c] = __builtin_amdgcn_raw_buffer_load_b32(rs2, soff, 0, 3);
    }
    asm volatile ("" : "+v"(w1[0].x) : "v"(w2[1].w), "v"(sh2[1]));
    const uint4 a0 = *(const uint4 *) (aq + lane * 16);
    const uint4 a1 = *(const uint4 *) (aq + 1024 + lane * 16);
    const float sa0 = as[k32], sa1 = as[32 + k32];
    int d10 = 0, d20 = 0, d11 = 0, d21 = 0;
    DOT4(d10, w1[0].x, a0.x); DOT4(d10, w1[0].y, a0.y); DOT4(d10, w1[0].z, a0.z); DOT4(d10, w1[0].w, a0.w);
    DOT4(d20, w2[0].x, a0.x); DOT4(d20, w2[0].y, a0.y); DOT4(d20, w2[0].z, a0.z); DOT4(d20, w2[0].w, a0.w);
    DOT4(d11, w1[1].x, a1.x); DOT4(d11, w1[1].y, a1.y); DOT4(d11, w1[1].z, a1.z); DOT4(d11, w1[1].w, a1.w);
    DOT4(d21, w2[1].x, a1.x); DOT4(d21, w2[1].y, a1.y); DOT4(d21, w2[1].z, a1.z); DOT4(d21, w2[1].w, a1.w);
    d10 += __builtin_amdgcn_update_dpp(0, d10, 0xB1, 0xF, 0xF, true);
    d20 += __builtin_amdgcn_update_dpp(0, d20, 0xB1, 0xF, 0xF, true);
    d11 += __builtin_amdgcn_update_dpp(0, d11, 0xB1, 0xF, 0xF, true);
    d21 += __builtin_amdgcn_update_dpp(0, d21, 0xB1, 0xF, 0xF, true);
    float acc[2] = {
        (float) d10 * __half2float(__ushort_as_half((unsigned short) (sh1[0] >> sh_shift))) * sa0 + (float) d11 * __half2float(__ushort_as_half((unsigned short) (sh1[1] >> sh_shift))) * sa1,
        (float) d20 * __half2float(__ushort_as_half((unsigned short) (sh2[0] >> sh_shift))) * sa0 + (float) d21 * __half2float(__ushort_as_half((unsigned short) (sh2[1] >> sh_shift))) * sa1
    };
    cy_wsum_even32_batch<2>(acc);
    out1 = acc[0]; out2 = acc[1];
}

// Loads W1 and W2 (K=2048) ONCE (4 chunks in flight), dots against T activation rows in LDS.
template <int T>
__device__ __forceinline__ void cy_dot_2k_pair_t_raw(
        const char * vb1, const __half * sb1, const char * vb2, const __half * sb2, int64_t prow,
        const int8_t * aq, const float * as, int lane,
        float (&out1)[T], float (&out2)[T]) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                       ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
    const int k32 = lane >> 1;
    const int sh_shift = (k32 & 1) << 4;
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb1 + (rb << 11)), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb1 + (rb << 6)), (short) 0, 128, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb2 + (rb << 11)), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs2 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb2 + (rb << 6)), (short) 0, 128, 0x00027000);
    qz_v4u w1[2], w2[2];
    unsigned int sh1[2], sh2[2];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned int voff = (unsigned int) (c * 1024 + lane * 16);
        const unsigned int soff = (unsigned int) ((c * 32 + (k32 & ~1)) * 2);
        w1[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
        sh1[c] = __builtin_amdgcn_raw_buffer_load_b32(rs1, soff, 0, 3);
        w2[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff, 0, 3));
        sh2[c] = __builtin_amdgcn_raw_buffer_load_b32(rs2, soff, 0, 3);
    }
    asm volatile ("" : "+v"(w1[0].x) : "v"(w2[1].w), "v"(sh2[1]));
    float acc[2 * T];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const float sw1 = __half2float(__ushort_as_half((unsigned short) (sh1[c] >> sh_shift)));
        const float sw2 = __half2float(__ushort_as_half((unsigned short) (sh2[c] >> sh_shift)));
        #pragma unroll
        for (int t = 0; t < T; t++) {
            const uint4 at = *(const uint4 *) (aq + t * D + c * 1024 + lane * 16);
            const float sat = as[t * (D / 32) + c * 32 + k32];
            int d1 = 0, d2 = 0;
            DOT4(d1, w1[c].x, at.x); DOT4(d1, w1[c].y, at.y); DOT4(d1, w1[c].z, at.z); DOT4(d1, w1[c].w, at.w);
            DOT4(d2, w2[c].x, at.x); DOT4(d2, w2[c].y, at.y); DOT4(d2, w2[c].z, at.z); DOT4(d2, w2[c].w, at.w);
            d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
            d2 += __builtin_amdgcn_update_dpp(0, d2, 0xB1, 0xF, 0xF, true);
            const float t1 = (float) d1 * sw1 * sat;
            const float t2 = (float) d2 * sw2 * sat;
            if (c == 0) { acc[t] = t1; acc[T + t] = t2; } else { acc[t] += t1; acc[T + t] += t2; }
        }
    }
    cy_wsum_even32_batch<2 * T>(acc);
    #pragma unroll
    for (int t = 0; t < T; t++) { out1[t] = acc[t]; out2[t] = acc[T + t]; }
}

// Masked variant: loads W1 and W2 (K=2048) ONCE, dots only against rows set in active_mask!
template <int T>
__device__ __forceinline__ void cy_dot_2k_pair_masked_raw(
        const char * vb1, const __half * sb1, const char * vb2, const __half * sb2, int64_t prow,
        const int8_t * aq, const float * as, int lane,
        unsigned int active_mask, float (&out1)[T], float (&out2)[T]) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                       ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
    const int k32 = lane >> 1;
    const int sh_shift = (k32 & 1) << 4;
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb1 + (rb << 11)), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb1 + (rb << 6)), (short) 0, 128, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb2 + (rb << 11)), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs2 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb2 + (rb << 6)), (short) 0, 128, 0x00027000);
    qz_v4u w1[2], w2[2];
    unsigned int sh1[2], sh2[2];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned int voff = (unsigned int) (c * 1024 + lane * 16);
        const unsigned int soff = (unsigned int) ((c * 32 + (k32 & ~1)) * 2);
        w1[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
        sh1[c] = __builtin_amdgcn_raw_buffer_load_b32(rs1, soff, 0, 3);
        w2[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff, 0, 3));
        sh2[c] = __builtin_amdgcn_raw_buffer_load_b32(rs2, soff, 0, 3);
    }
    asm volatile ("" : "+v"(w1[0].x) : "v"(w2[1].w), "v"(sh2[1]));
    const float sw10 = __half2float(__ushort_as_half((unsigned short) (sh1[0] >> sh_shift))), sw11 = __half2float(__ushort_as_half((unsigned short) (sh1[1] >> sh_shift)));
    const float sw20 = __half2float(__ushort_as_half((unsigned short) (sh2[0] >> sh_shift))), sw21 = __half2float(__ushort_as_half((unsigned short) (sh2[1] >> sh_shift)));
    const unsigned int m = __builtin_amdgcn_readfirstlane(active_mask);
    // one row's two partial sums (gate, up) before the wave reduction
    auto part = [&](int t, float & p1, float & p2) {
        const uint4 a0 = *(const uint4 *) (aq + t * D + lane * 16);
        const uint4 a1 = *(const uint4 *) (aq + t * D + 1024 + lane * 16);
        const float sa0 = as[t * (D / 32) + k32], sa1 = as[t * (D / 32) + 32 + k32];
        int d10 = 0, d20 = 0, d11 = 0, d21 = 0;
        DOT4(d10, w1[0].x, a0.x); DOT4(d10, w1[0].y, a0.y); DOT4(d10, w1[0].z, a0.z); DOT4(d10, w1[0].w, a0.w);
        DOT4(d20, w2[0].x, a0.x); DOT4(d20, w2[0].y, a0.y); DOT4(d20, w2[0].z, a0.z); DOT4(d20, w2[0].w, a0.w);
        DOT4(d11, w1[1].x, a1.x); DOT4(d11, w1[1].y, a1.y); DOT4(d11, w1[1].z, a1.z); DOT4(d11, w1[1].w, a1.w);
        DOT4(d21, w2[1].x, a1.x); DOT4(d21, w2[1].y, a1.y); DOT4(d21, w2[1].z, a1.z); DOT4(d21, w2[1].w, a1.w);
        d10 += __builtin_amdgcn_update_dpp(0, d10, 0xB1, 0xF, 0xF, true);
        d20 += __builtin_amdgcn_update_dpp(0, d20, 0xB1, 0xF, 0xF, true);
        d11 += __builtin_amdgcn_update_dpp(0, d11, 0xB1, 0xF, 0xF, true);
        d21 += __builtin_amdgcn_update_dpp(0, d21, 0xB1, 0xF, 0xF, true);
        p1 = (float) d10 * sw10 * sa0 + (float) d11 * sw11 * sa1;
        p2 = (float) d20 * sw20 * sa0 + (float) d21 * sw21 * sa1;
    };
    if (__popc(m) == 1) {   // one row: its own reduction
        const int t = __ffs(m) - 1;
        float acc[2];
        part(t, acc[0], acc[1]);
        cy_wsum_even32_batch<2>(acc);
        out1[t] = acc[0]; out2[t] = acc[1];
        return;
    }
    if constexpr (T >= 3) {
        if (__popc(m) == 2) {   // two rows: 4-way reduction instead of 2*T
            const int t0 = __ffs(m) - 1;
            const int t1 = __ffs(m & ~(1u << t0)) - 1;
            float acc[4];
            part(t0, acc[0], acc[1]);
            part(t1, acc[2], acc[3]);
            cy_wsum_even32_batch<4>(acc);
            out1[t0] = acc[0]; out2[t0] = acc[1];
            out1[t1] = acc[2]; out2[t1] = acc[3];
            return;
        }
    }
    // several rows: every row's partial sums, then one batched reduction (each value's
    // reduction is the same butterfly, so the bits are the one-row path's)
    float acc[2 * T];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[2 * t] = acc[2 * t + 1] = 0.f;
        if (m & (1u << t)) part(t, acc[2 * t], acc[2 * t + 1]);
    }
    cy_wsum_even32_batch<2 * T>(acc);
    #pragma unroll
    for (int t = 0; t < T; ++t) { out1[t] = acc[2 * t]; out2[t] = acc[2 * t + 1]; }
}

// Loads 2 weight rows (r0, r1) of W (K=2048) ONCE, dots against T activation rows in LDS.
template <int T>
__device__ __forceinline__ void cy_dot_2k_2row_t_raw(
        const char * vb, const __half * sb, int64_t r0, int64_t r1,
        const int8_t * aq, const float * as, int lane,
        float (&out0)[T], float (&out1)[T]) {
    const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r0) |
                        ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) r0 >> 32)) << 32);
    const int64_t rb1 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r1) |
                        ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) r1 >> 32)) << 32);
    const int k32 = lane >> 1;
    const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + (rb0 << 11)), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + (rb0 << 6)), (short) 0, 128, 0x00027000);
    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + (rb1 << 11)), (short) 0, 2048, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + (rb1 << 6)), (short) 0, 128, 0x00027000);
    qz_v4u w0[2], w1[2];
    unsigned short sh0[2], sh1[2];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned int voff = (unsigned int) (c * 1024 + lane * 16);
        const unsigned int soff = (unsigned int) ((c * 32 + k32) * 2);
        w0[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
        sh0[c] = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 3);
        w1[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
        sh1[c] = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3);
    }
    asm volatile ("" : "+v"(w0[0].x) : "v"(w1[1].w), "v"(sh1[1]));
    float acc[2 * T];
    #pragma unroll
    for (int c = 0; c < 2; c++) {
        const float sw0 = __half2float(__ushort_as_half(sh0[c]));
        const float sw1 = __half2float(__ushort_as_half(sh1[c]));
        #pragma unroll
        for (int t = 0; t < T; t++) {
            const uint4 at = *(const uint4 *) (aq + t * D + c * 1024 + lane * 16);
            const float sat = as[t * (D / 32) + c * 32 + k32];
            int d0 = 0, d1 = 0;
            DOT4(d0, w0[c].x, at.x); DOT4(d0, w0[c].y, at.y); DOT4(d0, w0[c].z, at.z); DOT4(d0, w0[c].w, at.w);
            DOT4(d1, w1[c].x, at.x); DOT4(d1, w1[c].y, at.y); DOT4(d1, w1[c].z, at.z); DOT4(d1, w1[c].w, at.w);
            d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
            d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
            const float t0 = (float) d0 * sw0 * sat;
            const float t1 = (float) d1 * sw1 * sat;
            if (c == 0) { acc[t] = t0; acc[T + t] = t1; } else { acc[t] += t0; acc[T + t] += t1; }
        }
    }
    cy_wsum_even32_batch<2 * T>(acc);
    #pragma unroll
    for (int t = 0; t < T; t++) { out0[t] = acc[t]; out1[t] = acc[T + t]; }
}

// The transposed wave sum of N values (verify_graph's v8_tsum_even, N = 16): each step
// pairs the lanes at distance 32, 16, 8, 4, 2 as cy_wsum_even32_batch does and halves the
// values a lane carries, so value k ends whole on the lanes with lane % (64 / N) == 0,
// k = lane / (64 / N), with the bits of the per-value reduction. N in {8, 16, 32}.
template <int O> __device__ __forceinline__ float cy_vxor(float x) {
    if constexpr (O == 32) return __shfl_xor(x, 32, 64);
    else if constexpr (O == 16) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));
    else if constexpr (O == 8)  return qz_dpp<0x128>(x);
    else if constexpr (O == 4)  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x1F | (4 << 10)));
    else return qz_dpp<0x4E>(x);
}
template <int O, int n, int N> __device__ __forceinline__ void cy_tsum_n(float (&v)[N], int lane) {
    if constexpr (n > 1) {
        const bool hi = (lane & O) != 0;
        #pragma unroll
        for (int j = 0; j < n / 2; ++j) {
            const float keep = hi ? v[j + n / 2] : v[j];
            const float send = hi ? v[j] : v[j + n / 2];
            v[j] = keep + cy_vxor<O>(send);
        }
    } else {
        v[0] += cy_vxor<O>(v[0]);
    }
    if constexpr (O > 2) cy_tsum_n<O / 2, (n > 1 ? n / 2 : 1), N>(v, lane);
}
template <int N> __device__ __forceinline__ void cy_tsum(float (&v)[N], int lane) { cy_tsum_n<32, N, N>(v, lane); }

template <int T, class OUT>
__device__ __forceinline__ void cy_gemv_2k_paired_t(const qw & W, int n, const int8_t * aq, const float * as, OUT out) {
    const int lane = threadIdx.x & 63;
    const int gw = (threadIdx.x >> 6) * gridDim.x + blockIdx.x, nw = gridDim.x * CY_W;
    const char * vb = qz_sptr((const char *) W.v);
    const __half * sb = qz_sptr(W.s);
    int r = gw;
    if constexpr (T > 4)   // 5 .. 8 rows: cy_dot_2k_2row_t_raw's sums, one transposed reduction
    for (; r + nw < n; r += 2 * nw) {
        const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r);
        const int64_t rb1 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) (r + nw));
        const int k32 = lane >> 1;
        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + (rb0 << 11)), (short) 0, 2048, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + (rb0 << 6)), (short) 0, 128, 0x00027000);
        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + (rb1 << 11)), (short) 0, 2048, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + (rb1 << 6)), (short) 0, 128, 0x00027000);
        qz_v4u w0[2], w1[2];
        unsigned short sh0[2], sh1[2];
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const unsigned int voff = (unsigned int) (c * 1024 + lane * 16);
            const unsigned int soff = (unsigned int) ((c * 32 + k32) * 2);
            w0[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
            sh0[c] = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 3);
            w1[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
            sh1[c] = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3);
        }
        asm volatile ("" : "+v"(w0[0].x) : "v"(w1[1].w), "v"(sh1[1]));
        float fv[16];   // fv[2 t + i]: row t against weight row r + i nw
        #pragma unroll
        for (int t = T; t < 8; t++) fv[2 * t] = fv[2 * t + 1] = 0.f;
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const float sw0 = __half2float(__ushort_as_half(sh0[c]));
            const float sw1 = __half2float(__ushort_as_half(sh1[c]));
            #pragma unroll
            for (int t = 0; t < T; t++) {
                const uint4 at = *(const uint4 *) (aq + t * D + c * 1024 + lane * 16);
                const float sat = as[t * (D / 32) + c * 32 + k32];
                int d0 = 0, d1 = 0;
                DOT4(d0, w0[c].x, at.x); DOT4(d0, w0[c].y, at.y); DOT4(d0, w0[c].z, at.z); DOT4(d0, w0[c].w, at.w);
                DOT4(d1, w1[c].x, at.x); DOT4(d1, w1[c].y, at.y); DOT4(d1, w1[c].z, at.z); DOT4(d1, w1[c].w, at.w);
                d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
                d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                const float t0 = (float) d0 * sw0 * sat;
                const float t1 = (float) d1 * sw1 * sat;
                if (c == 0) { fv[2 * t] = t0; fv[2 * t + 1] = t1; } else { fv[2 * t] += t0; fv[2 * t + 1] += t1; }
            }
        }
        cy_tsum<16>(fv, lane);
        if ((lane & 3) == 0) {
            const int k = lane >> 2, t = k >> 1, i = k & 1;
            if (t < T) out(t, r + i * nw, fv[0]);
        }
    }
    else
    for (; r + nw < n; r += 2 * nw) {
        float v0[T], v1[T];
        cy_dot_2k_2row_t_raw<T>(vb, sb, r, r + nw, aq, as, lane, v0, v1);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; t++) { out(t, r, v0[t]); out(t, r + nw, v1[t]); }
        }
    }
    if (r < n) {
        float v0[T];
        qz_gemv_coal16_t<T, D, 3>((const unsigned char *) aq, as, vb, sb, n, r, lane, v0);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; t++) out(t, r, v0[t]);
        }
    }
}

// The vocabulary scan reuses the same activation for every weight row. Keep
// its two 1024-byte chunks in registers and use scalar offsets into the
// weight/scale buffers, so the loop only streams the vocabulary weights.
// The vocabulary matrix is packed with 2048 values and 64 fp16 scales per row.
// Paired K=1024 Q8_0 GEMV for TP4 (L.ssm_out and L.wo): loads 2 rows in flight (1024 B each), 1 chunk.
template <class OUT>
__device__ __forceinline__ void cy_gemv_1k_paired(const qw & W, int n, const int8_t * aq, const float * as, OUT out) {
    const int lane = threadIdx.x & 63;
    const int k32 = lane >> 1;
    const int gw = (threadIdx.x >> 6) * gridDim.x + blockIdx.x, nw = gridDim.x * CY_W;
    const char * vb = qz_sptr((const char *) W.v);
    const __half * sb = qz_sptr(W.s);
    const uint4 a0 = *(const uint4 *) (aq + lane * 16);
    const float sa0 = as[k32];
    int r = gw;
    for (; r + nw < n; r += 2 * nw) {
        const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r);
        const int64_t rb1 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) (r + nw));
        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb0 * 1024), (short) 0, 1024, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb0 * 32),   (short) 0, 64,   0x00027000);
        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb1 * 1024), (short) 0, 1024, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb1 * 32),   (short) 0, 64,   0x00027000);
        qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, (unsigned int) (lane * 16), 0, 3));
        const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, (unsigned int) (k32 * 2), 0, 3);
        const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, (unsigned int) (lane * 16), 0, 3));
        const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, (unsigned int) (k32 * 2), 0, 3);
        asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
        int d0 = 0, d1 = 0;
        DOT4(d0, w0.x, a0.x); DOT4(d0, w0.y, a0.y); DOT4(d0, w0.z, a0.z); DOT4(d0, w0.w, a0.w);
        DOT4(d1, w1.x, a0.x); DOT4(d1, w1.y, a0.y); DOT4(d1, w1.z, a0.z); DOT4(d1, w1.w, a0.w);
        d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
        d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
        float acc[2] = { (float) d0 * __half2float(__ushort_as_half(sh0)) * sa0,
                         (float) d1 * __half2float(__ushort_as_half(sh1)) * sa0 };
        cy_wsum_even32_batch<2>(acc);
        if (lane == 0) { out(r, acc[0]); out(r + nw, acc[1]); }
    }
    if (r < n) {
        const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r);
        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb0 * 1024), (short) 0, 1024, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb0 * 32),   (short) 0, 64,   0x00027000);
        const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, (unsigned int) (lane * 16), 0, 3));
        const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, (unsigned int) (k32 * 2), 0, 3);
        int d0 = 0;
        DOT4(d0, w0.x, a0.x); DOT4(d0, w0.y, a0.y); DOT4(d0, w0.z, a0.z); DOT4(d0, w0.w, a0.w);
        d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
        const float v = qz_wsum_even32_exact((float) d0 * __half2float(__ushort_as_half(sh0)) * sa0);
        if (lane == 0) out(r, v);
    }
}

template <int T, class OUT>
__device__ __forceinline__ void cy_gemv_1k_paired_t(const qw & W, int n, const int8_t * aq, const float * as, OUT out) {
    const int lane = threadIdx.x & 63;
    const int k32 = lane >> 1;
    const int gw = (threadIdx.x >> 6) * gridDim.x + blockIdx.x, nw = gridDim.x * CY_W;
    const char * vb = qz_sptr((const char *) W.v);
    const __half * sb = qz_sptr(W.s);
    int r = gw;
    for (; r + nw < n; r += 2 * nw) {
        const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r);
        const int64_t rb1 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) (r + nw));
        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb0 * 1024), (short) 0, 1024, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb0 * 32),   (short) 0, 64,   0x00027000);
        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb1 * 1024), (short) 0, 1024, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb1 * 32),   (short) 0, 64,   0x00027000);
        qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, (unsigned int) (lane * 16), 0, 3));
        const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, (unsigned int) (k32 * 2), 0, 3);
        const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, (unsigned int) (lane * 16), 0, 3));
        const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs1, (unsigned int) (k32 * 2), 0, 3);
        asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
        const float sw0 = __half2float(__ushort_as_half(sh0));
        const float sw1 = __half2float(__ushort_as_half(sh1));
        float acc[2 * T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 at = *(const uint4 *) (aq + t * D + lane * 16);
            const float sat = as[t * (D / 32) + k32];
            int d0 = 0, d1 = 0;
            DOT4(d0, w0.x, at.x); DOT4(d0, w0.y, at.y); DOT4(d0, w0.z, at.z); DOT4(d0, w0.w, at.w);
            DOT4(d1, w1.x, at.x); DOT4(d1, w1.y, at.y); DOT4(d1, w1.z, at.z); DOT4(d1, w1.w, at.w);
            d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
            d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
            acc[t]     = (float) d0 * sw0 * sat;
            acc[T + t] = (float) d1 * sw1 * sat;
        }
        cy_wsum_even32_batch<2 * T>(acc);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) { out(t, r, acc[t]); out(t, r + nw, acc[T + t]); }
        }
    }
    if (r < n) {
        const int64_t rb0 = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r);
        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb0 * 1024), (short) 0, 1024, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb0 * 32),   (short) 0, 64,   0x00027000);
        const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, (unsigned int) (lane * 16), 0, 3));
        const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs0, (unsigned int) (k32 * 2), 0, 3);
        const float sw0 = __half2float(__ushort_as_half(sh0));
        float acc[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 at = *(const uint4 *) (aq + t * D + lane * 16);
            const float sat = as[t * (D / 32) + k32];
            int d0 = 0;
            DOT4(d0, w0.x, at.x); DOT4(d0, w0.y, at.y); DOT4(d0, w0.z, at.z); DOT4(d0, w0.w, at.w);
            d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
            acc[t] = (float) d0 * sw0 * sat;
        }
        cy_wsum_even32_batch<T>(acc);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) out(t, r, acc[t]);
        }
    }
}

template <int T, class OUT>
__device__ __forceinline__ void cy_vocab_gemv(const qw & W, int n, const int8_t * aq, const float * as, OUT out) {
    const int lane = threadIdx.x & 63;
    const int first = (threadIdx.x >> 6) * gridDim.x + blockIdx.x;
    const int stride = gridDim.x * CY_W;
    const unsigned int voff = lane * 16;
    const unsigned int soff = (lane >> 1) * 2;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc(
            (void *) qz_sptr(W.v), (short) 0, (unsigned int) (n * D), 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *) qz_sptr(W.s), (short) 0, (unsigned int) (n * (D / 16)), 0x00027000);
    uint4 a0[T], a1[T];
    float sa0[T], sa1[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        a0[t] = *(const uint4 *) (aq + t * D + voff);
        a1[t] = *(const uint4 *) (aq + t * D + 1024 + voff);
        sa0[t] = as[t * (D / 32) + (lane >> 1)];
        sa1[t] = as[t * (D / 32) + 32 + (lane >> 1)];
    }
    int r = first;
    #pragma unroll 1
    for (; r + stride < n; r += 2 * stride) {
        const unsigned int row = __builtin_amdgcn_readfirstlane(r);
        const unsigned int step = __builtin_amdgcn_readfirstlane(stride);
        qz_v4u w0[2], w1[2];
        unsigned short sh0[2], sh1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned int wi = row + i * step;
            w0[i] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, wi * D, 3));
            w1[i] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 1024, wi * D, 3));
            sh0[i] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, wi * (D / 16), 3);
            sh1[i] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff + 64, wi * (D / 16), 3);
        }
        // Keep both rows' loads in flight before issuing the first dot.
        asm volatile ("" : "+v"(w0[0].x) : "v"(w1[1].w), "v"(sh1[1]));
        float acc[2 * T];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float sw0 = __half2float(__ushort_as_half(sh0[i]));
            const float sw1 = __half2float(__ushort_as_half(sh1[i]));
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                int d0, d1;
                DOT4Z(d0, w0[i].x, a0[t].x); DOT4(d0, w0[i].y, a0[t].y); DOT4(d0, w0[i].z, a0[t].z); DOT4(d0, w0[i].w, a0[t].w);
                DOT4Z(d1, w1[i].x, a1[t].x); DOT4(d1, w1[i].y, a1[t].y); DOT4(d1, w1[i].z, a1[t].z); DOT4(d1, w1[i].w, a1[t].w);
                d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
                d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                const float lo = (float) d0 * sw0 * sa0[t];
                const float hi = (float) d1 * sw1 * sa1[t];
                // The verifier starts each chunk at +0, as in qz_gemv_coal16_t.
                acc[i * T + t] = T == 1 ? lo + hi : (0.f + lo) + (0.f + hi);
            }
        }
        cy_wsum_even32_batch(acc);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                out(t, r, acc[t]);
                out(t, r + stride, acc[T + t]);
            }
        }
    }
    if (r < n) {
        float v[T];
        qz_gemv_coal16_t<T, D, 3>((const unsigned char *) aq, as, (const char *) W.v, W.s, n, r, lane, v);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) out(t, r, v[t]);
        }
    }
}

// cy_vocab_gemv for T in 5..8: the rows' activations are read from LDS per weight row pair
// instead of held in registers (16 VGPRs a row), and the 2 x T sums of a pair reduce in one
// transposed sum. Every logit is the same arithmetic as cy_vocab_gemv's. out(t, r, v) runs
// on lane 8 t (r of the pair's first row) and 8 t + 4 (its second); a tail row on lane 8 t.
template <int T, class OUT>
__device__ __forceinline__ void cy_vocab_gemv_lds(const qw & W, int n, const int8_t * aq, const float * as, OUT out) {
    static_assert(T > 4 && T <= 8, "cy_vocab_gemv_lds: T in 5..8");
    const int lane = threadIdx.x & 63;
    const int first = (threadIdx.x >> 6) * gridDim.x + blockIdx.x;
    const int stride = gridDim.x * CY_W;
    const unsigned int voff = lane * 16;
    const unsigned int soff = (lane >> 1) * 2;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc(
            (void *) qz_sptr(W.v), (short) 0, (unsigned int) (n * D), 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *) qz_sptr(W.s), (short) 0, (unsigned int) (n * (D / 16)), 0x00027000);
    int r = first;
    #pragma unroll 1
    for (; r + stride < n; r += 2 * stride) {
        const unsigned int row = __builtin_amdgcn_readfirstlane(r);
        const unsigned int step = __builtin_amdgcn_readfirstlane(stride);
        qz_v4u w0[2], w1[2];
        unsigned short sh0[2], sh1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned int wi = row + i * step;
            w0[i] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, wi * D, 3));
            w1[i] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 1024, wi * D, 3));
            sh0[i] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, wi * (D / 16), 3);
            sh1[i] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff + 64, wi * (D / 16), 3);
        }
        asm volatile ("" : "+v"(w0[0].x) : "v"(w1[1].w), "v"(sh1[1]));
        float sw0[2], sw1[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            sw0[i] = __half2float(__ushort_as_half(sh0[i]));
            sw1[i] = __half2float(__ushort_as_half(sh1[i]));
        }
        float fv[16];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= T) { fv[2 * t] = fv[2 * t + 1] = 0.f; continue; }
            const uint4 a0 = *(const uint4 *) (aq + t * D + voff);
            const uint4 a1 = *(const uint4 *) (aq + t * D + 1024 + voff);
            const float sa0 = as[t * (D / 32) + (lane >> 1)];
            const float sa1 = as[t * (D / 32) + 32 + (lane >> 1)];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int d0, d1;
                DOT4Z(d0, w0[i].x, a0.x); DOT4(d0, w0[i].y, a0.y); DOT4(d0, w0[i].z, a0.z); DOT4(d0, w0[i].w, a0.w);
                DOT4Z(d1, w1[i].x, a1.x); DOT4(d1, w1[i].y, a1.y); DOT4(d1, w1[i].z, a1.z); DOT4(d1, w1[i].w, a1.w);
                d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
                d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                const float lo = (float) d0 * sw0[i] * sa0;
                const float hi = (float) d1 * sw1[i] * sa1;
                fv[2 * t + i] = (0.f + lo) + (0.f + hi);   // cy_vocab_gemv's T > 1 form
            }
        }
        cy_tsum<16>(fv, lane);
        if ((lane & 3) == 0) {
            const int k = lane >> 2, t = k >> 1, i = k & 1;
            if (t < T) out(t, r + i * stride, fv[0]);
        }
    }
    if (r < n) {
        float v[T];
        qz_gemv_coal16_t<T, D, 3>((const unsigned char *) aq, as, (const char *) W.v, W.s, n, r, lane, v);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float vt = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v[t]), 0));
            if (lane == 8 * t) out(t, r, vt);
        }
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
__device__ __forceinline__ cy_v4 cy_to_v4(uint4 u) { return cy_v4{ u.x, u.y, u.z, u.w }; }
template <bool KV_Q8>
__device__ __forceinline__ void cy_fl_flash_impl(
        const __half * __restrict__ kv_k, const __half * __restrict__ kv_v, const __half * __restrict__ q16,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ pacc,
        int pos, __half * buf, __half * pw, int tid, int ns, const uint8_t * keep, const int * glist,
        const int * ptab,
        const int8_t * __restrict__ kv_kq, const __half * __restrict__ kv_ks,
        const int8_t * __restrict__ kv_vq, const __half * __restrict__ kv_vs) {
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
    const int wq = w < QR_HQL ? w : 0;
    const __half * qrow = q16 + (size_t) __builtin_amdgcn_readfirstlane(wq * HD);
    __half * prow = pw + (size_t) wq * Q4_FL_TP;
    float m_run = Q4_FBIG, l_ln = 0.f, ac0 = 0.f, ac1 = 0.f, ac2 = 0.f, ac3 = 0.f;
    if (tl0 < tl1) {
        const int kp = tid >> 3, kc = tid & 7;
        const int vk = tid >> 4, vc = tid & 15;
        cy_v4 rk0, rk1, rk2, rk3, rv0, rv1, rv2, rv3;
        uint2 rkq0, rkq1, rkq2, rkq3, rvq0, rvq1, rvq2, rvq3;
        __half rks0, rks1, rks2, rks3, rvs0, rvs1, rvs2, rvs3;
#define CY_LOAD_K(tl_) do { \
            const int r_ = q4_phys_row(ptab, CY_GPOS(min((tl_) * Q4_FL_TP + kp, npv - 1))); \
            if constexpr (KV_Q8) { \
                const int8_t * src_ = kv_kq + (size_t) r_ * HD + kc * 8; \
                const int b0_ = kc >> 2; \
                rkq0 = *(const uint2 *) (src_); rkq1 = *(const uint2 *) (src_ + 64); \
                rkq2 = *(const uint2 *) (src_ + 128); rkq3 = *(const uint2 *) (src_ + 192); \
                rks0 = kv_ks[(size_t) r_ * (HD / 32) + b0_]; \
                rks1 = kv_ks[(size_t) r_ * (HD / 32) + b0_ + 2]; \
                rks2 = kv_ks[(size_t) r_ * (HD / 32) + b0_ + 4]; \
                rks3 = kv_ks[(size_t) r_ * (HD / 32) + b0_ + 6]; \
            } else { \
                const __half * src_ = kv_k + (size_t) r_ * HD + kc * 8; \
                rk0 = *(const cy_v4 *) (src_); rk1 = *(const cy_v4 *) (src_ + 64); \
                rk2 = *(const cy_v4 *) (src_ + 128); rk3 = *(const cy_v4 *) (src_ + 192); \
            } } while (0)
#define CY_STORE_K() do { \
            __half * dst_ = buf + kp * HD; const int x_ = kp & 7; \
            if constexpr (KV_Q8) { \
                *(cy_v4 *) (dst_ + (((kc +  0) ^ x_) * 8)) = cy_to_v4(q4_kv_dequant8(rkq0, rks0)); \
                *(cy_v4 *) (dst_ + (((kc +  8) ^ x_) * 8)) = cy_to_v4(q4_kv_dequant8(rkq1, rks1)); \
                *(cy_v4 *) (dst_ + (((kc + 16) ^ x_) * 8)) = cy_to_v4(q4_kv_dequant8(rkq2, rks2)); \
                *(cy_v4 *) (dst_ + (((kc + 24) ^ x_) * 8)) = cy_to_v4(q4_kv_dequant8(rkq3, rks3)); \
            } else { \
                *(cy_v4 *) (dst_ + (((kc +  0) ^ x_) * 8)) = rk0; *(cy_v4 *) (dst_ + (((kc +  8) ^ x_) * 8)) = rk1; \
                *(cy_v4 *) (dst_ + (((kc + 16) ^ x_) * 8)) = rk2; *(cy_v4 *) (dst_ + (((kc + 24) ^ x_) * 8)) = rk3; \
            } } while (0)
#define CY_LOAD_V(tl_) do { \
            const int p_ = (tl_) * Q4_FL_TP + 2 * vk; \
            const int r0_ = q4_phys_row(ptab, CY_GPOS(min(p_, npv - 1))); \
            const int r1_ = q4_phys_row(ptab, CY_GPOS(min(p_ + 1, npv - 1))); \
            if constexpr (KV_Q8) { \
                const int8_t * s0_ = kv_vq + (size_t) r0_ * HD + vc * 8; \
                const int8_t * s1_ = kv_vq + (size_t) r1_ * HD + vc * 8; \
                const int b0_ = vc >> 2; \
                rvq0 = *(const uint2 *) (s0_); rvq1 = *(const uint2 *) (s1_); \
                rvq2 = *(const uint2 *) (s0_ + 128); rvq3 = *(const uint2 *) (s1_ + 128); \
                rvs0 = kv_vs[(size_t) r0_ * (HD / 32) + b0_]; \
                rvs1 = kv_vs[(size_t) r1_ * (HD / 32) + b0_]; \
                rvs2 = kv_vs[(size_t) r0_ * (HD / 32) + b0_ + 4]; \
                rvs3 = kv_vs[(size_t) r1_ * (HD / 32) + b0_ + 4]; \
            } else { \
                const __half * s0_ = kv_v + (size_t) r0_ * HD + vc * 8; \
                const __half * s1_ = kv_v + (size_t) r1_ * HD + vc * 8; \
                rv0 = *(const cy_v4 *) (s0_); rv1 = *(const cy_v4 *) (s1_); \
                rv2 = *(const cy_v4 *) (s0_ + 128); rv3 = *(const cy_v4 *) (s1_ + 128); \
            } } while (0)
#define CY_STORE_V(tl_) do { \
            const int p_ = (tl_) * Q4_FL_TP + 2 * vk; \
            const unsigned int m0_ = p_ < npv ? ~0u : 0u, m1_ = p_ + 1 < npv ? ~0u : 0u; \
            __half * dst_ = buf + ((size_t) vk * HD + vc * 8) * 2; \
            if constexpr (KV_Q8) { \
                cy_fl_pair(cy_to_v4(q4_kv_dequant8(rvq0, rvs0)) & m0_, cy_to_v4(q4_kv_dequant8(rvq1, rvs1)) & m1_, dst_); \
                cy_fl_pair(cy_to_v4(q4_kv_dequant8(rvq2, rvs2)) & m0_, cy_to_v4(q4_kv_dequant8(rvq3, rvs3)) & m1_, dst_ + 16 * 8 * 2); \
            } else { \
                cy_fl_pair(rv0 & m0_, rv1 & m1_, dst_); cy_fl_pair(rv2 & m0_, rv3 & m1_, dst_ + 16 * 8 * 2); \
            } } while (0)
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
                if (w < QR_HQL) prow[lane] = ph;
                if (al != 1.f) { ac0 *= al; ac1 *= al; ac2 *= al; ac3 *= al; }
                m_run = mn;
            } else {
                if (w < QR_HQL) prow[lane] = __float2half(0.f);
            }
            __syncthreads();
            CY_STORE_V(tl);
            __syncthreads();
            if (tl + 1 < tl1) CY_LOAD_V(tl + 1);
            #pragma unroll 1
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
    if (w < QR_HQL) {
        const size_t slot = (size_t) w * ns + sp;
        if (tl0 < tl1) {
            const float l = qr_wsum(l_ln);
            *(float4 *) (pacc + slot * HD + d0) = make_float4(ac0, ac1, ac2, ac3);
            if (lane == 0) { pm[slot] = m_run; pl[slot] = l; }
        } else if (lane == 0) {
            pm[slot] = Q4_FBIG; pl[slot] = 0.f;
        }
    }
    __syncthreads();
}
__device__ __forceinline__ void cy_fl_flash(
        const __half * __restrict__ kv_k, const __half * __restrict__ kv_v, const __half * __restrict__ q16,
        float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ pacc,
        int pos, __half * buf, __half * pw, int tid, int ns, const uint8_t * keep, const int * glist = nullptr,
        const int * ptab = nullptr,
        const int8_t * __restrict__ kv_kq = nullptr, const __half * __restrict__ kv_ks = nullptr,
        const int8_t * __restrict__ kv_vq = nullptr, const __half * __restrict__ kv_vs = nullptr) {
    if (kv_kq) cy_fl_flash_impl<true>(kv_k, kv_v, q16, pm, pl, pacc, pos, buf, pw, tid, ns, keep, glist, ptab, kv_kq, kv_ks, kv_vq, kv_vs);
    else cy_fl_flash_impl<false>(kv_k, kv_v, q16, pm, pl, pacc, pos, buf, pw, tid, ns, keep, glist, ptab, nullptr, nullptr, nullptr, nullptr);
}

// Inline coalesced 32-block 8-wave GDN step (256 active waves, only 16 state VGPRs!)
// Fuses depthwise conv1d + SiLU (read-only on gdn_hist) so q4_cycle skips the intermediate
// A.conv global round-trip and its grid barrier.
struct cy_gdn_sm { float q[SS], k[SS], v[64], part[CY_W][64], dl[64], beta, dec; };
__device__ __forceinline__ void cy_gdn_step(
        const q4c_layer & L, const float * __restrict__ y,
        float * __restrict__ fo, float eps, cy_gdn_sm * g, int tid) {
    constexpr int NQ = QR_CCHL + QR_HVL * SS;
    if (blockIdx.x >= 2 * QR_HVL) return;
    const int wave = tid >> 6, lane = tid & 63;
    const int j = blockIdx.x >> 1, half = blockIdx.x & 1, kh = j % QR_HKL;
    const int col = half * 64 + lane;
    const float * __restrict__ h_g = qz_gp(L.gdn_hist);
    const float * __restrict__ w_g = qz_gp(L.conv);
    const float * __restrict__ y_g = qz_gp(y);
    float * __restrict__ fo_g = qz_gp(fo);
    auto conv_ch = [&](int c) -> float {
        const float * wc = w_g + (size_t) c * 4;
        return qr_silu(wc[0] * h_g[c] + wc[1] * h_g[QR_CCHL + c] + wc[2] * h_g[2 * QR_CCHL + c] + wc[3] * y_g[c]);
    };
    float s[16];
    float * __restrict__ st = qz_gp(L.gdn_state) + (size_t) j * SS * SS + (size_t) wave * 16 * SS + col;
    #pragma unroll
    for (int i = 0; i < 16; i++) s[i] = __builtin_nontemporal_load(st + i * SS);
    if (wave == 0) {
        const float q0 = conv_ch(kh * SS + lane), q1 = conv_ch(kh * SS + 64 + lane);
        const float qi = 1.f / sqrtf(qz_wsum_dpp(q0 * q0 + q1 * q1) + eps);
        g->q[lane] = q0 * qi; g->q[64 + lane] = q1 * qi;
    } else if (wave == 1) {
        const float k0 = conv_ch(QR_HKL * SS + kh * SS + lane), k1 = conv_ch(QR_HKL * SS + kh * SS + 64 + lane);
        const float ki = 1.f / sqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + eps);
        g->k[lane] = k0 * ki; g->k[64 + lane] = k1 * ki;
    } else if (wave == 2 && lane == 0) {
        g->beta = qr_sigm(y_g[NQ + j]);
        const float a = y_g[NQ + QR_HVL + j] + L.dt[j];
        const float sp = a > 20.f ? a : log1pf(expf(a));
        g->dec = expf(sp * L.a[j]);
    } else if (wave == 3) {
        g->v[lane] = conv_ch(2 * QR_HKL * SS + j * SS + col);
    }
    __syncthreads();
    const float * kr = g->k + wave * 16;
    const float * qr = g->q + wave * 16;
    float kreg[16], qreg[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) { kreg[i] = kr[i]; qreg[i] = qr[i]; }
    {
        const float dec = g->dec;
        float sk = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] *= dec;
            sk = __builtin_fmaf(s[i], kreg[i], sk);
        }
        g->part[wave][lane] = sk;
    }
    __syncthreads();
    if (wave == 0) {
        float sk = 0.f;
        #pragma unroll
        for (int w = 0; w < CY_W; w++) sk += g->part[w][lane];
        g->dl[lane] = (g->v[lane] - sk) * g->beta;
    }
    __syncthreads();
    {
        const float dl = g->dl[lane];
        float o = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] = __builtin_fmaf(kreg[i], dl, s[i]);
            o = __builtin_fmaf(s[i], qreg[i], o);
            __builtin_nontemporal_store(s[i], st + i * SS);
        }
        g->part[wave][lane] = o;
    }
    __syncthreads();
    if (wave == 0) {
        float o = 0.f;
        #pragma unroll
        for (int w = 0; w < CY_W; w++) o += g->part[w][lane];
        fo_g[j * SS + col] = o * (1.f / sqrtf((float) SS));
    }
}

// Multi-stream independent 1-row GDN step across T concurrent streams (each stream owns its own gdn_state).
template <int T>
__device__ __forceinline__ void cy_gdn_step_batch(
        const q4c_args * Ap, int il, float eps, cy_gdn_sm * g, int tid, int nb) {
    constexpr int NQ = QR_CCHL + QR_HVL * SS;
    const int wave = tid >> 6, lane = tid & 63;
    const int total = T * 2 * QR_HVL;
    for (int u = blockIdx.x; u < total; u += nb) {
        const int t = u / (2 * QR_HVL), b = u % (2 * QR_HVL);
        const int j = b >> 1, half = b & 1, kh = j % QR_HKL;
        const int col = half * 64 + lane;
        const q4c_layer & L = Ap[t].L[il];
        const float * conv = Ap[t].conv;
        const float * y = Ap[t].y;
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
        } else if (wave == 3) {
            g->v[lane] = conv[2 * QR_HKL * SS + j * SS + col];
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
            g->dl[lane] = (g->v[lane] - sk) * g->beta;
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
            Ap[t].fo[j * SS + col] = o * (1.f / sqrtf((float) SS));
        }
        if (u + nb < total) __syncthreads();
    }
}

// Multi-row split-K flash-decoding (T >= 2): loads each 64-pos K and V tile ONCE for all T rows.
template <int T, bool KV_Q8>
__device__ __forceinline__ void cy_fl_flash_t_impl(
        const __half * __restrict__ kv_k, const __half * __restrict__ kv_v,
        const q4c_args * Ap, int pos0, __half * buf, __half * pw, int tid, int ns,
        const uint8_t * const (&keep)[T], const int * glist,
        const int8_t * __restrict__ kv_kq, const __half * __restrict__ kv_ks,
        const int8_t * __restrict__ kv_vq, const __half * __restrict__ kv_vs) {
    const int sp = blockIdx.x;
    if (sp >= ns) return;
    __builtin_amdgcn_s_dcache_inv();
    const int w = tid >> 6, lane = tid & 63;
    const int plim_max = pos0 + T;
    // With glist (every row past the dense limit) the tiles run over the union of the rows'
    // kept pools, then every position from row 0's incomplete pool on; each row still masks
    // with its own keep, so it sees exactly its own selection.
    const int nkp = glist ? glist[0] : 0, c4 = glist ? (pos0 + 1) / CRATIO * CRATIO : 0;
    const int npv = glist ? nkp * CRATIO + (plim_max - c4) : plim_max;
#define CY_GPOS(i_) (glist ? ((i_) < nkp * CRATIO ? glist[1 + ((i_) >> 2)] * CRATIO + ((i_) & 3) : c4 + (i_) - nkp * CRATIO) : (i_))
    const int ntile = (npv + Q4_FL_TP - 1) / Q4_FL_TP;
    const int per = (ntile + ns - 1) / ns;
    const int tl0 = sp * per, tl1 = min(ntile, tl0 + per);
    const int d0 = lane * 4;
    constexpr float SC = 0.0625f * 1.4426950408889634f;
    const __half * qrow[T];
    __half * prow[T];
    float m_run[T], l_ln[T], ac[T][4];
    const int wq = w < QR_HQL ? w : 0;
    #pragma unroll
    for (int t = 0; t < T; t++) {
        qrow[t] = Ap[t].q16 + (size_t) __builtin_amdgcn_readfirstlane(wq * HD);
        prow[t] = pw + (size_t) (t * QR_HQL + wq) * Q4_FL_TP;
        m_run[t] = Q4_FBIG; l_ln[t] = 0.f;
        ac[t][0] = 0.f; ac[t][1] = 0.f; ac[t][2] = 0.f; ac[t][3] = 0.f;
    }
    if (tl0 < tl1) {
        const int * ptab = Ap[0].ptab;
        const int kp = tid >> 3, kc = tid & 7;
        const int vk = tid >> 4, vc = tid & 15;
        cy_v4 rk0, rk1, rk2, rk3, rv0, rv1, rv2, rv3;
        uint2 rkq0, rkq1, rkq2, rkq3, rvq0, rvq1, rvq2, rvq3;
        __half rks0, rks1, rks2, rks3, rvs0, rvs1, rvs2, rvs3;
#define CY_LOAD_K(tl_) do { \
            const int r_ = q4_phys_row(ptab, CY_GPOS(min((tl_) * Q4_FL_TP + kp, npv - 1))); \
            if constexpr (KV_Q8) { \
                const int8_t * src_ = kv_kq + (size_t) r_ * HD + kc * 8; \
                const int b0_ = kc >> 2; \
                rkq0 = *(const uint2 *) (src_); rkq1 = *(const uint2 *) (src_ + 64); \
                rkq2 = *(const uint2 *) (src_ + 128); rkq3 = *(const uint2 *) (src_ + 192); \
                rks0 = kv_ks[(size_t) r_ * (HD / 32) + b0_]; \
                rks1 = kv_ks[(size_t) r_ * (HD / 32) + b0_ + 2]; \
                rks2 = kv_ks[(size_t) r_ * (HD / 32) + b0_ + 4]; \
                rks3 = kv_ks[(size_t) r_ * (HD / 32) + b0_ + 6]; \
            } else { \
                const __half * src_ = kv_k + (size_t) r_ * HD + kc * 8; \
                rk0 = *(const cy_v4 *) (src_); rk1 = *(const cy_v4 *) (src_ + 64); \
                rk2 = *(const cy_v4 *) (src_ + 128); rk3 = *(const cy_v4 *) (src_ + 192); \
            } } while (0)
#define CY_STORE_K() do { \
            __half * dst_ = buf + kp * HD; const int x_ = kp & 7; \
            if constexpr (KV_Q8) { \
                *(cy_v4 *) (dst_ + (((kc +  0) ^ x_) * 8)) = cy_to_v4(q4_kv_dequant8(rkq0, rks0)); \
                *(cy_v4 *) (dst_ + (((kc +  8) ^ x_) * 8)) = cy_to_v4(q4_kv_dequant8(rkq1, rks1)); \
                *(cy_v4 *) (dst_ + (((kc + 16) ^ x_) * 8)) = cy_to_v4(q4_kv_dequant8(rkq2, rks2)); \
                *(cy_v4 *) (dst_ + (((kc + 24) ^ x_) * 8)) = cy_to_v4(q4_kv_dequant8(rkq3, rks3)); \
            } else { \
                *(cy_v4 *) (dst_ + (((kc +  0) ^ x_) * 8)) = rk0; *(cy_v4 *) (dst_ + (((kc +  8) ^ x_) * 8)) = rk1; \
                *(cy_v4 *) (dst_ + (((kc + 16) ^ x_) * 8)) = rk2; *(cy_v4 *) (dst_ + (((kc + 24) ^ x_) * 8)) = rk3; \
            } } while (0)
#define CY_LOAD_V(tl_) do { \
            const int p_ = (tl_) * Q4_FL_TP + 2 * vk; \
            const int r0_ = q4_phys_row(ptab, CY_GPOS(min(p_, npv - 1))); \
            const int r1_ = q4_phys_row(ptab, CY_GPOS(min(p_ + 1, npv - 1))); \
            if constexpr (KV_Q8) { \
                const int8_t * s0_ = kv_vq + (size_t) r0_ * HD + vc * 8; \
                const int8_t * s1_ = kv_vq + (size_t) r1_ * HD + vc * 8; \
                const int b0_ = vc >> 2; \
                rvq0 = *(const uint2 *) (s0_); rvq1 = *(const uint2 *) (s1_); \
                rvq2 = *(const uint2 *) (s0_ + 128); rvq3 = *(const uint2 *) (s1_ + 128); \
                rvs0 = kv_vs[(size_t) r0_ * (HD / 32) + b0_]; \
                rvs1 = kv_vs[(size_t) r1_ * (HD / 32) + b0_]; \
                rvs2 = kv_vs[(size_t) r0_ * (HD / 32) + b0_ + 4]; \
                rvs3 = kv_vs[(size_t) r1_ * (HD / 32) + b0_ + 4]; \
            } else { \
                const __half * s0_ = kv_v + (size_t) r0_ * HD + vc * 8; \
                const __half * s1_ = kv_v + (size_t) r1_ * HD + vc * 8; \
                rv0 = *(const cy_v4 *) (s0_); rv1 = *(const cy_v4 *) (s1_); \
                rv2 = *(const cy_v4 *) (s0_ + 128); rv3 = *(const cy_v4 *) (s1_ + 128); \
            } } while (0)
#define CY_STORE_V(tl_) do { \
            const int p_ = (tl_) * Q4_FL_TP + 2 * vk; \
            const unsigned int m0_ = p_ < npv ? ~0u : 0u, m1_ = p_ + 1 < npv ? ~0u : 0u; \
            __half * dst_ = buf + ((size_t) vk * HD + vc * 8) * 2; \
            if constexpr (KV_Q8) { \
                cy_fl_pair(cy_to_v4(q4_kv_dequant8(rvq0, rvs0)) & m0_, cy_to_v4(q4_kv_dequant8(rvq1, rvs1)) & m1_, dst_); \
                cy_fl_pair(cy_to_v4(q4_kv_dequant8(rvq2, rvs2)) & m0_, cy_to_v4(q4_kv_dequant8(rvq3, rvs3)) & m1_, dst_ + 16 * 8 * 2); \
            } else { \
                cy_fl_pair(rv0 & m0_, rv1 & m1_, dst_); cy_fl_pair(rv2 & m0_, rv3 & m1_, dst_ + 16 * 8 * 2); \
            } } while (0)
        CY_LOAD_K(tl0);
        CY_LOAD_V(tl0);
        for (int tl = tl0; tl < tl1; tl++) {
            __syncthreads();
            CY_STORE_K();
            __syncthreads();
            if (tl + 1 < tl1) CY_LOAD_K(tl + 1);
            const int p = tl * Q4_FL_TP + lane;
            float s0[T], s1[T];
            #pragma unroll
            for (int t = 0; t < T; t++) { s0[t] = 0.f; s1[t] = 0.f; }
            const __half * kr = buf + lane * HD;
            const int sw = lane & 7;
            #pragma unroll 1
            for (int c = 0; c < 32; c += 4) {
                const cy_v4 k0 = *(const cy_v4 *) (kr + ((c ^ sw) * 8));
                const cy_v4 k1 = *(const cy_v4 *) (kr + (((c + 1) ^ sw) * 8));
                const cy_v4 k2 = *(const cy_v4 *) (kr + (((c + 2) ^ sw) * 8));
                const cy_v4 k3 = *(const cy_v4 *) (kr + (((c + 3) ^ sw) * 8));
                #pragma unroll
                for (int t = 0; t < T; t++) {
                    const cy_v16 q = cy_sload16(qrow[t] + c * 8);
                    float a0 = s0[t], a1 = s1[t];
                    a0 = __builtin_amdgcn_fdot2(cy_h2(q.s0), cy_h2(k0.x), a0, false);
                    a1 = __builtin_amdgcn_fdot2(cy_h2(q.s1), cy_h2(k0.y), a1, false);
                    a0 = __builtin_amdgcn_fdot2(cy_h2(q.s2), cy_h2(k0.z), a0, false);
                    a1 = __builtin_amdgcn_fdot2(cy_h2(q.s3), cy_h2(k0.w), a1, false);
                    a0 = __builtin_amdgcn_fdot2(cy_h2(q.s4), cy_h2(k1.x), a0, false);
                    a1 = __builtin_amdgcn_fdot2(cy_h2(q.s5), cy_h2(k1.y), a1, false);
                    a0 = __builtin_amdgcn_fdot2(cy_h2(q.s6), cy_h2(k1.z), a0, false);
                    a1 = __builtin_amdgcn_fdot2(cy_h2(q.s7), cy_h2(k1.w), a1, false);
                    a0 = __builtin_amdgcn_fdot2(cy_h2(q.s8), cy_h2(k2.x), a0, false);
                    a1 = __builtin_amdgcn_fdot2(cy_h2(q.s9), cy_h2(k2.y), a1, false);
                    a0 = __builtin_amdgcn_fdot2(cy_h2(q.sa), cy_h2(k2.z), a0, false);
                    a1 = __builtin_amdgcn_fdot2(cy_h2(q.sb), cy_h2(k2.w), a1, false);
                    a0 = __builtin_amdgcn_fdot2(cy_h2(q.sc), cy_h2(k3.x), a0, false);
                    a1 = __builtin_amdgcn_fdot2(cy_h2(q.sd), cy_h2(k3.y), a1, false);
                    a0 = __builtin_amdgcn_fdot2(cy_h2(q.se), cy_h2(k3.z), a0, false);
                    a1 = __builtin_amdgcn_fdot2(cy_h2(q.sf), cy_h2(k3.w), a1, false);
                    s0[t] = a0; s1[t] = a1;
                }
            }
            const int rp = glist ? (p < npv ? CY_GPOS(p) : plim_max) : p;   // the real position
            const int pool = rp / CRATIO;
            #pragma unroll
            for (int t = 0; t < T; t++) {
                const int plim_t = pos0 + t + 1;
                const bool visible = rp < plim_t && (!keep[t] || pool >= plim_t / CRATIO || keep[t][pool]);
                const float s = visible ? (s0[t] + s1[t]) * SC : Q4_FBIG;
                const float mt = cy_fl_wmax(s);
                const float mn = fmaxf(m_run[t], mt);
                if (mn > Q4_FBIG) {
                    const float al = __builtin_amdgcn_exp2f(m_run[t] - mn);
                    const __half ph = __float2half(s > Q4_FBIG ? __builtin_amdgcn_exp2f(s - mn) : 0.f);
                    l_ln[t] = l_ln[t] * al + __half2float(ph);
                    if (w < QR_HQL) prow[t][lane] = ph;
                    if (al != 1.f) {
                        ac[t][0] *= al; ac[t][1] *= al; ac[t][2] *= al; ac[t][3] *= al;
                    }
                    m_run[t] = mn;
                } else {
                    if (w < QR_HQL) prow[t][lane] = __float2half(0.f);
                }
            }
            __syncthreads();
            CY_STORE_V(tl);
            __syncthreads();
            if (tl + 1 < tl1) CY_LOAD_V(tl + 1);
            #pragma unroll 1
            for (int k8 = 0; k8 < Q4_FL_TP / 8; k8++) {
                uint4 pp[T];
                #pragma unroll
                for (int t = 0; t < T; t++) pp[t] = *(const uint4 *) (prow[t] + k8 * 8);
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const uint4 vv = *(const uint4 *) (buf + ((size_t) (k8 * 4 + jj) * HD + d0) * 2);
                    #pragma unroll
                    for (int t = 0; t < T; t++) {
                        const unsigned int pj = jj == 0 ? pp[t].x : jj == 1 ? pp[t].y : jj == 2 ? pp[t].z : pp[t].w;
                        const cy_h2_t p2 = cy_h2(pj);
                        ac[t][0] = __builtin_amdgcn_fdot2(p2, cy_h2(vv.x), ac[t][0], false);
                        ac[t][1] = __builtin_amdgcn_fdot2(p2, cy_h2(vv.y), ac[t][1], false);
                        ac[t][2] = __builtin_amdgcn_fdot2(p2, cy_h2(vv.z), ac[t][2], false);
                        ac[t][3] = __builtin_amdgcn_fdot2(p2, cy_h2(vv.w), ac[t][3], false);
                    }
                }
            }
        }
#undef CY_LOAD_K
#undef CY_STORE_K
#undef CY_LOAD_V
#undef CY_STORE_V
    }
#undef CY_GPOS
    if (w < QR_HQL) {
        const size_t slot = (size_t) w * ns + sp;
        if (tl0 < tl1) {
            #pragma unroll
            for (int t = 0; t < T; t++) {
                const float l = qr_wsum(l_ln[t]);
                *(float4 *) (Ap[t].fl_pacc + slot * HD + d0) = make_float4(ac[t][0], ac[t][1], ac[t][2], ac[t][3]);
                if (lane == 0) { Ap[t].fl_pm[slot] = m_run[t]; Ap[t].fl_pl[slot] = l; }
            }
        } else if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; t++) { Ap[t].fl_pm[slot] = Q4_FBIG; Ap[t].fl_pl[slot] = 0.f; }
        }
    }
    __syncthreads();
}
template <int T>
__device__ __forceinline__ void cy_fl_flash_t(
        const __half * __restrict__ kv_k, const __half * __restrict__ kv_v,
        const q4c_args * Ap, int pos0, __half * buf, __half * pw, int tid, int ns,
        const uint8_t * const (&keep)[T], const int * glist = nullptr,
        const int8_t * __restrict__ kv_kq = nullptr, const __half * __restrict__ kv_ks = nullptr,
        const int8_t * __restrict__ kv_vq = nullptr, const __half * __restrict__ kv_vs = nullptr) {
    if (kv_kq) cy_fl_flash_t_impl<T, true>(kv_k, kv_v, Ap, pos0, buf, pw, tid, ns, keep, glist, kv_kq, kv_ks, kv_vq, kv_vs);
    else cy_fl_flash_t_impl<T, false>(kv_k, kv_v, Ap, pos0, buf, pw, tid, ns, keep, glist, nullptr, nullptr, nullptr, nullptr);
}

// Multi-row GDN step with lazy replay (T = 2, 3): loads gdn_state ONCE, replays n_rep
// accepted rows (0..T-1), runs row 0 (anchor), stores gdn_state ONCE, then runs rows 1..T-1
// in registers without touching gdn_state! Zero rollback copy!
template <int T>
struct cy_gdn_sm_t {
    float q[T][SS];
    float k[Q4_TMAX - 1 + T][SS];
    float part[CY_W][64];
    float dl[64];
    float beta[Q4_TMAX - 1 + T];
    float dec[Q4_TMAX - 1 + T];
};

template <int T>
__device__ __forceinline__ void cy_gdn_step_t(
        const q4c_layer & L, const q4c_args * Ap, int n_rep, float eps, cy_gdn_sm_t<T> * g, int tid) {
    constexpr int NQ = QR_CCHL + QR_HVL * SS;
    if constexpr (Q4_TP == 4) {
        if (blockIdx.x >= 4 * QR_HVL) return;
    } else {
        if (blockIdx.x >= 2 * QR_HVL) return;
    }
    const int wave = tid >> 6, lane = tid & 63;
    const int j = (Q4_TP == 4) ? (blockIdx.x >> 2) : (blockIdx.x >> 1);
    const int kh = j % QR_HKL;
    const int col = (Q4_TP == 4) ? ((blockIdx.x & 3) * 32 + lane) : ((blockIdx.x & 1) * 64 + lane);
    const bool col_ok = (Q4_TP == 4) ? (lane < 32) : true;
    // Issue all 16 HBM2 state loads FIRST so they overlap with q/k/beta/dec precomputation!
    float s[16];
    float * st = L.gdn_state + (size_t) j * SS * SS + (size_t) wave * 16 * SS + col;
    if (col_ok) {
        #pragma unroll
        for (int i = 0; i < 16; i++) s[i] = __builtin_nontemporal_load(st + i * SS);
    }

    // Precompute k, beta, dec for all (n_rep + T) rows AND q for all T verify rows across the 8 waves.
    const int total = n_rep + T;
    for (int w = wave; w < total; w += CY_W) {
        const float * conv = (w < n_rep)
                ? (L.gdn_rep_conv + (size_t) w * QR_CCHL)
                : Ap[w - n_rep].conv;
        const float * ba = (w < n_rep)
                ? (L.gdn_rep_ba + (size_t) w * 2 * QR_HVL)
                : (Ap[w - n_rep].y + NQ);
        const float k0 = conv[QR_HKL * SS + kh * SS + lane], k1 = conv[QR_HKL * SS + kh * SS + 64 + lane];
        const float ki = 1.f / sqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + eps);
        g->k[w][lane] = k0 * ki; g->k[w][64 + lane] = k1 * ki;
        if (lane == 0) {
            g->beta[w] = qr_sigm(ba[j]);
            const float a = ba[QR_HVL + j] + L.dt[j];
            const float sp = a > 20.f ? a : log1pf(expf(a));
            g->dec[w] = expf(sp * L.a[j]);
        }
    }
    for (int t = wave; t < T; t += CY_W) {
        const float * conv = Ap[t].conv;
        const float q0 = conv[kh * SS + lane], q1 = conv[kh * SS + 64 + lane];
        const float qi = 1.f / sqrtf(qz_wsum_dpp(q0 * q0 + q1 * q1) + eps);
        g->q[t][lane] = q0 * qi; g->q[t][64 + lane] = q1 * qi;
    }
    __syncthreads();

    // Replay rows (0 .. n_rep - 1): only 2 __syncthreads() per row!
    for (int r = 0; r < n_rep; ++r) {
        const float dec = g->dec[r];
        const float * kr = g->k[r] + wave * 16;
        if (col_ok) {
            float sk = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                s[i] *= dec;
                sk = __builtin_fmaf(s[i], kr[i], sk);
            }
            g->part[wave][lane] = sk;
        }
        __syncthreads();
        if (wave == 0 && col_ok) {
            float sks = 0.f;
            #pragma unroll
            for (int w = 0; w < CY_W; w++) sks += g->part[w][lane];
            const float v = L.gdn_rep_conv[(size_t) r * QR_CCHL + 2 * QR_HKL * SS + j * SS + col];
            g->dl[lane] = (v - sks) * g->beta[r];
        }
        __syncthreads();
        if (col_ok) {
            const float dl = g->dl[lane];
            #pragma unroll
            for (int i = 0; i < 16; i++) s[i] = __builtin_fmaf(kr[i], dl, s[i]);
        }
    }

    // Verify rows (t = 0 .. T - 1): store committed state right after t == 0 so it overlaps with t = 1..T-1!
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int r = n_rep + t;
        const float dec = g->dec[r];
        const float * kr = g->k[r] + wave * 16;
        const float * qt = g->q[t] + wave * 16;
        if (col_ok) {
            float sk = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                s[i] *= dec;
                sk = __builtin_fmaf(s[i], kr[i], sk);
            }
            g->part[wave][lane] = sk;
        }
        __syncthreads();
        if (wave == 0 && col_ok) {
            float sks = 0.f;
            #pragma unroll
            for (int w = 0; w < CY_W; w++) sks += g->part[w][lane];
            const float v = Ap[t].conv[2 * QR_HKL * SS + j * SS + col];
            g->dl[lane] = (v - sks) * g->beta[r];
        }
        __syncthreads();
        if (col_ok) {
            const float dl = g->dl[lane];
            float o = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                s[i] = __builtin_fmaf(kr[i], dl, s[i]);
                o = __builtin_fmaf(s[i], qt[i], o);
            }
            if (t == 0) {
                #pragma unroll
                for (int i = 0; i < 16; i++) __builtin_nontemporal_store(s[i], st + i * SS);
            }
            g->part[wave][lane] = o;
        }
        __syncthreads();
        if (wave == 0 && col_ok) {
            float os = 0.f;
            #pragma unroll
            for (int w = 0; w < CY_W; w++) os += g->part[w][lane];
            Ap[t].fo[j * SS + col] = os * (1.f / sqrtf((float) SS));
        }
        if (t + 1 < T) __syncthreads();
    }
}

// Wave-wide BF16 dot against NR rows of s_mix[D] using 128-bit streaming buffer loads (aux=3).
// Reads native GGUF BF16 indexer weights (2x less HBM traffic than FP32, exact same float bits).
template <int NR>
__device__ __forceinline__ void cy_bf16_dot_2k(
        const uint16_t * __restrict__ base, int row, const float * __restrict__ s_mix,
        int nr, int lane, float (&acc)[NR]) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) row);
    const __amdgpu_buffer_rsrc_t rbuf = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_sptr((const char *) base) + rb * (D * 2)), (short) 0, D * 2, 0x00027000);
    #pragma unroll
    for (int k = 0; k < NR; ++k) acc[k] = 0.f;
    #pragma unroll
    for (int i = 0; i < D / 8; i += 64) {
        const int idx = i + lane;
        const uint4 w = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, (unsigned int) (idx * 16), 0, 3));
        const float f0 = __uint_as_float(w.x << 16), f1 = __uint_as_float(w.x & 0xffff0000u);
        const float f2 = __uint_as_float(w.y << 16), f3 = __uint_as_float(w.y & 0xffff0000u);
        const float f4 = __uint_as_float(w.z << 16), f5 = __uint_as_float(w.z & 0xffff0000u);
        const float f6 = __uint_as_float(w.w << 16), f7 = __uint_as_float(w.w & 0xffff0000u);
        #pragma unroll
        for (int k = 0; k < NR; ++k) {
            if (k < nr) {
                const float4 * xm = (const float4 *) (s_mix + k * D);
                const float4 x0 = xm[idx * 2 + 0], x1 = xm[idx * 2 + 1];
                acc[k] = __builtin_fmaf(f0, x0.x, acc[k]); acc[k] = __builtin_fmaf(f1, x0.y, acc[k]);
                acc[k] = __builtin_fmaf(f2, x0.z, acc[k]); acc[k] = __builtin_fmaf(f3, x0.w, acc[k]);
                acc[k] = __builtin_fmaf(f4, x1.x, acc[k]); acc[k] = __builtin_fmaf(f5, x1.y, acc[k]);
                acc[k] = __builtin_fmaf(f6, x1.z, acc[k]); acc[k] = __builtin_fmaf(f7, x1.w, acc[k]);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < NR; ++k) if (k < nr) acc[k] = qr_wsum(acc[k]);
}

// cy_bf16_dot_2k with each row's activations behind its own pointer (rows that do not fit
// s_mix): every row's sum is the same arithmetic, so the same bits
template <int NR>
__device__ __forceinline__ void cy_bf16_dot_2k_p(
        const uint16_t * __restrict__ base, int row, const float * const * xs, int lane, float (&acc)[NR]) {
    const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) row);
    const __amdgpu_buffer_rsrc_t rbuf = __builtin_amdgcn_make_buffer_rsrc(
            (void *) (qz_sptr((const char *) base) + rb * (D * 2)), (short) 0, D * 2, 0x00027000);
    #pragma unroll
    for (int k = 0; k < NR; ++k) acc[k] = 0.f;
    #pragma unroll
    for (int i = 0; i < D / 8; i += 64) {
        const int idx = i + lane;
        const uint4 w = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, (unsigned int) (idx * 16), 0, 3));
        const float f0 = __uint_as_float(w.x << 16), f1 = __uint_as_float(w.x & 0xffff0000u);
        const float f2 = __uint_as_float(w.y << 16), f3 = __uint_as_float(w.y & 0xffff0000u);
        const float f4 = __uint_as_float(w.z << 16), f5 = __uint_as_float(w.z & 0xffff0000u);
        const float f6 = __uint_as_float(w.w << 16), f7 = __uint_as_float(w.w & 0xffff0000u);
        #pragma unroll
        for (int k = 0; k < NR; ++k) {
            const float4 * xm = (const float4 *) xs[k];
            const float4 x0 = xm[idx * 2 + 0], x1 = xm[idx * 2 + 1];
            acc[k] = __builtin_fmaf(f0, x0.x, acc[k]); acc[k] = __builtin_fmaf(f1, x0.y, acc[k]);
            acc[k] = __builtin_fmaf(f2, x0.z, acc[k]); acc[k] = __builtin_fmaf(f3, x0.w, acc[k]);
            acc[k] = __builtin_fmaf(f4, x1.x, acc[k]); acc[k] = __builtin_fmaf(f5, x1.y, acc[k]);
            acc[k] = __builtin_fmaf(f6, x1.z, acc[k]); acc[k] = __builtin_fmaf(f7, x1.w, acc[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < NR; ++k) acc[k] = qr_wsum(acc[k]);
}

// one thread's slice of a D-wide vector: global thread index
__device__ __forceinline__ int cy_gt() { return blockIdx.x * CY_T + threadIdx.x; }

// the wait on one exchange flag word (cy_wait_flag: word 0; q4_verify's rows: 1 + t)
__device__ __forceinline__ void cy_wait_flag_at(const q4c_args & A, const unsigned int * flag, unsigned int xs) {
    const long long t0 = clock64();
    for (unsigned int spin = 0;; ++spin) {
        const unsigned int v = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int) (v - xs) >= 0) return;
        if ((spin & 63u) == 63u) {
            if (__hip_atomic_load(&A.xerr[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
            if (clock64() - t0 > QZ_XSPIN) {
                if (atomicCAS(&A.xerr[1], 0, 1) == 0) { A.xerr[2] = 1; A.xerr[3] = (int) xs; A.xerr[4] = (int) v; }
                return;
            }
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

__device__ __forceinline__ void cy_wait_flag(const q4c_args & A, unsigned int xs) {
    const long long t0 = clock64();
    for (unsigned int spin = 0;; ++spin) {
        const unsigned int v = __hip_atomic_load(A.xflag_mine, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int) (v - xs) >= 0) return;
        if ((spin & 63u) == 63u) {
            if (__hip_atomic_load(&A.xerr[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
            if (clock64() - t0 > QZ_XSPIN) {
                if (atomicCAS(&A.xerr[1], 0, 1) == 0) { A.xerr[2] = 1; A.xerr[3] = (int) xs; A.xerr[4] = (int) v; }
                return;
            }
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

#if Q4_PP == 2
__device__ __forceinline__ void cy_pp_wait_flag(const q4c_args & A, unsigned int pps) {
    const long long t0 = clock64();
    for (unsigned int spin = 0;; ++spin) {
        const unsigned int v = __hip_atomic_load(A.pp_flag_mine, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int) (v - pps) >= 0) return;
        if ((spin & 63u) == 63u) {
            if (__hip_atomic_load(&A.xerr[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
            if (clock64() - t0 > QZ_XSPIN) {
                if (atomicCAS(&A.xerr[1], 0, 1) == 0) { A.xerr[2] = 2; A.xerr[3] = (int) pps; A.xerr[4] = (int) v; }
                return;
            }
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

template <int T, bool WITH_TAP0 = false>
__device__ __forceinline__ void cy_pp_push_R(const q4c_args * Ap, unsigned int pps, int nb) {
    float4 * dst = (float4 *) (Ap[0].pp_in_dst + (size_t) (pps & 1) * T * Q4_PP_ROW);
    const int gt = blockIdx.x * CY_T + threadIdx.x;
    const int stride = nb * CY_T;
    const bool push_t0 = WITH_TAP0 && (Ap[0].df_taps != nullptr);
    #pragma unroll
    for (int row = 0; row < T; ++row) {
        const float4 * src = (const float4 *) Ap[row].R;
        float4 * drow = dst + (size_t) row * (Q4_PP_ROW / 4);
        for (int i = gt; i < HCD / 4; i += stride) drow[i] = src[i];
        if (push_t0) {
            const float4 * tsrc = (const float4 *) (Ap[0].df_taps + (size_t) (row * 5) * D);
            float4 * tdrow = drow + HCD / 4;
            for (int i = gt; i < D / 4; i += stride) tdrow[i] = tsrc[i];
        }
    }
}

template <int T, bool WITH_TAP0 = false>
__device__ __forceinline__ void cy_pp_pull_R(const q4c_args * Ap, unsigned int pps, int nb) {
    const qz_v4u * src = (const qz_v4u *) (Ap[0].pp_in_mine + (size_t) (pps & 1) * T * Q4_PP_ROW);
    const int gt = blockIdx.x * CY_T + threadIdx.x;
    const int stride = nb * CY_T;
    const bool pull_t0 = WITH_TAP0 && (Ap[0].df_taps != nullptr);
    #pragma unroll
    for (int row = 0; row < T; ++row) {
        float4 * drow = (float4 *) Ap[row].R;
        const qz_v4u * srow = src + (size_t) row * (Q4_PP_ROW / 4);
        for (int i = gt; i < HCD / 4; i += stride)
            drow[i] = __builtin_bit_cast(float4, __builtin_nontemporal_load(srow + i));
        if (pull_t0) {
            float4 * tdrow = (float4 *) (Ap[0].df_taps + (size_t) (row * 5) * D);
            const qz_v4u * tsrow = srow + HCD / 4;
            for (int i = gt; i < D / 4; i += stride)
                tdrow[i] = __builtin_bit_cast(float4, __builtin_nontemporal_load(tsrow + i));
        }
    }
}
#endif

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
        qsa_fast12_storage fast12;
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
#if Q4_PP == 2
    const int stage = DRAFT ? 1 : Ap[0].stage;
    unsigned int pps = DRAFT ? 0u : (*(volatile unsigned int *) Ap[0].pp_seq + 1u);
    const int sub_begin = (!DRAFT && stage == 1) ? 2 * Q4_SPLIT : 0;
    const int sub_end   = (!DRAFT && stage == 0) ? (2 * Q4_SPLIT - 1) : (2 * layers);
#else
    constexpr int sub_begin = 0;
    constexpr int sub_end   = 2 * layers;
#endif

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
#if Q4_PP == 2
        if (stage == 1) {
            if (blockIdx.x == 0 && tid == 0) cy_pp_wait_flag(Ap[0], pps);
            bar();
            __builtin_amdgcn_buffer_wbinvl1();
            cy_pp_pull_R<T>(Ap, pps, nb);
        } else
#endif
        {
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
            bar();
            if (blockIdx.x == 0) {
#if Q4_TP == 4
                const uint64_t own_b = cy_bf16_pack4(((const float4 *) A.part)[tid]);
                ((uint64_t *) (A.xin_px + (size_t) (xs & 1) * D))[tid] = own_b;
                __syncthreads();
                if (tid == 0) {
                    __threadfence_system();
                    __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    cy_wait_flag(A, xs);
                }
                __syncthreads();
                __builtin_amdgcn_buffer_wbinvl1();
                const float4 own0 = cy_bf16_unpack4(own_b);
                const uint64_t * px0 = (const uint64_t *) (A.xin_mine + (size_t) (xs & 1) * D) + tid;
                const float4 p1 = cy_bf16_unpack4(__builtin_nontemporal_load(px0));
                const float4 pr = (A.card & 1) == 0
                        ? make_float4(__fadd_rn(own0.x, p1.x), __fadd_rn(own0.y, p1.y), __fadd_rn(own0.z, p1.z), __fadd_rn(own0.w, p1.w))
                        : make_float4(__fadd_rn(p1.x, own0.x), __fadd_rn(p1.y, own0.y), __fadd_rn(p1.z, own0.z), __fadd_rn(p1.w, own0.w));
                ((uint64_t *) (A.xin_px2 + (size_t) (xs & 1) * D))[tid] = cy_bf16_pack4(pr);
                __syncthreads();
                if (tid == 0) {
                    __threadfence_system();
                    __hip_atomic_store(A.xflag_px2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
#else
                ((float4 *) (A.xin_px + (size_t) (xs & 1) * D))[tid] = ((const float4 *) A.part)[tid];
                __syncthreads();
                if (tid == 0) {
                    __threadfence_system();
                    __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
#endif
            }
            if (blockIdx.x < HC) {
                const int s = blockIdx.x;
                if (tid == 0) {
                    cy_wait_flag(A, xs);
#if Q4_TP == 4
                    cy_wait_flag_at(A, A.xflag_mine2, xs);
#endif
                }
                __syncthreads();
                __builtin_amdgcn_buffer_wbinvl1();
                const float inj_s = 2.f * qr_sigm(A.inj[s]);
#if Q4_TP == 4
                const float4 own = cy_bf16_unpack4(cy_bf16_pack4(((const float4 *) A.part)[tid]));
                const uint64_t * px = (const uint64_t *) (A.xin_mine + (size_t) (xs & 1) * D) + tid;
                const float4 peer = cy_bf16_unpack4(__builtin_nontemporal_load(px));
                const float4 pair = (A.card & 1) == 0
                        ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
                        : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
                const float4 pair_b = cy_bf16_unpack4(cy_bf16_pack4(pair));
                const uint64_t * px2 = (const uint64_t *) (A.xin_mine2 + (size_t) (xs & 1) * D) + tid;
                const float4 peer2 = cy_bf16_unpack4(__builtin_nontemporal_load(px2));
                const float4 v = A.card < 2
                        ? make_float4(__fadd_rn(pair_b.x, peer2.x), __fadd_rn(pair_b.y, peer2.y), __fadd_rn(pair_b.z, peer2.z), __fadd_rn(pair_b.w, peer2.w))
                        : make_float4(__fadd_rn(peer2.x, pair_b.x), __fadd_rn(peer2.y, pair_b.y), __fadd_rn(peer2.z, pair_b.z), __fadd_rn(peer2.w, pair_b.w));
#else
                const float4 own = ((const float4 *) A.part)[tid];
                const float * px = A.xin_mine + (size_t) (xs & 1) * D + tid * 4;
                const float4 peer = __builtin_bit_cast(float4, __builtin_nontemporal_load((const qz_v4u *) px));
                const float4 v = (A.card & 1) == 0
                        ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
                        : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
#endif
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
        const bool pre_q = sub_i > sub_begin && (DRAFT || sub_i != 2 * PLE_LAYER);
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
            cy_gdn_step(L, A.y, A.fo, eps, &sm.w.gdn, tid);
            bar();
            // Shift GDN conv history after all GDN blocks have read it (zero extra barrier).
            for (int c = cy_gt(); c < QR_CCHL; c += nb * CY_T) {
                float * h = L.gdn_hist;
                h[c] = h[QR_CCHL + c];
                h[QR_CCHL + c] = h[2 * QR_CCHL + c];
                h[2 * QR_CCHL + c] = A.y[c];
            }
            // Single-pass 16-head parallel float4 RMS norm + ssm_norm * sigmoid(z) + DPP Q8 quant (1 sync total!)
            {
                if (tid < QR_HVL * SS / 4) {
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
                }
                __syncthreads();
            }
            if constexpr (Q4_TP == 4) cy_gemv_1k_paired(L.ssm_out, D, s_aq, s_as, [&](int r, float v) { push(r, v); });
            else                      cy_gemv_2k_paired(L.ssm_out, D, s_aq, s_as, [&](int r, float v) { push(r, v); });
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
                        float acc[1];
                        cy_bf16_dot_2k<1>(key ? L.index.wk_bf16 : L.index.wq_bf16, key ? r : (r - IDXD), s_mix, 1, lane, acc);
                        if (lane == 0) {
                            if (key) L.index.raw[(size_t) q4_phys_row(A.ptab, pos) * IDXD + r] = __float2half(acc[0]);
                            else A.index_q[r - IDXD] = acc[0];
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
                        const float th = (float) (pos + A.rope_shift) * powf(A.rope_base, -2.f * i / ROPE);
                        const float c = cosf(th), sn = sinf(th);
                        o = tid < ROPE / 2 ? sm.w.x[i] * c - sm.w.x[i + ROPE / 2] * sn : sm.w.x[i] * sn + sm.w.x[i + ROPE / 2] * c;
                    }
                    if (h < QR_HQL) A.q16[h * HD + tid] = __float2half(o);
                    else {
                        const int pr = q4_phys_row(A.ptab, pos);
                        if (L.kc_q) { q4_kv_store_q8(o, L.kc_q, L.kc_s, (size_t) pr, tid); q4_kv_store_q8(A.vr[tid], L.vc_q, L.vc_s, (size_t) pr, tid); }
                        else { L.kc[(size_t) pr * HD + tid] = __float2half(o); L.vc[(size_t) pr * HD + tid] = __float2half(A.vr[tid]); }
                    }
                }
                __syncthreads();
            }
            const int complete = (pos + 1) / CRATIO;
            if (index && blockIdx.x == QR_HQL + 1) {
                if (wave < NIDX && sparse)
                    cy_qsa_query(A, L.index, A.index_q + wave * IDXD, pos);
                if (wave == NIDX && (pos + 1) % CRATIO == 0)
                    cy_qsa_pool(A, L.index, complete - 1);
            }
            bar();
            if (sparse) {
                qsa_scores(L.index.pooled, A.index_q, A.index_scores, complete,
                           wave * nb + blockIdx.x, nb * CY_W, A.ptab);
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
                        sparse ? A.index_keep : nullptr, gather ? A.index_list : nullptr, A.ptab,
                        L.kc_q, L.kc_s, L.vc_q, L.vc_s);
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
            if constexpr (Q4_TP == 4) cy_gemv_1k_paired(L.wo, D, s_aq, s_as, [&](int r, float v) { push(r, v); });
            else                      cy_gemv_2k_paired(L.wo, D, s_aq, s_as, [&](int r, float v) { push(r, v); });
        }
        } else {
            // ---- MoE FFN
            constexpr int FL = FFE / Q4_TP, FSL = FFS / Q4_TP;
            // F1: balanced single-pass 384-task schedule (<= 480 waves): 128 x 2-row gs/us + 256 router!
            {
                const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                for (int task = gw; task < FSL / 2 + NE; task += nw) {
                    if (task < FSL / 2) {
                        const int r0 = task * 2;
                        float g0, u0, g1, u1;
                        cy_dot_2k_pair(L.gs, L.us, r0,     s_aq, s_as, lane, g0, u0);
                        cy_dot_2k_pair(L.gs, L.us, r0 + 1, s_aq, s_as, lane, g1, u1);
                        if (lane == 0) {
                            A.g[NE_USED * FL + r0]     = g0; A.u[NE_USED * FL + r0]     = u0;
                            A.g[NE_USED * FL + r0 + 1] = g1; A.u[NE_USED * FL + r0 + 1] = u1;
                        }
                    } else {
                        const int rr = task - FSL / 2;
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
                for (int i = tid; i < CY_ACT / 4; i += CY_T) q4_act(i);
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
                constexpr int FL_S = FL / 32;
                const unsigned int voff = (unsigned int) (sub * (int) deldv + li * 16);
                const unsigned int soff = (unsigned int) ((sub * FL_S + k32) * 2);
                const unsigned int vlim = (unsigned int) (8 * deldv);
                const unsigned int slim = (unsigned int) (8 * FL_S * 2);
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
                        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p0 * FL_S), (short) 0, slim, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + p1 * deldv), (short) 0, vlim, 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p1 * FL_S), (short) 0, slim, 0x00027000);
                        if constexpr (FL == 128) {
                            qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
                            const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 3);
                            const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
                            const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3);
                            asm volatile ("" : "+v"(w0a.x) : "v"(w1a.w), "v"(sh1a));
                            {
                                const uint4 a0 = *(const uint4 *) (s_aq + k * FL + li * 16);
                                const float sa0 = s_as[k * FL_S + k32];
                                int dta = 0;
                                DOT4(dta, w0a.x, a0.x); DOT4(dta, w0a.y, a0.y); DOT4(dta, w0a.z, a0.z); DOT4(dta, w0a.w, a0.w);
                                dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                                float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sh0a)) * sa0) : 0.f;
                                v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
                                v += __shfl_xor(v, 4, 8);
                                acc += s_wts[k] * v;
                            }
                            {
                                const uint4 a0 = *(const uint4 *) (s_aq + (k + 1) * FL + li * 16);
                                const float sa0 = s_as[(k + 1) * FL_S + k32];
                                int dta = 0;
                                DOT4(dta, w1a.x, a0.x); DOT4(dta, w1a.y, a0.y); DOT4(dta, w1a.z, a0.z); DOT4(dta, w1a.w, a0.w);
                                dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                                float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sh1a)) * sa0) : 0.f;
                                v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
                                v += __shfl_xor(v, 4, 8);
                                acc += s_wts[k + 1] * v;
                            }
                        } else {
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
                                const float sa0 = s_as[k * FL_S + k32], sa1 = s_as[k * FL_S + 4 + k32];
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
                                const float sa0 = s_as[(k + 1) * FL_S + k32], sa1 = s_as[(k + 1) * FL_S + 4 + k32];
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
                    }
                    {
                        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dsv_base + db * dsldv), (short) 0, (unsigned int) (8 * dsldv), 0x00027000);
                        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (dss_base + db * FL_S), (short) 0, slim, 0x00027000);
                        if constexpr (FL == 128) {
                            const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                            const unsigned short sha = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
                            const uint4 a0 = *(const uint4 *) (s_aq + NE_USED * FL + li * 16);
                            const float sa0 = s_as[NE_USED * FL_S + k32];
                            int dta = 0;
                            DOT4(dta, w0.x, a0.x); DOT4(dta, w0.y, a0.y); DOT4(dta, w0.z, a0.z); DOT4(dta, w0.w, a0.w);
                            dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                            float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sha)) * sa0) : 0.f;
                            v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
                            v += __shfl_xor(v, 4, 8);
                            acc += sg0 * v;
                        } else {
                            const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 128u, 0, 3));
                            const unsigned short sha = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
                            const unsigned short shb = __builtin_amdgcn_raw_buffer_load_b16(rs, soff + 8u, 0, 3);
                            const uint4 a0 = *(const uint4 *) (s_aq + NE_USED * FL + li * 16);
                            const uint4 a1 = *(const uint4 *) (s_aq + NE_USED * FL + 128 + li * 16);
                            const float sa0 = s_as[NE_USED * FL_S + k32], sa1 = s_as[NE_USED * FL_S + 4 + k32];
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
                    }
                    if (li == 0 && d < D) push(d, acc);
                }
            }
        }
        const int next_sub = sub_i + 1;
        const float * next_nw = (next_sub > sub_end) ? nullptr
                              : ((!DRAFT && next_sub == 2 * PLE_LAYER) ? nullptr
                              : (next_sub == 2 * layers ? A.head_norm : A.L[next_sub >> 1].hc_norm[next_sub & 1]));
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

    for (int sub_i = sub_begin; sub_i <= sub_end; ++sub_i) {
        #pragma unroll 1
        for (int row = 0; row < T; ++row) phase(Ap[row], row, sub_i);
    }
#if Q4_PP == 2
    if constexpr (!DRAFT) {
        if (stage == 0) {
            cy_pp_push_R<T>(Ap, pps, nb);
            bar();
            if (blockIdx.x == 0 && tid == 0) {
                __threadfence_system();
                __hip_atomic_store(Ap[0].pp_flag_dst, pps, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                *(volatile unsigned int *) Ap[0].xseq = xs;
                *(volatile unsigned int *) Ap[0].pp_seq = pps;
            }
            return;
        }
    }
#endif

    // The verifier shares each vocabulary weight load across both target rows.
    float bv[T]; int bi[T];
    #pragma unroll
    for (int row = 0; row < T; ++row) { bv[row] = -INFINITY; bi[row] = 0x7fffffff; }
    auto put = [&](int row, int r, float v) {
        Ap[row].logits[r] = v;
        if (v > bv[row] || (v == bv[row] && r < bi[row])) { bv[row] = v; bi[row] = r; }
    };
    if constexpr (T == 1) {
        cy_vocab_gemv<1>(Ap[0].out_w, Ap[0].nvl, s_aq, s_as, [&](int, int r, float v) { put(0, r, v); });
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
#if Q4_PP == 2
        if constexpr (!DRAFT) *(volatile unsigned int *) Ap[0].pp_seq = pps;
#endif
    }
}

// ---- Hardware-ceiling 2-row persistent verifier ----
// Shares every trunk weight load (GR, GDN, Attn, MoE router/shared/deduplicated experts, PLE,
// lm_head), batches TP2 P2P exchanges (80 instead of 160), shares KV cache loads in flash-decoding,
// and uses lazy 1-row GDN & PLE replay (1 load + 1 store of gdn_state, zero rollback copies).
// Multi-row bit-exact verify megakernel for T = 2, 3, 4 (T = 8 uses qwen4_verify_graph.h).
// QZ_Q4_MSCHK=3 profile: block 0 stamps every grid barrier of q4_verify with the section
// that just ended: sub-layer * 16 + 0 PLE, 1 norm + hc_down, 4 hc_up mix, 2 op (its later
// segments 9 .. 15, one per grid barrier inside it), 3 TP exchange; -1 the embedding
static __device__ unsigned long long q4_prof_t[4096];
static __device__ int q4_prof_s[4096];
static __device__ int q4_prof_n;
static __device__ int q4_prof_on;
// per block: when it reached grid barrier kb (its work done, stores drained), [kb][block]
static __device__ unsigned long long q4_prof_arr[1024 * 64];

// q4_verify's per-row pointers, copied from the rows' args into LDS once per launch: an
// access through Ap[t].<ptr> is a scalar load 30 KB apart per row (the kernel's scalar
// registers are spilled, so it repeats inside loops) and the data load waits on it
struct q4_rowp {
    float * R, * inv, * li, * inj, * mixed, * y, * conv, * fo, * qg, * kr, * vr, * ao, * part, * g, * u, * sg, * emb, * key, * val, * logits, * logits_r, * best_v, * as8k, * fl_pm, * fl_pl, * fl_pacc, * index_q, * index_scores, * ple_hist;
    int8_t * aq8k;
    __half * q16;
    uint8_t * index_keep;
    int * index_list, * best_i;
    const int * ptab;
};

template <int T, bool SPARSE = false, bool BATCH = false>
__global__ void __launch_bounds__(CY_T) q4_verify(qz_barrier_state * bst, const q4c_args * Ap,
                                                  const q4c_batch * batch_p, int pos0, int n_rep,
                                                  int * out_best) {
    static_assert(T >= 2 && T <= 8, "q4_verify supports T in [2..8]");
    static_assert(T <= 4 || BATCH, "q4_verify: more than 4 rows only as a batch (solo T = 8 is the graph verifier)");
    __shared__ __attribute__((aligned(16))) union {
        struct {
            int8_t aq[T * (CY_ACT > D ? CY_ACT : D)];
            float as[T * ((CY_ACT > D ? CY_ACT : D) / 32)];
            union {
                float mix[T <= 4 ? T * D : 1];
                float down[CY_W * 8 * T * NE_USED];
            };
            float x[HD];
            float ws[65];
        } w;
        cy_gdn_sm_t<T> gdn;
        cy_gdn_sm gdn_b;
        struct {
            __half buf[Q4_FL_TP * HD];
            __half pw[T * QR_HQL * Q4_FL_TP];
        } fl;
        qsa_sort<CY_T>::storage_type index_sort;
        qsa_radix_storage<CY_T> index_radix;
        qsa_fast12_storage fast12;
    } sm;
    int8_t * const s_aq = sm.w.aq;
    float * const s_as = sm.w.as;
    float * const s_mix = sm.w.mix;
    __shared__ float s_red[CY_W];
    __shared__ float s_red2[T][CY_W];
    __shared__ float s_red4[T][CY_W][HC];
    __shared__ float s_inv[T][HC], s_g[T][HC];
    __shared__ float s_wts[T][NE_USED];
    __shared__ int s_ids[T][NE_USED];
    __shared__ int s_ueid[T * NE_USED];
    __shared__ int s_uslot[T * NE_USED][T];
    __shared__ unsigned int s_umask[T * NE_USED];
    __shared__ int s_nu;
    const int tid_k = threadIdx.x, nb = gridDim.x;
    int tid = tid_k;
    int wave = tid >> 6, lane = tid & 63;
    int kb = 0;
    int sec = -1;
    // per-row loops of global reads: fully unrolled past 4 rows, the loads in flight cost more than they hide
    constexpr int QU2 = T > 4 ? 2 : T;
    const bool prof = q4_prof_on != 0;
    if (prof && blockIdx.x == 0 && tid_k == 0) { q4_prof_t[0] = __builtin_amdgcn_s_memrealtime(); q4_prof_s[0] = -1; }
    auto bar = [&]() {
        if (prof && kb + 1 < 1024) {
            asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            __syncthreads();
            if (tid_k == 0) q4_prof_arr[(kb + 1) * 64 + blockIdx.x] = __builtin_amdgcn_s_memrealtime();
        }
        qz_grid_barrier(bst, ++kb);
        if (prof && blockIdx.x == 0 && tid_k == 0 && kb < 4096) {
            q4_prof_t[kb] = __builtin_amdgcn_s_memrealtime(); q4_prof_s[kb] = sec; q4_prof_n = kb;
        }
        // the op's segments number themselves: 2, then 9, 10, ...
        if (sec >= 0 && ((sec & 15) == 2 || (sec & 15) >= 9)) sec = (sec & ~15) | min((sec & 15) == 2 ? 9 : (sec & 15) + 1, 15);
    };
    unsigned int xs = *(volatile unsigned int *) Ap[0].xseq;
    const float eps = Ap[0].eps;
    __shared__ q4_rowp s_rp[T];
    if (tid_k < T) {
        const q4c_args & Ar = Ap[tid_k];
        q4_rowp & P = s_rp[tid_k];
        P.R = Ar.R;
        P.inv = Ar.inv;
        P.li = Ar.li;
        P.inj = Ar.inj;
        P.mixed = Ar.mixed;
        P.y = Ar.y;
        P.conv = Ar.conv;
        P.fo = Ar.fo;
        P.qg = Ar.qg;
        P.kr = Ar.kr;
        P.vr = Ar.vr;
        P.ao = Ar.ao;
        P.part = Ar.part;
        P.g = Ar.g;
        P.u = Ar.u;
        P.sg = Ar.sg;
        P.emb = Ar.emb;
        P.key = Ar.key;
        P.val = Ar.val;
        P.logits = Ar.logits;
        P.logits_r = Ar.logits_r;
        P.best_v = Ar.best_v;
        P.as8k = Ar.as8k;
        P.fl_pm = Ar.fl_pm;
        P.fl_pl = Ar.fl_pl;
        P.fl_pacc = Ar.fl_pacc;
        P.index_q = Ar.index_q;
        P.index_scores = Ar.index_scores;
        P.ple_hist = Ar.ple_hist;
        P.aq8k = Ar.aq8k;
        P.q16 = Ar.q16;
        P.index_keep = Ar.index_keep;
        P.index_list = Ar.index_list;
        P.best_i = Ar.best_i;
        P.ptab = Ar.ptab;
    }
    __syncthreads();
#if Q4_PP == 2
    const int stage = Ap[0].stage;
    unsigned int pps = *(volatile unsigned int *) Ap[0].pp_seq + 1u;
    const int sub_begin = (stage == 1) ? 2 * Q4_SPLIT : 0;
    const int sub_end   = (stage == 0) ? (2 * Q4_SPLIT - 1) : (2 * NL);
    if (stage == 1) {
        if (blockIdx.x == 0 && tid == 0) cy_pp_wait_flag(Ap[0], pps);
        bar();
        __builtin_amdgcn_buffer_wbinvl1();
        cy_pp_pull_R<T, (Q4_SPLIT > DF_TAP_LAYERS[0])>(Ap, pps, nb);
    } else
#else
    constexpr int sub_begin = 0;
    constexpr int sub_end   = 2 * NL;
#endif
    {
        // Embeddings for all T rows
        #pragma unroll
        for (int row = 0; row < T; ++row) {
            const auto & A = Ap[row];
            const int tok = batch_p->tok[row];
            for (int i = cy_gt(); i < D; i += nb * CY_T) {
                const float v = (float) A.emb_v[(int64_t) tok * A.emb_ld + i] * __half2float(A.emb_s[(int64_t) tok * (D / 32) + i / 32]);
                #pragma unroll
                for (int h = 0; h < HC; ++h) A.R[h * D + i] = v;
            }
        }
    }
    bar();

    auto mix12_t = [&](const float * nw, const qw & di, const qw & up, bool has_inj, bool pre_quant) {
        {
            const int base = wave * 1024 + lane * 16;
            const int k32 = lane >> 1;
            if (!pre_quant) {
                if (blockIdx.x == 0) {
                    const int stream = wave >> 1;
                    const float4 * np = (const float4 *) (nw + base);
                    const float4 n0 = np[0], n1 = np[1], n2 = np[2], n3 = np[3];
                    #pragma unroll 1
                    for (int t = 0; t < T; ++t) {
                        const float4 * rp = (const float4 *) (s_rp[t].R + base);
                        float4 r0 = rp[0], r1 = rp[1], r2 = rp[2], r3 = rp[3];
                        float ss = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w
                                 + r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w
                                 + r2.x * r2.x + r2.y * r2.y + r2.z * r2.z + r2.w * r2.w
                                 + r3.x * r3.x + r3.y * r3.y + r3.z * r3.z + r3.w * r3.w;
                        ss = qz_wsum_dpp(ss);
                        if (lane == 0) s_red2[t][wave] = ss;
                        __syncthreads();
                        const float iv = rsqrtf((s_red2[t][stream * 2] + s_red2[t][stream * 2 + 1]) / D + eps);
                        if (tid < HC)
                            s_rp[t].inv[tid] = rsqrtf((s_red2[t][tid * 2] + s_red2[t][tid * 2 + 1]) / D + eps);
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
                        if ((lane & 1) == 0) s_rp[t].as8k[wave * 32 + k32] = qz_q8_scale(d);
                        auto pk4 = [&](float4 v) -> unsigned int {
                            return ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
                                 | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
                                 | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
                                 | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
                        };
                        *(uint4 *) (s_rp[t].aq8k + base) = make_uint4(pk4(r0), pk4(r1), pk4(r2), pk4(r3));
                    }
                }
                bar();
            }
            const unsigned int voff = (unsigned int) base;
            const unsigned int soff = (unsigned int) ((wave * 32 + k32) * 2);
            const char * dv_base = qz_sptr((const char *) di.v);
            const __half * ds_base = qz_sptr(di.s);
            const int64_t ldv = di.ldv;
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
                // every row's activations in flight with the weights (not one row at a time)
                uint4 qa[T];
                float sa[T];
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    qa[t] = *(const uint4 *) (s_rp[t].aq8k + base);
                    sa[t] = s_rp[t].as8k[wave * 32 + k32];
                }
                asm volatile ("" : "+v"(w[0].x) : "v"(w[3].w), "v"(sh[3]));
                const float sw0 = __half2float(__ushort_as_half(sh[0]));
                const float sw1 = __half2float(__ushort_as_half(sh[1]));
                const float sw2 = __half2float(__ushort_as_half(sh[2]));
                const float sw3 = __half2float(__ushort_as_half(sh[3]));
                const float sw4 = r4 < di.N ? __half2float(__ushort_as_half(sh4)) : 0.f;
                if constexpr (T >= 4) {
                    // every row's 4 (+1) sums reduced together and written by the lanes that
                    // hold them (cy_tsum: cy_wsum_even32_batch's lane pairs, the same bits)
                    float v4[32], v1[8];
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) v4[i] = 0.f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) v1[i] = 0.f;
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const uint4 qat = qa[t];
                        const float sat = sa[t];
                        #pragma unroll
                        for (int k = 0; k < 4; k++) {
                            int dt = 0;
                            DOT4(dt, w[k].x, qat.x); DOT4(dt, w[k].y, qat.y); DOT4(dt, w[k].z, qat.z); DOT4(dt, w[k].w, qat.w);
                            dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
                            const float sw = k == 0 ? sw0 : (k == 1 ? sw1 : (k == 2 ? sw2 : sw3));
                            v4[4 * t + k] = (float) dt * sw * sat;
                        }
                        if (r4 < di.N) {
                            int dt = 0;
                            DOT4(dt, w4.x, qat.x); DOT4(dt, w4.y, qat.y); DOT4(dt, w4.z, qat.z); DOT4(dt, w4.w, qat.w);
                            dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
                            v1[t] = (float) dt * sw4 * sat;
                        }
                    }
                    cy_tsum<32>(v4, lane);
                    if ((lane & 1) == 0) {
                        const int i = lane >> 1, t = i >> 2, k = i & 3;
                        if (t < T) s_red4[t][wave][k] = v4[0];
                    }
                    if (r4 < di.N) {
                        cy_tsum<8>(v1, lane);
                        if ((lane & 7) == 0 && (lane >> 3) < T) s_red2[lane >> 3][wave] = v1[0];
                    }
                } else
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const uint4 qat = qa[t];
                    const float sat = sa[t];
                    float acc[5];
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int dt = 0;
                        DOT4(dt, w[k].x, qat.x); DOT4(dt, w[k].y, qat.y); DOT4(dt, w[k].z, qat.z); DOT4(dt, w[k].w, qat.w);
                        dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
                        const float sw = k == 0 ? sw0 : (k == 1 ? sw1 : (k == 2 ? sw2 : sw3));
                        acc[k] = (float) dt * sw * sat;
                    }
                    if (r4 < di.N) {
                        int dt = 0;
                        DOT4(dt, w4.x, qat.x); DOT4(dt, w4.y, qat.y); DOT4(dt, w4.z, qat.z); DOT4(dt, w4.w, qat.w);
                        dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
                        acc[4] = (float) dt * sw4 * sat;
                        cy_wsum_even32_batch<5>(acc);
                        if (lane == 0) {
                            #pragma unroll
                            for (int k = 0; k < 4; k++) s_red4[t][wave][k] = acc[k];
                            s_red2[t][wave] = acc[4];
                        }
                    } else {
                        float acc4[4] = { acc[0], acc[1], acc[2], acc[3] };
                        cy_wsum_even32_batch<4>(acc4);
                        if (lane == 0) {
                            #pragma unroll
                            for (int k = 0; k < 4; k++) s_red4[t][wave][k] = acc4[k];
                        }
                    }
                }
                __syncthreads();
                if (tid < 4 * T) {
                    const int t = tid >> 2, k = tid & 3;
                    const int rk = b + k * nb;
                    if (rk < di.N) {
                        float s = 0.f;
                        #pragma unroll
                        for (int wv = 0; wv < CY_W; wv++) s += s_red4[t][wv][k];
                        s_rp[t].li[rk] = s;
                    }
                } else if (tid >= 4 * T && tid < 5 * T && r4 < di.N) {
                    const int t = tid - 4 * T;
                    float s = 0.f;
                    #pragma unroll
                    for (int wv = 0; wv < CY_W; wv++) s += s_red2[t][wv];
                    s_rp[t].li[r4] = s;
                }
            }
        }
        bar();
        if (sec >= 0) sec = (sec & ~15) | 4;
        // Parallel T-wave float4+DPP quant of HCR=256 (wave t handles row t!)
        if (wave < T) {
            const int t = wave;
            const float4 li4 = ((const float4 *) s_rp[t].li)[lane];
            const float x0 = qr_silu(li4.x * (1.f / HC)), x1 = qr_silu(li4.y * (1.f / HC));
            const float x2 = qr_silu(li4.z * (1.f / HC)), x3 = qr_silu(li4.w * (1.f / HC));
            float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.f;
            const float id = am > 0.f ? 127.f / am : 0.f;
            ((unsigned int *) (s_aq + t * HCR))[lane] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                      | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                      | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                      | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
            if ((lane & 7) == 0) s_as[t * (HCR / 32) + (lane >> 3)] = qz_q8_scale(d);
            if (lane < HC) {
                s_inv[t][lane] = s_rp[t].inv[lane];
                if (has_inj && blockIdx.x == 0) s_rp[t].inj[lane] = s_rp[t].li[HCR + lane] * (1.f / HC);
            }
        }
        __syncthreads();
        if constexpr (T >= 4) {
            // hc_up + mix3 for 4 .. 8 rows (2 and 3 rows keep the form below, faster there).
            // Each 8-lane group (one output d) makes the 2 x 8 sums of a channel pair (row t, channel c0 + c at v[2 t + c]) and
            // spreads them over its even lanes with the same lane pairs as the T <= 4 form
            // (distance 2, then 4: the same bits); even lane li then owns rows tA, tA + 1
            // and runs their gate and residual products, in the same channel order.
            const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
            const int tA = ((li & 2) ? 4 : 0) + ((li & 4) ? 2 : 0);
            const int gw = wave * nb + blockIdx.x, nw_g = nb * CY_W;
            const char * uv_base = qz_sptr((const char *) up.v);
            const __half * us_base = qz_sptr(up.s);
            const int64_t uldv = up.ldv;
            const unsigned int voff = (unsigned int) (sub * (int) uldv + li * 16);
            const unsigned int soff = (unsigned int) ((sub * 8 + k32) * 2);
            const unsigned int vlim = (unsigned int) (8 * uldv);
            for (int d0 = gw * 8; d0 < D; d0 += nw_g * 8) {
                const int d = d0 + sub;
                const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
                const bool own = (li & 1) == 0 && d < D;
                float acc0 = 0.f, acc1 = 0.f;   // rows tA, tA + 1
                #pragma unroll
                for (int c0 = 0; c0 < HC; c0 += 2) {
                    float rA0 = 0.f, rA1 = 0.f, rB0 = 0.f, rB1 = 0.f, nw0 = 0.f, nw1 = 0.f;
                    if (own) {
                        nw0 = nw[(int64_t) c0 * D + d];
                        nw1 = nw[(int64_t) (c0 + 1) * D + d];
                        if (tA < T)     { rA0 = s_rp[tA].R[(int64_t) c0 * D + d];     rA1 = s_rp[tA].R[(int64_t) (c0 + 1) * D + d]; }
                        if (tA + 1 < T) { rB0 = s_rp[tA + 1].R[(int64_t) c0 * D + d]; rB1 = s_rp[tA + 1].R[(int64_t) (c0 + 1) * D + d]; }
                    }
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
                    const float sw0a = __half2float(__ushort_as_half(sh0a));
                    const float sw0b = __half2float(__ushort_as_half(sh0b));
                    const float sw1a = __half2float(__ushort_as_half(sh1a));
                    const float sw1b = __half2float(__ushort_as_half(sh1b));
                    float v[16];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        v[2 * t] = v[2 * t + 1] = 0.f;
                        if (t >= T) continue;
                        const uint4 a0 = *(const uint4 *) (s_aq + t * HCR + li * 16);
                        const uint4 a1 = *(const uint4 *) (s_aq + t * HCR + 128 + li * 16);
                        const float sa0 = s_as[t * (HCR / 32) + k32];
                        const float sa1 = s_as[t * (HCR / 32) + 4 + k32];
                        int dt0a = 0, dt0b = 0, dt1a = 0, dt1b = 0;
                        DOT4(dt0a, w0a.x, a0.x); DOT4(dt0a, w0a.y, a0.y); DOT4(dt0a, w0a.z, a0.z); DOT4(dt0a, w0a.w, a0.w);
                        DOT4(dt0b, w0b.x, a1.x); DOT4(dt0b, w0b.y, a1.y); DOT4(dt0b, w0b.z, a1.z); DOT4(dt0b, w0b.w, a1.w);
                        DOT4(dt1a, w1a.x, a0.x); DOT4(dt1a, w1a.y, a0.y); DOT4(dt1a, w1a.z, a0.z); DOT4(dt1a, w1a.w, a0.w);
                        DOT4(dt1b, w1b.x, a1.x); DOT4(dt1b, w1b.y, a1.y); DOT4(dt1b, w1b.z, a1.z); DOT4(dt1b, w1b.w, a1.w);
                        dt0a += __builtin_amdgcn_update_dpp(0, dt0a, 0xB1, 0xF, 0xF, true);
                        dt0b += __builtin_amdgcn_update_dpp(0, dt0b, 0xB1, 0xF, 0xF, true);
                        dt1a += __builtin_amdgcn_update_dpp(0, dt1a, 0xB1, 0xF, 0xF, true);
                        dt1b += __builtin_amdgcn_update_dpp(0, dt1b, 0xB1, 0xF, 0xF, true);
                        v[2 * t]     = (li & 1) == 0 ? ((float) dt0a * sw0a * sa0 + (float) dt0b * sw0b * sa1) : 0.f;
                        v[2 * t + 1] = (li & 1) == 0 ? ((float) dt1a * sw1a * sa0 + (float) dt1b * sw1b * sa1) : 0.f;
                    }
                    // distance 2 (the T <= 4 form's dpp 0x4E), 16 -> 8 values a lane
                    {
                        const bool hi = (li & 2) != 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float keep = hi ? v[j + 8] : v[j];
                            const float send = hi ? v[j] : v[j + 8];
                            v[j] = keep + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(send), 0x4E, 0xF, 0xF, true));
                        }
                    }
                    // distance 4 (its shfl_xor 4), 8 -> 4: lane li holds v[2 tA + 0 .. 3]
                    {
                        const bool hi = (li & 4) != 0;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float keep = hi ? v[j + 4] : v[j];
                            const float send = hi ? v[j] : v[j + 4];
                            v[j] = keep + __shfl_xor(send, 4, 8);
                        }
                    }
                    if (own) {
                        if (tA < T) {
                            acc0 += (rA0 * s_inv[tA][c0] * nw0) * qr_sigm(v[0]);
                            acc0 += (rA1 * s_inv[tA][c0 + 1] * nw1) * qr_sigm(v[1]);
                        }
                        if (tA + 1 < T) {
                            acc1 += (rB0 * s_inv[tA + 1][c0] * nw0) * qr_sigm(v[2]);
                            acc1 += (rB1 * s_inv[tA + 1][c0 + 1] * nw1) * qr_sigm(v[3]);
                        }
                    }
                }
                if (own) {
                    if (tA < T)     s_rp[tA].mixed[d] = acc0 * (1.f / HC);
                    if (tA + 1 < T) s_rp[tA + 1].mixed[d] = acc1 * (1.f / HC);
                }
            }
        } else
        // Fused hc_up + mix3 across all T rows: 8 lanes/dim (256 tasks <= 480 waves -> ZERO 2nd-wave tail!)
        // with b32 scale loads (zero b16 v_perm stalls).
        {
            const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
            const int sh_shift = (k32 & 1) << 4;
            const int gw = wave * nb + blockIdx.x, nw_g = nb * CY_W;
            const char * uv_base = qz_sptr((const char *) up.v);
            const __half * us_base = qz_sptr(up.s);
            const int64_t uldv = up.ldv;
            const unsigned int voff = (unsigned int) (sub * (int) uldv + li * 16);
            const unsigned int soff = (unsigned int) ((sub * 8 + (k32 & ~1)) * 2);
            const unsigned int vlim = (unsigned int) (8 * uldv);
            for (int d0 = gw * 8; d0 < D; d0 += nw_g * 8) {
                const int d = d0 + sub;
                const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
                float acc_m[T];
                #pragma unroll
                for (int t = 0; t < T; ++t) acc_m[t] = 0.f;
                #pragma unroll
                for (int c0 = 0; c0 < HC; c0 += 2) {
                    const int64_t p0 = (int64_t) c0 * D + db, p1 = (int64_t) (c0 + 1) * D + db;
                    const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p0 * uldv), (short) 0, vlim, 0x00027000);
                    const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p0 * 8), (short) 0, 128, 0x00027000);
                    const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p1 * uldv), (short) 0, vlim, 0x00027000);
                    const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p1 * 8), (short) 0, 128, 0x00027000);
                    qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
                    const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff + 128u, 0, 3));
                    const unsigned int sh0a = __builtin_amdgcn_raw_buffer_load_b32(rs0, soff, 0, 3);
                    const unsigned int sh0b = __builtin_amdgcn_raw_buffer_load_b32(rs0, soff + 8u, 0, 3);
                    const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
                    const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff + 128u, 0, 3));
                    const unsigned int sh1a = __builtin_amdgcn_raw_buffer_load_b32(rs1, soff, 0, 3);
                    const unsigned int sh1b = __builtin_amdgcn_raw_buffer_load_b32(rs1, soff + 8u, 0, 3);
                    asm volatile ("" : "+v"(w0a.x) : "v"(w1b.w), "v"(sh1b));
                    const float sw0a = __half2float(__ushort_as_half((unsigned short) (sh0a >> sh_shift)));
                    const float sw0b = __half2float(__ushort_as_half((unsigned short) (sh0b >> sh_shift)));
                    const float sw1a = __half2float(__ushort_as_half((unsigned short) (sh1a >> sh_shift)));
                    const float sw1b = __half2float(__ushort_as_half((unsigned short) (sh1b >> sh_shift)));
                    float g0[T], g1[T];
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const uint4 a0 = *(const uint4 *) (s_aq + t * HCR + li * 16);
                        const uint4 a1 = *(const uint4 *) (s_aq + t * HCR + 128 + li * 16);
                        const float sa0 = s_as[t * (HCR / 32) + k32];
                        const float sa1 = s_as[t * (HCR / 32) + 4 + k32];
                        int dt0a = 0, dt0b = 0, dt1a = 0, dt1b = 0;
                        DOT4(dt0a, w0a.x, a0.x); DOT4(dt0a, w0a.y, a0.y); DOT4(dt0a, w0a.z, a0.z); DOT4(dt0a, w0a.w, a0.w);
                        DOT4(dt0b, w0b.x, a1.x); DOT4(dt0b, w0b.y, a1.y); DOT4(dt0b, w0b.z, a1.z); DOT4(dt0b, w0b.w, a1.w);
                        DOT4(dt1a, w1a.x, a0.x); DOT4(dt1a, w1a.y, a0.y); DOT4(dt1a, w1a.z, a0.z); DOT4(dt1a, w1a.w, a0.w);
                        DOT4(dt1b, w1b.x, a1.x); DOT4(dt1b, w1b.y, a1.y); DOT4(dt1b, w1b.z, a1.z); DOT4(dt1b, w1b.w, a1.w);
                        dt0a += __builtin_amdgcn_update_dpp(0, dt0a, 0xB1, 0xF, 0xF, true);
                        dt0b += __builtin_amdgcn_update_dpp(0, dt0b, 0xB1, 0xF, 0xF, true);
                        dt1a += __builtin_amdgcn_update_dpp(0, dt1a, 0xB1, 0xF, 0xF, true);
                        dt1b += __builtin_amdgcn_update_dpp(0, dt1b, 0xB1, 0xF, 0xF, true);
                        g0[t] = (li & 1) == 0 ? ((float) dt0a * sw0a * sa0 + (float) dt0b * sw0b * sa1) : 0.f;
                        g1[t] = (li & 1) == 0 ? ((float) dt1a * sw1a * sa0 + (float) dt1b * sw1b * sa1) : 0.f;
                        g0[t] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g0[t]), 0x4E, 0xF, 0xF, true));
                        g1[t] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g1[t]), 0x4E, 0xF, 0xF, true));
                    }
                    // Batch all 2*T ds_bpermute_b32 together before 1 s_waitcnt lgkmcnt(0)!
                    float sh_p0[T], sh_p1[T];
                    #pragma unroll
                    for (int t = 0; t < T; ++t) { sh_p0[t] = __shfl_xor(g0[t], 4, 8); sh_p1[t] = __shfl_xor(g1[t], 4, 8); }
                    if (li == 0 && d < D) {
                        const float nw0 = nw[(int64_t) c0 * D + d], nw1 = nw[(int64_t) (c0 + 1) * D + d];
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            acc_m[t] += (s_rp[t].R[(int64_t) c0 * D + d] * s_inv[t][c0] * nw0) * qr_sigm(g0[t] + sh_p0[t]);
                            acc_m[t] += (s_rp[t].R[(int64_t) (c0 + 1) * D + d] * s_inv[t][c0 + 1] * nw1) * qr_sigm(g1[t] + sh_p1[t]);
                        }
                    }
                }
                if (li == 0 && d < D) {
                    #pragma unroll
                    for (int t = 0; t < T; ++t) s_rp[t].mixed[d] = acc_m[t] * (1.f / HC);
                }
            }
        }
        bar();
    };

    auto mix3_t = [&](bool need_smix) {
        #pragma unroll QU2
        for (int t = 0; t < T; ++t) {
            const float4 v = ((const float4 *) s_rp[t].mixed)[tid];
            if constexpr (T <= 4) {
                if (need_smix) ((float4 *) (s_mix + t * D))[tid] = v;
            }
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.f;
            const float id = am > 0.f ? 127.f / am : 0.f;
            ((unsigned int *) (s_aq + t * D))[tid] = ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
                                                   | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
                                                   | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
                                                   | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
            if ((tid & 7) == 0) s_as[t * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
        }
        __syncthreads();
    };

    auto push_t = [&](int t, int d, float v) {
        s_rp[t].part[d] = v;
    };

    // Batched TP2 exchange for ALL T rows in ONE coalesced float4 P2P push + wait + T*HC parallel combine blocks!
    auto exch_sum_t = [&](const float * next_nw) {
        bar();
        sec = (sec & ~15) | 3;
        // row t goes to the peer from block t, with its own flag word (1 + t): the rows'
        // pushes run in parallel and a row's combine waits only for its own row
        if (blockIdx.x < T) {
            const int t = blockIdx.x;
#if Q4_TP == 4
            const uint64_t own_b = cy_bf16_pack4(((const float4 *) s_rp[t].part)[tid]);
            ((uint64_t *) (Ap[0].xin_px + Q4_XV_OFF + (size_t) ((xs & 1) * T + t) * D))[tid] = own_b;
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                __hip_atomic_store(Ap[0].xflag_px + 1 + t, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                cy_wait_flag_at(Ap[0], Ap[0].xflag_mine + 1 + t, xs);
            }
            __syncthreads();
            __builtin_amdgcn_buffer_wbinvl1();
            const float4 own0 = cy_bf16_unpack4(own_b);
            const uint64_t * px0 = (const uint64_t *) (Ap[0].xin_mine + Q4_XV_OFF + (size_t) ((xs & 1) * T + t) * D) + tid;
            const float4 p1 = cy_bf16_unpack4(__builtin_nontemporal_load(px0));
            const float4 pr = (Ap[0].card & 1) == 0
                    ? make_float4(__fadd_rn(own0.x, p1.x), __fadd_rn(own0.y, p1.y), __fadd_rn(own0.z, p1.z), __fadd_rn(own0.w, p1.w))
                    : make_float4(__fadd_rn(p1.x, own0.x), __fadd_rn(p1.y, own0.y), __fadd_rn(p1.z, own0.z), __fadd_rn(p1.w, own0.w));
            ((uint64_t *) (Ap[0].xin_px2 + Q4_XV_OFF + (size_t) ((xs & 1) * T + t) * D))[tid] = cy_bf16_pack4(pr);
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                __hip_atomic_store(Ap[0].xflag_px2 + 1 + t, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
#else
            ((float4 *) (Ap[0].xin_px + Q4_XV_OFF + (size_t) ((xs & 1) * T + t) * D))[tid] = ((const float4 *) s_rp[t].part)[tid];
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                __hip_atomic_store(Ap[0].xflag_px + 1 + t, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
#endif
        }
        if (blockIdx.x < T * HC) {
            const int t = blockIdx.x / HC, s = blockIdx.x % HC;
            if (tid == 0) {
                cy_wait_flag_at(Ap[0], Ap[0].xflag_mine + 1 + t, xs);
#if Q4_TP == 4
                cy_wait_flag_at(Ap[0], Ap[0].xflag_mine2 + 1 + t, xs);
#endif
            }
            __syncthreads();
            __builtin_amdgcn_buffer_wbinvl1();
            const auto & A = Ap[t];
            const float inj_s = 2.f * qr_sigm(A.inj[s]);
#if Q4_TP == 4
            const float4 own = cy_bf16_unpack4(cy_bf16_pack4(((const float4 *) A.part)[tid]));
            const uint64_t * px = (const uint64_t *) (Ap[0].xin_mine + Q4_XV_OFF + (size_t) ((xs & 1) * T + t) * D) + tid;
            const float4 peer = cy_bf16_unpack4(__builtin_nontemporal_load(px));
            const float4 pair = (A.card & 1) == 0
                    ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
                    : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
            const float4 pair_b = cy_bf16_unpack4(cy_bf16_pack4(pair));
            const uint64_t * px2 = (const uint64_t *) (Ap[0].xin_mine2 + Q4_XV_OFF + (size_t) ((xs & 1) * T + t) * D) + tid;
            const float4 peer2 = cy_bf16_unpack4(__builtin_nontemporal_load(px2));
            const float4 v = A.card < 2
                    ? make_float4(__fadd_rn(pair_b.x, peer2.x), __fadd_rn(pair_b.y, peer2.y), __fadd_rn(pair_b.z, peer2.z), __fadd_rn(pair_b.w, peer2.w))
                    : make_float4(__fadd_rn(peer2.x, pair_b.x), __fadd_rn(peer2.y, pair_b.y), __fadd_rn(peer2.z, pair_b.z), __fadd_rn(peer2.w, pair_b.w));
#else
            const float4 own = ((const float4 *) A.part)[tid];
            const float * px = Ap[0].xin_mine + Q4_XV_OFF + (size_t) ((xs & 1) * T + t) * D + tid * 4;
            const float4 peer = __builtin_bit_cast(float4, __builtin_nontemporal_load((const qz_v4u *) px));
            const float4 v = (A.card & 1) == 0
                    ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
                    : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
#endif
            float4 r = ((const float4 *) (A.R + s * D))[tid];
            r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
            ((float4 *) (A.R + s * D))[tid] = r;
            float ss = qz_wsum_dpp(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
            if (lane == 0) s_red[wave] = ss;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                #pragma unroll
                for (int wv = 0; wv < CY_W; wv++) tot += s_red[wv];
                const float iv = rsqrtf(tot / D + eps);
                s_inv[0][0] = iv;
                A.inv[s] = iv;
            }
            if (next_nw) {
                __syncthreads();
                const float iv = s_inv[0][0];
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

    for (int sub_i = sub_begin; sub_i <= sub_end; ++sub_i) {
        tid = tid_k;
        asm volatile ("" : "+v"(tid));
        wave = tid >> 6; lane = tid & 63;
        const bool is_head = (sub_i == 2 * NL);
        const int il = sub_i >> 1, slot = sub_i & 1;
        const auto & A0 = Ap[0];
        sec = sub_i * 16;

        if (!is_head && slot == 0 && il == PLE_LAYER) {
            constexpr int DIL = NGRAM, HIST = 3 * DIL;
            // Commit pending PLE rows from previous accepted round (0 .. n_rep - 1)
            if constexpr (!BATCH) {
                for (int r = 0; r < n_rep; ++r) {
                    for (int c = cy_gt(); c < HCD; c += nb * CY_T)
                        s_rp[0].ple_hist[(size_t) ((pos0 - n_rep + r) % HIST) * HCD + c] = A0.ple_pending[(size_t) r * HCD + c];
                }
            }
            // E1: gather T * 16 table rows in parallel
            for (int u = blockIdx.x; u < T * PLE_HEADS; u += nb) {
                if (tid < PLE_DIM) {
                    const int t = u / PLE_HEADS, ph = u % PLE_HEADS;
                    const int64_t r = batch_p->rows[t].r[ph];
                    s_rp[t].emb[ph * PLE_DIM + tid] = (float) A0.ple_v[r * A0.ple_ld + tid] * __half2float(A0.ple_s[r * (PLE_DIM / 32) + tid / 32]);
                }
            }
            bar();
            // E2: quantize T rows and share ple_key + ple_value weights!
            #pragma unroll QU2
            for (int t = 0; t < T; ++t)
                cy_quant(PLE_HEADS * PLE_DIM, s_aq + t * D, s_as + t * (D / 32), [&](int i) { return s_rp[t].emb[i]; });
            cy_gemv_2k_paired_t<T>(A0.ple_key, HCD, s_aq, s_as, [&](int t, int r, float v) { s_rp[t].key[r] = v; });
            cy_gemv_2k_paired_t<T>(A0.ple_value, D, s_aq, s_as, [&](int t, int r, float v) { s_rp[t].val[r] = v; });
            bar();
            // E3: gates for all T rows, then conv + R update (row 0 commits to ple_hist, rows 1..T-1 stage in ple_pending!)
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float vv = 0.f;
                for (int i = tid; i < D; i += CY_T) vv += s_rp[t].val[i] * s_rp[t].val[i];
                const float vss = cy_bsum(vv, s_red);
                #pragma unroll
                for (int s = 0; s < HC; s++) {
                    float a = 0.f, b = 0.f;
                    for (int i = tid; i < D; i += CY_T) { const float k = s_rp[t].key[s * D + i], x = s_rp[t].R[s * D + i]; a += k * k; b += x * x; }
                    a = cy_bsum(a, s_red); b = cy_bsum(b, s_red);
                    const float ik = 1.f / sqrtf(a / D + eps), iq = 1.f / sqrtf(b / D + eps);
                    float dt = 0.f;
                    for (int i = tid; i < D; i += CY_T)
                        dt += (s_rp[t].key[s * D + i] * ik * A0.pnk[s * D + i]) * (s_rp[t].R[s * D + i] * iq * A0.pnq[s * D + i]);
                    dt = cy_bsum(dt, s_red) * (1.f / sqrtf((float) D));
                    const float mag = sqrtf(fmaxf(fabsf(dt), 1e-6f));
                    const float g = qr_sigm(dt > 0.f ? mag : (dt < 0.f ? -mag : 0.f));
                    if (tid == 0) { s_g[t][s] = g; s_inv[t][s] = 1.f / sqrtf(g * g * vss / D + eps); }
                }
            }
            bar();
            for (int c = cy_gt(); c < HCD; c += nb * CY_T) {
                const int s = c / D;
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int pos = BATCH ? batch_p->pos[t] : (pos0 + t);
                    const float gated = s_rp[t].val[c % D] * s_g[t][s];
                    const float xn = gated * s_inv[t][s] * A0.pnc[c];
                    float o = __half2float(A0.pconv[(size_t) c * 4 + 3]) * xn;
                    #pragma unroll
                    for (int k = 0; k < 3; k++) {
                        const int back = (3 - k) * DIL;
                        float xh = 0.f;
                        if (pos >= back) {
                            if constexpr (BATCH) xh = s_rp[t].ple_hist[(size_t) ((pos - back) % HIST) * HCD + c];
                            else xh = (t > back ? A0.ple_pending[(size_t) (t - back - 1) * HCD + c]
                                                : s_rp[0].ple_hist[(size_t) ((pos - back) % HIST) * HCD + c]);
                        }
                        o += __half2float(A0.pconv[(size_t) c * 4 + k]) * xh;
                    }
                    if constexpr (BATCH) s_rp[t].ple_hist[(size_t) (pos % HIST) * HCD + c] = xn;
                    else if (t == 0)     s_rp[0].ple_hist[(size_t) (pos % HIST) * HCD + c] = xn;
                    else                 A0.ple_pending[(size_t) (t - 1) * HCD + c] = xn;
                    s_rp[t].R[c] += gated + qr_silu(o);
                }
            }
            bar();
        }

        sec = sub_i * 16 + 1;
        const q4c_layer & L = A0.L[is_head ? 0 : il];
        const bool pre_q = sub_i > sub_begin && sub_i != 2 * PLE_LAYER;
        mix12_t(is_head ? A0.head_norm : L.hc_norm[slot],
                is_head ? A0.head_down : L.hc_di[slot],
                is_head ? A0.head_up   : L.hc_up[slot], !is_head, pre_q);
        const bool index = !is_head && slot == 0 && L.index.raw;
        mix3_t((!is_head && slot == 1) || index);
        if (!is_head && slot == 0 && A0.df_taps) {
            const int tap = df_tap_index(il);
            if (tap >= 0) {
                for (int i = cy_gt(); i < D; i += nb * CY_T) {
                    #pragma unroll
                    for (int t = 0; t < T; ++t)
                        A0.df_taps[((size_t) t * 5 + tap) * D + i] = s_rp[t].mixed[i];
                }
            }
        }
        sec = sub_i * 16 + 2;
        if (is_head) break;

        xs++;
        if (slot == 0) {
            if (L.recr) {
                constexpr int NQ = QR_CCHL + QR_HVL * SS;
                cy_gemv_2k_paired_t<T>(L.qkvz, NQ, s_aq, s_as, [&](int t, int r, float v) { s_rp[t].y[r] = v; });
                {
                    const int gw = wave * nb + blockIdx.x;
                    if (gw < 2 * QR_HVL) {
                        float v[T];
                        qz_gemv_coal16_t<T, D, 3>((const unsigned char *) s_aq, s_as, (const char *) L.ba.v, L.ba.s, 2 * QR_HVL, gw, lane, v);
                        if (lane == 0) {
                            #pragma unroll
                            for (int t = 0; t < T; ++t) s_rp[t].y[NQ + gw] = v[t];
                        }
                    }
                }
                bar();
                if constexpr (BATCH) {
                    // Independent 1-row conv1d + GDN update per concurrent stream
                    for (int c = cy_gt(); c < QR_CCHL; c += nb * CY_T) {
                        const float * wc = L.conv + (size_t) c * 4;
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            float * h = Ap[t].L[il].gdn_hist;
                            const float h0 = h[c], h1 = h[QR_CCHL + c], h2 = h[2 * QR_CCHL + c];
                            const float xt = s_rp[t].y[c];
                            const float ot = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * xt;
                            h[c] = h1; h[QR_CCHL + c] = h2; h[2 * QR_CCHL + c] = xt;
                            s_rp[t].conv[c] = qr_silu(ot);
                        }
                    }
                    bar();
                    cy_gdn_step_batch<T>(Ap, il, eps, &sm.gdn_b, tid, nb);
                    bar();
                } else {
                    // Fused conv1d with lazy n_rep replay + anchor commit + draft staging
                    for (int c = cy_gt(); c < QR_CCHL; c += nb * CY_T) {
                        float * h = L.gdn_hist;
                        float h0 = h[c], h1 = h[QR_CCHL + c], h2 = h[2 * QR_CCHL + c];
                        for (int r = 0; r < n_rep; ++r) {
                            h0 = h1; h1 = h2; h2 = L.gdn_rep_y[(size_t) r * QR_CCHL + c];
                        }
                        const float * wc = L.conv + (size_t) c * 4;
                        const float x0 = s_rp[0].y[c];
                        const float o0 = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x0;
                        h[c] = h1; h[QR_CCHL + c] = h2; h[2 * QR_CCHL + c] = x0;
                        s_rp[0].conv[c] = qr_silu(o0);
                        h0 = h1; h1 = h2; h2 = x0;
                        #pragma unroll
                        for (int t = 1; t < T; ++t) {
                            const float xt = s_rp[t].y[c];
                            const float ot = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * xt;
                            s_rp[t].conv[c] = qr_silu(ot);
                            L.gdn_rep_y[(size_t) (t - 1) * QR_CCHL + c] = xt;
                            h0 = h1; h1 = h2; h2 = xt;
                        }
                    }
                    bar();
                    cy_gdn_step_t<T>(L, Ap, n_rep, eps, &sm.gdn, tid);
                    bar();
                    // Stage rows 1..T-1 conv and ba for next round's lazy replay
                    for (int c = cy_gt(); c < QR_CCHL; c += nb * CY_T) {
                        #pragma unroll
                        for (int t = 1; t < T; ++t)
                            L.gdn_rep_conv[(size_t) (t - 1) * QR_CCHL + c] = s_rp[t].conv[c];
                    }
                    for (int j = cy_gt(); j < 2 * QR_HVL; j += nb * CY_T) {
                        #pragma unroll
                        for (int t = 1; t < T; ++t)
                            L.gdn_rep_ba[(size_t) (t - 1) * 2 * QR_HVL + j] = s_rp[t].y[NQ + j];
                    }
                }
                // Quantize s_rp[0..T-1].fo -> s_aq/s_as
                if (tid < QR_HVL * SS / 4) {
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int l32 = tid & 31;
                    const float4 o  = ((const float4 *) s_rp[t].fo)[tid];
                    const float4 sn = ((const float4 *) L.ssm_norm)[l32];
                    const float4 zv = ((const float4 *) (s_rp[t].y + QR_CCHL))[tid];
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
                    ((unsigned int *) (s_aq + t * D))[tid] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                           | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                           | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                           | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
                    if ((tid & 7) == 0) s_as[t * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
                }
                }
                __syncthreads();
                if constexpr (Q4_TP == 4) cy_gemv_1k_paired_t<T>(L.ssm_out, D, s_aq, s_as, [&](int t, int r, float v) { push_t(t, r, v); });
                else                      cy_gemv_2k_paired_t<T>(L.ssm_out, D, s_aq, s_as, [&](int t, int r, float v) { push_t(t, r, v); });
            } else {
                bool sparse_any = false;
                if constexpr (BATCH) {
                    if (index) {
                        #pragma unroll
                        for (int t = 0; t < T; ++t)
                            if (batch_p->pos[t] >= QSA_FIRST) sparse_any = true;
                    }
                } else {
                    sparse_any = index && (pos0 + T - 1) >= QSA_FIRST;
                }
                {
                    constexpr int NQ_A = QR_HQL * 2 * HD;
                    cy_gemv_2k_paired_t<T>(L.wq, NQ_A, s_aq, s_as, [&](int t, int r, float v) { s_rp[t].qg[r] = v; });
                    const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                    for (int r = gw; r < 2 * HD; r += nw) {
                        const bool is_k = r < HD;
                        const qw & W = is_k ? L.wk : L.wv;
                        float v[T];
                        qz_gemv_coal16_t<T, D, 3>((const unsigned char *) s_aq, s_as, (const char *) W.v, W.s, HD, is_k ? r : (r - HD), lane, v);
                        if (lane == 0) {
                            #pragma unroll
                            for (int t = 0; t < T; ++t) {
                                if (is_k) s_rp[t].kr[r] = v[t]; else s_rp[t].vr[r - HD] = v[t];
                            }
                        }
                    }
                    if (index) {
                        const int rows = sparse_any ? (NIDX + 1) * IDXD : IDXD;
                        for (int r = gw; r < rows; r += nw) {
                            const bool key = r < IDXD;
                            float acc[T];
                            if constexpr (T <= 4) {
                                cy_bf16_dot_2k<T>(key ? L.index.wk_bf16 : L.index.wq_bf16, key ? r : (r - IDXD), s_mix, T, lane, acc);
                            } else {   // the rows past s_mix: the same bf16 dot from each row's mixed
                                const float * xs[T];
                                #pragma unroll
                                for (int t = 0; t < T; ++t) xs[t] = s_rp[t].mixed;
                                cy_bf16_dot_2k_p<T>(key ? L.index.wk_bf16 : L.index.wq_bf16, key ? r : (r - IDXD), xs, lane, acc);
                            }
                            #pragma unroll
                            for (int t = 0; t < T; ++t) {
                                if (lane == 0) {
                                    const int pos_t = BATCH ? batch_p->pos[t] : (pos0 + t);
                                    const int * pt_t = BATCH ? s_rp[t].ptab : s_rp[0].ptab;
                                    if (key) L.index.raw[(size_t) q4_phys_row(pt_t, pos_t) * IDXD + r] = __float2half(acc[t]);
                                    else     s_rp[t].index_q[r - IDXD] = acc[t];
                                }
                            }
                        }
                    }
                }
                bar();
                // Parallel Q/K RMS norm + RoPE + KV write across T * (QR_HQL + 1) blocks
                constexpr int QK_UNITS = T * (QR_HQL + 1);
                for (int u = blockIdx.x; u < QK_UNITS; u += nb) {
                    const int t = u / (QR_HQL + 1), h = u % (QR_HQL + 1);
                    const int pos = BATCH ? batch_p->pos[t] : (pos0 + t);
                    const int * pt_t = BATCH ? s_rp[t].ptab : s_rp[0].ptab;
                    // a batch row ropes at its own request's image shift (row 0's is another's)
                    const int shift = BATCH ? Ap[t].rope_shift : A0.rope_shift;
                    const bool act = tid < HD;
                    const float * src = h < QR_HQL ? s_rp[t].qg + (size_t) h * 2 * HD : nullptr;
                    const float xv = act ? (h < QR_HQL ? src[tid] : s_rp[t].kr[tid]) : 0.f;
                    const float ms = cy_bsum(xv * xv, s_red) / HD;
                    if (act) sm.w.x[tid] = xv / sqrtf(ms + eps) * (h < QR_HQL ? L.qn[tid] : L.kn[tid]);
                    __syncthreads();
                    if (act) {
                        float o = sm.w.x[tid];
                        if (tid < ROPE) {
                            const int i = tid % (ROPE / 2);
                            const float th = (float) (pos + shift) * powf(A0.rope_base, -2.f * i / ROPE);
                            const float c = cosf(th), sn = sinf(th);
                            o = tid < ROPE / 2 ? sm.w.x[i] * c - sm.w.x[i + ROPE / 2] * sn : sm.w.x[i] * sn + sm.w.x[i + ROPE / 2] * c;
                        }
                        if (h < QR_HQL) s_rp[t].q16[h * HD + tid] = __float2half(o);
                        else {
                            const int pr = q4_phys_row(pt_t, pos);
                            if (L.kc_q) { q4_kv_store_q8(o, L.kc_q, L.kc_s, (size_t) pr, tid); q4_kv_store_q8(s_rp[t].vr[tid], L.vc_q, L.vc_s, (size_t) pr, tid); }
                            else { L.kc[(size_t) pr * HD + tid] = __float2half(o); L.vc[(size_t) pr * HD + tid] = __float2half(s_rp[t].vr[tid]); }
                        }
                    }
                    __syncthreads();
                }
                // Wrap the QSA work onto resident blocks at wider verify widths.
                for (int t = (blockIdx.x + nb - QK_UNITS % nb) % nb; index && t < T; t += nb) {
                    const int pos = BATCH ? batch_p->pos[t] : (pos0 + t);
                    const int complete = (pos + 1) / CRATIO;
                    if (wave < NIDX && pos >= QSA_FIRST)
                        cy_qsa_query(Ap[t], L.index, s_rp[t].index_q + wave * IDXD, pos);
                    if (wave == NIDX && (pos + 1) % CRATIO == 0)
                        cy_qsa_pool(BATCH ? Ap[t] : A0, L.index, complete - 1);
                }
                bar();
                const uint8_t * keep[T];
                #pragma unroll
                for (int t = 0; t < T; ++t) keep[t] = nullptr;
                if constexpr (SPARSE) {
                    if (sparse_any) {
                        if constexpr (BATCH) {
                            #pragma unroll
                            for (int t = 0; t < T; ++t) {
                                const int pos_t = batch_p->pos[t];
                                if (pos_t >= QSA_FIRST) {
                                    keep[t] = s_rp[t].index_keep;
                                    qsa_scores(L.index.pooled, s_rp[t].index_q, s_rp[t].index_scores,
                                               (pos_t + 1) / CRATIO, wave * nb + blockIdx.x, nb * CY_W, s_rp[t].ptab);
                                }
                            }
                            bar();
                            for (int t = blockIdx.x; t < T; t += nb) {
                                const int pos_t = batch_p->pos[t];
                                if (pos_t < QSA_FIRST) continue;
                                const int complete = (pos_t + 1) / CRATIO;
                                if (complete <= QSA_SHORT_POOLS) {
                                    qsa_select<CY_T>(s_rp[t].index_scores, s_rp[t].index_keep, complete, sm.index_sort);
                                    if (Ap[0].index_gather) {
                                        __syncthreads();
                                        qsa_compact<CY_T>(s_rp[t].index_keep, complete, s_rp[t].index_list);
                                    }
                                } else if (Ap[0].index_gather) {
                                    qsa_select_fast12(s_rp[t].index_scores, s_rp[t].index_keep, complete, sm.fast12, s_rp[t].index_list);
                                } else {
                                    qsa_select_large<CY_T>(s_rp[t].index_scores, s_rp[t].index_keep, complete, sm.index_radix);
                                }
                            }
                            bar();
                        } else {
                            // Share each pooled key load across tiles of up to 4 verify rows
                            // to keep VGPR usage bounded at T=8.
                            const int first = max(0, QSA_FIRST - pos0);
                            #pragma unroll
                            for (int t = 0; t < T; ++t)
                                if (t >= first) keep[t] = s_rp[t].index_keep;
                            constexpr int QS_V = T;
                            #pragma unroll 1
                            for (int t0 = 0; t0 < T; t0 += QS_V) {
                                if (t0 + QS_V <= first) continue;
                                float lo[QS_V][NIDX], hi[QS_V][NIDX];
                                #pragma unroll
                                for (int dt = 0; dt < QS_V; ++dt) {
                                    const int t = t0 + dt;
                                    if (t < first) continue;
                                    const float * q = s_rp[t].index_q;
                                    #pragma unroll
                                    for (int h = 0; h < NIDX; ++h) {
                                        lo[dt][h] = q[h * IDXD + lane];
                                        hi[dt][h] = q[h * IDXD + lane + 64];
                                    }
                                }
                                const int last_complete = (pos0 + t0 + QS_V) / CRATIO;
                                for (int p = wave * nb + blockIdx.x; p < last_complete; p += nb * CY_W) {
                                    const __half * key = L.index.pooled + (size_t) q4_phys_pool(s_rp[0].ptab, p) * IDXD;
                                    const float k0 = __half2float(key[lane]), k1 = __half2float(key[lane + 64]);
                                    #pragma unroll
                                    for (int dt = 0; dt < QS_V; ++dt) {
                                        const int t = t0 + dt;
                                        if (t < first || p >= (pos0 + t + 1) / CRATIO) continue;
                                        float term[NIDX];
                                        #pragma unroll
                                        for (int h = 0; h < NIDX; ++h)
                                            term[h] = k0 * lo[dt][h] + k1 * hi[dt][h];
                                        cy_wsum_even32_batch(term);
                                        float score = 0.f;
                                        #pragma unroll
                                        for (int h = 0; h < NIDX; ++h)
                                            score += fmaxf(0.f, term[h] + qz_dpp<0xB1>(term[h]));
                                        if (lane == 0) s_rp[t].index_scores[p] = score;
                                    }
                                }
                            }
                            bar();
                            for (int t = blockIdx.x; t < T; t += nb) {
                                const int pos = pos0 + t;
                                if (pos < QSA_FIRST) continue;
                                const int complete = (pos + 1) / CRATIO;
                                // step's select variant (the score-only cutoff takes the same
                                // set, but the full-key radix is the code the solo path runs)
                                if (complete <= QSA_SHORT_POOLS) {
                                    qsa_select<CY_T>(s_rp[t].index_scores, s_rp[t].index_keep, complete, sm.index_sort);
                                    if (Ap[0].index_gather) {
                                        __syncthreads();
                                        qsa_compact<CY_T>(s_rp[t].index_keep, complete, s_rp[t].index_list);
                                    }
                                } else if (Ap[0].index_gather) {
                                    qsa_select_fast12(s_rp[t].index_scores, s_rp[t].index_keep, complete, sm.fast12, s_rp[t].index_list);
                                } else {
                                    qsa_select_large<CY_T>(s_rp[t].index_scores, s_rp[t].index_keep, complete, sm.index_radix);
                                }
                            }
                            bar();
                        }
                    }
                }
                const int ns = nb < Q4_FL_NS ? nb : Q4_FL_NS;
                const bool sflash = BATCH || (SPARSE && sparse_any);
                {
                    // Dense rounds keep the shared flash (extra splits carry exact zeros);
                    // sparse / batched rounds flash each row over its own list/ptab with the
                    // solo row's splits (exact same partial-sum order as plain step), back to
                    // back in each block with a single grid barrier.
                    if (sflash) {
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int pos = BATCH ? batch_p->pos[t] : (pos0 + t);
                            const int * pt_t = BATCH ? s_rp[t].ptab : s_rp[0].ptab;
                            const bool g = SPARSE && sparse_any && Ap[0].index_gather && pos >= QSA_FIRST;
                            if (t) __syncthreads();   // the block's LDS tile buffers, reused
                            cy_fl_flash(L.kc, L.vc, s_rp[t].q16, s_rp[t].fl_pm, s_rp[t].fl_pl, s_rp[t].fl_pacc, pos,
                                        sm.fl.buf, sm.fl.pw, tid, ns, keep[t],
                                        g ? s_rp[t].index_list : nullptr, pt_t,
                                        L.kc_q, L.kc_s, L.vc_q, L.vc_s);
                        }
                        bar();
                    } else {
                        cy_fl_flash_t<T>(L.kc, L.vc, Ap, pos0, sm.fl.buf, sm.fl.pw, tid, ns, keep, nullptr,
                                         L.kc_q, L.kc_s, L.vc_q, L.vc_s);
                        bar();
                    }
                }
                // Parallel split-K reduction across T * QR_HQL blocks
                for (int u = blockIdx.x; u < T * QR_HQL; u += nb) {
                    const int t = u / QR_HQL, h = u % QR_HQL;
                    const int pos = BATCH ? batch_p->pos[t] : (pos0 + t);
                    const bool row_g = SPARSE && sparse_any && Ap[0].index_gather && pos >= QSA_FIRST;
                    const int npv = row_g ? s_rp[t].index_list[0] * CRATIO + (pos + 1) % CRATIO
                                          : (sflash ? pos + 1 : pos0 + T);
                    const int ntile = (npv + Q4_FL_TP - 1) / Q4_FL_TP;
                    const int ns_act = ntile < ns ? ntile : ns;
                    const size_t base = (size_t) h * ns;
                    if (tid < 64) {
                        const float mi = tid < ns_act ? s_rp[t].fl_pm[base + tid] : Q4_FBIG;
                        const float M = cy_fl_wmax(mi);
                        const float wgt = tid < ns_act && mi > Q4_FBIG ? __builtin_amdgcn_exp2f(mi - M) : 0.f;
                        sm.w.ws[tid] = wgt;
                        const float Lsum = qz_wsum_dpp(tid < ns_act ? wgt * s_rp[t].fl_pl[base + tid] : 0.f);
                        if (tid == 0) sm.w.ws[64] = Lsum > 0.f ? 1.f / Lsum : 0.f;
                    }
                    __syncthreads();
                    if (tid < HD) {
                        float os = 0.f;
                        for (int s = 0; s < ns_act; s++)
                            if (sm.w.ws[s] > 0.f) os += sm.w.ws[s] * s_rp[t].fl_pacc[(base + s) * HD + tid];
                        os *= sm.w.ws[64];
                        const float g = s_rp[t].qg[(size_t) h * 2 * HD + HD + tid];
                        s_rp[t].ao[h * HD + tid] = os * qr_sigm(g);
                    }
                    if (u + nb < T * QR_HQL) __syncthreads();
                }
                bar();
                #pragma unroll QU2
                for (int t = 0; t < T; ++t)
                    cy_quant(QR_HQL * HD, s_aq + t * D, s_as + t * (D / 32), [&](int i) { return s_rp[t].ao[i]; });
                if constexpr (Q4_TP == 4) cy_gemv_1k_paired_t<T>(L.wo, D, s_aq, s_as, [&](int t, int r, float v) { push_t(t, r, v); });
                else                      cy_gemv_2k_paired_t<T>(L.wo, D, s_aq, s_as, [&](int t, int r, float v) { push_t(t, r, v); });
            }
        } else {
            // ---- Multi-row MoE FFN with expert deduplication ----
            constexpr int FL = FFE / Q4_TP, FSL = FFS / Q4_TP;
            {
                const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                // Balanced single-pass schedule (384 tasks <= 480 waves on MI50):
                //   TP2 (FSL=256): tasks 0..127 do 2 rows of gs/us (8 KB), tasks 128..383 do 1 router row (8 KB)
                //   TP4 (FSL=128): tasks 0..127 do 1 row  of gs/us (4 KB), tasks 128..383 do 1 router row (8 KB)
                constexpr int FSL_T = (FSL == 128) ? FSL : (FSL / 2);
                constexpr int FSL_P = (FSL == 128) ? 1 : 2;
                for (int task = gw; task < FSL_T + NE; task += nw) {
                    if (task < FSL_T) {
                        const char * gs_v = qz_sptr((const char *) L.gs.v);
                        const __half * gs_s = qz_sptr(L.gs.s);
                        const char * us_v = qz_sptr((const char *) L.us.v);
                        const __half * us_s = qz_sptr(L.us.s);
                        #pragma unroll
                        for (int pass = 0; pass < FSL_P; ++pass) {
                            const int r = task + pass * FSL_T;
                            float g_v[T], u_v[T];
                            cy_dot_2k_pair_t_raw<T>(gs_v, gs_s, us_v, us_s, r, s_aq, s_as, lane, g_v, u_v);
                            if (lane == 0) {
                                #pragma unroll
                                for (int t = 0; t < T; ++t) {
                                    s_rp[t].g[NE_USED * FL + r] = g_v[t];
                                    s_rp[t].u[NE_USED * FL + r] = u_v[t];
                                }
                            }
                        }
                    } else if (task < FSL_T + NE) {
                        const int rr = task - FSL_T;
                        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) rr);
                        const __amdgpu_buffer_rsrc_t rbuf = __builtin_amdgcn_make_buffer_rsrc(
                                (void *) (qz_sptr((const char *) L.router) + rb * (D * 4)), (short) 0, D * 4, 0x00027000);
                        float acc[T];
                        #pragma unroll
                        for (int t = 0; t < T; ++t) acc[t] = 0.f;
                        #pragma unroll 1
                        for (int k = 0; k < D / 4; k += 128) {
                            float4 w0 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, (unsigned int) ((k + lane) * 16), 0, 3));
                            const float4 w1 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, (unsigned int) ((k + 64 + lane) * 16), 0, 3));
                            asm volatile ("" : "+v"(w0.x) : "v"(w1.w));
                            #pragma unroll
                            for (int t = 0; t < T; ++t) {
                                const float4 * xm = (const float4 *) ((T <= 4) ? (s_mix + t * D) : s_rp[t].mixed);
                                const float4 x0 = xm[k + lane], x1 = xm[k + 64 + lane];
                                acc[t] = __builtin_fmaf(w0.x, x0.x, acc[t]); acc[t] = __builtin_fmaf(w0.y, x0.y, acc[t]);
                                acc[t] = __builtin_fmaf(w0.z, x0.z, acc[t]); acc[t] = __builtin_fmaf(w0.w, x0.w, acc[t]);
                                acc[t] = __builtin_fmaf(w1.x, x1.x, acc[t]); acc[t] = __builtin_fmaf(w1.y, x1.y, acc[t]);
                                acc[t] = __builtin_fmaf(w1.z, x1.z, acc[t]); acc[t] = __builtin_fmaf(w1.w, x1.w, acc[t]);
                            }
                        }
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            acc[t] = qz_wsum_dpp(acc[t]);
                            if (lane == 0) s_rp[t].logits_r[rr] = acc[t];
                        }
                    }
                }
            }
            // the shared expert's gate, exactly step's block-wide dot (all 512 threads,
            // cy_bsum) so sg[0] holds step's bits for every row; row t on block nb-1-t, so
            // the rows run side by side instead of one after another on one block
            if (blockIdx.x >= nb - T) {
                const int t = nb - 1 - blockIdx.x;
                const float * mx = (T <= 4) ? (s_mix + t * D) : s_rp[t].mixed;
                float s = 0.f;
                for (int i = tid; i < D; i += CY_T) s += L.sgw[i] * mx[i];
                s = cy_bsum(s, s_red);
                if (tid == 0) s_rp[t].sg[0] = qr_sigm(s);
            }
            bar();
            // Parallel T-wave softmax + top-8 (wave t handles row t!)
            if (wave < T) {
                const int t = wave;
                float l[4], mx = -INFINITY;
                #pragma unroll
                for (int j = 0; j < 4; j++) { l[j] = s_rp[t].logits_r[lane + 64 * j]; mx = fmaxf(mx, l[j]); }
                mx = qr_wmax(mx);
                float s = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; j++) { l[j] = expf(l[j] - mx); s += l[j]; }
                s = qz_wsum_dpp(s);
                #pragma unroll
                for (int j = 0; j < 4; j++) l[j] /= s;
                float sum = 0.f, pk = 0.f;
                int idk = 0;
                for (int k = 0; k < NE_USED; k++) {
                    float bv = -1.f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) bv = fmaxf(bv, l[j]);
                    bv = cy_fl_wmax(bv);
                    int bi = 1 << 30;
                    if (bv > -1.f) {
                        // Lower expert IDs win ties. Each ballot covers one
                        // contiguous set of 64 IDs in increasing lane order.
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const unsigned long long mask = __ballot(l[j] == bv);
                            if (mask) {
                                bi = j * 64 + __ffsll(mask) - 1;
                                break;
                            }
                        }
                    }
                    sum += bv;
                    if (lane == k) { idk = bi; pk = bv; }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (bi == lane + j * 64) l[j] = -1.f;
                }
                if (lane < NE_USED) {
                    s_ids[t][lane] = idk;
                    s_wts[t][lane] = pk / sum * A0.escale;
                }
            }
            __syncthreads();
            // Match each selected expert against all rows in parallel.
            // Compact first occurrences in row-major order so the down
            // projection accumulates experts in the original order.
            if (wave == 0) {
                const int t = lane / NE_USED;
                const int slot = lane % NE_USED;
                const int eid = t < T ? s_ids[t][slot] : -1;
                int first = lane;
                int slots[T];
                #pragma unroll
                for (int r = 0; r < T; ++r) {
                    int match = -1;
                    #pragma unroll
                    for (int k = 0; k < NE_USED; ++k)
                        if (s_ids[r][k] == eid) match = k;
                    if (match >= 0) first = min(first, r * NE_USED + match);
                    slots[r] = match;
                }
                const bool keep = t < T && first == lane;
                const unsigned long long kept = __ballot(keep);
                if (keep) {
                    const int u = __popcll(kept & ((1ull << lane) - 1));
                    s_ueid[u] = eid;
                    unsigned int mask = 0;
                    #pragma unroll
                    for (int r = 0; r < T; ++r) {
                        s_uslot[u][r] = slots[r];
                        if (slots[r] >= 0) mask |= (1u << r);
                    }
                    s_umask[u] = mask;
                }
                if (lane == 0) s_nu = __popcll(kept);
            }
            __syncthreads();
            // Deduplicated experts gate + up: each unique expert loaded ONCE across all T rows!
            {
                const int nu = s_nu;
                const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                const char * ge_v = qz_sptr((const char *) L.ge.v);
                const __half * ge_s = qz_sptr(L.ge.s);
                const char * ue_v = qz_sptr((const char *) L.ue.v);
                const __half * ue_s = qz_sptr(L.ue.s);
                for (int rr = gw; rr < nu * FL; rr += nw) {
                    const int k = rr / FL, c = rr % FL;
                    const int64_t prow = (int64_t) __builtin_amdgcn_readfirstlane(s_ueid[k]) * FL + c;
                    if constexpr (T == 2) {
                        const int sl0 = __builtin_amdgcn_readfirstlane(s_uslot[k][0]);
                        const int sl1 = __builtin_amdgcn_readfirstlane(s_uslot[k][1]);
                        if (sl0 >= 0 && sl1 >= 0) {
                            float g_v[2], u_v[2];
                            cy_dot_2k_pair_t_raw<2>(ge_v, ge_s, ue_v, ue_s, prow, s_aq, s_as, lane, g_v, u_v);
                            if (lane == 0) {
                                s_rp[0].g[sl0 * FL + c] = g_v[0]; s_rp[0].u[sl0 * FL + c] = u_v[0];
                                s_rp[1].g[sl1 * FL + c] = g_v[1]; s_rp[1].u[sl1 * FL + c] = u_v[1];
                            }
                        } else if (sl0 >= 0) {
                            float g_v, u_v;
                            cy_dot_2k_pair_raw(ge_v, ge_s, ue_v, ue_s, prow, s_aq, s_as, lane, g_v, u_v);
                            if (lane == 0) { s_rp[0].g[sl0 * FL + c] = g_v; s_rp[0].u[sl0 * FL + c] = u_v; }
                        } else {
                            float g_v, u_v;
                            cy_dot_2k_pair_raw(ge_v, ge_s, ue_v, ue_s, prow, s_aq + D, s_as + D / 32, lane, g_v, u_v);
                            if (lane == 0) { s_rp[1].g[sl1 * FL + c] = g_v; s_rp[1].u[sl1 * FL + c] = u_v; }
                        }
                    } else {
                        const unsigned int mask = __builtin_amdgcn_readfirstlane(s_umask[k]);
                        float g_v[T], u_v[T];
                        cy_dot_2k_pair_masked_raw<T>(ge_v, ge_s, ue_v, ue_s, prow, s_aq, s_as, lane, mask, g_v, u_v);
                        if (lane == 0) {
                            unsigned int m = mask;
                            while (m) {
                                const int t = __ffs(m) - 1;
                                m &= m - 1;
                                const int sl = s_uslot[k][t];
                                s_rp[t].g[sl * FL + c] = g_v[t];
                                s_rp[t].u[sl * FL + c] = u_v[t];
                            }
                        }
                    }
                }
            }
            bar();
            // Quantize CY_ACT for all T rows into s_aq/s_as
            {
                auto q4_act = [&](int t, int idx4) {
                    const float4 gv = ((const float4 *) s_rp[t].g)[idx4];
                    const float4 uv = ((const float4 *) s_rp[t].u)[idx4];
                    const float x0 = qr_silu(gv.x) * uv.x, x1 = qr_silu(gv.y) * uv.y;
                    const float x2 = qr_silu(gv.z) * uv.z, x3 = qr_silu(gv.w) * uv.w;
                    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
                    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
                    am = fmaxf(am, __shfl_xor(am, 4, 8));
                    const float d = am / 127.f;
                    const float id = am > 0.f ? 127.f / am : 0.f;
                    ((unsigned int *) (s_aq + t * CY_ACT))[idx4] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                                 | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                                 | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                                 | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
                    if ((idx4 & 7) == 0) s_as[t * (CY_ACT / 32) + (idx4 >> 3)] = qz_q8_scale(d);
                };
                // 2 rows at a time: fully unrolled, 8 rows' loads in flight cost 0.5 ms a round
                #pragma unroll 2
                for (int t = 0; t < T; ++t) {
                    for (int i = tid; i < CY_ACT / 4; i += CY_T) q4_act(t, i);
                }
                __syncthreads();
            }
            // Experts down + shared down. The default accumulates each row in its own slot
            // order: step's order. The dedup order is row 0's for row 0 only; a row t >= 1
            // sharing experts with an earlier row would accumulate them in that row's order,
            // and fp addition is not associative. FAST keeps the dedup loop (each unique
            // expert loaded once); the default's per-row d-row loads overlap between rows,
            // so L2 keeps most of the sharing.
            {
                const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
                const int sh_shift = (k32 & 1) << 4;
                const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
                float sg_v[T];
                #pragma unroll
                for (int t = 0; t < T; ++t) sg_v[t] = s_rp[t].sg[0];
                const char * dev_base = qz_sptr((const char *) L.de.v);
                const __half * des_base = qz_sptr(L.de.s);
                const int64_t deldv = L.de.ldv;
                const char * dsv_base = qz_sptr((const char *) L.ds.v);
                const __half * dss_base = qz_sptr(L.ds.s);
                const int64_t dsldv = L.ds.ldv;
                constexpr int FL_S = FL / 32;
                const unsigned int voff = (unsigned int) (sub * (int) deldv + li * 16);
                const unsigned int soff = (unsigned int) ((sub * FL_S + (k32 & ~1)) * 2);
                const unsigned int vlim = (unsigned int) (8 * deldv);
                const unsigned int slim = (unsigned int) (8 * FL_S * 2);
                auto dot256_down = [&](qz_v4u wa, qz_v4u wb, float swa, float swb, int t, int aoff, int soff_s) -> float {
                    if constexpr (FL == 128) {
                        const uint4 a0 = *(const uint4 *) (s_aq + t * CY_ACT + aoff + li * 16);
                        const float sa0 = s_as[t * (CY_ACT / 32) + soff_s + k32];
                        int dta = 0;
                        DOT4(dta, wa.x, a0.x); DOT4(dta, wa.y, a0.y); DOT4(dta, wa.z, a0.z); DOT4(dta, wa.w, a0.w);
                        dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                        float v = (li & 1) == 0 ? ((float) dta * swa * sa0) : 0.f;
                        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
                        v += __shfl_xor(v, 4, 8);
                        return v;
                    } else {
                        const uint4 a0 = *(const uint4 *) (s_aq + t * CY_ACT + aoff + li * 16);
                        const uint4 a1 = *(const uint4 *) (s_aq + t * CY_ACT + aoff + 128 + li * 16);
                        const float sa0 = s_as[t * (CY_ACT / 32) + soff_s + k32];
                        const float sa1 = s_as[t * (CY_ACT / 32) + soff_s + 4 + k32];
                        int dta = 0, dtb = 0;
                        DOT4(dta, wa.x, a0.x); DOT4(dta, wa.y, a0.y); DOT4(dta, wa.z, a0.z); DOT4(dta, wa.w, a0.w);
                        DOT4(dtb, wb.x, a1.x); DOT4(dtb, wb.y, a1.y); DOT4(dtb, wb.z, a1.z); DOT4(dtb, wb.w, a1.w);
                        dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                        dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
                        float v = (li & 1) == 0 ? ((float) dta * swa * sa0 + (float) dtb * swb * sa1) : 0.f;
                        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
                        v += __shfl_xor(v, 4, 8);
                        return v;
                    }
                };
                // Bit-exact deduplicated MoE down: 8 lanes/dim (256 tasks <= 480 waves -> ZERO 2nd-wave tail!)
                // with b32 scale loads.
                {
                    const int nu = s_nu;
                    for (int d0 = gw * 8; d0 < D; d0 += nw * 8) {
                        const int d = d0 + sub;
                        const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
                        struct dex { qz_v4u a, b; unsigned int sa, sb; };
                        auto ld = [&](int k) -> dex {
                            const int kk = k < nu ? k : nu - 1;
                            const int eid = __builtin_amdgcn_readfirstlane(s_ueid[kk]);
                            const int64_t pe = (int64_t) eid * D + db;
                            const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + pe * deldv), (short) 0, vlim, 0x00027000);
                            const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + pe * FL_S), (short) 0, slim, 0x00027000);
                            dex x{};
                            x.a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                            x.sa = __builtin_amdgcn_raw_buffer_load_b32(rs, soff, 0, 3);
                            if constexpr (FL > 128) {
                                x.b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 128u, 0, 3));
                                x.sb = __builtin_amdgcn_raw_buffer_load_b32(rs, soff + 8u, 0, 3);
                            }
                            return x;
                        };
                        auto run = [&](int k, const dex & x) {
                            if (k >= nu) return;
                            const float swa = __half2float(__ushort_as_half((unsigned short) (x.sa >> sh_shift)));
                            const float swb = (FL > 128) ? __half2float(__ushort_as_half((unsigned short) (x.sb >> sh_shift))) : 0.f;
                            unsigned int m0 = __builtin_amdgcn_readfirstlane(s_umask[k]);
                            while (m0) {
                                const int t = __ffs(m0) - 1;
                                m0 &= m0 - 1;
                                const int sl = __builtin_amdgcn_readfirstlane(s_uslot[k][t]);
                                const float v = s_wts[t][sl] * dot256_down(x.a, x.b, swa, swb, t, sl * FL, sl * FL_S);
                                if (li == 0) sm.w.down[((wave * T + t) * NE_USED + sl) * 8 + sub] = v;
                            }
                        };
                        dex c0 = ld(0), c1 = ld(1);
                        #pragma unroll 1
                        for (int k = 0; k < nu; k += 2) {
                            const dex n0 = ld(k + 2), n1 = ld(k + 3);
                            run(k, c0);
                            run(k + 1, c1);
                            c0 = n0; c1 = n1;
                        }
                        {
                            const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dsv_base + db * dsldv), (short) 0, (unsigned int) (8 * dsldv), 0x00027000);
                            const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (dss_base + db * FL_S), (short) 0, slim, 0x00027000);
                            qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                            qz_v4u w1{};
                            const unsigned int sha = __builtin_amdgcn_raw_buffer_load_b32(rs, soff, 0, 3);
                            unsigned int shb = 0;
                            if constexpr (FL > 128) {
                                w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 128u, 0, 3));
                                shb = __builtin_amdgcn_raw_buffer_load_b32(rs, soff + 8u, 0, 3);
                                asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(shb));
                            }
                            const float swa = __half2float(__ushort_as_half((unsigned short) (sha >> sh_shift)));
                            const float swb = (FL > 128) ? __half2float(__ushort_as_half((unsigned short) (shb >> sh_shift))) : 0.f;
                            #pragma unroll 1
                            for (int t = 0; t < T; ++t) {
                                const float sh_v = sg_v[t] * dot256_down(w0, w1, swa, swb, t, NE_USED * FL, NE_USED * FL_S);
                                if (li == 0 && d < D) {
                                    float acc = 0.f;
                                    #pragma unroll
                                    for (int sl = 0; sl < NE_USED; ++sl)
                                        acc += sm.w.down[((wave * T + t) * NE_USED + sl) * 8 + sub];
                                    acc += sh_v;
                                    push_t(t, d, acc);
                                }
                            }
                        }
                    }
                }
            }
        }
        const int next_sub = sub_i + 1;
        const float * next_nw = (next_sub > sub_end) ? nullptr
                              : ((next_sub == 2 * PLE_LAYER) ? nullptr
                              : (next_sub == 2 * NL ? A0.head_norm : A0.L[next_sub >> 1].hc_norm[next_sub & 1]));
        exch_sum_t(next_nw);
    }
#if Q4_PP == 2
    if (stage == 0) {
        cy_pp_push_R<T, (Q4_SPLIT > DF_TAP_LAYERS[0])>(Ap, pps, nb);
        bar();
        if (blockIdx.x == 0 && tid == 0) {
            __threadfence_system();
            __hip_atomic_store(Ap[0].pp_flag_dst, pps, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            *(volatile unsigned int *) Ap[0].xseq = xs;
            *(volatile unsigned int *) Ap[0].pp_seq = pps;
        }
        return;
    }
#endif

    constexpr int V = T;   // one pass over the vocab for every row (was 2 at a time from T = 4)
    __shared__ float s_bv[CY_W];
    __shared__ int s_bi[CY_W];
    if constexpr (T > 4) {
        // each lane 8 t / 8 t + 4 keeps row t's best of the logits it made; then one LDS
        // pass per block (ties: the lower id, as the per-row reduction below)
        __shared__ float s_cv[T][CY_W * 2];
        __shared__ int s_ci[T][CY_W * 2];
        const int my_t = lane >> 3;
        float bv = -INFINITY; int bi = 0x7fffffff;
        cy_vocab_gemv_lds<T>(Ap[0].out_w, Ap[0].nvl, s_aq, s_as, [&](int t, int r, float v) {
            if (!out_best) s_rp[t].logits[r] = v;
            if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
        });
        if ((lane & 3) == 0 && my_t < T) { s_cv[my_t][wave * 2 + ((lane >> 2) & 1)] = bv; s_ci[my_t][wave * 2 + ((lane >> 2) & 1)] = bi; }
        __syncthreads();
        if (tid < T) {
            float mv = s_cv[tid][0]; int mi = s_ci[tid][0];
            for (int j = 1; j < CY_W * 2; ++j)
                if (s_cv[tid][j] > mv || (s_cv[tid][j] == mv && s_ci[tid][j] < mi)) { mv = s_cv[tid][j]; mi = s_ci[tid][j]; }
            s_rp[tid].best_v[1 + blockIdx.x] = mv;
            s_rp[tid].best_i[1 + blockIdx.x] = mi;
        }
    } else
    #pragma unroll 1
    for (int first = 0; first < T; first += V) {
        float bv[V]; int bi[V];
        #pragma unroll
        for (int row = 0; row < V; ++row) { bv[row] = -INFINITY; bi[row] = 0x7fffffff; }
        cy_vocab_gemv<V>(Ap[0].out_w, Ap[0].nvl, s_aq + first * D, s_as + first * (D / 32),
                         [&](int row, int r, float v) {
            if (!out_best) s_rp[first + row].logits[r] = v;
            if (v > bv[row] || (v == bv[row] && r < bi[row])) { bv[row] = v; bi[row] = r; }
        });

        for (int row = 0; row < V; ++row) {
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
                s_rp[first + row].best_v[1 + blockIdx.x] = s_bv[0];
                s_rp[first + row].best_i[1 + blockIdx.x] = s_bi[0];
            }
            __syncthreads();
        }
    }
    bar();
    if (out_best) xs++;
    if (blockIdx.x == 0 && tid == 0) {
        float lv[T]; int li[T];
        for (int row = 0; row < T; ++row) {
            const auto & A = Ap[row];
            float v = A.best_v[1]; int i = A.best_i[1];
            for (int b = 2; b <= nb; ++b)
                if (A.best_v[b] > v || (A.best_v[b] == v && A.best_i[b] < i)) {
                    v = A.best_v[b]; i = A.best_i[b];
                }
            const int gid = i + A.card * A.nvl;
            A.best_v[0] = v; A.best_i[0] = gid;
            lv[row] = v; li[row] = gid;
        }
        if (out_best) {
            float * px = Ap[0].xin_px + Q4_XV_OFF + (size_t) (xs & 1) * T * D;
#if Q4_TP == 4
            float * px2 = Ap[0].xin_px2 + Q4_XV_OFF + (size_t) (xs & 1) * T * D;
            float * px3 = Ap[0].xin_px3 + Q4_XV_OFF + (size_t) (xs & 1) * T * D;
#endif
            for (int row = 0; row < T; ++row) {
                px[2 * row] = lv[row]; px[2 * row + 1] = __int_as_float(li[row]);
#if Q4_TP == 4
                px2[2 * row] = lv[row]; px2[2 * row + 1] = __int_as_float(li[row]);
                px3[2 * row] = lv[row]; px3[2 * row + 1] = __int_as_float(li[row]);
#endif
            }
            __threadfence_system();
            __hip_atomic_store(Ap[0].xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#if Q4_TP == 4
            __hip_atomic_store(Ap[0].xflag_px2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(Ap[0].xflag_px3, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
            cy_wait_flag(Ap[0], xs);
#if Q4_TP == 4
            cy_wait_flag_at(Ap[0], Ap[0].xflag_mine2, xs);
            cy_wait_flag_at(Ap[0], Ap[0].xflag_mine3, xs);
#endif
            __builtin_amdgcn_buffer_wbinvl1();
            const float * pm = Ap[0].xin_mine + Q4_XV_OFF + (size_t) (xs & 1) * T * D;
#if Q4_TP == 4
            const float * pm2 = Ap[0].xin_mine2 + Q4_XV_OFF + (size_t) (xs & 1) * T * D;
            const float * pm3 = Ap[0].xin_mine3 + Q4_XV_OFF + (size_t) (xs & 1) * T * D;
#endif
            for (int row = 0; row < T; ++row) {
                const float pv = __builtin_nontemporal_load(pm + 2 * row);
                const int pi = __float_as_int(__builtin_nontemporal_load(pm + 2 * row + 1));
                if (pv > lv[row] || (pv == lv[row] && pi < li[row])) { lv[row] = pv; li[row] = pi; }
#if Q4_TP == 4
                const float pv2 = __builtin_nontemporal_load(pm2 + 2 * row);
                const int pi2 = __float_as_int(__builtin_nontemporal_load(pm2 + 2 * row + 1));
                if (pv2 > lv[row] || (pv2 == lv[row] && pi2 < li[row])) { lv[row] = pv2; li[row] = pi2; }
                const float pv3 = __builtin_nontemporal_load(pm3 + 2 * row);
                const int pi3 = __float_as_int(__builtin_nontemporal_load(pm3 + 2 * row + 1));
                if (pv3 > lv[row] || (pv3 == lv[row] && pi3 < li[row])) { lv[row] = pv3; li[row] = pi3; }
#endif
            }
            for (int row = 0; row < T; ++row) out_best[row] = li[row];
        }
        *(volatile unsigned int *) Ap[0].xseq = xs;
#if Q4_PP == 2
        *(volatile unsigned int *) Ap[0].pp_seq = pps;
#endif
    }
}

// ---- Fused persistent MTP kernel: optional catch-up K/V + draft in ONE launch ----
// - Loads mtp_eh ([2048, 4096]) ONCE across all 4 HC streams (and both catch-up + draft rows!)
// - Shares hc_attn (hc_di + hc_up), wk, wv, and index.wk loads between catch-up and draft rows
// - Runs wq, attention, wo, MoE FFN, hc_head, and lm_head ONLY for the draft row!
// Eliminates engine.mtp_fill (~25 prefill kernels + sync) from the decode loop!
template <int MT>
__global__ void __launch_bounds__(CY_T) q4_mtp_cycle(
        qz_barrier_state * bst, const q4c_args * Mp,
        int n_cu, q4c_mtp_cu cu,
        int draft_tok, int draft_pos, const float * draft_hidden,
        int n_draft, int * out_drafts,
        q4c_batch * batch_out = nullptr, const hparams * hp_d = nullptr,
        int prev1 = -1, int prev2 = -1, int step_idx = 0, const int * tok_in = nullptr) {
    __shared__ __attribute__((aligned(16))) union {
        struct {
            int8_t e_aq[MT][D];
            float e_as[MT][D / 32];
            int8_t h_aq[MT][HC][D];
            float h_as[MT][HC][D / 32];
        } eh;
        struct {
            int8_t aq[MT * (CY_ACT > D ? CY_ACT : D)];
            float as[MT * (CY_ACT / 32)];
            float mix[MT * D];
            float x[HD];
            float ws[65];
        } w;
        struct {
            __half buf[Q4_FL_TP * HD];
            __half pw[QR_HQL * Q4_FL_TP];
        } fl;
        qsa_sort<CY_T>::storage_type index_sort;
        qsa_radix_storage<CY_T> index_radix;
        qsa_fast12_storage fast12;
    } sm;
    __shared__ float s_red[CY_W];
    __shared__ float s_red2[MT][CY_W];
    __shared__ float s_red4[MT][CY_W][HC];
    __shared__ float s_inv[MT][HC];
    __shared__ float s_wts[NE_USED];
    __shared__ int s_ids[NE_USED];
    const int tid_k = threadIdx.x, nb = gridDim.x;
    int tid = tid_k, wave = tid >> 6, lane = tid & 63;
    int kb = 0;
    auto bar = [&]() { qz_grid_barrier(bst, ++kb); };
    const auto & A = Mp[0];   // draft row (index 0); catch-up rows use Mp[1..n_cu]
    const float eps = A.eps;
    unsigned int xs = *(volatile unsigned int *) A.xseq;

    const int step = step_idx;
    const int cur_cu = (step == 0) ? n_cu : 0;
    const int nrows = 1 + cur_cu;
    const int * d_src = tok_in ? tok_in : out_drafts;
    const int cur_tok = (step == 0) ? draft_tok : *(volatile int *) &d_src[step - 1];
    const int cur_pos = draft_pos + step;
    const float * cur_hid = (step == 0) ? draft_hidden : Mp[1].R;

    // 1. Dequantize token embedding(s) for draft (row 0) and optional catch-up (rows 1..cur_cu)
    for (int r = 0; r < nrows; ++r) {
        const int tok = r == 0 ? cur_tok : cu.tok[r - 1];
        float * emb = Mp[r].emb;
        for (int i = cy_gt(); i < D; i += nb * CY_T)
            emb[i] = (float) A.emb_v[(int64_t) tok * A.emb_ld + i] * __half2float(A.emb_s[(int64_t) tok * (D / 32) + i / 32]);
    }
    bar();

    // 2. Quantize enorm(emb) and hnorm(hidden[0..3]) into sm.eh for nrows (1..3)
    auto quant_norm_vec = [&](const float * src, const float * nw, int8_t * dst_q, float * dst_s) {
        const float4 v = ((const float4 *) src)[tid];
        float ss = qr_wsum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        if (lane == 0) s_red[wave] = ss;
        __syncthreads();
        float tot = 0.f;
        #pragma unroll
        for (int wv = 0; wv < CY_W; ++wv) tot += s_red[wv];
        const float inv = 1.f / sqrtf(tot / D + eps);
        const float4 n4 = ((const float4 *) nw)[tid];
        const float x0 = v.x * inv * n4.x, x1 = v.y * inv * n4.y;
        const float x2 = v.z * inv * n4.z, x3 = v.w * inv * n4.w;
        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float d = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ((unsigned int *) dst_q)[tid] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                      | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                      | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                      | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
        if ((tid & 7) == 0) dst_s[tid >> 3] = qz_q8_scale(d);
        __syncthreads();
    };
    for (int r = 0; r < nrows; ++r) {
        quant_norm_vec(Mp[r].emb, A.mtp_enorm, sm.eh.e_aq[r], sm.eh.e_as[r]);
        const float * hid = r == 0 ? cur_hid : cu.hid[r - 1];
        #pragma unroll
        for (int h = 0; h < HC; ++h)
            quant_norm_vec(hid + h * D, A.mtp_hnorm + h * D, sm.eh.h_aq[r][h], sm.eh.h_as[r][h]);
    }

    // 3. Single-pass eh_proj ([2048, 4096]): loads mtp_eh ONCE across all 4 HC streams AND nrows!
    {
        const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
        const int k32 = lane >> 1;
        const char * vb = qz_sptr((const char *) A.mtp_eh.v);
        const __half * sb = qz_sptr(A.mtp_eh.s);
        const int64_t ldv = A.mtp_eh.ldv;
        for (int row = gw; row < D; row += nw) {
            const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) row);
            const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (vb + rb * ldv), (short) 0, 2 * D, 0x00027000);
            const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (sb + rb * (2 * D / 32)), (short) 0, 2 * D / 16, 0x00027000);
            float e_lo[MT], e_hi[MT];
            {
                const unsigned int voff0 = (unsigned int) (lane * 16);
                const unsigned int soff0 = (unsigned int) (k32 * 2);
                qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff0, 0, 3));
                const unsigned short sh0 = __builtin_amdgcn_raw_buffer_load_b16(rs, soff0, 0, 3);
                const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff0 + 1024u, 0, 3));
                const unsigned short sh1 = __builtin_amdgcn_raw_buffer_load_b16(rs, soff0 + 64u, 0, 3);
                asm volatile ("" : "+v"(w0.x) : "v"(w1.w), "v"(sh1));
                const float sw0 = __half2float(__ushort_as_half(sh0));
                const float sw1 = __half2float(__ushort_as_half(sh1));
                for (int r = 0; r < nrows; ++r) {
                    const uint4 a0 = *(const uint4 *) (sm.eh.e_aq[r] + voff0);
                    int d0 = 0; DOT4(d0, w0.x, a0.x); DOT4(d0, w0.y, a0.y); DOT4(d0, w0.z, a0.z); DOT4(d0, w0.w, a0.w);
                    d0 += __builtin_amdgcn_update_dpp(0, d0, 0xB1, 0xF, 0xF, true);
                    e_lo[r] = (float) d0 * sw0 * sm.eh.e_as[r][k32];
                    const uint4 a1 = *(const uint4 *) (sm.eh.e_aq[r] + voff0 + 1024u);
                    int d1 = 0; DOT4(d1, w1.x, a1.x); DOT4(d1, w1.y, a1.y); DOT4(d1, w1.z, a1.z); DOT4(d1, w1.w, a1.w);
                    d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                    e_hi[r] = (float) d1 * sw1 * sm.eh.e_as[r][32 + k32];
                }
            }
            {
                const unsigned int voff2 = (unsigned int) (2048 + lane * 16);
                const unsigned int soff2 = (unsigned int) ((64 + k32) * 2);
                qz_v4u w2 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff2, 0, 3));
                const unsigned short sh2 = __builtin_amdgcn_raw_buffer_load_b16(rs, soff2, 0, 3);
                const qz_v4u w3 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff2 + 1024u, 0, 3));
                const unsigned short sh3 = __builtin_amdgcn_raw_buffer_load_b16(rs, soff2 + 64u, 0, 3);
                asm volatile ("" : "+v"(w2.x) : "v"(w3.w), "v"(sh3));
                const float sw2 = __half2float(__ushort_as_half(sh2));
                const float sw3 = __half2float(__ushort_as_half(sh3));
                for (int r = 0; r < nrows; ++r) {
                    #pragma unroll
                    for (int h = 0; h < HC; ++h) {
                        const uint4 a2 = *(const uint4 *) (sm.eh.h_aq[r][h] + lane * 16);
                        int d2 = 0; DOT4(d2, w2.x, a2.x); DOT4(d2, w2.y, a2.y); DOT4(d2, w2.z, a2.z); DOT4(d2, w2.w, a2.w);
                        d2 += __builtin_amdgcn_update_dpp(0, d2, 0xB1, 0xF, 0xF, true);
                        const float lo = e_lo[r] + (float) d2 * sw2 * sm.eh.h_as[r][h][k32];
                        const uint4 a3 = *(const uint4 *) (sm.eh.h_aq[r][h] + 1024 + lane * 16);
                        int d3 = 0; DOT4(d3, w3.x, a3.x); DOT4(d3, w3.y, a3.y); DOT4(d3, w3.z, a3.z); DOT4(d3, w3.w, a3.w);
                        d3 += __builtin_amdgcn_update_dpp(0, d3, 0xB1, 0xF, 0xF, true);
                        const float hi = e_hi[r] + (float) d3 * sw3 * sm.eh.h_as[r][h][32 + k32];
                        const float acc = qz_wsum_even32_exact(lo + hi);
                        if (lane == 0) Mp[r].R[h * D + row] = acc;
                    }
                }
            }
        }
    }
    bar();

    int8_t * const s_aq = sm.w.aq;
    float * const s_as = sm.w.as;
    float * const s_mix = sm.w.mix;
    const q4c_layer & L = A.L[0];
    const bool index = L.index.raw != nullptr;
    const bool sparse = index && cur_pos >= QSA_FIRST;

    // 4. Attention GR mixer (shared across draft + optional catch-up!)
    {
        const float * nw = L.hc_norm[0];
        const qw & di = L.hc_di[0];
        const qw & up = L.hc_up[0];
        const int base = wave * 1024 + lane * 16;
        const int k32 = lane >> 1;
        const int stream = wave >> 1;
        const float4 * np = (const float4 *) (nw + base);
        const float4 n0 = np[0], n1 = np[1], n2 = np[2], n3 = np[3];
        uint4 qa[MT];
        float sa[MT];
        for (int r = 0; r < nrows; ++r) {
            const float4 * rp = (const float4 *) (Mp[r].R + base);
            float4 r0 = rp[0], r1 = rp[1], r2 = rp[2], r3 = rp[3];
            float ss = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w
                     + r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w
                     + r2.x * r2.x + r2.y * r2.y + r2.z * r2.z + r2.w * r2.w
                     + r3.x * r3.x + r3.y * r3.y + r3.z * r3.z + r3.w * r3.w;
            ss = qr_wsum(ss);
            if (lane == 0) s_red2[r][wave] = ss;
            __syncthreads();
            const float iv = rsqrtf((s_red2[r][stream * 2] + s_red2[r][stream * 2 + 1]) / D + eps);
            if (blockIdx.x == 0 && tid < HC)
                Mp[r].inv[tid] = rsqrtf((s_red2[r][tid * 2] + s_red2[r][tid * 2 + 1]) / D + eps);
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
            sa[r] = qz_q8_scale(d);
            auto pk4 = [&](float4 v) -> unsigned int {
                return ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
                     | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
                     | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
                     | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
            };
            qa[r] = make_uint4(pk4(r0), pk4(r1), pk4(r2), pk4(r3));
        }
        __syncthreads();
        const unsigned int voff = (unsigned int) base;
        const unsigned int soff = (unsigned int) ((wave * 32 + k32) * 2);
        const char * dv_base = qz_sptr((const char *) di.v);
        const __half * ds_base = qz_sptr(di.s);
        const int64_t ldv = di.ldv;
        const int b = blockIdx.x, nlim = di.N - 1;
        qz_v4u w[4]; unsigned short sh[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int rk = b + k * nb, rkc = rk <= nlim ? rk : nlim;
            const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) rkc);
            const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dv_base + rb * ldv), (short) 0, HCD, 0x00027000);
            const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (ds_base + rb * 256), (short) 0, 512, 0x00027000);
            w[k]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
            sh[k] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
        }
        const int r4 = b + 4 * nb;
        qz_v4u w4; unsigned short sh4 = 0;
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
            const float sw = __half2float(__ushort_as_half(sh[k]));
            for (int r = 0; r < nrows; ++r) {
                int dt = 0;
                DOT4(dt, w[k].x, qa[r].x); DOT4(dt, w[k].y, qa[r].y); DOT4(dt, w[k].z, qa[r].z); DOT4(dt, w[k].w, qa[r].w);
                dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
                const float acc = qz_wsum_even32_exact((float) dt * sw * sa[r]);
                if (lane == 0) s_red4[r][wave][k] = acc;
            }
        }
        if (r4 < di.N) {
            const float sw4 = __half2float(__ushort_as_half(sh4));
            for (int r = 0; r < nrows; ++r) {
                int dt = 0;
                DOT4(dt, w4.x, qa[r].x); DOT4(dt, w4.y, qa[r].y); DOT4(dt, w4.z, qa[r].z); DOT4(dt, w4.w, qa[r].w);
                dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
                const float acc4 = qz_wsum_even32_exact((float) dt * sw4 * sa[r]);
                if (lane == 0) s_red2[r][wave] = acc4;
            }
        }
        __syncthreads();
        if (tid < 4 * nrows) {
            const int r = tid >> 2, k = tid & 3, rk = b + k * nb;
            if (rk < di.N) {
                float s = 0.f;
                #pragma unroll
                for (int wv = 0; wv < CY_W; wv++) s += s_red4[r][wv][k];
                Mp[r].li[rk] = s;
            }
        } else if (tid >= 4 * nrows && tid < 5 * nrows && r4 < di.N) {
            const int r = tid - 4 * nrows;
            float s = 0.f;
            #pragma unroll
            for (int wv = 0; wv < CY_W; wv++) s += s_red2[r][wv];
            Mp[r].li[r4] = s;
        }
        bar();
        if (wave < nrows) {
            const int r = wave;
            const float4 li4 = ((const float4 *) Mp[r].li)[lane];
            const float x0 = qr_silu(li4.x * (1.f / HC)), x1 = qr_silu(li4.y * (1.f / HC));
            const float x2 = qr_silu(li4.z * (1.f / HC)), x3 = qr_silu(li4.w * (1.f / HC));
            float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.f, id = am > 0.f ? 127.f / am : 0.f;
            ((unsigned int *) (s_aq + r * HCR))[lane] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                      | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                      | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                      | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
            if ((lane & 7) == 0) s_as[r * (HCR / 32) + (lane >> 3)] = qz_q8_scale(d);
            if (lane < HC) {
                s_inv[r][lane] = Mp[r].inv[lane];
                if (r == 0 && blockIdx.x == 0) A.inj[lane] = A.li[HCR + lane] * (1.f / HC);
            }
        }
        __syncthreads();
        const int sub = lane >> 3, li = lane & 7, k32_u = li >> 1;
        const int gw = wave * nb + blockIdx.x, nw_g = nb * CY_W;
        const char * uv_base = qz_sptr((const char *) up.v);
        const __half * us_base = qz_sptr(up.s);
        const int64_t uldv = up.ldv;
        const unsigned int uvoff = (unsigned int) (sub * (int) uldv + li * 16);
        const unsigned int usoff = (unsigned int) ((sub * 8 + k32_u) * 2);
        const unsigned int uvlim = (unsigned int) (8 * uldv);
        for (int d0 = gw * 8; d0 < D; d0 += nw_g * 8) {
            const int d = d0 + sub;
            const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
            float gv[MT][HC];
            #pragma unroll
            for (int c0 = 0; c0 < HC; c0 += 2) {
                const int64_t p0 = (int64_t) c0 * D + db, p1 = (int64_t) (c0 + 1) * D + db;
                const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p0 * uldv), (short) 0, uvlim, 0x00027000);
                const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p0 * 8), (short) 0, 128, 0x00027000);
                const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p1 * uldv), (short) 0, uvlim, 0x00027000);
                const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p1 * 8), (short) 0, 128, 0x00027000);
                qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, uvoff, 0, 3));
                const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, uvoff + 128u, 0, 3));
                const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs0, usoff, 0, 3);
                const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs0, usoff + 8u, 0, 3);
                const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, uvoff, 0, 3));
                const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, uvoff + 128u, 0, 3));
                const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs1, usoff, 0, 3);
                const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs1, usoff + 8u, 0, 3);
                asm volatile ("" : "+v"(w0a.x) : "v"(w1b.w), "v"(sh1b));
                const float sw0a = __half2float(__ushort_as_half(sh0a)), sw0b = __half2float(__ushort_as_half(sh0b));
                const float sw1a = __half2float(__ushort_as_half(sh1a)), sw1b = __half2float(__ushort_as_half(sh1b));
                for (int r = 0; r < nrows; ++r) {
                    const uint4 a0 = *(const uint4 *) (s_aq + r * HCR + li * 16);
                    const uint4 a1 = *(const uint4 *) (s_aq + r * HCR + 128 + li * 16);
                    const float sa0 = s_as[r * (HCR / 32) + k32_u];
                    const float sa1 = s_as[r * (HCR / 32) + 4 + k32_u];
                    int dt0a = 0, dt0b = 0, dt1a = 0, dt1b = 0;
                    DOT4(dt0a, w0a.x, a0.x); DOT4(dt0a, w0a.y, a0.y); DOT4(dt0a, w0a.z, a0.z); DOT4(dt0a, w0a.w, a0.w);
                    DOT4(dt0b, w0b.x, a1.x); DOT4(dt0b, w0b.y, a1.y); DOT4(dt0b, w0b.z, a1.z); DOT4(dt0b, w0b.w, a1.w);
                    DOT4(dt1a, w1a.x, a0.x); DOT4(dt1a, w1a.y, a0.y); DOT4(dt1a, w1a.z, a0.z); DOT4(dt1a, w1a.w, a0.w);
                    DOT4(dt1b, w1b.x, a1.x); DOT4(dt1b, w1b.y, a1.y); DOT4(dt1b, w1b.z, a1.z); DOT4(dt1b, w1b.w, a1.w);
                    dt0a += __builtin_amdgcn_update_dpp(0, dt0a, 0xB1, 0xF, 0xF, true);
                    dt0b += __builtin_amdgcn_update_dpp(0, dt0b, 0xB1, 0xF, 0xF, true);
                    dt1a += __builtin_amdgcn_update_dpp(0, dt1a, 0xB1, 0xF, 0xF, true);
                    dt1b += __builtin_amdgcn_update_dpp(0, dt1b, 0xB1, 0xF, 0xF, true);
                    float g0 = (li & 1) == 0 ? ((float) dt0a * sw0a * sa0 + (float) dt0b * sw0b * sa1) : 0.f;
                    float g1 = (li & 1) == 0 ? ((float) dt1a * sw1a * sa0 + (float) dt1b * sw1b * sa1) : 0.f;
                    g0 += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g0), 0x4E, 0xF, 0xF, true));
                    g0 += __shfl_xor(g0, 4, 8);
                    g1 += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g1), 0x4E, 0xF, 0xF, true));
                    g1 += __shfl_xor(g1, 4, 8);
                    gv[r][c0] = g0; gv[r][c0 + 1] = g1;
                }
            }
            if (li == 0 && d < D) {
                for (int r = 0; r < nrows; ++r) {
                    float acc_m = 0.f;
                    #pragma unroll
                    for (int c = 0; c < HC; c++) {
                        const int64_t pc = (int64_t) c * D + d;
                        acc_m += (Mp[r].R[pc] * s_inv[r][c] * nw[pc]) * qr_sigm(gv[r][c]);
                    }
                    Mp[r].mixed[d] = acc_m * (1.f / HC);
                }
            }
        }
        bar();
    }

    // Quantize mixed for draft (0) and optional catch-up (1)
    for (int r = 0; r < nrows; ++r) {
        const float4 v = ((const float4 *) Mp[r].mixed)[tid];
        if (index) ((float4 *) (s_mix + r * D))[tid] = v;
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float d = am / 127.f, id = am > 0.f ? 127.f / am : 0.f;
        ((unsigned int *) (s_aq + r * D))[tid] = ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
                                               | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
                                               | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
                                               | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
        if ((tid & 7) == 0) s_as[r * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
    }
    __syncthreads();

    // 5. Projections: wq for draft ONLY; wk, wv, index.wk shared across draft + catch-up!
    {
        constexpr int NQ_A = QR_HQL * 2 * HD;
        cy_gemv_2k_paired(L.wq, NQ_A, s_aq, s_as, [&](int r, float v) { A.qg[r] = v; });
        const int gw = wave * nb + blockIdx.x, nw = nb * CY_W;
        for (int r = gw; r < 2 * HD; r += nw) {
            const bool is_k = r < HD;
            const qw & W = is_k ? L.wk : L.wv;
            const int rr = is_k ? r : (r - HD);
            if (nrows == 1) {
                const float v = cy_dot_k<D>(W, rr, s_aq, s_as, lane);
                if (lane == 0) { if (is_k) A.kr[rr] = v; else A.vr[rr] = v; }
            } else if (nrows == 2) {
                float v[2];
                qz_gemv_coal16_t<2, D, 3>((const unsigned char *) s_aq, s_as, (const char *) W.v, W.s, HD, rr, lane, v);
                if (lane == 0) for (int k = 0; k < 2; ++k) { if (is_k) Mp[k].kr[rr] = v[k]; else Mp[k].vr[rr] = v[k]; }
            } else if constexpr (MT >= 3) {
                float v[3];
                qz_gemv_coal16_t<3, D, 3>((const unsigned char *) s_aq, s_as, (const char *) W.v, W.s, HD, rr, lane, v);
                if (lane == 0) for (int k = 0; k < 3; ++k) { if (is_k) Mp[k].kr[rr] = v[k]; else Mp[k].vr[rr] = v[k]; }
            }
        }
        if (index) {
            const int rows = sparse ? (NIDX + 1) * IDXD : IDXD;
            for (int r = gw; r < rows; r += nw) {
                const bool key = r < IDXD;
                const int nr = key ? nrows : 1;
                float acc[MT];
                cy_bf16_dot_2k<MT>(key ? L.index.wk_bf16 : L.index.wq_bf16, key ? r : (r - IDXD), s_mix, nr, lane, acc);
                for (int k = 0; k < nr; ++k) {
                    if (lane == 0) {
                        if (key) {
                            const int p = (k == 0) ? cur_pos : cu.pos[k - 1];
                            L.index.raw[(size_t) q4_phys_row(A.ptab, p) * IDXD + r] = __float2half(acc[k]);
                        } else {
                            A.index_q[r - IDXD] = acc[0];
                        }
                    }
                }
            }
        }
    }
    bar();

    // 6. Q/K norm + RoPE + KV write (draft Q[0..7], draft K/V, optional catch-up K/V)
    {
        const int n_units = QR_HQL + nrows;
        for (int u = blockIdx.x; u < n_units; u += nb) {
            const bool act = tid < HD;
            const bool is_q = u < QR_HQL;
            const int k_row = u - QR_HQL;
            const int pos = (is_q || k_row == 0) ? cur_pos : cu.pos[k_row - 1];
            const float * src = is_q ? A.qg + (size_t) u * 2 * HD : nullptr;
            const float xv = act ? (is_q ? src[tid] : Mp[k_row].kr[tid]) : 0.f;
            const float ms = cy_bsum(xv * xv, s_red) / HD;
            if (act) sm.w.x[tid] = xv / sqrtf(ms + eps) * (is_q ? L.qn[tid] : L.kn[tid]);
            __syncthreads();
            if (act) {
                float o = sm.w.x[tid];
                if (tid < ROPE) {
                    const int i = tid % (ROPE / 2);
                    const float th = (float) (pos + A.rope_shift) * powf(A.rope_base, -2.f * i / ROPE);
                    const float c = cosf(th), sn = sinf(th);
                    o = tid < ROPE / 2 ? sm.w.x[i] * c - sm.w.x[i + ROPE / 2] * sn : sm.w.x[i] * sn + sm.w.x[i + ROPE / 2] * c;
                }
                if (is_q) A.q16[u * HD + tid] = __float2half(o);
                else {
                    const int pr = q4_phys_row(A.ptab, pos);
                    if (L.kc_q) { q4_kv_store_q8(o, L.kc_q, L.kc_s, (size_t) pr, tid); q4_kv_store_q8(Mp[k_row].vr[tid], L.vc_q, L.vc_s, (size_t) pr, tid); }
                    else { L.kc[(size_t) pr * HD + tid] = __float2half(o); L.vc[(size_t) pr * HD + tid] = __float2half(Mp[k_row].vr[tid]); }
                }
            }
            __syncthreads();
        }
        if (index && blockIdx.x == n_units) {
            if (wave < NIDX && sparse)
                cy_qsa_query(A, L.index, A.index_q + wave * IDXD, cur_pos);
            if (wave == NIDX) {
                for (int k = 0; k < cur_cu; ++k)
                    if ((cu.pos[k] + 1) % CRATIO == 0)
                        cy_qsa_pool(A, L.index, (cu.pos[k] + 1) / CRATIO - 1);
                if ((cur_pos + 1) % CRATIO == 0)
                    cy_qsa_pool(A, L.index, (cur_pos + 1) / CRATIO - 1);
            }
        }
    }
    bar();
    if (sparse) {
        const int complete = (cur_pos + 1) / CRATIO;
        qsa_scores(L.index.pooled, A.index_q, A.index_scores, complete,
                   wave * nb + blockIdx.x, nb * CY_W, A.ptab);
        bar();
        if (blockIdx.x == 0) {
            if (complete <= QSA_SHORT_POOLS) {
                qsa_select<CY_T>(A.index_scores, A.index_keep, complete, sm.index_sort);
                if (A.index_gather) {
                    __syncthreads();
                    qsa_compact<CY_T>(A.index_keep, complete, A.index_list);
                }
            } else if (A.index_gather) {
                qsa_select_fast12(A.index_scores, A.index_keep, complete, sm.fast12, A.index_list);
            } else {
                qsa_select_large<CY_T>(A.index_scores, A.index_keep, complete, sm.index_radix);
            }
        }
        bar();
    }

    // 7. Draft row attention, wo, exchange, FFN GR, MoE FFN, exchange, head GR, lm_head
    const int ns = nb < Q4_FL_NS ? nb : Q4_FL_NS;
    const bool gather = sparse && A.index_gather;
    cy_fl_flash(L.kc, L.vc, A.q16, A.fl_pm, A.fl_pl, A.fl_pacc, cur_pos, sm.fl.buf, sm.fl.pw, tid, ns,
                sparse ? A.index_keep : nullptr, gather ? A.index_list : nullptr, A.ptab,
                L.kc_q, L.kc_s, L.vc_q, L.vc_s);
    bar();
    const int npv = gather ? A.index_list[0] * CRATIO + (cur_pos + 1) % CRATIO : cur_pos + 1;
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

    auto push = [&](int d, float v) {
        A.part[d] = v;
    };
    auto exch_sum = [&](const float * next_nw) {
        bar();
        if (blockIdx.x == 0) {
#if Q4_TP == 4
            const uint64_t own_b = cy_bf16_pack4(((const float4 *) A.part)[tid]);
            ((uint64_t *) (A.xin_px + (size_t) (xs & 1) * D))[tid] = own_b;
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                cy_wait_flag(A, xs);
            }
            __syncthreads();
            __builtin_amdgcn_buffer_wbinvl1();
            const float4 own0 = cy_bf16_unpack4(own_b);
            const uint64_t * px0 = (const uint64_t *) (A.xin_mine + (size_t) (xs & 1) * D) + tid;
            const float4 p1 = cy_bf16_unpack4(__builtin_nontemporal_load(px0));
            const float4 pr = (A.card & 1) == 0
                    ? make_float4(__fadd_rn(own0.x, p1.x), __fadd_rn(own0.y, p1.y), __fadd_rn(own0.z, p1.z), __fadd_rn(own0.w, p1.w))
                    : make_float4(__fadd_rn(p1.x, own0.x), __fadd_rn(p1.y, own0.y), __fadd_rn(p1.z, own0.z), __fadd_rn(p1.w, own0.w));
            ((uint64_t *) (A.xin_px2 + (size_t) (xs & 1) * D))[tid] = cy_bf16_pack4(pr);
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                __hip_atomic_store(A.xflag_px2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
#else
            ((float4 *) (A.xin_px + (size_t) (xs & 1) * D))[tid] = ((const float4 *) A.part)[tid];
            __syncthreads();
            if (tid == 0) {
                __threadfence_system();
                __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
#endif
        }
        if (blockIdx.x < HC) {
            const int s = blockIdx.x;
            if (tid == 0) {
                cy_wait_flag(A, xs);
#if Q4_TP == 4
                cy_wait_flag_at(A, A.xflag_mine2, xs);
#endif
            }
            __syncthreads();
            __builtin_amdgcn_buffer_wbinvl1();
            const float inj_s = 2.f * qr_sigm(A.inj[s]);
#if Q4_TP == 4
            const float4 own = cy_bf16_unpack4(cy_bf16_pack4(((const float4 *) A.part)[tid]));
            const uint64_t * px = (const uint64_t *) (A.xin_mine + (size_t) (xs & 1) * D) + tid;
            const float4 peer = cy_bf16_unpack4(__builtin_nontemporal_load(px));
            const float4 pair = (A.card & 1) == 0
                    ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
                    : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
            const float4 pair_b = cy_bf16_unpack4(cy_bf16_pack4(pair));
            const uint64_t * px2 = (const uint64_t *) (A.xin_mine2 + (size_t) (xs & 1) * D) + tid;
            const float4 peer2 = cy_bf16_unpack4(__builtin_nontemporal_load(px2));
            const float4 v = A.card < 2
                    ? make_float4(__fadd_rn(pair_b.x, peer2.x), __fadd_rn(pair_b.y, peer2.y), __fadd_rn(pair_b.z, peer2.z), __fadd_rn(pair_b.w, peer2.w))
                    : make_float4(__fadd_rn(peer2.x, pair_b.x), __fadd_rn(peer2.y, pair_b.y), __fadd_rn(peer2.z, pair_b.z), __fadd_rn(peer2.w, pair_b.w));
#else
            const float4 own = ((const float4 *) A.part)[tid];
            const float * px = A.xin_mine + (size_t) (xs & 1) * D + tid * 4;
            const float4 peer = __builtin_bit_cast(float4, __builtin_nontemporal_load((const qz_v4u *) px));
            const float4 v = (A.card & 1) == 0
                    ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
                    : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
#endif
            float4 r = ((const float4 *) (A.R + s * D))[tid];
            r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
            ((float4 *) (A.R + s * D))[tid] = r;
            float ss = qr_wsum(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
            if (lane == 0) s_red[wave] = ss;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                #pragma unroll
                for (int wv = 0; wv < CY_W; wv++) tot += s_red[wv];
                const float iv = rsqrtf(tot / D + eps);
                s_inv[0][0] = iv;
                A.inv[s] = iv;
            }
            if (next_nw) {
                __syncthreads();
                const float iv = s_inv[0][0];
                const float4 nw4 = ((const float4 *) (next_nw + s * D))[tid];
                const float x0 = r.x * iv * nw4.x, x1 = r.y * iv * nw4.y;
                const float x2 = r.z * iv * nw4.z, x3 = r.w * iv * nw4.w;
                float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
                am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
                am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.f, id = am > 0.f ? 127.f / am : 0.f;
                ((unsigned int *) (A.aq8k + s * D))[tid] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                         | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                         | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                         | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
                if ((tid & 7) == 0) A.as8k[s * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
            }
        }
        bar();
    };
    auto mix12_1 = [&](const float * nw, const qw & di, const qw & up, bool has_inj) {
        const int base = wave * 1024 + lane * 16, k32 = lane >> 1;
        const uint4 qa = *(const uint4 *) (A.aq8k + base);
        const float sa = A.as8k[wave * 32 + k32];
        const unsigned int voff = (unsigned int) base, soff = (unsigned int) ((wave * 32 + k32) * 2);
        const char * dv_base = qz_sptr((const char *) di.v);
        const __half * ds_base = qz_sptr(di.s);
        const int64_t ldv = di.ldv;
        const int b = blockIdx.x, nlim = di.N - 1;
        qz_v4u w[4]; unsigned short sh[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int rk = b + k * nb, rkc = rk <= nlim ? rk : nlim;
            const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) rkc);
            const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dv_base + rb * ldv), (short) 0, HCD, 0x00027000);
            const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (ds_base + rb * 256), (short) 0, 512, 0x00027000);
            w[k]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
            sh[k] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
        }
        const int r4 = b + 4 * nb;
        qz_v4u w4; unsigned short sh4 = 0;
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
            if (lane == 0) s_red4[0][wave][k] = acc;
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
                for (int wv = 0; wv < CY_W; wv++) s += s_red4[0][wv][tid];
                A.li[rk] = s;
            }
        } else if (tid == 4 && r4 < di.N) {
            float s = 0.f;
            #pragma unroll
            for (int wv = 0; wv < CY_W; wv++) s += s_red[wv];
            A.li[r4] = s;
        }
        bar();
        if (wave == 0) {
            const float4 li4 = ((const float4 *) A.li)[lane];
            const float x0 = qr_silu(li4.x * (1.f / HC)), x1 = qr_silu(li4.y * (1.f / HC));
            const float x2 = qr_silu(li4.z * (1.f / HC)), x3 = qr_silu(li4.w * (1.f / HC));
            float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.f, id = am > 0.f ? 127.f / am : 0.f;
            ((unsigned int *) s_aq)[lane] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                          | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                          | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                          | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
            if ((lane & 7) == 0) s_as[lane >> 3] = qz_q8_scale(d);
            if (lane < HC) {
                s_inv[0][lane] = A.inv[lane];
                if (has_inj && blockIdx.x == 0) A.inj[lane] = A.li[HCR + lane] * (1.f / HC);
            }
        }
        __syncthreads();
        const int sub = lane >> 3, li = lane & 7, k32_u = li >> 1;
        const int gw = wave * nb + blockIdx.x, nw_g = nb * CY_W;
        const uint4 a0 = *(const uint4 *) (s_aq + li * 16), a1 = *(const uint4 *) (s_aq + 128 + li * 16);
        const float sa0 = s_as[k32_u], sa1 = s_as[4 + k32_u];
        const char * uv_base = qz_sptr((const char *) up.v);
        const __half * us_base = qz_sptr(up.s);
        const int64_t uldv = up.ldv;
        const unsigned int uvoff = (unsigned int) (sub * (int) uldv + li * 16);
        const unsigned int usoff = (unsigned int) ((sub * 8 + k32_u) * 2);
        const unsigned int uvlim = (unsigned int) (8 * uldv);
        for (int d0 = gw * 8; d0 < D; d0 += nw_g * 8) {
            const int d = d0 + sub;
            const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
            float gv[HC];
            #pragma unroll
            for (int c0 = 0; c0 < HC; c0 += 2) {
                const int64_t p0 = (int64_t) c0 * D + db, p1 = (int64_t) (c0 + 1) * D + db;
                const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p0 * uldv), (short) 0, uvlim, 0x00027000);
                const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p0 * 8), (short) 0, 128, 0x00027000);
                const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p1 * uldv), (short) 0, uvlim, 0x00027000);
                const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p1 * 8), (short) 0, 128, 0x00027000);
                qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, uvoff, 0, 3));
                const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, uvoff + 128u, 0, 3));
                const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs0, usoff, 0, 3);
                const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs0, usoff + 8u, 0, 3);
                const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, uvoff, 0, 3));
                const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, uvoff + 128u, 0, 3));
                const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs1, usoff, 0, 3);
                const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs1, usoff + 8u, 0, 3);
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
                float g0 = (li & 1) == 0 ? ((float) dt0a * __half2float(__ushort_as_half(sh0a)) * sa0 + (float) dt0b * __half2float(__ushort_as_half(sh0b)) * sa1) : 0.f;
                float g1 = (li & 1) == 0 ? ((float) dt1a * __half2float(__ushort_as_half(sh1a)) * sa0 + (float) dt1b * __half2float(__ushort_as_half(sh1b)) * sa1) : 0.f;
                g0 += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g0), 0x4E, 0xF, 0xF, true)); g0 += __shfl_xor(g0, 4, 8);
                g1 += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g1), 0x4E, 0xF, 0xF, true)); g1 += __shfl_xor(g1, 4, 8);
                gv[c0] = g0; gv[c0 + 1] = g1;
            }
            if (li == 0 && d < D) {
                float acc_m = 0.f;
                #pragma unroll
                for (int c = 0; c < HC; c++) {
                    const int64_t pc = (int64_t) c * D + d;
                    acc_m += (A.R[pc] * s_inv[0][c] * nw[pc]) * qr_sigm(gv[c]);
                }
                A.mixed[d] = acc_m * (1.f / HC);
            }
        }
        bar();
    };
    auto mix3_1 = [&](bool need_smix) {
        const float4 v = ((const float4 *) A.mixed)[tid];
        if (need_smix) ((float4 *) s_mix)[tid] = v;
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float d = am / 127.f, id = am > 0.f ? 127.f / am : 0.f;
        ((unsigned int *) s_aq)[tid] = ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
                                     | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
                                     | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
                                     | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
        if ((tid & 7) == 0) s_as[tid >> 3] = qz_q8_scale(d);
        __syncthreads();
    };

    xs++;
    cy_quant(QR_HQL * HD, s_aq, s_as, [&](int i) { return A.ao[i]; });
#if Q4_TP == 4
    cy_gemv_1k_paired(L.wo, D, s_aq, s_as, [&](int r, float v) { push(r, v); });
#else
    cy_gemv_2k_paired(L.wo, D, s_aq, s_as, [&](int r, float v) { push(r, v); });
#endif
    exch_sum(L.hc_norm[1]);

    // FFN GR + MoE FFN (draft row only)
    mix12_1(L.hc_norm[1], L.hc_di[1], L.hc_up[1], true);
    mix3_1(true);
    xs++;
    {
        constexpr int FL = FFE / Q4_TP, FSL = FFS / Q4_TP, FL_S = FL / 32;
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
        if (blockIdx.x == nb - 1) {
            float s = 0.f;
            for (int i = tid; i < D; i += CY_T) s += L.sgw[i] * s_mix[i];
            s = cy_bsum(s, s_red);
            if (tid == 0) A.sg[0] = qr_sigm(s);
        }
        bar();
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
            if (lane < NE_USED) { s_ids[lane] = idk; s_wts[lane] = pk / sum * A.escale; }
        }
        __syncthreads();
        constexpr int NEG = NE_USED * FL;
        for (int rr = gw; rr < NEG; rr += nw) {
            const int64_t prow = (int64_t) s_ids[rr / FL] * FL + rr % FL;
            float g_v, u_v;
            cy_dot_2k_pair(L.ge, L.ue, prow, s_aq, s_as, lane, g_v, u_v);
            if (lane == 0) { A.g[rr] = g_v; A.u[rr] = u_v; }
        }
        bar();
        auto q4_act = [&](int idx4) {
            const float4 gv = ((const float4 *) A.g)[idx4], uv = ((const float4 *) A.u)[idx4];
            const float x0 = qr_silu(gv.x) * uv.x, x1 = qr_silu(gv.y) * uv.y;
            const float x2 = qr_silu(gv.z) * uv.z, x3 = qr_silu(gv.w) * uv.w;
            float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
            am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.f, id = am > 0.f ? 127.f / am : 0.f;
            ((unsigned int *) s_aq)[idx4] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                          | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                          | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                          | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
            if ((idx4 & 7) == 0) s_as[idx4 >> 3] = qz_q8_scale(d);
        };
        for (int i = tid; i < CY_ACT / 4; i += CY_T) q4_act(i);
        __syncthreads();
        const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
        const float sg0 = A.sg[0];
        const char * dev_base = qz_sptr((const char *) L.de.v);
        const __half * des_base = qz_sptr(L.de.s);
        const int64_t deldv = L.de.ldv;
        const char * dsv_base = qz_sptr((const char *) L.ds.v);
        const __half * dss_base = qz_sptr(L.ds.s);
        const int64_t dsldv = L.ds.ldv;
        const unsigned int voff = (unsigned int) (sub * (int) deldv + li * 16);
        const unsigned int soff = (unsigned int) ((sub * FL_S + k32) * 2);
        const unsigned int vlim = (unsigned int) (8 * deldv);
        const unsigned int slim = (unsigned int) (8 * FL_S * 2);
        for (int d0 = gw * 8; d0 < D; d0 += nw * 8) {
            const int d = d0 + sub;
            const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
            float acc = 0.f;
            #pragma unroll 1
            for (int k = 0; k < NE_USED; k += 2) {
                const int eid0 = __builtin_amdgcn_readfirstlane(s_ids[k]);
                const int eid1 = __builtin_amdgcn_readfirstlane(s_ids[k + 1]);
                const int64_t p0 = (int64_t) eid0 * D + db, p1 = (int64_t) eid1 * D + db;
                const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + p0 * deldv), (short) 0, vlim, 0x00027000);
                const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p0 * FL_S), (short) 0, slim, 0x00027000);
                const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + p1 * deldv), (short) 0, vlim, 0x00027000);
                const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p1 * FL_S), (short) 0, slim, 0x00027000);
                if constexpr (FL == 128) {
                    qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
                    const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 3);
                    const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
                    const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3);
                    asm volatile ("" : "+v"(w0a.x) : "v"(w1a.w), "v"(sh1a));
                    {
                        const uint4 a0 = *(const uint4 *) (s_aq + k * FL + li * 16);
                        const float sa0 = s_as[k * FL_S + k32];
                        int dta = 0;
                        DOT4(dta, w0a.x, a0.x); DOT4(dta, w0a.y, a0.y); DOT4(dta, w0a.z, a0.z); DOT4(dta, w0a.w, a0.w);
                        dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                        float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sh0a)) * sa0) : 0.f;
                        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true)); v += __shfl_xor(v, 4, 8);
                        acc += s_wts[k] * v;
                    }
                    {
                        const uint4 a0 = *(const uint4 *) (s_aq + (k + 1) * FL + li * 16);
                        const float sa0 = s_as[(k + 1) * FL_S + k32];
                        int dta = 0;
                        DOT4(dta, w1a.x, a0.x); DOT4(dta, w1a.y, a0.y); DOT4(dta, w1a.z, a0.z); DOT4(dta, w1a.w, a0.w);
                        dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                        float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sh1a)) * sa0) : 0.f;
                        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true)); v += __shfl_xor(v, 4, 8);
                        acc += s_wts[k + 1] * v;
                    }
                } else {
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
                        const uint4 a0 = *(const uint4 *) (s_aq + k * FL + li * 16), a1 = *(const uint4 *) (s_aq + k * FL + 128 + li * 16);
                        const float sa0 = s_as[k * FL_S + k32], sa1 = s_as[k * FL_S + 4 + k32];
                        int dta = 0, dtb = 0;
                        DOT4(dta, w0a.x, a0.x); DOT4(dta, w0a.y, a0.y); DOT4(dta, w0a.z, a0.z); DOT4(dta, w0a.w, a0.w);
                        DOT4(dtb, w0b.x, a1.x); DOT4(dtb, w0b.y, a1.y); DOT4(dtb, w0b.z, a1.z); DOT4(dtb, w0b.w, a1.w);
                        dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                        dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
                        float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sh0a)) * sa0 + (float) dtb * __half2float(__ushort_as_half(sh0b)) * sa1) : 0.f;
                        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true)); v += __shfl_xor(v, 4, 8);
                        acc += s_wts[k] * v;
                    }
                    {
                        const uint4 a0 = *(const uint4 *) (s_aq + (k + 1) * FL + li * 16), a1 = *(const uint4 *) (s_aq + (k + 1) * FL + 128 + li * 16);
                        const float sa0 = s_as[(k + 1) * FL_S + k32], sa1 = s_as[(k + 1) * FL_S + 4 + k32];
                        int dta = 0, dtb = 0;
                        DOT4(dta, w1a.x, a0.x); DOT4(dta, w1a.y, a0.y); DOT4(dta, w1a.z, a0.z); DOT4(dta, w1a.w, a0.w);
                        DOT4(dtb, w1b.x, a1.x); DOT4(dtb, w1b.y, a1.y); DOT4(dtb, w1b.z, a1.z); DOT4(dtb, w1b.w, a1.w);
                        dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                        dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
                        float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sh1a)) * sa0 + (float) dtb * __half2float(__ushort_as_half(sh1b)) * sa1) : 0.f;
                        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true)); v += __shfl_xor(v, 4, 8);
                        acc += s_wts[k + 1] * v;
                    }
                }
            }
            {
                const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dsv_base + db * dsldv), (short) 0, (unsigned int) (8 * dsldv), 0x00027000);
                const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (dss_base + db * FL_S), (short) 0, slim, 0x00027000);
                if constexpr (FL == 128) {
                    const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                    const unsigned short sha = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
                    const uint4 a0 = *(const uint4 *) (s_aq + NE_USED * FL + li * 16);
                    const float sa0 = s_as[NE_USED * FL_S + k32];
                    int dta = 0;
                    DOT4(dta, w0.x, a0.x); DOT4(dta, w0.y, a0.y); DOT4(dta, w0.z, a0.z); DOT4(dta, w0.w, a0.w);
                    dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                    float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sha)) * sa0) : 0.f;
                    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true)); v += __shfl_xor(v, 4, 8);
                    acc += sg0 * v;
                } else {
                    const qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
                    const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 128u, 0, 3));
                    const unsigned short sha = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 3);
                    const unsigned short shb = __builtin_amdgcn_raw_buffer_load_b16(rs, soff + 8u, 0, 3);
                    const uint4 a0 = *(const uint4 *) (s_aq + NE_USED * FL + li * 16), a1 = *(const uint4 *) (s_aq + NE_USED * FL + 128 + li * 16);
                    const float sa0 = s_as[NE_USED * FL_S + k32], sa1 = s_as[NE_USED * FL_S + 4 + k32];
                    int dta = 0, dtb = 0;
                    DOT4(dta, w0.x, a0.x); DOT4(dta, w0.y, a0.y); DOT4(dta, w0.z, a0.z); DOT4(dta, w0.w, a0.w);
                    DOT4(dtb, w1.x, a1.x); DOT4(dtb, w1.y, a1.y); DOT4(dtb, w1.z, a1.z); DOT4(dtb, w1.w, a1.w);
                    dta += __builtin_amdgcn_update_dpp(0, dta, 0xB1, 0xF, 0xF, true);
                    dtb += __builtin_amdgcn_update_dpp(0, dtb, 0xB1, 0xF, 0xF, true);
                    float v = (li & 1) == 0 ? ((float) dta * __half2float(__ushort_as_half(sha)) * sa0 + (float) dtb * __half2float(__ushort_as_half(shb)) * sa1) : 0.f;
                    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true)); v += __shfl_xor(v, 4, 8);
                    acc += sg0 * v;
                }
            }
            if (li == 0 && d < D) push(d, acc);
        }
    }
    exch_sum(A.head_norm);

    // Head GR + lm_head (draft row only)
    mix12_1(A.head_norm, A.head_down, A.head_up, false);
    mix3_1(false);
    float bv = -INFINITY; int bi = 0x7fffffff;
    cy_vocab_gemv<1>(A.out_w, A.nvl, s_aq, s_as, [&](int, int r, float v) {
        if (!out_drafts) A.logits[r] = v;
        if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
    });
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 64);
        const int oi = __shfl_xor(bi, o, 64);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_bv[CY_W];
    __shared__ int s_bi[CY_W];
    if (lane == 0) { s_bv[wave] = bv; s_bi[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < CY_W; w++)
            if (s_bv[w] > s_bv[0] || (s_bv[w] == s_bv[0] && s_bi[w] < s_bi[0])) {
                s_bv[0] = s_bv[w]; s_bi[0] = s_bi[w];
            }
        A.best_v[1 + blockIdx.x] = s_bv[0];
        A.best_i[1 + blockIdx.x] = s_bi[0];
    }
    bar();
    if (out_drafts) {
        xs++;
        if (blockIdx.x == 0 && tid == 0) {
            float v = A.best_v[1]; int i = A.best_i[1];
            for (int b = 2; b <= nb; ++b)
                if (A.best_v[b] > v || (A.best_v[b] == v && A.best_i[b] < i)) {
                    v = A.best_v[b]; i = A.best_i[b];
                }
            const int gid = i + A.card * A.nvl;
            A.best_v[0] = v; A.best_i[0] = gid;
            // On-device cross-card argmax via 1-hop P2P mailbox so ALL cards get the exact draft token!
            float * px = A.xin_px + (size_t) (xs & 1) * D;
            px[0] = v; px[1] = __int_as_float(gid);
#if Q4_TP == 4
            float * px2 = A.xin_px2 + (size_t) (xs & 1) * D;
            float * px3 = A.xin_px3 + (size_t) (xs & 1) * D;
            px2[0] = v; px2[1] = __int_as_float(gid);
            px3[0] = v; px3[1] = __int_as_float(gid);
#endif
            __threadfence_system();
            __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#if Q4_TP == 4
            __hip_atomic_store(A.xflag_px2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(A.xflag_px3, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
            cy_wait_flag(A, xs);
#if Q4_TP == 4
            cy_wait_flag_at(A, A.xflag_mine2, xs);
            cy_wait_flag_at(A, A.xflag_mine3, xs);
#endif
            __builtin_amdgcn_buffer_wbinvl1();
            const float * pm = A.xin_mine + (size_t) (xs & 1) * D;
            const float pv = __builtin_nontemporal_load(pm);
            const int pi = __float_as_int(__builtin_nontemporal_load(pm + 1));
            float win_v = (pv > v || (pv == v && pi < gid)) ? pv : v;
            int win = (pv > v || (pv == v && pi < gid)) ? pi : gid;
#if Q4_TP == 4
            const float * pm2 = A.xin_mine2 + (size_t) (xs & 1) * D;
            const float pv2 = __builtin_nontemporal_load(pm2);
            const int pi2 = __float_as_int(__builtin_nontemporal_load(pm2 + 1));
            if (pv2 > win_v || (pv2 == win_v && pi2 < win)) { win_v = pv2; win = pi2; }
            const float * pm3 = A.xin_mine3 + (size_t) (xs & 1) * D;
            const float pv3 = __builtin_nontemporal_load(pm3);
            const int pi3 = __float_as_int(__builtin_nontemporal_load(pm3 + 1));
            if (pv3 > win_v || (pv3 == win_v && pi3 < win)) { win_v = pv3; win = pi3; }
#endif
            out_drafts[step] = win;
        }
    } else if (blockIdx.x == 0 && tid == 0) {
        float v = A.best_v[1]; int i = A.best_i[1];
        for (int b = 2; b <= nb; ++b)
            if (A.best_v[b] > v || (A.best_v[b] == v && A.best_i[b] < i)) {
                v = A.best_v[b]; i = A.best_i[b];
            }
        A.best_v[0] = v; A.best_i[0] = i + A.card * A.nvl;
    }
    if (step + 1 < n_draft) {
        // Copy MTP output residual A.R -> Mp[1].R as hidden input for the next chained draft step
        for (int i = cy_gt(); i < HCD; i += nb * CY_T) Mp[1].R[i] = A.R[i];
        bar();
    }
    if (blockIdx.x == 0 && tid == 0) {
        if (batch_out && hp_d && out_drafts && step + 1 == n_draft) {
            batch_out->tok[0] = draft_tok;
            q40_ple_rows(draft_tok, prev1, prev2, *hp_d, batch_out->rows[0].r);
            for (int k = 0; k < n_draft && k < Q4_TMAX - 1; ++k) {
                const int tk = out_drafts[k];
                batch_out->tok[k + 1] = tk;
                const int p1 = (k == 0) ? draft_tok : out_drafts[k - 1];
                const int p2 = (k == 0) ? prev1 : (k == 1 ? draft_tok : out_drafts[k - 2]);
                q40_ple_rows(tk, p1, p2, *hp_d, batch_out->rows[k + 1].r);
            }
        }
        *(volatile unsigned int *) A.xseq = xs;
    }
}

// ---- the yield / clean-end commit: the last round's accepted rows (pos0 - n_rep .. pos0 - 1)
// into the persistent state, exactly the arithmetic the next verify's lazy replay would run
// for them, in the same order (bit-equal by construction: the PLE ring rows are copied from
// ple_pending, the GDN conv window shifted over gdn_rep_y, the GDN state replayed over
// gdn_rep_conv / gdn_rep_ba with cy_gdn_step_t's replay ops). A one-shot launch per card,
// no grid barriers: the window shift and the state replay touch disjoint state.
__global__ void __launch_bounds__(CY_T) q4_commit(const q4c_args * Ap, int pos0, int n_rep) {
    __shared__ __attribute__((aligned(16))) cy_gdn_sm_t<Q4_TMAX> gdn;
    const int tid = threadIdx.x, nb = gridDim.x, wave = tid >> 6, lane = tid & 63;
    // the PLE ring rows (the verify's commit block)
#if Q4_PP == 2
    if (Ap->stage == 0)
#endif
    {
        constexpr int DIL = NGRAM, HIST = 3 * DIL;
        for (int r = 0; r < n_rep; ++r)
            for (int c = cy_gt(); c < HCD; c += nb * CY_T)
                Ap->ple_hist[(size_t) ((pos0 - n_rep + r) % HIST) * HCD + c] =
                        Ap->ple_pending[(size_t) r * HCD + c];
    }
    for (int il = 0; il < NL; ++il) {
        const q4c_layer & L = Ap->L[il];
        if (!L.recr) continue;
        // the conv window over the replay rows (the fused conv1d's replay shift)
        for (int c = cy_gt(); c < QR_CCHL; c += nb * CY_T) {
            float * h = L.gdn_hist;
            float h0 = h[c], h1 = h[QR_CCHL + c], h2 = h[2 * QR_CCHL + c];
            for (int r = 0; r < n_rep; ++r) {
                h0 = h1; h1 = h2; h2 = L.gdn_rep_y[(size_t) r * QR_CCHL + c];
            }
            h[c] = h0; h[QR_CCHL + c] = h1; h[2 * QR_CCHL + c] = h2;
        }
        // the state replay (cy_gdn_step_t's precompute for the replay rows, then its loop)
        if (blockIdx.x >= 2 * QR_HVL) continue;
        const int j = blockIdx.x >> 1, half = blockIdx.x & 1, kh = j % QR_HKL;
        const int col = half * 64 + lane;
        const float eps = Ap->eps;
        float s[16];
        float * st = L.gdn_state + (size_t) j * SS * SS + (size_t) wave * 16 * SS + col;
        #pragma unroll
        for (int i = 0; i < 16; i++) s[i] = __builtin_nontemporal_load(st + i * SS);
        if (wave < n_rep) {
            const float * conv = L.gdn_rep_conv + (size_t) wave * QR_CCHL;
            const float * ba = L.gdn_rep_ba + (size_t) wave * 2 * QR_HVL;
            const float k0 = conv[QR_HKL * SS + kh * SS + lane], k1 = conv[QR_HKL * SS + kh * SS + 64 + lane];
            const float ki = 1.f / sqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + eps);
            gdn.k[wave][lane] = k0 * ki; gdn.k[wave][64 + lane] = k1 * ki;
            if (lane == 0) {
                gdn.beta[wave] = qr_sigm(ba[j]);
                const float a = ba[QR_HVL + j] + L.dt[j];
                const float sp = a > 20.f ? a : log1pf(expf(a));
                gdn.dec[wave] = expf(sp * L.a[j]);
            }
        }
        __syncthreads();
        for (int r = 0; r < n_rep; ++r) {
            const float dec = gdn.dec[r];
            const float * kr = gdn.k[r] + wave * 16;
            float sk = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                s[i] *= dec;
                sk = __builtin_fmaf(s[i], kr[i], sk);
            }
            gdn.part[wave][lane] = sk;
            __syncthreads();
            if (wave == 0) {
                float sks = 0.f;
                #pragma unroll
                for (int w = 0; w < CY_W; w++) sks += gdn.part[w][lane];
                const float v = L.gdn_rep_conv[(size_t) r * QR_CCHL + 2 * QR_HKL * SS + j * SS + col];
                gdn.dl[lane] = (v - sks) * gdn.beta[r];
            }
            __syncthreads();
            const float dl = gdn.dl[lane];
            #pragma unroll
            for (int i = 0; i < 16; i++) s[i] = __builtin_fmaf(kr[i], dl, s[i]);
        }
        #pragma unroll
        for (int i = 0; i < 16; i++) __builtin_nontemporal_store(s[i], st + i * SS);
    }
}

// ---- On-GPU 0-ULP keyed-Gumbel sampler for sampled MTP (matches qz_sampler::sample_row bit-for-bit) ----
struct q4c_samp_cfg {
    float temp;
    float top_p;
    float min_p;
    int top_k;
    int min_keep;
    int n_order;
    uint32_t seed;
    int order[8];
};

__device__ __forceinline__ double q4c_keyed_gumbel(uint32_t seed, int64_t idx, int id) {
    auto mix = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    const uint64_t h = mix(mix(mix((uint64_t) seed) ^ (uint64_t) idx) ^ (uint64_t) (uint32_t) id);
    const double u = ((double) (h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(-log(u));
}

__device__ __forceinline__ bool q4c_tk_gt(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

// 64-element descending bitonic sort within a single wave64 (exact desc tie-break: lower id wins).
__device__ __forceinline__ void q4c_bitonic64_desc(float & v, int & id, int lane) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        const bool desc_dir = (lane & k) == 0;
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor(v, j, 64);
            const int   oi = __shfl_xor(id, j, 64);
            const bool hi_lane = (lane & j) != 0;
            const bool want_hi = (desc_dir != hi_lane);
            const bool o_better = q4c_tk_gt(ov, oi, v, id);
            if (o_better == want_hi) { v = ov; id = oi; }
        }
    }
}

// Merge two 64-element descending sorted lists (in LDS) -> exact top-64 descending in registers.
__device__ __forceinline__ void q4c_merge128_top64(
        const float * a_v, const int * a_i, const float * b_v, const int * b_i,
        float & v, int & id, int lane) {
    const float va = a_v[lane], vb = b_v[63 - lane];
    const int   ia = a_i[lane], ib = b_i[63 - lane];
    if (q4c_tk_gt(va, ia, vb, ib)) { v = va; id = ia; }
    else                           { v = vb; id = ib; }
    q4c_bitonic64_desc(v, id, lane);
}

// 1-block (512t) kernel: reduces QZ_TOPK_NB * QZ_TOPK (1024) candidates -> local top-64,
// P2P-exchanges 64 candidates (512 B) via A.xin_px/xflag_px, merges global top-64,
// runs exact row_chain + parallel wave-0 keyed Gumbel, writes out_drafts[0] (+ batch_out on 2-card!).
__global__ void __launch_bounds__(512) k_q4_mtp_sample_keyed(
        const q4c_args * Ap, const float2 * __restrict__ tk,
        q4c_samp_cfg sp, int64_t key_idx,
        int * out_drafts, q4c_batch * batch_out, const hparams * hp_d,
        int anchor, int prev1, int prev2, int step_idx = 0, int n_draft = 1) {
    static_assert(QZ_TOPK == 64 && QZ_TOPK_NB == 16, "k_q4_mtp_sample_keyed assumes 16x64 topk");
    __shared__ float  s_v[8][64];
    __shared__ int    s_i[8][64];
    __shared__ float  s_p[64];
    __shared__ double s_g[64];
    __shared__ int    s_n;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    // Pass 0: each of 8 waves sorts 2 chunks of 64 (16 chunks total = 1024) and merges 128 -> 64.
    float v0, v1; int i0, i1;
    {
        const float2 e0 = tk[(2 * wave + 0) * 64 + lane];
        const float2 e1 = tk[(2 * wave + 1) * 64 + lane];
        i0 = __float_as_int(e0.y); v0 = (i0 >= 0) ? e0.x : -INFINITY; if (i0 < 0) i0 = 0x7fffffff;
        i1 = __float_as_int(e1.y); v1 = (i1 >= 0) ? e1.x : -INFINITY; if (i1 < 0) i1 = 0x7fffffff;
        q4c_bitonic64_desc(v0, i0, lane);
        q4c_bitonic64_desc(v1, i1, lane);
        // Reverse chunk 1 via shfl_xor(63) -> bitonic half-cleaner -> top 64
        const float v1r = __shfl_xor(v1, 63, 64);
        const int   i1r = __shfl_xor(i1, 63, 64);
        if (q4c_tk_gt(v1r, i1r, v0, i0)) { v0 = v1r; i0 = i1r; }
        q4c_bitonic64_desc(v0, i0, lane);
        s_v[wave][lane] = v0;
        s_i[wave][lane] = i0;
    }
    __syncthreads();

    // Tree merge: 8 -> 4 -> 2 -> 1 (each wave merges 2 sorted 64-elem lists -> top 64)
    if (wave < 4) {
        q4c_merge128_top64(s_v[2 * wave], s_i[2 * wave], s_v[2 * wave + 1], s_i[2 * wave + 1], v0, i0, lane);
    }
    __syncthreads();
    if (wave < 4) { s_v[wave][lane] = v0; s_i[wave][lane] = i0; }
    __syncthreads();
    if (wave < 2) {
        q4c_merge128_top64(s_v[2 * wave], s_i[2 * wave], s_v[2 * wave + 1], s_i[2 * wave + 1], v0, i0, lane);
    }
    __syncthreads();
    if (wave < 2) { s_v[wave][lane] = v0; s_i[wave][lane] = i0; }
    __syncthreads();
    if (wave == 0) {
        q4c_merge128_top64(s_v[0], s_i[0], s_v[1], s_i[1], v0, i0, lane);
        s_v[0][lane] = v0; s_i[0][lane] = i0;

        // Cross-card 1-hop P2P top-64 exchange (512 B) via existing mailbox
        const q4c_args & A = Ap[0];
        const unsigned int xs = *(volatile unsigned int *) A.xseq + 1u;
        float * px = A.xin_px + (size_t) (xs & 1u) * D;
        px[2 * lane + 0] = v0;
        px[2 * lane + 1] = __int_as_float(i0);
#if Q4_TP == 4
        float * px2 = A.xin_px2 + (size_t) (xs & 1u) * D;
        float * px3 = A.xin_px3 + (size_t) (xs & 1u) * D;
        px2[2 * lane + 0] = v0; px2[2 * lane + 1] = __int_as_float(i0);
        px3[2 * lane + 0] = v0; px3[2 * lane + 1] = __int_as_float(i0);
#endif
        __builtin_amdgcn_wave_barrier();
        if (lane == 0) {
            __threadfence_system();
            __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#if Q4_TP == 4
            __hip_atomic_store(A.xflag_px2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(A.xflag_px3, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
            cy_wait_flag(A, xs);
#if Q4_TP == 4
            cy_wait_flag_at(A, A.xflag_mine2, xs);
            cy_wait_flag_at(A, A.xflag_mine3, xs);
#endif
            *(volatile unsigned int *) A.xseq = xs;
        }
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_buffer_wbinvl1();
        const float * pm = A.xin_mine + (size_t) (xs & 1u) * D;
        s_v[1][lane] = __builtin_nontemporal_load(pm + 2 * lane + 0);
        s_i[1][lane] = __float_as_int(__builtin_nontemporal_load(pm + 2 * lane + 1));
        __builtin_amdgcn_wave_barrier();

        // Merge local top-64 + peer top-64 -> exact global sorted top-64
        q4c_merge128_top64(s_v[0], s_i[0], s_v[1], s_i[1], v0, i0, lane);
        s_v[0][lane] = v0; s_i[0][lane] = i0;
        __builtin_amdgcn_wave_barrier();
#if Q4_TP == 4
        const float * pm2 = A.xin_mine2 + (size_t) (xs & 1u) * D;
        const float * pm3 = A.xin_mine3 + (size_t) (xs & 1u) * D;
        s_v[1][lane] = __builtin_nontemporal_load(pm2 + 2 * lane + 0);
        s_i[1][lane] = __float_as_int(__builtin_nontemporal_load(pm2 + 2 * lane + 1));
        s_v[2][lane] = __builtin_nontemporal_load(pm3 + 2 * lane + 0);
        s_i[2][lane] = __float_as_int(__builtin_nontemporal_load(pm3 + 2 * lane + 1));
        __builtin_amdgcn_wave_barrier();
        q4c_merge128_top64(s_v[1], s_i[1], s_v[2], s_i[2], v1, i1, lane);
        s_v[1][lane] = v1; s_i[1][lane] = i1;
        __builtin_amdgcn_wave_barrier();
        q4c_merge128_top64(s_v[0], s_i[0], s_v[1], s_i[1], v0, i0, lane);
        s_v[0][lane] = v0; s_i[0][lane] = i0;
        __builtin_amdgcn_wave_barrier();
#endif

        // Exact qz_sampler::row_chain on thread 0
        if (lane == 0) {
            int n = 64;
            while (n > 0 && s_i[0][n - 1] == 0x7fffffff) --n;
            for (int k = 0; k < sp.n_order && n > 0; ++k) {
                switch (sp.order[k]) {
                    case 2:
                        if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;
                        break;
                    case 3:
                        if (sp.top_p < 1.0f) {
                            const float max_l = s_v[0][0];
                            float sum = 0.0f;
                            for (int i = 0; i < n; ++i) { s_p[i] = expf(s_v[0][i] - max_l); sum += s_p[i]; }
                            float cum = 0.0f;
                            int last = n;
                            for (int i = 0; i < n; ++i) {
                                cum += s_p[i] / sum;
                                if (cum >= sp.top_p && i + 1 >= sp.min_keep) { last = i + 1; break; }
                            }
                            n = last;
                        }
                        break;
                    case 4:
                        if (sp.min_p > 0.0f) {
                            const float min_logit = s_v[0][0] + logf(sp.min_p);
                            int i = 1;
                            for (; i < n; ++i) if (s_v[0][i] < min_logit && i >= sp.min_keep) break;
                            n = i;
                        }
                        break;
                    case 7:
                        if (sp.temp <= 0.0f) n = 1;
                        else for (int i = 0; i < n; ++i) s_v[0][i] /= sp.temp;
                        break;
                    default:
                        break;
                }
            }
            if (n < 1) n = 1;
            s_n = n;
        }
        __builtin_amdgcn_wave_barrier();

        // Parallel wave-0 FP64 keyed Gumbel (all 64 lanes in parallel!)
        const int n = s_n;
        if (n > 1 && lane < n) {
            s_g[lane] = (double) (s_v[0][lane] - s_v[0][0]) + q4c_keyed_gumbel(sp.seed, key_idx, s_i[0][lane]);
        }
        __builtin_amdgcn_wave_barrier();

        if (lane == 0) {
            int best = s_i[0][0];
            if (n > 1) {
                double bv = -INFINITY;
                for (int i = 0; i < n; ++i) {
                    const double gv = s_g[i];
                    if (gv > bv) { bv = gv; best = s_i[0][i]; }
                }
            }
            if (out_drafts) out_drafts[step_idx] = best;
            if (batch_out && hp_d && out_drafts && step_idx + 1 == n_draft) {
                batch_out->tok[0] = anchor;
                q40_ple_rows(anchor, prev1, prev2, *hp_d, batch_out->rows[0].r);
                for (int k = 0; k < n_draft && k < Q4_TMAX - 1; ++k) {
                    const int tk_k = out_drafts[k];
                    batch_out->tok[k + 1] = tk_k;
                    const int p1 = (k == 0) ? anchor : out_drafts[k - 1];
                    const int p2 = (k == 0) ? prev1 : (k == 1 ? anchor : out_drafts[k - 2]);
                    q40_ple_rows(tk_k, p1, p2, *hp_d, batch_out->rows[k + 1].r);
                }
            }
        }
    }
}

// 1-block (512t) kernel: samples ALL T verify rows (T <= 3) on-GPU with 0-ULP keyed Gumbel,
// using ONE 1-hop P2P exchange of T * 512 B across all head cards. Eliminates 32-64 KB D2H
// topk copies and CPU load_topk_pinned / row_chain / sample_row on sampled MTP!
template <int T>
__global__ void __launch_bounds__(512) k_q4_verify_sample_keyed(
        const q4c_args * Ap, const float2 * __restrict__ tk,
        q4c_samp_cfg sp, int64_t key0, int * out_toks) {
    static_assert(T >= 2 && T <= 3, "k_q4_verify_sample_keyed supports T in {2, 3}");
    static_assert(QZ_TOPK == 64 && QZ_TOPK_NB == 16, "k_q4_verify_sample_keyed assumes 16x64 topk");
    __shared__ float  s_v[8][64];
    __shared__ int    s_i[8][64];
    __shared__ float  s_rv[T][64];
    __shared__ int    s_ri[T][64];
    __shared__ float  s_pv[Q4_TP == 4 ? 3 : 1][T][64];
    __shared__ int    s_pi[Q4_TP == 4 ? 3 : 1][T][64];
    __shared__ float  s_p[T][64];
    __shared__ double s_g[T][64];
    __shared__ int    s_n[T];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    // Step 1: reduce each row's 1024 candidates -> local top-64 in s_rv[r], s_ri[r]
    for (int r = 0; r < T; ++r) {
        const float2 * tkr = tk + (size_t) r * QZ_TOPK_NB * QZ_TOPK;
        float v0, v1; int i0, i1;
        {
            const float2 e0 = tkr[(2 * wave + 0) * 64 + lane];
            const float2 e1 = tkr[(2 * wave + 1) * 64 + lane];
            i0 = __float_as_int(e0.y); v0 = (i0 >= 0) ? e0.x : -INFINITY; if (i0 < 0) i0 = 0x7fffffff;
            i1 = __float_as_int(e1.y); v1 = (i1 >= 0) ? e1.x : -INFINITY; if (i1 < 0) i1 = 0x7fffffff;
            q4c_bitonic64_desc(v0, i0, lane);
            q4c_bitonic64_desc(v1, i1, lane);
            const float v1r = __shfl_xor(v1, 63, 64);
            const int   i1r = __shfl_xor(i1, 63, 64);
            if (q4c_tk_gt(v1r, i1r, v0, i0)) { v0 = v1r; i0 = i1r; }
            q4c_bitonic64_desc(v0, i0, lane);
            s_v[wave][lane] = v0; s_i[wave][lane] = i0;
        }
        __syncthreads();
        if (wave < 4) q4c_merge128_top64(s_v[2 * wave], s_i[2 * wave], s_v[2 * wave + 1], s_i[2 * wave + 1], v0, i0, lane);
        __syncthreads();
        if (wave < 4) { s_v[wave][lane] = v0; s_i[wave][lane] = i0; }
        __syncthreads();
        if (wave < 2) q4c_merge128_top64(s_v[2 * wave], s_i[2 * wave], s_v[2 * wave + 1], s_i[2 * wave + 1], v0, i0, lane);
        __syncthreads();
        if (wave < 2) { s_v[wave][lane] = v0; s_i[wave][lane] = i0; }
        __syncthreads();
        if (wave == 0) {
            q4c_merge128_top64(s_v[0], s_i[0], s_v[1], s_i[1], v0, i0, lane);
            s_rv[r][lane] = v0; s_ri[r][lane] = i0;
        }
        __syncthreads();
    }

    // Step 2: ONE 1-hop P2P exchange for all T rows (T * 512 B <= 1536 B < D * 4 = 8192 B)
    const q4c_args & A = Ap[0];
    const unsigned int xs = *(volatile unsigned int *) A.xseq + 1u;
    if (wave < T) {
        const size_t off = (size_t) (xs & 1u) * D + (size_t) wave * 128;
        float * px = A.xin_px + off;
        px[2 * lane + 0] = s_rv[wave][lane];
        px[2 * lane + 1] = __int_as_float(s_ri[wave][lane]);
#if Q4_TP == 4
        float * px2 = A.xin_px2 + off;
        float * px3 = A.xin_px3 + off;
        px2[2 * lane + 0] = s_rv[wave][lane]; px2[2 * lane + 1] = __int_as_float(s_ri[wave][lane]);
        px3[2 * lane + 0] = s_rv[wave][lane]; px3[2 * lane + 1] = __int_as_float(s_ri[wave][lane]);
#endif
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(A.xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#if Q4_TP == 4
        __hip_atomic_store(A.xflag_px2, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(A.xflag_px3, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
        cy_wait_flag(A, xs);
#if Q4_TP == 4
        cy_wait_flag_at(A, A.xflag_mine2, xs);
        cy_wait_flag_at(A, A.xflag_mine3, xs);
#endif
        *(volatile unsigned int *) A.xseq = xs;
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    // Step 3: waves 0..T-1 merge global top-64 + run exact row_chain + FP64 keyed Gumbel in parallel!
    if (wave < T) {
        const int r = wave;
        const size_t off = (size_t) (xs & 1u) * D + (size_t) r * 128;
        const float * pm = A.xin_mine + off;
        s_pv[0][r][lane] = __builtin_nontemporal_load(pm + 2 * lane + 0);
        s_pi[0][r][lane] = __float_as_int(__builtin_nontemporal_load(pm + 2 * lane + 1));
        __builtin_amdgcn_wave_barrier();
        float v0; int i0;
        q4c_merge128_top64(s_rv[r], s_ri[r], s_pv[0][r], s_pi[0][r], v0, i0, lane);
        s_rv[r][lane] = v0; s_ri[r][lane] = i0;
        __builtin_amdgcn_wave_barrier();
#if Q4_TP == 4
        const float * pm2 = A.xin_mine2 + off;
        const float * pm3 = A.xin_mine3 + off;
        s_pv[1][r][lane] = __builtin_nontemporal_load(pm2 + 2 * lane + 0);
        s_pi[1][r][lane] = __float_as_int(__builtin_nontemporal_load(pm2 + 2 * lane + 1));
        s_pv[2][r][lane] = __builtin_nontemporal_load(pm3 + 2 * lane + 0);
        s_pi[2][r][lane] = __float_as_int(__builtin_nontemporal_load(pm3 + 2 * lane + 1));
        __builtin_amdgcn_wave_barrier();
        float v1; int i1;
        q4c_merge128_top64(s_pv[1][r], s_pi[1][r], s_pv[2][r], s_pi[2][r], v1, i1, lane);
        s_pv[1][r][lane] = v1; s_pi[1][r][lane] = i1;
        __builtin_amdgcn_wave_barrier();
        q4c_merge128_top64(s_rv[r], s_ri[r], s_pv[1][r], s_pi[1][r], v0, i0, lane);
        s_rv[r][lane] = v0; s_ri[r][lane] = i0;
        __builtin_amdgcn_wave_barrier();
#endif
        if (lane == 0) {
            int n = 64;
            while (n > 0 && s_ri[r][n - 1] == 0x7fffffff) --n;
            for (int k = 0; k < sp.n_order && n > 0; ++k) {
                switch (sp.order[k]) {
                    case 2:
                        if (sp.top_k > 0 && sp.top_k < n) n = sp.top_k;
                        break;
                    case 3:
                        if (sp.top_p < 1.0f) {
                            const float max_l = s_rv[r][0];
                            float sum = 0.0f;
                            for (int i = 0; i < n; ++i) { s_p[r][i] = expf(s_rv[r][i] - max_l); sum += s_p[r][i]; }
                            float cum = 0.0f;
                            int last = n;
                            for (int i = 0; i < n; ++i) {
                                cum += s_p[r][i] / sum;
                                if (cum >= sp.top_p && i + 1 >= sp.min_keep) { last = i + 1; break; }
                            }
                            n = last;
                        }
                        break;
                    case 4:
                        if (sp.min_p > 0.0f) {
                            const float min_logit = s_rv[r][0] + logf(sp.min_p);
                            int i = 1;
                            for (; i < n; ++i) if (s_rv[r][i] < min_logit && i >= sp.min_keep) break;
                            n = i;
                        }
                        break;
                    case 7:
                        if (sp.temp <= 0.0f) n = 1;
                        else for (int i = 0; i < n; ++i) s_rv[r][i] /= sp.temp;
                        break;
                    default:
                        break;
                }
            }
            if (n < 1) n = 1;
            s_n[r] = n;
        }
        __builtin_amdgcn_wave_barrier();
        const int n = s_n[r];
        if (n > 1 && lane < n) {
            s_g[r][lane] = (double) (s_rv[r][lane] - s_rv[r][0]) + q4c_keyed_gumbel(sp.seed, key0 + r, s_ri[r][lane]);
        }
        __builtin_amdgcn_wave_barrier();
        if (lane == 0) {
            int best = s_ri[r][0];
            if (n > 1) {
                double bv = -INFINITY;
                for (int i = 0; i < n; ++i) {
                    const double gv = s_g[r][i];
                    if (gv > bv) { bv = gv; best = s_ri[r][i]; }
                }
            }
            out_toks[r] = best;
        }
    }
}
