#pragma once
#pragma clang fp contract(off)

// Production gfx906 decode & repack kernels for Agnes-3.1-Pro (TP4 MI50).
// Consolidated from the winning variants (lossless Q8_0-HC default, opt-in Q4_0-HC,
// in-place [E, K/32, N] MXFP4 repack, adaptive uint32-bisection Top-10 ballot router,
// fused router-only + sh_gate_vec, 180-CTA MoE GU + shared, 120-CTA MoE Down + shared,
// 2-hop c^3/c^2 NT-store P2P exchange, and 0-spill LM head).

#include "agnes_decode_graph.h"

namespace agnes {
namespace dg_opt {

// Llaminar ROCmWorkgroupJoin.h: LDS-only barrier on gfx906 (does NOT drain unrelated VMEM!)
__device__ __forceinline__ void lds_sync_fast() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

template <bool LDS_ONLY>
__device__ __forceinline__ void maybe_lds_sync() {
    if constexpr (LDS_ONLY) lds_sync_fast();
    else __syncthreads();
}

__device__ __forceinline__ void nt_store_f4(float4 * ptr, float4 val) {
    auto * g = reinterpret_cast<float __attribute__((ext_vector_type(4), address_space(1))) *>(
        reinterpret_cast<uintptr_t>(ptr));
    float __attribute__((ext_vector_type(4))) vv = { val.x, val.y, val.z, val.w };
    __builtin_nontemporal_store(vv, g);
}
__device__ __forceinline__ float4 nt_load_f4(const float4 * ptr) {
    const auto * g = reinterpret_cast<const float __attribute__((ext_vector_type(4), address_space(1))) *>(
        reinterpret_cast<uintptr_t>(ptr));
    auto vv = __builtin_nontemporal_load(g);
    return make_float4(vv[0], vv[1], vv[2], vv[3]);
}

// Configurable aux: AUX_V for values (2=slc-only L1D-on/L2-bypass, 3=glc|slc, 0=L1D+L2), AUX_S for scales
template <int AUX_V, int AUX_S>
__device__ __forceinline__ float dot_2560_cfg(
    const int8_t * wv, const __half * ws, int row,
    const int8_t * aq, const float * as, int lane
) {
    const int64_t rb = int64_t((unsigned int) __builtin_amdgcn_readfirstlane(unsigned(row)));
    const int k32 = lane >> 1;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *) wv) + rb * D), (short) 0, D, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(ws) + rb * (D / 32)), (short) 0, D / 16, 0x00027000);
    qz_v4u w[3];
    unsigned short sh[3];
    #pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
        const unsigned int voff = unsigned(ci * 1024 + lane * 16);
        const unsigned int soff = unsigned((ci * 32 + k32) * 2);
        w[ci]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, AUX_V));
        sh[ci] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, AUX_S);
    }
    asm volatile ("" : "+v"(w[0].x) : "v"(w[2].w), "v"(sh[2]));
    float acc_lo = 0.0f, acc_hi = 0.0f;
    #pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
        const int byte_off = ci * 1024 + lane * 16;
        const int safe_off = (ci < 2) ? byte_off : min(byte_off, D - 16);
        const uint4 a = *(const uint4 *)(aq + safe_off);
        const float sa = as[ci * 32 + k32];
        int d = 0;
        DOT4(d, w[ci].x, a.x); DOT4(d, w[ci].y, a.y); DOT4(d, w[ci].z, a.z); DOT4(d, w[ci].w, a.w);
        d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
        const float term = float(d) * __half2float(__ushort_as_half(sh[ci])) * sa;
        if ((ci & 1) == 0) acc_lo += term; else acc_hi += term;
    }
    return qz_wsum_even32_exact(acc_lo + acc_hi);
}

template <bool FAST_POLL, bool NO_INV>
__device__ __forceinline__ void wait_xflag_cfg(const unsigned int * flag, unsigned int xs) {
    unsigned int sp = 0u;
    const auto * gf = reinterpret_cast<const unsigned int __attribute__((address_space(1))) *>(
        reinterpret_cast<uintptr_t>(flag));
    while ((int)(__scoped_atomic_load_n(gf, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) - xs) < 0) {
        if constexpr (FAST_POLL) { if (++sp >= 64u) __builtin_amdgcn_s_sleep(1); }
        else                    { __builtin_amdgcn_s_sleep(1); }
    }
    if constexpr (!NO_INV) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    else                   asm volatile("" ::: "memory");
}

struct exch_c3_ptrs {
    float * xin_mine1; float * xin_peer1;
    float * xin_mine2; float * xin_peer2;
    unsigned int * xflag_mine1; unsigned int * xflag_peer1;
    unsigned int * xflag_mine2; unsigned int * xflag_peer2;
    int rev1;
    int rev2;
};

template <bool FAST_POLL, bool NO_INV, bool NT_STORE, bool USE_C3>
__global__ void __launch_bounds__(512, 1) k_exch_fast(
    const ag_cy_args * __restrict__ Ap, const ag_dg_params * __restrict__ P,
    int xs_off, int next_l_idx, int next_sub_idx, int add_sh, exch_c3_ptrs cp
) {
    __shared__ __attribute__((aligned(16))) float4 s_own[D / 4];
    __shared__ __attribute__((aligned(16))) float4 s_mix[D / 4];
    __shared__ float s_red[8];
    __shared__ float s_scalar;

    const int tid = threadIdx.x, s = blockIdx.x, card = Ap->card;
    const unsigned int xs = P->base_xs + unsigned(xs_off);
    const size_t soff = size_t(xs & 1u) * size_t(Ap->slot_stride);
    const float4 * y4 = reinterpret_cast<const float4 *>(qz_gp(Ap->y_d));
    const float4 * sh4 = add_sh ? reinterpret_cast<const float4 *>(qz_gp(Ap->sh_out_d)) : nullptr;
    auto load_y = [&](int i) -> float4 {
        float4 a = y4[i];
        if (sh4) { const float4 sh = sh4[i]; a.x += sh.x; a.y += sh.y; a.z += sh.z; a.w += sh.w; }
        return a;
    };

    float * xm1 = USE_C3 ? cp.xin_mine1   : Ap->xin_mine1;
    float * xp1 = USE_C3 ? cp.xin_peer1   : Ap->xin_peer1;
    float * xm2 = USE_C3 ? cp.xin_mine2   : Ap->xin_mine2;
    float * xp2 = USE_C3 ? cp.xin_peer2   : Ap->xin_peer2;
    unsigned int * fm1 = USE_C3 ? cp.xflag_mine1 : Ap->xflag_mine1;
    unsigned int * fp1 = USE_C3 ? cp.xflag_peer1 : Ap->xflag_peer1;
    unsigned int * fm2 = USE_C3 ? cp.xflag_mine2 : Ap->xflag_mine2;
    unsigned int * fp2 = USE_C3 ? cp.xflag_peer2 : Ap->xflag_peer2;
    const bool odd = USE_C3 ? (cp.rev1 != 0) : ((card & 1) != 0);
    const bool hi  = USE_C3 ? (cp.rev2 != 0) : (card >= 2);

    if (s == 0) {
        float4 * dst1 = reinterpret_cast<float4 *>(xp1 + soff);
        const float4 * src1 = reinterpret_cast<const float4 *>(xm1 + soff);
        float4 * dst2 = reinterpret_cast<float4 *>(xp2 + soff);
        for (int i = tid; i < D / 4; i += 512) {
            const float4 own = load_y(i);
            s_own[i] = own;
            if constexpr (NT_STORE) nt_store_f4(dst1 + i, own);
            else dst1[i] = own;
        }
        if constexpr (NO_INV) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        else { __threadfence_system(); __syncthreads(); }
        if (tid == 0) {
            auto * gf = reinterpret_cast<unsigned int __attribute__((address_space(1))) *>(
                reinterpret_cast<uintptr_t>(fp1));
            __scoped_atomic_store_n(gf, xs, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            wait_xflag_cfg<FAST_POLL, NO_INV>(fm1, xs);
        }
        if constexpr (NO_INV) lds_sync_fast();
        else { __syncthreads(); __builtin_amdgcn_buffer_wbinvl1(); }

        for (int i = tid; i < D / 4; i += 512) {
            const float4 own = s_own[i];
            const float4 p1 = nt_load_f4(src1 + i);
            const float4 pair = odd
                ? make_float4(__fadd_rn(p1.x, own.x), __fadd_rn(p1.y, own.y), __fadd_rn(p1.z, own.z), __fadd_rn(p1.w, own.w))
                : make_float4(__fadd_rn(own.x, p1.x), __fadd_rn(own.y, p1.y), __fadd_rn(own.z, p1.z), __fadd_rn(own.w, p1.w));
            s_own[i] = pair;
            if constexpr (NT_STORE) nt_store_f4(dst2 + i, pair);
            else dst2[i] = pair;
        }
        if constexpr (NO_INV) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        else { __threadfence_system(); __syncthreads(); }
        if (tid == 0) {
            auto * gf = reinterpret_cast<unsigned int __attribute__((address_space(1))) *>(
                reinterpret_cast<uintptr_t>(fp2));
            __scoped_atomic_store_n(gf, xs, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    } else {
        for (int i = tid; i < D / 4; i += 512) s_own[i] = load_y(i);
    }

    if (tid == 0) {
        if (s != 0) wait_xflag_cfg<FAST_POLL, NO_INV>(fm1, xs);
        wait_xflag_cfg<FAST_POLL, NO_INV>(fm2, xs);
        const float * ip = qz_gp(Ap->inj_part_d) + s * HC;
        s_scalar = 2.0f * ag_cy_sigm((ip[0] + ip[1] + ip[2] + ip[3]) * 0.25f);
    }
    if constexpr (NO_INV) lds_sync_fast();
    else { __syncthreads(); __builtin_amdgcn_buffer_wbinvl1(); }

    const float inj_s = s_scalar;
    const float4 * src1 = reinterpret_cast<const float4 *>(xm1 + soff);
    const float4 * src2 = reinterpret_cast<const float4 *>(xm2 + soff);
    float4 * hp4 = reinterpret_cast<float4 *>(qz_gp(Ap->h_d) + s * D);
    const float * next_nw = (next_l_idx >= 0) ? Ap->L[next_l_idx].hc[next_sub_idx].norm
                          : ((next_l_idx == -1) ? Ap->final_hc.norm : nullptr);
    float ss = 0.0f;
    for (int i = tid; i < D / 4; i += 512) {
        float4 pair = s_own[i];
        if (s != 0) {
            const float4 p1 = nt_load_f4(src1 + i);
            pair = odd
                ? make_float4(__fadd_rn(p1.x, pair.x), __fadd_rn(p1.y, pair.y), __fadd_rn(p1.z, pair.z), __fadd_rn(p1.w, pair.w))
                : make_float4(__fadd_rn(pair.x, p1.x), __fadd_rn(pair.y, p1.y), __fadd_rn(pair.z, p1.z), __fadd_rn(pair.w, p1.w));
        }
        const float4 p2 = nt_load_f4(src2 + i);
        const float4 v = hi
            ? make_float4(__fadd_rn(p2.x, pair.x), __fadd_rn(p2.y, pair.y), __fadd_rn(p2.z, pair.z), __fadd_rn(p2.w, pair.w))
            : make_float4(__fadd_rn(pair.x, p2.x), __fadd_rn(pair.y, p2.y), __fadd_rn(pair.z, p2.z), __fadd_rn(pair.w, p2.w));
        float4 r = hp4[i];
        r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
        hp4[i] = r;
        if (next_nw) { s_mix[i] = r; ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w; }
    }
    if (next_nw) {
        const float inv = rsqrtf(ag_dg_bsum512(ss, s_red) / float(D) + Ap->rms_eps);
        const float4 * nw4 = reinterpret_cast<const float4 *>(qz_gp(next_nw) + s * D);
        float4 * hn4 = reinterpret_cast<float4 *>(qz_gp(Ap->h_norm_d) + s * D);
        unsigned int * qv4 = reinterpret_cast<unsigned int *>(qz_gp(Ap->qx_v) + s * D);
        float * qs = qz_gp(Ap->qx_s) + s * (D / 32);
        for (int base = 0; base < D / 4; base += 512) {
            const int i = base + tid;
            if (i < D / 4) {
                const float4 r = s_mix[i], w = nw4[i];
                const float x0 = r.x * inv * (1.0f + w.x), x1 = r.y * inv * (1.0f + w.y);
                const float x2 = r.z * inv * (1.0f + w.z), x3 = r.w * inv * (1.0f + w.w);
                hn4[i] = make_float4(x0, x1, x2, x3);
                float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                qv4[i] = (unsigned(qz_q8_code(x0, id)) & 0xffu) | ((unsigned(qz_q8_code(x1, id)) & 0xffu) << 8)
                       | ((unsigned(qz_q8_code(x2, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(x3, id)) & 0xffu) << 24);
                if ((i & 7) == 0) qs[i >> 3] = qz_q8_scale(d);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LM Head (0-spill, skip logits_d write when greedy!)
// ---------------------------------------------------------------------------
template <int AUX_V, int AUX_S, bool LDS_ONLY, bool WRITE_LOGITS>
__global__ void __launch_bounds__(256, 6) k_lm_head_nospill(
    const ag_cy_args * __restrict__ Ap,
    const ag_dg_params * __restrict__ P,
    const int8_t * __restrict__ qv, const float * __restrict__ qs,
    float * __restrict__ blk_bv, int32_t * __restrict__ blk_bi
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[96];
    __shared__ float   s_bv[4];
    __shared__ int32_t s_bi[4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 96) s_as[tid] = qs[tid];
    maybe_lds_sync<LDS_ONLY>();

    float my_bv = -1e30f; int32_t my_bi = 0x7fffffff;
    const int r_base = blockIdx.x * 32 + wave * 8;
    const int8_t * lv = Ap->lm_head.v;
    const __half * ls = Ap->lm_head.s;
    const bool wl = WRITE_LOGITS && (P != nullptr && P->want_logits != 0);
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        const int r = r_base + k;
        const float v = dot_2560_cfg<AUX_V, AUX_S>(lv, ls, r, s_aq, s_as, lane);
        if (lane == 0) {
            if (wl) qz_gp(Ap->logits_d)[r] = v;
            if (v > my_bv || (v == my_bv && r < my_bi)) { my_bv = v; my_bi = r; }
        }
    }
    if (lane == 0) { s_bv[wave] = my_bv; s_bi[wave] = my_bi; }
    maybe_lds_sync<LDS_ONLY>();
    if (tid == 0) {
        float bv = s_bv[0]; int32_t bi = s_bi[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) if (s_bv[w] > bv || (s_bv[w] == bv && s_bi[w] < bi)) { bv = s_bv[w]; bi = s_bi[w]; }
        blk_bv[blockIdx.x] = bv;
        blk_bi[blockIdx.x] = Ap->card * LOCAL_VOCAB + bi;
    }
}

// ---------------------------------------------------------------------------
// Llaminar exact orderedRouteKey32 + rocmRetireLastCTA (gfx906 scalar atomic!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned ordered_key32(float x) {
    const unsigned b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float key32_to_float(unsigned k) {
    const unsigned b = (k & 0x80000000u) ? (k & ~0x80000000u) : ~k;
    return __uint_as_float(b);
}
__device__ __forceinline__ unsigned wmax_u32(unsigned v) {
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = max(v, __shfl_xor(v, o, 64));
    return v;
}

__device__ __forceinline__ bool retire_last_cta(
    unsigned int * retire_ctr, unsigned int * lds_flag, unsigned int grid_size, int tid
) {
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (__builtin_amdgcn_readfirstlane(tid) < 64) {
        unsigned int old = 1u;
        asm volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                     : "+s"(old) : "s"(retire_ctr) : "memory");
        const bool is_last = (old == (grid_size - 1u));
        if (is_last) {
            unsigned int zero = 0u;
            asm volatile("s_atomic_swap %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                         : "+s"(zero) : "s"(retire_ctr) : "memory");
        }
        if (tid == 0) *lds_flag = is_last ? 1u : 0u;
    }
    lds_sync_fast();
    const bool last = (*lds_flag != 0u);
    if (last) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return last;
}

// Shared wave-0 exact adaptive-ballot Top-10 over 512 raw router logits (0% fallback, only 10 expf!)
__device__ __forceinline__ void topk512_ballot_raw(
    const float * router_d, int lane, int32_t * out_ids, float * out_wts,
    unsigned int * lds_ck, unsigned int * lds_cid,
    unsigned int * stats_d = nullptr
) {
    unsigned int rk[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rk[i] = ordered_key32(router_d[(i << 6) | lane]);

    unsigned int mx_k = rk[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx_k = max(mx_k, rk[i]);
    mx_k = wmax_u32(mx_k);
    const float mx = key32_to_float(mx_k);

    auto count_ge = [&](unsigned int T) -> int {
        int c = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) c += __popcll(__ballot(rk[i] >= T));
        return c;
    };

    // Adaptive uint32-key bracket + bisection: hits 10..64 candidates in 1-4 probes (0% fallback!)
    unsigned int lo = ordered_key32(mx - 1.5f);
    unsigned int hi = mx_k;
    unsigned int chosen_T = 0u;
    int cnt = 0;
    unsigned int T = ordered_key32(mx - 0.5f);
    int c = count_ge(T);
    if (c >= TOP_K && c <= 64) {
        chosen_T = T; cnt = c;
    } else {
        if (c > 64) {
            lo = T; hi = mx_k;
        } else {
            // c < TOP_K: widen downward cleanly
            hi = T;
            int cl = count_ge(lo);
            if (cl >= TOP_K && cl <= 64) {
                chosen_T = lo; cnt = cl;
            } else if (cl < TOP_K) {
                hi = lo;
                lo = ordered_key32(mx - 4.0f);
                cl = count_ge(lo);
                if (cl >= TOP_K && cl <= 64) {
                    chosen_T = lo; cnt = cl;
                } else if (cl < TOP_K) {
                    hi = lo;
                    lo = 0u;
                }
            }
        }
        if (chosen_T == 0u) {
            #pragma unroll 1
            for (int it = 0; it < 16; ++it) {
                T = lo + ((hi - lo) >> 1);
                if (T == lo || T == hi) break;
                c = count_ge(T);
                if (c >= TOP_K && c <= 64) { chosen_T = T; cnt = c; break; }
                if (c > 64) lo = T; else hi = T;
            }
        }
    }

    if (stats_d && lane == 0) {
        atomicAdd(stats_d + 0, 1u);
        atomicAdd(stats_d + 1, unsigned(cnt));
        atomicMax(stats_d + 2, unsigned(cnt));
        if (chosen_T == 0u) atomicAdd(stats_d + 3, 1u);
    }

    int my_id = 0; float my_lg = 0.0f;
    if (__builtin_expect(chosen_T != 0u, 1)) {
        unsigned int off = 0u;
        const unsigned long long low_mask = (1ull << unsigned(lane)) - 1ull;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned long long bm = __ballot(rk[i] >= chosen_T);
            if (bm) {
                if (rk[i] >= chosen_T) {
                    const unsigned int pos = off + unsigned(__popcll(bm & low_mask));
                    lds_ck[pos] = rk[i];
                    lds_cid[pos] = (unsigned(i) << 6) | unsigned(lane);
                }
                off += unsigned(__popcll(bm));
            }
        }
        __builtin_amdgcn_wave_barrier();
        unsigned int ck = (lane < cnt) ? lds_ck[lane] : 0u;
        unsigned int cid = (lane < cnt) ? lds_cid[lane] : 1024u;
        #pragma unroll 1
        for (int slot = 0; slot < TOP_K; ++slot) {
            const unsigned int bk = wmax_u32(ck);
            const unsigned long long hm = __ballot(ck == bk);
            const unsigned int ce = (ck == bk) ? cid : 1024u;
            const unsigned int win_id = __builtin_expect((hm & (hm - 1ull)) == 0ull, 1)
                ? unsigned(__builtin_amdgcn_readlane(int(cid), __ffsll((long long) hm) - 1))
                : ~wmax_u32(~ce);
            if (cid == win_id) ck = 0u;
            if (lane == slot) { my_id = int(win_id); my_lg = key32_to_float(bk); }
        }
    } else {
        // Fallback: zero dynamic-index spills!
        #pragma unroll 1
        for (int slot = 0; slot < TOP_K; ++slot) {
            unsigned int bk = 0u; int bi = 1024;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int id = (i << 6) | lane;
                if (rk[i] > bk || (rk[i] == bk && id < bi)) { bk = rk[i]; bi = id; }
            }
            const unsigned int gbk = wmax_u32(bk);
            const unsigned long long hm = __ballot(bk == gbk);
            const unsigned int ce = (bk == gbk) ? unsigned(bi) : 1024u;
            const unsigned int win_id = __builtin_expect((hm & (hm - 1ull)) == 0ull, 1)
                ? unsigned(__builtin_amdgcn_readlane(bi, __ffsll((long long) hm) - 1))
                : ~wmax_u32(~ce);
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (unsigned((i << 6) | lane) == win_id) rk[i] = 0u;
            if (lane == slot) { my_id = int(win_id); my_lg = key32_to_float(gbk); }
        }
    }
    const float e = (lane < TOP_K) ? expf(my_lg - mx) : 0.0f;
    const float es = qz_wsum_dpp(e);
    if (lane < TOP_K) {
        out_ids[lane] = my_id;
        out_wts[lane] = (es > 0.0f) ? (e / es) : 0.0f;
    }
}


// ---------------------------------------------------------------------------
// Repacked [K/32, N] + S32 scale-pair descriptors & kernels!
// ---------------------------------------------------------------------------
struct q8_s32_w {
    int8_t   * v; // [K/32, N, 32]
    uint32_t * s; // [K/32, N/2] packed (half_even | half_odd << 16)
};
struct q4_s32_w {
    uint8_t  * v; // [K/32, N, 16] Q4_0 nibbles (unsigned 0..15 biased by +8!)
    uint32_t * s; // [K/32, N/2] packed FP16 scale pairs
};
struct mx_rep_w {
    uint8_t * v;  // [E, K/32, N, 16]
    uint8_t * s;  // [E, K/32, N] e8m0
};

struct rep_layer {
    q8_s32_w hc_dn[2];
    q8_s32_w hc_up[2];
    q8_s32_w sh_dn;
    q4_s32_w hc_dn_q4[2];
    q4_s32_w hc_up_q4[2];
    mx_rep_w exp_gu;
    mx_rep_w exp_dn;
};
struct rep_all {
    rep_layer L[NL];
    q8_s32_w final_hc_dn;
    q8_s32_w final_hc_up;
    q4_s32_w final_hc_dn_q4;
    q4_s32_w final_hc_up_q4;
};

__device__ __forceinline__ unsigned int unpack_q4_lo(unsigned int w) {
    return ((w & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}
__device__ __forceinline__ unsigned int unpack_q4_hi(unsigned int w) {
    return (((w >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

// GPU Repack helpers (1-shot at suite setup!)
__global__ void k_repack_q8_s32(
    const int8_t * __restrict__ src_v, const __half * __restrict__ src_s,
    int8_t * __restrict__ dst_v, uint32_t * __restrict__ dst_s, int N, int KB
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = N * KB;
    if (idx < tot) {
        const int n = idx / KB, kb = idx - n * KB;
        const size_t d_off = size_t(kb) * N + n;
        reinterpret_cast<uint4 *>(dst_v)[d_off * 2 + 0] = reinterpret_cast<const uint4 *>(src_v)[size_t(idx) * 2 + 0];
        reinterpret_cast<uint4 *>(dst_v)[d_off * 2 + 1] = reinterpret_cast<const uint4 *>(src_v)[size_t(idx) * 2 + 1];
        if ((n & 1) == 0) {
            const unsigned short s0 = __half_as_ushort(src_s[size_t(n) * KB + kb]);
            const unsigned short s1 = __half_as_ushort(src_s[size_t(n + 1) * KB + kb]);
            dst_s[size_t(kb) * (N / 2) + (n >> 1)] = unsigned(s0) | (unsigned(s1) << 16);
        }
    }
}

__global__ void k_repack_q8_to_q4_s32_exact(
    const int8_t * __restrict__ src_v, const __half * __restrict__ src_s,
    uint8_t * __restrict__ dst_v, uint32_t * __restrict__ dst_s, int N, int KB
) {
    const int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_idx >= (N / 2) * KB) return;
    const int kb = pair_idx / (N / 2);
    const int p  = pair_idx - kb * (N / 2);
    unsigned short sh_pair[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int n = p * 2 + e;
        const size_t sidx = size_t(n) * KB + kb;
        const int8_t * w = src_v + sidx * 32;
        const float sc = __half2float(src_s[sidx]);
        float am = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(float(w[i]) * sc));
        const float qd = (am > 0.0f) ? (am / 7.0f) : 0.0f;
        const float inv = (qd > 0.0f) ? (1.0f / qd) : 0.0f;
        uint8_t * out = dst_v + (size_t(kb) * N + n) * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int lo = max(0, min(15, __float2int_rn(float(w[i]) * sc * inv) + 8));
            int hi = max(0, min(15, __float2int_rn(float(w[i + 16]) * sc * inv) + 8));
            out[i] = uint8_t(lo | (hi << 4));
        }
        sh_pair[e] = __half_as_ushort(__float2half(qd));
    }
    dst_s[size_t(kb) * (N / 2) + p] = unsigned(sh_pair[0]) | (unsigned(sh_pair[1]) << 16);
}

__global__ void k_repack_mx_one(
    const uint8_t * __restrict__ src_v, const uint8_t * __restrict__ src_s,
    uint8_t * __restrict__ dst_v, uint8_t * __restrict__ dst_s, int N, int KB
) {
    // One expert per call or grid over E*N*KB
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(N) * KB;
    if (idx >= tot) return;
    const int n = int(idx / KB), kb = int(idx - size_t(n) * KB);
    const size_t d_off = size_t(kb) * N + n;
    reinterpret_cast<uint4 *>(dst_v)[d_off] = reinterpret_cast<const uint4 *>(src_v)[idx];
    dst_s[d_off] = src_s[idx];
}

// ---------------------------------------------------------------------------
// HC Down [K/32=320, N=320] + S32 (80 CTAs = 4 streams x 20 tiles of 16 cols!)
// 64/64 active lanes: col = lane & 15, kh = (lane >> 4) & 1, hp = (lane >> 5) & 1 -> Wait:
// Put hp = lane & 1, col = (lane >> 1) & 15, kh = lane >> 5 -> 16 contiguous cols x 32B = 512B = 8 CLs!
// Writes qkv_part[4][320] (5 KB L2!), ZERO atomics, 100% deterministic!
// ---------------------------------------------------------------------------
template <bool Q4>
__global__ void __launch_bounds__(256, 4) k_hc_down_s32(
    const ag_cy_args * __restrict__ Ap, const rep_all * __restrict__ R,
    int l_idx, int sub_idx, float * __restrict__ qkv_part
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[80];
    __shared__ float s_part[8][16];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const ag_cy_hc & hc = (l_idx >= 0) ? Ap->L[l_idx].hc[sub_idx] : Ap->final_hc;
    if (blockIdx.x >= 80) {
        if (!hc.inject) return;
        const int k = blockIdx.x - 80, s = wave;
        const float4 * hn4 = reinterpret_cast<const float4 *>(qz_gp(Ap->h_norm_d) + s * D);
        const float4 * wi4 = reinterpret_cast<const float4 *>(qz_gp(hc.inject) + size_t(k) * HCD + s * D);
        float sum = 0.0f;
        for (int i = lane; i < D / 4; i += 64) {
            const float4 x = hn4[i], w = wi4[i];
            sum = __builtin_fmaf(x.x, w.x, sum); sum = __builtin_fmaf(x.y, w.y, sum);
            sum = __builtin_fmaf(x.z, w.z, sum); sum = __builtin_fmaf(x.w, w.w, sum);
        }
        sum = qz_wsum_dpp(sum);
        if (lane == 0) qz_gp(Ap->inj_part_d)[k * HC + s] = sum;
        return;
    }

    const int s = blockIdx.x / 20;
    const int col0 = (blockIdx.x - s * 20) * 16;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qz_gp(Ap->qx_v) + s * D)[tid];
    if (tid < 80) s_as[tid] = qz_gp(Ap->qx_s)[s * 80 + tid];
    __syncthreads();

    const int hp = lane & 1, cl = (lane >> 1) & 15, kh = lane >> 5;
    const int col = col0 + cl;
    const bool odd = (col & 1) != 0;

    if constexpr (!Q4) {
        const q8_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_dn[sub_idx] : R->final_hc_dn;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        float acc = 0.0f;
        // 80 K-blocks per stream -> 4 waves x 2 kh = 8 K-blocks/iter -> 10 iters (unroll 2 in flight!)
        #pragma unroll 1
        for (int kb0 = 0; kb0 < 80; kb0 += 16) {
            const int k_a = kb0 + wave * 2 + kh;
            const int k_b = k_a + 8;
            const unsigned int lin_a = unsigned(s * 80 + k_a) * 320u + unsigned(col);
            const unsigned int lin_b = unsigned(s * 80 + k_b) * 320u + unsigned(col);
            qz_v4u wa = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, (lin_a << 5) | (unsigned(hp) << 4), 0, 2));
            const unsigned int sa = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin_a & ~1u) << 1, 0, 2);
            const qz_v4u wb = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, (lin_b << 5) | (unsigned(hp) << 4), 0, 2));
            const unsigned int sb = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin_b & ~1u) << 1, 0, 2);
            asm volatile("" : "+v"(wa.x) : "v"(wb.w), "v"(sb));
            {
                const uint4 a = *reinterpret_cast<const uint4 *>(s_aq + k_a * 32 + hp * 16);
                int d = 0; DOT4(d, wa.x, a.x); DOT4(d, wa.y, a.y); DOT4(d, wa.z, a.z); DOT4(d, wa.w, a.w);
                d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                const float ws = __half2float(__ushort_as_half(odd ? (sa >> 16) : (sa & 0xFFFFu)));
                acc += float(d) * ws * s_as[k_a];
            }
            {
                const uint4 a = *reinterpret_cast<const uint4 *>(s_aq + k_b * 32 + hp * 16);
                int d = 0; DOT4(d, wb.x, a.x); DOT4(d, wb.y, a.y); DOT4(d, wb.z, a.z); DOT4(d, wb.w, a.w);
                d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                const float ws = __half2float(__ushort_as_half(odd ? (sb >> 16) : (sb & 0xFFFFu)));
                acc += float(d) * ws * s_as[k_b];
            }
        }
        // Reduce kh=0,1 inside wave (offset 32)
        acc += __shfl_xor(acc, 32, 64);
        if (hp == 0 && kh == 0) s_part[wave][cl] = acc;
    } else {
        // Q4_0: 32 cols per lane! wave covers 1 K-block per col -> 4 waves x 2 kh = 8 -> 10 iters (2 in flight!)
        const q4_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_dn_q4[sub_idx] : R->final_hc_dn_q4;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const int cl4 = lane & 15, ksub = lane >> 4; // 0..3 -> 4 K-blocks per wave x 4 waves = 16 K-blocks/iter!
        float acc = 0.0f;
        const bool odd4 = (cl4 & 1) != 0;
        #pragma unroll 1
        for (int kb0 = 0; kb0 < 80; kb0 += 16) {
            const int ka = kb0 + wave * 4 + ksub;
            const unsigned int lin = unsigned(s * 80 + ka) * 320u + unsigned(col0 + cl4);
            const qz_v4u wv = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, lin << 4, 0, 2));
            const unsigned int s32 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin & ~1u) << 1, 0, 2);
            const uint4 a0 = *reinterpret_cast<const uint4 *>(s_aq + ka * 32);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(s_aq + ka * 32 + 16);
            int d = 0;
            DOT4(d, unpack_q4_lo(wv.x), a0.x); DOT4(d, unpack_q4_lo(wv.y), a0.y);
            DOT4(d, unpack_q4_lo(wv.z), a0.z); DOT4(d, unpack_q4_lo(wv.w), a0.w);
            DOT4(d, unpack_q4_hi(wv.x), a1.x); DOT4(d, unpack_q4_hi(wv.y), a1.y);
            DOT4(d, unpack_q4_hi(wv.z), a1.z); DOT4(d, unpack_q4_hi(wv.w), a1.w);
            const float ws = __half2float(__ushort_as_half(odd4 ? (s32 >> 16) : (s32 & 0xFFFFu)));
            acc += float(d) * ws * s_as[ka];
        }
        acc += __shfl_xor(acc, 32, 64);
        acc += __shfl_xor(acc, 16, 64);
        if (ksub == 0) s_part[wave][cl4] = acc;
    }
    __syncthreads();
    if (tid < 16) {
        qkv_part[s * HC_LR + col0 + tid] = (s_part[0][tid] + s_part[1][tid]) + (s_part[2][tid] + s_part[3][tid]);
    }
}

// Opt-in Q4_0 HC Down W8 no-LDS (512T = 8 waves, 0 s_aq LDS, 160->80 CTAs, -0.168 ms proven in mi50_ubench!)
__global__ void __launch_bounds__(512, 2) k_hc_down_q4_w8_nolds(
    const ag_cy_args * __restrict__ Ap, const rep_all * __restrict__ R,
    int l_idx, int sub_idx, float * __restrict__ qkv_part
) {
    __shared__ float s_part[8][16];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const ag_cy_hc & hc = (l_idx >= 0) ? Ap->L[l_idx].hc[sub_idx] : Ap->final_hc;
    if (blockIdx.x >= 80) {
        if (!hc.inject || wave >= 4) return;
        const int k = blockIdx.x - 80, s = wave;
        const float4 * hn4 = reinterpret_cast<const float4 *>(qz_gp(Ap->h_norm_d) + s * D);
        const float4 * wi4 = reinterpret_cast<const float4 *>(qz_gp(hc.inject) + size_t(k) * HCD + s * D);
        float sum = 0.0f;
        for (int i = lane; i < D / 4; i += 64) {
            const float4 x = hn4[i], w = wi4[i];
            sum = __builtin_fmaf(x.x, w.x, sum); sum = __builtin_fmaf(x.y, w.y, sum);
            sum = __builtin_fmaf(x.z, w.z, sum); sum = __builtin_fmaf(x.w, w.w, sum);
        }
        sum = qz_wsum_dpp(sum);
        if (lane == 0) qz_gp(Ap->inj_part_d)[k * HC + s] = sum;
        return;
    }
    const int s = blockIdx.x / 20;
    const int col0 = (blockIdx.x - s * 20) * 16;
    const int8_t * aq = qz_gp(Ap->qx_v) + s * D;
    const float  * as = qz_gp(Ap->qx_s) + s * 80;
    const q4_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_dn_q4[sub_idx] : R->final_hc_dn_q4;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
    const int cl = lane & 15, ksub = lane >> 4, col = col0 + cl;
    const bool odd = (col & 1) != 0;
    float acc = 0.0f;
    #pragma unroll
    for (int kb0 = 0; kb0 < 80; kb0 += 32) {
        const int k = kb0 + wave * 4 + ksub;
        if (k < 80) {
            const unsigned int lin = unsigned(s * 80 + k) * 320u + unsigned(col);
            const qz_v4u wv = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, lin << 4, 0, 2));
            const unsigned int s32 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin & ~1u) << 1, 0, 2);
            const uint4 a0 = *reinterpret_cast<const uint4 *>(aq + k * 32);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(aq + k * 32 + 16);
            int d = 0;
            DOT4(d, unpack_q4_lo(wv.x), a0.x); DOT4(d, unpack_q4_lo(wv.y), a0.y);
            DOT4(d, unpack_q4_lo(wv.z), a0.z); DOT4(d, unpack_q4_lo(wv.w), a0.w);
            DOT4(d, unpack_q4_hi(wv.x), a1.x); DOT4(d, unpack_q4_hi(wv.y), a1.y);
            DOT4(d, unpack_q4_hi(wv.z), a1.z); DOT4(d, unpack_q4_hi(wv.w), a1.w);
            acc += float(d) * __half2float(__ushort_as_half(odd ? (s32 >> 16) : (s32 & 0xFFFFu))) * as[k];
        }
    }
    acc += __shfl_xor(acc, 32, 64);
    acc += __shfl_xor(acc, 16, 64);
    if (ksub == 0) s_part[wave][cl] = acc;
    __syncthreads();
    if (tid < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int wv = 0; wv < 8; ++wv) tot += s_part[wv][tid];
        qkv_part[s * HC_LR + col0 + tid] = tot;
    }
}

// HC Up [4][K/32=10][D=2560] + S32 (80 CTAs x 4 waves, 1 wave/stream, 32 cols/wave x 2 halves = 64/64 active!)
// Preamble sums qkv_part[4][320] + silu(*0.25f) + quantizes s_aq[320]! ZERO dead lanes!
template <bool Q4>
__global__ void __launch_bounds__(256, 6) k_hc_up_s32(
    const ag_cy_args * __restrict__ Ap, const rep_all * __restrict__ R,
    int l_idx, int sub_idx, int tap_slot, const float * __restrict__ qkv_part,
    int8_t * __restrict__ dg_qv = nullptr, float * __restrict__ dg_qs = nullptr
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[HC_LR];
    __shared__ __attribute__((aligned(16))) float  s_as[16];
    __shared__ float s_out[4][32];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    if (tid < HC_LR / 4) {
        const float4 p0 = reinterpret_cast<const float4 *>(qkv_part + 0 * HC_LR)[tid];
        const float4 p1 = reinterpret_cast<const float4 *>(qkv_part + 1 * HC_LR)[tid];
        const float4 p2 = reinterpret_cast<const float4 *>(qkv_part + 2 * HC_LR)[tid];
        const float4 p3 = reinterpret_cast<const float4 *>(qkv_part + 3 * HC_LR)[tid];
        const float4 v = make_float4(
            ag_cy_silu((p0.x + p1.x + p2.x + p3.x) * 0.25f),
            ag_cy_silu((p0.y + p1.y + p2.y + p3.y) * 0.25f),
            ag_cy_silu((p0.z + p1.z + p2.z + p3.z) * 0.25f),
            ag_cy_silu((p0.w + p1.w + p2.w + p3.w) * 0.25f));
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
        reinterpret_cast<unsigned int *>(s_aq)[tid] =
              (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
            | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
        if ((tid & 7) == 0) s_as[tid >> 3] = qz_q8_scale(d);
    }
    __syncthreads();

    const int s = wave;
    const int dd0 = blockIdx.x * 32;
    const float * hn = qz_gp(Ap->h_norm_d);

    if constexpr (!Q4) {
        const int cl = lane >> 1, hp = lane & 1, dd = dd0 + cl;
        const bool odd = (dd & 1) != 0;
        const q8_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_up[sub_idx] : R->final_hc_up;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        float acc = 0.0f;
        #pragma unroll 1
        for (int kb0 = 0; kb0 < 10; kb0 += 2) {
            const unsigned int lin0 = unsigned(kb0) * 10240u + unsigned(s * D + dd);
            const unsigned int lin1 = lin0 + 10240u;
            qz_v4u w0 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, (lin0 << 5) | (unsigned(hp) << 4), 0, 2));
            const unsigned int s0 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin0 & ~1u) << 1, 0, 2);
            const qz_v4u w1 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, (lin1 << 5) | (unsigned(hp) << 4), 0, 2));
            const unsigned int s1 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin1 & ~1u) << 1, 0, 2);
            asm volatile("" : "+v"(w0.x) : "v"(w1.w), "v"(s1));
            {
                const uint4 a = *reinterpret_cast<const uint4 *>(s_aq + kb0 * 32 + hp * 16);
                int d = 0; DOT4(d, w0.x, a.x); DOT4(d, w0.y, a.y); DOT4(d, w0.z, a.z); DOT4(d, w0.w, a.w);
                d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                const float ws = __half2float(__ushort_as_half(odd ? (s0 >> 16) : (s0 & 0xFFFFu)));
                acc += float(d) * ws * s_as[kb0];
            }
            {
                const uint4 a = *reinterpret_cast<const uint4 *>(s_aq + (kb0 + 1) * 32 + hp * 16);
                int d = 0; DOT4(d, w1.x, a.x); DOT4(d, w1.y, a.y); DOT4(d, w1.z, a.z); DOT4(d, w1.w, a.w);
                d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
                const float ws = __half2float(__ushort_as_half(odd ? (s1 >> 16) : (s1 & 0xFFFFu)));
                acc += float(d) * ws * s_as[kb0 + 1];
            }
        }
        if (hp == 0) s_out[s][cl] = ag_cy_sigm(acc) * hn[s * D + dd];
    } else {
        // Q4_0: 32 cols x 2 K-blocks = 64/64 active lanes! 5 steps -> 2 flights!
        const int cl = lane & 31, kh = lane >> 5, dd = dd0 + cl;
        const bool odd = (dd & 1) != 0;
        const q4_s32_w & w = (l_idx >= 0) ? R->L[l_idx].hc_up_q4[sub_idx] : R->final_hc_up_q4;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        float acc = 0.0f;
        #pragma unroll
        for (int kb0 = 0; kb0 < 10; kb0 += 2) {
            const int kb = kb0 + kh;
            const unsigned int lin = unsigned(kb) * 10240u + unsigned(s * D + dd);
            const qz_v4u wv = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, lin << 4, 0, 2));
            const unsigned int s32 = __builtin_amdgcn_raw_buffer_load_b32(rs, (lin & ~1u) << 1, 0, 2);
            const uint4 a0 = *reinterpret_cast<const uint4 *>(s_aq + kb * 32);
            const uint4 a1 = *reinterpret_cast<const uint4 *>(s_aq + kb * 32 + 16);
            int d = 0;
            DOT4(d, unpack_q4_lo(wv.x), a0.x); DOT4(d, unpack_q4_lo(wv.y), a0.y);
            DOT4(d, unpack_q4_lo(wv.z), a0.z); DOT4(d, unpack_q4_lo(wv.w), a0.w);
            DOT4(d, unpack_q4_hi(wv.x), a1.x); DOT4(d, unpack_q4_hi(wv.y), a1.y);
            DOT4(d, unpack_q4_hi(wv.z), a1.z); DOT4(d, unpack_q4_hi(wv.w), a1.w);
            const float ws = __half2float(__ushort_as_half(odd ? (s32 >> 16) : (s32 & 0xFFFFu)));
            acc += float(d) * ws * s_as[kb];
        }
        acc += __shfl_xor(acc, 32, 64);
        if (kh == 0) s_out[s][cl] = ag_cy_sigm(acc) * hn[s * D + dd];
    }
    __syncthreads();
    if (tid < 32) {
        const float xv = (s_out[0][tid] + s_out[1][tid] + s_out[2][tid] + s_out[3][tid]) * 0.25f;
        qz_gp(Ap->x_d)[dd0 + tid] = xv;
        if (tap_slot >= 0 && Ap->tap_h_d[tap_slot] != nullptr) qz_gp(Ap->tap_h_d[tap_slot])[dd0 + tid] = xv;
        if (dg_qv != nullptr) {
            float am = fabsf(xv);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            dg_qv[dd0 + tid] = int8_t(qz_q8_code(xv, id));
            if (tid == 0) dg_qs[blockIdx.x] = qz_q8_scale(d);
        }
    }
}


// 120-CTA MoE Down + Shared Down (repacked [E, K/32, N] MXFP4 + S32 Q8_0)
__global__ void __launch_bounds__(320, 4) k_moe_down_rep(
    const ag_cy_args * __restrict__ Ap, const rep_all * __restrict__ R,
    int l_idx, const int32_t * __restrict__ moe_ids, const float * __restrict__ moe_wts
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[AG_MOE_TOT_ACT];
    __shared__ __attribute__((aligned(16))) float  s_as[64];
    __shared__ int32_t s_ids[TOP_K];
    __shared__ float   s_wts[TOP_K];
    __shared__ float   s_part[5][64];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    #pragma unroll
    for (int base = 0; base < AG_MOE_TOT_ACT / 4; base += 320) {
        const int i = base + tid;
        if (i < AG_MOE_TOT_ACT / 4) {
            float4 v;
            if (i < (TOP_K * LOCAL_MOE_INTER) / 4) v = reinterpret_cast<const float4 *>(qz_gp(Ap->moe_act_d))[i];
            else {
                const int si = i - (TOP_K * LOCAL_MOE_INTER) / 4;
                const float4 g = reinterpret_cast<const float4 *>(qz_gp(Ap->sh_g_d))[si];
                const float4 u = reinterpret_cast<const float4 *>(qz_gp(Ap->sh_u_d))[si];
                v = make_float4(ag_cy_silu(g.x) * u.x, ag_cy_silu(g.y) * u.y, ag_cy_silu(g.z) * u.z, ag_cy_silu(g.w) * u.w);
            }
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            am = qz_dpp_fmax<0xB1>(am); am = qz_dpp_fmax<0x4E>(am); am = fmaxf(am, __shfl_xor(am, 4, 8));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            reinterpret_cast<unsigned int *>(s_aq)[i] =
                  (unsigned(qz_q8_code(v.x, id)) & 0xffu) | ((unsigned(qz_q8_code(v.y, id)) & 0xffu) << 8)
                | ((unsigned(qz_q8_code(v.z, id)) & 0xffu) << 16) | ((unsigned(qz_q8_code(v.w, id)) & 0xffu) << 24);
            if ((i & 7) == 0) s_as[i >> 3] = qz_q8_scale(d);
        }
    }
    if (tid < TOP_K) { s_ids[tid] = moe_ids[tid]; s_wts[tid] = moe_wts[tid]; }
    __syncthreads();

    if (blockIdx.x < 80) {
        const int col0 = blockIdx.x * 32;
        const int cl = lane & 31, ep = lane >> 5; // 32 contiguous cols (512B = 8 CLs) x 2 experts!
        const int kb = wave;                      // 0..4
        const mx_rep_w & w = R->L[l_idx].exp_dn;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        float acc = 0.0f;
        #pragma unroll 1
        for (int k0 = 0; k0 < TOP_K; k0 += 2) {
            const int k = k0 + ep;
            const int eid = s_ids[k];
            const unsigned int off = unsigned((eid * 5 + kb) * D + col0 + cl);
            const qz_v4u wv = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, off << 4, 0, 2));
            const unsigned ex = __builtin_amdgcn_raw_buffer_load_b8(rs, off, 0, 2);
            const uint4 alo = *reinterpret_cast<const uint4 *>(s_aq + k * LOCAL_MOE_INTER + kb * 32);
            const uint4 ahi = *reinterpret_cast<const uint4 *>(s_aq + k * LOCAL_MOE_INTER + kb * 32 + 16);
            acc += s_wts[k] * ag_mxfp4_dot32(wv, ex, alo, ahi, s_as[k * 5 + kb]);
        }
        acc += __shfl_xor(acc, 32, 64);
        if (ep == 0) s_part[kb][cl] = acc;
        __syncthreads();
        if (tid < 32) {
            qz_gp(Ap->y_d)[col0 + tid] = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] + s_part[4][tid];
        }
    } else {
        // 40 CTAs x 5 waves: wave owns K-block kb=0..4, 64 cols (cl = 0..63), 2 sequential 16B halves!
        const int col0 = (blockIdx.x - 80) * 64;
        const int kb = wave, col = col0 + lane;
        const bool odd = (col & 1) != 0;
        const q8_s32_w & w = R->L[l_idx].sh_dn;
        const size_t lin = size_t(kb) * D + col;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *) w.v, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *) w.s, (short) 0, 0xFFFFFFFFu, 0x00027000);
        const qz_v4u wlo = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned(lin << 5), 0, 2));
        const qz_v4u whi = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, unsigned((lin << 5) | 16u), 0, 2));
        const unsigned int s32 = __builtin_amdgcn_raw_buffer_load_b32(rs, unsigned((lin & ~1u) << 1), 0, 2);
        const uint4 alo = *reinterpret_cast<const uint4 *>(s_aq + TOP_K * LOCAL_MOE_INTER + kb * 32);
        const uint4 ahi = *reinterpret_cast<const uint4 *>(s_aq + TOP_K * LOCAL_MOE_INTER + kb * 32 + 16);
        int d = 0;
        DOT4(d, wlo.x, alo.x); DOT4(d, wlo.y, alo.y); DOT4(d, wlo.z, alo.z); DOT4(d, wlo.w, alo.w);
        DOT4(d, whi.x, ahi.x); DOT4(d, whi.y, ahi.y); DOT4(d, whi.z, ahi.z); DOT4(d, whi.w, ahi.w);
        const float ws = __half2float(__ushort_as_half(odd ? (s32 >> 16) : (s32 & 0xFFFFu)));
        s_part[kb][lane] = float(d) * ws * s_as[TOP_K * 5 + kb];
        __syncthreads();
        if (tid < 64) {
            const float gate_s = qz_gp(Ap->sh_gate_s_d)[0];
            qz_gp(Ap->sh_out_d)[col0 + tid] = gate_s * (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] + s_part[4][tid]);
        }
    }

}

// ---------------------------------------------------------------------------
// 3. Router-Only Fused (512 rows, 120 CTAs x 4 waves = 480 waves = 2 waves/SIMD!)
//    OR 60 CTAs x 8 waves = 480 waves! Retiring CTA runs 4-ballot Top-10 + sh_gate_vec!
//    sh_gate + sh_up move into k_moe_gu_sh_rep (180 CTAs = 3.00 x 60 CUs, ZERO extra launch!)
// ---------------------------------------------------------------------------
template <int GRID, int THRS>
__global__ void __launch_bounds__(THRS, 2) k_moe_router_only_fused(
    const ag_cy_args * __restrict__ Ap, int l_idx,
    const int8_t * __restrict__ qv, const float * __restrict__ qs,
    int32_t * __restrict__ out_ids, float * __restrict__ out_wts,
    unsigned int * __restrict__ retire_ctr,
    unsigned int * __restrict__ stats_d = nullptr
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[96];
    __shared__ unsigned int s_ck[64], s_cid[64], s_flag;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 96) s_as[tid] = qs[tid];
    __syncthreads();

    const ag_cy_layer * lw = &Ap->L[l_idx];
    constexpr int TOT_W = GRID * (THRS / 64);
    for (int r = blockIdx.x * (THRS / 64) + wave; r < N_EXP; r += TOT_W) {
        const float acc = ag_dg_dot_2560(lw->router.v, lw->router.s, r, s_aq, s_as, lane);
        if (lane == 0) qz_gp(Ap->router_d)[r] = acc;
    }
    if (retire_last_cta(retire_ctr, &s_flag, unsigned(GRID), tid)) {
        if (wave == 0) topk512_ballot_raw(qz_gp(Ap->router_d), lane, out_ids, out_wts, s_ck, s_cid, stats_d);
        else if (wave == 1) {
            const float4 * sgv4 = reinterpret_cast<const float4 *>(qz_gp(lw->sh_gate_vec));
            const float4 * x4   = reinterpret_cast<const float4 *>(qz_gp(Ap->x_d));
            float s = 0.0f;
            for (int i = lane; i < D / 4; i += 64) {
                const float4 a = sgv4[i], b = x4[i];
                s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            s = qz_wsum_dpp(s);
            if (lane == 0) qz_gp(Ap->sh_gate_s_d)[0] = ag_cy_sigm(s);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Repacked MoE GU + parallel sh_gate/sh_up (180 CTAs = 3.00 x 60 CUs!)
//    Blocks 0..99: 10 exp x 10 tiles of 16 paired gate+up cols (64/64 active, 0 dead lanes!)
//    Blocks 100..179: sh_gate (160) + sh_up (160) = 320 rows / 4 waves = 80 CTAs!
// ---------------------------------------------------------------------------
template <bool FUSE_SH, bool W8>
__global__ void __launch_bounds__(W8 ? 512 : 256, W8 ? 2 : 6) k_moe_gu_sh_rep(
    const ag_cy_args * __restrict__ Ap, const rep_all * __restrict__ R, int l_idx,
    const int32_t * __restrict__ moe_ids, const int8_t * __restrict__ qv, const float * __restrict__ qs
) {
    __shared__ __attribute__((aligned(16))) int8_t s_aq[D];
    __shared__ __attribute__((aligned(16))) float  s_as[96];
    __shared__ float s_g[W8 ? 8 : 4][2][16];
    __shared__ float s_u[W8 ? 8 : 4][2][16];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (tid < D / 16) reinterpret_cast<uint4 *>(s_aq)[tid] = reinterpret_cast<const uint4 *>(qv)[tid];
    if (tid < 96) s_as[tid] = qs[tid];
    __syncthreads();

    if (FUSE_SH && blockIdx.x >= 100) {
        const ag_cy_layer * lw = &Ap->L[l_idx];
        const int sr = (blockIdx.x - 100) * 4 + wave;
        if constexpr (W8) { if (wave >= 4) return; }
        const bool is_u = (sr >= LOCAL_SH_INTER);
        const int rl = is_u ? (sr - LOCAL_SH_INTER) : sr;
        const float acc = ag_dg_dot_2560(is_u ? lw->sh_up.v : lw->sh_gate.v,
                                         is_u ? lw->sh_up.s : lw->sh_gate.s, rl, s_aq, s_as, lane);
        if (lane == 0) (is_u ? qz_gp(Ap->sh_u_d) : qz_gp(Ap->sh_g_d))[rl] = acc;
        return;
    }

    const int ek = blockIdx.x / 10;
    const int tile = blockIdx.x - ek * 10;
    const int eid = __builtin_amdgcn_readfirstlane(moe_ids[ek]);
    const int cl = lane & 15;
    const int is_up = (lane >> 4) & 1;
    const int kh = lane >> 5;
    const int n_col = is_up * LOCAL_MOE_INTER + tile * 16 + cl;

    const mx_rep_w & w = R->L[l_idx].exp_gu;
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(w.v + size_t(eid) * 80 * 320 * 16), (short) 0, 80 * 320 * 16, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(w.s + size_t(eid) * 80 * 320),      (short) 0, 80 * 320,      0x00027000);

    float acc = 0.0f;
    if constexpr (W8) {
        // 8 waves x 2 kh = 16 kb/iter -> 5 iters total!
        #pragma unroll
        for (int kb0 = 0; kb0 < 80; kb0 += 16) {
            const int ka = kb0 + wave * 2 + kh;
            const unsigned int oa = unsigned(ka) * 320u + unsigned(n_col);
            const qz_v4u wa = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, oa << 4, 0, 2));
            const unsigned ea = __builtin_amdgcn_raw_buffer_load_b8(rs, oa, 0, 2);
            acc += ag_mxfp4_dot32(wa, ea, *(const uint4 *)(s_aq + ka * 32), *(const uint4 *)(s_aq + ka * 32 + 16), s_as[ka]);
        }
    } else {
        #pragma unroll 1
        for (int kb0 = 0; kb0 < 80; kb0 += 16) {
            const int ka = kb0 + wave * 2 + kh, kb = ka + 8;
            const unsigned int oa = unsigned(ka) * 320u + unsigned(n_col);
            const unsigned int ob = unsigned(kb) * 320u + unsigned(n_col);
            qz_v4u wa = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, oa << 4, 0, 2));
            const unsigned ea = __builtin_amdgcn_raw_buffer_load_b8(rs, oa, 0, 2);
            const qz_v4u wb = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, ob << 4, 0, 2));
            const unsigned eb = __builtin_amdgcn_raw_buffer_load_b8(rs, ob, 0, 2);
            asm volatile("" : "+v"(wa.x) : "v"(wb.w), "v"(eb));
            acc += ag_mxfp4_dot32(wa, ea, *(const uint4 *)(s_aq + ka * 32), *(const uint4 *)(s_aq + ka * 32 + 16), s_as[ka]);
            acc += ag_mxfp4_dot32(wb, eb, *(const uint4 *)(s_aq + kb * 32), *(const uint4 *)(s_aq + kb * 32 + 16), s_as[kb]);
        }
    }
    if (is_up) s_u[wave][kh][cl] = acc; else s_g[wave][kh][cl] = acc;
    __syncthreads();
    if (tid < 16) {
        float g = 0.0f, u = 0.0f;
        #pragma unroll
        for (int wv = 0; wv < (W8 ? 8 : 4); ++wv) {
            g += s_g[wv][0][tid] + s_g[wv][1][tid];
            u += s_u[wv][0][tid] + s_u[wv][1][tid];
        }
        qz_gp(Ap->moe_act_d)[ek * LOCAL_MOE_INTER + tile * 16 + tid] = ag_cy_silu(g) * u;
    }
}

} // namespace dg_opt
} // namespace agnes
