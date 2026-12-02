// TP exchange between the NC cards: per-block flags, the row-parallel GEMV push and
// the combine. XA is the arch's args struct: it holds the exchange pointers, its
// width as XA::DM, a multiple of 32, and the card count as XA::NC.
//
// Slots. Each card's inbox, head-merge pairs and flags hold NC - 1 slots. For card
// me, peer k (1..NC-1) is card (me + k) % NC; me writes into that card's slot
// NC - 1 - k (the *_px[k - 1] pointers, set by the host) and reads peer k from its
// own slot k - 1. At NC = 2 both are slot 0, the TP2 layout.
#pragma once

#include "kernels/gemv.h"
#include "core/xcheck.h"
#include "kernels/xwprobe.h"

// ---- TP exchange -----------------------------------------------
// push partials to every peer's inbox in parity tok & 1, wait for their flags, then
// y = sum of the NC partials in card order
#define QZ_XSPIN 2000000000ll     // clock64 ticks before a wait gives up
#define QZ_XFS 128                // flags per slot (512 B)

// inbox slot stride in floats for CX rows: data [2][CX][DM] and checksums [2][CX][DM/32]
template <int CX, int DM> constexpr size_t qz_xin_slot() { return (size_t) 2 * CX * DM + (size_t) 2 * CX * (DM / 32); }
// card me's peer k and the slot me writes into it, for the host wiring
__host__ __device__ constexpr int qz_xpeer(int nc, int me, int k) { return (me + k) % nc; }
__host__ __device__ constexpr int qz_xslot_in_peer(int nc, int k) { return nc - 1 - k; }
// the card index of an args struct: tp_card (Qwen) or card (Inkling), for the fan-out check
template <class XA> __device__ __forceinline__ auto qz_xcard(const XA & A, int) -> decltype(A.tp_card) { return A.tp_card; }
template <class XA> __device__ __forceinline__ auto qz_xcard(const XA & A, long) -> decltype(A.card) { return A.card; }
template <class XA> __device__ __forceinline__ int qz_xcard(const XA & A) { return qz_xcard(A, 0); }

// wait in one thread for inbox flag b (slot * QZ_XFS + block) to reach tok
template <class XA> __device__ __forceinline__ void qz_xwait_slot(const XA & A, unsigned int tok, int b) {
    const long long t0 = clock64();
    QZ_XWP_T0();
#ifdef QZ_XWPROBE
    unsigned xwp_v0 = ~0u, xwp_n = 0;
#endif
    for (;;) {
        const unsigned int v = __hip_atomic_load(A.xflag_mine + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#ifdef QZ_XWPROBE
        if (xwp_n++ == 0) xwp_v0 = v;
        if ((int) (v - tok) >= 0) { QZ_XWP_PUT(1, b, tok, xwp_v0, v, xwp_n); return; }
#endif
        if ((int) (v - tok) >= 0) return;
        if (__hip_atomic_load(&A.xerr[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
        if (clock64() - t0 > QZ_XSPIN) {
            if (atomicCAS(&A.xerr[1], 0, 1) == 0) { A.xerr[2] = 1; A.xerr[3] = (int) tok; A.xerr[4] = (int) v; }
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}
// per-block exchange flags, set in every peer and waited on from every peer. Block b
// only needs the peers' pushes of block b, and flag 0 doubles as the head-merge flag.
template <class XA> __device__ __forceinline__ void qz_xflag_b(const XA & A, unsigned int tok, int b) {
    __threadfence_system();
    QZ_XCK(qz_xck_end(qz_xcard(A)));
    #pragma unroll
    for (int k = 0; k < XA::NC - 1; k++) {
        QZ_XCK(qz_xck_store(qz_xcard(A), k + 1, XS_FLAG));
        __hip_atomic_store(A.xflag_px[k] + b, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    QZ_XCK(qz_xck_end(qz_xcard(A)));
}
template <class XA> __device__ __forceinline__ void qz_xwait_b(const XA & A, unsigned int tok, int b) {
    #pragma unroll
    for (int k = 0; k < XA::NC - 1; k++) qz_xwait_slot(A, tok, k * QZ_XFS + b);
}

// Two hops at NC = 4. On some hosts one GPU writing to several peers at once collapses
// P2P (0.3 GB/s), while one peer per GPU stays at full speed with all four busy. So the
// row exchange never fans out: hop 1 swaps the partials with the pair partner me ^ 1
// (peer k = 1 for an even card, 3 for an odd one), hop 2 swaps the pair sums with the
// cross partner me ^ 2 (k = 2). Every card ends with (p0 + p1) + (p2 + p3), the same
// bits as the one-hop card-order sum. At NC = 2 hop 1 is the whole exchange.
template <class XA> __device__ __forceinline__ int qz_xkpair(const XA & A) {
    if constexpr (XA::NC == 2) return 1;
    else return (A.tp_card & 1) ? 3 : 1;
}
// the inbox slot me writes in hop 1; a select, not an index, keeps the pointers in SGPRs
template <class XA> __device__ __forceinline__ float * qz_xhop1_px(const XA & A) {
    if constexpr (XA::NC == 2) return A.xin_px[0];
    else return (A.tp_card & 1) ? A.xin_px[2] : A.xin_px[0];
}
// flag b in peer k only
template <class XA> __device__ __forceinline__ void qz_xflag_k(const XA & A, unsigned int tok, int k, int b) {
    static_assert(XA::NC == 4, "one-peer flags are for the two-hop exchange");
    __threadfence_system();
    unsigned int * f = k == 1 ? A.xflag_px[0] : k == 2 ? A.xflag_px[1] : A.xflag_px[2];
    QZ_XCK(qz_xck_end(qz_xcard(A)));
    QZ_XCK(qz_xck_store(qz_xcard(A), k, XS_FLAGK));
    __hip_atomic_store(f + b, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    QZ_XCK(qz_xck_end(qz_xcard(A)));
}

// block 0's flag, the whole-card exchange: set it, or wait in one thread for the
// peers' flags to reach tok. Past the spin limit, or once any wait gave up, a wait
// sets the abort word and returns so the launch drains.
template <class XA> __device__ __forceinline__ void qz_xflag(const XA & A, unsigned int tok) { qz_xflag_b(A, tok, 0); }
template <class XA> __device__ __forceinline__ void qz_xwait(const XA & A, unsigned int tok) { qz_xwait_b(A, tok, 0); }

#ifdef QZ_PROF
#define QZ_XPROF_MARK(prof_, pt_, slot_) do { if (blockIdx.x == 0 && threadIdx.x == 0 && (prof_) && (slot_) >= 0) { \
    const uint64_t pn_ = __builtin_amdgcn_s_memrealtime(); (prof_)[slot_] += pn_ - (pt_); (pt_) = pn_; } } while (0)
#else
#define QZ_XPROF_MARK(prof_, pt_, slot_) do {} while (0)
#endif

// row-parallel GEMV over the card's K slice. The block's slabs stage in LDS and are
// pushed after the loop, under one fence. CX is the row capacity of the exchange
// buffers, the cycle's rows or the verify's. LX stages the activations in LDS
// region 0, off for the verify, where they do not fit.
template <int T, int CX, bool LX = T <= 4, class XA> __device__ __forceinline__ void qz_gemv_xpush_t(
        const unsigned char * a_vals, const float * a_scal, int K,
        const char * w_vals, const __half * w_scal, const XA & A, unsigned int tok, float * stage,
        unsigned char * lds0
#ifdef QZ_PROF
        , uint64_t * prof_ = nullptr, uint64_t * pt_ = nullptr, int pbase_ = -1
#endif
        ) {
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63, tid = threadIdx.x;
    const int S = 4;
    const int par = tok & 1;
    if constexpr (LX) {
        unsigned char * lv = lds0;
        float * ls = (float *)(lds0 + (size_t) T * K);
        __syncthreads();
        for (int i = tid; i < T * K / 16; i += blockDim.x) ((uint4 *) lv)[i] = ((const uint4 *) a_vals)[i];
        for (int i = tid; i < T * (K / 32); i += blockDim.x) ls[i] = a_scal[i];
        __syncthreads();
        a_vals = lv;
        a_scal = ls;
    } else {
        (void) lds0;
    }
    int ns = 0;
    for (int g = blockIdx.x; g * 32 < XA::DM; g += gridDim.x, ns++) {
        const int r0 = g * 32 + wave * S;
        float acc[T][S];
        qz_gemv_rows_tk<T, S>(a_vals, a_scal, K, K / 32, w_vals, w_scal, K, XA::DM, r0, lane, acc);
        if (lane == 0)
            #pragma unroll
            for (int t = 0; t < T; t++)
                #pragma unroll
                for (int s = 0; s < S; s++) stage[(ns * T + t) * 32 + wave * S + s] = acc[t][s];
    }
    __syncthreads();
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_);
#endif
    for (int i = tid; i < ns * 8 * T; i += blockDim.x) {
        const int k = i / (8 * T), t = (i >> 3) % T, q = i & 7;
        const int g = blockIdx.x + k * gridDim.x;
        const float4 v = *(const float4 *)(stage + (k * T + t) * 32 + q * 4);
        const size_t o = (size_t) t * XA::DM + g * 32 + q * 4;
        *(float4 *)(A.y_part + o) = v;
        QZ_XCK(qz_xck_store(qz_xcard(A), qz_xkpair(A), XS_PUSH));
        *(float4 *)(qz_xhop1_px(A) + (size_t) par * CX * XA::DM + o) = v;
    }
    __threadfence_system();
    QZ_XCK(qz_xck_end(qz_xcard(A)));
}

// the NC partials of one element summed in card order, (p0 + p1) + (p2 + p3) at
// NC = 4. own is this card's, peer k's sits in inbox slot k - 1 at offset o.
template <int CX, class XA> __device__ __forceinline__ float qz_xsum(const XA & A, float own, const float * src, size_t o) {
    if constexpr (XA::NC == 2) {
        const float peer = __builtin_nontemporal_load(src + o);
        return A.tp_card == 0 ? __fadd_rn(own, peer) : __fadd_rn(peer, own);
    } else {
        static_assert(XA::NC == 4, "card-order sum for 2 or 4 cards");
        constexpr size_t XS = qz_xin_slot<CX, XA::DM>();
        auto v = [&](int c) {
            const int k = (c - A.tp_card + XA::NC) % XA::NC;
            return k == 0 ? own : __builtin_nontemporal_load(src + (size_t) (k - 1) * XS + o);
        };
        return __fadd_rn(__fadd_rn(v(0), v(1)), __fadd_rn(v(2), v(3)));
    }
}

// after qz_gemv_xpush_t: flag the peers, wait for their flags and sum the partials over
// this block's slabs. BX = false drops the trailing grid barrier.
template <int T, int CX, bool BX = true, class XA> __device__ __forceinline__ void qz_xfinish_t(
        qz_barrier_state * bst, int & kb, const XA & A, unsigned int tok, float * y
#ifdef QZ_PROF
        , uint64_t * prof_ = nullptr, uint64_t * pt_ = nullptr, int pbase_ = -1
#endif
        ) {
    const int tid = threadIdx.x;
    const int par = tok & 1;
    __syncthreads();                 // every thread's remote stores are fenced by the push
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 1 : -1);
#endif
    if constexpr (XA::NC == 2) {
        if (tid == 0) { qz_xflag_b(A, tok, blockIdx.x); qz_xwait_b(A, tok, blockIdx.x); }
        __syncthreads();
#ifdef QZ_PROF
        if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 2 : -1);
#endif
        const float * src = A.xin_mine + (size_t) par * CX * XA::DM;
        for (int g = blockIdx.x; g * 32 < XA::DM; g += gridDim.x) {
            if (tid < 32 * T) {
                const int t = tid >> 5, i = tid & 31;
                const size_t o = (size_t) t * XA::DM + g * 32 + i;
                const float own = __builtin_nontemporal_load(A.y_part + o);
                y[o] = qz_xsum<CX>(A, own, src, o);
            }
        }
#ifdef QZ_PROF
        __syncthreads();
        if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 3 : -1);
#endif
    } else {
        constexpr size_t XS = qz_xin_slot<CX, XA::DM>();
        const int b = blockIdx.x, kp = qz_xkpair(A);
        const bool odd = A.tp_card & 1, hi = A.tp_card >= 2;
        const float * src = A.xin_mine + (size_t) par * CX * XA::DM;
        float * dst = A.xin_px[1] + (size_t) par * CX * XA::DM;     // the cross partner's slot
        // hop 1: the pair sum, lower card first, kept in y and pushed to the cross partner
        if (tid == 0) { qz_xflag_k(A, tok, kp, b); qz_xwait_slot(A, tok, (kp - 1) * QZ_XFS + b); }
        __syncthreads();
        for (int g = b; g * 32 < XA::DM; g += gridDim.x) {
            if (tid < 32 * T) {
                const int t = tid >> 5, i = tid & 31;
                const size_t o = (size_t) t * XA::DM + g * 32 + i;
                const float own = __builtin_nontemporal_load(A.y_part + o);
                const float pv = __builtin_nontemporal_load(src + (size_t) (kp - 1) * XS + o);
                const float sp = odd ? __fadd_rn(pv, own) : __fadd_rn(own, pv);
                y[o] = sp;
                QZ_XCK(qz_xck_store(qz_xcard(A), 2, XS_HOP2));
                dst[o] = sp;
            }
        }
        __threadfence_system();
        QZ_XCK(qz_xck_end(qz_xcard(A)));
        __syncthreads();
        // hop 2: lower pair's sum first
        if (tid == 0) { qz_xflag_k(A, tok, 2, b); qz_xwait_slot(A, tok, QZ_XFS + b); }
        __syncthreads();
        for (int g = b; g * 32 < XA::DM; g += gridDim.x) {
            if (tid < 32 * T) {
                const int t = tid >> 5, i = tid & 31;
                const size_t o = (size_t) t * XA::DM + g * 32 + i;
                const float sp = y[o];
                const float pc = __builtin_nontemporal_load(src + XS + o);
                y[o] = hi ? __fadd_rn(pc, sp) : __fadd_rn(sp, pc);
            }
        }
    }
    if constexpr (BX) qz_grid_barrier(bst, ++kb);
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 4 : -1);
#endif
}

// one row-parallel phase with its exchange: the GEMV and the push, then the flag,
// the wait and the combine
template <int T, int CX, bool LX = T <= 4, bool BX = true, class XA> __device__ __forceinline__ void qz_xrow_t(
        qz_barrier_state * bst, int & kb, const XA & A, unsigned int tok,
        const unsigned char * a_vals, const float * a_scal, int K,
        const char * w_vals, const __half * w_scal, float * stage, float * y, unsigned char * lds0
#ifdef QZ_PROF
        , uint64_t * prof_ = nullptr, uint64_t * pt_ = nullptr, int pbase_ = -1
#endif
        ) {
    qz_gemv_xpush_t<T, CX, LX>(a_vals, a_scal, K, w_vals, w_scal, A, tok, stage, lds0
#ifdef QZ_PROF
        , prof_, pt_, pbase_
#endif
        );
    // BX is forwarded, since a standalone launch has no barrier state
    qz_xfinish_t<T, CX, BX>(bst, kb, A, tok, y
#ifdef QZ_PROF
        , prof_, pt_, pbase_
#endif
        );
}

// T=1 row-parallel GEMV + exchange: 8-row strided slabs across gridDim.x for peak HBM2
// channel spread (~780-810 GB/s), staged contiguously in LDS and pushed/fetched as ONE
// contiguous float4 PCIe burst per block (320-352B on D=5120, 60 blocks), then fused
// residual add (x_dst = x_src + y) and optional fcap copy before the existing grid_barrier.
// 100% bit-exact on TP2 and TP4.
template <int K_C, int CX, int AUX = 3, class XA> __device__ __forceinline__ void qz_xrow_t1_c16(
        qz_barrier_state * bst, int & kb, const XA & A, unsigned int tok,
        const unsigned char * a_vals, const float * a_scal,
        const char * w_vals, const __half * w_scal, float * stage,
        const float * x_src, float * x_dst, float * fcap_dst, unsigned char * lds0
#ifdef QZ_PROF
        , uint64_t * prof_ = nullptr, uint64_t * pt_ = nullptr, int pbase_ = -1
#endif
        ) {
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
    const int par = tok & 1;
    constexpr int NU = K_C / 32;
    constexpr int NUP = ((NU + 31) / 32) * 32;
    unsigned char * lv = lds0;
    float * ls = (float *)(lds0 + K_C);
    __syncthreads();
    for (int i = tid; i < K_C / 16; i += blockDim.x) ((uint4 *) lv)[i] = ((const uint4 *) a_vals)[i];
    for (int i = tid; i < NU; i += blockDim.x) ls[i] = a_scal[i];
    if constexpr (NUP > NU) {
        if (tid < NUP - NU) ls[NU + tid] = 0.f;
    }
    __syncthreads();

    const char * wv = qz_sptr(w_vals);
    const __half * ws = qz_sptr(w_scal);
    constexpr int NSLAB = XA::DM / 8;
    const int b = blockIdx.x, gd = gridDim.x;
    int ns = 0;
    for (int g = b; g < NSLAB; g += gd, ns++) {
        const float acc = qz_gemv_coal16_t1<K_C, AUX>(lv, ls, wv, ws, XA::DM, g * 8 + wave, lane);
        if (lane == 0) stage[ns * 8 + wave] = acc;
    }
    __syncthreads();
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_);
#endif
    const int sq = NSLAB / gd, srem = NSLAB % gd;
    const int x_off = (b * sq + (b < srem ? b : srem)) * 8;
    const int n_q = ns * 2;
    float * dst1 = qz_xhop1_px(A) + (size_t) par * CX * XA::DM + x_off;
    for (int q = tid; q < n_q; q += blockDim.x) {
        const float4 v = *(const float4 *)(stage + q * 4);
        QZ_XCK(qz_xck_store(qz_xcard(A), qz_xkpair(A), XS_PUSH));
        *(float4 *)(dst1 + q * 4) = v;
    }
    __threadfence_system();
    QZ_XCK(qz_xck_end(qz_xcard(A)));
    __syncthreads();
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 1 : -1);
#endif
    typedef float qz_v4f __attribute__((ext_vector_type(4)));
    auto emit_fused = [&](int q, float4 out) {
        const int idx = (b + (q >> 1) * gd) * 8 + (q & 1) * 4;
        const float4 x0 = *(const float4 *)(x_src + idx);
        float4 h;
        h.x = x0.x + out.x; h.y = x0.y + out.y;
        h.z = x0.z + out.z; h.w = x0.w + out.w;
        *(float4 *)(x_dst + idx) = h;
        if (fcap_dst) *(float4 *)(fcap_dst + idx) = h;
    };
    if constexpr (XA::NC == 2) {
        if (tid == 0) {
            QZ_XCK(qz_xck_store(qz_xcard(A), 1, XS_FLAG));
            __hip_atomic_store(A.xflag_px[0] + b, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            QZ_XCK(qz_xck_end(qz_xcard(A)));
            qz_xwait_b(A, tok, b);
        }
        __syncthreads();
#ifdef QZ_PROF
        if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 2 : -1);
#endif
        const float * src = A.xin_mine + (size_t) par * CX * XA::DM + x_off;
        const bool c0 = (A.tp_card == 0);
        for (int q = tid; q < n_q; q += blockDim.x) {
            const float4 own = *(const float4 *)(stage + q * 4);
            const qz_v4f peer = __builtin_nontemporal_load((const qz_v4f *)(src + q * 4));
            float4 out;
            if (c0) {
                out.x = __fadd_rn(own.x, peer[0]); out.y = __fadd_rn(own.y, peer[1]);
                out.z = __fadd_rn(own.z, peer[2]); out.w = __fadd_rn(own.w, peer[3]);
            } else {
                out.x = __fadd_rn(peer[0], own.x); out.y = __fadd_rn(peer[1], own.y);
                out.z = __fadd_rn(peer[2], own.z); out.w = __fadd_rn(peer[3], own.w);
            }
            emit_fused(q, out);
        }
#ifdef QZ_PROF
        __syncthreads();
        if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 3 : -1);
#endif
    } else {
        constexpr size_t XS = qz_xin_slot<CX, XA::DM>();
        const int kp = qz_xkpair(A);
        const bool odd = A.tp_card & 1, hi = A.tp_card >= 2;
        const float * src = A.xin_mine + (size_t) par * CX * XA::DM + x_off;
        float * dst2 = A.xin_px[1] + (size_t) par * CX * XA::DM + x_off;
        if (tid == 0) {
            unsigned int * f = kp == 1 ? A.xflag_px[0] : kp == 2 ? A.xflag_px[1] : A.xflag_px[2];
            QZ_XCK(qz_xck_store(qz_xcard(A), kp, XS_FLAGK));
            __hip_atomic_store(f + b, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            QZ_XCK(qz_xck_end(qz_xcard(A)));
            qz_xwait_slot(A, tok, (kp - 1) * QZ_XFS + b);
        }
        __syncthreads();
        for (int q = tid; q < n_q; q += blockDim.x) {
            const float4 own = *(const float4 *)(stage + q * 4);
            const qz_v4f pv  = __builtin_nontemporal_load((const qz_v4f *)(src + (size_t)(kp - 1) * XS + q * 4));
            float4 sp;
            if (odd) {
                sp.x = __fadd_rn(pv[0], own.x); sp.y = __fadd_rn(pv[1], own.y);
                sp.z = __fadd_rn(pv[2], own.z); sp.w = __fadd_rn(pv[3], own.w);
            } else {
                sp.x = __fadd_rn(own.x, pv[0]); sp.y = __fadd_rn(own.y, pv[1]);
                sp.z = __fadd_rn(own.z, pv[2]); sp.w = __fadd_rn(own.w, pv[3]);
            }
            *(float4 *)(stage + q * 4) = sp;
            QZ_XCK(qz_xck_store(qz_xcard(A), 2, XS_HOP2));
            *(float4 *)(dst2 + q * 4) = sp;
        }
        __threadfence_system();
        QZ_XCK(qz_xck_end(qz_xcard(A)));
        __syncthreads();
        if (tid == 0) {
            QZ_XCK(qz_xck_store(qz_xcard(A), 2, XS_FLAGK));
            __hip_atomic_store(A.xflag_px[1] + b, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            QZ_XCK(qz_xck_end(qz_xcard(A)));
            qz_xwait_slot(A, tok, QZ_XFS + b);
        }
        __syncthreads();
        for (int q = tid; q < n_q; q += blockDim.x) {
            const float4 sp = *(const float4 *)(stage + q * 4);
            const qz_v4f pc = __builtin_nontemporal_load((const qz_v4f *)(src + XS + q * 4));
            float4 out;
            if (hi) {
                out.x = __fadd_rn(pc[0], sp.x); out.y = __fadd_rn(pc[1], sp.y);
                out.z = __fadd_rn(pc[2], sp.z); out.w = __fadd_rn(pc[3], sp.w);
            } else {
                out.x = __fadd_rn(sp.x, pc[0]); out.y = __fadd_rn(sp.y, pc[1]);
                out.z = __fadd_rn(sp.z, pc[2]); out.w = __fadd_rn(sp.w, pc[3]);
            }
            emit_fused(q, out);
        }
    }
    qz_grid_barrier(bst, ++kb);
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 4 : -1);
#endif
}

// Multi-row (T=2,3,4) coalesced 16B/lane GEMV + exchange: 8-row strided slabs across gridDim.x,
// staged contiguously per row in LDS stage[t][ns*8], pushed/fetched as T contiguous float4 PCIe
// bursts per block, then fused residual add (x_dst[t] = x_src[t] + out[t]) and optional wrap-safe
// fcap capture before the existing grid_barrier. 100% bit-exact on TP2 and TP4.
template <int T, int K_C, int CX, int AUX = 3, class XA> __device__ __forceinline__ void qz_xrow_t_c16(
        qz_barrier_state * bst, int & kb, const XA & A, unsigned int tok,
        const unsigned char * a_vals, const float * a_scal,
        const char * w_vals, const __half * w_scal, float * stage,
        const float * x_src, float * x_dst,
        float * fcap_base, int fqn, int fpos, int fcap_cap, unsigned char * lds0
#ifdef QZ_PROF
        , uint64_t * prof_ = nullptr, uint64_t * pt_ = nullptr, int pbase_ = -1
#endif
        ) {
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
    const int par = tok & 1;
    constexpr int NU = K_C / 32;
    constexpr int NUP = ((NU + 31) / 32) * 32;
    unsigned char * lv = lds0;
    float * ls = (float *)(lds0 + (size_t) T * K_C);
    __syncthreads();
    for (int i = tid; i < T * K_C / 16; i += blockDim.x) ((uint4 *) lv)[i] = ((const uint4 *) a_vals)[i];
    if constexpr (NUP == NU) {
        for (int i = tid; i < T * NU; i += blockDim.x) ls[i] = a_scal[i];
    } else {
        for (int t = 0; t < T; t++) {
            for (int i = tid; i < NU; i += blockDim.x) ls[(size_t) t * NUP + i] = a_scal[(size_t) t * NU + i];
            if (tid < NUP - NU) ls[(size_t) t * NUP + NU + tid] = 0.f;
        }
    }
    __syncthreads();

    const char * wv = qz_sptr(w_vals);
    const __half * ws = qz_sptr(w_scal);
    constexpr int NSLAB = XA::DM / 8;
    const int b = blockIdx.x, gd = gridDim.x;
    const int sq = NSLAB / gd, srem = NSLAB % gd;
    const int ns_blk = sq + (b < srem ? 1 : 0);
    const int r_str = ns_blk * 8;
    int ns = 0;
    for (int g = b; g < NSLAB; g += gd, ns++) {
        float acc[T];
        qz_gemv_coal16_t<T, K_C, AUX>(lv, ls, wv, ws, XA::DM, g * 8 + wave, lane, acc);
        if (lane == 0)
            #pragma unroll
            for (int t = 0; t < T; t++) stage[(size_t) t * r_str + ns * 8 + wave] = acc[t];
    }
    __syncthreads();
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_);
#endif
    const int x_off = (b * sq + (b < srem ? b : srem)) * 8;
    const int n_q = ns * 2;
    const int tot_q = T * n_q;
    float * dst1 = qz_xhop1_px(A) + (size_t) par * CX * XA::DM;
    for (int iq = tid; iq < tot_q; iq += blockDim.x) {
        const int t = iq / n_q, q = iq % n_q;
        const float4 v = *(const float4 *)(stage + (size_t) t * r_str + q * 4);
        QZ_XCK(qz_xck_store(qz_xcard(A), qz_xkpair(A), XS_PUSH));
        *(float4 *)(dst1 + (size_t) t * XA::DM + x_off + q * 4) = v;
    }
    __threadfence_system();
    QZ_XCK(qz_xck_end(qz_xcard(A)));
    __syncthreads();
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 1 : -1);
#endif
    typedef float qz_v4f __attribute__((ext_vector_type(4)));
    auto emit_fused = [&](int t, int q, float4 out) {
        const int idx = (b + (q >> 1) * gd) * 8 + (q & 1) * 4;
        float4 h = out;
        if (x_src) {
            const float4 x0 = *(const float4 *)(x_src + (size_t) t * XA::DM + idx);
            h.x = x0.x + out.x; h.y = x0.y + out.y;
            h.z = x0.z + out.z; h.w = x0.w + out.w;
        }
        *(float4 *)(x_dst + (size_t) t * XA::DM + idx) = h;
        if (fcap_base && fqn >= 0) {
            const size_t frow = ((size_t) fqn * fcap_cap + (fpos + t) % fcap_cap) * XA::DM;
            *(float4 *)(fcap_base + frow + idx) = h;
        }
    };
    if constexpr (XA::NC == 2) {
        if (tid == 0) {
            QZ_XCK(qz_xck_store(qz_xcard(A), 1, XS_FLAG));
            __hip_atomic_store(A.xflag_px[0] + b, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            QZ_XCK(qz_xck_end(qz_xcard(A)));
            qz_xwait_b(A, tok, b);
        }
        __syncthreads();
#ifdef QZ_PROF
        if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 2 : -1);
#endif
        const float * src = A.xin_mine + (size_t) par * CX * XA::DM;
        const bool c0 = (A.tp_card == 0);
        for (int iq = tid; iq < tot_q; iq += blockDim.x) {
            const int t = iq / n_q, q = iq % n_q;
            const float4 own = *(const float4 *)(stage + (size_t) t * r_str + q * 4);
            const qz_v4f peer = __builtin_nontemporal_load((const qz_v4f *)(src + (size_t) t * XA::DM + x_off + q * 4));
            float4 out;
            if (c0) {
                out.x = __fadd_rn(own.x, peer[0]); out.y = __fadd_rn(own.y, peer[1]);
                out.z = __fadd_rn(own.z, peer[2]); out.w = __fadd_rn(own.w, peer[3]);
            } else {
                out.x = __fadd_rn(peer[0], own.x); out.y = __fadd_rn(peer[1], own.y);
                out.z = __fadd_rn(peer[2], own.z); out.w = __fadd_rn(peer[3], own.w);
            }
            emit_fused(t, q, out);
        }
#ifdef QZ_PROF
        __syncthreads();
        if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 3 : -1);
#endif
    } else {
        constexpr size_t XS = qz_xin_slot<CX, XA::DM>();
        const int kp = qz_xkpair(A);
        const bool odd = A.tp_card & 1, hi = A.tp_card >= 2;
        const float * src = A.xin_mine + (size_t) par * CX * XA::DM;
        float * dst2 = A.xin_px[1] + (size_t) par * CX * XA::DM;
        if (tid == 0) {
            unsigned int * f = kp == 1 ? A.xflag_px[0] : kp == 2 ? A.xflag_px[1] : A.xflag_px[2];
            QZ_XCK(qz_xck_store(qz_xcard(A), kp, XS_FLAGK));
            __hip_atomic_store(f + b, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            QZ_XCK(qz_xck_end(qz_xcard(A)));
            qz_xwait_slot(A, tok, (kp - 1) * QZ_XFS + b);
        }
        __syncthreads();
        for (int iq = tid; iq < tot_q; iq += blockDim.x) {
            const int t = iq / n_q, q = iq % n_q;
            const float4 own = *(const float4 *)(stage + (size_t) t * r_str + q * 4);
            const qz_v4f pv  = __builtin_nontemporal_load((const qz_v4f *)(src + (size_t)(kp - 1) * XS + (size_t) t * XA::DM + x_off + q * 4));
            float4 sp;
            if (odd) {
                sp.x = __fadd_rn(pv[0], own.x); sp.y = __fadd_rn(pv[1], own.y);
                sp.z = __fadd_rn(pv[2], own.z); sp.w = __fadd_rn(pv[3], own.w);
            } else {
                sp.x = __fadd_rn(own.x, pv[0]); sp.y = __fadd_rn(own.y, pv[1]);
                sp.z = __fadd_rn(own.z, pv[2]); sp.w = __fadd_rn(own.w, pv[3]);
            }
            *(float4 *)(stage + (size_t) t * r_str + q * 4) = sp;
            QZ_XCK(qz_xck_store(qz_xcard(A), 2, XS_HOP2));
            *(float4 *)(dst2 + (size_t) t * XA::DM + x_off + q * 4) = sp;
        }
        __threadfence_system();
        QZ_XCK(qz_xck_end(qz_xcard(A)));
        __syncthreads();
        if (tid == 0) {
            QZ_XCK(qz_xck_store(qz_xcard(A), 2, XS_FLAGK));
            __hip_atomic_store(A.xflag_px[1] + b, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            QZ_XCK(qz_xck_end(qz_xcard(A)));
            qz_xwait_slot(A, tok, QZ_XFS + b);
        }
        __syncthreads();
        for (int iq = tid; iq < tot_q; iq += blockDim.x) {
            const int t = iq / n_q, q = iq % n_q;
            const float4 sp = *(const float4 *)(stage + (size_t) t * r_str + q * 4);
            const qz_v4f pc = __builtin_nontemporal_load((const qz_v4f *)(src + XS + (size_t) t * XA::DM + x_off + q * 4));
            float4 out;
            if (hi) {
                out.x = __fadd_rn(pc[0], sp.x); out.y = __fadd_rn(pc[1], sp.y);
                out.z = __fadd_rn(pc[2], sp.z); out.w = __fadd_rn(pc[3], sp.w);
            } else {
                out.x = __fadd_rn(sp.x, pc[0]); out.y = __fadd_rn(sp.y, pc[1]);
                out.z = __fadd_rn(sp.z, pc[2]); out.w = __fadd_rn(sp.w, pc[3]);
            }
            emit_fused(t, q, out);
        }
    }
    qz_grid_barrier(bst, ++kb);
#ifdef QZ_PROF
    if (pt_) QZ_XPROF_MARK(prof_, *pt_, pbase_ >= 0 ? pbase_ + 4 : -1);
#endif
}

// head merge. The larger value wins, and a tie goes to the lower token id: a total
// order, so the NC-way merge is the same in any order.
__device__ __forceinline__ int qz_xpick(float ov, int oi, float pv, int pi) {
    return (pv > ov || (pv == ov && pi < oi)) ? pi : oi;
}
// fold one {value, id} pair into the running best, the same rule
__device__ __forceinline__ void qz_xfold(float & bv, int & bi, float pv, int pi) {
    if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
}

// my slot in the pair partner's head-merge inbox (hop 1)
template <class XA> __device__ __forceinline__ float * qz_xhm_pair_px(const XA & A) {
    static_assert(XA::NC == 4, "the two-hop head merge is for four cards");
    return (A.tp_card & 1) ? A.xhm_px[2] : A.xhm_px[0];
}
// Head merge in two hops at four cards, one thread, over n rows of {value, id} pairs
// in r (r[2t], the id's bits in r[2t + 1]), merged in place. The merge is a total
// order (qz_xfold), so (pair, then cross) gives the same winner as any order. off is
// the parity offset in a slot of `slot` floats; flags at index fb. mode 0: this thread
// pushes r to the pair partner and flags it; 1: each row's block already pushed its
// pair (and fenced), this thread flags; 2: each row's block pushed and flagged at
// fb + t. Then the pair winners go to the cross partner (slot 1), one flag at fb.
template <class XA> __device__ __forceinline__ void qz_xhm2(const XA & A, unsigned int tok, size_t off, size_t slot, int n,
                                                            float * r, int fb, int site, int mode) {
    const int kp = qz_xkpair(A);
    if (mode == 0)
        for (int t = 0; t < n; t++) {
            QZ_XCK(qz_xck_store(A.tp_card, kp, site));
            *(float2 *) (qz_xhm_pair_px(A) + off + 2 * t) = make_float2(r[2 * t], r[2 * t + 1]);
        }
    if (mode == 2) {
        for (int t = 0; t < n; t++) qz_xwait_slot(A, tok, (kp - 1) * QZ_XFS + fb + t);
    } else {
        qz_xflag_k(A, tok, kp, fb);
        qz_xwait_slot(A, tok, (kp - 1) * QZ_XFS + fb);
    }
    const float * mp = A.xhm_mine + (size_t) (kp - 1) * slot + off;
    QZ_XCK(qz_xck_end(A.tp_card));
    for (int t = 0; t < n; t++) {
        float bv = __builtin_nontemporal_load(r + 2 * t);
        int bi = __float_as_int(__builtin_nontemporal_load(r + 2 * t + 1));
        qz_xfold(bv, bi, __builtin_nontemporal_load(mp + 2 * t), __float_as_int(__builtin_nontemporal_load(mp + 2 * t + 1)));
        r[2 * t] = bv;
        r[2 * t + 1] = __int_as_float(bi);
        QZ_XCK(qz_xck_store(A.tp_card, 2, site));
        *(float2 *) (A.xhm_px[1] + off + 2 * t) = make_float2(bv, __int_as_float(bi));
    }
    qz_xflag_k(A, tok, 2, fb);
    qz_xwait_slot(A, tok, QZ_XFS + fb);
    const float * mc = A.xhm_mine + slot + off;
    for (int t = 0; t < n; t++) {
        float bv = r[2 * t];
        int bi = __float_as_int(r[2 * t + 1]);
        qz_xfold(bv, bi, __builtin_nontemporal_load(mc + 2 * t), __float_as_int(__builtin_nontemporal_load(mc + 2 * t + 1)));
        r[2 * t] = bv;
        r[2 * t + 1] = __int_as_float(bi);
    }
}

// ---- exchange handles for kernels that push and sum inline (Inkling) ---------------
// qz_xpush: this card's slot in the one peer it pushes to, at one offset: the peer at two
// cards, the pair partner (hop 1) at four; the arch runs hop 2 (Inkling: cyc_xwait2).
// A null p[0] means no push; at four cards p[1], p[2] are unused.
template <int NC> struct qz_xpush {
    float * p[NC - 1];
#ifdef QZ_XCHECK
    int card = 0, k = 1;
#endif
    __device__ __forceinline__ explicit operator bool() const { return p[0] != nullptr; }
    __device__ __forceinline__ void put(size_t i, float v) const {
        QZ_XCK(qz_xck_store(card, k, XS_INK_PUT));
        qz_gp(p[0])[i] = v;
    }
    __device__ __forceinline__ void put4(size_t i, float4 v) const {
        QZ_XCK(qz_xck_store(card, k, XS_INK_PUT4));
        *(float4 *) (qz_gp(p[0]) + i) = v;
    }
};
// qz_xinbox: this card's inbox at one offset, slot stride `slot` floats, card me. add()
// sums own with the peers' values at i in card order: own + peer at two cards (the
// same bits either way round). At four, after the two hops, the pair partner's partial
// sits in slot 0 (even card) or 2 (odd) and the cross partner's pair sum in slot 1, and
// add() gives (p0 + p1) + (p2 + p3), the bits of the one-hop card-order sum.
template <int NC> struct qz_xinbox {
    const float * base;
    size_t slot;
    int me;
    __device__ __forceinline__ float add(float own, size_t i) const {
        if constexpr (NC == 2) {
            return own + __builtin_nontemporal_load(qz_gp(base) + i);
        } else {
            static_assert(NC == 4, "card-order sum for 2 or 4 cards");
            const bool odd = me & 1, hi = me >= 2;
            const float pv = __builtin_nontemporal_load(qz_gp(base) + (odd ? 2 * slot : 0) + i);
            const float sp = odd ? __fadd_rn(pv, own) : __fadd_rn(own, pv);
            const float pc = __builtin_nontemporal_load(qz_gp(base) + slot + i);
            return hi ? __fadd_rn(pc, sp) : __fadd_rn(sp, pc);
        }
    }
};
