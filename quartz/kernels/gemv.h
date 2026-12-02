// T-row int8 GEMV over the Q8_0 planes of quartz/repack.h, with the core and the
// row / slice walkers every decode phase is built from.
#pragma once

#include "kernels/dev.h"

// T-row GEMV core. acc[t][s] = row r0+s (clamped to N-1) . activation row t, with the
// result in lane 0. BUF selects buffer loads, the default for T <= QZ_GEMV_BUF_TMAX;
// plain global loads give the same bits.
#ifndef QZ_GEMV_BUF_TMAX
#define QZ_GEMV_BUF_TMAX 3
#endif
#define QZ_GEMV_INL __forceinline__
// RS > 0 takes rows r0 .. r0 + S/2 - 1 and then r0 + RS .. r0 + RS + S/2 - 1
template <int T, int S, int RS = 0, bool BUF = (T <= QZ_GEMV_BUF_TMAX)> __device__ QZ_GEMV_INL void qz_gemv_core(
        const unsigned char * a_vals, const float * a_scal, int lda, int lsa, int n_u,
        const char * w_vals, const __half * w_scal, int ldw, int lsw, int N, int r0, int lane, float (&acc)[T][S]) {
    #pragma unroll
    for (int t = 0; t < T; t++)
        #pragma unroll
        for (int s = 0; s < S; s++) acc[t][s] = 0.f;
    auto compute = [&](int u, const qz_v4u (&w0)[S], const qz_v4u (&w1)[S], const float (&sw)[S]) {
        #pragma unroll
        for (int t = 0; t < T; t++) {
            const uint4 a0 = *(const uint4 *)(a_vals + (size_t) t * lda + u * 32);
            const uint4 a1 = *(const uint4 *)(a_vals + (size_t) t * lda + u * 32 + 16);
            const float sa = a_scal[(size_t) t * lsa + u];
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
    if constexpr (!BUF) {
        for (int u = lane; u < n_u; u += 64) {
            qz_v4u w0[S], w1[S];
            float sw[S];
            #pragma unroll
            for (int s = 0; s < S; s++) {
                const int r = min(r0 + s + (RS && s >= S / 2 ? RS - S / 2 : 0), N - 1);
                const qz_gu4 * wr = (const qz_gu4 *)(w_vals + (size_t) r * ldw + u * 32);
                w0[s] = wr[0];
                w1[s] = wr[1];
                sw[s] = __half2float(__ushort_as_half(((const qz_gh *) w_scal)[(size_t) r * lsw + u]));
            }
            compute(u, w0, w1, sw);
        }
    } else {
        const int rb = __builtin_amdgcn_readfirstlane(r0);      // wave-uniform: descriptors in SGPRs
        __amdgpu_buffer_rsrc_t rv[S], rs[S];
        #pragma unroll
        for (int s = 0; s < S; s++) {
            const int r = min(rb + s + (RS && s >= S / 2 ? RS - S / 2 : 0), N - 1);
            rv[s] = __builtin_amdgcn_make_buffer_rsrc((void *)(w_vals + (size_t) r * ldw), (short) 0, n_u * 32, 0x00027000);
            rs[s] = __builtin_amdgcn_make_buffer_rsrc((void *)(w_scal + (size_t) r * lsw), (short) 0, n_u * 2, 0x00027000);
        }
        for (int u = lane; u < n_u; u += 64) {
            qz_v4u w0[S], w1[S];
            float sw[S];
            #pragma unroll
            for (int s = 0; s < S; s++) {
                w0[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv[s], u * 32, 0, 0));
                w1[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv[s], u * 32 + 16, 0, 0));
                sw[s] = __half2float(__ushort_as_half(__builtin_amdgcn_raw_buffer_load_b16(rs[s], u * 2, 0, 0)));
            }
            compute(u, w0, w1, sw);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; t++)
        #pragma unroll
        for (int s = 0; s < S; s++)
#ifdef QZ_GEMV_WSUM
            QZ_GEMV_WSUM(acc[t][s]);          // an arch's equivalent wave sum, same lane 0 value
#else
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) acc[t][s] += __shfl_down(acc[t][s], off, 64);
#endif
}

template <int T, int S, int RS = 0> __device__ __forceinline__ void qz_gemv_rows_t(
        const unsigned char * a_vals, const float * a_scal, int K,
        const char * w_vals, const __half * w_scal, int N, int r0, int lane, float (&acc)[T][S]) {
    qz_gemv_core<T, S, RS>(a_vals, a_scal, K, K / 32, K / 32, w_vals, w_scal, K, K / 32, N, r0, lane, acc);
}

// T-row phase GEMV into y, which is [T][N]. off rotates the slab walk
template <int T> __device__ __forceinline__ void qz_gemv_slice_t(
        const unsigned char * a_vals, const float * a_scal, int K,
        const char * w_vals, const __half * w_scal, int N, float * y, int off = 0) {
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int S = 4;
    int g0 = (int) blockIdx.x - off;
    while (g0 < 0) g0 += gridDim.x;      // off may pass the grid when it is under 60
    for (int g = g0; g * (8 * S) < N; g += gridDim.x) {
        const int r0 = g * (8 * S) + wave * S;
        float acc[T][S];
        qz_gemv_rows_t<T, S>(a_vals, a_scal, K, w_vals, w_scal, N, r0, lane, acc);
        if (lane == 0)
            #pragma unroll
            for (int t = 0; t < T; t++)
                #pragma unroll
                for (int s = 0; s < S; s++)
                    if (r0 + s < N) y[(size_t) t * N + r0 + s] = acc[t][s];
    }
}

// qz_gemv_rows_t over n_uh units of a K slice, with pointers at the slice start
template <int T, int S> __device__ __forceinline__ void qz_gemv_rows_tk(
        const unsigned char * a_vals, const float * a_scal, int lda, int n_uh,
        const char * w_vals, const __half * w_scal, int ldw, int N, int r0, int lane, float (&acc)[T][S]) {
    qz_gemv_core<T, S>(a_vals, a_scal, lda, lda / 32, n_uh, w_vals, w_scal, ldw, ldw / 32, N, r0, lane, acc);
}

// ---- T=1 coalesced 16B/lane BIT-EXACT Q8_0 GEMV (gfx906) ----
// Each 64-lane wave reads 1024 contiguous bytes (32 Q8_0 blocks = 16 full 64B cache lines)
// per single buffer_load_dwordx4: even lane 2k loads the low 16B of block k, odd lane 2k+1
// loads the high 16B. 1-cycle DPP quad_perm 0xB1 combines the exact int32 dot halves;
// even/odd chunks accumulate into acc_lo/acc_hi and reduce across even lanes in the exact
// baseline 64-lane FP tree order (bitwise identical to qz_gemv_core<1, S>).
template <class P> __device__ __forceinline__ P qz_sptr(P p) {
    const unsigned long long a = (unsigned long long) p;
    const unsigned int lo = (unsigned int) __builtin_amdgcn_readfirstlane((unsigned int) a);
    const unsigned int hi = (unsigned int) __builtin_amdgcn_readfirstlane((unsigned int) (a >> 32));
    return (P) (((unsigned long long) hi << 32) | lo);
}

__device__ __forceinline__ float qz_wsum_even32_exact(float x) {
    x += __shfl_xor(x, 32, 64);
    x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));   // xor 16
    x += qz_dpp<0x128>(x);   // row_ror:8
    x += qz_dpp<0x124>(x);   // row_ror:4
    x += qz_dpp<0x4E>(x);    // quad_perm [2,3,0,1]
    return x;
}

template <int K_C, int C0, int NG, int AUX>
__device__ __forceinline__ void qz_coal16_grp(
        const unsigned char * lq, const float * ls,
        const __amdgpu_buffer_rsrc_t rv, const __amdgpu_buffer_rsrc_t rs,
        int lane, int k32, float & acc_lo, float & acc_hi) {
    constexpr int NU = K_C / 32;
    constexpr int NC = (NU + 31) / 32;
    qz_v4u w[NG];
    unsigned short sh[NG];
    #pragma unroll
    for (int ci = 0; ci < NG; ci++) {
        const int c = C0 + ci;
        const unsigned int voff = (unsigned int)(c * 1024 + lane * 16);
        const unsigned int soff = (unsigned int)((c * 32 + k32) * 2);
        w[ci]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, AUX));
        sh[ci] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, AUX);
    }
    // Pin all NG loads ahead of the first DOT4 so LLVM keeps all NG chunks in flight
    asm volatile ("" : "+v"(w[0].x) : "v"(w[NG - 1].w), "v"(sh[NG - 1]));
    #pragma unroll
    for (int ci = 0; ci < NG; ci++) {
        const int c = C0 + ci;
        const int byte_off = c * 1024 + lane * 16;
        const int safe_off = (c < NC - 1 || (NU % 32 == 0)) ? byte_off : min(byte_off, K_C - 16);
        const uint4 a = *(const uint4 *)(lq + safe_off);
        const float sa = ls[c * 32 + k32];
        int d = 0;
        DOT4(d, w[ci].x, a.x);
        DOT4(d, w[ci].y, a.y);
        DOT4(d, w[ci].z, a.z);
        DOT4(d, w[ci].w, a.w);
        d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
        const float term = (float) d * __half2float(__ushort_as_half(sh[ci])) * sa;
        if ((c & 1) == 0) acc_lo += term;
        else              acc_hi += term;
    }
}

// Single-row T=1 coalesced GEMV for compile-time K_C. Requires ls padded with 0.f up to
// ((K_C/32 + 31) / 32) * 32 elements when (K_C/32) % 32 != 0. Result valid in lane 0.
template <int K_C, int AUX = 3>
__device__ __forceinline__ float qz_gemv_coal16_t1(
        const unsigned char * lq, const float * ls,
        const char * wv, const __half * ws, int N, int r, int lane) {
    constexpr int NU = K_C / 32;
    constexpr int NC = (NU + 31) / 32;
    const int k32 = lane >> 1;
    const int rb = __builtin_amdgcn_readfirstlane(min(r, N - 1));
    const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc(
            (void *)(qz_sptr(wv) + (size_t) rb * K_C), (short) 0, K_C, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *)(qz_sptr(ws) + (size_t) rb * NU), (short) 0, NU * 2, 0x00027000);
    float acc_lo = 0.f, acc_hi = 0.f;
    if constexpr (NC <= 5) {
        qz_coal16_grp<K_C, 0, NC, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
    } else if constexpr (NC == 9) {
        qz_coal16_grp<K_C, 0, 3, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
        qz_coal16_grp<K_C, 3, 3, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
        qz_coal16_grp<K_C, 6, 3, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
    } else if constexpr (NC == 10) {
        qz_coal16_grp<K_C, 0, 5, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
        qz_coal16_grp<K_C, 5, 5, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
    } else {
        static_assert(NC <= 5 || NC == 9 || NC == 10, "unsupported K_C for qz_gemv_coal16_t1");
    }
    return qz_wsum_even32_exact(acc_lo + acc_hi);
}

// T=1 slice GEMV using 8-row slabs (1 row/wave, S=1) and coalesced 16B/lane loads.
template <int K_C, int AUX = 3>
__device__ __forceinline__ void qz_gemv_slice_t1_c16(
        const unsigned char * a_vals, const float * a_scal,
        const char * w_vals, const __half * w_scal, int N, float * y, int off = 0) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const char * wv = qz_sptr(w_vals);
    const __half * ws = qz_sptr(w_scal);
    int g0 = (int) blockIdx.x - off;
    while (g0 < 0) g0 += gridDim.x;
    for (int g = g0; g * 8 < N; g += gridDim.x) {
        const int r = g * 8 + wave;
        const float acc = qz_gemv_coal16_t1<K_C, AUX>(a_vals, a_scal, wv, ws, N, r, lane);
        if (lane == 0 && r < N) y[r] = acc;
    }
}

// ---- Multi-row (T=2,3,4) coalesced 16B/lane BIT-EXACT Q8_0 GEMV (gfx906) ----
// Loads each weight row once via raw_buffer_load_b128 (1024 contiguous bytes = 16 cache lines)
// and dots it against all T activation rows from LDS. Exact 64-lane FP reduction order.
template <int T, int K_C, int LDA, int LSA, int C0, int NG, int AUX>
__device__ __forceinline__ void qz_coal16_grp_t(
        const unsigned char * lq, const float * ls,
        const __amdgpu_buffer_rsrc_t rv, const __amdgpu_buffer_rsrc_t rs,
        int lane, int k32, float (&acc_lo)[T], float (&acc_hi)[T]) {
    constexpr int NU = K_C / 32;
    constexpr int NC = (NU + 31) / 32;
    qz_v4u w[NG];
    unsigned short sh[NG];
    #pragma unroll
    for (int ci = 0; ci < NG; ci++) {
        const int c = C0 + ci;
        const unsigned int voff = (unsigned int)(c * 1024 + lane * 16);
        const unsigned int soff = (unsigned int)((c * 32 + k32) * 2);
        w[ci]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, AUX));
        sh[ci] = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, AUX);
    }
    asm volatile ("" : "+v"(w[0].x) : "v"(w[NG - 1].w), "v"(sh[NG - 1]));
    #pragma unroll
    for (int ci = 0; ci < NG; ci++) {
        const int c = C0 + ci;
        const int byte_off = c * 1024 + lane * 16;
        const int safe_off = (c < NC - 1 || (NU % 32 == 0)) ? byte_off : min(byte_off, K_C - 16);
        const float sw = __half2float(__ushort_as_half(sh[ci]));
        #pragma unroll
        for (int t = 0; t < T; t++) {
            const uint4 a = *(const uint4 *)(lq + (size_t) t * LDA + safe_off);
            const float sa = ls[(size_t) t * LSA + c * 32 + k32];
            int d = 0;
            DOT4(d, w[ci].x, a.x);
            DOT4(d, w[ci].y, a.y);
            DOT4(d, w[ci].z, a.z);
            DOT4(d, w[ci].w, a.w);
            d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
            const float term = (float) d * sw * sa;
            if ((c & 1) == 0) acc_lo[t] += term;
            else              acc_hi[t] += term;
        }
    }
}

template <int T, int K_C, int AUX = 3, int LDA = K_C, int LSA = ((K_C / 32 + 31) / 32) * 32>
__device__ __forceinline__ void qz_gemv_coal16_t(
        const unsigned char * lq, const float * ls,
        const char * wv, const __half * ws, int N, int r, int lane, float (&out)[T]) {
    constexpr int NU = K_C / 32;
    constexpr int NC = (NU + 31) / 32;
    const int k32 = lane >> 1;
    const int rb = __builtin_amdgcn_readfirstlane(min(r, N - 1));
    const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc(
            (void *)(qz_sptr(wv) + (size_t) rb * K_C), (short) 0, K_C, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *)(qz_sptr(ws) + (size_t) rb * NU), (short) 0, NU * 2, 0x00027000);
    float acc_lo[T], acc_hi[T];
    #pragma unroll
    for (int t = 0; t < T; t++) { acc_lo[t] = 0.f; acc_hi[t] = 0.f; }
    if constexpr (NC <= 5) {
        qz_coal16_grp_t<T, K_C, LDA, LSA, 0, NC, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
    } else if constexpr (NC == 9) {
        qz_coal16_grp_t<T, K_C, LDA, LSA, 0, 3, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
        qz_coal16_grp_t<T, K_C, LDA, LSA, 3, 3, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
        qz_coal16_grp_t<T, K_C, LDA, LSA, 6, 3, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
    } else if constexpr (NC == 10) {
        qz_coal16_grp_t<T, K_C, LDA, LSA, 0, 5, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
        qz_coal16_grp_t<T, K_C, LDA, LSA, 5, 5, AUX>(lq, ls, rv, rs, lane, k32, acc_lo, acc_hi);
    } else {
        static_assert(NC <= 5 || NC == 9 || NC == 10, "unsupported K_C for qz_gemv_coal16_t");
    }
    #pragma unroll
    for (int t = 0; t < T; t++) out[t] = qz_wsum_even32_exact(acc_lo[t] + acc_hi[t]);
}

template <int T, int K_C, int AUX = 3>
__device__ __forceinline__ void qz_gemv_slice_t_c16(
        const unsigned char * a_vals, const float * a_scal,
        const char * w_vals, const __half * w_scal, int N, float * y, int off = 0) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const char * wv = qz_sptr(w_vals);
    const __half * ws = qz_sptr(w_scal);
    int g0 = (int) blockIdx.x - off;
    while (g0 < 0) g0 += gridDim.x;
    for (int g = g0; g * 8 < N; g += gridDim.x) {
        const int r = g * 8 + wave;
        float acc[T];
        qz_gemv_coal16_t<T, K_C, AUX>(a_vals, a_scal, wv, ws, N, r, lane, acc);
        if (lane == 0 && r < N)
            #pragma unroll
            for (int t = 0; t < T; t++) y[(size_t) t * N + r] = acc[t];
    }
}
