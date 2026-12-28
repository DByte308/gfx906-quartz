// Exact per-row top-K of the lm_head logits by radix select, for the sampled verify.
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>

// ---- sampled verify, temperature > 0: the exact per-row top-K of the lm_head
// logits that the cycle leaves in y_head, sampled on the host by qz_engine::sample_row
#define QZ_TOPK 64        // candidates per row, covering top_k 1 .. 64 exactly
#define QZ_TOPK_NB 16     // blocks per row; the host merges NB x TOPK per card
__device__ __forceinline__ unsigned qz_fkey(float v) {   // float order as unsigned order
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// The selection key: -0 and +0 compare equal, as in the host merge.
__device__ __forceinline__ unsigned qz_topk_key(float v) { return qz_fkey(v == 0.f ? 0.f : v); }
// Inclusive block scan of one value per thread (blockDim.x a multiple of the
// wave, at most 1024). Leaves every thread's inclusive sum.
__device__ __forceinline__ unsigned qz_topk_scan(unsigned v, unsigned * totals) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    for (int d = 1; d < warpSize; d *= 2) {
        const unsigned left = __shfl_up(v, d, warpSize);
        if (lane >= d) v += left;
    }
    if (lane == warpSize - 1) totals[wave] = v;
    __syncthreads();
    for (int w = 0; w < wave; w++) v += totals[w];
    return v;
}
// block (b, t) writes the exact top QZ_TOPK of chunk b of row t as logit / id
// pairs, by radix select. The id -1 pads a short chunk. When more logits equal
// the cutoff than fit, the lowest ids are kept, so the set never depends on
// thread arrival order. The order within a block's output is free: the host
// merge sorts by logit, then id.
template<class Row>
__device__ __forceinline__ void qz_topk_block(Row row, int n, int id0, float2 * out) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_need, s_ties;
    __shared__ int s_gt, s_eq;
    __shared__ unsigned s_totals[32];
    const int t = blockIdx.y, b = blockIdx.x;
    const int chunk = (n + gridDim.x - 1) / gridDim.x;
    const int i0 = b * chunk, i1 = min(n, i0 + chunk);
    const int total = max(0, min(QZ_TOPK, i1 - i0));
    float2 * o = out + ((size_t) t * gridDim.x + b) * QZ_TOPK;
    if (threadIdx.x == 0) { s_prefix = 0; s_need = total; s_ties = 0; s_gt = 0; s_eq = 0; }
    __syncthreads();
    for (int d = 3; d >= 0 && total > 0; d--) {
        const int shift = d * 8;
        const unsigned hmask = d == 3 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const unsigned pre = s_prefix;
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const unsigned k = qz_topk_key(row[i]);
            if ((k & hmask) == (pre & hmask)) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned need = s_need;
            unsigned cum = 0;
            int bin = 255;
            for (; bin > 0; bin--) {
                if (cum + hist[bin] >= need) break;
                cum += hist[bin];
            }
            s_need = need - cum;
            s_prefix = pre | ((unsigned) bin << shift);
            s_ties = hist[bin];   // after the last pass: every logit equal to the cutoff
        }
        __syncthreads();
    }
    const unsigned thr = s_prefix;
    const int n_eq = (int) s_need, n_gt = total - n_eq;
    if (s_ties <= (unsigned) n_eq) {
        // Every logit at the cutoff is kept: the set is exact in any order.
        for (int i = i0 + threadIdx.x; i < i1 && total > 0; i += blockDim.x) {
            const float v = row[i];
            const unsigned k = qz_topk_key(v);
            if (k > thr) o[atomicAdd(&s_gt, 1)] = make_float2(v, __int_as_float(id0 + i));
            else if (k == thr) o[n_gt + atomicAdd(&s_eq, 1)] = make_float2(v, __int_as_float(id0 + i));
        }
    } else {
        // More ties than room: keep the lowest ids. Each thread owns a
        // contiguous run of the chunk, and one scan of the packed counts
        // (above the cutoff, at most QZ_TOPK, in the top 7 bits; at it in the
        // low 25) gives every thread its place in id order.
        static_assert(QZ_TOPK < 128, "top-k count in 7 bits");
        const int per = (i1 - i0 + (int) blockDim.x - 1) / (int) blockDim.x;
        const int a = min(i1, i0 + (int) threadIdx.x * per), e = min(i1, a + per);
        unsigned cnt = 0;
        for (int i = a; i < e; i++) {
            const unsigned k = qz_topk_key(row[i]);
            cnt += k > thr ? (1u << 25) : (unsigned) (k == thr);
        }
        const unsigned before = qz_topk_scan(cnt, s_totals) - cnt;
        int gt = (int) (before >> 25), eq = (int) (before & ((1u << 25) - 1));
        for (int i = a; i < e && (gt < n_gt || eq < n_eq); i++) {
            const float v = row[i];
            const unsigned k = qz_topk_key(v);
            if (k > thr) o[gt++] = make_float2(v, __int_as_float(id0 + i));
            else if (k == thr && eq < n_eq) o[n_gt + eq++] = make_float2(v, __int_as_float(id0 + i));
        }
    }
    for (int i = total + threadIdx.x; i < QZ_TOPK; i += blockDim.x) o[i] = make_float2(-INFINITY, __int_as_float(-1));
}
static __global__ void qz_topk_rows(const float * y, int n, int id0, float2 * out) {
    qz_topk_block(y + (size_t) blockIdx.y * n, n, id0, out);
}
#ifdef QZ_XGRAMMAR
// Read through the current mask. The unmasked instantiation still reads a
// plain float pointer. A short set of legal ids leaves padding, never a
// forbidden candidate, even when the cutoff is minus infinity.
struct qz_masked_logits {
    const float * logits;
    const int32_t * bits;
    int id0;
    __device__ bool allows(int id) const { return (unsigned(bits[id / 32]) >> (id % 32)) & 1; }
    __device__ float operator[](int i) const { return allows(id0 + i) ? logits[i] : -INFINITY; }
};
static __global__ void qz_topk_masked(qz_masked_logits row, int n, float2 * out) {
    qz_topk_block(row, n, row.id0, out);
    __syncthreads();
    if (threadIdx.x < QZ_TOPK) {
        float2 & p = out[blockIdx.x * QZ_TOPK + threadIdx.x];
        const int id = __float_as_int(p.y);
        if (id >= 0 && !row.allows(id)) p.y = __int_as_float(-1);
    }
}
#endif
// the same for rows anywhere: row t at rows.p[t]
#define QZ_TOPK_TAB 24
struct qz_topk_tab { const float * p[QZ_TOPK_TAB]; };
static __global__ void qz_topk_rows_tab(qz_topk_tab rows, int n, int id0, float2 * out) {
    qz_topk_block(rows.p[blockIdx.y], n, id0, out);
}
