// QSA over one contiguous sequence. The attention kernels visit dense KV in
// position order and mask out groups the indexer did not select.
#pragma once

constexpr int QSA_POOLS = QSA_MAXCTX / CRATIO;
constexpr int QSA_KEEP = IDX_TOPK / CRATIO;
constexpr int QSA_PF_THREADS = 256;

struct qsa_layer {
    const float * wq = nullptr;
    const float * wk = nullptr;
    const float * qnorm = nullptr;
    const float * knorm = nullptr;
    __half * raw = nullptr;      // [context][IDXD], before normalization and RoPE
    __half * pooled = nullptr;   // [context / CRATIO][IDXD], complete groups only
};

__global__ void qsa_bf16_to_float(const uint16_t * in, float * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}

// One wave handles a 128-channel head. Text positions share the three M-RoPE axes.
__device__ __forceinline__ float2 qsa_norm_rope(float lo, float hi, const float * norm,
                                               int pos, float base, float eps) {
    const int lane = threadIdx.x & 63;
    const float inv = 1.f / sqrtf(qr_wsum(lo * lo + hi * hi) / IDXD + eps);
    lo = lo * inv * norm[lane];
    hi = hi * inv * norm[lane + 64];
    const float other = __shfl_xor(lo, ROPE / 2, 64);
    if (lane < ROPE) {
        const int i = lane % (ROPE / 2);
        const float theta = (float) pos * powf(base, -2.f * i / ROPE);
        const float c = cosf(theta), s = sinf(theta);
        lo = lane < ROPE / 2 ? lo * c - other * s : other * s + lo * c;
    }
    return make_float2(lo, hi);
}

__device__ __forceinline__ void qsa_pool(const qsa_layer & layer, int pool, float base, float eps) {
    const int lane = threadIdx.x & 63;
    const __half * raw = layer.raw + (size_t) pool * CRATIO * IDXD;
    float lo = 0.f, hi = 0.f;
    #pragma unroll
    for (int j = 0; j < CRATIO; ++j) {
        lo += __half2float(raw[j * IDXD + lane]);
        hi += __half2float(raw[j * IDXD + lane + 64]);
    }
    const float2 key = qsa_norm_rope(lo / CRATIO, hi / CRATIO, layer.knorm, pool * CRATIO, base, eps);
    __half * dst = layer.pooled + (size_t) pool * IDXD;
    dst[lane] = __float2half(key.x);
    dst[lane + 64] = __float2half(key.y);
}

__device__ __forceinline__ void qsa_query(float * q, const float * norm, int pos, float base, float eps) {
    const int lane = threadIdx.x & 63;
    const float2 v = qsa_norm_rope(q[lane], q[lane + 64], norm, pos, base, eps);
    q[lane] = v.x;
    q[lane + 64] = v.y;
}

__device__ __forceinline__ void qsa_scores(const __half * pooled, const float * q, float * scores,
                                           int complete, int worker, int workers) {
    const int lane = threadIdx.x & 63;
    float lo[NIDX], hi[NIDX];
    #pragma unroll
    for (int h = 0; h < NIDX; ++h) {
        lo[h] = q[h * IDXD + lane];
        hi[h] = q[h * IDXD + lane + 64];
    }
    for (int p = worker; p < complete; p += workers) {
        const __half * key = pooled + (size_t) p * IDXD;
        const float k0 = __half2float(key[lane]), k1 = __half2float(key[lane + 64]);
        float sum = 0.f;
        #pragma unroll
        for (int h = 0; h < NIDX; ++h)
            sum += fmaxf(0.f, qr_wsum(k0 * lo[h] + k1 * hi[h]));
        // The reference divides every score by sqrt(IDXD), a positive constant.
        if (lane == 0) scores[p] = sum;
    }
}

template <int THREADS> using qsa_sort = rocprim::block_radix_sort<uint64_t, THREADS, QSA_POOLS / THREADS>;

template <int THREADS>
__device__ __forceinline__ void qsa_select(const float * scores, uint8_t * keep, int complete,
                                           typename qsa_sort<THREADS>::storage_type & storage) {
    static_assert(QSA_POOLS == 1 << 11);
    constexpr int ITEMS = QSA_POOLS / THREADS;
    uint64_t keys[ITEMS];
    const int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int p = tid * ITEMS + i;
        // Real keys outrank padding, and lower positions win score ties.
        keys[i] = p < complete ? (uint64_t(__float_as_uint(scores[p])) << 12) | (QSA_POOLS - p) : 0;
        if (p < complete) keep[p] = 0;
    }
    qsa_sort<THREADS>().sort_desc(keys, storage, 0, 43);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        if (tid * ITEMS + i < QSA_KEEP)
            keep[QSA_POOLS - (keys[i] & 4095u)] = 1;
    }
}

__global__ void qsa_store_raw(const float * from, __half * raw, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) raw[i] = __float2half(from[i]);
}

__global__ void qsa_pool_rows(qsa_layer layer, int first, float base, float eps) {
    qsa_pool(layer, first + blockIdx.x, base, eps);
}

__global__ void qsa_query_rows(float * query, const float * norm, int first_pos, float base, float eps) {
    const int row = blockIdx.x, head = threadIdx.x >> 6;
    qsa_query(query + ((size_t) row * NIDX + head) * IDXD, norm, first_pos + row, base, eps);
}

__global__ void qsa_mask_rows(const __half * pooled, const float * q, uint8_t * keep,
                              int first_pos, int stride) {
    __shared__ float scores[QSA_POOLS];
    __shared__ qsa_sort<QSA_PF_THREADS>::storage_type sorting;
    const int row = blockIdx.x, complete = (first_pos + row + 1) / CRATIO;
    qsa_scores(pooled, q + (size_t) row * NIDX * IDXD, scores, complete, threadIdx.x >> 6, QSA_PF_THREADS / 64);
    __syncthreads();
    qsa_select<QSA_PF_THREADS>(scores, keep + (size_t) row * stride, complete, sorting);
}
