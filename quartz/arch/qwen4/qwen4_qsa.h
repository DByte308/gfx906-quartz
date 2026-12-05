// QSA over one contiguous sequence. The attention kernels visit dense KV in
// position order and mask out groups the indexer did not select.
#pragma once

constexpr int QSA_POOLS = QSA_SHORT_POOLS;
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

// At long context score in tiles, then select an exact global cutoff. A 48-bit
// key orders nonnegative float scores first and earlier pool positions second.
// Only the cutoff is needed because the flash kernels consume a keep mask.
constexpr int QSA_SCORE_TILE = 512;
constexpr int QSA_POOL_BITS = 16;
constexpr int QSA_LAST_POOL = (1 << QSA_POOL_BITS) - 1;
static_assert(QSA_MAXCTX / CRATIO <= QSA_LAST_POOL + 1);

template <int THREADS> struct qsa_radix_storage {
    unsigned int hist[THREADS / 64][256];
    uint64_t cutoff;
    int rank;
};

__device__ __forceinline__ uint64_t qsa_key(const float * scores, int p) {
    return (uint64_t(__float_as_uint(scores[p])) << QSA_POOL_BITS) | (QSA_LAST_POOL - p);
}

// After the four score bytes, only pools equal to the cutoff need the
// position tie-break. All ties in earlier tiles are kept.
template <int THREADS>
__device__ __forceinline__ void qsa_keep_score_ties(const float * scores, uint8_t * keep, int complete,
                                                   qsa_radix_storage<THREADS> & work) {
    // Count ties in contiguous tiles with coalesced reads. Only the tile
    // containing the last kept tie needs a per-lane prefix count.
    constexpr int MAX_TILES = (QSA_MAXCTX / CRATIO + THREADS - 1) / THREADS;
    static_assert(MAX_TILES * 2 <= 256 && THREADS >= 128);
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const unsigned int cutoff = (unsigned int) work.cutoff;
    const int tiles = (complete + THREADS - 1) / THREADS;
    // Reuse the histogram for per-wave counts and block totals by tile.
    for (int tile = 0; tile < tiles; ++tile) {
        const int p = tile * THREADS + tid;
        const unsigned long long tied = __ballot(p < complete && __float_as_uint(scores[p]) == cutoff);
        if (lane == 0) work.hist[wave][tile] = __popcll(tied);
    }
    __syncthreads();
    if (tid < tiles) {
        unsigned int n = work.hist[0][tid];
        for (int w = 1; w < (THREADS / 64); ++w) n += work.hist[w][tid];
        work.hist[0][MAX_TILES + tid] = n;
    }
    __syncthreads();
    if (tid == 0) {
        int tile = 0, rank = work.rank;
        while (rank > (int) work.hist[0][MAX_TILES + tile]) rank -= work.hist[0][MAX_TILES + tile++];
        work.hist[1][MAX_TILES] = tile;
        work.rank = rank;
    }
    __syncthreads();
    const int tile = work.hist[1][MAX_TILES];
    const int p0 = tile * THREADS + tid;
    const unsigned long long tied = __ballot(p0 < complete && __float_as_uint(scores[p0]) == cutoff);
    int tie_rank = __popcll(tied & ((1ull << lane) - 1)) + 1;
    for (int w = 0; w < wave; ++w) tie_rank += work.hist[w][tile];
    const int rank = work.rank;
    for (int p = tid; p < complete; p += THREADS) {
        const unsigned int score = __float_as_uint(scores[p]);
        keep[p] = score > cutoff || (score == cutoff && (p < tile * THREADS || (p == p0 && tie_rank <= rank)));
    }
}

template <int THREADS, bool SCORE_ONLY = false>
__device__ __forceinline__ void qsa_select_large(const float * scores, uint8_t * keep, int complete,
                                                 qsa_radix_storage<THREADS> & work) {
    const int tid = threadIdx.x, wave = tid >> 6;
    if (tid == 0) {
        work.cutoff = 0;
        work.rank = QSA_KEEP;
    }
    __syncthreads();
    for (int shift = SCORE_ONLY ? 24 : 40; shift >= 0; shift -= 8) {
        for (int bin = tid; bin < THREADS / 64 * 256; bin += THREADS)
            work.hist[bin / 256][bin % 256] = 0;
        __syncthreads();
        using prefix_type = std::conditional_t<SCORE_ONLY, uint32_t, uint64_t>;
        const prefix_type prefix = (prefix_type) (work.cutoff >> (shift + 8));
        for (int p = tid; p < complete; p += THREADS) {
            const uint64_t key = SCORE_ONLY ? __float_as_uint(scores[p]) : qsa_key(scores, p);
            if ((key >> (shift + 8)) == prefix) {
                const unsigned int bin = (key >> shift) & 255;
                if constexpr (SCORE_ONLY) {
                    // Similar scores often share a byte. Use one LDS atomic
                    // for the wave's first bin and count its lanes by ballot.
                    const unsigned int common = __builtin_amdgcn_readfirstlane(bin);
                    const unsigned long long same = __ballot(bin == common);
                    if (bin != common)
                        atomicAdd(&work.hist[wave][bin], 1u);
                    else if ((tid & 63) == __ffsll(same) - 1)
                        atomicAdd(&work.hist[wave][common], __popcll(same));
                } else {
                    atomicAdd(&work.hist[wave][bin], 1u);
                }
            }
        }
        __syncthreads();
        if (tid < 256) {
            unsigned int n = work.hist[0][tid];
            for (int w = 1; w < THREADS / 64; ++w) n += work.hist[w][tid];
            work.hist[0][tid] = n;
        }
        __syncthreads();
        if (tid == 0) {
            int bin = 255, rank = work.rank;
            while (bin > 0 && rank > (int) work.hist[0][bin])
                rank -= work.hist[0][bin--];
            work.rank = rank;
            work.cutoff |= uint64_t(bin) << shift;
        }
        __syncthreads();
    }
    if constexpr (SCORE_ONLY) {
        qsa_keep_score_ties<THREADS>(scores, keep, complete, work);
    } else {
        for (int p = tid; p < complete; p += THREADS)
            keep[p] = qsa_key(scores, p) >= work.cutoff;
    }
}

// Decode: the kept pools in ascending order, list[0] = count, list[1..] = the pools. One block,
// after qsa_select / qsa_select_large have written keep (each thread a contiguous run). With
// NK masks (the MTP verify rows) a pool is listed when any row keeps it.
template <int THREADS, int NK>
__device__ __forceinline__ void qsa_compact_n(const uint8_t * const (&keeps)[NK], int complete, int * list) {
    __shared__ int wtot[THREADS / 64];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int per = (complete + THREADS - 1) / THREADS;
    const int b0 = min(tid * per, complete), b1 = min(b0 + per, complete);
    auto kept = [&](int p) {
        uint8_t k = 0;
        #pragma unroll
        for (int i = 0; i < NK; ++i) k |= keeps[i][p];
        return k != 0;
    };
    int n = 0;
    for (int p = b0; p < b1; ++p) n += kept(p);
    int x = n;
    #pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const int y = __shfl_up(x, o, 64);
        if (lane >= o) x += y;
    }
    if (lane == 63) wtot[wave] = x;
    __syncthreads();
    int off = x - n;
    for (int i = 0; i < wave; ++i) off += wtot[i];
    for (int p = b0; p < b1; ++p)
        if (kept(p)) list[1 + off++] = p;
    if (tid == THREADS - 1) list[0] = off;
    __syncthreads();
}

template <int THREADS>
__device__ __forceinline__ void qsa_compact(const uint8_t * keep, int complete, int * list) {
    const uint8_t * const keeps[1] = {keep};
    qsa_compact_n<THREADS, 1>(keeps, complete, list);
}

__global__ void qsa_score_tiles(const __half * pooled, const float * q, float * scores,
                                int first_pos, int stride) {
    const int row = blockIdx.y;
    const int first = blockIdx.x * QSA_SCORE_TILE;
    const int end = min(first + QSA_SCORE_TILE, (first_pos + row + 1) / CRATIO);
    if (first >= end) return;
    qsa_scores(pooled, q + (size_t) row * NIDX * IDXD, scores + (size_t) row * stride,
               end, first + (threadIdx.x >> 6), QSA_PF_THREADS / 64);
}

// The prefill scores for a tile of rows at once. qsa_score_tiles spends one wave-wide sum per
// (row, pool, head); here each 8-lane group owns one pool at a time and lane c keeps the rows'
// query channels c + 8 m and 64 + c + 8 m in registers. The in-lane tree
// ((m0+m4)+(m2+m6))+((m1+m5)+(m3+m7)) followed by xor 4 / 2 / 1 exchanges adds the 64 per-lane
// terms in qr_wsum's order (xor 32 down to 1), each term is fma(q_lo, k_lo, k_hi * q_hi) as
// qsa_scores compiles, and heads add in order from 0: the scores are bit-identical.
// One query row per wave keeps two waves resident per SIMD on gfx906.
constexpr int QSG_ROWS = 1, QSG_WAVES = 4, QSG_SUB = 64, QSG_PAD = 24;
__global__ void __launch_bounds__(256) qsa_score_gemm(const __half * __restrict__ pooled, const float * __restrict__ q,
                                                      float * __restrict__ scores, int first_pos, int stride, int nrows) {
    __shared__ __attribute__((aligned(16))) __half ks[QSG_SUB][8][QSG_PAD];   // [pool][c][lo m 0..7 | hi m 0..7]
    const int t = threadIdx.x, w = t >> 6, lane = t & 63, c = lane & 7, slot = lane >> 3;
    const int rb = blockIdx.y * QSG_ROWS * QSG_WAVES, row0 = rb + w * QSG_ROWS;
    const int last_row = min(rb + QSG_ROWS * QSG_WAVES, nrows) - 1;
    const int first = blockIdx.x * QSA_SCORE_TILE;
    const int end = min(first + QSA_SCORE_TILE, (first_pos + last_row + 1) / CRATIO);
    if (first >= end) return;
    float qlo[QSG_ROWS][NIDX][8], qhi[QSG_ROWS][NIDX][8];
    int rend[QSG_ROWS];
    #pragma unroll
    for (int r = 0; r < QSG_ROWS; ++r) {
        const int row = row0 + r;
        const bool ok = row < nrows;
        rend[r] = ok ? (first_pos + row + 1) / CRATIO : 0;
        const float * qr = q + (size_t) (ok ? row : 0) * NIDX * IDXD;
        #pragma unroll
        for (int h = 0; h < NIDX; ++h)
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                qlo[r][h][m] = ok ? qr[h * IDXD + c + 8 * m] : 0.f;
                qhi[r][h][m] = ok ? qr[h * IDXD + 64 + c + 8 * m] : 0.f;
            }
    }
    for (int base = first; base < end; base += QSG_SUB) {
        __syncthreads();
        for (int i = t; i < QSG_SUB * (IDXD / 8); i += 256) {
            const int pl = i / (IDXD / 8), e0 = (i % (IDXD / 8)) * 8, pp = base + pl;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (pp < end) v = *(const uint4 *) (pooled + (size_t) pp * IDXD + e0);
            const __half * hv = (const __half *) &v;
            const int m = (e0 & 63) >> 3, off = e0 >= 64 ? 8 : 0;
            #pragma unroll
            for (int cc = 0; cc < 8; ++cc) ks[pl][cc][off + m] = hv[cc];
        }
        __syncthreads();
        const int nsub = min(QSG_SUB, end - base);
        for (int pl = slot; pl < nsub; pl += 8) {
            const uint4 a = *(const uint4 *) &ks[pl][c][0], b = *(const uint4 *) &ks[pl][c][8];
            const __half * ha = (const __half *) &a, * hb = (const __half *) &b;
            float klo[8], khi[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) { klo[m] = __half2float(ha[m]); khi[m] = __half2float(hb[m]); }
            const int pp = base + pl;
            #pragma unroll
            for (int r = 0; r < QSG_ROWS; ++r) {
                float sum = 0.f;
                #pragma unroll
                for (int h = 0; h < NIDX; ++h) {
                    float tt[8];
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) tt[m] = __builtin_fmaf(qlo[r][h][m], klo[m], __fmul_rn(khi[m], qhi[r][h][m]));
                    float x = ((tt[0] + tt[4]) + (tt[2] + tt[6])) + ((tt[1] + tt[5]) + (tt[3] + tt[7]));
                    // The storing lane uses the low quad and its neighbour, so
                    // row_ror:12 supplies the +4 terms without an LDS shuffle.
                    x += qz_dpp<0x12c, false>(x);
                    x += qz_dpp<0x4e, false>(x);
                    x += qz_dpp<0xb1, false>(x);
                    sum += fmaxf(0.f, x);
                }
                if (c == 0 && pp < rend[r]) scores[(size_t) (row0 + r) * stride + pp] = sum;
            }
        }
    }
}

// QZ_QWEN4_SCORECHK: count the scores that differ bitwise between two runs.
__global__ void qsa_score_cmp(const float * a, const float * b, int first_pos, int stride, unsigned int * bad) {
    const int row = blockIdx.x, complete = (first_pos + row + 1) / CRATIO;
    unsigned int n = 0;
    for (int p = threadIdx.x; p < complete; p += blockDim.x)
        n += __float_as_uint(a[(size_t) row * stride + p]) != __float_as_uint(b[(size_t) row * stride + p]);
    if (n) atomicAdd(bad, n);
}

__global__ void qsa_mask_large(const float * scores, uint8_t * keep, int first_pos, int stride) {
    __shared__ qsa_radix_storage<QSA_PF_THREADS> work;
    const int row = blockIdx.x;
    const size_t offset = (size_t) row * stride;
    qsa_select_large<QSA_PF_THREADS>(scores + offset, keep + offset,
                                      (first_pos + row + 1) / CRATIO, work);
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
