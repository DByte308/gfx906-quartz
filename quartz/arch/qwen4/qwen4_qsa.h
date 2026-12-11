// QSA over one contiguous sequence. The attention kernels visit dense KV in
// position order and mask out groups the indexer did not select.
#pragma once

constexpr int QSA_POOLS = QSA_SHORT_POOLS;
constexpr int QSA_KEEP = IDX_TOPK / CRATIO;
constexpr int QSA_PF_THREADS = 256;

// 64-row VRAM page indirection (ptab == nullptr -> identity mapping)
__device__ __forceinline__ int q4_phys_row(const int * __restrict__ ptab, int pos) {
    return ptab ? ((ptab[pos >> 6] << 6) | (pos & 63)) : pos;
}
__device__ __forceinline__ int q4_phys_pool(const int * __restrict__ ptab, int pool) {
    return ptab ? ((ptab[pool >> 4] << 4) | (pool & 15)) : pool;
}

struct qsa_layer {
    const float * wq = nullptr;
    const float * wk = nullptr;
    const uint16_t * wq_bf16 = nullptr;
    const uint16_t * wk_bf16 = nullptr;
    const float * qnorm = nullptr;
    const float * knorm = nullptr;
    __half * raw = nullptr;      // [context][IDXD], before normalization and RoPE
    __half * pooled = nullptr;   // [context / CRATIO][IDXD], complete groups only
};

__global__ void qsa_bf16_to_float(const uint16_t * in, float * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}

// One wave handles a 128-channel head. The three positions are the M-RoPE (t, y, x) of the
// row's first member (a pool) or of the row itself (a query); text rows pass one value three
// times, which keeps the text-only arithmetic bit-identical.
__device__ __forceinline__ float2 qsa_norm_rope(float lo, float hi, const float * norm,
                                               int pt, int py, int px, float base, float eps) {
    const int lane = threadIdx.x & 63;
    const float inv = 1.f / sqrtf(qr_wsum(lo * lo + hi * hi) / IDXD + eps);
    lo = lo * inv * norm[lane];
    hi = hi * inv * norm[lane + 64];
    const float other = __shfl_xor(lo, ROPE / 2, 64);
    if (lane < ROPE) {
        const int i = lane % (ROPE / 2);
        const int ax = i % 3 == 0 ? pt : (i % 3 == 1 ? py : px);
        const float theta = (float) ax * powf(base, -2.f * i / ROPE);
        const float c = cosf(theta), s = sinf(theta);
        lo = lane < ROPE / 2 ? lo * c - other * s : other * s + lo * c;
    }
    return make_float2(lo, hi);
}

__device__ __forceinline__ void qsa_pool(const qsa_layer & layer, int pool,
                                         int pt, int py, int px, float base, float eps,
                                         const int * ptab = nullptr) {
    const int lane = threadIdx.x & 63;
    const int pp = q4_phys_pool(ptab, pool);
    const __half * raw = layer.raw + (size_t) pp * CRATIO * IDXD;
    float lo = 0.f, hi = 0.f;
    #pragma unroll
    for (int j = 0; j < CRATIO; ++j) {
        lo += __half2float(raw[j * IDXD + lane]);
        hi += __half2float(raw[j * IDXD + lane + 64]);
    }
    // a pooled key is rotated to the M-RoPE position of its first member, as llama.cpp's
    // new_pool_pos does
    const float2 key = qsa_norm_rope(lo / CRATIO, hi / CRATIO, layer.knorm, pt, py, px, base, eps);
    __half * dst = layer.pooled + (size_t) pp * IDXD;
    dst[lane] = __float2half(key.x);
    dst[lane + 64] = __float2half(key.y);
}

__device__ __forceinline__ void qsa_query(float * q, const float * norm,
                                          int pt, int py, int px, float base, float eps) {
    const int lane = threadIdx.x & 63;
    const float2 v = qsa_norm_rope(q[lane], q[lane + 64], norm, pt, py, px, base, eps);
    q[lane] = v.x;
    q[lane + 64] = v.y;
}

__device__ __forceinline__ void qsa_scores(const __half * pooled, const float * q, float * scores,
                                           int complete, int worker, int workers,
                                           const int * ptab = nullptr) {
    const int lane = threadIdx.x & 63;
    float lo[NIDX], hi[NIDX];
    #pragma unroll
    for (int h = 0; h < NIDX; ++h) {
        lo[h] = q[h * IDXD + lane];
        hi[h] = q[h * IDXD + lane + 64];
    }
    for (int p = worker; p < complete; p += workers) {
        const __half * key = pooled + (size_t) q4_phys_pool(ptab, p) * IDXD;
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

// At long context score in tiles, then select an exact global cutoff. A 50-bit
// key orders nonnegative float scores first and earlier pool positions second.
// Only the cutoff is needed because the flash kernels consume a keep mask.
constexpr int QSA_SCORE_TILE = 512;
constexpr int QSA_POOL_BITS = 18;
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
// When `list != nullptr`, also compacts the kept pool indices in ascending order
// in the same coalesced pass (avoiding a separate uncoalesced scan of `keep`).
template <int THREADS>
__device__ __forceinline__ void qsa_keep_score_ties(const float * scores, uint8_t * keep, int complete,
                                                   qsa_radix_storage<THREADS> & work,
                                                   int * list = nullptr, bool all_ties = false) {
    // Count ties in contiguous tiles with coalesced reads. Only the tile
    // containing the last kept tie needs a per-lane prefix count.
    constexpr int MAX_TILES = (QSA_MAXCTX / CRATIO + THREADS - 1) / THREADS;
    static_assert(MAX_TILES + 1 + (THREADS / 64) <= (THREADS / 64) * 256 && THREADS >= 128);
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const unsigned int cutoff = (unsigned int) work.cutoff;
    const int tiles = (complete + THREADS - 1) / THREADS;
    int tie_tile = tiles, tie_rank = 0, rank = 0;
    if (!all_ties) {
        unsigned int * tile_cnt = &work.hist[0][0];
        unsigned int * wave_cnt = tile_cnt + MAX_TILES + 1;
        for (int tile = tid; tile < tiles; tile += THREADS) tile_cnt[tile] = 0u;
        __syncthreads();
        for (int tile = 0; tile < tiles; ++tile) {
            const int p = tile * THREADS + tid;
            const unsigned long long tied = __ballot(p < complete && __float_as_uint(scores[p]) == cutoff);
            if (lane == 0) atomicAdd(&tile_cnt[tile], __popcll(tied));
        }
        __syncthreads();
        if (tid == 0) {
            int tile = 0, rk = work.rank;
            while (rk > (int) tile_cnt[tile]) rk -= tile_cnt[tile++];
            tile_cnt[MAX_TILES] = tile;
            work.rank = rk;
        }
        __syncthreads();
        tie_tile = tile_cnt[MAX_TILES];
        const int p0 = tie_tile * THREADS + tid;
        const unsigned long long tied = __ballot(p0 < complete && __float_as_uint(scores[p0]) == cutoff);
        if (lane == 0) wave_cnt[wave] = __popcll(tied);
        __syncthreads();
        tie_rank = __popcll(tied & ((1ull << lane) - 1)) + 1;
        for (int w = 0; w < wave; ++w) tie_rank += wave_cnt[w];
        rank = work.rank;
    }
    if (list) __syncthreads();
    int base_off = 0;
    for (int t_idx = 0; t_idx < tiles; ++t_idx) {
        const int p = t_idx * THREADS + tid;
        bool k = false;
        if (p < complete) {
            const unsigned int score = __float_as_uint(scores[p]);
            k = all_ties ? (score >= cutoff)
                         : (score > cutoff || (score == cutoff && (t_idx < tie_tile || (t_idx == tie_tile && tie_rank <= rank))));
            if (keep) keep[p] = k;
        }
        if (list) {
            const unsigned long long kmask = __ballot(k);
            if (lane == 0) work.hist[0][wave] = __popcll(kmask);
            __syncthreads();
            int wave_off = 0, tile_tot = 0;
            #pragma unroll
            for (int w = 0; w < THREADS / 64; ++w) {
                const int wc = (int) work.hist[0][w];
                if (w < wave) wave_off += wc;
                tile_tot += wc;
            }
            if (k) {
                const int lane_off = __popcll(kmask & ((1ull << lane) - 1));
                list[1 + base_off + wave_off + lane_off] = p;
            }
            base_off += tile_tot;
            __syncthreads();
        }
    }
    if (list && tid == 0) list[0] = base_off;
}

template <int THREADS, bool SCORE_ONLY = false>
__device__ __forceinline__ void qsa_select_large(const float * scores, uint8_t * keep, int complete,
                                                 qsa_radix_storage<THREADS> & work, int * list = nullptr) {
    const int tid = threadIdx.x, wave = tid >> 6;
    if (tid == 0) {
        work.cutoff = 0;
        work.rank = QSA_KEEP;
    }
    __syncthreads();
    for (int shift = SCORE_ONLY ? 24 : 48; shift >= 0; shift -= 8) {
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
            work.cutoff |= uint64_t(bin) << shift;
            const bool exact = (rank == (int) work.hist[0][bin]);
            work.rank = exact ? 0 : rank;
            if constexpr (SCORE_ONLY) {
                if (exact || shift == 0) work.hist[1][0] = exact ? 1u : 0u;
            }
        }
        __syncthreads();
        if (work.rank == 0) break;
    }
    if constexpr (SCORE_ONLY) {
        const bool all_ties = work.hist[1][0] != 0;
        __syncthreads();
        qsa_keep_score_ties<THREADS>(scores, keep, complete, work, list, all_ties);
    } else {
        for (int p = tid; p < complete; p += THREADS)
            keep[p] = qsa_key(scores, p) >= work.cutoff;
    }
}

// Fast 2-pass top-512 selector + ascending list compaction for 512-thread blocks (V8_T sparse gather).
// Pass 1: 12-bit top-of-float histogram (4096 bins in 16 KB LDS) + parallel 512-thread cutoff scan.
// Pass 2: single coalesced pass collecting `above` pools (> cutoff_hi) and `cand` pools (== cutoff_hi) in ascending order.
// LDS: 3-pass radix on <= 2048 candidates + 512-element bitonic sort -> single coalesced write to `list`.
// Falls back to `qsa_select_large<512, true>` if > 2048 pools fall into the cutoff bin.
constexpr int QSA_FAST12_MAX_CAND = 2048;
struct qsa_fast12_storage {
    union {
        uint32_t hist[4096];
        struct {
            uint32_t cand_u[QSA_FAST12_MAX_CAND];
            int      cand_p[QSA_FAST12_MAX_CAND];
        } c;
        qsa_radix_storage<512> fallback;
    } u;
    int      above_p[QSA_KEEP];
    uint32_t h256[256];
    uint32_t wtot[8];
    uint32_t cutoff_hi;
    int      above;
    int      in_bin;
    uint32_t cutoff_u;
    int      rank;
    int      all_ties;
};

__device__ __forceinline__ void qsa_select_fast12(const float * scores, uint8_t * keep, int complete,
                                                  qsa_fast12_storage & sm, int * list) {
    static_assert(QSA_KEEP == 512);
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;

    // Pass 1: 12-bit histogram over non-negative float scores (bits [30:19]).
    for (int b = tid; b < 4096; b += 512) sm.u.hist[b] = 0u;
    __syncthreads();
    for (int p = tid; p < complete; p += 512) {
        const uint32_t bin = __float_as_uint(scores[p]) >> 19;
        const uint32_t common = __builtin_amdgcn_readfirstlane(bin);
        const unsigned long long same = __ballot(bin == common);
        if (bin != common)
            atomicAdd(&sm.u.hist[bin], 1u);
        else if (lane == __ffsll(same) - 1)
            atomicAdd(&sm.u.hist[common], __popcll(same));
    }
    __syncthreads();

    // Parallel descending prefix sum over 4096 bins (8 bins per thread).
    const int chunk_base = (511 - tid) * 8;
    int s = 0;
    #pragma unroll
    for (int k = 7; k >= 0; --k) s += (int) sm.u.hist[chunk_base + k];
    int x = s;
    #pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const int y = __shfl_up(x, o, 64);
        if (lane >= o) x += y;
    }
    if (lane == 63) sm.wtot[wave] = (uint32_t) x;
    __syncthreads();
    int w_off = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < wave) w_off += (int) sm.wtot[w];
    const int incl = w_off + x;
    const int excl = incl - s;
    if (excl < QSA_KEEP && incl >= QSA_KEEP) {
        int acc = excl;
        for (int k = 7; k >= 0; --k) {
            const int b = chunk_base + k;
            const int c = (int) sm.u.hist[b];
            if (acc + c >= QSA_KEEP) {
                sm.cutoff_hi = (uint32_t) b;
                sm.above = acc;
                sm.in_bin = c;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();

    const uint32_t cutoff_hi = sm.cutoff_hi;
    const int above = sm.above;
    const int in_bin = sm.in_bin;
    if (in_bin > QSA_FAST12_MAX_CAND) {
        qsa_select_large<512, true>(scores, keep, complete, sm.u.fallback, list);
        return;
    }

    // Pass 2: single coalesced tile scan to collect above_p[] and cand_u[]/cand_p[] in ascending p order.
    const bool take_all_bin = (above + in_bin == QSA_KEEP);
    const int tiles = (complete + 511) >> 9;
    int a_base = 0, c_base = 0;
    for (int t_idx = 0; t_idx < tiles; ++t_idx) {
        const int p = t_idx * 512 + tid;
        uint32_t u = 0u;
        bool is_a = false, is_c = false;
        if (p < complete) {
            u = __float_as_uint(scores[p]);
            const uint32_t bin = u >> 19;
            is_a = take_all_bin ? (bin >= cutoff_hi) : (bin > cutoff_hi);
            is_c = !take_all_bin && (bin == cutoff_hi);
        }
        const unsigned long long am = __ballot(is_a);
        const unsigned long long cm = __ballot(is_c);
        if (lane == 0) sm.wtot[wave] = (uint32_t) __popcll(am) | ((uint32_t) __popcll(cm) << 16);
        __syncthreads();
        int aw_off = 0, a_tot = 0, cw_off = 0, c_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t pk = sm.wtot[w];
            const int ac = (int) (pk & 0xffffu), cc = (int) (pk >> 16);
            if (w < wave) { aw_off += ac; cw_off += cc; }
            a_tot += ac; c_tot += cc;
        }
        const unsigned long long lmask = (1ull << lane) - 1ull;
        if (is_a) sm.above_p[a_base + aw_off + __popcll(am & lmask)] = p;
        if (is_c) {
            const int idx = c_base + cw_off + __popcll(cm & lmask);
            sm.u.c.cand_u[idx] = u;
            sm.u.c.cand_p[idx] = p;
        }
        a_base += a_tot;
        c_base += c_tot;
        __syncthreads();
    }

    if (take_all_bin) {
        // above_p[0..511] is already in strictly ascending order!
        list[1 + tid] = sm.above_p[tid];
        if (tid == 0) list[0] = QSA_KEEP;
        return;
    }

    // LDS 3-pass radix on the <= 2048 candidates (bits [18:11], [10:3], [2:0]).
    if (tid == 0) {
        sm.cutoff_u = cutoff_hi << 19;
        sm.rank = QSA_KEEP - above;
        sm.all_ties = 0;
    }
    __syncthreads();
    constexpr int shifts[3] = {11, 3, 0};
    constexpr int pshifts[3] = {19, 11, 3};
    constexpr int nbins_a[3] = {256, 256, 8};
    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass], psh = pshifts[pass], nb = nbins_a[pass];
        if (tid < nb) sm.h256[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = sm.cutoff_u >> psh;
        const int rk = sm.rank;
        for (int i = tid; i < in_bin; i += 512) {
            const uint32_t u = sm.u.c.cand_u[i];
            if ((u >> psh) == prefix) atomicAdd(&sm.h256[(u >> sh) & (nb - 1)], 1u);
        }
        __syncthreads();
        if (tid < 256) {
            const int b = nb - 1 - tid;
            const int c = (tid < nb) ? (int) sm.h256[b] : 0;
            int cx = c;
            #pragma unroll
            for (int o = 1; o < 64; o <<= 1) {
                const int y = __shfl_up(cx, o, 64);
                if (lane >= o) cx += y;
            }
            if (lane == 63) sm.wtot[wave] = (uint32_t) cx;
            __syncthreads();
            int wo = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) if (w < wave) wo += (int) sm.wtot[w];
            const int ci = wo + cx, ce = ci - c;
            if (tid < nb && ce < rk && ci >= rk) {
                sm.cutoff_u |= ((uint32_t) b) << sh;
                sm.rank = rk - ce;
                if (pass == 2) sm.all_ties = (rk - ce == c) ? 1 : 0;
            }
        } else {
            __syncthreads();
        }
        __syncthreads();
    }

    // Append the winning (QSA_KEEP - above) candidates into sm.above_p[above..511].
    const uint32_t cutoff_u = sm.cutoff_u;
    const int rk = sm.rank;
    const bool all_ties = sm.all_ties != 0;
    const int c_tiles = (in_bin + 511) >> 9;
    int out_base = above, tie_base = 0;
    for (int ct = 0; ct < c_tiles; ++ct) {
        const int i = ct * 512 + tid;
        bool is_gt = false, is_eq = false;
        if (i < in_bin) {
            const uint32_t u = sm.u.c.cand_u[i];
            is_gt = u > cutoff_u;
            is_eq = (u == cutoff_u);
        }
        bool keep_c = false;
        if (all_ties) {
            keep_c = is_gt || is_eq;
        } else {
            const unsigned long long em = __ballot(is_eq);
            if (lane == 0) sm.wtot[wave] = (uint32_t) __popcll(em);
            __syncthreads();
            int ew_off = 0, e_tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int ec = (int) sm.wtot[w];
                if (w < wave) ew_off += ec;
                e_tot += ec;
            }
            const int tie_idx = tie_base + ew_off + __popcll(em & ((1ull << lane) - 1ull));
            keep_c = is_gt || (is_eq && tie_idx < rk);
            tie_base += e_tot;
            __syncthreads();
        }
        const unsigned long long km = __ballot(keep_c);
        if (lane == 0) sm.wtot[wave] = (uint32_t) __popcll(km);
        __syncthreads();
        int kw_off = 0, k_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int kc = (int) sm.wtot[w];
            if (w < wave) kw_off += kc;
            k_tot += kc;
        }
        if (keep_c) sm.above_p[out_base + kw_off + __popcll(km & ((1ull << lane) - 1ull))] = sm.u.c.cand_p[i];
        out_base += k_tot;
        __syncthreads();
    }

    // Both sm.above_p[0..above-1] and sm.above_p[above..511] are strictly ascending
    // with distinct pool indices. Merge via parallel binary search (1 barrier vs 45).
    const int val = sm.above_p[tid];
    int lo, hi, base_idx;
    if (tid < above) {
        lo = above; hi = QSA_KEEP; base_idx = tid;
    } else {
        lo = 0; hi = above; base_idx = tid - above;
    }
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (sm.above_p[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    const int dst = base_idx + (tid < above ? (lo - above) : lo);
    sm.u.c.cand_p[dst] = val;
    __syncthreads();
    list[1 + tid] = sm.u.c.cand_p[tid];
    if (tid == 0) list[0] = QSA_KEEP;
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

// The prefill scores for a tile of rows at once. A per-row scorer spends one wave-wide sum per
// (row, pool, head); here each 8-lane group owns one pool at a time and lane c keeps the rows'
// query channels c + 8 m and 64 + c + 8 m in registers. The in-lane tree
// ((m0+m4)+(m2+m6))+((m1+m5)+(m3+m7)) followed by xor 4 / 2 / 1 exchanges adds the 64 per-lane
// terms in qr_wsum's order (xor 32 down to 1), each term is fma(q_lo, k_lo, k_hi * q_hi) as
// qsa_scores compiles, and heads add in order from 0: the scores are bit-identical.
// One query row per wave keeps two waves resident per SIMD on gfx906.
constexpr int QSG_ROWS = 1, QSG_WAVES = 8, QSG_SUB = 64, QSG_PAD = 24;
__global__ void __launch_bounds__(512, 1) qsa_score_gemm(const __half * __restrict__ pooled, const float * __restrict__ q,
                                                      float * __restrict__ scores, int first_pos, int stride, int nrows,
                                                      const int * __restrict__ ptab = nullptr) {
    __shared__ __attribute__((aligned(16))) __half ks[QSG_SUB][8][QSG_PAD];   // [pool][c][lo m 0..7 | hi m 0..7]
    const int t = threadIdx.x, w = t >> 6, lane = t & 63, c = lane & 7, slot = lane >> 3;
    const int rb = blockIdx.x * QSG_ROWS * QSG_WAVES, row0 = rb + w * QSG_ROWS;
    const int last_row = min(rb + QSG_ROWS * QSG_WAVES, nrows) - 1;
    const int first = blockIdx.y * QSA_SCORE_TILE;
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
    const int pl0 = t >> 4, pl1 = pl0 + 32;
    const int e0 = (t & 15) * 8, mm = (e0 & 63) >> 3, off = e0 >= 64 ? 8 : 0;
    auto prefetch = [&](int base, uint4 & v0, uint4 & v1) {
        const int pp0 = base + pl0, pp1 = base + pl1;
        v0 = pp0 < end ? *(const uint4 *) (pooled + (size_t) q4_phys_pool(ptab, pp0) * IDXD + e0) : make_uint4(0, 0, 0, 0);
        v1 = pp1 < end ? *(const uint4 *) (pooled + (size_t) q4_phys_pool(ptab, pp1) * IDXD + e0) : make_uint4(0, 0, 0, 0);
    };
    uint4 pv0, pv1;
    prefetch(first, pv0, pv1);
    for (int base = first; base < end; base += QSG_SUB) {
        const __half * hv0 = (const __half *) &pv0, * hv1 = (const __half *) &pv1;
        #pragma unroll
        for (int cc = 0; cc < 8; ++cc) {
            ks[pl0][cc][off + mm] = hv0[cc];
            ks[pl1][cc][off + mm] = hv1[cc];
        }
        __syncthreads();
        if (base + QSG_SUB < end) prefetch(base + QSG_SUB, pv0, pv1);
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
        if (base + QSG_SUB < end) __syncthreads();
    }
}

__global__ void qsa_mask_large(const float * scores, uint8_t * keep, int first_pos, int stride) {
    __shared__ qsa_radix_storage<QSA_PF_THREADS> work;
    const int row = blockIdx.x;
    const size_t offset = (size_t) row * stride;
    qsa_select_large<QSA_PF_THREADS>(scores + offset, keep + offset,
                                      (first_pos + row + 1) / CRATIO, work);
}

// Fast 2-pass 12-bit radix select emitting sorted glist directly for p4_flash_gather
// (replaces 8-pass qsa_mask_large + uncoalesced k4_qsa_compact_rows; bit-exact).
__global__ void __launch_bounds__(512) qsa_select_gather_rows(
        const float * scores, int * glist, int first_pos, int stride) {
    __shared__ qsa_fast12_storage work;
    const int row = blockIdx.x;
    const int complete = (first_pos + row + 1) / CRATIO;
    int * out = glist + (size_t) row * (QSA_KEEP + 1);
    if (complete <= QSA_KEEP) {
        if (threadIdx.x == 0) out[0] = complete;
        if (threadIdx.x < complete) out[1 + threadIdx.x] = threadIdx.x;
        return;
    }
    qsa_select_fast12(scores + (size_t) row * stride, nullptr, complete, work, out);
}

__global__ void qsa_store_raw(const float * from, __half * raw, int count,
                              int first_pos = 0, const int * ptab = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int row = i / IDXD, col = i % IDXD;
        const int pr = q4_phys_row(ptab, first_pos + row);
        raw[(size_t) pr * IDXD + col] = __float2half(from[i]);
    }
}

__global__ void qsa_pool_rows(qsa_layer layer, int first, const int * rope3, float base, float eps,
                              const int * ptab = nullptr) {
    const int pool = first + blockIdx.x, j = pool * CRATIO;
    if (rope3) qsa_pool(layer, pool, rope3[3 * j], rope3[3 * j + 1], rope3[3 * j + 2], base, eps, ptab);
    else qsa_pool(layer, pool, j, j, j, base, eps, ptab);
}

__global__ void qsa_query_rows(float * query, const float * norm, int first_pos, const int * rope3, float base, float eps) {
    const int row = blockIdx.x, head = threadIdx.x >> 6, j = first_pos + row;
    if (rope3) qsa_query(query + ((size_t) row * NIDX + head) * IDXD, norm, rope3[3 * j], rope3[3 * j + 1], rope3[3 * j + 2], base, eps);
    else qsa_query(query + ((size_t) row * NIDX + head) * IDXD, norm, j, j, j, base, eps);
}

__global__ void qsa_mask_rows(const __half * pooled, const float * q, uint8_t * keep,
                              int first_pos, int stride, const int * ptab = nullptr) {
    __shared__ float scores[QSA_POOLS];
    __shared__ qsa_sort<QSA_PF_THREADS>::storage_type sorting;
    const int row = blockIdx.x, complete = (first_pos + row + 1) / CRATIO;
    qsa_scores(pooled, q + (size_t) row * NIDX * IDXD, scores, complete, threadIdx.x >> 6, QSA_PF_THREADS / 64, ptab);
    __syncthreads();
    qsa_select<QSA_PF_THREADS>(scores, keep + (size_t) row * stride, complete, sorting);
}
