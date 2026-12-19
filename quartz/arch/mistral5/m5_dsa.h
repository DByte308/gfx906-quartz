// Chunk MQA. Included in namespace m5 after m5_gemm.h. All storage is
// card-local. Only the subsequent output projection feeds an exchange.
#pragma once
#pragma clang fp contract(off)

__global__ void dsa_store(ref_kv cache, int start, const activations * rows) {
    const int t = blockIdx.x, j = threadIdx.x;
    const int row = cache.phys(start+t);
    cache.key[row][j] = __float2half_rn(rows[t].key[j]);
    cache.value[row][j] = __float2half_rn(rows[t].value[j]);
    if (j < IDX_DIM) cache.index[row][j] = __float2half_rn(rows[t].read[j]);
}

// Tiled + prefetched + uint4-vectorized indexer GEMM (32 queries x 128 keys, B=16).
// 256 threads = 16 (M/2) x 16 (N/8). Causal upper-triangle tiles exit early.
// Exact d=0..127 ascending FMA chain, bit-identical to dsa_index<16,64,16>.
template<int BM, int BN>
__global__ void __launch_bounds__(256, 2)
dsa_index_fast(ref_kv cache, const activations * __restrict__ rows, int start, int m, float * __restrict__ scores) {
    static_assert(order::index_prefill == order::kind::serial_fma && order::cpu<order::index_sum>);
    static_assert(IDX_HEADS == 4 && BM == 32 && BN == 128);
    constexpr int B = 16, TM = 2, TN = 8;
    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

    const int first = blockIdx.y * BM;
    const int base = blockIdx.x * BN;
    if (base > start + min(m - 1, first + BM - 1)) return;

    __shared__ float sq[B][BM * 4 + 4]; // 8448 B
    __shared__ float sk[B][BN + 4];     // 8448 B (total = 16896 B)

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 256);
    const int tm = tid >> 4, tn = tid & 15;
    const int krow = tid >> 1, j8 = (tid & 1) << 3;
    const int stride = start + m;

    // A tile spans two independently mapped 64-row pages.
    const int physical = base + krow < stride ? cache.phys(base + krow) : 0;
    float4 pq[2];
    u32x4 pk;

    auto prefetch = [&](int d) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int row4 = idx >> 2, j4 = (idx & 3) << 2;
            const int qrow = first + (row4 >> 2), qh = row4 & 3;
            pq[i] = qrow < m ? *(const float4 *)(rows[qrow].index_query + qh * IDX_DIM + d + j4)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        pk = (base + krow < stride) ? *(const u32x4 *)&cache.index[physical][d + j8]
                                    : u32x4{0, 0, 0, 0};
    };

    auto stage = [&]() {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int row4 = idx >> 2, j4 = (idx & 3) << 2;
            sq[j4 + 0][row4] = pq[i].x;
            sq[j4 + 1][row4] = pq[i].y;
            sq[j4 + 2][row4] = pq[i].z;
            sq[j4 + 3][row4] = pq[i].w;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t w32 = pk[r];
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&w32));
            sk[j8 + r * 2 + 0][krow] = f2.x;
            sk[j8 + r * 2 + 1][krow] = f2.y;
        }
    };

    float acc[TM][TN][4] = {};
    prefetch(0);
    #pragma unroll 1
    for (int d = 0; d < IDX_DIM; d += B) {
        stage();
        __syncthreads();
        if (d + B < IDX_DIM) prefetch(d + B);
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            float qv[TM][4];
            #pragma unroll
            for (int im = 0; im < TM; ++im) {
                const float4 q4 = *(const float4 *)&sq[j][(tm + im * 16) * 4];
                qv[im][0] = q4.x; qv[im][1] = q4.y; qv[im][2] = q4.z; qv[im][3] = q4.w;
            }
            #pragma unroll
            for (int in = 0; in < TN; ++in) {
                const float kv = sk[j][tn + in * 16];
                #pragma unroll
                for (int im = 0; im < TM; ++im)
                    #pragma unroll
                    for (int h = 0; h < 4; ++h)
                        acc[im][in][h] = fmaf(qv[im][h], kv, acc[im][in][h]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < TM; ++im) {
        const int t = first + tm + im * 16;
        if (t >= m) continue;
        const float4 iw = *(const float4 *)rows[t].index_weight;
        const float w[4] = {iw.x, iw.y, iw.z, iw.w};
        #pragma unroll
        for (int in = 0; in < TN; ++in) {
            const int p = base + tn + in * 16;
            if (p <= start + t) {
                float s = 0.f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) s += fmaxf(acc[im][in][h], 0.f) * w[h];
                scores[size_t(t) * stride + p] = s + 0.f;
            }
        }
    }
}

// P0 radix select. Per-wave integer histograms and a descending scan
// refine a one-based rank, most significant byte first.
__device__ __forceinline__ unsigned dsa_cutoff(const float * scores, int n, unsigned & rank) {
    const int tid = threadIdx.x, wave = tid/64, lane = tid%64;
    __shared__ unsigned hist[4][256], carry[4], chosen, remain;
    unsigned prefix = 0, mask = 0;
    rank = INDEX_K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int w = 0; w < 4; ++w) hist[w][tid] = 0;
        __syncthreads();
        for (int p = tid; p < n; p += 256) {
            unsigned key = ref_index_key(scores[p]);
            if ((key & mask) == prefix) atomicAdd(&hist[wave][(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        const unsigned digit = 255-tid;
        unsigned count = 0;
        for (int w = 0; w < 4; ++w) count += hist[w][digit];
        unsigned sum = count;
        for (int step = 1; step < 64; step *= 2) {
            unsigned a = __shfl_up(sum, step, 64);
            if (lane >= step) sum += a;
        }
        if (lane == 63) carry[wave] = sum;
        __syncthreads();
        for (int w = 0; w < wave; ++w) sum += carry[w];
        if (sum >= rank && sum-count < rank) {
            chosen = digit;
            remain = rank-(sum-count);
        }
        __syncthreads();
        prefix |= chosen << shift;
        mask |= 255u << shift;
        rank = remain;
    }
    return prefix;
}

__global__ void dsa_select(const float * scores, int32_t * ids, int start, int stride) {
    const int tid = threadIdx.x, wave = tid/64, lane = tid%64;
    const int n = start + blockIdx.x + 1;
    scores += blockIdx.x * stride;
    ids += blockIdx.x * INDEX_K;
    unsigned rank;
    const unsigned prefix = dsa_cutoff(scores, n, rank);
    // The final rank is the number of ties needed. Two independent
    // position scans can therefore emit both ranges in a single pass.
    __shared__ int counts[2][4];
    int offset[2] = {0, INDEX_K-int(rank)};
    for (int base = 0; base < n; base += 256) {
        const int p = base+tid;
        const unsigned key = p < n ? ref_index_key(scores[p]) : 0;
        const bool emit[2] = {p < n && key > prefix, p < n && key == prefix};
        unsigned long long ballot[2];
        for (int a = 0; a < 2; ++a) {
            ballot[a] = __ballot(emit[a]);
            if (!lane) counts[a][wave] = __popcll(ballot[a]);
        }
        __syncthreads();
        for (int a = 0; a < 2; ++a) {
            int at = offset[a] + __popcll(ballot[a] & ((1ull << lane)-1));
            for (int w = 0; w < 4; ++w) {
                if (w < wave) at += counts[a][w];
                offset[a] += counts[a][w];
            }
            if (emit[a] && at < INDEX_K) ids[at] = p;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void dsa_wave_hist_p0(unsigned * h_wave, unsigned bin) {
    bool active = true;
    while (__any(active)) {
        const unsigned long long am = __ballot(active);
        const int first = __ffsll(am) - 1;
        const unsigned b = __shfl(bin, first, 64);
        const bool match = active && (bin == b);
        const unsigned long long mm = __ballot(match);
        if ((threadIdx.x & 63) == first) h_wave[b] += __popcll(mm);
        if (match) active = false;
    }
}

// 512-thread 3-pass LDS-compacted radix select for long contexts (stride > 8192).
// Pass 0 uses wave-coalesced non-atomic histograms to eliminate exponent-bin contention;
// Pass 1 refines to 16 bits; Pass 2 compacts <= 2048 candidates into LDS and finishes
// the remaining 16 bits + sorted merge without further HBM passes. Exact tie fallback.
__global__ void __launch_bounds__(512, 1)
dsa_select_wide(const float * __restrict__ scores, int32_t * __restrict__ ids, int start, int stride) {
    constexpr int NT = 512, NW = 8;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n = start + blockIdx.x + 1;
    scores += size_t(blockIdx.x) * stride;
    ids += size_t(blockIdx.x) * INDEX_K;

    __shared__ union {
        unsigned hist[NW][256]; // 8192 B
        struct {
            int32_t hi_pos[INDEX_K];  // 8192 B
            uint32_t eq_key[INDEX_K]; // 8192 B
            int32_t eq_pos[INDEX_K];  // 8192 B
            unsigned hist8[256];      // 1024 B
        } c;                          // 25600 B
    } sm;
    __shared__ unsigned carry[4], chosen, remain, bucket_cnt;
    __shared__ int counts[2][NW];

    unsigned * hw = sm.hist[wave];
    const int n4 = n & ~3;
    const unsigned long long below = (1ull << lane) - 1ull;

    auto find_bucket = [&](unsigned rank_in) {
        if (tid < 256) {
            const unsigned digit = 255u - tid;
            unsigned count = 0;
            #pragma unroll
            for (int w = 0; w < NW; ++w) count += sm.hist[w][digit];
            unsigned sum = count;
            for (int step = 1; step < 64; step *= 2) {
                unsigned a = __shfl_up(sum, step, 64);
                if (lane >= step) sum += a;
            }
            if (lane == 63) carry[wave] = sum;
        }
        __syncthreads();
        if (tid < 256) {
            const unsigned digit = 255u - tid;
            unsigned count = 0;
            #pragma unroll
            for (int w = 0; w < NW; ++w) count += sm.hist[w][digit];
            unsigned sum = count;
            for (int step = 1; step < 64; step *= 2) {
                unsigned a = __shfl_up(sum, step, 64);
                if (lane >= step) sum += a;
            }
            for (int w = 0; w < wave; ++w) sum += carry[w];
            if (sum >= rank_in && sum - count < rank_in) {
                chosen = digit;
                remain = rank_in - (sum - count);
                bucket_cnt = count;
            }
        }
        __syncthreads();
    };

    for (int i = tid; i < NW * 256; i += NT) sm.hist[i >> 8][i & 255] = 0;
    __syncthreads();
    for (int p = tid * 4; p < n4; p += NT * 4) {
        float4 v;
        __builtin_memcpy(&v, scores + p, sizeof(v)); // stride may be odd
        dsa_wave_hist_p0(hw, ref_index_key(v.x) >> 24);
        dsa_wave_hist_p0(hw, ref_index_key(v.y) >> 24);
        dsa_wave_hist_p0(hw, ref_index_key(v.z) >> 24);
        dsa_wave_hist_p0(hw, ref_index_key(v.w) >> 24);
    }
    if (n4 + tid < n) atomicAdd(&hw[ref_index_key(scores[n4 + tid]) >> 24], 1u);
    __syncthreads();

    find_bucket(INDEX_K);
    unsigned prefix = chosen << 24;
    unsigned mask = 0xff000000u;
    unsigned rank = remain;

    for (int i = tid; i < NW * 256; i += NT) sm.hist[i >> 8][i & 255] = 0;
    __syncthreads();
    for (int p = tid * 4; p < n4; p += NT * 4) {
        float4 v;
        __builtin_memcpy(&v, scores + p, sizeof(v)); // stride may be odd
        const unsigned k0 = ref_index_key(v.x), k1 = ref_index_key(v.y),
                       k2 = ref_index_key(v.z), k3 = ref_index_key(v.w);
        if ((k0 & mask) == prefix) atomicAdd(&hw[(k0 >> 16) & 255u], 1u);
        if ((k1 & mask) == prefix) atomicAdd(&hw[(k1 >> 16) & 255u], 1u);
        if ((k2 & mask) == prefix) atomicAdd(&hw[(k2 >> 16) & 255u], 1u);
        if ((k3 & mask) == prefix) atomicAdd(&hw[(k3 >> 16) & 255u], 1u);
    }
    if (n4 + tid < n) {
        const unsigned k = ref_index_key(scores[n4 + tid]);
        if ((k & mask) == prefix) atomicAdd(&hw[(k >> 16) & 255u], 1u);
    }
    __syncthreads();

    find_bucket(rank);
    prefix |= chosen << 16;
    mask |= 0x00ff0000u;
    rank = remain;
    const unsigned bcnt = bucket_cnt;

    if (bcnt <= INDEX_K) {
        const unsigned hi_target = INDEX_K - rank;
        const unsigned top16 = prefix >> 16;
        int off0 = 0, off1 = 0;
        for (int base = 0; base < n; base += NT) {
            const int p = base + tid;
            const unsigned key = p < n ? ref_index_key(scores[p]) : 0u;
            const unsigned k16 = key >> 16;
            const bool e0 = (p < n && k16 > top16);
            const bool e1 = (p < n && k16 == top16);
            const unsigned long long b0 = __ballot(e0), b1 = __ballot(e1);
            if (!lane) { counts[0][wave] = __popcll(b0); counts[1][wave] = __popcll(b1); }
            __syncthreads();
            int at0 = off0 + __popcll(b0 & below);
            int at1 = off1 + __popcll(b1 & below);
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                const int c0 = counts[0][w], c1 = counts[1][w];
                if (w < wave) { at0 += c0; at1 += c1; }
                off0 += c0; off1 += c1;
            }
            if (e0) sm.c.hi_pos[at0] = p;
            if (e1) { sm.c.eq_key[at1] = key; sm.c.eq_pos[at1] = p; }
            __syncthreads();
        }

        for (int pass = 0; pass < 2; ++pass) {
            const int shift = 8 - pass * 8;
            if (tid < 256) sm.c.hist8[tid] = 0;
            __syncthreads();
            for (unsigned i = tid; i < bcnt; i += NT) {
                const unsigned key = sm.c.eq_key[i];
                if ((key & mask) == prefix) atomicAdd(&sm.c.hist8[(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid < 256) {
                const unsigned digit = 255u - tid;
                const unsigned cnt = sm.c.hist8[digit];
                unsigned s2 = cnt;
                for (int step = 1; step < 64; step *= 2) { unsigned a = __shfl_up(s2, step, 64); if (lane >= step) s2 += a; }
                if (lane == 63) carry[wave] = s2;
            }
            __syncthreads();
            if (tid < 256) {
                const unsigned digit = 255u - tid;
                const unsigned cnt = sm.c.hist8[digit];
                unsigned s2 = cnt;
                for (int step = 1; step < 64; step *= 2) { unsigned a = __shfl_up(s2, step, 64); if (lane >= step) s2 += a; }
                for (int w = 0; w < wave; ++w) s2 += carry[w];
                if (s2 >= rank && s2 - cnt < rank) { chosen = digit; remain = rank - (s2 - cnt); }
            }
            __syncthreads();
            prefix |= chosen << shift; mask |= 255u << shift; rank = remain;
        }

        int eq0 = 0, eq1 = 0;
        const int tie_base = INDEX_K - int(rank);
        for (unsigned base = 0; base < bcnt; base += NT) {
            const unsigned i = base + tid;
            const unsigned key = i < bcnt ? sm.c.eq_key[i] : 0u;
            const int pos = i < bcnt ? sm.c.eq_pos[i] : 0;
            const bool is_s = (i < bcnt && key > prefix);
            const bool is_t = (i < bcnt && key == prefix);
            const unsigned long long bs = __ballot(is_s), bt = __ballot(is_t);
            if (!lane) { counts[0][wave] = __popcll(bs); counts[1][wave] = __popcll(bt); }
            __syncthreads();
            int ats = eq0 + __popcll(bs & below);
            int att = eq1 + __popcll(bt & below);
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (w < wave) { ats += counts[0][w]; att += counts[1][w]; }
                eq0 += counts[0][w]; eq1 += counts[1][w];
            }
            __syncthreads();
            if (is_s) sm.c.eq_key[ats] = (uint32_t)pos;
            if (is_t && tie_base + att < INDEX_K) ids[tie_base + att] = pos;
            __syncthreads();
        }
        const int nA = int(hi_target), nB = eq0;
        const int32_t * A = sm.c.hi_pos, * B = (const int32_t *)sm.c.eq_key;
        for (int i = tid; i < nA; i += NT) {
            const int v = A[i]; int lo = 0, hi = nB;
            while (lo < hi) { int mid = (lo + hi) >> 1; if (B[mid] < v) lo = mid + 1; else hi = mid; }
            ids[i + lo] = v;
        }
        for (int j = tid; j < nB; j += NT) {
            const int v = B[j]; int lo = 0, hi = nA;
            while (lo < hi) { int mid = (lo + hi) >> 1; if (A[mid] < v) lo = mid + 1; else hi = mid; }
            ids[j + lo] = v;
        }
        return;
    }

    for (int shift = 8; shift >= 0; shift -= 8) {
        for (int i = tid; i < NW * 256; i += NT) sm.hist[i >> 8][i & 255] = 0;
        __syncthreads();
        for (int p = tid; p < n; p += NT) {
            const unsigned k = ref_index_key(scores[p]);
            if ((k & mask) == prefix) atomicAdd(&hw[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        find_bucket(rank);
        prefix |= chosen << shift; mask |= 255u << shift; rank = remain;
    }
    int offset[2] = {0, INDEX_K - int(rank)};
    for (int base = 0; base < n; base += NT) {
        const int p = base + tid;
        const unsigned key = p < n ? ref_index_key(scores[p]) : 0u;
        const bool emit[2] = {p < n && key > prefix, p < n && key == prefix};
        unsigned long long ballot[2];
        for (int a = 0; a < 2; ++a) { ballot[a] = __ballot(emit[a]); if (!lane) counts[a][wave] = __popcll(ballot[a]); }
        __syncthreads();
        for (int a = 0; a < 2; ++a) {
            int at = offset[a] + __popcll(ballot[a] & below);
            for (int w = 0; w < NW; ++w) { if (w < wave) at += counts[a][w]; offset[a] += counts[a][w]; }
            if (emit[a] && at < INDEX_K) ids[at] = p;
        }
        __syncthreads();
    }
}

// Exact 16-lane XOR reduction in order (8, 4, 2, 1) via ds_swizzle.
__device__ __forceinline__ float dsa_swizzle_sum16(float z) {
    z += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(z), 0x201f));
    z += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(z), 0x101f));
    z += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(z), 0x081f));
    z += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(z), 0x041f));
    return z;
}

// Shared-KV sparse MQA attention. Eight waves cooperate on K/V loads and
// share double-buffered padded sK/sV (16.9 KB LDS, 64 VGPR -> 4 W/S = 16 waves/CU).
// Prefetches next-round IDs in registers so KV buffer loads never stall mid-loop.
__global__ void __launch_bounds__(512, 2)
dsa_attn_sparse(ref_kv cache, activations * __restrict__ rows, const int32_t * __restrict__ ids, int kv_cap) {
    static_assert(HD == 256 && WAVE == 64 && (LOCAL_Q == 8 || LOCAL_Q == 4) && INDEX_K % 8 == 0);
    static_assert(order::mqa_prefill == order::kind::online_f32 && order::online_keys == 4);
    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    constexpr int BK = 8, KSTR = HD + 16;
    __shared__ __half sK[2][BK][KSTR];
    __shared__ __half sV[2][BK][HD];
    __shared__ int32_t s_ids[2][BK];

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 512);
    const int h = tid >> 6, lane = tid & 63, group = lane >> 4, l16 = lane & 15;
    const int t = blockIdx.x;
    const auto rIDs = m5_buf_rsrc(ids + size_t(t) * INDEX_K, uint32_t(INDEX_K * 4));
    const bool wave0 = __builtin_amdgcn_readfirstlane(tid) < 64;

    // Keep selection and its order logical. Translate only those IDs
    // being staged for the cooperative K/V loads.
    if (wave0 && lane < BK)
        s_ids[0][lane] = cache.phys(__builtin_amdgcn_raw_buffer_load_b32(rIDs, unsigned(lane) * 4u, 0u, 0));

    float q[8][2];
    // All eight waves participate in staging and barriers. At TP4 the
    // upper four duplicate a valid query but never store a head.
    const float * qptr = rows[t].query + (h % LOCAL_Q) * HD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float2 q2 = *(const float2 *)(qptr + r * 32 + l16 * 2);
        q[r][0] = q2.x; q[r][1] = q2.y;
    }
    __syncthreads();

    const bool is_v = __builtin_amdgcn_readfirstlane(tid) >= 256;
    const int kv_idx = (tid & 255) >> 5, kv_col8 = tid & 31;
    const auto rKV = m5_buf_rsrc(is_v ? (const void *)cache.value : (const void *)cache.key,
                                 uint32_t(size_t(kv_cap) * HD * 2));
    const unsigned col_off = unsigned(kv_col8) * 16u;

    const int p0 = s_ids[0][kv_idx];
    u32x4 pkv = __builtin_amdgcn_raw_buffer_load_b128(rKV, unsigned(p0) * 512u + col_off, 0u, 0);
    int next_id = (wave0 && lane < BK) ? (int)__builtin_amdgcn_raw_buffer_load_b32(rIDs, unsigned(lane) * 4u, BK * 4u, 0) : 0;

    if (is_v) *(u32x4 *)&sV[0][kv_idx][kv_col8 * 8] = pkv;
    else      *(u32x4 *)&sK[0][kv_idx][kv_col8 * 8] = pkv;
    if (wave0 && lane < BK) s_ids[1][lane] = cache.phys(next_id);
    __syncthreads();

    float out[4] = {};
    float hi = -INFINITY, sum = 0.f;
    int buf = 0;
    #pragma unroll 1
    for (int base0 = 0; base0 < INDEX_K; base0 += BK) {
        const int nbuf = buf ^ 1;
        const bool has_next = (base0 + BK < INDEX_K);
        if (has_next) {
            const int p = s_ids[nbuf][kv_idx];
            pkv = __builtin_amdgcn_raw_buffer_load_b128(rKV, unsigned(p) * 512u + col_off, 0u, 0);
        }
        if (base0 + 2 * BK < INDEX_K && wave0 && lane < BK)
            next_id = (int)__builtin_amdgcn_raw_buffer_load_b32(rIDs, unsigned(lane) * 4u, unsigned(base0 + 2 * BK) * 4u, 0);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kslot = sub * 4 + group;
            const __half * kptr = &sK[buf][kslot][l16 * 2];
            float d0 = 0.f, d1 = 0.f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float2 kf = __half22float2(*(const __half2 *)(kptr + r * 32));
                d0 = fmaf(q[r][0], kf.x, d0);
                d1 = fmaf(q[r][1], kf.y, d1);
            }
            const float z = dsa_swizzle_sum16(d0 + d1) * (1.f / 16.f);
            float next = fmaxf(z, hi);
            next = fmaxf(next, __shfl_xor(next, 32, 64));
            next = fmaxf(next, __shfl_xor(next, 16, 64));
            const float prob = ref_vec_exp(z - next);
            float total = prob;
            total += __shfl_xor(total, 32, 64);
            total += __shfl_xor(total, 16, 64);
            if (base0 == 0 && sub == 0) {
                sum = total;
            } else if (hi == next) {
                sum = fmaf(1.f, sum, total);
            } else {
                const float scale = ref_vec_exp(hi - next);
                sum = fmaf(scale, sum, total);
                #pragma unroll
                for (int d = 0; d < 4; ++d) out[d] *= scale;
            }
            hi = next;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = __shfl(prob, j * 16, 64);
                const uint2 v4 = *(const uint2 *)&sV[buf][sub * 4 + j][4 * lane];
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2 *>(&v4.x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2 *>(&v4.y));
                out[0] = fmaf(v01.x, w, out[0]); out[1] = fmaf(v01.y, w, out[1]);
                out[2] = fmaf(v23.x, w, out[2]); out[3] = fmaf(v23.y, w, out[3]);
            }
        }
        if (has_next) {
            if (is_v) *(u32x4 *)&sV[nbuf][kv_idx][kv_col8 * 8] = pkv;
            else      *(u32x4 *)&sK[nbuf][kv_idx][kv_col8 * 8] = pkv;
            if (base0 + 2 * BK < INDEX_K && wave0 && lane < BK) s_ids[buf][lane] = cache.phys(next_id);
            __syncthreads();
            buf = nbuf;
        }
    }

    if (h >= LOCAL_Q) return;
    const float inv = 1.f / sum;
    *(float4 *)(rows[t].heads + h * HD + 4 * lane) =
        make_float4(out[0] * inv, out[1] * inv, out[2] * inv, out[3] * inv);
}

// Shared-KV dense causal MQA attention (reverse-order launch for CU balance).
__global__ void __launch_bounds__(512, 2)
dsa_attn_dense(ref_kv cache, activations * __restrict__ rows, int start, int m, int kv_cap) {
    static_assert(HD == 256 && WAVE == 64 && (LOCAL_Q == 8 || LOCAL_Q == 4));
    static_assert(order::mqa_prefill == order::kind::online_f32 && order::online_keys == 4);
    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    constexpr int BK = 8, KSTR = HD + 16;
    __shared__ __half sK[2][BK][KSTR];
    __shared__ __half sV[2][BK][HD];

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 512);
    const int h = tid >> 6, lane = tid & 63, group = lane >> 4, l16 = lane & 15;
    const int t = m - 1 - (int)blockIdx.x;
    const int n = start + t + 1;

    float q[8][2];
    // All eight waves participate in staging and barriers. At TP4 the
    // upper four duplicate a valid query but never store a head.
    const float * qptr = rows[t].query + (h % LOCAL_Q) * HD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float2 q2 = *(const float2 *)(qptr + r * 32 + l16 * 2);
        q[r][0] = q2.x; q[r][1] = q2.y;
    }

    const bool is_v = __builtin_amdgcn_readfirstlane(tid) >= 256;
    const int kv_idx = (tid & 255) >> 5, kv_col8 = tid & 31;
    const auto rKV = m5_buf_rsrc(is_v ? (const void *)cache.value : (const void *)cache.key,
                                 uint32_t(size_t(kv_cap) * HD * 2));
    const unsigned voff = unsigned(kv_idx * 512 + kv_col8 * 16);

    // Each aligned group of eight is contained in one physical page.
    static_assert(PAGE % BK == 0);
    auto load = [&](int base) {
        const unsigned off = unsigned(cache.phys(base)) * 512u + voff;
        return __builtin_amdgcn_raw_buffer_load_b128(rKV, base + kv_idx < n ? off : 0xffffffffu, 0u, 0);
    };
    u32x4 pkv = load(0);
    if (is_v) *(u32x4 *)&sV[0][kv_idx][kv_col8 * 8] = pkv;
    else      *(u32x4 *)&sK[0][kv_idx][kv_col8 * 8] = pkv;
    __syncthreads();

    float out[4] = {};
    float hi = -INFINITY, sum = 0.f;
    int buf = 0;
    #pragma unroll 1
    for (int base0 = 0; base0 < n; base0 += BK) {
        const int nbuf = buf ^ 1;
        const int nb = base0 + BK;
        const bool has_next = (nb < n);
        if (has_next) pkv = load(nb);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int base = base0 + sub * 4;
            if (base >= n) break;
            const int a = base + group;
            const int kslot = sub * 4 + group;
            float d0 = 0.f, d1 = 0.f;
            if (a < n) {
                const __half * kptr = &sK[buf][kslot][l16 * 2];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float2 kf = __half22float2(*(const __half2 *)(kptr + r * 32));
                    d0 = fmaf(q[r][0], kf.x, d0);
                    d1 = fmaf(q[r][1], kf.y, d1);
                }
            }
            float z = dsa_swizzle_sum16(d0 + d1);
            z = (a < n) ? z * (1.f / 16.f) : -INFINITY;
            float next = fmaxf(z, hi);
            next = fmaxf(next, __shfl_xor(next, 32, 64));
            next = fmaxf(next, __shfl_xor(next, 16, 64));
            const float prob = (a < n) ? ref_vec_exp(z - next) : 0.f;
            float total = prob;
            total += __shfl_xor(total, 32, 64);
            total += __shfl_xor(total, 16, 64);
            if (base == 0) {
                sum = total;
            } else if (hi == next) {
                sum = fmaf(1.f, sum, total);
            } else {
                const float scale = ref_vec_exp(hi - next);
                sum = fmaf(scale, sum, total);
                #pragma unroll
                for (int d = 0; d < 4; ++d) out[d] *= scale;
            }
            hi = next;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = __shfl(prob, j * 16, 64);
                const uint2 v4 = *(const uint2 *)&sV[buf][sub * 4 + j][4 * lane];
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2 *>(&v4.x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2 *>(&v4.y));
                out[0] = fmaf(v01.x, w, out[0]); out[1] = fmaf(v01.y, w, out[1]);
                out[2] = fmaf(v23.x, w, out[2]); out[3] = fmaf(v23.y, w, out[3]);
            }
        }
        if (has_next) {
            if (is_v) *(u32x4 *)&sV[nbuf][kv_idx][kv_col8 * 8] = pkv;
            else      *(u32x4 *)&sK[nbuf][kv_idx][kv_col8 * 8] = pkv;
            __syncthreads();
            buf = nbuf;
        }
    }

    if (h >= LOCAL_Q) return;
    const float inv = 1.f / sum;
    *(float4 *)(rows[t].heads + h * HD + 4 * lane) =
        make_float4(out[0] * inv, out[1] * inv, out[2] * inv, out[3] * inv);
}

// Validation only. Compare R1's cached row before the two-pass
// diagnostic writes its attention output into the same space.
__global__ void dsa_cache_check(ref_kv cache, int start, const activations * rows, int * error) {
    const int t = blockIdx.x, j = threadIdx.x;
    const auto * copy = (const __half *) rows[t].two_pass;
    if (__half_as_ushort(cache.key[cache.phys(start+t)][j]) != __half_as_ushort(copy[j]) ||
        __half_as_ushort(cache.value[cache.phys(start+t)][j]) != __half_as_ushort(copy[HD+j]) ||
        (j < IDX_DIM && __half_as_ushort(cache.index[cache.phys(start+t)][j]) != __half_as_ushort(copy[2*HD+j])))
        atomicMin(error, t);
}

__global__ void dsa_compare(const float * scores, const int32_t * ids, const float * ref,
                            const int32_t * selected, int n, int row, int * error) {
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j < n && __float_as_uint(scores[j]) != __float_as_uint(ref[j])) atomicMin(error+1, row);
    if (j < INDEX_K && ids[j] != selected[j]) atomicMin(error+2, row);
}

__global__ void dsa_heads_check(const activations * rows, int * error) {
    const int j = blockIdx.x*HD + threadIdx.x, t = blockIdx.y;
    if (__float_as_uint(rows[t].heads[j]) != __float_as_uint(rows[t].online[j])) atomicMin(error+3, t);
}

enum class dsa_mode { fast, r1, check };
static dsa_mode dsa_path() {
    const char * mode = qz_env_str("QZ_M5_DSA_MODE");
    if (!mode || !strcmp(mode, "fast")) return dsa_mode::fast;
    if (!strcmp(mode, "r1")) return dsa_mode::r1;
    if (!strcmp(mode, "check")) return dsa_mode::check;
    throw std::runtime_error("unknown DSA mode");
}

static void dsa_cache(engine_card & k, const ref_layer & l, int start, int m, float eps, dsa_mode mode) {
    auto * rows = k.rows;
    if (mode != dsa_mode::r1) {
        ref_layer_norm<<<m, WAVE>>>(rows->index_key, rows->read, IDX_DIM, eps, l.k_norm, l.k_bias, LD);
        dsa_store<<<m, HD>>>(l.cache, start, rows);
    }
    if (mode == dsa_mode::fast) return;
    for (int t = 0; t < m; ++t) {
        auto & b = rows[t];
        ref_layer_norm<<<1, WAVE>>>(b.index_key, b.read, IDX_DIM, eps, l.k_norm, l.k_bias);
        auto * tmp = (__half *) b.two_pass;
        const ref_kv copy{(__half (*)[HD]) tmp, (__half (*)[HD]) (tmp+HD), (__half (*)[IDX_DIM]) (tmp+2*HD), nullptr};
        const bool check = mode == dsa_mode::check;
        ref_store_kv<<<1, HD>>>(check ? copy : l.cache, check ? 0 : start+t, b.key, b.value, b.read);
    }
    if (mode == dsa_mode::check) {
        // Borrow four ID slots for mismatch locations until the router runs.
        static_assert(USED >= 4);
        ref_check(hipMemsetAsync(rows->ids, 0x7f, 4*sizeof(int)), "reset DSA checks");
        dsa_cache_check<<<m, HD>>>(l.cache, start, rows, rows->ids);
    }
}

// Each tile ends at its own visible prefix. No score for padding or a
// future position is consumed, even at the dense-to-sparse transition.
static int dsa_tile(int start, int left) {
    if (start < INDEX_K) return std::min(left, INDEX_K-start);
    const int limit = std::min(left, DSA_ROWS);
    return std::min(limit, std::max(1, DSA_FLOATS/(start+limit)));
}

static void dsa_run(engine_card & k, ref_kv cache, int first, int start, int m, dsa_mode mode, bool pair) {
    auto * b = k.rows + first;
    const bool sparse = start >= INDEX_K;
    const int stride = start+m;
    // A physical row can be well above the visible logical prefix.
    const int capacity = int(k.table.size()) * PAGE;
    const dim3 grid(LOCAL_Q, m);
    if (mode != dsa_mode::r1) {
        if (sparse) {
            dsa_index_fast<32, 128><<<dim3((stride + 127) / 128, (m + 31) / 32), 256>>>(cache, b, start, m, k.dsa_scores);
            if (stride > 8192) dsa_select_wide<<<m, 512>>>(k.dsa_scores, k.dsa_ids, start, stride);
            else               dsa_select<<<m, 256>>>(k.dsa_scores, k.dsa_ids, start, stride);
            dsa_attn_sparse<<<m, 512>>>(cache, b, k.dsa_ids, capacity);
        } else {
            dsa_attn_dense<<<m, 512>>>(cache, b, start, m, capacity);
        }
    }
    if (mode == dsa_mode::fast) return;
    const bool check = mode == dsa_mode::check;
    for (int t = 0; t < m && (sparse || pair); ++t) {
        const int n = start+t+1;
        if (sparse) {
            auto * scores = k.dsa_scores+t*stride;
            auto * ids = k.dsa_ids+t*INDEX_K;
            float * ref = check ? k.index_scores : scores;
            int * selected = check ? k.index_ids : ids;
            ref_prefill_index<<<(n+255)/256, 256>>>(cache, b+t, n, ref);
            ref_index_select<<<1, 1>>>(ref, n, selected, k.keep);
            if (check) dsa_compare<<<(n+255)/256, 256>>>(scores, ids, ref, selected, n, first+t, k.rows->ids);
        }
        // Original two-pass R1 on exactly these inputs and this same set.
        if (pair) {
            ref_scores<<<dim3(n, LOCAL_Q), 32>>>(cache, b[t].query, sparse ? k.keep : nullptr, k.scores, n);
            ref_softmax<<<LOCAL_Q, 8>>>(k.scores, n);
            ref_attend<<<dim3(HD, LOCAL_Q), 32>>>(cache, k.scores, n, b[t].two_pass);
        }
    }
    ref_online<<<grid, 128>>>(cache, b, sparse ? k.dsa_ids : nullptr, start, check ? b->online : b->heads);
}
