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

// 512-thread 2-pass (12-bit + LDS-compacted) radix select for long contexts (stride > 8192).
// Pass 0 uses a 12-bit (4096-bin) histogram with 128-bit raw_buffer_load_b128 (even for odd
// strides); when the cutoff bucket fits in <= INDEX_K (typical), Pass 1 is skipped entirely
// (2 HBM passes instead of 3). Pass 2 compacts 4 elements/thread per barrier into LDS.
__global__ void __launch_bounds__(512, 2)
dsa_select_wide(const float * __restrict__ scores, int32_t * __restrict__ ids, int start, int stride) {
    constexpr int NT = 512, NW = 8;
    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n = start + blockIdx.x + 1;
    const float * sptr = scores + size_t(blockIdx.x) * stride;
    ids += size_t(blockIdx.x) * INDEX_K;
    const auto rS = m5_buf_rsrc(sptr, uint32_t(size_t(n) * 4u));

    __shared__ union {
        unsigned hist12[4096];        // 16384 B
        unsigned hist8[NW][256];      //  8192 B
        struct {
            int32_t hi_pos[INDEX_K];  // 8192 B
            uint32_t eq_key[INDEX_K]; // 8192 B
            int32_t eq_pos[INDEX_K];  // 8192 B
            unsigned hist8[256];      // 1024 B
        } c;                          // 25600 B
    } sm;
    __shared__ unsigned wsum[NW], chosen, remain, bucket_cnt;
    __shared__ int counts[2][NW];

    const int n4 = n & ~3;
    const unsigned long long below = (1ull << lane) - 1ull;

    // Pass 0: 12-bit histogram (bits 31..20)
    #pragma unroll
    for (int i = tid; i < 4096; i += NT) sm.hist12[i] = 0;
    __syncthreads();

    for (int p = tid * 4; p < n4; p += NT * 4) {
        const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rS, unsigned(p) * 4u, 0u, 0);
        atomicAdd(&sm.hist12[ref_index_key(__uint_as_float(v[0])) >> 20], 1u);
        atomicAdd(&sm.hist12[ref_index_key(__uint_as_float(v[1])) >> 20], 1u);
        atomicAdd(&sm.hist12[ref_index_key(__uint_as_float(v[2])) >> 20], 1u);
        atomicAdd(&sm.hist12[ref_index_key(__uint_as_float(v[3])) >> 20], 1u);
    }
    if (n4 + tid < n) {
        const unsigned v = __builtin_amdgcn_raw_buffer_load_b32(rS, unsigned(n4 + tid) * 4u, 0u, 0);
        atomicAdd(&sm.hist12[ref_index_key(__uint_as_float(v)) >> 20], 1u);
    }
    __syncthreads();

    // Descending scan over 4096 bins (8 bins per thread)
    unsigned my_cnt[8], my_sum = 0;
    const int base_d = 4095 - tid * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        my_cnt[r] = sm.hist12[base_d - r];
        my_sum += my_cnt[r];
    }
    unsigned w_inc = my_sum;
    for (int step = 1; step < 64; step *= 2) {
        const unsigned a = __shfl_up(w_inc, step, 64);
        if (lane >= step) w_inc += a;
    }
    if (lane == 63) wsum[wave] = w_inc;
    __syncthreads();
    unsigned prefix_before_wave = 0;
    #pragma unroll
    for (int w = 0; w < NW; ++w) if (w < wave) prefix_before_wave += wsum[w];
    const unsigned total_inc = prefix_before_wave + w_inc;
    const unsigned total_exc = total_inc - my_sum;
    if (total_inc >= INDEX_K && total_exc < INDEX_K) {
        unsigned cur = total_exc;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (cur + my_cnt[r] >= INDEX_K && cur < INDEX_K) {
                chosen = unsigned(base_d - r);
                remain = INDEX_K - cur;
                bucket_cnt = my_cnt[r];
                break;
            }
            cur += my_cnt[r];
        }
    }
    __syncthreads();

    unsigned prefix = chosen << 20;
    unsigned mask = 0xfff00000u;
    unsigned rank = remain;
    unsigned bcnt = bucket_cnt;
    int top_shift = 20;

    // Optional Pass 1 (bits 19..12) only if 12-bit bucket > INDEX_K
    if (bcnt > INDEX_K) {
        for (int i = tid; i < NW * 256; i += NT) sm.hist8[i >> 8][i & 255] = 0;
        __syncthreads();
        unsigned * hw = sm.hist8[wave];
        for (int p = tid * 4; p < n4; p += NT * 4) {
            const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rS, unsigned(p) * 4u, 0u, 0);
            const unsigned k0 = ref_index_key(__uint_as_float(v[0]));
            const unsigned k1 = ref_index_key(__uint_as_float(v[1]));
            const unsigned k2 = ref_index_key(__uint_as_float(v[2]));
            const unsigned k3 = ref_index_key(__uint_as_float(v[3]));
            if ((k0 & mask) == prefix) atomicAdd(&hw[(k0 >> 12) & 255u], 1u);
            if ((k1 & mask) == prefix) atomicAdd(&hw[(k1 >> 12) & 255u], 1u);
            if ((k2 & mask) == prefix) atomicAdd(&hw[(k2 >> 12) & 255u], 1u);
            if ((k3 & mask) == prefix) atomicAdd(&hw[(k3 >> 12) & 255u], 1u);
        }
        if (n4 + tid < n) {
            const unsigned v = __builtin_amdgcn_raw_buffer_load_b32(rS, unsigned(n4 + tid) * 4u, 0u, 0);
            const unsigned k = ref_index_key(__uint_as_float(v));
            if ((k & mask) == prefix) atomicAdd(&hw[(k >> 12) & 255u], 1u);
        }
        __syncthreads();

        unsigned cnt = 0, s = 0;
        const unsigned digit = 255u - tid;
        if (tid < 256) {
            #pragma unroll
            for (int w = 0; w < NW; ++w) cnt += sm.hist8[w][digit];
            s = cnt;
            for (int step = 1; step < 64; step *= 2) {
                const unsigned a = __shfl_up(s, step, 64);
                if (lane >= step) s += a;
            }
            if (lane == 63) wsum[wave] = s;
        }
        __syncthreads();
        if (tid < 256) {
            for (int w = 0; w < wave; ++w) s += wsum[w];
            if (s >= rank && s - cnt < rank) {
                chosen = digit;
                remain = rank - (s - cnt);
                bucket_cnt = cnt;
            }
        }
        __syncthreads();
        prefix |= chosen << 12;
        mask |= 0x000ff000u;
        rank = remain;
        bcnt = bucket_cnt;
        top_shift = 12;
    }

    if (bcnt <= INDEX_K) {
        const unsigned hi_target = INDEX_K - rank;
        const unsigned top_val = prefix >> top_shift;
        int off0 = 0, off1 = 0;

        for (int base = 0; base < n; base += NT * 4) {
            const int p0 = base + tid * 4;
            unsigned k[4] = {0, 0, 0, 0};
            if (p0 + 3 < n) {
                const u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rS, unsigned(p0) * 4u, 0u, 0);
                k[0] = ref_index_key(__uint_as_float(v[0]));
                k[1] = ref_index_key(__uint_as_float(v[1]));
                k[2] = ref_index_key(__uint_as_float(v[2]));
                k[3] = ref_index_key(__uint_as_float(v[3]));
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (p0 + r < n) {
                        const unsigned v = __builtin_amdgcn_raw_buffer_load_b32(rS, unsigned(p0 + r) * 4u, 0u, 0);
                        k[r] = ref_index_key(__uint_as_float(v));
                    }
                }
            }
            bool e0[4], e1[4];
            int c0 = 0, c1 = 0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const bool valid = (p0 + r < n);
                const unsigned kt = k[r] >> top_shift;
                e0[r] = valid && (kt > top_val);
                e1[r] = valid && (kt == top_val);
                c0 += e0[r] ? 1 : 0;
                c1 += e1[r] ? 1 : 0;
            }
            int s0 = c0, s1 = c1;
            for (int step = 1; step < 64; step *= 2) {
                const int a0 = __shfl_up(s0, step, 64), a1 = __shfl_up(s1, step, 64);
                if (lane >= step) { s0 += a0; s1 += a1; }
            }
            if (lane == 63) { counts[0][wave] = s0; counts[1][wave] = s1; }
            __syncthreads();
            int at0 = off0 + s0 - c0;
            int at1 = off1 + s1 - c1;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                const int w0 = counts[0][w], w1 = counts[1][w];
                if (w < wave) { at0 += w0; at1 += w1; }
                off0 += w0; off1 += w1;
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (e0[r]) sm.c.hi_pos[at0++] = p0 + r;
                if (e1[r]) { sm.c.eq_key[at1] = k[r]; sm.c.eq_pos[at1] = p0 + r; ++at1; }
            }
            __syncthreads();
        }

        for (int shift = top_shift - 8; ; shift -= 8) {
            const int sh = shift < 0 ? 0 : shift;
            const unsigned bmask = shift < 0 ? ((1u << (shift + 8)) - 1u) : 255u;
            if (tid < 256) sm.c.hist8[tid] = 0;
            __syncthreads();
            for (unsigned i = tid; i < bcnt; i += NT) {
                const unsigned key = sm.c.eq_key[i];
                if ((key & mask) == prefix) atomicAdd(&sm.c.hist8[(key >> sh) & bmask], 1u);
            }
            __syncthreads();
            unsigned cnt = 0, s2 = 0;
            const unsigned digit = 255u - tid;
            if (tid < 256) {
                cnt = sm.c.hist8[digit];
                s2 = cnt;
                for (int step = 1; step < 64; step *= 2) {
                    const unsigned a = __shfl_up(s2, step, 64);
                    if (lane >= step) s2 += a;
                }
                if (lane == 63) wsum[wave] = s2;
            }
            __syncthreads();
            if (tid < 256) {
                for (int w = 0; w < wave; ++w) s2 += wsum[w];
                if (s2 >= rank && s2 - cnt < rank) { chosen = digit; remain = rank - (s2 - cnt); }
            }
            __syncthreads();
            prefix |= chosen << sh;
            mask |= bmask << sh;
            rank = remain;
            if (sh == 0) break;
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

    // Rare exact-tie fallback (remaining 12 bits: 11..8, 7..4, 3..0)
    for (int shift = 8; shift >= 0; shift -= 4) {
        const unsigned bmask = 15u;
        for (int i = tid; i < NW * 256; i += NT) sm.hist8[i >> 8][i & 255] = 0;
        __syncthreads();
        unsigned * hw = sm.hist8[wave];
        for (int p = tid; p < n; p += NT) {
            const unsigned k = ref_index_key(sptr[p]);
            if ((k & mask) == prefix) atomicAdd(&hw[(k >> shift) & bmask], 1u);
        }
        __syncthreads();
        unsigned cnt = 0, s = 0;
        const unsigned digit = 255u - tid;
        if (tid < 256) {
            for (int w = 0; w < NW; ++w) cnt += sm.hist8[w][digit];
            s = cnt;
            for (int step = 1; step < 64; step *= 2) { const unsigned a = __shfl_up(s, step, 64); if (lane >= step) s += a; }
            if (lane == 63) wsum[wave] = s;
        }
        __syncthreads();
        if (tid < 256) {
            for (int w = 0; w < wave; ++w) s += wsum[w];
            if (s >= rank && s - cnt < rank) { chosen = digit; remain = rank - (s - cnt); }
        }
        __syncthreads();
        prefix |= chosen << shift; mask |= bmask << shift; rank = remain;
    }
    int offset[2] = {0, INDEX_K - int(rank)};
    for (int base = 0; base < n; base += NT) {
        const int p = base + tid;
        const unsigned key = p < n ? ref_index_key(sptr[p]) : 0u;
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
static int dsa_tile(int start, int left, bool batch_sparse = false) {
    if (start < INDEX_K) return std::min(left, INDEX_K-start);
    if (batch_sparse) return std::min(left, std::min(DSA_ROWS, 120));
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
            // Sub-tile index+select into k.dsa_scores (bounded by DSA_FLOATS) in 32-aligned
            // slices so dsa_index_fast avoids partial Y-blocks, then launch dsa_attn_sparse
            // once over all m rows (up to 120 = 2 WG/CU across 60 CUs).
            const int sub_cap = std::max(1, DSA_FLOATS / stride);
            const int sub_m = (sub_cap < m && sub_cap >= 32) ? (sub_cap & ~31) : std::min(m, sub_cap);
            for (int off = 0; off < m; off += sub_m) {
                const int cur = std::min(sub_m, m - off);
                const int cur_start = start + off;
                const int cur_stride = cur_start + cur;
                dsa_index_fast<32, 128><<<dim3((cur_stride + 127) / 128, (cur + 31) / 32), 256>>>(
                    cache, b + off, cur_start, cur, k.dsa_scores);
                if (cur_stride > 8192)
                    dsa_select_wide<<<cur, 512>>>(k.dsa_scores, k.dsa_ids + size_t(off) * INDEX_K, cur_start, cur_stride);
                else
                    dsa_select<<<cur, 256>>>(k.dsa_scores, k.dsa_ids + size_t(off) * INDEX_K, cur_start, cur_stride);
            }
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
