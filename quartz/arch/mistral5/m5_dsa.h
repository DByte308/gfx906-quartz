// Chunk MQA. Included in namespace m5 after m5_gemm.h. Each card
// holds half of the K/V rows and pushes its partial heads to the peer. Above
// P1_SPLIT_MIN the cards also split the index scan and swap the selected IDs.
#pragma once
#pragma clang fp contract(off)

constexpr int DSA_LONG = 32768;

// The index key occupies read[0..IDX_DIM). Round each query pair once
// in the unused space after it, leaving the FP32 query intact for R1.
__device__ __forceinline__ void dsa_pack_query(activations & row, int j) {
    static_assert(HD * 2 == IDX_HEADS * IDX_DIM && IDX_DIM + HD <= D);
    const float2 q = reinterpret_cast<const float2 *>(row.index_query)[j];
    reinterpret_cast<__half2 *>(row.read + IDX_DIM)[j] = __float22half2_rn(q);
}

template<bool PackQuery = false>
__global__ void dsa_store(ref_kv cache, int start, activations * rows) {
    const int t = blockIdx.x, j = threadIdx.x;
    if (cache.owns(start+t)) {
        const int row = cache.row(start+t);
        cache.key[row][j] = __float2half_rn(rows[t].key[j]);
        cache.value[row][j] = __float2half_rn(rows[t].value[j]);
    }
    if (j < IDX_DIM) cache.index[cache.phys(start+t)][j] = __float2half_rn(rows[t].read[j]);
    if constexpr (PackQuery) dsa_pack_query(rows[t], j);
}

// One step of the index GEMM. Each lane keeps 2 queries x 8 keys x 4 heads.
// Issue next-pair LDS reads while consuming the current pair. Queries alternate
// between v96:103 and v104:111. Refill each four-key group after its last dot.
// LDS rows are 512 bytes apart. Each second query/key group is 256 bytes on.
// The only dependency across pairs is the original serial FP32 dot2 chain.
__device__ __forceinline__ void dsa_index_dot2(float (&acc)[2][8][4], unsigned q, unsigned k) {
    #define IDX_HEADS4(m, n, key, a, b, c, d) \
        "v_dot2_f32_f16 %[a" #m #n "0], " #a ", " #key ", %[a" #m #n "0]\n\t" \
        "v_dot2_f32_f16 %[a" #m #n "1], " #b ", " #key ", %[a" #m #n "1]\n\t" \
        "v_dot2_f32_f16 %[a" #m #n "2], " #c ", " #key ", %[a" #m #n "2]\n\t" \
        "v_dot2_f32_f16 %[a" #m #n "3], " #d ", " #key ", %[a" #m #n "3]\n\t"
    #define IDX_EVEN(n, key) \
        IDX_HEADS4(0, n, key, v96,  v97,  v98,  v99) \
        IDX_HEADS4(1, n, key, v100, v101, v102, v103)
    #define IDX_ODD(n, key) \
        IDX_HEADS4(0, n, key, v104, v105, v106, v107) \
        IDX_HEADS4(1, n, key, v108, v109, v110, v111)
    #define IDX_LOW(dot)  dot(0, v112) dot(1, v113) dot(2, v114) dot(3, v115)
    #define IDX_HIGH(dot) dot(4, v116) dot(5, v117) dot(6, v118) dot(7, v119)
    // Before LOW, the three younger reads are current high keys and both next
    // queries. Before HIGH they are both next queries and the next low keys.
    #define IDX_PAIR(dot, q0, q1, lo, hi) \
        "ds_read_b128 v[" #q0 "], %[q] offset:" #lo "\n\t" \
        "ds_read_b128 v[" #q1 "], %[q] offset:" #hi "\n\t" \
        "s_waitcnt lgkmcnt(3)\n\t" \
        IDX_LOW(dot) \
        "ds_read_b128 v[112:115], %[k] offset:" #lo "\n\t" \
        "s_waitcnt lgkmcnt(3)\n\t" \
        IDX_HIGH(dot) \
        "ds_read_b128 v[116:119], %[k] offset:" #hi "\n\t"
    #define IDX_ACC(m, n) \
        [a##m##n##0]"+&v"(acc[m][n][0]), [a##m##n##1]"+&v"(acc[m][n][1]), \
        [a##m##n##2]"+&v"(acc[m][n][2]), [a##m##n##3]"+&v"(acc[m][n][3])
    asm volatile(
        "ds_read_b128 v[96:99],   %[q]\n\t"
        "ds_read_b128 v[100:103], %[q] offset:256\n\t"
        "ds_read_b128 v[112:115], %[k]\n\t"
        "ds_read_b128 v[116:119], %[k] offset:256\n\t"
        IDX_PAIR(IDX_EVEN, 104:107, 108:111,  512,  768)
        IDX_PAIR(IDX_ODD,    96:99, 100:103, 1024, 1280)
        IDX_PAIR(IDX_EVEN, 104:107, 108:111, 1536, 1792)
        IDX_PAIR(IDX_ODD,    96:99, 100:103, 2048, 2304)
        IDX_PAIR(IDX_EVEN, 104:107, 108:111, 2560, 2816)
        IDX_PAIR(IDX_ODD,    96:99, 100:103, 3072, 3328)
        IDX_PAIR(IDX_EVEN, 104:107, 108:111, 3584, 3840)
        IDX_PAIR(IDX_ODD,    96:99, 100:103, 4096, 4352)
        IDX_PAIR(IDX_EVEN, 104:107, 108:111, 4608, 4864)
        IDX_PAIR(IDX_ODD,    96:99, 100:103, 5120, 5376)
        IDX_PAIR(IDX_EVEN, 104:107, 108:111, 5632, 5888)
        IDX_PAIR(IDX_ODD,    96:99, 100:103, 6144, 6400)
        IDX_PAIR(IDX_EVEN, 104:107, 108:111, 6656, 6912)
        IDX_PAIR(IDX_ODD,    96:99, 100:103, 7168, 7424)
        IDX_PAIR(IDX_EVEN, 104:107, 108:111, 7680, 7936)
        "s_waitcnt lgkmcnt(1)\n\t"
        IDX_LOW(IDX_ODD)
        "s_waitcnt lgkmcnt(0)\n\t"
        IDX_HIGH(IDX_ODD)
        : IDX_ACC(0,0), IDX_ACC(0,1), IDX_ACC(0,2), IDX_ACC(0,3),
          IDX_ACC(0,4), IDX_ACC(0,5), IDX_ACC(0,6), IDX_ACC(0,7),
          IDX_ACC(1,0), IDX_ACC(1,1), IDX_ACC(1,2), IDX_ACC(1,3),
          IDX_ACC(1,4), IDX_ACC(1,5), IDX_ACC(1,6), IDX_ACC(1,7)
        : [q]"v"(q), [k]"v"(k)
        : "memory", "v96","v97","v98","v99","v100","v101","v102","v103",
          "v104","v105","v106","v107","v108","v109","v110","v111",
          "v112","v113","v114","v115","v116","v117","v118","v119"
    );
    #undef IDX_ACC
    #undef IDX_PAIR
    #undef IDX_HIGH
    #undef IDX_LOW
    #undef IDX_ODD
    #undef IDX_EVEN
    #undef IDX_HEADS4
}

// Indexer GEMM, 32 queries x 128 keys (order::index_prefill = kind::serial_dot2). 256 threads =
// 16 (M/2) x 16 (N/8), each with 2 queries x 4 heads x 8 keys. Both sides are FP16 pairs, so one
// v_dot2_f32_f16 takes two dimensions. Each step stages 32 of them while the next 32 load.
// Tiles past every visible prefix exit early.
template<int BM, int BN, bool Long = false>
__global__ void __launch_bounds__(256, 2)
dsa_index_fast(ref_kv cache, const activations * __restrict__ rows, int start, int m, float * __restrict__ scores, int score_pitch) {
    static_assert(order::index_prefill == order::kind::serial_dot2 && order::cpu<order::index_sum>);
    static_assert(IDX_HEADS == 4 && BM == 32 && BN == 128);
    constexpr int B = 32, P = B/2, TM = 2, TN = 8;
    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

    const int first = (Long ? blockIdx.x : blockIdx.y) * BM;
    const int base  = (Long ? blockIdx.y : blockIdx.x) * BN;
    if (base > start + min(m - 1, first + BM - 1)) return;

    // Rows of 512 bytes, so ds_write2st64 reaches every pair from one base register.
    __shared__ __align__(16) uint32_t sq[P][BM * 4]; // 8 KB, [pair][query][head]
    __shared__ __align__(16) uint32_t sk[P][BN];     // 8 KB, [pair][key]

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 256);
    const int tm = tid >> 4, tn = tid & 15;
    const int strip = tid >> 1, part = (tid & 1) << 4;
    const int visible = start + m;

    // Long slices walk query tiles first and reuse the FP16 pairs from
    // dsa_store. For shorter slices the extra packing traffic costs more.
    // Repeat the final real query/key when loading a partial tile.
    const auto & row = rows[min(first + (strip >> 2), m - 1)];
    const float * qp = row.index_query + (strip & 3) * IDX_DIM + part;
    const __half * packed = reinterpret_cast<const __half *>(row.read + IDX_DIM) + (strip & 3) * IDX_DIM + part;
    const __half * kp = cache.index[cache.phys(min(base + strip, visible - 1))] + part;
    using qvec = std::conditional_t<Long, u32x4, float4>;
    qvec pq[Long ? 2 : 4];
    u32x4 pk[2];

    auto prefetch = [&](int d) {
        if constexpr (Long) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) pq[i] = reinterpret_cast<const u32x4 *>(packed + d)[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) pq[i] = reinterpret_cast<const float4 *>(qp + d)[i];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) pk[i] = reinterpret_cast<const u32x4 *>(kp + d)[i];
    };
    auto stage = [&]() {
        if constexpr (Long) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq[(part >> 1) + i][strip] = pq[i >> 2][i & 3];
        } else {
            auto pair = [](float a, float b) {
                return uint32_t(__half_as_ushort(__float2half(a))) | uint32_t(__half_as_ushort(__float2half(b))) << 16;
            };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sq[(part >> 1) + 2*i + 0][strip] = pair(pq[i].x, pq[i].y);
                sq[(part >> 1) + 2*i + 1][strip] = pair(pq[i].z, pq[i].w);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) sk[(part >> 1) + i][strip] = pk[i >> 2][i & 3];
    };

    float acc[TM][TN][4] = {};
    prefetch(0);
    #pragma unroll 1
    for (int d = 0; d < IDX_DIM; d += B) {
        stage();
        __syncthreads();
        if (d + B < IDX_DIM) prefetch(d + B);
        static_assert(P == 16 && IDX_DIM == 128 && TM == 2 && TN == 8);
        dsa_index_dot2(acc, (unsigned)(uintptr_t)&sq[0][tm*4], (unsigned)(uintptr_t)&sk[0][tn*4]);
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < TM; ++im) {
        const int t = first + tm + im * 16;
        if (t >= m) continue;
        const float4 iw = *(const float4 *)rows[t].index_weight;
        const float w[4] = {iw.x, iw.y, iw.z, iw.w};
        #pragma unroll
        for (int g = 0; g < TN / 4; ++g) {
            const int p = base + tn*4 + g*64;
            if (p > start + t) continue;
            using f32x4 = float __attribute__((ext_vector_type(4)));
            f32x4 v;
            float * dst = scores + size_t(t) * score_pitch + p;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s = 0.f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) s += fmaxf(acc[im][g*4+r][h], 0.f) * w[h];
                v[r] = s + 0.f;
            }
            // An aligned pitch holds the last whole quad. Selection reads
            // only the causal prefix, even if the final store crosses it.
            if (!(score_pitch & 3)) {
                *reinterpret_cast<f32x4 *>(dst) = v;
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (p + r <= start + t) dst[r] = v[r];
            }
        }
    }
}

// P0 radix select. Per-wave integer histograms and a descending scan
// refine a one-based rank, most significant byte first.
__device__ __forceinline__ unsigned dsa_cutoff(const float * scores, int n, unsigned & rank, int tx = threadIdx.x) {
    const int tid = tx, wave = tid/64, lane = tid%64;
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

// Inclusive integer scan. Four 16-lane DPP rows, then combine rows
// 0 -> 1 and 2 -> 3 before broadcasting the lower half to both upper rows.
__device__ __forceinline__ unsigned dsa_scan64(unsigned x) {
    x += __builtin_amdgcn_update_dpp(0u, x, 0x111, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x112, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x114, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x118, 0xf, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x142, 0xa, 0xf, true);
    x += __builtin_amdgcn_update_dpp(0u, x, 0x143, 0xc, 0xf, true);
    return x;
}

// 512-thread 2-pass (12-bit + LDS-compacted) radix select for wide rows.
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
    unsigned w_inc = dsa_scan64(my_sum);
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
            s = dsa_scan64(cnt);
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

        // n > INDEX_K, so the first stripe is complete. Prefetch the next
        // stripe while scanning this one. Clamp speculative reads to a full
        // quad and keep the original scalar tail for the last partial quad.
        static_assert(INDEX_K >= NT*4 && WAVE == 64);
        u32x4 next = __builtin_amdgcn_raw_buffer_load_b128(rS, unsigned(tid)*16u, 0u, 0);
        for (int base = 0; base < n; base += NT * 4) {
            const int p0 = base + tid * 4;
            unsigned k[4] = {0, 0, 0, 0};
            const u32x4 v = next;
            next = __builtin_amdgcn_raw_buffer_load_b128(rS, unsigned(min(p0 + NT*4, n4 - 4))*4u, 0u, 0);
            if (p0 + 3 < n) {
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
            // Inclusive within a wave. Each field is at most 256 in a wave, 2048 in a stripe.
            const unsigned pair = unsigned(c0) | (unsigned(c1) << 16);
            const unsigned inc = dsa_scan64(pair);
            // Alternate count arrays. The intervening stripe's barrier
            // protects reuse. Only LDS must finish before reading counts.
            int * wave_counts = counts[(base / (NT*4)) & 1];
            if (lane == 63) wave_counts[wave] = int(inc);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            unsigned at = inc - pair, advance = 0;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                const unsigned delta = unsigned(wave_counts[w]);
                if (w < wave) at += delta;
                advance += delta;
            }
            int at0 = off0 + int(at & 65535), at1 = off1 + int(at >> 16);
            off0 += int(advance & 65535); off1 += int(advance >> 16);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (e0[r]) sm.c.hi_pos[at0++] = p0 + r;
                if (e1[r]) { sm.c.eq_key[at1] = k[r]; sm.c.eq_pos[at1] = p0 + r; ++at1; }
            }
        }
        __syncthreads(); // All compacted keys and positions are now readable.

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
                s2 = dsa_scan64(cnt);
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
    #pragma unroll 1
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
            s = dsa_scan64(cnt);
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

// Pipelined QK of 4 queries x 2 keys on 8 lanes (order::mqa_sparse, QSTR=KSTR=HD+16=544 B).
// Overlaps r+1 ds_read_b128 loads with i=1 v_dot2_f32_f16 using fixed scratch v56..v79
// (shared with PV's scratch window, 0 extra VGPRs). Exact c=0..3, r=0..3 dot2 order per (i, h).
__device__ __forceinline__ void dsa_qk_4x2_dot2(
    unsigned aq, unsigned ak, float s[2][4]) {
    static_assert(HD == 256);
    #define DSA_QK_MID(n_off, n_off1, n_off2, n_off3) \
        "ds_read_b128 v[56:59], %[ak] offset:" #n_off "\n\t" \
        "s_waitcnt lgkmcnt(1)\n\t" \
        "v_dot2_f32_f16 %[a10], v64, v60, %[a10]\n\t" \
        "v_dot2_f32_f16 %[a10], v65, v61, %[a10]\n\t" \
        "v_dot2_f32_f16 %[a10], v66, v62, %[a10]\n\t" \
        "v_dot2_f32_f16 %[a10], v67, v63, %[a10]\n\t" \
        "ds_read_b128 v[64:67], %[aq] offset:" #n_off "\n\t" \
        "v_dot2_f32_f16 %[a11], v68, v60, %[a11]\n\t" \
        "v_dot2_f32_f16 %[a11], v69, v61, %[a11]\n\t" \
        "v_dot2_f32_f16 %[a11], v70, v62, %[a11]\n\t" \
        "v_dot2_f32_f16 %[a11], v71, v63, %[a11]\n\t" \
        "ds_read_b128 v[68:71], %[aq] offset:" #n_off1 "\n\t" \
        "v_dot2_f32_f16 %[a12], v72, v60, %[a12]\n\t" \
        "v_dot2_f32_f16 %[a12], v73, v61, %[a12]\n\t" \
        "v_dot2_f32_f16 %[a12], v74, v62, %[a12]\n\t" \
        "v_dot2_f32_f16 %[a12], v75, v63, %[a12]\n\t" \
        "ds_read_b128 v[72:75], %[aq] offset:" #n_off2 "\n\t" \
        "v_dot2_f32_f16 %[a13], v76, v60, %[a13]\n\t" \
        "v_dot2_f32_f16 %[a13], v77, v61, %[a13]\n\t" \
        "v_dot2_f32_f16 %[a13], v78, v62, %[a13]\n\t" \
        "v_dot2_f32_f16 %[a13], v79, v63, %[a13]\n\t" \
        "ds_read_b128 v[76:79], %[aq] offset:" #n_off3 "\n\t" \
        "ds_read_b128 v[60:63], %[ak] offset:" #n_off1 "\n\t"

    #define DSA_QK_I0 \
        "s_waitcnt lgkmcnt(1)\n\t" \
        "v_dot2_f32_f16 %[a00], v64, v56, %[a00]\n\t" \
        "v_dot2_f32_f16 %[a01], v68, v56, %[a01]\n\t" \
        "v_dot2_f32_f16 %[a02], v72, v56, %[a02]\n\t" \
        "v_dot2_f32_f16 %[a03], v76, v56, %[a03]\n\t" \
        "v_dot2_f32_f16 %[a00], v65, v57, %[a00]\n\t" \
        "v_dot2_f32_f16 %[a01], v69, v57, %[a01]\n\t" \
        "v_dot2_f32_f16 %[a02], v73, v57, %[a02]\n\t" \
        "v_dot2_f32_f16 %[a03], v77, v57, %[a03]\n\t" \
        "v_dot2_f32_f16 %[a00], v66, v58, %[a00]\n\t" \
        "v_dot2_f32_f16 %[a01], v70, v58, %[a01]\n\t" \
        "v_dot2_f32_f16 %[a02], v74, v58, %[a02]\n\t" \
        "v_dot2_f32_f16 %[a03], v78, v58, %[a03]\n\t" \
        "v_dot2_f32_f16 %[a00], v67, v59, %[a00]\n\t" \
        "v_dot2_f32_f16 %[a01], v71, v59, %[a01]\n\t" \
        "v_dot2_f32_f16 %[a02], v75, v59, %[a02]\n\t" \
        "v_dot2_f32_f16 %[a03], v79, v59, %[a03]\n\t"

    float a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
    float a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;
    asm volatile(
        "ds_read_b128 v[56:59], %[ak] offset:0\n\t"
        "ds_read_b128 v[64:67], %[aq] offset:0\n\t"
        "ds_read_b128 v[68:71], %[aq] offset:544\n\t"
        "ds_read_b128 v[72:75], %[aq] offset:1088\n\t"
        "ds_read_b128 v[76:79], %[aq] offset:1632\n\t"
        "ds_read_b128 v[60:63], %[ak] offset:544\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        "v_dot2_f32_f16 %[a00], v64, v56, 0\n\t"
        "v_dot2_f32_f16 %[a01], v68, v56, 0\n\t"
        "v_dot2_f32_f16 %[a02], v72, v56, 0\n\t"
        "v_dot2_f32_f16 %[a03], v76, v56, 0\n\t"
        "v_dot2_f32_f16 %[a00], v65, v57, %[a00]\n\t"
        "v_dot2_f32_f16 %[a01], v69, v57, %[a01]\n\t"
        "v_dot2_f32_f16 %[a02], v73, v57, %[a02]\n\t"
        "v_dot2_f32_f16 %[a03], v77, v57, %[a03]\n\t"
        "v_dot2_f32_f16 %[a00], v66, v58, %[a00]\n\t"
        "v_dot2_f32_f16 %[a01], v70, v58, %[a01]\n\t"
        "v_dot2_f32_f16 %[a02], v74, v58, %[a02]\n\t"
        "v_dot2_f32_f16 %[a03], v78, v58, %[a03]\n\t"
        "v_dot2_f32_f16 %[a00], v67, v59, %[a00]\n\t"
        "v_dot2_f32_f16 %[a01], v71, v59, %[a01]\n\t"
        "v_dot2_f32_f16 %[a02], v75, v59, %[a02]\n\t"
        "v_dot2_f32_f16 %[a03], v79, v59, %[a03]\n\t"
        "ds_read_b128 v[56:59], %[ak] offset:128\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        "v_dot2_f32_f16 %[a10], v64, v60, 0\n\t"
        "v_dot2_f32_f16 %[a10], v65, v61, %[a10]\n\t"
        "v_dot2_f32_f16 %[a10], v66, v62, %[a10]\n\t"
        "v_dot2_f32_f16 %[a10], v67, v63, %[a10]\n\t"
        "ds_read_b128 v[64:67], %[aq] offset:128\n\t"
        "v_dot2_f32_f16 %[a11], v68, v60, 0\n\t"
        "v_dot2_f32_f16 %[a11], v69, v61, %[a11]\n\t"
        "v_dot2_f32_f16 %[a11], v70, v62, %[a11]\n\t"
        "v_dot2_f32_f16 %[a11], v71, v63, %[a11]\n\t"
        "ds_read_b128 v[68:71], %[aq] offset:672\n\t"
        "v_dot2_f32_f16 %[a12], v72, v60, 0\n\t"
        "v_dot2_f32_f16 %[a12], v73, v61, %[a12]\n\t"
        "v_dot2_f32_f16 %[a12], v74, v62, %[a12]\n\t"
        "v_dot2_f32_f16 %[a12], v75, v63, %[a12]\n\t"
        "ds_read_b128 v[72:75], %[aq] offset:1216\n\t"
        "v_dot2_f32_f16 %[a13], v76, v60, 0\n\t"
        "v_dot2_f32_f16 %[a13], v77, v61, %[a13]\n\t"
        "v_dot2_f32_f16 %[a13], v78, v62, %[a13]\n\t"
        "v_dot2_f32_f16 %[a13], v79, v63, %[a13]\n\t"
        "ds_read_b128 v[76:79], %[aq] offset:1760\n\t"
        "ds_read_b128 v[60:63], %[ak] offset:672\n\t"
        DSA_QK_I0
        DSA_QK_MID(256, 800, 1344, 1888)
        DSA_QK_I0
        DSA_QK_MID(384, 928, 1472, 2016)
        DSA_QK_I0
        "s_waitcnt lgkmcnt(0)\n\t"
        "v_dot2_f32_f16 %[a10], v64, v60, %[a10]\n\t"
        "v_dot2_f32_f16 %[a11], v68, v60, %[a11]\n\t"
        "v_dot2_f32_f16 %[a12], v72, v60, %[a12]\n\t"
        "v_dot2_f32_f16 %[a13], v76, v60, %[a13]\n\t"
        "v_dot2_f32_f16 %[a10], v65, v61, %[a10]\n\t"
        "v_dot2_f32_f16 %[a11], v69, v61, %[a11]\n\t"
        "v_dot2_f32_f16 %[a12], v73, v61, %[a12]\n\t"
        "v_dot2_f32_f16 %[a13], v77, v61, %[a13]\n\t"
        "v_dot2_f32_f16 %[a10], v66, v62, %[a10]\n\t"
        "v_dot2_f32_f16 %[a11], v70, v62, %[a11]\n\t"
        "v_dot2_f32_f16 %[a12], v74, v62, %[a12]\n\t"
        "v_dot2_f32_f16 %[a13], v78, v62, %[a13]\n\t"
        "v_dot2_f32_f16 %[a10], v67, v63, %[a10]\n\t"
        "v_dot2_f32_f16 %[a11], v71, v63, %[a11]\n\t"
        "v_dot2_f32_f16 %[a12], v75, v63, %[a12]\n\t"
        "v_dot2_f32_f16 %[a13], v79, v63, %[a13]\n\t"
        : [a00]"=&v"(a00), [a01]"=&v"(a01), [a02]"=&v"(a02), [a03]"=&v"(a03),
          [a10]"=&v"(a10), [a11]"=&v"(a11), [a12]"=&v"(a12), [a13]"=&v"(a13)
        : [aq]"v"(aq), [ak]"v"(ak)
        : "v56","v57","v58","v59","v60","v61","v62","v63",
          "v64","v65","v66","v67","v68","v69","v70","v71",
          "v72","v73","v74","v75","v76","v77","v78","v79"
    );
    #undef DSA_QK_I0
    #undef DSA_QK_MID

    const float a[2][4] = {{a00, a01, a02, a03}, {a10, a11, a12, a13}};
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float x = a[i][h];
            x += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(x), 0x101f));
            x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x4e, 0xf, 0xf, true));
            x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0xb1, 0xf, 0xf, true));
            s[i][h] = x * (1.f / 16.f);
        }
}

// Pipelined zero-SGPR-spill PV for Split=true (WH=4, BK=16, KSTR=HD+16=544 B=68*8 B).
// Uses ping-pong ds_read2_b64 in v64..v79 and only 4 scratch SGPRs (s0..s3), with a
// per-step scalar rescale bitmask (sm16) and scalar branches skipping v_mul_f32 when scale==1.
template<int WH>
__device__ __forceinline__ void dsa_pv_16(
    float (&out)[WH][4], float p, float scale, unsigned sm16, unsigned vaddr) {
    if constexpr (WH == 4) {
    #define DSA_PV_RESCALE_H(h, s_sc) \
        "s_cmp_eq_u32 " #s_sc ", 0x3f800000\n\t" \
        "s_cbranch_scc1 1f\n\t" \
        "v_mul_f32 %[o" #h "0], " #s_sc ", %[o" #h "0]\n\t" \
        "v_mul_f32 %[o" #h "1], " #s_sc ", %[o" #h "1]\n\t" \
        "v_mul_f32 %[o" #h "2], " #s_sc ", %[o" #h "2]\n\t" \
        "v_mul_f32 %[o" #h "3], " #s_sc ", %[o" #h "3]\n\t" \
        "1:\n\t"

    #define DSA_PV_RESCALE_STEP(bit, l0, l1, l2, l3) \
        "s_bitcmp0_b32 %[sm], " #bit "\n\t" \
        "s_cbranch_scc1 2f\n\t" \
        "v_readlane_b32 s0, %[sc], " #l0 "\n\t" \
        "v_readlane_b32 s1, %[sc], " #l1 "\n\t" \
        "v_readlane_b32 s2, %[sc], " #l2 "\n\t" \
        "v_readlane_b32 s3, %[sc], " #l3 "\n\t" \
        DSA_PV_RESCALE_H(0, s0) \
        DSA_PV_RESCALE_H(1, s1) \
        DSA_PV_RESCALE_H(2, s2) \
        DSA_PV_RESCALE_H(3, s3) \
        "2:\n\t"

    #define DSA_PV_FMA_K(va, vb, k0, k1, k2, k3) \
        "v_readlane_b32 s0, %[p], " #k0 "\n\t" \
        "v_readlane_b32 s1, %[p], " #k1 "\n\t" \
        "v_readlane_b32 s2, %[p], " #k2 "\n\t" \
        "v_readlane_b32 s3, %[p], " #k3 "\n\t" \
        "v_fma_mix_f32 %[o00], " #va ", s0, %[o00] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o01], " #va ", s0, %[o01] op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o02], " #vb ", s0, %[o02] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o03], " #vb ", s0, %[o03] op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o10], " #va ", s1, %[o10] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o11], " #va ", s1, %[o11] op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o12], " #vb ", s1, %[o12] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o13], " #vb ", s1, %[o13] op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o20], " #va ", s2, %[o20] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o21], " #va ", s2, %[o21] op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o22], " #vb ", s2, %[o22] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o23], " #vb ", s2, %[o23] op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o30], " #va ", s3, %[o30] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o31], " #va ", s3, %[o31] op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o32], " #vb ", s3, %[o32] op_sel_hi:[1,0,0]\n\t" \
        "v_fma_mix_f32 %[o33], " #vb ", s3, %[o33] op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t"

    #define DSA_PV_STEP_MID(bit, c0,c1,c2,c3,c4,c5,c6,c7, n0,n3,n4,n7, r0,r1,r2,r3, a0,a1,a2,a3, b0,b1,b2,b3, d0,d1,d2,d3) \
        DSA_PV_RESCALE_STEP(bit, r0,r1,r2,r3) \
        "s_waitcnt lgkmcnt(1)\n\t" \
        DSA_PV_FMA_K(c0,c1, r0,r1,r2,r3) \
        DSA_PV_FMA_K(c2,c3, a0,a1,a2,a3) \
        "v_add_u32 %[vc], 2176, %[vc]\n\t" \
        "ds_read2_b64 v[" #n0 ":" #n3 "], %[vc] offset0:0 offset1:68\n\t" \
        "ds_read2_b64 v[" #n4 ":" #n7 "], %[vc] offset0:136 offset1:204\n\t" \
        "s_waitcnt lgkmcnt(2)\n\t" \
        DSA_PV_FMA_K(c4,c5, b0,b1,b2,b3) \
        DSA_PV_FMA_K(c6,c7, d0,d1,d2,d3)

    unsigned vc = vaddr;
    asm volatile(
        "ds_read2_b64 v[64:67], %[vc] offset0:0 offset1:68\n\t"
        "ds_read2_b64 v[68:71], %[vc] offset0:136 offset1:204\n\t"
        DSA_PV_STEP_MID( 0, v64,v65,v66,v67,v68,v69,v70,v71, 72,75,76,79,
                         0,16,32,48,  1,17,33,49,  2,18,34,50,  3,19,35,51)
        DSA_PV_STEP_MID( 4, v72,v73,v74,v75,v76,v77,v78,v79, 64,67,68,71,
                         4,20,36,52,  5,21,37,53,  6,22,38,54,  7,23,39,55)
        DSA_PV_STEP_MID( 8, v64,v65,v66,v67,v68,v69,v70,v71, 72,75,76,79,
                         8,24,40,56,  9,25,41,57, 10,26,42,58, 11,27,43,59)
        DSA_PV_RESCALE_STEP(12, 12,28,44,60)
        "s_waitcnt lgkmcnt(1)\n\t"
        DSA_PV_FMA_K(v72,v73, 12,28,44,60)
        DSA_PV_FMA_K(v74,v75, 13,29,45,61)
        "s_waitcnt lgkmcnt(0)\n\t"
        DSA_PV_FMA_K(v76,v77, 14,30,46,62)
        DSA_PV_FMA_K(v78,v79, 15,31,47,63)
        : [o00]"+v"(out[0][0]), [o01]"+v"(out[0][1]), [o02]"+v"(out[0][2]), [o03]"+v"(out[0][3]),
          [o10]"+v"(out[1][0]), [o11]"+v"(out[1][1]), [o12]"+v"(out[1][2]), [o13]"+v"(out[1][3]),
          [o20]"+v"(out[2][0]), [o21]"+v"(out[2][1]), [o22]"+v"(out[2][2]), [o23]"+v"(out[2][3]),
          [o30]"+v"(out[3][0]), [o31]"+v"(out[3][1]), [o32]"+v"(out[3][2]), [o33]"+v"(out[3][3]),
          [vc]"+v"(vc)
        : [p]"v"(p), [sc]"v"(scale), [sm]"s"(sm16)
        : "s0","s1","s2","s3","scc",
          "v64","v65","v66","v67","v68","v69","v70","v71",
          "v72","v73","v74","v75","v76","v77","v78","v79"
    );
    #undef DSA_PV_STEP_MID
    #undef DSA_PV_FMA_K
    #undef DSA_PV_RESCALE_STEP
    #undef DSA_PV_RESCALE_H
    }
}

// Physical K/V rows of each query's selected positions on this card, in the
// order of the selection: by position, then the ties at its cutoff. The padding of the last tile lies beyond the buffer,
// where a raw load returns zero.
constexpr int NO_ROW = 0x7fffff;
__global__ void dsa_own_rows(ref_kv cache, const int32_t * ids, int32_t * own, int32_t * count) {
    __shared__ int waves[4];
    const int t = blockIdx.x, tx = threadIdx.x;
    kv_scan scan(cache, ids + size_t(t)*INDEX_K, tx);
    if (!(tx%WAVE)) waves[tx/WAVE] = scan.total;
    __syncthreads();
    int at = scan.at, total = 0;
    for (int w = 0; w < 4; ++w) {
        if (w < tx/WAVE) at += waves[w];
        total += waves[w];
    }
    own += size_t(t)*INDEX_K;
    for (int j = 0; j < 8; ++j) if (cache.owns(scan.id[j])) own[at++] = cache.row(scan.id[j]);
    if (total+tx < (total+31)/32*32) own[total+tx] = NO_ROW;
    if (!tx) count[t] = total;
}

// Join the partial heads with those of rank^Hop, always in rank order. Before
// the last hop a card holds its own group and that of rank^2, and passes the
// second one on to next, unnormalized. inbox and next hold one part per group.
template<int Hop>
__global__ void dsa_join(activations * rows, float * part, const float * inbox, float * next, int rank, bool online) {
    constexpr bool last = 2*Hop == KV_NC;
    constexpr int groups = KV_NC/(2*Hop);
    const int t = blockIdx.x, j = threadIdx.x;
    #pragma unroll
    for (int q = 0; q < groups; ++q) {
        const int g = rank^(2*q);
        float * mine = part + (size_t(t)*kv_out::groups + (g>>1))*PART;
        const float * in = inbox + (size_t(t)*groups + (last && Hop > 1 ? 0 : g>>1))*PART;
        const float * zero = rank & Hop ? in : mine, * one = rank & Hop ? mine : in;
        float * out = last ? (online ? rows[t].online : rows[t].heads) : q ? next + size_t(t)*PART : mine;
        float top[LOCAL_Q], sum[LOCAL_Q];
        #pragma unroll 1
        for (int h = 0; h < LOCAL_Q; ++h) {
            const int m = LOCAL_Q*HD + 2*h;
            const kv_weights w(zero[m], zero[m+1], one[m], one[m+1], -INFINITY, ref_vec_exp);
            const float x = w(zero[h*HD+j], one[h*HD+j]);
            if constexpr (!last) if (q) QZ_XCK(qz_xck_store(rank, peer_k(rank, 2*Hop), XS_HOP2));
            out[h*HD+j] = last ? x*w.inv : x;
            if constexpr (!last) { top[h] = w.m; sum[h] = w.sum; }
        }
        if constexpr (!last) {
            // The maxima and sums are replaced only after every thread has read them.
            __syncthreads();
            if (!j) for (int h = 0; h < LOCAL_Q; ++h) {
                out[LOCAL_Q*HD+2*h] = top[h];
                out[LOCAL_Q*HD+2*h+1] = sum[h];
            }
        }
    }
    if constexpr (!last) {
        __threadfence_system();
        QZ_XCK(qz_xck_end(rank));
    }
}

// Sparse MQA attention over a selection, 256 threads, H heads x BK keys per tile.
// 3 groups per CU with a split cache (at most 84 VGPRs and 21 KB of LDS), otherwise 2.
// A split cache has all 16 heads in one block, so each key and value is loaded once.
// Phase 1: 4x2 QK tiles in FP16 pairs, 8 lanes each. KSTR = HD+16 avoids LDS bank conflicts.
// Phase 2: online softmax, one thread per head and key. The running maximum is a prefix maximum
//          over the tile's steps of 4 keys, so all exponentials are independent.
// Phase 3: PV. Each wave takes the heads whose weights it computed, straight from its registers.
__global__ void __launch_bounds__(256, KV_NC > 1 ? 3 : 2) __attribute__((amdgpu_waves_per_eu(KV_NC > 1 ? 3 : 2)))
dsa_attn_sparse(ref_kv cache, activations * __restrict__ rows, const int32_t * __restrict__ ids, int kv_cap,
                const int32_t * counts, kv_out dst) {
    // A split cache reads the compacted physical rows. Otherwise ids are
    // logical positions.
    constexpr bool Split = KV_NC > 1;
    static_assert(HD == 256 && WAVE == 64 && (LOCAL_Q == 8 || LOCAL_Q == 4) && INDEX_K % 32 == 0);
    static_assert(order::mqa_sparse == order::kind::online_dot2 && order::online_keys == 4);
    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    constexpr int H = Split ? HQ : 8, BK = 256 / H, WH = H / 4, QSTR = HD + 16, KSTR = HD + 16;
    static_assert(H % 4 == 0 && BK % 8 == 0 && WH * BK == WAVE);
    __shared__ __half sQ[H][QSTR];
    __shared__ __half sKV[BK][KSTR];
    __shared__ float sP[H][BK + 1];
    __shared__ int32_t s_ids[2][BK];

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 256);
    const int t = blockIdx.x;
    const int count = Split ? counts[t] : INDEX_K, stop = (count + BK-1)/BK*BK;
    auto place = [&](int id) { return Split ? id : cache.phys(id); };
    const auto rIDs = m5_buf_rsrc(ids + size_t(t) * INDEX_K, uint32_t(INDEX_K * 4));
    const auto rK = m5_buf_rsrc((const void *)cache.key,   uint32_t(size_t(kv_cap) * HD * 2));
    const auto rV = m5_buf_rsrc((const void *)cache.value, uint32_t(size_t(kv_cap) * HD * 2));

    if (tid < BK)
        s_ids[0][tid] = stop ? place(__builtin_amdgcn_raw_buffer_load_b32(rIDs, unsigned(tid) * 4u, 0u, 0)) : NO_ROW;

    #pragma unroll
    for (int it = 0; it < H / 4; ++it) {
        const int idx = tid + it * 256;
        const int h = idx >> 6, qc4 = (idx & 63) << 2;
        const float4 q = *(const float4 *)(rows[t].query + (h % MQ) * HD + qc4);
        const auto pair = [](float a, float b) {
            return uint32_t(__half_as_ushort(__float2half(a))) | uint32_t(__half_as_ushort(__float2half(b))) << 16;
        };
        *(uint2 *)&sQ[h][qc4] = make_uint2(pair(q.x, q.y), pair(q.z, q.w));
    }
    __syncthreads();

    const int kv_c8 = tid & 31, kv_k0 = tid >> 5;
    const unsigned col_off = unsigned(kv_c8) * 16u;
    u32x4 pk[BK / 8];
    int next_id = (tid < BK && stop > BK) ? (int)__builtin_amdgcn_raw_buffer_load_b32(rIDs, unsigned(tid) * 4u, BK * 4u, 0) : 0;

    auto prefetch_kv = [&](const auto & rBuf, int id_buf) {
        #pragma unroll
        for (int i = 0; i < BK / 8; ++i) {
            const int p = s_ids[id_buf][kv_k0 + i * 8];
            pk[i] = __builtin_amdgcn_raw_buffer_load_b128(rBuf, unsigned(p) * 512u + col_off, 0u, 0);
        }
    };

    prefetch_kv(rK, 0);
    if (tid < BK) s_ids[1][tid] = stop > BK ? place(next_id) : NO_ROW;

    const int qk_h0 = tid / (BK * 4) * 4;
    const int qk_k0 = (tid >> 3) % (BK / 2) * 2;
    const int qk_l8 = tid & 7;
    const unsigned qk_aq = (unsigned)(uintptr_t)&sQ[qk_h0][qk_l8 * 8];
    const unsigned qk_ak = (unsigned)(uintptr_t)&sKV[qk_k0][qk_l8 * 8];
    const int pv_h0 = (__builtin_amdgcn_readfirstlane(tid) >> 6) * WH;
    const int pv_d0 = (tid & 63) * 4;
    const unsigned pv_vaddr = (unsigned)(uintptr_t)&sKV[0][pv_d0];
    float out[WH][4] = {};
    float hi = -INFINITY, v_sum = 0.f, sum[WH] = {};  // hi: this lane's head in phase 2; v_sum: lane mh*BK sum in Split mode
    int id_buf = 0;

    #pragma unroll 1
    for (int base0 = 0; base0 < stop; base0 += BK) {
        #pragma unroll
        for (int i = 0; i < BK / 8; ++i) *(u32x4 *)&sKV[kv_k0 + i * 8][kv_c8 * 8] = pk[i];
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        prefetch_kv(rV, id_buf);
        if (base0 + 2 * BK < stop && tid < BK)
            next_id = (int)__builtin_amdgcn_raw_buffer_load_b32(rIDs, unsigned(tid) * 4u, unsigned(base0 + 2 * BK) * 4u, 0);

        float s[2][4];
        dsa_qk_4x2_dot2(qk_aq, qk_ak, s);
        if (qk_l8 == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sP[qk_h0 + i][qk_k0 + 0] = s[0][i];
                sP[qk_h0 + i][qk_k0 + 1] = s[1][i];
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

        #pragma unroll
        for (int i = 0; i < BK / 8; ++i) *(u32x4 *)&sKV[kv_k0 + i * 8][kv_c8 * 8] = pk[i];
        const int nid_buf = id_buf ^ 1;
        if (base0 + BK < stop) prefetch_kv(rK, nid_buf);

        // Lanes of one wave: WH heads x BK/4 steps x 4 keys.
        const int key = tid % BK;
        const bool live = !Split || base0 + key < count;
        const float z = live ? sP[tid / BK][key] : -INFINITY;
        float mx = fmaxf(z, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(z), 0x4e, 0xf, 0xf, true)));
        mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(mx), 0xb1, 0xf, 0xf, true)));
        if constexpr (Split) {
            // BK == 16 fits one DPP row: row_shr:4 and row_shr:8 replace ds_bpermute_b32.
            mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(mx), __float_as_uint(mx), 0x114, 0xf, 0xe, false)));
            mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(mx), __float_as_uint(mx), 0x118, 0xf, 0xc, false)));
            const float next = fmaxf(hi, mx);
            const float old = __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(hi), __float_as_uint(next), 0x114, 0xf, 0xe, false));
            const float next_hi = __shfl(next, 15, 16);
            const float p = live ? ref_vec_exp(z - next) : 0.f;
            float total = p + __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(p), 0x4e, 0xf, 0xf, true));
            total += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0xb1, 0xf, 0xf, true));
            const bool need_sc = !(old == next || (base0 == 0 && key < 4));
            const float scale = need_sc ? ref_vec_exp(old - next) : 1.f;
            const uint64_t sm64 = __ballot(need_sc);
            unsigned sm16 = uint32_t(sm64) | uint32_t(sm64 >> 32);
            sm16 = __builtin_amdgcn_readfirstlane((sm16 | (sm16 >> 16)) & 0xffffu);

            // Lanes mh*16 pull steps 1..3 via DPP row_shl:4/8/12 and accumulate sum in parallel.
            const float sc1 = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(scale), 0x104, 0xf, 0xf, true));
            const float to1 = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0x104, 0xf, 0xf, true));
            const float sc2 = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(scale), 0x108, 0xf, 0xf, true));
            const float to2 = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0x108, 0xf, 0xf, true));
            const float sc3 = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(scale), 0x10c, 0xf, 0xf, true));
            const float to3 = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0x10c, 0xf, 0xf, true));
            v_sum = fmaf(scale, v_sum, total);
            v_sum = fmaf(sc1,   v_sum, to1);
            v_sum = fmaf(sc2,   v_sum, to2);
            v_sum = fmaf(sc3,   v_sum, to3);
            hi = next_hi;
            // Wait only for V ds_write_b128 so next-tile K prefetch overlaps PV.
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

            dsa_pv_16(out, p, scale, sm16, pv_vaddr);
        } else {
            #pragma unroll
            for (int s = 4; s < BK; s *= 2) {
                const float below = __shfl_up(mx, s, BK);
                if (key >= s) mx = fmaxf(mx, below);
            }
            const float next = fmaxf(hi, mx), below = __shfl_up(next, 4, BK);
            const float old = key < 4 ? hi : below;
            const float p = live ? ref_vec_exp(z - next) : 0.f;
            float total = p + __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(p), 0x4e, 0xf, 0xf, true));
            total += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0xb1, 0xf, 0xf, true));
            const float scale = old == next || (base0 == 0 && key < 4) ? 1.f : ref_vec_exp(old - next);
            hi = __shfl(next, BK - 1, BK);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

            auto lane = [](float x, int i) { return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(x), i)); };
            #pragma unroll
            for (int step = 0; step < BK / 4; ++step) {
                #pragma unroll
                for (int mh = 0; mh < WH; ++mh) {
                    const int at = mh * BK + step * 4;
                    const float sc = lane(scale, at);
                    if (sc != 1.f) {
                        out[mh][0] *= sc; out[mh][1] *= sc; out[mh][2] *= sc; out[mh][3] *= sc;
                    }
                    sum[mh] = fmaf(sc, sum[mh], lane(total, at));
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint2 v4 = *(const uint2 *)&sKV[step * 4 + k][pv_d0];
                    const float2 v01 = __half22float2(*reinterpret_cast<const __half2 *>(&v4.x));
                    const float2 v23 = __half22float2(*reinterpret_cast<const __half2 *>(&v4.y));
                    #pragma unroll
                    for (int mh = 0; mh < WH; ++mh) {
                        const float w = lane(p, mh * BK + step * 4 + k);
                        out[mh][0] = fmaf(v01.x, w, out[mh][0]);
                        out[mh][1] = fmaf(v01.y, w, out[mh][1]);
                        out[mh][2] = fmaf(v23.x, w, out[mh][2]);
                        out[mh][3] = fmaf(v23.y, w, out[mh][3]);
                    }
                }
            }
        }
        if (base0 + 2 * BK < stop && tid < BK) s_ids[id_buf][tid] = place(next_id);
        id_buf = nid_buf;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }

    if constexpr (Split) {
        #pragma unroll
        for (int mh = 0; mh < WH; ++mh) {
            const int h = pv_h0 + mh, g = h % LOCAL_Q;
            float * to = dst.at(cache.rank, t, h / LOCAL_Q);
            *(float4 *)(to + g * HD + pv_d0) = make_float4(out[mh][0], out[mh][1], out[mh][2], out[mh][3]);
            if ((tid & 63) == mh * BK) *(float2 *)(to + LOCAL_Q*HD + g*2) = make_float2(hi, v_sum);
        }
        __threadfence_system();
        return;
    }
    #pragma unroll
    for (int mh = 0; mh < WH; ++mh) {
        const int h = pv_h0 + mh;
        if (h < LOCAL_Q) {
            const float inv = 1.f / sum[mh];
            *(float4 *)(rows[t].heads + h * HD + pv_d0) =
                make_float4(out[mh][0] * inv, out[mh][1] * inv, out[mh][2] * inv, out[mh][3] * inv);
        }
    }
}

// Exact XOR (1, 16, 8, 4, 2) dot product for 2 queries x 1 key in registers (zero shuffles!).
__device__ __forceinline__ void dsa_qk_2x1_exact(
    const float * q0, const float * q1, const __half * k0, float & s0, float & s1) {
    float t0[4] = {}, t1[4] = {};
    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int cbase = half * 8;
        #pragma unroll 1
        for (int sb = 0; sb < 2; ++sb) {
            const int c = cbase + sb * 4;
            float a0[4] = {}, a1[4] = {}, b0[4] = {}, b1[4] = {};
            #pragma unroll 2
            for (int r = 0; r < 8; ++r) {
                const int o0 = r * 32 + c;
                const float4 q0a = *(const float4 *)(q0 + o0);
                const float4 q1a = *(const float4 *)(q1 + o0);
                const uint2  ka  = *(const uint2 *)(k0 + o0);
                const float2 ka0 = __half22float2(*reinterpret_cast<const __half2 *>(&ka.x));
                const float2 ka1 = __half22float2(*reinterpret_cast<const __half2 *>(&ka.y));
                a0[0] = fmaf(q0a.x, ka0.x, a0[0]); a0[1] = fmaf(q0a.y, ka0.y, a0[1]);
                a0[2] = fmaf(q0a.z, ka1.x, a0[2]); a0[3] = fmaf(q0a.w, ka1.y, a0[3]);
                a1[0] = fmaf(q1a.x, ka0.x, a1[0]); a1[1] = fmaf(q1a.y, ka0.y, a1[1]);
                a1[2] = fmaf(q1a.z, ka1.x, a1[2]); a1[3] = fmaf(q1a.w, ka1.y, a1[3]);

                const int o1 = o0 + 16;
                const float4 q0b = *(const float4 *)(q0 + o1);
                const float4 q1b = *(const float4 *)(q1 + o1);
                const uint2  kb  = *(const uint2 *)(k0 + o1);
                const float2 kb0 = __half22float2(*reinterpret_cast<const __half2 *>(&kb.x));
                const float2 kb1 = __half22float2(*reinterpret_cast<const __half2 *>(&kb.y));
                b0[0] = fmaf(q0b.x, kb0.x, b0[0]); b0[1] = fmaf(q0b.y, kb0.y, b0[1]);
                b0[2] = fmaf(q0b.z, kb1.x, b0[2]); b0[3] = fmaf(q0b.w, kb1.y, b0[3]);
                b1[0] = fmaf(q1b.x, kb0.x, b1[0]); b1[1] = fmaf(q1b.y, kb0.y, b1[1]);
                b1[2] = fmaf(q1b.z, kb1.x, b1[2]); b1[3] = fmaf(q1b.w, kb1.y, b1[3]);
            }
            const float q0e = (a0[0] + a0[1]) + (b0[0] + b0[1]);
            const float q0o = (a0[2] + a0[3]) + (b0[2] + b0[3]);
            const float q1e = (a1[0] + a1[1]) + (b1[0] + b1[1]);
            const float q1o = (a1[2] + a1[3]) + (b1[2] + b1[3]);
            if (sb == 0) {
                t0[0] = half ? (t0[0] + q0e) : q0e; t0[2] = half ? (t0[2] + q0o) : q0o;
                t1[0] = half ? (t1[0] + q1e) : q1e; t1[2] = half ? (t1[2] + q1o) : q1o;
            } else {
                t0[1] = half ? (t0[1] + q0e) : q0e; t0[3] = half ? (t0[3] + q0o) : q0o;
                t1[1] = half ? (t1[1] + q1e) : q1e; t1[3] = half ? (t1[3] + q1o) : q1o;
            }
        }
    }
    s0 = ((t0[0] + t0[1]) + (t0[2] + t0[3])) * (1.f / 16.f);
    s1 = ((t1[0] + t1[1]) + (t1[2] + t1[3])) * (1.f / 16.f);
}

// 3-phase register-tiled exact dense causal MQA attention (BM=32, BK=32, 512 threads, 1 head/WG).
// Phase 1: 2x1 exact stride-32 FMA + XOR(1,16,8,4,2) tree in registers (zero cross-lane shuffles).
// Phase 2: 128-thread quad-DPP 4-key online softmax (4x parallel ref_vec_exp).
// Phase 3: 4x4 register-tiled PV with wave-uniform sScale/sP and shared unioned sKV (55.3 KB LDS).
__global__ void __launch_bounds__(512, 1)
dsa_attn_dense(ref_kv cache, activations * __restrict__ rows, int start, int m, int kv_cap, kv_out dst) {
    // Keys count this card's own rows. Each half of a tile stays in one page.
    static_assert(HD == 256 && WAVE == 64 && (LOCAL_Q == 8 || LOCAL_Q == 4));
    static_assert(order::mqa_prefill == order::kind::online_f32 && order::online_keys == 4);
    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    constexpr int BM = 32, BK = 32, QSTR = HD + 4, KSTR = HD + 4;
    static_assert(KV_PAGE % (BK/2) == 0);
    __shared__ float sQ[BM][QSTR];            // 33280 B
    __shared__ __half sKV[BK][KSTR];          // 16640 B (unioned K then V, 2-bank stride -> 0 conflicts)
    __shared__ float sP[BM][BK + 1];          //  4224 B
    __shared__ float sScale[BM][8];           //  1024 B
    __shared__ float sInv[BM];                //   128 B

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 512);
    const int h = blockIdx.y;
    const int n_blocks = (m + BM - 1) / BM;
    const int bidx = n_blocks - 1 - (int)blockIdx.x;
    const int t0 = bidx * BM;
    const int n_max = cache.owned(start + min(m - 1, t0 + BM - 1) + 1);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 512;
        const int qr = idx >> 6, qc4 = (idx & 63) << 2;
        const int row = t0 + qr;
        *(float4 *)&sQ[qr][qc4] = (row < m) ? *(const float4 *)(rows[row].query + h * HD + qc4)
                                            : make_float4(0.f, 0.f, 0.f, 0.f);
    }

    const int kv_c8 = tid & 31, kv_k0 = tid >> 5;
    const auto rK = m5_buf_rsrc((const void *)cache.key,   uint32_t(size_t(kv_cap) * HD * 2));
    const auto rV = m5_buf_rsrc((const void *)cache.value, uint32_t(size_t(kv_cap) * HD * 2));

    // Byte offset of row 16 of the tile, less 16 rows.
    auto upper = [&](int base, unsigned pb) {
        if constexpr (KV_PAGE % BK == 0) return pb;
        else return base+16 < n_max ? unsigned(cache.row(cache.nth(base+16)) - 16) * 512u : pb;
    };
    u32x4 pk0, pk1, pv0, pv1;
    auto prefetch_k = [&](int base) {
        const unsigned pb = unsigned(cache.row(cache.nth(base))) * 512u, pb1 = upper(base, pb);
        const unsigned off0 = (base + kv_k0 < n_max)      ? (pb + unsigned(kv_k0 * 512 + kv_c8 * 16)) : 0xffffffffu;
        const unsigned off1 = (base + kv_k0 + 16 < n_max) ? (pb1 + unsigned((kv_k0 + 16) * 512 + kv_c8 * 16)) : 0xffffffffu;
        pk0 = __builtin_amdgcn_raw_buffer_load_b128(rK, off0, 0u, 0);
        pk1 = __builtin_amdgcn_raw_buffer_load_b128(rK, off1, 0u, 0);
    };
    auto prefetch_v = [&](int base) {
        const unsigned pb = unsigned(cache.row(cache.nth(base))) * 512u, pb1 = upper(base, pb);
        const unsigned off0 = (base + kv_k0 < n_max)      ? (pb + unsigned(kv_k0 * 512 + kv_c8 * 16)) : 0xffffffffu;
        const unsigned off1 = (base + kv_k0 + 16 < n_max) ? (pb1 + unsigned((kv_k0 + 16) * 512 + kv_c8 * 16)) : 0xffffffffu;
        pv0 = __builtin_amdgcn_raw_buffer_load_b128(rV, off0, 0u, 0);
        pv1 = __builtin_amdgcn_raw_buffer_load_b128(rV, off1, 0u, 0);
    };

    const int qk_r0 = (tid >> 5) * 2;
    const int qk_c  = tid & 31;
    const int pv_m0 = (__builtin_amdgcn_readfirstlane(tid) >> 6) * 4;
    const int pv_d0 = (tid & 63) * 4;
    float out[4][4] = {};
    float hi = -INFINITY, sum = 0.f;

    prefetch_k(0);

    #pragma unroll 1
    for (int base0 = 0; base0 < n_max; base0 += BK) {
        *(u32x4 *)&sKV[kv_k0][kv_c8 * 8] = pk0;
        *(u32x4 *)&sKV[kv_k0 + 16][kv_c8 * 8] = pk1;
        __syncthreads();
        prefetch_v(base0);

        float s0, s1;
        dsa_qk_2x1_exact(sQ[qk_r0], sQ[qk_r0 + 1], sKV[qk_c], s0, s1);
        const int n0 = (t0 + qk_r0 + 0 < m) ? cache.owned(start + t0 + qk_r0 + 1) : 0;
        const int n1 = (t0 + qk_r0 + 1 < m) ? cache.owned(start + t0 + qk_r0 + 2) : 0;
        sP[qk_r0 + 0][qk_c] = (base0 + qk_c < n0) ? s0 : -INFINITY;
        sP[qk_r0 + 1][qk_c] = (base0 + qk_c < n1) ? s1 : -INFINITY;
        __syncthreads();

        *(u32x4 *)&sKV[kv_k0][kv_c8 * 8] = pv0;
        *(u32x4 *)&sKV[kv_k0 + 16][kv_c8 * 8] = pv1;
        if (base0 + BK < n_max) prefetch_k(base0 + BK);

        if (tid < BM * 4) {
            const int qr = tid >> 2, k4 = tid & 3;
            const int n_rq = (t0 + qr < m) ? cache.owned(start + t0 + qr + 1) : 0;
            #pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                const int base = base0 + step * 4;
                if (base >= n_rq) {
                    if (!k4) sScale[qr][step] = 1.f;
                    sP[qr][step * 4 + k4] = 0.f;
                    continue;
                }
                const float z = sP[qr][step * 4 + k4];
                float mx = fmaxf(z, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(z), 0x4e, 0xf, 0xf, true)));
                mx = fmaxf(mx, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(mx), 0xb1, 0xf, 0xf, true)));
                const float next = fmaxf(hi, mx);
                const float p = (base + k4 < n_rq) ? ref_vec_exp(z - next) : 0.f;
                sP[qr][step * 4 + k4] = p;
                float total = p + __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(p), 0x4e, 0xf, 0xf, true));
                total += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(total), 0xb1, 0xf, 0xf, true));
                float scale = 1.f;
                if (base == 0) {
                    sum = total;
                } else if (hi == next) {
                    sum = fmaf(1.f, sum, total);
                } else {
                    scale = ref_vec_exp(hi - next);
                    sum = fmaf(scale, sum, total);
                }
                if (!k4) sScale[qr][step] = scale;
                hi = next;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int step = 0; step < 8; ++step) {
            #pragma unroll
            for (int mq = 0; mq < 4; ++mq) {
                const float sc_m = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sScale[pv_m0 + mq][step])));
                if (sc_m != 1.f) {
                    out[mq][0] *= sc_m; out[mq][1] *= sc_m; out[mq][2] *= sc_m; out[mq][3] *= sc_m;
                }
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint2 v4 = *(const uint2 *)&sKV[step * 4 + k][pv_d0];
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2 *>(&v4.x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2 *>(&v4.y));
                #pragma unroll
                for (int mq = 0; mq < 4; ++mq) {
                    const float p = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(sP[pv_m0 + mq][step * 4 + k])));
                    out[mq][0] = fmaf(v01.x, p, out[mq][0]);
                    out[mq][1] = fmaf(v01.y, p, out[mq][1]);
                    out[mq][2] = fmaf(v23.x, p, out[mq][2]);
                    out[mq][3] = fmaf(v23.y, p, out[mq][3]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (KV_NC > 1) {
        float * to = dst.at(cache.rank, t0, h/LOCAL_Q);
        const int g = h%LOCAL_Q, qr = tid >> 2;
        if (tid < BM * 4 && (tid & 3) == 0 && t0 + qr < m)
            *(float2 *)(to + qr*kv_out::stride + LOCAL_Q*HD + 2*g) = make_float2(hi, sum);
        #pragma unroll
        for (int mq = 0; mq < 4; ++mq) if (t0 + pv_m0 + mq < m)
            *(float4 *)(to + (pv_m0 + mq)*kv_out::stride + g*HD + pv_d0) = make_float4(out[mq][0], out[mq][1], out[mq][2], out[mq][3]);
        __threadfence_system();
        return;
    }
    if (tid < BM * 4 && (tid & 3) == 0) sInv[tid >> 2] = 1.f / sum;
    __syncthreads();
    #pragma unroll
    for (int mq = 0; mq < 4; ++mq) {
        const int row = t0 + pv_m0 + mq;
        if (row < m) {
            const float inv = sInv[pv_m0 + mq];
            *(float4 *)(rows[row].heads + h * HD + pv_d0) =
                make_float4(out[mq][0] * inv, out[mq][1] * inv, out[mq][2] * inv, out[mq][3] * inv);
        }
    }
}

// Validation only. Compare R1's cached row before the two-pass
// diagnostic writes its attention output into the same space.
__global__ void dsa_cache_check(ref_kv cache, int start, const activations * rows, int * error) {
    const int t = blockIdx.x, j = threadIdx.x;
    const auto * copy = (const __half *) rows[t].two_pass;
    const bool own = cache.owns(start+t);
    const int row = own ? cache.row(start+t) : 0;
    if ((own && __half_as_ushort(cache.key[row][j]) != __half_as_ushort(copy[j])) ||
        (own && __half_as_ushort(cache.value[row][j]) != __half_as_ushort(copy[HD+j])) ||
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

static void dsa_cache(engine_card & k, const ref_layer & l, int start, int m, float eps, prefill_mode mode) {
    auto * rows = k.rows;
    if (mode != prefill_mode::r1) {
        ref_layer_norm<<<m, WAVE>>>(rows->index_key, rows->read, IDX_DIM, eps, l.k_norm, l.k_bias, LD);
        if (start + m > DSA_LONG) dsa_store<true><<<m, HD>>>(l.cache, start, rows);
        else                      dsa_store<false><<<m, HD>>>(l.cache, start, rows);
    }
    if (mode == prefill_mode::fast) return;
    for (int t = 0; t < m; ++t) {
        auto & b = rows[t];
        ref_layer_norm<<<1, WAVE>>>(b.index_key, b.read, IDX_DIM, eps, l.k_norm, l.k_bias);
        auto * tmp = (__half *) b.two_pass;
        const ref_kv copy{(__half (*)[HD]) tmp, (__half (*)[HD]) (tmp+HD), (__half (*)[IDX_DIM]) (tmp+2*HD), nullptr, k.rank};
        const bool check = mode == prefill_mode::check;
        ref_store_kv<<<1, HD>>>(check ? copy : l.cache, check ? 0 : start+t, b.key, b.value, b.read);
    }
    if (mode == prefill_mode::check) {
        // Borrow four ID slots for mismatch locations until the router runs.
        static_assert(USED >= 4);
        ref_check(hipMemsetAsync(rows->ids, 0x7f, 4*sizeof(int)), "reset DSA checks");
        dsa_cache_check<<<m, HD>>>(l.cache, start, rows, rows->ids);
    }
}

// P2P push of selected top-2048 key IDs for split prefill indexing.
__global__ void dsa_push_ids(const int32_t * __restrict__ src, int32_t * __restrict__ dst, int rows,
                             [[maybe_unused]] int rank, [[maybe_unused]] int hop) {
    const int t = blockIdx.x;
    if (t >= rows) return;
    static_assert(INDEX_K % 4 == 0);
    for (int j = 4*threadIdx.x; j < INDEX_K; j += 4*blockDim.x) {
        int4 v;
        __builtin_memcpy(&v, src + size_t(t)*INDEX_K + j, sizeof(v));
        QZ_XCK(qz_xck_store(rank, peer_k(rank, hop), hop == 1 ? XS_PUSH : XS_HOP2));
        __builtin_memcpy(dst + size_t(t)*INDEX_K + j, &v, sizeof(v));
    }
    __threadfence_system();
    QZ_XCK(qz_xck_end(rank));
}

// Minimum prefix length where splitting prefill indexing between the cards beats the P2P ID swap.
constexpr int P1_SPLIT_MIN = 8192;

// Each tile ends at its own visible prefix. No score for padding or a
// future position is consumed, even at the dense-to-sparse transition.
static int dsa_tile(int start, int left, bool batch_sparse = false, bool split_sparse = false) {
    if (start < INDEX_K) return std::min(left, INDEX_K-start);
    if (split_sparse && start >= P1_SPLIT_MIN) return left;
    if (batch_sparse) return std::min(left, std::min(DSA_ROWS, 120));
    const int limit = std::min(left, DSA_ROWS);
    return std::min(limit, std::max(1, DSA_FLOATS/(start+limit)));
}

// floats: score space. More rows per launch keep every CU busy, above all in the select, which
// has one block per row.
static void dsa_index_slice(engine_card & k, ref_kv cache, int first, int start, int row_off, int row_count, size_t floats, bool pad) {
    if (row_count <= 0) return;
    auto * b = k.rows + first + row_off;
    const int slice_start = start + row_off;
    const int slice_stride = slice_start + row_count;
    const int sub_cap = int(std::max<size_t>(1, floats / slice_stride));
    const int sub_m = (sub_cap < row_count && sub_cap >= 32) ? (sub_cap & ~31) : std::min(row_count, sub_cap);
    for (int off = 0; off < row_count; off += sub_m) {
        const int cur = std::min(sub_m, row_count - off);
        const int cur_start = slice_start + off;
        const int cur_stride = cur_start + cur;
        // Skew score rows by 128 bytes when the slice has room. The
        // grid and causal bounds still use logical positions. Preserve the
        // selected slice height and the contiguous layout of diagnostic taps.
        const int pitch = pad && size_t(cur)*(cur_stride + 32) <= floats ? cur_stride + 32 : cur_stride;
        if (cur_stride > DSA_LONG)
            dsa_index_fast<32, 128, true><<<dim3((cur + 31) / 32, (cur_stride + 127) / 128), 256>>>(
                cache, b + off, cur_start, cur, k.dsa_scores, pitch);
        else
            dsa_index_fast<32, 128, false><<<dim3((cur_stride + 127) / 128, (cur + 31) / 32), 256>>>(
                cache, b + off, cur_start, cur, k.dsa_scores, pitch);
        if (cur_stride > 3072)
            dsa_select_wide<<<cur, 512>>>(k.dsa_scores, k.dsa_ids + size_t(row_off + off) * INDEX_K, cur_start, pitch);
        else
            dsa_select<<<cur, 256>>>(k.dsa_scores, k.dsa_ids + size_t(row_off + off) * INDEX_K, cur_start, pitch);
    }
}

static void dsa_sparse(ref_kv cache, activations * rows, const int32_t * ids, int capacity,
                       const int32_t * counts, kv_out dst, int m) {
    dsa_attn_sparse<<<m, 256>>>(cache, rows, ids, capacity, counts, dst);
}

// The fast kernels over rows whose selection (if any) is in dsa_ids.
static void dsa_attend(engine_card & k, ref_kv cache, int first, int start, int m, float * peer) {
    auto * b = k.rows + first;
    // A physical row can be well above the visible logical prefix.
    const int capacity = int(k.table.size()) * KV_PAGE;
    const kv_out dst{k.kv_part + size_t(first)*kv_out::stride, peer + size_t(first)*kv_out::stride};
    if (start < INDEX_K) {
        dsa_attn_dense<<<dim3((m + 31) / 32, MQ), 512>>>(cache, b, start, m, capacity, dst);
        return;
    }
    if (KV_NC > 1) dsa_own_rows<<<m, 256>>>(cache, k.dsa_ids, k.dsa_own, k.dsa_count);
    dsa_sparse(cache, b, KV_NC > 1 ? k.dsa_own : k.dsa_ids, capacity, k.dsa_count, dst, m);
}

static void dsa_run(engine_card & k, ref_kv cache, int first, int start, int m, float * peer, size_t floats, bool pad) {
    if (start >= INDEX_K) dsa_index_slice(k, cache, first, start, 0, m, floats, pad);
    dsa_attend(k, cache, first, start, m, peer);
}

// R1 on the same inputs. A check compares it with the fast answer.
static void dsa_reference(engine_card & k, ref_kv cache, int first, int start, int m, bool check, bool pair, float * peer) {
    auto * b = k.rows + first;
    const bool sparse = start >= INDEX_K;
    const int stride = start+m;
    for (int t = 0; t < m && (sparse || pair); ++t) {
        const int n = start+t+1;
        if (sparse) {
            auto * scores = k.dsa_scores+t*stride;
            auto * ids = k.dsa_ids+t*INDEX_K;
            float * ref = check ? k.index_scores : scores;
            int * selected = check ? k.index_ids : ids;
            ref_prefill_index<<<(n+255)/256, 256>>>(cache, b+t, n, ref);
            ref_index_select<true><<<1, 1>>>(ref, n, selected, k.keep);
            if (check) dsa_compare<<<(n+255)/256, 256>>>(scores, ids, ref, selected, n, first+t, k.rows->ids);
        }
        // Original two-pass R1 on exactly these inputs and this same set.
        // It has no split form, since its sums run over the whole prefix.
        if (pair && KV_NC == 1) {
            ref_scores<<<dim3(n, LOCAL_Q), 32>>>(cache, b[t].query, sparse ? k.keep : nullptr, k.scores, n);
            ref_softmax<<<LOCAL_Q, 8>>>(k.scores, n);
            ref_attend<<<dim3(HD, LOCAL_Q), 32>>>(cache, k.scores, n, b[t].two_pass);
        }
    }
    ref_online<<<dim3(MQ, m), 128>>>(cache, b, sparse ? k.dsa_ids : nullptr, start, check ? b->online : b->heads,
                                    kv_out{k.kv_part + size_t(first)*kv_out::stride, peer + size_t(first)*kv_out::stride});
}
