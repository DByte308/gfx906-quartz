// Attention index stages of the decode megakernels, included inside m5.
#pragma once
#pragma clang fp contract(off)

// Reduce the four 16-lane sums of every row at once (XOR 8, 4, 2, 1).
// After the first step both halves of a group agree, so the second one can
// leave sum h in lanes 4h..4h+3 of a single register: a bank mask limits
// the write, not the lanes that are read. A DPP read needs two wait states
// after the write, which the compiler does not insert inside inline code.
#define M5_ADD_DPP(D, X, C, B) "v_add_f32_dpp %" #D ", %" #X ", %" #X " " C " row_mask:0xf bank_mask:" #B "\n"
__device__ __forceinline__ void cycle_index_sums(float (&d)[1][IDX_HEADS], float (&s)[1]) {
    asm("s_nop 1\n"
        M5_ADD_DPP(1,1,"row_ror:8",0xf) M5_ADD_DPP(2,2,"row_ror:8",0xf)
        M5_ADD_DPP(3,3,"row_ror:8",0xf) M5_ADD_DPP(4,4,"row_ror:8",0xf)
        M5_ADD_DPP(0,1,"row_ror:4",0x1) M5_ADD_DPP(0,2,"row_ror:4",0x2)
        M5_ADD_DPP(0,3,"row_ror:4",0x4) M5_ADD_DPP(0,4,"row_ror:4",0x8)
        "s_nop 1\n" M5_ADD_DPP(0,0,"quad_perm:[2,3,0,1]",0xf)
        "s_nop 1\n" M5_ADD_DPP(0,0,"quad_perm:[1,0,3,2]",0xf)
        : "=&v"(s[0]), "+v"(d[0][0]), "+v"(d[0][1]), "+v"(d[0][2]), "+v"(d[0][3]));
}
__device__ __forceinline__ void cycle_index_sums(float (&d)[2][IDX_HEADS], float (&s)[2]) {
    asm("s_nop 1\n"
        M5_ADD_DPP(2,2,"row_ror:8",0xf) M5_ADD_DPP(6,6,"row_ror:8",0xf)
        M5_ADD_DPP(3,3,"row_ror:8",0xf) M5_ADD_DPP(7,7,"row_ror:8",0xf)
        M5_ADD_DPP(4,4,"row_ror:8",0xf) M5_ADD_DPP(8,8,"row_ror:8",0xf)
        M5_ADD_DPP(5,5,"row_ror:8",0xf) M5_ADD_DPP(9,9,"row_ror:8",0xf)
        M5_ADD_DPP(0,2,"row_ror:4",0x1) M5_ADD_DPP(1,6,"row_ror:4",0x1)
        M5_ADD_DPP(0,3,"row_ror:4",0x2) M5_ADD_DPP(1,7,"row_ror:4",0x2)
        M5_ADD_DPP(0,4,"row_ror:4",0x4) M5_ADD_DPP(1,8,"row_ror:4",0x4)
        M5_ADD_DPP(0,5,"row_ror:4",0x8) M5_ADD_DPP(1,9,"row_ror:4",0x8)
        "s_nop 0\n" M5_ADD_DPP(0,0,"quad_perm:[2,3,0,1]",0xf) M5_ADD_DPP(1,1,"quad_perm:[2,3,0,1]",0xf)
        "s_nop 0\n" M5_ADD_DPP(0,0,"quad_perm:[1,0,3,2]",0xf) M5_ADD_DPP(1,1,"quad_perm:[1,0,3,2]",0xf)
        : "=&v"(s[0]), "=&v"(s[1]), "+v"(d[0][0]), "+v"(d[0][1]), "+v"(d[0][2]), "+v"(d[0][3]),
          "+v"(d[1][0]), "+v"(d[1][1]), "+v"(d[1][2]), "+v"(d[1][3]));
}
#undef M5_ADD_DPP

typedef float m5_packed4 __attribute__((ext_vector_type(4), aligned(4)));
typedef __attribute__((address_space(1))) m5_packed4 m5_store4;

// Index scores for positions lo..hi-1. Each 16-lane group takes U
// consecutive keys, which share a page lookup, and keeps the queries of
// all heads and rows in registers. A store per key and row would limit
// this loop before the reads do.
template<int T>
__device__ __forceinline__ void cycle_index_scan(const __half * query, const float (&weight)[T][IDX_HEADS], const ref_kv & cache,
                                                 int lo, int hi, int n, float * scores, int tx, int bx, int blocks) {
    constexpr int U = 4, groups = CYCLE_THREADS/16;
    static_assert(PAGE % U == 0 && IDX_DIM == 128 && IDX_HEADS == 4);
    const int lane = tx & 15, step = blocks*groups*U;
    qz_v4u q[T][IDX_HEADS];
    float w[T];
    #pragma unroll
    for (int r = 0; r < T; ++r) {
        #pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            q[r][h] = *reinterpret_cast<const qz_v4u *>(query + (r*IDX_HEADS+h)*IDX_DIM + lane*8);
        const float w0 = weight[r][0], w1 = weight[r][1], w2 = weight[r][2], w3 = weight[r][3];
        w[r] = lane < 8 ? (lane < 4 ? w0 : w1) : (lane < 12 ? w2 : w3);
    }
    auto fetch = [&](int t, qz_v4u (&key)[U]) {
        const auto * row = (const qz_gu4 *)(cache.index[cache.phys(t)] + lane*8);
        #pragma unroll
        for (int u = 0; u < U; ++u) key[u] = row[u*(IDX_DIM/8)];
    };
    int t = lo/U*U + (bx*groups + (tx >> 4))*U;
    qz_v4u key[U];
    if (t < hi) fetch(t, key);
    #pragma unroll 1
    for (; t < hi; t += step) {
        float out[T][U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            float d[T][IDX_HEADS], s[T];
            #pragma unroll
            for (int r = 0; r < T; ++r)
                #pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    float x = __builtin_amdgcn_fdot2(m5_to_h2(q[r][h].x), m5_to_h2(key[u].x), 0.f, false);
                    x = __builtin_amdgcn_fdot2(m5_to_h2(q[r][h].y), m5_to_h2(key[u].y), x, false);
                    x = __builtin_amdgcn_fdot2(m5_to_h2(q[r][h].z), m5_to_h2(key[u].z), x, false);
                    d[r][h] = __builtin_amdgcn_fdot2(m5_to_h2(q[r][h].w), m5_to_h2(key[u].w), x, false);
                }
            cycle_index_sums(d, s);
            #pragma unroll
            for (int r = 0; r < T; ++r) {
                const float x = fmaxf(s[r], 0.f)*w[r];
                // Lane 0 adds heads 0, 1, 2, 3 in this order.
                const float sum = ((x + qz_dpp<0x12C>(x)) + qz_dpp<0x128>(x)) + qz_dpp<0x124>(x);
                out[r][u] = sum+0.f;
            }
        }
        if (!lane) {
            // One store per row and batch, except at the ends of the range.
            const bool whole = t >= lo && t+U <= hi;
            #pragma unroll
            for (int r = 0; r < T; ++r) {
                // Opaque, or LLVM hoists the address out of the layer loop and spills it.
                int at = r*n+t;
                asm volatile("" : "+v"(at));
                float * dst = scores+at;
                if (whole) *(m5_store4 *)dst = {out[r][0], out[r][1], out[r][2], out[r][3]};
                else for (int u = 0; u < U; ++u) if (t+u >= lo && t+u < hi) qz_gp(dst)[u] = out[r][u];
            }
        }
        if (t+step < hi) fetch(t+step, key);
    }
}

template<int C>
__device__ __forceinline__ unsigned cycle_dpp(unsigned x) {
    return __builtin_amdgcn_update_dpp(0u, x, C, 0xF, 0xF, true);
}

// Inclusive prefix sum over a wave. Rows of 16 lanes scan with DPP shifts
// and the row totals travel in SGPRs, without the LDS round trips of
// __shfl_up.
__device__ __forceinline__ unsigned cycle_scan(unsigned x, int lane) {
    x += cycle_dpp<0x111>(x);
    x += cycle_dpp<0x112>(x);
    x += cycle_dpp<0x114>(x);
    x += cycle_dpp<0x118>(x);
    const unsigned a = __builtin_amdgcn_readlane(x, 15), b = a+__builtin_amdgcn_readlane(x, 31);
    const unsigned c = b+__builtin_amdgcn_readlane(x, 47);
    return x + (lane < 32 ? (lane < 16 ? 0u : a) : (lane < 48 ? b : c));
}

// Bitwise OR over a wave, the same way.
__device__ __forceinline__ unsigned cycle_or(unsigned x) {
    x |= cycle_dpp<0xB1>(x);
    x |= cycle_dpp<0x4E>(x);
    x |= cycle_dpp<0x124>(x);
    x |= cycle_dpp<0x128>(x);
    return __builtin_amdgcn_readlane(x, 0) | __builtin_amdgcn_readlane(x, 16) |
           __builtin_amdgcn_readlane(x, 32) | __builtin_amdgcn_readlane(x, 48);
}

// From here every card scans its own share of the prefix. A share then has
// at least INDEX_K positions.
__host__ __device__ constexpr bool index_split(int pos) { return pos+1 >= QZ_NC*INDEX_K; }

// Merge the best INDEX_K of two sides for one row in one workgroup. All
// 2*INDEX_K keys stay in registers, in position order. The digits start at
// the highest bit in which any two keys differ. Keep also stores the peer's
// scores by position, for a further hop to send.
template<bool Keep>
__device__ __forceinline__ void cycle_index_merge(float * scores, int * selected, const float * peer_scores,
                                                  const int * peer_ids, int n_pos, int * xerr,
                                                  bool upper, unsigned * hist, int tx) {
    // Most keys share a few digits. Neighbouring lanes count them in separate
    // LDS banks. hist holds 256*copies words.
    constexpr int M = INDEX_K/CYCLE_THREADS, copies = 16;
    static_assert(INDEX_K % CYCLE_THREADS == 0 && CYCLE_THREADS == 4*WAVE);
    const int lane = tx%WAVE, wave = tx/WAVE;
    __shared__ unsigned any[4], all[4], carry[4], digit, remain, left;
    unsigned key[2*M];
    int id[2*M];
    {
        int mine[M], theirs[M];
        float a[M], b[M];
        bool bad = false;
        int first_bad = 0;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int i = m*CYCLE_THREADS+tx;
            mine[m] = qz_gp(selected)[i];
            b[m] = __builtin_nontemporal_load(qz_gp(peer_scores)+i);
            theirs[m] = __builtin_nontemporal_load(qz_gp(peer_ids)+i);
            if (unsigned(theirs[m]) >= unsigned(n_pos)) {
                if (!bad) first_bad = theirs[m];
                bad = true;
            }
        }
        if (__syncthreads_or(bad)) {
            if (bad && atomicCAS(&xerr[1], 0, 1) == 0) { xerr[2] = 2; xerr[3] = n_pos; xerr[4] = first_bad; }
            return;
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) a[m] = qz_gp(scores)[mine[m]];
        if constexpr (Keep) {
            #pragma unroll
            for (int m = 0; m < M; ++m) qz_gp(scores)[theirs[m]] = b[m];
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const unsigned x = ref_index_key(a[m]), y = ref_index_key(b[m]);
            key[m] = upper ? y : x;
            key[M+m] = upper ? x : y;
            id[m] = upper ? theirs[m] : mine[m];
            id[M+m] = upper ? mine[m] : theirs[m];
        }
    }
    unsigned o = 0, n = ~0u;
    #pragma unroll
    for (int m = 0; m < 2*M; ++m) { o |= key[m]; n &= key[m]; }
    o = cycle_or(o);
    n = ~cycle_or(~n);
    if (!lane) { any[wave] = o; all[wave] = n; }
    __syncthreads();
    o = any[0]|any[1]|any[2]|any[3];
    n = all[0]&all[1]&all[2]&all[3];
    int top = o == n ? 0 : 32-__clz(o^n);  // bits still to decide
    unsigned valid = top == 32 ? 0u : ~0u << top, prefix = o & valid, rank = INDEX_K;
    // hist[digit*stride] holds the counts. Find the digit of the key with
    // the wanted rank, counting from the best, and the rank inside it.
    auto choose = [&](unsigned count, int shift, unsigned mask) {
        unsigned sum = cycle_scan(count, lane);
        if (lane == WAVE-1) carry[wave] = sum;
        __syncthreads();
        for (int w = 0; w < wave; ++w) sum += carry[w];
        if (sum >= rank && sum-count < rank) {
            digit = 255-tx;
            remain = rank-(sum-count);
            left = count;
        }
        __syncthreads();
        prefix |= digit << shift;
        valid |= mask << shift;
        rank = remain;
        top = shift;
        return left;
    };
    unsigned live = 2*INDEX_K;
    #pragma unroll 1
    while (top > 0 && live > CYCLE_THREADS) {
        const int shift = max(top-8, 0);
        const unsigned mask = (1u << (top-shift))-1;
        for (int i = tx; i < 256*copies; i += CYCLE_THREADS) hist[i] = 0;
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < 2*M; ++m)
            if ((key[m] & valid) == prefix) atomicAdd(hist+((key[m]>>shift)&mask)*copies+tx%copies, 1u);
        __syncthreads();
        unsigned count = 0;
        #pragma unroll
        for (int c = 0; c < copies; ++c) count += hist[(255-tx)*copies+c];
        live = choose(count, shift, mask);
    }
    if (top > 0) {
        // All waves must read left in choose() before we reset it for compaction.
        __syncthreads();
        // Few keys are undecided. Give each lane one of them, in any order.
        if (!tx) left = 0;
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < 2*M; ++m) {
            if ((key[m] & valid) == prefix) hist[256+atomicAdd(&left, 1u)] = key[m];
        }
        __syncthreads();
        const bool mine = tx < int(live);
        const unsigned k = mine ? hist[256+tx] : 0u;
        #pragma unroll 1
        while (top > 0) {
            const int shift = max(top-8, 0);
            const unsigned mask = (1u << (top-shift))-1;
            hist[tx] = 0;
            __syncthreads();
            if (mine && (k & valid) == prefix) atomicAdd(hist+((k>>shift)&mask), 1u);
            __syncthreads();
            choose(hist[255-tx], shift, mask);
        }
    }
    // A kept key goes after all better keys and kept ties before it.
    // Ties are kept in position order until the rank is used up. Counts
    // of better (low half) and equal keys are scanned as one word.
    static_assert(2*M*4 == WAVE);
    unsigned long long better[2*M], equal[2*M];
    #pragma unroll
    for (int m = 0; m < 2*M; ++m) {
        better[m] = __ballot(key[m] > prefix);
        equal[m] = __ballot(key[m] == prefix);
        if (!lane) hist[4*m+wave] = __popcll(better[m]) | __popcll(equal[m])<<16;
    }
    __syncthreads();
    if (!wave) {
        const unsigned count = hist[lane];
        hist[256+lane%4*(2*M)+lane/4] = cycle_scan(count, lane)-count;
    }
    __syncthreads();
    unsigned before[2*M];
    #pragma unroll
    for (int m = 0; m < 2*M; ++m) before[m] = hist[256+wave*(2*M)+m];
    #pragma unroll
    for (int m = 0; m < 2*M; ++m) {
        const unsigned at = before[m];
        const unsigned gt = (at&65535)+__mbcnt_hi(better[m]>>32, __mbcnt_lo(better[m], 0));
        const unsigned eq = (at>>16)+__mbcnt_hi(equal[m]>>32, __mbcnt_lo(equal[m], 0));
        if (key[m] > prefix || (key[m] == prefix && eq < rank)) qz_gp(selected)[gt+min(eq,rank)] = id[m];
    }
}

// The weights of a layer push the kernel's own code out of L2, and a stage
// that one workgroup runs then waits for it line by line. An idle block can
// read the lines that follow this point first, as plain data. The two
// s_nop mark the place for tests/mistral5/spill_check.py, which checks that
// the range ends inside the code section.
inline constexpr int WARM_CODE = 12288;
__device__ __forceinline__ void cycle_warm_code(int i) {
    if (i >= WARM_CODE/64) return;
    unsigned long long pc;
    unsigned x;
    asm volatile("s_getpc_b64 %0\ns_nop 7\ns_nop 7" : "=s"(pc));
    x = *(const volatile unsigned __attribute__((address_space(1))) *)((pc & ~63ull) + 64ull*i);
    asm volatile("" :: "v"(x));
}
