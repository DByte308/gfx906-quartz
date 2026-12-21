// Decode and multi-row verification contractions, included inside m5. One cooperative grid supplies
// all 10 router ranks on all cards. Every store has a single owner.
#pragma once
#pragma clang fp contract(off)

struct alignas(16) cycle_input {
    unsigned char q[PACK_COLS];
    float d[PACK_COLS/32];
};

// The same field in consecutive activation rows, exchange rows or
// contiguous vocabulary shards. Strides are in bytes.
template<class F>
__device__ __forceinline__ F * cycle_at(F * p, int t, size_t stride = sizeof(cycle_activations)) {
    return reinterpret_cast<F *>(reinterpret_cast<uintptr_t>(p) + t*stride);
}

// Stage once per group of projections sharing a packed input. Pad just
// the scale tail for the shared kernel's final (masked) 1024-byte load.
template<int K, bool Shortcut = false, int T>
__device__ __forceinline__ void cycle_stage(cycle_input (&sm)[T], const cycle_activations * b, int tx = threadIdx.x) {
    static_assert(K <= PACK_COLS && K%32 == 0);
    __syncthreads();
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const auto & x = Shortcut ? b[t].exp_input[0] : b[t].input;
        for (int i = tx; i < K/16; i += CYCLE_THREADS)
            __builtin_memcpy(sm[t].q+16*i, x.values+16*i, 16);
        if (tx < (K+1023)/1024*32)
            sm[t].d[tx] = tx < K/32 ? x.scales[tx] : 0.f;
    }
    __syncthreads();
}

// The vector and scale loads sit outside the walker's unrolled T loop.
// Retain the single-row fast path and its even/odd accumulation order.
template<int K, int T>
__device__ __forceinline__ void cycle_dot(const cycle_input (&sm)[T], q8_matrix w, int row,
                                         int lane, float (&out)[T]) {
    static_assert(order::dense_decode == order::kind::lane64);
    constexpr int A = sizeof(cycle_input), S = A/sizeof(float);
    const char * v = (const char *)w.values;
    const auto & x = sm[0];
    if constexpr (K == 6144) {
        // The shared walker has no six-chunk instantiation.
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(v)+row*K), (short)0, K, 0x27000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.scales)+row*(K/32)), (short)0, K/16, 0x27000);
        float lo[T] = {}, hi[T] = {};
        qz_coal16_grp_t<T,K,A,S,0,3,3>(x.q,x.d,rv,rs,lane,lane/2,lo,hi);
        qz_coal16_grp_t<T,K,A,S,3,3,3>(x.q,x.d,rv,rs,lane,lane/2,lo,hi);
        for (int t = 0; t < T; ++t) out[t] = qz_wsum_even32_exact(lo[t]+hi[t]);
    } else if constexpr (T == 1) {
        out[0] = qz_gemv_coal16_t1<K>(x.q,x.d,v,w.scales,w.rows,row,lane);
    } else {
        qz_gemv_coal16_t<T,K,3,A,S>(x.q,x.d,v,w.scales,w.rows,row,lane,out);
    }
}

template<int K, int T>
__device__ __forceinline__ void cycle_project(const cycle_input (&sm)[T], q8_matrix w, float * dst,
                                             size_t stride = sizeof(cycle_activations), int * winners = nullptr,
                                             int tx = threadIdx.x, int bx = blockIdx.x, int blocks = gridDim.x) {
    const int lane = tx%WAVE;
    const int wave = __builtin_amdgcn_readfirstlane(tx/WAVE);
    const int first = bx*(CYCLE_THREADS/WAVE)+wave;
    const int waves = blocks*(CYCLE_THREADS/WAVE);
    ref_choice best[T];
    for (auto & b : best) b = {-INFINITY, w.rows};
    for (int i = first; i < w.rows; i += waves) {
        float sum[T];
        cycle_dot<K>(sm,w,i,lane,sum);
        #pragma unroll
        for (int t = 0; t < T; ++t) if (!lane) {
            cycle_at(dst,t,stride)[i] = sum[t];
            if (winners) best[t] = better(best[t], {sum[t], i});
        }
    }
    if (winners && !lane)
        for (int t = 0; t < T; ++t) winners[t*waves+first] = best[t].id;
}

// Latent up uses only 24 lanes per row (12 on TP4). Group rows
// within a wave. The omitted high XOR steps in the lane64 tree add
// only zeros, and each pair still dots a contiguous block of 32.
template<int T>
__device__ __forceinline__ void cycle_latent_up(const cycle_input (&sm)[T], q8_matrix w,
                                               float * dst, int tx, int bx, int blocks) {
    static_assert(order::dense_decode == order::kind::lane64);
    constexpr int K = LOCAL_LATENT, width = QZ_NC == 2 ? 32 : 16;
    static_assert(K == 12*width);
    const int lane = tx%width, at = min(lane, K/16-1);
    constexpr int groups = CYCLE_THREADS/width;
    for (int row = bx*groups + tx/width; row < D; row += blocks*groups) {
        const auto v = ((qz_gu4 *)w.values)[row*(K/16)+at];
        const auto wh = ((qz_gh *)w.scales)[row*(K/32)+at/2];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto a = ((const uint4 *)sm[t].q)[at];
            int d = 0;
            DOT4(d, v.x, a.x);
            DOT4(d, v.y, a.y);
            DOT4(d, v.z, a.z);
            DOT4(d, v.w, a.w);
            d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
            float x = lane < K/16 ? 0.f + float(d)*__half2float(__ushort_as_half(wh))*sm[t].d[at/2] : 0.f;
            if constexpr (width == 32)
                x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));
            x += qz_dpp<0x128>(x);
            x += qz_dpp<0x124>(x);
            x += qz_dpp<0x4E>(x);
            if (!lane) cycle_at(dst, t)[row] = x;
        }
    }
}

// A single wave compacts the union in router order in the idle index
// tile. Keep both original ranks for scatter. A singleton may belong
// to either row, a shared job always starts with row zero.
__device__ __forceinline__ void cycle_union(int a, int b, int * jobs, int tx = threadIdx.x) {
    static_assert(2*USED <= WAVE && USED < 16 && NE <= 65536);
    const int lane = tx;
    const int shifted = __shfl(b, lane%USED);
    const int id = lane < USED ? a : shifted;
    int other = -1;
    #pragma unroll
    for (int r = 0; r < USED; ++r) {
        const int first = __shfl(id,r), second = __shfl(id,USED+r);
        if (id == (lane < USED ? second : first)) other = r;
    }
    const bool leader = lane < USED || (lane < 2*USED && other < 0);
    const auto bits = __ballot(leader);
    if (!lane) jobs[0] = __popcll(bits);
    if (leader) jobs[1+__popcll(bits & ((1ull<<lane)-1))] = id | (lane<<16) | ((other+1)<<24);
}

template<int width>
__device__ __forceinline__ float cycle_expert_sum(float y) {
    if constexpr (width == 64) return qz_wsum_dpp(y);
    y += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(y), 0x401F));
    y += qz_dpp<0x128>(y);
    y += qz_dpp<0x124>(y);
    y += qz_dpp<0x4E>(y);
    return y + qz_dpp<0xB1>(y);
}

// One workgroup streams S output rows per lane group. Each Low2
// payload and E8M0 byte is loaded once, including for overlapping IDs.
template<bool Down, int S, int T>
__device__ __forceinline__ void cycle_expert(mx_matrix w, cycle_activations * b, const int * jobs,
                                             int tx = threadIdx.x, int bx = blockIdx.x) {
    constexpr int N = Down ? LATENT : LOCAL_EXP;
    constexpr int G = (Down ? LOCAL_EXP : LATENT)/32;
    constexpr int width = order::lanes(Down ? order::expert_down : order::expert_up);
    static_assert(G <= width && N%S == 0 && (width == 64 || width == 32));
    const int lane = tx%width, g = min(lane,G-1);
    constexpr int groups = CYCLE_THREADS/width, tiles = N/(groups*S);
    static_assert(N%(groups*S) == 0 && (T == 1 || T == 2));
    const int count = T == 1 ? USED : jobs[0];
    for (int tile = bx; tile < count*tiles; tile += gridDim.x) {
        const int job = T == 1 ? tile%USED : tile/tiles;
        const int row = ((T == 1 ? tile/USED : tile%tiles)*groups+tx/width)*S;
        const int code = T == 1 ? 0 : __builtin_amdgcn_readfirstlane(jobs[1+job]);
        const int first = T == 1 ? job : (code>>16)&255;
        const int expert = T == 1 ? __builtin_amdgcn_readfirstlane(b->ids[job]) : code&65535;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.values)+expert*N*G*16), (short)0, N*G*16, 0x27000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.exponents)+expert*N*G), (short)0, N*G, 0x27000);
        qz_v4u raw[S];
        unsigned ex[S];
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            const int off = lane < G ? (row+s)*G+g : N*G;
            raw[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv,off*16,0,3));
            ex[s] = __builtin_amdgcn_raw_buffer_load_b8(rs,off,0,3);
        }
        // Branch once per uniform job, outside the expansion. The
        // overlapping case feeds the same unpacked bytes to both dots.
        auto apply = [&](auto count_tag) {
            constexpr int U = decltype(count_tag)::value;
            qz_v4u lo[U], hi[U];
            float scale[U], * dst[U];
            #pragma unroll
            for (int t = 0; t < U; ++t) {
                const int r = t ? (code>>24)-1 : first%USED;
                auto & act = b[t ? 1 : first/USED];
                const auto & x = Down ? act.exp_input[r] : T == 2 ? act.exp_input[0] : act.input;
                __builtin_memcpy(&lo[t], x.values+32*g, 16);
                __builtin_memcpy(&hi[t], x.values+32*g+16, 16);
                scale[t] = x.scales[g];
                dst[t] = (Down ? act.exp_down : act.exp_up)+r*N+row;
            }
            #pragma unroll
            for (int s = 0; s < S; ++s)
                asm volatile("" : "+v"(raw[s]) : "v"(ex[s]), "v"(lo[U-1]), "v"(hi[U-1]), "v"(scale[U-1]));
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                int dot[U] = {};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int a = mx_four(raw[s][j]), b = mx_four(raw[s][j] >> 4);
                    for (int t = 0; t < U; ++t) {
                        dot[t] = __builtin_amdgcn_sdot4(a, lo[t][j], dot[t], false);
                        dot[t] = __builtin_amdgcn_sdot4(b, hi[t][j], dot[t], false);
                    }
                }
                const float weight = ref_exponent(ex[s]);
                #pragma unroll
                for (int t = 0; t < U; ++t) {
                    float y = lane < G ? float(dot[t])*(weight*scale[t]) : 0.f;
                    y = cycle_expert_sum<width>(y);
                    if (!lane) dst[t][s] = y;
                }
            }
        };
        if (T == 2 && code>>24) apply(std::integral_constant<int,2>{});
        else apply(std::integral_constant<int,1>{});
    }
}
