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

// Two verify rows against one weight row. Both halves of a block end up
// with its exact integer dot, so even lanes can carry row zero and odd
// lanes row one through a single scale chain and XOR 32,16,8,4,2 tree.
// The inputs stay in registers, instead of two LDS reads per 1024 bytes.
template<int K>
struct cycle_pair {
    static_assert(order::dense_decode == order::kind::lane64);
    static constexpr int U = K/32, C = (U+31)/32;
    static_assert(C <= 3);
    int lane;
    qz_v4u x[2][C];
    float scale[C];

    __device__ __forceinline__ cycle_pair(const cycle_input (&sm)[2], int lane) : lane(lane) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const int at = c*1024+lane*16;
            #pragma unroll
            for (int t = 0; t < 2; ++t) x[t][c] = *(const qz_v4u *)(sm[t].q+min(at,K-16));
            scale[c] = sm[lane&1].d[c*32+lane/2];  // cycle_stage pads the tail
        }
    }

    // Lane t returns the sum for row t.
    __device__ __forceinline__ float dot(q8_matrix w, int row) const {
        const int at = __builtin_amdgcn_readfirstlane(row);
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr((const char *)w.values)+size_t(at)*K), (short)0, K, 0x27000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.scales)+size_t(at)*U), (short)0, U*2, 0x27000);
        qz_v4u v[C];
        unsigned short h[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            v[c] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, lane*16, c*1024, 3));
            h[c] = __builtin_amdgcn_raw_buffer_load_b16(rs, lane/2*2, c*64, 3);
        }
        asm volatile("" : "+v"(v[0]) : "v"(v[C-1]), "v"(h[C-1]));
        const bool odd = lane&1;
        // Even and odd chunks have separate accumulators, as in the walker.
        float sum[2] = {};
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            int d[2];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                DOT4Z(d[t], v[c].x, x[t][c].x);
                DOT4(d[t], v[c].y, x[t][c].y);
                DOT4(d[t], v[c].z, x[t][c].z);
                DOT4(d[t], v[c].w, x[t][c].w);
            }
            int mine = odd ? d[1] : d[0];
            mine += __builtin_amdgcn_update_dpp(0, odd ? d[0] : d[1], 0xB1, 0xF, 0xF, true);
            sum[c&1] += float(mine)*__half2float(__ushort_as_half(h[c]))*scale[c];
        }
        return qz_wsum_even32_exact(sum[0]+sum[1]);
    }
};

// Visit rows first, first+step, ... of one or more matrices. pick(i,w,row)
// names the weights, put(t,i,value) runs on the one lane that owns it.
template<int K, int T, class Pick, class Put>
__device__ __forceinline__ void cycle_rows(const cycle_input (&sm)[T], int first, int total, int step,
                                          int lane, Pick pick, Put put) {
    if constexpr (T == 2 && K <= 3072) {
        const cycle_pair<K> pair(sm, lane);
        for (int i = first; i < total; i += step) {
            q8_matrix w;
            int row;
            pick(i, w, row);
            const float y = pair.dot(w, row);
            if (lane < 2) put(lane, i, y);
        }
    } else {
        for (int i = first; i < total; i += step) {
            q8_matrix w;
            int row;
            pick(i, w, row);
            float y[T];
            cycle_dot<K>(sm, w, row, lane, y);
            #pragma unroll
            for (int t = 0; t < T; ++t) if (!lane) put(t, i, y[t]);
        }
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
    // Paired rows live on different lanes, and each lane keeps its own.
    constexpr bool paired = T == 2 && K <= 3072;
    ref_choice best[T];
    for (auto & b : best) b = {-INFINITY, w.rows};
    cycle_rows<K>(sm, first, w.rows, waves, lane,
        [&](int i, q8_matrix & m, int & row) { m = w; row = i; },
        [&](int t, int i, float y) {
            qz_gp(cycle_at(dst,t,stride))[i] = y;
            if (winners) best[paired ? 0 : t] = better(best[paired ? 0 : t], {y, i});
        });
    if (winners) {
        if constexpr (paired) { if (lane < 2) winners[lane*waves+first] = best[0].id; }
        else if (!lane) for (int t = 0; t < T; ++t) winners[t*waves+first] = best[t].id;
    }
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
    const int step = blocks*groups;
    int row = bx*groups + tx/width;
    auto finish = [&](const qz_v4u & v, uint16_t wh, const uint4 & a, float sd, int t, int r) {
        int d = 0;
        DOT4(d, v.x, a.x);
        DOT4(d, v.y, a.y);
        DOT4(d, v.z, a.z);
        DOT4(d, v.w, a.w);
        d += __builtin_amdgcn_update_dpp(0, d, 0xB1, 0xF, 0xF, true);
        float x = lane < K/16 ? 0.f + float(d)*__half2float(__ushort_as_half(wh))*sd : 0.f;
        if constexpr (width == 32)
            x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));
        x += qz_dpp<0x128>(x);
        x += qz_dpp<0x124>(x);
        x += qz_dpp<0x4E>(x);
        if (!lane) qz_gp(cycle_at(dst, t))[r] = x;
    };
    for (; row + step < D; row += 2*step) {
        const auto v0 = ((qz_gu4 *)w.values)[row*(K/16)+at];
        const auto wh0 = ((qz_gh *)w.scales)[row*(K/32)+at/2];
        const auto v1 = ((qz_gu4 *)w.values)[(row+step)*(K/16)+at];
        const auto wh1 = ((qz_gh *)w.scales)[(row+step)*(K/32)+at/2];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto a = ((const uint4 *)sm[t].q)[at];
            const float sd = sm[t].d[at/2];
            finish(v0, wh0, a, sd, t, row);
            finish(v1, wh1, a, sd, t, row + step);
        }
    }
    if (row < D) {
        const auto v = ((qz_gu4 *)w.values)[row*(K/16)+at];
        const auto wh = ((qz_gh *)w.scales)[row*(K/32)+at/2];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto a = ((const uint4 *)sm[t].q)[at];
            finish(v, wh, a, sm[t].d[at/2], t, row);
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

// One Q8_0 block of an expert input, through global loads. Flat loads
// also hold LGKM. Lanes beyond the last block keep +0 activations.
struct expert_act { qz_v4u lo, hi; float scale; };

// weight*scale == scale*2^(e-128). Fold the bias in two exact steps so a
// single ldexp takes the raw byte. MXFP4 experts use e = 61..126. For any
// binary16 scale every product and partial sum then remains normal, and a
// common power of two cannot change an FP32 rounding.
inline constexpr float EXPERT_IN = 0x1p-60f, EXPERT_OUT = 0x1p-68f;

__device__ __forceinline__ expert_act cycle_expert_act(const q8_input & x, int g, bool live) {
    const auto * v = (const qz_gu4 *)x.values + 2*g;
    const auto lo = v[0], hi = v[1];
    const float scale = ((const __attribute__((address_space(1))) float *)x.scales)[g];
    expert_act r;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        r.lo[j] = live ? lo[j] : 0u;
        r.hi[j] = live ? hi[j] : 0u;
    }
    r.scale = live ? scale*EXPERT_IN : 0.f;
    return r;
}

// Reduce four rows in one register. Each of the first two XOR steps
// halves the lanes a row occupies, the rest act on all four at once.
// Partners add the same pairs as four separate width/2 ... 1 trees.
template<int width>
__device__ __forceinline__ float cycle_expert_sum(const float (&y)[4], int lane) {
    static_assert(width == 64 || width == 32);
    auto xor16 = [](float x) {
        return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));
    };
    const bool odd = lane & (width/2), high = lane & (width/4);
    float p = odd ? y[1] : y[0], q = odd ? y[0] : y[1];
    float r = odd ? y[3] : y[2], s = odd ? y[2] : y[3];
    if constexpr (width == 64) { q = __shfl_xor(q,32,64); s = __shfl_xor(s,32,64); }
    else { q = xor16(q); s = xor16(s); }
    p += q;
    r += s;
    float u = high ? r : p;
    const float v = high ? p : r;
    if constexpr (width == 64) {
        u += xor16(v);
        u += qz_dpp<0x128>(u);
        u += qz_dpp<0x124>(u);
    } else {
        u += qz_dpp<0x128>(v);
        u += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u), 0x101F));  // XOR 4
    }
    u += qz_dpp<0x4E>(u);
    return (u + qz_dpp<0xB1>(u))*EXPERT_OUT;
}

// One workgroup streams four output rows per lane group. Each Low2
// payload and E8M0 byte is loaded once, including for overlapping IDs.
// At a capped clock this loop is bound by instructions, not by HBM.
template<bool Down, int T>
__device__ __forceinline__ void cycle_expert(mx_matrix w, cycle_activations * b, const int * jobs,
                                             int tx = threadIdx.x, int bx = blockIdx.x) {
    constexpr int S = 4;
    constexpr int N = Down ? LATENT : LOCAL_EXP;
    constexpr int G = (Down ? LOCAL_EXP : LATENT)/32;
    constexpr int width = order::lanes(Down ? order::expert_down : order::expert_up);
    static_assert(G <= width && (width == 64 || width == 32) && (T == 1 || T == 2));
    constexpr int groups = CYCLE_THREADS/width, tiles = N/(groups*S);
    static_assert(N%(groups*S) == 0 && size_t(NE)*N*G*16 < 0x80000000u);
    const int lane = tx%width, g = min(lane,G-1), wl = tx%WAVE;
    const bool live = lane < G;
    // Each lane holds one job, so a uniform index needs no more loads.
    const int count = T == 1 ? USED : __builtin_amdgcn_readfirstlane(jobs[0]);
    const int table = T == 1 ? b->ids[wl%USED] : jobs[1+wl%(2*USED)];
    const int end = count*tiles;
    if (bx >= end) return;
    // One descriptor spans all experts. Idle lanes fall out of range.
    const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)qz_sptr(w.values), (short)0, NE*N*G*16, 0x27000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)qz_sptr(w.exponents), (short)0, NE*N*G, 0x27000);
    const unsigned off = live ? tx/width*S*G+g : 0x8000000u;
    // Every expert on the way up reads the same latent row.
    expert_act shared[Down ? 1 : T];
    if constexpr (!Down)
        #pragma unroll
        for (int t = 0; t < T; ++t)
            shared[t] = cycle_expert_act(T == 2 ? b[t].exp_input[0] : b[t].input, g, live);
    #pragma unroll 1
    for (int tile = bx; tile < end; tile += gridDim.x) {
        const int job = T == 1 ? tile%USED : tile/tiles;
        const int id = __builtin_amdgcn_readlane(table, job);
        const int code = T == 1 ? job<<16 : id, expert = T == 1 ? id : id&65535;
        const int row = (T == 1 ? tile/USED : tile%tiles)*groups*S, at = (expert*N+row)*G;
        const int first = (code>>16)&255, shared_rank = T == 1 ? 0 : code>>24;
        const int second = T == 1 ? 0 : shared_rank-1;  // the other row's slot, if any
        qz_v4u raw[S];
        unsigned ex[S];
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            raw[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv,off*16+s*G*16,at*16,3));
            ex[s] = __builtin_amdgcn_raw_buffer_load_b8(rs,off+s*G,at,3);
        }
        // Branch once per uniform job, outside the expansion. The
        // overlapping case feeds the same unpacked bytes to both dots.
        auto apply = [&](auto count_tag) {
            constexpr int U = decltype(count_tag)::value;
            expert_act x[U];
            #pragma unroll
            for (int t = 0; t < U; ++t) {
                if constexpr (Down) x[t] = cycle_expert_act(t ? b[1].exp_input[second] : b[first/USED].exp_input[first%USED], g, live);
                else if constexpr (T == 1 || U == 2) x[t] = shared[t];
                else {
                    // Select in registers. A dynamic index would spill the array.
                    const bool row1 = first >= USED;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        x[t].lo[j] = row1 ? shared[1].lo[j] : shared[0].lo[j];
                        x[t].hi[j] = row1 ? shared[1].hi[j] : shared[0].hi[j];
                    }
                    x[t].scale = row1 ? shared[1].scale : shared[0].scale;
                }
            }
            float y[U][S];
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                int dot[U] = {};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int lo = mx_four(raw[s][j]), hi = mx_four(raw[s][j] >> 4);
                    #pragma unroll
                    for (int t = 0; t < U; ++t) {
                        dot[t] = __builtin_amdgcn_sdot4(lo, x[t].lo[j], dot[t], false);
                        dot[t] = __builtin_amdgcn_sdot4(hi, x[t].hi[j], dot[t], false);
                    }
                }
                #pragma unroll
                for (int t = 0; t < U; ++t) y[t][s] = __builtin_amdgcn_ldexpf(float(dot[t])*x[t].scale, ex[s]);
                // Finish a row before expanding the next to bound pressure.
                if (s+1 < S) asm volatile("" : "+v"(y[0][s]), "+v"(y[U-1][s]), "+v"(raw[s+1]));
            }
            #pragma unroll
            for (int t = 0; t < U; ++t) {
                const float z = cycle_expert_sum<width>(y[t], lane);
                auto & act = b[t ? 1 : first/USED];
                float * out = (Down ? act.exp_down : act.exp_up)+(t ? second : first%USED)*N+row;
                if (!(lane%(width/4)))
                    ((__attribute__((address_space(1))) float *)out)
                        [tx/width*S + (lane & width/2 ? 1 : 0) + (lane & width/4 ? 2 : 0)] = z;
            }
        };
        if constexpr (T == 2) {
            if (shared_rank) {
                apply(std::integral_constant<int,2>{});
                continue;
            }
        }
        apply(std::integral_constant<int,1>{});
    }
}
