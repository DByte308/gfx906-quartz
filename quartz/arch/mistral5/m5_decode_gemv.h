// T=1 contractions, included inside m5. One cooperative grid supplies
// all 10 router ranks on both cards. Every store has a single owner.
#pragma once
#pragma clang fp contract(off)

struct alignas(16) cycle_input {
    unsigned char q[LOCAL_FF];
    float d[LOCAL_FF/32];
};

// Stage once per group of projections sharing a packed input. Pad just
// the scale tail for the shared kernel's final (masked) 1024-byte load.
template<int K>
__device__ __forceinline__ void cycle_stage(cycle_input & sm, const q8_input & x) {
    static_assert(K <= LOCAL_FF && K%32 == 0);
    __syncthreads();
    for (int i = threadIdx.x; i < K/16; i += blockDim.x)
        __builtin_memcpy(sm.q+16*i, x.values+16*i, 16);
    if (threadIdx.x < (K+1023)/1024*32)
        sm.d[threadIdx.x] = threadIdx.x < K/32 ? x.scales[threadIdx.x] : 0.f;
    __syncthreads();
}

template<int K>
__device__ __forceinline__ float cycle_dot(const cycle_input & sm, q8_matrix w, int row, int lane) {
    static_assert(order::dense_decode == order::kind::lane64);
    const char * v = (const char *)w.values;
    if constexpr (K == 6144) {
        // The shared walker has no six-chunk instantiation. Use two
        // groups of three, preserving the even and odd accumulators.
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(v)+row*K), (short)0, K, 0x27000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.scales)+row*(K/32)), (short)0, K/16, 0x27000);
        float lo = 0, hi = 0;
        qz_coal16_grp<K,0,3,3>(sm.q,sm.d,rv,rs,lane,lane/2,lo,hi);
        qz_coal16_grp<K,3,3,3>(sm.q,sm.d,rv,rs,lane,lane/2,lo,hi);
        return qz_wsum_even32_exact(lo+hi);
    } else {
        return qz_gemv_coal16_t1<K>(sm.q,sm.d,v,w.scales,w.rows,row,lane);
    }
}

template<int K>
__device__ __forceinline__ void cycle_project(const cycle_input & sm, q8_matrix w, float * dst,
                                             int * winners = nullptr) {
    const int lane = threadIdx.x%WAVE;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x/WAVE);
    const int first = blockIdx.x*(blockDim.x/WAVE)+wave;
    ref_choice best{-INFINITY, w.rows};
    for (int i = first; i < w.rows; i += gridDim.x*(blockDim.x/WAVE)) {
        const float sum = cycle_dot<K>(sm,w,i,lane);
        if (!lane) {
            dst[i] = sum;
            if (winners) best = better(best, {sum, i});
        }
    }
    if (winners && !lane) winners[first] = best.id;
}

// Each tile stays on one router rank. Keep the activation block in
// registers while streaming S rows at a time from the Low2 planes.
template<bool Down, int S>
__device__ __forceinline__ void cycle_expert(mx_matrix w, cycle_activations & b) {
    constexpr int N = Down ? LATENT : LOCAL_EXP;
    constexpr int G = (Down ? LOCAL_EXP : LATENT)/32;
    constexpr int width = order::lanes(Down ? order::expert_down : order::expert_up);
    static_assert(G <= width && N%S == 0 && (width == 64 || width == 32));
    const int lane = threadIdx.x%width, g = min(lane,G-1);
    constexpr int groups = CYCLE_THREADS/width;
    static_assert(N%(groups*S) == 0);
    for (int tile = blockIdx.x; tile < USED*(N/(groups*S)); tile += gridDim.x) {
        const int r = tile%USED;
        const int row = ((tile/USED)*groups+threadIdx.x/width)*S;
        const auto & x = Down ? b.exp_input[r] : b.input;
        const int expert = __builtin_amdgcn_readfirstlane(b.ids[r]);
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.values)+expert*N*G*16), (short)0, N*G*16, 0x27000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.exponents)+expert*N*G), (short)0, N*G, 0x27000);
        qz_v4u raw[S], lo, hi;
        unsigned ex[S];
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            const int off = (row+s)*G+g;
            raw[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv,off*16,0,3));
            ex[s] = __builtin_amdgcn_raw_buffer_load_b8(rs,off,0,3);
        }
        __builtin_memcpy(&lo, x.values+32*g, 16);
        __builtin_memcpy(&hi, x.values+32*g+16, 16);
        const float scale = x.scales[g];
        // Join the payload, exponent and activation loads before the
        // first expansion. No memory fence or extra instructions.
        #pragma unroll
        for (int s = 0; s < S; ++s)
            asm volatile("" : "+v"(raw[s]) : "v"(ex[s]), "v"(lo), "v"(hi), "v"(scale));
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot = __builtin_amdgcn_sdot4(mx_four(raw[s][j]), lo[j], dot, false);
                dot = __builtin_amdgcn_sdot4(mx_four(raw[s][j] >> 4), hi[j], dot, false);
            }
            float y = lane < G ? float(dot)*(ref_exponent(ex[s])*scale) : 0.f;
            if constexpr (width == 64) y = qz_wsum_dpp(y);
            else {
                y += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(y), 0x401F));
                y += qz_dpp<0x128>(y);
                y += qz_dpp<0x124>(y);
                y += qz_dpp<0x4E>(y);
                y += qz_dpp<0xB1>(y);
            }
            if (!lane) (Down ? b.exp_down : b.exp_up)[r*N+row+s] = y;
        }
    }
}
