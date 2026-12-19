// Routed prefill, included in namespace m5 after m5_gemm.h.
#pragma once
#pragma clang fp contract(off)

// One wave selects a token's ten winners and the first loser. Recompute
// each lane's best remaining candidate from its eight biased scores.
// The secondary key is the lower ID. Weights use the unbiased sigmoid.
__global__ void moe_route(activations * rows, const float * bias, float scale, router_ties * ties) {
    static_assert(order::cpu<order::router_sum> && NE == 8*WAVE);
    auto & b = rows[blockIdx.x];
    const int lane = threadIdx.x;
    __shared__ float prob[NE];
    float scores[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = lane + WAVE*j;
        prob[e] = 1.f / (1.f + ref_scalar_exp(-b.prob[e]));
        scores[j] = prob[e] + bias[e];
    }
    __syncthreads();
    double sum = 0;
    float last = INFINITY, raw = 0.f;
    for (int r = 0; r <= USED; ++r) {
        ref_choice best{-INFINITY, NE};
        #pragma unroll
        for (int j = 0; j < 8; ++j) best = better(best, {scores[j], lane + WAVE*j});
        for (int step = WAVE/2; step; step /= 2)
            best = better(best, {__shfl_xor(best.score, step, WAVE), __shfl_xor(best.id, step, WAVE)});
        if (!lane && ties && r && last == best.score)
            atomicAdd(r == USED ? &ties->cutoff : &ties->inside, 1);
        if (r == USED) break;
        last = best.score;
        const float p = prob[best.id];
        sum += p;
        if (lane == r) {
            b.ids[r] = best.id;
            raw = p;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (best.id == lane + WAVE*j) scores[j] = -INFINITY;
    }
    if (lane < USED) {
        const float weight = raw / fmaxf(float(sum), 0x1p-14f);
        b.norm_weight[lane] = weight;
        b.scaled_weight[lane] = weight * scale;
    }
}

// Partitioned stable counting sort (SYNC route_ag), extended to all
// 512 split experts on each card. A partition is 256 consecutive slots
// in [token][router rank] order. Counts are the only atomic increments.
__global__ void moe_hist(const activations * rows, int n, moe_plan plan) {
    __shared__ int count[NE];
    const int j = threadIdx.x, s = blockIdx.x*256+j;
    count[j] = count[j+256] = 0;
    __syncthreads();
    if (s < n) atomicAdd(count + rows[s/USED].ids[s%USED], 1);
    __syncthreads();
    plan.offsets[blockIdx.x][j] = count[j];
    plan.offsets[blockIdx.x][j+256] = count[j+256];
}

// Two parallel prefix sums yield the compact activation rows and the
// MMQ task ranges. The CPU never reads the expert loads or job count.
template<int BM>
__global__ void moe_scan(moe_plan plan, int parts) {
    static_assert(BM >= 4 && NE == 512);
    __shared__ int2 waves[8];
    const int e = threadIdx.x, lane = e%64, wave = e/64;
    int count = 0;
    for (int p = 0; p < parts; ++p) count += plan.offsets[p][e];
    const int jobs = (count+BM-1)/BM;
    int row = count, job = jobs;
    for (int d = 1; d < WAVE; d *= 2) {
        const int a = __shfl_up(row, d, WAVE), b = __shfl_up(job, d, WAVE);
        if (lane >= d) { row += a; job += b; }
    }
    if (lane == 63) waves[wave] = make_int2(row, job);
    __syncthreads();
    for (int w = 0; w < wave; ++w) { row += waves[w].x; job += waves[w].y; }
    if (e == NE-1) *plan.count = job;
    row -= count;
    for (int j = 0; j < jobs; ++j)
        plan.jobs[job-jobs+j] = {e, row+j*BM, min(BM, count-j*BM)};
    for (int p = 0; p < parts; ++p) {
        const int c = plan.offsets[p][e];
        plan.offsets[p][e] = row;
        row += c;
    }
}

__global__ void moe_scatter(const activations * rows, int n, moe_plan plan) {
    __shared__ unsigned long long masks[4][NE];
    const int j = threadIdx.x, wave = j/64, s = blockIdx.x*256+j;
    for (int w = 0; w < 4; ++w) masks[w][j] = masks[w][j+256] = 0;
    __syncthreads();
    const int e = s < n ? rows[s/USED].ids[s%USED] : 0;
    const auto bit = 1ull << (j%64);
    if (s < n) atomicOr(&masks[wave][e], bit);
    __syncthreads();
    if (s >= n) return;
    int at = plan.offsets[blockIdx.x][e] + __popcll(masks[wave][e] & (bit-1));
    for (int w = 0; w < wave; ++w) at += __popcll(masks[w][e]);
    plan.slot[at] = s;
}

using mx_vec = unsigned __attribute__((ext_vector_type(4)));
struct mx_pair { mx_vec lo, hi; };

// Up and down use the panel successively. The down launch is its
// final reader before moe_weighted writes the exchange partial.
struct mx_panel {
    mx_pair * q;
    float * d;
    int slots;

    mx_panel(engine_card & k, int m) : q((mx_pair *)k.mx), slots(m*USED) {
        constexpr int blocks = USED*LOCAL_EXP/32;
        static_assert(mx_bytes == blocks*(sizeof(mx_pair)+sizeof(float)));
        d = (float *)(q + m*blocks);
    }
    __device__ int at(int row, int g) const { return (g/4*slots + row)*4 + g%4; }
};

// Eight lanes quantize one group. FP16 stores the scale, but the
// multiplier for RNE uses 127 / original maximum, including for act4.
template<bool Act>
__device__ inline void moe_pack4(const float * src, int8_t * dst, float * scale) {
    const int lane = threadIdx.x%8;
    float a[4], mx = 0;
    __builtin_memcpy(a, src+4*lane, sizeof(a));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Act) {
            const float t = 16.f*ref_relu_tanh(a[j]/16.f);
            a[j] = t*t;
        }
        mx = fmaxf(mx, fabsf(a[j]));
    }
    for (int step = 4; step; step /= 2) mx = fmaxf(mx, __shfl_xor(mx, step, 8));
    if (!lane) *scale = __half2float(__float2half_rn(mx/127.f));
    const float inv = mx ? 127.f/mx : 0.f;
    unsigned bits = 0;
    for (int j = 0; j < 4; ++j) bits |= (unsigned(int(nearbyintf(a[j]*inv))) & 255u) << (8*j);
    __builtin_memcpy(dst+4*lane, &bits, sizeof(bits));
}

__global__ void moe_once(activations * rows) {
    auto & b = rows[blockIdx.x];
    const int g = threadIdx.x/8;
    moe_pack4<false>(b.latent+32*g, b.input.values+32*g, b.input.scales+g);
}

__global__ void moe_expand(const activations * rows, const moe_plan plan, mx_panel panel) {
    const int row = blockIdx.x*4 + threadIdx.x/64, lane = threadIdx.x%64;
    if (row >= panel.slots) return;
    const auto & src = rows[plan.slot[row]/USED].input;
    if (lane < 48) {
        const int g = lane/2;
        __builtin_memcpy((char *)&panel.q[panel.at(row,g)]+(lane%2)*16, src.values+16*lane, 16);
    }
    if (lane < 24) panel.d[panel.at(row,lane)] = src.scales[lane];
}

// Eight lanes per Q8 block, one 256-thread workgroup per 1,024 values.
static_assert(LOCAL_EXP % 1024 == 0);
constexpr int ACT_GROUPS = LOCAL_EXP / 1024;
__global__ void moe_act4(const activations * rows, const moe_plan plan, mx_panel panel) {
    const int row = blockIdx.x/ACT_GROUPS, s = plan.slot[row];
    const int g = blockIdx.x%ACT_GROUPS*32 + threadIdx.x/8, idx = panel.at(row,g);
    moe_pack4<true>(rows[s/USED].expert + s%USED*LOCAL_EXP + g*32, (int8_t *)&panel.q[idx], panel.d+idx);
}

// Low2 keeps the original GGUF pairing (j,j+16). gfx906 PERM
// selectors 8..11 broadcast sign bits. XOR restores the low two bits.
__device__ inline unsigned mx_four(unsigned q) {
    return __builtin_amdgcn_perm(0x0f0a0704u, 0x03f6f9fau, q & 0x0f0f0f0fu) ^ (q & 0x03030303u);
}

// One job per group of BM assignments to an expert. Fetch four
// contiguous K blocks at a time from both planes. Expand weights once
// on the way into LDS. Consecutive groups always update the same FP32
// accumulator, regardless of tile shape, expert load or prompt split.
template<bool Down, int BM, int BN, int TM, int TN>
__global__ void __launch_bounds__((BM/TM)*(BN/TN))
moe_mmq(mx_matrix w, const moe_plan plan, mx_panel x, activations * rows) {
    static_assert(order::expert_prefill == order::kind::block32_fma);
    constexpr int N = Down ? LATENT : LOCAL_EXP, G = (Down ? LOCAL_EXP : LATENT)/32;
    constexpr int X = BM/TM, Y = BN/TN, NT = X*Y, depth = 4;
    constexpr int NW = (BN*4+NT-1)/NT, NX = (BM*4+NT-1)/NT;
    static_assert(N%BN == 0 && G%4 == 0 && NT%64 == 0);
    if (int(blockIdx.y) >= *plan.count) return;
    const auto job = plan.jobs[blockIdx.y];
    const int id = threadIdx.x, lm = id/Y, ln = id%Y, n0 = blockIdx.x*BN;
    const int offset = (job.expert*N + n0)*G;
    const auto * weights = (const mx_vec *)w.values + offset;
    const auto * exps = w.exponents + offset;
    __shared__ mx_vec wl[depth][BN], wh[depth][BN], xl[depth][BM], xh[depth][BM];
    __shared__ float sw[depth][BN], sx[depth][BM];
    mx_vec packed[NW];
    uint8_t exponent[NW];
    mx_pair input[NX];
    float scale[NX];
    auto fetch = [&](int k) {
        #pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int s = id+j*NT;
            if (s >= BN*4) continue;
            const int at = s/4*G + k+s%4;
            packed[j] = weights[at];
            exponent[j] = exps[at];
        }
        #pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int s = id+j*NT;
            if (s >= BM*4) continue;
            // Replicate row zero for an inactive tail. It is never stored.
            const int at = x.at(job.first+(s/4 < job.count ? s/4 : 0), k+s%4);
            input[j] = x.q[at];
            scale[j] = x.d[at];
        }
    };
    float acc[TM][TN] = {};
    fetch(0);
    #pragma unroll 1
    for (int k = 0; k < G; k += 4) {
        #pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int s = id+j*NT, g = s%4, col = s/4;
            if (s >= BN*4) continue;
            mx_vec lo, hi;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                lo[r] = mx_four(packed[j][r]);
                hi[r] = mx_four(packed[j][r] >> 4);
            }
            wl[g][col] = lo;
            wh[g][col] = hi;
            sw[g][col] = ref_exponent(exponent[j]);
        }
        #pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int s = id+j*NT, g = s%4, row = s/4;
            if (s >= BM*4) continue;
            xl[g][row] = input[j].lo;
            xh[g][row] = input[j].hi;
            sx[g][row] = scale[j];
        }
        __syncthreads();
        if (k+4 < G) fetch(k+4);
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int g = step;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int n = ln+j*Y;
                const mx_vec lo = wl[g][n], hi = wh[g][n];
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int m = lm+i*X;
                    int a = 0;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) a = __builtin_amdgcn_sdot4(lo[r], xl[g][m][r], a, false);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) a = __builtin_amdgcn_sdot4(hi[r], xh[g][m][r], a, false);
                    acc[i][j] = fmaf(float(a), sw[g][n]*sx[g][m], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = lm+i*X;
        if (r >= job.count) continue;
        const int slot = plan.slot[job.first+r];
        auto & dest = rows[slot/USED];
        float * y = dest.expert + slot%USED*N;
        for (int j = 0; j < TN; ++j) y[n0+ln+j*Y] = acc[i][j];
    }
}

template<int BM>
inline void moe_sort(engine_card & k, int m) {
    const int n = m*USED, parts = (n+255)/256;
    moe_hist<<<parts, 256>>>(k.rows, n, k.plan);
    moe_scan<BM><<<1, NE>>>(k.plan, parts);
    moe_scatter<<<parts, 256>>>(k.rows, n, k.plan);
}

template<bool Down, int BM, int BN, int TM, int TN>
inline void moe_launch(engine_card & k, mx_matrix w, mx_panel x) {
    constexpr int nt = (BM/TM)*(BN/TN);
    // At most BM-1 unused rows in the last tile of each expert.
    // Overlaunch this bound so the exact job count stays device-local.
    const int max_jobs = std::min(x.slots, (x.slots+(BM-1)*NE)/BM);
    moe_mmq<Down,BM,BN,TM,TN><<<dim3(w.rows/BN,max_jobs),nt>>>(w, k.plan, x, k.rows);
}

// Separate work for each token, exactly ten FMAs in router rank order.
// Vectorized 192-thread float4 version (768/4 = 192 float4s per token).
__global__ void __launch_bounds__(192)
moe_weighted(const activations * __restrict__ rows, exchange_row * __restrict__ dst,
             float * __restrict__ peer_dst = nullptr) {
    static_assert(order::cpu<order::expert_sum> && LATENT == 768);
    const auto & b = rows[blockIdx.x];
    const int j4 = threadIdx.x * 4;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int r = 0; r < USED; ++r) {
        const float w = b.scaled_weight[r];
        const float4 v = *(const float4 *)(b.expert + r * LATENT + j4);
        sum.x = fmaf(v.x, w, sum.x);
        sum.y = fmaf(v.y, w, sum.y);
        sum.z = fmaf(v.z, w, sum.z);
        sum.w = fmaf(v.w, w, sum.w);
    }
    *(float4 *)(dst[blockIdx.x].part + j4) = sum;
    if (peer_dst) {
        *(float4 *)(peer_dst + size_t(blockIdx.x) * XLD + j4) = sum;
        __threadfence_system();
    }
}

__global__ void moe_join(const activations * rows, exchange_row * dst) {
    static_assert(order::cpu<order::shared_latent>);
    for (int j = threadIdx.x; j < D; j += blockDim.x)
        dst[blockIdx.x].part[j] += rows[blockIdx.x].latent_part[j];
}

// ---- gfx906 ISA-scheduled 4-bucket (64/48/32/16) MXFP4 MoE MMQ ----
// For large chunks the workspace holds Up and Down side by side,
// fusing Up activation (LDS-compacted positive-only ref_relu_tanh) + Q8 pack
// directly into down_panel and eliminating exp_up HBM traffic and moe_act4.

__device__ __forceinline__ float mx_expm1_neg(float s) {
    // s = -2*x with 0 < x < 1 => s in (-2, 0), k in {-3, -2, -1, 0}.
    if (fabsf(s) < 0x1p-25f) return s;
    const int k = (-s <= 0x1.62e430p-2f) ? 0 : int(s * 0x1.715476p+0f - .5f);
    const float hi = s - k * LN2_HI, lo = k * LN2_LO;
    const float r = hi - lo, c = (hi - r) - lo;
    const float h = .5f * r, z = h * r;
    float p = -0x1.afdb76p-23f;
    p = p * z + 0x1.0cfca8p-18f;
    p = p * z - 0x1.4ce19ap-14f;
    p = p * z + 0x1.a01a02p-10f;
    p = p * z - 0x1.111112p-5f;
    p = p * z + 1.f;
    const float q = 3.f - h * p;
    const float e = z * ((p - q) / (6.f - r * q));
    if (!k) return r - (r * e - z);
    const float err = (r * (e - c) - c) - z;
    if (k == -1) return .5f * (r - err) - .5f;
    return __builtin_amdgcn_ldexpf(1.f - (err - r), k) - 1.f;
}

__device__ __forceinline__ float mx_expm1_pos(float s) {
    // s = 2*x with 1 <= x < 22 => s in [2, 44), k in [3..63], fully branchless.
    const int k = int(s * 0x1.715476p+0f + .5f);
    const float hi = s - k * LN2_HI, lo = k * LN2_LO;
    const float r = hi - lo, c = (hi - r) - lo;
    const float h = .5f * r, z = h * r;
    float p = -0x1.afdb76p-23f;
    p = p * z + 0x1.0cfca8p-18f;
    p = p * z - 0x1.4ce19ap-14f;
    p = p * z + 0x1.a01a02p-10f;
    p = p * z - 0x1.111112p-5f;
    p = p * z + 1.f;
    const float q = 3.f - h * p;
    const float e = z * ((p - q) / (6.f - r * q));
    const float err = (r * (e - c) - c) - z;
    const float inv = __uint_as_float((127u - uint32_t(k)) << 23);
    const bool hi56 = k > 56;
    const float arg = hi56 ? (1.f - (err - r))
                    : (k <= 22 ? ((1.f - inv) - (err - r)) : (1.f + (r - (err + inv))));
    const float sc = __builtin_amdgcn_ldexpf(arg, k);
    return hi56 ? (sc - 1.f) : sc;
}

#define M5X_DOT8(vd, vw0,vw1,vw2,vw3,vw4,vw5,vw6,vw7, vx0,vx1,vx2,vx3,vx4,vx5,vx6,vx7, sb) \
    "v_dot4_i32_i8 " #vd ", " #vw0 ", " #vx0 ", " #sb "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw1 ", " #vx1 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw2 ", " #vx2 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw3 ", " #vx3 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw4 ", " #vx4 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw5 ", " #vx5 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw6 ", " #vx6 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw7 ", " #vx7 ", " #vd "\n\t" \
    "v_subrev_f32 " #vd ", " #sb ", " #vd "\n\t"

#define M5X_D_E(sb) \
    M5X_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v92,v93,v94,v95,v96,v97,v98,v99, sb) \
    M5X_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v92,v93,v94,v95,v96,v97,v98,v99, sb) \
    M5X_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v92,v93,v94,v95,v96,v97,v98,v99, sb) \
    M5X_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v92,v93,v94,v95,v96,v97,v98,v99, sb)

#define M5X_D_O(sb) \
    M5X_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v100,v101,v102,v103,v104,v105,v106,v107, sb) \
    M5X_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v100,v101,v102,v103,v104,v105,v106,v107, sb) \
    M5X_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v100,v101,v102,v103,v104,v105,v106,v107, sb) \
    M5X_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v100,v101,v102,v103,v104,v105,v106,v107, sb)

#define M5X_SF(vt0,vt1,vt2,vt3, vsx, a0,a1,a2,a3) \
    "v_mul_f32 " #vt0 ", v108, " #vsx "\n\t" \
    "v_mul_f32 " #vt1 ", v109, " #vsx "\n\t" \
    "v_mul_f32 " #vt2 ", v110, " #vsx "\n\t" \
    "v_mul_f32 " #vt3 ", v111, " #vsx "\n\t" \
    "v_fmac_f32 %" #a0 ", v116, " #vt0 "\n\t" \
    "v_fmac_f32 %" #a1 ", v117, " #vt1 "\n\t" \
    "v_fmac_f32 %" #a2 ", v118, " #vt2 "\n\t" \
    "v_fmac_f32 %" #a3 ", v119, " #vt3 "\n\t"

// 8x4 microtile (BM=64, BN=128, CH=2)
__device__ __forceinline__ void m5_mx_micro_8x4(
    float (&acc)[8][4],
    unsigned addr_w, unsigned addr_x, unsigned addr_sw, unsigned addr_sx, unsigned s_base) {
    asm volatile(
        "ds_read_b128 v[92:95], %33 offset:0\n\t" "ds_read_b128 v[96:99], %33 offset:2176\n\t"
        "ds_read_b128 v[60:63], %32 offset:0\n\t" "ds_read_b128 v[64:67], %32 offset:4224\n\t"
        "ds_read_b128 v[68:71], %32 offset:512\n\t" "ds_read_b128 v[72:75], %32 offset:4736\n\t"
        "ds_read_b128 v[76:79], %32 offset:1024\n\t" "ds_read_b128 v[80:83], %32 offset:5248\n\t"
        "ds_read_b128 v[84:87], %32 offset:1536\n\t" "ds_read_b128 v[88:91], %32 offset:5760\n\t"
        "ds_read2_b32 v[108:109], %34 offset0:0 offset1:32\n\t"
        "ds_read2_b32 v[110:111], %34 offset0:64 offset1:96\n\t"
        "ds_read2_b32 v[112:113], %35 offset0:0 offset1:8\n\t"
        "ds_read_b128 v[100:103], %33 offset:128\n\t" "ds_read_b128 v[104:107], %33 offset:2304\n\t"
        "s_waitcnt lgkmcnt(11)\n\t" M5X_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v92,v93,v94,v95,v96,v97,v98,v99, %36)
        "s_waitcnt lgkmcnt(9)\n\t"  M5X_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v92,v93,v94,v95,v96,v97,v98,v99, %36)
        "s_waitcnt lgkmcnt(7)\n\t"  M5X_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v92,v93,v94,v95,v96,v97,v98,v99, %36)
        "s_waitcnt lgkmcnt(5)\n\t"  M5X_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v92,v93,v94,v95,v96,v97,v98,v99, %36)
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[114:115], %35 offset0:16 offset1:24\n\t"
        M5X_SF(v92,v93,v94,v95, v112, 0,1,2,3)
        "ds_read_b128 v[92:95], %33 offset:256\n\t" "ds_read_b128 v[96:99], %33 offset:2432\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%36) M5X_SF(v100,v101,v102,v103, v113, 4,5,6,7)
        "ds_read_b128 v[100:103], %33 offset:384\n\t" "ds_read_b128 v[104:107], %33 offset:2560\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[112:113], %35 offset0:32 offset1:40\n\t"
        M5X_D_E(%36) M5X_SF(v92,v93,v94,v95, v114, 8,9,10,11)
        "ds_read_b128 v[92:95], %33 offset:512\n\t" "ds_read_b128 v[96:99], %33 offset:2688\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%36) M5X_SF(v100,v101,v102,v103, v115, 12,13,14,15)
        "ds_read_b128 v[100:103], %33 offset:640\n\t" "ds_read_b128 v[104:107], %33 offset:2816\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[114:115], %35 offset0:48 offset1:56\n\t"
        M5X_D_E(%36) M5X_SF(v92,v93,v94,v95, v112, 16,17,18,19)
        "ds_read_b128 v[92:95], %33 offset:768\n\t" "ds_read_b128 v[96:99], %33 offset:2944\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%36) M5X_SF(v100,v101,v102,v103, v113, 20,21,22,23)
        "ds_read_b128 v[100:103], %33 offset:896\n\t" "ds_read_b128 v[104:107], %33 offset:3072\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" M5X_D_E(%36) M5X_SF(v92,v93,v94,v95, v114, 24,25,26,27)
        "ds_read_b128 v[92:95], %33 offset:1088\n\t" "ds_read_b128 v[96:99], %33 offset:3264\n\t"
        "ds_read2_b32 v[112:113], %35 offset0:68 offset1:76\n\t"
        "s_waitcnt lgkmcnt(3)\n\t"
        M5X_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v100,v101,v102,v103,v104,v105,v106,v107, %36)
        "ds_read_b128 v[60:63], %32 offset:2112\n\t" "ds_read_b128 v[64:67], %32 offset:6336\n\t"
        M5X_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v100,v101,v102,v103,v104,v105,v106,v107, %36)
        "ds_read_b128 v[68:71], %32 offset:2624\n\t" "ds_read_b128 v[72:75], %32 offset:6848\n\t"
        M5X_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v100,v101,v102,v103,v104,v105,v106,v107, %36)
        "ds_read_b128 v[76:79], %32 offset:3136\n\t" "ds_read_b128 v[80:83], %32 offset:7360\n\t"
        M5X_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v100,v101,v102,v103,v104,v105,v106,v107, %36)
        "ds_read_b128 v[84:87], %32 offset:3648\n\t" "ds_read_b128 v[88:91], %32 offset:7872\n\t"
        "v_mul_f32 v100, v108, v115\n\t" "v_mul_f32 v101, v109, v115\n\t"
        "v_mul_f32 v102, v110, v115\n\t" "v_mul_f32 v103, v111, v115\n\t"
        "ds_read2_b32 v[108:109], %34 offset0:132 offset1:164\n\t"
        "ds_read2_b32 v[110:111], %34 offset0:196 offset1:228\n\t"
        "v_fmac_f32 %28, v116, v100\n\t" "v_fmac_f32 %29, v117, v101\n\t"
        "v_fmac_f32 %30, v118, v102\n\t" "v_fmac_f32 %31, v119, v103\n\t"
        "ds_read_b128 v[100:103], %33 offset:1216\n\t" "ds_read_b128 v[104:107], %33 offset:3392\n\t"
        "s_waitcnt lgkmcnt(10)\n\t" M5X_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v92,v93,v94,v95,v96,v97,v98,v99, %36)
        "s_waitcnt lgkmcnt(8)\n\t"  M5X_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v92,v93,v94,v95,v96,v97,v98,v99, %36)
        "s_waitcnt lgkmcnt(6)\n\t"  M5X_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v92,v93,v94,v95,v96,v97,v98,v99, %36)
        "s_waitcnt lgkmcnt(4)\n\t"  M5X_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v92,v93,v94,v95,v96,v97,v98,v99, %36)
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[114:115], %35 offset0:84 offset1:92\n\t"
        M5X_SF(v92,v93,v94,v95, v112, 0,1,2,3)
        "ds_read_b128 v[92:95], %33 offset:1344\n\t" "ds_read_b128 v[96:99], %33 offset:3520\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%36) M5X_SF(v100,v101,v102,v103, v113, 4,5,6,7)
        "ds_read_b128 v[100:103], %33 offset:1472\n\t" "ds_read_b128 v[104:107], %33 offset:3648\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[112:113], %35 offset0:100 offset1:108\n\t"
        M5X_D_E(%36) M5X_SF(v92,v93,v94,v95, v114, 8,9,10,11)
        "ds_read_b128 v[92:95], %33 offset:1600\n\t" "ds_read_b128 v[96:99], %33 offset:3776\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%36) M5X_SF(v100,v101,v102,v103, v115, 12,13,14,15)
        "ds_read_b128 v[100:103], %33 offset:1728\n\t" "ds_read_b128 v[104:107], %33 offset:3904\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[114:115], %35 offset0:116 offset1:124\n\t"
        M5X_D_E(%36) M5X_SF(v92,v93,v94,v95, v112, 16,17,18,19)
        "ds_read_b128 v[92:95], %33 offset:1856\n\t" "ds_read_b128 v[96:99], %33 offset:4032\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%36) M5X_SF(v100,v101,v102,v103, v113, 20,21,22,23)
        "ds_read_b128 v[100:103], %33 offset:1984\n\t" "ds_read_b128 v[104:107], %33 offset:4160\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" M5X_D_E(%36) M5X_SF(v92,v93,v94,v95, v114, 24,25,26,27)
        "s_waitcnt lgkmcnt(0)\n\t" M5X_D_O(%36) M5X_SF(v100,v101,v102,v103, v115, 28,29,30,31)
        : "+&v"(acc[0][0]),"+&v"(acc[0][1]),"+&v"(acc[0][2]),"+&v"(acc[0][3]),
          "+&v"(acc[1][0]),"+&v"(acc[1][1]),"+&v"(acc[1][2]),"+&v"(acc[1][3]),
          "+&v"(acc[2][0]),"+&v"(acc[2][1]),"+&v"(acc[2][2]),"+&v"(acc[2][3]),
          "+&v"(acc[3][0]),"+&v"(acc[3][1]),"+&v"(acc[3][2]),"+&v"(acc[3][3]),
          "+&v"(acc[4][0]),"+&v"(acc[4][1]),"+&v"(acc[4][2]),"+&v"(acc[4][3]),
          "+&v"(acc[5][0]),"+&v"(acc[5][1]),"+&v"(acc[5][2]),"+&v"(acc[5][3]),
          "+&v"(acc[6][0]),"+&v"(acc[6][1]),"+&v"(acc[6][2]),"+&v"(acc[6][3]),
          "+&v"(acc[7][0]),"+&v"(acc[7][1]),"+&v"(acc[7][2]),"+&v"(acc[7][3])
        : "v"(addr_w), "v"(addr_x), "v"(addr_sw), "v"(addr_sx), "s"(s_base)
        : "v60","v61","v62","v63","v64","v65","v66","v67","v68","v69","v70","v71","v72","v73","v74","v75",
          "v76","v77","v78","v79","v80","v81","v82","v83","v84","v85","v86","v87","v88","v89","v90","v91",
          "v92","v93","v94","v95","v96","v97","v98","v99","v100","v101","v102","v103","v104","v105","v106","v107",
          "v108","v109","v110","v111","v112","v113","v114","v115","v116","v117","v118","v119","memory"
    );
}

// 6x4 microtile (BM=48, BN=128, CH=2)
__device__ __forceinline__ void m5_mx_micro_6x4(
    float (&acc)[6][4],
    unsigned addr_w, unsigned addr_x, unsigned addr_sw, unsigned addr_sx, unsigned s_base) {
    asm volatile(
        "ds_read_b128 v[92:95], %25 offset:0\n\t" "ds_read_b128 v[96:99], %25 offset:1664\n\t"
        "ds_read_b128 v[60:63], %24 offset:0\n\t" "ds_read_b128 v[64:67], %24 offset:4224\n\t"
        "ds_read_b128 v[68:71], %24 offset:512\n\t" "ds_read_b128 v[72:75], %24 offset:4736\n\t"
        "ds_read_b128 v[76:79], %24 offset:1024\n\t" "ds_read_b128 v[80:83], %24 offset:5248\n\t"
        "ds_read_b128 v[84:87], %24 offset:1536\n\t" "ds_read_b128 v[88:91], %24 offset:5760\n\t"
        "ds_read2_b32 v[108:109], %26 offset0:0 offset1:32\n\t"
        "ds_read2_b32 v[110:111], %26 offset0:64 offset1:96\n\t"
        "ds_read2_b32 v[112:113], %27 offset0:0 offset1:8\n\t"
        "ds_read_b128 v[100:103], %25 offset:128\n\t" "ds_read_b128 v[104:107], %25 offset:1792\n\t"
        "s_waitcnt lgkmcnt(11)\n\t" M5X_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v92,v93,v94,v95,v96,v97,v98,v99, %28)
        "s_waitcnt lgkmcnt(9)\n\t"  M5X_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v92,v93,v94,v95,v96,v97,v98,v99, %28)
        "s_waitcnt lgkmcnt(7)\n\t"  M5X_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v92,v93,v94,v95,v96,v97,v98,v99, %28)
        "s_waitcnt lgkmcnt(5)\n\t"  M5X_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v92,v93,v94,v95,v96,v97,v98,v99, %28)
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[114:115], %27 offset0:16 offset1:24\n\t"
        M5X_SF(v92,v93,v94,v95, v112, 0,1,2,3)
        "ds_read_b128 v[92:95], %25 offset:256\n\t" "ds_read_b128 v[96:99], %25 offset:1920\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%28) M5X_SF(v100,v101,v102,v103, v113, 4,5,6,7)
        "ds_read_b128 v[100:103], %25 offset:384\n\t" "ds_read_b128 v[104:107], %25 offset:2048\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[112:113], %27 offset0:32 offset1:40\n\t"
        M5X_D_E(%28) M5X_SF(v92,v93,v94,v95, v114, 8,9,10,11)
        "ds_read_b128 v[92:95], %25 offset:512\n\t" "ds_read_b128 v[96:99], %25 offset:2176\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%28) M5X_SF(v100,v101,v102,v103, v115, 12,13,14,15)
        "ds_read_b128 v[100:103], %25 offset:640\n\t" "ds_read_b128 v[104:107], %25 offset:2304\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" M5X_D_E(%28) M5X_SF(v92,v93,v94,v95, v112, 16,17,18,19)
        "ds_read_b128 v[92:95], %25 offset:832\n\t" "ds_read_b128 v[96:99], %25 offset:2496\n\t"
        "ds_read2_b32 v[114:115], %27 offset0:52 offset1:60\n\t"
        "s_waitcnt lgkmcnt(3)\n\t"
        M5X_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v100,v101,v102,v103,v104,v105,v106,v107, %28)
        "ds_read_b128 v[60:63], %24 offset:2112\n\t" "ds_read_b128 v[64:67], %24 offset:6336\n\t"
        M5X_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v100,v101,v102,v103,v104,v105,v106,v107, %28)
        "ds_read_b128 v[68:71], %24 offset:2624\n\t" "ds_read_b128 v[72:75], %24 offset:6848\n\t"
        M5X_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v100,v101,v102,v103,v104,v105,v106,v107, %28)
        "ds_read_b128 v[76:79], %24 offset:3136\n\t" "ds_read_b128 v[80:83], %24 offset:7360\n\t"
        M5X_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v100,v101,v102,v103,v104,v105,v106,v107, %28)
        "ds_read_b128 v[84:87], %24 offset:3648\n\t" "ds_read_b128 v[88:91], %24 offset:7872\n\t"
        "v_mul_f32 v100, v108, v113\n\t" "v_mul_f32 v101, v109, v113\n\t"
        "v_mul_f32 v102, v110, v113\n\t" "v_mul_f32 v103, v111, v113\n\t"
        "ds_read2_b32 v[108:109], %26 offset0:132 offset1:164\n\t"
        "ds_read2_b32 v[110:111], %26 offset0:196 offset1:228\n\t"
        "v_fmac_f32 %20, v116, v100\n\t" "v_fmac_f32 %21, v117, v101\n\t"
        "v_fmac_f32 %22, v118, v102\n\t" "v_fmac_f32 %23, v119, v103\n\t"
        "ds_read_b128 v[100:103], %25 offset:960\n\t" "ds_read_b128 v[104:107], %25 offset:2624\n\t"
        "s_waitcnt lgkmcnt(10)\n\t" M5X_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v92,v93,v94,v95,v96,v97,v98,v99, %28)
        "s_waitcnt lgkmcnt(8)\n\t"  M5X_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v92,v93,v94,v95,v96,v97,v98,v99, %28)
        "s_waitcnt lgkmcnt(6)\n\t"  M5X_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v92,v93,v94,v95,v96,v97,v98,v99, %28)
        "s_waitcnt lgkmcnt(4)\n\t"  M5X_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v92,v93,v94,v95,v96,v97,v98,v99, %28)
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[112:113], %27 offset0:68 offset1:76\n\t"
        M5X_SF(v92,v93,v94,v95, v114, 0,1,2,3)
        "ds_read_b128 v[92:95], %25 offset:1088\n\t" "ds_read_b128 v[96:99], %25 offset:2752\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%28) M5X_SF(v100,v101,v102,v103, v115, 4,5,6,7)
        "ds_read_b128 v[100:103], %25 offset:1216\n\t" "ds_read_b128 v[104:107], %25 offset:2880\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" "ds_read2_b32 v[114:115], %27 offset0:84 offset1:92\n\t"
        M5X_D_E(%28) M5X_SF(v92,v93,v94,v95, v112, 8,9,10,11)
        "ds_read_b128 v[92:95], %25 offset:1344\n\t" "ds_read_b128 v[96:99], %25 offset:3008\n\t"
        "s_waitcnt lgkmcnt(3)\n\t" M5X_D_O(%28) M5X_SF(v100,v101,v102,v103, v113, 12,13,14,15)
        "ds_read_b128 v[100:103], %25 offset:1472\n\t" "ds_read_b128 v[104:107], %25 offset:3136\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" M5X_D_E(%28) M5X_SF(v92,v93,v94,v95, v114, 16,17,18,19)
        "s_waitcnt lgkmcnt(0)\n\t" M5X_D_O(%28) M5X_SF(v100,v101,v102,v103, v115, 20,21,22,23)
        : "+&v"(acc[0][0]),"+&v"(acc[0][1]),"+&v"(acc[0][2]),"+&v"(acc[0][3]),
          "+&v"(acc[1][0]),"+&v"(acc[1][1]),"+&v"(acc[1][2]),"+&v"(acc[1][3]),
          "+&v"(acc[2][0]),"+&v"(acc[2][1]),"+&v"(acc[2][2]),"+&v"(acc[2][3]),
          "+&v"(acc[3][0]),"+&v"(acc[3][1]),"+&v"(acc[3][2]),"+&v"(acc[3][3]),
          "+&v"(acc[4][0]),"+&v"(acc[4][1]),"+&v"(acc[4][2]),"+&v"(acc[4][3]),
          "+&v"(acc[5][0]),"+&v"(acc[5][1]),"+&v"(acc[5][2]),"+&v"(acc[5][3])
        : "v"(addr_w), "v"(addr_x), "v"(addr_sw), "v"(addr_sx), "s"(s_base)
        : "v60","v61","v62","v63","v64","v65","v66","v67","v68","v69","v70","v71","v72","v73","v74","v75",
          "v76","v77","v78","v79","v80","v81","v82","v83","v84","v85","v86","v87","v88","v89","v90","v91",
          "v92","v93","v94","v95","v96","v97","v98","v99","v100","v101","v102","v103","v104","v105","v106","v107",
          "v108","v109","v110","v111","v112","v113","v114","v115","v116","v117","v118","v119","memory"
    );
}

#define M5X4_DOT8(vd, vw0,vw1,vw2,vw3,vw4,vw5,vw6,vw7, vx0,vx1,vx2,vx3,vx4,vx5,vx6,vx7) \
    "v_dot4_i32_i8 " #vd ", " #vw0 ", " #vx0 ", %20\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw1 ", " #vx1 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw2 ", " #vx2 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw3 ", " #vx3 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw4 ", " #vx4 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw5 ", " #vx5 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw6 ", " #vx6 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw7 ", " #vx7 ", " #vd "\n\t" \
    "v_subrev_f32 " #vd ", %20, " #vd "\n\t"

#define M5X4_D_E \
    M5X4_DOT8(v100, v44,v45,v46,v47,v48,v49,v50,v51, v76,v77,v78,v79,v80,v81,v82,v83) \
    M5X4_DOT8(v101, v52,v53,v54,v55,v56,v57,v58,v59, v76,v77,v78,v79,v80,v81,v82,v83) \
    M5X4_DOT8(v102, v60,v61,v62,v63,v64,v65,v66,v67, v76,v77,v78,v79,v80,v81,v82,v83) \
    M5X4_DOT8(v103, v68,v69,v70,v71,v72,v73,v74,v75, v76,v77,v78,v79,v80,v81,v82,v83)

#define M5X4_D_O \
    M5X4_DOT8(v100, v44,v45,v46,v47,v48,v49,v50,v51, v84,v85,v86,v87,v88,v89,v90,v91) \
    M5X4_DOT8(v101, v52,v53,v54,v55,v56,v57,v58,v59, v84,v85,v86,v87,v88,v89,v90,v91) \
    M5X4_DOT8(v102, v60,v61,v62,v63,v64,v65,v66,v67, v84,v85,v86,v87,v88,v89,v90,v91) \
    M5X4_DOT8(v103, v68,v69,v70,v71,v72,v73,v74,v75, v84,v85,v86,v87,v88,v89,v90,v91)

#define M5X4_SF(vt0,vt1,vt2,vt3, vsx, a0,a1,a2,a3) \
    "v_mul_f32 " #vt0 ", v92, " #vsx "\n\t" "v_mul_f32 " #vt1 ", v93, " #vsx "\n\t" \
    "v_mul_f32 " #vt2 ", v94, " #vsx "\n\t" "v_mul_f32 " #vt3 ", v95, " #vsx "\n\t" \
    "v_fmac_f32 %" #a0 ", v100, " #vt0 "\n\t" "v_fmac_f32 %" #a1 ", v101, " #vt1 "\n\t" \
    "v_fmac_f32 %" #a2 ", v102, " #vt2 "\n\t" "v_fmac_f32 %" #a3 ", v103, " #vt3 "\n\t"

// 4x4 microtile (BM=32, BN=128, CH=2)
__device__ __forceinline__ void m5_mx_micro_4x4(
    float (&acc)[4][4],
    unsigned addr_w, unsigned addr_x, unsigned addr_sw, unsigned addr_sx, unsigned s_base) {
    asm volatile(
        "ds_read_b128 v[76:79], %17 offset:0\n\t" "ds_read_b128 v[80:83], %17 offset:1152\n\t"
        "ds_read_b128 v[44:47], %16 offset:0\n\t" "ds_read_b128 v[48:51], %16 offset:4224\n\t"
        "ds_read_b128 v[52:55], %16 offset:512\n\t" "ds_read_b128 v[56:59], %16 offset:4736\n\t"
        "ds_read_b128 v[60:63], %16 offset:1024\n\t" "ds_read_b128 v[64:67], %16 offset:5248\n\t"
        "ds_read_b128 v[68:71], %16 offset:1536\n\t" "ds_read_b128 v[72:75], %16 offset:5760\n\t"
        "ds_read2_b32 v[92:93], %18 offset0:0 offset1:32\n\t"
        "ds_read2_b32 v[94:95], %18 offset0:64 offset1:96\n\t"
        "ds_read2_b32 v[96:97], %19 offset0:0 offset1:8\n\t"
        "ds_read2_b32 v[98:99], %19 offset0:16 offset1:24\n\t"
        "ds_read_b128 v[84:87], %17 offset:128\n\t" "ds_read_b128 v[88:91], %17 offset:1280\n\t"
        "s_waitcnt lgkmcnt(12)\n\t" M5X4_DOT8(v100, v44,v45,v46,v47,v48,v49,v50,v51, v76,v77,v78,v79,v80,v81,v82,v83)
        "s_waitcnt lgkmcnt(10)\n\t" M5X4_DOT8(v101, v52,v53,v54,v55,v56,v57,v58,v59, v76,v77,v78,v79,v80,v81,v82,v83)
        "s_waitcnt lgkmcnt(8)\n\t"  M5X4_DOT8(v102, v60,v61,v62,v63,v64,v65,v66,v67, v76,v77,v78,v79,v80,v81,v82,v83)
        "s_waitcnt lgkmcnt(6)\n\t"  M5X4_DOT8(v103, v68,v69,v70,v71,v72,v73,v74,v75, v76,v77,v78,v79,v80,v81,v82,v83)
        "s_waitcnt lgkmcnt(2)\n\t"  M5X4_SF(v76,v77,v78,v79, v96, 0,1,2,3)
        "ds_read_b128 v[76:79], %17 offset:256\n\t" "ds_read_b128 v[80:83], %17 offset:1408\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" M5X4_D_O M5X4_SF(v84,v85,v86,v87, v97, 4,5,6,7)
        "ds_read_b128 v[84:87], %17 offset:384\n\t" "ds_read_b128 v[88:91], %17 offset:1536\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" M5X4_D_E M5X4_SF(v76,v77,v78,v79, v98, 8,9,10,11)
        "ds_read_b128 v[76:79], %17 offset:576\n\t" "ds_read_b128 v[80:83], %17 offset:1728\n\t"
        "ds_read2_b32 v[96:97], %19 offset0:36 offset1:44\n\t"
        "s_waitcnt lgkmcnt(3)\n\t"
        M5X4_DOT8(v100, v44,v45,v46,v47,v48,v49,v50,v51, v84,v85,v86,v87,v88,v89,v90,v91)
        "ds_read_b128 v[44:47], %16 offset:2112\n\t" "ds_read_b128 v[48:51], %16 offset:6336\n\t"
        M5X4_DOT8(v101, v52,v53,v54,v55,v56,v57,v58,v59, v84,v85,v86,v87,v88,v89,v90,v91)
        "ds_read_b128 v[52:55], %16 offset:2624\n\t" "ds_read_b128 v[56:59], %16 offset:6848\n\t"
        M5X4_DOT8(v102, v60,v61,v62,v63,v64,v65,v66,v67, v84,v85,v86,v87,v88,v89,v90,v91)
        "ds_read_b128 v[60:63], %16 offset:3136\n\t" "ds_read_b128 v[64:67], %16 offset:7360\n\t"
        M5X4_DOT8(v103, v68,v69,v70,v71,v72,v73,v74,v75, v84,v85,v86,v87,v88,v89,v90,v91)
        "ds_read_b128 v[68:71], %16 offset:3648\n\t" "ds_read_b128 v[72:75], %16 offset:7872\n\t"
        "v_mul_f32 v84, v92, v99\n\t" "v_mul_f32 v85, v93, v99\n\t"
        "v_mul_f32 v86, v94, v99\n\t" "v_mul_f32 v87, v95, v99\n\t"
        "ds_read2_b32 v[92:93], %18 offset0:132 offset1:164\n\t"
        "ds_read2_b32 v[94:95], %18 offset0:196 offset1:228\n\t"
        "ds_read2_b32 v[98:99], %19 offset0:52 offset1:60\n\t"
        "v_fmac_f32 %12, v100, v84\n\t" "v_fmac_f32 %13, v101, v85\n\t"
        "v_fmac_f32 %14, v102, v86\n\t" "v_fmac_f32 %15, v103, v87\n\t"
        "ds_read_b128 v[84:87], %17 offset:704\n\t" "ds_read_b128 v[88:91], %17 offset:1856\n\t"
        "s_waitcnt lgkmcnt(11)\n\t" M5X4_DOT8(v100, v44,v45,v46,v47,v48,v49,v50,v51, v76,v77,v78,v79,v80,v81,v82,v83)
        "s_waitcnt lgkmcnt(9)\n\t"  M5X4_DOT8(v101, v52,v53,v54,v55,v56,v57,v58,v59, v76,v77,v78,v79,v80,v81,v82,v83)
        "s_waitcnt lgkmcnt(7)\n\t"  M5X4_DOT8(v102, v60,v61,v62,v63,v64,v65,v66,v67, v76,v77,v78,v79,v80,v81,v82,v83)
        "s_waitcnt lgkmcnt(5)\n\t"  M5X4_DOT8(v103, v68,v69,v70,v71,v72,v73,v74,v75, v76,v77,v78,v79,v80,v81,v82,v83)
        "s_waitcnt lgkmcnt(2)\n\t"  M5X4_SF(v76,v77,v78,v79, v96, 0,1,2,3)
        "ds_read_b128 v[76:79], %17 offset:832\n\t" "ds_read_b128 v[80:83], %17 offset:1984\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" M5X4_D_O M5X4_SF(v84,v85,v86,v87, v97, 4,5,6,7)
        "ds_read_b128 v[84:87], %17 offset:960\n\t" "ds_read_b128 v[88:91], %17 offset:2112\n\t"
        "s_waitcnt lgkmcnt(2)\n\t" M5X4_D_E M5X4_SF(v76,v77,v78,v79, v98, 8,9,10,11)
        "s_waitcnt lgkmcnt(0)\n\t" M5X4_D_O M5X4_SF(v84,v85,v86,v87, v99, 12,13,14,15)
        : "+&v"(acc[0][0]),"+&v"(acc[0][1]),"+&v"(acc[0][2]),"+&v"(acc[0][3]),
          "+&v"(acc[1][0]),"+&v"(acc[1][1]),"+&v"(acc[1][2]),"+&v"(acc[1][3]),
          "+&v"(acc[2][0]),"+&v"(acc[2][1]),"+&v"(acc[2][2]),"+&v"(acc[2][3]),
          "+&v"(acc[3][0]),"+&v"(acc[3][1]),"+&v"(acc[3][2]),"+&v"(acc[3][3])
        : "v"(addr_w), "v"(addr_x), "v"(addr_sw), "v"(addr_sx), "s"(s_base)
        : "v44","v45","v46","v47","v48","v49","v50","v51","v52","v53","v54","v55","v56","v57","v58","v59",
          "v60","v61","v62","v63","v64","v65","v66","v67","v68","v69","v70","v71","v72","v73","v74","v75",
          "v76","v77","v78","v79","v80","v81","v82","v83","v84","v85","v86","v87","v88","v89","v90","v91",
          "v92","v93","v94","v95","v96","v97","v98","v99","v100","v101","v102","v103","memory"
    );
}

#undef M5X_DOT8
#undef M5X_D_E
#undef M5X_D_O
#undef M5X_SF
#undef M5X4_DOT8
#undef M5X4_D_E
#undef M5X4_D_O
#undef M5X4_SF

// Compacted positive-only relu_tanh^2 over e[CHUNK_R][COLS] in LDS (COLS = 128 or 64).
// Splits strictly positive values into q_lt1 (0 < x < 1) and q_ge1 (1 <= x < 22)
// in a single uint16_t queue growing from opposite ends, so every wave runs 100% full
// with zero masked-off negative lanes and zero x<1 branch divergence.
template<int CHUNK_R, int COLS, int LD_E>
__device__ __forceinline__ void moe_compact_relu_tanh(
    float (*e)[LD_E], uint16_t * q_idx, unsigned & n_lt1, unsigned & n_ge1,
    int tid, int valid_rows) {
    constexpr int TOTAL = CHUNK_R * COLS;
    const int lane = tid & 63;
    const unsigned long long below_mask = (1ull << lane) - 1ull;
    if (tid == 0) { n_lt1 = 0; n_ge1 = 0; }
    __syncthreads();

    constexpr int COL_SHIFT = (COLS == 128) ? 7 : 6;
    constexpr int COL_MASK = COLS - 1;
    for (int idx = tid; idx < TOTAL; idx += 256) {
        const int rloc = idx >> COL_SHIFT;
        const int col = idx & COL_MASK;
        const bool ok = rloc < valid_rows;
        float x = ok ? (e[rloc][col] / 16.f) : 0.f;
        bool is_lt1 = false, is_ge1 = false;
        if (ok) {
            if (x <= 0.f) e[rloc][col] = 0.f;
            else if (x >= 22.f) e[rloc][col] = 256.f;
            else if (x < 1.f) is_lt1 = true;
            else is_ge1 = true;
        }
        const unsigned long long b1 = __ballot(is_lt1);
        const unsigned long long b2 = __ballot(is_ge1);
        unsigned base1 = 0, base2 = 0;
        if (b1) {
            const unsigned cnt1 = __popcll(b1);
            if (!lane) base1 = atomicAdd(&n_lt1, cnt1);
            base1 = __builtin_amdgcn_readfirstlane(base1);
            if (is_lt1) q_idx[base1 + __popcll(b1 & below_mask)] = uint16_t(idx);
        }
        if (b2) {
            const unsigned cnt2 = __popcll(b2);
            if (!lane) base2 = atomicAdd(&n_ge1, cnt2);
            base2 = __builtin_amdgcn_readfirstlane(base2);
            if (is_ge1) q_idx[TOTAL - 1 - (base2 + __popcll(b2 & below_mask))] = uint16_t(idx);
        }
    }
    __syncthreads();

    const unsigned c1 = n_lt1, c2 = n_ge1;
    for (unsigned k = tid; k < c1; k += 256) {
        const unsigned idx = q_idx[k];
        const int rloc = idx >> COL_SHIFT, col = idx & COL_MASK;
        const float x = e[rloc][col] / 16.f;
        const float t = mx_expm1_neg(-2.f * x);
        const float y = 16.f * (-t / (t + 2.f));
        e[rloc][col] = y * y;
    }
    for (unsigned k = tid; k < c2; k += 256) {
        const unsigned idx = q_idx[TOTAL - 1 - k];
        const int rloc = idx >> COL_SHIFT, col = idx & COL_MASK;
        const float x = e[rloc][col] / 16.f;
        const float t = mx_expm1_pos(2.f * x);
        const float y = 16.f * (1.f - 2.f / (t + 2.f));
        e[rloc][col] = y * y;
    }
    __syncthreads();
}

template<bool Down, int BM>
__global__ void __launch_bounds__(256, 2)
moe_mmq_128(mx_matrix w, const moe_plan plan, const moe_job * jobs, const int * job_count,
            mx_panel x, mx_panel down_panel, activations * rows) {
    static_assert(BM == 64 || BM == 48 || BM == 32);
    static_assert(order::expert_prefill == order::kind::block32_fma);
    constexpr int N = Down ? LATENT : LOCAL_EXP;
    constexpr int G = (Down ? LOCAL_EXP : LATENT) / 32;
    constexpr int TM = BM / 8;
    constexpr int BN_S = 132, BM_S = (BM == 64 ? 68 : BM == 48 ? 52 : 36);
    constexpr int CHUNK_R = BM / 2; // 32 (BM=64), 24 (BM=48), 16 (BM=32)
    static_assert(N % 128 == 0 && G % 4 == 0);

    if ((int)blockIdx.y >= *job_count) return;
    const auto job = jobs[blockIdx.y];

    __shared__ union {
        struct {
            mx_vec sw_q[2][2][2][BN_S];
            mx_vec sx_q[2][2][2][BM_S];
            float sw_d[2][2][BN_S];
            float sx_d[2][2][BM_S];
        } g;
        struct {
            float e[CHUNK_R][132];
            uint16_t q_idx[CHUNK_R * 128];
            unsigned n_lt1, n_ge1;
        } ep;
    } sm;

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 256);
    const int lm = tid >> 5, ln = tid & 31;
    const int n0 = blockIdx.x * 128;

    const int w_r = tid >> 1, w_u = tid & 1;
    const size_t w_base = size_t(job.expert * N + n0) * G;
    const auto rW  = m5_buf_rsrc((const mx_vec *)w.values + w_base, uint32_t(128 * G * 16));
    const auto rE  = m5_buf_rsrc(w.exponents + w_base, uint32_t(128 * G));
    const auto rXq = m5_buf_rsrc(x.q, uint32_t(size_t(G / 4) * x.slots * 4 * sizeof(mx_pair)));
    const auto rXd = m5_buf_rsrc(x.d, uint32_t(size_t(G / 4) * x.slots * 4 * sizeof(float)));

    const unsigned w_voff = unsigned(w_r * G + w_u) * 16u;
    const unsigned e_voff = unsigned(w_r * G + w_u);

    constexpr int NX_T = BM * 2;
    const bool x_act = (BM == 64 || BM == 32) ? (__builtin_amdgcn_readfirstlane(tid) < NX_T) : (tid < NX_T);
    const int x_tok = tid >> 1, x_u = tid & 1;
    const int x_row = job.first + (x_tok < job.count ? x_tok : 0);
    const unsigned xq_voff = unsigned(x_row * 4 + x_u) * 32u;
    const unsigned xd_voff = unsigned(x_row * 4 + x_u) * 4u;
    const unsigned xq_grp_step = unsigned(x.slots) * 128u;
    const unsigned xd_grp_step = unsigned(x.slots) * 16u;

    mx_vec pw, px_lo, px_hi;
    uint32_t pe = 0;
    float psx = 0.f;

    auto prefetch = [&](unsigned ws, unsigned es, unsigned xqs, unsigned xds) {
        pw = __builtin_amdgcn_raw_buffer_load_b128(rW, w_voff, ws, 0);
        pe = __builtin_amdgcn_raw_buffer_load_b8(rE, e_voff, es, 0);
        if (x_act) {
            px_lo = __builtin_amdgcn_raw_buffer_load_b128(rXq, xq_voff, xqs, 0);
            px_hi = __builtin_amdgcn_raw_buffer_load_b128(rXq, xq_voff + 16u, xqs, 0);
            psx   = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rXd, xd_voff, xds, 0));
        }
    };

    auto stage = [&](int buf) {
        mx_vec lo, hi;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            lo[r] = mx_four(pw[r]);
            hi[r] = mx_four(pw[r] >> 4);
        }
        sm.g.sw_q[buf][0][w_u][w_r] = lo;
        sm.g.sw_q[buf][1][w_u][w_r] = hi;
        sm.g.sw_d[buf][w_u][w_r] = ref_exponent((uint8_t)pe);
        if (x_act) {
            sm.g.sx_q[buf][0][x_u][x_tok] = px_lo;
            sm.g.sx_q[buf][1][x_u][x_tok] = px_hi;
            sm.g.sx_d[buf][x_u][x_tok] = psx;
        }
    };

    float acc[TM][4] = {};
    const unsigned base_w0  = (unsigned)(uintptr_t)&sm.g.sw_q[0][0][0][ln];
    const unsigned base_x0  = (unsigned)(uintptr_t)&sm.g.sx_q[0][0][0][lm];
    const unsigned base_sw0 = (unsigned)(uintptr_t)&sm.g.sw_d[0][0][ln];
    const unsigned base_sx0 = (unsigned)(uintptr_t)&sm.g.sx_d[0][0][lm];
    const unsigned base_w1  = (unsigned)(uintptr_t)&sm.g.sw_q[1][0][0][ln];
    const unsigned base_x1  = (unsigned)(uintptr_t)&sm.g.sx_q[1][0][0][lm];
    const unsigned base_sw1 = (unsigned)(uintptr_t)&sm.g.sw_d[1][0][ln];
    const unsigned base_sx1 = (unsigned)(uintptr_t)&sm.g.sx_d[1][0][lm];
    const unsigned s_base = __builtin_amdgcn_readfirstlane(0x4b010800u);

    auto run_micro = [&](int buf) {
        if constexpr (BM == 64) {
            if (!buf) m5_mx_micro_8x4(acc, base_w0, base_x0, base_sw0, base_sx0, s_base);
            else      m5_mx_micro_8x4(acc, base_w1, base_x1, base_sw1, base_sx1, s_base);
        } else if constexpr (BM == 48) {
            if (!buf) m5_mx_micro_6x4(acc, base_w0, base_x0, base_sw0, base_sx0, s_base);
            else      m5_mx_micro_6x4(acc, base_w1, base_x1, base_sw1, base_sx1, s_base);
        } else {
            if (!buf) m5_mx_micro_4x4(acc, base_w0, base_x0, base_sw0, base_sx0, s_base);
            else      m5_mx_micro_4x4(acc, base_w1, base_x1, base_sw1, base_sx1, s_base);
        }
    };

    prefetch(0, 0, 0, 0);
    stage(0);
    __syncthreads();

    unsigned ws = 0, es = 0, xqs = 0, xds = 0;
    #pragma unroll 1
    for (int g = 0; g + 1 < G / 4; ++g) {
        prefetch(ws + 32u, es + 2u, xqs + 64u, xds + 8u);
        run_micro(0);
        stage(1);
        __syncthreads();
        ws += 64u; es += 4u; xqs += xq_grp_step; xds += xd_grp_step;
        prefetch(ws, es, xqs, xds);
        run_micro(1);
        stage(0);
        __syncthreads();
    }
    prefetch(ws + 32u, es + 2u, xqs + 64u, xds + 8u);
    run_micro(0);
    stage(1);
    __syncthreads();
    run_micro(1);

    constexpr int TI = TM / 2;
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r0 = p * CHUNK_R;
        if (r0 >= job.count) break;
        const int valid_r = min(CHUNK_R, job.count - r0);
        if (p) __syncthreads();
        #pragma unroll
        for (int i = 0; i < TI; ++i) {
            const int r = lm + i * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                sm.ep.e[r][ln + j * 32] = acc[p * TI + i][j];
        }
        __syncthreads();
        if constexpr (!Down) {
            moe_compact_relu_tanh<CHUNK_R, 128, 132>(sm.ep.e, sm.ep.q_idx, sm.ep.n_lt1, sm.ep.n_ge1, tid, valid_r);
            const int lane = tid & 7, grp0 = tid >> 3;
            constexpr int NGRP = (CHUNK_R * 4) / 32; // 4, 3, or 2
            #pragma unroll
            for (int it = 0; it < NGRP; ++it) {
                const int blk = grp0 + it * 32;
                const int rloc = blk >> 2, sub = blk & 3;
                if (rloc >= valid_r) continue;
                const float4 v = *(const float4 *)&sm.ep.e[rloc][sub * 32 + lane * 4];
                float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
                mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
                mx = fmaxf(mx, __shfl_xor(mx, 1, 8));
                const int g = (n0 >> 5) + sub;
                const int idx = down_panel.at(job.first + r0 + rloc, g);
                if (!lane) down_panel.d[idx] = __half2float(__float2half_rn(mx / 127.f));
                const float inv = mx ? 127.f / mx : 0.f;
                unsigned bits = (unsigned(int(nearbyintf(v.x * inv))) & 255u)
                              | ((unsigned(int(nearbyintf(v.y * inv))) & 255u) << 8)
                              | ((unsigned(int(nearbyintf(v.z * inv))) & 255u) << 16)
                              | ((unsigned(int(nearbyintf(v.w * inv))) & 255u) << 24);
                *(unsigned *)((int8_t *)&down_panel.q[idx] + lane * 4) = bits;
            }
        } else {
            constexpr int NF4 = (CHUNK_R * 32) / 256; // 4, 3, or 2
            #pragma unroll
            for (int it = 0; it < NF4; ++it) {
                const int idx = tid + it * 256;
                const int rloc = idx >> 5;
                if (rloc >= valid_r) continue;
                const int c4 = (idx & 31) << 2;
                const int slot = plan.slot[job.first + r0 + rloc];
                float * dst = rows[slot / USED].expert + (slot % USED) * LATENT + n0 + c4;
                *(float4 *)dst = *(const float4 *)&sm.ep.e[rloc][c4];
            }
        }
    }
}

// 16x128 CH=4 kernel for Up16: 256 threads = 8 (M/2) x 32 (N/4), 2x4 microtile
// (2x weight reuse in registers vs 16x64, full 64-byte coalesced weight loads,
// b32 4-exponent loads, half the grid, 83 VGPR, 21.4 KB LDS -> 3 WG/CU, 0 scratch).
__global__ void __launch_bounds__(256, 2)
moe_mmq_16x128_up(mx_matrix w, const moe_plan plan, const moe_job * jobs, const int * job_count,
                  mx_panel x, mx_panel down_panel, activations * rows) {
    static_assert(order::expert_prefill == order::kind::block32_fma);
    constexpr int N = LOCAL_EXP;
    constexpr int G = LATENT / 32;
    if ((int)blockIdx.y >= *job_count) return;
    const auto job = jobs[blockIdx.y];

    __shared__ union {
        struct {
            mx_vec sw_q[4][2][130]; // 16640 B (2-bank padded stride)
            mx_vec sx_q[4][2][18];  //  2304 B
            float sw_d[4][132];     //  2112 B
            float sx_d[4][20];      //   320 B
        } g;                        // 21376 B -> 3 WG/CU
        struct {
            float e[16][132];       //  8448 B
            uint16_t q_idx[16 * 128]; // 4096 B
            unsigned n_lt1, n_ge1;
        } ep;
    } sm;

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 256);
    const int lm = tid >> 5, ln = tid & 31;
    const int n0 = blockIdx.x * 128;

    const int w_r = tid >> 2, w_k = tid & 3;
    const size_t w_base = size_t(job.expert * N + n0) * G;
    const auto rW  = m5_buf_rsrc((const mx_vec *)w.values + w_base, uint32_t(128 * G * 16));
    const auto rE  = m5_buf_rsrc(w.exponents + w_base, uint32_t(128 * G));
    const auto rXq = m5_buf_rsrc(x.q, uint32_t(size_t(G / 4) * x.slots * 4 * sizeof(mx_pair)));
    const auto rXd = m5_buf_rsrc(x.d, uint32_t(size_t(G / 4) * x.slots * 4 * sizeof(float)));

    const unsigned w_voff0 = unsigned(w_r * G + w_k) * 16u;
    const unsigned w_voff1 = unsigned((w_r + 64) * G + w_k) * 16u;
    const bool e_act = __builtin_amdgcn_readfirstlane(tid) < 128;
    const unsigned e_voff = unsigned(tid * G);
    const bool x_act = __builtin_amdgcn_readfirstlane(tid) < 64;
    const int x_tok = tid >> 2, x_k = tid & 3;
    const int x_row = job.first + (x_tok < job.count ? x_tok : 0);
    const unsigned xq_voff = unsigned(x_row * 4 + x_k) * 32u;
    const unsigned xd_voff = unsigned(x_row * 4 + x_k) * 4u;
    const unsigned xq_grp_step = unsigned(x.slots) * 128u;
    const unsigned xd_grp_step = unsigned(x.slots) * 16u;

    mx_vec pw0, pw1, px_lo, px_hi;
    uint32_t pe4 = 0;
    float psx = 0.f;
    auto prefetch = [&](unsigned ws, unsigned es, unsigned xqs, unsigned xds) {
        pw0 = __builtin_amdgcn_raw_buffer_load_b128(rW, w_voff0, ws, 0);
        pw1 = __builtin_amdgcn_raw_buffer_load_b128(rW, w_voff1, ws, 0);
        if (e_act) pe4 = __builtin_amdgcn_raw_buffer_load_b32(rE, e_voff, es, 0);
        if (x_act) {
            px_lo = __builtin_amdgcn_raw_buffer_load_b128(rXq, xq_voff, xqs, 0);
            px_hi = __builtin_amdgcn_raw_buffer_load_b128(rXq, xq_voff + 16u, xqs, 0);
            psx   = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rXd, xd_voff, xds, 0));
        }
    };
    auto stage = [&]() {
        mx_vec lo0, hi0, lo1, hi1;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            lo0[r] = mx_four(pw0[r]); hi0[r] = mx_four(pw0[r] >> 4);
            lo1[r] = mx_four(pw1[r]); hi1[r] = mx_four(pw1[r] >> 4);
        }
        sm.g.sw_q[w_k][0][w_r]      = lo0; sm.g.sw_q[w_k][1][w_r]      = hi0;
        sm.g.sw_q[w_k][0][w_r + 64] = lo1; sm.g.sw_q[w_k][1][w_r + 64] = hi1;
        if (e_act) {
            sm.g.sw_d[0][tid] = ref_exponent((uint8_t)(pe4));
            sm.g.sw_d[1][tid] = ref_exponent((uint8_t)(pe4 >> 8));
            sm.g.sw_d[2][tid] = ref_exponent((uint8_t)(pe4 >> 16));
            sm.g.sw_d[3][tid] = ref_exponent((uint8_t)(pe4 >> 24));
        }
        if (x_act) {
            sm.g.sx_q[x_k][0][x_tok] = px_lo;
            sm.g.sx_q[x_k][1][x_tok] = px_hi;
            sm.g.sx_d[x_k][x_tok] = psx;
        }
    };

    float acc[2][4] = {};
    const unsigned s_base = __builtin_amdgcn_readfirstlane(0x4b010800u);
    prefetch(0, 0, 0, 0);
    unsigned ws = 0, es = 0, xqs = 0, xds = 0;
    #pragma unroll 1
    for (int g = 0; g < G / 4; ++g) {
        stage();
        __syncthreads();
        if (g + 1 < G / 4) {
            ws += 64u; es += 4u; xqs += xq_grp_step; xds += xd_grp_step;
            prefetch(ws, es, xqs, xds);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const mx_vec xl0 = sm.g.sx_q[k][0][lm],     xh0 = sm.g.sx_q[k][1][lm];
            const mx_vec xl1 = sm.g.sx_q[k][0][lm + 8], xh1 = sm.g.sx_q[k][1][lm + 8];
            const float dx0 = sm.g.sx_d[k][lm], dx1 = sm.g.sx_d[k][lm + 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = ln + j * 32;
                const mx_vec wl = sm.g.sw_q[k][0][col], wh = sm.g.sw_q[k][1][col];
                const float dw = sm.g.sw_d[k][col];
                int a0 = (int)s_base, a1 = (int)s_base;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    a0 = __builtin_amdgcn_sdot4(wl[r], xl0[r], a0, false);
                    a1 = __builtin_amdgcn_sdot4(wl[r], xl1[r], a1, false);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    a0 = __builtin_amdgcn_sdot4(wh[r], xh0[r], a0, false);
                    a1 = __builtin_amdgcn_sdot4(wh[r], xh1[r], a1, false);
                }
                acc[0][j] = fmaf(__int_as_float(a0) - __uint_as_float(s_base), dw * dx0, acc[0][j]);
                acc[1][j] = fmaf(__int_as_float(a1) - __uint_as_float(s_base), dw * dx1, acc[1][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sm.ep.e[lm + i * 8][ln + j * 32] = acc[i][j];
    __syncthreads();
    moe_compact_relu_tanh<16, 128, 132>(sm.ep.e, sm.ep.q_idx, sm.ep.n_lt1, sm.ep.n_ge1, tid, job.count);
    const int lane = tid & 7, grp0 = tid >> 3;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int blk = grp0 + it * 32;
        const int rloc = blk >> 2, sub = blk & 3;
        if (rloc >= job.count) continue;
        const float4 v = *(const float4 *)&sm.ep.e[rloc][sub * 32 + lane * 4];
        float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
        mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
        mx = fmaxf(mx, __shfl_xor(mx, 1, 8));
        const int g = (n0 >> 5) + sub, idx = down_panel.at(job.first + rloc, g);
        if (!lane) down_panel.d[idx] = __half2float(__float2half_rn(mx / 127.f));
        const float inv = mx ? 127.f / mx : 0.f;
        unsigned bits = (unsigned(int(nearbyintf(v.x * inv))) & 255u)
                      | ((unsigned(int(nearbyintf(v.y * inv))) & 255u) << 8)
                      | ((unsigned(int(nearbyintf(v.z * inv))) & 255u) << 16)
                      | ((unsigned(int(nearbyintf(v.w * inv))) & 255u) << 24);
        *(unsigned *)((int8_t *)&down_panel.q[idx] + lane * 4) = bits;
    }
}

// 16x64 CH=4 kernel (full 64-byte coalesced weight loads, b32 4-exponent loads, 4 W/S)
template<bool Down>
__global__ void __launch_bounds__(256, 4)
moe_mmq_16x64(mx_matrix w, const moe_plan plan, const moe_job * jobs, const int * job_count,
              mx_panel x, mx_panel down_panel, activations * rows) {
    static_assert(order::expert_prefill == order::kind::block32_fma);
    constexpr int N = Down ? LATENT : LOCAL_EXP;
    constexpr int G = (Down ? LOCAL_EXP : LATENT) / 32;
    if ((int)blockIdx.y >= *job_count) return;
    const auto job = jobs[blockIdx.y];

    __shared__ union {
        struct {
            mx_vec sw_q[4][2][66]; // 8448 B
            mx_vec sx_q[4][2][18]; // 2304 B
            float sw_d[4][68];     // 1088 B
            float sx_d[4][20];     // 320 B
        } g;                       // 12160 B -> 5 WG/CU
        struct {
            float e[16][68];
            uint16_t q_idx[16 * 64];
            unsigned n_lt1, n_ge1;
        } ep;
    } sm;

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 256);
    const int lm = tid >> 4, ln = tid & 15;
    const int n0 = blockIdx.x * 64;

    const int w_r = tid >> 2, w_k = tid & 3;
    const size_t w_base = size_t(job.expert * N + n0) * G;
    const auto rW  = m5_buf_rsrc((const mx_vec *)w.values + w_base, uint32_t(64 * G * 16));
    const auto rE  = m5_buf_rsrc(w.exponents + w_base, uint32_t(64 * G));
    const auto rXq = m5_buf_rsrc(x.q, uint32_t(size_t(G / 4) * x.slots * 4 * sizeof(mx_pair)));
    const auto rXd = m5_buf_rsrc(x.d, uint32_t(size_t(G / 4) * x.slots * 4 * sizeof(float)));

    const unsigned w_voff = unsigned(w_r * G + w_k) * 16u;
    const bool wave0 = __builtin_amdgcn_readfirstlane(tid) < 64;
    const unsigned e_voff = unsigned(tid * G);
    const int x_tok = tid >> 2, x_k = tid & 3;
    const int x_row = job.first + (x_tok < job.count ? x_tok : 0);
    const unsigned xq_voff = unsigned(x_row * 4 + x_k) * 32u;
    const unsigned xd_voff = unsigned(x_row * 4 + x_k) * 4u;
    const unsigned xq_grp_step = unsigned(x.slots) * 128u;
    const unsigned xd_grp_step = unsigned(x.slots) * 16u;

    mx_vec pw, px_lo, px_hi;
    uint32_t pe4 = 0;
    float psx = 0.f;
    auto prefetch = [&](unsigned ws, unsigned es, unsigned xqs, unsigned xds) {
        pw = __builtin_amdgcn_raw_buffer_load_b128(rW, w_voff, ws, 0);
        if (wave0) {
            pe4 = __builtin_amdgcn_raw_buffer_load_b32(rE, e_voff, es, 0);
            px_lo = __builtin_amdgcn_raw_buffer_load_b128(rXq, xq_voff, xqs, 0);
            px_hi = __builtin_amdgcn_raw_buffer_load_b128(rXq, xq_voff + 16u, xqs, 0);
            psx   = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rXd, xd_voff, xds, 0));
        }
    };
    auto stage = [&]() {
        mx_vec lo, hi;
        #pragma unroll
        for (int r = 0; r < 4; ++r) { lo[r] = mx_four(pw[r]); hi[r] = mx_four(pw[r] >> 4); }
        sm.g.sw_q[w_k][0][w_r] = lo;
        sm.g.sw_q[w_k][1][w_r] = hi;
        if (wave0) {
            sm.g.sw_d[0][tid] = ref_exponent((uint8_t)(pe4));
            sm.g.sw_d[1][tid] = ref_exponent((uint8_t)(pe4 >> 8));
            sm.g.sw_d[2][tid] = ref_exponent((uint8_t)(pe4 >> 16));
            sm.g.sw_d[3][tid] = ref_exponent((uint8_t)(pe4 >> 24));
            sm.g.sx_q[x_k][0][x_tok] = px_lo;
            sm.g.sx_q[x_k][1][x_tok] = px_hi;
            sm.g.sx_d[x_k][x_tok] = psx;
        }
    };

    float acc[4] = {};
    const unsigned s_base = __builtin_amdgcn_readfirstlane(0x4b010800u);
    prefetch(0, 0, 0, 0);
    unsigned ws = 0, es = 0, xqs = 0, xds = 0;
    #pragma unroll 1
    for (int g = 0; g < G / 4; ++g) {
        stage();
        __syncthreads();
        if (g + 1 < G / 4) {
            ws += 64u; es += 4u; xqs += xq_grp_step; xds += xd_grp_step;
            prefetch(ws, es, xqs, xds);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const mx_vec xl = sm.g.sx_q[k][0][lm], xh = sm.g.sx_q[k][1][lm];
            const float dx = sm.g.sx_d[k][lm];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = ln + j * 16;
                const mx_vec wl = sm.g.sw_q[k][0][col], wh = sm.g.sw_q[k][1][col];
                const float dw = sm.g.sw_d[k][col];
                int a = (int)s_base;
                #pragma unroll
                for (int r = 0; r < 4; ++r) a = __builtin_amdgcn_sdot4(wl[r], xl[r], a, false);
                #pragma unroll
                for (int r = 0; r < 4; ++r) a = __builtin_amdgcn_sdot4(wh[r], xh[r], a, false);
                acc[j] = fmaf(__int_as_float(a) - __uint_as_float(s_base), dw * dx, acc[j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) sm.ep.e[lm][ln + j * 16] = acc[j];
    __syncthreads();
    if constexpr (!Down) {
        moe_compact_relu_tanh<16, 64, 68>(sm.ep.e, sm.ep.q_idx, sm.ep.n_lt1, sm.ep.n_ge1, tid, job.count);
        const int lane = tid & 7, blk = tid >> 3;
        const int r = blk >> 1, sub = blk & 1;
        if (r < job.count) {
            const float4 v = *(const float4 *)&sm.ep.e[r][sub * 32 + lane * 4];
            float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 1, 8));
            const int g = (n0 >> 5) + sub, idx = down_panel.at(job.first + r, g);
            if (!lane) down_panel.d[idx] = __half2float(__float2half_rn(mx / 127.f));
            const float inv = mx ? 127.f / mx : 0.f;
            unsigned bits = (unsigned(int(nearbyintf(v.x * inv))) & 255u)
                          | ((unsigned(int(nearbyintf(v.y * inv))) & 255u) << 8)
                          | ((unsigned(int(nearbyintf(v.z * inv))) & 255u) << 16)
                          | ((unsigned(int(nearbyintf(v.w * inv))) & 255u) << 24);
            *(unsigned *)((int8_t *)&down_panel.q[idx] + lane * 4) = bits;
        }
    } else {
        const int r = tid >> 4, c4 = (tid & 15) << 2;
        if (r < job.count) {
            const int slot = plan.slot[job.first + r];
            float * dst = rows[slot / USED].expert + (slot % USED) * LATENT + n0 + c4;
            *(float4 *)dst = *(const float4 *)&sm.ep.e[r][c4];
        }
    }
}

__global__ void moe_scan_4b(moe_plan plan, int parts,
                            moe_job * j64, moe_job * j48, moe_job * j32, moe_job * j16) {
    static_assert(NE == 512);
    __shared__ int4 w_a[8];
    __shared__ int w_b[8];
    const int e = threadIdx.x, lane = e & 63, wave = e >> 6;
    int count = 0;
    for (int p = 0; p < parts; ++p) count += plan.offsets[p][e];
    int n64 = count / 64, rem = count % 64;
    int n48 = 0, n32 = 0, n16 = 0;
    if (rem >= 49)      ++n64;
    else if (rem >= 33) n48 = 1;
    else if (rem >= 17) n32 = 1;
    else if (rem > 0)   n16 = 1;

    int row = count, c64 = n64, c48 = n48, c32 = n32, c16 = n16;
    for (int d = 1; d < WAVE; d *= 2) {
        const int a = __shfl_up(row, d, WAVE), b = __shfl_up(c64, d, WAVE),
                  c = __shfl_up(c48, d, WAVE), f = __shfl_up(c32, d, WAVE), g = __shfl_up(c16, d, WAVE);
        if (lane >= d) { row += a; c64 += b; c48 += c; c32 += f; c16 += g; }
    }
    if (lane == 63) { w_a[wave] = make_int4(row, c64, c48, c32); w_b[wave] = c16; }
    __syncthreads();
    for (int w = 0; w < wave; ++w) {
        row += w_a[w].x; c64 += w_a[w].y; c48 += w_a[w].z; c32 += w_a[w].w; c16 += w_b[w];
    }
    if (e == NE - 1) {
        plan.count[0] = c64; plan.count[1] = c48;
        plan.count[2] = c32; plan.count[3] = c16;
    }
    row -= count;
    int cur = row, left = count;
    int o64 = c64 - n64, o48 = c48 - n48, o32 = c32 - n32, o16 = c16 - n16;
    for (int j = 0; j < n64; ++j) { const int t = min(64, left); j64[o64 + j] = {e, cur, t}; cur += t; left -= t; }
    if (n48) { const int t = min(48, left); j48[o48] = {e, cur, t}; cur += t; left -= t; }
    if (n32) { const int t = min(32, left); j32[o32] = {e, cur, t}; cur += t; left -= t; }
    if (n16) { const int t = min(16, left); j16[o16] = {e, cur, t}; cur += t; left -= t; }
    for (int p = 0; p < parts; ++p) {
        const int c = plan.offsets[p][e];
        plan.offsets[p][e] = row;
        row += c;
    }
}

template<int BM, int UM, int UN, int DM, int DN>
inline void moe_grouped(engine_card & k, const ref_layer & l, int m) {
    mx_panel x(k, m);
    moe_sort<BM>(k, m);
    moe_once<<<m, LATENT/4>>>(k.rows);
    moe_expand<<<(x.slots+3)/4, 256>>>(k.rows, k.plan, x);
    moe_launch<false,BM,64,UM,UN>(k, l.exp_up, x);
    moe_act4<<<ACT_GROUPS*x.slots, 256>>>(k.rows, k.plan, x);
    moe_launch<true,BM,64,DM,DN>(k, l.exp_down, x);
    moe_weighted<<<m, 192>>>(k.rows, k.exchange);
}

inline void moe_grouped_4b(engine_card & k, const ref_layer & l, int m, bool run_weighted = true) {
    const int slots = m * USED;
    const int parts = (slots + 255) / 256;
    const int max64 = slots / 49;
    const int max48 = std::min(NE, slots / 33);
    const int max32 = std::min(NE, slots / 17);
    const int max16 = std::min(NE, slots);
    // 1/49 + 1/33 + 1/17 < 1/4. These four disjoint job
    // ranges fit the same slots/4 + NE bound as the small path.
    moe_job * j64 = k.plan.jobs;
    moe_job * j48 = j64 + max64;
    moe_job * j32 = j48 + max48;
    moe_job * j16 = j32 + max32;

    mx_panel up_x(k, m), dn_x(k, m);
    constexpr int up_blocks = USED * (LATENT / 32);
    constexpr int dn_blocks = USED * (LOCAL_EXP / 32);
    static_assert(mx_up_bytes == up_blocks * (sizeof(mx_pair) + sizeof(float)) && mx_up_bytes % 16 == 0);
    char * base = (char *)k.mx;
    const size_t up_q_bytes = size_t(m) * up_blocks * sizeof(mx_pair);
    const size_t up_d_bytes = size_t(m) * up_blocks * sizeof(float);
    up_x.q = (mx_pair *)base;
    up_x.d = (float *)(base + up_q_bytes);
    const size_t dn_off = (up_q_bytes + up_d_bytes + 15) & ~size_t(15);
    dn_x.q = (mx_pair *)(base + dn_off);
    dn_x.d = (float *)(base + dn_off + size_t(m) * dn_blocks * sizeof(mx_pair));

    moe_hist<<<parts, 256>>>(k.rows, slots, k.plan);
    moe_scan_4b<<<1, NE>>>(k.plan, parts, j64, j48, j32, j16);
    moe_scatter<<<parts, 256>>>(k.rows, slots, k.plan);
    moe_once<<<m, LATENT / 4>>>(k.rows);
    moe_expand<<<(slots + 3) / 4, 256>>>(k.rows, k.plan, up_x);

    if (max64) moe_mmq_128<false, 64><<<dim3(LOCAL_EXP / 128, max64), 256>>>(l.exp_up, k.plan, j64, k.plan.count + 0, up_x, dn_x, k.rows);
    if (max48) moe_mmq_128<false, 48><<<dim3(LOCAL_EXP / 128, max48), 256>>>(l.exp_up, k.plan, j48, k.plan.count + 1, up_x, dn_x, k.rows);
    if (max32) moe_mmq_128<false, 32><<<dim3(LOCAL_EXP / 128, max32), 256>>>(l.exp_up, k.plan, j32, k.plan.count + 2, up_x, dn_x, k.rows);
    if (max16) moe_mmq_16x128_up<<<dim3(LOCAL_EXP / 128, max16), 256>>>(l.exp_up, k.plan, j16, k.plan.count + 3, up_x, dn_x, k.rows);

    if (max64) moe_mmq_128<true, 64><<<dim3(LATENT / 128, max64), 256>>>(l.exp_down, k.plan, j64, k.plan.count + 0, dn_x, dn_x, k.rows);
    if (max48) moe_mmq_128<true, 48><<<dim3(LATENT / 128, max48), 256>>>(l.exp_down, k.plan, j48, k.plan.count + 1, dn_x, dn_x, k.rows);
    if (max32) moe_mmq_128<true, 32><<<dim3(LATENT / 128, max32), 256>>>(l.exp_down, k.plan, j32, k.plan.count + 2, dn_x, dn_x, k.rows);
    if (max16) moe_mmq_16x64<true><<<dim3(LATENT / 64, max16), 256>>>(l.exp_down, k.plan, j16, k.plan.count + 3, dn_x, dn_x, k.rows);

    if (run_weighted) moe_weighted<<<m, 192>>>(k.rows, k.exchange);
}

inline void fast_moe(engine_card & k, int i, float scale, int m, bool run_weighted = true) {
    const auto & l = k.layers[i];
    moe_route<<<m, WAVE>>>(k.rows, l.bias, scale, k.ties+i);
    if (m <= MOE_SMALL) moe_grouped<4,1,2,1,2>(k, l, m);
    else moe_grouped_4b(k, l, m, run_weighted);
}

enum class moe_mode { fast, r1, check };
static moe_mode moe_path() {
    const char * mode = qz_env_str("QZ_M5_MOE_MODE");
    if (!mode || !strcmp(mode, "fast")) return moe_mode::fast;
    if (!strcmp(mode, "r1")) return moe_mode::r1;
    if (!strcmp(mode, "check")) return moe_mode::check;
    throw std::runtime_error("unknown MoE mode");
}

// The snapshot lives across both passes, including the shared FFN.
// Swap the incoming and R1 outgoing residuals before replaying fast.
enum class moe_stage { input, projection, partial, reduced, output };

template<class T>
__device__ inline void moe_verify(T * expected, const T * actual, int n, bool save, int * error, int t) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (save) expected[i] = actual[i];
        else if (__builtin_bit_cast(unsigned, expected[i]) != __builtin_bit_cast(unsigned, actual[i]))
            atomicMin(error, t);
    }
}

__global__ void moe_check(moe_snapshot * snapshots, activations * rows, const exchange_row * x,
                          moe_stage stage, bool save, int * error) {
    const int t = blockIdx.x;
    auto & b = rows[t];
    auto & s = snapshots[t];
    if (stage == moe_stage::input) {
        moe_verify(s.streams, b.streams, HC*D, true, error, t);
        moe_verify(b.latent_part, b.routed, D, false, error+9, t);
    } else if (stage == moe_stage::projection) {
        moe_verify(s.projection, b.latent, LATENT, save, error, t);
    } else if (stage == moe_stage::partial) {
        moe_verify(s.ids, b.ids, USED, save, error+1, t);
        moe_verify(s.norm, b.norm_weight, USED, save, error+2, t);
        moe_verify(s.scaled, b.scaled_weight, USED, save, error+3, t);
        moe_verify(s.partial, x[t].part, LATENT, save, error+4, t);
    } else if (stage == moe_stage::reduced) {
        moe_verify(s.reduced, x[t].update, LATENT, save, error+5, t);
    } else {
        moe_verify(s.latent, b.latent, LATENT, save, error+6, t);
        moe_verify(s.update, x[t].update, D, save, error+7, t);
        if (save) {
            for (int j = threadIdx.x; j < HC*D; j += blockDim.x) {
                const float v = b.streams[j];
                b.streams[j] = s.streams[j];
                s.streams[j] = v;
            }
        } else moe_verify(s.streams, b.streams, HC*D, false, error+8, t);
    }
}
