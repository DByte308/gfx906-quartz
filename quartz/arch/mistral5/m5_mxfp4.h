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
__global__ void moe_hist(const activations * rows, int n, moe_plan * plan) {
    __shared__ int count[NE];
    const int j = threadIdx.x, s = blockIdx.x*256+j;
    count[j] = count[j+256] = 0;
    __syncthreads();
    if (s < n) atomicAdd(count + rows[s/USED].ids[s%USED], 1);
    __syncthreads();
    plan->offsets[blockIdx.x][j] = count[j];
    plan->offsets[blockIdx.x][j+256] = count[j+256];
}

// Two parallel prefix sums yield the compact activation rows and the
// MMQ task ranges. The CPU never reads the expert loads or job count.
template<int BM>
__global__ void moe_scan(moe_plan * plan, int parts) {
    static_assert(BM >= 4 && NE == 512);
    __shared__ int2 waves[8];
    const int e = threadIdx.x, lane = e%64, wave = e/64;
    int count = 0;
    for (int p = 0; p < parts; ++p) count += plan->offsets[p][e];
    const int jobs = (count+BM-1)/BM;
    int row = count, job = jobs;
    for (int d = 1; d < WAVE; d *= 2) {
        const int a = __shfl_up(row, d, WAVE), b = __shfl_up(job, d, WAVE);
        if (lane >= d) { row += a; job += b; }
    }
    if (lane == 63) waves[wave] = make_int2(row, job);
    __syncthreads();
    for (int w = 0; w < wave; ++w) { row += waves[w].x; job += waves[w].y; }
    if (e == NE-1) plan->count = job;
    row -= count;
    for (int j = 0; j < jobs; ++j)
        plan->jobs[job-jobs+j] = {e, row+j*BM, min(BM, count-j*BM)};
    for (int p = 0; p < parts; ++p) {
        const int c = plan->offsets[p][e];
        plan->offsets[p][e] = row;
        row += c;
    }
}

__global__ void moe_scatter(const activations * rows, int n, moe_plan * plan) {
    __shared__ unsigned long long masks[4][NE];
    const int j = threadIdx.x, wave = j/64, s = blockIdx.x*256+j;
    for (int w = 0; w < 4; ++w) masks[w][j] = masks[w][j+256] = 0;
    __syncthreads();
    const int e = s < n ? rows[s/USED].ids[s%USED] : 0;
    const auto bit = 1ull << (j%64);
    if (s < n) atomicOr(&masks[wave][e], bit);
    __syncthreads();
    if (s >= n) return;
    int at = plan->offsets[blockIdx.x][e] + __popcll(masks[wave][e] & (bit-1));
    for (int w = 0; w < wave; ++w) at += __popcll(masks[w][e]);
    plan->slot[at] = s;
}

using mx_vec = unsigned __attribute__((ext_vector_type(4)));
struct mx_pair { mx_vec lo, hi; };

// Reuse the local GDP preparation panel after its pending rows have
// been saved. Up and down use this space successively. There is no
// padding between experts or storage proportional to the context.
struct mx_panel {
    mx_pair * q;
    float * d;
    int slots;

    mx_panel(engine_card & k, int m) : q((mx_pair *)k.gdp_rows), slots(m*USED) {
        constexpr int blocks = USED*LOCAL_EXP/32;
        static_assert(sizeof(gdp_input)*HEADS >= blocks*(sizeof(mx_pair)+sizeof(float)));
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

__global__ void moe_expand(const activations * rows, const moe_plan * plan, mx_panel panel) {
    const int row = blockIdx.x*4 + threadIdx.x/64, lane = threadIdx.x%64;
    if (row >= panel.slots) return;
    const auto & src = rows[plan->slot[row]/USED].input;
    if (lane < 48) {
        const int g = lane/2;
        __builtin_memcpy((char *)&panel.q[panel.at(row,g)]+(lane%2)*16, src.values+16*lane, 16);
    }
    if (lane < 24) panel.d[panel.at(row,lane)] = src.scales[lane];
}

__global__ void moe_act4(const activations * rows, const moe_plan * plan, mx_panel panel) {
    const int row = blockIdx.x/2, s = plan->slot[row];
    const int g = blockIdx.x%2*32 + threadIdx.x/8, idx = panel.at(row,g);
    moe_pack4<true>(rows[s/USED].exp_up + s%USED*LOCAL_EXP + g*32, (int8_t *)&panel.q[idx], panel.d+idx);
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
moe_mmq(mx_matrix w, const moe_plan * plan, mx_panel x, activations * rows) {
    static_assert(order::expert_prefill == order::kind::block32_fma);
    constexpr int N = Down ? LATENT : LOCAL_EXP, G = (Down ? LOCAL_EXP : LATENT)/32;
    constexpr int X = BM/TM, Y = BN/TN, NT = X*Y, depth = 4;
    constexpr int NW = (BN*4+NT-1)/NT, NX = (BM*4+NT-1)/NT;
    static_assert(N%BN == 0 && G%4 == 0 && NT%64 == 0);
    if (blockIdx.y >= plan->count) return;
    const auto job = plan->jobs[blockIdx.y];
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
        const int slot = plan->slot[job.first+r];
        auto & dest = rows[slot/USED];
        float * y = (Down ? dest.exp_down : dest.exp_up) + slot%USED*N;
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
// MMQ has already scattered down rows back to their original ranks.
__global__ void moe_weighted(const activations * rows, exchange_row * dst) {
    static_assert(order::cpu<order::expert_sum>);
    const auto & b = rows[blockIdx.x];
    for (int j = threadIdx.x; j < LATENT; j += blockDim.x) {
        float sum = 0;
        for (int r = 0; r < USED; ++r) sum = fmaf(b.exp_down[r*LATENT+j], b.scaled_weight[r], sum);
        dst[blockIdx.x].part[j] = sum;
    }
}

__global__ void moe_join(const activations * rows, exchange_row * dst) {
    static_assert(order::cpu<order::shared_latent>);
    for (int j = threadIdx.x; j < D; j += blockDim.x)
        dst[blockIdx.x].part[j] += rows[blockIdx.x].latent_part[j];
}

template<int BM, int UM, int UN, int DM, int DN>
inline void moe_grouped(engine_card & k, const ref_layer & l, int m) {
    mx_panel x(k, m);
    moe_sort<BM>(k, m);
    moe_once<<<m, LATENT/4>>>(k.rows);
    moe_expand<<<(x.slots+3)/4, 256>>>(k.rows, k.plan, x);
    moe_launch<false,BM,64,UM,UN>(k, l.exp_up, x);
    moe_act4<<<2*x.slots, 256>>>(k.rows, k.plan, x);
    moe_launch<true,BM,64,DM,DN>(k, l.exp_down, x);
    moe_weighted<<<m, 256>>>(k.rows, k.exchange);
}

inline void fast_moe(engine_card & k, int i, float scale, int m) {
    const auto & l = k.layers[i];
    moe_route<<<m, WAVE>>>(k.rows, l.bias, scale, k.ties+i);
    // Measured on the two local shapes. No expert switches to GEMV,
    // even when it is the only assignment in a tile.
    if (m <= 256) moe_grouped<4,1,2,1,2>(k, l, m);
    else if (m <= 1280) moe_grouped<16,2,4,4,2>(k, l, m);
    else moe_grouped<32,4,4,4,4>(k, l, m);
}

enum class moe_mode { fast, r1, check };
static moe_mode moe_path() {
    const char * mode = qz_env_str("QZ_M5_MOE_MODE");
    if (!mode || !strcmp(mode, "fast")) return moe_mode::fast;
    if (!strcmp(mode, "r1")) return moe_mode::r1;
    if (!strcmp(mode, "check")) return moe_mode::check;
    throw std::runtime_error("unknown MoE mode");
}

// Check the same complete sublayer twice. The local WY panel is dead
// between GDP mixers. Save the incoming residual there, then swap in
// R1's outgoing residual before replaying fast on the original input.
struct moe_snapshot {
    float streams[HC*D], projection[LATENT], partial[LATENT], reduced[LATENT], latent[LATENT];
    int ids[USED];
    float norm[USED], scaled[USED];
};
static_assert(WY*sizeof(moe_snapshot) <= HEADS*sizeof(wy_tile<WY>));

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
        // The convolution panel is also dead throughout this sublayer.
        moe_verify(b.mixed, x[t].update, D, save, error+7, t);
        if (save) {
            for (int j = threadIdx.x; j < HC*D; j += blockDim.x) {
                const float v = b.streams[j];
                b.streams[j] = s.streams[j];
                s.streams[j] = v;
            }
        } else moe_verify(s.streams, b.streams, HC*D, false, error+8, t);
    }
}
