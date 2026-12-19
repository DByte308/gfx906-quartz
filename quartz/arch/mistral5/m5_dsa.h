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

// Transpose panels in LDS. Each thread holds four heads for each of
// several keys, accumulating in FP32 across successive depth panels.
template<int M, int N, int B>
__global__ void dsa_index(ref_kv cache, const activations * rows, int start, int m, float * scores) {
    static_assert(order::index_prefill == order::kind::serial_fma && order::cpu<order::index_sum>);
    static_assert(IDX_HEADS == 4 && IDX_DIM % B == 0 && 256 % M == 0 && N % (256/M) == 0);
    constexpr int J = 256/M, P = N/J;
    __shared__ float q[B][4*M+1], k[B][N+1];
    const int tid = threadIdx.x, base = blockIdx.x*N, first = blockIdx.y*M;
    const int t = first + tid/J, col = tid%J;
    static_assert(N == PAGE);
    const int physical = cache.phys(base);
    float acc[P][4] = {};
    for (int d = 0; d < IDX_DIM; d += B) {
        #pragma unroll
        for (int i = tid; i < 4*M*B; i += 256) {
            const int r = i/B, j = i%B;
            q[j][r] = first+r/4 < m ? rows[first+r/4].index_query[(r%4)*IDX_DIM+d+j] : 0.f;
        }
        #pragma unroll
        for (int i = tid; i < N*B; i += 256) {
            const int r = i/B, j = i%B;
            k[j][r] = base+r < start+m ? __half2float(cache.index[physical+r][d+j]) : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            #pragma unroll
            for (int a = 0; a < P; ++a)
                #pragma unroll
                for (int h = 0; h < 4; ++h)
                    acc[a][h] = fmaf(q[j][tid/J*4+h], k[j][col+a*J], acc[a][h]);
        }
        __syncthreads();
    }
    if (t >= m) return;
    #pragma unroll
    for (int a = 0; a < P; ++a) {
        float s = 0;
        #pragma unroll
        for (int h = 0; h < 4; ++h) s += fmaxf(acc[a][h], 0.f) * rows[t].index_weight[h];
        const int p = base + col + a*J;
        if (p <= start+t) scores[t*(start+m)+p] = s + 0.f;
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

// One wave per query and local head. Four 16-lane groups each stream a
// half2 per depth step. Shuffle the four weights and positions across the
// wave to update four adjacent value dimensions per lane. No QK matrix.
__global__ void dsa_attention(ref_kv cache, activations * rows, const int32_t * ids, int start) {
    static_assert(HD == 256 && WAVE == 64);
    static_assert(order::mqa_prefill == order::kind::online_f32 && order::online_keys == 4);
    const int lane = threadIdx.x, group = lane/16, h = blockIdx.x, t = blockIdx.y;
    const int n = ids ? INDEX_K : start+t+1;
    float q[8][2], out[4] = {};
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        for (int j = 0; j < 2; ++j) q[r][j] = rows[t].query[h*HD+r*32+(lane%16)*2+j];
    float hi = -INFINITY, sum = 0;
    for (int base = 0; base < n; base += 4) {
        const int a = base+group;
        const int p = cache.phys(a < n ? (ids ? ids[t*INDEX_K+a] : a) : 0);
        float dot[2] = {};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            __half k[2];
            __builtin_memcpy(k, &cache.key[p][r*32+(lane%16)*2], sizeof(k));
            for (int j = 0; j < 2; ++j) dot[j] = fmaf(q[r][j], __half2float(k[j]), dot[j]);
        }
        float z = dot[0]+dot[1];
        for (int step = 8; step; step /= 2) z += __shfl_xor(z, step, 16);
        z = a < n ? z * (1.f/16.f) : -INFINITY;
        float next = fmaxf(z, hi);
        for (int step : {32, 16}) next = fmaxf(next, __shfl_xor(next, step, 64));
        const float scale = base ? ref_vec_exp(hi-next) : 0.f;
        const float prob = a < n ? ref_vec_exp(z-next) : 0.f;
        float total = prob;
        for (int step : {32, 16}) total += __shfl_xor(total, step, 64);
        sum = fmaf(scale, sum, total);
        hi = next;
        for (float & x : out) x *= scale;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = __shfl(p, j*16, 64);
            const float w = __shfl(prob, j*16, 64);
            __half v[4];
            __builtin_memcpy(v, &cache.value[pos][4*lane], sizeof(v));
            for (int d = 0; d < 4; ++d) out[d] = fmaf(__half2float(v[d]), w, out[d]);
        }
    }
    for (int d = 0; d < 4; ++d) rows[t].heads[h*HD+4*lane+d] = out[d] * (1.f/sum);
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
    const dim3 grid(LOCAL_Q, m);
    if (mode != dsa_mode::r1) {
        if (sparse) {
            dsa_index<16,64,16><<<dim3((stride+63)/64, (m+15)/16), 256>>>(cache, b, start, m, k.dsa_scores);
            dsa_select<<<m, 256>>>(k.dsa_scores, k.dsa_ids, start, stride);
        }
        dsa_attention<<<grid, WAVE>>>(cache, b, sparse ? k.dsa_ids : nullptr, start);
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
