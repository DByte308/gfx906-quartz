// Single-token greedy TP2 decode. Included in namespace m5 after prefill.
#pragma once
#pragma clang fp contract(off)
#include "kernels/xchg.h"

constexpr int CYCLE_THREADS = 256, BARRIER_STRIDE = 2048;
#include "m5_decode_gemv.h"

// In a profiling build each workgroup timestamps arrival, and block
// zero records release. The interval ending at the *last* arrival is
// phase work. Only the remaining release latency is charged to the
// barrier. Raw timestamps are the fixed-frequency gfx906 realtime clock.
enum class phase { dense, gdp, mqa, route, up, down, exchange, head, embed, count };
#ifdef QZ_M5_CYCLE_PROFILE
struct cycle_profile {
    static constexpr int max_grid = 256;
    struct point {
        uint64_t arrive[max_grid], release;
        phase kind;
    } points[BARRIER_STRIDE];
    uint64_t begin, end;
};
__device__ cycle_profile cycle_times;

// Opt in at compile time, then choose one zero-based token position
// with QZ_M5_PROFILE_POS. No trace storage or reads in normal builds.
inline void report_cycle(int rank, int pos, int blocks, int n) {
    if (qz_env_int("QZ_M5_PROFILE_POS", -1) != pos) return;
    auto p = std::make_unique<cycle_profile>();
    ref_check(hipMemcpyFromSymbol(p.get(), HIP_SYMBOL(cycle_times), sizeof(*p)), "cycle profile");
    uint64_t prev = p->begin, barrier = 0, ticks[int(phase::count)] = {};
    for (int i = 0; i < n; ++i) {
        const auto & s = p->points[i];
        const auto last = *std::max_element(s.arrive, s.arrive+blocks);
        if (last < prev || last > s.release || unsigned(s.kind) >= unsigned(phase::count))
            throw std::runtime_error("invalid cycle timestamp");
        ticks[int(s.kind)] += last-prev;
        barrier += s.release-last;
        prev = s.release;
    }
    ticks[int(phase::head)] += p->end-prev;
    constexpr const char * names[] = {"dense","gdp","mqa","route","up","down","exchange","head","embed"};
    static_assert(sizeof(names)/sizeof(*names) == int(phase::count));
    constexpr double us = 1.0/25;  // MI50 s_memrealtime, 25 MHz
    fprintf(stderr, "m5 cycle rank=%d pos=%d us", rank, pos);
    for (int i = 0; i < int(phase::count); ++i) fprintf(stderr, " %s=%.2f", names[i], us*ticks[i]);
    fprintf(stderr, " barriers=%.2f total=%.2f\n", us*barrier, us*(p->end-p->begin));
}
#endif

// A block hoists the row pointers into LDS once, before the layer loop.
struct cycle_row {
    cycle_activations * b;
    exchange_row * x;
    float * scores, * index_scores, * logits;
    uint8_t * keep;
    int * selected, * stripes;
    router_ties * ties;
};

struct cycle_args {
    cycle_row row;
    const ref_layer * layers;
    q8_matrix embedding, head;
    const float * head_read, * head_norm;
    pair_inbox * mine, * peer;
    cycle_control * control;
    int rank, id, pos;
    unsigned ticket;
    float rms, ln, minimum, expert_scale;
    bool trace;
};

struct cycle_flags {
    static constexpr int NC = 2;
    int tp_card;
    unsigned * xflag_mine, * xflag_px[1];
    int * xerr;
};

struct cycle_grid {
    const cycle_args & a;
    const cycle_row & p;
    cycle_input & sm;
    int generation;
    unsigned ticket;
    int row = 0;
    bool draft = false;
    float * trace = nullptr;

    __device__ int tid() const { return blockIdx.x*blockDim.x+threadIdx.x; }
    __device__ int size() const { return gridDim.x*blockDim.x; }
    __device__ __forceinline__ void bar(phase kind = phase::dense) {
#ifdef QZ_M5_CYCLE_PROFILE
        auto & stamp = cycle_times.points[generation-a.pos*BARRIER_STRIDE];
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __syncthreads();
        if (!threadIdx.x) stamp.arrive[blockIdx.x] = __builtin_amdgcn_s_memrealtime();
#endif
        qz_grid_barrier(&a.control[row].barrier, ++generation);
#ifdef QZ_M5_CYCLE_PROFILE
        if (!tid()) {
            stamp.release = __builtin_amdgcn_s_memrealtime();
            stamp.kind = kind;
        }
#endif
    }

    // The last barrier before each send publishes all the local partials.
    // Only block 0 pushes. Each writer fences its own stores before lane
    // zero releases a ticket. The wait observes only our own ready word.
    // As in prefill, i+2 cannot be sent before the peer has consumed i
    // and sent i+1. Tickets span prefill, R1 checks and token boundaries.
    __device__ cycle_flags flags() const {
        const int slot = ticket & 1;
        // The next kernel may start on one card while the other is
        // still consuming the draft. Keep draft payloads and flags apart.
        auto & src = a.mine->slot[slot];
        auto & dst = a.peer->slot[slot];
        return {a.rank, draft ? &src.draft_ready : &src.ready,
                {draft ? &dst.draft_ready : &dst.ready}, a.control[row].result.error};
    }

    __device__ __forceinline__ void exchange(int n, const ref_hc * hc) {
        static_assert(order::cpu<order::cross_card, order::hc_write> && D%4 == 0 && LATENT%4 == 0);
        ++ticket;
        if (!blockIdx.x) {
            const int s = ticket&1;
            const auto f = flags();
            for (int j = 4*threadIdx.x; j < n; j += 4*blockDim.x)
                __builtin_memcpy(a.peer->slot[s].data+(draft ? D : 0)+j, p.x->part+j, sizeof(float4));
            __threadfence_system();
            __syncthreads();
            if (!threadIdx.x) {
                qz_xflag(f, ticket);
                qz_xwait(f, ticket);
            }
            __syncthreads();
            #pragma unroll 4
            for (int j = threadIdx.x; j < n; j += blockDim.x) {
                const float y = qz_xsum<1>(f, p.x->part[j], a.mine->slot[s].data+(draft ? D : 0), j);
                if (!hc) p.x->update[j] = y;
                else {
                    float old[HC];
                    for (int k = 0; k < HC; ++k) old[k] = p.b->streams[k*D+j];
                    for (int k = 0; k < HC; ++k) {
                        float v = 0;
                        for (int h = 0; h < HC; ++h) v = fmaf(hc->mix[k*HC+h], old[h], v);
                        p.b->streams[k*D+j] = v + hc->write[k]*y;
                    }
                }
            }
        }
        bar(phase::exchange);
    }

    // One wave owns one norm. Keep R1's ordered double sum of rounded
    // FP32 squares, including L2's epsilon and the final 1/sqrt(n).
    __device__ __forceinline__ void norm(const float * x, float * out, int n, float eps, const float * w) const {
        static_assert(order::cpu<order::rms_sum>);
        const int lane = threadIdx.x%WAVE;
        double sum = 0;
        for (int j = lane; j < n; j += WAVE) {
            const float sq = x[j]*x[j];
            #pragma unroll
            for (int i = 0; i < WAVE; ++i) sum += __shfl(sq, i, WAVE);
        }
        const float scale = 1.f/sqrtf(float(sum/n) + (w ? eps : eps/n));
        for (int j = lane; j < n; j += WAVE)
            out[j] = (x[j]*scale) * (w ? w[j] : 1.f/sqrtf(float(n)));
    }

    __device__ __forceinline__ float rms(double sum, int n) const {
        static_assert(CYCLE_THREADS == order::decode_rms_threads && CYCLE_THREADS == 4*WAVE);
        __shared__ double part[4];
        for (int d = WAVE/2; d; d /= 2) sum += __shfl_xor(sum,d,WAVE);
        if (!(threadIdx.x%WAVE)) part[threadIdx.x/WAVE] = sum;
        __syncthreads();
        const double ss = (part[0]+part[2])+(part[1]+part[3]);
        return 1.f/sqrtf(float(ss/n)+a.rms);
    }

    __device__ __forceinline__ void read(const float * w, const float * gain, float * dst, phase kind = phase::dense) {
        static_assert(order::cpu<order::hc_read>);
        if (!blockIdx.x) {
            float v[D/CYCLE_THREADS];
            double sum = 0;
            #pragma unroll
            for (int i = 0; i < D/CYCLE_THREADS; ++i) {
                const int j = i*CYCLE_THREADS+threadIdx.x;
                v[i] = 0;
                for (int k = 0; k < HC; ++k) v[i] = fmaf(w[k], p.b->streams[k*D+j], v[i]);
                sum += v[i]*v[i];
            }
            const float inv = rms(sum, D);
            #pragma unroll
            for (int i = 0; i < D/CYCLE_THREADS; ++i) {
                const int j = i*CYCLE_THREADS+threadIdx.x;
                dst[j] = (v[i]*inv)*gain[j];
            }
        }
        bar(kind);
    }

    // Quantize each 32-byte group from the unrounded maximum. The scale
    // alone goes through binary16. Optional activation precedes the max.
    __device__ __forceinline__ void pack(const float * x, int n, bool activate = false, int count = 1, phase kind = phase::dense) {
        for (int i = tid(); i < n*count; i += size()) {
            const int j = i%n;
            auto & dst = count == 1 ? p.b->input : p.b->exp_input[i/n];
            float v = x[i];
            if (activate) {
                const float y = 16.f*ref_relu_tanh(v/16.f);
                v = y*y;
            }
            const float hi = qz_amax32(fabsf(v));
            if (!(j%32)) dst.scales[j/32] = __half2float(__float2half_rn(hi/127.f));
            dst.values[j] = int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
        }
        bar(kind);
    }

    template<int K>
    __device__ __forceinline__ void project(q8_matrix w, float * out) {
        cycle_stage<K>(sm, p.b->input);
        cycle_project<K>(sm, w, out);
    }

    __device__ __forceinline__ void f32(const float * w, const float * x, float * out, int rows, float scale) const {
        static_assert(order::cpu<order::router_dot, order::index_proj>);
        const int lane = tid()%32;
        for (int row = tid()/32; row < rows; row += size()/32) {
            float v = 0;
            #pragma unroll 8
            for (int i = lane; i < D; i += 32) v = fmaf(w[row*D+i], x[i], v);
            v = ref_f32_dot_sum(v);
            if (!lane) out[row] = v*scale;
        }
    }

    __device__ __forceinline__ void gdp(const ref_layer & l) {
        static_assert(order::cpu<order::conv, order::state_dot>);
        auto & b = *p.b;
        cycle_stage<D>(sm, b.input);
        cycle_project<D>(sm, l.q, b.qkv);
        cycle_project<D>(sm, l.k, b.qkv+Q);
        cycle_project<D>(sm, l.v, b.qkv+QK);
        cycle_project<D>(sm, l.alpha, b.alpha);
        cycle_project<D>(sm, l.beta, b.beta);
        cycle_project<D>(sm, l.gate, b.gate);
        bar(phase::gdp);
        for (int j = tid(); j < CHANNELS; j += size()) {
            float sum = 0;
            for (int k = 0; k < CONV-1; ++k) sum += l.history[k*CHANNELS+j]*l.conv[j*CONV+k];
            sum += b.qkv[j]*l.conv[j*CONV+CONV-1];
            b.mixed[j] = sum/(1.f+ref_vec_exp(-sum));
            for (int k = 0; k < CONV-2; ++k) l.history[k*CHANNELS+j] = l.history[(k+1)*CHANNELS+j];
            l.history[(CONV-2)*CHANNELS+j] = b.qkv[j];
        }
        if (tid() < R*HEADS) b.beta[tid()] = 1.f/(1.f+ref_scalar_exp(-b.beta[tid()]));
        if (tid() < HEADS) {
            const int h = tid();
            const float t = b.alpha[h]+l.dt[h];
            float g = (t > 20.f ? t : ref_log1p(ref_scalar_exp(t)))*l.a[h];
            if (a.minimum < 0) g = fmaxf(a.minimum, fminf(g, 0.f));
            b.alpha[h] = ref_scalar_exp(g);
        }
        bar(phase::gdp);
        for (int i = tid()/WAVE; i < (R+1)*HEADS; i += size()/WAVE)
            norm(b.mixed+i*STATE, b.mixed+i*STATE, STATE, 1e-6f, nullptr);
        bar(phase::gdp);

        // One 32-lane group owns a column through all three updates.
        // Four live values per lane, same stride-32 FMA tree as R1.
        static_assert(STATE == 128);
        const int lane = tid()%32;
        for (int v = tid()/32; v < VO; v += size()/32) {
            const int h = v/V;
            float * col = l.state + h*STATE*V+v%V;
            float z[4];
            for (int j = 0; j < 4; ++j) z[j] = col[(lane+32*j)*V]*b.alpha[h];
            for (int u = 0; u <= R; ++u) {
                const float * vec = b.mixed+(u == R ? 0 : u+1)*Q+h*STATE;
                float dot = 0;
                for (int j = 0; j < 4; ++j) dot = fmaf(z[j], vec[lane+32*j], dot);
                dot = ref_f32_dot_sum(dot);
                if (u == R) {
                    if (!lane) {
                        const float gate = b.gate[v]/(1.f+ref_vec_exp(-b.gate[v]));
                        b.output[v] = (dot*(1.f/sqrtf(float(STATE))))*gate;
                    }
                } else {
                    const float delta = (b.mixed[QK+u*VO+v]-dot)*b.beta[u*HEADS+h];
                    for (int j = 0; j < 4; ++j) z[j] = fmaf(vec[lane+32*j], delta, z[j]);
                }
            }
            for (int j = 0; j < 4; ++j) col[(lane+32*j)*V] = z[j];
        }
        bar(phase::gdp);
        for (int h = tid()/WAVE; h < HEADS; h += size()/WAVE)
            norm(b.output+h*V, b.output+h*V, V, a.rms, l.norm+h*V);
        bar(phase::gdp);
        pack(b.output, VO, false, 1, phase::gdp);
    }

    // Reuse this block-local tile for layer norm and softmax at
    // disjoint phases of the MQA layer.
    __device__ __forceinline__ float * scratch() const {
        static_assert(D >= INDEX_K);
        __shared__ float tile[D];
        return tile;
    }

    // One workgroup stages the input. A single lane adds the mean in
    // element order and the variance in groups of eight, as in R1.
    __device__ __forceinline__ void layer_norm(const float * x, float * y, int n,
                                               const float * weight, const float * bias) const {
        static_assert(order::cpu<order::layer_norm>);
        const int j = threadIdx.x;
        float * tile = scratch();
        __shared__ float mean, scale;
        for (int i = j; i < n; i += CYCLE_THREADS) tile[i] = x[i];
        __syncthreads();
        if (!j) {
            double sum = 0;
            #pragma unroll 8
            for (int i = 0; i < n; ++i) sum += tile[i];
            mean = float(sum)/n;
        }
        __syncthreads();
        for (int i = j; i < n; i += CYCLE_THREADS) {
            const float v = x[i]-mean;
            float sq = v*v;
            for (int d = 4; d; d /= 2) sq += __shfl_xor(sq,d,8);
            if (!(i%8)) tile[i/8] = sq;
        }
        __syncthreads();
        if (!j) {
            double ss = 0;
            #pragma unroll 8
            for (int i = 0; i < n/8; ++i) ss += tile[i];
            scale = 1.f/sqrtf(float(ss/n)+a.ln);
        }
        __syncthreads();
        for (int i = j; i < n; i += CYCLE_THREADS)
            y[i] = ((x[i]-mean)*scale)*weight[i]+bias[i];
    }

    // One workgroup refines the cutoff in four MSB-first passes. Emit
    // ties in increasing position order. The time mask preserves the
    // original dot lanes when a key outside the selected set is skipped.
    __device__ __forceinline__ void select(int n) const {
        const int j = threadIdx.x;
        unsigned rank;
        const unsigned cutoff = dsa_cutoff(p.index_scores, n, rank);
        __shared__ int hits[4], chosen[4];
        int ties = int(rank), count = 0;
        const int lane = j%WAVE, wave = j/WAVE;
        for (int base = 0; base < n; base += blockDim.x) {
            const int t = base+j;
            const unsigned key = t < n ? ref_index_key(p.index_scores[t]) : 0;
            const auto equal = __ballot(t < n && key == cutoff);
            if (!lane) hits[wave] = __popcll(equal);
            __syncthreads();
            int prior = __popcll(equal & ((1ull<<lane)-1));
            for (int w = 0; w < wave; ++w) prior += hits[w];
            const bool live = t < n && (key > cutoff || (key == cutoff && prior < ties));
            const auto bits = __ballot(live);
            if (!lane) chosen[wave] = __popcll(bits);
            __syncthreads();
            int pos = count+__popcll(bits & ((1ull<<lane)-1));
            for (int w = 0; w < 4; ++w) {
                if (w < wave) pos += chosen[w];
                ties -= hits[w];
                count += chosen[w];
            }
            if (live) p.selected[pos] = t;
            if (t < n) p.keep[t] = live;
            __syncthreads();
        }
    }

    __device__ __forceinline__ void index(const ref_layer & l, int n) {
        static_assert(order::cpu<order::index_dot, order::index_sum>);
        auto & b = *p.b;
        pack(b.read, D, false, 1, phase::mqa);
        project<D>(l.index_q, b.index_query);
        f32(l.index_proj, b.xn, b.index_weight, IDX_HEADS, 1.f/sqrtf(float(IDX_DIM*IDX_HEADS)));
        bar(phase::mqa);
        const int lane = tid()%32;
        for (int t = tid()/32; t < n; t += size()/32) {
            float score = 0;
            #pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                float dot = 0;
                for (int j = lane; j < IDX_DIM; j += 32)
                    dot = fmaf(b.index_query[h*IDX_DIM+j], __half2float(l.cache.index[l.cache.phys(t)][j]), dot);
                score += fmaxf(ref_f32_dot_sum(dot), 0.f)*b.index_weight[h];
            }
            if (!lane) p.index_scores[t] = score+0.f;
        }
        bar(phase::mqa);
        if (!blockIdx.x) select(n);
        bar(phase::mqa);
    }

    // The prefill ID tile is idle. Give each of the 32 original
    // reduction lanes its own list, ordered by time. One wave builds
    // each list in parallel with the score dots. No masked V fetches.
    __device__ __forceinline__ void stripes() const {
        const int col = tid()/WAVE, lane = tid()%WAVE;
        if (col >= 32) return;
        int n = 0;
        for (int start = 0; start < INDEX_K; start += WAVE) {
            const int t = p.selected[start+lane];
            const auto bits = __ballot(t%32 == col);
            const int i = n+__popcll(bits & ((1ull<<lane)-1));
            if (t%32 == col) p.stripes[(1+i)*32+col] = t;
            n += __popcll(bits);
        }
        if (!lane) p.stripes[col] = n;
    }

    // One block per head. Only the first retained key of each original
    // eight-key group writes its sum. All missing terms are +0, exactly
    // as in R1. Add these totals in chronological order in double.
    __device__ __forceinline__ void softmax(int n, int count, bool sparse) const {
        __shared__ float maxima[4], inv;
        float * totals = scratch();
        const int j = threadIdx.x;
        float * row = p.scores+blockIdx.x*n;
        float hi = -INFINITY;
        for (int i = j; i < count; i += CYCLE_THREADS)
            hi = fmaxf(hi, row[sparse ? p.selected[i] : i]);
        for (int d = WAVE/2; d; d /= 2) hi = fmaxf(hi, __shfl_xor(hi,d,WAVE));
        if (!(j%WAVE)) maxima[j/WAVE] = hi;
        __syncthreads();
        hi = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
        for (int i = j; i < count; i += CYCLE_THREADS) {
            const int t = sparse ? p.selected[i] : i;
            row[t] = ref_vec_exp(row[t]-hi);
        }
        __syncthreads();
        const int groups = sparse ? count : (count+7)/8;
        for (int i = j; i < groups; i += CYCLE_THREADS) {
            const int base = sparse ? p.selected[i]&~7 : i*8;
            float total = 0;
            if (!sparse || !i || p.selected[i-1] < base) {
                float v[8];
                for (int k = 0; k < 8; ++k) {
                    const int t = base+k;
                    v[k] = t < n && (!sparse || p.keep[t]) ? row[t] : 0.f;
                }
                total = ((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7]));
            }
            totals[i] = total;
        }
        __syncthreads();
        if (!j) {
            double sum = 0;
            #pragma unroll 8
            for (int i = 0; i < groups; ++i) sum += totals[i];
            inv = float(1.0/sum);
        }
        __syncthreads();
        for (int i = j; i < count; i += CYCLE_THREADS)
            row[sparse ? p.selected[i] : i] *= inv;
    }

    __device__ __forceinline__ void mqa(const ref_layer & l) {
        static_assert(order::cpu<order::attention_dot, order::softmax_sum, order::attention_value>);
        auto & b = *p.b;
        const int n = a.pos+row+1, lane = tid()%32;
        const bool sparse = n > INDEX_K;
        cycle_stage<D>(sm, b.input);
        cycle_project<D>(sm, l.q, b.query);
        cycle_project<D>(sm, l.k, b.key);
        cycle_project<D>(sm, l.v, b.value);
        cycle_project<D>(sm, l.index_k, b.index_key);
        bar(phase::mqa);
        if (!blockIdx.x) layer_norm(b.index_key, b.index_key, IDX_DIM, l.k_norm, l.k_bias);
        if (sparse && blockIdx.x == 1) layer_norm(b.xn, b.read, D, l.q_norm, l.q_bias);
        bar(phase::mqa);
        for (int j = tid(); j < HD; j += size()) {
            l.cache.key[l.cache.phys(n-1)][j] = __float2half_rn(b.key[j]);
            l.cache.value[l.cache.phys(n-1)][j] = __float2half_rn(b.value[j]);
            if (j < IDX_DIM) l.cache.index[l.cache.phys(n-1)][j] = __float2half_rn(b.index_key[j]);
        }
        bar(phase::mqa);
        if (sparse) index(l, n);

        const int count = min(n, INDEX_K);
        if (sparse) stripes();
        for (int i = tid()/32; i < LOCAL_Q*count; i += size()/32) {
            const int t = sparse ? p.selected[i%INDEX_K] : i%count, h = i/count;
            float dot = 0;
            for (int j = lane; j < HD; j += 32)
                dot = fmaf(__half2float(l.cache.key[l.cache.phys(t)][j]), b.query[h*HD+j], dot);
            dot = ref_half_dot_sum(dot);
            if (!lane) p.scores[h*n+t] = dot*(1.f/16.f);
        }
        bar(phase::mqa);
        if (blockIdx.x < LOCAL_Q) softmax(n,count,sparse);
        bar(phase::mqa);
        const int len = sparse ? p.stripes[lane] : (n+31-lane)/32;
        // Reuse each probability for adjacent V columns. Each column
        // retains its own FP32 chain, including the original time stride.
        constexpr int cols = 4;
        for (int i = cols*(tid()/32); i < LOCAL_Q*HD; i += cols*(size()/32)) {
            const int h = i/HD;
            float dot[cols] = {};
            #pragma unroll 4
            for (int k = 0; k < len; ++k) {
                const int t = sparse ? p.stripes[(1+k)*32+lane] : 32*k+lane;
                const float weight = p.scores[h*n+t];
                for (int j = 0; j < cols; ++j)
                    dot[j] = fmaf(__half2float(l.cache.value[l.cache.phys(t)][i%HD+j]), weight, dot[j]);
            }
            for (int j = 0; j < cols; ++j) {
                const float value = ref_half_dot_sum(dot[j]);
                if (!lane) b.heads[i+j] = value;
            }
        }
        bar(phase::mqa);
        pack(b.heads, LOCAL_Q*HD, false, 1, phase::mqa);
    }

    // Select one expert at a time. Only the comparison includes the
    // correction bias, and a tie always takes the lower expert ID.
    __device__ __forceinline__ void route(const ref_layer & l, int layer) const {
        static_assert(order::cpu<order::router_sum>);
        const int lane = threadIdx.x;
        auto & b = *p.b;
        float scores[NE/WAVE];
        for (int j = 0; j < NE/WAVE; ++j) {
            const int e = j*WAVE+lane;
            scores[j] = b.prob[e]+l.bias[e];
        }
        double sum = 0;
        float previous = INFINITY;
        for (int r = 0; r <= USED; ++r) {
            ref_choice best{-INFINITY, NE};
            for (int j = 0; j < NE/WAVE; ++j) best = better(best, {scores[j], j*WAVE+lane});
            for (int d = WAVE/2; d; d /= 2)
                best = better(best, {__shfl_xor(best.score,d), __shfl_xor(best.id,d)});
            if (!lane && r && best.score == previous)
                ++(r == USED ? p.ties[layer].cutoff : p.ties[layer].inside);
            if (r == USED) break;
            previous = best.score;
            sum += b.prob[best.id];
            if (!lane) b.ids[r] = best.id;
            for (int j = 0; j < NE/WAVE; ++j)
                if (best.id == j*WAVE+lane) scores[j] = -INFINITY;
        }
        if (!lane) for (int r = 0; r < USED; ++r) {
            const float weight = b.prob[b.ids[r]]/fmaxf(float(sum), 0x1p-14f);
            b.scaled_weight[r] = weight*a.expert_scale;
        }
    }

    __device__ __forceinline__ void routed(const ref_layer & l, int layer) {
        static_assert(order::cpu<order::expert_sum>);
        auto & b = *p.b;
        f32(l.router, b.routed, b.prob, NE, 1.f);
        pack(b.routed, D, false, 1, phase::route);
        for (int i = tid(); i < NE; i += size()) b.prob[i] = 1.f/(1.f+ref_scalar_exp(-b.prob[i]));
        project<D>(l.latent_down, b.latent);
        bar(phase::route);
        if (tid() < WAVE) route(l, layer);
        pack(b.latent, LATENT, false, 1, phase::route);
        cycle_expert<false,4>(l.exp_up,b);
        bar(phase::up);
        pack(b.exp_up, LOCAL_EXP, true, USED, phase::route);
        cycle_expert<true,4>(l.exp_down,b);
        bar(phase::down);
        for (int j = tid(); j < LATENT; j += size()) {
            float sum = 0;
            for (int r = 0; r < USED; ++r) sum = fmaf(b.exp_down[r*LATENT+j], b.scaled_weight[r], sum);
            p.x->part[j] = sum;
        }
        bar(phase::route);
        exchange(LATENT, nullptr);
        if (!blockIdx.x) {
            double sum = 0;
            for (int i = threadIdx.x; i < LATENT; i += CYCLE_THREADS)
                sum += p.x->update[i]*p.x->update[i];
            const float inv = rms(sum, LATENT);
            for (int i = threadIdx.x; i < LATENT; i += CYCLE_THREADS)
                b.latent[i] = (p.x->update[i]*inv)*l.routed_norm[i];
        }
        bar(phase::route);
        pack(b.latent+a.rank*(LATENT/2), LATENT/2, false, 1, phase::route);
        project<LATENT/2>(l.latent_up, b.latent_part);
        bar(phase::route);
    }

    __device__ __forceinline__ void block(int i) {
        const auto & l = a.layers[i];
        auto & b = *p.b;
        if (l.shortcut) read(l.shortcut, l.pre_exp_norm, b.routed, phase::route);
        read(l.attn.read, l.attn.norm, b.xn);
        pack(b.xn, D);
        if (l.state) gdp(l);
        else mqa(l);
        if (l.state) project<VO>(l.out, p.x->part);
        else project<LOCAL_Q*HD>(l.out, p.x->part);
        bar();
        exchange(D, &l.attn);

        if (l.ffn.read) {
            if (l.shortcut) routed(l, i);
            read(l.ffn.read, l.ffn.norm, b.xn);
            pack(b.xn, D);
            project<D>(l.up, b.ff);
            bar();
            pack(b.ff, l.up.rows, true);
            if (l.shortcut) project<LOCAL_EXP>(l.down, p.x->part);
            else project<LOCAL_FF>(l.down, p.x->part);
            bar();
            if (l.shortcut) {
                static_assert(order::cpu<order::shared_latent>);
                for (int j = tid(); j < D; j += size()) p.x->part[j] += b.latent_part[j];
                bar();
            }
            exchange(D, &l.ffn);
        }
        // The arena reserves NL+1 cycle rows. The next HC read has
        // a barrier before any stream can change, even at the head.
        if (a.trace) {
            float * dst = trace ? trace+(row*NL+i)*HC*D : p.b[i+1].streams;
            for (int j = tid(); j < HC*D; j += size()) dst[j] = b.streams[j];
        }
    }

    __device__ __forceinline__ void embed(int id) {
        for (int j = tid(); j < D; j += size()) {
            const int at = id*D+j;
            const float v = __half2float(a.embedding.scales[at/32])*float(a.embedding.values[at]);
            for (int s = 0; s < HC; ++s) p.b->streams[s*D+j] = v;
        }
        bar(phase::embed);
    }

    __device__ __forceinline__ void head() {
        if (!draft) read(a.head_read, a.head_norm, p.b->xn, phase::head);
        pack(p.b->xn, D, false, 1, phase::head);
        // The ID tile is free. Retain one local winner per wave while
        // writing the full logit vector, then merge the wave winners.
        cycle_stage<D>(sm, p.b->input);
        cycle_project<D>(sm, a.head, p.logits, p.selected);
        bar(phase::head);
        ++ticket;
        if (tid() < WAVE) {
            ref_choice best{-INFINITY, VOCAB};
            for (int w = tid(); w < size()/WAVE; w += WAVE) {
                const int i = p.selected[w];
                if (i < LOCAL_VOCAB) best = better(best, {p.logits[i], a.rank*LOCAL_VOCAB+i});
            }
            for (int d = WAVE/2; d; d /= 2)
                best = better(best, {__shfl_xor(best.score,d), __shfl_xor(best.id,d)});
            if (!tid()) {
                auto & result = a.control[row].result;
                const auto f = flags();
                if (draft) a.peer->draft_head = best;
                else a.peer->head = best;
                qz_xflag(f, ticket);
                qz_xwait(f, ticket);
                const auto other = draft ? a.mine->draft_head : a.mine->head;
                result.winner = a.rank ? better(other, best) : better(best, other);
                result.barriers = generation-a.pos*BARRIER_STRIDE;
                result.ticket = ticket;
            }
        }
    }
};

__global__ void __launch_bounds__(CYCLE_THREADS, 2) m5_cycle(cycle_args a) {
#ifdef QZ_M5_CYCLE_PROFILE
    if (!threadIdx.x && !blockIdx.x) cycle_times.begin = __builtin_amdgcn_s_memrealtime();
#endif
    __shared__ cycle_row row;
    if (!threadIdx.x) row = a.row;
    __syncthreads();
    // Valid positions are below 2^20. Reserving 2^11 generations per
    // token avoids a memset launch between successive resident grids.
    __shared__ cycle_input sm;
    cycle_grid g{a, row, sm, a.pos*BARRIER_STRIDE, a.ticket};
    g.embed(a.id);
    for (int i = 0; i < NL; ++i) g.block(i);
    g.head();
#ifdef QZ_M5_CYCLE_PROFILE
    if (!g.tid()) cycle_times.end = __builtin_amdgcn_s_memrealtime();
#endif
}

inline cycle_args cycle_arguments(ref_engine & e, int c, int id, int pos, bool trace) {
    auto & k = e.card[c];
    return {{k.cycle_rows, k.exchange, k.scores, k.index_scores, k.logits, k.keep, k.index_ids, k.stripes, k.ties},
            k.device_layers, k.embedding, k.head, k.head_read, k.head_norm,
            e.link.inbox[c], e.link.inbox[c^1], k.control, c, id, pos, e.link.ticket,
            e.hp.rms_eps, e.hp.ln_eps, e.hp.ssm_decay_min, e.hp.expert_scale, trace};
}

// No work is enqueued on either card until both grids have been sized.
// Never exceed the occupancy bound of the compiled kernel.
inline int launch_cycle(ref_engine & e, int id, int pos, bool trace) {
    if (pos < 0 || pos >= e.capacity || pos >= (1<<20))
        throw std::runtime_error("decode context exceeded");
    for (auto & k : e.card) if (!k.cycle_blocks) {
        k.on();
        int active, cu;
        ref_check(hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, k.dev), "cycle CU count");
        ref_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, m5_cycle, CYCLE_THREADS, 0), "cycle residency");
        if (active < 1 || cu < 1) throw std::runtime_error("no resident Mistral5 decode grid");
        // One winning ID per wave in the idle indexer buffer.
        k.cycle_blocks = std::min(cu*std::min(active,2), INDEX_K/(CYCLE_THREADS/WAVE));
#ifdef QZ_M5_CYCLE_PROFILE
        if (k.cycle_blocks > cycle_profile::max_grid) throw std::runtime_error("cycle profiling grid too large");
#endif
    }
    for (int c = 0; c < 2; ++c) {
        auto & k = e.card[c];
        k.on();
        cycle_args args = cycle_arguments(e,c,id,pos,trace);
        m5_cycle<<<k.cycle_blocks,CYCLE_THREADS>>>(args);
        ref_check(hipGetLastError(), "m5_cycle");
        ++k.cycle_launches;
    }
    cycle_result out[2];
    for (int c = 0; c < 2; ++c) {
        auto & k = e.card[c];
        k.on();
        ref_check(hipMemcpy(out+c, &k.control->result, sizeof(cycle_result), hipMemcpyDeviceToHost), "cycle result");
        if (out[c].error[1]) throw std::runtime_error("cycle exchange timeout on rank " + std::to_string(c) +
            " at ticket " + std::to_string(unsigned(out[c].error[3])));
        if (out[c].barriers >= BARRIER_STRIDE || out[c].ticket != e.link.ticket+101u)
            throw std::runtime_error("unexpected cycle barrier or exchange count");
#ifdef QZ_M5_CYCLE_PROFILE
        report_cycle(c, pos, k.cycle_blocks, out[c].barriers);
#endif
    }
    if (memcmp(&out[0].winner, &out[1].winner, sizeof(ref_choice)) || unsigned(out[0].winner.id) >= VOCAB)
        throw std::runtime_error("unequal or invalid cycle winner");
    e.link.ticket = out[0].ticket;
    return out[0].winner.id;
}

// Opt-in in-process oracle. R1 uses a different activation row. Restore
// recurrent inputs and tie counters and poison the newly written KV row
// and logits, so missing stores cannot inherit R1's answer. Only the
// cycle's state survives into the next token.
struct cycle_check {
    using bytes = std::vector<unsigned char>;
    struct snapshot {
        bytes state, history, ties, logits;
        struct kv { bytes key, value, index; } cache[NL];
    } saved[2];
    std::vector<float> trace;
    int pos;

    static bytes read(const void * device, size_t n) {
        bytes data(n);
        ref_check(hipMemcpy(data.data(), device, n, hipMemcpyDeviceToHost), "MSCHK read");
        return data;
    }
    static void restore(void * device, const bytes & data) {
        ref_check(hipMemcpy(device, data.data(), data.size(), hipMemcpyHostToDevice), "MSCHK restore");
    }
    template<class T> bytes cache(const engine_card & k, T * rows) const {
        bytes data((pos+1)*sizeof(T));
        k.runs(pos+1, [&](int t, int p, int n) {
            ref_check(hipMemcpy(data.data()+t*sizeof(T), rows+p, n*sizeof(T), hipMemcpyDeviceToHost), "MSCHK KV");
        });
        const int dst = k.table[pos/PAGE]*PAGE + pos%PAGE;
        ref_check(hipMemset(rows+dst, 0xff, sizeof(T)), "MSCHK invalidate new KV row");
        return data;
    }
    void compare(int i, int c, const char * name, const void * device, const void * ref, size_t n) const {
        const auto data = read(device, n);
        auto * expected = static_cast<const unsigned char *>(ref);
        auto diff = std::mismatch(data.begin(), data.end(), expected);
        if (diff.first != data.end()) {
            const auto offset = diff.first-data.begin();
            throw std::runtime_error("MSCHK pos " + std::to_string(pos) + " block " + std::to_string(i) +
                " rank " + std::to_string(c) + " " + name + " byte " + std::to_string(offset) +
                " R1=" + std::to_string(*diff.second) + " cycle=" + std::to_string(*diff.first));
        }
    }

    int run(ref_engine & e, int id, int position, int row) {
        pos = position;
        trace.resize(2*NL*HC*D);
        for (int c = 0; c < 2; ++c) {
            auto & k = e.card[c];
            auto & s = saved[c];
            k.on();
            s.state = read(k.state, GDP_LAYERS*sizeof(*k.state));
            s.history = read(k.history, GDP_LAYERS*sizeof(*k.history));
            s.ties = read(k.ties, NL*sizeof(*k.ties));
        }
        const int expected = e.token(id, pos, row, 1, trace.data());
        for (int c = 0; c < 2; ++c) {
            auto & k = e.card[c];
            auto & s = saved[c];
            k.on();
            auto rewind = [&](void * ptr, bytes & input) {
                auto output = read(ptr, input.size());
                restore(ptr, input);
                input.swap(output);
            };
            rewind(k.state, s.state);
            rewind(k.history, s.history);
            rewind(k.ties, s.ties);
            for (int i = 0; i < NL; ++i) {
                const auto & kv = k.layers[i].cache;
                if (kv.key) s.cache[i] = {cache(k, kv.key), cache(k, kv.value), cache(k, kv.index)};
            }
            s.logits = read(k.logits, LOCAL_VOCAB*sizeof(float));
            ref_check(hipMemset(k.logits, 0xff, s.logits.size()), "MSCHK invalidate logits");
        }
        const int next = launch_cycle(e, id, pos, true);
        int gdp_slot[2] = {};
        for (int i = 0; i <= NL; ++i) for (int c = 0; c < 2; ++c) {
            auto & k = e.card[c];
            const auto & s = saved[c];
            k.on();
            auto check = [&](const char * name, const void * ptr, const bytes & ref) {
                compare(i, c, name, ptr, ref.data(), ref.size());
            };
            if (i == NL) {
                check("logits", k.logits, s.logits);
                continue;
            }
            const auto & l = k.layers[i];
            compare(i, c, "streams", k.cycle_rows[i+1].streams, trace.data()+(i*2+c)*HC*D, HC*D*sizeof(float));
            if (l.state) {
                const int slot = gdp_slot[c]++;
                compare(i, c, "state", l.state, s.state.data()+slot*sizeof(*k.state), sizeof(*k.state));
                compare(i, c, "history", l.history, s.history.data()+slot*sizeof(*k.history), sizeof(*k.history));
            } else {
                k.runs(pos+1, [&](int t, int p, int n) {
                    auto part = [&](const char * name, auto rows, const bytes & data) {
                        compare(i, c, name, rows+p, data.data()+t*sizeof(*rows), n*sizeof(*rows));
                    };
                    part("keys", l.cache.key, s.cache[i].key);
                    part("values", l.cache.value, s.cache[i].value);
                    part("index keys", l.cache.index, s.cache[i].index);
                });
            }
            compare(i, c, "ties", k.ties+i, s.ties.data()+i*sizeof(router_ties), sizeof(router_ties));
        }
        if (next != expected) throw std::runtime_error("MSCHK greedy ID mismatch at pos " + std::to_string(pos));
        return next;
    }
};

inline int decode_token(ref_engine & e, int id, int pos, int row) {
    if (qz_env_on("QZ_M5_MSCHK") || !e.tap_dir.empty())
        return cycle_check{}.run(e, id, pos, row);
    return launch_cycle(e, id, pos, false);
}
