// Greedy decode and multi-row verification. Included in namespace m5 after prefill.
#pragma once
#pragma clang fp contract(off)

constexpr int CYCLE_THREADS = 256, BARRIER_STRIDE = 2048;
#include "m5_decode_gemv.h"

// In a profiling build each workgroup timestamps arrival, and block
// zero records release. The interval ending at the *last* arrival is
// phase work. Only the remaining release latency is charged to the
// barrier. Raw timestamps are the fixed-frequency gfx906 realtime clock.
enum class phase { dense, gdp, mqa, route, up, down, exchange, head, embed, norm, eh, restore, count };
#ifdef QZ_M5_CYCLE_PROFILE
struct cycle_profile {
    static constexpr int max_grid = 256;
    struct point {
        uint64_t arrive[max_grid], release;
        phase kind;
    } points[BARRIER_STRIDE];
    uint64_t begin, end;
};
__device__ cycle_profile cycle_times, draft_times;

// Opt in at compile time, then choose a zero-based token position range
// with QZ_M5_PROFILE_POS [.. QZ_M5_PROFILE_END]. Set QZ_M5_PROFILE_DETAIL=1
// for per-barrier work, spread, release latency, and phase.
// No trace storage or reads in normal builds.
inline void report_cycle(int rank, int pos, int blocks, int n, const char * kind = "cycle") {
    const int lo = qz_env_int("QZ_M5_PROFILE_POS", -1);
    if (lo < 0) return;
    const int hi = qz_env_int("QZ_M5_PROFILE_END", lo);
    if (pos < lo || pos > hi) return;
    const bool draft = !strcmp(kind, "draft");
    const bool detail = qz_env_on("QZ_M5_PROFILE_DETAIL");
    auto p = std::make_unique<cycle_profile>();
    if (draft) ref_check(hipMemcpyFromSymbol(p.get(), HIP_SYMBOL(draft_times), sizeof(*p)), "draft profile");
    else ref_check(hipMemcpyFromSymbol(p.get(), HIP_SYMBOL(cycle_times), sizeof(*p)), "cycle profile");
    constexpr const char * names[] = {"dense","gdp","mqa","route","up","down","exchange","head","embed","norm","eh","restore"};
    static_assert(sizeof(names)/sizeof(*names) == int(phase::count));
    constexpr double us = 1.0/25;  // MI50 s_memrealtime, 25 MHz
    uint64_t prev = p->begin, barrier = 0, ticks[int(phase::count)] = {};
    for (int i = 0; i < n; ++i) {
        const auto & s = p->points[i];
        const auto mm = std::minmax_element(s.arrive, s.arrive+blocks);
        const auto first = *mm.first, last = *mm.second;
        if (last < prev || last > s.release || unsigned(s.kind) >= unsigned(phase::count))
            throw std::runtime_error("invalid cycle timestamp");
        ticks[int(s.kind)] += last-prev;
        barrier += s.release-last;
        if (detail)
            fprintf(stderr, "m5 %s detail rank=%d pos=%d bar=%d phase=%s work=%.2f spread=%.2f release=%.2f\n",
                    kind, rank, pos, i, names[int(s.kind)], us*(last-prev), us*(last-first), us*(s.release-last));
        prev = s.release;
    }
    ticks[int(phase::head)] += p->end-prev;
    if (detail)
        fprintf(stderr, "m5 %s detail rank=%d pos=%d bar=%d phase=head work=%.2f spread=0.00 release=0.00\n",
                kind, rank, pos, n, us*(p->end-prev));
    fprintf(stderr, "m5 %s rank=%d pos=%d us", kind, rank, pos);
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

struct cycle_links {
    struct hop { pair_inbox * mine, * peer; } path[QZ_NC/2];

    cycle_links(const pair_exchange & link, int c) {
        for (int h = 1; h < QZ_NC; h *= 2) path[h-1] = {link.mine(c,h), link.peer(c,h)};
    }
};

struct cycle_args {
    cycle_row row;
    const ref_layer * layers;
    q8_matrix embedding, head;
    const float * head_read, * head_norm;
    cycle_links links;
    cycle_control * control;
    int rank, id, pos;
    unsigned ticket;
    float rms, ln, minimum, expert_scale;
    bool trace, sampled;
};

struct cycle_flags {
    static constexpr int NC = QZ_NC;
    int tp_card;
    unsigned * xflag_mine, * xflag_px[NC-1];
    int * xerr;
};

// Live GDP planes always finish at row zero. A speculative row
// writes directly to the candidate plane, without copying the old
// state out and back. Only page-backed KV needs an undo operation.
struct verify_storage {
    float * state, * history, * rollback, * hidden, * trace;
    verify_suffix * suffix;
    static constexpr int ns = GDP_LAYERS*NS, nh = GDP_LAYERS*NH;
};

template<int T = 1>
struct cycle_grid {
    static_assert(T == 1 || T == 2);
    const cycle_args & a;
    const cycle_row & p;
    cycle_input (&sm)[T];
    int generation;
    unsigned ticket;
    bool draft = false;
    verify_storage verify = {};
    int tx = threadIdx.x, bx = blockIdx.x;

    __device__ int tid() const { return bx*CYCLE_THREADS+tx; }
    __device__ int size() const { return gridDim.x*CYCLE_THREADS; }
    __device__ __forceinline__ void bar([[maybe_unused]] phase kind = phase::dense) {
#ifdef QZ_M5_CYCLE_PROFILE
        auto & stamp = (draft ? draft_times : cycle_times).points[generation-a.pos*BARRIER_STRIDE];
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __syncthreads();
        if (!threadIdx.x) stamp.arrive[blockIdx.x] = __builtin_amdgcn_s_memrealtime();
#endif
        qz_grid_barrier(&a.control[0].barrier, ++generation);
#ifdef QZ_M5_CYCLE_PROFILE
        if (!tid()) {
            stamp.release = __builtin_amdgcn_s_memrealtime();
            stamp.kind = kind;
        }
#endif
    }

    // The last barrier before each send publishes all the local partials.
    // Decode uses one block. In verification each block owns matching
    // 256-column slices of both rows and its own flag in the slot. All
    // writers fence their stores before thread zero releases the flag.
    // Each block waits only on its own local word before consuming.
    // As in prefill, i+2 cannot be sent before the peer has consumed i
    // and sent i+1. Tickets span prefill, R1 checks and token boundaries.
    template<int Hop>
    __device__ __forceinline__ void signal(int block) const {
        const auto path = a.links.path[Hop-1];
        auto flag = [&](pair_inbox * side) {
            auto & s = side->slot[ticket&1];
            return draft ? &s.draft_ready : &s.verify_ready[0];
        };
        // Point directly to this peer's receiving slot. Each hop has its
        // own payload and flags, so the same ticket can serve both.
        cycle_flags f{a.rank, flag(path.mine), {}, a.control[0].result.error};
        const int k = peer_k(a.rank, Hop);
        f.xflag_px[k-1] = flag(path.peer);
        if constexpr (QZ_NC == 2) qz_xflag_b(f, ticket, block);
        else qz_xflag_k(f, ticket, k, block);
        qz_xwait_slot(f, ticket, block);
    }

    template<int Hop>
    __device__ __forceinline__ void exchange_hop(int n, const ref_hc * hc, bool add_latent = false) {
        static_assert(order::cpu<order::cross_card, order::hc_write>);
        static_assert(CYCLE_THREADS == 256 && D%256 == 0 && LATENT%256 == 0);
        const auto path = a.links.path[Hop-1];
        const int width = draft ? n : CYCLE_THREADS;
        const int start = bx*width;
        if (start < n) {
            const int s = ticket&1;
            static_assert(SMALL_SUM >= (T+1)*D);
            const int offset = draft ? SMALL_SUM-2*D : 0;
            #pragma unroll
            for (int t = 0; t < T; ++t)
                for (int j = start+4*tx; j < start+width; j += 4*CYCLE_THREADS) {
                    QZ_XCK(qz_xck_store(a.rank, peer_k(a.rank,Hop), Hop == 1 ? XS_PUSH : XS_HOP2));
                    if (Hop == 1 && add_latent) {
                        float4 a4, b4;
                        __builtin_memcpy(&a4, p.x[t].part+j, sizeof(float4));
                        __builtin_memcpy(&b4, p.b[t].latent_part+j, sizeof(float4));
                        float4 sum4{a4.x+b4.x, a4.y+b4.y, a4.z+b4.z, a4.w+b4.w};
                        __builtin_memcpy(p.x[t].part+j, &sum4, sizeof(float4));
                        __builtin_memcpy(path.peer->slot[s].data+offset+t*D+j, &sum4, sizeof(float4));
                    } else {
                        __builtin_memcpy(path.peer->slot[s].data+offset+t*D+j, p.x[t].part+j, sizeof(float4));
                    }
                }
            __threadfence_system();
            QZ_XCK(qz_xck_end(a.rank));
            __syncthreads();
            if (!tx) signal<Hop>(bx);
            __syncthreads();
            #pragma unroll 4
            for (int j = start+tx; j < start+width; j += CYCLE_THREADS) {
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float x = p.x[t].part[j];
                    const float z = __builtin_nontemporal_load(path.mine->slot[s].data+offset+t*D+j);
                    const float y = (a.rank & Hop) ? __fadd_rn(z,x) : __fadd_rn(x,z);
                    if constexpr (Hop*2 < QZ_NC) p.x[t].part[j] = y;
                    else if (!hc) p.x[t].update[j] = y;
                    else {
                        float old[HC];
                        for (int k = 0; k < HC; ++k) old[k] = p.b[t].streams[k*D+j];
                        for (int k = 0; k < HC; ++k) {
                            float v = 0;
                            for (int h = 0; h < HC; ++h) v = fmaf(hc->mix[k*HC+h], old[h], v);
                            p.b[t].streams[k*D+j] = v + hc->write[k]*y;
                        }
                    }
                }
            }
        }
        // Finish all slices before switching peers or reusing the source.
        bar(phase::exchange);
    }

    __device__ __forceinline__ void exchange(int n, const ref_hc * hc, bool add_latent = false) {
        ++ticket;
        exchange_hop<1>(n, hc, add_latent);
        if constexpr (QZ_NC == 4) exchange_hop<2>(n, hc, false);
    }

    // One wave owns one norm. Keep R1's ordered double sum of rounded
    // FP32 squares, including L2's epsilon and the final 1/sqrt(n).
    __device__ __forceinline__ void norm(float * x, int n, float eps, float gain, bool weighted) const {
        static_assert(order::cpu<order::rms_sum>);
        const int lane = tx%WAVE;
        double sum = 0;
        for (int j = lane; j < n; j += WAVE) {
            const float sq = x[j]*x[j];
            #pragma unroll
            for (int i = 0; i < WAVE; ++i) sum += __shfl(sq, i, WAVE);
        }
        const float scale = 1.f/sqrtf(float(sum/n) + (weighted ? eps : eps/n));
        for (int j = lane; j < n; j += WAVE)
            x[j] = (x[j]*scale) * gain;
    }

    __device__ __forceinline__ float rms(double sum, int n) const {
        static_assert(CYCLE_THREADS == order::decode_rms_threads && CYCLE_THREADS == 4*WAVE);
        __shared__ double part[4];
        for (int d = WAVE/2; d; d /= 2) sum += __shfl_xor(sum,d,WAVE);
        if (!(tx%WAVE)) part[tx/WAVE] = sum;
        __syncthreads();
        const double ss = (part[0]+part[2])+(part[1]+part[3]);
        return 1.f/sqrtf(float(ss/n)+a.rms);
    }

    __device__ __forceinline__ void hc_read_row(int t, const float * w, const float * gain, float * dst) {
        static_assert(order::cpu<order::hc_read>);
        float value[D/CYCLE_THREADS];
        double sum = 0;
        #pragma unroll
        for (int i = 0; i < D/CYCLE_THREADS; ++i) {
            const int j = i*CYCLE_THREADS+tx;
            float x = 0;
            for (int k = 0; k < HC; ++k) x = fmaf(w[k], p.b[t].streams[k*D+j], x);
            value[i] = x;
            sum += x*x;
        }
        const float inv = rms(sum, D);
        #pragma unroll
        for (int i = 0; i < D/CYCLE_THREADS; ++i) {
            const int j = i*CYCLE_THREADS+tx;
            cycle_at(dst,t)[j] = (value[i]*inv)*gain[j];
        }
    }

    __device__ __forceinline__ void read(const float * w, const float * gain, float * dst, phase kind = phase::dense) {
        if (bx < T) hc_read_row(bx, w, gain, dst);
        bar(kind);
    }

    // Quantize each 32-byte group from the unrounded maximum. The scale
    // alone goes through binary16. Optional activation precedes the max.
    __device__ __forceinline__ void pack(const float * x, int n, bool activate = false, int count = 1, phase kind = phase::dense) {
        const int span = n*count;
        for (int idx = tid(); idx < T*span; idx += size()) {
            const int t = idx/span, i = idx%span, j = i%n;
            auto & dst = count == 1 ? p.b[t].input : p.b[t].exp_input[i/n];
            float v = cycle_at(x,t)[i];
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
    __device__ __forceinline__ void project(q8_matrix w, float * out, size_t stride = sizeof(cycle_activations)) {
        cycle_stage<K>(sm, p.b, tx);
        cycle_project<K>(sm, w, out, stride, nullptr, tx, bx);
    }

    template<class W>
    __device__ __forceinline__ void f32(W __restrict__ w, const float * __restrict__ x, float * __restrict__ out, int rows, float scale) const {
        static_assert(order::cpu<order::router_dot, order::index_proj>);
        static_assert(D % 128 == 0);
        const int lane = tid()%32;
        for (int row = tid()/32; row < rows; row += size()/32) {
            W __restrict__ wr = w + size_t(row)*D;
            float sum[T] = {};
            #pragma unroll 1
            for (int base = 0; base < D; base += 128) {
                float ww[4];
                float xx[T][4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int i = base + u*32 + lane;
                    ww[u] = ref_load_f32(wr, i);
                    #pragma unroll
                    for (int t = 0; t < T; ++t) xx[t][u] = cycle_at(x,t)[i];
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    #pragma unroll
                    for (int t = 0; t < T; ++t) sum[t] = fmaf(ww[u], xx[t][u], sum[t]);
            }
            for (int t = 0; t < T; ++t) {
                sum[t] = ref_f32_dot_sum(sum[t]);
                if (!lane) cycle_at(out,t)[row] = sum[t]*scale;
            }
        }
    }

    __device__ __forceinline__ void gdp(const ref_layer & l) {
        static_assert(order::cpu<order::conv, order::state_dot>);
        auto & b = *p.b;
        cycle_stage<D>(sm, p.b, tx);
        cycle_project<D>(sm, l.q, b.qkv, sizeof(cycle_activations), nullptr, tx, bx);
        cycle_project<D>(sm, l.k, b.qkv+Q, sizeof(cycle_activations), nullptr, tx, bx);
        cycle_project<D>(sm, l.v, b.qkv+QK, sizeof(cycle_activations), nullptr, tx, bx);
        cycle_project<D>(sm, l.alpha, b.alpha, sizeof(cycle_activations), nullptr, tx, bx);
        cycle_project<D>(sm, l.beta, b.beta, sizeof(cycle_activations), nullptr, tx, bx);
        cycle_project<D>(sm, l.gate, b.gate, sizeof(cycle_activations), nullptr, tx, bx);
        bar(phase::gdp);
        for (int j = tid(); j < CHANNELS; j += size()) {
            float history[CONV-1], filter[CONV];
            for (int k = 0; k < CONV-1; ++k) history[k] = l.history[k*CHANNELS+j];
            for (int k = 0; k < CONV; ++k) filter[k] = l.conv[j*CONV+k];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                auto & r = p.b[t];
                float sum = 0;
                for (int k = 0; k < CONV-1; ++k) sum += history[k]*filter[k];
                sum += r.qkv[j]*filter[CONV-1];
                r.mixed[j] = sum/(1.f+ref_vec_exp(-sum));
                for (int k = 0; k < CONV-2; ++k) history[k] = history[k+1];
                history[CONV-2] = r.qkv[j];
                float * dst = t ? verify.rollback+verify_storage::ns+(l.history-verify.history) : l.history;
                for (int k = 0; k < CONV-1; ++k) dst[k*CHANNELS+j] = history[k];
            }
        }
        for (int t = 0; t < T; ++t) {
            auto & r = p.b[t];
            if (tid() < R*HEADS) r.beta[tid()] = 1.f/(1.f+ref_scalar_exp(-r.beta[tid()]));
            if (tid() < HEADS) {
                const int h = tid();
                const float x = r.alpha[h]+l.dt[h];
                float g = (x > 20.f ? x : ref_log1p(ref_scalar_exp(x)))*l.a[h];
                if (a.minimum < 0) g = fmaxf(a.minimum, fminf(g, 0.f));
                r.alpha[h] = ref_scalar_exp(g);
            }
        }
        bar(phase::gdp);
        for (int i = tid()/WAVE; i < T*(R+1)*HEADS; i += size()/WAVE) {
            float * x = p.b[i/((R+1)*HEADS)].mixed+i%((R+1)*HEADS)*STATE;
            norm(x, STATE, 1e-6f, 1.f/sqrtf(float(STATE)), false);
        }
        bar(phase::gdp);

        // One 32-lane group owns a column through all three updates.
        // Four live values per lane, same stride-32 FMA tree as R1.
        static_assert(STATE == 128);
        const int lane = tid()%32;
        for (int v = tid()/32; v < VO; v += size()/32) {
            const int h = v/V;
            float * col = l.state + h*STATE*V+v%V;
            float z[4];
            for (int j = 0; j < 4; ++j) z[j] = col[(lane+32*j)*V];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                auto & r = p.b[t];
                for (int j = 0; j < 4; ++j) z[j] *= r.alpha[h];
                for (int u = 0; u <= R; ++u) {
                    const float * vec = r.mixed+(u == R ? 0 : u+1)*Q+h*STATE;
                    float dot = 0;
                    for (int j = 0; j < 4; ++j) dot = fmaf(z[j], vec[lane+32*j], dot);
                    dot = ref_f32_dot_sum(dot);
                    if (u == R) {
                        if (!lane) {
                            const float gate = r.gate[v]/(1.f+ref_vec_exp(-r.gate[v]));
                            r.output[v] = (dot*(1.f/sqrtf(float(STATE))))*gate;
                        }
                    } else {
                        const float delta = (r.mixed[QK+u*VO+v]-dot)*r.beta[u*HEADS+h];
                        for (int j = 0; j < 4; ++j) z[j] = fmaf(vec[lane+32*j], delta, z[j]);
                    }
                }
                float * dst = t ? verify.rollback+(col-verify.state) : col;
                for (int j = 0; j < 4; ++j) dst[(lane+32*j)*V] = z[j];
            }
        }
        bar(phase::gdp);
        for (int h = tid()/WAVE; h < HEADS; h += size()/WAVE) {
            // The per-lane gains are shared by the two normalizations.
            // Fuse Q8_0 packing of VO directly into the norm wave to remove one barrier.
            static_assert(V == WAVE && V % 32 == 0);
            const int lane = tid()%WAVE;
            const float gain = l.norm[h*V+lane];
            const int j = h*V+lane;
            for (int t = 0; t < T; ++t) {
                float * x = p.b[t].output+h*V;
                norm(x, V, a.rms, gain, true);
                const float v = x[lane];
                const float hi = qz_amax32(fabsf(v));
                if (!(j%32)) p.b[t].input.scales[j/32] = __half2float(__float2half_rn(hi/127.f));
                p.b[t].input.values[j] = int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
            }
        }
        bar(phase::gdp);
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
        const int j = tx;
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
        for (int i = j; i < n; i += CYCLE_THREADS) {
            const float z = (x[i]-mean)*scale;
            y[i] = z*weight[i]+bias[i];
        }
    }

    __device__ __forceinline__ void affine(float * x, int n, const float * weight, const float * bias) const {
        for (int j = tid(); j < n; j += size()) {
            const float w = weight[j], b = bias[j];
            for (int t = 0; t < T; ++t) {
                float & y = cycle_at(x,t)[j];
                y = y*w+b;
            }
        }
    }

    // Emit ties in increasing position order. Each segment starts with
    // the exact output offset and tie budget left by earlier segments.
    template<bool WriteKeep = true>
    __device__ __forceinline__ void emit(int start, int n, const float * scores, int * selected, uint8_t * keep,
                                         unsigned cutoff, int ties, int count, const int * pos_map = nullptr) const {
        const int j = tx;
        __shared__ int hits[4], chosen[4];
        const int lane = j%WAVE, wave = j/WAVE;
        for (int base = start; base < n; base += CYCLE_THREADS) {
            const int t = base+j;
            const unsigned key = t < n ? ref_index_key(scores[t]) : 0;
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
            if (live) {
                const int out_t = pos_map ? pos_map[t] : t;
                selected[pos] = out_t;
                if constexpr (WriteKeep) if (pos_map) keep[out_t] = 1;
            }
            if constexpr (WriteKeep) if (!pos_map && t < n) keep[t] = live;
            __syncthreads();
        }
    }

    // During selection the attention score plane is idle. Use its
    // first T rows for index scores. Row one's mask fits the idle
    // index-score plane and its IDs overlay its unused GDP input.
    __device__ int * selection(int r) const { return r ? p.b[1].index_ids : p.selected; }
    __device__ uint8_t * mask(int r) const { return r ? reinterpret_cast<uint8_t *>(p.index_scores) : p.keep; }

    // At long contexts one block scanning the prefix dominates
    // verification. Interleave the queries across the grid. Bin
    // counts are integers, so each MSB-first digit is independent of
    // block arrival order. The four histograms per query and the small
    // prefix table are dead before attention builds its time stripes.
    static constexpr int bins = 4*T*256;
    template<bool WriteKeep = true>
    __device__ __forceinline__ void select_range(int lo, int hi_0, bool split) {
        static_assert(bins+2*256 <= 32*(INDEX_K+1));
        const int j = tx, lane = j%WAVE, wave = j/WAVE;
        const int r = bx%T, group = bx/T;
        const int groups = (gridDim.x+T-1-r)/T;
        const int hi = (a.rank || !split) ? (hi_0 + r) : hi_0;
        const float * scores = p.scores+r*(a.pos+T);
        const int span = (hi - lo + groups - 1)/groups;
        const int start = lo + span*group, end = min(start+span, hi);
        __shared__ unsigned carry[4], digit, remain;
        auto * hist = reinterpret_cast<unsigned *>(scratch());
        unsigned prefix = 0, valid = 0, rank = INDEX_K;
        for (int shift = 24; shift >= 0; shift -= 8) {
            int * total = p.stripes+(r*4+shift/8)*256;
            for (int w = 0; w < 4; ++w) hist[w*256+j] = 0;
            __syncthreads();
            for (int i = start+j; i < end; i += CYCLE_THREADS) {
                const unsigned key = ref_index_key(scores[i]);
                if ((key & valid) == prefix) atomicAdd(hist+wave*256+((key>>shift)&255), 1u);
            }
            __syncthreads();
            int local = 0;
            for (int w = 0; w < 4; ++w) local += hist[w*256+j];
            if (local) atomicAdd(total+j, local);
            bar(phase::mqa);
            // Descending inclusive scan, as in dsa_cutoff. Every block
            // recovers the same rank without a second grid broadcast.
            const unsigned count = total[255-j];
            unsigned sum = count;
            for (int d = 1; d < WAVE; d *= 2) {
                const unsigned a = __shfl_up(sum,d);
                if (lane >= d) sum += a;
            }
            if (lane == WAVE-1) carry[wave] = sum;
            __syncthreads();
            for (int w = 0; w < wave; ++w) sum += carry[w];
            if (sum >= rank && sum-count < rank) {
                digit = 255-j;
                remain = rank-(sum-count);
            }
            __syncthreads();
            prefix |= digit << shift;
            valid |= 255u << shift;
            rank = remain;
        }
        // Prefix the counts of strictly better keys and equal keys
        // separately. No two blocks can claim the same output position.
        int gt = 0, eq = 0;
        for (int i = start+j; i < end; i += CYCLE_THREADS) {
            const unsigned key = ref_index_key(scores[i]);
            gt += int(key > prefix);
            eq += int(key == prefix);
        }
        for (int d = WAVE/2; d; d /= 2) {
            gt += __shfl_xor(gt,d);
            eq += __shfl_xor(eq,d);
        }
        if (!lane) { hist[wave] = gt; hist[4+wave] = eq; }
        __syncthreads();
        int * counts = p.stripes+bins;
        if (j < 2) {
            int sum = 0;
            for (int w = 0; w < 4; ++w) sum += hist[4*j+w];
            counts[bx*2+j] = sum;
        }
        bar(phase::mqa);
        gt = eq = 0;
        for (int g = lane; g < group; g += WAVE) {
            gt += counts[2*(g*T+r)];
            eq += counts[2*(g*T+r)+1];
        }
        for (int d = WAVE/2; d; d /= 2) {
            gt += __shfl_xor(gt,d);
            eq += __shfl_xor(eq,d);
        }
        emit<WriteKeep>(start, end, scores, selection(r), mask(r), prefix, int(rank)-eq, gt+min(eq,int(rank)));
    }

    __device__ __forceinline__ void index(const ref_layer & l) {
        static_assert(order::cpu<order::index_dot, order::index_sum> && LOCAL_Q >= T);
        static_assert(T * IDX_HEADS * IDX_DIM * sizeof(float) <= sizeof(sm));
        const int lane = tid()%32, n = a.pos+T;
        const bool split = (QZ_NC == 2) && (a.pos + 1 >= 2 * INDEX_K);
        const int mid = (a.pos + 1) / 2;
        const int lo = split && a.rank ? mid : 0;
        const int hi_max = split && !a.rank ? mid : n;
        // Stage index_query[T][IDX_HEADS][IDX_DIM] into idle sm[] LDS so the key loop
        // reads each index key once across all 4 heads and hits LDS for all queries.
        float * sq = reinterpret_cast<float *>(sm);
        __syncthreads();
        for (int i = tx; i < T * IDX_HEADS * IDX_DIM; i += CYCLE_THREADS) {
            const int r = i / (IDX_HEADS * IDX_DIM);
            const int off = i % (IDX_HEADS * IDX_DIM);
            sq[i] = p.b[r].index_query[off];
        }
        __syncthreads();
        float iw[T][IDX_HEADS];
        #pragma unroll
        for (int r = 0; r < T; ++r)
            #pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h)
                iw[r][h] = p.b[r].index_weight[h];
        if (T == 2 || split)
            for (int i = tid(); i < bins; i += size()) p.stripes[i] = 0;
        for (int idx = tid()/32; idx < hi_max - lo; idx += size()/32) {
            const int t = lo + idx;
            const __half * krow = l.cache.index[l.cache.phys(t)];
            float kv[IDX_DIM/32];
            #pragma unroll
            for (int u = 0; u < IDX_DIM/32; ++u)
                kv[u] = __half2float(krow[lane + u*32]);
            float score[T] = {};
            #pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                float dot[T] = {};
                #pragma unroll
                for (int u = 0; u < IDX_DIM/32; ++u) {
                    const int j = lane + u*32;
                    #pragma unroll
                    for (int r = 0; r < T; ++r)
                        dot[r] = fmaf(sq[r*(IDX_HEADS*IDX_DIM) + h*IDX_DIM + j], kv[u], dot[r]);
                }
                #pragma unroll
                for (int r = 0; r < T; ++r)
                    score[r] += fmaxf(ref_f32_dot_sum(dot[r]), 0.f)*iw[r][h];
            }
            if (!lane) for (int r = 0; r < T; ++r) p.scores[r*n+t] = score[r]+0.f;
        }
        bar(phase::mqa);
        if (!split) {
            if constexpr (T == 2) select_range<false>(0, a.pos+1, false);
            else if (!bx) {
                unsigned rank;
                const unsigned cutoff = dsa_cutoff(p.scores, n, rank, tx);
                emit<false>(0, n, p.scores, p.selected, p.keep, cutoff, rank, 0);
            }
            bar(phase::mqa);
            return;
        }
        // D1: each card selects its local top-INDEX_K from [lo, hi_r),
        // swaps the local top-INDEX_K (score, pos) pairs over P2P, and
        // merges both sorted halves to the bit-identical global top-INDEX_K.
        select_range<false>(lo, a.rank ? a.pos+1 : mid, true);
        bar(phase::mqa);
        ++ticket;
        const int s = ticket & 1;
        const auto path = a.links.path[0];
        const int offset = draft ? SMALL_SUM - 2*D : 0;
        const int xblocks = draft ? 1 : (INDEX_K / CYCLE_THREADS);
        static_assert(INDEX_K / CYCLE_THREADS <= D / 256);
        if (bx < xblocks) {
            const int span = INDEX_K / xblocks;
            const int start = bx * span;
            #pragma unroll
            for (int r = 0; r < T; ++r) {
                const int * sel = selection(r);
                float * dst_s = path.peer->slot[s].data + offset + r * (2 * INDEX_K);
                int * dst_p = reinterpret_cast<int *>(dst_s + INDEX_K);
                for (int i = start + tx; i < start + span; i += CYCLE_THREADS) {
                    const int pos = sel[i];
                    dst_s[i] = p.scores[r*n + pos];
                    dst_p[i] = pos;
                }
            }
            __threadfence_system();
            __syncthreads();
            if (!tx) signal<1>(bx);
            __syncthreads();
        }
        bar(phase::mqa);
        if (bx < T) {
            const int r = bx;
            float * cand_s = reinterpret_cast<float *>(p.stripes + r * (4 * INDEX_K));
            int * cand_p = p.stripes + r * (4 * INDEX_K) + 2 * INDEX_K;
            const int * sel = selection(r);
            const float * peer_s = path.mine->slot[s].data + offset + r * (2 * INDEX_K);
            const int * peer_p = reinterpret_cast<const int *>(peer_s + INDEX_K);
            const int lo_off = a.rank ? INDEX_K : 0;
            const int hi_off = a.rank ? 0 : INDEX_K;
            for (int i = tx; i < INDEX_K; i += CYCLE_THREADS) {
                const int lpos = sel[i];
                cand_s[lo_off + i] = p.scores[r*n + lpos];
                cand_p[lo_off + i] = lpos;
                cand_s[hi_off + i] = __builtin_nontemporal_load(peer_s + i);
                cand_p[hi_off + i] = __builtin_nontemporal_load(peer_p + i);
            }
            __syncthreads();
            unsigned rank;
            const unsigned cutoff = dsa_cutoff(cand_s, 2 * INDEX_K, rank, tx);
            emit<false>(0, 2 * INDEX_K, cand_s, selection(r), mask(r), cutoff, rank, 0, cand_p);
        }
        bar(phase::mqa);
    }

    // The prefill ID tile is idle. Give each of the 32 original
    // reduction lanes its own list, ordered by time, storing the compact
    // index ci in [0..INDEX_K) so scores stay L2-resident (128 KB).
    __device__ __forceinline__ void stripes(const int * selected) const {
        const int col = tid()/WAVE, lane = tid()%WAVE;
        if (col >= 32) return;
        int n = 0;
        for (int start = 0; start < INDEX_K; start += WAVE) {
            const int ci = start+lane;
            const int t = selected[ci];
            const auto bits = __ballot(t%32 == col);
            const int i = n+__popcll(bits & ((1ull<<lane)-1));
            if (t%32 == col) p.stripes[(1+i)*32+col] = ci;
            n += __popcll(bits);
        }
        if (!lane) p.stripes[col] = n;
    }

    // One block per head. Scores are stored compactly in p.scores[h*count + i]
    // (<= 128 KB total, L2-resident). Only the first retained key of each
    // original eight-key group writes its sum. Missing terms are +0, exact vs R1.
    __device__ __forceinline__ void softmax(int n, int count, bool sparse, const int * selected) const {
        __shared__ float maxima[4], inv;
        float * totals = scratch();
        const int j = tx;
        float * row = p.scores+bx*count;
        float hi = -INFINITY;
        for (int i = j; i < count; i += CYCLE_THREADS)
            hi = fmaxf(hi, row[i]);
        for (int d = WAVE/2; d; d /= 2) hi = fmaxf(hi, __shfl_xor(hi,d,WAVE));
        if (!(j%WAVE)) maxima[j/WAVE] = hi;
        __syncthreads();
        hi = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
        for (int i = j; i < count; i += CYCLE_THREADS)
            row[i] = ref_vec_exp(row[i]-hi);
        __syncthreads();
        const int groups = sparse ? count : (count+7)/8;
        for (int i = j; i < groups; i += CYCLE_THREADS) {
            float total = 0;
            if (!sparse) {
                const int base = i*8;
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = base+k < n ? row[base+k] : 0.f;
                total = ((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7]));
            } else {
                const int base = selected[i]&~7;
                if (!i || selected[i-1] < base) {
                    float v[8] = {};
                    for (int m = i; m < count && selected[m] < base + 8; ++m)
                        v[selected[m] - base] = row[m];
                    total = ((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7]));
                }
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
            row[i] *= inv;
    }

    __device__ __forceinline__ void attention(const ref_layer & l, int r) {
        static_assert(order::cpu<order::attention_dot, order::softmax_sum, order::attention_value>);
        const int lane = tid()%32, n = a.pos+r+1;
        const bool sparse = n > INDEX_K;
        auto & b = p.b[r];
        const int * selected = selection(r);
        const int count = min(n, INDEX_K);
        if (sparse) stripes(selected);
        // Load each K vector once per key and reuse across all LOCAL_Q=16 heads
        // when count >= 256 (16x fewer K-cache HBM reads); at very short contexts
        // spread (head, key) across all sub-waves to keep the grid saturated.
        if (count >= 256) {
            for (int k_idx = tid()/32; k_idx < count; k_idx += size()/32) {
                const int t = sparse ? selected[k_idx] : k_idx;
                const __half * krow = l.cache.key[l.cache.phys(t)];
                float kv[HD/32];
                #pragma unroll
                for (int u = 0; u < HD/32; ++u)
                    kv[u] = __half2float(krow[lane + u*32]);
                #pragma unroll 1
                for (int h = 0; h < LOCAL_Q; ++h) {
                    const float * qrow = b.query + h*HD;
                    float dot = 0;
                    #pragma unroll
                    for (int u = 0; u < HD/32; ++u)
                        dot = fmaf(kv[u], qrow[lane + u*32], dot);
                    dot = ref_half_dot_sum(dot);
                    if (!lane) p.scores[h*count + k_idx] = dot*(1.f/16.f);
                }
            }
        } else {
            for (int i = tid()/32; i < LOCAL_Q*count; i += size()/32) {
                const int k_idx = i%count, h = i/count;
                const int t = sparse ? selected[k_idx] : k_idx;
                float dot = 0;
                for (int j = lane; j < HD; j += 32)
                    dot = fmaf(__half2float(l.cache.key[l.cache.phys(t)][j]), b.query[h*HD+j], dot);
                dot = ref_half_dot_sum(dot);
                if (!lane) p.scores[h*count + k_idx] = dot*(1.f/16.f);
            }
        }
        bar(phase::mqa);
        if (bx < LOCAL_Q) softmax(n, count, sparse, selected);
        bar(phase::mqa);
        const int len = sparse ? p.stripes[lane] : (n+31-lane)/32;
        // Share each V element across 4 query heads (256 cols x 4 head-groups = 1024 sub-waves),
        // cutting V-cache reads 4x while preserving the exact per-head FP32 stride-32 chain.
        constexpr int hgrp = 4;
        static_assert(LOCAL_Q % hgrp == 0);
        constexpr int ng = LOCAL_Q / hgrp;
        for (int task = tid()/32; task < ng*HD; task += size()/32) {
            const int h0 = (task / HD) * hgrp;
            const int col = task % HD;
            float dot[hgrp] = {};
            #pragma unroll 4
            for (int k = 0; k < len; ++k) {
                const int ci = sparse ? p.stripes[(1+k)*32+lane] : (32*k+lane);
                const int t = sparse ? selected[ci] : ci;
                const float val = __half2float(l.cache.value[l.cache.phys(t)][col]);
                #pragma unroll
                for (int dh = 0; dh < hgrp; ++dh)
                    dot[dh] = fmaf(val, p.scores[(h0+dh)*count + ci], dot[dh]);
            }
            #pragma unroll
            for (int dh = 0; dh < hgrp; ++dh) {
                const float value = ref_half_dot_sum(dot[dh]);
                if (!lane) b.heads[(h0+dh)*HD + col] = value;
            }
        }
        bar(phase::mqa);
    }

    // Speculative bytes are saved before publication. After the last
    // attention reader, swap them back and retain the candidate instead.
    template<bool Restore>
    __device__ __forceinline__ void kv(const ref_layer & l, int layer) const {
        for (int i = tid(); i < T*HD; i += size()) {
            const int t = i/HD, j = i%HD;
            if (Restore && !t) continue;
            const int at = l.cache.phys(a.pos+t);
            auto & b = p.b[t];
            auto store = [&](auto & plane, float * src, __half * shadow) {
                auto & live = plane[at][j];
                const __half candidate = __float2half_rn(src[j]);
                if constexpr (Restore) {
                    live = shadow[j];
                    shadow[j] = candidate;
                } else {
                    if (t) shadow[j] = live;
                    live = candidate;
                }
            };
            auto * backup = t ? &verify.suffix->kv[layer] : nullptr;
            store(l.cache.key, b.key, t ? backup->key : nullptr);
            store(l.cache.value, b.value, t ? backup->value : nullptr);
            if (j < IDX_DIM) store(l.cache.index, b.index_key, t ? backup->index : nullptr);
        }
    }

    __device__ __forceinline__ void mqa(const ref_layer & l, int layer) {
        auto & b = *p.b;
        const bool sparse = a.pos+T > INDEX_K;
        cycle_stage<D>(sm, p.b, tx);
        cycle_project<D>(sm, l.q, b.query, sizeof(cycle_activations), nullptr, tx, bx);
        cycle_project<D>(sm, l.k, b.key, sizeof(cycle_activations), nullptr, tx, bx);
        cycle_project<D>(sm, l.v, b.value, sizeof(cycle_activations), nullptr, tx, bx);
        cycle_project<D>(sm, l.index_k, b.index_key, sizeof(cycle_activations), nullptr, tx, bx);
        bar(phase::mqa);
        if (bx < T) {
            auto & r = p.b[bx];
            layer_norm(r.index_key, r.index_key, IDX_DIM, l.k_norm, l.k_bias);
        } else if (sparse && bx < 2*T) {
            auto & r = p.b[bx-T];
            layer_norm(r.xn, r.read, D, l.q_norm, l.q_bias);
        }
        bar(phase::mqa);
        kv<false>(l, layer);
        if (sparse) {
            pack(b.read, D, false, 1, phase::mqa);
            project<D>(l.index_q, b.index_query);
            f32(l.index_proj, b.xn, b.index_weight, IDX_HEADS, 1.f/sqrtf(float(IDX_DIM*IDX_HEADS)));
        }
        bar(phase::mqa);
        if (sparse) index(l);
        // Reuse one set of time stripes and score scratch. Each row
        // sees only its own prefix, including on a dense/sparse split.
        #pragma unroll 1
        for (int t = 0; t < T; ++t) attention(l, t);
        if constexpr (T > 1) {
            kv<true>(l, layer);
#ifdef QZ_M5_CYCLE_PROFILE
            bar(phase::restore); // isolate rollback from packing in the trace
#endif
        }
        pack(b.heads, LOCAL_Q*HD, false, 1, phase::mqa);
    }

    // Select one expert at a time. Only the comparison includes the
    // correction bias, and a tie always takes the lower expert ID.
    __device__ __forceinline__ int route(cycle_activations & b, const float * bias, router_ties & ties) const {
        static_assert(order::cpu<order::router_sum>);
        const int lane = tx%WAVE;
        int id = -1;
        float scores[NE/WAVE];
        for (int j = 0; j < NE/WAVE; ++j) {
            const int e = j*WAVE+lane;
            scores[j] = b.prob[e]+bias[j];
        }
        double sum = 0;
        float previous = INFINITY;
        for (int r = 0; r <= USED; ++r) {
            ref_choice best{-INFINITY, NE};
            for (int j = 0; j < NE/WAVE; ++j) best = better(best, {scores[j], j*WAVE+lane});
            for (int d = WAVE/2; d; d /= 2)
                best = better(best, {__shfl_xor(best.score,d), __shfl_xor(best.id,d)});
            if (!lane && r && best.score == previous)
                ++(r == USED ? ties.cutoff : ties.inside);
            if (r == USED) break;
            previous = best.score;
            sum += b.prob[best.id];
            if (lane == r) id = best.id;
            if (!lane) b.ids[r] = best.id;
            for (int j = 0; j < NE/WAVE; ++j)
                if (best.id == j*WAVE+lane) scores[j] = -INFINITY;
        }
        if (!lane) for (int r = 0; r < USED; ++r) {
            const float weight = b.prob[b.ids[r]]/fmaxf(float(sum), 0x1p-14f);
            b.scaled_weight[r] = weight*a.expert_scale;
        }
        return id;
    }

    __device__ __forceinline__ void routed(const ref_layer & l, int layer) {
        static_assert(order::cpu<order::expert_sum>);
        auto & b = *p.b;
        f32(l.router, b.routed, b.prob, NE, 1.f);
        pack(b.routed, D, false, 1, phase::route);
        for (int i = tid(); i < NE; i += size())
            for (int t = 0; t < T; ++t) {
                float & x = p.b[t].prob[i];
                x = 1.f/(1.f+ref_scalar_exp(-x));
            }
        project<D>(l.latent_down, b.latent);
        bar(phase::route);
        const int route_blk = gridDim.x > 3 ? 3 : 0;
        if constexpr (T == 1) {
            if (bx == route_blk && tx < WAVE) {
                float bias[NE/WAVE];
                for (int j = 0; j < NE/WAVE; ++j) bias[j] = l.bias[j*WAVE+tx];
                route(b, bias, p.ties[layer]);
            }
        } else if (bx == route_blk) {
            // One bias read, two independent selections. Build the union
            // only after both rank lists and tie counts are available.
            float * bias = scratch();
            for (int i = tx; i < NE; i += CYCLE_THREADS) bias[i] = l.bias[i];
            __syncthreads();
            __shared__ int second[USED];
            __shared__ router_ties delta;
            int id = -1;
            const int lane = tx%WAVE, t = tx/WAVE;
            if (t < T) {
                float values[NE/WAVE];
                for (int j = 0; j < NE/WAVE; ++j) values[j] = bias[j*WAVE+lane];
                router_ties local{};
                id = route(p.b[t], values, local);
                if (t && lane < USED) second[lane] = id;
                if (!lane) {
                    if (t) delta = local;
                    else {
                        p.ties[layer].inside += local.inside;
                        p.ties[layer].cutoff += local.cutoff;
                    }
                }
            }
            __syncthreads();
            if (!t) {
                if (!lane) {
                    auto & sum = verify.suffix->ties[layer];
                    sum.inside = p.ties[layer].inside+delta.inside;
                    sum.cutoff = p.ties[layer].cutoff+delta.cutoff;
                }
                cycle_union(id, lane < USED ? second[lane] : -1, p.selected, tx);
            }
        }
        pack(b.latent, LATENT, false, 1, phase::route);
        cycle_expert<false,4,T>(l.exp_up,p.b,p.selected,tx,bx);
        bar(phase::up);
        pack(b.exp_up, LOCAL_EXP, true, USED, phase::route);
        cycle_expert<true,4,T>(l.exp_down,p.b,p.selected,tx,bx);
        bar(phase::down);
        for (int j = tid(); j < LATENT; j += size()) {
            for (int t = 0; t < T; ++t) {
                auto & x = p.b[t];
                float sum = 0;
                for (int r = 0; r < USED; ++r) sum = fmaf(x.exp_down[r*LATENT+j], x.scaled_weight[r], sum);
                p.x[t].part[j] = sum;
            }
        }
        bar(phase::route);
        exchange(LATENT, nullptr);
        // Compute latent RMS redundantly in every block and quantize this card's
        // LOCAL_LATENT slice straight into LDS, removing two grid barriers per layer.
        {
            static_assert(LOCAL_LATENT % 32 == 0 && LOCAL_LATENT <= 2*CYCLE_THREADS);
            float inv[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                double sum = 0;
                for (int i = tx; i < LATENT; i += CYCLE_THREADS)
                    sum += p.x[t].update[i]*p.x[t].update[i];
                if (t) __syncthreads();
                inv[t] = rms(sum, LATENT);
            }
            __syncthreads();
            const int base = a.rank * LOCAL_LATENT;
            for (int j = tx; j < LOCAL_LATENT; j += CYCLE_THREADS) {
                const float gain = l.routed_norm[base + j];
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float v = (p.x[t].update[base + j]*inv[t])*gain;
                    const float hi = qz_amax32(fabsf(v));
                    if (!(j%32)) sm[t].d[j/32] = __half2float(__float2half_rn(hi/127.f));
                    sm[t].q[j] = (unsigned char)int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
                }
            }
            if (tx >= LOCAL_LATENT/32 && tx < (LOCAL_LATENT+1023)/1024*32)
                #pragma unroll
                for (int t = 0; t < T; ++t) sm[t].d[tx] = 0.f;
            __syncthreads();
            cycle_project<LOCAL_LATENT>(sm, l.latent_up, b.latent_part, sizeof(cycle_activations), nullptr, tx, bx);
            bar(phase::route);
        }
    }

    __device__ __forceinline__ void block(int i) {
        tx = threadIdx.x;
        bx = blockIdx.x;
        asm volatile("" : "+v"(tx), "+s"(bx));
        const auto & l = a.layers[i];
        auto & b = *p.b;
        // Both consume the pre-mixer streams, with independent norms.
        if (l.shortcut && bx >= T && bx < 2*T) hc_read_row(bx - T, l.shortcut, l.pre_exp_norm, b.routed);
        read(l.attn.read, l.attn.norm, b.xn);
        pack(b.xn, D);
        if (l.state) gdp(l);
        else mqa(l, i);
        if (l.state) project<VO>(l.out, p.x->part, sizeof(exchange_row));
        else project<LOCAL_Q*HD>(l.out, p.x->part, sizeof(exchange_row));
        bar();
        exchange(D, &l.attn);

        if (l.ffn.read) {
            if (l.shortcut) routed(l, i);
            read(l.ffn.read, l.ffn.norm, b.xn);
            pack(b.xn, D);
            project<D>(l.up, b.ff);
            bar();
            pack(b.ff, l.up.rows, true);
            if (l.shortcut) project<LOCAL_EXP>(l.down, p.x->part, sizeof(exchange_row));
            else project<LOCAL_FF>(l.down, p.x->part, sizeof(exchange_row));
            bar();
            static_assert(order::cpu<order::shared_latent>);
            exchange(D, &l.ffn, l.shortcut != nullptr);
        }
        // The arena reserves NL+1 cycle rows. The next HC read has
        // a barrier before any stream can change, even at the head.
        if (a.trace) for (int t = 0; t < T; ++t) {
            float * dst = T > 1 ? verify.trace+(t*NL+i)*HC*D : p.b[i+1].streams;
            for (int j = tid(); j < HC*D; j += size()) dst[j] = p.b[t].streams[j];
        }
    }

    __device__ __forceinline__ void embed(int id, int next = -1) {
        if constexpr (T == 2) {
            if (tid() < NL) verify.suffix->ties[tid()] = p.ties[tid()];
        }
        for (int j = tid(); j < D; j += size()) {
            for (int t = 0; t < T; ++t) {
                const int at = (t ? next : id)*D+j;
                const float x = __half2float(a.embedding.scales[at/32])*float(a.embedding.values[at]);
                for (int s = 0; s < HC; ++s) p.b[t].streams[s*D+j] = x;
            }
        }
        bar(phase::embed);
    }

    template<int Hop>
    __device__ __forceinline__ void head_hop(ref_choice (&best)[T]) {
        const auto path = a.links.path[Hop-1];
        QZ_XCK(qz_xck_store(a.rank, peer_k(a.rank,Hop), draft ? XS_HM_MTP : T == 2 ? XS_HM_VER : XS_HM_CYC));
        if (draft) path.peer->draft_head = best[0];
        else path.peer->head = best[0];
        if constexpr (T == 2) path.peer->second_head = best[1];
        signal<Hop>(0);
        for (int t = 0; t < T; ++t) {
            const auto other = t ? path.mine->second_head : (draft ? path.mine->draft_head : path.mine->head);
            qz_xfold(best[t].score, best[t].id, other.score, other.id);
        }
    }

    __device__ __forceinline__ void head() {
        if (!draft) read(a.head_read, a.head_norm, p.b->xn, phase::head);
        if constexpr (T > 1) {
            for (int j = tid(); j < D; j += size())
                for (int t = 0; t < T; ++t) verify.hidden[t*D+j] = p.b[t].xn[j];
        }
        pack(p.b->xn, D, false, 1, phase::head);
        // The ID tile is free. Retain one local winner per wave while
        // writing the full logit vector, then merge the wave winners.
        cycle_stage<D>(sm, p.b);
        cycle_project<D>(sm, a.head, p.logits, LOCAL_VOCAB*sizeof(float), a.sampled ? nullptr : p.selected);
        bar(phase::head);
        ++ticket;
        // A sampled head keeps the ticket reserved but sends no winner.
        // The next kernel reads only its own rank's completed logits.
        if (a.sampled) {
            if (!tid()) for (int t = 0; t < T; ++t) {
                auto & result = a.control[t].result;
                result.barriers = generation-a.pos*BARRIER_STRIDE;
                result.ticket = ticket;
            }
            return;
        }
        if (tid() < WAVE) {
            ref_choice best[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                best[t] = {-INFINITY, VOCAB};
                for (int w = tid(); w < size()/WAVE; w += WAVE) {
                    const int i = p.selected[t*(size()/WAVE)+w];
                    if (i < LOCAL_VOCAB) best[t] = better(best[t], {p.logits[t*LOCAL_VOCAB+i], a.rank*LOCAL_VOCAB+i});
                }
                for (int d = WAVE/2; d; d /= 2)
                    best[t] = better(best[t], {__shfl_xor(best[t].score,d), __shfl_xor(best[t].id,d)});
            }
            if (!tid()) {
                head_hop<1>(best);
                if constexpr (QZ_NC == 4) head_hop<2>(best);
                for (int t = 0; t < T; ++t) {
                    auto & result = a.control[t].result;
                    result.winner = best[t];
                    result.barriers = generation-a.pos*BARRIER_STRIDE;
                    result.ticket = ticket;
                }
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
    __shared__ cycle_input sm[1];
    cycle_grid<> g{a, row, sm, a.pos*BARRIER_STRIDE, a.ticket};
    g.embed(a.id);
    for (int i = 0; i < NL; ++i) g.block(i);
    g.head();
#ifdef QZ_M5_CYCLE_PROFILE
    if (!g.tid()) cycle_times.end = __builtin_amdgcn_s_memrealtime();
#endif
}

inline cycle_args cycle_arguments(ref_engine & e, int c, int id, int pos, bool trace, bool sampled) {
    auto & k = e.card[c];
    return {{k.cycle_rows, k.exchange, k.scores, k.index_scores, k.logits, k.keep, k.index_ids, k.stripes, k.ties},
            k.device_layers, k.embedding, k.head, k.head_read, k.head_norm,
            cycle_links(e.link, c), k.control, c, id, pos, e.link.ticket,
            e.hp.rms_eps, e.hp.ln_eps, e.hp.ssm_decay_min, e.hp.expert_scale, trace, sampled};
}

// No work is enqueued until all grids have been sized.
// Never exceed the occupancy bound of the compiled kernel.
inline int launch_cycle(ref_engine & e, int id, int pos, bool trace, sampling * draws = nullptr) {
    if (pos < 0 || pos >= e.capacity || pos >= (1<<20))
        throw std::runtime_error("decode context exceeded");
    for (auto & k : e.card) if (!k.cycle_blocks) {
        k.on();
        int active;
        const int cu = qz_card_ncu(k.rank);
        ref_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, m5_cycle, CYCLE_THREADS, 0), "cycle residency");
        if (active < 1 || cu < std::max(LOCAL_Q, D/CYCLE_THREADS)) throw std::runtime_error("no resident Mistral5 decode grid");
        // One winning ID per wave in the idle indexer buffer.
        k.cycle_blocks = std::min(cu*std::min(active,2), INDEX_K/(CYCLE_THREADS/WAVE));
#ifdef QZ_M5_CYCLE_PROFILE
        if (k.cycle_blocks > cycle_profile::max_grid) throw std::runtime_error("cycle profiling grid too large");
#endif
    }
    e.resident_boundary(false);
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = e.card[c];
        k.on();
        cycle_args args = cycle_arguments(e,c,id,pos,trace,draws != nullptr);
        m5_cycle<<<k.cycle_blocks,CYCLE_THREADS,0,k.resident>>>(args);
        ref_check(hipGetLastError(), "m5_cycle");
        ++k.cycle_launches;
    }
    e.resident_boundary(true);
    cycle_result out[QZ_NC];
    const unsigned expected = 101u + ((QZ_NC == 2 && pos + 1 >= 2 * INDEX_K) ? unsigned(MQA_LAYERS) : 0u);
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = e.card[c];
        k.on();
        ref_check(hipMemcpy(out+c, &k.control->result, sizeof(cycle_result), hipMemcpyDeviceToHost), "cycle result");
        if (out[c].error[1]) throw std::runtime_error("cycle exchange timeout on rank " + std::to_string(c) +
            " at ticket " + std::to_string(unsigned(out[c].error[3])));
        if (out[c].barriers >= BARRIER_STRIDE || out[c].ticket != e.link.ticket+expected)
            throw std::runtime_error("unexpected cycle barrier or exchange count");
#ifdef QZ_M5_CYCLE_PROFILE
        report_cycle(c, pos, k.cycle_blocks, out[c].barriers, "cycle");
#endif
    }
    if (draws) {
        e.link.ticket = out[0].ticket;
        return draws->pick(e, pos+1);
    }
    for (int c = 1; c < QZ_NC; ++c)
        if (memcmp(&out[0].winner, &out[c].winner, sizeof(ref_choice)) || unsigned(out[c].winner.id) >= VOCAB)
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
    } saved[QZ_NC];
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

    int run(ref_engine & e, int id, int position, int row, sampling * draws) {
        pos = position;
        trace.resize(QZ_NC*NL*HC*D);
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            auto & s = saved[c];
            k.on();
            s.state = read(k.state, GDP_LAYERS*sizeof(*k.state));
            s.history = read(k.history, GDP_LAYERS*sizeof(*k.history));
            s.ties = read(k.ties, NL*sizeof(*k.ties));
        }
        const int expected = e.token(id, pos, row, 1, trace.data());
        for (int c = 0; c < QZ_NC; ++c) {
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
        const int next = launch_cycle(e, id, pos, true, draws);
        int gdp_slot[QZ_NC] = {};
        for (int i = 0; i <= NL; ++i) for (int c = 0; c < QZ_NC; ++c) {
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
            compare(i, c, "streams", k.cycle_rows[i+1].streams, trace.data()+(i*QZ_NC+c)*HC*D, HC*D*sizeof(float));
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
        if (!draws && next != expected) throw std::runtime_error("MSCHK greedy ID mismatch at pos " + std::to_string(pos));
        return next;
    }
};

inline int decode_token(ref_engine & e, int id, int pos, int row, sampling * draws) {
    if (qz_env_on("QZ_M5_MSCHK") || !e.tap_dir.empty())
        return cycle_check{}.run(e, id, pos, row, draws);
    return launch_cycle(e, id, pos, false, draws);
}
