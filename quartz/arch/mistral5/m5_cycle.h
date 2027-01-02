// Greedy decode and multi-row verification. Included in namespace m5 after prefill.
#pragma once
#pragma clang fp contract(off)

constexpr int CYCLE_THREADS = 256, BARRIER_STRIDE = 2048;
#include "m5_decode_gemv.h"
#include "m5_index.h"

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
        uint64_t bytes;
        phase kind;
    } points[BARRIER_STRIDE];
    uint64_t begin, end;
};
__device__ cycle_profile cycle_times, draft_times;

// Opt in at compile time, then choose a zero-based token position range
// with QZ_M5_PROFILE_POS [.. QZ_M5_PROFILE_END]. Set QZ_M5_PROFILE_DETAIL=1
// for per-barrier work, spread, release latency, bytes, GB/s, and phase summary.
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
    uint64_t rel_ticks[int(phase::count)] = {}, pbytes[int(phase::count)] = {};
    int pbars[int(phase::count)] = {};
    for (int i = 0; i < n; ++i) {
        const auto & s = p->points[i];
        const auto mm = std::minmax_element(s.arrive, s.arrive+blocks);
        const auto first = *mm.first, last = *mm.second;
        if (last < prev || last > s.release || unsigned(s.kind) >= unsigned(phase::count))
            throw std::runtime_error("invalid cycle timestamp");
        const uint64_t wt = last-prev, rt = s.release-last;
        ticks[int(s.kind)] += wt;
        rel_ticks[int(s.kind)] += rt;
        pbytes[int(s.kind)] += s.bytes;
        pbars[int(s.kind)] += 1;
        barrier += rt;
        if (detail) {
            const double w_us = us*wt;
            const double gbps = w_us > 0.0 ? double(s.bytes) / (w_us * 1e3) : 0.0;
            // The four latest blocks, and the work time without them. A large
            // gap means that a few blocks hold up the whole grid.
            int late[cycle_profile::max_grid];
            for (int b = 0; b < blocks; ++b) late[b] = b;
            std::partial_sort(late, late+5, late+blocks, [&](int x, int y) { return s.arrive[x] > s.arrive[y]; });
            fprintf(stderr, "m5 %s detail rank=%d pos=%d bar=%d phase=%s work=%.2f spread=%.2f release=%.2f bytes=%llu gbps=%.1f rest=%.2f late=%d,%d,%d,%d\n",
                    kind, rank, pos, i, names[int(s.kind)], w_us, us*(last-first), us*rt,
                    (unsigned long long)s.bytes, gbps, us*(int64_t(s.arrive[late[4]])-int64_t(prev)), late[0], late[1], late[2], late[3]);
        }
        prev = s.release;
    }
    ticks[int(phase::head)] += p->end-prev;
    if (detail) {
        fprintf(stderr, "m5 %s detail rank=%d pos=%d bar=%d phase=head work=%.2f spread=0.00 release=0.00 bytes=0 gbps=0.0\n",
                kind, rank, pos, n, us*(p->end-prev));
        uint64_t tot_bytes = 0;
        for (int i = 0; i < int(phase::count); ++i) {
            tot_bytes += pbytes[i];
            if (!pbars[i] && !ticks[i]) continue;
            const double w_us = us*ticks[i];
            const double gbps = w_us > 0.0 ? double(pbytes[i]) / (w_us * 1e3) : 0.0;
            fprintf(stderr, "m5 %s phase rank=%d pos=%d phase=%-8s bars=%3d work_ms=%.3f rel_ms=%.3f MB=%.2f gbps=%.1f\n",
                    kind, rank, pos, names[i], pbars[i], w_us*1e-3, us*rel_ticks[i]*1e-3, double(pbytes[i])*1e-6, gbps);
        }
        const double tot_w = us*(p->end-p->begin - barrier);
        fprintf(stderr, "m5 %s phase rank=%d pos=%d phase=%-8s bars=%3d work_ms=%.3f rel_ms=%.3f MB=%.2f gbps=%.1f\n",
                kind, rank, pos, "TOTAL", n, tot_w*1e-3, us*barrier*1e-3, double(tot_bytes)*1e-6,
                tot_w > 0.0 ? double(tot_bytes)/(tot_w*1e3) : 0.0);
    }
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
    int rank, id, pos, ctx;
    unsigned ticket;
    float rms, ln, minimum, expert_scale;
    bool trace, sampled;
};

struct cycle_flags {
    unsigned * xflag_mine, * peer;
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

constexpr int FLASH_Q = 8; // heads one flash task scores

template<int T>
struct flash_sm {
    __half buf[FLASH_TP * HD];       // 16,384 B: XOR-swizzled K tile, reused for paired V tile
    __half pw[FLASH_Q * FLASH_TP];   // <= 512 B: FP16 online softmax probabilities
    float ws[FLASH_MAX_SPLITS + 3];  // 140 B: combine weights, 1/L, maximum, L
    uint16_t own[KV_NC > 1 ? T : 1][KV_NC > 1 ? INDEX_K : 2]; // selected entries on this card
};

template<int T>
union alignas(16) cycle_shared {
    cycle_input sm[T];
    flash_sm<T> fl;
};

template<int T = 1>
struct cycle_grid {
    static_assert(T == 1 || T == 2);
    const cycle_args & a;
    const cycle_row & p;
    cycle_shared<T> & sh;
    int generation;
    unsigned ticket;
    bool draft = false;
    verify_storage verify = {};
    int tx = threadIdx.x, bx = blockIdx.x;

    __device__ int tid() const { return bx*CYCLE_THREADS+tx; }
    __device__ int size() const { return gridDim.x*CYCLE_THREADS; }
    static __device__ __forceinline__ uint64_t q8_bytes(int rows, int cols) {
        return uint64_t(rows) * (uint64_t(cols) + uint64_t(cols / 32) * 2ull);
    }
    static __device__ __forceinline__ uint64_t mx_bytes(int experts, int rows, int cols) {
        return uint64_t(experts) * uint64_t(rows) * (uint64_t(cols / 2) + uint64_t(cols / 32));
    }

    __device__ __forceinline__ void bar([[maybe_unused]] phase kind = phase::dense,
                                        [[maybe_unused]] uint64_t bytes = 0) {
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
            stamp.bytes = bytes;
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
    // The split-cache join has its own flags, one per part of a head. A
    // block that merges a head waits only for that part.
    template<int Hop>
    __device__ __forceinline__ cycle_flags make_flags(bool heads) const {
        const auto path = a.links.path[Hop-1];
        auto flag = [&](pair_inbox * side) {
            auto & s = side->slot[ticket&1];
            if (heads) return draft ? s.draft_kv : s.verify_kv;
            return draft ? &s.draft_ready : &s.verify_ready[0];
        };
        // Each hop already identifies its peer. Indexing a local array by
        // peer_k here forces private memory accesses in the persistent kernels.
        return {flag(path.mine), flag(path.peer), a.control[0].result.error};
    }

    template<int Hop>
    __device__ __forceinline__ void send_flag(int slot_idx, bool heads = false) const {
        const auto f = make_flags<Hop>(heads);
        __threadfence_system();
        qz_xflag_release(a.rank, peer_k(a.rank, Hop), f.peer, ticket, slot_idx);
    }

    template<int Hop>
    __device__ __forceinline__ void wait_flag(int slot_idx, bool heads = false) const {
        const auto f = make_flags<Hop>(heads);
        qz_xwait_slot(f, ticket, slot_idx);
    }

    // This lane's value of a partial head, with the head's maximum and sum.
    struct head_part { float x, m, l; };

    // Part k of row t, head h, in the slot of one hop.
    __device__ __forceinline__ int head_at(int k, int t) const {
        return (draft ? SMALL_SUM-2*D : 0) + (k*T + t)*PART;
    }

    template<int Hop>
    __device__ __forceinline__ void push_head(int k, int t, int h, head_part v) const {
        float * dst = a.links.path[Hop-1].peer->slot[ticket&1].data + head_at(k, t);
        QZ_XCK(qz_xck_store(a.rank, peer_k(a.rank,Hop), Hop == 1 ? XS_PUSH : XS_HOP2));
        dst[h*HD+tx] = v.x;
        if (tx < 2) dst[LOCAL_Q*HD+2*h+tx] = tx ? v.l : v.m;
        __threadfence_system();
        QZ_XCK(qz_xck_end(a.rank));
        __syncthreads();
        if (!tx) send_flag<Hop>((k*T+t)*LOCAL_Q+h, true);
    }

    template<int Hop>
    __device__ __forceinline__ head_part join_head(int k, int t, int h, head_part v) const {
        if (!tx) wait_flag<Hop>((k*T+t)*LOCAL_Q+h, true);
        __syncthreads();
        const float * src = a.links.path[Hop-1].mine->slot[ticket&1].data + head_at(k, t);
        const int meta = LOCAL_Q*HD+2*h;
        const float y = __builtin_nontemporal_load(src+h*HD+tx);
        const float m = __builtin_nontemporal_load(src+meta), n = __builtin_nontemporal_load(src+meta+1);
        const bool r = a.rank & Hop;
        const kv_weights w(r ? m : v.m, r ? n : v.l, r ? v.m : m, r ? v.l : n, -1e30f, m5_exp2_f32);
        return {r ? w(y, v.x) : w(v.x, y), w.m, w.sum};
    }

    template<int Hop>
    __device__ __forceinline__ void signal(int block) const {
        send_flag<Hop>(block);
        wait_flag<Hop>(block);
    }

    // Per-row push + per-row flag (modeled on Qwen4's exch_sum_t): block t sends all
    // floats of row t in one coalesced float4 burst and sets verify_ready[t]. Combine
    // blocks for row t wait only on verify_ready[t]. When with_routed is true, merges
    // the independent D (attn/GDP) and LATENT (routed experts) exchanges into one.
    template<int Hop>
    __device__ __forceinline__ void exchange_hop(int n, const ref_hc * hc, bool add_latent = false, bool with_routed = false) {
        static_assert(order::cpu<order::cross_card, order::hc_write>);
        static_assert(CYCLE_THREADS == 256 && D%256 == 0 && LATENT%256 == 0);
        static_assert(SMALL_SUM >= T*(D+LATENT) && 2*D >= D+LATENT);
        const auto path = a.links.path[Hop-1];
        const int s = ticket&1;
        const int offset = draft ? SMALL_SUM-2*D : 0;
        const int total_n = with_routed ? (n + LATENT) : n;
        // The first of two hops sums into update, never in place: another
        // block may still be pushing the row. The second hop pushes that sum.
        static_assert(QZ_NC == 2 || sizeof(p.x->update) >= (D+LATENT)*sizeof(float));
        auto routed_sum = [&](int t, int lj) {
            const auto & x = p.b[t];
            float sum = 0.f;
            #pragma unroll
            for (int r = 0; r < USED; ++r)
                sum = fmaf(x.exp_down[r*LATENT+lj], x.scaled_weight[r], sum);
            return sum;
        };
        if (bx < T) {
            const int t = bx;
            float * dst = path.peer->slot[s].data + offset + t*total_n;
            for (int j = 4*tx; j < n; j += 4*CYCLE_THREADS) {
                QZ_XCK(qz_xck_store(a.rank, peer_k(a.rank,Hop), Hop == 1 ? XS_PUSH : XS_HOP2));
                if (Hop == 1 && add_latent) {
                    float4 a4, b4;
                    __builtin_memcpy(&a4, p.x[t].part+j, sizeof(float4));
                    __builtin_memcpy(&b4, p.b[t].latent_part+j, sizeof(float4));
                    float4 sum4{a4.x+b4.x, a4.y+b4.y, a4.z+b4.z, a4.w+b4.w};
                    __builtin_memcpy(dst+j, &sum4, sizeof(float4));
                } else {
                    __builtin_memcpy(dst+j, (Hop == 1 ? p.x[t].part : p.x[t].update)+j, sizeof(float4));
                }
            }
            if (with_routed) {
                for (int j = 4*tx; j < LATENT; j += 4*CYCLE_THREADS) {
                    QZ_XCK(qz_xck_store(a.rank, peer_k(a.rank,Hop), Hop == 1 ? XS_PUSH : XS_HOP2));
                    if constexpr (Hop == 1) {
                        float4 v{routed_sum(t,j), routed_sum(t,j+1), routed_sum(t,j+2), routed_sum(t,j+3)};
                        __builtin_memcpy(dst+n+j, &v, sizeof(float4));
                    } else {
                        __builtin_memcpy(dst+n+j, p.x[t].update+n+j, sizeof(float4));
                    }
                }
            }
            __threadfence_system();
            QZ_XCK(qz_xck_end(a.rank));
            __syncthreads();
            if (!tx) send_flag<Hop>(t);
            __syncthreads();
        }
        const int n_slices = total_n / CYCLE_THREADS;
        for (int idx = bx; idx < T*n_slices; idx += gridDim.x) {
            const int t = idx % T;
            const int sl = idx / T;
            const int j = sl*CYCLE_THREADS + tx;
            if (!tx) wait_flag<Hop>(t);
            __syncthreads();
            const float * src = path.mine->slot[s].data + offset + t*total_n;
            if (j < n) {
                const float x = (Hop == 1 && add_latent) ? (p.x[t].part[j] + p.b[t].latent_part[j])
                                                     : Hop == 1 ? p.x[t].part[j] : p.x[t].update[j];
                const float z = __builtin_nontemporal_load(src+j);
                const float y = (a.rank & Hop) ? __fadd_rn(z,x) : __fadd_rn(x,z);
                if constexpr (Hop*2 < QZ_NC) p.x[t].update[j] = y;
                else if (!hc) p.b[t].streams[j] += y;
                else {
                    float old[HC];
                    for (int k = 0; k < HC; ++k) old[k] = p.b[t].streams[k*D+j];
                    for (int k = 0; k < HC; ++k) {
                        float v = 0;
                        for (int h = 0; h < HC; ++h) v = fmaf(hc->mix[k*HC+h], old[h], v);
                        p.b[t].streams[k*D+j] = v + hc->write[k]*y;
                    }
                }
            } else {
                const int lj = j - n;
                const float x = (Hop == 1) ? routed_sum(t, lj) : p.x[t].update[j];
                const float z = __builtin_nontemporal_load(src+j);
                const float y = (a.rank & Hop) ? __fadd_rn(z,x) : __fadd_rn(x,z);
                if constexpr (Hop*2 < QZ_NC) p.x[t].update[j] = y;
                else p.b[t].latent[lj] = y;
            }
        }
        // Finish all slices before switching peers or reusing the source.
        bar(phase::exchange, uint64_t(T) * (uint64_t(total_n) * 12ull + uint64_t(hc ? HC * D * 8 : D * 8)));
    }

    __device__ __forceinline__ void exchange(int n, const ref_hc * hc, bool add_latent = false, bool with_routed = false) {
        ++ticket;
        exchange_hop<1>(n, hc, add_latent, with_routed);
        if constexpr (QZ_NC == 4) exchange_hop<2>(n, hc, false, with_routed);
    }

    // One wave owns one norm. Fixed-order wave-strided FP64 tree + XOR 32..1.
    __device__ __forceinline__ void norm(float * x, int n, float eps, float gain, bool weighted) const {
        static_assert(order::decode_norm == order::kind::tree_f64);
        const int lane = tx%WAVE;
        double sum = 0.0;
        for (int j = lane; j < n; j += WAVE) sum += double(x[j]*x[j]);
        for (int d = WAVE/2; d; d /= 2) sum += __shfl_xor(sum, d, WAVE);
        const float scale = 1.f/sqrtf(float(sum/n) + (weighted ? eps : eps/n));
        for (int j = lane; j < n; j += WAVE)
            x[j] = (x[j]*scale) * gain;
    }

    __device__ __forceinline__ double bsum(double sum) const {
        static_assert(order::decode_rms == order::kind::tree_f64 &&
                      CYCLE_THREADS == order::decode_rms_threads && CYCLE_THREADS == 4*WAVE);
        __shared__ double part[4];
        for (int d = WAVE/2; d; d /= 2) sum += __shfl_xor(sum, d, WAVE);
        __syncthreads();
        if (!(tx%WAVE)) part[tx/WAVE] = sum;
        __syncthreads();
        return (part[0]+part[2])+(part[1]+part[3]);
    }

    __device__ __forceinline__ float rms(double sum, int n) const {
        return 1.f/sqrtf(float(bsum(sum)/n) + a.rms);
    }

    typedef float vec4 __attribute__((ext_vector_type(4)));
    typedef const vec4 __attribute__((address_space(1))) global4;
    typedef const float __attribute__((address_space(1))) global_float;

    static constexpr int stripes = D/(4*CYCLE_THREADS);
    __device__ __forceinline__ void hc_read_row(int t, const float * w, const float * gain, float * dst,
                                                bool pack_input, float * hidden_dst, bool shortcut, int stripe) {
        static_assert(order::cpu<order::hc_read> && order::decode_rms == order::kind::tree_f64);
        static_assert(D % (4 * CYCLE_THREADS) == 0 && D * sizeof(float) <= sizeof(sh.fl.buf));
        float * out = cycle_at(dst, t);
        float * tmp = scratch();
        float wk[HC];
        #pragma unroll
        for (int k = 0; k < HC; ++k) wk[k] = w[k];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < D / (4 * CYCLE_THREADS); ++i) {
            const int j = (i * CYCLE_THREADS + tx) * 4;
            float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f;
            #pragma unroll
            for (int k = 0; k < HC; ++k) {
                const auto s4 = *(global4 *)(p.b[t].streams + k * D + j);
                x0 = fmaf(wk[k], s4.x, x0);
                x1 = fmaf(wk[k], s4.y, x1);
                x2 = fmaf(wk[k], s4.z, x2);
                x3 = fmaf(wk[k], s4.w, x3);
            }
            *reinterpret_cast<float4 *>(tmp + j) = make_float4(x0, x1, x2, x3);
        }
        __syncthreads();
        double sum = 0.0;
        #pragma unroll
        for (int i = 0; i < D/CYCLE_THREADS; ++i) {
            const float x = tmp[i*CYCLE_THREADS + tx];
            sum += double(x*x);
        }
        const float inv = rms(sum, D);
        // Repeat the same tree in every stripe. Only the independent
        // output and Q8 groups are partitioned across workgroups.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = (4*stripe+i)*CYCLE_THREADS+tx;
            const float v = (tmp[j]*inv)*((global_float *)gain)[j];
            out[j] = v;
            if (hidden_dst) hidden_dst[j] = v;
            if (pack_input) {
                const float hi = qz_amax32(fabsf(v));
                auto & q = shortcut ? p.b[t].exp_input[0] : p.b[t].input;
                if (!(j%32)) q.scales[j/32] = __half2float(__float2half_rn(hi/127.f));
                q.values[j] = int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
            }
        }
    }

    __device__ __forceinline__ void read(const float * w, const float * gain, float * dst,
                                         phase kind = phase::dense, bool pack_input = false, bool save_hidden = false,
                                         uint64_t extra_bytes = 0, bool tail_blocks = false) {
        const int r_bx = tail_blocks ? (bx - (int(gridDim.x) - T*stripes)) : bx;
        if (r_bx >= 0 && r_bx < T*stripes)
            hc_read_row(r_bx%T, w, gain, dst, pack_input,
                        (save_hidden && T > 1) ? verify.hidden + (r_bx%T)*D : nullptr, false, r_bx/T);
        bar(kind, extra_bytes + uint64_t(T) * (uint64_t(HC * D) * 4ull + uint64_t(D) * 8ull + (pack_input ? uint64_t(D + D/8) : 0ull)));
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
        bar(kind, uint64_t(T) * uint64_t(span) * 5ull);
    }

    template<int K>
    __device__ __forceinline__ void project(q8_matrix w, float * out, size_t stride = sizeof(cycle_activations)) {
        cycle_stage<K>(sh.sm, p.b, tx);
        cycle_project<K>(sh.sm, w, out, stride, nullptr, tx, bx);
    }

    // Vectorized BF16 router projection (order::decode_router_dot = kind::tree32_f32):
    // 32 lanes per expert, 12 iterations of 16-byte uint4 (8 BF16s) + 2x float4 x,
    // XOR 16..1 reduction, fused sigmoid.
    __device__ __forceinline__ void router_proj(const uint16_t * __restrict__ w, const float * __restrict__ x,
                                                float * __restrict__ out) const {
        static_assert(order::decode_router_dot == order::kind::tree32_f32 && D % 256 == 0);
        const int lane = tid() & 31;
        for (int row = ((int(gridDim.x)-1-bx)*CYCLE_THREADS + tx) >> 5; row < NE; row += size() >> 5) {
            const uint16_t * __restrict__ wr = w + size_t(row) * D;
            float sum[T] = {};
            // Queue independent HBM loads before consuming any of them.
            // Keep the 8 FMAs in each lane and the lane tree in R1 order.
            constexpr int batch = 2;
            static_assert(D % (batch * 256) == 0);
            #pragma unroll 1
            for (int base = 0; base < D; base += batch * 256) {
                qz_v4u weights[batch];
                vec4 input[batch][T][2];
                #pragma unroll
                for (int i = 0; i < batch; ++i) {
                    const int off = base + i * 256 + lane * 8;
                    weights[i] = *((qz_gu4 *)(wr + off));
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const auto * xt = (global4 *)(cycle_at(x, t) + off);
                        input[i][t][0] = xt[0];
                        input[i][t][1] = xt[1];
                    }
                }
                asm volatile("" ::: "memory");
                #pragma unroll
                for (int i = 0; i < batch; ++i) {
                    const qz_v4u w4 = weights[i];
                    const float w0 = __uint_as_float((w4.x & 0xffffu) << 16);
                    const float w1 = __uint_as_float(w4.x & 0xffff0000u);
                    const float w2 = __uint_as_float((w4.y & 0xffffu) << 16);
                    const float w3 = __uint_as_float(w4.y & 0xffff0000u);
                    const float w4f = __uint_as_float((w4.z & 0xffffu) << 16);
                    const float w5 = __uint_as_float(w4.z & 0xffff0000u);
                    const float w6 = __uint_as_float((w4.w & 0xffffu) << 16);
                    const float w7 = __uint_as_float(w4.w & 0xffff0000u);
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const vec4 x0 = input[i][t][0], x1 = input[i][t][1];
                        float s = sum[t];
                        s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
                        s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                        s = fmaf(w4f, x1.x, s); s = fmaf(w5, x1.y, s);
                        s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                        sum[t] = s;
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float s = sum[t];
                // Preserve the router's XOR 16,8,4,2,1 reduction.
                s += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(s), 0x401F));
                s += qz_dpp<0x128>(s);
                s += qz_dpp<0x124>(s);
                s += qz_dpp<0x4E>(s);
                s += qz_dpp<0xB1>(s);
                if (!lane) cycle_at(out, t)[row] = 1.f / (1.f + ref_scalar_exp(-s));
            }
        }
    }

    // The pre-mixer shortcut is independent of both mixer results. Use
    // the high blocks during conv / layer norm for the router and the
    // spare waves during output normalization for latent_down. The first
    // expert pack is idle until after the up projection.
    __device__ __forceinline__ uint64_t early_router(const ref_layer & l) {
        if (!l.router) return 0;
        if (int(gridDim.x)-1-bx < NE/(CYCLE_THREADS/32))
            router_proj(l.router, p.b->routed, p.b->prob);
        return uint64_t(NE) * D * sizeof(*l.router) + uint64_t(T * NE) * 4ull;
    }

    __device__ __forceinline__ uint64_t early_latent(const ref_layer & l, int busy) {
        if (!l.router) return 0;
        const int first = int(gridDim.x) >= busy + 32 ? busy : 0;
        if (bx >= first) {
            cycle_stage<D, true>(sh.sm, p.b, tx);
            cycle_project<D>(sh.sm, l.latent_down, p.b->latent, sizeof(cycle_activations),
                             nullptr, tx, bx - first, gridDim.x - first);
        }
        return q8_bytes(l.latent_down.rows, D) + uint64_t(T * LATENT) * 4ull;
    }

    // One wave per index head and verification row pair. The 32
    // lanes keep the same strided FMA order as ref_f32_project.
    __device__ __forceinline__ void index_project(const ref_layer & l) const {
        static_assert(order::cpu<order::index_proj> && IDX_HEADS*WAVE == CYCLE_THREADS);
        const int row = tx/WAVE, lane = tx%WAVE;
        if (lane >= 32) return;
        float sum[T] = {};
        const auto * w = (global_float *)(l.index_proj + row*D);
        #pragma unroll 1
        for (int base = 0; base < D; base += 256) {
            float ww[8], xx[T][8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = base + u*32 + lane;
                ww[u] = w[i];
                for (int t = 0; t < T; ++t) xx[t][u] = ((global_float *)p.b[t].xn)[i];
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int u = 0; u < 8; ++u)
                for (int t = 0; t < T; ++t) sum[t] = fmaf(ww[u], xx[t][u], sum[t]);
        }
        for (int t = 0; t < T; ++t) {
            const float v = ref_f32_dot_sum(sum[t]);
            if (!lane) p.b[t].index_weight[row] = v*(1.f/sqrtf(float(IDX_DIM*IDX_HEADS)));
        }
    }

    __device__ __forceinline__ void gdp(const ref_layer & l) {
        static_assert(order::cpu<order::conv, order::state_dot>);
        cycle_stage<D>(sh.sm, p.b, tx);
        // Unified dispatch across all 6 projections (q, k, v, alpha, beta, gate)
        // so waves never idle on per-matrix tail remainders.
        {
            const int lane = tx % WAVE;
            const int wave = __builtin_amdgcn_readfirstlane(tx / WAVE);
            const int first = bx * (CYCLE_THREADS / WAVE) + wave;
            const int waves = gridDim.x * (CYCLE_THREADS / WAVE);
            const int o0 = l.q.rows;
            const int o1 = o0 + l.k.rows;
            const int o2 = o1 + l.v.rows;
            const int o3 = o2 + l.alpha.rows;
            const int o4 = o3 + l.beta.rows;
            const int total = o4 + l.gate.rows;
            auto select = [&](int idx, q8_matrix & w, int & row) {
                if (idx < o0)      { w = l.q;     row = idx; }
                else if (idx < o1) { w = l.k;     row = idx - o0; }
                else if (idx < o2) { w = l.v;     row = idx - o1; }
                else if (idx < o3) { w = l.alpha; row = idx - o2; }
                else if (idx < o4) { w = l.beta;  row = idx - o3; }
                else               { w = l.gate;  row = idx - o4; }
            };
            auto store = [&](int t, int idx, float y) {
                auto & r = p.b[t];
                (idx < o2 ? r.qkv + idx : idx < o3 ? r.alpha + (idx-o2) :
                 idx < o4 ? r.beta + (idx-o3) : r.gate + (idx-o4))[0] = y;
            };
            cycle_rows<D>(sh.sm, first, total, waves, lane, select, store);
        }
        bar(phase::gdp, q8_bytes(l.q.rows + l.k.rows + l.v.rows + l.alpha.rows + l.beta.rows + l.gate.rows, D) +
                        uint64_t(T) * uint64_t(CHANNELS + HEADS + R*HEADS + VO) * 4ull);
        // Conv + SiLU fused with Q/K STATE=128 wave-norm in LDS (2 STATE slices per
        // 256-thread block, exact same FP64 XOR 32..1 order), with alpha/beta on an
        // idle block so all 4 scalars overlap with conv.
        static_assert(CYCLE_THREADS == 2 * STATE && STATE == 2 * WAVE && ((R + 1) * HEADS * STATE) % CYCLE_THREADS == 0);
        constexpr int conv_blocks = (CHANNELS + CYCLE_THREADS - 1) / CYCLE_THREADS;
        constexpr int qk_blocks = ((R + 1) * HEADS * STATE) / CYCLE_THREADS;
        if (bx < conv_blocks) {
            const int j = bx * CYCLE_THREADS + tx;
            if (j < CHANNELS) {
                float history[CONV-1], filter[CONV];
                for (int k = 0; k < CONV-1; ++k) history[k] = l.history[k*CHANNELS+j];
                for (int k = 0; k < CONV; ++k) filter[k] = l.conv[j*CONV+k];
                float * sm_mix = scratch();
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    auto & r = p.b[t];
                    float sum = 0;
                    for (int k = 0; k < CONV-1; ++k) sum += history[k]*filter[k];
                    sum += r.qkv[j]*filter[CONV-1];
                    const float m = sum/(1.f+ref_vec_exp(-sum));
                    if (bx < qk_blocks) sm_mix[t * CYCLE_THREADS + tx] = m;
                    else r.mixed[j] = m;
                    for (int k = 0; k < CONV-2; ++k) history[k] = history[k+1];
                    history[CONV-2] = r.qkv[j];
                    float * dst = t ? verify.rollback+verify_storage::ns+(l.history-verify.history) : l.history;
                    for (int k = 0; k < CONV-1; ++k) dst[k*CHANNELS+j] = history[k];
                }
            }
            if (bx < qk_blocks) {
                __syncthreads();
                float * sm_mix = scratch();
                const int w = tx / WAVE, wl = tx % WAVE;
                if (w < 2*T) {
                    const int t = w/2, slice = w%2;
                    float * sx = sm_mix + t * CYCLE_THREADS + slice * STATE;
                    norm(sx, STATE, 1e-6f, 1.f/sqrtf(float(STATE)), false);
                    float * gx = p.b[t].mixed + (bx * 2 + slice) * STATE;
                    gx[wl] = sx[wl];
                    gx[wl + WAVE] = sx[wl + WAVE];
                }
            }
        } else if (bx == conv_blocks) {
            for (int t = 0; t < T; ++t) {
                auto & r = p.b[t];
                if (tx < R*HEADS) r.beta[tx] = 1.f/(1.f+ref_scalar_exp(-r.beta[tx]));
                if (tx < HEADS) {
                    const int h = tx;
                    const float x = r.alpha[h]+l.dt[h];
                    float g = (x > 20.f ? x : ref_log1p(ref_scalar_exp(x)))*l.a[h];
                    if (a.minimum < 0) g = fmaxf(a.minimum, fminf(g, 0.f));
                    r.alpha[h] = ref_scalar_exp(g);
                }
            }
        }
        bar(phase::gdp, early_router(l) + uint64_t(CHANNELS) * uint64_t((CONV-1)*4 + CONV*4 + T*(8 + (CONV-1)*4)));

        // One 32-lane group owns a contiguous 128-float column [head][value][key].
        // Four live values per lane, same stride-32 FMA tree as R1, 100% coalesced.
        static_assert(STATE == 128);
        const int lane = tid()%32;
        for (int v = tid()/32; v < VO; v += size()/32) {
            const int h = v/V;
            float * col = l.state + v*STATE;
            // Issue every load first. The updates form one dependent chain,
            // and loads left between its stores would each wait in turn.
            float z[4], vec[T][R+1][4], mix[T][R], alpha[T], beta[T][R], gates[T];
            #pragma unroll
            for (int j = 0; j < 4; ++j) z[j] = qz_gp(col)[lane+32*j];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const auto & r = p.b[t];
                #pragma unroll
                for (int u = 0; u <= R; ++u)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        vec[t][u][j] = qz_gp(r.mixed)[(u == R ? 0 : u+1)*Q+h*STATE+lane+32*j];
                #pragma unroll
                for (int u = 0; u < R; ++u) {
                    mix[t][u] = qz_gp(r.mixed)[QK+u*VO+v];
                    beta[t][u] = qz_gp(r.beta)[u*HEADS+h];
                }
                alpha[t] = qz_gp(r.alpha)[h];
                gates[t] = qz_gp(r.gate)[v];
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                auto & r = p.b[t];
                for (int j = 0; j < 4; ++j) z[j] *= alpha[t];
                for (int u = 0; u <= R; ++u) {
                    float dot = 0;
                    for (int j = 0; j < 4; ++j) dot = fmaf(z[j], vec[t][u][j], dot);
                    // Match ref_f32_dot_sum's XOR 16,8,4,1,2 tree. After XOR 8
                    // the two halves of each DPP row agree, so rotating by 4
                    // gives the same partner value as XOR 4.
                    dot += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(dot), 0x401F));
                    dot += qz_dpp<0x128>(dot);
                    dot += qz_dpp<0x124>(dot);
                    dot += qz_dpp<0xB1>(dot);
                    dot += qz_dpp<0x4E>(dot);
                    if (u == R) {
                        if (!lane) {
                            const float gate = gates[t]/(1.f+ref_vec_exp(-gates[t]));
                            r.output[v] = (dot*(1.f/sqrtf(float(STATE))))*gate;
                        }
                    } else {
                        const float delta = (mix[t][u]-dot)*beta[t][u];
                        for (int j = 0; j < 4; ++j) z[j] = fmaf(vec[t][u][j], delta, z[j]);
                    }
                }
                float * dst = t ? verify.rollback+(col-verify.state) : col;
                for (int j = 0; j < 4; ++j) qz_gp(dst)[lane+32*j] = z[j];
            }
        }
        bar(phase::gdp, uint64_t(HEADS*STATE*V) * 4ull * uint64_t(1 + T) + uint64_t(T) * uint64_t(CHANNELS + 2*VO) * 4ull);
        // No inter-row dependence after the state update. A separate
        // wave per (row,head) keeps the norm, gain and Q8 input in VGPRs.
        static_assert(V == WAVE && V % 32 == 0 && order::decode_norm == order::kind::tree_f64);
        for (int h = tid()/WAVE; h < T*HEADS; h += size()/WAVE) {
            const int t = h / HEADS, j = (h % HEADS)*V + tx%WAVE;
            auto & b = p.b[t];
            const float x = b.output[j], gain = l.norm[j];
            double sum = double(x*x);
            for (int d = WAVE/2; d; d /= 2) sum += __shfl_xor(sum, d, WAVE);
            const float v = (x*(1.f/sqrtf(float(sum/V) + a.rms)))*gain;
            const float hi = qz_amax32(fabsf(v));
            if (!(j%32)) b.input.scales[j/32] = __half2float(__float2half_rn(hi/127.f));
            b.input.values[j] = int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
        }
        bar(phase::gdp, early_latent(l, (T*HEADS+3)/4) + uint64_t(T) * uint64_t(VO) * 9ull);
    }

    // Reuse flash_sm.buf (16 KB) as block-local scratch for radix hist and router bias.
    __device__ __forceinline__ float * scratch() const {
        return reinterpret_cast<float *>(sh.fl.buf);
    }

    // Parallel 4-wave stride-256 FP64 tree for mean and variance (order::decode_layer_norm).
    // Optionally fuses Q8_0 packing of the output into pack_dst.
    template<int N, int Stripes = 1>
    __device__ __forceinline__ void layer_norm(const float * x, float * y,
                                               const float * weight, const float * bias,
                                               q8_input * pack_dst = nullptr, int stripe = 0) const {
        static_assert(order::decode_layer_norm == order::kind::tree_f64);
        constexpr int steps = (N + CYCLE_THREADS - 1)/CYCLE_THREADS, part = steps/Stripes;
        static_assert(steps % Stripes == 0);
        // Every stripe repeats the same trees and writes its own share.
        const int first = stripe*part;
        float values[steps], gain[part], shift[part];
        // Issue every load first, or each would wait behind the stores.
        #pragma unroll
        for (int j = 0; j < steps; ++j) {
            const int i = tx + j*CYCLE_THREADS;
            values[j] = i < N ? qz_gp(x)[i] : 0.f;
        }
        #pragma unroll
        for (int j = 0; j < part; ++j) {
            const int i = tx + (first+j)*CYCLE_THREADS;
            gain[j] = i < N ? qz_gp(weight)[i] : 0.f;
            shift[j] = i < N ? qz_gp(bias)[i] : 0.f;
        }
        asm volatile("" ::: "memory");
        double sum = 0.0;
        #pragma unroll
        for (int j = 0; j < steps; ++j) sum += double(values[j]);
        const float mean = float(bsum(sum)) / N;
        double ss = 0.0;
        #pragma unroll
        for (int j = 0; j < steps; ++j) {
            const int i = tx + j*CYCLE_THREADS;
            if (i < N) {
                values[j] -= mean;
                ss += double(values[j]*values[j]);
            }
        }
        const float scale = 1.f / sqrtf(float(bsum(ss) / N) + a.ln);
        #pragma unroll
        for (int j = 0; j < part; ++j) {
            const int i = tx + (first+j)*CYCLE_THREADS;
            if (i >= N) continue;
            float value = values[j];
            #pragma unroll
            for (int s = 1; s < Stripes; ++s) if (stripe == s) value = values[s*part+j];
            const float out = (value * scale) * gain[j] + shift[j];
            y[i] = out;
            if (pack_dst) {
                const float hi = qz_amax32(fabsf(out));
                if (!(i % 32)) pack_dst->scales[i / 32] = __half2float(__float2half_rn(hi / 127.f));
                pack_dst->values[i] = int8_t(nearbyintf(out * (hi ? 127.f / hi : 0.f)));
            }
        }
    }

    // Emit ties in increasing position order. Each segment starts with
    // the exact output offset and tie budget left by earlier segments.
    template<bool WriteKeep = true>
    __device__ __forceinline__ void emit(int start, int n, const float * scores, int * selected, uint8_t * keep,
                                         unsigned cutoff, int ties, int count) const {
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
            if (live) selected[pos] = t;
            if constexpr (WriteKeep) if (t < n) keep[t] = live;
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
        static_assert(bins+2*256 <= 32*INDEX_K);
        const int j = tx, lane = j%WAVE, wave = j/WAVE;
        const int r = bx%T, group = bx/T;
        const int groups = (gridDim.x+T-1-r)/T;
        const int hi = (a.rank == QZ_NC-1 || !split) ? hi_0 + r : hi_0;
        const int span = (hi - lo + groups - 1)/groups;
        const int start = lo + span*group, end = min(start+span, hi);
        const float * scores = p.scores+r*(a.pos+T);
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
            unsigned sum = cycle_scan(count, lane);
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
        // Every lane participates. Broadcast the inclusive DPP total from
        // lane 63, keeping full-width counts even when all scores tie.
        auto wave_count = [](unsigned count) {
            return __builtin_amdgcn_readlane(dsa_scan64(count), WAVE-1);
        };
        int gt = 0, eq = 0;
        for (int i = start+j; i < end; i += CYCLE_THREADS) {
            const unsigned key = ref_index_key(scores[i]);
            gt += int(key > prefix);
            eq += int(key == prefix);
        }
        gt = wave_count(gt);
        eq = wave_count(eq);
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
        gt = wave_count(gt);
        eq = wave_count(eq);
        emit<WriteKeep>(start, end, scores, selection(r), mask(r), prefix, int(rank)-eq, gt+min(eq,int(rank)));
    }

    __device__ __forceinline__ void index(const ref_layer & l) {
        static_assert(order::decode_index == order::kind::dot2_f16 && LOCAL_Q >= T);
        static_assert(IDX_DIM == 128 && T * IDX_HEADS * IDX_DIM * sizeof(__half) <= sizeof(sh.sm));
        const int n = a.pos+T;
        const bool split = index_split(a.pos), last = a.rank == QZ_NC-1;
        const int lo = split ? (a.pos + 1) * a.rank / QZ_NC : 0;
        const int hi_max = split && !last ? (a.pos + 1) * (a.rank + 1) / QZ_NC : n;
        // Stage index_query[T][IDX_HEADS][IDX_DIM] as FP16 into idle sm[] LDS so each
        // 16-lane group loads one coalesced 256-byte key row once across all 4 heads.
        __half * sq = reinterpret_cast<__half *>(sh.sm);
        __syncthreads();
        for (int i = tx; i < T * IDX_HEADS * IDX_DIM; i += CYCLE_THREADS) {
            const int r = i / (IDX_HEADS * IDX_DIM);
            const int off = i % (IDX_HEADS * IDX_DIM);
            sq[i] = __float2half(p.b[r].index_query[off]);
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
        cycle_index_scan<T>(sq, iw, l.cache, lo, hi_max, n, p.scores, tx, bx, gridDim.x);
        bar(phase::mqa, uint64_t(hi_max - lo) * uint64_t(IDX_DIM * 2 + T * 4));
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
        // D1: each card selects its local top-INDEX_K from its own range.
        // Neighbouring ranges then merge pair by pair, which gives the
        // bit-identical global top-INDEX_K.
        select_range<false>(lo, last ? a.pos+1 : hi_max, true);
        bar(phase::mqa);
        ++ticket;
        index_hop<1>(n);
        if constexpr (QZ_NC == 4) index_hop<2>(n);
    }

    // Swap the best (score, pos) pairs with one peer and merge them.
    template<int Hop>
    __device__ __forceinline__ void index_hop(int n) {
        const int s = ticket & 1;
        const auto path = a.links.path[Hop-1];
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
                    QZ_XCK(qz_xck_store(a.rank, peer_k(a.rank,Hop), Hop == 1 ? XS_PUSH : XS_HOP2));
                    dst_s[i] = p.scores[r*n + pos];
                    dst_p[i] = pos;
                }
            }
            __threadfence_system();
            QZ_XCK(qz_xck_end(a.rank));
            __syncthreads();
            if (!tx) signal<Hop>(bx);
            __syncthreads();
        } else cycle_warm_code((bx - xblocks)*CYCLE_THREADS + tx);
        bar(phase::mqa);
        // The lower rank holds the lower positions. One workgroup merges each row.
        if (bx < T) {
            const float * peer = path.mine->slot[s].data + offset + bx * (2 * INDEX_K);
            cycle_index_merge<(Hop*2 < QZ_NC)>(p.scores + bx*n, selection(bx), peer, reinterpret_cast<const int *>(peer + INDEX_K),
                                               (a.rank & Hop) != 0, reinterpret_cast<unsigned *>(scratch()), tx);
        }
        bar(phase::mqa);
    }

    // Pair two 8-half rows (a & m0, b & m1) into 8 half2 values (a_i, b_i) for v_dot2_f32_f16.
    static __device__ __forceinline__ void flash_pair_store(uint4 a, uint4 b, unsigned m0, unsigned m1, __half * dst) {
        auto pair1 = [&](unsigned ax, unsigned bx, __half * out) {
            ax &= m0; bx &= m1;
            uint2 p;
            p.x = (ax & 0xffffu) | (bx << 16);
            p.y = (ax >> 16)     | (bx & 0xffff0000u);
            *(uint2 *)(out) = p;
        };
        pair1(a.x, b.x, dst);
        pair1(a.y, b.y, dst + 4);
        pair1(a.z, b.z, dst + 8);
        pair1(a.w, b.w, dst + 12);
    }

    // Qwen4-style split-K flash attention (order::decode_attention = kind::flash_f16).
    // Shared by m5_cycle (T=1), m5_verify<2> (T=2), and m5_draft (T=1), for both sparse
    // (2048 selected keys in ascending order) and dense (<= 2048 keys).
    // Split count and per-split tile range depend ONLY on row t's position (never on T
    // or gridDim.x), so every verify row is bit-identical to the 1-token decode step.
    // Combine fuses Q8_0 packing of b.heads into b.input and overlaps kv<true> restore.
    __device__ __forceinline__ void attention(const ref_layer & l, int layer) {
        static_assert(order::decode_attention == order::kind::flash_f16);
        static_assert(HD == 256 && CYCLE_THREADS == 256 && MQ % FLASH_Q == 0);
        constexpr float SC = 0.0625f * 1.4426950408889634f; // (1/sqrt(256)) * log2(e)
        constexpr float FBIG = -1e30f;
        auto & fl = sh.fl;

        float * partials = reinterpret_cast<float *>(p.stripes);
        constexpr int halves = MQ/FLASH_Q;
        int nsplits[T], count_r[T], ntiles_r[T];
        bool sparse_r[T];
        int total_tasks = 0, owned[T] = {};
        // With a split cache, list this card's share of each selection.
        // Splits cut that list, so they depend on the row alone.
        if constexpr (KV_NC > 1) if (a.pos+T > INDEX_K) {
            int * waves = reinterpret_cast<int *>(fl.buf);
            #pragma unroll
            for (int t = 0; t < T; ++t) if (a.pos+t+1 > INDEX_K) {
                __syncthreads();
                const kv_scan scan(l.cache, selection(t), tx);
                if (!(tx%WAVE)) waves[tx/WAVE] = scan.total;
                __syncthreads();
                int at = scan.at;
                #pragma unroll
                for (int w = 0; w < CYCLE_THREADS/WAVE; ++w) {
                    if (w < tx/WAVE) at += waves[w];
                    owned[t] += waves[w];
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (l.cache.owns(scan.id[j])) fl.own[t][at++] = uint16_t(8*tx+j);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int n = a.pos + t + 1;
            sparse_r[t] = n > INDEX_K;
            count_r[t] = KV_NC > 1 ? (sparse_r[t] ? owned[t] : l.cache.owned(n)) : sparse_r[t] ? INDEX_K : n;
            ntiles_r[t] = (count_r[t] + FLASH_TP - 1) / FLASH_TP;
            nsplits[t] = (ntiles_r[t] + FLASH_TILES_PER_SPLIT - 1) / FLASH_TILES_PER_SPLIT;
            total_tasks += halves*nsplits[t];
        }

        #pragma unroll 1
        for (int task = bx; task < total_tasks; task += gridDim.x) {
            const int t = (T == 2 && task >= halves*nsplits[0]) ? 1 : 0;
            const int local = t ? (task - halves*nsplits[0]) : task;
            const int sp = local/halves, h0 = local%halves*FLASH_Q;
            const int count = count_r[t];
            const int ntiles = ntiles_r[t];
            const bool sparse = sparse_r[t];
            const int * sel = selection(t);
            const int tl0 = sp * FLASH_TILES_PER_SPLIT;
            const int tl1 = min(ntiles, tl0 + FLASH_TILES_PER_SPLIT);

            float m_run = FBIG, l_ln = 0.f;
            float ac[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            uint4 r0, r1, r2, r3;
            auto place = [&](int ki) {
                if constexpr (KV_NC > 1) return l.cache.row(sparse ? sel[fl.own[t][ki]] : l.cache.nth(ki));
                else return l.cache.phys(sparse ? sel[ki] : ki);
            };
            auto load_k = [&](int tl) {
                const int kp = tx >> 3, kc = tx & 7;
                const int ki = min(tl * FLASH_TP + kp, count - 1);
                const int phys = place(ki);
                const __half * src = &l.cache.key[phys][kc * 8];
                r0 = *(const uint4 *)(src);
                r1 = *(const uint4 *)(src + 64);
                r2 = *(const uint4 *)(src + 128);
                r3 = *(const uint4 *)(src + 192);
            };
            auto store_k = [&]() {
                const int kp = tx >> 3, kc = tx & 7;
                __half * dst = fl.buf + kp * HD;
                const int x = kp & 7;
                *(uint4 *)(dst + (((kc +  0) ^ x) * 8)) = r0;
                *(uint4 *)(dst + (((kc +  8) ^ x) * 8)) = r1;
                *(uint4 *)(dst + (((kc + 16) ^ x) * 8)) = r2;
                *(uint4 *)(dst + (((kc + 24) ^ x) * 8)) = r3;
            };
            auto load_v = [&](int tl) {
                const int vk = tx >> 4, vc = tx & 15;
                const int p0 = tl * FLASH_TP + 2 * vk;
                {
                    const int ki0 = min(p0, count - 1);
                    const __half * s0 = &l.cache.value[place(ki0)][vc * 8];
                    r0 = *(const uint4 *)(s0);
                    r2 = *(const uint4 *)(s0 + 128);
                }
                {
                    const int ki1 = min(p0 + 1, count - 1);
                    const __half * s1 = &l.cache.value[place(ki1)][vc * 8];
                    r1 = *(const uint4 *)(s1);
                    r3 = *(const uint4 *)(s1 + 128);
                }
            };
            auto store_v = [&](int tl) {
                const int vk = tx >> 4, vc = tx & 15;
                const int p0 = tl * FLASH_TP + 2 * vk;
                const unsigned m0 = p0 < count ? ~0u : 0u;
                const unsigned m1 = (p0 + 1) < count ? ~0u : 0u;
                __half * dst = fl.buf + ((vk * HD + vc * 8) * 2);
                flash_pair_store(r0, r1, m0, m1, dst);
                flash_pair_store(r2, r3, m0, m1, dst + 128 * 2);
            };

            load_k(tl0);
            #pragma unroll 1
            for (int tl = tl0; tl < tl1; ++tl) {
                __syncthreads();
                store_k();
                __syncthreads();
                load_v(tl);

                const int sw = tx >> 5, lane = tx & 31;
                const bool h_act = sw < FLASH_Q;
                const int h = h_act ? sw : 0;

                // QK via v_dot2_f32_f16 from XOR-swizzled FP16 K LDS tile and L1-cached query.
                float s0 = 0.f, s1 = 0.f;
                const __half * kr = fl.buf + lane * HD;
                const auto * qr = (qz_gu4 *)(p.b[t].query_f16 + (h0 + h) * (HD / 8));
                const int swz = lane & 7;
                // Issue two query loads before consuming the first. Keep both
                // dot2 accumulators in ascending order within each pair.
                #pragma unroll 1
                for (int c = 0; c < HD / 8; c += 2) {
                    const qz_v4u q[2] = {qr[c], qr[c+1]};
                    asm volatile("" ::: "memory");
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint4 k4 = *(const uint4 *)(kr + (((c+j) ^ swz) * 8));
                        s0 = __builtin_amdgcn_fdot2(m5_to_h2(q[j].x), m5_to_h2(k4.x), s0, false);
                        s1 = __builtin_amdgcn_fdot2(m5_to_h2(q[j].y), m5_to_h2(k4.y), s1, false);
                        s0 = __builtin_amdgcn_fdot2(m5_to_h2(q[j].z), m5_to_h2(k4.z), s0, false);
                        s1 = __builtin_amdgcn_fdot2(m5_to_h2(q[j].w), m5_to_h2(k4.w), s1, false);
                    }
                }

                // Online softmax with hardware exp2 and FP16 probabilities.
                const int ki = tl * FLASH_TP + lane;
                const float s = (ki < count) ? (s0 + s1) * SC : FBIG;
                float mt = s;
                #pragma unroll
                for (int d = 16; d; d >>= 1) mt = fmaxf(mt, __shfl_xor(mt, d, 32));
                const float mn = fmaxf(m_run, mt);
                if (mn > FBIG) {
                    float al = m5_exp2_f32(m_run - mn);
                    asm volatile("" : "+v"(al));
                    const __half ph = __float2half(s > FBIG ? m5_exp2_f32(s - mn) : 0.f);
                    l_ln = l_ln * al + __half2float(ph);
                    if (h_act) fl.pw[h * FLASH_TP + lane] = ph;
                    if (al != 1.f) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) ac[i] *= al;
                    }
                    m_run = mn;
                } else if (h_act) {
                    fl.pw[h * FLASH_TP + lane] = __float2half(0.f);
                }

                __syncthreads();
                store_v(tl);
                __syncthreads();
                if (tl + 1 < tl1) load_k(tl + 1);

                // V accumulation via v_dot2_f32_f16: each lane owns 8 output dims (lane*8..+7).
                const int d0 = lane * 8;
                #pragma unroll 1
                for (int k2 = 0; k2 < FLASH_TP / 2; ++k2) {
                    const m5_h2 p2 = m5_to_h2(*(const unsigned *)(fl.pw + h * FLASH_TP + k2 * 2));
                    const __half * vp = fl.buf + (k2 * HD + d0) * 2;
                    uint2 v2 = *(const uint2 *)(vp);
                    ac[0] = __builtin_amdgcn_fdot2(p2, m5_to_h2(v2.x), ac[0], false);
                    ac[1] = __builtin_amdgcn_fdot2(p2, m5_to_h2(v2.y), ac[1], false);
                    v2 = *(const uint2 *)(vp + 4);
                    ac[2] = __builtin_amdgcn_fdot2(p2, m5_to_h2(v2.x), ac[2], false);
                    ac[3] = __builtin_amdgcn_fdot2(p2, m5_to_h2(v2.y), ac[3], false);
                    v2 = *(const uint2 *)(vp + 8);
                    ac[4] = __builtin_amdgcn_fdot2(p2, m5_to_h2(v2.x), ac[4], false);
                    ac[5] = __builtin_amdgcn_fdot2(p2, m5_to_h2(v2.y), ac[5], false);
                    v2 = *(const uint2 *)(vp + 12);
                    ac[6] = __builtin_amdgcn_fdot2(p2, m5_to_h2(v2.x), ac[6], false);
                    ac[7] = __builtin_amdgcn_fdot2(p2, m5_to_h2(v2.y), ac[7], false);
                }
            }

            {
                const int sw = tx >> 5, lane = tx & 31;
                if (sw < FLASH_Q) {
                    float l_sum = l_ln;
                    #pragma unroll
                    for (int d = 16; d; d >>= 1) l_sum += __shfl_xor(l_sum, d, 32);
                    float * dst = partials + ((size_t(t * MQ + h0 + sw) * FLASH_MAX_SPLITS) + sp) * FLASH_PART_STRIDE;
                    *(float4 *)(dst + lane * 8)     = make_float4(ac[0], ac[1], ac[2], ac[3]);
                    *(float4 *)(dst + lane * 8 + 4) = make_float4(ac[4], ac[5], ac[6], ac[7]);
                    if (!lane) {
                        dst[HD]     = m_run;
                        dst[HD + 1] = l_sum;
                    }
                }
            }
            __syncthreads();
        }
        bar(phase::mqa, uint64_t(T) * uint64_t(count_r[0]) * uint64_t(2 * HD * 2) +
                        uint64_t(total_tasks) * uint64_t(FLASH_Q * FLASH_PART_STRIDE) * 4ull);
        // Sum the splits in ascending order, without normalization. Leaves
        // [1/L, maximum, L] after the weights.
        auto combine = [&](int t, int hh) {
            const int ns = nsplits[t];
            const float * base = partials + (size_t(t * MQ + hh) * FLASH_MAX_SPLITS) * FLASH_PART_STRIDE;
            if (tx < 32) {
                const float mi = tx < ns ? base[tx * FLASH_PART_STRIDE + HD] : FBIG;
                float M = mi;
                #pragma unroll
                for (int d = 16; d; d >>= 1) M = fmaxf(M, __shfl_xor(M, d, 32));
                const float wgt = (tx < ns && mi > FBIG) ? m5_exp2_f32(mi - M) : 0.f;
                fl.ws[tx] = wgt;
                float lsum = tx < ns ? wgt * base[tx * FLASH_PART_STRIDE + HD + 1] : 0.f;
                #pragma unroll
                for (int d = 16; d; d >>= 1) lsum += __shfl_xor(lsum, d, 32);
                if (!tx) {
                    fl.ws[FLASH_MAX_SPLITS] = lsum > 0.f ? 1.f / lsum : 0.f;
                    fl.ws[FLASH_MAX_SPLITS+1] = M;
                    fl.ws[FLASH_MAX_SPLITS+2] = lsum;
                }
            }
            __syncthreads();
            float os = 0.f;
            // Load independent split partials before their ordered sum.
            for (int s = 0; s < ns; s += 8) {
                float part[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    part[j] = base[min(s+j,ns-1)*FLASH_PART_STRIDE + tx];
                asm volatile("" ::: "memory");
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float w = s+j < ns ? fl.ws[s+j] : 0.f;
                    if (w > 0.f) os += w * part[j];
                }
            }
            return os;
        };
        // Fuse the Q8_0 packing of b.heads into b.input.
        auto finish = [&](int t, int h, float x) {
            const int idx = h * HD + tx;
            p.b[t].heads[idx] = x;
            const float hi = qz_amax32(fabsf(x));
            if (!(idx % 32)) p.b[t].input.scales[idx / 32] = __half2float(__float2half_rn(hi / 127.f));
            p.b[t].input.values[idx] = int8_t(nearbyintf(x * (hi ? 127.f / hi : 0.f)));
        };
        // Hop 1 sends the parts of the groups with the peer's parity. Hop 2
        // sends the pair's part of the group of rank^2. The last units merge
        // the card's own group. A unit waits only for units before it on
        // another card, so any grid size makes progress.
        constexpr int units = T * LOCAL_Q;
        static_assert(KV_NC/2*T*PART <= SMALL_SUM-2*D && KV_NC/2*PART <= 2*D && KV_NC/2*units <= (T == 1 ? HQ : 2*HQ));
        ++ticket;
        #pragma unroll 1
        for (int u = bx; u < KV_NC*units; u += gridDim.x) {
            const int q = u/units, t = u%units/LOCAL_Q, h = u%units%LOCAL_Q;
            const int g = a.rank ^ (q < KV_NC/2 ? 2*q+1 : 2*(KV_NC-1-q));
            const float x = combine(t, g*LOCAL_Q + h);
            head_part v{x, fl.ws[FLASH_MAX_SPLITS+1], fl.ws[FLASH_MAX_SPLITS+2]};
            if (q < KV_NC/2) push_head<1>(g>>1, t, h, v);
            else {
                v = join_head<1>(g>>1, t, h, v);
                if constexpr (KV_NC == 4) {
                    if (g != a.rank) push_head<2>(0, t, h, v);
                    else v = join_head<2>(0, t, h, v);
                }
                if (g == a.rank) finish(t, h, v.x * (v.l > 0.f ? 1.f/v.l : 0.f));
            }
            if (u + gridDim.x < KV_NC*units) __syncthreads();
        }
        if constexpr (T > 1) kv<true>(l, layer);
        bar(phase::mqa, early_latent(l, KV_NC * units) + uint64_t(total_tasks) * uint64_t(FLASH_Q * FLASH_PART_STRIDE) * 4ull +
                        uint64_t(T * LOCAL_Q * HD) * 5ull);
    }

    // Speculative bytes are saved before publication. After the last
    // attention reader, swap them back and retain the candidate instead.
    template<bool Restore>
    __device__ __forceinline__ void kv(const ref_layer & l, int layer) const {
        for (int i = tid(); i < T*HD; i += size()) {
            const int t = i/HD, j = i%HD;
            if (Restore && !t) continue;
            auto & b = p.b[t];
            auto store = [&](auto & plane, int at, float * src, __half * shadow) {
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
            if (l.cache.owns(a.pos+t)) {
                const int row = l.cache.row(a.pos+t);
                store(l.cache.key, row, b.key, t ? backup->key : nullptr);
                store(l.cache.value, row, b.value, t ? backup->value : nullptr);
            }
            if (j < IDX_DIM) store(l.cache.index, l.cache.phys(a.pos+t), b.index_key, t ? backup->index : nullptr);
        }
    }

    __device__ __forceinline__ void mqa(const ref_layer & l, int layer) {
        auto & b = *p.b;
        const bool sparse = a.pos+T > INDEX_K;
        // index_proj reads xn directly. Its independent dot products
        // run alongside the Q8 projections, before q_norm reuses input.
        const int blocks = gridDim.x - int(sparse);
        if (bx == blocks) index_project(l);
        else {
            cycle_stage<D>(sh.sm, p.b, tx);
            cycle_project<D>(sh.sm, l.q, b.query, sizeof(cycle_activations), nullptr, tx, bx, blocks);
            cycle_project<D>(sh.sm, l.k, b.key, sizeof(cycle_activations), nullptr, tx, bx, blocks);
            cycle_project<D>(sh.sm, l.v, b.value, sizeof(cycle_activations), nullptr, tx, bx, blocks);
            cycle_project<D>(sh.sm, l.index_k, b.index_key, sizeof(cycle_activations), nullptr, tx, bx, blocks);
        }
        bar(phase::mqa, (sparse ? uint64_t(IDX_HEADS * D) * sizeof(*l.index_proj) : 0ull) +
                        q8_bytes(l.q.rows + l.k.rows + l.v.rows + l.index_k.rows, D) +
                        uint64_t(T) * uint64_t(MQ*HD + 2*HD + IDX_DIM) * 4ull);
        if (bx < T) {
            auto & r = p.b[bx];
            layer_norm<IDX_DIM>(r.index_key, r.index_key, l.k_norm, l.k_bias);
        } else if (sparse && bx < 5*T) {
            auto & r = p.b[bx%T];
            layer_norm<D,4>(r.xn, r.read, l.q_norm, l.q_bias, &r.input, bx/T-1);
        } else if (bx >= 5*T) {
            // Pack Q once alongside the norms. Each split reuses the same rounded
            // pairs after the barrier, including the dense and draft paths.
            constexpr int packs = MQ * HD / 8;
            static_assert(HD % 8 == 0 && 5*T < D / CYCLE_THREADS);
            for (int i = (bx - 5*T)*CYCLE_THREADS + tx; i < T*packs; i += (gridDim.x - 5*T)*CYCLE_THREADS) {
                auto & r = p.b[i / packs];
                const int j = i % packs;
                const float4 q0 = reinterpret_cast<const float4 *>(r.query)[2*j];
                const float4 q1 = reinterpret_cast<const float4 *>(r.query)[2*j+1];
                auto pair = [](float x, float y) {
                    return __builtin_bit_cast(unsigned, __float22half2_rn(make_float2(x, y)));
                };
                r.query_f16[j] = make_uint4(pair(q0.x, q0.y), pair(q0.z, q0.w),
                                           pair(q1.x, q1.y), pair(q1.z, q1.w));
            }
        }
        bar(phase::mqa, early_router(l) +
                        uint64_t(T) * (uint64_t(MQ * HD * 6 + IDX_DIM * 8) + (sparse ? uint64_t(D * 9) : 0ull)));
        kv<false>(l, layer);
        if (sparse) project<D>(l.index_q, b.index_query);
        bar(phase::mqa, uint64_t(T) * uint64_t(2*HD + IDX_DIM) * 6ull +
                        (sparse ? q8_bytes(l.index_q.rows, D) : 0ull));
        if (sparse) index(l);
        attention(l, layer);
    }

    // Select one expert at a time. Only the comparison includes the
    // correction bias, and a tie always takes the lower expert ID.
    // Both the bias and original probabilities are staged once in LDS.
    __device__ __forceinline__ int route(cycle_activations & b, const float * bias, const float * sp, router_ties & ties) const {
        static_assert(order::cpu<order::router_sum>);
        const int lane = tx%WAVE;
        int id = -1;
        // Consecutive expert IDs per lane make the first winning lane
        // the tie breaker. The first maximum in that lane wins locally.
        constexpr int n = NE/WAVE;
        float scores[n];
        for (int j = 0; j < n; ++j) {
            const int e = lane*n + j;
            scores[j] = sp[e]+bias[e];
        }
        double sum = 0;
        float previous = INFINITY;
        #pragma unroll 1
        for (int r = 0; r <= USED; ++r) {
            float local = scores[0];
            for (int j = 1; j < n; ++j) local = fmaxf(local, scores[j]);
            float top = qz_amax32(local);
            top = fmaxf(top, __shfl_xor(top, 32));
            const int owner = __ffsll(__ballot(top == local)) - 1;
            int first = n-1;
            for (int j = n-2; j >= 0; --j) if (scores[j] == top) first = j;
            const int e = owner*n + __shfl(first, owner);
            if (!lane && r && top == previous)
                ++(r == USED ? ties.cutoff : ties.inside);
            if (r == USED) break;
            previous = top;
            sum += sp[e];
            if (lane == r) id = e;
            for (int j = 0; j < n; ++j)
                if (e == lane*n+j) scores[j] = -INFINITY;
        }
        if (lane < USED) {
            b.ids[lane] = id;
            const float weight = sp[id]/fmaxf(float(sum), 0x1p-14f);
            b.scaled_weight[lane] = weight*a.expert_scale;
        }
        return id;
    }

    // Pre-exchange half of the routed MoE path: depends only on b.routed (computed from
    // pre-mixer streams), so it runs before the attn/GDP exchange and merges its LATENT
    // partial into that same exchange via p.b[t].latent_part[0..LATENT-1].
    __device__ __forceinline__ void routed_head(const ref_layer & l, int layer) {
        static_assert(order::cpu<order::expert_sum>);
        auto & b = *p.b;
        // Verify can select and pack as soon as the mixer finishes.
        // The projection reads input while the pack writes the now-dead
        // shortcut slot. A single grid barrier publishes all three.
        const auto bytes = q8_bytes(l.out.rows, l.state ? VO : LOCAL_Q*HD) + uint64_t(T * D) * 4ull;
        if constexpr (T == 1) bar(phase::route, bytes);
        const int route_blk = T == 2 ? int(gridDim.x)-1 : gridDim.x > 3 ? 3 : 0;
        if (bx == route_blk) {
            static_assert((1 + T) * NE * sizeof(float) <= sizeof(sh.fl.buf));
            float * bias = scratch();
            float * sp = bias + NE;
            for (int i = tx; i < NE; i += CYCLE_THREADS) {
                bias[i] = l.bias[i];
                #pragma unroll
                for (int t = 0; t < T; ++t) sp[t * NE + i] = p.b[t].prob[i];
            }
            __syncthreads();
            if constexpr (T == 1) {
                if (tx < WAVE) {
                    route(b, bias, sp, p.ties[layer]);
                }
            } else {
                __shared__ int second[USED];
                __shared__ router_ties delta;
                int id = -1;
                const int lane = tx%WAVE, t = tx/WAVE;
                if (t < T) {
                    router_ties local{};
                    id = route(p.b[t], bias, sp + t * NE, local);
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
        }
        if constexpr (T == 2) {
            constexpr int packs = T*LATENT/CYCLE_THREADS;
            static_assert(T*LATENT == packs*CYCLE_THREADS);
            if (bx < packs) {
                auto & row = p.b[tid()/LATENT];
                const int j = tid()%LATENT;
                auto & x = row.exp_input[0];
                const float v = row.latent[j];
                const float hi = qz_amax32(fabsf(v));
                if (!(j%32)) x.scales[j/32] = __half2float(__float2half_rn(hi/127.f));
                x.values[j] = int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
            } else if (bx != route_blk) {
                auto project_rows = [&](auto cols) {
                    constexpr int K = decltype(cols)::value;
                    cycle_stage<K>(sh.sm, p.b, tx);
                    cycle_project<K>(sh.sm, l.out, p.x->part, sizeof(exchange_row), nullptr,
                                     tx, bx-packs, route_blk-packs);
                };
                if (l.state) project_rows(std::integral_constant<int, VO>{});
                else project_rows(std::integral_constant<int, LOCAL_Q*HD>{});
            }
            bar(phase::route, bytes + T*LATENT*5ull);
        } else pack(b.latent, LATENT, false, 1, phase::route);
        cycle_expert<false,T>(l.exp_up,p.b,p.selected,tx,bx);
        bar(phase::up, mx_bytes(T == 1 ? USED : p.selected[0], LOCAL_EXP, LATENT) +
                       uint64_t(T * USED * LOCAL_EXP) * 4ull);
        pack(b.exp_up, LOCAL_EXP, true, USED, phase::route);
        cycle_expert<true,T>(l.exp_down,p.b,p.selected,tx,bx);
        bar(phase::down, mx_bytes(T == 1 ? USED : p.selected[0], LATENT, LOCAL_EXP) +
                         uint64_t(T * USED * LATENT) * 4ull);
    }

    // Post-exchange half of the routed MoE path: reads the reduced LATENT vector from
    // p.b[t].latent[0..LATENT-1], computes latent RMS per projecting block, and projects latent_up
    // into p.b[t].latent_part[0..D-1].
    __device__ __forceinline__ void routed_tail(const ref_layer & l) {
        auto & b = *p.b;
        static_assert(LOCAL_LATENT % 32 == 0 && LOCAL_LATENT <= 2*CYCLE_THREADS);
        // Reserve the tail blocks for the FFN HC read or NextN norm. They need only
        // the new streams and can run throughout the projection.
        const int blocks = gridDim.x - T*stripes;
        if (bx >= blocks) return;
        float inv[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            double sum = 0.0;
            for (int i = tx; i < LATENT; i += CYCLE_THREADS)
                sum += double(p.b[t].latent[i]*p.b[t].latent[i]);
            inv[t] = rms(sum, LATENT);
        }
        __syncthreads();
        const int base = a.rank * LOCAL_LATENT;
        for (int j = tx; j < LOCAL_LATENT; j += CYCLE_THREADS) {
            const float gain = l.routed_norm[base + j];
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = (p.b[t].latent[base + j]*inv[t])*gain;
                const float hi = qz_amax32(fabsf(v));
                if (!(j%32)) sh.sm[t].d[j/32] = __half2float(__float2half_rn(hi/127.f));
                sh.sm[t].q[j] = (unsigned char)int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
            }
        }
        if (tx >= LOCAL_LATENT/32 && tx < (LOCAL_LATENT+1023)/1024*32)
            #pragma unroll
            for (int t = 0; t < T; ++t) sh.sm[t].d[tx] = 0.f;
        __syncthreads();
        cycle_latent_up(sh.sm, l.latent_up, b.latent_part, tx, bx, blocks);
    }

    __device__ __forceinline__ void block(int i) {
        tx = threadIdx.x;
        bx = blockIdx.x;
        asm volatile("" : "+v"(tx), "+s"(bx));
        const auto & l = a.layers[i];
        auto & b = *p.b;
        // Both consume the pre-mixer streams, with independent norms.
        if (l.shortcut && bx >= T*stripes && bx < 2*T*stripes)
            hc_read_row(bx%T, l.shortcut, l.pre_exp_norm, b.routed, true, nullptr, true, bx/T-stripes);
        read(l.attn.read, l.attn.norm, b.xn, phase::dense, true, false,
             l.shortcut ? uint64_t(T) * uint64_t(HC * D * 4 + D * 12) : 0ull);
        if (l.state) gdp(l);
        else mqa(l, i);
        const bool merge_routed = l.ffn.read && l.shortcut;
        if (T == 1 || !merge_routed) {
            if (l.state) project<VO>(l.out, p.x->part, sizeof(exchange_row));
            else project<LOCAL_Q*HD>(l.out, p.x->part, sizeof(exchange_row));
        }
        if (merge_routed) routed_head(l, i);
        else bar(phase::dense, q8_bytes(l.out.rows, l.state ? VO : LOCAL_Q*HD) + uint64_t(T * D) * 4ull);
        exchange(D, &l.attn, false, merge_routed);
        if (merge_routed) routed_tail(l);

        if (l.ffn.read) {
            read(l.ffn.read, l.ffn.norm, b.xn, phase::dense, true, false,
                 merge_routed ? q8_bytes(l.latent_up.rows, LOCAL_LATENT) + uint64_t(T * (LATENT + D)) * 4ull : 0ull,
                 merge_routed);
            project<D>(l.up, b.ff);
            bar(phase::dense, q8_bytes(l.up.rows, D) + uint64_t(T * l.up.rows) * 4ull);
            pack(b.ff, l.up.rows, true);
            if (l.shortcut) project<LOCAL_EXP>(l.down, p.x->part, sizeof(exchange_row));
            else project<LOCAL_FF>(l.down, p.x->part, sizeof(exchange_row));
            bar(phase::dense, q8_bytes(l.down.rows, l.shortcut ? LOCAL_EXP : LOCAL_FF) + uint64_t(T * D) * 4ull);
            static_assert(order::cpu<order::shared_latent>);
            exchange(D, &l.ffn, l.shortcut != nullptr);
        }
        // The arena reserves NL+1 cycle rows. The next HC read has
        // a barrier before any stream can change, even at the head.
        if (a.trace) for (int t = 0; t < T; ++t) {
            float * dst = T > 1 ? verify.trace+(t*NL+i)*HC*D : p.b[i+1].streams;
            for (int j = tid(); j < HC*D; j += size()) dst[j] = p.b[t].streams[j];
            if constexpr (T == 1) {
                if (l.shortcut) {
                    for (int j = tid(); j < USED; j += size()) p.b[i+1].ids[j] = p.b[0].ids[j];
                }
                if (!l.state && a.pos + 1 > INDEX_K) {
                    for (int j = tid(); j < INDEX_K; j += size()) p.b[i+1].index_ids[j] = p.selected[j];
                }
            }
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
        bar(phase::embed, uint64_t(T) * (q8_bytes(1, D) + uint64_t(HC * D) * 4ull));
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
        if (!draft) read(a.head_read, a.head_norm, p.b->xn, phase::head, true, true);
        // The ID tile is free. Retain one local winner per wave while
        // writing the full logit vector, then merge the wave winners.
        cycle_stage<D>(sh.sm, p.b);
        cycle_project<D>(sh.sm, a.head, p.logits, LOCAL_VOCAB*sizeof(float), a.sampled ? nullptr : p.selected);
        bar(phase::head, q8_bytes(a.head.rows, D) + uint64_t(T * LOCAL_VOCAB) * 4ull);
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
    __shared__ cycle_shared<1> sh;
    cycle_grid<> g{a, row, sh, a.pos*BARRIER_STRIDE, a.ticket};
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
            cycle_links(e.link, c), k.control, c, id, pos, e.capacity, e.link.ticket,
            e.hp.rms_eps, e.hp.ln_eps, e.hp.ssm_decay_min, e.hp.expert_scale, trace, sampled};
}

// A persistent grid-barrier kernel that fills 100% of a GPU's static occupancy
// (2 blocks/CU) can deadlock at qz_grid_barrier if a display compositor (Wayland/Xorg)
// concurrently occupies a CU on that card. Detect connected DRM displays via sysfs
// and cap that card to 1 block/CU unless overridden with QZ_M5_BLOCKS_PER_CU.
inline bool card_has_display(int dev, std::string * bdf_out = nullptr) {
    char bdf[32] = {};
    if (hipDeviceGetPCIBusId(bdf, sizeof(bdf), dev) != hipSuccess) return false;
    for (char * p = bdf; *p; ++p)
        if (*p >= 'A' && *p <= 'F') *p = char(*p - 'A' + 'a');
    if (bdf_out) *bdf_out = bdf;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path drm = fs::path("/sys/bus/pci/devices") / bdf / "drm";
    if (!fs::is_directory(drm, ec)) return false;
    for (const auto & card_ent : fs::directory_iterator(drm, ec)) {
        const std::string cname = card_ent.path().filename().string();
        if (cname.rfind("card", 0) != 0) continue;
        for (const auto & conn : fs::directory_iterator(card_ent.path(), ec)) {
            std::ifstream f(conn.path() / "status");
            std::string status;
            if (f >> status && status == "connected") return true;
        }
    }
    return false;
}

inline int max_blocks_per_cu(const engine_card & k) {
    const int env_cap = qz_env_int("QZ_M5_BLOCKS_PER_CU", 0);
    if (env_cap > 0) return std::clamp(env_cap, 1, 2);
    static int cached[QZ_NC]{};
    if (!cached[k.rank]) {
        std::string bdf;
        if (card_has_display(k.dev, &bdf)) {
            cached[k.rank] = 1;
            fprintf(stderr, "mistral5: card %d (HIP %d, %s) has a connected display; "
                            "capping persistent grid to 1 block/CU (set QZ_M5_BLOCKS_PER_CU=2 to override)\n",
                    k.rank, k.dev, bdf.c_str());
        } else {
            cached[k.rank] = 2;
        }
    }
    return cached[k.rank];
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
        k.cycle_blocks = std::min(cu*std::min(active, max_blocks_per_cu(k)), INDEX_K/(CYCLE_THREADS/WAVE));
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
    }
    e.resident_boundary(true);
    cycle_result out[QZ_NC];
    const unsigned expected = 73u + (KV_NC > 1 ? unsigned(MQA_LAYERS) : 0u) + (index_split(pos) ? unsigned(MQA_LAYERS) : 0u);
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
    template<bool Split = false, class T> bytes cache(const engine_card & k, T * rows) const {
        const ref_kv own{nullptr, nullptr, nullptr, nullptr, k.rank};
        bytes data((Split ? own.owned(pos+1) : pos+1)*sizeof(T));
        auto copy = [&](int t, int p, int n) {
            ref_check(hipMemcpy(data.data()+t*sizeof(T), rows+p, n*sizeof(T), hipMemcpyDeviceToHost), "MSCHK KV");
        };
        if (Split) k.kv_runs(pos+1, copy);
        else k.runs(pos+1, copy);
        if (Split && !own.owns(pos)) return data;
        const int part = Split ? KV_NC : 1;
        const int dst = k.table[pos/PAGE]*(PAGE/part) + pos%PAGE/part;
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
                if (kv.key) s.cache[i] = {cache<true>(k, kv.key), cache<true>(k, kv.value), cache(k, kv.index)};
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
                auto part = [&](const char * name, auto rows, const bytes & data) {
                    return [=, &data](int t, int p, int n) {
                        compare(i, c, name, rows+p, data.data()+t*sizeof(*rows), n*sizeof(*rows));
                    };
                };
                k.kv_runs(pos+1, part("keys", l.cache.key, s.cache[i].key));
                k.kv_runs(pos+1, part("values", l.cache.value, s.cache[i].value));
                k.runs(pos+1, part("index keys", l.cache.index, s.cache[i].index));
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
