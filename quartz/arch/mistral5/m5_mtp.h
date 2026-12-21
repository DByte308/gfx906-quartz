// The greedy verifier consumes its local draft ID on device without a
// host wait. Sampled verification takes the host's coupled NextN pick.
#pragma once
#pragma clang fp contract(off)

constexpr int DRAFT_SENDS = 3, TARGET_SENDS = 73;

__device__ __forceinline__ void nextn_norm_block(cycle_grid<> & g, const float * x, float * dst,
                                                 const float * gain, q8_input * pack_dst = nullptr,
                                                 int pack_off = 0, float * copy_dst = nullptr) {
    double sum = 0.0;
    #pragma unroll 1
    for (int j = threadIdx.x; j < D; j += CYCLE_THREADS) sum += double(x[j]*x[j]);
    const float inv = g.rms(sum, D);
    #pragma unroll 1
    for (int j = threadIdx.x; j < D; j += CYCLE_THREADS) {
        const float v = (x[j]*inv)*gain[j];
        dst[j] = v;
        if (copy_dst) copy_dst[j] = v;
        if (pack_dst) {
            const float hi = qz_amax32(fabsf(v));
            const int pj = pack_off + j;
            if (!(pj%32)) pack_dst->scales[pj/32] = __half2float(__float2half_rn(hi/127.f));
            pack_dst->values[pj] = int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
        }
    }
}

__device__ __forceinline__ void nextn_embed_norm_block(cycle_grid<> & g, q8_matrix embedding, int id,
                                                       float * dst, const float * gain, q8_input * pack_dst) {
    double sum = 0.0;
    #pragma unroll 1
    for (int j = threadIdx.x; j < D; j += CYCLE_THREADS) {
        const int at = id * D + j;
        const float v = __half2float(embedding.scales[at / 32]) * float(embedding.values[at]);
        dst[j] = v;
        sum += double(v * v);
    }
    const float inv = g.rms(sum, D);
    #pragma unroll 1
    for (int j = threadIdx.x; j < D; j += CYCLE_THREADS) {
        const float v = (dst[j] * inv) * gain[j];
        dst[j] = v;
        const float hi = qz_amax32(fabsf(v));
        if (!(j % 32)) pack_dst->scales[j / 32] = __half2float(__float2half_rn(hi / 127.f));
        pack_dst->values[j] = int8_t(nearbyintf(v * (hi ? 127.f / hi : 0.f)));
    }
}

// Every stripe repeats the original 256-lane RMS tree. Its output
// groups are disjoint, and x stays immutable until the next barrier.
// A null x supplies the embedding directly, with no stream round trip.
__device__ __forceinline__ void nextn_stripe(cycle_grid<> & g, int stripe, const float * x,
                                             const float * gain, q8_input & q,
                                             int off = 0, float * dst = nullptr) {
    static_assert(order::decode_rms == order::kind::tree_f64);
    constexpr int n = D/CYCLE_THREADS, width = n/cycle_grid<>::stripes;
    static_assert(n % cycle_grid<>::stripes == 0);
    float values[width];
    double sum = 0.0;
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        const int j = i*CYCLE_THREADS + threadIdx.x;
        const int at = g.a.id * D + j;
        const float v = x ? ((cycle_grid<>::global_float *)x)[j]
                          : __half2float(g.a.embedding.scales[at/32])*float(g.a.embedding.values[at]);
        if (i/width == stripe) values[i%width] = v;
        sum += double(v*v);
    }
    const float inv = g.rms(sum, D);
    #pragma unroll
    for (int i = 0; i < width; ++i) {
        const int j = (width*stripe+i)*CYCLE_THREADS + threadIdx.x;
        const float v = (values[i]*inv)*((cycle_grid<>::global_float *)gain)[j];
        if (dst) dst[j] = v;
        const float hi = qz_amax32(fabsf(v));
        if (!(j%32)) q.scales[(off+j)/32] = __half2float(__float2half_rn(hi/127.f));
        q.values[off+j] = int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
    }
}

__global__ void __launch_bounds__(CYCLE_THREADS, 2)
m5_draft(cycle_args a, nextn_weights w, const float * previous, float * hidden) {
#ifdef QZ_M5_CYCLE_PROFILE
    if (!threadIdx.x && !blockIdx.x) draft_times.begin = __builtin_amdgcn_s_memrealtime();
#endif
    __shared__ cycle_shared<1> sh;
    __shared__ cycle_row row;
    if (!threadIdx.x) row = a.row;
    __syncthreads();
    cycle_grid<> g{a, row, sh, a.pos*BARRIER_STRIDE, a.ticket, true};
    const auto & l = a.layers[NL];
    auto & b = *row.b;
    constexpr int stripes = cycle_grid<>::stripes;
    const int bx = blockIdx.x;
    if (bx < stripes) nextn_stripe(g, bx, nullptr, w.enorm, b.input);
    else if (bx < 2*stripes) nextn_stripe(g, bx-stripes, previous, w.hnorm, b.input, D);
    g.bar(phase::eh);
    g.project<2*D>(w.eh, b.streams);
    g.bar(phase::eh);
    if (bx < stripes) nextn_stripe(g, bx, b.streams, l.attn.norm, b.input, 0, b.xn);
    else if (bx < 2*stripes)
        nextn_stripe(g, bx-stripes, b.streams, l.pre_exp_norm, b.exp_input[0], 0, b.routed);
    g.bar(phase::norm);
    g.mqa(l, NL);
    g.project<LOCAL_Q*HD>(l.out, row.x->part);
    g.routed_head(l, NL);
    g.exchange(D, nullptr, false, true);
    g.routed_tail(l);
    const int stripe = bx - (int(gridDim.x) - stripes);
    if (stripe >= 0) nextn_stripe(g, stripe, b.streams, l.ffn.norm, b.input);
    g.bar(phase::norm);
    g.project<D>(l.up, b.ff);
    g.bar();
    g.pack(b.ff, LOCAL_EXP, true);
    g.project<LOCAL_EXP>(l.down, row.x->part);
    g.bar();
    g.exchange(D, nullptr, true);
    if (bx < stripes) nextn_stripe(g, bx, b.streams, w.head_norm, b.input, 0, hidden);
    g.bar(phase::norm);
    g.head();
#ifdef QZ_M5_CYCLE_PROFILE
    if (!g.tid()) draft_times.end = __builtin_amdgcn_s_memrealtime();
#endif
}

inline verify_storage verify_buffers(engine_card & k) {
    return {k.state[0], k.history[0], k.rollback, k.mtp_hidden, k.verify_trace, k.suffix};
}

// The test override changes the proposed ID, never the target's verdict.
// The real proposal and its logits remain available for comparison.
__host__ __device__ inline int proposal(int draft, int target, int force) {
    return force ? (target + int(force < 0)) % VOCAB : draft;
}

// One resident grid, one barrier timeline and one set of exchange tickets.
// Both target inputs must be known before the first projection. Pass
// an explicit ID for sampled proposals and diagnostic overrides.
template<int T>
__global__ void __launch_bounds__(CYCLE_THREADS, 2)
m5_verify(cycle_args a, verify_storage v, int proposed) {
    static_assert(T == 2);
#ifdef QZ_M5_CYCLE_PROFILE
    if (!threadIdx.x && !blockIdx.x) cycle_times.begin = __builtin_amdgcn_s_memrealtime();
#endif
    __shared__ cycle_row row;
    __shared__ cycle_shared<T> sh;
    if (!threadIdx.x) row = a.row;
    __syncthreads();
    cycle_grid<T> g{a, row, sh, a.pos*BARRIER_STRIDE, a.ticket, false, v};
    g.embed(a.id, proposed >= 0 ? proposed : a.control[VERIFY_ROWS].result.winner.id);
    for (int i = 0; i < NL; ++i) g.block(i);
    g.head();
#ifdef QZ_M5_CYCLE_PROFILE
    if (!g.tid()) cycle_times.end = __builtin_amdgcn_s_memrealtime();
#endif
}

__global__ void promote_row(verify_storage v, const ref_layer * layers, router_ties * ties,
                            int pos, float * logits) {
    const int tid = blockDim.x*blockIdx.x+threadIdx.x, size = gridDim.x*blockDim.x;
    for (int i = tid; i < v.ns; i += size) v.state[i] = v.rollback[i];
    for (int i = tid; i < v.nh; i += size) v.history[i] = v.rollback[v.ns+i];
    if (tid < NL) ties[tid] = v.suffix->ties[tid];
    for (int i = tid; i < NL*HD; i += size) {
        const int layer = i/HD, j = i%HD;
        const auto & kv = layers[layer].cache;
        if (!kv.key) continue;
        const int at = kv.phys(pos);
        const auto & src = v.suffix->kv[layer];
        kv.key[at][j] = src.key[j];
        kv.value[at][j] = src.value[j];
        if (j < IDX_DIM) kv.index[at][j] = src.index[j];
    }
    for (int i = tid; i < LOCAL_VOCAB; i += size) logits[i] = logits[LOCAL_VOCAB+i];
}

struct mtp_round {
    int draft, first, second;
    bool accepted;
};

template<class Kernel> inline int resident_blocks(engine_card & k, Kernel kernel) {
    int active;
    const int cu = qz_card_ncu(k.rank);
    ref_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, CYCLE_THREADS, 0), "MTP residency");
    if (active < 1 || cu < std::max(LOCAL_Q,D/CYCLE_THREADS)) throw std::runtime_error("no resident MTP grid");
    return std::min(cu*std::min(active,2), INDEX_K/(2*(CYCLE_THREADS/WAVE)));
}

inline mtp_round launch_mtp(ref_engine & e, int id, int pos, bool trace, int test_id = -1,
                            sampling * draws = nullptr) {
    if (!e.mtp || pos < 0 || pos+1 >= e.capacity) throw std::runtime_error("invalid MTP round");
    for (auto & k : e.card) if (!k.verify_blocks) {
        k.on();
        k.draft_blocks = resident_blocks(k, m5_draft);
        k.verify_blocks = resident_blocks(k, m5_verify<2>);
    }
    e.resident_boundary(false);
    auto draft_on = [&](int c) {
        auto & k = e.card[c];
        k.on();
        auto a = cycle_arguments(e, c, id, pos, trace, draws != nullptr);
        a.control += VERIFY_ROWS;
        a.row.logits = k.draft_logits;
        m5_draft<<<k.draft_blocks,CYCLE_THREADS,0,k.resident>>>(a, k.nextn, k.mtp_hidden, k.draft_hidden);
        ref_check(hipGetLastError(), "MTP draft");
    };
    int proposed = test_id;
    if (draws) {
        for (int c = 0; c < QZ_NC; ++c) draft_on(c);
        e.resident_boundary(true);
        proposed = draws->pick(e, pos+1, true);
    }
    const unsigned draft_sends = DRAFT_SENDS + ((QZ_NC == 2 && pos + 1 >= 2 * INDEX_K) ? 1u : 0u);
    const unsigned target_sends = TARGET_SENDS + ((QZ_NC == 2 && pos + 1 >= 2 * INDEX_K) ? unsigned(MQA_LAYERS) : 0u);
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = e.card[c];
        if (draws) k.on();
        else draft_on(c);
        auto a = cycle_arguments(e, c, id, pos, trace, draws != nullptr);
        a.ticket += draft_sends;
        m5_verify<2><<<k.verify_blocks,CYCLE_THREADS,0,k.resident>>>(a, verify_buffers(k), proposed);
        ref_check(hipGetLastError(), "MTP verify");
    }
    e.resident_boundary(true);
    cycle_control result[QZ_NC][VERIFY_ROWS+1];
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = e.card[c];
        k.on();
        ref_check(hipMemcpy(result[c], k.control, sizeof(result[c]), hipMemcpyDeviceToHost), "MTP result");
    }
    for (int t : {VERIFY_ROWS, 0, 1}) {
        if (t == VERIFY_ROWS) e.link.ticket += draft_sends;
        if (t == 0) e.link.ticket += target_sends; // one ticket per pair of partials
        for (int c = 0; c < QZ_NC; ++c) {
            const auto & r = result[c][t].result;
            if (r.error[1] || r.ticket != e.link.ticket || r.barriers+VERIFY_ROWS >= BARRIER_STRIDE ||
                (!draws && (unsigned(r.winner.id) >= VOCAB ||
                            memcmp(&r.winner, &result[0][t].result.winner, sizeof(ref_choice)))))
                throw std::runtime_error("invalid MTP exchange or winner on card " + std::to_string(c) +
                                         " row " + std::to_string(t));
        }
    }
#ifdef QZ_M5_CYCLE_PROFILE
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = e.card[c];
        k.on();
        report_cycle(c, pos, k.draft_blocks, result[c][VERIFY_ROWS].result.barriers, "draft");
        report_cycle(c, pos, k.verify_blocks, result[c][0].result.barriers, "verify");
    }
#endif
    if (draws) {
        const auto decision = draws->accept(e, pos+1, proposed);
        const int second = decision.accepted ? draws->pick(e, pos+2, false, 1) : -1;
        return {proposed, decision.id, second, decision.accepted};
    }
    auto * r = result[0];
    const int draft = r[VERIFY_ROWS].result.winner.id, first = r[0].result.winner.id;
    return {draft, first, r[1].result.winner.id, first == (test_id >= 0 ? test_id : draft)};
}

// Fused promote + single-row NextN KV seed + hidden commit in one persistent
// local kernel (4 grid barriers, zero cross-card exchange). Replaces promote_row,
// two D2D copies, and the 14-kernel seed_nextn chain on every accepted MTP round.
__global__ void __launch_bounds__(CYCLE_THREADS, 2)
m5_advance_nextn(cycle_args a, verify_storage v, nextn_weights w, float * mtp_hidden,
                 const float * next_hidden, bool promote, int gen) {
    __shared__ cycle_shared<1> sh;
    __shared__ cycle_row row;
    if (!threadIdx.x) row = a.row;
    __syncthreads();
    cycle_grid<> g{a, row, sh, gen, a.ticket, true};
    const auto & l = a.layers[NL];
    auto & b = *row.b;
    if (blockIdx.x == 0) {
        nextn_embed_norm_block(g, a.embedding, a.id, b.streams, w.enorm, &b.input);
    } else if (blockIdx.x == 1) {
        nextn_norm_block(g, mtp_hidden, b.streams + D, w.hnorm, &b.input, D);
    } else if (promote) {
        const int ptid = (blockIdx.x - 2) * CYCLE_THREADS + threadIdx.x;
        const int psize = (gridDim.x - 2) * CYCLE_THREADS;
        for (int i = ptid; i < v.ns; i += psize) v.state[i] = v.rollback[i];
        for (int i = ptid; i < v.nh; i += psize) v.history[i] = v.rollback[v.ns + i];
        if (ptid < NL) a.row.ties[ptid] = v.suffix->ties[ptid];
        for (int i = ptid; i < NL * HD; i += psize) {
            const int layer = i / HD, j = i % HD;
            const auto & kv = a.layers[layer].cache;
            if (!kv.key) continue;
            const int at = kv.phys(a.pos);
            const auto & src = v.suffix->kv[layer];
            kv.key[at][j] = src.key[j];
            kv.value[at][j] = src.value[j];
            if (j < IDX_DIM) kv.index[at][j] = src.index[j];
        }
        for (int i = ptid; i < LOCAL_VOCAB; i += psize) a.row.logits[i] = a.row.logits[LOCAL_VOCAB + i];
    }
    qz_grid_barrier(&a.control[0].barrier, ++gen);
    g.project<2 * D>(w.eh, b.streams);
    if (blockIdx.x == 0) {
        for (int j = threadIdx.x; j < D; j += CYCLE_THREADS) mtp_hidden[j] = next_hidden[j];
    }
    qz_grid_barrier(&a.control[0].barrier, ++gen);
    if (blockIdx.x == 0) nextn_norm_block(g, b.streams, b.xn, l.attn.norm, &b.input);
    qz_grid_barrier(&a.control[0].barrier, ++gen);
    cycle_stage<D>(sh.sm, row.b);
    cycle_project<D>(sh.sm, l.k, b.key);
    cycle_project<D>(sh.sm, l.v, b.value);
    cycle_project<D>(sh.sm, l.index_k, b.index_key);
    qz_grid_barrier(&a.control[0].barrier, ++gen);
    if (blockIdx.x == 0) {
        g.layer_norm<IDX_DIM>(b.index_key, b.read, l.k_norm, l.k_bias);
        __syncthreads();
        const int at = l.cache.phys(a.pos);
        for (int j = threadIdx.x; j < HD; j += CYCLE_THREADS) {
            l.cache.key[at][j] = __float2half_rn(b.key[j]);
            l.cache.value[at][j] = __float2half_rn(b.value[j]);
            if (j < IDX_DIM) l.cache.index[at][j] = __float2half_rn(b.read[j]);
        }
    }
}

// Commit only a token the caller actually consumes. Row zero already
// has its predictor KV from m5_draft. A promoted token (or a single
// decode at the window edge) still needs its own KV, using the preceding
// target hidden. No draft forward is needed for a discarded suffix.
inline void advance_nextn(ref_engine & e, int id, int pos, bool promote) {
    const int gen = e.seed_bar;
    e.seed_bar += 4;
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = e.card[c];
        k.on();
        if (!k.seed_blocks) k.seed_blocks = resident_blocks(k, m5_advance_nextn);
        auto a = cycle_arguments(e, c, id, pos, false, false);
        a.control += VERIFY_ROWS + 1;
        m5_advance_nextn<<<k.seed_blocks, CYCLE_THREADS>>>(
            a, verify_buffers(k), k.nextn, k.mtp_hidden,
            promote ? k.mtp_hidden + D : k.cycle_rows->xn, promote, gen);
        ref_check(hipGetLastError(), "MTP advance");
    }
}

inline int decode_one(ref_engine & e, int id, int pos, int row, sampling * draws = nullptr) {
    int next = decode_token(e, id, pos, row, draws);
    if (e.mtp) advance_nextn(e, id, pos, false);
    return next;
}
