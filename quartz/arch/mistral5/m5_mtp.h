// One resident draft followed immediately on each stream by one resident
// verifier. Like q4_verify, the verifier consumes its local draft ID on
// device. No host wait or graph sits between the two launches.
#pragma once
#pragma clang fp contract(off)

constexpr int DRAFT_SENDS = 4, TARGET_SENDS = 101;

__device__ __forceinline__ void nextn_norm(cycle_grid & g, const float * x, float * dst, const float * gain) {
    if (!blockIdx.x) {
        double sum = 0;
        for (int j = threadIdx.x; j < D; j += CYCLE_THREADS) sum += x[j]*x[j];
        const float inv = g.rms(sum, D);
        for (int j = threadIdx.x; j < D; j += CYCLE_THREADS) dst[j] = (x[j]*inv)*gain[j];
    }
    g.bar();
}

__global__ void __launch_bounds__(CYCLE_THREADS, 2)
m5_draft(cycle_args a, nextn_weights w, const float * previous, float * hidden) {
    __shared__ cycle_row row;
    __shared__ cycle_input sm;
    if (!threadIdx.x) row = a.row;
    __syncthreads();
    cycle_grid g{a, row, sm, a.pos*BARRIER_STRIDE, a.ticket, 0, true};
    const auto & l = a.layers[NL];
    auto & b = *row.b;
    g.embed(a.id);
    nextn_norm(g, b.streams, b.streams, w.enorm);
    nextn_norm(g, previous, b.streams+D, w.hnorm);
    g.pack(b.streams, 2*D);
    g.project<2*D>(w.eh, b.streams);
    g.bar();
    nextn_norm(g, b.streams, b.xn, l.attn.norm);
    nextn_norm(g, b.streams, b.routed, l.pre_exp_norm);
    g.pack(b.xn, D);
    g.mqa(l);
    g.project<LOCAL_Q*HD>(l.out, row.x->part);
    g.bar();
    g.exchange(D, nullptr);
    for (int j = g.tid(); j < D; j += g.size()) b.streams[j] += row.x->update[j];
    g.bar();
    nextn_norm(g, b.streams, b.xn, l.ffn.norm);
    g.routed(l, NL);
    g.pack(b.xn, D);
    g.project<D>(l.up, b.ff);
    g.bar();
    g.pack(b.ff, LOCAL_EXP, true);
    g.project<LOCAL_EXP>(l.down, row.x->part);
    g.bar();
    for (int j = g.tid(); j < D; j += g.size()) row.x->part[j] += b.latent_part[j];
    g.bar();
    g.exchange(D, nullptr);
    for (int j = g.tid(); j < D; j += g.size()) b.streams[j] += row.x->update[j];
    g.bar();
    nextn_norm(g, b.streams, b.xn, w.head_norm);
    for (int j = g.tid(); j < D; j += g.size()) hidden[j] = b.xn[j];
    g.head();
}

// Save the exact bytes under a speculative write, even in unused parts
// of a physical page. On return the live planes describe row zero. Each
// shadow instead holds a candidate commit. A rejected row, a stop ID,
// a yield or a cancelled callback can simply discard the shadow.
struct verify_storage {
    float * state, * history, * rollback, * hidden, * trace;
    verify_suffix * suffix;
    static constexpr int ns = GDP_LAYERS*NS, nh = GDP_LAYERS*NH;

    enum op { save, swap, commit };
    template<op O, class T>
    __device__ static __forceinline__ void move(T & live, T & shadow) {
        if constexpr (O == save) shadow = live;
        if constexpr (O == swap) { T tmp = live; live = shadow; shadow = tmp; }
        if constexpr (O == commit) live = shadow;
    }
    template<op O>
    __device__ __forceinline__ void transfer(const ref_layer * layers, router_ties * ties, int pos, int t) const {
        const int tid = blockDim.x*blockIdx.x+threadIdx.x, size = gridDim.x*blockDim.x;
        auto * plane = rollback + (t-1)*(ns+nh);
        auto & s = suffix[t-1];
        for (int i = tid; i < ns; i += size) move<O>(state[i], plane[i]);
        for (int i = tid; i < nh; i += size) move<O>(history[i], plane[ns+i]);
        if (tid < NL) move<O>(ties[tid], s.ties[tid]);
        for (int i = tid; i < NL*HD; i += size) {
            const int layer = i/HD, j = i%HD;
            const auto & kv = layers[layer].cache;
            if (!kv.key) continue;
            const int p = kv.phys(pos+t);
            auto & dst = s.kv[layer];
            move<O>(kv.key[p][j], dst.key[j]);
            move<O>(kv.value[p][j], dst.value[j]);
            if (j < IDX_DIM) move<O>(kv.index[p][j], dst.index[j]);
        }
    }
};

inline verify_storage verify_buffers(engine_card & k) {
    return {k.state[0], k.history[0], k.rollback, k.mtp_hidden, k.verify_trace, k.suffix};
}

// The test override changes the proposed ID, never the target's verdict.
// The real proposal and its logits remain available for comparison.
__host__ __device__ inline int proposal(int draft, int target, int force) {
    return force ? (target + int(force < 0)) % VOCAB : draft;
}

template<int T>
__global__ void __launch_bounds__(CYCLE_THREADS, 2)
m5_verify(cycle_args a, verify_storage v, int force) {
    static_assert(T >= 2 && T <= VERIFY_ROWS);
    __shared__ cycle_row row;
    __shared__ cycle_input sm;
    // Each row has its own barrier generation. A rejected position can
    // recur as row zero of the next round without reusing its barrier.
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        if (!threadIdx.x) {
            row = a.row;
            row.logits += t*LOCAL_VOCAB;
        }
        __syncthreads();
        cycle_grid g{a, row, sm, a.pos*BARRIER_STRIDE, a.ticket+t*TARGET_SENDS, t, false, v.trace};
        int id = a.id;
        if (t) {
            const int draft = a.control[VERIFY_ROWS+t-1].result.winner.id;
            id = proposal(draft, a.control[t-1].result.winner.id, force);
            v.transfer<verify_storage::save>(a.layers, row.ties, a.pos, t);
        }
        g.embed(id);
        for (int i = 0; i < NL; ++i) g.block(i);
        g.head();
        for (int j = g.tid(); j < D; j += g.size()) v.hidden[t*D+j] = row.b->xn[j];
        g.bar(phase::head);
        if (t == T-1) for (int u = t; u > 0; --u) {
            v.transfer<verify_storage::swap>(a.layers, row.ties, a.pos, u);
            g.bar();
        }
    }
}

__global__ void promote_row(verify_storage v, const ref_layer * layers, router_ties * ties,
                            int pos, int t, float * logits) {
    v.transfer<verify_storage::commit>(layers, ties, pos, t);
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < LOCAL_VOCAB; i += gridDim.x*blockDim.x)
        logits[i] = logits[t*LOCAL_VOCAB+i];
}

struct mtp_round {
    int draft, first, second;
    bool accepted;
};

template<class Kernel> inline int resident_blocks(engine_card & k, Kernel kernel) {
    int active, cu;
    ref_check(hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, k.dev), "MTP CU count");
    ref_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, CYCLE_THREADS, 0), "MTP residency");
    if (active < 1 || cu < LOCAL_Q) throw std::runtime_error("no resident MTP grid");
    return std::min(cu*std::min(active,2), INDEX_K/(CYCLE_THREADS/WAVE));
}

inline mtp_round launch_mtp(ref_engine & e, int id, int pos, bool trace, int force) {
    if (!e.mtp || pos < 0 || pos+1 >= e.capacity) throw std::runtime_error("invalid MTP round");
    for (auto & k : e.card) if (!k.verify_blocks) {
        k.on();
        k.draft_blocks = resident_blocks(k, m5_draft);
        k.verify_blocks = resident_blocks(k, m5_verify<2>);
    }
    for (int c : {0,1}) {
        auto & k = e.card[c];
        k.on();
        auto a = cycle_arguments(e, c, id, pos, trace);
        auto draft = a;
        draft.control += VERIFY_ROWS;
        draft.row.logits = k.draft_logits;
        m5_draft<<<k.draft_blocks,CYCLE_THREADS>>>(draft, k.nextn, k.mtp_hidden, k.draft_hidden);
        ref_check(hipGetLastError(), "MTP draft");
        a.ticket += DRAFT_SENDS;
        m5_verify<2><<<k.verify_blocks,CYCLE_THREADS>>>(a, verify_buffers(k), force);
        ref_check(hipGetLastError(), "MTP verify");
    }
    cycle_control result[2][VERIFY_ROWS+1];
    for (int c : {0,1}) {
        auto & k = e.card[c];
        k.on();
        ref_check(hipMemcpy(result[c], k.control, sizeof(result[c]), hipMemcpyDeviceToHost), "MTP result");
    }
    for (int t : {VERIFY_ROWS, 0, 1}) {
        e.link.ticket += t == VERIFY_ROWS ? DRAFT_SENDS : TARGET_SENDS;
        for (int c : {0,1}) {
            const auto & r = result[c][t].result;
            if (r.error[1] || r.ticket != e.link.ticket || r.barriers+VERIFY_ROWS >= BARRIER_STRIDE ||
                unsigned(r.winner.id) >= VOCAB ||
                memcmp(&r.winner, &result[0][t].result.winner, sizeof(ref_choice)))
                throw std::runtime_error("invalid MTP exchange or winner on card " + std::to_string(c) +
                                         " row " + std::to_string(t));
        }
    }
    auto * r = result[0];
    const int draft = r[VERIFY_ROWS].result.winner.id, first = r[0].result.winner.id;
    return {draft, first, r[1].result.winner.id, first == proposal(draft, first, force)};
}

// Commit only a token the caller actually consumes. Row zero already
// has its predictor KV from m5_draft. A promoted token (or a single
// decode at the window edge) still needs its own KV, using the preceding
// target hidden. No draft forward is needed for a discarded suffix.
inline void advance_nextn(ref_engine & e, int id, int pos, bool promote) {
    for (auto & k : e.card) {
        k.on();
        if (promote) promote_row<<<256,256>>>(verify_buffers(k), k.device_layers, k.ties, pos-1, 1, k.logits);
        copy_hidden(k.rows->xn, promote ? k.mtp_hidden+D : k.cycle_rows->xn);
        seed_nextn(k, e.hp, &id, pos, 1);
    }
}

inline int decode_one(ref_engine & e, int id, int pos, int row) {
    int next = decode_token(e, id, pos, row);
    if (e.mtp) advance_nextn(e, id, pos, false);
    return next;
}
