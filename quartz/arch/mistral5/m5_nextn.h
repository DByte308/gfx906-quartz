// llama.cpp 574eca8, nemochonk.cpp build_mtp. Input at position t is
// token[t] and the *target's* output_norm[t-1], zero for the first token.
// The predictor has its own paged attention cache, with no position shift.
#pragma once
#pragma clang fp contract(off)

inline void copy_hidden(float * dst, const float * src) {
    ref_check(hipMemcpyAsync(dst, src, D*sizeof(float), hipMemcpyDeviceToDevice), "NextN hidden");
}

// The head has released k.packed. Keep the Q8_0 scales in their original
// binary16 representation until the dot, with one layout for both panels.
struct alignas(16) nextn_q8 {
    int8_t values[2*D];
    __half scales[2*D/32];
};
static_assert(sizeof(nextn_q8) + sizeof(int) <= sizeof(q8_input));

__device__ __forceinline__ double nextn_sum(double sum) {
    static_assert(order::decode_rms == order::kind::tree_f64 &&
                  order::decode_layer_norm == order::kind::tree_f64 &&
                  order::decode_rms_threads == 4*WAVE);
    __shared__ double part[4];
    for (int d = WAVE/2; d; d /= 2) sum += __shfl_xor(sum, d, WAVE);
    __syncthreads();
    if (!(threadIdx.x % WAVE)) part[threadIdx.x / WAVE] = sum;
    __syncthreads();
    return (part[0]+part[2])+(part[1]+part[3]);
}

// Run the four waves emulated by ref_decode_norm together. Each thread
// keeps its stride-256 column in registers through the Q8_0 conversion.
template<bool Input>
__global__ void nextn_pack(const activations * rows, nextn_q8 * panel, float eps,
                           const float * norm, const float * hnorm = nullptr, const float * prev = nullptr,
                           q8_matrix embedding = {}, const int * ids = nullptr,
                           const float * images = nullptr) {
    constexpr int T = order::decode_rms_threads;
    static_assert(D % T == 0);
    const int t = blockIdx.y, off = blockIdx.x * D;
    const float * weight = off ? hnorm : norm;
    const float * x = Input ? (t ? rows[t-1].xn : prev) : rows[t].routed;
    float v[D/T];
    double ss = 0;
    #pragma unroll
    for (int j = 0; j < D/T; ++j) {
        const int i = threadIdx.x + j*T;
        v[j] = Input && !off ? prompt_embed(embedding, images, ids[t], i) : x[i];
        ss += double(v[j]*v[j]);
    }
    const float inv = 1.f/sqrtf(float(nextn_sum(ss)/D)+eps);
    #pragma unroll
    for (int j = 0; j < D/T; ++j) {
        const int i = threadIdx.x + j*T;
        const float a = (v[j]*inv)*weight[i];
        const float hi = qz_amax32(fabsf(a));
        if (!(i%32)) panel[t].scales[(off+i)/32] = __float2half_rn(hi / 127.f);
        panel[t].values[off+i] = int8_t(nearbyintf(a * (hi ? 127.f / hi : 0.f)));
    }
}

// One 16 x 16 tile. Eight lanes share a 4 x 2 microtile. The first
// two waves fetch the Q8 inputs and the other two fetch the weights.
// Each 32-byte block is staged once, then reused across 16 outputs.
template<int K>
__global__ void __launch_bounds__(256)
nextn_project(const nextn_q8 * panel, int n, activations * rows, q8_matrix w,
              q8_matrix value = {}, q8_matrix index = {}) {
    static_assert(order::mtp_eh == order::kind::lane64 && order::mtp_dense == order::kind::lane64);
    static_assert((K == 2*D || K == D) && D == 3072 && HD % 16 == 0 && IDX_DIM % 16 == 0);
    constexpr int G = 8, P = K/32, NR = 4, NC = 2;
    const int first = (blockIdx.y*8 + blockIdx.x%8)*16;
    if (first >= n) return;
    int col = blockIdx.x/8*16;
    float * dst = rows->routed;
    if constexpr (K == D) {
        // The three matrices share a pack. No tile straddles a boundary.
        if (col >= 2*HD) { w = index; col -= 2*HD; dst = rows->index_key; }
        else if (col >= HD) { w = value; col -= HD; dst = rows->value; }
        else dst = rows->key;
    }
    const int id = threadIdx.x, lane = id%G, row = id/G;
    const int m = row/(16/NC)*NR, o = row%(16/NC)*NC;
    const bool wt = __builtin_amdgcn_readfirstlane(id) >= 16*G;
    const unsigned src = wt ? col+row-16 : min(first+row, n-1);
    const unsigned voff = src*(wt ? K : sizeof(nextn_q8)) + lane*32;
    const unsigned soff = src*(wt ? P*2 : sizeof(nextn_q8)) + lane*2;
    const auto rv = m5_buf_rsrc(wt ? w.values : panel->values, 0xffffffffu);
    const auto rs = m5_buf_rsrc(wt ? w.scales : panel->scales, 0xffffffffu);
    __shared__ qz_v4u buf[2][32][2][G];
    __shared__ unsigned sc[2][32][G];
    qz_v4u lo, hi;
    unsigned scale;
    auto load = [&](int g) {
        lo = __builtin_amdgcn_raw_buffer_load_b128(rv, voff, g*32, 0);
        hi = __builtin_amdgcn_raw_buffer_load_b128(rv, voff+16, g*32, 0);
        scale = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, g*2, 0);
    };
    auto stage = [&](int b) {
        buf[b][row][0][lane] = lo;
        buf[b][row][1][lane] = hi;
        sc[b][row][lane] = scale;
        __syncthreads();
    };
    load(0);
    stage(0);
    int b = 0;
    float left[NR][NC], total[NR][NC], upper[NR][NC];
    // Visit groups of eight logical lanes in bit-reversed order:
    // 0,32,16,48,8,40,24,56. Within each lane, visit b, b+64, ...
    // Pairing adjacent groups therefore implements XOR 32, then 16, then 8.
    #pragma unroll 2
    for (int t = 0; t < 8; ++t) {
        const int start = __brev(t) >> 26;
        const int next = __brev(t+1) >> 26;
        float part[NR][NC] = {};
        #pragma unroll 1
        for (int k = start; k < P; k += 64) {
            if (k+64 < P || t < 7) load(k+64 < P ? k+64 : next);
            qz_v4u a[NR][2], z[NC][2];
            float sa[NR], sz[NC];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                a[r][0] = buf[b][m+r][0][lane];
                a[r][1] = buf[b][m+r][1][lane];
                sa[r] = __half2float(__ushort_as_half(sc[b][m+r][lane]));
            }
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                z[c][0] = buf[b][16+o+c][0][lane];
                z[c][1] = buf[b][16+o+c][1][lane];
                sz[c] = __half2float(__ushort_as_half(sc[b][16+o+c][lane]));
            }
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    int d;
                    DOT4Z(d, a[r][0].x, z[c][0].x);
                    DOT4(d, a[r][0].y, z[c][0].y);
                    DOT4(d, a[r][0].z, z[c][0].z);
                    DOT4(d, a[r][0].w, z[c][0].w);
                    DOT4(d, a[r][1].x, z[c][1].x);
                    DOT4(d, a[r][1].y, z[c][1].y);
                    DOT4(d, a[r][1].z, z[c][1].z);
                    DOT4(d, a[r][1].w, z[c][1].w);
                    part[r][c] += (float(d)*sz[c])*sa[r];
                }
            }
            b ^= 1;
            if (k+64 < P || t < 7) stage(b);
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (!(t&1)) left[r][c] = part[r][c];
                else if (t == 1) total[r][c] = left[r][c]+part[r][c];
                else if (t == 3) total[r][c] += left[r][c]+part[r][c];
                else if (t == 5) upper[r][c] = left[r][c]+part[r][c];
                else total[r][c] += upper[r][c]+(left[r][c]+part[r][c]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            float x = total[r][c];
            x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x101f)); // XOR 4
            x += qz_dpp<0x4E>(x); // XOR 2
            x += qz_dpp<0xB1>(x); // XOR 1
            if (!lane && first+m+r < n) dst[(first+m+r)*LD+col+o+c] = x;
        }
    }
}

// Use the authoritative local page map for every replica. The peer is
// write-only, and the ranks seed disjoint logical rows. Later steps
// send the same rows to one more peer each, with no local cache.
__global__ void nextn_store(const activations * rows, int start, ref_kv cache, ref_kv peer,
                            const float * weight, const float * bias, float eps) {
    static_assert(HD == order::decode_rms_threads && IDX_DIM <= HD);
    const int t = blockIdx.x, i = threadIdx.x, pos = start+t;
    const int at = cache.phys(pos), row = cache.row(pos);
    const float x = i < IDX_DIM ? rows[t].index_key[i] : 0.f;
    const float mean = float(nextn_sum(x)) / IDX_DIM;
    const float v = i < IDX_DIM ? x-mean : 0.f;
    const float inv = 1.f/sqrtf(float(nextn_sum(double(v*v))/IDX_DIM)+eps);
    const __half key = __float2half_rn(rows[t].key[i]);
    const __half val = __float2half_rn(rows[t].value[i]);
    if (cache.key && cache.owns(pos)) {
        cache.key[row][i] = key;
        cache.value[row][i] = val;
    }
    if (peer.key && peer.owns(pos)) {
        peer.key[row][i] = key;
        peer.value[row][i] = val;
    }
    if (i < IDX_DIM) {
        const __half idx = __float2half_rn((v*inv)*weight[i]+bias[i]);
        if (cache.key) cache.index[at][i] = idx;
        if (peer.key) peer.index[at][i] = idx;
    }
    if (peer.key) __threadfence_system();
}

inline void seed_nextn(ref_engine & e, const int * ids, int start, int n, bool stage, int mid) {
    // Split only replicated work, on whole tiles.
    const bool split = qz_link == QZ_LINK_P2P && n >= 16*QZ_NC;
    auto cut = [&](int c) { return c == QZ_NC ? n : (n*c/QZ_NC+8)/16*16; };
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = e.card[c];
        k.on();
        const int first = split ? cut(c) : 0;
        const int count = split ? cut(c+1)-first : n;
        const auto & l = k.layers[NL];
        auto * b = k.rows + first;
        auto * h = k.mtp_hidden;
        auto * panel = reinterpret_cast<nextn_q8 *>(k.packed);
        // The assignment plan can overlap k.packed at non-tile chunk
        // capacities. The compact scales leave space for all IDs here.
        auto * tokens = reinterpret_cast<int *>(panel + count);
        ref_check(hipMemcpyAsync(tokens, ids+first, count*sizeof(int), hipMemcpyHostToDevice), "NextN prompt IDs");
        const int tiles = (count+127)/128;
        nextn_pack<true><<<dim3(2,count),256>>>(b, panel, e.hp.rms_eps, k.nextn.enorm, k.nextn.hnorm,
                                                first ? k.rows[first-1].xn : h, k.embedding, tokens, e.images);
        nextn_project<2*D><<<dim3(D/16*8,tiles),256>>>(panel, count, b, k.nextn.eh);
        nextn_pack<false><<<dim3(1,count),256>>>(b, panel, e.hp.rms_eps, l.attn.norm);
        nextn_project<D><<<dim3((2*HD+IDX_DIM)/16*8,tiles),256>>>(panel, count, b, l.k, l.v, l.index_k);

        // Snapshots describe the full trunk chunk even when this rank
        // computed only a slice of the seed. Keep P-1 live until promotion.
        if (mid >= 0) copy_hidden(h+D, mid ? k.rows[mid-1].xn : h);
        if (stage) copy_hidden(h+2*D, k.rows[n-1].xn);
        if (n > int(stage)) copy_hidden(h, k.rows[n-1-int(stage)].xn);
    }
    // One peer per step. Each step releases the old generation on both
    // sides before it writes, and all pushes join before any consumer.
    const int steps = split ? QZ_NC : 2;
    for (int step = 1; step < steps; ++step) {
        if (split) e.link.barrier(e.link.available, step);
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            const auto & l = k.layers[NL];
            const int first = split ? cut(c) : 0;
            const int count = split ? cut(c+1)-first : n;
            auto cache = l.cache, peer = split ? e.card[c^step].layers[NL].cache : ref_kv{};
            if (step > 1) cache.key = nullptr;
            nextn_store<<<count,HD>>>(k.rows+first, start+first, cache, peer, l.k_norm, l.k_bias, e.hp.ln_eps);
        }
    }
    if (split) for (int step = 1; step < QZ_NC; ++step) e.link.barrier(e.link.delivered, step);
}

// Independent single-row R1. No HC mix in blk.40. The router sees the
// pre-attention projection, while the shared expert sees the residual.
inline int ref_engine::nextn(int id, int pos, int tap) {
    if (!mtp || pos < 0 || pos >= capacity) throw std::runtime_error("invalid NextN row");
    const float eps = hp.rms_eps;
    if (tap >= 0) {
        save(tap, NL, "token_pos", std::vector<int>{id, pos});
        replicated(tap, NL, "previous", [](auto & k) { return k.mtp_hidden; }, D);
    }
    for (auto & k : card) {
        k.on();
        auto * b = k.b = k.rows;
        k.x = k.exchange;
        const auto & l = k.layers[NL];
        ref_embed<<<1,WAVE>>>(k.embedding, id, b->streams);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->streams, D, eps, k.nextn.enorm);
        ref_decode_norm<<<1,WAVE>>>(k.mtp_hidden, b->streams+D, D, eps, k.nextn.hnorm);
        k.quantize(b->streams, 2*D);
        k.decode_project(k.nextn.eh, b->streams);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->xn, D, eps, l.attn.norm);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->routed, D, eps, l.pre_exp_norm);
        k.quantize(b->xn, D);
        k.mqa(l, pos, hp.ln_eps);
        if (KV_NC == 1) k.decode_project(l.out, k.x->part);
    }
    join_heads(NL);
    reduce(D);
    if (tap >= 0) mixer_taps(tap, NL, pos);
    for (auto & k : card) {
        k.on();
        auto * b = k.b;
        ref_sum<<<1,WAVE>>>(b->streams, k.x->update, b->streams, D);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->xn, D, eps, k.layers[NL].ffn.norm);
        k.experts(NL, hp);
    }
    reduce(LATENT);
    if (tap >= 0) router_taps(tap, NL);
    for (int c = 0; c < QZ_NC; ++c) {
        card[c].on();
        card[c].finish_moe(NL, c, eps);
    }
    reduce(D);
    for (int c = 0; c < QZ_NC; ++c) {
        auto & k = card[c];
        k.on();
        auto * b = k.b;
        ref_sum<<<1,WAVE>>>(b->streams, k.x->update, b->streams, D);
        ref_decode_norm<<<1,WAVE>>>(b->streams, b->xn, D, eps, k.nextn.head_norm);
        k.quantize(b->xn, D);
        k.decode_project(k.head, k.logits);
        ref_argmax<<<1,WAVE>>>(k.logits, c*LOCAL_VOCAB, &k.winner->local);
    }
    return merge_head(tap);
}
