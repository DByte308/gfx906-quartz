// Request-local sampling. The target and NextN use the same position
// key. A discarded verify row never consumes a draw from either stream.
#pragma once

// Each block selects 64 from one equal, full shard. Keep keys in
// registers through the four radix passes. Each lane owns consecutive
// token IDs, so an exclusive scan also resolves cutoff ties by ID.
constexpr int TOPK_THREADS = 1024;

__device__ __forceinline__ unsigned topk_scan(unsigned n, int lane) {
    #pragma unroll
    for (int d = 1; d < WAVE; d *= 2) {
        const unsigned left = __shfl_up(n, d, WAVE);
        if (lane >= d) n += left;
    }
    return n;
}

__global__ void __launch_bounds__(TOPK_THREADS)
m5_topk_rows(const float * logits, int id0, float2 * out) {
    constexpr int chunk = LOCAL_VOCAB/QZ_TOPK_NB, items = chunk/TOPK_THREADS;
    constexpr int copies = 4;
    static_assert(LOCAL_VOCAB == QZ_TOPK_NB*TOPK_THREADS*items && items%4 == 0);
    static_assert(chunk < 65536 && chunk >= QZ_TOPK);
    // Spread hot high-byte bins over four banks by padding the stride.
    __shared__ unsigned hist[copies][257], prefix, need, totals[TOPK_THREADS/WAVE];
    const int tx = threadIdx.x, lane = tx%WAVE, wave = tx/WAVE;
    const int first = blockIdx.x*chunk + tx*items;
    float v[items];
    unsigned key[items];
    #pragma unroll
    for (int i = 0; i < items; i += 4) {
        const auto a = *(qz_gu4 *)(logits + first+i);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = __uint_as_float(a[j]);
            v[i+j] = x;
            key[i+j] = qz_fkey(x == 0.f ? 0.f : x);
        }
    }
    if (!tx) { prefix = 0; need = QZ_TOPK; }
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tx; i < copies*256; i += TOPK_THREADS) hist[i/256][i%256] = 0;
        __syncthreads();
        const unsigned pre = prefix, mask = 0xffffff00u << shift;
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            if ((key[i] & mask) == pre)
                atomicAdd(&hist[tx%copies][(key[i] >> shift) & 255], 1u);
        }
        __syncthreads();
        if (wave == 0) {
            // Four adjacent bins per lane, ordered from largest to smallest.
            const int bin = 255 - lane*4;
            const unsigned rank = need;
            unsigned count[4] = {};
            #pragma unroll
            for (int r = 0; r < copies; ++r) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) count[j] += hist[r][bin-j];
            }
            const unsigned n = count[0]+count[1]+count[2]+count[3];
            unsigned before = topk_scan(n, lane)-n;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (before < rank && rank <= before+count[j]) {
                    prefix = pre | (unsigned(bin-j) << shift);
                    need = rank-before;
                }
                before += count[j];
            }
        }
        __syncthreads();
    }

    // Pack two counts into one scan. Neither can carry into the other.
    const unsigned cut = prefix, equal = need;
    unsigned n = 0;
    #pragma unroll
    for (int i = 0; i < items; ++i)
        n += key[i] > cut ? 65536u : unsigned(key[i] == cut);
    const unsigned sum = topk_scan(n, lane);
    if (lane == WAVE-1) totals[wave] = sum;
    __syncthreads();
    unsigned prev = sum-n;
    #pragma unroll
    for (int w = 0; w < TOPK_THREADS/WAVE; ++w)
        if (w < wave) prev += totals[w];
    unsigned gt = prev >> 16, eq = prev & 65535;
    out += blockIdx.x*QZ_TOPK;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const float2 pair = make_float2(v[i], __int_as_float(id0+first+i));
        if (key[i] > cut) out[gt++] = pair;
        if (key[i] == cut && eq < equal) out[QZ_TOPK-equal+eq++] = pair;
    }
}

struct sampling {
    qz_sampler target, draft;
    const bool check;
    static constexpr int count = QZ_TOPK_NB * QZ_TOPK;

    sampling(const qz_sampling & spec, bool keyed) : check(qz_env_on("QZ_M5_MSCHK")) {
        for (auto * s : {&target, &draft}) {
            s->set(&spec);
            s->keyed = keyed;
            s->ncard = QZ_NC;
        }
        // As in qwen4, only the optional stateful sampler needs a
        // separate draft RNG. Keyed draws use spec.seed for both.
        if (!keyed) draft.rng.seed(spec.seed ^ 0x5bd1e995u);
    }

    // The indexer tile is dead after the head projection on this
    // stream. Its next use follows the blocking readback on all cards.
    static float2 * candidates(engine_card & k) {
        static_assert(count*sizeof(float2) <= INDEX_K*sizeof(*k.index_ids));
        return reinterpret_cast<float2 *>(k.index_ids);
    }

    // MSCHK oracle. Sort the full vocabulary on the host independently
    // of the radix selection. Feed its top 64 to core in a padded row.
    static int reference(ref_engine & e, qz_sampler & s, int pos, bool proposal = false, int row = 0) {
        std::vector<std::pair<float,int>> all;
        all.reserve(VOCAB);
        std::vector<float> logits(LOCAL_VOCAB);
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            const float * src = proposal ? k.draft_logits : k.logits + row*LOCAL_VOCAB;
            ref_check(hipMemcpy(logits.data(), src, LOCAL_VOCAB*sizeof(float), hipMemcpyDeviceToHost), "MSCHK head");
            for (int i = 0; i < LOCAL_VOCAB; ++i) all.emplace_back(logits[i], c*LOCAL_VOCAB+i);
        }
        std::partial_sort(all.begin(), all.begin()+QZ_TOPK, all.end(), [](auto a, auto b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        s.key0 = pos;
        s.ncard = 1;
        s.tk[0].resize(count);
        for (int i = 0; i < count; ++i) {
            const int id = i < QZ_TOPK ? all[i].second : -1;
            s.tk[0][i].x = i < QZ_TOPK ? all[i].first : -INFINITY;
            memcpy(&s.tk[0][i].y, &id, sizeof(id));
        }
        return s.sample_row(0);
    }

    // pos is the absolute index of the token being drawn, including
    // the restored prefix. row selects a target logit plane, not a key.
    int pick(ref_engine & e, int pos, bool proposal = false, int row = 0) {
        auto & s = proposal ? draft : target;
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            const float * src = proposal ? k.draft_logits : k.logits + row*LOCAL_VOCAB;
            m5_topk_rows<<<QZ_TOPK_NB, TOPK_THREADS>>>(src, c*LOCAL_VOCAB, candidates(k));
            ref_check(hipGetLastError(), "sample top-k");
        }
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            s.tk[c].resize(count);
            ref_check(hipMemcpy(s.tk[c].data(), candidates(k), count*sizeof(float2), hipMemcpyDeviceToHost),
                      "sample candidates");
        }
        s.key0 = pos;
        if (!check) return s.sample_row(0);
        auto oracle = s;
        const int want = reference(e, oracle, pos, proposal, row);
        const int id = s.sample_row(0);
        if (s.cand != oracle.cand || id != want)
            throw std::runtime_error("MSCHK top-k or sample mismatch at " + std::to_string(pos));
        return id;
    }

    // Coupled picks, as in qwen4's keyed MTP path. The target's own
    // draw is always emitted, even if the proposal disagrees.
    qz_spec_out accept(ref_engine & e, int pos, int proposed) {
        const int id = pick(e, pos);
        return {id, id == proposed};
    }
};
