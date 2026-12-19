// Request-local sampling. The target and NextN use the same position
// key. A discarded verify row never consumes a draw from either stream.
#pragma once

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
            qz_topk_rows<<<QZ_TOPK_NB,256>>>(src, LOCAL_VOCAB, c*LOCAL_VOCAB, candidates(k));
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
