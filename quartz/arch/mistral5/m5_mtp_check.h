// MSCHK for the fused pair. R1 runs first with separate activations,
// then all modified inputs are restored, including the previously unused
// physical KV rows. Verify both candidates even if the draft is rejected.
#pragma once

struct mtp_check : cycle_check {
    struct frame {
        bytes state, history, ties, hidden, logits;
        verify_suffix::kv_row kv[NLA];
    } before[QZ_NC], after[2][QZ_NC], draft[QZ_NC];
    std::vector<float> streams[2];

    static void recurrent(engine_card & k, frame & f, bool load) {
        auto plane = [&](void * ptr, bytes & data, size_t n) {
            if (load) restore(ptr, data);
            else data = read(ptr, n);
        };
        plane(k.state, f.state, GDP_LAYERS*sizeof(*k.state));
        plane(k.history, f.history, GDP_LAYERS*sizeof(*k.history));
        plane(k.ties, f.ties, NLA*sizeof(*k.ties));
    }

    static void kv(engine_card & k, int pos, int i, frame & f, bool load) {
        const auto & cache = k.layers[i].cache;
        if (!cache.key) return;
        const int at = k.table.at(pos/PAGE)*PAGE + pos%PAGE;
        auto transfer = [&](auto * dev, auto & host, int at) {
            if (load) ref_check(hipMemcpy(dev+at, host, sizeof(host), hipMemcpyHostToDevice), "MSCHK rewind KV");
            else ref_check(hipMemcpy(host, dev+at, sizeof(host), hipMemcpyDeviceToHost), "MSCHK save KV");
        };
        transfer(cache.index, f.kv[i].index, at);
        if (!cache.owns(pos)) return;
        const int row = at/PAGE*KV_PAGE + pos%PAGE/KV_NC;
        transfer(cache.key, f.kv[i].key, row);
        transfer(cache.value, f.kv[i].value, row);
    }

    void compare_kv(const engine_card & k, int c, int i, const frame & f) const {
        const auto & cache = k.layers[i].cache;
        if (!cache.key) return;
        const int at = k.table.at(pos/PAGE)*PAGE + pos%PAGE;
        compare(i,c,"index",cache.index[at],f.kv[i].index,sizeof(cache.index[at]));
        if (!cache.owns(pos)) return;
        const int row = at/PAGE*KV_PAGE + pos%PAGE/KV_NC;
        compare(i,c,"key",cache.key[row],f.kv[i].key,sizeof(cache.key[row]));
        compare(i,c,"value",cache.value[row],f.kv[i].value,sizeof(cache.value[row]));
    }

    mtp_round check(ref_engine & e, int id, int start, int force, int tap, sampling * draws = nullptr) {
        frame unused[QZ_NC];
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            recurrent(k, before[c], false);
            for (int i = 0; i < NLA; ++i) {
                kv(k, start, i, before[c], false);
                if (i < NL) kv(k, start+1, i, unused[c], false);
            }
        }
        const auto dir = e.tap_dir;
        const auto name = e.prompt;
        if (tap >= 0) {
            e.tap_dir = qz_env_str("QZ_M5_MTP_TAP");
            std::filesystem::create_directories(e.tap_dir);
            e.prompt = "mtp";
        }
        int prediction = e.nextn(id, start, tap);
        if (draws) {
            // R1 leaves its draft in the ordinary logit plane. Choose
            // the second input independently without advancing the RNG.
            auto oracle = draws->draft;
            prediction = sampling::reference(e, oracle, start+1);
        }
        e.tap_dir = dir;
        e.prompt = name;
        auto output = [](engine_card & k, frame & f) {
            f.hidden = read(k.b->xn, D*sizeof(float));
            f.logits = read(k.logits, LOCAL_VOCAB*sizeof(float));
        };
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            output(k, draft[c]);
            kv(k, start, NL, draft[c], false);
        }
        int target[2];
        for (int t : {0,1}) {
            streams[t].resize(QZ_NC*NL*HC*D);
            const int token = t ? proposal(prediction, target[0], force) : id;
            target[t] = e.token(token, start+t, -1, 1, streams[t].data());
            for (int c = 0; c < QZ_NC; ++c) {
                auto & k = e.card[c];
                auto & f = after[t][c];
                k.on();
                recurrent(k, f, false);
                output(k, f);
                for (int i = 0; i < NL; ++i) kv(k, start+t, i, f, false);
            }
        }
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            recurrent(k, before[c], true);
            for (int i = 0; i < NLA; ++i) {
                kv(k, start, i, before[c], true);
                if (i < NL) kv(k, start+1, i, unused[c], true);
            }
            ref_check(hipMemset(k.logits, 0xff, 2*LOCAL_VOCAB*sizeof(float)), "poison verify");
            ref_check(hipMemset(k.draft_logits, 0xff, LOCAL_VOCAB*sizeof(float)), "poison draft");
        }
        const int test_id = force ? proposal(prediction, target[0], force) : -1;
        const auto result = launch_mtp(e, id, start, true, test_id, draws);
        if (prediction != result.draft || (!draws && (target[0] != result.first || target[1] != result.second)))
            throw std::runtime_error("MTP MSCHK winner mismatch");
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            auto match = [&](const char * label, const void * p, const bytes & b) {
                compare(NL,c,label,p,b.data(),b.size());
            };
            pos = start;
            match("draft hidden", k.draft_hidden, draft[c].hidden);
            match("draft logits", k.draft_logits, draft[c].logits);
            compare_kv(k,c,NL,draft[c]);
            for (int t : {0,1}) {
                pos = start+t;
                auto & f = after[t][c];
                match("target hidden", k.mtp_hidden+t*D, f.hidden);
                match("target logits", k.logits+t*LOCAL_VOCAB, f.logits);
                match("GDP", t ? k.rollback : k.state[0], f.state);
                match("history", t ? k.rollback+verify_storage::ns : k.history[0], f.history);
                compare(NL,c,"ties",t ? k.suffix->ties : k.ties,f.ties.data(),NL*sizeof(router_ties));
                for (int i = 0; i < NL; ++i) {
                    compare(i,c,"streams",k.verify_trace+(t*NL+i)*HC*D,
                            streams[t].data()+(i*QZ_NC+c)*HC*D,HC*D*sizeof(float));
                    if (!k.layers[i].cache.key) continue;
                    compare_kv(k,c,i,t ? unused[c] : f);
                    if (!t) continue;
                    const auto & kv = k.suffix->kv[i];
                    compare(i,c,"candidate index",kv.index,f.kv[i].index,sizeof(kv.index));
                    if (!k.layers[i].cache.owns(pos)) continue;
                    compare(i,c,"candidate key",kv.key,f.kv[i].key,sizeof(kv.key));
                    compare(i,c,"candidate value",kv.value,f.kv[i].value,sizeof(kv.value));
                }
            }
        }
        return result;
    }
};
