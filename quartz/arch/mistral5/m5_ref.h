// R1 TP2 driver. Included inside namespace m5, after m5_ref_kernels.h.
// Only scripts/mistral5_ref/r1_run.cpp instantiates this path.
#pragma once

static_assert(QZ_NC == 2, "R1 currently implements TP2");
constexpr int MQA_LAYERS = 8;

inline void ref_check(hipError_t error, const char * call) {
    if (error != hipSuccess) throw std::runtime_error(std::string(call) + ": " + hipGetErrorString(error));
}
#define M5_HIP(call) ref_check((call), #call)

struct ref_hc {
    const float * read, * norm, * mix, * write;
};

struct ref_layer {
    ref_hc attn, ffn;
    q8_matrix q, k, v, gate, alpha, beta, out, up, down;
    const float * conv, * dt, * a, * norm;
    ref_kv * cache;
    q8_matrix index_k, index_q;
    const float * k_norm, * k_bias, * q_norm, * q_bias, * index_proj;
    const float * shortcut, * pre_exp_norm, * router, * bias, * routed_norm;
    q8_matrix latent_down, latent_up;
    mx_matrix exp_up, exp_down;
};

struct ref_buffers {
    float state[NL][HEADS * STATE * V];
    float history[NL][(CONV - 1) * CHANNELS];
    float streams[HC * D], read[D], xn[D], part[D], update[D];
    float qkv[CHANNELS], mixed[CHANNELS], gate[VO], alpha[HEADS], beta[R * HEADS];
    float output[VO], ff[LOCAL_FF];
    q8_input input;
    ref_kv kv[MQA_LAYERS];
    float query[LOCAL_Q * HD], key[HD], value[HD], scores[LOCAL_Q * REF_CTX], heads[LOCAL_Q * HD];
    float index_key[IDX_DIM], index_query[IDX_HEADS * IDX_DIM], index_weight[IDX_HEADS], index_scores[REF_CTX];
    int32_t index_ids[INDEX_K];
    uint8_t keep[REF_CTX];
    float routed[D], prob[NE], norm_weight[USED], scaled_weight[USED];
    int32_t ids[USED];
    int tied_layer;
    float latent[LATENT], latent_part[D], exp_up[USED * LOCAL_EXP], exp_down[USED * LATENT];
    q8_input exp_input[USED];
    float logits[LOCAL_VOCAB];
    ref_choice local, merged;
};

struct ref_card {
    int dev = -1;
    qz_loader loader;
    ref_buffers * b = nullptr;
    q8_matrix embedding{}, head{};
    const float * head_read = nullptr, * head_norm = nullptr;
    ref_layer layers[NL]{};

    void on() const { M5_HIP(hipSetDevice(dev)); }

    ~ref_card() {
        if (dev < 0 || hipSetDevice(dev) != hipSuccess) return;
        if (b) (void) qz_dfree(b);
        for (const auto & t : loader.ts) {
            if (t.shared) continue;
            for (void * p : {t.vals, t.scal}) {
                if (!p) continue;
                if (t.host) (void) qz_host_free(p);
                else (void) qz_dfree(p);
            }
        }
    }

    // Bind once, outside the token loop. check_tensors validated all file shapes.
    void bind(const hparams & hp) {
        on();
        M5_HIP(qz_dmalloc(&b, sizeof(*b), "r1"));
        M5_HIP(hipMemset(b, 0, sizeof(*b)));
        std::string prefix;
        auto tensor = [&](const char * suffix, ggml_type type) -> const qz_dev_tensor & {
            const std::string name = prefix + suffix;
            const auto * t = loader.get(name.c_str());
            if (!t || !t->vals || t->type != type || (type != GGML_TYPE_F32 && !t->scal))
                throw std::runtime_error("missing or invalid weight " + name);
            return *t;
        };
        auto f = [&](const char * name) { return (const float *) tensor(name, GGML_TYPE_F32).vals; };
        auto q = [&](const char * name) {
            const auto & t = tensor(name, GGML_TYPE_Q8_0);
            return q8_matrix{(const int8_t *) t.vals, (const __half *) t.scal, (int) t.ne1, (int) t.ne0};
        };
        auto mx = [&](const char * name) {
            const auto & t = tensor(name, GGML_TYPE_MXFP4);
            return mx_matrix{(const uint8_t *) t.vals, (const uint8_t *) t.scal, int(t.ne1 / NE), int(t.ne0)};
        };
        embedding = q("token_embd.weight");
        head_read = f("hc_head_read.weight");
        head_norm = f("output_norm.weight");
        head = q("output.weight");
        int slot = 0;
        for (int i = 0; i < NL; ++i) {
            prefix = "blk." + std::to_string(i) + ".";
            auto & l = layers[i];
            l.attn = {f("hc_attn_read.weight"), f("attn_norm.weight"), f("hc_attn_mix.weight"), f("hc_attn_write.weight")};
            l.q = q("attn_q.weight"); l.k = q("attn_k.weight"); l.v = q("attn_v.weight");
            l.out = q("attn_output.weight");
            const auto & layout = hp.layers[i];
            if (layout.recurrent()) {
                l.gate = q("attn_gate.weight");
                l.alpha = q("ssm_alpha.weight"); l.beta = q("ssm_beta.weight");
                l.conv = f("ssm_conv1d.weight"); l.dt = f("ssm_dt.bias");
                l.a = f("ssm_a.weight"); l.norm = f("ssm_norm.weight");
            } else {
                if (slot >= MQA_LAYERS) throw std::runtime_error("too many MQA layers");
                l.cache = &b->kv[slot++];
                l.index_k = q("indexer.attn_k.weight"); l.index_q = q("indexer.attn_q_b.weight");
                l.k_norm = f("indexer.k_norm.weight"); l.k_bias = f("indexer.k_norm.bias");
                l.q_norm = f("indexer.q_norm.weight"); l.q_bias = f("indexer.q_norm.bias");
                l.index_proj = f("indexer.proj.weight");
            }
            if (!layout.n_ff && !layout.n_ff_exp) continue;
            l.ffn = {f("hc_ffn_read.weight"), f("ffn_norm.weight"), f("hc_ffn_mix.weight"), f("hc_ffn_write.weight")};
            if (layout.n_ff) {
                l.up = q("ffn_up.weight"); l.down = q("ffn_down.weight");
            } else {
                l.shortcut = f("hc_moe_read.weight"); l.pre_exp_norm = f("ffn_pre_exp_norm.weight");
                l.router = f("ffn_gate_inp.weight"); l.bias = f("exp_probs_b.bias");
                l.latent_down = q("ffn_latent_down.weight"); l.latent_up = q("ffn_latent_up.weight");
                l.exp_up = mx("ffn_up_exps.weight"); l.exp_down = mx("ffn_down_exps.weight");
                l.routed_norm = f("ffn_routed_norm.weight");
                l.up = q("ffn_up_shexp.weight"); l.down = q("ffn_down_shexp.weight");
            }
        }
    }

    void read(const float * weights, const float * norm, float eps, float * dst) {
        ref_read<<<1, WAVE>>>(b->streams, weights, b->read);
        ref_norm<<<1, WAVE>>>(b->read, dst, D, eps, norm);
    }

    void quantize(const float * x, int n) {
        ref_quantize<<<n / 32, 32>>>(x, &b->input);
    }

    void project(q8_matrix w, float * y) {
        ref_matvec<<<w.rows, 8>>>(w, &b->input, y);
    }

    void mixer(int i, int pos, const hparams & hp) {
        const ref_layer & l = layers[i];
        // Both reads use the incoming streams. Only the shared expert reads
        // the streams after the mixer write.
        if (l.shortcut) read(l.shortcut, l.pre_exp_norm, hp.rms_eps, b->routed);
        read(l.attn.read, l.attn.norm, hp.rms_eps, b->xn);
        quantize(b->xn, D);
        if (l.cache) mqa(l, pos, hp.ln_eps);
        else gdp(l, i, hp);
        project(l.out, b->part);
    }

    // build_mqa sends plain Q/K/V projections into attention. No RoPE.
    void mqa(const ref_layer & l, int pos, float eps) {
        project(l.q, b->query);
        project(l.k, b->key);
        project(l.v, b->value);
        // All four projections share the quantized mixer input. Cache the
        // normalized index key even when all positions are still visible.
        project(l.index_k, b->index_key);
        ref_layer_norm<<<1, WAVE>>>(b->index_key, b->index_key, IDX_DIM, eps, l.k_norm, l.k_bias);
        ref_store_kv<<<1, HD>>>(l.cache, pos, b->key, b->value, b->index_key);
        const uint8_t * mask = nullptr;
        if (pos + 1 > INDEX_K) {
            ref_layer_norm<<<1, WAVE>>>(b->xn, b->read, D, eps, l.q_norm, l.q_bias);
            quantize(b->read, D);
            project(l.index_q, b->index_query);
            ref_f32_project<order::index_proj><<<IDX_HEADS, 32>>>(l.index_proj, b->xn, b->index_weight, 1.f / sqrtf(float(IDX_DIM * IDX_HEADS)));
            ref_index_scores<<<pos + 1, 32>>>(l.cache, b->index_query, b->index_weight, b->index_scores);
            ref_index_select<<<1, 1>>>(b->index_scores, pos + 1, b->index_ids, b->keep);
            mask = b->keep;
        }
        ref_scores<<<dim3(pos + 1, LOCAL_Q), 32>>>(l.cache, b->query, mask, b->scores);
        ref_softmax<<<LOCAL_Q, 8>>>(b->scores, pos + 1);
        ref_attend<<<dim3(HD, LOCAL_Q), 32>>>(l.cache, b->scores, pos + 1, b->heads);
        quantize(b->heads, LOCAL_Q * HD);
    }

    void gdp(const ref_layer & l, int i, const hparams & hp) {
        project(l.q, b->qkv);
        project(l.k, b->qkv + Q);
        project(l.v, b->qkv + QK);
        project(l.alpha, b->alpha);
        project(l.beta, b->beta);
        project(l.gate, b->gate);

        ref_conv<<<(1 + 2 * R) * HEADS, STATE>>>(b->qkv, l.conv, b->history[i], b->mixed);
        ref_silu<<<(1 + R) * HEADS, STATE>>>(b->mixed);
        ref_silu<<<R * HEADS, V>>>(b->mixed + QK);
        ref_norm<<<(1 + R) * HEADS, WAVE>>>(b->mixed, b->mixed, STATE, 1e-6f, nullptr);
        ref_beta<<<R, HEADS>>>(b->beta);
        ref_decay<<<1, HEADS>>>(b->alpha, l.dt, l.a, hp.ssm_decay_min);

        // llama.cpp pads V to 128. Its upper 64 columns start at zero and
        // remain zero, so the active state is stored directly in tap order.
        float * state = b->state[i];
        ref_decay_state<<<HEADS, V>>>(state, b->alpha);
        for (int u = 0; u < R; ++u)
            ref_delta<<<HEADS, V>>>(state, b->mixed + (u + 1) * Q, b->mixed + QK + u * VO, b->beta + u * HEADS);
        ref_query<<<HEADS, V>>>(state, b->mixed, b->output);
        ref_silu<<<HEADS, V>>>(b->gate);
        ref_gate<<<HEADS, V>>>(b->output, b->gate);
        ref_norm<<<HEADS, WAVE>>>(b->output, b->output, V, hp.rms_eps, l.norm);
        quantize(b->output, VO);
    }

    // Dense FFN and shared expert differ only in intermediate width.
    void dense(const ref_layer & l, float eps) {
        read(l.ffn.read, l.ffn.norm, eps, b->xn);
        quantize(b->xn, D);
        project(l.up, b->ff);
        ref_dense_activation<<<1, WAVE>>>(b->ff, l.up.rows);
        quantize(b->ff, l.up.rows);
        project(l.down, b->part);
    }

    void experts(int i, const hparams & hp) {
        const auto & l = layers[i];
        ref_f32_project<order::router_dot><<<NE, 32>>>(l.router, b->routed, b->prob, 1.f);
        ref_sigmoid<<<1, NE>>>(b->prob);
        ref_select<<<1, 1>>>(b->prob, l.bias, b->ids, &b->tied_layer, i);
        ref_weights<<<1, USED>>>(b->prob, b->ids, hp.expert_scale, b->norm_weight, b->scaled_weight);
        quantize(b->routed, D);
        project(l.latent_down, b->latent);
        quantize(b->latent, LATENT);
        ref_expert<false><<<dim3(LOCAL_EXP, USED), 8>>>(l.exp_up, b->ids, &b->input, b->exp_up);
        ref_dense_activation<<<USED, WAVE>>>(b->exp_up, LOCAL_EXP);
        ref_quantize<<<dim3(LOCAL_EXP / 32, USED), 32>>>(b->exp_up, b->exp_input);
        ref_expert<true><<<dim3(LATENT, USED), 8>>>(l.exp_down, b->ids, b->exp_input, b->exp_down);
        ref_expert_sum<<<1, WAVE>>>(b->exp_down, b->scaled_weight, b->part);
    }

    // After summing the routed latent, each card normalizes all 768 values
    // and contracts its own 384. Combine with the shared partial locally.
    void finish_moe(int i, int rank, float eps) {
        const auto & l = layers[i];
        ref_norm<<<1, WAVE>>>(b->update, b->latent, LATENT, eps, l.routed_norm);
        quantize(b->latent + rank * (LATENT / 2), LATENT / 2);
        project(l.latent_up, b->latent_part);
        dense(l, eps);
        ref_sum<order::shared_latent><<<1, WAVE>>>(b->part, b->latent_part, b->part, D);
    }

    void output(int rank, float eps) {
        read(head_read, head_norm, eps, b->xn);
        quantize(b->xn, D);
        project(head, b->logits);
        ref_argmax<<<1, WAVE>>>(b->logits, rank * LOCAL_VOCAB, &b->local);
    }
};

struct ref_engine {
    hparams hp{};
    ref_card card[2];
    std::filesystem::path tap_dir;
    std::string prompt;
    int checked_streams = 0, checked_argmax = 0, written = 0;

    void load(const char * path) {
        qz_gguf g;
        if (!g.open(path) || !parse(g, hp) || !check_tensors(g, hp))
            throw std::runtime_error("invalid Mistral5 GGUF");
        if (qz_dev_select() || qz_ncard != 2 || qz_nphys != 2 || qz_link != QZ_LINK_P2P || !qz_peer_enable())
            throw std::runtime_error("R1 requires two MI50s with peer access");
        auto unused = [](const char * name) { return !strncmp(name, "blk.40.", 7); };
        std::vector<qz_load_target> targets;
        for (int c = 0; c < 2; ++c) {
            ref_card & k = card[c];
            k.dev = qz_dev_of(c);
            k.loader.host = [](const char * name) { return !strcmp(name, "token_embd.weight"); };
            k.loader.skip = [c, unused](const char * name) {
                return unused(name) || (c && !strcmp(name, "token_embd.weight"));
            };
            k.loader.slice = [this, unused](const char * name, int rank, int64_t, qz_slice & s) {
                return !unused(name) && tp_spec(hp, name, rank, s);
            };
            targets.push_back({&k.loader, k.dev, c});
        }
        if (!qz_load_weights(path, g, targets) || !qz_host_share(card[1].loader, card[0].loader, "token_embd.weight"))
            throw std::runtime_error("cannot load R1 weights");
        for (auto & k : card) k.bind(hp);
        sync();
    }

    void sync() {
        for (auto & k : card) {
            k.on();
            M5_HIP(hipGetLastError());
            M5_HIP(hipDeviceSynchronize());
        }
    }

    // Both partials must be ready before either device reads its peer.
    // Keep them live until both sums complete. Each GPU reads the other
    // partial directly, with no intermediate peer-copy buffer to reuse.
    void reduce(int n) {
        sync();
        for (auto & k : card) {
            k.on();
            ref_sum<<<1, WAVE>>>(card[0].b->part, card[1].b->part, k.b->update, n);
        }
        sync();
    }

    void write(int layer, bool ffn) {
        reduce(D);
        for (auto & k : card) {
            k.on();
            auto * b = k.b;
            const auto & hc = ffn ? k.layers[layer].ffn : k.layers[layer].attn;
            ref_write<<<1, WAVE>>>(b->streams, hc.mix, hc.write, b->update);
        }
    }

    template<class T>
    void save(int row, int layer, const char * name, const std::vector<T> & values) {
        const auto file = tap_dir / (prompt + "." + std::to_string(row) + "." + name + (layer < 0 ? "" : "-" + std::to_string(layer)));
        std::ofstream out(file, std::ios::binary);
        out.write((const char *) values.data(), values.size() * sizeof(T));
        out.close();
        if (!out) throw std::runtime_error("cannot write " + file.string());
        ++written;
    }

    bool traced(int row) const {
        return row == 0 || row == 1 || row == 4 || (prompt == "boundary" && row >= 0);
    }

    template<class T>
    void replicated(int row, int i, const char * name, const T * x0, const T * x1, int n) {
        std::vector<T> a(n), b(n);
        card[0].on();
        M5_HIP(hipMemcpy(a.data(), x0, n * sizeof(T), hipMemcpyDeviceToHost));
        card[1].on();
        M5_HIP(hipMemcpy(b.data(), x1, n * sizeof(T), hipMemcpyDeviceToHost));
        if (memcmp(a.data(), b.data(), n * sizeof(T)))
            throw std::runtime_error(std::string(name) + "-" + std::to_string(i) + " differs across cards at row " + std::to_string(row));
        if (traced(row)) save(row, i, name, a);
    }

    // Both snapshots use exactly the same joined layout. Capture the old
    // history and state before the mixer overwrites them in place.
    void recurrent_taps(int row, int i, bool before) {
        constexpr int NS = HEADS * STATE * V, NH = (CONV - 1) * CHANNELS;
        std::vector<float> state(2 * NS), history(2 * NH), local(NH);
        for (int c = 0; c < 2; ++c) {
            card[c].on();
            M5_HIP(hipMemcpy(state.data() + c * NS, card[c].b->state[i], NS * sizeof(float), hipMemcpyDeviceToHost));
            M5_HIP(hipMemcpy(local.data(), card[c].b->history[i], NH * sizeof(float), hipMemcpyDeviceToHost));
            // Time major, join the two halves of each Q, K0..2, V0..2 separately.
            for (int t = 0; t < CONV - 1; ++t) {
                int offset = t * CHANNELS;
                for (int p = 0; p < 1 + 2 * R; ++p) {
                    const int width = p <= R ? Q : VO;
                    std::copy_n(local.data() + offset, width, history.data() + 2 * offset + c * width);
                    offset += width;
                }
            }
        }
        save(row, i, before ? "state_in" : "new_state", state);
        save(row, i, before ? "history_in" : "conv_input", history);
    }

    void mixer_taps(int row, int i, int pos) {
        replicated(row, i, "attn_norm", card[0].b->xn, card[1].b->xn, D);
        if (hp.layers[i].recurrent()) {
            recurrent_taps(row, i, false);
        } else {
            // Include the newly written row so replay can verify its projection
            // and FP16 rounding before using the prefix for attention.
            const auto * a = card[0].layers[i].cache;
            const auto * b = card[1].layers[i].cache;
            replicated(row, i, "key", a->key[0], b->key[0], (pos + 1) * HD);
            replicated(row, i, "value", a->value[0], b->value[0], (pos + 1) * HD);
            replicated(row, i, "indexer_key", a->index[0], b->index[0], (pos + 1) * IDX_DIM);
            if (pos + 1 > INDEX_K) {
                replicated(row, i, "indexer_score", card[0].b->index_scores, card[1].b->index_scores, pos + 1);
                replicated(row, i, "indexer_top_k", card[0].b->index_ids, card[1].b->index_ids, INDEX_K);
            }
        }
    }

    void router_taps(int row, int i) {
        auto * a = card[0].b;
        auto * b = card[1].b;
        replicated(row, i, "ffn_moe_topk", a->ids, b->ids, USED);
        replicated(row, i, "ffn_moe_weights_norm", a->norm_weight, b->norm_weight, USED);
        replicated(row, i, "ffn_moe_weights_scaled", a->scaled_weight, b->scaled_weight, USED);
    }

    int head(int row) {
        for (int c = 0; c < 2; ++c) { card[c].on(); card[c].output(c, hp.rms_eps); }
        sync();
        ref_choice choices[2];
        for (int c = 0; c < 2; ++c) {
            auto & k = card[c];
            k.on();
            auto * b = k.b;
            ref_merge<<<1, 1>>>(&card[0].b->local, &card[1].b->local, &b->merged);
            M5_HIP(hipMemcpy(&choices[c], &b->merged, sizeof(ref_choice), hipMemcpyDeviceToHost));
            int tied;
            M5_HIP(hipMemcpy(&tied, &b->tied_layer, sizeof(tied), hipMemcpyDeviceToHost));
            if (tied) throw std::runtime_error("router score tie at layer " + std::to_string(tied - 1));
        }
        if (memcmp(choices, choices + 1, sizeof(ref_choice)) || choices[0].id >= VOCAB)
            throw std::runtime_error("invalid or unequal merged argmax");
        ++checked_argmax;
        if (!tap_dir.empty() && row >= 0) {
            if (traced(row)) replicated(row, -1, "result_norm", card[0].b->xn, card[1].b->xn, D);
            std::vector<float> logits(VOCAB);
            for (int c = 0; c < 2; ++c) {
                card[c].on();
                M5_HIP(hipMemcpy(logits.data() + c * LOCAL_VOCAB, card[c].b->logits,
                                 LOCAL_VOCAB * sizeof(float), hipMemcpyDeviceToHost));
            }
            if (std::max_element(logits.begin(), logits.end()) - logits.begin() != choices[0].id)
                throw std::runtime_error("merged argmax differs from the joined logits");
            save(row, -1, "logits", logits);
        }
        return choices[0].id;
    }

    // Negative rows are prompt tokens before the first decision.
    int token(int id, int pos, int row) {
        if (pos < 0 || pos >= REF_CTX) throw std::runtime_error("R1 context exceeded");
        for (auto & k : card) {
            k.on();
            ref_embed<<<1, WAVE>>>(k.embedding, id, k.b->streams);
        }
        const bool tap = !tap_dir.empty() && traced(row);
        for (int i = 0; i < NL; ++i) {
            if (tap) {
                replicated(row, i, "l_in", card[0].b->streams, card[1].b->streams, HC * D);
                if (hp.layers[i].recurrent()) recurrent_taps(row, i, true);
            }
            for (auto & k : card) { k.on(); k.mixer(i, pos, hp); }
            write(i, false);
            if (tap) mixer_taps(row, i, pos);
            if (hp.layers[i].n_ff_exp) {
                for (auto & k : card) { k.on(); k.experts(i, hp); }
                reduce(LATENT);
                if (tap) router_taps(row, i);
                for (int c = 0; c < 2; ++c) { card[c].on(); card[c].finish_moe(i, c, hp.rms_eps); }
                write(i, true);
            } else if (hp.layers[i].n_ff) {
                for (auto & k : card) { k.on(); k.dense(k.layers[i], hp.rms_eps); }
                write(i, true);
            }
            if (!tap_dir.empty()) {
                replicated(row, i, "l_out", card[0].b->streams, card[1].b->streams, HC * D);
                ++checked_streams;
            }
        }
        return head(row);
    }
};

#undef M5_HIP
