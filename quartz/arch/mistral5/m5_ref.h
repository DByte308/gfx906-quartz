// Row-at-a-time TP2 forward. Included inside namespace m5 after m5_engine.h.
#pragma once

inline void engine_card::read(const float * weights, const float * norm, float eps, float * dst) {
    ref_read<<<1, WAVE>>>(b->streams, weights, b->read);
    ref_norm<<<1, WAVE>>>(b->read, dst, D, eps, norm);
}

inline void engine_card::quantize(const float * x, int n) {
    ref_quantize<<<n / 32, 32>>>(x, &b->input);
}

inline void engine_card::project(q8_matrix w, float * y) {
    ref_matvec<<<(w.rows + 31) / 32, 256>>>(w, &b->input, y);
}

inline void engine_card::mixer(int i, int pos, const hparams & hp) {
    const ref_layer & l = layers[i];
    // Both reads use the incoming streams. Only the shared expert reads
    // the streams after the mixer write.
    if (l.shortcut) read(l.shortcut, l.pre_exp_norm, hp.rms_eps, b->routed);
    read(l.attn.read, l.attn.norm, hp.rms_eps, b->xn);
    quantize(b->xn, D);
    if (l.cache.key) mqa(l, pos, hp.ln_eps);
    else gdp(l, hp);
    project(l.out, x->part);
}

inline void ref_attend_row(engine_card & k, activations * b, ref_kv cache, int pos) {
    const uint8_t * mask = nullptr;
    if (pos + 1 > INDEX_K) {
        ref_index_scores<<<pos + 1, 32>>>(cache, b->index_query, b->index_weight, k.index_scores);
        ref_index_select<<<1, 1>>>(k.index_scores, pos + 1, k.index_ids, k.keep);
        mask = k.keep;
    }
    ref_scores<<<dim3(pos + 1, LOCAL_Q), 32>>>(cache, b->query, mask, k.scores, pos + 1);
    ref_softmax<<<LOCAL_Q, 8>>>(k.scores, pos + 1);
    ref_attend<<<dim3(HD, LOCAL_Q), 32>>>(cache, k.scores, pos + 1, b->heads);
}

// build_mqa sends plain Q/K/V projections into attention. No RoPE.
inline void engine_card::mqa(const ref_layer & l, int pos, float eps) {
    project(l.q, b->query);
    project(l.k, b->key);
    project(l.v, b->value);
    // All four projections share the quantized mixer input. Cache the
    // normalized index key even when all positions are still visible.
    project(l.index_k, b->index_key);
    ref_layer_norm<<<1, WAVE>>>(b->index_key, b->index_key, IDX_DIM, eps, l.k_norm, l.k_bias);
    ref_store_kv<<<1, HD>>>(l.cache, pos, b->key, b->value, b->index_key);
    if (pos + 1 > INDEX_K) {
        ref_layer_norm<<<1, WAVE>>>(b->xn, b->read, D, eps, l.q_norm, l.q_bias);
        quantize(b->read, D);
        project(l.index_q, b->index_query);
        ref_f32_project<order::index_proj><<<IDX_HEADS, 32>>>(l.index_proj, b->xn, b->index_weight, 1.f / sqrtf(float(IDX_DIM * IDX_HEADS)));
    }
    ref_attend_row(*this, b, l.cache, pos);
    quantize(b->heads, LOCAL_Q * HD);
}

inline void ref_gdp_row(activations * b, const ref_layer & l, const hparams & hp) {
    ref_conv<<<(1 + 2 * R) * HEADS, STATE>>>(b->qkv, l.conv, l.history, b->mixed);
    ref_silu<<<(1 + R) * HEADS, STATE>>>(b->mixed);
    ref_silu<<<R * HEADS, V>>>(b->mixed + QK);
    ref_norm<<<(1 + R) * HEADS, WAVE>>>(b->mixed, b->mixed, STATE, 1e-6f, nullptr);
    ref_beta<<<R, HEADS>>>(b->beta);
    ref_decay<<<1, HEADS>>>(b->alpha, l.dt, l.a, hp.ssm_decay_min);

    // llama.cpp pads V to 128. Its upper 64 columns start at zero and
    // remain zero, so the active state is stored directly in tap order.
    float * state = l.state;
    ref_decay_state<<<HEADS, V>>>(state, b->alpha);
    for (int u = 0; u < R; ++u)
        ref_delta<<<HEADS, V>>>(state, b->mixed + (u + 1) * Q, b->mixed + QK + u * VO, b->beta + u * HEADS);
    ref_query<<<HEADS, V>>>(state, b->mixed, b->output);
    ref_silu<<<HEADS, V>>>(b->gate);
    ref_gate<<<HEADS, V>>>(b->output, b->gate);
    ref_norm<<<HEADS, WAVE>>>(b->output, b->output, V, hp.rms_eps, l.norm);
}

inline void engine_card::gdp(const ref_layer & l, const hparams & hp) {
    project(l.q, b->qkv);
    project(l.k, b->qkv + Q);
    project(l.v, b->qkv + QK);
    project(l.alpha, b->alpha);
    project(l.beta, b->beta);
    project(l.gate, b->gate);

    ref_gdp_row(b, l, hp);
    quantize(b->output, VO);
}

// Dense FFN and shared expert differ only in intermediate width.
inline void engine_card::dense(const ref_layer & l, float eps) {
    read(l.ffn.read, l.ffn.norm, eps, b->xn);
    quantize(b->xn, D);
    project(l.up, b->ff);
    ref_dense_activation<<<1, WAVE>>>(b->ff, l.up.rows);
    quantize(b->ff, l.up.rows);
    project(l.down, x->part);
}

inline void ref_route_row(activations * b, const ref_layer & l, const hparams & hp, int * tied_layer, int i) {
    ref_sigmoid<<<1, NE>>>(b->prob);
    ref_select<<<1, 1>>>(b->prob, l.bias, b->ids, tied_layer, i);
    ref_weights<<<1, USED>>>(b->prob, b->ids, hp.expert_scale, b->norm_weight, b->scaled_weight);
}

inline void ref_experts_row(activations * b, const ref_layer & l, exchange_row * x) {
    ref_quantize<<<LATENT / 32, 32>>>(b->latent, &b->input);
    ref_expert<false><<<dim3(LOCAL_EXP, USED), 8>>>(l.exp_up, b->ids, &b->input, b->exp_up);
    ref_dense_activation<<<USED, WAVE>>>(b->exp_up, LOCAL_EXP);
    ref_quantize<<<dim3(LOCAL_EXP / 32, USED), 32>>>(b->exp_up, b->exp_input);
    ref_expert<true><<<dim3(LATENT, USED), 8>>>(l.exp_down, b->ids, b->exp_input, b->exp_down);
    ref_expert_sum<<<1, WAVE>>>(b->exp_down, b->scaled_weight, x->part);
}

inline void engine_card::experts(int i, const hparams & hp) {
    const auto & l = layers[i];
    ref_f32_project<order::router_dot><<<NE, 32>>>(l.router, b->routed, b->prob, 1.f);
    ref_route_row(b, l, hp, tied_layer, i);
    quantize(b->routed, D);
    project(l.latent_down, b->latent);
    ref_experts_row(b, l, x);
}

// After summing the routed latent, each card normalizes all 768 values
// and contracts its own 384. Combine with the shared partial locally.
inline void engine_card::finish_moe(int i, int rank, float eps) {
    const auto & l = layers[i];
    ref_norm<<<1, WAVE>>>(x->update, b->latent, LATENT, eps, l.routed_norm);
    quantize(b->latent + rank * (LATENT / 2), LATENT / 2);
    project(l.latent_up, b->latent_part);
    dense(l, eps);
    ref_sum<order::shared_latent><<<1, WAVE>>>(x->part, b->latent_part, x->part, D);
}

inline void engine_card::output(int rank, float eps) {
    read(head_read, head_norm, eps, b->xn);
    quantize(b->xn, D);
    project(head, logits);
    ref_argmax<<<1, WAVE>>>(logits, rank * LOCAL_VOCAB, &winner->local);
}

struct ref_engine : engine {
    std::filesystem::path tap_dir;
    std::string prompt;
    int checked_streams = 0, checked_argmax = 0, written = 0;

    // Both partials must be ready before either device reads its peer.
    // Keep them live until both sums complete. Each GPU reads the other
    // partial directly, with no intermediate peer-copy buffer to reuse.
    void reduce(int n) {
        sync();
        for (auto & k : card) {
            k.on();
            ref_sum<<<1, WAVE>>>(card[0].x->part, card[1].x->part, k.x->update, n);
        }
        sync();
    }

    void write(int layer, bool ffn) {
        reduce(D);
        for (auto & k : card) {
            k.on();
            auto * b = k.b;
            const auto & hc = ffn ? k.layers[layer].ffn : k.layers[layer].attn;
            ref_write<<<1, WAVE>>>(b->streams, hc.mix, hc.write, k.x->update);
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
        return row == 0 || row == 1 || row == 4 || (prompt == "boundary" && row >= 0) ||
               (prompt == "qa0" && row >= 0 && row < 9);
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
        std::vector<float> state(2 * NS), history(2 * NH), local(NH);
        for (int c = 0; c < 2; ++c) {
            card[c].on();
            M5_HIP(hipMemcpy(state.data() + c * NS, card[c].layers[i].state, NS * sizeof(float), hipMemcpyDeviceToHost));
            M5_HIP(hipMemcpy(local.data(), card[c].layers[i].history, NH * sizeof(float), hipMemcpyDeviceToHost));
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
            const auto & a = card[0].layers[i].cache;
            const auto & b = card[1].layers[i].cache;
            replicated(row, i, "key", a.key[0], b.key[0], (pos + 1) * HD);
            replicated(row, i, "value", a.value[0], b.value[0], (pos + 1) * HD);
            replicated(row, i, "indexer_key", a.index[0], b.index[0], (pos + 1) * IDX_DIM);
            if (pos + 1 > INDEX_K) {
                replicated(row, i, "indexer_score", card[0].index_scores, card[1].index_scores, pos + 1);
                replicated(row, i, "indexer_top_k", card[0].index_ids, card[1].index_ids, INDEX_K);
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
        return merge_head(row);
    }

    int merge_head(int row) {
        // Publish both winners together. Each blocking D2H read waits for
        // its merge, so both peers are done before either local is reused.
        sync();
        ref_choice choices[2];
        for (int c = 0; c < 2; ++c) {
            auto & k = card[c];
            k.on();
            ref_merge<<<1, 1>>>(&card[0].winner->local, &card[1].winner->local, &k.winner->merged);
            M5_HIP(hipMemcpy(&choices[c], &k.winner->merged, sizeof(ref_choice), hipMemcpyDeviceToHost));
            int tied;
            M5_HIP(hipMemcpy(&tied, k.tied_layer, sizeof(tied), hipMemcpyDeviceToHost));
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
                M5_HIP(hipMemcpy(logits.data() + c * LOCAL_VOCAB, card[c].logits,
                                 LOCAL_VOCAB * sizeof(float), hipMemcpyDeviceToHost));
            }
            if (std::max_element(logits.begin(), logits.end()) - logits.begin() != choices[0].id)
                throw std::runtime_error("merged argmax differs from the joined logits");
            save(row, -1, "logits", logits);
        }
        return choices[0].id;
    }

    // Negative rows are prompt tokens before the first decision.
    int token(int id, int pos, int row, int slot = 0) {
        if (pos < 0 || pos >= capacity || slot < 0 || slot >= std::min(capacity, CHUNK)) throw std::runtime_error("R1 context exceeded");
        for (auto & k : card) {
            k.on();
            k.b = k.rows + slot;
            k.x = k.exchange + slot;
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
