// Row-at-a-time forward. Included inside namespace m5 after m5_engine.h.
#pragma once

inline void engine_card::read(const float * weights, const float * norm, float eps, float * dst) {
    ref_read<<<1, WAVE>>>(b->streams, weights, b->read);
    ref_decode_norm<<<1, WAVE>>>(b->read, dst, D, eps, norm);
}

inline void engine_card::quantize(const float * x, int n) {
    ref_quantize<<<n / 32, 32>>>(x, &b->input);
}

inline void engine_card::project(q8_matrix w, float * y) {
    ref_matvec<<<(w.rows + 31) / 32, 256>>>(w, &b->input, y);
}

inline void engine_card::decode_project(q8_matrix w, float * y) {
    const int width = order::lanes(order::dense_decode);
    ref_decode_q8<<<w.rows, width>>>(w, &b->input, y);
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
    if (KV_NC == 1 || !l.cache.key) decode_project(l.out, x->part); // else after join_heads()
}

inline float * engine_card::parts() const {
    return reinterpret_cast<float *>(stripes) + size_t(MQ)*FLASH_MAX_SPLITS*FLASH_PART_STRIDE;
}

inline void ref_attend_row(engine_card & k, activations * b, ref_kv cache, int pos) {
    const int n = pos + 1;
    const bool sparse = n > INDEX_K;
    if (sparse) {
        ref_index_scores<<<n, 16>>>(cache, b->index_query, b->index_weight, k.index_scores);
        ref_index_select<<<1, 1>>>(k.index_scores, n, k.index_ids, k.keep);
    }
    // An upper bound for a split cache. Splits past the end stay empty.
    const int count = sparse ? INDEX_K : cache.owned(n);
    const int ntiles = (count + FLASH_TP - 1) / FLASH_TP;
    const int nsplits = (ntiles + FLASH_TILES_PER_SPLIT - 1) / FLASH_TILES_PER_SPLIT;
    float * partials = reinterpret_cast<float *>(k.stripes);
    if (nsplits) ref_flash_split<<<dim3(nsplits, MQ), 32>>>(cache, b->query, sparse ? k.index_ids : nullptr, n, partials);
    ref_flash_combine<<<MQ, HD>>>(partials, nsplits, KV_NC > 1 ? k.parts() : b->heads);
}

// build_mqa sends plain Q/K/V projections into attention. No RoPE.
inline void engine_card::mqa(const ref_layer & l, int pos, float eps) {
    decode_project(l.q, b->query);
    decode_project(l.k, b->key);
    decode_project(l.v, b->value);
    // All four projections share the quantized mixer input. Cache the
    // normalized index key even when all positions are still visible.
    decode_project(l.index_k, b->index_key);
    ref_decode_layer_norm<<<1, WAVE>>>(b->index_key, b->index_key, IDX_DIM, eps, l.k_norm, l.k_bias);
    ref_store_kv<<<1, HD>>>(l.cache, pos, b->key, b->value, b->index_key);
    if (pos + 1 > INDEX_K) {
        ref_decode_layer_norm<<<1, WAVE>>>(b->xn, b->read, D, eps, l.q_norm, l.q_bias);
        quantize(b->read, D);
        decode_project(l.index_q, b->index_query);
        ref_f32_project<order::index_proj><<<IDX_HEADS, 32>>>(l.index_proj, b->xn, b->index_weight, 1.f / sqrtf(float(IDX_DIM * IDX_HEADS)));
    }
    ref_attend_row(*this, b, l.cache, pos);
    if (KV_NC == 1) quantize(b->heads, LOCAL_Q * HD);
}

template<bool Decode = false>
inline void ref_gdp_prepare(activations * b, const ref_layer & l, const hparams & hp) {
    ref_conv<<<(1 + 2 * R) * HEADS, STATE>>>(b->qkv, l.conv, l.history, b->mixed);
    ref_silu<<<(1 + R) * HEADS, STATE>>>(b->mixed);
    ref_silu<<<R * HEADS, V>>>(b->mixed + QK);
    if constexpr (Decode) ref_decode_wave_norm<<<(1 + R) * HEADS, WAVE>>>(b->mixed, b->mixed, STATE, 1e-6f, nullptr);
    else                  ref_norm<<<(1 + R) * HEADS, WAVE>>>(b->mixed, b->mixed, STATE, 1e-6f, nullptr);
    ref_beta<<<R, HEADS>>>(b->beta);
    ref_decay<<<1, HEADS>>>(b->alpha, l.dt, l.a, hp.ssm_decay_min);
}

template<bool Decode = false>
inline void ref_gdp_finish(activations * b, const ref_layer & l, const hparams & hp) {
    ref_silu<<<HEADS, V>>>(b->gate);
    ref_gate<<<HEADS, V>>>(b->output, b->gate);
    if constexpr (Decode) ref_decode_wave_norm<<<HEADS, WAVE>>>(b->output, b->output, V, hp.rms_eps, l.norm);
    else                  ref_norm<<<HEADS, WAVE>>>(b->output, b->output, V, hp.rms_eps, l.norm);
}

template<bool Decode = false>
inline void ref_gdp_row(activations * b, const ref_layer & l, const hparams & hp) {
    ref_gdp_prepare<Decode>(b, l, hp);
    // llama.cpp pads V to 128. Its upper 64 columns start at zero and
    // remain zero, so the active state is stored directly in tap order.
    float * state = l.state;
    ref_decay_state<<<HEADS, V>>>(state, b->alpha);
    for (int u = 0; u < R; ++u)
        ref_delta<<<HEADS, V>>>(state, b->mixed + (u + 1) * Q, b->mixed + QK + u * VO, b->beta + u * HEADS);
    ref_query<<<HEADS, V>>>(state, b->mixed, b->output);
    ref_gdp_finish<Decode>(b, l, hp);
}

inline void engine_card::gdp(const ref_layer & l, const hparams & hp) {
    decode_project(l.q, b->qkv);
    decode_project(l.k, b->qkv + Q);
    decode_project(l.v, b->qkv + QK);
    decode_project(l.alpha, b->alpha);
    decode_project(l.beta, b->beta);
    decode_project(l.gate, b->gate);

    ref_gdp_row<true>(b, l, hp);
    quantize(b->output, VO);
}

// Dense FFN and shared expert differ only in intermediate width.
inline void engine_card::dense(const ref_layer & l, float eps) {
    if (l.ffn.read) read(l.ffn.read, l.ffn.norm, eps, b->xn); // NextN already has the residual norm
    quantize(b->xn, D);
    decode_project(l.up, b->ff);
    ref_dense_activation<<<1, WAVE>>>(b->ff, l.up.rows);
    quantize(b->ff, l.up.rows);
    decode_project(l.down, x->part);
}

inline void ref_route_row(activations * b, const ref_layer & l, const hparams & hp, router_ties * ties) {
    ref_sigmoid<<<1, NE>>>(b->prob);
    ref_select<<<1, 1>>>(b->prob, l.bias, b->ids, ties);
    ref_weights<<<1, USED>>>(b->prob, b->ids, hp.expert_scale, b->norm_weight, b->scaled_weight);
}

template<bool Prefill = false>
inline void ref_experts_row(activations * b, const ref_layer & l, exchange_row * x, q8_input * exp_input) {
    constexpr auto up = Prefill ? order::expert_prefill : order::expert_up;
    constexpr auto down = Prefill ? order::expert_prefill : order::expert_down;
    constexpr int group = Prefill ? 32 : 1;
    constexpr int up_threads = Prefill ? 8*group : order::lanes(up);
    constexpr int down_threads = Prefill ? 8*group : order::lanes(down);
    ref_quantize<<<LATENT / 32, 32>>>(b->latent, &b->input);
    ref_expert<false, up><<<dim3(LOCAL_EXP/group, USED), up_threads>>>(l.exp_up, b->ids, &b->input, b->expert);
    ref_dense_activation<<<USED, WAVE>>>(b->expert, LOCAL_EXP);
    ref_quantize<<<dim3(LOCAL_EXP / 32, USED), 32>>>(b->expert, exp_input);
    ref_expert<true, down><<<dim3(LATENT/group, USED), down_threads>>>(l.exp_down, b->ids, exp_input, b->expert);
    ref_expert_sum<<<1, WAVE>>>(b->expert, b->scaled_weight, x->part);
}

inline void engine_card::experts(int i, const hparams & hp) {
    const auto & l = layers[i];
    ref_f32_project<order::decode_router_dot><<<NE, 32>>>(l.router, b->routed, b->prob, 1.f);
    ref_route_row(b, l, hp, ties+i);
    quantize(b->routed, D);
    decode_project(l.latent_down, b->latent);
    ref_experts_row(b, l, x, exp_input);
}

// After summing the routed latent, each card normalizes all 768 values
// and contracts its own slice. Combine with the shared partial locally.
inline void engine_card::finish_moe(int i, int rank, float eps) {
    const auto & l = layers[i];
    ref_decode_norm<<<1, WAVE>>>(x->update, b->latent, LATENT, eps, l.routed_norm);
    quantize(b->latent + rank * (LOCAL_LATENT), LOCAL_LATENT);
    decode_project(l.latent_up, b->latent_part);
    dense(l, eps);
    ref_sum<order::shared_latent><<<1, WAVE>>>(x->part, b->latent_part, x->part, D);
}

inline void engine_card::output(int rank, float eps) {
    read(head_read, head_norm, eps, b->xn);
    quantize(b->xn, D);
    decode_project(head, logits);
    ref_argmax<<<1, WAVE>>>(logits, rank * LOCAL_VOCAB, &winner->local);
}

struct ref_engine : engine {
    std::filesystem::path tap_dir;
    std::string prompt;
    int checked_streams = 0, checked_argmax = 0, written = 0;

    // The one-row reference keeps its synchronization points but uses
    // the same write-only transport, including on a host link.
    void reduce(int n) {
        sync();
        link.reduce(1, n, int(card[0].x-card[0].exchange));
        sync();
    }

    // Swap the partial softmaxes through the host, then merge them in
    // rank order and project the joined heads.
    void join_heads(int layer) {
        if constexpr (KV_NC > 1) {
            std::vector<float> data(PART);
            for (int c = 0; c < QZ_NC; ++c) {
                card[c].on();
                M5_HIP(hipMemcpy(data.data(), card[c].parts()+(c^1)*PART, PART*sizeof(float), hipMemcpyDeviceToHost));
                card[c^1].on();
                M5_HIP(hipMemcpy(card[c^1].parts()+2*PART, data.data(), PART*sizeof(float), hipMemcpyHostToDevice));
            }
            for (int c = 0; c < QZ_NC; ++c) {
                auto & k = card[c];
                k.on();
                const float * mine = k.parts()+c*PART, * peer = k.parts()+2*PART;
                ref_heads_merge<<<LOCAL_Q, HD>>>(c ? peer : mine, c ? mine : peer, k.b->heads);
                k.quantize(k.b->heads, LOCAL_Q*HD);
                k.decode_project(k.layers[layer].out, k.x->part);
            }
        }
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
        return prompt == "mtp" || row == 0 || row == 1 || row == 4 || (prompt == "boundary" && row >= 0) ||
               (prompt == "qa0" && row >= 0 && row < 9);
    }

    template<class Get>
    void replicated(int row, int i, const char * name, Get get, int n) {
        using T = std::decay_t<decltype(*get(card[0]))>;
        std::vector<T> a(n), b(n);
        for (int c = 0; c < QZ_NC; ++c) {
            card[c].on();
            M5_HIP(hipMemcpy((c ? b : a).data(), get(card[c]), n * sizeof(T), hipMemcpyDeviceToHost));
            if (c && memcmp(a.data(), b.data(), n * sizeof(T)))
                throw std::runtime_error(std::string(name) + "-" + std::to_string(i) +
                                         " differs on rank " + std::to_string(c) + " at row " + std::to_string(row));
        }
        if (traced(row) || qz_env_on("QZ_M5_DSA_TAP")) save(row, i, name, a);
    }

    // Both snapshots use exactly the same joined layout. Capture the old
    // history and state before the mixer overwrites them in place.
    void recurrent_taps(int row, int i, bool before, bool snapshot = false) {
        std::vector<float> state(QZ_NC * NS), history(QZ_NC * NH), local(NH);
        for (int c = 0; c < QZ_NC; ++c) {
            card[c].on();
            M5_HIP(hipMemcpy(state.data() + c * NS, snapshot ? card[c].gdp_snapshot : card[c].layers[i].state, NS * sizeof(float), hipMemcpyDeviceToHost));
            M5_HIP(hipMemcpy(local.data(), snapshot ? card[c].gdp_snapshot + NS : card[c].layers[i].history, NH * sizeof(float), hipMemcpyDeviceToHost));
            // Time major, join the shards of each Q, K0..2, V0..2 separately.
            for (int t = 0; t < CONV - 1; ++t) {
                int offset = t * CHANNELS;
                for (int p = 0; p < 1 + 2 * R; ++p) {
                    const int width = p <= R ? Q : VO;
                    std::copy_n(local.data() + offset, width, history.data() + QZ_NC * offset + c * width);
                    offset += width;
                }
            }
        }
        save(row, i, before ? "state_in" : "new_state", state);
        save(row, i, before ? "history_in" : "conv_input", history);
    }

    void mixer_taps(int row, int i, int pos, int slot = 0, int stride = 0) {
        replicated(row, i, "attn_norm", [](auto & k) { return k.b->xn; }, D);
        if (hp.layers[i].recurrent()) {
            recurrent_taps(row, i, false);
        } else {
            // Include the newly written row so replay can verify its projection
            // and FP16 rounding before using the prefix for attention.
            auto gather = [&](const char * name, auto member, int width) {
                std::vector<__half> data((pos+1)*width), other(data.size());
                for (int c = 0; c < QZ_NC; ++c) {
                    card[c].on();
                    auto src = card[c].layers[i].cache.*member;
                    card[c].runs(pos+1, [&](int t, int p, int n) {
                        M5_HIP(hipMemcpy((c ? other : data).data()+t*width, src+p,
                                         n*sizeof(*src), hipMemcpyDeviceToHost));
                    });
                    if (c && memcmp(data.data(), other.data(), data.size()*sizeof(__half)))
                        throw std::runtime_error(std::string(name) + " differs across cards");
                }
                if (traced(row) || qz_env_on("QZ_M5_DSA_TAP")) save(row, i, name, data);
            };
            // Interleave a split plane back into logical order.
            auto collect = [&](const char * name, auto member) {
                if constexpr (KV_NC == 1) return gather(name, member, HD);
                std::vector<__half> data((pos+1)*HD);
                for (int c = 0; c < QZ_NC; ++c) {
                    card[c].on();
                    auto src = card[c].layers[i].cache.*member;
                    card[c].kv_runs(pos+1, [&](int k, int p, int n) {
                        M5_HIP(hipMemcpy2D(data.data()+(k*KV_NC+c)*HD, KV_NC*sizeof(*src), src+p, sizeof(*src),
                                           sizeof(*src), n, hipMemcpyDeviceToHost));
                    });
                }
                if (traced(row) || qz_env_on("QZ_M5_DSA_TAP")) save(row, i, name, data);
            };
            collect("key", &ref_kv::key);
            collect("value", &ref_kv::value);
            gather("indexer_key", &ref_kv::index, IDX_DIM);
            if (pos + 1 > INDEX_K) {
                auto scores = [&](engine_card & k) { return stride ? k.dsa_scores+slot*stride : k.index_scores; };
                auto ids = [&](engine_card & k) { return stride ? k.dsa_ids+slot*INDEX_K : k.index_ids; };
                replicated(row, i, "indexer_score", scores, pos + 1);
                replicated(row, i, "indexer_top_k", ids, INDEX_K);
            }
        }
    }

    void router_taps(int row, int i) {
        replicated(row, i, "ffn_moe_topk", [](auto & k) { return k.b->ids; }, USED);
        replicated(row, i, "ffn_moe_weights_norm", [](auto & k) { return k.b->norm_weight; }, USED);
        replicated(row, i, "ffn_moe_weights_scaled", [](auto & k) { return k.b->scaled_weight; }, USED);
    }

    // All-row taps for the last chunk only. Save the joined head output
    // before the output projection or a subsequent expert can reuse it.
    void mqa_taps(int i, int start, int first, int n, bool check) {
        for (int t = first; t < first+n; ++t) {
            for (auto & k : card) k.b = k.rows+t;
            mixer_taps(t, i, start+t, t-first, start+first+n);
            constexpr int width = LOCAL_Q * HD;
            std::vector<float> data(QZ_NC*width);
            for (bool old : {false, true}) {
                if (old && KV_NC > 1) continue; // two-pass needs all the keys on one card
                for (int c = 0; c < QZ_NC; ++c) {
                    auto & k = card[c];
                    k.on();
                    const float * y = old ? k.b->two_pass : check ? k.b->online : k.b->heads;
                    ref_check(hipMemcpy(data.data()+c*width, y, width*sizeof(float), hipMemcpyDeviceToHost), "MQA heads");
                }
                save(t, i, old ? "two_pass" : "mqa_heads", data);
            }
        }
    }

    void mqa_stream_taps(int i, int m, bool output) {
        for (int t = 0; t < m; ++t) {
            for (auto & k : card) k.b = k.rows+t;
            if (output && hp.layers[i].n_ff_exp) router_taps(t, i);
            replicated(t, i, output ? "l_out" : "l_in", [](auto & k) { return k.b->streams; }, HC*D);
        }
    }

    // Only explicit sequential and differential checks use the old
    // one-row oracles. They never schedule work on the fast path.
    void reference_gdp(engine_card & k, const ref_layer & l, int m, int mid = -1) {
        for (int t = 0; t < m; ++t) {
            if (t == mid) {
                const int slot = int(l.pending - k.tails);
                M5_HIP(hipMemcpyAsync(k.mid_history[slot], l.history, NH*sizeof(float), hipMemcpyDeviceToDevice));
                M5_HIP(hipMemcpyAsync(k.mid_state[slot], l.state, NS*sizeof(float), hipMemcpyDeviceToDevice));
            }
            ref_gdp_row(k.rows+t, l, hp);
        }
    }

    void reference_experts(int i, int m, bool check, const std::atomic<bool> & aborted) {
        for (int t = 0; t < m && !aborted; ++t) for (auto & k : card) {
            k.on();
            // Count ties once, on the fast pass during a comparison.
            ref_route_row(k.rows+t, k.layers[i], hp, check ? nullptr : k.ties+i);
            ref_experts_row<true>(k.rows+t, k.layers[i], k.exchange+t, k.exp_input);
        }
    }

    int head(int row) {
        for (int c = 0; c < QZ_NC; ++c) { card[c].on(); card[c].output(c, hp.rms_eps); }
        return merge_head(row);
    }

    int merge_head(int row) {
        link.winners();
        ref_choice choices[QZ_NC];
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = card[c];
            k.on();
            M5_HIP(hipMemcpy(&choices[c], &k.winner->merged, sizeof(ref_choice), hipMemcpyDeviceToHost));
            link.check(c);
        }
        for (int c = 1; c < QZ_NC; ++c)
            if (memcmp(choices, choices + c, sizeof(ref_choice)) || unsigned(choices[0].id) >= VOCAB)
                throw std::runtime_error("invalid or unequal merged argmax");
        ++checked_argmax;
        if (!tap_dir.empty() && row >= 0) {
            if (traced(row)) replicated(row, -1, "result_norm", [](auto & k) { return k.b->xn; }, D);
            std::vector<float> logits(VOCAB);
            for (int c = 0; c < QZ_NC; ++c) {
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

    int nextn(int id, int pos, int tap = -1);

    // Negative rows are prompt tokens before the first decision.
    int token(int id, int pos, int row, int slot = 0, float * trace = nullptr) {
        if (pos < 0 || pos >= capacity || slot < 0 || slot >= std::max(2, std::min(capacity, chunk_limit))) throw std::runtime_error("R1 context exceeded");
        for (auto & k : card) {
            k.on();
            k.b = k.rows + slot;
            k.x = k.exchange + slot;
            ref_embed<<<1, WAVE>>>(k.embedding, id, k.b->streams);
        }
        const bool tap = !tap_dir.empty() && traced(row);
        for (int i = 0; i < NL; ++i) {
            if (tap) {
                replicated(row, i, "l_in", [](auto & k) { return k.b->streams; }, HC * D);
                if (hp.layers[i].recurrent()) recurrent_taps(row, i, true);
            }
            for (auto & k : card) { k.on(); k.mixer(i, pos, hp); }
            if (!hp.layers[i].recurrent()) join_heads(i);
            write(i, false);
            if (tap) mixer_taps(row, i, pos);
            if (hp.layers[i].n_ff_exp) {
                for (auto & k : card) { k.on(); k.experts(i, hp); }
                reduce(LATENT);
                if (tap) router_taps(row, i);
                for (int c = 0; c < QZ_NC; ++c) { card[c].on(); card[c].finish_moe(i, c, hp.rms_eps); }
                write(i, true);
            } else if (hp.layers[i].n_ff) {
                for (auto & k : card) { k.on(); k.dense(k.layers[i], hp.rms_eps); }
                write(i, true);
            }
            if (trace) for (int c = 0; c < QZ_NC; ++c) {
                card[c].on();
                M5_HIP(hipMemcpy(trace+(i*QZ_NC+c)*HC*D, card[c].b->streams, HC*D*sizeof(float), hipMemcpyDeviceToHost));
            }
            if (!tap_dir.empty()) {
                replicated(row, i, "l_out", [](auto & k) { return k.b->streams; }, HC * D);
                ++checked_streams;
            }
        }
        return head(row);
    }
};

#undef M5_HIP

// R1 chunk oracle. Use the original row kernels for convolution, Q/K
// normalization, scalar controls and gating. Solve one right-hand side
// per thread, then materialize the state in global memory at every group.
__global__ void ref_gdp_inputs(const activations * rows, gdp_input (*out)[HEADS]) {
    const auto & b = rows[blockIdx.y];
    const int h = blockIdx.x, d = threadIdx.x;
    auto & a = out[blockIdx.y][h];
    for (int r = 0; r <= R; ++r)
        a.x[r][d] = b.mixed[(r == R ? 0 : r+1)*Q + h*STATE+d];
    if (d < V) for (int r = 0; r < R; ++r) a.v[r][d] = b.mixed[QK+r*VO+h*V+d];
    if (d < R) a.beta[d] = b.beta[d*HEADS+h];
    if (!d) a.decay = b.alpha[h];
}

__device__ inline float ref_wy_dot(const float * x, int sx, const float * y, int sy) {
    static_assert(order::wy_chains == 2);
    float even = 0, odd = 0;
    for (int d = 0; d < STATE; d += 2) {
        even = fmaf(x[d*sx], y[d*sy], even);
        odd = fmaf(x[(d+1)*sx], y[(d+1)*sy], odd);
    }
    return even+odd;
}

__global__ void ref_wy_factors(const gdp_input (*x)[HEADS], int n, wy_tile<WY> (*tiles)[HEADS]) {
    static_assert(order::gdp_prefill == order::kind::wy_f32);
    constexpr int L = WY*R;
    __shared__ float lower[L][L];
    const int h = blockIdx.x, base = blockIdx.y*WY, d = threadIdx.x;
    const int count = min(n-base, WY);
    auto & f = tiles[blockIdx.y][h];
    auto product = [&](int start, int stop) {
        float z = 1.f;
        for (int t = start; t < stop; ++t) z *= x[base+t][h].decay;
        return z;
    };
    if (d < count) f.prefix[d] = product(0, d+1);
    for (int pair = d; pair < count*4*L; pair += blockDim.x) {
        const int t = pair / (4*L), r = (pair/L)%4, j = pair%L;
        if (j >= t*R+r) continue;
        const auto & row = x[base+t][h];
        const float dot = ref_wy_dot(row.x[r], 1, x[base+j/R][h].x[j%R], 1);
        const float coeff = dot * product(j/R+1, t+1);
        if (r == R) f.qk[j][t] = coeff;
        else lower[t*R+r][j] = -row.beta[r] * coeff;
    }
    __syncthreads();
    if (d >= STATE+V) return;
    float solved[L];
    for (int t = 0; t < count; ++t) {
        const auto & a = x[base+t][h];
        if (d < STATE) f.wq[d][L+t] = a.x[R][d];
        for (int r = 0; r < R; ++r) {
            const int i = t*R+r;
            float v;
            if (d < STATE) {
                f.kt[i][d] = a.x[r][d] * product(t+1, count);
                v = (a.beta[r] * product(0, t+1)) * a.x[r][d];
            } else v = a.beta[r] * a.v[r][d-STATE];
            for (int j = 0; j < i; ++j) v = fmaf(lower[i][j], solved[j], v);
            solved[i] = v;
            if (d < STATE) f.wq[d][i] = v;
            else f.u[d-STATE][i] = v;
        }
    }
}

__global__ void ref_wy_step(const wy_tile<WY> * tile, float * state, activations * rows,
                            int count, int base, bool commit) {
    __shared__ float diff[R*WY], incoming[STATE];
    const int h = blockIdx.x, v = blockIdx.y, i = threadIdx.x;
    const auto & f = tile[h];
    float * col = state + (h*V+v)*STATE;
    incoming[i] = col[i];
    __syncthreads();
    if (i < R*count)
        diff[i] = f.u[v][i] - ref_wy_dot(incoming, 1, &f.wq[0][i], 4*WY);
    __syncthreads();
    if (i < count && base+i >= 0) {
        float y = f.prefix[i] * ref_wy_dot(incoming, 1, &f.wq[0][R*WY+i], 4*WY);
        for (int j = 0; j < (i+1)*R; ++j) y = fmaf(f.qk[j][i], diff[j], y);
        rows[base+i].output[h*V+v] = y * (1.f / sqrtf(float(STATE)));
    }
    if (commit) {
        float z = incoming[i] * f.prefix[count-1];
        for (int j = 0; j < count*R; ++j) z = fmaf(f.kt[j][i], diff[j], z);
        col[i] = z;
    }
}

inline void ref_gdp_chunk(engine_card & k, const ref_layer & l, const hparams & hp,
                          int m, int skip, bool last, int mid = -1) {
    const int slot = int(l.pending - k.tails);
    for (int t = 0; t < m; ++t) {
        if (t == mid)
            ref_check(hipMemcpyAsync(k.mid_history[slot], l.history, NH*sizeof(float), hipMemcpyDeviceToDevice),
                      "stage R1 history");
        ref_gdp_prepare(k.rows+t, l, hp);
    }
    ref_gdp_inputs<<<dim3(HEADS, m), STATE>>>(k.rows, k.gdp_rows+skip);
    const int n = m+skip;
    ref_wy_factors<<<dim3(HEADS, (n+WY-1)/WY), 256>>>(k.gdp_rows, n, k.wy);
    for (int t = 0; t < n; t += WY) {
        if (mid >= 0 && t/WY == (mid+skip)/WY)
            ref_check(hipMemcpyAsync(k.mid_state[slot], l.state, NS*sizeof(float), hipMemcpyDeviceToDevice),
                      "stage R1 state");
        const int len = std::min(n-t, WY);
        ref_wy_step<<<dim3(HEADS, V), STATE>>>(k.wy[t/WY], l.state, k.rows, len, t-skip, last || len == WY);
    }
    for (int t = 0; t < m; ++t) ref_gdp_finish(k.rows+t, l, hp);
}

// Prefill-only R1. One thread per visible key, no matrix tiles. The
// indexer accumulates each head left-to-right before weighting its ReLU.
__global__ void ref_prefill_index(ref_kv cache, const activations * b, int n, float * scores) {
    static_assert(order::index_prefill == order::kind::serial_dot2 && order::cpu<order::index_sum>);
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float score = 0;
    for (int h = 0; h < IDX_HEADS; ++h) {
        float dot = 0;
        const float * q = b->index_query + h*IDX_DIM;
        const auto * key = reinterpret_cast<const uint32_t *>(cache.index[cache.phys(p)]);
        for (int i = 0; i < IDX_DIM; i += 2) {
            const uint32_t pair = uint32_t(__half_as_ushort(__float2half(q[i])))
                                | uint32_t(__half_as_ushort(__float2half(q[i+1]))) << 16;
            dot = __builtin_amdgcn_fdot2(m5_to_h2(pair), m5_to_h2(key[i/2]), dot, false);
        }
        score += fmaxf(dot, 0.f) * b->index_weight[h];
    }
    scores[p] = score + 0.f;
}

// R1 owns one query head per workgroup. Four 32-thread dots feed LDS.
// Thread zero performs the online recurrence explicitly. The other
// threads accumulate two independent value dimensions in list order.
__global__ void ref_online(ref_kv cache, const activations * rows, const int32_t * ids,
                           int start, float * out, float * part, float * peer) {
    static_assert(order::mqa_prefill == order::kind::online_f32 && order::mqa_sparse == order::kind::online_dot2 &&
                  order::online_keys == 4);
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x, lane = j%32;
    const int n = ids ? INDEX_K : start+t+1;
    if (ids) ids += t*INDEX_K;
    __shared__ float prob[4], scale, total, top;
    float hi = -INFINITY, sum = 0, y[2] = {};
    int next = 0;
    if (!j) { total = 0.f; top = -INFINITY; }
    __syncthreads();
    // Every thread walks the same list and keeps this card's entries.
    for (bool first = true;; first = false) {
        int at[4], live = 0;
        for (; next < n && live < 4; ++next) {
            const int pos = ids ? ids[next] : next;
            if (cache.owns(pos)) at[live++] = cache.row(pos);
        }
        if (!live) break;
        float z = 0;
        const int a = at[j/32 < live ? j/32 : 0];
        if (ids) {
            const float * q = rows[t].query + h*HD;
            const auto * key = reinterpret_cast<const uint32_t *>(cache.key[a]);
            for (int r = 0; r < HD; r += 64) for (int i = r+lane%8*8; i < r+lane%8*8+8; i += 2) {
                const uint32_t pair = uint32_t(__half_as_ushort(__float2half(q[i])))
                                    | uint32_t(__half_as_ushort(__float2half(q[i+1]))) << 16;
                z = __builtin_amdgcn_fdot2(m5_to_h2(pair), m5_to_h2(key[i/2]), z, false);
            }
            for (int step : {4, 2, 1}) z += __shfl_xor(z, step, 32);
        } else {
            for (int i = lane; i < HD; i += 32)
                z = fmaf(rows[t].query[h*HD+i], __half2float(cache.key[a][i]), z);
            for (int step : {1, 16, 8, 4, 2}) z += __shfl_xor(z, step, 32);
        }
        if (!lane) prob[j/32] = j/32 < live ? z*(1.f/16.f) : -INFINITY;
        __syncthreads();
        if (!j) {
            const float old = hi;
            for (int r = 0; r < 4; ++r) hi = fmaxf(hi, prob[r]);
            scale = first ? 0.f : ref_vec_exp(old-hi);
            for (int r = 0; r < 4; ++r) prob[r] = r < live ? ref_vec_exp(prob[r]-hi) : 0.f;
            sum = fmaf(sum, scale, (prob[0]+prob[2])+(prob[1]+prob[3]));
            total = sum;
            top = hi;
        }
        __syncthreads();
        for (int d = 0; d < 2; ++d) {
            y[d] *= scale;
            for (int r = 0; r < live; ++r)
                y[d] = fmaf(__half2float(cache.value[at[r]][j+128*d]), prob[r], y[d]);
        }
        __syncthreads();
    }
    if constexpr (KV_NC > 1) {
        float * dst = (h/LOCAL_Q == cache.rank ? part : peer) + size_t(t)*PART;
        const int g = h%LOCAL_Q;
        dst[g*HD+j] = y[0];
        dst[g*HD+j+128] = y[1];
        if (!j) { dst[LOCAL_Q*HD+2*g] = top; dst[LOCAL_Q*HD+2*g+1] = total; }
        __threadfence_system();
    } else {
        const float inv = 1.f/total;
        out += t*(sizeof(activations)/sizeof(float)) + h*HD + j;
        out[0] = y[0]*inv;
        out[128] = y[1]*inv;
    }
}
