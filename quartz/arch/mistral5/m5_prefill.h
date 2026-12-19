// Layer-major prefill. Dense projections, GDP, MQA and routed experts span tokens.
#pragma once
#include "m5_gemm.h"
#include "m5_gdp.h"
#include "m5_dsa.h"
#include "m5_mxfp4.h"

struct prefill_chunk {
    ref_engine & e;
    const std::atomic<bool> & aborted;
    int start, m;
    bool last, dsa_tap, tap, profile;
    dense_panel panels[2];
    bool profile_gdp = qz_env_on("QZ_M5_GDP_PROFILE");
    const moe_mode experts = moe_path();
    const bool trace_moe = tap && !start && qz_env_on("QZ_M5_MOE_TAP");
    const bool profile_moe = qz_env_on("QZ_M5_MOE_PROFILE");
    int moe_layers = 0;
    double core_ms = 0, moe_ms = 0;
    const dsa_mode dsa = dsa_path();
    const bool profile_dsa = qz_env_on("QZ_M5_DSA_PROFILE");
    double dsa_ms = 0, mixer_ms = 0;
    double dense_ms = 0, gdp_ms = 0;
    struct cancelled {};
    using clock = std::chrono::steady_clock;

    prefill_chunk(ref_engine & engine, const std::atomic<bool> & flag, int pos, int count, bool final, bool check)
        : e(engine), aborted(flag), start(pos), m(count), last(final),
          dsa_tap(last && !e.tap_dir.empty() && qz_env_on("QZ_M5_DSA_TAP")),
          tap(last && !e.tap_dir.empty() && !dsa_tap),
          profile(qz_env_on("QZ_M5_GEMM_PROFILE")), panels{{e.card[0], m, check}, {e.card[1], m, check}} {
        if (dsa_tap && dsa == dsa_mode::fast)
            throw std::runtime_error("DSA taps require check or r1 mode");
    }

    // Keep both queues fed without changing the causal order on either
    // device. At the last GDP row the tap needs the incoming state as well.
    template<class F>
    void rows(F f, int snapshot = -1) {
        for (int t = 0; t < m; ++t) {
            if (aborted) throw cancelled{};
            if (tap && t == m-1 && snapshot >= 0) e.recurrent_taps(0, snapshot, true);
            for (auto & k : e.card) {
                k.on();
                k.b = k.rows + t;
                k.x = k.exchange + t;
                f(k, t);
            }
        }
    }

    // Opt-in timing barriers measure the wall share of both cards together,
    // including packing. No validation or timing waits on the normal path.
    template<class F>
    void dense(F f) {
        if (profile) e.sync();
        const auto begin = profile ? clock::now() : clock::time_point{};
        for (int c = 0; c < 2; ++c) {
            e.card[c].on();
            f(panels[c], c);
        }
        if (profile) {
            e.sync();
            dense_ms += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
        }
    }

    // Publish the whole generation after both producers finish. Every row
    // stays live until both queues finish reading all their peer rows.
    void reduce(int width) {
        e.sync();
        rows([&](engine_card & k, int t) {
            ref_sum<<<1, WAVE>>>(e.card[0].exchange[t].part, e.card[1].exchange[t].part, k.x->update, width);
        });
        e.sync();
    }

    void write(int i, bool ffn) {
        reduce(D);
        rows([&](engine_card & k, int) {
            const auto & hc = ffn ? k.layers[i].ffn : k.layers[i].attn;
            ref_write<<<1, WAVE>>>(k.b->streams, hc.mix, hc.write, k.x->update);
        });
    }

    enum class gdp_path { fast, reference, sequential, check, local };
    static gdp_path path() {
        const char * mode = qz_env_str("QZ_M5_GDP_MODE");
        if (!mode || !strcmp(mode, "fast")) return gdp_path::fast;
        if (!strcmp(mode, "r1")) return gdp_path::reference;
        if (!strcmp(mode, "seq")) return gdp_path::sequential;
        if (!strcmp(mode, "check")) return gdp_path::check;
        if (!strcmp(mode, "local")) return gdp_path::local;
        throw std::runtime_error("unknown GDP mode");
    }

    const gdp_path mode = path();

    // Full block inputs/outputs for the short, single-chunk CPU replay.
    void gdp_tap(int i, const char * name, bool heads = false) {
        // In the matched-input diagnostic retain the first pair of
        // head panels to locate the first Q8 rounding changes.
        const bool pair = mode == gdp_path::local && i == 0 && heads;
        if (!tap || start || (!pair && !qz_env_on("QZ_M5_GDP_TAP"))) return;
        const int width = heads ? VO : HC*D, stride = heads ? 2*VO : width;
        std::vector<float> data(m*stride);
        for (int c = 0; c < (heads ? 2 : 1); ++c) {
            auto & k = e.card[c];
            k.on();
            ref_check(hipMemcpy2D(data.data()+c*width, stride*sizeof(float),
                      heads ? k.rows->output : k.rows->streams, sizeof(activations),
                      width*sizeof(float), m, hipMemcpyDeviceToHost), "GDP replay rows");
        }
        e.save(0, i, name, data);
    }

    void recurrent(int i) {
        const int skip = start % WY;
        if (mode == gdp_path::sequential) {
            rows([&](engine_card & k, int) { ref_gdp_row(k.b, k.layers[i], e.hp); }, i);
            return;
        }
        if (mode == gdp_path::local && (start || !tap))
            throw std::runtime_error("GDP local diagnostic needs one tapped chunk");
        for (auto & k : e.card) {
            k.on();
            const auto & l = k.layers[i];
            if (skip) ref_check(hipMemcpyAsync(k.gdp_rows, l.pending->rows, skip*sizeof(*k.gdp_rows),
                                                hipMemcpyDeviceToDevice), "resume WY group");
            // A diagnostic snapshot is the state as if prefill ended one
            // token earlier. It never alters the live state or pending rows.
            if (tap) fast_gdp(k, gdp_snapshot(k, l), e.hp, m-1, skip, true);
        }
        if (tap) e.recurrent_taps(0, i, true, true);
        for (auto & k : e.card) {
            k.on();
            const auto & l = k.layers[i];
            if (mode == gdp_path::reference) ref_gdp_chunk(k, l, e.hp, m, skip, last);
            else {
                if (mode == gdp_path::check || mode == gdp_path::local) gdp_snapshot(k, l);
                fast_gdp(k, l, e.hp, m, skip, last);
            }
            const int tail = (m+skip)%WY;
            if (!last && tail)
                ref_check(hipMemcpyAsync(l.pending->rows, k.gdp_rows+(m+skip-tail), tail*sizeof(*k.gdp_rows),
                                         hipMemcpyDeviceToDevice), "save WY group");
        }
        if (mode == gdp_path::check || mode == gdp_path::local) {
            std::vector<float> local(mode == gdp_path::local ? 2*NS : 0);
            for (int c = 0; c < 2; ++c) {
                auto & k = e.card[c];
                k.on();
                auto l = k.layers[i];
                l.state = k.gdp_snapshot;
                l.history = l.state+NS;
                gdp_copy_outputs<<<dim3(HEADS,m), V>>>(k.rows, false);
                if (mode == gdp_path::check) {
                    ref_gdp_chunk(k, l, e.hp, m, skip, last);
                    int * status = k.rows->ids; // before the router runs
                    ref_check(hipMemsetAsync(status, 0x7f, sizeof(int)), "GDP check reset");
                    gdp_compare<<<(m*VO+NS+NH+255)/256, 256>>>(k.rows, m, k.layers[i].state,
                                                               k.layers[i].history, l.state, status);
                    int error;
                    ref_check(hipMemcpy(&error, status, sizeof(int), hipMemcpyDeviceToHost), "GDP check");
                    if (error != 0x7f7f7f7f)
                        throw std::runtime_error("GDP mismatch card " + std::to_string(c) + " block " +
                            std::to_string(i) + " output/state/history index " + std::to_string(error));
                } else {
                    // Isolate a single scan's error from all preceding
                    // layers' rounding, quantization and router decisions.
                    for (int t = 0; t < m; ++t) ref_gdp_row(k.rows+t, l, e.hp);
                    ref_check(hipMemcpy(local.data()+c*NS, l.state, NS*sizeof(float), hipMemcpyDeviceToHost),
                              "sequential state on same inputs");
                }
            }
            if (!local.empty()) {
                e.save(0, i, "same_input_seq", local);
                if (!i) gdp_tap(i, "seq_heads", true);
            }
            for (auto & k : e.card) {
                k.on();
                gdp_copy_outputs<<<dim3(HEADS,m), V>>>(k.rows, true);
            }
        }
        gdp_tap(i, "gdp_heads", true);
    }

    // All-row taps for the last chunk only. Save the joined head output
    // before the output projection or a subsequent expert can reuse it.
    void mqa_taps(int i, int first, int n) {
        for (int t = first; t < first+n; ++t) {
            for (auto & k : e.card) k.b = k.rows+t;
            e.mixer_taps(t, i, start+t, t-first, start+first+n);
            constexpr int width = LOCAL_Q * HD;
            std::vector<float> data(2*width);
            for (bool old : {false, true}) {
                for (int c = 0; c < 2; ++c) {
                    auto & k = e.card[c];
                    k.on();
                    const float * y = old ? k.b->exp_up : dsa == dsa_mode::check ? k.b->ff : k.b->heads;
                    ref_check(hipMemcpy(data.data()+c*width, y, width*sizeof(float), hipMemcpyDeviceToHost), "MQA heads");
                }
                e.save(t, i, old ? "two_pass" : "mqa_heads", data);
            }
        }
    }

    void attention(int i) {
        for (auto & k : e.card) {
            k.on();
            dsa_cache(k, k.layers[i], start, m, e.hp.ln_eps, dsa);
        }
        for (int first = 0; first < m;) {
            if (aborted) throw cancelled{};
            const int n = dsa_tile(start+first, m-first);
            for (auto & k : e.card) {
                k.on();
                dsa_run(k, k.layers[i].cache, first, start+first, n, dsa, dsa_tap);
            }
            if (dsa_tap) mqa_taps(i, first, n);
            else if (tap && first+n == m) {
                // The standard taps contain only the last query.
                e.mixer_taps(0, i, start+m-1, n-1, start+m);
            }
            first += n;
        }
        if (dsa == dsa_mode::check) for (auto & k : e.card) {
            k.on();
            dsa_heads_check<<<dim3(LOCAL_Q, m), HD>>>(k.rows, k.rows->ids);
            int errors[4];
            ref_check(hipMemcpy(errors, k.rows->ids, sizeof(errors), hipMemcpyDeviceToHost), "DSA checks");
            const char * names[] = {"cache", "scores", "IDs", "heads"};
            for (int a = 0; a < 4; ++a) if (errors[a] != 0x7f7f7f7f)
                throw std::runtime_error(std::string("DSA mismatch ") + names[a] + " card " + std::to_string(k.dev)
                    + " layer " + std::to_string(i) + " row " + std::to_string(start+errors[a]));
        }
    }

    // The router reads the pre-mixer residual. In check mode keep the
    // row-at-a-time answer in latent_part until the start of routed().
    void shortcut(int i) {
        if (trace_moe) moe_tap(i, "moe_before", e.card[0].rows->streams, HC*D);
        if (profile_moe) e.sync();
        const auto begin = profile_moe ? clock::now() : clock::time_point{};
        if (experts != moe_mode::fast) rows([&](engine_card & k, int) {
            const auto & l = k.layers[i];
            k.read(l.shortcut, l.pre_exp_norm, e.hp.rms_eps,
                   experts == moe_mode::check ? k.b->latent_part : k.b->routed);
        });
        if (experts != moe_mode::r1) for (auto & k : e.card) {
            k.on();
            const auto & l = k.layers[i];
            auto * b = k.rows;
            ref_read<<<m, 256>>>(b->streams, l.shortcut, b->read, LD);
            ref_norm<<<dim3(1,m), WAVE>>>(b->read, b->routed, D, e.hp.rms_eps, l.pre_exp_norm, LD, LD);
        }
        if (profile_moe) {
            e.sync();
            moe_ms += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
        }
    }

    void mixer(int i) {
        const bool gdp = e.hp.layers[i].recurrent();
        if (!gdp && profile_dsa) e.sync();
        const auto mix_begin = !gdp && profile_dsa ? clock::now() : clock::time_point{};
        // During validation also exercise the normally skipped dense-prefix
        // index projections. They cannot affect the dense attention mask.
        const bool index = !gdp && (start + m > INDEX_K || panels[0].check);
        rows([&](engine_card & k, int) {
            const auto & l = k.layers[i];
            k.read(l.attn.read, l.attn.norm, e.hp.rms_eps, k.b->xn);
        });
        dense([&](dense_panel & p, int) {
            const auto & l = p.k.layers[i];
            auto * b = p.k.rows;
            p.pack(b->xn, D);
            if (gdp) {
                p.project(i, "q", l.q, b->qkv);
                p.project(i, "k", l.k, b->qkv + Q);
                p.project(i, "v", l.v, b->qkv + QK);
                p.project(i, "alpha", l.alpha, b->alpha);
                p.project(i, "beta", l.beta, b->beta);
                p.project(i, "gate", l.gate, b->gate);
            } else {
                p.project(i, "q", l.q, b->query);
                p.project(i, "k", l.k, b->key);
                p.project(i, "v", l.v, b->value);
                p.project(i, "index_k", l.index_k, b->index_key);
                if (index) {
                    ref_layer_norm<<<m, WAVE>>>(b->xn, b->read, D, e.hp.ln_eps, l.q_norm, l.q_bias, LD);
                    p.pack(b->read, D);
                    p.project(i, "index_q", l.index_q, b->index_query);
                    ref_f32_project<order::index_proj><<<dim3(IDX_HEADS, m), 32>>>(
                        l.index_proj, b->xn, b->index_weight, 1.f/sqrtf(float(IDX_DIM * IDX_HEADS)), LD);
                    if (p.check) {
                        int * mismatch = p.record(i, "index_weight", IDX_HEADS);
                        for (int t = 0; t < m; ++t)
                            ref_f32_project<order::index_proj><<<IDX_HEADS, 32>>>(
                                l.index_proj, b[t].xn, b[t].index_weight, 1.f/sqrtf(float(IDX_DIM * IDX_HEADS)), 0, mismatch);
                    }
                }
            }
        });
        const bool measure = gdp ? profile_gdp : profile_dsa;
        if (measure) e.sync();
        const auto begin = measure ? clock::now() : clock::time_point{};
        if (gdp) recurrent(i);
        else attention(i);
        if (measure) {
            e.sync();
            (gdp ? gdp_ms : dsa_ms) += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
        }
        dense([&](dense_panel & p, int) {
            const auto & l = p.k.layers[i];
            p.pack(gdp ? p.k.rows->output : p.k.rows->heads, l.out.cols);
            p.project(i, "out", l.out, p.k.exchange->part, XLD);
        });
        write(i, false);
        if (!gdp && profile_dsa) {
            e.sync();
            mixer_ms += std::chrono::duration<double, std::milli>(clock::now()-mix_begin).count();
        }
        if (tap && gdp) e.mixer_taps(0, i, start + m-1);
    }

    // The exchange still belongs to reduce(). Only local producers and
    // consumers change shape. Diagnostics run in stream order before reuse.
    void moe_compare(moe_stage stage, bool save) {
        if (experts != moe_mode::check) return;
        for (auto & k : e.card) {
            k.on();
            int * error = (int *)k.gdp_snapshot;
            if (stage == moe_stage::input)
                ref_check(hipMemsetAsync(error, 0x7f, 10*sizeof(int)), "reset MoE checks");
            moe_check<<<m, 256>>>((moe_snapshot *)k.wy, k.rows, k.exchange, stage, save, error);
        }
    }

    void moe_results(int i) {
        const char * names[] = {"latent_down", "IDs", "normalized weights", "scaled weights", "partial",
                                "reduced", "normalized latent", "update", "residual", "shortcut"};
        for (auto & k : e.card) {
            k.on();
            int errors[10];
            ref_check(hipMemcpy(errors, k.gdp_snapshot, sizeof(errors), hipMemcpyDeviceToHost), "MoE checks");
            for (int j = 0; j < 10; ++j) if (errors[j] != 0x7f7f7f7f)
                throw std::runtime_error(std::string("MoE mismatch ") + names[j] + " card " + std::to_string(k.dev)
                    + " layer " + std::to_string(i) + " row " + std::to_string(start+errors[j]));
        }
    }

    template<class T>
    void moe_tap(int i, const char * name, T * src, int width, size_t stride = sizeof(activations)) {
        std::vector<T> data(m*width);
        e.card[0].on();
        ref_check(hipMemcpy2D(data.data(), width*sizeof(T), src, stride, width*sizeof(T), m,
                              hipMemcpyDeviceToHost), "MoE replay rows");
        e.save(0, i, name, data);
    }

    void routed(int i) {
        auto * b = e.card[0].rows;
        if (trace_moe) {
            moe_tap(i, "moe_in", b->streams, HC*D);
            moe_tap(i, "moe_shortcut", b->routed, D);
        }
        if (profile_moe) e.sync();
        const auto begin = profile_moe ? clock::now() : clock::time_point{};
        if (experts == moe_mode::check) {
            moe_compare(moe_stage::input, true);
            ffn(i, true, false);
        }
        ffn(i, true, experts != moe_mode::r1);
        if (experts == moe_mode::check) moe_results(i);
        if (profile_moe) {
            e.sync();
            moe_ms += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
        }
        if (trace_moe) {
            moe_tap(i, "moe_ids", b->ids, USED);
            moe_tap(i, "moe_norm", b->norm_weight, USED);
            moe_tap(i, "moe_scaled", b->scaled_weight, USED);
            moe_tap(i, "moe_latent", b->latent, LATENT);
            moe_tap(i, "moe_update", e.card[0].exchange->update, D, sizeof(exchange_row));
            moe_tap(i, "moe_out", b->streams, HC*D);
        }
        ++moe_layers;
    }

    void ffn(int i, bool moe, bool fast) {
        if (moe) {
            dense([&](dense_panel & p, int) {
                p.router(i, p.k.layers[i]);
                p.pack(p.k.rows->routed, D);
                p.project(i, "latent_down", p.k.layers[i].latent_down, p.k.rows->latent);
            });
            if (trace_moe && (fast || experts == moe_mode::r1))
                moe_tap(i, "moe_projected", e.card[0].rows->latent, LATENT);
            moe_compare(moe_stage::projection, !fast);
            if (profile_moe) e.sync();
            const auto begin = profile_moe ? clock::now() : clock::time_point{};
            if (fast) {
                for (auto & k : e.card) {
                    k.on();
                    fast_moe(k, i, e.hp.expert_scale, m);
                }
            } else rows([&](engine_card & k, int) {
                // Count each tie just once when both paths run.
                ref_route_row(k.b, k.layers[i], e.hp, experts == moe_mode::check ? nullptr : k.ties+i);
                ref_experts_row<true>(k.b, k.layers[i], k.x);
            });
            if (profile_moe) {
                e.sync();
                core_ms += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
            }
            moe_compare(moe_stage::partial, !fast);
            reduce(LATENT);
            moe_compare(moe_stage::reduced, !fast);
            if (tap && (fast || experts == moe_mode::r1)) e.router_taps(0, i);
        }
        if (fast) {
            for (auto & k : e.card) {
                k.on();
                const auto & l = k.layers[i];
                auto * b = k.rows;
                ref_norm<<<dim3(1,m), WAVE>>>(k.exchange->update, b->latent, LATENT, e.hp.rms_eps, l.routed_norm, XLD, LD);
                ref_read<<<m, 256>>>(b->streams, l.ffn.read, b->read, LD);
                ref_norm<<<dim3(1,m), WAVE>>>(b->read, b->xn, D, e.hp.rms_eps, l.ffn.norm, LD, LD);
            }
        } else rows([&](engine_card & k, int) {
            const auto & l = k.layers[i];
            if (moe) ref_norm<<<1, WAVE>>>(k.x->update, k.b->latent, LATENT, e.hp.rms_eps, l.routed_norm);
            k.read(l.ffn.read, l.ffn.norm, e.hp.rms_eps, k.b->xn);
        });
        dense([&](dense_panel & p, int c) {
            const auto & l = p.k.layers[i];
            auto * b = p.k.rows;
            if (moe) {
                p.pack(b->latent + c * (LATENT/2), LATENT/2);
                p.project(i, "latent_up", l.latent_up, b->latent_part);
            }
            p.pack(b->xn, D);
            p.project(i, "ffn_up", l.up, b->ff);
            if (fast) ref_dense_activation<<<dim3(1,m), 256>>>(b->ff, l.up.rows, LD);
        });
        if (!fast) rows([&](engine_card & k, int) {
            ref_dense_activation<<<1, WAVE>>>(k.b->ff, k.layers[i].up.rows);
        });
        dense([&](dense_panel & p, int) {
            const auto & l = p.k.layers[i];
            p.pack(p.k.rows->ff, l.down.cols);
            p.project(i, "ffn_down", l.down, p.k.exchange->part, XLD);
            if (fast) moe_join<<<m, 256>>>(p.k.rows, p.k.exchange);
        });
        if (moe && !fast) rows([](engine_card & k, int) {
            ref_sum<order::shared_latent><<<1, WAVE>>>(k.x->part, k.b->latent_part, k.x->part, D);
        });
        if (fast) {
            reduce(D);
            for (auto & k : e.card) {
                k.on();
                const auto & hc = k.layers[i].ffn;
                ref_write<<<m, 256>>>(k.rows->streams, hc.mix, hc.write, k.exchange->update, LD, XLD);
            }
        } else write(i, true);
        if (moe) moe_compare(moe_stage::output, !fast);
    }

    int head() {
        rows([&](engine_card & k, int) { k.read(k.head_read, k.head_norm, e.hp.rms_eps, k.b->xn); });
        // Project every row. Tile vocabulary into the now-dead expert-up
        // rows so only the last row needs a full vocabulary buffer.
        dense([&](dense_panel & p, int) {
            constexpr int tile = 8192;
            static_assert(LOCAL_VOCAB % tile == 0 && tile <= USED * LOCAL_EXP);
            auto & k = p.k;
            p.pack(k.rows->xn, D);
            for (int off = 0; off < LOCAL_VOCAB; off += tile) {
                q8_matrix w{k.head.values + off*D, k.head.scales + off*(D/32), tile, D};
                p.project(NL, "head", w, k.rows->exp_up, LD, off);
                if (last) ref_check(hipMemcpyAsync(k.logits + off, k.b->exp_up, tile*sizeof(float),
                                                  hipMemcpyDeviceToDevice), "last head row");
            }
        });
        if (!last) return -1;
        for (int c = 0; c < 2; ++c) {
            auto & k = e.card[c];
            k.on();
            ref_argmax<<<1, WAVE>>>(k.logits, c * LOCAL_VOCAB, &k.winner->local);
        }
        return e.merge_head(0);
    }

    int run(const int32_t * prompt) {
        const auto begin = clock::now();
        rows([&](engine_card & k, int t) { ref_embed<<<1, WAVE>>>(k.embedding, prompt[t], k.b->streams); });
        for (int i = 0; i < NL; ++i) {
            if (tap) e.replicated(0, i, "l_in", e.card[0].b->streams, e.card[1].b->streams, HC*D);
            const bool trace = dsa_tap && !e.hp.layers[i].recurrent();
            if (trace) for (int t = 0; t < m; ++t)
                e.replicated(t, i, "l_in", e.card[0].rows[t].streams, e.card[1].rows[t].streams, HC*D);
            if (e.hp.layers[i].recurrent()) gdp_tap(i, "gdp_in");
            const auto & l = e.hp.layers[i];
            if (l.n_ff_exp) shortcut(i);
            mixer(i);
            if (l.n_ff_exp) routed(i);
            else if (l.n_ff) ffn(i, false, false);
            if (trace) for (int t = 0; t < m; ++t) {
                for (auto & k : e.card) k.b = k.rows+t;
                if (l.n_ff_exp) e.router_taps(t, i);
                e.replicated(t, i, "l_out", e.card[0].b->streams, e.card[1].b->streams, HC*D);
            }
            if (l.recurrent()) gdp_tap(i, "gdp_out");
            if (tap) e.replicated(0, i, "l_out", e.card[0].b->streams, e.card[1].b->streams, HC*D);
        }
        if (dsa == dsa_mode::check)
            fprintf(stderr, "mistral5: MQA %d blocks/card start=%d rows=%d sparse=%d heads, FP16 caches, scores and ordered IDs bit-exact vs R1\n",
                    MQA_LAYERS, start, m, std::min(m, std::max(0, start+m-INDEX_K)));
        if (profile_dsa) fprintf(stderr, "mistral5: rows=%d visible=%d MQA+index=%.3f ms full mixers=%.3f ms (%d blocks)\n",
                                m, start+m, dsa_ms, mixer_ms, MQA_LAYERS);
        if (experts == moe_mode::check)
            fprintf(stderr, "mistral5: %d MoE layers/card x %d rows, IDs, weights, latents, updates and residuals bit-exact vs R1\n",
                    moe_layers, m);
        if (profile_moe)
            fprintf(stderr, "mistral5: %d MoE layers rows=%d visible=%d routed core=%.3f ms full MoE=%.3f ms\n",
                    moe_layers, m, start+m, core_ms, moe_ms);
        int next = head();
        if (mode == gdp_path::check)
            fprintf(stderr, "mistral5: %d GDP blocks/card, %d outputs + %d state + %d history per card bit-exact vs R1 chunk\n",
                    GDP_LAYERS, m*VO*GDP_LAYERS, NS*GDP_LAYERS, NH*GDP_LAYERS);
        if (profile_gdp) fprintf(stderr, "mistral5: rows=%d GDP=%.3f ms (32 blocks)\n", m, gdp_ms);
        for (auto & p : panels) p.finish_checks();
        if (profile) {
            const double total = std::chrono::duration<double, std::milli>(clock::now()-begin).count();
            fprintf(stderr, "mistral5: rows=%d total=%.3f ms dense=%.3f ms (%.3f%%) R1/rest=%.3f ms\n",
                    m, total, dense_ms, 100*dense_ms/total, total - dense_ms);
        }
        return next;
    }
};

static int prefill(ref_engine & e, const int32_t * prompt, int n, int chunk,
                   const std::atomic<bool> & aborted, qz_stats & st) {
    e.reset();
    const bool check = qz_env_on("QZ_M5_GEMM_CHECK");
    int next = -1;
    try {
        for (int start = 0; start < n; start += chunk) {
            const int m = std::min(chunk, n-start);
            ++st.prefill_cycles;
            prefill_chunk work(e, aborted, start, m, start+m == n, check);
            next = work.run(prompt + start);
        }
    } catch (const prefill_chunk::cancelled &) {
        e.sync();  // drain both readers before the next request can reset or reuse any slot
        return -1;
    }
    return next;
}
