// R1 prefix driver. Included inside namespace m5, after m5_ref_kernels.h.
// Only scripts/mistral5_ref/r1_run.cpp instantiates this path.
#pragma once

static_assert(QZ_NC == 2, "R1 currently implements TP2");
constexpr int REF_LAYERS = 3;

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
};

struct ref_buffers {
    float state[REF_LAYERS][HEADS * STATE * V];
    float history[REF_LAYERS][(CONV - 1) * CHANNELS];
    float streams[HC * D], read[D], xn[D], part[D], peer[D], update[D];
    float qkv[CHANNELS], mixed[CHANNELS], gate[VO], alpha[HEADS], beta[R * HEADS];
    float output[VO], ff[LOCAL_FF];
    q8_input input;
};

struct ref_card {
    int dev = -1;
    qz_loader loader;
    ref_buffers * b = nullptr;
    q8_matrix embedding{};
    ref_layer layers[REF_LAYERS]{};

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
            if (!t || !t->vals || t->type != type || (type == GGML_TYPE_Q8_0 && !t->scal))
                throw std::runtime_error("missing or invalid weight " + name);
            return *t;
        };
        auto f = [&](const char * name) { return (const float *) tensor(name, GGML_TYPE_F32).vals; };
        auto q = [&](const char * name) {
            const auto & t = tensor(name, GGML_TYPE_Q8_0);
            return q8_matrix{(const int8_t *) t.vals, (const __half *) t.scal, (int) t.ne1, (int) t.ne0};
        };
        embedding = q("token_embd.weight");
        for (int i = 0; i < REF_LAYERS; ++i) {
            prefix = "blk." + std::to_string(i) + ".";
            auto & l = layers[i];
            l.attn = {f("hc_attn_read.weight"), f("attn_norm.weight"), f("hc_attn_mix.weight"), f("hc_attn_write.weight")};
            l.q = q("attn_q.weight"); l.k = q("attn_k.weight"); l.v = q("attn_v.weight");
            l.gate = q("attn_gate.weight"); l.out = q("attn_output.weight");
            l.alpha = q("ssm_alpha.weight"); l.beta = q("ssm_beta.weight");
            l.conv = f("ssm_conv1d.weight"); l.dt = f("ssm_dt.bias");
            l.a = f("ssm_a.weight"); l.norm = f("ssm_norm.weight");
            if (hp.layers[i].n_ff) {
                l.ffn = {f("hc_ffn_read.weight"), f("ffn_norm.weight"), f("hc_ffn_mix.weight"), f("hc_ffn_write.weight")};
                l.up = q("ffn_up.weight"); l.down = q("ffn_down.weight");
            }
        }
    }

    void read(const ref_hc & hc, float eps) {
        ref_read<<<1, WAVE>>>(b->streams, hc.read, b->read);
        ref_norm<<<1, WAVE>>>(b->read, b->xn, D, eps, hc.norm);
        quantize(b->xn, D);
    }

    void quantize(const float * x, int n) {
        ref_quantize<<<n / 32, 32>>>(x, &b->input);
    }

    void project(q8_matrix w, float * y) {
        ref_matvec<<<w.rows, 8>>>(w, &b->input, y);
    }

    void gdp(int i, const hparams & hp) {
        const ref_layer & l = layers[i];
        read(l.attn, hp.rms_eps);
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
        project(l.out, b->part);
    }

    void dense(int i, float eps) {
        const ref_layer & l = layers[i];
        read(l.ffn, eps);
        project(l.up, b->ff);
        ref_dense_activation<<<1, WAVE>>>(b->ff);
        quantize(b->ff, LOCAL_FF);
        project(l.down, b->part);
    }
};

struct ref_engine {
    hparams hp{};
    ref_card card[2];
    std::filesystem::path tap_dir;
    std::string prompt;
    int checked_streams = 0, written = 0;

    void load(const char * path) {
        qz_gguf g;
        if (!g.open(path) || !parse(g, hp) || !check_tensors(g, hp))
            throw std::runtime_error("invalid Mistral5 GGUF");
        if (qz_dev_select() || qz_ncard != 2 || qz_nphys != 2 || !qz_peer_enable())
            throw std::runtime_error("R1 requires two MI50s");
        // Use step 02's slice spec, but never transfer weights beyond this prefix.
        auto prefix = [](const char * name) {
            return !strncmp(name, "blk.0.", 6) || !strncmp(name, "blk.1.", 6) || !strncmp(name, "blk.2.", 6);
        };
        std::vector<qz_load_target> targets;
        for (int c = 0; c < 2; ++c) {
            ref_card & k = card[c];
            k.dev = qz_dev_of(c);
            k.loader.host = [](const char * name) { return !strcmp(name, "token_embd.weight"); };
            k.loader.skip = [c, prefix](const char * name) {
                return !prefix(name) && (c || strcmp(name, "token_embd.weight"));
            };
            k.loader.slice = [this, prefix](const char * name, int rank, int64_t, qz_slice & s) {
                return prefix(name) && tp_spec(hp, name, rank, s);
            };
            targets.push_back({&k.loader, k.dev, c});
        }
        if (!qz_load_weights(path, g, targets) || !qz_host_share(card[1].loader, card[0].loader, "token_embd.weight"))
            throw std::runtime_error("cannot load prefix weights");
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

    void write(int layer, bool ffn) {
        sync();
        for (int c = 0; c < 2; ++c) {
            auto & dst = card[c];
            auto & src = card[1 - c];
            dst.on();
            M5_HIP(hipMemcpyPeer(dst.b->peer, dst.dev, src.b->part, src.dev, D * sizeof(float)));
        }
        for (int c = 0; c < 2; ++c) {
            auto & k = card[c];
            k.on();
            auto * b = k.b;
            const auto & hc = ffn ? k.layers[layer].ffn : k.layers[layer].attn;
            ref_sum<<<1, WAVE>>>(c ? b->peer : b->part, c ? b->part : b->peer, b->update);
            ref_write<<<1, WAVE>>>(b->streams, hc.mix, hc.write, b->update);
        }
    }

    void save(int row, int layer, const char * name, const std::vector<float> & values) {
        const auto file = tap_dir / (prompt + "." + std::to_string(row) + "." + name + "-" + std::to_string(layer));
        std::ofstream out(file, std::ios::binary);
        out.write((const char *) values.data(), values.size() * sizeof(float));
        out.close();
        if (!out) throw std::runtime_error("cannot write " + file.string());
        ++written;
    }

    static bool traced(int row) { return row == 0 || row == 1 || row == 4; }

    void replicated(int row, int i, const char * name, const float * x0, const float * x1, int n) {
        std::vector<float> a(n), b(n);
        card[0].on();
        M5_HIP(hipMemcpy(a.data(), x0, n * sizeof(float), hipMemcpyDeviceToHost));
        card[1].on();
        M5_HIP(hipMemcpy(b.data(), x1, n * sizeof(float), hipMemcpyDeviceToHost));
        if (memcmp(a.data(), b.data(), n * sizeof(float)))
            throw std::runtime_error(std::string(name) + "-" + std::to_string(i) + " differs across cards at row " + std::to_string(row));
        if (traced(row)) save(row, i, name, a);
    }

    void mixer_taps(int row, int i) {
        replicated(row, i, "attn_norm", card[0].b->xn, card[1].b->xn, D);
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
        save(row, i, "new_state", state);
        save(row, i, "conv_input", history);
    }

    // Negative rows are prompt tokens before the first decision.
    void token(int id, int row) {
        for (auto & k : card) {
            k.on();
            ref_embed<<<1, WAVE>>>(k.embedding, id, k.b->streams);
        }
        for (int i = 0; i < REF_LAYERS; ++i) {
            for (auto & k : card) { k.on(); k.gdp(i, hp); }
            write(i, false);
            if (!tap_dir.empty() && traced(row)) mixer_taps(row, i);
            if (hp.layers[i].n_ff) {
                for (auto & k : card) { k.on(); k.dense(i, hp.rms_eps); }
                write(i, true);
            }
            if (!tap_dir.empty()) {
                replicated(row, i, "l_out", card[0].b->streams, card[1].b->streams, HC * D);
                ++checked_streams;
            }
        }
    }
};

#undef M5_HIP
