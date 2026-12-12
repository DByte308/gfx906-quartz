// Included inside q40 after qwen4_ref.h. Each card owns one draft K/V head.
#pragma once

struct q4_df_cache {
    static constexpr int layers = std::size(DF_TAP_LAYERS);
    static constexpr int input = layers * D, tile = 64, head = DF_KV_HEAD_DIM;
    static constexpr int tap_rows = P4_M < DF_KV_WINDOW ? P4_M : DF_KV_WINDOW;
    static constexpr size_t plane = (size_t) DF_KV_WINDOW * head;

    static inline int dev_of(int lc) { return qz_dev_of(Q4_HEAD0 + lc); }

    struct card {
        qz_loader weights;
        const qz_dev_tensor * fc = nullptr, * key[layers] = {}, * value[layers] = {};
        const float * enc_norm = nullptr, * key_norm[layers] = {};
        float * taps = nullptr, * scales = nullptr, * enc = nullptr, * k = nullptr, * v = nullptr;
        unsigned char * codes = nullptr;
        __half * ring_k = nullptr, * ring_v = nullptr;
        double * freq = nullptr;
        __half * slot_k[8] = {}, * slot_v[8] = {};   // the batch slots' rings (allocated on first use)
        int * fill_pos_d = nullptr, * fill_pos_h = nullptr;
        hipGraphExec_t fill_graph[9] = {};
        bool fill_graphs = true;
    } cards[2];
    float eps = 0;

    q4_df_cache() = default;
    q4_df_cache(const q4_df_cache &) = delete;
    q4_df_cache & operator=(const q4_df_cache &) = delete;

    ~q4_df_cache() {
        for (int c = 0; c < 2; ++c) {
            if (hipSetDevice(dev_of(c)) != hipSuccess) continue;
            (void) hipDeviceSynchronize();
            auto & b = cards[c];
            for (int n = 0; n < 9; ++n)
                if (b.fill_graph[n]) { (void) hipGraphExecDestroy(b.fill_graph[n]); b.fill_graph[n] = nullptr; }
            if (b.fill_pos_h) { (void) hipHostFree(b.fill_pos_h); b.fill_pos_h = nullptr; }
            for (const auto & t : b.weights.ts) {
                if (t.vals) (void) qz_dfree(t.vals);
                if (t.scal) (void) qz_dfree(t.scal);
            }
            void * arrays[] = {b.taps, b.scales, b.enc, b.k, b.v, b.codes, b.ring_k, b.ring_v, b.freq, b.fill_pos_d};
            for (void * p : arrays) if (p) (void) qz_dfree(p);
            for (int sl = 0; sl < 8; ++sl) {
                if (b.slot_k[sl]) (void) qz_dfree(b.slot_k[sl]);
                if (b.slot_v[sl]) (void) qz_dfree(b.slot_v[sl]);
            }
        }
    }

    static std::string layer_tensor(int il, const char * name) { return "blk." + std::to_string(il) + "." + name; }

    static void set_policy(qz_loader & L) {
        const auto kv = [](const char * name) {
            const std::string_view tensor(name), key(".attn_k.weight"), value(".attn_v.weight");
            if (tensor.size() < key.size() || tensor.find("blk.") != 0) return false;
            const auto tail = tensor.substr(tensor.size() - key.size());
            return tail == key || tail == value;
        };
        L.skip = [kv](const char * name) {
            if (kv(name) || strcmp(name, "fc.weight") == 0 || strcmp(name, "enc.output_norm.weight") == 0)
                return false;
            for (int il = 0; il < layers; ++il)
                if (layer_tensor(il, "attn_k_norm.weight") == name) return false;
            return true;
        };
        L.slice = [kv](const char * name, int c, int64_t, qz_slice & s) {
            if (!kv(name)) return false;
            s.rows.resize(head);
            std::iota(s.rows.begin(), s.rows.end(), c * head);
            return true;
        };
    }

    static constexpr size_t scratch_bytes() {
        return ((size_t) tap_rows * input + tile * (input / 32 + D + 2 * head)) * sizeof(float) +
               (size_t) tile * input * sizeof(unsigned char) + 2 * layers * plane * sizeof(__half) +
               head / 2 * sizeof(double);
    }

    static bool estimate(const qz_gguf & g, double (&bytes)[2]) {
        for (int c = 0; c < 2; ++c) {
            qz_loader L;
            set_policy(L);
            if (!L.plan(g, c)) return false;
            bytes[c] = (double) L.need_bytes + scratch_bytes();
        }
        return true;
    }

    bool load(const char * path, const qz_gguf & g) {
        eps = g.f32("dflash.attention.layer_norm_rms_epsilon");
        const double base = g.f32("dflash.rope.freq_base");
        std::array<double, head / 2> freq{};
        for (int i = 0; i < head / 2; ++i) freq[i] = std::pow(base, -2.0 * i / head);
        for (int c = 0; c < 2; ++c) {
            auto & b = cards[c];
            set_policy(b.weights);
            if (!b.weights.load(path, g, dev_of(c), c)) return false;
            b.fc = b.weights.get("fc.weight");
            b.enc_norm = static_cast<const float *>(b.weights.get("enc.output_norm.weight")->vals);
            for (int il = 0; il < layers; ++il) {
                b.key[il] = b.weights.get(layer_tensor(il, "attn_k.weight").c_str());
                b.value[il] = b.weights.get(layer_tensor(il, "attn_v.weight").c_str());
                b.key_norm[il] = static_cast<const float *>(b.weights.get(layer_tensor(il, "attn_k_norm.weight").c_str())->vals);
            }
            QR_CHECK(qz_dmalloc(&b.taps, (size_t) tap_rows * input * sizeof(float), "dflash2 taps"));
            QR_CHECK(qz_dmalloc(&b.codes, (size_t) tile * input, "dflash2 projection"));
            QR_CHECK(qz_dmalloc(&b.scales, (size_t) tile * (input / 32) * sizeof(float), "dflash2 projection"));
            QR_CHECK(qz_dmalloc(&b.enc, (size_t) tile * D * sizeof(float), "dflash2 projection"));
            QR_CHECK(qz_dmalloc(&b.k, (size_t) tile * head * sizeof(float), "dflash2 projection"));
            QR_CHECK(qz_dmalloc(&b.v, (size_t) tile * head * sizeof(float), "dflash2 projection"));
            QR_CHECK(qz_dmalloc(&b.ring_k, layers * plane * sizeof(__half), "dflash2 K/V"));
            QR_CHECK(qz_dmalloc(&b.ring_v, layers * plane * sizeof(__half), "dflash2 K/V"));
            QR_CHECK(qz_dmalloc(&b.freq, sizeof(freq), "dflash2 RoPE"));
            QR_CHECK(hipMemcpy(b.freq, freq.data(), sizeof(freq), hipMemcpyHostToDevice));
            QR_CHECK(qz_dmalloc(&b.fill_pos_d, sizeof(int), "dflash2 fill pos"));
            QR_CHECK(hipHostMalloc(&b.fill_pos_h, sizeof(int), hipHostMallocDefault));
            b.fill_graphs = !qz_env_on("QZ_NO_GRAPHS");
        }
        return true;
    }

    void capture(int c, int tap, const float * mixed, int rows, hipStream_t stream) {
        QR_CHECK(hipMemcpy2DAsync(cards[c].taps + tap * D, input * sizeof(float), mixed, D * sizeof(float),
                                 D * sizeof(float), rows, hipMemcpyDeviceToDevice, stream));
    }

    // rows 0 .. n - 1 of b.codes / b.scales through w into dst (n <= tile)
    static void proj(card & b, const qz_dev_tensor & w, float * dst, int n, hipStream_t stream) {
        const int out = w.ne1;
        const int gx = (out + 3) / 4;
        const char * wv = static_cast<const char *>(w.vals);
        const __half * ws = static_cast<const __half *>(w.scal);
        if (n == 1) {
            df_context_gemv_t<1><<<dim3(gx, 1), 256, 0, stream>>>(b.codes, b.scales, wv, ws, w.ne0, out, 1, dst);
        } else if (n == 2) {
            df_context_gemv_t<2><<<dim3(gx, 1), 256, 0, stream>>>(b.codes, b.scales, wv, ws, w.ne0, out, 2, dst);
        } else if (n <= 4) {
            df_context_gemv_t<4><<<dim3(gx, 1), 256, 0, stream>>>(b.codes, b.scales, wv, ws, w.ne0, out, n, dst);
        } else {
            df_context_gemv_t<8><<<dim3(gx, (n + 7) / 8), 256, 0, stream>>>(b.codes, b.scales, wv, ws, w.ne0, out, n, dst);
        }
    }

    // the batch slots' drafter context: slot sl's ring, a copy of the live one at its take
    void slot_copy_live(int c, int sl, hipStream_t stream) {
        auto & b = cards[c];
        if (!b.slot_k[sl]) {
            QR_CHECK(qz_dmalloc(&b.slot_k[sl], layers * plane * sizeof(__half), "dflash2 slot K/V"));
            QR_CHECK(qz_dmalloc(&b.slot_v[sl], layers * plane * sizeof(__half), "dflash2 slot K/V"));
        }
        QR_CHECK(hipMemcpyAsync(b.slot_k[sl], b.ring_k, layers * plane * sizeof(__half), hipMemcpyDeviceToDevice, stream));
        QR_CHECK(hipMemcpyAsync(b.slot_v[sl], b.ring_v, layers * plane * sizeof(__half), hipMemcpyDeviceToDevice, stream));
    }

    // a wide round's rows into the slots' rings: taps [R][input] (the round's rows), stream s's
    // rows r0[s] .. r0[s] + nacc[s] - 1 at positions pos[s] .. into slot sl[s]'s ring
    void fill_streams(int c, const float * taps, int R, int NS, const int * r0, const int * nacc,
                      const int * pos, const int * sl, hipStream_t stream) {
        auto & b = cards[c];
        const int n = R;
        df_context_quant<<<n * (input / 256), 256, 0, stream>>>(taps, b.codes, b.scales);
        proj(b, *b.fc, b.enc, n, stream);
        df_context_norm<<<n, 256, 0, stream>>>(b.enc, b.enc_norm, eps);
        df_context_quant<<<n * (D / 256), 256, 0, stream>>>(b.enc, b.codes, b.scales);
        for (int il = 0; il < layers; ++il) {
            proj(b, *b.key[il], b.k, n, stream);
            proj(b, *b.value[il], b.v, n, stream);
            for (int s = 0; s < NS; ++s) {
                if (nacc[s] <= 0 || !b.slot_k[sl[s]]) continue;
                float * k = b.k + (size_t) r0[s] * head, * v = b.v + (size_t) r0[s] * head;
                df_context_key<<<dim3(1, nacc[s]), 64, 0, stream>>>(k, b.key_norm[il], nullptr, b.freq, eps, 1, pos[s]);
                df_kv_store<<<nacc[s], head, 0, stream>>>(k, v, b.slot_k[sl[s]] + il * plane, b.slot_v[sl[s]] + il * plane, pos[s]);
            }
        }
        QR_CHECK(hipGetLastError());
    }

    void fill(int c, int first_pos, int rows, hipStream_t stream, int src_row_off = 0) {
        auto & b = cards[c];
        if (rows >= 1 && rows <= 8 && src_row_off == 0 && b.fill_graphs && b.fill_pos_d && b.fill_pos_h) {
            if (!b.fill_graph[rows]) {
                QR_CHECK(hipStreamSynchronize(stream));
                const hipError_t err = qz_graph_capture(stream, hipStreamCaptureModeThreadLocal, b.fill_graph[rows], [&] {
                    const int n = rows;
                    auto project = [&](const qz_dev_tensor & w, float * dst) { proj(b, w, dst, n, stream); };
                    df_context_quant<<<n * (input / 256), 256, 0, stream>>>(b.taps, b.codes, b.scales);
                    project(*b.fc, b.enc);
                    df_context_norm<<<n, 256, 0, stream>>>(b.enc, b.enc_norm, eps);
                    df_context_quant<<<n * (D / 256), 256, 0, stream>>>(b.enc, b.codes, b.scales);
                    for (int il = 0; il < layers; ++il) {
                        project(*b.key[il], b.k);
                        project(*b.value[il], b.v);
                        df_context_key<<<dim3(1, n), 64, 0, stream>>>(b.k, b.key_norm[il], nullptr, b.freq, eps, 1, 0, b.fill_pos_d);
                        df_kv_store<<<n, head, 0, stream>>>(b.k, b.v, b.ring_k + il * plane, b.ring_v + il * plane, 0, b.fill_pos_d);
                    }
                    return hipGetLastError();
                });
                if (err != hipSuccess) {
                    b.fill_graphs = false;
                }
            }
            if (b.fill_graphs && b.fill_graph[rows]) {
                *b.fill_pos_h = first_pos;
                QR_CHECK(hipMemcpyAsync(b.fill_pos_d, b.fill_pos_h, sizeof(int), hipMemcpyHostToDevice, stream));
                QR_CHECK(hipGraphLaunch(b.fill_graph[rows], stream));
                return;
            }
        }
        for (int offset = 0; offset < rows; offset += tile) {
            const int n = std::min(tile, rows - offset);
            auto project = [&](const qz_dev_tensor & w, float * dst) { proj(b, w, dst, n, stream); };
            df_context_quant<<<n * (input / 256), 256, 0, stream>>>(b.taps + (size_t) (src_row_off + offset) * input, b.codes, b.scales);
            project(*b.fc, b.enc);
            df_context_norm<<<n, 256, 0, stream>>>(b.enc, b.enc_norm, eps);
            df_context_quant<<<n * (D / 256), 256, 0, stream>>>(b.enc, b.codes, b.scales);
            for (int il = 0; il < layers; ++il) {
                project(*b.key[il], b.k);
                project(*b.value[il], b.v);
                df_context_key<<<dim3(1, n), 64, 0, stream>>>(b.k, b.key_norm[il], nullptr, b.freq, eps, 1, first_pos + offset);
                df_kv_store<<<n, head, 0, stream>>>(b.k, b.v, b.ring_k + il * plane, b.ring_v + il * plane, first_pos + offset);
            }
            QR_CHECK(hipGetLastError());
        }
    }

    const __half * ring(int c, int il, bool value) const {
        const auto & b = cards[c];
        return (value ? b.ring_v : b.ring_k) + il * plane;
    }
};
