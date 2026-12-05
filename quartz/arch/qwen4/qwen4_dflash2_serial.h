// Qwen4 DFlash2 correctness path. The backbone runs on rank 0 and the target
// head stays sharded. Included inside q40 after qwen4_prefill.h.
#pragma once

struct q4_df_serial {
    static constexpr int rows = df_block_rows - 1, hidden = df_block_hidden, rank = 256;
    static constexpr int window = DF_KV_WINDOW, head = DF_KV_HEAD_DIM;
    static constexpr size_t plane = (size_t) window * head;

    qz_loader weights;
    df_block_buffers block{};
    __half * context[2] = {};
    float * logits[2] = {}, * gate = nullptr, * rank1_scales = nullptr;
    unsigned char * rank1_codes = nullptr;
    std::vector<__half> local = std::vector<__half>(plane);
    std::vector<__half> remote = std::vector<__half>(plane);
    std::vector<__half> packed = std::vector<__half>(2 * plane);
    std::vector<unsigned char> host_codes = std::vector<unsigned char>(rows * hidden);
    std::vector<float> host_scales = std::vector<float>(rows * hidden / 32);
    std::vector<float> host_logits = std::vector<float>((size_t) rows * VOCAB);
    std::array<float, rows * rank> host_gate{};
    std::vector<float> pred_scales, succ_scales;
    const int8_t * pred_codes = nullptr, * succ_codes = nullptr;
    int mask = -1;

    ~q4_df_serial() {
        (void) hipSetDevice(qz_dev_of(0));
        free_weights(weights);
    }

    static void set_policy(qz_loader & L) {
        L.skip = [](const char * name) {
            const std::string_view key(name);
            return key != "output_norm.weight" && key.compare(0, 9, "selector_") != 0 && key.compare(0, 4, "blk.") != 0;
        };
        L.host = [](const char * name) {
            const std::string_view key(name);
            return key == "selector_predecessor.weight" || key == "selector_successor.weight";
        };
    }

    static bool estimate(const qz_gguf & g, double (&bytes)[2], double & host) {
        qz_loader L;
        set_policy(L);
        if (!L.plan(g, 0)) return false;
        const size_t block_floats = df_block_rows * (6 * hidden + df_block_dynamic + 2 * df_block_kv + 2 * df_block_ff);
        bytes[0] += L.need_bytes + 4 * plane * sizeof(__half) + (block_floats + rows * rank) * sizeof(float)
                  + df_block_rows * df_block_ff * (1 + sizeof(float) / 32.0);
        const size_t head_bytes = ((size_t) rows * VOCAB / 2) * sizeof(float);
        bytes[0] += head_bytes;
        bytes[1] += head_bytes + rows * hidden * (1 + sizeof(float) / 32.0);
        host = L.host_bytes;
        return true;
    }

    bool load(q4p_engine & e, const char * path, const qz_gguf & g) {
        set_policy(weights);
        if (!weights.load(path, g, qz_dev_of(0), 0)) return false;
        mask = g.u32("tokenizer.ggml.mask_token_id");
        auto selector_table = [&](const char * key, std::vector<float> & scales) {
            const auto & table = *weights.get(key);
            const auto * src = static_cast<const __half *>(table.scal);
            scales.resize((size_t) VOCAB * rank / 32);
            std::transform(src, src + scales.size(), scales.begin(), [](const __half h) { return __half2float(h); });
            return static_cast<const int8_t *>(table.vals);
        };
        pred_codes = selector_table("selector_predecessor.weight", pred_scales);
        succ_codes = selector_table("selector_successor.weight", succ_scales);
        e.on(0);
        auto activation = [&](int width) { return e.alloc<float>((size_t) df_block_rows * width, false); };
        block = {activation(hidden), activation(hidden), activation(hidden), activation(hidden),
                 activation(df_block_dynamic), activation(hidden), activation(df_block_kv), activation(df_block_kv),
                 activation(hidden), activation(df_block_ff), activation(df_block_ff),
                 e.alloc<unsigned char>(df_block_rows * df_block_ff, false), activation(df_block_ff / 32)};
        for (auto & ptr : context) ptr = e.alloc<__half>(2 * plane, false);
        gate = e.alloc<float>(rows * rank, false);
        logits[0] = e.alloc<float>((size_t) rows * e.nvl, false);
        e.on(1);
        logits[1] = e.alloc<float>((size_t) rows * e.nvl, false);
        rank1_codes = e.alloc<unsigned char>(rows * hidden, false);
        rank1_scales = e.alloc<float>(rows * hidden / 32, false);
        return true;
    }

    void read_ring(q4p_engine & e, int c, int il, bool value, int first, int count, __half * dst) {
        e.on(c);
        const __half * src = e.df_cache->ring(c, il, value);
        const int slot = first % window;
        const int linear = std::min(count, window - slot);
        QR_CHECK(hipMemcpy(dst, src + (size_t) slot * head, (size_t) linear * head * sizeof(__half), hipMemcpyDeviceToHost));
        if (linear < count)
            QR_CHECK(hipMemcpy(dst + linear * head, src, (size_t) (count - linear) * head * sizeof(__half), hipMemcpyDeviceToHost));
    }

    void pack_context(q4p_engine & e, int il, int first, int count) {
        for (int v = 0; v < 2; ++v) {
            read_ring(e, 0, il, v, first, count, local.data());
            read_ring(e, 1, il, v, first, count, remote.data());
            for (int row = 0; row < count; ++row) {
                std::copy_n(local.data() + row * head, head, packed.data() + row * 2 * head);
                std::copy_n(remote.data() + row * head, head, packed.data() + (row * 2 + 1) * head);
            }
            e.on(0);
            QR_CHECK(hipMemcpy(context[v], packed.data(), (size_t) count * 2 * head * sizeof(__half), hipMemcpyHostToDevice));
        }
    }

    std::array<int, rows> propose(q4p_engine & e, int anchor) {
        const int pos = (int) e.toks.size();
        const int first = std::max(0, pos - window);
        if (e.df_end != pos || e.df_begin > first) {
            fprintf(stderr, "qwen4 dflash2: draft context missing at position %d\n", pos);
            throw qr_error{};
        }
        e.on(0);
        const auto & c0 = e.C[0];
        df_launch_block(block, reinterpret_cast<const char *>(c0.emb_v), c0.emb_s,
            anchor, mask, pos, pos - first, e.df_cache->cards[0].freq,
            qr_f32(weights, "output_norm.weight"), e.df_cache->eps,
            [&](int il, const char * name) -> const qz_dev_tensor & {
                return *weights.get(q4_df_cache::layer_tensor(il, name).c_str());
            },
            [&](int il) {
                pack_context(e, il, first, pos - first);
                return std::pair{context[0], context[1]};
            },
            [](const char *, int, const float *, int) {});
        const auto project = [&](const qw & w, const unsigned char * codes, const float * scales, float * dst) {
            df_context_gemv<<<dim3((w.N + 3) / 4, rows), 256>>>(codes, scales,
                reinterpret_cast<const char *>(w.v), w.s, w.K, w.N, dst);
            QR_CHECK(hipGetLastError());
        };
        const auto selector = qr_q8(weights, "selector_hidden.weight");
        project(selector, block.codes, block.scales, gate);
        project(e.C[0].out_w, block.codes, block.scales, logits[0]);
        QR_CHECK(hipMemcpy(host_gate.data(), gate, sizeof(host_gate), hipMemcpyDeviceToHost));
        QR_CHECK(hipMemcpy(host_codes.data(), block.codes, host_codes.size(), hipMemcpyDeviceToHost));
        QR_CHECK(hipMemcpy(host_scales.data(), block.scales, host_scales.size() * sizeof(float), hipMemcpyDeviceToHost));

        e.on(1);
        QR_CHECK(hipMemcpy(rank1_codes, host_codes.data(), host_codes.size(), hipMemcpyHostToDevice));
        QR_CHECK(hipMemcpy(rank1_scales, host_scales.data(), host_scales.size() * sizeof(float), hipMemcpyHostToDevice));
        project(e.C[1].out_w, rank1_codes, rank1_scales, logits[1]);
        for (int c = 0; c < 2; ++c) {
            e.on(c);
            QR_CHECK(hipMemcpy2D(host_logits.data() + c * e.nvl, VOCAB * sizeof(float),
                logits[c], e.nvl * sizeof(float), e.nvl * sizeof(float), rows, hipMemcpyDeviceToHost));
        }

        std::array<int, rows> proposed{};
        int prev = anchor;
        for (int row = 0; row < rows; ++row) {
            prev = df_select_candidate(host_logits.data() + (size_t) row * VOCAB, host_gate.data() + row * rank,
                pred_codes + (size_t) prev * rank, pred_scales.data() + (size_t) prev * (rank / 32),
                succ_codes, succ_scales.data(), VOCAB);
            proposed[row] = prev;
        }
        return proposed;
    }
};
