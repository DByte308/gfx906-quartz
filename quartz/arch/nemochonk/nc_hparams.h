// NemoChonk (Mistral 5 Nano 95B-A7B) GGUF hyperparameters.
#pragma once

#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace nc {

struct hparams {
    int n_vocab = 0;
    int n_ctx_train = 0;
    int n_embd = 0;
    int n_layer = 0;            // trunk blocks (excludes MTP block)
    int n_layer_all = 0;        // n_layer + n_nextn
    int n_nextn = 0;            // 1 when MTP block is present
    int n_head = 0;
    int head_dim = 0;
    int n_stream = 3;           // hyper-connection residual streams (3)

    float rms_eps = 1e-5f;
    float ln_eps = 1e-6f;       // DSA indexer LayerNorm eps

    // DSA Lightning Indexer
    int idx_n_head = 0;
    int idx_head_dim = 0;
    int idx_top_k = 2048;

    // GDP (Gated Delta Product, r=3 Householder updates)
    int ssm_d_conv = 4;
    int ssm_d_inner = 0;
    int ssm_d_state = 128;
    int ssm_n_group = 0;
    int ssm_r = 3;              // Householder updates per token
    float ssm_decay_min = 0.0f; // < 0 means clamp g to [ssm_decay_min, 0]

    // Latent MoE
    int n_expert = 0;
    int n_expert_used = 0;
    int n_expert_shared = 1;
    int moe_latent = 0;
    float expert_scale = 1.0f;
    bool expert_norm = true;
    bool router_bias_on_logits = false;
    float relu_clamp = 16.0f;

    // Per-block arrays (size n_layer_all)
    std::vector<int> n_head_kv;
    std::vector<int> n_ff;
    std::vector<int> n_ff_exp;
    std::vector<bool> is_recr;

    bool load(const qz_gguf & g) {
        auto get_i = [&](const char * k, int def = 0) -> int {
            return (int) g.u32(k, (uint32_t) def);
        };
        auto get_f = [&](const char * k, float def = 0.0f) -> float {
            return g.f32(k, def);
        };
        auto get_arr_i = [&](const char * k, int n, int def) -> std::vector<int> {
            std::vector<int> out(n, def);
            const int64_t id = gguf_find_key(g.ctx, k);
            if (id < 0) return out;
            const enum gguf_type t = gguf_get_kv_type(g.ctx, id);
            if (t == GGUF_TYPE_ARRAY) {
                const size_t an = gguf_get_arr_n(g.ctx, id);
                const enum gguf_type et = gguf_get_arr_type(g.ctx, id);
                const void * data = gguf_get_arr_data(g.ctx, id);
                for (int i = 0; i < n && (size_t) i < an; ++i) {
                    if (et == GGUF_TYPE_UINT32) out[i] = (int) ((const uint32_t *) data)[i];
                    else if (et == GGUF_TYPE_INT32) out[i] = ((const int32_t *) data)[i];
                    else if (et == GGUF_TYPE_UINT64) out[i] = (int) ((const uint64_t *) data)[i];
                    else if (et == GGUF_TYPE_INT64) out[i] = (int) ((const int64_t *) data)[i];
                }
            } else {
                const int v = (int) g.u32(k, (uint32_t) def);
                out.assign(n, v);
            }
            return out;
        };

        const int64_t tok_id = gguf_find_key(g.ctx, "tokenizer.ggml.tokens");
        if (tok_id >= 0 && gguf_get_kv_type(g.ctx, tok_id) == GGUF_TYPE_ARRAY)
            n_vocab = (int) gguf_get_arr_n(g.ctx, tok_id);
        if (n_vocab == 0) n_vocab = get_i("nemochonk.vocab_size", 0);

        n_ctx_train = get_i("nemochonk.context_length", 1048576);
        n_embd      = get_i("nemochonk.embedding_length", 0);
        n_layer_all = get_i("nemochonk.block_count", 0);
        n_nextn     = get_i("nemochonk.nextn_predict_layers", 0);
        n_layer     = n_layer_all - n_nextn;
        n_head      = get_i("nemochonk.attention.head_count", 0);
        head_dim    = get_i("nemochonk.attention.key_length", 256);
        n_stream    = get_i("nemochonk.hyper_connection.count", 3);

        rms_eps = get_f("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
        ln_eps  = get_f("nemochonk.attention.layer_norm_epsilon", 1e-6f);

        idx_n_head   = get_i("nemochonk.attention.indexer.head_count", 4);
        idx_head_dim = get_i("nemochonk.attention.indexer.key_length", 128);
        idx_top_k    = get_i("nemochonk.attention.indexer.top_k", 2048);

        ssm_d_conv    = get_i("nemochonk.ssm.conv_kernel", 4);
        ssm_d_inner   = get_i("nemochonk.ssm.inner_size", 0);
        ssm_d_state   = get_i("nemochonk.ssm.state_size", 128);
        ssm_n_group   = get_i("nemochonk.ssm.group_count", 0);
        ssm_decay_min = get_f("nemochonk.ssm.decay_min", 0.0f);

        n_expert        = get_i("nemochonk.expert_count", 0);
        n_expert_used   = get_i("nemochonk.expert_used_count", 0);
        n_expert_shared = get_i("nemochonk.expert_shared_count", 1);
        moe_latent      = get_i("nemochonk.moe_latent_size", 0);
        expert_scale    = get_f("nemochonk.expert_weights_scale", 1.0f);
        expert_norm     = g.flag("nemochonk.expert_weights_norm", true);
        const std::string bias = g.str("nemochonk.router_bias_space");
        router_bias_on_logits = (bias == "logit");

        if (n_embd <= 0 || n_layer <= 0 || n_head <= 0 || n_vocab <= 0 || n_stream != 3) {
            fprintf(stderr, "nemochonk: invalid hparams (embd=%d layer=%d head=%d vocab=%d stream=%d)\n",
                    n_embd, n_layer, n_head, n_vocab, n_stream);
            return false;
        }

        n_head_kv = get_arr_i("nemochonk.attention.head_count_kv", n_layer_all, 0);
        n_ff      = get_arr_i("nemochonk.feed_forward_length", n_layer_all, 0);
        n_ff_exp  = get_arr_i("nemochonk.expert_feed_forward_length", n_layer_all, 0);
        is_recr.resize(n_layer_all, false);
        for (int i = 0; i < n_layer_all; ++i) is_recr[i] = (n_head_kv[i] == 0);

        return true;
    }
};

} // namespace nc
