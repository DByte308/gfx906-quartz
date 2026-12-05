// Shared eight-row reference block for the standalone and live Qwen4 draft.
#pragma once

#include "loader.h"
#include "qwen4_dflash2_block_kernels.h"
#include "qwen4_dflash2_context_kernels.h"
#include "qwen4_dflash2_taps.h"

namespace q40 {

inline constexpr int df_block_rows = 8, df_block_hidden = 2048, df_block_ff = 6144;
inline constexpr int df_block_kv = 256, df_block_dynamic = df_block_hidden / 16 * 4;
inline constexpr int df_block_layers = std::size(DF_TAP_LAYERS);

struct df_block_buffers {
    float * x, * norm, * input, * residual, * coeff, * q, * k, * v, * attn, * gate, * up;
    unsigned char * codes;
    float * scales;
};

__global__ void df_block_copy(float * dst, const float * src) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

__global__ void df_block_add_residual(float * x, const float * delta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] += delta[i];
}

template <class Weight, class Context, class Save>
void df_launch_block(const df_block_buffers & b, const char * embedding, const __half * embedding_scale,
                     int anchor, int mask, int abs_pos, int n_context, const double * freq,
                     const float * output_norm, float eps, Weight weight, Context context, Save save) {
    auto quant = [&](const float * values, int width, int rows) {
        df_block_quant<<<rows * (width / 256), 256>>>(values, b.codes, b.scales);
    };
    auto project = [&](const qz_dev_tensor & w, float * dst) {
        const int out = w.ne1;
        df_context_gemv<<<dim3((out + 3) / 4, df_block_rows), 256>>>(b.codes, b.scales,
            static_cast<const char *>(w.vals), static_cast<const __half *>(w.scal), w.ne0, out, dst);
    };
    auto copy = [&](float * dst, const float * src) {
        df_block_copy<<<df_block_rows * df_block_hidden / 256, 256>>>(dst, src);
    };
    df_block_embed<<<df_block_rows, 256>>>(embedding, embedding_scale, anchor, mask, b.x);
    save("inp_noise_embd", -1, b.x, df_block_hidden);
    for (int il = 0; il < df_block_layers; ++il) {
        const auto w = [&](const char * name) -> const qz_dev_tensor & { return weight(il, name); };
        const auto f = [&](const char * name) { return static_cast<const float *>(w(name).vals); };
        copy(b.norm, b.x);
        df_block_norm<<<df_block_rows, 256>>>(b.norm, f("attn_norm.weight"), eps);
        quant(b.norm, df_block_hidden, df_block_rows);
        project(w("attn_conv_proj.weight"), b.coeff);
        df_block_conv<<<df_block_rows, 256>>>(b.norm, b.coeff, f("attn_conv_base"), 0, b.input);
        save("attn_conv_in", il, b.input, df_block_hidden);

        quant(b.input, df_block_hidden, df_block_rows);
        project(w("attn_q.weight"), b.q);
        project(w("attn_k.weight"), b.k);
        project(w("attn_v.weight"), b.v);
        df_context_key<<<dim3(16, df_block_rows), 64>>>(b.q, f("attn_q_norm.weight"), nullptr, freq, eps, 16, abs_pos);
        df_context_key<<<dim3(2, df_block_rows), 64>>>(b.k, f("attn_k_norm.weight"), nullptr, freq, eps, 2, abs_pos);
        save("Qcur", il, b.q, df_block_hidden);
        save("Kcur", il, b.k, df_block_kv);
        save("Vcur", il, b.v, df_block_kv);
        const auto [context_k, context_v] = context(il);
        df_block_attn<<<dim3(16, df_block_rows), 128>>>(b.q, b.k, b.v, context_k, context_v, n_context, b.attn);
        quant(b.attn, df_block_hidden, df_block_rows);
        project(w("attn_output.weight"), b.residual);
        df_block_conv<<<df_block_rows, 256>>>(b.residual, b.coeff, f("attn_conv_base"), 1, b.input);
        save("attn_conv_out", il, b.input, df_block_hidden);
        df_block_add_residual<<<df_block_rows * df_block_hidden / 256, 256>>>(b.x, b.input);
        save("ffn_inp", il, b.x, df_block_hidden);

        copy(b.norm, b.x);
        df_block_norm<<<df_block_rows, 256>>>(b.norm, f("ffn_norm.weight"), eps);
        quant(b.norm, df_block_hidden, df_block_rows);
        project(w("ffn_conv_proj.weight"), b.coeff);
        df_block_conv<<<df_block_rows, 256>>>(b.norm, b.coeff, f("ffn_conv_base"), 0, b.input);
        save("ffn_conv_in", il, b.input, df_block_hidden);
        quant(b.input, df_block_hidden, df_block_rows);
        project(w("ffn_gate.weight"), b.gate);
        project(w("ffn_up.weight"), b.up);
        df_block_swiglu<<<df_block_rows * df_block_ff / 256, 256>>>(b.gate, b.up);
        quant(b.up, df_block_ff, df_block_rows);
        project(w("ffn_down.weight"), b.residual);
        df_block_conv<<<df_block_rows, 256>>>(b.residual, b.coeff, f("ffn_conv_base"), 1, b.input);
        save("ffn_conv_out", il, b.input, df_block_hidden);
        df_block_add_residual<<<df_block_rows * df_block_hidden / 256, 256>>>(b.x, b.input);
        save("l_out", il, b.x, df_block_hidden);
    }

    df_block_norm<<<df_block_rows, 256>>>(b.x, output_norm, eps);
    save("result_norm", -1, b.x, df_block_hidden);
    quant(b.x + df_block_hidden, df_block_hidden, df_block_rows - 1);
}

} // namespace q40
