// Host-only preflight for the RadixArk Qwen4 DFlash2 Q8_0 companion GGUF.
#include "capi.h"
#include "gguf.h"
#include "qwen4_dflash2_taps.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <sys/stat.h>

namespace q40 {

#include "qwen4_hparams.h"

constexpr int DF_LAYERS = 5, DF_ROWS = 8, DF_FF = 6144, DF_HEAD = 128;
constexpr int DF_CONV = 2, DF_GROUP = 16, DF_RANK = 256, DF_TOP = 16;
constexpr int DF_WINDOW = 2048, DF_MASK = 248077;

static bool draft_metadata(const qz_gguf & g) {
    const struct { const char * key; uint32_t value; } ints[] = {
        {"dflash.block_count", DF_LAYERS},
        {"dflash.block_size", DF_ROWS},
        {"dflash.context_length", 1048576},
        {"dflash.embedding_length", D},
        {"dflash.feed_forward_length", DF_FF},
        {"dflash.attention.head_count", HQ},
        {"dflash.attention.head_count_kv", HKV},
        {"dflash.attention.key_length", DF_HEAD},
        {"dflash.attention.value_length", DF_HEAD},
        {"dflash.attention.sliding_window", DF_WINDOW},
        {"dflash.rope.dimension_count", DF_HEAD},
        {"dflash.conv_kernel_size", DF_CONV},
        {"dflash.conv_group_size", DF_GROUP},
        {"dflash.selector_rank", DF_RANK},
        {"dflash.selector_top_k", DF_TOP},
        {"tokenizer.ggml.mask_token_id", DF_MASK},
    };
    for (const auto & [key, value] : ints) {
        if (gguf_get_kv_type(g.ctx, g.key(key)) != GGUF_TYPE_UINT32 || g.u32(key) != value) {
            fprintf(stderr, "qwen4 dflash2: expected %s = %u (u32)\n", key, value);
            return false;
        }
    }

    const struct { const char * key; float value; } floats[] = {
        {"dflash.rope.freq_base", 10000000.f},
        {"dflash.attention.layer_norm_rms_epsilon", 1e-6f},
        {"dflash.logit_scale", 1.f},
    };
    for (const auto & [key, value] : floats) {
        if (gguf_get_kv_type(g.ctx, g.key(key)) != GGUF_TYPE_FLOAT32 || g.f32(key) != value) {
            fprintf(stderr, "qwen4 dflash2: expected %s = %g (f32)\n", key, value);
            return false;
        }
    }
    // The converter records input-layer indices (source target_layer_ids + 1).
    if (g.ints("dflash.target_layers") != std::vector<int64_t>(std::begin(DF_TAP_LAYERS), std::end(DF_TAP_LAYERS))) {
        fprintf(stderr, "qwen4 dflash2: expected dflash.target_layers = [20, 24, 28, 32, 36]\n");
        return false;
    }
    if (g.ints("dflash.rope.dimension_sections") != std::vector<int64_t>{DF_HEAD / 2, 0, 0, 0}) {
        fprintf(stderr, "qwen4 dflash2: expected dflash.rope.dimension_sections = [64, 0, 0, 0]\n");
        return false;
    }
    if (!g.flag("dflash.attention.causal") ||
        gguf_get_arr_type(g.ctx, g.key("dflash.attention.sliding_window_pattern")) != GGUF_TYPE_BOOL ||
        g.ints("dflash.attention.sliding_window_pattern") != std::vector<int64_t>(DF_LAYERS, 1)) {
        fprintf(stderr, "qwen4 dflash2: expected causal attention with sliding windows in all five layers\n");
        return false;
    }
    return true;
}

static bool draft_tensors(const qz_gguf & g) {
    constexpr auto Q = GGML_TYPE_Q8_0, F = GGML_TYPE_F32;
    if (!g.shape("fc.weight", {DF_LAYERS * D, D}, Q) ||
        !g.shape("enc.output_norm.weight", {D}, F) ||
        !g.shape("output_norm.weight", {D}, F) ||
        !g.shape("selector_hidden.weight", {D, DF_RANK}, Q) ||
        !g.shape("selector_predecessor.weight", {DF_RANK, VOCAB}, Q) ||
        !g.shape("selector_successor.weight", {DF_RANK, VOCAB}, Q)) return false;

    const struct {
        const char * name;
        std::initializer_list<int64_t> dims;
        ggml_type type;
    } layer[] = {
        {"attn_conv_base", {D, DF_CONV, DF_CONV}, F},
        {"attn_conv_proj.weight", {D, DF_CONV * DF_CONV * (D / DF_GROUP)}, Q},
        {"attn_norm.weight", {D}, F},
        {"attn_q_norm.weight", {DF_HEAD}, F},
        {"attn_k_norm.weight", {DF_HEAD}, F},
        {"attn_q.weight", {D, HQ * DF_HEAD}, Q},
        {"attn_k.weight", {D, HKV * DF_HEAD}, Q},
        {"attn_v.weight", {D, HKV * DF_HEAD}, Q},
        {"attn_output.weight", {HQ * DF_HEAD, D}, Q},
        {"ffn_conv_base", {D, DF_CONV, DF_CONV}, F},
        {"ffn_conv_proj.weight", {D, DF_CONV * DF_CONV * (D / DF_GROUP)}, Q},
        {"ffn_norm.weight", {D}, F},
        {"ffn_gate.weight", {D, DF_FF}, Q},
        {"ffn_up.weight", {D, DF_FF}, Q},
        {"ffn_down.weight", {DF_FF, D}, Q},
    };
    for (int i = 0; i < DF_LAYERS; ++i) {
        const std::string prefix = "blk." + std::to_string(i) + ".";
        for (const auto & t : layer)
            if (!g.shape((prefix + t.name).c_str(), t.dims, t.type)) return false;
    }
    if (g.ctx->tinfo.size() != 6 + DF_LAYERS * std::size(layer)) {
        fprintf(stderr, "qwen4 dflash2: unexpected tensor count %zu\n", g.ctx->tinfo.size());
        return false;
    }
    return true;
}

// Shapes have already been checked, so the byte count fits in uint64_t.
static bool draft_extents(const qz_gguf & g, const char * path) {
    struct stat st {};
    const uint64_t base = g.ctx->data_offset_;
    if (stat(path, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || (uint64_t) st.st_size < base) {
        fprintf(stderr, "qwen4 dflash2: cannot determine tensor data size for %s\n", path);
        return false;
    }
    const uint64_t available = (uint64_t) st.st_size - base;
    std::vector<const gguf_tensor_info *> ordered;
    for (const auto & t : g.ctx->tinfo) ordered.push_back(&t);
    std::sort(ordered.begin(), ordered.end(), [](const auto * a, const auto * b) { return a->offset < b->offset; });

    uint64_t end = 0;
    for (const auto * t : ordered) {
        const uint64_t bytes = (uint64_t) t->ne[0] / ggml_blck_size(t->type) * ggml_type_size(t->type)
                             * t->ne[1] * t->ne[2] * t->ne[3];
        if (t->offset % g.ctx->alignment_ || t->offset < end) {
            fprintf(stderr, "qwen4 dflash2: tensor %s has a misaligned or overlapping offset\n", t->name.c_str());
            return false;
        }
        if (t->offset > available || bytes > available - t->offset) {
            fprintf(stderr, "qwen4 dflash2: tensor %s has a truncated payload\n", t->name.c_str());
            return false;
        }
        end = t->offset + bytes;
    }
    return true;
}

static bool draft_vocab(const qz_gguf & target, const qz_gguf & draft) {
    constexpr const char * tokens = "tokenizer.ggml.tokens";
    const int64_t tk = target.key(tokens), dk = draft.key(tokens);
    if (gguf_get_arr_type(target.ctx, tk) != GGUF_TYPE_STRING ||
        gguf_get_arr_type(draft.ctx, dk) != GGUF_TYPE_STRING ||
        gguf_get_arr_n(target.ctx, tk) != VOCAB || gguf_get_arr_n(draft.ctx, dk) != VOCAB ||
        target.str("tokenizer.ggml.pre") != "qwen4" || draft.str("tokenizer.ggml.pre") != "qwen4") {
        fprintf(stderr, "qwen4 dflash2: target and draft must carry the Qwen4 vocabulary of %d tokens\n", VOCAB);
        return false;
    }
    const auto & target_tokens = target.ctx->kvs[tk].strs;
    const auto & draft_tokens = draft.ctx->kvs[dk].strs;
    // The source config calls this <|MASK|>; both GGUFs use a padded vocabulary entry.
    if (target_tokens[DF_MASK].empty() || target_tokens[DF_MASK] != draft_tokens[DF_MASK]) {
        fprintf(stderr, "qwen4 dflash2: target and draft mask token %d differ\n", DF_MASK);
        return false;
    }
    const auto mismatch = std::mismatch(target_tokens.begin(), target_tokens.end(), draft_tokens.begin());
    if (mismatch.first != target_tokens.end()) {
        fprintf(stderr, "qwen4 dflash2: target and draft vocabulary differ at token %zu\n",
                (size_t) (mismatch.first - target_tokens.begin()));
        return false;
    }
    return true;
}

} // namespace q40

bool qz_qwen4_check_drafter(const qz_gguf & target, const char * path) {
    using namespace q40;
    qz_gguf draft;
    if (!draft.open(path)) {
        fprintf(stderr, "qwen4 dflash2: cannot read drafter GGUF %s\n", path);
        return false;
    }
    if (draft.str("general.architecture") != "dflash" || draft.ctx->files.size() != 1) {
        fprintf(stderr, "qwen4 dflash2: expected a single-file dflash GGUF at %s\n", path);
        return false;
    }
    if (!draft_metadata(draft) || !draft_tensors(draft) || !draft_extents(draft, path)) return false;

    hparams hp;
    if (target.str("general.architecture") != "qwen4exp" || !parse(target, hp) || !check_tensors(target)) {
        fprintf(stderr, "qwen4 dflash2: expected a Quartz-compatible Qwen4-35B-A3B Q8_0 target\n");
        return false;
    }
    if (!draft_vocab(target, draft)) return false;
    fprintf(stderr, "qwen4 dflash2: compatible Q8_0 drafter %s (block %d, window %d, mask %d)\n",
            path, DF_ROWS, DF_WINDOW, DF_MASK);
    return true;
}

extern "C" int qz_qwen4_drafter_preflight(const char * model, const char * drafter) {
    if (!model || !*model || !drafter || !*drafter) return -1;
    qz_gguf target;
    return target.open(model) && qz_qwen4_check_drafter(target, drafter) ? 0 : -1;
}
