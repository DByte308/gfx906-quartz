// Arithmetic policy shared by R1 and the independent CPU replay. No HIP or
// GGML dependencies. A new order must have implementations on both sides:
// the CPU-only cases below fail to compile until their dispatch is extended.
#pragma once
#include "../../core/nc.h"

namespace m5::order {
enum class kind { llama_cpu, block32_fma, wy_f32, serial_fma, online_f32, lane32, lane64, tree_f64, flash_f16, dot2_f16, serial_dot2, tree32_f32, online_dot2 };

// pf_gemm and pf_gemm_sm visit K in ascending 32-element blocks. Sum
// each signed byte dot exactly, multiply the two widened half scales,
// then perform one FP32 FMA into a single accumulator per output.

inline constexpr int splits = QZ_NC;
inline constexpr kind dense          = kind::block32_fma;  // prefill Q8_0, including its last-row head
// The TP4 latent-up slice has six Q8 blocks. Its 4-row tile stops
// after block 5, with precisely the same single FMA chain as TP2.
inline constexpr kind latent_up_prefill = splits == 4 ? kind::block32_fma : dense;
// Prompt MXFP4 up and down: exact signed integer dot per 32 weights,
// then FMA in increasing K-block order with E8M0/2 times the widened
// Q8_0 scale. Every tile and expert load uses this same single chain.
inline constexpr kind expert_prefill = kind::block32_fma;
// Native Q8 decode (qz_gemv_coal16_t1). Add the two int32
// half-block dots exactly. Multiply by the weight scale, then by the
// activation scale, with separate FP32 roundings. Lane b%64 adds
// blocks b in order, then reduce XOR 32,16,8,4,2,1.
// MXFP4 assigns whole blocks of 32 to lanes, including the TP2 down
// slice of 64 blocks (32 on TP4). In both cases visit K in increasing lane strides,
// then add XOR partners width/2 ... 1. Unused lanes start at +0.
inline constexpr kind dense_decode   = kind::lane64;
inline constexpr kind expert_up      = kind::lane32;
inline constexpr kind expert_down    = kind::lane64;
// One-token NextN (including the prompt cache seed) and every
// verification row use the same reductions as a standalone decode.
inline constexpr kind mtp_eh = kind::lane64, mtp_dense = kind::lane64, mtp_head = kind::lane64;
inline constexpr kind mtp_up = kind::lane32, mtp_down = kind::lane64;
inline constexpr kind verify_dense = dense_decode;
static_assert(mtp_eh == dense_decode && mtp_dense == dense_decode && mtp_head == dense_decode &&
              mtp_up == expert_up && mtp_down == expert_down && verify_dense == dense_decode);
inline constexpr int lanes(kind k) { return k == kind::lane32 ? 32 : k == kind::lane64 ? 64 : 0; }
// Decode HC, routed, and NextN RMS: round squares to FP32, sum in FP64
// at stride 256, reduce XOR 32..1 per wave, then (0+2)+(1+3).
inline constexpr int decode_rms_threads = 256;
inline constexpr kind decode_rms        = kind::tree_f64;
inline constexpr kind decode_norm       = kind::tree_f64;  // GDP wave-strided FP64 tree + XOR 32..1
inline constexpr kind decode_layer_norm = kind::tree_f64;  // MQA stride-256 FP64 tree + XOR 32..1 + (0+2)+(1+3)
inline constexpr kind expert_sum     = kind::llama_cpu;  // weighted local latent
inline constexpr kind router_dot        = kind::llama_cpu;  // prefill router GEMM
inline constexpr kind decode_router_dot = kind::tree32_f32; // decode router: 32 lanes, 8 BF16/lane, XOR 16..1
inline constexpr kind router_sum     = kind::llama_cpu;
inline constexpr kind hc_read        = kind::llama_cpu;
inline constexpr kind hc_write       = kind::llama_cpu;
inline constexpr kind rms_sum        = kind::llama_cpu;
inline constexpr kind conv           = kind::llama_cpu;
inline constexpr kind state_dot      = kind::llama_cpu;  // sequential decode
// Prompt-wide WY groups, including across driver chunk boundaries.
// FP32 products of decays in time order. Dots add the even and
// odd FMA chains once. Triangular solves, output and state updates
// visit the three steps per token in increasing order, one FMA per step.
inline constexpr kind gdp_prefill    = kind::wy_f32;
inline constexpr int wy_tokens = 8, wy_chains = 2;
inline constexpr kind layer_norm     = kind::llama_cpu;
inline constexpr kind index_proj     = kind::llama_cpu;
// Prompt index GEMM: FP16 query and key, one chain of 64 v_dot2_f32_f16
// over ascending pairs of dimensions (each rounds its 3-term sum once),
// followed by the same four uncontracted weighted ReLUs as decode.
// Prompt QK: stride-32 FMA chains, then XOR 1,16,8,4,2. Scale by 1/16.
// Four consecutive entries (time or selected-ID order) per online step.
// Use ggml vector exp, add probabilities (0+2)+(1+3), FMA the old
// denominator by the rescale into this sum. Rescale the numerator,
// FMA values in order and multiply by one FP32 reciprocal at the end.
inline constexpr kind index_prefill  = kind::serial_dot2;
inline constexpr kind mqa_prefill    = kind::online_f32;
inline constexpr int online_keys = 4;
// Rows with a selection (more than 2,048 visible) round the query to FP16.
// Lane l of 8 runs one chain of 16 v_dot2_f32_f16 over the pairs of
// dimensions 64r+8l..64r+8l+7, r ascending, then XOR 4,2,1. The softmax and
// the values follow mqa_prefill.
inline constexpr kind mqa_sparse     = kind::online_dot2;

// Decode attention: Qwen4-style flash attention with FP16 v_dot2 QK/V (exact
// 3-term fused sum a0*b0+a1*b1+c rounded once to FP32, pinned by fdot2_test.cpp),
// XOR-swizzled 32-key LDS tiles, online softmax with fixed deg-6 FMA polynomial
// exp2 (m5_exp2_f32) + FP16 probs, fixed 2-tile (64-key) splits independent of T,
// and ascending combine. R1 adopts the exact same arithmetic and order.
inline constexpr kind decode_attention = kind::flash_f16;
// Decode indexer scoring: FP16 query + FP16 key, 16 lanes per key (8 elements/lane
// via 4 v_dot2_f32_f16), XOR 8,4,2,1 reduce, ReLU * weight summed over 4 heads.
// R1 adopts the exact same arithmetic and order.
inline constexpr kind decode_index     = kind::dot2_f16;

// Decode uses the original padded time axis and two-pass CPU trees (R1 oracle).
inline constexpr kind index_dot      = kind::llama_cpu;
inline constexpr kind index_sum      = kind::llama_cpu;
inline constexpr kind attention_dot  = kind::llama_cpu;
inline constexpr kind softmax_sum    = kind::llama_cpu;
inline constexpr kind attention_value = kind::llama_cpu;
inline constexpr kind shared_latent  = kind::llama_cpu;
// FP32 in ascending rank pairs. TP4 adds (0+1) + (2+3) after the
// pair exchange. Local trees are unchanged, with zero unused lanes.
inline constexpr kind cross_card     = kind::llama_cpu;

template<kind... Orders>
inline constexpr bool cpu = ((Orders == kind::llama_cpu) && ...);
} // namespace m5::order
