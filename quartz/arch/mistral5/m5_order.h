// Arithmetic policy shared by R1 and the independent CPU replay. No HIP or
// GGML dependencies. A new order must have implementations on both sides:
// the CPU-only cases below fail to compile until their dispatch is extended.
#pragma once

namespace m5::order {
enum class kind { llama_cpu, block32_fma, wy_f32, serial_fma, online_f32 };

// pf_gemm and pf_gemm_sm visit K in ascending 32-element blocks. Sum
// each signed byte dot exactly, multiply the two widened half scales,
// then perform one FP32 FMA into a single accumulator per output.

inline constexpr kind dense          = kind::block32_fma;  // Q8_0 GEMV and GEMM, including the head
// Prompt MXFP4 up and down: exact signed integer dot per 32 weights,
// then FMA in increasing K-block order with E8M0/2 times the widened
// Q8_0 scale. Every tile and expert load uses this same single chain.
// The two row-at-a-time decode contractions retain their CPU trees.
inline constexpr kind expert_prefill = kind::block32_fma;
inline constexpr kind expert_up      = kind::llama_cpu;
inline constexpr kind expert_down    = kind::llama_cpu;
inline constexpr kind expert_sum     = kind::llama_cpu;  // weighted local latent
inline constexpr kind router_dot     = kind::llama_cpu;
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
// Prompt index GEMM: a single FMA chain in increasing dimension,
// followed by the same four uncontracted weighted ReLUs as decode.
// Prompt QK: stride-32 FMA chains, then XOR 1,16,8,4,2. Scale by 1/16.
// Four consecutive entries (time or selected-ID order) per online step.
// Use ggml vector exp, add probabilities (0+2)+(1+3), FMA the old
// denominator by the rescale into this sum. Rescale the numerator,
// FMA values in order and multiply by one FP32 reciprocal at the end.
inline constexpr kind index_prefill  = kind::serial_fma;
inline constexpr kind mqa_prefill    = kind::online_f32;
inline constexpr int online_keys = 4;

// The row-at-a-time decoder retains the original CPU trees.
inline constexpr kind index_dot      = kind::llama_cpu;
inline constexpr kind index_sum      = kind::llama_cpu;
inline constexpr kind attention_dot  = kind::llama_cpu;
inline constexpr kind softmax_sum    = kind::llama_cpu;
inline constexpr kind attention_value = kind::llama_cpu;
inline constexpr kind shared_latent  = kind::llama_cpu;
inline constexpr kind cross_card     = kind::llama_cpu;  // TP2 split, rank 0 + rank 1

template<kind... Orders>
inline constexpr bool cpu = ((Orders == kind::llama_cpu) && ...);
} // namespace m5::order
