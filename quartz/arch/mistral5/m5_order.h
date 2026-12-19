// Arithmetic policy shared by R1 and the independent CPU replay. No HIP or
// GGML dependencies. A new order must have implementations on both sides:
// the CPU-only cases below fail to compile until their dispatch is extended.
#pragma once

namespace m5::order {
enum class kind { llama_cpu };

inline constexpr kind dense          = kind::llama_cpu;  // Q8_0 GEMV and GEMM, including the head
inline constexpr kind expert_up      = kind::llama_cpu;
inline constexpr kind expert_down    = kind::llama_cpu;
inline constexpr kind expert_sum     = kind::llama_cpu;  // weighted local latent
inline constexpr kind router_dot     = kind::llama_cpu;
inline constexpr kind router_sum     = kind::llama_cpu;
inline constexpr kind hc_read        = kind::llama_cpu;
inline constexpr kind hc_write       = kind::llama_cpu;
inline constexpr kind rms_sum        = kind::llama_cpu;
inline constexpr kind conv           = kind::llama_cpu;
inline constexpr kind state_dot      = kind::llama_cpu;  // GDP delta and query
inline constexpr kind layer_norm     = kind::llama_cpu;
inline constexpr kind index_proj     = kind::llama_cpu;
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
