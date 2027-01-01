#pragma once

#include "gguf.h"

#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace agnes {

#ifndef QZ_NC
#define QZ_NC 4
#endif

constexpr int TP = QZ_NC;
constexpr int D = 2560;
constexpr int HC = 4;
constexpr int HCD = HC * D;       // 10240
constexpr int HC_LR = 320;
constexpr int NL = 56;
constexpr int FULL_ATTN_INT = 4;  // layers 3, 7, 11, ..., 55 (14 global + 42 delta)
constexpr int N_GLOBAL = NL / FULL_ATTN_INT; // 14
constexpr int N_DELTA  = NL - N_GLOBAL;      // 42

// Global attention (QSA Sparse-DSA)
constexpr int NQ = 24;
constexpr int NKV = 2;
constexpr int HD = 256;
constexpr int ROPE_DIM = 64;      // 256 * 0.25
constexpr int IDX_H = 4;
constexpr int IDX_KV_H = 1;
constexpr int IDX_D = 128;
constexpr int IDX_COMP = 4;
constexpr int IDX_TOPK = 512;     // 512 blocks * 4 = 2048 tokens
constexpr int IDX_BUDGET = IDX_TOPK * IDX_COMP; // 2048
constexpr int IDX_K_RING = 8192;  // Power-of-2 ring for unpooled tail tokens (saves 3.55 GB VRAM at 1M!)
constexpr int KV_PAGE_SHIFT = 16; // 65,536 tokens per Adaptive DHiSparse Host Pinned Page
constexpr int KV_PAGE_TOKS  = 1 << KV_PAGE_SHIFT; // 65536
constexpr int KV_MAX_PAGES  = 16; // Up to 1,048,576 (1M) tokens!
constexpr int KV_VRAM_WIN   = 262144; // 256K-token Hot-KV VRAM Ring (3.50 GiB/card with local NKV=1; ~3.1-3.7 GiB free!)
constexpr int SCORE_TILE    = 256;    // Score+TopK tiling in prefill (caps blk_scores_d at 256 MB even at 1M!)
constexpr int MAX_BATCH     = 4;      // Up to 4 concurrent coding sessions sharing the 1M DHiSparse pool!

// Adaptive DHiSparse 2-Tier Zero-Copy KV Reader (supports both Solo 1M and 4x250K Multi-Slot!):
// Hits 600 GB/s HBM2 VRAM Hot-Ring when p >= vram_start, else reads hipHostMallocMapped Host-RAM Page!
__device__ __forceinline__ const __half * ag_kv_rd(
    const __half * vram, __half * const * host_pages, int p, int vram_start, int vram_mask,
    int vram_base = 0, int host_base = 0
) {
    if (!host_pages || p >= vram_start) return vram + size_t(vram_base + (p & vram_mask)) * HD;
    const int hp = host_base + p;
    return host_pages[hp >> KV_PAGE_SHIFT] + size_t(hp & (KV_PAGE_TOKS - 1)) * HD;
}

// Linear attention (Gated DeltaNet)
constexpr int LIN_NK = 16;
constexpr int LIN_NV = 48;
constexpr int LIN_KD = 128;
constexpr int LIN_VD = 128;
constexpr int LIN_K_TOT = LIN_NK * LIN_KD;    // 2048
constexpr int LIN_V_TOT = LIN_NV * LIN_VD;    // 6144
constexpr int LIN_QKV   = 2 * LIN_K_TOT + LIN_V_TOT; // 10240
constexpr int LIN_CONV  = 4;

// MoE
constexpr int N_EXP = 512;
constexpr int TOP_K = 10;
constexpr int MOE_INTER = 640;
constexpr int SH_INTER  = 640;

// Vocab
constexpr int VOCAB = 248320;

// PLE (Per-Layer N-Gram Embedding on layer_idx == 1)
constexpr int PLE_LAYER = 1;
constexpr int PLE_NGRAM = 3;
constexpr int PLE_HEADS_PER = 8;
constexpr int PLE_HEADS = (PLE_NGRAM - 1) * PLE_HEADS_PER; // 16
constexpr int PLE_HDIM  = D / PLE_HEADS;                   // 160
constexpr int PLE_CONV  = 4;
constexpr int PLE_DIL   = 3;
constexpr int PLE_STATE = (PLE_CONV - 1) * PLE_DIL;        // 9

// Per-card TP4 slices (all exact multiples of 32!)
static_assert(TP == 4, "Agnes-3.1-Pro currently targets TP4 (make tp4)");
constexpr int LOCAL_NQ = NQ / TP;                 // 6
constexpr int LOCAL_Q_DIM = LOCAL_NQ * HD;        // 1536
constexpr int LOCAL_LIN_NK = LIN_NK / TP;         // 4
constexpr int LOCAL_LIN_NV = LIN_NV / TP;         // 12
constexpr int LOCAL_LIN_K  = LOCAL_LIN_NK * LIN_KD; // 512
constexpr int LOCAL_LIN_V  = LOCAL_LIN_NV * LIN_VD; // 1536
constexpr int LOCAL_LIN_QKV = 2 * LOCAL_LIN_K + LOCAL_LIN_V; // 2560
constexpr int LOCAL_MOE_INTER = MOE_INTER / TP;   // 160 (5 MXFP4 blocks!)
constexpr int LOCAL_SH_INTER  = SH_INTER / TP;    // 160 (5 Q8_0 blocks!)
constexpr int LOCAL_VOCAB = VOCAB / TP;           // 62080

inline bool is_global_layer(int l) { return (l % FULL_ATTN_INT) == (FULL_ATTN_INT - 1); }

struct hparams {
    int max_ctx = 65536;
    int max_pos_trained = 1000000;
    int orig_ctx = 262144;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float yarn_factor = 4.0f;
    int bos_id = 248044;
    int eos_id = 248044;
    std::string model_name = "Agnes-3.1-Pro";

    // Precomputed YaRN inverse frequencies [ROPE_DIM/2] and attention_scaling (mscale)
    float inv_freq[ROPE_DIM / 2];
    float yarn_mscale = 1.0f;

    bool load(const qz_gguf & g, int req_ctx) {
        model_name = g.str("general.name");
        if (model_name.empty()) model_name = "Agnes-3.1-Pro";
        max_pos_trained = int(g.u32("agnes_pro.context_length", 1000000));
        orig_ctx = int(g.u32("agnes_pro.rope.scaling.original_context_length", 262144));
        rms_eps = g.f32("agnes_pro.attention.layer_norm_rms_epsilon", 1e-6f);
        rope_theta = g.f32("agnes_pro.rope.freq_base", 10000000.0f);
        yarn_factor = g.f32("agnes_pro.rope.scaling.factor", 4.0f);
        bos_id = int(g.u32("tokenizer.ggml.bos_token_id", 248044));
        eos_id = int(g.u32("tokenizer.ggml.eos_token_id", 248044));
        max_ctx = (req_ctx > 0 && req_ctx <= max_pos_trained) ? req_ctx : 65536;
        compute_yarn();
        return true;
    }

    // Exact HuggingFace transformers YaRN (ROPE_INIT_FUNCTIONS["yarn"]) for partial_rotary_factor=0.25
    void compute_yarn() {
        const float factor = yarn_factor;
        const float beta_fast = 32.0f;
        const float beta_slow = 1.0f;
        const int dim = ROPE_DIM;
        auto find_correction_dim = [&](float num_rot) {
            return (dim * std::log(float(orig_ctx) / (num_rot * 2.0f * float(M_PI)))) / (2.0f * std::log(rope_theta));
        };
        float low = std::floor(find_correction_dim(beta_fast));
        float high = std::ceil(find_correction_dim(beta_slow));
        low = std::max(low, 0.0f);
        high = std::min(high, float(dim - 1));
        if (low == high) high += 0.001f;

        yarn_mscale = (factor <= 1.0f) ? 1.0f : (0.1f * std::log(factor) + 1.0f);
        for (int i = 0; i < dim / 2; ++i) {
            double pos_freq = std::pow(double(rope_theta), double(2 * i) / double(dim));
            double inv_extrap = 1.0 / pos_freq;
            double inv_interp = 1.0 / (double(factor) * pos_freq);
            float ramp = (float(i) - low) / (high - low);
            ramp = std::min(1.0f, std::max(0.0f, ramp));
            float extrap_factor = 1.0f - ramp;
            inv_freq[i] = float(inv_interp * (1.0f - extrap_factor) + inv_extrap * extrap_factor);
        }
    }
};

} // namespace agnes
