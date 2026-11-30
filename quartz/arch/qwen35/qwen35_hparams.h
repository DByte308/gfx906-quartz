// Hyperparameters and engine spec for Qwen3.8-27B (Q8_0): one sequence, TP2 over two cards, persistent
// kernel phases. Model-hardcoded by design.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gguf.h"

// Attention cache layout: one KV pool per card of physical pages, each 64 positions of
// all 34 layer buffers (16 trunk K, 16 trunk V, the MTP layer's K and V), every buffer
// [hkv][64][256] f16 inside the page. A layer buffer's pointer is the pool plus its
// subpage offset, and the page table maps a sequence's logical page (p >> 6) to its
// physical page, stored pre-multiplied by the 34 subpages: the f16 offset of position p,
// kv head kh is then (ptab[p >> 6] * hkv + kh) * 64 * 256 + (p & 63) * 256 from the
// buffer's pointer.
#define QZ_KV_SUB 34
#define QZ_PTAB_MAX 4352          // logical pages: 262144 positions plus the overhang
#if defined(__HIPCC__)
static __constant__ int qz_ptab[QZ_PTAB_MAX];   // the bound sequence's page table, per card
__host__ __device__
#endif
static inline size_t qz_kv_row(int p, int hkv, int kh) {
#if defined(__HIP_DEVICE_COMPILE__)
    const size_t pg = (size_t) qz_ptab[p >> 6];
#else
    const size_t pg = (size_t) (p >> 6) * QZ_KV_SUB;   // host: the identity table
#endif
    return (pg * hkv + kh) * (64 * 256) + (size_t) (p & 63) * 256;
}
// The same split in two, for loops whose positions share one page: the page's table
// entry once (from a uniform position), then the rows inside it.
#if defined(__HIPCC__)
__host__ __device__
#endif
static inline __attribute__((always_inline)) size_t qz_kv_pg(int p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (size_t) qz_ptab[p >> 6];
#else
    return (size_t) (p >> 6) * QZ_KV_SUB;
#endif
}
#if defined(__HIPCC__)
__host__ __device__
#endif
static inline size_t qz_kv_row_at(size_t pg, int p, int hkv, int kh) {
    return (pg * hkv + kh) * (64 * 256) + (size_t) (p & 63) * 256;
}

// Layer classes in the trunk. Attention layers are (i+1) % attn_interval == 0, the
// rest are gated delta net. Mirrors src/models/qwen35.cpp.
enum qz_layer_kind {
    QZ_LAYER_ATTN = 0,
    QZ_LAYER_RECR = 1,
    QZ_LAYER_MTP  = 2,   // nextn block, dense attention
};

struct qz_hparams {
    int n_vocab    = 0;   // 248320
    int d_model    = 0;   // 5120
    int n_ff       = 0;   // 17408
    int n_layer    = 0;   // trunk layers, 64
    int n_mtp      = 0;   // nextn blocks, 1
    int n_attn     = 0;   // full attention layers, 16
    int n_recr     = 0;   // gated delta net layers, 48
    int n_head     = 0;   // 24 q heads
    int n_kv       = 0;   // 4 kv heads
    int head_dim   = 0;   // 256
    int q_dim      = 0;   // n_head * head_dim
    int kv_dim     = 0;   // n_kv * head_dim
    int ssm_state  = 0;   // 128, per-head k/v dim
    int ssm_group  = 0;   // 16 k heads
    int ssm_rank   = 0;   // 48 v heads
    int ssm_conv   = 0;   // conv kernel, 4

    std::vector<uint8_t> layer_kind;   // per trunk+nextn layer, qz_layer_kind

    bool is_recr(int il) const { return layer_kind.empty() ? false : layer_kind[il] == QZ_LAYER_RECR; }

    bool load(const qz_gguf & g);

};
