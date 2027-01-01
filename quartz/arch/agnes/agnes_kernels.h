#pragma once

// Lightweight prefill helper kernels for Agnes-3.1-Pro (TP4 on gfx906).
// Core decode lives in agnes_cycle.h; core prefill GEMM/MoE/GDN/QSA/SDMA live in agnes_prefill.h.

#include "agnes_hparams.h"
#include "agnes_cycle.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace agnes {

__device__ __forceinline__ float ag_silu(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float ag_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float ag_warp_sum(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}
__device__ __forceinline__ float ag_warp_max(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
    return v;
}

__device__ __forceinline__ void ag_quant_q8_lane32(
    float v, int8_t * __restrict__ qv, float * __restrict__ qs, size_t elem_idx, size_t blk_idx, int lane32
) {
    float amax = fabsf(v);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    const float sc = qz_q8_scale(amax / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lane32 == 0) qs[blk_idx] = sc;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qv[elem_idx] = int8_t(q);
}

// 1. Embedding lookup + 4-stream HC repeat
__global__ void k_ag_embed_repeat(
    const int32_t * __restrict__ ids,
    const int8_t * __restrict__ emb_v,
    const __half * __restrict__ emb_s,
    float * __restrict__ h_out,
    int N
) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N || idx >= D) return;
    const int64_t tok = ids[t];
    const int blk = idx >> 5;
    const float sc = __half2float(emb_s[tok * (D / 32) + blk]);
    const float v = sc * float(emb_v[tok * D + idx]);
    float * dst = h_out + size_t(t) * HCD;
    #pragma unroll
    for (int s = 0; s < HC; ++s) dst[s * D + idx] = v;
}

// 2. Layer-1 PLE helpers
__global__ void k_ag_hc_norm(
    const float * __restrict__ h, const float * __restrict__ w, float * __restrict__ out, int N, float eps
) {
    const int s = blockIdx.x, t = blockIdx.y;
    if (s >= HC || t >= N) return;
    const float * in = h + size_t(t) * HCD + s * D;
    float * dst = out + size_t(t) * HCD + s * D;
    const float * wg = w + s * D;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = in[i]; sum += v * v; }
    sum = ag_warp_sum(sum);
    __shared__ float sm[4];
    if ((threadIdx.x & 63) == 0) sm[threadIdx.x >> 6] = sum;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = in[i] * inv * (1.0f + wg[i]);
}

__global__ void k_ag_ple_gate(
    const float * __restrict__ key_norm, const float * __restrict__ query_norm,
    const float * __restrict__ val, float * __restrict__ gated_val, int N
) {
    const int s = blockIdx.x, t = blockIdx.y;
    if (s >= HC || t >= N) return;
    const float * kn = key_norm + size_t(t) * HCD + s * D;
    const float * qn = query_norm + size_t(t) * HCD + s * D;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += kn[i] * qn[i];
    sum = ag_warp_sum(sum);
    __shared__ float sm[4];
    if ((threadIdx.x & 63) == 0) sm[threadIdx.x >> 6] = sum;
    __syncthreads();
    __shared__ float sg;
    if (threadIdx.x == 0) {
        float g = (sm[0] + sm[1] + sm[2] + sm[3]) * rsqrtf(float(D));
        float ag = fmaxf(fabsf(g), 1e-6f);
        float sgn = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
        sg = ag_sigmoid(sqrtf(ag) * sgn);
    }
    __syncthreads();
    const float * vsrc = val + size_t(t) * D;
    float * dst = gated_val + size_t(t) * HCD + s * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = sg * vsrc[i];
}

__global__ void k_ag_ple_conv_add(
    float * __restrict__ h, const float * __restrict__ gated_val,
    const float * __restrict__ gv_normed, const float * __restrict__ conv_w,
    float * __restrict__ conv_state, int N
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    const float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float st[PLE_STATE];
    #pragma unroll
    for (int i = 0; i < PLE_STATE; ++i) st[i] = conv_state[size_t(i) * HCD + c];
    for (int t = 0; t < N; ++t) {
        const float x_cur = gv_normed[size_t(t) * HCD + c];
        const float conv = w0 * st[0] + w1 * st[3] + w2 * st[6] + w3 * x_cur;
        h[size_t(t) * HCD + c] += gated_val[size_t(t) * HCD + c] + ag_silu(conv);
        #pragma unroll
        for (int i = 0; i < PLE_STATE - 1; ++i) st[i] = st[i + 1];
        st[PLE_STATE - 1] = x_cur;
    }
    #pragma unroll
    for (int i = 0; i < PLE_STATE; ++i) conv_state[size_t(i) * HCD + c] = st[i];
}

// 3. Global QSA prefill prep, block pooling, and radix Top-512 selection
__global__ void k_ag_qsa_prep_kv(
    const float * __restrict__ q_gate, const float * __restrict__ k_in,
    const float * __restrict__ v_in, const float * __restrict__ idx_qk,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm,
    const float * __restrict__ iq_norm, const float * __restrict__ inv_freq,
    float yarn_mscale, float eps,
    float * __restrict__ q_out, float * __restrict__ gate_out, float * __restrict__ iq_out,
    __half * __restrict__ k_cache, __half * __restrict__ v_cache, __half * __restrict__ idx_k_cache,
    __half * const * __restrict__ host_k_pages, __half * const * __restrict__ host_v_pages,
    int card, int vram_mask, int pos0_arg, int N,
    int vram_base = 0, int host_base = 0, int idx_ring_base = 0, int idx_ring_mask = IDX_K_RING - 1
) {
    const int b = blockIdx.x, t = blockIdx.y;
    if (t >= N) return;
    const int pos = pos0_arg + t;
    const int tid = threadIdx.x;
    const int kvh = card >> 1;
    const bool wr_host = (host_k_pages != nullptr) && ((card & 1) == 0);

    __shared__ float buf[HD], sm[4];
    auto apply_norm_rope = [&](int dim, const float * norm_w) {
        float sum = (tid < dim) ? (buf[tid] * buf[tid]) : 0.0f;
        sum = ag_warp_sum(sum);
        if ((tid & 63) == 0) sm[tid >> 6] = sum;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(dim) + eps);
        if (tid < dim) buf[tid] = buf[tid] * inv * (1.0f + norm_w[tid]);
        __syncthreads();
        if (tid < ROPE_DIM / 2) {
            const float ang = float(pos) * inv_freq[tid];
            const float c = cosf(ang) * yarn_mscale, s = sinf(ang) * yarn_mscale;
            const float x0 = buf[tid], x1 = buf[tid + ROPE_DIM / 2];
            buf[tid] = x0 * c - x1 * s;
            buf[tid + ROPE_DIM / 2] = x1 * c + x0 * s;
        }
        __syncthreads();
    };

    if (b < LOCAL_NQ) {
        const float * src = q_gate + (size_t(t) * LOCAL_NQ + b) * (2 * HD);
        buf[tid] = src[tid];
        gate_out[(size_t(t) * LOCAL_NQ + b) * HD + tid] = src[HD + tid];
        __syncthreads();
        apply_norm_rope(HD, q_norm);
        q_out[(size_t(t) * LOCAL_NQ + b) * HD + tid] = buf[tid];
    } else if (b < LOCAL_NQ + NKV) {
        const int h = b - LOCAL_NQ;
        if (h != kvh) return; // Store ONLY this card's local KV head (2x less VRAM!)
        buf[tid] = k_in[(size_t(t) * NKV + h) * HD + tid];
        __syncthreads();
        apply_norm_rope(HD, k_norm);
        const __half kh = __float2half(buf[tid]);
        const __half vh = __float2half(v_in[(size_t(t) * NKV + h) * HD + tid]);
        const size_t vslot = size_t(vram_base + (pos & vram_mask)) * HD + tid;
        k_cache[vslot] = kh;
        v_cache[vslot] = vh;
        if (wr_host) {
            const int hp = host_base + pos;
            const int pg = hp >> KV_PAGE_SHIFT;
            const size_t hslot = size_t(hp & (KV_PAGE_TOKS - 1)) * HD + tid;
            host_k_pages[pg][hslot] = kh;
            host_v_pages[pg][hslot] = vh;
        }
    } else if (b < LOCAL_NQ + NKV + IDX_H) {
        const int h = b - LOCAL_NQ - NKV;
        if (tid < IDX_D) buf[tid] = idx_qk[size_t(t) * ((IDX_H + 1) * IDX_D) + h * IDX_D + tid];
        __syncthreads();
        apply_norm_rope(IDX_D, iq_norm);
        if (tid < IDX_D) iq_out[(size_t(t) * IDX_H + h) * IDX_D + tid] = buf[tid];
    } else {
        if (tid < IDX_D) idx_k_cache[size_t(idx_ring_base + (pos & idx_ring_mask)) * IDX_D + tid] = __float2half(idx_qk[size_t(t) * ((IDX_H + 1) * IDX_D) + IDX_H * IDX_D + tid]);
    }
}

__global__ void k_ag_qsa_pool_blocks(
    const __half * __restrict__ idx_k_cache, const float * __restrict__ ik_norm,
    const float * __restrict__ inv_freq, float yarn_mscale, float eps,
    __half * __restrict__ idx_blk_cache, const int32_t * __restrict__ /*unused*/, int blk0_arg, int n_blk_arg,
    int idx_ring_base = 0, int idx_ring_mask = IDX_K_RING - 1
) {
    const int tid = threadIdx.x;
    if (tid >= IDX_D || int(blockIdx.x) >= n_blk_arg) return;
    const int blk = blk0_arg + blockIdx.x;
    const int p0 = blk * IDX_COMP;
    __shared__ float buf[IDX_D], sm[2];
    float avg = 0.25f * (__half2float(idx_k_cache[size_t(idx_ring_base + ((p0 + 0) & idx_ring_mask)) * IDX_D + tid]) +
                         __half2float(idx_k_cache[size_t(idx_ring_base + ((p0 + 1) & idx_ring_mask)) * IDX_D + tid]) +
                         __half2float(idx_k_cache[size_t(idx_ring_base + ((p0 + 2) & idx_ring_mask)) * IDX_D + tid]) +
                         __half2float(idx_k_cache[size_t(idx_ring_base + ((p0 + 3) & idx_ring_mask)) * IDX_D + tid]));
    buf[tid] = avg;
    float s2 = ag_warp_sum(avg * avg);
    if ((tid & 63) == 0) sm[tid >> 6] = s2;
    __syncthreads();
    buf[tid] = buf[tid] * rsqrtf((sm[0] + sm[1]) / float(IDX_D) + eps) * (1.0f + ik_norm[tid]);
    __syncthreads();
    if (tid < ROPE_DIM / 2) {
        const float ang = float(p0) * inv_freq[tid];
        const float c = cosf(ang) * yarn_mscale, s = sinf(ang) * yarn_mscale;
        const float x0 = buf[tid], x1 = buf[tid + ROPE_DIM / 2];
        buf[tid] = x0 * c - x1 * s;
        buf[tid + ROPE_DIM / 2] = x1 * c + x0 * s;
    }
    __syncthreads();
    idx_blk_cache[size_t(blk) * IDX_D + tid] = __float2half(buf[tid]);
}

__global__ void k_ag_qsa_topk_blocks(
    const float * __restrict__ blk_scores, int32_t * __restrict__ sel_blks,
    const int32_t * __restrict__ /*unused*/, int pos0_arg, int N, int max_blks
) {
    const int t = blockIdx.x;
    if (t >= N) return;
    const int n_vis = (pos0_arg + t + 1) / IDX_COMP;
    if (n_vis <= IDX_TOPK) return;
    __shared__ ag_qsa_radix_sm<256> wk;
    ag_qsa_topk_exact<256>(blk_scores + size_t(t) * max_blks, sel_blks + size_t(t) * IDX_TOPK, n_vis, wk);
}

// 4. MoE router Top-10 + shared expert activation + shared gate dot
__global__ void k_ag_router_topk_and_sh_act(
    const float * __restrict__ logits, int32_t * __restrict__ top_ids, float * __restrict__ top_w,
    const float * __restrict__ sh_g, const float * __restrict__ sh_u,
    int8_t * __restrict__ sh_qv, float * __restrict__ sh_qs, int N
) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (t >= N) return;
    __shared__ float probs[N_EXP], sm[4], wv[4];
    __shared__ int wi[4];

    const float * row = logits + size_t(t) * N_EXP;
    float v0 = row[tid], v1 = row[tid + 256];
    float mx = ag_warp_max(fmaxf(v0, v1));
    if ((tid & 63) == 0) sm[tid >> 6] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));

    float e0 = expf(v0 - mx), e1 = expf(v1 - mx);
    float s = ag_warp_sum(e0 + e1);
    if ((tid & 63) == 0) sm[tid >> 6] = s;
    __syncthreads();
    float inv = 1.0f / (sm[0] + sm[1] + sm[2] + sm[3]);
    probs[tid] = e0 * inv;
    probs[tid + 256] = e1 * inv;
    __syncthreads();

    float wsum = 0.0f;
    float tw[TOP_K];
    for (int k = 0; k < TOP_K; ++k) {
        float lv0 = probs[tid], lv1 = probs[tid + 256];
        float bv = (lv0 >= lv1) ? lv0 : lv1;
        int   bi = (lv0 >= lv1) ? tid : (tid + 256);
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off);
            int   oi = __shfl_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 63) == 0) { wv[tid >> 6] = bv; wi[tid >> 6] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gb = wv[0]; int gi = wi[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (wv[w] > gb || (wv[w] == gb && wi[w] < gi)) { gb = wv[w]; gi = wi[w]; }
            }
            top_ids[size_t(t) * TOP_K + k] = gi;
            tw[k] = gb;
            wsum += gb;
            probs[gi] = -2.0f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float winv = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
        for (int k = 0; k < TOP_K; ++k) top_w[size_t(t) * TOP_K + k] = tw[k] * winv;
    }
    if (sh_qv && tid < LOCAL_SH_INTER) {
        const size_t idx = size_t(t) * LOCAL_SH_INTER + tid;
        const float act = ag_silu(sh_g[idx]) * sh_u[idx];
        ag_quant_q8_lane32(act, sh_qv, sh_qs, idx, idx >> 5, tid & 31);
    }
}

__global__ void k_ag_silu_mul(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = ag_silu(g[i]) * u[i];
}

__global__ void k_ag_dot_vec(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out, int N) {
    const int t = blockIdx.x;
    if (t >= N) return;
    const float * xt = x + size_t(t) * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xt[i] * w[i];
    s = ag_warp_sum(s);
    __shared__ float sm[4];
    if ((threadIdx.x & 63) == 0) sm[threadIdx.x >> 6] = s;
    __syncthreads();
    if (threadIdx.x == 0) out[t] = sm[0] + sm[1] + sm[2] + sm[3];
}

} // namespace agnes
