// NemoChonk (Mistral 5 Nano 95B-A7B) Native MTP (blk.40) & Batched T-Token Verify Kernels for gfx906 (MI50).
// 0-spill Single-Stream Q8_0 + MXFP4 kernels captured into HIP Graphs for 350-450+ t/s TP4 decode!
#pragma once

#include "nc_decode_graph.h"

namespace nc {

static constexpr int NC_MTP_MAX_T = 6;  // solo MTP: up to 5 draft tokens + 1 accepted = T=6 verify
static constexpr int NC_VER_MAX_N = 12; // batched verify: up to 4x3=12 or 3x4=12 tokens
static constexpr int NC_SNAP_MAX  = 9;  // GDP rollback snapshots: covers 4x2(4), 2x4(6), 4x3(8), 3x4(9)

// ============================================================================
// PART A: Native MTP (blk.40) Draft Kernels (Single-Stream Q8_0, ~0.35 ms/draft!)
// ============================================================================

// A0. Zero-host-sync 4-card P2P Argmax All-Reduce + step metadata for chaining MTP drafts on-device!
//     Uses dedicated uncached am_in/am_flag P2P buffers and monotonic `seq` (completely decoupled from ar_in/ar_flag!).
//     Grid: <<<1, 1>>>
__global__ void k_nc_mtp_p2p_argmax_step(
        const float * __restrict__ my_v_ptr,
        const int32_t * __restrict__ my_i_ptr,
        const uint2 * __restrict__ my_in0,
        const uint2 * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,
        const uint32_t * __restrict__ my_f1,
        uint2 * __restrict__ p1_in0,
        uint32_t * __restrict__ p1_f0,
        uint2 * __restrict__ p2_in1,
        uint32_t * __restrict__ p2_f1,
        uint32_t seq,
        int32_t * __restrict__ meta_d,
        int32_t * __restrict__ draft_slot) {
    float bv = *my_v_ptr;
    int32_t bi = *my_i_ptr;
    // Hop 1: exchange with c^1
    *p1_in0 = make_uint2(__float_as_uint(bv), (uint32_t) bi);
    __threadfence_system();
    __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
        __builtin_amdgcn_s_sleep(0);
    __builtin_amdgcn_buffer_wbinvl1();
    {
        const uint2 pv = *my_in0;
        const float fv = __uint_as_float(pv.x);
        const int32_t fi = (int32_t) pv.y;
        if (fv > bv || (fv == bv && fi < bi)) { bv = fv; bi = fi; }
    }
    // Hop 2: exchange with c^3
    *p2_in1 = make_uint2(__float_as_uint(bv), (uint32_t) bi);
    __threadfence_system();
    __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
        __builtin_amdgcn_s_sleep(0);
    __builtin_amdgcn_buffer_wbinvl1();
    {
        const uint2 pv = *my_in1;
        const float fv = __uint_as_float(pv.x);
        const int32_t fi = (int32_t) pv.y;
        if (fv > bv || (fv == bv && fi < bi)) { bv = fv; bi = fi; }
    }
    if (draft_slot) __hip_atomic_store(draft_slot, bi, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&meta_d[0], bi, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&meta_d[1], meta_d[1] + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&meta_d[2], meta_d[2] + 8, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
}

// A1. Unified eh_proj input prep: concat(RMSNorm(emb[tok], enorm), RMSNorm(h_in, hnorm)) -> Q8_0 aq_eh[B][2*D]
//     PTR_ARR=false: contiguous h_in[B][D] (single-tok B=1 or mtp_commit B=k_last); PTR_ARR=true: float* const* h_ptrs[B]
//     Grid: <<<B, 384>>>
template <bool PTR_ARR = false>
__global__ __launch_bounds__(384, 2) void k_nc_mtp_eh_norm_q8(
        const uint16_t * __restrict__ tok_embd,
        const int32_t * __restrict__ toks_d,
        const void * __restrict__ h_in_ptr,
        const float * __restrict__ enorm,
        const float * __restrict__ hnorm,
        int8_t * __restrict__ aq_eh,
        float * __restrict__ as_eh,
        int D, float rms_eps) {
    __shared__ float sm_e[6], sm_h[6];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n8 = D >> 3, nblk = D >> 5;
    const int tok = toks_d[t];
    const uint16_t * esrc = tok_embd + (size_t) tok * D;
    const float4 * h4 = [&]() -> const float4 * {
        if constexpr (PTR_ARR) return (const float4 *) (((float * const *) h_in_ptr)[t]);
        else                   return (const float4 *) (((const float *) h_in_ptr) + (size_t) t * D);
    }();
    float4 ea = make_float4(0,0,0,0), eb = make_float4(0,0,0,0);
    float4 ha = make_float4(0,0,0,0), hb = make_float4(0,0,0,0);
    float sse = 0.0f, ssh = 0.0f;
    if (tid < n8) {
        const int base = tid * 8;
        ea = make_float4(nc_bf16_to_f32(esrc[base+0]), nc_bf16_to_f32(esrc[base+1]),
                         nc_bf16_to_f32(esrc[base+2]), nc_bf16_to_f32(esrc[base+3]));
        eb = make_float4(nc_bf16_to_f32(esrc[base+4]), nc_bf16_to_f32(esrc[base+5]),
                         nc_bf16_to_f32(esrc[base+6]), nc_bf16_to_f32(esrc[base+7]));
        ha = h4[tid * 2 + 0]; hb = h4[tid * 2 + 1];
        sse = ea.x*ea.x + ea.y*ea.y + ea.z*ea.z + ea.w*ea.w + eb.x*eb.x + eb.y*eb.y + eb.z*eb.z + eb.w*eb.w;
        ssh = ha.x*ha.x + ha.y*ha.y + ha.z*ha.z + ha.w*ha.w + hb.x*hb.x + hb.y*hb.y + hb.z*hb.z + hb.w*hb.w;
    }
    sse = nc_wsum64(sse); ssh = nc_wsum64(ssh);
    if (lane == 0) { sm_e[wave] = sse; sm_h[wave] = ssh; }
    __syncthreads();
    const float inve = rsqrtf((sm_e[0] + sm_e[1] + sm_e[2] + sm_e[3] + sm_e[4] + sm_e[5]) / (float) D + rms_eps);
    const float invh = rsqrtf((sm_h[0] + sm_h[1] + sm_h[2] + sm_h[3] + sm_h[4] + sm_h[5]) / (float) D + rms_eps);
    if (tid < n8) {
        const float4 * en4 = (const float4 *) enorm;
        const float4 * hn4 = (const float4 *) hnorm;
        const float4 we0 = en4[tid * 2 + 0], we1 = en4[tid * 2 + 1];
        const float4 wh0 = hn4[tid * 2 + 0], wh1 = hn4[tid * 2 + 1];
        ea = make_float4(ea.x*inve*we0.x, ea.y*inve*we0.y, ea.z*inve*we0.z, ea.w*inve*we0.w);
        eb = make_float4(eb.x*inve*we1.x, eb.y*inve*we1.y, eb.z*inve*we1.z, eb.w*inve*we1.w);
        ha = make_float4(ha.x*invh*wh0.x, ha.y*invh*wh0.y, ha.z*invh*wh0.z, ha.w*invh*wh0.w);
        hb = make_float4(hb.x*invh*wh1.x, hb.y*invh*wh1.y, hb.z*invh*wh1.z, hb.w*invh*wh1.w);
        float ame = fmaxf(fmaxf(fmaxf(fabsf(ea.x), fabsf(ea.y)), fmaxf(fabsf(ea.z), fabsf(ea.w))),
                          fmaxf(fmaxf(fabsf(eb.x), fabsf(eb.y)), fmaxf(fabsf(eb.z), fabsf(eb.w))));
        ame = fmaxf(ame, __shfl_xor(ame, 1, 64)); ame = fmaxf(ame, __shfl_xor(ame, 2, 64));
        const float de = ame / 127.0f, ide = ame > 0.0f ? (127.0f / ame) : 0.0f;
        ((uint2 *) (aq_eh + (size_t) t * 2 * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(ea, ide), (uint32_t) nc_q8_pack4(eb, ide));
        if ((tid & 3) == 0) as_eh[(size_t) t * 2 * nblk + (tid >> 2)] = de;
        float amh = fmaxf(fmaxf(fmaxf(fabsf(ha.x), fabsf(ha.y)), fmaxf(fabsf(ha.z), fabsf(ha.w))),
                          fmaxf(fmaxf(fabsf(hb.x), fabsf(hb.y)), fmaxf(fabsf(hb.z), fabsf(hb.w))));
        amh = fmaxf(amh, __shfl_xor(amh, 1, 64)); amh = fmaxf(amh, __shfl_xor(amh, 2, 64));
        const float dh = amh / 127.0f, idh = amh > 0.0f ? (127.0f / amh) : 0.0f;
        ((uint2 *) (aq_eh + (size_t) t * 2 * D + D))[tid] = make_uint2((uint32_t) nc_q8_pack4(ha, idh), (uint32_t) nc_q8_pack4(hb, idh));
        if ((tid & 3) == 0) as_eh[(size_t) t * 2 * nblk + nblk + (tid >> 2)] = dh;
    }
}

// A2. Dual RMSNorm(x, nw0) -> aq0/as0 AND RMSNorm(x, nw1) -> aq1/as1 in 1 register pass!
//     Grid: <<<B, 384>>>
__global__ __launch_bounds__(384, 2) void k_nc_mtp_norm2_q8(
        const float * __restrict__ x,
        const float * __restrict__ nw0, int8_t * __restrict__ aq0, float * __restrict__ as0,
        const float * __restrict__ nw1, int8_t * __restrict__ aq1, float * __restrict__ as1,
        int D, float rms_eps) {
    __shared__ float sm[6];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n8 = D >> 3, nblk = D >> 5;
    const float4 * x4 = (const float4 *) (x + (size_t) t * D);
    float4 xa = make_float4(0,0,0,0), xb = make_float4(0,0,0,0);
    float ss = 0.0f;
    if (tid < n8) {
        xa = x4[tid * 2 + 0]; xb = x4[tid * 2 + 1];
        ss = xa.x*xa.x + xa.y*xa.y + xa.z*xa.z + xa.w*xa.w + xb.x*xb.x + xb.y*xb.y + xb.z*xb.z + xb.w*xb.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5]) / (float) D + rms_eps);
    if (tid < n8) {
        const float4 * w0p = (const float4 *) nw0;
        const float4 wa0 = w0p[tid * 2 + 0], wa1 = w0p[tid * 2 + 1];
        float4 v0a = make_float4(xa.x*inv*wa0.x, xa.y*inv*wa0.y, xa.z*inv*wa0.z, xa.w*inv*wa0.w);
        float4 v0b = make_float4(xb.x*inv*wa1.x, xb.y*inv*wa1.y, xb.z*inv*wa1.z, xb.w*inv*wa1.w);
        float am0 = fmaxf(fmaxf(fmaxf(fabsf(v0a.x), fabsf(v0a.y)), fmaxf(fabsf(v0a.z), fabsf(v0a.w))),
                          fmaxf(fmaxf(fabsf(v0b.x), fabsf(v0b.y)), fmaxf(fabsf(v0b.z), fabsf(v0b.w))));
        am0 = fmaxf(am0, __shfl_xor(am0, 1, 64)); am0 = fmaxf(am0, __shfl_xor(am0, 2, 64));
        const float d0 = am0 / 127.0f, id0 = am0 > 0.0f ? (127.0f / am0) : 0.0f;
        ((uint2 *) (aq0 + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(v0a, id0), (uint32_t) nc_q8_pack4(v0b, id0));
        if ((tid & 3) == 0) as0[(size_t) t * nblk + (tid >> 2)] = d0;
        if (nw1 && aq1) {
            const float4 * w1p = (const float4 *) nw1;
            const float4 wb0 = w1p[tid * 2 + 0], wb1 = w1p[tid * 2 + 1];
            float4 v1a = make_float4(xa.x*inv*wb0.x, xa.y*inv*wb0.y, xa.z*inv*wb0.z, xa.w*inv*wb0.w);
            float4 v1b = make_float4(xb.x*inv*wb1.x, xb.y*inv*wb1.y, xb.z*inv*wb1.z, xb.w*inv*wb1.w);
            float am1 = fmaxf(fmaxf(fmaxf(fabsf(v1a.x), fabsf(v1a.y)), fmaxf(fabsf(v1a.z), fabsf(v1a.w))),
                              fmaxf(fmaxf(fabsf(v1b.x), fabsf(v1b.y)), fmaxf(fabsf(v1b.z), fabsf(v1b.w))));
            am1 = fmaxf(am1, __shfl_xor(am1, 1, 64)); am1 = fmaxf(am1, __shfl_xor(am1, 2, 64));
            const float d1 = am1 / 127.0f, id1 = am1 > 0.0f ? (127.0f / am1) : 0.0f;
            ((uint2 *) (aq1 + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(v1a, id1), (uint32_t) nc_q8_pack4(v1b, id1));
            if ((tid & 3) == 0) as1[(size_t) t * nblk + (tid >> 2)] = d1;
        }
    }
}

// A3. Fused 2-hop BF16 P2P All-Reduce(upd) + residual add (x_out = x + upd) + RMSNorm(x_out, norm_w) -> aq_out/as_out!
//     When WRITE_NORMED=true (EAGLE-3), writes RMSNorm(x+upd, norm_w) to x_out instead of unnormalized x+upd.
//     Grid: <<<B, 384>>>
template <bool WRITE_NORMED = false>
__global__ __launch_bounds__(384, 2) void k_nc_mtp_p2p_ar_add_norm_q8(
        const float * __restrict__ upd,
        const float * __restrict__ x_in,
        float * __restrict__ x_out,
        const float * __restrict__ norm_w,
        int8_t * __restrict__ aq_out,
        float * __restrict__ as_out,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int D, const uint32_t * __restrict__ base_d, uint32_t seq_off, float rms_eps) {
    __shared__ float sm[6];
    const int t = blockIdx.x;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
    const int foff = t * 8;
    const int n8 = D >> 3, nblk = D >> 5;
    const int o = t * n8 + tid;
    const float4 * b4 = (const float4 *) upd;
    const uint4 * mi0 = (const uint4 *) my_in0;
    const uint4 * mi1 = (const uint4 *) my_in1;
    uint4 * p1 = (uint4 *) p1_in0;
    uint4 * p2 = (uint4 *) p2_in1;

    float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
    if (tid < n8) { a0 = b4[o*2+0]; a1 = b4[o*2+1]; p1[o] = nc_pack8_bf16(a0, a1); }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    if (tid < n8) { nc_add8_bf16(a0, a1, mi0[o]); p2[o] = nc_pack8_bf16(a0, a1); }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p2_f1 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    const float4 * xi4 = (const float4 *) (x_in + (size_t) t * D);
    float4 * xo4 = (float4 *) (x_out + (size_t) t * D);
    float4 xa = make_float4(0,0,0,0), xb = make_float4(0,0,0,0);
    float ss = 0.0f;
    if (tid < n8) {
        nc_add8_bf16(a0, a1, mi1[o]);
        const float4 o0 = xi4[tid * 2 + 0], o1 = xi4[tid * 2 + 1];
        xa = make_float4(o0.x + a0.x, o0.y + a0.y, o0.z + a0.z, o0.w + a0.w);
        xb = make_float4(o1.x + a1.x, o1.y + a1.y, o1.z + a1.z, o1.w + a1.w);
        if constexpr (!WRITE_NORMED) { xo4[tid * 2 + 0] = xa; xo4[tid * 2 + 1] = xb; }
        ss = xa.x*xa.x + xa.y*xa.y + xa.z*xa.z + xa.w*xa.w + xb.x*xb.x + xb.y*xb.y + xb.z*xb.z + xb.w*xb.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5]) / (float) D + rms_eps);
    if (tid < n8) {
        const float4 * nw4 = (const float4 *) norm_w;
        const float4 w0 = nw4[tid * 2 + 0], w1 = nw4[tid * 2 + 1];
        xa = make_float4(xa.x*inv*w0.x, xa.y*inv*w0.y, xa.z*inv*w0.z, xa.w*inv*w0.w);
        xb = make_float4(xb.x*inv*w1.x, xb.y*inv*w1.y, xb.z*inv*w1.z, xb.w*inv*w1.w);
        if constexpr (WRITE_NORMED) { xo4[tid * 2 + 0] = xa; xo4[tid * 2 + 1] = xb; }
        float am = fmaxf(fmaxf(fmaxf(fabsf(xa.x), fabsf(xa.y)), fmaxf(fabsf(xa.z), fabsf(xa.w))),
                         fmaxf(fmaxf(fabsf(xb.x), fabsf(xb.y)), fmaxf(fabsf(xb.z), fabsf(xb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
        ((uint2 *) (aq_out + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(xa, id), (uint32_t) nc_q8_pack4(xb, id));
        if ((tid & 3) == 0) as_out[(size_t) t * nblk + (tid >> 2)] = d;
    }
}

// A3b. Fused MTP/EAGLE-3 2-hop BF16 P2P All-Reduce(upd) + residual add + RMSNorm -> aq_cur/as_cur (bid==0)
//      || Pre-Shortcut Router + lat_dn Q8 GEMV (bid >= 1, RPB=6 across 384 threads)!
//      Hides 3.93 MB/card of rtr_qv + lat_dn_qv behind blk.40's mixer 2-hop PCIe P2P barrier on every draft step!
//      Grid: <<<1 + (n_exp + moe_latent + 5) / 6, 384>>>
__global__ __launch_bounds__(384, 2) void k_nc_mtp_ar_add_norm_rtr_lat_q8(
        const float * __restrict__ upd,
        const float * __restrict__ x_in,
        float * __restrict__ x_out,
        const float * __restrict__ norm_w,
        int8_t * __restrict__ aq_out,
        float * __restrict__ as_out,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int D, const uint32_t * __restrict__ base_d, uint32_t seq_off, float rms_eps,
        const int8_t * __restrict__ aq_sh, const float * __restrict__ as_sh,
        const int8_t * __restrict__ rtr_qv, const __half * __restrict__ rtr_qs,
        const int8_t * __restrict__ lat_dn_qv, const __half * __restrict__ lat_dn_qs,
        float * __restrict__ router_lg, float * __restrict__ latent,
        int n_exp, int moe_latent) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if (blockIdx.x == 0) {
        __shared__ float sm[6];
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int n8 = D >> 3;
        const float4 * b4 = (const float4 *) upd;
        const uint4 * mi0 = (const uint4 *) my_in0;
        const uint4 * mi1 = (const uint4 *) my_in1;
        uint4 * p1 = (uint4 *) p1_in0;
        uint4 * p2 = (uint4 *) p2_in1;
        float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
        if (tid < n8) { a0 = b4[tid*2+0]; a1 = b4[tid*2+1]; p1[tid] = nc_pack8_bf16(a0, a1); }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        if (tid < n8) { nc_add8_bf16(a0, a1, mi0[tid]); p2[tid] = nc_pack8_bf16(a0, a1); }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        const float4 * xi4 = (const float4 *) x_in;
        float4 * xo4 = (float4 *) x_out;
        float4 xa = make_float4(0,0,0,0), xb = make_float4(0,0,0,0);
        float ss = 0.0f;
        if (tid < n8) {
            nc_add8_bf16(a0, a1, mi1[tid]);
            const float4 o0 = xi4[tid * 2 + 0], o1 = xi4[tid * 2 + 1];
            xa = make_float4(o0.x + a0.x, o0.y + a0.y, o0.z + a0.z, o0.w + a0.w);
            xb = make_float4(o1.x + a1.x, o1.y + a1.y, o1.z + a1.z, o1.w + a1.w);
            xo4[tid * 2 + 0] = xa; xo4[tid * 2 + 1] = xb;
            ss = xa.x*xa.x + xa.y*xa.y + xa.z*xa.z + xa.w*xa.w + xb.x*xb.x + xb.y*xb.y + xb.z*xb.z + xb.w*xb.w;
        }
        ss = nc_wsum64(ss);
        if (lane == 0) sm[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5]) / (float) D + rms_eps);
        if (tid < n8) {
            const float4 * nw4 = (const float4 *) norm_w;
            const float4 w0 = nw4[tid * 2 + 0], w1 = nw4[tid * 2 + 1];
            xa = make_float4(xa.x*inv*w0.x, xa.y*inv*w0.y, xa.z*inv*w0.z, xa.w*inv*w0.w);
            xb = make_float4(xb.x*inv*w1.x, xb.y*inv*w1.y, xb.z*inv*w1.z, xb.w*inv*w1.w);
            float am = fmaxf(fmaxf(fmaxf(fabsf(xa.x), fabsf(xa.y)), fmaxf(fabsf(xa.z), fabsf(xa.w))),
                             fmaxf(fmaxf(fabsf(xb.x), fabsf(xb.y)), fmaxf(fabsf(xb.z), fabsf(xb.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            ((uint2 *) aq_out)[tid] = make_uint2((uint32_t) nc_q8_pack4(xa, id), (uint32_t) nc_q8_pack4(xb, id));
            if ((tid & 3) == 0) as_out[tid >> 2] = d;
        }
    } else {
        const int r = ((int) blockIdx.x - 1) * 6 + wave;
        if (r >= n_exp + moe_latent) return;
        const bool is_rtr = (r < n_exp);
        const int lr = is_rtr ? r : (r - n_exp);
        const int n16 = D >> 4, nblk = D >> 5;
        const int4 * a4 = (const int4 *) aq_sh;
        const int4 * w4 = qz_gp((const int4 *) ((is_rtr ? rtr_qv : lat_dn_qv) + (size_t) lr * D));
        const __half * qsr = qz_gp((is_rtr ? rtr_qs : lat_dn_qs) + (size_t) lr * nblk);
        float sum = 0.0f;
        #pragma unroll 3
        for (int i = lane; i < n16; i += 64) {
            const int b = i >> 1;
            sum = __builtin_fmaf((float) nc_dg_sdot4_16(a4[i], w4[i]), as_sh[b] * __half2float(qsr[b]), sum);
        }
        sum = nc_wsum64(sum);
        if (lane == 0) {
            if (is_rtr) router_lg[lr] = sum;
            else        latent[lr]    = sum;
        }
    }
}

// ============================================================================
// PART A2: 3-Tap Zero-Init Residual EAGLE-3 Kernels (Unit RMSNorm + h_cat)
// ============================================================================

// Pack src[m, D] FP32 -> dst[m, 2, D] FP16 slot (0 or 1) with unit-weight RMSNorm (eps = rms_eps).
// Grid: <<<m, 256>>>
__global__ __launch_bounds__(256) void k_nc_e3_pack_tap_f16(
        const float * __restrict__ src, __half * __restrict__ dst,
        int m, int D, int slot, float eps) {
    __shared__ float sm[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float4 * s4 = (const float4 *) (src + (size_t) row * D);
    const int D4 = D >> 2;
    float ss = 0.0f;
    for (int d = tid; d < D4; d += 256) {
        const float4 v = s4[d];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float) D + eps);
    uint2 * d2 = (uint2 *) (dst + (size_t) (row * 2 + slot) * D);
    for (int d = tid; d < D4; d += 256) {
        const float4 v = s4[d];
        const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
        const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
        d2[d] = make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                           *reinterpret_cast<const uint32_t *>(&h1));
    }
}

// Build FP16 h_cat[m, 3*D] = concat(taps[row,0], taps[row,1], unit_rmsnorm(h2[row], eps)) for prefill_mtp_kv.
// Grid: <<<m, 256>>>
__global__ __launch_bounds__(256) void k_nc_e3_build_hcat_f16(
        const __half * __restrict__ taps, const float * __restrict__ h2,
        __half * __restrict__ hcat, int m, int D, float eps) {
    __shared__ float sm[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int D4 = D >> 2;
    const uint2 * t0 = (const uint2 *) (taps + (size_t) (row * 2 + 0) * D);
    const uint2 * t1 = (const uint2 *) (taps + (size_t) (row * 2 + 1) * D);
    const float4 * s2 = (const float4 *) (h2 + (size_t) row * D);
    uint2 * dst0 = (uint2 *) (hcat + (size_t) (row * 3 + 0) * D);
    uint2 * dst1 = (uint2 *) (hcat + (size_t) (row * 3 + 1) * D);
    uint2 * dst2 = (uint2 *) (hcat + (size_t) (row * 3 + 2) * D);
    float ss = 0.0f;
    for (int d = tid; d < D4; d += 256) {
        dst0[d] = t0[d];
        dst1[d] = t1[d];
        const float4 v = s2[d];
        ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float) D + eps);
    for (int d = tid; d < D4; d += 256) {
        const float4 v = s2[d];
        const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
        const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
        dst2[d] = make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                             *reinterpret_cast<const uint32_t *>(&h1));
    }
}

// Build Q8_0 h_cat[T, 3*D] = concat(taps[t,0], taps[t,1], unit_rmsnorm(h2[t], eps)) -> (aq, as) for verify!
// Grid: <<<T, 384>>> (each thread handles 8 elements per tap; 4 threads = 1 exact Q8 block!)
__global__ __launch_bounds__(384, 2) void k_nc_e3_build_hcat_q8(
        const __half * __restrict__ taps, const float * __restrict__ h2,
        int8_t * __restrict__ aq, float * __restrict__ as,
        int T, int D, float eps) {
    __shared__ float sm[6];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n8 = D >> 3;
    const int nblk = D >> 5;
    float4 h2a = make_float4(0,0,0,0), h2b = make_float4(0,0,0,0);
    float ss = 0.0f;
    if (tid < n8) {
        const float4 * s2 = (const float4 *) (h2 + (size_t) t * D);
        h2a = s2[tid * 2 + 0]; h2b = s2[tid * 2 + 1];
        ss = h2a.x*h2a.x + h2a.y*h2a.y + h2a.z*h2a.z + h2a.w*h2a.w +
             h2b.x*h2b.x + h2b.y*h2b.y + h2b.z*h2b.z + h2b.w*h2b.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5]) / (float) D + eps);
    if (tid < n8) {
        auto quant_store = [&](float4 va, float4 vb, int slot) {
            float am = fmaxf(fmaxf(fmaxf(fabsf(va.x), fabsf(va.y)), fmaxf(fabsf(va.z), fabsf(va.w))),
                             fmaxf(fmaxf(fabsf(vb.x), fabsf(vb.y)), fmaxf(fabsf(vb.z), fabsf(vb.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            ((uint2 *) (aq + (size_t) (t * 3 + slot) * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(va, id), (uint32_t) nc_q8_pack4(vb, id));
            if ((tid & 3) == 0) as[(size_t) (t * 3 + slot) * nblk + (tid >> 2)] = d;
        };
        auto load_h8 = [&](int slot, float4 & va, float4 & vb) {
            const uint4 u = ((const uint4 *) (taps + (size_t) (t * 2 + slot) * D))[tid];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
            va = make_float4(f0.x, f0.y, f1.x, f1.y);
            vb = make_float4(f2.x, f2.y, f3.x, f3.y);
        };
        float4 va, vb;
        load_h8(0, va, vb); quant_store(va, vb, 0);
        load_h8(1, va, vb); quant_store(va, vb, 1);
        h2a = make_float4(h2a.x*inv, h2a.y*inv, h2a.z*inv, h2a.w*inv);
        h2b = make_float4(h2b.x*inv, h2b.y*inv, h2b.z*inv, h2b.w*inv);
        quant_store(h2a, h2b, 2);
    }
}

// Batched single-norm Q8 quant for mtp_commit (attn_norm only, skips unused ffn_pre_exp_norm!)
// Grid: <<<k_last, 384>>>
__global__ __launch_bounds__(384, 2) void k_nc_mtp_norm1_q8_batch(
        const float * __restrict__ x, const float * __restrict__ nw,
        int8_t * __restrict__ aq, float * __restrict__ as, int D, float rms_eps) {
    __shared__ float sm[6];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n8 = D >> 3, nblk = D >> 5;
    const float4 * x4 = (const float4 *) (x + (size_t) t * D);
    float4 xa = make_float4(0,0,0,0), xb = make_float4(0,0,0,0);
    float ss = 0.0f;
    if (tid < n8) {
        xa = x4[tid * 2 + 0]; xb = x4[tid * 2 + 1];
        ss = xa.x*xa.x + xa.y*xa.y + xa.z*xa.z + xa.w*xa.w + xb.x*xb.x + xb.y*xb.y + xb.z*xb.z + xb.w*xb.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5]) / (float) D + rms_eps);
    if (tid < n8) {
        const float4 * nw4 = (const float4 *) nw;
        const float4 w0 = nw4[tid * 2 + 0], w1 = nw4[tid * 2 + 1];
        xa = make_float4(xa.x*inv*w0.x, xa.y*inv*w0.y, xa.z*inv*w0.z, xa.w*inv*w0.w);
        xb = make_float4(xb.x*inv*w1.x, xb.y*inv*w1.y, xb.z*inv*w1.z, xb.w*inv*w1.w);
        float am = fmaxf(fmaxf(fmaxf(fabsf(xa.x), fabsf(xa.y)), fmaxf(fabsf(xa.z), fabsf(xa.w))),
                         fmaxf(fmaxf(fabsf(xb.x), fabsf(xb.y)), fmaxf(fabsf(xb.z), fabsf(xb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
        ((uint2 *) (aq + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(xa, id), (uint32_t) nc_q8_pack4(xb, id));
        if ((tid & 3) == 0) as[(size_t) t * nblk + (tid >> 2)] = d;
    }
}

// ============================================================================
// PART B: Batched T-Token Verify Kernels (100% Weight Reuse across T=2..4!)
// ============================================================================

// B0. Init T tokens' embeddings + layer 0 HC read + RMSNorm + Q8 quant into aq_cur[T][D] (and aq_sh[T][D] if hc_moe)
//     Grid: <<<T, 384>>>
template <int T>
__global__ __launch_bounds__(384, 2) void k_nc_ver_embd_hc0_q8(
        const uint16_t * __restrict__ tok_embd,
        const int32_t * __restrict__ toks_d,
        float * __restrict__ streams,
        const float * __restrict__ hc_w0, const float * __restrict__ nw0,
        int8_t * __restrict__ aq0, float * __restrict__ as0,
        int D, float rms_eps) {
    __shared__ float sm[6];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n8 = D >> 3;
    const int tok = toks_d[t];
    const uint16_t * src = tok_embd + (size_t) tok * D;
    float4 * s0 = (float4 *) (streams + (size_t) (t * 3 + 0) * D);
    float4 * s1 = (float4 *) (streams + (size_t) (t * 3 + 1) * D);
    float4 * s2 = (float4 *) (streams + (size_t) (t * 3 + 2) * D);
    const float wsum = hc_w0[0] + hc_w0[1] + hc_w0[2];
    float4 va = make_float4(0,0,0,0), vb = make_float4(0,0,0,0);
    float ss = 0.0f;
    if (tid < n8) {
        const int b = tid * 8;
        float4 ea = make_float4(nc_bf16_to_f32(src[b+0]), nc_bf16_to_f32(src[b+1]), nc_bf16_to_f32(src[b+2]), nc_bf16_to_f32(src[b+3]));
        float4 eb = make_float4(nc_bf16_to_f32(src[b+4]), nc_bf16_to_f32(src[b+5]), nc_bf16_to_f32(src[b+6]), nc_bf16_to_f32(src[b+7]));
        s0[tid*2+0] = ea; s1[tid*2+0] = ea; s2[tid*2+0] = ea;
        s0[tid*2+1] = eb; s1[tid*2+1] = eb; s2[tid*2+1] = eb;
        va = make_float4(ea.x*wsum, ea.y*wsum, ea.z*wsum, ea.w*wsum);
        vb = make_float4(eb.x*wsum, eb.y*wsum, eb.z*wsum, eb.w*wsum);
        ss = va.x*va.x + va.y*va.y + va.z*va.z + va.w*va.w + vb.x*vb.x + vb.y*vb.y + vb.z*vb.z + vb.w*vb.w;
    }
    ss = nc_wsum64(ss);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5]) / (float) D + rms_eps);
    if (tid < n8) {
        const float4 * nw = (const float4 *) nw0;
        const float4 wa = nw[tid*2+0], wb = nw[tid*2+1];
        va = make_float4(va.x*inv*wa.x, va.y*inv*wa.y, va.z*inv*wa.z, va.w*inv*wa.w);
        vb = make_float4(vb.x*inv*wb.x, vb.y*inv*wb.y, vb.z*inv*wb.z, vb.w*inv*wb.w);
        float am = fmaxf(fmaxf(fmaxf(fabsf(va.x), fabsf(va.y)), fmaxf(fabsf(va.z), fabsf(va.w))),
                         fmaxf(fmaxf(fabsf(vb.x), fabsf(vb.y)), fmaxf(fabsf(vb.z), fabsf(vb.w))));
        am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
        const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
        ((uint2 *) (aq0 + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(va, id), (uint32_t) nc_q8_pack4(vb, id));
        if ((tid & 3) == 0) as0[(size_t) t * (D >> 5) + (tid >> 2)] = d;
    }
}

// B1. Batched parallel 2-hop BF16 P2P All-Reduce for T tokens + HC write + 1-pass register RMSNorm + Q8 quant!
//     Each token t = blockIdx.x runs on its own CU with independent flag slot (t * 8) & buffer slice (t * D)!
//     (Optional mtp_h_out[T][D] saves unnormalized hc_head_read output at layer 39 for blk.40;
//      optional e3_aq_out/e3_as_out quantizes EAGLE-3 unit-RMSNorm tap slot 0/1/2 directly in registers!)
//     Grid: <<<T, 384>>>
template <int T>
__global__ __launch_bounds__(384, 2) void k_nc_ver_p2p_ar_hc_write(
        const float * __restrict__ upd,
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_w,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int D, const uint32_t * __restrict__ base_d, uint32_t seq_off,
        const float * __restrict__ next_hc_w0, const float * __restrict__ next_norm_w0,
        const float * __restrict__ next_hc_w1, const float * __restrict__ next_norm_w1,
        float rms_eps,
        int8_t * __restrict__ aq0, float * __restrict__ as0,
        int8_t * __restrict__ aq1, float * __restrict__ as1,
        float * __restrict__ mtp_h_out = nullptr,
        float * __restrict__ next_out0 = nullptr,
        float * __restrict__ next_out1 = nullptr,
        int8_t * __restrict__ e3_aq_out = nullptr,
        float * __restrict__ e3_as_out = nullptr,
        int e3_slot = -1) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
    const int foff = t * 8;
    const int n8 = D >> 3;
    const int o = t * n8 + tid;
    const float4 * b4 = (const float4 *) upd;
    const uint4 * mi0 = (const uint4 *) my_in0;
    const uint4 * mi1 = (const uint4 *) my_in1;
    uint4 * p1 = (uint4 *) p1_in0;
    uint4 * p2 = (uint4 *) p2_in1;

    float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
    if (tid < n8) {
        a0 = b4[o * 2 + 0]; a1 = b4[o * 2 + 1];
        p1[o] = nc_pack8_bf16(a0, a1);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p1_f0 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    if (tid < n8) {
        nc_add8_bf16(a0, a1, mi0[o]);
        p2[o] = nc_pack8_bf16(a0, a1);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(p2_f1 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();

    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2];
    const float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5];
    const float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8];
    const float fw0 = next_hc_w0 ? next_hc_w0[0] : 0.0f;
    const float fw1 = next_hc_w0 ? next_hc_w0[1] : 0.0f;
    const float fw2 = next_hc_w0 ? next_hc_w0[2] : 0.0f;
    const float gw0 = next_hc_w1 ? next_hc_w1[0] : 0.0f;
    const float gw1 = next_hc_w1 ? next_hc_w1[1] : 0.0f;
    const float gw2 = next_hc_w1 ? next_hc_w1[2] : 0.0f;
    const float4 * nw0 = (const float4 *) next_norm_w0;
    const float4 * nw1 = (const float4 *) next_norm_w1;
    __shared__ float sm0[6], sm1[6];

    float4 * s0 = (float4 *) (streams + (size_t) (t * 3 + 0) * D);
    float4 * s1 = (float4 *) (streams + (size_t) (t * 3 + 1) * D);
    float4 * s2 = (float4 *) (streams + (size_t) (t * 3 + 2) * D);
    float4 v0a = make_float4(0,0,0,0), v0b = make_float4(0,0,0,0);
    float4 v1a = make_float4(0,0,0,0), v1b = make_float4(0,0,0,0);
    float ss0 = 0.0f, ss1 = 0.0f;
    if (tid < n8) {
        nc_add8_bf16(a0, a1, mi1[o]);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int d4 = tid * 2 + j;
            const float4 uv = (j == 0) ? a0 : a1;
            const float4 x0 = s0[d4], x1 = s1[d4], x2 = s2[d4];
            const float4 y0 = make_float4(m00*x0.x + m01*x1.x + m02*x2.x + w0*uv.x, m00*x0.y + m01*x1.y + m02*x2.y + w0*uv.y,
                                          m00*x0.z + m01*x1.z + m02*x2.z + w0*uv.z, m00*x0.w + m01*x1.w + m02*x2.w + w0*uv.w);
            const float4 y1 = make_float4(m10*x0.x + m11*x1.x + m12*x2.x + w1*uv.x, m10*x0.y + m11*x1.y + m12*x2.y + w1*uv.y,
                                          m10*x0.z + m11*x1.z + m12*x2.z + w1*uv.z, m10*x0.w + m11*x1.w + m12*x2.w + w1*uv.w);
            const float4 y2 = make_float4(m20*x0.x + m21*x1.x + m22*x2.x + w2*uv.x, m20*x0.y + m21*x1.y + m22*x2.y + w2*uv.y,
                                          m20*x0.z + m21*x1.z + m22*x2.z + w2*uv.z, m20*x0.w + m21*x1.w + m22*x2.w + w2*uv.w);
            s0[d4] = y0; s1[d4] = y1; s2[d4] = y2;
            if (next_hc_w0) {
                const float4 v0 = make_float4(fw0*y0.x + fw1*y1.x + fw2*y2.x, fw0*y0.y + fw1*y1.y + fw2*y2.y,
                                              fw0*y0.z + fw1*y1.z + fw2*y2.z, fw0*y0.w + fw1*y1.w + fw2*y2.w);
                if (j == 0) v0a = v0; else v0b = v0;
                ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
            }
            if (next_hc_w1) {
                const float4 v1 = make_float4(gw0*y0.x + gw1*y1.x + gw2*y2.x, gw0*y0.y + gw1*y1.y + gw2*y2.y,
                                              gw0*y0.z + gw1*y1.z + gw2*y2.z, gw0*y0.w + gw1*y1.w + gw2*y2.w);
                if (j == 0) v1a = v1; else v1b = v1;
                ss1 += v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
            }
        }
        if (mtp_h_out) {
            float4 * mh = (float4 *) (mtp_h_out + (size_t) t * D);
            mh[tid * 2 + 0] = v0a; mh[tid * 2 + 1] = v0b;
        }
    }
    if (next_hc_w0) {
        ss0 = nc_wsum64(ss0);
        if (next_hc_w1) ss1 = nc_wsum64(ss1);
        if (lane == 0) { sm0[wave] = ss0; sm1[wave] = ss1; }
        __syncthreads();
        const float inv0 = rsqrtf((sm0[0] + sm0[1] + sm0[2] + sm0[3] + sm0[4] + sm0[5]) / (float) D + rms_eps);
        const float inv1 = next_hc_w1 ? rsqrtf((sm1[0] + sm1[1] + sm1[2] + sm1[3] + sm1[4] + sm1[5]) / (float) D + rms_eps) : 0.0f;
        if (tid < n8) {
            const float4 wa0 = nw0[tid * 2 + 0], wa1 = nw0[tid * 2 + 1];
            v0a = make_float4(v0a.x*inv0*wa0.x, v0a.y*inv0*wa0.y, v0a.z*inv0*wa0.z, v0a.w*inv0*wa0.w);
            v0b = make_float4(v0b.x*inv0*wa1.x, v0b.y*inv0*wa1.y, v0b.z*inv0*wa1.z, v0b.w*inv0*wa1.w);
            if (next_out0) {
                float4 * o0 = (float4 *) (next_out0 + (size_t) t * D);
                o0[tid * 2 + 0] = v0a; o0[tid * 2 + 1] = v0b;
            }
            float am = fmaxf(fmaxf(fmaxf(fabsf(v0a.x), fabsf(v0a.y)), fmaxf(fabsf(v0a.z), fabsf(v0a.w))),
                             fmaxf(fmaxf(fabsf(v0b.x), fabsf(v0b.y)), fmaxf(fabsf(v0b.z), fabsf(v0b.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            ((uint2 *) (aq0 + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(v0a, id), (uint32_t) nc_q8_pack4(v0b, id));
            if ((tid & 3) == 0) as0[(size_t) t * (D >> 5) + (tid >> 2)] = d;
            if (next_hc_w1) {
                const float4 wb0 = nw1[tid * 2 + 0], wb1 = nw1[tid * 2 + 1];
                v1a = make_float4(v1a.x*inv1*wb0.x, v1a.y*inv1*wb0.y, v1a.z*inv1*wb0.z, v1a.w*inv1*wb0.w);
                v1b = make_float4(v1b.x*inv1*wb1.x, v1b.y*inv1*wb1.y, v1b.z*inv1*wb1.z, v1b.w*inv1*wb1.w);
                if (next_out1) {
                    float4 * o1 = (float4 *) (next_out1 + (size_t) t * D);
                    o1[tid * 2 + 0] = v1a; o1[tid * 2 + 1] = v1b;
                }
                if (aq1) {
                    float am1 = fmaxf(fmaxf(fmaxf(fabsf(v1a.x), fabsf(v1a.y)), fmaxf(fabsf(v1a.z), fabsf(v1a.w))),
                                      fmaxf(fmaxf(fabsf(v1b.x), fabsf(v1b.y)), fmaxf(fabsf(v1b.z), fabsf(v1b.w))));
                    am1 = fmaxf(am1, __shfl_xor(am1, 1, 64)); am1 = fmaxf(am1, __shfl_xor(am1, 2, 64));
                    const float d1 = am1 / 127.0f, id1 = am1 > 0.0f ? (127.0f / am1) : 0.0f;
                    ((uint2 *) (aq1 + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(v1a, id1), (uint32_t) nc_q8_pack4(v1b, id1));
                    if ((tid & 3) == 0) as1[(size_t) t * (D >> 5) + (tid >> 2)] = d1;
                }
            }
        }
        if (e3_aq_out && e3_slot >= 0) {
            __syncthreads();
            float sse = 0.0f;
            if (tid < n8) {
                sse = v0a.x*v0a.x + v0a.y*v0a.y + v0a.z*v0a.z + v0a.w*v0a.w +
                      v0b.x*v0b.x + v0b.y*v0b.y + v0b.z*v0b.z + v0b.w*v0b.w;
            }
            sse = nc_wsum64(sse);
            if (lane == 0) sm0[wave] = sse;
            __syncthreads();
            const float inve = rsqrtf((sm0[0] + sm0[1] + sm0[2] + sm0[3] + sm0[4] + sm0[5]) / (float) D + rms_eps);
            if (tid < n8) {
                float4 ea = make_float4(v0a.x * inve, v0a.y * inve, v0a.z * inve, v0a.w * inve);
                float4 eb = make_float4(v0b.x * inve, v0b.y * inve, v0b.z * inve, v0b.w * inve);
                if (e3_slot < 2) {
                    // Preserve exact FP16 tap rounding of k_nc_e3_pack_tap_f16 -> k_nc_e3_build_hcat_q8!
                    ea = make_float4(__half2float(__float2half_rn(ea.x)), __half2float(__float2half_rn(ea.y)),
                                     __half2float(__float2half_rn(ea.z)), __half2float(__float2half_rn(ea.w)));
                    eb = make_float4(__half2float(__float2half_rn(eb.x)), __half2float(__float2half_rn(eb.y)),
                                     __half2float(__float2half_rn(eb.z)), __half2float(__float2half_rn(eb.w)));
                }
                float ame = fmaxf(fmaxf(fmaxf(fabsf(ea.x), fabsf(ea.y)), fmaxf(fabsf(ea.z), fabsf(ea.w))),
                                  fmaxf(fmaxf(fabsf(eb.x), fabsf(eb.y)), fmaxf(fabsf(eb.z), fabsf(eb.w))));
                ame = fmaxf(ame, __shfl_xor(ame, 1, 64));
                ame = fmaxf(ame, __shfl_xor(ame, 2, 64));
                const float de = ame / 127.0f, ide = ame > 0.0f ? (127.0f / ame) : 0.0f;
                ((uint2 *) (e3_aq_out + (size_t) (t * 3 + e3_slot) * D))[tid] =
                    make_uint2((uint32_t) nc_q8_pack4(ea, ide), (uint32_t) nc_q8_pack4(eb, ide));
                if ((tid & 3) == 0) e3_as_out[(size_t) (t * 3 + e3_slot) * (D >> 5) + (tid >> 2)] = de;
            }
        }
    }
}

// B2. Batched T-row Q8_0 GDP input projection (LDS-cached activations + reads w_qkvgab ONCE for all T tokens!)
//     Grid: <<<(n_raw + 3) / 4, 256>>>
template <int T>
__global__ __launch_bounds__(256, T <= 4 ? 4 : 3) void k_nc_ver_gdp_in_q8_rpb4(
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs, int D,
        float * __restrict__ q_buf, int nq, float * __restrict__ k_buf, int nk,
        float * __restrict__ v_buf, int nv, float * __restrict__ g_buf, int ng,
        float * __restrict__ ssm_g, int n_alpha, float * __restrict__ ssm_b, int n_beta) {
    __shared__ int4 s_aq[T <= 4 ? T : 1][T <= 4 ? 192 : 1];
    __shared__ float s_as[T <= 4 ? T : 1][T <= 4 ? 96 : 1];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int n16 = D >> 4, nblk = D >> 5;
    if constexpr (T <= 4) {
        for (int idx = tid; idx < T * n16; idx += 256) {
            const int t = idx / n16, i = idx - t * n16;
            s_aq[t][i] = ((const int4 *) (aq_cur + (size_t) t * D))[i];
        }
        for (int idx = tid; idx < T * nblk; idx += 256) {
            const int t = idx / nblk, b = idx - t * nblk;
            s_as[t][b] = as_cur[(size_t) t * nblk + b];
        }
        __syncthreads();
    }
    const int n_raw = nq + nk + nv + ng + n_alpha + n_beta;
    const int r = blockIdx.x * 4 + wave;
    if (r >= n_raw) return;
    const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) r * D));
    const __half * qsr = qz_gp(qs + (size_t) r * nblk);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        const int4 wv = w4[i];
        const float ws = __half2float(qsr[b]);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (T <= 4) {
                sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(s_aq[t][i], wv), s_as[t][b] * ws, sum[t]);
            } else {
                const int4 av = ((const int4 *) (aq_cur + (size_t) t * D))[i];
                sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as_cur[(size_t) t * nblk + b] * ws, sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = nc_wsum64(sum[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            int o = r;
            if (o < nq) { q_buf[(size_t) t * nq + o] = sum[t]; continue; } o -= nq;
            if (o < nk) { k_buf[(size_t) t * nk + o] = sum[t]; continue; } o -= nk;
            if (o < nv) { v_buf[(size_t) t * nv + o] = sum[t]; continue; } o -= nv;
            if (o < ng) { g_buf[(size_t) t * ng + o] = sum[t]; continue; } o -= ng;
            if (o < n_alpha) { ssm_g[(size_t) t * n_alpha + o] = sum[t]; continue; } o -= n_alpha;
            if (o < n_beta)  { ssm_b[(size_t) t * n_beta  + o] = sum[t]; continue; }
        }
    }
}

// B3. Unified GDP conv1d + L2-norm + r=3 state scan + RMSNorm*silu(g)*ssm_norm + Q8 quant
//     BATCH_PTRS=false: T sequential tokens on shared conv_hist/ssm_st (T=1 decode or T=2..6 verify w/ snapshots)
//     BATCH_PTRS=true : B independent streams via recr_ptrs[blockIdx.y] (T=1..3, Grid <<<dim3(h_ssm_loc, B), 512>>>)
template <int T, bool BATCH_PTRS = false>
__global__ __launch_bounds__(512, 2) void k_nc_ver_gdp_conv_scan6(
        const float * __restrict__ q_buf, const float * __restrict__ k_buf,
        const float * __restrict__ v_buf, const float * __restrict__ g_buf,
        const float * __restrict__ ssm_conv1d, float * __restrict__ conv_hist_in,
        const float * __restrict__ ssm_dt_b, const float * __restrict__ ssm_a,
        const float * __restrict__ ssm_norm,
        const float * __restrict__ ssm_g_in, const float * __restrict__ ssm_b_in,
        float * __restrict__ ssm_st_in,
        float * __restrict__ snap_ch, // [(B * (T-1)) * 3 * conv_c]
        float * __restrict__ snap_st, // [(B * (T-1)) * h_loc * 128 * 64]
        int8_t * __restrict__ aq_att, float * __restrict__ as_att,
        int h_loc, float ssm_decay_min, float rms_eps,
        float * const * __restrict__ recr_ptrs = nullptr,
        size_t recr_off = 0, size_t st_elems = 0) {
    __shared__ float sq[128], sk[3][128], sv[3][64], s_red[2][8][64];
    __shared__ float s_dec, s_beta[3];
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int d_q = h_loc * 128, d_k = 3 * h_loc * 128, d_v = 3 * h_loc * 64;
    const int conv_c = d_q + d_k + d_v;
    const int ng = h_loc * 64;
    const int s = BATCH_PTRS ? (int) blockIdx.y : 0;

    float * S;
    float * conv_hist;
    if constexpr (BATCH_PTRS) {
        float * slab = recr_ptrs[s] + recr_off;
        S = slab + (size_t) h * 128 * 64;
        conv_hist = slab + st_elems;
    } else {
        S = ssm_st_in + (size_t) h * 128 * 64;
        conv_hist = conv_hist_in;
    }
    const int r_base = wave * 16;
    float sr[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) sr[j] = S[(r_base + j) * 64 + lane];

    for (int ti = 0; ti < T; ++ti) {
        const int t = BATCH_PTRS ? (s * T + ti) : ti;
        const int snap_slot = s * (T - 1) + ti;
        auto conv_ch = [&](int ch, float x) -> float {
            const float w0 = ssm_conv1d[ch * 4 + 0], w1 = ssm_conv1d[ch * 4 + 1];
            const float w2 = ssm_conv1d[ch * 4 + 2], w3 = ssm_conv1d[ch * 4 + 3];
            const float h0 = conv_hist[0 * conv_c + ch];
            const float h1 = conv_hist[1 * conv_c + ch];
            const float h2 = conv_hist[2 * conv_c + ch];
            conv_hist[0 * conv_c + ch] = h1;
            conv_hist[1 * conv_c + ch] = h2;
            conv_hist[2 * conv_c + ch] = x;
            if constexpr (T > 1) {
                if (ti + 1 < T && snap_ch) {
                    float * sc = snap_ch + (size_t) snap_slot * 3 * conv_c;
                    sc[0 * conv_c + ch] = h1; sc[1 * conv_c + ch] = h2; sc[2 * conv_c + ch] = x;
                }
            }
            return nc_silu(h0 * w0 + h1 * w1 + h2 * w2 + x * w3);
        };
        if (tid < 128) {
            const int ch = h * 128 + tid;
            sq[tid] = conv_ch(ch, q_buf[(size_t) t * d_q + ch]);
        }
        if (tid < 384) {
            const int u = tid >> 7, i = tid & 127;
            const int off = (u * h_loc + h) * 128 + i;
            sk[u][i] = conv_ch(d_q + off, k_buf[(size_t) t * d_k + off]);
        }
        if (tid < 192) {
            const int u = tid >> 6, i = tid & 63;
            const int off = (u * h_loc + h) * 64 + i;
            sv[u][i] = conv_ch(d_q + d_k + off, v_buf[(size_t) t * d_v + off]);
        }
        if (tid == 0) {
            float g = nc_softplus(ssm_g_in[t * h_loc + h] + ssm_dt_b[h]) * ssm_a[h];
            if (ssm_decay_min < 0.0f) g = fmaxf(ssm_decay_min, fminf(0.0f, g));
            s_dec = __expf(g);
        } else if (tid <= 3) {
            const int u = tid - 1;
            s_beta[u] = nc_sigmoid(ssm_b_in[t * 3 * h_loc + u * h_loc + h]);
        }
        __syncthreads();
        if (wave == 0) {
            const float q0 = sq[lane], q1 = sq[lane + 64];
            const float qn = rsqrtf(nc_wsum64(q0 * q0 + q1 * q1) + 1e-6f) * rsqrtf(128.0f);
            sq[lane] = q0 * qn; sq[lane + 64] = q1 * qn;
        } else if (wave < 4) {
            const int u = wave - 1;
            const float k0 = sk[u][lane], k1 = sk[u][lane + 64];
            const float kn = rsqrtf(nc_wsum64(k0 * k0 + k1 * k1) + 1e-6f);
            sk[u][lane] = k0 * kn; sk[u][lane + 64] = k1 * kn;
        }
        __syncthreads();
        const float dec = s_dec;
        #pragma unroll
        for (int j = 0; j < 16; ++j) sr[j] *= dec;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            float part = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) part = __builtin_fmaf(sr[j], sk[u][r_base + j], part);
            s_red[u & 1][wave][lane] = part;
            __syncthreads();
            float kv = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) kv += s_red[u & 1][w][lane];
            const float delta = (sv[u][lane] - kv) * s_beta[u];
            #pragma unroll
            for (int j = 0; j < 16; ++j) sr[j] = __builtin_fmaf(sk[u][r_base + j], delta, sr[j]);
        }
        float opart = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if constexpr (T > 1) {
                if (ti + 1 < T && snap_st) {
                    snap_st[((size_t) snap_slot * h_loc + h) * 128 * 64 + (r_base + j) * 64 + lane] = sr[j];
                }
            }
            opart = __builtin_fmaf(sr[j], sq[r_base + j], opart);
        }
        s_red[1][wave][lane] = opart;
        __syncthreads();
        if (wave == 0) {
            float ov = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) ov += s_red[1][w][lane];
            const int idx = h * 64 + lane;
            const float v = ov * nc_silu(g_buf[(size_t) t * ng + idx]);
            const float inv = rsqrtf(nc_wsum64(v * v) * (1.0f / 64.0f) + rms_eps);
            const float y = v * inv * ssm_norm[idx];
            const float amax = nc_amax32(fabsf(y));
            const float d = amax / 127.0f, id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int iv = __float2int_rn(y * id);
            aq_att[(size_t) t * ng + idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if ((lane & 31) == 0) as_att[(size_t) t * (ng >> 5) + (idx >> 5)] = d;
        }
        if constexpr (T > 1) { if (ti + 1 < T) __syncthreads(); }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) S[(r_base + j) * 64 + lane] = sr[j];
}

// B4. Batched T-row Q8_0 Attention QKV+IK (reads weights ONCE for all T tokens!; skips unused K/V/IK on non-owning SP cards when sp_p0_d!=nullptr!)
//     Grid: <<<(nq + nk + nv + n_ik + 3) / 4, 256>>>
template <int T>
__global__ __launch_bounds__(256, T == 1 ? 8 : (T <= 8 ? 4 : 3)) void k_nc_ver_att_qkv_q8_rpb4(
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur, int D,
        const int8_t * __restrict__ wq_qv, const __half * __restrict__ wq_qs, float * __restrict__ q_buf, int nq,
        const int8_t * __restrict__ wk_qv, const __half * __restrict__ wk_qs, float * __restrict__ k_buf, int nk,
        const int8_t * __restrict__ wv_qv, const __half * __restrict__ wv_qs, float * __restrict__ v_buf, int nv,
        const int8_t * __restrict__ ik_qv, const __half * __restrict__ ik_qs, float * __restrict__ idx_k, int n_ik,
        const int32_t * __restrict__ sp_p0_d = nullptr, int kv_rank = 0) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    const int n_tot = nq + nk + nv + n_ik;
    if (r >= n_tot) return;
    if constexpr (T == 1) {
        if (sp_p0_d && r >= nq && (((*sp_p0_d) & 3) != kv_rank)) return;
    }
    const int8_t * qv; const __half * qs; float * dst; int lr, stride;
    int o = r;
    if (o < nq) { qv = wq_qv; qs = wq_qs; dst = q_buf; lr = o; stride = nq; }
    else if ((o -= nq) < nk) { qv = wk_qv; qs = wk_qs; dst = k_buf; lr = o; stride = nk; }
    else if ((o -= nk) < nv) { qv = wv_qv; qs = wv_qs; dst = v_buf; lr = o; stride = nv; }
    else { o -= nv; qv = ik_qv; qs = ik_qs; dst = idx_k; lr = o; stride = n_ik; }
    const int n16 = D >> 4, nblk = D >> 5;
    const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) lr * D));
    const __half * qsr = qz_gp(qs + (size_t) lr * nblk);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        const int4 wv = w4[i];
        const float ws = __half2float(qsr[b]);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 av = ((const int4 *) (aq_cur + (size_t) t * D))[i];
            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as_cur[(size_t) t * nblk + b] * ws, sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = nc_wsum64(sum[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) dst[(size_t) t * stride + lr] = sum[t];
    }
}

// B5s. Batched T-token Q8 sdot4 Sparse QSA Verify kernels (0-spill LDS qv + 1x Q8 ikc read = 2x less HBM2 + sdot4!)
template <int T>
__global__ __launch_bounds__(256, (T <= 4 ? 4 : (T <= 8 ? 3 : 2))) void k_nc_ver_dsa_score(
        const float * __restrict__ iq,      // [T][4][128]
        const float * __restrict__ iw,      // [T][4]
        const int8_t * __restrict__ ikc_q8, // [max_ctx][128]
        const float * __restrict__ ikc_qs,  // [max_ctx]
        float * __restrict__ scores,        // [T][stride]
        uint32_t * __restrict__ g_buf,      // [T][8196] (hist1 at +0)
        const int32_t * __restrict__ p0_d,
        int stride,
        int kv_rank = 0, int kv_tp = 1,
        const int32_t * __restrict__ ptab = nullptr,
        const int32_t * __restrict__ pos_arr = nullptr,
        const int32_t * const * __restrict__ ptab_arr = nullptr) {
    __shared__ int4  s_qv[T][4][8]; // <= 2 KB LDS -> 0 VGPR spills!
    __shared__ float s_qsc[T][4];
    __shared__ float s_wt[T][4];
    const int gp0 = pos_arr ? 0 : *p0_d;
    int gmax = pos_arr ? pos_arr[0] : (gp0 + T - 1);
    if (pos_arr) {
        #pragma unroll
        for (int t = 1; t < T; ++t) if (pos_arr[t] > gmax) gmax = pos_arr[t];
    }
    const int max_pos = (kv_tp > 1) ? ((gmax >= kv_rank) ? ((gmax - kv_rank) / kv_tp) : -1) : gmax;
    const int tid = threadIdx.x, lane = tid & 63, sub = lane & 7;
    // Quantize iq[T][4][128] once into LDS (loop supports T > 8, e.g. T=12 -> 384 threads)
    for (int qid = tid; qid < T * 4 * 8; qid += 256) {
        const int th = qid >> 3;
        const int t = th >> 2, h = th & 3;
        const float4 * qp = (const float4 *) (iq + (size_t) th * 128 + sub * 16);
        const float4 v0 = qp[0], v1 = qp[1], v2 = qp[2], v3 = qp[3];
        float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                         fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        am = fmaxf(am, fmaxf(fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
                             fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))));
        am = fmaxf(am, __shfl_xor(am, 1, 64));
        am = fmaxf(am, __shfl_xor(am, 2, 64));
        am = fmaxf(am, __shfl_xor(am, 4, 64));
        const float id = am > 0.0f ? (127.0f / am) : 0.0f;
        s_qv[t][h][sub] = make_int4(nc_q8_pack4(v0, id), nc_q8_pack4(v1, id),
                                    nc_q8_pack4(v2, id), nc_q8_pack4(v3, id));
        if (sub == 0) { s_qsc[t][h] = am / 127.0f; s_wt[t][h] = iw[th]; }
    }
    __syncthreads();
    const int n_keys = (int) gridDim.x * 32;
    const int k_id = (int) blockIdx.x * 32 + (tid >> 3);
    for (int p = k_id; p <= max_pos; p += n_keys) {
        int4 kv_shared = make_int4(0, 0, 0, 0);
        float ksc_shared = 0.0f;
        if (!ptab_arr) {
            const int pp = nc_kv_phys(ptab, p, kv_tp);
            kv_shared = ((const int4 *) (ikc_q8 + (size_t) pp * 128))[sub];
            ksc_shared = ikc_qs[pp];
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int gt = pos_arr ? pos_arr[t] : (gp0 + t);
            const int pt_max = (kv_tp > 1) ? ((gt >= kv_rank) ? ((gt - kv_rank) / kv_tp) : -1) : gt;
            if (p <= pt_max) {
                int4 kv = kv_shared;
                float ksc = ksc_shared;
                if (ptab_arr) {
                    const int pp = nc_kv_phys(ptab_arr[t], p, kv_tp);
                    kv = ((const int4 *) (ikc_q8 + (size_t) pp * 128))[sub];
                    ksc = ikc_qs[pp];
                }
                int32_t d0 = nc_dg_sdot4_16(s_qv[t][0][sub], kv);
                int32_t d1 = nc_dg_sdot4_16(s_qv[t][1][sub], kv);
                int32_t d2 = nc_dg_sdot4_16(s_qv[t][2][sub], kv);
                int32_t d3 = nc_dg_sdot4_16(s_qv[t][3][sub], kv);
                d0 += __shfl_xor(d0, 1, 64); d0 += __shfl_xor(d0, 2, 64); d0 += __shfl_xor(d0, 4, 64);
                d1 += __shfl_xor(d1, 1, 64); d1 += __shfl_xor(d1, 2, 64); d1 += __shfl_xor(d1, 4, 64);
                d2 += __shfl_xor(d2, 1, 64); d2 += __shfl_xor(d2, 2, 64); d2 += __shfl_xor(d2, 4, 64);
                d3 += __shfl_xor(d3, 1, 64); d3 += __shfl_xor(d3, 2, 64); d3 += __shfl_xor(d3, 4, 64);
                if (sub == 0) {
                    float tot = fmaxf((float) d0 * (s_qsc[t][0] * ksc), 0.0f) * s_wt[t][0]
                              + fmaxf((float) d1 * (s_qsc[t][1] * ksc), 0.0f) * s_wt[t][1]
                              + fmaxf((float) d2 * (s_qsc[t][2] * ksc), 0.0f) * s_wt[t][2]
                              + fmaxf((float) d3 * (s_qsc[t][3] * ksc), 0.0f) * s_wt[t][3];
                    scores[(size_t) t * stride + p] = tot;
                    uint32_t u = __float_as_uint(tot);
                    uint32_t b = ((u & 0x80000000u) ? ~u : (u ^ 0x80000000u)) >> 20;
                    const unsigned long long zmask = __ballot(b == 0x800u);
                    if (b == 0x800u) {
                        if (lane == (__ffsll(zmask) - 1)) atomicAdd(&g_buf[(size_t) t * 8196 + 0x800u], (uint32_t) __popcll(zmask));
                    } else {
                        atomicAdd(&g_buf[(size_t) t * 8196 + b], 1u);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(512, 2) void k_nc_ver_dsa_find_cut(
        uint32_t * __restrict__ g_buf, // [T][8196]
        int stage,
        int top_k) {
    __shared__ uint32_t s_warp[8];
    const int t = blockIdx.x;
    uint32_t * base_t = g_buf + (size_t) t * 8196;
    const uint32_t * hist = (stage == 0) ? base_t : (base_t + 4096);
    uint32_t * meta = base_t + 8192;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t need = (stage == 0) ? (uint32_t) top_k : meta[1];
    if (need == 0u) return;
    const int base = tid * 8;
    uint32_t h0 = hist[base + 0], h1 = hist[base + 1], h2 = hist[base + 2], h3 = hist[base + 3];
    uint32_t h4 = hist[base + 4], h5 = hist[base + 5], h6 = hist[base + 6], h7 = hist[base + 7];
    uint32_t s = h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7;
    uint32_t ws = s;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        uint32_t up = __shfl_down(ws, off, 64);
        if (lane + off < 64) ws += up;
    }
    if (lane == 0) s_warp[wave] = ws;
    __syncthreads();
    uint32_t above = ws - s;
    for (int w = wave + 1; w < 8; ++w) above += s_warp[w];
    uint32_t hv[8] = { h0, h1, h2, h3, h4, h5, h6, h7 };
    #pragma unroll
    for (int j = 7; j >= 0; --j) {
        if (above < need && above + hv[j] >= need) {
            if (stage == 0) { meta[0] = (uint32_t) (base + j); meta[1] = need - above; }
            else            { meta[2] = (uint32_t) (base + j); }
        }
        above += hv[j];
    }
}

__global__ __launch_bounds__(256, 4) void k_nc_ver_dsa_topk_p2(
        const float * __restrict__ scores, // [T][stride]
        int32_t * __restrict__ sel_idx,    // [T][top_k]
        uint32_t * __restrict__ g_buf,     // [T][8196]
        const int32_t * __restrict__ p0_d,
        int stride, int top_k,
        int kv_rank = 0, int kv_tp = 1,
        const int32_t * __restrict__ pos_arr = nullptr) {
    const int t = blockIdx.y;
    const int gt = pos_arr ? pos_arr[t] : (*p0_d + t);
    const int n = (kv_tp > 1) ? ((gt >= kv_rank) ? ((gt - kv_rank) / kv_tp + 1) : 0) : (gt + 1);
    const int gid = (int) blockIdx.x * 256 + threadIdx.x;
    const int gstr = (int) gridDim.x * 256;
    int32_t * sel = sel_idx + (size_t) t * top_k;
    if (n <= top_k) {
        for (int p = gid; p < top_k; p += gstr) sel[p] = (p < n) ? p : -1;
        return;
    }
    const float * sc = scores + (size_t) t * stride;
    uint32_t * base_t = g_buf + (size_t) t * 8196;
    uint32_t * hist2 = base_t + 4096;
    uint32_t * meta  = base_t + 8192;
    const uint32_t cut1 = meta[0];
    for (int p = gid; p < n; p += gstr) {
        uint32_t u = __float_as_uint(sc[p]);
        uint32_t k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        uint32_t b1 = k >> 20;
        if (b1 > cut1) {
            uint32_t idx = atomicAdd(&meta[3], 1u);
            if (idx < (uint32_t) top_k) sel[idx] = p;
        } else if (b1 == cut1) {
            atomicAdd(&hist2[(k >> 8) & 0xFFFu], 1u);
        }
    }
}

__global__ __launch_bounds__(256, 4) void k_nc_ver_dsa_topk_p3(
        const float * __restrict__ scores, // [T][stride]
        int32_t * __restrict__ sel_idx,    // [T][top_k]
        uint32_t * __restrict__ g_buf,     // [T][8196]
        const int32_t * __restrict__ p0_d,
        int stride, int top_k, int pass,
        int kv_rank = 0, int kv_tp = 1,
        const int32_t * __restrict__ pos_arr = nullptr) {
    const int t = blockIdx.y;
    const int gt = pos_arr ? pos_arr[t] : (*p0_d + t);
    const int n = (kv_tp > 1) ? ((gt >= kv_rank) ? ((gt - kv_rank) / kv_tp + 1) : 0) : (gt + 1);
    uint32_t * meta = g_buf + (size_t) t * 8196 + 8192;
    if (n <= top_k || meta[1] == 0u || meta[3] >= (uint32_t) top_k) return;
    const float * sc = scores + (size_t) t * stride;
    int32_t * sel = sel_idx + (size_t) t * top_k;
    const uint32_t cut1 = meta[0], cut2 = meta[2];
    const int gid = (int) blockIdx.x * 256 + threadIdx.x;
    const int gstr = (int) gridDim.x * 256;
    for (int p = gid; p < n; p += gstr) {
        uint32_t u = __float_as_uint(sc[p]);
        uint32_t k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        if ((k >> 20) == cut1) {
            uint32_t b2 = (k >> 8) & 0xFFFu;
            if ((pass == 0 && b2 > cut2) || (pass == 1 && b2 == cut2)) {
                uint32_t idx = atomicAdd(&meta[3], 1u);
                if (idx < (uint32_t) top_k) sel[idx] = p;
            }
        }
    }
}

// Deterministic tie-fill (pass 1) + in-LDS ascending bitonic sort of sel_idx[t][0..top_k-1]
// Eliminates atomicAdd index-order nondeterminism in sparse DSA attention (< 3 us per layer).
__global__ __launch_bounds__(512, 2) void k_nc_ver_dsa_topk_p3_sort(
        const float * __restrict__ scores, // [T][stride]
        int32_t * __restrict__ sel_idx,    // [T][top_k]
        uint32_t * __restrict__ g_buf,     // [T][8196]
        const int32_t * __restrict__ p0_d,
        int stride, int top_k,
        int kv_rank = 0, int kv_tp = 1,
        const int32_t * __restrict__ pos_arr = nullptr) {
    __shared__ int32_t s_sel[2048];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_out;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int gt = pos_arr ? pos_arr[t] : (*p0_d + t);
    const int n = (kv_tp > 1) ? ((gt >= kv_rank) ? ((gt - kv_rank) / kv_tp + 1) : 0) : (gt + 1);
    if (n <= top_k) return;
    int32_t * sel = sel_idx + (size_t) t * top_k;
    uint32_t * meta = g_buf + (size_t) t * 8196 + 8192;
    if (tid == 0) s_out = meta[3];
    __syncthreads();
    // Deterministic ascending tie-fill if pass 0 left slots open
    if (meta[1] != 0u && s_out < (uint32_t) top_k) {
        const float * sc = scores + (size_t) t * stride;
        const uint32_t cut1 = meta[0], cut2 = meta[2];
        const int wave64 = tid >> 6, lane64 = tid & 63;
        const uint64_t lt_mask = (1ULL << lane64) - 1ULL;
        const int n_round = (n + 511) & ~511;
        for (int p = tid; p < n_round; p += 512) {
            bool cond = false;
            if (p < n) {
                const uint32_t u = __float_as_uint(sc[p]);
                const uint32_t k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
                cond = ((k >> 20) == cut1) && (((k >> 8) & 0xFFFu) == cut2);
            }
            const uint64_t m = __ballot(cond);
            if (lane64 == 0) s_wcnt[wave64] = (uint32_t) __popcll((unsigned long long) m);
            __syncthreads();
            uint32_t woff = 0u;
            for (int w = 0; w < wave64; ++w) woff += s_wcnt[w];
            const uint32_t base = s_out;
            if (cond) {
                const uint32_t idx = base + woff + (uint32_t) __popcll((unsigned long long) (m & lt_mask));
                if (idx < (uint32_t) top_k) sel[idx] = p;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t sum = 0u;
                for (int w = 0; w < 8; ++w) sum += s_wcnt[w];
                s_out = base + sum;
            }
            __syncthreads();
            if (s_out >= (uint32_t) top_k) break;
        }
        if (tid == 0) meta[3] = s_out;
        __syncthreads();
    }
    // In-LDS ascending bitonic sort of sel[0..top_k-1]
    if (top_k <= 2048 && (top_k & (top_k - 1)) == 0) {
        for (int i = tid; i < top_k; i += 512) s_sel[i] = sel[i];
        __syncthreads();
        for (int k = 2; k <= top_k; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < top_k; i += 512) {
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const int32_t a = s_sel[i], b = s_sel[ixj];
                        const bool asc = ((i & k) == 0);
                        if ((asc && a > b) || (!asc && a < b)) {
                            s_sel[i] = b;
                            s_sel[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < top_k; i += 512) sel[i] = s_sel[i];
    }
}

__global__ __launch_bounds__(256, 4) void k_nc_ver_mqa_splitk_part(
        const float * __restrict__ Q,       // [T][h_loc][256]
        const int8_t * __restrict__ kc_q8,  // [max_ctx][256]
        const float * __restrict__ kc_qs,   // [max_ctx]
        const int8_t * __restrict__ vc_q8,  // [max_ctx][256]
        const float * __restrict__ vc_qs,   // [max_ctx]
        const int32_t * __restrict__ sel,   // [T][top_k]
        float * __restrict__ part,          // [T][h_loc][15][258]
        const int32_t * __restrict__ p0_d,
        int h_loc, int top_k,
        int kv_rank = 0, int kv_tp = 1,
        const int32_t * __restrict__ ptab = nullptr,
        const int32_t * __restrict__ pos_arr = nullptr,
        const int32_t * const * __restrict__ ptab_arr = nullptr) {
    __shared__ float sm[4], sl[4], sa[4][4][64];
    const int h = blockIdx.x, s = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int gpos = pos_arr ? pos_arr[t] : (*p0_d + t);
    const int32_t * pt = ptab_arr ? ptab_arr[t] : ptab;
    const int pos = (kv_tp > 1) ? ((gpos >= kv_rank) ? ((gpos - kv_rank) / kv_tp) : -1) : gpos;
    const int n_tot = sel ? top_k : (pos + 1);
    const int chunk = (n_tot + NC_MQA_SPLITK - 1) / NC_MQA_SPLITK;
    const int i0 = s * chunk;
    const int i1 = (i0 + chunk < n_tot) ? (i0 + chunk) : n_tot;
    const float4 qv = ((const float4 *) (Q + (size_t) (t * h_loc + h) * 256))[lane];
    float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) am = fmaxf(am, __shfl_xor(am, off, 64));
    const float q_sc = (am / 127.0f) * (0.0625f * NC_LOG2E);
    const float q_id = am > 0.0f ? (127.0f / am) : 0.0f;
    const int32_t q_pack = nc_q8_pack4(qv, q_id);
    const int32_t * srow = sel ? (sel + (size_t) t * top_k) : nullptr;
    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int i_cur = i0 + wave;
    int p_cur = -1;
    while (i_cur < i1) {
        int p = srow ? srow[i_cur] : i_cur;
        if (p >= 0 && p <= pos) { p_cur = p; break; }
        i_cur += 4;
    }
    if (p_cur >= 0) {
        const int pp_cur = nc_kv_phys(pt, p_cur, kv_tp);
        int32_t kp_cur = ((const int32_t *) (kc_q8 + (size_t) pp_cur * 256))[lane];
        uint32_t vp_cur = (uint32_t) ((const int32_t *) (vc_q8 + (size_t) pp_cur * 256))[lane];
        float ks_cur = kc_qs[pp_cur], vs_cur = vc_qs[pp_cur];
        for (;;) {
            int i_nxt = i_cur + 4;
            int p_nxt = -1;
            while (i_nxt < i1) {
                int p = srow ? srow[i_nxt] : i_nxt;
                if (p >= 0 && p <= pos) { p_nxt = p; break; }
                i_nxt += 4;
            }
            int32_t kp_nxt = 0; uint32_t vp_nxt = 0; float ks_nxt = 0.0f, vs_nxt = 0.0f;
            if (p_nxt >= 0) {
                const int pp_nxt = nc_kv_phys(pt, p_nxt, kv_tp);
                kp_nxt = ((const int32_t *) (kc_q8 + (size_t) pp_nxt * 256))[lane];
                vp_nxt = (uint32_t) ((const int32_t *) (vc_q8 + (size_t) pp_nxt * 256))[lane];
                ks_nxt = kc_qs[pp_nxt]; vs_nxt = vc_qs[pp_nxt];
            }
            int32_t idot = __builtin_amdgcn_sdot4(q_pack, kp_cur, 0, false);
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) idot += __shfl_xor(idot, off, 64);
            const float dot = (float) idot * (q_sc * ks_cur);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = exp2f(m_max - m_new);
            const float w     = exp2f(dot - m_new);
            l_sum = l_sum * alpha + w;
            const float wv = w * vs_cur;
            a0 = __builtin_fmaf(wv, (float)(int8_t)(vp_cur & 0xFFu), a0 * alpha);
            a1 = __builtin_fmaf(wv, (float)(int8_t)((vp_cur >> 8) & 0xFFu), a1 * alpha);
            a2 = __builtin_fmaf(wv, (float)(int8_t)((vp_cur >> 16) & 0xFFu), a2 * alpha);
            a3 = __builtin_fmaf(wv, (float)(int8_t)((vp_cur >> 24) & 0xFFu), a3 * alpha);
            m_max = m_new;
            if (p_nxt < 0) break;
            i_cur = i_nxt; p_cur = p_nxt;
            kp_cur = kp_nxt; vp_cur = vp_nxt; ks_cur = ks_nxt; vs_cur = vs_nxt;
        }
    }
    if (lane == 0) { sm[wave] = m_max; sl[wave] = l_sum; }
    sa[wave][0][lane] = a0; sa[wave][1][lane] = a1; sa[wave][2][lane] = a2; sa[wave][3][lane] = a3;
    __syncthreads();
    if (wave == 0) {
        const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float w0 = (sl[0] > 0.0f) ? exp2f(sm[0] - gm) : 0.0f;
        const float w1 = (sl[1] > 0.0f) ? exp2f(sm[1] - gm) : 0.0f;
        const float w2 = (sl[2] > 0.0f) ? exp2f(sm[2] - gm) : 0.0f;
        const float w3 = (sl[3] > 0.0f) ? exp2f(sm[3] - gm) : 0.0f;
        const float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        float * out = part + (size_t) ((t * h_loc + h) * NC_MQA_SPLITK + s) * 258;
        if (lane == 0) { out[0] = gm; out[1] = gl; }
        const float r0 = sa[0][0][lane] * w0 + sa[1][0][lane] * w1 + sa[2][0][lane] * w2 + sa[3][0][lane] * w3;
        const float r1 = sa[0][1][lane] * w0 + sa[1][1][lane] * w1 + sa[2][1][lane] * w2 + sa[3][1][lane] * w3;
        const float r2 = sa[0][2][lane] * w0 + sa[1][2][lane] * w1 + sa[2][2][lane] * w2 + sa[3][2][lane] * w3;
        const float r3 = sa[0][3][lane] * w0 + sa[1][3][lane] * w1 + sa[2][3][lane] * w2 + sa[3][3][lane] * w3;
        ((float4 *) (out + 2))[lane] = make_float4(r0, r1, r2, r3);
    }
}

__global__ __launch_bounds__(256, 4) void k_nc_ver_mqa_splitk_red_q8(
        const float * __restrict__ part, // [T][h_loc][15][258]
        int8_t * __restrict__ aq_att,    // [T][h_loc*256]
        float * __restrict__ as_att,     // [T][h_loc*8]
        int h_loc) {
    __shared__ float s_w[NC_MQA_SPLITK], s_inv_l;
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float * ph = part + (size_t) (t * h_loc + h) * NC_MQA_SPLITK * 258;
    if (tid == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int s = 0; s < NC_MQA_SPLITK; ++s) { const float m = ph[s * 258]; if (m > gm) gm = m; }
        float gl = 0.0f;
        #pragma unroll
        for (int s = 0; s < NC_MQA_SPLITK; ++s) {
            const float l = ph[s * 258 + 1];
            const float w = (l > 0.0f) ? exp2f(ph[s * 258] - gm) : 0.0f;
            s_w[s] = w;
            gl += l * w;
        }
        s_inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();
    const int off = wave * 64 + lane;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < NC_MQA_SPLITK; ++s) acc += ph[s * 258 + 2 + off] * s_w[s];
    const float val = acc * s_inv_l;
    const float am = nc_amax32(fabsf(val));
    const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
    int iv = __float2int_rn(val * id);
    const int idx = (t * h_loc + h) * 256 + off;
    aq_att[idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
    if ((lane & 31) == 0) as_att[idx >> 5] = d;
}

// B5. Batched T-token causal 4-wave split-T MQA + kv_store + layernorm(idx_k) + Q8 quant -> aq_att[T][h_loc*256]!
//     Grid: <<<dim3(h_att_loc, T), 256>>>
template <int T>
__global__ __launch_bounds__(256, 2) void k_nc_ver_mqa_fused_q8(
        const float * __restrict__ Q,
        const float * __restrict__ K_cur,
        const float * __restrict__ V_cur,
        const float * __restrict__ idx_k,
        const float * __restrict__ idx_k_norm,
        const float * __restrict__ idx_k_norm_b,
        __half * __restrict__ kc,
        __half * __restrict__ vc,
        __half * __restrict__ ikc,
        int8_t * __restrict__ aq_att,
        float * __restrict__ as_att,
        const int32_t * __restrict__ p0_d,
        int h_loc, float ln_eps,
        int8_t * __restrict__ ikc_q8 = nullptr,
        float * __restrict__ ikc_qs = nullptr,
        int8_t * __restrict__ kc_q8 = nullptr,
        float * __restrict__ kc_qs = nullptr,
        int8_t * __restrict__ vc_q8 = nullptr,
        float * __restrict__ vc_qs = nullptr,
        const int32_t * __restrict__ ptab = nullptr) {
    __shared__ float sm[4], sl[4], sa[4][4][64];
    const int h = blockIdx.x, ti = blockIdx.y, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int pos0 = *p0_d;
    const int pos = pos0 + ti;
    const int ppos = nc_kv_phys(ptab, pos, 1);
    if (wave == 0 && h == 0) {
        const float * ks = K_cur + (size_t) ti * 256;
        const float * vs = V_cur + (size_t) ti * 256;
        if (kc && vc) {
            __half * kdst = kc + (size_t) ppos * 256;
            __half * vdst = vc + (size_t) ppos * 256;
            kdst[lane +   0] = __float2half_rn(ks[lane +   0]); kdst[lane +  64] = __float2half_rn(ks[lane +  64]);
            kdst[lane + 128] = __float2half_rn(ks[lane + 128]); kdst[lane + 192] = __float2half_rn(ks[lane + 192]);
            vdst[lane +   0] = __float2half_rn(vs[lane +   0]); vdst[lane +  64] = __float2half_rn(vs[lane +  64]);
            vdst[lane + 128] = __float2half_rn(vs[lane + 128]); vdst[lane + 192] = __float2half_rn(vs[lane + 192]);
        }
        if (kc_q8 && kc_qs && vc_q8 && vc_qs) {
            const float k0 = ks[lane + 0], k1 = ks[lane + 64], k2 = ks[lane + 128], k3 = ks[lane + 192];
            const float v0 = vs[lane + 0], v1 = vs[lane + 64], v2 = vs[lane + 128], v3 = vs[lane + 192];
            float amk = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
            float amv = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) {
                amk = fmaxf(amk, __shfl_xor(amk, off, 64));
                amv = fmaxf(amv, __shfl_xor(amv, off, 64));
            }
            const float idk = amk > 0.0f ? (127.0f / amk) : 0.0f;
            const float idv = amv > 0.0f ? (127.0f / amv) : 0.0f;
            auto cl = [](float x) -> int8_t { int i = __float2int_rn(x); return (int8_t)(i < -127 ? -127 : (i > 127 ? 127 : i)); };
            int8_t * kq = kc_q8 + (size_t) ppos * 256;
            int8_t * vq = vc_q8 + (size_t) ppos * 256;
            kq[lane +   0] = cl(k0 * idk); kq[lane +  64] = cl(k1 * idk); kq[lane + 128] = cl(k2 * idk); kq[lane + 192] = cl(k3 * idk);
            vq[lane +   0] = cl(v0 * idv); vq[lane +  64] = cl(v1 * idv); vq[lane + 128] = cl(v2 * idv); vq[lane + 192] = cl(v3 * idv);
            if (lane == 0) { kc_qs[ppos] = amk / 127.0f; vc_qs[ppos] = amv / 127.0f; }
        }
        if (ikc && idx_k && idx_k_norm) {
            const float * iks = idx_k + (size_t) ti * 128;
            const float ik0 = iks[lane], ik1 = iks[lane + 64];
            const float mu = nc_wsum64(ik0 + ik1) * (1.0f / 128.0f);
            const float d0 = ik0 - mu, d1 = ik1 - mu;
            const float inv = rsqrtf(nc_wsum64(d0 * d0 + d1 * d1) * (1.0f / 128.0f) + ln_eps);
            __half * idst = ikc + (size_t) ppos * 128;
            const float nv0 = d0 * inv * idx_k_norm[lane]      + (idx_k_norm_b ? idx_k_norm_b[lane]      : 0.0f);
            const float nv1 = d1 * inv * idx_k_norm[lane + 64] + (idx_k_norm_b ? idx_k_norm_b[lane + 64] : 0.0f);
            idst[lane]      = __float2half_rn(nv0);
            idst[lane + 64] = __float2half_rn(nv1);
            if (ikc_q8 && ikc_qs) {
                float am = fmaxf(fabsf(nv0), fabsf(nv1));
                am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
                am = fmaxf(am, __shfl_xor(am, 4, 64)); am = fmaxf(am, __shfl_xor(am, 8, 64));
                am = fmaxf(am, __shfl_xor(am, 16, 64)); am = fmaxf(am, __shfl_xor(am, 32, 64));
                const float sc = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                int i0 = __float2int_rn(nv0 * id); i0 = i0 < -127 ? -127 : (i0 > 127 ? 127 : i0);
                int i1 = __float2int_rn(nv1 * id); i1 = i1 < -127 ? -127 : (i1 > 127 ? 127 : i1);
                ikc_q8[(size_t) ppos * 128 + lane]      = (int8_t) i0;
                ikc_q8[(size_t) ppos * 128 + lane + 64] = (int8_t) i1;
                if (lane == 0) ikc_qs[ppos] = sc;
            }
        }
    }
    const float * qh = Q + (size_t) (ti * h_loc + h) * 256;
    const float q0 = qh[lane +   0] * 0.0625f, q1 = qh[lane +  64] * 0.0625f;
    const float q2 = qh[lane + 128] * 0.0625f, q3 = qh[lane + 192] * 0.0625f;
    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (!kc && kc_q8 && vc_q8) {
        const float4 qv = ((const float4 *) (Q + (size_t) (ti * h_loc + h) * 256))[lane];
        float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) am = fmaxf(am, __shfl_xor(am, off, 64));
        const float q_sc = (am / 127.0f) * (0.0625f * NC_LOG2E);
        const float q_id = am > 0.0f ? (127.0f / am) : 0.0f;
        const int32_t q_pack = nc_q8_pack4(qv, q_id);
        for (int t = wave; t < pos0; t += 4) {
            const int pt = nc_kv_phys(ptab, t, 1);
            const int32_t kp = ((const int32_t *) (kc_q8 + (size_t) pt * 256))[lane];
            int32_t idot = __builtin_amdgcn_sdot4(q_pack, kp, 0, false);
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) idot += __shfl_xor(idot, off, 64);
            const float dot = (float) idot * (q_sc * kc_qs[pt]);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = exp2f(m_max - m_new);
            const float w     = exp2f(dot - m_new);
            l_sum = l_sum * alpha + w;
            const float wv = w * vc_qs[pt];
            const uint32_t vp = (uint32_t) ((const int32_t *) (vc_q8 + (size_t) pt * 256))[lane];
            a0 = __builtin_fmaf(wv, (float)(int8_t)(vp & 0xFFu), a0 * alpha);
            a1 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 8) & 0xFFu), a1 * alpha);
            a2 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 16) & 0xFFu), a2 * alpha);
            a3 = __builtin_fmaf(wv, (float)(int8_t)((vp >> 24) & 0xFFu), a3 * alpha);
            m_max = m_new;
        }
        if (wave == 0) {
            for (int u = 0; u <= ti; ++u) {
                const float4 kv = ((const float4 *) (K_cur + (size_t) u * 256))[lane];
                const float4 vv = ((const float4 *) (V_cur + (size_t) u * 256))[lane];
                float dot = nc_wsum64((qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * (0.0625f * NC_LOG2E));
                const float m_new = fmaxf(m_max, dot);
                const float alpha = exp2f(m_max - m_new);
                const float w     = exp2f(dot - m_new);
                l_sum = l_sum * alpha + w;
                a0 = __builtin_fmaf(w, vv.x, a0 * alpha);
                a1 = __builtin_fmaf(w, vv.y, a1 * alpha);
                a2 = __builtin_fmaf(w, vv.z, a2 * alpha);
                a3 = __builtin_fmaf(w, vv.w, a3 * alpha);
                m_max = m_new;
            }
        }
        if (lane == 0) { sm[wave] = m_max; sl[wave] = l_sum; }
        sa[wave][0][lane] = a0; sa[wave][1][lane] = a1; sa[wave][2][lane] = a2; sa[wave][3][lane] = a3;
        __syncthreads();
        if (wave == 0) {
            const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            const float w0 = (sl[0] > 0.0f) ? exp2f(sm[0] - gm) : 0.0f;
            const float w1 = (sl[1] > 0.0f) ? exp2f(sm[1] - gm) : 0.0f;
            const float w2 = (sl[2] > 0.0f) ? exp2f(sm[2] - gm) : 0.0f;
            const float w3 = (sl[3] > 0.0f) ? exp2f(sm[3] - gm) : 0.0f;
            const float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            const float r0 = (sa[0][0][lane] * w0 + sa[1][0][lane] * w1 + sa[2][0][lane] * w2 + sa[3][0][lane] * w3) * inv_l;
            const float r1 = (sa[0][1][lane] * w0 + sa[1][1][lane] * w1 + sa[2][1][lane] * w2 + sa[3][1][lane] * w3) * inv_l;
            const float r2 = (sa[0][2][lane] * w0 + sa[1][2][lane] * w1 + sa[2][2][lane] * w2 + sa[3][2][lane] * w3) * inv_l;
            const float r3 = (sa[0][3][lane] * w0 + sa[1][3][lane] * w1 + sa[2][3][lane] * w2 + sa[3][3][lane] * w3) * inv_l;
            float qam = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) qam = fmaxf(qam, __shfl_xor(qam, off, 64));
            const float d = qam / 127.0f, id = qam > 0.0f ? (127.0f / qam) : 0.0f;
            const int base = (ti * h_loc + h) * 256;
            ((int32_t *) (aq_att + base))[lane] = nc_q8_pack4(make_float4(r0, r1, r2, r3), id);
            if ((lane & 7) == 0) as_att[(base + lane * 4) >> 5] = d;
        }
        return;
    }
    for (int t = wave; t < pos0; t += 4) {
        const __half * kt = kc + (size_t) t * 256;
        const __half * vt = vc + (size_t) t * 256;
        float dot = q0 * __half2float(kt[lane +   0]) + q1 * __half2float(kt[lane +  64])
                  + q2 * __half2float(kt[lane + 128]) + q3 * __half2float(kt[lane + 192]);
        dot = nc_wsum64(dot);
        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float w     = __expf(dot - m_new);
        l_sum = l_sum * alpha + w;
        a0 = a0 * alpha + w * __half2float(vt[lane +   0]);
        a1 = a1 * alpha + w * __half2float(vt[lane +  64]);
        a2 = a2 * alpha + w * __half2float(vt[lane + 128]);
        a3 = a3 * alpha + w * __half2float(vt[lane + 192]);
        m_max = m_new;
    }
    if (wave == 0) {
        for (int u = 0; u <= ti; ++u) {
            const float * ks = K_cur + (size_t) u * 256;
            const float * vs = V_cur + (size_t) u * 256;
            float dot = nc_wsum64(q0 * ks[lane+0] + q1 * ks[lane+64] + q2 * ks[lane+128] + q3 * ks[lane+192]);
            const float m_new = fmaxf(m_max, dot);
            const float alpha = __expf(m_max - m_new);
            const float w     = __expf(dot - m_new);
            l_sum = l_sum * alpha + w;
            a0 = a0 * alpha + w * vs[lane+0];   a1 = a1 * alpha + w * vs[lane+64];
            a2 = a2 * alpha + w * vs[lane+128]; a3 = a3 * alpha + w * vs[lane+192];
            m_max = m_new;
        }
    }
    if (lane == 0) { sm[wave] = m_max; sl[wave] = l_sum; }
    sa[wave][0][lane] = a0; sa[wave][1][lane] = a1; sa[wave][2][lane] = a2; sa[wave][3][lane] = a3;
    __syncthreads();
    if (wave == 0) {
        const float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        const float w0 = (sl[0] > 0.0f) ? __expf(sm[0] - gm) : 0.0f;
        const float w1 = (sl[1] > 0.0f) ? __expf(sm[1] - gm) : 0.0f;
        const float w2 = (sl[2] > 0.0f) ? __expf(sm[2] - gm) : 0.0f;
        const float w3 = (sl[3] > 0.0f) ? __expf(sm[3] - gm) : 0.0f;
        const float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const int att_d = h_loc * 256;
        auto qstore = [&](int j, int off) {
            const float val = (sa[0][j][lane] * w0 + sa[1][j][lane] * w1 + sa[2][j][lane] * w2 + sa[3][j][lane] * w3) * inv_l;
            const float am = nc_amax32(fabsf(val));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv = __float2int_rn(val * id);
            const int idx = h * 256 + off + lane;
            aq_att[(size_t) ti * att_d + idx] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if ((lane & 31) == 0) as_att[(size_t) ti * (att_d >> 5) + (idx >> 5)] = d;
        };
        qstore(0,   0); qstore(1,  64);
        qstore(2, 128); qstore(3, 192);
    }
}

// B6. Batched T-row Q8_0 GEMV (RPB=4, reads weights ONCE for all T tokens!)
template <int T, bool ACC = false, bool ACT = false>
__global__ __launch_bounds__(256, T == 1 ? 8 : (T <= 8 ? 4 : 3)) void k_nc_ver_gemv_q8_rpb4(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ dst, int K, int N) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5;
    const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) r * K));
    const __half * qsr = qz_gp(qs + (size_t) r * nblk);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        const int4 wv = w4[i];
        const float ws = __half2float(qsr[b]);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 av = ((const int4 *) (aq + (size_t) t * K))[i];
            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as[(size_t) t * nblk + b] * ws, sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = nc_wsum64(sum[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = sum[t];
            if constexpr (ACT) v = (v > 0.0f) ? nc_relu_sqr_clamp16(v) : 0.0f;
            if constexpr (ACC) dst[(size_t) t * N + r] += v;
            else               dst[(size_t) t * N + r]  = v;
        }
    }
}

// B7. Batched T-row Small-K Q8_0 GEMV (RPB=8, reads weights ONCE for all T tokens; supports aq_stride != K for lat_up slice!)
template <int T, bool ACC = false>
__global__ __launch_bounds__(256, T == 1 ? 8 : (T <= 6 ? 6 : 4)) void k_nc_ver_gemv_q8_k32_rpb8(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ dst, int K, int N, int aq_stride = 0, int aq_off = 0) {
    if (aq_stride == 0) aq_stride = K;
    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int r = blockIdx.x * 8 + sub;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5, s_stride = aq_stride >> 5, s_off = aq_off >> 5;
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    if (lane32 < n16) {
        const int b = lane32 >> 1;
        const int4 wv = qz_gp((const int4 *) (qv + (size_t) r * K))[lane32];
        const float ws = __half2float(qz_gp(qs + (size_t) r * nblk)[b]);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 av = ((const int4 *) (aq + (size_t) t * aq_stride + aq_off))[lane32];
            acc[t] = (float) nc_dg_sdot4_16(av, wv) * (as[(size_t) t * s_stride + s_off + b] * ws);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = nc_wsum32(acc[t]);
    if (lane32 == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (ACC) dst[(size_t) t * N + r] += acc[t];
            else               dst[(size_t) t * N + r]  = acc[t];
        }
    }
}

// B7b. Zero-Idle-Lane 4-Lane/Row Batched T-row Small-K Q8_0 GEMV (K=192 lat_up -> 3 int4/lane, K=384 GDP wo -> 6 int4/lane, 0% idle lanes!)
//      Grid: <<<(N + 15) / 16, 64>>>
template <int T, bool ACC = false>
__global__ __launch_bounds__(64, 4) void k_nc_ver_gemv_q8_k4l(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ dst, int K, int N, int aq_stride = 0, int aq_off = 0) {
    if (aq_stride == 0) aq_stride = K;
    const int tid = threadIdx.x, grp = tid >> 2, l4 = tid & 3;
    const int r = blockIdx.x * 16 + grp;
    if (r >= N) return;
    const int n16 = K >> 4, nblk = K >> 5, s_stride = aq_stride >> 5, s_off = aq_off >> 5;
    const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) r * K));
    const __half * qsr = qz_gp(qs + (size_t) r * nblk);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    #pragma unroll 3
    for (int i = l4; i < n16; i += 4) {
        const int b = i >> 1;
        const int4 wv = w4[i];
        const float ws = __half2float(qsr[b]);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 av = ((const int4 *) (aq + (size_t) t * aq_stride + aq_off))[i];
            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as[(size_t) t * s_stride + s_off + b] * ws, sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        sum[t] += __shfl_xor(sum[t], 2, 64);
        sum[t] += __shfl_xor(sum[t], 1, 64);
    }
    if (l4 == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (ACC) dst[(size_t) t * N + r] += sum[t];
            else               dst[(size_t) t * N + r]  = sum[t];
        }
    }
}

// B7c. Fused Batched T-token Attention Post-QKV: P2P Q All-Gather (bid==0) || Owning-Card LayerNorm(idx_k) + Paged Q8 KV Store (bid=1..T)!
//      Grid: <<<1 + T, 256>>>
template <int T>
__global__ __launch_bounds__(256, 4) void k_nc_ver_att_ag_kv_store(
        const float * __restrict__ Q_loc,
        float * __restrict__ dst0, float * __restrict__ dst1,
        float * __restrict__ dst2, float * __restrict__ dst3,
        uint32_t * __restrict__ my_f0, uint32_t * __restrict__ my_f1,
        uint32_t * __restrict__ p1_f0, uint32_t * __restrict__ p2_f1,
        const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int rank,
        const float * __restrict__ K_in, const float * __restrict__ V_in,
        float * __restrict__ idx_k,
        const float * __restrict__ idx_k_norm, const float * __restrict__ idx_k_norm_b, float ln_eps,
        __half * __restrict__ ikc,
        int8_t * __restrict__ ikc_q8, float * __restrict__ ikc_qs,
        int8_t * __restrict__ kc_q8,  float * __restrict__ kc_qs,
        int8_t * __restrict__ vc_q8,  float * __restrict__ vc_qs,
        const int32_t * __restrict__ p0_d,
        const int32_t * __restrict__ ptab) {
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int tot4 = T * 4 * 64;
        for (int i = tid; i < tot4; i += 256) {
            const int t = i >> 8;
            const int hl = (i >> 6) & 3;
            const int c4 = i & 63;
            const float4 v = ((const float4 *) (Q_loc + (size_t) (t * 4 + hl) * 256))[c4];
            const size_t off = (size_t) (t * 16 + rank * 4 + hl) * 64 + c4;
            ((float4 *) dst0)[off] = v;
            ((float4 *) dst1)[off] = v;
            ((float4 *) dst2)[off] = v;
            ((float4 *) dst3)[off] = v;
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
                __builtin_amdgcn_s_sleep(0);
            __hip_atomic_store(p2_f1, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq)
                __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
    } else {
        const int row = (int) blockIdx.x - 1;
        const int gp = (*p0_d) + row;
        if ((gp & 3) != rank) return;
        __shared__ float s_a[4], s_b[4];
        const int wave = tid >> 6, lane = tid & 63;
        const int p = nc_kv_phys(ptab, gp >> 2, 4);

        const float kv = K_in[(size_t) row * 256 + tid];
        const float vv = V_in[(size_t) row * 256 + tid];
        float amk = fabsf(kv), amv = fabsf(vv);
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            amk = fmaxf(amk, __shfl_xor(amk, off, 64));
            amv = fmaxf(amv, __shfl_xor(amv, off, 64));
        }
        if (lane == 0) { s_a[wave] = amk; s_b[wave] = amv; }
        __syncthreads();
        const float gmk = fmaxf(fmaxf(s_a[0], s_a[1]), fmaxf(s_a[2], s_a[3]));
        const float gmv = fmaxf(fmaxf(s_b[0], s_b[1]), fmaxf(s_b[2], s_b[3]));
        const float idk = gmk > 0.0f ? (127.0f / gmk) : 0.0f;
        const float idv = gmv > 0.0f ? (127.0f / gmv) : 0.0f;
        int ik_i = __float2int_rn(kv * idk); ik_i = ik_i < -127 ? -127 : (ik_i > 127 ? 127 : ik_i);
        int iv_i = __float2int_rn(vv * idv); iv_i = iv_i < -127 ? -127 : (iv_i > 127 ? 127 : iv_i);
        kc_q8[(size_t) p * 256 + tid] = (int8_t) ik_i;
        vc_q8[(size_t) p * 256 + tid] = (int8_t) iv_i;
        if (tid == 0) { kc_qs[p] = gmk / 127.0f; vc_qs[p] = gmv / 127.0f; }
        __syncthreads();

        if (idx_k && ikc) {
            float * ik_row = idx_k + (size_t) row * 128;
            const float x_raw = (tid < 128) ? ik_row[tid] : 0.0f;
            float sum = nc_wsum64(x_raw);
            if (lane == 0) s_a[wave] = sum;
            __syncthreads();
            const float mean = (s_a[0] + s_a[1]) * (1.0f / 128.0f);
            const float diff = (tid < 128) ? (x_raw - mean) : 0.0f;
            float var = nc_wsum64(diff * diff);
            if (lane == 0) s_b[wave] = var;
            __syncthreads();
            const float inv = rsqrtf((s_b[0] + s_b[1]) * (1.0f / 128.0f) + ln_eps);
            float ik_v = 0.0f;
            if (tid < 128) {
                ik_v = diff * inv * (idx_k_norm ? idx_k_norm[tid] : 1.0f) + (idx_k_norm_b ? idx_k_norm_b[tid] : 0.0f);
                ik_row[tid] = ik_v;
                ikc[(size_t) p * 128 + tid] = __float2half_rn(ik_v);
                float am = fabsf(ik_v);
                #pragma unroll
                for (int off = 1; off < 64; off <<= 1) am = fmaxf(am, __shfl_xor(am, off, 64));
                if (lane == 0) s_a[wave] = am;
            }
            __syncthreads();
            if (tid < 128 && ikc_q8 && ikc_qs) {
                const float am = fmaxf(s_a[0], s_a[1]);
                const float id = am > 0.0f ? (127.0f / am) : 0.0f;
                int iv2 = __float2int_rn(ik_v * id);
                ikc_q8[(size_t) p * 128 + tid] = (int8_t) (iv2 < -127 ? -127 : (iv2 > 127 ? 127 : iv2));
                if (tid == 0) ikc_qs[p] = am / 127.0f;
            }
        }
    }
}

// B8. Batched T-row Q8_0 Fused MoE Phase 1 (Router + lat_dn + shexp_up, reads weights ONCE for all T tokens!)
//     Grid: <<<(n_exp + moe_latent + fl + 3) / 4, 256>>>
template <int T>
__global__ __launch_bounds__(256, T == 1 ? 6 : (T <= 8 ? 4 : 3)) void k_nc_ver_moe_p1_q8_rpb4(
        const int8_t * __restrict__ aq_sh,  const float * __restrict__ as_sh,
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ rtr_qv, const __half * __restrict__ rtr_qs,
        const int8_t * __restrict__ lat_dn_qv, const __half * __restrict__ lat_dn_qs,
        const int8_t * __restrict__ sh_up_qv,  const __half * __restrict__ sh_up_qs,
        float * __restrict__ router_lg, float * __restrict__ latent, float * __restrict__ ffn_mid,
        int D, int n_exp, int moe_latent, int fl) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r = blockIdx.x * 4 + wave;
    const int n_tot = n_exp + moe_latent + fl;
    if (r >= n_tot) return;
    const int n16 = D >> 4, nblk = D >> 5;
    const int8_t * qv; const __half * qs;
    const int8_t * aq; const float * as;
    float * dst; int lr, stride; bool act = false;
    if (r < n_exp) {
        qv = rtr_qv; qs = rtr_qs; aq = aq_sh; as = as_sh; dst = router_lg; lr = r; stride = n_exp;
    } else if (r < n_exp + moe_latent) {
        qv = lat_dn_qv; qs = lat_dn_qs; aq = aq_sh; as = as_sh; dst = latent; lr = r - n_exp; stride = moe_latent;
    } else {
        qv = sh_up_qv; qs = sh_up_qs; aq = aq_cur; as = as_cur; dst = ffn_mid; lr = r - n_exp - moe_latent; stride = fl; act = true;
    }
    const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) lr * D));
    const __half * qsr = qz_gp(qs + (size_t) lr * nblk);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;
    #pragma unroll 3
    for (int i = lane; i < n16; i += 64) {
        const int b = i >> 1;
        const int4 wv = w4[i];
        const float ws = __half2float(qsr[b]);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 av = ((const int4 *) (aq + (size_t) t * D))[i];
            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as[(size_t) t * nblk + b] * ws, sum[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = nc_wsum64(sum[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t)
            dst[(size_t) t * stride + lr] = act ? ((sum[t] > 0.0f) ? nc_relu_sqr_clamp16(sum[t]) : 0.0f) : sum[t];
    }
}

// B9. Batched T-token Router + Latent Q8 + ffn_mid Q8 + Zero routed (blockIdx.x = t in 0..T-1)
//     Grid: <<<T, 256>>>
__global__ __launch_bounds__(256, 8) void k_nc_ver_moe_router_quant(
        const float * __restrict__ router_lg, const float * __restrict__ bias,
        const float * __restrict__ latent,
        int32_t * __restrict__ exp_ids, float * __restrict__ exp_wts,
        int8_t * __restrict__ aq_lat, float * __restrict__ as_lat,
        float * __restrict__ routed,
        int n_exp, int n_used, int moe_latent,
        float expert_scale, int expert_norm, int bias_on_logits,
        const float * __restrict__ ffn_mid = nullptr, int8_t * __restrict__ aq_sh = nullptr, float * __restrict__ as_sh = nullptr, int fl = 0) {
    __shared__ uint32_t s_pk[512];
    __shared__ float s_pr[512], s_topp[16];
    __shared__ int32_t s_topi[16];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    const float * rlg = router_lg + (size_t) t * n_exp;
    const float * lat = latent + (size_t) t * moe_latent;
    float * rtd = routed + (size_t) t * moe_latent;
    for (int e = tid; e < 512; e += 256) {
        if (e < n_exp) {
            const float lg = rlg[e];
            const float p = nc_sigmoid(lg);
            const float b = bias ? bias[e] : 0.0f;
            s_pk[e] = nc_dg_pack_si32(bias_on_logits ? (lg + b) : (p + b), e);
            s_pr[e] = p;
        } else { s_pk[e] = 0u; s_pr[e] = 0.0f; }
    }
    for (int d = tid; d < moe_latent; d += 256) rtd[d] = 0.0f;
    __syncthreads();
    if (wave == 0) {
        uint32_t m0 = s_pk[lane],       m1 = s_pk[lane + 64],  m2 = s_pk[lane + 128], m3 = s_pk[lane + 192];
        uint32_t m4 = s_pk[lane + 256], m5 = s_pk[lane + 320], m6 = s_pk[lane + 384], m7 = s_pk[lane + 448];
        for (int k = 0; k < n_used; ++k) {
            uint32_t best = max(max(max(m0, m1), max(m2, m3)), max(max(m4, m5), max(m6, m7)));
            uint32_t w = nc_dg_wmax64_u32(best);
            if (m0 == w) m0 = 0u; else if (m1 == w) m1 = 0u; else if (m2 == w) m2 = 0u; else if (m3 == w) m3 = 0u;
            else if (m4 == w) m4 = 0u; else if (m5 == w) m5 = 0u; else if (m6 == w) m6 = 0u; else if (m7 == w) m7 = 0u;
            if (lane == 0) { int idx = (int)((~w) & 511u); s_topi[k] = idx; s_topp[k] = s_pr[idx]; }
        }
        if (lane == 0) {
            float psum = 0.0f;
            for (int k = 0; k < n_used; ++k) psum += s_topp[k];
            const float inv = (expert_norm && psum > 1e-20f) ? (expert_scale / psum) : expert_scale;
            int32_t * id_dst = exp_ids + (size_t) t * n_used;
            float   * wt_dst = exp_wts + (size_t) t * n_used;
            for (int k = 0; k < n_used; ++k) { id_dst[k] = s_topi[k]; wt_dst[k] = s_topp[k] * inv; }
        }
    } else {
        const int nblk = moe_latent >> 5, qsub = sub - 2;
        int8_t * qdst = aq_lat + (size_t) t * moe_latent;
        float  * sdst = as_lat + (size_t) t * nblk;
        for (int blk = qsub; blk < nblk; blk += 6) {
            const float v = lat[(blk << 5) + lane32];
            const float am = nc_amax32(fabsf(v));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv = __float2int_rn(v * id);
            qdst[(blk << 5) + lane32] = (int8_t)(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if (lane32 == 0) sdst[blk] = d;
        }
        if (ffn_mid) {
            const int nblk_f = fl >> 5;
            const float * fm = ffn_mid + (size_t) t * fl;
            int8_t * qsh = aq_sh + (size_t) t * fl;
            float  * ssh = as_sh + (size_t) t * nblk_f;
            for (int blk = qsub; blk < nblk_f; blk += 6) {
                const float v = fm[(blk << 5) + lane32];
                const float am = nc_amax32(fabsf(v));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                int iv = __float2int_rn(v * id);
                qsh[(blk << 5) + lane32] = (int8_t)(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
                if (lane32 == 0) ssh[blk] = d;
            }
        }
    }
}

// B10. Batched T-token MXFP4 MoE UP (blockIdx.y = t in 0..T-1)
//      Grid: <<<dim3((fl / 32) * n_used, T), 256>>>
__global__ __launch_bounds__(256, 6) void k_nc_ver_moe_up_mxfp4(
        const int8_t * __restrict__ aq_lat, const float * __restrict__ as_lat,
        const uint8_t * __restrict__ up_v, const uint8_t * __restrict__ up_s,
        const int32_t * __restrict__ exp_ids,
        int8_t * __restrict__ aq_mid, float * __restrict__ as_mid,
        int moe_latent, int fl, int n_used) {
    __shared__ int8_t s_aq[768];
    __shared__ float  s_as[24], s_val[32];
    const int t = blockIdx.y, tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int nblk_lat = moe_latent >> 5, nblk_f = fl >> 5;
    const int8_t * aqt = aq_lat + (size_t) t * moe_latent;
    const float  * ast = as_lat + (size_t) t * nblk_lat;
    if (tid < (moe_latent >> 2)) ((uint32_t *) s_aq)[tid] = ((const uint32_t *) aqt)[tid];
    if (tid < nblk_lat) s_as[tid] = ast[tid];
    __syncthreads();
    const int ek = blockIdx.x / nblk_f;
    const int blk = blockIdx.x - ek * nblk_f;
    const int eid = exp_ids[(size_t) t * n_used + ek];
    const int n_base = blk * 32;
    const size_t base_r = (size_t) eid * fl + n_base;
    const size_t row_v_stride = (size_t) (moe_latent >> 1);
    int4 a0 = make_int4(0,0,0,0), a1 = make_int4(0,0,0,0); float ad = 0.0f;
    if (lane32 < nblk_lat) { const int4 * aq = (const int4 *) s_aq; a0 = aq[lane32*2+0]; a1 = aq[lane32*2+1]; ad = s_as[lane32]; }
    #pragma unroll
    for (int r2 = 0; r2 < 4; r2 += 2) {
        const int i0 = r2 * 8 + sub, i1 = (r2 + 1) * 8 + sub;
        uint4 wv0 = make_uint4(0,0,0,0), wv1 = make_uint4(0,0,0,0); uint8_t ws0 = 0, ws1 = 0;
        if (lane32 < nblk_lat) {
            wv0 = qz_gp((const uint4 *) (up_v + (base_r + i0) * row_v_stride))[lane32];
            ws0 = qz_gp(up_s + (base_r + i0) * nblk_lat)[lane32];
            wv1 = qz_gp((const uint4 *) (up_v + (base_r + i1) * row_v_stride))[lane32];
            ws1 = qz_gp(up_s + (base_r + i1) * nblk_lat)[lane32];
        }
        float s0 = (lane32 < nblk_lat) ? nc_mxfp4_dot32(wv0, ws0, a0, a1, ad) : 0.0f;
        float s1 = (lane32 < nblk_lat) ? nc_mxfp4_dot32(wv1, ws1, a0, a1, ad) : 0.0f;
        s0 = nc_wsum32(s0); s1 = nc_wsum32(s1);
        if (lane32 == 0) {
            s_val[i0] = (s0 > 0.0f) ? nc_relu_sqr_clamp16(s0) : 0.0f;
            s_val[i1] = (s1 > 0.0f) ? nc_relu_sqr_clamp16(s1) : 0.0f;
        }
    }
    __syncthreads();
    if (sub == 0) {
        const float v = s_val[lane32];
        const float amax = nc_amax32(fabsf(v));
        const float d = amax / 127.0f, id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int iv = __float2int_rn(v * id);
        iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
        const size_t q_off = (size_t) ((size_t) t * n_used + ek) * fl + n_base;
        aq_mid[q_off + lane32] = (int8_t) iv;
        if (lane32 == 0) as_mid[q_off >> 5] = d;
    }
}

// B11. Batched T-token MXFP4 MoE DOWN (32-wave/CU high-occupancy LDS s_aq + optional WRITE_SPLITS deterministic 0-atomicAdd output!)
//      Grid: <<<dim3((moe_latent / 8) * 5, T), 256>>>
template <bool WRITE_SPLITS = false>
__global__ __launch_bounds__(256, 8) void k_nc_ver_moe_dn_mxfp4(
        const int8_t * __restrict__ aq_mid, const float * __restrict__ as_mid,
        const uint8_t * __restrict__ dn_v, const uint8_t * __restrict__ dn_s,
        const int32_t * __restrict__ exp_ids, const float * __restrict__ exp_wts,
        float * __restrict__ routed, int fl, int moe_latent, int n_used) {
    __shared__ int8_t  s_aq[2][1024];
    __shared__ float   s_as[2][32];
    __shared__ int32_t s_id[2];
    __shared__ float   s_wt[2];
    const int t = blockIdx.y, tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int n_rb = moe_latent >> 3;
    const int split = blockIdx.x / n_rb;
    const int rb = blockIdx.x - split * n_rb;
    const int ek_start = split * 2;
    const int ek_cnt = min(2, n_used - ek_start);
    const int nblk_f = fl >> 5;
    if (tid < ek_cnt) {
        s_id[tid] = exp_ids[(size_t) t * n_used + ek_start + tid];
        s_wt[tid] = exp_wts[(size_t) t * n_used + ek_start + tid];
    }
    const int q_words = (ek_cnt * fl) >> 2;
    const uint32_t * src_q = (const uint32_t *) (aq_mid + ((size_t) t * n_used + ek_start) * fl);
    uint32_t * dst_q = (uint32_t *) &s_aq[0][0];
    for (int i = tid; i < q_words; i += 256) dst_q[i] = src_q[i];
    const int s_cnt = ek_cnt * nblk_f;
    const float * src_s = as_mid + ((size_t) t * n_used + ek_start) * nblk_f;
    float * dst_s = &s_as[0][0];
    for (int i = tid; i < s_cnt; i += 256) dst_s[i] = src_s[i];
    __syncthreads();
    const int r = rb * 8 + sub;
    if (r >= moe_latent) return;
    const size_t row_v_stride = (size_t) (fl >> 1);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (k >= ek_cnt) break;
        const size_t w_row = (size_t) s_id[k] * moe_latent + r;
        const uint4 * wv_p = qz_gp((const uint4 *) (dn_v + w_row * row_v_stride));
        const uint8_t * ws_p = qz_gp(dn_s + w_row * nblk_f);
        const int4 * aq_p = (const int4 *) s_aq[k];
        float s = 0.0f;
        for (int b = lane32; b < nblk_f; b += 32)
            s += nc_mxfp4_dot32(wv_p[b], ws_p[b], aq_p[b * 2 + 0], aq_p[b * 2 + 1], s_as[k][b]);
        acc = __builtin_fmaf(s_wt[k], s, acc);
    }
    acc = nc_wsum32(acc);
    if (lane32 == 0) {
        if constexpr (WRITE_SPLITS) routed[((size_t) t * 5 + split) * moe_latent + r] = acc;
        else                        atomicAdd(routed + (size_t) t * moe_latent + r, acc);
    }
}

// B11b. Fused Batched T-token Mixer P2P AR + HC Write + ffn_norm Q8 (bid < T) || Pre-Shortcut Router + lat_dn Q8 GEMV (bid >= T, RPB=6)!
//       Hides 153 MB/card of rtr_qv + lat_dn_qv across 54..58 idle CUs during all 39 mixer 2-hop PCIe P2P barriers!
//       Grid: <<<T + (n_exp + moe_latent + 5) / 6, 384>>>
template <int T>
__global__ __launch_bounds__(384, 2) void k_nc_ver_ar_mix_rtr_lat_q8(
        const float * __restrict__ upd,
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_w,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int D, const uint32_t * __restrict__ base_d, uint32_t seq_off,
        const float * __restrict__ ffn_hc_w, const float * __restrict__ ffn_norm_w,
        float rms_eps,
        int8_t * __restrict__ aq_cur_out, float * __restrict__ as_cur_out,
        const int8_t * __restrict__ aq_sh, const float * __restrict__ as_sh,
        const int8_t * __restrict__ rtr_qv, const __half * __restrict__ rtr_qs,
        const int8_t * __restrict__ lat_dn_qv, const __half * __restrict__ lat_dn_qs,
        float * __restrict__ router_lg, float * __restrict__ latent,
        int n_exp, int moe_latent) {
    __shared__ union {
        float sm0[6];
        struct {
            int4  aq[T <= 4 ? T : 1][T <= 4 ? 192 : 1];
            float as[T <= 4 ? T : 1][T <= 4 ? 96 : 1];
        } sh;
    } smem;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if ((int) blockIdx.x < T) {
        const int t = blockIdx.x;
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int foff = t * 8;
        const int n8 = D >> 3;
        const int o = t * n8 + tid;
        const float4 * b4 = (const float4 *) upd;
        const uint4 * mi0 = (const uint4 *) my_in0;
        const uint4 * mi1 = (const uint4 *) my_in1;
        uint4 * p1 = (uint4 *) p1_in0;
        uint4 * p2 = (uint4 *) p2_in1;
        float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
        if (tid < n8) {
            a0 = b4[o * 2 + 0]; a1 = b4[o * 2 + 1];
            p1[o] = nc_pack8_bf16(a0, a1);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        if (tid < n8) {
            nc_add8_bf16(a0, a1, mi0[o]);
            p2[o] = nc_pack8_bf16(a0, a1);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p2_f1 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();

        const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
        const float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2];
        const float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5];
        const float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8];
        const float fw0 = ffn_hc_w[0], fw1 = ffn_hc_w[1], fw2 = ffn_hc_w[2];
        float4 * s0 = (float4 *) (streams + (size_t) (t * 3 + 0) * D);
        float4 * s1 = (float4 *) (streams + (size_t) (t * 3 + 1) * D);
        float4 * s2 = (float4 *) (streams + (size_t) (t * 3 + 2) * D);
        float4 v0a = make_float4(0,0,0,0), v0b = make_float4(0,0,0,0);
        float ss0 = 0.0f;
        if (tid < n8) {
            nc_add8_bf16(a0, a1, mi1[o]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d4 = tid * 2 + j;
                const float4 uv = (j == 0) ? a0 : a1;
                const float4 x0 = s0[d4], x1 = s1[d4], x2 = s2[d4];
                const float4 y0 = make_float4(m00*x0.x + m01*x1.x + m02*x2.x + w0*uv.x, m00*x0.y + m01*x1.y + m02*x2.y + w0*uv.y,
                                              m00*x0.z + m01*x1.z + m02*x2.z + w0*uv.z, m00*x0.w + m01*x1.w + m02*x2.w + w0*uv.w);
                const float4 y1 = make_float4(m10*x0.x + m11*x1.x + m12*x2.x + w1*uv.x, m10*x0.y + m11*x1.y + m12*x2.y + w1*uv.y,
                                              m10*x0.z + m11*x1.z + m12*x2.z + w1*uv.z, m10*x0.w + m11*x1.w + m12*x2.w + w1*uv.w);
                const float4 y2 = make_float4(m20*x0.x + m21*x1.x + m22*x2.x + w2*uv.x, m20*x0.y + m21*x1.y + m22*x2.y + w2*uv.y,
                                              m20*x0.z + m21*x1.z + m22*x2.z + w2*uv.z, m20*x0.w + m21*x1.w + m22*x2.w + w2*uv.w);
                s0[d4] = y0; s1[d4] = y1; s2[d4] = y2;
                const float4 v0 = make_float4(fw0*y0.x + fw1*y1.x + fw2*y2.x, fw0*y0.y + fw1*y1.y + fw2*y2.y,
                                              fw0*y0.z + fw1*y1.z + fw2*y2.z, fw0*y0.w + fw1*y1.w + fw2*y2.w);
                if (j == 0) v0a = v0; else v0b = v0;
                ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
            }
        }
        ss0 = nc_wsum64(ss0);
        if (lane == 0) smem.sm0[wave] = ss0;
        __syncthreads();
        const float inv0 = rsqrtf((smem.sm0[0] + smem.sm0[1] + smem.sm0[2] + smem.sm0[3] + smem.sm0[4] + smem.sm0[5]) / (float) D + rms_eps);
        if (tid < n8) {
            const float4 * nw0 = (const float4 *) ffn_norm_w;
            const float4 wa0 = nw0[tid * 2 + 0], wa1 = nw0[tid * 2 + 1];
            v0a = make_float4(v0a.x*inv0*wa0.x, v0a.y*inv0*wa0.y, v0a.z*inv0*wa0.z, v0a.w*inv0*wa0.w);
            v0b = make_float4(v0b.x*inv0*wa1.x, v0b.y*inv0*wa1.y, v0b.z*inv0*wa1.z, v0b.w*inv0*wa1.w);
            float am = fmaxf(fmaxf(fmaxf(fabsf(v0a.x), fabsf(v0a.y)), fmaxf(fabsf(v0a.z), fabsf(v0a.w))),
                             fmaxf(fmaxf(fabsf(v0b.x), fabsf(v0b.y)), fmaxf(fabsf(v0b.z), fabsf(v0b.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            ((uint2 *) (aq_cur_out + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(v0a, id), (uint32_t) nc_q8_pack4(v0b, id));
            if ((tid & 3) == 0) as_cur_out[(size_t) t * (D >> 5) + (tid >> 2)] = d;
        }
    } else {
        const int n16 = D >> 4, nblk = D >> 5;
        if constexpr (T <= 4) {
            for (int idx = tid; idx < T * n16; idx += 384) {
                const int t = idx / n16, i = idx - t * n16;
                smem.sh.aq[t][i] = ((const int4 *) (aq_sh + (size_t) t * D))[i];
            }
            for (int idx = tid; idx < T * nblk; idx += 384) {
                const int t = idx / nblk, b = idx - t * nblk;
                smem.sh.as[t][b] = as_sh[(size_t) t * nblk + b];
            }
            __syncthreads();
        }
        const int r = ((int) blockIdx.x - T) * 6 + wave;
        if (r >= n_exp + moe_latent) return;
        const bool is_rtr = (r < n_exp);
        const int lr = is_rtr ? r : (r - n_exp);
        const int stride = is_rtr ? n_exp : moe_latent;
        const int4 * w4 = qz_gp((const int4 *) ((is_rtr ? rtr_qv : lat_dn_qv) + (size_t) lr * D));
        const __half * qsr = qz_gp((is_rtr ? rtr_qs : lat_dn_qs) + (size_t) lr * nblk);
        float * dst = is_rtr ? router_lg : latent;
        float sum[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = 0.0f;
        #pragma unroll 3
        for (int i = lane; i < n16; i += 64) {
            const int b = i >> 1;
            const int4 wv = w4[i];
            const float ws = __half2float(qsr[b]);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                if constexpr (T <= 4) {
                    sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(smem.sh.aq[t][i], wv), smem.sh.as[t][b] * ws, sum[t]);
                } else {
                    const int4 av = ((const int4 *) (aq_sh + (size_t) t * D))[i];
                    sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as_sh[(size_t) t * nblk + b] * ws, sum[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = nc_wsum64(sum[t]);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) dst[(size_t) t * stride + lr] = sum[t];
        }
    }
}

// B11c. Fused Batched T-token MoE Router + Latent Q8 (bid < T) || Shared Expert UP Q8 + ReLU^2 + Direct per-32 Q8 Quant (bid >= T)!
//       Eliminates ffn_mid HBM round-trips and hides router_topk behind 8x LDS-cached sh_up_qv across all 39 MoE layers!
//       Grid: <<<T + (fl / 32), 256>>>
template <int T, bool ZERO_ROUTED = false>
__global__ __launch_bounds__(256, T <= 4 ? 4 : 3) void k_nc_ver_shup_rtr_q8(
        const float * __restrict__ router_lg, const float * __restrict__ bias,
        const float * __restrict__ latent,
        int32_t * __restrict__ exp_ids, float * __restrict__ exp_wts,
        int8_t * __restrict__ aq_lat, float * __restrict__ as_lat,
        float * __restrict__ routed,
        int n_exp, int n_used, int moe_latent,
        float expert_scale, int expert_norm, int bias_on_logits,
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ sh_up_qv, const __half * __restrict__ sh_up_qs,
        int8_t * __restrict__ aq_sh_mid, float * __restrict__ as_sh_mid,
        int D, int fl) {
    __shared__ union {
        struct {
            uint32_t pk[512];
            float pr[512], topp[16];
            int32_t topi[16];
        } rtr;
        struct {
            int4  aq[T <= 4 ? T : 1][T <= 4 ? 192 : 1];
            float as[T <= 4 ? T : 1][T <= 4 ? 96 : 1];
            float val[T][32];
        } sh;
    } smem;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    if ((int) blockIdx.x < T) {
        const int t = blockIdx.x;
        const float * rlg = router_lg + (size_t) t * n_exp;
        const float * lat = latent + (size_t) t * moe_latent;
        for (int e = tid; e < 512; e += 256) {
            if (e < n_exp) {
                const float lg = rlg[e];
                const float p = nc_sigmoid(lg);
                const float b = bias ? bias[e] : 0.0f;
                smem.rtr.pk[e] = nc_dg_pack_si32(bias_on_logits ? (lg + b) : (p + b), e);
                smem.rtr.pr[e] = p;
            } else { smem.rtr.pk[e] = 0u; smem.rtr.pr[e] = 0.0f; }
        }
        if constexpr (ZERO_ROUTED) {
            float * rtd = routed + (size_t) t * moe_latent;
            for (int d = tid; d < moe_latent; d += 256) rtd[d] = 0.0f;
        }
        __syncthreads();
        if (wave == 0) {
            uint32_t m0 = smem.rtr.pk[lane],       m1 = smem.rtr.pk[lane + 64],  m2 = smem.rtr.pk[lane + 128], m3 = smem.rtr.pk[lane + 192];
            uint32_t m4 = smem.rtr.pk[lane + 256], m5 = smem.rtr.pk[lane + 320], m6 = smem.rtr.pk[lane + 384], m7 = smem.rtr.pk[lane + 448];
            for (int k = 0; k < n_used; ++k) {
                uint32_t best = max(max(max(m0, m1), max(m2, m3)), max(max(m4, m5), max(m6, m7)));
                uint32_t w = nc_dg_wmax64_u32(best);
                if (m0 == w) m0 = 0u; else if (m1 == w) m1 = 0u; else if (m2 == w) m2 = 0u; else if (m3 == w) m3 = 0u;
                else if (m4 == w) m4 = 0u; else if (m5 == w) m5 = 0u; else if (m6 == w) m6 = 0u; else if (m7 == w) m7 = 0u;
                if (lane == 0) { int idx = (int)((~w) & 511u); smem.rtr.topi[k] = idx; smem.rtr.topp[k] = smem.rtr.pr[idx]; }
            }
            if (lane == 0) {
                float psum = 0.0f;
                for (int k = 0; k < n_used; ++k) psum += smem.rtr.topp[k];
                const float inv = (expert_norm && psum > 1e-20f) ? (expert_scale / psum) : expert_scale;
                int32_t * id_dst = exp_ids + (size_t) t * n_used;
                float   * wt_dst = exp_wts + (size_t) t * n_used;
                for (int k = 0; k < n_used; ++k) { id_dst[k] = smem.rtr.topi[k]; wt_dst[k] = smem.rtr.topp[k] * inv; }
            }
        } else {
            const int nblk = moe_latent >> 5, qsub = sub - 2;
            int8_t * qdst = aq_lat + (size_t) t * moe_latent;
            float  * sdst = as_lat + (size_t) t * nblk;
            for (int blk = qsub; blk < nblk; blk += 6) {
                const float v = lat[(blk << 5) + lane32];
                const float am = nc_amax32(fabsf(v));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                int iv = __float2int_rn(v * id);
                qdst[(blk << 5) + lane32] = (int8_t)(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
                if (lane32 == 0) sdst[blk] = d;
            }
        }
    } else {
        const int blk = (int) blockIdx.x - T;
        const int n_base = blk * 32;
        if (n_base >= fl) return;
        const int n16 = D >> 4, nblk = D >> 5;
        if constexpr (T <= 4) {
            for (int idx = tid; idx < T * n16; idx += 256) {
                const int t = idx / n16, i = idx - t * n16;
                smem.sh.aq[t][i] = ((const int4 *) (aq_cur + (size_t) t * D))[i];
            }
            for (int idx = tid; idx < T * nblk; idx += 256) {
                const int t = idx / nblk, b = idx - t * nblk;
                smem.sh.as[t][b] = as_cur[(size_t) t * nblk + b];
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = n_base + j * 4 + wave;
            float sum[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) sum[t] = 0.0f;
            if (r < fl) {
                const int4 * w4 = qz_gp((const int4 *) (sh_up_qv + (size_t) r * D));
                const __half * qsr = qz_gp(sh_up_qs + (size_t) r * nblk);
                #pragma unroll 3
                for (int i = lane; i < n16; i += 64) {
                    const int b = i >> 1;
                    const int4 wv = w4[i];
                    const float ws = __half2float(qsr[b]);
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        if constexpr (T <= 4) {
                            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(smem.sh.aq[t][i], wv), smem.sh.as[t][b] * ws, sum[t]);
                        } else {
                            const int4 av = ((const int4 *) (aq_cur + (size_t) t * D))[i];
                            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as_cur[(size_t) t * nblk + b] * ws, sum[t]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const float s = nc_wsum64(sum[t]);
                if (lane == 0) smem.sh.val[t][j * 4 + wave] = (r < fl && s > 0.0f) ? nc_relu_sqr_clamp16(s) : 0.0f;
            }
        }
        __syncthreads();
        for (int t = sub; t < T; t += 8) {
            const float v = smem.sh.val[t][lane32];
            const float am = nc_amax32(fabsf(v));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv = __float2int_rn(v * id);
            if (n_base + lane32 < fl)
                aq_sh_mid[(size_t) t * fl + n_base + lane32] = (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
            if (lane32 == 0)
                as_sh_mid[(size_t) t * (fl >> 5) + blk] = d;
        }
    }
}

// B11d. Zero-LDS, Zero-__syncthreads(), 2-Expert-Prefetched, Zero-atomicAdd Deterministic Batched T-token MXFP4 MoE DOWN!
//       Grid: <<<dim3((moe_latent / 8) * SPLITS, T), 256>>>
template <int SPLITS = 5, bool WRITE_SPLITS = true>
__global__ __launch_bounds__(256, 4) void k_nc_ver_moe_dn_mxfp4_v2(
        const int8_t * __restrict__ aq_mid, const float * __restrict__ as_mid,
        const uint8_t * __restrict__ dn_v, const uint8_t * __restrict__ dn_s,
        const int32_t * __restrict__ exp_ids, const float * __restrict__ exp_wts,
        float * __restrict__ routed, int fl, int moe_latent, int n_used) {
    const int t = blockIdx.y, tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int n_rb = moe_latent >> 3;
    const int split = (SPLITS > 1) ? (blockIdx.x / n_rb) : 0;
    const int rb = (SPLITS > 1) ? (blockIdx.x - split * n_rb) : blockIdx.x;
    const int r = rb * 8 + sub;
    if (r >= moe_latent) return;
    const int per = (n_used + SPLITS - 1) / SPLITS;
    const int k0 = split * per;
    const int k1 = min(n_used, k0 + per);
    const int nblk_f = fl >> 5;
    const size_t row_v_stride = (size_t) (fl >> 1);
    const int32_t * eids = exp_ids + (size_t) t * n_used;
    const float   * ewts = exp_wts + (size_t) t * n_used;
    const int8_t  * aqt  = aq_mid  + (size_t) t * n_used * fl;
    const float   * ast  = as_mid  + (size_t) t * n_used * nblk_f;
    float acc = 0.0f;
    int k = k0;
    for (; k + 1 < k1; k += 2) {
        const int eid0 = eids[k], eid1 = eids[k + 1];
        const float wt0 = ewts[k], wt1 = ewts[k + 1];
        const size_t wr0 = (size_t) eid0 * moe_latent + r;
        const size_t wr1 = (size_t) eid1 * moe_latent + r;
        const uint4 wv0 = qz_gp((const uint4 *) (dn_v + wr0 * row_v_stride))[lane32];
        const uint8_t ws0 = qz_gp(dn_s + wr0 * nblk_f)[lane32];
        const uint4 wv1 = qz_gp((const uint4 *) (dn_v + wr1 * row_v_stride))[lane32];
        const uint8_t ws1 = qz_gp(dn_s + wr1 * nblk_f)[lane32];
        const int4 * aq0 = (const int4 *) (aqt + (size_t) k * fl);
        const int4 * aq1 = (const int4 *) (aqt + (size_t) (k + 1) * fl);
        const float as0 = ast[(size_t) k * nblk_f + lane32];
        const float as1 = ast[(size_t) (k + 1) * nblk_f + lane32];
        acc = __builtin_fmaf(wt0, nc_mxfp4_dot32(wv0, ws0, aq0[lane32 * 2 + 0], aq0[lane32 * 2 + 1], as0), acc);
        acc = __builtin_fmaf(wt1, nc_mxfp4_dot32(wv1, ws1, aq1[lane32 * 2 + 0], aq1[lane32 * 2 + 1], as1), acc);
    }
    if (k < k1) {
        const int eid0 = eids[k];
        const float wt0 = ewts[k];
        const size_t wr0 = (size_t) eid0 * moe_latent + r;
        const uint4 wv0 = qz_gp((const uint4 *) (dn_v + wr0 * row_v_stride))[lane32];
        const uint8_t ws0 = qz_gp(dn_s + wr0 * nblk_f)[lane32];
        const int4 * aq0 = (const int4 *) (aqt + (size_t) k * fl);
        const float as0 = ast[(size_t) k * nblk_f + lane32];
        acc = __builtin_fmaf(wt0, nc_mxfp4_dot32(wv0, ws0, aq0[lane32 * 2 + 0], aq0[lane32 * 2 + 1], as0), acc);
    }
    acc = nc_wsum32(acc);
    if (lane32 == 0) {
        if constexpr (SPLITS == 1)       routed[(size_t) t * moe_latent + r] = acc;
        else if constexpr (WRITE_SPLITS) routed[((size_t) t * SPLITS + split) * moe_latent + r] = acc;
        else                             atomicAdd(routed + (size_t) t * moe_latent + r, acc);
    }
}

// B12. Unified Single-Stream Fused ar_r[T][768] (bid < T) || shexp_dn[T][D] Q8_0 or Q4_0 (bid >= T)!
//      When N_SPLITS > 1, deterministically sums N_SPLITS disjoint MoE-down split rows before BF16 P2P AR!
//      Grid: <<<T + (USE_Q4 ? (D + 7) / 8 : (D + 3) / 4), 256>>>
template <int T, bool USE_Q4 = false, int N_SPLITS = 1>
__global__ __launch_bounds__(256, T == 1 ? 6 : (T <= 8 ? 4 : 3)) void k_nc_ver_ar_r_shexp_dn(
        const float * __restrict__ routed, const float * __restrict__ norm_w,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int moe_latent, float rms_eps, const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int8_t * __restrict__ aq_lat_out, float * __restrict__ as_lat_out,
        const int8_t * __restrict__ aq_sh, const float * __restrict__ as_sh,
        const void * __restrict__ wv_ptr, const __half * __restrict__ qs,
        float * __restrict__ upd, int fl, int D) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if ((int) blockIdx.x < T) {
        const int t = blockIdx.x;
        const int foff = t * 8;
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int n8 = moe_latent >> 3; // 96
        const int o = t * n8 + tid;
        const float4 * b4 = (const float4 *) routed;
        const uint4 * mi0 = (const uint4 *) my_in0;
        const uint4 * mi1 = (const uint4 *) my_in1;
        uint4 * p1 = (uint4 *) p1_in0;
        uint4 * p2 = (uint4 *) p2_in1;
        float4 r0 = make_float4(0,0,0,0), r1 = make_float4(0,0,0,0);
        if (tid < n8) {
            if constexpr (N_SPLITS > 1) {
                const size_t b0 = (size_t) (t * N_SPLITS) * n8 + tid;
                r0 = b4[b0 * 2 + 0]; r1 = b4[b0 * 2 + 1];
                #pragma unroll
                for (int s = 1; s < N_SPLITS; ++s) {
                    const size_t bs = (size_t) (t * N_SPLITS + s) * n8 + tid;
                    const float4 s0 = b4[bs * 2 + 0], s1 = b4[bs * 2 + 1];
                    r0.x += s0.x; r0.y += s0.y; r0.z += s0.z; r0.w += s0.w;
                    r1.x += s1.x; r1.y += s1.y; r1.z += s1.z; r1.w += s1.w;
                }
            } else {
                r0 = b4[o * 2 + 0]; r1 = b4[o * 2 + 1];
            }
            p1[o] = nc_pack8_bf16(r0, r1);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        if (tid < n8) {
            nc_add8_bf16(r0, r1, mi0[o]);
            p2[o] = nc_pack8_bf16(r0, r1);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p2_f1 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        __shared__ float sm[4];
        const float4 * nw4 = (const float4 *) norm_w;
        float ss = 0.0f;
        if (tid < n8) {
            nc_add8_bf16(r0, r1, mi1[o]);
            ss = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w
               + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;
        }
        ss = nc_wsum64(ss);
        if (lane == 0) sm[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float) moe_latent + rms_eps);
        if (tid < n8) {
            const float4 w0 = nw4[tid*2+0], w1 = nw4[tid*2+1];
            float4 va = make_float4(r0.x*inv*w0.x, r0.y*inv*w0.y, r0.z*inv*w0.z, r0.w*inv*w0.w);
            float4 vb = make_float4(r1.x*inv*w1.x, r1.y*inv*w1.y, r1.z*inv*w1.z, r1.w*inv*w1.w);
            float am = fmaxf(fmaxf(fmaxf(fabsf(va.x), fabsf(va.y)), fmaxf(fabsf(va.z), fabsf(va.w))),
                             fmaxf(fmaxf(fabsf(vb.x), fabsf(vb.y)), fmaxf(fabsf(vb.z), fabsf(vb.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            ((uint2 *) (aq_lat_out + (size_t) t * moe_latent))[tid] = make_uint2((uint32_t) nc_q8_pack4(va, id), (uint32_t) nc_q8_pack4(vb, id));
            if ((tid & 3) == 0) as_lat_out[(size_t) t * (moe_latent >> 5) + (tid >> 2)] = d;
        }
    } else if constexpr (USE_Q4) {
        const int sub = tid >> 5, lane32 = tid & 31;
        const int r = (blockIdx.x - T) * 8 + sub;
        if (r >= D) return;
        const int nblk = fl >> 5;
        const uint8_t * q4v = (const uint8_t *) wv_ptr;
        const uint4 * w4 = qz_gp((const uint4 *) (q4v + (size_t) r * (fl >> 1)));
        const __half * qsr = qz_gp(qs + (size_t) r * nblk);
        float sum[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = 0.0f;
        #pragma unroll 3
        for (int b = lane32; b < nblk; b += 32) {
            const uint4 wv = w4[b];
            const float ws = __half2float(qsr[b]);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 * a4 = (const int4 *) (aq_sh + (size_t) t * fl);
                const int4 a0 = a4[b * 2 + 0], a1 = a4[b * 2 + 1];
                const int32_t d = nc_dg_q4_dot32_i32(a0, a1, wv, nc_dg_q4_sub8(a0, a1));
                sum[t] = __builtin_fmaf((float) d, as_sh[(size_t) t * nblk + b] * ws, sum[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = nc_wsum32(sum[t]);
        if (lane32 == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) upd[(size_t) t * D + r] = sum[t];
        }
    } else {
        const int r = (blockIdx.x - T) * 4 + wave;
        if (r >= D) return;
        const int n16 = fl >> 4, nblk = fl >> 5;
        const int8_t * qv = (const int8_t *) wv_ptr;
        const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) r * fl));
        const __half * qsr = qz_gp(qs + (size_t) r * nblk);
        float sum[T];
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = 0.0f;
        #pragma unroll 2
        for (int i = lane; i < n16; i += 64) {
            const int b = i >> 1;
            const int4 wv = w4[i];
            const float ws = __half2float(qsr[b]);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 av = ((const int4 *) (aq_sh + (size_t) t * fl))[i];
                sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as_sh[(size_t) t * nblk + b] * ws, sum[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) sum[t] = nc_wsum64(sum[t]);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; ++t) upd[(size_t) t * D + r] = sum[t];
        }
    }
}

// B13. Batched T-token Pre-Quantized Q8_0 LM Head + Block Argmax (reads output weights ONCE for all T tokens!)
//      Grid: <<<(valid_vocab + 31) / 32, 256>>>
template <int T>
__global__ __launch_bounds__(256, (T <= 4 ? 4 : (T <= 6 ? 3 : 2))) void k_nc_ver_lm_head_q8_preq_argmax(
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ blk_v, int32_t * __restrict__ blk_i,
        int D, int valid_vocab, int vocab_off, int n_blk) {
    __shared__ int4  s_aq[T <= 8 ? T : 1][192];
    __shared__ float s_as[T <= 8 ? T : 1][96];
    __shared__ float sv[T][4];
    __shared__ int32_t si[T][4];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int r_base = blockIdx.x * 32;
    const int n16 = D >> 4, nblk = D >> 5;
    if constexpr (T <= 8) {
        if (D <= 3072) {
            for (int idx = tid; idx < T * n16; idx += 256) {
                const int t = idx / n16, i = idx - t * n16;
                s_aq[t][i] = ((const int4 *) (aq_cur + (size_t) t * D))[i];
            }
            for (int idx = tid; idx < T * nblk; idx += 256) {
                const int t = idx / nblk, b = idx - t * nblk;
                s_as[t][b] = as_cur[(size_t) t * nblk + b];
            }
            __syncthreads();
        }
    }
    float bv[T]; int32_t bi[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) { bv[t] = -1e30f; bi[t] = 0; }
    for (int r = wave; r < 32; r += 4) {
        const int row = r_base + r;
        if (row < valid_vocab) {
            const int4 * w4 = qz_gp((const int4 *) (qv + (size_t) row * D));
            const __half * qsr = qz_gp(qs + (size_t) row * nblk);
            float sum[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) sum[t] = 0.0f;
            if constexpr (T <= 8) {
                if (D <= 3072) {
                    #pragma unroll 3
                    for (int i = lane; i < n16; i += 64) {
                        const int b = i >> 1;
                        const int4 wv = w4[i];
                        const float ws = __half2float(qsr[b]);
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(s_aq[t][i], wv), s_as[t][b] * ws, sum[t]);
                        }
                    }
                } else {
                    #pragma unroll 3
                    for (int i = lane; i < n16; i += 64) {
                        const int b = i >> 1;
                        const int4 wv = w4[i];
                        const float ws = __half2float(qsr[b]);
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int4 av = ((const int4 *) (aq_cur + (size_t) t * D))[i];
                            sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as_cur[(size_t) t * nblk + b] * ws, sum[t]);
                        }
                    }
                }
            } else {
                #pragma unroll 3
                for (int i = lane; i < n16; i += 64) {
                    const int b = i >> 1;
                    const int4 wv = w4[i];
                    const float ws = __half2float(qsr[b]);
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const int4 av = ((const int4 *) (aq_cur + (size_t) t * D))[i];
                        sum[t] = __builtin_fmaf((float) nc_dg_sdot4_16(av, wv), as_cur[(size_t) t * nblk + b] * ws, sum[t]);
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float s = nc_wsum64(sum[t]);
                if (lane == 0 && (s > bv[t] || (s == bv[t] && row < bi[t]))) { bv[t] = s; bi[t] = row; }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < T; ++t) { sv[t][wave] = bv[t]; si[t][wave] = bi[t]; }
    }
    __syncthreads();
    if (tid < T) {
        const int t = tid;
        float gv = sv[t][0]; int32_t gi = si[t][0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[t][w] > gv || (sv[t][w] == gv && si[t][w] < gi)) { gv = sv[t][w]; gi = si[t][w]; }
        }
        blk_v[(size_t) t * n_blk + blockIdx.x] = gv;
        blk_i[(size_t) t * n_blk + blockIdx.x] = gi + vocab_off;
    }
}

// B14. Batched T-token Argmax Reduce: <<<T, 256>>>
template <int T>
__global__ __launch_bounds__(256) void k_nc_ver_argmax_reduce(
        const float * __restrict__ blk_v, const int32_t * __restrict__ blk_i, int n_blk,
        float * __restrict__ out_v, int32_t * __restrict__ out_i) {
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    const int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float * bv = blk_v + (size_t) t * n_blk;
    const int32_t * bi = blk_i + (size_t) t * n_blk;
    float best_v = -1e30f; int32_t best_i = 0;
    for (int i = tid; i < n_blk; i += 256) {
        float v = bv[i]; int32_t idx = bi[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 64);
        int32_t oi = __shfl_xor(best_i, off, 64);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[wave] = best_v; si[wave] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float gv = sv[0]; int32_t gi = si[0];
        for (int w = 1; w < 4; ++w) if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) { gv = sv[w]; gi = si[w]; }
        out_v[t] = gv; out_i[t] = gi;
    }
}

// B15. Fast 1-launch GDP state + conv_hist snapshot rollback for all 36 GDP layers (~0.015 ms!)
//      Grid: <<<n_recr * 8, 256>>>
__global__ __launch_bounds__(256) void k_nc_gdp_restore_snap(
        float * const * __restrict__ ssm_st_ptrs,
        float * const * __restrict__ snap_st_ptrs,
        float * const * __restrict__ conv_hist_ptrs,
        float * const * __restrict__ snap_ch_ptrs,
        int n_recr, int slot, int st_f4, int ch_f4) {
    const int il = blockIdx.x >> 3;
    const int sub = blockIdx.x & 7;
    if (il >= n_recr) return;
    const int tid = threadIdx.x;
    float4 * dst_s = (float4 *) ssm_st_ptrs[il];
    const float4 * src_s = (const float4 *) (snap_st_ptrs[il] + (size_t) slot * st_f4 * 4);
    for (int i = sub * 256 + tid; i < st_f4; i += 8 * 256) dst_s[i] = src_s[i];
    if (sub == 0) {
        float4 * dst_c = (float4 *) conv_hist_ptrs[il];
        const float4 * src_c = (const float4 *) (snap_ch_ptrs[il] + (size_t) slot * ch_f4 * 4);
        for (int i = tid; i < ch_f4; i += 256) dst_c[i] = src_c[i];
    }
}

// A4. Prefill helper: unnormalized hc_head_read(streams[m][3][D]) -> out[m][D]
//     Grid: <<<m, 256>>>
__global__ __launch_bounds__(256) void k_nc_hc_read_raw(
        const float * __restrict__ streams, const float * __restrict__ hc_w,
        float * __restrict__ out, int D, int m) {
    const int row = blockIdx.x;
    if (row >= m) return;
    const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
    const float4 * s0 = (const float4 *) (streams + (size_t) (row * 3 + 0) * D);
    const float4 * s1 = (const float4 *) (streams + (size_t) (row * 3 + 1) * D);
    const float4 * s2 = (const float4 *) (streams + (size_t) (row * 3 + 2) * D);
    float4 * dst = (float4 *) (out + (size_t) row * D);
    const int D4 = D >> 2;
    for (int d = threadIdx.x; d < D4; d += 256) {
        const float4 x0 = s0[d], x1 = s1[d], x2 = s2[d];
        dst[d] = make_float4(w0*x0.x + w1*x1.x + w2*x2.x, w0*x0.y + w1*x1.y + w2*x2.y,
                             w0*x0.z + w1*x1.z + w2*x2.z, w0*x0.w + w1*x1.w + w2*x2.w);
    }
}

// A5. Prefill helper: concat(RMSNorm(emb[toks[row]], enorm), RMSNorm(h_in[row], hnorm)) -> FP16 out[m][2*D]
//     Grid: <<<m, 256>>>
__global__ __launch_bounds__(256) void k_nc_mtp_eh_concat_f16(
        const uint16_t * __restrict__ tok_embd, const int32_t * __restrict__ toks,
        const float * __restrict__ h_in,
        const float * __restrict__ enorm, const float * __restrict__ hnorm,
        __half * __restrict__ out_f16, int D, float rms_eps, int m,
        const float * __restrict__ img_embd = nullptr,
        const int32_t * __restrict__ irow = nullptr) {
    __shared__ float sm_e[4], sm_h[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int ir = irow ? irow[row] : -1;
    const float * isrc = (ir >= 0 && img_embd) ? (img_embd + (size_t) ir * D) : nullptr;
    const int tok = toks[row];
    const uint16_t * esrc = tok_embd + (size_t) tok * D;
    const float * hsrc = h_in + (size_t) row * D;
    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float ev = isrc ? isrc[d] : nc_bf16_to_f32(esrc[d]), hv = hsrc[d];
        sse += ev * ev; ssh += hv * hv;
    }
    sse = nc_wsum64(sse); ssh = nc_wsum64(ssh);
    if (lane == 0) { sm_e[wave] = sse; sm_h[wave] = ssh; }
    __syncthreads();
    const float inve = rsqrtf((sm_e[0] + sm_e[1] + sm_e[2] + sm_e[3]) / (float) D + rms_eps);
    const float invh = rsqrtf((sm_h[0] + sm_h[1] + sm_h[2] + sm_h[3]) / (float) D + rms_eps);
    __half * dst = out_f16 + (size_t) row * (2 * D);
    for (int d = tid; d < D; d += 256) {
        const float ev = isrc ? isrc[d] : nc_bf16_to_f32(esrc[d]);
        dst[d]     = __float2half_rn(ev * inve * enorm[d]);
        dst[D + d] = __float2half_rn(hsrc[d] * invh * hnorm[d]);
    }
}

// A6. Prefill Q8_0 helper: concat(RMSNorm(emb[toks[row]], enorm), RMSNorm(h_in[row], hnorm)) -> Q8_0 (out_q8[m][2*D], out_qs[m][2*D/32])
//     Grid: <<<m, 256>>> (8 sub-warps of 32 threads -> 1 block of 32 per sub-warp iteration!)
__global__ __launch_bounds__(256) void k_nc_mtp_eh_concat_q8(
        const uint16_t * __restrict__ tok_embd, const int32_t * __restrict__ toks,
        const float * __restrict__ h_in,
        const float * __restrict__ enorm, const float * __restrict__ hnorm,
        int8_t * __restrict__ out_q8, float * __restrict__ out_qs,
        int D, float rms_eps, int m,
        const float * __restrict__ img_embd = nullptr,
        const int32_t * __restrict__ irow = nullptr) {
    __shared__ float sm_e[4], sm_h[4];
    const int row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    const int ir = irow ? irow[row] : -1;
    const float * isrc = (ir >= 0 && img_embd) ? (img_embd + (size_t) ir * D) : nullptr;
    const int tok = toks[row];
    const uint16_t * esrc = tok_embd + (size_t) tok * D;
    const float * hsrc = h_in + (size_t) row * D;
    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float ev = isrc ? isrc[d] : nc_bf16_to_f32(esrc[d]), hv = hsrc[d];
        sse += ev * ev; ssh += hv * hv;
    }
    sse = nc_wsum64(sse); ssh = nc_wsum64(ssh);
    if (lane == 0) { sm_e[wave] = sse; sm_h[wave] = ssh; }
    __syncthreads();
    const float inve = rsqrtf((sm_e[0] + sm_e[1] + sm_e[2] + sm_e[3]) / (float) D + rms_eps);
    const float invh = rsqrtf((sm_h[0] + sm_h[1] + sm_h[2] + sm_h[3]) / (float) D + rms_eps);
    const int nblk = D >> 5;
    int8_t * dq = out_q8 + (size_t) row * (2 * D);
    float * ds = out_qs + (size_t) row * (2 * nblk);
    for (int b = sub; b < nblk; b += 8) {
        const int d = (b << 5) + lane32;
        const float ev = (isrc ? isrc[d] : nc_bf16_to_f32(esrc[d])) * inve * enorm[d];
        const float ame = nc_amax32(fabsf(ev));
        const float ide = ame > 0.0f ? (127.0f / ame) : 0.0f;
        int ive = __float2int_rn(ev * ide);
        ive = ive < -127 ? -127 : (ive > 127 ? 127 : ive);
        dq[d] = (int8_t) ive;
        if (lane32 == 0) ds[b] = ame / 127.0f;

        const float hv = hsrc[d] * invh * hnorm[d];
        const float amh = nc_amax32(fabsf(hv));
        const float idh = amh > 0.0f ? (127.0f / amh) : 0.0f;
        int ivh = __float2int_rn(hv * idh);
        ivh = ivh < -127 ? -127 : (ivh > 127 ? 127 : ivh);
        dq[D + d] = (int8_t) ivh;
        if (lane32 == 0) ds[nblk + b] = amh / 127.0f;
    }
}

// ============================================================================
// PART C: Continuous Multi-Stream Batched Decode Kernels (B = 2..4 streams)
// ============================================================================

// C2. Per-stream paged KV store for B independent streams (pos_off = 0 for trunk, -1 for MTP blk.40)
//     Grid: <<<B, 256>>>
__global__ __launch_bounds__(256) void k_nc_batch_kv_store(
        const float * __restrict__ K, const float * __restrict__ V, const float * __restrict__ IK,
        __half * __restrict__ ikc,
        int8_t * __restrict__ ikc_q8, float * __restrict__ ikc_qs,
        int8_t * __restrict__ kc_q8,  float * __restrict__ kc_qs,
        int8_t * __restrict__ vc_q8,  float * __restrict__ vc_qs,
        const int32_t * __restrict__ pos_arr,
        const int32_t * const * __restrict__ ptab_arr,
        int pos_off, int kv_rank, int kv_tp) {
    __shared__ float s_amk[4], s_amv[4], s_ami[2];
    const int row = blockIdx.x;
    const int gp = pos_arr[row] + pos_off;
    if (gp < 0) return;
    if (kv_tp > 1 && (gp % kv_tp) != kv_rank) return;
    const int p = nc_kv_phys(ptab_arr[row], (kv_tp > 1) ? (gp / kv_tp) : gp, kv_tp);
    const int tid = threadIdx.x;
    const float kv = K[(size_t) row * 256 + tid];
    const float vv = V[(size_t) row * 256 + tid];
    float amk = fabsf(kv), amv = fabsf(vv);
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        amk = fmaxf(amk, __shfl_xor(amk, off, 64));
        amv = fmaxf(amv, __shfl_xor(amv, off, 64));
    }
    if ((tid & 63) == 0) { s_amk[tid >> 6] = amk; s_amv[tid >> 6] = amv; }
    __syncthreads();
    const float gmk = fmaxf(fmaxf(s_amk[0], s_amk[1]), fmaxf(s_amk[2], s_amk[3]));
    const float gmv = fmaxf(fmaxf(s_amv[0], s_amv[1]), fmaxf(s_amv[2], s_amv[3]));
    const float idk = gmk > 0.0f ? (127.0f / gmk) : 0.0f;
    const float idv = gmv > 0.0f ? (127.0f / gmv) : 0.0f;
    int ik = __float2int_rn(kv * idk); ik = ik < -127 ? -127 : (ik > 127 ? 127 : ik);
    int iv = __float2int_rn(vv * idv); iv = iv < -127 ? -127 : (iv > 127 ? 127 : iv);
    kc_q8[(size_t) p * 256 + tid] = (int8_t) ik;
    vc_q8[(size_t) p * 256 + tid] = (int8_t) iv;
    if (tid == 0) { kc_qs[p] = gmk / 127.0f; vc_qs[p] = gmv / 127.0f; }
    if (IK && ikc && ikc_q8 && ikc_qs) {
        const int d = tid;
        float v = 0.0f;
        if (d < 128) {
            v = IK[(size_t) row * 128 + d];
            ikc[(size_t) p * 128 + d] = __float2half_rn(v);
            float am = fabsf(v);
            am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
            am = fmaxf(am, __shfl_xor(am, 4, 64)); am = fmaxf(am, __shfl_xor(am, 8, 64));
            am = fmaxf(am, __shfl_xor(am, 16, 64)); am = fmaxf(am, __shfl_xor(am, 32, 64));
            if ((d & 63) == 0) s_ami[d >> 6] = am;
        }
        __syncthreads();
        if (d < 128) {
            const float am = fmaxf(s_ami[0], s_ami[1]);
            const float sc = am / 127.0f;
            const float id = am > 0.0f ? (127.0f / am) : 0.0f;
            int iv2 = __float2int_rn(v * id);
            ikc_q8[(size_t) p * 128 + d] = (int8_t) (iv2 < -127 ? -127 : (iv2 > 127 ? 127 : iv2));
            if (d == 0) ikc_qs[p] = sc;
        }
    }
}

// C4. Scatter K.mtp_h[B][D] into per-slot b_mtp_h[s][D]
//     Grid: <<<B, 256>>>
__global__ __launch_bounds__(256) void k_nc_batch_scatter_mtp_h(
        const float * __restrict__ src, float * const * __restrict__ dst_ptrs, int D) {
    const int t = blockIdx.x, D4 = D >> 2;
    const float4 * s4 = (const float4 *) (src + (size_t) t * D);
    float4 * d4 = (float4 *) dst_ptrs[t];
    for (int i = threadIdx.x; i < D4; i += 256) d4[i] = s4[i];
}

// C5. Batched GDP state + conv_hist snapshot rollback for B streams (skips streams with snap_slot < 0)
//     Grid: <<<dim3(n_recr * 8, B), 256>>>
__global__ __launch_bounds__(256) void k_nc_batch_gdp_restore_snap(
        float * const * __restrict__ recr_ptrs,
        float * const * __restrict__ snap_st_ptrs,
        float * const * __restrict__ snap_ch_ptrs,
        const int32_t * __restrict__ snap_slots,
        int n_recr, int st_f4, int ch_f4) {
    const int s = blockIdx.y;
    const int slot = snap_slots[s];
    if (slot < 0) return;
    const int il = blockIdx.x >> 3;
    const int sub = blockIdx.x & 7;
    if (il >= n_recr) return;
    const int tid = threadIdx.x;
    const size_t st_elems = (size_t) st_f4 * 4;
    const size_t ch_elems = (size_t) ch_f4 * 4;
    float * slab = recr_ptrs[s] + (size_t) il * (st_elems + ch_elems);
    float4 * dst_s = (float4 *) slab;
    const float4 * src_s = (const float4 *) (snap_st_ptrs[il] + (size_t) slot * st_elems);
    for (int i = sub * 256 + tid; i < st_f4; i += 8 * 256) dst_s[i] = src_s[i];
    if (sub == 0) {
        float4 * dst_c = (float4 *) (slab + st_elems);
        const float4 * src_c = (const float4 *) (snap_ch_ptrs[il] + (size_t) slot * ch_elems);
        for (int i = tid; i < ch_f4; i += 256) dst_c[i] = src_c[i];
    }
}

// C6. Commit accepted K.mtp_h[(s * T + k_last[s]) * D] into per-slot b_mtp_h[slots[s]]
//     Grid: <<<B, 256>>>
__global__ __launch_bounds__(256) void k_nc_batch_commit_mtp_h(
        const float * __restrict__ src, float * const * __restrict__ dst_ptrs,
        const int32_t * __restrict__ k_last_arr, int T, int D) {
    const int s = blockIdx.x, D4 = D >> 2;
    const int row = s * T + k_last_arr[s];
    const float4 * s4 = (const float4 *) (src + (size_t) row * D);
    float4 * d4 = (float4 *) dst_ptrs[s];
    for (int i = threadIdx.x; i < D4; i += 256) d4[i] = s4[i];
}

// C7. Zero-host-sync 4-card P2P Batched Argmax All-Reduce + auto-advance for chaining EAGLE-3 drafts on-device!
//     Uses am_in slots [20 + (aseq & 1) * 4 + s] and am_flag slots [20 + (aseq & 1)] (isolated from solo [0..3] and dec [16..17]).
//     Grid: <<<1, 64>>> (single wavefront -> 0 block-scheduling races on meta_d auto-advance!)
template <int B>
__global__ __launch_bounds__(64) void k_nc_batch_p2p_argmax(
        const float * __restrict__ my_v,
        const int32_t * __restrict__ my_i,
        const uint2 * __restrict__ my_in0, const uint2 * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0, const uint32_t * __restrict__ my_f1,
        uint2 * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint2 * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int32_t * __restrict__ meta_d,
        int32_t * __restrict__ toks_d,
        int32_t * __restrict__ draft_toks_d,
        int32_t * __restrict__ b_pos_d) {
    const int s = threadIdx.x;
    const uint32_t aseq = (uint32_t) meta_d[4];
    const int d_out = meta_d[3];
    const int T = meta_d[5];
    const int sl_bit = (int) (aseq & 1u);
    const int sl_base = 20 + sl_bit * 4;
    const int sl_flag = 20 + sl_bit;
    float bv = -1e30f;
    int32_t bi = 0;
    if (s < B) {
        bv = my_v[s];
        bi = my_i[s];
        p1_in0[sl_base + s] = make_uint2(__float_as_uint(bv), (uint32_t) bi);
    }
    __threadfence_system();
    __syncthreads();
    if (s == 0) {
        __hip_atomic_store(p1_f0 + sl_flag, aseq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f0 + sl_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < aseq)
            __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    if (s < B) {
        const uint2 pv = my_in0[sl_base + s];
        const float fv = __uint_as_float(pv.x);
        const int32_t fi = (int32_t) pv.y;
        if (fv > bv || (fv == bv && fi < bi)) { bv = fv; bi = fi; }
        p2_in1[sl_base + s] = make_uint2(__float_as_uint(bv), (uint32_t) bi);
    }
    __threadfence_system();
    __syncthreads();
    if (s == 0) {
        __hip_atomic_store(p2_f1 + sl_flag, aseq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(my_f1 + sl_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < aseq)
            __builtin_amdgcn_s_sleep(0);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    if (s < B) {
        const uint2 pv = my_in1[sl_base + s];
        const float fv = __uint_as_float(pv.x);
        const int32_t fi = (int32_t) pv.y;
        if (fv > bv || (fv == bv && fi < bi)) { bv = fv; bi = fi; }
        toks_d[s] = bi;
        draft_toks_d[s * T + d_out] = bi;
        b_pos_d[s] = b_pos_d[s] + 1;
    }
    if (s == 0) {
        meta_d[2] = (int32_t) ((uint32_t) meta_d[2] + 8u);
        meta_d[3] = d_out + 1;
        meta_d[4] = (int32_t) (aseq + 1u);
    }
}

// ============================================================================
// Phase 4: 0-Spill Bank-Free + W-Prefetched Chunked-LDS Q8_0 Kernels (N >= 6)
// ============================================================================

// P4-1. Bank-Free + W-Prefetched B32-V2 Chunked-LDS Q8_0 Small-M GEMM (16 rows/block at RN=2)
//       Grid: <<<(N + 8 * RN - 1) / (8 * RN), 256>>>
template <int T, int RN = 2, bool ACC = false, bool ACT = false>
__global__ __launch_bounds__(256, (RN * T <= 16) ? 4 : 3) void k_nc_ver_b32v2_q8(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ dst, int K, int N, int aq_stride = 0, int aq_off = 0) {
    if (aq_stride == 0) aq_stride = K;
    constexpr int RPB = 8 * RN;

    __shared__ int32_t sA[T][8][32];
    __shared__ float   sS[T][32];

    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int r0 = blockIdx.x * RPB + sub * RN;
    const int nblk = K >> 5;
    const int s_stride = aq_stride >> 5, s_off = aq_off >> 5;

    float acc[RN][T];
    #pragma unroll
    for (int ri = 0; ri < RN; ++ri)
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[ri][t] = 0.0f;

    const int4 * w_ptr[RN];
    const __half * s_ptr[RN];
    #pragma unroll
    for (int ri = 0; ri < RN; ++ri) {
        const int rr = min(r0 + ri, N - 1);
        w_ptr[ri] = qz_gp((const int4 *) (qv + (size_t) rr * K));
        s_ptr[ri] = qz_gp(qs + (size_t) rr * nblk);
    }

    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int blks_rem = min(32, nblk - kb0);
        for (int idx = tid; idx < T * blks_rem; idx += 256) {
            const int t = idx / blks_rem, b = idx - t * blks_rem;
            const int4 * ap = (const int4 *) (aq + (size_t) t * aq_stride + aq_off);
            const int4 a0 = ap[(kb0 + b) * 2 + 0], a1 = ap[(kb0 + b) * 2 + 1];
            sA[t][0][b] = a0.x; sA[t][1][b] = a0.y; sA[t][2][b] = a0.z; sA[t][3][b] = a0.w;
            sA[t][4][b] = a1.x; sA[t][5][b] = a1.y; sA[t][6][b] = a1.z; sA[t][7][b] = a1.w;
            sS[t][b] = as[(size_t) t * s_stride + s_off + kb0 + b];
        }
        const int b = kb0 + lane32;
        int4 w0[RN], w1[RN]; float ws[RN];
        if (b < nblk) {
            #pragma unroll
            for (int ri = 0; ri < RN; ++ri) {
                w0[ri] = w_ptr[ri][b * 2 + 0];
                w1[ri] = w_ptr[ri][b * 2 + 1];
                ws[ri] = __half2float(s_ptr[ri][b]);
            }
        }
        __syncthreads();
        if (b < nblk) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const int32_t a0 = sA[t][0][lane32], a1 = sA[t][1][lane32], a2 = sA[t][2][lane32], a3 = sA[t][3][lane32];
                const int32_t a4 = sA[t][4][lane32], a5 = sA[t][5][lane32], a6 = sA[t][6][lane32], a7 = sA[t][7][lane32];
                const float sa = sS[t][lane32];
                #pragma unroll
                for (int ri = 0; ri < RN; ++ri) {
                    int32_t isum = 0;
                    isum = __builtin_amdgcn_sdot4(a0, w0[ri].x, isum, false);
                    isum = __builtin_amdgcn_sdot4(a1, w0[ri].y, isum, false);
                    isum = __builtin_amdgcn_sdot4(a2, w0[ri].z, isum, false);
                    isum = __builtin_amdgcn_sdot4(a3, w0[ri].w, isum, false);
                    isum = __builtin_amdgcn_sdot4(a4, w1[ri].x, isum, false);
                    isum = __builtin_amdgcn_sdot4(a5, w1[ri].y, isum, false);
                    isum = __builtin_amdgcn_sdot4(a6, w1[ri].z, isum, false);
                    isum = __builtin_amdgcn_sdot4(a7, w1[ri].w, isum, false);
                    acc[ri][t] = __builtin_fmaf((float) isum, sa * ws[ri], acc[ri][t]);
                }
            }
        }
        if (kb0 + 32 < nblk) __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < RN; ++ri) {
        const int r = r0 + ri;
        if (r < N) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = nc_wsum32(acc[ri][t]);
                if (lane32 == 0) {
                    if constexpr (ACT) v = (v > 0.0f) ? nc_relu_sqr_clamp16(v) : 0.0f;
                    if constexpr (ACC) dst[(size_t) t * N + r] += v;
                    else               dst[(size_t) t * N + r]  = v;
                }
            }
        }
    }
}

// P4-2. Bank-Free + W-Prefetched B32-V2 GDP Input Projection (N >= 6)
//       Grid: <<<(n_raw + 8 * RN - 1) / (8 * RN), 256>>>
template <int T, int RN = 2>
__global__ __launch_bounds__(256, (RN * T <= 16) ? 4 : 3) void k_nc_ver_gdp_in_q8_b32v2(
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs, int D,
        float * __restrict__ q_buf, int nq, float * __restrict__ k_buf, int nk,
        float * __restrict__ v_buf, int nv, float * __restrict__ g_buf, int ng,
        float * __restrict__ ssm_g, int n_alpha, float * __restrict__ ssm_b, int n_beta) {
    constexpr int RPB = 8 * RN;

    __shared__ int32_t sA[T][8][32];
    __shared__ float   sS[T][32];

    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int n_raw = nq + nk + nv + ng + n_alpha + n_beta;
    const int r0 = blockIdx.x * RPB + sub * RN;
    const int nblk = D >> 5;

    float acc[RN][T];
    #pragma unroll
    for (int ri = 0; ri < RN; ++ri)
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[ri][t] = 0.0f;

    const int4 * w_ptr[RN];
    const __half * s_ptr[RN];
    #pragma unroll
    for (int ri = 0; ri < RN; ++ri) {
        const int rr = min(r0 + ri, n_raw - 1);
        w_ptr[ri] = qz_gp((const int4 *) (qv + (size_t) rr * D));
        s_ptr[ri] = qz_gp(qs + (size_t) rr * nblk);
    }

    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int blks_rem = min(32, nblk - kb0);
        for (int idx = tid; idx < T * blks_rem; idx += 256) {
            const int t = idx / blks_rem, b = idx - t * blks_rem;
            const int4 * ap = (const int4 *) (aq_cur + (size_t) t * D);
            const int4 a0 = ap[(kb0 + b) * 2 + 0], a1 = ap[(kb0 + b) * 2 + 1];
            sA[t][0][b] = a0.x; sA[t][1][b] = a0.y; sA[t][2][b] = a0.z; sA[t][3][b] = a0.w;
            sA[t][4][b] = a1.x; sA[t][5][b] = a1.y; sA[t][6][b] = a1.z; sA[t][7][b] = a1.w;
            sS[t][b] = as_cur[(size_t) t * nblk + kb0 + b];
        }
        const int b = kb0 + lane32;
        int4 w0[RN], w1[RN]; float ws[RN];
        if (b < nblk) {
            #pragma unroll
            for (int ri = 0; ri < RN; ++ri) {
                w0[ri] = w_ptr[ri][b * 2 + 0];
                w1[ri] = w_ptr[ri][b * 2 + 1];
                ws[ri] = __half2float(s_ptr[ri][b]);
            }
        }
        __syncthreads();
        if (b < nblk) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const int32_t a0 = sA[t][0][lane32], a1 = sA[t][1][lane32], a2 = sA[t][2][lane32], a3 = sA[t][3][lane32];
                const int32_t a4 = sA[t][4][lane32], a5 = sA[t][5][lane32], a6 = sA[t][6][lane32], a7 = sA[t][7][lane32];
                const float sa = sS[t][lane32];
                #pragma unroll
                for (int ri = 0; ri < RN; ++ri) {
                    int32_t isum = 0;
                    isum = __builtin_amdgcn_sdot4(a0, w0[ri].x, isum, false);
                    isum = __builtin_amdgcn_sdot4(a1, w0[ri].y, isum, false);
                    isum = __builtin_amdgcn_sdot4(a2, w0[ri].z, isum, false);
                    isum = __builtin_amdgcn_sdot4(a3, w0[ri].w, isum, false);
                    isum = __builtin_amdgcn_sdot4(a4, w1[ri].x, isum, false);
                    isum = __builtin_amdgcn_sdot4(a5, w1[ri].y, isum, false);
                    isum = __builtin_amdgcn_sdot4(a6, w1[ri].z, isum, false);
                    isum = __builtin_amdgcn_sdot4(a7, w1[ri].w, isum, false);
                    acc[ri][t] = __builtin_fmaf((float) isum, sa * ws[ri], acc[ri][t]);
                }
            }
        }
        if (kb0 + 32 < nblk) __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < RN; ++ri) {
        const int r = r0 + ri;
        if (r < n_raw) {
            float * dst_ptr = nullptr; int dst_stride = 0, dst_off = 0;
            if (lane32 == 0) {
                int o = r;
                if (o < nq) { dst_ptr = q_buf; dst_stride = nq; dst_off = o; }
                else if ((o -= nq) < nk) { dst_ptr = k_buf; dst_stride = nk; dst_off = o; }
                else if ((o -= nk) < nv) { dst_ptr = v_buf; dst_stride = nv; dst_off = o; }
                else if ((o -= nv) < ng) { dst_ptr = g_buf; dst_stride = ng; dst_off = o; }
                else if ((o -= ng) < n_alpha) { dst_ptr = ssm_g; dst_stride = n_alpha; dst_off = o; }
                else { o -= n_alpha; dst_ptr = ssm_b; dst_stride = n_beta; dst_off = o; }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = nc_wsum32(acc[ri][t]);
                if (lane32 == 0) dst_ptr[(size_t) t * dst_stride + dst_off] = v;
            }
        }
    }
}

// P4-3. Bank-Free + W-Prefetched B32-V2 Attention QKV+IK Projection (N >= 6)
//       Grid: <<<(nq + nk + nv + n_ik + 8 * RN - 1) / (8 * RN), 256>>>
template <int T, int RN = 2>
__global__ __launch_bounds__(256, (RN * T <= 16) ? 4 : 3) void k_nc_ver_att_qkv_q8_b32v2(
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur, int D,
        const int8_t * __restrict__ wq_qv, const __half * __restrict__ wq_qs, float * __restrict__ q_buf, int nq,
        const int8_t * __restrict__ wk_qv, const __half * __restrict__ wk_qs, float * __restrict__ k_buf, int nk,
        const int8_t * __restrict__ wv_qv, const __half * __restrict__ wv_qs, float * __restrict__ v_buf, int nv,
        const int8_t * __restrict__ ik_qv, const __half * __restrict__ ik_qs, float * __restrict__ idx_k, int n_ik) {
    constexpr int RPB = 8 * RN;

    __shared__ int32_t sA[T][8][32];
    __shared__ float   sS[T][32];

    const int tid = threadIdx.x, sub = tid >> 5, lane32 = tid & 31;
    const int n_tot = nq + nk + nv + n_ik;
    const int r0 = blockIdx.x * RPB + sub * RN;
    const int nblk = D >> 5;

    float acc[RN][T];
    #pragma unroll
    for (int ri = 0; ri < RN; ++ri)
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[ri][t] = 0.0f;

    const int4 * w_ptr[RN];
    const __half * s_ptr[RN];
    #pragma unroll
    for (int ri = 0; ri < RN; ++ri) {
        const int rr = min(r0 + ri, n_tot - 1);
        const int8_t * qv; const __half * qs; int lr;
        int o = rr;
        if (o < nq) { qv = wq_qv; qs = wq_qs; lr = o; }
        else if ((o -= nq) < nk) { qv = wk_qv; qs = wk_qs; lr = o; }
        else if ((o -= nk) < nv) { qv = wv_qv; qs = wv_qs; lr = o; }
        else { o -= nv; qv = ik_qv; qs = ik_qs; lr = o; }
        w_ptr[ri] = qz_gp((const int4 *) (qv + (size_t) lr * D));
        s_ptr[ri] = qz_gp(qs + (size_t) lr * nblk);
    }

    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int blks_rem = min(32, nblk - kb0);
        for (int idx = tid; idx < T * blks_rem; idx += 256) {
            const int t = idx / blks_rem, b = idx - t * blks_rem;
            const int4 * ap = (const int4 *) (aq_cur + (size_t) t * D);
            const int4 a0 = ap[(kb0 + b) * 2 + 0], a1 = ap[(kb0 + b) * 2 + 1];
            sA[t][0][b] = a0.x; sA[t][1][b] = a0.y; sA[t][2][b] = a0.z; sA[t][3][b] = a0.w;
            sA[t][4][b] = a1.x; sA[t][5][b] = a1.y; sA[t][6][b] = a1.z; sA[t][7][b] = a1.w;
            sS[t][b] = as_cur[(size_t) t * nblk + kb0 + b];
        }
        const int b = kb0 + lane32;
        int4 w0[RN], w1[RN]; float ws[RN];
        if (b < nblk) {
            #pragma unroll
            for (int ri = 0; ri < RN; ++ri) {
                w0[ri] = w_ptr[ri][b * 2 + 0];
                w1[ri] = w_ptr[ri][b * 2 + 1];
                ws[ri] = __half2float(s_ptr[ri][b]);
            }
        }
        __syncthreads();
        if (b < nblk) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const int32_t a0 = sA[t][0][lane32], a1 = sA[t][1][lane32], a2 = sA[t][2][lane32], a3 = sA[t][3][lane32];
                const int32_t a4 = sA[t][4][lane32], a5 = sA[t][5][lane32], a6 = sA[t][6][lane32], a7 = sA[t][7][lane32];
                const float sa = sS[t][lane32];
                #pragma unroll
                for (int ri = 0; ri < RN; ++ri) {
                    int32_t isum = 0;
                    isum = __builtin_amdgcn_sdot4(a0, w0[ri].x, isum, false);
                    isum = __builtin_amdgcn_sdot4(a1, w0[ri].y, isum, false);
                    isum = __builtin_amdgcn_sdot4(a2, w0[ri].z, isum, false);
                    isum = __builtin_amdgcn_sdot4(a3, w0[ri].w, isum, false);
                    isum = __builtin_amdgcn_sdot4(a4, w1[ri].x, isum, false);
                    isum = __builtin_amdgcn_sdot4(a5, w1[ri].y, isum, false);
                    isum = __builtin_amdgcn_sdot4(a6, w1[ri].z, isum, false);
                    isum = __builtin_amdgcn_sdot4(a7, w1[ri].w, isum, false);
                    acc[ri][t] = __builtin_fmaf((float) isum, sa * ws[ri], acc[ri][t]);
                }
            }
        }
        if (kb0 + 32 < nblk) __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < RN; ++ri) {
        const int r = r0 + ri;
        if (r < n_tot) {
            float * dst_ptr = nullptr; int dst_stride = 0, dst_off = 0;
            if (lane32 == 0) {
                int o = r;
                if (o < nq) { dst_ptr = q_buf; dst_stride = nq; dst_off = o; }
                else if ((o -= nq) < nk) { dst_ptr = k_buf; dst_stride = nk; dst_off = o; }
                else if ((o -= nk) < nv) { dst_ptr = v_buf; dst_stride = nv; dst_off = o; }
                else { o -= nv; dst_ptr = idx_k; dst_stride = n_ik; dst_off = o; }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = nc_wsum32(acc[ri][t]);
                if (lane32 == 0) dst_ptr[(size_t) t * dst_stride + dst_off] = v;
            }
        }
    }
}

// P4-4. Fused MoE Router + Latent Q8 (bid < T) || B32-V2 Shared Expert UP + ReLU^2 -> ffn_mid (bid >= T, N >= 6)
//       Followed by tiny L2-resident k_nc_quant_q8(ffn_mid -> aq_sh_mid, as_sh_mid) for exact 32-elem Q8_0 groups.
//       Grid: <<<T + (fl + 8 * RN - 1) / (8 * RN), 256>>>
template <int T, bool ZERO_ROUTED = false, int RN = 2>
__global__ __launch_bounds__(256, (RN * T <= 16) ? 4 : 3) void k_nc_ver_shup_rtr_q8_b32v2(
        const float * __restrict__ router_lg, const float * __restrict__ bias,
        const float * __restrict__ latent,
        int32_t * __restrict__ exp_ids, float * __restrict__ exp_wts,
        int8_t * __restrict__ aq_lat, float * __restrict__ as_lat,
        float * __restrict__ routed,
        int n_exp, int n_used, int moe_latent,
        float expert_scale, int expert_norm, int bias_on_logits,
        const int8_t * __restrict__ aq_cur, const float * __restrict__ as_cur,
        const int8_t * __restrict__ sh_up_qv, const __half * __restrict__ sh_up_qs,
        float * __restrict__ ffn_mid, int D, int fl) {
    constexpr int RPB = 8 * RN;
    __shared__ union {
        struct {
            uint32_t pk[512];
            float pr[512], topp[16];
            int32_t topi[16];
        } rtr;
        struct {
            int32_t sA[T][8][32];
            float   sS[T][32];
        } sh;
    } smem;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int sub = tid >> 5, lane32 = tid & 31;
    if ((int) blockIdx.x < T) {
        const int t = blockIdx.x;
        const float * rlg = router_lg + (size_t) t * n_exp;
        const float * lat = latent + (size_t) t * moe_latent;
        for (int e = tid; e < 512; e += 256) {
            if (e < n_exp) {
                const float lg = rlg[e];
                const float p = nc_sigmoid(lg);
                const float b = bias ? bias[e] : 0.0f;
                smem.rtr.pk[e] = nc_dg_pack_si32(bias_on_logits ? (lg + b) : (p + b), e);
                smem.rtr.pr[e] = p;
            } else { smem.rtr.pk[e] = 0u; smem.rtr.pr[e] = 0.0f; }
        }
        if constexpr (ZERO_ROUTED) {
            float * rtd = routed + (size_t) t * moe_latent;
            for (int d = tid; d < moe_latent; d += 256) rtd[d] = 0.0f;
        }
        __syncthreads();
        if (wave == 0) {
            uint32_t m0 = smem.rtr.pk[lane],       m1 = smem.rtr.pk[lane + 64],  m2 = smem.rtr.pk[lane + 128], m3 = smem.rtr.pk[lane + 192];
            uint32_t m4 = smem.rtr.pk[lane + 256], m5 = smem.rtr.pk[lane + 320], m6 = smem.rtr.pk[lane + 384], m7 = smem.rtr.pk[lane + 448];
            for (int k = 0; k < n_used; ++k) {
                uint32_t best = max(max(max(m0, m1), max(m2, m3)), max(max(m4, m5), max(m6, m7)));
                uint32_t w = nc_dg_wmax64_u32(best);
                if (m0 == w) m0 = 0u; else if (m1 == w) m1 = 0u; else if (m2 == w) m2 = 0u; else if (m3 == w) m3 = 0u;
                else if (m4 == w) m4 = 0u; else if (m5 == w) m5 = 0u; else if (m6 == w) m6 = 0u; else if (m7 == w) m7 = 0u;
                if (lane == 0) { int idx = (int)((~w) & 511u); smem.rtr.topi[k] = idx; smem.rtr.topp[k] = smem.rtr.pr[idx]; }
            }
            if (lane == 0) {
                float psum = 0.0f;
                for (int k = 0; k < n_used; ++k) psum += smem.rtr.topp[k];
                const float inv = (expert_norm && psum > 1e-20f) ? (expert_scale / psum) : expert_scale;
                int32_t * id_dst = exp_ids + (size_t) t * n_used;
                float   * wt_dst = exp_wts + (size_t) t * n_used;
                for (int k = 0; k < n_used; ++k) { id_dst[k] = smem.rtr.topi[k]; wt_dst[k] = smem.rtr.topp[k] * inv; }
            }
        } else {
            const int nblk = moe_latent >> 5, qsub = sub - 2;
            int8_t * qdst = aq_lat + (size_t) t * moe_latent;
            float  * sdst = as_lat + (size_t) t * nblk;
            for (int blk = qsub; blk < nblk; blk += 6) {
                const float v = lat[(blk << 5) + lane32];
                const float am = nc_amax32(fabsf(v));
                const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
                int iv = __float2int_rn(v * id);
                qdst[(blk << 5) + lane32] = (int8_t)(iv < -127 ? -127 : (iv > 127 ? 127 : iv));
                if (lane32 == 0) sdst[blk] = d;
            }
        }
    } else {
        const int r0 = ((int) blockIdx.x - T) * RPB + sub * RN;
        const int nblk = D >> 5;

        float acc[RN][T];
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri)
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[ri][t] = 0.0f;

        const int4 * w_ptr[RN];
        const __half * s_ptr[RN];
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int rr = min(r0 + ri, fl - 1);
            w_ptr[ri] = qz_gp((const int4 *) (sh_up_qv + (size_t) rr * D));
            s_ptr[ri] = qz_gp(sh_up_qs + (size_t) rr * nblk);
        }

        for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
            const int blks_rem = min(32, nblk - kb0);
            for (int idx = tid; idx < T * blks_rem; idx += 256) {
                const int t = idx / blks_rem, b = idx - t * blks_rem;
                const int4 * ap = (const int4 *) (aq_cur + (size_t) t * D);
                const int4 a0 = ap[(kb0 + b) * 2 + 0], a1 = ap[(kb0 + b) * 2 + 1];
                smem.sh.sA[t][0][b] = a0.x; smem.sh.sA[t][1][b] = a0.y; smem.sh.sA[t][2][b] = a0.z; smem.sh.sA[t][3][b] = a0.w;
                smem.sh.sA[t][4][b] = a1.x; smem.sh.sA[t][5][b] = a1.y; smem.sh.sA[t][6][b] = a1.z; smem.sh.sA[t][7][b] = a1.w;
                smem.sh.sS[t][b] = as_cur[(size_t) t * nblk + kb0 + b];
            }
            const int b = kb0 + lane32;
            int4 w0[RN], w1[RN]; float ws[RN];
            if (b < nblk) {
                #pragma unroll
                for (int ri = 0; ri < RN; ++ri) {
                    w0[ri] = w_ptr[ri][b * 2 + 0];
                    w1[ri] = w_ptr[ri][b * 2 + 1];
                    ws[ri] = __half2float(s_ptr[ri][b]);
                }
            }
            __syncthreads();
            if (b < nblk) {
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int32_t a0 = smem.sh.sA[t][0][lane32], a1 = smem.sh.sA[t][1][lane32];
                    const int32_t a2 = smem.sh.sA[t][2][lane32], a3 = smem.sh.sA[t][3][lane32];
                    const int32_t a4 = smem.sh.sA[t][4][lane32], a5 = smem.sh.sA[t][5][lane32];
                    const int32_t a6 = smem.sh.sA[t][6][lane32], a7 = smem.sh.sA[t][7][lane32];
                    const float sa = smem.sh.sS[t][lane32];
                    #pragma unroll
                    for (int ri = 0; ri < RN; ++ri) {
                        int32_t isum = 0;
                        isum = __builtin_amdgcn_sdot4(a0, w0[ri].x, isum, false);
                        isum = __builtin_amdgcn_sdot4(a1, w0[ri].y, isum, false);
                        isum = __builtin_amdgcn_sdot4(a2, w0[ri].z, isum, false);
                        isum = __builtin_amdgcn_sdot4(a3, w0[ri].w, isum, false);
                        isum = __builtin_amdgcn_sdot4(a4, w1[ri].x, isum, false);
                        isum = __builtin_amdgcn_sdot4(a5, w1[ri].y, isum, false);
                        isum = __builtin_amdgcn_sdot4(a6, w1[ri].z, isum, false);
                        isum = __builtin_amdgcn_sdot4(a7, w1[ri].w, isum, false);
                        acc[ri][t] = __builtin_fmaf((float) isum, sa * ws[ri], acc[ri][t]);
                    }
                }
            }
            if (kb0 + 32 < nblk) __syncthreads();
        }

        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int r = r0 + ri;
            if (r < fl) {
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    float v = nc_wsum32(acc[ri][t]);
                    if (lane32 == 0) ffn_mid[(size_t) t * fl + r] = (v > 0.0f) ? nc_relu_sqr_clamp16(v) : 0.0f;
                }
            }
        }
    }
}

// P4-5. Chunked-LDS K8R2 LM Head + Block Argmax (N >= 6; 128 rows/block, 3.8 KB LDS, 0 spills!)
//       Grid: <<<(valid_vocab + 127) / 128, 256>>>
template <int T, int RN = 2, int IT = 2>
__global__ __launch_bounds__(256, (T <= 6) ? 3 : 2) void k_nc_ver_lm_head_q8_k8r2(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ blk_v, int32_t * __restrict__ blk_i,
        int D, int valid_vocab, int vocab_off, int n_blk) {
    constexpr int KL = 8;
    constexpr int BK_BLKS = 8;
    constexpr int BK_I4 = 16;
    constexpr int ROWS_PER_IT = (256 / KL) * RN;
    constexpr int ROWS_PER_BLK = ROWS_PER_IT * IT;

    __shared__ int4  sA[T][BK_I4];
    __shared__ float sS[T][BK_BLKS];
    __shared__ float sv[T][4];
    __shared__ int32_t si[T][4];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int rg = tid / KL, kl = tid & (KL - 1);
    const int nblk = D >> 5;

    float bv[T]; int32_t bi[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) { bv[t] = -1e30f; bi[t] = 0; }

    for (int it = 0; it < IT; ++it) {
        const int r0 = blockIdx.x * ROWS_PER_BLK + it * ROWS_PER_IT + rg * RN;
        float acc[RN][T];
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri)
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[ri][t] = 0.0f;

        const int4 * w_ptr[RN];
        const __half * s_ptr[RN];
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int rr = min(r0 + ri, valid_vocab - 1);
            w_ptr[ri] = qz_gp((const int4 *) (qv + (size_t) rr * D));
            s_ptr[ri] = qz_gp(qs + (size_t) rr * nblk);
        }

        for (int kb0 = 0; kb0 < nblk; kb0 += BK_BLKS) {
            for (int idx = tid; idx < T * BK_I4; idx += 256) {
                const int t = idx / BK_I4, j = idx - t * BK_I4;
                const int b = kb0 + (j >> 1);
                sA[t][j] = (b < nblk) ? ((const int4 *) (aq + (size_t) t * D))[(kb0 << 1) + j]
                                      : make_int4(0, 0, 0, 0);
            }
            for (int idx = tid; idx < T * BK_BLKS; idx += 256) {
                const int t = idx / BK_BLKS, b = idx - t * BK_BLKS;
                sS[t][b] = (kb0 + b < nblk) ? as[(size_t) t * nblk + kb0 + b] : 0.0f;
            }
            __syncthreads();
            const int b = kb0 + kl;
            if (b < nblk) {
                int4 w0[RN], w1[RN];
                float ws[RN];
                #pragma unroll
                for (int ri = 0; ri < RN; ++ri) {
                    w0[ri] = w_ptr[ri][b * 2 + 0];
                    w1[ri] = w_ptr[ri][b * 2 + 1];
                    ws[ri] = __half2float(s_ptr[ri][b]);
                }
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int4 a0 = sA[t][kl * 2 + 0];
                    const int4 a1 = sA[t][kl * 2 + 1];
                    const float sa = sS[t][kl];
                    #pragma unroll
                    for (int ri = 0; ri < RN; ++ri) {
                        int32_t isum = 0;
                        isum = __builtin_amdgcn_sdot4(a0.x, w0[ri].x, isum, false);
                        isum = __builtin_amdgcn_sdot4(a0.y, w0[ri].y, isum, false);
                        isum = __builtin_amdgcn_sdot4(a0.z, w0[ri].z, isum, false);
                        isum = __builtin_amdgcn_sdot4(a0.w, w0[ri].w, isum, false);
                        isum = __builtin_amdgcn_sdot4(a1.x, w1[ri].x, isum, false);
                        isum = __builtin_amdgcn_sdot4(a1.y, w1[ri].y, isum, false);
                        isum = __builtin_amdgcn_sdot4(a1.z, w1[ri].z, isum, false);
                        isum = __builtin_amdgcn_sdot4(a1.w, w1[ri].w, isum, false);
                        acc[ri][t] = __builtin_fmaf((float) isum, sa * ws[ri], acc[ri][t]);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int r = r0 + ri;
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = acc[ri][t];
                v += __shfl_xor(v, 4, 64);
                v += __shfl_xor(v, 2, 64);
                v += __shfl_xor(v, 1, 64);
                if (kl == 0 && r < valid_vocab) {
                    if (v > bv[t] || (v == bv[t] && r < bi[t])) { bv[t] = v; bi[t] = r; }
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = bv[t]; int32_t idx = bi[t];
        #pragma unroll
        for (int off = 32; off >= 8; off >>= 1) {
            float ov = __shfl_xor(v, off, 64);
            int32_t oi = __shfl_xor(idx, off, 64);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { sv[t][wave] = v; si[t][wave] = idx; }
    }
    __syncthreads();
    if (tid < T) {
        const int t = tid;
        float gv = sv[t][0]; int32_t gi = si[t][0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[t][w] > gv || (sv[t][w] == gv && si[t][w] < gi)) { gv = sv[t][w]; gi = si[t][w]; }
        }
        blk_v[(size_t) t * n_blk + blockIdx.x] = gv;
        blk_i[(size_t) t * n_blk + blockIdx.x] = gi + vocab_off;
    }
}

// P4-6. Fused Mixer P2P AR + HC Write + ffn_norm Q8 (bid < T) || B32-V2 Router + lat_dn GEMV (bid >= T, 24 rows/block, N >= 6)
//       Grid: <<<T + (n_exp + moe_latent + 12 * RN - 1) / (12 * RN), 384>>>
template <int T, int RN = 2>
__global__ __launch_bounds__(384, 2) void k_nc_ver_ar_mix_rtr_lat_q8_b32v2(
        const float * __restrict__ upd,
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_w,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int D, const uint32_t * __restrict__ base_d, uint32_t seq_off,
        const float * __restrict__ ffn_hc_w, const float * __restrict__ ffn_norm_w,
        float rms_eps,
        int8_t * __restrict__ aq_cur_out, float * __restrict__ as_cur_out,
        const int8_t * __restrict__ aq_sh, const float * __restrict__ as_sh,
        const int8_t * __restrict__ rtr_qv, const __half * __restrict__ rtr_qs,
        const int8_t * __restrict__ lat_dn_qv, const __half * __restrict__ lat_dn_qs,
        float * __restrict__ router_lg, float * __restrict__ latent,
        int n_exp, int moe_latent) {
    constexpr int RPB = 12 * RN;
    __shared__ union {
        float sm0[6];
        struct {
            int32_t sA[T][8][32];
            float   sS[T][32];
        } sh;
    } smem;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if ((int) blockIdx.x < T) {
        const int t = blockIdx.x;
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int foff = t * 8;
        const int n8 = D >> 3;
        const int o = t * n8 + tid;
        const float4 * b4 = (const float4 *) upd;
        const uint4 * mi0 = (const uint4 *) my_in0;
        const uint4 * mi1 = (const uint4 *) my_in1;
        uint4 * p1 = (uint4 *) p1_in0;
        uint4 * p2 = (uint4 *) p2_in1;
        float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0);
        if (tid < n8) {
            a0 = b4[o * 2 + 0]; a1 = b4[o * 2 + 1];
            p1[o] = nc_pack8_bf16(a0, a1);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        if (tid < n8) {
            nc_add8_bf16(a0, a1, mi0[o]);
            p2[o] = nc_pack8_bf16(a0, a1);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p2_f1 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();

        const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];
        const float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2];
        const float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5];
        const float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8];
        const float fw0 = ffn_hc_w[0], fw1 = ffn_hc_w[1], fw2 = ffn_hc_w[2];
        float4 * s0 = (float4 *) (streams + (size_t) (t * 3 + 0) * D);
        float4 * s1 = (float4 *) (streams + (size_t) (t * 3 + 1) * D);
        float4 * s2 = (float4 *) (streams + (size_t) (t * 3 + 2) * D);
        float4 v0a = make_float4(0,0,0,0), v0b = make_float4(0,0,0,0);
        float ss0 = 0.0f;
        if (tid < n8) {
            nc_add8_bf16(a0, a1, mi1[o]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int d4 = tid * 2 + j;
                const float4 uv = (j == 0) ? a0 : a1;
                const float4 x0 = s0[d4], x1 = s1[d4], x2 = s2[d4];
                const float4 y0 = make_float4(m00*x0.x + m01*x1.x + m02*x2.x + w0*uv.x, m00*x0.y + m01*x1.y + m02*x2.y + w0*uv.y,
                                              m00*x0.z + m01*x1.z + m02*x2.z + w0*uv.z, m00*x0.w + m01*x1.w + m02*x2.w + w0*uv.w);
                const float4 y1 = make_float4(m10*x0.x + m11*x1.x + m12*x2.x + w1*uv.x, m10*x0.y + m11*x1.y + m12*x2.y + w1*uv.y,
                                              m10*x0.z + m11*x1.z + m12*x2.z + w1*uv.z, m10*x0.w + m11*x1.w + m12*x2.w + w1*uv.w);
                const float4 y2 = make_float4(m20*x0.x + m21*x1.x + m22*x2.x + w2*uv.x, m20*x0.y + m21*x1.y + m22*x2.y + w2*uv.y,
                                              m20*x0.z + m21*x1.z + m22*x2.z + w2*uv.z, m20*x0.w + m21*x1.w + m22*x2.w + w2*uv.w);
                s0[d4] = y0; s1[d4] = y1; s2[d4] = y2;
                const float4 v0 = make_float4(fw0*y0.x + fw1*y1.x + fw2*y2.x, fw0*y0.y + fw1*y1.y + fw2*y2.y,
                                              fw0*y0.z + fw1*y1.z + fw2*y2.z, fw0*y0.w + fw1*y1.w + fw2*y2.w);
                if (j == 0) v0a = v0; else v0b = v0;
                ss0 += v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w;
            }
        }
        ss0 = nc_wsum64(ss0);
        if (lane == 0) smem.sm0[wave] = ss0;
        __syncthreads();
        const float inv0 = rsqrtf((smem.sm0[0] + smem.sm0[1] + smem.sm0[2] + smem.sm0[3] + smem.sm0[4] + smem.sm0[5]) / (float) D + rms_eps);
        if (tid < n8) {
            const float4 * nw0 = (const float4 *) ffn_norm_w;
            const float4 wa0 = nw0[tid * 2 + 0], wa1 = nw0[tid * 2 + 1];
            v0a = make_float4(v0a.x*inv0*wa0.x, v0a.y*inv0*wa0.y, v0a.z*inv0*wa0.z, v0a.w*inv0*wa0.w);
            v0b = make_float4(v0b.x*inv0*wa1.x, v0b.y*inv0*wa1.y, v0b.z*inv0*wa1.z, v0b.w*inv0*wa1.w);
            float am = fmaxf(fmaxf(fmaxf(fabsf(v0a.x), fabsf(v0a.y)), fmaxf(fabsf(v0a.z), fabsf(v0a.w))),
                             fmaxf(fmaxf(fabsf(v0b.x), fabsf(v0b.y)), fmaxf(fabsf(v0b.z), fabsf(v0b.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            ((uint2 *) (aq_cur_out + (size_t) t * D))[tid] = make_uint2((uint32_t) nc_q8_pack4(v0a, id), (uint32_t) nc_q8_pack4(v0b, id));
            if ((tid & 3) == 0) as_cur_out[(size_t) t * (D >> 5) + (tid >> 2)] = d;
        }
    } else {
        const int sub = tid >> 5, lane32 = tid & 31;
        const int n_tot = n_exp + moe_latent;
        const int r0 = ((int) blockIdx.x - T) * RPB + sub * RN;
        const int nblk = D >> 5;

        float acc[RN][T];
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri)
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[ri][t] = 0.0f;

        const int4 * w_ptr[RN];
        const __half * s_ptr[RN];
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int rr = min(r0 + ri, n_tot - 1);
            const bool is_rtr = (rr < n_exp);
            const int lr = is_rtr ? rr : (rr - n_exp);
            w_ptr[ri] = qz_gp((const int4 *) ((is_rtr ? rtr_qv : lat_dn_qv) + (size_t) lr * D));
            s_ptr[ri] = qz_gp((is_rtr ? rtr_qs : lat_dn_qs) + (size_t) lr * nblk);
        }

        for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
            const int blks_rem = min(32, nblk - kb0);
            for (int idx = tid; idx < T * blks_rem; idx += 384) {
                const int t = idx / blks_rem, b = idx - t * blks_rem;
                const int4 * ap = (const int4 *) (aq_sh + (size_t) t * D);
                const int4 a0 = ap[(kb0 + b) * 2 + 0], a1 = ap[(kb0 + b) * 2 + 1];
                smem.sh.sA[t][0][b] = a0.x; smem.sh.sA[t][1][b] = a0.y; smem.sh.sA[t][2][b] = a0.z; smem.sh.sA[t][3][b] = a0.w;
                smem.sh.sA[t][4][b] = a1.x; smem.sh.sA[t][5][b] = a1.y; smem.sh.sA[t][6][b] = a1.z; smem.sh.sA[t][7][b] = a1.w;
                smem.sh.sS[t][b] = as_sh[(size_t) t * nblk + kb0 + b];
            }
            const int b = kb0 + lane32;
            int4 w0[RN], w1[RN]; float ws[RN];
            if (b < nblk) {
                #pragma unroll
                for (int ri = 0; ri < RN; ++ri) {
                    w0[ri] = w_ptr[ri][b * 2 + 0];
                    w1[ri] = w_ptr[ri][b * 2 + 1];
                    ws[ri] = __half2float(s_ptr[ri][b]);
                }
            }
            __syncthreads();
            if (b < nblk) {
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int32_t a0 = smem.sh.sA[t][0][lane32], a1 = smem.sh.sA[t][1][lane32];
                    const int32_t a2 = smem.sh.sA[t][2][lane32], a3 = smem.sh.sA[t][3][lane32];
                    const int32_t a4 = smem.sh.sA[t][4][lane32], a5 = smem.sh.sA[t][5][lane32];
                    const int32_t a6 = smem.sh.sA[t][6][lane32], a7 = smem.sh.sA[t][7][lane32];
                    const float sa = smem.sh.sS[t][lane32];
                    #pragma unroll
                    for (int ri = 0; ri < RN; ++ri) {
                        int32_t isum = 0;
                        isum = __builtin_amdgcn_sdot4(a0, w0[ri].x, isum, false);
                        isum = __builtin_amdgcn_sdot4(a1, w0[ri].y, isum, false);
                        isum = __builtin_amdgcn_sdot4(a2, w0[ri].z, isum, false);
                        isum = __builtin_amdgcn_sdot4(a3, w0[ri].w, isum, false);
                        isum = __builtin_amdgcn_sdot4(a4, w1[ri].x, isum, false);
                        isum = __builtin_amdgcn_sdot4(a5, w1[ri].y, isum, false);
                        isum = __builtin_amdgcn_sdot4(a6, w1[ri].z, isum, false);
                        isum = __builtin_amdgcn_sdot4(a7, w1[ri].w, isum, false);
                        acc[ri][t] = __builtin_fmaf((float) isum, sa * ws[ri], acc[ri][t]);
                    }
                }
            }
            if (kb0 + 32 < nblk) __syncthreads();
        }

        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int r = r0 + ri;
            if (r < n_tot) {
                const bool is_rtr = (r < n_exp);
                const int lr = is_rtr ? r : (r - n_exp);
                const int stride = is_rtr ? n_exp : moe_latent;
                float * dst = is_rtr ? router_lg : latent;
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    float v = nc_wsum32(acc[ri][t]);
                    if (lane32 == 0) dst[(size_t) t * stride + lr] = v;
                }
            }
        }
    }
}

// P4-7. Fused ar_r[T][768] (bid < T) || B32-V2 shexp_dn[T][D] Q8_0 (bid >= T, 16 rows/block, N >= 6)
//       Grid: <<<T + (D + 8 * RN - 1) / (8 * RN), 256>>>
template <int T, int N_SPLITS = 1, int RN = 2>
__global__ __launch_bounds__(256, (RN * T <= 16) ? 4 : 3) void k_nc_ver_ar_r_shexp_dn_b32v2(
        const float * __restrict__ routed, const float * __restrict__ norm_w,
        const uint16_t * __restrict__ my_in0, const uint16_t * __restrict__ my_in1,
        const uint32_t * __restrict__ my_f0,  const uint32_t * __restrict__ my_f1,
        uint16_t * __restrict__ p1_in0, uint32_t * __restrict__ p1_f0,
        uint16_t * __restrict__ p2_in1, uint32_t * __restrict__ p2_f1,
        int moe_latent, float rms_eps, const uint32_t * __restrict__ base_d, uint32_t seq_off,
        int8_t * __restrict__ aq_lat_out, float * __restrict__ as_lat_out,
        const int8_t * __restrict__ aq_sh, const float * __restrict__ as_sh,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ upd, int fl, int D) {
    constexpr int RPB = 8 * RN;
    __shared__ union {
        float sm[4];
        struct {
            int32_t sA[T][8][32];
            float   sS[T][32];
        } sh;
    } smem;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    if ((int) blockIdx.x < T) {
        const int t = blockIdx.x;
        const int foff = t * 8;
        const uint32_t seq = (base_d ? *base_d : 0u) + seq_off;
        const int n8 = moe_latent >> 3;
        const int o = t * n8 + tid;
        const float4 * b4 = (const float4 *) routed;
        const uint4 * mi0 = (const uint4 *) my_in0;
        const uint4 * mi1 = (const uint4 *) my_in1;
        uint4 * p1 = (uint4 *) p1_in0;
        uint4 * p2 = (uint4 *) p2_in1;
        float4 r0 = make_float4(0,0,0,0), r1 = make_float4(0,0,0,0);
        if (tid < n8) {
            if constexpr (N_SPLITS > 1) {
                const size_t b0 = (size_t) (t * N_SPLITS) * n8 + tid;
                r0 = b4[b0 * 2 + 0]; r1 = b4[b0 * 2 + 1];
                #pragma unroll
                for (int s = 1; s < N_SPLITS; ++s) {
                    const size_t bs = (size_t) (t * N_SPLITS + s) * n8 + tid;
                    const float4 s0 = b4[bs * 2 + 0], s1 = b4[bs * 2 + 1];
                    r0.x += s0.x; r0.y += s0.y; r0.z += s0.z; r0.w += s0.w;
                    r1.x += s1.x; r1.y += s1.y; r1.z += s1.z; r1.w += s1.w;
                }
            } else {
                r0 = b4[o * 2 + 0]; r1 = b4[o * 2 + 1];
            }
            p1[o] = nc_pack8_bf16(r0, r1);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p1_f0 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f0 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        if (tid < n8) {
            nc_add8_bf16(r0, r1, mi0[o]);
            p2[o] = nc_pack8_bf16(r0, r1);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(p2_f1 + foff, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(my_f1 + foff, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        __builtin_amdgcn_buffer_wbinvl1();
        const float4 * nw4 = (const float4 *) norm_w;
        float ss = 0.0f;
        if (tid < n8) {
            nc_add8_bf16(r0, r1, mi1[o]);
            ss = r0.x*r0.x + r0.y*r0.y + r0.z*r0.z + r0.w*r0.w
               + r1.x*r1.x + r1.y*r1.y + r1.z*r1.z + r1.w*r1.w;
        }
        ss = nc_wsum64(ss);
        if (lane == 0) smem.sm[wave] = ss;
        __syncthreads();
        const float inv = rsqrtf((smem.sm[0] + smem.sm[1] + smem.sm[2] + smem.sm[3]) / (float) moe_latent + rms_eps);
        if (tid < n8) {
            const float4 w0 = nw4[tid*2+0], w1 = nw4[tid*2+1];
            float4 va = make_float4(r0.x*inv*w0.x, r0.y*inv*w0.y, r0.z*inv*w0.z, r0.w*inv*w0.w);
            float4 vb = make_float4(r1.x*inv*w1.x, r1.y*inv*w1.y, r1.z*inv*w1.z, r1.w*inv*w1.w);
            float am = fmaxf(fmaxf(fmaxf(fabsf(va.x), fabsf(va.y)), fmaxf(fabsf(va.z), fabsf(va.w))),
                             fmaxf(fmaxf(fabsf(vb.x), fabsf(vb.y)), fmaxf(fabsf(vb.z), fabsf(vb.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 64)); am = fmaxf(am, __shfl_xor(am, 2, 64));
            const float d = am / 127.0f, id = am > 0.0f ? (127.0f / am) : 0.0f;
            ((uint2 *) (aq_lat_out + (size_t) t * moe_latent))[tid] = make_uint2((uint32_t) nc_q8_pack4(va, id), (uint32_t) nc_q8_pack4(vb, id));
            if ((tid & 3) == 0) as_lat_out[(size_t) t * (moe_latent >> 5) + (tid >> 2)] = d;
        }
    } else {
        const int sub = tid >> 5, lane32 = tid & 31;
        const int r0 = ((int) blockIdx.x - T) * RPB + sub * RN;
        const int nblk = fl >> 5;

        float acc[RN][T];
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri)
            #pragma unroll
            for (int t = 0; t < T; ++t) acc[ri][t] = 0.0f;

        const int4 * w_ptr[RN];
        const __half * s_ptr[RN];
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int rr = min(r0 + ri, D - 1);
            w_ptr[ri] = qz_gp((const int4 *) (qv + (size_t) rr * fl));
            s_ptr[ri] = qz_gp(qs + (size_t) rr * nblk);
        }

        for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
            const int blks_rem = min(32, nblk - kb0);
            for (int idx = tid; idx < T * blks_rem; idx += 256) {
                const int t = idx / blks_rem, b = idx - t * blks_rem;
                const int4 * ap = (const int4 *) (aq_sh + (size_t) t * fl);
                const int4 a0 = ap[(kb0 + b) * 2 + 0], a1 = ap[(kb0 + b) * 2 + 1];
                smem.sh.sA[t][0][b] = a0.x; smem.sh.sA[t][1][b] = a0.y; smem.sh.sA[t][2][b] = a0.z; smem.sh.sA[t][3][b] = a0.w;
                smem.sh.sA[t][4][b] = a1.x; smem.sh.sA[t][5][b] = a1.y; smem.sh.sA[t][6][b] = a1.z; smem.sh.sA[t][7][b] = a1.w;
                smem.sh.sS[t][b] = as_sh[(size_t) t * nblk + kb0 + b];
            }
            const int b = kb0 + lane32;
            int4 w0[RN], w1[RN]; float ws[RN];
            if (b < nblk) {
                #pragma unroll
                for (int ri = 0; ri < RN; ++ri) {
                    w0[ri] = w_ptr[ri][b * 2 + 0];
                    w1[ri] = w_ptr[ri][b * 2 + 1];
                    ws[ri] = __half2float(s_ptr[ri][b]);
                }
            }
            __syncthreads();
            if (b < nblk) {
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int32_t a0 = smem.sh.sA[t][0][lane32], a1 = smem.sh.sA[t][1][lane32];
                    const int32_t a2 = smem.sh.sA[t][2][lane32], a3 = smem.sh.sA[t][3][lane32];
                    const int32_t a4 = smem.sh.sA[t][4][lane32], a5 = smem.sh.sA[t][5][lane32];
                    const int32_t a6 = smem.sh.sA[t][6][lane32], a7 = smem.sh.sA[t][7][lane32];
                    const float sa = smem.sh.sS[t][lane32];
                    #pragma unroll
                    for (int ri = 0; ri < RN; ++ri) {
                        int32_t isum = 0;
                        isum = __builtin_amdgcn_sdot4(a0, w0[ri].x, isum, false);
                        isum = __builtin_amdgcn_sdot4(a1, w0[ri].y, isum, false);
                        isum = __builtin_amdgcn_sdot4(a2, w0[ri].z, isum, false);
                        isum = __builtin_amdgcn_sdot4(a3, w0[ri].w, isum, false);
                        isum = __builtin_amdgcn_sdot4(a4, w1[ri].x, isum, false);
                        isum = __builtin_amdgcn_sdot4(a5, w1[ri].y, isum, false);
                        isum = __builtin_amdgcn_sdot4(a6, w1[ri].z, isum, false);
                        isum = __builtin_amdgcn_sdot4(a7, w1[ri].w, isum, false);
                        acc[ri][t] = __builtin_fmaf((float) isum, sa * ws[ri], acc[ri][t]);
                    }
                }
            }
            if (kb0 + 32 < nblk) __syncthreads();
        }

        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int r = r0 + ri;
            if (r < D) {
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    float v = nc_wsum32(acc[ri][t]);
                    if (lane32 == 0) upd[(size_t) t * D + r] = v;
                }
            }
        }
    }
}

// P4-8. Small-K LDS-Cached 1-Pass Q8_0 GEMM (gdp_wo K=384 -> KL=16,RN=1; lat_up K=192 -> KL=8,RN=1; N >= 6)
//       Grid: <<<(N + (256 / KL) * RN - 1) / ((256 / KL) * RN), 256>>>
template <int T, int KL = 16, int RN = 1, bool ACC = false>
__global__ __launch_bounds__(256, (RN * T <= 16) ? 4 : 3) void k_nc_ver_smallk_lds_q8(
        const int8_t * __restrict__ aq, const float * __restrict__ as,
        const int8_t * __restrict__ qv, const __half * __restrict__ qs,
        float * __restrict__ dst, int K, int N, int aq_stride = 0, int aq_off = 0) {
    if (aq_stride == 0) aq_stride = K;
    constexpr int NSUB = 256 / KL;
    __shared__ int32_t sA[T][8][KL];
    __shared__ float   sS[T][KL];

    const int tid = threadIdx.x, sub = tid / KL, kl = tid & (KL - 1);
    const int r0 = (blockIdx.x * NSUB + sub) * RN;
    const int nblk = K >> 5;
    const int s_stride = aq_stride >> 5, s_off = aq_off >> 5;

    for (int idx = tid; idx < T * nblk; idx += 256) {
        const int t = idx / nblk, b = idx - t * nblk;
        const int4 * ap = (const int4 *) (aq + (size_t) t * aq_stride + aq_off);
        const int4 a0 = ap[b * 2 + 0], a1 = ap[b * 2 + 1];
        sA[t][0][b] = a0.x; sA[t][1][b] = a0.y; sA[t][2][b] = a0.z; sA[t][3][b] = a0.w;
        sA[t][4][b] = a1.x; sA[t][5][b] = a1.y; sA[t][6][b] = a1.z; sA[t][7][b] = a1.w;
        sS[t][b] = as[(size_t) t * s_stride + s_off + b];
    }
    int4 w0[RN], w1[RN]; float ws[RN];
    if (kl < nblk) {
        #pragma unroll
        for (int ri = 0; ri < RN; ++ri) {
            const int rr = min(r0 + ri, N - 1);
            w0[ri] = qz_gp((const int4 *) (qv + (size_t) rr * K))[kl * 2 + 0];
            w1[ri] = qz_gp((const int4 *) (qv + (size_t) rr * K))[kl * 2 + 1];
            ws[ri] = __half2float(qz_gp(qs + (size_t) rr * nblk)[kl]);
        }
    }
    __syncthreads();

    float acc[RN][T];
    #pragma unroll
    for (int ri = 0; ri < RN; ++ri)
        #pragma unroll
        for (int t = 0; t < T; ++t) acc[ri][t] = 0.0f;

    if (kl < nblk) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int32_t a0 = sA[t][0][kl], a1 = sA[t][1][kl], a2 = sA[t][2][kl], a3 = sA[t][3][kl];
            const int32_t a4 = sA[t][4][kl], a5 = sA[t][5][kl], a6 = sA[t][6][kl], a7 = sA[t][7][kl];
            const float sa = sS[t][kl];
            #pragma unroll
            for (int ri = 0; ri < RN; ++ri) {
                int32_t isum = 0;
                isum = __builtin_amdgcn_sdot4(a0, w0[ri].x, isum, false);
                isum = __builtin_amdgcn_sdot4(a1, w0[ri].y, isum, false);
                isum = __builtin_amdgcn_sdot4(a2, w0[ri].z, isum, false);
                isum = __builtin_amdgcn_sdot4(a3, w0[ri].w, isum, false);
                isum = __builtin_amdgcn_sdot4(a4, w1[ri].x, isum, false);
                isum = __builtin_amdgcn_sdot4(a5, w1[ri].y, isum, false);
                isum = __builtin_amdgcn_sdot4(a6, w1[ri].z, isum, false);
                isum = __builtin_amdgcn_sdot4(a7, w1[ri].w, isum, false);
                acc[ri][t] = (float) isum * (sa * ws[ri]);
            }
        }
    }
    #pragma unroll
    for (int ri = 0; ri < RN; ++ri) {
        const int r = r0 + ri;
        if (r < N) {
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = acc[ri][t];
                #pragma unroll
                for (int off = KL >> 1; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
                if (kl == 0) {
                    if constexpr (ACC) dst[(size_t) t * N + r] += v;
                    else               dst[(size_t) t * N + r]  = v;
                }
            }
        }
    }
}

} // namespace nc
