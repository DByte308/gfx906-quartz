// Wide multi-stream verify for inkling2 (R = 9 .. VR_W = 64 rows across up to 8 streams).
// Reuses ink2_prefill's fast small-M GEMMs, loop controllers, and grouped MoE, paired with
// multi-stream conv, head_post, standalone flash attention (ink2_flash.h), and a 128-block
// small-M router. Included in ink2_model.cpp right after ink2_prefill.h.
#pragma once

struct vw_meta {
    int p[VR_W], krow[VR_W], sl[VR_W], rb[VR_W];
    float tau[VR_W];
    int sb[VR + 1], ns, nr;
};

struct vw_slots {
    __half * kc[INK_SLOTS + 1];
    __half * vc[INK_SLOTS + 1];
    const int * pt[INK_SLOTS + 1];
    int rmask[INK_SLOTS + 1];
};

// Multi-stream head post for wide verify: grid (HQL + 2 * HKVL, nr), block 128.
// Q heads: clip Q -> f16 qh (scaled by tau * FL_QSC), clip R -> bias table tb[r][h][d].
// K/V heads: stream-local conv from slot hist + stream's earlier rows, save raw u to uh,
// clip (K) / rmsnorm (V) -> f16 KV cache (page pool for full layers, slot ring for SWA).
static __global__ __launch_bounds__(128) void k_vw_head_post(
        const float * __restrict__ qr, const float * __restrict__ rr, const float * __restrict__ sk,
        const float * __restrict__ kr, const float * __restrict__ vr,
        const float * __restrict__ dk, const float * __restrict__ dv,
        const float * __restrict__ qclip, const float * __restrict__ rclip, const float * __restrict__ relb,
        const float * __restrict__ kconv, const float * __restrict__ vconv,
        const float * __restrict__ hist0, float * __restrict__ uh,
        __half * __restrict__ qh, float * __restrict__ tb,
        vw_slots sls, const vw_meta * __restrict__ meta,
        int slot, int full, float qk_clip, float rel_clip, float eps) {
    __shared__ float red[2], rv[DREL];
    const int b = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const int pos = meta->p[r];
    if (b < HQL) {
        const int h = b, i = h * HD + t;
        const float tau = full ? meta->tau[r] : 1.f;
        float x = qr[(size_t) r * QL + i] * qclip[i];
        float n2[1] = {x * x};
        bsum<1>(n2, red);
        const float nr = sqrtf(n2[0]) + 1e-6f;
        x *= fminf(fmaxf(qk_clip / nr, 0.f), 1.f);
        qh[(size_t) r * QL + i] = __float2half(x * tau * FL_QSC);
        float r_ = t < DREL ? rr[(size_t) r * (HQL * DREL) + h * DREL + t] * rclip[h * DREL + t] : 0.f;
        float r2[1] = {r_ * r_};
        bsum<1>(r2, red);
        const float rn = sqrtf(r2[0]) + 1e-6f;
        if (t < DREL) rv[t] = r_ * fminf(fmaxf(rel_clip / rn, 0.f), 1.f) * tau;
        __syncthreads();
        const float sink = sk[(size_t) r * HQL + h];
        const int dmax = min(TBW, pos + 1);
        float * tbo = tb + ((size_t) r * HQL + h) * TBW;
        for (int d = t; d < dmax; d += 128) {
            float s = 0.f;
            if (d < REL_EXT)
                #pragma unroll
                for (int k = 0; k < DREL; k++) s += relb[d * DREL + k] * rv[k];
            tbo[d] = s - sink;
        }
        return;
    }
    const bool isk = b < HQL + HKVL;
    const int hk = isk ? b - HQL : b - HQL - HKVL, ch = hk * HD + t;
    const float * raw = isk ? kr : vr;
    const float * dyn = isk ? dk : dv;
    const float4 w = *(const float4 *) ((isk ? kconv : vconv) + (size_t) ch * NCONV);
    const int sl = meta->sl[r], rb = meta->rb[r], lr = r - rb;
    const float * hs = hist0 + ((size_t) sl * NAPP + slot) * 3 * CHL + (isk ? H_K : H_V);
    const float u = raw[(size_t) r * KVL + ch];
    const float h0 = lr < 3 ? hs[(size_t) lr * CHL + ch] : raw[(size_t) (rb + lr - 3) * KVL + ch];
    const float h1 = lr + 1 < 3 ? hs[(size_t) (lr + 1) * CHL + ch] : raw[(size_t) (rb + lr - 2) * KVL + ch];
    const float h2 = lr + 2 < 3 ? hs[(size_t) (lr + 2) * CHL + ch] : raw[(size_t) (rb + lr - 1) * KVL + ch];
    float o = w.x * h0 + w.y * h1 + w.z * h2 + w.w * u;
    if (dyn) {
        const float * tp = dyn + (size_t) r * (HKVL * NCONV) + hk * NCONV;
        o += u * tp[0] + h2 * tp[1] + h1 * tp[2] + h0 * tp[3];
    }
    uh[((size_t) slot * VR_W + r) * CHL + (isk ? H_K : H_V) + ch] = u;
    float y = (u + o) * (dyn ? 1.f / sqrtf(2.f * NCONV + 1.f) : 1.f / sqrtf((float) NCONV + 1.f));
    float n2[1] = {y * y};
    bsum<1>(n2, red);
    const size_t krow = full ? (size_t) meta->krow[r] : (size_t) (pos & sls.rmask[sl]);
    if (isk) {
        const float nr = sqrtf(n2[0]) + 1e-6f;
        y *= fminf(fmaxf(qk_clip / nr, 0.f), 1.f);
        sls.kc[sl][krow * KVL + ch] = __float2half(y);
    } else {
        y *= rsqrtf(n2[0] / HD + eps);
        sls.vc[sl][krow * KVL + ch] = __float2half(y);
    }
}

// Standalone multi-stream flash attention Phase A for wide verify: no megakernel register
// pressure, 0 spills. Reuses fl_attn_pair2 for nrow == 1, 6-wave head-split for nrow == 2,
// and 1-wave-per-row for nrow == 3..8.
static __global__ __launch_bounds__(512) void k_vw_attn_a(
        const __half * __restrict__ qh0, const float * __restrict__ tb0,
        vw_slots sls, const vw_meta * __restrict__ meta,
        float * __restrict__ ws, int full, int sg) {
    extern __shared__ float vw_lds[];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    constexpr int KH2 = HKVL / 2;
    const int nsg = (FL_NS + sg - 1) / sg;
    const int s = blockIdx.x / (HKVL * FL_NS), w = blockIdx.x % (HKVL * FL_NS);
    const int rb = meta->sb[s], nrow = meta->sb[s + 1] - rb;
    const int sl = meta->sl[rb], pos = meta->p[rb];
    if (nrow == 1) {
        if (w >= KH2 * nsg) return;
        attn_args a0{};
        a0.qh = qh0 + (size_t) rb * QL;
        a0.tb = tb0 + (size_t) rb * HQL * TBW;
        a0.kc = sls.kc[sl]; a0.vc = sls.vc[sl];
        a0.pt = sls.pt[sl]; a0.rmask = sls.rmask[sl]; a0.full = full;
        const int sp0 = (w / KH2) * sg, sp1 = min(sp0 + sg, FL_NS);
        fl_attn_pair2(a0, ws + (size_t) rb * VWS, pos, w % KH2, sp0, sp1, tid, vw_lds);
        return;
    }
    const int kvh = w % HKVL, sp = w / HKVL;
    const fl_lds L = fl_layout8(vw_lds);
    const __half * kc = sls.kc[sl] + (size_t) kvh * HD;
    const __half * vc = sls.vc[sl] + (size_t) kvh * HD;
    const int * pt = sls.pt[sl];
    const int rmask = sls.rmask[sl];
    const int rp1 = pos + nrow - 1, lo0 = full ? 0 : max(0, pos - (WIN - 1));
    const int t0 = lo0 / FL_TP, t1 = rp1 / FL_TP, o = (sp - t0 % FL_NS + FL_NS) % FL_NS;
    int t = t0 + o;
    if (nrow == 2) {
        const bool live = wave < 2 * GQ;
        const int row = (int) __builtin_amdgcn_readfirstlane((unsigned int) (wave >= GQ ? 1 : 0));
        const int hp = (int) __builtin_amdgcn_readfirstlane((unsigned int) (live ? (wave >= GQ ? wave - GQ : wave) : 0));
        const float * tb = tb0 + ((size_t) (rb + row) * HQL + kvh * GQ + hp) * TBW;
        const __half * qrow = qh0 + (size_t) (rb + row) * QL + (size_t) (kvh * GQ + hp) * HD;
        const int rp = pos + row, lo = full ? 0 : max(0, rp - (WIN - 1));
        __half * prow = L.p + (size_t) wave * FL_TP;
        __half * qb = L.q + (size_t) wave * HD;
        fl_st st;
        fl_init(st);
        if (live && lane < HD / 8) *(fl_v4 *) (qb + lane * 8) = *(const fl_v4 *) (qrow + lane * 8);
        if (t <= t1) {
            fl_v4 rk0, rk1, rva, rvb;
            fl_ld_k(kc, t, lo0, rp1, full, rmask, pt, tid, rk0, rk1);
            fl_ld_v(vc, t, lo0, rp1, full, rmask, pt, tid, rva, rvb);
            for (; t <= t1; t += FL_NS) {
                __syncthreads();
                fl_st_k(L.k, tid, rk0, rk1);
                fl_st_v(L.v, t, lo0, rp1, tid, rva, rvb);
                __syncthreads();
                const int tn = min(t + FL_NS, t1);
                fl_ld_k(kc, tn, lo0, rp1, full, rmask, pt, tid, rk0, rk1);
                fl_ld_v(vc, tn, lo0, rp1, full, rmask, pt, tid, rva, rvb);
                if (live) fl_tile<1>(st, L.k, L.v, prow, qb, tb, rp, lo, t, lane);
            }
        }
        if (live) fl_store_part<1>(ws + (size_t) (rb + row) * VWS + (size_t) (kvh * FL_NS + sp) * GQ * ATT_PW, st, lane, hp);
        return;
    }
    if (nrow <= 4) {
        // 3 or 4 rows: split GQ = 3 heads across all 8 waves (waves 0..nrow-1 run heads 0..1,
        // waves 4..4+nrow-1 run head 2), lifting wave utilization from 38-50% to 75-100%.
        const int half = wave >> 2, r0 = wave & 3;
        const bool live = r0 < nrow;
        const int row = (int) __builtin_amdgcn_readfirstlane((unsigned int) min(r0, nrow - 1));
        const int h0 = half ? 2 : 0;
        const float * tb = tb0 + ((size_t) (rb + row) * HQL + kvh * GQ + h0) * TBW;
        const __half * qrow = qh0 + (size_t) (rb + row) * QL + (size_t) (kvh * GQ + h0) * HD;
        const int rp = pos + row, lo = full ? 0 : max(0, rp - (WIN - 1));
        __half * prow = L.p + (size_t) wave * 2 * FL_TP;
        __half * qb = L.q + (size_t) wave * 2 * HD;
        fl_st st;
        fl_init(st);
        if (live) {
            const int nq = half ? HD / 8 : 2 * HD / 8;
            if (lane < nq) *(fl_v4 *) (qb + lane * 8) = *(const fl_v4 *) (qrow + lane * 8);
        }
        if (t <= t1) {
            fl_v4 rk0, rk1, rva, rvb;
            fl_ld_k(kc, t, lo0, rp1, full, rmask, pt, tid, rk0, rk1);
            fl_ld_v(vc, t, lo0, rp1, full, rmask, pt, tid, rva, rvb);
            for (; t <= t1; t += FL_NS) {
                __syncthreads();
                fl_st_k(L.k, tid, rk0, rk1);
                fl_st_v(L.v, t, lo0, rp1, tid, rva, rvb);
                __syncthreads();
                const int tn = min(t + FL_NS, t1);
                fl_ld_k(kc, tn, lo0, rp1, full, rmask, pt, tid, rk0, rk1);
                fl_ld_v(vc, tn, lo0, rp1, full, rmask, pt, tid, rva, rvb);
                if (live) {
                    if (half) fl_tile<1>(st, L.k, L.v, prow, qb, tb, rp, lo, t, lane);
                    else      fl_tile<2>(st, L.k, L.v, prow, qb, tb, rp, lo, t, lane);
                }
            }
        }
        if (live) {
            float * dst = ws + (size_t) (rb + row) * VWS + (size_t) (kvh * FL_NS + sp) * GQ * ATT_PW;
            if (half) fl_store_part<1>(dst, st, lane, 2);
            else      fl_store_part<2>(dst, st, lane, 0);
        }
        return;
    }
    const int row = (int) __builtin_amdgcn_readfirstlane((unsigned int) min(wave, nrow - 1));
    const bool live = wave < nrow;
    const float * tb = tb0 + ((size_t) (rb + row) * HQL + kvh * GQ) * TBW;
    const __half * qrow = qh0 + (size_t) (rb + row) * QL + (size_t) kvh * GQ * HD;
    const int rp = pos + row, lo = full ? 0 : max(0, rp - (WIN - 1));
    __half * prow = L.p + (size_t) wave * GQ * FL_TP;
    __half * qb = L.q + (size_t) wave * GQ * HD;
    fl_st st;
    fl_init(st);
    if (live) fl_st_q(qb, qrow, lane);
    if (t <= t1) {
        fl_v4 rk0, rk1, rva, rvb;
        fl_ld_k(kc, t, lo0, rp1, full, rmask, pt, tid, rk0, rk1);
        fl_ld_v(vc, t, lo0, rp1, full, rmask, pt, tid, rva, rvb);
        for (; t <= t1; t += FL_NS) {
            __syncthreads();
            fl_st_k(L.k, tid, rk0, rk1);
            fl_st_v(L.v, t, lo0, rp1, tid, rva, rvb);
            __syncthreads();
            const int tn = min(t + FL_NS, t1);
            fl_ld_k(kc, tn, lo0, rp1, full, rmask, pt, tid, rk0, rk1);
            fl_ld_v(vc, tn, lo0, rp1, full, rmask, pt, tid, rva, rvb);
            if (live) fl_tile<GQ>(st, L.k, L.v, prow, qb, tb, rp, lo, t, lane);
        }
    }
    if (live) fl_store_part<GQ>(ws + (size_t) (rb + row) * VWS + (size_t) (kvh * FL_NS + sp) * GQ * ATT_PW, st, lane, 0);
}

// Phase B: merge FL_NS splits, apply sigmoid(gate), quantize into pf_gemm's plane layout.
static __global__ __launch_bounds__(512) void k_vw_attn_b(
        const float * __restrict__ ws, const float * __restrict__ gate,
        unsigned char * __restrict__ oq, float * __restrict__ os) {
    const int tid = threadIdx.x;
    if (tid >= GQ * HD) return;
    const int row = blockIdx.x / HKVL, kvh = blockIdx.x % HKVL;
    const int hh = tid >> 7, d = tid & (HD - 1);
    const float * B = ws + (size_t) row * VWS + (size_t) kvh * FL_NS * GQ * ATT_PW + (size_t) hh * ATT_PW;
    float M = 0.f, L = 1.f, O = 0.f;
    #pragma unroll 1
    for (int sp = 0; sp < FL_NS; sp++) {
        const float * S = B + (size_t) sp * GQ * ATT_PW;
        fl_join(M, L, O, S[0], S[1], S[2 + d]);
    }
    const int i = (kvh * GQ + hh) * HD + d;
    const float y = O / L * sigm(gate[(size_t) row * QL + i]);
    pf_quant_unit(y, i, row, PF_M, (int8_t *) oq, os, tid & 31);
}

// Multi-stream shortconv (post-attn or post-ffn): grid ((D + 255) / 256, nr), block 256.
static __global__ __launch_bounds__(256) void k_vw_conv(
        pfparts P, const float * __restrict__ w, const float * __restrict__ hist0,
        float * __restrict__ uh, float * __restrict__ x, float * __restrict__ blk,
        const vw_meta * __restrict__ meta, int slot, int hoff, int push) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= D) return;
    const int sl = meta->sl[r], rb = meta->rb[r], lr = r - rb;
    const float * hs = hist0 + ((size_t) sl * NAPP + slot) * 3 * CHL + hoff;
    const float u = pf_psum(P, (size_t) r * D + i);
    const float h0 = lr < 3 ? hs[(size_t) lr * CHL + i] : pf_psum(P, (size_t) (rb + lr - 3) * D + i);
    const float h1 = lr + 1 < 3 ? hs[(size_t) (lr + 1) * CHL + i] : pf_psum(P, (size_t) (rb + lr - 2) * D + i);
    const float h2 = lr + 2 < 3 ? hs[(size_t) (lr + 2) * CHL + i] : pf_psum(P, (size_t) (rb + lr - 1) * D + i);
    const float4 wi = *(const float4 *) (w + (size_t) i * NCONV);
    const float xv = x[(size_t) r * D + i];
    const float o = wi.x * h0 + wi.y * h1 + wi.z * h2 + wi.w * u;
    uh[((size_t) slot * VR_W + r) * CHL + hoff + i] = u;
    const float y = (u + o) * (1.f / sqrtf((float) NCONV + 1.f));
    if (push) { blk[(size_t) r * D + i] = xv; x[(size_t) r * D + i] = y; }
    else x[(size_t) r * D + i] = xv + y;
}

// Small-M router: grid (NE / 4, RT_S) = 128 blocks, block 256 (4 waves = 4 experts).
// Output layout matches k_pf_router2 so k_pf_topk runs unchanged.
static __global__ __launch_bounds__(256) void k_vw_router(
        const float * __restrict__ f, const float * __restrict__ wr,
        float * __restrict__ part, int m) {
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int e = blockIdx.x * 4 + wave;
    const int kl = blockIdx.y * (D / RT_S), kh = kl + D / RT_S;
    constexpr int KC = 9;   // (D / RT_S) / 64 = 576 / 64 = 9
    static_assert((D / RT_S) == KC * 64, "router K split");
    float wv[KC];
    #pragma unroll
    for (int k = 0; k < KC; k++) wv[k] = wr[(size_t) e * D + kl + k * 64 + lane];
    for (int r = 0; r < m; r++) {
        const float * fr = f + (size_t) r * D + kl;
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < KC; k++) s = fmaf(fr[k * 64 + lane], wv[k], s);
        s = qz_wsum_dpp(s);
        if (lane == 0) part[((size_t) blockIdx.y * m + r) * NE + e] = s;
    }
}

static __global__ __launch_bounds__(256) void k_vw_softcap(float * __restrict__ logv, int nvalid, float softcap) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= nvalid) return;
    float * p = logv + (size_t) r * nvalid + i;
    *p = softcap * tanhf(*p / softcap);
}

static __global__ __launch_bounds__(256) void k_vw_copy_tap(const float * __restrict__ src, float * __restrict__ vtap, int k) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i < D) vtap[((size_t) r * 4 + k) * D + i] = src[(size_t) r * D + i];
}

struct ink2_wide {
    ink2_engine * E = nullptr;
    ink2_pf * EPF = nullptr;
    __half * qh[QZ_NC] = {};
    float * tb[QZ_NC] = {};
    vw_meta * meta_d[QZ_NC] = {};
    int * tok_d[QZ_NC] = {};

    void init(ink2_engine * e, ink2_pf * pf) { E = e; EPF = pf; }

    void ensure() {
        if (qh[0]) return;
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ICHECK(qz_dmalloc((void **) &qh[c], (size_t) VR_W * QL * sizeof(__half), "state"));
            ICHECK(qz_dmalloc((void **) &tb[c], (size_t) VR_W * HQL * TBW * sizeof(float), "state"));
            ICHECK(hipMalloc((void **) &meta_d[c], sizeof(vw_meta)));
            ICHECK(hipMalloc((void **) &tok_d[c], (size_t) VR_W * sizeof(int)));
            ICHECK(hipFuncSetAttribute((const void *) k_vw_attn_a, hipFuncAttributeMaxDynamicSharedMemorySize, VER_LDS));
        }
        ICHECK(hipSetDevice(qz_dev_of(0)));
    }

    struct vw_graph {
        static constexpr int NSEG = 2 * NAPP + 1;   // 97 segments separated by 96 exchanges
        hipGraphExec_t ex[NSEG][QZ_NC] = {};
        void free() {
            for (int s = 0; s < NSEG; s++) for (int c = 0; c < QZ_NC; c++)
                if (ex[s][c]) { (void) hipGraphExecDestroy(ex[s][c]); ex[s][c] = nullptr; }
        }
    };
    std::unordered_map<uint64_t, vw_graph> gcache;
    std::unordered_map<uint64_t, int> gseen;
    bool graph_ok = true;
    bool last_captured = false;

    void free_graphs() {
        for (auto & kv : gcache) kv.second.free();
        gcache.clear();
        gseen.clear();
    }

    void free_all() {
        free_graphs();
        for (int c = 0; c < QZ_NC; c++) {
            if (!qh[c]) continue;
            (void) hipSetDevice(qz_dev_of(c));
            (void) hipFree(qh[c]); qh[c] = nullptr;
            (void) hipFree(tb[c]); tb[c] = nullptr;
            (void) hipFree(meta_d[c]); meta_d[c] = nullptr;
            (void) hipFree(tok_d[c]); tok_d[c] = nullptr;
        }
    }

    vw_slots slots_for(int c, int slot, bool full) const {
        vw_slots s{};
        const ink2_card & K = E->C[c];
        s.kc[0] = K.kc[slot]; s.vc[0] = K.vc[slot]; s.pt[0] = nullptr; s.rmask[0] = PF_RING - 1;
        for (int sl = 1; sl <= E->nslot; sl++) {
            if (full) {
                s.kc[sl] = K.kc[slot]; s.vc[sl] = K.vc[slot]; s.pt[sl] = K.spt_d[sl]; s.rmask[sl] = PF_RING - 1;
            } else {
                const int k = E->swa_index[slot];
                s.kc[sl] = E->swa_buf(c, sl, 2 * k);
                s.vc[sl] = E->swa_buf(c, sl, 2 * k + 1);
                s.pt[sl] = nullptr;
                s.rmask[sl] = SL_RING - 1;
            }
        }
        return s;
    }

    void tap_x(int k, int m) {
        if (!E->vtap) return;
        ICHECK(hipSetDevice(qz_dev_of(0)));
        k_vw_copy_tap<<<dim3((D + 255) / 256, m), 256, 0, E->C[0].st>>>(EPF->B[0].X, E->vtap, k);
    }

    bool cap_begin_all() {
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            if (hipStreamBeginCapture(E->C[c].st, hipStreamCaptureModeRelaxed) != hipSuccess) return false;
        }
        return true;
    }

    bool cap_end_launch(vw_graph & G, int seg, bool do_exch) {
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            hipGraph_t gr = nullptr;
            hipError_t e = hipStreamEndCapture(E->C[c].st, &gr);
            if (e != hipSuccess || !gr) { if (gr) (void) hipGraphDestroy(gr); return false; }
            e = hipGraphInstantiateWithFlags(&G.ex[seg][c], gr, 0);
            (void) hipGraphDestroy(gr);
            if (e != hipSuccess) return false;
        }
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ICHECK(hipGraphLaunch(G.ex[seg][c], E->C[c].st));
        }
        if (do_exch) E->exchange();
        return true;
    }

    void layer(int slot, int ip, int m, int natt, int sg, ink2_engine::seq & S, vw_graph * cap, int & seg, bool & ok) {
        ink2_engine & E = *this->E;
        ink2_pf & P = *this->EPF;
        const bool full = is_full(ip), msg = S.bank >= 0;
        const int buf = P.bnx & 1;
        const int push = ip % ARB == 0 ? S.nblk : -1;
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ink2_card & K = E.C[c];
            pf_card & b = P.B[c];
            const lw & L = K.L[ip];
            hipStream_t st = K.st;
            const float * in[3] = {b.X, b.X, b.X};
            if (L.resq) {
                pfmix A{};
                int nst = 0;
                for (int ib : S.blocks) A.p[nst++] = b.BLK[ib];
                A.p[nst++] = b.X;
                A.n = nst;
                A.qy = L.resq; A.m = full ? 3 : 1; A.out = b.IN; A.ostr = (size_t) PF_M * D;
                if (full) launch_pf_mix<3>(m, st, A); else launch_pf_mix<1>(m, st, A);
                for (int j = 0; j < 3; j++) in[j] = b.IN + (full ? (size_t) j : 0) * PF_M * D;
            }
            if (msg) {
                pfmix A{};
                A.p[0] = b.BLK[S.bank]; A.p[1] = b.OUT[S.bank_out]; A.n = 2;
                A.qy = L.msgq; A.m = NCTRL; A.out = b.MSG; A.ostr = (size_t) PF_M * D;
                launch_pf_mix<4>(m, st, A);
                pfrms R{};
                for (int j = 0; j < 3; j++) R.cur[j] = in[j];
                R.msg = b.MSG; R.rinv = b.RINV; R.j0 = 0;
                k_pf_rms_inv<<<dim3(m, 3), 256, 0, st>>>(R);
                pfcdn Da{};
                for (int j = 0; j < 4; j++) { Da.cur[j] = j < 3 ? in[j] : b.F; Da.wd[j] = L.cd[j]; }
                Da.msg = b.MSG; Da.rinv = b.RINV; Da.g = b.Gb; Da.j0 = 0; Da.m = m;
                k_pf_ctrl_down2<<<dim3((m + 63) / 64, 3, CT_S), 256, 0, st>>>(Da, b.GP);
                pfcup Ua{};
                Ua.g = b.Gb; Ua.msg = b.MSG; Ua.out = b.CT; Ua.j0 = 0; Ua.m = m;
                for (int j = 0; j < 4; j++) { Ua.cur[j] = j < 3 ? in[j] : b.F; Ua.wgt[j] = L.cgt[j]; Ua.wft[j] = L.cft[j]; }
                k_pf_gsum<<<dim3((m * GRANK + 255) / 256, 3), 256, 0, st>>>(b.GP, b.Gb, 0, m);
                k_pf_ctrl_up2<<<dim3((m + 63) / 64, D / 64, 3), 256, 0, st>>>(Ua);
                for (int j = 0; j < 3; j++) in[j] = b.CT + (size_t) j * PF_M * D;
            }
            const int ik = full || msg ? 1 : 0, ivv = full || msg ? 2 : 0;
            if (full) P.normq3(c, in[0], in[1], in[2], L.qn, L.kn, L.vn, b.INP, m);
            else if (msg) P.normq3(c, in[0], in[1], in[2], L.an, L.an, L.an, b.INP, m);
            else P.normq1(c, in[0], L.an, b.INP[0], m);
            if (!full) P.dgemm(c, {P.djob(L.q, b.INP[0].q, b.INP[0].s, b.QR, QL), P.djob(L.gate, b.INP[0].q, b.INP[0].s, b.GR, QL),
                                   P.djob(L.rel, b.INP[0].q, b.INP[0].s, b.RR, HQL * DREL), P.djob(L.k, b.INP[ik].q, b.INP[ik].s, b.KR, KVL),
                                   P.djob(L.v, b.INP[ivv].q, b.INP[ivv].s, b.VR, KVL), P.djob(L.sink, b.INP[0].q, b.INP[0].s, b.SK, HQL)}, m);
            else       P.dgemm(c, {P.djob(L.q, b.INP[0].q, b.INP[0].s, b.QR, QL), P.djob(L.gate, b.INP[0].q, b.INP[0].s, b.GR, QL),
                                   P.djob(L.rel, b.INP[0].q, b.INP[0].s, b.RR, HQL * DREL), P.djob(L.k, b.INP[1].q, b.INP[1].s, b.KR, KVL),
                                   P.djob(L.v, b.INP[2].q, b.INP[2].s, b.VR, KVL), P.djob(L.sink, b.INP[0].q, b.INP[0].s, b.SK, HQL),
                                   P.djob(L.kcp, b.INP[1].q, b.INP[1].s, b.DK, HKVL * NCONV), P.djob(L.vcp, b.INP[2].q, b.INP[2].s, b.DV, HKVL * NCONV)}, m);
            const vw_slots sls = slots_for(c, slot, full);
            k_vw_head_post<<<dim3(HQL + 2 * HKVL, m), 128, 0, st>>>(
                    b.QR, b.RR, b.SK, b.KR, b.VR, full ? b.DK : nullptr, full ? b.DV : nullptr,
                    L.qclip, L.rclip, L.relb, L.kconv, L.vconv, K.hist, K.uh,
                    qh[c], tb[c], sls, meta_d[c], slot, full, E.hp.qk_clip, E.hp.rel_clip, E.hp.eps);
            k_vw_attn_a<<<dim3(natt), 512, VER_LDS, st>>>(qh[c], tb[c], sls, meta_d[c], K.vws, full, sg);
            k_vw_attn_b<<<dim3(m * HKVL), 512, 0, st>>>(K.vws, b.GR, b.AT.q, b.AT.s);
            P.dgemm(c, {P.djob(L.out, b.AT.q, b.AT.s, b.PART[buf], D, P.peer_out(c, buf))}, m);
        }
        if (cap) {
            if (ok) ok = cap_end_launch(*cap, seg++, true) && cap_begin_all();
        } else {
            if (!P.pdirect()) P.push_part(buf, m);
            E.exchange();
        }
        P.bnx++;
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ink2_card & K = E.C[c];
            pf_card & b = P.B[c];
            const lw & L = K.L[ip];
            hipStream_t st = K.st;
            k_vw_conv<<<dim3((D + 255) / 256, m), 256, 0, st>>>(
                    P.parts(c, buf), L.pconv, K.hist, K.uh, b.X, push >= 0 ? b.BLK[push] : nullptr,
                    meta_d[c], slot, H_A, push >= 0 ? 1 : 0);
        }
        if (push >= 0) { S.blocks.push_back(push); S.nblk++; }
        const int buf2 = P.bnx & 1;
        const int np = m * NE_USED;
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ink2_card & K = E.C[c];
            pf_card & b = P.B[c];
            const lw & L = K.L[ip];
            hipStream_t st = K.st;
            pfmix A{};
            int nst = 0;
            for (int ib : S.blocks) A.p[nst++] = b.BLK[ib];
            A.p[nst++] = b.X;
            A.n = nst;
            A.qy = L.ffq; A.m = 1; A.out = b.F; A.ostr = 0;
            launch_pf_mix<1>(m, st, A);
            const float * f = b.F;
            if (msg) {
                pfrms R{};
                R.cur[3] = b.F; R.msg = b.MSG; R.rinv = b.RINV; R.j0 = 3;
                k_pf_rms_inv<<<dim3(m, 1), 256, 0, st>>>(R);
                pfcdn Da{};
                Da.cur[3] = b.F; Da.msg = b.MSG; Da.rinv = b.RINV; Da.wd[3] = L.cd[3]; Da.g = b.Gb; Da.j0 = 3; Da.m = m;
                k_pf_ctrl_down2<<<dim3((m + 63) / 64, 1, CT_S), 256, 0, st>>>(Da, b.GP);
                pfcup Ua{};
                Ua.g = b.Gb; Ua.msg = b.MSG; Ua.out = b.CT; Ua.j0 = 3; Ua.m = m;
                Ua.cur[3] = b.F; Ua.wgt[3] = L.cgt[3]; Ua.wft[3] = L.cft[3];
                k_pf_gsum<<<dim3((m * GRANK + 255) / 256, 1), 256, 0, st>>>(b.GP, b.Gb, 3, m);
                k_pf_ctrl_up2<<<dim3((m + 63) / 64, D / 64, 1), 256, 0, st>>>(Ua);
                f = b.CT + (size_t) 3 * PF_M * D;
            }
            P.normq1(c, f, L.ffn, b.FF, m, b.FN);
            k_vw_router<<<dim3(NE / 4, RT_S), 256, 0, st>>>(b.FN, L.gin, b.YD, m);
            k_pf_topk<<<(m + 3) / 4, 256, 0, st>>>(b.YD, L.pb, E.hp.route_scale, b.IDS, b.WTS, m);
            k_pf_sort<<<1, 256, 0, st>>>(b.IDS, np, b.START, b.PERM, b.INV);
            k_pf_tiles2<8><<<1, 256, 0, st>>>(b.START, b.TM, b.NTL);
            pf_situo so;
            so.q = b.APQ; so.qs = b.APS; so.np = np; so.beta = E.hp.situ_beta; so.lb = E.hp.situ_lin_beta;
            const int yta = np / 5 + 1, ytb = std::min(NE, np);
            k_pf_moe_gemm<8, 1, 8, 1, true, 8><<<dim3(GUL / 64, yta), 256, 0, st>>>(
                    b.TM, b.NTL, L.gu.v, L.gu.s, b.PERM, (const int8_t *) b.FF.q, b.FF.s, PF_M, D, nullptr, GUL, GUL, so);
            k_pf_moe_gemm<4, 1, 4, 1, true, 8><<<dim3(GUL / 64, ytb), 256, 0, st>>>(
                    b.TM + TM_B, b.NTL + 1, L.gu.v, L.gu.s, b.PERM, (const int8_t *) b.FF.q, b.FF.s, PF_M, D, nullptr, GUL, GUL, so);
            k_pf_moe_gemm<8, 0, 8, 0, false, 1><<<dim3(D / 64, yta), 256, 0, st>>>(
                    b.TM, b.NTL, L.dn.v, L.dn.s, b.PERM, (const int8_t *) b.APQ, b.APS, np, FFL, b.YD, D, D, pf_situo{});
            k_pf_moe_gemm<4, 0, 4, 0, false, 1><<<dim3(D / 64, ytb), 256, 0, st>>>(
                    b.TM + TM_B, b.NTL + 1, L.dn.v, L.dn.s, b.PERM, (const int8_t *) b.APQ, b.APS, np, FFL, b.YD, D, D, pf_situo{});
            k_pf_moe_reduce<<<m, 256, 0, st>>>(b.YD, b.INV, b.WTS, b.PART[buf2], P.peer_out(c, buf2));
        }
        if (cap) {
            if (ok) ok = cap_end_launch(*cap, seg++, true) && cap_begin_all();
        } else {
            if (!P.pdirect()) P.push_part(buf2, m);
            E.exchange();
        }
        P.bnx++;
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ink2_card & K = E.C[c];
            pf_card & b = P.B[c];
            const lw & L = K.L[ip];
            hipStream_t st = K.st;
            k_vw_conv<<<dim3((D + 255) / 256, m), 256, 0, st>>>(
                    P.parts(c, buf2), L.fconv, K.hist, K.uh, b.X, nullptr,
                    meta_d[c], slot, H_F, 0);
        }
    }

    void verify_ms_wide(const ink2_engine::vstream * S_in, int ns) {
        ensure();
        E->vplan();
        ink2_engine & E = *this->E;
        ink2_pf & P = *this->EPF;
        vw_meta vm{};
        int toks[VR_W] = {};
        int nr = 0;
        vm.ns = ns;
        for (int s = 0; s < ns; s++) {
            vm.sb[s] = nr;
            for (int j = 0; j < S_in[s].n && nr < VR_W; j++, nr++) {
                const int p = S_in[s].pos + j;
                toks[nr] = S_in[s].toks[j];
                vm.tau[nr] = E.tau_at(p); vm.p[nr] = p;
                vm.krow[nr] = E.kv_row_slot(S_in[s].sl, p);
                vm.sl[nr] = S_in[s].sl; vm.rb[nr] = vm.sb[s];
            }
        }
        vm.sb[ns] = nr;
        vm.nr = nr;
        const int sg = ns >= 8 ? 5 : ns == 7 ? 4 : ns == 6 ? 3 : 1;
        const int natt = ns * HKVL * FL_NS;

        P.bnx = 0;
        last_captured = false;
        const bool use_graph = graph_ok && P.pdirect() && !qz_env_on("QZ_INK_NOGRAPH");
        const uint64_t gkey = ((uint64_t) nr << 6) | ((uint64_t) ns << 1) | (E.vtap ? 1ull : 0ull);

        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ink2_card & K = E.C[c];
            ICHECK(hipMemcpyAsync(meta_d[c], &vm, sizeof(vw_meta), hipMemcpyHostToDevice, K.st));
            ICHECK(hipMemcpyAsync(tok_d[c], toks, (size_t) nr * sizeof(int), hipMemcpyHostToDevice, K.st));
        }

        if (use_graph) {
            auto it = gcache.find(gkey);
            if (it != gcache.end()) {
                vw_graph & G = it->second;
                for (int s = 0; s < vw_graph::NSEG; s++) {
                    for (int c = 0; c < QZ_NC; c++) {
                        ICHECK(hipSetDevice(qz_dev_of(c)));
                        ICHECK(hipGraphLaunch(G.ex[s][c], E.C[c].st));
                    }
                    if (s + 1 < vw_graph::NSEG) E.exchange();
                }
                for (int c = 0; c < QZ_NC; c++) { ICHECK(hipSetDevice(qz_dev_of(c))); ICHECK(hipStreamSynchronize(E.C[c].st)); }
                E.n_ver++;
                return;
            }
        }

        vw_graph cap_g{};
        vw_graph * cap = nullptr;
        int seg = 0;
        bool cap_ok = false;
        if (use_graph && gseen[gkey]++ >= 1) {
            if (gcache.size() >= 32) free_graphs();
            cap_ok = cap_begin_all();
            if (cap_ok) { cap = &cap_g; last_captured = true; }
            else graph_ok = false;
        }

        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ink2_card & K = E.C[c];
            pf_card & b = P.B[c];
            k_pf_embed<<<nr, 256, 0, K.st>>>(tok_d[c], K.embd.v, K.embd.s, K.embd_norm, E.hp.eps, b.X);
        }

        ink2_engine::seq S;
        for (int il = 0; il < LOOP0; il++) {
            if (il == 5) tap_x(0, nr);
            layer(il, il, nr, natt, sg, S, cap, seg, cap_ok);
        }
        const ink2_engine::seq pre = S;
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ICHECK(hipMemcpyAsync(P.B[c].P, P.B[c].X, (size_t) nr * D * 4, hipMemcpyDeviceToDevice, E.C[c].st));
        }
        for (int pass = 0; pass < NPASS; pass++) {
            if (pass > 0) {
                const int bank = S.blocks[pre.blocks.size() + 1];
                const int ob = (pass - 1) & 1;
                for (int c = 0; c < QZ_NC; c++) {
                    ICHECK(hipSetDevice(qz_dev_of(c)));
                    ICHECK(hipMemcpyAsync(P.B[c].OUT[ob], P.B[c].X, (size_t) nr * D * 4, hipMemcpyDeviceToDevice, E.C[c].st));
                    ICHECK(hipMemcpyAsync(P.B[c].X, P.B[c].P, (size_t) nr * D * 4, hipMemcpyDeviceToDevice, E.C[c].st));
                }
                const int nblk = S.nblk;
                S = pre;
                S.nblk = nblk;
                S.bank = bank;
                S.bank_out = ob;
            }
            for (int ip = LOOP0; ip < LOOP1; ip++) {
                const int slot = pass == 0 ? ip : NL + (pass - 1) * (LOOP1 - LOOP0) + (ip - LOOP0);
                if ((pass == 1 && ip == 11) || (pass == 2 && ip == 17)) tap_x(pass, nr);
                layer(slot, ip, nr, natt, sg, S, cap, seg, cap_ok);
            }
        }
        S.bank = -1;
        for (int il = LOOP1; il < NL; il++) layer(il, il, nr, natt, sg, S, cap, seg, cap_ok);

        // Head for all nr rows: mix -> normq (+ tap 3 on card 0) -> head dgemm -> softcap -> top-K
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            ink2_card & K = E.C[c];
            pf_card & b = P.B[c];
            hipStream_t st = K.st;
            pfmix A{};
            int nst = 0;
            for (int ib : S.blocks) A.p[nst++] = b.BLK[ib];
            A.p[nst++] = b.X;
            A.n = nst;
            A.qy = K.out_q; A.m = 1; A.out = b.F; A.ostr = 0;
            launch_pf_mix<1>(nr, st, A);
            P.normq1(c, b.F, K.out_norm, b.FF, nr, c == 0 && E.vtap ? b.FN : nullptr);
            if (c == 0 && E.vtap)
                k_vw_copy_tap<<<dim3((D + 255) / 256, nr), 256, 0, st>>>(b.FN, E.vtap, 3);
            const dgjob hj{K.head.v, K.head.s, (const int8_t *) b.FF.q, b.FF.s, K.LOGV, K.nvalid, K.nvalid, D, nullptr};
            P.dgemm(c, {hj}, nr);
            k_vw_softcap<<<dim3((K.nvalid + 255) / 256, nr), 256, 0, st>>>(K.LOGV, K.nvalid, E.hp.softcap);
            qz_topk_rows<<<dim3(QZ_TOPK_NB, nr), 256, 0, st>>>(K.LOGV, K.nvalid, K.id0, K.vtk);
            const size_t ncopy = (size_t) nr * QZ_TOPK_NB * QZ_TOPK;
            ICHECK(hipMemcpyAsync(E.vtkp[c], K.vtk, ncopy * sizeof(float2), hipMemcpyDeviceToHost, st));
        }
        if (cap) {
            if (cap_ok) cap_ok = cap_end_launch(*cap, seg++, false);
            if (cap_ok && seg == vw_graph::NSEG) gcache[gkey] = cap_g;
            else { cap_g.free(); graph_ok = false; }
        }
        for (int c = 0; c < QZ_NC; c++) { ICHECK(hipSetDevice(qz_dev_of(c))); ICHECK(hipStreamSynchronize(E.C[c].st)); }
        E.n_ver++;
    }
};
