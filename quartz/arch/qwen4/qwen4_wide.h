#pragma once
// The wide verify's pieces (docs/continuous-batching-plan.md, performance track): one round
// over R rows from several streams, each stream's rows consecutive positions of its own
// sequence (its anchor and drafts), rows grouped by stream. Every row has its own args
// (Ap[r]: its slot's page table, rope shift and buffers) and position (q4w_meta.pos).
// The kernels are the graph verifier's (qwen4_verify_graph.h) with the row's own position and
// page table in place of row 0's pos0 + t, calling the same device functions, so a row's
// attention is bit-equal to the graph verifier's and the megakernel's for that row.
// Included inside namespace q40 from qwen4_engine.h, after qwen4_verify_graph.h.

constexpr int QW_MAX = 64;       // rows in a wide round
constexpr int QW_SROWS = 8;      // rows of one stream (the indexer scoring's waves)

struct q4w_meta {
    int R = 0, NS = 0;           // rows, streams
    int pos[QW_MAX] = {};        // each row's position
    int sb[QW_MAX + 1] = {};     // stream s holds rows sb[s] .. sb[s + 1] - 1
    int n_rep[QW_MAX] = {};      // accepted replay count per stream (0..Q4_TMAX-1)
    int tok[QW_MAX] = {};        // input token per row
    q4c_rows rows[QW_MAX] = {};  // PLE n-gram table rows per row
    int write_best = 0;          // 1 = argmax exchange (the picks to out_best)
    int write_logits = 0;        // 1 = every row's full logits (a sampled stream's rows)
    int nsr[QW_MAX] = {};        // the row's flash splits (0: the launch's ns); its stream's
                                 // in the graph verifier: Q4_FL_NS, or fewer once indexed
};

// ---- attention block (after the K/V and indexer projections) ----

// q / k norm and rope per row; the row's K and V into its page table's row
__global__ void __launch_bounds__(512) k_w_qknorm_rope(const q4c_args * Ap, const q4w_meta * wm, int il) {
    __shared__ float s_red[CY_W];
    __shared__ float s_x[HD];
    const q4c_layer & L = Ap[0].L[il];
    const int tid = threadIdx.x;
    const int u = blockIdx.x;
    const int t = u / (QR_HQL + 1), h = u % (QR_HQL + 1);
    const q4c_args & A = Ap[t];
    const int pos = wm->pos[t];
    const float eps = A.eps;
    const bool act = tid < HD;
    const float * src = h < QR_HQL ? A.qg + (size_t) h * 2 * HD : nullptr;
    const float xv = act ? (h < QR_HQL ? src[tid] : A.kr[tid]) : 0.f;
    const float ms = cy_bsum(xv * xv, s_red) / HD;
    if (act) s_x[tid] = xv / sqrtf(ms + eps) * (h < QR_HQL ? L.qn[tid] : L.kn[tid]);
    __syncthreads();
    if (act) {
        float o = s_x[tid];
        if (tid < ROPE) {
            const int i = tid % (ROPE / 2);
            const float th = (float) (pos + A.rope_shift) * powf(A.rope_base, -2.f * i / ROPE);
            const float c = cosf(th), sn = sinf(th);
            o = tid < ROPE / 2 ? s_x[i] * c - s_x[i + ROPE / 2] * sn : s_x[i] * sn + s_x[i + ROPE / 2] * c;
        }
        if (h < QR_HQL) A.q16[h * HD + tid] = __float2half(o);
        else { const int pr = q4_phys_row(A.ptab, pos); L.kc[(size_t) pr * HD + tid] = __float2half(o); L.vc[(size_t) pr * HD + tid] = __float2half(A.vr[tid]); }
    }
}

// the indexer's query per row (past QSA_FIRST; normed and roped in place, so qry = 0 leaves
// an already done one) and the pool a row completes
__global__ void __launch_bounds__(512) k_w_qsa_pool_query(const q4c_args * Ap, const q4w_meta * wm, int il, int qry) {
    const q4c_layer & L = Ap[0].L[il];
    if (!L.index.raw) return;
    const int t = blockIdx.x;
    const int wave = threadIdx.x >> 6;
    const int pos = wm->pos[t];
    if (qry && wave < NIDX && pos >= QSA_FIRST)
        cy_qsa_query(Ap[t], L.index, Ap[t].index_q + wave * IDXD, pos);
    if (wave == NIDX && (pos + 1) % CRATIO == 0)
        cy_qsa_pool(Ap[t], L.index, (pos + 1) / CRATIO - 1);
}

// k_v8_qsa_score per stream: grid (blocks, streams), a wave per row of the stream (at most
// QW_SROWS), the stream's rows sharing its pooled key tiles
__global__ void __launch_bounds__(QW_SROWS * 64) k_w_qsa_score(const q4c_args * Ap, const q4w_meta * wm, int il) {
    __shared__ __attribute__((aligned(16))) __half ks[QSG_SUB][8][QSG_PAD];
    const q4c_layer & L = Ap[0].L[il];
    if (!L.index.raw) return;
    const int s = blockIdx.y;
    const int r0 = wm->sb[s], n = wm->sb[s + 1] - r0;
    const int pos0 = wm->pos[r0];
    const int first = max(0, QSA_FIRST - pos0);
    if (first >= n) return;
    const int tid = threadIdx.x, w = tid >> 6, lane = tid & 63, c = lane & 7, slot = lane >> 3;
    const int last_complete = (pos0 + n) / CRATIO;
    const bool row_ok = w >= first && w < n;
    const int rend = row_ok ? (pos0 + w + 1) / CRATIO : 0;
    const q4c_args & A = Ap[r0 + (w < n ? w : 0)];
    float * const sc_row = A.index_scores;
    float qlo[NIDX][8], qhi[NIDX][8];
    const float * const qr = A.index_q;
    #pragma unroll
    for (int h = 0; h < NIDX; ++h) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            qlo[h][m] = row_ok ? qr[h * IDXD + c + 8 * m] : 0.f;
            qhi[h][m] = row_ok ? qr[h * IDXD + 64 + c + 8 * m] : 0.f;
        }
    }
    const int * const ptab = Ap[r0].ptab;
    const __half * const pooled = L.index.pooled;
    for (int base = blockIdx.x * QSG_SUB; base < last_complete; base += gridDim.x * QSG_SUB) {
        __syncthreads();
        for (int i = tid; i < QSG_SUB * (IDXD / 8); i += QW_SROWS * 64) {
            const int pl = i / (IDXD / 8), e0 = (i % (IDXD / 8)) * 8, pp = base + pl;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (pp < last_complete) v = *(const uint4 *) (pooled + (size_t) q4_phys_pool(ptab, pp) * IDXD + e0);
            const __half * hv = (const __half *) &v;
            const int m = (e0 & 63) >> 3, off = e0 >= 64 ? 8 : 0;
            #pragma unroll
            for (int cc = 0; cc < 8; ++cc) ks[pl][cc][off + m] = hv[cc];
        }
        __syncthreads();
        if (!row_ok) continue;
        const int nsub = min(QSG_SUB, last_complete - base);
        for (int pl = slot; pl < nsub; pl += 8) {
            const uint4 a = *(const uint4 *) &ks[pl][c][0], b = *(const uint4 *) &ks[pl][c][8];
            const __half * ha = (const __half *) &a, * hb = (const __half *) &b;
            float klo[8], khi[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) { klo[m] = __half2float(ha[m]); khi[m] = __half2float(hb[m]); }
            float sum = 0.f;
            #pragma unroll
            for (int h = 0; h < NIDX; ++h) {
                float tt[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) tt[m] = __builtin_fmaf(qlo[h][m], klo[m], __fmul_rn(khi[m], qhi[h][m]));
                float x = ((tt[0] + tt[4]) + (tt[2] + tt[6])) + ((tt[1] + tt[5]) + (tt[3] + tt[7]));
                x += qz_dpp<0x12c, false>(x);
                x += qz_dpp<0x4e, false>(x);
                x += qz_dpp<0xb1, false>(x);
                sum += fmaxf(0.f, x);
            }
            const int pp = base + pl;
            if (c == 0 && pp < rend) sc_row[pp] = sum;
        }
    }
}

__global__ void __launch_bounds__(512) k_w_qsa_select_compact(const q4c_args * Ap, const q4w_meta * wm, int il) {
    __shared__ union {
        qsa_sort<CY_T>::storage_type index_sort;
        qsa_radix_storage<CY_T> index_radix;
        qsa_fast12_storage fast12;
    } sm;
    const q4c_layer & L = Ap[0].L[il];
    if (!L.index.raw) return;
    const int t = blockIdx.x;
    const int pos = wm->pos[t];
    if (pos < QSA_FIRST) return;
    const q4c_args & A = Ap[t];
    const int complete = (pos + 1) / CRATIO;
    if (complete <= QSA_SHORT_POOLS) {
        qsa_select<CY_T>(A.index_scores, A.index_keep, complete, sm.index_sort);
        if (A.index_gather) {
            __syncthreads();
            qsa_compact<CY_T>(A.index_keep, complete, A.index_list);
        }
    } else if (A.index_gather) {
        qsa_select_fast12(A.index_scores, A.index_keep, complete, sm.fast12, A.index_list);
    } else {
        qsa_select_large<CY_T, true>(A.index_scores, A.index_keep, complete, sm.index_radix, nullptr);
    }
}

// split-K flash per row: grid (ns, R)
__global__ void __launch_bounds__(512) k_w_flash(const q4c_args * Ap, const q4w_meta * wm, int il, int ns) {
    __shared__ __half s_buf[Q4_FL_TP * HD];
    __shared__ __half s_pw[QR_HQL * Q4_FL_TP];
    const q4c_layer & L = Ap[0].L[il];
    const int t = blockIdx.y;
    const q4c_args & A = Ap[t];
    const int pos = wm->pos[t];
    if (wm->nsr[t] > 0) ns = wm->nsr[t];
    const bool use_sp = L.index.raw && pos >= QSA_FIRST;
    const uint8_t * keep_t = use_sp ? A.index_keep : nullptr;
    const int * list_t = (use_sp && A.index_gather) ? A.index_list : nullptr;
    cy_fl_flash(L.kc, L.vc, A.q16, A.fl_pm, A.fl_pl, A.fl_pacc, pos,
                s_buf, s_pw, threadIdx.x, ns, keep_t, list_t, A.ptab);
}

// the splits' merge and the output gate per (row, head)
__global__ void __launch_bounds__(256) k_w_flash_reduce(const q4c_args * Ap, const q4w_meta * wm, int il, int ns) {
    __shared__ float s_ws[65];
    const int tid = threadIdx.x;
    const int u = blockIdx.x;
    const int t = u / QR_HQL, h = u % QR_HQL;
    const q4c_args & A = Ap[t];
    const int pos = wm->pos[t];
    if (wm->nsr[t] > 0) ns = wm->nsr[t];
    const bool row_g = Ap[0].L[il].index.raw && A.index_gather && pos >= QSA_FIRST;
    const int npv = row_g ? A.index_list[0] * CRATIO + (pos + 1) % CRATIO : (pos + 1);
    const int ntile = (npv + Q4_FL_TP - 1) / Q4_FL_TP;
    const int ns_act = ntile < ns ? ntile : ns;
    const size_t base = (size_t) h * ns;
    if (tid < 64) {
        const float mi = tid < ns_act ? A.fl_pm[base + tid] : Q4_FBIG;
        const float M = cy_fl_wmax(mi);
        const float wgt = tid < ns_act && mi > Q4_FBIG ? __builtin_amdgcn_exp2f(mi - M) : 0.f;
        s_ws[tid] = wgt;
        const float Lsum = qz_wsum_dpp(tid < ns_act ? wgt * A.fl_pl[base + tid] : 0.f);
        if (tid == 0) s_ws[64] = Lsum > 0.f ? 1.f / Lsum : 0.f;
    }
    __syncthreads();
    if (tid < HD) {
        float os = 0.f;
        for (int s = 0; s < ns_act; s++)
            if (s_ws[s] > 0.f) os += s_ws[s] * A.fl_pacc[(base + s) * HD + tid];
        os *= s_ws[64];
        const float g = A.qg[(size_t) h * 2 * HD + HD + tid];
        A.ao[h * HD + tid] = os * qr_sigm(g);
    }
}

// the attention block of layer il for the round (the q / k / v and indexer projections
// already in each row's qg / kr / vr / index_q, and the index keys stored): ao per row.
// ns: the flash splits (the graph verifier's choice for the same rows keeps it bit-equal)
static inline void q4w_attn(const q4c_args * Ap, const q4w_meta * wm, const q4w_meta & mh, int il, bool indexed,
                            int ncu, int ns, hipStream_t st, bool query = true) {
    const int R = mh.R;
    hipLaunchKernelGGL(k_w_qknorm_rope, dim3(R * (QR_HQL + 1)), dim3(512), 0, st, Ap, wm, il);
    if (indexed) {
        hipLaunchKernelGGL(k_w_qsa_pool_query, dim3(R), dim3(512), 0, st, Ap, wm, il, query ? 1 : 0);
        hipLaunchKernelGGL(k_w_qsa_score, dim3(ncu, mh.NS), dim3(QW_SROWS * 64), 0, st, Ap, wm, il);
        hipLaunchKernelGGL(k_w_qsa_select_compact, dim3(R), dim3(512), 0, st, Ap, wm, il);
    }
    hipLaunchKernelGGL(k_w_flash, dim3(ns, R), dim3(512), 0, st, Ap, wm, il, ns);
    hipLaunchKernelGGL(k_w_flash_reduce, dim3(R * QR_HQL), dim3(256), 0, st, Ap, wm, il, ns);
}

// ---- MoE (the graph verifier's kernels at up to QW_G rows a launch) ----
constexpr int QW_G = 24;   // the most rows a wide round holds (17 .. 24: three groups of 8)
using q4w_ws = q4_vws<QW_G>;

// the MoE of layer il for rows 0 .. nr - 1 (nr <= VT): each row's mixed (the router and the
// shared expert's gate) and ws->aq / as (its quantized mixed) in, its part out. A row's
// sums are the graph verifier's for that row, whatever the others in the launch.
// mark(k): an optional hook between the kernels (k = 0..4: router, top-k, gate/up, quant, down)
// VT: the rows the kernels hold (8, 16 or 24), at most the workspace's
template <int VT, class WS = q4_vws<VT>>
static inline void q4w_moe(const q4c_args * Ap, WS * ws, int il, int nr, hipStream_t st,
                           const std::function<void(int)> & mark = nullptr) {
    constexpr int FSL = FFS / 2;
    auto mk = [&](int k) { if (mark) mark(k); };
    if constexpr (VT > 8) {
        constexpr int NG = (VT + 7) / 8;   // row groups of 8
        hipLaunchKernelGGL((k_v8_moe_gsus_router_wide<VT, WS>), dim3(48 * NG + 1), dim3(512), 0, st, Ap, ws, il, nr);
        mk(0);
        hipLaunchKernelGGL((k_v8_moe_topk_dedup<VT, WS>), dim3(1), dim3((VT > 16 ? 16 : VT) * 64), 0, st, Ap, ws, nr);
        mk(1);
        hipLaunchKernelGGL((k_v8_moe_geue_wide<VT, WS>), dim3(VT > 16 ? 60 : 120), dim3(VT > 16 ? 1024 : 512), 0, st, Ap, ws, il);
        mk(2);
        hipLaunchKernelGGL(k_v8_moe_quant<WS>, dim3(nr), dim3(512), 0, st, Ap, ws);
        mk(3);
        hipLaunchKernelGGL((k_v8_moe_down_wide<VT, WS>), dim3(60, NG), dim3(576), 0, st, Ap, ws, il, nr);
        mk(4);
    } else {
        hipLaunchKernelGGL((k_v8_moe_gsus_router<VT, WS>), dim3(((FSL / 2) + NE + 1 + 3) / 4), dim3(256), 0, st, Ap, ws, il, nr);
        mk(0);
        hipLaunchKernelGGL((k_v8_moe_topk_dedup<VT, WS>), dim3(1), dim3(VT * 64), 0, st, Ap, ws, nr);
        mk(1);
        hipLaunchKernelGGL((k_v8_moe_geue<VT, WS>), dim3(120), dim3(512), 0, st, Ap, ws, il);
        mk(2);
        hipLaunchKernelGGL(k_v8_moe_quant<WS>, dim3(nr), dim3(512), 0, st, Ap, ws);
        mk(3);
        hipLaunchKernelGGL((k_v8_moe_down<VT, WS>), dim3(128), dim3(256), 0, st, Ap, ws, il, nr);
        mk(4);
    }
}

// ---- Wide dense kernels (up to QW_G = 16 rows, runtime nr) ----

// Embed + snapshot starting xseq: grid (D/256, nr), block 256
__global__ void __launch_bounds__(256) k_w_embed(const q4c_args * Ap, q4w_ws * ws, const q4w_meta * wm) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
        ws->xseq0 = *(volatile unsigned int *) Ap[0].xseq;
    if (i < D) {
        const auto & A = Ap[t];
        const int tok = wm->tok[t];
        const float v = (float) A.emb_v[(int64_t) tok * A.emb_ld + i]
                      * __half2float(A.emb_s[(int64_t) tok * (D / 32) + i / 32]);
        #pragma unroll
        for (int h = 0; h < HC; ++h) A.R[h * D + i] = v;
    }
}

// Multi-stream PLE commit: grid (HCD/256, NS), block 256
__global__ void __launch_bounds__(256) k_w_ple_commit(const q4c_args * Ap, const q4w_meta * wm) {
    constexpr int DIL = NGRAM, HIST = 3 * DIL;
    const int s = blockIdx.y;
    const int n_rep = wm->n_rep[s];
    if (n_rep <= 0) return;
    const int r0 = wm->sb[s];
    const int pos0 = wm->pos[r0];
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HCD) return;
    const auto & A0 = Ap[r0];
    for (int r = 0; r < n_rep; ++r)
        A0.ple_hist[(size_t) ((pos0 - n_rep + r) % HIST) * HCD + c] = A0.ple_pending[(size_t) r * HCD + c];
}

// Wide PLE gather: grid (nr * PLE_HEADS), block PLE_DIM (128)
__global__ void __launch_bounds__(128) k_w_ple_gather(const q4c_args * Ap, const q4w_meta * wm) {
    const int u = blockIdx.x;
    const int t = u / PLE_HEADS, ph = u % PLE_HEADS;
    const int tid = threadIdx.x;
    const auto & A0 = Ap[0];
    const int64_t r = wm->rows[t].r[ph];
    Ap[t].emb[ph * PLE_DIM + tid] = (float) A0.ple_v[r * A0.ple_ld + tid]
                                  * __half2float(A0.ple_s[r * (PLE_DIM / 32) + tid / 32]);
}

// Wide PLE gate: grid (nr), block 512
__global__ void __launch_bounds__(512) k_w_ple_gate(const q4c_args * Ap, q4w_ws * ws) {
    __shared__ float s_red[CY_W];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const auto & A0 = Ap[0];
    const float eps = A0.eps;
    float vv = 0.f;
    for (int i = tid; i < D; i += 512) vv += Ap[t].val[i] * Ap[t].val[i];
    const float vss = cy_bsum(vv, s_red);
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        float a = 0.f, b = 0.f;
        for (int i = tid; i < D; i += 512) {
            const float k = Ap[t].key[s * D + i], x = Ap[t].R[s * D + i];
            a += k * k; b += x * x;
        }
        a = cy_bsum(a, s_red); b = cy_bsum(b, s_red);
        const float ik = 1.f / sqrtf(a / D + eps), iq = 1.f / sqrtf(b / D + eps);
        float dt = 0.f;
        for (int i = tid; i < D; i += 512)
            dt += (Ap[t].key[s * D + i] * ik * A0.pnk[s * D + i]) * (Ap[t].R[s * D + i] * iq * A0.pnq[s * D + i]);
        dt = cy_bsum(dt, s_red) * (1.f / sqrtf((float) D));
        const float mag = sqrtf(fmaxf(fabsf(dt), 1e-6f));
        const float g = qr_sigm(dt > 0.f ? mag : (dt < 0.f ? -mag : 0.f));
        if (tid == 0) {
            ws->ple_g[t * HC + s] = g;
            ws->ple_inv[t * HC + s] = 1.f / sqrtf(g * g * vss / D + eps);
        }
    }
}

// Multi-stream PLE conv: grid (HCD/256, NS), block 256
__global__ void __launch_bounds__(256) k_w_ple_conv(const q4c_args * Ap, const q4w_ws * ws, const q4w_meta * wm) {
    constexpr int DIL = NGRAM, HIST = 3 * DIL;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HCD) return;
    const int st = blockIdx.y;
    const int r0 = wm->sb[st], T = wm->sb[st + 1] - r0;
    const int pos0 = wm->pos[r0];
    const auto & A0 = Ap[r0];
    const int s = c / D;
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int row = r0 + t;
        const int pos = pos0 + t;
        const float gated = Ap[row].val[c % D] * ws->ple_g[row * HC + s];
        const float xn = gated * ws->ple_inv[row * HC + s] * A0.pnc[c];
        float o = __half2float(A0.pconv[(size_t) c * 4 + 3]) * xn;
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            const int back = (3 - k) * DIL;
            const float xh = pos < back ? 0.f
                           : (t > back ? A0.ple_pending[(size_t) (t - back - 1) * HCD + c]
                                       : A0.ple_hist[(size_t) ((pos - back) % HIST) * HCD + c]);
            o += __half2float(A0.pconv[(size_t) c * 4 + k]) * xh;
        }
        if (t == 0) A0.ple_hist[(size_t) (pos % HIST) * HCD + c] = xn;
        else        A0.ple_pending[(size_t) (t - 1) * HCD + c] = xn;
        Ap[row].R[c] += gated + qr_silu(o);
    }
}

// Wide hc_di: 120 blocks x 512 threads (interleaved 2x8 row halves: 60 blocks per half, exact 2 blocks/CU = 16 waves/CU).
// Each half caches qat[8]/sat[8] once in VGPRs (zero pointer chases inside r loop, <=64 VGPRs, 0 spills)
// and shares L.hc_di (2.1 MB/sublayer) in the 4 MB L2 cache across concurrent half-pairs.
// Wide hc_di: 120 blocks x 512 threads (2 blocks/CU = 16 waves/CU, 63 VGPRs, 0 spills).
// Same-CU paired 8-row halves (half = blockIdx.x & 1, blk = blockIdx.x >> 1) share L.hc_di in L1/L2.
// Even/odd lane pairing packs rows (2p, 2p+1) into (even, odd) lanes, halving cy_wsum_even32_batch
// and scale/cvt math; 1-ahead weight prefetch overlaps HBM loads with reduction + __syncthreads().
constexpr int QW_DI_R = 5;   // k_w_hc_di's rows a block pair, N <= 60 * 5
template <int NG = 2>
__global__ void __launch_bounds__(512, 2) k_w_hc_di(const q4c_args * Ap, const char * dv_base,
                                                     const __half * ds_base, int64_t ldv, int N, int nr) {
    constexpr int H = 8;
    const int half = blockIdx.x % NG;   // its group of 8 rows (adjacent blocks: the same weights)
    const int blk = blockIdx.x / NG;
    const int nblk = gridDim.x / NG;
    const int t0 = half * H;
    if (t0 >= nr) return;
    const int nrem = (nr - t0) < H ? (nr - t0) : H;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    // the output pointer of this thread's (row, sum) at the end, loaded now, used last
    float * li_out = (tid < QW_DI_R * H) ? Ap[t0 + ((tid % H) < nrem ? (tid % H) : 0)].li : nullptr;
    const int base = wave * 1024 + lane * 16;
    const int k32 = lane >> 1;
    const int zi = lane & 1;
    const bool odd = zi != 0;
    const unsigned int voff = (unsigned int) base;
    const unsigned int soff = (unsigned int) ((wave * 32 + k32) * 2);
    // the rows' activations through scalar row pointers (buffer loads: no FLAT load in
    // flight, no vector pointer chase before the weights)
    uint4 qat[H];
    float sat_p[H / 2];
    #pragma unroll
    for (int t = 0; t < H; ++t) {
        const int idx = __builtin_amdgcn_readfirstlane((t < nrem) ? (t0 + t) : 0);
        const __amdgpu_buffer_rsrc_t ra = __builtin_amdgcn_make_buffer_rsrc((void *) Ap[idx].aq8k, (short) 0, HCD, 0x00027000);
        qat[t] = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(ra, (unsigned int) base, 0, 0));
    }
    #pragma unroll
    for (int p = 0; p < H / 2; ++p) {
        const int ie = __builtin_amdgcn_readfirstlane((2 * p < nrem) ? (t0 + 2 * p) : 0);
        const int io = __builtin_amdgcn_readfirstlane((2 * p + 1 < nrem) ? (t0 + 2 * p + 1) : 0);
        const __amdgpu_buffer_rsrc_t re = __builtin_amdgcn_make_buffer_rsrc((void *) Ap[ie].as8k, (short) 0, HCD / 8, 0x00027000);
        const __amdgpu_buffer_rsrc_t ro = __builtin_amdgcn_make_buffer_rsrc((void *) Ap[io].as8k, (short) 0, HCD / 8, 0x00027000);
        const unsigned int so = (unsigned int) ((wave * 32 + k32) * 4);
        const float se = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(re, so, 0, 0));
        const float sv = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(ro, so, 0, 0));
        sat_p[p] = odd ? sv : se;
    }

    auto ld_row = [&](int r, qz_v4u & w, unsigned short & sh) {
        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r);
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dv_base + rb * ldv), (short) 0, HCD, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (ds_base + rb * 256), (short) 0, 512, 0x00027000);
        w  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 1));
        sh = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 0);
    };

    if (blk >= N) return;
    // the block's rows blk + i * nblk (at most QW_DI_R: N <= 300 at 60 pairs), each with its
    // own LDS sums, one barrier after all of them: the 1-ahead prefetch flows across rows
    // (a barrier waits on every load in flight). Unrolled, two buffers, no register copies.
    __shared__ float s_red5[QW_DI_R][H][CY_W];
    qz_v4u wbuf[2];
    unsigned short shbuf[2];
    ld_row(blk, wbuf[0], shbuf[0]);
    #pragma unroll
    for (int i = 0; i < QW_DI_R; ++i) {
        const int r = blk + i * nblk;
        if (r >= N) break;
        const int r_nxt = r + nblk;
        if (i + 1 < QW_DI_R && r_nxt < N) ld_row(r_nxt, wbuf[(i + 1) & 1], shbuf[(i + 1) & 1]);
        const qz_v4u w_cur = wbuf[i & 1];
        const float sw = __half2float(__ushort_as_half(shbuf[i & 1]));
        float acc[H / 2];
        #pragma unroll
        for (int p = 0; p < H / 2; ++p) {
            int dt0 = 0, dt1 = 0;
            DOT4(dt0, w_cur.x, qat[2 * p].x);     DOT4(dt1, w_cur.x, qat[2 * p + 1].x);
            DOT4(dt0, w_cur.y, qat[2 * p].y);     DOT4(dt1, w_cur.y, qat[2 * p + 1].y);
            DOT4(dt0, w_cur.z, qat[2 * p].z);     DOT4(dt1, w_cur.z, qat[2 * p + 1].z);
            DOT4(dt0, w_cur.w, qat[2 * p].w);     DOT4(dt1, w_cur.w, qat[2 * p + 1].w);
            dt0 += __builtin_amdgcn_update_dpp(0, dt0, 0xB1, 0xF, 0xF, true);
            dt1 += __builtin_amdgcn_update_dpp(0, dt1, 0xB1, 0xF, 0xF, true);
            const int dt = odd ? dt1 : dt0;
            acc[p] = (float) dt * sw * sat_p[p];
        }
        cy_wsum_even32_batch<H / 2>(acc);
        if (lane < 2) {
            #pragma unroll
            for (int p = 0; p < H / 2; ++p) s_red5[i][2 * p + lane][wave] = acc[p];
        }
    }
    __syncthreads();
    if (tid < QW_DI_R * H) {
        const int i = tid / H, t = tid % H;
        const int r = blk + i * nblk;
        if (r < N && t < nrem) {
            float s = 0.f;
            #pragma unroll
            for (int wv = 0; wv < CY_W; wv++) s += s_red5[i][t][wv];
            li_out[r] = s;
        }
    }
}

// Wide quant_hcr: grid 2, block 512 (2 CUs in parallel, 8 waves/block = exact same latency as 8-row!)
__global__ void __launch_bounds__(512) k_w_quant_hcr(const q4c_args * Ap, q4w_ws * ws, int has_inj, int nr) {
    const int tid = threadIdx.x, t = blockIdx.x * 8 + (tid >> 6), lane = tid & 63;
    if (t >= nr) return;
    const float4 li4 = ((const float4 *) Ap[t].li)[lane];
    const float x0 = qr_silu(li4.x * (1.f / HC)), x1 = qr_silu(li4.y * (1.f / HC));
    const float x2 = qr_silu(li4.z * (1.f / HC)), x3 = qr_silu(li4.w * (1.f / HC));
    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.f;
    const float id = am > 0.f ? 127.f / am : 0.f;
    ((unsigned int *) (ws->hcr_aq + t * HCR))[lane] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                    | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                    | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                    | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
    if ((lane & 7) == 0) ws->hcr_as[t * (HCR / 32) + (lane >> 3)] = qz_q8_scale(d);
    if (has_inj && lane < HC) Ap[t].inj[lane] = Ap[t].li[HCR + lane] * (1.f / HC);
}

// Wide hc_up: dim3(2 * (D/32)) x 256 threads (128 blocks, interleaved halves sharing L.hc_up in L2).
// Matches k_v8_hc_up<8> 2-c-at-a-time ILP, 3.5 KB LDS, 0 spills, s_R[8] cached in LDS, fused quant_d<0> + df_taps.
template <int NG = 2>
__global__ void __launch_bounds__(256) k_w_hc_up(const q4c_args * Ap, q4w_ws * ws,
                                                  const float * nw, const char * uv_base,
                                                  const __half * us_base, int64_t uldv, int tap, int nr) {
    constexpr int H = 8;
    const int half = blockIdx.x % NG;   // its group of 8 rows (adjacent blocks: the same weights)
    const int bx = blockIdx.x / NG;
    const int t0 = half * H;
    if (t0 >= nr) return;
    const int nrem = (nr - t0) < H ? (nr - t0) : H;

    __shared__ int8_t s_aq[H * HCR];
    __shared__ float s_as[H * (HCR / 32)];
    __shared__ float s_inv[H][HC];
    __shared__ float s_mix[H][32];
    __shared__ const float * s_R[H];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    for (int i = tid; i < (nrem * HCR) / 4; i += 256)
        ((unsigned int *) s_aq)[i] = ((const unsigned int *) (ws->hcr_aq + t0 * HCR))[i];
    if (tid < nrem * (HCR / 32)) s_as[tid] = ws->hcr_as[t0 * (HCR / 32) + tid];
    if (tid < nrem * HC) s_inv[tid / HC][tid % HC] = Ap[t0 + tid / HC].inv[tid % HC];
    if (tid < H) s_R[tid] = Ap[(tid < nrem) ? (t0 + tid) : 0].R;
    __syncthreads();

    const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
    const int d0 = (bx * 4 + wave) * 8;
    const int d = d0 + sub;
    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
    const unsigned int voff = (unsigned int) (sub * (int) uldv + li * 16);
    const unsigned int soff = (unsigned int) ((sub * 8 + k32) * 2);
    const unsigned int vlim = (unsigned int) (8 * uldv);

    float acc_m[H];
    #pragma unroll
    for (int t = 0; t < H; ++t) acc_m[t] = 0.f;
    #pragma unroll
    for (int c0 = 0; c0 < HC; c0 += 2) {
        const int64_t p0 = (int64_t) c0 * D + db, p1 = (int64_t) (c0 + 1) * D + db;
        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p0 * uldv), (short) 0, vlim, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p0 * 8), (short) 0, 128, 0x00027000);
        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p1 * uldv), (short) 0, vlim, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p1 * 8), (short) 0, 128, 0x00027000);
        qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 1));
        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff + 128u, 0, 1));
        const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 0);
        const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff + 8u, 0, 0);
        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 1));
        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff + 128u, 0, 1));
        const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 0);
        const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff + 8u, 0, 0);
        asm volatile ("" : "+v"(w0a.x) : "v"(w1b.w), "v"(sh1b));
        const float sw0a = __half2float(__ushort_as_half(sh0a));
        const float sw0b = __half2float(__ushort_as_half(sh0b));
        const float sw1a = __half2float(__ushort_as_half(sh1a));
        const float sw1b = __half2float(__ushort_as_half(sh1b));
        const bool odd = (li & 1) != 0;
        float g0[H / 2], g1[H / 2];
        #pragma unroll
        for (int p = 0; p < H / 2; ++p) {
            const int te = 2 * p, to = 2 * p + 1;
            const uint4 a0e = *(const uint4 *) (s_aq + te * HCR + li * 16);
            const uint4 a1e = *(const uint4 *) (s_aq + te * HCR + 128 + li * 16);
            int dt0ae = 0, dt0be = 0, dt1ae = 0, dt1be = 0;
            DOT4(dt0ae, w0a.x, a0e.x); DOT4(dt0ae, w0a.y, a0e.y); DOT4(dt0ae, w0a.z, a0e.z); DOT4(dt0ae, w0a.w, a0e.w);
            DOT4(dt0be, w0b.x, a1e.x); DOT4(dt0be, w0b.y, a1e.y); DOT4(dt0be, w0b.z, a1e.z); DOT4(dt0be, w0b.w, a1e.w);
            DOT4(dt1ae, w1a.x, a0e.x); DOT4(dt1ae, w1a.y, a0e.y); DOT4(dt1ae, w1a.z, a0e.z); DOT4(dt1ae, w1a.w, a0e.w);
            DOT4(dt1be, w1b.x, a1e.x); DOT4(dt1be, w1b.y, a1e.y); DOT4(dt1be, w1b.z, a1e.z); DOT4(dt1be, w1b.w, a1e.w);
            const uint4 a0o = *(const uint4 *) (s_aq + to * HCR + li * 16);
            const uint4 a1o = *(const uint4 *) (s_aq + to * HCR + 128 + li * 16);
            int dt0ao = 0, dt0bo = 0, dt1ao = 0, dt1bo = 0;
            DOT4(dt0ao, w0a.x, a0o.x); DOT4(dt0ao, w0a.y, a0o.y); DOT4(dt0ao, w0a.z, a0o.z); DOT4(dt0ao, w0a.w, a0o.w);
            DOT4(dt0bo, w0b.x, a1o.x); DOT4(dt0bo, w0b.y, a1o.y); DOT4(dt0bo, w0b.z, a1o.z); DOT4(dt0bo, w0b.w, a1o.w);
            DOT4(dt1ao, w1a.x, a0o.x); DOT4(dt1ao, w1a.y, a0o.y); DOT4(dt1ao, w1a.z, a0o.z); DOT4(dt1ao, w1a.w, a0o.w);
            DOT4(dt1bo, w1b.x, a1o.x); DOT4(dt1bo, w1b.y, a1o.y); DOT4(dt1bo, w1b.z, a1o.z); DOT4(dt1bo, w1b.w, a1o.w);
            dt0ae += __builtin_amdgcn_update_dpp(0, dt0ae, 0xB1, 0xF, 0xF, true);
            dt0be += __builtin_amdgcn_update_dpp(0, dt0be, 0xB1, 0xF, 0xF, true);
            dt1ae += __builtin_amdgcn_update_dpp(0, dt1ae, 0xB1, 0xF, 0xF, true);
            dt1be += __builtin_amdgcn_update_dpp(0, dt1be, 0xB1, 0xF, 0xF, true);
            dt0ao += __builtin_amdgcn_update_dpp(0, dt0ao, 0xB1, 0xF, 0xF, true);
            dt0bo += __builtin_amdgcn_update_dpp(0, dt0bo, 0xB1, 0xF, 0xF, true);
            dt1ao += __builtin_amdgcn_update_dpp(0, dt1ao, 0xB1, 0xF, 0xF, true);
            dt1bo += __builtin_amdgcn_update_dpp(0, dt1bo, 0xB1, 0xF, 0xF, true);
            const int dt0a = odd ? dt0ao : dt0ae;
            const int dt0b = odd ? dt0bo : dt0be;
            const int dt1a = odd ? dt1ao : dt1ae;
            const int dt1b = odd ? dt1bo : dt1be;
            const int tp = 2 * p + (li & 1);
            const float sa0 = s_as[tp * (HCR / 32) + k32];
            const float sa1 = s_as[tp * (HCR / 32) + 4 + k32];
            g0[p] = (float) dt0a * sw0a * sa0 + (float) dt0b * sw0b * sa1;
            g1[p] = (float) dt1a * sw1a * sa0 + (float) dt1b * sw1b * sa1;
            g0[p] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g0[p]), 0x4E, 0xF, 0xF, true));
            g1[p] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g1[p]), 0x4E, 0xF, 0xF, true));
        }
        float s0_e[H / 2], s0_o[H / 2], s1_e[H / 2], s1_o[H / 2];
        #pragma unroll
        for (int p = 0; p < H / 2; ++p) {
            const float v0 = g0[p] + __shfl_xor(g0[p], 4, 8);
            const float v1 = g1[p] + __shfl_xor(g1[p], 4, 8);
            s0_e[p] = v0;
            s0_o[p] = qz_dpp<0xB1>(v0);
            s1_e[p] = v1;
            s1_o[p] = qz_dpp<0xB1>(v1);
        }
        if (li == 0 && d < D) {
            const int64_t pc0 = (int64_t) c0 * D + d, pc1 = (int64_t) (c0 + 1) * D + d;
            const float nw0 = nw[pc0], nw1 = nw[pc1];
            float r0[H], r1[H];
            #pragma unroll
            for (int t = 0; t < H; ++t) {
                const float * Rt = s_R[t];
                r0[t] = Rt[pc0];
                r1[t] = Rt[pc1];
            }
            #pragma unroll
            for (int p = 0; p < H / 2; ++p) {
                const int te = 2 * p, to = 2 * p + 1;
                acc_m[te] += (r0[te] * s_inv[te][c0] * nw0) * qr_sigm(s0_e[p]);
                acc_m[te] += (r1[te] * s_inv[te][c0 + 1] * nw1) * qr_sigm(s1_e[p]);
                acc_m[to] += (r0[to] * s_inv[to][c0] * nw0) * qr_sigm(s0_o[p]);
                acc_m[to] += (r1[to] * s_inv[to][c0 + 1] * nw1) * qr_sigm(s1_o[p]);
            }
        }
    }
    if (li == 0 && d < D) {
        const int local_d = wave * 8 + sub;
        #pragma unroll
        for (int t = 0; t < H; ++t) {
            if (t >= nrem) break;
            const float mv = acc_m[t] * (1.f / HC);
            Ap[t0 + t].mixed[d] = mv;
            if (tap >= 0 && Ap[0].df_taps)
                Ap[0].df_taps[((size_t) (t0 + t) * 5 + tap) * D + d] = mv;
            s_mix[t][local_d] = mv;
        }
    }
    __syncthreads();
    if (tid < nrem * 32) {
        const int t = tid >> 5;
        const int j = tid & 31;
        const float x = s_mix[t][j];
        float am = fabsf(x);
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        const float sc = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ws->aq[(t0 + t) * D + bx * 32 + j] = (int8_t) qz_q8_code(x, id);
        if (j == 0) ws->as[(t0 + t) * (D / 32) + bx] = qz_q8_scale(sc);
    }
}

// Single-pass 16-row K=2048 GEMV: 60 blocks x 1024 threads (1 block/CU = 16 waves/CU, <= 64 VGPRs, 0 spills!).
// Reads weights ONCE (vs 2x in paired 120x512) and packs rows (0..7, 8..15) into (even, odd) lanes
// via w_isa_dot8x2_pair, halving v_cvt, v_mul, v_add, scale reads, and v8_tsum_even<16>.
__device__ __forceinline__ void w_isa_dot8x2_pair(
        const qz_v4u & w0, const qz_v4u & w1, float sw0, float sw1,
        unsigned int lds_a0, unsigned int lds_a1, unsigned int lds_s_lo,
        bool odd_lane, float (&fv)[16], bool first) {
    uint4 s4, a0, a1;
    asm volatile(
        "ds_read_b128 %0, %3 offset:0\n\t"
        "ds_read_b128 %1, %4 offset:0\n\t"
        "ds_read_b128 %2, %5 offset:0\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        : "=&v"(s4), "=&v"(a0), "=&v"(a1)
        : "v"(lds_s_lo), "v"(lds_a0), "v"(lds_a1)
        : "memory");

    auto step_t = [&, lds_a0, lds_a1, lds_s_lo](auto T_c, auto NEXT_OFF_c, auto LOAD_S_HI_c, float sat) {
        constexpr int T = decltype(T_c)::value;
        constexpr int NEXT_OFF = decltype(NEXT_OFF_c)::value;
        constexpr bool LOAD_S_HI = decltype(LOAD_S_HI_c)::value;
        int d0_0, d1_0, d0_1, d1_1;
        asm volatile(
            "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
            "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
            "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
            "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
            "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            : "=&v"(d0_0), "=&v"(d1_0)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(a0.x), "v"(a0.y), "v"(a0.z), "v"(a0.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        if constexpr (NEXT_OFF > 0) {
            asm volatile(
                "ds_read_b128 %0, %1 offset:%2\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                : "=&v"(a0) : "v"(lds_a0), "n"(NEXT_OFF) : "memory");
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
        asm volatile(
            "v_dot4_i32_i8 %0, %4, %8, 0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, 0\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            "v_dot4_i32_i8 %0, %6, %10, %0\n\t"
            "v_dot4_i32_i8 %1, %14, %10, %1\n\t"
            "v_dot4_i32_i8 %0, %7, %11, %0\n\t"
            "v_dot4_i32_i8 %1, %15, %11, %1\n\t"
            "v_add_u32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(d0_1), "=&v"(d1_1), "+v"(d0_0), "+v"(d1_0)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(a1.x), "v"(a1.y), "v"(a1.z), "v"(a1.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        const int d0 = odd_lane ? d0_1 : d0_0;
        const int d1 = odd_lane ? d1_1 : d1_0;
        const float p0 = ((float) d0 * sw0) * sat;
        const float p1 = ((float) d1 * sw1) * sat;
        if (first) {
            fv[2 * T]     = p0;
            fv[2 * T + 1] = p1;
        } else {
            fv[2 * T]     = fv[2 * T] + p0;
            fv[2 * T + 1] = fv[2 * T + 1] + p1;
        }
        if constexpr (LOAD_S_HI) {
            const unsigned lds_s_hi = lds_s_lo ^ 16u;
            asm volatile("ds_read_b128 %0, %1 offset:0\n\t" : "=&v"(s4) : "v"(lds_s_hi) : "memory");
        }
        if constexpr (NEXT_OFF > 0) {
            asm volatile(
                "ds_read_b128 %0, %1 offset:%2\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                : "=&v"(a1) : "v"(lds_a1), "n"(NEXT_OFF) : "memory");
        }
    };

    const float * sp = reinterpret_cast<const float *>(&s4);
    step_t(std::integral_constant<int, 0>{}, std::integral_constant<int, 2048>{},  std::false_type{}, sp[0]);
    step_t(std::integral_constant<int, 1>{}, std::integral_constant<int, 4096>{},  std::false_type{}, sp[1]);
    step_t(std::integral_constant<int, 2>{}, std::integral_constant<int, 6144>{},  std::false_type{}, sp[2]);
    step_t(std::integral_constant<int, 3>{}, std::integral_constant<int, 8192>{},  std::true_type{},  sp[3]);
    step_t(std::integral_constant<int, 4>{}, std::integral_constant<int, 10240>{}, std::false_type{}, sp[0]);
    step_t(std::integral_constant<int, 5>{}, std::integral_constant<int, 12288>{}, std::false_type{}, sp[1]);
    step_t(std::integral_constant<int, 6>{}, std::integral_constant<int, 14336>{}, std::false_type{}, sp[2]);
    step_t(std::integral_constant<int, 7>{}, std::integral_constant<int, 0>{},     std::false_type{}, sp[3]);
}

// Even/odd lane-paired 4x2 dot for k_w_gemv_2k (120x512, H=8 rows per block):
// Even lanes compute rows 0..3, odd lanes compute rows 4..7 in a single 1-read s4 + v8_tsum_even<8>.
__device__ __forceinline__ void w_isa_dot4x2_pair(
        const qz_v4u & w0, const qz_v4u & w1, float sw0, float sw1,
        unsigned int lds_a0, unsigned int lds_a1, unsigned int lds_s,
        bool odd_lane, float (&fv)[8], bool first) {
    uint4 s4, a0, a1;
    asm volatile(
        "ds_read_b128 %0, %3 offset:0\n\t"
        "ds_read_b128 %1, %4 offset:0\n\t"
        "ds_read_b128 %2, %5 offset:0\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        : "=&v"(s4), "=&v"(a0), "=&v"(a1)
        : "v"(lds_s), "v"(lds_a0), "v"(lds_a1)
        : "memory");

    auto step_t = [&, lds_a0, lds_a1](auto T_c, auto NEXT_OFF_c, float sat) {
        constexpr int T = decltype(T_c)::value;
        constexpr int NEXT_OFF = decltype(NEXT_OFF_c)::value;
        int d0_0, d1_0, d0_1, d1_1;
        asm volatile(
            "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
            "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
            "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
            "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
            "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            : "=&v"(d0_0), "=&v"(d1_0)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(a0.x), "v"(a0.y), "v"(a0.z), "v"(a0.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        if constexpr (NEXT_OFF > 0) {
            asm volatile(
                "ds_read_b128 %0, %1 offset:%2\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                : "=&v"(a0) : "v"(lds_a0), "n"(NEXT_OFF) : "memory");
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
        }
        asm volatile(
            "v_dot4_i32_i8 %0, %4, %8, 0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, 0\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            "v_dot4_i32_i8 %0, %6, %10, %0\n\t"
            "v_dot4_i32_i8 %1, %14, %10, %1\n\t"
            "v_dot4_i32_i8 %0, %7, %11, %0\n\t"
            "v_dot4_i32_i8 %1, %15, %11, %1\n\t"
            "v_add_u32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(d0_1), "=&v"(d1_1), "+v"(d0_0), "+v"(d1_0)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(a1.x), "v"(a1.y), "v"(a1.z), "v"(a1.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        const int d0 = odd_lane ? d0_1 : d0_0;
        const int d1 = odd_lane ? d1_1 : d1_0;
        const float p0 = ((float) d0 * sw0) * sat;
        const float p1 = ((float) d1 * sw1) * sat;
        if (first) {
            fv[2 * T]     = p0;
            fv[2 * T + 1] = p1;
        } else {
            fv[2 * T]     = fv[2 * T] + p0;
            fv[2 * T + 1] = fv[2 * T + 1] + p1;
        }
        if constexpr (NEXT_OFF > 0) {
            asm volatile(
                "ds_read_b128 %0, %1 offset:%2\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                : "=&v"(a1) : "v"(lds_a1), "n"(NEXT_OFF) : "memory");
        }
    };

    const float * sp = reinterpret_cast<const float *>(&s4);
    step_t(std::integral_constant<int, 0>{}, std::integral_constant<int, 2048>{}, sp[0]);
    step_t(std::integral_constant<int, 1>{}, std::integral_constant<int, 4096>{}, sp[1]);
    step_t(std::integral_constant<int, 2>{}, std::integral_constant<int, 6144>{}, sp[2]);
    step_t(std::integral_constant<int, 3>{}, std::integral_constant<int, 0>{},    sp[3]);
}

// High-occupancy 16-row K=2048 paired GEMV: 120 blocks x 512 threads (2 blocks/CU = 16 waves/CU, 0 spills!).
// Same-CU paired 8-row halves share weights in L2 (glc=1), and w_isa_dot4x2_pair packs rows
// (0..3, 4..7) into (even, odd) lanes -> 1 scale ds_read_b128, v8_tsum_even<8>, ~50 VGPRs.
template <int DST_KIND, int NG = 2>
__global__ void __launch_bounds__(512, 2) k_w_gemv_2k(const q4c_args * Ap, const q4w_ws * ws,
                                                       const char * vb, const __half * sb, int n, int nr) {
    constexpr int H = 8;
    const int half = blockIdx.x % NG;   // its group of 8 rows (adjacent blocks: the same weights)
    const int blk = blockIdx.x / NG;
    const int nblk = gridDim.x / NG;
    const int t0 = half * H;
    if (t0 >= nr) return;
    const int nrem = (nr - t0) < H ? (nr - t0) : H;

    __shared__ uint4 s_aq[H * (D / 16)];   // 16,384 B
    __shared__ float s_as[(D / 32) * H];   //  2,048 B
    __shared__ float * s_dst[H];           //     64 B (total 18,496 B -> 2 blocks/CU = 16 waves/CU)
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint4 * av4 = reinterpret_cast<const uint4 *>(ws->aq + t0 * D);
    for (int i = tid; i < nrem * (D / 16); i += 512) s_aq[i] = av4[i];
    if (tid < nrem * (D / 32)) {
        const int t = tid >> 6, u = tid & 63;
        s_as[u * H + t] = ws->as[t0 * (D / 32) + tid];
    }
    if (tid < nrem) {
        if constexpr (DST_KIND == 0)      s_dst[tid] = Ap[t0 + tid].y;
        else if constexpr (DST_KIND == 1) s_dst[tid] = Ap[t0 + tid].part;
        else if constexpr (DST_KIND == 2) s_dst[tid] = Ap[t0 + tid].qg;
        else if constexpr (DST_KIND == 3) s_dst[tid] = Ap[t0 + tid].key;
        else                              s_dst[tid] = Ap[t0 + tid].val;
    }
    __syncthreads();

    const int zi = lane & 1;
    const bool odd_lane = zi != 0;
    const unsigned lds_a0 = (unsigned)(size_t)&s_aq[lane];
    const unsigned lds_a1 = (unsigned)(size_t)&s_aq[4 * 128 + lane];
    const unsigned lds_s0 = (unsigned)(size_t)&s_as[(lane >> 1) * H + zi * 4];

    const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc(
        (void *) vb, (short) 0, (int64_t) n * D, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
        (void *) sb, (short) 0, (int64_t) n * (D / 16), 0x00027000);
    const unsigned voff = (unsigned)(lane * 16);
    const unsigned soff = (unsigned)((lane >> 1) * 2);

    const int ngr = (n + 1) >> 1;
    const int stride_w = nblk * 8;
    for (int gw = __builtin_amdgcn_readfirstlane(blk * 8 + wave); gw < ngr; gw += stride_w) {
        const int r0 = gw * 2;
        const int rr0 = min(r0, n - 1);
        const int rr1 = min(r0 + 1, n - 1);
        const unsigned wo0 = (unsigned) rr0 * (unsigned) D;
        const unsigned wo1 = (unsigned) rr1 * (unsigned) D;
        const unsigned so0 = (unsigned) rr0 * (unsigned)(D / 16);
        const unsigned so1 = (unsigned) rr1 * (unsigned)(D / 16);

        const qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo0 + voff, 0, 1));
        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo1 + voff, 0, 1));
        const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + soff, 0, 0);
        const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + soff, 0, 0);

        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo0 + 1024u + voff, 0, 1));
        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo1 + 1024u + voff, 0, 1));
        const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + 64u + soff, 0, 0);
        const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + 64u + soff, 0, 0);

        float fv[8];
        w_isa_dot4x2_pair(w0a, w1a, __half2float(__ushort_as_half(sh0a)), __half2float(__ushort_as_half(sh1a)),
                          lds_a0, lds_a1, lds_s0, odd_lane, fv, true);
        w_isa_dot4x2_pair(w0b, w1b, __half2float(__ushort_as_half(sh0b)), __half2float(__ushort_as_half(sh1b)),
                          lds_a0 + 1024u, lds_a1 + 1024u, lds_s0 + 1024u, odd_lane, fv, false);
        const float val = v8_tsum_even<8>(fv, lane);
        if ((lane & 6) == 0) {
            const int k = lane >> 3;
            const int vt = (zi << 2) + (k >> 1), vs = k & 1;
            if (vt < nrem && r0 + vs < n) s_dst[vt][r0 + vs] = val;
        }
    }
}

// Wide ba: grid (2 * ((2*QR_HVL+3)/4)), block 256 (interleaved 8-row halves sharing L.ba in L2)
template <int NG = 2>
__global__ void __launch_bounds__(256) k_w_ba(const q4c_args * Ap, const q4w_ws * ws, int il, int nr) {
    constexpr int H = 8;
    constexpr int NQ = QR_CCHL + QR_HVL * SS;
    const int half = blockIdx.x % NG;   // its group of 8 rows (adjacent blocks: the same weights)
    const int bx = blockIdx.x / NG;
    const int t0 = half * H;
    if (t0 >= nr) return;
    const q4c_layer & L = Ap[0].L[il];
    const int gw = bx * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (gw >= 2 * QR_HVL) return;
    float v[H];
    qz_gemv_coal16_t<H, D, 0>((const unsigned char *) (ws->aq + t0 * D), ws->as + t0 * (D / 32),
                              (const char *) L.ba.v, L.ba.s, 2 * QR_HVL, gw, lane, v);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < H; ++t) if (t0 + t < nr) Ap[t0 + t].y[NQ + gw] = v[t];
    }
}

// Wide single-pass wk / wv / indexer projection: grid ((wkv_rows+7)/8), block 512 (8 waves/block,
// 2 blocks/CU = 16 waves/CU). Indexer blocks (blockIdx.x * 8 >= 2 * HD) cooperatively stage
// s_mx[16][128] (8 KB LDS) per i-tile, cutting mx L2 reads by 8x while keeping bit-exact FMA order.
template <bool SPARSE, int G = 16>   // G: the rows it holds (16, or 24)
__global__ void __launch_bounds__(512, 2) k_w_wkv_idx(const q4c_args * Ap, const q4w_ws * ws, const q4w_meta * wm, int il, int nr) {
    const q4c_layer & L = Ap[0].L[il];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int gw0 = blockIdx.x * 8;
    const int gw = gw0 + wave;
    if (gw0 < 2 * HD) {
        const bool is_k = gw < HD;
        const qw & W = is_k ? L.wk : L.wv;
        #pragma unroll
        for (int t0 = 0; t0 < G; t0 += 8) {
            if (t0 >= nr) break;
            float v[8];
            qz_gemv_coal16_t<8, D, 0>((const unsigned char *) (ws->aq + t0 * D), ws->as + t0 * (D / 32),
                                      (const char *) W.v, W.s, HD, is_k ? gw : (gw - HD), lane, v);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t0 + t >= nr) break;
                    if (is_k) Ap[t0 + t].kr[gw] = v[t]; else Ap[t0 + t].vr[gw - HD] = v[t];
                }
            }
        }
    } else if (L.index.raw) {
        constexpr int IDX_ROWS = SPARSE ? (NIDX + 1) * IDXD : IDXD;
        __shared__ float s_mx[G][128];
        __shared__ const float * s_mxp[G];
        if (tid < G) s_mxp[tid] = Ap[(tid < nr) ? tid : 0].mixed;
        __syncthreads();
        const int r = gw - 2 * HD;
        const bool active = r < IDX_ROWS;
        const bool is_key = r < IDXD;
        const int r_clamped = active ? r : 0;
        const float * weight = qz_sptr(is_key ? (L.index.wk + (size_t) r_clamped * D)
                                              : (L.index.wq + (size_t) (r_clamped - IDXD) * D));
        float acc[G];
        #pragma unroll
        for (int t = 0; t < G; ++t) acc[t] = 0.f;
        const int lt = tid >> 5;       // 0..15 (row)
        const int lx = (tid & 31) * 4; // 0,4,..,124 (float4 offset in 128-wide tile)
        const float * mx_t = s_mxp[lt];
        const float * mx_t2 = (G > 16 && lt + 16 < G) ? s_mxp[lt + 16] : nullptr;   // rows 16 .. G - 1
        #pragma unroll 1
        for (int i0 = 0; i0 < D; i0 += 128) {
            *(float4 *) &s_mx[lt][lx] = *(const float4 *) (mx_t + i0 + lx);
            if constexpr (G > 16) { if (mx_t2) *(float4 *) &s_mx[lt + 16][lx] = *(const float4 *) (mx_t2 + i0 + lx); }
            __syncthreads();
            if (active) {
                const float w0 = weight[i0 + lane];
                const float w1 = weight[i0 + lane + 64];
                #pragma unroll
                for (int t = 0; t < G; ++t) {
                    acc[t] = fmaf(w0, s_mx[t][lane], acc[t]);
                    acc[t] = fmaf(w1, s_mx[t][lane + 64], acc[t]);
                }
            }
            __syncthreads();
        }
        if (active) {
            #pragma unroll
            for (int t = 0; t < G; ++t) {
                acc[t] = qz_wsum_dpp(acc[t]);
                if (lane == 0 && t < nr) {
                    if (is_key) L.index.raw[(size_t) q4_phys_row(Ap[t].ptab, wm->pos[t]) * IDXD + r] = __float2half(acc[t]);
                    else        Ap[t].index_q[r - IDXD] = acc[t];
                }
            }
        }
    }
}

// Wide TP2 P2P exchange + residual update + next-sublayer prequant: grid (nr * HC), block 512
__global__ void __launch_bounds__(512) k_w_exch_sum(const q4c_args * Ap, q4w_ws * ws,
                                                     const float * next_nw, int sub_i, int nr) {
    __shared__ float s_red[CY_W];
    __shared__ float s_iv;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int t = blockIdx.x / HC, s = blockIdx.x % HC;
    const unsigned int xs = ws->xseq0 + (unsigned int) (sub_i + 1);
    const float eps = Ap[0].eps;
    const auto & A = Ap[t];
    const float4 own = ((const float4 *) A.part)[tid];
    if (s == 0) {
        float * px_out = Ap[0].xin_px + (size_t) ((xs & 1u) * QW_G + t) * D + tid * 4;
        *(float4 *) px_out = own;
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            if (atomicAdd(&ws->px_done[sub_i], 1u) == (unsigned int) (nr - 1)) {
                ws->px_done[sub_i] = 0u;
                __hip_atomic_store(Ap[0].xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
    if (tid == 0) cy_wait_flag(Ap[0], xs);
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    const float inj_s = 2.f * qr_sigm(A.inj[s]);
    const float * px = Ap[0].xin_mine + (size_t) ((xs & 1u) * QW_G + t) * D + tid * 4;
    const float4 peer = make_float4(
            __builtin_nontemporal_load(px + 0), __builtin_nontemporal_load(px + 1),
            __builtin_nontemporal_load(px + 2), __builtin_nontemporal_load(px + 3));
    const float4 v = A.card == 0
            ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
            : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
    float4 r = ((const float4 *) (A.R + s * D))[tid];
    r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
    ((float4 *) (A.R + s * D))[tid] = r;
    float ss = qz_wsum_dpp(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        #pragma unroll
        for (int wv = 0; wv < CY_W; wv++) tot += s_red[wv];
        const float iv = rsqrtf(tot / D + eps);
        s_iv = iv;
        A.inv[s] = iv;
    }
    if (next_nw) {
        __syncthreads();
        const float iv = s_iv;
        const float4 nw4 = ((const float4 *) (next_nw + s * D))[tid];
        const float x0 = r.x * iv * nw4.x, x1 = r.y * iv * nw4.y;
        const float x2 = r.z * iv * nw4.z, x3 = r.w * iv * nw4.w;
        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float d = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ((unsigned int *) (A.aq8k + s * D))[tid] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                 | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                 | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                 | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
        if ((tid & 7) == 0) A.as8k[s * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
    }
}

// Single-pass 16-row vocabulary head: 60 blocks x 1024 threads (1 block/CU = 16 waves/CU, <= 64 VGPRs, 0 spills!).
// Reads out_w ONCE via w_isa_dot8x2_pair (rows 0..7 in even lanes, 8..15 in odd lanes).
// r_base: its first row (a round of more than 16 rows: a second launch for rows 16 ..)
__global__ void __launch_bounds__(1024, 1) k_w_vocab(const q4c_args * Ap, q4w_ws * ws, const q4w_meta * wm, int nr_all,
                                                      int r_base = 0) {
    constexpr int H = 8;
    const int nr = min(16, nr_all - r_base);
    Ap += r_base;
    const int blk = blockIdx.x;
    const int nblk = gridDim.x;

    __shared__ uint4 s_aq[2][H * (D / 16)];   // 32,768 B
    __shared__ float s_as[2][(D / 32) * H];   //  4,096 B
    __shared__ float s_bv[16][16];            //  1,024 B
    __shared__ int   s_bi[16][16];            //  1,024 B (total 38,912 B -> 1 block/CU = 16 waves/CU)
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int nvl = Ap[0].nvl;
    const bool write_logits = wm->write_logits != 0;

    const uint4 * av4 = reinterpret_cast<const uint4 *>(ws->aq + r_base * D);
    for (int i = tid; i < nr * (D / 16); i += 1024) {
        const int row = i >> 7, col = i & 127;
        s_aq[row >> 3][(row & 7) * 128 + col] = av4[i];
    }
    const float * as_b = ws->as + r_base * (D / 32);
    for (int i = tid; i < nr * (D / 32); i += 1024) {
        const int row = i >> 6, u = i & 63;
        const int half = row >> 3, t = row & 7;
        const int ts = half ? (t ^ 4) : t;
        s_as[half][u * H + ts] = as_b[i];
    }
    __syncthreads();

    const int zi = lane & 1;
    const bool odd_lane = zi != 0;
    const unsigned lds_a0 = (unsigned)(size_t)&s_aq[0][lane];
    const unsigned lds_a1 = (unsigned)(size_t)&s_aq[1][lane];
    const unsigned lds_s_lo = (unsigned)(size_t)&s_as[zi][(lane >> 1) * H + zi * 4];

    const auto rv = __builtin_amdgcn_make_buffer_rsrc(
            (void *) qz_sptr(Ap[0].out_w.v), (short) 0, (int64_t) nvl * D, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *) qz_sptr(Ap[0].out_w.s), (short) 0, (int64_t) nvl * (D / 16), 0x00027000);
    const unsigned voff = (unsigned)(lane * 16);
    const unsigned soff = (unsigned)((lane >> 1) * 2);

    float bv = -INFINITY;
    int bi = 0x7fffffff;

    const int ngr = (nvl + 1) >> 1;
    const int stride_w = nblk * 16;
    for (int gw = __builtin_amdgcn_readfirstlane(blk * 16 + wave); gw < ngr; gw += stride_w) {
        const int r0 = gw * 2;
        const int rr0 = min(r0, nvl - 1);
        const int rr1 = min(r0 + 1, nvl - 1);
        const unsigned wo0 = (unsigned) rr0 * (unsigned) D;
        const unsigned wo1 = (unsigned) rr1 * (unsigned) D;
        const unsigned so0 = (unsigned) rr0 * (unsigned)(D / 16);
        const unsigned so1 = (unsigned) rr1 * (unsigned)(D / 16);

        const qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo0 + voff, 0, 2));
        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo1 + voff, 0, 2));
        const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + soff, 0, 0);
        const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + soff, 0, 0);

        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo0 + 1024u + voff, 0, 2));
        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo1 + 1024u + voff, 0, 2));
        const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + 64u + soff, 0, 0);
        const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + 64u + soff, 0, 0);
        const unsigned shb = (unsigned) sh0b | ((unsigned) sh1b << 16);

        float fv[16];
        w_isa_dot8x2_pair(w0a, w1a, __half2float(__ushort_as_half(sh0a)), __half2float(__ushort_as_half(sh1a)),
                          lds_a0, lds_a1, lds_s_lo, odd_lane, fv, true);
        w_isa_dot8x2_pair(w0b, w1b,
                          __half2float(__ushort_as_half((unsigned short)(shb & 0xffffu))),
                          __half2float(__ushort_as_half((unsigned short)(shb >> 16))),
                          lds_a0 + 1024u, lds_a1 + 1024u, lds_s_lo + 1024u, odd_lane, fv, false);
        const float val = v8_tsum_even<16>(fv, lane);
        if ((lane & 2) == 0) {
            const int k = lane >> 2;
            const int vt = (zi << 3) + (k >> 1), vs = k & 1;
            const int rr = r0 + vs;
            if (vt < nr && rr < nvl) {
                if (write_logits) Ap[vt].logits[rr] = val;
                if (val > bv || (val == bv && rr < bi)) { bv = val; bi = rr; }
            }
        }
    }
    // Combine vs=0 (lane = 8*p + zi) and vs=1 (lane = 8*p + 4 + zi) per wave, then reduce 16 waves
    const float ov = __shfl_xor(bv, 4, 64);
    const int oi = __shfl_xor(bi, 4, 64);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    if ((lane & 6) == 0) {
        const int vt = (zi << 3) + (lane >> 3);
        s_bv[vt][wave] = bv;
        s_bi[vt][wave] = bi;
    }
    __syncthreads();
    if (tid < nr) {
        float mv = s_bv[tid][0];
        int mi = s_bi[tid][0];
        #pragma unroll
        for (int j = 1; j < 16; ++j) {
            const float cv = s_bv[tid][j];
            const int ci = s_bi[tid][j];
            if (cv > mv || (cv == mv && ci < mi)) { mv = cv; mi = ci; }
        }
        ws->best_v[(r_base + tid) * V8_VOCAB_BLOCKS + blk] = mv;
        ws->best_i[(r_base + tid) * V8_VOCAB_BLOCKS + blk] = mi;
    }
}

// Wide parallel argmax: grid 1, block 1024 (16 waves; wave w the rows w, w + 16), nblk blocks (60)
__global__ void __launch_bounds__(1024) k_w_argmax(const q4c_args * Ap, const q4w_ws * ws,
                                                   const q4w_meta * wm, int * out_best, int nr, int nblk = 60) {
    __shared__ float s_lv[QW_G];
    __shared__ int s_li[QW_G];
    const int tid = threadIdx.x, lane = tid & 63;
    for (int row = tid >> 6; row < nr; row += 16) {
        float v = -INFINITY;
        int idx = 0x7fffffff;
        for (int b = lane; b < nblk; b += 64) {
            const float bv = ws->best_v[row * V8_VOCAB_BLOCKS + b];
            const int bi = ws->best_i[row * V8_VOCAB_BLOCKS + b];
            if (bv > v || (bv == v && bi < idx)) { v = bv; idx = bi; }
        }
        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(v, off, 64);
            const int oi = __shfl_xor(idx, off, 64);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            const int gid = idx + Ap[row].card * Ap[row].nvl;
            Ap[row].best_v[0] = v;
            Ap[row].best_i[0] = gid;
            s_lv[row] = v;
            s_li[row] = gid;
        }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int xs = ws->xseq0 + (unsigned int) (2 * NL);
        const bool wb = wm->write_best != 0;
        if (wb) xs++;
        if (wb && out_best) {
            float * px = Ap[0].xin_px + (size_t) (xs & 1u) * QW_G * D;
            for (int r = 0; r < nr; ++r) {
                px[2 * r] = s_lv[r];
                px[2 * r + 1] = __int_as_float(s_li[r]);
            }
            __threadfence_system();
            __hip_atomic_store(Ap[0].xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            cy_wait_flag(Ap[0], xs);
            __builtin_amdgcn_buffer_wbinvl1();
            const float * pm = Ap[0].xin_mine + (size_t) (xs & 1u) * QW_G * D;
            for (int r = 0; r < nr; ++r) {
                const float pv = __builtin_nontemporal_load(pm + 2 * r);
                const int pi = __float_as_int(__builtin_nontemporal_load(pm + 2 * r + 1));
                const float v1c = Ap[0].card ? s_lv[r] : pv;
                const int i1c = Ap[0].card ? s_li[r] : pi;
                const float v0c = Ap[0].card ? pv : s_lv[r];
                const int i0c = Ap[0].card ? pi : s_li[r];
                out_best[r] = v1c > v0c ? i1c : i0c;
            }
        }
        *(volatile unsigned int *) Ap[0].xseq = xs;
    }
}

// ---- Wide multi-stream GDN (Part B: per-slot state and replay buffers) ----

// Multi-stream conv1d: grid ((QR_CCHL+255)/256, NS), block 256
__global__ void __launch_bounds__(256) k_w_conv1d(const q4c_args * Ap, const q4w_meta * wm, int il) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= QR_CCHL) return;
    const int s = blockIdx.y;
    const int r0 = wm->sb[s], T = wm->sb[s + 1] - r0;
    const int n_rep = wm->n_rep[s];
    const q4c_layer & L = Ap[r0].L[il];
    float * h = L.gdn_hist;
    float h0 = h[c], h1 = h[QR_CCHL + c], h2 = h[2 * QR_CCHL + c];
    for (int r = 0; r < n_rep; ++r) {
        h0 = h1; h1 = h2; h2 = L.gdn_rep_y[(size_t) r * QR_CCHL + c];
    }
    const float * wc = L.conv + (size_t) c * 4;
    const float x0 = Ap[r0].y[c];
    const float o0 = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x0;
    h[c] = h1; h[QR_CCHL + c] = h2; h[2 * QR_CCHL + c] = x0;
    Ap[r0].conv[c] = qr_silu(o0);
    h0 = h1; h1 = h2; h2 = x0;
    #pragma unroll 1
    for (int t = 1; t < T; ++t) {
        const float xt = Ap[r0 + t].y[c];
        const float ot = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * xt;
        Ap[r0 + t].conv[c] = qr_silu(ot);
        L.gdn_rep_y[(size_t) (t - 1) * QR_CCHL + c] = xt;
        h0 = h1; h1 = h2; h2 = xt;
    }
}

// Multi-stream GDN step (runtime T in 1..Q4_TMAX, n_rep in 0..Q4_TMAX-1): grid (2*QR_HVL, NS), block 512.
// Bit-identical per stream to cy_gdn_step_t<T>.
__global__ void __launch_bounds__(512) k_w_gdn_step(const q4c_args * Ap, const q4w_meta * wm, int il) {
    __shared__ __attribute__((aligned(16))) cy_gdn_sm_t<Q4_TMAX> gdn;
    constexpr int NQ = QR_CCHL + QR_HVL * SS;
    if (blockIdx.x >= 2 * QR_HVL) return;
    const int st_idx = blockIdx.y;
    const int r0 = wm->sb[st_idx], T = wm->sb[st_idx + 1] - r0;
    const int n_rep = wm->n_rep[st_idx];
    const q4c_args * As = Ap + r0;
    const q4c_layer & L = As[0].L[il];
    const float eps = As[0].eps;

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int j = blockIdx.x >> 1, half = blockIdx.x & 1, kh = j % QR_HKL;
    const int col = half * 64 + lane;

    float s[16];
    float * st = L.gdn_state + (size_t) j * SS * SS + (size_t) wave * 16 * SS + col;
    #pragma unroll
    for (int i = 0; i < 16; i++) s[i] = __builtin_nontemporal_load(st + i * SS);

    const int total = n_rep + T;
    for (int w = wave; w < total; w += CY_W) {
        const float * conv = (w < n_rep)
                ? (L.gdn_rep_conv + (size_t) w * QR_CCHL)
                : As[w - n_rep].conv;
        const float * ba = (w < n_rep)
                ? (L.gdn_rep_ba + (size_t) w * 2 * QR_HVL)
                : (As[w - n_rep].y + NQ);
        const float k0 = conv[QR_HKL * SS + kh * SS + lane], k1 = conv[QR_HKL * SS + kh * SS + 64 + lane];
        const float ki = 1.f / sqrtf(qz_wsum_dpp(k0 * k0 + k1 * k1) + eps);
        gdn.k[w][lane] = k0 * ki; gdn.k[w][64 + lane] = k1 * ki;
        if (lane == 0) {
            gdn.beta[w] = qr_sigm(ba[j]);
            const float a = ba[QR_HVL + j] + L.dt[j];
            const float sp = a > 20.f ? a : log1pf(expf(a));
            gdn.dec[w] = expf(sp * L.a[j]);
        }
    }
    for (int t = wave; t < T; t += CY_W) {
        const float * conv = As[t].conv;
        const float q0 = conv[kh * SS + lane], q1 = conv[kh * SS + 64 + lane];
        const float qi = 1.f / sqrtf(qz_wsum_dpp(q0 * q0 + q1 * q1) + eps);
        gdn.q[t][lane] = q0 * qi; gdn.q[t][64 + lane] = q1 * qi;
    }
    __syncthreads();

    for (int r = 0; r < n_rep; ++r) {
        const float dec = gdn.dec[r];
        const float * kr = gdn.k[r] + wave * 16;
        float sk = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] *= dec;
            sk = __builtin_fmaf(s[i], kr[i], sk);
        }
        gdn.part[wave][lane] = sk;
        __syncthreads();
        if (wave == 0) {
            float sks = 0.f;
            #pragma unroll
            for (int w = 0; w < CY_W; w++) sks += gdn.part[w][lane];
            const float v = L.gdn_rep_conv[(size_t) r * QR_CCHL + 2 * QR_HKL * SS + j * SS + col];
            gdn.dl[lane] = (v - sks) * gdn.beta[r];
        }
        __syncthreads();
        const float dl = gdn.dl[lane];
        #pragma unroll
        for (int i = 0; i < 16; i++) s[i] = __builtin_fmaf(kr[i], dl, s[i]);
    }

    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int r = n_rep + t;
        const float dec = gdn.dec[r];
        const float * kr = gdn.k[r] + wave * 16;
        const float * qt = gdn.q[t] + wave * 16;
        float sk = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] *= dec;
            sk = __builtin_fmaf(s[i], kr[i], sk);
        }
        gdn.part[wave][lane] = sk;
        __syncthreads();
        if (wave == 0) {
            float sks = 0.f;
            #pragma unroll
            for (int w = 0; w < CY_W; w++) sks += gdn.part[w][lane];
            const float v = As[t].conv[2 * QR_HKL * SS + j * SS + col];
            gdn.dl[lane] = (v - sks) * gdn.beta[r];
        }
        __syncthreads();
        const float dl = gdn.dl[lane];
        float o = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] = __builtin_fmaf(kr[i], dl, s[i]);
            o = __builtin_fmaf(s[i], qt[i], o);
        }
        if (t == 0) {
            #pragma unroll
            for (int i = 0; i < 16; i++) __builtin_nontemporal_store(s[i], st + i * SS);
        }
        gdn.part[wave][lane] = o;
        __syncthreads();
        if (wave == 0) {
            float os = 0.f;
            #pragma unroll
            for (int w = 0; w < CY_W; w++) os += gdn.part[w][lane];
            As[t].fo[j * SS + col] = os * (1.f / sqrtf((float) SS));
        }
        if (t + 1 < T) __syncthreads();
    }
}

// Multi-stream GDN quant + per-stream replay staging: grid (nr), block 512
__global__ void __launch_bounds__(512) k_w_gdn_quant(const q4c_args * Ap, q4w_ws * ws, const q4w_meta * wm, int il) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x, l32 = tid & 31;
    const q4c_layer & L = Ap[t].L[il];
    const float eps = Ap[t].eps;
    const float4 o  = ((const float4 *) Ap[t].fo)[tid];
    const float4 sn = ((const float4 *) L.ssm_norm)[l32];
    const float4 zv = ((const float4 *) (Ap[t].y + QR_CCHL))[tid];
    float ss_ = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    ss_ += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(ss_), 0xB1, 0xF, 0xF, true));
    ss_ += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(ss_), 0x4E, 0xF, 0xF, true));
    ss_ += __shfl_xor(ss_, 4, 32);
    ss_ += __shfl_xor(ss_, 8, 32);
    ss_ += __shfl_xor(ss_, 16, 32);
    const float inv = rsqrtf(ss_ / SS + eps);
    const float x0 = o.x * inv * sn.x * qr_sigm(zv.x);
    const float x1 = o.y * inv * sn.y * qr_sigm(zv.y);
    const float x2 = o.z * inv * sn.z * qr_sigm(zv.z);
    const float x3 = o.w * inv * sn.w * qr_sigm(zv.w);
    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.f;
    const float id = am > 0.f ? 127.f / am : 0.f;
    ((unsigned int *) (ws->aq + t * D))[tid] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                             | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                             | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                             | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
    if ((tid & 7) == 0) ws->as[t * (D / 32) + (tid >> 3)] = qz_q8_scale(d);

    int local_t = 0;
    const int ns = wm->NS;
    for (int s = 0; s < ns; ++s) {
        if (t >= wm->sb[s] && t < wm->sb[s + 1]) { local_t = t - wm->sb[s]; break; }
    }
    if (local_t > 0) {
        constexpr int NQ = QR_CCHL + QR_HVL * SS;
        for (int c = tid; c < QR_CCHL; c += 512)
            L.gdn_rep_conv[(size_t) (local_t - 1) * QR_CCHL + c] = Ap[t].conv[c];
        if (tid < 2 * QR_HVL)
            L.gdn_rep_ba[(size_t) (local_t - 1) * 2 * QR_HVL + tid] = Ap[t].y[NQ + tid];
    }
}

// ---- The wide round: 40 layers and the head over R <= QW_G rows from NS streams ----
// The graph verifier's sequence (q4_vg_enqueue) with the wide kernels; per card, the rows'
// args Ap (each its slot's page table, rope shift, recurrent state and replay buffers), the
// meta wm (positions, streams, n_rep per stream, tokens, PLE rows, flash splits per row).
// part -1: the embedding; part 0 .. 2 NL - 1: sublayer part (PLE before part 2 PLE_LAYER),
// its exchange included; part 2 NL: the head (its mix, the vocabulary, the argmax).
// Every row bit-equal to the graph verifier's for its stream (QZ_Q4_MSCHK=7).
struct q4w_launch {
    const q4c_args * Ah;   // host copy of row 0's args (the layers' weights)
    const q4c_args * Ap;   // device: the R rows' args
    q4w_ws * ws;
    const q4w_meta * wm;   // device
    int R = 0, NS = 0;
    bool sp = false;       // any row past QSA_FIRST (the indexer's query projections)
    int ncu = 60;
    int * ob = nullptr;    // the picked tokens (write_best)
    bool taps = false;     // the drafter's taps (Ap[0].df_taps, [R][5][D]) at its layers
    hipStream_t st = 0;
};

// the kernels over row groups of 8 at the round's group count: 2 (up to 16 rows, the
// kernels as tuned) or 3 (17 .. 24 rows)
static inline int q4w_ng(int R) { return R > 16 ? 3 : 2; }
template <int K>
static inline void q4w_gemv(int R, hipStream_t st, const q4c_args * Ap, const q4w_ws * ws, const char * v, const __half * sc, int n) {
    if (q4w_ng(R) == 3) hipLaunchKernelGGL((k_w_gemv_2k<K, 3>), dim3(180), dim3(512), 0, st, Ap, ws, v, sc, n, R);
    else                hipLaunchKernelGGL((k_w_gemv_2k<K, 2>), dim3(120), dim3(512), 0, st, Ap, ws, v, sc, n, R);
}

static inline void q4w_enqueue_part(const q4w_launch & k, int part) {
    const q4c_args & Ah = *k.Ah;
    const q4c_args * Ap = k.Ap;
    q4w_ws * ws = k.ws;
    const q4w_meta * wm = k.wm;
    const int R = k.R, NS = k.NS;
    hipStream_t st = k.st;
    if (part < 0) {
        hipLaunchKernelGGL(k_w_embed, dim3(D / 256, R), dim3(256), 0, st, Ap, ws, wm);
        return;
    }
    const int sub_i = part;
    const bool is_head = (sub_i == 2 * NL);
    const int il = sub_i >> 1, slot = sub_i & 1;
    if (!is_head && slot == 0 && il == PLE_LAYER) {
        hipLaunchKernelGGL(k_w_ple_commit, dim3(HCD / 256, NS), dim3(256), 0, st, Ap, wm);
        hipLaunchKernelGGL(k_w_ple_gather, dim3(R * PLE_HEADS), dim3(PLE_DIM), 0, st, Ap, wm);
        hipLaunchKernelGGL((k_v8_quant_d<1, q4w_ws>), dim3(R), dim3(512), 0, st, Ap, ws, -1);
        q4w_gemv<3>(R, st, Ap, ws, (const char *) Ah.ple_key.v, Ah.ple_key.s, HCD);
        q4w_gemv<4>(R, st, Ap, ws, (const char *) Ah.ple_value.v, Ah.ple_value.s, D);
        hipLaunchKernelGGL(k_w_ple_gate, dim3(R), dim3(512), 0, st, Ap, ws);
        hipLaunchKernelGGL(k_w_ple_conv, dim3(HCD / 256, NS), dim3(256), 0, st, Ap, ws, wm);
    }
    const q4c_layer & L = Ah.L[is_head ? 0 : il];
    const float * nw = is_head ? Ah.head_norm : L.hc_norm[slot];
    const qw & di = is_head ? Ah.head_down : L.hc_di[slot];
    const qw & up = is_head ? Ah.head_up   : L.hc_up[slot];
    const bool pre_q = sub_i > 0 && sub_i != 2 * PLE_LAYER;
    if (!pre_q)
        hipLaunchKernelGGL(k_v8_prequant, dim3(R), dim3(512), 0, st, Ap, nw);
    const int NG = q4w_ng(R);
    if (di.N > 60 * QW_DI_R) { fprintf(stderr, "q4 wide: hc_di N %d > %d\n", (int) di.N, 60 * QW_DI_R); abort(); }
    if (NG == 3) hipLaunchKernelGGL((k_w_hc_di<3>), dim3(180), dim3(512), 0, st, Ap, (const char *) di.v, di.s, di.ldv, di.N, R);
    else         hipLaunchKernelGGL((k_w_hc_di<2>), dim3(120), dim3(512), 0, st, Ap, (const char *) di.v, di.s, di.ldv, di.N, R);
    const int tap = (k.taps && !is_head && slot == 0) ? df_tap_index(il) : -1;
    static const int wupq = qz_env_int("QZ_WUPQ", 1);
    if (NG == 2 && wupq) {   // quant_hcr + hc_up in one launch (the graph verifier's, 16 rows)
        hipLaunchKernelGGL((k_v8_hc_upq<16, q4w_ws>), dim3(D / 64), dim3(1024), 0, st, Ap, ws, !is_head ? 1 : 0, nw,
                           (const char *) up.v, up.s, up.ldv, tap, R);
    } else {
        hipLaunchKernelGGL(k_w_quant_hcr, dim3(NG), dim3(512), 0, st, Ap, ws, !is_head ? 1 : 0, R);
        if (NG == 3) hipLaunchKernelGGL((k_w_hc_up<3>), dim3(3 * (D / 32)), dim3(256), 0, st, Ap, ws, nw, (const char *) up.v, up.s, up.ldv, tap, R);
        else         hipLaunchKernelGGL((k_w_hc_up<2>), dim3(2 * (D / 32)), dim3(256), 0, st, Ap, ws, nw, (const char *) up.v, up.s, up.ldv, tap, R);
    }
    if (is_head) {
        hipLaunchKernelGGL(k_w_vocab, dim3(60), dim3(1024), 0, st, Ap, ws, wm, R, 0);
        if (R > 16) hipLaunchKernelGGL(k_w_vocab, dim3(60), dim3(1024), 0, st, Ap, ws, wm, R, 16);
        hipLaunchKernelGGL(k_w_argmax, dim3(1), dim3(1024), 0, st, Ap, ws, wm, k.ob, R, 60);
        return;
    }
    if (slot == 0) {
        if (L.recr) {
            constexpr int NQ = QR_CCHL + QR_HVL * SS;
            q4w_gemv<0>(R, st, Ap, ws, (const char *) L.qkvz.v, L.qkvz.s, NQ);
            if (NG == 3) hipLaunchKernelGGL((k_w_ba<3>), dim3(3 * ((2 * QR_HVL + 3) / 4)), dim3(256), 0, st, Ap, ws, il, R);
            else         hipLaunchKernelGGL((k_w_ba<2>), dim3(2 * ((2 * QR_HVL + 3) / 4)), dim3(256), 0, st, Ap, ws, il, R);
            hipLaunchKernelGGL(k_w_conv1d, dim3((QR_CCHL + 255) / 256, NS), dim3(256), 0, st, Ap, wm, il);
            hipLaunchKernelGGL(k_w_gdn_step, dim3(2 * QR_HVL, NS), dim3(512), 0, st, Ap, wm, il);
            hipLaunchKernelGGL(k_w_gdn_quant, dim3(R), dim3(512), 0, st, Ap, ws, wm, il);
            q4w_gemv<1>(R, st, Ap, ws, (const char *) L.ssm_out.v, L.ssm_out.s, D);
        } else {
            constexpr int NQ_A = QR_HQL * 2 * HD;
            q4w_gemv<2>(R, st, Ap, ws, (const char *) L.wq.v, L.wq.s, NQ_A);
            const int idx_rows = L.index.raw ? (k.sp ? (NIDX + 1) * IDXD : IDXD) : 0;
            const int wkv_rows = 2 * HD + idx_rows;
            const dim3 gk((wkv_rows + 7) / 8);
            if (R > 16) {
                if (k.sp) hipLaunchKernelGGL((k_w_wkv_idx<true, 24>), gk, dim3(512), 0, st, Ap, ws, wm, il, R);
                else      hipLaunchKernelGGL((k_w_wkv_idx<false, 24>), gk, dim3(512), 0, st, Ap, ws, wm, il, R);
            } else {
                if (k.sp) hipLaunchKernelGGL((k_w_wkv_idx<true>), gk, dim3(512), 0, st, Ap, ws, wm, il, R);
                else      hipLaunchKernelGGL((k_w_wkv_idx<false>), gk, dim3(512), 0, st, Ap, ws, wm, il, R);
            }
            hipLaunchKernelGGL(k_w_qknorm_rope, dim3(R * (QR_HQL + 1)), dim3(512), 0, st, Ap, wm, il);
            if (L.index.raw) {
                hipLaunchKernelGGL(k_w_qsa_pool_query, dim3(R), dim3(512), 0, st, Ap, wm, il, 1);
                if (k.sp) {
                    hipLaunchKernelGGL(k_w_qsa_score, dim3(k.ncu, NS), dim3(QW_SROWS * 64), 0, st, Ap, wm, il);
                    hipLaunchKernelGGL(k_w_qsa_select_compact, dim3(R), dim3(512), 0, st, Ap, wm, il);
                }
            }
            const int ns = k.ncu < Q4_FL_NS ? k.ncu : Q4_FL_NS;   // a row's own (wm->nsr) may be fewer
            hipLaunchKernelGGL(k_w_flash, dim3(ns, R), dim3(512), 0, st, Ap, wm, il, ns);
            hipLaunchKernelGGL(k_w_flash_reduce, dim3(R * QR_HQL), dim3(256), 0, st, Ap, wm, il, ns);
            hipLaunchKernelGGL((k_v8_quant_d<2, q4w_ws>), dim3(R), dim3(512), 0, st, Ap, ws, -1);
            q4w_gemv<1>(R, st, Ap, ws, (const char *) L.wo.v, L.wo.s, D);
        }
    } else if (R > 16) {
        q4w_moe<24>(Ap, ws, il, R, st);
    } else {
        q4w_moe<16>(Ap, ws, il, R, st);
    }
    const int next_sub = sub_i + 1;
    const float * next_nw = (next_sub == 2 * PLE_LAYER) ? nullptr
                          : (next_sub == 2 * NL ? Ah.head_norm : Ah.L[next_sub >> 1].hc_norm[next_sub & 1]);
    hipLaunchKernelGGL(k_w_exch_sum, dim3(R * HC), dim3(512), 0, st, Ap, ws, next_nw, sub_i, R);
}

// the whole round on one card (a graph capture's body)
static inline void q4w_enqueue(const q4w_launch & k) {
    for (int part = -1; part <= 2 * NL; ++part) q4w_enqueue_part(k, part);
}
