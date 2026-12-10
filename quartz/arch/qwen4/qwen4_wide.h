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
constexpr int QW_G = 16;
using q4w_ws = q4_vws<QW_G>;

// the MoE of layer il for rows 0 .. nr - 1 (nr <= VT): each row's mixed (the router and the
// shared expert's gate) and ws->aq / as (its quantized mixed) in, its part out. A row's
// sums are the graph verifier's for that row, whatever the others in the launch.
// mark(k): an optional hook between the kernels (k = 0..4: router, top-k, gate/up, quant, down)
template <int VT>
static inline void q4w_moe(const q4c_args * Ap, q4_vws<VT> * ws, int il, int nr, hipStream_t st,
                           const std::function<void(int)> & mark = nullptr) {
    using WS = q4_vws<VT>;
    constexpr int FSL = FFS / 2;
    auto mk = [&](int k) { if (mark) mark(k); };
    if constexpr (VT > 8) {
        hipLaunchKernelGGL((k_v8_moe_gsus_router<VT, WS>), dim3(((FSL / 2) + NE + 1 + 3) / 4), dim3(256), 0, st, Ap, ws, il, nr);
        mk(0);
        hipLaunchKernelGGL((k_v8_moe_topk_dedup<VT, WS>), dim3(1), dim3(VT * 64), 0, st, Ap, ws, nr);
        mk(1);
        hipLaunchKernelGGL((k_v8_moe_geue_wide<VT, WS>), dim3(120), dim3(512), 0, st, Ap, ws, il);
        mk(2);
        hipLaunchKernelGGL(k_v8_moe_quant<WS>, dim3(nr), dim3(512), 0, st, Ap, ws);
        mk(3);
        hipLaunchKernelGGL((k_v8_moe_down_wide<VT, WS>), dim3(128, 2), dim3(256), 0, st, Ap, ws, il, nr);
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
