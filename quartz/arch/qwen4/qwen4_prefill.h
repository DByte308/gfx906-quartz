// M3: the qwen4exp prompt in chunks of up to P4_M rows (PLAN_QWEN4_ENGINE.md §5). Each
// chunk goes through the 40 layers one operation at a time over all its rows, on both
// cards (TP2, qwen4_tp.h), and leaves the state the decode cycle resumes from: the GDN
// conv windows and states, the KV rows, the PLE conv ring. The last prompt token is not
// prefilled: the cycle steps it, which gives its logits.
//   - dense projections: pf_gemm (kernels/pf_gemm.h) over the int8 row planes; the shared
//     expert's gate | up in one SWI pf_gemm whose epilogue writes the quantized SwiGLU;
//   - experts: inkling2's grouped GEMM (ink2_prefill.h: counting sort by expert, tile
//     lists, one tile body), copied here with qwen4's separate gate / up tensors and a
//     SwiGLU epilogue;
//   - GatedResidual, GDN conv / l2 norm / gated norm, attention prep and the PLE gates:
//     one block per row, the decode cycle's arithmetic;
//   - the GDN recurrence: one block per value head, a state row per thread in registers,
//     the rows in order, as decode does them;
//   - attention: causal, one block per (row, head) over the f32 KV rows (bring-up: the
//     HD 256 flash kernel of qwen35_prefill.h is the next step);
//   - the TP2 sums: each card's partial copied to the peer (qz_xcopy), added in card order.
// Included inside namespace q40 after qwen4_cycle.h.
#pragma once

constexpr int P4_M = 2048;                    // chunk rows
constexpr int P4_NP = P4_M * NE_USED;         // (row, expert) pairs per chunk
constexpr int P4_FL = FFE / 2, P4_FSL = FFS / 2;
constexpr int P4_NQ = QR_CCHL + QR_HVL * SS;  // the GDN qkvz rows per card

// ---------------------------------------------------------------- helpers ----
__device__ __forceinline__ float p4_bsum(float x, float * red) {   // 256 threads
    __syncthreads();
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) x += __shfl_xor(x, o, 64);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = x;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}

// ------------------------------------------------------- GatedResidual ----
__global__ void __launch_bounds__(256) k4_embed(const int * tok, const int8_t * ev, const __half * es, int64_t ld, float * R) {
    const int row = blockIdx.x, id = tok[row];
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = (float) ev[(int64_t) id * ld + d] * __half2float(es[(int64_t) id * (D / 32) + d / 32]);
        #pragma unroll
        for (int s = 0; s < HC; s++) R[(size_t) row * HCD + s * D + d] = v;
    }
}

// the stream norms of row R, xn = R * inv * w quantized as the down_inject input
__global__ void __launch_bounds__(256) k4_mixnorm(const float * R, const float * nw, float eps, float * inv,
                                                  int8_t * Ag, float * sag, int Mp) {
    __shared__ float red[4];
    const int row = blockIdx.x, t = threadIdx.x;
    const float * x = R + (size_t) row * HCD;
    float iv[HC];
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        float a = 0.f;
        for (int d = t; d < D; d += 256) a += x[s * D + d] * x[s * D + d];
        iv[s] = 1.f / sqrtf(p4_bsum(a, red) / D + eps);
    }
    if (t < HC) inv[row * HC + t] = iv[t];
    #pragma unroll
    for (int s = 0; s < HC; s++)
        for (int d = t; d < D; d += 256) pf_quant_unit(x[s * D + d] * iv[s] * nw[s * D + d], s * D + d, row, Mp, Ag, sag, t & 31);
}

// lo = silu(li / HC) quantized as the up input; the inject columns
__global__ void __launch_bounds__(256) k4_lo(const float * li, int ldl, int8_t * Ag, float * sag, int Mp, float * inj) {
    const int row = blockIdx.x, t = threadIdx.x;
    pf_quant_unit(qr_silu(li[(size_t) row * ldl + t] * (1.f / HC)), t, row, Mp, Ag, sag, t & 31);
    if (t < HC) inj[row * HC + t] = li[(size_t) row * ldl + HCR + t] * (1.f / HC);
}

// mixed = mean over the streams of xn * sigmoid(gate), in f32 and quantized; with sgw,
// also the shared expert's gate sigmoid(sgw . mixed)
__global__ void __launch_bounds__(256) k4_mixed(const float * R, const float * inv, const float * nw, const float * gate,
                                                int8_t * Ag, float * sag, int Mp, float * mix, const float * sgw, float * sg) {
    __shared__ float red[4];
    const int row = blockIdx.x, t = threadIdx.x;
    const float * x = R + (size_t) row * HCD, * gt = gate + (size_t) row * HCD;
    float sd = 0.f;
    for (int d = t; d < D; d += 256) {
        float s = 0.f;
        #pragma unroll
        for (int c = 0; c < HC; c++) s += (x[c * D + d] * inv[row * HC + c] * nw[c * D + d]) * qr_sigm(gt[c * D + d]);
        s *= 1.f / HC;
        mix[(size_t) row * D + d] = s;
        pf_quant_unit(s, d, row, Mp, Ag, sag, t & 31);
        if (sgw) sd += sgw[d] * s;
    }
    if (sgw) {
        sd = p4_bsum(sd, red);
        if (t == 0) sg[row] = qr_sigm(sd);
    }
}

// R += 2 sigmoid(inject) * (the cards' partials in card order); blk keeps the sum (dumps)
__global__ void __launch_bounds__(256) k4_combine(float * R, const float * inj, const float * own, const float * peer, int card, float * blk) {
    const int row = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float a = own[(size_t) row * D + d], b = peer[(size_t) row * D + d];
        const float v = card == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a);
        #pragma unroll
        for (int s = 0; s < HC; s++) R[(size_t) row * HCD + s * D + d] += 2.f * qr_sigm(inj[row * HC + s]) * v;
        if (blk) blk[(size_t) row * D + d] = v;
    }
}

// ------------------------------------------------------------------ GDN ----
// conv over the chunk's rows, the window cs ([3][CCHL], oldest first) before row 0
__device__ __forceinline__ float p4_conv_in(const float * y, const float * cs, int k, int c) {
    return k >= 0 ? y[(size_t) k * P4_NQ + c] : cs[(3 + k) * QR_CCHL + c];
}
__global__ void __launch_bounds__(256) k4_gdn_conv(const float * y, const float * cs, const float * w4, float * conv) {
    const int row = blockIdx.x;
    for (int c = threadIdx.x; c < QR_CCHL; c += 256) {
        const float * wc = w4 + (size_t) c * 4;
        const float o = wc[0] * p4_conv_in(y, cs, row - 3, c) + wc[1] * p4_conv_in(y, cs, row - 2, c) +
                        wc[2] * p4_conv_in(y, cs, row - 1, c) + wc[3] * y[(size_t) row * P4_NQ + c];
        conv[(size_t) row * QR_CCHL + c] = qr_silu(o);
    }
}
// the window after the chunk: its last three inputs (cs is read before it is written)
__global__ void __launch_bounds__(256) k4_gdn_commit(const float * y, float * cs, int m) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= QR_CCHL) return;
    const float a = p4_conv_in(y, cs, m - 3, c), b = p4_conv_in(y, cs, m - 2, c), d = p4_conv_in(y, cs, m - 1, c);
    cs[c] = a; cs[QR_CCHL + c] = b; cs[2 * QR_CCHL + c] = d;
}
// q, k l2-normed per k head; beta and the decay per v head
__global__ void __launch_bounds__(256) k4_gdn_prep(const float * conv, const float * ba, const float * dt, const float * a_,
                                                   float eps, float * qn, float * kn, float * beta, float * dec) {
    __shared__ float red[4];
    const int row = blockIdx.x, t = threadIdx.x, wave = t >> 6;
    for (int h = 0; h < QR_HKL; h++) {
        const float x = t < SS ? conv[(size_t) row * QR_CCHL + h * SS + t] : conv[(size_t) row * QR_CCHL + QR_HKL * SS + h * SS + t - SS];
        float s = x * x;
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        __syncthreads();
        if ((t & 63) == 0) red[wave] = s;
        __syncthreads();
        const float n = t < SS ? red[0] + red[1] : red[2] + red[3];
        const float v = x / sqrtf(n + eps);
        if (t < SS) qn[((size_t) row * QR_HKL + h) * SS + t] = v;
        else        kn[((size_t) row * QR_HKL + h) * SS + t - SS] = v;
    }
    if (t < QR_HVL) {
        beta[row * QR_HVL + t] = qr_sigm(ba[(size_t) row * 2 * QR_HVL + t]);
        const float a = ba[(size_t) row * 2 * QR_HVL + QR_HVL + t] + dt[t];
        const float sp = a > 20.f ? a : log1pf(expf(a));
        dec[row * QR_HVL + t] = expf(sp * a_[t]);
    }
}
// the delta rule over the rows in order: one block per v head, thread j owns state row
// j ([v][k], as decode keeps it) in registers
__global__ void __launch_bounds__(SS) k4_gdn_scan(const float * qn, const float * kn, const float * conv, const float * beta,
                                                  const float * dec, float * state, float * out, int m) {
    __shared__ float sq[SS], sk[SS];
    const int j = blockIdx.x, kh = j % QR_HKL, t = threadIdx.x;
    float * st = state + (size_t) j * SS * SS + (size_t) t * SS;
    float M[SS];
    #pragma unroll
    for (int i = 0; i < SS; i += 4) { const float4 v = *(const float4 *) (st + i); M[i] = v.x; M[i + 1] = v.y; M[i + 2] = v.z; M[i + 3] = v.w; }
    for (int row = 0; row < m; row++) {
        __syncthreads();
        sq[t] = qn[((size_t) row * QR_HKL + kh) * SS + t];
        sk[t] = kn[((size_t) row * QR_HKL + kh) * SS + t];
        __syncthreads();
        const float v = conv[(size_t) row * QR_CCHL + 2 * QR_HKL * SS + j * SS + t];
        const float bt = beta[row * QR_HVL + j], dc = dec[row * QR_HVL + j];
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < SS; i++) { M[i] *= dc; s += M[i] * sk[i]; }
        const float dl = (v - s) * bt;
        float o = 0.f;
        #pragma unroll
        for (int i = 0; i < SS; i++) { M[i] += sk[i] * dl; o += M[i] * sq[i]; }
        out[((size_t) row * QR_HVL + j) * SS + t] = o * (1.f / sqrtf((float) SS));
    }
    #pragma unroll
    for (int i = 0; i < SS; i += 4) *(float4 *) (st + i) = make_float4(M[i], M[i + 1], M[i + 2], M[i + 3]);
}
// rms(o) * ssm_norm * sigmoid(z), quantized as the ssm_out input. A block per (row, head)
__global__ void __launch_bounds__(SS) k4_gdn_out(const float * o, const float * y, const float * nw, float eps,
                                                 int8_t * Ag, float * sag, int Mp) {
    __shared__ float red[2];
    const int row = blockIdx.x / QR_HVL, h = blockIdx.x % QR_HVL, t = threadIdx.x;
    const float v = o[((size_t) row * QR_HVL + h) * SS + t];
    float s = v * v;
    #pragma unroll
    for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
    if ((t & 63) == 0) red[t >> 6] = s;
    __syncthreads();
    const float ms = (red[0] + red[1]) / SS;
    const float z = y[(size_t) row * P4_NQ + QR_CCHL + h * SS + t];
    pf_quant_unit(v / sqrtf(ms + eps) * nw[t] * qr_sigm(z), h * SS + t, row, Mp, Ag, sag, t & 31);
}

// ------------------------------------------------------------ attention ----
// q (heads 0 .. HQL-1, in place) and k (head HQL): RMS norm, rope; k and v to the KV rows
__global__ void __launch_bounds__(HD) k4_attn_prep(float * qg, const float * kr, const float * vr, const float * qnw, const float * knw,
                                                   float * kc, float * vc, int p0, float base, float eps) {
    __shared__ float sx[HD], red[HD / 64];
    const int row = blockIdx.x / (QR_HQL + 1), h = blockIdx.x % (QR_HQL + 1), t = threadIdx.x, pos = p0 + row;
    float * src = h < QR_HQL ? qg + (size_t) row * QR_HQL * 2 * HD + (size_t) h * 2 * HD : nullptr;
    const float xv = h < QR_HQL ? src[t] : kr[(size_t) row * HD + t];
    float s = xv * xv;
    #pragma unroll
    for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
    if ((t & 63) == 0) red[t >> 6] = s;
    __syncthreads();
    float ms = 0.f;
    #pragma unroll
    for (int i = 0; i < HD / 64; i++) ms += red[i];
    ms /= HD;
    sx[t] = xv / sqrtf(ms + eps) * (h < QR_HQL ? qnw[t] : knw[t]);
    __syncthreads();
    float o = sx[t];
    if (t < ROPE) {
        const int i = t % (ROPE / 2);
        const float th = (float) pos * powf(base, -2.f * i / ROPE);
        const float c = cosf(th), sn = sinf(th);
        o = t < ROPE / 2 ? sx[i] * c - sx[i + ROPE / 2] * sn : sx[i] * sn + sx[i + ROPE / 2] * c;
    }
    if (h < QR_HQL) src[t] = o;
    else { kc[(size_t) pos * HD + t] = o; vc[(size_t) pos * HD + t] = vr[(size_t) row * HD + t]; }
}
// causal attention of row `row` (position p0 + row), head h, times sigmoid(gate)
__global__ void __launch_bounds__(HD) k4_attn(const float * qg, const float * kc, const float * vc, int p0, float * ao) {
    __shared__ float sc[QR_MAXCTX], red[HD / 64];
    const int row = blockIdx.x / QR_HQL, h = blockIdx.x % QR_HQL, t = threadIdx.x, wave = t >> 6, lane = t & 63, pos = p0 + row;
    constexpr int NW = HD / 64;
    const float * q = qg + (size_t) row * QR_HQL * 2 * HD + (size_t) h * 2 * HD;
    const float scale = 1.f / sqrtf((float) HD);
    for (int p = wave; p <= pos; p += NW) {
        float s = 0.f;
        for (int i = lane; i < HD; i += 64) s += q[i] * kc[(size_t) p * HD + i];
        #pragma unroll
        for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
        if (lane == 0) sc[p] = s * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int p = t; p <= pos; p += HD) mx = fmaxf(mx, sc[p]);
    #pragma unroll
    for (int k = 32; k > 0; k >>= 1) mx = fmaxf(mx, __shfl_xor(mx, k, 64));
    if (lane == 0) red[wave] = mx;
    __syncthreads();
    mx = red[0];
    #pragma unroll
    for (int i = 1; i < NW; i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int p = t; p <= pos; p += HD) { const float e = expf(sc[p] - mx); sc[p] = e; sum += e; }
    #pragma unroll
    for (int k = 32; k > 0; k >>= 1) sum += __shfl_xor(sum, k, 64);
    if (lane == 0) red[wave] = sum;
    __syncthreads();
    sum = 0.f;
    #pragma unroll
    for (int i = 0; i < NW; i++) sum += red[i];
    float o = 0.f;
    for (int p = 0; p <= pos; p++) o += sc[p] * vc[(size_t) p * HD + t];
    ao[(size_t) row * QR_HQL * HD + h * HD + t] = o / sum * qr_sigm(q[HD + t]);
}

// ------------------------------------------------------------------ MoE ----
// router logits [m][NE] as a tiled f32 GEMM: a block per 64 rows, 4 rows x 16 experts per thread
constexpr int RT4_R = 64, RT4_K = 16;
__global__ void __launch_bounds__(256) k4_router(const float * __restrict__ f, const float * __restrict__ wr, float * __restrict__ out, int m) {
    __shared__ float sF[RT4_R][RT4_K + 4], sW[NE][RT4_K + 4];
    const int t = threadIdx.x, tr = t >> 4, te = t & 15, r0 = blockIdx.x * RT4_R;
    const int fr = t >> 2, fk = (t & 3) << 2;
    float acc[4][16] = {};
    for (int k0 = 0; k0 < D; k0 += RT4_K) {
        *(float4 *) &sF[fr][fk] = r0 + fr < m ? *(const float4 *) (f + (size_t) (r0 + fr) * D + k0 + fk) : make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int e = (t >> 2) + 64 * i;
            *(float4 *) &sW[e][fk] = *(const float4 *) (wr + (size_t) e * D + k0 + fk);
        }
        __syncthreads();
        #pragma unroll 4
        for (int k = 0; k < RT4_K; k++) {
            float fv[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) fv[i] = sF[tr * 4 + i][k];
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                const float w = sW[te + 16 * c][k];
                #pragma unroll
                for (int i = 0; i < 4; i++) acc[i][c] = fmaf(fv[i], w, acc[i][c]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = r0 + tr * 4 + i;
        if (r < m)
            #pragma unroll
            for (int c = 0; c < 16; c++) out[(size_t) r * NE + te + 16 * c] = acc[i][c];
    }
}
// softmax over the experts, the top NE_USED (ties to the lower id), renormalised: a wave per row
__global__ void __launch_bounds__(256) k4_topk(const float * lg, float escale, int * ids, float * wts, int m) {
    const int lane = threadIdx.x & 63, r = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (r >= m) return;
    float l[4], mx = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 4; j++) { l[j] = lg[(size_t) r * NE + lane + 64 * j]; mx = fmaxf(mx, l[j]); }
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) { l[j] = expf(l[j] - mx); s += l[j]; }
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    #pragma unroll
    for (int j = 0; j < 4; j++) l[j] /= s;
    float sum = 0.f, pk = 0.f;
    int idk = 0;
    for (int k = 0; k < NE_USED; k++) {
        float bv = -1.f; int bi = 1 << 30;
        #pragma unroll
        for (int j = 0; j < 4; j++) if (l[j] > bv) { bv = l[j]; bi = lane + 64 * j; }
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sum += bv;
        if (lane == k) { idk = bi; pk = bv; }
        if ((bi & 63) == lane) l[bi >> 6] = -1.f;
    }
    if (lane < NE_USED) {
        ids[(size_t) r * NE_USED + lane] = idk;
        wts[(size_t) r * NE_USED + lane] = pk / sum * escale;
    }
}
// counting sort of the (row, expert) pairs by expert (ink2_prefill.h's k_pf_sort)
__global__ void __launch_bounds__(256) k4_sort(const int * ids, int np, int * start, int * perm, int * inv) {
    __shared__ int cnt[NE], cur[NE], st[NE];
    const int tid = threadIdx.x;
    for (int e = tid; e < NE; e += 256) cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < np; p += 256) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int e = 0; e < NE; e++) { st[e] = s; cur[e] = s; s += cnt[e]; }
    }
    __syncthreads();
    for (int e = tid; e < NE; e += 256) start[e] = st[e];
    if (tid == 0) start[NE] = np;
    for (int p = tid; p < np; p += 256) { const int q = atomicAdd(&cur[ids[p]], 1); perm[q] = p; inv[p] = q; }
}
// tile lists (ink2_prefill.h's k_pf_tiles2): A holds BN-wide tiles (full ones and
// remainders over BN/2), B the BN/2-wide ones, C (BN = 64) the 16-wide ones
constexpr int TM4_B = P4_NP / 16 + NE, TM4_C = P4_NP / 16 + 2 * NE, TM4_N = P4_NP / 16 + 3 * NE;
template <int BN>
__global__ void __launch_bounds__(256) k4_tiles(const int * start, int4 * tm, int * ntl) {
    __shared__ int offa[NE], offb[NE], offc[NE];
    if (threadIdx.x == 0) {
        int sa = 0, sb = 0, sc = 0;
        for (int e = 0; e < NE; e++) {
            const int cnt = start[e + 1] - start[e], r = cnt % BN;
            offa[e] = sa; offb[e] = sb; offc[e] = sc;
            sa += cnt / BN + (r > BN / 2);
            if constexpr (BN == 64) { sb += (r > 16 && r <= 32); sc += (r > 0 && r <= 16); }
            else sb += (r > 0 && r <= BN / 2);
        }
        ntl[0] = sa; ntl[1] = sb; ntl[2] = sc;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < NE; e += 256) {
        const int a0 = start[e], cnt = start[e + 1] - a0, full = cnt / BN, r = cnt % BN;
        for (int j = 0; j < full; j++) tm[offa[e] + j] = make_int4(e, a0 + j * BN, BN, 0);
        if (r > BN / 2) tm[offa[e] + full] = make_int4(e, a0 + full * BN, r, 0);
        else if constexpr (BN == 64) {
            if (r > 16) tm[TM4_B + offb[e]] = make_int4(e, a0 + full * BN, r, 0);
            else if (r > 0) tm[TM4_C + offc[e]] = make_int4(e, a0 + full * BN, r, 0);
        } else if (r > 0) tm[TM4_B + offb[e]] = make_int4(e, a0 + full * BN, r, 0);
    }
}

// The grouped expert GEMM body of ink2_prefill.h (moe_gemm_body). One tile is {expert,
// first pair slot, count}; a block covers 64 weight rows of that expert and the tile's
// pairs. With GATHER the activation rows come from the chunk's row planes through the
// sorted pair list (gate | up); otherwise they are slot-major (down). SWI: the tile's rows
// 0..31 are gate rows bx*32.. of W and rows 32..63 the same up rows of W2, and the
// epilogue writes silu(g) * u quantized into the down input planes ([K/128][np][128]).
struct p4_swo { int8_t * q = nullptr; float * qs = nullptr; int np = 0; };
template <int BN, int GATHER, int NTT, int SWI>
__device__ __forceinline__ void p4_moe_body(const int4 tl, int bx,
        const char * __restrict__ W, const __half * __restrict__ sw, const char * __restrict__ W2, const __half * __restrict__ sw2,
        int64_t ldw, const int * __restrict__ perm, const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp, int K,
        float * __restrict__ C, int ldc, int N, const p4_swo so) {
    constexpr int NT = NTT, RG = 256 / NT, RR = 64 / RG, NH = BN / NT;
    constexpr int NXF = BN * 4 >= 256 ? BN * 4 / 256 : 1;
    __shared__ union {
        struct { pf_u32x4 wlo[64][4], whi[64][4]; unsigned short wd[4][64]; pf_xrow x[BN]; float xd[BN][4]; } g;
        struct { float a[32][BN + 1]; float u[BN * 32]; } f;
    } sm;
    const int t = threadIdx.x, tx = t % NT, ty = t / NT;
    const int nkb = K / 32, row0 = bx * 64, cnt = tl.z;
    const int64_t eoff = (int64_t) tl.x * N;          // the expert's first row
    unsigned wrow;
    if constexpr (SWI) {
        wrow = (unsigned) (bx * 32 + ((t / 4) & 31));
        if (t / 4 >= 32) { W = W2; sw = sw2; }
    } else {
        wrow = (unsigned) min(row0 + t / 4, N - 1);
    }
    const char * wp = W + (eoff + wrow) * ldw + (t % 4) * 32;
    const __half * wsp = sw + (eoff + wrow) * nkb + t % 4;
    unsigned xo[NXF], xsc[NXF];
    bool xok[NXF];
    #pragma unroll
    for (int i = 0; i < NXF; i++) {
        const int e = t + 256 * i;
        xok[i] = e < BN * 4;
        const int slot = xok[i] ? e / 4 : 0;
        const int sl = min(slot, cnt - 1);
        const int row = GATHER ? (perm[tl.y + sl] / NE_USED) : (tl.y + sl);
        xo[i] = (unsigned) (row * 128 + (e % 4) * 32);
        xsc[i] = (unsigned) (row * 4 + e % 4);
    }
    float acc[RR][NH] = {};
    pf_u32x4 pwlo, pwhi, pxlo[NXF], pxhi[NXF];
    unsigned short pwd;
    float pxd[NXF];
    auto prefetch = [&](int sb0) {
        const pf_u32x4 * ws = (const pf_u32x4 *) (wp + (size_t) sb0 * 32);
        pwlo = ws[0]; pwhi = ws[1];
        pwd = ((const unsigned short *) wsp)[sb0];
        const unsigned grp = (unsigned) (sb0 / 4) * (unsigned) Mp;
        #pragma unroll
        for (int i = 0; i < NXF; i++) {
            if (!xok[i]) continue;
            const pf_u32x4 * p = (const pf_u32x4 *) (Ag + grp * 128u + xo[i]);
            pxlo[i] = p[0]; pxhi[i] = p[1];
            pxd[i] = sag[grp * 4u + xsc[i]];
        }
    };
    auto store = [&]() {
        const int ks = (t % 4) ^ ((t / 4 / RR) & 3);
        sm.g.wlo[t / 4][ks] = pwlo; sm.g.whi[t / 4][ks] = pwhi; sm.g.wd[t % 4][t / 4] = pwd;
        #pragma unroll
        for (int i = 0; i < NXF; i++) {
            if (!xok[i]) continue;
            const int e = t + 256 * i;
            sm.g.x[e / 4].q[e % 4][0] = pxlo[i]; sm.g.x[e / 4].q[e % 4][1] = pxhi[i];
            sm.g.xd[e / 4][e % 4] = pxd[i];
        }
    };
    prefetch(0);
    const int rb = ty * RR;
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
            int xq[NH][8];
            float dx[NH];
            #pragma unroll
            for (int n = 0; n < NH; n++) {
                const pf_u32x4 q0 = sm.g.x[tx + NT * n].q[kk][0], q1 = sm.g.x[tx + NT * n].q[kk][1];
                xq[n][0] = q0.x; xq[n][1] = q0.y; xq[n][2] = q0.z; xq[n][3] = q0.w;
                xq[n][4] = q1.x; xq[n][5] = q1.y; xq[n][6] = q1.z; xq[n][7] = q1.w;
                dx[n] = sm.g.xd[tx + NT * n][kk];
            }
            const int kw = kk ^ (ty & 3);
            pf_u32x4 wlo = sm.g.wlo[rb][kw], whi = sm.g.whi[rb][kw];
            #pragma unroll
            for (int r = 0; r < RR; r++) {
                const pf_u32x4 lo = wlo, hi = whi;
                if (r + 1 < RR) { wlo = sm.g.wlo[rb + r + 1][kw]; whi = sm.g.whi[rb + r + 1][kw]; }
                const float d = __half2float(__ushort_as_half(sm.g.wd[kk][rb + r]));
                #pragma unroll
                for (int n = 0; n < NH; n++) {
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4(xq[n][0], (int) lo.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq[n][1], (int) lo.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq[n][2], (int) lo.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq[n][3], (int) lo.w, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq[n][4], (int) hi.x, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq[n][5], (int) hi.y, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq[n][6], (int) hi.z, isum, false);
                    isum = __builtin_amdgcn_sdot4(xq[n][7], (int) hi.w, isum, false);
                    acc[r][n] = __builtin_fmaf((float) isum, dx[n] * d, acc[r][n]);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (SWI) {
        #pragma unroll
        for (int n = 0; n < NH; n++) {
            const int slot = tx + NT * n;
            #pragma unroll
            for (int r = 0; r < RR; r++) {
                if (rb < 32) sm.f.a[rb + r][slot] = acc[r][n];
                else sm.f.u[slot * 32 + ((rb - 32 + r) ^ (slot & 31))] = acc[r][n];
            }
        }
        __syncthreads();
        const int j0 = bx * 32;
        for (int i = t; i < BN * 32; i += 256) {
            const int slot = i / 32, jj = i % 32;
            const float g = sm.f.a[jj][slot], u = sm.f.u[slot * 32 + (jj ^ (slot & 31))];
            const float x = qr_silu(g) * u;
            const float amax = qz_amax32(fabsf(x));
            if (slot < cnt) {
                const float d = amax / 127.f;
                const int j = j0 + jj;
                const size_t dd = (size_t) (j / 128) * so.np + tl.y + slot;
                so.q[dd * 128 + j % 128] = (int8_t) qz_q8_code_div(x, amax, d);
                if (jj == 0) so.qs[dd * 4 + (j % 128) / 32] = qz_q8_scale(d);
            }
        }
        return;
    }
    #pragma unroll
    for (int n = 0; n < NH; n++) {
        const int slot = tx + NT * n;
        if (slot >= cnt) continue;
        float * dst = C + (size_t) (tl.y + slot) * ldc + row0 + rb;
        #pragma unroll
        for (int r = 0; r < RR; r++) if (row0 + rb + r < N) dst[r] = acc[r][n];
    }
}
template <int BN, int GATHER, int SWI>
__global__ void __launch_bounds__(256, BN == 16 ? 3 : 2) k4_moe_gemm(const int4 * tm, const int * ntl,
        const char * W, const __half * sw, const char * W2, const __half * sw2, int64_t ldw, const int * perm,
        const int8_t * Ag, const float * sag, int Mp, int K, float * C, int ldc, int N, const p4_swo so) {
    if ((int) blockIdx.y >= *ntl) return;
    p4_moe_body<BN, GATHER, (BN < 64 ? BN : 64), SWI>(tm[blockIdx.y], blockIdx.x, W, sw, W2, sw2, ldw, perm, Ag, sag, Mp, K, C, ldc, N, so);
}
// per row: the experts' outputs weighted in the router's order, then the gated shared expert
__global__ void __launch_bounds__(256) k4_moe_reduce(const float * yd, const int * inv, const float * wts, const float * ys,
                                                     const float * sg, float * out) {
    const int r = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += 256) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < NE_USED; k++) s += wts[r * NE_USED + k] * yd[(size_t) inv[r * NE_USED + k] * D + d];
        s += sg[r] * ys[(size_t) r * D + d];
        out[(size_t) r * D + d] = s;
    }
}

// ------------------------------------------------------------------ PLE ----
__global__ void __launch_bounds__(PLE_DIM) k4_ple_gather(const int * rows, const int8_t * pv, const __half * ps, int64_t ld,
                                                         int8_t * Ag, float * sag, int Mp) {
    const int row = blockIdx.x / PLE_HEADS, h = blockIdx.x % PLE_HEADS, t = threadIdx.x;
    const int64_t r = rows[row * PLE_HEADS + h];
    const float v = (float) pv[r * ld + t] * __half2float(ps[r * (PLE_DIM / 32) + t / 32]);
    pf_quant_unit(v, h * PLE_DIM + t, row, Mp, Ag, sag, t & 31);
}
// the 4 stream gates of a row and its normed gated value xn (the conv input)
__global__ void __launch_bounds__(256) k4_ple_gate(const float * R, const float * key, const float * val, const float * pnk,
                                                   const float * pnq, const float * pnc, float eps, float * pg, float * xn) {
    __shared__ float red[4];
    const int row = blockIdx.x, t = threadIdx.x;
    const float * x = R + (size_t) row * HCD, * ky = key + (size_t) row * HCD, * vl = val + (size_t) row * D;
    float vv = 0.f;
    for (int i = t; i < D; i += 256) vv += vl[i] * vl[i];
    const float vss = p4_bsum(vv, red);
    for (int s = 0; s < HC; s++) {
        float a = 0.f, b = 0.f;
        for (int i = t; i < D; i += 256) { a += ky[s * D + i] * ky[s * D + i]; b += x[s * D + i] * x[s * D + i]; }
        a = p4_bsum(a, red); b = p4_bsum(b, red);
        const float ik = 1.f / sqrtf(a / D + eps), iq = 1.f / sqrtf(b / D + eps);
        float dt = 0.f;
        for (int i = t; i < D; i += 256) dt += (ky[s * D + i] * ik * pnk[s * D + i]) * (x[s * D + i] * iq * pnq[s * D + i]);
        dt = p4_bsum(dt, red) * (1.f / sqrtf((float) D));
        const float mag = sqrtf(fmaxf(fabsf(dt), 1e-6f));
        const float g = qr_sigm(dt > 0.f ? mag : (dt < 0.f ? -mag : 0.f));
        const float inv = 1.f / sqrtf(g * g * vss / D + eps);
        if (t == 0) pg[row * HC + s] = g;
        for (int i = t; i < D; i += 256) xn[(size_t) row * HCD + s * D + i] = vl[i] * g * inv * pnc[s * D + i];
    }
}
// the dilated conv (taps at p, p - 3, p - 6, p - 9) over the chunk's rows and the ring of
// earlier positions, then R += gated + silu(conv)
__global__ void __launch_bounds__(256) k4_ple_conv(const float * xn, const float * val, const float * pg, const __half * pconv,
                                                   const float * hist, int p0, float * R) {
    constexpr int DIL = NGRAM, HIST = 3 * DIL;
    const int row = blockIdx.x, pos = p0 + row;
    for (int c = threadIdx.x; c < HCD; c += 256) {
        const int s = c / D;
        const float gated = val[(size_t) row * D + c % D] * pg[row * HC + s];
        float o = __half2float(pconv[(size_t) c * 4 + 3]) * xn[(size_t) row * HCD + c];
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            const int back = (3 - k) * DIL;
            float xh = 0.f;
            if (row >= back) xh = xn[(size_t) (row - back) * HCD + c];
            else if (pos >= back) xh = hist[(size_t) ((pos - back) % HIST) * HCD + c];
            o += __half2float(pconv[(size_t) c * 4 + k]) * xh;
        }
        R[(size_t) row * HCD + c] += gated + qr_silu(o);
    }
}
// the ring after the chunk: its last HIST rows
__global__ void __launch_bounds__(256) k4_ple_hist(const float * xn, int p0, int m, float * hist) {
    constexpr int HIST = 3 * NGRAM;
    const int row = m - 1 - blockIdx.x;
    if (row < 0) return;
    for (int c = threadIdx.x; c < HCD; c += 256) hist[(size_t) ((p0 + row) % HIST) * HCD + c] = xn[(size_t) row * HCD + c];
}

// ---------------------------------------------------------------- host ----
struct p4_plane { int8_t * q = nullptr; float * s = nullptr; };

struct p4_card {
    hipStream_t st = nullptr;
    float * R, * INV, * LI, * INJ, * GATE, * MIX, * SG;
    p4_plane P8K, P256, P2K, PA, PS, PE;
    float * Y, * BA, * CONV, * QN, * KN, * BETA, * DEC, * O;
    float * QG, * KR, * VR, * AO;
    float * PART, * PEER[2], * BLK;
    float * RL, * WTS, * YD, * YS;
    int * IDS, * PERM, * INV2, * START, * NTL; int4 * TM;
    p4_plane APQ;
    float * KEY, * VAL, * PG, * PXN;
    int * TOK, * RW;
};

struct q4p_engine : q4c_engine {
    p4_card P[2];
    int xbuf = 0;
    bool pf_ready = false;

    static float * fa(size_t n) { float * p; QR_CHECK(hipMalloc(&p, n * 4)); QR_CHECK(hipMemset(p, 0, n * 4)); return p; }
    static int * ia(size_t n) { int * p; QR_CHECK(hipMalloc(&p, n * 4)); return p; }
    static p4_plane pa(int K, int Mp) { p4_plane p; QR_CHECK(hipMalloc(&p.q, (size_t) K * Mp)); p.s = fa((size_t) K / 32 * Mp); return p; }

    bool pf_alloc() {
        for (int c = 0; c < 2; c++) {
            on(c);
            p4_card & b = P[c];
            QR_CHECK(hipStreamCreate(&b.st));
            const size_t M = P4_M;
            b.R = fa(M * HCD); b.INV = fa(M * HC); b.LI = fa(M * (HCR + HC)); b.INJ = fa(M * HC); b.GATE = fa(M * HCD);
            b.MIX = fa(M * D); b.SG = fa(M);
            b.P8K = pa(HCD, P4_M); b.P256 = pa(HCR, P4_M); b.P2K = pa(D, P4_M); b.PA = pa(QR_HQL * HD > QR_HVL * SS ? QR_HQL * HD : QR_HVL * SS, P4_M);
            b.PS = pa(P4_FSL, P4_M); b.PE = pa(PLE_HEADS * PLE_DIM, P4_M);
            b.Y = fa(M * P4_NQ); b.BA = fa(M * 2 * QR_HVL); b.CONV = fa(M * QR_CCHL); b.QN = fa(M * QR_HKL * SS); b.KN = fa(M * QR_HKL * SS);
            b.BETA = fa(M * QR_HVL); b.DEC = fa(M * QR_HVL); b.O = fa(M * QR_HVL * SS);
            b.QG = fa(M * QR_HQL * 2 * HD); b.KR = fa(M * HD); b.VR = fa(M * HD); b.AO = fa(M * QR_HQL * HD);
            b.PART = fa(M * D); b.PEER[0] = fa(M * D); b.PEER[1] = fa(M * D); b.BLK = fa(M * D);
            b.RL = fa(M * NE); b.WTS = fa(M * NE_USED); b.YD = fa((size_t) P4_NP * D); b.YS = fa(M * D);
            b.IDS = ia(P4_NP); b.PERM = ia(P4_NP); b.INV2 = ia(P4_NP); b.START = ia(NE + 1); b.NTL = ia(4);
            QR_CHECK(hipMalloc(&b.TM, (size_t) TM4_N * sizeof(int4)));
            b.APQ = pa(P4_FL, P4_NP);
            b.KEY = fa(M * HCD); b.VAL = fa(M * D); b.PG = fa(M * HC); b.PXN = fa(M * HCD);
            b.TOK = ia(P4_M); b.RW = ia((size_t) P4_M * PLE_HEADS);
        }
        size_t fr = 0, tot = 0;
        on(0); QR_CHECK(hipMemGetInfo(&fr, &tot));
        fprintf(stderr, "qwen4 m3: prefill buffers for %d-row chunks, card 0 has %.2f GB free\n", P4_M, fr / 1e9);
        pf_ready = true;
        return true;
    }

    // C[m][N] = A . W over the plane (pf_gemm), on card c's stream
    void gemm(int c, const p4_plane & A, const qw & W, float * C, int ldc, int N, int m, int Mp) {
        const int nt = Mp / PF_MT;
        pf_gemm_go<0>(nt, m, dim3((N + 63) / 64, nt), P[c].st, (const int8_t *) A.q, (const float *) A.s, Mp,
                      (const char *) W.v, W.s, (int) W.ldv, W.K, C, ldc, N, 0, 0, (unsigned short *) nullptr,
                      (const char *) nullptr, (const __half *) nullptr, (int8_t *) nullptr, (float *) nullptr);
    }
    // the shared expert's gate | up, the epilogue's quantized silu(g) * u into Q
    void gemm_swi(int c, const p4_plane & A, const qw & G, const qw & U, p4_plane & Q, int m, int Mp) {
        const int nt = Mp / PF_MT;
        pf_gemm_go<1>(nt, m, dim3(G.N / 32, nt), P[c].st, (const int8_t *) A.q, (const float *) A.s, Mp,
                      (const char *) G.v, G.s, (int) G.ldv, G.K, (float *) nullptr, 0, G.N, 0, 0, (unsigned short *) nullptr,
                      (const char *) U.v, U.s, Q.q, Q.s);
    }
    template <int BN, int G, int S>
    void moe_l(int c, const int4 * tm, const int * ntl, int ny, const qw & W, const qw * W2, const p4_plane & A, int Mp,
               float * C, int N, const p4_swo & so) {
        const int nx = S ? P4_FL / 32 : N / 64;
        k4_moe_gemm<BN, G, S><<<dim3(nx, ny), 256, 0, P[c].st>>>(tm, ntl, (const char *) W.v, W.s,
            W2 ? (const char *) W2->v : nullptr, W2 ? W2->s : nullptr, W.ldv, P[c].PERM, A.q, A.s, Mp, W.K, C, D, N, so);
    }
    template <int G, int S>
    void moe(int c, int bn, const qw & W, const qw * W2, const p4_plane & A, int Mp, float * C, int N, const p4_swo & so) {
        p4_card & b = P[c];
        const int yt = P4_NP / 16 + NE;   // the most tiles list A can hold; blocks past ntl exit
        if (bn == 16) { moe_l<16, G, S>(c, b.TM, b.NTL, yt, W, W2, A, Mp, C, N, so); moe_l<16, G, S>(c, b.TM + TM4_B, b.NTL + 1, NE, W, W2, A, Mp, C, N, so); }
        else if (bn == 32) { moe_l<32, G, S>(c, b.TM, b.NTL, yt, W, W2, A, Mp, C, N, so); moe_l<16, G, S>(c, b.TM + TM4_B, b.NTL + 1, NE, W, W2, A, Mp, C, N, so); }
        else {
            moe_l<64, G, S>(c, b.TM, b.NTL, yt, W, W2, A, Mp, C, N, so);
            moe_l<32, G, S>(c, b.TM + TM4_B, b.NTL + 1, NE, W, W2, A, Mp, C, N, so);
            moe_l<16, G, S>(c, b.TM + TM4_C, b.NTL + 2, NE, W, W2, A, Mp, C, N, so);
        }
    }

    // both cards' PART to the peer's PEER[xbuf], then the combine on each card
    void exchange_combine(int m) {
        for (int c = 0; c < 2; c++) {
            const int d = 1 - c;
            on(c);
            QR_CHECK(qz_xcopy(P[d].PEER[xbuf], d, P[d].st, P[c].PART, c, P[c].st, (size_t) m * D * 4));
        }
        for (int c = 0; c < 2; c++) {
            on(c);
            k4_combine<<<m, 256, 0, P[c].st>>>(P[c].R, P[c].INJ, P[c].PART, P[c].PEER[xbuf], c, dump.on ? P[c].BLK : nullptr);
        }
        xbuf ^= 1;
    }
    void mix(int c, const float * nw, const qw & di, const qw & up, int m, int Mp, const float * sgw) {
        p4_card & b = P[c];
        k4_mixnorm<<<m, 256, 0, b.st>>>(b.R, nw, hp.eps, b.INV, b.P8K.q, b.P8K.s, Mp);
        gemm(c, b.P8K, di, b.LI, HCR + HC, di.N, m, Mp);
        k4_lo<<<m, 256, 0, b.st>>>(b.LI, HCR + HC, b.P256.q, b.P256.s, Mp, b.INJ);
        gemm(c, b.P256, up, b.GATE, HCD, HCD, m, Mp);
        k4_mixed<<<m, 256, 0, b.st>>>(b.R, b.INV, nw, b.GATE, b.P2K.q, b.P2K.s, Mp, b.MIX, sgw, b.SG);
    }

    // debug dumps under M2a's names, one row per token (card 0)
    void drows(const std::string & name, int occ, const float * dev, int ncols, int m) {
        std::vector<float> h((size_t) m * ncols);
        QR_CHECK(hipMemcpy(h.data(), dev, h.size() * 4, hipMemcpyDeviceToHost));
        for (int r = 0; r < m; r++) dump.addh(name, occ, h.data() + (size_t) r * ncols, {ncols});
    }
    void drows_i(const std::string & name, int occ, const int * dev, int ncols, int m) {
        for (int r = 0; r < m; r++) dump.addi(name, occ, dev + (size_t) r * ncols, ncols);
    }

    // rows p0 .. p0 + m - 1 of the prompt
    void chunk(const int32_t * tok, int p0, int m) {
        const int Mp = (m + PF_MT - 1) / PF_MT * PF_MT;
        std::vector<int> rw((size_t) m * PLE_HEADS);
        for (int r = 0; r < m; r++) {
            toks.push_back(tok[r]);
            const int n = (int) toks.size();
            q40_ple_rows(tok[r], n >= 2 ? toks[n - 2] : -1, n >= 3 ? toks[n - 3] : -1, hp, &rw[(size_t) r * PLE_HEADS]);
        }
        for (int c = 0; c < 2; c++) {
            on(c);
            p4_card & b = P[c];
            QR_CHECK(hipMemcpyAsync(b.TOK, tok, (size_t) m * 4, hipMemcpyHostToDevice, b.st));
            QR_CHECK(hipMemcpyAsync(b.RW, rw.data(), rw.size() * 4, hipMemcpyHostToDevice, b.st));
            k4_embed<<<m, 256, 0, b.st>>>(b.TOK, C[c].emb_v, C[c].emb_s, C[c].emb_ld, b.R);
        }
        auto sync0 = [&]() { on(0); QR_CHECK(hipStreamSynchronize(P[0].st)); };
        for (int il = 0; il < NL; il++) {
            if (il == PLE_LAYER) {
                for (int c = 0; c < 2; c++) {
                    on(c);
                    p4_card & b = P[c];
                    qr_card & K = C[c];
                    const qr_layer & l = K.ly[il];
                    k4_ple_gather<<<m * PLE_HEADS, PLE_DIM, 0, b.st>>>(b.RW, K.ple_v, K.ple_s, K.ple_ld, b.PE.q, b.PE.s, Mp);
                    gemm(c, b.PE, l.ple_key, b.KEY, HCD, HCD, m, Mp);
                    gemm(c, b.PE, l.ple_value, b.VAL, D, D, m, Mp);
                    k4_ple_gate<<<m, 256, 0, b.st>>>(b.R, b.KEY, b.VAL, l.pnk, l.pnq, l.pnc, hp.eps, b.PG, b.PXN);
                    k4_ple_conv<<<m, 256, 0, b.st>>>(b.PXN, b.VAL, b.PG, l.pconv, K.ple_hist, p0, b.R);
                    k4_ple_hist<<<m < 3 * NGRAM ? m : 3 * NGRAM, 256, 0, b.st>>>(b.PXN, p0, m, K.ple_hist);
                }
            }
            const bool recr = C[0].ly[il].recr;
            // ---- attention / GDN block
            for (int c = 0; c < 2; c++) {
                on(c);
                p4_card & b = P[c];
                qr_card & K = C[c];
                const qr_layer & l = K.ly[il];
                mix(c, l.hc_norm[0], l.hc_di[0], l.hc_up[0], m, Mp, nullptr);
                if (recr) {
                    gemm(c, b.P2K, l.qkvz, b.Y, P4_NQ, P4_NQ, m, Mp);
                    gemm(c, b.P2K, l.ba, b.BA, 2 * QR_HVL, 2 * QR_HVL, m, Mp);
                    k4_gdn_conv<<<m, 256, 0, b.st>>>(b.Y, K.gdn_hist[il], l.conv, b.CONV);
                    k4_gdn_commit<<<QR_CCHL / 256, 256, 0, b.st>>>(b.Y, K.gdn_hist[il], m);
                    k4_gdn_prep<<<m, 256, 0, b.st>>>(b.CONV, b.BA, l.dt, l.a, hp.eps, b.QN, b.KN, b.BETA, b.DEC);
                    k4_gdn_scan<<<QR_HVL, SS, 0, b.st>>>(b.QN, b.KN, b.CONV, b.BETA, b.DEC, K.gdn_state[il], b.O, m);
                    k4_gdn_out<<<m * QR_HVL, SS, 0, b.st>>>(b.O, b.Y, l.ssm_norm, hp.eps, b.PA.q, b.PA.s, Mp);
                    gemm(c, b.PA, l.ssm_out, b.PART, D, D, m, Mp);
                } else {
                    gemm(c, b.P2K, l.wq, b.QG, QR_HQL * 2 * HD, QR_HQL * 2 * HD, m, Mp);
                    gemm(c, b.P2K, l.wk, b.KR, HD, HD, m, Mp);
                    gemm(c, b.P2K, l.wv, b.VR, HD, HD, m, Mp);
                    k4_attn_prep<<<m * (QR_HQL + 1), HD, 0, b.st>>>(b.QG, b.KR, b.VR, l.qn, l.kn, K.kc[il], K.vc[il], p0, hp.rope_base, hp.eps);
                    k4_attn<<<m * QR_HQL, HD, 0, b.st>>>(b.QG, K.kc[il], K.vc[il], p0, b.AO);
                    pf_quant<<<m, 256, 0, b.st>>>(b.AO, QR_HQL * HD, QR_HQL * HD, b.PA.q, b.PA.s, Mp, 0);
                    gemm(c, b.PA, l.wo, b.PART, D, D, m, Mp);
                }
            }
            if (dump.on) { sync0(); drows(nm("hc_mixed", il), 0, P[0].MIX, D, m); }
            exchange_combine(m);
            if (dump.on) {
                sync0();
                drows(nm(recr ? "linear_attn_out" : "attn_output", il), 0, P[0].BLK, D, m);
                drows(nm("hc_combine", il), 0, P[0].R, HCD, m);
            }
            // ---- MoE FFN
            for (int c = 0; c < 2; c++) {
                on(c);
                p4_card & b = P[c];
                const qr_layer & l = C[c].ly[il];
                mix(c, l.hc_norm[1], l.hc_di[1], l.hc_up[1], m, Mp, l.sgw);
                const int np = m * NE_USED;
                k4_router<<<(m + RT4_R - 1) / RT4_R, 256, 0, b.st>>>(b.MIX, l.router, b.RL, m);
                k4_topk<<<(m + 3) / 4, 256, 0, b.st>>>(b.RL, hp.expert_scale, b.IDS, b.WTS, m);
                k4_sort<<<1, 256, 0, b.st>>>(b.IDS, np, b.START, b.PERM, b.INV2);
                const int per = np / NE, bn = per < 12 ? 16 : per < 48 ? 32 : 64;
                if (bn == 16) k4_tiles<16><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                else if (bn == 32) k4_tiles<32><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                else k4_tiles<64><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                p4_swo so; so.q = b.APQ.q; so.qs = b.APQ.s; so.np = np;
                moe<1, 1>(c, bn, l.ge, &l.ue, b.P2K, Mp, nullptr, P4_FL, so);
                moe<0, 0>(c, bn, l.de, nullptr, b.APQ, np, b.YD, D, p4_swo{});
                gemm_swi(c, b.P2K, l.gs, l.us, b.PS, m, Mp);
                gemm(c, b.PS, l.ds, b.YS, D, D, m, Mp);
                k4_moe_reduce<<<m, 256, 0, b.st>>>(b.YD, b.INV2, b.WTS, b.YS, b.SG, b.PART);
            }
            if (dump.on) { sync0(); drows(nm("hc_mixed", il), 1, P[0].MIX, D, m); drows_i(nm("ffn_moe_topk", il), 0, P[0].IDS, NE_USED, m); }
            exchange_combine(m);
            if (dump.on) {
                sync0();
                drows(nm("ffn_out", il), 0, P[0].BLK, D, m);
                drows(nm("l_last", il), 0, P[0].R, HCD, m);
            }
        }
        for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipStreamSynchronize(P[c].st)); QR_CHECK(hipGetLastError()); }
    }

    // the prompt: all but its last token prefilled in chunks, the last one stepped (its logits)
    int run_prompt(const int32_t * prompt, int n) {
        const char * e = getenv("QWEN4_PREFILL");
        if ((e && !strcmp(e, "0")) || n < 2) return run_prompt_as<q4p_engine>(prompt, n);
        if (!pf_ready && !pf_alloc()) return -1;
        const auto t0 = std::chrono::steady_clock::now();
        for (int p0 = 0; p0 < n - 1; p0 += P4_M) {
            const int m = std::min(P4_M, n - 1 - p0);
            chunk(prompt + p0, p0, m);
        }
        const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "qwen4 m3: prefilled %d rows in %.3f s (%.0f tok/s)\n", n - 1, tp, (n - 1) / tp);
        return step(prompt[n - 1], n - 1);
    }
};

extern "C" int qz_qwen4_m3_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir) {
    return qr_drive<q4p_engine>(model, prompt, n, n_gen, gen, dump_dir, "m3");
}
