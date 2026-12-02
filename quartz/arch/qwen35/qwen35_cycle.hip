// T-row cycle kernel. One persistent launch runs T rows through the trunk and the head
// and verifies on device. The recurrent state commits lazily through a replay ring.
#pragma once
#include "qwen35_flash9c.h"

// Per-card geometry (tp2.h). TR is the row capacity of the replay ring.
template <int TR = QZ_TMAX> struct qz_geo {
    static constexpr int HV = QZ_HV / QZ_NC, HK = QZ_HK / QZ_NC, CCH = QZ_CCH / QZ_NC, G = QZ_G / QZ_NC, AQ = QZ_AQ / QZ_NC,
                         AKV = QZ_AKV / QZ_NC, HQ = QZ_HQ / QZ_NC, HKV = QZ_HKV / QZ_NC, FF = QZ_FF / QZ_NC;
    static constexpr int RING_CONV = 0, RING_QKV = TR * CCH, RING_BETA = 2 * TR * CCH,
                         RING_ALPH = 2 * TR * CCH + TR * HV, RING_PAR = 2 * TR * CCH + 2 * TR * HV;
};

// LDS scratch of qz_dn_rows: one head's DN phase over n_rep replay rows from rp, then
// T new rows from rc. Only the state recurrence is serial; n_rep <= CAP, the ring size.
template <int T, int CAP = QZ_TMAX> struct qz_dn_rows_lds {
    float q[CAP + T][QZ_S];
    float k[CAP + T][QZ_S];
    float v[CAP + T][QZ_S];
    float qr[CAP + T][4];         // l2 partials: q half 0/1, k half 0/1
    float inv[CAP + T][2];        // q / k inverse norms
    float beta[CAP + T], dec[CAP + T];
    float part[4][QZ_S];
    float d[QZ_S];
    float opb[4][QZ_S];         // last row's o partials per band, summed on the next row
    float op[T][QZ_S];          // o of the new rows, band-summed in the same order
    float orr[T][2];            // rms partials of the new rows
};

// TR is the row capacity of the rc and rp rings: QZ_TMAX, or 12 for the verify.
// BUF = true: st is the head base (dn_state + (h << 14)), accessed via an SGPR buffer
// descriptor + soffset so LLVM does not keep 32 64-bit pointers live across the recurrence.
template <int T, int CAP = QZ_TMAX, int TR = QZ_TMAX, bool BUF = false> __device__ __forceinline__ void qz_dn_rows(
        float * st, int n_rep, const float * rp, const float * rc, const float * y_gate,
        const float * dt_bias, const float * ssm_a, const float * ssm_norm_w,
        unsigned char * pl_vals, float * pl_scal, int h, float eps,
        qz_dn_rows_lds<T, CAP> * L, int tid, bool commit_now = false) {
    using Gm = qz_geo<TR>;
    const int kh = h % Gm::HK;
    const int nr = n_rep + T;                       // rows, replay first
    const int wave = tid >> 6, lane = tid & 63;
    const float epsn = eps * (1.f / 128.f);
    // Prep: one unit is (row, q or k, half), one per wave. Also v rows and beta/decay.
    for (int u = wave; u < nr * 4; u += 8) {
        const int b = u >> 2, w = u & 3;
        const float * src = (b < n_rep ? rp + Gm::RING_CONV + (size_t) b * Gm::CCH : rc + Gm::RING_CONV + (size_t)(b - n_rep) * Gm::CCH);
        const int e = (w & 1) * 64 + lane;
        float x;
        if (w < 2) { x = src[kh * QZ_S + e]; L->q[b][e] = x; }
        else       { x = src[QZ_S * Gm::HK + kh * QZ_S + e]; L->k[b][e] = x; }
        float sq;
        {   // unfused square, then a shuffle tree as in the step kernel
            #pragma clang fp contract(off)
            sq = x * x;
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) sq += __shfl_down(sq, off, 64);
        if (lane == 0) L->qr[b][w] = sq;
    }
    for (int i = tid; i < nr * QZ_S; i += 512) {
        const int b = i >> 7, j = i & (QZ_S - 1);
        const float * src = (b < n_rep ? rp + Gm::RING_CONV + (size_t) b * Gm::CCH : rc + Gm::RING_CONV + (size_t)(b - n_rep) * Gm::CCH);
        L->v[b][j] = src[2 * QZ_S * Gm::HK + h * QZ_S + j];
    }
    if (tid < nr) {
        const int b = tid;
        const float * pb = b < n_rep ? rp + Gm::RING_BETA + (size_t) b * Gm::HV
                                     : rc + Gm::RING_BETA + (size_t)(b - n_rep) * Gm::HV;
        const float * pa = b < n_rep ? rp + Gm::RING_ALPH + (size_t) b * Gm::HV
                                     : rc + Gm::RING_ALPH + (size_t)(b - n_rep) * Gm::HV;
        L->beta[b] = 1.f / (1.f + expf(-pb[h]));
        const float a0 = pa[h] + dt_bias[h];
        const float sp = a0 > 20.f ? a0 : logf(1.f + expf(a0));            // softplus
        L->dec[b] = expf(sp * ssm_a[h]);
    }
    __syncthreads();
    if (tid < nr) {
        const int b = tid;
        const float l2i = 1.f / sqrtf(128.f);
        L->inv[b][0] = 1.f / sqrtf((L->qr[b][0] + L->qr[b][1]) * (1.f / 128.f) + epsn) * l2i;
        L->inv[b][1] = 1.f / sqrtf((L->qr[b][2] + L->qr[b][3]) * (1.f / 128.f) + epsn) * l2i;
    }
    __syncthreads();
    for (int i = tid; i < nr * QZ_S; i += 512) {
        const int b = i >> 7, j = i & (QZ_S - 1);
        L->q[b][j] = L->q[b][j] * L->inv[b][0] * (1.f / sqrtf(128.f));  // + q scale
        L->k[b][j] = L->k[b][j] * L->inv[b][1];
    }
    __syncthreads();

    // Serial recurrence; the state strip stays in registers.
    const int j = tid & (QZ_S - 1), r = tid >> 7;
    __amdgpu_buffer_rsrc_t rst;
    unsigned st_voff = 0;
    float s[32];
    if constexpr (BUF) {
        rst = __builtin_amdgcn_make_buffer_rsrc((void *) st, (short) 0, 16384 * 4, 0x00027000);
        st_voff = (unsigned) (r * 32 * QZ_S + j) * 4u;
        #pragma unroll
        for (int i = 0; i < 32; i++)
            s[i] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rst, st_voff, i * QZ_S * 4, 0));
    } else {
        #pragma unroll
        for (int i = 0; i < 32; i++) s[i] = st[i * QZ_S];
    }
    for (int b = 0; b < nr; b++) {
        const float dec = L->dec[b], beta_h = L->beta[b];
        if constexpr (BUF) {
            const float * kb = L->k[b] + r * 32;
            const float * qb = L->q[b] + r * 32;
            float p = 0.f;
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const float k0 = kb[i], k1 = kb[i + 1], k2 = kb[i + 2], k3 = kb[i + 3];
                s[i]     *= dec; p += s[i]     * k0;
                s[i + 1] *= dec; p += s[i + 1] * k1;
                s[i + 2] *= dec; p += s[i + 2] * k2;
                s[i + 3] *= dec; p += s[i + 3] * k3;
            }
            L->part[r][j] = p;
            __syncthreads();
            if (tid < QZ_S) {
                const float sk_j = L->part[0][j] + L->part[1][j] + L->part[2][j] + L->part[3][j];
                L->d[j] = (L->v[b][j] - sk_j) * beta_h;
                if (b > n_rep) L->op[b - 1 - n_rep][j] = L->opb[0][j] + L->opb[1][j] + L->opb[2][j] + L->opb[3][j];
            }
            __syncthreads();
            const float dj = L->d[j];
            float p2 = 0.f;
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const float k0 = kb[i], k1 = kb[i + 1], k2 = kb[i + 2], k3 = kb[i + 3];
                const float q0 = qb[i], q1 = qb[i + 1], q2 = qb[i + 2], q3 = qb[i + 3];
                s[i]     += k0 * dj; p2 += s[i]     * q0;
                s[i + 1] += k1 * dj; p2 += s[i + 1] * q1;
                s[i + 2] += k2 * dj; p2 += s[i + 2] * q2;
                s[i + 3] += k3 * dj; p2 += s[i + 3] * q3;
            }
            if (b >= n_rep) L->opb[r][j] = p2;
            if (b == (commit_now ? nr - 1 : n_rep - 1))
                #pragma unroll
                for (int i = 0; i < 32; i++)
                    __builtin_amdgcn_raw_buffer_store_b32(__builtin_bit_cast(int, s[i]), rst, st_voff, i * QZ_S * 4, 0);
        } else {
            #pragma unroll
            for (int i = 0; i < 32; i++) s[i] = s[i] * dec;
            float p = 0.f;
            #pragma unroll
            for (int i = 0; i < 32; i++) p += s[i] * L->k[b][r * 32 + i];
            L->part[r][j] = p;
            __syncthreads();
            if (tid < QZ_S) {
                const float sk_j = L->part[0][j] + L->part[1][j] + L->part[2][j] + L->part[3][j];
                L->d[j] = (L->v[b][j] - sk_j) * beta_h;
                if (b > n_rep) L->op[b - 1 - n_rep][j] = L->opb[0][j] + L->opb[1][j] + L->opb[2][j] + L->opb[3][j];
            }
            __syncthreads();
            float p2 = 0.f;
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                s[i] += L->k[b][r * 32 + i] * L->d[j];
                p2 += s[i] * L->q[b][r * 32 + i];
            }
            if (b >= n_rep) L->opb[r][j] = p2;
            if (b == (commit_now ? nr - 1 : n_rep - 1))
                #pragma unroll
                for (int i = 0; i < 32; i++) st[i * QZ_S] = s[i];
        }
    }
    __syncthreads();
    if (tid < QZ_S) L->op[T - 1][j] = L->opb[0][j] + L->opb[1][j] + L->opb[2][j] + L->opb[3][j];
    __syncthreads();

    // Tails: a wave pair per new row, element e = half * 64 + lane.
    for (int w = wave; w < 2 * T; w += 8) {
        const int t = w >> 1, e = (w & 1) * 64 + lane;
        const float o = L->op[t][e];
        float so;
        {
            #pragma clang fp contract(off)
            so = o * o;
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) so += __shfl_down(so, off, 64);
        if (lane == 0) L->orr[t][w & 1] = so;
    }
    __syncthreads();
    for (int w = wave; w < 2 * T; w += 8) {
        const int t = w >> 1, e = (w & 1) * 64 + lane;
        const float inv2 = 1.f / sqrtf((L->orr[t][0] + L->orr[t][1]) * (1.f / 128.f) + eps);
        const float z_j = y_gate[(size_t) t * Gm::G + h * QZ_S + e];
        const float o = (L->op[t][e] * inv2) * ssm_norm_w[e] * (z_j / (1.f + expf(-z_j)));
        // Head requant: 32-lane units, one element per lane.
        const int u = e >> 5, l = e & 31;
        float ax = fabsf(o);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ax = fmaxf(ax, __shfl_down(ax, off, 32));
        ax = __shfl(ax, 0, 32);                    // per-unit amax to all lanes
        const float dq = ax / 127.f;
        const float id = qz_q8_inv(dq);
        const float d16 = qz_q8_scale(dq);
        int q = qz_q8_code(o, id);
        pl_vals[(size_t) t * Gm::G + (h * 4 + u) * 32 + l] = (unsigned char) q;
        if (l == 0) pl_scal[(size_t) t * (Gm::G / 32) + h * 4 + u] = d16;
    }
    __syncthreads();
}

// The conv window and the recurrent state of a decode round's replay rows, committed
// without a round of their own: the rows the last cycle left in ring slot `par` (the
// lazy commit a following cycle's replay would flush). The commit_tail of a snapshot
// at the end of decode runs these; the state then equals all fed rows.
__global__ void __launch_bounds__(256) qz_cwin_commit(qz_trunk_args A, int il, int par, int n) {
    using Gm = qz_geo<>;
    const qz_trunk_w * W = &A.w[il];
    const float * raw = W->ring + (size_t) par * Gm::RING_PAR + Gm::RING_QKV;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= Gm::CCH) return;
    float * cs = W->conv_state;
    float c0_ = cs[c], c1_ = cs[Gm::CCH + c], c2_ = cs[2 * Gm::CCH + c];
    for (int t = 0; t < n; t++) {
        c0_ = c1_; c1_ = c2_; c2_ = raw[(size_t) t * Gm::CCH + c];
    }
    if (n > 0) {
        cs[c] = c0_;
        cs[Gm::CCH + c] = c1_;
        cs[2 * Gm::CCH + c] = c2_;
    }
}

__global__ void __launch_bounds__(512) qz_dn_commit(qz_trunk_args A, int il, int par, int n) {
    using Gm = qz_geo<>;
    extern __shared__ char lds_raw[];
    const qz_trunk_w * W = &A.w[il];
    if (blockIdx.x >= Gm::HV) return;
    const int h = blockIdx.x;
    const int j = threadIdx.x & (QZ_S - 1), r = threadIdx.x >> 7;
    const float * rp = W->ring + (size_t) par * Gm::RING_PAR;          // the rows to commit
    const float * rc = W->ring + (size_t)(par ^ 1) * Gm::RING_PAR;    // the scratch side
    // one new row over the scratch slot's stale row 0: the state stores after the
    // replay rows, and the row's outputs land in the cycle's scratch only
    qz_dn_rows<1>(W->dn_state + ((size_t) h << 14) + (size_t) r * 32 * QZ_S + j, n,
                  rp, rc, A.y_gate, W->dt_bias, W->ssm_a, W->ssm_norm_w,
                  A.pl_vals, A.pl_scal, h, A.eps, (qz_dn_rows_lds<1> *) lds_raw, threadIdx.x);
}

// T=1 immediate-commit DeltaNet recurrence across 2*HV blocks (48 CUs on TP2, 24 on TP4):
//   - Waves 0..3 fetch 64 columns x 128 rows of dn_state (nontemporal) WHILE waves 4,5,6
//     prepare q, k, v, beta, dec in parallel with 1 __syncthreads() total.
//   - Waves 0..3 run the exact 4-band x 32-row recurrence (100% bit-exact FP order).
//   - Waves 0..3 store dn_state (nontemporal) WHILE wave 4 runs o, partner orr handshake,
//     y_gate silu, and int8 requant into pl_vals / pl_scal.
__device__ __forceinline__ void qz_dn_row1_48b_overlap(
        float * st_all, const float * rc, const float * y_gate,
        const float * dt_bias, const float * ssm_a, const float * ssm_norm_w,
        unsigned char * pl_vals, float * pl_scal,
        float * orr_buf, unsigned int * orr_flg, unsigned int gen,
        int h, int half, float eps, qz_dn_rows_lds<1> * L, int tid) {
    using Gm = qz_geo<>;
    const int kh = h % Gm::HK;
    const int wave = tid >> 6, lane = tid & 63;
    const float epsn = eps * (1.f / 128.f);
    float * st = st_all + ((size_t) h << 14) + (size_t) wave * 32 * QZ_S + half * 64 + lane;
    float s[32];
    if (wave < 4) {
        #pragma unroll
        for (int i = 0; i < 32; i++) s[i] = __builtin_nontemporal_load(st + i * QZ_S);
    } else if (wave == 4) {
        const float * src = rc + Gm::RING_CONV + kh * QZ_S;
        const float x0 = src[lane], x1 = src[64 + lane];
        float sq0, sq1;
        {
            #pragma clang fp contract(off)
            sq0 = x0 * x0; sq1 = x1 * x1;
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            sq0 += __shfl_down(sq0, off, 64);
            sq1 += __shfl_down(sq1, off, 64);
        }
        const float qr0 = __shfl(sq0, 0, 64), qr1 = __shfl(sq1, 0, 64);
        const float l2i = 1.f / sqrtf(128.f);
        const float inv0 = 1.f / sqrtf((qr0 + qr1) * (1.f / 128.f) + epsn) * l2i;
        L->q[0][lane]      = x0 * inv0 * l2i;
        L->q[0][64 + lane] = x1 * inv0 * l2i;
    } else if (wave == 5) {
        const float * src = rc + Gm::RING_CONV + QZ_S * Gm::HK + kh * QZ_S;
        const float x0 = src[lane], x1 = src[64 + lane];
        float sq0, sq1;
        {
            #pragma clang fp contract(off)
            sq0 = x0 * x0; sq1 = x1 * x1;
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            sq0 += __shfl_down(sq0, off, 64);
            sq1 += __shfl_down(sq1, off, 64);
        }
        const float qr2 = __shfl(sq0, 0, 64), qr3 = __shfl(sq1, 0, 64);
        const float l2i = 1.f / sqrtf(128.f);
        const float inv1 = 1.f / sqrtf((qr2 + qr3) * (1.f / 128.f) + epsn) * l2i;
        L->k[0][lane]      = x0 * inv1;
        L->k[0][64 + lane] = x1 * inv1;
    } else if (wave == 6) {
        L->v[0][lane] = rc[Gm::RING_CONV + 2 * QZ_S * Gm::HK + h * QZ_S + half * 64 + lane];
        if (lane == 0) {
            L->beta[0] = 1.f / (1.f + expf(-rc[Gm::RING_BETA + h]));
            const float a0 = rc[Gm::RING_ALPH + h] + dt_bias[h];
            const float sp = a0 > 20.f ? a0 : logf(1.f + expf(a0));
            L->dec[0] = expf(sp * ssm_a[h]);
        }
    }
    __syncthreads();
    if (wave < 4) {
        const float dec = L->dec[0];
        #pragma unroll
        for (int i = 0; i < 32; i++) s[i] = s[i] * dec;
        float p = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; i++) p += s[i] * L->k[0][wave * 32 + i];
        L->part[wave][lane] = p;
    }
    __syncthreads();
    if (tid < 64) {
        const float sk_j = L->part[0][lane] + L->part[1][lane] + L->part[2][lane] + L->part[3][lane];
        L->d[lane] = (L->v[0][lane] - sk_j) * L->beta[0];
    }
    __syncthreads();
    if (wave < 4) {
        const float dj = L->d[lane];
        float p2 = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            s[i] += L->k[0][wave * 32 + i] * dj;
            p2 += s[i] * L->q[0][wave * 32 + i];
        }
        L->opb[wave][lane] = p2;
    }
    __syncthreads();
    if (wave < 4) {
        #pragma unroll
        for (int i = 0; i < 32; i++) __builtin_nontemporal_store(s[i], st + i * QZ_S);
    } else if (wave == 4) {
        const float o = L->opb[0][lane] + L->opb[1][lane] + L->opb[2][lane] + L->opb[3][lane];
        float so;
        {
            #pragma clang fp contract(off)
            so = o * o;
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) so += __shfl_down(so, off, 64);
        if (lane == 0) {
            orr_buf[h * 2 + half] = so;
            __hip_atomic_store(orr_flg + h * 2 + half, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            while (__hip_atomic_load(orr_flg + h * 2 + (half ^ 1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < gen) {}
            const float o0 = half == 0 ? so : orr_buf[h * 2 + 0];
            const float o1 = half == 1 ? so : orr_buf[h * 2 + 1];
            L->orr[0][0] = 1.f / sqrtf((o0 + o1) * (1.f / 128.f) + eps);
        }
        const float inv2 = __shfl(L->orr[0][0], 0, 64);
        const int e = half * 64 + lane;
        const float z_j = y_gate[h * QZ_S + e];
        const float oo = (o * inv2) * ssm_norm_w[e] * (z_j / (1.f + expf(-z_j)));
        const int u = e >> 5, l = e & 31;
        float ax = fabsf(oo);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_down(ax, off, 32));
        ax = __shfl(ax, 0, 32);
        const float dq = ax / 127.f, id = qz_q8_inv(dq), d16 = qz_q8_scale(dq);
        pl_vals[(h * 4 + u) * 32 + l] = (unsigned char) qz_q8_code(oo, id);
        if (l == 0) pl_scal[h * 4 + u] = d16;
    }
    __syncthreads();
}

// Multi-row (T=2,3,4) DeltaNet recurrence across 2*HV blocks (48 CUs on TP2, 24 on TP4):
//   - Waves 0..3 fetch 64 columns x 128 rows of dn_state (nontemporal) WHILE waves 4..7
//     prepare ONLY q[0..T-1] (skipping q on all n_rep replay rows!) and k/v/beta/dec[0..nr-1].
//   - Loop 1 (replay b = 0..n_rep-1): no q reads, no p2 FMAs, float4 LDS reads for k.
//   - Async nontemporal st commit between Loop 1 and Loop 2.
//   - Loop 2 (new t = 0..T-1): float4 LDS reads for k and q, exact 4-band FP order.
//   - Parallel T-row tail across waves 0..T-1 + single partner handshake via orr_buf/orr_flg.
template <int T, int CAP = QZ_TMAX, int TR = QZ_TMAX> __device__ __forceinline__ void qz_dn_rows_48b_split(
        float * st_all, int n_rep, const float * rp, const float * rc, const float * y_gate,
        const float * dt_bias, const float * ssm_a, const float * ssm_norm_w,
        unsigned char * pl_vals, float * pl_scal,
        float * orr_buf, unsigned int * orr_flg, unsigned int gen,
        int h, int half, float eps, qz_dn_rows_lds<T, CAP> * L, int tid) {
    using Gm = qz_geo<TR>;
    const int kh = h % Gm::HK;
    const int nr = n_rep + T;
    const int wave = tid >> 6, lane = tid & 63;
    const float epsn = eps * (1.f / 128.f);
    float * st = st_all + ((size_t) h << 14) + (size_t) wave * 32 * QZ_S + half * 64 + lane;
    float s[32];
    if (wave < 4) {
        #pragma unroll
        for (int i = 0; i < 32; i++) s[i] = __builtin_nontemporal_load(st + i * QZ_S);
    } else if (wave == 4) {
        const float l2i = 1.f / sqrtf(128.f);
        for (int t = 0; t < T; t++) {
            const float * src = rc + Gm::RING_CONV + (size_t) t * Gm::CCH + kh * QZ_S;
            const float x0 = src[lane], x1 = src[64 + lane];
            float sq0, sq1;
            {
                #pragma clang fp contract(off)
                sq0 = x0 * x0; sq1 = x1 * x1;
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                sq0 += __shfl_down(sq0, off, 64);
                sq1 += __shfl_down(sq1, off, 64);
            }
            const float inv0 = 1.f / sqrtf((__shfl(sq0, 0, 64) + __shfl(sq1, 0, 64)) * (1.f / 128.f) + epsn) * l2i;
            L->q[t][lane]      = x0 * inv0 * l2i;
            L->q[t][64 + lane] = x1 * inv0 * l2i;
        }
    } else if (wave == 5 || wave == 6) {
        const float l2i = 1.f / sqrtf(128.f);
        for (int b = wave - 5; b < nr; b += 2) {
            const float * src = (b < n_rep ? rp + Gm::RING_CONV + (size_t) b * Gm::CCH
                                           : rc + Gm::RING_CONV + (size_t)(b - n_rep) * Gm::CCH) + QZ_S * Gm::HK + kh * QZ_S;
            const float x0 = src[lane], x1 = src[64 + lane];
            float sq0, sq1;
            {
                #pragma clang fp contract(off)
                sq0 = x0 * x0; sq1 = x1 * x1;
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                sq0 += __shfl_down(sq0, off, 64);
                sq1 += __shfl_down(sq1, off, 64);
            }
            const float inv1 = 1.f / sqrtf((__shfl(sq0, 0, 64) + __shfl(sq1, 0, 64)) * (1.f / 128.f) + epsn) * l2i;
            L->k[b][lane]      = x0 * inv1;
            L->k[b][64 + lane] = x1 * inv1;
        }
    } else {
        for (int b = 0; b < nr; b++) {
            const float * src = b < n_rep ? rp + Gm::RING_CONV + (size_t) b * Gm::CCH
                                          : rc + Gm::RING_CONV + (size_t)(b - n_rep) * Gm::CCH;
            L->v[b][lane] = src[2 * QZ_S * Gm::HK + h * QZ_S + half * 64 + lane];
        }
        if (lane < nr) {
            const int b = lane;
            const float * pb = b < n_rep ? rp + Gm::RING_BETA + (size_t) b * Gm::HV
                                         : rc + Gm::RING_BETA + (size_t)(b - n_rep) * Gm::HV;
            const float * pa = b < n_rep ? rp + Gm::RING_ALPH + (size_t) b * Gm::HV
                                         : rc + Gm::RING_ALPH + (size_t)(b - n_rep) * Gm::HV;
            L->beta[b] = 1.f / (1.f + expf(-pb[h]));
            const float a0 = pa[h] + dt_bias[h];
            const float sp = a0 > 20.f ? a0 : logf(1.f + expf(a0));
            L->dec[b] = expf(sp * ssm_a[h]);
        }
    }
    __syncthreads();

    // Loop 1: replay rows b = 0..n_rep-1 (no q reads, no p2 FMAs).
    for (int b = 0; b < n_rep; b++) {
        if (wave < 4) {
            const float dec = L->dec[b];
            float p = 0.f;
            const float4 * kv4 = (const float4 *)(&L->k[b][wave * 32]);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 kv = kv4[i];
                s[i * 4 + 0] = s[i * 4 + 0] * dec; p += s[i * 4 + 0] * kv.x;
                s[i * 4 + 1] = s[i * 4 + 1] * dec; p += s[i * 4 + 1] * kv.y;
                s[i * 4 + 2] = s[i * 4 + 2] * dec; p += s[i * 4 + 2] * kv.z;
                s[i * 4 + 3] = s[i * 4 + 3] * dec; p += s[i * 4 + 3] * kv.w;
            }
            L->part[wave][lane] = p;
        }
        __syncthreads();
        if (tid < 64) {
            const float sk_j = L->part[0][lane] + L->part[1][lane] + L->part[2][lane] + L->part[3][lane];
            L->d[lane] = (L->v[b][lane] - sk_j) * L->beta[b];
        }
        __syncthreads();
        if (wave < 4) {
            const float dj = L->d[lane];
            const float4 * kv4 = (const float4 *)(&L->k[b][wave * 32]);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 kv = kv4[i];
                s[i * 4 + 0] += kv.x * dj;
                s[i * 4 + 1] += kv.y * dj;
                s[i * 4 + 2] += kv.z * dj;
                s[i * 4 + 3] += kv.w * dj;
            }
        }
    }
    if (n_rep > 0 && wave < 4) {
        #pragma unroll
        for (int i = 0; i < 32; i++) __builtin_nontemporal_store(s[i], st + i * QZ_S);
    }

    // Loop 2: T new rows (t = 0..T-1, b = n_rep + t).
    #pragma unroll
    for (int t = 0; t < T; t++) {
        const int b = n_rep + t;
        if (wave < 4) {
            const float dec = L->dec[b];
            float p = 0.f;
            const float4 * kv4 = (const float4 *)(&L->k[b][wave * 32]);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 kv = kv4[i];
                s[i * 4 + 0] = s[i * 4 + 0] * dec; p += s[i * 4 + 0] * kv.x;
                s[i * 4 + 1] = s[i * 4 + 1] * dec; p += s[i * 4 + 1] * kv.y;
                s[i * 4 + 2] = s[i * 4 + 2] * dec; p += s[i * 4 + 2] * kv.z;
                s[i * 4 + 3] = s[i * 4 + 3] * dec; p += s[i * 4 + 3] * kv.w;
            }
            L->part[wave][lane] = p;
        }
        __syncthreads();
        if (tid < 64) {
            const float sk_j = L->part[0][lane] + L->part[1][lane] + L->part[2][lane] + L->part[3][lane];
            L->d[lane] = (L->v[b][lane] - sk_j) * L->beta[b];
            if (t > 0) L->op[t - 1][lane] = L->opb[0][lane] + L->opb[1][lane] + L->opb[2][lane] + L->opb[3][lane];
        }
        __syncthreads();
        if (wave < 4) {
            const float dj = L->d[lane];
            float p2 = 0.f;
            const float4 * kv4 = (const float4 *)(&L->k[b][wave * 32]);
            const float4 * qv4 = (const float4 *)(&L->q[t][wave * 32]);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const float4 kv = kv4[i], qv = qv4[i];
                s[i * 4 + 0] += kv.x * dj; p2 += s[i * 4 + 0] * qv.x;
                s[i * 4 + 1] += kv.y * dj; p2 += s[i * 4 + 1] * qv.y;
                s[i * 4 + 2] += kv.z * dj; p2 += s[i * 4 + 2] * qv.z;
                s[i * 4 + 3] += kv.w * dj; p2 += s[i * 4 + 3] * qv.w;
            }
            L->opb[wave][lane] = p2;
        }
    }
    __syncthreads();
    if (tid < 64) L->op[T - 1][lane] = L->opb[0][lane] + L->opb[1][lane] + L->opb[2][lane] + L->opb[3][lane];
    __syncthreads();
    if (wave < T) {
        const int t = wave;
        const float o = L->op[t][lane];
        float so;
        {
            #pragma clang fp contract(off)
            so = o * o;
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) so += __shfl_down(so, off, 64);
        if (lane == 0) orr_buf[(h * 2 + half) * T + t] = so;
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(orr_flg + h * 2 + half, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(orr_flg + h * 2 + (half ^ 1), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < gen) {}
    }
    __syncthreads();
    if (wave < T) {
        const int t = wave;
        const float o0 = orr_buf[(h * 2 + 0) * T + t];
        const float o1 = orr_buf[(h * 2 + 1) * T + t];
        const float inv2 = 1.f / sqrtf((o0 + o1) * (1.f / 128.f) + eps);
        const int e = half * 64 + lane;
        const float z_j = y_gate[(size_t) t * Gm::G + h * QZ_S + e];
        const float oo = (L->op[t][lane] * inv2) * ssm_norm_w[e] * (z_j / (1.f + expf(-z_j)));
        const int u = e >> 5, l = e & 31;
        float ax = fabsf(oo);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_down(ax, off, 32));
        ax = __shfl(ax, 0, 32);
        const float dq = ax / 127.f, id = qz_q8_inv(dq), d16 = qz_q8_scale(dq);
        pl_vals[(size_t) t * Gm::G + (h * 4 + u) * 32 + l] = (unsigned char) qz_q8_code(oo, id);
        if (l == 0) pl_scal[(size_t) t * (Gm::G / 32) + h * 4 + u] = d16;
    }
    __syncthreads();
}

#include "kernels/gemv.h"
#include "kernels/xchg.h"

// TP2 exchange staging: slabs per block (grid >= 40) x rows x 32 floats
#define QZ_XSLAB 4
#define QZ_XSTAGE_BYTES (QZ_XSLAB * QZ_TMAX * 32 * 4)

// T=1 qkv GEMV + decoupled parallel conv1d + silu: streams all qkv rows cleanly into LDS
// stage[ns][8] without conv_state stalls inside the GEMV loop, then runs conv1d + silu
// across all ns*8 channels in parallel (1 thread per channel).
template <int K_C, int AUX = 3> __device__ __forceinline__ void qz_gemv_qkv_conv_t1_c16(
        const unsigned char * a_vals, const float * a_scal,
        const char * w_vals, const __half * w_scal, int N, float * y_qkv,
        float * conv_state, const float * conv1d, float * conv_out,
        const float * prev_qkv, int n_rep, float * stage, bool commit_now = false) {
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
    const char * wv = qz_sptr(w_vals);
    const __half * ws = qz_sptr(w_scal);
    int ns = 0;
    for (int g = blockIdx.x; g * 8 < N; g += gridDim.x, ns++) {
        const int c = g * 8 + wave;
        const float cur = qz_gemv_coal16_t1<K_C, AUX>(a_vals, a_scal, wv, ws, N, c, lane);
        if (lane == 0 && c < N) stage[ns * 8 + wave] = cur;
    }
    __syncthreads();
    for (int i = tid; i < ns * 8; i += blockDim.x) {
        const int k = i >> 3, wv = i & 7;
        const int c = (blockIdx.x + k * gridDim.x) * 8 + wv;
        if (c < N) {
            const float cur = stage[i];
            const float * w = conv1d + c * 4;
            float c0_ = conv_state[c], c1_ = conv_state[N + c], c2_ = conv_state[2 * N + c];
            for (int t = 0; t < n_rep; t++) {
                c0_ = c1_; c1_ = c2_; c2_ = prev_qkv[(size_t) t * N + c];
            }
            const float o = c0_ * w[0] + c1_ * w[1] + c2_ * w[2] + cur * w[3];
            conv_out[c] = o / (1.f + expf(-o));
            if (commit_now) {
                conv_state[c] = c1_;
                conv_state[N + c] = c2_;
                conv_state[2 * N + c] = cur;
            } else {
                if (n_rep > 0) {
                    conv_state[c] = c0_;
                    conv_state[N + c] = c1_;
                    conv_state[2 * N + c] = c2_;
                }
                y_qkv[c] = cur;
            }
        }
    }
    __syncthreads();
}

// Multi-row (T=2,3,4) qkv GEMV (coal16 8-row slabs) + decoupled parallel conv1d + silu.
// Stages T * ns * 8 floats in LDS without conv_state stalls inside the GEMV loop, then
// runs conv1d + silu in parallel across all ns*8 channels (exact baseline FP order).
template <int T, int K_C, int AUX = 3> __device__ __forceinline__ void qz_gemv_qkv_conv_t_c16(
        const unsigned char * a_vals, const float * a_scal,
        const char * w_vals, const __half * w_scal, int N, float * y_qkv,
        float * conv_state, const float * conv1d, float * conv_out,
        const float * prev_qkv, int n_rep, float * stage) {
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
    const char * wv = qz_sptr(w_vals);
    const __half * ws = qz_sptr(w_scal);
    const int nslab = (N + 7) >> 3;
    const int ns_blk = nslab / (int) gridDim.x + ((int) blockIdx.x < (nslab % (int) gridDim.x) ? 1 : 0);
    const int r_str = ns_blk * 8;
    int ns = 0;
    for (int g = blockIdx.x; g * 8 < N; g += gridDim.x, ns++) {
        const int c = g * 8 + wave;
        float acc[T];
        qz_gemv_coal16_t<T, K_C, AUX>(a_vals, a_scal, wv, ws, N, c, lane, acc);
        if (lane == 0 && c < N)
            #pragma unroll
            for (int t = 0; t < T; t++) stage[(size_t) t * r_str + ns * 8 + wave] = acc[t];
    }
    __syncthreads();
    for (int i = tid; i < ns * 8; i += blockDim.x) {
        const int k = i >> 3, wv_i = i & 7;
        const int c = (blockIdx.x + k * gridDim.x) * 8 + wv_i;
        if (c < N) {
            const float * w = conv1d + c * 4;
            float c0_ = conv_state[c], c1_ = conv_state[N + c], c2_ = conv_state[2 * N + c];
            for (int t = 0; t < n_rep; t++) {
                c0_ = c1_; c1_ = c2_; c2_ = prev_qkv[(size_t) t * N + c];
            }
            if (n_rep > 0) {
                conv_state[c] = c0_;
                conv_state[N + c] = c1_;
                conv_state[2 * N + c] = c2_;
            }
            #pragma unroll
            for (int t = 0; t < T; t++) {
                const float cur = stage[(size_t) t * r_str + i];
                y_qkv[(size_t) t * N + c] = cur;
                const float o = c0_ * w[0] + c1_ * w[1] + c2_ * w[2] + cur * w[3];
                conv_out[(size_t) t * N + c] = o / (1.f + expf(-o));
                c0_ = c1_; c1_ = c2_; c2_ = cur;
            }
        }
    }
    __syncthreads();
}

// T-row qkv GEMV with conv1d and silu. The window commits the previous cycle's n_rep
// rows, then the T new rows run without committing.
template <int T> __device__ __forceinline__ void qz_gemv_qkv_conv_t(
        const unsigned char * a_vals, const float * a_scal, int K,
        const char * w_vals, const __half * w_scal, int N, float * y_qkv,
        float * conv_state, const float * conv1d, float * conv_out,
        const float * prev_qkv, int n_rep) {
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int S = 4;
    for (int g = blockIdx.x; g * (8 * S) < N; g += gridDim.x) {
        const int r0 = g * (8 * S) + wave * S;
        float acc[T][S];
        qz_gemv_rows_t<T, S>(a_vals, a_scal, K, w_vals, w_scal, N, r0, lane, acc);
        float cur[T];
        #pragma unroll
        for (int t = 0; t < T; t++) {
            cur[t] = 0.f;
            #pragma unroll
            for (int s = 0; s < S; s++) {
                const float v = __shfl(acc[t][s], 0, 64);
                if (lane == s) cur[t] = v;
            }
        }
        const int c = r0 + lane;
        if (lane < S && c < N) {
            const float * w = conv1d + c * 4;
            float c0_ = conv_state[c], c1_ = conv_state[N + c], c2_ = conv_state[2 * N + c];
            // Replay: the previous cycle's accepted raw rows enter the committed window.
            for (int t = 0; t < n_rep; t++) {
                c0_ = c1_; c1_ = c2_; c2_ = prev_qkv[(size_t) t * N + c];
            }
            if (n_rep > 0) {
                conv_state[c] = c0_;
                conv_state[N + c] = c1_;
                conv_state[2 * N + c] = c2_;
            }
            // New rows: the window advances in registers only, the commit is lazy.
            #pragma unroll
            for (int t = 0; t < T; t++) {
                y_qkv[(size_t) t * N + c] = cur[t];
                const float o = c0_ * w[0] + c1_ * w[1] + c2_ * w[2] + cur[t] * w[3];
                conv_out[(size_t) t * N + c] = o / (1.f + expf(-o));
                c0_ = c1_; c1_ = c2_; c2_ = cur[t];
            }
        }
    }
}

// T-row fused ffn gate/up, silu*up and requant. slot is [T][64] floats in LDS, and
// wave t requantizes row t.
template <int T> __device__ __forceinline__ void qz_gemv_ffn_fused_t(
        const unsigned char * a_vals, const float * a_scal, int K,
        const char * gv, const __half * gs,
        const char * uv, const __half * us, int N,
        unsigned char * ffn_q, float * ffn_sc, float * slot) {
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int S = 4;
    for (int g = blockIdx.x; g * (8 * S) < N; g += gridDim.x) {
        const int r0 = g * (8 * S) + wave * S;
        for (int m = 0; m < 2; m++) {
            const char * w_vals = m ? uv : gv;
            const __half * w_scal = m ? us : gs;
            float acc[T][S];
            qz_gemv_rows_t<T, S>(a_vals, a_scal, K, w_vals, w_scal, N, r0, lane, acc);
            if (lane == 0)
                #pragma unroll
                for (int t = 0; t < T; t++)
                    #pragma unroll
                    for (int s = 0; s < S; s++)
                        slot[t * 64 + m * 32 + wave * S + s] = acc[t][s];
        }
        __syncthreads();
        if (wave < T) {
            const float * sl = slot + wave * 64;
            float xu = 0.f, ax = 0.f;
            if (lane < 32) {
                const float gg = sl[lane];
                xu = (gg / (1.f + expf(-gg))) * sl[32 + lane];
                ax = fabsf(xu);
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_xor(ax, off, 64));
            const float d = ax / 127.f;
            const float id = qz_q8_inv(d);
            if (lane < 32) {
                int q = qz_q8_code(xu, id);
                ffn_q[(size_t) wave * N + g * 32 + lane] = (unsigned char) q;
            }
            if (lane == 0) ffn_sc[(size_t) wave * (N / 32) + g] = qz_q8_scale(d);
        }
        __syncthreads();
    }
}

// Residual row for a norm. Fills xn = a + b (b may be null) and st if given, returns ss.
__device__ __forceinline__ float qz_res_row(const float * a, const float * b,
                                            float * xn, float * st, int tid) {
    float xr[QZ_D / 512];
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) {
        const int i = tid + 512 * k;
        xr[k] = b ? a[i] + b[i] : a[i];
    }
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) {
        const int i = tid + 512 * k;
        xn[i] = xr[k];
        ss = fmaf(xr[k], xr[k], ss);
        if (st) st[i] = xr[k];
    }
    return ss;
}

// RMS norm and requant of the row in xn. ss is this thread's partial over i = tid +
// 512k, summed in the same order as the T=1 phases; nwr holds the norm weights.
__device__ __forceinline__ void qz_norm_requant_row(
        float * xn, const float (&nwr)[QZ_D / 512], float ss, float eps,
        unsigned char * qv, float * qs, float * red, int tid) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) ss += __shfl_down(ss, off, 64);
    const int wave = tid >> 6, lane = tid & 63;
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float ms = 0.f;
        for (int w = 0; w < 8; w++) ms += red[w];
        red[8] = 1.f / sqrtf(ms / QZ_D + eps);
    }
    __syncthreads();
    // Scale and requant in one pass, one unit per half-wave; xn keeps the scaled row.
    const float rs = red[8];
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) {
        const int i = tid + 512 * k;
        const float x = xn[i] * rs * nwr[k];
        xn[i] = x;
        const float amax = qz_amax32(fabsf(x));
        const float d = amax / 127.f;
        const float id = qz_q8_inv(d);
        int q = qz_q8_code(x, id);
        qv[i] = (unsigned char) q;
        if ((tid & 31) == 0) qs[i >> 5] = qz_q8_scale(d);
    }
    __syncthreads();
}

#include "qwen35_rowops.h"

// Head row of q or k: f16 staging in aq, per-head RMS norm, rope at position pos over
// the dim pairs (j, j+32) with j < 32. The roped row stays in aq.
__device__ __forceinline__ void qz_head_norm_rope(
        const float * src, const float * nw, int pos, float eps, __half * aq, float * red, int tid) {
    if (tid < QZ_HD) aq[tid] = __float2half(src[tid]);
    __syncthreads();
    float v = 0.f;
    if (tid < QZ_HD) { const float x = __half2float(aq[tid]); v = x * x; }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down(v, off, 64);
    const int wave = tid >> 6, lane = tid & 63;
    if (lane == 0) red[wave] = v;
    __syncthreads();
    if (tid == 0) {
        float sq = 0.f;
        for (int w = 0; w < 8; w++) sq += red[w];
        red[8] = 1.f / sqrtf(sq / QZ_HD + eps);
    }
    __syncthreads();
    if (tid < QZ_HD) aq[tid] = __float2half(__half2float(aq[tid]) * red[8] * nw[tid]);
    __syncthreads();
    if (tid < 32) {
        const float ang = (float) pos * powf(1e7f, -(float) tid / 32.f);
        const float cs = cosf(ang), sn = sinf(ang);
        const float x0 = __half2float(aq[tid]), x1 = __half2float(aq[tid + 32]);
        aq[tid]      = __float2half(x0 * cs - x1 * sn);
        aq[tid + 32] = __float2half(x0 * sn + x1 * cs);
    }
    __syncthreads();
}

// Cycle LDS layout. Region 0 holds the T plane rows and the f32 norm row, overlaid by
// the K/V tiles and the DN scratch. Then red, aq, scores, sml, part and fslot [T][64].
template <int T> __host__ __device__ constexpr size_t qz_cycle_r0() {
    const size_t planes = (size_t) T * (QZ_D + (QZ_D / 32) * 4) + (size_t) QZ_D * 4;
    const size_t tiles = (size_t) 2 * 32 * QZ_HD * 2;
    const size_t r = planes > tiles ? planes : tiles;
    const size_t dn = sizeof(qz_dn_lds) > sizeof(qz_dn_rows_lds<T>) ? sizeof(qz_dn_lds) : sizeof(qz_dn_rows_lds<T>);
    return ((r > dn ? r : dn) + 15) & ~(size_t) 15;
}

template <int T> constexpr bool qz_cycle_fslot_aligned() {
    return (qz_cycle_r0<T>() + 12 * 4 + (size_t) QZ_HD * 2 + 36 * 4 + (size_t) 8 * QZ_HD * 4) % 16 == 0 &&
           ((size_t) T * 64 * 4) % 16 == 0;
}
static_assert(qz_cycle_fslot_aligned<1>() && qz_cycle_fslot_aligned<2>() &&
              qz_cycle_fslot_aligned<3>() && qz_cycle_fslot_aligned<4>(), "cycle LDS: fslot not 16 B aligned");
// The exchange GEMVs stage their activation slice in region 0.
template <int T> constexpr bool qz_cycle_r0_holds_xrow() {
    return qz_cycle_r0<T>() >= (size_t) T * (QZ_FF / QZ_NC) * (1 + 4 / 32.0) &&
           qz_cycle_r0<T>() >= (size_t) T * (QZ_G / QZ_NC) * (1 + 4 / 32.0);
}
static_assert(qz_cycle_r0_holds_xrow<1>() && qz_cycle_r0_holds_xrow<2>() &&
              qz_cycle_r0_holds_xrow<3>() && qz_cycle_r0_holds_xrow<4>(), "cycle LDS: region 0 < xrow slice");
template <int T> __host__ __device__ constexpr size_t qz_cycle_smem() {
    // Adds the fl9c reduce state (rw2, 64 floats). The TP2 push stage starts at the
    // same place and runs QZ_XSTAGE_BYTES past the end; the launch adds that much.
    return qz_cycle_r0<T>() + 12 * 4 + (size_t) QZ_HD * 2 + 36 * 4 + (size_t) 8 * QZ_HD * 4 + (size_t) T * 64 * 4 + 64 * 4;
}

// ---- sampled MTP drafts: the head row's top-K, merged across cards ----
// The tables below all live in the TP push stage (rw2), dead while the head runs:
// [8][QZ_MTP_TOPK] per-wave running top-K, then the block's / the card's top-K, the
// cross-card merged top-K and its softmax weights.
static_assert((8 + 2) * QZ_MTP_TOPK * 8 + QZ_MTP_TOPK * 4 <= QZ_XSTAGE_BYTES,
              "MTP top-K tables exceed the push stage");
// the total order of (logit, id) candidates: the larger value wins, ties to the lower
// id, so every card merges to the same list in any order
__device__ __forceinline__ bool qz_tk_better(float av, int ai, float bv, int bi) {
    return av > bv || (av == bv && ai < bi);
}
// insert (v, id) into the sorted list s[K], dropping what falls out
__device__ __forceinline__ void qz_tk_insert(float2 * s, int K, float v, int id) {
    if (!qz_tk_better(v, id, s[K - 1].x, __float_as_int(s[K - 1].y))) return;
    int j = K - 1;
    while (j > 0 && qz_tk_better(v, id, s[j - 1].x, __float_as_int(s[j - 1].y))) {
        s[j] = s[j - 1];
        j--;
    }
    s[j] = make_float2(v, __int_as_float(id));
}
// fold the peer's K pairs (src, 2 K floats) into the sorted list s[K]
__device__ __forceinline__ void qz_tk_fold(float2 * s, int K, const float * src) {
    for (int j = 0; j < K; j++) {
        const float v = __builtin_nontemporal_load(src + 2 * j);
        const int id = __float_as_int(__builtin_nontemporal_load(src + 2 * j + 1));
        qz_tk_insert(s, K, v, id);
    }
}
// the block's top-K of the candidates each thread holds NV of (sentinels for the rest),
// retired in order into out[k], so out is sorted. part: the 8 wave bests, their ids at
// part + 8, the retired winner at part[16] / part[17]. Every thread joins.
template <int K, int NV>
__device__ __forceinline__ void qz_tk_pick(float (&vv)[NV], int (&ii)[NV], float2 * out, float * part, int tid) {
    const int wave = tid >> 6, lane = tid & 63;
    int * pi = (int *) (part + 8);
    for (int k = 0; k < K; k++) {
        float bv = -3e30f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < NV; j++) if (qz_tk_better(vv[j], ii[j], bv, bi)) { bv = vv[j]; bi = ii[j]; }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const int oi = __shfl_xor(bi, off, 64);
            if (qz_tk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { part[wave] = bv; pi[wave] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mv = part[0];
            int mi = pi[0];
            for (int w = 1; w < 8; w++) if (qz_tk_better(part[w], pi[w], mv, mi)) { mv = part[w]; mi = pi[w]; }
            out[k] = make_float2(mv, __int_as_float(mi));
            part[16] = mv;
            part[17] = __int_as_float(mi);
        }
        __syncthreads();
        const float wv = part[16];
        const int wi = __float_as_int(part[17]);
        #pragma unroll
        for (int j = 0; j < NV; j++) if (vv[j] == wv && ii[j] == wi) { vv[j] = -3e30f; ii[j] = 0x7fffffff; }
        __syncthreads();
    }
}

// the sampled draft head: per-wave top-K over the GEMV rows, the block and card
// top-K, the cross-card merge, then the softmax draw and the q table for the host
template <int T>
__device__ __forceinline__ void qz_mtp_head_sampled(
        qz_barrier_state * bst, int & kb, qz_trunk_args & A, unsigned int & xs,
        const unsigned char * av_am, const float * as_am, int am_step, int * am_out,
        float * rw2, float * part, int tid) {
    const int hn = A.hrows;
    const int wave = tid >> 6, lane = tid & 63;
    constexpr int KT = QZ_MTP_TOPK;
    float2 * tkw = (float2 *) rw2;         // [8][KT]: one sorted list per wave
    float2 * tkblk = tkw + 8 * KT;         // the block's, then the card's top-K
    float2 * tkfin = tkblk + KT;           // the cross-card merged top-K
    float * tkq = (float *)(tkfin + KT);   // its softmax weights
    const char * hdv = qz_sptr(A.hd_vals);
    const __half * hds = qz_sptr(A.hd_scal);
    if (lane == 0)
        for (int j = 0; j < KT; j++) tkw[wave * KT + j] = make_float2(-3e30f, __int_as_float(0x7fffffff));
    for (int g = blockIdx.x; g * 8 < hn; g += gridDim.x) {
        const int r = g * 8 + wave;
        const float v = qz_gemv_coal16_t1<QZ_D, 3>(av_am, as_am, hdv, hds, hn, r, lane);
        if (lane == 0 && r < hn) qz_tk_insert(tkw + wave * KT, KT, v, r + A.tp_card * hn);
    }
    __syncthreads();
    {
        float vv[1];
        int ii[1];
        vv[0] = -3e30f; ii[0] = 0x7fffffff;
        if (tid < 8 * KT) { vv[0] = tkw[tid].x; ii[0] = __float_as_int(tkw[tid].y); }
        qz_tk_pick<KT, 1>(vv, ii, tkblk, part, tid);
    }
    float2 * ys = (float2 *) A.y_part + (size_t) blockIdx.x * KT;
    if (tid < KT) ys[tid] = tkblk[tid];
    qz_grid_barrier(bst, ++kb);
    const unsigned int tok = ++xs;
    if (blockIdx.x == 0) {
        {   // the card's top-K over the blocks' lists (the grid is at most 60)
            float vv[2];
            int ii[2];
            const int nc = (int) gridDim.x * KT;
            for (int j = 0; j < 2; j++) {
                const int idx = tid + j * 512;
                if (idx < nc) {
                    const float2 e = ((const float2 *) A.y_part)[idx];
                    vv[j] = e.x; ii[j] = __float_as_int(e.y);
                } else { vv[j] = -3e30f; ii[j] = 0x7fffffff; }
            }
            qz_tk_pick<KT, 2>(vv, ii, tkblk, part, tid);
        }
        if (tid == 0) {
            for (int j = 0; j < KT; j++) tkfin[j] = tkblk[j];
#if QZ_NC == 2
            float2 * dst = (float2 *) A.mtp_tk_px[0] + (size_t)(tok & 1) * KT;
            for (int j = 0; j < KT; j++) {
                QZ_XCK(qz_xck_store(A.tp_card, 1, XS_HM_MTP));
                dst[j] = tkblk[j];
            }
            qz_xflag(A, tok);
            qz_xwait(A, tok);
            qz_tk_fold(tkfin, KT, A.mtp_tk_mine + (size_t)(tok & 1) * 2 * KT);
#else
            // two hops like the head merge: the pair partner, then the cross
            const int kp = qz_xkpair(A);
            float2 * d1 = (float2 *) A.mtp_tk_px[kp - 1] + (size_t)(tok & 1) * KT;
            for (int j = 0; j < KT; j++) {
                QZ_XCK(qz_xck_store(A.tp_card, kp, XS_HM_MTP));
                d1[j] = tkblk[j];
            }
            qz_xflag_k(A, tok, kp, 0);
            qz_xwait_slot(A, tok, (kp - 1) * QZ_XFS);
            QZ_XCK(qz_xck_end(A.tp_card));
            qz_tk_fold(tkfin, KT, A.mtp_tk_mine + (size_t)(kp - 1) * 4 * KT + (size_t)(tok & 1) * 2 * KT);
            float2 * d2 = (float2 *) A.mtp_tk_px[1] + (size_t)(tok & 1) * KT;
            for (int j = 0; j < KT; j++) {
                QZ_XCK(qz_xck_store(A.tp_card, 2, XS_HM_MTP));
                d2[j] = tkfin[j];
            }
            qz_xflag_k(A, tok, 2, 0);
            qz_xwait_slot(A, tok, QZ_XFS);
            QZ_XCK(qz_xck_end(A.tp_card));
            qz_tk_fold(tkfin, KT, A.mtp_tk_mine + (size_t) 4 * KT + (size_t)(tok & 1) * 2 * KT);
#endif
            // softmax(logit / temp) over the merged top-K; the step's draw picks the
            // draft, and the exact q rides out for the host's verify
            const float lmax = tkfin[0].x;
            float sum = 0.f;
            int last = 0;
            for (int j = 0; j < KT; j++) {
                tkq[j] = expf((tkfin[j].x - lmax) * A.mtp_invT);
                if (tkq[j] > 0.f) last = j;
                sum += tkq[j];
            }
            const float tgt = sum * A.mtp_u[am_step];
            int bj = last;                  // rounding past the walk's end
            float run = 0.f;
            for (int j = 0; j < KT; j++) {
                run += tkq[j];
                if (run >= tgt) { bj = j; break; }
            }
            float2 * qt = A.mtp_q + (size_t) am_step * KT;
            for (int j = 0; j < KT; j++) qt[j] = make_float2(tkq[j] / sum, tkfin[j].y);
            *am_out = __float_as_int(tkfin[bj].y);
        }
    }
}

// One MTP block pass over T rows at positions p0 + t, with token ptok[t] and hidden
// ph + t * ph_str. HEAD runs the lm_head and folds row am_row's draft into *am_out:
// the argmax when A.mtp_invT is 0, else a draw from the cross-card top-QZ_MTP_TOPK's
// temperature softmax (uniform A.mtp_u[am_step]), whose q lands in A.mtp_q[am_step].
template <int T, bool HEAD>
__device__ __forceinline__ void qz_mtp_pass(
        qz_barrier_state * bst, int & kb, qz_trunk_args & A, const qz_mtp_w * M,
        int p0, const int (&ptok)[T], const float * ph, int ph_str,
        int am_row, int * am_out, int am_step, unsigned int & xs,
        const int * ptab_ov = nullptr, unsigned char * save_qv = nullptr,
        float * save_qs = nullptr, float * save_h = nullptr) {
    using Gm = qz_geo<>;
    extern __shared__ char lds_raw[];
    unsigned char * act_vals = (unsigned char *) lds_raw;                   // [T][D]
    float * act_scales = (float *)(lds_raw + (size_t) T * QZ_D);           // [T][D/32]
    float * xn = (float *)(lds_raw + (size_t) T * (QZ_D + (QZ_D / 32) * 4));
    float * red = (float *)(lds_raw + qz_cycle_r0<T>());
    __half * aq = (__half *)(red + 12);    // red [9] padded to 16 B
    float * scores = (float *)(aq + QZ_HD);
    float * sml = scores + 32;
    float * part = sml + 4;                // sml [2] padded to 16 B
    float * fslot = part + 8 * QZ_HD;      // 16 B aligned: the TP2 stage is read as float4
    float * rw2 = fslot + T * 64;          // fl9c reduce state, later the TP2 push stage
    __half * kt = (__half *) lds_raw;      // fl9c K / V tile (region 0)
    const qz_trunk_w * W = &M->L;
    int tid = threadIdx.x;
    asm volatile ("" : "+v"(tid));           // tid opacity, per pass; see qz_cycle
    const int n_u = QZ_D / 32;
    float nwr[QZ_D / 512];

    // eh_proj input: parallelize [enorm(embed) | hnorm(h)] across 2*T blocks into A.cat_*.
    if ((int) gridDim.x >= 2 * T) {
        if ((int) blockIdx.x < T) {
            const int t = blockIdx.x;
            #pragma unroll
            for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M->enorm[tid + 512 * k];
            const int tok = ptok[t];
            unsigned char * ev = A.cat_vals + (size_t) t * 2 * QZ_D;
            float * es = A.cat_scal + (size_t) t * 2 * n_u;
            __syncthreads();
            for (int i = tid; i < QZ_D / 4; i += 512)
                ((int *) ev)[i] = A.emb_vals[(size_t) tok * (QZ_D / 4) + i];
            for (int i = tid; i < n_u; i += 512)
                es[i] = __half2float(A.emb_scal[(size_t) tok * n_u + i]);
            __syncthreads();
            float ss = 0.f;
            for (int i = tid; i < QZ_D; i += 512) {
                const float x = (float) ((signed char) ev[i]) * es[i >> 5];
                xn[i] = x;
                ss += x * x;
            }
            qz_norm_requant_row(xn, nwr, ss, A.eps, ev, es, red, tid);
        } else if ((int) blockIdx.x < 2 * T) {
            const int t = (int) blockIdx.x - T;
            #pragma unroll
            for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M->hnorm[tid + 512 * k];
            const float * hr = ph ? ph + (size_t) t * ph_str : nullptr;
            unsigned char * hv = A.cat_vals + (size_t) t * 2 * QZ_D + QZ_D;
            float * hs = A.cat_scal + (size_t) t * 2 * n_u + n_u;
            __syncthreads();
            float ss = 0.f;
            for (int i = tid; i < QZ_D; i += 512) {
                const float x = hr ? hr[i] : 0.f;
                xn[i] = x;
                ss += x * x;
            }
            qz_norm_requant_row(xn, nwr, ss, A.eps, hv, hs, red, tid);
        }
    } else if (blockIdx.x == 0) {
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M->enorm[tid + 512 * k];
        for (int t = 0; t < T; t++) {
            const int tok = ptok[t];
            unsigned char * ev = A.cat_vals + (size_t) t * 2 * QZ_D;
            float * es = A.cat_scal + (size_t) t * 2 * n_u;
            __syncthreads();
            for (int i = tid; i < QZ_D / 4; i += 512)
                ((int *) ev)[i] = A.emb_vals[(size_t) tok * (QZ_D / 4) + i];
            for (int i = tid; i < n_u; i += 512)
                es[i] = __half2float(A.emb_scal[(size_t) tok * n_u + i]);
            __syncthreads();
            float ss = 0.f;
            for (int i = tid; i < QZ_D; i += 512) {
                const float x = (float) ((signed char) ev[i]) * es[i >> 5];
                xn[i] = x;
                ss += x * x;
            }
            qz_norm_requant_row(xn, nwr, ss, A.eps, ev, es, red, tid);
        }
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M->hnorm[tid + 512 * k];
        for (int t = 0; t < T; t++) {
            const float * hr = ph ? ph + (size_t) t * ph_str : nullptr;
            unsigned char * hv = A.cat_vals + (size_t) t * 2 * QZ_D + QZ_D;
            float * hs = A.cat_scal + (size_t) t * 2 * n_u + n_u;
            __syncthreads();
            float ss = 0.f;
            for (int i = tid; i < QZ_D; i += 512) {
                const float x = hr ? hr[i] : 0.f;
                xn[i] = x;
                ss += x * x;
            }
            qz_norm_requant_row(xn, nwr, ss, A.eps, hv, hs, red, tid);
        }
    }
    qz_grid_barrier(bst, ++kb);

    // inpSA = eh_proj @ concat (staged in full lds_raw: T*(10240+1280) <= qz_cycle_smem<T>()),
    // stored in A.y_core, then attn_norm planes per row.
    {
        static_assert(qz_cycle_smem<T>() >= (size_t) T * (2 * QZ_D + (2 * QZ_D / 32) * 4),
                      "eh_proj LDS staging exceeds cycle smem");
        unsigned char * cat_lv = (unsigned char *) lds_raw;
        float * cat_ls = (float *)(lds_raw + (size_t) T * 2 * QZ_D);
        __syncthreads();
        for (int i = tid; i < T * 2 * QZ_D / 16; i += 512)
            ((uint4 *) cat_lv)[i] = ((const uint4 *) A.cat_vals)[i];
        for (int i = tid; i < T * 2 * n_u; i += 512)
            cat_ls[i] = A.cat_scal[i];
        __syncthreads();
        if constexpr (T == 1)
            qz_gemv_slice_t1_c16<2 * QZ_D, 3>(cat_lv, cat_ls, M->eh_vals, M->eh_scal, QZ_D, A.y_core);
        else
            qz_gemv_slice_t_c16<T, 2 * QZ_D, 3>(cat_lv, cat_ls, M->eh_vals, M->eh_scal, QZ_D, A.y_core);
        __syncthreads();
    }
    qz_grid_barrier(bst, ++kb);
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = W->attn_norm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < T; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_core[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
    }

    // Projections (coal16 8-row slabs), then parallel q/k norm and rope at p0 + t.
    {
        const int o1 = (Gm::AQ / 8) % gridDim.x;
        const int o2 = ((Gm::AQ + Gm::AKV) / 8) % gridDim.x;
        if constexpr (T == 1) {
            qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->q_vals, W->q_scal, Gm::AQ, A.y_q);
            qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->k_vals, W->k_scal, Gm::AKV, A.y_k, o1);
            qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->v_vals, W->v_scal, Gm::AKV, A.y_v, o2);
        } else {
            qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->q_vals, W->q_scal, Gm::AQ, A.y_q);
            qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->k_vals, W->k_scal, Gm::AKV, A.y_k, o1);
            qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->v_vals, W->v_scal, Gm::AKV, A.y_v, o2);
        }
    }
    qz_grid_barrier(bst, ++kb);

    if ((int) gridDim.x >= T * (Gm::HQ + Gm::HKV)) {
        if ((int) blockIdx.x < T * Gm::HQ) {
            const int it = blockIdx.x;
            const int t = it / Gm::HQ, h = it % Gm::HQ;
            qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                              p0 + t + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD)
                A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
            __syncthreads();
        } else if ((int) blockIdx.x < T * (Gm::HQ + Gm::HKV)) {
            const int it = (int) blockIdx.x - T * Gm::HQ;
            const int t = it / Gm::HKV, kh = it % Gm::HKV;
            const int p = p0 + t;
            const size_t row = ptab_ov ? qz_kv_row_at((size_t) ptab_ov[p >> 6], p, Gm::HKV, kh) : qz_kv_row(p, Gm::HKV, kh);
            qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                              p + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
            if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
            __syncthreads();
        }
    } else {
        for (int it = blockIdx.x; it < T * Gm::HQ; it += gridDim.x) {
            const int t = it / Gm::HQ, h = it % Gm::HQ;
            qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                              p0 + t + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD)
                A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
            __syncthreads();
        }
        for (int it = blockIdx.x; it < T * Gm::HKV; it += gridDim.x) {
            const int t = it / Gm::HKV, kh = it % Gm::HKV;
            const int p = p0 + t;
            const size_t row = ptab_ov ? qz_kv_row_at((size_t) ptab_ov[p >> 6], p, Gm::HKV, kh) : qz_kv_row(p, Gm::HKV, kh);
            qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                              p + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
            if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
            __syncthreads();
        }
    }
    qz_grid_barrier(bst, ++kb);

    // fl9c attention: split-K, FL9_NS partials per (row, head), rows causal to p0 + t.
    {
        qz_fl9c_flash<T, Gm::HQ, Gm::HKV>(W->kv_k, W->kv_v, A.q_f16, A.pm, A.pl, A.pacc, p0,
                                          kt, (__half *) part, tid, ptab_ov);
        qz_grid_barrier(bst, ++kb);
        // Per (row, head) merge, gate, requant.
        const int ns_act_m = min(FL9_NS, (p0 + T + FL9_TP - 1) / FL9_TP);
        for (int it = blockIdx.x; it < T * Gm::HQ; it += gridDim.x) {
            const int t = it / Gm::HQ;
            qz_fl9c_reduce<T, Gm::HQ>(A.pm, A.pl, A.pacc, A.y_q + (size_t) t * Gm::AQ + QZ_HD, 2 * QZ_HD,
                                      A.o_preg + (size_t) t * Gm::HQ * QZ_HD,
                                      A.pl_vals + (size_t) t * Gm::G, A.pl_scal + (size_t) t * (Gm::G / 32),
                                      rw2, it, tid, ns_act_m);
        }
        qz_grid_barrier(bst, ++kb);
    }

    // attn_output GEMV + fused in-place residual A.y_core = A.y_core + core_out, then post norm.
    if constexpr (T == 1)
        qz_xrow_t1_c16<Gm::G, QZ_TMAX, 3>(bst, kb, A, ++xs, A.pl_vals, A.pl_scal, W->out_vals, W->out_scal,
                                          fslot + 64, A.y_core, A.y_core, nullptr, (unsigned char *) lds_raw);
    else
        qz_xrow_t_c16<T, Gm::G, QZ_TMAX, 3>(bst, kb, A, ++xs, A.pl_vals, A.pl_scal, W->out_vals, W->out_scal,
                                            fslot + T * 64, A.y_core, A.y_core, nullptr, -1, 0, 0, (unsigned char *) lds_raw);
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = W->post_norm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < T; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_core[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
    }

    // Shifted 8-row coal16 FFN gate/up -> A.y_g / A.y_u, distributed silu*up+requant, ffn_down + fused residual.
    {
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
        const char * fgv = qz_sptr(W->fg_vals);
        const __half * fgs = qz_sptr(W->fg_scal);
        const char * fuv = qz_sptr(W->fu_vals);
        const __half * fus = qz_sptr(W->fu_scal);
        const int rem = (Gm::FF / 8) % (int) gridDim.x;
        const int b_u = ((int) blockIdx.x + (int) gridDim.x - rem) % (int) gridDim.x;
        if constexpr (T == 1) {
            for (int g = blockIdx.x; g * 8 < Gm::FF; g += gridDim.x) {
                const int r = g * 8 + wave;
                const float ag = qz_gemv_coal16_t1<QZ_D, 3>(act_vals, act_scales, fgv, fgs, Gm::FF, r, lane);
                if (lane == 0) A.y_g[r] = ag;
            }
            for (int g = b_u; g * 8 < Gm::FF; g += gridDim.x) {
                const int r = g * 8 + wave;
                const float au = qz_gemv_coal16_t1<QZ_D, 3>(act_vals, act_scales, fuv, fus, Gm::FF, r, lane);
                if (lane == 0) A.y_u[r] = au;
            }
        } else {
            for (int g = blockIdx.x; g * 8 < Gm::FF; g += gridDim.x) {
                const int r = g * 8 + wave;
                float ag[T];
                qz_gemv_coal16_t<T, QZ_D, 3>(act_vals, act_scales, fgv, fgs, Gm::FF, r, lane, ag);
                if (lane == 0)
                    #pragma unroll
                    for (int t = 0; t < T; t++) A.y_g[(size_t) t * Gm::FF + r] = ag[t];
            }
            for (int g = b_u; g * 8 < Gm::FF; g += gridDim.x) {
                const int r = g * 8 + wave;
                float au[T];
                qz_gemv_coal16_t<T, QZ_D, 3>(act_vals, act_scales, fuv, fus, Gm::FF, r, lane, au);
                if (lane == 0)
                    #pragma unroll
                    for (int t = 0; t < T; t++) A.y_u[(size_t) t * Gm::FF + r] = au[t];
            }
        }
        qz_grid_barrier(bst, ++kb);
        const int hw = tid >> 5, l32 = tid & 31;
        constexpr int NUF = Gm::FF / 32;
        for (int tu = blockIdx.x + hw * gridDim.x; tu < T * NUF; tu += 16 * gridDim.x) {
            const int t = tu / NUF, u = tu % NUF;
            const size_t off = (size_t) t * Gm::FF + u * 32 + l32;
            const float gg = A.y_g[off];
            const float xu = (gg / (1.f + expf(-gg))) * A.y_u[off];
            const float ax = qz_amax32(fabsf(xu));
            const float d = ax / 127.f, id = qz_q8_inv(d);
            A.ffn_q[off] = (unsigned char) qz_q8_code(xu, id);
            if (l32 == 0) A.ffn_sc[(size_t) t * NUF + u] = qz_q8_scale(d);
        }
        qz_grid_barrier(bst, ++kb);
    }
    if constexpr (T == 1)
        qz_xrow_t1_c16<Gm::FF, QZ_TMAX, 3>(bst, kb, A, ++xs, A.ffn_q, A.ffn_sc, W->fd_vals, W->fd_scal,
                                           fslot + 64, A.y_core, A.y_core, nullptr, (unsigned char *) lds_raw);
    else
        qz_xrow_t_c16<T, Gm::FF, QZ_TMAX, 3>(bst, kb, A, ++xs, A.ffn_q, A.ffn_sc, W->fd_vals, W->fd_scal,
                                             fslot + T * 64, A.y_core, A.y_core, nullptr, -1, 0, 0, (unsigned char *) lds_raw);

    // Head input: out = h + ffn out (already in A.y_core) through shared_head_norm.
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M->shnorm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < T; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_core[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
        if (blockIdx.x == 0)
            for (int i = tid; i < QZ_D; i += 512) A.mtp_h[(size_t) t * QZ_D + i] = xn[i];
    }
    if (save_qv && blockIdx.x == 0) {
        const unsigned char * av_am = act_vals + (size_t) am_row * QZ_D;
        const float * as_am = act_scales + (size_t) am_row * n_u;
        for (int i = tid; i < QZ_D / 16; i += 512) ((uint4 *) save_qv)[i] = ((const uint4 *) av_am)[i];
        for (int i = tid; i < n_u; i += 512) save_qs[i] = as_am[i];
        if (save_h)
            for (int i = tid; i < QZ_D; i += 512) save_h[i] = A.mtp_h[(size_t) am_row * QZ_D + i];
    }

    if (HEAD) {
        // Only row am_row produces a draft, from a fused coal16 T=1 GEMV over the head
        // (no A.mtp_yhead row is materialized, no 124,160-element single-block scan).
        const int hn = A.hrows;
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
        const unsigned char * av_am = act_vals + (size_t) am_row * QZ_D;
        const float * as_am = act_scales + (size_t) am_row * n_u;
        const char * hdv = qz_sptr(A.hd_vals);
        const __half * hds = qz_sptr(A.hd_scal);
        if (A.mtp_invT > 0.f) {
            // sampled draft: the top-K head in its own frame above, so this branch
            // leaves the greedy path's registers below alone
            qz_mtp_head_sampled<T>(bst, kb, A, xs, av_am, as_am, am_step, am_out, rw2, part, tid);
        } else {
        // greedy draft: per-block local argmax, then the cross-card fold below
        float bv = -3.4028235e38f;
        int bi = hn - 1;
        for (int g = blockIdx.x; g * 8 < hn; g += gridDim.x) {
            const int r = g * 8 + wave;
            const float v = qz_gemv_coal16_t1<QZ_D, 3>(av_am, as_am, hdv, hds, hn, r, lane);
            if (lane == 0 && r < hn) {
                if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
            }
        }
        if (lane == 0) {
            part[wave] = bv;
            ((int *)(part + 8))[wave] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float b0 = part[0];
            int i0 = ((int *)(part + 8))[0];
            for (int w = 1; w < 8; w++) {
                const float v = part[w];
                const int ix = ((int *)(part + 8))[w];
                if (v > b0 || (v == b0 && ix < i0)) { b0 = v; i0 = ix; }
            }
            A.y_part[2 * blockIdx.x] = b0;
            A.y_part[2 * blockIdx.x + 1] = __int_as_float(i0 + A.tp_card * A.hrows);
        }
        qz_grid_barrier(bst, ++kb);
        const unsigned int tok = ++xs;
        if (blockIdx.x == 0 && tid == 0) {
            float b0 = A.y_part[0];
            int gid = __float_as_int(A.y_part[1]);
            for (int b = 1; b < (int) gridDim.x; b++) {
                const float v = A.y_part[2 * b];
                const int ix = __float_as_int(A.y_part[2 * b + 1]);
                qz_xfold(b0, gid, v, ix);
            }
#if QZ_NC == 2
            #pragma unroll
            for (int k = 0; k < QZ_NC - 1; k++) {
                QZ_XCK(qz_xck_store(A.tp_card, k + 1, XS_HM_MTP));
                *(float2 *) (A.xhm_px[k] + (size_t)(tok & 1) * QZ_TMAX * 2) = make_float2(b0, __int_as_float(gid));
            }
            qz_xflag(A, tok);
            qz_xwait(A, tok);
            #pragma unroll
            for (int k = 0; k < QZ_NC - 1; k++) {
                const float * mh = A.xhm_mine + (size_t) k * 4 * QZ_TMAX + (size_t)(tok & 1) * QZ_TMAX * 2;
                const float pv = __builtin_nontemporal_load(mh);
                const int pi = __float_as_int(__builtin_nontemporal_load(mh + 1));
                qz_xfold(b0, gid, pv, pi);
            }
            *am_out = gid;
#else
            float r[2] = { b0, __int_as_float(gid) };
            qz_xhm2(A, tok, (size_t)(tok & 1) * QZ_TMAX * 2, 4 * QZ_TMAX, 1, r, 0, XS_HM_MTP, 0);
            *am_out = __float_as_int(r[1]);
#endif
        }
        }
    }
}

// The cycle. Runs tokens A.toks[0..T-1] at A.pos.. and writes y_head [T][V] plus
// out_tok[t], the argmax of row t.
template <int T>
__global__ void __launch_bounds__(512)
qz_cycle(qz_barrier_state * bst, qz_trunk_args A) {
    using Gm = qz_geo<>;
    extern __shared__ char lds_raw[];
    unsigned char * act_vals = (unsigned char *) lds_raw;                   // [T][D]
    float * act_scales = (float *)(lds_raw + (size_t) T * QZ_D);           // [T][D/32]
    float * xn = (float *)(lds_raw + (size_t) T * (QZ_D + (QZ_D / 32) * 4));
    float nwr[QZ_D / 512];
    float * red = (float *)(lds_raw + qz_cycle_r0<T>());
    __half * aq = (__half *)(red + 12);    // red [9] padded to 16 B
    float * scores = (float *)(aq + QZ_HD);
    float * sml = scores + 32;
    float * part = sml + 4;                // sml [2] padded to 16 B
    float * fslot = part + 8 * QZ_HD;      // 16 B aligned: the TP2 stage is read as float4
    float * rw2 = fslot + T * 64;          // fl9c reduce state, later the TP2 push stage
    __half * kt = (__half *) lds_raw;      // fl9c K / V tile (region 0)

    // tid is made opaque every layer so per-thread addresses are not hoisted out of
    // the loop; hoisting them spilled registers.
    const int tid_k = threadIdx.x;
    int tid = tid_k;
    const int n_u = QZ_D / 32;
    const int n_rep = A.ctl[0];               // previous cycle's accepted rows
    const int par = A.cycle & 1;
    int kb = (int) __hip_atomic_load(&bst->gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int xs = 0;
    xs = __hip_atomic_load(A.xseq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if constexpr (T == 1) {
        if (blockIdx.x == 0 && tid_k < 2 * Gm::HV) ((unsigned int *)(A.y_part + 64))[tid_k] = 0u;
    } else {
        if (blockIdx.x == 0 && tid_k < 2 * Gm::HV) ((unsigned int *)(A.y_part + 256))[tid_k] = 0u;
    }
#ifdef QZ_PROF
    uint64_t pt0 = 0, pt = 0;
    if (blockIdx.x == 0 && tid_k == 0 && A.prof) pt0 = pt = __builtin_amdgcn_s_memrealtime();
    #define QZ_PMARK(slot_) do { if (blockIdx.x == 0 && tid_k == 0 && A.prof) { \
        const uint64_t pn_ = __builtin_amdgcn_s_memrealtime(); A.prof[slot_] += pn_ - pt; pt = pn_; } } while (0)
#else
    #define QZ_PMARK(slot_) do {} while (0)
#endif

    for (int il = 0; il < A.n_layer; il++) {
        tid = tid_k;
        asm volatile ("" : "+v"(tid));
        const qz_trunk_w * W = &A.w[il];
        float * xprev = A.x_rows + (size_t)(il & 1) * T * QZ_D;
        float * xin = A.x_rows + (size_t)((il + 1) & 1) * T * QZ_D;
        // recr rows: this cycle's ring slot; the other slot holds the rows to replay
        float * rcur = W->recr ? W->ring + (size_t) par * Gm::RING_PAR : nullptr;
        const float * rprev = W->recr ? W->ring + (size_t)(par ^ 1) * Gm::RING_PAR : nullptr;

        // Phase A: per row, h plus the previous ffn out (or the embedding) through
        // attn_norm and requant, split over the grid into A.nq_*, then copied to LDS.
        if constexpr (T == 1) {
            if (il > 0) {
                qz_norm_requant_slice_h<QZ_D>(xin, W->attn_norm, A.eps,
                                              A.nq_vals, A.nq_scal, red, tid);
            } else {
                unsigned char * qv = act_vals;
                float * qs = act_scales;
                float ss = 0.f;
                __syncthreads();
                const int tok = A.toks[0];
                for (int i = tid; i < QZ_D / 4; i += 512)
                    ((int *) qv)[i] = A.emb_vals[(size_t) tok * (QZ_D / 4) + i];
                for (int i = tid; i < n_u; i += 512)
                    qs[i] = __half2float(A.emb_scal[(size_t) tok * n_u + i]);
                __syncthreads();
                for (int i = tid; i < QZ_D; i += 512) {
                    const float x = (float) ((signed char) qv[i]) * qs[i >> 5];
                    xn[i] = x;
                    ss += x * x;
                    if (blockIdx.x == 0) xin[i] = x;
                }
                qz_norm_requant_slice<QZ_D>(xn, W->attn_norm, ss, A.eps, A.nq_vals,
                                            A.nq_scal, red, tid);
            }
        } else {
            if (il > 0) {
                qz_norm_requant_par_t<T, QZ_D>(xin, W->attn_norm, A.eps,
                                               A.nq_vals, A.nq_scal, red, tid);
            } else {
                for (int t = 0; t < T; t++) {
                    unsigned char * qv = act_vals + (size_t) t * QZ_D;
                    float * qs = act_scales + (size_t) t * n_u;
                    float ss = 0.f;
                    __syncthreads();
                    const int tok = A.toks[t];
                    for (int i = tid; i < QZ_D / 4; i += 512)
                        ((int *) qv)[i] = A.emb_vals[(size_t) tok * (QZ_D / 4) + i];
                    for (int i = tid; i < n_u; i += 512)
                        qs[i] = __half2float(A.emb_scal[(size_t) tok * n_u + i]);
                    __syncthreads();
                    for (int i = tid; i < QZ_D; i += 512) {
                        const float x = (float) ((signed char) qv[i]) * qs[i >> 5];
                        xn[i] = x;
                        ss += x * x;
                        if (blockIdx.x == 0) xin[(size_t) t * QZ_D + i] = x;
                    }
                    qz_norm_requant_slice<QZ_D>(xn, W->attn_norm, ss, A.eps, A.nq_vals + (size_t) t * QZ_D,
                                                A.nq_scal + (size_t) t * n_u, red, tid);
                }
            }
        }
        QZ_PMARK(W->recr ? 0 : 3);
        qz_grid_barrier(bst, ++kb);
        QZ_PMARK(W->recr ? 1 : 4);
        qz_planes_to_lds<T, QZ_D>(A.nq_vals, A.nq_scal, act_vals, act_scales, tid);
        QZ_PMARK(W->recr ? 2 : 5);

        // Phase B: core projections over T rows.
        if (W->recr) {
            if constexpr (T == 1) {
                qz_gemv_qkv_conv_t1_c16<QZ_D, 3>(act_vals, act_scales, W->qkv_vals, W->qkv_scal, Gm::CCH,
                                                 rcur + Gm::RING_QKV, W->conv_state, W->conv1d, rcur + Gm::RING_CONV,
                                                 rprev + Gm::RING_QKV, n_rep, fslot, A.verify == -1);
                QZ_PMARK(6);
                const int o1 = (Gm::CCH / 8) % gridDim.x;
                qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->gat_vals, W->gat_scal, Gm::G, A.y_gate, o1);
                QZ_PMARK(7);
                const int o2 = ((Gm::CCH + Gm::G) / 8) % gridDim.x;
                const int o3 = ((Gm::CCH + Gm::G + Gm::HV) / 8) % gridDim.x;
                qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->bet_vals, W->bet_scal, Gm::HV, rcur + Gm::RING_BETA, o2);
                qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->alp_vals, W->alp_scal, Gm::HV, rcur + Gm::RING_ALPH, o3);
                QZ_PMARK(8);
            } else {
                qz_gemv_qkv_conv_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->qkv_vals, W->qkv_scal, Gm::CCH,
                                                   rcur + Gm::RING_QKV, W->conv_state, W->conv1d, rcur + Gm::RING_CONV,
                                                   rprev + Gm::RING_QKV, n_rep, fslot);
                QZ_PMARK(6);
                const int o1 = (Gm::CCH / 8) % gridDim.x;
                qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->gat_vals, W->gat_scal, Gm::G, A.y_gate, o1);
                QZ_PMARK(7);
                const int o2 = ((Gm::CCH + Gm::G) / 8) % gridDim.x;
                const int o3 = ((Gm::CCH + Gm::G + Gm::HV + 7) / 8) % gridDim.x;
                qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->bet_vals, W->bet_scal, Gm::HV, rcur + Gm::RING_BETA, o2);
                qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->alp_vals, W->alp_scal, Gm::HV, rcur + Gm::RING_ALPH, o3);
                QZ_PMARK(8);
            }
        } else {
            if constexpr (T == 1) {
                qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->q_vals, W->q_scal, Gm::AQ, A.y_q);
                QZ_PMARK(10);
                const int o1 = (Gm::AQ / 8) % gridDim.x;
                const int o2 = ((Gm::AQ + Gm::AKV) / 8) % gridDim.x;
                qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->k_vals, W->k_scal, Gm::AKV, A.y_k, o1);
                qz_gemv_slice_t1_c16<QZ_D, 3>(act_vals, act_scales, W->v_vals, W->v_scal, Gm::AKV, A.y_v, o2);
                QZ_PMARK(11);
            } else {
                qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->q_vals, W->q_scal, Gm::AQ, A.y_q);
                QZ_PMARK(10);
                const int o1 = (Gm::AQ / 8) % gridDim.x;
                const int o2 = ((Gm::AQ + Gm::AKV) / 8) % gridDim.x;
                qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->k_vals, W->k_scal, Gm::AKV, A.y_k, o1);
                qz_gemv_slice_t_c16<T, QZ_D, 3>(act_vals, act_scales, W->v_vals, W->v_scal, Gm::AKV, A.y_v, o2);
                QZ_PMARK(11);
            }
        }
        qz_grid_barrier(bst, ++kb);
        QZ_PMARK(W->recr ? 9 : 12);

        if (W->recr) {
            // Phase D: replay the previous cycle's accepted rows and commit, then run
            // the T new rows without storing the state (or immediate commit for T=1 verify==-1).
            if constexpr (T == 1) {
                if (A.verify == -1 && n_rep == 0 && (int) gridDim.x >= 2 * Gm::HV) {
                    if (blockIdx.x < 2 * Gm::HV) {
                        const int h = blockIdx.x >> 1, half = blockIdx.x & 1;
                        qz_dn_row1_48b_overlap(W->dn_state, rcur, A.y_gate, W->dt_bias, W->ssm_a, W->ssm_norm_w,
                                               A.pl_vals, A.pl_scal, A.y_part, (unsigned int *)(A.y_part + 64),
                                               (unsigned int)(il + 1), h, half, A.eps,
                                               (qz_dn_rows_lds<1> *) lds_raw, tid);
                    }
                } else if (blockIdx.x < Gm::HV) {
                    const int h = blockIdx.x;
                    const int j = tid & (QZ_S - 1), r = tid >> 7;
                    qz_dn_rows<1>(W->dn_state + ((size_t) h << 14) + (size_t) r * 32 * QZ_S + j, n_rep,
                                  rprev, rcur, A.y_gate, W->dt_bias, W->ssm_a, W->ssm_norm_w,
                                  A.pl_vals, A.pl_scal, h, A.eps, (qz_dn_rows_lds<1> *) lds_raw, tid,
                                  A.verify == -1);
                }
            } else {
                if ((int) gridDim.x >= 2 * Gm::HV) {
                    if (blockIdx.x < 2 * Gm::HV) {
                        const int h = blockIdx.x >> 1, half = blockIdx.x & 1;
                        qz_dn_rows_48b_split<T>(W->dn_state, n_rep, rprev, rcur, A.y_gate, W->dt_bias, W->ssm_a, W->ssm_norm_w,
                                                A.pl_vals, A.pl_scal, A.y_part, (unsigned int *)(A.y_part + 256),
                                                (unsigned int)(il + 1), h, half, A.eps,
                                                (qz_dn_rows_lds<T> *) lds_raw, tid);
                    }
                } else if (blockIdx.x < Gm::HV) {
                    const int h = blockIdx.x;
                    const int j = tid & (QZ_S - 1), r = tid >> 7;
                    qz_dn_rows<T>(W->dn_state + ((size_t) h << 14) + (size_t) r * 32 * QZ_S + j, n_rep,
                                  rprev, rcur, A.y_gate, W->dt_bias, W->ssm_a, W->ssm_norm_w,
                                  A.pl_vals, A.pl_scal, h, A.eps, (qz_dn_rows_lds<T> *) lds_raw, tid);
                }
            }
            QZ_PMARK(13);
            qz_grid_barrier(bst, ++kb);
            QZ_PMARK(14);
        } else {
            // Phase C: q rows (norm and rope at pos + t) and the arena k/v rows.
            if constexpr (T == 1) {
                if ((int) gridDim.x >= Gm::HQ + Gm::HKV) {
                    if (blockIdx.x < Gm::HQ) {
                        const int h = blockIdx.x;
                        qz_head_norm_rope(A.y_q + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                                          A.pos + A.rope_shift, A.eps, aq, red, tid);
                        if (tid < QZ_HD) A.q_f16[(size_t) h * QZ_HD + tid] = aq[tid];
                        __syncthreads();
                    } else if (blockIdx.x < Gm::HQ + Gm::HKV) {
                        const int kh = blockIdx.x - Gm::HQ;
                        const size_t row = qz_kv_row(A.pos, Gm::HKV, kh);
                        qz_head_norm_rope(A.y_k + (size_t) kh * QZ_HD, W->k_norm_w,
                                          A.pos + A.rope_shift, A.eps, aq, red, tid);
                        if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
                        if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) kh * QZ_HD + tid]);
                        __syncthreads();
                    }
                } else {
                    for (int h = blockIdx.x; h < Gm::HQ; h += gridDim.x) {
                        qz_head_norm_rope(A.y_q + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                                          A.pos + A.rope_shift, A.eps, aq, red, tid);
                        if (tid < QZ_HD) A.q_f16[(size_t) h * QZ_HD + tid] = aq[tid];
                        __syncthreads();
                    }
                    for (int kh = blockIdx.x; kh < Gm::HKV; kh += gridDim.x) {
                        const size_t row = qz_kv_row(A.pos, Gm::HKV, kh);
                        qz_head_norm_rope(A.y_k + (size_t) kh * QZ_HD, W->k_norm_w,
                                          A.pos + A.rope_shift, A.eps, aq, red, tid);
                        if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
                        if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) kh * QZ_HD + tid]);
                        __syncthreads();
                    }
                }
            } else {
                if ((int) gridDim.x >= T * (Gm::HQ + Gm::HKV)) {
                    if (blockIdx.x < T * Gm::HQ) {
                        const int it = blockIdx.x;
                        const int t = it / Gm::HQ, h = it % Gm::HQ;
                        qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                                          A.pos + t + A.rope_shift, A.eps, aq, red, tid);
                        if (tid < QZ_HD)
                            A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
                        __syncthreads();
                    } else if (blockIdx.x < T * (Gm::HQ + Gm::HKV)) {
                        const int it = blockIdx.x - T * Gm::HQ;
                        const int t = it / Gm::HKV, kh = it % Gm::HKV;
                        const int p = A.pos + t;
                        const size_t row = qz_kv_row(p, Gm::HKV, kh);
                        qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                                          p + A.rope_shift, A.eps, aq, red, tid);
                        if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
                        if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
                        __syncthreads();
                    }
                } else {
                    for (int it = blockIdx.x; it < T * Gm::HQ; it += gridDim.x) {
                        const int t = it / Gm::HQ, h = it % Gm::HQ;
                        qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                                          A.pos + t + A.rope_shift, A.eps, aq, red, tid);
                        if (tid < QZ_HD)
                            A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
                        __syncthreads();
                    }
                    for (int it = blockIdx.x; it < T * Gm::HKV; it += gridDim.x) {
                        const int t = it / Gm::HKV, kh = it % Gm::HKV;
                        const int p = A.pos + t;
                        const size_t row = qz_kv_row(p, Gm::HKV, kh);
                        qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                                          p + A.rope_shift, A.eps, aq, red, tid);
                        if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
                        if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
                        __syncthreads();
                    }
                }
            }
            QZ_PMARK(15);
            qz_grid_barrier(bst, ++kb);
            QZ_PMARK(16);

            // Phase D: fl9c attention, split-K with FL9_NS partials per (row, head),
            // rows causal to pos + t.
            qz_fl9c_flash<T, Gm::HQ, Gm::HKV>(W->kv_k, W->kv_v, A.q_f16, A.pm, A.pl, A.pacc, A.pos,
                                              kt, (__half *) part, tid);
            QZ_PMARK(17);
            qz_grid_barrier(bst, ++kb);
            QZ_PMARK(18);

            // Phase E: per (row, head) merge, gate, requant.
            const int ns_act = min(FL9_NS, (A.pos + T + FL9_TP - 1) / FL9_TP);
            for (int it = blockIdx.x; it < T * Gm::HQ; it += gridDim.x) {
                const int t = it / Gm::HQ;
                qz_fl9c_reduce<T, Gm::HQ>(A.pm, A.pl, A.pacc, A.y_q + (size_t) t * Gm::AQ + QZ_HD, 2 * QZ_HD,
                                          A.o_preg + (size_t) t * Gm::HQ * QZ_HD,
                                          A.pl_vals + (size_t) t * Gm::G, A.pl_scal + (size_t) t * (Gm::G / 32),
                                          rw2, it, tid, ns_act);
            }
            QZ_PMARK(19);
            qz_grid_barrier(bst, ++kb);
            QZ_PMARK(20);

        }

        // Phase F: core-out GEMV off the gmem planes.
        if constexpr (T == 1) {
            qz_xrow_t1_c16<Gm::G, QZ_TMAX, 3>(bst, kb, A, ++xs, A.pl_vals, A.pl_scal, W->out_vals, W->out_scal,
                                              fslot + 64, xin, xin, nullptr, (unsigned char *) lds_raw
#ifdef QZ_PROF
                , A.prof, &pt, 21
#endif
                );
        } else {
            qz_xrow_t_c16<T, Gm::G, QZ_TMAX, 3>(bst, kb, A, ++xs, A.pl_vals, A.pl_scal, W->out_vals, W->out_scal,
                                                fslot + T * 64, xin, xin, nullptr, -1, 0, 0, (unsigned char *) lds_raw
#ifdef QZ_PROF
                , A.prof, &pt, 21
#endif
                );
        }

        // Phase G: per row, h = x + core out, then post norm and requant as in phase A.
        if constexpr (T == 1) {
            qz_norm_requant_slice_h<QZ_D>(xin, W->post_norm, A.eps,
                                          A.nq_vals, A.nq_scal, red, tid);
        } else {
            qz_norm_requant_par_t<T, QZ_D>(xin, W->post_norm, A.eps,
                                           A.nq_vals, A.nq_scal, red, tid);
        }
        QZ_PMARK(26);
        qz_grid_barrier(bst, ++kb);
        QZ_PMARK(27);
        qz_planes_to_lds<T, QZ_D>(A.nq_vals, A.nq_scal, act_vals, act_scales, tid);
        QZ_PMARK(28);

        // Phases H and I: fused gate/up, silu*up and requant over T rows.
        if constexpr (T == 1) {
            // Shifted 8-row strided slabs (max 37 vs 38 slabs = 2.0% imbalance, aux=3 GLC+SLC),
            // fg -> A.y_g, fu (shifted by remainder) -> A.y_u (zero expf/LDS inside GEMV loops),
            // grid_barrier, distributed silu*up + requant -> A.ffn_q/sc, grid_barrier.
            // Proven fastest FFN sequence in gemv_bench6 (11.99 ms/64L = 758.2 GB/s, 52 VGPRs).
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
            const char * fgv = qz_sptr(W->fg_vals);
            const __half * fgs = qz_sptr(W->fg_scal);
            for (int g = blockIdx.x; g * 8 < Gm::FF; g += gridDim.x) {
                const int r = g * 8 + wave;
                const float ag = qz_gemv_coal16_t1<QZ_D, 3>(act_vals, act_scales, fgv, fgs, Gm::FF, r, lane);
                if (lane == 0) A.y_g[r] = ag;
            }
            const char * fuv = qz_sptr(W->fu_vals);
            const __half * fus = qz_sptr(W->fu_scal);
            const int rem = (Gm::FF / 8) % (int) gridDim.x;
            const int b_u = ((int) blockIdx.x + (int) gridDim.x - rem) % (int) gridDim.x;
            for (int g = b_u; g * 8 < Gm::FF; g += gridDim.x) {
                const int r = g * 8 + wave;
                const float au = qz_gemv_coal16_t1<QZ_D, 3>(act_vals, act_scales, fuv, fus, Gm::FF, r, lane);
                if (lane == 0) A.y_u[r] = au;
            }
            QZ_PMARK(29);
            qz_grid_barrier(bst, ++kb);
            const int hw = tid >> 5, l32 = tid & 31;
            for (int u = blockIdx.x + hw * gridDim.x; u < Gm::FF / 32; u += 16 * gridDim.x) {
                const float gg = A.y_g[u * 32 + l32];
                const float xu = (gg / (1.f + expf(-gg))) * A.y_u[u * 32 + l32];
                const float ax = qz_amax32(fabsf(xu));
                const float d = ax / 127.f, id = qz_q8_inv(d);
                A.ffn_q[u * 32 + l32] = (unsigned char) qz_q8_code(xu, id);
                if (l32 == 0) A.ffn_sc[u] = qz_q8_scale(d);
            }
            qz_grid_barrier(bst, ++kb);
            QZ_PMARK(30);

            // Phase J: ffn down GEMV + fused residual add into xprev (= xin of layer il+1) + fcap.
            const int iln = il + 1;
            const int fqn = !A.fcap ? -1 : iln == 2 ? 0 : iln == 17 ? 1 : iln == 32 ? 2 : iln == 47 ? 3 : iln == 62 ? 4 : -1;
            float * fcap_dst = fqn >= 0 ? A.fcap + ((size_t) fqn * A.fcap_cap + A.pos % A.fcap_cap) * QZ_D : nullptr;
            qz_xrow_t1_c16<Gm::FF, QZ_TMAX, 3>(bst, kb, A, ++xs, A.ffn_q, A.ffn_sc, W->fd_vals, W->fd_scal,
                                               fslot + 64, xin, xprev, fcap_dst, (unsigned char *) lds_raw
#ifdef QZ_PROF
                , A.prof, &pt, 31
#endif
                );
        } else {
            // Shifted 8-row coal16 gate + up -> A.y_g / A.y_u, grid_barrier, distributed
            // silu*up + requant over T*(FF/32) units -> A.ffn_q/sc, grid_barrier.
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
            const char * fgv = qz_sptr(W->fg_vals);
            const __half * fgs = qz_sptr(W->fg_scal);
            for (int g = blockIdx.x; g * 8 < Gm::FF; g += gridDim.x) {
                const int r = g * 8 + wave;
                float ag[T];
                qz_gemv_coal16_t<T, QZ_D, 3>(act_vals, act_scales, fgv, fgs, Gm::FF, r, lane, ag);
                if (lane == 0)
                    #pragma unroll
                    for (int t = 0; t < T; t++) A.y_g[(size_t) t * Gm::FF + r] = ag[t];
            }
            const char * fuv = qz_sptr(W->fu_vals);
            const __half * fus = qz_sptr(W->fu_scal);
            const int rem = (Gm::FF / 8) % (int) gridDim.x;
            const int b_u = ((int) blockIdx.x + (int) gridDim.x - rem) % (int) gridDim.x;
            for (int g = b_u; g * 8 < Gm::FF; g += gridDim.x) {
                const int r = g * 8 + wave;
                float au[T];
                qz_gemv_coal16_t<T, QZ_D, 3>(act_vals, act_scales, fuv, fus, Gm::FF, r, lane, au);
                if (lane == 0)
                    #pragma unroll
                    for (int t = 0; t < T; t++) A.y_u[(size_t) t * Gm::FF + r] = au[t];
            }
            QZ_PMARK(29);
            qz_grid_barrier(bst, ++kb);
            const int hw = tid >> 5, l32 = tid & 31;
            constexpr int NUF = Gm::FF / 32;
            for (int tu = blockIdx.x + hw * gridDim.x; tu < T * NUF; tu += 16 * gridDim.x) {
                const int t = tu / NUF, u = tu % NUF;
                const size_t off = (size_t) t * Gm::FF + u * 32 + l32;
                const float gg = A.y_g[off];
                const float xu = (gg / (1.f + expf(-gg))) * A.y_u[off];
                const float ax = qz_amax32(fabsf(xu));
                const float d = ax / 127.f, id = qz_q8_inv(d);
                A.ffn_q[off] = (unsigned char) qz_q8_code(xu, id);
                if (l32 == 0) A.ffn_sc[(size_t) t * NUF + u] = qz_q8_scale(d);
            }
            qz_grid_barrier(bst, ++kb);
            QZ_PMARK(30);

            // Phase J: ffn down GEMV + fused residual add into xprev (= xin of layer il+1) + wrap-safe fcap.
            const int iln = il + 1;
            const int fqn = !A.fcap ? -1 : iln == 2 ? 0 : iln == 17 ? 1 : iln == 32 ? 2 : iln == 47 ? 3 : iln == 62 ? 4 : -1;
            qz_xrow_t_c16<T, Gm::FF, QZ_TMAX, 3>(bst, kb, A, ++xs, A.ffn_q, A.ffn_sc, W->fd_vals, W->fd_scal,
                                                 fslot + T * 64, xin, xprev, A.fcap, fqn, A.pos, A.fcap_cap,
                                                 (unsigned char *) lds_raw
#ifdef QZ_PROF
                , A.prof, &pt, 31
#endif
                );
        }
    }

    // Head: per row, x_out = h + ffn out (already fused into xlast), then out_norm and planes.
    {
        float * xlast = A.x_rows + (size_t)((A.n_layer - 1) & 1) * T * QZ_D;
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) nwr[k] = A.out_norm[tid + 512 * k];
        for (int t = 0; t < T; t++) {
            float ss = 0.f;
            __syncthreads();
            ss = qz_res_row(xlast + (size_t) t * QZ_D, nullptr, xn, nullptr, tid);
            qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                                act_scales + (size_t) t * n_u, red, tid);
            // The normed row is the trunk's h_nextn, the MTP catch-up input. This is a
            // pure copy after the requant; the trunk arithmetic is untouched.
            if (A.mtp && blockIdx.x == 0)
                for (int i = tid; i < QZ_D; i += 512)
                    A.h_nextn[(size_t) t * QZ_D + i] = xn[i];
        }
    }
    QZ_PMARK(36);
    const int hn = A.hrows;
    if constexpr (T == 1) {
        // Fused lm_head GEMV (coal16 8-row slabs) + per-block local argmax (eliminates single-block
        // scan over 124,160 logits and 1 grid barrier; still writes A.y_head for sampled top-k).
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
        const char * hdv = qz_sptr(A.hd_vals);
        const __half * hds = qz_sptr(A.hd_scal);
        float bv = -3.4028235e38f;
        int bi = hn - 1;
        for (int g = blockIdx.x; g * 8 < hn; g += gridDim.x) {
            const int r = g * 8 + wave;
            const float v = qz_gemv_coal16_t1<QZ_D, 3>(act_vals, act_scales, hdv, hds, hn, r, lane);
            if (lane == 0 && r < hn) {
                A.y_head[r] = v;
                if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
            }
        }
        if (lane == 0) {
            part[wave] = bv;
            ((int *)(part + 8))[wave] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float b0 = part[0];
            int i0 = ((int *)(part + 8))[0];
            for (int w = 1; w < 8; w++) {
                const float v = part[w];
                const int ix = ((int *)(part + 8))[w];
                if (v > b0 || (v == b0 && ix < i0)) { b0 = v; i0 = ix; }
            }
            A.y_part[2 * blockIdx.x] = b0;
            A.y_part[2 * blockIdx.x + 1] = __int_as_float(i0 + A.tp_card * A.hrows);
        }
        QZ_PMARK(37);
        qz_grid_barrier(bst, ++kb);
        QZ_PMARK(38);
        const unsigned int htok = ++xs;
        if (blockIdx.x == 0 && tid == 0) {
            float b0 = A.y_part[0];
            int gid = __float_as_int(A.y_part[1]);
            for (int b = 1; b < (int) gridDim.x; b++) {
                const float v = A.y_part[2 * b];
                const int ix = __float_as_int(A.y_part[2 * b + 1]);
                qz_xfold(b0, gid, v, ix);
            }
            QZ_PMARK(39);
#if QZ_NC == 2
            #pragma unroll
            for (int k = 0; k < QZ_NC - 1; k++) {
                QZ_XCK(qz_xck_store(A.tp_card, k + 1, XS_HM_CYC));
                *(float2 *)(A.xhm_px[k] + (size_t)(htok & 1) * QZ_TMAX * 2) = make_float2(b0, __int_as_float(gid));
            }
            qz_xflag(A, htok);
            qz_xwait(A, htok);
            #pragma unroll
            for (int k = 0; k < QZ_NC - 1; k++) {
                const float * mh = A.xhm_mine + (size_t) k * 4 * QZ_TMAX + (size_t)(htok & 1) * QZ_TMAX * 2;
                const float pv = __builtin_nontemporal_load(mh);
                const int pi = __float_as_int(__builtin_nontemporal_load(mh + 1));
                qz_xfold(b0, gid, pv, pi);
            }
            A.out_tok[0] = gid;
#else
            float r2[2] = { b0, __int_as_float(gid) };
            qz_xhm2(A, htok, (size_t)(htok & 1) * QZ_TMAX * 2, 4 * QZ_TMAX, 1, r2, 0, XS_HM_CYC, 0);
            A.out_tok[0] = __float_as_int(r2[1]);
#endif
            A.ctl[0] = A.verify == -1 ? 0 : 1;
            A.ctl[1] = A.out_tok[0];
            A.ctl[2] = A.pos + 1;
            *A.xseq = xs;
#ifdef QZ_PROF
            if (A.prof) {
                const uint64_t pn_ = __builtin_amdgcn_s_memrealtime();
                A.prof[41] += pn_ - pt;
                A.prof[42] += pn_ - pt0;
                A.prof[43] += 1;
            }
#endif
        }
        return;
    }
    // Multi-row (T=2,3,4) fused lm_head GEMV (coal16 8-row slabs) + per-block local argmax.
    // Still writes A.y_head for sampled verify, eliminates 124,160-element scan and 2nd grid_barrier.
    {
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
        const char * hdv = qz_sptr(A.hd_vals);
        const __half * hds = qz_sptr(A.hd_scal);
        float bv[T];
        int bi[T];
        #pragma unroll
        for (int t = 0; t < T; t++) { bv[t] = -3.4028235e38f; bi[t] = hn - 1; }
        for (int g = blockIdx.x; g * 8 < hn; g += gridDim.x) {
            const int r = g * 8 + wave;
            float acc[T];
            qz_gemv_coal16_t<T, QZ_D, 3>(act_vals, act_scales, hdv, hds, hn, r, lane, acc);
            if (lane == 0 && r < hn) {
                #pragma unroll
                for (int t = 0; t < T; t++) {
                    const float v = acc[t];
                    A.y_head[(size_t) t * hn + r] = v;
                    if (v > bv[t] || (v == bv[t] && r < bi[t])) { bv[t] = v; bi[t] = r; }
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T; t++) {
                part[t * 8 + wave] = bv[t];
                ((int *)(part + T * 8))[t * 8 + wave] = bi[t];
            }
        }
        __syncthreads();
        if (tid < T) {
            const int t = tid;
            float b0 = part[t * 8 + 0];
            int i0 = ((int *)(part + T * 8))[t * 8 + 0];
            for (int w = 1; w < 8; w++) {
                const float v = part[t * 8 + w];
                const int ix = ((int *)(part + T * 8))[t * 8 + w];
                if (v > b0 || (v == b0 && ix < i0)) { b0 = v; i0 = ix; }
            }
            const size_t dst = 2 * QZ_TMAX + ((size_t) blockIdx.x * T + t) * 2;
            A.y_part[dst] = b0;
            A.y_part[dst + 1] = __int_as_float(i0 + A.tp_card * A.hrows);
        }
    }
    QZ_PMARK(37);
    qz_grid_barrier(bst, ++kb);
    QZ_PMARK(38);
    const unsigned int htok = ++xs;
    if (blockIdx.x == 0 && tid == 0) {
        const float * bp = A.y_part + 2 * QZ_TMAX;
        for (int t = 0; t < T; t++) {
            float b0 = bp[2 * t];
            int gid = __float_as_int(bp[2 * t + 1]);
            for (int b = 1; b < (int) gridDim.x; b++) {
                const float v = bp[(b * T + t) * 2];
                const int ix = __float_as_int(bp[(b * T + t) * 2 + 1]);
                qz_xfold(b0, gid, v, ix);
            }
            A.y_part[2 * t] = b0;
            A.y_part[2 * t + 1] = __int_as_float(gid);
        }
        QZ_PMARK(39);
#if QZ_NC == 2
        #pragma unroll
        for (int k = 0; k < QZ_NC - 1; k++) {
            for (int t = 0; t < T; t++) {
                QZ_XCK(qz_xck_store(A.tp_card, k + 1, XS_HM_CYC));
                *(float2 *)(A.xhm_px[k] + (size_t)(htok & 1) * QZ_TMAX * 2 + 2 * t) =
                        make_float2(A.y_part[2 * t], A.y_part[2 * t + 1]);
            }
        }
        qz_xflag(A, htok);
        qz_xwait(A, htok);
        for (int t = 0; t < T; t++) {
            float bestv = A.y_part[2 * t];
            int best = __float_as_int(A.y_part[2 * t + 1]);
            #pragma unroll
            for (int k = 0; k < QZ_NC - 1; k++) {
                const float * mh = A.xhm_mine + (size_t) k * 4 * QZ_TMAX + (size_t)(htok & 1) * QZ_TMAX * 2;
                const float pv = __builtin_nontemporal_load(mh + 2 * t);
                const int pi = __float_as_int(__builtin_nontemporal_load(mh + 2 * t + 1));
                qz_xfold(bestv, best, pv, pi);
            }
            A.out_tok[t] = best;
        }
#else
        qz_xhm2(A, htok, (size_t)(htok & 1) * QZ_TMAX * 2, 4 * QZ_TMAX, T, A.y_part, 0, XS_HM_CYC, 0);
        for (int t = 0; t < T; t++) A.out_tok[t] = __float_as_int(A.y_part[2 * t + 1]);
#endif
        int m = 0;
        if (A.verify) {
            while (m < T - 1 && A.out_tok[m] == A.toks[m + 1]) m++;
        } else {
            m = T - 1;
        }
        A.ctl[0] = m + 1;
        A.ctl[1] = A.out_tok[m];
        A.ctl[2] = A.pos + m + 1;
        *A.xseq = xs;
#ifdef QZ_PROF
        if (A.prof) {
            const uint64_t pn_ = __builtin_amdgcn_s_memrealtime();
            A.prof[41] += pn_ - pt;
            A.prof[42] += pn_ - pt0;
            A.prof[43] += 1;
        }
#endif
    }
    #undef QZ_PMARK
}

// MTP draft pass, run right after qz_cycle with no host sync. Catches up over the
// accepted rows, then drafts the next cycle's tokens into ctl[3..].
template <int N> __device__ __forceinline__ void qz_mtp_catchup(
        qz_barrier_state * bst, int & kb, qz_trunk_args & A, int bonus, unsigned int & xs) {
    int ptk[N];
    #pragma unroll
    for (int t = 0; t < N; t++) ptk[t] = t < N - 1 ? A.toks[t + 1] : bonus;
    qz_mtp_pass<N, true>(bst, kb, A, A.mtp, A.pos + 1, ptk, A.h_nextn, QZ_D, N - 1, &A.ctl[3], 0, xs);
}

template <int T>
__global__ void __launch_bounds__(512)
qz_mtp(qz_barrier_state * bst, qz_trunk_args A) {
    int kb = (int) __hip_atomic_load(&bst->gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int xs = 0;
    xs = __hip_atomic_load(A.xseq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const int n_acc = A.ctl[0];
    const int bonus = A.ctl[1];
    if (A.pos == 0) {
        int pzt[T];
        #pragma unroll
        for (int t = 0; t < T; t++) pzt[t] = A.toks[0];
        qz_mtp_pass<T, false>(bst, kb, A, A.mtp, 0, pzt, nullptr, 0, 0, nullptr, 0, xs);
    }
    // catch-up over the accepted prefix only; n_acc comes from ctl[0] and is uniform
    if (n_acc == 1)      qz_mtp_catchup<1>(bst, kb, A, bonus, xs);
    else if (n_acc == 2) qz_mtp_catchup<2>(bst, kb, A, bonus, xs);
    else if (n_acc == 3) { if constexpr (T >= 3) qz_mtp_catchup<3>(bst, kb, A, bonus, xs); }
    else                 { if constexpr (T >= 4) qz_mtp_catchup<4>(bst, kb, A, bonus, xs); }
    int hrow = n_acc - 1;            // hidden row feeding the draft chain
    int tn = T;                      // rows in the next cycle
    if (A.mtp_t > 0 && A.mtp_t < T) tn = A.mtp_t;
    else if (A.mtp_t < 0) {          // -(Tc + 8 * slack)
        const int tc = (-A.mtp_t) & 7, slack = (-A.mtp_t) >> 3;
        tn = n_acc >= tc - slack ? T : T - 1;
    }
    if (A.mtp_t != 0 && blockIdx.x == 0 && threadIdx.x == 0) A.ctl[7] = tn;   // ctl holds 8 ints
    for (int i = 1; i <= tn - 2; i++) {
        qz_grid_barrier(bst, ++kb);   // d_i is stored by the last pass's argmax,
                                      // behind that pass's final barrier
        const int pdt[1] = { A.ctl[2 + i] };
        qz_mtp_pass<1, true>(bst, kb, A, A.mtp, A.pos + n_acc + i, pdt,
                             A.mtp_h + (size_t) hrow * QZ_D, 0, 0, &A.ctl[2 + i + 1], i, xs);
        hrow = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *A.xseq = xs;
}

// ---- Batched MTP drafting for Stage C (mvs_batch.h) ----
// Phase 1: per-stream catch-up WITHOUT lm_head (single N -> tiny, zero spills), saving row N-1's
// shared_head_norm'd int8 activations + scales + post-FFN hidden state for the batched draft kernel.
template <int N>
__global__ void __launch_bounds__(512)
qz_mtp_cu_nh(qz_barrier_state * bst, qz_trunk_args A, const int * ptab,
             unsigned char * save_qv, float * save_qs, float * save_h) {
    int kb = (int) __hip_atomic_load(&bst->gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int xs = __hip_atomic_load(A.xseq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    int ptk[N];
    #pragma unroll
    for (int t = 0; t < N; t++) ptk[t] = A.toks[t];
    qz_mtp_pass<N, false>(bst, kb, A, A.mtp, A.pos + 1, ptk, A.h_nextn, QZ_D, N - 1, nullptr, 0, xs,
                          ptab, save_qv, save_qs, save_h);
    if (blockIdx.x == 0 && threadIdx.x == 0) *A.xseq = xs;
}

// Phase 2: batched greedy lm_head (draft #1) + batched draft #2 + batched draft #3 across M streams
// (M = 2 or 3). Reads lm_head + MTP weights ONCE per step instead of M times; bit-identical to M
// serial calls to qz_mtp_pass<1, true>.
struct qz_mtp_bargs {
    const int * ptab[4];       // per-stream page tables
    int pos[4];                // per-stream pos + na (draft #2 at pos+1, draft #3 at pos+2)
    float * h_in;              // [M][QZ_D] post-FFN hidden state from catch-up (reused between steps)
    unsigned char * qv_in;     // [M][QZ_D] shared_head_norm'd int8 activations from catch-up
    float * qs_in;             // [M][QZ_D/32] scales from catch-up
    int * out_dr;              // [M][3] drafted tokens (written on all cards, read from card 0)
};

template <int M> __device__ __forceinline__ void qz_mtp_head_greedy_m(
        qz_barrier_state * bst, int & kb, qz_trunk_args & A, unsigned int & xs,
        const unsigned char * act_vals, const float * act_scales,
        float * part, int * out_dr, int step, int tid) {
    const int hn = A.hrows;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
    const char * hdv = qz_sptr(A.hd_vals);
    const __half * hds = qz_sptr(A.hd_scal);
    float bv[M];
    int bi[M];
    #pragma unroll
    for (int s = 0; s < M; s++) { bv[s] = -3.4028235e38f; bi[s] = hn - 1; }
    for (int g = blockIdx.x; g * 8 < hn; g += gridDim.x) {
        const int r = g * 8 + wave;
        float v[M];
        qz_gemv_coal16_t<M, QZ_D, 3>(act_vals, act_scales, hdv, hds, hn, r, lane, v);
        if (lane == 0 && r < hn) {
            #pragma unroll
            for (int s = 0; s < M; s++)
                if (v[s] > bv[s] || (v[s] == bv[s] && r < bi[s])) { bv[s] = v[s]; bi[s] = r; }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int s = 0; s < M; s++) {
            part[s * 16 + wave] = bv[s];
            ((int *)(part + s * 16 + 8))[wave] = bi[s];
        }
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < M; s++) {
            float b0 = part[s * 16 + 0];
            int i0 = ((int *)(part + s * 16 + 8))[0];
            for (int w = 1; w < 8; w++) {
                const float v = part[s * 16 + w];
                const int ix = ((int *)(part + s * 16 + 8))[w];
                if (v > b0 || (v == b0 && ix < i0)) { b0 = v; i0 = ix; }
            }
            const int idx = s * (int) gridDim.x + (int) blockIdx.x;
            A.y_part[2 * idx] = b0;
            A.y_part[2 * idx + 1] = __int_as_float(i0 + A.tp_card * A.hrows);
        }
    }
    qz_grid_barrier(bst, ++kb);
    const unsigned int tok = ++xs;
    if (blockIdx.x == 0 && tid == 0) {
        float b0[M];
        int gid[M];
        #pragma unroll
        for (int s = 0; s < M; s++) {
            b0[s] = A.y_part[2 * (s * (int) gridDim.x)];
            gid[s] = __float_as_int(A.y_part[2 * (s * (int) gridDim.x) + 1]);
            for (int b = 1; b < (int) gridDim.x; b++) {
                const int idx = s * (int) gridDim.x + b;
                const float v = A.y_part[2 * idx];
                const int ix = __float_as_int(A.y_part[2 * idx + 1]);
                qz_xfold(b0[s], gid[s], v, ix);
            }
        }
#if QZ_NC == 2
        #pragma unroll
        for (int k = 0; k < QZ_NC - 1; k++) {
            QZ_XCK(qz_xck_store(A.tp_card, k + 1, XS_HM_MTP));
            #pragma unroll
            for (int s = 0; s < M; s++)
                *(float2 *) (A.xhm_px[k] + (size_t)(tok & 1) * QZ_TMAX * 2 + 2 * s) = make_float2(b0[s], __int_as_float(gid[s]));
        }
        qz_xflag(A, tok);
        qz_xwait(A, tok);
        #pragma unroll
        for (int k = 0; k < QZ_NC - 1; k++) {
            const float * mh = A.xhm_mine + (size_t) k * 4 * QZ_TMAX + (size_t)(tok & 1) * QZ_TMAX * 2;
            #pragma unroll
            for (int s = 0; s < M; s++) {
                const float pv = __builtin_nontemporal_load(mh + 2 * s);
                const int pi = __float_as_int(__builtin_nontemporal_load(mh + 2 * s + 1));
                qz_xfold(b0[s], gid[s], pv, pi);
            }
        }
        #pragma unroll
        for (int s = 0; s < M; s++) out_dr[s * 3 + step] = gid[s];
#else
        float r[2 * M];
        #pragma unroll
        for (int s = 0; s < M; s++) { r[2 * s] = b0[s]; r[2 * s + 1] = __int_as_float(gid[s]); }
        qz_xhm2(A, tok, (size_t)(tok & 1) * QZ_TMAX * 2, 4 * QZ_TMAX, M, r, 0, XS_HM_MTP, 0);
        #pragma unroll
        for (int s = 0; s < M; s++) out_dr[s * 3 + step] = __float_as_int(r[2 * s + 1]);
#endif
    }
}

template <int M> __device__ __forceinline__ void qz_mtp_pass_multi(
        qz_barrier_state * bst, int & kb, qz_trunk_args & A, const qz_mtp_w * M_w,
        const int (&p0)[M], const int * const (&ptab)[M], const int (&ptok)[M],
        float * h_buf, int * out_dr, int step, unsigned int & xs) {
    using Gm = qz_geo<>;
    extern __shared__ char lds_raw[];
    unsigned char * act_vals = (unsigned char *) lds_raw;
    float * act_scales = (float *)(lds_raw + (size_t) M * QZ_D);
    float * xn = (float *)(lds_raw + (size_t) M * (QZ_D + (QZ_D / 32) * 4));
    float * red = (float *)(lds_raw + qz_cycle_r0<M>());
    __half * aq = (__half *)(red + 12);
    float * scores = (float *)(aq + QZ_HD);
    float * sml = scores + 32;
    float * part = sml + 4;
    float * fslot = part + 8 * QZ_HD;
    float * rw2 = fslot + M * 64;
    __half * kt = (__half *) lds_raw;
    const qz_trunk_w * W = &M_w->L;
    int tid = threadIdx.x;
    asm volatile ("" : "+v"(tid));
    const int n_u = QZ_D / 32;
    float nwr[QZ_D / 512];

    if ((int) gridDim.x >= 2 * M) {
        if ((int) blockIdx.x < M) {
            const int t = blockIdx.x;
            #pragma unroll
            for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M_w->enorm[tid + 512 * k];
            const int tok = ptok[t];
            unsigned char * ev = A.cat_vals + (size_t) t * 2 * QZ_D;
            float * es = A.cat_scal + (size_t) t * 2 * n_u;
            __syncthreads();
            for (int i = tid; i < QZ_D / 4; i += 512)
                ((int *) ev)[i] = A.emb_vals[(size_t) tok * (QZ_D / 4) + i];
            for (int i = tid; i < n_u; i += 512)
                es[i] = __half2float(A.emb_scal[(size_t) tok * n_u + i]);
            __syncthreads();
            float ss = 0.f;
            for (int i = tid; i < QZ_D; i += 512) {
                const float x = (float) ((signed char) ev[i]) * es[i >> 5];
                xn[i] = x;
                ss += x * x;
            }
            qz_norm_requant_row(xn, nwr, ss, A.eps, ev, es, red, tid);
        } else if ((int) blockIdx.x < 2 * M) {
            const int t = (int) blockIdx.x - M;
            #pragma unroll
            for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M_w->hnorm[tid + 512 * k];
            const float * hr = h_buf + (size_t) t * QZ_D;
            unsigned char * hv = A.cat_vals + (size_t) t * 2 * QZ_D + QZ_D;
            float * hs = A.cat_scal + (size_t) t * 2 * n_u + n_u;
            __syncthreads();
            float ss = 0.f;
            for (int i = tid; i < QZ_D; i += 512) {
                const float x = hr[i];
                xn[i] = x;
                ss += x * x;
            }
            qz_norm_requant_row(xn, nwr, ss, A.eps, hv, hs, red, tid);
        }
    }
    qz_grid_barrier(bst, ++kb);

    {
        unsigned char * cat_lv = (unsigned char *) lds_raw;
        float * cat_ls = (float *)(lds_raw + (size_t) M * 2 * QZ_D);
        __syncthreads();
        for (int i = tid; i < M * 2 * QZ_D / 16; i += 512)
            ((uint4 *) cat_lv)[i] = ((const uint4 *) A.cat_vals)[i];
        for (int i = tid; i < M * 2 * n_u; i += 512)
            cat_ls[i] = A.cat_scal[i];
        __syncthreads();
        qz_gemv_slice_t_c16<M, 2 * QZ_D, 3>(cat_lv, cat_ls, M_w->eh_vals, M_w->eh_scal, QZ_D, A.y_core);
        __syncthreads();
    }
    qz_grid_barrier(bst, ++kb);
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = W->attn_norm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < M; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_core[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
    }

    {
        const int o1 = (Gm::AQ / 8) % gridDim.x;
        const int o2 = ((Gm::AQ + Gm::AKV) / 8) % gridDim.x;
        qz_gemv_slice_t_c16<M, QZ_D, 3>(act_vals, act_scales, W->q_vals, W->q_scal, Gm::AQ, A.y_q);
        qz_gemv_slice_t_c16<M, QZ_D, 3>(act_vals, act_scales, W->k_vals, W->k_scal, Gm::AKV, A.y_k, o1);
        qz_gemv_slice_t_c16<M, QZ_D, 3>(act_vals, act_scales, W->v_vals, W->v_scal, Gm::AKV, A.y_v, o2);
    }
    qz_grid_barrier(bst, ++kb);

    if ((int) gridDim.x >= M * (Gm::HQ + Gm::HKV)) {
        if ((int) blockIdx.x < M * Gm::HQ) {
            const int it = blockIdx.x;
            const int t = it / Gm::HQ, h = it % Gm::HQ;
            qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                              p0[t] + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD)
                A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
            __syncthreads();
        } else if ((int) blockIdx.x < M * (Gm::HQ + Gm::HKV)) {
            const int it = (int) blockIdx.x - M * Gm::HQ;
            const int t = it / Gm::HKV, kh = it % Gm::HKV;
            const int p = p0[t];
            const size_t row = qz_kv_row_at((size_t) ptab[t][p >> 6], p, Gm::HKV, kh);
            qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                              p + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
            if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
            __syncthreads();
        }
    } else {
        for (int it = blockIdx.x; it < M * Gm::HQ; it += gridDim.x) {
            const int t = it / Gm::HQ, h = it % Gm::HQ;
            qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                              p0[t] + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD)
                A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
            __syncthreads();
        }
        for (int it = blockIdx.x; it < M * Gm::HKV; it += gridDim.x) {
            const int t = it / Gm::HKV, kh = it % Gm::HKV;
            const int p = p0[t];
            const size_t row = qz_kv_row_at((size_t) ptab[t][p >> 6], p, Gm::HKV, kh);
            qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                              p + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
            if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
            __syncthreads();
        }
    }
    qz_grid_barrier(bst, ++kb);

    // Per-stream fl9c<1> attention (bit-identical to serial T=1)
    #pragma unroll
    for (int s = 0; s < M; s++) {
        qz_fl9c_flash<1, Gm::HQ, Gm::HKV>(W->kv_k, W->kv_v, A.q_f16 + (size_t) s * Gm::HQ * QZ_HD,
                                          A.pm, A.pl, A.pacc, p0[s], kt, (__half *) part, tid, ptab[s]);
        qz_grid_barrier(bst, ++kb);
        const int ns_act_m = min(FL9_NS, (p0[s] + 1 + FL9_TP - 1) / FL9_TP);
        for (int it = blockIdx.x; it < Gm::HQ; it += gridDim.x) {
            qz_fl9c_reduce<1, Gm::HQ>(A.pm, A.pl, A.pacc, A.y_q + (size_t) s * Gm::AQ + QZ_HD, 2 * QZ_HD,
                                      A.o_preg + (size_t) s * Gm::HQ * QZ_HD,
                                      A.pl_vals + (size_t) s * Gm::G, A.pl_scal + (size_t) s * (Gm::G / 32),
                                      rw2, it, tid, ns_act_m);
        }
        qz_grid_barrier(bst, ++kb);
    }

    qz_xrow_t_c16<M, Gm::G, QZ_TMAX, 3>(bst, kb, A, ++xs, A.pl_vals, A.pl_scal, W->out_vals, W->out_scal,
                                        fslot + M * 64, A.y_core, A.y_core, nullptr, -1, 0, 0, (unsigned char *) lds_raw);
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = W->post_norm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < M; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_core[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
    }

    {
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
        const char * fgv = qz_sptr(W->fg_vals);
        const __half * fgs = qz_sptr(W->fg_scal);
        const char * fuv = qz_sptr(W->fu_vals);
        const __half * fus = qz_sptr(W->fu_scal);
        const int rem = (Gm::FF / 8) % (int) gridDim.x;
        const int b_u = ((int) blockIdx.x + (int) gridDim.x - rem) % (int) gridDim.x;
        for (int g = blockIdx.x; g * 8 < Gm::FF; g += gridDim.x) {
            const int r = g * 8 + wave;
            float ag[M];
            qz_gemv_coal16_t<M, QZ_D, 3>(act_vals, act_scales, fgv, fgs, Gm::FF, r, lane, ag);
            if (lane == 0)
                #pragma unroll
                for (int t = 0; t < M; t++) A.y_g[(size_t) t * Gm::FF + r] = ag[t];
        }
        for (int g = b_u; g * 8 < Gm::FF; g += gridDim.x) {
            const int r = g * 8 + wave;
            float au[M];
            qz_gemv_coal16_t<M, QZ_D, 3>(act_vals, act_scales, fuv, fus, Gm::FF, r, lane, au);
            if (lane == 0)
                #pragma unroll
                for (int t = 0; t < M; t++) A.y_u[(size_t) t * Gm::FF + r] = au[t];
        }
        qz_grid_barrier(bst, ++kb);
        const int hw = tid >> 5, l32 = tid & 31;
        constexpr int NUF = Gm::FF / 32;
        for (int tu = blockIdx.x + hw * gridDim.x; tu < M * NUF; tu += 16 * gridDim.x) {
            const int t = tu / NUF, u = tu % NUF;
            const size_t off = (size_t) t * Gm::FF + u * 32 + l32;
            const float gg = A.y_g[off];
            const float xu = (gg / (1.f + expf(-gg))) * A.y_u[off];
            const float ax = qz_amax32(fabsf(xu));
            const float d = ax / 127.f, id = qz_q8_inv(d);
            A.ffn_q[off] = (unsigned char) qz_q8_code(xu, id);
            if (l32 == 0) A.ffn_sc[(size_t) t * NUF + u] = qz_q8_scale(d);
        }
        qz_grid_barrier(bst, ++kb);
    }
    qz_xrow_t_c16<M, Gm::FF, QZ_TMAX, 3>(bst, kb, A, ++xs, A.ffn_q, A.ffn_sc, W->fd_vals, W->fd_scal,
                                         fslot + M * 64, A.y_core, A.y_core, nullptr, -1, 0, 0, (unsigned char *) lds_raw);

    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M_w->shnorm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < M; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_core[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
        if (blockIdx.x == 0 && step == 1)
            for (int i = tid; i < QZ_D; i += 512) h_buf[(size_t) t * QZ_D + i] = xn[i];
    }
    qz_mtp_head_greedy_m<M>(bst, kb, A, xs, act_vals, act_scales, part, out_dr, step, tid);
}

template <int M>
__global__ void __launch_bounds__(512)
qz_mtp_batch_d(qz_barrier_state * bst, qz_trunk_args A, qz_mtp_bargs B) {
    extern __shared__ char lds_raw[];
    unsigned char * act_vals = (unsigned char *) lds_raw;
    float * act_scales = (float *)(lds_raw + (size_t) M * QZ_D);
    float * red = (float *)(lds_raw + qz_cycle_r0<M>());
    float * part = (float *)((__half *)(red + 12) + QZ_HD) + 36;
    const int tid = threadIdx.x, n_u = QZ_D / 32;
    int kb = (int) __hip_atomic_load(&bst->gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int xs = __hip_atomic_load(A.xseq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

    // Step 0: batched lm_head for draft #1 (M rows from catch-up)
    for (int i = tid; i < M * QZ_D / 16; i += 512) ((uint4 *) act_vals)[i] = ((const uint4 *) B.qv_in)[i];
    for (int i = tid; i < M * n_u; i += 512) act_scales[i] = B.qs_in[i];
    __syncthreads();
    qz_mtp_head_greedy_m<M>(bst, kb, A, xs, act_vals, act_scales, part, B.out_dr, 0, tid);
    qz_grid_barrier(bst, ++kb);

    // Step 1: batched draft #2
    int p0[M], ptok[M];
    const int * ptab[M];
    #pragma unroll
    for (int s = 0; s < M; s++) { p0[s] = B.pos[s] + 1; ptab[s] = B.ptab[s]; ptok[s] = B.out_dr[s * 3 + 0]; }
    qz_mtp_pass_multi<M>(bst, kb, A, A.mtp, p0, ptab, ptok, B.h_in, B.out_dr, 1, xs);
    qz_grid_barrier(bst, ++kb);

    // Step 2: batched draft #3
    #pragma unroll
    for (int s = 0; s < M; s++) { p0[s] = B.pos[s] + 2; ptok[s] = B.out_dr[s * 3 + 1]; }
    qz_mtp_pass_multi<M>(bst, kb, A, A.mtp, p0, ptab, ptok, B.h_in, B.out_dr, 2, xs);
    if (blockIdx.x == 0 && tid == 0) *A.xseq = xs;
}
