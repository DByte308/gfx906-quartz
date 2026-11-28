// T-row cycle kernel. One persistent launch runs T rows through the trunk and the head
// and verifies on device. The recurrent state commits lazily through a replay ring.
#pragma once
#include "flash9c.h"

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
template <int T, int CAP = QZ_TMAX, int TR = QZ_TMAX> __device__ __forceinline__ void qz_dn_rows(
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
    float s[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) s[i] = st[i * QZ_S];
    for (int b = 0; b < nr; b++) {
        const float dec = L->dec[b], beta_h = L->beta[b];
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

#include "rowops.h"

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
template <int T> static size_t qz_cycle_smem() {
    // Adds the fl9c reduce state (rw2, 64 floats). The TP2 push stage starts at the
    // same place and runs QZ_XSTAGE_BYTES past the end; the launch adds that much.
    return qz_cycle_r0<T>() + 12 * 4 + (size_t) QZ_HD * 2 + 36 * 4 + (size_t) 8 * QZ_HD * 4 + (size_t) T * 64 * 4 + 64 * 4;
}

// One MTP block pass over T rows at positions p0 + t, with token ptok[t] and hidden
// ph + t * ph_str. HEAD runs the lm_head and folds row am_row's argmax into *am_out.
template <int T, bool HEAD>
__device__ __forceinline__ void qz_mtp_pass(
        qz_barrier_state * bst, int & kb, qz_trunk_args & A, const qz_mtp_w * M,
        int p0, const int (&ptok)[T], const float * ph, int ph_str,
        int am_row, int * am_out, unsigned int & xs) {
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

    // eh_proj input: block 0 requants [enorm(embed) | hnorm(h)] per row into a gmem
    // concat plane, which is too big for LDS.
    if (blockIdx.x == 0) {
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

    // inpSA = eh_proj @ concat, then the attn_norm planes per row.
    qz_gemv_slice_t<T>(A.cat_vals, A.cat_scal, 2 * QZ_D, M->eh_vals, M->eh_scal, QZ_D, A.y_g);
    qz_grid_barrier(bst, ++kb);
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = W->attn_norm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < T; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_g[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
    }

    // Projections, then q/k norm and rope at p0 + t, then the arena rows.
    qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->q_vals, W->q_scal, Gm::AQ, A.y_q);
    qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->k_vals, W->k_scal, Gm::AKV, A.y_k, (Gm::AQ / 32) % 60);
    qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->v_vals, W->v_scal, Gm::AKV, A.y_v, ((Gm::AQ + Gm::AKV) / 32) % 60);
    qz_grid_barrier(bst, ++kb);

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
        const size_t row = qz_kv_row(p, Gm::HKV, kh);
        qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                          p + A.rope_shift, A.eps, aq, red, tid);
        if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
        if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
        __syncthreads();
    }
    qz_grid_barrier(bst, ++kb);

    // fl9c attention: split-K, FL9_NS partials per (row, head), rows causal to p0 + t.
    {
        qz_fl9c_flash<T, Gm::HQ, Gm::HKV>(W->kv_k, W->kv_v, A.q_f16, A.pm, A.pl, A.pacc, p0,
                                          kt, (__half *) part, tid);
        qz_grid_barrier(bst, ++kb);
        // Per (row, head) merge, gate, requant.
        const int ns_act_m = (T == 1) ? min(FL9_NS, (p0 + 1 + FL9_TP - 1) / FL9_TP) : FL9_NS;
        for (int it = blockIdx.x; it < T * Gm::HQ; it += gridDim.x) {
            const int t = it / Gm::HQ;
            qz_fl9c_reduce<T, Gm::HQ>(A.pm, A.pl, A.pacc, A.y_q + (size_t) t * Gm::AQ + QZ_HD, 2 * QZ_HD,
                                      A.o_preg + (size_t) t * Gm::HQ * QZ_HD,
                                      A.pl_vals + (size_t) t * Gm::G, A.pl_scal + (size_t) t * (Gm::G / 32),
                                      rw2, it, tid, ns_act_m);
        }
        qz_grid_barrier(bst, ++kb);
    }

    // attn_output GEMV, then h = inpSA + core out, then the post norm planes. Block 0
    // keeps the row.
    qz_xrow_t<T, QZ_TMAX>(bst, kb, A, ++xs, A.pl_vals, A.pl_scal, Gm::G, W->out_vals, W->out_scal, fslot + T * 64, A.y_core, (unsigned char *) lds_raw);
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = W->post_norm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < T; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_g[(size_t) t * QZ_D + i] + A.y_core[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
            if (blockIdx.x == 0) A.y_u[(size_t) t * QZ_D + i] = x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
    }

    // Fused ffn gate/up and down GEMV, as in the trunk phases.
    qz_gemv_ffn_fused_t<T>(act_vals, act_scales, QZ_D, W->fg_vals, W->fg_scal, W->fu_vals, W->fu_scal,
                           Gm::FF, A.ffn_q, A.ffn_sc, fslot);
    qz_grid_barrier(bst, ++kb);
    qz_xrow_t<T, QZ_TMAX>(bst, kb, A, ++xs, A.ffn_q, A.ffn_sc, Gm::FF, W->fd_vals, W->fd_scal, fslot + T * 64, A.y_ffn, (unsigned char *) lds_raw);

    // Head input: out = h + ffn out through shared_head_norm. The normed row is the
    // next draft step's hidden; block 0 keeps it in mtp_h.
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = M->shnorm[tid + 512 * k];
    #pragma unroll
    for (int t = 0; t < T; t++) {
        float ss = 0.f;
        __syncthreads();
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = A.y_u[(size_t) t * QZ_D + i] + A.y_ffn[(size_t) t * QZ_D + i];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, act_vals + (size_t) t * QZ_D,
                            act_scales + (size_t) t * n_u, red, tid);
        if (blockIdx.x == 0)
            for (int i = tid; i < QZ_D; i += 512) A.mtp_h[(size_t) t * QZ_D + i] = xn[i];
    }

    if (HEAD) {
        // Only row am_row produces a draft. The head GEMV streams the same weights for
        // one row as for T, so score just that row.
        const int hn = A.hrows;
        qz_gemv_slice_t<1>(act_vals + (size_t) am_row * QZ_D, act_scales + (size_t) am_row * n_u,
                           QZ_D, A.hd_vals, A.hd_scal, hn, A.mtp_yhead);
        qz_grid_barrier(bst, ++kb);
        if (blockIdx.x == 0) {
            const float * yh = A.mtp_yhead;
            float bv = -3.4028235e38f;
            int bi = hn - 1;
            for (int r = tid; r < hn; r += 512) {
                const float v = yh[r];
                if (v > bv) { bv = v; bi = r; }
            }
            part[tid] = bv;
            ((int *)(part + 512))[tid] = bi;
            __syncthreads();
            if (tid == 0) {
                float b0 = part[0];
                int i0 = ((int *)(part + 512))[0];
                for (int t2 = 1; t2 < 512; t2++) {
                    const float v = part[t2];
                    const int ix = ((int *)(part + 512))[t2];
                    if (v > b0 || (v == b0 && ix < i0)) { b0 = v; i0 = ix; }
                }
                // Merge with the peers' shares: one pair, block 0 alone.
                const unsigned int tok = xs + 1;
                const int gid = i0 + A.tp_card * A.hrows;
#if QZ_NC == 2
                #pragma unroll
                for (int k = 0; k < QZ_NC - 1; k++) {
                    QZ_XCK(qz_xck_store(A.tp_card, k + 1, XS_HM_MTP));
                    *(float2 *) (A.xhm_px[k] + (size_t)(tok & 1) * QZ_TMAX * 2) = make_float2(b0, __int_as_float(gid));
                }
                qz_xflag(A, tok);
                qz_xwait(A, tok);
                int best = gid;
                float bestv = b0;
                #pragma unroll
                for (int k = 0; k < QZ_NC - 1; k++) {
                    const float * mh = A.xhm_mine + (size_t) k * 4 * QZ_TMAX + (size_t)(tok & 1) * QZ_TMAX * 2;
                    const float pv = __builtin_nontemporal_load(mh);
                    const int pi = __float_as_int(__builtin_nontemporal_load(mh + 1));
                    qz_xfold(bestv, best, pv, pi);
                }
                *am_out = best;
#else
                // two hops (qz_xhm2): the pair partner, then the cross partner
                float r[2] = {b0, __int_as_float(gid)};
                qz_xhm2(A, tok, (size_t)(tok & 1) * QZ_TMAX * 2, 4 * QZ_TMAX, 1, r, 0, XS_HM_MTP, 0);
                *am_out = __float_as_int(r[1]);
#endif
            }
        }
        xs++;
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
    int kb = 0;
    if constexpr (T == 1)
        kb = (int) __hip_atomic_load(&bst->gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int xs = 0;
    xs = __hip_atomic_load(A.xseq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if constexpr (T == 1) {
        if (blockIdx.x == 0 && tid_k < 2 * Gm::HV) ((unsigned int *)(A.y_part + 64))[tid_k] = 0u;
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
        // DSpine features: the residual entering layers 2, 17, 32, 47 and 62
        const int fq = !A.fcap ? -1 : il == 2 ? 0 : il == 17 ? 1 : il == 32 ? 2 : il == 47 ? 3 : il == 62 ? 4 : -1;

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
            for (int t = 0; t < T; t++) {
                unsigned char * qv = act_vals + (size_t) t * QZ_D;
                float * qs = act_scales + (size_t) t * n_u;
                float ss = 0.f;
                __syncthreads();
                if (il > 0) {
                    // all loads first: the xin store may alias them and serialize load ->
                    // store -> load. Same sum order.
                    float xr[QZ_D / 512];
                    #pragma unroll
                    for (int k = 0; k < QZ_D / 512; k++) {
                        const int i = tid + 512 * k;
                        xr[k] = xprev[(size_t) t * QZ_D + i] + A.y_ffn[(size_t) t * QZ_D + i];
                    }
                    #pragma unroll
                    for (int k = 0; k < QZ_D / 512; k++) {
                        const int i = tid + 512 * k;
                        xn[i] = xr[k];
                        // explicit fma keeps the rolled loop's v_fmac order
                        ss = fmaf(xr[k], xr[k], ss);
                        if (blockIdx.x == 0) xin[(size_t) t * QZ_D + i] = xr[k];
                        if (fq >= 0 && blockIdx.x == 1)
                            A.fcap[((size_t) fq * A.fcap_cap + (A.pos + t) % A.fcap_cap) * QZ_D + i] = xr[k];
                    }
                } else {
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
                }
                qz_norm_requant_slice<QZ_D>(xn, W->attn_norm, ss, A.eps, A.nq_vals + (size_t) t * QZ_D,
                                      A.nq_scal + (size_t) t * n_u, red, tid);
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
                qz_gemv_qkv_conv_t<T>(act_vals, act_scales, QZ_D, W->qkv_vals, W->qkv_scal, Gm::CCH,
                                      rcur + Gm::RING_QKV, W->conv_state, W->conv1d, rcur + Gm::RING_CONV,
                                      rprev + Gm::RING_QKV, n_rep);
                QZ_PMARK(6);
                qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->gat_vals, W->gat_scal, Gm::G, A.y_gate, (Gm::CCH / 32) % 60);
                QZ_PMARK(7);
                qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->bet_vals, W->bet_scal, Gm::HV, rcur + Gm::RING_BETA, ((Gm::CCH + Gm::G) / 32) % 60);
                qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->alp_vals, W->alp_scal, Gm::HV, rcur + Gm::RING_ALPH, ((Gm::CCH + Gm::G) / 32 + 2) % 60);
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
                qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->q_vals, W->q_scal, Gm::AQ, A.y_q);
                QZ_PMARK(10);
                qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->k_vals, W->k_scal, Gm::AKV, A.y_k, (Gm::AQ / 32) % 60);
                qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, W->v_vals, W->v_scal, Gm::AKV, A.y_v, ((Gm::AQ + Gm::AKV) / 32) % 60);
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
                if (blockIdx.x < Gm::HV) {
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
                for (int it = blockIdx.x; it < T * Gm::HQ; it += gridDim.x) {
                    const int t = it / Gm::HQ, h = it % Gm::HQ;
                    qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                                      A.pos + t + A.rope_shift, A.eps, aq, red, tid);
                    if (tid < QZ_HD)   // dims 0..63 roped, 64..255 pass through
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
            const int ns_act = (T == 1) ? min(FL9_NS, (A.pos + 1 + FL9_TP - 1) / FL9_TP) : FL9_NS;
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
            qz_xrow_t<T, QZ_TMAX>(bst, kb, A, ++xs, A.pl_vals, A.pl_scal, Gm::G, W->out_vals, W->out_scal, fslot + T * 64, A.y_core, (unsigned char *) lds_raw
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
            // T <= 3 prefetches the next row's y_core; that is slower at T = 4.
            constexpr bool PF = T <= 3;
            float gb[QZ_D / 512];
            if constexpr (PF)
                #pragma unroll
                for (int k = 0; k < QZ_D / 512; k++) gb[k] = A.y_core[tid + 512 * k];
            for (int t = 0; t < T; t++) {
                float ss = 0.f;
                __syncthreads();
                float xr[QZ_D / 512];
                if constexpr (PF) {
                    #pragma unroll
                    for (int k = 0; k < QZ_D / 512; k++) xr[k] = xin[(size_t) t * QZ_D + tid + 512 * k] + gb[k];
                    if (t + 1 < T)
                        #pragma unroll
                        for (int k = 0; k < QZ_D / 512; k++) gb[k] = A.y_core[(size_t)(t + 1) * QZ_D + tid + 512 * k];
                } else {
                    #pragma unroll
                    for (int k = 0; k < QZ_D / 512; k++)
                        xr[k] = xin[(size_t) t * QZ_D + tid + 512 * k] + A.y_core[(size_t) t * QZ_D + tid + 512 * k];
                }
                #pragma unroll
                for (int k = 0; k < QZ_D / 512; k++) {
                    xn[tid + 512 * k] = xr[k];
                    ss = fmaf(xr[k], xr[k], ss);   // as the rolled loop's v_fmac
                }
                qz_norm_requant_slice<QZ_D>(xn, W->post_norm, ss, A.eps, A.nq_vals + (size_t) t * QZ_D,
                                      A.nq_scal + (size_t) t * n_u, red, tid);
            }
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
            qz_gemv_ffn_fused_t<T>(act_vals, act_scales, QZ_D, W->fg_vals, W->fg_scal, W->fu_vals, W->fu_scal,
                                   Gm::FF, A.ffn_q, A.ffn_sc, fslot);
            QZ_PMARK(29);
            qz_grid_barrier(bst, ++kb);
            QZ_PMARK(30);

            // The FFN residual is h, so promote the x rows in place, spread over the grid.
            for (int i = blockIdx.x * 512 + tid; i < T * QZ_D; i += gridDim.x * 512)
                xin[i] = xin[i] + A.y_core[i];

            // Phase J: ffn down GEMV.
            qz_xrow_t<T, QZ_TMAX>(bst, kb, A, ++xs, A.ffn_q, A.ffn_sc, Gm::FF, W->fd_vals, W->fd_scal, fslot + T * 64, A.y_ffn, (unsigned char *) lds_raw
#ifdef QZ_PROF
                , A.prof, &pt, 31
#endif
                );
        }
    }

    // Head: per row, x_out = h + ffn out, then out_norm and the planes.
    {
        float * xlast = (T == 1) ? A.x_rows + (size_t)((A.n_layer - 1) & 1) * QZ_D
                                 : A.x_rows + (size_t)(A.n_layer & 1) * T * QZ_D;
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) nwr[k] = A.out_norm[tid + 512 * k];
        for (int t = 0; t < T; t++) {
            float ss = 0.f;
            __syncthreads();
            ss = qz_res_row(xlast + (size_t) t * QZ_D, (T == 1) ? nullptr : A.y_ffn + (size_t) t * QZ_D, xn, nullptr, tid);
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
    qz_gemv_slice_t<T>(act_vals, act_scales, QZ_D, A.hd_vals, A.hd_scal, hn, A.y_head);
    QZ_PMARK(37);
    qz_grid_barrier(bst, ++kb);
    QZ_PMARK(38);
    const unsigned int htok = ++xs;

    // Argmax per row: block t folds row t.
    if (blockIdx.x < T) {
        const float * yh = A.y_head + (size_t) blockIdx.x * hn;
        float bv = -3.4028235e38f;
        int bi = hn - 1;
        for (int r = tid; r < hn; r += 512) {
            const float v = yh[r];
            if (v > bv) { bv = v; bi = r; }
        }
        part[tid] = bv;
        ((int *)(part + 512))[tid] = bi;
        __syncthreads();
        if (tid == 0) {
            float b0 = part[0];
            int i0 = ((int *)(part + 512))[0];
            for (int t2 = 1; t2 < 512; t2++) {
                const float v = part[t2];
                const int ix = ((int *)(part + 512))[t2];
                if (v > b0 || (v == b0 && ix < i0)) { b0 = v; i0 = ix; }
            }
            // own pair to y_part, where block 0 merges, and the same pair to the peers
            const int gid = i0 + A.tp_card * A.hrows;
            A.y_part[2 * blockIdx.x] = b0;
            A.y_part[2 * blockIdx.x + 1] = __int_as_float(gid);
#if QZ_NC == 2
            #pragma unroll
            for (int k = 0; k < QZ_NC - 1; k++) {
                QZ_XCK(qz_xck_store(A.tp_card, k + 1, XS_HM_CYC));
                *(float2 *)(A.xhm_px[k] + (size_t)(htok & 1) * QZ_TMAX * 2 + 2 * blockIdx.x) = make_float2(b0, __int_as_float(gid));
            }
#else       // hop 1 of qz_xhm2: the pair partner only
            QZ_XCK(qz_xck_store(A.tp_card, qz_xkpair(A), XS_HM_CYC));
            *(float2 *)(qz_xhm_pair_px(A) + (size_t)(htok & 1) * QZ_TMAX * 2 + 2 * blockIdx.x) = make_float2(b0, __int_as_float(gid));
#endif
            __threadfence_system();
            QZ_XCK(qz_xck_end(A.tp_card));
        }
    }
    QZ_PMARK(39);
    // Greedy verify: accept rows while row t's argmax equals row t+1's draft. The next
    // cycle resumes at the bonus token.
    qz_grid_barrier(bst, ++kb);
    QZ_PMARK(40);
    if (blockIdx.x == 0 && tid == 0) {
#if QZ_NC == 2
        qz_xflag(A, htok);
        qz_xwait(A, htok);
        for (int t = 0; t < T; t++) {
            float bestv = __builtin_nontemporal_load(A.y_part + 2 * t);
            int best = __float_as_int(__builtin_nontemporal_load(A.y_part + 2 * t + 1));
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
        // rows' own pairs in y_part, merged in place over the two hops
        qz_xhm2(A, htok, (size_t)(htok & 1) * QZ_TMAX * 2, 4 * QZ_TMAX, T, A.y_part, 0, XS_HM_CYC, 1);
        for (int t = 0; t < T; t++) A.out_tok[t] = __float_as_int(A.y_part[2 * t + 1]);
#endif
    }
    if (blockIdx.x == 0 && tid == 0) {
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
    qz_mtp_pass<N, true>(bst, kb, A, A.mtp, A.pos + 1, ptk, A.h_nextn, QZ_D, N - 1, &A.ctl[3], xs);
}

template <int T>
__global__ void __launch_bounds__(512)
qz_mtp(qz_barrier_state * bst, qz_trunk_args A) {
    int kb = 0;
    unsigned int xs = 0;
    xs = __hip_atomic_load(A.xseq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const int n_acc = A.ctl[0];
    const int bonus = A.ctl[1];
    if (A.pos == 0) {
        int pzt[T];
        #pragma unroll
        for (int t = 0; t < T; t++) pzt[t] = A.toks[0];
        qz_mtp_pass<T, false>(bst, kb, A, A.mtp, 0, pzt, nullptr, 0, 0, nullptr, xs);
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
                             A.mtp_h + (size_t) hrow * QZ_D, 0, 0, &A.ctl[2 + i + 1], xs);
        hrow = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *A.xseq = xs;
}
