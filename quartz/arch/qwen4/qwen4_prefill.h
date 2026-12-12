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
//   - attention: HD 256 tiled flash attention over f16 KV rows, with QSA for long rows;
//   - the TP2 sums: each card's partial copied to the peer (qz_xcopy), added in card order.
// Included inside namespace q40 after qwen4_cycle.h.
#pragma once

constexpr int P4_NP = P4_M * NE_USED;
constexpr int QZ_PF_VMAX_ROUNDS = 64;   // chunk_verify's rounds (512 rows at most)         // (row, expert) pairs per chunk
constexpr int P4_FL = FFE / Q4_TP, P4_FSL = FFS / Q4_TP;
constexpr int P4_NQ = QR_CCHL + QR_HVL * SS;  // the GDN qkvz rows per card

// A request's images (as qwen35's qz_mm_view): the encoded rows and the prompt's
// per-row data, on each card. irow[m] is the image row prompt position m reads (-1
// for a token); rope3[3m..] its M-RoPE (t, y, x). Every kernel keeps its text-only
// arithmetic when the view is null or the row is a token, so text-only stays bit-identical.
struct q4_mm_view {
    const float * rows[2] = {};   // the request's image rows, D floats each, per card
    const int * irow[2] = {};     // [n_pos] image row per prompt position, -1 for a token
    const int * rope3[2] = {};    // [n_pos] (t, y, x) per prompt position
    int n_pos = 0;                // the prompt's length
    int shift = 0;                // decode rope shift: position q >= n_pos ropes at q + shift
};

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
// Token embeddings. With irow (per prompt position, absolute), a row whose irow is >= 0
// takes the image row's D floats into every stream, as llama.cpp repeats the projector
// output over the hyper-connection streams ("hc_init").
__global__ void __launch_bounds__(256) k4_embed(const int * tok, const int8_t * ev, const __half * es, int64_t ld, float * R,
                                                int p0 = 0, const int * irow = nullptr, const float * img = nullptr) {
    const int row = blockIdx.x, m = p0 + row;
    if (irow && irow[m] >= 0) {
        const float * ir = img + (size_t) irow[m] * D;
        for (int d = threadIdx.x; d < D; d += 256) {
            const float v = ir[d];
            #pragma unroll
            for (int s = 0; s < HC; s++) R[(size_t) row * HCD + s * D + d] = v;
        }
        return;
    }
    const int id = tok[row];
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

// ---- Fused hc_di (K=8192, N=260) + lo: 32-row x 128-token tiles (NN=2, 144 blocks -> 2.4/CU,
// 2x ALU-to-LDS ratio, zero spills), quantizing silu(li / 4) straight into P256 and writing INJ ----
__global__ void __launch_bounds__(256, 2) k4_hc_di_lo(
        const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
        const char * __restrict__ W, const __half * __restrict__ sw, int ldw, int K, int N, int m,
        int8_t * __restrict__ Qo, float * __restrict__ Qs, float * __restrict__ inj) {
    __shared__ pf_u32x4 sWlo[32][4], sWhi[32][4];
    __shared__ unsigned short sWd[4][32];
    __shared__ union {
        struct { pf_xrow x[128]; float xd[128][5]; } g;
        float a[64][33];
    } su;
    const int t = threadIdx.x, tx = t & 63, ty = t >> 6;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int row0 = bx * 32, tok0 = by * 128, nkb = K / 32;
    const bool wok = t < 128;
    const unsigned wrow = (unsigned) min(row0 + (t >> 2), N - 1);
    const unsigned w_off = wrow * (unsigned) ldw + (t & 3) * 32u;
    const unsigned wd_off = wrow * (unsigned) nkb + (t & 3);
    unsigned x_off[2], xd_off[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const int e = t + 256 * i;
        x_off[i] = (unsigned) (tok0 + (e >> 2)) * 128u + (e & 3) * 32u;
        xd_off[i] = (unsigned) (tok0 + (e >> 2)) * 4u + (e & 3);
    }
    pf_u32x4 pwlo, pwhi, pxlo[2], pxhi[2];
    unsigned short pwd;
    float pxd[2];
    auto prefetch = [&](int sb0) {
        if (wok) {
            const pf_u32x4 * ws = (const pf_u32x4 *) (W + w_off + (unsigned) sb0 * 32u);
            pwlo = ws[0]; pwhi = ws[1];
            pwd = ((const unsigned short *) sw)[wd_off + (unsigned) sb0];
        }
        const unsigned grp = (unsigned) (sb0 / 4) * (unsigned) Mp;
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const pf_u32x4 * xs = (const pf_u32x4 *) (Ag + grp * 128u + x_off[i]);
            pxlo[i] = xs[0]; pxhi[i] = xs[1];
            pxd[i] = sag[grp * 4u + xd_off[i]];
        }
    };
    auto store = [&]() {
        if (wok) {
            sWlo[t >> 2][t & 3] = pwlo; sWhi[t >> 2][t & 3] = pwhi;
            sWd[t & 3][t >> 2] = pwd;
        }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            const int e = t + 256 * i;
            su.g.x[e >> 2].q[e & 3][0] = pxlo[i]; su.g.x[e >> 2].q[e & 3][1] = pxhi[i];
            su.g.xd[e >> 2][e & 3] = pxd[i];
        }
    };
    float acc[8][2] = {};
    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
            int xq[2][8];
            float dx[2];
            #pragma unroll
            for (int n = 0; n < 2; n++) {
                const pf_u32x4 q0 = su.g.x[tx + 64 * n].q[kk][0], q1 = su.g.x[tx + 64 * n].q[kk][1];
                xq[n][0] = q0.x; xq[n][1] = q0.y; xq[n][2] = q0.z; xq[n][3] = q0.w;
                xq[n][4] = q1.x; xq[n][5] = q1.y; xq[n][6] = q1.z; xq[n][7] = q1.w;
                dx[n] = su.g.xd[tx + 64 * n][kk];
            }
            const int rb = ty * 8;
            const pf_u32x4 dh4 = *(const pf_u32x4 *) &sWd[kk][rb];
            pf_u32x4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const pf_u32x4 lo = wlo, hi = whi;
                if (r + 1 < 8) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                const unsigned dw32 = r < 2 ? dh4.x : r < 4 ? dh4.y : r < 6 ? dh4.z : dh4.w;
                const float d = __half2float(__ushort_as_half((unsigned short) ((r & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
                #pragma unroll
                for (int n = 0; n < 2; n++) {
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
    if (bx == 8) {
        if (ty == 0) {
            #pragma unroll
            for (int n = 0; n < 2; n++) {
                const int row = tok0 + 64 * n + tx;
                if (row < m) {
                    #pragma unroll
                    for (int r = 0; r < HC; r++) inj[row * HC + r] = acc[r][n] * (1.f / HC);
                }
            }
        }
        return;
    }
    const int lane32 = t & 31, wg = t >> 5;
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        #pragma unroll
        for (int r = 0; r < 8; r++) su.a[tx][ty * 8 + r] = acc[r][n];
        __syncthreads();
        for (int tr = wg; tr < 64; tr += 8) {
            const int row = tok0 + 64 * n + tr;
            if (row < m) {
                const float v = qr_silu(su.a[tr][lane32] * (1.f / HC));
                pf_quant_unit(v, row0 + lane32, row, Mp, Qo, Qs, lane32);
            }
        }
        __syncthreads();
    }
}

// Finer 32-row x 32-token tile for small/medium prefill chunks (m <= 640):
// 4x more threadblocks on 60 CUs, ~9.5 KB LDS, <=64 VGPRs (16 waves/CU), 0-ULP bit-identical!
__global__ void __launch_bounds__(128, 3) k4_hc_di_lo_t32(
        const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
        const char * __restrict__ W, const __half * __restrict__ sw, int ldw, int K, int N, int m,
        int8_t * __restrict__ Qo, float * __restrict__ Qs, float * __restrict__ inj) {
    __shared__ pf_u32x4 sWlo[32][4], sWhi[32][4];
    __shared__ unsigned short sWd[4][32];
    __shared__ union {
        struct { pf_xrow x[32]; float xd[32][5]; } g;
        float a[32][33];
    } su;
    const int t = threadIdx.x, tx = t & 31, ty = t >> 5;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int row0 = bx * 32, tok0 = by * 32, nkb = K / 32;
    const unsigned wrow = (unsigned) min(row0 + (t >> 2), N - 1);
    const unsigned w_off = wrow * (unsigned) ldw + (t & 3) * 32u;
    const unsigned wd_off = wrow * (unsigned) nkb + (t & 3);
    const unsigned x_off = (unsigned) (tok0 + (t >> 2)) * 128u + (t & 3) * 32u;
    const unsigned xd_off = (unsigned) (tok0 + (t >> 2)) * 4u + (t & 3);
    pf_u32x4 pwlo, pwhi, pxlo, pxhi;
    unsigned short pwd;
    float pxd;
    auto prefetch = [&](int sb0) {
        const pf_u32x4 * ws = (const pf_u32x4 *) (W + w_off + (unsigned) sb0 * 32u);
        pwlo = ws[0]; pwhi = ws[1];
        pwd = ((const unsigned short *) sw)[wd_off + (unsigned) sb0];
        const unsigned grp = (unsigned) (sb0 / 4) * (unsigned) Mp;
        const pf_u32x4 * xs = (const pf_u32x4 *) (Ag + grp * 128u + x_off);
        pxlo = xs[0]; pxhi = xs[1];
        pxd = sag[grp * 4u + xd_off];
    };
    auto store = [&]() {
        sWlo[t >> 2][t & 3] = pwlo; sWhi[t >> 2][t & 3] = pwhi;
        sWd[t & 3][t >> 2] = pwd;
        su.g.x[t >> 2].q[t & 3][0] = pxlo; su.g.x[t >> 2].q[t & 3][1] = pxhi;
        su.g.xd[t >> 2][t & 3] = pxd;
    };
    float acc[8] = {};
    prefetch(0);
    const bool do_comp = (bx < 8) || (ty == 0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);
        if (do_comp) {
            #pragma unroll 1
            for (int kk = 0; kk < 4; kk++) {
                const pf_u32x4 q0 = su.g.x[tx].q[kk][0], q1 = su.g.x[tx].q[kk][1];
                const float dx = su.g.xd[tx][kk];
                const int rb = ty * 8;
                const pf_u32x4 dh4 = *(const pf_u32x4 *) &sWd[kk][rb];
                pf_u32x4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    const pf_u32x4 lo = wlo, hi = whi;
                    if (r + 1 < 8) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                    const unsigned dw32 = r < 2 ? dh4.x : r < 4 ? dh4.y : r < 6 ? dh4.z : dh4.w;
                    const float d = __half2float(__ushort_as_half((unsigned short) ((r & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
                    int isum = 0;
                    isum = __builtin_amdgcn_sdot4((int) q0.x, (int) lo.x, isum, false);
                    isum = __builtin_amdgcn_sdot4((int) q0.y, (int) lo.y, isum, false);
                    isum = __builtin_amdgcn_sdot4((int) q0.z, (int) lo.z, isum, false);
                    isum = __builtin_amdgcn_sdot4((int) q0.w, (int) lo.w, isum, false);
                    isum = __builtin_amdgcn_sdot4((int) q1.x, (int) hi.x, isum, false);
                    isum = __builtin_amdgcn_sdot4((int) q1.y, (int) hi.y, isum, false);
                    isum = __builtin_amdgcn_sdot4((int) q1.z, (int) hi.z, isum, false);
                    isum = __builtin_amdgcn_sdot4((int) q1.w, (int) hi.w, isum, false);
                    acc[r] = __builtin_fmaf((float) isum, dx * d, acc[r]);
                }
            }
        }
        __syncthreads();
    }
    if (bx == 8) {
        if (ty == 0) {
            const int row = tok0 + tx;
            if (row < m) {
                #pragma unroll
                for (int r = 0; r < HC; r++) inj[row * HC + r] = acc[r] * (1.f / HC);
            }
        }
        return;
    }
    #pragma unroll
    for (int r = 0; r < 8; r++) su.a[tx][ty * 8 + r] = acc[r];
    __syncthreads();
    const int lane32 = t & 31, wg = t >> 5;
    for (int tr = wg; tr < 32; tr += 4) {
        const int row = tok0 + tr;
        if (row < m) {
            const float v = qr_silu(su.a[tr][lane32] * (1.f / HC));
            pf_quant_unit(v, row0 + lane32, row, Mp, Qo, Qs, lane32);
        }
    }
}

// ---- Fused hc_up (K=256, N=8192) + mixed: 32 dims x 128 tokens (NN=2, 1024 blocks,
// acc[8][2] -> ZERO spills!, 16 Y-blocks, 1 Q8 block per tile, all 4 streams in one launch!) ----
__global__ void __launch_bounds__(256, 2) k4_hc_up_mixed(
        const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
        const char * __restrict__ W, const __half * __restrict__ sw, int ldw,
        const float * __restrict__ R, const float * __restrict__ inv, const float * __restrict__ nw,
        int m, float * __restrict__ mix, int8_t * __restrict__ Qo, float * __restrict__ Qs) {
    __shared__ pf_u32x4 sWlo[32][4], sWhi[32][4];
    __shared__ unsigned short sWd[4][32];
    __shared__ union {
        struct { pf_xrow x[128]; float xd[128][5]; } g;
        float e[64][36];
    } su;
    const int t = threadIdx.x, tx = t & 63, ty = t >> 6;
    const int d0 = blockIdx.x * 32, tok0 = blockIdx.y * 128;
    const bool wok = t < 128;
    const int wr_i = t >> 2, wk_i = t & 3;
    const int gr = t >> 3, gc = (t & 7) << 2;  // 32 rows x 8 float4s (= 32 floats) -> 2 passes for 64 rows
    const int l8 = t & 7;
    unsigned x_off[2], xd_off[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const int e = t + 256 * i;
        x_off[i] = (unsigned) (tok0 + (e >> 2)) * 128u + (e & 3) * 32u;
        xd_off[i] = (unsigned) (tok0 + (e >> 2)) * 4u + (e & 3);
    }
    float4 mv[4] = { make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f),
                     make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f) };
    #pragma unroll 1
    for (int c = 0; c < HC; c++) {
        const int64_t crow = (int64_t) c * D + d0 + wr_i;
        const char * wp = W + crow * ldw + wk_i * 32;
        const __half * wsp = sw + crow * 8 + wk_i;
        float acc[8][2] = {};
        #pragma unroll 1
        for (int g = 0; g < 2; g++) {
            if (wok) {
                const pf_u32x4 * ws = (const pf_u32x4 *) (wp + g * 128);
                sWlo[wr_i][wk_i] = ws[0]; sWhi[wr_i][wk_i] = ws[1];
                sWd[wk_i][wr_i] = ((const unsigned short *) wsp)[g * 4];
            }
            const unsigned grp = (unsigned) g * (unsigned) Mp;
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                const int e = t + 256 * i;
                const pf_u32x4 * xs = (const pf_u32x4 *) (Ag + grp * 128u + x_off[i]);
                su.g.x[e >> 2].q[e & 3][0] = xs[0]; su.g.x[e >> 2].q[e & 3][1] = xs[1];
                su.g.xd[e >> 2][e & 3] = sag[grp * 4u + xd_off[i]];
            }
            __syncthreads();
            #pragma unroll 1
            for (int kk = 0; kk < 4; kk++) {
                int xq[2][8];
                float dx[2];
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    const pf_u32x4 q0 = su.g.x[tx + 64 * n].q[kk][0], q1 = su.g.x[tx + 64 * n].q[kk][1];
                    xq[n][0] = q0.x; xq[n][1] = q0.y; xq[n][2] = q0.z; xq[n][3] = q0.w;
                    xq[n][4] = q1.x; xq[n][5] = q1.y; xq[n][6] = q1.z; xq[n][7] = q1.w;
                    dx[n] = su.g.xd[tx + 64 * n][kk];
                }
                const int rb = ty * 8;
                const pf_u32x4 dh4 = *(const pf_u32x4 *) &sWd[kk][rb];
                pf_u32x4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    const pf_u32x4 lo = wlo, hi = whi;
                    if (r + 1 < 8) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                    const unsigned dw32 = r < 2 ? dh4.x : r < 4 ? dh4.y : r < 6 ? dh4.z : dh4.w;
                    const float d = __half2float(__ushort_as_half((unsigned short) ((r & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
                    #pragma unroll
                    for (int n = 0; n < 2; n++) {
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
        const float4 w4 = *(const float4 *) (nw + (size_t) c * D + d0 + gc);
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            #pragma unroll
            for (int r = 0; r < 8; r++) su.e[tx][ty * 8 + r] = acc[r][n];
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int r = gr + 32 * p, row = tok0 + 64 * n + r;
                if (row < m) {
                    const float iv = inv[row * HC + c];
                    const float4 x4 = *(const float4 *) (R + (size_t) row * HCD + (size_t) c * D + d0 + gc);
                    const float4 g4 = *(const float4 *) &su.e[r][gc];
                    float4 & dst = mv[n * 2 + p];
                    dst.x += (x4.x * iv * w4.x) * qr_sigm(g4.x);
                    dst.y += (x4.y * iv * w4.y) * qr_sigm(g4.y);
                    dst.z += (x4.z * iv * w4.z) * qr_sigm(g4.z);
                    dst.w += (x4.w * iv * w4.w) * qr_sigm(g4.w);
                }
            }
            __syncthreads();
        }
    }
    // Scale by 1/HC, write coalesced float4 MIX, and quantize 32-element Q8 block in registers!
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int r = gr + 32 * p, row = tok0 + 64 * n + r;
            if (row < m) {
                const float4 cur = mv[n * 2 + p];
                const float v0 = cur.x * (1.f / HC), v1 = cur.y * (1.f / HC);
                const float v2 = cur.z * (1.f / HC), v3 = cur.w * (1.f / HC);
                *(float4 *) (mix + (size_t) row * D + d0 + gc) = make_float4(v0, v1, v2, v3);
                float ax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                ax = fmaxf(ax, __shfl_xor(ax, 1, 8));
                ax = fmaxf(ax, __shfl_xor(ax, 2, 8));
                ax = fmaxf(ax, __shfl_xor(ax, 4, 8));
                const float d = ax / 127.f, id = qz_q8_inv(d);
                const int k = d0 + gc;
                const unsigned grp = (unsigned) (k / 128), sub = (unsigned) (k % 128);
                const unsigned packed = ((unsigned) qz_q8_code(v0, id) & 0xffu) |
                                       (((unsigned) qz_q8_code(v1, id) & 0xffu) << 8) |
                                       (((unsigned) qz_q8_code(v2, id) & 0xffu) << 16) |
                                       (((unsigned) qz_q8_code(v3, id) & 0xffu) << 24);
                *(unsigned *) (Qo + ((size_t) grp * Mp + row) * 128 + sub) = packed;
                if (l8 == 0) Qs[((size_t) grp * Mp + row) * 4 + sub / 32] = qz_q8_scale(d);
            }
        }
    }
}
// Shared expert scalar gate sigmoid(sgw . MIX[row]): 1 wave per row (4 rows/block), float4 loads
__global__ void __launch_bounds__(256) k4_sg_dot(const float * __restrict__ mix, const float * __restrict__ sgw,
                                                 float * __restrict__ sg, int m) {
    const int lane = threadIdx.x & 63, row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= m) return;
    const float4 * x = (const float4 *) (mix + (size_t) row * D);
    const float4 * w = (const float4 *) sgw;
    float s = 0.f;
    #pragma unroll
    for (int i = lane; i < D / 4; i += 64) {
        const float4 xv = x[i], wv = w[i];
        s = __builtin_fmaf(xv.x, wv.x, s); s = __builtin_fmaf(xv.y, wv.y, s);
        s = __builtin_fmaf(xv.z, wv.z, s); s = __builtin_fmaf(xv.w, wv.w, s);
    }
    #pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (lane == 0) sg[row] = qr_sigm(s);
}

// ---- Qwen4 dense prefill GEMM: pf_gemm<0, NN> with LDS-transposed coalesced float4 / bf16 epilogue ----
template <int NN = 2>
__global__ void __launch_bounds__(256, 2) p4_gemm(
        const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
        const char * __restrict__ W, const __half * __restrict__ sw, int ldw, int K,
        float * __restrict__ C, int ldc, int N, int obf16, unsigned short * __restrict__ C2 = nullptr,
        int peer_r0 = 0, int peer_r1 = 1 << 30, __half * __restrict__ Cs = nullptr, __half * __restrict__ C2s = nullptr) {
    __shared__ pf_u32x4 sWlo[64][4], sWhi[64][4];
    __shared__ unsigned short sWd[4][64];
    __shared__ union {
        struct { pf_xrow x[128]; float xd[128][5]; } g;
        float e[64][68];   // 64 tokens x 64 cols (+4 pad) = 17.4 KB (fits inside sX[128] = 18.4 KB)
    } su;
    const int t = threadIdx.x, tx = t & 63, ty = t >> 6;
    int bx, by;
    {
        const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = PF_GG * gx, fy = lin / per * PF_GG;
        const int gs = min((int) gridDim.y - fy, PF_GG), r = lin - (fy / PF_GG) * per;
        bx = r / gs; by = fy + r % gs;
    }
    const int row0 = bx * 64, tok0 = by * 128, nkb = K / 32;
    float acc[16][2] = {};
    pf_u32x4 pwlo, pwhi, pxlo[2], pxhi[2];
    unsigned short pwd;
    float pxd[2];
    const unsigned wrow = (unsigned) min(row0 + t / 4, N - 1);
    const unsigned w_off = wrow * (unsigned) ldw + (t % 4) * 32u;
    const unsigned wd_off = wrow * (unsigned) nkb + t % 4;
    unsigned x_off[2], xd_off[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const int e = t + 256 * i;
        x_off[i] = (unsigned) (tok0 + e / 4) * 128u + (e % 4) * 32u;
        xd_off[i] = (unsigned) (tok0 + e / 4) * 4u + e % 4;
    }
    auto prefetch = [&](int sb0) {
        const pf_u32x4 * ws = (const pf_u32x4 *) (W + w_off + (unsigned) sb0 * 32u);
        pwlo = ws[0]; pwhi = ws[1];
        pwd = ((const unsigned short *) sw)[wd_off + (unsigned) sb0];
        const unsigned grp = (unsigned) (sb0 / 4) * (unsigned) Mp;
        #pragma unroll
        for (int i = 0; i < NN; i++) {
            const pf_u32x4 * xs = (const pf_u32x4 *) (Ag + grp * 128u + x_off[i]);
            pxlo[i] = xs[0]; pxhi[i] = xs[1];
            pxd[i] = sag[grp * 4u + xd_off[i]];
        }
    };
    auto store = [&]() {
        sWlo[t / 4][t % 4] = pwlo; sWhi[t / 4][t % 4] = pwhi; sWd[t % 4][t / 4] = pwd;
        #pragma unroll
        for (int i = 0; i < NN; i++) {
            const int e = t + 256 * i;
            su.g.x[e / 4].q[e % 4][0] = pxlo[i]; su.g.x[e / 4].q[e % 4][1] = pxhi[i]; su.g.xd[e / 4][e % 4] = pxd[i];
        }
    };
    prefetch(0);
    for (int sb0 = 0; sb0 < nkb; sb0 += 4) {
        store();
        __syncthreads();
        if (sb0 + 4 < nkb) prefetch(sb0 + 4);
        #pragma unroll 1
        for (int kk = 0; kk < 4; kk++) {
            int xq[2][8];
            float dx[2];
            #pragma unroll
            for (int n = 0; n < NN; n++) {
                const pf_u32x4 q0 = su.g.x[tx + 64 * n].q[kk][0], q1 = su.g.x[tx + 64 * n].q[kk][1];
                xq[n][0] = q0.x; xq[n][1] = q0.y; xq[n][2] = q0.z; xq[n][3] = q0.w;
                xq[n][4] = q1.x; xq[n][5] = q1.y; xq[n][6] = q1.z; xq[n][7] = q1.w;
                dx[n] = su.g.xd[tx + 64 * n][kk];
            }
            const int rb = ty * 16;
            pf_u32x4 wlo = sWlo[rb][kk], whi = sWhi[rb][kk];
            #pragma unroll
            for (int g = 0; g < 16; g += 8) {
                const pf_u32x4 dh4 = *(const pf_u32x4 *) &sWd[kk][rb + g];
                #pragma unroll
                for (int rr = 0; rr < 8; rr++) {
                    const int r = g + rr;
                    const pf_u32x4 lo = wlo, hi = whi;
                    if (r + 1 < 16) { wlo = sWlo[rb + r + 1][kk]; whi = sWhi[rb + r + 1][kk]; }
                    const unsigned dw32 = rr < 2 ? dh4.x : rr < 4 ? dh4.y : rr < 6 ? dh4.z : dh4.w;
                    const float d = __half2float(__ushort_as_half((unsigned short) ((rr & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
                    #pragma unroll
                    for (int n = 0; n < NN; n++) {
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
        }
        __syncthreads();
    }
    // Coalesced epilogue via LDS transpose (64 tokens per pass x 64 cols)
    #pragma unroll
    for (int n = 0; n < NN; n++) {
        #pragma unroll
        for (int g = 0; g < 16; g++) su.e[tx][ty * 16 + g] = acc[g][n];
        __syncthreads();
        if (obf16 == 3) {
            for (int i = t; i < 64 * 8; i += 256) {
                const int tk = i >> 3, c8 = (i & 7) << 3;
                const float4 a = *(const float4 *) &su.e[tk][c8];
                const float4 b = *(const float4 *) &su.e[tk][c8 + 4];
                float ax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
                ax = fmaxf(ax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
                ax = fmaxf(ax, __shfl_xor(ax, 1, 4));
                ax = fmaxf(ax, __shfl_xor(ax, 2, 4));
                const float d = ax / 7.f, id = (ax > 0.f) ? (7.f / ax) : 0.f;
                auto q4 = [&](float x) -> unsigned {
                    int v = __float2int_rn(x * id);
                    v = v < -7 ? -7 : (v > 7 ? 7 : v);
                    return (unsigned) (v + 8);
                };
                const unsigned packed = q4(a.x) | (q4(a.y) << 4) | (q4(a.z) << 8) | (q4(a.w) << 12) |
                                        (q4(b.x) << 16) | (q4(b.y) << 20) | (q4(b.z) << 24) | (q4(b.w) << 28);
                if (row0 + c8 < N) {
                    const int row = tok0 + 64 * n + tk;
                    unsigned char * dst = (unsigned char *) C + (size_t) row * (D / 2 + (D / 32) * sizeof(__half));
                    *(unsigned *) (dst + ((row0 + c8) >> 1)) = packed;
                    if ((t & 3) == 0) ((__half *) (dst + D / 2))[(row0 + c8) >> 5] = __float2half(d);
                }
            }
        } else if (obf16 == 2) {
            for (int i = t; i < 64 * 8; i += 256) {
                const int tk = i >> 3, c8 = (i & 7) << 3;
                const float4 a = *(const float4 *) &su.e[tk][c8];
                const float4 b = *(const float4 *) &su.e[tk][c8 + 4];
                float ax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
                ax = fmaxf(ax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
                ax = fmaxf(ax, __shfl_xor(ax, 1, 4));
                ax = fmaxf(ax, __shfl_xor(ax, 2, 4));
                const float d = ax / 127.f, id = qz_q8_inv(d);
                auto pk4 = [&](float x0, float x1, float x2, float x3) -> unsigned {
                    return ((unsigned) qz_q8_code(x0, id) & 0xffu) |
                           (((unsigned) qz_q8_code(x1, id) & 0xffu) << 8) |
                           (((unsigned) qz_q8_code(x2, id) & 0xffu) << 16) |
                           (((unsigned) qz_q8_code(x3, id) & 0xffu) << 24);
                };
                const uint2 qv = make_uint2(pk4(a.x, a.y, a.z, a.w), pk4(b.x, b.y, b.z, b.w));
                if (row0 + c8 < N) {
                    const int row = tok0 + 64 * n + tk;
                    const size_t qoff = (size_t) row * ldc + row0 + c8;
                    const size_t soff = (size_t) row * (ldc / 32) + ((row0 + c8) >> 5);
                    const bool to_peer = (C2 && row >= peer_r0 && row < peer_r1);
                    *(uint2 *) ((to_peer ? (int8_t *) C2 : (int8_t *) C) + qoff) = qv;
                    if ((t & 3) == 0) (to_peer ? C2s : Cs)[soff] = __float2half(d);
                }
            }
        } else if (obf16) {
            for (int i = t; i < 64 * 8; i += 256) {
                const int tk = i >> 3, c8 = (i & 7) << 3;
                if (row0 + c8 < N) {
                    const float4 a = *(const float4 *) &su.e[tk][c8];
                    const float4 b = *(const float4 *) &su.e[tk][c8 + 4];
                    auto pack2 = [](float x, float y) {
                        const unsigned u0 = __float_as_uint(x), u1 = __float_as_uint(y);
                        return ((u0 + 0x7fffu + ((u0 >> 16) & 1u)) >> 16) | (((u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16) << 16);
                    };
                    const pf_u32x4 v = { pack2(a.x, a.y), pack2(a.z, a.w), pack2(b.x, b.y), pack2(b.z, b.w) };
                    const int row = tok0 + 64 * n + tk;
                    const size_t off = (size_t) row * ldc + row0 + c8;
                    if (C2 && peer_r1 < (1 << 30)) {
                        if (row >= peer_r0 && row < peer_r1) *(pf_u32x4 *) (C2 + off) = v;
                        else *(pf_u32x4 *) ((unsigned short *) C + off) = v;
                    } else {
                        *(pf_u32x4 *) ((unsigned short *) C + off) = v;
                        if (C2) *(pf_u32x4 *) (C2 + off) = v;
                    }
                }
            }
        } else {
            for (int i = t; i < 64 * 16; i += 256) {
                const int tk = i >> 4, c4 = (i & 15) << 2;
                if (row0 + c4 + 4 <= N) {
                    *(float4 *) (C + (size_t) (tok0 + 64 * n + tk) * ldc + row0 + c4) = *(const float4 *) &su.e[tk][c4];
                } else if (row0 + c4 < N) {
                    for (int k = 0; k < 4 && row0 + c4 + k < N; k++)
                        C[(size_t) (tok0 + 64 * n + tk) * ldc + row0 + c4 + k] = su.e[tk][c4 + k];
                }
            }
        }
        __syncthreads();
    }
}

// R += 2 sigmoid(inject) * (the cards' bf16 partials in card order); blk keeps the sum (dumps)
__device__ __forceinline__ float p4_bf16_ld(const unsigned short * p, size_t i) {
    return __uint_as_float((unsigned) p[i] << 16);
}
__device__ __forceinline__ unsigned short p4_bf16_st(float v) {
    const unsigned u = __float_as_uint(v);
    return (unsigned short) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
#if Q4_TP == 4
__global__ void __launch_bounds__(256) k4_pair_sum(const unsigned short * __restrict__ own,
                                                   const unsigned short * __restrict__ peer,
                                                   int card_bit0, unsigned short * __restrict__ dst_local,
                                                   unsigned short * __restrict__ dst_peer = nullptr) {
    const int row = blockIdx.x, t = threadIdx.x;
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int d = p * 1024 + t * 4;
        const uint2 ao = *(const uint2 *) (own + (size_t) row * D + d);
        const uint2 bp = *(const uint2 *) (peer + (size_t) row * D + d);
        auto add_bf2 = [&](unsigned a2, unsigned b2) -> unsigned {
            const float a0 = __uint_as_float((a2 & 0xffffu) << 16), a1 = __uint_as_float(a2 & 0xffff0000u);
            const float b0 = __uint_as_float((b2 & 0xffffu) << 16), b1 = __uint_as_float(b2 & 0xffff0000u);
            const float o0 = card_bit0 == 0 ? __fadd_rn(a0, b0) : __fadd_rn(b0, a0);
            const float o1 = card_bit0 == 0 ? __fadd_rn(a1, b1) : __fadd_rn(b1, a1);
            return (unsigned) p4_bf16_st(o0) | ((unsigned) p4_bf16_st(o1) << 16);
        };
        uint2 out;
        out.x = add_bf2(ao.x, bp.x);
        out.y = add_bf2(ao.y, bp.y);
        const size_t off = (size_t) row * D + d;
        *(uint2 *) (dst_local + off) = out;
        if (dst_peer) *(uint2 *) (dst_peer + off) = out;
    }
}
// Sequence-parallel Reduce-Scatter Hop 2 (Q8_0 block-32): 47% less PCIe traffic than BF16.
__global__ void __launch_bounds__(256) k4_pair_sum_rs_q8(
        const int8_t * __restrict__ own_q, const __half * __restrict__ own_s,
        const int8_t * __restrict__ peer_q, const __half * __restrict__ peer_s,
        int card_bit0, int half_r0, int my_r0, int my_r1, int peer2_r0,
        int8_t * __restrict__ dst_local_q, __half * __restrict__ dst_local_s,
        int8_t * __restrict__ dst_peer_q, __half * __restrict__ dst_peer_s) {
    const int r = half_r0 + blockIdx.x, t = threadIdx.x, l8 = t & 7;
    const bool mine = (r >= my_r0 && r < my_r1);
    const int dr = mine ? (r - my_r0) : (r - peer2_r0);
    int8_t * dq = (mine ? dst_local_q : dst_peer_q) + (size_t) dr * D;
    __half * ds = (mine ? dst_local_s : dst_peer_s) + (size_t) dr * (D / 32);
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int d = p * 1024 + t * 4, blk = d >> 5;
        const unsigned qo = *(const unsigned *) (own_q + (size_t) r * D + d);
        const unsigned qp = *(const unsigned *) (peer_q + (size_t) r * D + d);
        const float so = __half2float(own_s[(size_t) r * (D / 32) + blk]);
        const float sp = __half2float(peer_s[(size_t) r * (D / 32) + blk]);
        auto add1 = [&](int shift) -> float {
            const float a = (float) (int8_t) (qo >> shift) * so;
            const float b = (float) (int8_t) (qp >> shift) * sp;
            return card_bit0 == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a);
        };
        const float v0 = add1(0), v1 = add1(8), v2 = add1(16), v3 = add1(24);
        float ax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        ax = fmaxf(ax, __shfl_xor(ax, 1, 8));
        ax = fmaxf(ax, __shfl_xor(ax, 2, 8));
        ax = fmaxf(ax, __shfl_xor(ax, 4, 8));
        const float sc = ax / 127.f, id = qz_q8_inv(sc);
        const unsigned packed = ((unsigned) qz_q8_code(v0, id) & 0xffu) |
                                (((unsigned) qz_q8_code(v1, id) & 0xffu) << 8) |
                                (((unsigned) qz_q8_code(v2, id) & 0xffu) << 16) |
                                (((unsigned) qz_q8_code(v3, id) & 0xffu) << 24);
        *(unsigned *) (dq + d) = packed;
        if (l8 == 0) ds[blk] = __float2half(sc);
    }
}
__global__ void __launch_bounds__(256) k4_combine_q8(
        float * __restrict__ R, const float * __restrict__ inj,
        const int8_t * __restrict__ own_q, const __half * __restrict__ own_s,
        const int8_t * __restrict__ peer_q, const __half * __restrict__ peer_s, int card) {
    const int row = blockIdx.x, t = threadIdx.x;
    float * xr = R + (size_t) row * HCD;
    float4 vv[2];
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int d = p * 1024 + t * 4, blk = d >> 5;
        const unsigned qo = *(const unsigned *) (own_q + (size_t) row * D + d);
        const unsigned qp = *(const unsigned *) (peer_q + (size_t) row * D + d);
        const float so = __half2float(own_s[(size_t) row * (D / 32) + blk]);
        const float sp = __half2float(peer_s[(size_t) row * (D / 32) + blk]);
        auto add1 = [&](int shift) -> float {
            const float a = (float) (int8_t) (qo >> shift) * so;
            const float b = (float) (int8_t) (qp >> shift) * sp;
            return (card & 1) == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a);
        };
        vv[p] = make_float4(add1(0), add1(8), add1(16), add1(24));
    }
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        const float sc = 2.f * qr_sigm(inj[row * HC + s]);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int d = p * 1024 + t * 4;
            float4 x = *(const float4 *) (xr + s * D + d);
            x.x += sc * vv[p].x; x.y += sc * vv[p].y; x.z += sc * vv[p].z; x.w += sc * vv[p].w;
            *(float4 *) (xr + s * D + d) = x;
        }
    }
}
__global__ void __launch_bounds__(256) k4_combine_mixnorm_q8(
        float * __restrict__ R, const float * __restrict__ inj,
        const int8_t * __restrict__ own_q, const __half * __restrict__ own_s,
        const int8_t * __restrict__ peer_q, const __half * __restrict__ peer_s, int card,
        const float * __restrict__ nw, float eps, float * __restrict__ inv,
        int8_t * __restrict__ Ag, float * __restrict__ sag, int Mp) {
    __shared__ float red4[4][HC];
    const int row = blockIdx.x, t = threadIdx.x, wave = t >> 6, lane = t & 63, l8 = t & 7;
    float * xr = R + (size_t) row * HCD;
    float4 vv[2];
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int d = p * 1024 + t * 4, blk = d >> 5;
        const unsigned qo = *(const unsigned *) (own_q + (size_t) row * D + d);
        const unsigned qp = *(const unsigned *) (peer_q + (size_t) row * D + d);
        const float so = __half2float(own_s[(size_t) row * (D / 32) + blk]);
        const float sp = __half2float(peer_s[(size_t) row * (D / 32) + blk]);
        auto add1 = [&](int shift) -> float {
            const float a = (float) (int8_t) (qo >> shift) * so;
            const float b = (float) (int8_t) (qp >> shift) * sp;
            return (card & 1) == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a);
        };
        vv[p] = make_float4(add1(0), add1(8), add1(16), add1(24));
    }
    float4 rv[HC][2];
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        const float sc = 2.f * qr_sigm(inj[row * HC + s]);
        float a = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int d = p * 1024 + t * 4;
            float4 x = *(const float4 *) (xr + s * D + d);
            x.x += sc * vv[p].x; x.y += sc * vv[p].y; x.z += sc * vv[p].z; x.w += sc * vv[p].w;
            *(float4 *) (xr + s * D + d) = x;
            rv[s][p] = x;
            a = __builtin_fmaf(x.x, x.x, a); a = __builtin_fmaf(x.y, x.y, a);
            a = __builtin_fmaf(x.z, x.z, a); a = __builtin_fmaf(x.w, x.w, a);
        }
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
        if (lane == 0) red4[wave][s] = a;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        const float iv = 1.f / sqrtf(((red4[0][s] + red4[1][s]) + (red4[2][s] + red4[3][s])) / D + eps);
        if (t == 0) inv[row * HC + s] = iv;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int d = p * 1024 + t * 4;
            const float4 w4 = *(const float4 *) (nw + s * D + d);
            const float v0 = rv[s][p].x * iv * w4.x, v1 = rv[s][p].y * iv * w4.y;
            const float v2 = rv[s][p].z * iv * w4.z, v3 = rv[s][p].w * iv * w4.w;
            float ax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            ax = fmaxf(ax, __shfl_xor(ax, 1, 8));
            ax = fmaxf(ax, __shfl_xor(ax, 2, 8));
            ax = fmaxf(ax, __shfl_xor(ax, 4, 8));
            const float dq = ax / 127.f, id = qz_q8_inv(dq);
            const int k = s * D + d;
            const unsigned grp = (unsigned) (k / 128), sub = (unsigned) (k % 128);
            const unsigned packed = ((unsigned) qz_q8_code(v0, id) & 0xffu) |
                                   (((unsigned) qz_q8_code(v1, id) & 0xffu) << 8) |
                                   (((unsigned) qz_q8_code(v2, id) & 0xffu) << 16) |
                                   (((unsigned) qz_q8_code(v3, id) & 0xffu) << 24);
            *(unsigned *) (Ag + ((size_t) grp * Mp + row) * 128 + sub) = packed;
            if (l8 == 0) sag[((size_t) grp * Mp + row) * 4 + sub / 32] = qz_q8_scale(dq);
        }
    }
}
constexpr size_t P4_AG_ROW_BYTES = D + (D / 32) * sizeof(__half); // 2048 + 128 = 2176 B (FP16 scales!)
// SP All-Gather Hop 1 (c <-> c^2): pack local P2K_SP into flat AG buffer on local + c^2 peer,
// and optionally forward MoE (IDS/WTS/SG) or Attn (MIX) metadata in the same kernel.
__global__ void __launch_bounds__(256) k4_p2k_ag1(
        const int8_t * __restrict__ Ag_sp, const float * __restrict__ sag_sp, int Mp_sp, int my_r0,
        unsigned char * __restrict__ ag_local, unsigned char * __restrict__ ag_peer,
        const int * __restrict__ own_ids, int * __restrict__ peer_ids,
        const float * __restrict__ own_wts, float * __restrict__ peer_wts,
        const float * __restrict__ own_sg, float * __restrict__ peer_sg,
        const float * __restrict__ own_mix, float * __restrict__ peer_mix) {
    const int lr = blockIdx.x, row = my_r0 + lr, t = threadIdx.x;
    unsigned char * dl = ag_local + (size_t) row * P4_AG_ROW_BYTES;
    unsigned char * dp = ag_peer  + (size_t) row * P4_AG_ROW_BYTES;
    if (t < 128) {
        const int grp = t >> 3, sub16 = (t & 7) << 4;
        const uint4 v = *(const uint4 *) (Ag_sp + ((size_t) grp * Mp_sp + lr) * 128 + sub16);
        *(uint4 *) (dl + t * 16) = v;
        *(uint4 *) (dp + t * 16) = v;
    } else if (t < 144) {
        const int grp = t - 128;
        const float4 s = *(const float4 *) (sag_sp + ((size_t) grp * Mp_sp + lr) * 4);
        const uint2 h = make_uint2(
            (unsigned) __half_as_ushort(__float2half(s.x)) | ((unsigned) __half_as_ushort(__float2half(s.y)) << 16),
            (unsigned) __half_as_ushort(__float2half(s.z)) | ((unsigned) __half_as_ushort(__float2half(s.w)) << 16));
        *(uint2 *) (dl + D + grp * 8) = h;
        *(uint2 *) (dp + D + grp * 8) = h;
    }
    if (peer_ids) {
        if (t < NE_USED) {
            peer_ids[(size_t) row * NE_USED + t] = own_ids[(size_t) row * NE_USED + t];
            peer_wts[(size_t) row * NE_USED + t] = own_wts[(size_t) row * NE_USED + t];
        }
        if (t == 0) peer_sg[row] = own_sg[row];
    }
    if (peer_mix) {
        const float4 * sm = (const float4 *) (own_mix + (size_t) row * D);
        float4 * dm = (float4 *) (peer_mix + (size_t) row * D);
        #pragma unroll
        for (int i = 0; i < 2; i++) dm[i * 256 + t] = sm[i * 256 + t];
    }
}
// SP All-Gather Hop 2 (c <-> c^1): forward half [half_r0 .. half_r0+gridDim.x) from ag_local to c^1 peer
// while unpacking the same half into local full P2K (stride Mp).
__global__ void __launch_bounds__(256) k4_p2k_ag2(
        const unsigned char * __restrict__ ag_local, unsigned char * __restrict__ ag_peer1,
        int8_t * __restrict__ Ag_full, float * __restrict__ sag_full, int Mp, int half_r0,
        const int * __restrict__ own_ids, int * __restrict__ peer_ids,
        const float * __restrict__ own_wts, float * __restrict__ peer_wts,
        const float * __restrict__ own_sg, float * __restrict__ peer_sg,
        const float * __restrict__ own_mix, float * __restrict__ peer_mix) {
    const int row = half_r0 + blockIdx.x, t = threadIdx.x;
    const unsigned char * sl = ag_local + (size_t) row * P4_AG_ROW_BYTES;
    unsigned char * dp = ag_peer1 + (size_t) row * P4_AG_ROW_BYTES;
    if (t < 128) {
        const int grp = t >> 3, sub16 = (t & 7) << 4;
        const uint4 v = *(const uint4 *) (sl + t * 16);
        *(uint4 *) (dp + t * 16) = v;
        *(uint4 *) (Ag_full + ((size_t) grp * Mp + row) * 128 + sub16) = v;
    } else if (t < 144) {
        const int grp = t - 128;
        const uint2 h = *(const uint2 *) (sl + D + grp * 8);
        *(uint2 *) (dp + D + grp * 8) = h;
        const float4 s = make_float4(
            __half2float(__ushort_as_half((unsigned short) (h.x & 0xffffu))),
            __half2float(__ushort_as_half((unsigned short) (h.x >> 16))),
            __half2float(__ushort_as_half((unsigned short) (h.y & 0xffffu))),
            __half2float(__ushort_as_half((unsigned short) (h.y >> 16))));
        *(float4 *) (sag_full + ((size_t) grp * Mp + row) * 4) = s;
    }
    if (peer_ids) {
        if (t < NE_USED) {
            peer_ids[(size_t) row * NE_USED + t] = own_ids[(size_t) row * NE_USED + t];
            peer_wts[(size_t) row * NE_USED + t] = own_wts[(size_t) row * NE_USED + t];
        }
        if (t == 0) peer_sg[row] = own_sg[row];
    }
    if (peer_mix) {
        const float4 * sm = (const float4 *) (own_mix + (size_t) row * D);
        float4 * dm = (float4 *) (peer_mix + (size_t) row * D);
        #pragma unroll
        for (int i = 0; i < 2; i++) dm[i * 256 + t] = sm[i * 256 + t];
    }
}
// Unpack peer half [other_r0 .. other_r0+gridDim.x) from ag_local into full P2K (stride Mp).
__global__ void __launch_bounds__(256) k4_p2k_unpack(
        const unsigned char * __restrict__ ag_local,
        int8_t * __restrict__ Ag_full, float * __restrict__ sag_full, int Mp, int other_r0) {
    const int row = other_r0 + blockIdx.x, t = threadIdx.x;
    const unsigned char * sl = ag_local + (size_t) row * P4_AG_ROW_BYTES;
    if (t < 128) {
        const int grp = t >> 3, sub16 = (t & 7) << 4;
        *(uint4 *) (Ag_full + ((size_t) grp * Mp + row) * 128 + sub16) = *(const uint4 *) (sl + t * 16);
    } else if (t < 144) {
        const int grp = t - 128;
        const uint2 h = *(const uint2 *) (sl + D + grp * 8);
        const float4 s = make_float4(
            __half2float(__ushort_as_half((unsigned short) (h.x & 0xffffu))),
            __half2float(__ushort_as_half((unsigned short) (h.x >> 16))),
            __half2float(__ushort_as_half((unsigned short) (h.y & 0xffffu))),
            __half2float(__ushort_as_half((unsigned short) (h.y >> 16))));
        *(float4 *) (sag_full + ((size_t) grp * Mp + row) * 4) = s;
    }
}
constexpr size_t P4_Q8_ROW_BYTES = D + (D / 32) * sizeof(__half);        // 2176 B (128B aligned)
constexpr size_t P4_Q4_ROW_BYTES = D / 2 + (D / 32) * sizeof(__half);    // 1152 B (128B aligned, 47% smaller RS!)
constexpr size_t P4_AG_MOE_ROW_BYTES = P4_Q8_ROW_BYTES + 80;              // 2256 B (+ IDS 32 + WTS 32 + SG 4 + 12 pad)
// Pure-local flat Q4_0 pair sum for micro-batch SDMA overlap (47% less RS1/RS2 SDMA traffic!).
__global__ void __launch_bounds__(256) k4_pair_sum_rs_q8_flat(
        const unsigned char * __restrict__ own_flat, const unsigned char * __restrict__ peer_flat,
        int card_bit0, int half_r0, int my_r0, int my_r1, int peer2_r0,
        unsigned char * __restrict__ dst_local, unsigned char * __restrict__ dst_send) {
    const int r = half_r0 + blockIdx.x, t = threadIdx.x, l8 = t & 7;
    const bool mine = (r >= my_r0 && r < my_r1);
    const int dr = mine ? (r - my_r0) : (r - peer2_r0);
    const unsigned char * so_row = own_flat  + (size_t) r * P4_Q4_ROW_BYTES;
    const unsigned char * sp_row = peer_flat + (size_t) r * P4_Q4_ROW_BYTES;
    unsigned char * d_row = (mine ? dst_local : dst_send) + (size_t) dr * P4_Q4_ROW_BYTES;
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int d = p * 1024 + t * 4, blk = d >> 5;
        const unsigned qo = *(const unsigned short *) (so_row + (d >> 1));
        const unsigned qp = *(const unsigned short *) (sp_row + (d >> 1));
        const float so = __half2float(((const __half *) (so_row + D / 2))[blk]);
        const float sp = __half2float(((const __half *) (sp_row + D / 2))[blk]);
        auto add1 = [&](int shift) -> float {
            const float a = (float) ((int) ((qo >> shift) & 15u) - 8) * so;
            const float b = (float) ((int) ((qp >> shift) & 15u) - 8) * sp;
            return card_bit0 == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a);
        };
        const float v0 = add1(0), v1 = add1(4), v2 = add1(8), v3 = add1(12);
        float ax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        ax = fmaxf(ax, __shfl_xor(ax, 1, 8));
        ax = fmaxf(ax, __shfl_xor(ax, 2, 8));
        ax = fmaxf(ax, __shfl_xor(ax, 4, 8));
        const float sc = ax / 7.f, id = (ax > 0.f) ? (7.f / ax) : 0.f;
        auto q4 = [&](float x) -> unsigned {
            int v = __float2int_rn(x * id);
            v = v < -7 ? -7 : (v > 7 ? 7 : v);
            return (unsigned) (v + 8);
        };
        const unsigned short packed = (unsigned short) (q4(v0) | (q4(v1) << 4) | (q4(v2) << 8) | (q4(v3) << 12));
        *(unsigned short *) (d_row + (d >> 1)) = packed;
        if (l8 == 0) ((__half *) (d_row + D / 2))[blk] = __float2half(sc);
    }
}
__global__ void __launch_bounds__(256) k4_combine_q8_flat(
        float * __restrict__ R, const float * __restrict__ inj,
        const unsigned char * __restrict__ own_flat, const unsigned char * __restrict__ peer_flat, int card) {
    const int row = blockIdx.x, t = threadIdx.x;
    float * xr = R + (size_t) row * HCD;
    const unsigned char * so_row = own_flat  + (size_t) row * P4_Q4_ROW_BYTES;
    const unsigned char * sp_row = peer_flat + (size_t) row * P4_Q4_ROW_BYTES;
    float4 vv[2];
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int d = p * 1024 + t * 4, blk = d >> 5;
        const unsigned qo = *(const unsigned short *) (so_row + (d >> 1));
        const unsigned qp = *(const unsigned short *) (sp_row + (d >> 1));
        const float so = __half2float(((const __half *) (so_row + D / 2))[blk]);
        const float sp = __half2float(((const __half *) (sp_row + D / 2))[blk]);
        auto add1 = [&](int shift) -> float {
            const float a = (float) ((int) ((qo >> shift) & 15u) - 8) * so;
            const float b = (float) ((int) ((qp >> shift) & 15u) - 8) * sp;
            return (card & 1) == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a);
        };
        vv[p] = make_float4(add1(0), add1(4), add1(8), add1(12));
    }
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        const float sc = 2.f * qr_sigm(inj[row * HC + s]);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int d = p * 1024 + t * 4;
            float4 x = *(const float4 *) (xr + s * D + d);
            x.x += sc * vv[p].x; x.y += sc * vv[p].y; x.z += sc * vv[p].z; x.w += sc * vv[p].w;
            *(float4 *) (xr + s * D + d) = x;
        }
    }
}
__global__ void __launch_bounds__(256) k4_combine_mixnorm_q8_flat(
        float * __restrict__ R, const float * __restrict__ inj,
        const unsigned char * __restrict__ own_flat, const unsigned char * __restrict__ peer_flat, int card,
        const float * __restrict__ nw, float eps, float * __restrict__ inv,
        int8_t * __restrict__ Ag, float * __restrict__ sag, int Mp) {
    __shared__ float red4[4][HC];
    const int row = blockIdx.x, t = threadIdx.x, wave = t >> 6, lane = t & 63, l8 = t & 7;
    float * xr = R + (size_t) row * HCD;
    const unsigned char * so_row = own_flat  + (size_t) row * P4_Q4_ROW_BYTES;
    const unsigned char * sp_row = peer_flat + (size_t) row * P4_Q4_ROW_BYTES;
    float4 vv[2];
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int d = p * 1024 + t * 4, blk = d >> 5;
        const unsigned qo = *(const unsigned short *) (so_row + (d >> 1));
        const unsigned qp = *(const unsigned short *) (sp_row + (d >> 1));
        const float so = __half2float(((const __half *) (so_row + D / 2))[blk]);
        const float sp = __half2float(((const __half *) (sp_row + D / 2))[blk]);
        auto add1 = [&](int shift) -> float {
            const float a = (float) ((int) ((qo >> shift) & 15u) - 8) * so;
            const float b = (float) ((int) ((qp >> shift) & 15u) - 8) * sp;
            return (card & 1) == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a);
        };
        vv[p] = make_float4(add1(0), add1(4), add1(8), add1(12));
    }
    float4 rv[HC][2];
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        const float sc = 2.f * qr_sigm(inj[row * HC + s]);
        float a = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int d = p * 1024 + t * 4;
            float4 x = *(const float4 *) (xr + s * D + d);
            x.x += sc * vv[p].x; x.y += sc * vv[p].y; x.z += sc * vv[p].z; x.w += sc * vv[p].w;
            *(float4 *) (xr + s * D + d) = x;
            rv[s][p] = x;
            a = __builtin_fmaf(x.x, x.x, a); a = __builtin_fmaf(x.y, x.y, a);
            a = __builtin_fmaf(x.z, x.z, a); a = __builtin_fmaf(x.w, x.w, a);
        }
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
        if (lane == 0) red4[wave][s] = a;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        const float iv = 1.f / sqrtf(((red4[0][s] + red4[1][s]) + (red4[2][s] + red4[3][s])) / D + eps);
        if (t == 0) inv[row * HC + s] = iv;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int d = p * 1024 + t * 4;
            const float4 w4 = *(const float4 *) (nw + s * D + d);
            const float v0 = rv[s][p].x * iv * w4.x, v1 = rv[s][p].y * iv * w4.y;
            const float v2 = rv[s][p].z * iv * w4.z, v3 = rv[s][p].w * iv * w4.w;
            float ax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            ax = fmaxf(ax, __shfl_xor(ax, 1, 8));
            ax = fmaxf(ax, __shfl_xor(ax, 2, 8));
            ax = fmaxf(ax, __shfl_xor(ax, 4, 8));
            const float dq = ax / 127.f, id = qz_q8_inv(dq);
            const int k = s * D + d;
            const unsigned grp = (unsigned) (k / 128), sub = (unsigned) (k % 128);
            const unsigned packed = ((unsigned) qz_q8_code(v0, id) & 0xffu) |
                                   (((unsigned) qz_q8_code(v1, id) & 0xffu) << 8) |
                                   (((unsigned) qz_q8_code(v2, id) & 0xffu) << 16) |
                                   (((unsigned) qz_q8_code(v3, id) & 0xffu) << 24);
            *(unsigned *) (Ag + ((size_t) grp * Mp + row) * 128 + sub) = packed;
            if (l8 == 0) sag[((size_t) grp * Mp + row) * 4 + sub / 32] = qz_q8_scale(dq);
        }
    }
}
// Pure-local pack/unpack for SDMA All-Gather of P2K (+ optional MoE IDS/WTS/SG).
__global__ void __launch_bounds__(256) k4_ag_pack_local(
        const int8_t * __restrict__ Ag_sp, const float * __restrict__ sag_sp, int Mp_sp, int my_r0,
        unsigned char * __restrict__ ag_buf, size_t row_bytes,
        const int * __restrict__ ids, const float * __restrict__ wts, const float * __restrict__ sg) {
    const int lr = blockIdx.x, row = my_r0 + lr, t = threadIdx.x;
    unsigned char * dl = ag_buf + (size_t) row * row_bytes;
    if (t < 128) {
        const int grp = t >> 3, sub16 = (t & 7) << 4;
        *(uint4 *) (dl + t * 16) = *(const uint4 *) (Ag_sp + ((size_t) grp * Mp_sp + lr) * 128 + sub16);
    } else if (t < 144) {
        const int grp = t - 128;
        const float4 s = *(const float4 *) (sag_sp + ((size_t) grp * Mp_sp + lr) * 4);
        *(uint2 *) (dl + D + grp * 8) = make_uint2(
            (unsigned) __half_as_ushort(__float2half(s.x)) | ((unsigned) __half_as_ushort(__float2half(s.y)) << 16),
            (unsigned) __half_as_ushort(__float2half(s.z)) | ((unsigned) __half_as_ushort(__float2half(s.w)) << 16));
    }
    if (ids) {
        if (t < NE_USED) {
            ((int *) (dl + P4_Q8_ROW_BYTES))[t] = ids[(size_t) row * NE_USED + t];
            ((float *) (dl + P4_Q8_ROW_BYTES + 32))[t] = wts[(size_t) row * NE_USED + t];
        }
        if (t == 0) *(float *) (dl + P4_Q8_ROW_BYTES + 64) = sg[row];
    }
}
__global__ void __launch_bounds__(256) k4_ag_unpack_local(
        const unsigned char * __restrict__ ag_buf, size_t row_bytes,
        int8_t * __restrict__ Ag_full, float * __restrict__ sag_full, int Mp,
        int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg) {
    const int row = blockIdx.x, t = threadIdx.x;
    const unsigned char * sl = ag_buf + (size_t) row * row_bytes;
    if (t < 128) {
        const int grp = t >> 3, sub16 = (t & 7) << 4;
        *(uint4 *) (Ag_full + ((size_t) grp * Mp + row) * 128 + sub16) = *(const uint4 *) (sl + t * 16);
    } else if (t < 144) {
        const int grp = t - 128;
        const uint2 h = *(const uint2 *) (sl + D + grp * 8);
        *(float4 *) (sag_full + ((size_t) grp * Mp + row) * 4) = make_float4(
            __half2float(__ushort_as_half((unsigned short) (h.x & 0xffffu))),
            __half2float(__ushort_as_half((unsigned short) (h.x >> 16))),
            __half2float(__ushort_as_half((unsigned short) (h.y & 0xffffu))),
            __half2float(__ushort_as_half((unsigned short) (h.y >> 16))));
    }
    if (ids) {
        if (t < NE_USED) {
            ids[(size_t) row * NE_USED + t] = ((const int *) (sl + P4_Q8_ROW_BYTES))[t];
            wts[(size_t) row * NE_USED + t] = ((const float *) (sl + P4_Q8_ROW_BYTES + 32))[t];
        }
        if (t == 0) sg[row] = *(const float *) (sl + P4_Q8_ROW_BYTES + 64);
    }
}
// Coalesced float4 P2P copy for end-of-chunk R All-Gather (HCD = 8192 floats/row) when use_mtp.
__global__ void __launch_bounds__(256) k4_copy_r_rows(const float * __restrict__ src, float * __restrict__ dst, int r0) {
    const int row = r0 + blockIdx.x, t = threadIdx.x;
    const float4 * s = (const float4 *) (src + (size_t) row * HCD);
    float4 * d = (float4 *) (dst + (size_t) row * HCD);
    #pragma unroll
    for (int i = 0; i < HCD / 4 / 256; i++) d[i * 256 + t] = s[i * 256 + t];
}
// Coalesced float4 P2P copy for SP indexer index_raw (IDXD = 128 floats = 32 float4s/row).
__global__ void __launch_bounds__(64) k4_copy_raw_rows(const float * __restrict__ src, float * __restrict__ dst, int r0) {
    const int row = r0 + blockIdx.x, t = threadIdx.x;
    if (t < IDXD / 4)
        ((float4 *) (dst + (size_t) row * IDXD))[t] = ((const float4 *) (src + (size_t) row * IDXD))[t];
}
// Coalesced int P2P copy for SP indexer glist (QSA_KEEP + 1 = 513 ints/row).
__global__ void __launch_bounds__(256) k4_copy_glist_rows(const int * __restrict__ src, int * __restrict__ dst, int r0) {
    const int row = r0 + blockIdx.x, t = threadIdx.x;
    const int * s = src + (size_t) row * (QSA_KEEP + 1);
    int * d = dst + (size_t) row * (QSA_KEEP + 1);
    for (int i = t; i < QSA_KEEP + 1; i += 256) d[i] = s[i];
}
#endif
__global__ void __launch_bounds__(256) k4_combine(float * R, const float * inj, const unsigned short * own, const unsigned short * peer, int card, float * blk) {
    const int row = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float a = p4_bf16_ld(own, (size_t) row * D + d), b = p4_bf16_ld(peer, (size_t) row * D + d);
        const float v = (card & 1) == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a);
        #pragma unroll
        for (int s = 0; s < HC; s++) R[(size_t) row * HCD + s * D + d] += 2.f * qr_sigm(inj[row * HC + s]) * v;
        if (blk) blk[(size_t) row * D + d] = v;
    }
}
// Fused combine + next mixnorm: float4 loads/stores on R & nw, single-sync 4-stream norms,
// and packed 4-byte Q8 stores into P8K (8 lanes = 32 floats, 4x fewer memory transactions)
__global__ void __launch_bounds__(256) k4_combine_mixnorm(
        float * __restrict__ R, const float * __restrict__ inj, const unsigned short * __restrict__ own,
        const unsigned short * __restrict__ peer, int card, float * __restrict__ blk,
        const float * __restrict__ nw, float eps, float * __restrict__ inv,
        int8_t * __restrict__ Ag, float * __restrict__ sag, int Mp) {
    __shared__ float red4[4][HC];
    const int row = blockIdx.x, t = threadIdx.x, wave = t >> 6, lane = t & 63, l8 = t & 7;
    float * xr = R + (size_t) row * HCD;
    float4 vv[2];
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        const int d = p * 1024 + t * 4;
        const uint2 ao = *(const uint2 *) (own + (size_t) row * D + d);
        const uint2 bp = *(const uint2 *) (peer + (size_t) row * D + d);
        auto add_bf2 = [&](unsigned a2, unsigned b2, float & o0, float & o1) {
            const float a0 = __uint_as_float((a2 & 0xffffu) << 16), a1 = __uint_as_float(a2 & 0xffff0000u);
            const float b0 = __uint_as_float((b2 & 0xffffu) << 16), b1 = __uint_as_float(b2 & 0xffff0000u);
            o0 = (card & 1) == 0 ? __fadd_rn(a0, b0) : __fadd_rn(b0, a0);
            o1 = (card & 1) == 0 ? __fadd_rn(a1, b1) : __fadd_rn(b1, a1);
        };
        add_bf2(ao.x, bp.x, vv[p].x, vv[p].y);
        add_bf2(ao.y, bp.y, vv[p].z, vv[p].w);
        if (blk) *(float4 *) (blk + (size_t) row * D + d) = vv[p];
    }
    float4 rv[HC][2];
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        const float sc = 2.f * qr_sigm(inj[row * HC + s]);
        float a = 0.f;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int d = p * 1024 + t * 4;
            float4 x = *(const float4 *) (xr + s * D + d);
            x.x += sc * vv[p].x; x.y += sc * vv[p].y; x.z += sc * vv[p].z; x.w += sc * vv[p].w;
            *(float4 *) (xr + s * D + d) = x;
            rv[s][p] = x;
            a = __builtin_fmaf(x.x, x.x, a); a = __builtin_fmaf(x.y, x.y, a);
            a = __builtin_fmaf(x.z, x.z, a); a = __builtin_fmaf(x.w, x.w, a);
        }
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
        if (lane == 0) red4[wave][s] = a;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        const float iv = 1.f / sqrtf(((red4[0][s] + red4[1][s]) + (red4[2][s] + red4[3][s])) / D + eps);
        if (t == 0) inv[row * HC + s] = iv;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int d = p * 1024 + t * 4;
            const float4 w4 = *(const float4 *) (nw + s * D + d);
            const float v0 = rv[s][p].x * iv * w4.x, v1 = rv[s][p].y * iv * w4.y;
            const float v2 = rv[s][p].z * iv * w4.z, v3 = rv[s][p].w * iv * w4.w;
            float ax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            ax = fmaxf(ax, __shfl_xor(ax, 1, 8));
            ax = fmaxf(ax, __shfl_xor(ax, 2, 8));
            ax = fmaxf(ax, __shfl_xor(ax, 4, 8));
            const float dq = ax / 127.f, id = qz_q8_inv(dq);
            const int k = s * D + d;
            const unsigned grp = (unsigned) (k / 128), sub = (unsigned) (k % 128);
            const unsigned packed = ((unsigned) qz_q8_code(v0, id) & 0xffu) |
                                   (((unsigned) qz_q8_code(v1, id) & 0xffu) << 8) |
                                   (((unsigned) qz_q8_code(v2, id) & 0xffu) << 16) |
                                   (((unsigned) qz_q8_code(v3, id) & 0xffu) << 24);
            *(unsigned *) (Ag + ((size_t) grp * Mp + row) * 128 + sub) = packed;
            if (l8 == 0) sag[((size_t) grp * Mp + row) * 4 + sub / 32] = qz_q8_scale(dq);
        }
    }
}

// ------------------------------------------------------------------ GDN ----
// conv over the chunk's rows, the window cs ([3][CCHL], oldest first) before row 0
__device__ __forceinline__ float p4_conv_in(const float * y, const float * cs, int k, int c) {
    return k >= 0 ? y[(size_t) k * P4_NQ + c] : cs[(3 + k) * QR_CCHL + c];
}
__device__ __forceinline__ float p4_conv_at(const float * y, const float * cs, const float * w4, int row, int c) {
    const float * wc = w4 + (size_t) c * 4;
    const float o = wc[0] * p4_conv_in(y, cs, row - 3, c) + wc[1] * p4_conv_in(y, cs, row - 2, c) +
                    wc[2] * p4_conv_in(y, cs, row - 1, c) + wc[3] * y[(size_t) row * P4_NQ + c];
    return qr_silu(o);
}
// the window after the chunk: its last three inputs (cs is read before it is written)
__global__ void __launch_bounds__(256) k4_gdn_commit(const float * y, float * cs, int m) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= QR_CCHL) return;
    const float a = p4_conv_in(y, cs, m - 3, c), b = p4_conv_in(y, cs, m - 2, c), d = p4_conv_in(y, cs, m - 1, c);
    cs[c] = a; cs[QR_CCHL + c] = b; cs[2 * QR_CCHL + c] = d;
}
// Fused conv + l2-norm prep (qwen35 pf_conv_prep): only v channels are stored to conv; q/k go straight to qn/kn
__global__ void __launch_bounds__(256) k4_gdn_conv_prep(
        const float * __restrict__ y, const float * __restrict__ cs, const float * __restrict__ w4,
        const float * __restrict__ ba, const float * __restrict__ dt, const float * __restrict__ a_,
        float eps, float * __restrict__ conv, float * __restrict__ qn, float * __restrict__ kn,
        float * __restrict__ beta, float * __restrict__ dec) {
    __shared__ float red[4];
    const int row = blockIdx.x, t = threadIdx.x, wave = t >> 6, lane = t & 63;
    for (int c = 2 * QR_HKL * SS + t; c < QR_CCHL; c += 256)
        conv[(size_t) row * QR_CCHL + c] = p4_conv_at(y, cs, w4, row, c);
    for (int h = 0; h < QR_HKL; h++) {
        const int vec = wave >> 1;
        const int e = (wave & 1) * 64 + lane;
        const float x = p4_conv_at(y, cs, w4, row, vec * QR_HKL * SS + h * SS + e);
        float s = x * x;
        #pragma unroll
        for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
        __syncthreads();
        if (lane == 0) red[wave] = s;
        __syncthreads();
        const float n = vec == 0 ? red[0] + red[1] : red[2] + red[3];
        const float v = x / sqrtf(n + eps);
        if (vec == 0) qn[((size_t) row * QR_HKL + h) * SS + e] = v;
        else          kn[((size_t) row * QR_HKL + h) * SS + e] = v;
    }
    if (t < QR_HVL) {
        beta[row * QR_HVL + t] = qr_sigm(ba[(size_t) row * 2 * QR_HVL + t]);
        const float a = ba[(size_t) row * 2 * QR_HVL + QR_HVL + t] + dt[t];
        const float sp = a > 20.f ? a : log1pf(expf(a));
        dec[row * QR_HVL + t] = expf(sp * a_[t]);
    }
}
#if Q4_TP == 4
// TP4 DeltaNet recurrence: 32 blocks of 4 value cols per head = 256 blocks (4.27 waves/CU, zero 3rd-wave tail!),
// 16 k-bands of 8 (s[8] -> ~48 VGPRs, 4+ waves/CU concurrent), double-buffered loads.
struct p4_dn_in8 { float k[8], q[8], v, bt, dc; };
__device__ __forceinline__ void p4_dn_load8(p4_dn_in8 & a, const float * __restrict__ qn, const float * __restrict__ kn,
                                            const float * __restrict__ conv, const float * __restrict__ beta,
                                            const float * __restrict__ dec, int row, int h, int kh, int r, int j) {
    const float * kr = kn + ((size_t) row * QR_HKL + kh) * SS + r * 8;
    const float * qr = qn + ((size_t) row * QR_HKL + kh) * SS + r * 8;
    const float4 x0 = *(const float4 *) kr, x1 = *(const float4 *) (kr + 4);
    const float4 y0 = *(const float4 *) qr, y1 = *(const float4 *) (qr + 4);
    a.k[0] = x0.x; a.k[1] = x0.y; a.k[2] = x0.z; a.k[3] = x0.w;
    a.k[4] = x1.x; a.k[5] = x1.y; a.k[6] = x1.z; a.k[7] = x1.w;
    a.q[0] = y0.x; a.q[1] = y0.y; a.q[2] = y0.z; a.q[3] = y0.w;
    a.q[4] = y1.x; a.q[5] = y1.y; a.q[6] = y1.z; a.q[7] = y1.w;
    a.v = conv[(size_t) row * QR_CCHL + 2 * QR_HKL * SS + h * SS + j];
    a.bt = beta[(size_t) row * QR_HVL + h];
    a.dc = dec[(size_t) row * QR_HVL + h];
}
__device__ __forceinline__ float p4_band16_sum(float x) {
    x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 8, 64);
    x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 32, 64);
    return x;
}
__device__ __forceinline__ void p4_dn_row8(float (&s)[8], const p4_dn_in8 & a, float * o, int row, int h, int r, int j) {
    #pragma unroll
    for (int i = 0; i < 8; i++) s[i] = s[i] * a.dc;
    float p = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) p = __builtin_fmaf(s[i], a.k[i], p);
    const float sk = p4_band16_sum(p);
    const float d = (a.v - sk) * a.bt;
    float p2 = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        s[i] = __builtin_fmaf(a.k[i], d, s[i]);
        p2 = __builtin_fmaf(s[i], a.q[i], p2);
    }
    const float oj = p4_band16_sum(p2);
    if (r == 0) o[((size_t) row * QR_HVL + h) * SS + j] = oj * (1.f / sqrtf((float) SS));
}
__global__ void __launch_bounds__(64, 4) k4_gdn_scan(const float * __restrict__ qn, const float * __restrict__ kn,
                                                     const float * __restrict__ conv, const float * __restrict__ beta,
                                                     const float * __restrict__ dec, float * __restrict__ state,
                                                     float * __restrict__ out, int m) {
    const int h = blockIdx.x / 32, cg = blockIdx.x % 32, lane = threadIdx.x;
    const int r = lane >> 2, jl = lane & 3, j = cg * 4 + jl, kh = h % QR_HKL;
    float * st = state + (size_t) h * SS * SS;
    float s[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) s[i] = st[(r * 8 + i) * SS + j];
    p4_dn_in8 a, b;
    if (m > 0) p4_dn_load8(a, qn, kn, conv, beta, dec, 0, h, kh, r, j);
    int row = 0;
    for (; row + 1 < m; row += 2) {
        p4_dn_load8(b, qn, kn, conv, beta, dec, row + 1, h, kh, r, j);
        p4_dn_row8(s, a, out, row, h, r, j);
        if (row + 2 < m) p4_dn_load8(a, qn, kn, conv, beta, dec, row + 2, h, kh, r, j);
        p4_dn_row8(s, b, out, row + 1, h, r, j);
    }
    if (row < m) p4_dn_row8(s, a, out, row, h, r, j);
    #pragma unroll
    for (int i = 0; i < 8; i++) st[(r * 8 + i) * SS + j] = s[i];
}
#else
// DeltaNet recurrence: 16 blocks of 8 value cols per head = 256 blocks (4.27 waves/CU, all concurrent),
// 8 k-bands of 16 (s[16] -> ~96 VGPRs, halves serial FMA chain per row!), double-buffered loads.
struct p4_dn_in { float k[16], q[16], v, bt, dc; };
__device__ __forceinline__ void p4_dn_load(p4_dn_in & a, const float * __restrict__ qn, const float * __restrict__ kn,
                                           const float * __restrict__ conv, const float * __restrict__ beta,
                                           const float * __restrict__ dec, int row, int h, int kh, int r, int j) {
    const float * kr = kn + ((size_t) row * QR_HKL + kh) * SS + r * 16;
    const float * qr = qn + ((size_t) row * QR_HKL + kh) * SS + r * 16;
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float4 x = *(const float4 *) (kr + i), y = *(const float4 *) (qr + i);
        a.k[i] = x.x; a.k[i + 1] = x.y; a.k[i + 2] = x.z; a.k[i + 3] = x.w;
        a.q[i] = y.x; a.q[i + 1] = y.y; a.q[i + 2] = y.z; a.q[i + 3] = y.w;
    }
    a.v = conv[(size_t) row * QR_CCHL + 2 * QR_HKL * SS + h * SS + j];
    a.bt = beta[(size_t) row * QR_HVL + h];
    a.dc = dec[(size_t) row * QR_HVL + h];
}
__device__ __forceinline__ float p4_band8_sum(float x) {
    x += __shfl_xor(x, 8, 64);
    x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 32, 64);
    return x;
}
__device__ __forceinline__ void p4_dn_row(float (&s)[16], const p4_dn_in & a, float * o, int row, int h, int r, int j) {
    #pragma unroll
    for (int i = 0; i < 16; i++) s[i] = s[i] * a.dc;
    float p = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; i++) p = __builtin_fmaf(s[i], a.k[i], p);
    const float sk = p4_band8_sum(p);
    const float d = (a.v - sk) * a.bt;
    float p2 = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        s[i] = __builtin_fmaf(a.k[i], d, s[i]);
        p2 = __builtin_fmaf(s[i], a.q[i], p2);
    }
    const float oj = p4_band8_sum(p2);
    if (r == 0) o[((size_t) row * QR_HVL + h) * SS + j] = oj * (1.f / sqrtf((float) SS));
}
__global__ void __launch_bounds__(64, 2) k4_gdn_scan(const float * __restrict__ qn, const float * __restrict__ kn,
                                                     const float * __restrict__ conv, const float * __restrict__ beta,
                                                     const float * __restrict__ dec, float * __restrict__ state,
                                                     float * __restrict__ out, int m) {
    const int h = blockIdx.x / 16, cg = blockIdx.x % 16, lane = threadIdx.x;
    const int r = lane >> 3, jl = lane & 7, j = cg * 8 + jl, kh = h % QR_HKL;
    float * st = state + (size_t) h * SS * SS;
    float s[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) s[i] = st[(r * 16 + i) * SS + j];
    p4_dn_in a, b;
    if (m > 0) p4_dn_load(a, qn, kn, conv, beta, dec, 0, h, kh, r, j);
    int row = 0;
    for (; row + 1 < m; row += 2) {
        p4_dn_load(b, qn, kn, conv, beta, dec, row + 1, h, kh, r, j);
        p4_dn_row(s, a, out, row, h, r, j);
        if (row + 2 < m) p4_dn_load(a, qn, kn, conv, beta, dec, row + 2, h, kh, r, j);
        p4_dn_row(s, b, out, row + 1, h, r, j);
    }
    if (row < m) p4_dn_row(s, a, out, row, h, r, j);
    #pragma unroll
    for (int i = 0; i < 16; i++) st[(r * 16 + i) * SS + j] = s[i];
}
#endif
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
// q (heads 0 .. HQL-1 -> q16) and k (head HQL -> kc, vc): RMS norm, rope, f16 store.
// With rope3 (per prompt position, absolute) pair i of row r ropes at rope3's (t, y, x)
// chosen by i % 3 - the imrope sections - and at pos without it.
template <bool KV_ONLY = false, bool KV_Q8 = false>
__global__ void __launch_bounds__(HD) k4_attn_prep(const float * __restrict__ qg, const float * __restrict__ kr,
                                                   const float * __restrict__ vr, const float * __restrict__ qnw,
                                                   const float * __restrict__ knw, __half * __restrict__ q16,
                                                   __half * __restrict__ kc, __half * __restrict__ vc,
                                                   int p0, float base, float eps, const int * rope3 = nullptr,
                                                   const int * __restrict__ ptab = nullptr,
                                                   int8_t * __restrict__ kc_q = nullptr, __half * __restrict__ kc_s = nullptr,
                                                   int8_t * __restrict__ vc_q = nullptr, __half * __restrict__ vc_s = nullptr) {
    __shared__ float sx[HD], red[HD / 64];
    constexpr int heads = KV_ONLY ? 1 : QR_HQL + 1;
    const int row = blockIdx.x / heads, h = KV_ONLY ? QR_HQL : blockIdx.x % heads;
    const int t = threadIdx.x, pos = p0 + row;
    const float * src = h < QR_HQL ? qg + (size_t) row * QR_HQL * 2 * HD + (size_t) h * 2 * HD : nullptr;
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
        const int rpos = rope3 ? rope3[3 * (p0 + row) + i % 3] : pos;
        const float th = (float) rpos * powf(base, -2.f * i / ROPE);
        const float c = cosf(th), sn = sinf(th);
        o = t < ROPE / 2 ? sx[i] * c - sx[i + ROPE / 2] * sn : sx[i] * sn + sx[i + ROPE / 2] * c;
    }
    if (h < QR_HQL) q16[((size_t) row * QR_HQL + h) * HD + t] = __float2half(o);
    else {
        const int pr = q4_phys_row(ptab, pos);
        if constexpr (KV_Q8) {
            q4_kv_store_q8(o, kc_q, kc_s, (size_t) pr, t);
            q4_kv_store_q8(vr[(size_t) row * HD + t], vc_q, vc_s, (size_t) pr, t);
        } else {
            kc[(size_t) pr * HD + t] = __float2half(o);
            vc[(size_t) pr * HD + t] = __float2half(vr[(size_t) row * HD + t]);
        }
    }
}

typedef _Float16 p4_h2 __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ void p4_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
// Sparse prefill: for each 64-row query tile, the 16-key tiles at least one of its rows can
// see under p4_flash2's mask, in key order. p4_flash2 walks only these; a tile every row masks
// adds exact zeros (p = 0, corr = 1), so skipping it leaves the output bit-identical.
constexpr int P4_QB = 64, P4_KT = 16;
__global__ void __launch_bounds__(256) p4_tile_list(const uint8_t * __restrict__ keep, int p0, int n,
        int first_sparse, int index_stride, int * __restrict__ list, int * __restrict__ count, int list_stride) {
    __shared__ int wsum[4];
    const int qt = blockIdx.x, t = threadIdx.x, lane = t & 63, w = t >> 6;
    const int m0 = qt * P4_QB, rows = min(P4_QB, n - m0);
    const int kmax = p0 + m0 + rows - 1, ntk = kmax / P4_KT + 1;
    const int q0 = p0 + m0;                       // the tile's first query position
    const bool dense = q0 < first_sparse;          // a dense row sees every key tile
    const int c0 = (q0 + 1) / CRATIO;              // pools from here on are visible to every row
    int * out = list + (size_t) qt * list_stride;
    int total = 0;
    for (int base = 0; base < ntk; base += 256) {
        const int k = base + t;
        bool vis = false;
        if (k < ntk) {
            vis = dense || k * (P4_KT / CRATIO) + (P4_KT / CRATIO - 1) >= c0;
            if (!vis) {
                const uint8_t * kr = keep + (size_t) (q0 - first_sparse) * index_stride + k * (P4_KT / CRATIO);
                for (int r = 0; r < rows && !vis; r++) {   // byte loads: the stride (max_ctx / 4) may be odd
                    const uint8_t * kp = kr + (size_t) r * index_stride;
                    vis = (kp[0] | kp[1] | kp[2] | kp[3]) != 0;
                }
            }
        }
        const unsigned long long b = __ballot(vis);
        if (lane == 0) wsum[w] = __popcll(b);
        __syncthreads();
        int off = total;
        for (int i = 0; i < w; i++) off += wsum[i];
        const int blk = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        if (vis) out[off + __popcll(b & ((1ull << lane) - 1ull))] = k;
        total += blk;
        __syncthreads();
    }
    if (t == 0) count[qt] = total;
}

// p4_flash2: qwen35's register-tiled f16 causal attention (HD 256, 1 KV head/card, 8 Q heads/card)
template <bool KV_Q8 = false>
__global__ void __launch_bounds__(512, 1) p4_flash2(
        const __half * __restrict__ q16, const __half * __restrict__ kv_k, const __half * __restrict__ kv_v,
        const float * __restrict__ qg, int p0, int n, float * __restrict__ out,
        const uint8_t * keep, int first_sparse, int index_stride,
        const int * __restrict__ tiles, const int * __restrict__ tcount, int tstride,
        const int * __restrict__ ptab = nullptr,
        const int8_t * __restrict__ kv_kq = nullptr, const __half * __restrict__ kv_ks = nullptr,
        const int8_t * __restrict__ kv_vq = nullptr, const __half * __restrict__ kv_vs = nullptr) {
    constexpr int KT = 16, KS = 264, KSQ = 272, NW = 8, NT = 512, DW = 256 / NW, QB = 64, QL = 2, KG = 2, KL = KT / KG;
    __shared__ __attribute__((aligned(16))) __half Ks[KT * KS], Vs[KT * KS];
    __shared__ __attribute__((aligned(16))) __half Ks_s[KT][NW];
    __shared__ __attribute__((aligned(16))) float Sp[NW][QB][KT];
    auto spc = [](int q, int c) { return c ^ ((q >> 1) & 3); };
    auto qkey = [](int kg, int j) { return kg * KL + j; };
    auto kcol = [](int row, int col) { return col ^ ((row / KL) * 8); };
    __shared__ __attribute__((aligned(16))) p4_h2 Pt[KT / 2][QB + 4];
    __shared__ __attribute__((aligned(16))) float cr[QB], ls[QB];
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 63;
    const int w = __builtin_amdgcn_readfirstlane(t >> 6);
    const int m0 = (gridDim.y - 1 - blockIdx.y) * QB;
    const int kmax = p0 + min(m0 + QB - 1, n - 1);
    const int qg_i = lane / KG, kg = lane % KG;
    p4_h2 qv[QL][DW / 2];
    uint32_t qv_q[QL][8];
    float qv_s[QL];
    #pragma unroll
    for (int r = 0; r < QL; r++) {
        const int m = m0 + qg_i + (QB / QL) * r;
        const __half * src_h = q16 + ((size_t) (m < n ? m : 0) * QR_HQL + h) * HD + w * DW;
        if constexpr (KV_Q8) {
            if (m < n) {
                qv_s[r] = __half2float(q4_quant_q_block32_h(src_h, qv_q[r]));
            } else {
                #pragma unroll
                for (int i = 0; i < 8; i++) qv_q[r][i] = 0u;
                qv_s[r] = 0.f;
            }
        } else {
            const p4_h2 * src = (const p4_h2 *) src_h;
            #pragma unroll
            for (int i = 0; i < DW / 2; i++) qv[r][i] = m < n ? src[i] : p4_h2{ 0, 0 };
        }
    }
    const int sq = t >> 3, sqpos = p0 + m0 + sq;
    float mx = -INFINITY, l = 0.f;
    const int pq = (lane / (DW / 8)) * 4, pd = w * DW + (lane % (DW / 8)) * 8;
    float o[4][8];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int d = 0; d < 8; d++) o[i][d] = 0.f;
    constexpr int LPT = KT * 32 / NT;
    uint4 nk[LPT];
    uint2 ve = make_uint2(0, 0), vo = make_uint2(0, 0);
    uint2 nk_q[LPT];
    __half nk_s[LPT];
    unsigned ve_q = 0u, vo_q = 0u;
    __half ve_s = __float2half(0.f), vo_s = __float2half(0.f);
    auto load = [&](int kt) {
        const int pb = q4_phys_row(ptab, kt);
        if constexpr (KV_Q8) {
            #pragma unroll
            for (int u = 0; u < LPT; u++) {
                const int idx = t + u * NT, lk = idx >> 5, lc = (idx & 31) * 8;
                nk_q[u] = make_uint2(0, 0);
                nk_s[u] = __float2half(0.f);
                if (kt + lk <= kmax) {
                    const int pr = pb + lk;
                    nk_q[u] = *(const uint2 *) (kv_kq + (size_t) pr * HD + lc);
                    nk_s[u] = kv_ks[(size_t) pr * (HD / 32) + (lc >> 5)];
                }
            }
            {
                const int ke = kt + 2 * w, dd = lane * 4, vb = lane >> 3;
                ve_q = vo_q = 0u;
                ve_s = vo_s = __float2half(0.f);
                if (ke <= kmax) {
                    const int pr = pb + 2 * w;
                    ve_q = *(const unsigned *) (kv_vq + (size_t) pr * HD + dd);
                    ve_s = kv_vs[(size_t) pr * (HD / 32) + vb];
                }
                if (ke + 1 <= kmax) {
                    const int pr = pb + 2 * w + 1;
                    vo_q = *(const unsigned *) (kv_vq + (size_t) pr * HD + dd);
                    vo_s = kv_vs[(size_t) pr * (HD / 32) + vb];
                }
            }
        } else {
            #pragma unroll
            for (int u = 0; u < LPT; u++) {
                const int idx = t + u * NT, lk = idx >> 5, lc = (idx & 31) * 8;
                nk[u] = make_uint4(0, 0, 0, 0);
                if (kt + lk <= kmax) nk[u] = *(const uint4 *) (kv_k + (size_t) (pb + lk) * HD + lc);
            }
            {
                const int ke = kt + 2 * w, dd = lane * 4;
                ve = vo = make_uint2(0, 0);
                if (ke <= kmax)     ve = *(const uint2 *) (kv_v + (size_t) (pb + 2 * w) * HD + dd);
                if (ke + 1 <= kmax) vo = *(const uint2 *) (kv_v + (size_t) (pb + 2 * w + 1) * HD + dd);
            }
        }
    };
    auto storeK = [&]() {
        int8_t * Ksq = (int8_t *) Ks;
        #pragma unroll
        for (int u = 0; u < LPT; u++) {
            const int idx = t + u * NT, lk = idx >> 5, lc = (idx & 31) * 8;
            if constexpr (KV_Q8) {
                *(uint2 *) &Ksq[lk * KSQ + lc] = nk_q[u];
                if ((lc & 31) == 0) Ks_s[lk][lc >> 5] = nk_s[u];
            } else {
                *(uint4 *) &Ks[lk * KS + kcol(lk, lc)] = nk[u];
            }
        }
    };
    const int * tl = tiles ? tiles + (size_t) (m0 / QB) * tstride : nullptr;
    const int ntl = tl ? tcount[m0 / QB] : kmax / KT + 1;
    if (ntl > 0) load(tl ? __builtin_amdgcn_readfirstlane(tl[0]) * KT : 0);
    for (int i = 0; i < ntl; i++) {
        const int kt = tl ? __builtin_amdgcn_readfirstlane(tl[i]) * KT : i * KT;
        p4_lds_barrier();
        {
            auto lo = [](uint32_t a, uint32_t b) { return __builtin_amdgcn_perm(b, a, 0x05040100u); };
            auto hi = [](uint32_t a, uint32_t b) { return __builtin_amdgcn_perm(b, a, 0x07060302u); };
            if constexpr (KV_Q8) {
                const uint2 ve_h = q4_kv_dequant4(ve_q, ve_s);
                const uint2 vo_h = q4_kv_dequant4(vo_q, vo_s);
                *(uint4 *) ((uint32_t *) Vs + w * KS + lane * 4) =
                    make_uint4(lo(ve_h.x, vo_h.x), hi(ve_h.x, vo_h.x), lo(ve_h.y, vo_h.y), hi(ve_h.y, vo_h.y));
            } else {
                *(uint4 *) ((uint32_t *) Vs + w * KS + lane * 4) =
                    make_uint4(lo(ve.x, vo.x), hi(ve.x, vo.x), lo(ve.y, vo.y), hi(ve.y, vo.y));
            }
        }
        storeK();
        p4_lds_barrier();
        if (i + 1 < ntl) load(tl ? __builtin_amdgcn_readfirstlane(tl[i + 1]) * KT : kt + KT);
        {
            float s[QL][KL];
            #pragma unroll
            for (int r = 0; r < QL; r++)
                #pragma unroll
                for (int j = 0; j < KL; j++) s[r][j] = 0.f;
            if constexpr (KV_Q8) {
                const int8_t * Ksq = (const int8_t *) Ks;
                const uint4 qa0 = make_uint4(qv_q[0][0], qv_q[0][1], qv_q[0][2], qv_q[0][3]);
                const uint4 qb0 = make_uint4(qv_q[0][4], qv_q[0][5], qv_q[0][6], qv_q[0][7]);
                const uint4 qa1 = make_uint4(qv_q[1][0], qv_q[1][1], qv_q[1][2], qv_q[1][3]);
                const uint4 qb1 = make_uint4(qv_q[1][4], qv_q[1][5], qv_q[1][6], qv_q[1][7]);
                #pragma unroll
                for (int j = 0; j < KL; j++) {
                    const int row = qkey(kg, j);
                    const uint4 k0 = *(const uint4 *) &Ksq[row * KSQ + w * DW + 0];
                    const uint4 k1 = *(const uint4 *) &Ksq[row * KSQ + w * DW + 16];
                    const float ks = __half2float(Ks_s[row][w]);
                    s[0][j] = (float) q4_dot32_q8(qa0, qb0, k0, k1) * (qv_s[0] * ks);
                    s[1][j] = (float) q4_dot32_q8(qa1, qb1, k0, k1) * (qv_s[1] * ks);
                }
            } else {
                constexpr int NS = DW / 8 * KL;
                // Load one score fragment at a time to limit VGPR pressure.
                #pragma unroll
                for (int it = 0; it < NS; it++) {
                    const int c = it / KL, j = it % KL;
                    const int row = qkey(kg, j);
                    const uint4 k4 = *(const uint4 *) &Ks[row * KS + kcol(row, w * DW + c * 8)];
                    const uint32_t kk[4] = { k4.x, k4.y, k4.z, k4.w };
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const p4_h2 k2 = __builtin_bit_cast(p4_h2, kk[u]);
                        #pragma unroll
                        for (int r = 0; r < QL; r++) s[r][j] = __builtin_amdgcn_fdot2(qv[r][c * 4 + u], k2, s[r][j], false);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < QL; r++)
                #pragma unroll
                for (int j = 0; j < KL; j += 4)
                    *(float4 *) &Sp[w][qg_i + (QB / QL) * r][4 * spc(qg_i + (QB / QL) * r, (kg * KL + j) >> 2)] =
                        make_float4(s[r][j], s[r][j + 1], s[r][j + 2], s[r][j + 3]);
        }
        p4_lds_barrier();
        {
            int lid = __lane_id();
            asm volatile("" : "+v"(lid));
            const int sk = (lid & 7) * 2, sq_ = w * 8 + (lid >> 3);
            const int sp_col = 4 * spc(sq_, sk >> 2) + (sk & 3);
            float a2[2] = { 0.f, 0.f };
            #pragma unroll
            for (int v = 0; v < NW; v += 4) {
                const float2 f0 = *(const float2 *) &Sp[v + 0][sq_][sp_col];
                const float2 f1 = *(const float2 *) &Sp[v + 1][sq_][sp_col];
                const float2 f2 = *(const float2 *) &Sp[v + 2][sq_][sp_col];
                const float2 f3 = *(const float2 *) &Sp[v + 3][sq_][sp_col];
                a2[0] = (((a2[0] + f0.x) + f1.x) + f2.x) + f3.x;
                a2[1] = (((a2[1] + f0.y) + f1.y) + f2.y) + f3.y;
            }
            static_assert(KT % CRATIO == 0 && CRATIO % 2 == 0);
            // Both keys in the lane's pair share one pool. Only the causal check is per key.
            const int key = kt + sk, pool = key / CRATIO;
            const bool visible = key <= sqpos &&
                (!keep || sqpos < first_sparse || sqpos > kmax || pool >= (sqpos + 1) / CRATIO ||
                 keep[(size_t) (sqpos - first_sparse) * index_stride + pool]);
            constexpr float scale = 1.4426950408889634f / 16.f;
            const float x[2] = { visible ? a2[0] * scale : -INFINITY,
                                 visible && key < sqpos ? a2[1] * scale : -INFINITY };
            float tm = fmaxf(x[0], x[1]);
            tm = fmaxf(tm, qz_dpp<0xb1, false>(tm)); tm = fmaxf(tm, qz_dpp<0x4e, false>(tm)); tm = fmaxf(tm, qz_dpp<0x141, false>(tm));
            const float nm = fmaxf(mx, tm);
            const float corr = mx == -INFINITY ? 0.f : __builtin_amdgcn_exp2f(mx - nm);
            float ps = 0.f, pr[2];
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                float p = x[u] == -INFINITY ? 0.f : __builtin_amdgcn_exp2f(x[u] - nm);
                p = (float) (_Float16) p;
                pr[u] = p;
                ps += p;
            }
            Pt[sk >> 1][sq_] = p4_h2{ (_Float16) pr[0], (_Float16) pr[1] };
            ps += qz_dpp<0xb1, false>(ps); ps += qz_dpp<0x4e, false>(ps); ps += qz_dpp<0x141, false>(ps);
            l = l * corr + ps;
            mx = nm;
            if ((t & 7) == 0) cr[sq_] = corr;
        }
        p4_lds_barrier();
        {
            const float4 c4 = *(const float4 *) &cr[pq];
            const float cc[4] = { c4.x, c4.y, c4.z, c4.w };
            if (__any(fminf(fminf(cc[0], cc[1]), fminf(cc[2], cc[3])) != 1.f))
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    #pragma unroll
                    for (int d = 0; d < 8; d++) o[i][d] *= cc[i];
            #pragma unroll 2
            for (int j = 0; j < KT / 2; j++) {
                const uint4 pp = *(const uint4 *) &Pt[j][pq];
                const p4_h2 p2[4] = { __builtin_bit_cast(p4_h2, pp.x), __builtin_bit_cast(p4_h2, pp.y),
                                      __builtin_bit_cast(p4_h2, pp.z), __builtin_bit_cast(p4_h2, pp.w) };
                const uint4 va = *(const uint4 *) ((const uint32_t *) Vs + j * KS + pd);
                const uint4 vb = *(const uint4 *) ((const uint32_t *) Vs + j * KS + pd + 4);
                const uint32_t vv[8] = { va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w };
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    #pragma unroll
                    for (int d = 0; d < 8; d++) o[i][d] = __builtin_amdgcn_fdot2(p2[i], __builtin_bit_cast(p4_h2, vv[d]), o[i][d], false);
            }
        }
    }
    if ((t & 7) == 0) ls[sq] = l;
    p4_lds_barrier();
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int m = m0 + pq + i;
        if (m >= n) continue;
        const float il = 1.f / ls[pq + i];
        const float * g = qg + (size_t) m * QR_HQL * 2 * HD + h * 2 * HD + HD + pd;
        float * dst = out + (size_t) m * QR_HQL * HD + h * HD + pd;
        #pragma unroll
        for (int d = 0; d < 8; d++) dst[d] = o[i][d] * il * qr_sigm(g[d]);
    }
}

// Compact each sparse query row's keep mask into its ascending list of kept pools (<= QSA_KEEP).
__global__ void __launch_bounds__(256) k4_qsa_compact_rows(
        const uint8_t * __restrict__ keep, int first_sparse, int index_stride, int * __restrict__ glist) {
    const int r = blockIdx.x;
    const int complete = (first_sparse + r + 1) / CRATIO;
    qsa_compact<256>(keep + (size_t) r * index_stride, complete, glist + (size_t) r * (QSA_KEEP + 1));
}

// O(1)-in-context gather-based sparse prefill flash attention: 1 block per query row,
// 4 waves (256 threads) = 2 Q heads per wave sharing each 16 KB half-tile in LDS (<= 19 KB -> 2-3 WGs/CU).
template <bool KV_Q8 = false>
__global__ void __launch_bounds__(256, 3) p4_flash_gather(
        const __half * __restrict__ q16, const __half * __restrict__ kv_k, const __half * __restrict__ kv_v,
        const float * __restrict__ qg, int p0, int first_sparse, const int * __restrict__ glist_all,
        float * __restrict__ out, const int * __restrict__ ptab = nullptr,
        const int8_t * __restrict__ kv_kq = nullptr, const __half * __restrict__ kv_ks = nullptr,
        const int8_t * __restrict__ kv_vq = nullptr, const __half * __restrict__ kv_vs = nullptr) {
    __shared__ __attribute__((aligned(16))) __half buf[Q4_FL_TP * (HD / 2)];
    __shared__ __attribute__((aligned(16))) __half pw[8 * Q4_FL_TP];
    __shared__ __attribute__((aligned(16))) __half ks_buf[KV_Q8 ? Q4_FL_TP * (HD / 32) : 1];
    __shared__ int s_pbase[QSA_KEEP + 1];
    __builtin_amdgcn_s_dcache_inv();
    const int r = blockIdx.x;
    const int pos = first_sparse + r;
    const int m = pos - p0;
    const int tid = threadIdx.x, w = tid >> 6, lane = tid & 63;
    const int h0 = (QR_HQL == 4) ? w : (w * 2), h1 = (QR_HQL == 4) ? (w + 4) : (h0 + 1);
    const int * glist = glist_all + (size_t) r * (QSA_KEEP + 1);
    const int nkp = glist[0], plim = pos + 1, c4 = (plim / CRATIO) * CRATIO;
    const int npv = nkp * CRATIO + (plim - c4);
    const int ntile = (npv + Q4_FL_TP - 1) / Q4_FL_TP;
    const int d0 = lane * 4;
    constexpr float SC = 0.0625f * 1.4426950408889634f;
    const __half * qrow0 = q16 + ((size_t) m * QR_HQL + __builtin_amdgcn_readfirstlane(h0)) * HD;
    const __half * qrow1 = q16 + ((size_t) m * QR_HQL + __builtin_amdgcn_readfirstlane(QR_HQL == 4 ? h0 : h1)) * HD;
    __half * prow0 = pw + (size_t) h0 * Q4_FL_TP;
    __half * prow1 = pw + (size_t) h1 * Q4_FL_TP;
    float m_run0 = Q4_FBIG, l_ln0 = 0.f, a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
    float m_run1 = Q4_FBIG, l_ln1 = 0.f, a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;
    if (ntile > 0) {
        int qq0_lane = 0, qq1_lane = 0;
        float qs0_lane = 0.f, qs1_lane = 0.f;
        if constexpr (KV_Q8) {
            const int qb = lane >> 3, qi = lane & 7;
            uint32_t qblk[8];
            qs0_lane = __half2float(q4_quant_q_block32_h(qrow0 + qb * 32, qblk));
            qq0_lane = (int) (qi == 0 ? qblk[0] : qi == 1 ? qblk[1] : qi == 2 ? qblk[2] : qi == 3 ? qblk[3]
                            : qi == 4 ? qblk[4] : qi == 5 ? qblk[5] : qi == 6 ? qblk[6] : qblk[7]);
            if constexpr (QR_HQL > 4) {
                qs1_lane = __half2float(q4_quant_q_block32_h(qrow1 + qb * 32, qblk));
                qq1_lane = (int) (qi == 0 ? qblk[0] : qi == 1 ? qblk[1] : qi == 2 ? qblk[2] : qi == 3 ? qblk[3]
                                : qi == 4 ? qblk[4] : qi == 5 ? qblk[5] : qi == 6 ? qblk[6] : qblk[7]);
            }
        }
        if (tid < nkp) s_pbase[tid] = q4_phys_row(ptab, glist[1 + tid] * CRATIO);
        if (tid + 256 < nkp) s_pbase[tid + 256] = q4_phys_row(ptab, glist[1 + tid + 256] * CRATIO);
        if (tid == 0) s_pbase[nkp] = (plim > c4) ? q4_phys_row(ptab, c4) : 0;
        __syncthreads();
        const int kp0 = tid >> 3, kp1 = kp0 + 32, kc = tid & 7;
        const int kp_q8 = tid >> 2, kc_q8 = tid & 3;
        const int vk = tid >> 4, vc = tid & 15;
        cy_v4 rk0, rk1, rk2, rk3;
        uint4 kq4_0, kq4_1, kq4_2, kq4_3;
        uint2 rq0, rq1, rq2, rq3;
        __half rs0, rs1, rs2, rs3;
        auto to_v4 = [](uint4 u) { return cy_v4{ u.x, u.y, u.z, u.w }; };
#define PF_LOAD_K(tl_, doff_) do { \
            if constexpr (KV_Q8) { \
                const int pk_ = min((tl_) * Q4_FL_TP + kp_q8, npv - 1); \
                const int r_ = s_pbase[pk_ >> 2] + (pk_ & 3); \
                const int8_t * s_ = kv_kq + (size_t) r_ * HD + kc_q8 * 64; \
                kq4_0 = *(const uint4 *) (s_ + 0);  kq4_1 = *(const uint4 *) (s_ + 16); \
                kq4_2 = *(const uint4 *) (s_ + 32); kq4_3 = *(const uint4 *) (s_ + 48); \
                rs0 = kv_ks[(size_t) r_ * (HD / 32) + kc_q8 * 2 + 0]; \
                rs1 = kv_ks[(size_t) r_ * (HD / 32) + kc_q8 * 2 + 1]; \
            } else { \
                const int pk0_ = min((tl_) * Q4_FL_TP + kp0, npv - 1); \
                const int pk1_ = min((tl_) * Q4_FL_TP + kp1, npv - 1); \
                const int r0_ = s_pbase[pk0_ >> 2] + (pk0_ & 3); \
                const int r1_ = s_pbase[pk1_ >> 2] + (pk1_ & 3); \
                const __half * s0_ = kv_k + (size_t) r0_ * HD + (doff_) + kc * 8; \
                const __half * s1_ = kv_k + (size_t) r1_ * HD + (doff_) + kc * 8; \
                rk0 = *(const cy_v4 *) (s0_); rk1 = *(const cy_v4 *) (s0_ + 64); \
                rk2 = *(const cy_v4 *) (s1_); rk3 = *(const cy_v4 *) (s1_ + 64); \
            } } while (0)
#define PF_STORE_K() do { \
            if constexpr (KV_Q8) { \
                const int x_ = kp_q8 & 7; \
                int8_t * d_ = (int8_t *) buf + kp_q8 * HD; \
                const int c0_ = kc_q8 * 4; \
                *(uint4 *) (d_ + (((c0_ + 0) ^ x_) * 16)) = kq4_0; \
                *(uint4 *) (d_ + (((c0_ + 1) ^ x_) * 16)) = kq4_1; \
                *(uint4 *) (d_ + (((c0_ + 2) ^ x_) * 16)) = kq4_2; \
                *(uint4 *) (d_ + (((c0_ + 3) ^ x_) * 16)) = kq4_3; \
                ks_buf[kp_q8 * (HD / 32) + kc_q8 * 2 + 0] = rs0; \
                ks_buf[kp_q8 * (HD / 32) + kc_q8 * 2 + 1] = rs1; \
            } else { \
                const int x_ = kp0 & 7; \
                __half * d0_ = buf + kp0 * (HD / 2); \
                __half * d1_ = buf + kp1 * (HD / 2); \
                *(cy_v4 *) (d0_ + ((kc ^ x_) * 8)) = rk0; *(cy_v4 *) (d0_ + (((kc + 8) ^ x_) * 8)) = rk1; \
                *(cy_v4 *) (d1_ + ((kc ^ x_) * 8)) = rk2; *(cy_v4 *) (d1_ + (((kc + 8) ^ x_) * 8)) = rk3; \
            } } while (0)
#define PF_LOAD_V(tl_, voff_) do { \
            const int p_ = (tl_) * Q4_FL_TP + (voff_) + 2 * vk; \
            const int p0_ = min(p_, npv - 1); \
            const int r0_ = s_pbase[p0_ >> 2] + (p0_ & 3); \
            const int r1_ = (p_ + 1 < npv) ? (r0_ + 1) : r0_; \
            if constexpr (KV_Q8) { \
                const int8_t * s0_ = kv_vq + (size_t) r0_ * HD + vc * 8; \
                const int8_t * s1_ = kv_vq + (size_t) r1_ * HD + vc * 8; \
                const int b0_ = vc >> 2; \
                rq0 = *(const uint2 *) (s0_); rq1 = *(const uint2 *) (s1_); \
                rq2 = *(const uint2 *) (s0_ + 128); rq3 = *(const uint2 *) (s1_ + 128); \
                rs0 = kv_vs[(size_t) r0_ * (HD / 32) + b0_]; \
                rs1 = kv_vs[(size_t) r1_ * (HD / 32) + b0_]; \
                rs2 = kv_vs[(size_t) r0_ * (HD / 32) + b0_ + 4]; \
                rs3 = kv_vs[(size_t) r1_ * (HD / 32) + b0_ + 4]; \
            } else { \
                const __half * s0_ = kv_v + (size_t) r0_ * HD + vc * 8; \
                const __half * s1_ = kv_v + (size_t) r1_ * HD + vc * 8; \
                rk0 = *(const cy_v4 *) (s0_); rk1 = *(const cy_v4 *) (s1_); \
                rk2 = *(const cy_v4 *) (s0_ + 128); rk3 = *(const cy_v4 *) (s1_ + 128); \
            } } while (0)
#define PF_STORE_V(tl_, voff_) do { \
            const int p_ = (tl_) * Q4_FL_TP + (voff_) + 2 * vk; \
            const unsigned int m0_ = p_ < npv ? ~0u : 0u, m1_ = p_ + 1 < npv ? ~0u : 0u; \
            __half * dst_ = buf + ((size_t) vk * HD + vc * 8) * 2; \
            if constexpr (KV_Q8) { \
                cy_fl_pair(to_v4(q4_kv_dequant8(rq0, rs0)) & m0_, to_v4(q4_kv_dequant8(rq1, rs1)) & m1_, dst_); \
                cy_fl_pair(to_v4(q4_kv_dequant8(rq2, rs2)) & m0_, to_v4(q4_kv_dequant8(rq3, rs3)) & m1_, dst_ + 16 * 8 * 2); \
            } else { \
                cy_fl_pair(rk0 & m0_, rk1 & m1_, dst_); cy_fl_pair(rk2 & m0_, rk3 & m1_, dst_ + 16 * 8 * 2); \
            } } while (0)
        auto qk_half = [&](int doff, float & s00, float & s01, float & s10, float & s11) {
            const __half * kr = buf + lane * (HD / 2);
            const int sw = lane & 7;
            #pragma unroll 1
            for (int c = 0; c < 16; c += 4) {
                const cy_v4 k0 = *(const cy_v4 *) (kr + ((c ^ sw) * 8));
                const cy_v4 k1 = *(const cy_v4 *) (kr + (((c + 1) ^ sw) * 8));
                const cy_v4 k2 = *(const cy_v4 *) (kr + (((c + 2) ^ sw) * 8));
                const cy_v4 k3 = *(const cy_v4 *) (kr + (((c + 3) ^ sw) * 8));
                const cy_v16 q0 = cy_sload16(qrow0 + doff + c * 8);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s0), cy_h2(k0.x), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s1), cy_h2(k0.y), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s2), cy_h2(k0.z), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s3), cy_h2(k0.w), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s4), cy_h2(k1.x), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s5), cy_h2(k1.y), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s6), cy_h2(k1.z), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s7), cy_h2(k1.w), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s8), cy_h2(k2.x), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s9), cy_h2(k2.y), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.sa), cy_h2(k2.z), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.sb), cy_h2(k2.w), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.sc), cy_h2(k3.x), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.sd), cy_h2(k3.y), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.se), cy_h2(k3.z), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.sf), cy_h2(k3.w), s01, false);
                if constexpr (QR_HQL > 4) {
                    const cy_v16 q1 = cy_sload16(qrow1 + doff + c * 8);
                    s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s0), cy_h2(k0.x), s10, false);
                    s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s1), cy_h2(k0.y), s11, false);
                    s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s2), cy_h2(k0.z), s10, false);
                    s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s3), cy_h2(k0.w), s11, false);
                    s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s4), cy_h2(k1.x), s10, false);
                    s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s5), cy_h2(k1.y), s11, false);
                    s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s6), cy_h2(k1.z), s10, false);
                    s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s7), cy_h2(k1.w), s11, false);
                    s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s8), cy_h2(k2.x), s10, false);
                    s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s9), cy_h2(k2.y), s11, false);
                    s10 = __builtin_amdgcn_fdot2(cy_h2(q1.sa), cy_h2(k2.z), s10, false);
                    s11 = __builtin_amdgcn_fdot2(cy_h2(q1.sb), cy_h2(k2.w), s11, false);
                    s10 = __builtin_amdgcn_fdot2(cy_h2(q1.sc), cy_h2(k3.x), s10, false);
                    s11 = __builtin_amdgcn_fdot2(cy_h2(q1.sd), cy_h2(k3.y), s11, false);
                    s10 = __builtin_amdgcn_fdot2(cy_h2(q1.se), cy_h2(k3.z), s10, false);
                    s11 = __builtin_amdgcn_fdot2(cy_h2(q1.sf), cy_h2(k3.w), s11, false);
                }
            }
        };
        auto pv_half = [&](int voff) {
            #pragma unroll 1
            for (int k8 = 0; k8 < 4; k8++) {
                const uint4 pp0 = *(const uint4 *) (prow0 + voff + k8 * 8);
                uint4 pp1;
                if constexpr (QR_HQL > 4) pp1 = *(const uint4 *) (prow1 + voff + k8 * 8);
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const uint4 vv = *(const uint4 *) (buf + ((size_t) (k8 * 4 + jj) * HD + d0) * 2);
                    const unsigned int pj0 = jj == 0 ? pp0.x : jj == 1 ? pp0.y : jj == 2 ? pp0.z : pp0.w;
                    const cy_h2_t p20 = cy_h2(pj0);
                    a00 = __builtin_amdgcn_fdot2(p20, cy_h2(vv.x), a00, false);
                    a01 = __builtin_amdgcn_fdot2(p20, cy_h2(vv.y), a01, false);
                    a02 = __builtin_amdgcn_fdot2(p20, cy_h2(vv.z), a02, false);
                    a03 = __builtin_amdgcn_fdot2(p20, cy_h2(vv.w), a03, false);
                    if constexpr (QR_HQL > 4) {
                        const unsigned int pj1 = jj == 0 ? pp1.x : jj == 1 ? pp1.y : jj == 2 ? pp1.z : pp1.w;
                        const cy_h2_t p21 = cy_h2(pj1);
                        a10 = __builtin_amdgcn_fdot2(p21, cy_h2(vv.x), a10, false);
                        a11 = __builtin_amdgcn_fdot2(p21, cy_h2(vv.y), a11, false);
                        a12 = __builtin_amdgcn_fdot2(p21, cy_h2(vv.z), a12, false);
                        a13 = __builtin_amdgcn_fdot2(p21, cy_h2(vv.w), a13, false);
                    }
                }
            }
        };
        PF_LOAD_K(0, 0);
        for (int tl = 0; tl < ntile; tl++) {
            float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
            if constexpr (KV_Q8) {
                // Single-pass full 64x256 INT8 K in LDS (zero K dequant, 2 fewer barriers/tile, 53.6 TOPS sdot4!)
                PF_STORE_K();
                __syncthreads();
                PF_LOAD_V(tl, 0);
                const int8_t * kr = (const int8_t *) buf + lane * HD;
                const int sw = lane & 7;
                #pragma unroll 1
                for (int b = 0; b < 8; ++b) {
                    const uint4 k0 = *(const uint4 *) (kr + (((b * 2 + 0) ^ sw) * 16));
                    const uint4 k1 = *(const uint4 *) (kr + (((b * 2 + 1) ^ sw) * 16));
                    const float ks = __half2float(ks_buf[lane * (HD / 32) + b]);
                    const int b8 = b * 8;
                    const uint4 qa0 = make_uint4(
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 0),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 1),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 2),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 3));
                    const uint4 qb0 = make_uint4(
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 4),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 5),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 6),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 7));
                    const float qs0 = cy_rl(qs0_lane, b8);
                    s00 += (float) q4_dot32_q8(qa0, qb0, k0, k1) * (qs0 * ks);
                    if constexpr (QR_HQL > 4) {
                        const uint4 qa1 = make_uint4(
                            (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 0),
                            (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 1),
                            (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 2),
                            (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 3));
                        const uint4 qb1 = make_uint4(
                            (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 4),
                            (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 5),
                            (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 6),
                            (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 7));
                        const float qs1 = cy_rl(qs1_lane, b8);
                        s10 += (float) q4_dot32_q8(qa1, qb1, k0, k1) * (qs1 * ks);
                    }
                }
            } else {
                PF_STORE_K();
                __syncthreads();
                PF_LOAD_K(tl, 128);
                qk_half(0, s00, s01, s10, s11);
                __syncthreads();
                PF_STORE_K();
                __syncthreads();
                PF_LOAD_V(tl, 0);
                qk_half(128, s00, s01, s10, s11);
            }
            const int p = tl * Q4_FL_TP + lane;
            {
                const float s = p < npv ? (s00 + s01) * SC : Q4_FBIG;
                const float mt = cy_fl_wmax(s);
                const float mn = fmaxf(m_run0, mt);
                if (mn > Q4_FBIG) {
                    const float al = __builtin_amdgcn_exp2f(m_run0 - mn);
                    const __half ph = __float2half(s > Q4_FBIG ? __builtin_amdgcn_exp2f(s - mn) : 0.f);
                    l_ln0 = l_ln0 * al + __half2float(ph);
                    prow0[lane] = ph;
                    if (al != 1.f) { a00 *= al; a01 *= al; a02 *= al; a03 *= al; }
                    m_run0 = mn;
                } else {
                    prow0[lane] = __float2half(0.f);
                }
            }
            if constexpr (QR_HQL > 4) {
                const float s = p < npv ? (s10 + s11) * SC : Q4_FBIG;
                const float mt = cy_fl_wmax(s);
                const float mn = fmaxf(m_run1, mt);
                if (mn > Q4_FBIG) {
                    const float al = __builtin_amdgcn_exp2f(m_run1 - mn);
                    const __half ph = __float2half(s > Q4_FBIG ? __builtin_amdgcn_exp2f(s - mn) : 0.f);
                    l_ln1 = l_ln1 * al + __half2float(ph);
                    prow1[lane] = ph;
                    if (al != 1.f) { a10 *= al; a11 *= al; a12 *= al; a13 *= al; }
                    m_run1 = mn;
                } else {
                    prow1[lane] = __float2half(0.f);
                }
            }
            __syncthreads();
            PF_STORE_V(tl, 0);
            __syncthreads();
            PF_LOAD_V(tl, 32);
            pv_half(0);
            __syncthreads();
            PF_STORE_V(tl, 32);
            __syncthreads();
            if (tl + 1 < ntile) PF_LOAD_K(tl + 1, 0);
            pv_half(32);
            if (tl + 1 < ntile) __syncthreads();
        }
#undef PF_LOAD_K
#undef PF_STORE_K
#undef PF_LOAD_V
#undef PF_STORE_V
    }
    {
        const float lsum = qr_wsum(l_ln0);
        const float il = lsum > 0.f ? 1.f / lsum : 0.f;
        const float4 g4 = *(const float4 *) (qg + ((size_t) m * QR_HQL * 2 + h0 * 2 + 1) * HD + d0);
        *(float4 *) (out + ((size_t) m * QR_HQL + h0) * HD + d0) = make_float4(
            a00 * il * qr_sigm(g4.x), a01 * il * qr_sigm(g4.y),
            a02 * il * qr_sigm(g4.z), a03 * il * qr_sigm(g4.w));
    }
    if constexpr (QR_HQL > 4) {
        const float lsum = qr_wsum(l_ln1);
        const float il = lsum > 0.f ? 1.f / lsum : 0.f;
        const float4 g4 = *(const float4 *) (qg + ((size_t) m * QR_HQL * 2 + h1 * 2 + 1) * HD + d0);
        *(float4 *) (out + ((size_t) m * QR_HQL + h1) * HD + d0) = make_float4(
            a10 * il * qr_sigm(g4.x), a11 * il * qr_sigm(g4.y),
            a12 * il * qr_sigm(g4.z), a13 * il * qr_sigm(g4.w));
    }
}
#if Q4_TP == 4
// Handwritten 2-row multi-query sparse flash gather for TP4 (QR_HQL == 4), supporting BOTH Q8_0 and FP16 KV cache.
// Merges glist[r0] and glist[r1] in LDS (~85-90% pool overlap between adjacent tokens -> ~1.8x fewer HBM loads & barriers).
// Wave w (0..3) computes head w for BOTH row r0 (slot 0) and row r1 (slot 1) simultaneously, 100% bit-exact via per-pool mask.
template <bool KV_Q8 = false>
__global__ void __launch_bounds__(256, 2) p4_flash_gather2(
        const __half * __restrict__ q16, const __half * __restrict__ kv_k, const __half * __restrict__ kv_v,
        const float * __restrict__ qg, int p0, int first_sparse, int sparse_rows,
        const int * __restrict__ glist_all, float * __restrict__ out, const int * __restrict__ ptab = nullptr,
        const int8_t * __restrict__ kv_kq = nullptr, const __half * __restrict__ kv_ks = nullptr,
        const int8_t * __restrict__ kv_vq = nullptr, const __half * __restrict__ kv_vs = nullptr) {
    __shared__ __attribute__((aligned(16))) __half buf[Q4_FL_TP * (HD / 2)];
    __shared__ __attribute__((aligned(16))) __half ks_buf[Q4_FL_TP * (HD / 32)];
    __shared__ __attribute__((aligned(16))) __half pw[8 * Q4_FL_TP];
    __shared__ int s_pbase[1028], s_lbase[1028], s_nkp;
    __shared__ uint8_t s_mask[1028];
    if constexpr (!KV_Q8) __builtin_amdgcn_s_dcache_inv();
    const int tid = threadIdx.x, w = tid >> 6, lane = tid & 63;
    const int r0 = (int) blockIdx.x * 2;
    const bool has_r1 = (r0 + 1 < sparse_rows);
    const int r1 = has_r1 ? (r0 + 1) : r0;
    const int pos0 = first_sparse + r0, pos1 = first_sparse + r1;
    const int m0 = pos0 - p0, m1 = pos1 - p0;
    const int d0 = lane * 4;
    constexpr float SC = 0.0625f * 1.4426950408889634f;
    // Build union of glist[r0] and glist[r1] in LDS using 1024-slot hash table aliased inside buf
    int * hkey = (int *) buf;
    int * hval = hkey + 1024;
    for (int i = tid; i < 1024; i += 256) hkey[i] = -1;
    const int * gl0 = glist_all + (size_t) r0 * (QSA_KEEP + 1);
    const int nkp0 = gl0[0];
    if (tid == 0) s_nkp = nkp0;
    __syncthreads();
    for (int i = tid; i < nkp0; i += 256) {
        const int pool = gl0[1 + i];
        s_pbase[i] = q4_phys_row(ptab, pool * CRATIO);
        s_lbase[i] = pool * CRATIO;
        s_mask[i] = 1;
        unsigned slot = ((unsigned) pool * 2654435761u) & 1023u;
        while (atomicCAS(&hkey[slot], -1, pool) != -1) slot = (slot + 1u) & 1023u;
        hval[slot] = i;
    }
    __syncthreads();
    if (has_r1) {
        const int * gl1 = glist_all + (size_t) r1 * (QSA_KEEP + 1);
        const int nkp1 = gl1[0];
        for (int i = tid; i < nkp1; i += 256) {
            const int pool = gl1[1 + i];
            unsigned slot = ((unsigned) pool * 2654435761u) & 1023u;
            int found = -1;
            while (hkey[slot] != -1) {
                if (hkey[slot] == pool) { found = hval[slot]; break; }
                slot = (slot + 1u) & 1023u;
            }
            if (found >= 0) {
                s_mask[found] = 3;
            } else {
                const int idx = atomicAdd(&s_nkp, 1);
                s_pbase[idx] = q4_phys_row(ptab, pool * CRATIO);
                s_lbase[idx] = pool * CRATIO;
                s_mask[idx] = 2;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int c4_0 = ((pos0 + 1) / CRATIO) * CRATIO;
        const int c4_1 = ((pos1 + 1) / CRATIO) * CRATIO;
        const bool has_t0 = (pos0 + 1 > c4_0);
        const bool has_t1 = has_r1 && (pos1 + 1 > c4_1);
        if (has_t0 && has_t1 && c4_0 == c4_1) {
            const int idx = s_nkp++;
            s_pbase[idx] = q4_phys_row(ptab, c4_0);
            s_lbase[idx] = c4_0;
            s_mask[idx] = 3;
        } else {
            if (has_t0) {
                const int idx = s_nkp++;
                s_pbase[idx] = q4_phys_row(ptab, c4_0);
                s_lbase[idx] = c4_0;
                s_mask[idx] = 1;
            }
            if (has_t1) {
                const int idx = s_nkp++;
                s_pbase[idx] = q4_phys_row(ptab, c4_1);
                s_lbase[idx] = c4_1;
                s_mask[idx] = 2;
            }
        }
    }
    __syncthreads();
    const int nkp = s_nkp, npv = nkp * CRATIO;
    const int ntile = (npv + Q4_FL_TP - 1) / Q4_FL_TP;
    const int hw = __builtin_amdgcn_readfirstlane(w);
    const __half * qrow0 = q16 + ((size_t) m0 * QR_HQL + hw) * HD;
    const __half * qrow1 = q16 + ((size_t) m1 * QR_HQL + hw) * HD;
    __half * prow0 = pw + (size_t) w * Q4_FL_TP;
    __half * prow1 = pw + (size_t) (w + 4) * Q4_FL_TP;
    float m_run0 = Q4_FBIG, l_ln0 = 0.f, a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
    float m_run1 = Q4_FBIG, l_ln1 = 0.f, a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;
    if (ntile > 0) {
        int qq0_lane = 0, qq1_lane = 0;
        float qs0_lane = 0.f, qs1_lane = 0.f;
        if constexpr (KV_Q8) {
            const int qb = lane >> 3, qi = lane & 7;
            uint32_t qblk[8];
            qs0_lane = __half2float(q4_quant_q_block32_h(qrow0 + qb * 32, qblk));
            qq0_lane = (int) (qi == 0 ? qblk[0] : qi == 1 ? qblk[1] : qi == 2 ? qblk[2] : qi == 3 ? qblk[3]
                            : qi == 4 ? qblk[4] : qi == 5 ? qblk[5] : qi == 6 ? qblk[6] : qblk[7]);
            qs1_lane = __half2float(q4_quant_q_block32_h(qrow1 + qb * 32, qblk));
            qq1_lane = (int) (qi == 0 ? qblk[0] : qi == 1 ? qblk[1] : qi == 2 ? qblk[2] : qi == 3 ? qblk[3]
                            : qi == 4 ? qblk[4] : qi == 5 ? qblk[5] : qi == 6 ? qblk[6] : qblk[7]);
        }
        const int kp0 = tid >> 3, kp1 = kp0 + 32, kc = tid & 7;
        const int kp_q8 = tid >> 2, kc_q8 = tid & 3;
        const int vk = tid >> 4, vc = tid & 15;
        cy_v4 rk0, rk1, rk2, rk3;
        uint4 kq4_0, kq4_1, kq4_2, kq4_3;
        uint2 rq0, rq1, rq2, rq3;
        __half rs0, rs1, rs2, rs3;
        auto to_v4 = [](uint4 u) { return cy_v4{ u.x, u.y, u.z, u.w }; };
#define PF2_LOAD_K(tl_, doff_) do { \
            if constexpr (KV_Q8) { \
                const int pk_ = min((tl_) * Q4_FL_TP + kp_q8, npv - 1); \
                const int r_ = s_pbase[pk_ >> 2] + (pk_ & 3); \
                const int8_t * s_ = kv_kq + (size_t) r_ * HD + kc_q8 * 64; \
                kq4_0 = *(const uint4 *) (s_ + 0);  kq4_1 = *(const uint4 *) (s_ + 16); \
                kq4_2 = *(const uint4 *) (s_ + 32); kq4_3 = *(const uint4 *) (s_ + 48); \
                rs0 = kv_ks[(size_t) r_ * (HD / 32) + kc_q8 * 2 + 0]; \
                rs1 = kv_ks[(size_t) r_ * (HD / 32) + kc_q8 * 2 + 1]; \
            } else { \
                const int pk0_ = min((tl_) * Q4_FL_TP + kp0, npv - 1); \
                const int pk1_ = min((tl_) * Q4_FL_TP + kp1, npv - 1); \
                const int r0_ = s_pbase[pk0_ >> 2] + (pk0_ & 3); \
                const int r1_ = s_pbase[pk1_ >> 2] + (pk1_ & 3); \
                const __half * s0_ = kv_k + (size_t) r0_ * HD + (doff_) + kc * 8; \
                const __half * s1_ = kv_k + (size_t) r1_ * HD + (doff_) + kc * 8; \
                rk0 = *(const cy_v4 *) (s0_); rk1 = *(const cy_v4 *) (s0_ + 64); \
                rk2 = *(const cy_v4 *) (s1_); rk3 = *(const cy_v4 *) (s1_ + 64); \
            } } while (0)
#define PF2_STORE_K() do { \
            if constexpr (KV_Q8) { \
                const int x_ = kp_q8 & 7; \
                int8_t * d_ = (int8_t *) buf + kp_q8 * HD; \
                const int c0_ = kc_q8 * 4; \
                *(uint4 *) (d_ + (((c0_ + 0) ^ x_) * 16)) = kq4_0; \
                *(uint4 *) (d_ + (((c0_ + 1) ^ x_) * 16)) = kq4_1; \
                *(uint4 *) (d_ + (((c0_ + 2) ^ x_) * 16)) = kq4_2; \
                *(uint4 *) (d_ + (((c0_ + 3) ^ x_) * 16)) = kq4_3; \
                ks_buf[kp_q8 * (HD / 32) + kc_q8 * 2 + 0] = rs0; \
                ks_buf[kp_q8 * (HD / 32) + kc_q8 * 2 + 1] = rs1; \
            } else { \
                const int x_ = kp0 & 7; \
                __half * d0_ = buf + kp0 * (HD / 2); \
                __half * d1_ = buf + kp1 * (HD / 2); \
                *(cy_v4 *) (d0_ + ((kc ^ x_) * 8)) = rk0; *(cy_v4 *) (d0_ + (((kc + 8) ^ x_) * 8)) = rk1; \
                *(cy_v4 *) (d1_ + ((kc ^ x_) * 8)) = rk2; *(cy_v4 *) (d1_ + (((kc + 8) ^ x_) * 8)) = rk3; \
            } } while (0)
#define PF2_LOAD_V(tl_, voff_) do { \
            const int p_ = (tl_) * Q4_FL_TP + (voff_) + 2 * vk; \
            const int p0_ = min(p_, npv - 1); \
            const int r0_ = s_pbase[p0_ >> 2] + (p0_ & 3); \
            const int r1_ = (p_ + 1 < npv) ? (r0_ + 1) : r0_; \
            if constexpr (KV_Q8) { \
                const int8_t * s0_ = kv_vq + (size_t) r0_ * HD + vc * 8; \
                const int8_t * s1_ = kv_vq + (size_t) r1_ * HD + vc * 8; \
                const int b0_ = vc >> 2; \
                rq0 = *(const uint2 *) (s0_); rq1 = *(const uint2 *) (s1_); \
                rq2 = *(const uint2 *) (s0_ + 128); rq3 = *(const uint2 *) (s1_ + 128); \
                rs0 = kv_vs[(size_t) r0_ * (HD / 32) + b0_]; \
                rs1 = kv_vs[(size_t) r1_ * (HD / 32) + b0_]; \
                rs2 = kv_vs[(size_t) r0_ * (HD / 32) + b0_ + 4]; \
                rs3 = kv_vs[(size_t) r1_ * (HD / 32) + b0_ + 4]; \
            } else { \
                const __half * s0_ = kv_v + (size_t) r0_ * HD + vc * 8; \
                const __half * s1_ = kv_v + (size_t) r1_ * HD + vc * 8; \
                rk0 = *(const cy_v4 *) (s0_); rk1 = *(const cy_v4 *) (s1_); \
                rk2 = *(const cy_v4 *) (s0_ + 128); rk3 = *(const cy_v4 *) (s1_ + 128); \
            } } while (0)
#define PF2_STORE_V(tl_, voff_) do { \
            const int p_ = (tl_) * Q4_FL_TP + (voff_) + 2 * vk; \
            const unsigned int m0_ = p_ < npv ? ~0u : 0u, m1_ = p_ + 1 < npv ? ~0u : 0u; \
            __half * dst_ = buf + ((size_t) vk * HD + vc * 8) * 2; \
            if constexpr (KV_Q8) { \
                cy_fl_pair(to_v4(q4_kv_dequant8(rq0, rs0)) & m0_, to_v4(q4_kv_dequant8(rq1, rs1)) & m1_, dst_); \
                cy_fl_pair(to_v4(q4_kv_dequant8(rq2, rs2)) & m0_, to_v4(q4_kv_dequant8(rq3, rs3)) & m1_, dst_ + 16 * 8 * 2); \
            } else { \
                cy_fl_pair(rk0 & m0_, rk1 & m1_, dst_); cy_fl_pair(rk2 & m0_, rk3 & m1_, dst_ + 16 * 8 * 2); \
            } } while (0)
        auto qk_half = [&](int doff, float & s00, float & s01, float & s10, float & s11) {
            const __half * kr = buf + lane * (HD / 2);
            const int sw = lane & 7;
            #pragma unroll 1
            for (int c = 0; c < 16; c += 4) {
                const cy_v4 k0 = *(const cy_v4 *) (kr + ((c ^ sw) * 8));
                const cy_v4 k1 = *(const cy_v4 *) (kr + (((c + 1) ^ sw) * 8));
                const cy_v4 k2 = *(const cy_v4 *) (kr + (((c + 2) ^ sw) * 8));
                const cy_v4 k3 = *(const cy_v4 *) (kr + (((c + 3) ^ sw) * 8));
                const cy_v16 q0 = cy_sload16(qrow0 + doff + c * 8);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s0), cy_h2(k0.x), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s1), cy_h2(k0.y), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s2), cy_h2(k0.z), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s3), cy_h2(k0.w), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s4), cy_h2(k1.x), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s5), cy_h2(k1.y), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s6), cy_h2(k1.z), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s7), cy_h2(k1.w), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.s8), cy_h2(k2.x), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.s9), cy_h2(k2.y), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.sa), cy_h2(k2.z), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.sb), cy_h2(k2.w), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.sc), cy_h2(k3.x), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.sd), cy_h2(k3.y), s01, false);
                s00 = __builtin_amdgcn_fdot2(cy_h2(q0.se), cy_h2(k3.z), s00, false);
                s01 = __builtin_amdgcn_fdot2(cy_h2(q0.sf), cy_h2(k3.w), s01, false);
                const cy_v16 q1 = cy_sload16(qrow1 + doff + c * 8);
                s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s0), cy_h2(k0.x), s10, false);
                s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s1), cy_h2(k0.y), s11, false);
                s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s2), cy_h2(k0.z), s10, false);
                s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s3), cy_h2(k0.w), s11, false);
                s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s4), cy_h2(k1.x), s10, false);
                s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s5), cy_h2(k1.y), s11, false);
                s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s6), cy_h2(k1.z), s10, false);
                s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s7), cy_h2(k1.w), s11, false);
                s10 = __builtin_amdgcn_fdot2(cy_h2(q1.s8), cy_h2(k2.x), s10, false);
                s11 = __builtin_amdgcn_fdot2(cy_h2(q1.s9), cy_h2(k2.y), s11, false);
                s10 = __builtin_amdgcn_fdot2(cy_h2(q1.sa), cy_h2(k2.z), s10, false);
                s11 = __builtin_amdgcn_fdot2(cy_h2(q1.sb), cy_h2(k2.w), s11, false);
                s10 = __builtin_amdgcn_fdot2(cy_h2(q1.sc), cy_h2(k3.x), s10, false);
                s11 = __builtin_amdgcn_fdot2(cy_h2(q1.sd), cy_h2(k3.y), s11, false);
                s10 = __builtin_amdgcn_fdot2(cy_h2(q1.se), cy_h2(k3.z), s10, false);
                s11 = __builtin_amdgcn_fdot2(cy_h2(q1.sf), cy_h2(k3.w), s11, false);
            }
        };
        auto pv_half = [&](int voff) {
            #pragma unroll 1
            for (int k8 = 0; k8 < 4; k8++) {
                const uint4 pp0 = *(const uint4 *) (prow0 + voff + k8 * 8);
                const uint4 pp1 = *(const uint4 *) (prow1 + voff + k8 * 8);
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const uint4 vv = *(const uint4 *) (buf + ((size_t) (k8 * 4 + jj) * HD + d0) * 2);
                    const unsigned int pj0 = jj == 0 ? pp0.x : jj == 1 ? pp0.y : jj == 2 ? pp0.z : pp0.w;
                    const cy_h2_t p20 = cy_h2(pj0);
                    a00 = __builtin_amdgcn_fdot2(p20, cy_h2(vv.x), a00, false);
                    a01 = __builtin_amdgcn_fdot2(p20, cy_h2(vv.y), a01, false);
                    a02 = __builtin_amdgcn_fdot2(p20, cy_h2(vv.z), a02, false);
                    a03 = __builtin_amdgcn_fdot2(p20, cy_h2(vv.w), a03, false);
                    const unsigned int pj1 = jj == 0 ? pp1.x : jj == 1 ? pp1.y : jj == 2 ? pp1.z : pp1.w;
                    const cy_h2_t p21 = cy_h2(pj1);
                    a10 = __builtin_amdgcn_fdot2(p21, cy_h2(vv.x), a10, false);
                    a11 = __builtin_amdgcn_fdot2(p21, cy_h2(vv.y), a11, false);
                    a12 = __builtin_amdgcn_fdot2(p21, cy_h2(vv.z), a12, false);
                    a13 = __builtin_amdgcn_fdot2(p21, cy_h2(vv.w), a13, false);
                }
            }
        };
        PF2_LOAD_K(0, 0);
        for (int tl = 0; tl < ntile; tl++) {
            float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
            if constexpr (KV_Q8) {
                PF2_STORE_K();
                __syncthreads();
                PF2_LOAD_V(tl, 0);
                const int8_t * kr = (const int8_t *) buf + lane * HD;
                const int sw = lane & 7;
                #pragma unroll 1
                for (int b = 0; b < 8; ++b) {
                    const uint4 k0 = *(const uint4 *) (kr + (((b * 2 + 0) ^ sw) * 16));
                    const uint4 k1 = *(const uint4 *) (kr + (((b * 2 + 1) ^ sw) * 16));
                    const float ks = __half2float(ks_buf[lane * (HD / 32) + b]);
                    const int b8 = b * 8;
                    const uint4 qa0 = make_uint4(
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 0),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 1),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 2),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 3));
                    const uint4 qb0 = make_uint4(
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 4),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 5),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 6),
                        (unsigned int) __builtin_amdgcn_readlane(qq0_lane, b8 + 7));
                    const float qs0 = cy_rl(qs0_lane, b8);
                    s00 += (float) q4_dot32_q8(qa0, qb0, k0, k1) * (qs0 * ks);
                    const uint4 qa1 = make_uint4(
                        (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 0),
                        (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 1),
                        (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 2),
                        (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 3));
                    const uint4 qb1 = make_uint4(
                        (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 4),
                        (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 5),
                        (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 6),
                        (unsigned int) __builtin_amdgcn_readlane(qq1_lane, b8 + 7));
                    const float qs1 = cy_rl(qs1_lane, b8);
                    s10 += (float) q4_dot32_q8(qa1, qb1, k0, k1) * (qs1 * ks);
                }
            } else {
                PF2_STORE_K();
                __syncthreads();
                PF2_LOAD_K(tl, 128);
                qk_half(0, s00, s01, s10, s11);
                __syncthreads();
                PF2_STORE_K();
                __syncthreads();
                PF2_LOAD_V(tl, 0);
                qk_half(128, s00, s01, s10, s11);
            }
            const int p = tl * Q4_FL_TP + lane;
            const bool in_range = (p < npv);
            const uint8_t msk = in_range ? s_mask[p >> 2] : 0;
            const int lpos = in_range ? (s_lbase[p >> 2] + (p & 3)) : (pos1 + 1);
            {
                const float s = ((msk & 1) && lpos <= pos0) ? (s00 + s01) * SC : Q4_FBIG;
                const float mt = cy_fl_wmax(s);
                const float mn = fmaxf(m_run0, mt);
                if (mn > Q4_FBIG) {
                    const float al = __builtin_amdgcn_exp2f(m_run0 - mn);
                    const __half ph = __float2half(s > Q4_FBIG ? __builtin_amdgcn_exp2f(s - mn) : 0.f);
                    l_ln0 = l_ln0 * al + __half2float(ph);
                    prow0[lane] = ph;
                    if (al != 1.f) { a00 *= al; a01 *= al; a02 *= al; a03 *= al; }
                    m_run0 = mn;
                } else {
                    prow0[lane] = __float2half(0.f);
                }
            }
            {
                const float s = (has_r1 && (msk & 2) && lpos <= pos1) ? (s10 + s11) * SC : Q4_FBIG;
                const float mt = cy_fl_wmax(s);
                const float mn = fmaxf(m_run1, mt);
                if (mn > Q4_FBIG) {
                    const float al = __builtin_amdgcn_exp2f(m_run1 - mn);
                    const __half ph = __float2half(s > Q4_FBIG ? __builtin_amdgcn_exp2f(s - mn) : 0.f);
                    l_ln1 = l_ln1 * al + __half2float(ph);
                    prow1[lane] = ph;
                    if (al != 1.f) { a10 *= al; a11 *= al; a12 *= al; a13 *= al; }
                    m_run1 = mn;
                } else {
                    prow1[lane] = __float2half(0.f);
                }
            }
            __syncthreads();
            PF2_STORE_V(tl, 0);
            __syncthreads();
            PF2_LOAD_V(tl, 32);
            pv_half(0);
            __syncthreads();
            PF2_STORE_V(tl, 32);
            __syncthreads();
            if (tl + 1 < ntile) PF2_LOAD_K(tl + 1, 0);
            pv_half(32);
            if (tl + 1 < ntile) __syncthreads();
        }
#undef PF2_LOAD_K
#undef PF2_STORE_K
#undef PF2_LOAD_V
#undef PF2_STORE_V
    }
    {
        const float lsum = qr_wsum(l_ln0);
        const float il = lsum > 0.f ? 1.f / lsum : 0.f;
        const float4 g4 = *(const float4 *) (qg + ((size_t) m0 * QR_HQL * 2 + w * 2 + 1) * HD + d0);
        *(float4 *) (out + ((size_t) m0 * QR_HQL + w) * HD + d0) = make_float4(
            a00 * il * qr_sigm(g4.x), a01 * il * qr_sigm(g4.y),
            a02 * il * qr_sigm(g4.z), a03 * il * qr_sigm(g4.w));
    }
    if (has_r1) {
        const float lsum = qr_wsum(l_ln1);
        const float il = lsum > 0.f ? 1.f / lsum : 0.f;
        const float4 g4 = *(const float4 *) (qg + ((size_t) m1 * QR_HQL * 2 + w * 2 + 1) * HD + d0);
        *(float4 *) (out + ((size_t) m1 * QR_HQL + w) * HD + d0) = make_float4(
            a10 * il * qr_sigm(g4.x), a11 * il * qr_sigm(g4.y),
            a12 * il * qr_sigm(g4.z), a13 * il * qr_sigm(g4.w));
    }
}
#endif

// ------------------------------------------------------------------ MoE ----
// router logits [m][NE] as a zero-spill float4-LDS outer-product f32 GEMM:
// 64 rows x 64 experts, K_TILE=32 (128B contiguous loads, 64 syncs), 256 threads (4x4 tile -> 8 FMAs/ds_read_b128), 17 KB LDS, 0 spills!
constexpr int RT4_R = 64, RT4_E = 64, RT4_K = 32;
__global__ void __launch_bounds__(256, 3) k4_router(const float * __restrict__ f, const float * __restrict__ wr, float * __restrict__ out, int m) {
    __shared__ float sF[RT4_K][RT4_R + 4];
    __shared__ float sW[RT4_K][RT4_E + 4];
    const int t = threadIdx.x, r0 = blockIdx.x * RT4_R, e0 = blockIdx.y * RT4_E;
    const int tr = t >> 4, te = t & 15; // 16 x 16 = 256 threads -> each computes 4x4 tile
    const int lr = t >> 3, lk = (t & 7) << 2; // 32 rows x 8 float4s (= 32 floats = 128B contiguous!)
    const bool okf0 = r0 + lr < m;
    const bool okf1 = r0 + lr + 32 < m;
    float4 pf0 = okf0 ? *(const float4 *) (f + (size_t) (r0 + lr) * D + lk) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 pf1 = okf1 ? *(const float4 *) (f + (size_t) (r0 + lr + 32) * D + lk) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 pw0 = *(const float4 *) (wr + (size_t) (e0 + lr) * D + lk);
    float4 pw1 = *(const float4 *) (wr + (size_t) (e0 + lr + 32) * D + lk);
    float acc[4][4] = {};
    for (int k0 = 0; k0 < D; k0 += RT4_K) {
        sF[lk + 0][lr]      = pf0.x; sF[lk + 1][lr]      = pf0.y; sF[lk + 2][lr]      = pf0.z; sF[lk + 3][lr]      = pf0.w;
        sF[lk + 0][lr + 32] = pf1.x; sF[lk + 1][lr + 32] = pf1.y; sF[lk + 2][lr + 32] = pf1.z; sF[lk + 3][lr + 32] = pf1.w;
        sW[lk + 0][lr]      = pw0.x; sW[lk + 1][lr]      = pw0.y; sW[lk + 2][lr]      = pw0.z; sW[lk + 3][lr]      = pw0.w;
        sW[lk + 0][lr + 32] = pw1.x; sW[lk + 1][lr + 32] = pw1.y; sW[lk + 2][lr + 32] = pw1.z; sW[lk + 3][lr + 32] = pw1.w;
        __syncthreads();
        if (k0 + RT4_K < D) {
            const int kn = k0 + RT4_K + lk;
            if (okf0) pf0 = *(const float4 *) (f + (size_t) (r0 + lr) * D + kn);
            if (okf1) pf1 = *(const float4 *) (f + (size_t) (r0 + lr + 32) * D + kn);
            pw0 = *(const float4 *) (wr + (size_t) (e0 + lr) * D + kn);
            pw1 = *(const float4 *) (wr + (size_t) (e0 + lr + 32) * D + kn);
        }
        #pragma unroll 4
        for (int k = 0; k < RT4_K; k++) {
            const float4 f4 = *(const float4 *) &sF[k][tr * 4];
            const float4 w4 = *(const float4 *) &sW[k][te * 4];
            acc[0][0] = fmaf(f4.x, w4.x, acc[0][0]); acc[0][1] = fmaf(f4.x, w4.y, acc[0][1]);
            acc[0][2] = fmaf(f4.x, w4.z, acc[0][2]); acc[0][3] = fmaf(f4.x, w4.w, acc[0][3]);
            acc[1][0] = fmaf(f4.y, w4.x, acc[1][0]); acc[1][1] = fmaf(f4.y, w4.y, acc[1][1]);
            acc[1][2] = fmaf(f4.y, w4.z, acc[1][2]); acc[1][3] = fmaf(f4.y, w4.w, acc[1][3]);
            acc[2][0] = fmaf(f4.z, w4.x, acc[2][0]); acc[2][1] = fmaf(f4.z, w4.y, acc[2][1]);
            acc[2][2] = fmaf(f4.z, w4.z, acc[2][2]); acc[2][3] = fmaf(f4.z, w4.w, acc[2][3]);
            acc[3][0] = fmaf(f4.w, w4.x, acc[3][0]); acc[3][1] = fmaf(f4.w, w4.y, acc[3][1]);
            acc[3][2] = fmaf(f4.w, w4.z, acc[3][2]); acc[3][3] = fmaf(f4.w, w4.w, acc[3][3]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = r0 + tr * 4 + i;
        if (r < m)
            *(float4 *) (out + (size_t) r * NE + e0 + te * 4) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}
// Fine-grid router for small chunks (m <= 128): 16 rows x 16 experts (16..128 blocks on 60 CUs), 64 threads (2x2 tile), 0 spills!
__global__ void __launch_bounds__(64, 6) k4_router_sm(const float * __restrict__ f, const float * __restrict__ wr, float * __restrict__ out, int m) {
    constexpr int K_T = 16;
    __shared__ float sF[K_T][16 + 4];
    __shared__ float sW[K_T][16 + 4];
    const int t = threadIdx.x, r0 = blockIdx.x * 16, e0 = blockIdx.y * 16;
    const int tr = t >> 3, te = t & 7; // 8 x 8 = 64 threads -> each computes 2x2 tile
    const int lr = t >> 2, lk = (t & 3) << 2; // 16 rows x 4 float4s (= 16 floats)
    const bool okf = r0 + lr < m;
    float4 pf = okf ? *(const float4 *) (f + (size_t) (r0 + lr) * D + lk) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 pw = *(const float4 *) (wr + (size_t) (e0 + lr) * D + lk);
    float acc[2][2] = {};
    for (int k0 = 0; k0 < D; k0 += K_T) {
        sF[lk + 0][lr] = pf.x; sF[lk + 1][lr] = pf.y; sF[lk + 2][lr] = pf.z; sF[lk + 3][lr] = pf.w;
        sW[lk + 0][lr] = pw.x; sW[lk + 1][lr] = pw.y; sW[lk + 2][lr] = pw.z; sW[lk + 3][lr] = pw.w;
        __syncthreads();
        if (k0 + K_T < D) {
            const int kn = k0 + K_T + lk;
            if (okf) pf = *(const float4 *) (f + (size_t) (r0 + lr) * D + kn);
            pw = *(const float4 *) (wr + (size_t) (e0 + lr) * D + kn);
        }
        #pragma unroll
        for (int k = 0; k < K_T; k++) {
            const float2 f2 = *(const float2 *) &sF[k][tr * 2];
            const float2 w2 = *(const float2 *) &sW[k][te * 2];
            acc[0][0] = fmaf(f2.x, w2.x, acc[0][0]); acc[0][1] = fmaf(f2.x, w2.y, acc[0][1]);
            acc[1][0] = fmaf(f2.y, w2.x, acc[1][0]); acc[1][1] = fmaf(f2.y, w2.y, acc[1][1]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const int r = r0 + tr * 2 + i;
        if (r < m)
            *(float2 *) (out + (size_t) r * NE + e0 + te * 2) = make_float2(acc[i][0], acc[i][1]);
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
        float e[BN][68];   // coalesced epilogue transpose (64 cols + 4 pad)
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
            if constexpr (RR == 8) {
                const pf_u32x4 dh4 = *(const pf_u32x4 *) &sm.g.wd[kk][rb];
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    const pf_u32x4 lo = wlo, hi = whi;
                    if (r + 1 < 8) { wlo = sm.g.wlo[rb + r + 1][kw]; whi = sm.g.whi[rb + r + 1][kw]; }
                    const unsigned dw32 = r < 2 ? dh4.x : r < 4 ? dh4.y : r < 6 ? dh4.z : dh4.w;
                    const float d = __half2float(__ushort_as_half((unsigned short) ((r & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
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
            } else {
                const uint2 dh2 = *(const uint2 *) &sm.g.wd[kk][rb];
                #pragma unroll
                for (int r = 0; r < RR; r++) {
                    const pf_u32x4 lo = wlo, hi = whi;
                    if (r + 1 < RR) { wlo = sm.g.wlo[rb + r + 1][kw]; whi = sm.g.whi[rb + r + 1][kw]; }
                    const unsigned dw32 = r < 2 ? dh2.x : dh2.y;
                    const float d = __half2float(__ushort_as_half((unsigned short) ((r & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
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
    // Transpose acc through LDS for coalesced float4 stores along the output row (64x fewer cache lines)
    #pragma unroll
    for (int n = 0; n < NH; n++) {
        const int slot = tx + NT * n;
        #pragma unroll
        for (int r = 0; r < RR; r++) sm.e[slot][rb + r] = acc[r][n];
    }
    __syncthreads();
    const int n4 = cnt * 16;
    for (int i = t; i < n4; i += 256) {
        const int slot = i >> 4, c4 = (i & 15) << 2;
        if (row0 + c4 < N) {
            const float4 v = *(const float4 *) &sm.e[slot][c4];
            const uint2 b = make_uint2(
                (unsigned) p4_bf16_st(v.x) | ((unsigned) p4_bf16_st(v.y) << 16),
                (unsigned) p4_bf16_st(v.z) | ((unsigned) p4_bf16_st(v.w) << 16));
            *(uint2 *) ((unsigned short *) C + (size_t) (tl.y + slot) * ldc + row0 + c4) = b;
        }
    }
}
// 128-row x 64-token MoE GEMM body (RR=16, NH=2 -> 32 accumulators/thread, matching p4_gemm's ALU-to-LDS ratio,
// 27 KB LDS -> 2 blocks/CU). For SWI=1, rows 0..63 are gate (W) and rows 64..127 are up (W2).
template <int GATHER, int SWI>
__device__ __forceinline__ void p4_moe_body_128(const int4 tl, int bx,
        const char * __restrict__ W, const __half * __restrict__ sw, const char * __restrict__ W2, const __half * __restrict__ sw2,
        int64_t ldw, const int * __restrict__ perm, const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp, int K,
        float * __restrict__ C, int ldc, int N, const p4_swo so) {
    constexpr int BN = 64, NT = 32, RR = 16, NH = 2;
    __shared__ union {
        struct { pf_u32x4 wlo[128][4], whi[128][4]; unsigned short wd[4][128]; pf_xrow x[BN]; float xd[BN][4]; } g;
        struct { float a[32][BN + 1]; float u[BN * 32]; } f;
        float e[BN][68];
    } sm;
    const int t = threadIdx.x, tx = t & 31, ty = t >> 5;
    const int nkb = K / 32, row0 = bx * 128, cnt = tl.z;
    const int64_t eoff = (int64_t) tl.x * N;
    const unsigned wrow0 = SWI ? (unsigned) (bx * 64 + (t >> 2)) : (unsigned) min(row0 + (t >> 2), N - 1);
    const unsigned wrow1 = SWI ? (unsigned) (bx * 64 + (t >> 2)) : (unsigned) min(row0 + 64 + (t >> 2), N - 1);
    const char * wp0 = W + (eoff + wrow0) * ldw + (t & 3) * 32;
    const __half * wsp0 = sw + (eoff + wrow0) * nkb + (t & 3);
    const char * wp1 = (SWI ? W2 : W) + (eoff + wrow1) * ldw + (t & 3) * 32;
    const __half * wsp1 = (SWI ? sw2 : sw) + (eoff + wrow1) * nkb + (t & 3);
    const int slot = t >> 2, sl = min(slot, cnt - 1);
    const int arow = GATHER ? (perm[tl.y + sl] / NE_USED) : (tl.y + sl);
    const unsigned xo = (unsigned) (arow * 128 + (t & 3) * 32);
    const unsigned xsc = (unsigned) (arow * 4 + (t & 3));
    float acc[RR][NH] = {};
    pf_u32x4 pwlo0, pwhi0, pwlo1, pwhi1, pxlo, pxhi;
    unsigned short pwd0, pwd1;
    float pxd;
    auto prefetch = [&](int sb0) {
        const pf_u32x4 * ws0 = (const pf_u32x4 *) (wp0 + (size_t) sb0 * 32);
        const pf_u32x4 * ws1 = (const pf_u32x4 *) (wp1 + (size_t) sb0 * 32);
        pwlo0 = ws0[0]; pwhi0 = ws0[1]; pwd0 = ((const unsigned short *) wsp0)[sb0];
        pwlo1 = ws1[0]; pwhi1 = ws1[1]; pwd1 = ((const unsigned short *) wsp1)[sb0];
        const unsigned grp = (unsigned) (sb0 / 4) * (unsigned) Mp;
        const pf_u32x4 * xp = (const pf_u32x4 *) (Ag + grp * 128u + xo);
        pxlo = xp[0]; pxhi = xp[1];
        pxd = sag[grp * 4u + xsc];
    };
    auto store = [&]() {
        const int r0 = t >> 2, k0 = t & 3;
        const int ks0 = k0 ^ ((r0 >> 4) & 3);
        const int ks1 = k0 ^ (((r0 + 64) >> 4) & 3);
        sm.g.wlo[r0][ks0] = pwlo0; sm.g.whi[r0][ks0] = pwhi0; sm.g.wd[k0][r0] = pwd0;
        sm.g.wlo[r0 + 64][ks1] = pwlo1; sm.g.whi[r0 + 64][ks1] = pwhi1; sm.g.wd[k0][r0 + 64] = pwd1;
        sm.g.x[slot].q[k0][0] = pxlo; sm.g.x[slot].q[k0][1] = pxhi;
        sm.g.xd[slot][k0] = pxd;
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
            for (int g = 0; g < 16; g += 8) {
                const pf_u32x4 dh4 = *(const pf_u32x4 *) &sm.g.wd[kk][rb + g];
                #pragma unroll
                for (int rr = 0; rr < 8; rr++) {
                    const int r = g + rr;
                    const pf_u32x4 lo = wlo, hi = whi;
                    if (r + 1 < 16) { wlo = sm.g.wlo[rb + r + 1][kw]; whi = sm.g.whi[rb + r + 1][kw]; }
                    const unsigned dw32 = rr < 2 ? dh4.x : rr < 4 ? dh4.y : rr < 6 ? dh4.z : dh4.w;
                    const float d = __half2float(__ushort_as_half((unsigned short) ((rr & 1) ? dw32 >> 16 : dw32 & 0xffffu)));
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
        }
        __syncthreads();
    }
    if constexpr (SWI) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int g_lo = p * 2, u_lo = 4 + p * 2;
            if (ty == g_lo || ty == g_lo + 1) {
                const int grb = (ty - g_lo) * 16;
                #pragma unroll
                for (int n = 0; n < NH; n++) {
                    const int s = tx + NT * n;
                    #pragma unroll
                    for (int r = 0; r < 16; r++) sm.f.a[grb + r][s] = acc[r][n];
                }
            } else if (ty == u_lo || ty == u_lo + 1) {
                const int urb = (ty - u_lo) * 16;
                #pragma unroll
                for (int n = 0; n < NH; n++) {
                    const int s = tx + NT * n;
                    #pragma unroll
                    for (int r = 0; r < 16; r++) sm.f.u[s * 32 + ((urb + r) ^ (s & 31))] = acc[r][n];
                }
            }
            __syncthreads();
            const int j0 = bx * 64 + p * 32;
            for (int i = t; i < BN * 32; i += 256) {
                const int s = i / 32, jj = i % 32;
                const float g = sm.f.a[jj][s], u = sm.f.u[s * 32 + (jj ^ (s & 31))];
                const float x = qr_silu(g) * u;
                const float amax = qz_amax32(fabsf(x));
                if (s < cnt) {
                    const float d = amax / 127.f;
                    const int j = j0 + jj;
                    const size_t dd = (size_t) (j / 128) * so.np + tl.y + s;
                    so.q[dd * 128 + j % 128] = (int8_t) qz_q8_code_div(x, amax, d);
                    if (jj == 0) so.qs[dd * 4 + (j % 128) / 32] = qz_q8_scale(d);
                }
            }
            if (p == 0) __syncthreads();
        }
        return;
    }
    const int n4 = cnt * 16;
    #pragma unroll
    for (int p = 0; p < 2; p++) {
        if ((ty >> 2) == p) {
            const int crb = (ty & 3) * 16;
            #pragma unroll
            for (int n = 0; n < NH; n++) {
                const int s = tx + NT * n;
                #pragma unroll
                for (int r = 0; r < 16; r++) sm.e[s][crb + r] = acc[r][n];
            }
        }
        __syncthreads();
        const int cbase = row0 + p * 64;
        for (int i = t; i < n4; i += 256) {
            const int s = i >> 4, c4 = (i & 15) << 2;
            if (cbase + c4 < N) {
                const float4 v = *(const float4 *) &sm.e[s][c4];
                const uint2 b = make_uint2(
                    (unsigned) p4_bf16_st(v.x) | ((unsigned) p4_bf16_st(v.y) << 16),
                    (unsigned) p4_bf16_st(v.z) | ((unsigned) p4_bf16_st(v.w) << 16));
                *(uint2 *) ((unsigned short *) C + (size_t) (tl.y + s) * ldc + cbase + c4) = b;
            }
        }
        if (p == 0) __syncthreads();
    }
}
template <int BN, int GATHER, int SWI>
__global__ void __launch_bounds__(256, BN == 16 ? 3 : 2) k4_moe_gemm(const int4 * tm, const int * ntl,
        const char * W, const __half * sw, const char * W2, const __half * sw2, int64_t ldw, const int * perm,
        const int8_t * Ag, const float * sag, int Mp, int K, float * C, int ldc, int N, const p4_swo so) {
    if ((int) blockIdx.y >= *ntl) return;
    if constexpr (BN == 64) {
        p4_moe_body_128<GATHER, SWI>(tm[blockIdx.y], blockIdx.x, W, sw, W2, sw2, ldw, perm, Ag, sag, Mp, K, C, ldc, N, so);
    } else {
        // NH = 2 for BN >= 32 (NTT = BN/2): halves LDS weight reads (2x ALU-to-LDS ratio!)
        p4_moe_body<BN, GATHER, (BN >= 32 ? BN / 2 : 16), SWI>(tm[blockIdx.y], blockIdx.x, W, sw, W2, sw2, ldw, perm, Ag, sag, Mp, K, C, ldc, N, so);
    }
}
// per row: the experts' outputs weighted in the router's order, then the gated shared expert,
// written as coalesced 128-bit (8x bf16) stores into own PART and peer's PEER under P2P!
__global__ void __launch_bounds__(256) k4_moe_reduce(const unsigned short * __restrict__ yd, const int * __restrict__ inv,
                                                     const float * __restrict__ wts, const float * __restrict__ ys,
                                                     const float * __restrict__ sg, unsigned short * __restrict__ out,
                                                     unsigned short * __restrict__ peer,
                                                     int peer_r0 = 0, int peer_r1 = 1 << 30) {
    __shared__ int s_inv[NE_USED];
    __shared__ float s_wts[NE_USED];
    const int r = blockIdx.x, t = threadIdx.x;
    if (t < NE_USED) {
        s_inv[t] = inv[r * NE_USED + t];
        s_wts[t] = wts[r * NE_USED + t];
    }
    const float sgr = sg[r];
    __syncthreads();
    const int d0 = t * 8;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < NE_USED; k++) {
        const float w = s_wts[k];
        const pf_u32x4 yv = *(const pf_u32x4 *) (yd + (size_t) s_inv[k] * D + d0);
        a.x = __builtin_fmaf(w, __uint_as_float((yv.x & 0xffffu) << 16), a.x);
        a.y = __builtin_fmaf(w, __uint_as_float(yv.x & 0xffff0000u), a.y);
        a.z = __builtin_fmaf(w, __uint_as_float((yv.y & 0xffffu) << 16), a.z);
        a.w = __builtin_fmaf(w, __uint_as_float(yv.y & 0xffff0000u), a.w);
        b.x = __builtin_fmaf(w, __uint_as_float((yv.z & 0xffffu) << 16), b.x);
        b.y = __builtin_fmaf(w, __uint_as_float(yv.z & 0xffff0000u), b.y);
        b.z = __builtin_fmaf(w, __uint_as_float((yv.w & 0xffffu) << 16), b.z);
        b.w = __builtin_fmaf(w, __uint_as_float(yv.w & 0xffff0000u), b.w);
    }
    const float * sp = ys + (size_t) r * D + d0;
    const float4 s0 = *(const float4 *) sp, s1 = *(const float4 *) (sp + 4);
    a.x = __builtin_fmaf(sgr, s0.x, a.x); a.y = __builtin_fmaf(sgr, s0.y, a.y);
    a.z = __builtin_fmaf(sgr, s0.z, a.z); a.w = __builtin_fmaf(sgr, s0.w, a.w);
    b.x = __builtin_fmaf(sgr, s1.x, b.x); b.y = __builtin_fmaf(sgr, s1.y, b.y);
    b.z = __builtin_fmaf(sgr, s1.z, b.z); b.w = __builtin_fmaf(sgr, s1.w, b.w);
    auto pack2 = [](float x, float y) -> unsigned int {
        return (unsigned int) p4_bf16_st(x) | ((unsigned int) p4_bf16_st(y) << 16);
    };
    const pf_u32x4 v = { pack2(a.x, a.y), pack2(a.z, a.w), pack2(b.x, b.y), pack2(b.z, b.w) };
    const size_t off = (size_t) r * D + d0;
    if (peer && peer_r1 < (1 << 30)) {
        if (r >= peer_r0 && r < peer_r1) *(pf_u32x4 *) (peer + off) = v;
        else *(pf_u32x4 *) (out + off) = v;
    } else {
        *(pf_u32x4 *) (out + off) = v;
        if (peer) *(pf_u32x4 *) (peer + off) = v;
    }
}
#if Q4_TP == 4
// Q8_0 block-32 MoE reduce for SP Reduce-Scatter Hop 1: 4 consecutive threads (t & 3) = 32 cols = 1 block.
__global__ void __launch_bounds__(256) k4_moe_reduce_q8(
        const unsigned short * __restrict__ yd, const int * __restrict__ inv,
        const float * __restrict__ wts, const float * __restrict__ ys, const float * __restrict__ sg,
        int8_t * __restrict__ out_q, __half * __restrict__ out_s,
        int8_t * __restrict__ peer_q, __half * __restrict__ peer_s, int peer_r0, int peer_r1) {
    __shared__ int s_inv[NE_USED];
    __shared__ float s_wts[NE_USED];
    const int r = blockIdx.x, t = threadIdx.x;
    if (t < NE_USED) {
        s_inv[t] = inv[r * NE_USED + t];
        s_wts[t] = wts[r * NE_USED + t];
    }
    const float sgr = sg[r];
    __syncthreads();
    const int d0 = t * 8;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < NE_USED; k++) {
        const float w = s_wts[k];
        const pf_u32x4 yv = *(const pf_u32x4 *) (yd + (size_t) s_inv[k] * D + d0);
        a.x = __builtin_fmaf(w, __uint_as_float((yv.x & 0xffffu) << 16), a.x);
        a.y = __builtin_fmaf(w, __uint_as_float(yv.x & 0xffff0000u), a.y);
        a.z = __builtin_fmaf(w, __uint_as_float((yv.y & 0xffffu) << 16), a.z);
        a.w = __builtin_fmaf(w, __uint_as_float(yv.y & 0xffff0000u), a.w);
        b.x = __builtin_fmaf(w, __uint_as_float((yv.z & 0xffffu) << 16), b.x);
        b.y = __builtin_fmaf(w, __uint_as_float(yv.z & 0xffff0000u), b.y);
        b.z = __builtin_fmaf(w, __uint_as_float((yv.w & 0xffffu) << 16), b.z);
        b.w = __builtin_fmaf(w, __uint_as_float(yv.w & 0xffff0000u), b.w);
    }
    const float * sp = ys + (size_t) r * D + d0;
    const float4 s0 = *(const float4 *) sp, s1 = *(const float4 *) (sp + 4);
    a.x = __builtin_fmaf(sgr, s0.x, a.x); a.y = __builtin_fmaf(sgr, s0.y, a.y);
    a.z = __builtin_fmaf(sgr, s0.z, a.z); a.w = __builtin_fmaf(sgr, s0.w, a.w);
    b.x = __builtin_fmaf(sgr, s1.x, b.x); b.y = __builtin_fmaf(sgr, s1.y, b.y);
    b.z = __builtin_fmaf(sgr, s1.z, b.z); b.w = __builtin_fmaf(sgr, s1.w, b.w);
    float ax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    ax = fmaxf(ax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    ax = fmaxf(ax, __shfl_xor(ax, 1, 4));
    ax = fmaxf(ax, __shfl_xor(ax, 2, 4));
    const float d = ax / 127.f, id = qz_q8_inv(d);
    auto pk4 = [&](float x0, float x1, float x2, float x3) -> unsigned {
        return ((unsigned) qz_q8_code(x0, id) & 0xffu) |
               (((unsigned) qz_q8_code(x1, id) & 0xffu) << 8) |
               (((unsigned) qz_q8_code(x2, id) & 0xffu) << 16) |
               (((unsigned) qz_q8_code(x3, id) & 0xffu) << 24);
    };
    const uint2 qv = make_uint2(pk4(a.x, a.y, a.z, a.w), pk4(b.x, b.y, b.z, b.w));
    const bool to_peer = (r >= peer_r0 && r < peer_r1);
    *(uint2 *) ((to_peer ? peer_q : out_q) + (size_t) r * D + d0) = qv;
    if ((t & 3) == 0) (to_peer ? peer_s : out_s)[(size_t) r * (D / 32) + (t >> 2)] = __float2half(d);
}
// Pure-local flat Q8_0 MoE reduce for micro-batch SDMA overlap (zero PCIe BAR writes!).
__global__ void __launch_bounds__(256) k4_moe_reduce_q8_flat(
        const unsigned short * __restrict__ yd, const int * __restrict__ inv,
        const float * __restrict__ wts, const float * __restrict__ ys, const float * __restrict__ sg,
        unsigned char * __restrict__ out_flat) {
    __shared__ int s_inv[NE_USED];
    __shared__ float s_wts[NE_USED];
    const int r = blockIdx.x, t = threadIdx.x;
    if (t < NE_USED) {
        s_inv[t] = inv[r * NE_USED + t];
        s_wts[t] = wts[r * NE_USED + t];
    }
    const float sgr = sg[r];
    __syncthreads();
    const int d0 = t * 8;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < NE_USED; k++) {
        const float w = s_wts[k];
        const pf_u32x4 yv = *(const pf_u32x4 *) (yd + (size_t) s_inv[k] * D + d0);
        a.x = __builtin_fmaf(w, __uint_as_float((yv.x & 0xffffu) << 16), a.x);
        a.y = __builtin_fmaf(w, __uint_as_float(yv.x & 0xffff0000u), a.y);
        a.z = __builtin_fmaf(w, __uint_as_float((yv.y & 0xffffu) << 16), a.z);
        a.w = __builtin_fmaf(w, __uint_as_float(yv.y & 0xffff0000u), a.w);
        b.x = __builtin_fmaf(w, __uint_as_float((yv.z & 0xffffu) << 16), b.x);
        b.y = __builtin_fmaf(w, __uint_as_float(yv.z & 0xffff0000u), b.y);
        b.z = __builtin_fmaf(w, __uint_as_float((yv.w & 0xffffu) << 16), b.z);
        b.w = __builtin_fmaf(w, __uint_as_float(yv.w & 0xffff0000u), b.w);
    }
    const float * sp = ys + (size_t) r * D + d0;
    const float4 s0 = *(const float4 *) sp, s1 = *(const float4 *) (sp + 4);
    a.x = __builtin_fmaf(sgr, s0.x, a.x); a.y = __builtin_fmaf(sgr, s0.y, a.y);
    a.z = __builtin_fmaf(sgr, s0.z, a.z); a.w = __builtin_fmaf(sgr, s0.w, a.w);
    b.x = __builtin_fmaf(sgr, s1.x, b.x); b.y = __builtin_fmaf(sgr, s1.y, b.y);
    b.z = __builtin_fmaf(sgr, s1.z, b.z); b.w = __builtin_fmaf(sgr, s1.w, b.w);
    float ax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    ax = fmaxf(ax, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    ax = fmaxf(ax, __shfl_xor(ax, 1, 4));
    ax = fmaxf(ax, __shfl_xor(ax, 2, 4));
    const float d = ax / 7.f, id = (ax > 0.f) ? (7.f / ax) : 0.f;
    auto q4 = [&](float x) -> unsigned {
        int v = __float2int_rn(x * id);
        v = v < -7 ? -7 : (v > 7 ? 7 : v);
        return (unsigned) (v + 8);
    };
    const unsigned packed = q4(a.x) | (q4(a.y) << 4) | (q4(a.z) << 8) | (q4(a.w) << 12) |
                            (q4(b.x) << 16) | (q4(b.y) << 20) | (q4(b.z) << 24) | (q4(b.w) << 28);
    unsigned char * dst = out_flat + (size_t) r * P4_Q4_ROW_BYTES;
    *(unsigned *) (dst + (d0 >> 1)) = packed;
    if ((t & 3) == 0) ((__half *) (dst + D / 2))[t >> 2] = __float2half(d);
}
#endif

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

// The draft cache at position p pairs token[p] with target residual[p-1].
// MTP entry inputs: the token embedding (the image row when irow says so, as the mixed
// embd input does in llama.cpp) followed by the normalized hidden of the previous row.
__global__ void k4_mtp_input(const int * tokens, const int8_t * emb, const __half * scale, int64_t ld,
                             const float * previous, const float * batch_h, const float * enorm,
                             const float * hnorm, float eps, int stream, float * out,
                             int p0 = 0, const int * irow = nullptr, const float * img = nullptr) {
    const int row = blockIdx.x, t = threadIdx.x, m = p0 + row, tok = tokens[row];
    const float * h = (row == 0 ? previous : batch_h + (size_t) (row - 1) * HCD) + stream * D;
    const float * ir = irow && irow[m] >= 0 ? img + (size_t) irow[m] * D : nullptr;
    auto e = [&](int i) {
        return ir ? ir[i] : (float) emb[(int64_t) tok * ld + i] * __half2float(scale[(int64_t) tok * (D / 32) + i / 32]);
    };
    float es = 0.f, hs = 0.f;
    for (int i = t; i < D; i += blockDim.x) { const float x = e(i); es += x * x; hs += h[i] * h[i]; }
    const float ei = 1.f / sqrtf(qr_bsum(es) / D + eps);
    const float hi = 1.f / sqrtf(qr_bsum(hs) / D + eps);
    float * dst = out + (size_t) row * 2 * D;
    for (int i = t; i < D; i += blockDim.x) {
        dst[i] = e(i) * ei * enorm[i];
        dst[D + i] = h[i] * hi * hnorm[stream * D + i];
    }
}

__global__ void k4_mtp_put(const float * from, float * to, int stream) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        to[(size_t) row * HCD + stream * D + i] = from[(size_t) row * D + i];
}

// ---------------------------------------------------------------- host ----
struct p4_plane { int8_t * q = nullptr; float * s = nullptr; };

struct p4_card {
    hipStream_t st = nullptr, aux = nullptr;
    hipEvent_t evx[2] = {}, ev_sh0 = nullptr, ev_sh1 = nullptr;
    rocblas_handle index_blas = nullptr;
    float * index_raw = nullptr, * index_q = nullptr, * index_scores = nullptr;
    uint8_t * index_keep = nullptr;
    int * tile_list = nullptr, * tile_count = nullptr, * glist = nullptr;   // p4_tile_list / p4_flash_gather output
    float * R, * INV, * LI, * INJ, * GATE, * MIX, * SG;
    p4_plane P8K, P256, P2K, PA, PS, PE;
    float * Y, * BA, * CONV, * QN, * KN, * BETA, * DEC, * O;
    float * QG, * KR, * VR, * AO;
    __half * Q16;
    unsigned short * PART[2], * PEER[2];
#if Q4_TP == 4
    hipStream_t xst = nullptr;
    unsigned short * PEER2[2] = {}, * PAIR[2] = {};
    __half * PART_S[2] = {}, * PEER_S[2] = {}, * PAIR_S[2] = {}, * PEER2_S[2] = {};
    hipEvent_t evx2[2] = {};
    p4_plane P2K_SP;
    unsigned char * AG_P2K[2] = {};
    hipEvent_t ev_ag1[2] = {}, ev_ag2[2] = {};
    hipEvent_t ev_ix1[2] = {}, ev_ix2[2] = {};
    // Micro-batch (2x2048) SDMA overlap buffers & events
    unsigned char * MB_AG[2] = {};
    unsigned char * MB_RS1_OWN[2] = {}, * MB_RS1_PEER[2] = {};
    unsigned char * MB_RS2_OWN[2][2] = {}, * MB_RS2_SEND[2][2] = {}, * MB_RS2_PEER[2][2] = {};
    hipEvent_t ev_mb_ag_rdy[2] = {}, ev_mb_ag_h1[2] = {}, ev_mb_ag_h2[2] = {}, ev_mb_ag_done[2] = {};
    hipEvent_t ev_mb_rs1_rdy[2] = {}, ev_mb_rs1_done[2] = {};
    hipEvent_t ev_mb_rs2_rdy[2][2] = {}, ev_mb_rs2_done[2][2] = {};
#endif
    float * BLK;
    float * RL, * WTS, * YS;
    unsigned short * YD;
    int * IDS, * PERM, * INV2, * START, * NTL; int4 * TM;
    p4_plane APQ;
    float * KEY, * VAL, * PG, * PXN;
    float * mtp_R = nullptr;
    int * TOK, * RW;
#if Q4_PP == 2
    hipEvent_t ev_pp_ready[2] = {}, ev_pp_free[2] = {};
    float * R_pp[2] = {};
    float * T0_pp[2] = {};
    int * RW_H[2] = {};
#endif
};

struct q4p_engine : q4c_engine {
    p4_card P[QZ_NC];
    int xbuf[Q4_PP] = {};
#if Q4_TP == 4
    int agbuf = 0;
#endif
#if Q4_PP == 2
    int pp_slot = 0;
    bool pp_free_rec[2] = {};
#endif
    bool pf_ready = false;
    std::unique_ptr<q4_df_cache> df_cache;
    // The target's matching token prefix supplies the lineage for this resident range.
    int df_begin = 0, df_end = 0;

    ~q4p_engine() {
        for (int c = 0; c < QZ_NC; ++c) {
            const p4_card & b = P[c];
            if (C[c].dev < 0 || hipSetDevice(C[c].dev) != hipSuccess) continue;
            if (b.st) (void) hipStreamSynchronize(b.st);
            if (b.aux) (void) hipStreamSynchronize(b.aux);
#if Q4_TP == 4
            if (b.xst) (void) hipStreamSynchronize(b.xst);
#endif
        }
        for (int c = 0; c < QZ_NC; ++c) {
            const p4_card & b = P[c];
            if (C[c].dev < 0 || hipSetDevice(C[c].dev) != hipSuccess) continue;
            for (auto e : {b.evx[0], b.evx[1], b.ev_sh0, b.ev_sh1})
                if (e) (void) hipEventDestroy(e);
#if Q4_TP == 4
            for (int j = 0; j < 2; ++j) {
                if (b.evx2[j]) (void) hipEventDestroy(b.evx2[j]);
                if (b.ev_ag1[j]) (void) hipEventDestroy(b.ev_ag1[j]);
                if (b.ev_ag2[j]) (void) hipEventDestroy(b.ev_ag2[j]);
                if (b.ev_ix1[j]) (void) hipEventDestroy(b.ev_ix1[j]);
                if (b.ev_ix2[j]) (void) hipEventDestroy(b.ev_ix2[j]);
                if (b.ev_mb_ag_rdy[j]) (void) hipEventDestroy(b.ev_mb_ag_rdy[j]);
                if (b.ev_mb_ag_h1[j]) (void) hipEventDestroy(b.ev_mb_ag_h1[j]);
                if (b.ev_mb_ag_h2[j]) (void) hipEventDestroy(b.ev_mb_ag_h2[j]);
                if (b.ev_mb_ag_done[j]) (void) hipEventDestroy(b.ev_mb_ag_done[j]);
                if (b.ev_mb_rs1_rdy[j]) (void) hipEventDestroy(b.ev_mb_rs1_rdy[j]);
                if (b.ev_mb_rs1_done[j]) (void) hipEventDestroy(b.ev_mb_rs1_done[j]);
                for (int k = 0; k < 2; ++k) {
                    if (b.ev_mb_rs2_rdy[j][k]) (void) hipEventDestroy(b.ev_mb_rs2_rdy[j][k]);
                    if (b.ev_mb_rs2_done[j][k]) (void) hipEventDestroy(b.ev_mb_rs2_done[j][k]);
                }
            }
            if (b.xst) (void) hipStreamDestroy(b.xst);
#endif
#if Q4_PP == 2
            for (int j = 0; j < 2; ++j) {
                if (b.ev_pp_ready[j]) (void) hipEventDestroy(b.ev_pp_ready[j]);
                if (b.ev_pp_free[j])  (void) hipEventDestroy(b.ev_pp_free[j]);
                if (b.RW_H[j]) (void) hipHostFree(b.RW_H[j]);
            }
#endif
            if (b.index_blas) (void) rocblas_destroy_handle(b.index_blas);
            if (b.aux) (void) hipStreamDestroy(b.aux);
            if (b.st) (void) hipStreamDestroy(b.st);
        }
    }

    void sync_prefill() {
        for (int c = 0; c < QZ_NC; ++c) {
            on(c);
            QR_CHECK(hipStreamSynchronize(P[c].st));
            QR_CHECK(hipGetLastError());
        }
    }

    p4_plane pa(int K, int Mp) {
        return {alloc<int8_t>((size_t) K * Mp, false), alloc<float>((size_t) K / 32 * Mp)};
    }

    bool can_restore_df(int pos, int floor) const {
        return !df_cache || pos <= floor || (df_begin <= floor && pos <= df_end);
    }

    void restore_df(int pos, int floor) {
        if (!df_cache) return;
        // Rows earlier than the requested prompt's last window can be discarded
        // even when we restore a target checkpoint before that window.
        df_begin = std::min(pos, floor);
        df_end = pos;
    }

    void fill_df(int pos, int rows, int src_row_off = 0) {
        if (!df_cache) return;
        if (pos < df_end) {
            fprintf(stderr, "qwen4 dflash2: context append at %d, expected >= %d\n", pos, df_end);
            throw qr_error{};
        }
        for (int lc = 0; lc < 2; ++lc) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            df_cache->fill(lc, pos, rows, P[c].st, src_row_off);
        }
    }

    void commit_df(int end, int filled_from = -1) {
        if (!df_cache) return;
        if (filled_from > df_end) df_begin = std::max(df_begin, filled_from);
        df_end = end;
        df_begin = std::max(df_begin, end - DF_KV_WINDOW);
    }

    int prefill_last(int tok, int pos) {
#if Q4_PP == 2
        if (pf_ready) sync_prefill();
#endif
        const int next = step(tok, pos, df_cache != nullptr);
        if (!df_cache) return next;
        for (int lc = 0; lc < 2; ++lc) {
            const int c = Q4_HEAD0 + lc;
            for (int tap = 0; tap < (int) std::size(DF_TAP_LAYERS); ++tap) {
                const int il = DF_TAP_LAYERS[tap];
                const int src_c = q4_owns_layer(c, il) ? c : lc;
                const float * ptr = Y[src_c].h.dbg.mix + (size_t) il * 2 * D;
                if (src_c != c) {
                    on(src_c);
                    float * dst_p = Y[c].h.dbg.mix + (size_t) il * 2 * D;
                    QR_CHECK(qz_xcopy(dst_p, c, qz_xdst(P[c].st), ptr, src_c, P[src_c].st, (size_t) D * sizeof(float)));
                    QR_CHECK(hipStreamSynchronize(P[src_c].st));
                    ptr = dst_p;
                }
                on(c);
                df_cache->capture(lc, tap, ptr, 1, P[c].st);
            }
        }
        fill_df(pos, 1);
        for (int lc = 0; lc < 2; ++lc) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            QR_CHECK(hipStreamSynchronize(P[c].st));
        }
        commit_df(pos + 1);
        return next;
    }

    bool pf_alloc() {
        for (int c = 0; c < QZ_NC; c++) {
            on(c);
            p4_card & b = P[c];
            QR_CHECK(hipStreamCreate(&b.st));
            QR_CHECK(hipStreamCreate(&b.aux));
            for (int j = 0; j < 2; j++) QR_CHECK(hipEventCreateWithFlags(&b.evx[j], hipEventDisableTiming));
#if Q4_TP == 4
            QR_CHECK(hipStreamCreateWithFlags(&b.xst, hipStreamNonBlocking));
            for (int j = 0; j < 2; j++) {
                QR_CHECK(hipEventCreateWithFlags(&b.evx2[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_ag1[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_ag2[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_ix1[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_ix2[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_mb_ag_rdy[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_mb_ag_h1[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_mb_ag_h2[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_mb_ag_done[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_mb_rs1_rdy[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_mb_rs1_done[j], hipEventDisableTiming));
                for (int k = 0; k < 2; k++) {
                    QR_CHECK(hipEventCreateWithFlags(&b.ev_mb_rs2_rdy[j][k], hipEventDisableTiming));
                    QR_CHECK(hipEventCreateWithFlags(&b.ev_mb_rs2_done[j][k], hipEventDisableTiming));
                }
            }
#endif
            QR_CHECK(hipEventCreateWithFlags(&b.ev_sh0, hipEventDisableTiming));
            QR_CHECK(hipEventCreateWithFlags(&b.ev_sh1, hipEventDisableTiming));
            const size_t M = P4_M;
            b.R = alloc<float>(M * HCD);
#if Q4_PP == 2
            for (int j = 0; j < 2; ++j) {
                QR_CHECK(hipEventCreateWithFlags(&b.ev_pp_ready[j], hipEventDisableTiming));
                QR_CHECK(hipEventCreateWithFlags(&b.ev_pp_free[j], hipEventDisableTiming));
                if (q4_stage(c) == 1) {
                    b.R_pp[j] = alloc<float>(M * HCD, false);
                    if (Q4_SPLIT > DF_TAP_LAYERS[0] && q40_dflash2_enabled())
                        b.T0_pp[j] = alloc<float>((size_t) q4_df_cache::tap_rows * D, false);
                } else {
                    QR_CHECK(hipHostMalloc(&b.RW_H[j], (size_t) P4_M * PLE_HEADS * sizeof(int), hipHostMallocDefault));
                    if (j == 0 && Q4_SPLIT > DF_TAP_LAYERS[0] && q40_dflash2_enabled())
                        b.T0_pp[0] = alloc<float>((size_t) q4_df_cache::tap_rows * D, false);
                }
            }
#endif
            if (use_mtp && q4_owns_head(c)) b.mtp_R = alloc<float>(M * HCD, false); b.INV = alloc<float>(M * HC); b.LI = alloc<float>(M * (HCR + HC)); b.INJ = alloc<float>(M * HC); b.GATE = alloc<float>(M * HCD);
            b.MIX = alloc<float>(M * D); b.SG = alloc<float>(M);
            b.P8K = pa(HCD, P4_M); b.P256 = pa(HCR, P4_M); b.P2K = pa(D, P4_M); b.PA = pa(QR_HQL * HD > QR_HVL * SS ? QR_HQL * HD : QR_HVL * SS, P4_M);
            b.PS = pa(P4_FSL, P4_M); b.PE = pa(PLE_HEADS * PLE_DIM, P4_M);
            b.Y = alloc<float>(M * std::max(P4_NQ, 2 * D)); b.BA = alloc<float>(M * 2 * QR_HVL); b.CONV = alloc<float>(M * QR_CCHL); b.QN = alloc<float>(M * QR_HKL * SS); b.KN = alloc<float>(M * QR_HKL * SS);
            b.BETA = alloc<float>(M * QR_HVL); b.DEC = alloc<float>(M * QR_HVL); b.O = alloc<float>(M * QR_HVL * SS);
            b.QG = alloc<float>(M * QR_HQL * 2 * HD); b.KR = alloc<float>(M * HD); b.VR = alloc<float>(M * HD); b.AO = alloc<float>(M * QR_HQL * HD);
            b.Q16 = alloc<__half>(M * QR_HQL * HD);
            if (sparse_attention) {
                b.index_raw = alloc<float>(M * IDXD, false);
                b.index_q = alloc<float>(M * NIDX * IDXD, false);
                b.index_keep = alloc<uint8_t>((size_t) M * (capacity / CRATIO), false);
                b.tile_list = alloc<int>((size_t) (M / P4_QB + 1) * (capacity / P4_KT + 1), false);
                b.tile_count = alloc<int>(M / P4_QB + 1, false);
                b.glist = alloc<int>((size_t) M * (QSA_KEEP + 1), false);
                if (capacity / CRATIO > QSA_KEEP)
                    b.index_scores = alloc<float>((size_t) M * (capacity / CRATIO), false);
                index_blas_check(rocblas_create_handle(&b.index_blas));
                index_blas_check(rocblas_set_stream(b.index_blas, b.st));
            }
            for (int j = 0; j < 2; j++) {
                b.PART[j] = alloc<unsigned short>(M * D);
                b.PEER[j] = alloc<unsigned short>(M * D);
#if Q4_TP == 4
                b.PEER2[j] = alloc<unsigned short>(M * D, false);
                b.PAIR[j] = alloc<unsigned short>(M * D, false);
                b.PART_S[j] = alloc<__half>(M * (D / 32), false);
                b.PEER_S[j] = alloc<__half>(M * (D / 32), false);
                b.PAIR_S[j] = alloc<__half>(M * (D / 32), false);
                b.PEER2_S[j] = alloc<__half>(M * (D / 32), false);
                b.AG_P2K[j] = alloc<unsigned char>(M * P4_AG_ROW_BYTES, false);
#endif
            }
#if Q4_TP == 4
            b.P2K_SP = pa(D, (P4_M / 4 + PF_MT) / PF_MT * PF_MT);
            const size_t mb_max = M / 2 + PF_MT;
            const size_t mb_qmax = mb_max / 4 + 16;
            for (int j = 0; j < 2; j++) {
                b.MB_AG[j]       = alloc<unsigned char>(mb_max * P4_AG_MOE_ROW_BYTES, false);
                b.MB_RS1_OWN[j]  = alloc<unsigned char>(mb_max * P4_Q4_ROW_BYTES, false);
                b.MB_RS1_PEER[j] = alloc<unsigned char>(mb_max * P4_Q4_ROW_BYTES, false);
                for (int k = 0; k < 2; k++) {
                    b.MB_RS2_OWN[j][k]  = alloc<unsigned char>(mb_qmax * P4_Q4_ROW_BYTES, false);
                    b.MB_RS2_SEND[j][k] = alloc<unsigned char>(mb_qmax * P4_Q4_ROW_BYTES, false);
                    b.MB_RS2_PEER[j][k] = alloc<unsigned char>(mb_qmax * P4_Q4_ROW_BYTES, false);
                }
            }
#endif
            b.BLK = alloc<float>(M * D);
            b.RL = alloc<float>(M * NE); b.WTS = alloc<float>(M * NE_USED); b.YD = alloc<unsigned short>((size_t) P4_NP * D); b.YS = alloc<float>(M * D);
            b.IDS = alloc<int>(P4_NP, false); b.PERM = alloc<int>(P4_NP, false); b.INV2 = alloc<int>(P4_NP, false); b.START = alloc<int>(NE + 1, false); b.NTL = alloc<int>(4, false);
            b.TM = alloc<int4>(TM4_N, false);
            b.APQ = pa(P4_FL, P4_NP);
            b.KEY = alloc<float>(M * HCD); b.VAL = alloc<float>(M * D); b.PG = alloc<float>(M * HC); b.PXN = alloc<float>(M * HCD);
            b.TOK = alloc<int>(P4_M, false); b.RW = alloc<int>((size_t) P4_M * PLE_HEADS, false);
        }
        size_t fr = 0, tot = 0;
        on(0); QR_CHECK(hipMemGetInfo(&fr, &tot));
        fprintf(stderr, "qwen4 m3: prefill buffers for %d-row chunks, card 0 has %.2f GB free\n", P4_M, fr / 1e9);
        pf_ready = true;
        return true;
    }

    static void index_blas_check(rocblas_status status) {
        if (status == rocblas_status_success) return;
        fprintf(stderr, "qwen4: indexer rocBLAS failure: %s\n", rocblas_status_to_string(status));
        throw qr_error{};
    }

    void prefill_index(p4_card & b, const qsa_layer & layer, int p0, int m, int first_sparse, hipStream_t st = nullptr,
                       const int * rope3 = nullptr, const int * ptab = nullptr) {
        hipStream_t s = st ? st : b.st;
        index_blas_check(rocblas_set_stream(b.index_blas, s));
        // Both projections always run over the buffers' full P4_M rows: rocBLAS picks its
        // kernel (and so each row's summation order) by the matrix shape, and a chunk-sized
        // shape made a row's keys depend on the chunk it was prefilled in, so a prompt
        // restored from a prefix snapshot (other chunk ends) attended differently from the
        // same prompt prefilled fresh. The rows past m are computed and ignored.
        auto project = [&](const float * weights, float * output, int width) {
            const float alpha = 1.f, beta = 0.f;
            index_blas_check(rocblas_sgemm(b.index_blas, rocblas_operation_transpose, rocblas_operation_none,
                                           width, P4_M, D, &alpha, weights, D, b.MIX, D, &beta, output, width));
        };
        project(layer.wk, b.index_raw, IDXD);
        qsa_store_raw<<<(m * IDXD + 255) / 256, 256, 0, s>>>(b.index_raw, layer.raw, m * IDXD, p0, ptab);
        const int pooled = (p0 + m) / CRATIO - p0 / CRATIO;
        if (pooled > 0) qsa_pool_rows<<<pooled, 64, 0, s>>>(layer, p0 / CRATIO, rope3, hp.rope_base, hp.eps, ptab);
        const int sparse_rows = p0 + m - first_sparse;
        if (sparse_rows > 0) {
            project(layer.wq, b.index_q, NIDX * IDXD);
            float * const iq = b.index_q + (size_t) (first_sparse - p0) * NIDX * IDXD;   // row first_sparse
            qsa_query_rows<<<sparse_rows, NIDX * 64, 0, s>>>(iq, layer.qnorm, first_sparse, rope3, hp.rope_base, hp.eps);
            const int stride = capacity / CRATIO;
            const int complete = (p0 + m) / CRATIO;
            if (!b.index_scores) {
                qsa_mask_rows<<<sparse_rows, QSA_PF_THREADS, 0, s>>>(layer.pooled, iq, b.index_keep, first_sparse, stride, ptab);
            } else {
                const int tiles = (complete + QSA_SCORE_TILE - 1) / QSA_SCORE_TILE;
                qsa_score_gemm<<<dim3((sparse_rows + QSG_ROWS * QSG_WAVES - 1) / (QSG_ROWS * QSG_WAVES), tiles), QSG_WAVES * 64, 0, s>>>(
                    layer.pooled, iq, b.index_scores, first_sparse, stride, sparse_rows, ptab);
                if (p0 >= 4096) {
                    qsa_select_gather_rows<<<sparse_rows, 512, 0, s>>>(b.index_scores, b.glist, first_sparse, stride);
                } else {
                    qsa_mask_large<<<sparse_rows, QSA_PF_THREADS, 0, s>>>(b.index_scores, b.index_keep, first_sparse, stride);
                }
            }
        }
    }

    // C[m][N] = A . W over the plane (p4_gemm with coalesced epilogue), on stream st (defaults to P[c].st)
    void gemm(int c, const p4_plane & A, const qw & W, float * C, int ldc, int N, int m, int Mp, hipStream_t st = nullptr) {
        const int nt = Mp / PF_MT;
        hipStream_t s = st ? st : P[c].st;
        if (nt == 1 && m <= 64)
            p4_gemm<1><<<dim3((N + 63) / 64, nt), 256, 0, s>>>((const int8_t *) A.q, (const float *) A.s, Mp,
                                                               (const char *) W.v, W.s, (int) W.ldv, W.K, C, ldc, N, 0, nullptr);
        else
            p4_gemm<2><<<dim3((N + 63) / 64, nt), 256, 0, s>>>((const int8_t *) A.q, (const float *) A.s, Mp,
                                                               (const char *) W.v, W.s, (int) W.ldv, W.K, C, ldc, N, 0, nullptr);
    }
    // Row-parallel GEMM writing coalesced bf16 (or Q8_0 when sp_q8) partials to PART[xbuf] / PEER[xbuf]
    void gemm_part(int c, const p4_plane & A, const qw & W, int m, int Mp, int peer_r0 = 0, int peer_r1 = 1 << 30, bool sp_q8 = false) {
        const int nt = Mp / PF_MT;
        const int xb = xbuf[q4_stage(c)];
        unsigned short * c2 = (qz_link == QZ_LINK_P2P) ? P[q4_peer(c)].PEER[xb] : nullptr;
#if Q4_TP == 4
        const int mode = sp_q8 ? 2 : 1;
        __half * cs  = sp_q8 ? P[c].PART_S[xb] : nullptr;
        __half * c2s = (sp_q8 && c2) ? P[q4_peer(c)].PEER_S[xb] : nullptr;
#else
        (void) sp_q8;
        const int mode = 1;
        __half * cs = nullptr, * c2s = nullptr;
#endif
        if (nt == 1 && m <= 64)
            p4_gemm<1><<<dim3((D + 63) / 64, nt), 256, 0, P[c].st>>>((const int8_t *) A.q, (const float *) A.s, Mp,
                                                                     (const char *) W.v, W.s, (int) W.ldv, W.K, (float *) P[c].PART[xb], D, D, mode, c2, peer_r0, peer_r1, cs, c2s);
        else
            p4_gemm<2><<<dim3((D + 63) / 64, nt), 256, 0, P[c].st>>>((const int8_t *) A.q, (const float *) A.s, Mp,
                                                                     (const char *) W.v, W.s, (int) W.ldv, W.K, (float *) P[c].PART[xb], D, D, mode, c2, peer_r0, peer_r1, cs, c2s);
    }
#if Q4_TP == 4
    // Pure-local flat Q8_0 row-parallel GEMM (zero PCIe BAR writes) for micro-batch SDMA overlap.
    void gemm_part_flat(int c, const p4_plane & A, const qw & W, int m, int Mp, unsigned char * dst_flat) {
        const int nt = Mp / PF_MT;
        if (nt == 1 && m <= 64)
            p4_gemm<1><<<dim3((D + 63) / 64, nt), 256, 0, P[c].st>>>((const int8_t *) A.q, (const float *) A.s, Mp,
                                                                     (const char *) W.v, W.s, (int) W.ldv, W.K, (float *) dst_flat, D, D, 3);
        else
            p4_gemm<2><<<dim3((D + 63) / 64, nt), 256, 0, P[c].st>>>((const int8_t *) A.q, (const float *) A.s, Mp,
                                                                     (const char *) W.v, W.s, (int) W.ldv, W.K, (float *) dst_flat, D, D, 3);
    }
#endif
    // the shared expert's gate | up, the epilogue's quantized silu(g) * u into Q
    void gemm_swi(int c, const p4_plane & A, const qw & G, const qw & U, p4_plane & Q, int m, int Mp, hipStream_t st = nullptr) {
        const int nt = Mp / PF_MT;
        pf_gemm_go<1>(nt, m, dim3(G.N / 32, nt), st ? st : P[c].st, (const int8_t *) A.q, (const float *) A.s, Mp,
                      (const char *) G.v, G.s, (int) G.ldv, G.K, (float *) nullptr, 0, G.N, 0, 0, (unsigned short *) nullptr,
                      (const char *) U.v, U.s, Q.q, Q.s);
    }
    template <int BN, int G, int S>
    void moe_l(int c, const int4 * tm, const int * ntl, int ny, const qw & W, const qw * W2, const p4_plane & A, int Mp,
               float * C, int N, const p4_swo & so) {
        const int nx = (BN == 64) ? (S ? P4_FL / 64 : N / 128) : (S ? P4_FL / 32 : N / 64);
        k4_moe_gemm<BN, G, S><<<dim3(nx, ny), 256, 0, P[c].st>>>(tm, ntl, (const char *) W.v, W.s,
            W2 ? (const char *) W2->v : nullptr, W2 ? W2->s : nullptr, W.ldv, P[c].PERM, A.q, A.s, Mp, W.K, C, D, N, so);
    }
    template <int G, int S>
    void moe(int c, int bn, int np, const qw & W, const qw * W2, const p4_plane & A, int Mp, float * C, int N, const p4_swo & so) {
        p4_card & b = P[c];
        if (bn == 16) {
            moe_l<16, G, S>(c, b.TM, b.NTL, np / 9 + 1, W, W2, A, Mp, C, N, so);
            moe_l<16, G, S>(c, b.TM + TM4_B, b.NTL + 1, NE, W, W2, A, Mp, C, N, so);
        } else if (bn == 32) {
            moe_l<32, G, S>(c, b.TM, b.NTL, np / 17 + 1, W, W2, A, Mp, C, N, so);
            moe_l<16, G, S>(c, b.TM + TM4_B, b.NTL + 1, NE, W, W2, A, Mp, C, N, so);
        } else {
            moe_l<64, G, S>(c, b.TM, b.NTL, np / 33 + 1, W, W2, A, Mp, C, N, so);
            moe_l<32, G, S>(c, b.TM + TM4_B, b.NTL + 1, NE, W, W2, A, Mp, C, N, so);
            moe_l<16, G, S>(c, b.TM + TM4_C, b.NTL + 2, NE, W, W2, A, Mp, C, N, so);
        }
    }

    // Sync (or copy bf16 partials when host-staged) and combine (optionally fused with next mixnorm)
    void exchange_combine(int stage, int m, int il_next = -1, int slot_next = 0, int Mp = 0) {
        const int c0 = stage * Q4_TP;
        int & xb = xbuf[stage];
        const bool p2p = (qz_link == QZ_LINK_P2P);
        if (p2p) {
            for (int lc = 0; lc < Q4_TP; lc++) { const int c = c0 + lc; on(c); QR_CHECK(hipEventRecord(P[c].evx[xb], P[c].st)); }
            for (int lc = 0; lc < Q4_TP; lc++) { const int c = c0 + lc; on(c); QR_CHECK(hipStreamWaitEvent(P[c].st, P[q4_peer(c)].evx[xb], 0)); }
        } else {
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc, d = q4_peer(c);
                on(c);
                QR_CHECK(qz_xcopy(P[d].PEER[xb], d, P[d].st, P[c].PART[xb], c, P[c].st, (size_t) m * D * 2));
            }
        }
#if Q4_TP == 4
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            k4_pair_sum<<<m, 256, 0, P[c].st>>>(P[c].PART[xb], P[c].PEER[xb], c & 1, P[c].PAIR[xb],
                                                p2p ? P[c ^ 2].PEER2[xb] : nullptr);
        }
        if (p2p) {
            for (int lc = 0; lc < Q4_TP; lc++) { const int c = c0 + lc; on(c); QR_CHECK(hipEventRecord(P[c].evx2[xb], P[c].st)); }
            for (int lc = 0; lc < Q4_TP; lc++) { const int c = c0 + lc; on(c); QR_CHECK(hipStreamWaitEvent(P[c].st, P[c ^ 2].evx2[xb], 0)); }
        } else {
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc, d = c ^ 2;
                on(c);
                QR_CHECK(qz_xcopy(P[d].PEER2[xb], d, P[d].st, P[c].PAIR[xb], c, P[c].st, (size_t) m * D * sizeof(unsigned short)));
            }
        }
#endif
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            p4_card & b = P[c];
            const float * nnw = il_next >= 0 ? C[c].ly[il_next].hc_norm[slot_next] : nullptr;
#if Q4_TP == 4
            const unsigned short * c_own = b.PAIR[xb], * c_peer = b.PEER2[xb];
            const int c_ord = lc >> 1;
#else
            const unsigned short * c_own = b.PART[xb], * c_peer = b.PEER[xb];
            const int c_ord = lc;
#endif
            if (nnw)
                k4_combine_mixnorm<<<m, 256, 0, b.st>>>(b.R, b.INJ, c_own, c_peer, c_ord, dump.full() ? b.BLK : nullptr,
                                                        nnw, hp.eps, b.INV, b.P8K.q, b.P8K.s, Mp);
            else
                k4_combine<<<m, 256, 0, b.st>>>(b.R, b.INJ, c_own, c_peer, c_ord, dump.full() ? b.BLK : nullptr);
        }
        xb ^= 1;
    }
    void mix(int c, const float * nw, const qw & di, const qw & up, int m, int Mp, const float * sgw, bool normed = false) {
        p4_card & b = P[c];
        if (!normed) k4_mixnorm<<<m, 256, 0, b.st>>>(b.R, nw, hp.eps, b.INV, b.P8K.q, b.P8K.s, Mp);
        if (m <= 640) {
            k4_hc_di_lo_t32<<<dim3((di.N + 31) / 32, (m + 31) / 32), 128, 0, b.st>>>(
                    b.P8K.q, b.P8K.s, Mp, (const char *) di.v, di.s, (int) di.ldv, di.K, di.N, m, b.P256.q, b.P256.s, b.INJ);
        } else {
            k4_hc_di_lo<<<dim3((di.N + 31) / 32, Mp / PF_MT), 256, 0, b.st>>>(
                    b.P8K.q, b.P8K.s, Mp, (const char *) di.v, di.s, (int) di.ldv, di.K, di.N, m, b.P256.q, b.P256.s, b.INJ);
        }
        k4_hc_up_mixed<<<dim3(D / 32, Mp / PF_MT), 256, 0, b.st>>>(
                b.P256.q, b.P256.s, Mp, (const char *) up.v, up.s, (int) up.ldv, b.R, b.INV, nw, m, b.MIX, b.P2K.q, b.P2K.s);
        if (sgw) k4_sg_dot<<<(m + 3) / 4, 256, 0, b.st>>>(b.MIX, sgw, b.SG, m);
    }
#if Q4_TP == 4
    struct sp_part {
        int r0[4], ml[4], mp[4], h0[2], hl[2];
        static sp_part make(int m) {
            sp_part s;
            static constexpr int q_of_card[4] = {0, 2, 1, 3};
            int ql[4], qo[4];
            for (int q = 0; q < 4; q++) ql[q] = m / 4 + (q < (m % 4) ? 1 : 0);
            qo[0] = 0; qo[1] = ql[0]; qo[2] = qo[1] + ql[1]; qo[3] = qo[2] + ql[2];
            for (int lc = 0; lc < 4; lc++) {
                s.r0[lc] = qo[q_of_card[lc]];
                s.ml[lc] = ql[q_of_card[lc]];
                s.mp[lc] = (s.ml[lc] + PF_MT - 1) / PF_MT * PF_MT;
            }
            s.h0[0] = 0;     s.hl[0] = qo[2];
            s.h0[1] = qo[2]; s.hl[1] = m - qo[2];
            return s;
        }
    };
    void mix_sp(int c, const sp_part & sp, const float * nw, const qw & di, const qw & up, const float * sgw, bool normed = false) {
        p4_card & b = P[c];
        const int lc = c & 3, r0 = sp.r0[lc], ml = sp.ml[lc], Mp_sp = sp.mp[lc];
        float * R_sp = b.R + (size_t) r0 * HCD;
        float * INV_sp = b.INV + (size_t) r0 * HC;
        float * INJ_sp = b.INJ + (size_t) r0 * HC;
        float * MIX_sp = b.MIX + (size_t) r0 * D;
        if (!normed) k4_mixnorm<<<ml, 256, 0, b.st>>>(R_sp, nw, hp.eps, INV_sp, b.P8K.q, b.P8K.s, Mp_sp);
        if (ml <= 640) {
            k4_hc_di_lo_t32<<<dim3((di.N + 31) / 32, (ml + 31) / 32), 128, 0, b.st>>>(
                    b.P8K.q, b.P8K.s, Mp_sp, (const char *) di.v, di.s, (int) di.ldv, di.K, di.N, ml, b.P256.q, b.P256.s, INJ_sp);
        } else {
            k4_hc_di_lo<<<dim3((di.N + 31) / 32, Mp_sp / PF_MT), 256, 0, b.st>>>(
                    b.P8K.q, b.P8K.s, Mp_sp, (const char *) di.v, di.s, (int) di.ldv, di.K, di.N, ml, b.P256.q, b.P256.s, INJ_sp);
        }
        k4_hc_up_mixed<<<dim3(D / 32, Mp_sp / PF_MT), 256, 0, b.st>>>(
                b.P256.q, b.P256.s, Mp_sp, (const char *) up.v, up.s, (int) up.ldv, R_sp, INV_sp, nw, ml, MIX_sp, b.P2K_SP.q, b.P2K_SP.s);
        if (sgw) k4_sg_dot<<<(ml + 3) / 4, 256, 0, b.st>>>(MIX_sp, sgw, b.SG + r0, ml);
    }
    void allgather_p2k_sp(int stage, const sp_part & sp, int Mp, bool is_moe, bool copy_mix) {
        const int c0 = stage * Q4_TP;
        const int ab = agbuf;
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc, p2 = c ^ 2;
            on(c);
            k4_p2k_ag1<<<sp.ml[lc], 256, 0, P[c].st>>>(
                P[c].P2K_SP.q, P[c].P2K_SP.s, sp.mp[lc], sp.r0[lc],
                P[c].AG_P2K[ab], P[p2].AG_P2K[ab],
                is_moe ? P[c].IDS : nullptr, is_moe ? P[p2].IDS : nullptr,
                is_moe ? P[c].WTS : nullptr, is_moe ? P[p2].WTS : nullptr,
                is_moe ? P[c].SG  : nullptr, is_moe ? P[p2].SG  : nullptr,
                copy_mix ? P[c].MIX : nullptr, copy_mix ? P[p2].MIX : nullptr);
            QR_CHECK(hipEventRecord(P[c].ev_ag1[ab], P[c].st));
        }
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc, p1 = c ^ 1, h = lc & 1;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].st, P[c ^ 2].ev_ag1[ab], 0));
            k4_p2k_ag2<<<sp.hl[h], 256, 0, P[c].st>>>(
                P[c].AG_P2K[ab], P[p1].AG_P2K[ab],
                P[c].P2K.q, P[c].P2K.s, Mp, sp.h0[h],
                is_moe ? P[c].IDS : nullptr, is_moe ? P[p1].IDS : nullptr,
                is_moe ? P[c].WTS : nullptr, is_moe ? P[p1].WTS : nullptr,
                is_moe ? P[c].SG  : nullptr, is_moe ? P[p1].SG  : nullptr,
                copy_mix ? P[c].MIX : nullptr, copy_mix ? P[p1].MIX : nullptr);
            QR_CHECK(hipEventRecord(P[c].ev_ag2[ab], P[c].st));
        }
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc, oh = (lc & 1) ^ 1;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].st, P[c ^ 1].ev_ag2[ab], 0));
            k4_p2k_unpack<<<sp.hl[oh], 256, 0, P[c].st>>>(
                P[c].AG_P2K[ab], P[c].P2K.q, P[c].P2K.s, Mp, sp.h0[oh]);
        }
        agbuf ^= 1;
    }
    void exchange_combine_sp(int stage, const sp_part & sp, int il_next = -1, int slot_next = 0) {
        const int c0 = stage * Q4_TP;
        int & xb = xbuf[stage];
        for (int lc = 0; lc < Q4_TP; lc++) { const int c = c0 + lc; on(c); QR_CHECK(hipEventRecord(P[c].evx[xb], P[c].st)); }
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc, h = lc & 1;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].st, P[q4_peer(c)].evx[xb], 0));
            k4_pair_sum_rs_q8<<<sp.hl[h], 256, 0, P[c].st>>>(
                (const int8_t *) P[c].PART[xb], P[c].PART_S[xb],
                (const int8_t *) P[c].PEER[xb], P[c].PEER_S[xb], c & 1,
                sp.h0[h], sp.r0[lc], sp.r0[lc] + sp.ml[lc], sp.r0[lc ^ 2],
                (int8_t *) P[c].PAIR[xb], P[c].PAIR_S[xb],
                (int8_t *) P[c ^ 2].PEER2[xb], P[c ^ 2].PEER2_S[xb]);
            QR_CHECK(hipEventRecord(P[c].evx2[xb], P[c].st));
        }
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].st, P[c ^ 2].evx2[xb], 0));
            p4_card & b = P[c];
            const float * nnw = il_next >= 0 ? C[c].ly[il_next].hc_norm[slot_next] : nullptr;
            const int r0 = sp.r0[lc], ml = sp.ml[lc], Mp_sp = sp.mp[lc];
            if (nnw)
                k4_combine_mixnorm_q8<<<ml, 256, 0, b.st>>>(
                    b.R + (size_t) r0 * HCD, b.INJ + (size_t) r0 * HC,
                    (const int8_t *) b.PAIR[xb], b.PAIR_S[xb],
                    (const int8_t *) b.PEER2[xb], b.PEER2_S[xb], lc >> 1,
                    nnw, hp.eps, b.INV + (size_t) r0 * HC, b.P8K.q, b.P8K.s, Mp_sp);
            else
                k4_combine_q8<<<ml, 256, 0, b.st>>>(
                    b.R + (size_t) r0 * HCD, b.INJ + (size_t) r0 * HC,
                    (const int8_t *) b.PAIR[xb], b.PAIR_S[xb],
                    (const int8_t *) b.PEER2[xb], b.PEER2_S[xb], lc >> 1);
        }
        xb ^= 1;
    }
    void allgather_r_sp(int stage, const sp_part & sp) {
        const int c0 = stage * Q4_TP;
        const int ab = agbuf;
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            k4_copy_r_rows<<<sp.ml[lc], 256, 0, P[c].st>>>(P[c].R, P[c ^ 2].R, sp.r0[lc]);
            QR_CHECK(hipEventRecord(P[c].ev_ag1[ab], P[c].st));
        }
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc, h = lc & 1;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].st, P[c ^ 2].ev_ag1[ab], 0));
            k4_copy_r_rows<<<sp.hl[h], 256, 0, P[c].st>>>(P[c].R, P[c ^ 1].R, sp.h0[h]);
            QR_CHECK(hipEventRecord(P[c].ev_ag2[ab], P[c].st));
        }
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].st, P[c ^ 1].ev_ag2[ab], 0));
        }
        agbuf ^= 1;
    }
    // Sequence-parallel QSA indexer on b.aux for p0 >= 4096 (4x faster score GEMM + radix select,
    // eliminates 10x Attn MIX All-Gather!). Runs overlapped with wq/wk/wv/attn_prep on b.st.
    // Sequence-parallel QSA indexer on b.aux using SDMA hipMemcpyAsync/2DAsync (works for ANY p0!).
    void prefill_index_sp(int stage, int il, int p0, int m, const sp_part & sp, const q4_mm_view * mm, int mix_off = 0) {
        const int c0 = stage * Q4_TP;
        const int stride = capacity / CRATIO;
        const int complete = (p0 + m) / CRATIO;
        const int pooled = (p0 + m) / CRATIO - p0 / CRATIO;
        const int first_sparse = std::max(p0, QSA_FIRST);
        const int sparse_rows = p0 + m - first_sparse;
        const int s_off = first_sparse - p0;
        const float alpha = 1.f, beta = 0.f;
        // Step 1: project(wk) on each card's quarter + Hop 1 SDMA AG index_raw
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            p4_card & b = P[c];
            const qsa_layer & layer = C[c].ly[il].index;
            QR_CHECK(hipEventRecord(b.ev_sh0, b.st));
            QR_CHECK(hipStreamWaitEvent(b.aux, b.ev_sh0, 0));
            index_blas_check(rocblas_set_stream(b.index_blas, b.aux));
            index_blas_check(rocblas_sgemm(b.index_blas, rocblas_operation_transpose, rocblas_operation_none,
                                           IDXD, sp.ml[lc], D, &alpha, layer.wk, D,
                                           b.MIX + (size_t) (mix_off + sp.r0[lc]) * D, D, &beta,
                                           b.index_raw + (size_t) sp.r0[lc] * IDXD, IDXD));
            const size_t off = (size_t) sp.r0[lc] * IDXD * sizeof(float);
            const size_t bytes = (size_t) sp.ml[lc] * IDXD * sizeof(float);
            QR_CHECK(hipMemcpyAsync((char *) P[c ^ 2].index_raw + off, (char *) b.index_raw + off, bytes, hipMemcpyDeviceToDevice, b.aux));
            QR_CHECK(hipEventRecord(b.ev_ix1[0], b.aux));
        }
        // Step 2: Hop 2 SDMA AG index_raw
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc, h = lc & 1;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].aux, P[c ^ 2].ev_ix1[0], 0));
            const size_t off = (size_t) sp.h0[h] * IDXD * sizeof(float);
            const size_t bytes = (size_t) sp.hl[h] * IDXD * sizeof(float);
            QR_CHECK(hipMemcpyAsync((char *) P[c ^ 1].index_raw + off, (char *) P[c].index_raw + off, bytes, hipMemcpyDeviceToDevice, P[c].aux));
            QR_CHECK(hipEventRecord(P[c].ev_ix2[0], P[c].aux));
        }
        // Step 3: store_raw + pool_rows + optional SP sparse scoring
        const int tiles = (complete + QSA_SCORE_TILE - 1) / QSA_SCORE_TILE;
        const bool use_gather = (p0 >= 4096);
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            p4_card & b = P[c];
            const qr_card & K = C[c];
            const qsa_layer & layer = K.ly[il].index;
            const int * rope3 = mm ? mm->rope3[lc] : nullptr;
            QR_CHECK(hipStreamWaitEvent(b.aux, P[c ^ 1].ev_ix2[0], 0));
            qsa_store_raw<<<(m * IDXD + 255) / 256, 256, 0, b.aux>>>(b.index_raw, layer.raw, m * IDXD, p0, K.ptab_d);
            if (pooled > 0) qsa_pool_rows<<<pooled, 64, 0, b.aux>>>(layer, p0 / CRATIO, rope3, hp.rope_base, hp.eps, K.ptab_d);
            if (sparse_rows > 0) {
                const int lo = std::max(s_off, sp.r0[lc]);
                const int hi = std::min(m, sp.r0[lc] + sp.ml[lc]);
                const int cnt = std::max(0, hi - lo);
                const int dst_r0 = lo - s_off;
                if (cnt > 0) {
                    index_blas_check(rocblas_set_stream(b.index_blas, b.aux));
                    float * const iq = b.index_q + (size_t) lo * NIDX * IDXD;
                    index_blas_check(rocblas_sgemm(b.index_blas, rocblas_operation_transpose, rocblas_operation_none,
                                                   NIDX * IDXD, cnt, D, &alpha, layer.wq, D,
                                                   b.MIX + (size_t) (mix_off + lo) * D, D, &beta, iq, NIDX * IDXD));
                    qsa_query_rows<<<cnt, NIDX * 64, 0, b.aux>>>(iq, layer.qnorm, p0 + lo, rope3, hp.rope_base, hp.eps);
                    qsa_score_gemm<<<dim3((cnt + QSG_ROWS * QSG_WAVES - 1) / (QSG_ROWS * QSG_WAVES), tiles), QSG_WAVES * 64, 0, b.aux>>>(
                        layer.pooled, iq, b.index_scores, p0 + lo, stride, cnt, K.ptab_d);
                    if (use_gather) {
                        qsa_select_gather_rows<<<cnt, 512, 0, b.aux>>>(b.index_scores, b.glist + (size_t) dst_r0 * (QSA_KEEP + 1), p0 + lo, stride);
                        const size_t goff = (size_t) dst_r0 * (QSA_KEEP + 1) * sizeof(int);
                        const size_t gbytes = (size_t) cnt * (QSA_KEEP + 1) * sizeof(int);
                        QR_CHECK(hipMemcpyAsync((char *) P[c ^ 2].glist + goff, (char *) b.glist + goff, gbytes, hipMemcpyDeviceToDevice, b.aux));
                    } else {
                        qsa_mask_large<<<cnt, QSA_PF_THREADS, 0, b.aux>>>(b.index_scores, b.index_keep + (size_t) dst_r0 * stride, p0 + lo, stride);
                        QR_CHECK(hipMemcpy2DAsync(P[c ^ 2].index_keep + (size_t) dst_r0 * stride, (size_t) stride,
                                                  b.index_keep + (size_t) dst_r0 * stride, (size_t) stride,
                                                  (size_t) complete, (size_t) cnt, hipMemcpyDeviceToDevice, b.aux));
                    }
                }
                QR_CHECK(hipEventRecord(b.ev_ix1[1], b.aux));
            } else {
                QR_CHECK(hipEventRecord(b.ev_sh1, b.aux));
            }
        }
        if (sparse_rows <= 0) return;
        // Step 4: Hop 2 SDMA AG glist or index_keep
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc, h = lc & 1;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].aux, P[c ^ 2].ev_ix1[1], 0));
            const int h_lo = std::max(s_off, sp.h0[h]);
            const int h_hi = std::min(m, sp.h0[h] + sp.hl[h]);
            const int h_cnt = std::max(0, h_hi - h_lo);
            const int h_dst = h_lo - s_off;
            if (h_cnt > 0) {
                if (use_gather) {
                    const size_t goff = (size_t) h_dst * (QSA_KEEP + 1) * sizeof(int);
                    const size_t gbytes = (size_t) h_cnt * (QSA_KEEP + 1) * sizeof(int);
                    QR_CHECK(hipMemcpyAsync((char *) P[c ^ 1].glist + goff, (char *) P[c].glist + goff, gbytes, hipMemcpyDeviceToDevice, P[c].aux));
                } else {
                    QR_CHECK(hipMemcpy2DAsync(P[c ^ 1].index_keep + (size_t) h_dst * stride, (size_t) stride,
                                              P[c].index_keep + (size_t) h_dst * stride, (size_t) stride,
                                              (size_t) complete, (size_t) h_cnt, hipMemcpyDeviceToDevice, P[c].aux));
                }
            }
            QR_CHECK(hipEventRecord(P[c].ev_ix2[1], P[c].aux));
        }
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].aux, P[c ^ 1].ev_ix2[1], 0));
            QR_CHECK(hipEventRecord(P[c].ev_sh1, P[c].aux));
        }
    }
    // 2x2048 micro-batch SDMA-overlapped TP4 prefill for layers [PLE_LAYER .. le-1] (p0 >= 4096):
    // overlaps all AG + RS1 + RS2 P2P transfers on dedicated SDMA stream b.xst with pure-local CU compute on b.st.
    void chunk_stage_mb(int stage, int p0, int m, int lb_start, int le, const q4_mm_view * mm) {
        const int c0 = stage * Q4_TP;
        const int m0 = ((m / 2) / PF_MT) * PF_MT;
        const int mb_off[2] = { 0, m0 };
        const int mb_m[2]   = { m0, m - m0 };
        const int mb_mp[2]  = { m0, (mb_m[1] + PF_MT - 1) / PF_MT * PF_MT };
        const sp_part sp[2] = { sp_part::make(mb_m[0]), sp_part::make(mb_m[1]) };

        auto launch_ag_sdma = [&](int mb, size_t row_B) {
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                QR_CHECK(hipStreamWaitEvent(P[c].xst, P[c].ev_mb_ag_rdy[mb], 0));
                const size_t off = (size_t) sp[mb].r0[lc] * row_B;
                const size_t bytes = (size_t) sp[mb].ml[lc] * row_B;
                QR_CHECK(hipMemcpyAsync(P[c ^ 2].MB_AG[mb] + off, P[c].MB_AG[mb] + off, bytes, hipMemcpyDeviceToDevice, P[c].xst));
                QR_CHECK(hipEventRecord(P[c].ev_mb_ag_h1[mb], P[c].xst));
            }
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc, h = lc & 1;
                on(c);
                QR_CHECK(hipStreamWaitEvent(P[c].xst, P[c ^ 2].ev_mb_ag_h1[mb], 0));
                const size_t off = (size_t) sp[mb].h0[h] * row_B;
                const size_t bytes = (size_t) sp[mb].hl[h] * row_B;
                QR_CHECK(hipMemcpyAsync(P[c ^ 1].MB_AG[mb] + off, P[c].MB_AG[mb] + off, bytes, hipMemcpyDeviceToDevice, P[c].xst));
                QR_CHECK(hipEventRecord(P[c].ev_mb_ag_h2[mb], P[c].xst));
            }
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                QR_CHECK(hipStreamWaitEvent(P[c].xst, P[c ^ 1].ev_mb_ag_h2[mb], 0));
                QR_CHECK(hipEventRecord(P[c].ev_mb_ag_done[mb], P[c].xst));
            }
        };
        auto launch_rs1_sdma = [&](int mb) {
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc, ph = (lc & 1) ^ 1;
                on(c);
                QR_CHECK(hipStreamWaitEvent(P[c].xst, P[c].ev_mb_rs1_rdy[mb], 0));
                const size_t off = (size_t) sp[mb].h0[ph] * P4_Q4_ROW_BYTES;
                const size_t bytes = (size_t) sp[mb].hl[ph] * P4_Q4_ROW_BYTES;
                QR_CHECK(hipMemcpyAsync(P[c ^ 1].MB_RS1_PEER[mb] + off, P[c].MB_RS1_OWN[mb] + off, bytes, hipMemcpyDeviceToDevice, P[c].xst));
                QR_CHECK(hipEventRecord(P[c].ev_mb_rs1_done[mb], P[c].xst));
            }
        };
        auto launch_rs2_sdma = [&](int rxb, int mb) {
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                QR_CHECK(hipStreamWaitEvent(P[c].xst, P[c].ev_mb_rs2_rdy[rxb][mb], 0));
                const size_t bytes = (size_t) sp[mb].ml[lc ^ 2] * P4_Q4_ROW_BYTES;
                QR_CHECK(hipMemcpyAsync(P[c ^ 2].MB_RS2_PEER[rxb][mb], P[c].MB_RS2_SEND[rxb][mb], bytes, hipMemcpyDeviceToDevice, P[c].xst));
                QR_CHECK(hipEventRecord(P[c].ev_mb_rs2_done[rxb][mb], P[c].xst));
            }
        };
        auto run_mix_pack = [&](int il, int slot, int mb, bool do_combine, int prev_rxb, bool is_moe) {
            const size_t row_B = is_moe ? P4_AG_MOE_ROW_BYTES : P4_Q8_ROW_BYTES;
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                p4_card & b = P[c];
                const qr_layer & l = C[c].ly[il];
                const int r0 = sp[mb].r0[lc], gr0 = mb_off[mb] + r0, ml = sp[mb].ml[lc], Mp_sp = sp[mb].mp[lc];
                float * R_sp   = b.R   + (size_t) gr0 * HCD;
                float * INV_sp = b.INV + (size_t) gr0 * HC;
                float * INJ_sp = b.INJ + (size_t) gr0 * HC;
                float * MIX_sp = b.MIX + (size_t) gr0 * D;
                if (do_combine) {
                    QR_CHECK(hipStreamWaitEvent(b.aux, P[c ^ 2].ev_mb_rs2_done[prev_rxb][mb], 0));
                    k4_combine_mixnorm_q8_flat<<<ml, 256, 0, b.aux>>>(
                        R_sp, INJ_sp, b.MB_RS2_OWN[prev_rxb][mb], b.MB_RS2_PEER[prev_rxb][mb], lc >> 1,
                        l.hc_norm[slot], hp.eps, INV_sp, b.P8K.q, b.P8K.s, Mp_sp);
                } else {
                    k4_mixnorm<<<ml, 256, 0, b.aux>>>(R_sp, l.hc_norm[slot], hp.eps, INV_sp, b.P8K.q, b.P8K.s, Mp_sp);
                }
                const qw & di = l.hc_di[slot], & up = l.hc_up[slot];
                if (ml <= 640)
                    k4_hc_di_lo_t32<<<dim3((di.N + 31) / 32, (ml + 31) / 32), 128, 0, b.aux>>>(
                        b.P8K.q, b.P8K.s, Mp_sp, (const char *) di.v, di.s, (int) di.ldv, di.K, di.N, ml, b.P256.q, b.P256.s, INJ_sp);
                else
                    k4_hc_di_lo<<<dim3((di.N + 31) / 32, Mp_sp / PF_MT), 256, 0, b.aux>>>(
                        b.P8K.q, b.P8K.s, Mp_sp, (const char *) di.v, di.s, (int) di.ldv, di.K, di.N, ml, b.P256.q, b.P256.s, INJ_sp);
                k4_hc_up_mixed<<<dim3(D / 32, Mp_sp / PF_MT), 256, 0, b.aux>>>(
                    b.P256.q, b.P256.s, Mp_sp, (const char *) up.v, up.s, (int) up.ldv, R_sp, INV_sp, l.hc_norm[slot], ml, MIX_sp, b.P2K_SP.q, b.P2K_SP.s);
                if (is_moe) {
                    k4_sg_dot<<<(ml + 3) / 4, 256, 0, b.aux>>>(MIX_sp, l.sgw, b.SG + gr0, ml);
                    if (ml <= 128)
                        k4_router_sm<<<dim3((ml + 15) / 16, NE / 16), 64, 0, b.aux>>>(MIX_sp, l.router, b.RL + (size_t) gr0 * NE, ml);
                    else
                        k4_router<<<dim3((ml + RT4_R - 1) / RT4_R, NE / RT4_E), 256, 0, b.aux>>>(MIX_sp, l.router, b.RL + (size_t) gr0 * NE, ml);
                    k4_topk<<<(ml + 3) / 4, 256, 0, b.aux>>>(b.RL + (size_t) gr0 * NE, hp.expert_scale, b.IDS + (size_t) gr0 * NE_USED, b.WTS + (size_t) gr0 * NE_USED, ml);
                }
                k4_ag_pack_local<<<ml, 256, 0, b.aux>>>(
                    b.P2K_SP.q, b.P2K_SP.s, Mp_sp, r0, b.MB_AG[mb], row_B,
                    is_moe ? (b.IDS + (size_t) mb_off[mb] * NE_USED) : nullptr,
                    is_moe ? (b.WTS + (size_t) mb_off[mb] * NE_USED) : nullptr,
                    is_moe ? (b.SG  + mb_off[mb]) : nullptr);
                QR_CHECK(hipEventRecord(b.ev_mb_ag_rdy[mb], b.aux));
            }
        };
        auto run_gdn_attn = [&](int il, int mb) {
            const bool recr = C[c0].ly[il].recr;
            const int mm_len = mb_m[mb], mm_mp = mb_mp[mb], p0_mb = p0 + mb_off[mb];
            if (!recr && sparse_attention) prefill_index_sp(stage, il, p0_mb, mm_len, sp[mb], mm, mb_off[mb]);
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                p4_card & b = P[c];
                qr_card & K = C[c];
                const qr_layer & l = K.ly[il];
                QR_CHECK(hipStreamWaitEvent(b.st, b.ev_mb_ag_done[mb], 0));
                k4_ag_unpack_local<<<mm_len, 256, 0, b.st>>>(b.MB_AG[mb], P4_Q8_ROW_BYTES, b.P2K.q, b.P2K.s, mm_mp, nullptr, nullptr, nullptr);
                if (recr) {
                    gemm(c, b.P2K, l.qkvz, b.Y, P4_NQ, P4_NQ, mm_len, mm_mp);
                    gemm(c, b.P2K, l.ba, b.BA, 2 * QR_HVL, 2 * QR_HVL, mm_len, mm_mp);
                    k4_gdn_conv_prep<<<mm_len, 256, 0, b.st>>>(b.Y, K.gdn_hist[il], l.conv, b.BA, l.dt, l.a, hp.eps, b.CONV, b.QN, b.KN, b.BETA, b.DEC);
                    k4_gdn_commit<<<QR_CCHL / 256, 256, 0, b.st>>>(b.Y, K.gdn_hist[il], mm_len);
                    k4_gdn_scan<<<QR_HVL * 32, 64, 0, b.st>>>(b.QN, b.KN, b.CONV, b.BETA, b.DEC, K.gdn_state[il], b.O, mm_len);
                    k4_gdn_out<<<mm_len * QR_HVL, SS, 0, b.st>>>(b.O, b.Y, l.ssm_norm, hp.eps, b.PA.q, b.PA.s, mm_mp);
                    gemm_part_flat(c, b.PA, l.ssm_out, mm_len, mm_mp, b.MB_RS1_OWN[mb]);
                } else {
                    gemm(c, b.P2K, l.wq, b.QG, QR_HQL * 2 * HD, QR_HQL * 2 * HD, mm_len, mm_mp);
                    gemm(c, b.P2K, l.wk, b.KR, HD, HD, mm_len, mm_mp);
                    gemm(c, b.P2K, l.wv, b.VR, HD, HD, mm_len, mm_mp);
                    if (kv_q8)
                        k4_attn_prep<false, true><<<mm_len * (QR_HQL + 1), HD, 0, b.st>>>(b.QG, b.KR, b.VR, l.qn, l.kn, b.Q16,
                            nullptr, nullptr, p0_mb, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, K.ptab_d,
                            K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                    else
                        k4_attn_prep<false, false><<<mm_len * (QR_HQL + 1), HD, 0, b.st>>>(b.QG, b.KR, b.VR, l.qn, l.kn, b.Q16, K.kc[il], K.vc[il], p0_mb, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, K.ptab_d);
                    if (sparse_attention) QR_CHECK(hipStreamWaitEvent(b.st, b.ev_sh1, 0));
                    const int first_sparse = std::max(p0_mb, QSA_FIRST);
                    const bool masked = sparse_attention && (p0_mb + mm_len > first_sparse);
                    if (masked && p0_mb >= 4096) {
                        if (kv_q8)
                            p4_flash_gather2<true><<<(mm_len + 1) / 2, 256, 0, b.st>>>(
                                b.Q16, nullptr, nullptr, b.QG, p0_mb, p0_mb, mm_len, b.glist, b.AO, K.ptab_d,
                                K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                        else
                            p4_flash_gather2<false><<<(mm_len + 1) / 2, 256, 0, b.st>>>(
                                b.Q16, K.kc[il], K.vc[il], b.QG, p0_mb, p0_mb, mm_len, b.glist, b.AO, K.ptab_d);
                    } else {
                        if (masked)
                            p4_tile_list<<<(mm_len + P4_QB - 1) / P4_QB, 256, 0, b.st>>>(
                                b.index_keep, p0_mb, mm_len, first_sparse, capacity / CRATIO, b.tile_list, b.tile_count, capacity / P4_KT + 1);
                        if (kv_q8)
                            p4_flash2<true><<<dim3(QR_HQL, (mm_len + 63) / 64), 512, 0, b.st>>>(
                                b.Q16, nullptr, nullptr, b.QG, p0_mb, mm_len, b.AO,
                                masked ? b.index_keep : nullptr, first_sparse, capacity / CRATIO,
                                masked ? b.tile_list : nullptr, b.tile_count, capacity / P4_KT + 1, K.ptab_d,
                                K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                        else
                            p4_flash2<false><<<dim3(QR_HQL, (mm_len + 63) / 64), 512, 0, b.st>>>(
                                b.Q16, K.kc[il], K.vc[il], b.QG, p0_mb, mm_len, b.AO,
                                masked ? b.index_keep : nullptr, first_sparse, capacity / CRATIO,
                                masked ? b.tile_list : nullptr, b.tile_count, capacity / P4_KT + 1, K.ptab_d);
                    }
                    pf_quant<<<mm_len, 256, 0, b.st>>>(b.AO, QR_HQL * HD, QR_HQL * HD, b.PA.q, b.PA.s, mm_mp, 0);
                    gemm_part_flat(c, b.PA, l.wo, mm_len, mm_mp, b.MB_RS1_OWN[mb]);
                }
                QR_CHECK(hipEventRecord(b.ev_mb_rs1_rdy[mb], b.st));
            }
        };
        auto run_moe = [&](int il, int mb) {
            const int mm_len = mb_m[mb], mm_mp = mb_mp[mb], np = mm_len * NE_USED;
            const int per = np / NE, bn = per < 12 ? 16 : per < 48 ? 32 : 64;
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                p4_card & b = P[c];
                const qr_layer & l = C[c].ly[il];
                int * ids_mb = b.IDS + (size_t) mb_off[mb] * NE_USED;
                float * wts_mb = b.WTS + (size_t) mb_off[mb] * NE_USED;
                float * sg_mb = b.SG + mb_off[mb];
                QR_CHECK(hipStreamWaitEvent(b.st, b.ev_mb_ag_done[mb], 0));
                k4_ag_unpack_local<<<mm_len, 256, 0, b.st>>>(b.MB_AG[mb], P4_AG_MOE_ROW_BYTES, b.P2K.q, b.P2K.s, mm_mp, ids_mb, wts_mb, sg_mb);
                QR_CHECK(hipEventRecord(b.ev_sh0, b.st));
                QR_CHECK(hipStreamWaitEvent(b.aux, b.ev_sh0, 0));
                gemm_swi(c, b.P2K, l.gs, l.us, b.PS, mm_len, mm_mp, b.aux);
                gemm(c, b.PS, l.ds, b.YS, D, D, mm_len, mm_mp, b.aux);
                QR_CHECK(hipEventRecord(b.ev_sh1, b.aux));
                k4_sort<<<1, 256, 0, b.st>>>(ids_mb, np, b.START, b.PERM, b.INV2);
                if (bn == 16) k4_tiles<16><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                else if (bn == 32) k4_tiles<32><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                else k4_tiles<64><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                p4_swo so; so.q = b.APQ.q; so.qs = b.APQ.s; so.np = np;
                moe<1, 1>(c, bn, np, l.ge, &l.ue, b.P2K, mm_mp, nullptr, P4_FL, so);
                moe<0, 0>(c, bn, np, l.de, nullptr, b.APQ, np, (float *) b.YD, D, p4_swo{});
                QR_CHECK(hipStreamWaitEvent(b.st, b.ev_sh1, 0));
                k4_moe_reduce_q8_flat<<<mm_len, 256, 0, b.st>>>(b.YD, b.INV2, wts_mb, b.YS, sg_mb, b.MB_RS1_OWN[mb]);
                QR_CHECK(hipEventRecord(b.ev_mb_rs1_rdy[mb], b.st));
            }
        };
        auto run_pair_sum = [&](int rxb, int mb) {
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc, h = lc & 1;
                on(c);
                QR_CHECK(hipStreamWaitEvent(P[c].aux, P[c].ev_mb_rs1_rdy[mb], 0));
                QR_CHECK(hipStreamWaitEvent(P[c].aux, P[c ^ 1].ev_mb_rs1_done[mb], 0));
                k4_pair_sum_rs_q8_flat<<<sp[mb].hl[h], 256, 0, P[c].aux>>>(
                    P[c].MB_RS1_OWN[mb], P[c].MB_RS1_PEER[mb], c & 1,
                    sp[mb].h0[h], sp[mb].r0[lc], sp[mb].r0[lc] + sp[mb].ml[lc], sp[mb].r0[lc ^ 2],
                    P[c].MB_RS2_OWN[rxb][mb], P[c].MB_RS2_SEND[rxb][mb]);
                QR_CHECK(hipEventRecord(P[c].ev_mb_rs2_rdy[rxb][mb], P[c].aux));
            }
        };

        // Ensure b.aux sees b.R written by PLE / prior stage on b.st before prologue mix_pack.
        for (int lc = 0; lc < Q4_TP; lc++) {
            const int c = c0 + lc;
            on(c);
            QR_CHECK(hipEventRecord(P[c].ev_sh0, P[c].st));
            QR_CHECK(hipStreamWaitEvent(P[c].aux, P[c].ev_sh0, 0));
        }
        // Prologue: launch slot-0 AG for mb=0 and mb=1 of first layer.
        run_mix_pack(lb_start, 0, 0, false, 0, false);
        launch_ag_sdma(0, P4_Q8_ROW_BYTES);
        run_mix_pack(lb_start, 0, 1, false, 0, false);
        launch_ag_sdma(1, P4_Q8_ROW_BYTES);

        int rxb = 0;
        for (int il = lb_start; il < le; il++) {
            const int prev_rxb = rxb ^ 1;
            if (il == NL - 1 && !use_mtp && !dump.full() && !df_cache) {
                if (il > lb_start) {
                    run_pair_sum(prev_rxb, 1);
                    launch_rs2_sdma(prev_rxb, 1);
                    run_mix_pack(il, 0, 1, true, prev_rxb, false);
                    launch_ag_sdma(1, P4_Q8_ROW_BYTES);
                }
                for (int mb = 0; mb < 2; mb++) {
                    const int mm_len = mb_m[mb], mm_mp = mb_mp[mb], p0_mb = p0 + mb_off[mb];
                    if (sparse_attention) prefill_index_sp(stage, il, p0_mb, mm_len, sp[mb], mm, mb_off[mb]);
                    for (int lc = 0; lc < Q4_TP; lc++) {
                        const int c = c0 + lc;
                        on(c);
                        p4_card & b = P[c];
                        qr_card & K = C[c];
                        const qr_layer & l = K.ly[il];
                        QR_CHECK(hipStreamWaitEvent(b.st, b.ev_mb_ag_done[mb], 0));
                        k4_ag_unpack_local<<<mm_len, 256, 0, b.st>>>(b.MB_AG[mb], P4_Q8_ROW_BYTES, b.P2K.q, b.P2K.s, mm_mp, nullptr, nullptr, nullptr);
                        gemm(c, b.P2K, l.wk, b.KR, HD, HD, mm_len, mm_mp);
                        gemm(c, b.P2K, l.wv, b.VR, HD, HD, mm_len, mm_mp);
                        if (kv_q8)
                            k4_attn_prep<true, true><<<mm_len, HD, 0, b.st>>>(nullptr, b.KR, b.VR, nullptr, l.kn, nullptr,
                                nullptr, nullptr, p0_mb, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, K.ptab_d,
                                K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                        else
                            k4_attn_prep<true, false><<<mm_len, HD, 0, b.st>>>(nullptr, b.KR, b.VR, nullptr, l.kn, nullptr,
                                K.kc[il], K.vc[il], p0_mb, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, K.ptab_d);
                        if (sparse_attention) QR_CHECK(hipStreamWaitEvent(b.st, b.ev_sh1, 0));
                    }
                }
                return;
            }
            // ---- Sub-layer 0: GDN / Attention (zero-bubble ping-pong across mb=0 and mb=1)
            run_gdn_attn(il, 0);
            if (il > lb_start) {
                run_pair_sum(prev_rxb, 1);
                launch_rs2_sdma(prev_rxb, 1);
                run_mix_pack(il, 0, 1, true, prev_rxb, false);
                launch_ag_sdma(1, P4_Q8_ROW_BYTES);
            }
            launch_rs1_sdma(0);
            run_gdn_attn(il, 1);
            run_pair_sum(rxb, 0);
            launch_rs2_sdma(rxb, 0);
            run_mix_pack(il, 1, 0, true, rxb, true);
            launch_ag_sdma(0, P4_AG_MOE_ROW_BYTES);
            launch_rs1_sdma(1);

            // ---- Sub-layer 1: MoE FFN
            run_moe(il, 0);
            run_pair_sum(rxb, 1);
            launch_rs2_sdma(rxb, 1);
            run_mix_pack(il, 1, 1, true, rxb, true);
            launch_ag_sdma(1, P4_AG_MOE_ROW_BYTES);
            rxb ^= 1;
            launch_rs1_sdma(0);
            run_moe(il, 1);
            if (il + 1 < le) {
                run_pair_sum(rxb, 0);
                launch_rs2_sdma(rxb, 0);
                run_mix_pack(il + 1, 0, 0, true, rxb, false);
                launch_ag_sdma(0, P4_Q8_ROW_BYTES);
                launch_rs1_sdma(1);
            } else {
                run_pair_sum(rxb, 0);
                launch_rs2_sdma(rxb, 0);
                launch_rs1_sdma(1);
                run_pair_sum(rxb, 1);
                launch_rs2_sdma(rxb, 1);
            }
            rxb ^= 1;
        }
        // Finalize last layer's R combine + All-Gather R when use_mtp
        const int last_rxb = rxb ^ 1;
        for (int mb = 0; mb < 2; mb++) {
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                p4_card & b = P[c];
                const int gr0 = mb_off[mb] + sp[mb].r0[lc], ml = sp[mb].ml[lc];
                QR_CHECK(hipStreamWaitEvent(b.st, b.ev_mb_rs2_rdy[last_rxb][mb], 0));
                QR_CHECK(hipStreamWaitEvent(b.st, P[c ^ 2].ev_mb_rs2_done[last_rxb][mb], 0));
                k4_combine_q8_flat<<<ml, 256, 0, b.st>>>(
                    b.R + (size_t) gr0 * HCD, b.INJ + (size_t) gr0 * HC,
                    b.MB_RS2_OWN[last_rxb][mb], b.MB_RS2_PEER[last_rxb][mb], lc >> 1);
            }
        }
        if (use_mtp) {
            for (int mb = 0; mb < 2; mb++) {
                const int ab = agbuf;
                for (int lc = 0; lc < Q4_TP; lc++) {
                    const int c = c0 + lc;
                    on(c);
                    k4_copy_r_rows<<<sp[mb].ml[lc], 256, 0, P[c].st>>>(P[c].R, P[c ^ 2].R, mb_off[mb] + sp[mb].r0[lc]);
                    QR_CHECK(hipEventRecord(P[c].ev_ag1[ab], P[c].st));
                }
                for (int lc = 0; lc < Q4_TP; lc++) {
                    const int c = c0 + lc, h = lc & 1;
                    on(c);
                    QR_CHECK(hipStreamWaitEvent(P[c].st, P[c ^ 2].ev_ag1[ab], 0));
                    k4_copy_r_rows<<<sp[mb].hl[h], 256, 0, P[c].st>>>(P[c].R, P[c ^ 1].R, mb_off[mb] + sp[mb].h0[h]);
                    QR_CHECK(hipEventRecord(P[c].ev_ag2[ab], P[c].st));
                }
                for (int lc = 0; lc < Q4_TP; lc++) {
                    const int c = c0 + lc;
                    on(c);
                    QR_CHECK(hipStreamWaitEvent(P[c].st, P[c ^ 1].ev_ag2[ab], 0));
                }
                agbuf ^= 1;
            }
        }
    }
#endif

    // debug dumps under M2a's names, one row per token (card 0)
    void drows(const std::string & name, int occ, const float * dev, int ncols, int m) {
        std::vector<float> h((size_t) m * ncols);
        QR_CHECK(hipMemcpy(h.data(), dev, h.size() * 4, hipMemcpyDeviceToHost));
        for (int r = 0; r < m; r++) dump.addh(name, occ, h.data() + (size_t) r * ncols, {ncols});
    }
    void drows_i(const std::string & name, int occ, const int * dev, int ncols, int m) {
        for (int r = 0; r < m; r++) dump.addi(name, occ, dev + (size_t) r * ncols, ncols);
    }

    // Fill only the draft K/V and indexer cache for known tokens. The FFN and
    // vocabulary projection are needed for a proposal, never for catch-up.
    void mtp_fill(const int32_t * tokens, int p0, int m, const float * const * input = nullptr,
                  const q4_mm_view * mm = nullptr, const int * const * ptab_override = nullptr) {
        const int Mp = (m + PF_MT - 1) / PF_MT * PF_MT;
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = Q4_HEAD0 + lc;
            on(c);
            auto & b = P[c];
            const auto & K = C[c];
            const auto & l = K.ly[MTP];
            const int * pt = ptab_override ? ptab_override[lc] : K.ptab_d;
            const int * irow = mm ? mm->irow[lc] : nullptr;
            const float * imgr = mm ? mm->rows[lc] : nullptr;
            if (input || Q4_PP == 2)   // two stages: the head pair never ran the chunk's embed
                QR_CHECK(hipMemcpyAsync(b.TOK, tokens, (size_t) m * sizeof(int32_t), hipMemcpyHostToDevice, b.st));
            const float * previous = input ? input[lc] : K.mtp_hidden;
            for (int stream = 0; stream < HC; ++stream) {
                k4_mtp_input<<<m, 256, 0, b.st>>>(b.TOK, K.emb_v, K.emb_s, K.emb_ld,
                    previous, b.R, K.mtp_enorm, K.mtp_hnorm, hp.eps, stream, b.Y, p0, irow, imgr);
                pf_quant<<<m, 256, 0, b.st>>>(b.Y, 2 * D, 2 * D, b.P8K.q, b.P8K.s, Mp, 0);
                gemm(c, b.P8K, K.mtp_eh, b.MIX, D, D, m, Mp);
                k4_mtp_put<<<m, 256, 0, b.st>>>(b.MIX, b.mtp_R, stream);
            }
            std::swap(b.R, b.mtp_R);
            mix(c, l.hc_norm[0], l.hc_di[0], l.hc_up[0], m, Mp, nullptr);
            std::swap(b.R, b.mtp_R);
            gemm(c, b.P2K, l.wk, b.KR, HD, HD, m, Mp);
            gemm(c, b.P2K, l.wv, b.VR, HD, HD, m, Mp);
            if (kv_q8)
                k4_attn_prep<true, true><<<m, HD, 0, b.st>>>(nullptr, b.KR, b.VR, nullptr, l.kn, nullptr,
                    nullptr, nullptr, p0, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, pt,
                    K.kc_q[MTP], K.kc_s[MTP], K.vc_q[MTP], K.vc_s[MTP]);
            else
                k4_attn_prep<true, false><<<m, HD, 0, b.st>>>(nullptr, b.KR, b.VR, nullptr, l.kn, nullptr,
                    K.kc[MTP], K.vc[MTP], p0, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, pt);
            if (sparse_attention) prefill_index(b, l.index, p0, m, p0 + m, nullptr, mm ? mm->rope3[lc] : nullptr, pt);
            if (!input)
                QR_CHECK(hipMemcpyAsync(K.mtp_hidden, b.R + (size_t) (m - 1) * HCD,
                                         HCD * sizeof(float), hipMemcpyDeviceToDevice, b.st));
        }
    }

    // One stage's layers (all of them on two cards) over the chunk's rows, already in the
    // stage's R; the DFlash2 capture covers rows df_skip .. df_skip + df_rows - 1.
    void chunk_stage(int stage, int p0, int m, int Mp, int df_skip = 0, int df_rows = 0,
                     const q4_mm_view * mm = nullptr) {
        const int c0 = stage * Q4_TP;
        const int lb = q4_layer_begin(c0), le = q4_layer_end(c0);
        auto sync0 = [&]() { on(c0); QR_CHECK(hipStreamSynchronize(P[c0].st)); };
        // QZ_Q4_PFPROF: card c0's stream time per section kind, summed over the layers
        // (events between sections, no syncs; printed once per chunk)
        static const bool pfprof = qz_env_on("QZ_Q4_PFPROF");
        std::vector<hipEvent_t> pev;
        std::vector<int> pkind;
        auto mark = [&](int kind) {
            if (!pfprof) return;
            on(c0);
            hipEvent_t e;
            QR_CHECK(hipEventCreate(&e));
            QR_CHECK(hipEventRecord(e, P[c0].st));
            pev.push_back(e);
            pkind.push_back(kind);
        };
        mark(-1);
        bool pre_normed = false;
#if Q4_TP == 4
        const bool sp_ok = (qz_link == QZ_LINK_P2P) && (m >= 256) && !dump.full() && !df_cache;
        const sp_part sp = sp_ok ? sp_part::make(m) : sp_part{};
        bool sp_active = false;
#endif
        for (int il = lb; il < le; il++) {
            if (il == PLE_LAYER) {
                for (int lc = 0; lc < Q4_TP; lc++) {
                    const int c = c0 + lc;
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
                pre_normed = false;
#if Q4_TP == 4
                if (sp_ok && m >= 2048 && sparse_attention && P[c0].index_scores != nullptr) {
                    mark(0);   // PLE
                    chunk_stage_mb(stage, p0, m, il, le, mm);
                    mark(1);   // MB overlapped layers 1..39
                    sp_active = false;
                    break;
                }
                sp_active = sp_ok;
#endif
            }
            const bool recr = C[c0].ly[il].recr;
            const int tap = (df_cache || dump.dflash2_taps) ? df_tap_index(il) : -1;
            // Layer-39 lightcone skip: when !use_mtp, nothing reads layer 39's output R for prefill rows
            // (prefill_last / decode only read K.kc[39], K.vc[39], and layer 39 indexer keys).
            if (il == NL - 1 && !use_mtp && !dump.full() && tap < 0) {
#if Q4_TP == 4
                if (sp_active) {
                    for (int lc = 0; lc < Q4_TP; lc++) {
                        const int c = c0 + lc; on(c);
                        const qr_layer & l = C[c].ly[il];
                        mix_sp(c, sp, l.hc_norm[0], l.hc_di[0], l.hc_up[0], nullptr, pre_normed);
                    }
                    allgather_p2k_sp(stage, sp, Mp, false, sparse_attention);
                }
#endif
                for (int lc = 0; lc < Q4_TP; lc++) {
                    const int c = c0 + lc;
                    on(c);
                    p4_card & b = P[c];
                    qr_card & K = C[c];
                    const qr_layer & l = K.ly[il];
#if Q4_TP == 4
                    if (!sp_active)
#endif
                        mix(c, l.hc_norm[0], l.hc_di[0], l.hc_up[0], m, Mp, nullptr, pre_normed);
                    gemm(c, b.P2K, l.wk, b.KR, HD, HD, m, Mp);
                    gemm(c, b.P2K, l.wv, b.VR, HD, HD, m, Mp);
                    if (kv_q8)
                        k4_attn_prep<true, true><<<m, HD, 0, b.st>>>(nullptr, b.KR, b.VR, nullptr, l.kn, nullptr,
                            nullptr, nullptr, p0, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, K.ptab_d,
                            K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                    else
                        k4_attn_prep<true, false><<<m, HD, 0, b.st>>>(nullptr, b.KR, b.VR, nullptr, l.kn, nullptr,
                            K.kc[il], K.vc[il], p0, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, K.ptab_d);
                    if (sparse_attention) prefill_index(b, l.index, p0, m, p0 + m, nullptr, mm ? mm->rope3[lc] : nullptr, K.ptab_d);
                }
                break;
            }
            mark(0);   // PLE
            // ---- attention / GDN block
#if Q4_TP == 4
            const bool use_sp_idx = sp_active && !recr && sparse_attention && p0 >= 4096 && P[c0].index_scores != nullptr;
            if (sp_active) {
                for (int lc = 0; lc < Q4_TP; lc++) {
                    const int c = c0 + lc; on(c);
                    const qr_layer & l = C[c].ly[il];
                    mix_sp(c, sp, l.hc_norm[0], l.hc_di[0], l.hc_up[0], nullptr, pre_normed);
                    if (lc == 0) mark(5);   // mix
                }
                allgather_p2k_sp(stage, sp, Mp, false, !recr && sparse_attention && !use_sp_idx);
                mark(3);   // ag P2K
                if (use_sp_idx) prefill_index_sp(stage, il, p0, m, sp, mm);
            }
#endif
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                p4_card & b = P[c];
                qr_card & K = C[c];
                const qr_layer & l = K.ly[il];
#if Q4_TP == 4
                const int pr0 = sp_active ? sp.h0[(lc & 1) ^ 1] : 0;
                const int pr1 = sp_active ? (pr0 + sp.hl[(lc & 1) ^ 1]) : (1 << 30);
                if (!sp_active)
#else
                const int pr0 = 0, pr1 = 1 << 30;
#endif
                {
                    mix(c, l.hc_norm[0], l.hc_di[0], l.hc_up[0], m, Mp, nullptr, pre_normed);
                    if (lc == 0) mark(5);   // mix
                }
                if (df_cache && tap >= 0 && df_rows > 0) {
#if Q4_PP == 2
                    if (stage == 0) {
                        QR_CHECK(hipMemcpyAsync(b.T0_pp[0], b.MIX + (size_t) df_skip * D,
                                                (size_t) df_rows * D * sizeof(float), hipMemcpyDeviceToDevice, b.st));
                    } else
#endif
                        if (lc < 2) df_cache->capture(lc, tap, b.MIX + (size_t) df_skip * D, df_rows, b.st);
                }
                if (recr) {
                    gemm(c, b.P2K, l.qkvz, b.Y, P4_NQ, P4_NQ, m, Mp);
                    gemm(c, b.P2K, l.ba, b.BA, 2 * QR_HVL, 2 * QR_HVL, m, Mp);
                    if (lc == 0) mark(6);   // gdn qkvz + ba
                    k4_gdn_conv_prep<<<m, 256, 0, b.st>>>(b.Y, K.gdn_hist[il], l.conv, b.BA, l.dt, l.a, hp.eps, b.CONV, b.QN, b.KN, b.BETA, b.DEC);
                    k4_gdn_commit<<<QR_CCHL / 256, 256, 0, b.st>>>(b.Y, K.gdn_hist[il], m);
                    if (lc == 0) mark(7);   // gdn conv
                    k4_gdn_scan<<<Q4_TP == 4 ? (QR_HVL * 32) : (QR_HVL * 16), 64, 0, b.st>>>(b.QN, b.KN, b.CONV, b.BETA, b.DEC, K.gdn_state[il], b.O, m);
                    if (lc == 0) mark(8);   // gdn scan
                    k4_gdn_out<<<m * QR_HVL, SS, 0, b.st>>>(b.O, b.Y, l.ssm_norm, hp.eps, b.PA.q, b.PA.s, Mp);
                    gemm_part(c, b.PA, l.ssm_out, m, Mp, pr0, pr1
#if Q4_TP == 4
                              , sp_active
#endif
                    );
                } else {
                    const int first_sparse = std::max(p0, QSA_FIRST);
                    const bool sparse_attention = this->sparse_attention;
                    if (sparse_attention
#if Q4_TP == 4
                        && !use_sp_idx
#endif
                    ) {
                        QR_CHECK(hipEventRecord(b.ev_sh0, b.st));
                        QR_CHECK(hipStreamWaitEvent(b.aux, b.ev_sh0, 0));
                        prefill_index(b, l.index, p0, m, first_sparse, b.aux, mm ? mm->rope3[lc] : nullptr, K.ptab_d);
                        QR_CHECK(hipEventRecord(b.ev_sh1, b.aux));
                    }
                    gemm(c, b.P2K, l.wq, b.QG, QR_HQL * 2 * HD, QR_HQL * 2 * HD, m, Mp);
                    gemm(c, b.P2K, l.wk, b.KR, HD, HD, m, Mp);
                    gemm(c, b.P2K, l.wv, b.VR, HD, HD, m, Mp);
                    if (kv_q8)
                        k4_attn_prep<false, true><<<m * (QR_HQL + 1), HD, 0, b.st>>>(b.QG, b.KR, b.VR, l.qn, l.kn, b.Q16,
                            nullptr, nullptr, p0, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, K.ptab_d,
                            K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                    else
                        k4_attn_prep<false, false><<<m * (QR_HQL + 1), HD, 0, b.st>>>(b.QG, b.KR, b.VR, l.qn, l.kn, b.Q16, K.kc[il], K.vc[il], p0, hp.rope_base, hp.eps, mm ? mm->rope3[lc] : nullptr, K.ptab_d);
                    if (sparse_attention) QR_CHECK(hipStreamWaitEvent(b.st, b.ev_sh1, 0));
                    const bool masked = sparse_attention && p0 + m > first_sparse;
                    const bool skip = masked;   // skip the 16-key tiles no row of a query tile sees
                    if (masked && p0 >= 4096) {
                        const int sparse_rows = p0 + m - first_sparse;
                        if (!b.index_scores) {
                            k4_qsa_compact_rows<<<sparse_rows, 256, 0, b.st>>>(
                                b.index_keep, first_sparse, capacity / CRATIO, b.glist);
                        }
#if Q4_TP == 4
                        if (kv_q8)
                            p4_flash_gather2<true><<<(sparse_rows + 1) / 2, 256, 0, b.st>>>(
                                b.Q16, nullptr, nullptr, b.QG, p0, first_sparse, sparse_rows, b.glist, b.AO, K.ptab_d,
                                K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                        else
                            p4_flash_gather2<false><<<(sparse_rows + 1) / 2, 256, 0, b.st>>>(
                                b.Q16, K.kc[il], K.vc[il], b.QG, p0, first_sparse, sparse_rows, b.glist, b.AO, K.ptab_d);
#else
                        if (kv_q8)
                            p4_flash_gather<true><<<sparse_rows, 256, 0, b.st>>>(
                                b.Q16, nullptr, nullptr, b.QG, p0, first_sparse, b.glist, b.AO, K.ptab_d,
                                K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                        else
                            p4_flash_gather<false><<<sparse_rows, 256, 0, b.st>>>(
                                b.Q16, K.kc[il], K.vc[il], b.QG, p0, first_sparse, b.glist, b.AO, K.ptab_d);
#endif
                    } else {
                        if (skip)
                            p4_tile_list<<<(m + P4_QB - 1) / P4_QB, 256, 0, b.st>>>(
                                b.index_keep, p0, m, first_sparse, capacity / CRATIO, b.tile_list, b.tile_count, capacity / P4_KT + 1);
                        if (kv_q8)
                            p4_flash2<true><<<dim3(QR_HQL, (m + 63) / 64), 512, 0, b.st>>>(
                                b.Q16, nullptr, nullptr, b.QG, p0, m, b.AO,
                                masked ? b.index_keep : nullptr, first_sparse, capacity / CRATIO,
                                skip ? b.tile_list : nullptr, b.tile_count, capacity / P4_KT + 1, K.ptab_d,
                                K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il]);
                        else
                            p4_flash2<false><<<dim3(QR_HQL, (m + 63) / 64), 512, 0, b.st>>>(
                                b.Q16, K.kc[il], K.vc[il], b.QG, p0, m, b.AO,
                                masked ? b.index_keep : nullptr, first_sparse, capacity / CRATIO,
                                skip ? b.tile_list : nullptr, b.tile_count, capacity / P4_KT + 1, K.ptab_d);
                    }
                    pf_quant<<<m, 256, 0, b.st>>>(b.AO, QR_HQL * HD, QR_HQL * HD, b.PA.q, b.PA.s, Mp, 0);
                    gemm_part(c, b.PA, l.wo, m, Mp, pr0, pr1
#if Q4_TP == 4
                              , sp_active
#endif
                    );
                }
            }
            if (dump.full() || (dump.on && dump.dflash2_taps && tap >= 0)) {
                sync0();
                drows(nm(dump.dflash2_taps ? "dflash2_tap" : "hc_mixed", il), 0, P[c0].MIX, D, m);
            }
            mark(recr ? 1 : 2);   // GDN / attention
#if Q4_TP == 4
            if (sp_active) exchange_combine_sp(stage, sp, il, 1);
            else
#endif
                exchange_combine(stage, m, il, 1, Mp);
            mark(3);   // exchange
            if (dump.full()) {
                sync0();
                drows(nm(recr ? "linear_attn_out" : "attn_output", il), 0, P[c0].BLK, D, m);
                drows(nm("hc_combine", il), 0, P[c0].R, HCD, m);
            }
            // ---- MoE FFN
            const int xb = xbuf[stage];
#if Q4_TP == 4
            if (sp_active) {
                for (int lc = 0; lc < Q4_TP; lc++) {
                    const int c = c0 + lc; on(c);
                    p4_card & b = P[c];
                    const qr_layer & l = C[c].ly[il];
                    mix_sp(c, sp, l.hc_norm[1], l.hc_di[1], l.hc_up[1], l.sgw, true);
                    if (lc == 0) mark(5);
                    const int r0 = sp.r0[lc], ml = sp.ml[lc];
                    if (ml <= 128)
                        k4_router_sm<<<dim3((ml + 15) / 16, NE / 16), 64, 0, b.st>>>(b.MIX + (size_t) r0 * D, l.router, b.RL + (size_t) r0 * NE, ml);
                    else
                        k4_router<<<dim3((ml + RT4_R - 1) / RT4_R, NE / RT4_E), 256, 0, b.st>>>(b.MIX + (size_t) r0 * D, l.router, b.RL + (size_t) r0 * NE, ml);
                    if (lc == 0) mark(9);
                    k4_topk<<<(ml + 3) / 4, 256, 0, b.st>>>(b.RL + (size_t) r0 * NE, hp.expert_scale, b.IDS + (size_t) r0 * NE_USED, b.WTS + (size_t) r0 * NE_USED, ml);
                }
                allgather_p2k_sp(stage, sp, Mp, true, false);
                mark(3);   // ag P2K + IDS/WTS/SG
            }
#endif
            for (int lc = 0; lc < Q4_TP; lc++) {
                const int c = c0 + lc;
                on(c);
                p4_card & b = P[c];
                const qr_layer & l = C[c].ly[il];
                const int np = m * NE_USED;
#if Q4_TP == 4
                const int pr0 = sp_active ? sp.h0[(lc & 1) ^ 1] : 0;
                const int pr1 = sp_active ? (pr0 + sp.hl[(lc & 1) ^ 1]) : (1 << 30);
                if (!sp_active)
#else
                const int pr0 = 0, pr1 = 1 << 30;
#endif
                {
                    mix(c, l.hc_norm[1], l.hc_di[1], l.hc_up[1], m, Mp, l.sgw, true);
                    if (lc == 0) mark(5);
                    if (m <= 128)
                        k4_router_sm<<<dim3((m + 15) / 16, NE / 16), 64, 0, b.st>>>(b.MIX, l.router, b.RL, m);
                    else
                        k4_router<<<dim3((m + RT4_R - 1) / RT4_R, NE / RT4_E), 256, 0, b.st>>>(b.MIX, l.router, b.RL, m);
                }
                // Launch shared expert on aux stream AFTER router/AG so it overlaps with topk/sort/tiles/MoE tails
                QR_CHECK(hipEventRecord(b.ev_sh0, b.st));
                QR_CHECK(hipStreamWaitEvent(b.aux, b.ev_sh0, 0));
                gemm_swi(c, b.P2K, l.gs, l.us, b.PS, m, Mp, b.aux);
                gemm(c, b.PS, l.ds, b.YS, D, D, m, Mp, b.aux);
                QR_CHECK(hipEventRecord(b.ev_sh1, b.aux));
#if Q4_TP == 4
                if (!sp_active)
#endif
                {
                    if (lc == 0) mark(9);   // router
                    k4_topk<<<(m + 3) / 4, 256, 0, b.st>>>(b.RL, hp.expert_scale, b.IDS, b.WTS, m);
                }
                k4_sort<<<1, 256, 0, b.st>>>(b.IDS, np, b.START, b.PERM, b.INV2);
                const int per = np / NE, bn = per < 12 ? 16 : per < 48 ? 32 : 64;
                if (bn == 16) k4_tiles<16><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                else if (bn == 32) k4_tiles<32><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                else k4_tiles<64><<<1, 256, 0, b.st>>>(b.START, b.TM, b.NTL);
                p4_swo so; so.q = b.APQ.q; so.qs = b.APQ.s; so.np = np;
                if (lc == 0) mark(10);   // topk sort tiles
                moe<1, 1>(c, bn, np, l.ge, &l.ue, b.P2K, Mp, nullptr, P4_FL, so);
                if (lc == 0) mark(11);   // experts gate up
                moe<0, 0>(c, bn, np, l.de, nullptr, b.APQ, np, (float *) b.YD, D, p4_swo{});
                if (lc == 0) mark(12);   // experts down
                QR_CHECK(hipStreamWaitEvent(b.st, b.ev_sh1, 0));
                if (lc == 0) mark(13);   // shared expert wait
#if Q4_TP == 4
                if (sp_active)
                    k4_moe_reduce_q8<<<m, 256, 0, b.st>>>(b.YD, b.INV2, b.WTS, b.YS, b.SG,
                        (int8_t *) b.PART[xb], b.PART_S[xb],
                        (int8_t *) P[q4_peer(c)].PEER[xb], P[q4_peer(c)].PEER_S[xb], pr0, pr1);
                else
#endif
                    k4_moe_reduce<<<m, 256, 0, b.st>>>(b.YD, b.INV2, b.WTS, b.YS, b.SG, b.PART[xb],
                                                       qz_link == QZ_LINK_P2P ? P[q4_peer(c)].PEER[xb] : nullptr, pr0, pr1);
            }
            if (dump.full()) { sync0(); drows(nm("hc_mixed", il), 1, P[c0].MIX, D, m); drows_i(nm("ffn_moe_topk", il), 0, P[c0].IDS, NE_USED, m); }
            mark(4);   // MoE
            const bool fuse_next = (il + 1 < le) && (il + 1 != PLE_LAYER);
#if Q4_TP == 4
            if (sp_active) exchange_combine_sp(stage, sp, fuse_next ? il + 1 : -1, 0);
            else
#endif
                exchange_combine(stage, m, fuse_next ? il + 1 : -1, 0, Mp);
            mark(3);
            pre_normed = fuse_next;
            if (dump.full()) {
                sync0();
                drows(nm("ffn_out", il), 0, P[c0].BLK, D, m);
                drows(nm("l_last", il), 0, P[c0].R, HCD, m);
            }
        }
#if Q4_TP == 4
        if (sp_active && use_mtp) {
            allgather_r_sp(stage, sp);
            mark(3);
        }
#endif
        if (pfprof && pev.size() > 1) {
            sync0();
            double t[16] = {};
            for (size_t i = 1; i < pev.size(); ++i) {
                float ms = 0;
                QR_CHECK(hipEventElapsedTime(&ms, pev[i - 1], pev[i]));
                if (pkind[i] >= 0) t[pkind[i]] += ms;
            }
            fprintf(stderr, "q4 pfprof m %d p0 %d: ple %.2f gdn %.2f attn %.2f exch %.2f moe %.2f ms | mix %.2f gdn: proj %.2f conv %.2f scan %.2f | moe: router %.2f sort %.2f gu %.2f down %.2f shwait %.2f\n",
                    m, p0, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12], t[13]);
            for (hipEvent_t e : pev) (void) hipEventDestroy(e);
        }
    }

    // A short chunk through the verify rounds (QZ_Q4_PF_WIDE rows at most, default 32,
    // 0 = off). The rule reads only the chunk's length (and the request's images), so a
    // request is computed the same way solo, as a batch joiner and on a resume: all of them
    // prefill on the live state. 2x MI50, ms (prefill kernels / verify rounds):
    // 8 rows 81 / 16, 16 rows 85 / 30, 32 rows 90 / 59, 48 rows 94 / 87 at pos 4116;
    // 48 rows 67 / 90 at pos 276.
    bool chunk_verify_on(int m) const {
        static const int max_rows = qz_env_int("QZ_Q4_PF_WIDE", 32);
        if (QZ_NC != 2 || Q4_PP != 1 || max_rows <= 0 || m < 2 || m > std::min(max_rows, 8 * QZ_PF_VMAX_ROUNDS))
            return false;
        return use_verify && Y[0].v8_ws && Y[1].v8_ws;
    }

    // rows p0 .. p0 + m - 1 in rounds of T in {8, 4, 3, 2} (exact: no padded rows), every row
    // accepted: each round's row 0 commits in the round, its others are replayed by the next
    // round (n_rep) and the last round's by commit_pending. Per round, as the DFlash2 round:
    // the drafter's taps (fill_df; every row, also below the request's drafter floor, which
    // only saves the prefill kernels work), and the rows' hidden for the chunk's MTP entries.
    void chunk_verify(const int32_t * tok, int p0, int m) {
        int Ts[QZ_PF_VMAX_ROUNDS], nr = 0;
        for (int left = m; left > 0;) {
            int T = left >= 8 ? 8 : left;
            if (T == 5 || T == 6 || T == 7) T = 4;   // 5 = 3 + 2, 6 = 4 + 2, 7 = 4 + 3
            if (left == 9) T = 4;                    // 9 = 4 + 3 + 2 (no 1-row round)
            if (left - T == 1) T = (T == 8 ? 4 : T - 1);
            Ts[nr++] = T;
            left -= T;
        }
        int q = p0, n_rep = 0;
        int vbest[Q4_TMAX];
        for (int i = 0; i < nr; ++i) {
            const int T = Ts[i];
            const int32_t * vt = tok + (q - p0);
            verify(T, vt, q, n_rep, vbest);
            for (int r = 0; r < T; ++r) toks.push_back(vt[r]);
            if (df_cache) fill_df(q, T);
            if (use_mtp)   // the rows' hidden, for the chunk's MTP entries after the last round
                for (int c = 0; c < 2; ++c) {
                    on(c);
                    for (int r = 0; r < T; ++r)
                        QR_CHECK(hipMemcpyAsync(P[c].R + (size_t) (q - p0 + r) * HCD, Y[c].rows[r].R, HCD * sizeof(float),
                                                hipMemcpyDeviceToDevice, P[c].st));
                }
            for (int c = 0; c < 2; ++c) { on(c); QR_CHECK(hipStreamSynchronize(P[c].st)); }
            if (df_cache) commit_df(q + T, q);
            n_rep = T - 1;
            q += T;
        }
        commit_pending(p0 + m, n_rep);
        if (use_mtp) {
            for (int c = 0; c < 2; ++c) {
                on(c);
                QR_CHECK(hipMemcpyAsync(P[c].TOK, tok, (size_t) m * sizeof(int32_t), hipMemcpyHostToDevice, P[c].st));
            }
            mtp_fill(tok, p0, m);
            for (int c = 0; c < 2; ++c) { on(c); QR_CHECK(hipStreamSynchronize(P[c].st)); }
        }
    }

    // rows p0 .. p0 + m - 1 of the prompt; mm carries the request's images (two cards only)
    void chunk(const int32_t * tok, int p0, int m, int df_floor = 0, const q4_mm_view * mm = nullptr) {
        const int Mp = (m + PF_MT - 1) / PF_MT * PF_MT;
#if Q4_PP == 2
        // Two stages (no images): stage 0 runs this chunk while stage 1 may still
        // run the previous one; the stages hand R over through two slots.
        (void) mm;
        const int df_start = std::max(p0, std::max(df_floor, p0 + m - DF_KV_WINDOW));
        const int df_skip = df_start - p0;
        const int df_rows = std::max(0, m - df_skip);
        const int slot = pp_slot;
        if (pp_free_rec[slot])   // stage 1 has taken the slot's previous rows
            for (int lc = 0; lc < 2; ++lc) { on(2 + lc); QR_CHECK(hipEventSynchronize(P[2 + lc].ev_pp_free[slot])); }
        int * rw_h = P[0].RW_H[slot];
        for (int r = 0; r < m; r++) {
            toks.push_back(tok[r]);
            const int n = (int) toks.size();
            q40_ple_rows(tok[r], n >= 2 ? toks[n - 2] : -1, n >= 3 ? toks[n - 3] : -1, hp, &rw_h[(size_t) r * PLE_HEADS]);
        }
        memcpy(P[1].RW_H[slot], rw_h, (size_t) m * PLE_HEADS * sizeof(int));
        for (int c = 0; c < 2; c++) {
            on(c);
            p4_card & b = P[c];
            QR_CHECK(hipMemcpyAsync(b.TOK, tok, (size_t) m * 4, hipMemcpyHostToDevice, b.st));
            QR_CHECK(hipMemcpyAsync(b.RW, b.RW_H[slot], (size_t) m * PLE_HEADS * 4, hipMemcpyHostToDevice, b.st));
            k4_embed<<<m, 256, 0, b.st>>>(b.TOK, C[c].emb_v, C[c].emb_s, C[c].emb_ld, b.R, p0, nullptr, nullptr);
        }
        chunk_stage(0, p0, m, Mp, df_skip, df_rows);
        for (int c = 0; c < 2; c++) {   // stage 0 -> stage 1, card c -> card c + 2
            on(c);
            QR_CHECK(qz_xcopy(P[c + 2].R_pp[slot], c + 2, qz_xdst(P[c + 2].st), P[c].R, c, P[c].st, (size_t) m * HCD * 4));
            if constexpr (Q4_SPLIT > DF_TAP_LAYERS[0]) {
                if (df_cache && df_rows > 0)
                    QR_CHECK(qz_xcopy(P[c + 2].T0_pp[slot], c + 2, qz_xdst(P[c + 2].st), P[c].T0_pp[0], c, P[c].st, (size_t) df_rows * D * 4));
            }
            QR_CHECK(hipEventRecord(P[c].ev_pp_ready[slot], P[c].st));
        }
        for (int lc = 0; lc < 2; lc++) {
            const int c = 2 + lc;
            on(c);
            QR_CHECK(hipStreamWaitEvent(P[c].st, P[lc].ev_pp_ready[slot], 0));
            QR_CHECK(hipMemcpyAsync(P[c].R, P[c].R_pp[slot], (size_t) m * HCD * 4, hipMemcpyDeviceToDevice, P[c].st));
            if constexpr (Q4_SPLIT > DF_TAP_LAYERS[0]) {
                if (df_cache && df_rows > 0)
                    df_cache->capture(lc, 0, P[c].T0_pp[slot], df_rows, P[c].st);
            }
            QR_CHECK(hipEventRecord(P[c].ev_pp_free[slot], P[c].st));
        }
        chunk_stage(1, p0, m, Mp, df_skip, df_rows);
        if (df_cache && df_rows > 0) {
            for (int lc = 0; lc < 2; ++lc) { on(2 + lc); QR_CHECK(hipStreamSynchronize(P[2 + lc].st)); }
            fill_df(df_start, df_rows);
            commit_df(df_start + df_rows, df_start);
        }
        if (use_mtp) mtp_fill(tok, p0, m);
        pp_free_rec[slot] = true;
        pp_slot ^= 1;
#else
        if (!mm && chunk_verify_on(m)) { chunk_verify(tok, p0, m); return; }
        const int df_start = std::max(p0, std::max(df_floor, p0 + m - DF_KV_WINDOW));
        const int df_skip = df_start - p0;
        const int df_rows = std::max(0, m - df_skip);
        std::vector<int> rw((size_t) m * PLE_HEADS);
        for (int r = 0; r < m; r++) {
            toks.push_back(tok[r]);
            const int n = (int) toks.size();
            q40_ple_rows(tok[r], n >= 2 ? toks[n - 2] : -1, n >= 3 ? toks[n - 3] : -1, hp, &rw[(size_t) r * PLE_HEADS]);
        }
        for (int c = 0; c < Q4_TP; c++) {
            on(c);
            p4_card & b = P[c];
            QR_CHECK(hipMemcpyAsync(b.TOK, tok, (size_t) m * 4, hipMemcpyHostToDevice, b.st));
            QR_CHECK(hipMemcpyAsync(b.RW, rw.data(), rw.size() * 4, hipMemcpyHostToDevice, b.st));
            k4_embed<<<m, 256, 0, b.st>>>(b.TOK, C[c].emb_v, C[c].emb_s, C[c].emb_ld, b.R,
                                          p0, mm ? mm->irow[c] : nullptr, mm ? mm->rows[c] : nullptr);
        }
        chunk_stage(0, p0, m, Mp, df_skip, df_rows, mm);
        if (use_mtp) mtp_fill(tok, p0, m, nullptr, mm);
        if (df_rows > 0) fill_df(p0 + df_skip, df_rows);
        for (int c = 0; c < Q4_TP; c++) { on(c); QR_CHECK(hipStreamSynchronize(P[c].st)); QR_CHECK(hipGetLastError()); }
        commit_df(p0 + m, df_rows > 0 ? p0 + df_skip : p0 + m);
#endif
    }

    // the prompt: all but its last token prefilled in chunks, the last one stepped (its logits)
    int run_prompt(const int32_t * prompt, int n) {
        const char * e = getenv("QWEN4_PREFILL");
        if ((e && !strcmp(e, "0")) || n < 2) return run_prompt_as<q4p_engine>(prompt, n);
        if (!pf_ready && !pf_alloc()) return -1;
        const auto t0 = std::chrono::steady_clock::now();
        const int df_floor = std::max(0, n - DF_KV_WINDOW);
        for (int p0 = 0; p0 < n - 1; p0 += P4_M) {
            const int m = std::min(P4_M, n - 1 - p0);
            chunk(prompt + p0, p0, m, df_floor);
        }
#if Q4_PP == 2
        sync_prefill();
#endif
        const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "qwen4 m3: prefilled %d rows in %.3f s (%.0f tok/s)\n", n - 1, tp, (n - 1) / tp);
        return prefill_last(prompt[n - 1], n - 1);
    }
};

extern "C" int qz_qwen4_m3_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir) {
    return qr_drive<q4p_engine>(model, prompt, n, n_gen, gen, dump_dir, "m3");
}
