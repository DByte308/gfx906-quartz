// Batched DSpark drafting across K = 2..8 greedy streams in one forward pass per round.
// Shares all 3 DFlash layers' weights, lm_head (246 MB), and fold (51 MB/step) across all
// drafting streams while running per-stream 3-layer KV attention and per-slot Markov state.
// Included in ink2_model.cpp right after ink2_dspark.h.
#pragma once

struct ds_bstream {
    int sl, tok, pos, nd;
    int * pt[QZ_NC];
    int * out;
};

struct ds_bmeta {
    int K, max_nd;
    int tok[VR], a[VR], sl[VR], nd[VR];
    int lo[VR][DS_NL], cks[VR][DS_NL], nsp[VR][DS_NL];
    const int * pt[VR];
};

static __global__ __launch_bounds__(256) void k_ds_bembed(
        const char * ev, const __half * es, const ds_bmeta * bm,
        const float * w, float eps, float * x, const float * mask) {
    const int row = blockIdx.x, s = row / DS_BS, lr = row % DS_BS;
    float * xr = x + (size_t) row * D;
    if (lr == 0) d_embed(ev, es, bm->tok[s], w, eps, xr, threadIdx.x, true);
    else for (int i = threadIdx.x; i < D; i += 256) xr[i] = mask[i];
}

static __global__ __launch_bounds__(256) void k_ds_bquant(
        const float * x, const float * w, int K, int M,
        unsigned char * q, float * qs, float eps) {
    __shared__ float red[4];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float * xr = x + (size_t) row * K;
    float ss[1] = {0.f};
    for (int i = tid; i < K; i += 256) { const float v = xr[i]; ss[0] += v * v; }
    bsum<1>(ss, red);
    const float r = rsqrtf(ss[0] / K + eps);
    for (int i = tid; i < K; i += 256)
        pf_quant_unit(xr[i] * r * w[i], i, row, M, (int8_t *) q, qs, tid & 31);
}

static __global__ __launch_bounds__(128) void k_ds_bhnorm_rope(
        float * xq, const float * wq, float * xk, const float * wk,
        const ds_bmeta * bm, float eps) {
    __shared__ float red[4], sbuf[HD];
    const int b = blockIdx.x, row = blockIdx.y, e = threadIdx.x;
    const int s = row / DS_BS, lr = row % DS_BS;
    const bool isq = b < DS_NQL;
    const int h = isq ? b : b - DS_NQL;
    const float * w = isq ? wq : wk;
    float * xr = (isq ? xq : xk) + ((size_t) row * (isq ? DS_NQL : DS_NKVL) + h) * HD;
    const float v = xr[e];
    float ss = v * v;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 64);
    if ((e & 63) == 0) red[e >> 6] = ss;
    __syncthreads();
    const float r = rsqrtf((red[0] + red[1]) / HD + eps);
    sbuf[e] = v * r * w[e];
    __syncthreads();
    if (e < HD / 2) {
        const float inv = powf(DS_THETA, -2.f * e / HD);
        const float ang = (float) (bm->a[s] + lr) * inv;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float x0 = sbuf[e], x1 = sbuf[e + HD / 2];
        xr[e] = x0 * cs - x1 * sn;
        xr[e + HD / 2] = x0 * sn + x1 * cs;
    }
}

static __global__ __launch_bounds__(DS_ATT_T) void k_ds_battn(
        const float * q0, const __half * ck, const __half * cv,
        const float * kb0, const float * vb0, const ds_bmeta * bm,
        int layer_idx, float * part0, size_t part_stride) {
    __shared__ float sk[DS_TILE * DS_TROW], sv[DS_TILE * DS_TROW];
    const int kh = blockIdx.x, sp = blockIdx.y, s = blockIdx.z, tid = threadIdx.x;
    const int nspl = bm->nsp[s][layer_idx];
    if (sp >= nspl) return;
    const int lo = bm->lo[s][layer_idx], a = bm->a[s], cks = bm->cks[s][layer_idx];
    const int * pt = bm->pt[s];
    const float * q = q0 + (size_t) s * DS_BS * DS_QL;
    const float * kb = kb0 + (size_t) s * DS_BS * DS_KVL;
    const float * vb = vb0 + (size_t) s * DS_BS * DS_KVL;
    float * part = part0 + (size_t) s * part_stride;
    const int grp = tid >> 3, li = tid & 7;
    const int r = grp % DS_BS, gq = grp / DS_BS, h = kh * DS_GQA + gq;
    const float scale = FL_L2E / sqrtf((float) HD);
    float qq[16], o[16];
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        qq[k] = q[((size_t) r * DS_NQL + h) * HD + li * 16 + k] * scale;
        o[k] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    const int jb = sp * cks, je = min(a - lo, jb + cks);
    const int lt = tid / (HD / 8), ldq = (tid % (HD / 8)) * 8;
    const int lds = lt * DS_TROW + (ldq >> 4) * DS_TPAD + (ldq & 15);
    uint4 kc, vc;
    auto fetch = [&](int t0, int n) {
        const int p = lo + t0 + min(lt, n - 1);
        const size_t so = (pt ? (size_t) qz_gp(pt)[p >> 6] * 64 + (p & 63) : ink_kv_row(p)) * DS_KVL + kh * HD + ldq;
        kc = *(const uint4 *) (ck + so); vc = *(const uint4 *) (cv + so);
    };
    if (jb < je) fetch(jb, min(DS_TILE, je - jb));
    for (int t0 = jb; t0 < je; t0 += DS_TILE) {
        const int n = min(DS_TILE, je - t0);
        float f[8];
        __syncthreads();
        att_h8(kc, f); ds_st8(sk + lds, f);
        att_h8(vc, f); ds_st8(sv + lds, f);
        if (t0 + DS_TILE < je) fetch(t0 + DS_TILE, min(DS_TILE, je - t0 - DS_TILE));
        __syncthreads();
        ds_attn_tile(qq, sk, sv, li, o, m, l, n);
    }
    if (sp == nspl - 1)
        for (int t = 0; t < DS_BS; t++) {
            float kf[16], vf[16];
            ds_ld16(kb + (size_t) t * DS_KVL + kh * HD + li * 16, kf);
            ds_ld16(vb + (size_t) t * DS_KVL + kh * HD + li * 16, vf);
            ds_attn_key(qq, kf, vf, o, m, l);
        }
    float * P = part + (((size_t) kh * DS_NSPL + sp) * DS_NQV + grp) * DS_PW;
    if (li == 0) { P[0] = m; P[1] = l; }
    #pragma unroll
    for (int k = 0; k < 16; k++) P[2 + li * 16 + k] = o[k];
}

static __global__ __launch_bounds__(128) void k_ds_battn_merge_quant(
        const float * part0, size_t part_stride, unsigned char * oq, float * os,
        const ds_bmeta * bm, int layer_idx, int M) {
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const int s = row / DS_BS, r = row % DS_BS;
    const int nspl = bm->nsp[s][layer_idx];
    const int kh = h / DS_GQA, grp = (h % DS_GQA) * DS_BS + r;
    const float * B = part0 + (size_t) s * part_stride + ((size_t) kh * DS_NSPL * DS_NQV + grp) * DS_PW;
    float M_ = -INFINITY;
    for (int sp = 0; sp < nspl; sp++) M_ = fmaxf(M_, B[(size_t) sp * DS_NQV * DS_PW]);
    float L = 0.f, O = 0.f;
    #pragma unroll 1
    for (int w0 = 0; w0 < nspl; w0 += 16) {
        float pm[16], pl[16], po[16];
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            const int sp = min(w0 + k, nspl - 1);
            const float * P = B + (size_t) sp * DS_NQV * DS_PW;
            pm[k] = w0 + k < nspl ? P[0] : -INFINITY;
            pl[k] = P[1]; po[k] = P[2 + d];
        }
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            if (pm[k] == -INFINITY) continue;
            const float e = __builtin_amdgcn_exp2f(pm[k] - M_);
            L += pl[k] * e; O += po[k] * e;
        }
    }
    pf_quant_unit(O / L, h * HD + d, row, M, (int8_t *) oq, os, d & 31);
}

static __global__ __launch_bounds__(256) void k_ds_badd_quant(
        float * x, pfparts P, const float * w, int K, int M,
        unsigned char * q, float * qs, float eps) {
    __shared__ float red[4];
    const int row = blockIdx.x, tid = threadIdx.x;
    float * xr = x + (size_t) row * K;
    float ss[1] = {0.f};
    for (int i = tid; i < K; i += 256) {
        const float v = xr[i] + pf_psum(P, (size_t) row * K + i);
        xr[i] = v; ss[0] += v * v;
    }
    bsum<1>(ss, red);
    const float r = rsqrtf(ss[0] / K + eps);
    for (int i = tid; i < K; i += 256)
        pf_quant_unit(xr[i] * r * w[i], i, row, M, (int8_t *) q, qs, tid & 31);
}

static __global__ __launch_bounds__(256) void k_ds_bswiglu_quant(
        const float * g, const float * u, int K, int M,
        unsigned char * q, float * qs) {
    const int row = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= K) return;
    const size_t o = (size_t) row * K + i;
    const float gv = g[o], y = gv / (1.f + expf(-gv)) * u[o];
    pf_quant_unit(y, i, row, M, (int8_t *) q, qs, threadIdx.x & 31);
}

// Last DFlash layer output: for each stream s and draft r = 0..max_nd-1 (row = s*max_nd + r),
// reads bX/bY at s*DS_BS + r + 1, RMSNorm(onorm) -> bhid[row] and pf_quant -> bhq/bhs.
static __global__ __launch_bounds__(256) void k_ds_bhidden(
        const float * x, pfparts P, const float * w, int max_nd, int M_hid,
        unsigned char * hq, float * hs, float * hid, float eps) {
    __shared__ float red[4];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int s = row / max_nd, r = row % max_nd;
    const int src_row = s * DS_BS + r + 1;
    const float * xr = x + (size_t) src_row * D;
    float * ho = hid + (size_t) row * D;
    float ss[1] = {0.f};
    for (int i = tid; i < D; i += 256) {
        const float v = xr[i] + pf_psum(P, (size_t) src_row * D + i);
        ho[i] = v; ss[0] += v * v;
    }
    bsum<1>(ss, red);
    const float inv = rsqrtf(ss[0] / D + eps);
    for (int i = tid; i < D; i += 256) {
        const float v = ho[i] * inv * w[i];
        ho[i] = v;
        pf_quant_unit(v, i, row, M_hid, (int8_t *) hq, hs, tid & 31);
    }
}

// Batched Markov joint: grid (3 * DS_R / 8, K), block 512. Card 0 only.
static __global__ __launch_bounds__(512) void k_ds_bjoint(
        const uint16_t * W, const float * bias, const float * state0,
        const uint16_t * w1, int step, const ds_bmeta * bm,
        const float * hid0, const float * gslot0, float * joint0,
        const int * bout) {
    const int s = blockIdx.y;
    const int prev = step == 1 ? bm->tok[s] : bout[s * DS_BS + (step - 2)];
    const int r = blockIdx.x * 8 + (threadIdx.x >> 6), lane = threadIdx.x & 63;
    if (r >= 3 * DS_R) return;
    const float * state = state0 + (size_t) s * DS_R;
    const float * hid = hid0 + ((size_t) s * bm->max_nd + (step - 1)) * D;
    const float * g = gslot0 + (size_t) bm->sl[s] * D;
    const uint16_t * wr = W + (size_t) r * (2 * DS_R + 2 * D);
    const uint16_t * e = w1 + (size_t) prev * DS_R;
    float acc = 0.f;
    for (int k = lane; k < DS_R; k += 64) acc += ds_bf16(wr[k]) * state[k] + ds_bf16(wr[DS_R + k]) * ds_bf16(e[k]);
    for (int k = lane; k < D; k += 64) acc += ds_bf16(wr[2 * DS_R + k]) * hid[k] + ds_bf16(wr[2 * DS_R + D + k]) * g[k];
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 64);
    if (lane == 0) joint0[(size_t) s * 3 * DS_R + r] = acc + bias[r];
}

// Batched Markov update: grid K, block 256. Card 0 only.
static __global__ __launch_bounds__(256) void k_ds_bmarkov(
        const float * joint0, float * state0, float * lat10) {
    const int s = blockIdx.x, k = threadIdx.x;
    const float * joint = joint0 + (size_t) s * 3 * DS_R;
    float * state = state0 + (size_t) s * DS_R;
    float * lat1 = lat10 + (size_t) s * (DS_R + 1);
    const float gate = 1.f / (1.f + expf(-joint[k])), cand = tanhf(joint[DS_R + k]);
    state[k] = cand + gate * (state[k] - cand);
    lat1[k] = tanhf(joint[2 * DS_R + k]);
    if (k == 0) lat1[DS_R] = 1.f;
}

// Batched fold + argmax: reads the 51 MB fold[c] ONCE per step across all K streams!
// Grid (ceil(nvalid / (256 * 2))), block 256. 2 vocab columns per thread -> <= 16 VGPRs.
static __global__ __launch_bounds__(256) void k_ds_bfold_argmax(
        const float * __restrict__ base0, size_t base_stride, int max_nd, int r_idx,
        const __half * __restrict__ fold, int nhp, int nvalid,
        const float * __restrict__ lat10, int id0, int K,
        unsigned long long * __restrict__ best) {
    __shared__ float sl[VR][DS_R + 1];
    const int tid = threadIdx.x;
    for (int idx = tid; idx < K * (DS_R + 1); idx += 256)
        sl[idx / (DS_R + 1)][idx % (DS_R + 1)] = lat10[idx];
    __syncthreads();
    const int v0 = (blockIdx.x * 256 + tid) * 2;
    unsigned long long keys[VR];
    #pragma unroll
    for (int s = 0; s < VR; s++) keys[s] = 0;
    if (v0 < nvalid) {
        float s0[VR], s1[VR];
        #pragma unroll
        for (int s = 0; s < VR; s++) {
            if (s < K) {
                const float * b = base0 + ((size_t) s * max_nd + r_idx) * base_stride;
                s0[s] = b[v0];
                s1[s] = v0 + 1 < nvalid ? b[v0 + 1] : 0.f;
            } else {
                s0[s] = 0.f; s1[s] = 0.f;
            }
        }
        const __half * p = fold + v0;
        #pragma unroll 4
        for (int j = 0; j <= DS_R; j++) {
            const __half2 h01 = *(const __half2 *) p;
            const float f0 = __low2float(h01), f1 = __high2float(h01);
            #pragma unroll
            for (int s = 0; s < VR; s++) {
                if (s < K) {
                    const float lj = sl[s][j];
                    s0[s] = fmaf(lj, f0, s0[s]);
                    s1[s] = fmaf(lj, f1, s1[s]);
                }
            }
            p += nhp;
        }
        #pragma unroll
        for (int s = 0; s < VR; s++) {
            if (s < K) {
                unsigned int u0 = __float_as_uint(s0[s]);
                u0 = (u0 & 0x80000000u) ? ~u0 : (u0 | 0x80000000u);
                unsigned long long k0 = ((unsigned long long) u0 << 32) | (unsigned int) ~(unsigned int) (id0 + v0);
                if (v0 + 1 < nvalid) {
                    unsigned int u1 = __float_as_uint(s1[s]);
                    u1 = (u1 & 0x80000000u) ? ~u1 : (u1 | 0x80000000u);
                    unsigned long long k1 = ((unsigned long long) u1 << 32) | (unsigned int) ~(unsigned int) (id0 + v0 + 1);
                    k0 = k1 > k0 ? k1 : k0;
                }
                keys[s] = k0;
            }
        }
    }
    __shared__ unsigned long long sb[VR][4];
    const int wave = tid >> 6, lane = tid & 63;
    for (int s = 0; s < K; s++) {
        unsigned long long k = keys[s];
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_xor(k, off, 64);
            k = o > k ? o : k;
        }
        if (lane == 0) sb[s][wave] = k;
    }
    __syncthreads();
    if (tid < K) {
        unsigned long long k = sb[tid][0];
        for (int w = 1; w < 4; w++) k = sb[tid][w] > k ? sb[tid][w] : k;
        atomicMax(&best[tid], k);
    }
}

static __global__ __launch_bounds__(64) void k_ds_bpick(
        const unsigned long long * best0, const unsigned long long * xbest, int K,
        int step, int * bout) {
    const int s = threadIdx.x;
    if (s >= K) return;
    unsigned long long b = best0[s];
    #pragma unroll
    for (int c = 1; c < QZ_NC; c++) {
        const unsigned long long o = xbest[(c - 1) * VR + s];
        b = o > b ? o : b;
    }
    bout[s * DS_BS + (step - 1)] = (int) ~(unsigned int) (b & 0xffffffffu);
}

struct ink2_dsbatch {
    ink2_dspark * DS = nullptr;
    ink2_pf * EPF = nullptr;
    struct bcard {
        float * X = nullptr, * Y = nullptr, * Yp[QZ_NC - 1] = {};
        unsigned char * aq = nullptr, * hq = nullptr;
        float * as = nullptr, * hs = nullptr;
        float * Q = nullptr, * Kb = nullptr, * Vb = nullptr;
        float * G = nullptr, * U = nullptr;
        float * part = nullptr, * hid = nullptr, * base = nullptr;
        float * lat1 = nullptr;
        unsigned long long * best = nullptr;
        ds_bmeta * meta_d = nullptr;
    } C[QZ_NC];
    float * bstate = nullptr, * bjoint = nullptr;
    unsigned long long * bxbest = nullptr;
    int * bout_d = nullptr, * bout_h = nullptr;
    size_t part_stride = 0;

    void init(ink2_dspark * ds, ink2_pf * pf) { DS = ds; EPF = pf; }

    void ensure() {
        if (C[0].X) return;
        part_stride = (size_t) DS_NKVL * DS_NSPL * DS_NQV * DS_PW;
        constexpr int MAX_M = VR * DS_BS;        // 64
        constexpr int MAX_H = VR * (DS_BS - 1);  // 56
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            bcard & b = C[c];
            const size_t hn = DS->E->C[c].head.N;
            ICHECK(qz_dmalloc((void **) &b.X, (size_t) MAX_M * D * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.Y, (size_t) MAX_M * D * 4, "dspark"));
            for (int j = 0; j < QZ_NC - 1; j++)
                ICHECK(qz_dmalloc((void **) &b.Yp[j], (size_t) MAX_M * D * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.aq, (size_t) MAX_M * DS_FFL, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.as, (size_t) MAX_M * (DS_FFL / 32) * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.Q, (size_t) MAX_M * DS_QL * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.Kb, (size_t) MAX_M * DS_KVL * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.Vb, (size_t) MAX_M * DS_KVL * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.G, (size_t) MAX_M * DS_FFL * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.U, (size_t) MAX_M * DS_FFL * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.part, (size_t) VR * part_stride * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.hid, (size_t) MAX_H * D * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.hq, (size_t) MAX_H * D, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.hs, (size_t) MAX_H * (D / 32) * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.base, (size_t) MAX_H * hn * 4, "dspark"));
            ICHECK(qz_dmalloc((void **) &b.lat1, (size_t) VR * (DS_R + 1) * 4, "dspark"));
            ICHECK(hipMalloc((void **) &b.best, VR * sizeof(unsigned long long)));
            ICHECK(hipMalloc((void **) &b.meta_d, sizeof(ds_bmeta)));
        }
        ICHECK(hipSetDevice(qz_dev_of(0)));
        ICHECK(qz_dmalloc((void **) &bstate, (size_t) VR * DS_R * 4, "dspark"));
        ICHECK(qz_dmalloc((void **) &bjoint, (size_t) VR * 3 * DS_R * 4, "dspark"));
        ICHECK(hipMalloc((void **) &bxbest, VR * (QZ_NC - 1) * sizeof(unsigned long long)));
        ICHECK(hipMalloc((void **) &bout_d, VR * DS_BS * sizeof(int)));
        ICHECK(hipHostMalloc((void **) &bout_h, VR * DS_BS * sizeof(int), 0));
    }

    void free_all() {
        if (!C[0].X) return;
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            bcard & b = C[c];
            auto fr = [](auto *& p) { if (p) { (void) hipFree(p); p = nullptr; } };
            fr(b.X); fr(b.Y);
            for (int j = 0; j < QZ_NC - 1; j++) fr(b.Yp[j]);
            fr(b.aq); fr(b.as); fr(b.Q); fr(b.Kb); fr(b.Vb); fr(b.G); fr(b.U);
            fr(b.part); fr(b.hid); fr(b.hq); fr(b.hs); fr(b.base); fr(b.lat1);
            fr(b.best); fr(b.meta_d);
        }
        ICHECK(hipSetDevice(qz_dev_of(0)));
        if (bstate) { (void) hipFree(bstate); bstate = nullptr; }
        if (bjoint) { (void) hipFree(bjoint); bjoint = nullptr; }
        if (bxbest) { (void) hipFree(bxbest); bxbest = nullptr; }
        if (bout_d) { (void) hipFree(bout_d); bout_d = nullptr; }
        if (bout_h) { (void) hipHostFree(bout_h); bout_h = nullptr; }
    }

    void dgemm_m(int c, std::initializer_list<dgjob> js, int m, int Mp) {
        dgjobs J{};
        int n = 0;
        J.off[0] = 0;
        for (const dgjob & g : js) {
            J.j[n] = g;
            J.off[n + 1] = J.off[n] + (g.N + 63) / 64;
            n++;
        }
        J.n = n;
        hipStream_t st = DS->E->C[c].st;
        if (m <= 8)       k_pf_dgemm8<<<dim3(J.off[n], 1), 256, 0, st>>>(J, m, Mp);
        else if (m <= 16) k_pf_dgemm16<<<dim3(J.off[n], 1), 256, 0, st>>>(J, m, Mp);
        else if (m <= 32) k_pf_dgemm32<<<dim3(J.off[n], 1), 256, 0, st>>>(J, m, Mp);
        else              k_pf_dgemm<<<dim3(J.off[n], (m + 63) / 64), 256, 0, st>>>(J, m, Mp);
    }

    pfparts bparts(int c) const {
        pfparts P{};
        P.p[c] = C[c].Y;
        for (int k = 1; k < QZ_NC; k++) P.p[(c + k) % QZ_NC] = C[c].Yp[k - 1];
        return P;
    }

    void push_y(int M) {
        ink2_engine & E = *DS->E;
        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            for (int k = 1; k < QZ_NC; k++) {
                const int d = (c + k) % QZ_NC;
                ICHECK(qz_xcopy(C[d].Yp[QZ_NC - 1 - k], d, E.C[d].st, C[c].Y, c, E.C[c].st, (size_t) M * D * 4));
            }
        }
        E.exchange();
    }

    void draft_batch(const ds_bstream * S, int K) {
        ensure();
        ink2_engine & E = *DS->E;
        int max_nd = 0;
        int nsp_max[DS_NL] = {1, 1, 1};
        ds_bmeta bm{};
        bm.K = K;
        for (int s = 0; s < K; s++) {
            bm.tok[s] = S[s].tok;
            bm.a[s] = S[s].pos;
            bm.sl[s] = S[s].sl;
            bm.nd[s] = S[s].nd;
            if (S[s].nd > max_nd) max_nd = S[s].nd;
            for (int l = 0; l < DS_NL; l++) {
                const int lo = l == 1 ? 0 : std::max(0, S[s].pos - WIN);
                const int nc = S[s].pos - lo;
                const int cks = std::max(DS_TILE, ((nc + DS_NSPL - 1) / DS_NSPL + DS_TILE - 1) / DS_TILE * DS_TILE);
                const int nsp = std::max(1, (nc + cks - 1) / cks);
                bm.lo[s][l] = lo; bm.cks[s][l] = cks; bm.nsp[s][l] = nsp;
                if (nsp > nsp_max[l]) nsp_max[l] = nsp;
            }
        }
        bm.max_nd = max_nd;
        const int M = K * DS_BS;
        const int M_hid = K * max_nd;

        for (int c = 0; c < QZ_NC; c++) {
            ICHECK(hipSetDevice(qz_dev_of(c)));
            bcard & b = C[c];
            const ink2_card & T = E.C[c];
            const auto & dk = DS->K[c];
            hipStream_t st = T.st;
            for (int s = 0; s < K; s++) bm.pt[s] = S[s].pt[c];
            ICHECK(hipMemcpyAsync(b.meta_d, &bm, sizeof(ds_bmeta), hipMemcpyHostToDevice, st));
            k_ds_bembed<<<M, 256, 0, st>>>(T.embd.v, T.embd.s, b.meta_d, T.embd_norm, E.hp.eps, b.X, dk.mask);
            k_ds_bquant<<<M, 256, 0, st>>>(b.X, dk.L[0].an, D, M, b.aq, b.as, DS_EPS);
        }

        for (int l = 0; l < DS_NL; l++) {
            for (int c = 0; c < QZ_NC; c++) {
                ICHECK(hipSetDevice(qz_dev_of(c)));
                bcard & b = C[c];
                const auto & dk = DS->K[c];
                const auto & y = dk.L[l];
                hipStream_t st = E.C[c].st;
                auto dj = [&](const qw & W, unsigned char * av, float * as, float * out, int ldc, float * out2 = nullptr) {
                    return dgjob{W.v, W.s, (const int8_t *) av, as, out, ldc, (int) W.N, (int) W.K, out2};
                };
                dgemm_m(c, {dj(y.q, b.aq, b.as, b.Q, DS_QL), dj(y.k, b.aq, b.as, b.Kb, DS_KVL), dj(y.v, b.aq, b.as, b.Vb, DS_KVL)}, M, M);
                k_ds_bhnorm_rope<<<dim3(DS_NQL + DS_NKVL, M), 128, 0, st>>>(b.Q, y.qn, b.Kb, y.kn, b.meta_d, DS_EPS);
                k_ds_battn<<<dim3(DS_NKVL, nsp_max[l], K), DS_ATT_T, 0, st>>>(b.Q, dk.ck[l], dk.cv[l], b.Kb, b.Vb, b.meta_d, l, b.part, part_stride);
                k_ds_battn_merge_quant<<<dim3(DS_NQL, M), 128, 0, st>>>(b.part, part_stride, b.aq, b.as, b.meta_d, l, M);
                float * p2 = (QZ_NC == 2 && qz_link == QZ_LINK_P2P) ? C[(c + 1) % QZ_NC].Yp[0] : nullptr;
                dgemm_m(c, {dj(y.o, b.aq, b.as, b.Y, D, p2)}, M, M);
            }
            if (QZ_NC == 2 && qz_link == QZ_LINK_P2P) E.exchange();
            else push_y(M);
            for (int c = 0; c < QZ_NC; c++) {
                ICHECK(hipSetDevice(qz_dev_of(c)));
                bcard & b = C[c];
                const auto & dk = DS->K[c];
                const auto & y = dk.L[l];
                hipStream_t st = E.C[c].st;
                k_ds_badd_quant<<<M, 256, 0, st>>>(b.X, bparts(c), y.fn, D, M, b.aq, b.as, DS_EPS);
                auto dj = [&](const qw & W, unsigned char * av, float * as, float * out, int ldc, float * out2 = nullptr) {
                    return dgjob{W.v, W.s, (const int8_t *) av, as, out, ldc, (int) W.N, (int) W.K, out2};
                };
                dgemm_m(c, {dj(y.gate, b.aq, b.as, b.G, DS_FFL), dj(y.up, b.aq, b.as, b.U, DS_FFL)}, M, M);
                k_ds_bswiglu_quant<<<dim3(DS_FFL / 256, M), 256, 0, st>>>(b.G, b.U, DS_FFL, M, b.aq, b.as);
                float * p2 = (QZ_NC == 2 && qz_link == QZ_LINK_P2P) ? C[(c + 1) % QZ_NC].Yp[0] : nullptr;
                dgemm_m(c, {dj(y.down, b.aq, b.as, b.Y, D, p2)}, M, M);
            }
            if (QZ_NC == 2 && qz_link == QZ_LINK_P2P) E.exchange();
            else push_y(M);
            for (int c = 0; c < QZ_NC; c++) {
                ICHECK(hipSetDevice(qz_dev_of(c)));
                bcard & b = C[c];
                const ink2_card & T = E.C[c];
                const auto & dk = DS->K[c];
                hipStream_t st = T.st;
                if (l + 1 < DS_NL) {
                    k_ds_badd_quant<<<M, 256, 0, st>>>(b.X, bparts(c), dk.L[l + 1].an, D, M, b.aq, b.as, DS_EPS);
                } else {
                    k_ds_bhidden<<<M_hid, 256, 0, st>>>(b.X, bparts(c), dk.onorm, max_nd, M_hid, b.hq, b.hs, b.hid, DS_EPS);
                    const dgjob hj{T.head.v, T.head.s, (const int8_t *) b.hq, b.hs, b.base, (int) T.head.N, T.nvalid, D, nullptr};
                    dgemm_m(c, {hj}, M_hid, M_hid);
                }
            }
        }

        // Batched Markov chain across all K streams (i = 1 .. max_nd)
        ICHECK(hipSetDevice(qz_dev_of(0)));
        ICHECK(hipMemsetAsync(bstate, 0, (size_t) K * DS_R * 4, E.C[0].st));
        for (int i = 1; i <= max_nd; i++) {
            ICHECK(hipSetDevice(qz_dev_of(0)));
            hipStream_t st0 = E.C[0].st;
            k_ds_bjoint<<<dim3(3 * DS_R / 8, K), 512, 0, st0>>>(
                    DS->jw, DS->jb, bstate, DS->w1, i, C[0].meta_d, C[0].hid, DS->gslot, bjoint, bout_d);
            k_ds_bmarkov<<<K, 256, 0, st0>>>(bjoint, bstate, C[0].lat1);
            for (int c = 1; c < QZ_NC; c++)
                ICHECK(qz_xcopy(C[c].lat1, c, E.C[c].st, C[0].lat1, 0, st0, (size_t) K * (DS_R + 1) * 4));
            E.exchange();
            for (int c = 0; c < QZ_NC; c++) {
                ICHECK(hipSetDevice(qz_dev_of(c)));
                hipStream_t st = E.C[c].st;
                const ink2_card & T = E.C[c];
                ICHECK(hipMemsetAsync(C[c].best, 0, (size_t) K * sizeof(unsigned long long), st));
                const int nbc = (T.nvalid + 256 * 2 - 1) / (256 * 2);
                k_ds_bfold_argmax<<<nbc, 256, 0, st>>>(
                        C[c].base, T.head.N, max_nd, i - 1, DS->fold[c], DS->nhp[c], T.nvalid,
                        C[c].lat1, T.id0, K, C[c].best);
                if (c > 0)
                    ICHECK(qz_xcopy(bxbest + (c - 1) * VR, 0, st0, C[c].best, c, st, (size_t) K * sizeof(unsigned long long)));
            }
            E.exchange();
            ICHECK(hipSetDevice(qz_dev_of(0)));
            k_ds_bpick<<<1, 64, 0, st0>>>(C[0].best, bxbest, K, i, bout_d);
        }
        ICHECK(hipSetDevice(qz_dev_of(0)));
        ICHECK(hipMemcpyAsync(bout_h, bout_d, (size_t) K * DS_BS * sizeof(int), hipMemcpyDeviceToHost, E.C[0].st));
        for (int c = 0; c < QZ_NC; c++) { ICHECK(hipSetDevice(qz_dev_of(c))); ICHECK(hipStreamSynchronize(E.C[c].st)); }
        for (int s = 0; s < K; s++)
            for (int r = 0; r < S[s].nd; r++) S[s].out[r] = bout_h[s * DS_BS + r];
    }
};
