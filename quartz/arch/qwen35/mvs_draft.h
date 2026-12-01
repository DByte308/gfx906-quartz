// mvs (phase 3 prototype): the DSpine drafter over S streams in one block pass. The draft's block rows are
// causal (attention and the bridge message), so stream s's R rows s * R .. s * R + R - 1 of the DS_T-row block
// draft exactly the first R - 1 drafts of a solo block at its anchor. Per stream: positions, the context ring
// (its own copy, filled from the verify's feature rows) and window, the anchor's code / TSV row, the chain walk.
// Included by mvs_test.h inside namespace q35. P2P link only (direct launches, no graph).

// meta (per card, H2D each round): [0 .. DS_T-1] row positions; [16 + 8 s ..] stream s: n_ctx (p0), keys, wbase,
// ps, nsp; [48] R; [49] streams
#define MVD_META 64
#define MVD_ST(s) (16 + 8 * (s))
#define MVD_NSP 48   // the captured attention grid: ds_a3_ps keeps a stream at <= 46 splits (at_o holds 65)

struct mvd_ring { const float * k[MVS_MAX]; const float * v[MVS_MAX]; };
template <class T> __device__ __forceinline__ T mvd_sel(const T (&a)[MVS_MAX], int j) {
    T p = a[0];
    #pragma unroll
    for (int k = 1; k < MVS_MAX; k++) if (j == k) p = a[k];
    return p;
}

__global__ void __launch_bounds__(128) mvd_norm_rope(float * x, const float * nw, const float * inv, int hcount,
                                                     int nrows, const int * meta) {
    const int h = blockIdx.x % hcount, r = blockIdx.x / hcount;
    if (r >= nrows) return;
    __shared__ float red[4], qs[DS_HD], rinv;
    const int e = threadIdx.x;
    float * xr = x + (size_t) r * ((size_t) hcount * DS_HD) + (size_t) h * DS_HD;
    const float v = xr[e];
    float ss = v * v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
    if ((e & 31) == 0) red[e >> 5] = ss;
    __syncthreads();
    if (e == 0) rinv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) DS_HD + DS_EPS);
    __syncthreads();
    qs[e] = v * rinv * nw[e];
    __syncthreads();
    const int p = meta[r];
    if (e < DS_HD / 2) {
        const float a = (float) p * inv[e];
        const float c = cosf(a), sn = sinf(a);
        const float x0 = qs[e], x1 = qs[e + DS_HD / 2];
        xr[e]               = x0 * c - x1 * sn;
        xr[e + DS_HD / 2]   = x0 * sn + x1 * c;
    }
}

// ds_attn_split3 per stream: blockIdx.z = stream, its R rows (8 slots, the extra mirror the last), its ring and
// window, and only its own block rows as block keys
__global__ void __launch_bounds__(256, DS_A3_W) mvd_attn(const float * q, mvd_ring RG, const float * kb, const float * vb,
                                                         const int * meta, float * part_o, float * part_ml, int nql, int hn) {
    __shared__ float4 ks[DS_A3_TL][DS_HD / 4];
    __shared__ float4 vs[DS_A3_TL][DS_HD / 4];
    const int st = blockIdx.z, R = meta[48];
    const int * ms = meta + MVD_ST(st);
    const int n_ctx = ms[0], S = ms[1], wbase = ms[2], ps = ms[3], nsp = ms[4];
    const int sp = blockIdx.x, h = blockIdx.y, th = threadIdx.x;
    if (sp >= nsp) return;
    const float * kc = mvd_sel(RG.k, st), * vc = mvd_sel(RG.v, st);
    const int qi = th >> 3, g = th & 7;
    const int lr_raw = qi >> 2, lr = min(lr_raw, R - 1), qt = st * R + lr, qj = qi & 3, hq = h * 4 + qj;
    const int ncl = n_ctx - wbase;
    const float4 * qrow = (const float4 *) (q + (size_t) qt * (nql * DS_HD) + (size_t) hq * DS_HD);
    float4 qr[4], acc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) { qr[j] = qrow[8 * j + g]; acc[j] = make_float4(0.f, 0.f, 0.f, 0.f); }
    float m = -3e30f, l = 0.f;
    const int p_lo = sp * ps, p_hi = min(S, p_lo + ps);
    const float4 * kb4 = (const float4 *) kb, * vb4 = (const float4 *) vb;
    const float4 * kc4 = (const float4 *) kc, * vc4 = (const float4 *) vc;
    float4 pk[2], pv[2];
    auto load = [&](int p0) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const int i = th + 256 * r, a = i >> 5, e4 = i & 31, p = p0 + a;
            float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), vv = kv;
            if (p < p_hi) {
                const int nb = p - ncl;
                const size_t off = (size_t) h * (DS_HD / 4) + e4;
                if (nb >= 0) {
                    kv = kb4[(size_t) (st * R + nb) * (hn * DS_HD / 4) + off];
                    vv = vb4[(size_t) (st * R + nb) * (hn * DS_HD / 4) + off];
                } else {
                    const size_t sl = (size_t) ((wbase + p) % DS_RING) * (hn * DS_HD / 4);
                    kv = kc4[sl + off];
                    vv = vc4[sl + off];
                }
            }
            pk[r] = kv;
            pv[r] = vv;
        }
    };
    for (int p0 = p_lo; p0 < p_hi; p0 += DS_A3_TL) {
        load(p0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const int i = th + 256 * r;
            ks[i >> 5][i & 31] = pk[r];
            vs[i >> 5][i & 31] = pv[r];
        }
        __syncthreads();
        float v8[8], v4[4], v2[2];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float dl = 0.f, dh = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 kl = ks[k][8 * j + g], kh = ks[8 + k][8 * j + g];
                dl += qr[j].x * kl.x + qr[j].y * kl.y + qr[j].z * kl.z + qr[j].w * kl.w;
                dh += qr[j].x * kh.x + qr[j].y * kh.y + qr[j].z * kh.z + qr[j].w * kh.w;
            }
            const bool hi = g & 4;
            v8[k] = (hi ? dh : dl) + __shfl_xor(hi ? dl : dh, 4, 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const bool hi = g & 2;
            const float mine = hi ? v8[4 + k] : v8[k], oth = hi ? v8[k] : v8[4 + k];
            v4[k] = mine + __shfl_xor(oth, 2, 8);
        }
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const bool hi = g & 1;
            const float mine = hi ? v4[2 + k] : v4[k], oth = hi ? v4[k] : v4[2 + k];
            v2[k] = mine + __shfl_xor(oth, 1, 8);
        }
        float s[2], tmax = -3e30f;
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const int p = p0 + 2 * g + k;
            bool ok = p < p_hi;
            if (ok) {
                const int nb = p - ncl;
                if (nb >= 0) ok = nb <= lr;
                else ok = wbase + p > n_ctx + lr - DS_W;
            }
            s[k] = ok ? v2[k] * 0.08838834764831845f : -3e30f;
            tmax = fmaxf(tmax, s[k]);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off, 8));
        const float mn = fmaxf(m, tmax);
        const float corr = __expf(m - mn);
        float pw[2], ls = 0.f;
        #pragma unroll
        for (int k = 0; k < 2; k++) { pw[k] = s[k] > -1e30f ? __expf(s[k] - mn) : 0.f; ls += pw[k]; }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) ls += __shfl_xor(ls, off, 8);
        l = l * corr + ls;
        m = mn;
        #pragma unroll
        for (int j = 0; j < 4; j++) { acc[j].x *= corr; acc[j].y *= corr; acc[j].z *= corr; acc[j].w *= corr; }
        #pragma unroll 2
        for (int a = 0; a < DS_A3_TL; a++) {
            const float w = __shfl((a & 1) ? pw[1] : pw[0], a >> 1, 8);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 v = vs[a][8 * j + g];
                acc[j].x += w * v.x; acc[j].y += w * v.y; acc[j].z += w * v.z; acc[j].w += w * v.w;
            }
        }
    }
    if (lr_raw >= R) return;
    const size_t qrw = (size_t) qt * nql + hq;
    float4 * po = (float4 *) (part_o + ((size_t) sp * (DS_T * nql) + qrw) * DS_HD);
    #pragma unroll
    for (int j = 0; j < 4; j++) po[8 * j + g] = acc[j];
    if (g == 0) {
        part_ml[((size_t) sp * (DS_T * nql) + qrw) * 2 + 0] = m;
        part_ml[((size_t) sp * (DS_T * nql) + qrw) * 2 + 1] = l;
    }
}

// ds_attn_comb3 with the row's stream's split count; rows past the streams get 0
__global__ void __launch_bounds__(128) mvd_comb(const float * part_o, const float * part_ml, float * o, const int * meta,
                                                int nql) {
    __shared__ float ws[128], red[2];
    const int qrow = blockIdx.x, e = threadIdx.x;
    const int R = meta[48], st = qrow / nql / R;
    if (st >= meta[49]) { o[(size_t) qrow * DS_HD + e] = 0.f; return; }
    const int nsp = meta[MVD_ST(st) + 4];
    const size_t stp = (size_t) DS_T * nql;
    const float ms = e < nsp ? part_ml[((size_t) e * stp + qrow) * 2] : -3e30f;
    const float ls = e < nsp ? part_ml[((size_t) e * stp + qrow) * 2 + 1] : 0.f;
    float M = ms;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor(M, off, 64));
    if ((e & 63) == 0) red[e >> 6] = M;
    __syncthreads();
    M = fmaxf(red[0], red[1]);
    const float w = ms > -1e30f ? __expf(ms - M) : 0.f;
    ws[e] = w;
    float L = w * ls;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) L += __shfl_xor(L, off, 64);
    __syncthreads();
    if ((e & 63) == 0) red[e >> 6] = L;
    __syncthreads();
    L = red[0] + red[1];
    float acc = 0.f;
    #pragma unroll 8
    for (int s = 0; s < nsp; s++) acc += ws[s] * part_o[((size_t) s * stp + qrow) * DS_HD + e];
    o[(size_t) qrow * DS_HD + e] = L > 0.f ? acc / L : 0.f;
}

// the bridge kernels with a stream's first row (r % R == 0) as its anchor row
__global__ void __launch_bounds__(256) mvd_code_b(float * proj, const unsigned char * cbv, const unsigned short * cbs,
                                                  const int * ids, const int * meta, int n) {
    const int r = blockIdx.x, R = meta[48];
    if (r % R == 0) {
        const int anchor = ids[r];
        for (int i = threadIdx.x; i < n; i += 256)
            proj[(size_t) r * n + i] = 32.f * (float) ((int8_t) cbv[(size_t) anchor * n + i]) *
                                       __half2float(__ushort_as_half(cbs[(size_t) anchor * (n / 32) + i / 32]));
        return;
    }
    float * pr = proj + (size_t) r * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss += pr[i] * pr[i];
    const float inv = 32.f / (sqrtf(ds_bsum(ss)) + DS_EPS);
    for (int i = threadIdx.x; i < n; i += 256) pr[i] *= inv;
}
__global__ void __launch_bounds__(256) mvd_gate_msg(const float * packed, const float * b, float * msg, int nrows,
                                                    const int * meta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = i / DS_R, e = i % DS_R;
    if (r >= nrows || r % meta[48] == 0) return;
    const float * pr = packed + (size_t) r * (3 * DS_R);
    const float * prev = packed + (size_t) (r - 1) * (3 * DS_R);
    const float g = 1.f / (1.f + __expf(-(pr[e] + prev[DS_R + e] + b[e])));
    msg[(size_t) r * DS_R + e] = g * prev[2 * DS_R + e];
}
__global__ void __launch_bounds__(256) mvd_out_add(float * raw, const float * delta, const float * rms, int nrows, int n,
                                                   const int * meta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((size_t) i >= (size_t) nrows * n) return;
    const int r = i / n;
    raw[i] = raw[i] + (r % meta[48] ? rms[r] : 0.f) * delta[i];
}
// each stream's anchor TSV row when the anchor is in this card's half: tsva [MVS_MAX][2R]
__global__ void __launch_bounds__(256) mvd_tsva_l(const float * TSV, const int * ids, int id0, const int * meta, float * tsva) {
    const int s = blockIdx.x, R = meta[48];
    if (s >= meta[49]) return;
    const int anchor = ids[s * R];
    if (anchor < id0 || anchor >= id0 + DS_V / QZ_NC) return;
    const size_t r = (size_t) (anchor - id0);
    for (int e = threadIdx.x; e < 2 * DS_R; e += 256) tsva[(size_t) s * 2 * DS_R + e] = TSV[r * 2 * DS_R + e];
}
struct mvd_src { const float * p[QZ_NC]; };
__global__ void __launch_bounds__(256) mvd_tsva_pick(mvd_src L, const int * ids, const int * meta, float * tsva) {
    const int s = blockIdx.x, R = meta[48];
    if (s >= meta[49]) return;
    const int anchor = ids[s * R];
    const float * sa = ds_sel(L.p, min(anchor / (DS_V / QZ_NC), QZ_NC - 1)) + (size_t) s * 2 * DS_R;
    for (int e = threadIdx.x; e < 2 * DS_R; e += 256) tsva[(size_t) s * 2 * DS_R + e] = sa[e];
}
// ds_chain_walk (greedy) per stream: block s walks its R - 1 rows from its anchor's TSV row
__global__ void __launch_bounds__(512) mvd_chain_walk(const float * bas, const int * cand, const float * rmsb,
                                                      const float * packed, const float * bg, const float * TG,
                                                      const float * TSV, const float * tsva, const int * meta, int * drafts) {
    __shared__ float m[DS_R];
    __shared__ float sc[DS_TOPK];
    __shared__ int jsel;
    const int st = blockIdx.x, R = meta[48];
    const int tid = threadIdx.x, g = tid >> 5, l = tid & 31;
    int jprev = 0;
    for (int i = 0; i < R - 1; i++) {
        const int k = st * R + i;
        const float * tsv = i == 0 ? tsva + (size_t) st * 2 * DS_R : TSV + ((size_t) (k - 1) * DS_TOPK + jprev) * 2 * DS_R;
        const float * q = packed + (size_t) (k + 1) * 3 * DS_R;
        for (int r = tid; r < DS_R; r += 512)
            m[r] = 1.f / (1.f + expf(-(q[r] + tsv[r] + bg[r]))) * tsv[DS_R + r];
        __syncthreads();
        const float * tg = TG + ((size_t) k * DS_TOPK + g) * DS_R;
        double a = 0.0;
        for (int r = l; r < DS_R; r += 32) a += (double) m[r] * tg[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down(a, off, 32);
        if (l == 0) sc[g] = __fadd_rn(bas[k * DS_TOPK + g], __fmul_rn(rmsb[k + 1], (float) a));
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float best = sc[0];
            for (int j = 1; j < DS_TOPK; j++) if (sc[j] > best) { best = sc[j]; bj = j; }
            jsel = bj;
            drafts[st * (R - 1) + i] = cand[k * DS_TOPK + bj];
        }
        __syncthreads();
        jprev = jsel;
        __syncthreads();
    }
}

// one stream's drafter context: its rings per card and the positions they hold
struct mvd_stream {
    float * rk[QZ_NC][DS_FL] = {}, * rv[QZ_NC][DS_FL] = {};
    std::vector<int> ring_pos;
    int window_base(int p0) const {
        const int lo = std::max(0, p0 + 1 - DS_W);
        int q = p0 - 1;
        while (q >= lo && ring_pos[q % DS_RING] == q) q--;
        return std::min(q + 1, std::max(lo, p0 - 1));
    }
};
struct mvd_bufs {
    int * meta_d[QZ_NC] = {};
    int * meta_h = nullptr;         // pinned staging: the per-round meta (P-fix: no pageable async)
    int * xe_h = nullptr;            // pinned staging: the xerr read
    float * tsva_l[QZ_NC] = {};      // [MVS_MAX][2R] this card's anchors' rows
    float * recv[QZ_NC - 1] = {};    // card 0: card j's tsva_l in slot j - 1
    float * tsva_s = nullptr;        // card 0: the picked rows
    int * drafts_d = nullptr;        // card 0: [MVS_MAX][R - 1]
    bool ok = false;
};
static mvd_bufs g_mvd;

inline void mvd_alloc() {
    if (g_mvd.ok) return;
    const size_t tb = (size_t) MVS_MAX * 2 * DS_R * 4;
    DS_CHECK(hipHostMalloc((void **) &g_mvd.meta_h, MVD_META * 4, hipHostMallocPortable));
    DS_CHECK(hipHostMalloc((void **) &g_mvd.xe_h, 4, hipHostMallocPortable));
    for (int c = 0; c < QZ_NC; c++) {
        CHECK(hipSetDevice(qz_dev_of(c)));
        CHECK(qz_dmalloc((void **) &g_mvd.meta_d[c], MVD_META * 4));
        CHECK(qz_dmalloc((void **) &g_mvd.tsva_l[c], tb));
        CHECK(hipMemset(g_mvd.tsva_l[c], 0, tb));
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    for (int j = 0; j < QZ_NC - 1; j++) CHECK(qz_dmalloc((void **) &g_mvd.recv[j], tb));
    CHECK(qz_dmalloc((void **) &g_mvd.tsva_s, tb));
    CHECK(qz_dmalloc((void **) &g_mvd.drafts_d, MVS_MAX * DS_T * 4));
    g_mvd.ok = true;
}

// the block pass on card c over the streams' rows (qz_ds_block_round2_card with the stream-aware kernels)
inline void mvd_card(int c, qz_ds_block & d, qz_ds_ctx & cx, qz_ds_block * D, mvd_stream * const * ST, int nS, int nt, int nspm) {
    const int H = DS_H, FF2 = DS_FF / QZ_NC, QWl = DS_NQ / QZ_NC * DS_HD, KVl = DS_NKV / QZ_NC * DS_HD, V2 = DS_V / QZ_NC;
    const size_t lh = H;
    hipStream_t s = d.st;
    const int * meta = g_mvd.meta_d[c];
    auto ship = [&](int site) {
        for (int k = 1; k < QZ_NC; k++) {
            const int p = (c + k) % QZ_NC;
            DS_CHECK(qz_xcopy(D[p].xin[site & 1][QZ_NC - 1 - k], p, qz_xdst(D[p].st), d.t1, c, s, (size_t) DS_T * H * 4));
        }
    };
    auto addn = [&](int site) {
        ds_parts P;
        for (int j = 0; j < QZ_NC; j++) {
            const int k = (j - c + QZ_NC) % QZ_NC;
            P.p[j] = k ? d.xin[site & 1][k - 1] : d.t1;
        }
        ds_xaddn<<<((size_t) DS_T * H + 255) / 256, 256, 0, s>>>(d.x, P, DS_T * H, d.xs, site,
                                                                d.xflag_mine, (const unsigned *) (d.ids_d + DS_ID_TOK), d.xerr);
    };
    ds_deq_rows<<<((size_t) DS_T * H + 255) / 256, 256, 0, s>>>(d.emb_v, d.emb_s, d.ids_d, d.x, DS_T, H);
    ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, d.anorm[0], d.t2, H, DS_EPS);
    ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
    for (int l = 0; l < DS_FL; l++) {
        mvd_ring RG = {};
        for (int j = 0; j < nS; j++) { RG.k[j] = ST[j]->rk[c][l]; RG.v[j] = ST[j]->rv[c][l]; }
        ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, {
            { (const char *) d.q_v[l], (const __half *) d.q_s[l], QWl, d.xa, 0 },
            { (const char *) cx.k_v[l] + (size_t) c * KVl * lh, (const __half *) cx.k_s[l] + (size_t) c * KVl * (H / 32), KVl, d.kb, 0 },
            { (const char *) cx.v_v[l] + (size_t) c * KVl * lh, (const __half *) cx.v_s[l] + (size_t) c * KVl * (H / 32), KVl, d.vb, 0 } });
        mvd_norm_rope<<<DS_T * DS_NQ / QZ_NC, 128, 0, s>>>(d.xa, d.qnw[l], cx.inv, DS_NQ / QZ_NC, DS_T, meta);
        mvd_norm_rope<<<DS_T * DS_NKV / QZ_NC, 128, 0, s>>>(d.kb, cx.knw[l], cx.inv, DS_NKV / QZ_NC, DS_T, meta);
        mvd_attn<<<dim3(nspm, DS_NKV / QZ_NC, nS), 256, 0, s>>>(d.xa, RG, d.kb, d.vb, meta, d.at_o, d.at_ml,
                                                              DS_NQ / QZ_NC, DS_NKV / QZ_NC);
        mvd_comb<<<DS_T * DS_NQ / QZ_NC, 128, 0, s>>>(d.at_o, d.at_ml, d.att, meta, DS_NQ / QZ_NC);
        ds_qrows<<<(DS_T * QWl / 32 + 7) / 8, 256, 0, s>>>(d.att, d.qq2, d.qs2, DS_T, QWl);
        ds_gemvR_launch(nt, s, d.qq2, d.qs2, QWl, QWl, {
            { (const char *) d.o_v[l], (const __half *) d.o_s[l], H, d.t1, 0 } });
        ship(2 * l);
        addn(2 * l);
        ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, d.pnorm[l], d.t2, H, DS_EPS);
        ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
        ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, {
            { (const char *) d.g_v[l], (const __half *) d.g_s[l], FF2, d.fg, 0 },
            { (const char *) d.u_v[l], (const __half *) d.u_s[l], FF2, d.fu, 0 } });
        ds_silu_mul<<<((size_t) DS_T * FF2 + 255) / 256, 256, 0, s>>>(d.fg, d.fu, DS_T * FF2);
        ds_qrows<<<(DS_T * FF2 / 32 + 7) / 8, 256, 0, s>>>(d.fg, d.q3, d.s3, DS_T, FF2);
        ds_gemvR_launch(nt, s, d.q3, d.s3, FF2, FF2, {
            { (const char *) d.d_v[l], (const __half *) d.d_s[l], H, d.t1, 0 } },
            2, (size_t) DS_T * H);
        ds_fold2<<<(DS_T * H + 255) / 256, 256, 0, s>>>(d.t1, DS_T * H);
        ship(2 * l + 1);
        addn(2 * l + 1);
        if (l + 1 == DS_FL)
            DS_CHECK(hipMemcpyAsync(d.stash_raw, d.x, (size_t) DS_T * DS_H * 4, hipMemcpyDeviceToDevice, s));
        ds_bz_b<<<DS_T, 256, 0, s>>>(d.x, d.z, d.rmsb, H);
        if (nt <= 8) ds_fgemvK4<8><<<1024 / 4, 256, 0, s>>>(d.z, d.Rl[l], d.proj, DS_C, H);
        else ds_fgemvK4<DS_T><<<1024 / 4, 256, 0, s>>>(d.z, d.Rl[l], d.proj, DS_C, H);
        mvd_code_b<<<DS_T, 256, 0, s>>>(d.proj, d.cb_v, d.cb_s, d.ids_d, meta, DS_C);
        if (nt <= 8) ds_fgemvK4<8><<<1536 / 4, 256, 0, s>>>(d.proj, d.P, d.packed, 3 * DS_R, DS_C);
        else ds_fgemvK4<DS_T><<<1536 / 4, 256, 0, s>>>(d.proj, d.P, d.packed, 3 * DS_R, DS_C);
        DS_CHECK(hipMemsetAsync(d.msg, 0, (size_t) DS_T * DS_R * 4, s));
        mvd_gate_msg<<<(DS_T * DS_R + 255) / 256, 256, 0, s>>>(d.packed, d.b_gate, d.msg, DS_T, meta);
        if (nt <= 8) ds_fgemvK4<8><<<5120 / 4, 256, 0, s>>>(d.msg, d.Wl[l], d.delta, H, DS_R);
        else ds_fgemvK4<DS_T><<<5120 / 4, 256, 0, s>>>(d.msg, d.Wl[l], d.delta, H, DS_R);
        mvd_out_add<<<((size_t) DS_T * H + 255) / 256, 256, 0, s>>>(d.x, d.delta, d.rmsb, DS_T, H, meta);
        const float * nx = l + 1 < DS_FL ? d.anorm[l + 1] : d.onorm;
        ds_rms_b<<<DS_T, 256, 0, s>>>(d.x, nx, d.t2, H, DS_EPS);
        ds_qrows<<<(DS_T * H / 32 + 7) / 8, 256, 0, s>>>(d.t2, d.q1, d.s1, DS_T, H);
    }
    const int nch = (V2 + DS_TK_CH - 1) / DS_TK_CH;
    ds_gemvR_launch(nt, s, d.q1, d.s1, H, H, { { (const char *) d.hh_v, (const __half *) d.hh_s, V2, d.logits, 0 } });
    ds_top16_a<<<dim3(nch, DS_T - 1), 256, 0, s>>>(d.logits + V2, d.tk_v, d.tk_i, V2, nch, c * V2);
    ds_top16_b<(((DS_V / QZ_NC + DS_TK_CH - 1) / DS_TK_CH) * DS_TOPK + 255) / 256><<<DS_T - 1, 256, 0, s>>>(
        d.tk_v, d.tk_i, d.tki, nch, d.tkv);
    ds_chain_bas_l<<<((DS_T - 1) * DS_TOPK + 3) / 4, 256, 0, s>>>(d.stash_raw, d.onorm, d.tki, c * V2,
                                                                  d.hh_v, d.hh_s, d.bas_l);
    ds_rows_l<<<(DS_T - 1) * DS_TOPK, 256, 0, s>>>(d.TG, d.TSV, d.tki, c * V2, d.ids_d, d.tg_l, d.tsv_l, d.tsva_l);
    mvd_tsva_l<<<MVS_MAX, 256, 0, s>>>(d.TSV, d.ids_d, c * V2, meta, g_mvd.tsva_l[c]);
    if (c) {
        const size_t nr = (size_t) (DS_T - 1) * DS_TOPK;
        hipStream_t dst = qz_xdst(D[0].st);
        DS_CHECK(qz_xcopy(D[0].ptkv[c - 1], 0, dst, d.tkv, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].ptki[c - 1], 0, dst, d.tki, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].pbas[c - 1], 0, dst, d.bas_l, c, s, nr * 4));
        DS_CHECK(qz_xcopy(D[0].ptg[c - 1], 0, dst, d.tg_l, c, s, nr * DS_R * 4));
        DS_CHECK(qz_xcopy(D[0].ptsv[c - 1], 0, dst, d.tsv_l, c, s, nr * 2 * DS_R * 4));
        DS_CHECK(qz_xcopy(g_mvd.recv[c - 1], 0, dst, g_mvd.tsva_l[c], c, s, (size_t) nS * 2 * DS_R * 4));
        hipLaunchKernelGGL(ds_xflag, dim3(1), dim3(64), 0, s, d.xs, DS_XSITES - 1, (const unsigned *) (d.ids_d + DS_ID_TOK));
    } else {
        ds_top16_m<<<DS_T - 1, 256, 0, s>>>(ds_lists_of(d), d.cand, d.xflag_mine,
                                           (const unsigned *) (d.ids_d + DS_ID_TOK), d.xerr);
    }
}

// one batched draft: streams j < nS with anchors anc[j] at positions p0[j]; drafts out [nS][R - 1]. False: a peer's
// exchange flag never came.
inline bool mvd_draft(qz_dsrun & ds, mvd_stream * const * ST, int nS, int R, const int * anc, const int * p0, int * drafts) {
    mvd_alloc();
    int meta[MVD_META] = {};
    int nspm = 1;
    for (int j = 0; j < nS; j++) {
        const int wb = ST[j]->window_base(p0[j]);
        const int keys = p0[j] - wb + R;
        const int aps = ds_a3_ps(keys, DS_NKV / QZ_NC);
        const int nsp = (keys + aps - 1) / aps;
        int * m = meta + MVD_ST(j);
        m[0] = p0[j]; m[1] = keys; m[2] = wb; m[3] = aps; m[4] = nsp;
        nspm = std::max(nspm, nsp);
        if (nsp > MVD_NSP) return false;
        for (int t = 0; t < R; t++) meta[j * R + t] = p0[j] + t;
    }
    for (int r = nS * R; r < DS_T; r++) meta[r] = p0[0];
    meta[48] = R; meta[49] = nS;
    memcpy(g_mvd.meta_h, meta, sizeof(meta));   // P-fix: the async source is pinned
    const unsigned tok = ++ds.ds_tok;
    const int nt = nS * R <= 8 ? 8 : DS_T;
    for (int c = 0; c < QZ_NC; c++) {
        qz_ds_block & d = ds.blk[c];
        for (int r = 0; r < DS_T; r++) d.ids_h[r] = r < nS * R && r % R == 0 ? anc[r / R] : 248070;
        d.ids_h[DS_ID_TOK] = (int) tok;
        DS_CHECK(hipSetDevice(d.dev));
        DS_CHECK(hipMemcpyAsync(d.ids_d, d.ids_h, DS_ID_N * 4, hipMemcpyHostToDevice, d.st));
        DS_CHECK(hipMemcpyAsync(g_mvd.meta_d[c], g_mvd.meta_h, sizeof(meta), hipMemcpyHostToDevice, d.st));
    }
    // one captured graph per card and stream count (the slots' rings are fixed; every per-round scalar rides
    // ids / meta), the attention grid at MVD_NSP splits (a stream's past its own nsp exit)
    static struct { hipGraphExec_t ex[QZ_NC] = {}; bool tried = false, ok = false; } G[MVS_MAX + 1];
    auto & g = G[nS];
    if (!g.tried && !qz_env_on("QZ_MVD_NOGRAPH")) {
        g.tried = true;
        g.ok = true;
        for (int c = 0; c < QZ_NC && g.ok; c++) {
            qz_ds_block & d = ds.blk[c];
            DS_CHECK(hipSetDevice(d.dev));
            hipGraph_t gr = nullptr;
            g.ok = hipStreamBeginCapture(d.st, hipStreamCaptureModeThreadLocal) == hipSuccess;
            if (!g.ok) break;
            mvd_card(c, d, ds.cx[c], ds.blk, ST, nS, nt, MVD_NSP);
            g.ok = hipStreamEndCapture(d.st, &gr) == hipSuccess && gr && hipGraphInstantiateWithFlags(&g.ex[c], gr, 0) == hipSuccess;
            if (gr) (void) hipGraphDestroy(gr);
        }
        fprintf(stderr, "mvs: batched draft (%d streams) %s\n", nS, g.ok ? "captured" : "not captured: direct launches");
    }
    for (int c = 0; c < QZ_NC; c++) {
        DS_CHECK(hipSetDevice(ds.blk[c].dev));
        if (g.ok) DS_CHECK(hipGraphLaunch(g.ex[c], ds.blk[c].st));
        else mvd_card(c, ds.blk[c], ds.cx[c], ds.blk, ST, nS, nt, nspm);
    }
    DS_CHECK(hipSetDevice(qz_dev_of(0)));
    qz_ds_block & b = ds.blk[0];
    ds_cand_sort<<<1, 64, 0, b.st>>>(b.cand);
    ds_bas_pick<<<((DS_T - 1) * DS_TOPK + 127) / 128, 128, 0, b.st>>>(b.cand, ds_lists_of(b), ds.bas_d);
    ds_rows_pick<<<(DS_T - 1) * DS_TOPK, 256, 0, b.st>>>(b.cand, 0, ds_lists_of(b), b.tg_s, b.tsv_s, b.tsva_s);
    mvd_src L;
    L.p[0] = g_mvd.tsva_l[0];
    for (int j = 1; j < QZ_NC; j++) L.p[j] = g_mvd.recv[j - 1];
    mvd_tsva_pick<<<MVS_MAX, 256, 0, b.st>>>(L, b.ids_d, g_mvd.meta_d[0], g_mvd.tsva_s);
    mvd_chain_walk<<<nS, 512, 0, b.st>>>(ds.bas_d, b.cand, b.rmsb, b.packed, b.b_gate, b.tg_s, b.tsv_s, g_mvd.tsva_s,
                                         g_mvd.meta_d[0], g_mvd.drafts_d);
    DS_CHECK(hipMemcpyAsync(drafts, g_mvd.drafts_d, (size_t) nS * (R - 1) * 4, hipMemcpyDeviceToHost, b.st));
    for (int c = QZ_NC - 1; c >= 0; c--) { DS_CHECK(hipSetDevice(ds.blk[c].dev)); DS_CHECK(hipStreamSynchronize(ds.blk[c].st)); }
    DS_CHECK(hipMemcpy(g_mvd.xe_h, b.xerr, 4, hipMemcpyDeviceToHost));
    const int xe = *g_mvd.xe_h;
    return xe == 0;
}

// stream j's committed rows p .. p + n - 1 into its rings: the verify's feature rows from row f0 (cards' captures)
inline void mvd_fill(qz_dsrun & ds, mvd_stream & S, float * const * feat, int f0, int p, int n) {
    for (int c = 0; c < QZ_NC; c++) {
        DS_CHECK(hipSetDevice(qz_dev_of(c)));
        qz_ds_ctx & x = ds.cx[c];
        float * sk[DS_FL], * sv[DS_FL];
        for (int l = 0; l < DS_FL; l++) { sk[l] = x.ring_k[l]; sv[l] = x.ring_v[l]; x.ring_k[l] = S.rk[c][l]; x.ring_v[l] = S.rv[c][l]; }
        qz_ds_ctx_rows(x, feat[c] + (size_t) f0 * 5 * QZ_D, p, n);
        for (int l = 0; l < DS_FL; l++) { x.ring_k[l] = sk[l]; x.ring_v[l] = sv[l]; }
    }
    for (int i = 0; i < n; i++) S.ring_pos[(p + i) % DS_RING] = p + i;
}
