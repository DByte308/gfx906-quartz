// mvs (phase 3 prototype): the verify round over MVS_S streams x MVS_R rows, MV_T = MVS_S * MVS_R.
// Included after dspine_verify.h in its namespace (mv8: 2 streams, mv12: 3). Rows s * R .. s * R + R - 1
// are stream s. Row-agnostic phases (norms, weight GEMVs, exchange, FFN, head) are the verify's own; the
// per-stream ones take the stream's state:
// - GDN: the qkv / beta / alpha GEMV writes combined rows; mvs_qkv_conv copies stream s's rows into its
//   own ring (the MTP cycle's 4-row geometry) and runs mv_qkv_conv's conv on its conv state, then
//   mvs_phase_dn runs qz_dn_rows on its dn state, replaying its n_rep rows from its other ring parity.
// - attention: mvs_phase_rope writes K / V at the stream's positions through its page table, and
//   mvs_fl9_k (mvs_fl9.h) makes one K/V pass per stream.
// - mvs_verify: a greedy accept per stream, ctl_s[4 s ..] = { accepted rows, next token, next pos }.

constexpr int MVS_R = 4, MVS_S = MV_T / MVS_R;
static_assert(MVS_S * MVS_R == MV_T && MVS_S <= MVS_MAX, "mvs: MV_T = streams x 4 rows");
using mvs_geo = qz_geo<MVS_R>;                    // a stream's ring

struct mvs_gdn {                                   // one recurrent layer, per stream
    float * dn[MVS_MAX];
    float * cs[MVS_MAX];
    float * ring[MVS_MAX];                         // [2 parities][mvs_geo::RING_PAR]
    int n_rep[MVS_MAX], par[MVS_MAX];
};

__global__ void __launch_bounds__(256) mvs_qkv_conv(const float * cq, const float * cb, const float * ca,
                                                    const float * conv1d, mvs_gdn G) {
    QZ_XWK(1);
    using Gs = mvs_geo;
    const int s = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    float * rcur = G.ring[s] + (size_t) G.par[s] * Gs::RING_PAR;
    const float * rprev = G.ring[s] + (size_t) (G.par[s] ^ 1) * Gs::RING_PAR;
    if (c < Gs::HV) {
        #pragma unroll
        for (int t = 0; t < MVS_R; t++) {
            rcur[Gs::RING_BETA + t * Gs::HV + c] = cb[(size_t) (s * MVS_R + t) * Gs::HV + c];
            rcur[Gs::RING_ALPH + t * Gs::HV + c] = ca[(size_t) (s * MVS_R + t) * Gs::HV + c];
        }
    }
    if (c >= Gs::CCH) return;
    // mv_qkv_conv, the stream's rows
    const int N = Gs::CCH, n_rep = G.n_rep[s];
    float * conv_state = G.cs[s];
    const float * w = conv1d + c * 4;
    float c0_ = conv_state[c], c1_ = conv_state[N + c], c2_ = conv_state[2 * N + c];
    for (int t = 0; t < n_rep; t++) {
        c0_ = c1_; c1_ = c2_; c2_ = rprev[Gs::RING_QKV + (size_t) t * N + c];
    }
    if (n_rep > 0) {
        conv_state[c] = c0_;
        conv_state[N + c] = c1_;
        conv_state[2 * N + c] = c2_;
    }
    #pragma unroll
    for (int t = 0; t < MVS_R; t++) {
        const float cur = cq[(size_t) (s * MVS_R + t) * N + c];
        rcur[Gs::RING_QKV + (size_t) t * N + c] = cur;
        const float o = c0_ * w[0] + c1_ * w[1] + c2_ * w[2] + cur * w[3];
        rcur[Gs::RING_CONV + (size_t) t * N + c] = o / (1.f + expf(-o));
        c0_ = c1_; c1_ = c2_; c2_ = cur;
    }
}

__global__ void __launch_bounds__(512, MVS_S >= 3 ? 4 : 2) mvs_phase_dn(qz_trunk_args A, int il, mvs_gdn G) {
    QZ_XWK(2);
    using Gm = qz_geo<MV_T>;
    using Gs = mvs_geo;
    extern __shared__ char lds_raw[];
    const qz_trunk_w * W = &A.w[il];
    if (blockIdx.x >= Gs::HV) return;
    const int s = blockIdx.y, h = blockIdx.x;
    const int j = threadIdx.x & (QZ_S - 1), r = threadIdx.x >> 7;
    const float * rcur = G.ring[s] + (size_t) G.par[s] * Gs::RING_PAR;
    const float * rprev = G.ring[s] + (size_t) (G.par[s] ^ 1) * Gs::RING_PAR;
    constexpr bool USE_BUF = MVS_S >= 3;
    float * st_p = USE_BUF ? (G.dn[s] + ((size_t) h << 14)) : (G.dn[s] + ((size_t) h << 14) + (size_t) r * 32 * QZ_S + j);
    qz_dn_rows<MVS_R, MVS_R, MVS_R, USE_BUF>(st_p, G.n_rep[s],
                                             rprev, rcur, A.y_gate + (size_t) s * MVS_R * Gm::G, W->dt_bias, W->ssm_a, W->ssm_norm_w,
                                             A.pl_vals + (size_t) s * MVS_R * Gm::G, A.pl_scal + (size_t) s * MVS_R * (Gm::G / 32),
                                             h, A.eps, (qz_dn_rows_lds<MVS_R, MVS_R> *) lds_raw, threadIdx.x);
}

// mv_phase_rope with per-stream positions and page tables
__global__ void __launch_bounds__(512) mvs_phase_rope(qz_trunk_args A, int il, mvs_rows M) {
    QZ_XWK(3);
    using Gm = qz_geo<MV_T>;
    extern __shared__ char lds_raw[];
    const qz_trunk_w * W = &A.w[il];
    float * red = (float *) lds_raw;
    __half * aq = (__half *)(red + 16);
    const int tid = threadIdx.x;
    for (int it = blockIdx.x; it < MV_T * Gm::HQ; it += gridDim.x) {
        const int t = it / Gm::HQ, h = it % Gm::HQ;
        const int p = M.pos[t / MVS_R] + t % MVS_R;
        qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, W->q_norm_w,
                          p + A.rope_shift, A.eps, aq, red, tid);
        if (tid < QZ_HD)
            A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
        __syncthreads();
    }
    for (int it = blockIdx.x; it < MV_T * Gm::HKV; it += gridDim.x) {
        const int t = it / Gm::HKV, kh = it % Gm::HKV;
        const int s = t / MVS_R, p = M.pos[s] + t % MVS_R;
        const size_t row = qz_kv_row_at((size_t) M.ptab[s][p >> 6], p, Gm::HKV, kh);
        qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, W->k_norm_w,
                          p + A.rope_shift, A.eps, aq, red, tid);
        if (tid < QZ_HD) W->kv_k[row + tid] = aq[tid];
        if (tid < QZ_HD) W->kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
        __syncthreads();
    }
}

// mv_verify's merge, then a greedy accept per stream
__global__ void __launch_bounds__(64) mvs_verify(qz_trunk_args A, const int * toks_d, unsigned int htok, mvs_rows M,
                                                 int * ctl_s) {
    QZ_XWK(13);
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
#if QZ_NC == 2
    for (int b = 64; b < 64 + MV_T; b++) qz_xwait_b(A, htok, b);
    for (int t = 0; t < MV_T; t++) {
        float bv = __builtin_nontemporal_load(A.y_part + 2 * t);
        int bi = __float_as_int(__builtin_nontemporal_load(A.y_part + 2 * t + 1));
        #pragma unroll
        for (int k = 0; k < QZ_NC - 1; k++) {
            const float * mh = A.xhm_mine + (size_t) k * 4 * MV_T + (size_t) (htok & 1) * MV_T * 2;
            qz_xfold(bv, bi, __builtin_nontemporal_load(mh + 2 * t), __float_as_int(__builtin_nontemporal_load(mh + 2 * t + 1)));
        }
        A.out_tok[t] = bi;
    }
#else
    qz_xhm2(A, htok, (size_t) (htok & 1) * MV_T * 2, 4 * MV_T, MV_T, A.y_part, 64, XS_HM_VER, 2);
    for (int t = 0; t < MV_T; t++) A.out_tok[t] = __float_as_int(A.y_part[2 * t + 1]);
#endif
    for (int s = 0; s < MVS_S; s++) {
        const int b = s * MVS_R;
        int m = 0;
        while (m < MVS_R - 1 && A.out_tok[b + m] == toks_d[b + m + 1]) m++;
        ctl_s[4 * s] = m + 1;
        ctl_s[4 * s + 1] = A.out_tok[b + m];
        ctl_s[4 * s + 2] = M.pos[s] + m + 1;
    }
}

// one card's per-stream state for a round; gdn[il] is filled for recurrent layers
struct mvs_card {
    mvs_rows M = {};                 // device page tables of this card
    std::vector<mvs_gdn> gdn;        // [n_layer]
    float * cq = nullptr, * cb = nullptr, * ca = nullptr;   // combined qkv / beta / alpha rows
    int * ctl_s = nullptr;           // [4 * MVS_MAX]
};

inline void mvs_alloc(mvs_card & k, int n_layer) {
    using Gm = qz_geo<MV_T>;
    CHECK(qz_dmalloc((void **) &k.cq, (size_t) MV_T * Gm::CCH * 4));
    CHECK(qz_dmalloc((void **) &k.cb, (size_t) MV_T * Gm::HV * 4));
    CHECK(qz_dmalloc((void **) &k.ca, (size_t) MV_T * Gm::HV * 4));
    CHECK(qz_dmalloc((void **) &k.ctl_s, 4 * MVS_MAX * 4));
    k.gdn.assign(n_layer, mvs_gdn{});
    CHECK(hipFuncSetAttribute((const void *) mvs_fl9_k<qz_geo<MV_T>::HQ, qz_geo<MV_T>::HKV>,
                              hipFuncAttributeMaxDynamicSharedMemorySize, FL9_LDS));
}

// One round. toks_h: MV_T row tokens (stream s: its anchor, then 3 drafts). k[i].M.pos and the
// gdn n_rep / par fields are set by the caller.
inline void mvs_round(mv_ctx * c, mvs_card * k, const int32_t * toks_h, unsigned int & xtok) {
    using Gm = qz_geo<MV_T>;
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        CHECK(hipMemcpyAsync(m.toks_d, toks_h, (size_t) MV_T * 4, hipMemcpyHostToDevice, m.st));
    }
    const int lds_a = QZ_D * 4 + 12 * 4 + 64;
    const int lds_dn = (int) sizeof(qz_dn_rows_lds<MVS_R, MVS_R>);
    const int lds_am = 512 * 4 * 2;
    unsigned int htok = ++xtok;
    for (int il = 0; il < (int) c[0].wh.size(); il++) {
        const bool recr = c[0].wh[il].recr != 0;
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            if (il == 0 || !mv_fuse())
            mv_phase_a<<<dim3(10, MV_T), dim3(512), lds_a, m.st>>>(m.Ah, m.toks_d, il);
        }
        if (mv_cap_rows) {   // the drafter's feature rows, as mv_round ([MV_T][5][QZ_D], stream s from row s * R)
            int fq = -1;
            for (int q2 = 0; q2 < 5; q2++) if (mv_ldnk[q2] == il - 1) fq = q2;
            if (fq >= 0) {
                const int parn = ((il + 1) & 1);
                for (int j = 0; j < QZ_NC; j++) {
                    float * dst = j ? mv_cap_rows_c[j] : mv_cap_rows;
                    if (!dst) continue;
                    CHECK(hipSetDevice(qz_dev_of(j)));
                    CHECK(hipMemcpy2DAsync(dst + (size_t) fq * QZ_D, (size_t) 5 * QZ_D * 4,
                                           c[j].Ah.x_rows + (size_t) parn * MV_T * QZ_D, (size_t) QZ_D * 4,
                                           (size_t) QZ_D * 4, MV_T, hipMemcpyDeviceToDevice, c[j].st));
                }
            }
        }
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            const qz_trunk_w & W = m.wh[il];
            const qz_trunk_args & A = m.Ah;
            if (recr) {
                mv_gemv8P_launch(m.st, A.nq_vals, A.nq_scal, QZ_D,
                                 { { W.qkv_vals, W.qkv_scal, Gm::CCH, k[i].cq, 0 },
                                   { W.gat_vals, W.gat_scal, Gm::G, A.y_gate, 0 },
                                   { W.bet_vals, W.bet_scal, Gm::HV, k[i].cb, 0 },
                                   { W.alp_vals, W.alp_scal, Gm::HV, k[i].ca, 0 } });
                mvs_qkv_conv<<<dim3((Gm::CCH + 255) / 256, MVS_S), dim3(256), 0, m.st>>>(k[i].cq, k[i].cb, k[i].ca,
                                                                                          W.conv1d, k[i].gdn[il]);
                mvs_phase_dn<<<dim3(Gm::HV, MVS_S), dim3(512), lds_dn, m.st>>>(m.Ah, il, k[i].gdn[il]);
            } else {
                mv_b_attn_g8(m, il);
                mvs_phase_rope<<<dim3(60), dim3(512), 640, m.st>>>(m.Ah, il, k[i].M);
                mvs_fl9_k<Gm::HQ, Gm::HKV><<<dim3(Gm::HKV * FL9_NS, MVS_S), dim3(512), FL9_LDS, m.st>>>(
                    W.kv_k, W.kv_v, A.q_f16, A.pm, A.pl, A.pacc, k[i].M, FL9_NS);
                mv_fl9_reduce(m.Ah, m.st);
            }
            MV_LCHK();
        }
        ++xtok;
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            mv_xrow_g8(m, il, 0, xtok);
        }
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            if (!mv_fuse())
            mv_phase_g<<<dim3(10, MV_T), dim3(512), lds_a, m.st>>>(m.Ah, il);
            const qz_trunk_w & Wl = m.wh[il];
            const int N = qz_geo<>::FF;
            mv_gemv8P_launch(m.st, m.Ah.nq_vals, m.Ah.nq_scal, QZ_D,
                             { { Wl.fg_vals, Wl.fg_scal, N, m.g8a, 0 }, { Wl.fu_vals, Wl.fu_scal, N, m.g8b, 0 } });
            mv_ffn_act<<<dim3((MV_T * (N / 32) + 3) / 4), dim3(256), 0, m.st>>>(m.Ah, il, m.g8a, m.g8b, N);
            MV_LCHK();
        }
        ++xtok;
        for (int i = 0; i < QZ_NC; i++) {
            mv_ctx & m = c[i];
            CHECK(hipSetDevice(m.dev));
            mv_xrow_g8(m, il, 1, xtok);
        }
    }
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        mv_head_norm<<<dim3(MV_T), dim3(512), lds_a, m.st>>>(m.Ah);
        mv_gemv8_launch(m.st, m.Ah.nq_vals, m.Ah.nq_scal, QZ_D, m.Ah.hd_vals, m.Ah.hd_scal, m.Ah.hrows, m.Ah.y_head);
    }
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        mv_argmax<<<dim3(MV_T), dim3(512), lds_am, m.st>>>(m.Ah, htok);
    }
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        CHECK(hipSetDevice(m.dev));
        mvs_verify<<<dim3(1), dim3(64), 0, m.st>>>(m.Ah, m.toks_d, htok, k[i].M, k[i].ctl_s);
        MV_LCHK();
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}
