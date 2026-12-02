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

// Wave-independent zero-barrier DeltaNet LDS: q/k padded to 36 floats (9 float4) per band
// so r = lane >> 4 (0..3) hits disjoint LDS banks (0, 4, 8, 12) on ds_read_b128.
template <int T, int CAP> struct mvs_dn_lds {
    float q[T][4][36];
    float k[CAP + T][4][36];
    float v[CAP + T][QZ_S];
    float qr[CAP + T][4];
    float inv[CAP + T][2];
    float beta[CAP + T], dec[CAP + T];
    float op[T][QZ_S];
    float orr[T][2];
};

static __device__ __forceinline__ float mvs_wave4_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __shfl_xor(v, 32, 64);
    return v;
}

// Zero-barrier intra-wave 4-band DeltaNet recurrence (r = lane >> 4, j = wave*16 + (lane & 15)):
// - 16 consecutive columns per band -> 64B coalesced nontemporal (aux=3) dn_state loads/stores.
// - 4-band sum via ds_swizzle(xor16) + shfl_xor(32) in registers: 0 __syncthreads() across
//   the entire replay + new-row recurrence.
// - Split Loop 1 (replay, no q/p2) -> async nontemporal state commit -> Loop 2 (T new rows).
template <int T, int CAP, int TR> __device__ __forceinline__ void mvs_dn_rows_wave(
        float * st, int n_rep, const float * rp, const float * rc, const float * y_gate,
        const float * dt_bias, const float * ssm_a, const float * ssm_norm_w,
        unsigned char * pl_vals, float * pl_scal, int h, float eps,
        mvs_dn_lds<T, CAP> * L, int tid) {
    using Gm = qz_geo<TR>;
    const int kh = h % Gm::HK;
    const int nr = n_rep + T;
    const int wave = tid >> 6, lane = tid & 63;
    const float epsn = eps * (1.f / 128.f);

    // Prep: q L2 only for T new rows; k L2 for all nr rows.
    for (int u = wave; u < 2 * (nr + T); u += 8) {
        float x;
        if (u < 2 * T) {
            const int t = u >> 1, half = u & 1, e = half * 64 + lane;
            const float * src = rc + Gm::RING_CONV + (size_t) t * Gm::CCH;
            x = src[kh * QZ_S + e];
            L->q[t][e >> 5][e & 31] = x;
            float sq;
            {
                #pragma clang fp contract(off)
                sq = x * x;
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) sq += __shfl_down(sq, off, 64);
            if (lane == 0) L->qr[t][half] = sq;
        } else {
            const int u2 = u - 2 * T, b = u2 >> 1, half = u2 & 1, e = half * 64 + lane;
            const float * src = b < n_rep ? rp + Gm::RING_CONV + (size_t) b * Gm::CCH
                                          : rc + Gm::RING_CONV + (size_t)(b - n_rep) * Gm::CCH;
            x = src[QZ_S * Gm::HK + kh * QZ_S + e];
            L->k[b][e >> 5][e & 31] = x;
            float sq;
            {
                #pragma clang fp contract(off)
                sq = x * x;
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) sq += __shfl_down(sq, off, 64);
            if (lane == 0) L->qr[b][2 + half] = sq;
        }
    }
    for (int i = tid; i < nr * QZ_S; i += 512) {
        const int b = i >> 7, j = i & (QZ_S - 1);
        const float * src = b < n_rep ? rp + Gm::RING_CONV + (size_t) b * Gm::CCH
                                      : rc + Gm::RING_CONV + (size_t)(b - n_rep) * Gm::CCH;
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
        const float sp = a0 > 20.f ? a0 : logf(1.f + expf(a0));
        L->dec[b] = expf(sp * ssm_a[h]);
    }
    __syncthreads();
    if (tid < nr) {
        const int b = tid;
        const float l2i = 1.f / sqrtf(128.f);
        if (b < T) L->inv[b][0] = 1.f / sqrtf((L->qr[b][0] + L->qr[b][1]) * (1.f / 128.f) + epsn) * l2i * l2i;
        L->inv[b][1] = 1.f / sqrtf((L->qr[b][2] + L->qr[b][3]) * (1.f / 128.f) + epsn) * l2i;
    }
    __syncthreads();
    for (int i = tid; i < nr * QZ_S; i += 512) {
        const int b = i >> 7, j = i & (QZ_S - 1);
        L->k[b][j >> 5][j & 31] *= L->inv[b][1];
    }
    for (int i = tid; i < T * QZ_S; i += 512) {
        const int t = i >> 7, j = i & (QZ_S - 1);
        L->q[t][j >> 5][j & 31] *= L->inv[t][0];
    }
    __syncthreads();

    // Intra-wave 4-band recurrence: zero __syncthreads() across all nr rows.
    const int r = lane >> 4;
    const int j = wave * 16 + (lane & 15);
    __amdgpu_buffer_rsrc_t rst = __builtin_amdgcn_make_buffer_rsrc((void *) st, (short) 0, 16384 * 4, 0x00027000);
    const unsigned st_voff = (unsigned) (r * 32 * QZ_S + j) * 4u;
    float s[32];
    #pragma unroll
    for (int i = 0; i < 32; i++)
        s[i] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rst, st_voff, i * QZ_S * 4, 3));

    // Loop 1: replay rows (no q reads, no p2 FMAs).
    #pragma unroll 1
    for (int b = 0; b < n_rep; b++) {
        const float dec = L->dec[b], beta_h = L->beta[b];
        const float4 * kv4 = (const float4 *) L->k[b][r];
        float p = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float4 kv = kv4[i];
            s[i * 4 + 0] *= dec; p += s[i * 4 + 0] * kv.x;
            s[i * 4 + 1] *= dec; p += s[i * 4 + 1] * kv.y;
            s[i * 4 + 2] *= dec; p += s[i * 4 + 2] * kv.z;
            s[i * 4 + 3] *= dec; p += s[i * 4 + 3] * kv.w;
        }
        p = mvs_wave4_sum(p);
        const float dj = (L->v[b][j] - p) * beta_h;
        asm volatile("" ::: "memory");  // do not keep kv4[0..7] live across reduction
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float4 kv = kv4[i];
            s[i * 4 + 0] += kv.x * dj;
            s[i * 4 + 1] += kv.y * dj;
            s[i * 4 + 2] += kv.z * dj;
            s[i * 4 + 3] += kv.w * dj;
        }
    }
    if (n_rep > 0) {
        #pragma unroll
        for (int i = 0; i < 32; i++)
            __builtin_amdgcn_raw_buffer_store_b32(__builtin_bit_cast(int, s[i]), rst, st_voff, i * QZ_S * 4, 3);
    }

    // Loop 2: T new rows (overlaps async state commit stores above).
    #pragma unroll 1
    for (int t = 0; t < T; t++) {
        const int b = n_rep + t;
        const float dec = L->dec[b], beta_h = L->beta[b];
        const float4 * kv4 = (const float4 *) L->k[b][r];
        const float4 * qv4 = (const float4 *) L->q[t][r];
        float p = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float4 kv = kv4[i];
            s[i * 4 + 0] *= dec; p += s[i * 4 + 0] * kv.x;
            s[i * 4 + 1] *= dec; p += s[i * 4 + 1] * kv.y;
            s[i * 4 + 2] *= dec; p += s[i * 4 + 2] * kv.z;
            s[i * 4 + 3] *= dec; p += s[i * 4 + 3] * kv.w;
        }
        p = mvs_wave4_sum(p);
        const float dj = (L->v[b][j] - p) * beta_h;
        asm volatile("" ::: "memory");  // do not keep kv4[0..7] live across reduction
        float p2 = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float4 kv = kv4[i];
            const float4 qv = qv4[i];
            s[i * 4 + 0] += kv.x * dj; p2 += s[i * 4 + 0] * qv.x;
            s[i * 4 + 1] += kv.y * dj; p2 += s[i * 4 + 1] * qv.y;
            s[i * 4 + 2] += kv.z * dj; p2 += s[i * 4 + 2] * qv.z;
            s[i * 4 + 3] += kv.w * dj; p2 += s[i * 4 + 3] * qv.w;
        }
        p2 = mvs_wave4_sum(p2);
        if (r == 0) L->op[t][j] = p2;
    }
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
        const int u = e >> 5, l = e & 31;
        const float ax = qz_amax32(fabsf(o));
        const float dq = ax / 127.f;
        const float id = qz_q8_inv(dq);
        const float d16 = qz_q8_scale(dq);
        int q = qz_q8_code(o, id);
        pl_vals[(size_t) t * Gm::G + (h * 4 + u) * 32 + l] = (unsigned char) q;
        if (l == 0) pl_scal[(size_t) t * (Gm::G / 32) + h * 4 + u] = d16;
    }
}

__global__ void __launch_bounds__(512, 4) mvs_phase_dn(qz_trunk_args A, int il, mvs_gdn G) {
    QZ_XWK(2);
    using Gm = qz_geo<MV_T>;
    using Gs = mvs_geo;
    extern __shared__ char lds_raw[];
    const qz_trunk_w * W = &A.w[il];
    if (blockIdx.x >= Gs::HV) return;
    const int s = blockIdx.y, h = blockIdx.x;
    const float * rcur = G.ring[s] + (size_t) G.par[s] * Gs::RING_PAR;
    const float * rprev = G.ring[s] + (size_t) (G.par[s] ^ 1) * Gs::RING_PAR;
    mvs_dn_rows_wave<MVS_R, MVS_R, MVS_R>(G.dn[s] + ((size_t) h << 14), G.n_rep[s],
                                          rprev, rcur, A.y_gate + (size_t) s * MVS_R * Gm::G, W->dt_bias, W->ssm_a, W->ssm_norm_w,
                                          A.pl_vals + (size_t) s * MVS_R * Gm::G, A.pl_scal + (size_t) s * MVS_R * (Gm::G / 32),
                                          h, A.eps, (mvs_dn_lds<MVS_R, MVS_R> *) lds_raw, threadIdx.x);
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
    const int lds_dn = (int) sizeof(mvs_dn_lds<MVS_R, MVS_R>);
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
            mv_ffn_act<<<dim3((MV_T * (N / 32) + 7) / 8), dim3(256), 0, m.st>>>(m.Ah, il, m.g8a, m.g8b, N);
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

// ---- Batched MTP catch-up (MVS_S streams x up to 4 rows in one 250 MB pass) ----
// Reads the MTP transformer weights ONCE across all MVS_S streams instead of serially per stream,
// writing each stream's row (na[s]-1) into out_qv/out_qs/out_h for qz_mtp_batch_d<MVS_S>.
struct mvs_mtp_in {
    int toks[MV_T];
    const float * h_src[MVS_S];
    int na[MVS_S];
};

// [enorm(embed(toks[t])) | hnorm(h_src[s][tl])] -> cat_v [MV_T][2*D], cat_s [MV_T][2*D/32]
__global__ void __launch_bounds__(512) mvs_mtp_cat_k(qz_trunk_args A, const float * enorm, const float * hnorm,
                                                     mvs_mtp_in in, unsigned char * cat_v, float * cat_s) {
    extern __shared__ char lds_raw[];
    float * xn = (float *) lds_raw;
    float * red = (float *)(lds_raw + QZ_D * 4);
    const int tid = threadIdx.x, n_u = QZ_D / 32;
    float nwr[QZ_D / 512];
    if ((int) blockIdx.x < MV_T) {
        const int t = blockIdx.x;
        const int tok = in.toks[t];
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) nwr[k] = enorm[tid + 512 * k];
        unsigned char * ev = cat_v + (size_t) t * 2 * QZ_D;
        float * es = cat_s + (size_t) t * 2 * n_u;
        for (int i = tid; i < QZ_D / 4; i += 512) ((int *) ev)[i] = A.emb_vals[(size_t) tok * (QZ_D / 4) + i];
        for (int i = tid; i < n_u; i += 512) es[i] = __half2float(A.emb_scal[(size_t) tok * n_u + i]);
        __syncthreads();
        float ss = 0.f;
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = (float) ((signed char) ev[i]) * es[i >> 5];
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, ev, es, red, tid);
    } else {
        const int t = (int) blockIdx.x - MV_T;
        const int s = t / MVS_R, tl = t % MVS_R;
        #pragma unroll
        for (int k = 0; k < QZ_D / 512; k++) nwr[k] = hnorm[tid + 512 * k];
        const float * hr = in.h_src[s] + (size_t) tl * QZ_D;
        unsigned char * hv = cat_v + (size_t) t * 2 * QZ_D + QZ_D;
        float * hs = cat_s + (size_t) t * 2 * n_u + n_u;
        float ss = 0.f;
        for (int i = tid; i < QZ_D; i += 512) {
            const float x = tl < in.na[s] ? hr[i] : 0.f;
            xn[i] = x;
            ss += x * x;
        }
        qz_norm_requant_row(xn, nwr, ss, A.eps, hv, hs, red, tid);
    }
}

// Sum the 2 K-chunks of eh_proj into A.x_rows[0..MV_T-1] and apply attn_norm -> A.nq_vals/scal
__global__ void __launch_bounds__(512) mvs_mtp_eh_norm_k(qz_trunk_args A, const float * attn_norm) {
    extern __shared__ char lds_raw[];
    float * xn = (float *) lds_raw;
    float * red = (float *)(lds_raw + QZ_D * 4);
    const int tid = threadIdx.x, t = blockIdx.x, n_u = QZ_D / 32;
    float nwr[QZ_D / 512];
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = attn_norm[tid + 512 * k];
    float ss = 0.f;
    for (int i = tid; i < QZ_D; i += 512) {
        const float x = A.y_part[(size_t) t * QZ_D + i] + A.y_part[(size_t) (MV_T + t) * QZ_D + i];
        A.x_rows[(size_t) t * QZ_D + i] = x;
        xn[i] = x;
        ss += x * x;
    }
    qz_norm_requant_row(xn, nwr, ss, A.eps, A.nq_vals + (size_t) t * QZ_D, A.nq_scal + (size_t) t * n_u, red, tid);
}

// q/k norm + RoPE + KV write for MTP catch-up (only writes KV for t % MVS_R < M.na[s])
__global__ void __launch_bounds__(512) mvs_mtp_rope_k(qz_trunk_args A, const float * q_nw, const float * k_nw,
                                                      __half * kv_k, __half * kv_v, mvs_rows M) {
    using Gm = qz_geo<MV_T>;
    extern __shared__ char lds_raw[];
    float * red = (float *) lds_raw;
    __half * aq = (__half *)(red + 16);
    const int tid = threadIdx.x;
    for (int it = blockIdx.x; it < MV_T * Gm::HQ; it += gridDim.x) {
        const int t = it / Gm::HQ, h = it % Gm::HQ;
        const int s = t / MVS_R, tl = t % MVS_R;
        if (tl < M.na[s]) {
            const int p = M.pos[s] + tl;
            qz_head_norm_rope(A.y_q + (size_t) t * Gm::AQ + (size_t) h * 2 * QZ_HD, q_nw,
                              p + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD)
                A.q_f16[(size_t) t * Gm::HQ * QZ_HD + (size_t) h * QZ_HD + tid] = aq[tid];
        }
        __syncthreads();
    }
    for (int it = blockIdx.x; it < MV_T * Gm::HKV; it += gridDim.x) {
        const int t = it / Gm::HKV, kh = it % Gm::HKV;
        const int s = t / MVS_R, tl = t % MVS_R;
        if (tl < M.na[s]) {
            const int p = M.pos[s] + tl;
            const size_t row = qz_kv_row_at((size_t) M.ptab[s][p >> 6], p, Gm::HKV, kh);
            qz_head_norm_rope(A.y_k + (size_t) t * Gm::AKV + (size_t) kh * QZ_HD, k_nw,
                              p + A.rope_shift, A.eps, aq, red, tid);
            if (tid < QZ_HD) kv_k[row + tid] = aq[tid];
            if (tid < QZ_HD) kv_v[row + tid] = __float2half(A.y_v[(size_t) t * Gm::AKV + (size_t) kh * QZ_HD + tid]);
        }
        __syncthreads();
    }
}

// Residual x_rows += y_core + post_norm -> A.nq_vals/scal
__global__ void __launch_bounds__(512) mvs_mtp_add_norm_k(qz_trunk_args A, const float * post_norm) {
    extern __shared__ char lds_raw[];
    float * xn = (float *) lds_raw;
    float * red = (float *)(lds_raw + QZ_D * 4);
    const int tid = threadIdx.x, t = blockIdx.x, n_u = QZ_D / 32;
    float nwr[QZ_D / 512];
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = post_norm[tid + 512 * k];
    float ss = 0.f;
    for (int i = tid; i < QZ_D; i += 512) {
        const float x = A.x_rows[(size_t) t * QZ_D + i] + A.y_core[(size_t) t * QZ_D + i];
        A.x_rows[(size_t) t * QZ_D + i] = x;
        xn[i] = x;
        ss += x * x;
    }
    qz_norm_requant_row(xn, nwr, ss, A.eps, A.nq_vals + (size_t) t * QZ_D, A.nq_scal + (size_t) t * n_u, red, tid);
}

// Residual x_rows[t] + y_ffn[t] for row t = s * MVS_R + na[s] - 1 -> out_h[s], shnorm -> out_qv[s]/out_qs[s]
__global__ void __launch_bounds__(512) mvs_mtp_shnorm_k(qz_trunk_args A, const float * shnorm, mvs_mtp_in in,
                                                        unsigned char * out_qv, float * out_qs, float * out_h) {
    extern __shared__ char lds_raw[];
    float * xn = (float *) lds_raw;
    float * red = (float *)(lds_raw + QZ_D * 4);
    const int tid = threadIdx.x, s = blockIdx.x, n_u = QZ_D / 32;
    const int t = s * MVS_R + in.na[s] - 1;
    float nwr[QZ_D / 512];
    #pragma unroll
    for (int k = 0; k < QZ_D / 512; k++) nwr[k] = shnorm[tid + 512 * k];
    float ss = 0.f;
    for (int i = tid; i < QZ_D; i += 512) {
        const float x = A.x_rows[(size_t) t * QZ_D + i] + A.y_ffn[(size_t) t * QZ_D + i];
        out_h[(size_t) s * QZ_D + i] = x;
        xn[i] = x;
        ss += x * x;
    }
    qz_norm_requant_row(xn, nwr, ss, A.eps, out_qv + (size_t) s * QZ_D, out_qs + (size_t) s * n_u, red, tid);
}

inline void mvs_mtp_catchup(mv_ctx * c, const qz_mtp_w * mw, const mvs_mtp_in * in_c, const mvs_rows * M_c,
                            unsigned char * const * cat_v, float * const * cat_s,
                            unsigned char * const * out_qv, float * const * out_qs, float * const * out_h,
                            unsigned int & xtok) {
    using Gm = qz_geo<MV_T>;
    const int lds_a = QZ_D * 4 + 12 * 4 + 64;
    constexpr int RPG = MV_RS * (64 / MV_RL);
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        const qz_trunk_args & A = m.Ah;
        const qz_mtp_w & MW = mw[i];
        const qz_trunk_w & W = MW.L;
        CHECK(hipSetDevice(m.dev));
        mvs_mtp_cat_k<<<dim3(2 * MV_T), dim3(512), lds_a, m.st>>>(A, MW.enorm, MW.hnorm, in_c[i], cat_v[i], cat_s[i]);
        ds_segs Geh = {};
        Geh.s[0] = { MW.eh_vals, MW.eh_scal, QZ_D, A.y_part, 0 }; Geh.n = 1;
        ds_gemvR_go<MV_T, MV_RS, MV_RW, MV_RL>(m.st, cat_v[i], cat_s[i], 2 * QZ_D, 2 * QZ_D, Geh,
                                               (QZ_D + RPG - 1) / RPG, 2, (size_t) MV_T * QZ_D, true);
        mvs_mtp_eh_norm_k<<<dim3(MV_T), dim3(512), lds_a, m.st>>>(A, W.attn_norm);
        mv_gemv8P_launch(m.st, A.nq_vals, A.nq_scal, QZ_D,
                         { { W.q_vals, W.q_scal, Gm::AQ, A.y_q, 0 },
                           { W.k_vals, W.k_scal, Gm::AKV, A.y_k, 0 },
                           { W.v_vals, W.v_scal, Gm::AKV, A.y_v, 0 } });
        mvs_mtp_rope_k<<<dim3(60), dim3(512), 640, m.st>>>(A, W.q_norm_w, W.k_norm_w, W.kv_k, W.kv_v, M_c[i]);
        mvs_fl9_k<Gm::HQ, Gm::HKV><<<dim3(Gm::HKV * FL9_NS, MVS_S), dim3(512), FL9_LDS, m.st>>>(
            W.kv_k, W.kv_v, A.q_f16, A.pm, A.pl, A.pacc, M_c[i], FL9_NS);
        mv_fl9_reduce(A, m.st);
        mv_gemv8_launch(m.st, A.pl_vals, A.pl_scal, Gm::G, W.out_vals, W.out_scal, QZ_D, A.y_part);
        MV_LCHK();
    }
    ++xtok;
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        const qz_trunk_args & A = m.Ah;
        const qz_trunk_w & W = mw[i].L;
        CHECK(hipSetDevice(m.dev));
        mv_xfin<<<dim3(60), dim3(512), 0, m.st>>>(A, xtok, 0, 0, 0, m.gb, mv_snan() ? 1 : 0);
        mvs_mtp_add_norm_k<<<dim3(MV_T), dim3(512), lds_a, m.st>>>(A, W.post_norm);
        mv_gemv8P_launch(m.st, A.nq_vals, A.nq_scal, QZ_D,
                         { { W.fg_vals, W.fg_scal, Gm::FF, m.g8a, 0 }, { W.fu_vals, W.fu_scal, Gm::FF, m.g8b, 0 } });
        mv_ffn_act<<<dim3((MV_T * (Gm::FF / 32) + 7) / 8), dim3(256), 0, m.st>>>(A, 0, m.g8a, m.g8b, Gm::FF);
        mv_gemv_down_launch(m.st, A.ffn_q, A.ffn_sc, Gm::FF, W.fd_vals, W.fd_scal, QZ_D, A.y_part);
        MV_LCHK();
    }
    ++xtok;
    for (int i = 0; i < QZ_NC; i++) {
        mv_ctx & m = c[i];
        const qz_trunk_args & A = m.Ah;
        CHECK(hipSetDevice(m.dev));
        mv_xfin<<<dim3(60), dim3(512), 0, m.st>>>(A, xtok, 1, 0, 0, m.gb, mv_snan() ? 1 : 0);
        mvs_mtp_shnorm_k<<<dim3(MVS_S), dim3(512), lds_a, m.st>>>(A, mw[i].shnorm, in_c[i], out_qv[i], out_qs[i], out_h[i]);
        MV_LCHK();
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}
