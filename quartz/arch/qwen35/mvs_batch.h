// The batched decode of 2-3 requests (docs/concurrent-serving.md): one slice of the
// scheduler, included at the end of qwen35_model.cpp.
// ENTER: each request's continuation goes through the normal path (generate with mvs_cap:
// the store / cache restore, the prompt's last rows, qz_mvs_take into slot j). RUN: rounds
// of the multi-stream verify (mvs_do_round) with the solo emit semantics
// (qz_engine::emit_tokens: max_new, stop ids, a refused callback), per-stream abort, the
// slot's KV pages grown from the pool. A stream that ends leaves between rounds and the ones
// above it move down a slot. LEAVE: the stream's pending rows (the last round's accepted
// prefix, which the next round start would replay) committed into its slot state, then the
// sequence parked from the slot (keys through the claim row, the slot's page references
// moved, blob = dn + cs): the entry a later solo or batched resume binds exactly, and the
// decode-end snapshot the next turn reuses. Drafts come from the MTP layer per stream; the
// DSpine drafter gets nothing for batched rows, which shapes its later drafts (speed), never
// outputs: the verify alone decides the tokens. A sampled stream's tokens come from the host
// instead: its verify rows' top-K through its own sampler, the MTP drafts held with p / q
// (qz_mvb_accept, the solo sampled_verify's rule), so its output has the sampler's
// distribution; greedy and sampled streams mix in one batch.

namespace q35 {

static mv8::mvs_card g_mvs8[QZ_NC];
static mv12::mvs_card g_mvs12[QZ_NC];

// the prefill's end state into batch slot mvs_cap: the live GDN states and page table (each
// mapped page gets a reference), the anchor prompt[P - 1] at pos P - 1
static void qz_mvs_take(q35_ctx * c, const std::vector<int32_t> & p) {
    qz_engine & e = c->eng;
    qz_seq_store & ss = c->seq;
    q35_ctx::mvs_slot & m = c->mvs[c->mvs_cap];
    const int P = (int) p.size();
    e.sync2();
    m.pos = P - 1; m.anchor = p[P - 1];
    m.sh = e.C[0].A.rope_shift;   // its prompt's images (qz_run set it)
    const int trash = e.C[0].pool_pages - 1;
    std::vector<int> tab(QZ_PTAB_MAX, trash * QZ_KV_SUB);
    m.tab.assign(QZ_PTAB_MAX, -1);
    for (size_t lp = 0; lp < ss.tab.size() && lp < (size_t) QZ_PTAB_MAX; lp++) {
        const int ph = ss.tab[lp];
        if (ph < 0) continue;
        tab[lp] = ph * QZ_KV_SUB;
        m.tab[lp] = ph;
        ss.ref[ph]++;
        m.pg.push_back(ph);
    }
    const size_t dn = qz_dn_bytes(e), cs = qz_cs_bytes(e);
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        if (!m.dn[i]) {
            CHECK(qz_dmalloc((void **) &m.dn[i], dn));
            CHECK(qz_dmalloc((void **) &m.cs[i], cs));
            CHECK(qz_dmalloc((void **) &m.ptab_d[i], (size_t) QZ_PTAB_MAX * 4));
        }
        CHECK(hipMemcpy(m.dn[i], e.C[i].dn_all, dn, hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy(m.cs[i], e.C[i].cs_all, cs, hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy(m.ptab_d[i], tab.data(), (size_t) QZ_PTAB_MAX * 4, hipMemcpyHostToDevice));
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    m.on = true;
}

// the per-round H2D / D2H rides pinned staging (pageable async blocks the host and, on this
// ROCm / MI50 pair, can trip a whole-process KFD queue preemption): toks[0..11] drafts[12..23]
// ctl[24..39] ot[40..51]
static int32_t * mvs_pin() {
    static int32_t * pin = nullptr;
    if (!pin) {
        CHECK(hipHostMalloc((void **) &pin, 64 * 4, hipHostMallocPortable));
        memset(pin, 0, 64 * 4);
    }
    return pin;
}

// one round: the per-stream meta, the multi-stream verify and the readback. The drafts are in
// toks[12 + 3 s ..]; anc / pos / nrep in, the accepted counts ctl[4 s ..] and the argmax rows
// ot[s * 4 ..] out.
template <class NS_CTX, class NS_CARD>
static void mvs_do_round(q35_ctx * c, NS_CTX * mvc, NS_CARD * kc, int S,
                         void (*round)(NS_CTX *, NS_CARD *, const int32_t *, unsigned int &),
                         const int * anc, const int * pos, const int * nrep, int par,
                         int32_t * toks, int32_t * ctl, int32_t * ot) {
    const int nl = (int) mvc[0].wh.size();
    for (int s = 0; s < S; s++) {
        toks[s * 4] = anc[s];
        for (int t = 1; t < 4; t++) toks[s * 4 + t] = toks[12 + s * 3 + t - 1];
    }
    for (int i = 0; i < QZ_NC; i++) {
        for (int s = 0; s < S; s++) kc[i].M.pos[s] = pos[s];
        for (int il = 0; il < nl; il++)
            for (int s = 0; s < S; s++) { kc[i].gdn[il].n_rep[s] = nrep[s]; kc[i].gdn[il].par[s] = par; }
    }
    round(mvc, kc, toks, c->ds.xtok);
    CHECK(hipSetDevice(qz_dev_of(0)));
    CHECK(hipMemcpyAsync(ctl, kc[0].ctl_s, 16 * 4, hipMemcpyDeviceToHost, mvc[0].st));
    CHECK(hipMemcpyAsync(ot, mvc[0].Ah.out_tok, (size_t) S * 4 * 4, hipMemcpyDeviceToHost, mvc[0].st));
    for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); CHECK(hipStreamSynchronize(mvc[i].st)); }
    CHECK(hipSetDevice(qz_dev_of(0)));
}

// the replay rings of a batch stream: [card][layer] (recurrent layers only), each
// [2 parities][RING_PAR]. Kept across slices (one set per stream of a batch); a stream
// keeps its set when it moves down a slot (the verify takes ring pointers per launch).
static std::vector<float *> g_mvb_ring[MVS_MAX][QZ_NC];

static void qz_mvb_rings(q35_ctx * c, int set) {
    const int nl = (int) c->ds.mv[0].wh.size();
    const size_t rb = 2 * (size_t) mv8::mvs_geo::RING_PAR * 4;
    for (int i = 0; i < QZ_NC; i++) {
        if (!g_mvb_ring[set][i].empty()) continue;
        CHECK(hipSetDevice(qz_dev_of(i)));
        g_mvb_ring[set][i].assign(nl, nullptr);
        for (int il = 0; il < nl; il++)
            if (c->ds.mv[i].wh[il].recr) CHECK(qz_dmalloc((void **) &g_mvb_ring[set][i][il], rb));
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}

// one batch stream
struct mvb_stream : qz_bstream {
    std::vector<uint64_t> keys;       // its prompt rows' keys (an image row: its content hash), for the park
    int nrep = 0, tpar = 0;           // replay rows of its last round, that round's ring parity
    int32_t dr[3] = {};               // MTP drafts for its next round (the first round has none)
    // sampled: the host accepts its rows from the verify's per-row top-K (qz_mvb_accept)
    bool smp = false;
    qz_sampling ms;                   // its chain, with this slice's seed
    qz_sampler sp;                    // its RNG; tk holds the round's 4 rows
    std::mt19937 mrng;                // its sampled MTP drafts' uniforms (the engine's mtp_rng)
    bool hq = false;                  // q holds the proposal of dr (sampled MTP drafts)
    std::vector<float2> q;            // [3][QZ_MTP_TOPK] (q, id bits)
};

// sampled streams: the verify rows' top-K per card ([4 MVS_MAX rows][NB][TOPK]) and the
// sampled MTP drafts' q tables per batch index ([MVS_MAX][3][QZ_MTP_TOPK], pinned)
static float2 * g_mvb_topk[QZ_NC] = {};
static float2 * g_mvb_q = nullptr;

// the S streams' 4 S verify rows of y_head (row s * 4 + t), top-K per card, to the host
static void qz_mvb_topk(q35_ctx * c, float * const * yh, int S, std::vector<float2> * htk) {
    qz_engine & e = c->eng;
    const size_t rb = (size_t) QZ_TOPK_NB * QZ_TOPK;
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        if (!g_mvb_topk[i]) CHECK(qz_dmalloc((void **) &g_mvb_topk[i], 4 * MVS_MAX * rb * sizeof(float2)));
        hipLaunchKernelGGL(qz_topk_rows, dim3(QZ_TOPK_NB, 4 * S), dim3(256), 0, e.C[i].st, yh[i], e.hrows, i * e.hrows, g_mvb_topk[i]);
        CHECK(hipGetLastError());
    }
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        htk[i].resize(4 * (size_t) S * rb);
        CHECK(hipMemcpyAsync(htk[i].data(), g_mvb_topk[i], htk[i].size() * sizeof(float2), hipMemcpyDeviceToHost, e.C[i].st));
        CHECK(hipStreamSynchronize(e.C[i].st));
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}

// a sampled stream's round, as the solo engine's sampled_verify: its rows j * 4 .. j * 4 + 3
// into its sampler, then the drafts tk4[1 .. 3] held with p / q (Leviathan et al.) when
// the MTP drew them sampled, else kept only where they equal the row's own sample (the
// first round's zeros, DSpine's greedy drafts). v gets the accepted drafts and the row's
// sample after them; returns their count (the round's na).
static int qz_mvb_accept(mvb_stream & b, const std::vector<float2> * htk, int j, const int32_t * tk4, int32_t * v) {
    qz_sampler & sp = b.sp;
    const size_t rb = (size_t) QZ_TOPK_NB * QZ_TOPK;
    for (int i = 0; i < QZ_NC; i++)
        sp.tk[i].assign(htk[i].begin() + (size_t) j * 4 * rb, htk[i].begin() + (size_t) (j + 1) * 4 * rb);
    int m = 0, x = 0;
    if (b.hq && b.ms.temp > 0.f) {
        std::vector<float> w, pw;
        std::vector<int> ids;
        std::vector<double> qv;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (m = 0; m < 3; m++) {
            const int d = tk4[m + 1];
            const int n = sp.row_chain(m, w);
            ids.resize(n); pw.resize(n); qv.resize(n);
            for (int i = 0; i < n; i++) {
                ids[i] = sp.cand[i].second;
                pw[i] = n == 1 ? 1.f : w[i];   // n == 1: a point mass, row_chain clears w
            }
            const float2 * qt = b.q.data() + (size_t) m * QZ_MTP_TOPK;
            auto q_of = [&](int id) -> double {
                for (int k = 0; k < QZ_MTP_TOPK; k++) {
                    int ik;
                    memcpy(&ik, &qt[k].y, 4);
                    if (ik == id) return (double) qt[k].x;
                }
                return 0.0;
            };
            for (int i = 0; i < n; i++) qv[i] = q_of(ids[i]);
            const qz_spec_out o = qz_spec_row(ids.data(), pw.data(), n, d, q_of(d), qv.data(), u01(sp.rng), u01(sp.rng));
            if (!o.accepted) { x = o.id; break; }
            v[m] = d;
        }
        if (m == 3) x = sp.sample_row(3);   // every draft held: the bonus row
    } else {
        for (;; m++) {
            x = sp.sample_row(m);
            if (m < 3 && x == tk4[m + 1]) { v[m] = x; continue; }
            break;
        }
    }
    v[m] = x;
    return m + 1;
}

// MTP drafts: the solo engine's qz_mtp per stream (sampled streams, or a lone greedy one)
// after the batched verify, as the drafter switch's mtp_seed runs it: the engine's page
// table is the stream's slot table, h_nextn its verify rows, ctl {accepted, bonus, claim}.
// The catch-up writes the MTP layer's K/V rows pos + 1 .. pos + na into the slot's pages,
// then the chain drafts the 3 rows after the bonus into ctl[3..5]. The verify contexts
// run on the engine's streams, so the launches queue behind the round; the drafts come
// back through pinned memory, one sync for all streams (qz_mvb_mtp_end).
static int32_t * qz_mvb_mtp_pin() {   // [MVS_MAX][8] ctl in, [MVS_MAX][8] ctl out
    static int32_t * pin = nullptr;
    if (!pin) {
        CHECK(hipHostMalloc((void **) &pin, 2 * MVS_MAX * 8 * 4, hipHostMallocPortable));
        memset(pin, 0, 2 * MVS_MAX * 8 * 4);
    }
    return pin;
}

static void qz_mvb_mtp(q35_ctx * c, float * const * hn, int j, int pos, int32_t anchor, const int32_t * v, int na) {
    qz_engine & e = c->eng;
    int32_t * cin = qz_mvb_mtp_pin() + j * 8, * cout = qz_mvb_mtp_pin() + (MVS_MAX + j) * 8;
    cin[0] = na; cin[1] = v[na - 1]; cin[2] = pos + na;
    for (int t = 3; t < 8; t++) cin[t] = 0;
    const size_t tb = std::min(e.ptab_h.size(), (size_t) QZ_PTAB_MAX) * 4;
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        qz_card & K = e.C[i];
        CHECK(hipMemcpyAsync(K.ptab_d, c->mvs[j].ptab_d[i], tb, hipMemcpyDeviceToDevice, K.st));
        CHECK(hipMemcpyAsync(K.ctl_d, cin, 8 * 4, hipMemcpyHostToDevice, K.st));
        K.A.h_nextn = hn[i] + (size_t) j * 4 * QZ_D;   // the stream's rows 0 .. na - 1
        K.A.rope_shift = c->mvs[j].sh;                  // back to 0 below
    }
    e.H.pos = pos;                  // the round's row 0, the catch-up starts at pos + 1
    e.H.verify = 1; e.H.cycle = 0; e.H.mtp_t = 0;
    e.H.toks[0] = anchor;
    for (int t = 1; t < QZ_TMAX; t++) e.H.toks[t] = t < na ? v[t - 1] : 0;   // the accepted drafts
    e.H_mtp = true;
    e.launch_mtp(4);
    e.set_rope_shift(0);
    CHECK(hipMemcpyAsync(cout, e.C[0].ctl_d, 8 * 4, hipMemcpyDeviceToHost, e.C[0].st));
    CHECK(hipSetDevice(qz_dev_of(0)));
}

// Batched MTP drafting scratch per card (~215 KB) + pinned host output [4][3]
struct mvb_mtp_buf {
    float * h = nullptr;
    unsigned char * qv = nullptr;
    float * qs = nullptr;
    int * dr = nullptr;
    unsigned char * cat_v = nullptr;
    float * cat_s = nullptr;
};
static mvb_mtp_buf g_mvb_mb[QZ_NC] = {};
static int32_t * g_mvb_dr_h = nullptr;

static void qz_mvb_mtp_batch_launch(q35_ctx * c, float * const * hn, const int * gidx, int ng,
                                    const int * pos, const int32_t * ot, const int32_t * ctl) {
    qz_engine & e = c->eng;
    const int n_u = QZ_D / 32;
    if (!g_mvb_dr_h) CHECK(hipHostMalloc((void **) &g_mvb_dr_h, MVS_MAX * 3 * 4, hipHostMallocPortable));
    for (int i = 0; i < QZ_NC; i++) {
        if (g_mvb_mb[i].h) continue;
        CHECK(hipSetDevice(qz_dev_of(i)));
        CHECK(qz_dmalloc((void **) &g_mvb_mb[i].h, (size_t) MVS_MAX * QZ_D * 4));
        CHECK(qz_dmalloc((void **) &g_mvb_mb[i].qv, (size_t) MVS_MAX * QZ_D));
        CHECK(qz_dmalloc((void **) &g_mvb_mb[i].qs, (size_t) MVS_MAX * n_u * 4));
        CHECK(qz_dmalloc((void **) &g_mvb_mb[i].dr, (size_t) MVS_MAX * 3 * 4));
        CHECK(qz_dmalloc((void **) &g_mvb_mb[i].cat_v, (size_t) (4 * MVS_MAX) * 2 * QZ_D));
        CHECK(qz_dmalloc((void **) &g_mvb_mb[i].cat_s, (size_t) (4 * MVS_MAX) * 2 * n_u * 4));
    }
    e.sam.smp = nullptr;
    e.H.verify = 1; e.H.cycle = 0; e.H.mtp_t = 0;
    e.H_mtp = true;
    // Phase 1: batched catch-up across all ng streams in one 250 MB pass
    {
        qz_mtp_w mw[QZ_NC];
        unsigned char * cat_v[QZ_NC], * out_qv[QZ_NC];
        float * cat_s[QZ_NC], * out_qs[QZ_NC], * out_h[QZ_NC];
        mvs_rows M_c[QZ_NC] = {};
        for (int i = 0; i < QZ_NC; i++) {
            mw[i] = e.C[i].mw;
            cat_v[i] = g_mvb_mb[i].cat_v; cat_s[i] = g_mvb_mb[i].cat_s;
            out_qv[i] = g_mvb_mb[i].qv; out_qs[i] = g_mvb_mb[i].qs; out_h[i] = g_mvb_mb[i].h;
            M_c[i].S = ng; M_c[i].R = 4;
            for (int s = 0; s < ng; s++) {
                const int j = gidx[s];
                M_c[i].pos[s] = pos[j] + 1;
                M_c[i].ptab[s] = c->mvs[j].ptab_d[i];
                M_c[i].sh[s] = c->mvs[j].sh;
                M_c[i].na[s] = ctl[4 * j];
            }
        }
        if (ng == 2) {
            mv8::mvs_mtp_in in_c[QZ_NC] = {};
            for (int i = 0; i < QZ_NC; i++)
                for (int s = 0; s < 2; s++) {
                    const int j = gidx[s], na = ctl[4 * j];
                    in_c[i].h_src[s] = hn[i] + (size_t) j * 4 * QZ_D;
                    in_c[i].na[s] = na;
                    for (int t = 0; t < 4; t++) in_c[i].toks[s * 4 + t] = t < na ? ot[4 * j + t] : 0;
                }
            mv8::mvs_mtp_catchup(c->ds.mv, mw, in_c, M_c, cat_v, cat_s, out_qv, out_qs, out_h, c->ds.xtok);
        } else {
            mv12::mvs_mtp_in in_c[QZ_NC] = {};
            for (int i = 0; i < QZ_NC; i++)
                for (int s = 0; s < 3; s++) {
                    const int j = gidx[s], na = ctl[4 * j];
                    in_c[i].h_src[s] = hn[i] + (size_t) j * 4 * QZ_D;
                    in_c[i].na[s] = na;
                    for (int t = 0; t < 4; t++) in_c[i].toks[s * 4 + t] = t < na ? ot[4 * j + t] : 0;
                }
            mv12::mvs_mtp_catchup(c->ds.mw, mw, in_c, M_c, cat_v, cat_s, out_qv, out_qs, out_h, c->ds.xtok);
        }
    }
    // Phase 2: ONE batched kernel for Draft #1 lm_head + Draft #2 + Draft #3 across all ng streams
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        qz_card & K = e.C[i];
        K.A.cycle = 0; K.A.verify = 1; K.A.mtp_t = 0;
        K.A.mtp = K.m_d; K.A.mtp_invT = 0.f;
        qz_mtp_bargs B = {};
        for (int s = 0; s < ng; s++) {
            const int j = gidx[s];
            B.ptab[s] = c->mvs[j].ptab_d[i];
            B.pos[s] = pos[j] + ctl[4 * j];
            B.sh[s] = c->mvs[j].sh;
        }
        B.h_in = g_mvb_mb[i].h;
        B.qv_in = g_mvb_mb[i].qv;
        B.qs_in = g_mvb_mb[i].qs;
        B.out_dr = g_mvb_mb[i].dr;
        if (ng == 2) hipLaunchKernelGGL((qz_mtp_batch_d<2>), dim3(e.grid), dim3(512), qz_cycle_smem<2>() + e.xstage, K.st, K.bst_m, K.A, B);
        else         hipLaunchKernelGGL((qz_mtp_batch_d<3>), dim3(e.grid), dim3(512), qz_cycle_smem<3>() + e.xstage, K.st, K.bst_m, K.A, B);
        CHECK(hipGetLastError());
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    CHECK(hipMemcpyAsync(g_mvb_dr_h, g_mvb_mb[0].dr, (size_t) ng * 3 * 4, hipMemcpyDeviceToHost, e.C[0].st));
}

// after the streams' qz_mvb_mtp: wait, take the drafts
static void qz_mvb_mtp_end(q35_ctx * c, mvb_stream * const * L, int S, const int * gidx = nullptr, int ng = 0) {
    c->eng.sync2();
    const int32_t * pin = qz_mvb_mtp_pin();
    for (int j = 0; j < S; j++) {
        if (L[j]->end) continue;
        int bs = -1;
        for (int s = 0; s < ng; s++) if (gidx[s] == j) bs = s;
        if (bs >= 0) {
            for (int t = 0; t < 3; t++) L[j]->dr[t] = g_mvb_dr_h[bs * 3 + t];
        } else {
            for (int t = 0; t < 3; t++) L[j]->dr[t] = pin[(MVS_MAX + j) * 8 + 3 + t];
            if (L[j]->smp && L[j]->ms.temp > 0.f) {   // its drafts' proposal, for the next round's accept
                const float2 * q = g_mvb_q + (size_t) j * 3 * QZ_MTP_TOPK;
                L[j]->q.assign(q, q + 3 * QZ_MTP_TOPK);
                L[j]->hq = true;
            }
        }
    }
}

// the verify variant's per-stream pointers for the running streams (slot = index)
template <class CTX, class CARD>
static void qz_mvb_setup(q35_ctx * c, CTX * mvc, CARD * kc, mvb_stream * const * L, int S) {
    const int nl = (int) mvc[0].wh.size();
    for (int i = 0; i < QZ_NC; i++) {
        const qz_card & K = c->eng.C[i];
        kc[i].M.S = S; kc[i].M.R = 4;
        for (int s = 0; s < S; s++) { kc[i].M.ptab[s] = c->mvs[s].ptab_d[i]; kc[i].M.sh[s] = c->mvs[s].sh; }
        for (int il = 0; il < nl; il++) {
            if (!mvc[i].wh[il].recr) continue;
            const size_t odn = mvc[i].wh[il].dn_state - K.dn_all, ocs = mvc[i].wh[il].conv_state - K.cs_all;
            for (int s = 0; s < S; s++) {
                kc[i].gdn[il].dn[s] = c->mvs[s].dn[i] + odn;
                kc[i].gdn[il].cs[s] = c->mvs[s].cs[i] + ocs;
                kc[i].gdn[il].ring[s] = g_mvb_ring[L[s]->set][i][il];
            }
        }
    }
}

// A lone stream's round runs the 2-stream verify with a ghost in slot 1 (free during the
// ticks of a joiner's prefill: a joiner takes its slot after it): the stream's own GDN
// state, replay ring (set 3, which no stream uses) and page table, copied fresh, except the
// pages the round writes: private copies (pg, dropped after the round), since a row's
// arithmetic depends on its slot and the ghost's K/V must not land on the stream's rows.
// Its outputs are dropped and it drafts nothing.
static void qz_mvb_ghost(q35_ctx * c, const mvb_stream & b, mvb_stream & g, std::vector<int> & pg) {
    qz_engine & e = c->eng;
    q35_ctx::mvs_slot & m = c->mvs[b.slot];
    q35_ctx::mvs_slot & h = c->mvs[1];
    const size_t dn = qz_dn_bytes(e), cs = qz_cs_bytes(e);
    const size_t rb = 2 * (size_t) mv8::mvs_geo::RING_PAR * 4;
    qz_mvb_rings(c, 3);
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        if (!h.dn[i]) {
            CHECK(qz_dmalloc((void **) &h.dn[i], dn));
            CHECK(qz_dmalloc((void **) &h.cs[i], cs));
            CHECK(qz_dmalloc((void **) &h.ptab_d[i], (size_t) QZ_PTAB_MAX * 4));
        }
        CHECK(hipMemcpy(h.dn[i], m.dn[i], dn, hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy(h.cs[i], m.cs[i], cs, hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy(h.ptab_d[i], m.ptab_d[i], (size_t) QZ_PTAB_MAX * 4, hipMemcpyDeviceToDevice));
        for (size_t il = 0; il < g_mvb_ring[3][i].size(); il++)
            if (g_mvb_ring[3][i][il])
                CHECK(hipMemcpy(g_mvb_ring[3][i][il], g_mvb_ring[b.set][i][il], rb, hipMemcpyDeviceToDevice));
    }
    qz_seq_store & ss = c->seq;
    const int trash = e.C[0].pool_pages - 1;
    for (int lp = b.pos >> 6; lp <= (b.pos + 3) >> 6 && lp < QZ_PTAB_MAX; lp++) {
        const int ph = lp < (int) m.tab.size() ? m.tab[lp] : -1;
        const int q = ph >= 0 ? ss.page_fresh() : -1;
        if (q >= 0) {
            for (int i = 0; i < QZ_NC; i++) {
                CHECK(hipSetDevice(qz_dev_of(i)));
                ss.h.page_dup(i, ph, q, e.C[i].st);
            }
            e.sync2();
            pg.push_back(q);
        }
        const int ent = (q >= 0 ? q : trash) * QZ_KV_SUB;   // no page left: the trash page (the ghost's rows drop)
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            CHECK(hipMemcpy(h.ptab_d[i] + lp, &ent, 4, hipMemcpyHostToDevice));
        }
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    h.sh = m.sh;
    g.slot = 1; g.set = 3;
    g.anchor = b.anchor; g.pos = b.pos; g.nrep = b.nrep;
    for (int t = 0; t < 3; t++) g.dr[t] = b.dr[t];
    g.smp = false;
}

// the slot's pages for rows through `upto` (what ensure does for the live table): a fresh
// pool page per unmapped logical page, one reference, the slot's host and device tables.
static bool qz_mvb_grow(q35_ctx * c, int s, int upto) {
    q35_ctx::mvs_slot & m = c->mvs[s];
    qz_seq_store & ss = c->seq;
    const int lp1 = upto >> 6;
    if (lp1 >= (int) ss.tab.size() || lp1 >= QZ_PTAB_MAX || lp1 >= (int) m.tab.size()) return false;
    for (int lp = 0; lp <= lp1; lp++) {
        if (m.tab[lp] >= 0) continue;
        const int ph = ss.page_fresh();
        if (ph < 0) return false;
        m.tab[lp] = ph;
        m.pg.push_back(ph);
        const int e = ph * QZ_KV_SUB;
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            CHECK(hipMemcpy(m.ptab_d[i] + lp, &e, 4, hipMemcpyHostToDevice));
        }
        CHECK(hipSetDevice(qz_dev_of(0)));
    }
    return true;
}

// m pending rows into the slot's state: the replay the next round start would run (the
// round's own kernels, the stream's ring at the last round's parity as rprev, n_rep = m),
// on a one-stream argument so no other stream is touched. The new rows it computes drop.
static void qz_mvb_commit(q35_ctx * c, const mvb_stream & b, int m) {
    if (m <= 0) return;
    if (g_mvs8[0].gdn.empty())
        for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv8::mvs_alloc(g_mvs8[i], (int) c->ds.mv[i].wh.size()); }
    const int lds_dn = (int) sizeof(mv8::mvs_dn_lds<4, 4>);
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        auto & mm = c->ds.mv[i];
        const qz_card & K = c->eng.C[i];
        for (int il = 0; il < (int) mm.wh.size(); il++) {
            const qz_trunk_w & W = mm.wh[il];
            if (!W.recr) continue;
            mv8::mvs_gdn G = {};
            G.dn[0] = c->mvs[b.slot].dn[i] + (W.dn_state - K.dn_all);
            G.cs[0] = c->mvs[b.slot].cs[i] + (W.conv_state - K.cs_all);
            G.ring[0] = g_mvb_ring[b.set][i][il];
            G.n_rep[0] = m;
            G.par[0] = b.tpar ^ 1;
            mv8::mvs_qkv_conv<<<dim3((mv8::mvs_geo::CCH + 255) / 256, 1), dim3(256), 0, mm.st>>>(
                g_mvs8[i].cq, g_mvs8[i].cb, g_mvs8[i].ca, W.conv1d, G);
            mv8::mvs_phase_dn<<<dim3(mv8::mvs_geo::HV, 1), dim3(512), lds_dn, mm.st>>>(mm.Ah, il, G);
            CHECK(hipGetLastError());
        }
        CHECK(hipStreamSynchronize(mm.st));
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}

// the slot's remaining page references dropped (each mapped m.tab entry holds one)
static void qz_mvb_slot_clear(q35_ctx * c, int s) {
    q35_ctx::mvs_slot & m = c->mvs[s];
    for (int & ph : m.tab) if (ph >= 0) { c->seq.page_drop(ph); ph = -1; }
    m.pg.clear();
    m.on = false;
}

// slot s's sequence into the store: its pages and its GDN state blob
static bool qz_mvb_park_slot(q35_ctx * c, int s, const std::vector<int32_t> & prompt, const std::string & owner,
                             int id, const std::vector<int32_t> & gen, int stop, int32_t stop_id, bool can,
                             const std::vector<uint64_t> * keys) {
    q35_ctx::mvs_slot & m = c->mvs[s];
    const size_t dnb = qz_dn_bytes(c->eng), csb = qz_cs_bytes(c->eng);
    return qz_seq_park(c->seq, c->swap_hk, prompt, owner, id, gen, stop, stop_id, can, m.tab, [&](int i, void * dst) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        CHECK(hipMemcpy(dst, m.dn[i], dnb, hipMemcpyDeviceToHost));
        CHECK(hipMemcpy((char *) dst + dnb, m.cs[i], csb, hipMemcpyDeviceToHost));
    }, keys);
}

// the hand-off parked after all, as the stream's leave would have: another run (or a
// batch) needs the engine before its continuation came
static void qz_mvb_park_hand(q35_ctx * c) {
    q35_ctx::q35_hand & h = c->hand;
    if (!h.on) return;
    h.on = false;
    c->eng.sync2();
    const bool saved = qz_mvb_park_slot(c, h.s, h.prompt, h.owner, h.req, h.gen, 5, 0, true, &h.pkeys);
    CHECK(hipSetDevice(qz_dev_of(0)));
    if (qz_batch_log()) {
        qz_stamp(stderr);
        fprintf(stderr, "qz_sched: qwen35 hand-off of id %d parked%s\n", h.req, saved ? "" : " - FAILED, its resume recomputes");
    }
    qz_mvb_slot_clear(c, h.s);
}

// the continuation of the batch's last stream (pcache hooks::adopt): the slot becomes the
// live state - its pages the live table, its GDN state copied on the cards - as the park
// and a restore at P - 1 would have left it
static bool qz_mvb_adopt_hand(q35_ctx * c, const std::vector<uint64_t> & k, int P) {
    q35_ctx::q35_hand & h = c->hand;
    if (!h.on || h.f != P - 1 || h.keys != k) return false;
    h.on = false;
    qz_engine & e = c->eng;
    qz_seq_store & ss = c->seq;
    q35_ctx::mvs_slot & m = c->mvs[h.s];
    e.sync2();
    ss.release_live(0);
    for (size_t lp = 0; lp < m.tab.size() && lp < ss.tab.size(); lp++)
        if (m.tab[lp] >= 0) { ss.tab[lp] = m.tab[lp]; m.tab[lp] = -1; }   // its references move
    ss.dirty = true;
    ss.commit();
    const size_t dnb = qz_dn_bytes(e), csb = qz_cs_bytes(e);
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        CHECK(hipMemcpy(e.C[i].dn_all, m.dn[i], dnb, hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy(e.C[i].cs_all, m.cs[i], csb, hipMemcpyDeviceToDevice));
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    qz_mvb_slot_clear(c, h.s);   // no references left in it
    ss.live_rows = P - 1;
    if (qz_batch_log()) {
        qz_stamp(stderr);
        fprintf(stderr, "qz_sched: qwen35 id %d continues alone from its batch slot at %d (no park)\n", h.req, P - 1);
    }
    return true;
}

// LEAVE: commit, park from the slot, free it. Returns whether the entry was stored.
static bool qz_mvb_leave(q35_ctx * c, mvb_stream & b) {
    qz_req & r = *b.r;
    q35_ctx::mvs_slot & m = c->mvs[b.slot];
    bool saved = false;
    if (b.stop != -1) {
        // the claim row f: the row of the last key's token (the stop id's, else the last
        // emitted one's). The state stops one row short of it, as qz_commit_tail leaves it:
        // of the last round's rows tpos .. tpos + tn - 1, rows up to f - 1 are committed.
        const int f = (int) r.prompt.size() + (int) b.gen.size() + (b.stop == 1 ? 1 : 0) - 1;
        // the pending rows (the last round's accepted prefix) into the slot state first
        qz_mvb_commit(c, b, std::min(std::max(f - b.tpos, 0), b.tn));
        const bool can = (f >> 6) < (int) m.tab.size();
        if (b.hand && b.stop == 5 && can && (int) b.keys.size() == (int) r.prompt.size()) {
            // the last stream decodes on alone: the slot stays as it is, its continuation
            // adopts it (nothing to the host)
            q35_ctx::q35_hand & h = c->hand;
            qz_mvb_park_hand(c);
            h.on = true;
            h.req = r.id;
            h.s = b.slot;
            h.f = f;
            h.keys = b.keys;
            for (int32_t g : b.gen) h.keys.push_back((uint64_t) (uint32_t) g);
            h.prompt = r.prompt;
            h.gen = b.gen;
            h.pkeys = b.keys;
            h.owner = r.owner;
            return true;
        }
        saved = qz_mvb_park_slot(c, b.slot, r.prompt, r.owner, r.id, b.gen, b.stop, b.stop_id, can, &b.keys);
        if (!saved) {
            qz_stamp(stderr);
            fprintf(stderr, "qz_sched: batch id %d not parked (claim %d): its resume recomputes\n", r.id, f);
        }
    }
    qz_mvb_slot_clear(c, b.slot);
    return saved;
}

void q35_ctx::decode_batch(qz_req * const * rs, int n) {
    q35_ctx * c = this;
    qz_engine & e = c->eng;
    const qz_sampling * smp0 = e.sam.smp;
    float * hn0[QZ_NC];
    int32_t ctl0[QZ_NC][8] = {};   // the engine's ctl, which the MTP launches overwrite
    for (int i = 0; i < QZ_NC; i++) hn0[i] = e.C[i].A.h_nextn;
    int par = 0;
    const int lim = c->max_ctx() - 1;
    qz_batch_ops<mvb_stream> ops;
    qz_mvb_park_hand(c);   // its slot may be taken below
    int enter_oom = 0;   // the last enter ran out of KV pages (ops.no_pages)
    ops.no_pages = [&] { return enter_oom != 0; };
    ops.enter = [&](mvb_stream & b, int j) {
        qz_req & r = *b.r;
        mvs_cap = j;
        qz_stats st = {};
        const int oom0 = c->seq.out_of_pages;
        const int rc = qz_batch_generate(c, r, st);
        enter_oom = c->seq.out_of_pages != oom0;
        b.n_cached = st.n_cached;
        mvs_cap = -1;
        if (rc || !c->mvs[j].on) {   // a prefill abort / yield / failure: its result as a solo slice's
            b.stop = st.stop; r.st = st; r.rc = rc;
            if (rc) r.nb = true;
            return false;
        }
        qz_mvb_rings(c, b.set);
        b.keys = std::move(c->cap_keys);
        c->cap_keys.clear();
        b.pos = c->mvs[j].pos;
        b.anchor = c->mvs[j].anchor;
        if (!r.greedy && qz_sampling_from_c(&r.smp, b.ms)) {   // batchable() checked the chain
            b.smp = true;
            b.sp.smp = &b.ms;           // B never reallocates
            b.sp.ncard = QZ_NC;
            b.sp.rng.seed(b.ms.seed);
            b.mrng.seed(b.ms.seed ^ 0x5bd1e995u);
        }
        return true;
    };
    ops.begin = [&] {
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            CHECK(hipMemcpy(ctl0[i], e.C[i].ctl_d, 8 * 4, hipMemcpyDeviceToHost));
        }
        CHECK(hipSetDevice(qz_dev_of(0)));
    };
    ops.room = [&](mvb_stream & b) { return b.pos + 4 <= lim && qz_mvb_grow(c, b.slot, b.pos + 3); };
    // the verify takes 2 or 3 streams (8 or 12 rows); a lone stream (during a joiner's
    // prefill) runs with a ghost (qz_mvb_ghost)
    static const bool ghost_on = qz_env_int("QZ_Q35_GHOST", 1) != 0;
    ops.min_round = ghost_on ? 1 : 2;
    ops.leave = [&](mvb_stream & b) { (void) qz_mvb_leave(c, b); };
    ops.swap = [&](int a, int b) { std::swap(c->mvs[a], c->mvs[b]); };
    ops.round = [&](std::vector<mvb_stream *> & L0) {
        const int SR = (int) L0.size();   // the streams; S: the verify's, a ghost with a lone one
        std::vector<mvb_stream *> L = L0;
        mvb_stream ghost;
        std::vector<int> gpg;   // the ghost's private pages
        if (SR == 1) { qz_mvb_ghost(c, *L0[0], ghost, gpg); L.push_back(&ghost); }
        const int S = (int) L.size();
        int anc[4] = {}, pos[4] = {}, nrep[4] = {};
        for (int j = 0; j < S; j++) { anc[j] = L[j]->anchor; pos[j] = L[j]->pos; nrep[j] = L[j]->nrep; }
        int32_t * pin = mvs_pin();
        int32_t * toks = pin, * ctl = pin + 24, * ot = pin + 40;
        for (int j = 0; j < S; j++)
            for (int t = 0; t < 3; t++) toks[12 + 3 * j + t] = L[j]->dr[t];
        float * hn[QZ_NC] = {};
        if (S == 2) {
            if (g_mvs8[0].gdn.empty())
                for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv8::mvs_alloc(g_mvs8[i], (int) c->ds.mv[i].wh.size()); }
            qz_mvb_setup(c, c->ds.mv, g_mvs8, L.data(), S);
            mvs_do_round(c, c->ds.mv, g_mvs8, S, mv8::mvs_round, anc, pos, nrep, par, toks, ctl, ot);
            for (int i = 0; i < QZ_NC; i++) hn[i] = c->ds.mv[i].Ah.h_nextn;
        } else {
            if (g_mvs12[0].gdn.empty())
                for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv12::mvs_alloc(g_mvs12[i], (int) c->ds.mw[i].wh.size()); }
            qz_mvb_setup(c, c->ds.mw, g_mvs12, L.data(), S);
            mvs_do_round(c, c->ds.mw, g_mvs12, S, mv12::mvs_round, anc, pos, nrep, par, toks, ctl, ot);
            for (int i = 0; i < QZ_NC; i++) hn[i] = c->ds.mw[i].Ah.h_nextn;
        }
        // sampled streams: their rows' top-K, the host's accept in place of the verify's
        // greedy one (ctl / ot as mvs_verify writes them)
        bool any_smp = false;
        for (int j = 0; j < SR; j++) any_smp |= L[j]->smp;
        if (any_smp) {
            std::vector<float2> htk[QZ_NC];
            float * yh[QZ_NC];
            for (int i = 0; i < QZ_NC; i++) yh[i] = S == 2 ? c->ds.mv[i].Ah.y_head : c->ds.mw[i].Ah.y_head;
            qz_mvb_topk(c, yh, S, htk);
            for (int j = 0; j < SR; j++) {
                if (!L[j]->smp) continue;
                const int na = qz_mvb_accept(*L[j], htk, j, toks + 4 * j, ot + 4 * j);
                ctl[4 * j] = na;
                ctl[4 * j + 1] = ot[4 * j + na - 1];
                ctl[4 * j + 2] = pos[j] + na;
            }
        }
        if (SR == 1 && !L[0]->smp && (ctl[4] != ctl[0] || memcmp(ot + 4, ot, (size_t) ctl[0] * 4) != 0)) {
            static int warned = 0;   // the ghost is the stream: its rows must be the stream's
            if (warned++ < 3) {
                qz_stamp(stderr);
                fprintf(stderr, "qz_sched: qwen35 ghost round differs from its stream (accepted %d vs %d; slot arithmetic)\n", ctl[4], ctl[0]);
            }
        }
        int gidx[MVS_MAX] = {}, ng = 0;
        for (int j = 0; j < SR; j++) {
            mvb_stream & b = *L[j];
            const int na = ctl[4 * j];
            if (na < 1 || na > 4 || ctl[4 * j + 2] != pos[j] + na) {   // the round state cannot be trusted
                b.end = true; b.stop = -1;
                continue;
            }
            const int32_t * v = ot + 4 * j;
            qz_bemit(b, v, na);
            if (!b.end) {
                if (!b.smp) {
                    gidx[ng++] = j;
                } else {
                    // a sampled stream drafts sampled (its temperature, its uniforms) and keeps
                    // the q tables; a greedy one drafts the argmax
                    e.sam.smp = b.smp ? &b.ms : nullptr;
                    if (b.smp) std::swap(e.mtp_rng, b.mrng);
                    qz_mvb_mtp(c, hn, j, pos[j], anc[j], v, na);
                    if (b.smp) {
                        std::swap(e.mtp_rng, b.mrng);
                        if (!g_mvb_q) CHECK(hipHostMalloc((void **) &g_mvb_q, (size_t) MVS_MAX * 3 * QZ_MTP_TOPK * sizeof(float2),
                                                          hipHostMallocPortable));
                        CHECK(hipSetDevice(qz_dev_of(0)));
                        CHECK(hipMemcpyAsync(g_mvb_q + (size_t) j * 3 * QZ_MTP_TOPK, e.C[0].mtp_q_d,
                                             (size_t) 3 * QZ_MTP_TOPK * sizeof(float2), hipMemcpyDeviceToHost, e.C[0].st));
                    }
                }
            }
            b.tpos = pos[j]; b.tn = na; b.tpar = par;
            b.anchor = v[na - 1];
            b.pos = pos[j] + na;
            b.nrep = na;
            b.rounds++;
            b.rows += na;
        }
        if (ng >= 2) {
            qz_mvb_mtp_batch_launch(c, hn, gidx, ng, pos, ot, ctl);
        } else if (ng == 1) {
            const int j = gidx[0];
            e.sam.smp = nullptr;
            qz_mvb_mtp(c, hn, j, pos[j], anc[j], ot + 4 * j, ctl[4 * j]);
            ng = 0;
        }
        qz_mvb_mtp_end(c, L.data(), SR, gidx, ng);
        if (!gpg.empty()) {
            e.sync2();
            for (int q : gpg) c->seq.page_drop(q);
        }
        CHECK(hipSetDevice(qz_dev_of(0)));
        par ^= 1;
    };
    ops.restore = [&] {   // the engine as the solo path left it: its bound page table, its own rows
        e.H_mtp = false; e.H.mtp_t = 0;
        e.sam.smp = smp0;
        const size_t tb = std::min(e.ptab_h.size(), (size_t) QZ_PTAB_MAX) * 4;
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            e.C[i].A.h_nextn = hn0[i];
            CHECK(hipMemcpy(e.C[i].ptab_d, e.ptab_h.data(), tb, hipMemcpyHostToDevice));
            CHECK(hipMemcpy(e.C[i].ctl_d, ctl0[i], 8 * 4, hipMemcpyHostToDevice));
        }
        CHECK(hipSetDevice(qz_dev_of(0)));
    };
    std::vector<mvb_stream> B;
    ops.tag = [&] {
        int nsmp = 0;
        for (mvb_stream & b : B) nsmp += b.smp;
        return "mtp, " + std::to_string(nsmp) + " sampled";
    };
    qz_batch_run(c, rs, n, B, ops, [&] { return c->eng.abort_flag != 0; });
}

}  // namespace q35
