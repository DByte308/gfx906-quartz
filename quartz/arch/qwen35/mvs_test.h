// mvs (phase 3 prototype) test entries, included at the end of qwen35_model.cpp (outside namespace q35).
//
// qz_mvs_capture(ctx, s, prompt, n): prefill prompt[0 .. n-2] through the normal path, then copy the live GDN
// states and page table into slot s (anchor prompt[n-1] at pos n-1). The slot pins its pages in the sequence
// store (a refcount each), so later requests copy-on-write them; rows mapped to pos + ~600.
// qz_mvs_bench(ctx, S, nr, toks, out, ms): S = 2 (mv8) or 3 (mv12) streams from slots 0..S-1, nr rounds, teacher
// forced: toks [nr][S * 4], round r stream s rows = the tokens at pos_s .. pos_s + 3 (anchor first); every round
// accepts all 4. out [nr][S * 4]: every row's argmax; ms [nr]: the round's wall time. Writes the slots' KV rows and
// GDN states (a slot is good for one bench). Needs the DSpine runner (QZ_DRAFTER set).

namespace q35 {

#include "mvs_draft.h"
static mvd_stream g_mvdst[4];   // the slots' drafter contexts


#ifdef QZ_XWPROBE
// wait probe host side: one ring per card, the cards' s_memrealtime mapped to CLOCK_MONOTONIC ms by two
// (host, device) pairs taken around synchronous one-thread launches
__global__ void xwp_now(unsigned long long * o) { *o = __builtin_amdgcn_s_memrealtime(); }
static qz_xwrec * g_xwbuf[QZ_NC];
static unsigned long long * g_xwnow[QZ_NC];
static void xwp_pair(int c, double & h, unsigned long long & r) {
    CHECK(hipSetDevice(qz_dev_of(c)));
    const auto a = std::chrono::steady_clock::now();
    xwp_now<<<1, 1>>>(g_xwnow[c]);
    CHECK(hipMemcpy(&r, g_xwnow[c], 8, hipMemcpyDeviceToHost));
    const auto b = std::chrono::steady_clock::now();
    h = std::chrono::duration<double, std::milli>((a.time_since_epoch() + b.time_since_epoch()) / 2).count();
}
static double g_xwh0[QZ_NC], g_xwh1[QZ_NC];
static unsigned long long g_xwr0[QZ_NC], g_xwr1[QZ_NC];
static void xwp_arm() {
    for (int c = 0; c < QZ_NC; c++) {
        CHECK(hipSetDevice(qz_dev_of(c)));
        if (!g_xwbuf[c]) { CHECK(hipMalloc((void **) &g_xwbuf[c], sizeof(qz_xwrec) * QZ_XWP_N)); CHECK(hipMalloc((void **) &g_xwnow[c], 8)); }
        qz_xwrec * p = g_xwbuf[c];
        unsigned z = 0;
        CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_xwp), &p, sizeof(p)));
        CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_xwn), &z, sizeof(z)));
        xwp_pair(c, g_xwh0[c], g_xwr0[c]);
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}
static std::string xwp_kn(unsigned k) {
    static const char * nm[] = { "?", "qkv_conv", "phase_dn", "rope", "fl9_k", "fl9_red", "xfin", "ffn_act", "gemvR",
                                 "phase_a", "phase_g", "head_norm", "argmax", "mvs_verify" };
    if (k == 1) return "xflag"; if (k == 2) return "gbar"; if (k == 3) return "dsflg";
    if (k >= 200) return std::string("body:") + nm[k - 200 < 14 ? k - 200 : 0];
    if (k >= 100) return std::string("gap->") + nm[k - 100 < 14 ? k - 100 : 0];
    return "?";
}
static void xwp_dump() {
    struct L { double t0, t1; int c; qz_xwrec r; };
    std::vector<L> all;
    for (int c = 0; c < QZ_NC; c++) {
        xwp_pair(c, g_xwh1[c], g_xwr1[c]);
        unsigned n = 0;
        CHECK(hipMemcpyFromSymbol(&n, HIP_SYMBOL(g_xwn), sizeof(n)));
        std::vector<qz_xwrec> v(QZ_XWP_N);
        CHECK(hipMemcpy(v.data(), g_xwbuf[c], sizeof(qz_xwrec) * QZ_XWP_N, hipMemcpyDeviceToHost));
        const double k = (g_xwh1[c] - g_xwh0[c]) / (double) (g_xwr1[c] - g_xwr0[c]);   // ms per tick
        fprintf(stderr, "xwp card %d: %u waits >= 0.2 ms, clock %.6f us/tick\n", c, n, k * 1000);
        for (unsigned i = 0; i < std::min(n, (unsigned) QZ_XWP_N); i++)
            all.push_back({ g_xwh0[c] + (double) (long long) (v[i].t0 - g_xwr0[c]) * k, g_xwh0[c] + (double) (long long) (v[i].t1 - g_xwr0[c]) * k, c, v[i] });
    }
    std::sort(all.begin(), all.end(), [](const L & a, const L & b) { return a.t0 < b.t0; });
    const double thr = qz_env_int("QZ_XWP_MS", 2);
    for (const L & x : all)
        if (x.t1 - x.t0 >= thr)
            fprintf(stderr, "xwp c%d %s t=%.2f..%.2f (%.2f ms, %.1f Mcyc) b=%u tok=%u v0=%u v1=%u polls=%u blk=%u\n", x.c,
                    xwp_kn(x.r.kind).c_str(), x.t0, x.t1, x.t1 - x.t0,
                    (x.r.tm1 - x.r.tm0) / 1e6, x.r.b, x.r.tok, x.r.v0, x.r.v1, x.r.polls, x.r.blk);
    CHECK(hipSetDevice(qz_dev_of(0)));
}
#endif

static void qz_mvs_take(q35_ctx * c, const std::vector<int32_t> & p) {
    qz_engine & e = c->eng;
    qz_seq_store & ss = c->seq;
    q35_ctx::mvs_slot & m = c->mvs[c->mvs_cap];
    const int P = (int) p.size();
    e.sync2();
    m.pos = P - 1; m.anchor = p[P - 1];
    const int trash = e.C[0].pool_pages - 1;
    std::vector<int> tab(QZ_PTAB_MAX, trash * QZ_KV_SUB);
    m.tab.assign(QZ_PTAB_MAX, -1);   // stage C: the host side of the slot's page table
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
    if (c->ds.on) {   // the drafter's context rings, as the prefill left them
        mvd_stream & D = g_mvdst[c->mvs_cap];
        const size_t rb = (size_t) DS_RING * c->ds.cx[0].hn * DS_HD * 4;
        for (int i = 0; i < QZ_NC; i++) {
            CHECK(hipSetDevice(qz_dev_of(i)));
            for (int l = 0; l < DS_FL; l++) {
                if (!D.rk[i][l]) { CHECK(qz_dmalloc((void **) &D.rk[i][l], rb)); CHECK(qz_dmalloc((void **) &D.rv[i][l], rb)); }
                CHECK(hipMemcpy(D.rk[i][l], c->ds.cx[i].ring_k[l], rb, hipMemcpyDeviceToDevice));
                CHECK(hipMemcpy(D.rv[i][l], c->ds.cx[i].ring_v[l], rb, hipMemcpyDeviceToDevice));
            }
        }
        D.ring_pos = c->ds.ring_pos;
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
    m.on = true;
}

template <class NS_CTX, class NS_CARD>
static void mvs_setup(q35_ctx * c, NS_CTX * mvc, NS_CARD * kc, int S, size_t ring_par, std::vector<float *> & rings) {
    const int nl = (int) mvc[0].wh.size();
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        const qz_card & K = c->eng.C[i];
        kc[i].M.S = S; kc[i].M.R = 4;
        for (int s = 0; s < S; s++) kc[i].M.ptab[s] = c->mvs[s].ptab_d[i];
        for (int il = 0; il < nl; il++) {
            if (!mvc[i].wh[il].recr) continue;
            const size_t odn = mvc[i].wh[il].dn_state - K.dn_all, ocs = mvc[i].wh[il].conv_state - K.cs_all;
            for (int s = 0; s < S; s++) {
                kc[i].gdn[il].dn[s] = c->mvs[s].dn[i] + odn;
                kc[i].gdn[il].cs[s] = c->mvs[s].cs[i] + ocs;
                float * r = nullptr;
                CHECK(qz_dmalloc((void **) &r, 2 * ring_par * 4));
                CHECK(hipMemset(r, 0, 2 * ring_par * 4));
                rings.push_back(r);
                kc[i].gdn[il].ring[s] = r;
            }
        }
    }
    CHECK(hipSetDevice(qz_dev_of(0)));
}

// P-fix: the per-round H2D/D2H rides pinned staging (pageable async blocks the host and,
// on this ROCm / MI50 pair, can trip a whole-process KFD queue preemption). The round
// paths share one block: toks[0..11] dr[12..23] ctl[24..39] ot[40..51].
static int32_t * mvs_pin() {
    static int32_t * pin = nullptr;
    if (!pin) {
        CHECK(hipHostMalloc((void **) &pin, 64 * 4, hipHostMallocPortable));
        memset(pin, 0, 64 * 4);
    }
    return pin;
}

// one round of the batched decode, shared by the test path (mvs_decode_t below) and
// stage C (q35_ctx::decode_batch): the batched draft (the drafter streams are the
// slots 0..S-1, the captured graphs' identity), the per-stream meta, the multi-stream
// verify and the readback. anc/pos/nrep in, the accepted counts ctl[4 s ..] and the
// argmax rows ot[s * 4 ..] out; ph gets the draft / enqueue / read wall ms and the
// round start's CLOCK_MONOTONIC ms. 0 ok, -5 the draft's exchange failed. own_dr: the
// caller put the drafts in toks[12 + 3 s ..] (stage C's MTP drafts), no DSpine draft.
template <class NS_CTX, class NS_CARD>
static int mvs_do_round(q35_ctx * c, NS_CTX * mvc, NS_CARD * kc, int S,
                        void (*round)(NS_CTX *, NS_CARD *, const int32_t *, unsigned int &),
                        const int * anc, const int * pos, const int * nrep, int par,
                        int32_t * toks, int32_t * ctl, int32_t * ot, double * ph, bool own_dr = false) {
    using clk = std::chrono::steady_clock;
    const int nl = (int) mvc[0].wh.size();
    mvd_stream * ST[4] = { &g_mvdst[0], &g_mvdst[1], &g_mvdst[2], &g_mvdst[3] };
    const auto a = clk::now();
    if (!own_dr && !mvd_draft(c->ds, ST, S, 4, anc, pos, toks + 12)) return -5;
    const auto b = clk::now();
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
    const auto w = clk::now();   // everything enqueued; the sync below is the verify + the read
    for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); CHECK(hipStreamSynchronize(mvc[i].st)); }
    const auto v = clk::now();
    ph[0] = std::chrono::duration<double, std::milli>(b - a).count();
    ph[1] = std::chrono::duration<double, std::milli>(w - b).count();
    ph[2] = std::chrono::duration<double, std::milli>(v - w).count();
    ph[3] = std::chrono::duration<double, std::milli>(a.time_since_epoch()).count();
    return 0;
}

// real decode: batched drafts + the multi-stream verify, n_new tokens per stream from the slots' anchors.
// out [S][n_new] the emitted tokens; ms_out [0] wall ms, [1] rounds, [2] draft ms, [3] verify ms, [4] fill ms
template <class NS_CTX, class NS_CARD>
static int mvs_decode_t(q35_ctx * c, NS_CTX * mvc, NS_CARD * kc, int S, int n_new, int32_t * out, double * ms_out,
                        void (*round)(NS_CTX *, NS_CARD *, const int32_t *, unsigned int &), size_t ring_par, float * const * feat) {
    using clk = std::chrono::steady_clock;
    const int R = 4;
    int pos[4] = {}, anc[4] = {}, nrep[4] = {}, got[4] = {};
    for (int s = 0; s < S; s++) { if (!c->mvs[s].on) return -2; pos[s] = c->mvs[s].pos; anc[s] = c->mvs[s].anchor; }
    std::vector<float *> rings;
    mvs_setup(c, mvc, kc, S, ring_par, rings);
#ifdef QZ_XWPROBE
    xwp_arm();
#endif
    mvd_stream * ST[4] = { &g_mvdst[0], &g_mvdst[1], &g_mvdst[2], &g_mvdst[3] };
    int par = 0, rounds = 0;
    double tdr = 0, tvf = 0, tfl = 0;
    const auto t0 = clk::now();
    int rc = 0, nround = 0;
    // P1: QZ_MVS_RT=1 prints one line per round with CLOCK_MONOTONIC ms (lines up with the
    // clock/power sampler and rocprof) and the per-phase wall times. tot is the stall detector.
    const bool rt = qz_env_on("QZ_MVS_RT");
    for (;;) {
        bool all = true;
        for (int s = 0; s < S; s++) all = all && got[s] >= n_new;
        if (all) break;
        int32_t * pin = mvs_pin();
        int32_t * toks = pin, * ctl = pin + 24, * ot = pin + 40;
        double ph[4] = {};
        const auto a = clk::now();
        rc = mvs_do_round(c, mvc, kc, S, round, anc, pos, nrep, par, toks, ctl, ot, ph);
        if (rc) break;
        const auto b = a + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::milli>(ph[0]));   // the draft's end
        if (const int dk = qz_env_int("QZ_MVS_DUMP", -1); dk >= 0 && got[0] <= dk && dk < got[0] + ctl[0]) {
            // stream 0's row for its token dk: the top-2 logits over both cards' head halves
            const int row = dk - got[0];
            const int hr = c->eng.hrows;
            std::vector<float> lg((size_t) QZ_NC * hr);
            for (int i = 0; i < QZ_NC; i++) {
                CHECK(hipSetDevice(qz_dev_of(i)));
                CHECK(hipMemcpy(lg.data() + (size_t) i * hr, mvc[i].Ah.y_head + (size_t) row * hr, (size_t) hr * 4, hipMemcpyDeviceToHost));
            }
            CHECK(hipSetDevice(qz_dev_of(0)));
            int b1 = 0, b2 = 1;
            if (lg[b2] > lg[b1]) std::swap(b1, b2);
            for (int v = 2; v < (int) lg.size(); v++) {
                if (lg[v] > lg[b1]) { b2 = b1; b1 = v; } else if (lg[v] > lg[b2]) b2 = v;
            }
            fprintf(stderr, "mvs dump: stream 0 token %d (row %d): top %d %.6f, second %d %.6f, margin %.6f\n",
                    dk, row, b1, lg[b1], b2, lg[b2], lg[b1] - lg[b2]);
        }
        if (const char * lp = getenv("QZ_MVS_LDUMP"); lp && nround < 24) {
            // every stream's anchor row (row 0): its position + the full logits over both cards, appended to lp
            const int hr = c->eng.hrows;
            std::vector<float> lg((size_t) QZ_NC * hr);
            FILE * fp = fopen(lp, nround ? "ab" : "wb");
            for (int s = 0; s < S; s++) {
                for (int i = 0; i < QZ_NC; i++) {
                    CHECK(hipSetDevice(qz_dev_of(i)));
                    CHECK(hipMemcpy(lg.data() + (size_t) i * hr, mvc[i].Ah.y_head + (size_t) s * R * hr, (size_t) hr * 4, hipMemcpyDeviceToHost));
                }
                const int hd[2] = { s, pos[s] };
                fwrite(hd, 4, 2, fp);
                fwrite(lg.data(), 4, lg.size(), fp);
            }
            fclose(fp);
            CHECK(hipSetDevice(qz_dev_of(0)));
        }
        nround++;
        for (int s = 0; s < S; s++) {
            const int n = ctl[4 * s];
            if (n < 1 || n > R || ctl[4 * s + 2] != pos[s] + n) { rc = -6; break; }
            for (int j = 0; j < n && got[s] < n_new; j++) out[(size_t) s * n_new + got[s]++] = ot[s * R + j];
            mvd_fill(c->ds, *ST[s], feat, s * R, pos[s], n);
            anc[s] = ot[s * R + n - 1];
            pos[s] += n;
            nrep[s] = n;
        }
        for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); CHECK(hipStreamSynchronize(c->ds.cx[i].st)); }
        CHECK(hipSetDevice(qz_dev_of(0)));
        auto f = clk::now();
        const double t_fill = std::chrono::duration<double, std::milli>(f - b).count() - ph[1] - ph[2];
        if (rt) {
            char ps[40] = {};
            int off = 0;
            for (int s = 0; s < 4; s++) off += snprintf(ps + off, sizeof(ps) - off, "%s%d", s ? "/" : "", s < S ? pos[s] : -1);
            const double tot = std::chrono::duration<double, std::milli>(f - a).count();
            fprintf(stderr, "mvs rt %3d t=%9.1f pos=%s draft=%7.2f enq=%6.2f read=%7.2f fill=%6.2f tot=%7.2f%s\n",
                    nround, ph[3], ps, ph[0], ph[1], ph[2], t_fill, tot,
                    (tot > 100.0 && nround > 1) ? "  <<< STALL" : (nround == 1 ? " (capture)" : ""));
        }
        if (rounds == 0) { ms_out[5] = std::chrono::duration<double, std::milli>(f - a).count(); ms_out[6] = ph[0]; }
        else tdr += ph[0];
        tvf += ph[1] + ph[2];
        tfl += t_fill;
        par ^= 1;
        rounds++;
        if (rc) break;
    }
    ms_out[0] = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    ms_out[1] = rounds; ms_out[2] = tdr; ms_out[3] = tvf; ms_out[4] = tfl;
#ifdef QZ_XWPROBE
    xwp_dump();
#endif
    for (float * p : rings) (void) hipFree(p);
    return rc;
}

template <class NS_CTX, class NS_CARD>
static int mvs_bench_t(q35_ctx * c, NS_CTX * mvc, NS_CARD * kc, int S, int nr, const int32_t * toks, int32_t * out,
                       double * ms, void (*round)(NS_CTX *, NS_CARD *, const int32_t *, unsigned int &), int T,
                       size_t ring_par) {
    const int nl = (int) mvc[0].wh.size();
    int pos[4] = {};
    for (int s = 0; s < S; s++) { if (!c->mvs[s].on) return -2; pos[s] = c->mvs[s].pos; }
    std::vector<float *> rings;
    for (int i = 0; i < QZ_NC; i++) {
        CHECK(hipSetDevice(qz_dev_of(i)));
        const qz_card & K = c->eng.C[i];
        kc[i].M.S = S; kc[i].M.R = 4;
        for (int s = 0; s < S; s++) kc[i].M.ptab[s] = c->mvs[s].ptab_d[i];
        for (int il = 0; il < nl; il++) {
            if (!mvc[i].wh[il].recr) continue;
            const size_t odn = mvc[i].wh[il].dn_state - K.dn_all, ocs = mvc[i].wh[il].conv_state - K.cs_all;
            for (int s = 0; s < S; s++) {
                kc[i].gdn[il].dn[s] = c->mvs[s].dn[i] + odn;
                kc[i].gdn[il].cs[s] = c->mvs[s].cs[i] + ocs;
                float * r = nullptr;
                CHECK(qz_dmalloc((void **) &r, 2 * ring_par * 4));
                CHECK(hipMemset(r, 0, 2 * ring_par * 4));
                rings.push_back(r);
                kc[i].gdn[il].ring[s] = r;
            }
        }
    }
    int n_rep = 0, par = 0;
    for (int r = 0; r < nr; r++) {
        for (int i = 0; i < QZ_NC; i++) {
            for (int s = 0; s < S; s++) kc[i].M.pos[s] = pos[s];
            for (int il = 0; il < nl; il++)
                for (int s = 0; s < S; s++) { kc[i].gdn[il].n_rep[s] = n_rep; kc[i].gdn[il].par[s] = par; }
        }
        for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); CHECK(hipDeviceSynchronize()); }
        const auto t0 = std::chrono::steady_clock::now();
        round(mvc, kc, toks + (size_t) r * T, c->ds.xtok);
        for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); CHECK(hipDeviceSynchronize()); }
        ms[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(hipSetDevice(qz_dev_of(0)));
        CHECK(hipMemcpy(out + (size_t) r * T, mvc[0].Ah.out_tok, (size_t) T * 4, hipMemcpyDeviceToHost));
        for (int s = 0; s < S; s++) pos[s] += 4;
        n_rep = 4; par ^= 1;
    }
    for (float * p : rings) (void) hipFree(p);
    return 0;
}

static mv8::mvs_card g_mvs8[QZ_NC];
static mv12::mvs_card g_mvs12[QZ_NC];

}  // namespace q35

// these call the arch directly: they go through the scheduler's exclusive() so they never
// run next to the engine thread's request (the scheduler is qz_ctx::sched, arch.h)
extern "C" int qz_mvs_capture(qz_ctx * cx, int s, const int32_t * prompt, int n) {
    q35::q35_ctx * c = dynamic_cast<q35::q35_ctx *>(cx);
    if (!c || s < 0 || s >= 4 || n < 32 || !c->seq.npg) return -1;
    if (c->mvs[s].on) return -2;
    int rc = -3;
    cx->sched.exclusive([&] {
        c->mvs_cap = s;
        qz_stats st = {};
        rc = c->generate(prompt, n, nullptr, 0, 512, nullptr, 0, nullptr, nullptr, &st, nullptr);
        c->mvs_cap = -1;
        if (rc) return;                   // the generate failed: rc as it was
        rc = c->mvs[s].on ? 0 : -3;
    });
    return rc;
}

extern "C" int qz_mvs_info(qz_ctx * cx, int s, int * pos, int * anchor) {
    q35::q35_ctx * c = dynamic_cast<q35::q35_ctx *>(cx);
    if (!c || s < 0 || s >= 4 || !c->mvs[s].on) return -1;
    cx->sched.exclusive([&] { *pos = c->mvs[s].pos; *anchor = c->mvs[s].anchor; });
    return 0;
}

extern "C" void qz_mvs_release(qz_ctx * cx, int s) {
    q35::q35_ctx * c = dynamic_cast<q35::q35_ctx *>(cx);
    if (!c || s < 0 || s >= 4 || !c->mvs[s].on) return;
    cx->sched.exclusive([&] {
        for (int ph : c->mvs[s].pg) if (--c->seq.ref[ph] == 0) c->seq.freel.push_back(ph);
        c->mvs[s].pg.clear();
        c->mvs[s].on = false;
    });
}

extern "C" int qz_mvs_bench(qz_ctx * cx, int S, int nr, const int32_t * toks, int32_t * out, double * ms) {
    using namespace q35;
    q35_ctx * c = dynamic_cast<q35_ctx *>(cx);
    if (!c || !c->ds.on) return -1;
    int rc = -4;
    cx->sched.exclusive([&] {
        if (S == 2) {
            if (g_mvs8[0].gdn.empty())
                for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv8::mvs_alloc(g_mvs8[i], (int) c->ds.mv[i].wh.size()); }
            rc = mvs_bench_t(c, c->ds.mv, g_mvs8, 2, nr, toks, out, ms, mv8::mvs_round, 8, (size_t) mv8::mvs_geo::RING_PAR);
        } else if (S == 3) {
            if (g_mvs12[0].gdn.empty())
                for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv12::mvs_alloc(g_mvs12[i], (int) c->ds.mw[i].wh.size()); }
            rc = mvs_bench_t(c, c->ds.mw, g_mvs12, 3, nr, toks, out, ms, mv12::mvs_round, 12, (size_t) mv12::mvs_geo::RING_PAR);
        }
    });
    return rc;
}

extern "C" int qz_mvs_decode(qz_ctx * cx, int S, int n_new, int32_t * out, double * ms) {
    using namespace q35;
    q35_ctx * c = dynamic_cast<q35_ctx *>(cx);
    if (!c || !c->ds.on || qz_link != QZ_LINK_P2P) return -1;
    int rc = -4;
    cx->sched.exclusive([&] {
        if (S == 2) {
            if (g_mvs8[0].gdn.empty())
                for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv8::mvs_alloc(g_mvs8[i], (int) c->ds.mv[i].wh.size()); }
            rc = mvs_decode_t(c, c->ds.mv, g_mvs8, 2, n_new, out, ms, mv8::mvs_round, (size_t) mv8::mvs_geo::RING_PAR, c->ds.feat8);
        } else if (S == 3) {
            if (g_mvs12[0].gdn.empty())
                for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv12::mvs_alloc(g_mvs12[i], (int) c->ds.mw[i].wh.size()); }
            rc = mvs_decode_t(c, c->ds.mw, g_mvs12, 3, n_new, out, ms, mv12::mvs_round, (size_t) mv12::mvs_geo::RING_PAR, c->ds.feat);
        }
    });
    return rc;
}
