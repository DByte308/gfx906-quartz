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

static void qz_mvs_take(q35_ctx * c, const std::vector<int32_t> & p) {
    qz_engine & e = c->eng;
    qz_seq_store & ss = c->seq;
    q35_ctx::mvs_slot & m = c->mvs[c->mvs_cap];
    const int P = (int) p.size();
    e.sync2();
    m.pos = P - 1; m.anchor = p[P - 1];
    const int trash = e.C[0].pool_pages - 1;
    std::vector<int> tab(QZ_PTAB_MAX, trash * QZ_KV_SUB);
    for (size_t lp = 0; lp < ss.tab.size() && lp < (size_t) QZ_PTAB_MAX; lp++) {
        const int ph = ss.tab[lp];
        if (ph < 0) continue;
        tab[lp] = ph * QZ_KV_SUB;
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

extern "C" int qz_mvs_capture(qz_ctx * cx, int s, const int32_t * prompt, int n) {
    q35::q35_ctx * c = dynamic_cast<q35::q35_ctx *>(cx);
    if (!c || s < 0 || s >= 4 || n < 32 || !c->seq.npg) return -1;
    if (c->mvs[s].on) return -2;
    c->mvs_cap = s;
    qz_stats st = {};
    const int rc = c->generate(prompt, n, nullptr, 0, 512, nullptr, 0, nullptr, nullptr, &st, nullptr);
    c->mvs_cap = -1;
    return rc ? rc : c->mvs[s].on ? 0 : -3;
}

extern "C" int qz_mvs_info(qz_ctx * cx, int s, int * pos, int * anchor) {
    q35::q35_ctx * c = dynamic_cast<q35::q35_ctx *>(cx);
    if (!c || s < 0 || s >= 4 || !c->mvs[s].on) return -1;
    *pos = c->mvs[s].pos; *anchor = c->mvs[s].anchor;
    return 0;
}

extern "C" void qz_mvs_release(qz_ctx * cx, int s) {
    q35::q35_ctx * c = dynamic_cast<q35::q35_ctx *>(cx);
    if (!c || s < 0 || s >= 4 || !c->mvs[s].on) return;
    for (int ph : c->mvs[s].pg) if (--c->seq.ref[ph] == 0) c->seq.freel.push_back(ph);
    c->mvs[s].pg.clear();
    c->mvs[s].on = false;
}

extern "C" int qz_mvs_bench(qz_ctx * cx, int S, int nr, const int32_t * toks, int32_t * out, double * ms) {
    using namespace q35;
    q35_ctx * c = dynamic_cast<q35_ctx *>(cx);
    if (!c || !c->ds.on) return -1;
    if (S == 2) {
        if (g_mvs8[0].gdn.empty())
            for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv8::mvs_alloc(g_mvs8[i], (int) c->ds.mv[i].wh.size()); }
        return mvs_bench_t(c, c->ds.mv, g_mvs8, 2, nr, toks, out, ms, mv8::mvs_round, 8, (size_t) mv8::mvs_geo::RING_PAR);
    }
    if (S == 3) {
        if (g_mvs12[0].gdn.empty())
            for (int i = 0; i < QZ_NC; i++) { CHECK(hipSetDevice(qz_dev_of(i))); mv12::mvs_alloc(g_mvs12[i], (int) c->ds.mw[i].wh.size()); }
        return mvs_bench_t(c, c->ds.mw, g_mvs12, 3, nr, toks, out, ms, mv12::mvs_round, 12, (size_t) mv12::mvs_geo::RING_PAR);
    }
    return -4;
}
