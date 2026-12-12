// M2 bring-up engine (PLAN_QWEN4_ENGINE.md §5): the qwen4exp decode, one token at a time,
// as a chain of the plain kernels in qwen4_ref_kernels.h on both cards. Every replicated
// step (GatedResidual, router, PLE) runs on both cards with the same inputs, so both keep
// the same streams; each block's partial output (TP2 rows or contraction slices,
// qwen4_tp.h) is summed across the cards through a peer copy. Dense attention only:
// QSA equals it up to IDX_TOPK positions, so prompts here stay at most that long.
//
// It writes the tensors llama.cpp's ref_dump writes, by the same names, so check.py
// compares the two (check.py cmp). Entry point qz_qwen4_m2_run, driven by
// scripts/qwen4_ref/m2_run.cpp. Included inside namespace q40, after the kernels.
#pragma once

struct qr_error {};

#define QR_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "qwen4 m2: %s failed: %s (%s:%d)\n", #x, hipGetErrorString(e_), __FILE__, __LINE__); throw qr_error{}; } } while (0)

constexpr int QR_MAXCTX = 4096;

// tensors written as .npy rows, one row per token, under ref_dump's names
struct qr_dump {
    bool on = false;
    bool dflash2_taps = false;
    bool full() const { return on && !dflash2_taps; }
    struct ent { std::vector<int64_t> tail; std::vector<float> f; std::vector<int32_t> i; };
    std::map<std::pair<std::string, int>, ent> m;   // (name, occurrence)
    void addf(const std::string & name, int occ, const float * dev, std::vector<int64_t> tail) {
        if (!on) return;
        size_t n = 1;
        for (int64_t t : tail) n *= (size_t) t;
        ent & e = m[{name, occ}];
        e.tail = tail;
        const size_t o = e.f.size();
        e.f.resize(o + n);
        QR_CHECK(hipMemcpy(e.f.data() + o, dev, n * 4, hipMemcpyDeviceToHost));
    }
    void addh(const std::string & name, int occ, const float * h, std::vector<int64_t> tail) {
        if (!on) return;
        size_t n = 1;
        for (int64_t t : tail) n *= (size_t) t;
        ent & e = m[{name, occ}];
        e.tail = tail;
        e.f.insert(e.f.end(), h, h + n);
    }
    void addi(const std::string & name, int occ, const int * dev, int n) {
        if (!on) return;
        ent & e = m[{name, occ}];
        e.tail = {n};
        const size_t o = e.i.size();
        e.i.resize(o + n);
        QR_CHECK(hipMemcpy(e.i.data() + o, dev, (size_t) n * 4, hipMemcpyDeviceToHost));
    }
    static void npy(const std::string & path, const char * descr, const std::vector<int64_t> & shape, const void * data, size_t nbytes) {
        std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
        for (size_t i = 0; i < shape.size(); i++) h += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
        h += "), }";
        const size_t total = 10 + h.size() + 1;
        h.append((64 - total % 64) % 64, ' ');
        h.push_back('\n');
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "qwen4 m2: cannot write %s\n", path.c_str()); return; }
        const uint16_t hl = (uint16_t) h.size();
        fwrite("\x93NUMPY\x01\x00", 1, 8, f);
        fwrite(&hl, 2, 1, f);
        fwrite(h.data(), 1, h.size(), f);
        fwrite(data, 1, nbytes, f);
        fclose(f);
    }
    void write(const std::string & dir) const {
        for (const auto & [k, e] : m) {
            size_t row = 1;
            for (int64_t t : e.tail) row *= (size_t) t;
            const bool isi = !e.i.empty();
            const size_t n = isi ? e.i.size() : e.f.size();
            std::vector<int64_t> shape = {(int64_t) (n / row)};
            for (int64_t t : e.tail) shape.push_back(t);
            const std::string p = dir + "/" + k.first + "__c0__o" + std::to_string(k.second) + ".npy";
            if (isi) npy(p, "<i4", shape, e.i.data(), n * 4);
            else npy(p, "<f4", shape, e.f.data(), n * 4);
        }
    }
};

struct qr_layer {
    bool recr = true;
    const float * hc_norm[2] = {};
    qw hc_di[2], hc_up[2];
    // GDN
    qw qkvz, ba, ssm_out;
    const float * conv = nullptr, * dt = nullptr, * a = nullptr, * ssm_norm = nullptr;
    // attention
    qw wq, wk, wv, wo;
    const float * qn = nullptr, * kn = nullptr;
    qsa_layer index;
    // MoE
    const float * router = nullptr, * sgw = nullptr;
    qw ge, ue, de, gs, us, ds;
    // PLE
    qw ple_key, ple_value;
    const float * pnk = nullptr, * pnq = nullptr, * pnc = nullptr;
    const __half * pconv = nullptr;
};

constexpr size_t QR_GDN_HIST = (NCONV - 1) * QR_CCHL;
constexpr size_t QR_GDN_STATE = (size_t) QR_HVL * SS * SS;
constexpr size_t QR_PLE_HIST = (NCONV - 1) * NGRAM * HCD;
constexpr size_t QR_STAGE_RECR_MAX = (q4_stage_recr(0) > q4_stage_recr(Q4_PP - 1))
                                   ? (size_t) q4_stage_recr(0) : (size_t) q4_stage_recr(Q4_PP - 1);
constexpr size_t QR_RECURRENT = QR_STAGE_RECR_MAX * (QR_GDN_HIST + QR_GDN_STATE) + QR_PLE_HIST;

struct qr_card {
    int c = 0, dev = -1;
    qz_loader L;
    qr_layer ly[NLA];
    qw out_w, head_down, head_up, mtp_eh, mtp_head_down, mtp_head_up;
    const float * mtp_enorm = nullptr, * mtp_hnorm = nullptr, * mtp_head_norm = nullptr;
    float * mtp_hidden = nullptr;
    const float * head_norm = nullptr;
    const int8_t * emb_v = nullptr; const __half * emb_s = nullptr; int64_t emb_ld = 0;
    const int8_t * ple_v = nullptr; const __half * ple_s = nullptr; int64_t ple_ld = 0;
    // activations
    float * x, * R, * xn, * li, * lo, * inj, * gate, * mixed, * part, * peer, * blk;
    int8_t * aq; float * as;
    float * y, * bav, * conv, * core, * fo;            // GDN
    float * qg, * kr, * vr, * ao;                       // attention
    float * logits_r, * g, * u, * act, * yd, * g2, * u2, * act2, * ys, * sg; int * ids; float * wts;   // MoE
    float * emb, * key, * val, * pgate, * gated, * pnorm, * pconv_out; int * rows;   // PLE
    float * logits;
    // state
    float * gdn_hist[NL] = {}, * gdn_state[NL] = {};
    __half * kc[NLA] = {}, * vc[NLA] = {};
    int8_t * kc_q[NLA] = {}, * vc_q[NLA] = {};
    __half * kc_s[NLA] = {}, * vc_s[NLA] = {};
    float * recurrent = nullptr, * ple_hist = nullptr;
    int pool_pages = 0;            // physical 64-row pages (last page is unmapped sink)
    int * ptab_d = nullptr;        // device page table [n_logical]
    std::vector<int> ptab_h;       // host mirror of ptab_d
};

static qw qr_q8(const qz_loader & L, const std::string & name) {
    const qz_dev_tensor * t = L.get(name.c_str());
    if (!t || t->type != GGML_TYPE_Q8_0) { fprintf(stderr, "qwen4 m2: %s missing or not Q8_0\n", name.c_str()); throw qr_error{}; }
    qw w;
    w.v = (const int8_t *) t->vals; w.s = (const __half *) t->scal;
    w.ldv = t->vstride ? t->vstride : t->ne0;
    w.K = (int) t->ne0; w.N = (int) t->ne1;
    return w;
}
static const void * qr_raw(const qz_loader & L, const std::string & name, ggml_type ty) {
    const qz_dev_tensor * t = L.get(name.c_str());
    if (!t || t->type != ty) { fprintf(stderr, "qwen4 m2: %s missing or not %s\n", name.c_str(), qz_type_name(ty)); abort(); }
    return t->vals;
}
static const float * qr_f32(const qz_loader & L, const std::string & name) { return (const float *) qr_raw(L, name, GGML_TYPE_F32); }

static void free_weights(qz_loader & L) {
    for (qz_dev_tensor & t : L.ts) {
        if (t.shared) continue;
        if (t.host) { if (t.vals) (void) hipHostFree(t.vals); if (t.scal) (void) hipHostFree(t.scal); }
        else        { if (t.vals) (void) qz_dfree(t.vals);    if (t.scal) (void) qz_dfree(t.scal); }
        t.vals = t.scal = nullptr;
    }
}

struct qr_engine {
    hparams hp;
    qr_card C[QZ_NC];
    qr_dump dump;
    std::vector<int32_t> toks;   // the sequence so far, for the PLE n-gram rows
    int nvl = 0;                 // vocabulary rows per card
    int capacity = QR_MAXCTX;
    bool sparse_attention = false;
    bool use_mtp = false;
    bool kv_q8 = false;

    struct allocation {
        int device;
        void * ptr = nullptr;
        bool mailbox = false;
    };
    std::vector<allocation> allocations;

    ~qr_engine() {
        for (auto & card : C) {
            if (card.dev >= 0 && hipSetDevice(card.dev) == hipSuccess)
                (void) hipDeviceSynchronize();
        }
        for (const auto & a : allocations) {
            if (!a.ptr || hipSetDevice(a.device) != hipSuccess) continue;
            if (a.mailbox) (void) qz_xfree(a.ptr);
            else (void) hipFree(a.ptr);
        }
        for (int c = QZ_NC - 1; c >= 0; --c) {
            if (C[c].dev >= 0 && hipSetDevice(C[c].dev) == hipSuccess)
                free_weights(C[c].L);
        }
    }

    template <class T> T * alloc(size_t count, bool zero = true) {
        int dev;
        QR_CHECK(hipGetDevice(&dev));
        allocations.push_back({dev});
        void * & p = allocations.back().ptr;
        QR_CHECK(hipMalloc(&p, count * sizeof(T)));
        if (zero) QR_CHECK(hipMemset(p, 0, count * sizeof(T)));
        return static_cast<T *>(p);
    }

    template <class T> T * mailbox(size_t bytes, int c, const char * name) {
        allocations.push_back({C[c].dev, nullptr, true});
        void * & p = allocations.back().ptr;
        QR_CHECK(qz_xalloc(&p, bytes, c, name));
        return static_cast<T *>(p);
    }

    static int nb(int n) { return (n + QR_TPB - 1) / QR_TPB; }
    void on(int c) { QR_CHECK(hipSetDevice(C[c].dev)); }

    bool load(const char * model, const qz_gguf & g) {
        kv_q8 = q40_kv_q8_enabled();
        if (kv_q8) fprintf(stderr, "qwen4: Q8_0 block-32 KV cache enabled (272 B/row vs 512 B/row fp16)\n");
        std::vector<qz_load_target> targets;
        for (int c = 0; c < QZ_NC; c++) {
            qr_card & K = C[c];
            K.c = c; K.dev = qz_dev_of(c);
            q40_hooks(K.L, c);
            targets.push_back({&K.L, K.dev, c});
        }
        if (!qz_load_weights(model, g, targets)) return false;
        for (int c = 1; c < QZ_NC; c++)
            for (const char * h : {"token_embd.weight", "per_layer_token_embd.weight"})
                if (!qz_host_share(C[c].L, C[0].L, h)) { fprintf(stderr, "qwen4 m2: card %d: no host copy of %s\n", c, h); return false; }
        fprintf(stderr, "qwen4 m2: weights loaded across %d cards in %.1f s\n", QZ_NC, C[0].L.load_seconds);
        if (!qz_peer_enable()) return false;
        for (int c = 0; c < QZ_NC; c++) {
            qr_card & K = C[c];
            on(c);
            const qz_loader & L = K.L;
            // Keep the recurrent data contiguous so a prefix checkpoint takes one
            // copy per card. The layer kernels still use their individual views.
            K.recurrent = alloc<float>(QR_RECURRENT);
            float * recurrent = K.recurrent;
            const int n_logical = (capacity + 63) / 64;
            K.pool_pages = n_logical + 1;   // +1 unmapped sink page
            const size_t pool_rows = (size_t) K.pool_pages * 64;
            K.ptab_h.resize(n_logical);
            for (int p = 0; p < n_logical; ++p) K.ptab_h[p] = p;
            K.ptab_d = alloc<int>(n_logical, false);
            QR_CHECK(hipMemcpy(K.ptab_d, K.ptab_h.data(), (size_t) n_logical * sizeof(int), hipMemcpyHostToDevice));
            auto bn = [](int il, const char * s) { return "blk." + std::to_string(il) + "." + s; };
            for (int il = 0; il < (use_mtp ? NLA : NL); il++) {
                if (!q4_owns_layer(c, il)) continue;
                qr_layer & l = K.ly[il];
                l.recr = is_attn(il) ? false : true;
                const char * br[2] = {"attn", "ffn"};
                for (int b = 0; b < 2; b++) {
                    l.hc_norm[b] = qr_f32(L, bn(il, (std::string("hc_") + br[b] + "_norm.weight").c_str()));
                    l.hc_di[b] = qr_q8(L, bn(il, (std::string("hc_") + br[b] + "_down_inject.weight").c_str()));
                    l.hc_up[b] = qr_q8(L, bn(il, (std::string("hc_") + br[b] + "_up.weight").c_str()));
                }
                if (l.recr) {
                    l.qkvz = qr_q8(L, bn(il, "attn_qkv_gate.weight"));
                    l.ba = qr_q8(L, bn(il, "ssm_beta_alpha.weight"));
                    l.ssm_out = qr_q8(L, bn(il, "ssm_out.weight"));
                    l.conv = qr_f32(L, bn(il, "ssm_conv1d.weight"));
                    l.dt = qr_f32(L, bn(il, "ssm_dt.bias"));
                    l.a = qr_f32(L, bn(il, "ssm_a"));
                    l.ssm_norm = qr_f32(L, bn(il, "ssm_norm.weight"));
                    K.gdn_hist[il] = recurrent;
                    recurrent += QR_GDN_HIST;
                    K.gdn_state[il] = recurrent;
                    recurrent += QR_GDN_STATE;
                } else {
                    l.wq = qr_q8(L, bn(il, "attn_q.weight"));
                    l.wk = qr_q8(L, bn(il, "attn_k.weight"));
                    l.wv = qr_q8(L, bn(il, "attn_v.weight"));
                    l.wo = qr_q8(L, bn(il, "attn_output.weight"));
                    l.qn = qr_f32(L, bn(il, "attn_q_norm.weight"));
                    l.kn = qr_f32(L, bn(il, "attn_k_norm.weight"));
                    if (kv_q8) {
                        K.kc_q[il] = alloc<int8_t>(pool_rows * HD);
                        K.kc_s[il] = alloc<__half>(pool_rows * (HD / 32));
                        K.vc_q[il] = alloc<int8_t>(pool_rows * HD);
                        K.vc_s[il] = alloc<__half>(pool_rows * (HD / 32));
                    } else {
                        K.kc[il] = alloc<__half>(pool_rows * HD);
                        K.vc[il] = alloc<__half>(pool_rows * HD);
                    }
                    if (sparse_attention) {
                        auto weight = [&](const char * name, int rows, const uint16_t *& raw_out) {
                            const int n = rows * D;
                            const auto * src = static_cast<const uint16_t *>(qr_raw(L, bn(il, name), GGML_TYPE_BF16));
                            raw_out = src;
                            float * dst = alloc<float>(n, false);
                            qsa_bf16_to_float<<<nb(n), QR_TPB>>>(src, dst, n);
                            QR_CHECK(hipGetLastError());
                            return dst;
                        };
                        l.index.wq = weight("indexer.q_proj.weight", NIDX * IDXD, l.index.wq_bf16);
                        l.index.wk = weight("indexer.k_proj.weight", IDXD, l.index.wk_bf16);
                        l.index.qnorm = qr_f32(L, bn(il, "indexer.q_norm.weight"));
                        l.index.knorm = qr_f32(L, bn(il, "indexer.k_norm.weight"));
                        l.index.raw = alloc<__half>(pool_rows * IDXD, false);
                        l.index.pooled = alloc<__half>((pool_rows / CRATIO) * IDXD, false);
                    }
                }
                l.router = qr_f32(L, bn(il, "ffn_gate_inp.weight"));
                l.sgw = qr_f32(L, bn(il, "ffn_gate_inp_shexp.weight"));
                l.ge = qr_q8(L, bn(il, "ffn_gate_exps.weight"));
                l.ue = qr_q8(L, bn(il, "ffn_up_exps.weight"));
                l.de = qr_q8(L, bn(il, "ffn_down_exps.weight"));
                l.gs = qr_q8(L, bn(il, "ffn_gate_shexp.weight"));
                l.us = qr_q8(L, bn(il, "ffn_up_shexp.weight"));
                l.ds = qr_q8(L, bn(il, "ffn_down_shexp.weight"));
                if (il == PLE_LAYER) {
                    l.ple_key = qr_q8(L, bn(il, "ple_key.weight"));
                    l.ple_value = qr_q8(L, bn(il, "ple_value.weight"));
                    l.pnk = qr_f32(L, bn(il, "ple_norm_key.weight"));
                    l.pnq = qr_f32(L, bn(il, "ple_norm_query.weight"));
                    l.pnc = qr_f32(L, bn(il, "ple_norm_conv.weight"));
                    l.pconv = (const __half *) qr_raw(L, bn(il, "ple_conv1d.weight"), GGML_TYPE_F16);
                }
            }
            if (q4_owns_head(c)) {
                K.out_w = qr_q8(L, "output.weight");
                K.head_down = qr_q8(L, "output_hc_down.weight");
                K.head_up = qr_q8(L, "output_hc_up.weight");
                K.head_norm = qr_f32(L, "output_hc_norm.weight");
                if (use_mtp) {
                    K.mtp_eh = qr_q8(L, bn(MTP, "nextn.eh_proj.weight"));
                    K.mtp_enorm = qr_f32(L, bn(MTP, "nextn.enorm.weight"));
                    K.mtp_hnorm = qr_f32(L, bn(MTP, "nextn.hnorm.weight"));
                    K.mtp_head_norm = qr_f32(L, bn(MTP, "nextn.hc_head_norm.weight"));
                    K.mtp_head_down = qr_q8(L, bn(MTP, "nextn.hc_head_down.weight"));
                    K.mtp_head_up = qr_q8(L, bn(MTP, "nextn.hc_head_up.weight"));
                }
                nvl = K.out_w.N;
            }
            if (use_mtp) K.mtp_hidden = alloc<float>(HCD);
            const qw e = qr_q8(L, "token_embd.weight");
            K.emb_v = e.v; K.emb_s = e.s; K.emb_ld = e.ldv;
            const qw p = qr_q8(L, "per_layer_token_embd.weight");
            K.ple_v = p.v; K.ple_s = p.s; K.ple_ld = p.ldv;
            // shapes the kernels assume
            const int lb = q4_layer_begin(c), le = q4_layer_end(c);
            int lr = lb, la = lb;
            while (lr < le && !K.ly[lr].recr) ++lr;
            while (la < le &&  K.ly[la].recr) ++la;
            const qr_layer & l0 = K.ly[lr];
            if (l0.qkvz.N != QR_CCHL + QR_HVL * SS || l0.ge.N != NE * FFE / Q4_TP || l0.de.K != FFE / Q4_TP || l0.de.N != NE * D || l0.ssm_out.K != QR_HVL * SS
                || K.ly[la].wq.N != QR_HQL * 2 * HD || K.ly[la].wo.K != QR_HQL * HD) {
                fprintf(stderr, "qwen4 m2: card %d slice shapes: qkvz %d ge %d de %dx%d ssm_out K %d wq %d wo K %d\n", c,
                        l0.qkvz.N, l0.ge.N, l0.de.K, l0.de.N, l0.ssm_out.K, K.ly[la].wq.N, K.ly[la].wo.K);
                return false;
            }
            // activations
            K.x = alloc<float>(D); K.R = alloc<float>(HCD); K.xn = alloc<float>(HCD); K.li = alloc<float>(HCR + HC); K.lo = alloc<float>(HCR);
            K.inj = alloc<float>(HC); K.gate = alloc<float>(HCD); K.mixed = alloc<float>(D); K.part = alloc<float>(D); K.peer = alloc<float>(D); K.blk = alloc<float>(D);
            K.aq = alloc<int8_t>(HCD, false); K.as = alloc<float>(HCD / 32);
            K.y = alloc<float>(l0.qkvz.N); K.bav = alloc<float>(2 * QR_HVL); K.conv = alloc<float>(QR_CCHL); K.core = alloc<float>(QR_HVL * SS); K.fo = alloc<float>(QR_HVL * SS);
            K.qg = alloc<float>(QR_HQL * 2 * HD); K.kr = alloc<float>(HD); K.vr = alloc<float>(HD); K.ao = alloc<float>(QR_HQL * HD);
            K.logits_r = alloc<float>(NE); K.g = alloc<float>(NE_USED * FFE / Q4_TP); K.u = alloc<float>(NE_USED * FFE / Q4_TP); K.act = alloc<float>(NE_USED * FFE / Q4_TP);
            K.yd = alloc<float>((size_t) NE_USED * D); K.g2 = alloc<float>(FFS / Q4_TP); K.u2 = alloc<float>(FFS / Q4_TP); K.act2 = alloc<float>(FFS / Q4_TP);
            K.ys = alloc<float>(D); K.sg = alloc<float>(1); K.wts = alloc<float>(NE_USED);
            K.ids = alloc<int>(NE_USED, false);
            K.emb = alloc<float>(PLE_HEADS * PLE_DIM); K.key = alloc<float>(HCD); K.val = alloc<float>(D); K.pgate = alloc<float>(HC);
            K.gated = alloc<float>(HCD); K.pnorm = alloc<float>(HCD); K.pconv_out = alloc<float>(HCD);
            K.rows = alloc<int>(PLE_HEADS, false);
            K.ple_hist = recurrent;
            if (q4_owns_head(c)) K.logits = alloc<float>(nvl);
        }
        return true;
    }

    // ---- per-card pieces (the current device is card c)
    void quant(qr_card & K, const float * x, int n) {
        qr_quant<<<(n / 32 + QR_TPB - 1) / QR_TPB, QR_TPB>>>(x, n, K.aq, K.as);
    }
    void gemv(qr_card & K, const qw & W, float * y, int nout, float scale = 1.f, const int * ids = nullptr, int nper = 0, int a_stride = 0) {
        qr_gemv<<<(nout + 3) / 4, QR_TPB>>>(W, K.aq, K.as, y, nout, ids, nper, a_stride, scale);
    }
    // GatedResidual mix of R: xn, inject, mixed. W_di null: the head mixer (down only)
    void mix(qr_card & K, const float * nw, const qw & di, const qw & up, bool has_inj) {
        qr_rms<<<HC, QR_TPB>>>(K.R, nw, K.xn, D, hp.eps);
        quant(K, K.xn, HCD);
        gemv(K, di, K.li, di.N);
        qr_hc_lo<<<nb(HCR + HC), QR_TPB>>>(K.li, 1.f / HC, HCR, K.lo, K.inj, has_inj ? HC : 0);
        quant(K, K.lo, HCR);
        gemv(K, up, K.gate, HCD);
        qr_hc_mixed<<<nb(D), QR_TPB>>>(K.xn, K.gate, K.mixed);
    }
    void gdn(qr_card & K, int il) {
        const qr_layer & l = K.ly[il];
        quant(K, K.mixed, D);
        gemv(K, l.qkvz, K.y, l.qkvz.N);
        gemv(K, l.ba, K.bav, 2 * QR_HVL);
        qr_gdn_conv<<<nb(QR_CCHL), QR_TPB>>>(K.y, K.gdn_hist[il], l.conv, K.conv);
        qr_gdn_step<<<QR_HVL, SS>>>(K.conv, K.y + QR_CCHL, K.bav, l.dt, l.a, l.ssm_norm, K.gdn_state[il], hp.eps, K.core, K.fo);
        quant(K, K.fo, QR_HVL * SS);
        gemv(K, l.ssm_out, K.part, D);
    }
    void attn(qr_card & K, int il, int pos) {
        const qr_layer & l = K.ly[il];
        quant(K, K.mixed, D);
        gemv(K, l.wq, K.qg, l.wq.N);
        gemv(K, l.wk, K.kr, HD);
        gemv(K, l.wv, K.vr, HD);
        if (kv_q8) {
            qr_attn_prep_q8<<<QR_HQL + 1, HD>>>(K.qg, K.kr, K.vr, l.qn, l.kn, K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il], pos, hp.rope_base, hp.eps);
            qr_attn_q8<<<QR_HQL, HD, (size_t) (pos + 1) * 4>>>(K.qg, K.kc_q[il], K.kc_s[il], K.vc_q[il], K.vc_s[il], pos, K.ao);
        } else {
            qr_attn_prep<<<QR_HQL + 1, HD>>>(K.qg, K.kr, K.vr, l.qn, l.kn, K.kc[il], K.vc[il], pos, hp.rope_base, hp.eps);
            qr_attn<<<QR_HQL, HD, (size_t) (pos + 1) * 4>>>(K.qg, K.kc[il], K.vc[il], pos, K.ao);
        }
        quant(K, K.ao, QR_HQL * HD);
        gemv(K, l.wo, K.part, D);
    }
    void ffn(qr_card & K, int il) {
        const qr_layer & l = K.ly[il];
        constexpr int FL = FFE / 2, FSL = FFS / 2;
        qr_gemv_f32<<<NE / 4, QR_TPB>>>(l.router, K.mixed, K.logits_r, NE, D);
        qr_moe_pick<<<1, NE>>>(K.logits_r, K.ids, K.wts, hp.expert_scale);
        quant(K, K.mixed, D);
        gemv(K, l.ge, K.g, NE_USED * FL, 1.f, K.ids, FL, 0);
        gemv(K, l.ue, K.u, NE_USED * FL, 1.f, K.ids, FL, 0);
        gemv(K, l.gs, K.g2, FSL);
        gemv(K, l.us, K.u2, FSL);
        qr_swiglu<<<nb(NE_USED * FL), QR_TPB>>>(K.g, K.u, K.act, NE_USED * FL);
        quant(K, K.act, NE_USED * FL);
        gemv(K, l.de, K.yd, NE_USED * D, 1.f, K.ids, D, FL);
        qr_moe_sum<<<nb(D), QR_TPB>>>(K.yd, K.wts, K.part);
        qr_swiglu<<<nb(FSL), QR_TPB>>>(K.g2, K.u2, K.act2, FSL);
        quant(K, K.act2, FSL);
        gemv(K, l.ds, K.ys, D);
        qr_shexp_add<<<1, QR_TPB>>>(l.sgw, K.mixed, K.ys, K.part, K.sg);
    }
    void ple(qr_card & K, int pos, const int * rows_h) {
        const qr_layer & l = K.ly[PLE_LAYER];
        QR_CHECK(hipMemcpy(K.rows, rows_h, PLE_HEADS * sizeof(int), hipMemcpyHostToDevice));
        qr_ple_gather<<<PLE_HEADS, PLE_DIM>>>(K.ple_v, K.ple_s, K.ple_ld, K.rows, K.emb);
        quant(K, K.emb, PLE_HEADS * PLE_DIM);
        gemv(K, l.ple_key, K.key, HCD);
        gemv(K, l.ple_value, K.val, D);
        qr_ple_gate<<<HC, QR_TPB>>>(K.key, K.R, l.pnk, l.pnq, K.val, hp.eps, K.pgate, K.gated);
        qr_rms<<<HC, QR_TPB>>>(K.gated, l.pnc, K.pnorm, D, hp.eps);
        qr_ple_conv<<<nb(HCD), QR_TPB>>>(K.pnorm, K.ple_hist, l.pconv, K.gated, K.R, K.pconv_out, pos);
    }

    // the cards' partials summed into blk on both: each card adds the other's copy
    void allreduce() {
        for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipDeviceSynchronize()); }
        QR_CHECK(hipMemcpyPeer(C[1].peer, C[1].dev, C[0].part, C[0].dev, D * 4));
        QR_CHECK(hipMemcpyPeer(C[0].peer, C[0].dev, C[1].part, C[1].dev, D * 4));
        for (int c = 0; c < 2; c++) {
            on(c);
            QR_CHECK(hipMemcpy(C[c].blk, C[c].part, D * 4, hipMemcpyDeviceToDevice));
            qr_add<<<nb(D), QR_TPB>>>(C[c].blk, C[c].peer, D);
        }
    }

    static std::string nm(const char * s, int il) { return il < 0 ? std::string(s) : std::string(s) + "-" + std::to_string(il); }
    void dump_mix(int il, int occ, bool inj) {
        qr_card & K = C[0];
        dump.addf(nm("hc_norm", il), occ, K.xn, {HCD});
        dump.addf(nm("hc_lo", il), occ, K.lo, {HCR});
        if (inj) dump.addf(nm("hc_inject", il), occ, K.inj, {HC});
        dump.addf(nm("hc_gate", il), occ, K.gate, {HCD});
        dump.addf(nm("hc_mixed", il), occ, K.mixed, {D});
    }

    // one token at position pos; returns the greedy next token. The logits of the last
    // call stay in last_logits.
    std::vector<float> last_logits;
    // the prompt token by token; an engine with a prefill hides this
    template <class Self = qr_engine> int run_prompt_as(const int32_t * prompt, int n) {
        int next = -1;
        for (int i = 0; i < n; i++) next = static_cast<Self *>(this)->step(prompt[i], i);
        return next;
    }
    int run_prompt(const int32_t * prompt, int n) { return run_prompt_as<qr_engine>(prompt, n); }
    // the last step's logits into last_logits (step() already keeps them here)
    void fetch_logits() {}
    int step(int tok, int pos) {
        toks.push_back(tok);
        int rows_h[PLE_HEADS];
        {
            const int n = (int) toks.size();
            q40_ple_rows(tok, n >= 2 ? toks[n - 2] : -1, n >= 3 ? toks[n - 3] : -1, hp, rows_h);
        }
        for (int c = 0; c < 2; c++) { on(c); qr_embed<<<1, QR_TPB>>>(C[c].emb_v, C[c].emb_s, C[c].emb_ld, tok, C[c].x, C[c].R); }
        for (int il = 0; il < NL; il++) {
            if (il == PLE_LAYER) {
                for (int c = 0; c < 2; c++) { on(c); ple(C[c], pos, rows_h); }
                on(0);
                dump.addf("ple_embd", 0, C[0].emb, {PLE_HEADS * PLE_DIM});
                dump.addf(nm("ple_gate", il), 0, C[0].pgate, {HC, 1});
                dump.addf(nm("ple_gated_value", il), 0, C[0].gated, {HC, D});
                dump.addf(nm("ple_conv_out", il), 0, C[0].pconv_out, {HC, D});
            }
            const qr_layer & l = C[0].ly[il];
            for (int c = 0; c < 2; c++) { on(c); mix(C[c], C[c].ly[il].hc_norm[0], C[c].ly[il].hc_di[0], C[c].ly[il].hc_up[0], true); }
            on(0); dump_mix(il, 0, true);
            for (int c = 0; c < 2; c++) { on(c); if (l.recr) gdn(C[c], il); else attn(C[c], il, pos); }
            allreduce();
            on(0); dump.addf(nm(l.recr ? "linear_attn_out" : "attn_output", il), 0, C[0].blk, {D});
            for (int c = 0; c < 2; c++) { on(c); qr_hc_combine<<<nb(HCD), QR_TPB>>>(C[c].R, C[c].inj, C[c].blk); }
            on(0); dump.addf(nm("hc_combine", il), 0, C[0].R, {HC, D});
            for (int c = 0; c < 2; c++) { on(c); mix(C[c], C[c].ly[il].hc_norm[1], C[c].ly[il].hc_di[1], C[c].ly[il].hc_up[1], true); }
            on(0); dump_mix(il, 1, true);
            for (int c = 0; c < 2; c++) { on(c); ffn(C[c], il); }
            on(0); dump.addi(nm("ffn_moe_topk", il), 0, C[0].ids, NE_USED);
            allreduce();
            on(0); dump.addf(nm("ffn_out", il), 0, C[0].blk, {D});
            for (int c = 0; c < 2; c++) { on(c); qr_hc_combine<<<nb(HCD), QR_TPB>>>(C[c].R, C[c].inj, C[c].blk); }
            on(0); dump.addf(nm("l_last", il), 0, C[0].R, {HC, D});
        }
        // the head mixer (mix-only, it is the output norm), then the vocabulary halves
        for (int c = 0; c < 2; c++) {
            on(c);
            mix(C[c], C[c].head_norm, C[c].head_down, C[c].head_up, false);
            quant(C[c], C[c].mixed, D);
            gemv(C[c], C[c].out_w, C[c].logits, nvl);
        }
        on(0); dump_mix(-1, 0, false);
        dump.addf("result_norm", 0, C[0].mixed, {D});
        last_logits.resize((size_t) 2 * nvl);
        for (int c = 0; c < 2; c++) { on(c); QR_CHECK(hipMemcpy(last_logits.data() + (size_t) c * nvl, C[c].logits, (size_t) nvl * 4, hipMemcpyDeviceToHost)); }
        dump.addh("result_output", 0, last_logits.data(), {2 * (int64_t) nvl});
        int best = 0;
        for (int v = 1; v < 2 * nvl; v++) if (last_logits[v] > last_logits[best]) best = v;
        return best;
    }
};

// M2's driver: the prompt one token at a time (dumping every token's tensors into
// dump_dir when given), then n_gen greedy tokens. Returns the number generated, -1 on
// failure. Stops at an EOS / EOG id of the GGUF.
template <class E> static int qr_drive(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir, const char * tag) try {
    if (qz_dev_select()) return -1;
    qz_gguf g;
    if (!g.open(model)) { fprintf(stderr, "qwen4 %s: cannot open %s\n", tag, model); return -1; }
    auto E_ = std::make_unique<E>();
    if (!parse(g, E_->hp) || !check_tensors(g)) return -1;
    constexpr int limit = std::is_same_v<E, qr_engine> ? QR_MAXCTX : QSA_MAXCTX;
    if (n < 1 || n > limit || n_gen < 0 || n_gen > limit - n) {
        fprintf(stderr, "qwen4 %s: prompt and generation exceed the runner context %d\n", tag, limit);
        return -1;
    }
    E_->capacity = n + n_gen;
    if (!E_->load(model, g)) return -1;
    E_->dump.on = dump_dir != nullptr && !getenv("QWEN4_NODUMP");
    const auto t0 = std::chrono::steady_clock::now();
    int next = E_->run_prompt(prompt, n);
    if (next < 0) return -1;
    if (dump_dir) E_->fetch_logits();
    const auto t1 = std::chrono::steady_clock::now();
    const double tp = std::chrono::duration<double>(t1 - t0).count();
    if (dump_dir) {
        if (E_->dump.on) E_->dump.write(dump_dir);
        qr_dump::npy(std::string(dump_dir) + "/logits_last.npy", "<f4", {(int64_t) E_->last_logits.size()}, E_->last_logits.data(), E_->last_logits.size() * 4);
        E_->dump.on = false;
    }
    const auto t2 = std::chrono::steady_clock::now();
    int k = 0;
    for (; k < n_gen; k++) {
        gen[k] = next;
        if (next == E_->hp.eos || next == E_->hp.ple_eos) { k++; break; }
        if (k + 1 < n_gen) next = E_->step(next, n + k);
    }
    const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
    fprintf(stderr, "qwen4 %s: %d prompt tokens in %.2f s (%.1f tok/s), %d generated in %.2f s (%.1f tok/s)\n", tag, n, tp, n / tp,
            k, tg, k > 1 ? (k - 1) / tg : 0.0);
    return k;
} catch (const qr_error &) {
    return -1;
}

extern "C" int qz_qwen4_m2_run(const char * model, const int32_t * prompt, int n, int n_gen, int32_t * gen, const char * dump_dir) {
    return qr_drive<qr_engine>(model, prompt, n, n_gen, gen, dump_dir, "m2");
}
