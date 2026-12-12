// Qwen4-35B-A3B (qwen4exp): the TP2 text engine and its GGUF shape probe.
#include "qwen4_prelude.h"

#include "core/batch.h"
#include "core/spec_accept.h"
#include "core/switch.h"
#include "qwen4_dflash2_context_kernels.h"
#include "qwen4_dflash2.h"
#include "qwen4_dflash2_kv_ring.h"
#include "qwen4_dflash2_taps.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <string_view>
#include <thread>

namespace q40 {

#include "qwen4_hparams.h"
#include "qwen4_tp.h"
#include "qwen4_preflight.h"
#include "qwen4_ple.h"
#include "qwen4_ref_kernels.h"
#include "qwen4_qsa.h"
#include "qwen4_ref.h"
#include "qwen4_dflash2_cache.h"
#include "qwen4_engine.h"
#include "qwen4_prefill.h"

// Keyed sampling (core/sampler.h), on by default (QZ_Q4_KEYED=0: the RNG sampler and
// speculative sampling): a sampled stream's token at index i depends only on its seed,
// i and the row's logits, so it is the same solo, in a batch, with any drafts and on a
// retry. Drafts are picked with the same noise and accepted when equal to the pick.
static inline bool q4_keyed() { static const bool on = qz_env_int("QZ_Q4_KEYED", 1) != 0; return on; }
// the drafter's drafts re-picked from its q with the target's noise: draft k is the
// token at index idx0 + k (rows the drafter gave no candidates keep their draft)
static inline void q4_keyed_drafts(uint32_t seed, int64_t idx0, const df_draft_dist & d, int * draft, int n) {
    for (int k = 0; k < n && k < DFF_P; ++k)
        if (d.n[k] > 0) draft[k] = qz_keyed_pick(seed, idx0 + k, d.ids + k * DFF_TOP, d.q + k * DFF_TOP, d.n[k]);
}

// The tensor families of the qwen4exp GGUF, as pinned by llama.cpp's MODEL_TENSORS
// (merged #33626, gguf-py constants.py). Matched loosely over layer-name suffixes so a
// first file can be told at a glance: the Qwen4 additions first, then the qwen35
// backbone. Specific before general. The GDN input projections are `attn_*`-named —
// `attn_qkv`, `attn_gate` or the merged `attn_qkv_gate` (the #33626 merge pairs) live on
// the linear-attention layers, so they must be claimed before the attention row; the
// full-attention layers carry `attn_q` holding [q|gate] interleaved per head, not a
// separate gate. Top-level GR (output_hc_norm/down/up) and PLE (per_layer_token_embd)
// print under top-level with a tag.
static const char * const FAMILIES[][2] = {
    {"hc_",     "GatedResidual / hyper-connection (new, phase 2)"},
    {"indexer", "QSA indexer (new, phase 3)"},
    {"ple",     "per-layer embedding (MoE only, dense must not have it)"},
    {"exps",    "MoE experts (MoE only, dense must not have it)"},
    {"gate_inp", "MoE router (MoE only, dense must not have it)"},
    {"shexp",   "MoE shared expert (MoE only, dense must not have it)"},
    {"attn_qkv", "GDN input qkv (linear layers; attn_qkv_gate if merged)"},
    {"attn_gate", "GDN input z / output gate (linear layers, split form)"},
    {"attn_",   "full attention (attn_q holds [q|gate] interleaved per head)"},
    {"ssm_",    "gated delta net (backbone, qwen35 has it)"},
    {"ffn_",    "dense FFN (dense Qwen4's own path, #33626)"},
};
// top-level names worth a tag next to the bare print
static const char * const TOP_TAGS[][2] = {
    {"output_hc_",  "final GR mixer (mix-only, replaces output_norm)"},
    {"per_layer_token_embd", "PLE n-gram table (MoE only)"},
};
static const char NEXTN_FAM[]    = "MTP block (nextn, reuse from qwen35)";
static const char OTHER_FAM[]   = "unmatched (no known family yet)";

static const char * type_name(gguf_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8: return "u8";       case GGUF_TYPE_INT8: return "i8";
        case GGUF_TYPE_UINT16: return "u16";    case GGUF_TYPE_INT16: return "i16";
        case GGUF_TYPE_UINT32: return "u32";    case GGUF_TYPE_INT32: return "i32";
        case GGUF_TYPE_UINT64: return "u64";    case GGUF_TYPE_INT64: return "i64";
        case GGUF_TYPE_FLOAT32: return "f32";   case GGUF_TYPE_FLOAT64: return "f64";
        case GGUF_TYPE_BOOL: return "bool";     case GGUF_TYPE_STRING: return "str";
        case GGUF_TYPE_ARRAY: return "array";   default: return "?";
    }
}

// One scalar value out of a kv, or [n x type] {first values...} for arrays: the layer
// layout (compress_ratios, recurrent_layers, ple hash constants) lives in small arrays
// phase 2 parses, so print their heads, not just their shapes. Strings live in strs,
// scalars pack their bytes into data (gguf_get_arr_n's counting).
static std::string kv_value(const gguf_kv & kv, size_t max_elems = 24) {
    char buf[96];
    const uint8_t * d = kv.data.data();
    switch (kv.type) {
        case GGUF_TYPE_STRING:  return kv.strs.empty() ? std::string() : kv.strs[0];
        case GGUF_TYPE_ARRAY: {
            const size_t sz = gguf_scalar_size(kv.arr_type);
            const size_t n = kv.arr_type == GGUF_TYPE_STRING ? kv.strs.size()
                                                            : (sz ? kv.data.size() / sz : 0);
            std::string out = "[" + std::to_string(n) + " x " + type_name(kv.arr_type) + "]";
            const size_t show = n < max_elems ? n : max_elems;
            if (show) out += " {";
            for (size_t i = 0; i < show; i++) {
                if (i) out += ", ";
                if (kv.arr_type == GGUF_TYPE_STRING) { out += kv.strs[i]; continue; }
                const uint8_t * e = d + i * sz;
                switch (kv.arr_type) {
                    case GGUF_TYPE_UINT32:  snprintf(buf, sizeof(buf), "%u", *(const uint32_t *) (const void *) e); out += buf; break;
                    case GGUF_TYPE_INT32:   snprintf(buf, sizeof(buf), "%d", *(const int32_t *) (const void *) e); out += buf; break;
                    case GGUF_TYPE_FLOAT32: snprintf(buf, sizeof(buf), "%g", *(const float *) (const void *) e); out += buf; break;
                    case GGUF_TYPE_BOOL:    out += e[0] ? "true" : "false"; break;
                    case GGUF_TYPE_UINT64:  snprintf(buf, sizeof(buf), "%llu", (unsigned long long) *(const uint64_t *) (const void *) e); out += buf; break;
                    case GGUF_TYPE_INT64:   snprintf(buf, sizeof(buf), "%lld", (long long) *(const int64_t *) (const void *) e); out += buf; break;
                    default: out += "?"; break;
                }
            }
            if (show) out += n > show ? ", ...}" : "}";
            return out;
        }
        case GGUF_TYPE_BOOL:    return d && d[0] ? "true" : "false";
        case GGUF_TYPE_FLOAT32: snprintf(buf, sizeof(buf), "%g", *(const float *) (const void *) d); return buf;
        case GGUF_TYPE_FLOAT64: snprintf(buf, sizeof(buf), "%g", *(const double *) (const void *) d); return buf;
        case GGUF_TYPE_UINT8:   snprintf(buf, sizeof(buf), "%u", d ? d[0] : 0); return buf;
        case GGUF_TYPE_INT8:    snprintf(buf, sizeof(buf), "%d", d ? (int) (int8_t) d[0] : 0); return buf;
        case GGUF_TYPE_UINT16:  snprintf(buf, sizeof(buf), "%u", d ? *(const uint16_t *) (const void *) d : 0); return buf;
        case GGUF_TYPE_INT16:   snprintf(buf, sizeof(buf), "%d", d ? (int) *(const int16_t *) (const void *) d : 0); return buf;
        case GGUF_TYPE_UINT32:  snprintf(buf, sizeof(buf), "%u", d ? *(const uint32_t *) (const void *) d : 0); return buf;
        case GGUF_TYPE_INT32:   snprintf(buf, sizeof(buf), "%d", d ? *(const int32_t *) (const void *) d : 0); return buf;
        case GGUF_TYPE_UINT64:  snprintf(buf, sizeof(buf), "%llu", d ? (unsigned long long) *(const uint64_t *) (const void *) d : 0ULL); return buf;
        case GGUF_TYPE_INT64:   snprintf(buf, sizeof(buf), "%lld", d ? (long long) *(const int64_t *) (const void *) d : 0LL); return buf;
        default: return "?";
    }
}

// The layer index out of a name this code has not validated: strtol saturates instead of
// atoi's undefined behaviour on overflow.
static int layer_index(const char * s) {
    const long v = strtol(s, nullptr, 10);
    return v > INT_MAX ? INT_MAX : (int) v;
}

// What a first Qwen4 GGUF carries: every qwen4exp.* key, and the per-suffix set of layer
// tensors with a sample shape each, grouped by the family table above. Refuses after.
// The MTP block is whatever carries the nextn marker: qwen35's convention is
// blk.<n>.nextn.<suffix> (qwen35_hparams.cpp classifies by the suffix), so that comes
// first; a top-level nextn.<n>. form is kept as a fallback in case llama.cpp moves it.
// A split GGUF arrives joined: qz_gguf::open reads every shard's tensor map.
static void probe(const qz_gguf & g) {
    fprintf(stderr, "qwen4exp: probing %s\n", g.str("general.name").c_str());
    std::vector<const gguf_tensor_info *> tinfo;
    for (const gguf_tensor_info & t : g.ctx->tinfo) tinfo.push_back(&t);
    fprintf(stderr, "qwen4exp: %lld metadata keys, %lld tensors over %d file(s), tokenizer pre %s\n",
            (long long) g.ctx->kvs.size(), (long long) tinfo.size(), (int) g.ctx->files.size(),
            g.str("tokenizer.ggml.pre").c_str());

    fprintf(stderr, "qwen4exp: metadata keys:\n");
    for (const gguf_kv & kv : g.ctx->kvs) {
        if (kv.key.rfind("qwen4exp.", 0) != 0) continue;   // qwen4exp.* is ours to pin; general.* the loader's
        fprintf(stderr, "  %s = %s\n", kv.key.c_str(), kv_value(kv).c_str());
    }

    struct fam { std::set<std::string> suf; int first_il = -1; const char * pfx = "blk."; int64_t ne[4] = {0,0,0,0}; ggml_type ty = GGML_TYPE_COUNT; };
    std::map<std::string, fam> by_family;
    std::map<std::string, const gguf_tensor_info *> other;
    for (const gguf_tensor_info * tp : tinfo) {
        const gguf_tensor_info & t = *tp;
        const char * base = nullptr; int il = -1;
        bool nextn = false;
        if (strncmp(t.name.c_str(), "blk.", 4) == 0)        { base = strchr(t.name.c_str() + 4, '.'); il = layer_index(t.name.c_str() + 4); }
        else if (strncmp(t.name.c_str(), "nextn.", 6) == 0) { base = strchr(t.name.c_str() + 6, '.'); il = layer_index(t.name.c_str() + 6); nextn = true; }
        if (!base) { other[t.name] = tp; continue; }
        const std::string suffix = base + 1;
        // blk.<n>.nextn.<...>: the suffix carries the marker, the way qwen35 classifies it
        if (!nextn && suffix.rfind("nextn", 0) == 0) nextn = true;
        const char * into = nextn ? NEXTN_FAM : OTHER_FAM;
        if (!nextn)
            for (const auto & f : FAMILIES)
                if (suffix.find(f[0]) != std::string::npos) { into = f[1]; break; }
        fam & F = by_family[into];
        F.suf.insert(suffix);
        if (F.first_il < 0 || il < F.first_il) {
            F.first_il = il;
            F.pfx = nextn && t.name[0] != 'b' ? "nextn." : "blk.";
            for (int i = 0; i < 4; i++) F.ne[i] = t.ne[i];
            F.ty = t.type;
        }
    }
    fprintf(stderr, "qwen4exp: tensor families:\n");
    for (const auto & [name, F] : by_family) {
        fprintf(stderr, "  %-56s %d suffixes, first %s%d: [%lld, %lld, %lld, %lld] %s\n",
                name.c_str(), (int) F.suf.size(), F.pfx, F.first_il,
                (long long) F.ne[0], (long long) F.ne[1], (long long) F.ne[2], (long long) F.ne[3],
                qz_type_name(F.ty));
        for (const std::string & s : F.suf) fprintf(stderr, "    %s\n", s.c_str());
    }
    for (const auto & [s, t] : other) {
        const char * tag = "";
        for (const auto & tt : TOP_TAGS)
            if (s.rfind(tt[0], 0) == 0) { tag = tt[1]; break; }
        fprintf(stderr, "  top-level: %-24s [%lld, %lld] %-6s %s\n", s.c_str(),
                (long long) t->ne[0], (long long) t->ne[1], qz_type_name(t->type), tag);
    }
}

// M0's test load (QZ_QWEN4_LOAD=1): every card's weights, then freed again
static bool test_load(const char * model, const qz_gguf & g, const q40_plan & p) {
    qz_mem_baseline(QZ_NC);
    qz_loader L[QZ_NC];
    std::vector<qz_load_target> targets;
    for (int c = 0; c < QZ_NC; c++) {
        q40_hooks(L[c], c);
        targets.push_back({&L[c], qz_dev_of(c), c});
    }
    bool ok;
    {
        qz_mem_scope mem("weights");
        ok = qz_load_weights(model, g, targets);
    }
    if (ok) fprintf(stderr, "qwen4: weights loaded across %d cards in %.1f s\n", QZ_NC, L[0].load_seconds);
    for (int c = 0; c < QZ_NC && ok; c++) {
        for (const char * h : {"token_embd.weight", "per_layer_token_embd.weight"})
            if (c > 0 && !qz_host_share(L[c], L[0], h)) { fprintf(stderr, "qwen4: card %d: no host copy of %s\n", c, h); ok = false; }
        fprintf(stderr, "qwen4: card %d used %.2f GB of VRAM, the ledger says %.2f GB\n", c,
                ((double) L[c].free_before - (double) L[c].free_after) / 1e9, p.w[c] / 1e9);
    }
    if (ok) qz_mem_report(stderr, QZ_NC);
    for (int c = QZ_NC - 1; c >= 0; c--)
        if (hipSetDevice(qz_dev_of(c)) == hipSuccess) free_weights(L[c]);
    return ok;
}

// engine.toks holds exactly prompt[0 .. n)
static bool q40_toks_are(const std::vector<int32_t> & toks, const int32_t * prompt, int n) {
    return (int) toks.size() == n && std::equal(toks.begin(), toks.end(), prompt);
}


// The carried round (greedy MTP): a stop's snapshot also holds the
// decode loop's state after its last round - the loop scalars and the staged rows the
// next round reads - so the resume re-enters the loop there. A resumed request that
// recomputes a row instead cannot be bit-exact: the row would run as `step` where the
// uninterrupted run computed it inside a round (sparse attention's union pools, the MoE
// dedup order of verify rows t >= 1). The header rides in the round blob; it names the
// one exact continuation the round is valid for (the request and its keys through the
// claim), every other prompt must not touch the snapshot.
constexpr int Q4_ROUND_MAGIC = 0x71347264;   // "q4rd"
struct q4_round_hdr {
    int magic = 0, req = 0, pos = 0;   // the claim row: keys[0..pos], the state after pos - 1
    uint64_t hash = 0;                // owner_hash of keys[0..pos]
    int prev_n_acc = 0, last_pos = -1; // the last round's accepted count and its position
    int32_t next = 0;                  // the target at row pos, the next round's anchor
    int32_t cu_tok[Q4_MTP_TMAX - 1] = {};  // the catch-up rows: token and position
    int cu_pos[Q4_MTP_TMAX - 1] = {};
};

struct q4_bstream;
struct q4_bslot {
    bool on = false;
    std::vector<int> tab;
    int dfb = 0, dfe = 0;   // its drafter ring's rows (QZ_Q4_WIDE_DF)
};

class q4_ctx final : public qz_ctx {
public:
    q4p_engine engine;
    std::string name;
    // the shared sequence store (kv sessions, phase 1: the identity page mapping, no pool -
    // a page is a 64-row range of the engine's contiguous caches), the resident bookkeeping
    // and the request's write window (map / grow are no-ops at npg 0, called as the archs do)
    qz_seq_store seq;
    qz_seq_resident res;
    qz_seq_swap_hooks swap_hk;
    qz_seq_window win;
    // the images (as qwen35's): the projector, the encoded-image LRU cache and the
    // request's device row buffers. irow indexes rows across the images of one request,
    // so the buffers hold the images' rows back to back.
    struct img { uint64_t hash = 0; int id = 0, nx = 0, ny = 0; unsigned long use = 0; std::vector<float> rows; };
    qwen3vl::qz_vision * vis = nullptr;
    std::vector<img> imgs;
    unsigned long img_clock = 0;
    int img_next = 0;
    float * img_dev[2] = {};
    size_t img_cap = 0;
    // the prompt's per-row data on both cards: irow[m] the image row position m reads
    // (-1 for a token), rope3[3m..] its M-RoPE (t, y, x). The QSA indexer's pools and
    // queries rope at them in prefill, and decode's pools look up prompt rows through them
    int * irow_dev[2] = {};
    size_t irow_cap = 0;
    int * rope3_dev[2] = {};
    size_t rope3_cap = 0;
    bool req_img = false;   // the running request carries images (set_mm reset at its end)
    std::vector<uint64_t> cap_keys;   // a batch enter's prompt row keys (generate's), for its stream's park
    int max_ctx() const override { return engine.capacity; }
    void info(qz_model_info * out) const override {
        snprintf(out->arch, sizeof out->arch, "qwen4exp");
        snprintf(out->name, sizeof out->name, "%s", name.c_str());
        out->n_vocab = VOCAB;
        out->max_ctx = max_ctx();
        out->dspine = fast_draft ? 3 : (int) engine.use_mtp;   // use_verify is also on for prompt lookup
        out->img_pad = engine.hp.ple_img;
        out->vision = vis != nullptr;
    }
    int    vision_attach(const char * mmproj) override;
    int    image_add(const void * bytes, size_t n, int * nx, int * ny) override;
    double image_last_ms() const override;
    void abort() override { aborted = true; }
    bool enter_aborted() const { return enter_abort && enter_abort->load(); }   // a batch joiner's own abort
    void clear_abort() override { aborted = false; }
    // a stop for a joiner: the decode loops and the batched prefill's chunk boundaries
    // end the generate with stop 5, a decode-end snapshot taken
    bool supports_yield() const override { return true; }
    bool keyed_sampling() const override { return q4_keyed(); }
    int max_batch() const override {
        return (engine.use_batch && seq.npg > 0 && !prefix.slots.empty()) ? Q4_BMAX : 1;
    }
    bool batchable(const qz_req & r) const override {
        if (max_batch() < 2 || (r.n_images && !vis) || r.max_new < 1 || r.n_prompt < 1 || r.n_prompt + 1 >= engine.capacity) return false;
        qz_sampling m;
        return r.greedy || qz_sampling_from_c(&r.smp, m);
    }
    void decode_batch(qz_req * const * rs, int n) override;   // qwen4_batch.h
    void take_slot(int sl, int end);
    bool grow_slot(int sl, int upto);
    void clear_slot(int sl, bool upload = true);
    void mschk(int anchor, int pos);   // QZ_Q4_MSCHK: one row through every verify shape (qwen4_batch.h)
    void flush_slot_mtp(q4_bstream & b);
    // a batch slot's sequence into the store (its pages and its recurrent / MTP blob)
    bool park_slot(int sl, const std::vector<int32_t> & prompt, const std::string & owner, int id,
                   const std::vector<int32_t> & gen, int stop, int32_t stop_id, bool can,
                   const std::vector<uint64_t> * keys);
    // the batch's last stream handed its slot over to decode alone (qwen4_batch.h): its
    // continuation's generate takes the slot as the live state, in VRAM (adopt_hand);
    // any other use of the engine first parks it as the stream's leave would have
    struct q4_hand {
        bool on = false;
        int req = 0, sl = -1, f = 0;          // its request, slot, claim row (the state is through f - 1)
        std::vector<uint64_t> keys;           // the continuation's row keys, 0 .. f
        std::vector<int32_t> prompt, gen;     // for the park
        std::vector<uint64_t> pkeys;          // the prompt rows' keys, for the park
        std::string owner;
    } hand;
    void park_hand();
    int adopt_hand(const int32_t * prompt, int n, const std::vector<uint64_t> & k, qz_stats & st,
                   const q4_mm_view * mm);

    ~q4_ctx() override {
        for (int c = 0; c < QZ_NC; ++c) {
            if (prefix.slots.empty()) break;
            (void) hipSetDevice(qz_dev_of(c));
            (void) hipStreamSynchronize(engine.P[c].st);
            for (auto & slot : prefix.slots)
                for (void * data : slot.host[c])
                    if (data) (void) hipHostFree(data);
        }
        for (int c = 0; c < 2; ++c) {
            (void) hipSetDevice(qz_dev_of(c));
            if (img_dev[c]) (void) qz_dfree(img_dev[c]);
            if (irow_dev[c]) (void) qz_dfree(irow_dev[c]);
            if (rope3_dev[c]) (void) qz_dfree(rope3_dev[c]);
        }
        for (int lc = 0; lc < Q4_TP; ++lc) {
            (void) hipSetDevice(qz_dev_of(Q4_HEAD0 + lc));
            if (topk_h[lc]) (void) hipHostFree(topk_h[lc]);
        }
        if (vis) qwen3vl::qz_vision_free(vis);
    }

    static int pl_max_t_cfg() {
        const int cap = (Q4_TP == 4) ? 4 : Q4_TMAX;   // TP4 persistent q4_verify covers T <= 4
        if (const char * ev = getenv("QZ_QWEN4_PL")) {
            const int v = atoi(ev);
            if (v <= 0) return 0;
            if (v >= 8 && cap >= 8) return 8;
            if (v >= 4) return 4;
            if (v >= 3) return 3;
            return 0;
        }
        return cap;
    }

    static int pl_suffix_match(const std::vector<int32_t> & toks, const int32_t * tail, int ntail,
                               int * out, int max_draft, int min_n = 3, int max_n = 5,
                               int * match_n_out = nullptr) {
        if (match_n_out) *match_n_out = 0;
        const int n_hist = (int) toks.size();
        const int total = n_hist + ntail;
        if (total < min_n + 2 || max_draft <= 0) return 0;
        const int eff_max = std::min(max_n, total - 2);
        int32_t suf[8];
        for (int i = 0; i < eff_max; ++i) {
            const int idx = total - eff_max + i;
            suf[i] = (idx < n_hist) ? toks[idx] : tail[idx - n_hist];
        }
        const int scan_lo = std::max(0, n_hist - 65536);
        for (int n = eff_max; n >= min_n; --n) {
            const int32_t * pat = suf + (eff_max - n);
            const int32_t last = pat[n - 1];
            for (int i = n_hist - 2; i >= scan_lo + n - 1; --i) {
                if (toks[i] != last) continue;
                bool ok = true;
                for (int j = 1; j < n; ++j) {
                    if (toks[i - j] != pat[n - 1 - j]) { ok = false; break; }
                }
                if (!ok) continue;
                const int avail = std::min(max_draft, n_hist - (i + 1));
                if (avail >= 1) {
                    for (int k = 0; k < avail; ++k) out[k] = toks[i + 1 + k];
                    if (match_n_out) *match_n_out = n;
                    return avail;
                }
            }
        }
        return 0;
    }

    bool load(const char * model, const qz_gguf & gguf, const char * draft, const qz_gguf & dg) {
        engine.use_mtp = q40_mtp_enabled();
        engine.use_verify = (draft != nullptr) || engine.use_mtp;
        engine.use_batch = qz_env_int("QZ_KV_POOL", 1) != 0 && qz_env_int("QZ_SCHED_BATCH", 1) != 0;
        if (!engine.load(model, gguf) || !engine.pf_alloc()) return false;
        if (draft) {
            engine.df_cache = std::make_unique<q4_df_cache>();
            if (!engine.df_cache->load(draft, dg)) return false;
            const qz_dev_tensor * ext_k[2][DFF_L];
            const qz_dev_tensor * ext_v[2][DFF_L];
            const float * ext_kn[2][DFF_L];
            for (int c = 0; c < 2; ++c)
                for (int il = 0; il < DFF_L; ++il) {
                    ext_k[c][il]  = engine.df_cache->cards[c].key[il];
                    ext_v[c][il]  = engine.df_cache->cards[c].value[il];
                    ext_kn[c][il] = engine.df_cache->cards[c].key_norm[il];
                }
            fast_draft = std::make_unique<q4_df_fast>();
            if (!fast_draft->load(draft, dg, false, ext_k, ext_v, ext_kn)) return false;
            fast_draft->use_graphs = (qz_link == QZ_LINK_P2P && !qz_env_on("QZ_NO_GRAPHS"));
            engine.bind_df_taps(engine.df_cache->cards[0].taps, engine.df_cache->cards[1].taps);
            fprintf(stderr, "qwen4 dflash2: ready (T<=%d, graphs=%d)\n",
                    qz_env_int("QZ_QWEN4_DFLASH2_T", 8), (int) fast_draft->use_graphs);
        }
        if (const int64_t key = gguf.key("tokenizer.ggml.tokens"); key >= 0) {
            const size_t count = gguf_get_arr_n(gguf.ctx, key);
            for (size_t id = 0; id < count; ++id) {
                const char * piece = gguf_get_arr_str(gguf.ctx, key, id);
                if (piece && strcmp(piece, "<|im_start|>") == 0) { message_start = (int) id; break; }
            }
        }
        if (q40_prefix_enabled()) {
            if (engine.use_mtp) round_init();   // the carried round's blob
            qz_blob state;
            state.bytes = QR_RECURRENT * sizeof(float);
            qz_blob hidden;
            hidden.bytes = HCD * sizeof(float);
            hipStream_t streams[QZ_NC];
            for (int c = 0; c < QZ_NC; ++c) {
                state.live[c] = engine.C[c].recurrent;
                hidden.live[c] = engine.C[c].mtp_hidden;
                streams[c] = engine.P[c].st;
            }
            std::vector<qz_blob> blobs{state};
            if (engine.use_mtp) blobs.push_back(hidden);
            if (round_dev[0]) {
                qz_blob round;
                round.bytes = round_bytes;
                for (int c = 0; c < QZ_NC; ++c) round.live[c] = round_dev[c];
                blobs.push_back(round);
            }
            prefix.init(blobs, Q40_PREFIX_SLOTS, streams, QZ_NC);
            store_init();   // the store's saves and restores go through the pcache slots
        }
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            topk[lc] = engine.alloc<float2>((size_t) std::max(Q4_TMAX, QW_G) * QZ_TOPK_NB * QZ_TOPK, false);   // a wide round's rows
            QR_CHECK(hipHostMalloc(&topk_h[lc], (size_t) QW_G * QZ_TOPK_NB * QZ_TOPK * sizeof(float2), hipHostMallocPortable));
        }
        return true;
    }

    int generate(const int32_t * prompt, int n_prompt, const int * images, int n_images,
                 int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                 qz_stats * out, const qz_sampling_c * smp) override {
        qz_stats st{};
        st.n_prompt = n_prompt;
        auto finish = [&](int why) {
            if (req_img) {
                req_img = false;
                if (!failed) engine.set_mm(0, nullptr, nullptr, 0);
            }
            st.stop = why;
            if (out) *out = st;
            return why < 0 ? -1 : 0;
        };
        auto invalid = [&](const char * message) {
            fprintf(stderr, "qwen4: %s\n", message);
            return finish(-1);
        };

        if (!prompt || n_prompt < 1) return invalid("no prompt");
        if (n_images < 0 || (n_images && !images)) return invalid("invalid image arguments");
        if (max_new < 0) return invalid("max_new is negative");
        qz_sampling sampling;
        if (smp && !qz_sampling_from_c(smp, sampling)) return invalid("the sampler chain is not supported");
        if (n_prompt > max_ctx() || max_new > max_ctx() - n_prompt) return invalid("prompt and output exceed the context");
        if (n_stop < 0 || (n_stop && !stop)) return invalid("invalid stop arguments");
        if (std::any_of(prompt, prompt + n_prompt, [](int id) { return id < 0 || id >= VOCAB; }))
            return invalid("prompt contains an invalid token id");
        if (failed) return invalid("the engine needs to be recreated after a GPU error");

        using clock = std::chrono::steady_clock;
        try {
            if (aborted) return finish(2);
            // the image rows: each run of image tokens takes the next image, nx * ny long.
            // Every check happens before a cache or the engine is touched.
            const int img_pad = engine.hp.ple_img;
            q4_mm_view mm;
            std::vector<int> irow, rpos;
            std::vector<uint64_t> row_hash;
            const auto image_rows = std::count(prompt, prompt + n_prompt, img_pad);
            if (image_rows || n_images) {
                if (img_pad < 0 || !vis) return invalid("image input needs the server started with --mmproj");
                if (n_images > image_rows) return invalid("more images than image tokens");
                if (prompt[n_prompt - 1] == img_pad) return invalid("the prompt ends in an image row");
                std::vector<const img *> im(n_images);
                size_t R = 0;
                for (int k = 0; k < n_images; k++) {
                    for (auto & e : imgs) if (e.id == images[k]) im[k] = &e;
                    if (!im[k]) return invalid("an image id is not in the cache");
                    R += (size_t) im[k]->nx * im[k]->ny;
                }
                if (R != (size_t) image_rows) return invalid("image grids do not match the image token count");
                irow.assign(n_prompt, -1);
                rpos.resize((size_t) 3 * n_prompt);
                row_hash.resize(R);
                int r = 0, k = 0, row = 0;   // rope position, image, row
                for (int q = 0; q < n_prompt;) {
                    if (prompt[q] != img_pad) { rpos[3 * q] = rpos[3 * q + 1] = rpos[3 * q + 2] = r++; q++; continue; }
                    int e = q;
                    while (e < n_prompt && prompt[e] == img_pad) e++;
                    if (k >= n_images || e - q != im[k]->nx * im[k]->ny) {
                        fprintf(stderr, "qwen4: image run of %d tokens at %d does not match image %d\n", e - q, q, k);
                        return invalid("an image run does not match its image");
                    }
                    const int nx = im[k]->nx, ny = im[k]->ny;
                    for (int i = 0; i < e - q; i++) {
                        irow[q + i] = row + i;
                        rpos[3 * (q + i)] = r;
                        rpos[3 * (q + i) + 1] = r + i / nx;
                        rpos[3 * (q + i) + 2] = r + i % nx;
                        uint64_t x = im[k]->hash + 0x9e3779b97f4a7c15ull * (uint64_t) (i + 1);
                        x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29;
                        row_hash[row + i] = x | (1ull << 63);   // never a token id
                    }
                    r += std::max(nx, ny);
                    row += e - q;
                    q = e;
                    k++;
                }
                if (k != n_images) return invalid("the image count does not match the image runs");
                // the device buffers, grow-on-demand: the rows back to back per card, then
                // the prompt's irow and (t, y, x)
                if (R > img_cap) {
                    for (int c = 0; c < 2; c++) {
                        (void) hipSetDevice(qz_dev_of(c));
                        if (img_dev[c]) (void) qz_dfree(img_dev[c]);
                        img_dev[c] = nullptr;
                        qz_mem_scope mem("images");
                        if (qz_dmalloc(&img_dev[c], R * D * sizeof(float)) != hipSuccess) {
                            img_cap = 0;
                            return invalid("no device memory for the image rows");
                        }
                    }
                    img_cap = R;
                }
                for (int c = 0; c < 2; c++) {
                    (void) hipSetDevice(qz_dev_of(c));
                    size_t off = 0;
                    for (int j = 0; j < n_images; j++) {
                        const size_t b = (size_t) im[j]->nx * im[j]->ny * D;
                        QR_CHECK(hipMemcpy(img_dev[c] + off, im[j]->rows.data(), b * sizeof(float), hipMemcpyHostToDevice));
                        off += b;
                    }
                }
                const size_t r3 = (size_t) 3 * n_prompt;
                if (r3 > rope3_cap || (size_t) n_prompt > irow_cap) {
                    for (int c = 0; c < 2; c++) {
                        (void) hipSetDevice(qz_dev_of(c));
                        if (r3 > rope3_cap) {
                            if (rope3_dev[c]) (void) qz_dfree(rope3_dev[c]);
                            rope3_dev[c] = nullptr;
                            qz_mem_scope mem("image rope");
                            if (qz_dmalloc(&rope3_dev[c], r3 * sizeof(int)) != hipSuccess) {
                                rope3_cap = 0;
                                return invalid("no device memory for the image rope positions");
                            }
                        }
                        if ((size_t) n_prompt > irow_cap) {
                            if (irow_dev[c]) (void) qz_dfree(irow_dev[c]);
                            irow_dev[c] = nullptr;
                            qz_mem_scope mem("image rows ledger");
                            if (qz_dmalloc(&irow_dev[c], (size_t) n_prompt * sizeof(int)) != hipSuccess) {
                                irow_cap = 0;
                                return invalid("no device memory for the image row ledger");
                            }
                        }
                    }
                    rope3_cap = r3;
                    irow_cap = (size_t) n_prompt;
                }
                for (int c = 0; c < 2; c++) {
                    (void) hipSetDevice(qz_dev_of(c));
                    QR_CHECK(hipMemcpy(rope3_dev[c], rpos.data(), r3 * sizeof(int), hipMemcpyHostToDevice));
                    QR_CHECK(hipMemcpy(irow_dev[c], irow.data(), (size_t) n_prompt * sizeof(int), hipMemcpyHostToDevice));
                    mm.rows[c] = img_dev[c];
                    mm.irow[c] = irow_dev[c];
                    mm.rope3[c] = rope3_dev[c];
                }
                mm.n_pos = n_prompt;
                mm.shift = r - n_prompt;
                req_img = true;   // a yield is fine: the resume's generate rebuilds the rows and rope
                engine.set_mm(mm.shift, rope3_dev[0], rope3_dev[1], n_prompt);
            }
            qz_sampler sampler;
            sampler.set(smp ? &sampling : nullptr);
            sampler.keyed = q4_keyed();
            const auto start = clock::now();
            // a fresh request has no slice snapshot to supersede; the keys are the tokens,
            // or for an image row the image's content hash mixed with the row (the image
            // tokens all share one id); the write window covers the prompt, the decode and
            // the round overhang past max_new (map / grow are no-ops at npg 0)
            if (req_slice == 0) res.y_prev = -1;
            rr_live = false;   // prefill sets it back when it restored a carried round
            std::vector<uint64_t> keys(n_prompt);
            for (int q = 0; q < n_prompt; q++)
                keys[q] = irow.empty() || irow[q] < 0 ? (uint64_t) (uint32_t) prompt[q] : row_hash[irow[q]];
            if (hand.on && (hand.req != req_id || batch_cap >= 0)) park_hand();
            seq.live_rows = (int) prefix.keys.size();
            if (batch_cap >= 0) cap_keys = keys;   // the batch stream parks under these (image rows)
            win.init(n_prompt, batch_cap >= 0 ? 0 : max_new, batch_cap >= 0 ? 0 : Q4_TMAX - 1, max_ctx());
            int next = prefill(prompt, n_prompt, keys, st, mm.n_pos ? &mm : nullptr);
            const auto decode = clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(decode - start).count();
            if (next < 0) {
                const bool ab = aborted || enter_aborted();
                const bool yl = !ab && yield_flag.load();
                res.yielded = yl;   // a yield mid-prefill: the chunks done are its progress
                return finish(ab ? 2 : yl ? 5 : -1);
            }
            if (batch_cap >= 0) return finish(0);
            // the prefill/decode hand-over: what the prompt cost, and the drafter decode
            // starts on (the switch mode starts on MTP)
            if (max_new > 1) {
                const bool df_on = fast_draft && engine.use_verify;
                const char * dmode = (df_on && engine.use_mtp && q40_switch_enabled())
                                         ? "mtp" : df_on ? "df"
                                         : engine.use_mtp ? "mtp" : "plain";
                qz_stamp(stderr);
                fprintf(stderr, "#%d prompt %d, %d cached, %.1f s, %.0f t/s -> decode (%s)\n",
                        req_id, st.n_prompt, st.n_cached, st.prefill_ms / 1000.0,
                        st.prefill_ms > 0.0 ? 1000.0 * (st.n_prompt - st.n_cached) / st.prefill_ms : 0.0, dmode);
            }
            {   // QZ_Q4_MSCHK=1: the decode's first row through every round shape, compared
                static const bool mschk_on = qz_env_on("QZ_Q4_MSCHK");
                if (mschk_on && max_new > 1) mschk(next, (int) engine.toks.size());
            }
            // MTP hands a round's tokens to the callback together (the server's progress
            // lines count callbacks as rounds); plain decode hands each one at once
            int32_t pend[Q4_TMAX + 1];
            int npend = 0;
            bool per_round = false;
            const auto flush = [&]() {
                const int n = npend;
                npend = 0;
                return n && cb && !cb(user, pend, n) ? 3 : 0;
            };
            // the emitted tokens (the decode-end snapshot's keys) and the stop id that cut
            // the emit (the next turn's template echoes it)
            std::vector<int32_t> gen;
            int32_t stop_tok = 0;
            const auto emit = [&](int32_t token) {
                if (aborted) return 2;
                ++st.decode_tok;
                if (n_stop && std::find(stop, stop + n_stop, token) != stop + n_stop) { stop_tok = token; return 1; }
                ++st.n_gen;
                pend[npend++] = token;
                gen.push_back(token);
                return per_round ? 0 : flush();
            };
            int why = 0;
            // the commit_tail's inputs: the MTP path's lazy state (which rows the last
            // round left uncommitted) and the hidden the next mtp_fill reads
            bool mtp_ran = false;
            bool df_ran = false;
            int last_pos = -1;
            int prev_n_acc = 0;
            q4c_mtp_cu prev_cu[Q4_TP] = {};
            int prev_cu_tok[Q4_TMAX] = {};
            int prev_cu_pos[Q4_TMAX] = {};
            const float * prev_cu_hid[Q4_TP][Q4_TMAX] = {};
            const auto flush_and_mtp = [&](int n_acc, int anc_tok, int anc_pos,
                                           const float * const * anc_hid, int * out_d0) {
                int idx = 0;
                while (n_acc - idx >= Q4_MTP_TMAX) {
                    q4c_mtp_cu cu[Q4_TP]{};
                    for (int k = 0; k < 2; ++k)
                        for (int c = 0; c < Q4_TP; ++c) {
                            cu[c].tok[k] = prev_cu_tok[idx + k];
                            cu[c].pos[k] = prev_cu_pos[idx + k];
                            cu[c].hid[k] = prev_cu_hid[c][idx + k];
                        }
                    const float * h3[Q4_TP];
                    for (int c = 0; c < Q4_TP; ++c) h3[c] = prev_cu_hid[c][idx + 2];
                    engine.launch_mtp(2, cu, prev_cu_tok[idx + 2], prev_cu_pos[idx + 2], h3, 1, nullptr);
                    idx += 3;
                }
                const int rem = n_acc - idx;
                q4c_mtp_cu cu[Q4_TP]{};
                for (int k = 0; k < rem; ++k)
                    for (int c = 0; c < Q4_TP; ++c) {
                        cu[c].tok[k] = prev_cu_tok[idx + k];
                        cu[c].pos[k] = prev_cu_pos[idx + k];
                        cu[c].hid[k] = prev_cu_hid[c][idx + k];
                    }
                engine.launch_mtp(rem, cu, anc_tok, anc_pos, anc_hid, 1, out_d0);
            };
            const float * draft_hid[Q4_TP];
            for (int c = 0; c < Q4_TP; ++c) draft_hid[c] = engine.Y[Q4_HEAD0 + c].h.R;
            // An accepted draft row k (token tok at position p): the next MTP round's catch-up input.
            const auto keep_row = [&](int k, int tok, int p) {
                prev_cu_tok[k] = tok;
                prev_cu_pos[k] = p;
                for (int c = 0; c < Q4_TP; ++c) {
                    prev_cu_hid[c][k] = engine.Y[Q4_HEAD0 + c].rows[k].R;
                    if (k < Q4_MTP_TMAX - 1) {
                        prev_cu[c].tok[k] = tok;
                        prev_cu[c].pos[k] = p;
                        prev_cu[c].hid[k] = engine.Y[Q4_HEAD0 + c].rows[k].R;
                    }
                }
            };
            // The prompt-lookup round plan (MTP and switch-MTP loops). Returns 0 for the plain
            // fused MTP round (no lookup candidate, the carried rows fit it); otherwise the MTP
            // head has run (it catches up the carried rows and the anchor) and the return is the
            // verify width: > 2 with the lookup drafts in vtoks[1 ..], or 2 with the head's
            // argmax in vtoks[1]. t_cap bounds the width (room, tokens left). The plan reads
            // only the history and the head's argmax, never the target's draws, so a sampled
            // round over it stays exact.
            const auto pl_plan = [&](int pl_max_t, int t_cap, int32_t anchor, int pos, int n_prev,
                                     int * vtoks) -> int {
                while (pl_max_t > t_cap) pl_max_t = pl_max_t >= 8 ? 4 : pl_max_t >= 4 ? 3 : 0;
                int pl_cand[Q4_TMAX] = {};
                int match_n = 0;
                const int n_pl_pre = (pl_max_t >= 3)
                    ? pl_suffix_match(engine.toks, &anchor, 1, pl_cand, pl_max_t - 1, 3, 5, &match_n)
                    : 0;
                if (n_pl_pre < 2 && n_prev < Q4_MTP_TMAX) return 0;
                int mtp_d0 = 0;
                flush_and_mtp(n_prev, anchor, pos, draft_hid, &mtp_d0);
                int n_pl = 0;
                int conf_n = 0;
                if (n_pl_pre >= 2 && pl_cand[0] == mtp_d0) {
                    n_pl = n_pl_pre;
                    conf_n = match_n + 1;   // the head confirmed the next token too
                } else if (pl_max_t >= 3) {
                    int32_t tail2[2] = {anchor, mtp_d0};
                    const int n2 = pl_suffix_match(engine.toks, tail2, 2, pl_cand + 1, pl_max_t - 2, 3, 5, &conf_n);
                    if (n2 >= 1) {
                        pl_cand[0] = mtp_d0;
                        n_pl = 1 + n2;
                    }
                }
                int T_run = 2;
                if (n_pl >= 7 && pl_max_t >= 8 && (conf_n >= 5 || n_prev >= 3)) T_run = 8;
                else if (n_pl >= 3 && pl_max_t >= 4)                         T_run = 4;
                else if (n_pl >= 2 && pl_max_t >= 3)                         T_run = 3;
                if (T_run > 2) for (int k = 0; k < T_run - 1; ++k) vtoks[1 + k] = pl_cand[k];
                else vtoks[1] = mtp_d0;
                return T_run;
            };
            // Speculative sampling over a lookup round's drafts: each draft is a point-mass
            // proposal, so row r keeps it with probability p(d) and otherwise draws from p
            // without d. Returns the accepted count; *target is the round's next token.
            const auto pl_accept_sampled = [&](int T_run, const int * vtoks, int pos, int * target, bool pinned = false) -> int {
                if (pinned) load_topk_pinned(sampler, T_run);
                else read_topk_rows(sampler, T_run);
                if (sampler.keyed) {   // each row's keyed pick against its draft
                    sampler.key0 = pos + 1;
                    for (int r = 0; r < T_run - 1; ++r) {
                        const int t = sampler.sample_row(r);
                        if (t != vtoks[r + 1]) { *target = t; return r; }
                    }
                    *target = sampler.sample_row(T_run - 1);
                    return T_run - 1;
                }
                std::uniform_real_distribution<double> uniform(0.0, 1.0);
                std::vector<float> p;
                int ids[QZ_TOPK];
                double qv[QZ_TOPK];
                for (int r = 0; r < T_run - 1; ++r) {
                    const int np = sampler.row_chain(r, p);
                    if (np == 1) p.assign(1, 1.0f);
                    const int d = vtoks[r + 1];
                    for (int i = 0; i < np; ++i) {
                        ids[i] = sampler.cand[i].second;
                        qv[i] = ids[i] == d ? 1.0 : 0.0;
                    }
                    const double u = uniform(sampler.rng);
                    const double u2 = uniform(sampler.rng);
                    const qz_spec_out out = qz_spec_row(ids, p.data(), np, d, 1.0, qv, u, u2);
                    if (!out.accepted) { *target = out.id; return r; }
                }
                *target = sampler.sample_row(T_run - 1);
                return T_run - 1;
            };
            const bool df_on = fast_draft && engine.use_verify;
            if (df_on && engine.use_mtp && q40_switch_enabled() && max_new > 1) {
                // Dynamic MTP <-> DFlash2 switch:
                //   - Start in MTP (safe low-overhead baseline).
                //   - Promote MTP -> DFlash2 when MTP saturates (consecutive full-accept rounds)
                //     and cooldown has expired.
                //   - Demote DFlash2 -> MTP when DFlash2's sliding-window throughput drops below
                //     margin * mtp_tps_ref (after min_rnds in DFlash2).
                per_round = true;
                df_ran = true;
                st.dspine = 3;
                const bool sw_log = qz_sw_log_on();
                const int max_t_df = qz_env_int("QZ_QWEN4_DFLASH2_T", 8);
                const bool dyn_t = qz_env_int("QZ_QWEN4_DFLASH2_DYN", 1) != 0;
                int T_mtp = 2;
                if (const char * ev = getenv("QZ_QWEN4_MTP")) {
                    const int v = atoi(ev);
                    if (v >= 2 && v <= 3) T_mtp = v;
                }
                if (smp) T_mtp = 2;
                const int n_draft_mtp = T_mtp - 1;
                const int promote_streak = std::max(1, qz_env_int("QZ_Q4SW_PROMOTE", smp ? 3 : 2));
                const int cooldown_base  = std::max(0, qz_env_int("QZ_Q4SW_COOLDOWN", smp ? 8 : 4));
                const int cooldown_cap   = std::max(cooldown_base, qz_env_int("QZ_Q4SW_COOLDOWN_CAP", 128));
                const int df_win_tok     = std::max(8, qz_env_int("QZ_Q4SW_WIN", 32));
                const int df_min_rnds    = std::max(1, qz_env_int("QZ_Q4SW_MIN_RNDS", 3));
                const int df_min_ctx     = std::max(0, qz_env_int("QZ_Q4SW_MIN_CTX", 128));
                const double sw_margin   = qz_env_f("QZ_Q4SW_MARGIN", 0.95);
                const int pl_max_t       = pl_max_t_cfg();   // prompt lookup in the MTP stretches
                int tot_pl_rnd = 0, tot_pl_acc = 0;

                const char * emb_v[2] = {reinterpret_cast<const char *>(engine.C[Q4_HEAD0].emb_v),
                                         reinterpret_cast<const char *>(engine.C[Q4_HEAD0 + 1].emb_v)};
                const __half * emb_s[2] = {engine.C[Q4_HEAD0].emb_s, engine.C[Q4_HEAD0 + 1].emb_s};
                const char * out_v[2] = {reinterpret_cast<const char *>(engine.C[Q4_HEAD0].out_w.v),
                                         reinterpret_cast<const char *>(engine.C[Q4_HEAD0 + 1].out_w.v)};
                const __half * out_s[2] = {engine.C[Q4_HEAD0].out_w.s, engine.C[Q4_HEAD0 + 1].out_w.s};
                const double * inv_freq[2] = {engine.df_cache->cards[0].freq, engine.df_cache->cards[1].freq};
                const __half * ring_k[2] = {engine.df_cache->cards[0].ring_k, engine.df_cache->cards[1].ring_k};
                const __half * ring_v[2] = {engine.df_cache->cards[0].ring_v, engine.df_cache->cards[1].ring_v};

                qz_sampler draft_sampler;
                draft_sampler.set(smp ? &sampling : nullptr);
                draft_sampler.rng.seed(sampling.seed ^ 0x5bd1e995u);
                draft_sampler.keyed = sampler.keyed;   // the same noise (the seed's) as the target

                if (smp) next = sample(sampler, (int64_t) engine.toks.size());
                for (int lc = 0; lc < Q4_TP; ++lc) draft_hid[lc] = engine.C[Q4_HEAD0 + lc].mtp_hidden;

                bool in_df = false;
                int pending_rows = 0;
                int mtp_full_streak = 0;
                int cooldown = 0;
                int cur_cooldown = cooldown_base;
                int n_switches = 0;
                double sw_catchup_ms = 0.0;

                // Deferred MTP KV-cache fill buffer (reuses engine.P[c].R during decode).
                std::vector<int32_t> mtp_defer_toks;
                mtp_defer_toks.reserve(256);
                int mtp_defer_p0 = (int) engine.toks.size();

                auto flush_mtp_defer = [&]() {
                    const int m = (int) mtp_defer_toks.size();
                    if (m <= 0) return;
                    const auto t0 = clock::now();
                    const float * prev_hid[Q4_TP];
                    for (int lc = 0; lc < Q4_TP; ++lc) prev_hid[lc] = engine.C[Q4_HEAD0 + lc].mtp_hidden;
                    engine.mtp_fill(mtp_defer_toks.data(), mtp_defer_p0, m, prev_hid);
                    for (int lc = 0; lc < Q4_TP; ++lc) {
                        const int c = Q4_HEAD0 + lc;
                        engine.on(c);
                        QR_CHECK(hipMemcpyAsync(engine.C[c].mtp_hidden,
                                                engine.P[c].R + (size_t) (m - 1) * HCD,
                                                HCD * sizeof(float), hipMemcpyDeviceToDevice, engine.P[c].st));
                        QR_CHECK(hipStreamSynchronize(engine.P[c].st));
                    }
                    sw_catchup_ms += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
                    mtp_defer_p0 += m;
                    mtp_defer_toks.clear();
                };

                // Defer DFlash2 KV-ring fills during MTP stretches: stage accepted tap rows into
                // df_cache->cards[lc].taps[Q4_TMAX ..] on stream 0 (zero host sync) and batch-flush
                // with T=8 weight reuse on mtp->df promotion or loop end.
                const int df_defer_base = Q4_TMAX;
                int df_defer_p0 = 0, df_defer_n = 0;
                auto flush_df_defer = [&]() {
                    if (df_defer_n <= 0 || !engine.df_cache) return;
                    const auto t0 = clock::now();
                    for (int lc = 0; lc < 2; ++lc) { engine.on(Q4_HEAD0 + lc); QR_CHECK(hipStreamSynchronize(0)); }
                    engine.fill_df(df_defer_p0, df_defer_n, df_defer_base);
                    for (int lc = 0; lc < 2; ++lc) { engine.on(Q4_HEAD0 + lc); QR_CHECK(hipStreamSynchronize(engine.P[Q4_HEAD0 + lc].st)); }
                    engine.commit_df(df_defer_p0 + df_defer_n);
                    sw_catchup_ms += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
                    df_defer_n = 0;
                };

                // Telemetry & online rate trackers.
                qz_rate_win seg_win;
                int seg_start_pos = (int) engine.toks.size();
                int tot_mtp_tok = 0, tot_mtp_rnd = 0, tot_mtp_prop = 0, tot_mtp_acc = 0;
                int tot_df_tok  = 0, tot_df_rnd  = 0, tot_df_prop  = 0, tot_df_acc  = 0;
                double tot_mtp_ms = 0.0, tot_df_ms = 0.0;
                double mtp_tps_ema = 0.0;

                auto mtp_ref_tps = [&]() -> double {
                    if (tot_mtp_rnd >= 6 && mtp_tps_ema > 0.0) return mtp_tps_ema;
                    // Before 6 MTP rounds, use Qwen4 MTP's typical ~1.82 tok/rnd over measured ms/rnd.
                    if (tot_mtp_rnd > 0 && tot_mtp_ms > 0.0) return 1.82 * 1000.0 * tot_mtp_rnd / tot_mtp_ms;
                    return 180.0;
                };

                while (st.n_gen < max_new && !(why = emit(next)) && st.n_gen < max_new) {
                    if ((why = flush())) break;
                    // the round boundary (the anchor emitted, not fed): a yield ends here as
                    // the MTP loop's does; the exit below commits the pending rows
                    if (yield_flag.load()) { why = 5; break; }
                    const int anchor = next;
                    const int pos = (int) engine.toks.size();
                    const int rem = max_new - st.n_gen;
                    const int room = engine.capacity - pos;

                    if (!in_df) {
                        if (room < T_mtp) break;
                        const auto rt0 = clock::now();
                        int vtoks[Q4_TMAX] = {anchor};
                        int vbest[Q4_TMAX] = {};
                        // a lookup round when the history repeats (the plan as the MTP loop's)
                        const int T_run = pl_plan(pl_max_t, std::min(room, rem + 1), anchor, pos, prev_n_acc, vtoks);
                        const bool pl_round = T_run > 2;
                        int round_draft = n_draft_mtp;
                        if (T_run == 0) {
                            if (!win.grow(seq, pos, T_mtp - 1)) { why = -1; break; }
                            if (smp) {
                                if (sampler.keyed && T_mtp == 2 && qz_link == QZ_LINK_P2P) {
                                    q4c_samp_cfg sc{};
                                    sc.temp = sampling.temp; sc.top_p = sampling.top_p; sc.min_p = sampling.min_p;
                                    sc.top_k = sampling.top_k; sc.min_keep = sampling.min_keep;
                                    sc.n_order = sampling.n_order; sc.seed = sampling.seed;
                                    for (int oi = 0; oi < sampling.n_order; ++oi) sc.order[oi] = sampling.order[oi];
                                    engine.mtp_and_verify_keyed(2, prev_n_acc, prev_cu, anchor, pos, draft_hid, sc, &vtoks[1], topk, topk_h);
                                } else {
                                    engine.commit_stage0_async(pos, prev_n_acc);
                                    engine.launch_mtp(prev_n_acc, prev_cu, anchor, pos, draft_hid, 1, nullptr, topk, topk_h);
                                    vtoks[1] = sample_pinned(draft_sampler, pos + 1);
                                    engine.verify(T_mtp, vtoks, pos, prev_n_acc, nullptr, topk, topk_h, 0);
                                }
                            } else {
                                engine.mtp_and_verify(T_mtp, prev_n_acc, prev_cu, anchor, pos, draft_hid, vtoks + 1, vbest);
                            }
                        } else {
                            if (!win.grow(seq, pos, T_run - 1)) { why = -1; break; }
                            if (T_run >= 4 && df_defer_n > 0) flush_df_defer();
                            if (smp && !pl_round) vtoks[1] = sample(draft_sampler, pos + 1);   // the head's logits
                            round_draft = T_run - 1;
                            engine.verify(T_run, vtoks, pos, prev_n_acc, smp ? nullptr : vbest,
                                          smp ? topk : nullptr, smp ? topk_h : nullptr);
                        }
                        ++st.decode_cycles;
                        tot_mtp_prop += round_draft;
                        if (pl_round) ++tot_pl_rnd;
                        engine.toks.push_back(anchor);
                        int m = 0;
                        int target = 0;
                        if (smp && pl_round) {
                            m = pl_accept_sampled(T_run, vtoks, pos, &target, true);
                        } else if (smp) {
                            load_topk_pinned(sampler, 2);
                            const qz_spec_out result = accept_loaded(sampler, draft_sampler, vtoks[1], pos + 1);
                            if (result.accepted) {
                                m = 1;
                                sampler.key0 = pos + 1;
                                target = sampler.sample_row(1);
                            } else {
                                target = result.id;
                            }
                        } else {
                            target = vbest[0];
                            while (m < round_draft && target == vtoks[m + 1]) {
                                ++m;
                                target = vbest[m];
                            }
                        }
                        int retained = 0;
                        for (int k = 0; k < m; ++k) {
                            why = emit(vtoks[k + 1]);
                            if (why == 1 || why == 2) break;
                            engine.toks.push_back(vtoks[k + 1]);
                            ++retained;
                            if (st.n_gen == max_new) break;
                        }
                        tot_mtp_acc += retained;
                        if (pl_round) tot_pl_acc += retained;
                        // Defer DFlash2 KV-ring fill during MTP stretches (zero-sync D2D tap staging).
                        if (why != 2 && engine.df_cache) {
                            const int n_acc = 1 + retained;
                            if (df_defer_base + df_defer_n + n_acc > engine.df_cache->tap_rows) flush_df_defer();
                            if (df_defer_n == 0) df_defer_p0 = pos;
                            const size_t row_bytes = (size_t) engine.df_cache->input * sizeof(float);
                            for (int lc = 0; lc < 2; ++lc) {
                                engine.on(Q4_HEAD0 + lc);
                                float * taps = engine.df_cache->cards[lc].taps;
                                QR_CHECK(hipMemcpyAsync(taps + (size_t) (df_defer_base + df_defer_n) * engine.df_cache->input,
                                                        taps, (size_t) n_acc * row_bytes, hipMemcpyDeviceToDevice, 0));
                            }
                            df_defer_n += n_acc;
                        }
                        const double dt_ms = std::chrono::duration<double, std::milli>(clock::now() - rt0).count();
                        const int n_tok = 1 + retained;
                        tot_mtp_tok += n_tok;
                        tot_mtp_rnd += 1;
                        tot_mtp_ms  += dt_ms;
                        const double inst_tps = dt_ms > 0.0 ? n_tok * 1000.0 / dt_ms : 0.0;
                        if (!pl_round) {
                            mtp_tps_ema = (mtp_tps_ema <= 0.0) ? inst_tps : (0.85 * mtp_tps_ema + 0.15 * inst_tps);
                        }
                        seg_win.add(n_tok, dt_ms, df_win_tok);

                        prev_n_acc = retained;
                        pending_rows = retained;
                        for (int k = 0; k < retained; ++k) keep_row(k, vtoks[k + 1], pos + 1 + k);
                        for (int lc = 0; lc < Q4_TP; ++lc) draft_hid[lc] = engine.Y[Q4_HEAD0 + lc].rows[retained].R;

                        if (why || st.n_gen == max_new) break;
                        next = target;

                        // a lookup round keeps the stretch in MTP (DFlash2 would drop the lookup)
                        if (!pl_round && m == round_draft) ++mtp_full_streak;
                        else mtp_full_streak = 0;
                        if (cooldown > 0) --cooldown;

                        const int next_rem = max_new - st.n_gen;
                        const int next_room = engine.capacity - (int) engine.toks.size();
                        // the drafter needs some context: after a restore its window
                        // restarts at the restored row (QZ_Q4SW_MIN_CTX rows, 128)
                        if (cooldown == 0 && mtp_full_streak >= promote_streak &&
                            next_rem >= 4 && next_room >= 4 && engine.df_end + df_defer_n - engine.df_begin >= df_min_ctx) {
                            // Transition MTP -> DFlash2:
                            // MTP KV cache is valid through `pos`; stage `pos + 1 .. pos + retained` in mtp_defer.
                            flush_df_defer();
                            {
                                qz_stamp(stderr);
                                fprintf(stderr, "  #%d switch mtp->df @pos %d (streak %d full, mtp %.1f t/s %.2f/rnd)\n",
                                        req_id, (int) engine.toks.size(), mtp_full_streak,
                                        seg_win.seg_ms > 0.0 ? seg_win.seg * 1000.0 / seg_win.seg_ms : 0.0,
                                        seg_win.rnds > 0 ? (double) seg_win.seg / seg_win.rnds : 0.0);
                            }
                            if (sw_log) {
                                char det[96];
                                std::snprintf(det, sizeof(det), "streak=%d ref_tps=%.1f", mtp_full_streak, mtp_ref_tps());
                                qz_sw_seg_log("mtp", seg_start_pos, seg_win.seg, seg_win.rnds, seg_win.seg_ms, "promote", det);
                            }
                            const auto st0 = clock::now();
                            for (int lc = 0; lc < 2; ++lc) {
                                const int c = Q4_HEAD0 + lc;
                                engine.on(c);
                                QR_CHECK(hipMemcpyAsync(engine.C[c].mtp_hidden, engine.Y[c].rows[0].R,
                                                        HCD * sizeof(float), hipMemcpyDeviceToDevice, engine.P[c].st));
                                for (int k = 0; k < retained; ++k) {
                                    QR_CHECK(hipMemcpyAsync(engine.P[c].R + (size_t) k * HCD,
                                                            engine.Y[c].rows[1 + k].R,
                                                            HCD * sizeof(float), hipMemcpyDeviceToDevice, engine.P[c].st));
                                }
                                QR_CHECK(hipStreamSynchronize(engine.P[c].st));
                            }
                            sw_catchup_ms += std::chrono::duration<double, std::milli>(clock::now() - st0).count();
                            mtp_defer_p0 = pos + 1;
                            mtp_defer_toks.clear();
                            for (int k = 0; k < retained; ++k) mtp_defer_toks.push_back(vtoks[1 + k]);
                            in_df = true;
                            mtp_full_streak = 0;
                            ++n_switches;
                            seg_win.reset();
                            seg_start_pos = (int) engine.toks.size();
                        }
                    } else {
                        int max_fit_T = 2;
                        if (max_t_df >= 8 && rem >= 7 && room >= 8) max_fit_T = 8;
                        else if (max_t_df >= 4 && rem >= 3 && room >= 4) max_fit_T = 4;
                        else if (room >= 2) max_fit_T = 2;
                        else break;
                        if (!win.grow(seq, pos, max_fit_T - 1)) { why = -1; break; }

                        const auto rt0 = clock::now();
                        std::array<int, DFF_P> draft{};
                        df_draft_dist dist{};
                        if (smp) {
                            df_samp_cfg scfg{};
                            scfg.temp = sampling.temp;
                            scfg.top_p = sampling.top_p;
                            scfg.min_p = sampling.min_p;
                            scfg.top_k = sampling.top_k;
                            scfg.min_keep = sampling.min_keep;
                            scfg.n_order = sampling.n_order;
                            for (int oi = 0; oi < sampling.n_order; ++oi) scfg.order[oi] = sampling.order[oi];
                            std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                            for (int r = 0; r < DFF_P; ++r) scfg.u[r] = uf(sampler.rng);
                            scfg.q_temp_scale = 1.0f;
                            scfg.q_unfiltered = 0;
                            scfg.keyed = sampler.keyed ? 1 : 0;
                            scfg.seed = sampling.seed;
                            engine.commit_stage0_async(pos, pending_rows);
                            if (!fast_draft->propose_checked(anchor, pos, emb_v, emb_s, out_v, out_s,
                                                             inv_freq, ring_k, ring_v, draft, &scfg, &dist, engine.df_begin))
                                throw qr_error{};
                        } else {
                            engine.commit_stage0_async(pos, pending_rows);
                            if (!fast_draft->propose_checked(anchor, pos, emb_v, emb_s, out_v, out_s,
                                                             inv_freq, ring_k, ring_v, draft, nullptr, &dist, engine.df_begin))
                                throw qr_error{};
                        }
                        if (aborted) {
                            engine.commit_pending(pos, pending_rows, true);
                            pending_rows = 0;
                            why = 2;
                            break;
                        }
                        const int T = dyn_t ? df_pick_T(dist, max_fit_T, smp != nullptr, pos) : max_fit_T;
                        const int n_draft = T - 1;
                        int vtoks[Q4_TMAX] = {};
                        int vbest[Q4_TMAX] = {};
                        vtoks[0] = anchor;
                        for (int k = 0; k < n_draft; ++k) vtoks[1 + k] = draft[k];
                        engine.verify(T, vtoks, pos, pending_rows, smp ? nullptr : vbest,
                                      smp ? topk : nullptr, smp ? topk_h : nullptr, 0);
                        ++st.decode_cycles;
                        tot_df_prop += n_draft;
                        engine.toks.push_back(anchor);
                        int m = 0;
                        int target = 0;
                        if (smp) {
                            load_topk_pinned(sampler, T);
                            if (sampler.keyed) {   // each row's keyed pick against its draft
                                sampler.key0 = pos + 1;
                                for (; m < n_draft; ++m) {
                                    const int t = sampler.sample_row(m);
                                    if (t != draft[m]) { target = t; break; }
                                }
                            } else {
                                std::uniform_real_distribution<double> uniform(0.0, 1.0);
                                std::vector<float> p;
                                int ids[QZ_TOPK];
                                double qv[QZ_TOPK];
                                for (int r = 0; r < n_draft; ++r) {
                                    const int np = sampler.row_chain(r, p);
                                    if (np == 1) p.assign(1, 1.0f);
                                    const int nq = dist.n[r];
                                    const int * qids = dist.ids + r * DFF_TOP;
                                    const float * qprobs = dist.q + r * DFF_TOP;
                                    auto q_of = [&](int tok) -> double {
                                        for (int j = 0; j < nq; ++j)
                                            if (qids[j] == tok) return (double) qprobs[j];
                                        return 0.0;
                                    };
                                    for (int i = 0; i < np; ++i) {
                                        ids[i] = sampler.cand[i].second;
                                        qv[i] = q_of(ids[i]);
                                    }
                                    const double u = uniform(sampler.rng);
                                    const double u2 = uniform(sampler.rng);
                                    const qz_spec_out out = qz_spec_row(ids, p.data(), np, draft[r], q_of(draft[r]), qv, u, u2);
                                    if (out.accepted) {
                                        ++m;
                                    } else {
                                        target = out.id;
                                        break;
                                    }
                                }
                            }
                            if (m == n_draft) target = sampler.sample_row(n_draft);
                        } else {
                            target = vbest[0];
                            while (m < n_draft && target == draft[m]) {
                                ++m;
                                target = vbest[m];
                            }
                        }
                        int retained_draft = 0;
                        for (int k = 0; k < m; ++k) {
                            why = emit(draft[k]);
                            if (why == 1 || why == 2) break;
                            engine.toks.push_back(draft[k]);
                            ++retained_draft;
                            if (st.n_gen == max_new) break;
                        }
                        tot_df_acc += retained_draft;
                        pending_rows = retained_draft;
                        const int n_acc = 1 + retained_draft;
                        if (why != 2) {
                            if ((int) mtp_defer_toks.size() + n_acc > P4_M) {
                                for (int lc = 0; lc < 2; ++lc) { engine.on(Q4_HEAD0 + lc); QR_CHECK(hipStreamSynchronize(fast_draft->C[lc].st)); }
                                flush_mtp_defer();
                            }
                            const size_t base = mtp_defer_toks.size();
                            for (int k = 0; k < n_acc; ++k) mtp_defer_toks.push_back(vtoks[k]);
                            // Chain fill_df + mtp_defer tap copy onto fast_draft->C[lc].st (zero host sync before next propose!).
                            for (int lc = 0; lc < 2; ++lc) {
                                const int c = Q4_HEAD0 + lc;
                                engine.on(c);
                                hipStream_t dst_st = fast_draft->C[lc].st;
                                engine.df_cache->fill(lc, pos, n_acc, dst_st);
                                for (int k = 0; k < n_acc; ++k) {
                                    QR_CHECK(hipMemcpyAsync(engine.P[c].R + (base + k) * HCD,
                                                            engine.Y[c].rows[k].R,
                                                            HCD * sizeof(float), hipMemcpyDeviceToDevice, dst_st));
                                }
                            }
                            engine.commit_df(pos + n_acc);
                        }
                        const double dt_ms = std::chrono::duration<double, std::milli>(clock::now() - rt0).count();
                        tot_df_tok += n_acc;
                        tot_df_rnd += 1;
                        tot_df_ms  += dt_ms;
                        seg_win.add(n_acc, dt_ms, df_win_tok);

                        if (why || st.n_gen == max_new) break;
                        next = target;

                        const double ref_tps = mtp_ref_tps();
                        // judged only once the stretch holds a full window of tokens: with the
                        // adaptive T, df_min_rnds rounds can be as few as 6-10 tokens
                        if (seg_win.rnds >= df_min_rnds && seg_win.seg >= df_win_tok &&
                            seg_win.tps() < sw_margin * ref_tps) {
                            // Transition DFlash2 -> MTP: commit pending target rows + batch-fill MTP KV cache.
                            {
                                qz_stamp(stderr);
                                fprintf(stderr, "  #%d switch df->mtp @pos %d (win %.1f < ref %.1f t/s, df %.2f/rnd)\n",
                                        req_id, (int) engine.toks.size(), seg_win.tps(), sw_margin * ref_tps,
                                        seg_win.rnds > 0 ? (double) seg_win.seg / seg_win.rnds : 0.0);
                            }
                            if (sw_log) {
                                char det[96];
                                std::snprintf(det, sizeof(det), "win_tps=%.1f<%.1f(ref=%.1f)",
                                              seg_win.tps(), sw_margin * ref_tps, ref_tps);
                                qz_sw_seg_log("dflash2", seg_start_pos, seg_win.seg, seg_win.rnds, seg_win.seg_ms, "rate", det);
                            }
                            const auto st0 = clock::now();
                            if (pending_rows > 0) {
                                engine.commit_pending((int) engine.toks.size(), pending_rows);
                                pending_rows = 0;
                            }
                            sw_catchup_ms += std::chrono::duration<double, std::milli>(clock::now() - st0).count();
                            for (int lc = 0; lc < 2; ++lc) { engine.on(Q4_HEAD0 + lc); QR_CHECK(hipStreamSynchronize(fast_draft->C[lc].st)); }
                            flush_mtp_defer();
                            prev_n_acc = 0;
                            for (int lc = 0; lc < Q4_TP; ++lc) draft_hid[lc] = engine.C[Q4_HEAD0 + lc].mtp_hidden;
                            in_df = false;
                            // Exponential backoff on failed probes (exited within 2 * df_win_tok
                            // tokens, the same for T=8 and T=2/3 rounds); reset backoff if
                            // DFlash2 held for a real stretch.
                            if (seg_win.seg <= 2 * df_win_tok) {
                                cur_cooldown = std::min(std::max(1, cur_cooldown * 2), cooldown_cap);
                            } else {
                                cur_cooldown = cooldown_base;
                            }
                            cooldown = cur_cooldown;
                            mtp_full_streak = 0;
                            ++n_switches;
                            seg_win.reset();
                            seg_start_pos = (int) engine.toks.size();
                        }
                    }
                }
                if (seg_win.rnds > 0 && sw_log) {
                    qz_sw_seg_log(in_df ? "dflash2" : "mtp", seg_start_pos, seg_win.seg, seg_win.rnds, seg_win.seg_ms, "end");
                }
                st.n_switch = n_switches;
                st.sw_mtp_ms = tot_mtp_ms;
                st.sw_df_ms = tot_df_ms;
                st.sw_catch_ms = sw_catchup_ms;
                for (int lc = 0; lc < 2; ++lc) { engine.on(Q4_HEAD0 + lc); QR_CHECK(hipStreamSynchronize(fast_draft->C[lc].st)); }
                if (pending_rows > 0) {
                    engine.commit_pending((int) engine.toks.size(), pending_rows);
                    pending_rows = 0;
                }
                if (why != 2) {
                    flush_df_defer();
                    const int callback_stop = flush();
                    if (!why) why = callback_stop;
                }
                if (sw_log || qz_env_on("QZ_RLOG")) {
                    const double tot_ms = tot_mtp_ms + tot_df_ms + sw_catchup_ms;
                    fprintf(stderr,
                            "qwen4 switch: gen=%d switches=%d catchup=%.1fms | "
                            "mtp=%d tok (%d rnd, %.1f t/s, %.2f tok/rnd, acc=%d/%d, pl %d rnd %d acc) | "
                            "df=%d tok (%d rnd, %.1f t/s, %.2f tok/rnd, acc=%d/%d) | "
                            "loop=%.1fms (%.1f t/s)\n",
                            st.n_gen, n_switches, sw_catchup_ms,
                            tot_mtp_tok, tot_mtp_rnd, tot_mtp_ms > 0 ? tot_mtp_tok * 1000.0 / tot_mtp_ms : 0.0,
                            tot_mtp_rnd ? (double) tot_mtp_tok / tot_mtp_rnd : 0.0, tot_mtp_acc, tot_mtp_prop,
                            tot_pl_rnd, tot_pl_acc,
                            tot_df_tok, tot_df_rnd, tot_df_ms > 0 ? tot_df_tok * 1000.0 / tot_df_ms : 0.0,
                            tot_df_rnd ? (double) tot_df_tok / tot_df_rnd : 0.0, tot_df_acc, tot_df_prop,
                            tot_ms, tot_ms > 0 ? (tot_mtp_tok + tot_df_tok) * 1000.0 / tot_ms : 0.0);
                }
            } else if (df_on && max_new > 1) {
                per_round = true;
                df_ran = true;
                st.dspine = 3;
                const bool log = qz_env_on("QZ_RLOG");
                const int max_t = qz_env_int("QZ_QWEN4_DFLASH2_T", 8);
                const bool dyn_t = qz_env_int("QZ_QWEN4_DFLASH2_DYN", 1) != 0;
                int proposals = 0, accepted = 0;
                int n_t2 = 0, n_t3 = 0, n_t4 = 0, n_t8 = 0;
                const char * emb_v[2] = {reinterpret_cast<const char *>(engine.C[Q4_HEAD0].emb_v),
                                         reinterpret_cast<const char *>(engine.C[Q4_HEAD0 + 1].emb_v)};
                const __half * emb_s[2] = {engine.C[Q4_HEAD0].emb_s, engine.C[Q4_HEAD0 + 1].emb_s};
                const char * out_v[2] = {reinterpret_cast<const char *>(engine.C[Q4_HEAD0].out_w.v),
                                         reinterpret_cast<const char *>(engine.C[Q4_HEAD0 + 1].out_w.v)};
                const __half * out_s[2] = {engine.C[Q4_HEAD0].out_w.s, engine.C[Q4_HEAD0 + 1].out_w.s};
                const double * inv_freq[2] = {engine.df_cache->cards[0].freq, engine.df_cache->cards[1].freq};
                const __half * ring_k[2] = {engine.df_cache->cards[0].ring_k, engine.df_cache->cards[1].ring_k};
                const __half * ring_v[2] = {engine.df_cache->cards[0].ring_v, engine.df_cache->cards[1].ring_v};
                if (smp) next = sample(sampler, (int64_t) engine.toks.size());
                int pending_rows = 0;
                while (st.n_gen < max_new && !(why = emit(next)) && st.n_gen < max_new) {
                    if ((why = flush())) break;
                    const int anchor = next;
                    const int pos = (int) engine.toks.size();
                    const int rem = max_new - st.n_gen;
                    const int room = engine.capacity - pos;
                    int max_fit_T = 2;
                    if (max_t >= 8 && rem >= 7 && room >= 8) max_fit_T = 8;
                    else if (max_t >= 4 && rem >= 3 && room >= 4) max_fit_T = 4;
                    else if (room >= 2) max_fit_T = 2;
                    else break;
                    std::array<int, DFF_P> draft{};
                    df_draft_dist dist{};
                    if (smp) {
                        df_samp_cfg scfg{};
                        scfg.temp = sampling.temp;
                        scfg.top_p = sampling.top_p;
                        scfg.min_p = sampling.min_p;
                        scfg.top_k = sampling.top_k;
                        scfg.min_keep = sampling.min_keep;
                        scfg.n_order = sampling.n_order;
                        for (int oi = 0; oi < sampling.n_order; ++oi) scfg.order[oi] = sampling.order[oi];
                        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                        for (int r = 0; r < DFF_P; ++r) scfg.u[r] = uf(sampler.rng);
                        scfg.q_temp_scale = 1.0f;
                        scfg.q_unfiltered = 0;
                        scfg.keyed = sampler.keyed ? 1 : 0;
                        scfg.seed = sampling.seed;
                        engine.commit_stage0_async(pos, pending_rows);
                        if (!fast_draft->propose_checked(anchor, pos, emb_v, emb_s, out_v, out_s,
                                                         inv_freq, ring_k, ring_v, draft, &scfg, &dist, engine.df_begin))
                            throw qr_error{};
                    } else {
                        engine.commit_stage0_async(pos, pending_rows);
                        if (!fast_draft->propose_checked(anchor, pos, emb_v, emb_s, out_v, out_s,
                                                         inv_freq, ring_k, ring_v, draft, nullptr, &dist, engine.df_begin))
                            throw qr_error{};
                    }
                    if (aborted) {
                        engine.commit_pending(pos, pending_rows, true);
                        pending_rows = 0;
                        why = 2;
                        break;
                    }
                    const int T = dyn_t ? df_pick_T(dist, max_fit_T, smp != nullptr, pos) : max_fit_T;
                    if (T == 2) ++n_t2;
                    else if (T == 3) ++n_t3;
                    else if (T == 4) ++n_t4;
                    else ++n_t8;
                    const int n_draft = T - 1;
                    int vtoks[Q4_TMAX] = {};
                    int vbest[Q4_TMAX] = {};
                    vtoks[0] = anchor;
                    for (int k = 0; k < n_draft; ++k) vtoks[1 + k] = draft[k];
                    engine.verify(T, vtoks, pos, pending_rows, smp ? nullptr : vbest,
                                  smp ? topk : nullptr, smp ? topk_h : nullptr, 0);
                    ++st.decode_cycles;
                    proposals += n_draft;
                    engine.toks.push_back(anchor);
                    int m = 0;
                    int target = 0;
                    if (smp) {
                        load_topk_pinned(sampler, T);
                        if (sampler.keyed) {   // each row's keyed pick against its draft
                            sampler.key0 = pos + 1;
                            for (; m < n_draft; ++m) {
                                const int t = sampler.sample_row(m);
                                if (t != draft[m]) { target = t; break; }
                            }
                        } else {
                            std::uniform_real_distribution<double> uniform(0.0, 1.0);
                            std::vector<float> p;
                            int ids[QZ_TOPK];
                            double qv[QZ_TOPK];
                            for (int r = 0; r < n_draft; ++r) {
                                const int np = sampler.row_chain(r, p);
                                if (np == 1) p.assign(1, 1.0f);
                                const int nq = dist.n[r];
                                const int * qids = dist.ids + r * DFF_TOP;
                                const float * qprobs = dist.q + r * DFF_TOP;
                                auto q_of = [&](int tok) -> double {
                                    for (int j = 0; j < nq; ++j)
                                        if (qids[j] == tok) return (double) qprobs[j];
                                    return 0.0;
                                };
                                for (int i = 0; i < np; ++i) {
                                    ids[i] = sampler.cand[i].second;
                                    qv[i] = q_of(ids[i]);
                                }
                                const double u = uniform(sampler.rng);
                                const double u2 = uniform(sampler.rng);
                                const qz_spec_out out = qz_spec_row(ids, p.data(), np, draft[r], q_of(draft[r]), qv, u, u2);
                                if (out.accepted) {
                                    ++m;
                                } else {
                                    target = out.id;
                                    break;
                                }
                            }
                        }
                        if (m == n_draft) target = sampler.sample_row(n_draft);
                    } else {
                        target = vbest[0];
                        while (m < n_draft && target == draft[m]) {
                            ++m;
                            target = vbest[m];
                        }
                    }
                    int retained_draft = 0;
                    for (int k = 0; k < m; ++k) {
                        why = emit(draft[k]);
                        if (why == 1 || why == 2) break;
                        engine.toks.push_back(draft[k]);
                        ++retained_draft;
                        if (st.n_gen == max_new) break;
                    }
                    accepted += retained_draft;
                    pending_rows = retained_draft;
                    if (why != 2 && engine.df_cache) {
                        for (int lc = 0; lc < 2; ++lc) {
                            engine.on(Q4_HEAD0 + lc);
                            engine.df_cache->fill(lc, pos, 1 + retained_draft, fast_draft->C[lc].st);
                        }
                        engine.commit_df(pos + 1 + retained_draft);
                    }
                    if (why || st.n_gen == max_new) break;
                    next = target;
                }
                for (int lc = 0; lc < 2; ++lc) { engine.on(Q4_HEAD0 + lc); QR_CHECK(hipStreamSynchronize(fast_draft->C[lc].st)); }
                if (pending_rows > 0) {
                    engine.commit_pending((int) engine.toks.size(), pending_rows);
                    pending_rows = 0;
                }
                if (why != 2) {
                    const int callback_stop = flush();
                    if (!why) why = callback_stop;
                }
                if (log)
                    fprintf(stderr, "qwen4 dflash2: T<=%d dyn=%d accepted %d/%d proposals (%d cycles, %.2f tok/cycle | T2=%d T3=%d T4=%d T8=%d)\n",
                            max_t, (int) dyn_t, accepted, proposals, st.decode_cycles,
                            st.decode_cycles ? (double) st.n_gen / st.decode_cycles : 0.0,
                            n_t2, n_t3, n_t4, n_t8);
            } else if (engine.use_mtp && (max_new > 1 || rr_live)) {
                per_round = true;
                mtp_ran = true;
                st.dspine = 1;
                qz_sampler draft_sampler;
                draft_sampler.set(smp ? &sampling : nullptr);
                draft_sampler.rng.seed(sampling.seed ^ 0x5bd1e995u);
                draft_sampler.keyed = sampler.keyed;   // the same noise (the seed's) as the target
                if (rr_live) {
                    // the carried round's scalars: the loop re-enters at the round the
                    // yield stopped before, its anchor the prompt's last token
                    next = rr_hdr.next;
                    prev_n_acc = std::min(rr_hdr.prev_n_acc, Q4_MTP_TMAX - 1);
                    last_pos = rr_hdr.last_pos;
                    for (int k = 0; k < prev_n_acc; ++k) {
                        prev_cu_tok[k] = rr_hdr.cu_tok[k];
                        prev_cu_pos[k] = rr_hdr.cu_pos[k];
                        for (int c = 0; c < Q4_TP; ++c) {
                            prev_cu[c].tok[k] = rr_hdr.cu_tok[k];
                            prev_cu[c].pos[k] = rr_hdr.cu_pos[k];
                            prev_cu[c].hid[k] = engine.Y[Q4_HEAD0 + c].rows[k].R;
                            prev_cu_hid[c][k] = engine.Y[Q4_HEAD0 + c].rows[k].R;
                        }
                    }
                    for (int c = 0; c < Q4_TP; ++c) draft_hid[c] = engine.Y[Q4_HEAD0 + c].rows[prev_n_acc].R;
                } else next = smp ? sample(sampler, (int64_t) engine.toks.size()) : next;
                ++st.decode_cycles;
                int fixed_T = 0;
                if (const char * ev = getenv("QZ_QWEN4_MTP")) {
                    const int v = atoi(ev);
                    if (v >= 2 && v <= 3) fixed_T = v;
                }
                const bool keyed_t3 = smp && sampler.keyed && qz_link == QZ_LINK_P2P;
                const bool can_t3 = !smp || keyed_t3;
                // On TP4 (Q4_TP == 4), T=2 (6.01 ms verify + 0.47 ms draft) beats T=3 on prose; opt into T=3 via QZ_QWEN4_MTP=3.
                const bool allow_t3 = (Q4_TP == 4) ? (fixed_T == 3) : can_t3;
                int cur_T = fixed_T ? (can_t3 ? fixed_T : 2) : (allow_t3 ? 3 : 2);
                const int pl_max_t = engine.use_verify ? pl_max_t_cfg() : 0;
                int proposals = 0, accepted = 0, pl_hits = 0, pl_acc = 0;
                // a carried round's anchor was the earlier slice's last token: not emitted again
                bool emitted = rr_live;
                while (st.n_gen < max_new && (emitted || !(why = emit(next))) && st.n_gen < max_new) {
                    emitted = false;
                    if ((why = flush())) break;   // the last round's tokens + this anchor
                    // the round boundary: the anchor is emitted, no round is pending; a
                    // yield here carries the round, the resume re-enters the loop (not after a
                    // prompt-lookup round wider than the carried rows). An image request's
                    // resume rebuilds its image rows and rope in generate.
                    if (prev_n_acc < Q4_MTP_TMAX && yield_flag.load()) { why = 5; break; }
                    const int32_t anchor = next;
                    const int pos = (int) engine.toks.size();
                    last_pos = pos;
                    int vtoks[Q4_TMAX] = {anchor};
                    int vbest[Q4_TMAX] = {};
                    const int T = std::min(cur_T, std::max(2, engine.capacity - pos));
                    int round_draft = T - 1;
                    const int T_run = pl_plan(pl_max_t, std::max(2, engine.capacity - pos), anchor, pos,
                                              prev_n_acc, vtoks);
                    const bool pl_round = T_run > 2;
                    bool gpu_sampled = false;
                    if (T_run == 0) {
                        // the plain round: the fused MTP + verify (greedy), the head's draw (sampled)
                        if (!win.grow(seq, pos, T - 1)) { why = -1; break; }
                        if (smp) {
                            if (sampler.keyed && qz_link == QZ_LINK_P2P) {
                                q4c_samp_cfg sc{};
                                sc.temp = sampling.temp; sc.top_p = sampling.top_p; sc.min_p = sampling.min_p;
                                sc.top_k = sampling.top_k; sc.min_keep = sampling.min_keep;
                                sc.n_order = sampling.n_order; sc.seed = sampling.seed;
                                for (int oi = 0; oi < sampling.n_order; ++oi) sc.order[oi] = sampling.order[oi];
                                gpu_sampled = (Q4_PP == 1);
                                engine.mtp_and_verify_keyed(T, prev_n_acc, prev_cu, anchor, pos, draft_hid, sc, vtoks + 1, topk, topk_h, gpu_sampled ? vbest : nullptr);
                            } else {
                                engine.commit_stage0_async(pos, prev_n_acc);
                                engine.launch_mtp(prev_n_acc, prev_cu, anchor, pos, draft_hid, 1, nullptr, topk, topk_h);
                                vtoks[1] = sample_pinned(draft_sampler, pos + 1);
                                engine.verify(2, vtoks, pos, prev_n_acc, nullptr, topk, topk_h, 0);
                            }
                        } else {
                            engine.mtp_and_verify(T, prev_n_acc, prev_cu, anchor, pos, draft_hid, vtoks + 1, vbest);
                        }
                    } else {
                        // the lookup round, or the head's T=2 round after a wide one (the head ran)
                        if (!win.grow(seq, pos, T_run - 1)) { why = -1; break; }
                        if (smp && !pl_round) vtoks[1] = sample(draft_sampler, pos + 1);   // the head's logits
                        round_draft = T_run - 1;
                        if (pl_round) ++pl_hits;
                        engine.verify(T_run, vtoks, pos, prev_n_acc, smp ? nullptr : vbest,
                                      smp ? topk : nullptr, smp ? topk_h : nullptr);
                    }
                    ++st.decode_cycles;
                    proposals += round_draft;
                    engine.toks.push_back(anchor);
                    if (smp && !gpu_sampled && (pl_round || (T_run == 0 && T > 2))) {
                        int target = 0;
                        const int tv = pl_round ? T_run : T;
                        const int m = pl_accept_sampled(tv, vtoks, pos, &target, true);
                        prev_n_acc = m;
                        accepted += m;
                        if (pl_round) pl_acc += m;
                        else if (!fixed_T && allow_t3) cur_T = (m == 0) ? 2 : 3;
                        for (int k = 0; k < m; ++k) {
                            engine.toks.push_back(vtoks[k + 1]);
                            keep_row(k, vtoks[k + 1], pos + 1 + k);
                            why = emit(vtoks[k + 1]);
                            if (why || st.n_gen == max_new) break;
                        }
                        if (why || st.n_gen == max_new) break;
                        for (int c = 0; c < Q4_TP; ++c) draft_hid[c] = engine.Y[Q4_HEAD0 + c].rows[m].R;
                        next = target;
                    } else if (smp && !gpu_sampled) {
                        load_topk_pinned(sampler, 2);
                        const qz_spec_out result = accept_loaded(sampler, draft_sampler, vtoks[1], pos + 1);
                        prev_n_acc = result.accepted ? 1 : 0;
                        if (T_run == 0 && !fixed_T && allow_t3) cur_T = result.accepted ? 3 : 2;
                        if (result.accepted) {
                            engine.toks.push_back(vtoks[1]);
                            keep_row(0, vtoks[1], pos + 1);
                            for (int c = 0; c < Q4_TP; ++c) draft_hid[c] = engine.Y[Q4_HEAD0 + c].rows[1].R;
                            ++accepted;
                            why = emit(vtoks[1]);
                            if (why || st.n_gen == max_new) break;
                            sampler.key0 = pos + 1;
                            next = sampler.sample_row(1);
                        } else {
                            for (int lc = 0; lc < Q4_TP; ++lc) draft_hid[lc] = engine.Y[Q4_HEAD0 + lc].rows[0].R;
                            next = result.id;
                        }
                    } else {
                        int m = 0;
                        int target = vbest[0];
                        while (m < round_draft && target == vtoks[m + 1]) {
                            ++m;
                            target = vbest[m];
                        }
                        prev_n_acc = m;
                        accepted += m;
                        if (pl_round) pl_acc += m;
                        else if (T_run == 0 && !fixed_T && allow_t3) cur_T = (m == 0) ? 2 : 3;
                        for (int k = 0; k < m; ++k) {
                            engine.toks.push_back(vtoks[k + 1]);
                            keep_row(k, vtoks[k + 1], pos + 1 + k);
                            why = emit(vtoks[k + 1]);
                            if (why || st.n_gen == max_new) break;
                        }
                        if (why || st.n_gen == max_new) break;
                        for (int lc = 0; lc < Q4_TP; ++lc) draft_hid[lc] = engine.Y[Q4_HEAD0 + lc].rows[m].R;
                        next = target;
                    }
                }
                if (why != 2) {
                    const int f = flush();
                    if (!why) why = f;
                }
                if (qz_env_on("QZ_RLOG"))
                    fprintf(stderr, "qwen4: MTP(T=%d, PL<=%d) accepted %d/%d proposals (pl_rounds=%d, pl_acc=%d)\n",
                            cur_T, pl_max_t, accepted, proposals, pl_hits, pl_acc);
            } else {
                for (int i = 0; i < max_new; ++i) {
                    if (aborted) { why = 2; break; }
                    if (i > 0) {
                        if (!win.grow(seq, n_prompt + i - 1, 1)) { why = -1; break; }   // this step's row
                        next = engine.step(next, n_prompt + i - 1);
                    }
                    if (smp) next = sample(sampler, (int64_t) engine.toks.size());
                    ++st.decode_cycles;
                    why = emit(next);
                    if (why) break;
                    // the round boundary: the emitted token's row is the continuation's last
                    // prompt row, recomputed by the resume's step.
                    if (yield_flag.load()) { why = 5; break; }
                }
            }
            if (why == 5) res.yielded = true;   // the swap-out parks the sequence for the resume
            // The decode-end snapshot, behind the yield opt-in, at the last row the request
            // can speak for, keys extended by the emitted tokens (+ the stop id). A greedy
            // MTP yield carries the round: nothing is committed, the snapshot holds the
            // loop's state after its last round and the resume re-enters the loop there
            // (recomputing a row cannot be exact: rounds would realign). Otherwise the last
            // round's lazy state (the GDN / PLE replay rows, the MTP K/V catch-up) goes into
            // the persistent state first and the resume recomputes the last row. The plain
            // path with the MTP layer on (max_new <= 1) takes none: its decoded rows have no
            // MTP entries for the prefill tail, so the swap-out saves the prefill's snapshots.
            if (!prefix.slots.empty() && (why == 0 || why == 1 || why == 5) &&
                (!gen.empty() || stop_tok) && (mtp_ran || !engine.use_mtp)) {
                const auto commit_tail = [&]() -> bool {
                    const int f = n_prompt + (int) gen.size() - (stop_tok ? 0 : 1);
                    const int32_t tok_f = stop_tok ? stop_tok : gen.back();
                    win.grow(seq, f, 1);   // the commit's MTP row at f (a no-op at npg 0)
                    for (int32_t g : gen) prefix.keys.push_back((uint64_t) (uint32_t) g);
                    if (stop_tok) prefix.keys.push_back((uint64_t) (uint32_t) stop_tok);
                    // the carried snapshots resident so far are superseded by this one:
                    // their state is mid-replay, nothing else may restore them
                    carried_slot(nullptr);
                    if (mtp_ran && why == 5 && (!smp || sampler.keyed) && last_pos >= 0) {   // keyed sampling holds no RNG state
                        // the round rides along as it is: the replay stays staged and
                        // the MTP catch-up stays with the round (its own launch_mtp), so
                        // the resume re-enters the loop at the round instead of recomputing
                        // row f - nothing is committed, `recurrent` and `mtp_hidden` go as
                        // they are, the next verify commits the pending rows as usual
                        q4_round_hdr h{};
                        h.magic = Q4_ROUND_MAGIC;
                        h.req = req_id;
                        h.pos = f;
                        h.hash = qz_pcache::owner_hash(prefix.keys.data(), (size_t) (f + 1) * sizeof(uint64_t));
                        h.prev_n_acc = prev_n_acc;
                        h.last_pos = last_pos;
                        h.next = tok_f;
                        for (int k = 0; k < h.prev_n_acc; ++k) {
                            h.cu_tok[k] = prev_cu[0].tok[k];
                            h.cu_pos[k] = prev_cu[0].pos[k];
                        }
                        round_gather(h);
                        prefix.take(f);
                        return true;
                    }
                    if (mtp_ran) {
                        // the replay rows f - k .. f - 1: exactly the rows the next verify's
                        // lazy replay would commit, in its order, and the MTP entries the
                        // next round's catch-up would write (the row at f is the resume's
                        // prefill tail's, its mtp_fill rewrites it)
                        const int k = std::min(prev_n_acc, std::max(0, f - 1 - last_pos));
                        if (k > 0) {
                            engine.commit_pending(f, k);
                            const float * hid[Q4_TP];
                            for (int lc = 0; lc < Q4_TP; ++lc) hid[lc] = engine.Y[Q4_HEAD0 + lc].rows[k].R;
                            flush_and_mtp(k, tok_f, f, hid, nullptr);
                        }
                        if (last_pos >= 0)   // the hidden of row f - 1 for the next mtp_fill
                            for (int lc = 0; lc < Q4_TP; ++lc) {
                                const int c = Q4_HEAD0 + lc;
                                engine.on(c);
                                QR_CHECK(hipMemcpyAsync(engine.C[c].mtp_hidden, engine.Y[c].rows[k].R,
                                                         HCD * sizeof(float), hipMemcpyDeviceToDevice, engine.P[c].st));
                            }
                    } else if (df_ran) {
                        // Fused DFlash2 already committed its pending GDN/PLE/draft rows at loop exit.
                        // Only take a decode-end snapshot when engine.toks matches the exact snapshot row f.
                        if ((int) engine.toks.size() != f) return false;
                    } else if (stop_tok && !gen.empty()) {
                        // the plain path never fed the last emitted token: one step makes the
                        // live state the state after row f - 1 (nothing emitted: the
                        // prefill's state already is it)
                        engine.step(gen.back(), f - 1);
                    }
                    prefix.take(f);
                    return true;
                };
                // a yield's snapshot supersedes this request's previous one (qz_seq_yield);
                // a clean end's live state sits at the claim row
                if (why == 5) qz_seq_yield(prefix, res, commit_tail);
                else res.live_ok = commit_tail();
            }
            st.decode_ms = std::chrono::duration<double, std::milli>(clock::now() - decode).count();
            return finish(why);
        } catch (const qr_error &) {
            failed = true;
            return finish(-1);
        }
    }

private:
    std::unique_ptr<q4_df_fast> fast_draft;
    std::atomic<bool> aborted{false};
    bool failed = false;
    float2 * topk[Q4_TP] = {};
    float2 * topk_h[Q4_TP] = {};   // pinned: a wide round's candidates (read_topk_wide)

    qz_pcache prefix;
    std::vector<uint64_t> df_keys;   // the DFlash2 path's row keys of the last prompt
    int message_start = -1;
    int batch_cap = -1;
    bool batch_resident = false;
    q4_bslot bs[Q4_BMAX];

    // the store's positional arrays in the gathered page block, per card
    struct seq_buf { char * dev; size_t off, slice; };
    std::vector<seq_buf> seq_bufs[QZ_NC];
    size_t seq_page_bytes[QZ_NC] = {}, seq_blob_bytes = 0;

    // the carried round: the loop's state between rounds gathered into one block per
    // card (the staged GDN / PLE replay of the pending rows, the round's three hidden
    // rows), riding in a pcache blob and the store's blob like `recurrent`; rr holds the
    // scalars a prefill that restored one hands generate
    std::vector<seq_buf> round_bufs[QZ_NC];
    float * round_dev[QZ_NC] = {};
    size_t round_bytes = 0;
    q4_round_hdr rr_hdr{};
    bool rr_live = false;

    // the round blob's piece table and its device block: the pieces are the staged rows
    // the next round reads before it writes any of them (verify's lazy replay over
    // gdn_rep_y / conv / ba and ple_pending, the catch-up hiddens prev_cu.hid and the
    // draft input draft_hid, i.e. rows[0..prev_n_acc].R)
    void round_init() {
        for (int c = 0; c < QZ_NC; ++c) {
            engine.on(c);
            size_t off = sizeof(q4_round_hdr);   // the header, then the pieces, the same layout per card
            auto add = [&](const void * dev, size_t bytes) {
                round_bufs[c].push_back({ (char *) dev, off, bytes });
                off += bytes;
            };
            for (int il = 0; il < NL; ++il)
                if (engine.Y[c].h.L[il].gdn_rep_y) {
                    add(engine.Y[c].h.L[il].gdn_rep_y, (size_t) (Q4_MTP_TMAX - 1) * QR_CCHL * sizeof(float));
                    add(engine.Y[c].h.L[il].gdn_rep_conv, (size_t) (Q4_MTP_TMAX - 1) * QR_CCHL * sizeof(float));
                    add(engine.Y[c].h.L[il].gdn_rep_ba, (size_t) (Q4_MTP_TMAX - 1) * 2 * QR_HVL * sizeof(float));
                }
            add(engine.Y[c].h.ple_pending, (size_t) (Q4_MTP_TMAX - 1) * HCD * sizeof(float));
            add(engine.C[c].R, (size_t) HCD * sizeof(float));          // rows[0].R, the anchor's hidden
            add(engine.Y[c].rows[1].R, (size_t) HCD * sizeof(float));
            add(engine.Y[c].rows[2].R, (size_t) HCD * sizeof(float));
            round_bytes = off;
        }
        for (int c = 0; c < QZ_NC; ++c) {
            engine.on(c);
            round_dev[c] = engine.alloc<float>(round_bytes / sizeof(float), false);
        }
    }

    // The carried snapshots among the slots (a header claiming its slot's own position; a
    // stale header riding in an ordinary slot's round blob leaves that slot ordinary).
    // Returns the one that is exactly k's continuation (this request, all of k but the
    // anchor) and drops every other: their state is mid-replay. k null: drops them all.
    qz_pcache::slot * carried_slot(const std::vector<uint64_t> * k) {
        if (!round_dev[0]) return nullptr;
        prefix.settle();   // a slot's round blob may still be copying
        const int n = k ? (int) k->size() : 0;
        const uint64_t ch = k ? qz_pcache::owner_hash(k->data(), (size_t) n * sizeof(uint64_t)) : 0;
        qz_pcache::slot * keep = nullptr;
        for (auto & sn : prefix.slots) {
            if (sn.pos < 0) continue;
            const q4_round_hdr & h = * (const q4_round_hdr *) sn.host[0][2];
            if (h.magic != Q4_ROUND_MAGIC || h.pos != sn.pos) continue;
            if (k && h.req == req_id && sn.pos == n - 1 && h.hash == ch) keep = &sn;
            else sn.pos = -1;
        }
        return keep;
    }

    // the round's pieces into the blob's block, stream-ordered before the snapshot's D2H
    void round_gather(const q4_round_hdr & h) {
        for (int c = 0; c < QZ_NC; ++c) {
            engine.on(c);
            QR_CHECK(hipMemcpyAsync(round_dev[c], &h, sizeof h, hipMemcpyHostToDevice, engine.P[c].st));
            for (const auto & b : round_bufs[c])
                QR_CHECK(hipMemcpyAsync((char *) round_dev[c] + b.off, b.dev, b.slice,
                                        hipMemcpyDeviceToDevice, engine.P[c].st));
        }
    }

    // the blob's block back into the engine's pieces (the blobs were queued to the block
    // first, the same streams), and the scalars into rr
    void round_scatter(const q4_round_hdr & h) {
        rr_hdr = h;
        rr_live = true;
        for (int c = 0; c < QZ_NC; ++c) {
            engine.on(c);
            for (const auto & b : round_bufs[c])
                QR_CHECK(hipMemcpyAsync(b.dev, (const char *) round_dev[c] + b.off, b.slice,
                                        hipMemcpyDeviceToDevice, engine.P[c].st));
        }
    }

    // the sequence store's hooks: every positional per-row buffer the engine keeps on both
    // cards (the trunk full-attention K/V, the QSA raw and pooled keys of every indexed
    // layer, the MTP layer's K/V and QSA keys), gathered into one contiguous block per
    // 64-row page, and the fixed state (the recurrent blob, the MTP input hidden). The
    // identity page mapping: no pool, ensure/commit/map/grow touch nothing at npg 0.
    void store_init() {
        for (int c = 0; c < QZ_NC; ++c) {
            engine.on(c);
            size_t off = 0;
            auto add = [&](const void * dev, size_t slice) {
                seq_bufs[c].push_back({ (char *) dev, off, slice });
                off += slice;
            };
            for (int il = 0; il < (engine.use_mtp ? NLA : NL); ++il)
                if (is_attn(il) && q4_owns_layer(c, il)) {
                    if (engine.kv_q8) {
                        add(engine.C[c].kc_q[il], (size_t) 64 * HD * sizeof(int8_t));
                        add(engine.C[c].kc_s[il], (size_t) 64 * (HD / 32) * sizeof(__half));
                        add(engine.C[c].vc_q[il], (size_t) 64 * HD * sizeof(int8_t));
                        add(engine.C[c].vc_s[il], (size_t) 64 * (HD / 32) * sizeof(__half));
                    } else {
                        add(engine.C[c].kc[il], (size_t) 64 * HD * sizeof(__half));
                        add(engine.C[c].vc[il], (size_t) 64 * HD * sizeof(__half));
                    }
                    if (engine.sparse_attention) {
                        add(engine.C[c].ly[il].index.raw, (size_t) 64 * IDXD * sizeof(__half));
                        // a pool row holds CRATIO rows; a page holds 64 / CRATIO whole groups,
                        // so a page-granular save never splits one
                        add(engine.C[c].ly[il].index.pooled, (size_t) (64 / CRATIO) * IDXD * sizeof(__half));
                    }
                }
            seq_page_bytes[c] = seq_bufs[c].empty() ? 0 : seq_bufs[c].back().off + seq_bufs[c].back().slice;
        }
        seq_blob_bytes = QR_RECURRENT * sizeof(float) + (engine.use_mtp ? HCD * sizeof(float) : 0)
                       + (round_dev[0] ? round_bytes : 0);
        qz_seq_store::hooks sh;
        sh.kv_page_bytes = [this](int c) { return seq_page_bytes[c]; };
        sh.kv_buffers = [](int) { return 1; };   // the block is the gathered page
        sh.kv_copy = [this](int i, const int * phys, int np, void * host, int dir, hipStream_t stm) {
            QR_CHECK(hipSetDevice(qz_dev_of(i)));
            const size_t pb = seq_page_bytes[i];
            for (int j = 0; j < np;) {               // a run of consecutive pages per copy
                const int ph = phys[j];
                int n = 1;
                while (j + n < np && phys[j + n] == ph + n) n++;
                for (const auto & b : seq_bufs[i]) {   // the host pages are strided, the device run is not
                    char * dev = b.dev + (size_t) ph * b.slice;
                    char * ho = (char *) host + (size_t) j * pb + b.off;
                    if (dir == qz_seq_store::D2H)
                        QR_CHECK(hipMemcpy2DAsync(ho, pb, dev, b.slice, b.slice, n,
                                                  hipMemcpyDeviceToHost, stm));
                    else
                        QR_CHECK(hipMemcpy2DAsync(dev, b.slice, ho, pb, b.slice, n,
                                                  hipMemcpyHostToDevice, stm));
                }
                j += n;
            }
        };
        sh.page_dup = [this](int i, int src, int dst, hipStream_t stm) {
            QR_CHECK(hipSetDevice(qz_dev_of(i)));
            for (const auto & b : seq_bufs[i])
                QR_CHECK(hipMemcpyAsync(b.dev + (size_t) dst * b.slice, b.dev + (size_t) src * b.slice,
                                        b.slice, hipMemcpyDeviceToDevice, stm));
        };
        sh.bind = [this](const std::vector<int> & tab) {
            const int n_logical = (int) engine.C[0].ptab_h.size();
            const int trash = engine.C[0].pool_pages - 1;
            for (int c = 0; c < QZ_NC; ++c) {
                engine.on(c);
                QR_CHECK(hipDeviceSynchronize());
                auto & ph = engine.C[c].ptab_h;
                for (int p = 0; p < n_logical; ++p)
                    ph[p] = (p < (int) tab.size() && tab[p] >= 0) ? tab[p] : trash;
                QR_CHECK(hipMemcpy(engine.C[c].ptab_d, ph.data(), (size_t) n_logical * sizeof(int), hipMemcpyHostToDevice));
            }
        };
        sh.blob_bytes = [this](int) { return seq_blob_bytes; };
        sh.blob_copy = [this](int i, void * host, int dir, hipStream_t stm) {   // recurrent, mtp_hidden, the round
            QR_CHECK(hipSetDevice(qz_dev_of(i)));
            const size_t rb = QR_RECURRENT * sizeof(float);
            const size_t hb = engine.use_mtp ? HCD * sizeof(float) : 0;
            char * hd = (char *) host;
            if (dir == qz_seq_store::D2H) {
                QR_CHECK(hipMemcpyAsync(hd, engine.C[i].recurrent, rb, hipMemcpyDeviceToHost, stm));
                if (engine.use_mtp)
                    QR_CHECK(hipMemcpyAsync(hd + rb, engine.C[i].mtp_hidden, hb, hipMemcpyDeviceToHost, stm));
                if (round_dev[0])
                    QR_CHECK(hipMemcpyAsync(hd + rb + hb, round_dev[i], round_bytes, hipMemcpyDeviceToHost, stm));
            } else {
                QR_CHECK(hipMemcpyAsync(engine.C[i].recurrent, hd, rb, hipMemcpyHostToDevice, stm));
                if (engine.use_mtp)
                    QR_CHECK(hipMemcpyAsync(engine.C[i].mtp_hidden, hd + rb, hb, hipMemcpyHostToDevice, stm));
                if (round_dev[0])
                    QR_CHECK(hipMemcpyAsync(round_dev[i], hd + rb + hb, round_bytes, hipMemcpyHostToDevice, stm));
            }
        };
        // the MTP catch-up state is rebuilt from every prompt; a swap invalidates nothing of it
        sh.invalidate_drafter = [](int) {};
        // the swap policy's model pieces: the message boundary, and the entry blob
        // (recurrent, mtp_hidden, the round) into the pcache slot, host to host
        swap_hk.boundary = message_start;
        swap_hk.images = true;   // image rows keyed by content; generate rebuilds the image rope at a resume
        // a yielded sequence resumes exact only from its own rows (no page binds at phase 1)
        swap_hk.min_host_rows = 1;
        swap_hk.restore_blob = [this](int i, const char * b, int, qz_pcache::slot & sn) {
            const size_t rb = QR_RECURRENT * sizeof(float);
            const size_t hb = engine.use_mtp ? HCD * sizeof(float) : 0;
            memcpy(sn.host[i][0], b, rb);
            if (engine.use_mtp) memcpy(sn.host[i][1], b + rb, hb);
            if (round_dev[0]) memcpy(sn.host[i][2], b + rb + hb, round_bytes);
        };
        hipStream_t streams[QZ_NC];
        for (int c = 0; c < QZ_NC; ++c) streams[c] = engine.P[c].st;
        if (!seq.init(sh, QZ_NC, streams)) {
            fprintf(stderr, "qwen4: sequence store off (no host staging or QZ_KV_STORE=0)\n");
            return;
        }
        if (qz_env_int("QZ_KV_POOL", 1) != 0) {
            const int n = engine.C[0].pool_pages - 1;
            const int cap = qz_env_int("QZ_KV_POOL_PAGES", n);
            seq.init_pool(std::max(1, std::min(n, cap)), n);
            seq.live_keys = &prefix.keys;
            fprintf(stderr, "qwen4: VRAM KV page pool on: %d pages (%d rows)\n", seq.npg, seq.npg * 64);
        }
    }

    void reset() {
        engine.toks.clear();
        // Full attention and QSA use positional caches. A new prefill overwrites
        // their rows before any query can see them.
        for (int c = 0; c < QZ_NC; ++c) {
            engine.on(c);
            QR_CHECK(hipMemsetAsync(engine.C[c].recurrent, 0, QR_RECURRENT * sizeof(float), engine.P[c].st));
            if (engine.use_mtp)
                QR_CHECK(hipMemsetAsync(engine.C[c].mtp_hidden, 0, HCD * sizeof(float), engine.P[c].st));
        }
    }

    void sync_prefill() {
        engine.sync_prefill();
    }

    int prefill(const int32_t * prompt, int n, const std::vector<uint64_t> & k, qz_stats & st,
                const q4_mm_view * mm = nullptr) {
        if (!q40_batched_prefill()) {
            reset();
            sync_prefill();
            st.prefill_cycles = n;
            return engine.run_prompt(prompt, n);
        }

        // progress: one stamped line per chunk, once the prompt has more than one chunk
        // of new rows (a cached or short prompt stays quiet). The chunk loops below call
        // pf_line after each chunk; the snapshot path hands it to the prefix cache.
        const auto pf_t0 = std::chrono::steady_clock::now();
        auto pf_tc = pf_t0;
        int pf_prev = 0;
        bool pf_on = false;
        auto pf_line = [&](int b, int total) {
            if (!pf_on) return;
            sync_prefill();
            const auto t = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t - pf_tc).count();
            qz_stamp(stderr);
            fprintf(stderr, "#%d prefill %d/%d %.0f t/s %.1f s\n", req_id, b, total,
                    ms > 0.0 ? 1000.0 * (b - pf_prev) / ms : 0.0,
                    std::chrono::duration<double>(t - pf_t0).count());
            pf_tc = t;
            pf_prev = b;
        };

        // with batching on, the store's path below (its parks and restores, the batch's
        // enters); the drafter's context restarts there at the restored row
        if (engine.df_cache && max_batch() < 2) {
            // DFlash2 prefix reuse: only restore a snapshot when the draft KV ring
            // still holds every row needed for the new prompt's sliding window.
            // The match runs on the row keys, not the token ids: every image row has
            // the same token id, so two prompts with different images behind the same
            // text would match everywhere. df_keys holds the keys of the last prompt's
            // rows (an image row: its image's content hash mixed with the row); rows
            // past it are the decode's tokens, text rows by construction.
            const int end = n - 1;
            const int draft_floor = std::max(0, n - DF_KV_WINDOW);
            const int lim = std::min((int) engine.toks.size(), n);
            int common = 0;
            while (common < lim && engine.toks[common] == prompt[common] &&
                   (common < (int) df_keys.size() ? df_keys[common] == k[common]
                                                  : k[common] == (uint64_t) (uint32_t) prompt[common]))
                ++common;
            qz_pcache::slot * use = nullptr;
            for (auto & slot : prefix.slots) {
                const int pos = slot.pos;
                if (pos <= 0 || pos > common || pos > end) continue;
                if (pos != end && pos % P4_M != 0 && prompt[pos] != message_start) continue;
                if (!engine.can_restore_df(pos, draft_floor)) continue;
                if (!use || pos > use->pos) use = &slot;
            }
            const int start = use ? use->pos : 0;
            df_keys = k;   // rows below start match it; the chunks below write the rest
            engine.restore_df(start, draft_floor);
            prefix.forget_past(start);
            if (use) {
                prefix.restore(*use);
                engine.toks.resize(start);
            } else {
                reset();
            }
            st.n_cached = start;
            if (!prefix.slots.empty()) {
                prefix.owner = owner_req.empty() ? 0 : qz_pcache::owner_hash(owner_req.data(), owner_req.size());
                const int * head = std::find(prompt + 1, prompt + n, message_start);
                prefix.head = head < prompt + n ? (int) (head - prompt) : -1;
            }
            pf_on = end - start > P4_M;
            pf_prev = start;
            for (int a = start; a < end && !aborted;) {
                const int limit = std::min(end, (a / P4_M + 1) * P4_M);
                const int b = (int) (std::find(prompt + a + 1, prompt + limit, message_start) - prompt);
                engine.chunk(prompt + a, a, b - a, draft_floor, mm);
                ++st.prefill_cycles;
                if (!prefix.slots.empty()) prefix.take(b);
                pf_line(b, end);
                a = b;
            }
            return prefill_tail(prompt, end, st, mm);
        }

        // the prefix cache off: today's loop (its pcache steps are no-ops over the empty
        // slots, and the store stays off: its restores go through the slots)
        if (prefix.slots.empty()) {
            const int end = n - 1;
            reset();
            st.n_cached = 0;
            pf_on = end > P4_M;
            for (int a = 0; a < end && !aborted;) {
                const int limit = std::min(end, (a / P4_M + 1) * P4_M);
                const int b = (int) (std::find(prompt + a + 1, prompt + limit, message_start) - prompt);
                engine.chunk(prompt + a, a, b - a, 0, mm);
                ++st.prefill_cycles;
                pf_line(b, end);
                a = b;
            }
            return prefill_tail(prompt, end, st, mm);
        }

        // Every request uses the same chunk boundaries for a matching prefix: message
        // starts and absolute P4_M multiples, the last chunk ending at n - 1 (the shrink
        // hook below; the core's own head cut and mid staging stay off: boundary -1,
        // tail n - 1). The resident sequence goes to the store before this prompt
        // overwrites its rows, then the deepest stored history back if it beats the
        // resident snapshots (qz_seq_enter), so pc.prefill's match finds both.
        const int end = n - 1;
        const std::atomic<int> * const yfl = &yield_flag;
        if (hand.on) {   // the batch's last stream: its own continuation takes the slot as is
            if (hand.req == req_id && batch_cap < 0 && end == hand.f && (int) k.size() == n &&
                (int) hand.keys.size() == n && std::equal(hand.keys.begin(), hand.keys.end(), k.begin()))
                return adopt_hand(prompt, n, k, st, mm);
            park_hand();
        }
        if (batch_resident) {
            batch_resident = false;
            res.live_ok = false;
            res.yielded = false;
            res.req = req_id;
        } else {
            qz_seq_begin(seq, prefix, swap_hk, res, k, req_id);
        }
        qz_seq_enter(seq, prefix, swap_hk, k, n, owner_req);
        // a yield's snapshot can carry the round it stopped before: only this request's
        // exact continuation resumes it, every other carried slot is dropped
        qz_pcache::slot * csn = carried_slot(&k);
        const qz_pcache::slot * pre = prefix.match(k, n);   // the failure path's n_cached
        const int pre_start = pre ? pre->pos : 0;
        // the drafter's context window: empty at the restored row (its rows below may be
        // another sequence's: a batch's, a parked one's), the chunks and then the decode's
        // MTP rounds refill it; until it holds enough, the switch stays on MTP
        if (engine.df_cache) engine.restore_df(pre_start, pre_start);
        qz_pcache::hooks h;
        h.reset = [&] { reset(); };   // engine.toks cleared inside
        h.restored = [&] {   // the blobs are stream-ordered before the chunks; a carried
            if (csn) round_scatter(* (const q4_round_hdr *) csn->host[0][2]);   // round's pieces back
        };
        bool mapped = false;
        h.chunk = [&](int a, int b, int) {
            if (aborted || enter_aborted() || yfl->load()) return -1;   // 0b: an abort or a yield keeps the cache
            if (!win.map(seq, mapped, a)) return -1;
            // the history the chunk extends is this prompt's: a toks of the same length can
            // be another request's (the previous resident's), so the contents are compared
            if (!q40_toks_are(engine.toks, prompt, a)) engine.toks.assign(prompt, prompt + a);
            // entering a running batch: while a stream decodes, the chunk runs in pieces
            // of QZ_Q4_PF_SUB rows (a multiple of 64) with one batch round before each, so
            // the running streams wait one piece at a time. The core's chunk ends (its
            // snapshots) do not move. An abort or yield was checked above: a started
            // chunk ends.
            static const int sub = std::max(64, qz_env_int("QZ_Q4_PF_SUB", 1024) / 64 * 64);
            bool ticking = false;
            if (batch_tick) {
                sync_prefill();   // the batch's persistent kernel needs every CU
                ticking = batch_tick();
            }
            for (int x = a; x < b;) {
                const int y = ticking ? std::min(b, x + sub) : b;
                engine.chunk(prompt + x, x, y - x, 0, mm);
                ++st.prefill_cycles;
                x = y;
                if (ticking && x < b) {
                    sync_prefill();
                    ticking = batch_tick();
                }
            }
            return 0;
        };
        h.sync = [&] { sync_prefill(); };
        h.prog = [&](int b, int total, double tps, double tot_s) {
            qz_stamp(stderr);
            fprintf(stderr, "#%d prefill %d/%d %.0f t/s %.1f s\n", req_id, b, total, tps, tot_s);
        };
        h.aborted = [&] { return aborted || enter_aborted() || yfl->load(); };
        h.shrink = [&](int a, int b) {   // today's boundary: the first message start in
            const int limit = std::min(b, (a / P4_M + 1) * P4_M);   // (a, the next P4_M multiple)
            const int ms = (int) (std::find(prompt + a + 1, prompt + limit, message_start) - prompt);
            return ms < limit ? ms : limit;
        };
        const int start = prefix.prefill(prompt, n, k, -1, P4_M, n - 1, h);
        if (start < 0) {
            st.n_cached = pre_start;
            return -1;
        }
        st.n_cached = start;
        {   // today's head pin (the first message start); the core's boundary is off, so
            // pc.prefill leaves head at -1
            const int * hs = std::find(prompt + 1, prompt + n, message_start);
            prefix.head = hs < prompt + n ? (int) (hs - prompt) : -1;
        }
        // The new suffix can replace every positional row after start, including raw QSA
        // keys in a partially filled group; engine.toks follows the ledger (a swap-in
        // restored rows the live toks do not hold). The length alone does not say it: the
        // request that ran before can have left a history of the same length (a time-sliced
        // stream resuming at the row another one yielded at), and the PLE rows and the
        // prompt lookup read it.
        if (!q40_toks_are(engine.toks, prompt, end)) engine.toks.assign(prompt, prompt + end);
        if (!win.map(seq, mapped, end)) {   // the whole prompt cached: the decode writes from end on
            prefix.drop();
            return -1;
        }
        if (rr_live) {
            // the carried round covers the whole prompt: its last token is the next round's
            // anchor and the round computes its row, no tail. It is the deepest match, so
            // pc.prefill restored it; any other depth would be a bug, refused.
            if (start != end) { prefix.drop(); return -1; }
            sync_prefill();
            if (batch_cap >= 0) {
                const int k = std::min(rr_hdr.prev_n_acc, std::max(0, end - 1 - rr_hdr.last_pos));
                if (k > 0) {
                    if (engine.use_mtp && rr_hdr.cu_pos[0] < end) {
                        if (!seq.ensure(rr_hdr.cu_pos[0], end - 1)) {
                            prefix.drop();
                            return -1;
                        }
                        seq.commit();
                    }
                    engine.commit_pending(end, k);
                    if (engine.use_mtp) {
                        for (int r = 0; r < k; ++r) {
                            const float * hid[Q4_TP];
                            for (int lc = 0; lc < Q4_TP; ++lc) hid[lc] = engine.Y[Q4_HEAD0 + lc].rows[r].R;
                            engine.mtp_fill(&rr_hdr.cu_tok[r], rr_hdr.cu_pos[r], 1, hid);
                        }
                    }
                }
                if (engine.use_mtp && rr_hdr.last_pos >= 0) {
                    for (int lc = 0; lc < Q4_TP; ++lc) {
                        const int c = Q4_HEAD0 + lc;
                        engine.on(c);
                        QR_CHECK(hipMemcpyAsync(engine.C[c].mtp_hidden, engine.Y[c].rows[k].R,
                                                HCD * sizeof(float), hipMemcpyDeviceToDevice, engine.P[c].st));
                    }
                }
                sync_prefill();
                rr_live = false;
                take_slot(batch_cap, end);
                return 0;
            }
            return prompt[end];
        }
        if (batch_cap >= 0) {
            sync_prefill();
            take_slot(batch_cap, end);
            return 0;
        }
        return prefill_tail(prompt, end, st, mm);
    }

    // the prompt's last row: the MTP entry at end from the previous row's hidden, then the
    // decode step (on the decode streams), whose hidden feeds the first draft
    int prefill_tail(const int32_t * prompt, int end, qz_stats & st, const q4_mm_view * mm = nullptr) {
        if (engine.use_mtp && !aborted) {
            const float * hidden[Q4_TP];
            for (int lc = 0; lc < Q4_TP; ++lc) hidden[lc] = engine.C[Q4_HEAD0 + lc].mtp_hidden;
            engine.mtp_fill(prompt + end, end, 1, hidden, mm);
        }
        sync_prefill();
        if (aborted) return -1;
        ++st.prefill_cycles;
        const int next = engine.prefill_last(prompt[end], end);
        if (engine.use_mtp) {
            for (int lc = 0; lc < Q4_TP; ++lc) {
                const int c = Q4_HEAD0 + lc;
                engine.on(c);
                QR_CHECK(hipMemcpyAsync(engine.C[c].mtp_hidden, engine.C[c].R, HCD * sizeof(float),
                                        hipMemcpyDeviceToDevice, engine.P[c].st));
            }
            sync_prefill();
        }
        return next;
    }

    // DFlash2's verify width for the next round (QZ_QWEN4_DFLASH2_DYN, default on): the T in
    // {2, 4, 6, 8} up to max_fit_T with the most expected tokens per ms, from the drafter's
    // per-position confidences. k_v8 graphs cover T=4, T=6, and T=8.
    static int df_pick_T(const df_draft_dist & dist, int max_fit_T, bool smp = false, int pos = 0) {
        if (max_fit_T <= 2) return max_fit_T;
        constexpr int TS[] = {2, 4, 6, 8};
        const double qsa_add = (pos >= QSA_FIRST) ? (0.6 + 0.004 * (double) (pos / 1000)) : 0.0;
        const double ms_g[4] = {
            (Q4_PP == 2 ? 10.0 : 10.5) + qsa_add,
            (Q4_PP == 2 ? 11.4 : 12.6) + qsa_add,
            (Q4_PP == 2 ? 13.0 : 14.4) + qsa_add,
            (Q4_PP == 2 ? 14.6 : 16.2) + qsa_add
        };
        const double ms_s[4] = {
            (Q4_PP == 2 ? 10.6 : 11.1) + qsa_add,
            (Q4_PP == 2 ? 12.0 : 13.2) + qsa_add,
            (Q4_PP == 2 ? 13.6 : 15.0) + qsa_add,
            (Q4_PP == 2 ? 15.3 : 16.9) + qsa_add
        };
        const double * MS = smp ? ms_s : ms_g;
        double s = 1.0, e[4] = {1.0, 1.0, 1.0, 1.0};
        for (int k = 0; k < DFF_P; ++k) {
            const float pk = smp
                ? std::clamp(0.22f + 0.70f * dist.q[k * DFF_TOP], 0.20f, 0.94f)
                : std::clamp(dist.picked_q[k], 0.05f, 0.98f);
            s *= (double) pk;
            for (int i = 0; i < 4; ++i)
                if (k < TS[i] - 1) e[i] += s;
        }
        int best = 0;
        for (int i = 1; i < 4; ++i)
            if (TS[i] <= max_fit_T && e[i] / MS[i] > e[best] / MS[best]) best = i;
        return TS[best];
    }

    void load_topk_pinned(qz_sampler & sampler, int nrows) {
        const size_t cnt = (size_t) nrows * QZ_TOPK_NB * QZ_TOPK;
        sampler.ncard = Q4_TP;
        for (int lc = 0; lc < Q4_TP; ++lc) {
            auto & candidates = sampler.tk[lc];
            candidates.resize(cnt);
            memcpy(candidates.data(), topk_h[lc], cnt * sizeof(float2));
        }
    }

    int sample_pinned(qz_sampler & sampler, int64_t idx = 0) {
        load_topk_pinned(sampler, 1);
        sampler.key0 = idx;
        return sampler.sample_row(0);
    }

    qz_spec_out accept_loaded(qz_sampler & sampler, qz_sampler & proposal, int draft, int64_t idx) {
        if (sampler.keyed) {
            sampler.key0 = idx;
            const int t = sampler.sample_row(0);
            return { t, t == draft };
        }
        std::vector<float> p, q;
        const int np = sampler.row_chain(0, p);
        const int nq = proposal.row_chain(0, q);
        if (np == 1) p.assign(1, 1.0f);
        if (nq == 1) q.assign(1, 1.0f);
        const double sum_q = std::accumulate(q.begin(), q.end(), 0.0);
        const auto probability = [&](int token) {
            for (int j = 0; j < nq; ++j)
                if (proposal.cand[j].second == token) return q[j] / sum_q;
            return 0.0;
        };
        int ids[QZ_TOPK];
        double qv[QZ_TOPK];
        for (int i = 0; i < np; ++i) {
            ids[i] = sampler.cand[i].second;
            qv[i] = probability(ids[i]);
        }
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double u = uniform(sampler.rng);
        const double residual = uniform(sampler.rng);
        return qz_spec_row(ids, p.data(), np, draft, probability(draft), qv, u, residual);
    }

    // idx: the draft's sequence index (row 0's token)
    qz_spec_out accept(qz_sampler & sampler, qz_sampler & proposal, int draft, int64_t idx) {
        read_topk(sampler, 0);
        return accept_loaded(sampler, proposal, draft, idx);
    }

    void read_topk_rows(qz_sampler & sampler, int nrows) {
        const size_t cnt = (size_t) nrows * QZ_TOPK_NB * QZ_TOPK;
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            qz_topk_tab tab{};
            for (int r = 0; r < nrows; ++r)
                tab.p[r] = r == 0 ? engine.C[c].logits : engine.Y[c].rows[r].logits;
            qz_topk_rows_tab<<<dim3(QZ_TOPK_NB, nrows), 256, 0, engine.P[c].st>>>(
                    tab, engine.nvl, lc * engine.nvl, topk[lc]);
            QR_CHECK(hipGetLastError());
            QR_CHECK(hipMemcpyAsync(topk_h[lc], topk[lc], cnt * sizeof(float2),
                                    hipMemcpyDeviceToHost, engine.P[c].st));
        }
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            QR_CHECK(hipStreamSynchronize(engine.P[c].st));
        }
        load_topk_pinned(sampler, nrows);
    }

    // a batch round's candidates (a wide round's rows, or the batch megakernel's: row j
    // stream j): k samplers, sampler i its rows r0[i] .. r0[i] + n[i] - 1 (as its rows
    // 0 .. n[i] - 1, as read_topk_rows gives them). One launch and one copy a card
    void read_topk_wide(int k, qz_sampler * const * sp, const int * r0, const int * n) {
        static_assert(QW_G <= QZ_TOPK_TAB, "a wide round's rows in one top-k launch");
        constexpr size_t RW = (size_t) QZ_TOPK_NB * QZ_TOPK;
        int nr = 0;
        for (int i = 0; i < k; ++i) nr += n[i];
        if (!nr) return;
        for (int i = 0; i < k; ++i) sp[i]->ncard = Q4_TP;
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            qz_topk_tab tab{};
            int t = 0;
            for (int i = 0; i < k; ++i)
                for (int r = 0; r < n[i]; ++r) {
                    const int row = r0[i] + r;   // the verify rows' (row 0: the head's) before wide_init
                    tab.p[t++] = row == 0 ? engine.C[c].logits : row < Q4_TMAX ? engine.Y[c].rows[row].logits : engine.Y[c].w_rows[row].logits;
                }
            qz_topk_rows_tab<<<dim3(QZ_TOPK_NB, nr), 256, 0, engine.P[c].st>>>(tab, engine.nvl, lc * engine.nvl, topk[lc]);
            QR_CHECK(hipGetLastError());
            QR_CHECK(hipMemcpyAsync(topk_h[lc], topk[lc], nr * RW * sizeof(float2), hipMemcpyDeviceToHost, engine.P[c].st));
        }
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            QR_CHECK(hipStreamSynchronize(engine.P[c].st));
            for (int i = 0, t = 0; i < k; t += n[i], ++i)
                sp[i]->tk[lc].assign(topk_h[lc] + t * RW, topk_h[lc] + (t + n[i]) * RW);
        }
    }

    void read_topk(qz_sampler & sampler, int row) {
        sampler.ncard = Q4_TP;
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            const float * logits = row == 0 ? engine.C[c].logits : engine.Y[c].rows[row].logits;
            qz_topk_rows<<<QZ_TOPK_NB, 256>>>(logits, engine.nvl, lc * engine.nvl, topk[lc]);
            QR_CHECK(hipGetLastError());
        }
        for (int lc = 0; lc < Q4_TP; ++lc) {
            const int c = Q4_HEAD0 + lc;
            engine.on(c);
            auto & candidates = sampler.tk[lc];
            candidates.resize(QZ_TOPK_NB * QZ_TOPK);
            QR_CHECK(hipMemcpy(candidates.data(), topk[lc], candidates.size() * sizeof(float2), hipMemcpyDeviceToHost));
        }
    }

    // idx: the sequence index of the sampled token (the keyed sampler's key)
    int sample(qz_sampler & sampler, int64_t idx, int row = 0) {
        read_topk(sampler, row);
        sampler.key0 = idx;
        return sampler.sample_row(0);
    }
};

// ---------------------------------------------------------------- vision ----
// The qwen3vl_merger encoder, as qwen35's: the file's ViT and merger are the 27B's
// (qwen3vl.cpp reads its widths from the file), and its output width is qwen4's D.

int q4_ctx::vision_attach(const char * mmproj) {
    if (vis) return -1;
    if (QZ_NC != 2) { fprintf(stderr, "quartz: images are two cards only (the encoder is split in two), not QZ_TP=%d\n", QZ_NC); return -1; }
    if (!q40_batched_prefill()) { fprintf(stderr, "quartz: images need the batched prefill\n"); return -1; }
    // both cards, half the encoder each
    vis = qwen3vl::qz_vision_load(mmproj);
    if (!vis) return -1;
    if (qwen3vl::qz_vision_n_embd(vis) != D) {
        fprintf(stderr, "quartz: projector width %d != model width %d\n", qwen3vl::qz_vision_n_embd(vis), D);
        qwen3vl::qz_vision_free(vis); vis = nullptr; return -1;
    }
    return 0;
}

static uint64_t q40_fnv(const void * b, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char *) b)[i]; h *= 1099511628211ull; }
    return h;
}

int q4_ctx::image_add(const void * bytes, size_t n, int * nx, int * ny) {
    if (!vis) return -1;
    const uint64_t h = q40_fnv(bytes, n) ^ (uint64_t) n;
    for (auto & im : imgs)
        if (im.hash == h) {
            im.use = ++img_clock;
            if (nx) *nx = im.nx;
            if (ny) *ny = im.ny;
            return im.id;
        }
    int gx = 0, gy = 0;
    const int nt = qwen3vl::qz_vision_encode(vis, bytes, n, &gx, &gy);
    if (nt <= 0) return -1;
    const int cap = qz_img_cache_cap();
    if ((int) imgs.size() >= cap) {
        auto lru = std::min_element(imgs.begin(), imgs.end(),
                                    [](const q4_ctx::img & a, const q4_ctx::img & b) { return a.use < b.use; });
        imgs.erase(lru);
    }
    q4_ctx::img im;
    im.hash = h; im.id = img_next++; im.nx = gx; im.ny = gy; im.use = ++img_clock;
    im.rows.resize((size_t) nt * D);
    if (qwen3vl::qz_vision_copy_rows(vis, im.rows.data()) != nt) return -1;
    imgs.push_back(std::move(im));
    if (nx) *nx = gx;
    if (ny) *ny = gy;
    return imgs.back().id;
}

double q4_ctx::image_last_ms() const { return vis ? qwen3vl::qz_vision_last_ms(vis) : 0.0; }

#include "qwen4_batch.h"

static qz_ctx * create(const char * model, const qz_create_opts & o) try {
    qz_gguf g;
    if (!g.open(model)) { fprintf(stderr, "qwen4: cannot open %s\n", model); return nullptr; }
    hparams hp;
    if (!parse(g, hp) || !check_tensors(g)) {
        fprintf(stderr, "qwen4: %s is not the Qwen4-35B-A3B Q8_0 GGUF quartz supports; what it carries:\n", model);
        probe(g);
        return nullptr;
    }
    fprintf(stderr, "qwen4: %s: %s, %lld tensors in %d file(s), tokenizer pre %s, context %d trained\n", model,
            g.str("general.name").c_str(), (long long) gguf_get_n_tensors(g.ctx), (int) g.ctx->files.size(),
            g.str("tokenizer.ggml.pre").c_str(), hp.ctx_train);
    if (QZ_NC != 2 && QZ_NC != 4) {
        fprintf(stderr, "qwen4: supports TP2 (2 cards) or 2x2 TP2xPP2 (4 cards), got %d\n", QZ_NC);
        return nullptr;
    }
    if constexpr (Q4_PP == 2) {
        fprintf(stderr, "qwen4: 2x2 mode (TP2 x PP2): cards 0,1 own layers 0..%d, cards 2,3 own layers %d..%d + head/MTP%s\n",
                Q4_SPLIT - 1, Q4_SPLIT, NL - 1, q40_dflash2_enabled() ? "/DFlash2" : "");
    } else if constexpr (Q4_TP == 4) {
        fprintf(stderr, "qwen4: TP4 mode (all 4 cards parallel, layers 0..%d + head/MTP across 4 cards)\n", NL - 1);
    }
    const int ctx = std::min(o.max_ctx > 0 ? o.max_ctx : QSA_MAXCTX, QSA_MAXCTX);
    if (o.max_ctx > ctx)
        fprintf(stderr, "qwen4: capping context at the supported %d tokens\n", ctx);
    q40_plan p;
    qz_gguf dg;
    double draft_bytes[QZ_NC] = {};
    double draft_host = 0;
    const char * draft = nullptr;
    if (q40_dflash2_enabled()) {
        const int width = qz_env_int("QZ_QWEN4_DFLASH2_T", 8);
        if (width != 2 && width != 4 && width != 8) {
            fprintf(stderr, "qwen4 dflash2: verifier width must be 2, 4, or 8\n");
            return nullptr;
        }
        draft = qz_env_str("QZ_DRAFTER");
        double df_b[2] = {};
        if (!dg.open(draft) || !q4_df_cache::estimate(dg, df_b) ||
            !q4_df_fast::estimate(dg, df_b, false))
            return nullptr;
        draft_bytes[Q4_HEAD0] = df_b[0];
        draft_bytes[Q4_HEAD0 + 1] = df_b[1];
    }
    if (const char * mmp = qz_env_str("QZ_MMPROJ")) {
        // the server sets QZ_MMPROJ before qz_create and attaches the projector after it;
        // the ledger budgets it per card so the refusal names the largest context that fits
        if (!q40_batched_prefill()) {
            fprintf(stderr, "qwen4: QZ_MMPROJ set but QWEN4_PREFILL=0: images need the batched prefill\n");
            return nullptr;
        }
        p.vision = q40_file_bytes(mmp) + Q40_PF_MMPROJ_EXTRA;
    }
    if (!q40_ledger(g, ctx, p, draft_bytes, draft_host)) return nullptr;
    if (qz_env_on("QZ_QWEN4_PLAN")) {
        fprintf(stderr, "qwen4: QZ_QWEN4_PLAN set: stopping before any GPU call\n");
        return nullptr;
    }
    if (q40_host_check(p) || q40_vram_check(p, ctx)) return nullptr;
    if (qz_env_on("QZ_QWEN4_LOAD")) {
        (void) test_load(model, g, p);
        return nullptr;
    }
    if (qz_link_check()) return nullptr;

    auto c = std::make_unique<q4_ctx>();
    c->name = g.str("general.name");
    c->engine.hp = hp;
    c->engine.capacity = ctx;
    if (!c->load(model, g, draft, dg)) return nullptr;
    return c.release();
} catch (const qr_error &) {
    return nullptr;
}

}   // namespace q40

qz_ctx * qz_qwen4_create(const char * model, const qz_create_opts & o) { return q40::create(model, o); }
