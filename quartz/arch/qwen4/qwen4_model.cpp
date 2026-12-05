// Qwen4-35B-A3B (qwen4exp): the TP2 text engine and its GGUF shape probe.
#include "qwen4_prelude.h"

#include "core/spec_accept.h"
#include "qwen4_dflash2_block.h"
#include "qwen4_dflash2_context_kernels.h"
#include "qwen4_dflash2_fast.h"
#include "qwen4_dflash2_kv_ring.h"
#include "qwen4_dflash2_selector.h"
#include "qwen4_dflash2_taps.h"

#include <array>
#include <iterator>
#include <memory>
#include <numeric>
#include <string_view>

namespace q40 {

#include "qwen4_hparams.h"
#include "qwen4_tp.h"
#include "qwen4_preflight.h"
#include "qwen4_ple.h"
#include "qwen4_ref_kernels.h"
#include "qwen4_qsa.h"
#include "qwen4_ref.h"
#include "qwen4_dflash2_cache.h"
#include "qwen4_cycle.h"
#include "qwen4_prefill.h"
#include "qwen4_dflash2_serial.h"
#include "qwen4_verify_probe.h"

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
    bool ok = true;
    for (int c = 0; c < QZ_NC && ok; c++) {
        qz_mem_scope mem("weights");
        q40_hooks(L[c], c);
        if (!L[c].load(model, g, qz_dev_of(c), c)) { fprintf(stderr, "qwen4: card %d load failed\n", c); ok = false; break; }
        for (const char * h : {"token_embd.weight", "per_layer_token_embd.weight"})
            if (c > 0 && !qz_host_share(L[c], L[0], h)) { fprintf(stderr, "qwen4: card %d: no host copy of %s\n", c, h); ok = false; }
        fprintf(stderr, "qwen4: card %d loaded in %.1f s: %.2f GB of VRAM used, the ledger says %.2f GB\n", c,
                L[c].load_seconds, ((double) L[c].free_before - (double) L[c].free_after) / 1e9, p.w[c] / 1e9);
    }
    if (ok) qz_mem_report(stderr, QZ_NC);
    for (int c = 0; c < QZ_NC; c++) free_weights(L[c]);
    return ok;
}

class q4_ctx final : public qz_ctx {
public:
    q4p_engine engine;
    std::string name;
    int max_ctx() const override { return engine.capacity; }
    void info(qz_model_info * out) const override {
        snprintf(out->arch, sizeof out->arch, "qwen4exp");
        snprintf(out->name, sizeof out->name, "%s", name.c_str());
        out->n_vocab = VOCAB;
        out->max_ctx = max_ctx();
        out->dspine = engine.use_verify ? 3 : (fast_draft || serial_draft) ? 2 : (int) engine.use_mtp;
    }
    void abort() override { aborted = true; }
    void clear_abort() override { aborted = false; }

    ~q4_ctx() override {
        for (int c = 0; c < 2; ++c) {
            if (prefix.slots.empty()) break;
            (void) hipSetDevice(qz_dev_of(c));
            (void) hipStreamSynchronize(engine.P[c].st);
            for (auto & slot : prefix.slots)
                for (void * data : slot.host[c])
                    if (data) (void) hipHostFree(data);
        }
    }

    bool load(const char * model, const qz_gguf & gguf, const char * draft, const qz_gguf & dg) {
        engine.use_mtp = q40_mtp_enabled();
        engine.use_verify = q40_dflash2_fused();
        if (!engine.load(model, gguf) || !engine.pf_alloc()) return false;
        if (draft) {
            engine.df_cache = std::make_unique<q4_df_cache>();
            if (!engine.df_cache->load(draft, dg)) return false;
            fprintf(stderr, "qwen4 dflash2: prefilling draft context on both cards\n");
            if (q40_dflash2_decode()) {
                if (q40_dflash2_serial() && qz_env_on("QZ_QWEN4_DFLASH2_REF")) {
                    serial_draft = std::make_unique<q4_df_serial>();
                    if (!serial_draft->load(engine, draft, dg)) return false;
                } else {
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
                    if (engine.use_verify)
                        engine.bind_df_taps(engine.df_cache->cards[0].taps, engine.df_cache->cards[1].taps);
                    fprintf(stderr, "qwen4 dflash2: fast TP2 drafter ready (graphs=%d, fused_verify=%d)\n",
                            (int)fast_draft->use_graphs, (int)engine.use_verify);
                }
            }
        }
        if (const int64_t key = gguf.key("tokenizer.ggml.tokens"); key >= 0) {
            const size_t count = gguf_get_arr_n(gguf.ctx, key);
            for (size_t id = 0; id < count; ++id) {
                const char * piece = gguf_get_arr_str(gguf.ctx, key, id);
                if (piece && strcmp(piece, "<|im_start|>") == 0) { message_start = (int) id; break; }
            }
        }
        if (q40_prefix_enabled()) {
            qz_blob state;
            state.bytes = QR_RECURRENT * sizeof(float);
            qz_blob hidden;
            hidden.bytes = HCD * sizeof(float);
            hipStream_t streams[2];
            for (int c = 0; c < 2; ++c) {
                state.live[c] = engine.C[c].recurrent;
                hidden.live[c] = engine.C[c].mtp_hidden;
                streams[c] = engine.P[c].st;
            }
            std::vector<qz_blob> blobs{state};
            if (engine.use_mtp) blobs.push_back(hidden);
            prefix.init(blobs, Q40_PREFIX_SLOTS, streams, 2);
        }
        for (int c = 0; c < 2; ++c) {
            engine.on(c);
            topk[c] = engine.alloc<float2>(QZ_TOPK_NB * QZ_TOPK, false);
        }
        return true;
    }

    int generate(const int32_t * prompt, int n_prompt, const int * images, int n_images,
                 int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                 qz_stats * out, const qz_sampling_c * smp) override {
        qz_stats st{};
        st.n_prompt = n_prompt;
        auto finish = [&](int why) {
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
        if (n_images) return invalid("image input is not supported");
        if (n_stop < 0 || (n_stop && !stop)) return invalid("invalid stop arguments");
        if (std::any_of(prompt, prompt + n_prompt, [](int id) { return id < 0 || id >= VOCAB; }))
            return invalid("prompt contains an invalid token id");
        if (failed) return invalid("the engine needs to be recreated after a GPU error");

        using clock = std::chrono::steady_clock;
        try {
            if (aborted) return finish(2);
            qz_sampler sampler;
            sampler.set(smp ? &sampling : nullptr);
            const auto start = clock::now();
            int next = prefill(prompt, n_prompt, st);
            const auto decode = clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(decode - start).count();
            if (next < 0) return finish(aborted ? 2 : -1);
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
            const auto emit = [&](int32_t token) {
                if (aborted) return 2;
                ++st.decode_tok;
                if (n_stop && std::find(stop, stop + n_stop, token) != stop + n_stop) return 1;
                ++st.n_gen;
                pend[npend++] = token;
                return per_round ? 0 : flush();
            };
            int why = 0;
            if (fast_draft && engine.use_verify && !smp && max_new > 1) {
                per_round = true;
                st.dspine = 3;
                const bool log = qz_env_on("QZ_RLOG");
                const int max_t = qz_env_int("QZ_QWEN4_DFLASH2_T", 4);
                int proposals = 0, accepted = 0;
                int prev_n_acc = 0;
                const char * emb_v[2] = {reinterpret_cast<const char *>(engine.C[0].emb_v),
                                         reinterpret_cast<const char *>(engine.C[1].emb_v)};
                const __half * emb_s[2] = {engine.C[0].emb_s, engine.C[1].emb_s};
                const char * out_v[2] = {reinterpret_cast<const char *>(engine.C[0].out_w.v),
                                         reinterpret_cast<const char *>(engine.C[1].out_w.v)};
                const __half * out_s[2] = {engine.C[0].out_w.s, engine.C[1].out_w.s};
                const double * inv_freq[2] = {engine.df_cache->cards[0].freq, engine.df_cache->cards[1].freq};
                const __half * ring_k[2] = {engine.df_cache->cards[0].ring_k, engine.df_cache->cards[1].ring_k};
                const __half * ring_v[2] = {engine.df_cache->cards[0].ring_v, engine.df_cache->cards[1].ring_v};
                while (st.n_gen < max_new && !(why = emit(next)) && st.n_gen < max_new) {
                    if ((why = flush())) break;
                    const int anchor = next;
                    const int pos = (int) engine.toks.size();
                    const int rem = max_new - st.n_gen;
                    const int room = engine.capacity - pos;
                    int T = 2;
                    if (max_t >= 8 && rem >= 7 && room >= 8) T = 8;
                    else if (max_t >= 4 && rem >= 3 && room >= 4) T = 4;
                    else if (room >= 2) T = 2;
                    else break;
                    const int n_draft = T - 1;
                    const auto draft = fast_draft->propose(anchor, pos, emb_v, emb_s, out_v, out_s, inv_freq, ring_k, ring_v);
                    if (aborted) { why = 2; break; }
                    int vtoks[Q4_TMAX] = {};
                    int vbest[Q4_TMAX] = {};
                    vtoks[0] = anchor;
                    for (int k = 0; k < n_draft; ++k) vtoks[1 + k] = draft[k];
                    engine.verify(T, vtoks, pos, prev_n_acc, vbest);
                    ++st.decode_cycles;
                    proposals += n_draft;
                    engine.toks.push_back(anchor);
                    int m = 0;
                    int target = vbest[0];
                    while (m < n_draft && target == draft[m]) {
                        ++m;
                        target = vbest[m];
                    }
                    prev_n_acc = m;
                    accepted += m;
                    engine.fill_df(pos, 1 + m);
                    for (int c = 0; c < 2; ++c) { engine.on(c); QR_CHECK(hipStreamSynchronize(engine.P[c].st)); }
                    engine.commit_df(pos + 1 + m);
                    for (int k = 0; k < m; ++k) {
                        engine.toks.push_back(draft[k]);
                        why = emit(draft[k]);
                        if (why || st.n_gen == max_new) break;
                    }
                    if (why || st.n_gen == max_new) break;
                    next = target;
                }
                if (why != 2) {
                    const int callback_stop = flush();
                    if (!why) why = callback_stop;
                }
                if (log)
                    fprintf(stderr, "qwen4 dflash2: fused T<=%d accepted %d/%d proposals (%d cycles, %.2f tok/cycle)\n",
                            max_t, accepted, proposals, st.decode_cycles,
                            st.decode_cycles ? (double) st.n_gen / st.decode_cycles : 0.0);
            } else if ((fast_draft || serial_draft) && !smp && max_new > 1) {
                st.dspine = 2;
                const bool log = qz_env_on("QZ_RLOG");
                int proposals = 0, accepted = 0;
                const char * emb_v[2] = {reinterpret_cast<const char *>(engine.C[0].emb_v),
                                         reinterpret_cast<const char *>(engine.C[1].emb_v)};
                const __half * emb_s[2] = {engine.C[0].emb_s, engine.C[1].emb_s};
                const char * out_v[2] = {reinterpret_cast<const char *>(engine.C[0].out_w.v),
                                         reinterpret_cast<const char *>(engine.C[1].out_w.v)};
                const __half * out_s[2] = {engine.C[0].out_w.s, engine.C[1].out_w.s};
                const double * inv_freq[2] = {engine.df_cache->cards[0].freq, engine.df_cache->cards[1].freq};
                const __half * ring_k[2] = {engine.df_cache->cards[0].ring_k, engine.df_cache->cards[1].ring_k};
                const __half * ring_v[2] = {engine.df_cache->cards[0].ring_v, engine.df_cache->cards[1].ring_v};
                while (st.n_gen < max_new) {
                    ++st.decode_cycles;
                    if ((why = emit(next)) || st.n_gen == max_new) break;
                    if (aborted) { why = 2; break; }
                    const int anchor = next;
                    const int pos = (int) engine.toks.size();
                    const int count = std::min(q4_df_serial::rows, max_new - st.n_gen);
                    const auto draft = fast_draft
                        ? fast_draft->propose(anchor, pos, emb_v, emb_s, out_v, out_s, inv_freq, ring_k, ring_v)
                        : serial_draft->propose(engine, anchor);
                    proposals += count;
                    if (log) {
                        fprintf(stderr, "qwen4 dflash2: pos %d anchor %d proposals", pos, anchor);
                        for (int id : draft) fprintf(stderr, " %d", id);
                        fprintf(stderr, "\n");
                    }
                    if (aborted) { why = 2; break; }
                    next = engine.prefill_last(anchor, pos);
                    for (int i = 0; i < count && next == draft[i]; ++i) {
                        ++accepted;
                        if ((why = emit(next)) || st.n_gen == max_new) break;
                        if (aborted) { why = 2; break; }
                        next = engine.prefill_last(next, pos + i + 1);
                    }
                    if (why) break;
                }
                if (log)
                    fprintf(stderr, "qwen4 dflash2: serial accepted %d/%d proposals\n", accepted, proposals);
            } else if (engine.use_mtp && max_new > 1) {
                per_round = true;
                st.dspine = 1;
                qz_sampler draft_sampler;
                draft_sampler.set(smp ? &sampling : nullptr);
                draft_sampler.rng.seed(sampling.seed ^ 0x5bd1e995u);
                next = smp ? sample(sampler) : next;
                ++st.decode_cycles;
                int T = 2;
                if (const char * ev = getenv("QZ_QWEN4_MTP")) {
                    const int v = atoi(ev);
                    if (v >= 2 && v <= 3) T = v;
                }
                if (smp) T = 2;   // sampled speculative verify runs T=2
                const int n_draft = T - 1;
                int proposals = 0, accepted = 0;
                int prev_n_acc = 0;
                q4c_mtp_cu prev_cu[2] = {};
                const float * draft_hid[2] = {engine.Y[0].h.R, engine.Y[1].h.R};
                while (st.n_gen < max_new && !(why = emit(next)) && st.n_gen < max_new) {
                    if ((why = flush())) break;   // the last round's tokens + this anchor
                    const int32_t anchor = next;
                    const int pos = (int) engine.toks.size();
                    int vtoks[Q4_TMAX] = {anchor};
                    int vbest[Q4_TMAX] = {};
                    if (smp) {
                        engine.launch_mtp(prev_n_acc, prev_cu, anchor, pos, draft_hid, 1, nullptr);
                        vtoks[1] = sample(draft_sampler);
                        engine.verify(T, vtoks, pos, prev_n_acc, nullptr);
                    } else {
                        engine.mtp_and_verify(T, prev_n_acc, prev_cu, anchor, pos, draft_hid, vtoks + 1, vbest);
                    }
                    ++st.decode_cycles;
                    proposals += n_draft;
                    engine.toks.push_back(anchor);
                    if (smp) {
                        const qz_spec_out result = accept(sampler, draft_sampler, vtoks[1]);
                        prev_n_acc = result.accepted ? 1 : 0;
                        if (result.accepted) {
                            engine.toks.push_back(vtoks[1]);
                            for (int c = 0; c < 2; ++c) {
                                prev_cu[c].tok[0] = vtoks[1];
                                prev_cu[c].pos[0] = pos + 1;
                                prev_cu[c].hid[0] = engine.Y[c].rows[0].R;
                                draft_hid[c] = engine.Y[c].rows[1].R;
                            }
                            ++accepted;
                            why = emit(vtoks[1]);
                            if (why || st.n_gen == max_new) break;
                            next = sample(sampler, 1);
                        } else {
                            for (int c = 0; c < 2; ++c) draft_hid[c] = engine.Y[c].rows[0].R;
                            next = result.id;
                        }
                    } else {
                        int m = 0;
                        int target = vbest[0];
                        while (m < n_draft && target == vtoks[m + 1]) {
                            ++m;
                            target = vbest[m];
                        }
                        prev_n_acc = m;
                        accepted += m;
                        for (int k = 0; k < m; ++k) {
                            engine.toks.push_back(vtoks[k + 1]);
                            for (int c = 0; c < 2; ++c) {
                                prev_cu[c].tok[k] = vtoks[k + 1];
                                prev_cu[c].pos[k] = pos + 1 + k;
                                prev_cu[c].hid[k] = engine.Y[c].rows[k].R;
                            }
                            why = emit(vtoks[k + 1]);
                            if (why || st.n_gen == max_new) break;
                        }
                        if (why || st.n_gen == max_new) break;
                        for (int c = 0; c < 2; ++c) draft_hid[c] = engine.Y[c].rows[m].R;
                        next = target;
                    }
                }
                if (why != 2) {
                    const int f = flush();
                    if (!why) why = f;
                }
                if (qz_env_on("QZ_RLOG")) fprintf(stderr, "qwen4: MTP(T=%d) accepted %d/%d proposals\n", T, accepted, proposals);
            } else {
                for (int i = 0; i < max_new; ++i) {
                    if (aborted) { why = 2; break; }
                    if (i > 0) next = engine.step(next, n_prompt + i - 1);
                    if (smp) next = sample(sampler);
                    ++st.decode_cycles;
                    why = emit(next);
                    if (why) break;
                }
            }
            st.decode_ms = std::chrono::duration<double, std::milli>(clock::now() - decode).count();
            return finish(why);
        } catch (const qr_error &) {
            failed = true;
            return finish(-1);
        }
    }

private:
    std::unique_ptr<q4_df_serial> serial_draft;
    std::unique_ptr<q4_df_fast> fast_draft;
    std::atomic<bool> aborted{false};
    bool failed = false;
    float2 * topk[2] = {};

    qz_pcache prefix;
    int message_start = -1;

    void reset() {
        engine.toks.clear();
        // Full attention and QSA use positional caches. A new prefill overwrites
        // their rows before any query can see them.
        for (int c = 0; c < 2; ++c) {
            engine.on(c);
            QR_CHECK(hipMemsetAsync(engine.C[c].recurrent, 0, QR_RECURRENT * sizeof(float), engine.P[c].st));
            if (engine.use_mtp)
                QR_CHECK(hipMemsetAsync(engine.C[c].mtp_hidden, 0, HCD * sizeof(float), engine.P[c].st));
        }
    }

    void sync_prefill() {
        for (int c = 0; c < 2; ++c) {
            engine.on(c);
            QR_CHECK(hipStreamSynchronize(engine.P[c].st));
        }
    }

    int prefill(const int32_t * prompt, int n, qz_stats & st) {
        if (!q40_batched_prefill()) {
            reset();
            sync_prefill();
            st.prefill_cycles = n;
            return engine.run_prompt(prompt, n);
        }

        // Every request uses the same chunk boundaries for a matching prefix:
        // message starts and absolute P4_M multiples. An end-of-prompt snapshot
        // can also serve a repeat ending at the same position.
        const int end = n - 1;
        const int draft_floor = std::max(0, n - DF_KV_WINDOW);
        const int common = (int) (std::mismatch(engine.toks.begin(), engine.toks.end(),
                                                prompt, prompt + n).second - prompt);
        qz_pcache::slot * use = nullptr;
        for (auto & slot : prefix.slots) {
            const int pos = slot.pos;
            if (pos <= 0 || pos > common || pos > end) continue;
            if (pos != end && pos % P4_M != 0 && prompt[pos] != message_start) continue;
            if (!engine.can_restore_df(pos, draft_floor)) continue;
            if (!use || pos > use->pos) use = &slot;
        }

        const int start = use ? use->pos : 0;
        engine.restore_df(start, draft_floor);
        // The new suffix can replace every positional row after start, including
        // raw QSA keys in a partially filled group. Its later checkpoints expire.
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

        for (int a = start; a < end && !aborted;) {
            const int limit = std::min(end, (a / P4_M + 1) * P4_M);
            const int b = (int) (std::find(prompt + a + 1, prompt + limit, message_start) - prompt);
            engine.chunk(prompt + a, a, b - a);
            ++st.prefill_cycles;
            if (!prefix.slots.empty()) prefix.take(b);
            a = b;
        }
        if (engine.use_mtp && !aborted) {
            const float * hidden[] = {engine.C[0].mtp_hidden, engine.C[1].mtp_hidden};
            engine.mtp_fill(prompt + end, end, 1, hidden);
        }
        sync_prefill();   // the final token runs on the decode streams
        if (aborted) return -1;
        ++st.prefill_cycles;
        const int next = engine.prefill_last(prompt[end], end);
        if (const char * dir = qz_env_str("QZ_QWEN4_DFLASH2_CONTEXT_DUMP")) engine.dump_df(dir);
        if (engine.use_mtp) {
            for (int c = 0; c < 2; ++c) {
                engine.on(c);
                QR_CHECK(hipMemcpyAsync(engine.C[c].mtp_hidden, engine.C[c].R, HCD * sizeof(float),
                                        hipMemcpyDeviceToDevice, engine.P[c].st));
            }
            sync_prefill();
        }
        return next;
    }

    qz_spec_out greedy_verify(int draft) {
        const int target = engine.best_token();
        return {target, target == draft};
    }

    qz_spec_out accept(qz_sampler & sampler, qz_sampler & proposal, int draft) {
        read_topk(sampler, 0);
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

    void read_topk(qz_sampler & sampler, int row) {
        for (int c = 0; c < 2; ++c) {
            engine.on(c);
            const float * logits = row == 0 ? engine.C[c].logits : engine.Y[c].rows[row].logits;
            qz_topk_rows<<<QZ_TOPK_NB, 256>>>(logits, engine.nvl, c * engine.nvl, topk[c]);
            QR_CHECK(hipGetLastError());
        }
        for (int c = 0; c < 2; ++c) {
            engine.on(c);
            auto & candidates = sampler.tk[c];
            candidates.resize(QZ_TOPK_NB * QZ_TOPK);
            QR_CHECK(hipMemcpy(candidates.data(), topk[c], candidates.size() * sizeof(float2), hipMemcpyDeviceToHost));
        }
    }

    int sample(qz_sampler & sampler, int row = 0) {
        read_topk(sampler, row);
        return sampler.sample_row(0);
    }
};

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
    if (QZ_NC != 2) {
        fprintf(stderr, "qwen4: TP2 only: its %d kv heads do not split over %d cards\n", HKV, QZ_NC);
        return nullptr;
    }
    const int ctx = std::min(o.max_ctx > 0 ? o.max_ctx : QSA_MAXCTX, QSA_MAXCTX);
    if (o.max_ctx > ctx)
        fprintf(stderr, "qwen4: capping context at the supported %d tokens\n", ctx);
    q40_plan p;
    qz_gguf dg;
    double draft_bytes[2] = {};
    double draft_host = 0;
    const char * draft = nullptr;
    if (q40_dflash2_fused()) {
        const int width = qz_env_int("QZ_QWEN4_DFLASH2_T", 4);
        if (width != 2 && width != 4 && width != 8) {
            fprintf(stderr, "qwen4 dflash2: verifier width must be 2, 4, or 8\n");
            return nullptr;
        }
    }
    if (qz_env_on("QZ_QWEN4_DFLASH2_CONTEXT") || q40_dflash2_decode()) {
        draft = qz_env_str("QZ_DRAFTER");
        if (!draft || !q40_batched_prefill()) {
            fprintf(stderr, "qwen4 dflash2: context mode requires --drafter and batched prefill\n");
            return nullptr;
        }
        if (!dg.open(draft) || !q4_df_cache::estimate(dg, draft_bytes)) return nullptr;
        if (q40_dflash2_decode()) {
            const bool ok = (q40_dflash2_serial() && qz_env_on("QZ_QWEN4_DFLASH2_REF"))
                ? q4_df_serial::estimate(dg, draft_bytes, draft_host)
                : q4_df_fast::estimate(dg, draft_bytes, false);
            if (!ok) return nullptr;
        }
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
