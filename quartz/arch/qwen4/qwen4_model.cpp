// qwen4: Qwen4-35B-A3B (general.architecture qwen4exp, llama.cpp #33626), built per
// PLAN_QWEN4_ENGINE.md. M0 so far: the file is checked against the shape quartz hard-codes
// (qwen4_hparams.h), split across the cards (qwen4_tp.h), sized (qwen4_preflight.h) and,
// on request, loaded; then refused, as the engine is M2. A file that does not match gets
// the probe below: every qwen4exp.* key and the tensor families with a sample shape.
#include "qwen4_prelude.h"

#include <memory>

namespace q40 {

#include "qwen4_hparams.h"
#include "qwen4_tp.h"
#include "qwen4_preflight.h"
#include "qwen4_ple.h"
#include "qwen4_ref_kernels.h"
#include "qwen4_ref.h"
#include "qwen4_cycle.h"
#include "qwen4_prefill.h"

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
static void free_weights(qz_loader & L) {
    for (qz_dev_tensor & t : L.ts) {
        if (t.shared) continue;
        if (t.host) { if (t.vals) (void) hipHostFree(t.vals); if (t.scal) (void) hipHostFree(t.scal); }
        else        { if (t.vals) (void) qz_dfree(t.vals);    if (t.scal) (void) qz_dfree(t.scal); }
        t.vals = t.scal = nullptr;
    }
}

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

// qz_archs[] entry. M0 (PLAN_QWEN4_ENGINE.md §5): checks the file against the Qwen4-35B-A3B
// shape quartz is built for (a mismatch prints the probe), then the memory ledger, the host
// and VRAM checks, optionally a test load of every card's weights; then refuses, as the
// engine is M2. QZ_QWEN4_PLAN=1 stops after the ledger: nothing here touches a GPU (qz_create has
// already selected the devices).
static qz_ctx * create(const char * model, const qz_create_opts & o) {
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
    const int ctx = std::min(o.max_ctx > 0 ? o.max_ctx : 32768, 262144);
    q40_plan p;
    if (!q40_ledger(g, ctx, p)) return nullptr;
    if (qz_env_on("QZ_QWEN4_PLAN")) {
        fprintf(stderr, "qwen4: QZ_QWEN4_PLAN set: stopping before any GPU call\n");
        return nullptr;
    }
    if (q40_host_check(p) || q40_vram_check(p, ctx)) return nullptr;
    if (qz_env_on("QZ_QWEN4_LOAD") && !test_load(model, g, p)) return nullptr;
    fprintf(stderr, "qwen4: the engine is not built yet (PLAN_QWEN4_ENGINE.md: M2 is the decode); refusing to serve %s\n", model);
    return nullptr;
}

}   // namespace q40

qz_ctx * qz_qwen4_create(const char * model, const qz_create_opts & o) { return q40::create(model, o); }
