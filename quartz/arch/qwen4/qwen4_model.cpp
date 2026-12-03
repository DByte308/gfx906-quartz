// qwen4: phase 1 skeleton (PLAN_QWEN4.md). The architecture is registered in qz_archs[]
// under its GGUF name — llama.cpp merged "model: qwen4" (#33626) as the existing
// general.architecture "qwen4exp", which carries the whole Qwen4 family: dense
// (n_expert 0, plain ffn_gate/up/down), MoE with PLE, MTP, GR, QSA. create() probes the
// file — the metadata keys and tensor families it prints are what the hparams table
// (phase 2) is written against — then refuses: the engine (GatedResidual, QSA) is
// phases 2-3 and no Qwen4 GGUF exists to test against yet.
#include "qwen4_prelude.h"

namespace q40 {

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
// A split GGUF (`-00001-of-0000N.gguf`, split.count > 1) keeps the metadata in its first
// shard and the tensors spread over all of them — the first shard alone may carry none.
// The shard paths follow llama.cpp's gguf-split naming; the shards are opened for their
// tensor maps only.
static std::vector<std::string> shard_paths(const char * path, int n) {
    std::vector<std::string> out;
    const std::string p = path;
    char tag[32];
    snprintf(tag, sizeof(tag), "-00001-of-%05d.gguf", n);
    const size_t at = p.rfind(tag);
    if (at == std::string::npos || at + strlen(tag) != p.size()) return out;
    for (int i = 1; i <= n; i++) {
        snprintf(tag, sizeof(tag), "-%05d-of-%05d.gguf", i, n);
        out.push_back(p.substr(0, at) + tag);
    }
    return out;
}

static void probe(const qz_gguf & g, const char * path) {
    fprintf(stderr, "qwen4exp: probing %s\n", g.str("general.name").c_str());
    // the shards after the first, opened for their tensor maps; tinfo is taken from all
    std::vector<qz_gguf> more;
    int n_split = 1;   // gguf-split writes split.count as u16
    for (const gguf_kv & kv : g.ctx->kvs)
        if (kv.key == "split.count" && kv.type != GGUF_TYPE_ARRAY && kv.type != GGUF_TYPE_STRING)
            n_split = atoi(kv_value(kv).c_str());
    if (n_split < 1) n_split = 1;
    if (n_split > 1) {
        const std::vector<std::string> paths = shard_paths(path, n_split);
        if (paths.empty())
            fprintf(stderr, "qwen4exp: split.count %d but %s is not a -00001-of-%05d.gguf name;"
                            " probing the first shard's tensors only\n", n_split, path, n_split);
        more.resize(paths.empty() ? 0 : paths.size() - 1);
        for (size_t i = 1; i < paths.size(); i++)
            if (!more[i - 1].open(paths[i].c_str()))
                fprintf(stderr, "qwen4exp: cannot open shard %s\n", paths[i].c_str());
    }
    std::vector<const gguf_tensor_info *> tinfo;
    for (const gguf_tensor_info & t : g.ctx->tinfo) tinfo.push_back(&t);
    for (const qz_gguf & s : more)
        if (s.ctx) for (const gguf_tensor_info & t : s.ctx->tinfo) tinfo.push_back(&t);
    fprintf(stderr, "qwen4exp: %lld metadata keys, %lld tensors over %d shard(s), tokenizer pre %s\n",
            (long long) g.ctx->kvs.size(), (long long) tinfo.size(), n_split,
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

// qz_archs[] entry: recognise qwen4exp, probe, refuse. The engine is phases 2-3. qz_create
// dispatches here only on an exact general.architecture match, so the arch is qwen4exp.
static qz_ctx * create(const char * model, const qz_create_opts & o) {
    (void) o;
    qz_gguf g;
    if (!g.open(model)) { fprintf(stderr, "qwen4exp: cannot open %s\n", model); return nullptr; }
    probe(g, model);
    fprintf(stderr, "qwen4exp: the engine is not built yet (PLAN_QWEN4.md: phase 2 GatedResidual,"
                    " phase 3 QSA); refusing to load %s\n", model);
    return nullptr;
}

}   // namespace q40

qz_ctx * qz_qwen4_create(const char * model, const qz_create_opts & o) { return q40::create(model, o); }
