// qwen4: phase 1 skeleton (PLAN_QWEN4.md). The architecture is registered in qz_archs[]
// so a Qwen4 GGUF is recognised, and create() probes the file — the metadata keys and the
// tensor families it prints are what the hparams table (phase 2) will be written against —
// then refuses: the engine (GatedResidual, QSA) is phases 2-3 and no Qwen4 GGUF spec
// exists yet. Nothing here guesses key or tensor names into a parser; the probe is the
// diagnostic that will pin them when llama.cpp merges Qwen4 support.
#include "qwen4_prelude.h"

namespace q40 {

// The building blocks PLAN_QWEN4.md expects in a Qwen4 dense GGUF, matched loosely over
// tensor-name suffixes so a first file can be told at a glance: the Qwen4 additions first
// (GR hyper-connections, QSA indexer, MoE-only families), then the qwen35 backbone.
// Specific before general: attn_hyper_connection lands in GR, not attention. The MTP
// block is marked by its nextn. prefix, not by a suffix.
static const char * const FAMILIES[][2] = {
    {"hyper",  "GatedResidual / hyper-connection (new, phase 2)"},
    {"mix",    "GR input mixer (new, phase 2)"},
    {"index",  "QSA indexer (new, phase 3)"},
    {"ple",    "per-layer embedding (MoE only, must be absent in dense)"},
    {"exp",    "MoE experts / router (MoE only, must be absent in dense)"},
    {"attn_",  "full attention (backbone, qwen35 has it)"},
    {"ssm_",   "gated delta net (backbone, qwen35 has it)"},
    {"ffn_",   "dense FFN (backbone, qwen35 has it)"},
};
static const char NEXTN_FAM[] = "MTP block (nextn., reuse from qwen35)";

// One scalar value out of a kv, or [n x type] for arrays.
static std::string kv_value(const gguf_kv & kv) {
    char buf[64];
    const uint8_t * d = kv.data.data();
    switch (kv.type) {
        case GGUF_TYPE_STRING:  return kv.strs.empty() ? std::string() : kv.strs[0];
        case GGUF_TYPE_ARRAY:   snprintf(buf, sizeof(buf), "[%zu x %d]", kv.data.size(), (int) kv.arr_type); return buf;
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

// What a first Qwen4 GGUF carries: every qwen4.* key, and the per-suffix set of layer
// tensors with a sample shape each, grouped by the family table above. Refuses after.
static void probe(const qz_gguf & g) {
    fprintf(stderr, "qwen4: probing %s\n", g.str("general.name").c_str());
    fprintf(stderr, "qwen4: %lld metadata keys, %lld tensors\n",
            (long long) g.ctx->kvs.size(), (long long) g.ctx->tinfo.size());

    fprintf(stderr, "qwen4: metadata keys:\n");
    for (const gguf_kv & kv : g.ctx->kvs) {
        if (kv.key.rfind("qwen4.", 0) != 0) continue;   // qwen4.* is ours to pin; general.* the loader's
        fprintf(stderr, "  %s = %s\n", kv.key.c_str(), kv_value(kv).c_str());
    }

    // layer suffixes: blk.<n>.<suffix> and nextn.<n>.<suffix>, one sample shape each
    struct fam { std::set<std::string> suf; int first_il = -1; const char * pfx = "blk."; int64_t ne[4] = {0,0,0,0}; ggml_type ty = GGML_TYPE_COUNT; };
    std::map<std::string, fam> by_family;
    std::set<std::string> other;
    for (const gguf_tensor_info & t : g.ctx->tinfo) {
        const char * base = nullptr; int il = -1;
        const bool nextn = strncmp(t.name.c_str(), "nextn.", 6) == 0;
        if (strncmp(t.name.c_str(), "blk.", 4) == 0)       { base = strchr(t.name.c_str() + 4, '.'); il = atoi(t.name.c_str() + 4); }
        else if (nextn)                                     { base = strchr(t.name.c_str() + 6, '.'); il = atoi(t.name.c_str() + 6); }
        if (!base) { other.insert(t.name); continue; }
        const std::string suffix = base + 1;
        const char * into = nextn ? NEXTN_FAM : "other";
        if (!nextn)
            for (const auto & f : FAMILIES)
                if (suffix.find(f[0]) != std::string::npos) { into = f[1]; break; }
        fam & F = by_family[into];
        F.suf.insert(suffix);
        if (F.first_il < 0 || il < F.first_il) {
            F.first_il = il;
            F.pfx = nextn ? "nextn." : "blk.";
            for (int i = 0; i < 4; i++) F.ne[i] = t.ne[i];
            F.ty = t.type;
        }
    }
    fprintf(stderr, "qwen4: tensor families:\n");
    for (const auto & [name, F] : by_family) {
        fprintf(stderr, "  %-46s %d suffixes, first %s%d: [%lld, %lld, %lld, %lld] %s\n",
                name.c_str(), (int) F.suf.size(), F.pfx, F.first_il,
                (long long) F.ne[0], (long long) F.ne[1], (long long) F.ne[2], (long long) F.ne[3],
                qz_type_name(F.ty));
        for (const std::string & s : F.suf) fprintf(stderr, "    %s\n", s.c_str());
    }
    for (const std::string & s : other) fprintf(stderr, "  top-level: %s\n", s.c_str());
}

// qz_archs[] entry: recognise qwen4, probe, refuse. The engine is phases 2-3.
static qz_ctx * create(const char * model, const qz_create_opts & o) {
    (void) o;
    qz_gguf g;
    if (!g.open(model)) { fprintf(stderr, "qwen4: cannot open %s\n", model); return nullptr; }
    const std::string arch = g.str("general.architecture");
    if (arch != "qwen4") fprintf(stderr, "qwen4: general.architecture is '%s'\n", arch.c_str());
    probe(g);
    fprintf(stderr, "qwen4: the engine is not built yet (PLAN_QWEN4.md: phase 2 GatedResidual,"
                    " phase 3 QSA); refusing to load %s\n", model);
    return nullptr;
}

}   // namespace q40

qz_ctx * qz_qwen4_create(const char * model, const qz_create_opts & o) { return q40::create(model, o); }
