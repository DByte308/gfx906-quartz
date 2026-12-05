// Qwen4 reference dumps (PLAN_QWEN4_ENGINE.md M1): runs a prompt through llama.cpp and
// writes the named intermediate tensors of every prompt chunk as .npy, the last prompt
// token's logits, and the greedy continuation. quartz's bring-up compares against these.
//
//   ref_dump -m <model-00001-of-0000N.gguf> -p <prompt.txt> -o <outdir>
//            [-n 16] [-c 512] [-t threads] [-ngl 0] [--names <regex>] [--no-dump] [--ids] [--dflash2-taps]
//
// The prompt file is the exact text (chat template already applied); special tokens in it
// are parsed. With --ids it is whitespace-separated token ids instead (for a model without
// a vocab, like the converter's tiny test GGUF). Chunks of -c tokens go to llama_decode one at a time, so chunk k's tensors are
// <name>__c<k>__o<j>.npy: ggml names carry the layer (hc_mixed-3), j counts a name's
// occurrences within the chunk (0 = the attention block's GR, 1 = the FFN's). Shapes are numpy order:
// ggml ne[0] is the last axis. Built by build.sh against a llama.cpp with qwen4exp (#33626).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../../quartz/arch/qwen4/qwen4_dflash2_taps.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// the tensors worth comparing, by their cb() names in src/models/qwen4exp.cpp and
// llama-graph.cpp's MoE (ffn_moe_*); -il is appended by the graph. A layer's FFN combine
// is renamed l_last after its hc_combine cb, so only the attention one is hc_combine.
static const char * DEFAULT_NAMES =
    "^(ple_embd|ple_gate|ple_gated_value|ple_conv_out"
    "|hc_norm|hc_mixed|hc_gate|hc_inject|hc_combine"
    "|linear_attn_qkvz|beta_alpha|z|conv_output_silu|linear_attn_out"
    "|kqv_out|attn_output|indexer_score|indexer_top_k"
    "|ffn_moe_logits|ffn_moe_probs|ffn_moe_topk|ffn_moe_weights_norm|ffn_moe_out"
    "|ffn_shexp|shared_expert_gate_sigmoid|ffn_out"
    "|l_last|result_norm|result_output)(-[0-9]+)?$";

struct dump_state {
    std::regex re;
    std::string dir;
    int chunk = 0;
    bool on = true;
    bool dflash2_taps = false;
    std::map<std::string, int> seen;   // per chunk: a name's occurrences so far
    int written = 0;
};

static void write_npy(const std::string & path, const char * descr, const std::vector<int64_t> & shape,
                      const void * data, size_t nbytes) {
    std::ostringstream h;
    h << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); i++) h << shape[i] << (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
    h << "), }";
    std::string hs = h.str();
    const size_t total = 10 + hs.size() + 1;
    hs.append((64 - total % 64) % 64, ' ');
    hs.push_back('\n');
    std::ofstream f(path, std::ios::binary);
    const char magic[] = "\x93NUMPY\x01\x00";
    f.write(magic, 8);
    const uint16_t hl = (uint16_t) hs.size();
    f.write((const char *) &hl, 2);
    f.write(hs.data(), (std::streamsize) hs.size());
    f.write((const char *) data, (std::streamsize) nbytes);
}

// gathers t (any strides) into a dense f32 / i32 array and writes it
static void dump_tensor(dump_state & s, const ggml_tensor * t) {
    const bool is_i32 = t->type == GGML_TYPE_I32;
    if (!(t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || is_i32)) {
        fprintf(stderr, "ref_dump: skipping %s (type %s)\n", t->name, ggml_type_name(t->type));
        return;
    }
    std::string name = t->name;
    for (char & c : name) if (c == '/' || c == ' ') c = '_';
    // The first hc_mixed at a layer is attn_mix.cur. The second is the FFN input.
    const int occ = s.seen[name]++;
    if (s.dflash2_taps) {
        if (occ != 0) return;
        name.replace(0, sizeof("hc_mixed") - 1, "dflash2_tap");
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const int64_t n = ggml_nelements(t);
    std::vector<uint32_t> out((size_t) n);
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    const uint8_t * p = raw.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                    if (t->type == GGML_TYPE_F16) {
                        const float f = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
                        memcpy(&out[k++], &f, 4);
                    } else {
                        memcpy(&out[k++], p, 4);
                    }
                }
    std::vector<int64_t> shape;
    for (int d = 3; d >= 0; d--) if (t->ne[d] != 1 || d == 0 || !shape.empty()) shape.push_back(t->ne[d]);
    const std::string path = s.dir + "/" + name + "__c" + std::to_string(s.chunk) + "__o" + std::to_string(occ) + ".npy";
    write_npy(path, is_i32 ? "<i4" : "<f4", shape, out.data(), out.size() * 4);
    s.written++;
}

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    dump_state & s = *(dump_state *) ud;
    if (!s.on || !std::regex_match(t->name, s.re)) return false;
    if (ask) return true;
    dump_tensor(s, t);
    return true;
}

static void usage() {
    fprintf(stderr, "usage: ref_dump -m model.gguf -p prompt.txt -o outdir [-n 16] [-c 512] [-t N] [-ngl 0] [--names re] [--no-dump] [--ids] [--dflash2-taps]\n");
}

int main(int argc, char ** argv) {
    std::string model, prompt_path, out;
    int n_gen = 16, chunk = 512, ngl = 0, threads = (int) std::thread::hardware_concurrency();
    std::string names = DEFAULT_NAMES;
    bool dump = true, ids = false, dflash2_taps = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) { usage(); exit(2); } return argv[++i]; };
        if (a == "-m") model = next();
        else if (a == "-p") prompt_path = next();
        else if (a == "-o") out = next();
        else if (a == "-n") n_gen = atoi(next());
        else if (a == "-c") chunk = atoi(next());
        else if (a == "-t") threads = atoi(next());
        else if (a == "-ngl") ngl = atoi(next());
        else if (a == "--names") names = next();
        else if (a == "--no-dump") dump = false;
        else if (a == "--ids") ids = true;
        else if (a == "--dflash2-taps") dflash2_taps = true;
        else { usage(); return 2; }
    }
    if (model.empty() || prompt_path.empty() || out.empty() || chunk < 1 ||
        (dflash2_taps && (!dump || names != DEFAULT_NAMES))) { usage(); return 2; }
    if (dflash2_taps) {
        names = "^hc_mixed-(";
        for (int il : q40::DF_TAP_LAYERS) {
            if (il != q40::DF_TAP_LAYERS[0]) names += "|";
            names += std::to_string(il);
        }
        names += ")$";
    }
    std::ifstream pf(prompt_path, std::ios::binary);
    if (!pf) { fprintf(stderr, "ref_dump: cannot read %s\n", prompt_path.c_str()); return 1; }
    const std::string text((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) { fprintf(stderr, "ref_dump: cannot load %s\n", model.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(m);

    std::vector<llama_token> toks;
    if (ids) {
        std::istringstream is(text);
        for (llama_token t; is >> t;) toks.push_back(t);
    } else {
        toks.resize(text.size() + 16);
        const int k = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), false, true);
        if (k < 0) { fprintf(stderr, "ref_dump: tokenize failed\n"); return 1; }
        toks.resize(k);
    }
    const int nt = (int) toks.size();
    if (nt == 0) { fprintf(stderr, "ref_dump: empty prompt\n"); return 1; }

    dump_state s;
    s.re = std::regex(names);
    s.dir = out;
    s.on = dump;
    s.dflash2_taps = dflash2_taps;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (nt + n_gen + 16);
    cp.n_batch = cp.n_ubatch = (uint32_t) chunk;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &s;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "ref_dump: cannot create the context\n"); return 1; }

    write_npy(out + "/tokens.npy", "<i4", {(int64_t) nt}, toks.data(), toks.size() * 4);
    fprintf(stderr, "ref_dump: %d prompt tokens in chunks of %d\n", nt, chunk);
    for (int p = 0; p < nt;) {
        // Match Quartz prefill's final-token step even when the prompt fits one chunk.
        const int end = dflash2_taps && p < nt - 1 ? nt - 1 : nt;
        const int n = std::min(chunk, end - p);
        if (llama_decode(ctx, llama_batch_get_one(toks.data() + p, n)) != 0) { fprintf(stderr, "ref_dump: decode failed at %d\n", p); return 1; }
        fprintf(stderr, "ref_dump: chunk %d (%d tokens), %d tensors written\n", s.chunk, n, s.written);
        s.chunk++;
        s.seen.clear();
        p += n;
    }
    s.on = false;   // the continuation only records tokens and the first logits

    const int nv = llama_vocab_n_tokens(vocab);
    const float * lg = llama_get_logits_ith(ctx, -1);
    write_npy(out + "/logits_last.npy", "<f4", {(int64_t) nv}, lg, (size_t) nv * 4);
    std::vector<llama_token> gen;
    llama_token cur = 0;
    for (int i = 0; i < n_gen; i++) {
        const float * l = llama_get_logits_ith(ctx, -1);
        int best = 0;
        for (int v = 1; v < nv; v++) if (l[v] > l[best]) best = v;
        cur = best;
        gen.push_back(cur);
        if (llama_vocab_is_eog(vocab, cur)) break;
        if (llama_decode(ctx, llama_batch_get_one(&cur, 1)) != 0) { fprintf(stderr, "ref_dump: decode failed in generation\n"); return 1; }
    }
    write_npy(out + "/gen.npy", "<i4", {(int64_t) gen.size()}, gen.data(), gen.size() * 4);
    std::string piece;
    for (llama_token g : gen) {
        if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) { piece += std::to_string(g) + " "; continue; }
        char buf[256];
        const int k = llama_token_to_piece(vocab, g, buf, sizeof(buf), 0, true);
        if (k > 0) piece.append(buf, (size_t) k);
    }
    fprintf(stderr, "ref_dump: greedy: %s\n", piece.c_str());
    std::ofstream(out + "/gen.txt") << piece;
    std::ofstream(out + "/meta.txt") << "model " << model << "\nprompt " << prompt_path << "\nn_prompt " << nt
                                    << "\nchunk " << chunk << "\nn_gen " << gen.size() << "\nngl " << ngl << "\n";
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}
