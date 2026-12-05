// CPU oracle for one fixed-context DFlash2 round. check.py supplies two feature
// sets per prompt as binary stdin: I32 token count, I32 IDs, then two F32 arrays
// [tokens][taps][hidden]. The same target continuation scores both proposals.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../../quartz/arch/qwen4/qwen4_dflash2_taps.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

constexpr int block = 8, hidden = 2048, top = 16, mask = 248077;
constexpr int feature_width = hidden * std::size(q40::DF_TAP_LAYERS);
constexpr int limit = 2048;
using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
using batch_ptr = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;
namespace fs = std::filesystem;

struct context_dump {
    fs::path directory;
    bool failed = false;
    bool block = false;
};

bool layer_tensor(std::string_view name, std::string_view stem) {
    return name.size() == stem.size() + 1 && name.find(stem) == 0 &&
           name.back() >= '0' && name.back() < '0' + std::size(q40::DF_TAP_LAYERS);
}

bool block_tensor(std::string_view name) {
    if (name == "inp_noise_embd" || name == "result_norm" || name == "result_output") return true;
    for (const auto * stem : {"attn_conv_in-", "Qcur-", "Kcur-", "Vcur-", "attn_conv_out-",
                             "ffn_inp-", "ffn_conv_in-", "ffn_conv_out-", "l_out-"})
        if (layer_tensor(name, stem)) return true;
    return false;
}

bool dump_context_tensor(ggml_tensor * tensor, bool ask, void * data) {
    auto & dump = *static_cast<context_dump *>(data);
    if (dump.directory.empty()) return false;
    const std::string_view name = tensor->name;
    const bool match = dump.block ? block_tensor(name) :
                       name == "inp_g_embeddings" || layer_tensor(name, "Kcur_injected-") || layer_tensor(name, "Vcur_injected-");
    if (ask || !match) return match;

    if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
        dump.failed = true;
        return false;
    }
    std::vector<char> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    std::ofstream out(dump.directory / (std::string(name) + ".f32"), std::ios::binary);
    out.write(bytes.data(), bytes.size());
    out.close();
    dump.failed |= !out;
    return !dump.failed;
}

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

void decode(llama_context * ctx, llama_batch_ext * batch) {
    check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "llama_process failed");
    llama_batch_ext_clear(batch);
}

void add(llama_batch_ext * batch, int idx, llama_pos pos, bool output = false) {
    const llama_pos positions[] = {pos, pos, pos, 0};
    check(idx >= 0 && llama_batch_ext_set_pos(batch, idx, positions) &&
          llama_batch_ext_set_output_logits(batch, idx, output), "invalid batch row");
}

std::vector<llama_token> target_path(llama_context * ctx, const std::vector<llama_token> & tokens) {
    llama_memory_clear(llama_get_memory(ctx), true);
    batch_ptr batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
    for (size_t i = 0; i < tokens.size(); ++i)
        add(batch.get(), llama_batch_ext_add_token(batch.get(), 0, tokens[i]), i, i + 1 == tokens.size());
    decode(ctx, batch.get());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> path;
    for (int i = 0; i < block; ++i) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        check(logits != nullptr, "missing target logits");
        const llama_token token = std::max_element(logits, logits + n_vocab) - logits;
        path.push_back(token);
        if (i + 1 == block || llama_vocab_is_eog(vocab, token)) break;
        add(batch.get(), llama_batch_ext_add_token(batch.get(), 0, token), tokens.size() + i, true);
        decode(ctx, batch.get());
    }
    return path;
}

std::vector<llama_token> draft_path(llama_context * ctx, const float * features, int n, llama_token anchor,
                                    context_dump & dump, const fs::path & directory, bool capture_block) {
    llama_memory_clear(llama_get_memory(ctx), true);
    batch_ptr batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
    for (int i = 0; i < n; ++i)
        add(batch.get(), llama_batch_ext_add_embd(batch.get(), 0, {features + (size_t) i * feature_width, 1, feature_width}), i);
    if (!directory.empty()) fs::create_directories(directory);
    dump.directory = directory;
    decode(ctx, batch.get());
    dump.directory.clear();
    check(!dump.failed, "could not dump an injected DFlash2 tensor");

    for (int i = 0; i < block; ++i)
        add(batch.get(), llama_batch_ext_add_token(batch.get(), 0, i == 0 ? anchor : mask), n + i);
    if (capture_block) dump.directory = directory;
    dump.block = true;
    decode(ctx, batch.get());
    dump.block = false;
    dump.directory.clear();
    check(!dump.failed, "could not dump a DFlash2 block tensor");

    const float * lattice = llama_get_embeddings_nextn(ctx);
    check(lattice != nullptr, "missing DFlash2 selector lattice");
    if (capture_block) {
        std::ofstream out(directory / "lattice.f32", std::ios::binary);
        out.write(reinterpret_cast<const char *>(lattice), block * hidden * sizeof(float));
        out.close();
        check(bool(out), "could not dump selector lattice");
    }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    std::vector<llama_token> path;
    int predecessor = 0;
    for (int i = 1; i < block; ++i) {
        const float * row = lattice + i * hidden;
        const float * scores = row + top + predecessor * top;
        check(std::all_of(scores, scores + top, [](float x) { return std::isfinite(x); }), "nonfinite selector scores");
        predecessor = std::max_element(scores, scores + top) - scores;
        const float id = row[predecessor];
        check(id >= 0 && id < vocab && id == std::floor(id), "invalid DFlash2 candidate ID");
        path.push_back((llama_token) id);
    }
    return path;
}

void report(const char * name, const std::vector<llama_token> & path, const std::vector<llama_token> & target) {
    const auto match = std::mismatch(path.begin(), path.end(), target.begin() + 1, target.end());
    printf("%s accepted %td/%zu ids", name, match.first - path.begin(), path.size());
    for (llama_token id : path) printf(" %d", id);
    printf("\n");
}

} // namespace

int main(int argc, char ** argv) try {
    check(argc == 4, "usage: dflash2_probe target.gguf draft.gguf max_prompt < features.bin");
    char * end = nullptr;
    const long max_prompt = std::strtol(argv[3], &end, 10);
    check(*end == '\0' && max_prompt > 0 && max_prompt <= limit, "invalid max_prompt");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    model_ptr target(llama_model_load_from_file(argv[1], mp), llama_model_free);
    model_ptr draft(llama_model_load_from_file(argv[2], mp), llama_model_free);
    check(target && draft, "cannot load target or draft GGUF");
    check(llama_model_dflash_variant(draft.get()) == LLAMA_DFLASH_VARIANT_DFLASH2 &&
          llama_model_dflash_selector_top_k(draft.get()) == top &&
          llama_model_n_embd_out(draft.get()) == hidden,
          "unexpected DFlash2 model dimensions");
    auto cp = llama_context_default_params();
    cp.n_ctx = max_prompt + block;
    cp.n_batch = cp.n_ubatch = std::max<int>(max_prompt, block);
    cp.n_threads = cp.n_threads_batch = 4;
    cp.n_outputs_max = block;
    context_ptr ctx_target(llama_init_from_model(target.get(), cp), llama_free);
    check(ctx_target != nullptr, "cannot create target context");
    cp.ctx_other = ctx_target.get();
    context_dump dump;
    const char * dump_dir = std::getenv("QWEN4_DFLASH2_CONTEXT_DUMP");
    const bool capture_block = std::getenv("QWEN4_DFLASH2_BLOCK_DUMP") != nullptr;
    check(!capture_block || (dump_dir && *dump_dir), "block dump requires QWEN4_DFLASH2_CONTEXT_DUMP");
    if (dump_dir && *dump_dir) {
        cp.cb_eval = dump_context_tensor;
        cp.cb_eval_user_data = &dump;
    }
    context_ptr ctx_draft(llama_init_from_model(draft.get(), cp), llama_free);
    check(ctx_draft != nullptr, "cannot create draft context");
    llama_set_embeddings_nextn(ctx_draft.get(), true, false);

    int index = 0;
    int32_t n = 0;
    for (size_t bytes; (bytes = fread(&n, 1, sizeof(n), stdin)) != 0; ) {
        check(bytes == sizeof(n) && n > 0 && n <= max_prompt, "invalid prompt length");
        std::vector<llama_token> tokens(n);
        check(fread(tokens.data(), sizeof(tokens[0]), n, stdin) == (size_t) n, "truncated token IDs");
        const auto expected = target_path(ctx_target.get(), tokens);
        printf("case %d prompt %d anchor %d target", ++index, n, expected[0]);
        for (auto it = expected.begin() + 1; it != expected.end(); ++it) printf(" %d", *it);
        printf("\n");
        std::vector<float> features((size_t) n * feature_width);
        for (const char * name : {"llama", "quartz"}) {
            check(fread(features.data(), sizeof(float), features.size(), stdin) == features.size(), "truncated feature rows");
            fs::path directory;
            if (cp.cb_eval) directory = fs::path(dump_dir) / std::to_string(index) / name;
            report(name, draft_path(ctx_draft.get(), features.data(), n, expected[0], dump, directory, capture_block), expected);
        }
        fflush(stdout);
    }
    check(index > 0 && !ferror(stdin), "missing or unreadable feature rows");
    return 0;
} catch (const std::runtime_error & e) {
    fprintf(stderr, "dflash2_probe: %s\n", e.what());
    return 1;
}
