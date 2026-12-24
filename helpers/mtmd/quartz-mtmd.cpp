// quartz-mtmd <projector.gguf> <max tokens per image>
// The image encoder process behind quartz/vision/mtmd_client.h, which starts it with a
// socket as standard input. llama.cpp's libmtmd does the work, on the CPU.
#include "mtmd.h"
#include "mtmd-helper.h"
#include "llama.h"
#include "gguf.h"
#include "mtmd_client.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

static bool read_all(void * p, size_t n) {
    for (char * b = (char *) p; n;) {
        const ssize_t k = read(0, b, n);
        if (k <= 0) return false;
        b += k; n -= (size_t) k;
    }
    return true;
}
static bool write_all(const void * p, size_t n) {
    for (const char * b = (const char *) p; n;) {
        const ssize_t k = write(0, b, n);
        if (k <= 0) return false;
        b += k; n -= (size_t) k;
    }
    return true;
}

static void log_errors(ggml_log_level level, const char * text, void *) {
    static bool on = false;
    if (level != GGML_LOG_LEVEL_CONT) on = level == GGML_LOG_LEVEL_ERROR;
    if (on) fputs(text, stderr);
}

// libmtmd puts [IMG_END] after an image and needs a vocabulary for that text. Quartz adds
// the token itself, so any vocabulary that has the word will do.
static llama_model * small_vocab() {
    const char * text[] = { "<unk>", "<s>", "</s>", "[IMG_END]", "\u2581", "\n" };
    const float score[] = { 0, 0, 0, 0, 0, 0 };
    const int32_t type[] = { LLAMA_TOKEN_TYPE_UNKNOWN, LLAMA_TOKEN_TYPE_CONTROL, LLAMA_TOKEN_TYPE_CONTROL,
                             LLAMA_TOKEN_TYPE_CONTROL, LLAMA_TOKEN_TYPE_NORMAL, LLAMA_TOKEN_TYPE_NORMAL };
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", text, 6);
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, score, 6);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, type, 6);
    llama_model_params p = llama_model_default_params();
    p.vocab_only = true;
    llama_model * m = llama_model_init_from_user(g, [](ggml_tensor *, void *) {}, nullptr, p);
    gguf_free(g);
    return m;
}

static int projector_width(const char * path) {
    gguf_init_params p = { true, nullptr };
    gguf_context * g = gguf_init_from_file(path, p);
    if (!g) return 0;
    const int64_t k = gguf_find_key(g, "clip.vision.projection_dim");
    const int n = k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_UINT32 ? (int) gguf_get_val_u32(g, k) : 0;
    gguf_free(g);
    return n;
}

int main(int argc, char ** argv) {
    if (argc != 3) { fprintf(stderr, "usage: quartz-mtmd <projector.gguf> <max tokens per image>\n"); return 2; }
    mtmd_helper_log_set(log_errors, nullptr);
    llama_log_set(log_errors, nullptr);
    (void) !nice(5);              // the engine's threads come first
    llama_backend_init();

    qz_mtmd_hello hello{ projector_width(argv[1]) };
    llama_model * vocab = small_vocab();
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.print_timings = false;
    cp.warmup = false;
    const char * threads = getenv("QZ_IMG_THREADS");
    cp.n_threads = threads && atoi(threads) > 0 ? atoi(threads)
                 : std::max(1, (int) std::thread::hardware_concurrency() / 2);   // one per core
    cp.image_max_tokens = atoi(argv[2]);
    mtmd_context * ctx = vocab && hello.n_embd > 0 ? mtmd_init_from_file(argv[1], vocab, cp) : nullptr;
    if (!ctx || !mtmd_support_vision(ctx)) hello.n_embd = 0;
    if (!write_all(&hello, sizeof hello) || !hello.n_embd) return 1;

    std::vector<unsigned char> file;
    for (uint64_t size; read_all(&size, sizeof size);) {
        file.resize(size);
        if (!read_all(file.data(), size)) return 0;
        const auto t0 = std::chrono::steady_clock::now();
        qz_mtmd_reply r{};
        const float * rows = nullptr;
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_bitmap * bm = mtmd_helper_bitmap_init_from_buf(ctx, file.data(), size, false,
                                                            mtmd_helper_init_opt_default()).bitmap;
        if (bm && !mtmd_bitmap_is_audio(bm)) {
            const char * marker = mtmd_default_marker();
            const mtmd_input_text text = { marker, strlen(marker), false, true };
            const mtmd_bitmap * one = bm;
            const mtmd_input_chunk * image = nullptr;
            int images = 0;
            if (!mtmd_tokenize(ctx, chunks, &text, &one, 1))
                for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
                    const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
                    if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) { image = c; images++; }
                }
            if (images == 1 && !mtmd_encode_chunk(ctx, image) && (rows = mtmd_get_output_embd(ctx))) {
                r.rows = (int) mtmd_input_chunk_get_n_tokens(image);
                r.n_embd = hello.n_embd;
            }
        }
        r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool sent = write_all(&r, sizeof r) &&
                          (r.rows <= 0 || write_all(rows, (size_t) r.rows * r.n_embd * sizeof(float)));
        if (bm) mtmd_bitmap_free(bm);
        mtmd_input_chunks_free(chunks);
        if (!sent) break;
    }
    return 0;
}
