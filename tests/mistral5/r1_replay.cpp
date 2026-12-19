/* Independent block oracle for the P0 llama.cpp CPU build (574eca8).
   p0=$HOME/projects/mxfp4-mi50/build/nemo/model/p0
   g++ -O2 -std=c++17 -ffp-contract=off -I"$p0/llama/ggml/include" tests/mistral5/r1_replay.cpp \
       -L"$p0/cpu/bin" -Wl,-rpath,"$p0/cpu/bin" -lggml-cpu -lggml-base -o build/r1_replay
   build/r1_replay model.gguf /path/to/QZ_M5_TAP [--boundary | --whole-block0]

   Default: the three short prompts. With --boundary, replay all nine
   boundary decisions, including the six sparse rows.
   With --whole-block0 the first attention output uses a single full-width
   dot. Expect a mismatch on qa0.0.l_out-0 (exit 1). Input errors exit 2.
*/
#include <ggml.h>
#include <ggml-cpu.h>
#include <gguf.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using std::string;
using std::to_string;
using std::vector;
using tensor = ggml_tensor;
using context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
constexpr int D = 3072, H = 24, K = 128, V = 64, R = 3, C = H * ((1 + R) * K + R * V);
constexpr int HD = 256, HQ = 16, USED = 10;
constexpr int IDX_DIM = 128, IDX_HEADS = 4, TOP_K = 2048;
struct mismatch : std::runtime_error { using std::runtime_error::runtime_error; };

// Use the original, unsliced GGUF. Nothing here includes Quartz or its loader.
struct model {
    context weights{nullptr, ggml_free};
    void * base;
    size_t size;

    explicit model(const char * path) : size(std::filesystem::file_size(path)) {
        ggml_context * meta = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file(path, {true, &meta}), gguf_free);
        weights.reset(meta);
        if (!file || !meta) throw std::runtime_error("cannot read GGUF metadata");
        const auto * output = ggml_get_tensor(meta, "output.weight");
        if (!output || output->ne[0] != D || output->ne[1] != 262144 || output->type != GGML_TYPE_Q8_0)
            throw std::runtime_error("expected the P0 NemoChonk GGUF");
        const int fd = open(path, O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open GGUF");
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("cannot map GGUF");
        auto * g = file.get();
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            auto * w = ggml_get_tensor(meta, gguf_get_tensor_name(g, i));
            const size_t offset = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i);
            if (!w || offset > size || ggml_nbytes(w) > size - offset) {
                munmap(base, size);
                throw std::runtime_error("bad GGUF tensor");
            }
            w->data = static_cast<char *>(base) + offset;
        }
    }
    ~model() { munmap(base, size); }
};

// All TP2 emulation lives here. GGML executes each half-width matmul
// with its own CPU type traits (quantize_row_q8_0, Q8_0 or MXFP4 dot).
// Up projections and vocabulary rows are independent, so compute them whole.
struct tp2 {
    ggml_context * ctx;
    bool whole;

    tensor * half(tensor * t, int rank) {
        const int64_t n = t->ne[0] / 2;
        return ggml_view_3d(ctx, t, n, t->ne[1], t->ne[2], t->nb[1], t->nb[2],
                            rank * ggml_row_size(t->type, n));
    }

    tensor * partial(tensor * w, tensor * x, int rank) {
        return ggml_mul_mat(ctx, half(w, rank), half(x, rank));
    }

    tensor * project(tensor * w, tensor * x, bool attention = false) {
        if (whole && attention) return ggml_mul_mat(ctx, w, x); // negative control
        return ggml_add(ctx, partial(w, x, 0), partial(w, x, 1));
    }

    // The specified routed reduction weights ten local down dots by FMA
    // in router order before adding the cards.
    static void weighted(tensor * dst, int, int, void *) {
        auto * down = ggml_get_data_f32(dst->src[0]);
        auto * weights = ggml_get_data_f32(dst->src[1]);
        auto * sum = ggml_get_data_f32(dst);
        const int n = dst->ne[0];
        std::fill_n(sum, n, 0.f);
        for (int r = 0; r < USED; ++r)
            for (int i = 0; i < n; ++i) sum[i] = std::fma(weights[r], down[r*n + i], sum[i]);
    }

    tensor * routed(tensor * w, tensor * x, tensor * ids, tensor * weights) {
        auto local = [&](int rank) {
            auto * down = ggml_mul_mat_id(ctx, half(w, rank), half(x, rank), ids);
            tensor * args[] = {down, weights};
            return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], 1, 1, 1, args, 2, weighted, 1, nullptr);
        };
        return ggml_add(ctx, local(0), local(1));
    }

    tensor * combine(tensor * shared_down, tensor * shared, tensor * up, tensor * latent) {
        auto local = [&](int rank) {
            return ggml_add(ctx, partial(shared_down, shared, rank), partial(up, latent, rank));
        };
        return ggml_add(ctx, local(0), local(1));
    }
};

struct replay {
    const model & file;
    string prefix, block;
    int layer, length;
    context arena{ggml_init({32u << 20, nullptr, false}), ggml_free};
    ggml_context * ctx = arena.get();
    tp2 split;
    vector<std::pair<string, tensor *>> checks;

    replay(const model & file, const string & row, int i, int length, bool control = false)
        : file(file), prefix(row), block(i < 0 ? "" : "blk." + to_string(i) + "."),
          layer(i), length(length), split{ctx, control} {}

    tensor * find(const char * suffix) const {
        return ggml_get_tensor(file.weights.get(), (block + suffix).c_str());
    }
    tensor * w(const char * suffix) const {
        if (auto * t = find(suffix)) return t;
        throw std::runtime_error("missing tensor " + block + suffix);
    }

    string path(const string & name, int i) const {
        return prefix + name + (i < 0 ? "" : "-" + to_string(i));
    }
    static void load(const string & name, void * dst, size_t size) {
        std::ifstream f(name, std::ios::binary | std::ios::ate);
        if (f.tellg() != std::streamoff(size) || !f.seekg(0).read(static_cast<char *>(dst), size))
            throw std::runtime_error("missing or invalid tap " + name);
    }
    tensor * input(const char * name, int n, int m, int depth = 1) {
        auto * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, m, depth);
        load(path(name, layer), t->data, ggml_nbytes(t));
        return t;
    }
    // Checks are graph roots. Their saved values are only read after
    // evaluation, never substituted for an intermediate CPU result.
    void check(const string & name, tensor * t) {
        checks.emplace_back(path(name, layer), ggml_is_contiguous(t) ? t : ggml_cont(ctx, t));
    }

    // Use CPU ops for the actual arithmetic, including the small HC matmuls.
    tensor * read(tensor * streams, const char * weights, const char * norm) {
        auto * x = ggml_reshape_1d(ctx, ggml_mul_mat(ctx, w(weights), streams), D);
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), w(norm));
    }
    tensor * write(tensor * streams, const char * mix, const char * weights, tensor * update) {
        auto * x = ggml_mul_mat(ctx, w(mix), streams);
        auto * y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w(weights), 1, 3), ggml_reshape_2d(ctx, update, 1, D));
        return ggml_add(ctx, x, y);
    }
    tensor * mm(const char * name, tensor * x) { return ggml_mul_mat(ctx, w(name), x); }

    tensor * gdp(tensor * x) {
        auto * qkv = ggml_concat(ctx, mm("attn_q.weight", x), mm("attn_k.weight", x), 0);
        qkv = ggml_concat(ctx, qkv, mm("attn_v.weight", x), 0);
        auto * raw = ggml_concat(ctx, input("history_in", C, 3), qkv, 1);
        check("conv_input", ggml_view_2d(ctx, raw, C, 3, raw->nb[1], raw->nb[1]));
        auto * conv = ggml_ssm_conv(ctx, ggml_cont(ctx, ggml_transpose(ctx, raw)), w("ssm_conv1d.weight"));
        auto * mixed = ggml_silu(ctx, conv);
        auto part = [&](int offset, int n, int count) {
            return ggml_view_3d(ctx, mixed, n, H, count, n*sizeof(float), n*H*sizeof(float), offset*sizeof(float));
        };
        auto l2 = [&](tensor * t) {
            return ggml_scale(ctx, ggml_rms_norm(ctx, t, 1e-6f/K), 1.f/std::sqrt(float(K)));
        };
        auto * q = l2(part(0, K, 1));
        auto * k = l2(part(H*K, K, R));
        auto * v = part((1 + R)*H*K, V, R);
        auto * beta = ggml_sigmoid(ctx, mm("ssm_beta.weight", x));
        auto * g = ggml_softplus(ctx, ggml_add(ctx, mm("ssm_alpha.weight", x), w("ssm_dt.bias")));
        g = ggml_mul(ctx, g, w("ssm_a.weight")); // this GGUF has no negative decay floor

        // The P0 gated-delta op stores [head, value, key], padded to K values.
        auto * state = ggml_cont(ctx, ggml_permute(ctx, input("state_in", V, K, H), 1, 0, 2, 3));
        state = ggml_pad(ctx, state, 0, K - V, 0, 0);
        q = ggml_pad_ext(ctx, q, 0, 0, 0, 0, R - 1, 0, 0, 0);
        g = ggml_pad(ctx, ggml_reshape_3d(ctx, g, 1, H, 1), 0, 0, R - 1, 0);
        v = ggml_pad(ctx, v, K - V, 0, 0, 0);
        beta = ggml_reshape_3d(ctx, beta, 1, H, R);
        auto * out = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        auto * next = ggml_view_3d(ctx, out, K, V, H, K*sizeof(float), K*K*sizeof(float), R*H*K*sizeof(float));
        check("new_state", ggml_permute(ctx, next, 1, 0, 2, 3));
        auto * last = ggml_view_2d(ctx, out, V, H, K*sizeof(float), (R - 1)*H*K*sizeof(float));
        auto * gate = ggml_silu(ctx, mm("attn_gate.weight", x));
        auto * gated = ggml_mul(ctx, ggml_cont_1d(ctx, last, V*H), gate);
        auto * norm = ggml_rms_norm(ctx, ggml_reshape_2d(ctx, gated, V, H), 1e-5f);
        return ggml_mul(ctx, ggml_reshape_1d(ctx, norm, V*H), w("ssm_norm.weight"));
    }

    // Replay the new cache row with ggml. Only the prefix comes from R1.
    tensor * cache(const char * name, tensor * projected, int n) {
        const int width = projected->ne[0];
        auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, n);
        ggml_set_zero(t);
        load(path(name, layer), t->data, length*t->nb[1]);
        auto * cur = ggml_cast(ctx, projected, GGML_TYPE_F16);
        run(cur);
        auto * last = static_cast<ggml_fp16_t *>(t->data) + (length - 1)*width;
        compare(path(name, layer), cur, last);
        std::memcpy(last, cur->data, ggml_nbytes(cur));
        return t;
    }

    // Independent P0 select.hip oracle. Find the cutoff by partitioning
    // signed-float keys, then emit winners and ties in position order.
    tensor * select(const float * scores) {
        auto key = [](float x) {
            uint32_t u;
            std::memcpy(&u, &x, sizeof(u));
            return u >> 31 ? ~u : u ^ 0x80000000u;
        };
        vector<uint32_t> keys(length);
        std::transform(scores, scores + length, keys.begin(), key);
        auto kth = keys.begin() + TOP_K - 1;
        std::nth_element(keys.begin(), kth, keys.end(), std::greater<uint32_t>());
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, TOP_K);
        auto * out = static_cast<int32_t *>(ids->data);
        int at = 0;
        for (bool tie : {false, true}) {
            for (int j = 0; j < length && at < TOP_K; ++j) {
                const uint32_t value = key(scores[j]);
                if (tie ? value == *kth : value > *kth) out[at++] = j;
            }
        }
        if (at != TOP_K) throw std::runtime_error("incomplete index set");
        return ids;
    }

    tensor * indexer(tensor * x, int n) {
        auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        for (int j = 0; j < n; ++j) ggml_get_data_f32(mask)[j] = j < length ? 0.f : -INFINITY;
        auto norm = [&](tensor * t, const char * scale, const char * bias) {
            return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, t, 1e-6f), w(scale)), w(bias));
        };
        auto * k = norm(mm("indexer.attn_k.weight", x), "indexer.k_norm.weight", "indexer.k_norm.bias");
        auto * keys = cache("indexer_key", k, n);
        if (length <= TOP_K) return mask;

        auto * q = norm(x, "indexer.q_norm.weight", "indexer.q_norm.bias");
        q = ggml_reshape_4d(ctx, mm("indexer.attn_q_b.weight", q), IDX_DIM, IDX_HEADS, 1, 1);
        keys = ggml_reshape_4d(ctx, keys, IDX_DIM, 1, n, 1);
        auto * weights = ggml_scale(ctx, mm("indexer.proj.weight", x), 1.f/std::sqrt(float(IDX_DIM * IDX_HEADS)));
        auto * scores = ggml_lightning_indexer(ctx, q, keys, weights, ggml_cast(ctx, mask, GGML_TYPE_F16));
        run(scores);
        verify(path("indexer_score", layer), ggml_view_1d(ctx, scores, length, 0));
        auto * ids = select(ggml_get_data_f32(scores));
        verify(path("indexer_top_k", layer), ids);

        // build_top_k_mask preserves the original positions and padding.
        auto * sparse = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        std::fill_n(ggml_get_data_f32(sparse), n, -INFINITY);
        for (int j = 0; j < TOP_K; ++j)
            ggml_get_data_f32(sparse)[static_cast<int32_t *>(ids->data)[j]] = 0.f;
        return sparse;
    }

    tensor * mqa(tensor * x) {
        // Use the CPU cache's padded length so the fp16/fp32 dot and
        // vector softmax see the same zero/masked tail as in P0.
        const int n = (length + 255) / 256 * 256;
        auto * q = ggml_reshape_3d(ctx, mm("attn_q.weight", x), HD, 1, HQ);
        auto * k = cache("key", mm("attn_k.weight", x), n);
        auto * v = cache("value", mm("attn_v.weight", x), n);
        auto * mask = indexer(x, n);
        auto * probs = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), mask, 1.f/std::sqrt(float(HD)), 0.f);
        auto * out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), probs);
        return ggml_reshape_1d(ctx, out, HD*HQ);
    }

    tensor * activate(tensor * up) {
        auto * clamped = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.f/16)), 16.f);
        return ggml_sqr(ctx, ggml_relu(ctx, clamped));
    }

    tensor * moe(tensor * x, tensor * routed) {
        auto * logits = mm("ffn_gate_inp.weight", routed);
        auto * latent = mm("ffn_latent_down.weight", routed);
        auto * p = ggml_sigmoid(ctx, logits);
        auto * ids = ggml_argsort_top_k(ctx, ggml_add(ctx, p, w("exp_probs_b.bias")), USED);
        auto * raw = ggml_get_rows(ctx, ggml_reshape_2d(ctx, p, 1, p->ne[0]), ids);
        raw = ggml_reshape_1d(ctx, raw, USED);
        auto * norm = ggml_div(ctx, raw, ggml_clamp(ctx, ggml_sum_rows(ctx, raw), 0x1p-14f, INFINITY));
        auto * scaled = ggml_scale(ctx, norm, 3.16f);
        check("ffn_moe_topk", ids);
        check("ffn_moe_weights_norm", norm);
        check("ffn_moe_weights_scaled", scaled);

        auto * up = ggml_mul_mat_id(ctx, w("ffn_up_exps.weight"), latent, ids);
        latent = split.routed(w("ffn_down_exps.weight"), activate(up), ids, scaled);
        latent = ggml_mul(ctx, ggml_rms_norm(ctx, latent, 1e-5f), w("ffn_routed_norm.weight"));
        auto * shared = activate(mm("ffn_up_shexp.weight", x));
        return split.combine(w("ffn_down_shexp.weight"), shared, w("ffn_latent_up.weight"), latent);
    }

    static void compare(const string & name, tensor * t, const void * expected) {
        if (!std::memcmp(t->data, expected, ggml_nbytes(t))) return;
        const size_t size = ggml_type_size(t->type);
        const auto * actual = static_cast<const unsigned char *>(t->data);
        const auto * target = static_cast<const unsigned char *>(expected);
        int64_t first = -1, count = 0;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            if (!std::memcmp(actual + i*size, target + i*size, size)) continue;
            if (!count++) first = i;
        }
        unsigned a = 0, b = 0;
        std::memcpy(&a, actual + first*size, size);
        std::memcpy(&b, target + first*size, size);
        std::fprintf(stderr, "%s: %lld/%lld differ, first [%lld] CPU=0x%08x R1=0x%08x\n",
                     name.c_str(), (long long) count, (long long) ggml_nelements(t), (long long) first, a, b);
        throw mismatch("bitwise mismatch");
    }

    static void verify(const string & name, tensor * t) {
        vector<unsigned char> expected(ggml_nbytes(t));
        load(name, expected.data(), expected.size());
        compare(name, t, expected.data());
    }

    void run(tensor * result = nullptr) {
        auto * graph = ggml_new_graph_custom(ctx, 512, false);
        if (result) ggml_build_forward_expand(graph, result);
        else for (auto & item : checks) ggml_build_forward_expand(graph, item.second);
        if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("ggml CPU graph failed");
        if (result) return;
        for (auto & [name, t] : checks) verify(name, t);
    }

    void execute() {
        auto * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 3);
        // The head's input is the saved output of the last trunk block.
        load(layer < 0 ? path("l_out", 39) : path("l_in", layer), raw->data, ggml_nbytes(raw));
        auto * streams = ggml_cont(ctx, ggml_transpose(ctx, raw));
        if (layer < 0) {
            auto * y = read(streams, "hc_head_read.weight", "output_norm.weight");
            check("result_norm", y);
            check("logits", mm("output.weight", y));
        } else {
            auto * x = read(streams, "hc_attn_read.weight", "attn_norm.weight");
            check("attn_norm", x);
            auto * shortcut = find("hc_moe_read.weight") ?
                read(streams, "hc_moe_read.weight", "ffn_pre_exp_norm.weight") : nullptr;
            auto * heads = find("ssm_conv1d.weight") ? gdp(x) : mqa(x);
            auto * attn = split.project(w("attn_output.weight"), heads, true);
            streams = write(streams, "hc_attn_mix.weight", "hc_attn_write.weight", attn);
            if (find("ffn_norm.weight")) {
                x = read(streams, "hc_ffn_read.weight", "ffn_norm.weight");
                auto * ff = shortcut ? moe(x, shortcut) :
                    split.project(w("ffn_down.weight"), activate(mm("ffn_up.weight", x)));
                streams = write(streams, "hc_ffn_mix.weight", "hc_ffn_write.weight", ff);
            }
            check("l_out", ggml_transpose(ctx, streams));
        }
        run();
    }
};
} // namespace

int main(int argc, char ** argv) {
    const bool control = argc == 4 && !std::strcmp(argv[3], "--whole-block0");
    const bool boundary = argc == 4 && !std::strcmp(argv[3], "--boundary");
    if (argc < 3 || argc > 4 || (argc == 4 && !control && !boundary)) {
        std::fprintf(stderr, "usage: r1_replay model.gguf tap-dir [--boundary | --whole-block0]\n");
        return 2;
    }
    try {
        auto start = std::chrono::steady_clock::now();
        ggml_cpu_init();
        model file(argv[1]);
        int blocks = 0, heads = 0;
        for (string prompt : {"qa0", "qa1", "code", "boundary"}) {
            if ((prompt == "boundary") != boundary) continue;
            for (int row = 0; row < 9; ++row) {
                if (!boundary && row != 0 && row != 1 && row != 4) continue;
                string prefix = string(argv[2]) + "/" + prompt + "." + to_string(row) + ".";
                int length = (boundary ? 2046 : prompt == "qa1" ? 28 : 29) + row;
                for (int i = 0; i < 40; ++i) {
                    replay(file, prefix, i, length, control).execute();
                    if (control) {
                        std::puts("Unexpected match with whole-width block 0 attention output");
                        return 0;
                    }
                    ++blocks;
                }
                replay(file, prefix, -1, length).execute();
                ++heads;
                std::printf("%s.%d  40 blocks and head bit-exact%s\n", prompt.c_str(), row,
                            length > TOP_K ? ", including indexer scores and ordered IDs" : "");
            }
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("PASS %d blocks, %d heads bit-exact in %.3f s\n", blocks, heads, sec);
        return 0;
    } catch (const mismatch & e) {
        std::fprintf(stderr, "Replay FAIL: %s\n", e.what());
        return 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Replay error: %s\n", e.what());
        return 2;
    }
}
