/* End-to-end TP2 oracle for the P0 CPU build of llama.cpp (574eca8).
   p0=$HOME/projects/mxfp4-mi50/build/nemo/model/p0
   g++ -O2 -std=c++17 -ffp-contract=off -rdynamic -I"$p0/llama/ggml/include" \
       -I"$p0/llama/ggml/src/ggml-cpu" tests/mistral5/cpu_tp2.cpp \
       -L"$p0/cpu/bin" -Wl,-rpath,"$p0/cpu/bin" -lggml-cpu -lggml-base -o build/cpu_tp2
   timeout -k 3s 275s build/cpu_tp2 model.gguf ~/quartz-ref/mistral5/r0 taps boundary

   One prompt per process. Each block consumes the full causal history
   in one CPU graph, retaining only its output streams for the next block.
   The only inputs to inference are the GGUF and the two ID files.
*/
#include "cpu_tp2.h"
#include "llamafile/sgemm.h"
#include "tiled/tiled.h"

// The P0 shared library dispatches batches to different accumulation
// trees. Decline those three optional paths in this executable only
// (-rdynamic) so ggml uses its one-token vec_dot and quantization code.
// The headers above check these hooks against the pinned CPU build.
extern "C" bool llamafile_sgemm(const ggml_compute_params *, int64_t, int64_t, int64_t,
                                const void *, int64_t, const void *, int64_t, void *, int64_t,
                                int, int, int) { return false; }
extern "C" bool ggml_compute_forward_mul_mat_tiled(const ggml_compute_params *, ggml_tensor *) {
    return false;
}
extern "C" bool ggml_compute_forward_mul_mat_id_tiled(const ggml_compute_params *, ggml_tensor *,
                                                      int64_t, int64_t, const int32_t *, char *) {
    return false;
}

namespace {
using namespace cpu_tp2;
namespace fs = std::filesystem;
constexpr int VOCAB = 262144, LAYERS = 40;

struct prompt {
    string name;
    int inputs, forced, rows;
};

prompt lookup(const string & name) {
    for (const auto & p : {prompt{"qa0", 29, 21, 21}, prompt{"qa1", 28, 19, 19},
                           prompt{"code", 29, 40, 13}, prompt{"boundary", 2046, 9, 9}})
        if (p.name == name) return p;
    throw std::runtime_error("unknown prompt " + name);
}

template<typename T>
vector<T> load(const fs::path & path, int n) {
    vector<T> data(n);
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto bytes = std::streamoff(n * sizeof(T));
    if (!f || f.tellg() != bytes || !f.seekg(0).read(reinterpret_cast<char *>(data.data()), bytes))
        throw std::runtime_error("missing or invalid file " + path.string());
    return data;
}

struct forward : block_graph {
    // The boundary graph needs space for all three GDP updates or the
    // ten selected experts. Release the arena at each block boundary.
    forward(const model & file, int layer, int n)
        : block_graph(file, layer, n, (64ull << 20) + n*(5ull << 30)/2048) {}

    void run(tensor * result) {
        auto * graph = ggml_new_graph_custom(ctx, 512, false);
        ggml_build_forward_expand(graph, result);
        if (ggml_graph_compute_with_ctx(ctx, graph, 10) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("ggml CPU graph failed at " + block);
    }

    tensor * embed(const vector<int32_t> & ids) {
        auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens);
        std::memcpy(input->data, ids.data(), ggml_nbytes(input));
        auto * table = ggml_get_tensor(file.weights.get(), "token_embd.weight");
        if (!table) throw std::runtime_error("missing token_embd.weight");
        auto * emb = ggml_get_rows(ctx, table, input);
        return ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, emb, 1, D*tokens), 3, D*tokens, 1, 1);
    }

    tensor * mqa(tensor * x) {
        const int n = (tokens + 255) / 256 * 256;
        auto cache = [&](tensor * y) {
            return ggml_cast(ctx, ggml_pad(ctx, y, 0, n - tokens, 0, 0), GGML_TYPE_F16);
        };
        auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, tokens);
        auto * data = ggml_get_data_f32(mask);
        for (int t = 0; t < tokens; ++t)
            for (int j = 0; j < n; ++j) data[t*n+j] = j <= t ? 0.f : -INFINITY;

        if (tokens > TOP_K) {
            // Every key comes from this block's own input. Only the last
            // six queries need scores. Ignore padding and future positions
            // when selecting, retaining time order in the attention dot.
            const int count = tokens - TOP_K;
            auto * query = ggml_view_2d(ctx, x, D, count, x->nb[1], TOP_K*x->nb[1]);
            auto * causal = ggml_view_2d(ctx, mask, n, count, mask->nb[1], TOP_K*mask->nb[1]);
            auto * scores = index_scores(query, cache(index_key(x)), causal);
            run(scores);
            for (int t = TOP_K; t < tokens; ++t) {
                auto * selected = select(ggml_get_data_f32(scores) + (t - TOP_K)*n, t + 1);
                auto * row = data + t*n;
                std::fill_n(row, n, -INFINITY);
                for (int i = 0; i < TOP_K; ++i) row[static_cast<int32_t *>(selected->data)[i]] = 0.f;
            }
        }
        return attention(x, cache(mm("attn_k.weight", x)), cache(mm("attn_v.weight", x)), mask);
    }

    void layer(vector<float> & data, const vector<int32_t> & ids, bool first) {
        auto * streams = first ? embed(ids) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, D*tokens);
        if (!first) std::memcpy(streams->data, data.data(), ggml_nbytes(streams));
        auto * x = read(streams, "hc_attn_read.weight", "attn_norm.weight");
        auto * shortcut = find("hc_moe_read.weight") ?
            read(streams, "hc_moe_read.weight", "ffn_pre_exp_norm.weight") : nullptr;
        tensor * heads;
        if (find("ssm_conv1d.weight")) {
            auto * history = ggml_set_zero(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 3));
            auto * state = ggml_set_zero(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, K, H));
            heads = gdp(x, history, state).heads;
        } else {
            heads = mqa(x);
        }
        auto * attn = split.project(w("attn_output.weight"), heads, true);
        streams = write(streams, "hc_attn_mix.weight", "hc_attn_write.weight", attn);
        if (find("ffn_norm.weight")) {
            x = read(streams, "hc_ffn_read.weight", "ffn_norm.weight");
            auto * ff = shortcut ? moe(x, shortcut).update :
                split.project(w("ffn_down.weight"), activate(mm("ffn_up.weight", x)));
            streams = write(streams, "hc_ffn_mix.weight", "hc_ffn_write.weight", ff);
        }
        run(streams);
        std::memcpy(data.data(), streams->data, ggml_nbytes(streams));
    }

    vector<float> head(const vector<float> & data) {
        // Only decision rows need vocabulary projections.
        auto * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, D*tokens);
        std::memcpy(streams->data, data.data() + data.size() - 3*D*tokens, ggml_nbytes(streams));
        auto * logits = mm("output.weight", read(streams, "hc_head_read.weight", "output_norm.weight"));
        run(logits);
        auto * values = ggml_get_data_f32(logits);
        return {values, values + VOCAB*tokens};
    }
};

vector<float> infer(const model & file, const fs::path & root, const prompt & p) {
    auto ids = load<int32_t>(root / (p.name + ".i32"), p.inputs);
    auto force = load<int32_t>(root / (p.name + ".force"), p.forced);
    // Decision 0 follows the prompt. The last prediction is never an input.
    ids.insert(ids.end(), force.begin(), force.begin() + p.rows - 1);
    for (int id : ids) if (id < 0 || id >= VOCAB) throw std::runtime_error("invalid token ID");
    vector<float> data(3*D*ids.size());
    for (int i = 0; i < LAYERS; ++i)
        forward(file, i, ids.size()).layer(data, ids, i == 0);
    return forward(file, -1, p.rows).head(data);
}

bool compare(const vector<float> & logits, const fs::path & taps, const prompt & p) {
    int exact = 0, same_id = 0;
    for (int row = 0; row < p.rows; ++row) {
        const auto name = p.name + "." + to_string(row) + ".logits";
        auto saved = load<float>(taps / name, VOCAB);
        const auto * cpu = logits.data() + row*VOCAB;
        int first = -1, count = 0;
        for (int i = 0; i < VOCAB; ++i) {
            if (!std::isfinite(cpu[i]) || !std::isfinite(saved[i]))
                throw std::runtime_error("non-finite logit in " + name);
            if (std::memcmp(cpu + i, &saved[i], sizeof(float))) {
                if (!count) first = i;
                ++count;
            }
        }
        int id = std::max_element(cpu, cpu + VOCAB) - cpu;
        int ref = std::max_element(saved.begin(), saved.end()) - saved.begin();
        exact += !count;
        same_id += id == ref;
        std::printf("%s length=%d CPU=%d R1=%d unequal=%d", name.c_str(), p.inputs + row, id, ref, count);
        if (count) std::printf(" first[%d] CPU=%a R1=%a", first, cpu[first], saved[first]);
        std::puts("");
    }
    bool pass = exact == p.rows && same_id == p.rows;
    std::printf("%s %s: exact %d/%d rows, argmax %d/%d, %d logits\n",
                pass ? "PASS" : "FAIL", p.name.c_str(), exact, p.rows, same_id, p.rows, VOCAB*p.rows);
    return pass;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: cpu_tp2 model.gguf id-dir tap-dir qa0|qa1|code|boundary\n");
        return 2;
    }
    try {
        const auto start = std::chrono::steady_clock::now();
        ggml_cpu_init();
        const auto p = lookup(argv[4]);
        auto logits = infer(model(argv[1]), argv[2], p);
        bool ok = compare(logits, argv[3], p);
        std::printf("Elapsed %.3f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "cpu_tp2: %s\n", e.what());
        return 2;
    }
}
