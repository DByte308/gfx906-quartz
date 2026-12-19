/* Independent block oracle for the P0 llama.cpp CPU build (574eca8).
   p0=$HOME/projects/mxfp4-mi50/build/nemo/model/p0
   g++ -O2 -std=c++17 -ffp-contract=off -rdynamic -I"$p0/llama/ggml/include" -I"$p0/llama/ggml/src/ggml-cpu" tests/mistral5/r1_replay.cpp \
       -L"$p0/cpu/bin" -Wl,-rpath,"$p0/cpu/bin" -lggml-cpu -lggml-base -o build/r1_replay
   build/r1_replay model.gguf /path/to/QZ_M5_TAP [--mtp | --decode | --moe | --mqa | --gdp | --qa0 | --boundary | --whole-block0]

   --mtp replays eight rounds from QZ_M5_MTP_TAP=dir with MTP enabled (the default with blk.40).
   --decode checks the first qa0 decode row and the first sparse
   boundary row. Use QZ_M5_MSCHK=1 QZ_M5_TAP=dir with r1_run on
   qa0.i32 --greedy 33 and boundary.i32 --greedy 15.
   --moe replays all 29 rows of each routed sublayer from a single
   qa0 chunk. Capture with QZ_M5_MOE_TAP=1 QZ_M5_MOE_MODE=r1
   QZ_M5_GDP_MODE=r1 QZ_M5_DSA_MODE=r1 QZ_M5_TAP=dir r1_run model.gguf qa0.i32
   --mqa expects qa0/ and boundary/ below the tap directory, captured
   with QZ_M5_DSA_TAP=1 QZ_M5_DSA_MODE=check and qz_generate(max_new=1).
   Prefill all 29 qa0 tokens. For boundary append the first eight forced
   IDs to the 2046-token prompt and set QZ_M5_TEST_CHUNK=2045, leaving
   three dense and six sparse rows in the tapped chunk.
   --gdp checks all 29 rows of every qa0 GDP block using the taps from
   QZ_M5_GDP_MODE=r1 QZ_M5_GDP_TAP=1 QZ_M5_TAP=dir r1_run model.gguf qa0.i32
   Compile with -DQZ_NC=4 for taps from the four-way build.
   Default: the three short prompts. --qa0 replays qa0 rows 0 through 8.
   With --boundary, replay all nine
   boundary decisions, including the six sparse rows.
   With --whole-block0 the first attention output uses a single full-width
   dot. Expect a mismatch on qa0.0.l_out-0 (exit 1). Input errors exit 2.
*/
#include "cpu_tp2.h"

namespace {
using namespace cpu_tp2;

struct replay : block_graph {
    string prefix;
    int layer, length;
    bool online = false;
    vector<std::pair<string, tensor *>> checks;

    replay(const model & file, const string & row, int i, int length, bool control = false, int n = 1)
        : block_graph(file, i, n, (n == 1 ? 32u : 192u) << 20, control), prefix(row), layer(i), length(length) {}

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

    tensor * recurrent_heads(tensor * x) {
        auto * state = ggml_cont(ctx, ggml_permute(ctx, input("state_in", V, K, H), 1, 0, 2, 3));
        state = ggml_pad(ctx, state, 0, K - V, 0, 0);
        auto result = gdp(x, input("history_in", C, 3), state);
        check("conv_input", result.history);
        check("new_state", result.state);
        return result.heads;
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

    tensor * indexer(tensor * x, int n) {
        auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        for (int j = 0; j < n; ++j) ggml_get_data_f32(mask)[j] = j < length ? 0.f : -INFINITY;
        auto * keys = cache("indexer_key", index_key(x), n);
        if (length <= TOP_K) return online ? nullptr : mask;
        auto * scores = index_scores(x, keys, mask, online);
        run(scores);
        verify(path("indexer_score", layer), ggml_view_1d(ctx, scores, length, 0));
        auto * ids = select(ggml_get_data_f32(scores), length);
        verify(path("indexer_top_k", layer), ids);

        if (online) return ids;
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
        auto * k = cache("key", mm("attn_k.weight", x), n);
        auto * v = cache("value", mm("attn_v.weight", x), n);
        auto * selection = indexer(x, n);
        if (!online) return attention(x, k, v, selection);
        auto * heads = attention(x, k, v, nullptr, 1, length-1, selection);
        check("mqa_heads", heads);
        return heads;
    }

    double online_replay() {
        split.prefill = tokens;
        online = true;
        execute();
        // This is the *same* R1 query and cache, with the ID list already
        // verified against an independent CPU order statistic in indexer().
        vector<float> a(HD*HQ), b(HD*HQ);
        load(path("mqa_heads", layer), a.data(), a.size()*sizeof(float));
        load(path("two_pass", layer), b.data(), b.size()*sizeof(float));
        double aa = 0, bb = 0, ab = 0;
        for (int j = 0; j < HD*HQ; ++j) {
            aa += double(a[j])*a[j];
            bb += double(b[j])*b[j];
            ab += double(a[j])*b[j];
        }
        const double cosine = ab/std::sqrt(aa*bb);
        if (!(cosine >= 0.999999)) throw mismatch(path("two_pass", layer)+" cosine "+to_string(cosine));
        return cosine;
    }

    tensor * routed_ffn(tensor * x, tensor * routed) {
        auto result = moe(x, routed, online ? 1 : 0);
        check("ffn_moe_topk", result.ids);
        check("ffn_moe_weights_norm", result.norm);
        check("ffn_moe_weights_scaled", result.scaled);
        return result.update;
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
        if (ggml_graph_compute_with_ctx(ctx, graph, tokens > 1 ? 10 : 1) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("ggml CPU graph failed");
        if (result) return;
        for (auto & [name, t] : checks) verify(name, t);
    }

    void moe_chunk() {
        split.prefill = tokens;
        // Rebuild the shortcut from the pre-mixer streams and the
        // shared expert input from the post-mixer streams.
        auto residual = [&](const char * name) {
            auto * raw = input(name, D, 3, tokens);
            return ggml_cont_2d(ctx, ggml_permute(ctx, raw, 1, 0, 2, 3), 3, D*tokens);
        };
        auto * shortcut = read(residual("moe_before"), "hc_moe_read.weight", "ffn_pre_exp_norm.weight");
        check("moe_shortcut", shortcut);
        auto * streams = residual("moe_in");
        auto * x = read(streams, "hc_ffn_read.weight", "ffn_norm.weight");
        auto result = moe(x, shortcut, tokens);
        check("moe_projected", result.projected);
        check("moe_ids", result.ids);
        check("moe_norm", result.norm);
        check("moe_scaled", result.scaled);
        check("moe_latent", result.latent);
        check("moe_update", result.update);
        streams = write(streams, "hc_ffn_mix.weight", "hc_ffn_write.weight", result.update);
        check("moe_out", ggml_permute(ctx, ggml_reshape_3d(ctx, streams, 3, D, tokens), 1, 0, 2, 3));
        run();
    }

    void chunk() {
        split.prefill = tokens;
        // Full joined input at the start of the prompt. Build every row
        // independently of the GPU's projections, factors and state.
        auto * raw = input("gdp_in", D, 3, tokens);
        auto * streams = ggml_cont_2d(ctx, ggml_permute(ctx, raw, 1, 0, 2, 3), 3, D*tokens);
        auto * x = read(streams, "hc_attn_read.weight", "attn_norm.weight");
        auto * history = ggml_set_zero(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 3));
        auto * state = ggml_set_zero(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, K, H));
        auto result = gdp(x, history, state, tokens);
        check("conv_input", result.history);
        check("new_state", result.state);
        check("gdp_heads", result.heads);
        auto * shortcut = find("hc_moe_read.weight") ?
            read(streams, "hc_moe_read.weight", "ffn_pre_exp_norm.weight") : nullptr;
        auto * attn = split.project(w("attn_output.weight"), result.heads, true);
        streams = write(streams, "hc_attn_mix.weight", "hc_attn_write.weight", attn);
        if (find("ffn_norm.weight")) {
            x = read(streams, "hc_ffn_read.weight", "ffn_norm.weight");
            auto * ff = shortcut ? moe(x, shortcut, tokens).update :
                split.project(w("ffn_down.weight"), activate(mm("ffn_up.weight", x)));
            streams = write(streams, "hc_ffn_mix.weight", "hc_ffn_write.weight", ff);
        }
        check("gdp_out", ggml_permute(ctx, ggml_reshape_3d(ctx, streams, 3, D, tokens), 1, 0, 2, 3));
        run();
    }

    void draft(int id) {
        auto * token = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_i32_1d(token, 0, id);
        auto r = nextn(token, input("previous", D, 1), [&](tensor * xn) { return mqa(xn); });
        check("attn_norm", r.normalized);
        check("ffn_moe_topk", r.routed.ids);
        check("ffn_moe_weights_norm", r.routed.norm);
        check("ffn_moe_weights_scaled", r.routed.scaled);
        checks.emplace_back(path("result_norm", -1), r.hidden);
        checks.emplace_back(path("logits", -1), draft_head(r.hidden));
        run();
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
            auto * heads = find("ssm_conv1d.weight") ? recurrent_heads(x) : mqa(x);
            auto * attn = split.project(w("attn_output.weight"), heads, true);
            streams = write(streams, "hc_attn_mix.weight", "hc_attn_write.weight", attn);
            if (find("ffn_norm.weight")) {
                x = read(streams, "hc_ffn_read.weight", "ffn_norm.weight");
                auto * ff = shortcut ? routed_ffn(x, shortcut) :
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
    const bool mtp = argc == 4 && !std::strcmp(argv[3], "--mtp");
    const bool decode = argc == 4 && !std::strcmp(argv[3], "--decode");
    const bool moe = argc == 4 && !std::strcmp(argv[3], "--moe");
    const bool mqa = argc == 4 && !std::strcmp(argv[3], "--mqa");
    const bool gdp = argc == 4 && !std::strcmp(argv[3], "--gdp");
    const bool qa0 = argc == 4 && !std::strcmp(argv[3], "--qa0");
    const bool control = argc == 4 && !std::strcmp(argv[3], "--whole-block0");
    const bool boundary = argc == 4 && !std::strcmp(argv[3], "--boundary");
    if (argc < 3 || argc > 4 || (argc == 4 && !mtp && !decode && !control && !boundary && !qa0 && !gdp && !mqa && !moe)) {
        std::fprintf(stderr, "usage: r1_replay model.gguf tap-dir [--mtp | --decode | --moe | --mqa | --gdp | --qa0 | --boundary | --whole-block0]\n");
        return 2;
    }
    try {
        auto start = std::chrono::steady_clock::now();
        ggml_cpu_init();
        model file(argv[1]);
        int blocks = 0, heads = 0;
        if (mtp) {
            for (int t = 0; t < 8; ++t) {
                const string prefix = string(argv[2])+"/mtp."+to_string(t)+".";
                int row[2];
                replay::load(prefix+"token_pos-40", row, sizeof(row));
                if (unsigned(row[0]) >= 262144 || unsigned(row[1]) >= (1u<<20))
                    throw std::runtime_error("bad NextN token or position");
                replay(file, prefix, 40, row[1]+1).draft(row[0]);
            }
            std::printf("PASS 8 NextN rounds, hidden and logits bit-exact in %.3f s\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
            return 0;
        }
        if (mqa) {
            for (bool longer : {false, true}) {
                const string name = longer ? "boundary" : "qa0";
                const int count = longer ? 9 : 29, first = longer ? 2046 : 1;
                int layers = 0;
                for (int i = 0; i < 40; ++i) {
                    if (replay(file, "", i, 1).find("ssm_conv1d.weight")) continue;
                    double worst = 1;
                    for (int row = 0; row < count; ++row) {
                        const string prefix = string(argv[2])+"/"+name+"/generate."+to_string(row)+".";
                        replay r(file, prefix, i, first+row);
                        worst = std::min(worst, r.online_replay());
                    }
                    std::printf("%s block %d: %d rows exact, minimum online/two-pass cosine %.13f\n",
                                name.c_str(), i, count, worst);
                    ++layers;
                    blocks += count;
                }
                if (layers != 8) throw mismatch("expected eight MQA blocks");
            }
            std::printf("PASS %d MQA block rows bit-exact including FP16 writes, scores, ordered IDs, heads and residuals in %.3f s\n",
                        blocks, std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
            return 0;
        }
        if (gdp || moe) {
            for (int i = 0; i < 40; ++i) {
                replay r(file, string(argv[2]) + "/qa0.0.", i, 29, false, 29);
                if (moe) {
                    if (!r.find("ffn_up_exps.weight")) continue;
                    r.moe_chunk();
                } else {
                    if (!r.find("ssm_conv1d.weight")) continue;
                    r.chunk();
                }
                ++blocks;
            }
            if (moe) {
                if (blocks != 28) throw mismatch("expected 28 routed blocks");
                std::printf("PASS %d MoE blocks, 29 rows, IDs, weights, latents, updates and residuals bit-exact in %.3f s\n",
                            blocks, std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
                return 0;
            }
            if (blocks != 32) throw mismatch("expected 32 GDP blocks");
            std::printf("PASS %d GDP blocks, 29 rows, all heads, histories, states and residuals bit-exact in %.3f s\n",
                        blocks, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            return 0;
        }
        for (string prompt : {"qa0", "qa1", "code", "boundary"}) {
            if (decode) {
                if (prompt != "qa0" && prompt != "boundary") continue;
            } else if ((prompt == "boundary") != boundary || (qa0 && prompt != "qa0")) continue;
            for (int row = 0; row < 9; ++row) {
                // First greedy step and first sparse decode step.
                if (decode && row != (prompt == "qa0" ? 1 : 3)) continue;
                if (!decode && !boundary && !qa0 && row != 0 && row != 1 && row != 4) continue;
                string prefix = string(argv[2]) + "/" + prompt + "." + to_string(row) + ".";
                int length = (prompt == "boundary" ? 2046 : prompt == "qa1" ? 28 : 29) + row;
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
