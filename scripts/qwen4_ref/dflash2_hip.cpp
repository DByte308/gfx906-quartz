// Standalone gfx906 DFlash2 context math probe. The Python driver supplies an
// I32 row count, I32 absolute positions, and F32 [row][tap][hidden] on stdin.
#include "arch/qwen4/qwen4_dflash2_context_kernels.h"
#include "arch/qwen4/qwen4_dflash2_taps.h"
#include "dflash2_hip_io.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <vector>

namespace {

constexpr int hidden = 2048, head = 128, kv = 2 * head;
constexpr int layers = std::size(q40::DF_TAP_LAYERS), input = layers * hidden;

} // namespace

int main(int argc, char ** argv) try {
    check(argc == 3, "usage: dflash2_hip draft.gguf output_dir < features.bin");
    int32_t n = 0;
    check(fread(&n, sizeof(n), 1, stdin) == 1 && n > 0 && n <= 2048, "invalid row count");
    std::vector<int32_t> positions(n);
    std::vector<float> features((size_t) n * input);
    check(fread(positions.data(), sizeof(int32_t), n, stdin) == (size_t) n &&
          fread(features.data(), sizeof(float), features.size(), stdin) == features.size(), "truncated input");
    check(std::all_of(positions.begin(), positions.end(), [](int32_t p) { return p >= 0; }) &&
          std::all_of(features.begin(), features.end(), [](float x) { return std::isfinite(x); }), "invalid features or positions");

    qz_gguf g;
    check(g.open(argv[1]) && g.str("general.architecture") == "dflash", "expected a DFlash2 GGUF");
    const float eps = g.f32("dflash.attention.layer_norm_rms_epsilon");
    const float base = g.f32("dflash.rope.freq_base");
    check(std::isfinite(eps) && eps > 0 && std::isfinite(base) && base > 0, "invalid RMS epsilon or RoPE base");
    constexpr auto Q = GGML_TYPE_Q8_0, F = GGML_TYPE_F32;
    check(g.shape("fc.weight", {input, hidden}, Q) && g.shape("enc.output_norm.weight", {hidden}, F),
          "invalid context projector");
    std::vector<std::string> needed = {"fc.weight", "enc.output_norm.weight"};
    for (int il = 0; il < layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const std::string k = p + "attn_k.weight", v = p + "attn_v.weight", norm = p + "attn_k_norm.weight";
        check(g.shape(k.c_str(), {hidden, kv}, Q) && g.shape(v.c_str(), {hidden, kv}, Q) &&
              g.shape(norm.c_str(), {head}, F), "invalid K/V weights");
        needed.insert(needed.end(), {k, v, norm});
    }

    probe_weights weights;
    weights.skip = [&](const char * name) { return std::find(needed.begin(), needed.end(), name) == needed.end(); };
    check(weights.load(argv[1], g, select_mi50()), "could not load context weights");
    device_buffer<int> pos(n);
    device_buffer<float> x(features.size()), scales(features.size() / 32), encoded((size_t) n * hidden);
    device_buffer<unsigned char> codes(features.size());
    device_buffer<float> result((size_t) n * kv);
    std::array<double, head / 2> frequencies{};
    for (int r = 0; r < head / 2; ++r) frequencies[r] = std::pow((double) base, -2.0 * r / head);
    device_buffer<double> inv_freq(frequencies.size());
    hip_check(hipMemcpy(inv_freq.data, frequencies.data(), sizeof(frequencies), hipMemcpyHostToDevice), "copy RoPE frequencies");
    hip_check(hipMemcpy(pos.data, positions.data(), positions.size() * sizeof(int), hipMemcpyHostToDevice), "copy positions");
    hip_check(hipMemcpy(x.data, features.data(), features.size() * sizeof(float), hipMemcpyHostToDevice), "copy features");
    auto quant = [&](const float * values, int width) {
        q40::df_context_quant<<<n * (width / 256), 256>>>(values, codes.data, scales.data);
        hip_check(hipGetLastError(), "quant");
    };
    auto project = [&](const qz_dev_tensor & w, float * out) {
        const int rows = w.ne1;
        q40::df_context_gemv<<<dim3((rows + 3) / 4, n), 256>>>(codes.data, scales.data,
            static_cast<const char *>(w.vals), static_cast<const __half *>(w.scal), w.ne0, rows, out);
        hip_check(hipGetLastError(), "projection");
    };

    const fs::path output = argv[2];
    fs::create_directories(output);
    quant(x.data, input);
    project(weights.tensor("fc.weight"), encoded.data);
    q40::df_context_norm<<<n, 256>>>(encoded.data, static_cast<const float *>(weights.tensor("enc.output_norm.weight").vals), eps);
    hip_check(hipGetLastError(), "context norm");
    write_tensor(output, "inp_g_embeddings", encoded.data, (size_t) n * hidden);

    quant(encoded.data, hidden);
    for (int il = 0; il < layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        project(weights.tensor(p + "attn_k.weight"), result.data);
        q40::df_context_key<<<dim3(2, n), 64>>>(result.data,
            static_cast<const float *>(weights.tensor(p + "attn_k_norm.weight").vals), pos.data, inv_freq.data, eps, 2, 0);
        hip_check(hipGetLastError(), "K norm and RoPE");
        write_tensor(output, "Kcur_injected-" + std::to_string(il), result.data, (size_t) n * kv);
        project(weights.tensor(p + "attn_v.weight"), result.data);
        write_tensor(output, "Vcur_injected-" + std::to_string(il), result.data, (size_t) n * kv);
    }
    return 0;
} catch (const std::runtime_error & e) {
    fprintf(stderr, "dflash2_hip: %s\n", e.what());
    return 1;
}
