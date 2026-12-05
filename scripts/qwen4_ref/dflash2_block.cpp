// Single-MI50 oracle for the eight-row draft block. Inputs are chronological
// F32 K/V files from the context probe. The vocabulary and selector gate run
// on GPU, while check.py evaluates the small conditional selector on the host.
#include "arch/qwen4/qwen4_dflash2_block.h"
#include "dflash2_hip_io.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iterator>

namespace {

constexpr int block = 8, hidden = 2048, head = 128, kv = 2 * head, ff = 6144;
constexpr int layers = std::size(q40::DF_TAP_LAYERS), vocab = 248320, mask = 248077;
constexpr int dynamic = hidden / 16 * 2 * 2, rank = 256;

void copy_context(const fs::path & file, int rows, __half * dev) {
    std::vector<float> f((size_t) rows * kv);
    check(fs::file_size(file) == f.size() * sizeof(float), "unexpected context file size");
    std::ifstream in(file, std::ios::binary);
    in.read(reinterpret_cast<char *>(f.data()), f.size() * sizeof(float));
    check(in && std::all_of(f.begin(), f.end(), [](float v) { return std::isfinite(v); }), "invalid context values");
    std::vector<__half> half(f.size());
    std::transform(f.begin(), f.end(), half.begin(), [](float x) { return __float2half_rn(x); });
    hip_check(hipMemcpy(dev, half.data(), half.size() * sizeof(__half), hipMemcpyHostToDevice), "copy context");
}

std::string layer_name(int il, const char * tail) { return "blk." + std::to_string(il) + "." + tail; }

} // namespace

int main(int argc, char ** argv) try {
    check(argc == 7, "usage: dflash2_block target.gguf draft.gguf context_dir output_dir anchor context_rows");
    auto integer = [](const char * arg, long min, long max) {
        char * end = nullptr;
        const long v = std::strtol(arg, &end, 10);
        check(end != arg && *end == '\0' && v >= min && v <= max, "invalid integer argument");
        return (int) v;
    };
    const int anchor = integer(argv[5], 0, vocab - 1), n = integer(argv[6], 1, 2048);
    const fs::path context = argv[3], output = argv[4];
    qz_gguf tg, dg;
    check(tg.open(argv[1]) && tg.str("general.architecture") == "qwen4exp", "expected a Qwen4 target");
    check(dg.open(argv[2]) && dg.str("general.architecture") == "dflash", "expected a DFlash2 draft");
    const float eps = dg.f32("dflash.attention.layer_norm_rms_epsilon");
    const float base = dg.f32("dflash.rope.freq_base");
    check(eps > 0 && std::isfinite(eps) && base > 0 && std::isfinite(base) &&
          dg.u32("tokenizer.ggml.mask_token_id") == mask && dg.flag("dflash.attention.causal"), "unsupported draft metadata");

    constexpr auto Q = GGML_TYPE_Q8_0, F = GGML_TYPE_F32;
    check(tg.shape("token_embd.weight", {hidden, vocab}, Q) && tg.shape("output.weight", {hidden, vocab}, Q),
          "invalid target embedding or head");
    std::vector<std::string> needed = {"output_norm.weight", "selector_hidden.weight"};
    check(dg.shape("output_norm.weight", {hidden}, F) && dg.shape("selector_hidden.weight", {hidden, rank}, Q),
          "invalid final norm or selector projection");
    const struct { const char * tail; std::initializer_list<int64_t> shape; ggml_type type; } tensors[] = {
        {"attn_norm.weight", {hidden}, F}, {"ffn_norm.weight", {hidden}, F},
        {"attn_conv_base", {hidden, 2, 2}, F}, {"ffn_conv_base", {hidden, 2, 2}, F},
        {"attn_conv_proj.weight", {hidden, dynamic}, Q}, {"ffn_conv_proj.weight", {hidden, dynamic}, Q},
        {"attn_q.weight", {hidden, hidden}, Q}, {"attn_q_norm.weight", {head}, F},
        {"attn_k.weight", {hidden, kv}, Q}, {"attn_v.weight", {hidden, kv}, Q}, {"attn_k_norm.weight", {head}, F},
        {"attn_output.weight", {hidden, hidden}, Q},
        {"ffn_gate.weight", {hidden, ff}, Q}, {"ffn_up.weight", {hidden, ff}, Q}, {"ffn_down.weight", {ff, hidden}, Q},
    };
    for (int il = 0; il < layers; ++il)
        for (const auto & t : tensors) {
            std::string name = layer_name(il, t.tail);
            check(dg.shape(name.c_str(), t.shape, t.type), "invalid draft block tensor");
            needed.push_back(std::move(name));
        }

    const int device = select_mi50();
    probe_weights target, draft;
    target.skip = [](const char * name) { return strcmp(name, "token_embd.weight") && strcmp(name, "output.weight"); };
    draft.skip = [&](const char * name) { return std::find(needed.begin(), needed.end(), name) == needed.end(); };
    check(target.load(argv[1], tg, device) && draft.load(argv[2], dg, device), "could not load block weights");
    fs::create_directories(output);

    device_buffer<__half> ck((size_t) n * kv), cv((size_t) n * kv);
    device_buffer<float> x(block * hidden), norm(block * hidden), input(block * hidden), residual(block * hidden);
    device_buffer<float> coeff(block * dynamic), q(block * hidden), k(block * kv), v(block * kv), attn(block * hidden);
    device_buffer<float> gate(block * ff), up(block * ff), logits((size_t) (block - 1) * vocab), selector((block - 1) * rank);
    device_buffer<unsigned char> codes(block * ff);
    device_buffer<float> scales(block * ff / 32);
    std::array<double, head / 2> freq{};
    for (int i = 0; i < head / 2; ++i) freq[i] = std::pow((double) base, -2.0 * i / head);
    device_buffer<double> inv_freq(freq.size());
    hip_check(hipMemcpy(inv_freq.data, freq.data(), sizeof(freq), hipMemcpyHostToDevice), "copy RoPE frequencies");

    const auto & emb = target.tensor("token_embd.weight");
    const q40::df_block_buffers buffers{x.data, norm.data, input.data, residual.data, coeff.data,
        q.data, k.data, v.data, attn.data, gate.data, up.data, codes.data, scales.data};
    q40::df_launch_block(buffers, static_cast<const char *>(emb.vals), static_cast<const __half *>(emb.scal),
        anchor, mask, n, n, inv_freq.data, static_cast<const float *>(draft.tensor("output_norm.weight").vals), eps,
        [&](int il, const char * name) -> const qz_dev_tensor & { return draft.tensor(layer_name(il, name)); },
        [&](int il) {
            copy_context(context / ("Kcur_injected-" + std::to_string(il) + ".f32"), n, ck.data);
            copy_context(context / ("Vcur_injected-" + std::to_string(il) + ".f32"), n, cv.data);
            return std::pair{ck.data, cv.data};
        },
        [&](const char * name, int il, const float * values, int width) {
            hip_check(hipGetLastError(), name);
            const std::string file = il < 0 ? name : std::string(name) + "-" + std::to_string(il);
            write_tensor(output, file, values, (size_t) block * width);
        });
    auto project = [&](const qz_dev_tensor & w, float * dst) {
        const int out = w.ne1;
        q40::df_context_gemv<<<dim3((out + 3) / 4, block - 1), 256>>>(codes.data, scales.data,
            static_cast<const char *>(w.vals), static_cast<const __half *>(w.scal), w.ne0, out, dst);
    };
    project(target.tensor("output.weight"), logits.data);
    project(draft.tensor("selector_hidden.weight"), selector.data);
    hip_check(hipGetLastError(), "vocabulary and selector projection");
    write_tensor(output, "result_output", logits.data, (size_t) (block - 1) * vocab);
    write_tensor(output, "selector_gate", selector.data, (block - 1) * rank);
    return 0;
} catch (const std::runtime_error & e) {
    fprintf(stderr, "dflash2_block: %s\n", e.what());
    return 1;
}
