// Fast standalone TP2 DFlash2 benchmark & exactness verifier for gfx906 (2x MI50).
// Compiles in ~3s and loads only target emb/output + draft weights (~2s).
// Usage: dflash2_bench <target.gguf> <draft.gguf> <context_dir> <anchor> <n_ctx> [iters] [graph]
#include "arch/qwen4/qwen4_dflash2_fast.h"
#include "dflash2_hip_io.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <vector>

static void load_context_rings(const fs::path & dir, int n_ctx, __half * ring_k[2], __half * ring_v[2]) {
    constexpr int hd = q40::DFF_HD, win = q40::DFF_WIN, layers = q40::DFF_L;
    std::vector<float> buf((size_t)n_ctx * 2 * hd);
    std::vector<__half> h0((size_t)n_ctx * hd), h1((size_t)n_ctx * hd);
    for (int il = 0; il < layers; ++il) {
        for (int is_v = 0; is_v < 2; ++is_v) {
            const fs::path f = dir / ((is_v ? "Vcur_injected-" : "Kcur_injected-") + std::to_string(il) + ".f32");
            check(fs::file_size(f) == buf.size() * sizeof(float), "context file size mismatch");
            std::ifstream in(f, std::ios::binary);
            in.read(reinterpret_cast<char *>(buf.data()), buf.size() * sizeof(float));
            check((bool)in, "failed reading context file");
            for (int r = 0; r < n_ctx; ++r) {
                for (int d = 0; d < hd; ++d) {
                    h0[(size_t)r * hd + d] = __float2half_rn(buf[((size_t)r * 2 + 0) * hd + d]);
                    h1[(size_t)r * hd + d] = __float2half_rn(buf[((size_t)r * 2 + 1) * hd + d]);
                }
            }
            const size_t plane = (size_t)win * hd;
            for (int c = 0; c < 2; ++c) {
                hip_check(hipSetDevice(qz_dev_of(c)), "set dev ring");
                __half * dst = (is_v ? ring_v[c] : ring_k[c]) + il * plane;
                hip_check(hipMemcpy(dst, (c == 0 ? h0 : h1).data(),
                                    (size_t)n_ctx * hd * sizeof(__half), hipMemcpyHostToDevice), "copy ring");
            }
        }
    }
}

int main(int argc, char ** argv) try {
    check(argc >= 6, "usage: dflash2_bench target.gguf draft.gguf context_dir anchor n_ctx [iters=30] [graph=0]");
    const char * target_path = argv[1];
    const char * draft_path  = argv[2];
    const fs::path ctx_dir   = argv[3];
    const int anchor = std::atoi(argv[4]);
    const int n_ctx  = std::atoi(argv[5]);
    const int iters  = argc >= 7 ? std::atoi(argv[6]) : 30;
    const int graph  = argc >= 8 ? std::atoi(argv[7]) : 0;
    check(anchor >= 0 && anchor < q40::DFF_VL * 2 && n_ctx > 0 && n_ctx <= q40::DFF_WIN &&
          iters > 0 && (graph == 0 || graph == 1), "invalid anchor, context, iteration count or graph mode");

    check(qz_dev_select_gpus() == 0, "qz_dev_select_gpus failed (need 2x gfx906)");
    if (qz_link == QZ_LINK_P2P) {
        for (int c = 0; c < 2; ++c) {
            hip_check(hipSetDevice(qz_dev_of(c)), "set dev p2p");
            const hipError_t e = hipDeviceEnablePeerAccess(qz_dev_of(1 - c), 0);
            if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled)
                hip_check(e, "enable peer access");
            (void)hipGetLastError();
        }
    }
    fprintf(stderr, "dflash2_bench: TP2 HIP %d & %d, link=%s, n_ctx=%d, anchor=%d, iters=%d, graph=%d\n",
            qz_dev_of(0), qz_dev_of(1), qz_link == QZ_LINK_P2P ? "P2P" : "HOST",
            n_ctx, anchor, iters, graph);

    qz_gguf tg, dg;
    check(tg.open(target_path) && dg.open(draft_path), "cannot open GGUF");

    // Load target token_embd (replicated) and output.weight (row-sharded 124160/card)
    qz_loader tload[2];
    const char * emb_v[2] = {}, * out_v[2] = {};
    const __half * emb_s[2] = {}, * out_s[2] = {};
    double * inv_freq[2] = {};
    __half * ring_k[2] = {}, * ring_v[2] = {};

    const double base = dg.f32("dflash.rope.freq_base");
    std::array<double, q40::DFF_HD / 2> freq{};
    for (int i = 0; i < q40::DFF_HD / 2; ++i) freq[i] = std::pow(base, -2.0 * i / q40::DFF_HD);

    for (int c = 0; c < 2; ++c) {
        hip_check(hipSetDevice(qz_dev_of(c)), "set dev load");
        tload[c].skip = [](const char * name) {
            return strcmp(name, "token_embd.weight") != 0 && strcmp(name, "output.weight") != 0;
        };
        tload[c].slice = [](const char * name, int card, int64_t, qz_slice & s) {
            if (strcmp(name, "output.weight") != 0) return false;
            s.rows.resize(q40::DFF_VL);
            std::iota(s.rows.begin(), s.rows.end(), card * q40::DFF_VL);
            return true;
        };
        check(tload[c].load(target_path, tg, qz_dev_of(c), c), "target emb/out load failed");
        const auto * emb = tload[c].get("token_embd.weight");
        const auto * out = tload[c].get("output.weight");
        emb_v[c] = static_cast<const char *>(emb->vals);
        emb_s[c] = static_cast<const __half *>(emb->scal);
        out_v[c] = static_cast<const char *>(out->vals);
        out_s[c] = static_cast<const __half *>(out->scal);

        const size_t ring_elems = (size_t)q40::DFF_L * q40::DFF_WIN * q40::DFF_HD;
        hip_check(qz_dmalloc(&ring_k[c], ring_elems * sizeof(__half), "bench ring_k"), "ring_k");
        hip_check(qz_dmalloc(&ring_v[c], ring_elems * sizeof(__half), "bench ring_v"), "ring_v");
        hip_check(qz_dmalloc(&inv_freq[c], sizeof(freq), "bench freq"), "freq");
        hip_check(hipMemcpy(inv_freq[c], freq.data(), sizeof(freq), hipMemcpyHostToDevice), "copy freq");
    }

    load_context_rings(ctx_dir, n_ctx, ring_k, ring_v);

    q40::q4_df_fast fast;
    check(fast.load(draft_path, dg, true), "q4_df_fast load failed");
    fast.use_graphs = (graph != 0);

    // Warmup + correctness check
    auto got = fast.propose(anchor, n_ctx, emb_v, emb_s, out_v, out_s, inv_freq, ring_k, ring_v);
    printf("proposals:");
    for (int id : got) printf(" %d", id);
    printf("\n");

    // Second warmup (for graph capture if graph=1)
    auto got2 = fast.propose(anchor, n_ctx, emb_v, emb_s, out_v, out_s, inv_freq, ring_k, ring_v);
    check(got == got2, "repeat proposal mismatch");

    std::vector<double> times_ms;
    times_ms.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        auto r = fast.propose(anchor, n_ctx, emb_v, emb_s, out_v, out_s, inv_freq, ring_k, ring_v);
        const auto t1 = std::chrono::steady_clock::now();
        check(r == got, "benchmark proposal diverged");
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times_ms.begin(), times_ms.end());
    double sum = 0;
    for (double t : times_ms) sum += t;
    printf("timing (n_ctx=%d, graph=%d, iters=%d): min=%.3f ms  p50=%.3f ms  avg=%.3f ms\n",
           n_ctx, graph, iters, times_ms.front(), times_ms[iters / 2], sum / iters);

    for (int c = 0; c < 2; ++c) {
        hip_check(hipSetDevice(qz_dev_of(c)), "cleanup");
        (void)qz_dfree(ring_k[c]); (void)qz_dfree(ring_v[c]); (void)qz_dfree(inv_freq[c]);
        for (const auto & t : tload[c].ts) {
            if (t.vals) (void)qz_dfree(t.vals);
            if (t.scal) (void)qz_dfree(t.scal);
        }
    }
    return 0;
} catch (const std::runtime_error & e) {
    fprintf(stderr, "dflash2_bench error: %s\n", e.what());
    return 1;
}
