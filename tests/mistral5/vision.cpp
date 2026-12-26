/* The image encoder alone, without the model: one workspace-sized
   allocation per card, filled with 0xff (NaN) before each image. Writes the rows of every
   image to <out>/<n>.f32 and prints the time. vision.py compares them with a numpy forward.
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party \
       tests/mistral5/vision.cpp quartz/loader.cpp quartz/core/link.cpp quartz/vision/qwen3vl.cpp -lrocblas -o build/m5_vision
   build/m5_vision <projector.gguf> <tokens> <out> <image>...
   For four cards add -DQZ_NC=4, run with QZ_TP=4 (and QZ_VIRT=2 on two GPUs).
   Default to the smaller prefill workspace. M5_VISION_MB overrides it in MiB.
*/
#include "arch/mistral5/m5_prelude.h"
namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_vision.h"
}

int main(int argc, char ** argv) {
    using namespace m5;
    if (argc < 5) return 2;
    if (qz_dev_select() || qz_ncard != QZ_NC || !qz_peer_enable()) return 1;
    vit::encoder::room r[QZ_NC];
    const int mb = qz_env_int("M5_VISION_MB", 0);
    const size_t bytes = mb > 0 ? size_t(mb) << 20 : buffers{}.layout(16384, SMALL_CHUNK, false);
    for (int c = 0; c < QZ_NC; ++c) {
        M5_HIP(hipSetDevice(qz_dev_of(c)));
        unsigned char * p = nullptr;
        M5_HIP(hipMalloc((void **)&p, bytes));
        // Different lengths and contents expose overlapping saves and swapped restores.
        r[c] = {p, bytes, size_t(1) << 20, (size_t(3) << 20) + 256*c};
    }
    vit::encoder e;
    auto t = std::chrono::steady_clock::now();
    auto ms = [&] { const auto n = std::chrono::steady_clock::now(); const double d = std::chrono::duration<double, std::milli>(n-t).count(); t = n; return d; };
    if (!e.load(argv[1], atoi(argv[2]), r)) return 1;
    printf("load %.0f ms, %d cards, limit %d\n", ms(), QZ_NC, e.limit());
    for (int i = 4; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        const std::string s((std::istreambuf_iterator<char>(f)), {});
        for (int c = 0; c < QZ_NC; ++c) {
            auto & a = r[c];
            M5_HIP(hipSetDevice(qz_dev_of(c)));
            M5_HIP(hipMemset(a.base, 0xff, a.bytes));
            M5_HIP(hipMemset(a.base+a.keep, 0x5a+c, a.keep_bytes));
            M5_HIP(hipDeviceSynchronize());
        }
        std::vector<float> rows;
        ms();
        const bool ok = e.encode(s.data(), s.size(), r, rows);
        const double d = ms();
        qz_xck_poll(QZ_NC);
        for (int c = 0; c < QZ_NC; ++c) {
            auto & a = r[c];
            std::vector<unsigned char> k(a.keep_bytes);
            M5_HIP(hipSetDevice(qz_dev_of(c)));
            M5_HIP(hipMemcpy(k.data(), a.base+a.keep, k.size(), hipMemcpyDeviceToHost));
            if (std::any_of(k.begin(), k.end(), [c](unsigned char x) { return x != 0x5a+c; })) {
                printf("FAIL kept bytes changed on card %d\n", c);
                return 1;
            }
        }
        printf("%s: %s %zu rows %.0f ms\n", argv[i], ok ? "ok" : "refused", rows.size()/std::max(1, e.width()), d);
        fflush(stdout);
        if (!ok) return 1;
        std::ofstream out(std::string(argv[3]) + "/" + std::to_string(i-4) + ".f32", std::ios::binary);
        if (!out.write(reinterpret_cast<const char *>(rows.data()), rows.size()*4)) return 1;
    }
}
