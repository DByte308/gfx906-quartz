/* The image encoder of the two cards alone, without the model: one workspace-sized
   allocation per card, filled with 0xff (NaN) before each image. Writes the rows of every
   image to <out>/<n>.f32 and prints the time. vision.py compares them with a numpy forward.
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party \
       tests/mistral5/vision.cpp quartz/loader.cpp quartz/core/link.cpp quartz/vision/qwen3vl.cpp -lrocblas -o build/m5_vision
   build/m5_vision <projector.gguf> <tokens> <out> <image>...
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
    if (qz_dev_select()) return 1;
    vit::encoder::room r[2];
    const size_t bytes = size_t(qz_env_int("M5_VISION_MB", 1050)) << 20;
    for (int c = 0; c < 2; ++c) {
        M5_HIP(hipSetDevice(qz_dev_of(c)));
        M5_HIP(hipDeviceEnablePeerAccess(qz_dev_of(c^1), 0));
        unsigned char * p = nullptr;
        M5_HIP(hipMalloc((void **)&p, bytes));
        r[c] = {p, bytes, size_t(1) << 20, size_t(3) << 20};
    }
    vit::encoder e;
    auto t = std::chrono::steady_clock::now();
    auto ms = [&] { const auto n = std::chrono::steady_clock::now(); const double d = std::chrono::duration<double, std::milli>(n-t).count(); t = n; return d; };
    if (!e.load(argv[1], atoi(argv[2]), r)) return 1;
    printf("load %.0f ms\n", ms());
    for (int i = 4; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        const std::string s((std::istreambuf_iterator<char>(f)), {});
        for (auto & a : r) {
            M5_HIP(hipSetDevice(qz_dev_of(int(&a-r))));
            M5_HIP(hipMemset(a.base, 0xff, a.bytes));
            M5_HIP(hipMemset(a.base+a.keep, 0x5a, a.keep_bytes));
            M5_HIP(hipDeviceSynchronize());
        }
        std::vector<float> rows;
        ms();
        const bool ok = e.encode(s.data(), s.size(), r, rows);
        const double d = ms();
        for (auto & a : r) {
            std::vector<unsigned char> k(a.keep_bytes);
            M5_HIP(hipSetDevice(qz_dev_of(int(&a-r))));
            M5_HIP(hipMemcpy(k.data(), a.base+a.keep, k.size(), hipMemcpyDeviceToHost));
            if (std::any_of(k.begin(), k.end(), [](unsigned char x) { return x != 0x5a; })) { printf("FAIL kept bytes changed\n"); return 1; }
        }
        printf("%s: %s %zu rows %.0f ms\n", argv[i], ok ? "ok" : "refused", rows.size()/std::max(1, e.width()), d);
        fflush(stdout);
        std::ofstream(std::string(argv[3]) + "/" + std::to_string(i-4) + ".f32", std::ios::binary)
            .write(reinterpret_cast<const char *>(rows.data()), rows.size()*4);
    }
}
