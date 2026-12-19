// Standalone R1 dense attention probe. From the worktree root:
// hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz \
//   scripts/mistral5_ref/r1_run.cpp quartz/loader.cpp -o build/r1_run
// QZ_M5_TAP=build/taps build/r1_run model.gguf qa0.i32 [qa0.force | --greedy 21]
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "arch/mistral5/m5_prelude.h"
#include "core/cards.h"
#include "core/nc.h"
#include "loader.h"

namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_ref.h"
}

static std::vector<int32_t> read_ids(const char * path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || bytes > m5::DENSE_CTX * 4 || bytes % sizeof(int32_t)) throw std::runtime_error(std::string("invalid ID file ") + path);
    std::vector<int32_t> ids(bytes / sizeof(int32_t));
    if (!f.seekg(0).read((char *) ids.data(), bytes)) throw std::runtime_error(std::string("cannot read ") + path);
    for (int32_t id : ids)
        if (id < 0 || id >= m5::VOCAB) throw std::runtime_error(std::string("out-of-range token in ") + path);
    return ids;
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 5 || (argc == 5 && strcmp(argv[3], "--greedy"))) {
        fprintf(stderr, "usage: QZ_M5_TAP=dir r1_run model.gguf prompt.i32 [prompt.force | --greedy N]\n");
        return 2;
    }
    try {
        const auto prompt = read_ids(argv[2]);
        const auto force = argc == 4 ? read_ids(argv[3]) : std::vector<int32_t>{};
        m5::ref_engine engine;
        engine.prompt = std::filesystem::path(argv[2]).stem().string();
        if (const char * dir = qz_env_str("QZ_M5_TAP")) {
            engine.tap_dir = dir;
            std::filesystem::create_directories(engine.tap_dir);
        }
        // Decision 0 follows the prompt. The final forced ID is a prediction,
        // not an input. P0 saved 40 IDs for code but traced only 13 decisions.
        size_t rows = force.empty() ? 1 : force.size();
        if (!force.empty() && engine.prompt == "code") rows = std::min<size_t>(13, rows);
        if (argc == 5) {
            char * end;
            const long n = strtol(argv[4], &end, 10);
            if (*end || n < 1 || n > m5::DENSE_CTX) throw std::runtime_error("invalid greedy decision count");
            rows = n;
        }
        const size_t tokens = prompt.size() + rows - 1;
        if (tokens > m5::DENSE_CTX) throw std::runtime_error("dense attention supports at most 2048 positions");
        std::vector<int> ids(rows);
        using clock = std::chrono::steady_clock;
        const auto start = clock::now();
        engine.load(argv[1]);
        const auto ready = clock::now();
        for (size_t i = 0; i < prompt.size(); ++i)
            ids[0] = engine.token(prompt[i], int(i), int(i) + 1 - int(prompt.size()));
        for (size_t row = 1; row < rows; ++row) {
            const int input = force.empty() ? ids[row - 1] : force[row - 1];
            ids[row] = engine.token(input, int(prompt.size() + row - 1), int(row));
        }
        engine.sync();
        const double elapsed = std::chrono::duration<double>(clock::now() - ready).count();
        printf("R1 %s: %zu prompt + %zu %s inputs, %zu decisions, %d taps, %d identical stream pairs, %d identical argmax pairs\n",
               engine.prompt.c_str(), prompt.size(), rows - 1, force.empty() ? "greedy" : "forced", rows,
               engine.written, engine.checked_streams, engine.checked_argmax);
        printf("R1 trunk and head: load %.3f s, %zu tokens in %.6f s, %.2f tokens/s%s\n",
               std::chrono::duration<double>(ready - start).count(), tokens, elapsed, tokens / elapsed,
               engine.tap_dir.empty() ? "" : " including taps and stream checks");
        printf("R1 target IDs");
        for (int id : ids) printf(" %d", id);
        printf("\n");
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "r1_run: %s\n", e.what());
        return 1;
    }
}
