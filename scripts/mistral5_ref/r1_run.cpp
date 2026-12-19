// Standalone R1 TP2 probe. From the worktree root:
// hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz \
//   scripts/mistral5_ref/r1_run.cpp quartz/loader.cpp -o build/r1_run
// Set QZ_M5_GDP_MODE=r1 QZ_M5_DSA_MODE=r1 QZ_M5_MOE_MODE=r1 for reference chunk prefill.
// QZ_M5_MSCHK=1 with --greedy uses normal chunk prefill, then checks
// the persistent cycle against R1. Decision 0 comes from the prompt.
// With QZ_M5_TAP=dir, --greedy 33 on qa0 and --greedy 15 on boundary
// produce the files for cpu_tp2 --greedy and r1_replay --decode.
// QZ_M5_GDP_TAP=1 dumps whole GDP blocks for --gdp replay.
// QZ_M5_MOE_TAP=1 dumps both MoE inputs and the checked outputs for --moe.
// QZ_M5_TAP=build/taps build/r1_run model.gguf qa0.i32 [qa0.force | --greedy 21]
#include "arch/mistral5/m5_prelude.h"

namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_prefill.h"
#include "arch/mistral5/m5_cycle.h"
constexpr int REF_CTX = 2060;  // standalone probe limit
}

static std::vector<int32_t> read_ids(const char * path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || bytes > m5::REF_CTX * 4 || bytes % sizeof(int32_t)) throw std::runtime_error(std::string("invalid ID file ") + path);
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
            if (*end || n < 1 || n > m5::REF_CTX) throw std::runtime_error("invalid greedy decision count");
            rows = n;
        }
        const size_t tokens = prompt.size() + rows - 1;
        if (tokens > m5::REF_CTX) throw std::runtime_error("R1 probe context exceeded");
        std::vector<int> ids(rows);
        using clock = std::chrono::steady_clock;
        const auto start = clock::now();
        if (qz_dev_select()) throw std::runtime_error("cannot select R1 devices");
        // This probe checks one target row per step, without NextN.
        engine.load(argv[1], int(tokens), m5::CHUNK, false);
        engine.reset();
        const auto ready = clock::now();
        const bool check = qz_env_on("QZ_M5_MSCHK");
        if (check || m5::prefill_chunk::path() == m5::prefill_chunk::gdp_path::reference ||
            m5::dsa_path() != m5::dsa_mode::fast || m5::moe_path() != m5::moe_mode::fast) {
            const std::atomic<bool> aborted{false};
            qz_stats stats{};
            ids[0] = m5::prefill(engine, prompt.data(), int(prompt.size()), m5::CHUNK, aborted, stats);
        } else {
            for (size_t i = 0; i < prompt.size(); ++i)
                ids[0] = engine.token(prompt[i], int(i), int(i) + 1 - int(prompt.size()));
        }
        for (size_t row = 1; row < rows; ++row) {
            const int input = force.empty() ? ids[row - 1] : force[row - 1];
            const auto before = clock::now();
            const int pos = int(prompt.size() + row - 1);
            ids[row] = check ? m5::decode_token(engine, input, pos, int(row), nullptr) : engine.token(input, pos, int(row));
            if (prompt.size() + row == 2050) {
                const auto now = clock::now();
                const double sec = std::chrono::duration<double>(now - before).count();
                const double total = std::chrono::duration<double>(now - ready).count();
                printf("R1 at 2050: %.6f s (%.2f tokens/s), first 2050 in %.6f s (%.2f tokens/s)\n",
                       sec, 1 / sec, total, 2050 / total);
            }
        }
        engine.sync();
        const double elapsed = std::chrono::duration<double>(clock::now() - ready).count();
        printf("R1 %s: %zu prompt + %zu %s inputs, %zu decisions, %d taps, %d identical stream pairs, %d identical argmax pairs\n",
               engine.prompt.c_str(), prompt.size(), rows - 1, force.empty() ? "greedy" : "forced", rows,
               engine.written, engine.checked_streams, engine.checked_argmax);
        printf("R1 trunk and head: load %.3f s, %zu tokens in %.6f s, %.2f tokens/s%s\n",
               std::chrono::duration<double>(ready - start).count(), tokens, elapsed, tokens / elapsed,
               engine.tap_dir.empty() ? "" : " including taps and stream checks");
        m5::router_ties ties[2][m5::NL];
        for (int c = 0; c < 2; ++c) {
            auto & k = engine.card[c];
            k.on();
            m5::ref_check(hipMemcpy(ties[c], k.ties, sizeof(ties[c]), hipMemcpyDeviceToHost), "router ties");
        }
        if (memcmp(ties[0], ties[1], sizeof(ties[0]))) throw std::runtime_error("router tie counts differ");
        for (int i = 0; i < m5::NL; ++i) {
            const auto & t = ties[0][i];
            if (t.inside || t.cutoff) printf("R1 layer %d router ties: inside=%d cutoff=%d\n", i, t.inside, t.cutoff);
        }
        if (check) {
            for (auto & k : engine.card)
                if (size_t(k.cycle_launches) != rows-1) throw std::runtime_error("incorrect cycle launch count");
            printf("MSCHK PASS: %zu steps, %zu blocks, states and logits exact, %d cycle launches per card\n",
                   rows-1, (rows-1)*m5::NL, engine.card[0].cycle_launches);
        }
        if (argc == 5 && !engine.tap_dir.empty()) {
            std::ofstream f(engine.tap_dir / (engine.prompt+".greedy"), std::ios::binary);
            f.write((const char *)ids.data(), ids.size()*sizeof(int32_t));
            f.close();
            if (!f) throw std::runtime_error("cannot write greedy predictions");
        }
        printf("R1 target IDs");
        for (int id : ids) printf(" %d", id);
        printf("\n");
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "r1_run: %s\n", e.what());
        return 1;
    }
}
