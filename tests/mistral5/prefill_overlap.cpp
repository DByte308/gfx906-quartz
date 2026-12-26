/* Compare the two prefill schedules on the same loaded model. From the worktree root:
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/prefill_overlap.cpp quartz/loader.cpp quartz/core/link.cpp -o build/prefill_overlap
   QZ_TP=2 QZ_LINK=p2p build/prefill_overlap model.gguf
   Also run TP2 with QZ_LINK=host.
   For TP4 add -DQZ_NC=4 when building and use QZ_TP=4 (and QZ_VIRT=2 on two GPUs).
*/
#include "arch/mistral5/m5_prelude.h"

namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_prefill.h"
}

namespace {
using namespace m5;
constexpr int ctx = 2*CHUNK;

// Compare all physical pages, including the unwritten guards and the NextN layer.
// Poison the KV planes before each pass so a skipped write cannot reuse a good row.
template<class F>
void cache(engine_card & k, F f) {
    const size_t rows = page_count(ctx)*PAGE;
    f("K", k.keys, rows*(MQA_LAYERS+1)/KV_NC*sizeof(*k.keys));
    f("V", k.values, rows*(MQA_LAYERS+1)/KV_NC*sizeof(*k.values));
    f("index", k.index_keys, rows*MQA_LAYERS*sizeof(*k.index_keys));
    f("draft index", k.draft_index, rows*sizeof(*k.draft_index));
}

using bytes = std::vector<unsigned char>;
using snapshot = std::map<std::string, bytes>;
void compare(engine_card & k, snapshot & expected, bool save) {
    k.on();
    auto check = [&](const char * name, const void * src, size_t size) {
        bytes data(size);
        ref_check(hipMemcpy(data.data(), src, size, hipMemcpyDeviceToHost), name);
        if (save) expected.emplace(name, std::move(data));
        else if (data != expected.at(name)) {
            auto bad = std::mismatch(data.begin(), data.end(), expected.at(name).begin());
            throw std::runtime_error(std::string(name) + " differs on rank " + std::to_string(k.rank)
                                     + " at byte " + std::to_string(bad.first-data.begin()));
        }
    };
    check("logits", k.logits, LOCAL_VOCAB*sizeof(float));
    check("hidden", k.mtp_hidden, D*sizeof(float));
    check("state", k.state, GDP_LAYERS*sizeof(*k.state));
    check("history", k.history, GDP_LAYERS*sizeof(*k.history));
    cache(k, check);
}
}

int main(int argc, char ** argv) try {
    if (argc != 2 || qz_dev_select()) return 2;
    ref_engine e;
    e.load(argv[1], ctx, CHUNK, true);
    if (!e.mtp || e.capacity != ctx)
        throw std::runtime_error("need MTP weights and 8192 rows");
    std::vector<int> pages(page_count(ctx)), ids(ctx);
    for (int p = 0; p < int(pages.size()); ++p) pages[p] = int(pages.size())-1-p;
    for (auto & k : e.card) k.bind_pages(pages);
    for (int i = 0; i < ctx; ++i) ids[i] = (i*7919+12345)%VOCAB;
    const std::atomic<bool> aborted{false};
    for (int n : {2047, 2048, 3001, CHUNK, CHUNK+2151}) {
        snapshot expected[QZ_NC];
        for (bool save : {true, false}) {
            setenv("QZ_M5_PREFILL_OVERLAP", save ? "0" : "1", 1);
            for (auto & k : e.card) {
                k.on();
                cache(k, [](const char * name, void * ptr, size_t size) {
                    ref_check(hipMemset(ptr, 0x5a, size), name);
                });
            }
            prefill_chunk probe(e, aborted, 0, std::min(n, CHUNK), n <= CHUNK, false);
            if (probe.overlap != (!save && n >= SMALL_CHUNK))
                throw std::runtime_error("unexpected schedule, check profiling and diagnostic flags");
            qz_stats st{};
            prefill(e, ids.data(), n, aborted, st);
            e.sync();
            for (int c = 0; c < QZ_NC; ++c) compare(e.card[c], expected[c], save);
        }
        printf("PASS: %d rows, logits, hidden, GDP state/history and KV byte-identical on %d cards\n", n, QZ_NC);
    }
    return 0;
} catch (const std::exception & ex) {
    fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
}
