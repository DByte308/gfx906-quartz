/* NextN seed regression, from the worktree root:
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/nextn_seed.cpp quartz/loader.cpp quartz/core/link.cpp -o build/nextn_seed
   With both MI50s idle and selected, run under the GPU lock with QZ_TP=2,
   QZ_DEVICES=0,1 and QZ_LINK=p2p or host: build/nextn_seed model.gguf
   Four cards: build with -DQZ_NC=4, run with QZ_TP=4 (and QZ_VIRT=2 on two GPUs).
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

// The pre-round-9 seed, including the two independent input norms and
// four scalar decode projections. Keep this oracle out of the library.
__global__ void nextn_inputs(q8_matrix embedding, const int * ids, const float * previous, activations * rows) {
    const int t = blockIdx.x;
    const float * h = t ? rows[t-1].xn : previous;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        const int at = ids[t]*D+j;
        rows[t].expert[j] = __half2float(embedding.scales[at/32])*float(embedding.values[at]);
        rows[t].expert[D+j] = h[j];
    }
}

void old_seed(engine_card & k, const hparams & hp, const int * ids, int start, int n,
              bool stage, int mid) {
    k.on();
    const auto & l = k.layers[NL];
    auto * b = k.rows;
    auto * h = k.mtp_hidden;
    ref_check(hipMemcpyAsync(k.plan.slot, ids, n*sizeof(int), hipMemcpyHostToDevice), "NextN prompt IDs");
    nextn_inputs<<<n,256>>>(k.embedding, k.plan.slot, h, b);
    ref_decode_norm<<<n,WAVE>>>(b->expert, b->expert, D, hp.rms_eps, k.nextn.enorm, LD);
    ref_decode_norm<<<n,WAVE>>>(b->expert+D, b->expert+D, D, hp.rms_eps, k.nextn.hnorm, LD);
    auto project = [&](q8_matrix w, float * dst) {
        ref_decode_q8<<<dim3(w.rows,n),WAVE>>>(w, &b->input, dst, LD);
    };
    ref_quantize<<<dim3(2*D/32,n),32>>>(b->expert, &b->input, LD, sizeof(activations));
    project(k.nextn.eh, b->routed);
    ref_decode_norm<<<n,WAVE>>>(b->routed, b->routed, D, hp.rms_eps, l.attn.norm, LD);
    ref_quantize<<<dim3(D/32,n),32>>>(b->routed, &b->input, LD, sizeof(activations));
    project(l.k, b->key);
    project(l.v, b->value);
    project(l.index_k, b->index_key);
    ref_decode_layer_norm<<<n,WAVE>>>(b->index_key, b->read, IDX_DIM, hp.ln_eps, l.k_norm, l.k_bias, LD);
    dsa_store<<<n,HD>>>(l.cache, start, b);

    // At a fused last chunk the live snapshot describes P-1. Core
    // copies it before prompt_rows promotes the separately saved P.
    if (mid >= 0) copy_hidden(h+D, mid ? b[mid-1].xn : h);
    if (stage) copy_hidden(h+2*D, b[n-1].xn);
    if (n > int(stage)) copy_hidden(h, b[n-1-int(stage)].xn);
}

constexpr int ctx = 4096;

// Recreate the same normalized trunk inputs for every run. Include
// all-zero and mixed-sign blocks, and a nonzero incoming prefix.
__global__ void init(activations * rows, float * hidden, int start) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        unsigned u = (start+t)*D+j+1;
        u ^= u >> 16;
        u *= 0x7feb352du;
        u ^= u >> 15;
        const float x = float(int(u%65537)-32768) / 8192.f;
        rows[t].xn[j] = (t+j/32)%23 ? x : 0.f;
        if (!t) hidden[j] = start ? -x : 0.f;
    }
}

void prepare(engine_card & k, int start, int n) {
    k.on();
    const auto & kv = k.layers[NL].cache;
    ref_check(hipMemset(kv.key, 0x5a, ctx/KV_NC*sizeof(*kv.key)), "clear K");
    ref_check(hipMemset(kv.value, 0x5a, ctx/KV_NC*sizeof(*kv.value)), "clear V");
    ref_check(hipMemset(kv.index, 0x5a, ctx*sizeof(*kv.index)), "clear index");
    ref_check(hipMemset(k.rows, 0xff, n*sizeof(*k.rows)), "poison workspace");
    ref_check(hipMemset(k.mtp_hidden, 0x5a, VERIFY_ROWS*D*sizeof(float)), "clear hidden");
    init<<<n,256>>>(k.rows, k.mtp_hidden, start);
}

using bytes = std::vector<unsigned char>;
struct snapshot {
    bytes key, value, index, hidden;

    explicit snapshot(engine_card & k) {
        k.on();
        const auto & kv = k.layers[NL].cache;
        auto get = [](bytes & out, const void * ptr, size_t size) {
            out.resize(size);
            ref_check(hipMemcpy(out.data(), ptr, size, hipMemcpyDeviceToHost), "snapshot");
        };
        // Compare every physical page, including guards on both sides of
        // the logical range, and the live, mid and staged hidden slots.
        get(key, kv.key, ctx/KV_NC*sizeof(*kv.key));
        get(value, kv.value, ctx/KV_NC*sizeof(*kv.value));
        get(index, kv.index, ctx*sizeof(*kv.index));
        get(hidden, k.mtp_hidden, VERIFY_ROWS*D*sizeof(float));
    }

    void check(const snapshot & got, int rank) const {
        auto compare = [rank](const char * name, const bytes & a, const bytes & b) {
            auto at = std::mismatch(a.begin(), a.end(), b.begin()).first;
            if (at != a.end())
                throw std::runtime_error("rank " + std::to_string(rank) + " " + name +
                                         " mismatch at byte " + std::to_string(at-a.begin()));
        };
        compare("K", key, got.key);
        compare("V", value, got.value);
        compare("index", index, got.index);
        compare("hidden", hidden, got.hidden);
    }
};
}

int main(int argc, char ** argv) try {
    if (argc != 2 || qz_dev_select()) return 2;
    ref_engine e;
    e.load(argv[1], ctx, CHUNK, true);
    if (!e.mtp || e.capacity < ctx) throw std::runtime_error("need MTP weights and 4096 rows");
    std::vector<int> pages(page_count(ctx)), ids(CHUNK);
    for (int p = 0; p < int(pages.size()); ++p) pages[p] = int(pages.size())-1-p;
    for (auto & k : e.card) k.bind_pages(pages);
    for (int i = 0; i < CHUNK; ++i) ids[i] = (i*7919+12345)%VOCAB;
    int cases = 0;
    for (int start : {0, 37}) for (int n : {1, 7, 33, 63, 64, 75, 512, 2048}) {
        for (bool stage : {false, true}) for (int mid : std::set<int>{-1, 0, n/2, n-1}) {
            fprintf(stderr, "start=%d n=%d stage=%d mid=%d\n", start, n, stage, mid);
            for (auto & k : e.card) {
                prepare(k, start, n);
                old_seed(k, e.hp, ids.data(), start, n, stage, mid);
            }
            e.sync();
            std::vector<snapshot> expected;
            for (auto & k : e.card) {
                expected.emplace_back(k);
                prepare(k, start, n);
            }
            seed_nextn(e, ids.data(), start, n, stage, mid);
            e.sync();
            for (int c = 0; c < QZ_NC; ++c) expected[c].check(snapshot(e.card[c]), c);
            ++cases;
        }
    }
    printf("PASS: K, V, index and hidden byte-identical in %d cases on %d cards\n", cases, QZ_NC);
    return 0;
} catch (const std::exception & ex) {
    fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
}
