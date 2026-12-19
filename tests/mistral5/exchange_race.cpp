/* Standalone MI50 TP2 lifetime test. From the worktree root:
   hipcc -O2 -std=c++17 --offload-arch=gfx906 -Iquartz tests/mistral5/exchange_race.cpp -o build/exchange_race
   QZ_TP=2 QZ_DEVICES=0,1 QZ_LINK=p2p build/exchange_race model.gguf push|old|new|copy-wait|read-no-wait
   Use push for 04f. Historical 03d controls require peer reads.
   Set ROCR_VISIBLE_DEVICES to the two MI50s. Exit 0 means agreement,
   1 the exact next-generation overwrite, 2 an error or other signature.
*/
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include "arch/mistral5/m5_prelude.h"
#include "core/cards.h"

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
#define HIP(call) do { hipError_t e = (call); if (e != hipSuccess) \
    throw std::runtime_error(std::string(#call) + ": " + hipGetErrorString(e)); } while (0)

// Same allocation prefix and exchange offsets as R1 before 92de275.
// Only the expert reduction and HC writes need additional inputs.
struct buffers {
    float state[NL][HEADS * STATE * V];
    float history[NL][(CONV - 1) * CHANNELS];
    float streams[HC * D], read[D], xn[D], part[D], peer[D], update[D];
    float down[USED * LATENT], scaled[USED];
    float attn_mix[HC*HC], attn_write[HC], ffn_mix[HC*HC], ffn_write[HC];
};

// Widen only the scheduling window before rank 1 reads rank 0's part.
// All copies and kernels remain on the original default streams.
__global__ void delay_reader() {
    const auto start = clock64();
    while (clock64() - start < 24000000) __builtin_amdgcn_s_sleep(1);
}

// Generation tags make it possible to identify the racing write exactly.
// Mixer partials 1 and 2 should sum to 3. ref_expert_sum will replace
// their first 768 entries with 11 and 12 respectively.
__global__ void prepare(buffers * b, int rank) {
    for (int i = threadIdx.x; i < HC*D; i += WAVE) b->streams[i] = 1;
    for (int i = threadIdx.x; i < D; i += WAVE) {
        b->part[i] = 1 + rank;
        b->peer[i] = -1;
    }
    for (int i = threadIdx.x; i < LATENT; i += WAVE) b->down[i] = 11 + rank;
    if (threadIdx.x == 0) b->scaled[0] = 1;
}

// Stand in for the two FFN projections with a function of the reduced
// latent. This keeps the final sum test independent of the HC streams.
__global__ void ffn_partial(buffers * b, int rank) {
    for (int i = threadIdx.x; i < D; i += WAVE) b->part[i] = b->update[i % LATENT] + rank;
}

// 04f pushes to the reader. Delay consumption of the first message
// until after its sender can reuse the local partial for generation 2.
// Validate every column on device without serializing the three sends.
__global__ void tag_rows(activations * rows, exchange_row * x, int rank) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        x[t].part[j] = 1+rank;
        for (int s = 0; s < HC; ++s) rows[t].streams[s*D+j] = 1;
    }
}

__global__ void reuse_partial(exchange_row * x, int rank, int phase, int * errors) {
    auto & row = x[blockIdx.x];
    const int n = phase == 1 ? LATENT : D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        if (j < n && row.update[j] != (phase == 0 ? 3.f : phase == 1 ? 23.f : 47.f))
            atomicAdd(errors+phase, 1);
        if (phase == 0 && j < LATENT) row.part[j] = 11+rank;
        if (phase == 1) row.part[j] = row.update[j%LATENT]+rank;
    }
}

__global__ void verify_hc(const activations * rows, const float * want, int * errors) {
    for (int j = threadIdx.x; j < HC*D; j += blockDim.x)
        if (__float_as_uint(rows[blockIdx.x].streams[j]) != __float_as_uint(want[j]))
            atomicAdd(errors+3, 1);
}

__global__ void expected_sum(buffers * b, float sum) {
    for (int j = threadIdx.x; j < D; j += WAVE) b->update[j] = sum;
}

struct exchange {
    bool copy, wait;
    buffers * b[2]{};
    int dev[2] = {qz_dev_of(0), qz_dev_of(1)};

    void on(int c) { HIP(hipSetDevice(dev[c])); }
    void sync() {
        for (int c : {0, 1}) {
            on(c);
            HIP(hipGetLastError());
            HIP(hipDeviceSynchronize());
        }
    }
    void init() {
        for (int c : {0, 1}) {
            on(c);
            HIP(hipMalloc(&b[c], sizeof(buffers)));
            HIP(hipMemset(b[c], 0, sizeof(buffers)));
        }
        sync();
    }
    ~exchange() {
        for (int c : {0, 1}) if (b[c] && hipSetDevice(dev[c]) == hipSuccess) (void) hipFree(b[c]);
    }

    // old = copy, no wait. new = direct read, wait. Cross the two
    // choices as controls to isolate the completion edge.
    void reduce(int n, bool delay) {
        sync();
        if (copy) {
            for (int c : {0, 1}) {
                on(c);
                if (delay && c == 1) delay_reader<<<1, 1>>>();
                HIP(hipMemcpyPeer(b[c]->peer, dev[c], b[1-c]->part, dev[1-c], n*sizeof(float)));
            }
        }
        for (int c : {0, 1}) {
            on(c);
            if (delay && !copy && c == 1) delay_reader<<<1, 1>>>();
            const float * a = copy && c == 1 ? b[c]->peer : b[0]->part;
            const float * z = copy && c == 0 ? b[c]->peer : b[1]->part;
            ref_sum<<<1, WAVE>>>(a, z, b[c]->update, n);
        }
        if (wait) sync();
    }

    // Only read the four small tensors governing the two HC writes.
    void weights(const qz_gguf & g, std::ifstream & f, int layer) {
        auto load = [&](const char * suffix, auto field) {
            const auto name = "blk." + std::to_string(layer) + "." + suffix + ".weight";
            const auto id = g.tensor(name.c_str());
            constexpr size_t bytes = sizeof(b[0]->*field);
            float values[bytes/sizeof(float)];
            if (id < 0 || gguf_get_tensor_type(g.ctx, id) != GGML_TYPE_F32 ||
                gguf_get_tensor_ne(g.ctx, id)[0] != HC ||
                gguf_get_tensor_ne(g.ctx, id)[1] != bytes / (HC*sizeof(float)) ||
                !f.seekg(gguf_get_tensor_abs_offset(g.ctx, id)).read((char *) values, bytes))
                throw std::runtime_error("invalid " + name);
            for (int c : {0, 1}) {
                on(c);
                HIP(hipMemcpy(b[c]->*field, values, bytes, hipMemcpyHostToDevice));
            }
        };
        load("hc_attn_mix", &buffers::attn_mix);
        load("hc_attn_write", &buffers::attn_write);
        load("hc_ffn_mix", &buffers::ffn_mix);
        load("hc_ffn_write", &buffers::ffn_write);
    }

    // Both small slots, a small/large transition, and a full chunk.
    // Use the actual layer weights and the production send and finish.
    void push_trial(int layer, int m, int delayed) {
        engine pair;
        pair.capacity = m;
        for (int c : {0,1}) {
            on(c);
            auto & k = pair.card[c];
            k.dev = dev[c];
            HIP(qz_dmalloc(&k.rows, m*sizeof(activations), "test-rows"));
            HIP(qz_dmalloc(&k.exchange, m*sizeof(exchange_row), "test-exchange"));
            HIP(qz_dmalloc(&k.gemm_checks, 4*sizeof(int), "test-errors"));
            HIP(hipMemset(k.gemm_checks, 0, 4*sizeof(int)));
            auto * p = b[c];
            prepare<<<1,WAVE>>>(p,c);
            // All rows have the same expected streams. Compute one
            // independent R1 row with known mixer and FFN sums.
            tag_rows<<<m,256>>>(k.rows,k.exchange,c);
        }
        pair.link.init(pair.card, m);
        pair.sync();
        for (int phase : {0,1,2}) {
            const int width = phase == 1 ? LATENT : D;
            incoming in[2];
            pair.link.send(m, width, in);
            for (int c : {0,1}) {
                on(c);
                auto & k = pair.card[c];
                auto * p = b[c];
                if (!phase && c == delayed) delay_reader<<<1,1>>>();
                if (phase == 1) pair_add<<<m,256>>>(k.exchange, in[c], width, c);
                else {
                    ref_hc hc{nullptr, nullptr, phase ? p->ffn_mix : p->attn_mix,
                              phase ? p->ffn_write : p->attn_write};
                    finish_sum<D><<<m,WAVE>>>(k.rows, k.exchange, in[c], c, hc, hc.write, p->peer, 1e-5f, true);
                    // Constant sums are generated without a host round trip.
                    expected_sum<<<1,WAVE>>>(p, phase ? 47.f : 3.f);
                    ref_write<<<1,WAVE>>>(p->streams, hc.mix, hc.write, p->update);
                }
                reuse_partial<<<m,256>>>(k.exchange, c, phase, k.gemm_checks);
                if (phase == 2) verify_hc<<<m,256>>>(k.rows, p->streams, k.gemm_checks);
            }
        }
        pair.sync();
        for (int c : {0,1}) {
            on(c);
            pair.link.check(c);
            int err[4];
            HIP(hipMemcpy(err, pair.card[c].gemm_checks, sizeof(err), hipMemcpyDeviceToHost));
            std::printf("block %d rows %d delayed %d rank %d differences mixer=%d latent=%d FFN=%d HC=%d\n",
                        layer,m,delayed,c,err[0],err[1],err[2],err[3]);
            if (err[0] || err[1] || err[2] || err[3]) throw std::runtime_error("prefill overwrite");
        }
    }

    bool trial(int layer) {
        for (int c : {0, 1}) {
            on(c);
            prepare<<<1, WAVE>>>(b[c], c);
        }
        reduce(D, true);
        for (int c : {0, 1}) {
            on(c);
            auto * p = b[c];
            ref_write<<<1, WAVE>>>(p->streams, p->attn_mix, p->attn_write, p->update);
        }
        for (int c : {0, 1}) {
            on(c);
            ref_expert_sum<<<1, WAVE>>>(b[c]->down, b[c]->scaled, b[c]->part);
        }
        // First observation point is AFTER reuse, at the next reduce's
        // entry barrier. No diagnostic copy orders the racing accesses.
        sync();
        float mixer[2][D], peer[D];
        for (int c : {0, 1}) {
            on(c);
            HIP(hipMemcpy(mixer[c], b[c]->update, sizeof(mixer[c]), hipMemcpyDeviceToHost));
            if (copy && c == 1) HIP(hipMemcpy(peer, b[c]->peer, sizeof(peer), hipMemcpyDeviceToHost));
        }
        const bool hit = mixer[1][0] == 13;
        for (int i = 0; i < D; ++i) {
            const float src = hit && i < LATENT ? 11 : 1;
            if (mixer[0][i] != 3 || mixer[1][i] != src + 2 || (copy && peer[i] != src))
                throw std::runtime_error("unexpected mixer or peer data at " + std::to_string(i));
        }

        reduce(LATENT, false);
        for (int c : {0, 1}) {
            on(c);
            ffn_partial<<<1, WAVE>>>(b[c], c);
        }
        reduce(D, false);
        float streams[2][HC*D];
        for (int c : {0, 1}) {
            on(c);
            auto * p = b[c];
            ref_write<<<1, WAVE>>>(p->streams, p->ffn_mix, p->ffn_write, p->update);
            float final_sum[D];
            HIP(hipMemcpy(final_sum, p->update, sizeof(final_sum), hipMemcpyDeviceToHost));
            if (std::count(final_sum, final_sum + D, 47.f) != D)
                throw std::runtime_error("unexpected final FFN sum");
            HIP(hipMemcpy(streams[c], p->streams, sizeof(streams[c]), hipMemcpyDeviceToHost));
        }
        int diff[HC] = {};
        for (int i = 0; i < HC*D; ++i) diff[i/D] += streams[0][i] != streams[1][i];
        std::printf("block %d  mixer[0] %.0f/%.0f  FFN 47/47  stream differences %d+%d+%d\n",
                    layer, mixer[0][0], mixer[1][0], diff[0], diff[1], diff[2]);
        for (int s = 0; s < HC; ++s)
            if (diff[s] != (hit && (layer == 7 || s != 2) ? LATENT : 0))
                throw std::runtime_error("unexpected HC signature");
        return hit;
    }
};
} // namespace

int main(int argc, char ** argv) {
    const std::string mode = argc == 3 ? argv[2] : "";
    if (mode != "push" && mode != "old" && mode != "new" && mode != "copy-wait" && mode != "read-no-wait") {
        std::fprintf(stderr, "usage: exchange_race model.gguf push|old|new|copy-wait|read-no-wait\n");
        return 2;
    }
    try {
        const auto start = std::chrono::steady_clock::now();
        qz_gguf g;
        std::ifstream file(argv[1], std::ios::binary);
        if (!file || !g.open(argv[1])) throw std::runtime_error("cannot open GGUF");
        if (qz_dev_select() || qz_ncard != 2 || qz_nphys != 2 || qz_link != QZ_LINK_P2P || !qz_peer_enable())
            throw std::runtime_error("requires two GPUs with P2P enabled");
        exchange test{mode == "old" || mode == "copy-wait", mode == "new" || mode == "copy-wait"};
        test.init();
        int hits = 0, trials = 0;
        for (int layer : {7, 22}) {
            test.weights(g, file, layer);
            if (mode == "push") {
                for (int m : {4,7,CHUNK}) for (int delayed : {0,1}) {
                    test.push_trial(layer, m, delayed);
                    ++trials;
                }
                continue;
            }
            for (int i = 0; i < 3; ++i) {
                hits += test.trial(layer);
                ++trials;
            }
        }
        std::printf("%s %s: %d/%d overwrites in %.3f s\n", mode.c_str(), hits ? "FAIL" : "PASS", hits, trials,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return hits == 0 ? 0 : hits == trials ? 1 : 2;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "exchange_race: %s\n", e.what());
        return 2;
    }
}
