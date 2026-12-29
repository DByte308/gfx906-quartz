// Mistral5 TP engine storage, shared by qz_ctx and the standalone R1 probe.
// Included inside namespace m5 after m5_hparams.h and m5_ref_kernels.h.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unistd.h>
#include "kernels/dev.h"

// Prefill rows per step: CHUNK at most, SMALL_CHUNK when the context needs the memory.
constexpr int CHUNK = 4096, SMALL_CHUNK = 2048, MQA_LAYERS = 8, GDP_LAYERS = NL - MQA_LAYERS;
constexpr int NS = HEADS * STATE * V, NH = (CONV - 1) * CHANNELS;

// GDP scan storage is local to each card. Keep the prepared rows of an
// unfinished WY group per layer. Its state is committed only on completion
// or at the end of prefill, immediately before sequential decoding.
struct gdp_input {
    float x[R + 1][STATE], v[R][V], beta[R], decay;
};
template<int B> struct alignas(16) wy_tile {
    float wq[STATE][4*B], kt[R*B][STATE], u[V][R*B], qk[R*B][B], prefix[B];
};
constexpr int WY = order::wy_tokens;
struct gdp_tail { gdp_input rows[WY-1][HEADS]; };

inline void ref_check(hipError_t error, const char * call) {
    if (error != hipSuccess) throw std::runtime_error(std::string(call) + ": " + hipGetErrorString(error));
}
#define M5_HIP(call) ref_check((call), #call)

struct ref_hc {
    const float * read, * norm, * mix, * write;
};

struct nextn_weights {
    q8_matrix eh;
    const float * enorm, * hnorm, * head_norm;
};

struct ref_layer {
    ref_hc attn, ffn;
    q8_matrix q, k, v, gate, alpha, beta, out, up, down;
    const float * conv, * dt, * a, * norm;
    float * state, * history;
    gdp_tail * pending;
    ref_kv cache;
    q8_matrix index_k, index_q;
    const float * k_norm, * k_bias, * q_norm, * q_bias, * index_proj;
    const float * shortcut, * pre_exp_norm, * bias, * routed_norm;
    const uint16_t * router;
    q8_matrix latent_down, latent_up;
    mx_matrix exp_up, exp_down;
};

// Keep the 05b resident kernel's offsets and inline expert packs. The
// whole row and its optional block traces overlay idle prefill storage.
struct cycle_activations {
    float streams[HC * D], read[D], xn[D];
    union { float qkv[CHANNELS]; int index_ids[INDEX_K]; };
    // GDP and attention are mutually exclusive in a decode layer.
    union { float mixed[CHANNELS]; uint4 query_f16[MQ * HD / 8]; };
    float gate[VO], alpha[HEADS], beta[R * HEADS];
    float output[VO], ff[LOCAL_FF];
    q8_input input;
    float query[MQ * HD], key[HD], value[HD], heads[LOCAL_Q * HD];
    float index_key[IDX_DIM], index_query[IDX_HEADS * IDX_DIM], index_weight[IDX_HEADS];
    float routed[D], prob[NE], norm_weight[USED], scaled_weight[USED];
    int32_t ids[USED];
    alignas(16) float latent[LATENT], latent_part[D], exp_up[USED * LOCAL_EXP], exp_down[USED * LATENT];
    q8_input exp_input[USED];
};

// Streams, normalized inputs and the shortcut survive the mixer. Each
// prefill or R1 stage consumes its panel before the next producer runs
// on that stream. Keep diagnostic copies with their sources. The up
// result dies at act4/pack.
struct alignas(16) activations {
    float streams[HC * D], xn[D], routed[D];
    q8_input input;
    alignas(16) float latent[LATENT], latent_part[D];
    float norm_weight[USED], scaled_weight[USED];
    int32_t ids[USED];
    union alignas(16) {
        struct {
            float qkv[CHANNELS], mixed[CHANNELS], gate[VO], alpha[HEADS], beta[R * HEADS];
            float output[VO], saved_gdp[VO];
        };
        struct {
            // HC reads finish before projection. Only MQA still needs
            // this vector during the mixer, for the indexer norms.
            float read[D], query[MQ * HD], key[HD], value[HD], heads[LOCAL_Q * HD];
            float index_key[IDX_DIM], index_query[IDX_HEADS * IDX_DIM], index_weight[IDX_HEADS];
            float two_pass[LOCAL_Q * HD], online[LOCAL_Q * HD];
        };
        float prob[NE]; // route consumes before the expert projections
        float expert[USED * LOCAL_EXP];
        float ff[LOCAL_FF];
    };
};
static_assert(LOCAL_EXP >= LATENT && LOCAL_Q * HD * sizeof(float) >= (2 * HD + IDX_DIM) * sizeof(__half));

struct exchange_row {
    // Hop h of a large prefill/R1 sum lands in update+(h-1)*D. The total replaces the first.
    float part[D], update[QZ_NC/2*D];
};
struct head_result { ref_choice local, merged; };

// A live index tile uses [queries][prefix through its last query].
constexpr int DSA_ROWS = 128, DSA_FLOATS = DSA_ROWS * 32768;
struct moe_job { int expert, first, count; };
struct moe_plan {
    int (*offsets)[NE], * slot, * count;
    moe_job * jobs;
};
struct moe_snapshot {
    float streams[HC*D], projection[LATENT], partial[LATENT], reduced[LATENT], latent[LATENT], update[D];
    int ids[USED];
    float norm[USED], scaled[USED];
};

// Reuse the grid barrier across tokens. A new request clears the
// generation before prefill. Only the result is copied back per step.
struct cycle_result {
    int error[5];
    ref_choice winner;
    int barriers;
    unsigned ticket;
};
struct cycle_control {
    qz_barrier_state barrier;
    cycle_result result;
};

#include "m5_workspace.h"
#include "m5_preflight.h"

constexpr const char * EMBEDDING = "token_embd.weight";

static void hooks(qz_loader & L, const hparams & h, int card, bool mtp) {
    auto skip_mtp = [mtp](const char * name) { return !mtp && !strncmp(name, "blk.40.", 7); };
    L.slice = [&h, skip_mtp](const char * name, int c, int64_t, qz_slice & s) {
        return !skip_mtp(name) && tp_spec(h, name, c, s);
    };
    L.host = [](const char * name) { return !strcmp(name, EMBEDDING); };
    L.bf16 = [](const char * name) { return strstr(name, "ffn_gate_inp.weight") != nullptr; };
    L.skip = [card, skip_mtp](const char * name) {
        return skip_mtp(name) || (card && !strcmp(name, EMBEDDING));
    };
}

struct weights {
    qz_loader cards[QZ_NC];
    bool loaded = false;

    bool load(const char * path, const qz_gguf & g) {
        std::vector<qz_load_target> targets;
        for (int c = 0; c < QZ_NC; ++c) targets.push_back({&cards[c], qz_dev_of(c), c});
        qz_mem_baseline(QZ_NC);
        qz_mem_scope scope("weights");
        if (!qz_load_weights(path, g, targets)) return false;  // loader rolls back on failure
        loaded = true;
        for (int c = 1; c < QZ_NC; ++c) {
            if (!qz_host_share(cards[c], cards[0], EMBEDDING)) {
                fprintf(stderr, "mistral5: cannot share the pinned embedding with card %d\n", c);
                return false;
            }
        }
        const auto & e = *cards[0].get(EMBEDDING);
        const int64_t vals = e.vstride * e.ne1;
        qz_mem_host_add(e.vals, qz_host_cpu(e.vals), vals, "embd");
        qz_mem_host_add(e.scal, qz_host_cpu(e.scal), e.bytes() - vals, "embd");
        return true;
    }

    ~weights() {
        if (!loaded) return;
        for (int c = QZ_NC - 1; c >= 0; --c) {
            if (hipSetDevice(qz_dev_of(c)) != hipSuccess) continue;
            for (const auto & t : cards[c].ts) {
                if (t.shared) continue;
                for (void * p : {t.vals, t.scal}) {
                    if (!p) continue;
                    if (t.host) {
                        qz_mem_host_del(p);
                        (void) qz_host_free(p);
                    } else (void) qz_dfree(p);
                }
            }
        }
    }
};

struct engine_card : buffers {
    int dev = -1, rank = -1;
    hipStream_t resident = nullptr; // alternate CUs for co-resident virtual cards
    int cycle_blocks = 0;
    activations * b = nullptr;  // selected chunk row
    exchange_row * x = nullptr;
    q8_matrix embedding{}, head{};
    nextn_weights nextn{};
    int draft_blocks = 0, verify_blocks = 0, seed_blocks = 0;
    const float * head_read = nullptr, * head_norm = nullptr;
    ref_layer layers[NLA]{};
    std::vector<int> table; // host mirror for R1 taps and MSCHK

    void bind_pages(const std::vector<int> & map) {
        on();
        table = map;
        M5_HIP(hipMemcpy(pages, table.data(), table.size()*sizeof(int), hipMemcpyHostToDevice));
    }

    // Diagnostics gather a logical prefix in order, coalescing adjacent
    // physical pages. Never assume a parked prefix is contiguous.
    template<class F> void runs(int n, F visit) const {
        for (int a = 0; a < n;) {
            const int p = table.at(a/PAGE);
            if (p < 0) throw std::logic_error("unmapped MQA row");
            int b = a+PAGE;
            while (b < n && table[b/PAGE] == p+(b-a)/PAGE) b += PAGE;
            visit(a, p*PAGE, std::min(b,n)-a);
            a = b;
        }
    }

    // The same prefix for K and V: (k-th owned row, physical row, rows).
    // Every run starts on a page, so it holds owned(length) local rows.
    template<class F> void kv_runs(int n, F visit) const {
        const ref_kv own{nullptr, nullptr, nullptr, nullptr, rank};
        runs(n, [&](int t, int p, int len) {
            if (own.owned(len)) visit(t/KV_NC, p/KV_NC, own.owned(len));
        });
    }

    void on() const { M5_HIP(hipSetDevice(dev)); }

    void bind(const hparams & hp, const qz_loader & loader, int ctx, int chunk, bool mtp) {
        on();
        visit(ctx, mtp, [&](auto & ptr, size_t count, const char * role, bool pooled) {
            const size_t bytes = count * sizeof(*ptr);
            qz_mem_scope scope(strstr(role, "-f16") ? "kv" : "state");
            if (pooled) {
                // The draft index fits in the last guarded weight chunk
                // even above the usual direct-allocation cutoff.
                M5_HIP(qz_arena_alloc((void **)&ptr, bytes, dev));
                qz_mem_add(ptr, bytes, role);
            } else M5_HIP(qz_dmalloc(&ptr, bytes, role));
        });
        allocate_workspace(ctx, chunk, mtp);
        // Standalone R1 and pool-off sessions start with an identity map.
        std::vector<int> identity(page_count(ctx));
        for (int i = 0; i < (int)identity.size(); ++i) identity[i] = i;
        bind_pages(identity);
        std::string prefix;
        auto tensor = [&](const char * suffix, ggml_type type) -> const qz_dev_tensor & {
            const std::string name = prefix + suffix;
            const auto * t = loader.get(name.c_str());
            if (!t || !t->vals || t->type != type || (type != GGML_TYPE_F32 && !t->scal))
                throw std::runtime_error("missing or invalid weight " + name);
            return *t;
        };
        auto f = [&](const char * name) { return (const float *) tensor(name, GGML_TYPE_F32).vals; };
        auto bf16_router = [&](const char * name) -> const uint16_t * {
            const auto & t = tensor(name, GGML_TYPE_F32);
            if (!t.bf16) throw std::runtime_error("router weight not BF16: " + prefix + name);
            return (const uint16_t *) t.vals;
        };
        auto q = [&](const char * name) {
            const auto & t = tensor(name, GGML_TYPE_Q8_0);
            return q8_matrix{(const int8_t *) t.vals, (const __half *) t.scal, (int) t.ne1, (int) t.ne0};
        };
        auto mx = [&](const char * name) {
            const auto & t = tensor(name, GGML_TYPE_MXFP4);
            return mx_matrix{(const uint8_t *) t.vals, (const uint8_t *) t.scal, int(t.ne1 / NE), int(t.ne0)};
        };
        embedding = q("token_embd.weight");
        head_read = f("hc_head_read.weight");
        head_norm = f("output_norm.weight");
        head = q("output.weight");
        int slot = 0, gdp_slot = 0;
        for (int i = 0; i < NL + mtp; ++i) {
            prefix = "blk." + std::to_string(i) + ".";
            auto & l = layers[i];
            if (i == NL) {
                nextn = {q("nextn.eh_proj.weight"), f("nextn.enorm.weight"),
                         f("nextn.hnorm.weight"), f("nextn.shared_head_norm.weight")};
                l.attn.norm = f("attn_norm.weight");
            }
            else l.attn = {f("hc_attn_read.weight"), f("attn_norm.weight"), f("hc_attn_mix.weight"), f("hc_attn_write.weight")};
            l.q = q("attn_q.weight"); l.k = q("attn_k.weight"); l.v = q("attn_v.weight");
            l.out = q("attn_output.weight");
            const auto & layout = hp.layers[i];
            if (layout.recurrent()) {
                if (gdp_slot >= GDP_LAYERS) throw std::runtime_error("too many GDP layers");
                l.pending = tails + gdp_slot;
                l.state = state[gdp_slot];
                l.history = history[gdp_slot++];
                l.gate = q("attn_gate.weight");
                l.alpha = q("ssm_alpha.weight"); l.beta = q("ssm_beta.weight");
                l.conv = f("ssm_conv1d.weight"); l.dt = f("ssm_dt.bias");
                l.a = f("ssm_a.weight"); l.norm = f("ssm_norm.weight");
            } else {
                if (slot >= MQA_LAYERS + mtp) throw std::runtime_error("too many MQA layers");
                const size_t offset = size_t(slot++) * page_count(ctx)*PAGE;
                l.cache = {keys + offset/KV_NC, values + offset/KV_NC, i == NL ? draft_index : index_keys + offset, pages, rank};
                l.index_k = q("indexer.attn_k.weight"); l.index_q = q("indexer.attn_q_b.weight");
                l.k_norm = f("indexer.k_norm.weight"); l.k_bias = f("indexer.k_norm.bias");
                l.q_norm = f("indexer.q_norm.weight"); l.q_bias = f("indexer.q_norm.bias");
                l.index_proj = f("indexer.proj.weight");
            }
            if (!layout.n_ff && !layout.n_ff_exp) continue;
            if (i == NL) l.ffn.norm = f("ffn_norm.weight");
            else l.ffn = {f("hc_ffn_read.weight"), f("ffn_norm.weight"), f("hc_ffn_mix.weight"), f("hc_ffn_write.weight")};
            if (layout.n_ff) {
                l.up = q("ffn_up.weight"); l.down = q("ffn_down.weight");
            } else {
                if (i != NL) l.shortcut = f("hc_moe_read.weight");
                l.pre_exp_norm = f("ffn_pre_exp_norm.weight");
                l.router = bf16_router("ffn_gate_inp.weight"); l.bias = f("exp_probs_b.bias");
                l.latent_down = q("ffn_latent_down.weight"); l.latent_up = q("ffn_latent_up.weight");
                l.exp_up = mx("ffn_up_exps.weight"); l.exp_down = mx("ffn_down_exps.weight");
                l.routed_norm = f("ffn_routed_norm.weight");
                l.up = q("ffn_up_shexp.weight"); l.down = q("ffn_down_shexp.weight");
            }
        }
        M5_HIP(hipMemcpy(device_layers, layers, (NL + mtp)*sizeof(ref_layer), hipMemcpyHostToDevice));
    }

    // Per-card R1 operations (m5_ref.h).
    void read(const float * weights, const float * norm, float eps, float * dst);
    void quantize(const float * x, int n);
    void project(q8_matrix w, float * y);  // final prefill row
    void decode_project(q8_matrix w, float * y);
    void mixer(int i, int pos, const hparams & hp);
    void mqa(const ref_layer & l, int pos, float eps);
    float * parts() const;  // R1: [group of heads][PART], then this card's group from [rank]
    void gdp(const ref_layer & l, const hparams & hp);
    void dense(const ref_layer & l, float eps);
    void experts(int i, const hparams & hp);
    void finish_moe(int i, int rank, float eps);
    void output(int rank, float eps);
};

#include "m5_xchg.h"

// Host-side watchdog for persistent decode grids. If another process shares a GPU
// and occupies CUs while a persistent grid launches, qz_grid_barrier on that card can
// deadlock permanently. One idle thread per engine checks an atomic deadline every
// 250 ms and calls _exit(1) if a single decode step exceeds the limit, releasing the
// GPU immediately and letting QZ_RUN_RESTARTS restart the server.
struct decode_watchdog {
    std::atomic<int64_t> deadline_ms{0};
    int64_t last_limit_ms = 10000;
    std::mutex m;
    std::condition_variable cv;
    bool stop = false, started = false;
    std::thread t;

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void start_if_needed() {
        if (started) return;
        started = true;
        t = std::thread([this] {
            std::unique_lock<std::mutex> l(m);
            while (!stop) {
                cv.wait_for(l, std::chrono::milliseconds(250), [this] { return stop; });
                if (stop) break;
                const int64_t dl = deadline_ms.load(std::memory_order_relaxed);
                if (dl && now_ms() >= dl) {
                    fprintf(stderr, "mistral5: decode kernel did not finish within %.0f s "
                                    "(another process may be sharing a GPU and stalling the persistent grid)\n",
                            double(last_limit_ms) / 1000.0);
                    fflush(stderr);
                    _exit(1);
                }
            }
        });
    }
    void arm(int64_t limit_ms = 10000) {
        start_if_needed();
        last_limit_ms = limit_ms;
        deadline_ms.store(now_ms() + limit_ms, std::memory_order_relaxed);
    }
    void disarm() { deadline_ms.store(0, std::memory_order_relaxed); }
    ~decode_watchdog() {
        if (!started) return;
        { std::lock_guard<std::mutex> l(m); stop = true; }
        cv.notify_one();
        t.join();
    }
    struct guard {
        decode_watchdog & wd;
        explicit guard(decode_watchdog & w, int64_t limit_ms = 10000) : wd(w) { wd.arm(limit_ms); }
        ~guard() { wd.disarm(); }
    };
};

struct engine {
    hparams hp{};
    int capacity = 0, chunk_limit = CHUNK, message_start = -1;
    bool mtp = false;
    int seed_bar = 0;
    weights w;
    engine_card card[QZ_NC];
    pair_exchange link;
    decode_watchdog watchdog;

    engine() = default;
    engine(const engine &) = delete;
    engine & operator=(const engine &) = delete;

    ~engine() {
        // Also cover exceptions between publication and a peer's last read.
        // Drain all devices before freeing any storage or the shared embedding.
        for (auto & k : card)
            if (k.dev >= 0 && hipSetDevice(k.dev) == hipSuccess) (void) hipDeviceSynchronize();
        for (auto & k : card)
            if (k.dev >= 0 && hipSetDevice(k.dev) == hipSuccess) {
                if (k.resident) (void) hipStreamDestroy(k.resident);
                k.visit(capacity, mtp, [](auto & ptr, size_t, const char *, bool) {
                    if (ptr) (void) qz_dfree(ptr);
                });
                if (k.arena) (void) qz_dfree(k.arena);
            }
    }

    // chunk 0: chosen from the free VRAM and the requested context.
    void load(const char * path, int requested, int chunk, bool draft) {
        qz_gguf g;
        if (!g.open(path) || !parse(g, hp) || !check_tensors(g, hp))
            throw std::runtime_error("invalid Mistral5 GGUF");
        const int64_t tok = g.key("tokenizer.ggml.tokens");
        if (tok >= 0) for (int i = 0; i < VOCAB; ++i)
            if (!strcmp(gguf_get_arr_str(g.ctx, tok, i), "[INST]")) { message_start = i; break; }
        // Use the effective mode for both weight placement and the context budget.
        mtp = draft && hp.has_mtp;
        fprintf(stderr, "mistral5: %s: %s, %lld tensors in %d file(s), tokenizer pre %s, context %d trained\n", path,
                hp.name.c_str(), (long long) gguf_get_n_tensors(g.ctx), (int) g.ctx->files.size(),
                g.str("tokenizer.ggml.pre").c_str(), hp.ctx_train);
        if (!hp.has_mtp) fprintf(stderr, "mistral5: GGUF has no blk.40, running without MTP\n");
        if (qz_ncard != QZ_NC) throw std::runtime_error("card count must match the TP build");
        card_plan plans[QZ_NC];
        for (int c = 0; c < QZ_NC; ++c) {
            hooks(w.cards[c], hp, c, mtp);
            if (!ledger(g, w.cards[c], c, plans[c])) throw std::runtime_error("cannot plan weights");
            plans[c].mtp = mtp;
            if (qz_link == QZ_LINK_P2P)
                plans[c].arena.direct += allocation_plan::charged(inbox_bytes);
        }
        chunk = chunk_limit = choose_chunk(plans, requested, hp.ctx_train, chunk);
        capacity = preflight(plans, requested, hp.ctx_train);
        // After the free VRAM is read: the check opens queues that the plan already counts.
        if (qz_link_check() || !qz_peer_enable()) throw std::runtime_error("the link between the cards does not work");
        if (!w.load(path, g)) throw std::runtime_error("cannot load weights");
        fprintf(stderr, "mistral5: weights loaded across %d cards in %.1f s\n", QZ_NC, w.cards[0].load_seconds);
        for (int c = 0; c < QZ_NC; ++c) {
            card[c].dev = qz_dev_of(c);
            card[c].rank = c;
            card[c].on();
            if (qz_virt > 1) M5_HIP(qz_card_stream(c, &card[c].resident));
            card[c].bind(hp, w.cards[c], capacity, chunk, mtp);
        }
        {
            qz_mem_scope scope("exchange");
            link.init(card, std::min(capacity, chunk));
        }
        sync();
        card[0].on();
        size_t avail, total;
        M5_HIP(hipMemGetInfo(&avail, &total));
        fprintf(stderr, "mistral5: prefill buffers for %d-row chunks, card 0 has %.2f GB free\n", chunk, avail / 1e9);
        qz_mem_report(stderr, QZ_NC);
    }

    // After a restore the blobs replace the cold reset. Neither case
    // clears KV, since parked entries can still own any physical page.
    void reset(bool restored = false) {
        seed_bar = 0;
        for (auto & k : card) {
            k.on();
            M5_HIP(hipMemset(k.control, 0, sizeof(cycle_control)*(mtp ? MTP_CONTROLS : 1)));
            if (!restored) {
                if (mtp) M5_HIP(hipMemset(k.mtp_hidden, 0, D*sizeof(float)));
                M5_HIP(hipMemset(k.state, 0, GDP_LAYERS * sizeof(*k.state)));
                M5_HIP(hipMemset(k.history, 0, GDP_LAYERS * sizeof(*k.history)));
            }
            M5_HIP(hipMemset(k.ties, 0, (NL+mtp)*sizeof(router_ties)));
        }
    }

    // Only persistent grids need concurrent virtual ranks. They start
    // after default-stream prefill, restores and page map changes, and
    // drain before the default stream consumes their logits or state.
    void resident_boundary(bool done) {
        if (qz_virt == 1) return;
        for (auto & k : card) {
            k.on();
            M5_HIP(hipStreamSynchronize(done ? k.resident : nullptr));
        }
    }

    void sync() {
        for (auto & k : card) {
            k.on();
            M5_HIP(hipGetLastError());
            M5_HIP(hipDeviceSynchronize());
        }
    }
};
