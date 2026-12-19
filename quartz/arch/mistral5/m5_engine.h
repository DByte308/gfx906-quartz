// Mistral5 TP2 engine storage, shared by qz_ctx and the standalone R1 probe.
// Included inside namespace m5 after m5_hparams.h and m5_ref_kernels.h.
#pragma once
#include "kernels/dev.h"

static_assert(QZ_NC == 2, "R1 currently implements TP2");
constexpr int CHUNK = 2048, MQA_LAYERS = 8, GDP_LAYERS = NL - MQA_LAYERS;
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

struct ref_layer {
    ref_hc attn, ffn;
    q8_matrix q, k, v, gate, alpha, beta, out, up, down;
    const float * conv, * dt, * a, * norm;
    float * state, * history;
    gdp_tail * pending;
    ref_kv cache;
    q8_matrix index_k, index_q;
    const float * k_norm, * k_bias, * q_norm, * q_bias, * index_proj;
    const float * shortcut, * pre_exp_norm, * router, * bias, * routed_norm;
    q8_matrix latent_down, latent_up;
    mx_matrix exp_up, exp_down;
};

// Chunk rows are distinct even in the row-at-a-time reference path.
// Peers push to the receiver's update field or its dedicated inbox.
struct activations {
    float streams[HC * D], read[D], xn[D];
    float qkv[CHANNELS], mixed[CHANNELS], gate[VO], alpha[HEADS], beta[R * HEADS];
    float output[VO], ff[LOCAL_FF];
    q8_input input;
    float query[LOCAL_Q * HD], key[HD], value[HD], heads[LOCAL_Q * HD];
    float index_key[IDX_DIM], index_query[IDX_HEADS * IDX_DIM], index_weight[IDX_HEADS];
    float routed[D], prob[NE], norm_weight[USED], scaled_weight[USED];
    int32_t ids[USED];
    alignas(16) float latent[LATENT], latent_part[D], exp_up[USED * LOCAL_EXP], exp_down[USED * LATENT];
    q8_input exp_input[USED];
};

struct exchange_row { float part[D], update[D]; };
struct head_result { ref_choice local, merged; };

// A live index tile uses [queries][prefix through its last query].
// Bound the ledger even for very long contexts by shrinking the row count.
constexpr int DSA_ROWS = 128, DSA_FLOATS = DSA_ROWS * 32768;
// One local plan for each card. A job owns at most one tile of sorted
// assignments for one expert. Four is the minimum supported tile height.
struct moe_job { int expert, first, count; };
struct moe_plan {
    static constexpr int slots = CHUNK*USED;
    int offsets[(slots+255)/256][NE], slot[slots];
    int count;
    moe_job jobs[slots/4+NE];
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

struct buffers {
    ref_layer * device_layers = nullptr;
    cycle_control * control = nullptr;
    activations * rows = nullptr;
    q8_input * packed = nullptr;
    int * gemm_checks = nullptr;
    static constexpr int max_checks = 512;
    exchange_row * exchange = nullptr;
    gdp_input (*gdp_rows)[HEADS] = nullptr;
    wy_tile<WY> (*wy)[HEADS] = nullptr;
    gdp_tail * tails = nullptr;
    float * gdp_snapshot = nullptr;
    float (*state)[NS] = nullptr, (*history)[NH] = nullptr;
    __half (*keys)[HD] = nullptr, (*values)[HD] = nullptr, (*index_keys)[IDX_DIM] = nullptr;
    float * scores = nullptr, * index_scores = nullptr, * logits = nullptr;
    float * dsa_scores = nullptr;
    int32_t * dsa_ids = nullptr;
    uint8_t * keep = nullptr;
    int32_t * index_ids = nullptr;
    router_ties * ties = nullptr;
    moe_plan * plan = nullptr;
    head_result * winner = nullptr;

    // One list drives arena planning, allocation and cleanup, including
    // partially initialized cards. Decode keeps its own one-row scratch.
    template<class F>
    void visit(int ctx, F f) {
        // The dense matvec/GEMM panels include the final padded tile.
        const size_t n = (std::min(ctx, CHUNK) + 127) / 128 * 128;
        const size_t positions = size_t(ctx) * MQA_LAYERS;
        f(device_layers, NL, "cycle-layers");
        f(control, 1, "cycle-control");
        f(rows, n, "chunk-activations");
        f(packed, n, "gemm-q8");
        f(gemm_checks, max_checks, "gemm-checks");
        f(exchange, n, "exchange");
        f(gdp_rows, n + WY-1, "gdp-input");
        f(wy, (n + 2*(WY-1)) / WY, "gdp-wy");
        f(tails, GDP_LAYERS, "gdp-tail");
        f(gdp_snapshot, NS + NH, "gdp-snapshot");
        f(state, GDP_LAYERS, "gdp-state");
        f(history, GDP_LAYERS, "conv-history");
        f(keys, positions, "keys-f16");
        f(values, positions, "values-f16");
        f(index_keys, positions, "index-keys-f16");
        f(scores, LOCAL_Q * ctx, "attention-scores");
        f(index_scores, ctx, "index-scores");
        f(keep, ctx, "index-mask");
        f(index_ids, INDEX_K, "index-top-k");
        if (ctx > INDEX_K) {
            f(dsa_scores, std::min<int64_t>(int64_t(DSA_ROWS)*ctx, std::max(ctx, DSA_FLOATS)), "dsa-score-tile");
            f(dsa_ids, DSA_ROWS * INDEX_K, "dsa-id-tile");
        }
        f(ties, NL, "router-ties");
        f(plan, 1, "moe-plan");
        f(logits, LOCAL_VOCAB, "logits");
        f(winner, 1, "head-exchange");
    }
};

#include "m5_preflight.h"

constexpr const char * EMBEDDING = "token_embd.weight";

static void hooks(qz_loader & L, const hparams & h, int card, bool mtp) {
    auto skip_mtp = [mtp](const char * name) { return !mtp && !strncmp(name, "blk.40.", 7); };
    L.slice = [&h, skip_mtp](const char * name, int c, int64_t, qz_slice & s) {
        return !skip_mtp(name) && tp_spec(h, name, c, s);
    };
    L.host = [](const char * name) { return !strcmp(name, EMBEDDING); };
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
        qz_mem_scope scope("mistral5");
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
    int dev = -1;
    int cycle_blocks = 0, cycle_launches = 0;
    activations * b = nullptr;  // selected chunk row
    exchange_row * x = nullptr;
    q8_matrix embedding{}, head{};
    const float * head_read = nullptr, * head_norm = nullptr;
    ref_layer layers[NL]{};

    void on() const { M5_HIP(hipSetDevice(dev)); }

    void bind(const hparams & hp, const qz_loader & loader, int ctx) {
        on();
        visit(ctx, [](auto & ptr, size_t count, const char * role) {
            M5_HIP(qz_dmalloc(&ptr, count * sizeof(*ptr), role));
        });
        std::string prefix;
        auto tensor = [&](const char * suffix, ggml_type type) -> const qz_dev_tensor & {
            const std::string name = prefix + suffix;
            const auto * t = loader.get(name.c_str());
            if (!t || !t->vals || t->type != type || (type != GGML_TYPE_F32 && !t->scal))
                throw std::runtime_error("missing or invalid weight " + name);
            return *t;
        };
        auto f = [&](const char * name) { return (const float *) tensor(name, GGML_TYPE_F32).vals; };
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
        for (int i = 0; i < NL; ++i) {
            prefix = "blk." + std::to_string(i) + ".";
            auto & l = layers[i];
            l.attn = {f("hc_attn_read.weight"), f("attn_norm.weight"), f("hc_attn_mix.weight"), f("hc_attn_write.weight")};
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
                if (slot >= MQA_LAYERS) throw std::runtime_error("too many MQA layers");
                const size_t offset = size_t(slot++) * ctx;
                l.cache = {keys + offset, values + offset, index_keys + offset};
                l.index_k = q("indexer.attn_k.weight"); l.index_q = q("indexer.attn_q_b.weight");
                l.k_norm = f("indexer.k_norm.weight"); l.k_bias = f("indexer.k_norm.bias");
                l.q_norm = f("indexer.q_norm.weight"); l.q_bias = f("indexer.q_norm.bias");
                l.index_proj = f("indexer.proj.weight");
            }
            if (!layout.n_ff && !layout.n_ff_exp) continue;
            l.ffn = {f("hc_ffn_read.weight"), f("ffn_norm.weight"), f("hc_ffn_mix.weight"), f("hc_ffn_write.weight")};
            if (layout.n_ff) {
                l.up = q("ffn_up.weight"); l.down = q("ffn_down.weight");
            } else {
                l.shortcut = f("hc_moe_read.weight"); l.pre_exp_norm = f("ffn_pre_exp_norm.weight");
                l.router = f("ffn_gate_inp.weight"); l.bias = f("exp_probs_b.bias");
                l.latent_down = q("ffn_latent_down.weight"); l.latent_up = q("ffn_latent_up.weight");
                l.exp_up = mx("ffn_up_exps.weight"); l.exp_down = mx("ffn_down_exps.weight");
                l.routed_norm = f("ffn_routed_norm.weight");
                l.up = q("ffn_up_shexp.weight"); l.down = q("ffn_down_shexp.weight");
            }
        }
        M5_HIP(hipMemcpy(device_layers, layers, sizeof(layers), hipMemcpyHostToDevice));
    }

    // Per-card R1 operations (m5_ref.h).
    void read(const float * weights, const float * norm, float eps, float * dst);
    void quantize(const float * x, int n);
    void project(q8_matrix w, float * y);  // final prefill row
    void decode_project(q8_matrix w, float * y);
    void mixer(int i, int pos, const hparams & hp);
    void mqa(const ref_layer & l, int pos, float eps);
    void gdp(const ref_layer & l, const hparams & hp);
    void dense(const ref_layer & l, float eps);
    void experts(int i, const hparams & hp);
    void finish_moe(int i, int rank, float eps);
    void output(int rank, float eps);
};

#include "m5_xchg.h"

struct engine {
    hparams hp{};
    int capacity = 0;
    weights w;
    engine_card card[QZ_NC];
    pair_exchange link;

    engine() = default;
    engine(const engine &) = delete;
    engine & operator=(const engine &) = delete;

    ~engine() {
        // Also cover exceptions between publication and a peer's last read.
        // Drain both devices before freeing either device or the shared embedding.
        for (auto & k : card)
            if (k.dev >= 0 && hipSetDevice(k.dev) == hipSuccess) (void) hipDeviceSynchronize();
        for (auto & k : card)
            if (k.dev >= 0 && hipSetDevice(k.dev) == hipSuccess)
                k.visit(capacity, [](auto & ptr, size_t, const char *) { if (ptr) (void) qz_dfree(ptr); });
    }

    void load(const char * path, int requested) {
        qz_gguf g;
        if (!g.open(path) || !parse(g, hp) || !check_tensors(g, hp))
            throw std::runtime_error("invalid Mistral5 GGUF");
        if (qz_ncard != QZ_NC || qz_nphys != QZ_NC || !qz_peer_enable())
            throw std::runtime_error("requires two physical cards and a working link");
        card_plan plans[QZ_NC];
        for (int c = 0; c < QZ_NC; ++c) {
            hooks(w.cards[c], hp, c, false);
            if (!ledger(g, w.cards[c], c, plans[c])) throw std::runtime_error("cannot plan weights");
            if (qz_link == QZ_LINK_P2P)
                plans[c].arena.direct += allocation_plan::charged(sizeof(pair_inbox));
        }
        capacity = preflight(plans, requested, hp.ctx_train, position_bytes(hp, false));
        if (!w.load(path, g)) throw std::runtime_error("cannot load weights");
        fprintf(stderr, "mistral5: %s, TP2, context=%d, greedy only, no prefix cache, batching, MTP or vision\n",
                hp.name.c_str(), capacity);
        fprintf(stderr, "mistral5: weights loaded in %.3f s, pinned host=%" PRId64 " bytes\n",
                w.cards[0].load_seconds, w.cards[0].host_bytes);
        qz_mem_scope scope("mistral5");
        for (int c = 0; c < QZ_NC; ++c) {
            card[c].dev = qz_dev_of(c);
            card[c].bind(hp, w.cards[c], capacity);
        }
        link.init(card, capacity);
        sync();
        for (auto & k : card) {
            k.on();
            size_t avail, total;
            M5_HIP(hipMemGetInfo(&avail, &total));
            fprintf(stderr, "mistral5: card %d free after create=%zu bytes\n", k.dev, avail);
        }
        qz_mem_report(stderr, QZ_NC);
    }

    // Each request starts at position zero. KV rows are overwritten before
    // first use and the attention kernels see only the current causal prefix.
    void reset() {
        for (auto & k : card) {
            k.on();
            M5_HIP(hipMemset(k.control, 0, sizeof(cycle_control)));
            k.cycle_launches = 0;
            M5_HIP(hipMemset(k.state, 0, GDP_LAYERS * sizeof(*k.state)));
            M5_HIP(hipMemset(k.history, 0, GDP_LAYERS * sizeof(*k.history)));
            M5_HIP(hipMemset(k.ties, 0, NL*sizeof(router_ties)));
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
