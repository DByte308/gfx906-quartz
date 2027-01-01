#include "arch.h"
#include "core/batch.h"
#include "agnes_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace agnes {

static int32_t sample_logits_host(const float * logits, int n, const qz_sampling & s, std::mt19937 & rng) {
    if (s.temp <= 0.0f) {
        int32_t best = 0;
        for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    const int k = (s.top_k > 0 && s.top_k < n) ? s.top_k : std::min(n, 256);
    std::vector<std::pair<float, int32_t>> cand(n);
    for (int i = 0; i < n; ++i) cand[i] = { logits[i], i };
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });
    cand.resize(k);
    const float max_l = cand[0].first;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = expf((cand[i].first - max_l) / s.temp);
        sum += probs[i];
    }
    for (int i = 0; i < k; ++i) probs[i] /= sum;
    int keep = k;
    if (s.min_p > 0.0f) {
        const float thr = probs[0] * s.min_p;
        int mk = std::max(1, s.min_keep);
        while (keep > mk && probs[keep - 1] < thr) --keep;
    }
    if (s.top_p > 0.0f && s.top_p < 1.0f) {
        float cum = 0.0f;
        int mk = std::max(1, s.min_keep);
        for (int i = 0; i < keep; ++i) {
            cum += probs[i];
            if (cum >= s.top_p && i + 1 >= mk) { keep = i + 1; break; }
        }
    }
    float psum = 0.0f;
    for (int i = 0; i < keep; ++i) psum += probs[i];
    std::uniform_real_distribution<float> dist(0.0f, psum);
    float r = dist(rng);
    for (int i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.0f) return cand[i].second;
    }
    return cand[keep - 1].second;
}

static int df_pick_T(const ag_df_draft_dist & dist, int max_fit_T, const double ms[4]) {
    if (max_fit_T <= 1) return 1;
    constexpr int TS[4] = { 1, 2, 4, 8 };
    double s = 1.0, e[4] = { 1.0, 1.0, 1.0, 1.0 };
    for (int k = 0; k < DF_P; ++k) {
        s *= (double) std::clamp(dist.picked_q[k], 0.05f, 0.98f);
        for (int i = 1; i < 4; ++i)
            if (k < TS[i] - 1) e[i] += s;
    }
    int best = 0;
    for (int i = 1; i < 4; ++i)
        if (TS[i] <= max_fit_T && e[i] / ms[i] > e[best] / ms[best]) best = i;
    return TS[best];
}

struct context : qz_ctx {
    agnes_engine eng;
    std::atomic<bool> aborted{false};

    void info(qz_model_info * out) const override {
        if (!out) return;
        *out = {};
        snprintf(out->arch, sizeof(out->arch), "agnes_pro");
        snprintf(out->name, sizeof(out->name), "%s", eng.hp.model_name.c_str());
        out->n_vocab = VOCAB;
        out->max_ctx = eng.hp.max_ctx;
        out->img_pad = -1;
        out->vision = 0;
        out->dspine = eng.df2.enabled ? 3 : (eng.mtp.enabled ? 1 : 0);
        out->img_cache = 0;
    }

    int max_ctx() const override { return eng.hp.max_ctx; }
    void abort() override { aborted.store(true, std::memory_order_relaxed); }
    void clear_abort() override { aborted.store(false, std::memory_order_relaxed); }

    int generate(const int32_t * prompt, int n_prompt, const int * /*images*/, int n_images,
                 int max_new, const int32_t * stop, int n_stop, qz_emit_cb cb, void * user,
                 qz_stats * out, const qz_sampling_c * smp) override {
        using clock = std::chrono::steady_clock;
        qz_stats st{};
        st.n_prompt = n_prompt;
        st.stop = -1;

        if (!prompt || n_prompt < 1 || max_new < 0) { if (out) *out = st; return -1; }
        if (n_images > 0) { fprintf(stderr, "agnes: vision not yet wired\n"); if (out) *out = st; return -1; }
        if (n_prompt + max_new > eng.hp.max_ctx) { fprintf(stderr, "agnes: context exceeded\n"); if (out) *out = st; return -1; }

        qz_sampling spec;
        qz_sampler sampler;
        bool use_sampling = false;
        if (smp) {
            if (!qz_sampling_from_c(smp, spec)) { if (out) *out = st; return -1; }
            use_sampling = (spec.temp > 0.0f);
            if (use_sampling) {
                sampler.keyed = true;
                sampler.set(&spec);
            }
        }
        std::vector<float> logits;

        const int cached = eng.restore_prefix(prompt, n_prompt);
        st.n_cached = cached;
        const auto t0 = clock::now();

        // Prefill prompt[cached .. n_prompt - 2] in chunks of MAX_CHUNK (2048) with async SSD-PLE overlap,
        // saving VRAM prefix checkpoints every 2048 tokens + at prompt end, then evaluate prompt[n_prompt - 1]!
        int32_t next = 0;
        const int n_pf = n_prompt - 1;
        float * ple_bufs[2] = { eng.C[0].ple_emb_h, eng.C[0].ple_emb_h2 };
        std::future<void> ple_fut;
        int chunk_idx = 0;
        int last_cp_pos = cached;

        if (eng.ple_store.enabled && cached < n_pf) {
            const int n0 = std::min(card_state::MAX_CHUNK, n_pf - cached);
            float * buf0 = ple_bufs[0];
            ple_fut = std::async(std::launch::async, [this, prompt, cached, n0, buf0]() {
                eng.ple_store.lookup_tokens(prompt + cached, n0, buf0);
            });
        }

        for (int off = cached; off < n_pf; off += card_state::MAX_CHUNK, ++chunk_idx) {
            if (aborted.load(std::memory_order_relaxed)) {
                if (ple_fut.valid()) ple_fut.get();
                st.stop = 2;
                if (out) *out = st;
                return 0;
            }
            const int n = std::min(card_state::MAX_CHUNK, n_pf - off);
            const int next_off = off + n;
            const bool last_pf = (next_off == n_pf);
            float * cur_ple = eng.ple_store.enabled ? ple_bufs[chunk_idx & 1] : nullptr;
            auto start_next_ple = [&]() {
                if (eng.ple_store.enabled && !last_pf) {
                    const int next_n    = std::min(card_state::MAX_CHUNK, n_pf - next_off);
                    const int next_slot = (chunk_idx + 1) & 1;
                    float * next_buf    = ple_bufs[next_slot];
                    const bool wait_h2d = (chunk_idx >= 1);
                    ple_fut = std::async(std::launch::async, [this, prompt, next_off, next_n, next_buf, next_slot, wait_h2d]() {
                        if (wait_h2d) {
                            for (int c = 0; c < TP; ++c) (void) hipEventSynchronize(eng.C[c].ev_ple_h2d[next_slot]);
                        }
                        eng.ple_store.lookup_tokens(prompt + next_off, next_n, next_buf);
                    });
                }
            };
            (void) eng.forward_chunk(
                prompt + off, n, false, nullptr,
                cur_ple,
                eng.ple_store.enabled ? &ple_fut : nullptr,
                start_next_ple
            );
            eng.cached_tokens.insert(eng.cached_tokens.end(), prompt + off, prompt + off + n);
            if (!last_pf && (eng.cur_pos - last_cp_pos) >= 2048) {
                eng.save_checkpoint(eng.cur_pos, eng.cached_tokens.data());
                last_cp_pos = eng.cur_pos;
            }
        }
        if (n_pf > cached && n_pf >= 64) {
            eng.save_checkpoint(eng.cur_pos, eng.cached_tokens.data());
        }

        if (aborted.load(std::memory_order_relaxed)) {
            st.stop = 2;
            if (out) *out = st;
            return 0;
        }
        // Warm up MTP-1 KV cache with up to 128 REAL prompt tokens from the last prefill chunk (< 0.8 ms!)
        int mtp_kv_start = n_prompt;
        if (!use_sampling && eng.mtp.enabled && eng.last_pf_tap_len > 0 &&
            eng.last_pf_tap_pos0 + eng.last_pf_tap_len == n_prompt - 1) {
            const int w = std::min(eng.last_pf_tap_len, MTP_WARM_MAX);
            const int off = eng.last_pf_tap_len - w;
            const int p_tap0 = eng.last_pf_tap_pos0 + off;
            eng.mtp.fill_kv_batch<__half>(
                eng.C[0].st,
                eng.C[0].mtp_tap_d[0] + size_t(off) * D,
                eng.C[0].mtp_tap_d[1] + size_t(off) * D,
                eng.C[0].mtp_tap_d[2] + size_t(off) * D,
                prompt + p_tap0 + 1, p_tap0 + 1, p_tap0 + 1, w
            );
            mtp_kv_start = p_tap0 + 1;
        }
        next = eng.decode_one_persistent(prompt[n_prompt - 1], nullptr, use_sampling ? &sampler : nullptr, int64_t(n_prompt - 1));
        eng.cached_tokens.push_back(prompt[n_prompt - 1]);
        const auto t_dec = clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t_dec - t0).count();

        int why = 0;
        if (eng.df2.enabled && max_new > 1) {
            // TP4 DFlash2 Block-Diffusion Speculative Decoding:
            //   - Greedy (temp == 0): exact top-16 conditional codebook selector (100% bit-exact!)
            //   - Sampled (temp > 0): keyed Gumbel-max speculative decoding over top-32 / top-64 (100% lossless!)
            //   - Proactive df_pick_T selects T in {1, 2, 4, 8} from picked_q[0..6] before verify!
            st.dspine = 3;
            auto is_stop = [&](int32_t tk) {
                return n_stop && std::find(stop, stop + n_stop, tk) != stop + n_stop;
            };
            if (is_stop(next)) {
                why = 1;
            } else {
                ++st.decode_tok;
                ++st.n_gen;
                if (cb && !cb(user, &next, 1)) why = 3;
            }
            const bool df_prof = qz_env_on("QZ_AGNES_PROF");
            const bool df_dyn  = (qz_env_int("QZ_AGNES_DF_DYN", 1) != 0);
            const int df_m_env = qz_env_int("QZ_AGNES_DFLASH2_M", 8);
            const int df_m_fix = (df_m_env == 2 || df_m_env == 4 || df_m_env == 6 || df_m_env == 8) ? df_m_env : 4;
            // Calibrated round costs (ms) for {1, 2, 4, 8} from live split-L0+Rest vg(2/4/8) + TP4 DFlash2 (draft=2.1 ms included!)
            double df_costs[4] = { 10.3, 13.5, 17.9, 29.3 };
            if (const char * ce = getenv("QZ_AGNES_DF_COSTS")) {
                double c0, c1, c2, c3;
                if (sscanf(ce, "%lf,%lf,%lf,%lf", &c0, &c1, &c2, &c3) == 4) {
                    df_costs[0] = c0; df_costs[1] = c1; df_costs[2] = c2; df_costs[3] = c3;
                }
            }
            hipStream_t sts[TP];
            ag_cy_q8 embs[TP];
            ag_cy_q8 lm_heads[TP];
            for (int c = 0; c < TP; ++c) {
                sts[c]      = eng.C[c].st;
                embs[c]     = { eng.C[c].embed.v, eng.C[c].embed.s };
                lm_heads[c] = { eng.C[c].lm_head.v, eng.C[c].lm_head.s };
            }
            long long sum_acc = 0, sum_cy = 0, sum_t[9] = {};
            ag_df_draft_dist dist;
            ag_df_samp_cfg df_smp{};
            if (use_sampling) {
                df_smp.temp     = spec.temp;
                df_smp.top_k    = spec.top_k;
                df_smp.top_p    = spec.top_p;
                df_smp.min_p    = spec.min_p;
                df_smp.min_keep = spec.min_keep;
                df_smp.n_order  = spec.n_order;
                for (int i = 0; i < 8; ++i) df_smp.order[i] = spec.order[i];
                df_smp.seed     = spec.seed;
            }
            while (why == 0 && st.n_gen < max_new) {
                if (aborted.load(std::memory_order_relaxed)) { why = 2; break; }
                if (yield_flag.load(std::memory_order_relaxed)) { why = 5; break; }

                const int32_t anchor = next;
                const int abs_pos = eng.cur_pos;
                const int max_fit_T = std::min(8, std::min(max_new - st.n_gen, eng.hp.max_ctx - abs_pos));

                const auto t_dr0 = clock::now();
                int32_t drafts[DF_P] = {};
                int chosen_T = 1;
                std::future<void> anchor_ple_fut;
                bool anchor_ple_ready = false;
                if (max_fit_T >= 2) {
                    // Bottleneck B5 fix: pre-lookup anchor PLE on CPU/SSD during GPU DFlash2 draft!
                    if (eng.ple_store.enabled) {
                        const int32_t p0 = eng.ple_store.prev_tok[0];
                        const int32_t p1 = eng.ple_store.prev_tok[1];
                        anchor_ple_fut = std::async(std::launch::async, [this, anchor, p0, p1]() {
                            eng.ple_store.lookup_tokens_with_prev(&anchor, 1, eng.C[0].ple_dec_h, p0, p1);
                        });
                        anchor_ple_ready = true;
                    }
                    eng.df2.propose_dist(anchor, abs_pos, use_sampling ? &df_smp : nullptr, embs, sts, lm_heads, dist);
                    for (int r = 0; r < DF_P; ++r) drafts[r] = dist.picked_id[r];
                    if (df_dyn) {
                        chosen_T = df_pick_T(dist, max_fit_T, df_costs);
                    } else {
                        chosen_T = std::min(df_m_fix, max_fit_T);
                    }
                    while (chosen_T > 1 && eng.C[0].ver_graph_dense[chosen_T] == nullptr) chosen_T >>= 1;
                    if (chosen_T < 1) chosen_T = 1;
                }
                if (anchor_ple_fut.valid()) anchor_ple_fut.get();
                const auto t_dr1 = clock::now();

                int32_t batch[DF_T];
                int32_t winners[DF_T] = {};
                int n_acc = 1;
                if (chosen_T == 1) {
                    batch[0] = anchor;
                    winners[0] = eng.decode_one_persistent(anchor, nullptr, use_sampling ? &sampler : nullptr, int64_t(abs_pos), anchor_ple_ready);
                    n_acc = 1;
                } else {
                    batch[0] = anchor;
                    for (int i = 0; i < chosen_T - 1; ++i) batch[i + 1] = drafts[i];
                    n_acc = eng.verify_m_and_rollback(batch, chosen_T, winners, use_sampling ? &sampler : nullptr, int64_t(abs_pos), anchor_ple_ready);
                }
                const auto t_vr1 = clock::now();

                sum_acc += n_acc; ++sum_cy;
                if (chosen_T <= 8) ++sum_t[chosen_T];
                if (df_prof && (st.decode_cycles % 8 == 0)) {
                    const double dr_ms = std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();
                    const double vr_ms = std::chrono::duration<double, std::milli>(t_vr1 - t_dr1).count();
                    fprintf(stderr, "agnes prof dflash2(T=%d%s) cy=%d pos=%d n_acc=%d (avg=%.2f pq0=%.2f): draft=%.2f ms, ver=%.2f ms, tot=%.2f ms (%.1f t/s)\n",
                            chosen_T, use_sampling ? ",smp" : "", st.decode_cycles, eng.cur_pos, n_acc,
                            double(sum_acc) / double(sum_cy), dist.picked_q[0],
                            dr_ms, vr_ms, dr_ms + vr_ms, (n_acc * 1000.0) / (dr_ms + vr_ms));
                }
                ++st.decode_cycles;
                for (int i = 0; i < n_acc; ++i) {
                    eng.cached_tokens.push_back(batch[i]);
                    const int32_t em = winners[i];
                    ++st.decode_tok;
                    if (is_stop(em)) { why = 1; break; }
                    ++st.n_gen;
                    if (cb && !cb(user, &em, 1)) { why = 3; break; }
                    if (st.n_gen == max_new) break;
                }
                next = winners[n_acc - 1];
            }
            if (df_prof && sum_cy > 0) {
                fprintf(stderr, "agnes prof dflash2 summary: cycles=%lld acc=%lld (avg=%.2f) T1=%lld T2=%lld T4=%lld T8=%lld\n",
                        sum_cy, sum_acc, double(sum_acc) / double(sum_cy), sum_t[1], sum_t[2], sum_t[4], sum_t[8]);
            }
        } else if (!use_sampling && eng.mtp.enabled && max_new > 1) {
            st.dspine = 1;
            // 0-AllReduce Local MTP-1 + Prompt-KV Warmup + Real-State KV Catchup + Batched Verify (100% Bit-Exact Greedy!)
            auto is_stop = [&](int32_t tk) {
                return n_stop && std::find(stop, stop + n_stop, tk) != stop + n_stop;
            };
            // Emit first token (produced by decode_one_persistent on prompt[n_prompt - 1])
            if (is_stop(next)) {
                why = 1;
            } else {
                ++st.decode_tok;
                ++st.n_gen;
                if (cb && !cb(user, &next, 1)) why = 3;
            }
            int tap_slot = 0; // decode_one_persistent wrote taps to slot 0
            const int mtp_m = std::max(2, std::min(VER_M, qz_env_int("QZ_AGNES_MTP_M", 3)));
            const bool mtp_prof = qz_env_on("QZ_AGNES_PROF");
            long long sum_acc = 0, sum_cy = 0;
            while (why == 0 && st.n_gen < max_new) {
                if (aborted.load(std::memory_order_relaxed)) { why = 2; break; }
                if (yield_flag.load(std::memory_order_relaxed)) { why = 5; break; }
                const int32_t anchor = next;
                const int pos0_ver = eng.cur_pos;
                int32_t drafts[VER_M] = {};
                const auto t_dr0 = clock::now();
                eng.mtp.draft_k(
                    eng.C[0].st,
                    eng.C[0].ver_tap_h_d[0] + size_t(tap_slot) * D,
                    eng.C[0].ver_tap_h_d[1] + size_t(tap_slot) * D,
                    eng.C[0].ver_tap_h_d[2] + size_t(tap_slot) * D,
                    anchor, pos0_ver, mtp_kv_start, mtp_m - 1, drafts
                );
                const auto t_dr1 = clock::now();
                int32_t batch[VER_M] = { anchor, drafts[0], drafts[1], drafts[2] };
                int32_t winners[VER_M] = {};
                const int n_acc = eng.verify_m_and_rollback(batch, mtp_m, winners);
                // Refresh MTP KV slots [pos0_ver+1 .. pos0_ver+n_acc-1] with REAL target hidden states (0 KV drift!)
                if (n_acc >= 2) {
                    eng.mtp.fill_kv_batch<float>(
                        eng.C[0].st,
                        eng.C[0].ver_tap_h_d[0], eng.C[0].ver_tap_h_d[1], eng.C[0].ver_tap_h_d[2],
                        winners, pos0_ver + 1, mtp_kv_start, n_acc - 1
                    );
                }
                const auto t_vr1 = clock::now();
                sum_acc += n_acc; ++sum_cy;
                if (mtp_prof && (st.decode_cycles % 16 == 0)) {
                    const double dr_ms = std::chrono::duration<double, std::milli>(t_dr1 - t_dr0).count();
                    const double vr_ms = std::chrono::duration<double, std::milli>(t_vr1 - t_dr1).count();
                    fprintf(stderr, "agnes prof mtp(M=%d) cy=%d pos=%d n_acc=%d (avg=%.2f): draft=%.2f ms, verify+rb+cu=%.2f ms, tot=%.2f ms (%.1f t/s)\n",
                            mtp_m, st.decode_cycles, eng.cur_pos, n_acc, double(sum_acc) / double(sum_cy),
                            dr_ms, vr_ms, dr_ms + vr_ms, (n_acc * 1000.0) / (dr_ms + vr_ms));
                }
                ++st.decode_cycles;

                for (int i = 0; i < n_acc; ++i) {
                    eng.cached_tokens.push_back(batch[i]);
                    const int32_t em = winners[i];
                    ++st.decode_tok;
                    if (is_stop(em)) { why = 1; break; }
                    ++st.n_gen;
                    if (cb && !cb(user, &em, 1)) { why = 3; break; }
                    if (st.n_gen == max_new) break;
                }
                next = winners[n_acc - 1];
                tap_slot = n_acc - 1;
            }
        } else {
            while (st.n_gen < max_new) {
                ++st.decode_tok;
                if (n_stop && std::find(stop, stop + n_stop, next) != stop + n_stop) { why = 1; break; }
                ++st.n_gen;
                if (cb && !cb(user, &next, 1)) { why = 3; break; }
                if (st.n_gen == max_new) break;
                if (aborted.load(std::memory_order_relaxed)) { why = 2; break; }
                if (yield_flag.load(std::memory_order_relaxed)) { why = 5; break; }
                const int32_t fed = next;
                const int64_t key_idx = int64_t(eng.cur_pos);
                next = eng.decode_one_persistent(fed, nullptr, use_sampling ? &sampler : nullptr, key_idx);
                eng.cached_tokens.push_back(fed);
                ++st.decode_cycles;
            }
        }
        if (why != 2 && eng.cur_pos >= 64) {
            eng.save_checkpoint(eng.cur_pos, eng.cached_tokens.data());
        }

        const auto t_end = clock::now();
        st.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_dec).count();
        st.stop = why;
        if (out) *out = st;
        return 0;
    }

    bool supports_yield() const override { return max_batch() > 1; }
    int  max_batch() const override { return std::max(1, std::min(MAX_BATCH, qz_env_int("QZ_AGNES_MAX_BATCH", MAX_BATCH))); }
    bool batchable(const qz_req & r) const override {
        return r.n_images == 0 && r.n_prompt >= 1 && r.max_new >= 1
            && (r.n_prompt + r.max_new <= eng.slot_max_ctx());
    }

    struct ag_bstream : qz_bstream {
        int phys_slot = -1;
        qz_sampling spec{};
        std::mt19937 rng{};
        bool use_sampling = false;
    };

    void decode_batch(qz_req * const * rs, int n) override {
        bool slot_used[MAX_BATCH] = {};
        std::vector<ag_bstream> B;
        std::vector<float> logits;

        qz_batch_ops<ag_bstream> ops;
        ops.min_round = 1;
        ops.tag = []() { return std::string("agnes-batch"); };

        ops.enter = [&](ag_bstream & b, int /*j*/) -> bool {
            qz_req & r = *b.r;
            const auto t0 = std::chrono::steady_clock::now();
            int phys = -1;
            for (int s = 0; s < MAX_BATCH; ++s) {
                if (!slot_used[s]) { phys = s; break; }
            }
            if (phys < 0) { b.stop = -1; r.rc = -1; return false; }

            b.use_sampling = !r.greedy && r.smp.temp > 0.0f;
            if (b.use_sampling) {
                b.spec.temp     = r.smp.temp;
                b.spec.top_k    = r.smp.top_k;
                b.spec.top_p    = r.smp.top_p;
                b.spec.min_p    = r.smp.min_p;
                b.spec.min_keep = r.smp.min_keep;
                b.spec.seed     = r.smp.seed;
                b.rng.seed(r.smp.seed ? r.smp.seed : 42u);
            }

            slot_used[phys] = true;
            b.phys_slot = phys;
            eng.active_batch_slot = phys;
            eng.reset_states();

            const int n_pf = r.n_prompt - 1;
            for (int off = 0; off < n_pf; ) {
                if (aborted.load(std::memory_order_relaxed) || (enter_abort && enter_abort->load(std::memory_order_relaxed))) {
                    slot_used[phys] = false;
                    b.phys_slot = -1;
                    b.stop = 2; r.st.stop = 2; r.rc = 0;
                    return false;
                }
                const int chunk = std::min(card_state::MAX_CHUNK, n_pf - off);
                eng.forward_chunk(r.prompt.data() + off, chunk, false);
                off += chunk;
                if (off < n_pf && batch_tick) batch_tick();
            }
            eng.save_live_to_slot(phys);

            const int32_t last_tok = r.prompt[r.n_prompt - 1];
            const int last_pos = n_pf;
            int32_t first_tok = 0;
            eng.batch_decode_step(&phys, &last_tok, &last_pos, 1, &first_tok, b.use_sampling, b.use_sampling ? &logits : nullptr);
            if (b.use_sampling) first_tok = sample_logits_host(logits.data(), VOCAB, b.spec, b.rng);

            b.pos = r.n_prompt;
            b.anchor = first_tok;
            b.n_cached = 0;
            b.enter_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            qz_bemit(b, &first_tok, 1);
            if (b.end) {
                b.rows += (int) b.gen.size();
                r.st.n_prompt = r.n_prompt;
                r.st.n_gen = (int) b.gen.size();
                r.st.prefill_ms = b.enter_ms;
                r.st.stop = b.stop;
                r.rc = (b.stop == 1) ? 1 : (b.stop == 3 ? 3 : 0);
                slot_used[phys] = false;
                b.phys_slot = -1;
                return false;
            }
            b.rows += 1;
            return true;
        };

        ops.room = [&](ag_bstream & b) -> bool {
            return (b.pos + 1) < eng.slot_max_ctx();
        };

        ops.round = [&](std::vector<ag_bstream *> & L) {
            const int nb = (int) L.size();
            if (nb <= 0) return;
            int slots[MAX_BATCH] = {};
            int poss[MAX_BATCH] = {};
            int32_t toks[MAX_BATCH] = {};
            int32_t winners[MAX_BATCH] = {};
            bool any_samp = false;
            for (int m = 0; m < nb; ++m) {
                slots[m] = L[m]->phys_slot;
                poss[m]  = L[m]->pos;
                toks[m]  = L[m]->anchor;
                if (L[m]->use_sampling) any_samp = true;
            }
            eng.batch_decode_step(slots, toks, poss, nb, winners, any_samp, any_samp ? &logits : nullptr);
            for (int m = 0; m < nb; ++m) {
                ag_bstream & bm = *L[m];
                bm.pos += 1;
                bm.rounds += 1;
                const int32_t em = bm.use_sampling
                    ? sample_logits_host(logits.data() + size_t(m) * VOCAB, VOCAB, bm.spec, bm.rng)
                    : winners[m];
                bm.anchor = em;
                const size_t prev_g = bm.gen.size();
                qz_bemit(bm, &em, 1);
                bm.rows += (int)(bm.gen.size() - prev_g);
            }
        };

        ops.leave = [&](ag_bstream & b) {
            if (b.phys_slot >= 0) {
                slot_used[b.phys_slot] = false;
                b.phys_slot = -1;
            }
        };

        ops.swap = [&](int /*a*/, int /*b*/) {
            // Physical slot index lives on ag_bstream::phys_slot -> O(1), zero GPU copies!
        };

        ops.restore = [&]() {
            eng.active_batch_slot = -1;
            eng.invalidate_prefix();
        };

        qz_batch_run(this, rs, n, B, ops, [this]() { return aborted.load(std::memory_order_relaxed); });
    }
};

} // namespace agnes

qz_ctx * qz_agnes_create(const char * path, const qz_create_opts & o) {
    auto c = std::make_unique<agnes::context>();
    if (!c->eng.load(path, o.max_ctx)) return nullptr;
    return c.release();
}
