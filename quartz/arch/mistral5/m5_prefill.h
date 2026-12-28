// Layer-major prefill. Dense projections, GDP, MQA and routed experts span tokens.
#pragma once

// QZ_M5_GDP_MODE, QZ_M5_DSA_MODE and QZ_M5_MOE_MODE: the fast kernels, the
// reference (R1), or both with a comparison.
enum class prefill_mode { fast, r1, check };
static prefill_mode mode_of(const char * var) {
    const char * v = qz_env_str(var);
    if (!v || !strcmp(v, "fast")) return prefill_mode::fast;
    if (!strcmp(v, "r1")) return prefill_mode::r1;
    if (!strcmp(v, "check")) return prefill_mode::check;
    throw std::runtime_error(std::string(var) + " must be fast, r1 or check");
}

#include "m5_gemm.h"
#include "m5_gdp.h"
#include "m5_dsa.h"
#include "m5_mxfp4.h"
#include "m5_nextn.h"
#include "m5_sampling.h"

// Input IDs occupy the start of the idle assignment plan until the
// embedding kernel completes. Token and image rows are pinned host memory.
__global__ void prefill_embed(q8_matrix table, const int * ids, const float * images, activations * rows) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < D; j += blockDim.x) {
        const float x = prompt_embed(table, images, ids[t], j);
        for (int s = 0; s < HC; ++s) rows[t].streams[s*D+j] = x;
    }
}

using hc_vec = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ hc_vec hc_load(__amdgpu_buffer_rsrc_t r, int off) {
    return __builtin_bit_cast(hc_vec, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0, 0));
}

__device__ __forceinline__ void hc_store(__amdgpu_buffer_rsrc_t r, int off, hc_vec v) {
    using bits = unsigned __attribute__((ext_vector_type(4)));
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(bits, v), r, off, 0, 0);
}

// Four rows share a wave for the serial part of RMS. Lane r sums the
// rounded squares for row r, always in element order, across all phases.
template<int N>
__device__ __forceinline__ void rms_add(double & sum, const hc_vec * squares) {
    #pragma unroll 4
    for (int j = 0; j < N; ++j) {
        const hc_vec q = squares[j];
        sum += q.x;
        sum += q.y;
        sum += q.z;
        sum += q.w;
    }
}

// One wave per row for the HC mix, read, scaling, and optional fused Q8_0 pack.
// Hold the read vector in registers and pass only 512 squares per row through LDS.
// The pre-mixer MoE shortcut reads the same streams without updating them.
template<bool Shortcut = false, bool PackQ8 = false>
__global__ void __launch_bounds__(256, 3)
finish_sum_3072(activations * __restrict__ rows, exchange_row * x, incoming in, int rank,
                ref_hc hc, const float * __restrict__ read, const float * __restrict__ norm, float eps, bool tap, int m,
                int mp = 0, int8_t * __restrict__ pack_q = nullptr, float * __restrict__ pack_s = nullptr) {
    static_assert(order::cpu<order::cross_card, order::hc_write, order::hc_read, order::rms_sum>);
    static_assert(D == 3072 && HC == 3 && WAVE == 64);
    constexpr int phases = 6, n = D / (4 * phases);
    __shared__ hc_vec squares[4][n+1];
    __shared__ float scale[4];
    const int tid = threadIdx.x, r = tid / WAVE, lane = tid % WAVE;
    const int first = 4 * blockIdx.x, t = first + r;
    const bool valid = t < m;
    // Keep tail waves participating in every barrier. Their descriptors
    // have zero range, so they neither read nor write the first row.
    const int row = valid ? t : 0, bytes = valid ? D * 4 : 0;
    const auto part = m5_buf_rsrc(Shortcut ? nullptr : (const float *)x + size_t(row)*in.local_stride, bytes);
    const auto peer = m5_buf_rsrc(Shortcut ? nullptr : in.data + size_t(row) * in.stride, bytes);
    const auto streams = m5_buf_rsrc(rows[row].streams, HC * bytes);
    const auto out = m5_buf_rsrc(Shortcut ? rows[row].routed : rows[row].xn, bytes);
    const auto weight = m5_buf_rsrc(norm, D * 4);

    // Fetch the wave-uniform coefficients before the in-place stores.
    float mix_w[HC*HC], write_w[HC], read_w[HC];
    if constexpr (!Shortcut) {
        __builtin_memcpy(mix_w, hc.mix, sizeof(mix_w));
        __builtin_memcpy(write_w, hc.write, sizeof(write_w));
    }
    __builtin_memcpy(read_w, read, sizeof(read_w));
    hc_vec v[D / (4 * WAVE)];
    double sum = 0;
    #pragma unroll
    for (int ph = 0; ph < phases; ++ph) {
        #pragma unroll
        for (int i = 0; i < n / WAVE; ++i) {
            const int j = i * WAVE + lane, off = (ph * n + j) * 16;
            hc_vec update;
            if constexpr (!Shortcut) {
                const hc_vec a = hc_load(part, off), b = hc_load(peer, off);
                update = (rank & (QZ_NC/2)) ? b + a : a + b;
            }
            const hc_vec s0 = hc_load(streams, off);
            const hc_vec s1 = hc_load(streams, off + D*4);
            const hc_vec s2 = hc_load(streams, off + D*8);
            hc_vec value = {};
            if constexpr (Shortcut) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    value[k] = fmaf(read_w[0], s0[k], 0.f);
                    value[k] = fmaf(read_w[1], s1[k], value[k]);
                    value[k] = fmaf(read_w[2], s2[k], value[k]);
                }
            } else {
                if (tap && valid) __builtin_memcpy(x[row].update + off/4, &update, 16);
                #pragma unroll
                for (int s = 0; s < HC; ++s) {
                    hc_vec next;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float mix = fmaf(mix_w[s*HC], s0[k], 0.f);
                        mix = fmaf(mix_w[s*HC+1], s1[k], mix);
                        mix = fmaf(mix_w[s*HC+2], s2[k], mix);
                        next[k] = mix + write_w[s]*update[k];
                        value[k] = fmaf(read_w[s], next[k], value[k]);
                    }
                    hc_store(streams, off + s*D*4, next);
                }
            }
            v[ph * (n/WAVE) + i] = value;
            squares[r][j] = value * value;
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
        if (tid < 4) rms_add<n>(sum, squares[tid]);
        __syncthreads();
    }
    if (tid < 4) scale[tid] = 1.f / sqrtf(float(sum / D) + eps);
    __syncthreads();
    if constexpr (!PackQ8) {
        if (!valid) return;
        const float sc = scale[r];
        #pragma unroll
        for (int i = 0; i < D / (4 * WAVE); ++i) {
            const int off = (i * WAVE + lane) * 16;
            hc_store(out, off, (v[i] * sc) * hc_load(weight, off));
        }
    } else {
        if (t >= mp) return;
        const auto rQ  = m5_buf_rsrc(pack_q, uint32_t(size_t(D / 128) * mp * 128u));
        const auto rSc = m5_buf_rsrc(pack_s, uint32_t(size_t(D / 128) * mp * 16u));
        const float sc = valid ? scale[r] : 0.f;
        const int lane8 = lane & 7;
        #pragma unroll
        for (int i = 0; i < D / (4 * WAVE); ++i) {
            const int j4 = i * WAVE + lane;
            const int off = j4 * 16;
            const int g = j4 >> 3;
            const int blk = (g >> 2) * mp + t;
            const int sub = g & 3;
            if (valid) {
                const hc_vec y = (v[i] * sc) * hc_load(weight, off);
                hc_store(out, off, y);
                float mx = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
                mx = q8_max8(mx);
                if (!lane8)
                    __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(__half2float(__float2half_rn(mx_by127(mx)))),
                                                          rSc, unsigned((blk * 4 + sub) * 4), 0, 0);
                const float inv = (mx >= 0x1p-119f && mx < 0x1p126f) ? mx_inv127(mx) : (mx ? 127.f / mx : 0.f);
                const unsigned bits = (unsigned(int(nearbyintf(y[0] * inv))) & 255u)
                                    | ((unsigned(int(nearbyintf(y[1] * inv))) & 255u) << 8)
                                    | ((unsigned(int(nearbyintf(y[2] * inv))) & 255u) << 16)
                                    | ((unsigned(int(nearbyintf(y[3] * inv))) & 255u) << 24);
                __builtin_amdgcn_raw_buffer_store_b32(bits, rQ, unsigned(blk * 128 + sub * 32 + lane8 * 4), 0, 0);
            } else {
                if (!lane8) __builtin_amdgcn_raw_buffer_store_b32(0u, rSc, unsigned((blk * 4 + sub) * 4), 0, 0);
                __builtin_amdgcn_raw_buffer_store_b32(0u, rQ, unsigned(blk * 128 + sub * 32 + lane8 * 4), 0, 0);
            }
        }
    }
}

// Half a wave per latent row. All four rows fit in LDS at once.
// Optional fused Q8_0 pack of this card's LOCAL_LATENT slice for latent_up.
template<bool PackQ8 = false>
__global__ void __launch_bounds__(128, 3)
finish_latent(activations * rows, const exchange_row * x, incoming in, int rank,
              const float * norm, float eps, int m,
              int mp = 0, int8_t * __restrict__ pack_q = nullptr, float * __restrict__ pack_s = nullptr) {
    static_assert(order::cpu<order::cross_card, order::rms_sum>);
    constexpr int lanes = 32, n = LATENT / 4;
    static_assert(n % lanes == 0);
    __shared__ hc_vec squares[4][n+1];
    __shared__ float scale[4];
    const int tid = threadIdx.x, r = tid / lanes, lane = tid % lanes;
    const int first = blockIdx.x * 4, t = first + r;
    const bool valid = t < m;
    hc_vec v[n / lanes];
    if (valid) {
        #pragma unroll
        for (int i = 0; i < n / lanes; ++i) {
            const int j = i * lanes + lane;
            hc_vec a, b;
            __builtin_memcpy(&a, x[t].part + j*4, 16);
            __builtin_memcpy(&b, in.data + t*in.stride + j*4, 16);
            v[i] = (rank & (QZ_NC/2)) ? b + a : a + b;
            squares[r][j] = v[i] * v[i];
        }
    }
    __syncthreads();
    if (tid < 4 && first + tid < m) {
        double sum = 0;
        rms_add<n>(sum, squares[tid]);
        scale[tid] = 1.f / sqrtf(float(sum / LATENT) + eps);
    }
    __syncthreads();
    if constexpr (!PackQ8) {
        if (!valid) return;
        const float sc = scale[r];
        #pragma unroll
        for (int i = 0; i < n / lanes; ++i) {
            const int j = (i * lanes + lane) * 4;
            hc_vec w;
            __builtin_memcpy(&w, norm + j, 16);
            const hc_vec y = (v[i] * sc) * w;
            __builtin_memcpy(rows[t].latent + j, &y, 16);
        }
    } else {
        if (t >= mp) return;
        const float sc = valid ? scale[r] : 0.f;
        const int lane8 = lane & 7;
        const int g0 = rank * (LOCAL_LATENT >> 5);
        const int g1 = g0 + (LOCAL_LATENT >> 5);
        #pragma unroll
        for (int i = 0; i < n / lanes; ++i) {
            const int j4 = i * lanes + lane;
            const int j = j4 * 4;
            const int g = j4 >> 3;
            const bool in_slice = (g >= g0 && g < g1);
            if (valid) {
                hc_vec w;
                __builtin_memcpy(&w, norm + j, 16);
                const hc_vec y = (v[i] * sc) * w;
                __builtin_memcpy(rows[t].latent + j, &y, 16);
                if (in_slice) {
                    float mx = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
                    mx = q8_max8(mx);
                    const int gl = g - g0;
                    const int blk = (gl >> 2) * mp + t;
                    const int sub = gl & 3;
                    if (!lane8) pack_s[blk * 4 + sub] = __half2float(__float2half_rn(mx_by127(mx)));
                    const float inv = (mx >= 0x1p-119f && mx < 0x1p126f) ? mx_inv127(mx) : (mx ? 127.f / mx : 0.f);
                    const unsigned bits = (unsigned(int(nearbyintf(y[0] * inv))) & 255u)
                                        | ((unsigned(int(nearbyintf(y[1] * inv))) & 255u) << 8)
                                        | ((unsigned(int(nearbyintf(y[2] * inv))) & 255u) << 16)
                                        | ((unsigned(int(nearbyintf(y[3] * inv))) & 255u) << 24);
                    *(unsigned *)(pack_q + size_t(blk) * 128 + sub * 32 + lane8 * 4) = bits;
                }
            } else if (in_slice) {
                const int gl = g - g0;
                const int blk = (gl >> 2) * mp + t;
                const int sub = gl & 3;
                if (!lane8) pack_s[blk * 4 + sub] = 0.f;
                *(unsigned *)(pack_q + size_t(blk) * 128 + sub * 32 + lane8 * 4) = 0u;
            }
        }
    }
}

struct prefill_chunk {
    ref_engine & e;
    const std::atomic<bool> & aborted;
    int start, m;
    int skip = 0;     // unfinished WY rows, relative to the last decode boundary
    int mid = -1;     // stage the prefix before this chunk row
    bool stage = false; // also compute the prediction past the live P-1 snapshot
    bool last, dsa_tap, tap;
    std::vector<dense_panel> panels;
    const bool stages = qz_env_on("QZ_M5_PROFILE");
    double exchange_ms = 0, send_ms = 0;
    const prefill_mode gdp_mode = mode_of("QZ_M5_GDP_MODE");
    const prefill_mode experts = mode_of("QZ_M5_MOE_MODE");
    const bool fused = experts == prefill_mode::fast;
    const bool trace_moe = tap && !start && qz_env_on("QZ_M5_MOE_TAP");
    int moe_layers = 0;
    double core_ms = 0;
    const prefill_mode dsa = mode_of("QZ_M5_DSA_MODE");
    const bool overlap = m >= SMALL_CHUNK && fused && !stages && e.tap_dir.empty()
                      && qz_env_int("QZ_M5_PREFILL_OVERLAP", 1);
    bool packed_xn = false, packed_latent = false, packed_gdp = false;
    double dense_ms = 0, gdp_ms = 0, dsa_ms = 0;
    struct cancelled {};
    using clock = std::chrono::steady_clock;

    prefill_chunk(ref_engine & engine, const std::atomic<bool> & flag, int pos, int count, bool final, bool check)
        : e(engine), aborted(flag), start(pos), m(count), last(final),
          dsa_tap(last && !e.tap_dir.empty() && qz_env_on("QZ_M5_DSA_TAP")),
          tap(last && !e.tap_dir.empty() && !dsa_tap) {
        panels.reserve(QZ_NC);
        for (auto & k : e.card) panels.emplace_back(k, m, check);
        if (dsa_tap && dsa == prefill_mode::fast)
            throw std::runtime_error("DSA taps require check or r1 mode");
    }

    // Opt-in timing barriers measure the wall share of all cards together,
    // including packing. No validation or timing waits on the normal path.
    template<class F>
    void dense(F f) {
        if (stages) e.sync();
        const auto begin = stages ? clock::now() : clock::time_point{};
        for (int c = 0; c < QZ_NC; ++c) {
            e.card[c].on();
            f(panels[c], c);
        }
        if (stages) {
            e.sync();
            dense_ms += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
        }
    }

    bool can_peer_push(int width) const {
        return qz_link != QZ_LINK_HOST && m > 64 && m * width > SMALL_SUM
            && fused && !panels[0].check && !trace_moe;
    }

    void reduce(int i, bool ffn, int width, bool already_pushed = false) {
        if (stages) e.sync();
        const auto begin = stages ? clock::now() : clock::time_point{};
        incoming in[QZ_NC];
        e.link.send(m, width, in, 0, already_pushed);
        if (stages) {
            e.sync();
            send_ms += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
        }
        finish(i, ffn, width, in);
        if (stages) {
            e.sync();
            exchange_ms += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
        }
    }

    void finish(int i, bool ffn, int width, const incoming (&in)[QZ_NC]) {
        const bool do_pack = fused && !panels[0].check;
        const bool pack_lat = do_pack && width == LATENT;
        const auto & h = e.hp.layers[i];
        const int next = !ffn && (h.n_ff || h.n_ff_exp) ? i : i+1;
        const bool pack_xn = do_pack && width == D && next < NL && !(next == i && h.n_ff_exp > 0);
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            const auto & l = k.layers[i];
            if (!fused) {
                pair_add<<<m,256>>>(k.exchange, in[c], width, c);
            } else if (width == LATENT) {
                if (pack_lat) {
                    const auto & p = panels[c];
                    finish_latent<true><<<(p.mp+3)/4,128>>>(k.rows, k.exchange, in[c], c, l.routed_norm,
                                                            e.hp.rms_eps, m, p.mp, p.q, p.scales);
                } else {
                    finish_latent<false><<<(m+3)/4,128>>>(k.rows, k.exchange, in[c], c, l.routed_norm, e.hp.rms_eps, m);
                }
            } else {
                // A mixer without an FFN feeds the next mixer directly.
                // A shared or dense FFN reads this mixer's new streams.
                const auto & hc = ffn ? l.ffn : l.attn;
                const auto * dest = next == NL ? nullptr : next == i ? &l.ffn : &k.layers[next].attn;
                if (pack_xn) {
                    const auto & p = panels[c];
                    finish_sum_3072<false, true><<<(p.mp+3)/4,256>>>(
                        k.rows, k.exchange, in[c], c, hc,
                        dest ? dest->read : k.head_read, dest ? dest->norm : k.head_norm,
                        e.hp.rms_eps, trace_moe && ffn, m, p.mp, p.q, p.scales);
                } else {
                    finish_sum_3072<false, false><<<(m+3)/4,256>>>(
                        k.rows, k.exchange, in[c], c, hc,
                        dest ? dest->read : k.head_read, dest ? dest->norm : k.head_norm,
                        e.hp.rms_eps, trace_moe && ffn, m);
                }
            }
        }
        packed_latent = pack_lat;
        packed_xn = pack_xn;
    }

    // Both mixer out and FFN down produce a D-wide partial. Only the
    // latter adds a routed branch, before either card sends its rows.
    void output(int i, bool ffn) {
        const bool moe = ffn && e.hp.layers[i].n_ff_exp;
        auto matrix = [&](int c) {
            const auto & l = e.card[c].layers[i];
            return ffn ? l.down : l.out;
        };
        const bool tiled = m > 64 && matrix(0).cols % 128 == 0 && !panels[0].check;
        if (overlap && tiled) {
            incoming in[QZ_NC];
            e.link.pipeline(m, in, [&](int c, hipStream_t stream, int first, int count, float * dst) {
                auto & p = panels[c];
                if (moe) p.project_tiles<true>(matrix(c), dst, D, first, count, stream, p.k.rows[first].latent_part);
                else p.project_tiles<false>(matrix(c), dst, D, first, count, stream);
            });
            finish(i, ffn, D, in);
            return;
        }
        const bool push = tiled && can_peer_push(D);
        if (push) e.link.barrier(e.link.available);
        dense([&](dense_panel & p, int c) {
            float * peer = push ? e.link.landing(c^1).data : nullptr;
            if (moe && tiled)
                p.project_tiles<true>(matrix(c), p.k.exchange->part, XLD, 0, m, nullptr, p.k.rows->latent_part, peer);
            else {
                p.project(i, ffn ? "ffn_down" : "out", matrix(c), p.k.exchange->part, XLD, 0, peer);
                if (moe) moe_join<<<m, 256>>>(p.k.rows, p.k.exchange);
            }
        });
        if (tap && !ffn && e.hp.layers[i].recurrent()) e.mixer_taps(0, i, start + m-1);
        reduce(i, ffn, D, push);
        if (!fused) for (auto & k : e.card) {
            k.on();
            const auto & hc = ffn ? k.layers[i].ffn : k.layers[i].attn;
            ref_write<<<m,256>>>(k.rows->streams, hc.mix, hc.write, k.exchange->update, LD, XLD);
        }
    }

    // The first mixer reads the embedding. All subsequent reads are
    // produced by finish_sum, except on the unfused diagnostic path.
    void read_norm(int i, bool ffn) {
        for (auto & k : e.card) {
            k.on();
            const auto * hc = i == NL ? nullptr : ffn ? &k.layers[i].ffn : &k.layers[i].attn;
            auto * b = k.rows;
            ref_read<<<m,256>>>(b->streams, hc ? hc->read : k.head_read, b->read, LD);
            ref_norm<<<dim3(1,m),WAVE>>>(b->read, b->xn, D, e.hp.rms_eps, hc ? hc->norm : k.head_norm, LD, LD);
        }
    }

    // Full block inputs/outputs for the short, single-chunk CPU replay.
    void gdp_tap(int i, const char * name, bool heads = false) {
        if (!tap || start || !qz_env_on("QZ_M5_GDP_TAP")) return;
        const int width = heads ? VO : HC*D, stride = heads ? QZ_NC*VO : width;
        std::vector<float> data(m*stride);
        for (int c = 0; c < (heads ? QZ_NC : 1); ++c) {
            auto & k = e.card[c];
            k.on();
            ref_check(hipMemcpy2D(data.data()+c*width, stride*sizeof(float),
                      heads ? k.rows->output : k.rows->streams, sizeof(activations),
                      width*sizeof(float), m, hipMemcpyDeviceToHost), "GDP replay rows");
        }
        e.save(0, i, name, data);
    }

    void recurrent(int i) {
        for (auto & k : e.card) {
            k.on();
            const auto & l = k.layers[i];
            if (skip) ref_check(hipMemcpyAsync(k.gdp_rows, l.pending->rows, skip*sizeof(*k.gdp_rows),
                                                hipMemcpyDeviceToDevice), "resume WY group");
            // A diagnostic snapshot is the state as if prefill ended one
            // token earlier. It never alters the live state or pending rows.
            if (tap) fast_gdp(k, gdp_snapshot(k, l), e.hp, m-1, skip, true);
        }
        if (tap) e.recurrent_taps(0, i, true, true);
        const int saved = m+skip-int(stage);
        const int tail = saved%WY;
        const bool need_gdp_rows_after = (mid >= 0) || ((!last || stage) && tail);
        const bool pack_gdp = (gdp_mode == prefill_mode::fast) && !panels[0].check && !need_gdp_rows_after;
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            const auto & l = k.layers[i];
            if (gdp_mode == prefill_mode::r1) ref_gdp_chunk(k, l, e.hp, m, skip, last, mid);
            else {
                if (gdp_mode == prefill_mode::check) gdp_snapshot(k, l);
                if (pack_gdp) fast_gdp(k, l, e.hp, m, skip, last, stage, mid, panels[c].mp, panels[c].q, panels[c].scales);
                else          fast_gdp(k, l, e.hp, m, skip, last, stage, mid);
            }
            // The layer scratch starts with any rows carried in from a
            // previous chunk. Preserve just the checkpoint group's prefix
            // before the output projection reuses this storage.
            if (mid >= 0) {
                const int past = skip+mid, count = past%WY;
                if (count) ref_check(hipMemcpyAsync(k.mid_tails[l.pending-k.tails].rows, k.gdp_rows+(past-count),
                                                     count*sizeof(*k.gdp_rows), hipMemcpyDeviceToDevice), "stage WY group");
            }
            if ((!last || stage) && tail)
                ref_check(hipMemcpyAsync(l.pending->rows, k.gdp_rows+(saved-tail), tail*sizeof(*k.gdp_rows),
                                         hipMemcpyDeviceToDevice), "save WY group");
        }
        packed_gdp = pack_gdp;
        if (gdp_mode == prefill_mode::check) {
            for (int c = 0; c < QZ_NC; ++c) {
                auto & k = e.card[c];
                k.on();
                auto l = k.layers[i];
                l.state = k.gdp_snapshot;
                l.history = l.state+NS;
                gdp_copy_outputs<<<dim3(HEADS,m), V>>>(k.rows, false);
                ref_gdp_chunk(k, l, e.hp, m, skip, last);
                int * status = k.rows->ids; // before the router runs
                ref_check(hipMemsetAsync(status, 0x7f, sizeof(int)), "GDP check reset");
                gdp_compare<<<(m*VO+NS+NH+255)/256, 256>>>(k.rows, m, k.layers[i].state,
                                                           k.layers[i].history, l.state, status);
                int error;
                ref_check(hipMemcpy(&error, status, sizeof(int), hipMemcpyDeviceToHost), "GDP check");
                if (error != 0x7f7f7f7f)
                    throw std::runtime_error("GDP mismatch card " + std::to_string(c) + " block " +
                        std::to_string(i) + " output/state/history index " + std::to_string(error));
            }
            for (auto & k : e.card) {
                k.on();
                gdp_copy_outputs<<<dim3(HEADS,m), V>>>(k.rows, true);
            }
        }
        gdp_tap(i, "gdp_heads", true);
    }

    void attention(int i) {
        for (auto & k : e.card) {
            k.on();
            dsa_cache(k, k.layers[i], start, m, e.hp.ln_eps, dsa);
        }
        const bool batch_sparse = (dsa == prefill_mode::fast && !dsa_tap && !tap);
        const bool split_sparse = batch_sparse && qz_link != QZ_LINK_HOST;
        // The inbox overlays other stages of the peer. Hold the first push
        // until it is idle, and join after both cards have delivered.
        // The fast path swaps once per chunk, diagnostics once per tile.
        const bool whole = dsa == prefill_mode::fast && !dsa_tap && !tap;
        auto peer = [&](const engine_card & k) -> float * {
            if (KV_NC == 1) return nullptr;
            const int c = k.rank^1;
            return qz_link == QZ_LINK_HOST ? (float *)(e.link.inbox[c]+1) : e.card[c].kv_inbox;
        };
        auto open = [&] { if (KV_NC > 1) e.link.barrier(e.link.available); };
        auto join = [&](int first, int n, bool online = false) {
            if (KV_NC == 1) return;
            e.link.barrier(e.link.delivered);
            // The second hop lands behind the chunk's first one.
            const size_t row = size_t(first)*kv_out::stride, second = size_t(m)*kv_out::stride + size_t(first)*PART;
            if (KV_NC == 4) e.link.barrier(e.link.available, 2);
            for (auto & k : e.card) {
                k.on();
                const float * in = qz_link == QZ_LINK_HOST ? (const float *)(e.link.inbox[k.rank]+1) : k.kv_inbox;
                float * next = KV_NC == 4 ? e.card[k.rank^2].kv_inbox + second : nullptr;
                dsa_join<1><<<n, HD>>>(k.rows+first, k.kv_part + row, in + row, next, k.rank, online);
            }
            if constexpr (KV_NC == 4) {
                e.link.barrier(e.link.delivered, 2);
                for (auto & k : e.card) {
                    k.on();
                    dsa_join<2><<<n, HD>>>(k.rows+first, k.kv_part + row, k.kv_inbox + second, nullptr, k.rank, online);
                }
            }
        };
        if (whole) open();
        for (int first = 0; first < m;) {
            if (aborted) throw cancelled{};
            const int n = dsa_tile(start+first, m-first, batch_sparse, split_sparse);
            if (split_sparse && start+first >= P1_SPLIT_MIN && n >= QZ_NC) {
                // Each card selects for its share of the rows, then sends all it has to one peer per hop.
                auto cut = [&](int c) {
                    return c == QZ_NC ? n : n >= 32*QZ_NC ? (n*c/QZ_NC + 31) & ~31 : n*c/QZ_NC;
                };
                // Parts of earlier tiles wait for the chunk's join. The first tile has none.
                const size_t floats = first ? e.card[0].dsa_floats_part : e.card[0].dsa_floats_inbox;
                for (int c = 0; c < QZ_NC; ++c) {
                    auto & k = e.card[c];
                    k.on();
                    dsa_index_slice(k, k.layers[i].cache, first, start+first, cut(c), cut(c+1)-cut(c), floats, true);
                }
                for (int hop = 1; hop < QZ_NC; hop *= 2) {
                    e.link.barrier(e.link.available, hop);
                    for (int c = 0; c < QZ_NC; ++c) {
                        const int lo = c & ~(hop-1), at = cut(lo), rows = cut(lo+hop)-at;
                        e.card[c].on();
                        dsa_push_ids<<<rows, 256>>>(e.card[c].dsa_ids + size_t(at)*INDEX_K,
                                                    e.card[c^hop].dsa_ids + size_t(at)*INDEX_K, rows, c, hop);
                    }
                    e.link.barrier(e.link.delivered, hop);
                }
                for (auto & k : e.card) {
                    k.on();
                    dsa_attend(k, k.layers[i].cache, first, start+first, n, peer(k));
                }
                first += n;
                continue;
            }
            if (dsa != prefill_mode::r1) {
                if (!whole) open();
                for (auto & k : e.card) {
                    k.on();
                    dsa_run(k, k.layers[i].cache, first, start+first, n, peer(k),
                            whole ? k.dsa_floats_part : DSA_FLOATS, whole);
                }
                if (!whole) join(first, n);
            }
            if (dsa != prefill_mode::fast) {
                const bool check = dsa == prefill_mode::check;
                open();
                for (auto & k : e.card) {
                    k.on();
                    dsa_reference(k, k.layers[i].cache, first, start+first, n, check, dsa_tap, peer(k));
                }
                join(first, n, check);
            }
            if (dsa_tap) e.mqa_taps(i, start, first, n, dsa == prefill_mode::check);
            else if (tap && first+n == m) {
                // The standard taps contain only the last query.
                e.mixer_taps(0, i, start+m-1, n-1, start+m);
            }
            first += n;
        }
        if (whole) join(0, m);
        if (dsa == prefill_mode::check) for (auto & k : e.card) {
            k.on();
            dsa_heads_check<<<dim3(LOCAL_Q, m), HD>>>(k.rows, k.rows->ids);
            int errors[4];
            ref_check(hipMemcpy(errors, k.rows->ids, sizeof(errors), hipMemcpyDeviceToHost), "DSA checks");
            const char * names[] = {"cache", "scores", "IDs", "heads"};
            for (int a = 0; a < 4; ++a) if (errors[a] != 0x7f7f7f7f)
                throw std::runtime_error(std::string("DSA mismatch ") + names[a] + " card " + std::to_string(k.dev)
                    + " layer " + std::to_string(i) + " row " + std::to_string(start+errors[a]));
        }
    }

    // The router reads the pre-mixer residual. In check mode keep the
    // single-wave answer in latent_part until the start of routed().
    void shortcut(int i) {
        if (trace_moe) moe_tap(i, "moe_before", e.card[0].rows->streams, HC*D);
        if (experts != prefill_mode::fast) for (auto & k : e.card) {
            k.on();
            const auto & l = k.layers[i];
            auto * b = k.rows;
            ref_read<<<m, WAVE>>>(b->streams, l.shortcut, b->read, LD);
            float * dst = experts == prefill_mode::check ? b->latent_part : b->routed;
            ref_norm<<<dim3(1,m), WAVE>>>(b->read, dst, D, e.hp.rms_eps, l.pre_exp_norm, LD, LD);
        }
        if (experts != prefill_mode::r1) for (auto & k : e.card) {
            k.on();
            const auto & l = k.layers[i];
            finish_sum_3072<true><<<(m+3)/4,256>>>(k.rows, nullptr, {}, 0, {}, l.shortcut,
                                                      l.pre_exp_norm, e.hp.rms_eps, false, m);
        }
    }

    void mixer(int i) {
        const bool gdp = e.hp.layers[i].recurrent();
        // During validation also exercise the normally skipped dense-prefix
        // index projections. They cannot affect the dense attention mask.
        const bool index = !gdp && (start + m > INDEX_K || panels[0].check);
        if (!i || !fused) read_norm(i, false);
        const bool have_xn = packed_xn;
        packed_xn = false;
        dense([&](dense_panel & p, int) {
            const auto & l = p.k.layers[i];
            auto * b = p.k.rows;
            if (!have_xn) p.pack(b->xn, D);
            if (gdp) {
                const dense_panel::multi_spec specs[6] = {
                    {"q", l.q, b->qkv, LD},
                    {"k", l.k, b->qkv + Q, LD},
                    {"v", l.v, b->qkv + QK, LD},
                    {"gate", l.gate, b->gate, LD},
                    {"beta", l.beta, b->beta, LD},
                    {"alpha", l.alpha, b->alpha, LD},
                };
                p.project_multi(i, specs, 6);
            } else {
                const dense_panel::multi_spec specs[4] = {
                    {"q", l.q, b->query, LD},
                    {"k", l.k, b->key, LD},
                    {"v", l.v, b->value, LD},
                    {"index_k", l.index_k, b->index_key, LD},
                };
                p.project_multi(i, specs, 4);
                if (index) {
                    if (!p.check) {
                        p.pack_layer_norm(b->xn, e.hp.ln_eps, l.q_norm, l.q_bias);
                    } else {
                        ref_layer_norm<<<m, WAVE>>>(b->xn, b->read, D, e.hp.ln_eps, l.q_norm, l.q_bias, LD);
                        p.pack(b->read, D);
                    }
                    p.project(i, "index_q", l.index_q, b->index_query);
                    index_weight_gemm<<<(m + 15) / 16, 256>>>(
                        l.index_proj, b->xn, b->index_weight, 1.f/sqrtf(float(IDX_DIM * IDX_HEADS)), m);
                    if (p.check) {
                        int * mismatch = p.record(i, "index_weight", IDX_HEADS);
                        ref_f32_project<order::index_proj><<<dim3(IDX_HEADS, m), 32>>>(
                            l.index_proj, b->xn, b->index_weight, 1.f/sqrtf(float(IDX_DIM * IDX_HEADS)), LD, mismatch);
                    }
                }
            }
        });
        if (stages) e.sync();
        const auto begin = stages ? clock::now() : clock::time_point{};
        if (gdp) recurrent(i);
        else attention(i);
        if (stages) {
            e.sync();
            (gdp ? gdp_ms : dsa_ms) += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
        }
        const bool have_out_pack = gdp && packed_gdp;
        packed_gdp = false;
        if (!have_out_pack) {
            dense([&](dense_panel & p, int) {
                const auto & l = p.k.layers[i];
                p.pack(gdp ? p.k.rows->output : p.k.rows->heads, l.out.cols);
            });
        }
        output(i, false);
    }

    // The exchange still belongs to reduce(). Only local producers and
    // consumers change shape. Diagnostics run in stream order before reuse.
    void moe_compare(moe_stage stage, bool save) {
        if (experts != prefill_mode::check) return;
        for (auto & k : e.card) {
            k.on();
            int * error = k.moe_errors;
            if (stage == moe_stage::input)
                ref_check(hipMemsetAsync(error, 0x7f, 10*sizeof(int)), "reset MoE checks");
            moe_check<<<m, 256>>>(k.snapshots, k.rows, k.exchange, stage, save, error);
        }
    }

    void moe_results(int i) {
        const char * names[] = {"latent_down", "IDs", "normalized weights", "scaled weights", "partial",
                                "reduced", "normalized latent", "update", "residual", "shortcut"};
        for (auto & k : e.card) {
            k.on();
            int errors[10];
            ref_check(hipMemcpy(errors, k.moe_errors, sizeof(errors), hipMemcpyDeviceToHost), "MoE checks");
            for (int j = 0; j < 10; ++j) if (errors[j] != 0x7f7f7f7f)
                throw std::runtime_error(std::string("MoE mismatch ") + names[j] + " card " + std::to_string(k.dev)
                    + " layer " + std::to_string(i) + " row " + std::to_string(start+errors[j]));
        }
    }

    template<class T>
    void moe_tap(int i, const char * name, T * src, int width, size_t stride = sizeof(activations)) {
        std::vector<T> data(m*width);
        e.card[0].on();
        ref_check(hipMemcpy2D(data.data(), width*sizeof(T), src, stride, width*sizeof(T), m,
                              hipMemcpyDeviceToHost), "MoE replay rows");
        e.save(0, i, name, data);
    }

    void routed(int i) {
        auto * b = e.card[0].rows;
        if (trace_moe) {
            moe_tap(i, "moe_in", b->streams, HC*D);
            moe_tap(i, "moe_shortcut", b->routed, D);
        }
        if (experts == prefill_mode::check) {
            moe_compare(moe_stage::input, true);
            ffn(i, true, false);
        }
        ffn(i, true, experts != prefill_mode::r1);
        if (experts == prefill_mode::check) moe_results(i);
        if (trace_moe) {
            moe_tap(i, "moe_ids", b->ids, USED);
            moe_tap(i, "moe_norm", b->norm_weight, USED);
            moe_tap(i, "moe_scaled", b->scaled_weight, USED);
            moe_tap(i, "moe_latent", b->latent, LATENT);
            moe_tap(i, "moe_update", e.card[0].exchange->update, D, sizeof(exchange_row));
            moe_tap(i, "moe_out", b->streams, HC*D);
        }
        ++moe_layers;
    }

    void ffn(int i, bool moe, bool fast) {
        if (moe) {
            dense([&](dense_panel & p, int) {
                p.router(i, p.k.layers[i]);
                p.pack(p.k.rows->routed, D);
                p.project(i, "latent_down", p.k.layers[i].latent_down, p.k.rows->latent);
            });
            if (trace_moe && (fast || experts == prefill_mode::r1))
                moe_tap(i, "moe_projected", e.card[0].rows->latent, LATENT);
            moe_compare(moe_stage::projection, !fast);
            if (stages) e.sync();
            const auto begin = stages ? clock::now() : clock::time_point{};
            const bool push_lat = fast && can_peer_push(LATENT) && m > MOE_SMALL;
            if (fast) {
                for (int c = 0; c < QZ_NC; ++c) {
                    auto & k = e.card[c];
                    k.on();
                    fast_moe(k, i, e.hp.expert_scale, m, !push_lat);
                }
                if (push_lat) {
                    e.link.barrier(e.link.available);
                    for (int c = 0; c < QZ_NC; ++c) {
                        auto & k = e.card[c];
                        k.on();
                        moe_weighted<<<m, 192>>>(k.rows, k.exchange, e.link.landing(c^1).data);
                    }
                }
            } else {
                e.reference_experts(i, m, experts == prefill_mode::check, aborted);
                if (aborted) throw cancelled{};
            }
            if (stages) {
                e.sync();
                core_ms += std::chrono::duration<double, std::milli>(clock::now()-begin).count();
            }
            moe_compare(moe_stage::partial, !fast);
            reduce(i, false, LATENT, push_lat);
            moe_compare(moe_stage::reduced, !fast);
            if (tap && (fast || experts == prefill_mode::r1)) e.router_taps(0, i);
        }
        if (!fused) {
            if (moe) for (auto & k : e.card) {
                k.on();
                ref_norm<<<dim3(1,m), WAVE>>>(k.exchange->update, k.rows->latent, LATENT, e.hp.rms_eps,
                                               k.layers[i].routed_norm, XLD, LD);
            }
            read_norm(i, true);
        }
        const bool have_lat = packed_latent;
        const bool have_xn = packed_xn && !moe;
        packed_latent = false;
        packed_xn = false;
        dense([&](dense_panel & p, int c) {
            const auto & l = p.k.layers[i];
            auto * b = p.k.rows;
            if (moe) {
                if (!have_lat) p.pack(b->latent + c * (LOCAL_LATENT), LOCAL_LATENT);
                p.project(i, "latent_up", l.latent_up, b->latent_part);
            }
            if (!have_xn) p.pack(b->xn, D);
            p.project(i, "ffn_up", l.up, b->ff);
            if (p.check) ref_dense_activation<<<dim3(1,m), 256>>>(b->ff, l.up.rows, LD);
        });
        dense([&](dense_panel & p, int) {
            const auto & l = p.k.layers[i];
            if (!p.check) p.pack_act(p.k.rows->ff, l.down.cols);
            else p.pack(p.k.rows->ff, l.down.cols);
        });
        output(i, true);
        if (moe) moe_compare(moe_stage::output, !fast);
    }

    int head(sampling * draws) {
        if (!fused) read_norm(NL, false);
        // Only the last prompt position emits logits. Keep projecting
        // all rows in the opt-in dense panel comparison.
        if (panels[0].check) dense([&](dense_panel & p, int) {
            constexpr int tile = 8192;
            static_assert(LOCAL_VOCAB % tile == 0 && tile <= USED * LOCAL_EXP);
            auto & k = p.k;
            p.pack(k.rows->xn, D);
            for (int off = 0; off < LOCAL_VOCAB; off += tile) {
                q8_matrix w{k.head.values + off*D, k.head.scales + off*(D/32), tile, D};
                p.project(NL, "head", w, k.rows->expert, LD, off);
                if (last) ref_check(hipMemcpyAsync(k.logits + off, k.b->expert, tile*sizeof(float),
                                                  hipMemcpyDeviceToDevice), "last head row");
            }
        });
        if (!last) return -1;
        for (int c = 0; c < QZ_NC; ++c) {
            auto & k = e.card[c];
            k.on();
            if (!panels[c].check) {
                k.quantize(k.b->xn, D);
                k.project(k.head, k.logits);
            }
            if (!draws || !e.tap_dir.empty())
                ref_argmax<<<1, WAVE>>>(k.logits, c * LOCAL_VOCAB, &k.winner->local);
        }
        if (!draws) return e.merge_head(0);
        if (!e.tap_dir.empty()) e.merge_head(0); // retain the diagnostic logit tap
        const int id = draws->pick(e, start+m);
        for (int c = 0; c < QZ_NC; ++c) { e.card[c].on(); e.link.check(c); }
        return id;
    }

    int run(const int32_t * prompt, sampling * draws = nullptr) {
        const auto begin = clock::now();
        for (auto & k : e.card) {
            k.on();
            k.b = k.rows + m-1;
            k.x = k.exchange + m-1;
            ref_check(hipMemcpyAsync(k.plan.slot, prompt, m*sizeof(int), hipMemcpyHostToDevice), "prompt IDs");
            prefill_embed<<<m,256>>>(k.embedding, k.plan.slot, e.images, k.rows);
        }
        for (int i = 0; i < NL; ++i) {
            if (aborted) throw cancelled{};
            if (tap) e.replicated(0, i, "l_in", [](auto & k) { return k.b->streams; }, HC*D);
            const bool trace = dsa_tap && !e.hp.layers[i].recurrent();
            if (trace) e.mqa_stream_taps(i, m, false);
            if (e.hp.layers[i].recurrent()) gdp_tap(i, "gdp_in");
            const auto & l = e.hp.layers[i];
            if (l.n_ff_exp) shortcut(i);
            mixer(i);
            if (l.n_ff_exp) routed(i);
            else if (l.n_ff) ffn(i, false, false);
            if (trace) e.mqa_stream_taps(i, m, true);
            if (l.recurrent()) gdp_tap(i, "gdp_out");
            if (tap) e.replicated(0, i, "l_out", [](auto & k) { return k.b->streams; }, HC*D);
        }
        if (dsa == prefill_mode::check)
            fprintf(stderr, "mistral5: MQA %d blocks/card start=%d rows=%d sparse=%d heads, FP16 caches, scores and ordered IDs bit-exact vs R1\n",
                    MQA_LAYERS, start, m, std::min(m, std::max(0, start+m-INDEX_K)));
        if (experts == prefill_mode::check)
            fprintf(stderr, "mistral5: %d MoE layers/card x %d rows, IDs, weights, latents, updates and residuals bit-exact vs R1\n",
                    moe_layers, m);
        int next = head(draws);
        if (e.mtp) seed_nextn(e, prompt, start, m, stage, mid);
        if (stages) {
            e.sync();
            const double total = std::chrono::duration<double, std::milli>(clock::now()-begin).count();
            fprintf(stderr, "mistral5: rows=%d visible=%d ms dense=%.3f GDP=%.3f MQA=%.3f MoE=%.3f exchange=%.3f "
                    "(push=%.3f finish=%.3f) other=%.3f total=%.3f\n", m, start+m, dense_ms, gdp_ms, dsa_ms,
                    core_ms, exchange_ms, send_ms, exchange_ms-send_ms,
                    total-dense_ms-gdp_ms-dsa_ms-core_ms-exchange_ms, total);
        }
        if (gdp_mode == prefill_mode::check)
            fprintf(stderr, "mistral5: %d GDP blocks/card, %d outputs + %d state + %d history per card bit-exact vs R1 chunk\n",
                    GDP_LAYERS, m*VO*GDP_LAYERS, NS*GDP_LAYERS, NH*GDP_LAYERS);
        for (auto & p : panels) p.finish_checks();
        return next;
    }
};

static int prefill(ref_engine & e, const int32_t * prompt, int n,
                   const std::atomic<bool> & aborted, qz_stats & st, sampling * draws = nullptr) {
    const int chunk = e.chunk_limit;
    e.reset();
    const bool check = qz_env_on("QZ_M5_GEMM_CHECK");
    int next = -1;
    try {
        for (int start = 0; start < n; start += chunk) {
            const int m = std::min(chunk, n-start);
            ++st.prefill_cycles;
            prefill_chunk work(e, aborted, start, m, start+m == n, check);
            work.skip = start%WY;
            next = work.run(prompt + start, draws);
        }
    } catch (const prefill_chunk::cancelled &) {
        e.sync();  // drain both readers before the next request can reset or reuse any slot
        return -1;
    }
    return next;
}
