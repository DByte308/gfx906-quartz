// CPU graph shared by the block replay and the independent run from IDs.
// P0 llama.cpp 574eca8. No Quartz loaders, weights or kernels.
#pragma once

#include "../../quartz/arch/mistral5/m5_order.h"
#include <ggml.h>
#include <ggml-cpu.h>
#include <gguf.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "llamafile/sgemm.h"
#include "tiled/tiled.h"

// The P0 shared library dispatches batches to different accumulation
// trees. Decline those three optional paths in this executable only
// (-rdynamic) so ggml uses its one-token vec_dot and quantization code.
// The headers above check these hooks against the pinned CPU build.
extern "C" bool llamafile_sgemm(const ggml_compute_params *, int64_t, int64_t, int64_t,
                                const void *, int64_t, const void *, int64_t, void *, int64_t,
                                int, int, int) { return false; }
extern "C" bool ggml_compute_forward_mul_mat_tiled(const ggml_compute_params *, ggml_tensor *) {
    return false;
}
extern "C" bool ggml_compute_forward_mul_mat_id_tiled(const ggml_compute_params *, ggml_tensor *,
                                                      int64_t, int64_t, const int32_t *, char *) {
    return false;
}

namespace cpu_tp2 {
namespace order = m5::order;
using std::string;
using std::to_string;
using std::vector;
using tensor = ggml_tensor;
using context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
constexpr int D = 3072, H = 24, K = 128, V = 64, R = 3, C = H * ((1 + R) * K + R * V);
constexpr int HD = 256, HQ = 16, USED = 10;
constexpr int IDX_DIM = 128, IDX_HEADS = 4, TOP_K = 2048;
struct mismatch : std::runtime_error { using std::runtime_error::runtime_error; };

// Use the original, unsliced GGUF. Only the arithmetic policy is shared with R1.
struct model {
    context weights{nullptr, ggml_free};
    void * base;
    size_t size;

    explicit model(const char * path) : size(std::filesystem::file_size(path)) {
        ggml_context * meta = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file(path, {true, &meta}), gguf_free);
        weights.reset(meta);
        if (!file || !meta) throw std::runtime_error("cannot read GGUF metadata");
        const auto * output = ggml_get_tensor(meta, "output.weight");
        if (!output || output->ne[0] != D || output->ne[1] != 262144 || output->type != GGML_TYPE_Q8_0)
            throw std::runtime_error("expected the P0 NemoChonk GGUF");
        const int fd = open(path, O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open GGUF");
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("cannot map GGUF");
        auto * g = file.get();
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            auto * w = ggml_get_tensor(meta, gguf_get_tensor_name(g, i));
            const size_t offset = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i);
            if (!w || offset > size || ggml_nbytes(w) > size - offset) {
                munmap(base, size);
                throw std::runtime_error("bad GGUF tensor");
            }
            w->data = static_cast<char *>(base) + offset;
        }
    }
    ~model() { munmap(base, size); }
};

// GGML quantizes activations. Reproduce both projection families
// directly on the original GGUF blocks.
// Respect the parent row strides of split views on both operands.
struct q8_block { ggml_fp16_t d; int8_t q[32]; };
static_assert(sizeof(q8_block) == 34);

// Store the prompt length with the graph. A single graph can contain
// a prompt and a decode tail, and the indexer operates on a subview.
inline int * prompt_count(ggml_context * ctx, int n) {
    auto * p = static_cast<int *>(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1)->data);
    *p = n;
    return p;
}

inline float lane_sum(float * partial, int width) {
    for (int half = width/2; half; half /= 2)
        for (int i = 0; i < half; ++i) partial[i] += partial[i+half];
    return partial[0];
}

inline void ordered_q8(tensor * dst, int ith, int nth, void * data) {
    const int prefill = *static_cast<int *>(data);
    auto * w = dst->src[0];
    auto * x = dst->src[1];
    const int k = w->ne[0], n = w->ne[1];
    auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    vector<q8_block> a(k / 32);
    // Partition whole tokens when possible, otherwise share the output rows.
    const bool share = dst->ne[1] < nth;
    for (int t = share ? 0 : ith; t < dst->ne[1]; t += share ? 1 : nth) {
        quantize((const float *) ((const char *) x->data + t * x->nb[1]), a.data(), k);
        auto * y = ggml_get_data_f32(dst) + t*n;
        for (int i = share ? ith : 0; i < n; i += share ? nth : 1) {
            const auto * row = (const q8_block *) ((const char *) w->data + i * w->nb[1]);
            float part[64] = {};
            const int width = t < prefill ? 1 : order::lanes(order::dense_decode);
            for (int b = 0; b < k / 32; ++b) {
                int dot = 0;
                for (int u = 0; u < 32; ++u) dot += int(row[b].q[u])*int(a[b].q[u]);
                const float sw = ggml_fp16_to_fp32(row[b].d), sx = ggml_fp16_to_fp32(a[b].d);
                if (t < prefill) part[0] = std::fma(float(dot), sw*sx, part[0]);
                else part[b%width] += (float(dot)*sw)*sx;
            }
            y[i] = lane_sum(part, width);
        }
    }
}

template<order::kind O = order::dense>
inline tensor * project_mm(ggml_context * ctx, tensor * w, tensor * x, int prefill) {
    if constexpr (order::cpu<O>) return ggml_mul_mat(ctx, w, x);
    else {
        static_assert(O == order::kind::block32_fma);
        if (w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || w->ne[0] != x->ne[0] ||
            w->ne[0] % 32 || !ggml_is_matrix(w) || !ggml_is_matrix(x))
            throw std::runtime_error("invalid dense projection");
        tensor * args[] = {w, x};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args, 2,
                              ordered_q8, GGML_N_TASKS_MAX, prompt_count(ctx, prefill));
    }
}

// Read the original 17-byte GGUF blocks, independently of Quartz's Low2
// permutation. GGML quantizes activations from the unrounded block max.
inline void ordered_mx(tensor * dst, int ith, int nth, void * data) {
    const int prefill = *static_cast<int *>(data);
    constexpr int8_t lut[] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    auto * w = dst->src[0], * x = dst->src[1], * ids = dst->src[2];
    const int cols = w->ne[0], rows = w->ne[1];
    auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    vector<q8_block> a(cols/32);
    for (int t = ith; t < dst->ne[2]; t += nth) {
        auto * pick = (const int32_t *)((const char *)ids->data + t*ids->nb[1]);
        for (int r = 0; r < USED; ++r) {
            if (!r || x->ne[1] != 1) {
                auto * src = (const char *)x->data + t*x->nb[2] + r*x->nb[1];
                quantize((const float *)src, a.data(), cols);
            }
            auto * expert = (const uint8_t *)w->data + pick[r]*w->nb[2];
            float * out = ggml_get_data_f32(dst) + (t*USED+r)*rows;
            for (int i = 0; i < rows; ++i) {
                auto * block = expert + i*w->nb[1];
                const int width = t < prefill ? 1 :
                    order::lanes(x->ne[1] == 1 ? order::expert_up : order::expert_down);
                float part[64] = {};
                for (int g = 0; g < cols/32; ++g, block += 17) {
                    int dot = 0;
                    for (int j = 0; j < 16; ++j) {
                        const unsigned code = block[1+j];
                        dot += lut[code & 15]*a[g].q[j] + lut[code >> 4]*a[g].q[16+j];
                    }
                    const uint32_t e = block[0];
                    const uint32_t bits = e < 2 ? 0x00200000u << e : (e-1) << 23;
                    float scale;
                    std::memcpy(&scale, &bits, sizeof(scale));
                    auto & acc = part[g%width];
                    acc = std::fma(float(dot), scale * ggml_fp16_to_fp32(a[g].d), acc);
                }
                out[i] = lane_sum(part, width);
            }
        }
    }
}

inline tensor * expert_mm(ggml_context * ctx, tensor * w, tensor * x, tensor * ids, int prefill) {
    static_assert(order::expert_prefill == order::kind::block32_fma);
    static_assert(order::lanes(order::expert_up) && order::lanes(order::expert_down));
    if (w->type != GGML_TYPE_MXFP4 || x->type != GGML_TYPE_F32 || w->ne[0] != x->ne[0] ||
        w->ne[0] % 32 || (x->ne[1] != 1 && x->ne[1] != USED) || prefill > x->ne[2])
        throw std::runtime_error("invalid MXFP4 projection");
    tensor * args[] = {w, x, ids};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], USED, x->ne[2], 1, args, 3,
                          ordered_mx, GGML_N_TASKS_MAX, prompt_count(ctx, prefill));
}

// Up projections and vocabulary rows are independent, so compute them whole.
struct tensor_split {
    ggml_context * ctx;
    bool whole = false;
    int prefill = 0;

    tensor * slice(tensor * t, int rank) {
        const int64_t n = t->ne[0] / order::splits;
        return ggml_view_3d(ctx, t, n, t->ne[1], t->ne[2], t->nb[1], t->nb[2],
                            rank * ggml_row_size(t->type, n));
    }

    tensor * partial(tensor * w, tensor * x, int rank) {
        return project_mm(ctx, slice(w, rank), slice(x, rank), prefill);
    }

    template<class F> tensor * reduce(F local) {
        static_assert(order::cpu<order::cross_card>);
        auto * pair = ggml_add(ctx, local(0), local(1));
        if constexpr (order::splits == 4)
            return ggml_add(ctx, pair, ggml_add(ctx, local(2), local(3)));
        return pair;
    }

    tensor * project(tensor * w, tensor * x, bool attention = false) {
        if (whole && attention) return project_mm(ctx, w, x, prefill); // negative control
        return reduce([&](int rank) { return partial(w, x, rank); });
    }

    // The specified routed reduction weights ten local down dots by FMA
    // in router order before adding the cards.
    static void weighted(tensor * dst, int ith, int nth, void *) {
        static_assert(order::cpu<order::expert_sum>);
        auto * down = ggml_get_data_f32(dst->src[0]);
        auto * weights = ggml_get_data_f32(dst->src[1]);
        auto * sum = ggml_get_data_f32(dst);
        const int n = dst->ne[0];
        // One worker owns all ten contributions for any given token.
        for (int t = ith; t < dst->ne[1]; t += nth) {
            float * row = sum + t*n;
            std::fill_n(row, n, 0.f);
            for (int r = 0; r < USED; ++r) {
                const int j = t*USED + r;
                for (int i = 0; i < n; ++i) row[i] = std::fma(weights[j], down[j*n + i], row[i]);
            }
        }
    }

    tensor * routed(tensor * w, tensor * x, tensor * ids, tensor * weights, int prefill) {
        auto local = [&](int rank) {
            auto * down = expert_mm(ctx, slice(w, rank), slice(x, rank), ids, prefill);
            tensor * args[] = {down, weights};
            return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], down->ne[2], 1, 1, args, 2,
                                  weighted, GGML_N_TASKS_MAX, nullptr);
        };
        return reduce(local);
    }

    tensor * combine(tensor * shared_down, tensor * shared, tensor * up, tensor * latent) {
        static_assert(order::cpu<order::shared_latent>);
        auto local = [&](int rank) {
            return ggml_add(ctx, partial(shared_down, shared, rank), partial(up, latent, rank));
        };
        return reduce(local);
    }
};

// Match the padded GGML gated-delta input and output layouts, including
// the appended [head][value][key] state. Only the third step's output
// is read. The CPU independently solves the triangular system row-wise.
inline void wy_prefill(tensor * dst, int ith, int nth, void *) {
    static_assert(order::gdp_prefill == order::kind::wy_f32);
    constexpr int B = order::wy_tokens, L = R*B;
    const int rows = (dst->ne[1]-K)/R;
    auto dot = [](const float * a, const float * b) {
        static_assert(order::wy_chains == 2);
        float p[order::wy_chains] = {};
        for (int j = 0; j < K; ++j) p[j%2] = std::fma(a[j], b[j], p[j%2]);
        return p[0]+p[1];
    };
    auto * out = ggml_get_data_f32(dst);
    for (int h = ith; h < H; h += nth) {
        float * state = out + rows*R*H*K + h*K*K;
        std::memcpy(state, ggml_get_data_f32(dst->src[5])+h*K*K, K*K*sizeof(float));
        for (int base = 0; base < rows; base += B) {
            const int n = std::min(B, rows-base);
            auto input = [&](int op, int i) {
                const auto * p = dst->src[op];
                return (const float *) ((const char *) p->data + h*p->nb[1] + (base*R+i)*p->nb[2]);
            };
            float decay[B], w[L][K], u[L][V], d[L][V];
            for (int t = 0; t < n; ++t) decay[t] = std::exp(*input(3, t*R));
            auto product = [&](int begin, int end) {
                float a = 1.f;
                for (int t = begin; t <= end; ++t) a *= decay[t];
                return a;
            };
            for (int i = 0; i < n*R; ++i) {
                const auto * key = input(1, i);
                const float beta = *input(4, i);
                const float a = beta * product(0, i/R);
                for (int k = 0; k < K; ++k) w[i][k] = key[k] * a;
                for (int v = 0; v < V; ++v) u[i][v] = input(2, i)[v] * beta;
                for (int j = 0; j < i; ++j) {
                    const float g = dot(key, input(1, j)) * product(j/R+1, i/R);
                    const float b = -beta*g;
                    for (int k = 0; k < K; ++k) w[i][k] = std::fma(b, w[j][k], w[i][k]);
                    for (int v = 0; v < V; ++v) u[i][v] = std::fma(b, u[j][v], u[i][v]);
                }
                for (int v = 0; v < V; ++v) d[i][v] = u[i][v] - dot(w[i], state+v*K);
            }
            for (int t = 0; t < n; ++t) {
                const int step = (t+1)*R-1;
                auto * y = out + ((base*R+step)*H+h)*K;
                const float * q = input(0, step);
                for (int v = 0; v < V; ++v) y[v] = product(0,t) * dot(q, state+v*K);
                for (int j = 0; j <= step; ++j) {
                    const float g = dot(q, input(1,j)) * product(j/R+1,t);
                    for (int v = 0; v < V; ++v) y[v] = std::fma(g, d[j][v], y[v]);
                }
                for (int v = 0; v < V; ++v) y[v] *= 1.f/std::sqrt(float(K));
            }
            const float scale = product(0, n-1);
            for (int k = 0; k < V*K; ++k) state[k] *= scale;
            for (int j = 0; j < n*R; ++j) {
                const float a = product(j/R+1,n-1);
                for (int v = 0; v < V; ++v)
                    for (int k = 0; k < K; ++k)
                        state[v*K+k] = std::fma(input(1,j)[k]*a, d[j][v], state[v*K+k]);
            }
        }
    }
}

// Ask the pinned CPU library for an AVX2 vector of exponentials (including
// the old maximum). The online denominator has its own FP32 reduction.
extern "C" double ggml_vec_soft_max_f32(int, float *, const float *, float);

inline void prefill_index(tensor * dst, int ith, int nth, void *) {
    static_assert(order::index_prefill == order::kind::serial_dot2 && order::cpu<order::index_sum>);
    const int n = dst->ne[0], m = dst->ne[1];
    auto * keys = static_cast<const ggml_fp16_t *>(dst->src[1]->data);
    for (int j = ith; j < m*n; j += nth) {
        const int t = j/n, p = j%n;
        const float * q = ggml_get_data_f32(dst->src[0])+t*IDX_HEADS*IDX_DIM;
        const float * w = ggml_get_data_f32(dst->src[2])+t*IDX_HEADS;
        float k[IDX_DIM], qh[IDX_HEADS*IDX_DIM], score = 0;
        ggml_fp16_t half[IDX_HEADS*IDX_DIM];
        ggml_fp16_to_fp32_row(keys+p*IDX_DIM, k, IDX_DIM);
        ggml_fp32_to_fp16_row(q, half, IDX_HEADS*IDX_DIM);
        ggml_fp16_to_fp32_row(half, qh, IDX_HEADS*IDX_DIM);
        for (int h = 0; h < IDX_HEADS; ++h) {
            float dot = 0;
            // v_dot2_f32_f16: the exact 3-term sum, rounded once (fdot2_test.cpp).
            for (int i = 0; i < IDX_DIM; i += 2)
                dot = float(__float128(qh[h*IDX_DIM+i])*k[i] + __float128(qh[h*IDX_DIM+i+1])*k[i+1] + dot);
            score += std::max(0.f, dot)*w[h];
        }
        ggml_get_data_f32(dst)[j] = score + ggml_get_data_f32(dst->src[3])[j];
    }
}

inline void online_attention(tensor * dst, int ith, int nth, void * data) {
    static_assert(order::mqa_prefill == order::kind::online_f32 && order::mqa_sparse == order::kind::online_dot2 &&
                  order::online_keys == 4);
    const int start = *static_cast<const int *>(data);
    auto * keys = static_cast<const ggml_fp16_t *>(dst->src[1]->data);
    auto * values = static_cast<const ggml_fp16_t *>(dst->src[2]->data);
    for (int j = ith; j < dst->ne[1]*HQ; j += nth) {
        const int t = j/HQ, len = start+t+1, n = std::min(len, TOP_K);
        auto * q = ggml_get_data_f32(dst->src[0]) + j*HD;
        auto * y = ggml_get_data_f32(dst) + j*HD;
        std::fill_n(y, HD, 0.f);
        auto * ids = len > TOP_K ? static_cast<const int32_t *>(dst->src[3]->data)
                                    + (t-std::max(0, TOP_K-start))*TOP_K : nullptr;
        float hi = -INFINITY, sum = 0, qh[HD];
        ggml_fp16_t half[HD];
        ggml_fp32_to_fp16_row(q, half, HD);
        ggml_fp16_to_fp32_row(half, qh, HD);
        for (int base = 0; base < n; base += 4) {
            float x[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, hi}, prob[8];
            const int count = std::min(4, n-base);
            for (int r = 0; r < count; ++r) {
                const int p = ids ? ids[base+r] : base+r;
                float k[HD], a[32] = {};
                ggml_fp16_to_fp32_row(keys+p*HD, k, HD);
                if (ids) {
                    for (int i = 0; i < HD; i += 2)
                        a[i/8%8] = float(__float128(qh[i])*k[i] + __float128(qh[i+1])*k[i+1] + a[i/8%8]);
                    for (int step = 4; step; step /= 2)
                        for (int i = 0; i < step; ++i) a[i] += a[i+step];
                } else {
                    for (int i = 0; i < HD; ++i) a[i%32] = std::fma(q[i], k[i], a[i%32]);
                    for (int i = 0; i < 32; i += 2) a[i] += a[i+1];
                    for (int step = 16; step >= 2; step /= 2)
                        for (int i = 0; i < step; i += 2) a[i] += a[i+step];
                }
                x[r] = a[0]*(1.f/16.f);
                hi = std::max(hi, x[r]);
            }
            ggml_vec_soft_max_f32(8, prob, x, hi);
            const float scale = prob[4];
            sum = std::fma(scale, sum, (prob[0]+prob[2])+(prob[1]+prob[3]));
            for (int d = 0; d < HD; ++d) y[d] *= scale;
            for (int r = 0; r < count; ++r) {
                const int p = ids ? ids[base+r] : base+r;
                float v[HD];
                ggml_fp16_to_fp32_row(values+p*HD, v, HD);
                for (int d = 0; d < HD; ++d) y[d] = std::fma(v[d], prob[r], y[d]);
            }
        }
        const float inv = 1.f/sum;
        for (int d = 0; d < HD; ++d) y[d] *= inv;
    }
}

// ggml_argsort_top_k at 574eca8 uses an unstable score-only sort.
// Use the Mistral5 secondary key in both CPU oracles.
inline void router_ids(tensor * dst, int ith, int nth, void *) {
    const int ne = dst->src[0]->ne[0];
    vector<int32_t> ids(ne);
    for (int t = ith; t < dst->ne[1]; t += nth) {
        const auto * score = ggml_get_data_f32(dst->src[0]) + t*ne;
        for (int e = 0; e < ne; ++e) ids[e] = e;
        std::partial_sort(ids.begin(), ids.begin()+USED, ids.end(), [&](int a, int b) {
            return score[a] == score[b] ? a < b : score[a] > score[b];
        });
        std::copy_n(ids.data(), USED, static_cast<int32_t *>(dst->data)+t*USED);
    }
}

struct selection { tensor * ids, * norm, * scaled; };

inline selection route(ggml_context * ctx, tensor * logits, tensor * bias) {
    static_assert(order::cpu<order::router_sum>);
    const int n = logits->ne[1];
    auto * p = ggml_sigmoid(ctx, logits);
    tensor * args[] = {ggml_add(ctx, p, bias)};
    auto * ids = ggml_custom_4d(ctx, GGML_TYPE_I32, USED, n, 1, 1, args, 1, router_ids, GGML_N_TASKS_MAX, nullptr);
    auto * raw = ggml_get_rows(ctx, ggml_reshape_3d(ctx, p, 1, p->ne[0], n), ids);
    raw = ggml_reshape_2d(ctx, raw, USED, n);
    auto * norm = ggml_div(ctx, raw, ggml_clamp(ctx, ggml_sum_rows(ctx, raw), 0x1p-14f, INFINITY));
    return {ids, norm, ggml_scale(ctx, norm, 3.16f)};
}

// Only HC and the routed latent change RMS order at the prompt boundary.
// The squares round in FP32 and all additions are in double.
inline void stream_rms(tensor * dst, int ith, int nth, void * data) {
    constexpr int threads = order::decode_rms_threads;
    static_assert(threads == 256 && order::cpu<order::rms_sum>);
    const int prefill = *static_cast<int *>(data), n = dst->ne[0];
    const auto * src = dst->src[0];
    for (int t = ith; t < dst->ne[1]; t += nth) {
        const auto * x = (const float *)((const char *)src->data+t*src->nb[1]);
        double part[threads] = {};
        for (int i = 0; i < n; ++i) part[t < prefill ? 0 : i%threads] += x[i]*x[i];
        if (t >= prefill) {
            for (int base = 0; base < threads; base += 64)
                for (int d = 32; d; d /= 2)
                    for (int j = 0; j < d; ++j) part[base+j] += part[base+j+d];
            part[0] = (part[0]+part[128])+(part[64]+part[192]);
        }
        const float inv = 1.f/std::sqrt(float(part[0]/n)+1e-5f);
        auto * y = ggml_get_data_f32(dst)+t*n;
        for (int i = 0; i < n; ++i) y[i] = x[i]*inv;
    }
}

// One block at a time. The caller supplies the starting GDP state and
// history, and provides either a saved cache prefix or a causal batch.
struct block_graph {
    const model & file;
    string block;
    int tokens, mqa_start = 0;
    context arena;
    ggml_context * ctx;
    tensor_split split;

    block_graph(const model & file, int layer, int tokens, size_t bytes, bool control = false)
        : file(file), block(layer < 0 ? "" : "blk." + to_string(layer) + "."), tokens(tokens),
          arena(ggml_init({bytes, nullptr, false}), ggml_free), ctx(arena.get()), split{ctx, control} {
        if (!ctx) throw std::runtime_error("cannot allocate CPU graph");
    }

    tensor * find(const char * suffix) const {
        return ggml_get_tensor(file.weights.get(), (block + suffix).c_str());
    }
    tensor * w(const char * suffix) const {
        if (auto * t = find(suffix)) return t;
        throw std::runtime_error("missing tensor " + block + suffix);
    }

    tensor * rms(tensor * x) {
        if (split.prefill == tokens) return ggml_rms_norm(ctx, x, 1e-5f);
        return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], tokens, 1, 1, &x, 1,
                              stream_rms, GGML_N_TASKS_MAX, prompt_count(ctx, split.prefill));
    }

    // Keep the HC matmuls in the CPU graph.
    tensor * read(tensor * streams, const char * weights, const char * norm) {
        static_assert(order::cpu<order::hc_read, order::rms_sum>);
        auto * x = ggml_reshape_2d(ctx, ggml_mul_mat(ctx, w(weights), streams), D, tokens);
        return ggml_mul(ctx, rms(x), w(norm));
    }
    tensor * write(tensor * streams, const char * mix, const char * weights, tensor * update) {
        static_assert(order::cpu<order::hc_write>);
        auto * x = ggml_mul_mat(ctx, w(mix), streams);
        auto * y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w(weights), 1, 3), ggml_reshape_2d(ctx, update, 1, D*tokens));
        return ggml_add(ctx, x, y);
    }
    template<order::kind O = order::dense>
    tensor * mm(const char * name, tensor * x) {
        return project_mm<O>(ctx, w(name), x, split.prefill);
    }

    struct recurrent { tensor * heads, * history, * state; };

    recurrent gdp(tensor * x, tensor * history, tensor * state, int prefill = 0) {
        static_assert(order::cpu<order::conv, order::state_dot>);
        auto * qkv = ggml_concat(ctx, mm("attn_q.weight", x), mm("attn_k.weight", x), 0);
        qkv = ggml_concat(ctx, qkv, mm("attn_v.weight", x), 0);
        auto * raw = ggml_concat(ctx, history, qkv, 1);
        auto * tail = ggml_view_2d(ctx, raw, C, 3, raw->nb[1], tokens*raw->nb[1]);
        auto * conv = ggml_ssm_conv(ctx, ggml_cont(ctx, ggml_transpose(ctx, raw)), w("ssm_conv1d.weight"));
        auto * mixed = ggml_silu(ctx, conv);
        auto part = [&](int offset, int n, int count) {
            return ggml_view_4d(ctx, mixed, n, H, count, tokens, n*sizeof(float), n*H*sizeof(float),
                                mixed->nb[1], offset*sizeof(float));
        };
        auto l2 = [&](tensor * t) {
            return ggml_scale(ctx, ggml_rms_norm(ctx, t, 1e-6f/K), 1.f/std::sqrt(float(K)));
        };
        auto * q = l2(part(0, K, 1));
        auto * k = l2(part(H*K, K, R));
        auto * v = part((1 + R)*H*K, V, R);
        auto * beta = ggml_sigmoid(ctx, mm("ssm_beta.weight", x));
        auto * g = ggml_softplus(ctx, ggml_add(ctx, mm("ssm_alpha.weight", x), w("ssm_dt.bias")));
        g = ggml_mul(ctx, g, w("ssm_a.weight")); // this GGUF has no negative decay floor

        // Three delta updates per token, decay on the first, read on the
        // last. P0 pads the value axis to K and appends the final state.
        q = ggml_pad_ext(ctx, q, 0, 0, 0, 0, R - 1, 0, 0, 0);
        g = ggml_pad(ctx, ggml_reshape_3d(ctx, g, H, 1, tokens), 0, R - 1, 0, 0);
        v = ggml_pad(ctx, v, K - V, 0, 0, 0);
        q = ggml_reshape_3d(ctx, q, K, H, R*tokens);
        k = ggml_reshape_3d(ctx, k, K, H, R*tokens);
        v = ggml_reshape_3d(ctx, v, K, H, R*tokens);
        beta = ggml_reshape_3d(ctx, beta, 1, H, R*tokens);
        g = ggml_reshape_3d(ctx, g, 1, H, R*tokens);
        // Chunk only the prompt. Pass its exact final state into the
        // unchanged sequential GGML recurrence for forced decode rows.
        auto outputs = [&](tensor * out, int n) {
            return ggml_view_3d(ctx, out, V, H, n, K*sizeof(float), R*H*K*sizeof(float), (R-1)*H*K*sizeof(float));
        };
        auto appended = [&](tensor * out, int n) {
            return ggml_view_3d(ctx, out, K, K, H, K*sizeof(float), K*K*sizeof(float), R*n*H*K*sizeof(float));
        };
        tensor * last = nullptr;
        if (prefill) {
            tensor * args[] = {q, k, v, g, beta, state};
            auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, K*H, R*prefill+K, 1, 1, args, 6,
                                        wy_prefill, GGML_N_TASKS_MAX, nullptr);
            last = outputs(out, prefill);
            state = appended(out, prefill);
        }
        if (tokens > prefill) {
            const int n = tokens-prefill;
            auto rest = [&](tensor * t) {
                return ggml_view_3d(ctx, t, t->ne[0], H, R*n, t->nb[1], t->nb[2], R*prefill*t->nb[2]);
            };
            auto * out = ggml_gated_delta_net_ext(ctx, rest(q), rest(k), rest(v), rest(g), rest(beta),
                                                  state, nullptr, nullptr, nullptr, nullptr, false);
            last = last ? ggml_concat(ctx, last, outputs(out,n), 2) : outputs(out,n);
            state = appended(out,n);
        }
        auto * next = ggml_view_3d(ctx, state, K, V, H, K*sizeof(float), K*K*sizeof(float), 0);
        auto * gate = ggml_silu(ctx, mm("attn_gate.weight", x));
        auto * gated = ggml_mul(ctx, ggml_cont_2d(ctx, last, V*H, tokens), gate);
        auto * norm = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, gated, V, H, tokens), 1e-5f);
        auto * heads = ggml_mul(ctx, ggml_reshape_2d(ctx, norm, V*H, tokens), w("ssm_norm.weight"));
        return {heads, tail, ggml_permute(ctx, next, 1, 0, 2, 3)};
    }

    // Independent P0 select.hip oracle. Find the cutoff by partitioning
    // signed-float keys, then emit winners and ties in position order.
    tensor * select(const float * scores, int length) {
        auto key = [](float x) {
            uint32_t u;
            std::memcpy(&u, &x, sizeof(u));
            return u >> 31 ? ~u : u ^ 0x80000000u;
        };
        vector<uint32_t> keys(length);
        std::transform(scores, scores + length, keys.begin(), key);
        auto kth = keys.begin() + TOP_K - 1;
        std::nth_element(keys.begin(), kth, keys.end(), std::greater<uint32_t>());
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, TOP_K);
        auto * out = static_cast<int32_t *>(ids->data);
        int at = 0;
        for (bool tie : {false, true}) {
            for (int j = 0; j < length && at < TOP_K; ++j) {
                const uint32_t value = key(scores[j]);
                if (tie ? value == *kth : value > *kth) out[at++] = j;
            }
        }
        if (at != TOP_K) throw std::runtime_error("incomplete index set");
        return ids;
    }

    tensor * index_norm(tensor * x, const char * scale, const char * bias) {
        static_assert(order::cpu<order::layer_norm>);
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-6f), w(scale)), w(bias));
    }
    tensor * index_key(tensor * x) {
        return index_norm(mm("indexer.attn_k.weight", x), "indexer.k_norm.weight", "indexer.k_norm.bias");
    }
    tensor * index_scores(tensor * x, tensor * keys, tensor * mask, bool online = false) {
        static_assert(order::cpu<order::index_dot, order::index_sum>);
        auto * q = index_norm(x, "indexer.q_norm.weight", "indexer.q_norm.bias");
        q = ggml_reshape_4d(ctx, project_mm(ctx, w("indexer.attn_q_b.weight"), q, online ? x->ne[1] : 0), IDX_DIM, IDX_HEADS, x->ne[1], 1);
        keys = ggml_reshape_4d(ctx, keys, IDX_DIM, 1, keys->ne[1], 1);
        auto * weights = ggml_scale(ctx, mm<order::index_proj>("indexer.proj.weight", x), 1.f/std::sqrt(float(IDX_DIM * IDX_HEADS)));
        if (online) {
            tensor * args[] = {q, keys, weights, mask};
            return ggml_custom_4d(ctx, GGML_TYPE_F32, keys->ne[2], x->ne[1], 1, 1, args, 4,
                                  prefill_index, GGML_N_TASKS_MAX, nullptr);
        }
        return ggml_lightning_indexer(ctx, q, keys, weights, ggml_cast(ctx, mask, GGML_TYPE_F16));
    }

    tensor * attention(tensor * x, tensor * k, tensor * v, tensor * mask,
                       int prefill = 0, int start = 0, tensor * ids = nullptr) {
        static_assert(order::cpu<order::attention_dot, order::softmax_sum, order::attention_value>);
        auto * q = mm("attn_q.weight", x);
        tensor * prompt = nullptr;
        if (prefill) {
            if (start+prefill > TOP_K && !ids) throw std::runtime_error("missing sparse prefill IDs");
            mqa_start = start;
            tensor * args[] = {q, k, v, ids};
            prompt = ggml_custom_4d(ctx, GGML_TYPE_F32, HD*HQ, prefill, 1, 1, args, ids ? 4 : 3,
                                    online_attention, GGML_N_TASKS_MAX, &mqa_start);
            if (prefill == tokens) return prompt;
            q = ggml_view_2d(ctx, q, HD*HQ, tokens-prefill, q->nb[1], prefill*q->nb[1]);
            mask = ggml_view_2d(ctx, mask, k->ne[1], tokens-prefill, mask->nb[1], prefill*mask->nb[1]);
        }
        q = ggml_reshape_3d(ctx, q, HD, HQ, tokens-prefill);
        q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        auto * probs = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), mask, 1.f/std::sqrt(float(HD)), 0.f);
        auto * out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), probs);
        auto * tail = ggml_cont_2d(ctx, ggml_permute(ctx, out, 0, 2, 1, 3), HD*HQ, tokens-prefill);
        return prompt ? ggml_concat(ctx, prompt, tail, 1) : tail;
    }

    tensor * activate(tensor * up) {
        auto * clamped = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.f/16)), 16.f);
        return ggml_sqr(ctx, ggml_relu(ctx, clamped));
    }

    struct experts { tensor * update, * ids, * norm, * scaled, * latent, * projected; };

    experts moe(tensor * x, tensor * routed, int prefill = 0) {
        static_assert(order::cpu<order::router_sum>);
        auto * logits = mm<order::router_dot>("ffn_gate_inp.weight", routed);
        auto * projected = mm("ffn_latent_down.weight", routed);
        auto * latent = ggml_reshape_3d(ctx, projected, projected->ne[0], 1, tokens);
        auto [ids, norm, scaled] = route(ctx, logits, w("exp_probs_b.bias"));

        auto * up = expert_mm(ctx, w("ffn_up_exps.weight"), latent, ids, prefill);
        latent = split.routed(w("ffn_down_exps.weight"), activate(up), ids, scaled, prefill);
        latent = ggml_mul(ctx, rms(latent), w("ffn_routed_norm.weight"));
        auto * shared = activate(mm("ffn_up_shexp.weight", x));
        auto * y = split.combine(w("ffn_down_shexp.weight"), shared, w("ffn_latent_up.weight"), latent);
        return {y, ids, norm, scaled, latent, projected};
    }

    // build_mtp at 574eca8. The only history is the preceding normalized
    // target hidden and the predictor's own unshifted attention cache.
    struct nextn_result { tensor * hidden, * normalized; experts routed; };

    template<class Attention>
    nextn_result nextn(tensor * ids, tensor * previous, Attention attend) {
        static_assert(order::mtp_eh == order::dense_decode && order::mtp_dense == order::dense_decode &&
                      order::mtp_up == order::expert_up && order::mtp_down == order::expert_down);
        auto norm = [&](tensor * x, const char * name) { return ggml_mul(ctx, rms(x), w(name)); };
        auto * table = ggml_get_tensor(file.weights.get(), "token_embd.weight");
        if (!table || split.prefill) throw std::runtime_error("invalid NextN graph");
        auto * e = norm(ggml_get_rows(ctx, table, ids), "nextn.enorm.weight");
        auto * h = norm(previous, "nextn.hnorm.weight");
        auto * x = mm("nextn.eh_proj.weight", ggml_concat(ctx, e, h, 0));
        auto * xn = norm(x, "attn_norm.weight");
        auto * attn = split.project(w("attn_output.weight"), attend(xn), true);
        auto * residual = ggml_add(ctx, x, attn);
        auto * ff = norm(residual, "ffn_norm.weight");
        auto routed = moe(ff, find("ffn_pre_exp_norm.weight") ? norm(x, "ffn_pre_exp_norm.weight") : ff);
        auto * out = ggml_add(ctx, residual, routed.update);
        return {norm(out, "nextn.shared_head_norm.weight"), xn, routed};
    }

    tensor * draft_head(tensor * hidden) {
        static_assert(order::mtp_head == order::dense_decode);
        auto * output = ggml_get_tensor(file.weights.get(), "output.weight");
        return project_mm(ctx, output, hidden, 0);
    }

};
} // namespace cpu_tp2
