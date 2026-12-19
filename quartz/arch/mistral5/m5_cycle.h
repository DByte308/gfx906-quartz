// Single-token greedy TP2 decode. Included in namespace m5 after prefill.
#pragma once
#pragma clang fp contract(off)
#include "kernels/xchg.h"

constexpr int CYCLE_THREADS = 256, BARRIER_STRIDE = 2048;

// A block hoists the row pointers into LDS once, before the layer loop.
struct cycle_row {
    activations * b;
    exchange_row * x;
    float * scores, * index_scores, * logits;
    uint8_t * keep;
    router_ties * ties;
};

struct cycle_args {
    cycle_row row;
    const ref_layer * layers;
    q8_matrix embedding, head;
    const float * head_read, * head_norm;
    pair_inbox * mine, * peer;
    cycle_control * control;
    int rank, id, pos;
    unsigned ticket;
    float rms, ln, minimum, expert_scale;
    bool trace;
};

struct cycle_flags {
    static constexpr int NC = 2;
    int tp_card;
    unsigned * xflag_mine, * xflag_px[1];
    int * xerr;
};

struct cycle_grid {
    const cycle_args & a;
    const cycle_row & p;
    int generation;
    unsigned ticket;

    __device__ int tid() const { return blockIdx.x*blockDim.x+threadIdx.x; }
    __device__ int size() const { return gridDim.x*blockDim.x; }
    __device__ void bar() { qz_grid_barrier(&a.control->barrier, ++generation); }

    // The last barrier before each send publishes all the local partials.
    // Only block 0 pushes. Each writer fences its own stores before lane
    // zero releases a ticket. The wait observes only our own ready word.
    // As in prefill, i+2 cannot be sent before the peer has consumed i
    // and sent i+1. Tickets span prefill, R1 checks and token boundaries.
    __device__ cycle_flags flags() const {
        const int slot = ticket & 1;
        return {a.rank, &a.mine->slot[slot].ready, {&a.peer->slot[slot].ready}, a.control->result.error};
    }

    __device__ void exchange(int n, const ref_hc * hc) {
        static_assert(order::cpu<order::cross_card, order::hc_write>);
        ++ticket;
        if (!blockIdx.x) {
            const int s = ticket&1;
            const auto f = flags();
            for (int j = threadIdx.x; j < n; j += blockDim.x)
                a.peer->slot[s].data[j] = p.x->part[j];
            __threadfence_system();
            __syncthreads();
            if (!threadIdx.x) {
                qz_xflag(f, ticket);
                qz_xwait(f, ticket);
            }
            __syncthreads();
            for (int j = threadIdx.x; j < n; j += blockDim.x) {
                const float y = qz_xsum<1>(f, p.x->part[j], a.mine->slot[s].data, j);
                if (!hc) p.x->update[j] = y;
                else {
                    float old[HC];
                    for (int k = 0; k < HC; ++k) old[k] = p.b->streams[k*D+j];
                    for (int k = 0; k < HC; ++k) {
                        float v = 0;
                        for (int h = 0; h < HC; ++h) v = fmaf(hc->mix[k*HC+h], old[h], v);
                        p.b->streams[k*D+j] = v + hc->write[k]*y;
                    }
                }
            }
        }
        bar();
    }

    // One wave owns one norm. Keep R1's ordered double sum of rounded
    // FP32 squares, including L2's epsilon and the final 1/sqrt(n).
    __device__ void norm(const float * x, float * out, int n, float eps, const float * w) const {
        static_assert(order::cpu<order::rms_sum>);
        const int lane = threadIdx.x%WAVE;
        double sum = 0;
        for (int j = lane; j < n; j += WAVE) {
            const float sq = x[j]*x[j];
            for (int i = 0; i < WAVE; ++i) sum += __shfl(sq, i, WAVE);
        }
        const float scale = 1.f/sqrtf(float(sum/n) + (w ? eps : eps/n));
        for (int j = lane; j < n; j += WAVE)
            out[j] = (x[j]*scale) * (w ? w[j] : 1.f/sqrtf(float(n)));
    }

    __device__ void read(const float * w, const float * gain, float * dst) {
        static_assert(order::cpu<order::hc_read>);
        for (int j = tid(); j < D; j += size()) {
            float v = 0;
            for (int k = 0; k < HC; ++k) v = fmaf(w[k], p.b->streams[k*D+j], v);
            dst[j] = v;
        }
        bar();
        if (tid() < WAVE) norm(dst, dst, D, a.rms, gain);
        bar();
    }

    // Quantize each 32-byte group from the unrounded maximum. The scale
    // alone goes through binary16. Optional activation precedes the max.
    __device__ void pack(const float * x, int n, bool activate = false, int count = 1) {
        for (int i = tid(); i < n*count; i += size()) {
            const int j = i%n;
            auto & dst = count == 1 ? p.b->input : p.b->exp_input[i/n];
            float v = x[i];
            if (activate) {
                const float y = 16.f*ref_relu_tanh(v/16.f);
                v = y*y;
            }
            float hi = fabsf(v);
            for (int s = 16; s; s /= 2) hi = fmaxf(hi, __shfl_xor(hi, s, 32));
            if (!(j%32)) dst.scales[j/32] = __half2float(__float2half_rn(hi/127.f));
            dst.values[j] = int8_t(nearbyintf(v*(hi ? 127.f/hi : 0.f)));
        }
        bar();
    }

    // Two signed DOT4s per eight-element visit. All projections in a
    // phase may share the packed input until the subsequent barrier.
    __device__ __noinline__ void project(q8_matrix w, float * out) const {
        static_assert(order::q8_lane_values == 8);
        const auto & x = p.b->input;
        const int width = order::lanes(order::dense_decode(w.cols)), lane = tid()%width;
        for (int row = tid()/width; row < w.rows; row += size()/width) {
            float sum = 0;
            for (int j = lane*8; j < w.cols; j += width*8) {
                int dot = 0;
                const int at = row*w.cols+j;
                for (int k : {0, 4}) {
                    int v, q;
                    __builtin_memcpy(&v, w.values+at+k, 4);
                    __builtin_memcpy(&q, x.values+j+k, 4);
                    dot = __builtin_amdgcn_sdot4(v, q, dot, false);
                }
                sum = fmaf(float(dot), __half2float(w.scales[at/32])*x.scales[j/32], sum);
            }
            for (int s = width/2; s; s /= 2) sum += __shfl_xor(sum, s, width);
            if (!lane) out[row] = sum;
        }
    }

    __device__ void f32(const float * w, const float * x, float * out, int rows, float scale) const {
        static_assert(order::cpu<order::router_dot, order::index_proj>);
        const int lane = tid()%32;
        for (int row = tid()/32; row < rows; row += size()/32) {
            float v = 0;
            for (int i = lane; i < D; i += 32) v = fmaf(w[row*D+i], x[i], v);
            v = ref_f32_dot_sum(v);
            if (!lane) out[row] = v*scale;
        }
    }

    __device__ void gdp(const ref_layer & l) {
        static_assert(order::cpu<order::conv, order::state_dot>);
        auto & b = *p.b;
        project(l.q, b.qkv);
        project(l.k, b.qkv+Q);
        project(l.v, b.qkv+QK);
        project(l.alpha, b.alpha);
        project(l.beta, b.beta);
        project(l.gate, b.gate);
        bar();
        for (int j = tid(); j < CHANNELS; j += size()) {
            float sum = 0;
            for (int k = 0; k < CONV-1; ++k) sum += l.history[k*CHANNELS+j]*l.conv[j*CONV+k];
            sum += b.qkv[j]*l.conv[j*CONV+CONV-1];
            b.mixed[j] = sum/(1.f+ref_vec_exp(-sum));
            for (int k = 0; k < CONV-2; ++k) l.history[k*CHANNELS+j] = l.history[(k+1)*CHANNELS+j];
            l.history[(CONV-2)*CHANNELS+j] = b.qkv[j];
        }
        if (tid() < R*HEADS) b.beta[tid()] = 1.f/(1.f+ref_scalar_exp(-b.beta[tid()]));
        if (tid() < HEADS) {
            const int h = tid();
            const float t = b.alpha[h]+l.dt[h];
            float g = (t > 20.f ? t : ref_log1p(ref_scalar_exp(t)))*l.a[h];
            if (a.minimum < 0) g = fmaxf(a.minimum, fminf(g, 0.f));
            b.alpha[h] = ref_scalar_exp(g);
        }
        bar();
        for (int i = tid()/WAVE; i < (R+1)*HEADS; i += size()/WAVE)
            norm(b.mixed+i*STATE, b.mixed+i*STATE, STATE, 1e-6f, nullptr);
        bar();

        // One 32-lane group owns a column through all three updates.
        // Four live values per lane, same stride-32 FMA tree as R1.
        static_assert(STATE == 128);
        const int lane = tid()%32;
        for (int v = tid()/32; v < VO; v += size()/32) {
            const int h = v/V;
            float * col = l.state + h*STATE*V+v%V;
            float z[4];
            for (int j = 0; j < 4; ++j) z[j] = col[(lane+32*j)*V]*b.alpha[h];
            for (int u = 0; u <= R; ++u) {
                const float * vec = b.mixed+(u == R ? 0 : u+1)*Q+h*STATE;
                float dot = 0;
                for (int j = 0; j < 4; ++j) dot = fmaf(z[j], vec[lane+32*j], dot);
                dot = ref_f32_dot_sum(dot);
                if (u == R) {
                    if (!lane) {
                        const float gate = b.gate[v]/(1.f+ref_vec_exp(-b.gate[v]));
                        b.output[v] = (dot*(1.f/sqrtf(float(STATE))))*gate;
                    }
                } else {
                    const float delta = (b.mixed[QK+u*VO+v]-dot)*b.beta[u*HEADS+h];
                    for (int j = 0; j < 4; ++j) z[j] = fmaf(vec[lane+32*j], delta, z[j]);
                }
            }
            for (int j = 0; j < 4; ++j) col[(lane+32*j)*V] = z[j];
        }
        bar();
        for (int h = tid()/WAVE; h < HEADS; h += size()/WAVE)
            norm(b.output+h*V, b.output+h*V, V, a.rms, l.norm+h*V);
        bar();
        pack(b.output, VO);
    }

    __device__ void layer_norm(const float * x, float * y, int n,
                               const float * weight, const float * bias) const {
        static_assert(order::cpu<order::layer_norm>);
        const int lane = threadIdx.x%WAVE;
        double sum = 0;
        for (int i = lane; i < n; i += WAVE) {
            const float v = x[i];
            for (int d = 0; d < WAVE; ++d) sum += __shfl(v, d, WAVE);
        }
        const float mean = float(sum)/n;
        double ss = 0;
        for (int i = lane; i < n; i += WAVE) {
            const float v = x[i]-mean;
            float sq = v*v;
            for (int d = 4; d; d /= 2) sq += __shfl_xor(sq, d, 8);
            for (int d = 0; d < WAVE; d += 8) ss += __shfl(sq, d, WAVE);
        }
        const float scale = 1.f/sqrtf(float(ss/n)+a.ln);
        for (int i = lane; i < n; i += WAVE)
            y[i] = ((x[i]-mean)*scale)*weight[i]+bias[i];
    }

    // One workgroup refines the cutoff in four MSB-first passes. Emit
    // ties in increasing position order. The time mask preserves the
    // original dot lanes when a key outside the selected set is skipped.
    __device__ void select(int n) const {
        __shared__ unsigned hist[256], cutoff, rank;
        const int j = threadIdx.x;
        if (!j) { cutoff = 0; rank = INDEX_K; }
        unsigned mask = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[j] = 0;
            __syncthreads();
            for (int t = j; t < n; t += blockDim.x) {
                const unsigned key = ref_index_key(p.index_scores[t]);
                if ((key&mask) == cutoff) atomicAdd(&hist[(key>>shift)&255], 1u);
            }
            __syncthreads();
            if (!j) {
                int digit = 255;
                while (rank > hist[digit]) rank -= hist[digit--];
                cutoff |= unsigned(digit)<<shift;
            }
            mask |= 255u<<shift;
            __syncthreads();
        }
        __shared__ int hits[4];
        int ties = int(rank);
        const int lane = j%WAVE, wave = j/WAVE;
        for (int base = 0; base < n; base += blockDim.x) {
            const int t = base+j;
            const unsigned key = t < n ? ref_index_key(p.index_scores[t]) : 0;
            const auto equal = __ballot(t < n && key == cutoff);
            if (!lane) hits[wave] = __popcll(equal);
            __syncthreads();
            int prior = __popcll(equal & ((1ull<<lane)-1));
            for (int w = 0; w < wave; ++w) prior += hits[w];
            if (t < n) p.keep[t] = key > cutoff || (key == cutoff && prior < ties);
            for (int w = 0; w < 4; ++w) ties -= hits[w];
            __syncthreads();
        }
    }

    __device__ void index(const ref_layer & l, int n) {
        static_assert(order::cpu<order::index_dot, order::index_sum>);
        auto & b = *p.b;
        pack(b.read, D);
        project(l.index_q, b.index_query);
        f32(l.index_proj, b.xn, b.index_weight, IDX_HEADS, 1.f/sqrtf(float(IDX_DIM*IDX_HEADS)));
        bar();
        const int lane = tid()%32;
        for (int t = tid()/32; t < n; t += size()/32) {
            float score = 0;
            for (int h = 0; h < IDX_HEADS; ++h) {
                float dot = 0;
                for (int j = lane; j < IDX_DIM; j += 32)
                    dot = fmaf(b.index_query[h*IDX_DIM+j], __half2float(l.cache.index[t][j]), dot);
                score += fmaxf(ref_f32_dot_sum(dot), 0.f)*b.index_weight[h];
            }
            if (!lane) p.index_scores[t] = score+0.f;
        }
        bar();
        if (!blockIdx.x) select(n);
        bar();
    }

    __device__ void mqa(const ref_layer & l) {
        static_assert(order::cpu<order::attention_dot, order::softmax_sum, order::attention_value>);
        auto & b = *p.b;
        const int n = a.pos+1, lane = tid()%32;
        const bool sparse = n > INDEX_K;
        project(l.q, b.query);
        project(l.k, b.key);
        project(l.v, b.value);
        project(l.index_k, b.index_key);
        bar();
        if (tid() < WAVE) layer_norm(b.index_key, b.index_key, IDX_DIM, l.k_norm, l.k_bias);
        if (sparse && tid()/WAVE == 1) layer_norm(b.xn, b.read, D, l.q_norm, l.q_bias);
        bar();
        for (int j = tid(); j < HD; j += size()) {
            l.cache.key[a.pos][j] = __float2half_rn(b.key[j]);
            l.cache.value[a.pos][j] = __float2half_rn(b.value[j]);
            if (j < IDX_DIM) l.cache.index[a.pos][j] = __float2half_rn(b.index_key[j]);
        }
        bar();
        if (sparse) index(l, n);

        for (int i = tid()/32; i < LOCAL_Q*n; i += size()/32) {
            const int t = i%n, h = i/n;
            if (sparse && !p.keep[t]) {
                if (!lane) p.scores[i] = -INFINITY;
                continue;
            }
            float dot = 0;
            for (int j = lane; j < HD; j += 32)
                dot = fmaf(__half2float(l.cache.key[t][j]), b.query[h*HD+j], dot);
            dot = ref_half_dot_sum(dot);
            if (!lane) p.scores[i] = dot*(1.f/16.f);
        }
        bar();
        // Two-pass softmax, one eight-lane group per head.
        if (tid() < LOCAL_Q*8) {
            const int j = tid()%8;
            float * row = p.scores+(tid()/8)*n;
            float hi = -INFINITY;
            for (int t = j; t < n; t += 8) hi = fmaxf(hi, row[t]);
            for (int d = 4; d; d /= 2) hi = fmaxf(hi, __shfl_xor(hi, d, 8));
            double sum = 0;
            for (int i = 0; i < n; i += 8) {
                const int t = i+j;
                float v = t < n && row[t] != -INFINITY ? ref_vec_exp(row[t]-hi) : 0.f;
                if (t < n) row[t] = v;
                for (int d = 4; d; d /= 2) v += __shfl_xor(v, d, 8);
                sum += v;
            }
            const float inv = float(1.0/sum);
            for (int t = j; t < n; t += 8) row[t] *= inv;
        }
        bar();
        for (int i = tid()/32; i < LOCAL_Q*HD; i += size()/32) {
            const int h = i/HD;
            float dot = 0;
            for (int t = lane; t < n; t += 32)
                if (!sparse || p.keep[t])
                    dot = fmaf(__half2float(l.cache.value[t][i%HD]), p.scores[h*n+t], dot);
            dot = ref_half_dot_sum(dot);
            if (!lane) b.heads[i] = dot;
        }
        bar();
        pack(b.heads, LOCAL_Q*HD);
    }

    // Select one expert at a time. Only the comparison includes the
    // correction bias, and a tie always takes the lower expert ID.
    __device__ void route(const ref_layer & l, int layer) const {
        static_assert(order::cpu<order::router_sum>);
        const int lane = threadIdx.x;
        auto & b = *p.b;
        float scores[NE/WAVE];
        for (int j = 0; j < NE/WAVE; ++j) {
            const int e = j*WAVE+lane;
            scores[j] = b.prob[e]+l.bias[e];
        }
        double sum = 0;
        float previous = INFINITY;
        for (int r = 0; r <= USED; ++r) {
            ref_choice best{-INFINITY, NE};
            for (int j = 0; j < NE/WAVE; ++j) best = better(best, {scores[j], j*WAVE+lane});
            for (int d = WAVE/2; d; d /= 2)
                best = better(best, {__shfl_xor(best.score,d), __shfl_xor(best.id,d)});
            if (!lane && r && best.score == previous)
                ++(r == USED ? p.ties[layer].cutoff : p.ties[layer].inside);
            if (r == USED) break;
            previous = best.score;
            sum += b.prob[best.id];
            if (!lane) b.ids[r] = best.id;
            for (int j = 0; j < NE/WAVE; ++j)
                if (best.id == j*WAVE+lane) scores[j] = -INFINITY;
        }
        if (!lane) for (int r = 0; r < USED; ++r) {
            const float weight = b.prob[b.ids[r]]/fmaxf(float(sum), 0x1p-14f);
            b.scaled_weight[r] = weight*a.expert_scale;
        }
    }

    // Plain output rows. Each lane expands its own 32-weight block
    // and forms an exact integer dot with the quantized activation.
    template<bool Down>
    __device__ void expert(mx_matrix w) {
        constexpr int width = order::lanes(Down ? order::expert_down : order::expert_up);
        constexpr int rows = Down ? LATENT : LOCAL_EXP;
        constexpr int groups = (Down ? LOCAL_EXP : LATENT)/32;
        static_assert(groups <= width);
        auto & b = *p.b;
        const int lane = tid()%width;
        for (int i = tid()/width; i < USED*rows; i += size()/width) {
            const int r = i/rows;
            const auto & x = Down ? b.exp_input[r] : b.input;
            float v = 0;
            if (lane < groups) {
                const int at = (b.ids[r]*rows + i%rows)*groups+lane;
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const unsigned pair = w.values[16*at+j];
                    dot += ref_low2[pair&15]*x.values[lane*32+j] + ref_low2[pair>>4]*x.values[lane*32+j+16];
                }
                v = fmaf(float(dot), ref_exponent(w.exponents[at])*x.scales[lane], v);
            }
            for (int d = width/2; d; d /= 2) v += __shfl_xor(v, d, width);
            if (!lane) (Down ? b.exp_down : b.exp_up)[i] = v;
        }
        bar();
    }

    __device__ void routed(const ref_layer & l, int layer) {
        static_assert(order::cpu<order::expert_sum>);
        auto & b = *p.b;
        f32(l.router, b.routed, b.prob, NE, 1.f);
        pack(b.routed, D);
        for (int i = tid(); i < NE; i += size()) b.prob[i] = 1.f/(1.f+ref_scalar_exp(-b.prob[i]));
        project(l.latent_down, b.latent);
        bar();
        if (tid() < WAVE) route(l, layer);
        pack(b.latent, LATENT);
        expert<false>(l.exp_up);
        pack(b.exp_up, LOCAL_EXP, true, USED);
        expert<true>(l.exp_down);
        for (int j = tid(); j < LATENT; j += size()) {
            float sum = 0;
            for (int r = 0; r < USED; ++r) sum = fmaf(b.exp_down[r*LATENT+j], b.scaled_weight[r], sum);
            p.x->part[j] = sum;
        }
        bar();
        exchange(LATENT, nullptr);
        if (tid() < WAVE) norm(p.x->update, b.latent, LATENT, a.rms, l.routed_norm);
        bar();
        pack(b.latent+a.rank*(LATENT/2), LATENT/2);
        project(l.latent_up, b.latent_part);
        bar();
    }

    __device__ void block(int i) {
        const auto & l = a.layers[i];
        auto & b = *p.b;
        if (l.shortcut) read(l.shortcut, l.pre_exp_norm, b.routed);
        read(l.attn.read, l.attn.norm, b.xn);
        pack(b.xn, D);
        if (l.state) gdp(l);
        else mqa(l);
        project(l.out, p.x->part);
        bar();
        exchange(D, &l.attn);

        if (l.ffn.read) {
            if (l.shortcut) routed(l, i);
            read(l.ffn.read, l.ffn.norm, b.xn);
            pack(b.xn, D);
            project(l.up, b.ff);
            bar();
            pack(b.ff, l.up.rows, true);
            project(l.down, p.x->part);
            bar();
            if (l.shortcut) {
                static_assert(order::cpu<order::shared_latent>);
                for (int j = tid(); j < D; j += size()) p.x->part[j] += b.latent_part[j];
                bar();
            }
            exchange(D, &l.ffn);
        }
        // The arena reserves at least 128 rows. The next HC read has
        // a barrier before any stream can change, even at the head.
        if (a.trace)
            for (int j = tid(); j < HC*D; j += size()) p.b[i+1].streams[j] = b.streams[j];
    }

    __device__ void head() {
        read(a.head_read, a.head_norm, p.b->xn);
        pack(p.b->xn, D);
        project(a.head, p.logits);
        bar();
        ++ticket;
        if (tid() < WAVE) {
            ref_choice best{-INFINITY, VOCAB};
            for (int i = tid(); i < LOCAL_VOCAB; i += WAVE)
                best = better(best, {p.logits[i], a.rank*LOCAL_VOCAB+i});
            for (int d = WAVE/2; d; d /= 2)
                best = better(best, {__shfl_xor(best.score,d), __shfl_xor(best.id,d)});
            if (!tid()) {
                auto & result = a.control->result;
                const auto f = flags();
                a.peer->head = best;
                qz_xflag(f, ticket);
                qz_xwait(f, ticket);
                const auto other = a.mine->head;
                result.winner = a.rank ? better(other, best) : better(best, other);
                result.barriers = generation-a.pos*BARRIER_STRIDE;
                result.ticket = ticket;
            }
        }
    }
};

__global__ void __launch_bounds__(CYCLE_THREADS, 1) m5_cycle(cycle_args a) {
    __shared__ cycle_row row;
    if (!threadIdx.x) row = a.row;
    __syncthreads();
    // Valid positions are below 2^20. Reserving 2^11 generations per
    // token avoids a memset launch between successive resident grids.
    cycle_grid g{a, row, a.pos*BARRIER_STRIDE, a.ticket};
    for (int i = g.tid(); i < D; i += g.size()) {
        const int at = a.id*D+i;
        const float x = __half2float(a.embedding.scales[at/32])*float(a.embedding.values[at]);
        for (int s = 0; s < HC; ++s) row.b->streams[s*D+i] = x;
    }
    g.bar();
    for (int i = 0; i < NL; ++i) g.block(i);
    g.head();
}

// No work is enqueued on either card until both grids have been sized.
// Limit the persistent grid to one block per CU even if more would fit.
inline int launch_cycle(ref_engine & e, int id, int pos, bool trace) {
    if (pos < 0 || pos >= e.capacity || pos >= (1<<20))
        throw std::runtime_error("decode context exceeded");
    for (auto & k : e.card) if (!k.cycle_blocks) {
        k.on();
        int active, cu;
        ref_check(hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, k.dev), "cycle CU count");
        ref_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, m5_cycle, CYCLE_THREADS, 0), "cycle residency");
        if (active < 1 || cu < 1) throw std::runtime_error("no resident Mistral5 decode grid");
        k.cycle_blocks = cu;
    }
    for (int c = 0; c < 2; ++c) {
        auto & k = e.card[c];
        k.on();
        cycle_args args{{k.rows, k.exchange, k.scores, k.index_scores, k.logits, k.keep, k.ties},
                        k.device_layers, k.embedding, k.head, k.head_read, k.head_norm,
                        e.link.inbox[c], e.link.inbox[c^1], k.control, c, id, pos, e.link.ticket,
                        e.hp.rms_eps, e.hp.ln_eps, e.hp.ssm_decay_min, e.hp.expert_scale, trace};
        m5_cycle<<<k.cycle_blocks,CYCLE_THREADS>>>(args);
        ref_check(hipGetLastError(), "m5_cycle");
        ++k.cycle_launches;
    }
    cycle_result out[2];
    for (int c = 0; c < 2; ++c) {
        auto & k = e.card[c];
        k.on();
        ref_check(hipMemcpy(out+c, &k.control->result, sizeof(cycle_result), hipMemcpyDeviceToHost), "cycle result");
        if (out[c].error[1]) throw std::runtime_error("cycle exchange timeout on rank " + std::to_string(c) +
            " at ticket " + std::to_string(unsigned(out[c].error[3])));
        if (out[c].barriers >= BARRIER_STRIDE || out[c].ticket != e.link.ticket+101u)
            throw std::runtime_error("unexpected cycle barrier or exchange count");
    }
    if (memcmp(&out[0].winner, &out[1].winner, sizeof(ref_choice)) || unsigned(out[0].winner.id) >= VOCAB)
        throw std::runtime_error("unequal or invalid cycle winner");
    e.link.ticket = out[0].ticket;
    return out[0].winner.id;
}

// Opt-in in-process oracle. R1 uses a different activation row. Restore
// recurrent inputs and tie counters and poison the newly written KV row
// and logits, so missing stores cannot inherit R1's answer. Only the
// cycle's state survives into the next token.
struct cycle_check {
    using bytes = std::vector<unsigned char>;
    struct snapshot {
        bytes state, history, ties, logits;
        struct kv { bytes key, value, index; } cache[NL];
    } saved[2];
    std::vector<float> trace;
    int pos;

    static bytes read(const void * device, size_t n) {
        bytes data(n);
        ref_check(hipMemcpy(data.data(), device, n, hipMemcpyDeviceToHost), "MSCHK read");
        return data;
    }
    static void restore(void * device, const bytes & data) {
        ref_check(hipMemcpy(device, data.data(), data.size(), hipMemcpyHostToDevice), "MSCHK restore");
    }
    template<class T> bytes cache(T * rows) const {
        auto data = read(rows, (pos+1)*sizeof(T));
        ref_check(hipMemset(rows+pos, 0xff, sizeof(T)), "MSCHK invalidate new KV row");
        return data;
    }
    void compare(int i, int c, const char * name, const void * device, const void * ref, size_t n) const {
        const auto data = read(device, n);
        auto * expected = static_cast<const unsigned char *>(ref);
        auto diff = std::mismatch(data.begin(), data.end(), expected);
        if (diff.first != data.end()) {
            const auto offset = diff.first-data.begin();
            throw std::runtime_error("MSCHK pos " + std::to_string(pos) + " block " + std::to_string(i) +
                " rank " + std::to_string(c) + " " + name + " byte " + std::to_string(offset) +
                " R1=" + std::to_string(*diff.second) + " cycle=" + std::to_string(*diff.first));
        }
    }

    int run(ref_engine & e, int id, int position, int row) {
        pos = position;
        trace.resize(2*NL*HC*D);
        for (int c = 0; c < 2; ++c) {
            auto & k = e.card[c];
            auto & s = saved[c];
            k.on();
            s.state = read(k.state, GDP_LAYERS*sizeof(*k.state));
            s.history = read(k.history, GDP_LAYERS*sizeof(*k.history));
            s.ties = read(k.ties, NL*sizeof(*k.ties));
        }
        const int expected = e.token(id, pos, row, 1, trace.data());
        for (int c = 0; c < 2; ++c) {
            auto & k = e.card[c];
            auto & s = saved[c];
            k.on();
            auto rewind = [&](void * ptr, bytes & input) {
                auto output = read(ptr, input.size());
                restore(ptr, input);
                input.swap(output);
            };
            rewind(k.state, s.state);
            rewind(k.history, s.history);
            rewind(k.ties, s.ties);
            for (int i = 0; i < NL; ++i) {
                const auto & kv = k.layers[i].cache;
                if (kv.key) s.cache[i] = {cache(kv.key), cache(kv.value), cache(kv.index)};
            }
            s.logits = read(k.logits, LOCAL_VOCAB*sizeof(float));
            ref_check(hipMemset(k.logits, 0xff, s.logits.size()), "MSCHK invalidate logits");
        }
        const int next = launch_cycle(e, id, pos, true);
        int gdp_slot[2] = {};
        for (int i = 0; i <= NL; ++i) for (int c = 0; c < 2; ++c) {
            auto & k = e.card[c];
            const auto & s = saved[c];
            k.on();
            auto check = [&](const char * name, const void * ptr, const bytes & ref) {
                compare(i, c, name, ptr, ref.data(), ref.size());
            };
            if (i == NL) {
                check("logits", k.logits, s.logits);
                continue;
            }
            const auto & l = k.layers[i];
            compare(i, c, "streams", k.rows[i+1].streams, trace.data()+(i*2+c)*HC*D, HC*D*sizeof(float));
            if (l.state) {
                const int slot = gdp_slot[c]++;
                compare(i, c, "state", l.state, s.state.data()+slot*sizeof(*k.state), sizeof(*k.state));
                compare(i, c, "history", l.history, s.history.data()+slot*sizeof(*k.history), sizeof(*k.history));
            } else {
                check("keys", l.cache.key, s.cache[i].key);
                check("values", l.cache.value, s.cache[i].value);
                check("index keys", l.cache.index, s.cache[i].index);
            }
            compare(i, c, "ties", k.ties+i, s.ties.data()+i*sizeof(router_ties), sizeof(router_ties));
        }
        if (next != expected) throw std::runtime_error("MSCHK greedy ID mismatch at pos " + std::to_string(pos));
        return next;
    }
};

inline int decode_token(ref_engine & e, int id, int pos, int row) {
    if (qz_env_on("QZ_M5_MSCHK") || !e.tap_dir.empty())
        return cycle_check{}.run(e, id, pos, row);
    return launch_cycle(e, id, pos, false);
}
