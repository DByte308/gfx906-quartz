// Dense prefill panels. Included inside namespace m5 after the R1 kernels.
// Use the shared tiles and Qwen4's coalesced FP32 epilogue unmodified.
// All projection destinations are local. The TP2 exchange pushes from here.
#pragma once
#include "kernels/dev.h"
#include "kernels/pf_gemm_sm.h"
#include "../qwen4/qwen4_gemm.h"

static_assert(PF_MT == GEMM_TILE);
static_assert(order::dense == order::kind::block32_fma);
static_assert(sizeof(activations) % 16 == 0 && sizeof(exchange_row) % 16 == 0);
constexpr int LD = sizeof(activations) / sizeof(float);
constexpr int XLD = sizeof(exchange_row) / sizeof(float);

// [K/128][Mp][128] and [K/128][Mp][4]. pf_quant_unit uses the inverse
// of max/127. R1 divides 127 by the original maximum before rounding.
__global__ void pack_q8(const float * src, int k, int m, int mp, int8_t * q, float * scales) {
    const int row = blockIdx.x;
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const float v = row < m ? src[row * LD + j] : 0.f;
        float mx = fabsf(v);
        for (int d = 16; d; d /= 2) mx = fmaxf(mx, __shfl_xor(mx, d, 32));
        const int off = (j / 128 * mp + row) * 128 + j % 128;
        if (!(j % 32)) scales[off / 32] = __half2float(__float2half_rn(mx / 127.f));
        q[off] = (int8_t) nearbyintf(v * (mx ? 127.f / mx : 0.f));
    }
}

// Each 32-lane group reuses four weight rows across four tokens. Each
// dot retains R1's stride-32 FMA chains and final 16,8,4,1,2 shuffle tree.
__global__ void router_gemm(const float * w, const float * x, float * y, int m) {
    static_assert(order::cpu<order::router_dot>);
    const int lane = threadIdx.x % 32, t = blockIdx.y * 32 + threadIdx.x / 32 * 4;
    const int r = blockIdx.x * 4;
    if (t >= m) return;
    float sum[4][4] = {};
    for (int i = lane; i < D; i += 32) {
        float a[4], b[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] = t+j < m ? x[(t+j)*LD + i] : 0.f;
            b[j] = w[(r+j)*D + i];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 4; ++l) sum[j][l] = fmaf(a[j], b[l], sum[j][l]);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dot = ref_f32_dot_sum(sum[j][l]);
            if (!lane && t+j < m) y[(t+j)*LD + r+l] = dot;
        }
}

struct dense_panel {
    engine_card & k;
    int m, mp;
    int8_t * q;
    float * scales;
    bool check;
    struct projection { int layer; const char * name; int cols, offset; };
    std::vector<projection> checks;
    int64_t compared = 0;

    dense_panel(engine_card & card, int rows, bool verify)
        : k(card), m(rows), mp((m + PF_MT - 1) / PF_MT * PF_MT),
          q((int8_t *) k.packed), scales((float *) (q + mp * LOCAL_FF)), check(verify) {
        if (check) {
            k.on();
            ref_check(hipMemset(k.gemm_checks, 0x7f, buffers::max_checks * sizeof(int)), "clear GEMM checks");
        }
    }

    // The reference consumes the original FP32 input through its own Q8
    // conversion. Compare in stream order before any activation or reuse.
    void pack(const float * src, int cols) {
        pack_q8<<<mp, 256>>>(src, cols, m, mp, q, scales);
        if (check)
            ref_quantize<<<dim3(cols / 32, m), 32>>>(src, &k.rows->input, LD, sizeof(activations));
    }

    int * record(int layer, const char * name, int cols, int offset = 0) {
        compared += int64_t(m) * cols;
        // MoE check projects the same panels twice. Both passes use
        // atomicMin on the same row/channel coordinate, so one sticky
        // mismatch slot per distinct panel covers both without a reset.
        for (size_t i = checks.size(); i && checks[i-1].layer == layer; --i) {
            const auto & p = checks[i-1];
            if (p.offset == offset && p.cols == cols && !strcmp(p.name, name))
                return k.gemm_checks + (i-1);
        }
        if (checks.size() >= buffers::max_checks) throw std::runtime_error("too many GEMM checks");
        checks.push_back({layer, name, cols, offset});
        return k.gemm_checks + checks.size() - 1;
    }

    void project(int layer, const char * name, q8_matrix w, float * dst, int ldc = LD, int offset = 0) {
        const int n = w.rows, cols = w.cols;
        const auto * weight = (const char *) w.values;
        const int nt = mp / PF_MT;
        p4_gemm_launch op{m, nullptr, q, scales, mp, weight, w.scales, cols, cols, dst, ldc, n, 0, nullptr};
        // gfx906 timings on the actual TP2 widths. The K=384 latent
        // slice needs CH=4 even on an eight-token tile.
        if (m <= 8 && cols % 256)
            pf_gemm_sm_do<0, 8, 64, 4>(m, nullptr, q, scales, mp, weight, w.scales, cols, cols, dst, ldc, n, 0, 0);
        else if (m <= 32 || (m <= 64 && n <= 1024) || n == 2304 || n == 4608)
            pf_gemm_sm_go<0>(nt, m, dim3((n+63)/64, nt), nullptr, q, scales, mp,
                             weight, w.scales, cols, cols, dst, ldc, n, 0, 0);
        else if (n == HEADS)
            pf_gemm_sm_do<0, 32, 16, 8>(m, nullptr, q, scales, mp, weight, w.scales, cols, cols, dst, ldc, n, 0, 0);
        else if (n <= 512) op.run<128, 32>();
        else op.dispatch();
        if (check)
            ref_matvec<order::dense, true><<<dim3((n + 31) / 32, m), 256>>>(
                w, &k.rows->input, dst, sizeof(activations), ldc, record(layer, name, n, offset));
    }

    void router(int i, const ref_layer & l) {
        router_gemm<<<dim3(NE / 4, (m+31)/32), 256>>>(l.router, k.rows->routed, k.rows->prob, m);
        if (check)
            ref_f32_project<order::router_dot><<<dim3(NE, m), 32>>>(
                l.router, k.rows->routed, k.rows->prob, 1.f, LD, record(i, "router", NE));
    }

    void finish_checks() {
        if (!check) return;
        k.on();
        std::vector<int> errors(checks.size());
        ref_check(hipMemcpy(errors.data(), k.gemm_checks, errors.size()*sizeof(int), hipMemcpyDeviceToHost), "GEMM checks");
        for (size_t i = 0; i < checks.size(); ++i) {
            if (errors[i] == 0x7f7f7f7f) continue;
            const auto & p = checks[i];
            throw std::runtime_error("GEMM mismatch on card " + std::to_string(k.dev) +
                " layer " + std::to_string(p.layer) + " " + p.name + " row " +
                std::to_string(errors[i] / p.cols) + " channel " + std::to_string(p.offset + errors[i] % p.cols));
        }
        fprintf(stderr, "mistral5: card %d rows=%d checked=%zu panels, %" PRId64 " values bit-exact vs R1\n",
                k.dev, m, checks.size(), compared);
    }
};
