// Dense prefill panels. Included inside namespace m5 after the R1 kernels.
// Use the shared tiles and Qwen4's coalesced FP32 epilogue unmodified.
// All projection destinations are local. The TP2 exchange pushes from here.
#pragma once
#include "kernels/dev.h"
#include "kernels/pf_gemm_sm.h"
#include "../qwen4/qwen4_gemm.h"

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

__device__ __forceinline__ __amdgpu_buffer_rsrc_t m5_buf_rsrc(const void * p, uint32_t bytes) {
    const uint64_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(uint32_t(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(uint32_t(a >> 32));
    const uint32_t nb = __builtin_amdgcn_readfirstlane(bytes);
    const uintptr_t u = (uint64_t(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void *>(u), (short)0, nb, 0x00027000);
}

// 32x32 FP32 router tile, 1024 threads (16 waves = 32 sub-waves of 32 lanes,
// 4x8 output microtile per sub-wave). Raw buffer loads stage 32x64 X and W
// chunks into 16 KB LDS; each dot preserves R1's stride-32 FMA chains and
// ref_f32_dot_sum's 16,8,4,1,2 shuffle tree.
__global__ void __launch_bounds__(1024, 1)
router_gemm(const float * __restrict__ w, const float * __restrict__ x, float * __restrict__ y, int m) {
    static_assert(order::cpu<order::router_dot>);
    static_assert(NE % 32 == 0 && D % 64 == 0);
    constexpr int BK = 64, GG = 4;
    __shared__ float sBuf[2][32][BK]; // 0 = X, 1 = W

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 1024);
    const int lane = tid & 31;
    const int sw = tid >> 5;
    const int tm0 = (sw >> 2) * 4;
    const int tn0 = (sw & 3) * 8;

    const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = GG * gx;
    const int fy = (lin / per) * GG;
    const int gs = min((int)gridDim.y - fy, GG), r = lin - (fy / GG) * per;
    const int bx = r / gs, by = fy + r % gs;
    const int m0 = by * 32, n0 = bx * 32;

    const int load_w = __builtin_amdgcn_readfirstlane(tid) >= 512 ? 1 : 0;
    const int lid = tid & 511;
    const int lr = lid >> 4;
    const int lc4 = (lid & 15) << 2;
    const bool x_ok = (m0 + lr) < m;

    const void * base = load_w ? (const void *)(w + size_t(n0) * D)
                               : (const void *)(x + size_t(m0) * LD);
    const uint32_t nbytes = load_w ? uint32_t(32 * D * 4)
                                   : uint32_t(min(32, max(0, m - m0)) * LD * 4);
    const auto rsrc = m5_buf_rsrc(base, nbytes);
    const unsigned voff = load_w ? (unsigned(lr * D + lc4) * 4u)
                                 : (x_ok ? (unsigned(lr * LD + lc4) * 4u) : 0xffffffffu);

    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    u32x4 pv = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0u, 0);

    float sum[4][8] = {};
    auto compute = [&]() {
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            float a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = sBuf[0][tm0 + j][ks + lane];
            float b_cur = sBuf[1][tn0][ks + lane];
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                float b_next;
                if (l + 1 < 8) b_next = sBuf[1][tn0 + l + 1][ks + lane];
                #pragma unroll
                for (int j = 0; j < 4; ++j) sum[j][l] = fmaf(a[j], b_cur, sum[j][l]);
                if (l + 1 < 8) b_cur = b_next;
            }
        }
    };

    #pragma unroll 1
    for (int k0 = 0; k0 < D; k0 += BK) {
        *(u32x4 *)&sBuf[load_w][lr][lc4] = pv;
        __syncthreads();
        if (k0 + BK < D)
            pv = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, unsigned(k0 + BK) * 4u, 0);
        compute();
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = m0 + tm0 + j;
        if (row >= m) break;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float dot = ref_f32_dot_sum(sum[j][l]);
            if (!lane) y[size_t(row) * LD + n0 + tn0 + l] = dot;
        }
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
        if (checks.size() >= buffers::max_checks) throw std::runtime_error("too many GEMM checks");
        checks.push_back({layer, name, cols, offset});
        compared += int64_t(m) * cols;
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
        router_gemm<<<dim3(NE / 32, (m + 31) / 32), 1024>>>(l.router, k.rows->routed, k.rows->prob, m);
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
