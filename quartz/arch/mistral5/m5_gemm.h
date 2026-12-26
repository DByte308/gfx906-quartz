// Dense prefill panels. Included inside namespace m5 after the R1 kernels.
// Use the shared tiles and Qwen4's coalesced FP32 epilogue unmodified.
// Output tiles either push to the peer in the epilogue or feed a contiguous copy.
#pragma once
#pragma clang fp contract(off)
#include "kernels/dev.h"
#include "kernels/pf_gemm_sm.h"
#include "../qwen4/qwen4_gemm.h"

static_assert(PF_MT == GEMM_TILE);
static_assert(order::dense == order::kind::block32_fma);
static_assert(sizeof(activations) % 16 == 0 && sizeof(exchange_row) % 16 == 0);
constexpr int LD = sizeof(activations) / sizeof(float);
constexpr int XLD = sizeof(exchange_row) / sizeof(float);

__device__ __forceinline__ __amdgpu_buffer_rsrc_t m5_buf_rsrc(const void * p, uint32_t bytes) {
    const uint64_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(uint32_t(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(uint32_t(a >> 32));
    const uint32_t nb = __builtin_amdgcn_readfirstlane(bytes);
    const uintptr_t u = (uint64_t(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void *>(u), (short)0, nb, 0x00027000);
}

// Fast bit-exact activation and Q8 scale helpers shared by dense FFN pack_q8_vec4 and MoE moe_finish_up.
// Verified exhaustively on every float by tests/mistral5/moe_act.cpp.
__device__ __forceinline__ float mx_expm1_pos(float s) {
    // s = 2*x with 1 <= x < 22 => s in [2, 44), k in [3..63], fully branchless.
    const int k = int(s * 0x1.715476p+0f + .5f);
    const float hi = s - k * LN2_HI, lo = k * LN2_LO;
    const float r = hi - lo, c = (hi - r) - lo;
    const float h = .5f * r, z = h * r;
    float p = -0x1.afdb76p-23f;
    p = p * z + 0x1.0cfca8p-18f;
    p = p * z - 0x1.4ce19ap-14f;
    p = p * z + 0x1.a01a02p-10f;
    p = p * z - 0x1.111112p-5f;
    p = p * z + 1.f;
    const float q = 3.f - h * p;
    const float e = z * ((p - q) / (6.f - r * q));
    const float err = (r * (e - c) - c) - z;
    const float inv = __uint_as_float((127u - uint32_t(k)) << 23);
    const bool hi56 = k > 56;
    const float arg = hi56 ? (1.f - (err - r))
                    : (k <= 22 ? ((1.f - inv) - (err - r)) : (1.f + (r - (err + inv))));
    const float sc = __builtin_amdgcn_ldexpf(arg, k);
    return hi56 ? (sc - 1.f) : sc;
}

#define MX_MADK(a, b, K) ([&] { float r_; asm("v_madak_f32 %0, %1, %2, " #K : "=v"(r_) : "v"(a), "v"(b)); return r_; }())
__device__ __forceinline__ float mx_div(float a, float b) {
    const float i = __builtin_amdgcn_rcpf(b), q = a * i;
    return fmaf(fmaf(-b, q, a), i, q);
}
// (16 * relu_tanh(e / 16))^2 for 0 < e < 16.
__device__ __forceinline__ float mx_act_lt1(float e) {
    const float s = e * -.125f;
    const float k = __builtin_truncf(MX_MADK(s, 0x1.715476p+0f, 0xbf000000));
    const float hi = s - k * LN2_HI, lo = k * LN2_LO;
    const float r = hi - lo, c = (hi - r) - lo;
    const float h = .5f * r, z = h * r;
    float p = MX_MADK(z, -0x1.afdb76p-23f, 0x36867e54);
    p = MX_MADK(p, z, 0xb8a670cd);
    p = MX_MADK(p, z, 0x3ad00d01);
    p = MX_MADK(p, z, 0xbd088889);
    p = MX_MADK(p, z, 0x3f800000);
    const float q = 3.f - h * p;
    const float x = z * mx_div(p - q, 6.f - r * q);
    const float a = r - ((r * (x - c) - c) - z);
    const float t = __builtin_amdgcn_ldexpf(k < -1.f ? 1.f + a : a, int(k)) + fmaxf(k * .5f, -1.f);
    const float y = 16.f * mx_div(-t, t + 2.f);
    return y * y;
}
#undef MX_MADK
// Exact on [2^-119, 2^126). Below 2^-119 the FP16 scale is zero and the bytes do not matter.
__device__ __forceinline__ float mx_inv127(float m) { return m ? mx_div(127.f, m) : 0.f; }
__device__ __forceinline__ float mx_by127(float m) { const float q = m * 0x1.020408p-7f; return fmaf(fmaf(-127.f, q, m), 0x1.020408p-7f, q); }

// Nonnegative floats order like their bits. Unsigned max needs no canonicalize and folds the DPP read.
template<int C> __device__ __forceinline__ unsigned mx_dpp(unsigned x) { return __builtin_amdgcn_update_dpp(0, int(x), C, 0xF, 0xF, true); }
__device__ __forceinline__ unsigned mx_umax(unsigned a, unsigned b) { return a > b ? a : b; }
// Fast 8-lane nonnegative float max (2 DPP + 1 ds_swizzle, 0 ds_bpermute).
__device__ __forceinline__ float q8_max8(float mx) {
    unsigned u = __float_as_uint(mx);
    u = mx_umax(u, mx_dpp<0xB1>(u));
    u = mx_umax(u, mx_dpp<0x4E>(u));
    u = mx_umax(u, __builtin_amdgcn_ds_swizzle(int(u), (4 << 10) | 0x1f));
    return __uint_as_float(u);
}

// [K/128][Mp][128] and [K/128][Mp][4]. Vectorized 8-lane-per-32-element packer:
// float4 loads, DPP+swizzle 8-lane max, uint32 packed byte stores. Optional fused
// dense FFN activation (16 * relu_tanh(x / 16))^2 using wave-local positive compaction.
// Bit-identical to pack_q8.
template<bool Act = false>
__global__ void __launch_bounds__(256, 10)
pack_q8_vec4(const float * __restrict__ src, int k, int m, int mp,
             int8_t * __restrict__ q, float * __restrict__ scales) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 7;
    const bool valid = row < m;
    const auto rS  = m5_buf_rsrc(valid ? (src + size_t(row) * LD) : nullptr, valid ? uint32_t(k * 4) : 0u);
    const auto rQ  = m5_buf_rsrc(q, uint32_t(size_t(k >> 7) * mp * 128u));
    const auto rSc = m5_buf_rsrc(scales, uint32_t(size_t(k >> 7) * mp * 16u));
    __shared__ float sm_q[Act ? 4 : 1][Act ? 256 : 1];
    float * queue = Act ? sm_q[tid >> 6] : nullptr;
    const int wlane = tid & 63;

    for (int g = tid >> 3; g < (k >> 5); g += 32) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        float mx = 0.f;
        if constexpr (Act) {
            if (valid) {
                const auto v = __builtin_amdgcn_raw_buffer_load_b128(rS, unsigned((g * 32 + lane * 4) * 4), 0, 0);
                a[0] = __uint_as_float(v[0]); a[1] = __uint_as_float(v[1]);
                a[2] = __uint_as_float(v[2]); a[3] = __uint_as_float(v[3]);
            }
            unsigned at_pack = 0u, pmask = 0u;
            int n = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool p = valid && a[j] > 0.f;
                const unsigned long long b = __ballot(p);
                const unsigned at = unsigned(n) + __builtin_amdgcn_mbcnt_hi(unsigned(b >> 32), __builtin_amdgcn_mbcnt_lo(unsigned(b), 0));
                if (p) { queue[at] = a[j]; pmask |= (1u << j); }
                at_pack |= (at & 255u) << (8 * j);
                n += __popcll(b);
            }
            #pragma unroll 1
            for (int idx = wlane; idx - wlane < n; idx += 64) {
                if (idx >= n) continue;
                const float x = queue[idx];
                float y = mx_act_lt1(x);
                if (__builtin_expect(x >= 16.f, 0)) {
                    const float t = x >= 352.f ? 16.f : 16.f * (1.f - 2.f / (mx_expm1_pos(x * .125f) + 2.f));
                    y = t * t;
                }
                queue[idx] = y;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = (pmask & (1u << j)) ? queue[(at_pack >> (8 * j)) & 255u] : 0.f;
                mx = fmaxf(mx, a[j]);
            }
        } else if (valid) {
            const auto v = __builtin_amdgcn_raw_buffer_load_b128(rS, unsigned((g * 32 + lane * 4) * 4), 0, 0);
            a[0] = __uint_as_float(v[0]); a[1] = __uint_as_float(v[1]);
            a[2] = __uint_as_float(v[2]); a[3] = __uint_as_float(v[3]);
            mx = fmaxf(fmaxf(fabsf(a[0]), fabsf(a[1])), fmaxf(fabsf(a[2]), fabsf(a[3])));
        }
        mx = q8_max8(mx);

        const int blk = (g >> 2) * mp + row;
        const int sub = g & 3;
        if (!lane)
            __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(__half2float(__float2half_rn(mx_by127(mx)))),
                                                  rSc, unsigned((blk * 4 + sub) * 4), 0, 0);
        const float inv = (mx >= 0x1p-119f && (Act || mx < 0x1p126f)) ? mx_inv127(mx) : (mx ? 127.f / mx : 0.f);
        unsigned bits = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Act) {
                bits |= (__float_as_uint(a[j] * inv + 12582912.f) & 255u) << (8 * j);
            } else {
                bits |= (unsigned(int(nearbyintf(a[j] * inv))) & 255u) << (8 * j);
            }
        }
        __builtin_amdgcn_raw_buffer_store_b32(bits, rQ, unsigned(blk * 128 + sub * 32 + lane * 4), 0, 0);
    }
}

// Fused LayerNorm(D=3072) + pack_q8_vec4 for sparse MQA index_q input.
// Batches 32 rows per workgroup so 32 lanes of wave 0 run the exact serial FP64
// mean and 8-element butterfly variance sums in parallel (phased 8.9 KB LDS, 49 VGPR).
__global__ void __launch_bounds__(256)
layer_norm_pack_q8(const float * __restrict__ x, float eps,
                   const float * __restrict__ weight, const float * __restrict__ bias,
                   int m, int mp, int8_t * __restrict__ q, float * __restrict__ scales) {
    static_assert(order::cpu<order::layer_norm>);
    static_assert(D == 3072);
    constexpr int ROWS = 32, CHUNK = 64, F4 = CHUNK / 4; // 16 float4s/row/phase
    __shared__ float4 sm[ROWS][F4 + 1]; // 8704 B (padded to avoid bank conflicts)
    __shared__ float smean[ROWS], sscale[ROWS];

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * ROWS;

    // Pass 1: exact serial FP64 mean for all 32 rows in parallel (Wave 0 lanes 0..31)
    double sum = 0.0;
    const int lr = tid / F4, lc = tid % F4;
    constexpr int rstep = 256 / F4; // 8 rows per iter
    #pragma unroll 1
    for (int base = 0; base < D; base += CHUNK) {
        #pragma unroll
        for (int r = lr; r < ROWS; r += rstep) {
            const int gr = row0 + r;
            sm[r][lc] = (gr < m) ? *(const float4 *)(x + size_t(gr) * LD + base + lc * 4)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        if (tid < ROWS && row0 + tid < m) {
            #pragma unroll 4
            for (int c = 0; c < F4; ++c) {
                const float4 v = sm[tid][c];
                sum += double(v.x); sum += double(v.y); sum += double(v.z); sum += double(v.w);
            }
        }
        __syncthreads();
    }
    if (tid < ROWS) smean[tid] = (row0 + tid < m) ? (float(sum) / D) : 0.f;
    __syncthreads();

    // Pass 2: exact 8-group butterfly variance + serial FP64 sum across 384 groups (6 phases)
    constexpr int GCHUNK = 64;
    double ss = 0.0;
    const int gr_l = tid / GCHUNK, gc_l = tid % GCHUNK;
    constexpr int gr_step = 256 / GCHUNK;
    float * sm_f = &sm[0][0].x;
    constexpr int sm_stride = (F4 + 1) * 4;
    #pragma unroll 1
    for (int gbase = 0; gbase < D / 8; gbase += GCHUNK) {
        #pragma unroll
        for (int r = gr_l; r < ROWS; r += gr_step) {
            const int gr = row0 + r;
            if (gr < m) {
                const float mean = smean[r];
                const int off = (gbase + gc_l) * 8;
                const float4 a = *(const float4 *)(x + size_t(gr) * LD + off);
                const float4 b = *(const float4 *)(x + size_t(gr) * LD + off + 4);
                const float d0 = a.x - mean, d1 = a.y - mean, d2 = a.z - mean, d3 = a.w - mean;
                const float d4 = b.x - mean, d5 = b.y - mean, d6 = b.z - mean, d7 = b.w - mean;
                sm_f[r * sm_stride + gc_l] =
                    ((d0 * d0 + d4 * d4) + (d2 * d2 + d6 * d6)) +
                    ((d1 * d1 + d5 * d5) + (d3 * d3 + d7 * d7));
            }
        }
        __syncthreads();
        if (tid < ROWS && row0 + tid < m) {
            #pragma unroll 4
            for (int c = 0; c < GCHUNK; ++c)
                ss += double(sm_f[tid * sm_stride + c]);
        }
        __syncthreads();
    }
    if (tid < ROWS) sscale[tid] = (row0 + tid < m) ? (1.f / sqrtf(float(ss / D) + eps)) : 0.f;
    __syncthreads();

    // Pass 3: normalize + Q8_0 pack for all 32 rows (keeps VGPRs <= 49 for 4 W/S)
    const int lane = tid & 7;
    const int g0 = tid >> 3;
    for (int r = 0; r < ROWS; ++r) {
        const int row = row0 + r;
        if (row >= mp) break;
        const bool valid = row < m;
        const float mean = smean[r];
        const float scale = sscale[r];
        const float * srow = x + size_t(row) * LD;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int g = g0 + it * 32;
            float a[4] = {0.f, 0.f, 0.f, 0.f};
            float mx = 0.f;
            if (valid) {
                const int base = g * 32 + lane * 4;
                const float4 xv = *(const float4 *)(srow + base);
                const float4 wv = *(const float4 *)(weight + base);
                const float4 bv = *(const float4 *)(bias + base);
                a[0] = ((xv.x - mean) * scale) * wv.x + bv.x;
                a[1] = ((xv.y - mean) * scale) * wv.y + bv.y;
                a[2] = ((xv.z - mean) * scale) * wv.z + bv.z;
                a[3] = ((xv.w - mean) * scale) * wv.w + bv.w;
                #pragma unroll
                for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fabsf(a[j]));
            }
            mx = q8_max8(mx);
            const int blk = (g >> 2) * mp + row;
            const int sub = g & 3;
            if (!lane) scales[blk * 4 + sub] = __half2float(__float2half_rn(mx_by127(mx)));
            const float inv = (mx >= 0x1p-119f && mx < 0x1p126f) ? mx_inv127(mx) : (mx ? 127.f / mx : 0.f);
            unsigned bits = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                bits |= (unsigned(int(nearbyintf(a[j] * inv))) & 255u) << (8 * j);
            *(unsigned *)(q + size_t(blk) * 128 + sub * 32 + lane * 4) = bits;
        }
    }
}

// 16-token x 4-head FP32 index_weight GEMM (256 threads = 8 sub-waves of 32 lanes,
// 2x4 output microtile per sub-wave, BK=64 in 5 KB LDS). Preserves ref_f32_project
// stride-32 FMA chains and ref_f32_dot_sum shuffle order bit-identically.
__global__ void __launch_bounds__(256)
index_weight_gemm(const float * __restrict__ w, const float * __restrict__ x,
                  float * __restrict__ y, float scale, int m) {
    static_assert(order::cpu<order::index_proj>);
    static_assert(IDX_HEADS == 4 && D % 64 == 0);
    constexpr int BK = 64;
    __shared__ float sX[16][BK];
    __shared__ float sW[4][BK];

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 256);
    const int lane = tid & 31;
    const int sw = tid >> 5;
    const int tm0 = sw * 2;
    const int m0 = blockIdx.x * 16;

    const int lr = tid >> 4;
    const int lc4 = (tid & 15) << 2;
    const bool x_ok = (m0 + lr) < m;
    const bool load_w = __builtin_amdgcn_readfirstlane(tid) < 64;

    const auto rX = m5_buf_rsrc(x + size_t(m0) * LD, uint32_t(min(16, max(0, m - m0)) * LD * 4));
    const auto rW = m5_buf_rsrc(w, uint32_t(4 * D * 4));
    const unsigned x_voff = x_ok ? unsigned(lr * LD + lc4) * 4u : 0xffffffffu;
    const unsigned w_voff = unsigned(lr * D + lc4) * 4u;

    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    u32x4 px = __builtin_amdgcn_raw_buffer_load_b128(rX, x_voff, 0u, 0);
    u32x4 pw = load_w ? __builtin_amdgcn_raw_buffer_load_b128(rW, w_voff, 0u, 0) : u32x4{0, 0, 0, 0};

    float sum[2][4] = {};
    #pragma unroll 1
    for (int k0 = 0; k0 < D; k0 += BK) {
        *(u32x4 *)&sX[lr][lc4] = px;
        if (load_w) *(u32x4 *)&sW[lr][lc4] = pw;
        __syncthreads();
        if (k0 + BK < D) {
            px = __builtin_amdgcn_raw_buffer_load_b128(rX, x_voff, unsigned(k0 + BK) * 4u, 0);
            if (load_w) pw = __builtin_amdgcn_raw_buffer_load_b128(rW, w_voff, unsigned(k0 + BK) * 4u, 0);
        }
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            const float a0 = sX[tm0][ks + lane], a1 = sX[tm0 + 1][ks + lane];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float b = sW[l][ks + lane];
                sum[0][l] = fmaf(a0, b, sum[0][l]);
                sum[1][l] = fmaf(a1, b, sum[1][l]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int row = m0 + tm0 + j;
        if (row >= m) break;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dot = ref_f32_dot_sum(sum[j][l]);
            if (!lane) y[size_t(row) * LD + l] = dot * scale;
        }
    }
}

// Software-pipelined 4x8 outer product over 4 ks steps of BK=128 with STRIDE=144
// (0% LDS bank conflicts on ds_read2_b32, all immediate offsets <= 240 -> 0 v_add_u32,
// 12 scratch VGPRs v52..v63 -> 64 VGPR total, 0 scratch, 0 spills).
__device__ __forceinline__ void router_ks4_pipe(
    float (&s)[4][8], unsigned aa0, unsigned aa2, unsigned ab0, unsigned ab2, unsigned ab4, unsigned ab6) {
    #define RG_FMA4(a0,a1,a2,a3, c0,c1,c2,c3, b) \
        "v_fmac_f32 %[" #c0 "], " #a0 ", " #b "\n\t" \
        "v_fmac_f32 %[" #c1 "], " #a1 ", " #b "\n\t" \
        "v_fmac_f32 %[" #c2 "], " #a2 ", " #b "\n\t" \
        "v_fmac_f32 %[" #c3 "], " #a3 ", " #b "\n\t"

    #define RG_KS_MID(a0,a1,a2,a3, na0,na1,na2,na3, o0,o1, no0,no1) \
        "s_waitcnt lgkmcnt(1)\n\t" \
        RG_FMA4(a0,a1,a2,a3, s00,s10,s20,s30, v60) \
        RG_FMA4(a0,a1,a2,a3, s01,s11,s21,s31, v61) \
        "ds_read2_b32 v[60:61], %[ab4] offset0:" #o0 " offset1:" #o1 "\n\t" \
        "s_waitcnt lgkmcnt(1)\n\t" \
        RG_FMA4(a0,a1,a2,a3, s02,s12,s22,s32, v62) \
        RG_FMA4(a0,a1,a2,a3, s03,s13,s23,s33, v63) \
        "ds_read2_b32 v[62:63], %[ab6] offset0:" #o0 " offset1:" #o1 "\n\t" \
        "ds_read2_b32 v[" #na0 ":" #na1 "], %[aa0] offset0:" #no0 " offset1:" #no1 "\n\t" \
        "ds_read2_b32 v[" #na2 ":" #na3 "], %[aa2] offset0:" #no0 " offset1:" #no1 "\n\t" \
        "s_waitcnt lgkmcnt(3)\n\t" \
        RG_FMA4(a0,a1,a2,a3, s04,s14,s24,s34, v60) \
        RG_FMA4(a0,a1,a2,a3, s05,s15,s25,s35, v61) \
        "ds_read2_b32 v[60:61], %[ab0] offset0:" #no0 " offset1:" #no1 "\n\t" \
        "s_waitcnt lgkmcnt(3)\n\t" \
        RG_FMA4(a0,a1,a2,a3, s06,s16,s26,s36, v62) \
        RG_FMA4(a0,a1,a2,a3, s07,s17,s27,s37, v63) \
        "ds_read2_b32 v[62:63], %[ab2] offset0:" #no0 " offset1:" #no1 "\n\t"

    asm volatile(
        "ds_read2_b32 v[52:53], %[aa0] offset0:0 offset1:144\n\t"
        "ds_read2_b32 v[54:55], %[aa2] offset0:0 offset1:144\n\t"
        "ds_read2_b32 v[60:61], %[ab0] offset0:0 offset1:144\n\t"
        "ds_read2_b32 v[62:63], %[ab2] offset0:0 offset1:144\n\t"
        RG_KS_MID(v52,v53,v54,v55, 56,57,58,59,  0,144, 32,176)
        RG_KS_MID(v56,v57,v58,v59, 52,53,54,55, 32,176, 64,208)
        RG_KS_MID(v52,v53,v54,v55, 56,57,58,59, 64,208, 96,240)
        "s_waitcnt lgkmcnt(1)\n\t"
        RG_FMA4(v56,v57,v58,v59, s00,s10,s20,s30, v60)
        RG_FMA4(v56,v57,v58,v59, s01,s11,s21,s31, v61)
        "ds_read2_b32 v[60:61], %[ab4] offset0:96 offset1:240\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        RG_FMA4(v56,v57,v58,v59, s02,s12,s22,s32, v62)
        RG_FMA4(v56,v57,v58,v59, s03,s13,s23,s33, v63)
        "ds_read2_b32 v[62:63], %[ab6] offset0:96 offset1:240\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        RG_FMA4(v56,v57,v58,v59, s04,s14,s24,s34, v60)
        RG_FMA4(v56,v57,v58,v59, s05,s15,s25,s35, v61)
        "s_waitcnt lgkmcnt(0)\n\t"
        RG_FMA4(v56,v57,v58,v59, s06,s16,s26,s36, v62)
        RG_FMA4(v56,v57,v58,v59, s07,s17,s27,s37, v63)
        : [s00]"+v"(s[0][0]), [s01]"+v"(s[0][1]), [s02]"+v"(s[0][2]), [s03]"+v"(s[0][3]),
          [s04]"+v"(s[0][4]), [s05]"+v"(s[0][5]), [s06]"+v"(s[0][6]), [s07]"+v"(s[0][7]),
          [s10]"+v"(s[1][0]), [s11]"+v"(s[1][1]), [s12]"+v"(s[1][2]), [s13]"+v"(s[1][3]),
          [s14]"+v"(s[1][4]), [s15]"+v"(s[1][5]), [s16]"+v"(s[1][6]), [s17]"+v"(s[1][7]),
          [s20]"+v"(s[2][0]), [s21]"+v"(s[2][1]), [s22]"+v"(s[2][2]), [s23]"+v"(s[2][3]),
          [s24]"+v"(s[2][4]), [s25]"+v"(s[2][5]), [s26]"+v"(s[2][6]), [s27]"+v"(s[2][7]),
          [s30]"+v"(s[3][0]), [s31]"+v"(s[3][1]), [s32]"+v"(s[3][2]), [s33]"+v"(s[3][3]),
          [s34]"+v"(s[3][4]), [s35]"+v"(s[3][5]), [s36]"+v"(s[3][6]), [s37]"+v"(s[3][7])
        : [aa0]"v"(aa0), [aa2]"v"(aa2), [ab0]"v"(ab0), [ab2]"v"(ab2), [ab4]"v"(ab4), [ab6]"v"(ab6)
        : "v52","v53","v54","v55","v56","v57","v58","v59","v60","v61","v62","v63"
    );
    #undef RG_KS_MID
    #undef RG_FMA4
}

// 32x32 FP32 router tile, 1024 threads (16 waves = 32 sub-waves of 32 lanes,
// 4x8 output microtile per sub-wave). Raw buffer loads stage 32x128 X and W
// chunks into 36 KB bank-conflict-free LDS (STRIDE=144, 64 VGPR -> 4 W/S,
// 0 scratch/spills); each dot preserves R1's stride-32 FMA chains and
// ref_f32_dot_sum's 16,8,4,1,2 tree.
__global__ void __launch_bounds__(1024, 1)
router_gemm(const uint16_t * __restrict__ w, const float * __restrict__ x, float * __restrict__ y, int m) {
    static_assert(order::cpu<order::router_dot>);
    static_assert(NE % 32 == 0 && D % 128 == 0);
    constexpr int BK = 128, STRIDE = 144, GG = 4;
    __shared__ alignas(16) float sA[32][STRIDE];
    __shared__ alignas(16) float sB[32][STRIDE];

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
    const uint32_t nbytes = load_w ? uint32_t(32 * D * 2)
                                   : uint32_t(min(32, max(0, m - m0)) * LD * 4);
    const auto rsrc = m5_buf_rsrc(base, nbytes);
    const unsigned voff = load_w ? (unsigned(lr * D + lc4) * 2u)
                                 : (x_ok ? (unsigned(lr * LD + lc4) * 4u) : 0xffffffffu);
    const unsigned step64 = load_w ? 128u : 256u;

    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
    u32x4 pv0{}, pv1{};
    auto prefetch = [&](unsigned k0) {
        if (load_w) {
            const unsigned soff = k0 * 2u;
            const u32x2 w0 = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff, soff, 0);
            const u32x2 w1 = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff, soff + step64, 0);
            pv0[0] = w0[0]; pv0[1] = w0[1];
            pv1[0] = w1[0]; pv1[1] = w1[1];
        } else {
            const unsigned soff = k0 * 4u;
            pv0 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, 0);
            pv1 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff + step64, 0);
        }
    };
    prefetch(0u);

    const unsigned aa0 = (unsigned)(uintptr_t)&sA[tm0][lane];
    const unsigned aa2 = (unsigned)(uintptr_t)&sA[tm0 + 2][lane];
    const unsigned ab0 = (unsigned)(uintptr_t)&sB[tn0][lane];
    const unsigned ab2 = (unsigned)(uintptr_t)&sB[tn0 + 2][lane];
    const unsigned ab4 = (unsigned)(uintptr_t)&sB[tn0 + 4][lane];
    const unsigned ab6 = (unsigned)(uintptr_t)&sB[tn0 + 6][lane];
    float sum[4][8] = {};

    #pragma unroll 1
    for (int k0 = 0; k0 < D; k0 += BK) {
        if (load_w) {
            const u32x4 t0{(pv0[0] & 0xffffu) << 16, pv0[0] & 0xffff0000u, (pv0[1] & 0xffffu) << 16, pv0[1] & 0xffff0000u};
            const u32x4 t1{(pv1[0] & 0xffffu) << 16, pv1[0] & 0xffff0000u, (pv1[1] & 0xffffu) << 16, pv1[1] & 0xffff0000u};
            *(u32x4 *)&sB[lr][lc4] = t0;
            *(u32x4 *)&sB[lr][lc4 + 64] = t1;
        } else {
            *(u32x4 *)&sA[lr][lc4] = pv0;
            *(u32x4 *)&sA[lr][lc4 + 64] = pv1;
        }
        __syncthreads();
        if (k0 + BK < D) prefetch(unsigned(k0 + BK));
        router_ks4_pipe(sum, aa0, aa2, ab0, ab2, ab4, ab6);
        __builtin_amdgcn_s_barrier();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = m0 + tm0 + j;
        if (row >= m) break;
        // Only lane zero of each half-wave stores a result. After XOR 16
        // the lower eight lanes need their +8 partners, then the lower
        // four need +4. The final two quad permutations are XOR 1, 2.
        #pragma unroll
        for (int l = 0; l < 8; l += 4) {
            float dot[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = sum[j][l+i];
                v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401f));
                v += qz_dpp<0x108>(v);
                v += qz_dpp<0x104>(v);
                v += qz_dpp<0xb1>(v);
                v += qz_dpp<0x4e>(v);
                dot[i] = v;
            }
            if (!lane) __builtin_memcpy(y + size_t(row)*LD + n0 + tn0 + l, dot, sizeof(dot));
        }
    }
}

// gfx906 ISA-scheduled 128x64 Q8_0 x Q8_0 prefill GEMM (8x4 microtile, CH=2 ping-pong).
// Exact block32_fma order: 8x v_dot4_i32_i8 seeded with 0x4b400000 (12582912.f),
// exact bias subtraction via v_subrev_f32, FP32 scale product, FP32 FMA in ascending K.
#define M5_Q8_DOT8(vd, vw0, vw1, vw2, vw3, vw4, vw5, vw6, vw7, vx0, vx1, vx2, vx3, vx4, vx5, vx6, vx7) \
    "v_dot4_i32_i8 " #vd ", " #vw0 ", " #vx0 ", %36\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw1 ", " #vx1 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw2 ", " #vx2 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw3 ", " #vx3 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw4 ", " #vx4 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw5 ", " #vx5 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw6 ", " #vx6 ", " #vd "\n\t" \
    "v_dot4_i32_i8 " #vd ", " #vw7 ", " #vx7 ", " #vd "\n\t" \
    "v_subrev_f32 " #vd ", %36, " #vd "\n\t"

#define M5_Q8_DOT_ALL4_EVEN \
    M5_Q8_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v92,v93,v94,v95,v96,v97,v98,v99) \
    M5_Q8_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v92,v93,v94,v95,v96,v97,v98,v99) \
    M5_Q8_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v92,v93,v94,v95,v96,v97,v98,v99) \
    M5_Q8_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v92,v93,v94,v95,v96,v97,v98,v99)

#define M5_Q8_DOT_ALL4_ODD \
    M5_Q8_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v100,v101,v102,v103,v104,v105,v106,v107) \
    M5_Q8_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v100,v101,v102,v103,v104,v105,v106,v107) \
    M5_Q8_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v100,v101,v102,v103,v104,v105,v106,v107) \
    M5_Q8_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v100,v101,v102,v103,v104,v105,v106,v107)

#define M5_Q8_SCALE_FMAC(vt0, vt1, vt2, vt3, vsx, a0, a1, a2, a3) \
    "v_mul_f32 " #vt0 ", v108, " #vsx "\n\t" \
    "v_mul_f32 " #vt1 ", v109, " #vsx "\n\t" \
    "v_mul_f32 " #vt2 ", v110, " #vsx "\n\t" \
    "v_mul_f32 " #vt3 ", v111, " #vsx "\n\t" \
    "v_fmac_f32 %" #a0 ", v116, " #vt0 "\n\t" \
    "v_fmac_f32 %" #a1 ", v117, " #vt1 "\n\t" \
    "v_fmac_f32 %" #a2 ", v118, " #vt2 "\n\t" \
    "v_fmac_f32 %" #a3 ", v119, " #vt3 "\n\t"

#define M5_Q8_RD_W_U0 \
    "ds_read_b128 v[60:63], %32 offset:0\n\t" \
    "ds_read_b128 v[64:67], %32 offset:2112\n\t" \
    "ds_read_b128 v[68:71], %32 offset:256\n\t" \
    "ds_read_b128 v[72:75], %32 offset:2368\n\t" \
    "ds_read_b128 v[76:79], %32 offset:512\n\t" \
    "ds_read_b128 v[80:83], %32 offset:2624\n\t" \
    "ds_read_b128 v[84:87], %32 offset:768\n\t" \
    "ds_read_b128 v[88:91], %32 offset:2880\n\t"

#define M5_Q8_RD_XE(off_lo, off_hi) \
    "ds_read_b128 v[92:95], %33 offset:" #off_lo "\n\t" \
    "ds_read_b128 v[96:99], %33 offset:" #off_hi "\n\t"

#define M5_Q8_RD_XO(off_lo, off_hi) \
    "ds_read_b128 v[100:103], %33 offset:" #off_lo "\n\t" \
    "ds_read_b128 v[104:107], %33 offset:" #off_hi "\n\t"

__device__ __forceinline__ void m5_q8_micro_ch2(
    float (&acc)[8][4],
    unsigned addr_w, unsigned addr_x, unsigned addr_sw, unsigned addr_sx,
    unsigned s_base) {
    asm volatile(
        M5_Q8_RD_XE(0, 4224)
        M5_Q8_RD_W_U0
        "ds_read2_b32 v[108:109], %34 offset0:0 offset1:16\n\t"
        "ds_read2_b32 v[110:111], %34 offset0:32 offset1:48\n\t"
        "ds_read2_b32 v[112:113], %35 offset0:0 offset1:16\n\t"
        M5_Q8_RD_XO(256, 4480)
        "s_waitcnt lgkmcnt(11)\n\t"
        M5_Q8_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v92,v93,v94,v95,v96,v97,v98,v99)
        "s_waitcnt lgkmcnt(9)\n\t"
        M5_Q8_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v92,v93,v94,v95,v96,v97,v98,v99)
        "s_waitcnt lgkmcnt(7)\n\t"
        M5_Q8_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v92,v93,v94,v95,v96,v97,v98,v99)
        "s_waitcnt lgkmcnt(5)\n\t"
        M5_Q8_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v92,v93,v94,v95,v96,v97,v98,v99)
        "s_waitcnt lgkmcnt(2)\n\t"
        "ds_read2_b32 v[114:115], %35 offset0:32 offset1:48\n\t"
        M5_Q8_SCALE_FMAC(v92,v93,v94,v95, v112, 0,1,2,3)
        M5_Q8_RD_XE(512, 4736)
        "s_waitcnt lgkmcnt(3)\n\t"
        M5_Q8_DOT_ALL4_ODD
        M5_Q8_SCALE_FMAC(v100,v101,v102,v103, v113, 4,5,6,7)
        M5_Q8_RD_XO(768, 4992)
        "s_waitcnt lgkmcnt(2)\n\t"
        "ds_read2_b32 v[112:113], %35 offset0:64 offset1:80\n\t"
        M5_Q8_DOT_ALL4_EVEN
        M5_Q8_SCALE_FMAC(v92,v93,v94,v95, v114, 8,9,10,11)
        M5_Q8_RD_XE(1024, 5248)
        "s_waitcnt lgkmcnt(3)\n\t"
        M5_Q8_DOT_ALL4_ODD
        M5_Q8_SCALE_FMAC(v100,v101,v102,v103, v115, 12,13,14,15)
        M5_Q8_RD_XO(1280, 5504)
        "s_waitcnt lgkmcnt(2)\n\t"
        "ds_read2_b32 v[114:115], %35 offset0:96 offset1:112\n\t"
        M5_Q8_DOT_ALL4_EVEN
        M5_Q8_SCALE_FMAC(v92,v93,v94,v95, v112, 16,17,18,19)
        M5_Q8_RD_XE(1536, 5760)
        "s_waitcnt lgkmcnt(3)\n\t"
        M5_Q8_DOT_ALL4_ODD
        M5_Q8_SCALE_FMAC(v100,v101,v102,v103, v113, 20,21,22,23)
        M5_Q8_RD_XO(1792, 6016)
        "s_waitcnt lgkmcnt(2)\n\t"
        M5_Q8_DOT_ALL4_EVEN
        M5_Q8_SCALE_FMAC(v92,v93,v94,v95, v114, 24,25,26,27)
        M5_Q8_RD_XE(2112, 6336)
        "ds_read2_b32 v[112:113], %35 offset0:132 offset1:148\n\t"
        "s_waitcnt lgkmcnt(3)\n\t"
        M5_Q8_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v100,v101,v102,v103,v104,v105,v106,v107)
        "ds_read_b128 v[60:63], %32 offset:1056\n\t"
        "ds_read_b128 v[64:67], %32 offset:3168\n\t"
        M5_Q8_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v100,v101,v102,v103,v104,v105,v106,v107)
        "ds_read_b128 v[68:71], %32 offset:1312\n\t"
        "ds_read_b128 v[72:75], %32 offset:3424\n\t"
        M5_Q8_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v100,v101,v102,v103,v104,v105,v106,v107)
        "ds_read_b128 v[76:79], %32 offset:1568\n\t"
        "ds_read_b128 v[80:83], %32 offset:3680\n\t"
        M5_Q8_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v100,v101,v102,v103,v104,v105,v106,v107)
        "ds_read_b128 v[84:87], %32 offset:1824\n\t"
        "ds_read_b128 v[88:91], %32 offset:3936\n\t"
        "v_mul_f32 v100, v108, v115\n\t"
        "v_mul_f32 v101, v109, v115\n\t"
        "v_mul_f32 v102, v110, v115\n\t"
        "v_mul_f32 v103, v111, v115\n\t"
        "ds_read2_b32 v[108:109], %34 offset0:68 offset1:84\n\t"
        "ds_read2_b32 v[110:111], %34 offset0:100 offset1:116\n\t"
        "v_fmac_f32 %28, v116, v100\n\t"
        "v_fmac_f32 %29, v117, v101\n\t"
        "v_fmac_f32 %30, v118, v102\n\t"
        "v_fmac_f32 %31, v119, v103\n\t"
        M5_Q8_RD_XO(2368, 6592)
        "s_waitcnt lgkmcnt(10)\n\t"
        M5_Q8_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v92,v93,v94,v95,v96,v97,v98,v99)
        "s_waitcnt lgkmcnt(8)\n\t"
        M5_Q8_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v92,v93,v94,v95,v96,v97,v98,v99)
        "s_waitcnt lgkmcnt(6)\n\t"
        M5_Q8_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v92,v93,v94,v95,v96,v97,v98,v99)
        "s_waitcnt lgkmcnt(4)\n\t"
        M5_Q8_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v92,v93,v94,v95,v96,v97,v98,v99)
        "s_waitcnt lgkmcnt(2)\n\t"
        "ds_read2_b32 v[114:115], %35 offset0:164 offset1:180\n\t"
        M5_Q8_SCALE_FMAC(v92,v93,v94,v95, v112, 0,1,2,3)
        M5_Q8_RD_XE(2624, 6848)
        "s_waitcnt lgkmcnt(3)\n\t"
        M5_Q8_DOT_ALL4_ODD
        M5_Q8_SCALE_FMAC(v100,v101,v102,v103, v113, 4,5,6,7)
        M5_Q8_RD_XO(2880, 7104)
        "s_waitcnt lgkmcnt(2)\n\t"
        "ds_read2_b32 v[112:113], %35 offset0:196 offset1:212\n\t"
        M5_Q8_DOT_ALL4_EVEN
        M5_Q8_SCALE_FMAC(v92,v93,v94,v95, v114, 8,9,10,11)
        M5_Q8_RD_XE(3136, 7360)
        "s_waitcnt lgkmcnt(3)\n\t"
        M5_Q8_DOT_ALL4_ODD
        M5_Q8_SCALE_FMAC(v100,v101,v102,v103, v115, 12,13,14,15)
        M5_Q8_RD_XO(3392, 7616)
        "s_waitcnt lgkmcnt(2)\n\t"
        "ds_read2_b32 v[114:115], %35 offset0:228 offset1:244\n\t"
        M5_Q8_DOT_ALL4_EVEN
        M5_Q8_SCALE_FMAC(v92,v93,v94,v95, v112, 16,17,18,19)
        M5_Q8_RD_XE(3648, 7872)
        "s_waitcnt lgkmcnt(3)\n\t"
        M5_Q8_DOT_ALL4_ODD
        M5_Q8_SCALE_FMAC(v100,v101,v102,v103, v113, 20,21,22,23)
        M5_Q8_RD_XO(3904, 8128)
        "s_waitcnt lgkmcnt(2)\n\t"
        M5_Q8_DOT_ALL4_EVEN
        M5_Q8_SCALE_FMAC(v92,v93,v94,v95, v114, 24,25,26,27)
        "s_waitcnt lgkmcnt(0)\n\t"
        M5_Q8_DOT8(v116, v60,v61,v62,v63,v64,v65,v66,v67, v100,v101,v102,v103,v104,v105,v106,v107)
        M5_Q8_DOT8(v117, v68,v69,v70,v71,v72,v73,v74,v75, v100,v101,v102,v103,v104,v105,v106,v107)
        M5_Q8_DOT8(v118, v76,v77,v78,v79,v80,v81,v82,v83, v100,v101,v102,v103,v104,v105,v106,v107)
        M5_Q8_DOT8(v119, v84,v85,v86,v87,v88,v89,v90,v91, v100,v101,v102,v103,v104,v105,v106,v107)
        M5_Q8_SCALE_FMAC(v100,v101,v102,v103, v115, 28,29,30,31)
        : "+&v"(acc[0][0]), "+&v"(acc[0][1]), "+&v"(acc[0][2]), "+&v"(acc[0][3]),
          "+&v"(acc[1][0]), "+&v"(acc[1][1]), "+&v"(acc[1][2]), "+&v"(acc[1][3]),
          "+&v"(acc[2][0]), "+&v"(acc[2][1]), "+&v"(acc[2][2]), "+&v"(acc[2][3]),
          "+&v"(acc[3][0]), "+&v"(acc[3][1]), "+&v"(acc[3][2]), "+&v"(acc[3][3]),
          "+&v"(acc[4][0]), "+&v"(acc[4][1]), "+&v"(acc[4][2]), "+&v"(acc[4][3]),
          "+&v"(acc[5][0]), "+&v"(acc[5][1]), "+&v"(acc[5][2]), "+&v"(acc[5][3]),
          "+&v"(acc[6][0]), "+&v"(acc[6][1]), "+&v"(acc[6][2]), "+&v"(acc[6][3]),
          "+&v"(acc[7][0]), "+&v"(acc[7][1]), "+&v"(acc[7][2]), "+&v"(acc[7][3])
        : "v"(addr_w), "v"(addr_x), "v"(addr_sw), "v"(addr_sx), "s"(s_base)
        : "v60","v61","v62","v63","v64","v65","v66","v67",
          "v68","v69","v70","v71","v72","v73","v74","v75",
          "v76","v77","v78","v79","v80","v81","v82","v83",
          "v84","v85","v86","v87","v88","v89","v90","v91",
          "v92","v93","v94","v95","v96","v97","v98","v99",
          "v100","v101","v102","v103","v104","v105","v106","v107",
          "v108","v109","v110","v111","v112","v113","v114","v115",
          "v116","v117","v118","v119", "memory"
    );
}

#undef M5_Q8_DOT8
#undef M5_Q8_DOT_ALL4_EVEN
#undef M5_Q8_DOT_ALL4_ODD
#undef M5_Q8_SCALE_FMAC
#undef M5_Q8_RD_W_U0
#undef M5_Q8_RD_XE
#undef M5_Q8_RD_XO

struct m5_q8_seg {
    const char * W;
    const __half * sw;
    float * C;
    int ldc, N, b0;
};
struct m5_q8_segs {
    m5_q8_seg s[6];
    int n;
};

template<bool AddBias, bool PeerWrite = false>
__device__ __forceinline__ void m5_gemm_128x64_core(
    const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
    const char * __restrict__ W, const __half * __restrict__ sw, int K,
    float * __restrict__ C, int ldc, int M, int N, int row0, int tok0,
    const float * __restrict__ add_src, int add_ld,
    float * __restrict__ peer_C = nullptr) {
    using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
    constexpr int BN_S = 66, BM_S = 132, BN_DS = 68, BM_DS = 132;
    __shared__ union {
        struct {
            u32x4 sw_q[2][2][2][BN_S];   // 8448 B
            u32x4 sx_q[2][2][2][BM_S];   // 16896 B
            float sw_d[2][2][BN_DS];     // 1088 B
            float sx_d[2][2][BM_DS];     // 2112 B
        } g;                             // total = 28544 B
        float e[64][68];
    } sm;

    const int tid = threadIdx.x;
    __builtin_assume((unsigned)tid < 256);
    const int lm = tid >> 4, ln = tid & 15;
    const int nkb = K >> 5;

    const auto rW  = m5_buf_rsrc(W, (uint32_t)(size_t(N) * K));
    const auto rSW = m5_buf_rsrc(sw, (uint32_t)(size_t(N) * nkb * 2));
    const auto rAg = m5_buf_rsrc(Ag, (uint32_t)(size_t(K / 128) * Mp * 128));
    const auto rSX = m5_buf_rsrc(sag, (uint32_t)(size_t(K / 128) * Mp * 16));

    const int w_r = tid >> 2, w_sub = tid & 3, w_u = w_sub >> 1, w_h = w_sub & 1;
    const unsigned w_voff = (unsigned)min(row0 + w_r, N - 1) * (unsigned)K + (unsigned)w_sub * 16u;

    const bool wave0 = __builtin_amdgcn_readfirstlane(tid) < 64;
    const unsigned sw_voff = (unsigned)min(row0 + tid, N - 1) * (unsigned)nkb * 2u;

    const int x_tok = tid >> 1, x_u = tid & 1;
    const unsigned x_voff = (unsigned)(tok0 + x_tok) * 128u + (unsigned)x_u * 32u;
    const unsigned sx_voff = ((unsigned)(tok0 + x_tok) * 4u + (unsigned)x_u) * 4u;

    const unsigned ag_grp_step = (unsigned)Mp * 128u;
    const unsigned sx_grp_step = (unsigned)Mp * 16u;

    u32x4 pw, px_lo, px_hi;
    uint32_t psw2 = 0;
    float psx;

    auto prefetch = [&](unsigned w_soff, unsigned sw_soff, unsigned x_soff, unsigned sx_soff) {
        pw = __builtin_amdgcn_raw_buffer_load_b128(rW, w_voff, w_soff, 0);
        if (wave0) psw2 = __builtin_amdgcn_raw_buffer_load_b32(rSW, sw_voff, sw_soff, 0);
        px_lo = __builtin_amdgcn_raw_buffer_load_b128(rAg, x_voff, x_soff, 0);
        px_hi = __builtin_amdgcn_raw_buffer_load_b128(rAg, x_voff + 16u, x_soff, 0);
        psx   = __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(rSX, sx_voff, sx_soff, 0));
    };

    auto stage = [&](int buf) {
        sm.g.sw_q[buf][w_h][w_u][w_r] = pw;
        if (wave0) {
            sm.g.sw_d[buf][0][tid] = __half2float(__ushort_as_half((unsigned short)(psw2 & 0xffffu)));
            sm.g.sw_d[buf][1][tid] = __half2float(__ushort_as_half((unsigned short)(psw2 >> 16)));
        }
        sm.g.sx_q[buf][0][x_u][x_tok] = px_lo;
        sm.g.sx_q[buf][1][x_u][x_tok] = px_hi;
        sm.g.sx_d[buf][x_u][x_tok] = psx;
    };

    float acc[8][4] = {};
    const unsigned base_w0  = (unsigned)(uintptr_t)&sm.g.sw_q[0][0][0][ln];
    const unsigned base_x0  = (unsigned)(uintptr_t)&sm.g.sx_q[0][0][0][lm];
    const unsigned base_sw0 = (unsigned)(uintptr_t)&sm.g.sw_d[0][0][ln];
    const unsigned base_sx0 = (unsigned)(uintptr_t)&sm.g.sx_d[0][0][lm];
    const unsigned base_w1  = (unsigned)(uintptr_t)&sm.g.sw_q[1][0][0][ln];
    const unsigned base_x1  = (unsigned)(uintptr_t)&sm.g.sx_q[1][0][0][lm];
    const unsigned base_sw1 = (unsigned)(uintptr_t)&sm.g.sw_d[1][0][ln];
    const unsigned base_sx1 = (unsigned)(uintptr_t)&sm.g.sx_d[1][0][lm];
    const unsigned s_base = __builtin_amdgcn_readfirstlane(0x4b400000u);

    prefetch(0, 0, 0, 0);
    stage(0);
    __syncthreads();

    unsigned w_s = 0, sw_s = 0, x_s = 0, sx_s = 0;
    const int ngrp = nkb >> 2;
    #pragma unroll 1
    for (int g = 0; g + 1 < ngrp; ++g) {
        prefetch(w_s + 64u, sw_s + 4u, x_s + 64u, sx_s + 8u);
        m5_q8_micro_ch2(acc, base_w0, base_x0, base_sw0, base_sx0, s_base);
        stage(1);
        __syncthreads();

        w_s += 128u; sw_s += 8u; x_s += ag_grp_step; sx_s += sx_grp_step;
        prefetch(w_s, sw_s, x_s, sx_s);
        m5_q8_micro_ch2(acc, base_w1, base_x1, base_sw1, base_sx1, s_base);
        stage(0);
        __syncthreads();
    }
    prefetch(w_s + 64u, sw_s + 4u, x_s + 64u, sx_s + 8u);
    m5_q8_micro_ch2(acc, base_w0, base_x0, base_sw0, base_sx0, s_base);
    stage(1);
    __syncthreads();
    m5_q8_micro_ch2(acc, base_w1, base_x1, base_sw1, base_sx1, s_base);

    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tk = lm + i * 16;
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                sm.e[tk][ln + r * 16] = acc[half * 4 + i][r];
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 256;
            const int tk = idx >> 4;
            const int c4 = (idx & 15) << 2;
            const int row = tok0 + half * 64 + tk;
            if (row < M) {
                if (row0 + c4 + 4 <= N) {
                    float4 v = *(const float4 *)&sm.e[tk][c4];
                    if constexpr (AddBias) {
                        const float4 b = *(const float4 *)(add_src + size_t(row) * add_ld + row0 + c4);
                        v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
                    }
                    *(float4 *)(C + size_t(row) * ldc + row0 + c4) = v;
                    if constexpr (PeerWrite)
                        *(float4 *)(peer_C + size_t(row) * ldc + row0 + c4) = v;
                } else {
                    for (int k = 0; k < 4 && row0 + c4 + k < N; ++k) {
                        float v = sm.e[tk][c4 + k];
                        if constexpr (AddBias) v += add_src[size_t(row) * add_ld + row0 + c4 + k];
                        C[size_t(row) * ldc + row0 + c4 + k] = v;
                        if constexpr (PeerWrite)
                            peer_C[size_t(row) * ldc + row0 + c4 + k] = v;
                    }
                }
            }
        }
    }
    if constexpr (PeerWrite) __threadfence_system();
}

template<int GG = 4, bool AddBias = false, bool PeerWrite = false>
__global__ void __launch_bounds__(256, 2)
m5_gemm_128x64(
    const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
    const char * __restrict__ W, const __half * __restrict__ sw, int K,
    float * __restrict__ C, int ldc, int M, int N,
    const float * __restrict__ add_src = nullptr, int add_ld = 0,
    float * __restrict__ peer_C = nullptr) {
    const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = GG * gx;
    const int fy = (lin / per) * GG;
    const int gs = min((int)gridDim.y - fy, GG), r = lin - (fy / GG) * per;
    const int bx = r / gs, by = fy + r % gs;
    m5_gemm_128x64_core<AddBias, PeerWrite>(Ag, sag, Mp, W, sw, K, C, ldc, M, N, bx * 64, by * 128, add_src, add_ld, peer_C);
}

template<int GG = 4>
__global__ void __launch_bounds__(256, 2)
m5_gemm_128x64_multi(
    const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
    m5_q8_segs sg, int K, int M) {
    const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = GG * gx;
    const int fy = (lin / per) * GG;
    const int gs = min((int)gridDim.y - fy, GG), r = lin - (fy / GG) * per;
    const int bx = r / gs, by = fy + r % gs;
    int si = sg.n - 1;
    while (si > 0 && bx < sg.s[si].b0) --si;
    const auto & s = sg.s[si];
    m5_gemm_128x64_core<false>(Ag, sag, Mp, s.W, s.sw, K, s.C, s.ldc, M, s.N,
                               (bx - s.b0) * 64, by * 128, nullptr, 0);
}

#if QZ_NC == 4
// K=192 is not a multiple of the shared GEMM's 128-value pack tile.
// One thread owns a weight row, reused across four prompt rows. Read
// only the two live blocks of the last tile, even for a padded prompt.
__global__ void latent_up_192(q8_matrix w, const int8_t * q, const float * scales,
                              int m, int mp, float * dst, int ldc) {
    static_assert(LOCAL_LATENT == 192 && order::latent_up_prefill == order::kind::block32_fma);
    const int row = blockIdx.x*blockDim.x+threadIdx.x, first = blockIdx.y*4;
    if (row >= w.rows) return;
    float sum[4] = {};
    // Keep two scale groups live. Fully unrolling all six spills to scratch on gfx906.
    #pragma unroll 2
    for (int g = 0; g < LOCAL_LATENT/32; ++g) {
        const int b = row*(LOCAL_LATENT/32)+g;
        qz_v4u weights[2];
        __builtin_memcpy(weights, w.values+b*32, 32);
        const float scale = __half2float(w.scales[b]);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int idx = (g/4*mp+first+t)*4 + g%4;
            qz_v4u input[2];
            __builtin_memcpy(input, q+idx*32, 32);
            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                dot = __builtin_amdgcn_sdot4(weights[j/4][j%4], input[j/4][j%4], dot, false);
            sum[t] = fmaf(float(dot), scale*scales[idx], sum[t]);
        }
    }
    for (int t = 0; t < 4 && first+t < m; ++t) dst[(first+t)*ldc+row] = sum[t];
}
#endif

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
        pack_q8_vec4<false><<<mp, 256>>>(src, cols, m, mp, q, scales);
        if (check)
            ref_quantize<<<dim3(cols / 32, m), 32>>>(src, &k.rows->input, LD, sizeof(activations));
    }

    void pack_act(const float * src, int cols) {
        pack_q8_vec4<true><<<mp, 256>>>(src, cols, m, mp, q, scales);
    }

    void pack_layer_norm(const float * src, float eps, const float * w, const float * b) {
        layer_norm_pack_q8<<<(mp + 31) / 32, 256>>>(src, eps, w, b, m, mp, q, scales);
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

    // A row slice starts on a 128-row tile. Advance the first K block
    // only: subsequent blocks retain the full packed panel's pitch mp.
    template<bool Add>
    void project_tiles(q8_matrix w, float * dst, int ldc, int first, int count, hipStream_t stream,
                       const float * add = nullptr, float * peer = nullptr) {
        const dim3 grid((w.rows+63)/64, (count+PF_MT-1)/PF_MT);
        const auto * a = q + first*128;
        const auto * s = scales + first*4;
        const auto * weight = (const char *)w.values;
        if (peer)
            m5_gemm_128x64<4, Add, true><<<grid,256,0,stream>>>(
                a, s, mp, weight, w.scales, w.cols, dst, ldc, count, w.rows, add, LD, peer);
        else
            m5_gemm_128x64<4, Add><<<grid,256,0,stream>>>(
                a, s, mp, weight, w.scales, w.cols, dst, ldc, count, w.rows, add, LD);
    }

    void project(int layer, const char * name, q8_matrix w, float * dst, int ldc = LD, int offset = 0, float * peer_dst = nullptr) {
        const int n = w.rows, cols = w.cols;
        const auto * weight = (const char *) w.values;
        const int nt = mp / PF_MT;
#if QZ_NC == 4
        if (cols == LOCAL_LATENT)
            latent_up_192<<<dim3((n+127)/128,(m+3)/4),128>>>(w,q,scales,m,mp,dst,ldc);
        else
#endif
        if (m > 64 && n >= 64 && cols % 128 == 0) {
            project_tiles<false>(w, dst, ldc, 0, m, nullptr, nullptr, peer_dst);
        } else {
            p4_gemm_launch op{m, nullptr, q, scales, mp, weight, w.scales, cols, cols, dst, ldc, n, 0, nullptr};
            if (m <= 8 && cols % 256)
                pf_gemm_sm_do<0, 8, 64, 4>(m, nullptr, q, scales, mp, weight, w.scales, cols, cols, dst, ldc, n, 0, 0);
            else if (m <= 32 || (m <= 64 && n <= 1024) || n == 2304 || n == 4608)
                pf_gemm_sm_go<0>(nt, m, dim3((n+63)/64, nt), nullptr, q, scales, mp,
                                 weight, w.scales, cols, cols, dst, ldc, n, 0, 0);
            else if (n == HEADS)
                pf_gemm_sm_do<0, 32, 16, 8>(m, nullptr, q, scales, mp, weight, w.scales, cols, cols, dst, ldc, n, 0, 0);
            else if (n <= 512) op.run<128, 32>();
            else op.dispatch();
        }
        if (check)
            ref_matvec<order::dense, true><<<dim3((n + 31) / 32, m), 256>>>(
                w, &k.rows->input, dst, sizeof(activations), ldc, record(layer, name, n, offset));
    }

    struct multi_spec { const char * name; q8_matrix w; float * dst; int ldc; };
    void project_multi(int layer, const multi_spec * specs, int count) {
        const int cols = specs[0].w.cols;
        if (m <= 64 || cols % 128 != 0) {
            for (int i = 0; i < count; ++i)
                project(layer, specs[i].name, specs[i].w, specs[i].dst, specs[i].ldc);
            return;
        }
        m5_q8_segs sg{};
        sg.n = count;
        int b0 = 0;
        for (int i = 0; i < count; ++i) {
            sg.s[i] = {(const char *)specs[i].w.values, specs[i].w.scales,
                       specs[i].dst, specs[i].ldc, specs[i].w.rows, b0};
            b0 += (specs[i].w.rows + 63) / 64;
        }
        m5_gemm_128x64_multi<4><<<dim3(b0, mp / PF_MT), 256>>>(q, scales, mp, sg, cols, m);
        if (check) {
            for (int i = 0; i < count; ++i)
                ref_matvec<order::dense, true><<<dim3((specs[i].w.rows + 31) / 32, m), 256>>>(
                    specs[i].w, &k.rows->input, specs[i].dst, sizeof(activations), specs[i].ldc,
                    record(layer, specs[i].name, specs[i].w.rows, 0));
        }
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
