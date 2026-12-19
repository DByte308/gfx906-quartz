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

template<bool AddBias>
__device__ __forceinline__ void m5_gemm_128x64_core(
    const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
    const char * __restrict__ W, const __half * __restrict__ sw, int K,
    float * __restrict__ C, int ldc, int M, int N, int row0, int tok0,
    const float * __restrict__ add_src, int add_ld) {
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
                } else {
                    for (int k = 0; k < 4 && row0 + c4 + k < N; ++k) {
                        float v = sm.e[tk][c4 + k];
                        if constexpr (AddBias) v += add_src[size_t(row) * add_ld + row0 + c4 + k];
                        C[size_t(row) * ldc + row0 + c4 + k] = v;
                    }
                }
            }
        }
    }
}

template<int GG = 4, bool AddBias = false>
__global__ void __launch_bounds__(256, 2)
m5_gemm_128x64(
    const int8_t * __restrict__ Ag, const float * __restrict__ sag, int Mp,
    const char * __restrict__ W, const __half * __restrict__ sw, int K,
    float * __restrict__ C, int ldc, int M, int N,
    const float * __restrict__ add_src = nullptr, int add_ld = 0) {
    const int gx = gridDim.x, lin = blockIdx.y * gx + blockIdx.x, per = GG * gx;
    const int fy = (lin / per) * GG;
    const int gs = min((int)gridDim.y - fy, GG), r = lin - (fy / GG) * per;
    const int bx = r / gs, by = fy + r % gs;
    m5_gemm_128x64_core<AddBias>(Ag, sag, Mp, W, sw, K, C, ldc, M, N, bx * 64, by * 128, add_src, add_ld);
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
        if (m > 64 && n >= 64 && cols % 128 == 0) {
            m5_gemm_128x64<4, false><<<dim3((n + 63) / 64, nt), 256>>>(
                q, scales, mp, weight, w.scales, cols, dst, ldc, m, n);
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

    void project_add(int layer, const char * name, q8_matrix w, float * dst, int ldc,
                     const float * add_src, int add_ld) {
        const int n = w.rows, cols = w.cols;
        const int nt = mp / PF_MT;
        m5_gemm_128x64<4, true><<<dim3((n + 63) / 64, nt), 256>>>(
            q, scales, mp, (const char *)w.values, w.scales, cols, dst, ldc, m, n, add_src, add_ld);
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
