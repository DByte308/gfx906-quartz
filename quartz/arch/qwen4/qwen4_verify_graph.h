#pragma once
// Dedicated high-occupancy multi-kernel HIP-graph verifier for Qwen4 T=8 (dense rounds).
// Breaks out of the 1-block/CU (25% occupancy) persistent megakernel so every GEMV, MoE,
// GDN, and attention op runs as a focused 48-64 VGPR kernel at 2-4x higher occupancy with
// zero spills, while preserving 100% bit-exact parity with the persistent decode and verify kernels.
// Included inside namespace q40 from qwen4_cycle.h (inherits #pragma clang fp contract(off)).

constexpr int V8_T = 8;
constexpr int V8_VOCAB_BLOCKS = 120;

// ---- gfx906 ISA helpers (bit-exact with cy_wsum_even32_batch / fp contract(off)) ----
template <int O> __device__ __forceinline__ float v8_vxor(float x) {
    if constexpr (O == 32) return __shfl_xor(x, 32, 64);
    else if constexpr (O == 16) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));
    else if constexpr (O == 8)  return qz_dpp<0x128>(x);
    else if constexpr (O == 4)  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x1F | (4 << 10)));
    else return qz_dpp<0x4E>(x);
}
template <int N, int O, int n> __device__ __forceinline__ void v8_tsum_even_r(float (&v)[N], int lane) {
    if constexpr (n > 1) {
        const bool hi = (lane & O) != 0;
        #pragma unroll
        for (int j = 0; j < n / 2; ++j) {
            const float keep = hi ? v[j + n / 2] : v[j];
            const float send = hi ? v[j] : v[j + n / 2];
            v[j] = keep + v8_vxor<O>(send);
        }
    } else {
        v[0] += v8_vxor<O>(v[0]);
    }
    if constexpr (O > 2) v8_tsum_even_r<N, O / 2, (n > 1 ? n / 2 : 1)>(v, lane);
}
template <int NV> __device__ __forceinline__ float v8_tsum_even(float (&v)[NV], int lane) {
    static_assert((NV & (NV - 1)) == 0 && NV <= 32, "NV must be power of two <= 32");
    v8_tsum_even_r<NV, 32, NV>(v, lane);
    return v[0];
}

// Hand-scheduled gfx906 ISA Q8_0 dot block for T=8, S=2 (K=2048 chunk: 1024 bytes = 64 lanes x 16B).
// 8-VGPR ping-pong ds_read_b128 + native 1-cycle v_add_u32_dpp quad_perm:[1,0,3,2].
// Exact IEEE-754 order ((float)d * sw) * sa (with fp contract(off)) -> 0-ULP bit-identical!
__device__ __forceinline__ void v8_isa_dot8x2_2k(
        const qz_v4u & w0, const qz_v4u & w1, float sw0, float sw1,
        unsigned int lds_a, unsigned int lds_s,
        float (&fv)[16], bool first) {
    uint4 s03, s47;
    uint4 a0, a1;
    asm volatile(
        "ds_read_b128 %0, %4 offset:0\n\t"
        "ds_read_b128 %1, %4 offset:16\n\t"
        "ds_read_b128 %2, %5 offset:0\n\t"
        "ds_read_b128 %3, %5 offset:2048\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        : "=&v"(s03), "=&v"(s47), "=&v"(a0), "=&v"(a1)
        : "v"(lds_s), "v"(lds_a)
        : "memory");
    const float * sp0 = reinterpret_cast<const float *>(&s03);
    const float * sp4 = reinterpret_cast<const float *>(&s47);
    const float sa[8] = {sp0[0], sp0[1], sp0[2], sp0[3], sp4[0], sp4[1], sp4[2], sp4[3]};

    auto step_t = [&](int t, const uint4 & av) {
        int d0, d1;
        asm volatile(
            "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
            "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
            "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
            "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
            "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            "s_nop 1\n\t"
            "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(d0), "=&v"(d1)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(av.x), "v"(av.y), "v"(av.z), "v"(av.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        const float sat = sa[t];
        const float p0 = ((float) d0 * sw0) * sat;
        const float p1 = ((float) d1 * sw1) * sat;
        if (first) {
            fv[2 * t]     = p0;
            fv[2 * t + 1] = p1;
        } else {
            fv[2 * t]     = fv[2 * t] + p0;
            fv[2 * t + 1] = fv[2 * t + 1] + p1;
        }
    };

    step_t(0, a0);
    asm volatile("ds_read_b128 %0, %1 offset:4096\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a) : "memory");
    step_t(1, a1);
    asm volatile("ds_read_b128 %0, %1 offset:6144\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a) : "memory");
    step_t(2, a0);
    asm volatile("ds_read_b128 %0, %1 offset:8192\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a) : "memory");
    step_t(3, a1);
    asm volatile("ds_read_b128 %0, %1 offset:10240\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a) : "memory");
    step_t(4, a0);
    asm volatile("ds_read_b128 %0, %1 offset:12288\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a) : "memory");
    step_t(5, a1);
    asm volatile("ds_read_b128 %0, %1 offset:14336\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a) : "memory");
    step_t(6, a0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    step_t(7, a1);
}

// True 4-row specialized gfx906 ISA Q8_0 dot block (T=4, S=2, K=2048 chunk: 1024B = 64 lanes x 16B).
// 1x ds_read_b128 for all 4 scales + 4x ping-pong ds_read_b128 for 4 activation rows -> HALF the LDS & VGPRs!
__device__ __forceinline__ void v4_isa_dot4x2_2k(
        const qz_v4u & w0, const qz_v4u & w1, float sw0, float sw1,
        unsigned int lds_a, unsigned int lds_s,
        float (&fv)[8], bool first) {
    uint4 s03;
    uint4 a0, a1;
    asm volatile(
        "ds_read_b128 %0, %3 offset:0\n\t"
        "ds_read_b128 %1, %4 offset:0\n\t"
        "ds_read_b128 %2, %4 offset:2048\n\t"
        "s_waitcnt lgkmcnt(1)\n\t"
        : "=&v"(s03), "=&v"(a0), "=&v"(a1)
        : "v"(lds_s), "v"(lds_a)
        : "memory");
    const float * sp0 = reinterpret_cast<const float *>(&s03);
    const float sa[4] = {sp0[0], sp0[1], sp0[2], sp0[3]};

    auto step_t = [&](int t, const uint4 & av) {
        int d0, d1;
        asm volatile(
            "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
            "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
            "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
            "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
            "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
            "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
            "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
            "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
            "s_nop 1\n\t"
            "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            : "=&v"(d0), "=&v"(d1)
            : "v"(w0.x), "v"(w0.y), "v"(w0.z), "v"(w0.w),
              "v"(av.x), "v"(av.y), "v"(av.z), "v"(av.w),
              "v"(w1.x), "v"(w1.y), "v"(w1.z), "v"(w1.w));
        const float sat = sa[t];
        const float p0 = ((float) d0 * sw0) * sat;
        const float p1 = ((float) d1 * sw1) * sat;
        if (first) {
            fv[2 * t]     = p0;
            fv[2 * t + 1] = p1;
        } else {
            fv[2 * t]     = fv[2 * t] + p0;
            fv[2 * t + 1] = fv[2 * t + 1] + p1;
        }
    };

    step_t(0, a0);
    asm volatile("ds_read_b128 %0, %1 offset:4096\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a0) : "v"(lds_a) : "memory");
    step_t(1, a1);
    asm volatile("ds_read_b128 %0, %1 offset:6144\n\ts_waitcnt lgkmcnt(1)\n\t" : "=&v"(a1) : "v"(lds_a) : "memory");
    step_t(2, a0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\t" ::: "memory");
    step_t(3, a1);
}

// 16-lane Q8_0 dot product for K=256 (16 lanes x 16B = 256B = 8 Q8 blocks, 4 rows per wave64).
// Exact reduction order: xor 8 -> xor 2 -> xor 4 (0-ULP bit-identical to 8-lane split lo+hi + xor 2 + xor 4!).
__device__ __forceinline__ float v8_dot256_16lane(
        const qz_v4u & w, float sw, const uint4 & a, float sa, int li) {
    int dt;
    asm volatile(
        "v_dot4_i32_i8 %0, %1, %5, 0\n\t"
        "v_dot4_i32_i8 %0, %2, %6, %0\n\t"
        "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
        "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
        "s_nop 1\n\t"
        "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        : "=&v"(dt)
        : "v"(w.x), "v"(w.y), "v"(w.z), "v"(w.w),
          "v"(a.x), "v"(a.y), "v"(a.z), "v"(a.w));
    float v = (li & 1) == 0 ? (((float) dt * sw) * sa) : 0.f;
    v += qz_dpp<0x128>(v);  // xor 8: (blk0+blk4, blk1+blk5, blk2+blk6, blk3+blk7)
    v += qz_dpp<0x4E>(v);   // xor 2
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x1F | (4 << 10)));  // true xor 4
    return v;
}

struct q4_v8_meta {
    int pos0;
    int n_rep;
    int write_best;
    int pad;
    q4c_batch batch;
};

// the graph verifier's workspace for NT rows (the wide verify's MoE uses NT = 16)
template <int NT>
struct q4_vws {
    int8_t aq[NT * CY_ACT];
    float as[NT * (CY_ACT / 32)];
    int8_t hcr_aq[NT * HCR];
    float hcr_as[NT * (HCR / 32)];
    int ids[NT * NE_USED];
    float wts[NT * NE_USED];
    int ueid[NT * NE_USED];
    int uslot[NT * NE_USED * NT];
    unsigned int umask[NT * NE_USED];
    int nu;
    unsigned int xseq0;
    float ple_g[NT * HC];
    float ple_inv[NT * HC];
    float best_v[NT * V8_VOCAB_BLOCKS];
    int best_i[NT * V8_VOCAB_BLOCKS];
    unsigned int px_done[2 * NL];
    // Multi-block QSA fast12 workspace (~272 KB for NT=8): Pass-1 histogram fused into k_v8_qsa_score!
    uint32_t qsa_hist[NT][4096];
    int      qsa_above_p[NT][QSA_KEEP];
    uint32_t qsa_cand_u[NT][QSA_FAST12_MAX_CAND];
    int      qsa_cand_p[NT][QSA_FAST12_MAX_CAND];
    uint32_t qsa_cutoff_hi[NT];
    int      qsa_above[NT];
    int      qsa_in_bin[NT];
    int      qsa_mode[NT];   // 0=short/no-gather, 1=fast12, 2=fallback
    unsigned int qsa_a_cnt[NT];
    unsigned int qsa_c_cnt[NT];
    q4_v8_meta meta;
};
using q4_v8_ws = q4_vws<V8_T>;

// ---- 1. Embed + snapshot starting xseq ----
__global__ void __launch_bounds__(256) k_v8_embed(const q4c_args * Ap, q4_v8_ws * ws) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
        ws->xseq0 = *(volatile unsigned int *) Ap[0].xseq;
    if (i < D) {
        const auto & A = Ap[t];
        const int tok = ws->meta.batch.tok[t];
        const float v = (float) A.emb_v[(int64_t) tok * A.emb_ld + i]
                      * __half2float(A.emb_s[(int64_t) tok * (D / 32) + i / 32]);
        #pragma unroll
        for (int h = 0; h < HC; ++h) A.R[h * D + i] = v;
    }
}

// ---- 2. PLE kernels (only at PLE_LAYER) ----
__global__ void __launch_bounds__(256) k_v8_ple_commit(const q4c_args * Ap, const q4_v8_ws * ws) {
    constexpr int DIL = NGRAM, HIST = 3 * DIL;
    const int n_rep = ws->meta.n_rep;
    if (n_rep <= 0) return;
    const int pos0 = ws->meta.pos0;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HCD) return;
    const auto & A0 = Ap[0];
    for (int r = 0; r < n_rep; ++r)
        A0.ple_hist[(size_t) ((pos0 - n_rep + r) % HIST) * HCD + c] = A0.ple_pending[(size_t) r * HCD + c];
}

__global__ void __launch_bounds__(128) k_v8_ple_gather(const q4c_args * Ap, const q4_v8_ws * ws) {
    const int u = blockIdx.x;
    const int t = u / PLE_HEADS, ph = u % PLE_HEADS;
    const int tid = threadIdx.x;
    const auto & A0 = Ap[0];
    const int64_t r = ws->meta.batch.rows[t].r[ph];
    Ap[t].emb[ph * PLE_DIM + tid] = (float) A0.ple_v[r * A0.ple_ld + tid]
                                  * __half2float(A0.ple_s[r * (PLE_DIM / 32) + tid / 32]);
}

__global__ void __launch_bounds__(512) k_v8_ple_gate(const q4c_args * Ap, q4_v8_ws * ws) {
    __shared__ float s_red[CY_W];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const auto & A0 = Ap[0];
    const float eps = A0.eps;
    float vv = 0.f;
    for (int i = tid; i < D; i += 512) vv += Ap[t].val[i] * Ap[t].val[i];
    const float vss = cy_bsum(vv, s_red);
    #pragma unroll
    for (int s = 0; s < HC; s++) {
        float a = 0.f, b = 0.f;
        for (int i = tid; i < D; i += 512) {
            const float k = Ap[t].key[s * D + i], x = Ap[t].R[s * D + i];
            a += k * k; b += x * x;
        }
        a = cy_bsum(a, s_red); b = cy_bsum(b, s_red);
        const float ik = 1.f / sqrtf(a / D + eps), iq = 1.f / sqrtf(b / D + eps);
        float dt = 0.f;
        for (int i = tid; i < D; i += 512)
            dt += (Ap[t].key[s * D + i] * ik * A0.pnk[s * D + i]) * (Ap[t].R[s * D + i] * iq * A0.pnq[s * D + i]);
        dt = cy_bsum(dt, s_red) * (1.f / sqrtf((float) D));
        const float mag = sqrtf(fmaxf(fabsf(dt), 1e-6f));
        const float g = qr_sigm(dt > 0.f ? mag : (dt < 0.f ? -mag : 0.f));
        if (tid == 0) {
            ws->ple_g[t * HC + s] = g;
            ws->ple_inv[t * HC + s] = 1.f / sqrtf(g * g * vss / D + eps);
        }
    }
}

template <int VT>
__global__ void __launch_bounds__(256) k_v8_ple_conv(const q4c_args * Ap, const q4_v8_ws * ws) {
    constexpr int DIL = NGRAM, HIST = 3 * DIL;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HCD) return;
    const auto & A0 = Ap[0];
    const int pos0 = ws->meta.pos0;
    const int s = c / D;
    #pragma unroll 1
    for (int t = 0; t < VT; ++t) {
        const int pos = pos0 + t;
        const float gated = Ap[t].val[c % D] * ws->ple_g[t * HC + s];
        const float xn = gated * ws->ple_inv[t * HC + s] * A0.pnc[c];
        float o = __half2float(A0.pconv[(size_t) c * 4 + 3]) * xn;
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            const int back = (3 - k) * DIL;
            const float xh = pos < back ? 0.f
                           : (t > back ? A0.ple_pending[(size_t) (t - back - 1) * HCD + c]
                                       : A0.ple_hist[(size_t) ((pos - back) % HIST) * HCD + c]);
            o += __half2float(A0.pconv[(size_t) c * 4 + k]) * xh;
        }
        if (t == 0) A0.ple_hist[(size_t) (pos % HIST) * HCD + c] = xn;
        else        A0.ple_pending[(size_t) (t - 1) * HCD + c] = xn;
        Ap[t].R[c] += gated + qr_silu(o);
    }
}

// ---- 3. Mix12 + Mix3 kernels ----
__global__ void __launch_bounds__(512) k_v8_prequant(const q4c_args * Ap, const float * nw) {
    __shared__ float s_red[CY_W];
    const int t = blockIdx.x;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int base = wave * 1024 + lane * 16;
    const int k32 = lane >> 1;
    const int stream = wave >> 1;
    const float eps = Ap[0].eps;
    const float4 * np = (const float4 *) (nw + base);
    const float4 n0 = np[0], n1 = np[1], n2 = np[2], n3 = np[3];
    const float4 * rp = (const float4 *) (Ap[t].R + base);
    float4 r0 = rp[0], r1 = rp[1], r2 = rp[2], r3 = rp[3];
    float ss = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w
             + r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w
             + r2.x * r2.x + r2.y * r2.y + r2.z * r2.z + r2.w * r2.w
             + r3.x * r3.x + r3.y * r3.y + r3.z * r3.z + r3.w * r3.w;
    ss = qz_wsum_dpp(ss);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    const float iv = rsqrtf((s_red[stream * 2] + s_red[stream * 2 + 1]) / D + eps);
    if (tid < HC)
        Ap[t].inv[tid] = rsqrtf((s_red[tid * 2] + s_red[tid * 2 + 1]) / D + eps);
    r0.x *= iv * n0.x; r0.y *= iv * n0.y; r0.z *= iv * n0.z; r0.w *= iv * n0.w;
    r1.x *= iv * n1.x; r1.y *= iv * n1.y; r1.z *= iv * n1.z; r1.w *= iv * n1.w;
    r2.x *= iv * n2.x; r2.y *= iv * n2.y; r2.z *= iv * n2.z; r2.w *= iv * n2.w;
    r3.x *= iv * n3.x; r3.y *= iv * n3.y; r3.z *= iv * n3.z; r3.w *= iv * n3.w;
    float am = fmaxf(fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w))),
                     fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w))));
    am = fmaxf(am, fmaxf(fmaxf(fmaxf(fabsf(r2.x), fabsf(r2.y)), fmaxf(fabsf(r2.z), fabsf(r2.w))),
                         fmaxf(fmaxf(fabsf(r3.x), fabsf(r3.y)), fmaxf(fabsf(r3.z), fabsf(r3.w)))));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
    const float d = am / 127.f;
    const float id = am > 0.f ? 127.f / am : 0.f;
    if ((lane & 1) == 0) Ap[t].as8k[wave * 32 + k32] = qz_q8_scale(d);
    auto pk4 = [&](float4 v) -> unsigned int {
        return ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
             | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
             | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
             | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
    };
    *(uint4 *) (Ap[t].aq8k + base) = make_uint4(pk4(r0), pk4(r1), pk4(r2), pk4(r3));
}

// 60 blocks x 512 threads (a block a CU). A block's rows (blockIdx.x + i * 60, at most HD_R
// of the N <= 300) load together, then reduce under one barrier: one memory round trip a
// call instead of one per row (each row's sums as before).
constexpr int HD_R = 5;
template <int VT>
__global__ void __launch_bounds__(512, 2) k_v8_hc_di(const q4c_args * Ap, const char * dv_base,
                                                     const __half * ds_base, int64_t ldv, int N) {
    __shared__ float s_red[HD_R][VT][CY_W];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int base = wave * 1024 + lane * 16;
    const int k32 = lane >> 1;
    const int sh_shift = (k32 & 1) << 4;
    const unsigned int voff = (unsigned int) base;
    const unsigned int soff = (unsigned int) ((wave * 32 + (k32 & ~1)) * 2);
    qz_v4u w[HD_R];
    unsigned int sh[HD_R];
    #pragma unroll
    for (int i = 0; i < HD_R; ++i) {
        const int r = blockIdx.x + i * gridDim.x;
        if (r < N) {
            const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r);
            const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dv_base + rb * ldv), (short) 0, HCD, 0x00027000);
            const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (ds_base + rb * 256), (short) 0, 512, 0x00027000);
            w[i] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
            sh[i] = __builtin_amdgcn_raw_buffer_load_b32(rs, soff, 0, 3);
        }
    }
    uint4 qat[VT];
    float sat[VT];
    #pragma unroll
    for (int t = 0; t < VT; ++t) {
        qat[t] = *(const uint4 *) (Ap[t].aq8k + base);
        sat[t] = Ap[t].as8k[wave * 32 + k32];
    }
    #pragma unroll
    for (int i = 0; i < HD_R; ++i) {
        if (blockIdx.x + i * gridDim.x >= N) break;
        const float sw = __half2float(__ushort_as_half((unsigned short) (sh[i] >> sh_shift)));
        float acc[VT];
        #pragma unroll
        for (int t = 0; t < VT; ++t) {
            int dt = 0;
            DOT4(dt, w[i].x, qat[t].x); DOT4(dt, w[i].y, qat[t].y); DOT4(dt, w[i].z, qat[t].z); DOT4(dt, w[i].w, qat[t].w);
            dt += __builtin_amdgcn_update_dpp(0, dt, 0xB1, 0xF, 0xF, true);
            acc[t] = (float) dt * sw * sat[t];
        }
        cy_wsum_even32_batch<VT>(acc);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < VT; ++t) s_red[i][t][wave] = acc[t];
        }
    }
    __syncthreads();
    if (tid < HD_R * VT) {
        const int i = tid / VT, t = tid % VT;
        const int r = blockIdx.x + i * gridDim.x;
        if (r < N) {
            float s = 0.f;
            #pragma unroll
            for (int wv = 0; wv < CY_W; wv++) s += s_red[i][t][wv];
            Ap[t].li[r] = s;
        }
    }
}

template <int VT>
__global__ void __launch_bounds__(VT * 64) k_v8_quant_hcr(const q4c_args * Ap, q4_v8_ws * ws, int has_inj) {
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int t = wave;
    const float4 li4 = ((const float4 *) Ap[t].li)[lane];
    const float x0 = qr_silu(li4.x * (1.f / HC)), x1 = qr_silu(li4.y * (1.f / HC));
    const float x2 = qr_silu(li4.z * (1.f / HC)), x3 = qr_silu(li4.w * (1.f / HC));
    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.f;
    const float id = am > 0.f ? 127.f / am : 0.f;
    ((unsigned int *) (ws->hcr_aq + t * HCR))[lane] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                    | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                    | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                    | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
    if ((lane & 7) == 0) ws->hcr_as[t * (HCR / 32) + (lane >> 3)] = qz_q8_scale(d);
    if (has_inj && lane < HC) Ap[t].inj[lane] = Ap[t].li[HCR + lane] * (1.f / HC);
}

// 64 blocks x 256 threads (4 waves/block = 32 dims/block = 1 Q8_0 block): fuses k_v8_quant_d<0> + df_taps!
template <int VT>
__global__ void __launch_bounds__(256) k_v8_hc_up(const q4c_args * Ap, q4_v8_ws * ws,
                                                  const float * nw, const char * uv_base,
                                                  const __half * us_base, int64_t uldv, int tap) {
    __shared__ int8_t s_aq[VT * HCR];
    __shared__ float s_as[VT * (HCR / 32)];
    __shared__ float s_inv[VT][HC];
    __shared__ float s_mix[VT][32];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    for (int i = tid; i < (VT * HCR) / 4; i += 256)
        ((unsigned int *) s_aq)[i] = ((const unsigned int *) ws->hcr_aq)[i];
    if (tid < VT * (HCR / 32)) s_as[tid] = ws->hcr_as[tid];
    if (tid < VT * HC) s_inv[tid / HC][tid % HC] = Ap[tid / HC].inv[tid % HC];
    __syncthreads();

    const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
    const int d0 = (blockIdx.x * 4 + wave) * 8;
    const int d = d0 + sub;
    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
    const unsigned int voff = (unsigned int) (sub * (int) uldv + li * 16);
    const unsigned int soff = (unsigned int) ((sub * 8 + k32) * 2);
    const unsigned int vlim = (unsigned int) (8 * uldv);

    float acc_m[VT];
    #pragma unroll
    for (int t = 0; t < VT; ++t) acc_m[t] = 0.f;
    #pragma unroll
    for (int c0 = 0; c0 < HC; c0 += 2) {
        const int64_t p0 = (int64_t) c0 * D + db, p1 = (int64_t) (c0 + 1) * D + db;
        const __amdgpu_buffer_rsrc_t rv0 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p0 * uldv), (short) 0, vlim, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs0 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p0 * 8), (short) 0, 128, 0x00027000);
        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p1 * uldv), (short) 0, vlim, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p1 * 8), (short) 0, 128, 0x00027000);
        qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff, 0, 3));
        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv0, voff + 128u, 0, 3));
        const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff, 0, 3);
        const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs0, soff + 8u, 0, 3);
        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 3));
        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff + 128u, 0, 3));
        const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff, 0, 3);
        const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff + 8u, 0, 3);
        asm volatile ("" : "+v"(w0a.x) : "v"(w1b.w), "v"(sh1b));
        const float sw0a = __half2float(__ushort_as_half(sh0a));
        const float sw0b = __half2float(__ushort_as_half(sh0b));
        const float sw1a = __half2float(__ushort_as_half(sh1a));
        const float sw1b = __half2float(__ushort_as_half(sh1b));
        float g0[VT], g1[VT];
        #pragma unroll
        for (int t = 0; t < VT; ++t) {
            const uint4 a0 = *(const uint4 *) (s_aq + t * HCR + li * 16);
            const uint4 a1 = *(const uint4 *) (s_aq + t * HCR + 128 + li * 16);
            const float sa0 = s_as[t * (HCR / 32) + k32];
            const float sa1 = s_as[t * (HCR / 32) + 4 + k32];
            int dt0a = 0, dt0b = 0, dt1a = 0, dt1b = 0;
            DOT4(dt0a, w0a.x, a0.x); DOT4(dt0a, w0a.y, a0.y); DOT4(dt0a, w0a.z, a0.z); DOT4(dt0a, w0a.w, a0.w);
            DOT4(dt0b, w0b.x, a1.x); DOT4(dt0b, w0b.y, a1.y); DOT4(dt0b, w0b.z, a1.z); DOT4(dt0b, w0b.w, a1.w);
            DOT4(dt1a, w1a.x, a0.x); DOT4(dt1a, w1a.y, a0.y); DOT4(dt1a, w1a.z, a0.z); DOT4(dt1a, w1a.w, a0.w);
            DOT4(dt1b, w1b.x, a1.x); DOT4(dt1b, w1b.y, a1.y); DOT4(dt1b, w1b.z, a1.z); DOT4(dt1b, w1b.w, a1.w);
            dt0a += __builtin_amdgcn_update_dpp(0, dt0a, 0xB1, 0xF, 0xF, true);
            dt0b += __builtin_amdgcn_update_dpp(0, dt0b, 0xB1, 0xF, 0xF, true);
            dt1a += __builtin_amdgcn_update_dpp(0, dt1a, 0xB1, 0xF, 0xF, true);
            dt1b += __builtin_amdgcn_update_dpp(0, dt1b, 0xB1, 0xF, 0xF, true);
            g0[t] = (li & 1) == 0 ? ((float) dt0a * sw0a * sa0 + (float) dt0b * sw0b * sa1) : 0.f;
            g1[t] = (li & 1) == 0 ? ((float) dt1a * sw1a * sa0 + (float) dt1b * sw1b * sa1) : 0.f;
            g0[t] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g0[t]), 0x4E, 0xF, 0xF, true));
            g1[t] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(g1[t]), 0x4E, 0xF, 0xF, true));
        }
        float sh_p0[VT], sh_p1[VT];
        #pragma unroll
        for (int t = 0; t < VT; ++t) { sh_p0[t] = __shfl_xor(g0[t], 4, 8); sh_p1[t] = __shfl_xor(g1[t], 4, 8); }
        if (li == 0 && d < D) {
            const int64_t pc0 = (int64_t) c0 * D + d, pc1 = (int64_t) (c0 + 1) * D + d;
            const float nw0 = nw[pc0], nw1 = nw[pc1];
            #pragma unroll
            for (int t = 0; t < VT; ++t) {
                acc_m[t] += (Ap[t].R[pc0] * s_inv[t][c0] * nw0) * qr_sigm(g0[t] + sh_p0[t]);
                acc_m[t] += (Ap[t].R[pc1] * s_inv[t][c0 + 1] * nw1) * qr_sigm(g1[t] + sh_p1[t]);
            }
        }
    }
    if (li == 0 && d < D) {
        const int local_d = wave * 8 + sub;
        #pragma unroll
        for (int t = 0; t < VT; ++t) {
            const float mv = acc_m[t] * (1.f / HC);
            Ap[t].mixed[d] = mv;
            if (tap >= 0 && Ap[0].df_taps)
                Ap[0].df_taps[((size_t) t * 5 + tap) * D + d] = mv;
            s_mix[t][local_d] = mv;
        }
    }
    __syncthreads();
    if (tid < VT * 32) {
        const int t = tid >> 5;
        const int j = tid & 31;
        const float x = s_mix[t][j];
        float am = fabsf(x);
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        const float sc = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ws->aq[t * D + blockIdx.x * 32 + j] = (int8_t) qz_q8_code(x, id);
        if (j == 0) ws->as[t * (D / 32) + blockIdx.x] = qz_q8_scale(sc);
    }
}

// k_v8_quant_hcr + k_v8_hc_up in one launch, same sums (the graph verifier's; the wide checks
// keep the two as their reference). 32 blocks x 1024 threads, 64 dims (2 Q8 groups) a block.
// Wave w: the dots of dims (w & 7) * 8 .. + 8, streams 2 * (w >> 3) .. + 1, gate inputs to LDS.
// Then wave t < VT finishes row t's 64 dims a lane each (gates, R * inv * norm terms summed in
// stream order as k_v8_hc_up, its Q8 quant in-wave). Waves 0 .. VT-1 also quantize row t's li
// first, after every load is issued.
// VT: the rows it holds (8 here, 16 in the wide round), nr <= VT of them live.
template <int VT, class WS = q4_v8_ws>
__global__ void __launch_bounds__(1024) k_v8_hc_upq(const q4c_args * Ap, WS * ws, int has_inj,
                                                    const float * nw, const char * uv_base,
                                                    const __half * us_base, int64_t uldv, int tap, int nr) {
    static_assert(VT <= 16, "a row a wave of the 16");
    __shared__ int8_t s_aq[VT * HCR];
    __shared__ float s_as[VT * (HCR / 32)];
    __shared__ float s_g[HC][VT][64];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int dg = wave & 7, ch = wave >> 3;
    const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
    const int ld = dg * 8 + sub;
    const int d0 = blockIdx.x * 64 + dg * 8;
    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
    const unsigned int voff = (unsigned int) (sub * (int) uldv + li * 16);
    const unsigned int sa = (unsigned int) ((sub * 8 + k32) * 2), sb = sa + 8u;
    const unsigned int vlim = (unsigned int) (8 * uldv);
    const int tw = __builtin_amdgcn_readfirstlane(wave < nr ? wave : 0);   // the row this wave finishes
    const int dl = blockIdx.x * 64 + lane;                                // its lane's dim
    float4 l4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float rr[HC], nn[HC];
    if (wave < nr) {
        const __amdgpu_buffer_rsrc_t rl = __builtin_amdgcn_make_buffer_rsrc((void *) Ap[tw].li, (short) 0, HCR * 4, 0x00027000);
        l4 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rl, (unsigned int) lane * 16u, 0, 0));
    }
    qz_v4u wa[2], wb[2];
    unsigned int sha[2], shb[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = 2 * ch + j;
        const int64_t p = (int64_t) c * D + db;
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p * uldv), (short) 0, vlim, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p * 8), (short) 0, 128, 0x00027000);
        wa[j] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
        wb[j] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 128u, 0, 3));
        sha[j] = __builtin_amdgcn_raw_buffer_load_b32(rs, sa & ~3u, 0, 3);
        shb[j] = __builtin_amdgcn_raw_buffer_load_b32(rs, sb & ~3u, 0, 3);
    }
    if (wave < nr) {
        const __amdgpu_buffer_rsrc_t rn = __builtin_amdgcn_make_buffer_rsrc((void *) nw, (short) 0, HCD * 4, 0x00027000);
        const __amdgpu_buffer_rsrc_t rR = __builtin_amdgcn_make_buffer_rsrc((void *) Ap[tw].R, (short) 0, HCD * 4, 0x00027000);
        #pragma unroll
        for (int c = 0; c < HC; ++c) {
            nn[c] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rn, (unsigned int) ((c * D + dl) * 4), 0, 0));
            rr[c] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rR, (unsigned int) ((c * D + dl) * 4), 0, 0));
        }
        // k_v8_quant_hcr's sums, row tw
        const float x0 = qr_silu(l4.x * (1.f / HC)), x1 = qr_silu(l4.y * (1.f / HC));
        const float x2 = qr_silu(l4.z * (1.f / HC)), x3 = qr_silu(l4.w * (1.f / HC));
        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float dq = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ((unsigned int *) (s_aq + tw * HCR))[lane] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                   | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                   | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                   | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
        if ((lane & 7) == 0) s_as[tw * (HCR / 32) + (lane >> 3)] = qz_q8_scale(dq);
        if (has_inj && blockIdx.x == 0 && lane < HC) Ap[tw].inj[lane] = Ap[tw].li[HCR + lane] * (1.f / HC);
    }
    __syncthreads();

    float swa[2], swb[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        swa[j] = __half2float(__ushort_as_half((unsigned short) (sha[j] >> ((sa & 2u) * 8u))));
        swb[j] = __half2float(__ushort_as_half((unsigned short) (shb[j] >> ((sb & 2u) * 8u))));
    }

    #pragma unroll
    for (int t = 0; t < VT; ++t) {
        if (t >= nr) break;
        const uint4 a0 = *(const uint4 *) (s_aq + t * HCR + li * 16);
        const uint4 a1 = *(const uint4 *) (s_aq + t * HCR + 128 + li * 16);
        const float sa0 = s_as[t * (HCR / 32) + k32];
        const float sa1 = s_as[t * (HCR / 32) + 4 + k32];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int da = 0, dbb = 0;
            DOT4(da, wa[j].x, a0.x); DOT4(da, wa[j].y, a0.y); DOT4(da, wa[j].z, a0.z); DOT4(da, wa[j].w, a0.w);
            DOT4(dbb, wb[j].x, a1.x); DOT4(dbb, wb[j].y, a1.y); DOT4(dbb, wb[j].z, a1.z); DOT4(dbb, wb[j].w, a1.w);
            da += __builtin_amdgcn_update_dpp(0, da, 0xB1, 0xF, 0xF, true);
            dbb += __builtin_amdgcn_update_dpp(0, dbb, 0xB1, 0xF, 0xF, true);
            float v = (li & 1) == 0 ? ((float) da * swa[j] * sa0 + (float) dbb * swb[j] * sa1) : 0.f;
            v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
            // lane li = 0: v + lane + 4's v (row_ror 12), as __shfl_xor(v, 4, 8)
            const float gg = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x12C, 0xF, 0xF, true));
            if (li == 0) s_g[2 * ch + j][t][ld] = gg;
        }
    }
    __syncthreads();
    if (wave < nr) {
        float acc = 0.f;
        #pragma unroll
        for (int c = 0; c < HC; ++c)
            acc += (rr[c] * Ap[tw].inv[c] * nn[c]) * qr_sigm(s_g[c][tw][lane]);
        const float mv = acc * (1.f / HC);
        Ap[tw].mixed[dl] = mv;
        if (tap >= 0 && Ap[0].df_taps)
            Ap[0].df_taps[((size_t) tw * 5 + tap) * D + dl] = mv;
        float am = fabsf(mv);
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        const float sc = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ws->aq[tw * D + dl] = (int8_t) qz_q8_code(mv, id);
        if ((lane & 31) == 0) ws->as[tw * (D / 32) + blockIdx.x * 2 + (lane >> 5)] = qz_q8_scale(sc);
    }
}

// 64-block x 512-thread variant of k_v8_hc_upq for VT <= 8: 32 dims/block (1 Q8_0 group),
// 8 waves/block = 2 blocks/CU -> saturates all 60 MI50 CUs across all 81 sublayers (0-ULP bit-exact).
template <int VT, class WS = q4_v8_ws>
__global__ void __launch_bounds__(512, 2) k_v8_hc_upq_512(const q4c_args * Ap, WS * ws, int has_inj,
                                                          const float * nw, const char * uv_base,
                                                          const __half * us_base, int64_t uldv, int tap, int nr) {
    static_assert(VT <= 8, "a row a wave of the 8");
    __shared__ int8_t s_aq[VT * HCR];
    __shared__ float s_as[VT * (HCR / 32)];
    __shared__ float s_g[HC][VT][32];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int dg = wave & 3, ch = wave >> 2;
    const int sub = lane >> 3, li = lane & 7, k32 = li >> 1;
    const int ld = dg * 8 + sub;
    const int d0 = blockIdx.x * 32 + dg * 8;
    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);
    const unsigned int voff = (unsigned int) (sub * (int) uldv + li * 16);
    const unsigned int sa = (unsigned int) ((sub * 8 + k32) * 2), sb = sa + 8u;
    const unsigned int vlim = (unsigned int) (8 * uldv);
    const int tw = __builtin_amdgcn_readfirstlane(wave < nr ? wave : 0);
    const int dl = blockIdx.x * 32 + lane;
    float4 l4 = make_float4(0.f, 0.f, 0.f, 0.f);
    float rr[HC], nn[HC];
    if (wave < nr) {
        const __amdgpu_buffer_rsrc_t rl = __builtin_amdgcn_make_buffer_rsrc((void *) Ap[tw].li, (short) 0, HCR * 4, 0x00027000);
        l4 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rl, (unsigned int) lane * 16u, 0, 0));
    }
    qz_v4u wa[2], wb[2];
    unsigned int sha[2], shb[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = 2 * ch + j;
        const int64_t p = (int64_t) c * D + db;
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (uv_base + p * uldv), (short) 0, vlim, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (us_base + p * 8), (short) 0, 128, 0x00027000);
        wa[j] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 3));
        wb[j] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff + 128u, 0, 3));
        sha[j] = __builtin_amdgcn_raw_buffer_load_b32(rs, sa & ~3u, 0, 3);
        shb[j] = __builtin_amdgcn_raw_buffer_load_b32(rs, sb & ~3u, 0, 3);
    }
    if (wave < nr) {
        if (lane < 32) {
            const __amdgpu_buffer_rsrc_t rn = __builtin_amdgcn_make_buffer_rsrc((void *) nw, (short) 0, HCD * 4, 0x00027000);
            const __amdgpu_buffer_rsrc_t rR = __builtin_amdgcn_make_buffer_rsrc((void *) Ap[tw].R, (short) 0, HCD * 4, 0x00027000);
            #pragma unroll
            for (int c = 0; c < HC; ++c) {
                nn[c] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rn, (unsigned int) ((c * D + dl) * 4), 0, 0));
                rr[c] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rR, (unsigned int) ((c * D + dl) * 4), 0, 0));
            }
        }
        const float x0 = qr_silu(l4.x * (1.f / HC)), x1 = qr_silu(l4.y * (1.f / HC));
        const float x2 = qr_silu(l4.z * (1.f / HC)), x3 = qr_silu(l4.w * (1.f / HC));
        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float dq = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ((unsigned int *) (s_aq + tw * HCR))[lane] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                   | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                   | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                   | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
        if ((lane & 7) == 0) s_as[tw * (HCR / 32) + (lane >> 3)] = qz_q8_scale(dq);
        if (has_inj && blockIdx.x == 0 && lane < HC) Ap[tw].inj[lane] = Ap[tw].li[HCR + lane] * (1.f / HC);
    }
    __syncthreads();

    float swa[2], swb[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        swa[j] = __half2float(__ushort_as_half((unsigned short) (sha[j] >> ((sa & 2u) * 8u))));
        swb[j] = __half2float(__ushort_as_half((unsigned short) (shb[j] >> ((sb & 2u) * 8u))));
    }

    #pragma unroll
    for (int t = 0; t < VT; ++t) {
        if (t >= nr) break;
        const uint4 a0 = *(const uint4 *) (s_aq + t * HCR + li * 16);
        const uint4 a1 = *(const uint4 *) (s_aq + t * HCR + 128 + li * 16);
        const float sa0 = s_as[t * (HCR / 32) + k32];
        const float sa1 = s_as[t * (HCR / 32) + 4 + k32];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int da = 0, dbb = 0;
            DOT4(da, wa[j].x, a0.x); DOT4(da, wa[j].y, a0.y); DOT4(da, wa[j].z, a0.z); DOT4(da, wa[j].w, a0.w);
            DOT4(dbb, wb[j].x, a1.x); DOT4(dbb, wb[j].y, a1.y); DOT4(dbb, wb[j].z, a1.z); DOT4(dbb, wb[j].w, a1.w);
            da += __builtin_amdgcn_update_dpp(0, da, 0xB1, 0xF, 0xF, true);
            dbb += __builtin_amdgcn_update_dpp(0, dbb, 0xB1, 0xF, 0xF, true);
            float v = (li & 1) == 0 ? ((float) da * swa[j] * sa0 + (float) dbb * swb[j] * sa1) : 0.f;
            v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xF, 0xF, true));
            const float gg = v + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x12C, 0xF, 0xF, true));
            if (li == 0) s_g[2 * ch + j][t][ld] = gg;
        }
    }
    __syncthreads();
    if (wave < nr && lane < 32) {
        float acc = 0.f;
        #pragma unroll
        for (int c = 0; c < HC; ++c)
            acc += (rr[c] * Ap[tw].inv[c] * nn[c]) * qr_sigm(s_g[c][tw][lane]);
        const float mv = acc * (1.f / HC);
        Ap[tw].mixed[dl] = mv;
        if (tap >= 0 && Ap[0].df_taps)
            Ap[0].df_taps[((size_t) tw * 5 + tap) * D + dl] = mv;
        float am = fabsf(mv);
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        const float sc = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ws->aq[tw * D + dl] = (int8_t) qz_q8_code(mv, id);
        if (lane == 0) ws->as[tw * (D / 32) + blockIdx.x] = qz_q8_scale(sc);
    }
}

// Quantize a D-wide vector per row (src_kind: 0=mixed + optional tap, 1=emb, 2=ao) -> ws->aq/as
template <int SRC_KIND, class WS = q4_v8_ws>
__global__ void __launch_bounds__(512) k_v8_quant_d(const q4c_args * Ap, WS * ws, int tap) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float * src = SRC_KIND == 0 ? Ap[t].mixed : (SRC_KIND == 1 ? Ap[t].emb : Ap[t].ao);
    const float4 v = ((const float4 *) src)[tid];
    if constexpr (SRC_KIND == 0) {
        if (tap >= 0 && Ap[0].df_taps)
            ((float4 *) (Ap[0].df_taps + ((size_t) t * 5 + tap) * D))[tid] = v;
    }
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.f;
    const float id = am > 0.f ? 127.f / am : 0.f;
    ((unsigned int *) (ws->aq + t * D))[tid] = ((unsigned int) qz_q8_code(v.x, id) & 0xffu)
                                             | (((unsigned int) qz_q8_code(v.y, id) & 0xffu) << 8)
                                             | (((unsigned int) qz_q8_code(v.z, id) & 0xffu) << 16)
                                             | (((unsigned int) qz_q8_code(v.w, id) & 0xffu) << 24);
    if ((tid & 7) == 0) ws->as[t * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
}

// ---- 4. High-occupancy K=2048 ISA paired GEMV (120 blocks x 512 threads = 16 waves/CU, <=64 VGPRs!) ----
// DST_KIND: 0=y (qkvz), 1=part (ssm_out/wo; PCIe send coalesced in exch_sum), 2=qg (wq), 3=key (ple_key), 4=val (ple_value)
template <int VT, int DST_KIND>
__global__ void __launch_bounds__(512, 2) k_v8_gemv_2k(const q4c_args * Ap, const q4_v8_ws * ws,
                                                       const char * vb, const __half * sb, int n) {
    static_assert(VT == 3 || VT == 4 || VT == 6 || VT == 8, "k_v8_gemv_2k supports VT in {3, 4, 6, 8}");
    constexpr int VT_PAD = (VT <= 4) ? 4 : 8;
    __shared__ uint4 s_aq[VT_PAD * (D / 16)];
    __shared__ float s_as[(D / 32) * VT_PAD];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint4 * av4 = reinterpret_cast<const uint4 *>(ws->aq);
    for (int i = tid; i < VT * (D / 16); i += 512) s_aq[i] = av4[i];
    if (tid < VT * (D / 32)) {
        const int t = tid >> 6, u = tid & 63;
        s_as[u * VT_PAD + t] = ws->as[tid];
    }
    __syncthreads();

    const unsigned lds_a0 = (unsigned)(size_t)&s_aq[lane];
    const unsigned lds_a1 = (unsigned)(size_t)&s_aq[64 + lane];
    const unsigned lds_s0 = (unsigned)(size_t)&s_as[(lane >> 1) * VT_PAD];
    const unsigned lds_s1 = (unsigned)(size_t)&s_as[(32 + (lane >> 1)) * VT_PAD];

    const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc(
        (void *) vb, (short) 0, (int64_t) n * D, 0x00027000);
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc(
        (void *) sb, (short) 0, (int64_t) n * (D / 16), 0x00027000);
    const unsigned voff = (unsigned)(lane * 16);
    const int k32 = lane >> 1;
    const int sh_shift = (k32 & 1) << 4;
    const unsigned soff = (unsigned)((k32 & ~1) * 2);

    auto store = [&](int t, int r, float v) {
        if constexpr (DST_KIND == 0)      Ap[t].y[r] = v;
        else if constexpr (DST_KIND == 1) Ap[t].part[r] = v;
        else if constexpr (DST_KIND == 2) Ap[t].qg[r] = v;
        else if constexpr (DST_KIND == 3) Ap[t].key[r] = v;
        else                              Ap[t].val[r] = v;
    };

    const int ngr = (n + 1) >> 1;
    const int stride_w = gridDim.x * 8;
    for (int gw = __builtin_amdgcn_readfirstlane(blockIdx.x * 8 + wave); gw < ngr; gw += stride_w) {
        const int r0 = gw * 2;
        const int rr0 = min(r0, n - 1);
        const int rr1 = min(r0 + 1, n - 1);
        const unsigned wo0 = (unsigned) rr0 * (unsigned) D;
        const unsigned wo1 = (unsigned) rr1 * (unsigned) D;
        const unsigned so0 = (unsigned) rr0 * (unsigned)(D / 16);
        const unsigned so1 = (unsigned) rr1 * (unsigned)(D / 16);

        const qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo0 + voff, 0, 2));
        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo1 + voff, 0, 2));
        const unsigned int sh0a = __builtin_amdgcn_raw_buffer_load_b32(rs, so0 + soff, 0, 0);
        const unsigned int sh1a = __builtin_amdgcn_raw_buffer_load_b32(rs, so1 + soff, 0, 0);

        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo0 + 1024u + voff, 0, 2));
        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo1 + 1024u + voff, 0, 2));
        const unsigned int sh0b = __builtin_amdgcn_raw_buffer_load_b32(rs, so0 + 64u + soff, 0, 0);
        const unsigned int sh1b = __builtin_amdgcn_raw_buffer_load_b32(rs, so1 + 64u + soff, 0, 0);

        if constexpr (VT > 4) {
            float fv[16];
            v8_isa_dot8x2_2k(w0a, w1a,
                             __half2float(__ushort_as_half((unsigned short) (sh0a >> sh_shift))),
                             __half2float(__ushort_as_half((unsigned short) (sh1a >> sh_shift))),
                             lds_a0, lds_s0, fv, true);
            v8_isa_dot8x2_2k(w0b, w1b,
                             __half2float(__ushort_as_half((unsigned short) (sh0b >> sh_shift))),
                             __half2float(__ushort_as_half((unsigned short) (sh1b >> sh_shift))),
                             lds_a1, lds_s1, fv, false);
            const float val = v8_tsum_even<16>(fv, lane);
            if ((lane & 3) == 0) {
                const int k = lane >> 2;
                const int vt = k >> 1, vs = k & 1;
                if (vt < VT && r0 + vs < n) store(vt, r0 + vs, val);
            }
        } else {
            float fv[8];
            v4_isa_dot4x2_2k(w0a, w1a,
                             __half2float(__ushort_as_half((unsigned short) (sh0a >> sh_shift))),
                             __half2float(__ushort_as_half((unsigned short) (sh1a >> sh_shift))),
                             lds_a0, lds_s0, fv, true);
            v4_isa_dot4x2_2k(w0b, w1b,
                             __half2float(__ushort_as_half((unsigned short) (sh0b >> sh_shift))),
                             __half2float(__ushort_as_half((unsigned short) (sh1b >> sh_shift))),
                             lds_a1, lds_s1, fv, false);
            const float val = v8_tsum_even<8>(fv, lane);
            if ((lane & 7) == 0) {
                const int k = lane >> 3;
                const int vt = k >> 1, vs = k & 1;
                if (vt < VT && r0 + vs < n) store(vt, r0 + vs, val);
            }
        }
    }
}

// ---- 5. GDN layer kernels ----
template <int VT>
__global__ void __launch_bounds__(256) k_v8_ba(const q4c_args * Ap, const q4_v8_ws * ws, int il) {
    constexpr int NQ = QR_CCHL + QR_HVL * SS;
    const q4c_layer & L = Ap[0].L[il];
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (gw >= 2 * QR_HVL) return;
    float v[VT];
    qz_gemv_coal16_t<VT, D, 3>((const unsigned char *) ws->aq, ws->as,
                               (const char *) L.ba.v, L.ba.s, 2 * QR_HVL, gw, lane, v);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < VT; ++t) Ap[t].y[NQ + gw] = v[t];
    }
}

// Fused conv1d (blocks 0..15) + ba (blocks 16..23): eliminates 30 glue launches/round, 0-ULP bit-exact!
template <int VT>
__global__ void __launch_bounds__(256) k_v8_conv1d_ba(const q4c_args * Ap, const q4_v8_ws * ws, int il) {
    constexpr int CONV_BLKS = (QR_CCHL + 255) / 256;
    const q4c_layer & L = Ap[0].L[il];
    if (blockIdx.x < CONV_BLKS) {
        const int c = blockIdx.x * 256 + threadIdx.x;
        if (c >= QR_CCHL) return;
        const int n_rep = ws->meta.n_rep;
        float * h = L.gdn_hist;
        float h0 = h[c], h1 = h[QR_CCHL + c], h2 = h[2 * QR_CCHL + c];
        for (int r = 0; r < n_rep; ++r) {
            h0 = h1; h1 = h2; h2 = L.gdn_rep_y[(size_t) r * QR_CCHL + c];
        }
        const float * wc = L.conv + (size_t) c * 4;
        const float x0 = Ap[0].y[c];
        const float o0 = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x0;
        h[c] = h1; h[QR_CCHL + c] = h2; h[2 * QR_CCHL + c] = x0;
        Ap[0].conv[c] = qr_silu(o0);
        h0 = h1; h1 = h2; h2 = x0;
        #pragma unroll
        for (int t = 1; t < VT; ++t) {
            const float xt = Ap[t].y[c];
            const float ot = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * xt;
            Ap[t].conv[c] = qr_silu(ot);
            L.gdn_rep_y[(size_t) (t - 1) * QR_CCHL + c] = xt;
            h0 = h1; h1 = h2; h2 = xt;
        }
    } else {
        constexpr int NQ = QR_CCHL + QR_HVL * SS;
        const int gw = (blockIdx.x - CONV_BLKS) * 4 + (threadIdx.x >> 6);
        const int lane = threadIdx.x & 63;
        if (gw >= 2 * QR_HVL) return;
        float v[VT];
        qz_gemv_coal16_t<VT, D, 3>((const unsigned char *) ws->aq, ws->as,
                                   (const char *) L.ba.v, L.ba.s, 2 * QR_HVL, gw, lane, v);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < VT; ++t) Ap[t].y[NQ + gw] = v[t];
        }
    }
}

template <int VT>
__global__ void __launch_bounds__(512) k_v8_gdn_step(const q4c_args * Ap, const q4_v8_ws * ws, int il) {
    __shared__ __attribute__((aligned(16))) cy_gdn_sm_t<VT> gdn;
    cy_gdn_step_t<VT>(Ap[0].L[il], Ap, ws->meta.n_rep, Ap[0].eps, &gdn, threadIdx.x);
}

__global__ void __launch_bounds__(512) k_v8_gdn_quant(const q4c_args * Ap, q4_v8_ws * ws, int il) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x, l32 = tid & 31;
    const q4c_layer & L = Ap[0].L[il];
    const float eps = Ap[0].eps;
    const float4 o  = ((const float4 *) Ap[t].fo)[tid];
    const float4 sn = ((const float4 *) L.ssm_norm)[l32];
    const float4 zv = ((const float4 *) (Ap[t].y + QR_CCHL))[tid];
    float ss_ = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    ss_ += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(ss_), 0xB1, 0xF, 0xF, true));
    ss_ += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(ss_), 0x4E, 0xF, 0xF, true));
    ss_ += __shfl_xor(ss_, 4, 32);
    ss_ += __shfl_xor(ss_, 8, 32);
    ss_ += __shfl_xor(ss_, 16, 32);
    const float inv = rsqrtf(ss_ / SS + eps);
    const float x0 = o.x * inv * sn.x * qr_sigm(zv.x);
    const float x1 = o.y * inv * sn.y * qr_sigm(zv.y);
    const float x2 = o.z * inv * sn.z * qr_sigm(zv.z);
    const float x3 = o.w * inv * sn.w * qr_sigm(zv.w);
    float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
    am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float d = am / 127.f;
    const float id = am > 0.f ? 127.f / am : 0.f;
    ((unsigned int *) (ws->aq + t * D))[tid] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                             | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                             | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                             | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
    if ((tid & 7) == 0) ws->as[t * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
    if (t > 0) {
        constexpr int NQ = QR_CCHL + QR_HVL * SS;
        for (int c = tid; c < QR_CCHL; c += 512)
            L.gdn_rep_conv[(size_t) (t - 1) * QR_CCHL + c] = Ap[t].conv[c];
        if (tid < 2 * QR_HVL)
            L.gdn_rep_ba[(size_t) (t - 1) * 2 * QR_HVL + tid] = Ap[t].y[NQ + tid];
    }
}

// ---- 6. Attention layer kernels (dense + sparse QSA) ----
template <int VT, bool SPARSE>
__global__ void __launch_bounds__(256) k_v8_wkv_idx(const q4c_args * Ap, const q4_v8_ws * ws, int il) {
    const q4c_layer & L = Ap[0].L[il];
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if (gw < 2 * HD) {
        const bool is_k = gw < HD;
        const qw & W = is_k ? L.wk : L.wv;
        float v[VT];
        qz_gemv_coal16_t<VT, D, 3>((const unsigned char *) ws->aq, ws->as,
                                   (const char *) W.v, W.s, HD, is_k ? gw : (gw - HD), lane, v);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < VT; ++t) {
                if (is_k) Ap[t].kr[gw] = v[t]; else Ap[t].vr[gw - HD] = v[t];
            }
        }
    } else if (L.index.raw) {
        constexpr int IDX_ROWS = SPARSE ? (NIDX + 1) * IDXD : IDXD;
        const int r = gw - 2 * HD;
        if (r < IDX_ROWS) {
            const bool is_key = r < IDXD;
            const int pos0 = ws->meta.pos0;
            const float * mx[VT];
            #pragma unroll
            for (int t = 0; t < VT; ++t) mx[t] = Ap[t].mixed;
            float acc[VT];
            cy_bf16_dot_2k_p<VT>(is_key ? L.index.wk_bf16 : L.index.wq_bf16,
                                 is_key ? r : (r - IDXD), mx, lane, acc);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < VT; ++t) {
                    if (is_key) L.index.raw[(size_t) q4_phys_row(Ap[0].ptab, pos0 + t) * IDXD + r] = __float2half(acc[t]);
                    else        Ap[t].index_q[r - IDXD] = acc[t];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_v8_qknorm_rope(const q4c_args * Ap, const q4_v8_ws * ws, int il) {
    __shared__ float s_red[4];
    __shared__ float s_x[HD];
    const q4c_layer & L = Ap[0].L[il];
    const int tid = threadIdx.x;
    const int u = blockIdx.x;
    const int t = u / (QR_HQL + 1), h = u % (QR_HQL + 1);
    const int pos = ws->meta.pos0 + t;
    const float eps = Ap[0].eps;
    const float * src = h < QR_HQL ? Ap[t].qg + (size_t) h * 2 * HD : nullptr;
    const float xv = h < QR_HQL ? src[tid] : Ap[t].kr[tid];
    const float ws_v = qr_wsum(xv * xv);
    if ((tid & 63) == 0) s_red[tid >> 6] = ws_v;
    __syncthreads();
    const float ms = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / HD;
    s_x[tid] = xv / sqrtf(ms + eps) * (h < QR_HQL ? L.qn[tid] : L.kn[tid]);
    __syncthreads();
    float o = s_x[tid];
    if (tid < ROPE) {
        const int i = tid % (ROPE / 2);
        const float th = (float) (pos + Ap[0].rope_shift) * powf(Ap[0].rope_base, -2.f * i / ROPE);
        const float c = cosf(th), sn = sinf(th);
        o = tid < ROPE / 2 ? s_x[i] * c - s_x[i + ROPE / 2] * sn : s_x[i] * sn + s_x[i + ROPE / 2] * c;
    }
    if (h < QR_HQL) Ap[t].q16[h * HD + tid] = __float2half(o);
    else {
        const int pr = q4_phys_row(Ap[0].ptab, pos);
        if (L.kc_q) { q4_kv_store_q8(o, L.kc_q, L.kc_s, (size_t) pr, tid); q4_kv_store_q8(Ap[t].vr[tid], L.vc_q, L.vc_s, (size_t) pr, tid); }
        else { L.kc[(size_t) pr * HD + tid] = __float2half(o); L.vc[(size_t) pr * HD + tid] = __float2half(Ap[t].vr[tid]); }
    }
}

template <bool SPARSE>
__global__ void __launch_bounds__(512) k_v8_qsa_pool_query(const q4c_args * Ap, q4_v8_ws * ws, int il) {
    const q4c_layer & L = Ap[0].L[il];
    if (!L.index.raw) return;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int pos = ws->meta.pos0 + t;
    if constexpr (SPARSE) {
        if (wave < NIDX && pos >= QSA_FIRST)
            cy_qsa_query(Ap[t], L.index, Ap[t].index_q + wave * IDXD, pos);
        // Zero Pass-1 12-bit histogram (4096 uint32s = 8 per thread) in L2 before k_v8_qsa_score!
        for (int b = tid; b < 4096; b += 512) ws->qsa_hist[t][b] = 0u;
        if (tid == 0) { ws->qsa_a_cnt[t] = 0u; ws->qsa_c_cnt[t] = 0u; }
    }
    if (wave == NIDX && (pos + 1) % CRATIO == 0)
        cy_qsa_pool(Ap[0], L.index, (pos + 1) / CRATIO - 1);
}

// Adapted from qsa_score_gemm (qwen4_qsa.h): ncu blocks x (VT*64) threads (VT waves = VT rows).
// Each wave owns 1 row t = w, keeps its q[4][128] in VGPRs, and all VT waves share the
// 64-pool key tile in 24 KB LDS. Zero ds_bpermute shuffles (only 3 single-cycle DPP ops),
// VT x HBM reuse of L.index.pooled, fused Pass-1 12-bit histogram into L2-resident ws->qsa_hist!
template <int VT>
__global__ void __launch_bounds__(VT * 64) k_v8_qsa_score(const q4c_args * Ap, q4_v8_ws * ws, int il) {
    __shared__ __attribute__((aligned(16))) __half ks[QSG_SUB][8][QSG_PAD]; // 24 KB
    const q4c_layer & L = Ap[0].L[il];
    if (!L.index.raw) return;
    const int pos0 = ws->meta.pos0;
    const int first = max(0, QSA_FIRST - pos0);
    if (first >= VT) return;
    const int tid = threadIdx.x, w = tid >> 6, lane = tid & 63, c = lane & 7, slot = lane >> 3;
    const int last_complete = (pos0 + VT) / CRATIO;
    const bool row_ok = w >= first;
    const int rend = row_ok ? (pos0 + w + 1) / CRATIO : 0;
    float * const sc_row = Ap[w].index_scores;
    float qlo[NIDX][8], qhi[NIDX][8];
    const float * const qr = Ap[w].index_q;
    #pragma unroll
    for (int h = 0; h < NIDX; ++h) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            qlo[h][m] = row_ok ? qr[h * IDXD + c + 8 * m] : 0.f;
            qhi[h][m] = row_ok ? qr[h * IDXD + 64 + c + 8 * m] : 0.f;
        }
    }
    const __half * const pooled = L.index.pooled;
    for (int base = blockIdx.x * QSG_SUB; base < last_complete; base += gridDim.x * QSG_SUB) {
        __syncthreads();
        for (int i = tid; i < QSG_SUB * (IDXD / 8); i += VT * 64) {
            const int pl = i / (IDXD / 8), e0 = (i % (IDXD / 8)) * 8, pp = base + pl;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (pp < last_complete) v = *(const uint4 *) (pooled + (size_t) q4_phys_pool(Ap[0].ptab, pp) * IDXD + e0);
            const __half * hv = (const __half *) &v;
            const int m = (e0 & 63) >> 3, off = e0 >= 64 ? 8 : 0;
            #pragma unroll
            for (int cc = 0; cc < 8; ++cc) ks[pl][cc][off + m] = hv[cc];
        }
        __syncthreads();
        const int nsub = min(QSG_SUB, last_complete - base);
        for (int pl = slot; pl < nsub; pl += 8) {
            const uint4 a = *(const uint4 *) &ks[pl][c][0], b = *(const uint4 *) &ks[pl][c][8];
            const __half * ha = (const __half *) &a, * hb = (const __half *) &b;
            float klo[8], khi[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) { klo[m] = __half2float(ha[m]); khi[m] = __half2float(hb[m]); }
            float sum = 0.f;
            #pragma unroll
            for (int h = 0; h < NIDX; ++h) {
                float tt[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) tt[m] = __builtin_fmaf(qlo[h][m], klo[m], __fmul_rn(khi[m], qhi[h][m]));
                float x = ((tt[0] + tt[4]) + (tt[2] + tt[6])) + ((tt[1] + tt[5]) + (tt[3] + tt[7]));
                x += qz_dpp<0x12c, false>(x);
                x += qz_dpp<0x4e, false>(x);
                x += qz_dpp<0xb1, false>(x);
                sum += fmaxf(0.f, x);
            }
            const int pp = base + pl;
            if (c == 0 && pp < rend) {
                sc_row[pp] = sum;
                if (Ap[0].index_gather && rend > QSA_SHORT_POOLS)
                    atomicAdd(&ws->qsa_hist[w][__float_as_uint(sum) >> 19], 1u);
            }
        }
    }
}

// Multi-block 0-ULP QSA fast12 Stage A: descending prefix sum over L2-resident Pass-1 histogram.
__global__ void __launch_bounds__(512) k_v8_qsa_cutoff(const q4c_args * Ap, q4_v8_ws * ws, int il) {
    __shared__ uint32_t s_wtot[8];
    const q4c_layer & L = Ap[0].L[il];
    if (!L.index.raw) return;
    const int t = blockIdx.x;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int pos = ws->meta.pos0 + t;
    if (pos < QSA_FIRST) {
        if (tid == 0) ws->qsa_mode[t] = 0;
        return;
    }
    const int complete = (pos + 1) / CRATIO;
    if (complete <= QSA_SHORT_POOLS || !Ap[0].index_gather) {
        if (tid == 0) ws->qsa_mode[t] = 0;
        return;
    }
    const uint32_t * hist = ws->qsa_hist[t];
    const int chunk_base = (511 - tid) * 8;
    int s = 0;
    #pragma unroll
    for (int k = 7; k >= 0; --k) s += (int) hist[chunk_base + k];
    int x = s;
    #pragma unroll
    for (int o = 1; o < 64; o <<= 1) {
        const int y = __shfl_up(x, o, 64);
        if (lane >= o) x += y;
    }
    if (lane == 63) s_wtot[wave] = (uint32_t) x;
    __syncthreads();
    int w_off = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < wave) w_off += (int) s_wtot[w];
    const int incl = w_off + x;
    const int excl = incl - s;
    if (excl < QSA_KEEP && incl >= QSA_KEEP) {
        int acc = excl;
        for (int k = 7; k >= 0; --k) {
            const int b = chunk_base + k;
            const int c = (int) hist[b];
            if (acc + c >= QSA_KEEP) {
                ws->qsa_cutoff_hi[t] = (uint32_t) b;
                ws->qsa_above[t] = acc;
                ws->qsa_in_bin[t] = c;
                ws->qsa_mode[t] = (c > QSA_FAST12_MAX_CAND) ? 2 : 1;
                break;
            }
            acc += c;
        }
    }
}

// Multi-block 0-ULP QSA fast12 Stage B: 60-CU barrier-free parallel Pass-2 collection!
__global__ void __launch_bounds__(512) k_v8_qsa_collect(const q4c_args * Ap, q4_v8_ws * ws, int il) {
    const q4c_layer & L = Ap[0].L[il];
    if (!L.index.raw) return;
    const int t = blockIdx.y;
    if (ws->qsa_mode[t] != 1) return;
    const int pos = ws->meta.pos0 + t;
    const int complete = (pos + 1) / CRATIO;
    const uint32_t cutoff_hi = ws->qsa_cutoff_hi[t];
    const int above = ws->qsa_above[t];
    const int in_bin = ws->qsa_in_bin[t];
    const bool take_all_bin = (above + in_bin == QSA_KEEP);
    const float * scores = Ap[t].index_scores;
    const int stride = gridDim.x * 512;
    for (int p = blockIdx.x * 512 + threadIdx.x; p < complete; p += stride) {
        const uint32_t u = __float_as_uint(scores[p]);
        const uint32_t bin = u >> 19;
        if (take_all_bin ? (bin >= cutoff_hi) : (bin > cutoff_hi)) {
            const unsigned int idx = atomicAdd(&ws->qsa_a_cnt[t], 1u);
            ws->qsa_above_p[t][idx] = p;
        } else if (!take_all_bin && bin == cutoff_hi) {
            const unsigned int idx = atomicAdd(&ws->qsa_c_cnt[t], 1u);
            ws->qsa_cand_u[t][idx] = u;
            ws->qsa_cand_p[t][idx] = p;
        }
    }
}

// Multi-block 0-ULP QSA fast12 Stage C: LDS 3-pass radix + exact tie-break + 512-elem bitonic sort!
__global__ void __launch_bounds__(512) k_v8_qsa_finish(const q4c_args * Ap, q4_v8_ws * ws, int il) {
    __shared__ union {
        qsa_sort<CY_T>::storage_type index_sort;
        qsa_radix_storage<CY_T> index_radix;
        qsa_fast12_storage fast12;
    } sm;
    const q4c_layer & L = Ap[0].L[il];
    if (!L.index.raw) return;
    const int t = blockIdx.x;
    const int pos = ws->meta.pos0 + t;
    if (pos < QSA_FIRST) return;
    const int complete = (pos + 1) / CRATIO;
    const int mode = ws->qsa_mode[t];
    if (mode == 0) {
        if (complete <= QSA_SHORT_POOLS) {
            qsa_select<CY_T>(Ap[t].index_scores, Ap[t].index_keep, complete, sm.index_sort);
            if (Ap[0].index_gather) {
                __syncthreads();
                qsa_compact<CY_T>(Ap[t].index_keep, complete, Ap[t].index_list);
            }
        } else {
            qsa_select_large<CY_T, true>(Ap[t].index_scores, Ap[t].index_keep, complete, sm.index_radix, nullptr);
        }
        return;
    }
    if (mode == 2) {
        qsa_select_large<512, true>(Ap[t].index_scores, Ap[t].index_keep, complete, sm.fast12.u.fallback, Ap[t].index_list);
        return;
    }

    // mode == 1: fast12 finish from ws->qsa_above_p / ws->qsa_cand_u / ws->qsa_cand_p
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint32_t cutoff_hi = ws->qsa_cutoff_hi[t];
    const int above = ws->qsa_above[t];
    const int in_bin = ws->qsa_in_bin[t];
    const bool take_all_bin = (above + in_bin == QSA_KEEP);
    int * list = Ap[t].index_list;

    if (take_all_bin) {
        sm.fast12.above_p[tid] = ws->qsa_above_p[t][tid];
        __syncthreads();
    } else {
        if (tid < above) sm.fast12.above_p[tid] = ws->qsa_above_p[t][tid];
        for (int i = tid; i < in_bin; i += 512) {
            sm.fast12.u.c.cand_u[i] = ws->qsa_cand_u[t][i];
            sm.fast12.u.c.cand_p[i] = ws->qsa_cand_p[t][i];
        }
        if (tid == 0) {
            sm.fast12.cutoff_u = cutoff_hi << 19;
            sm.fast12.rank = QSA_KEEP - above;
            sm.fast12.all_ties = 0;
        }
        __syncthreads();

        // LDS 3-pass descending radix on cand_u (bits [18:11], [10:3], [2:0]).
        constexpr int shifts[3] = {11, 3, 0};
        constexpr int pshifts[3] = {19, 11, 3};
        constexpr int nbins_a[3] = {256, 256, 8};
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shifts[pass], psh = pshifts[pass], nb = nbins_a[pass];
            if (tid < nb) sm.fast12.h256[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = sm.fast12.cutoff_u >> psh;
            const int rk = sm.fast12.rank;
            for (int i = tid; i < in_bin; i += 512) {
                const uint32_t u = sm.fast12.u.c.cand_u[i];
                if ((u >> psh) == prefix) atomicAdd(&sm.fast12.h256[(u >> sh) & (nb - 1)], 1u);
            }
            __syncthreads();
            if (tid < 256) {
                const int b = nb - 1 - tid;
                const int c = (tid < nb) ? (int) sm.fast12.h256[b] : 0;
                int cx = c;
                #pragma unroll
                for (int o = 1; o < 64; o <<= 1) {
                    const int y = __shfl_up(cx, o, 64);
                    if (lane >= o) cx += y;
                }
                if (lane == 63) sm.fast12.wtot[wave] = (uint32_t) cx;
                __syncthreads();
                int wo = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) if (w < wave) wo += (int) sm.fast12.wtot[w];
                const int ci = wo + cx, ce = ci - c;
                if (tid < nb && ce < rk && ci >= rk) {
                    sm.fast12.cutoff_u |= ((uint32_t) b) << sh;
                    sm.fast12.rank = rk - ce;
                    if (pass == 2) sm.fast12.all_ties = (rk - ce == c) ? 1 : 0;
                }
            } else {
                __syncthreads();
            }
            __syncthreads();
        }

        const uint32_t cutoff_u = sm.fast12.cutoff_u;
        const int rk = sm.fast12.rank;
        const bool all_ties = sm.fast12.all_ties != 0;

        // Exact tie-breaking on unordered cand_p: find the rk-th smallest pool index p among u == cutoff_u
        // via 3-pass ascending 8-bit radix on 24-bit p (supports up to 16M pools = 64M context).
        uint32_t p_cut = 0xffffffffu;
        if (!all_ties) {
            if (tid == 0) { sm.fast12.cutoff_hi = 0u; sm.fast12.in_bin = rk; }
            __syncthreads();
            constexpr int psh_a[3] = {16, 8, 0};
            constexpr int pre_a[3] = {24, 16, 8};
            #pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = psh_a[pass], psh = pre_a[pass];
                if (tid < 256) sm.fast12.h256[tid] = 0u;
                __syncthreads();
                const uint32_t p_pre = sm.fast12.cutoff_hi >> psh;
                const int prk = sm.fast12.in_bin;
                for (int i = tid; i < in_bin; i += 512) {
                    if (sm.fast12.u.c.cand_u[i] == cutoff_u) {
                        const uint32_t pv = (uint32_t) sm.fast12.u.c.cand_p[i];
                        if (pass == 0 || (pv >> psh) == p_pre) atomicAdd(&sm.fast12.h256[(pv >> sh) & 255u], 1u);
                    }
                }
                __syncthreads();
                if (tid < 256) {
                    const int c = (int) sm.fast12.h256[tid];
                    int cx = c;
                    #pragma unroll
                    for (int o = 1; o < 64; o <<= 1) {
                        const int y = __shfl_up(cx, o, 64);
                        if (lane >= o) cx += y;
                    }
                    if (lane == 63) sm.fast12.wtot[wave] = (uint32_t) cx;
                    __syncthreads();
                    int wo = 0;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) if (w < wave) wo += (int) sm.fast12.wtot[w];
                    const int ci = wo + cx, ce = ci - c;
                    if (ce < prk && ci >= prk) {
                        sm.fast12.cutoff_hi |= ((uint32_t) tid) << sh;
                        sm.fast12.in_bin = prk - ce;
                    }
                } else {
                    __syncthreads();
                }
                __syncthreads();
            }
            p_cut = sm.fast12.cutoff_hi;
        }

        // Append winning (QSA_KEEP - above) candidates into sm.fast12.above_p[above..511].
        const int c_tiles = (in_bin + 511) >> 9;
        int out_base = above;
        for (int ct = 0; ct < c_tiles; ++ct) {
            const int i = ct * 512 + tid;
            bool keep_c = false;
            if (i < in_bin) {
                const uint32_t u = sm.fast12.u.c.cand_u[i];
                const uint32_t pv = (uint32_t) sm.fast12.u.c.cand_p[i];
                keep_c = (u > cutoff_u) || (u == cutoff_u && (all_ties || pv <= p_cut));
            }
            const unsigned long long km = __ballot(keep_c);
            if (lane == 0) sm.fast12.wtot[wave] = (uint32_t) __popcll(km);
            __syncthreads();
            int kw_off = 0, k_tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int kc = (int) sm.fast12.wtot[w];
                if (w < wave) kw_off += kc;
                k_tot += kc;
            }
            if (keep_c) sm.fast12.above_p[out_base + kw_off + __popcll(km & ((1ull << lane) - 1ull))] = sm.fast12.u.c.cand_p[i];
            out_base += k_tot;
            __syncthreads();
        }
    }

    // 512-element ascending bitonic sort in LDS (all 512 pool indices distinct -> exact ascending list).
    for (int k = 2; k <= QSA_KEEP; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const int a = sm.fast12.above_p[tid], b = sm.fast12.above_p[ixj];
                const bool asc = (tid & k) == 0;
                if ((a > b) == asc) { sm.fast12.above_p[tid] = b; sm.fast12.above_p[ixj] = a; }
            }
            __syncthreads();
        }
    }
    list[1 + tid] = sm.fast12.above_p[tid];
    if (tid == 0) list[0] = QSA_KEEP;
}

// Multi-row parallel split-K flash-decoding for dense rounds (supports VT in {4, 6, 8})
template <int VT>
__global__ void __launch_bounds__(512) k_v8_flash_dense(const q4c_args * Ap, const q4_v8_ws * ws, int il, int ns) {
    __shared__ __half s_buf[Q4_FL_TP * HD];
    __shared__ __half s_pw[4 * QR_HQL * Q4_FL_TP];
    const q4c_layer & L = Ap[0].L[il];
    const int half = blockIdx.y;
    const uint8_t * keep[4] = {nullptr, nullptr, nullptr, nullptr};
    if constexpr (VT == 3) {
        const uint8_t * keep3[3] = {nullptr, nullptr, nullptr};
        cy_fl_flash_t<3>(L.kc, L.vc, Ap, ws->meta.pos0,
                         s_buf, s_pw, threadIdx.x, ns, keep3, nullptr,
                         L.kc_q, L.kc_s, L.vc_q, L.vc_s);
    } else if constexpr (VT == 6) {
        if (half == 0) {
            cy_fl_flash_t<4>(L.kc, L.vc, Ap, ws->meta.pos0,
                             s_buf, s_pw, threadIdx.x, ns, keep, nullptr,
                             L.kc_q, L.kc_s, L.vc_q, L.vc_s);
        } else {
            const uint8_t * keep2[2] = {nullptr, nullptr};
            cy_fl_flash_t<2>(L.kc, L.vc, Ap + 4, ws->meta.pos0 + 4,
                             s_buf, s_pw, threadIdx.x, ns, keep2, nullptr,
                             L.kc_q, L.kc_s, L.vc_q, L.vc_s);
        }
    } else {
        cy_fl_flash_t<4>(L.kc, L.vc, Ap + half * 4, ws->meta.pos0 + half * 4,
                         s_buf, s_pw, threadIdx.x, ns, keep, nullptr,
                         L.kc_q, L.kc_s, L.vc_q, L.vc_s);
    }
}

// Per-row parallel split-K flash-decoding for sparse rounds (all 8 rows x ns splits in one launch, bit-exact!)
__global__ void __launch_bounds__(512) k_v8_flash_sparse(const q4c_args * Ap, const q4_v8_ws * ws, int il, int ns) {
    __shared__ __half s_buf[Q4_FL_TP * HD];
    __shared__ __half s_pw[QR_HQL * Q4_FL_TP];
    const q4c_layer & L = Ap[0].L[il];
    const int t = blockIdx.y;
    const int pos = ws->meta.pos0 + t;
    const bool use_sp = L.index.raw && pos >= QSA_FIRST;
    const uint8_t * keep_t = use_sp ? Ap[t].index_keep : nullptr;
    const int * list_t = (use_sp && Ap[0].index_gather) ? Ap[t].index_list : nullptr;
    cy_fl_flash(L.kc, L.vc, Ap[t].q16, Ap[t].fl_pm, Ap[t].fl_pl, Ap[t].fl_pacc, pos,
                s_buf, s_pw, threadIdx.x, ns, keep_t, list_t, Ap[0].ptab,
                L.kc_q, L.kc_s, L.vc_q, L.vc_s);
}

// All VT*QR_HQL (t, h) blocks in parallel -> ZERO tail!
// Fuses Q8_0 quantization of ao directly into ws->aq/ws->as (eliminates k_v8_quant_d<2> & ao HBM round-trip, 0-ULP!).
template <int VT, bool SPARSE>
__global__ void __launch_bounds__(256) k_v8_flash_reduce(const q4c_args * Ap, q4_v8_ws * ws, int il, int ns) {
    __shared__ float s_ws[65];
    const int tid = threadIdx.x;
    const int u = blockIdx.x;
    const int t = u / QR_HQL, h = u % QR_HQL;
    int npv;
    if constexpr (SPARSE) {
        const int pos = ws->meta.pos0 + t;
        const bool row_g = Ap[0].L[il].index.raw && Ap[0].index_gather && pos >= QSA_FIRST;
        npv = row_g ? Ap[t].index_list[0] * CRATIO + (pos + 1) % CRATIO : (pos + 1);
    } else {
        npv = ws->meta.pos0 + VT;
    }
    const int ntile = (npv + Q4_FL_TP - 1) / Q4_FL_TP;
    const int ns_act = ntile < ns ? ntile : ns;
    const size_t base = (size_t) h * ns;
    if (tid < 64) {
        const float mi = tid < ns_act ? Ap[t].fl_pm[base + tid] : Q4_FBIG;
        const float M = cy_fl_wmax(mi);
        const float wgt = tid < ns_act && mi > Q4_FBIG ? __builtin_amdgcn_exp2f(mi - M) : 0.f;
        s_ws[tid] = wgt;
        const float Lsum = qz_wsum_dpp(tid < ns_act ? wgt * Ap[t].fl_pl[base + tid] : 0.f);
        if (tid == 0) s_ws[64] = Lsum > 0.f ? 1.f / Lsum : 0.f;
    }
    __syncthreads();
    if (tid < HD) {
        float os = 0.f;
        for (int s = 0; s < ns_act; s++)
            if (s_ws[s] > 0.f) os += s_ws[s] * Ap[t].fl_pacc[(base + s) * HD + tid];
        os *= s_ws[64];
        const float g = Ap[t].qg[(size_t) h * 2 * HD + HD + tid];
        const float val = os * qr_sigm(g);
        float am = fabsf(val);
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        const float d = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ws->aq[t * D + h * HD + tid] = qz_q8_code(val, id);
        if ((tid & 31) == 0) ws->as[t * (D / 32) + h * (HD / 32) + (tid >> 5)] = qz_q8_scale(d);
    }
}

// ---- 7. MoE layer kernels ----
// nr: the round's rows (at most VT); the rows past it are neither read nor written
template <int VT, class WS = q4_v8_ws>
__global__ void __launch_bounds__(256) k_v8_moe_gsus_router(const q4c_args * Ap, const WS * ws, int il, int nr) {
    constexpr int FL = FFE / 2, FSL = FFS / 2;
    const q4c_layer & L = Ap[0].L[il];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int task = blockIdx.x * 4 + wave;
    if (task < FSL / 2) {
        const char * gs_v = qz_sptr((const char *) L.gs.v);
        const __half * gs_s = qz_sptr(L.gs.s);
        const char * us_v = qz_sptr((const char *) L.us.v);
        const __half * us_s = qz_sptr(L.us.s);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = task + pass * (FSL / 2);
            float g_v[VT], u_v[VT];
            cy_dot_2k_pair_t_raw<VT>(gs_v, gs_s, us_v, us_s, r, ws->aq, ws->as, lane, g_v, u_v);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < VT; ++t) {
                    if (t >= nr) break;
                    Ap[t].g[NE_USED * FL + r] = g_v[t];
                    Ap[t].u[NE_USED * FL + r] = u_v[t];
                }
            }
        }
    } else if (task < (FSL / 2) + NE) {
        const int rr = task - (FSL / 2);
        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) rr);
        const __amdgpu_buffer_rsrc_t rbuf = __builtin_amdgcn_make_buffer_rsrc(
                (void *) (qz_sptr((const char *) L.router) + rb * (D * 4)), (short) 0, D * 4, 0x00027000);
        float acc[VT];
        #pragma unroll
        for (int t = 0; t < VT; ++t) acc[t] = 0.f;
        #pragma unroll 1
        for (int k = 0; k < D / 4; k += 128) {
            float4 w0 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, (unsigned int) ((k + lane) * 16), 0, 3));
            const float4 w1 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, (unsigned int) ((k + 64 + lane) * 16), 0, 3));
            asm volatile ("" : "+v"(w0.x) : "v"(w1.w));
            #pragma unroll
            for (int t = 0; t < VT; ++t) {
                const float4 * xm = (const float4 *) Ap[t < nr ? t : 0].mixed;
                const float4 x0 = xm[k + lane], x1 = xm[k + 64 + lane];
                acc[t] = __builtin_fmaf(w0.x, x0.x, acc[t]); acc[t] = __builtin_fmaf(w0.y, x0.y, acc[t]);
                acc[t] = __builtin_fmaf(w0.z, x0.z, acc[t]); acc[t] = __builtin_fmaf(w0.w, x0.w, acc[t]);
                acc[t] = __builtin_fmaf(w1.x, x1.x, acc[t]); acc[t] = __builtin_fmaf(w1.y, x1.y, acc[t]);
                acc[t] = __builtin_fmaf(w1.z, x1.z, acc[t]); acc[t] = __builtin_fmaf(w1.w, x1.w, acc[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < VT; ++t) {
            acc[t] = qz_wsum_dpp(acc[t]);
            if (lane == 0 && t < nr) Ap[t].logits_r[rr] = acc[t];
        }
    } else if (task == (FSL / 2) + NE) {
        const float * sgw = L.sgw;
        float tot[VT];
        #pragma unroll
        for (int t = 0; t < VT; ++t) tot[t] = 0.f;
        #pragma unroll 1
        for (int wv = 0; wv < CY_W; ++wv) {
            const int base = wv * 64 + lane;
            const float w0 = sgw[base], w1 = sgw[base + 512], w2 = sgw[base + 1024], w3 = sgw[base + 1536];
            #pragma unroll
            for (int t = 0; t < VT; ++t) {
                const float * mx = Ap[t < nr ? t : 0].mixed;
                float s = 0.f;
                s += w0 * mx[base];
                s += w1 * mx[base + 512];
                s += w2 * mx[base + 1024];
                s += w3 * mx[base + 1536];
                s = qz_wsum_dpp(s);
                tot[t] += s;
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < VT; ++t) if (t < nr) Ap[t].sg[0] = qr_sigm(tot[t]);
        }
    }
}

template <int VT, class WS = q4_v8_ws>
__global__ void __launch_bounds__((VT > 16 ? 16 : VT) * 64) k_v8_moe_topk_dedup(const q4c_args * Ap, WS * ws, int nr) {
    constexpr int NWV = VT > 16 ? 16 : VT;   // waves; a wave's rows: wave, wave + 16
    __shared__ int s_ids[VT][NE_USED];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    for (int t = wave; t < VT; t += NWV) {
        const bool row_on = t < nr;
        float l[4], mx = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; j++) { l[j] = Ap[row_on ? t : 0].logits_r[lane + 64 * j]; mx = fmaxf(mx, l[j]); }
        mx = qr_wmax(mx);
        float s = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) { l[j] = expf(l[j] - mx); s += l[j]; }
        s = qz_wsum_dpp(s);
        #pragma unroll
        for (int j = 0; j < 4; j++) l[j] /= s;
        float sum = 0.f, pk = 0.f;
        int idk = 0;
        for (int k = 0; k < NE_USED; k++) {
            float bv = -1.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) bv = fmaxf(bv, l[j]);
            bv = cy_fl_wmax(bv);
            int bi = 1 << 30;
            if (bv > -1.f) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long mask = __ballot(l[j] == bv);
                    if (mask) { bi = j * 64 + __ffsll(mask) - 1; break; }
                }
            }
            sum += bv;
            if (lane == k) { idk = bi; pk = bv; }
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (bi == lane + j * 64) l[j] = -1.f;
        }
        if (lane < NE_USED) {
            s_ids[t][lane] = row_on ? idk : -1;
            ws->ids[t * NE_USED + lane] = idk;
            ws->wts[t * NE_USED + lane] = pk / sum * Ap[0].escale;
        }
    }
    __syncthreads();
    if constexpr (VT > 8) {
        // O(1) per-pair dedup via NE=256 shared table; preserves first-seen order
        __shared__ int s_first[NE];
        __shared__ int s_u[NE];
        constexpr int NWP = (VT * NE_USED + 63) / 64;   // waves over the row-expert pairs
        __shared__ int s_wcnt[NWP];
        const int np = nr * NE_USED;
        if (tid < NE) s_first[tid] = np;
        __syncthreads();
        const int p = tid;
        const bool active = p < np;
        const int eid = active ? s_ids[p / NE_USED][p % NE_USED] : -1;
        if (active) atomicMin(&s_first[eid], p);
        __syncthreads();
        const bool keep = active && (s_first[eid] == p);
        const unsigned long long kb = __ballot(keep);
        if (p < VT * NE_USED && lane == 0) s_wcnt[wave] = __popcll(kb);
        __syncthreads();
        int nu = 0;
        #pragma unroll
        for (int w = 0; w < NWP; ++w) nu += s_wcnt[w];
        if (keep) {
            int u = __popcll(kb & ((1ull << lane) - 1));
            #pragma unroll
            for (int w = 0; w < NWP - 1; ++w) u += w < wave ? s_wcnt[w] : 0;
            ws->ueid[u] = eid;
            s_u[eid] = u;
        }
        if (tid == 0) ws->nu = nu;
        for (int i = tid; i < nu * VT; i += NWV * 64) ws->uslot[i] = -1;
        for (int i = tid; i < nu; i += NWV * 64) ws->umask[i] = 0;
        __syncthreads();
        if (active) {
            const int r = p / NE_USED, k = p % NE_USED;
            const int u = s_u[eid];
            ws->uslot[u * VT + r] = k;
            atomicOr(&ws->umask[u], 1u << r);
        }
        return;
    } else if (wave == 0) {
        const bool active = lane < nr * NE_USED;
        const int rt = active ? (lane / NE_USED) : 0;
        const int slot = active ? (lane % NE_USED) : 0;
        const int eid = active ? s_ids[rt][slot] : -1;
        int first = lane;
        int slots[VT];
        #pragma unroll
        for (int r = 0; r < VT; ++r) {
            int match = -1;
            if (active) {
                #pragma unroll
                for (int k = 0; k < NE_USED; ++k)
                    if (s_ids[r][k] == eid) match = k;
                if (match >= 0) first = min(first, r * NE_USED + match);
            }
            slots[r] = match;
        }
        const bool keep = active && (first == lane);
        const unsigned long long kept = __ballot(keep);
        if (keep) {
            const int u = __popcll(kept & ((1ull << lane) - 1));
            ws->ueid[u] = eid;
            unsigned int mask = 0;
            #pragma unroll
            for (int r = 0; r < VT; ++r) {
                ws->uslot[u * VT + r] = slots[r];
                if (slots[r] >= 0) mask |= (1u << r);
            }
            ws->umask[u] = mask;
        }
        if (lane == 0) ws->nu = __popcll(kept);
    }
}

// High-occupancy deduplicated MoE gate+up (120 blocks x 512 threads = 16 waves/CU, <=64 VGPRs, 0 spills!)
template <int VT, class WS = q4_v8_ws>
__global__ void __launch_bounds__(512, VT > 8 ? 1 : 2) k_v8_moe_geue(const q4c_args * Ap, const WS * ws, int il) {
    constexpr int FL = FFE / 2;
    __shared__ uint4 s_aq[VT * (D / 16)];
    __shared__ float s_as[VT * (D / 32)];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint4 * av4 = reinterpret_cast<const uint4 *>(ws->aq);
    for (int i = tid; i < VT * (D / 16); i += 512) s_aq[i] = av4[i];
    for (int i = tid; i < VT * (D / 32); i += 512) s_as[i] = ws->as[i];
    __syncthreads();

    const q4c_layer & L = Ap[0].L[il];
    const int nu = ws->nu;
    const int gw = blockIdx.x * 8 + wave, nw = gridDim.x * 8;
    const char * ge_v = qz_sptr((const char *) L.ge.v);
    const __half * ge_s = qz_sptr(L.ge.s);
    const char * ue_v = qz_sptr((const char *) L.ue.v);
    const __half * ue_s = qz_sptr(L.ue.s);
    const int k32 = lane >> 1;
    const int sh_shift = (k32 & 1) << 4;
    const unsigned int voff0 = (unsigned int) (lane * 16);
    const unsigned int soff0 = (unsigned int) ((k32 & ~1) * 2);

    #pragma unroll 1
    for (int rr = gw; rr < nu * FL; rr += nw) {
        const int k = rr / FL, c = rr % FL;
        const int64_t prow = (int64_t) __builtin_amdgcn_readfirstlane(ws->ueid[k]) * FL + c;
        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                           ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (ge_v + (rb << 11)), (short) 0, 2048, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (ge_s + (rb << 6)),  (short) 0, 128,  0x00027000);
        const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (ue_v + (rb << 11)), (short) 0, 2048, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs2 = __builtin_amdgcn_make_buffer_rsrc((void *) (ue_s + (rb << 6)),  (short) 0, 128,  0x00027000);

        const qz_v4u w10 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff0, 0, 2));
        const qz_v4u w20 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff0, 0, 2));
        const unsigned int sh10 = __builtin_amdgcn_raw_buffer_load_b32(rs1, soff0, 0, 0);
        const unsigned int sh20 = __builtin_amdgcn_raw_buffer_load_b32(rs2, soff0, 0, 0);

        const qz_v4u w11 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff0 + 1024u, 0, 2));
        const qz_v4u w21 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff0 + 1024u, 0, 2));
        const unsigned int sh11 = __builtin_amdgcn_raw_buffer_load_b32(rs1, soff0 + 64u, 0, 0);
        const unsigned int sh21 = __builtin_amdgcn_raw_buffer_load_b32(rs2, soff0 + 64u, 0, 0);

        const float sw10 = __half2float(__ushort_as_half((unsigned short) (sh10 >> sh_shift)));
        const float sw11 = __half2float(__ushort_as_half((unsigned short) (sh11 >> sh_shift)));
        const float sw20 = __half2float(__ushort_as_half((unsigned short) (sh20 >> sh_shift)));
        const float sw21 = __half2float(__ushort_as_half((unsigned short) (sh21 >> sh_shift)));

        unsigned int m = __builtin_amdgcn_readfirstlane(ws->umask[k]);
        while (m) {
            const int t = __ffs(m) - 1;
            m &= m - 1;
            const uint4 a0 = s_aq[t * (D / 16) + lane];
            const uint4 a1 = s_aq[t * (D / 16) + 64 + lane];
            const float sa0 = s_as[t * (D / 32) + k32];
            const float sa1 = s_as[t * (D / 32) + 32 + k32];
            int d10, d20, d11, d21;
            asm volatile(
                "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
                "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
                "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
                "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
                "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
                "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
                "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
                "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
                "s_nop 1\n\t"
                "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                : "=&v"(d10), "=&v"(d20)
                : "v"(w10.x), "v"(w10.y), "v"(w10.z), "v"(w10.w),
                  "v"(a0.x),  "v"(a0.y),  "v"(a0.z),  "v"(a0.w),
                  "v"(w20.x), "v"(w20.y), "v"(w20.z), "v"(w20.w));
            asm volatile(
                "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
                "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
                "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
                "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
                "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
                "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
                "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
                "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
                "s_nop 1\n\t"
                "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                : "=&v"(d11), "=&v"(d21)
                : "v"(w11.x), "v"(w11.y), "v"(w11.z), "v"(w11.w),
                  "v"(a1.x),  "v"(a1.y),  "v"(a1.z),  "v"(a1.w),
                  "v"(w21.x), "v"(w21.y), "v"(w21.z), "v"(w21.w));
            float acc[2] = {
                ((float) d10 * sw10) * sa0 + ((float) d11 * sw11) * sa1,
                ((float) d20 * sw20) * sa0 + ((float) d21 * sw21) * sa1
            };
            cy_wsum_even32_batch<2>(acc);
            if (lane == 0) {
                const int sl = ws->uslot[k * VT + t];
                Ap[t].g[sl * FL + c] = acc[0];
                Ap[t].u[sl * FL + c] = acc[1];
            }
        }
    }
}

template <class WS = q4_v8_ws>
__global__ void __launch_bounds__(512) k_v8_moe_quant(const q4c_args * Ap, WS * ws) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    auto q4_act = [&](int idx4) {
        const float4 gv = ((const float4 *) Ap[t].g)[idx4];
        const float4 uv = ((const float4 *) Ap[t].u)[idx4];
        const float x0 = qr_silu(gv.x) * uv.x, x1 = qr_silu(gv.y) * uv.y;
        const float x2 = qr_silu(gv.z) * uv.z, x3 = qr_silu(gv.w) * uv.w;
        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float d = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ((unsigned int *) (ws->aq + t * CY_ACT))[idx4] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                       | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                       | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                       | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
        if ((idx4 & 7) == 0) ws->as[t * (CY_ACT / 32) + (idx4 >> 3)] = qz_q8_scale(d);
    };
    q4_act(tid);
    if (tid < (CY_ACT / 4 - 512)) q4_act(512 + tid);
}

// Zero-tail single-wave MoE down: 128 blocks x 256 threads, <=19.25 KB LDS (9.5 KB for VT=4) -> >=3 blocks/CU (ZERO tail!),
// register-cached r_down[VT] (replaces s_down!), 2-ahead pipelined 16-lane contiguous HBM streaming!
template <int VT, class WS = q4_v8_ws>
__global__ void __launch_bounds__(256, VT > 8 ? 1 : 3) k_v8_moe_down(const q4c_args * Ap, const WS * ws, int il, int nr) {
    constexpr int FL = FFE / 2;
    constexpr int ACT_E16 = NE_USED * (FL / 16); // 128 uint4s/row (routed experts only; shared read once at end)
    constexpr int ACT_E32 = NE_USED * (FL / 32); // 64 floats/row
    __shared__ uint4 s_aq[VT * ACT_E16];         // 16,384 B (VT=8) / 8,192 B (VT=4)
    __shared__ float s_as[VT * ACT_E32];         //  2,048 B (VT=8) / 1,024 B (VT=4)
    __shared__ float s_wts[VT * NE_USED];        //    256 B (VT=8) /   128 B (VT=4)
    __shared__ int s_ueid[VT * NE_USED];         //    256 B (VT=8) /   128 B (VT=4)
    __shared__ unsigned int s_umask[VT * NE_USED]; //  256 B (VT=8) /   128 B (VT=4)
    __shared__ unsigned char s_uslot[VT * NE_USED * VT]; // 512 B (VT=8) / 128 B (VT=4)

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int nu = ws->nu;
    const uint4 * aq4 = reinterpret_cast<const uint4 *>(ws->aq);
    for (int i = tid; i < VT * ACT_E16; i += 256) {
        const int t = i / ACT_E16, j = i % ACT_E16;
        s_aq[i] = aq4[t * (CY_ACT / 16) + j];
    }
    for (int i = tid; i < VT * ACT_E32; i += 256) {
        const int t = i / ACT_E32, j = i % ACT_E32;
        s_as[i] = ws->as[t * (CY_ACT / 32) + j];
    }
    if (tid < VT * NE_USED) {
        s_wts[tid] = ws->wts[tid];
        if (tid < nu) {
            s_ueid[tid] = ws->ueid[tid];
            s_umask[tid] = ws->umask[tid];
        }
    }
    for (int i = tid; i < nu * VT; i += 256) s_uslot[i] = (unsigned char) ws->uslot[i];
    __syncthreads();

    const int sub = lane >> 4, li = lane & 15, k32 = li >> 1;
    const int d0 = (blockIdx.x * 4 + wave) * 4;
    const int d = d0 + sub;
    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);

    const q4c_layer & L = Ap[0].L[il];
    float sg_v[VT];
    #pragma unroll
    for (int t = 0; t < VT; ++t) sg_v[t] = t < nr ? Ap[t].sg[0] : 0.f;
    const char * dev_base = qz_sptr((const char *) L.de.v);
    const __half * des_base = qz_sptr(L.de.s);
    const int64_t deldv = L.de.ldv;
    const char * dsv_base = qz_sptr((const char *) L.ds.v);
    const __half * dss_base = qz_sptr(L.ds.s);
    const int64_t dsldv = L.ds.ldv;
    const int sh_shift = (k32 & 1) << 4;
    const unsigned int voff = (unsigned int) (sub * (int) deldv + li * 16);
    const unsigned int soff = (unsigned int) ((sub * 8 + (k32 & ~1)) * 2);
    const unsigned int vlim = (unsigned int) (4 * deldv);

    auto ld_exp = [&](int k, qz_v4u & w, unsigned int & sh) {
        const int64_t p = (int64_t) __builtin_amdgcn_readfirstlane(s_ueid[k]) * D + db;
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + p * deldv), (short) 0, vlim, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p * 8), (short) 0, 64, 0x00027000);
        w  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 2));
        sh = __builtin_amdgcn_raw_buffer_load_b32(rs, soff, 0, 0);
    };

    // Lane li == sl (0..7) stores the weighted down output for slot sl -> ZERO s_down LDS!
    float r_down[VT];
    #pragma unroll
    for (int t = 0; t < VT; ++t) r_down[t] = 0.f;

    if (nu > 0) {
        qz_v4u w0, w1, w2;
        unsigned int s0, s1, s2;
        ld_exp(0, w0, s0);
        if (nu > 1) ld_exp(1, w1, s1);
        #pragma unroll 1
        for (int k = 0; k < nu; ++k) {
            if (k + 2 < nu) ld_exp(k + 2, w2, s2);
            const float sw = __half2float(__ushort_as_half((unsigned short) (s0 >> sh_shift)));
            unsigned int m = __builtin_amdgcn_readfirstlane(s_umask[k]);
            while (m) {
                const int t = __ffs(m) - 1;
                m &= m - 1;
                const int sl = __builtin_amdgcn_readfirstlane((int) s_uslot[k * VT + t]);
                const uint4 av = s_aq[t * ACT_E16 + sl * (FL / 16) + li];
                const float sa = s_as[t * ACT_E32 + sl * (FL / 32) + k32];
                float dot = v8_dot256_16lane(w0, sw, av, sa, li);
                dot += qz_dpp<0xB1>(dot); // broadcast exact dot from even lanes to odd lanes (odd lanes were 0)
                if (li == sl) r_down[t] = s_wts[t * NE_USED + sl] * dot;
            }
            w0 = w1; s0 = s1;
            if (k + 2 < nu) { w1 = w2; s1 = s2; }
        }
    }
    {
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dsv_base + db * dsldv), (short) 0, (unsigned int) (4 * dsldv), 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (dss_base + db * 8), (short) 0, 64, 0x00027000);
        const qz_v4u w = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 2));
        const unsigned int sh = __builtin_amdgcn_raw_buffer_load_b32(rs, soff, 0, 0);
        const float sw = __half2float(__ushort_as_half((unsigned short) (sh >> sh_shift)));
        const int base_lane = sub * 16;
        #pragma unroll 1
        for (int t = 0; t < nr; ++t) {
            const uint4 av = *(const uint4 *) (ws->aq + t * CY_ACT + NE_USED * FL + li * 16);
            const float sa = ws->as[t * (CY_ACT / 32) + NE_USED * (FL / 32) + k32];
            const float sh_v = sg_v[t] * v8_dot256_16lane(w, sw, av, sa, li);
            float acc = 0.f;
            #pragma unroll
            for (int sl = 0; sl < NE_USED; ++sl)
                acc += __shfl(r_down[t], base_lane + sl, 64);
            acc += sh_v;
            if (li == 0 && d < D) Ap[t].part[d] = acc;
        }
    }
}

// Wide (>8 rows) router + shared-expert gate/up: homogeneous 512-thread blocks (32 gs/us +
// 64 router + 1 sgw = 97 blocks <= 120 cap at 2 blocks/CU = 16 waves/CU, zero 2nd-wave tail)
// with 18 KB shared union staging 8 rows of activations in LDS (16x reuse in gs/us, 8x in router).
// Adjacent blocks handle the two 8-row halves of the same weights for L2 reuse; <=64 VGPRs, 0 spills.
template <int VT, class WS>
__global__ void __launch_bounds__(512, 2) k_v8_moe_gsus_router_wide(const q4c_args * Ap, const WS * ws, int il, int nr) {
    constexpr int H = VT < 8 ? VT : 8;
    constexpr int NG = (VT + H - 1) / H;   // row groups of H (grid 48 NG + 1)
    constexpr int FL = FFE / 2, FSL = FFS / 2;
    __shared__ union {
        struct {
            uint4 aq[H * (D / 16)];   // 16,384 B (H=8) / 8,192 B (H=4)
            float as[H * (D / 32)];   //  2,048 B (H=8) / 1,024 B (H=4)
        } gu;
        float4 x[H][128];             // 16,384 B (H=8) / 8,192 B (H=4)
    } sm;

    const q4c_layer & L = Ap[0].L[il];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int b = blockIdx.x;

    if (b < 16 * NG) {
        const int t0 = __builtin_amdgcn_readfirstlane((b % NG) * H);
        if (t0 >= nr) return;
        const int nrem = (nr - t0) < H ? (nr - t0) : H;
        const uint4 * aq4 = reinterpret_cast<const uint4 *>(ws->aq + t0 * D);
        const float * as_h = ws->as + t0 * (D / 32);
        #pragma unroll
        for (int i = tid; i < H * (D / 16); i += 512)
            sm.gu.aq[i] = aq4[i];
        if (tid < H * (D / 32)) sm.gu.as[tid] = as_h[tid];
        __syncthreads();

        const int task = __builtin_amdgcn_readfirstlane((b / NG) * 8 + wave);
        const char * gs_v = qz_sptr((const char *) L.gs.v);
        const __half * gs_s = qz_sptr(L.gs.s);
        const char * us_v = qz_sptr((const char *) L.us.v);
        const __half * us_s = qz_sptr(L.us.s);
        const int k32 = lane >> 1;
        const int sh_shift = (k32 & 1) << 4;
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int r = task + pass * (FSL / 2);
            const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) r);
            const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (gs_v + (rb << 11)), (short) 0, 2048, 0x00027000);
            const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (gs_s + (rb << 6)),  (short) 0, 128,  0x00027000);
            const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_v + (rb << 11)), (short) 0, 2048, 0x00027000);
            const __amdgpu_buffer_rsrc_t rs2 = __builtin_amdgcn_make_buffer_rsrc((void *) (us_s + (rb << 6)),  (short) 0, 128,  0x00027000);
            qz_v4u w1[2], w2[2];
            unsigned int sh1[2], sh2[2];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const unsigned int voff = (unsigned int) (c * 1024 + lane * 16);
                const unsigned int soff = (unsigned int) ((c * 32 + (k32 & ~1)) * 2);
                w1[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff, 0, 0));
                sh1[c] = __builtin_amdgcn_raw_buffer_load_b32(rs1, soff, 0, 0);
                w2[c]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff, 0, 0));
                sh2[c] = __builtin_amdgcn_raw_buffer_load_b32(rs2, soff, 0, 0);
            }
            asm volatile ("" : "+v"(w1[0].x) : "v"(w2[1].w), "v"(sh2[1]));
            float acc[2 * H];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float sw1 = __half2float(__ushort_as_half((unsigned short) (sh1[c] >> sh_shift)));
                const float sw2 = __half2float(__ushort_as_half((unsigned short) (sh2[c] >> sh_shift)));
                #pragma unroll
                for (int t = 0; t < H; ++t) {
                    const uint4 at = sm.gu.aq[t * (D / 16) + c * 64 + lane];
                    const float sat = sm.gu.as[t * (D / 32) + c * 32 + k32];
                    int d1 = 0, d2 = 0;
                    DOT4(d1, w1[c].x, at.x); DOT4(d1, w1[c].y, at.y); DOT4(d1, w1[c].z, at.z); DOT4(d1, w1[c].w, at.w);
                    DOT4(d2, w2[c].x, at.x); DOT4(d2, w2[c].y, at.y); DOT4(d2, w2[c].z, at.z); DOT4(d2, w2[c].w, at.w);
                    d1 += __builtin_amdgcn_update_dpp(0, d1, 0xB1, 0xF, 0xF, true);
                    d2 += __builtin_amdgcn_update_dpp(0, d2, 0xB1, 0xF, 0xF, true);
                    const float t1 = (float) d1 * sw1 * sat;
                    const float t2 = (float) d2 * sw2 * sat;
                    if (c == 0) { acc[t] = t1; acc[H + t] = t2; } else { acc[t] += t1; acc[H + t] += t2; }
                    asm volatile ("" : "+v"(acc[t]), "+v"(acc[H + t]));
                }
            }
            cy_wsum_even32_batch<2 * H>(acc);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < H; ++t) {
                    if (t >= nrem) break;
                    Ap[t0 + t].g[NE_USED * FL + r] = acc[t];
                    Ap[t0 + t].u[NE_USED * FL + r] = acc[H + t];
                }
            }
        }
    } else if (b < 48 * NG) {
        const int rb_blk = b - 16 * NG;
        const int t0 = __builtin_amdgcn_readfirstlane((rb_blk % NG) * H);
        if (t0 >= nr) return;
        const int nrem = (nr - t0) < H ? (nr - t0) : H;
        const int rr = __builtin_amdgcn_readfirstlane((rb_blk / NG) * 8 + wave);
        const int64_t rb = (int64_t) rr;
        const __amdgpu_buffer_rsrc_t rbuf = __builtin_amdgcn_make_buffer_rsrc(
                (void *) (qz_sptr((const char *) L.router) + rb * (D * 4)), (short) 0, D * 4, 0x00027000);
        // 512 threads load 8x128 = 1024 float4s -> only 2 float4 loads per thread per k-step
        const int lt = tid >> 7, lx = tid & 127;
        const float4 * xm0 = (const float4 *) Ap[(lt < nrem) ? (t0 + lt) : 0].mixed;
        const float4 * xm1 = (const float4 *) Ap[(lt + 4 < nrem) ? (t0 + lt + 4) : 0].mixed;
        float acc[H];
        #pragma unroll
        for (int t = 0; t < H; ++t) acc[t] = 0.f;
        #pragma unroll 1
        for (int k = 0; k < D / 4; k += 128) {
            const unsigned int off0 = (unsigned int) ((k + lane) * 16);
            const unsigned int off1 = (unsigned int) ((k + 64 + lane) * 16);
            float4 w0 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, off0, 0, 0));
            const float4 w1 = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(rbuf, off1, 0, 0));
            if (lt < H) sm.x[lt][lx] = xm0[k + lx];
            if constexpr (H > 4) {
                if (lt + 4 < H) sm.x[lt + 4][lx] = xm1[k + lx];
            }
            __syncthreads();
            asm volatile ("" : "+v"(w0.x) : "v"(w1.w));
            #pragma unroll
            for (int t = 0; t < H; ++t) {
                const float4 x0 = sm.x[t][lane];
                const float4 x1 = sm.x[t][64 + lane];
                acc[t] = __builtin_fmaf(w0.x, x0.x, acc[t]); acc[t] = __builtin_fmaf(w0.y, x0.y, acc[t]);
                acc[t] = __builtin_fmaf(w0.z, x0.z, acc[t]); acc[t] = __builtin_fmaf(w0.w, x0.w, acc[t]);
                acc[t] = __builtin_fmaf(w1.x, x1.x, acc[t]); acc[t] = __builtin_fmaf(w1.y, x1.y, acc[t]);
                acc[t] = __builtin_fmaf(w1.z, x1.z, acc[t]); acc[t] = __builtin_fmaf(w1.w, x1.w, acc[t]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < H; ++t) {
            acc[t] = qz_wsum_dpp(acc[t]);
            if (lane == 0 && t < nrem) Ap[t0 + t].logits_r[rr] = acc[t];
        }
    } else if (wave < NG) {
        const int t0 = __builtin_amdgcn_readfirstlane(wave * H);
        if (t0 >= nr) return;
        const int nrem = (nr - t0) < H ? (nr - t0) : H;
        const float * sgw = L.sgw;
        float tot[H];
        #pragma unroll
        for (int t = 0; t < H; ++t) tot[t] = 0.f;
        #pragma unroll 1
        for (int wv = 0; wv < CY_W; ++wv) {
            const int base = wv * 64 + lane;
            const float w0 = sgw[base], w1 = sgw[base + 512], w2 = sgw[base + 1024], w3 = sgw[base + 1536];
            #pragma unroll
            for (int t = 0; t < H; ++t) {
                const float * mx = Ap[(t < nrem) ? (t0 + t) : 0].mixed;
                float s = 0.f;
                s += w0 * mx[base];
                s += w1 * mx[base + 512];
                s += w2 * mx[base + 1024];
                s += w3 * mx[base + 1536];
                s = qz_wsum_dpp(s);
                tot[t] += s;
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < H; ++t) if (t < nrem) Ap[t0 + t].sg[0] = qr_sigm(tot[t]);
        }
    }
}

// Wide (>8 rows) MoE helpers: keep 8-row path untouched, maximize occupancy for 9..16 rows.
// 32 KB LDS exact -> 2 blocks/CU (16 waves/CU) at VT=16; scales read from L1/L2 (4 KB).
// Past 16 rows (48 KB LDS: one block a CU) the block is 16 waves, so a CU still runs 16.
template <int VT, class WS>
__global__ void __launch_bounds__(VT > 16 ? 1024 : 512, VT > 16 ? 1 : 2) k_v8_moe_geue_wide(const q4c_args * Ap, const WS * ws, int il) {
    constexpr int FL = FFE / 2;
    constexpr int NWB = VT > 16 ? 16 : 8;   // waves a block
    __shared__ uint4 s_aq[VT * (D / 16)];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint4 * av4 = reinterpret_cast<const uint4 *>(ws->aq);
    for (int i = tid; i < VT * (D / 16); i += NWB * 64) s_aq[i] = av4[i];
    __syncthreads();

    const q4c_layer & L = Ap[0].L[il];
    const int nu = ws->nu;
    const int gw = blockIdx.x * NWB + wave, nw = gridDim.x * NWB;
    const char * ge_v = qz_sptr((const char *) L.ge.v);
    const __half * ge_s = qz_sptr(L.ge.s);
    const char * ue_v = qz_sptr((const char *) L.ue.v);
    const __half * ue_s = qz_sptr(L.ue.s);
    const int k32 = lane >> 1;
    const unsigned int voff0 = (unsigned int) (lane * 16);
    const unsigned int soff0 = (unsigned int) (k32 * 2);

    for (int rr = gw; rr < nu * FL; rr += nw) {
        const int k = rr / FL, c = rr % FL;
        const int64_t prow = (int64_t) __builtin_amdgcn_readfirstlane(ws->ueid[k]) * FL + c;
        const int64_t rb = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) prow) |
                           ((int64_t) __builtin_amdgcn_readfirstlane((unsigned int) ((uint64_t) prow >> 32)) << 32);
        const __amdgpu_buffer_rsrc_t rv1 = __builtin_amdgcn_make_buffer_rsrc((void *) (ge_v + (rb << 11)), (short) 0, 2048, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs1 = __builtin_amdgcn_make_buffer_rsrc((void *) (ge_s + (rb << 6)),  (short) 0, 128,  0x00027000);
        const __amdgpu_buffer_rsrc_t rv2 = __builtin_amdgcn_make_buffer_rsrc((void *) (ue_v + (rb << 11)), (short) 0, 2048, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs2 = __builtin_amdgcn_make_buffer_rsrc((void *) (ue_s + (rb << 6)),  (short) 0, 128,  0x00027000);

        const qz_v4u w10 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff0, 0, 2));
        const qz_v4u w20 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff0, 0, 2));
        const unsigned short sh10 = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff0, 0, 0);
        const unsigned short sh20 = __builtin_amdgcn_raw_buffer_load_b16(rs2, soff0, 0, 0);

        const qz_v4u w11 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv1, voff0 + 1024u, 0, 2));
        const qz_v4u w21 = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv2, voff0 + 1024u, 0, 2));
        const unsigned short sh11 = __builtin_amdgcn_raw_buffer_load_b16(rs1, soff0 + 64u, 0, 0);
        const unsigned short sh21 = __builtin_amdgcn_raw_buffer_load_b16(rs2, soff0 + 64u, 0, 0);

        const float sw10 = __half2float(__ushort_as_half(sh10)), sw11 = __half2float(__ushort_as_half(sh11));
        const float sw20 = __half2float(__ushort_as_half(sh20)), sw21 = __half2float(__ushort_as_half(sh21));

        unsigned int m = __builtin_amdgcn_readfirstlane(ws->umask[k]);
        while (m) {
            const int t = __ffs(m) - 1;
            m &= m - 1;
            const uint4 a0 = s_aq[t * (D / 16) + lane];
            const uint4 a1 = s_aq[t * (D / 16) + 64 + lane];
            const float sa0 = ws->as[t * (D / 32) + k32];
            const float sa1 = ws->as[t * (D / 32) + 32 + k32];
            int d10, d20, d11, d21;
            asm volatile(
                "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
                "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
                "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
                "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
                "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
                "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
                "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
                "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
                "s_nop 1\n\t"
                "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                : "=&v"(d10), "=&v"(d20)
                : "v"(w10.x), "v"(w10.y), "v"(w10.z), "v"(w10.w),
                  "v"(a0.x),  "v"(a0.y),  "v"(a0.z),  "v"(a0.w),
                  "v"(w20.x), "v"(w20.y), "v"(w20.z), "v"(w20.w));
            asm volatile(
                "v_dot4_i32_i8 %0, %2, %6, 0\n\t"
                "v_dot4_i32_i8 %1, %10, %6, 0\n\t"
                "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
                "v_dot4_i32_i8 %1, %11, %7, %1\n\t"
                "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
                "v_dot4_i32_i8 %1, %12, %8, %1\n\t"
                "v_dot4_i32_i8 %0, %5, %9, %0\n\t"
                "v_dot4_i32_i8 %1, %13, %9, %1\n\t"
                "s_nop 1\n\t"
                "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "v_add_u32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                : "=&v"(d11), "=&v"(d21)
                : "v"(w11.x), "v"(w11.y), "v"(w11.z), "v"(w11.w),
                  "v"(a1.x),  "v"(a1.y),  "v"(a1.z),  "v"(a1.w),
                  "v"(w21.x), "v"(w21.y), "v"(w21.z), "v"(w21.w));
            float acc[2] = {
                ((float) d10 * sw10) * sa0 + ((float) d11 * sw11) * sa1,
                ((float) d20 * sw20) * sa0 + ((float) d21 * sw21) * sa1
            };
            cy_wsum_even32_batch<2>(acc);
            if (lane == 0) {
                const int sl = ws->uslot[k * VT + t];
                Ap[t].g[sl * FL + c] = acc[0];
                Ap[t].u[sl * FL + c] = acc[1];
            }
        }
    }
}

// Each row half spreads its output tiles across 60 blocks. The first 32
// blocks get nine tiles and the rest get eight. Each tile takes one wave.
template <int VT, class WS>
__global__ void __launch_bounds__(576, 2) k_v8_moe_down_wide(const q4c_args * Ap, const WS * ws, int il, int nr) {
    constexpr int H = 8;
    constexpr int FL = FFE / 2;
    constexpr int ACT_E16 = NE_USED * (FL / 16);
    constexpr int ACT_E32 = NE_USED * (FL / 32);
    const int t0 = blockIdx.y * H;
    if (t0 >= nr) return;
    const int nrem = (nr - t0) < H ? (nr - t0) : H;

    __shared__ uint4 s_aq[H * ACT_E16];
    __shared__ float s_as[H * ACT_E32];
    __shared__ float s_wts[H * NE_USED];
    __shared__ int s_ueid[H * NE_USED];
    __shared__ unsigned int s_umask[H * NE_USED];
    __shared__ unsigned char s_uslot[H * NE_USED * H];
    constexpr int NWU = (VT * NE_USED + 63) / 64;   // waves over the round's unique experts
    __shared__ int s_wcnt[NWU];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int nu_all = ws->nu;
    const uint4 * aq4 = reinterpret_cast<const uint4 *>(ws->aq);
    for (int i = tid; i < nrem * ACT_E16; i += 576) {
        const int t = i / ACT_E16, j = i % ACT_E16;
        s_aq[i] = aq4[(t0 + t) * (CY_ACT / 16) + j];
    }
    for (int i = tid; i < nrem * ACT_E32; i += 576) {
        const int t = i / ACT_E32, j = i % ACT_E32;
        s_as[i] = ws->as[(t0 + t) * (CY_ACT / 32) + j];
    }
    if (tid < nrem * NE_USED) s_wts[tid] = ws->wts[t0 * NE_USED + tid];

    const unsigned int m_row = (tid < nu_all) ? ((ws->umask[tid] >> t0) & 0xffu) : 0u;
    const bool keep = m_row != 0u;
    const unsigned long long kb = __ballot(keep);
    if (wave < NWU && lane == 0) s_wcnt[wave] = __popcll(kb);
    __syncthreads();
    int nu = 0;
    #pragma unroll
    for (int w = 0; w < NWU; ++w) nu += s_wcnt[w];
    if (keep) {
        int kh = __popcll(kb & ((1ull << lane) - 1));
        #pragma unroll
        for (int w = 0; w < NWU - 1; ++w) kh += w < wave ? s_wcnt[w] : 0;
        s_ueid[kh] = ws->ueid[tid];
        s_umask[kh] = m_row;
        #pragma unroll
        for (int r = 0; r < H; ++r)
            s_uslot[kh * H + r] = (unsigned char) ws->uslot[tid * VT + t0 + r];
    }
    __syncthreads();

    const int block = blockIdx.x;
    const int extra = D / 4 - 60 * 8;
    if (wave == 8 && block >= extra) return;
    const int sub = lane >> 4, li = lane & 15, k32 = li >> 1;
    const int d0 = (block * 8 + min(block, extra) + wave) * 4;
    const int d = d0 + sub;
    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);

    const q4c_layer & L = Ap[0].L[il];
    const char * dev_base = qz_sptr((const char *) L.de.v);
    const __half * des_base = qz_sptr(L.de.s);
    const int64_t deldv = L.de.ldv;
    const char * dsv_base = qz_sptr((const char *) L.ds.v);
    const __half * dss_base = qz_sptr(L.ds.s);
    const int64_t dsldv = L.ds.ldv;
    const unsigned int voff = (unsigned int) (sub * (int) deldv + li * 16);
    const unsigned int soff = (unsigned int) ((sub * 8 + k32) * 2);
    const unsigned int vlim = (unsigned int) (4 * deldv);

    auto ld_exp = [&](int k, qz_v4u & w, unsigned short & sh) {
        const int64_t p = (int64_t) __builtin_amdgcn_readfirstlane(s_ueid[k]) * D + db;
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + p * deldv), (short) 0, vlim, 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p * 8), (short) 0, 64, 0x00027000);
        w  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 2));
        sh = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 0);
    };

    float r_down[H];
    #pragma unroll
    for (int t = 0; t < H; ++t) r_down[t] = 0.f;

    auto proc_exp = [&](int k, const qz_v4u & w, unsigned short sh) {
        const float sw = __half2float(__ushort_as_half(sh));
        unsigned int m = __builtin_amdgcn_readfirstlane(s_umask[k]);
        while (m) {
            const int t = __ffs(m) - 1;
            m &= m - 1;
            const int sl = __builtin_amdgcn_readfirstlane((int) s_uslot[k * H + t]);
            const uint4 av = s_aq[t * ACT_E16 + sl * (FL / 16) + li];
            const float sa = s_as[t * ACT_E32 + sl * (FL / 32) + k32];
            float dot = v8_dot256_16lane(w, sw, av, sa, li);
            dot += qz_dpp<0xB1>(dot);
            if (li == sl) r_down[t] = s_wts[t * NE_USED + sl] * dot;
        }
    };

    if (nu > 0) {
        qz_v4u w0, w1;
        unsigned short s0, s1;
        ld_exp(0, w0, s0);
        int k = 0;
        #pragma unroll 1
        for (; k + 2 < nu; k += 2) {
            ld_exp(k + 1, w1, s1);
            proc_exp(k + 0, w0, s0);
            ld_exp(k + 2, w0, s0);
            proc_exp(k + 1, w1, s1);
        }
        if (k + 1 < nu) {
            ld_exp(k + 1, w1, s1);
            proc_exp(k + 0, w0, s0);
            proc_exp(k + 1, w1, s1);
        } else {
            proc_exp(k + 0, w0, s0);
        }
    }
    {
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dsv_base + db * dsldv), (short) 0, (unsigned int) (4 * dsldv), 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (dss_base + db * 8), (short) 0, 64, 0x00027000);
        const qz_v4u w = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 2));
        const unsigned short sh = __builtin_amdgcn_raw_buffer_load_b16(rs, soff, 0, 0);
        const float sw = __half2float(__ushort_as_half(sh));
        const int base_lane = sub * 16;
        #pragma unroll 1
        for (int t = 0; t < nrem; ++t) {
            const uint4 av = *(const uint4 *) (ws->aq + (t0 + t) * CY_ACT + NE_USED * FL + li * 16);
            const float sa = ws->as[(t0 + t) * (CY_ACT / 32) + NE_USED * (FL / 32) + k32];
            const float sh_v = Ap[t0 + t].sg[0] * v8_dot256_16lane(w, sw, av, sa, li);
            float acc = 0.f;
            #pragma unroll
            for (int sl = 0; sl < NE_USED; ++sl)
                acc += __shfl(r_down[t], base_lane + sl, 64);
            acc += sh_v;
            if (li == 0 && d < D) Ap[t0 + t].part[d] = acc;
        }
    }
}

// MoE down over the round's (expert, row, slot) pairs, for the 8-row graph verifier. The
// block lists its nrem x 8 pairs sorted by expert (a weight tile read again by the next pair
// is a cache hit); each wave runs them in groups of U, the next group's keys and weights
// loaded while this one computes, and a group's LDS reads, dots, swizzles and writes each
// issued together (one pair at a time, every pair's chain of LDS round trips was the cost).
// Each pair's dot is v8_dot256_16lane's then the xor-1 add, into LDS; the end sums wts * dot
// over the slots in order, then the shared expert: the sums of k_v8_moe_down. Two things keep
// the loads' waits counted (vmcnt(N), not vmcnt(0)): no flat load in flight through the loop
// (the rows' shared-expert gates go to LDS in the prologue), and each group's weights taken
// once (an empty asm) before use. Grid and output tiles as k_v8_moe_down_wide.
template <int VT, class WS, int U>
__global__ void __launch_bounds__(576, 2) k_v8_moe_down_pairs(const q4c_args * Ap, const WS * ws, int il, int nr) {
    constexpr int H = 8;
    constexpr int FL = FFE / 2;
    constexpr int ACT_E16 = NE_USED * (FL / 16);
    constexpr int ACT_E32 = NE_USED * (FL / 32);
    constexpr int NP = H * NE_USED;   // pairs at most
    static_assert(NE_USED % U == 0, "a row's pairs fill whole groups");
    const int t0 = blockIdx.y * H;
    if (t0 >= nr) return;
    const int nrem = (nr - t0) < H ? (nr - t0) : H;
    const int np = nrem * NE_USED;

    __shared__ uint4 s_aq[H * ACT_E16];
    __shared__ float s_as[H * ACT_E32];
    __shared__ uint4 s_sq[H * (FL / 16)];   // the shared expert's activations
    __shared__ float s_ss[H * (FL / 32)];
    __shared__ float s_wts[H * NE_USED];
    __shared__ float s_sg[H];               // the rows' shared-expert gates
    __shared__ int s_key[NP];
    __shared__ int s_pair[NP];
    __shared__ float s_dot[H * NE_USED][36];   // [row x slot][the block's output dims]

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const uint4 * aq4 = reinterpret_cast<const uint4 *>(ws->aq);
    for (int i = tid; i < nrem * ACT_E16; i += 576) {
        const int t = i / ACT_E16, j = i % ACT_E16;
        s_aq[i] = aq4[(t0 + t) * (CY_ACT / 16) + j];
    }
    for (int i = tid; i < nrem * ACT_E32; i += 576) {
        const int t = i / ACT_E32, j = i % ACT_E32;
        s_as[i] = ws->as[(t0 + t) * (CY_ACT / 32) + j];
    }
    if (tid < nrem * (FL / 16)) {
        const int t = tid / (FL / 16), j = tid % (FL / 16);
        s_sq[tid] = aq4[(t0 + t) * (CY_ACT / 16) + ACT_E16 + j];
    }
    if (tid >= 256 && tid < 256 + nrem * (FL / 32)) {
        const int i = tid - 256, t = i / (FL / 32), j = i % (FL / 32);
        s_ss[i] = ws->as[(t0 + t) * (CY_ACT / 32) + ACT_E32 + j];
    }
    // key: expert << 6 | row << 3 | slot (row and slot: the pair's place, unique)
    if (tid < np) {
        s_wts[tid] = ws->wts[t0 * NE_USED + tid];
        s_key[tid] = (ws->ids[t0 * NE_USED + tid] << 6) | tid;
    }
    if (tid >= 448 && tid < 448 + nrem) s_sg[tid - 448] = Ap[t0 + tid - 448].sg[0];
    __syncthreads();
    if (tid < np) {
        const int key = s_key[tid];
        int rank = 0;
        for (int j = 0; j < np; ++j) rank += s_key[j] < key;
        s_pair[rank] = key;
    }
    __syncthreads();

    const int block = blockIdx.x;
    const int extra = D / 4 - 60 * 8;
    const int nwv = block < extra ? 9 : 8;
    if (wave >= nwv) return;
    const int sub = lane >> 4, li = lane & 15, k32 = li >> 1;
    const int d0 = (block * 8 + min(block, extra) + wave) * 4;
    const int d = d0 + sub;
    const int ld = wave * 4 + sub;   // the block's output dim
    const int64_t db = (int64_t) __builtin_amdgcn_readfirstlane((unsigned int) d0);

    const q4c_layer & L = Ap[0].L[il];
    const char * dev_base = qz_sptr((const char *) L.de.v);
    const __half * des_base = qz_sptr(L.de.s);
    const int64_t deldv = L.de.ldv;
    const char * dsv_base = qz_sptr((const char *) L.ds.v);
    const __half * dss_base = qz_sptr(L.ds.s);
    const int64_t dsldv = L.ds.ldv;
    const unsigned int voff = (unsigned int) (sub * (int) deldv + li * 16);
    const unsigned int soff = (unsigned int) ((sub * 8 + k32) * 2);
    // scales as the aligned dword holding them (a 16-bit load is packed into a register with
    // v_perm, which waits on it at once); shs picks the half
    const unsigned int soff32 = soff & ~3u, shs = (soff & 2u) * 8u;
    const unsigned int vlim = (unsigned int) (4 * deldv);

    // the shared expert's weights, needed only at the end
    qz_v4u w_sh;
    unsigned int sh_sh;
    {
        const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dsv_base + db * dsldv), (short) 0, (unsigned int) (4 * dsldv), 0x00027000);
        const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (dss_base + db * 8), (short) 0, 64, 0x00027000);
        w_sh = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 2));
        sh_sh = __builtin_amdgcn_raw_buffer_load_b32(rs, soff32, 0, 0);
    }

    auto ld_grp = [&](int p0, int (&key)[U], qz_v4u (&w)[U], unsigned int (&sh)[U]) {
        #pragma unroll
        for (int i = 0; i < U; ++i) {
            key[i] = __builtin_amdgcn_readfirstlane(s_pair[p0 + i]);
            const int64_t p = (int64_t) (key[i] >> 6) * D + db;
            const __amdgpu_buffer_rsrc_t rv = __builtin_amdgcn_make_buffer_rsrc((void *) (dev_base + p * deldv), (short) 0, vlim, 0x00027000);
            const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void *) (des_base + p * 8), (short) 0, 64, 0x00027000);
            w[i]  = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, voff, 0, 2));
            sh[i] = __builtin_amdgcn_raw_buffer_load_b32(rs, soff32, 0, 0);
        }
    };
    auto run_grp = [&](const int (&key)[U], qz_v4u (&w)[U], unsigned int (&sh)[U]) {
        #pragma unroll
        for (int i = 0; i < U; ++i)
            asm volatile ("" : "+v"(w[i].x), "+v"(w[i].y), "+v"(w[i].z), "+v"(w[i].w), "+v"(sh[i]));
        uint4 av[U];
        float sa[U], v[U];
        #pragma unroll
        for (int i = 0; i < U; ++i) {
            const int ts = key[i] & 63, t = ts >> 3, sl = ts & 7;
            av[i] = s_aq[t * ACT_E16 + sl * (FL / 16) + li];
            sa[i] = s_as[t * ACT_E32 + sl * (FL / 32) + k32];
        }
        #pragma unroll
        for (int i = 0; i < U; ++i) {
            int dt;
            asm volatile(
                "v_dot4_i32_i8 %0, %1, %5, 0\n\t"
                "v_dot4_i32_i8 %0, %2, %6, %0\n\t"
                "v_dot4_i32_i8 %0, %3, %7, %0\n\t"
                "v_dot4_i32_i8 %0, %4, %8, %0\n\t"
                "s_nop 1\n\t"
                "v_add_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                : "=&v"(dt)
                : "v"(w[i].x), "v"(w[i].y), "v"(w[i].z), "v"(w[i].w),
                  "v"(av[i].x), "v"(av[i].y), "v"(av[i].z), "v"(av[i].w));
            const float sw = __half2float(__ushort_as_half((unsigned short) (sh[i] >> shs)));
            v[i] = (li & 1) == 0 ? (((float) dt * sw) * sa[i]) : 0.f;
        }
        #pragma unroll
        for (int i = 0; i < U; ++i) v[i] += qz_dpp<0x128>(v[i]);
        #pragma unroll
        for (int i = 0; i < U; ++i) v[i] += qz_dpp<0x4E>(v[i]);
        float x4[U];
        #pragma unroll
        for (int i = 0; i < U; ++i) x4[i] = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v[i]), 0x1F | (4 << 10)));
        #pragma unroll
        for (int i = 0; i < U; ++i) {
            v[i] += x4[i];
            v[i] += qz_dpp<0xB1>(v[i]);
            if (li == 0) s_dot[key[i] & 63][ld] = v[i];
        }
    };
    int ka[U], kb[U];
    qz_v4u wa[U], wb[U];
    unsigned int sa_[U], sb_[U];
    ld_grp(0, ka, wa, sa_);
    #pragma unroll 1
    for (int p0 = 0; p0 < np; p0 += 2 * U) {
        ld_grp(p0 + U < np ? p0 + U : p0, kb, wb, sb_);
        run_grp(ka, wa, sa_);
        if (p0 + U >= np) break;
        ld_grp(p0 + 2 * U < np ? p0 + 2 * U : p0, ka, wa, sa_);
        run_grp(kb, wb, sb_);
    }
    // each wave reads back only its own dims
    __builtin_amdgcn_wave_barrier();
    {
        const float sw = __half2float(__ushort_as_half((unsigned short) (sh_sh >> shs)));
        #pragma unroll
        for (int t = 0; t < H; ++t) {
            if (t >= nrem) break;
            const uint4 av = s_sq[t * (FL / 16) + li];
            const float sa = s_ss[t * (FL / 32) + k32];
            const float sh_v = s_sg[t] * v8_dot256_16lane(w_sh, sw, av, sa, li);
            float acc = 0.f;
            #pragma unroll
            for (int sl = 0; sl < NE_USED; ++sl)
                acc += s_wts[t * NE_USED + sl] * s_dot[t * NE_USED + sl][ld];
            acc += sh_v;
            if (li == 0 && d < D) Ap[t0 + t].part[d] = acc;
        }
    }
}

__device__ __forceinline__ void v8_wait_flag_slot(const q4c_args & A, int slot, unsigned int xs) {
    const long long t0 = clock64();
    for (unsigned int spin = 0;; ++spin) {
        const unsigned int v = __hip_atomic_load(A.xflag_mine + slot, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int) (v - xs) >= 0) return;
        if ((spin & 63u) == 63u) {
            if (__hip_atomic_load(&A.xerr[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
            if (clock64() - t0 > QZ_XSPIN) {
                if (atomicCAS(&A.xerr[1], 0, 1) == 0) { A.xerr[2] = 1; A.xerr[3] = (int) xs; A.xerr[4] = (int) v; }
                return;
            }
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

// ---- 8. Coalesced float4 TP2 P2P exchange + residual update + next-sublayer prequant ----
template <int VT>
__global__ void __launch_bounds__(512) k_v8_exch_sum(const q4c_args * Ap, q4_v8_ws * ws,
                                                     const float * next_nw, int sub_i) {
    __shared__ float s_red[CY_W];
    __shared__ float s_iv;
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int t = blockIdx.x / HC, s = blockIdx.x % HC;
    const unsigned int xs = ws->xseq0 + (unsigned int) (sub_i + 1);
    const float eps = Ap[0].eps;
    const auto & A = Ap[t];
    const float4 own = ((const float4 *) A.part)[tid];
    if (s == 0) {
        float * px_out = Ap[0].xin_px + (size_t) ((xs & 1u) * VT + t) * D + tid * 4;
        *(float4 *) px_out = own;
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            __hip_atomic_store(Ap[0].xflag_px + 1 + t, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    if (tid == 0) v8_wait_flag_slot(Ap[0], 1 + t, xs);
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    const float inj_s = 2.f * qr_sigm(A.inj[s]);
    const float * px = Ap[0].xin_mine + (size_t) ((xs & 1u) * VT + t) * D + tid * 4;
    const float4 peer = make_float4(
            __builtin_nontemporal_load(px + 0), __builtin_nontemporal_load(px + 1),
            __builtin_nontemporal_load(px + 2), __builtin_nontemporal_load(px + 3));
    const float4 v = A.card == 0
            ? make_float4(__fadd_rn(own.x, peer.x), __fadd_rn(own.y, peer.y), __fadd_rn(own.z, peer.z), __fadd_rn(own.w, peer.w))
            : make_float4(__fadd_rn(peer.x, own.x), __fadd_rn(peer.y, own.y), __fadd_rn(peer.z, own.z), __fadd_rn(peer.w, own.w));
    float4 r = ((const float4 *) (A.R + s * D))[tid];
    r.x += inj_s * v.x; r.y += inj_s * v.y; r.z += inj_s * v.z; r.w += inj_s * v.w;
    ((float4 *) (A.R + s * D))[tid] = r;
    float ss = qz_wsum_dpp(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
    if (lane == 0) s_red[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        #pragma unroll
        for (int wv = 0; wv < CY_W; wv++) tot += s_red[wv];
        const float iv = rsqrtf(tot / D + eps);
        s_iv = iv;
        A.inv[s] = iv;
    }
    if (next_nw) {
        __syncthreads();
        const float iv = s_iv;
        const float4 nw4 = ((const float4 *) (next_nw + s * D))[tid];
        const float x0 = r.x * iv * nw4.x, x1 = r.y * iv * nw4.y;
        const float x2 = r.z * iv * nw4.z, x3 = r.w * iv * nw4.w;
        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0xB1, 0xF, 0xF, true)));
        am = fmaxf(am, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(am), 0x4E, 0xF, 0xF, true)));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        const float d = am / 127.f;
        const float id = am > 0.f ? 127.f / am : 0.f;
        ((unsigned int *) (A.aq8k + s * D))[tid] = ((unsigned int) qz_q8_code(x0, id) & 0xffu)
                                                 | (((unsigned int) qz_q8_code(x1, id) & 0xffu) << 8)
                                                 | (((unsigned int) qz_q8_code(x2, id) & 0xffu) << 16)
                                                 | (((unsigned int) qz_q8_code(x3, id) & 0xffu) << 24);
        if ((tid & 7) == 0) A.as8k[s * (D / 32) + (tid >> 3)] = qz_q8_scale(d);
    }
}

// ---- 9. Single-pass VT=4/8 ISA vocabulary head (120 blocks x 512 threads = 16 waves/CU, <=64 VGPRs!) ----
template <int VT>
__global__ void __launch_bounds__(512, 4) k_v8_vocab(const q4c_args * Ap, q4_v8_ws * ws) {
    constexpr int VT_PAD = (VT <= 4) ? 4 : 8;
    __shared__ uint4 s_aq[VT_PAD * (D / 16)];
    __shared__ float s_as[(D / 32) * VT_PAD];
    __shared__ float s_bv[VT][16];
    __shared__ int   s_bi[VT][16];
    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int nvl = Ap[0].nvl;
    const bool write_logits = !ws->meta.write_best;

    const uint4 * av4 = reinterpret_cast<const uint4 *>(ws->aq);
    for (int i = tid; i < VT * (D / 16); i += 512) s_aq[i] = av4[i];
    if (tid < VT * (D / 32)) {
        const int t = tid >> 6, u = tid & 63;
        s_as[u * VT_PAD + t] = ws->as[tid];
    }
    __syncthreads();

    const unsigned lds_a0 = (unsigned)(size_t)&s_aq[lane];
    const unsigned lds_a1 = (unsigned)(size_t)&s_aq[64 + lane];
    const unsigned lds_s0 = (unsigned)(size_t)&s_as[(lane >> 1) * VT_PAD];
    const unsigned lds_s1 = (unsigned)(size_t)&s_as[(32 + (lane >> 1)) * VT_PAD];

    const auto rv = __builtin_amdgcn_make_buffer_rsrc(
            (void *) qz_sptr(Ap[0].out_w.v), (short) 0, (int64_t) nvl * D, 0x00027000);
    const auto rs = __builtin_amdgcn_make_buffer_rsrc(
            (void *) qz_sptr(Ap[0].out_w.s), (short) 0, (int64_t) nvl * (D / 16), 0x00027000);
    const unsigned voff = (unsigned)(lane * 16);
    const unsigned soff = (unsigned)((lane >> 1) * 2);

    // Each output-holding lane tracks its own running best (bv, bi) -> only 2 VGPRs!
    float bv = -INFINITY;
    int bi = 0x7fffffff;

    const int ngr = (nvl + 1) >> 1;
    const int stride_w = gridDim.x * 8;
    #pragma unroll 1
    for (int gw = __builtin_amdgcn_readfirstlane(blockIdx.x * 8 + wave); gw < ngr; gw += stride_w) {
        const int r0 = gw * 2;
        const int rr0 = min(r0, nvl - 1);
        const int rr1 = min(r0 + 1, nvl - 1);
        const unsigned wo0 = (unsigned) rr0 * (unsigned) D;
        const unsigned wo1 = (unsigned) rr1 * (unsigned) D;
        const unsigned so0 = (unsigned) rr0 * (unsigned)(D / 16);
        const unsigned so1 = (unsigned) rr1 * (unsigned)(D / 16);

        const qz_v4u w0a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo0 + voff, 0, 2));
        const qz_v4u w1a = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo1 + voff, 0, 2));
        const unsigned short sh0a = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + soff, 0, 0);
        const unsigned short sh1a = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + soff, 0, 0);

        const qz_v4u w0b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo0 + 1024u + voff, 0, 2));
        const qz_v4u w1b = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv, wo1 + 1024u + voff, 0, 2));
        const unsigned short sh0b = __builtin_amdgcn_raw_buffer_load_b16(rs, so0 + 64u + soff, 0, 0);
        const unsigned short sh1b = __builtin_amdgcn_raw_buffer_load_b16(rs, so1 + 64u + soff, 0, 0);

        if constexpr (VT > 4) {
            float fv[16];
            v8_isa_dot8x2_2k(w0a, w1a, __half2float(__ushort_as_half(sh0a)), __half2float(__ushort_as_half(sh1a)),
                             lds_a0, lds_s0, fv, true);
            v8_isa_dot8x2_2k(w0b, w1b, __half2float(__ushort_as_half(sh0b)), __half2float(__ushort_as_half(sh1b)),
                             lds_a1, lds_s1, fv, false);

            const float val = v8_tsum_even<16>(fv, lane);
            if ((lane & 3) == 0) {
                const int k = lane >> 2;
                const int vt = k >> 1, vs = k & 1;
                const int rr = r0 + vs;
                const bool ok_t = (VT == 8) ? true : (vt < VT);
                if (ok_t && rr < nvl) {
                    if (write_logits) Ap[vt].logits[rr] = val;
                    if (val > bv || (val == bv && rr < bi)) { bv = val; bi = rr; }
                }
            }
        } else {
            float fv[8];
            v4_isa_dot4x2_2k(w0a, w1a, __half2float(__ushort_as_half(sh0a)), __half2float(__ushort_as_half(sh1a)),
                             lds_a0, lds_s0, fv, true);
            v4_isa_dot4x2_2k(w0b, w1b, __half2float(__ushort_as_half(sh0b)), __half2float(__ushort_as_half(sh1b)),
                             lds_a1, lds_s1, fv, false);

            const float val = v8_tsum_even<8>(fv, lane);
            if ((lane & 7) == 0) {
                const int k = lane >> 3;
                const int vt = k >> 1, vs = k & 1;
                const int rr = r0 + vs;
                if (vt < VT && rr < nvl) {
                    if (write_logits) Ap[vt].logits[rr] = val;
                    if (val > bv || (val == bv && rr < bi)) { bv = val; bi = rr; }
                }
            }
        }
    }
    if constexpr (VT > 4) {
        if ((lane & 3) == 0) {
            const int k = lane >> 2;
            const int vt = k >> 1, vs = k & 1;
            if (vt < VT) {
                s_bv[vt][wave * 2 + vs] = bv;
                s_bi[vt][wave * 2 + vs] = bi;
            }
        }
    } else {
        if ((lane & 7) == 0) {
            const int k = lane >> 3;
            const int vt = k >> 1, vs = k & 1;
            if (vt < VT) {
                s_bv[vt][wave * 2 + vs] = bv;
                s_bi[vt][wave * 2 + vs] = bi;
            }
        }
    }
    __syncthreads();
    if (tid < VT) {
        float mv = s_bv[tid][0];
        int mi = s_bi[tid][0];
        #pragma unroll
        for (int j = 1; j < 16; ++j) {
            const float cv = s_bv[tid][j];
            const int ci = s_bi[tid][j];
            if (cv > mv || (cv == mv && ci < mi)) { mv = cv; mi = ci; }
        }
        ws->best_v[tid * V8_VOCAB_BLOCKS + blockIdx.x] = mv;
        ws->best_i[tid * V8_VOCAB_BLOCKS + blockIdx.x] = mi;
    }
}

// Parallel (VT*64)-thread argmax (1 wave per row -> ~5 us!)
template <int VT>
__global__ void __launch_bounds__(VT * 64) k_v8_argmax(const q4c_args * Ap, const q4_v8_ws * ws, int * out_best) {
    __shared__ float s_lv[VT];
    __shared__ int s_li[VT];
    const int tid = threadIdx.x, row = tid >> 6, lane = tid & 63;
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int b = lane; b < V8_VOCAB_BLOCKS; b += 64) {
        const float bv = ws->best_v[row * V8_VOCAB_BLOCKS + b];
        const int bi = ws->best_i[row * V8_VOCAB_BLOCKS + b];
        if (bv > v || (bv == v && bi < idx)) { v = bv; idx = bi; }
    }
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        const float ov = __shfl_xor(v, off, 64);
        const int oi = __shfl_xor(idx, off, 64);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) {
        const int gid = idx + Ap[row].card * Ap[row].nvl;
        Ap[row].best_v[0] = v;
        Ap[row].best_i[0] = gid;
        s_lv[row] = v;
        s_li[row] = gid;
    }
    __syncthreads();
    if (tid == 0) {
        constexpr int N_EXCH = (Q4_PP == 2) ? 2 * (NL - Q4_SPLIT) : 2 * NL;
        unsigned int xs = ws->xseq0 + (unsigned int) N_EXCH;
        const bool wb = ws->meta.write_best != 0;
        if (wb) xs++;
        if (wb && out_best) {
            float * px = Ap[0].xin_px + (size_t) (xs & 1u) * VT * D;
            for (int r = 0; r < VT; ++r) {
                px[2 * r] = s_lv[r];
                px[2 * r + 1] = __int_as_float(s_li[r]);
            }
            __threadfence_system();
            __hip_atomic_store(Ap[0].xflag_px, xs, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            cy_wait_flag(Ap[0], xs);
            __builtin_amdgcn_buffer_wbinvl1();
            const float * pm = Ap[0].xin_mine + (size_t) (xs & 1u) * VT * D;
            for (int r = 0; r < VT; ++r) {
                const float pv = __builtin_nontemporal_load(pm + 2 * r);
                const int pi = __float_as_int(__builtin_nontemporal_load(pm + 2 * r + 1));
                const float v1c = Ap[0].card ? s_lv[r] : pv;
                const int i1c = Ap[0].card ? s_li[r] : pi;
                const float v0c = Ap[0].card ? pv : s_lv[r];
                const int i0c = Ap[0].card ? pi : s_li[r];
                out_best[r] = v1c > v0c ? i1c : i0c;
            }
        }
        *(volatile unsigned int *) Ap[0].xseq = xs;
    }
}

// QZ_Q4_MSCHK=5's profile: called between the verifier's steps (kind) when set; never set
// while a graph is captured
inline void (*q4_vg_mark)(int kind, hipStream_t st) = nullptr;
#define Q4VGM(k) do { if (q4_vg_mark) q4_vg_mark((k), st); } while (0)

#if Q4_PP == 2
// Stage 0 -> Stage 1 pipeline handoff for 4-card (2x2) k_v8 graph verification (multi-block, lock-free per-row flags).
template <int VT>
__global__ void __launch_bounds__(512) k_v8_pp_push(const q4c_args * Ap, q4_v8_ws * ws) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const unsigned int pps = *(volatile unsigned int *) Ap[0].pp_seq + 1u;
    float4 * dst = (float4 *) (Ap[0].pp_in_dst + (size_t) (pps & 1u) * (size_t) VT * Q4_PP_ROW);
    const float4 * src = (const float4 *) Ap[row].R;
    float4 * drow = dst + (size_t) row * (Q4_PP_ROW / 4);
    for (int i = tid; i < HCD / 4; i += 512) drow[i] = src[i];
    if constexpr (Q4_SPLIT > DF_TAP_LAYERS[0]) {
        if (Ap[0].df_taps) {
            const float4 * tsrc = (const float4 *) (Ap[0].df_taps + (size_t) (row * 5) * D);
            float4 * tdrow = drow + HCD / 4;
            for (int i = tid; i < D / 4; i += 512) tdrow[i] = tsrc[i];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(Ap[0].pp_flag_dst + 1 + row, pps, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (atomicAdd(&ws->px_done[0], 1u) == (unsigned int) (VT - 1)) {
            ws->px_done[0] = 0u;
            *(volatile unsigned int *) Ap[0].pp_seq = pps;
            *(volatile unsigned int *) Ap[0].xseq = ws->xseq0 + (unsigned int) (2 * Q4_SPLIT);
        }
    }
}

__device__ __forceinline__ void v8_pp_wait_flag_slot(const q4c_args & A, int slot, unsigned int pps) {
    const long long t0 = clock64();
    for (unsigned int spin = 0;; ++spin) {
        const unsigned int v = __hip_atomic_load(A.pp_flag_mine + slot, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((int) (v - pps) >= 0) return;
        if ((spin & 63u) == 63u) {
            if (__hip_atomic_load(&A.xerr[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
            if (clock64() - t0 > QZ_XSPIN) {
                if (atomicCAS(&A.xerr[1], 0, 1) == 0) { A.xerr[2] = 2; A.xerr[3] = (int) pps; A.xerr[4] = (int) v; }
                return;
            }
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

template <int VT>
__global__ void __launch_bounds__(512) k_v8_pp_pull(const q4c_args * Ap, q4_v8_ws * ws) {
    __shared__ unsigned int s_pps;
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (tid == 0) {
        const unsigned int pps = *(volatile unsigned int *) Ap[0].pp_seq + 1u;
        if (row == 0) ws->xseq0 = *(volatile unsigned int *) Ap[0].xseq;
        v8_pp_wait_flag_slot(Ap[0], 1 + row, pps);
        s_pps = pps;
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
    const unsigned int pps = s_pps;
    const qz_v4u * src = (const qz_v4u *) (Ap[0].pp_in_mine + (size_t) (pps & 1u) * (size_t) VT * Q4_PP_ROW);
    float4 * drow = (float4 *) Ap[row].R;
    const qz_v4u * srow = src + (size_t) row * (Q4_PP_ROW / 4);
    for (int i = tid; i < HCD / 4; i += 512) {
        const qz_v4u v = __builtin_nontemporal_load(srow + i);
        drow[i] = __builtin_bit_cast(float4, v);
    }
    if constexpr (Q4_SPLIT > DF_TAP_LAYERS[0]) {
        if (Ap[0].df_taps) {
            float4 * tdrow = (float4 *) (Ap[0].df_taps + (size_t) (row * 5) * D);
            const qz_v4u * tsrow = srow + HCD / 4;
            for (int i = tid; i < D / 4; i += 512) {
                const qz_v4u v = __builtin_nontemporal_load(tsrow + i);
                tdrow[i] = __builtin_bit_cast(float4, v);
            }
        }
    }
    __syncthreads();
    if (tid == 0 && atomicAdd(&ws->px_done[0], 1u) == (unsigned int) (VT - 1)) {
        ws->px_done[0] = 0u;
        *(volatile unsigned int *) Ap[0].pp_seq = pps;
    }
}
#endif

// Enqueue the 40-layer (or 20-layer stage in 2x2) + lm_head T=VT (4 or 8) verifier onto stream `st` (capturable as a HIP graph).
template <int VT, bool SPARSE>
static inline void q4_vg_enqueue(const q4c_args & Ah, const q4c_args * verify_d, q4_v8_ws * ws_d,
                                 int * out_best_d, int ncu, hipStream_t st) {
    static_assert(VT == 3 || VT == 4 || VT == 6 || VT == 8, "q4_vg_enqueue supports VT in {3, 4, 6, 8}");
    const int ns = ncu < Q4_FL_NS ? ncu : Q4_FL_NS;
    int sub_begin = 0;
    int sub_end = 2 * NL;
#if Q4_PP == 2
    if (Ah.stage == 0) sub_end = 2 * Q4_SPLIT - 1;
    else               sub_begin = 2 * Q4_SPLIT;
#endif
    Q4VGM(-1);
    if (sub_begin == 0) {
        hipLaunchKernelGGL(k_v8_embed, dim3(D / 256, VT), dim3(256), 0, st, verify_d, ws_d);
    } else {
#if Q4_PP == 2
        hipLaunchKernelGGL((k_v8_pp_pull<VT>), dim3(VT), dim3(512), 0, st, verify_d, ws_d);
#endif
    }

    for (int sub_i = sub_begin; sub_i <= sub_end; ++sub_i) {
        const bool is_head = (sub_i == 2 * NL);
        const int il = sub_i >> 1, slot = sub_i & 1;

        if (!is_head && slot == 0 && il == PLE_LAYER) {
            hipLaunchKernelGGL(k_v8_ple_commit, dim3(HCD / 256), dim3(256), 0, st, verify_d, ws_d);
            hipLaunchKernelGGL(k_v8_ple_gather, dim3(VT * PLE_HEADS), dim3(PLE_DIM), 0, st, verify_d, ws_d);
            hipLaunchKernelGGL((k_v8_quant_d<1>), dim3(VT), dim3(512), 0, st, verify_d, ws_d, -1);
            hipLaunchKernelGGL((k_v8_gemv_2k<VT, 3>), dim3(120), dim3(512), 0, st, verify_d, ws_d,
                               (const char *) Ah.ple_key.v, Ah.ple_key.s, HCD);
            hipLaunchKernelGGL((k_v8_gemv_2k<VT, 4>), dim3(120), dim3(512), 0, st, verify_d, ws_d,
                               (const char *) Ah.ple_value.v, Ah.ple_value.s, D);
            hipLaunchKernelGGL(k_v8_ple_gate, dim3(VT), dim3(512), 0, st, verify_d, ws_d);
            hipLaunchKernelGGL((k_v8_ple_conv<VT>), dim3(HCD / 256), dim3(256), 0, st, verify_d, ws_d);
        }
        Q4VGM(14);   // embed, PLE

        const q4c_layer & L = Ah.L[is_head ? 0 : il];
        const float * nw = is_head ? Ah.head_norm : L.hc_norm[slot];
        const qw & di = is_head ? Ah.head_down : L.hc_di[slot];
        const qw & up = is_head ? Ah.head_up   : L.hc_up[slot];
        const bool pre_q = sub_i > sub_begin && sub_i != 2 * PLE_LAYER;
        if (!pre_q) hipLaunchKernelGGL(k_v8_prequant, dim3(VT), dim3(512), 0, st, verify_d, nw);
        if (di.N > 60 * HD_R) { fprintf(stderr, "q4 graph verifier: hc_di N %d > %d\n", (int) di.N, 60 * HD_R); abort(); }
        hipLaunchKernelGGL((k_v8_hc_di<VT>), dim3(60), dim3(512), 0, st, verify_d,
                           (const char *) di.v, di.s, di.ldv, di.N);
        const int tap = (!is_head && slot == 0) ? df_tap_index(il) : -1;
        hipLaunchKernelGGL((k_v8_hc_upq_512<VT>), dim3(D / 32), dim3(512), 0, st, verify_d, ws_d, !is_head ? 1 : 0, nw,
                           (const char *) up.v, up.s, up.ldv, tap, VT);
        if (is_head) break;
        Q4VGM(0);   // mix

        if (slot == 0) {
            if (L.recr) {
                constexpr int NQ = QR_CCHL + QR_HVL * SS;
                hipLaunchKernelGGL((k_v8_gemv_2k<VT, 0>), dim3(120), dim3(512), 0, st, verify_d, ws_d,
                                   (const char *) L.qkvz.v, L.qkvz.s, NQ);
                Q4VGM(1);
                hipLaunchKernelGGL((k_v8_conv1d_ba<VT>), dim3((QR_CCHL + 255) / 256 + (2 * QR_HVL + 3) / 4), dim3(256), 0, st, verify_d, ws_d, il);
                hipLaunchKernelGGL((k_v8_gdn_step<VT>), dim3(2 * QR_HVL), dim3(512), 0, st, verify_d, ws_d, il);
                hipLaunchKernelGGL(k_v8_gdn_quant, dim3(VT), dim3(512), 0, st, verify_d, ws_d, il);
                Q4VGM(2);
                hipLaunchKernelGGL((k_v8_gemv_2k<VT, 1>), dim3(120), dim3(512), 0, st, verify_d, ws_d,
                                   (const char *) L.ssm_out.v, L.ssm_out.s, D);
                Q4VGM(3);
            } else {
                constexpr int NQ_A = QR_HQL * 2 * HD;
                hipLaunchKernelGGL((k_v8_gemv_2k<VT, 2>), dim3(120), dim3(512), 0, st, verify_d, ws_d,
                                   (const char *) L.wq.v, L.wq.s, NQ_A);
                Q4VGM(4);
                const int idx_rows = L.index.raw ? (SPARSE ? (NIDX + 1) * IDXD : IDXD) : 0;
                const int wkv_rows = 2 * HD + idx_rows;
                hipLaunchKernelGGL((k_v8_wkv_idx<VT, SPARSE>), dim3((wkv_rows + 3) / 4), dim3(256), 0, st, verify_d, ws_d, il);
                Q4VGM(5);
                hipLaunchKernelGGL(k_v8_qknorm_rope, dim3(VT * (QR_HQL + 1)), dim3(256), 0, st, verify_d, ws_d, il);
                if (L.index.raw) {
                    hipLaunchKernelGGL((k_v8_qsa_pool_query<SPARSE>), dim3(VT), dim3(512), 0, st, verify_d, ws_d, il);
                    if constexpr (SPARSE) {
                        constexpr int M_COL = 60 / VT;
                        hipLaunchKernelGGL((k_v8_qsa_score<VT>), dim3(ncu), dim3(VT * 64), 0, st, verify_d, ws_d, il);
                        hipLaunchKernelGGL(k_v8_qsa_cutoff, dim3(VT), dim3(512), 0, st, verify_d, ws_d, il);
                        hipLaunchKernelGGL(k_v8_qsa_collect, dim3(M_COL, VT), dim3(512), 0, st, verify_d, ws_d, il);
                        hipLaunchKernelGGL(k_v8_qsa_finish, dim3(VT), dim3(512), 0, st, verify_d, ws_d, il);
                    }
                }
                constexpr int NS_SP_MAX = (QSA_KEEP * CRATIO + CRATIO - 1 + Q4_FL_TP - 1) / Q4_FL_TP;
                const int ns_sp = (SPARSE && Ah.index_gather && NS_SP_MAX < ns) ? NS_SP_MAX : ns;
                if constexpr (SPARSE) {
                    hipLaunchKernelGGL(k_v8_flash_sparse, dim3(ns_sp, VT), dim3(512), 0, st, verify_d, ws_d, il, ns_sp);
                } else {
                    hipLaunchKernelGGL((k_v8_flash_dense<VT>), dim3(ns, (VT + 3) / 4), dim3(512), 0, st, verify_d, ws_d, il, ns);
                }
                hipLaunchKernelGGL((k_v8_flash_reduce<VT, SPARSE>), dim3(VT * QR_HQL), dim3(256), 0, st, verify_d, ws_d, il, ns_sp);
                Q4VGM(6);
                hipLaunchKernelGGL((k_v8_gemv_2k<VT, 1>), dim3(120), dim3(512), 0, st, verify_d, ws_d,
                                   (const char *) L.wo.v, L.wo.s, D);
                Q4VGM(7);
            }
        } else {
            hipLaunchKernelGGL((k_v8_moe_gsus_router_wide<VT, q4_v8_ws>), dim3(48 + 1), dim3(512), 0, st, verify_d, ws_d, il, VT);
            Q4VGM(8);
            hipLaunchKernelGGL((k_v8_moe_topk_dedup<VT>), dim3(1), dim3(VT * 64), 0, st, verify_d, ws_d, VT);
            Q4VGM(9);
            hipLaunchKernelGGL((k_v8_moe_geue<VT>), dim3(120), dim3(512), 0, st, verify_d, ws_d, il);
            Q4VGM(10);
            hipLaunchKernelGGL(k_v8_moe_quant<>, dim3(VT), dim3(512), 0, st, verify_d, ws_d);
            if constexpr (VT >= 6)
                hipLaunchKernelGGL((k_v8_moe_down_pairs<VT, q4_v8_ws, 4>), dim3(60, 1), dim3(576), 0, st, verify_d, ws_d, il, VT);
            else
                hipLaunchKernelGGL((k_v8_moe_down<VT>), dim3(128), dim3(256), 0, st, verify_d, ws_d, il, VT);
            Q4VGM(11);
        }

        const int next_sub = sub_i + 1;
        const float * next_nw = (next_sub > sub_end || next_sub == 2 * PLE_LAYER) ? nullptr
                              : (next_sub == 2 * NL ? Ah.head_norm : Ah.L[next_sub >> 1].hc_norm[next_sub & 1]);
        hipLaunchKernelGGL((k_v8_exch_sum<VT>), dim3(VT * HC), dim3(512), 0, st, verify_d, ws_d, next_nw, sub_i - sub_begin);
        Q4VGM(12);
    }

#if Q4_PP == 2
    if (Ah.stage == 0) {
        hipLaunchKernelGGL((k_v8_pp_push<VT>), dim3(VT), dim3(512), 0, st, verify_d, ws_d);
        return;
    }
#endif
    hipLaunchKernelGGL((k_v8_vocab<VT>), dim3(V8_VOCAB_BLOCKS), dim3(512), 0, st, verify_d, ws_d);
    hipLaunchKernelGGL((k_v8_argmax<VT>), dim3(1), dim3(VT * 64), 0, st, verify_d, ws_d, out_best_d);
    Q4VGM(13);   // head
}
