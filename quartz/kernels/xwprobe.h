// Wait probe (probe builds only: -DQZ_XWPROBE). Every cross-card / cross-block wait that lasts longer than
// QZ_XWP_MIN ticks of s_memrealtime (100 MHz) appends one record to a per-device ring: start / end time, what
// it waited for (kind, flag index, token), the value seen first and last, the polls, the block. Each translation
// unit owns its own copy (static), armed from the host of that unit with qz_xwp_arm().
#pragma once
#ifdef QZ_XWPROBE
#include <hip/hip_runtime.h>
struct qz_xwrec { unsigned long long t0, t1, tm0, tm1; unsigned kind, b, tok, v0, v1, polls, blk, pad; };
#define QZ_XWP_N 8192
#define QZ_XWP_MIN 20000ull      // 0.2 ms
static __device__ qz_xwrec * g_xwp = nullptr;
static __device__ unsigned g_xwn = 0;
__device__ __forceinline__ void qz_xwp_put(unsigned kind, unsigned b, unsigned tok, unsigned v0, unsigned v1,
                                           unsigned polls, unsigned long long t0, unsigned long long tm0) {
    const unsigned long long t1 = __builtin_amdgcn_s_memrealtime();
    if (!g_xwp || t1 - t0 < QZ_XWP_MIN) return;
    const unsigned i = atomicAdd(&g_xwn, 1u) % QZ_XWP_N;
    g_xwp[i] = { t0, t1, tm0, (unsigned long long) __builtin_amdgcn_s_memtime(), kind, b, tok, v0, v1, polls, blockIdx.x, 0 };
}
// kernel scope: block 0 thread 0 logs a gap since the previous probed kernel's exit (kind 100 + id) and its own
// long body (kind 200 + id); its exit time becomes the card's "last exit"
static __device__ unsigned long long g_xwlast = 0;
struct qz_xwk {
    unsigned id; bool on; unsigned long long t0, tm0;
    __device__ qz_xwk(unsigned i) : id(i) {
        on = blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && g_xwp;
        if (!on) return;
        t0 = __builtin_amdgcn_s_memrealtime(); tm0 = __builtin_amdgcn_s_memtime();
        const unsigned long long l = *(volatile unsigned long long *) &g_xwlast;
        if (l && t0 - l >= QZ_XWP_MIN) qz_xwp_put(100 + id, 0, 0, 0, 0, 0, l, tm0);
    }
    __device__ ~qz_xwk() {
        if (!on) return;
        qz_xwp_put(200 + id, 0, 0, 0, 0, 0, t0, tm0);
        *(volatile unsigned long long *) &g_xwlast = __builtin_amdgcn_s_memrealtime();
    }
};
#define QZ_XWK(i) qz_xwk xwk_(i)
#define QZ_XWP_T0() const unsigned long long xwp_t0_ = __builtin_amdgcn_s_memrealtime(), xwp_tm0_ = __builtin_amdgcn_s_memtime()
#define QZ_XWP_PUT(kind, b, tok, v0, v1, polls) qz_xwp_put(kind, b, tok, v0, v1, polls, xwp_t0_, xwp_tm0_)
#else
#define QZ_XWK(i) do {} while (0)
#define QZ_XWP_T0() do {} while (0)
#define QZ_XWP_PUT(kind, b, tok, v0, v1, polls) do {} while (0)
#endif
