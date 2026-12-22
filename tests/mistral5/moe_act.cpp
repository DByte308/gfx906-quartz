/* The short MoE activation and Q8 scale forms against the plain ones, bit for bit, on every float input.
   One idle card, no model, under a second. From the worktree root, under the GPU lock:
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/moe_act.cpp quartz/loader.cpp -o build/moe_act && build/moe_act */
#include "arch/mistral5/m5_prelude.h"
namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_prefill.h"
struct res { unsigned long long bad; unsigned lo, hi; };
template<int F> __global__ void all(res * out, unsigned first) {
    unsigned bad = 0, lo = ~0u, hi = 0;
    for (unsigned i = 0; i < 1024; ++i) {
        const unsigned u = first + (blockIdx.x * 256 + threadIdx.x) * 1024 + i;
        const float e = __uint_as_float(u);
        float a, b;
        if (F == 0) { if (!(e > 0 && e < 16.f)) continue; const float t = 16.f * ref_relu_tanh(e / 16.f); a = t * t; b = mx_act_lt1(e); }
        if (F == 1) { if (!(e >= 0x1p-119f && e <= 256.f)) continue; a = 127.f / e; b = mx_inv127(e); }
        if (F == 2) { if (!(e < INFINITY)) continue; a = __half2float(__float2half_rn(e / 127.f)); b = __half2float(__float2half_rn(mx_by127(e))); }
        if (F == 3) { if (!(e > 0 && e < 16.f)) continue; const float t = 16.f * ref_relu_tanh(e / 16.f); a = t * t; b = mx_act_lt1(e); if (u == 0x40490fdbu) b = __uint_as_float(__float_as_uint(b) + 1); }
        if (__float_as_uint(a) != __float_as_uint(b)) { ++bad; lo = min(lo, u); hi = max(hi, u); }
    }
    if (bad) { atomicAdd(&out->bad, (unsigned long long)bad); atomicMin(&out->lo, lo); atomicMax(&out->hi, hi); }
}
}
using namespace m5;
template<int F> unsigned long long go(const char * n) {
    res r{0, ~0u, 0}, * d;
    ref_check(hipMalloc((void **)&d, sizeof r), "malloc");
    ref_check(hipMemcpy(d, &r, sizeof r, hipMemcpyHostToDevice), "copy");
    for (unsigned k = 0; k < 8; ++k) all<F><<<1024, 256>>>(d, k << 28);
    ref_check(hipMemcpy(&r, d, sizeof r, hipMemcpyDeviceToHost), "copy");
    printf("%s: %llu differ", n, r.bad);
    if (r.bad) printf(", %g .. %g", __builtin_bit_cast(float, r.lo), __builtin_bit_cast(float, r.hi));
    puts("");
    return r.bad;
}
int main() {
    const bool ok = !go<0>("activation, 0 < e < 16") & !go<1>("127/m, 2^-119 <= m <= 256") & !go<2>("half(m/127), all m");
    const bool caught = go<3>("negative control, one bit flipped") == 1;
    puts(ok && caught ? "PASS" : "FAIL");
    return !(ok && caught);
}
