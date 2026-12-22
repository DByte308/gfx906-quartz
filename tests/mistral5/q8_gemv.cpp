/* Decode Q8 GEMV: held-input walker (cycle_rows) against the shared walker
   (cycle_dot), bytes and time. From the worktree root (add -DQZ_NC=4 for TP4,
   -DBREAK to perturb one ulp and see it fail):
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/q8_gemv.cpp quartz/loader.cpp -o build/q8_gemv
   Run on one idle MI50 under the GPU lock. No model needed, about 2 GB of VRAM.
*/
#include "arch/mistral5/m5_prelude.h"
namespace m5 {
#include "arch/mistral5/m5_hparams.h"
#include "arch/mistral5/m5_tp.h"
#include "arch/mistral5/m5_ref_kernels.h"
#include "arch/mistral5/m5_engine.h"
#include "arch/mistral5/m5_ref.h"
#include "arch/mistral5/m5_prefill.h"
constexpr int CYCLE_THREADS = 256;
#include "arch/mistral5/m5_decode_gemv.h"
}
using namespace m5;

constexpr size_t BYTES = size_t(3)<<29;

template<bool New, int K, int T>
__global__ void __launch_bounds__(CYCLE_THREADS,2)
walk(const uint8_t * values, const __half * scales, const cycle_activations * b, float * out,
     int rows, int passes, qz_barrier_state * bar, uint64_t * ticks) {
    __shared__ cycle_input sm[T];
    const int lane = threadIdx.x%WAVE, step = gridDim.x*(CYCLE_THREADS/WAVE);
    const int first = blockIdx.x*(CYCLE_THREADS/WAVE)+threadIdx.x/WAVE;
    qz_grid_barrier(bar, 1);
    if (!threadIdx.x && !blockIdx.x) ticks[0] = __builtin_amdgcn_s_memrealtime();
    for (int pass = 0; pass < passes; ++pass) {
        // A fresh region each pass keeps the weights out of L2.
        const size_t at = size_t(pass)*rows%(BYTES/K-rows);
        q8_matrix w{};
        w.values = (decltype(w.values))(values+at*K);
        w.scales = (decltype(w.scales))(scales+at*(K/32));
        w.rows = rows;
        cycle_stage<K>(sm, b);
        if constexpr (New) {
            cycle_rows<K>(sm, first, rows, step, lane,
                [&](int i, q8_matrix & m, int & row) { m = w; row = i; },
                [&](int t, int i, float y) { qz_gp(out)[t*rows+i] = y; });
        } else for (int i = first; i < rows; i += step) {
            float y[T];
            cycle_dot<K>(sm, w, i, lane, y);
#ifdef BREAK
            y[0] = nextafterf(y[0], INFINITY);
#endif
            for (int t = 0; t < T; ++t) if (!lane) out[t*rows+i] = y[t];
        }
        qz_grid_barrier(bar, pass+2);
    }
    if (!threadIdx.x && !blockIdx.x) ticks[1] = __builtin_amdgcn_s_memrealtime();
}

// Scales cover subnormal to large halves, and one in 64 is zero.
__global__ void fill(uint32_t * v, uint16_t * s, size_t n) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i < n; i += size_t(gridDim.x)*blockDim.x) {
        uint32_t x = uint32_t(i)*2654435761u;
        x ^= x>>15; x *= 0x2c1b3c6du; x ^= x>>12;
        v[i] = x;
        if (i < n/8) s[i] = x%64 ? (x>>7)%0x5000 : 0;
    }
}

int main() {
    uint8_t * v; __half * s; cycle_activations * b; float * out; qz_barrier_state * bar; uint64_t * ticks;
    constexpr int most = 9280;
    bool ok = !hipMalloc(&v,BYTES) && !hipMalloc(&s,BYTES/16) && !hipMalloc(&b,2*sizeof(*b)) &&
              !hipMalloc(&out,2*most*4) && !hipMalloc(&bar,sizeof(*bar)) && !hipMalloc(&ticks,16);
    if (!ok) return puts("FAIL: allocation"), 1;
    fill<<<240,256>>>((uint32_t *)v, (uint16_t *)s, BYTES/4);
    std::vector<char> host(2*sizeof(*b));
    auto * h = reinterpret_cast<cycle_activations *>(host.data());
    int cases = 0, bad = 0;
    auto run = [&](auto kernel, int rows, int passes) {
        (void)hipMemset(bar,0,sizeof(*bar));
        kernel<<<120,CYCLE_THREADS>>>(v,s,b,out,rows,passes,bar,ticks);
        uint64_t t[2];
        if (hipDeviceSynchronize() || hipMemcpy(t,ticks,16,hipMemcpyDeviceToHost)) puts("FAIL: launch"), exit(1);
        return (t[1]-t[0])*0.04/passes;
    };
    auto test = [&](auto before, auto after, int K, int T, std::initializer_list<int> sizes) {
        for (int seed = 0; seed < 4; ++seed) {
            srand(seed);
            for (int t = 0; t < 2; ++t) {
                for (auto & q : h[t].input.values) q = rand()%255-127;
                for (auto & d : h[t].input.scales) d = rand()%16 ? std::ldexp(1.f+(rand()%1000)*1e-3f, -(rand()%20)) : 0.f;
            }
            (void)hipMemcpy(b,h,host.size(),hipMemcpyHostToDevice);
            for (int rows : sizes) {
                std::vector<float> x(T*rows), y(T*rows);
                (void)hipMemset(out,0xff,4*T*rows);
                run(before,rows,seed+1); (void)hipMemcpy(x.data(),out,4*T*rows,hipMemcpyDeviceToHost);
                (void)hipMemset(out,0xff,4*T*rows);
                run(after,rows,seed+1); (void)hipMemcpy(y.data(),out,4*T*rows,hipMemcpyDeviceToHost);
                ++cases;
                bad += memcmp(x.data(),y.data(),4*T*rows) != 0;
            }
        }
        const int rows = *sizes.begin();
        std::vector<double> o, n;
        for (int i = 0; i < 15; ++i) { o.push_back(run(before,rows,20)); n.push_back(run(after,rows,20)); }
        std::sort(o.begin(),o.end()); std::sort(n.begin(),n.end());
        printf("K=%d T=%d rows=%d: %.2f -> %.2f us\n",K,T,rows,o[7],n[7]);
    };
    test(walk<false,D,2>, walk<true,D,2>, D, 2, {9280, 3072, 641, 1});
    test(walk<false,LOCAL_EXP,2>, walk<true,LOCAL_EXP,2>, LOCAL_EXP, 2, {3072, 641, 1});
    test(walk<false,LOCAL_Q*HD,2>, walk<true,LOCAL_Q*HD,2>, LOCAL_Q*HD, 2, {3072, 641, 1});
    test(walk<false,VO,2>, walk<true,VO,2>, VO, 2, {3072, 641, 1});
    printf("%s: %d of %d cases differ\n",bad ? "FAIL" : "PASS",bad,cases);
    return bad != 0;
}
