/* Decode MXFP4 expert GEMV: bytes against the pre-round-10 kernel, and time.
   From the worktree root (add -DQZ_NC=4 for the TP4 slices):
   hipcc -O2 -std=c++17 -fno-strict-aliasing --offload-arch=gfx906 -Iquartz -Ithird_party/llama-unicode -Ithird_party \
       tests/mistral5/expert_gemv.cpp quartz/loader.cpp -o build/expert_gemv
   Run on one idle MI50 under the GPU lock. No model needed, about 6 GB of VRAM.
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

// The oracle: four separate trees, weight*scale formed before the product.
template<int width>
__device__ __forceinline__ float old_expert_sum(float y) {
    if constexpr (width == 64) return qz_wsum_dpp(y);
    y += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(y), 0x401F));
    y += qz_dpp<0x128>(y);
    y += qz_dpp<0x124>(y);
    y += qz_dpp<0x4E>(y);
    return y + qz_dpp<0xB1>(y);
}

// One workgroup streams S output rows per lane group. Each Low2
// payload and E8M0 byte is loaded once, including for overlapping IDs.
template<bool Down, int S, int T>
__device__ __forceinline__ void old_expert(mx_matrix w, cycle_activations * b, const int * jobs,
                                             int tx = threadIdx.x, int bx = blockIdx.x) {
    constexpr int N = Down ? LATENT : LOCAL_EXP;
    constexpr int G = (Down ? LOCAL_EXP : LATENT)/32;
    constexpr int width = order::lanes(Down ? order::expert_down : order::expert_up);
    static_assert(G <= width && N%S == 0 && (width == 64 || width == 32));
    const int lane = tx%width, g = min(lane,G-1);
    constexpr int groups = CYCLE_THREADS/width, tiles = N/(groups*S);
    static_assert(N%(groups*S) == 0 && (T == 1 || T == 2));
    const int count = T == 1 ? USED : jobs[0];
    for (int tile = bx; tile < count*tiles; tile += gridDim.x) {
        const int job = T == 1 ? tile%USED : tile/tiles;
        const int row = ((T == 1 ? tile/USED : tile%tiles)*groups+tx/width)*S;
        const int code = T == 1 ? 0 : __builtin_amdgcn_readfirstlane(jobs[1+job]);
        const int first = T == 1 ? job : (code>>16)&255;
        const int expert = T == 1 ? __builtin_amdgcn_readfirstlane(b->ids[job]) : code&65535;
        const auto rv = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.values)+expert*N*G*16), (short)0, N*G*16, 0x27000);
        const auto rs = __builtin_amdgcn_make_buffer_rsrc((void *)(qz_sptr(w.exponents)+expert*N*G), (short)0, N*G, 0x27000);
        qz_v4u raw[S];
        unsigned ex[S];
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            const int off = lane < G ? (row+s)*G+g : N*G;
            raw[s] = __builtin_bit_cast(qz_v4u, __builtin_amdgcn_raw_buffer_load_b128(rv,off*16,0,3));
            ex[s] = __builtin_amdgcn_raw_buffer_load_b8(rs,off,0,3);
        }
        // Branch once per uniform job, outside the expansion. The
        // overlapping case feeds the same unpacked bytes to both dots.
        auto apply = [&](auto count_tag) {
            constexpr int U = decltype(count_tag)::value;
            qz_v4u lo[U], hi[U];
            float scale[U], * dst[U];
            #pragma unroll
            for (int t = 0; t < U; ++t) {
                const int r = t ? (code>>24)-1 : first%USED;
                auto & act = b[t ? 1 : first/USED];
                const auto & x = Down ? act.exp_input[r] : T == 2 ? act.exp_input[0] : act.input;
                __builtin_memcpy(&lo[t], x.values+32*g, 16);
                __builtin_memcpy(&hi[t], x.values+32*g+16, 16);
                scale[t] = x.scales[g];
                dst[t] = (Down ? act.exp_down : act.exp_up)+r*N+row;
            }
            #pragma unroll
            for (int s = 0; s < S; ++s)
                asm volatile("" : "+v"(raw[s]) : "v"(ex[s]), "v"(lo[U-1]), "v"(hi[U-1]), "v"(scale[U-1]));
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                int dot[U] = {};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int a = mx_four(raw[s][j]), b = mx_four(raw[s][j] >> 4);
                    for (int t = 0; t < U; ++t) {
                        dot[t] = __builtin_amdgcn_sdot4(a, lo[t][j], dot[t], false);
                        dot[t] = __builtin_amdgcn_sdot4(b, hi[t][j], dot[t], false);
                    }
                }
                const float weight = ref_exponent(ex[s]);
                #pragma unroll
                for (int t = 0; t < U; ++t) {
                    float y = lane < G ? float(dot[t])*(weight*scale[t]) : 0.f;
                    y = old_expert_sum<width>(y);
                    if (!lane) dst[t][s] = y;
                }
            }
        };
        if (T == 2 && code>>24) apply(std::integral_constant<int,2>{});
        else apply(std::integral_constant<int,1>{});
    }
}
} // namespace m5

using namespace m5;
namespace {
constexpr int LISTS = 28, LAYERS = 8;
constexpr size_t VALUES = size_t(NE)*LOCAL_EXP*LATENT/2, EXPS = VALUES/16;
struct job_list { int v[64]; };

template<bool New, bool Down, int T>
__global__ void __launch_bounds__(CYCLE_THREADS, 2)
walk(const uint8_t * values, const uint8_t * exps, cycle_activations * b, const job_list * lists,
     int first, int n, qz_barrier_state * bar, uint64_t * ticks) {
    qz_grid_barrier(bar, 1);
    const bool root = !threadIdx.x && !blockIdx.x;
    if (root) ticks[0] = __builtin_amdgcn_s_memrealtime();
    for (int i = 0; i < n; ++i) {
        const int k = first+i;
        const mx_matrix w{values+(k%LAYERS)*VALUES, exps+(k%LAYERS)*EXPS, 0, 0};
        if constexpr (New) cycle_expert<Down,T>(w, b, lists[k].v);
        else old_expert<Down,4,T>(w, b, lists[k].v);
        qz_grid_barrier(bar, i+2);
    }
    if (root) ticks[1] = __builtin_amdgcn_s_memrealtime();
}

__global__ void fill(uint32_t * values, uint8_t * exps, size_t n) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i < n; i += size_t(gridDim.x)*blockDim.x) {
        uint32_t x = uint32_t(i)*2654435761u ^ uint32_t(i>>32);
        x ^= x>>15; x *= 0x2c1b3c6du; x ^= x>>12; x *= 0x297a2d39u; x ^= x>>15;
        values[i] = x;
        // The model's range is 61..126.
        if (i%4 == 0) exps[i/4] = 61+(x>>8)%66;
    }
}
} // namespace

int main() {
    uint8_t * values, * exps;
    cycle_activations * b;
    job_list * lists;
    qz_barrier_state * bar;
    uint64_t * ticks;
    ref_check(hipMalloc(&values, VALUES*LAYERS), "values");
    ref_check(hipMalloc(&exps, EXPS*LAYERS), "exponents");
    ref_check(hipMalloc(&b, 2*sizeof(*b)), "rows");
    ref_check(hipMalloc(&lists, LISTS*sizeof(*lists)), "jobs");
    ref_check(hipMalloc(&bar, sizeof(*bar)), "barrier");
    ref_check(hipMalloc(&ticks, 2*sizeof(*ticks)), "ticks");
    fill<<<240,256>>>((uint32_t *)values, exps, VALUES*LAYERS/4);

    srand(7);
    std::vector<char> input(2*sizeof(*b));
    auto * rows = (cycle_activations *)input.data();
    // Include the largest, smallest normal, smallest subnormal and zero half scales.
    const float edge[] = {65504.f, 0x1p-14f, 0x1p-24f, 0.f};
    auto random = [&](q8_input & x) {
        for (auto & v : x.values) v = int8_t(rand()%255-127);
        for (auto & s : x.scales) s = rand()%16 ? __half2float(__float2half_rn((1+rand()%1000)*1e-5f)) : edge[rand()%4];
    };
    for (int t = 0; t < 2; ++t) {
        random(rows[t].input);
        for (int r = 0; r < USED; ++r) {
            random(rows[t].exp_input[r]);
            rows[t].ids[r] = (r*47+t*13)%NE;
        }
    }
    // Unions with 0 to 10 shared experts, in cycle_union's encoding.
    std::vector<job_list> jobs(LISTS);
    for (int l = 0; l < LISTS; ++l) {
        std::set<int> seen;
        auto pick = [&] { int e; do e = rand()%NE; while (!seen.insert(e).second); return e; };
        const int shared = l < USED+1 ? l : 2+rand()%6;
        int n = 0;
        for (int r = 0; r < USED; ++r) {
            const int rank = r*3%USED;  // which shared slot this expert takes, if any
            jobs[l].v[1+n++] = pick() | (r<<16) | ((rank < shared ? USED-rank : 0)<<24);
        }
        for (int r = 0; r < USED-shared; ++r) jobs[l].v[1+n++] = pick() | ((USED+r)<<16);
        jobs[l].v[0] = n;
    }
    ref_check(hipMemcpy(lists, jobs.data(), LISTS*sizeof(job_list), hipMemcpyHostToDevice), "jobs");

    hipDeviceProp_t prop;
    ref_check(hipGetDeviceProperties(&prop, 0), "device");
    const int blocks = 2*prop.multiProcessorCount;
    auto run = [&](auto kernel, int first, int n) {
        ref_check(hipMemset(bar, 0, sizeof(*bar)), "reset");
        kernel<<<blocks,CYCLE_THREADS>>>(values, exps, b, lists, first, n, bar, ticks);
        ref_check(hipDeviceSynchronize(), "walk");
        uint64_t t[2];
        ref_check(hipMemcpy(t, ticks, sizeof(t), hipMemcpyDeviceToHost), "ticks");
        return double(t[1]-t[0])*0.04/n;  // 25 MHz
    };
    int failures = 0;
    auto test = [&](const char * name, auto oracle, auto current) {
        int bad = 0;
        for (int l = 0; l < LISTS; ++l) {
            std::vector<char> out[2];
            for (int k = 0; k < 2; ++k) {
                ref_check(hipMemcpy(b, input.data(), input.size(), hipMemcpyHostToDevice), "input");
                if (k) run(current, l, 1); else run(oracle, l, 1);
                out[k].resize(input.size());
                ref_check(hipMemcpy(out[k].data(), b, input.size(), hipMemcpyDeviceToHost), "output");
            }
            bad += out[0] != out[1] || out[0] == input;
        }
        std::vector<double> a, c;
        for (int i = 0; i < 21; ++i) { a.push_back(run(oracle,0,LISTS)); c.push_back(run(current,0,LISTS)); }
        std::sort(a.begin(), a.end());
        std::sort(c.begin(), c.end());
        printf("%-9s oracle %6.2f us  current %6.2f us  %+.1f%%  %d/%d lists differ\n",
               name, a[10], c[10], 100*(c[10]/a[10]-1), bad, LISTS);
        failures += bad;
    };
    test("up x1",   walk<false,false,1>, walk<true,false,1>);
    test("down x1", walk<false,true,1>,  walk<true,true,1>);
    test("up x2",   walk<false,false,2>, walk<true,false,2>);
    test("down x2", walk<false,true,2>,  walk<true,true,2>);
    printf(failures ? "FAIL\n" : "PASS: byte-identical\n");
    return failures != 0;
}
