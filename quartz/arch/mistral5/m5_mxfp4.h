// Routed prefill, included in namespace m5 after m5_gemm.h.
#pragma once
#pragma clang fp contract(off)

// One wave selects a token's ten winners and the first loser. Recompute
// each lane's best remaining candidate from its eight biased scores.
// The secondary key is the lower ID. Weights use the unbiased sigmoid.
__global__ void moe_route(activations * rows, const float * bias, float scale, router_ties * ties) {
    static_assert(order::cpu<order::router_sum> && NE == 8*WAVE);
    auto & b = rows[blockIdx.x];
    const int lane = threadIdx.x;
    __shared__ float prob[NE];
    float scores[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = lane + WAVE*j;
        prob[e] = 1.f / (1.f + ref_scalar_exp(-b.prob[e]));
        scores[j] = prob[e] + bias[e];
    }
    __syncthreads();
    double sum = 0;
    float last = INFINITY, raw = 0.f;
    for (int r = 0; r <= USED; ++r) {
        ref_choice best{-INFINITY, NE};
        #pragma unroll
        for (int j = 0; j < 8; ++j) best = better(best, {scores[j], lane + WAVE*j});
        for (int step = WAVE/2; step; step /= 2)
            best = better(best, {__shfl_xor(best.score, step, WAVE), __shfl_xor(best.id, step, WAVE)});
        if (!lane && ties && r && last == best.score)
            atomicAdd(r == USED ? &ties->cutoff : &ties->inside, 1);
        if (r == USED) break;
        last = best.score;
        const float p = prob[best.id];
        sum += p;
        if (lane == r) {
            b.ids[r] = best.id;
            raw = p;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (best.id == lane + WAVE*j) scores[j] = -INFINITY;
    }
    if (lane < USED) {
        const float weight = raw / fmaxf(float(sum), 0x1p-14f);
        b.norm_weight[lane] = weight;
        b.scaled_weight[lane] = weight * scale;
    }
}
