// Shared by the standalone prefill scan and selection checks. They
// supply their own shuffled K cache, so only run the query part of dsa_store.
#pragma once

__global__ void pack_test_queries(activations * rows) {
    dsa_pack_query(rows[blockIdx.x], threadIdx.x);
}

static void index_inputs(activations * rows, int count, std::mt19937 & rng,
                         std::normal_distribution<float> & normal) {
    for (int t = 0; t < count; ++t) {
        float q[IDX_HEADS*IDX_DIM], w[IDX_HEADS];
        for (auto & x : q) x = normal(rng)*3.f;
        for (auto & x : w) x = normal(rng);
        HIP(hipMemcpy(rows[t].index_query, q, sizeof(q), hipMemcpyHostToDevice));
        HIP(hipMemcpy(rows[t].index_weight, w, sizeof(w), hipMemcpyHostToDevice));
    }
    pack_test_queries<<<count, HD>>>(rows);
    HIP(hipGetLastError());
}
