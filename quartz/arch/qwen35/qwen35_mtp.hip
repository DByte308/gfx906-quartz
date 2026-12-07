#pragma once

// MTP draft pass, run right after qz_cycle with no host sync. Catches up over the
// accepted rows, then drafts the next cycle's tokens into ctl[3..].
template <int N> __device__ __forceinline__ void qz_mtp_catchup(
        qz_barrier_state * bst, int & kb, qz_trunk_args & A, int bonus, const int * ptab, unsigned int & xs) {
    int ptk[N];
    #pragma unroll
    for (int t = 0; t < N; t++) ptk[t] = t < N - 1 ? A.toks[t + 1] : bonus;
    qz_mtp_pass<N, true>(bst, kb, A, A.mtp, ptab, A.pos + 1, ptk, A.h_nextn, QZ_D, N - 1, &A.ctl[3], 0, xs);
}

template <int T>
__global__ void __launch_bounds__(512)
qz_mtp(qz_barrier_state * bst, qz_trunk_args A, const int * ptab) {
    int kb = (int) __hip_atomic_load(&bst->gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    unsigned int xs = 0;
    xs = __hip_atomic_load(A.xseq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const int n_acc = A.ctl[0];
    const int bonus = A.ctl[1];
    if (A.pos == 0) {
        int pzt[T];
        #pragma unroll
        for (int t = 0; t < T; t++) pzt[t] = A.toks[0];
        qz_mtp_pass<T, false>(bst, kb, A, A.mtp, ptab, 0, pzt, nullptr, 0, 0, nullptr, 0, xs);
    }
    // catch-up over the accepted prefix only; n_acc comes from ctl[0] and is uniform
    if (n_acc == 1)      qz_mtp_catchup<1>(bst, kb, A, bonus, ptab, xs);
    else if (n_acc == 2) qz_mtp_catchup<2>(bst, kb, A, bonus, ptab, xs);
    else if (n_acc == 3) { if constexpr (T >= 3) qz_mtp_catchup<3>(bst, kb, A, bonus, ptab, xs); }
    else                 { if constexpr (T >= 4) qz_mtp_catchup<4>(bst, kb, A, bonus, ptab, xs); }
    int hrow = n_acc - 1;            // hidden row feeding the draft chain
    int tn = T;                      // rows in the next cycle
    if (A.mtp_t > 0 && A.mtp_t < T) tn = A.mtp_t;
    else if (A.mtp_t < 0) {          // -(Tc + 8 * slack)
        const int tc = (-A.mtp_t) & 7, slack = (-A.mtp_t) >> 3;
        tn = n_acc >= tc - slack ? T : T - 1;
    }
    if (A.mtp_t != 0 && blockIdx.x == 0 && threadIdx.x == 0) A.ctl[7] = tn;   // ctl holds 8 ints
    for (int i = 1; i <= tn - 2; i++) {
        qz_grid_barrier(bst, ++kb);   // d_i is stored by the last pass's argmax,
                                      // behind that pass's final barrier
        const int pdt[1] = { A.ctl[2 + i] };
        qz_mtp_pass<1, true>(bst, kb, A, A.mtp, ptab, A.pos + n_acc + i, pdt,
                             A.mtp_h + (size_t) hrow * QZ_D, 0, 0, &A.ctl[2 + i + 1], i, xs);
        hrow = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *A.xseq = xs;
}
