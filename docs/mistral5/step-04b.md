# Step 04b: fast dense prefill GEMM (Q8_0 × Q8 activations)

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.1. Depends on step 04a.

## Brief

### Goal
Every dense Q8_0 projection in prefill (GDP q/k/v/gate/beta/alpha/out, MQA q/k/v/o, indexer
projections, dense and shared FFN, latent down/up, router, head) runs as a fast int8 GEMM over
the chunk. The rest of the chunk still uses R1 kernels.

### Work in
The `mistral5` worktree: `m5_gemm.h` (new), `m5_prefill.h`, `m5_order.h`, R1's matvec and
quantizer, and the CPU replay (`tests/mistral5/r1_replay.*`, `cpu_tp2.*`).

### Reuse
- `quartz/kernels/pf_gemm.h` (int8 row tiles with per-32 scales) and `pf_gemm_sm.h`; qwen4's
  `qwen4_gemm.h` for the dispatch. Use them as they are if their order fits. If a change is
  needed, put it in `m5_gemm.h`, not in the shared header: the shared kernels must stay
  bit-identical for the other archs.
- The router is FP32 in llama.cpp (03b). Keep it FP32: a small GEMM of its own, or the R1
  kernel if it is not measurable.

### Decisions already taken
- Int8 class (plan, stage 4.1). The activation quantizer rounds as R1 does: FP16-rounded scale
  maxabs/127, round to nearest even using the original max, zero blocks give zeros.
- **The order follows the GEMM.** Write the fast kernel's accumulation order into `m5_order.h`
  (dense entry). R1's dense matvec and both CPU tools switch to it. Then fast = R1 bitwise, and
  R1 = CPU replay bitwise, both with the new order.
- No speed is traded for an order. If the fastest kernel has an order that the CPU replay cannot
  express, stop and report.

### Gate (each ≤ 5 min)
1. **Fast = R1:** for one chunk of qa0 and one 2,048-row chunk of the boundary prompt, every
   dense projection output is bit-identical between the fast GEMM and R1 (with the new order).
2. **R1 = CPU, after the order change:** block replay on qa0 (9 rows × 40 blocks + head) and
   `cpu_tp2` on qa0, both bit-identical.
3. **Speed:** prefill tokens/s at 2,048 rows, before and after, and the share of chunk time now
   in dense projections versus the R1 parts. The total stays far below target until 04e.
4. **Other archs:** if any shared file changed, the device ISA of the existing TUs is unchanged.

### Out of scope
GDP, attention, MoE and exchange kernels; decode.

### Rules
Same as 04a.

### Report back (append below)
The commits, the chosen kernel(s) and their order, the gate outputs with timings, and the
restore confirmation.

## Report

_(Codex appends here.)_
