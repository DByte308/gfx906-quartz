# Step 04e: fast routed MoE prefill (Low2 MXFP4, ordered MMQ)

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.4. Depends on step 04d.

## Brief

### Goal
The 28 MoE layers run the whole chunk on the GPU:
- router top-10 selection;
- a GPU sort of the assignments by expert;
- the latent (768) quantized once per token;
- the expert up projections, clamp-relu², quantized for down, then the down projections, all on
  the Low2 planes from step 02;
- the weighted sum in router rank order, `ffn_routed_norm`, latent up (split, 04b) and the shared
  expert.

### First: define the router's tie-break (a bug fix, before any MoE kernel)
Step 04d hit R1's router tie guard: equal biased scores at the top-10 cutoff (layer 18 at 2,045
rows; layer 4 at 32K). Routing currently has no defined order for ties, so R1 stops.
- Find what llama.cpp does: `ggml_top_k` / argsort in `ggml-cpu` at `574eca8`. Is its order on
  equal keys defined and deterministic, and which expert wins?
- If it is deterministic, R1, the fast path and both CPU tools follow it exactly. If it is not
  (an unstable sort), use **lower expert ID wins** everywhere and document that this is our
  rule, not llama.cpp's.
- Replace the guard's abort with that rule. Keep a counter of ties seen, for the report.
- **Gate:** a constructed router input with ties at the cutoff and inside the top 10 gives the
  same IDs and weights in R1, the fast kernel and the CPU tool. The 2,045-row boundary run and
  the 32K timing run from 04d now complete.

### Work in
The `mistral5` worktree: `m5_mxfp4.h` (new), `m5_prefill.h`, `m5_order.h`, R1, and the CPU tools.

### Reuse
SYNC's kernels in `/home/iacopo/projects/mxfp4-mi50` (port them; don't include lab files):
- the GPU sort and Q8 pack: `nemo/route_ag/kernels.h`;
- the shared quantization and fused down packing: `nemo/route/packed.h` (`once`, `expand`,
  `act4`);
- the planner and dispatch: `nemo/route/pipeline.h`;
- the MMQ kernels and schedules: `kernels.h`, `schedule.h`, `mmq.hip`;
- Low2 decode: `nemo/encoding/code.h`, `nemo/encoding/pin.inc`.

SYNC's measured gains at 4,096 rows (whole experts per card): grouping 43.8 → 35.9 ms, fused
activation 34.5, shared quantization and vector packing 31.4, paired MMQ tiles 25.2 ms.

### Decisions already taken
- **Ordered MMQ for every expert load, in prefill** (Claude, autonomous):
  - Mixed MMVQ/MMQ dispatch picks the reduction order from the per-expert load, which depends on
    how the prompt is chunked. That would break 04a's chunk-boundary invariance.
  - SYNC measured ordered MMQ at least as fast at 4,096 (24.99 vs 25.30 ms contiguous).
  - Mixed dispatch stays a decode-side tool (stage 5), where one row per step makes it a fixed
    choice.
- **TP shapes:** every expert is split across the cards, so per card up is 2,048 × 768 and down
  768 × 2,048. Retune the MMQ schedules for these shapes; SYNC measured whole-expert shapes.
- The expert sum is the 10 weighted contributions in router rank order on each card, then the
  cross-card sum (R1's order). If a faster order is measured, R1 and the tools adopt it as
  usual.
- The activation quantizer rounds as R1 does: FP16 scale, RNE with the original max. The lab's
  `pipeline.h` uses `roundf` (ties away from zero). Do not copy that.
- MoE batches larger than the 2,048-row chunk (SYNC's 16K candidate) are a later decision
  (SYNC P1). Out of scope here.

### Gate (each ≤ 5 min)
1. **Fast = R1:** qa0 and one 2,048-row boundary chunk: every MoE layer's selected IDs, weights,
   latent and output bit-identical.
2. **R1 = CPU:** block replay on qa0 and `cpu_tp2` on qa0, bit for bit.
3. **Chunk invariance:** the 7-row chunk test from 04a still passes.
4. **Speed:** MoE time per 2,048-row chunk and whole-chunk prefill tokens/s at 2,048 and 4,096.
   Reference points: the lab's full model reached 1,289 tok/s at 2,048 after P0; that bar is
   gated in 04f.

### Out of scope
The exchange kernels (04f), decode dispatch, MoE batches > 2,048, expert placement.

### Rules
GPU use: the MI50s are free (no `nemochonk-hold` any more). Use them when needed, leave them
empty after; restore nothing. Load the model once per step and run all GPU gates in that process.
110 W. Exchange rule. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the dispatch, tiles and schedules with numbers, the gate outputs with timings, and
the restore confirmation.

## Report

_(Codex appends here.)_
