# Step 03b: reference path R1, part 2: MQA (dense), MoE, the remaining blocks, the head

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Depends on step 03a.

## Brief

### Goal
R1 runs the whole trunk (blocks 0–39) and the head on short prompts (≤ 2,048 positions,
dense attention), with greedy and forced continuations. Its logits agree with R0 under the
strict tolerance.

### Work in
The `mistral5` worktree: `m5_ref_kernels.h`, `m5_ref.h` and `scripts/mistral5_ref/r1_run.cpp`.
Local commits; never push.

### Reuse
llama.cpp `nemochonk.cpp` at `574eca8`:
- `build_mqa`: 16 Q heads (8 per card), 1 KV head, head dim 256, scale 1/√256. Note RoPE
  (base 10,000): confirm from llama.cpp whether and where it is applied.
- `build_moe`:
  - router logits from `routed` (the `ffn_pre_exp_norm` read); sigmoid gating (func 2) with
    `exp_probs_b` bias in score space (selection only); top 10 of 512; weights normalized and
    scaled by 3.16;
  - latent down (3,072 → 768); experts MXFP4 up (768 → 4,096, split in 2,048 per card) →
    clamp-relu² → down; weighted sum in router rank order; `ffn_routed_norm`; latent up;
  - plus the shared expert on `x`.
- The head: `hc_head_read`, `output_norm`, `output` with vocabulary halves; argmax merge (max,
  lower ID on ties).
- MXFP4 decode from the Low2 planes (step 02's layout), E8M0 → FP32 scale exactly as llama.cpp
  (keep the special handling of exponents 0 and 1).

### Decisions already taken
- K/V cache in **FP16**, written and read as FP16 (the planned fast path). The indexer keys are
  not needed yet.
- MoE in R1: the activation is quantized as llama.cpp's CPU path does for MXFP4 (check
  `ggml-cpu`: Q8 activation or FP32). If it differs from the planned fast path (Q8 activations,
  ordered MMQ), R1 follows **llama.cpp** now. Write the difference down; phase B decides how
  the fast path matches it.
- Expert sum order: the 10 weighted FMAs in router rank order, then the cross-card sum.

### GPUs
Same protocol: stop `nemochonk-hold`, always restore and confirm at the end, 110 W.

### Gate (each ≤ 5 min)
1. **qa0, qa1, code** with their forced IDs: `r0_compare.py` strict gate on these three prompts.
   Median logit cosine ≥ 0.99995; argmax equal except where the R0 top-2 gap < 0.1. Report every
   per-layer readout and its first drift. Router top-10 overlap and weight cosine are reported.
2. **Both cards agree** on the replicated readouts and on the merged argmax.
3. **Speed** of R1, whole model, tokens/s.

### Out of scope
The indexer and sparse attention (03c), positions above 2,048, MTP and the fast path.

### Report back (append below)
The commits, the gate output with timings, the MoE activation precision llama.cpp uses and
what R1 does, RoPE findings, and the `nemochonk-hold` restore confirmation.

## Report

_(Codex appends here.)_
