# Step 03c: reference path R1, part 3: indexer and sparse attention; end of phase A

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Depends on step 03b2. This step ends phase A, so it also runs the phase's general check.

## Brief

### Goal
R1 computes the indexer keys for every position and switches to sparse attention when the
context exceeds 2,048. The top-k selection is **deterministic**. The full R0 set passes.

### Work in
The `mistral5` worktree: `m5_ref_kernels.h`, `m5_ref.h`, and the driver. Local commits; never
push.

### Reuse
- llama.cpp `build_indexer_mask`:
  - indexer key: `indexer_attn_k` → LayerNorm (with bias) → cache, every position;
  - query: `indexer_q_norm` (LayerNorm with bias) → `indexer_attn_q_b`;
  - head weights `indexer_proj · x / √(128·4)`; lightning-indexer scores; top 2,048; mask.
  - Dense when the cache holds ≤ 2,048 positions.
- Deterministic selection: P0's radix select (`mxfp4-mi50/nemo/p0/select.hip`, `radix.inc`):
  four byte histograms on the signed-float key, strict winners first and then ties, both by
  ascending position. In R1 a simple version is fine, as long as it gives that exact order.

### Decisions already taken
- Indexer keys in FP16, like K/V.
- The selection order is fixed (ascending position for winners and for ties) and is the only
  path. No atomics in the selection.

### GPUs
Same protocol: stop `nemochonk-hold`, always restore and confirm at the end, 110 W.

### Gate (each ≤ 5 min)
1. **boundary** (2,046 → 2,054 decisions): argmax equal to R0 except near-ties;
   `indexer_top_k` overlap at 2,050 reported, target ≥ 99.98% (P0's lab value).
2. **Block replay** (from step 03b2) extended to the indexer and sparse attention: on the
   boundary rows past 2,048, the replayed indexer scores, the selected indices (same order) and
   the block outputs are bit-identical to R1.
3. **Phase A general check (end of phase, ≤ 5 min):** `r0_compare.py --gate tp2` on all four
   prompts, all 62 decisions, passes.
4. **Determinism:** the boundary run twice gives byte-identical taps and selected indices.

### Out of scope
Fast kernels (phase B), MTP, and long prompts beyond the boundary set.

### Report back (append below)
The commits, the gate output with timings, R1's speed at 2,050 positions, and the
`nemochonk-hold` restore confirmation. Then phase A is closed.

## Report

_(Codex appends here.)_
