# Step 04c: fast GDP prefill: chunked delta-product scan

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.2. Depends on step 04b.

## Brief

### Goal
The 32 GDP mixers process a prefill chunk in parallel over tokens: the conv over the chunk, then
a chunkwise (WY-style) delta-product scan with 3 Householder steps per token, then the output
gate, the per-head RMS norm and `ssm_norm`. The dense projections around them are 04b's GEMMs.

### The arithmetic question this step must settle
llama.cpp's recurrence is sequential: one token, then its 3 Householder updates, then the next
token. A chunkwise scan is the same mathematics with a different rounding. Under the plan's rule
("the order follows speed"), R1 adopts the chunk algorithm and the CPU replay emulates it. The
replay then shows that our chunk code is exactly what we say it is. A second check is needed to
show that the chunk algorithm equals the recurrence: compare R1-chunk with R1-sequential
numerically.

Decode (one token per step, stage 5) stays sequential. A prompt that is prefilled and the same
prompt decoded token by token will therefore differ in the last bits. That is expected; the
prefix cache must restore from states made the same way it will continue.

### Work in
The `mistral5` worktree: `m5_gdp.h` (new), `m5_prefill.h`, `m5_order.h`, R1 (adds a chunk mode
for GDP selected by `m5_order.h`), and the CPU replay and `cpu_tp2`.

### Reuse
- PR #48's `k_nc_gdp_wy_prep16` and its scan (`nc_kernels.h` from line ~2205, `refs/pr/48`):
  16-token chunks give 48 Householder steps per chunk. Read it as a design reference, not code to
  copy.
- SYNC's candidates for the GDP token count: 512, 1,024, 2,048, 4,096 (layer batch sizes).

### Decisions already taken
- **Precision stays FP32** for the state, the WY factors and the scan accumulations. PR #48 keeps
  keys and WQT in FP16 (`__half2`). That is a semantic change, not an order. Do not adopt it in
  this step. If FP16 operands give a large measured speed-up, report the number as a proposal
  with its state and logit drift; the maintainer decides.
- The sub-chunk size (16 or another) is chosen by measurement, and recorded with its numbers.
- Conv history and the final state hand over between chunks exactly. The 04a chunk-boundary
  test still applies.

### Gate (each ≤ 5 min)
1. **Fast = R1 (chunk mode):** on qa0 and one 2,048-row chunk of the boundary prompt, every GDP
   block's output and final state are bit-identical.
2. **R1 = CPU, chunk mode:** block replay of all 32 GDP blocks on qa0, bit-identical.
3. **Chunk equals recurrence:** R1-chunk against R1-sequential on the 2,046-token boundary
   prefix: report the cosine and max relative error of every GDP block's final state and of the
   last row's logits. Gate on state cosine ≥ 0.99999 per block, and the same argmax.
4. **Speed:** GDP time per 2,048-row chunk before and after, and whole-chunk prefill tokens/s.

### Out of scope
Attention, MoE, exchange kernels; decode; FP16 operands (proposal only).

### Rules
GPU protocol as before: stop `nemochonk-hold`, wait for VRAM to clear, always restore with
`bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50` and confirm loaded.
110 W. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the chunk algorithm and sub-chunk size with numbers, the gate outputs with timings,
any FP16 proposal with its numbers, and the restore confirmation.

## Report

_(Codex appends here.)_
