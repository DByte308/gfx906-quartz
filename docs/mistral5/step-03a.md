# Step 03a: reference path R1, part 1: embedding, hyper-connections, GDP, dense FFN

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Depends on step 02. Stage 3 is split into 03a (blocks 0–2), 03b (MQA dense + MoE + head) and
03c (sparse indexer).

## Brief

### Goal
The start of **R1**, our reference forward pass: one token at a time, on both cards, with
plain kernels whose arithmetic order is written down. It runs blocks 0, 1 and 2 (GDP mixers,
dense FFN at 0 and 1, no FFN at 2) and writes the R0 readouts for them.

### Work in
The `mistral5` worktree only. Local commits; never push.
- `quartz/arch/mistral5/m5_ref_kernels.h`: plain kernels. One thread block per output row or
  head. No LDS tricks, no fusion, FP32 accumulation in a fixed order. Document that order in a
  comment above each kernel, because the fast kernels of phase B must reproduce it bit for bit.
- `quartz/arch/mistral5/m5_ref.h`: the R1 driver: state, the per-token chain, the cross-card
  sums, and the tap writer (`QZ_M5_TAP=<dir>`, format from `tests/mistral5/README.md`).
- `scripts/mistral5_ref/r1_run.cpp`: the driver program. It reads a prompt `.i32`, optionally a
  `.force` file, and writes the taps (pattern: `scripts/qwen4_ref/m2_run.cpp`).
- `qz_create` still stops after loading. R1 is reached only through the driver.

### Reuse
- The semantics are llama.cpp's `src/models/nemochonk.cpp` at `574eca8`, the R0 source:
  - `build_trunk`: 3 hyper-connection streams. Each `read` is a matmul over the streams
    followed by RMS norm; each `write` sets streams = mix·streams + w·update.
  - `build_gdp`: q/k/v projections, causal conv (kernel 4) with SiLU, L2-normed q and k, a
    gated delta product with **3 Householder steps per token** (hard-coded in llama.cpp, not in
    the GGUF), beta = sigmoid, g = softplus(alpha + dt_b)·a, `ssm_decay_min` clamp if < 0, then
    output gate SiLU(wg·x), per-head RMS norm, `ssm_norm`, wo.
  - Dense FFN: up → `relu(16·tanh(x/16))²` → down.
- The structure of qwen4's M2 bring-up: `quartz/arch/qwen4/qwen4_ref.h`, `qwen4_ref_kernels.h`.
  Replicated steps run on both cards with the same inputs; split outputs are summed through a
  peer copy in a fixed order (card 0 + card 1).
- PR #48's `nc_kernels.h` and `nc_engine.h` as a cross-check only, not as code to copy.

### Decisions already taken
- **R1 is the bitwise anchor for phase B.** Readability and a fixed order beat speed. It still
  has to run fast enough for the gates (at least about 10 tokens/s by 03c). Report its speed.
- Embedding: Q8_0 row from host memory, dequantized to FP32 (scale × int8), as llama.cpp does.
- Cross-card sums: FP32, card 0 + card 1, on both cards, with identical results on both.
- The recurrent state and conv history stay FP32.

### GPUs
Stop `nemochonk-hold` before GPU tests. At the end of the step, always restore it with
`bash build/nemo/model/restore.sh`, run from `/home/iacopo/projects/mxfp4-mi50`, and confirm it
reports loaded. Both cards at 110 W.

### Gate (each ≤ 5 min)
1. **qa0** run through blocks 0–2 (prompt + forced IDs). `r0_compare.py` on the taps for
   `attn_norm-{0,1,2}`, `conv_input-{0,1,2}`, `new_state-{0,1,2}`, `l_out-{0,1,2}` at the traced
   rows. Every cosine must be ≥ 0.99999. `attn_norm-0` must reach ≥ 0.9999999, because the
   embeddings now match llama.cpp.
2. **Both cards agree:** the replicated readouts (`l_out`, the streams) are byte-identical on
   card 0 and card 1.
3. **Repeatable:** two runs give byte-identical taps.
4. **Speed:** tokens/s of the 3-block chain, for the record.

### Out of scope
MQA, MoE, the head, the indexer, MTP and performance work. No fast kernels.

### Report back (append below)
The commits, the arithmetic order chosen per kernel (one line each), the gate output with
timings, any place where llama.cpp's semantics were unclear and how you resolved it, and the
`nemochonk-hold` restore confirmation.

## Report

_(Codex appends here.)_
