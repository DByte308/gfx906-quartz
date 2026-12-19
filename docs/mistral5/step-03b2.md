# Step 03b2: block replay, the exact check of R1 against llama.cpp

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Follows step 03b, whose report showed every kernel is bit-exact against llama.cpp's CPU code,
but that the TP2 split sums move the whole-model logits to 0.99985 cosine. The maintainer
replaced the 0.99995 target with the check below.

## Brief

### Goal
Prove, block by block, that R1 computes exactly what llama.cpp computes, given the same inputs
and the TP2 split order. Then close 03b with the new end-to-end criteria.

### Work in
The `mistral5` worktree. Local commits; never push.
- `tests/mistral5/r1_replay.*` (new; C++ against the P0 `libllama`/`libggml-cpu` at
  `574eca8`, or Python driving it). It recomputes a block from R1's dumped inputs, using
  llama.cpp's CPU primitives (`quantize_row_q8_0`, the Q8_0 and MXFP4 vec-dots, its RMS norm,
  exp/tanh forms, conv, delta-product update, attention dot and softmax), in the order of
  `nemochonk.cpp`'s graph. The only change from llama.cpp is in the contractions that TP2
  splits: two half-range dots, summed card 0 + card 1, as R1 does. Keep that emulation in one
  clearly marked place.
- R1 taps (`m5_ref.h`): add what a replay needs per traced row and block: the incoming
  streams, the recurrent state and conv history before the block, and for MQA blocks that
  layer's FP16 K/V rows up to the current position.
- `tests/mistral5/r0_compare.py`: add `--gate tp2` (median logit cosine ≥ 0.9998, argmax equal
  except R0 top-2 gap < 0.1). Keep the strict profile as it is.

### Decisions already taken
- Exactness means bitwise equality of every block output (streams, state, conv history) on
  every traced row. No tolerance.
- The replay is built from llama.cpp's own primitives and graph order, not from R1's code, so
  that it is an independent check.

### GPUs
Only for regenerating R1 taps: same protocol (stop `nemochonk-hold`, wait for VRAM to clear,
always restore with `bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50`,
confirm loaded). 110 W.

### Gate (each ≤ 5 min)
1. **Block replay:** qa0, qa1 and code, all 9 traced rows × blocks 0–39 (GDP, MQA, dense, MoE,
   none) plus the head. Every output must be bit-identical to R1. Report the count and the time.
2. **The replay can fail:** flip one emulated split back to a whole-width dot, and the replay
   must then differ from R1 at that block (as the 03b diagnosis saw at block 0).
3. **End to end:** `r0_compare.py --gate tp2` on qa0, qa1 and code passes (03b's numbers already
   meet it: 0.99985, 53/53).

### Out of scope
The indexer and sparse attention (03c extends the replay to them), MTP and fast kernels.

### Report back (append below)
The commits, the replay counts and time, the deliberate-failure check, the `--gate tp2` output,
and the `nemochonk-hold` restore confirmation.

## Report

_(Codex appends here.)_
