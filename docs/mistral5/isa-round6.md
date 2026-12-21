# Mistral5 round 6: Qwen4's correctness contract, then the fast decode it allows

For Antigravity, worktree `gfx906-quartz-agy`, branch `mistral5-decode`. First fast-forward it to local
`main` (`git merge --ff-only main`). Background: [decode-profile-16k.md](decode-profile-16k.md), the round 5
report in [isa-round5.md](isa-round5.md), and Qwen4's decode in `quartz/arch/qwen4/qwen4_cycle.h`.

## The contract changes (maintainer's decision, 2026-12-21)

Until now, Mistral5 decode had to equal R1, and R1 had to equal llama.cpp's CPU arithmetic bit for bit.
That forces serial FP64 sums on one block and the two-pass CPU softmax. From now on Mistral5 follows
**Qwen4's contract**.

**Still bit-exact (unchanged gates):**
- MTP on = MTP off: each verify row equals the one-token decode step bit for bit, and greedy output is
  identical.
- Host = P2P.
- Runs are deterministic: same tokens, same bits, every run.
- Seeded keyed sampling gives the same tokens with and without drafts.
- Prefix-cache resume equals recompute. The last-slot and capacity tests still pass.
- Batch = solo, once batching exists.

So no reduction order may depend on:
- the row count T;
- the grid size;
- block arrival order: no floating-point atomics, and combines in a fixed order;
- anything but the position and the model shape.

TP4 may differ from TP2 at near-ties, as before.

**Dropped:**
- R1 = llama.cpp CPU, bit for bit, end to end.
- The block replay against llama.cpp primitives, for the operations that change.

**Allowed now, as in Qwen4's decode:**
- any fixed reduction order;
- FP32 instead of FP64 sums;
- FP16 `v_dot2_f32_f16` dot products in attention and the indexer;
- one-pass (online) softmax with `v_exp_f32`, and FP16 probabilities;
- attention split across blocks, with a fixed-order combine.

**Not allowed this round:**
- weights, KV cache or exchange data in lower precision (exchanges stay FP32, ascending rank);
- changes to the sampler;
- changes to MoE expert selection beyond what follows from the new arithmetic.

**R1 stays the oracle where it can:**
- Where an operation only changes order, R1 adopts the new order and stays bit-exact.
- Where precision changes (FP16 dots, hardware `exp`), R1 keeps its arithmetic, and
  `QZ_M5_MSCHK` / the tap gate switch to per-tap error bounds for those taps.
- Write the bound next to each tap, and record each new order in `m5_order.h` as a new kind.

**New quality gate (replaces "= llama.cpp" as the proof of correctness):**
- The reference is the current `main` build (`4bfa5e4`). It is bit-equal to llama.cpp CPU with TP2
  split sums, so it stands in for llama.cpp at GPU speed. A frozen copy is at
  `/home/iacopo/projects/gfx906-quartz/build/bin/libquartz-ref-4bfa5e4.so` (untracked; read it, don't rebuild over it).
- Measure on fixed text from the repo's docs, as in the gate corpus. Teacher-forced: prefill to L,
  then decode the reference text token by token, forcing each token, and dump the logits at every
  step. Do this at L = 2,048 / 16,384 / 54,000, with 256 forced steps each, MTP off.
- Report:
  - mean and p99 KL(reference ‖ new) over the full vocabulary;
  - top-1 agreement;
  - perplexity of both builds on the forced tokens;
  - router expert-pick agreement;
  - indexer top-2,048 overlap, per layer and position: mean and minimum.
- **Pass:**
  - mean KL ≤ 1e-3, p99 KL ≤ 1e-2;
  - top-1 agreement ≥ 99%;
  - perplexity within 0.2% of the reference;
  - mean indexer overlap ≥ 99.5%.

  Report any miss before going on. If one change costs most of the budget, say which.
- Under 5 minutes per length. The reference dump can be computed once and saved.

## Work, in this order

### 0. Quality tooling, before any arithmetic change
Add `tests/mistral5/quality.py`, with any small library hook it needs (a logit dump during forced
decode, and the router/indexer picks). It must run the gate above against the frozen reference.

First run it on `main` against itself: KL 0, agreement 100%. Commit this alone.

### 1. Parallel norms and RMS everywhere
Replace every serial FP64 sum with a fixed-order parallel tree, in FP32 like Qwen4's `cy_bsum` or in
FP64 if that's free. That covers:
- `norm()`, `rms()`, `hc_read_row`;
- the latent and route RMS;
- the GDP norms;
- what's left of `layer_norm`.

Do it in the cycle, the verify and the draft, with the same tree in all three. Remove the grid
barriers that only existed to finish a serial sum. R1 adopts the same trees, so the taps stay
bit-exact. Gate, then report per-phase verify and cycle at 16K.

### 2. Qwen4-style attention (sparse 2,048 and dense below 2,048)
Port the structure **and** the arithmetic of `cy_fl_flash_t`:
- FP16 `v_dot2` QK, with the query broadcast from SGPRs or LDS;
- K/V tiles in XOR-swizzled LDS, with the next tile prefetched;
- online softmax with `exp2` and FP16 probabilities;
- V through `v_dot2`;
- a split over blocks, with a fixed-order combine.

For the sparse case, the tiles run over the selected positions in ascending order. Both verify rows
come from one pass. **The split count and the order must not depend on T**, so that a verify row
equals the decode step. The one-token cycle and the draft use the same function. Gate, and report
MQA at 4K / 16K / 54K for the cycle and the verify.

### 3. Indexer scoring in FP16 or INT8
Score with `v_dot2_f32_f16` (or `v_dot4_i32_i8` if the index keys quantize well), in a fixed order.
Selection and the tie rule are unchanged: the lower position wins. Report the top-2,048 overlap
separately for this change.

### 4. Fewer grid barriers
With free reduction orders, fuse phases that only needed a barrier to serialize a sum. Report the
barrier count per verify round (932 now) and the release time.

## Rules
- The bit-exact gates above stay bit-exact. Every arithmetic change passes the quality gate,
  with its numbers in the commit message.
- **GPU use:**
  - Before each run, check both MI50s are idle, and run under `flock /tmp/quartz-gpu.lock`.
  - Keep the 178 W cap. Leave both cards empty.
- Every test under 5 minutes. Run `tests/mistral5/spill_check.py` before every commit.
- Local commits only, no attribution lines. One commit per item.

## Report back
Append to this file. For each item give:
- what changed;
- the bit-exact checks;
- the quality-gate table;
- the verify per-phase table at 16K, before and after;
- decode tok/s at 29 / 4,200 / 16,384 / 54K, MTP off and on, greedy and sampled.
