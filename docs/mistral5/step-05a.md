# Step 05a: decode megakernel, correct first

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 5. Depends on step 04f.

## Brief

### Goal
Greedy decode runs as **one persistent megakernel per card per token**, the way the other models
decode (`qwen4_cycle.h`, `qwen35_cycle.hip`). All 40 blocks and the head run inside one launch,
with phases separated by grid barriers, and the cross-card sums go through inboxes in the same
kernel. This step is about correctness and structure. Speed is step 05b.

### Work in
The `mistral5` worktree: `m5_cycle.h` (new), `m5_engine.h`, `m5_model.cpp` (decode after
prefill), `m5_order.h`, R1, and the CPU tools.

### Reuse
- **Structure:** qwen4's `qwen4_cycle.h`. Per-card persistent grid sized to stay fully resident;
  a grid barrier between phases; reads and writes through hoisted per-row pointers. Note
  qwen4's lessons from the batching work: hoist row pointers into LDS, and keep
  `-fno-strict-aliasing` on.
- **Exchange inside the kernel:** `quartz/kernels/xchg.h` (inbox writes, local flag polls, writes
  only), following the plan's exchange rule.
- **In-process check mode:** like qwen4's `QZ_Q4_MSCHK`, add `QZ_M5_MSCHK=1`. It runs R1 for the
  same token alongside the megakernel and compares every block's output and state bit for bit,
  stopping at the first difference.
- **Phase order and fusions:** PR #48's `nc_cycle.h` (`refs/pr/48`) as a design reference only.

### Decisions already taken
- **Orders per path.** Decode has one row per step, so its kernels choose their own fastest order
  (lane trees for GEMV, and so on). `m5_order.h` gets separate **decode** entries next to the
  prefill entries. R1 decode and the CPU tools follow the decode entries. In this step, start
  with simple in-kernel versions and pick the orders that 05b's fast kernels will keep, where
  that is already known (SYNC's GEMV lane trees). Changing an order later is allowed, as always.
- GDP decode is the sequential recurrence (one token, 3 Householder steps). MQA decode is dense up
  to 2,048, then indexer + deterministic radix select + sparse attention, as in prefill. The
  router tie rule is lower expert ID wins.
- **Decode continues from the fast prefill's state.** The prefill → decode switch is part of the
  gate.
- MoE in this step: any correct in-kernel form. Rank dispatch and MMVQ come in 05b.

### Gate (each ≤ 5 min; load the model once and run all gates in one process)
1. **Bitwise vs R1** with `QZ_M5_MSCHK=1`:
   - qa0, qa1 and code: prompt plus 32 greedy steps;
   - the boundary prompt: decode across 2,048 → 2,060 (dense to sparse);
   - every block's output, the states and the logits bit-identical, with the same IDs.
2. **R1 = CPU (decode orders):** `cpu_tp2` on qa0 for its decode steps, and block replay on
   two decode rows, bit for bit.
3. **No host loop per block:** one launch per card per token (count the launches).
4. **Speed, for the record:** steps/s on the short code prompt.

### Out of scope
Speed tuning (05b), MTP, sampling, batching, the page pool.

### Rules
GPU use: the MI50s are free; use them when needed and leave them empty after. Exchange rule;
writes only across the link. Local commits only, no attribution lines, every test under
5 minutes.

### Report back (append below)
The commits, the phase layout of the megakernel (phases and barriers per block), the decode
orders chosen, the gate outputs with timings, and the launch count.

## Report

_(Codex appends here.)_
