# Step 07a: MTP draft and verify, correct first

Phase C, stage 7. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 7. Depends on step 06d.

## Brief

### Goal
Greedy decode with MTP: the NextN block (`blk.40`) drafts one token per round, the target
verifies two rows in one megakernel launch, and the emitted IDs are **identical to MTP off**.
Correct and structured as qwen4 does it. Speed is 07b.

### Decided
- **NextN input follows llama.cpp** (maintainer): the final hidden RMS-normalized (`hnorm`),
  the token embedding normalized (`enorm`), joined by `eh_proj`, then the block, starting from a
  zero recurrent state as llama.cpp does. Read llama.cpp at `574eca8` for the exact graph
  (which hidden: before or after the HC output, which norm weights, the K/V positions the
  NextN attention uses) and follow it.
- **1 draft per round** as the default (the lab's winner). Verify rows: 2 (current + draft).
  Keep 3–4 rows possible in the structure; 07b measures them.
- **Decode structure as the other models:** qwen4's persistent MTP launch and the fused MTP +
  verify pair (`qwen4_cycle.h`: `qz_mtp`, `q4_verify`, its mailbox layout). HIP graphs only for
  wide verify rounds, if 07b needs more rows.
- **Rollback exact:** on a rejected draft, the GDP recurrent state and conv history, the K/V
  rows and index keys written for the rejected row, and the MTP's own state go back to exactly
  what they would be had the draft never been verified. The page table and prefix snapshots too.
- **Orders:** the MTP block's contractions get decode entries in `m5_order.h` (one row); the
  2-row verify uses the decode orders row by row, so a verified row equals a decoded row
  bitwise. R1 and the CPU tools follow.
- The `mtp_hidden` blob slot from 06b gets filled; prefix restore and park/resume carry it.

### R1 and CPU
- R1 gets the NextN block (token at a time).
- `r1_replay --mtp`: the NextN block recomputed with llama.cpp primitives in llama.cpp's graph
  order, TP2 split emulated, bitwise equal to R1.
- R0 report: teacher-forced draft agreement on the P0 set against llama.cpp's own MTP (the lab
  measured 43/58). Report only.

### Gates (each ≤ 5 min; one process; `QZ_M5_MTP=1`)
1. **Same output as MTP off:** qa0, qa1, code (32 steps) and the boundary prompt across
   2,048 → 2,060: identical IDs and identical final logits per emitted token.
2. **Verify rows = decode rows:** with `QZ_M5_MSCHK=1`, each verified row's blocks bitwise equal
   to R1 decoding that token.
3. **NextN = R1 = CPU:** the MTP block's hidden and draft logits bitwise vs R1 and the replay, on
   8 rounds.
4. **Rollback:** a forced-reject run (every draft rejected) and a forced-accept run give the
   same IDs, states and K/V as MTP off at every step.
5. **Session:** prefix restore and park/resume once with MTP on, exact.
6. **Speed, for the record:** steps/s and acceptance on the short code prompt.

### Out of scope
Speed tuning (07b), sampling with drafts (later, core's `spec_accept.h` is there), batching.

### Rules
GPU: check both MI50s are idle first (`rocm-smi --showuse --showpids`); Antigravity may resume
single-card benchmarks later. Wait, never kill. Leave the cards empty. Exchange rule, writes
only. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The NextN graph as read from llama.cpp, the launch structure and mailbox, the rollback design,
the gate outputs with timings, acceptance and steps/s.

## Report

_(Codex appends here.)_
