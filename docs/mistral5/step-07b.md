# Step 07b: MTP fast

Phase C, stage 7. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 7. Depends on step 07a.

## Brief

### Goal
Make MTP pay. In 07a the verifier runs its target rows **one after another** inside the grid, so a
2-row round costs about two decode steps plus the draft: 64.5 steps/s with MTP against 79.4
without. The verify rows must share each weight read.

### Work
1. **Multi-row verify:** every weight (Q8 GEMV, Low2 MXFP4 experts, head) is read once per round
   and applied to all verify rows: T-row GEMV as qwen4's verify (`qwen4_cycle.h` `q4_verify`,
   `quartz/kernels/gemv.h` is already T-row) and SYNC's multi-row MoE (`nemo/route/`, the lab's
   `mtp` build). Each row's arithmetic stays exactly its decode order, so a verified row still
   equals a decoded row bitwise (the GEMV lanes compute the rows independently).
   - The sequential parts stay sequential per row where the math needs it: GDP recurrence
     (row 2 needs row 1's state), the MQA attention of row 2 sees row 1's K/V. Do those per row
     inside the fused kernel; batch everything that only reads weights.
   - MoE: the two rows' expert sets overlap partly; read each needed expert once.
2. **Draft cost:** profile `m5_draft` (embedding, norms, `eh_proj`, the block, the head) and
   fuse it into the verifier's launch if that removes a barrier set, as qwen4's fused MTP +
   verify pair does.
3. **Depth:** measure 1 draft (2 rows) and, if the structure allows cheaply, 2 and 3 drafts
   (3–4 rows) with acceptance and steps/s; the lab found depth 1 best. Default stays 1 unless
   a deeper one is faster on both test prompts.

### Gates (each ≤ 5 min; one process; `QZ_M5_MTP=1`)
1. **Same output as MTP off** (07a gate 1 set) and **verify rows = decode rows** with
   `QZ_M5_MSCHK=1` (07a gate 2), bitwise.
2. **Rollback** forced-accept / forced-reject, as 07a gate 4.
3. **Speed** (unprofiled, paired with MTP off in the same process):
   - short code prompt + 39 steps: lab 77.1 with depth 1; ours must beat both 77.1 and our MTP
     off by ≥ 15%;
   - 64 steps after a cold 54,588-token prefill: lab 48.5.
   If missed, the per-phase profile of one round and a proposal.
4. **Per-phase time of one round** (profiling build): draft, verify by phase, rollback/commit.

### Rules
GPU sharing: a second Codex session works on prefill kernels in another worktree
(`gfx906-quartz-agy`) with single-card benchmarks and occasional whole-model runs. Check both
MI50s with `rocm-smi --showuse --showpids` before timing or loading; wait, never kill. Leave the
cards empty. Exchange rule, writes only. Local commits only, no attribution lines, every test
under 5 minutes.

### Report back (append below)
The verify kernel structure (what is shared, what stays per row), the depth measurements, the
gates with timings and the per-phase table.

## Report

_(Codex appends here.)_
