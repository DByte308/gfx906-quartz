# Step 05c: phase B check

Phase B, end. Plan: [mistral5-plan.md](../mistral5-plan.md), phases and test rules.
Depends on step 05b.

## Brief

### Goal
Phase B's one general check, short: the fast prefill and the fast decode together, through
the C API, on the fixed prompt set, against R1 and the CPU two-card run. Nothing new is built.
If a check fails, find and fix the cause in this step (fix bugs first).

### Checks (one process, one model load, all of them ≤ 5 minutes in total)
1. **End to end vs R1:** qa0, qa1, code and the boundary prompt, each prefilled by the fast path
   and decoded 32 steps by the megakernel through the C API (`qz_generate`), with
   `QZ_M5_MSCHK=1` on decode. Same IDs as R1, every decode block exact.
2. **Chunking does not change bits:** the boundary prompt prefilled with chunk limits 2,048,
   512 and 7: identical logits and states before the first decode step.
3. **R1 = CPU:** `cpu_tp2` on qa0's prompt plus 8 decode steps, bitwise (the reports of 04f and
   05b cover the rest).
4. **R0 report:** median and worst logit cosine against llama.cpp for the P0 set, with the
   0.9998 floor. Report only.
5. **Repeatability:** the same request three times in one process: identical IDs and logits
   (no stale state between requests).
6. **Memory snapshot:** `qz_mem()` per card after create at 65,536 positions: weights, K/V,
   state, each workspace by role, free. Both cards equal? Compare with step 04a's numbers and
   name every role that grew since then. Then the largest `--max-ctx` the preflight accepts,
   MTP off and on. This is a number for stage 6, not a gate.

### Out of scope
Any optimization. Stage 6 work.

### Rules
GPU use: check both MI50s are idle first (`rocm-smi --showuse --showpids`). Antigravity may
be running single-card microbenchmarks; wait for it, never kill it. Leave the cards empty.
Local commits only, no attribution lines.

### Report back (append below)
Pass/fail per check with timings, the cosine figures, the memory table with the roles that grew,
and the two maximum contexts.

## Report

_(Codex appends here.)_
