# Step 03d: close phase A: end-to-end exact gate, and the exchange race

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Follows step 03c. Two items, both decided by the maintainer after 03c.

## Brief

### 1. Phase A gate: end to end, exact
Promote the CPU TP2 run from 03c's diagnosis into a committed tool,
`tests/mistral5/cpu_tp2.*`. Starting from the GGUF, the prompt IDs and the forced IDs, with zero
state, it computes the logits with llama.cpp's CPU primitives (`574eca8`) in R1's order: the
graph order of `nemochonk.cpp`, the TP2 split contractions emulated, single-token vector dots,
one worker per expert sum. R1's taps are used only for the comparison.

**Gate (≤ 5 min per prompt; run the prompts in parallel processes if that keeps each under the
cap):**
- All four prompts (qa0, qa1, code, boundary), every decision row: R1's logits bit-identical to
  `cpu_tp2`, and the same argmax. If the boundary prompt cannot run on the CPU in 5 min, run it
  once, record the time, and gate on the three short prompts plus the 2,046 and 2,050 rows from a
  saved run.
- `r0_compare.py --gate tp2` against R0: report only, with the median floor 0.9998 checked.

### 2. The old exchange's intermittent disagreement
In 03c the original R1 exchange let the cards disagree twice (position 81, block 7; position
460, block 22: 1,536 stream values differed while the final FFN sums agreed). `92de275`
replaced it, and the cause was not found. Find it now, because phase B builds a faster exchange
on the same P2P link.
- Bring back the old exchange **in a test only**, not in R1: a standalone two-card program that
  runs that exchange pattern with the same buffers and copies.
- Amplify the suspected window with forced delays (a spin before a reader or a writer, a delayed
  copy, an early buffer reuse) until it fails **every** time in a few seconds. No long
  statistical runs.
- Name the cause precisely: which read raced which write, and why the old code allowed it. Show
  that the new exchange (`92de275`) closes that window under the same forced delays.
- Write the rule phase B's exchange must follow, as one short paragraph in this report (for
  example: "a peer buffer is reused only after the reader's completion signal").

**Gate (each ≤ 5 min):** the amplified test fails deterministically on the old pattern and
passes on the new one; the cause and the rule are written down.

### Rules
`mistral5` worktree, local commits, never push, no attribution lines. GPU protocol as before:
stop `nemochonk-hold`, wait for VRAM to clear, always restore with
`bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50`, confirm loaded.
110 W.

### Report back (append below)
The commits, the gate outputs and timings, the race's cause and the rule, and the restore
confirmation. With both gates passed, phase A is closed.

## Report

_(Codex appends here.)_
