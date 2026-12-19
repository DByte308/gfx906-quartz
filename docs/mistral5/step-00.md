# Step 00: the R0 reference set and its comparison tool

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 0.

## Brief

### Goal
Turn the SYNC P0 llama.cpp traces into a fixed reference set (**R0**), and write one tool that
compares any engine's dump against it under the agreed tolerance. Every later step in phase A
gates on this tool. No engine code in this step.

### Work in
Worktree on branch `mistral5` off `main` (create it in this step). Files:
- `tests/mistral5/r0_manifest.json` (new, committed): prompt names, token-ID files, forced
  continuations, every trace tensor with shape, dtype, row index and SHA-256.
- `tests/mistral5/r0_compare.py` (new, committed): the comparison tool.
- `tests/mistral5/README.md` (new, committed): what R0 is, where the data lives, and how to
  regenerate it.
- Data, **not committed** (~0.9 GB): `~/quartz-ref/mistral5/r0/`, copied from
  `mxfp4-mi50/results/nemo/model/p0/llama/` and the `*.i32` / `*.force` files.

Nothing under `quartz/` changes.

### Reuse
- Inputs and forced IDs: `mxfp4-mi50/nemo/p0/inputs.py` (qa0, qa1, code, boundary).
- llama.cpp `574eca8`, CPU build: `nemo/p0/llama-build.sh`, `nemo/p0/reference.cpp`,
  `nemo/p0/reference.sh`.
- The existing comparison logic: `nemo/p0/compare.py`, `nemo/p0/report.py`.

### Decisions already taken
- Prompt set = P0's: qa0, qa1, code (forced continuations), and boundary (2,046 → 2,050 tokens,
  crossing into sparse attention). No long prompt.
- Tolerance (strict):
  - Final logits: median cosine ≥ 0.99995 over all traced rows.
  - Same argmax at every row, except where the R0 top-2 logit gap is < 0.1.
  - Per-layer readouts (`attn_norm`, `l_out`, `new_state`, `conv_input`): a cosine per layer.
    The tool reports the first layer below 0.99999. That is a diagnosis, not a failure.
  - Router: top-10 ID set overlap and the weights' cosine. Sparse indexer: top-k overlap.
    These are reported, not gated, in phase A.
- Embeddings in our engine will be Q8_0 → FP32, as in llama.cpp.
- Activation is `relu(16·tanh(x/16))²`. Nothing to do here.

### The dump format the engine will write
Define it here; m5 implements it in step 3. An env var, e.g. `QZ_M5_TAP=<dir>`, makes the engine
write one raw little-endian FP32 (or I32 for IDs) file per tensor. Names follow R0:
`<prompt>.<row>.<tensor>-<layer>`. Recurrent state is written with the padded axis removed, as
P0 did. Put the spec in `tests/mistral5/README.md`.

### Gate (≤ 2 min, CPU only, no GPU)
1. `r0_compare.py --self` compares R0 against itself: every check passes, cosine exactly 1.
2. `r0_compare.py` on the lab's Quartz traces (`results/nemo/model/p0/quartz/`) reproduces the
   numbers in `results/nemo/model/p0/independent.txt` (60/62 argmax, median logit cosine
   0.999840), and **fails** the strict tolerance. This shows the tool can fail. The first drifting
   readout it reports must be `attn_norm-0` (BF16 embeddings).
3. Every manifest SHA-256 matches the data files.

### Out of scope
- Regenerating llama.cpp traces or adding prompts.
- Any engine code, the skeleton (step 1) and the GPU.
- MTP proposal semantics (stage 7): `proposal` rows are kept in R0, reported, and not gated.

### Report back (append below)
The commit on `mistral5`, the output of the three gate checks, the time each check took, and
anything in the P0 data that did not fit the manifest.

## Report

_(Codex appends here.)_
