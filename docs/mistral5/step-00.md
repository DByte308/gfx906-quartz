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

### 2026-12-19 — Step 00 passed

Implementation commit `6f1dd740c3d0d24dca60d3fec7964ec5d7eb3c6e` on local
`mistral5`, based on `a5c2bf9`. The [tool and dump contract](../../tests/mistral5/README.md)
use the saved CPU traces in `~/quartz-ref/mistral5/r0/`. No model or GPU ran.

| Invocation of `tests/mistral5/r0_compare.py` | Wall time | Exit | Result |
|---|---:|---:|---|
| `--self` | 1.550 s | 0 | 62/62 target IDs, every cosine and overlap exactly 1 |
| `~/projects/mxfp4-mi50/results/nemo/model/p0/quartz/` | 1.950 s | 1 | Expected strict failure, 60/62 IDs and median cosine 0.999840 |
| `--verify` | 0.632 s | 0 | All 3,616 SHA-256 digests matched |

Total wall time was 4.132 s, including Python startup and reference verification
in both comparisons. The two lab mismatches exceeded the near-tie allowance.
The first numerical drift at `attn_norm-0` agrees with P0's BF16 embedding
reconstruction in `embedding.csv`. Its cosine still clears 0.99999. The first
readout below that floor is `l_out-0` in P0 comparison order.

#### Gate output

Self-comparison, key lines

```text
Target argmax 62/62  outside near-ties 0  median logit cosine 1.000000
First drifting readout: none
First readout below 0.99999: none
Proposal argmax 58/58  own-target hits R0 43/58 dump 43/58 (excluding initial rows)
Strict gate PASS  (median >= 0.99995, all argmax equal unless R0 gap < 0.1)
```

Lab TP2 comparison, key lines

```text
qa0       argmax 21/21
qa1       argmax 19/19
code      argmax 13/13
  boundary.0.logits  length=2046 R0=1335 dump=2352 R0 gap=0.2416878  FAIL
  boundary.1.logits  length=2047 R0=1322 dump=1264 R0 gap=0.3978930  FAIL
boundary  argmax 7/9
Target argmax 60/62  outside near-ties 2  median logit cosine 0.999840
First drifting readout: attn_norm-0  qa0.0 cosine=0.999998789
First readout below 0.99999: l_out-0  qa0.0 cosine=0.999905768
Proposal argmax 44/58  own-target hits R0 43/58 dump 40/58 (excluding initial rows)
Cosine or ID overlap           rows        min     median       mean        max
logits                        62/62  0.9149864  0.9998398  0.9981097  0.9999748
attn_norm-0                   12/12  0.9999987  0.9999988  0.9999988  0.9999991
l_out-0                       12/12  0.9999057  0.9999842  0.9999673  0.9999898
new_state-0                   12/12  0.9999566  0.9999654  0.9999682  0.9999856
conv_input-0                  12/12  0.9999735  0.9999853  0.9999853  0.9999976
ffn_moe_topk                336/336  0.6000000  1.0000000  0.9675595  1.0000000
ffn_moe_weights_scaled      336/336  0.9807294  0.9999550  0.9994464  0.9999995
indexer_top_k                   8/8  0.9990234  1.0000000  0.9998169  1.0000000
proposal                      58/58  0.7964994  0.9587204  0.9439078  0.9919767
Strict gate FAIL  (median >= 0.99995, all argmax equal unless R0 gap < 0.1)
```

Manifest verification

```text
R0 SHA-256 PASS  3616 files (3608 tensors, 8 inputs)
```

All 2,528 individual lab scores matched `quartz-diff.csv` to the ten decimals
printed by `--details`. Small flat-dump tests also checked the packed state and
history layouts, expert reordering, allowed and rejected argmax changes, an
independent cosine failure and rejection of missing or malformed logits.

#### P0 inventory notes

- Every requested source file fit the manifest. All 913,650,868 bytes matched
  the source hashes. Rebuilding the manifest from the copy reproduced it byte
  for byte. The 384 ` (view)` and 344 ` (reshaped)` aliases each have a hash
  and count once with their originals in numerical comparisons.
- The boundary trace has nine target decisions through length 2,054. Its last
  layer capture is at 2,050. Code has 40 saved forced IDs and 13 decisions.
  Keeping these files intact gives P0's 62 targets.
- `blocks.csv` lists block 39 as dense, omitted from the plan's dense list.
  The traces have 28 routed layers per captured row.
- The lab omits four initial proposals, `result_norm` and unscaled normalized
  router weights. R0 retains all of them. The lab's extra attention outputs
  have no R0 counterpart. Proposal metrics remain diagnostic.
