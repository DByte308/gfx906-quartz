# Mistral5 R0 reference

R0 freezes the SYNC P0 CPU run of llama.cpp `574eca8bf398cde13f41751fb737dc99b5e4d3e3`
on `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`. The lab records the model
SHA-256 in `results/nemo/model/file.sha256`. The [manifest](r0_manifest.json) covers
3,608 trace files and eight input files (913,650,868 bytes). Only the manifest, tool
and documentation belong in Git. Comparing saved files needs Python 3 and NumPy,
with no model load or GPU.

## MTP and context defaults

The server and C API enable MTP when the GGUF contains the complete
`blk.40` NextN block. The default context is 805,888 positions on TP2.
Set `QZ_M5_MTP=0` for plain decode and a 1,048,576-position default.
A GGUF without `blk.40` loads in plain mode with one notice. A partial
block is invalid. Preflight caps both defaults to the available memory.
`qz_model_info_get` reports the loaded mode in `dspine` (1 for MTP,
0 for plain) and the selected limit in `max_ctx`.

The standalone `r1_run` probe and the cold chunk and contract checks in
`capi.c` explicitly use plain decode. For single-step target traces
through the server or C API, set `QZ_M5_MTP=0`.

## Run from the Quartz worktree

For a fresh local copy, use an empty destination. The source tree is read-only.

```bash
lab="$HOME/projects/mxfp4-mi50"
p0="$lab/results/nemo/model/p0"
r0="$HOME/quartz-ref/mistral5/r0"
mkdir -p "$r0"
cp -R "$p0/llama" "$p0"/*.i32 "$p0"/*.force "$r0/"
tool=tests/mistral5/r0_compare.py
"$tool" --verify
"$tool" --self
"$tool" "$p0/quartz"             # expected exit 1
"$tool" --details /path/to/tap   # one score per named tensor, plus target IDs
```

Use `--r0 DIR` to point at another copy containing `llama/` and the input files.
Each comparison first checks lengths, shapes, dtypes, aliases and SHA-256 against
the committed inventory. Exit 0 means pass, 1 means numerical failure and 2 means
invalid input, including missing logits, bad sizes, non-finite values or invalid ID lists.
The lab's TP2 dump is detected by `qa0.0.logits.0`. It should give 60/62 target
matches, median cosine 0.999840 and the first drift at `attn_norm-0`.

## Replay the same history

| Prompt | Input IDs | Saved forced IDs | Decision rows | Context lengths |
|---|---:|---:|---:|---:|
| qa0 (Rome) | 29 | 21 | 0–20 | 29–49 |
| qa1 (arithmetic) | 28 | 19 | 0–18 | 28–46 |
| code (mergesort) | 29 | 40 | 0–12 | 29–41 |
| boundary | 2,046 | 9 | 0–8 | 2,046–2,054 |

Reset state before each prompt. Read `<prompt>.i32` and `<prompt>.force` as raw
little-endian signed 32-bit token IDs. Row 0 predicts after the complete prompt.
For row `r > 0`, append exactly `force[r-1]`, even after a disagreement. At row
`r` the last consumed token has zero-based position `len(prompt) + r - 1`.
The forced IDs come from P0's saved control. R0's greedy ID comes from the
argmax of its logits. Follow the manifest's `rows` count, especially for code.

## Flat tap contract for step 3

With `QZ_M5_TAP=<dir>`, write one headerless file per tensor directly in that
directory. Use `<prompt>.<row>.<tensor>-<layer>` with zero-based decimal indices,
e.g. `boundary.4.indexer_top_k-3`. Omit the layer suffix on `logits`, `proposal`
and `result_norm`. Use contiguous C order, last index fastest, little-endian FP32
(`<f4`) or signed I32 (`<i4`). Join all ranks before writing. No rank or dtype suffix.

| Tensor | Tap shape | What to save |
|---|---|---|
| `logits` | FP32 [262144] | Full target vocabulary in token ID order, every decision |
| `proposal` | FP32 [262144] | Optional MTP logits at the same decision |
| `attn_norm-L` | FP32 [3072] | Normalized mixer input, each trunk layer |
| `l_out-L` | FP32 [3, 3072] | Three HC streams after the layer |
| `new_state-L` | FP32 [24, 128, 64] | GDP state after consuming this row, heads in order |
| `conv_input-L` | FP32 [3, 16896] | GDP convolution history, oldest first, full channels per time |
| `ffn_moe_topk-L` | I32 [10] | Distinct expert IDs in 0–511 |
| `ffn_moe_weights_scaled-L` | FP32 [10] | Scaled weights in the corresponding ID order |
| `indexer_top_k-L` | I32 [2048] | Distinct absolute key positions in the visible context |
| `ffn_moe_weights_norm-L`, `result_norm` | FP32 [10], [3072] | Optional normalized router weights and final hidden readout |

Save layer readouts and `result_norm` for the last input token of rows **0, 1 and 4**
only. Follow the manifest for applicable layers. Sparse selections occur at
`boundary.4` (length 2,050) in eight MQA layers. The manifest describes the **raw
R0** shapes. The comparator transposes R0's interleaved HC streams and convolution
history, verifies zero state padding and converts `state[:, :64, :].transpose(0, 2, 1)`
to the tap layout. P0's ` (view)` and ` (reshaped)` files are identical aliases.
They have separate hashes and need no additional tap files.

The historical Quartz adapter concatenates vocab and state shards in rank order.
For convolution history it joins heads within each of seven projections (Q,
three K, three V), then joins projections. It uses rank 0 for replicated
selections, as in `nemo/p0/compare.py`. Lab-only attention outputs have no R0 pair.

## Exact TP2 gate

Build `cpu_tp2.cpp` using the command in its header against the P0 CPU
library. Use `-rdynamic` so this executable can decline the optional batch
matmul paths in that library and use the same vector dots as single-token
decode. No changes to the library are needed. With `model` pointing to the
GGUF and `taps` to the R1 dump, run each prompt in a fresh process.

```bash
(
    set -e
    for p in qa0 qa1 code boundary; do
        timeout -k 3s 275s build/cpu_tp2 "$model" "$r0" "$taps" "$p"
    done
    python3 -B tests/mistral5/r0_compare.py --gate tp2 "$taps"
)
```

`cpu_tp2` starts at zero state, reads the IDs above, and compares the
completed logits with the R1 files. It requires every FP32 bit and
argmax to match (exit 1 for disagreement, 2 for input errors).
The separate `--gate tp2` comparison with single-device R0 requires
median cosine ≥ 0.9998. It reports all argmax differences.

## NextN replay

Use the full GGUF with the default MTP mode. For one cold greedy qa0
request, set `QZ_M5_MSCHK=1` and `QZ_M5_MTP_TAP="$taps"`.
Request 33 predictions and save the emitted IDs as
`$taps/qa0.greedy` (33 little-endian int32 values). Use a separate tap
directory per request. The first eight rounds produce `mtp.0.*` through
`mtp.7.*`. The two int32s in `token_pos-40` are the token being fed and
its absolute position. Accepted proposals can leave gaps between rounds.

Build both tools with the commands in their source headers. These checks
use the P0 CPU library and the unsliced GGUF.

```bash
timeout -k 3s 275s build/r1_replay "$model" "$taps" --mtp
timeout -k 3s 275s build/cpu_tp2 "$model" "$r0" "$taps" qa0 --mtp
```

The block replay starts from R1's previous target hidden and cache
prefix. The run from IDs recomputes the target, shifts the normalized
hidden rows by one with a leading zero, and builds the predictor cache
from position zero. Both check the normalized draft hidden and full
vocabulary logits bitwise.

For rollback tests, `QZ_M5_TEST_DRAFT=1` supplies the first target winner
as the proposed token, and `-1` supplies its successor modulo the
vocabulary size. Either override runs the independent R1 check to obtain
the first winner before the paired grid starts. The real draft still
runs. Both target rows, including rejected candidates, are checked
against serial R1. Leave the override, taps and MSCHK off for timing.

For a device profile, compile the Mistral5 translation unit with
`-DQZ_M5_CYCLE_PROFILE` and set `QZ_M5_PROFILE_POS` to the zero-based
input position of a round. Each card prints a draft and a cycle line.
The cycle covers both target rows. Positions consumed by promotion have
no new round. Times are microseconds, with the last workgroup arrival
separating phase work from grid release. The profiling build inserts
one extra barrier per MQA layer to separate KV restoration from packing.
Promotion and NextN cache seeding run afterwards on the default streams
and require separate timing.

## How to interpret a comparison

- In the default strict profile, all 62 target logit files are required.
  The median of their FP64-accumulated cosines must be at least **0.99995**.
  Each argmax must match unless the gap between the largest two **R0** logits
  is strictly less than **0.1**.
- The summary shows coverage for diagnostics. Missing diagnostics are excluded
  from the scores. Each readout gets a cosine per layer and row with `--details`.
  The first unequal readout and first cosine below 0.99999 are separate results.
  Both use the earliest layer, then prompt and row order above, then P0 order
  (`attn_norm`, `l_out`, `new_state`, `conv_input`).
- Router and sparse overlaps are intersection size divided by list length.
  Weight cosine aligns shared expert IDs. Disjoint lists have zero overlap
  and no weight cosine. Every supplied weight vector needs its ID list.
- R0 contains 62 proposals. Initial proposals lack a preceding target state
  and are summarized separately. The 58 later rows support cross-engine argmax
  agreement and hits against each engine's own target. Only target logits
  determine the numerical gate. Self-comparison also checks every score is 1.

## Reproduce the reference

To reproduce the manifest from the saved bytes, run
`"$tool" --make-manifest | cmp - tests/mistral5/r0_manifest.json` from the worktree.
This writes the candidate inventory to stdout and leaves the baseline intact.

For a fresh CPU capture, use a separate writable copy of the P0 lab with its
source archive, data and scripts. The commands below show the required subset
and preserve the original lab. They require the GGUF in `~/Downloads`, CMake,
Ninja, a C++ compiler and Python with NumPy and tiktoken. P0's `inputs.py` uses
the model tokenizer, the saved MTP control IDs and the first 2,046 corpus IDs.
`reference.cpp` uses 12 threads, context 2,304, batch and microbatch 2,048,
flash attention disabled and MTP loaded.

```bash
lab="$HOME/projects/mxfp4-mi50"
scratch=$(mktemp -d)
(
    set -e
    cd "$scratch"
    mkdir -p nemo/route build/nemo/model/p0 results/nemo/model/mtp data/nemo/route/32768
    cp -R "$lab/nemo/p0" nemo/
    cp "$lab/nemo/route/meta.py" nemo/route/
    cp "$lab/build/nemo/model/p0/llama.tar.gz" build/nemo/model/p0/
    cp "$lab/results/nemo/model/mtp/plain.jsonl" results/nemo/model/mtp/
    cp "$lab/data/nemo/route/32768/tokens.i32" data/nemo/route/32768/
    bash nemo/p0/llama-build.sh
    bash nemo/p0/reference.sh qa0 qa1 code boundary
)
tests/mistral5/r0_compare.py --r0 "$scratch/results/nemo/model/p0" --verify
```

A native CPU rebuild may differ on another host. Investigate any mismatch
against the frozen hashes before considering an update.
