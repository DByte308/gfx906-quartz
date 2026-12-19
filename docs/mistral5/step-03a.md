# Step 03a: reference path R1, part 1: embedding, hyper-connections, GDP, dense FFN

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Depends on step 02. Stage 3 is split into 03a (blocks 0–2), 03b (MQA dense + MoE + head) and
03c (sparse indexer).

## Brief

### Goal
The start of **R1**, our reference forward pass: one token at a time, on both cards, with
plain kernels whose arithmetic order is written down. It runs blocks 0, 1 and 2 (GDP mixers,
dense FFN at 0 and 1, no FFN at 2) and writes the R0 readouts for them.

### Work in
The `mistral5` worktree only. Local commits; never push.
- `quartz/arch/mistral5/m5_ref_kernels.h`: plain kernels. One thread block per output row or
  head. No LDS tricks, no fusion, FP32 accumulation in a fixed order. Document that order in a
  comment above each kernel, because the fast kernels of phase B must reproduce it bit for bit.
- `quartz/arch/mistral5/m5_ref.h`: the R1 driver: state, the per-token chain, the cross-card
  sums, and the tap writer (`QZ_M5_TAP=<dir>`, format from `tests/mistral5/README.md`).
- `scripts/mistral5_ref/r1_run.cpp`: the driver program. It reads a prompt `.i32`, optionally a
  `.force` file, and writes the taps (pattern: `scripts/qwen4_ref/m2_run.cpp`).
- `qz_create` still stops after loading. R1 is reached only through the driver.

### Reuse
- The semantics are llama.cpp's `src/models/nemochonk.cpp` at `574eca8`, the R0 source:
  - `build_trunk`: 3 hyper-connection streams. Each `read` is a matmul over the streams
    followed by RMS norm; each `write` sets streams = mix·streams + w·update.
  - `build_gdp`: q/k/v projections, causal conv (kernel 4) with SiLU, L2-normed q and k, a
    gated delta product with **3 Householder steps per token** (hard-coded in llama.cpp, not in
    the GGUF), beta = sigmoid, g = softplus(alpha + dt_b)·a, `ssm_decay_min` clamp if < 0, then
    output gate SiLU(wg·x), per-head RMS norm, `ssm_norm`, wo.
  - Dense FFN: up → `relu(16·tanh(x/16))²` → down.
- The structure of qwen4's M2 bring-up: `quartz/arch/qwen4/qwen4_ref.h`, `qwen4_ref_kernels.h`.
  Replicated steps run on both cards with the same inputs; split outputs are summed through a
  peer copy in a fixed order (card 0 + card 1).
- PR #48's `nc_kernels.h` and `nc_engine.h` as a cross-check only, not as code to copy.

### Decisions already taken
- **R1 is the bitwise anchor for phase B.** Readability and a fixed order beat speed. It still
  has to run fast enough for the gates (at least about 10 tokens/s by 03c). Report its speed.
- Embedding: Q8_0 row from host memory, dequantized to FP32 (scale × int8), as llama.cpp does.
- Cross-card sums: FP32, card 0 + card 1, on both cards, with identical results on both.
- The recurrent state and conv history stay FP32.

### GPUs
Stop `nemochonk-hold` before GPU tests. At the end of the step, always restore it with
`bash build/nemo/model/restore.sh`, run from `/home/iacopo/projects/mxfp4-mi50`, and confirm it
reports loaded. Both cards at 110 W.

### Gate (each ≤ 5 min)
1. **qa0** run through blocks 0–2 (prompt + forced IDs). `r0_compare.py` on the taps for
   `attn_norm-{0,1,2}`, `conv_input-{0,1,2}`, `new_state-{0,1,2}`, `l_out-{0,1,2}` at the traced
   rows. Every cosine must be ≥ 0.99999. `attn_norm-0` must reach ≥ 0.9999999, because the
   embeddings now match llama.cpp.
2. **Both cards agree:** the replicated readouts (`l_out`, the streams) are byte-identical on
   card 0 and card 1.
3. **Repeatable:** two runs give byte-identical taps.
4. **Speed:** tokens/s of the 3-block chain, for the record.

### Out of scope
MQA, MoE, the head, the indexer, MTP and performance work. No fast kernels.

### Report back (append below)
The commits, the arithmetic order chosen per kernel (one line each), the gate output with
timings, any place where llama.cpp's semantics were unclear and how you resolved it, and the
`nemochonk-hold` restore confirmation.

## Report

_(Codex appends here.)_

### 2026-12-19 — R1 through block 2

**All four gates passed.** Local `main` merged in `6a0e130`. Commit
`f9fc510` adds the prefix kernels, TP2 driver and standalone
`scripts/mistral5_ref/r1_run.cpp`. The probe uses the step 02 loader and
slice spec for the shared host embedding and blocks 0–2 only. It starts
with zero state and history on both cards. The normal `qz_create` entry
point is unchanged and still stops after loading.

#### Reference semantics and first failure

The source was the P0 llama.cpp tree at `574eca8`. There was no unresolved
semantic ambiguity. The following details mattered for the comparison.

- `build_trunk` repeats each embedding component across all three streams.
  The HC matrix stores the source stream in its fastest dimension. A write
  reads all three old streams before committing any destination.
- The x86 CPU backend pairs Q8_0 weights with Q8_0 activation blocks.
  Reconstructing the 3,072 block-0 Q projections from the three saved
  normalized inputs gave maximum absolute error 1.91e-6 with the x86
  activation conversion. The embedding row itself is dequantized to FP32.
- `build_gdn_l2_norm` uses RMS with epsilon divided by the vector length,
  then a scale of 1/sqrt(length). In `build_gdp`, padding places decay on
  update 0 and the query on update 2. The CPU gated-delta operator scales
  the completed query dot by 1/sqrt(128). The zero-padded half of its
  square state stays zero. R1 stores the active [head, key, value] part.
- P0 saves the last three **raw** convolution inputs, including the
  current token. The writer joins card halves within Q, K0–2 and V0–2
  separately for each time, oldest first.

The first run passed 35/36 cosines. `qa0.0.attn_norm-2` scored
0.9999892672339. The P0 CPU build uses fused multiply-add for three-term
stream dots. A CPU reconstruction with separate multiply and add differed
from R0 in 422, 464 and 482 components of `attn_norm-0`. Using FMA in
stream order reproduced all three exactly. R1 also follows the CPU's
four-tap convolution product rounding and the 128-term state-dot tree
from `ggml_vec_dot_f32`. The rerun below used the original thresholds.

#### Arithmetic order

FP32 contraction is disabled except for explicit FMA. The state and
three-row history remain FP32 across tokens. Each kernel has its order
documented above its definition.

| Kernel | Order |
|---|---|
| `ref_embed` | Expand the pinned half scale to FP32, multiply by the signed byte, copy to all three streams. |
| `ref_read` | FMA the three weighted streams in order 0, 1, 2 from zero. |
| `ref_write` | FMA each mix row against old streams 0, 1, 2, then add the rounded write-weight × update product. |
| `ref_norm` | Sum squares at lane + 64j, XOR-add 32 through 1, apply inverse RMS then the learned weight or the Q/K L2 factor. |
| `ref_quantize` | XOR max-abs 16 through 1 per 32, round max/127 to FP16, round x × (127/max) to nearest even, zero for zero max. |
| `ref_matvec` | Eight lanes each sum four signed products per block. FMA scaled sums in ascending block order, then XOR-add 4, 2, 1. |
| `ref_conv` | Add four separately rounded products oldest first, then shift in the raw projection. |
| `ref_silu` | Compute exp(−x), add 1, divide x by the result. |
| `ref_beta` | Compute exp(−x), add 1, take the reciprocal for each update. |
| `ref_decay` | Add dt bias, softplus with identity above 20, multiply by A, clamp to [minimum, 0] only if minimum < 0, exponentiate. |
| `ref_decay_state` | Multiply each state entry once by its head's decay before update 0. |
| `ref_delta` | Launch updates 0, 1, 2 in sequence. Subtract the state-key dot from v, multiply by beta, FMA k × delta into each state entry. |
| `ref_query` | After update 2, multiply the state-query dot by 1/sqrt(128). |
| `ref_gate` | Multiply each query result by its SiLU-activated gate before per-head RMS and the output projection. |
| `ref_dense_activation` | Divide by 16, tanh, multiply by 16, ReLU, square. Blocks 0 and 1 only. |
| `ref_sum` | After both partials complete and peer copies finish, add card 0 + card 1 in FP32 on both devices. |

Both state dots use 32 FP32 partials. Partial j visits j, j+32, j+64,
j+96 by FMA. The reduction combines offsets 16, 8, 4, 1, 2.

#### qa0 gates

The standalone build took 7.818 s. Each process consumed 29 prompt IDs
and 20 forced inputs for 21 decisions. Row 0 follows the complete prompt.
The last saved forced ID is the prediction at row 20. The two traced
runs each wrote 36 headerless taps for rows 0, 1 and 4.

The full `r0_compare.py` CLI requires target logits. For this prefix,
the scoped check verified the two inputs and 36 reference hashes against
`r0_manifest.json`, then used the unmodified module's `llama`, `tap` and
`score` functions. The comparison took 0.144 s wall time. Cosines below
are rounded to 13 decimal places.

```text
layer row attn_norm       l_out           new_state       conv_input
0     0   1.0000000000000 1.0000000000000 1.0000000000000 1.0000000000000
0     1   1.0000000000000 1.0000000000000 1.0000000000000 1.0000000000000
0     4   1.0000000000000 0.9999999993928 1.0000000000000 1.0000000000000
1     0   1.0000000000000 0.9999992660924 0.9999999714567 0.9999999972450
1     1   1.0000000000000 0.9999995321963 0.9999999718242 0.9999999970749
1     4   0.9999999994412 0.9999995047487 0.9999999719567 0.9999999973830
2     0   0.9999984142724 0.9999992378110 0.9999990917735 0.9999996495272
2     1   0.9999977634524 0.9999995224422 0.9999990043424 0.9999995784471
2     4   0.9999980272117 0.9999994926054 0.9999988236973 0.9999994860594
```

- **R0 agreement** passed 36/36. The minimum was 0.9999977634524326
  at `qa0.1.attn_norm-2`. All three `attn_norm-0` files matched R0 byte
  for byte, above the 0.9999999 floor.
- **Card agreement** passed all 147 stream comparisons in each traced run
  (49 tokens × 3 layers, each with all 3 × 3,072 values). The nine traced
  normalized mixer inputs also matched byte for byte across cards.
- **Repeatability** passed 36/36 files, 9,345,024 bytes identical across
  two independent processes.
- **Speed** was **266.98 tokens/s** for the three-block chain without
  tap I/O. The chain time includes final device synchronization.

| Run | Load and setup | 49-token chain | Tokens/s | Process wall |
|---|---:|---:|---:|---:|
| Taps and card checks A | 0.632 s | 0.208367 s | 235.16 | 0.912 s |
| Taps and card checks B | 0.641 s | 0.208651 s | 234.84 | 0.917 s |
| Timing only | 0.648 s | 0.183532 s | 266.98 | 0.900 s |

#### GPU handback

Both MI50s ran at the 110 W cap on buses 43 and 63. Each GPU session
stopped the user unit, waited for both devices to clear, and restored
on exit, including the first failed comparison. After the final tests
both cards had 32,741 MiB free before restoration. Running
`bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50`
reported the following loaded record and matching active PID.

```text
{"status": "loaded", "pid": 825791, "context": 33024, "seconds": 23.96}
MainPID=825791
ActiveState=active
43 free MiB 171   power cap 110 W
63 free MiB 171   power cap 110 W
```
