# Step 03b2: block replay, the exact check of R1 against llama.cpp

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Follows step 03b, whose report showed every kernel is bit-exact against llama.cpp's CPU code,
but that the TP2 split sums move the whole-model logits to 0.99985 cosine. The maintainer
replaced the 0.99995 target with the check below.

## Brief

### Goal
Prove, block by block, that R1 computes exactly what llama.cpp computes, given the same inputs
and the TP2 split order. Then close 03b with the new end-to-end criteria.

### Work in
The `mistral5` worktree. Local commits; never push.
- `tests/mistral5/r1_replay.*` (new; C++ against the P0 `libllama`/`libggml-cpu` at
  `574eca8`, or Python driving it). It recomputes a block from R1's dumped inputs, using
  llama.cpp's CPU primitives (`quantize_row_q8_0`, the Q8_0 and MXFP4 vec-dots, its RMS norm,
  exp/tanh forms, conv, delta-product update, attention dot and softmax), in the order of
  `nemochonk.cpp`'s graph. The only change from llama.cpp is in the contractions that TP2
  splits: two half-range dots, summed card 0 + card 1, as R1 does. Keep that emulation in one
  clearly marked place.
- R1 taps (`m5_ref.h`): add what a replay needs per traced row and block: the incoming
  streams, the recurrent state and conv history before the block, and for MQA blocks that
  layer's FP16 K/V rows up to the current position.
- `tests/mistral5/r0_compare.py`: add `--gate tp2` (median logit cosine ≥ 0.9998, argmax equal
  except R0 top-2 gap < 0.1). Keep the strict profile as it is.

### Decisions already taken
- Exactness means bitwise equality of every block output (streams, state, conv history) on
  every traced row. No tolerance.
- The replay is built from llama.cpp's own primitives and graph order, not from R1's code, so
  that it is an independent check.

### GPUs
Only for regenerating R1 taps: same protocol (stop `nemochonk-hold`, wait for VRAM to clear,
always restore with `bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50`,
confirm loaded). 110 W.

### Gate (each ≤ 5 min)
1. **Block replay:** qa0, qa1 and code, all 9 traced rows × blocks 0–39 (GDP, MQA, dense, MoE,
   none) plus the head. Every output must be bit-identical to R1. Report the count and the time.
2. **The replay can fail:** flip one emulated split back to a whole-width dot, and the replay
   must then differ from R1 at that block (as the 03b diagnosis saw at block 0).
3. **End to end:** `r0_compare.py --gate tp2` on qa0, qa1 and code passes (03b's numbers already
   meet it: 0.99985, 53/53).

### Out of scope
The indexer and sparse attention (03c extends the replay to them), MTP and fast kernels.

### Report back (append below)
The commits, the replay counts and time, the deliberate-failure check, the `--gate tp2` output,
and the `nemochonk-hold` restore confirmation.

## Report

_(Codex appends here.)_

### 2026-12-19 — Exact block replay and TP2 end-to-end gate

**All three gates passed.** The CPU replay matched 360/360 trunk blocks
and 9/9 heads bit for bit. The deliberate change to a whole-width dot
failed at block 0. The final forced runs matched all 53 R0 target IDs
with median logit cosine **0.9998826**.

Local `main` at `79a86fa` merged in `a282abd`. Commit `0174905` adds
the input taps, independent CPU replay and TP2 comparison profile.
Commit `cd331b9` fixes the R1 scalar arithmetic identified by replay.

#### What the replay checks

`tests/mistral5/r1_replay.cpp` maps the original unsliced GGUF and
builds a fresh ggml CPU graph for each block, following llama.cpp
`574eca8` in `src/models/nemochonk.cpp`. It links the P0
`libggml-cpu` and `libggml-base` directly. It uses no Quartz code or
repacked weights. The GGML matmul operators select the CPU Q8_0
activation conversion and the Q8_0 or MXFP4 dot implementations.
The CPU graph also runs the HC reads and writes, norms, activations,
convolution, padded three-update gated delta product, dense attention,
router and vocabulary projection.

The new `l_in` tap supplies the three incoming streams. GDP starts from
`state_in` and `history_in` in the existing joined output layouts.
MQA uses the FP16 `key` and `value` prefix through the current position.
The replay recomputes both current projections and verifies their FP16
bytes before using the prefix. The head starts from `l_out-39`.

Only `struct tp2` changes the contraction order. It uses half-width
weight and activation views, then adds card 0 + card 1. For expert
down it applies the ten local weighted FMAs in router order before
the card sum. The shared and latent-up partials add locally before
their common reduction. All comparisons use the actual bytes.

#### Mismatches found and fixed

The first replay stopped at `qa0.0.new_state-5`. Of 196,608 active
state entries, 207 differed. The first was element 172,065, CPU
`0xbb2bdffa` versus R1 `0xbb2bdffc`. A diagnostic pass over the same
inputs counted 74 unequal GDP states and four unequal stream outputs
(`qa0.4` blocks 0 and 20, `qa1.0` block 32 and `qa1.4` block 12).
The convolution histories agreed.

The remaining local differences came from scalar math rounding.
The previous R1 used a double exponential cast to FP32 and device
`log1pf` and `expm1f`. Those do not always produce the P0 x86 glibc
2.39 results. This affects sigmoid and softplus/decay in GDP and the
tanh clamp before Q8_0 conversion in the FFNs. I changed R1 to use
the host's range reduction, polynomial evaluation and rounding order
for those operations. The vector SiLU and softmax order and all TP2
reductions stayed unchanged. A CPU check of the new formulas against
host `expf`, positive-input `log1pf` and positive `tanhf` found zero
differences across one million sampled inputs per function (0.084 s).
Fresh GPU taps then passed the independent replay without any tolerance.

#### Gate results

The final R1 build took 8.050 s and the replay build took 0.965 s.
Each GPU process started from empty state with `QZ_TP=2`,
`QZ_DEVICES=0,1`, `QZ_LINK=p2p` and a common `QZ_M5_TAP` directory.
All timings below are wall seconds and include loading for each
tap-generation process.

| Forced case | Input positions | Taps | Initial | Corrected |
|---|---:|---:|---:|---:|
| qa0 | 49 | 1,068 | 25.777 | 24.997 |
| qa1 | 46 | 1,066 | 25.446 | 26.189 |
| code | 41 | 1,060 | 24.994 | 24.973 |

**1. Exact replay.** For rows 0, 1 and 4 of each prompt, all 360 stream
outputs, 288 states and 288 histories matched. Coverage included 288 GDP
and 72 MQA mixers, with 252 MoE, 36 dense and 72 absent FFNs. The
normalized mixer inputs, current K/V rows, router IDs and both weight
arrays also matched. All nine head norms and all 2,359,296 traced
logits were bit-identical. Process wall time was 13.391 s.

```text
qa0.0  40 blocks and head bit-exact
qa0.1  40 blocks and head bit-exact
qa0.4  40 blocks and head bit-exact
qa1.0  40 blocks and head bit-exact
qa1.1  40 blocks and head bit-exact
qa1.4  40 blocks and head bit-exact
code.0  40 blocks and head bit-exact
code.1  40 blocks and head bit-exact
code.4  40 blocks and head bit-exact
PASS 360 blocks, 9 heads bit-exact in 13.326 s
```

**2. Negative control.** With `--whole-block0` only the first
attention-output contraction uses a whole-width dot. Replay returned
1 in 0.156 s on the expected stream mismatch. The dense-down split
was still enabled.

```text
qa0.0.l_out-0: 2291/9216 differ, first [1] CPU=0x3c7c4f8d R1=0x3c7c4f8b
Replay FAIL: bitwise mismatch
```

**3. End to end.** The comparison verified the frozen R0 inventory
and scored only qa0, qa1 and code. The TP2 profile returned 0 in
1.623 s. The same selection with the default strict profile returned
1 in 1.489 s as expected at the unchanged 0.99995 floor.

```bash
python3 tests/mistral5/r0_compare.py "$QZ_M5_TAP" --gate tp2 --prompts qa0 qa1 code
```

```text
R0 SHA-256 PASS  3616 files (3608 tensors, 8 inputs)
Comparing tap  build/step03b2/corrected/taps
qa0       argmax 21/21
qa1       argmax 19/19
code      argmax 13/13
Target argmax 53/53  outside near-ties 0  median logit cosine 0.999883
First drifting readout: l_out-0  qa0.0 cosine=1.000000000
First readout below 0.99999: attn_norm-4  qa0.0 cosine=0.999970260
Cosine or ID overlap           rows        min     median       mean        max
logits                        53/53  0.9944338  0.9998826  0.9996285  0.9999712
attn_norm                   360/360  0.9880543  0.9997798  0.9995044  1.0000000
l_out                       360/360  0.9924599  0.9998032  0.9995711  1.0000000
new_state                   288/288  0.9995148  0.9999206  0.9999043  1.0000000
conv_input                  288/288  0.9994748  0.9999625  0.9999302  1.0000000
attn_norm-0                     9/9  1.0000000  1.0000000  1.0000000  1.0000000
l_out-0                         9/9  1.0000000  1.0000000  1.0000000  1.0000000
new_state-0                     9/9  1.0000000  1.0000000  1.0000000  1.0000000
conv_input-0                    9/9  1.0000000  1.0000000  1.0000000  1.0000000
ffn_moe_topk                252/252  0.9000000  1.0000000  0.9876984  1.0000000
ffn_moe_weights_scaled      252/252  0.9988516  0.9999787  0.9999371  1.0000000
indexer_top_k                   0/0  unavailable
proposal                       0/50  unavailable
proposal (initial)              0/3  unavailable
result_norm                     9/9  0.9953491  0.9996001  0.9986652  0.9997898
ffn_moe_weights_norm        252/252  0.9988516  0.9999787  0.9999371  1.0000000
TP2 gate PASS  (median >= 0.9998, all argmax equal unless R0 gap < 0.1)
```

#### GPU handback

Both sessions stopped the user unit before generating taps. Both
waited for the two MI50s to clear before running
`bash build/nemo/model/restore.sh` from
`/home/iacopo/projects/mxfp4-mi50` on exit. The first restore confirmed
loaded PID 1138831. Both cards had 32,741 MiB free before the final
restore. The final loaded PID matched the active user unit, and both
power caps remained 110 W.

```text
{"status": "loaded", "pid": 1145035, "context": 33024, "seconds": 24.36}
MainPID=1145035
ActiveState=active
43 free MiB 171
110000000
63 free MiB 171
110000000
```
