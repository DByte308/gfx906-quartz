# Step 03c: reference path R1, part 3: indexer and sparse attention; end of phase A

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Depends on step 03b2. This step ends phase A, so it also runs the phase's general check.

## Brief

### Goal
R1 computes the indexer keys for every position and switches to sparse attention when the
context exceeds 2,048. The top-k selection is **deterministic**. The full R0 set passes.

### Work in
The `mistral5` worktree: `m5_ref_kernels.h`, `m5_ref.h`, and the driver. Local commits; never
push.

### Reuse
- llama.cpp `build_indexer_mask`:
  - indexer key: `indexer_attn_k` → LayerNorm (with bias) → cache, every position;
  - query: `indexer_q_norm` (LayerNorm with bias) → `indexer_attn_q_b`;
  - head weights `indexer_proj · x / √(128·4)`; lightning-indexer scores; top 2,048; mask.
  - Dense when the cache holds ≤ 2,048 positions.
- Deterministic selection: P0's radix select (`mxfp4-mi50/nemo/p0/select.hip`, `radix.inc`):
  four byte histograms on the signed-float key, strict winners first and then ties, both by
  ascending position. In R1 a simple version is fine, as long as it gives that exact order.

### Decisions already taken
- Indexer keys in FP16, like K/V.
- The selection order is fixed (ascending position for winners and for ties) and is the only
  path. No atomics in the selection.

### GPUs
Same protocol: stop `nemochonk-hold`, always restore and confirm at the end, 110 W.

### Gate (each ≤ 5 min)
1. **boundary** (2,046 → 2,054 decisions): argmax equal to R0 except near-ties;
   `indexer_top_k` overlap at 2,050 reported, target ≥ 99.98% (P0's lab value).
2. **Block replay** (from step 03b2) extended to the indexer and sparse attention: on the
   boundary rows past 2,048, the replayed indexer scores, the selected indices (same order) and
   the block outputs are bit-identical to R1.
3. **Phase A general check (end of phase, ≤ 5 min):** `r0_compare.py --gate tp2` on all four
   prompts, all 62 decisions, passes.
4. **Determinism:** the boundary run twice gives byte-identical taps and selected indices.

### Out of scope
Fast kernels (phase B), MTP, and long prompts beyond the boundary set.

### Report back (append below)
The commits, the gate output with timings, R1's speed at 2,050 positions, and the
`nemochonk-hold` restore confirmation. Then phase A is closed.

## Report

_(Codex appends here.)_

### 2026-12-19 — Sparse R1 and the phase A gate

**Phase A remains open.** Exact replay and the indexer overlap target
passed. The unchanged TP2 gate failed on two dense decisions before
sparse selection starts. Neither the reference data nor the gate changed.

#### Local commits on `mistral5`

| Commit | Change |
|---|---|
| `da6eff2` | Merge local `main` at `f8aae1e`. |
| `92de275` | Synchronize both readers of each peer reduction. |
| `8c8c7cb` | Add indexer keys, deterministic sparse attention, taps and timing. |
| `4583eb6` | Extend the independent CPU block replay to the boundary. |

#### Arithmetic and selection

- Both ranks project the key from the same Q8_0 mixer input as Q/K/V.
  Every MQA layer stores the new normalized index key in FP16, rounded
  to nearest even, before attention. The first 2,048 positions use dense
  attention. The driver stops at 2,054.
- For key and query LayerNorm, sum in order in FP64, round to FP32 and
  divide. Center in FP32. Reduce FP32 squares eight at a time at offsets
  4, 2, 1, sum groups in order in FP64 and round the variance to FP32.
  Apply inverse standard deviation, gain and bias separately. The
  normalized query uses the existing Q8_0 activation quantizer and dot.
- Both the FP32 head projection and the query dot against widened FP16
  keys use 32 stride-32 FMA partials, combined at offsets 16, 8, 4, 1, 2.
  Scale each head weight after projection by 1/√512. Apply ReLU to
  each query dot, multiply and add separately in head order 0 through 3.
- A single thread finds the 2,048th signed-float key by four high-byte-first
  histograms without atomics. Strict winners precede cutoff ties, each in
  increasing position order. Masking in place preserves the CPU softmax
  and value-dot reduction order. The replay uses P0's CPU order statistic
  (`std::nth_element`) independently and builds its own mask from its IDs.

#### GPU checks and intermittent replica disagreement

The original exchange stopped two attempts at positions 81 and 460
(blocks 7 and 22, 28.878 s and 66.681 s). In the latter, 1,536 stream
values differed on the devices although the final FFN sums agreed.
Isolated exchanges with 40,000 host-produced and 120,000 device-produced
inputs passed in 4.052 s and 9.027 s including selector checks. Each
probe also passed 24 ordered ID and mask cases across the cards, including
cutoff ties, mixed signed zeros and all-equal scores.

An instrumented run checking every reduction immediately passed in
244.317 s. R1 now reads both cards' partials directly in card 0 + card 1
order, with synchronization before the reads and before buffer reuse.
It also reads both argmax candidates directly. This removes the
intermediate copy buffers. The precise cause of the intermittent
disagreement in the old exchange was not isolated. The instrumented
run and the first run of the new exchange produced identical taps.

#### Gates

Each driver invocation started with empty state, the frozen prompt and
forced IDs, `QZ_TP=2`, `QZ_DEVICES=0,1`, `QZ_LINK=p2p` and `QZ_M5_TAP`.
The timeout was 283 s with a 5 s kill grace. Wall times include model
load. The boundary was run twice in separate processes.

| Input | Load (s) | Forward with taps (s) | Wall (s) |
|---|---:|---:|---:|
| boundary 1 | 20.936 | 224.475 | 245.514 |
| boundary 2 | 20.405 | 224.385 | 244.893 |
| qa0 | 21.825 | 5.406 | 27.339 |
| qa1 | 20.748 | 5.074 | 25.924 |
| code | 21.690 | 4.534 | 26.324 |

**1. Boundary.** The first run reached 2,050 in 223.741 s after load
(9.16 tokens/s). The decision at 2,050 took 180.374 ms (5.54 tokens/s)
including full cache and block taps and replica checks. The IDs were
`2352 1264 1907 7856 46759 1398 4195 1044 1413`. Six of nine matched
R0. Only the disagreement at 2,054 qualifies as a near-tie.

At 2,050 the eight `indexer_top_k` sets shared **16,381/16,384 IDs
(99.9817%)** with R0, meeting the 99.98% target. Blocks 3, 7, 12, 17,
27 and 32 shared all 2,048 positions. Blocks 22 and 36 shared 2,046
and 2,047 respectively.

**2. Exact replay passed.** `r1_replay model.gguf taps --boundary`
recomputed all nine rows at lengths 2,046–2,054 with the P0 CPU library
at `574eca8`. Each new FP16 key was checked against its projection.
The six sparse rows covered 48 MQA blocks, **98,472 visible FP32 scores
and 98,304 ordered IDs**, all bit-identical. Six selections had ties at
the cutoff. The cache prefix remained unchanged at every step. The CPU
used `ggml_lightning_indexer` and its own selections for masked attention.
The three short prompts passed the original replay too.

```text
boundary  PASS 360 blocks, 9 heads bit-exact in 13.856 s (13.924 s wall)
short     PASS 360 blocks, 9 heads bit-exact in 14.160 s (14.228 s wall)
```

**3. General check failed.** The four-prompt command
`python3 -B tests/mistral5/r0_compare.py --gate tp2 build/step03c/run1/taps`
exited 1 in 2.051 s. Median cosine cleared the floor. Both disallowed
argmax changes are the same pairs seen in P0.

```text
R0 SHA-256 PASS  3616 files (3608 tensors, 8 inputs)
qa0       argmax 21/21
qa1       argmax 19/19
code      argmax 13/13
  boundary.0.logits  length=2046 R0=1335 dump=2352 R0 gap=0.2416878  FAIL
  boundary.1.logits  length=2047 R0=1322 dump=1264 R0 gap=0.3978930  FAIL
  boundary.8.logits  length=2054 R0=1761 dump=1413 R0 gap=0.0260115  near-tie
boundary  argmax 6/9
Target argmax 59/62  outside near-ties 2  median logit cosine 0.999854
First drifting readout: l_out-0  qa0.0 cosine=1.000000000
First readout below 0.99999: attn_norm-4  qa0.0 cosine=0.999970260
Cosine or ID overlap           rows        min     median       mean        max
logits                        62/62  0.8754481  0.9998538  0.9970906  0.9999712
indexer_top_k                   8/8  0.9990234  1.0000000  0.9998169  1.0000000
TP2 gate FAIL  (median >= 0.9998, all argmax equal unless R0 gap < 0.1)
```

**4. Determinism passed.** Comparing the complete file lists and bytes
of both final runs took 0.837 s. All **3,318 files (800,028,864 bytes)**
matched, including every ordered top-k list. Both runs checked 82,160
stream pairs and 2,054 merged argmax pairs across cards without a
disagreement. Run 2 measured 180.471 ms at 2,050 (5.54 tokens/s).

#### Why the two dense decisions differ

On both rows the block-0 normalized input, convolution history and
recurrent state matched R0 bit for bit. A separate CPU control (0.194 s)
held R1's inputs fixed and changed only the block-0 attention-output and
dense-down contractions. Whole-width dots reproduced R0 exactly and
TP2 dots reproduced R1 exactly.

| Length | Unequal block-0 stream values | Max absolute error | First block with a different expert set | Logit cosine |
|---:|---:|---:|---:|---:|
| 2,046 | 4,611/9,216 | 1.90735e−6 | 8 | 0.8754481 |
| 2,047 | 4,509/9,216 | 9.53674e−7 | 9 | 0.9964325 |

A second CPU diagnostic checked the entire history behind these two
predictions. It started from the original GGUF, the 2,046 prompt IDs
and the first forced ID, with zero state. It computed a causal prefix
using ggml's single-token vector-dot arithmetic and the replay's TP2
contractions. The saved GPU tensors were used only for comparisons.
The initial scratch version used batched matrix kernels and let multiple
workers update one expert sum. Selecting the stock vector dots and
assigning that sum to one worker fixed the diagnostic. The committed
block replay already runs on one thread.

In **119.734 s**, both rows matched R1 exactly at all 40 block outputs
and on all 524,288 logits. All 16 full FP16 K/V arrays at length 2,047
matched as well. The CPU TP2 predictions were **2352 and 1264**. This
reproduces the failing IDs from the inputs alone. The initial split
rounding differences propagate through the model and later routing.
Both failures occur while attention is still dense. Changing sparse
selection cannot correct them. I kept the specified arithmetic and
stopped at the failed gate without starting phase B.

#### GPU handback

Each session stopped the user unit and waited for both MI50s to clear.
On exit, including failures, the wrapper waited for both cards again,
ran `bash build/nemo/model/restore.sh` from
`/home/iacopo/projects/mxfp4-mi50`, then checked the loaded PID against
the active service. Both cards had 32,741 MiB free just before the last
restore. Both caps stayed at 110 W.

```text
{"status": "loaded", "pid": 1178087, "context": 33024, "seconds": 18.24}
MainPID=1178087
ActiveState=active
43 free MiB 171
110000000
63 free MiB 171
110000000
```
