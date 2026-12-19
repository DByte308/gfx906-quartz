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

### Result

**All six gates passed.** Greedy MTP reproduced all **114 IDs and
29,884,416 FP32 logits** from ordinary decode. Short code decode measured
**64.48 steps/s**, with **13 of 18 drafts accepted** (72.22%). This is
below the stage 7 speed target. This step establishes correctness only.

Local merge `4b99924` brought in the brief. Implementation and CPU checks
are in `bd55ab9`. Changes are confined to Mistral5 and its tests.

### Graph and orders

I verified the P0 archive against the SHA-256 in `nemo/p0/llama-build.sh`.
In llama.cpp `574eca8`, `src/models/nemochonk.cpp` lines 192–293,
`build_trunk` returns the final HC read after RMS normalization with
`output_norm.weight`. The graph assigns that vector to `t_h_nextn`
before the vocabulary projection. P0's `nemo/p0/reference.cpp` lines
81–95 supply a zero vector at position zero, then the preceding target
vector, including across the prompt/decode boundary.

At position t the predictor reads the Q8_0 embedding of token t in FP32.
It applies `nextn.enorm` to the embedding and `nextn.hnorm` to the
preceding normalized target vector, concatenates embedding first and
projects 6,144 → 3,072 through `nextn.eh_proj` to obtain x. Block 40
has no HC mix or GDP recurrence. It applies `attn_norm` to x and adds
the MQA output to x. The shared expert sees `ffn_norm` of that residual.
The router and latent projection see `ffn_pre_exp_norm` of x. The MoE
update adds to the residual, then `nextn.shared_head_norm` and the
trunk's `output.weight` produce the draft hidden and logits.

The ninth attention cache stores unrotated K/V and the normalized
index key at **t**, with the same logical page mapping and causal
visibility through t. Prompt seeding computes only the projections needed
by future queries, across the whole chunk. The first row uses the carried
target vector. Subsequent rows use the preceding normalized trunk row.
An accepted token gets its predictor cache entry from the first verified
target hidden before the second hidden becomes live.

`m5_order.h` fixes the NextN input, dense and vocabulary projections to
the 64-lane decode order, MXFP4 Up/Down to 32/64 lanes and verification
to the ordinary decode orders. The prompt seed uses the same one-token
orders. RMS uses the decode four-wave double sum of FP32 squares. Index,
attention, router, weighted expert and TP2 reductions reuse the existing
decode rules. R1 uses separate row kernels, and the CPU tools use GGML
primitives plus the established order and split emulation.

### Launch and rollback

- Each card queues a resident `m5_draft` immediately followed by one
  resident `m5_verify<2>` on the same stream. The verifier reads the
  merged draft ID locally on device. There is no host wait between
  launches and no HIP graph. Both grids are sized for residency before
  either is submitted. The verifier runs the target rows sequentially
  inside one grid, retaining their individual logits, normalized hidden
  vectors and optional block traces. Storage allows four verify rows.
- The two alternating mailbox slots each use floats [0, D) for the
  target and [D, 2D) for the draft, with separate ready words and
  separate head winners. Both ranks push to the peer and read only
  locally. Each writer fences before signalling. Reuse of slot i waits
  for the intervening peer exchange after consumption of i. Tickets span
  launches, with four sends for the draft and 101 per target row. Each
  row has an independent grid barrier, so a rejected position can recur
  in the next round.
- Before row one, the grid saves GDP state, raw convolution history,
  router tie counters and the previous physical K/V and index bytes at
  that position. After verification it swaps them back, retaining the
  candidate in scratch. The first callback therefore sees committed row
  zero. A matching draft is promoted only when generation consumes it,
  after stop, length, callback, abort and yield checks. Rejection discards
  the candidate. No predictor entry, page allocation or prefix snapshot
  is made for the speculative suffix. At a window edge or one remaining
  step the ordinary cycle consumes one token.
- The fifth prefix blob stores the previous normalized target hidden
  (12,288 bytes/card). A staged message start, the live P−1 checkpoint
  and the final prompt row retain distinct vectors. Host park/resume
  carries this blob and all nine layers' paged K/V and index keys.

### Gates 1 and 2 — output and verified rows

A single TP2 process loaded the model once with `QZ_M5_MTP=1` at the
499,712-position default. For the control the harness disabled MTP
execution on the same loaded engine and reset the session. Every
callback compared the ID and both vocabulary halves. Short prompts
include the prefill prediction and 32 subsequent steps. The boundary
case covers lengths 2,046 through 2,060 inclusive.

| Prompt | Exact IDs | Exact logits | First / last ID | Draft rounds | Accepted | Checked request s |
|---|---:|---:|---|---:|---:|---:|
| qa0 | 33 | 8,650,752 | 34 / 36096 | 20 | 11 | 5.463 |
| qa1 | 33 | 8,650,752 | 34 / 67951 | 18 | 13 | 4.156 |
| code | 33 | 8,650,752 | 34 / 2093 | 18 | 13 | 4.137 |
| boundary | 15 | 3,932,160 | 2352 / 2261 | 10 | 3 | 3.980 |

`QZ_M5_MSCHK=1` checked **132 verified rows × 40 blocks = 5,280
block outputs** against independent R1 decode, including rejected rows.
All matched on both cards, including GDP state, convolution history,
K/V, index keys, tie counts, normalized hidden and logits. Four ordinary
tail steps also passed MSCHK. The control and checked requests together
took 22.564 s.

### Gate 3 — NextN and CPU

The persistent draft matched R1 on hidden, logits, winner and the new
cache row in all 66 rounds above. The first eight qa0 rounds were at
positions 29, 31, 33, 35, 37, 39, 40 and 41.

| Check | Exact hidden values | Exact logits | Time |
|---|---:|---:|---:|
| `r1_replay --mtp` from R1 block inputs and cache prefix | 24,576 | 2,097,152 | 2.065 s |
| `cpu_tp2 --mtp` from IDs, including trunk and zero-start predictor history | 24,576 | 2,097,152 | 19.765 s |

The block replay also checked the regenerated FP16 cache writes,
attention input and router IDs and weights. Capture and replay commands
are in `tests/mistral5/README.md`.

### Gate 4 — rollback

The test substituted the first target winner for the proposed ID to
force acceptance, or its successor modulo the vocabulary to force
rejection. Both runs executed the real draft, verified both rows and
ran MSCHK. All 33 callbacks per run matched the off control in IDs,
full logits and 33,027,712 bytes of target state per callback. The
comparison covered both cards' GDP, history, tie counters, page maps
and the entire first K/V and index page including sentinel-filled
unused rows. Predictor hidden and its full cache page matched a
single-step control at every callback (188,416 bytes each). The two
runs also matched all 114,610,194 bytes of valid prefix snapshots.

| qa0 case | Proposals | Accepted | Target cycles | Request s |
|---|---:|---:|---:|---:|
| Force accept | 16 | 16 | 16 | 4.108 |
| Force reject | 31 | 0 | 32 | 7.399 |

The reject case finished with one ordinary step. The gate took 13.008 s
including the serial predictor control.

### Gate 5 — sessions

- qa0 → qa1 restored the checkpoint at row 13 inside a WY group.
  Prefill took 63.544 ms. All 33 IDs, 8,650,752 logits and 33,060,864
  bytes of final GDP, history, predictor hidden and nine-layer cache
  matched cold qa1.
- A 34-page pool forced the boundary sequence to host after eight
  predictions. Page-out took 71.8 ms and reload 52.1 ms. Resume reused
  2,053 rows and took 78.450 ms to the next prediction. All seven
  remaining IDs, 1,835,008 logits and 79,140,864 final state and cache
  bytes matched the uninterrupted run. Both session cases took 3.712 s.

### R0 teacher forcing and gate 6

Following P0 `compare.py`, I fed the saved continuations and excluded
each prompt's initial decision. The 58 teacher-forced comparisons took
3.948 s. The first two columns of counts compare each predictor with
its own target. The third compares the two predictors directly.

| Prompt | llama.cpp draft = own target | Mistral5 draft = own target | Equal draft IDs | Mistral5 draft = llama.cpp target |
|---|---:|---:|---:|---:|
| qa0 | 15/20 | 16/20 | 19/20 | 16/20 |
| qa1 | 16/18 | 16/18 | 18/18 | 16/18 |
| code | 9/12 | 9/12 | 12/12 | 9/12 |
| boundary | 3/8 | 1/8 | 7/8 | 2/8 |
| **Total** | **43/58** | **42/58** | **56/58** | **43/58** |

The two differing proposals were at qa0 length 34 and boundary length
2,048. These are report-only comparisons to single-device R0.

The uninstrumented 29-token code prompt took 82.907 ms to prefill and
496.281 ms for 32 steps in 19 target cycles, **64.48 steps/s**. It
accepted **13/18** actual proposals, plus one ordinary tail step. All
33 IDs matched the control. No speed tuning was attempted.

### Run record

`make -j6 lib`, both CPU tools and all 24,576 host workspace layouts
passed. The GPU suite including the CPU replays took **87.958 s** wall
time under a 287 s timeout, including 21.251 s for the one model load.
Each card's workspace was 541,992,192 bytes and free VRAM after load
was 448,790,528 bytes, as predicted. Both MI50s were checked before
whole-model runs and stayed at 110 W. Destruction emptied the allocation
ledger. After exit there were no KFD processes, both cards were idle
and VRAM use returned to the initial 10,911,744 and 10,891,264 bytes.
