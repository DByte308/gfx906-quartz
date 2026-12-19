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

### 2026-12-19 — Both gates passed. Phase A is closed.

Local `mistral5` commits include `bbefc4a` (merge of local `main` at
`771c4e7`), `1855171` (CPU TP2 oracle, shared replay graph and R0
reporting) and `5e1218d` (standalone exchange regression). The old
exchange exists only in the test. R1 is unchanged from 03c.

#### 1. Exact logits from the token IDs

`tests/mistral5/cpu_tp2.cpp` starts a fresh process per prompt with
the unsliced GGUF and the frozen `.i32` and `.force` files. It builds
its own embeddings, zero-initialized recurrent state and history,
causal attention, FP16 caches and sparse selections. Only after
computing all logits does it open the R1 files for comparison. I used
the accepted `build/step03c/run1/taps` from the fixed exchange.

The graph is shared with the block replay in `cpu_tp2.h`. It uses P0
llama.cpp `574eca8` CPU primitives and two half-width contractions summed
in card order. Processing all tokens of one layer together keeps the
boundary run short. The executable declines P0's optional batch matmul
paths so ggml uses single-token vector dots. One worker owns each
token's ten-term expert sum in router order. No lab files changed.

The build command is in the tool header. I ran
`timeout -k 3s 275s build/step03d/cpu_tp2 "$model" "$r0" build/step03c/run1/taps "$prompt"`
with ten CPU threads and GPUs hidden. Each wall time includes startup
and model loading.

| Prompt | Bit-identical rows | Argmax | FP32 logits checked | Wall time |
|---|---:|---:|---:|---:|
| qa0 | 21/21 | 21/21 | 5,505,024 | 8.287 s |
| qa1 | 19/19 | 19/19 | 4,980,736 | 4.098 s |
| code | 13/13 | 13/13 | 3,407,872 | 3.522 s |
| boundary | 9/9 | 9/9 | 2,359,296 | 114.436 s |
| **Total** | **62/62** | **62/62** | **16,252,928** | |

All nine boundary decisions from 2,046 through 2,054 passed, including
IDs 2352 and 1264 at the first two positions. A one-bit change to a
scratch copy of `qa0.20.logits[0]` was caught in 4.092 s with 21/21
argmax still equal. The shared graph also passed the original replay
on 360 blocks and 9 heads for the short prompts (6.633 s) and another
360 blocks and 9 heads for boundary (9.526 s). The whole-width negative
control still failed at block 0 on 2,291 values (0.108 s).

`python3 -B tests/mistral5/r0_compare.py --gate tp2 build/step03c/run1/taps`
passed in 1.864 s. The TP2 profile reports argmax differences and gates
only the median. The default strict profile retains its previous rule.
A scratch copy with negated qa0 logits failed the TP2 floor in 0.700 s.

```text
R0 SHA-256 PASS  3616 files (3608 tensors, 8 inputs)
qa0       argmax 21/21
qa1       argmax 19/19
code      argmax 13/13
  boundary.0.logits  length=2046 R0=1335 dump=2352 R0 gap=0.2416878  reported
  boundary.1.logits  length=2047 R0=1322 dump=1264 R0 gap=0.3978930  reported
  boundary.8.logits  length=2054 R0=1761 dump=1413 R0 gap=0.0260115  near-tie
boundary  argmax 6/9
Target argmax 59/62  outside near-ties 2  median logit cosine 0.999854
TP2 gate PASS  (median >= 0.9998, R0 argmax reported only)
```

#### 2. Race in the old exchange

**Card 0 reused its mixer partial while card 1 was still reading it.**
The entry barrier in the old `reduce(D)` made both producers ready.
Card 1's `hipMemcpyPeer` copied 3,072 floats from `card[0].b->part`
to `card[1].b->peer`. On this HIP runtime the call could return to
the host before the source read finished. Card 0's local sum and HC
write could finish, then `ref_expert_sum` in `experts()` overwrote
`part[0..767]` with the next routed latent partial. The next barrier
was at entry to `reduce(LATENT)`, **after** that overwrite.

A 0.221 s timing probe delayed the second destination's default stream.
The two calls returned in 0.011 ms with a 14.447 ms delay still in
flight. All 768 overwritten values appeared in the peer buffer. Moving
the delay past the copies and before the sum gave zero mismatches.

`tests/mistral5/exchange_race.cpp` keeps the original buffers through
`update`, the copy order and default streams. It delays rank 1 for
24 million GPU clocks immediately before its copy or direct read.
The mixer partials are tagged 1 and 2. The real expert-sum kernel
reuses the first 768 entries for 11 and 12. On failure rank 1's peer
buffer contains 11 in exactly that prefix and 1 in the rest. Its mixer
sum starts with 13 while rank 0 has 3. The first diagnostic read comes
after reuse. No extra synchronization protects the disputed read.

I used the GGUF's HC mix and write weights for blocks 7 and 22 and a
controlled FFN projection of the reduced latent. Both final FFN sums
were 47 throughout. The earlier mixer error survived the HC writes.
Block 7 differed in 768 values per stream. Block 22 differed in
768 + 768 + 0, reproducing the **1,536** differences from 03c.
The third block-22 attention write weight is about 5.65e−15, so its
contribution rounded away on the test input.

The standalone command is `exchange_race "$model" MODE` with the two
MI50s, `QZ_TP=2 QZ_DEVICES=0,1 QZ_LINK=p2p` and a 20 s timeout per
mode. Three forced trials per block gave the following results.

| Mode | Reader | Wait before reuse | Overwrites | Exit | Wall time |
|---|---|---|---:|---:|---:|
| `old` | Peer copy | No | 6/6 | 1 | 0.286 s |
| `new` (`92de275`) | Direct peer read | Yes | 0/6 | 0 | 0.290 s |
| `copy-wait` | Peer copy | Yes | 0/6 | 0 | 0.282 s |
| `read-no-wait` | Direct peer read | No | 6/6 | 1 | 0.296 s |

Both controls isolate the missing wait. In `92de275` the second
`sync()` waits for both direct-reading sums before either rank can
launch the next producer.

**Phase B exchange rule.** Publish a partial only after its producer
has finished. Keep that generation of the source buffer live until
every peer has signaled completion of its last read. A copy submission
or the local rank's own completion cannot release the source for reuse.

#### GPU handback

I stopped `nemochonk-hold` before each GPU session. The exit handler
waited for both cards to clear before running
`bash build/nemo/model/restore.sh` from
`/home/iacopo/projects/mxfp4-mi50` and verified the loaded PID against
the active unit. Both cards had 32,741 MiB free before the last restore.
Both power caps remained at 110 W.

```text
{"status": "loaded", "pid": 1212781, "context": 33024, "seconds": 18.06}
MainPID=1212781
ActiveState=active
43 free MiB 171
110000000
63 free MiB 171
110000000
```
