# Step 05a: decode megakernel, correct first

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 5. Depends on step 04f.

## Brief

### Goal
Greedy decode runs as **one persistent megakernel per card per token**, the way the other models
decode (`qwen4_cycle.h`, `qwen35_cycle.hip`). All 40 blocks and the head run inside one launch,
with phases separated by grid barriers, and the cross-card sums go through inboxes in the same
kernel. This step is about correctness and structure. Speed is step 05b.

### Work in
The `mistral5` worktree: `m5_cycle.h` (new), `m5_engine.h`, `m5_model.cpp` (decode after
prefill), `m5_order.h`, R1, and the CPU tools.

### Reuse
- **Structure:** qwen4's `qwen4_cycle.h`. Per-card persistent grid sized to stay fully resident;
  a grid barrier between phases; reads and writes through hoisted per-row pointers. Note
  qwen4's lessons from the batching work: hoist row pointers into LDS, and keep
  `-fno-strict-aliasing` on.
- **Exchange inside the kernel:** `quartz/kernels/xchg.h` (inbox writes, local flag polls, writes
  only), following the plan's exchange rule.
- **In-process check mode:** like qwen4's `QZ_Q4_MSCHK`, add `QZ_M5_MSCHK=1`. It runs R1 for the
  same token alongside the megakernel and compares every block's output and state bit for bit,
  stopping at the first difference.
- **Phase order and fusions:** PR #48's `nc_cycle.h` (`refs/pr/48`) as a design reference only.

### Decisions already taken
- **Orders per path.** Decode has one row per step, so its kernels choose their own fastest order
  (lane trees for GEMV, and so on). `m5_order.h` gets separate **decode** entries next to the
  prefill entries. R1 decode and the CPU tools follow the decode entries. In this step, start
  with simple in-kernel versions and pick the orders that 05b's fast kernels will keep, where
  that is already known (SYNC's GEMV lane trees). Changing an order later is allowed, as always.
- GDP decode is the sequential recurrence (one token, 3 Householder steps). MQA decode is dense up
  to 2,048, then indexer + deterministic radix select + sparse attention, as in prefill. The
  router tie rule is lower expert ID wins.
- **Decode continues from the fast prefill's state.** The prefill → decode switch is part of the
  gate.
- MoE in this step: any correct in-kernel form. Rank dispatch and MMVQ come in 05b.

### Gate (each ≤ 5 min; load the model once and run all gates in one process)
1. **Bitwise vs R1** with `QZ_M5_MSCHK=1`:
   - qa0, qa1 and code: prompt plus 32 greedy steps;
   - the boundary prompt: decode across 2,048 → 2,060 (dense to sparse);
   - every block's output, the states and the logits bit-identical, with the same IDs.
2. **R1 = CPU (decode orders):** `cpu_tp2` on qa0 for its decode steps, and block replay on
   two decode rows, bit for bit.
3. **No host loop per block:** one launch per card per token (count the launches).
4. **Speed, for the record:** steps/s on the short code prompt.

### Out of scope
Speed tuning (05b), MTP, sampling, batching, the page pool.

### Rules
GPU use: the MI50s are free; use them when needed and leave them empty after. Exchange rule;
writes only across the link. Local commits only, no attribution lines, every test under
5 minutes.

### Report back (append below)
The commits, the phase layout of the megakernel (phases and barriers per block), the decode
orders chosen, the gate outputs with timings, and the launch count.

## Report

_(Codex appends here.)_

### Result and local commits

**PASS.** Each card ran one persistent kernel per greedy step, including
the vocabulary head. All 110 checked steps matched R1 bit for bit. On
the short code prompt the unchecked path sustained **18.84 steps/s**.
This is the correctness baseline for stage 5. No speed tuning, HIP
graphs, MTP, sampling or batching work was done.

- `3b4aac2` merged local `main` into `mistral5`.
- `67a7562` defined the decode projection orders in `m5_order.h` and
  implemented them in R1 and both independent CPU tools.
- `972194f` added the persistent cycle, engine storage, greedy dispatch,
  in-process differential check and standalone capture support.

### Grid, phases and lifetime

Both MI50s reported one resident workgroup per CU for this kernel.
Each launch used **60 workgroups × 256 threads**. The engine checks
occupancy before launching either grid. Each workgroup hoists the row
pointers into LDS. The layer table is uploaded once at bind time.
The build retains `-fno-strict-aliasing`.

The launch starts by expanding the pinned Q8 embedding into three
streams. The 40-block loop runs on the device. The first decode step
reads the final WY state, convolution history and FP16 caches left by
fast prefill. Subsequent steps continue from the cycle's own state.
The table counts calls to `qz_grid_barrier` on each card. Mixer counts
include the initial HC read, RMS and pack, and the output projection,
TP sum and HC write. FFN counts are additions to the mixer count.

| Phase | Per occurrence | Work between grid barriers |
|---|---:|---|
| Embedding | 1 | Initialize all three streams |
| GDP mixer | 11 | Input (3), projections, convolution and gates, Q/K norms, recurrence, output norm, pack, output projection and exchange (2) |
| Dense MQA mixer | 12 | Input (3), Q/K/V and index key, LayerNorm, cache append, scores, softmax, value product, pack, output projection and exchange (2) |
| Sparse MQA addition | 4 | Pack normalized index input, project query and weights, score visible keys, select |
| Dense FFN | 7 | HC read and RMS, pack, up, activation and pack, down, exchange and HC write |
| MoE FFN | 21 | Pre-mixer shortcut (2), router and latent projection, expert up/down and routed sum, latent RMS and projection (11 total for routed path), shared FFN (7), local join (1) |
| Head | 4 | HC read, RMS, pack, vocabulary projection, then local argmax and winner exchange |

There are 32 GDP mixers, eight MQA mixers, four dense FFNs and 28
MoE FFNs. Both ranks reported **1,069 barriers** through 2,048 visible
keys and **1,101** thereafter. The checker uses the same barriers.
Each position has a range of 2,048 barrier generations, cleared at
request reset. No extra launch resets the grid between tokens.

Each token uses 100 FP32 vector exchanges and one winner exchange.
A grid barrier publishes the local partial before workgroup zero
pushes it. Each writer fences its own stores before the release flag.
The shared `kernels/xchg.h` primitives signal remotely, poll a **local**
flag with a bounded wait and sum in card order. Only writes cross the
link. The receiver consumes its local inbox before the next grid phase.
Sending generation i+2 requires receipt of i+1, which the peer sends
after its final read of i. Alternating slots and monotonically advancing
tickets span prefill, reference calls and decode. Both results are read
before the next launch. Timeout and winner disagreement fail the request.

### Decode arithmetic

- Q8_0 projections, including the decode head, use the native lab
  GEMV lane layout with the existing Q8_0 activation precision. Each
  lane visits eight consecutive signed bytes at a time, with 32 lanes
  for K ≤ 512 and 64 otherwise. Two DOT4s form an exact integer dot.
  Accumulate by FP32 FMA with the product of widened scales, then add
  XOR partners from half width down to one. R1 uses scalar byte products.
  The final prompt head retains the prefill block-32 FMA order.
- MXFP4 up uses 32 lanes and down uses 64. Each active lane owns a
  whole 32-weight dot before scaling. The same descending tree includes
  zero lanes. The CPU reads the original GGUF blocks independently of
  Low2. Router ties favor lower expert IDs. Ten weighted FMAs follow
  router rank order. The shared and latent partials join locally before
  the FP32 card 0 + card 1 sum.
- GDP applies decay once and performs three sequential Householder
  updates. Each column stays in a 32-lane group with four values per
  lane. The FP32 dot combines offsets 16, 8, 4, 1, 2. HC, convolution,
  scalar activations and ordered double norm sums retain R1's rounding.
- MQA appends FP16 K/V and index keys even in the dense region.
  Above 2,048 visible keys the indexer uses the CPU FP32 tree and
  four MSB-first radix passes, taking cutoff ties in position order.
  Sparse QK and value products skip unselected keys but keep original
  time lanes. The half/float dots use offsets 8, 16, 4, 2, 1. Two-pass
  softmax sums groups of eight in order in double.

### Gates

`QZ_M5_MSCHK=1` runs the one-row R1 path from the same token and
incoming state. It saves the reference results, restores GDP inputs and
tie counters, invalidates the new KV rows and logits, then runs the
cycle. It compares both cards in block order, including all three
streams, GDP states and histories, the entire live K/V and index cache,
tie counters, both logit halves and the greedy ID. It reports the first
differing position, block, rank, buffer and byte. A deliberate one-bit
change to the saved R1 stream stopped the request at position 29,
block 0, rank 0, byte 17 (102 vs 103), before emitting a decode ID.
This negative control took 0.288 s.

Decision zero is the prefill prediction. Each short test requested 33
predictions to exercise 32 actual cycle invocations. The 2,046-token
prompt used 14 decode steps, covering lengths 2,047 through 2,060.
No stop IDs shortened the runs.

| Input | Steps | Exact blocks | First / last prediction | Prefill ms | Checked decode ms | Test s |
|---|---:|---:|---:|---:|---:|---:|
| qa0 | 32 | 1,280/1,280 | 34 / 1063 | 143.794 | 7,107.459 | 7.260 |
| qa1 | 32 | 1,280/1,280 | 34 / 1046 | 81.100 | 6,726.614 | 6.815 |
| code | 32 | 1,280/1,280 | 34 / 2093 | 82.272 | 6,719.528 | 6.809 |
| boundary | 14 | 560/560 | 2352 / 2105 | 1,676.788 | 4,369.219 | 6.054 |

All **4,400 blocks**, **28,835,840 decode logits** and **110 greedy
IDs** matched. A separate two-step qa0 check with `QZ_LINK=host` and
HIP peer access disabled in both directions also passed in 0.543 s
(34, 1073, 2731).

- `cpu_tp2 ... qa0 --greedy` computed the graph from prompt and
  generated IDs, verifying every input prediction against the preceding
  CPU argmax. All **33/33 rows and IDs**, including the prompt head and
  all 32 decode steps, matched exactly (8,650,752 logits, 36.770 s).
- `r1_replay ... --decode` reproduced qa0 decision 1 and boundary
  decision 3 (2,049 visible keys) from each block's own inputs.
  **80/80 blocks and 2/2 heads** were exact, including sparse index
  scores and ordered IDs, in 10.594 s. After removing a trace-only
  barrier, the final run matched all 8,812 files from the CPU-checked
  capture byte for byte. The standalone R1 probe documents how to
  produce these inputs with `QZ_M5_MSCHK=1` and `QZ_M5_TAP`.
- An independent linker wrapper counted `hipLaunchKernel` calls beginning
  at the first emitted prediction. With checking and taps off, the code
  prompt produced **32 launches on each card, all 32 m5_cycle**, with
  the same 33 predictions as the checked run. Prefill took 81.840 ms,
  decode took 1,698.821 ms for 32 steps (**18.8366 steps/s**) and the
  test took 1.789 s. Reference launches occur only during diagnostics.

### Test environment

The library, R1 probe and CPU tools built successfully. One GPU process
loaded the immutable TP2 weights once in 20.592 s and bound fresh engine
state for the test cases. Each case had a watchdog below five minutes
including the load. CPU tests had a 270 s timeout. All changes are
local to `mistral5`. The GPU process exited cleanly. Both cards returned
to 0% busy at their initial VRAM baselines of 10,911,744 and 10,891,264
bytes, respectively, with both caps still at 110 W. `nemochonk-hold`
remained inactive. Work stopped at 05a.
