# Step 05c: phase B check

Phase B, end. Plan: [mistral5-plan.md](../mistral5-plan.md), phases and test rules.
Depends on step 05b.

## Brief

### Goal
Phase B's one general check, short: the fast prefill and the fast decode together, through
the C API, on the fixed prompt set, against R1 and the CPU two-card run. Nothing new is built.
If a check fails, find and fix the cause in this step (fix bugs first).

### Checks (one process, one model load, all of them ≤ 5 minutes in total)
1. **End to end vs R1:** qa0, qa1, code and the boundary prompt, each prefilled by the fast path
   and decoded 32 steps by the megakernel through the C API (`qz_generate`), with
   `QZ_M5_MSCHK=1` on decode. Same IDs as R1, every decode block exact.
2. **Chunking does not change bits:** the boundary prompt prefilled with chunk limits 2,048,
   512 and 7: identical logits and states before the first decode step.
3. **R1 = CPU:** `cpu_tp2` on qa0's prompt plus 8 decode steps, bitwise (the reports of 04f and
   05b cover the rest).
4. **R0 report:** median and worst logit cosine against llama.cpp for the P0 set, with the
   0.9998 floor. Report only.
5. **Repeatability:** the same request three times in one process: identical IDs and logits
   (no stale state between requests).
6. **Memory snapshot:** `qz_mem()` per card after create at 65,536 positions: weights, K/V,
   state, each workspace by role, free. Both cards equal? Compare with step 04a's numbers and
   name every role that grew since then. Then the largest `--max-ctx` the preflight accepts,
   MTP off and on. This is a number for stage 6, not a gate.

### Out of scope
Any optimization. Stage 6 work.

### Rules
GPU use: check both MI50s are idle first (`rocm-smi --showuse --showpids`). Antigravity may
be running single-card microbenchmarks; wait for it, never kill it. Leave the cards empty.
Local commits only, no attribution lines.

### Report back (append below)
Pass/fail per check with timings, the cosine figures, the memory table with the roles that grew,
and the two maximum contexts.

## Report

_(Codex appends here.)_

### Result

**All phase B gates passed in 124.471 s wall time**, including startup,
one model load, all comparisons and teardown. Local merge `3f52805`
brought in the brief. The engine and tests from 05b ran unchanged.
The only tracked change for 05c is this report.

A temporary in-process harness called the C API, the CPU TP2 routines
and the R0 comparator. The suite had a 289 s timeout and 3 s grace.
Creation took 19.641 s, including 19.386 s for the weights. The same
context served all 13 requests. Both MI50s were idle before startup.
`rocm-smi --showuse --showpids` ran before each whole-model call and
found no other process. Destruction took 0.019 s and cleared both
device and host ledgers. After exit there were no KFD processes.
Both MI50s were 0% busy with 110 W caps and their original idle
VRAM usage of 10,911,744 and 10,891,264 bytes.

### End to end through the C API — PASS

One `qz_create` at 65,536 positions, one context and four
`qz_generate` calls with fast prefill and `QZ_M5_MSCHK=1`. Each request
emitted the prefill prediction and then ran exactly 32 megakernel
steps per card, without stop IDs or prefix reuse. The callback joined
both logit halves and checked every emitted ID against the argmax.
I also ran the R1 chunk prefill modes on each prompt in the same
context to compare decision zero independently.

| Input | Tokens | First / last ID | Exact decode blocks | Fast prefill ms | Checked decode ms | Checked request s | R1 prefill request s |
|---|---:|---:|---:|---:|---:|---:|---:|
| qa0 | 29 | 34 / 36096 | 1,280/1,280 | 96.382 | 4,606.471 | 4.703 | 0.664 |
| qa1 | 28 | 34 / 67951 | 1,280/1,280 | 79.198 | 4,555.304 | 4.635 | 0.643 |
| code | 29 | 34 / 2093 | 1,280/1,280 | 79.894 | 4,571.193 | 4.651 | 0.667 |
| boundary | 2,046 | 2352 / 1056 | 1,280/1,280 | 1,426.897 | 5,886.907 | 7.314 | 44.478 |

All **132/132 IDs** and **34,603,008 logits** matched bitwise across
the four prefill predictions and 128 decode steps. MSCHK verified
**5,120/5,120 blocks** including the streams, GDP state and history,
live K/V and index keys, and router tie counters. The boundary run
covered 2,047 through 2,078 visible keys. Timings include validation
and callback readbacks.

### Chunk limits — PASS

At the first callback, before decode, I saved the 2,046-token prompt's
full vocabulary logits and both cards' complete GDP state, convolution
history, live K/V and index keys, final HC streams, normalized head
input and tie counters. The 2,048 baseline was the checked request
above. For the two prefill-only requests I changed the context's
`QZ_M5_TEST_CHUNK` limit between calls. Each returned ID 2352 and
matched all 59 files (**74,703,488 bytes**) exactly.

| Limit | Chunks | Prefill ms | Byte comparison s |
|---|---:|---:|---:|
| 2,048 | 1 | 1,426.897 | baseline |
| 512 | 4 | 1,772.357 | 0.012 |
| 7 | 293 | 16,644.270 | 0.013 |

### CPU TP2 and repeatability — PASS

- **CPU TP2, 13.646 s.** Called the existing `cpu_tp2` inference and
  comparison routines in process with nine decision rows. The CPU
  used the original GGUF, the qa0 prompt and eight feedback IDs.
  All **9/9 argmax IDs and 2,359,296 logits** were identical to the
  checked output. The CPU also verified the predictions used as inputs.
- **Repeatability, 0.518 / 0.519 / 0.518 s.** Three consecutive fast
  qa0 requests with MSCHK off, after the boundary runs, each matched
  the original checked request for every one of 33 IDs and 33 full
  logit vectors, **34,603,140 bytes per request**. Comparisons took
  0.007 / 0.007 / 0.006 s. No reset outside the engine was used.

### R0 comparison — reported, median above floor

All 3,616 files matched the SHA-256 hashes in the R0 inventory. Each
greedy input prefix matched the P0 forced IDs exactly for all traced
rows, so the captured logits compare identical token histories.
`r0_compare.py`'s TP2 comparison covered 62 decisions in 0.657 s
including verification. The **median was 0.9998351535** against the
0.9998 floor. The **worst was 0.9007224844**, boundary decision zero.

| Prompt | Argmax matches | Median cosine | Worst cosine |
|---|---:|---:|---:|
| qa0 | 21/21 | 0.9998590099 | 0.9984927313 |
| qa1 | 19/19 | 0.9999290554 | 0.9972645436 |
| code | 13/13 | 0.9997935731 | 0.9830463907 |
| boundary | 6/9 | 0.9970997210 | 0.9007224844 |

The three R0 argmax differences were all on boundary. At lengths
2,046, 2,047 and 2,054 the R0 → TP2 IDs were 1335 → 2352,
1322 → 1264 and 1761 → 1413. R0 top-two gaps were 0.2416878,
0.3978930 and 0.0260115 respectively. Only the last was a near-tie.
Argmax against single-device R0 is informational.

### Memory at 65,536 positions

`qz_mem()` immediately after create showed **identical device ledgers**
on both MI50s, with 28 roles per card, 3,044 device allocations in all
and 855,638,016 bytes of pinned host embedding in two shared allocations.
The snapshot took 52 µs. Each card held 26,393,173,564 bytes of weights
including the head, 671,088,640 bytes of reserved K/V and index
storage, 15,826,944 bytes of GDP state and history, and 1,091,545,348
bytes of workspace. Free VRAM fell from **5,664 to 5,486 MiB** per card.

The 04a column comes from the 65,536-position ledger captured for that
step. Values are bytes per card, with `mistral5/` omitted. A zero in
04a means a new role. The old four-byte `router-tie` flag is shown
against its replacement, `router-ties`.

| Role | 04a bytes | 05c card 0 | 05c card 1 | Change per card |
|---|---:|---:|---:|---:|
| `weights` | 25,965,354,556 | 25,965,354,556 | 25,965,354,556 | 0 |
| `head` | 427,819,008 | 427,819,008 | 427,819,008 | 0 |
| `keys-f16` | 268,435,456 | 268,435,456 | 268,435,456 | 0 |
| `values-f16` | 268,435,456 | 268,435,456 | 268,435,456 | 0 |
| `index-keys-f16` | 134,217,728 | 134,217,728 | 134,217,728 | 0 |
| `gdp-state` | 12,582,912 | 12,582,912 | 12,582,912 | 0 |
| `conv-history` | 3,244,032 | 3,244,032 | 3,244,032 | 0 |
| `chunk-activations` | 818,036,736 | 818,053,120 | 818,053,120 | +16,384 |
| `exchange` | 50,331,648 | 50,331,648 | 50,331,648 | 0 |
| `tp2-inbox` | 0 | 98,688 | 98,688 | +98,688 |
| `cycle-control` | 0 | 48 | 48 | +48 |
| `cycle-layers` | 0 | 23,360 | 23,360 | +23,360 |
| `gdp-input` | 0 | 69,837,120 | 69,837,120 | +69,837,120 |
| `gdp-wy` | 0 | 109,839,744 | 109,839,744 | +109,839,744 |
| `gdp-snapshot` | 0 | 494,592 | 494,592 | +494,592 |
| `gdp-tail` | 0 | 7,612,416 | 7,612,416 | +7,612,416 |
| `gemm-checks` | 0 | 2,048 | 2,048 | +2,048 |
| `gemm-q8` | 0 | 14,155,776 | 14,155,776 | +14,155,776 |
| `moe-plan` | 0 | 313,348 | 313,348 | +313,348 |
| `router-ties` | 4 | 320 | 320 | +316 |
| `attention-scores` | 2,097,152 | 2,097,152 | 2,097,152 | 0 |
| `index-mask` | 65,536 | 65,536 | 65,536 | 0 |
| `index-scores` | 262,144 | 262,144 | 262,144 | 0 |
| `index-top-k` | 8,192 | 8,192 | 8,192 | 0 |
| `dsa-score-tile` | 0 | 16,777,216 | 16,777,216 | +16,777,216 |
| `dsa-id-tile` | 0 | 1,048,576 | 1,048,576 | +1,048,576 |
| `logits` | 524,288 | 524,288 | 524,288 | 0 |
| `head-exchange` | 16 | 16 | 16 | 0 |
| Total tracked | 27,951,414,864 | 28,171,634,496 | 28,171,634,496 | +220,219,632 |
| Free after create | 5,939,134,464 | 5,752,487,936 | 5,752,487,936 | -186,646,528 |

The four new GDP workspaces account for 187,783,872 bytes of growth.
The activation row gained eight bytes of padding for 16-byte alignment.
The remaining increases are the two GEMM buffers, the two DSA tiles,
the MoE plan, per-layer tie counters, the TP2 inbox and the two cycle
buffers. The ledger counts requested bytes. HIP free memory reflects
arena reuse and rounded physical allocations, so the two deltas differ.

### Context preflight

The planning check took 0.374 s. Before loading, both cards reported
34,321,989,632 free bytes. I used the GGUF placement hooks, the actual
P2P inbox charge and the current arena planner, without allocating the
maximum contexts. For each plan I checked the cutoff and the next
position on both cards.

| Plan | Max positions | Bytes needed at max | Bytes at max + 1 |
|---|---:|---:|---:|
| MTP off, current preflight | **627,200** | 34,319,892,480 | 34,324,086,784 |
| MTP weights, current preflight (8 MQA layers) | 548,864 | 34,321,989,632 | 34,328,281,088 |
| MTP weights, estimated with all 9 MQA layers | **487,879** | 34,321,989,632 | 34,328,281,088 |

**MTP caveat.** The current C API rejects MTP at creation. With block 40
included, the weight planner counts 27,309,569,596 bytes per card.
`preflight()` uses `per_pos` for logging, while `card_plan::need()`
visits a fixed eight MQA layers. The raw 548,864 therefore omits the
ninth cache. For the 487,879 estimate the probe extended just the
K, V and index planes by one layer in the same allocation order,
giving 11,520 bytes per position instead of 10,240. This estimates
storage for the draft block with today's workspace. It does not test
MTP execution or include any future verification buffers. No capacity
or MTP implementation changed in this step.
