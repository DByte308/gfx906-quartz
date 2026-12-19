# Step 06a: workspace reuse and honest preflight

Phase C, stage 6. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 6. Depends on step 05c.

## Brief

### Goal
Get back the VRAM that the workspaces hold and make the preflight count exactly what will be
allocated, MTP included. Target: **≥ 640K positions with MTP off** (lab 622,592; we are at
627,200) and **≥ 536,576 with MTP on** (lab; our estimate is 487,879). Speed and bits unchanged.

### Where we are (step 05c, per card at 65,536 positions)
Workspace 1,091.5 MB, of which:
- `chunk-activations` 818 MB, sized for a 2,048-row chunk;
- the four GDP workspaces 188 MB (`gdp-input` 70, `gdp-wy` 110, `gdp-tail` 7.6, snapshot);
- `dsa-score-tile` 16.8 MB, `gemm-q8` 14.2 MB, `exchange` 50 MB.
Prefill and decode never run at the same time, and within a prefill layer the GDP, MQA, MoE and
dense stages run one after another.

### Work
1. **One shared workspace arena per card,** as the lab did (`mxfp4-mi50`, P0 memory notes) and as
   qwen4 does for serial stages. Measure the live set of each prefill stage and of decode. Lay
   the workspaces out so that buffers never alive at the same time share bytes. The ledger
   keeps one role per logical buffer and also reports the arena's size and its peak live set.
   No buffer may be read after another stage reuses its bytes: list each alias and the stage
   boundary that makes it safe.
2. **Size by the work:** buffers that scale with chunk rows follow the configured chunk limit;
   check whether a smaller default chunk costs prefill speed (measure 2,048 vs 1,024 on one
   2,048-token prompt). Report, don't change the default unless speed is unchanged.
3. **Preflight with MTP:** count the ninth cache layer and the MTP weights and workspaces when
   `QZ_M5_MTP=1` (the 05c report found the ninth layer missing). Allocate MTP's cache only when
   MTP is loaded.
4. **A default context** when `--max-ctx` is not given (the 04a note): the lab recommends
   499,712 with MTP on. Propose a default in the report; the maintainer decides.
5. **The last slot:** at the maximum accepted context, write and read the final position's K,
   V and index key, and run one decode step that reads it. The lab has a historical last-slot
   discrepancy (`mxfp4-mi50/results/nemo/model/p0/README.md`): check we don't inherit it.

### Gates (each ≤ 5 min; one process where possible)
1. **Bits unchanged:** the 05c checks 1 and 2 (qa0, boundary, three chunk limits) bitwise equal
   to before.
2. **Speed unchanged:** cold prefill at 2,048 / 4,096 and short-code decode within 1% of 04f
   and 05b.
3. **Capacity:** the preflight's maximum with MTP off and on, then create at that maximum and
   check free VRAM matches the preflight's estimate within 64 MiB per card. Both cards equal.
4. **Last slot** as above, MTP off.

### Out of scope
The page pool, prefix cache and sequence store (06b). MTP's forward (stage 7). Precision changes
(a Q8_0 cache stays a stage-10 option).

### Rules
GPU sharing: check both MI50s are idle first (`rocm-smi --showuse --showpids`); Antigravity may
run single-card benchmarks. Wait, never kill. Leave the cards empty. Exchange rule, writes only.
Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The arena layout with each alias and its safety boundary, the memory table before/after,
both maximum contexts, the chunk-size measurement, the default-context proposal, the last-slot
result and the gate timings.

## Report

_(Codex appends here.)_

### Result

Local merge `06c50ef` brought in the brief. Implementation and tests
are in `8f4ca39`. **695,296 positions with MTP off and 536,576 with
MTP storage on**, with zero bytes of prediction error on both cards.
The bitwise, capacity, last-slot and prefill gates passed. Short
decode was within **0.08% of the saved 05b binary** in a paired test.
Both builds fell short of the historical 79.8692 steps/s
figure. The difference from that fixed number exceeds 1%.

**Proposal only.** When the user omits `--max-ctx`, use 640,000
positions with MTP off and the lab's 499,712 with MTP on, capped by
the smaller card's fit. At 2,048 rows this leaves an estimated 576
and 430 MiB free per card respectively. Keep the 2,048-row chunk.
I left the existing automatic maximum selection in place pending the
maintainer's decision. No MTP forward, cache precision change, page
pool, prefix cache or sequence store was added.

### Physical memory and maximum context — PASS

Both MI50s returned 34,321,989,632 free bytes at startup. Preflight
replays the loader's first-fit weight placement, 256-byte alignment,
guarded chunks and 2 MiB direct charges. The measured HIP startup
allowance is 148 MiB, including the 2 MiB difference seen at full
engine create in 05c and again in the initial probe. The fit test also
leaves 32 MiB free for kernel dispatch and private storage. This
allowance remains in predicted free memory. A dedicated allocation
keeps a workspace below 64 MiB from opening a new 256 MiB pool.

| Per-card bytes at 65,536, MTP off | 05c | 06a |
|---|---:|---:|
| Weights including head | 26,393,173,564 | 26,393,173,564 |
| K, V and index keys | 671,088,640 | 671,088,640 |
| GDP state and conv history | 15,826,944 | 15,826,944 |
| Scratch allocations / single arena | 1,091,422,932 | 538,246,952 |
| Layer descriptors, grid control, router ties, TP2 mailbox | 122,416 | 122,416 |
| Workspace including those four roles | 1,091,545,348 | 538,369,368 |
| Total tracked | 28,171,634,496 | 27,618,458,516 |
| Free after create | 5,752,487,936 | 6,486,491,136 |

This saves **553,175,980 tracked bytes (50.68% of workspace)** and
700 MiB of physical VRAM per card. The shared pinned embedding remains
855,638,016 bytes on the host. Both per-card ledgers agreed at each
create. Totals count the physical arena only once.

| Per card at the default chunk | MTP off | MTP storage on |
|---|---:|---:|
| 05c maximum, ninth layer included in estimate | 627,200 | 487,879 |
| Maximum accepted and created | **695,296** | **536,576** |
| Weights | 26,393,173,564 | 27,309,569,596 |
| Cache bytes per position | 10,240 | 11,520 |
| Cache at maximum | 7,119,831,040 | 6,181,355,520 |
| Arena / peak live | 538,246,952 / 537,722,408 | 539,868,968 / 537,771,560 |
| Total tracked | 34,067,200,916 | 34,046,744,028 |
| Predicted free | 37,748,736 | 35,651,584 |
| Actual free, card 0 / card 1 | 37,748,736 / 37,748,736 | 35,651,584 / 35,651,584 |
| Absolute error on each card | 0 | 0 |
| Preflight test / create, s | 0.253 / 20.540 | 0.254 / 21.185 |

In each mode automatic sizing and the explicit maximum agreed,
maximum + 1 was refused, and the C API created at the maximum.
With `QZ_M5_MTP=1` the loader retains block 40, the ninth K and V
planes and a separate ninth index plane. That 137,363,456-byte index
allocation fits in the unused tail of the guarded weight pool at the
maximum. Placement and preflight use the same explicit first-fit
choice. The probe checked the actual projection allocation, last
elements of the draft cache and end of rollback storage. A stripped
file cannot enable MTP storage.

For sizing I reserved four verification rows (target plus three
drafts, as in P0), four logit halves, 49,152 bytes of hidden vectors,
24,576 bytes of input, 6,912 bytes of Q8 input and 47,480,832 bytes
for three rollback copies of GDP state and history. Verification's
70,543,744-byte live set at maximum shares the arena. These are
storage reservations only. Generation still executes the trunk.

### Workspace and lifetimes

All sizes below are bytes per MI50. The physical ledger charges the
arena once. The layout walk prints each logical buffer's offset, extent
and stage mask, checks for overlaps within each stage and reports the
stage sums and peak. It runs for both sizing and binding. The offsets
below are for MTP off, 65,536 positions and a 2,048-row limit.

| Logical role | Offset | Bytes |
|---|---:|---:|
| Chunk rows | 0 | 339,476,480 |
| Decode row and optional trace slots | 0 | 16,377,040 |
| Pending GDP tails | 339,476,480 | 7,612,416 |
| GEMM checks | 347,088,896 | 2,048 |
| Logits | 347,090,944 | 524,288 |
| Head winners | 347,615,232 | 16 |
| GDP input | 347,615,488 | 69,837,120 |
| WY factors | 417,452,800 | 109,839,744 |
| GDP snapshot | 527,292,672 | 494,592 |
| MX panel | 347,615,488 | 47,185,920 |
| MoE offsets / slots / count / jobs | 394,801,408 / 394,965,248 / 395,047,168 / 395,047,424 | 163,840 / 81,920 / 4 / 67,584 |
| Exchange | 347,615,488 | 50,331,648 |
| R1 expert Q8 | 397,947,136 | 69,120 |
| GEMM Q8 | 398,016,256 | 14,155,776 |
| MoE comparison snapshot / errors | 412,172,032 / 538,246,912 | 126,074,880 / 40 |
| Attention scores | 398,016,256 | 2,097,152 |
| Index scores / mask / top-k | 400,113,408 / 400,375,552 / 400,441,088 | 262,144 / 65,536 / 8,192 |
| DSA IDs / score tile | 400,449,280 / 401,497,856 | 1,048,576 / 16,777,216 |
| Decode stripes | 400,449,280 | 262,272 |

The stage sums count required buffers, including diagnostic paths,
without alignment gaps, inactive row padding or unused decode rows.
At 65,536 the sums are GDP 527,262,400, MQA 367,349,760, grouped
experts 520,665,132, MoE including its comparison and shared FFN
**537,722,408** (peak), dense and exchange 411,578,368, head
361,771,024 and ordinary decode 3,643,616. At the MTP-off maximum,
MQA grows to 390,650,880 and decode to 26,944,736. The same arena
still fits. MSCHK writes another 40 × 36,864 bytes of streams within
the reserved trace slots.

- Prefill and serial R1 finish before the persistent grid starts.
  The decode row and block traces can overwrite the chunk rows and,
  for small limits, the tails and check counters. Prefill has committed
  its last WY group and consumed its checks. The next prompt starts
  at zero. In decode, the head reuses top-k IDs for wave winners
  after the last attention block.
- Each prefill row shrank from 399,440 to 165,760 bytes. HC read
  scratch dies at normalization, except during MQA where it has
  dedicated room beside the other MQA fields. The GDP and MQA panels
  are alternatives. Their output pack and any taps finish before the
  router or FFN reuses the panel. A GDP output copy survives the
  reference scan. The MQA cache comparison finishes before two-pass
  heads overwrite the copy. Routing consumes the probabilities before
  expert up. Activation and packing finish before down reuses up.
  Weighted reduction consumes down before dense up, and the optional
  tiled vocabulary check runs after the last FFN. Streams, normalized
  inputs, shortcut, weights, IDs, latents and the shortcut check stay
  outside the union.
- The saved WY tail is separate from input, factors and snapshot.
  All scan consumers and the tail copy precede the output projection.
  This releases the scan region for MMQ, exchange, packing, attention
  or the MoE check. Embedding consumes prompt IDs before sorting reuses
  the assignment slots. MMQ expands up, consumes it, packs down, then
  consumes down and the plan before the weighted kernel writes the
  exchange. The comparison snapshot stays separate through both passes.
- Projection packs expire before attention starts. The next pack waits
  for all attention tiles and taps. The score, mask, ID and tile region
  can also overlap the MoE comparison after those reads. Decode stripes
  replace the prefill DSA tile. Verification input, packed embedding
  and rollback space use idle prefill storage beyond the stripes.
- The two default streams still publish availability after prior local
  readers and producers, then push into the peer's update rows and
  publish delivery on both cards before either consumer. Local reuse
  follows the finish or reference write. Small sends and winners keep
  the dedicated mailbox and the existing ticket or event protocol.
  All cross-link data transfers are writes.

### Bitwise checks and fixes — PASS

The MTP-off maximum served the checked requests, the smaller layouts
and the last-slot test. The temporary harness ran `qz_generate` with
fast prefill and `QZ_M5_MSCHK=1`. All 64 decode steps matched R1 in
all **2,560 blocks**. The callback checked the combined argmax on
every decision. The 126 files for the two prompts (142,861,192 bytes)
matched the saved 05c run, including all 66 IDs, 66 full FP32 logit
vectors and the boundary snapshot on both cards.

| Prompt | Chunk limit | Prefill ms | Checked decode ms | First / last ID | Request s |
|---|---:|---:|---:|---:|---:|
| qa0, 29 | 2,048 | 95.399 | 4,596.980 | 34 / 36096 | 4.693 |
| boundary, 2,046 | 2,048 | 1,403.709 | 5,643.600 | 2352 / 1056 | 7.048 |
| boundary, 2,046 | 512 | 1,734.632 | — | 2352 | 2.430 |
| boundary, 2,046 | 7 | 16,567.218 | — | 2352 | 17.392 |

For 512 and 7 the harness rebound the views and each layer's pending
tail between requests, then guarded the unused end of the allocation.
Each prefill matched the 2,048-row snapshot in all 59 files (74,703,488
bytes of logits, streams, normalized input, GDP state, history, tie
counters and every live K/V/index row). Both also matched the 05c
files including the ID. The guards held on both cards. Independent
R1 prefill at 65,536 matched both first predictions and logit vectors
in 0.665 and 44.282 s.

- The first resize probe left the layer descriptors pointing to tails
  in the original layout. Correcting those pointers exposed a real
  seven-row failure. A full eight-row GEMM store crossed the compact
  row boundary into pending WY data. The next GDP layer's history
  diverged and the ID changed to 5255. Both activation and exchange
  destinations now cover the final store tile (8, 16 or 32 for small
  chunks, rounded to 128 above that). Packing always rounds to 128.
  GDP, sorting, snapshots and attention use their own required extents.
  The host regression in `tests/mistral5/workspace.cpp` checked 24,576
  layouts across all chunk limits, six contexts and both modes in 0.034 s.
- Enabling all comparison modes together initially exhausted the 512
  GEMM status slots. The repeated MoE projections now share the same
  sticky atomic minimum per identical panel, preserving the first
  failing coordinate. The combined qa0 check then passed in 1.086 s,
  covering 444 distinct panels and 33,156,512 values per card, all 32
  GDP, 8 MQA and 28 MoE blocks and the full 05c logit vector.
- The write-only exchange regression delayed each side at 4, 7 and
  2,048 rows in blocks 7 and 22. There were 0 overwrites in 12 trials
  (0.343 s), including both small and bulk traffic.

### Last slot — PASS

At position **695,295** I wrote distinct byte patterns to K, V and
index keys in every trunk MQA layer on both cards. All 24 planes per
card read back correctly, with row zero and the previous row intact.
I repeated the check before each full-length path. Both paths replaced
the tags with their own projections before reading the new row.

With zero prior cache and reset recurrent state, input ID 100 makes
the last MQA layer select the final position on both cards. Its index
score was 0.52712095. Head zero on each rank assigned it probability
0.0063879546 and 0.00036940223 respectively. The full R1 token (5.597 s)
and the persistent decode step (0.137 s) both predicted **1104** and
matched a short control at position 2,079 in **35,672,776 bytes**.
This covered the 40 block outputs, state, history, ties, final K/V/index
rows, selected score, per-head weights and logits on both ranks.
The shorter prefix preserves the final position's lane modulo 32,
eight-key softmax group and top-2,048 zero-score ties. The entire
last-slot test took 6.143 s.

This checks for a position-dependent discrepancy independently of the
serial-versus-batched check in the lab's P0 report. There was no drift
here. P0 used a synthetic suffix with MTP drafts and a different
forward path. Those input and arithmetic differences prevent direct
comparison with its historical IDs. The synthetic test covers addresses
and arithmetic. I did not prefill 695,296 real tokens.

### Speed and chunk choice

Medians of three unprofiled runs at the same 65,536-position
reservation as 04f and 05b. The cold prompts use the lab route
corpus prefixes, zero cached tokens and one prediction. Short code
uses 29 input tokens, the prefill prediction and 39 decode steps.

| Cold prompt | Chunk | Median prefill ms | tok/s | 04f tok/s | ID |
|---|---:|---:|---:|---:|---:|
| 2,048 | 2,048 | 1,404.589 | 1,458.078 | 1,432.521 | 4091 |
| 4,096 | 2,048 | 3,021.099 | 1,355.798 | 1,330.923 | 1476 |
| 2,048 | 1,024 | 1,552.484 | 1,319.176 | — | 4091 |

Prefill gained 1.78% and 1.87% against 04f. Halving the limit
cost **9.53%** on the same 2,048-token input. At 65,536 with MTP off,
the arena sizes for limits 2,048 / 1,024 / 512 / 7 are 538,246,952 /
273,227,560 / 140,717,864 / 21,492,736 bytes. The 1,024-row preflight
would allow 721,408 positions off or 560,128 on.

The C API measured 508.564 ms for 39 steps, **76.6866 steps/s**,
3.98% below the historical 05b measurement. I ran two paired controls
using the saved 05b `final.so` and the new build against the same
loaded weights. Each alternated old/new, new/old, old/new.

| Control | 05b median steps/s | 06a median steps/s | Change |
|---|---:|---:|---:|
| Timing process | 76.5559 | 76.5649 | +0.012% |
| Original 05b driver | 76.5906 | 76.5341 | −0.074% |

The original driver measured 509.201 and 509.577 ms respectively.
All six runs produced the same 40 IDs. An early layout put the expert
packs behind a separate pointer in decode, increasing private storage
from 384 to 392 bytes per thread. The final layout keeps 05b's row
intact in idle prefill space. The resident grid remains 120 × 256 with
128 VGPRs and 384 private bytes per thread. The paired results show
no measurable workspace regression against 05b. The cause of the
lower absolute speed relative to the earlier session remains unknown.

### Run conditions

The TP2 library and both standalone tests built successfully.
`rocm-smi --showuse --showpids` ran before whole-model calls and
timings. I waited for another process using both cards to finish.
Both cards stayed at 110 W. No service was started or restored.

I used one weight load per process and reused it across the cases
within each run. Seven loads in total were needed during development.
The first probe checked metadata presence instead of the skipped
tensor's device pointer. The next two exposed the stale tail binding
in the harness and the GEMM padding bug. The corrected maximum run
finished its gates at 59.630 s. A subsequent test-only attempt to
shrink that live cache failed to reallocate, so the original timing
reservation needed a fresh create. The separate MTP weight set ran
in 21.897 s. The 65,536 timing and R1 process ran for 93.025 s including
the initial combined-check limit failure. The final 05b driver A/B and
corrected combined check took 26.292 s including loading. All tests
were under five minutes. Device and pinned-host ledgers were empty
after C API destruction. After the final test there were no KFD PIDs,
both cards were idle and VRAM use was back to 10,911,744 / 10,891,264
bytes on buses 43 / 63.
