# Step 09a: TP4

Phase D, stage 9. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 9. Depends on step 08b.

## Brief

### Goal
Mistral5 at four cards: `make tp4` builds it, it runs correctly as four virtual cards on our two
MI50s (`QZ_TP=4 QZ_VIRT=2`), and a CPU four-way run checks its arithmetic. This machine has only
two MI50s (maintainer decision: build and check here; the four-GPU run comes later elsewhere).
Speed is not measured: the virtual cards share each GPU.

### Design: tensor split across four, as the codebase does it
`docs/architecture.md`, "Four cards": `QZ_NC` from `core/nc.h`, one inbox slot per peer
(`kernels/xchg.h`), sums `(p0 + p1) + (p2 + p3)` in card order on every card, **two hops**
(pair partner `me ^ 1`, then cross partner `me ^ 2`) so no GPU writes to two peers at once, head
merge with `qz_xfold` (max, lower ID on ties). qwen35 and inkling2 are the examples
(`qwen35_tp.h`, `ink2_tp.h`). (Qwen4's four cards are a two-pair pipeline instead; we follow the
tensor split, as PR #48 did.)

The four-way split (`m5_tp.h` for `QZ_NC=4`), following the TP2 decisions:
- MQA: 4 Q heads per card; the KV head and the indexer replicated.
- GDP: 6 heads per card, `ssm_norm` split with its heads.
- Experts: rows split, 1,024 × 768 up and 768 × 1,024 down per card. PR #48's note on LDS sized
  for 1,024 values per expert applies here: check the MoE kernels at the new shapes.
- `ffn_latent_up` split by contraction (192 per card), joined with the shared expert's sum.
- Output head split by vocabulary (65,536 rows per card). The host embedding: one copy for all.
- **Precision as TP2:** FP32 partials (PR #48 uses FP16 all-reduce: not taken).

### Orders
Every split contraction at four cards sums `(p0 + p1) + (p2 + p3)`. R1 at `QZ_NC=4` and a CPU
`cpu_tp4` (generalize `cpu_tp2` and `r1_replay` to N splits) follow it. Within a card each
kernel keeps its TP2 order on its smaller slice where the slice shape allows; where a kernel needs
a different tile at the new shape, record the order in `m5_order.h` per card count.

### Gates (each ≤ 5 min)
1. **Builds:** `make` and `make tp4` both build; `make tp4 XCHECK=1` builds.
2. **TP2 unchanged:** the TP2 library's 07c bits check, short form (qa0 + boundary), bitwise.
3. **Memory:** the TP4 preflight per card (weights, cache, workspace), the maximum context at four
   cards with MTP off and on, and the per-GPU total under `QZ_VIRT=2` (two cards per MI50).
4. **TP4 = CPU:** with `QZ_TP=4 QZ_VIRT=2`, qa0 prompt + 8 greedy steps: logits bitwise equal to
   `cpu_tp4`; decode blocks = R1 at `QZ_NC=4` (`QZ_M5_MSCHK=1`).
5. **TP4 vs TP2:** qa0, qa1, code (32 steps), boundary: greedy IDs equal except where a near-tie
   breaks (report each divergence with its top-2 gap).
6. **XCHECK:** `build/tp4chk` on qa0: zero stores to a second peer within one step, zero
   overlapping copies to two peers.
7. **MTP at four cards:** qa0 with `QZ_M5_MTP=1`: same IDs as TP4 MTP off.

### Rules
The MI50s are free; leave them empty. Exchange rule, writes only, two hops. Local commits only,
no attribution lines, every test under 5 minutes (a virtual-card run is slow: cut the prompts
and step counts to fit).

### Report back (append below)
The split table with per-card shapes, the order entries added, the gates with timings, the
TP4-vs-TP2 divergences with gaps, the memory numbers, and what the four-GPU run must check later.

## Report

_(Codex appends here.)_

### 09a results

Merged local `main` in `9817fdf`. Implementation and CPU tools are in
`3e29953` on `mistral5`. Changes are confined to the architecture and
its tests. All three builds passed. TP2 retained the 07c bits. Virtual
TP4 passed the CPU, R1, XCHECK and MTP checks.

**Gate 5 has one qualification.** On identical histories the same two
candidates traded places at qa0 row 30 and boundary row 10. The latter
had a TP2 gap of 0.370700. I flag that as a wider flip for review. The
brief gives no numeric near-tie threshold. The previous 0.1 criterion
for R0 was retired in 03d. I did not count the wider flip as a narrow
tie or change the arithmetic to make the IDs agree.

### Layout and arithmetic

The existing `m5_tp.h` maps contiguous quarters with `QZ_NC=4`,
including the individual repeats within GDP and each expert. I checked
the loader ledger and bound shapes. Matrix sizes below are rows × input
columns on **one rank**.

| Tensor or operation | TP4 shape and ownership |
|---|---|
| MQA | Four 256-wide queries, Q 1,024 × 3,072, output 3,072 × 1,024. K and V each 256 × 3,072, one KV head and the full 4 × 128 indexer replicated. |
| GDP | Six heads. Q 768 × 3,072, K 2,304 × 3,072 and V 1,152 × 3,072 across three updates. Gate 384 × 3,072, output 3,072 × 384. |
| GDP parameters | Conv 4,224 × 4, alpha 6 × 3,072, beta 18 × 3,072, A and dt six each, `ssm_norm` 384 with the heads. FP32 state 6 × 128 × 64. |
| Dense FFN | Up and down each 3,072 × 3,072, split on up rows and down columns. |
| MoE | All 512 experts on each rank. Per expert up 1,024 × 768 and down 768 × 1,024. Router 512 × 3,072 replicated, ten selected. |
| Shared expert and latent | Shared up 1,024 × 3,072 and down 3,072 × 1,024. Replicated latent down 768 × 3,072. Latent up 3,072 × 192, added locally to shared down before their joint reduction. |
| Head, embedding, NextN | 65,536 × 3,072 output shard. One pinned host Q8_0 embedding for all four ranks. NextN EH 3,072 × 6,144 replicated, with the same MQA, MoE and vocabulary splits as the trunk. |

- `m5_order.h` records `splits` and the FP32 `cross_card` tree
  `(p0 + p1) + (p2 + p3)`. R1, prefill, decode, draft, verify and
  both CPU tools use that order. Routed down reduces the ten weighted
  local results first. No partial is narrowed to FP16.
- `latent_up_prefill` keeps `block32_fma`. The 192-column slice ends
  halfway through a 128-column tile. Its four-row kernel accumulates
  exactly six signed 32-weight block dots per output with one FP32 FMA
  per block, in increasing K. Other prefill orders stay unchanged.
  Decode keeps the 64-lane Q8 tree and MXFP4 up/down trees of 32/64
  lanes. Down has 32 active blocks and 32 zero lanes at TP4.
- Fixed the small MoE pack to use one 1,024-value workgroup per
  selected expert at TP4, two at TP2. The MMQ panels, output strides
  and expert buffers use the local width. All eight MQA waves still
  stage K/V and reach the barriers, with only four waves storing heads.
  The NextN pack still fits the full 6,144 inputs.
- Each receiver has a slot per peer. Hop 1 writes to `me ^ 1`, hop 2
  sends the ordered pair sum to `me ^ 2`. Winners use `qz_xfold`
  with lower global ID on a tie. Reads are local. Prefill and R1
  publish after production and wait on reader-release and delivery
  events at each hop. Persistent grids fence writes, signal the one
  partner and wait on local flags. A grid barrier separates hops.
  The alternating slots cannot be overwritten until the intervening
  exchange has acknowledged consumption. Verification uses a flag
  per 256 columns for both rows. Draft and target have distinct flags.
  No inter-card host copy is needed.
- Under `QZ_VIRT=2`, ranks 0/2 run on MI50 0 and 1/3 on MI50 1.
  Persistent grids use separate streams with 30 alternating CUs each
  and grid sizes based on those CUs. Default-stream work drains before
  those launches, and the grids drain before their results are used.

### Builds and memory

`make -j12`, `make -j12 tp4` and `make -j12 tp4 XCHECK=1` all
succeeded. Final concurrent incremental builds took 20.75–21.89 s
each. The final ordinary TP2 and TP4 HIP fat binaries compared byte
for byte with the ones used for the passing runs. I reran XCHECK
after moving the head's end marker past the system fence. The CPU
builds of `cpu_tp4` and `r1_replay` with `-DQZ_NC=4` and
`-ffp-contract=off` took 1.501 and 1.721 s.

Preflight took 0.324 s for both settings. The available memory was
34,321,989,632 bytes per MI50. Counts below are bytes. The pinned
855,638,016-byte embedding is counted once on the host. The KV and
index caches are paged in groups of 64 positions.

| Per TP4 rank | MTP off | MTP on |
|---|---:|---:|
| Q8_0 | 1,176,502,272 | 1,216,819,200 |
| MXFP4 Low2 | 11,274,289,152 | 11,676,942,336 |
| E8M0 | 704,643,072 | 729,808,896 |
| FP32 | 180,361,276 | 186,806,332 |
| Total weights | 13,335,795,772 | 13,810,376,764 |
| Cache per position | 10,240 | 11,520 |
| Cache at 8,192 | 83,886,080 | 94,371,840 |
| Workspace, chunk 2,048 | 525,789,992 | 526,625,576 |
| Planned total at 8,192 | 14,323,548,160 | 14,728,298,496 |
| One rank per GPU, maximum context | 1,048,576 | 1,048,576 |
| Cache at that maximum | 10,737,418,240 | 12,079,595,520 |
| Planned total at that maximum | 25,060,966,400 | 26,809,991,168 |

The one-rank estimate uses the measured free memory and reaches the
training limit in both modes. Defaults remain 640,000 and 499,712,
clamped to fit. The plan includes the arenas, rounding, inboxes,
state and a conservative 148 MiB startup charge per rank. The fit
test additionally reserves 32 MiB per rank for dispatch.

| Two ranks per physical MI50 | MTP off | MTP on |
|---|---:|---:|
| Planned GPU total at 8,192 | 28,647,096,320 | 29,456,596,992 |
| Maximum context and clamped default | 273,408 | 212,992 |
| Cache per rank at virtual maximum | 2,799,697,920 | 2,453,667,840 |
| Planned GPU total at virtual maximum | 34,246,492,160 | 34,254,880,768 |
| Free before dispatch reserve | 75,497,472 | 67,108,864 |

Preflight sums the two ranks sharing a GPU. It accepted the virtual
maxima and rejected one more position in each mode. The actual
8,192-context load with MTP storage left 5,016,387,584 bytes free
on each MI50, a delta of 29,305,602,048. All maxima above are
capacity calculations. I did not allocate the maximum contexts.

### Correctness gates

The 07c-style probe used `qz_create` and `qz_generate` from the
selected `libquartz.so`, checked the model vtable, gathered the whole
vocabulary at each callback and checked the page map. One MTP-capable
load served the cold off/on requests in each process. I cleared the
prefix and live pages between requests and selected the corresponding
target or speculative path. The ordinary TP4 process used `QZ_TP=4 QZ_VIRT=2 QZ_LINK=p2p`. Times are wall times for the gates only.

1. **TP2 regression.** The first run stopped at qa0 position 29,
   block 0, rank 0, stream byte 0 (R1 104, cycle 103). Including
   `kernels/xchg.h` earlier had exposed the GEMV definitions to FP
   contraction. Moving the include inside `#pragma clang fp contract(off)`
   restored separate rounding. The cycle ISA went from 307 to 271
   FP32 FMAs and from 423/405 to 477/459 multiplies/adds. The rerun
   passed in 76.379 s including 21.324 s load. Both prompts matched
   the 07c snapshots for all 33 IDs, every FP32 logit and the initial
   and final trunk and applicable NextN state/cache bytes. The 2,048
   runs used MSCHK. Limits 512 and 7 reproduced those bytes. TP2 CPU
   qa0 also matched 9/9 decisions and 2,359,296 logits in 15.610 s.
2. **TP4 against CPU and R1.** The ordinary TP4 process took 39.583 s
   including 25.140 s load. With `QZ_M5_MSCHK=1`, qa0's 29-token
   prompt and eight greedy steps took 1.702 s. All 8 × 40 decode
   blocks on all four ranks matched R1, including the streams, GDP
   states and histories, router ties, cache rows, logits and winners.
   `cpu_tp4 model.gguf id-dir tap-dir qa0 --greedy8` matched 9/9 IDs
   and all 2,359,296 FP32 logits bitwise in 16.038 s using the GGUF
   and IDs. The same nine rows matched the ordinary greedy path.
3. **MTP.** With `QZ_M5_MTP=1` and MSCHK, qa0 took 7.630 s.
   All 33 IDs and 8,650,752 logits matched TP4 off. The verifier
   ran 20 proposals with 11 accepted, 21 target cycles and 62 checked
   head merges including drafts and both verification rows.
4. **XCHECK.** The final `build/tp4chk` process took 28.673 s
   including 19.773 s load. Qa0 off/on took 0.694/0.581 s and
   matched the ordinary TP4 IDs and logits. Both emitted
   `XCHECK: no device fan-out`. Zero stores to a second peer in one
   step and zero overlapping copies to different peers. The two
   additional tapped requests also reported zero fan-out.

| TP2 prompt | 2,048 off/on (s) | 512 off/on (s) | 7 off/on (s) |
|---|---:|---:|---:|
| qa0 | 3.974 / 4.688 | 0.551 / 0.513 | 0.672 / 0.624 |
| boundary | 7.369 / 6.455 | 2.051 / 2.094 | 11.881 / 11.984 |

### Greedy comparison and diagnosis

Each sequence contains the prefill decision (row 0) and 32 greedy
steps. I used the saved 07c TP2 sequences, rechecked above for qa0
and boundary. The table counts equal positions even after a fork.

| Prompt | TP4 off (s) | Equal IDs | Equal prefix | First differing context length |
|---|---:|---:|---:|---:|
| qa0 | 0.652 | 30/33 | 30 | 59 |
| qa1 | 0.671 | 33/33 | 33 | — |
| code | 0.654 | 33/33 | 33 | — |
| boundary | 2.154 | 12/33 | 10 | 2,056 |

**First disagreement on the same input tokens.** The gaps are
winner minus runner-up in the full FP32 logits.

| Prompt | Row | TP2 first / second | TP2 gap | TP4 first / second | TP4 gap |
|---|---:|---|---:|---|---:|
| qa0 | 30 | 17947 / 3756 | 0.051899 | 3756 / 17947 | 0.147966 |
| boundary | 10 | 5343 / 7856 | 0.370700 | 7856 / 5343 | 0.646885 |

- On the fixed TP2 qa0 history the four-way CPU graph independently
  reproduced all 31 full logit vectors up to and including the flip.
  Only row 30 changed winner on that history over all 33 decisions
  (18.080 s). This isolates the effect of the tensor split.
- An additional full CPU boundary run hit its 267 s timeout
  (267.585 s wall). I switched to an identical-input block check.
  XCHECK with MSCHK and taps matched the ordinary TP4 logits through
  row 1 on qa0 and row 10 on boundary (0.445 and 6.274 s). The
  four-way `r1_replay --decode` passed 80 blocks and two heads
  (qa0 row 1 and boundary row 3) in 6.406 s. Selecting boundary
  row 10 instead also passed in 5.128 s. A local probe widening only
  the replay row selection to qa0 row 1 and boundary rows 1–10
  matched all **440 blocks and 11 heads** in 27.750 s, including
  the sparse index scores and ordered IDs. The wider flip is
  consistent with amplification of split rounding. These checks
  cover the decode from captured inputs. They do not independently
  recompute the entire 2,046-token prefill on CPU.

<details>
<summary>All other differing greedy IDs and top-two gaps, after histories diverged</summary>

These rows have different input sequences. Boundary positions 13
and 16 agree again, but the prefixes remain different.

| Prompt | Row | TP2 ID | TP2 gap | TP4 ID | TP4 gap |
|---|---:|---:|---:|---:|---:|
| qa0 | 31 | 9056 | 1.404589 | 9652 | 0.538397 |
| qa0 | 32 | 36096 | 3.205729 | 1063 | 0.302277 |
| boundary | 11 | 4486 | 0.489748 | 5343 | 0.753815 |
| boundary | 12 | 2077 | 6.728024 | 6231 | 0.239644 |
| boundary | 14 | 2261 | 0.138084 | 7856 | 0.375552 |
| boundary | 15 | 1056 | 6.960011 | 35787 | 0.257342 |
| boundary | 17 | 2261 | 0.913874 | 1879 | 2.248930 |
| boundary | 18 | 1056 | 4.420143 | 7856 | 0.307517 |
| boundary | 19 | 2261 | 1.599049 | 5343 | 2.972960 |
| boundary | 20 | 1056 | 6.335787 | 6231 | 1.653294 |
| boundary | 21 | 2261 | 2.471979 | 1907 | 2.482883 |
| boundary | 22 | 1056 | 3.560022 | 1327 | 0.692044 |
| boundary | 23 | 2261 | 3.460123 | 32460 | 0.265045 |
| boundary | 24 | 1056 | 5.978124 | 2105 | 1.132710 |
| boundary | 25 | 2261 | 0.500524 | 1052 | 4.427046 |
| boundary | 26 | 1056 | 4.701898 | 1370 | 0.297445 |
| boundary | 27 | 2261 | 4.469833 | 180904 | 0.426201 |
| boundary | 28 | 1056 | 7.757736 | 19004 | 0.703251 |
| boundary | 29 | 2261 | 4.664385 | 1624 | 0.954563 |
| boundary | 30 | 1056 | 5.427443 | 1398 | 0.875193 |
| boundary | 31 | 2261 | 7.322190 | 1432 | 0.281322 |
| boundary | 32 | 1056 | 6.580315 | 1050 | 8.343174 |

</details>

### Physical four-GPU follow-up

On four independent cards check peer access and the two physical
links per rank, especially the `me ^ 2` hop that stayed within one
MI50 here. Repeat the exact CPU and R1 checks, verify and draft,
greedy comparison and XCHECK with full-CU grids. Verify allocation
and dispatch headroom at the planned contexts with each card's
actual free memory. Measure link behavior and speed there. Virtual
ranks share resources, so these wall times establish no four-GPU
performance result.

Both MI50s remained capped at 110 W. The engine released all tracked
allocations. After exit there were no KFD processes and VRAM was back
at 10,911,744 and 10,891,264 bytes. No service was started.
