# Step 04f: fast cross-card exchange in prefill; end of stage 4

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.5. Depends on step 04e.

## Brief

### Goal
The reductions in a prefill pass run GPU to GPU, with no host waits: 40 mixers, 32 FFN outputs
and 28 routed expert reductions per trunk pass. Where the order allows, the reduction is fused
with the residual add and the next norm. With this, prefill reaches the lab's numbers.

### Start from a profile
After 04e a 2,048-row chunk takes 40.6 s (50 tok/s). Only about 1.3 s of that is the fast
kernels: MoE core 0.32 s, MQA + indexer about 0.3 s, GDP 0.18 s, plus the dense GEMMs. The rest
is R1 code still running **one row at a time**: each exchange row is launched separately and
waits on both cards (100 reductions per pass), plus whatever else is row-wise (hyper-connection
read/write/mix, norms, residual adds, head).
1. Profile one 2,048-row chunk by stage (one run, ≤ 5 min) and list every remaining row-wise
   operation with its time.
2. Move **all** of them to whole-chunk kernels, the exchange first. Nothing in prefill may loop
   over rows on the host.

### Work in
The `mistral5` worktree: `m5_xchg.h` (new, or the shared `quartz/kernels/xchg.h` if it fits
unchanged), `m5_prefill.h`, and `m5_order.h` if a fusion moves a rounding point.

### Reuse
- P0's exchange (`mxfp4-mi50/nemo/p0/exchange.inc`, `results/nemo/model/p0/README.md`):
  - duplex FP32 P2P;
  - two alternating inboxes with bounded system-scope signalling for small sums;
  - two cross-device event barriers protecting aliased scratch and sources for large copies.
  - It took 2,048-row prefill from 1,142 to 1,293 tok/s, with identical logits and state.
- The exchange rule in the plan (from step 03d). Every buffer's lifetime must follow it.
- `quartz/kernels/xchg.h` and `docs/architecture.md`: writes only, never peer reads, because
  some hosts forward peer writes but not peer reads. Check which one P0's duplex copy relies on.
  If it needs peer reads, report it: that conflicts with the codebase's rule.
- The host-link fallback (`QZ_LINK=host`, `core/link.h`): it must keep working with the same
  arithmetic.

### Decisions already taken
- FP32 sums in card order (card 0 + card 1) on both cards, so both cards hold identical values.
- Fusions may move a rounding point (for example, reduce + residual + norm in one kernel). That
  is an order change: allowed, adopted by R1 and the tools.

### Gate (each ≤ 5 min)
1. **Bitwise:** the whole prefill (qa0, boundary) equals R1 with the current orders: final logits
   and all taps.
2. **R1 = CPU:** `cpu_tp2` on qa0 bit for bit (only needed if an order moved).
3. **Race test:** 03d's forced-delay test, adapted to the new exchange, never overwrites.
4. **Host link:** `QZ_LINK=host` gives the same bits as P2P on qa0.
5. **Stage 4 targets** (the phase B performance check for prefill): prefill tok/s at 2,048,
   4,096 and one long prompt (≥ 32K, cold, no prefix reuse), against the lab's 1,289 / 1,199 /
   723 (54K). Report per-stage chunk time (dense, GDP, MQA + indexer, MoE, exchange).

### Out of scope
Decode (stage 5) and HIP graphs for decode.

### Rules
GPU use: the MI50s are free (no `nemochonk-hold` any more). Use them when needed, leave them
empty after; restore nothing. Load the model once per step and run all GPU gates in that process.
110 W. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the exchange design, the gate outputs with timings, the per-stage breakdown, and
the restore confirmation. If the targets are missed, give the largest remaining stage and a
proposal.

## Report

_(Codex appends here.)_

### Result and commits

**PASS.** Cold prefill reached **1,432.5 / 1,330.9 / 1,134.0 tok/s**
at 2,048 / 4,096 / 54,588 tokens. All three exceeded the stage 4
targets. All 716 standard prefill taps across qa0 and boundary matched
R1, including both full logit vectors. No arithmetic order moved.

Local merge `eccc6b4` brought in the widened brief. The local commits on
`mistral5` are `6f50c71` for the exchange, `28fa585` for whole-chunk
prefill, fusion and profiling, and `3370dde` for the forced-delay test.
No shared Quartz kernel or other architecture changed.

### Starting profile

I profiled one 2,048-row chunk before changing the implementation, using
the 04e boundary input plus two forced IDs. The 04e reduction and winner
merge issued direct peer loads. To respect the writes-only rule, the
profiling and R1 harness pushed each operand into the reader's memory
before running the original local arithmetic. The old row launch grids
and both host waits were retained. The extra staging is timed separately.
This changes the cost of the link, so the new **27.907 s** baseline
cannot reproduce the 40.573 s direct-read timing from 04e. The result
was ID 1907. The test took 27.930 s.

Synchronized wall times cover both cards. Read and RMS are measured
together as the original two-launch helper. HC write includes the
three-stream mix and residual update.

| Row-wise operation | Passes per chunk | ms |
|---|---:|---:|
| Pinned Q8 embedding expansion and three-stream initialization | 1 | 115.642 |
| Mixer HC read and RMS | 40 | 15,622.212 |
| Full-width row reductions | 72 | 3,324.154 |
| Routed latent row reductions | 28 | 403.607 |
| Mixer HC mix and write | 40 | 4,111.764 |
| Dense FFN HC read and RMS | 4 | 1,562.314 |
| Dense FFN clamped activation | 4 | 613.328 |
| Dense FFN HC mix and write | 4 | 410.915 |
| Head HC read and RMS | 1 | 390.150 |
| **All row-wise work** | | **26,554.086** |

The remaining time comprised 123.638 ms of write staging, 474.969 ms
of dense projections and associated packing/activation, 176.326 ms
of GDP, 104.302 ms of dense-prefix MQA, 315.720 ms of routed expert
work, 69.761 ms of already batched HC and normalization, 86.508 ms
of vocabulary projection and 1.573 ms of winner selection and merge.

### Exchange and fusion

**P0 needs no peer reads.** In `nemo/p0/methods.inc`, `reduce_pair`
submits each large copy on the source rank's stream to the other
rank's temporary buffer. In `exchange.inc`, the small sender stores
the vector and a release ticket remotely, then polls its own ready
flag. The receiving kernel reads its own inbox. The P0 large-copy
path uses two cross-device barriers.

- Quartz keeps that pair of event barriers. Both streams record
  availability before either waits on the other. Each card then pushes
  just the live columns of its strided FP32 partials with vector stores
  and a system fence. Both streams record delivery before either
  consumes. The first barrier protects the previous inbox through its
  last local read. The second protects the sources through both sends.
  The next consumer reads its own inbox and local partial. There is no
  host wait in any of the 100 production reductions.
- Up to 12,288 floats use a single workgroup per card, alternating
  inboxes, system-scope release/acquire signalling and a bounded
  500-million-tick wait with a sticky error checked at result delivery.
  Sending generation i+2 requires receiving i+1, sent only after the
  other rank consumed i. Tickets persist across requests. Winners also
  travel by push, followed by the same local score and lower-ID merge
  on both devices. The host reads the completed decisions.
- P2P reuses each receiver's update rows for bulk traffic and allocates
  a 98,688-byte uncached mailbox per card. Host mode uses `qz_xalloc`
  with a coherent pinned extension for up to one chunk of full-width
  values. The engine's previous P2P-only load check had to change.
  The common R1 transport and winner helper also needed the writes-only
  fix so a host-linked engine cannot fall back to a direct peer load.
  The one-row reference retains its synchronization points. Decode
  dispatch, sampling and graphs were outside this step.
- Every sum is FP32 card 0 + card 1. The fused full-width kernel computes
  the three HC mix FMAs for each destination, adds the separately rounded
  update product, then performs the next HC read and RMS. It selects the
  FFN, the next mixer or the head as appropriate. Latent sums feed routed
  RMS directly. Squares round to FP32 before summing in element order in
  double. No rounding point changed, so `m5_order.h` stays unchanged and
  the conditional `cpu_tp2` rerun was unnecessary.
- The input IDs temporarily occupy the idle assignment plan. Embedding,
  initial HC read, shortcut, dense FFN activation and the remaining
  operations launch over the chunk. Only the final requested row needs
  vocabulary logits, so normal prefill skips discarded projections.
  The dense diagnostic still projects and checks every row. The production
  scheduler iterates chunks, layers, devices and bounded attention tiles.
  Row-at-a-time oracles and per-row file dumps are confined to explicit
  reference or diagnostic modes.

### Correctness and lifetime gates

The pre-change R1 harness used the 04e GDP, online attention and ordered
MoE reference modes with the write staging described above. The inputs
were the actual 29 and 2,046 prompt IDs, with no forced decode steps.
Each comparison checked the file count, names, lengths and bytes, including
all 262,144 logits, and the engine checked the replicated values.

| Input and link | Chunks | ID | Exact taps | Prefill with taps | Test time |
|---|---:|---:|---:|---:|---:|
| R1 qa0 | 1 | 34 | 358 saved | 1.504 s | 1.514 s |
| R1 boundary | 1 | 2352 | 358 saved | 101.645 s | 101.654 s |
| P2P qa0 | 1 | 34 | 358/358 | 151.263 ms | 0.179 s |
| P2P qa0, limit 7 | 5 | 34 | 358/358 | 332.348 ms | 0.358 s |
| P2P boundary | 1 | 2352 | 358/358 | 1,677.247 ms | 1.705 s |
| Host qa0 | 1 | 34 | 358/358 | 156.125 ms | 0.214 s |
| Host qa0, limit 7 | 5 | 34 | 358/358 | 345.633 ms | 0.399 s |

For `QZ_LINK=host` I disabled HIP peer access in both directions.
A direct directory comparison also matched P2P. The revised R1 path
(0.776 s), simultaneous GDP/MQA/MoE checks (0.844 s) and full dense
diagnostic (0.423 s) each matched all 358 qa0 files. The dense check
compared 444 panels and 25,465,248 values per card.

Two harness problems surfaced during integration. The selector caches
its first decision, so changing the environment on an already selected
module failed the host-mode assertion. I used a fresh module in the same
process and verified the selected mode. When switching the speed tests
to the lab corpus, one boundary comparison passed 2,048 IDs instead of
2,046. The saved key lengths exposed the two extra rows. I restored the
exact input length and asserted the returned prompt count before comparing.

`tests/mistral5/exchange_race.cpp` now has a `push` mode. It delays each
reader in turn by 24 million GPU ticks after delivery, then reuses the
mixer source immediately for the routed partial. Blocks 7 and 22 exercise
4, 7 and 2,048 rows, covering two alternating slots, mixed transfer sizes
and bulk reuse. On-device checks cover every component of the mixer sum
3, latent sum 23, FFN sum 47 and the final three HC streams against an
independent R1 write. No intervening host observation orders the sends.
**0/12 overwrites**, zero differences on both ranks, 0.298 s (0.308 s
test). The historical peer-read controls were not run.

### Stage 4 performance

I verified the SHA-256 of the lab's `data/nemo/route/32768/tokens.i32`
against its trace manifest. The short prompts are prefixes of that file.
The 54,588-token input follows `nemo/mtp/probe.py` exactly, repeating the
corpus once and truncating. All runs used a 65,536-position reservation,
fresh state, zero cached tokens, `max_new=1` and the full prefill driver.
Throughput excludes the one-time model load and uses unprofiled wall time.

| Tokens | Chunks | Prefill | tok/s | Lab tok/s | Gain | ID | Test time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 1 | 1.430 s | 1,432.521 | 1,289 | 11.1% | 4091 | 1.441 s |
| 4,096 | 2 | 3.078 s | 1,330.923 | 1,199 | 11.0% | 1476 | 3.089 s |
| 54,588 | 27 | 48.139 s | 1,133.972 | 723 | 56.8% | 1110 | 48.151 s |

`QZ_M5_PROFILE=1` synchronizes at stage boundaries for measurement only.
Below are representative chunks and the sum over all 27 chunks, in ms
across both cards. Dense includes packing, the router projections,
shared and latent projections and adjacent FFN activation/join kernels.
MoE covers selection through the local rank-ordered expert sum. Exchange
is split between delivery and the fused sum/HC/RMS consumer. Other
includes embedding, shortcut preparation, the final head and overhead.

| Rows | Visible | Dense | GDP | MQA + index | MoE | Push | Finish | Other | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 2,048 | 534.97 | 203.31 | 117.60 | 365.06 | 98.13 | 97.90 | 30.19 | 1,447.15 |
| 2,048 | 4,096 | 543.29 | 202.76 | 311.95 | 365.82 | 103.00 | 96.77 | 29.98 | 1,653.57 |
| 2,048 | 32,768 | 548.14 | 205.08 | 501.48 | 370.77 | 99.56 | 96.41 | 30.64 | 1,852.08 |
| 2,048 | 53,248 | 554.79 | 203.16 | 642.33 | 374.33 | 99.11 | 96.40 | 28.57 | 1,998.69 |
| 1,340 | 54,588 | 382.25 | 135.18 | 433.13 | 277.11 | 69.76 | 68.37 | 23.41 | 1,389.20 |
| All | 54,588 | 14,680.94 | 5,430.18 | 12,408.11 | 9,903.74 | 2,699.93 | 2,599.85 | 774.46 | 48,497.21 |

The profiled cold run took 48.510 s including harness overhead, returned
ID 1110 and counted the same ten internal and two cutoff ties per card.
Dense was largest overall. MQA and indexing became the largest stage
toward the end of the prompt.

### GPU protocol

One process loaded the model once in 20.235 s. It retained the weights
and bound fresh engine state for each test module. Each case had a 255 s
watchdog, leaving room for the load within five minutes. The longest
case took 121.889 s even charging the full load. The library, standalone
R1 and standalone race test all built successfully.

The process exited cleanly. Both the exit check and a live recheck
showed 10,911,744 bytes in use at 43:00.0 and 10,891,264 bytes at
63:00.0, the idle baselines. Both cards were 0% busy with caps at
110,000,000 µW. `nemochonk-hold` stayed inactive and nothing was
restored. Work stopped at 04f.
