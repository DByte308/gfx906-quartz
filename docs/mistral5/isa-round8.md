# Mistral5 ISA round 8: the remaining decode kernels

For Codex, in `gfx906-quartz-mistral5`, branch `mistral5`. First `git merge --ff-only main`
(`main` holds rounds 3–7 and this brief). Never push.

## Where we are

Read [decode-profile-r7.md](decode-profile-r7.md) first. One MTP round at 16K is 11.8 ms:
`m5_verify<2>` 10.45 ms (89%), `m5_draft` 0.92 ms, `qz_topk_rows` 0.14 ms (sampled rounds),
`m5_advance_nextn` 0.09 ms, host gaps 0.17 ms. The round no longer depends on context length
(11.6 ms at 4K, 12.0 ms at 54K). Measured HBM read peak at 178 W: 860 GB/s
(`tests/mistral5/hbm_peak.cpp`).

The verify kernel, 16K, per round:

| Stage | ms | µs each | GB/s | Bound |
|---|---:|---:|---:|---|
| GDP 6 projections | 1.43 | 44.5 × 32 | 681 | bandwidth, near peak |
| attn out proj + router + latent_down | **1.20** | 42.9 × 28 | **219** | should be bandwidth |
| MoE up / down (MXFP4) | 0.88 / 0.77 | 31 / 28 × 28 | 511 / 577 | bandwidth |
| HC read ffn + latent_up | **0.75** | 26.8 × 28 | 53 | latency |
| barrier release, 676 barriers | 0.61 | 0.9 | — | barrier count |
| head | 0.60 | — | 721 | bandwidth |
| HC read attn | **0.56** | 13.9 × 40 | 17 | latency, ≤ 2T blocks busy |
| route select + pack latent | **0.53** | 18.8 × 28 | — | one block |
| exchanges (attn, ffn) | 0.75 | 9–12 × 100 | — | P2P latency |
| shared expert up / down | 0.34 / 0.32 | 12 / 11 × 28 | 551 / 594 | bandwidth |
| MQA, all stages | 1.17 | — | — | many small barriers |
| GDP state / conv+norm / out norm+gate | 0.26 / 0.23 / 0.15 | 8 / 7 / 5 × 32 | — | latency |

The draft (`m5_draft`, 1.24 ms profiled) spends 0.63 ms in the full lm_head + argmax, slower
than the verify head for less work.

## The job

Iterate on the generated ISA of the decode kernels (`m5_verify<2>`, `m5_cycle`, `m5_draft`,
`m5_advance_nextn`, `qz_topk_rows`) until each stage below is near its bound. Work in a loop:

1. Dump the ISA of the kernel (`--save-temps` or `llvm-objdump -d` on the code object) and find
   the stage's code.
2. Read it: load widths (`global_load_dwordx4` or narrower), `s_waitcnt` placement and the
   dependent-load chains, VGPR count and occupancy, LDS bank conflicts, scalar vs vector work,
   which blocks are idle during the stage.
3. Change the source (or add inline asm where the compiler will not cooperate), rebuild, check
   the ISA changed the way you meant, then measure the stage with the profile build
   (`-DQZ_M5_CYCLE_PROFILE`, `QZ_M5_PROFILE_DETAIL=1`, `QZ_M5_PROFILE_POS` /
   `QZ_M5_PROFILE_END`). Keep a change only if the stage gets faster and the round does not get
   slower.

Targets, in order of payoff:

1. **attn out proj + router + latent_down** (1.20 ms → ≤ 0.55 ms). 12.4 MB at 219 GB/s. Find why:
   tail imbalance between the three matrices, the BF16 router (32 lanes per expert, 512 experts),
   the in-block requantization of `routed` between the router and latent_down, or narrow loads.
   One balanced pass over all rows, as round 7 did for the GDP projections, is the obvious first try.
2. **Latency stages** (about 3 ms in all): HC read attn and ffn + latent_up, route select, GDP
   output norm + gate and conv + norm, MQA k/q layer norm, KV store + index_q + index_proj,
   attention combine. Spread work across more blocks, overlap a latency stage with a neighbouring
   bandwidth stage where the dependencies allow (the merged `routed_tail` / ffn read is the
   pattern), remove dependent global-load chains, and cut barriers.
3. **Exchanges and barriers**: about 100 exchanges at 9–12 µs and 676 barriers at 0.9 µs each.
   Look at the flag polling, fences and cache invalidates in the ISA. Fewer barriers by fusion
   count as much as faster ones.
4. **Draft**: its head should run at the verify head's bandwidth or better (0.63 → ≤ 0.30 ms per
   card's half vocabulary). Then the rest of `m5_draft`.
5. **Small kernels**: `m5_advance_nextn` takes 129 µs for four barriers' work; `qz_topk_rows`
   takes 100 µs per sampled call. Both should be a fraction of that.
6. Optional, when it helps one of the stages above: the remaining serial `llama_cpu` decode sums
   (`router_sum`, `expert_sum`, `shared_latent`, `hc_read`, `hc_write`, `index_proj`) as
   fixed-order parallel trees, each with its own kind in `m5_order.h` and adopted by R1.

Out of scope: precision changes, a shortlist or smaller draft head (it would change acceptance),
MTP depth 2 (measured and dropped in round 7), prefill.

## Contract (unchanged from rounds 6b and 7)

- Bit-exact: MTP on = off, host = P2P, run to run, keyed sampling, prefix resume = recompute.
  No order may depend on T, the grid size or arrival order.
- Arithmetic order may change, but R1 must reproduce every new order, so `QZ_M5_MSCHK=1` stays
  strict (byte-exact, no tolerances). A change that is layout or scheduling only must leave the
  output hashes unchanged; say so with the hashes.
- An order change must pass `tests/mistral5/quality.py` (4 × 256 forced steps at
  2,048 / 16,384 / 54,000) against `--ref-dir /home/iacopo/projects/gfx906-quartz-agy/build/quality-ref-4x256`
  with `--control-dir /home/iacopo/projects/gfx906-quartz-agy/build/quality-ctrl-4x256`:
  every metric ≤ 1.5 × control and dNLL ≤ +2 SE. Those directories belong to the Antigravity
  worktree: read them, never write there.

## Checks for every commit

Ready-made tools are in `/home/iacopo/projects/gfx906-quartz/build/m5-check/` (read-only; copy
what you need):
- `dec6.py LIB MODEL TAG` with `LENS=…` (repeats hit the prefix cache), `NG`, `SMP=1` for
  sampled, `OUT_DIR`: decode hashes for the invariance checks (`QZ_M5_MTP=0` vs on,
  `QZ_LINK=host` vs p2p, `QZ_M5_MSCHK=1`). `run7.sh` is the full check sequence used for round 7.
- `r3_gate.cpp` and `gate/build/isa/r2/`: the prefill tap gate with reference taps already
  transposed to the round 7 GDP state layout. Build as in `run7.sh`, run from `gate/` with
  `qa0 boundary checkqa0 checkboundary 2048 4096 long` (P2P) and `qa0 boundary` with
  `QZ_LINK=host`.
- `drive.py`, `an2.py`, `an3.py`: the 16K profile driver, the rocprofv3 per-round kernel table
  and the per-stage verify table from the detail profile.

Per commit: `make lib tp4` clean; `tests/mistral5/spill_check.py` passes (new kernels listed with
their VGPR, scratch and spills); `exchange_race push` 0/12; the invariance suite at
29 / 2,040 / 4,080 / 16,384 / 54,000, greedy and sampled; strict MSCHK at 2,040 / 4,088 / 16,384
with MTP off and on, and 54,000 with MTP on; the tap gate when prefill-visible code changes;
the quality gate when an order changes.

## Rules

- Every GPU run under `flock /tmp/quartz-gpu.lock`, only when both MI50s are idle
  (`rocm-smi --showpids`). Keep the 178 W cap. Leave both cards empty.
- Every test under 5 minutes.
- One local commit per target, with its checks and before/after stage times in the message.
  No push, no attribution lines.
- Fix any bug you find before moving on.

## Report

Append to this file: per target what the ISA showed, what changed, the stage times before and
after, and the checks. End with the 16K per-stage table (`an3.py`), the kernel table (`an2.py`),
and decode tok/s at 4,096 / 16,384 / 54,000, MTP on, greedy and sampled, next to round 7's
(147 / 137, 159 / 138, 139 / 136 on `drive.py`'s prompts).

### Round 8 results

At 16K the traced round fell from **11.775 to 9.962 ms**. Greedy decode
reached **186.5 tokens/s** and sampled decode **164.5 tokens/s**.

I started from `9fa7888` and measured a fresh round 7 baseline on the two
178 W MI50s. All GPU runs held `/tmp/quartz-gpu.lock` and started with both
cards idle. Unless marked otherwise, timings use TP2, P2P, MTP on and the same 16K prompt.
I inspected gfx906 device assembly at `-O2` and used line tables to identify
the inlined loops. Stage times are rank 0 work from the detail build.
Round periods are from rocprofv3 on the production build, over 219 intervals
from the two 192-token runs. Each target builds on the preceding changes.

#### 1. Output projection, router and latent down

The 32 lanes per expert were already loading 16 bytes at a time. In the
original loop the five flat vector loads for weights and two inputs ran
into combined VM/LDS waits, then the dependent FMAs. Only 64 blocks had
router rows. The grid also kept quantizing the same shortcut in each
projecting block. Doing the GEMVs in separate block ranges got to 0.848 ms.

The HC read now packs that shortcut once in the idle first expert slot.
The router issues two batches together using `global_load_dwordx4` and
runs on the high blocks alongside GDP convolution or MQA layer norm.
Latent down runs alongside GDP output norm or attention combine. All
read the pre-mixer shortcut. The two rows share the weight reads. Three
batches with flat loads spilled seven times, and three with global loads
cost 0.594 ms including overlap. I kept two.

The old stage took 1.181 ms. The output projection now takes 0.298 ms,
and the four surrounding stages gained 0.252 ms in total. Charging all
of that to the projection group gives **0.550 ms**. Verify went from
11.033 to 10.397 ms and the traced round from 11.775 to 11.286 ms.
Verify, cycle and draft used 127, 121 and 84 VGPRs respectively.

#### 2. Latency

The HC path left almost the entire grid idle during the serial pack
loop. Keeping all columns live made the attention read slower (15.6 µs).
Three blocks per row now stage vector loads in LDS, repeat the identical
FP64 RMS tree and split only the independent output groups. The FFN read
uses tail blocks while the other blocks project latent up. Each latent
row used 24 productive lanes on TP2 or 12 on TP4. Subwaves of 32 or 16
keep the same DOT4 lane pairs and skip only reductions against padding.

Selection uses a wave ballot over contiguous IDs to break ties, then
stores the ten weights in parallel after the original serial double sum.
GDP assigns independent norm rows to waves. The last QKV block computes
index projection with eight independent loads per batch. Attention combine
prefetches split results and consumes them in the original order.

| Verify work in ms | Before | After |
|---|---:|---:|
| HC attention | 0.544 | 0.340 |
| HC FFN + latent up | 0.689 | 0.325 |
| HC dense FFN | 0.049 | 0.027 |
| Route selection + latent pack | 0.510 | 0.322 |
| GDP conv + Q/K norm, including router | 0.342 | 0.338 |
| GDP output norm + gate, including latent down | 0.218 | 0.193 |
| MQA QKV + index K, now including index projection | 0.149 | 0.158 |
| MQA K/Q layer norm, including router | 0.173 | 0.199 |
| KV store + index Q, previously including index projection | 0.159 | 0.068 |
| Attention combine, including latent down | 0.130 | 0.082 |

The four MQA windows together fell from 0.611 to 0.507 ms. Verify went
from 10.397 to 9.439 ms and the round from 11.286 to 10.381 ms. Cycle
fell to 120 VGPRs.

#### 3. Exchanges and barriers

Grid release uses a scalar atomic, polling, sleep and cache invalidation.
Link waits poll local flags with system acquire and invalidate vector
cache. Splitting each row across more publishers added system fences and
polls. The exchange windows took 0.738 ms against 0.709 ms with the same
fusion on the original exchange, so I dropped the extra publishers.
Peer writes, local reads, slot lifetimes, fences and ticket order are
unchanged.

Verify now reserves six blocks to pack the two latent rows into the dead
shortcut slots and one to select experts while the rest project attention
output. A single grid barrier publishes all three results. Keeping the
specialization local to verify avoided a draft register regression
(95–96 VGPRs in early variants, 84 retained). Enforcing three resident
blocks by launch bounds had produced three spills.

The adjacent stages cost 0.622 ms before fusion and 0.366 ms together
afterwards. This removed 28 grid barriers. The profiler reports 676 → 648
points including the final head completion point (675 → 647 grid releases).
Release time fell from 0.635 to 0.595 ms. Exchange work fluctuated from
0.658 to 0.785 ms in those runs. Verify fell from 9.439 to 9.220 ms.
The traced round fell from 10.381 to 10.067 ms.

#### 4. Draft

The full Q8_0 head reads 131,072 × 3,072 × 34/32 = 427,819,008 weight
bytes per card. At 860 GB/s that costs **0.497 ms** even before output
and argmax. The 0.30 ms goal would require 1,426 GB/s per card. The
verify head reads those same bytes once for two rows.

I saw three `buffer_load_dwordx4` and three scale loads per wave, a
VM wait, then LDS activation reads in the vocabulary loop. I tried
keeping the three chunks and scales in registers, with either one or
two independent rows in flight. Those head medians were 569.0 and
572.4 µs. Three resident blocks per CU cost 565.2 µs. The existing
two-block walker won at 559.5 µs, so I kept it. For these comparisons
I sampled rank 0 draft detail at positions divisible by eight, 18
samples on the 192-token runs. Reading back both full profile arrays
after every round had inflated the next draft's time.

I fused the embedding with the first RMS and pack, removing the three
stream writes and a barrier. Three stripes keep four values per lane
through each RMS. The FFN norm now runs in the tail blocks alongside
latent up. This preserves the 256-lane FP64 tree. The norm windows
fell from 45.6 to 25.2 µs. The median outside the head fell from
336.6 to 301.6 µs. The head measured 556.8 µs after these changes
(about 769 GB/s including argmax), and the whole draft median went
from 897.6 to 859.5 µs.
The production trace measured 909.0 → 864.1 µs for draft. The round
was effectively flat at 10.067 → 10.063 ms.

#### 5. Advance and sampling

Advance had scalar load/store loops over 3,145,728 state and 811,008
history elements plus the logits. Including both directions, that copy
alone moves 32.7 MB per accepted row. The new loop issues four independent
16-byte moves per lane, with `global_load_dwordx4` and
`global_store_dwordx4`. The preceding and following RMS stages use the
NextN stripes. A single sweep projects the 640 K, V and index K rows.
In a standalone timestamped test with promotion enabled, 120 blocks,
the first window dropped from 66.7 to 43.0 µs and post-EH norm from
11.4 to 4.2 µs. The projection sweep took 5.4 µs against 6.0 µs with
separate tails. The whole kernel took 89.4 µs against 123.6 µs.
Three blocks per CU gave no further gain. All four publication barriers
remain in place.

The generic `qz_topk_rows` reread logits on every pass, had a hot LDS
histogram and walked the bins serially in lane zero. Its atomic scatter
could also select equal cutoff logits in arrival order. The Mistral5
path now loads eight logits per lane on TP2 (two vector loads) or
four on TP4, keeps the keys in registers and spreads histogram writes
over four padded copies. One wave scans four bins per lane. A packed
prefix scan counts greater and equal keys separately. Contiguous IDs
give lower IDs priority at the cutoff, including ties between signed
zeros, while output retains the original float bits. Core still sorts
the candidates and applies the same sampling chain. Other architectures
retain their existing kernel.

The 1,024-thread, four-copy version took 11.0 µs against 97.7 µs in
the TP2 microbenchmark. Eight and sixteen copies took 11.4 and 13.2 µs,
and 512 threads with four copies took 11.8 µs. The new
`tests/mistral5/topk.cpp` matched independent CPU partial sorts for 512
chunks apiece at TP2 and TP4 shard sizes, including all-equal, signed
zero, repeated, infinite and random scores. This was a single-device
check of each shard size.

In the production trace, advance fell from 138.1 to 97.2 µs per call
and top-k from 97.1 to 12.9 µs. The round fell from 10.063 to
9.962 ms. That brings the total reduction from the fresh round 7
baseline to **15.4%**. The 16K greedy and sampled 192-token hashes
remained `30088eda` and `af4f0f2d` throughout.

#### Checks

I ran `make lib tp4`, `spill_check.py`, `exchange_race push`, the
invariance suite and strict MSCHK for each of the five commits. Each
production build completed without warnings and passed all 132 baseline
resource limits. All five push tests had **0/12 overwrites**. The
per-commit results below use the same runs as the stage comparisons.

| Target | Commit | VGPRs, verify / cycle / draft / advance | Invariance | MSCHK | Traced round, ms |
|---|---|---|---|---|---:|
| Output and routing | `a7a6929` | 127 / 121 / 84 / 76 | Pass | Pass | 11.286 |
| Latency | `f978735` | 127 / 120 / 84 / 76 | Pass | Pass | 10.381 |
| Barriers | `270e7af` | 127 / 120 / 84 / 76 | Pass | Pass | 10.067 |
| Draft | `f92e9df` | 127 / 120 / 84 / 76 | Pass | Pass | 10.063 |
| Advance and sampling | `0b91ab7` | 127 / 120 / 84 / 75 | Pass | Pass | 9.962 |

For TP2 the three persistent kernels each used 40 bytes of scratch.
Advance used zero. The new `m5_topk_rows` used 56 VGPRs, 4,184 bytes
of LDS and zero scratch. All five had zero spills and reloads. The
TP4 device assembly had 127 / 115 / 83 / 75 / 46 VGPRs in the same
order with top-k last. Its scratch sizes of 56 / 56 / 56 / 0 / 0
bytes match round 7 for the existing kernels. No TP4 spills or reloads.

The decode checks used the `dec6.py` prompts and compared the full
generated ID arrays, with one model load per mode and strict requests
interleaved. For each commit, all 48 IDs matched round 7 and each
other on P2P with MTP on and off and on the host link with MTP on.
The second 2,040 request resumed the prefix and matched recomputation.
Keyed draws used temperature 1, k = 64, p = 0.95 and seed 42.
The following eight-character ID hashes were unchanged across all five.

| Tokens | Greedy | Sampled |
|---:|---|---|
| 29 | `35960673` | `1568d8ad` |
| 2,040 and repeat | `a3b45a26` | `95bc1176` |
| 4,080 | `aac2d08f` | `aac2d08f` |
| 16,384 | `c5bb1546` | `2d57637d` |
| 54,000 | `fecb96ae` | `fa22c8eb` |

`QZ_M5_MSCHK=1` stayed byte-exact. These shorter runs passed both
greedy and sampled replay, including the independent full-vocabulary
sampling check.

| Tokens | MTP | IDs | Greedy | Sampled |
|---:|---|---:|---|---|
| 2,040 | on and off | 8 | `4cc48a6c` | `38d0265e` |
| 4,088 | on and off | 8 | `59c2911e` | `59c2911e` |
| 16,384 | on and off | 8 | `ee365adf` | `ee365adf` |
| 54,000 | on | 4 | `674a1a9b` | `4f215d72` |

The arithmetic orders, precision, full draft vocabulary, MTP depth,
R1 and prefill math are unchanged. No optional reduction tree or
`m5_order.h` change was needed, so the order-change quality gate
did not apply.

The separate 16K `m5_cycle` profile (MTP off, 49 positions) fell from
9.568 to 8.656 ms. Its HC attention and FFN/latent windows went from
0.543 / 0.613 to 0.364 / 0.260 ms. Selection went from 0.370 to
0.209 ms. The projection plus its four overlap windows went from
1.269 to 0.882 ms. The 52-token greedy and sampled hashes remained
`4895c351` and `12144d95` both with and without MTP.

I also ran the tap gate because sampling sees the first prediction
after prefill. P2P passed `qa0 boundary checkqa0 checkboundary 2048
4096 long` (last three IDs 4091, 1476 and 1110, with 54,588 rows in
the long case). The host link passed `qa0 boundary`. All six tap sets
matched all 358 reference files byte for byte. Each checked prompt
also matched 444 R1 panels per card. The longest individual invariance
run took 74.54 s, and the P2P and host tap runs took 61.5 and 22.4 s.
Both cards finished idle with their 178 W caps intact and no KFD processes.

#### 16K verify detail

The final `an3.py` table uses rank 0, 39 distinct positions and 40 layers.
I combined the two fused labels and moved the overlapping work to its
measured windows. Counts include the head completion point. GB/s uses
the profiler's byte estimates, with a dash where it counts no bytes.

| Stage | ms | Share | Count | µs each | GB/s |
|---|---:|---:|---:|---:|---:|
| GDP 6 projections | 1.426 | 15.4% | 32 | 44.5 | 680 |
| MoE up (MXFP4) | 0.909 | 9.8% | 28 | 32.5 | 428 |
| MoE down (MXFP4) | 0.784 | 8.5% | 28 | 28.0 | 493 |
| Head including argmax | 0.580 | 6.3% | 3 | 193.2 | 740 |
| Attention output + route select + pack latent | 0.384 | 4.1% | 28 | 13.7 | 272 |
| Shared up | 0.372 | 4.0% | 28 | 13.3 | 504 |
| HC attention read + shortcut | 0.351 | 3.8% | 40 | 8.8 | 27 |
| GDP conv + SiLU + Q/K norm + router | 0.331 | 3.6% | 32 | 10.4 | 246 |
| HC FFN read + latent up | 0.329 | 3.6% | 28 | 11.8 | 120 |
| Shared down | 0.329 | 3.6% | 28 | 11.8 | 571 |
| FFN exchange | 0.285 | 3.1% | 32 | 8.9 | 25 |
| Attention exchange (+routed) | 0.275 | 3.0% | 28 | 9.8 | 24 |
| GDP state update (delta rule) | 0.273 | 2.9% | 32 | 8.5 | 148 |
| MQA split-K flash attention | 0.256 | 2.8% | 8 | 32.0 | 148 |
| MQA index top-k select | 0.253 | 2.7% | 104 | 2.4 | — |
| MQA K/Q layer norm + router | 0.198 | 2.1% | 8 | 24.7 | 130 |
| GDP output norm + gate + latent down | 0.195 | 2.1% | 32 | 6.1 | 260 |
| MQA QKV + index K + index projection | 0.162 | 1.7% | 8 | 20.2 | 438 |
| Dense down | 0.127 | 1.4% | 4 | 31.7 | 634 |
| Dense up | 0.122 | 1.3% | 4 | 30.5 | 660 |
| Attention output | 0.119 | 1.3% | 12 | 9.9 | 256 |
| Attention exchange | 0.118 | 1.3% | 12 | 9.8 | 23 |
| MQA index scores | 0.107 | 1.2% | 8 | 13.4 | 161 |
| Pack up | 0.096 | 1.0% | 28 | 3.4 | 60 |
| MQA attention combine + latent down | 0.084 | 0.9% | 8 | 10.5 | 293 |
| Pack shared | 0.070 | 0.8% | 28 | 2.5 | 8 |
| MQA KV store + index Q | 0.069 | 0.7% | 8 | 8.6 | 194 |
| HC FFN read | 0.028 | 0.3% | 4 | 6.9 | 19 |
| Pack dense | 0.008 | 0.1% | 4 | 2.1 | 30 |
| Embed | 0.006 | 0.1% | 1 | 6.0 | 13 |
| Barrier release | 0.615 | 6.6% | 647 | 0.95 | — |
| **Profiled verify** | **9.259** | **100%** | | | |

#### 16K production kernels

The `an2.py` trace covers greedy and sampled generation. Advance runs
on accepted rows and top-k runs only during sampling.

| Kernel | µs/round | Share | Calls/round | µs/call |
|---|---:|---:|---:|---:|
| `m5_verify<2>` | 8840.3 | 88.7% | 1.00 | 8840.3 |
| `m5_draft` | 865.5 | 8.7% | 1.00 | 865.5 |
| `m5_advance_nextn` | 70.5 | 0.7% | 0.73 | 97.2 |
| `m5_topk_rows` | 18.0 | 0.2% | 1.39 | 12.9 |
| Copies | 8.0 | 0.1% | 2.39 | 3.3 |
| Host gaps | 159 | 1.6% | — | — |
| **Round** | **9,962** | **100%** | | |

#### MTP decode throughput

Production library without profiling, 192 tokens per mode on the
`drive.py` prompts. Sampling used temperature 1, top-k 64, top-p 0.95
and seed 42. Throughput is in tokens/s.

| Context | R7 greedy | R8 greedy | R7 sampled | R8 sampled | R8 ms/round, greedy / sampled |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 147 | **172.6** | 137 | **163.0** | 9.76 / 9.90 |
| 16,384 | 159 | **186.5** | 138 | **164.5** | 9.90 / 9.98 |
| 54,000 | 139 | **162.3** | 136 | **162.5** | 10.11 / 10.19 |
