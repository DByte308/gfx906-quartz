# Mistral5 prefill kernels: ISA iteration, round 2 (Codex)

Side track, parallel to the main step loop. Plan: `docs/mistral5-plan.md` (read the roles, git,
test rules, correctness checks and the decision log first).

## Round 2 (Codex, taking over from Antigravity)

- Round 1 (Antigravity, branch `mistral5-isa`) is merged into `mistral5` as of step 06d: router,
  Q8 GEMM + projection fusions, pack, MoE 4-bucket MMQ, DSA attention/indexer/select, GDP.
  Cold prefill is now **1,935 / 1,818 / 1,575 tok/s** at 2,048 / 4,096 / 54,588.
- This worktree is now on branch **`mistral5-isa2`**, cut from `mistral5` at `c031566` (end of
  06d: paged K/V, workspace arena, in-chunk GDP checkpoints are in). Kernels must keep working
  with those: DSA reads through the page table, the GDP scan writes the checkpoint stage copy,
  new buffers are charged in the arena and the preflight.
- Antigravity's unfinished work: commit `4bd16f7` on `mistral5-isa`, a `finish_sum_3072`
  exchange kernel, **unverified**. Start there: the exchange (push + finish ≈ 196 ms per chunk)
  is now among the largest stages. Re-profile first (`QZ_M5_PROFILE=1`) to get the current
  stage table, then go by size.
- Antigravity's harness is in `build/isa/` (benchmarks, `full_gate`, `audit.py`,
  `check_gpu.sh`); reuse it, fix it if it doesn't match the merged code.
- The other Codex session is building MTP (stage 7) in `/home/iacopo/projects/gfx906-quartz-mistral5`
  on `mistral5` and runs whole-model tests on both cards: the GPU rule below applies to you
  the same way. Never touch that worktree.
- Wherever the brief below says `mistral5-isa`, read `mistral5-isa2`.

## Brief

### Goal
Make the Mistral5 **prefill** kernels as fast as possible on gfx906 (MI50) by iterating on their
generated ISA, without changing any result: every output stays **bit-identical**.

### Where things are
- Your worktree: `/home/iacopo/projects/gfx906-quartz-agy`, branch `mistral5-isa`, cut from
  `mistral5` at the end of step 04f (prefill done, 1,432 / 1,331 / 1,134 tok/s at 2K / 4K / 54K).
  Work **only** here. Never touch `/home/iacopo/projects/gfx906-quartz-mistral5`: Codex is
  building decode there, on branch `mistral5`. Never touch `main`.
- The kernels: `quartz/arch/mistral5/` — `m5_gemm.h` (dense int8 GEMM dispatch), `m5_mxfp4.h`
  (routed MoE: GPU sort/pack, ordered Low2 MMQ), `m5_gdp.h` (FP32 WY delta-product scan),
  `m5_dsa.h` (MQA + indexer: score tiles, radix select, online sparse attention), `m5_xchg.h`
  and `m5_prefill.h` (exchange fused with HC read + RMS). Shared kernels used:
  `quartz/kernels/pf_gemm.h`, `pf_gemm_sm.h`, and qwen4's `p4_gemm` tiles.
- The step reports with all numbers and how they were measured: `docs/mistral5/step-04b.md` …
  `step-04f.md`. The 04f test harness and inputs: `build/step04f/` in the Codex worktree (read
  only; copy what you need).
- **Your own earlier work and the kernel lab:** `/home/iacopo/projects/mxfp4-mi50/SYNC.md`
  (read only). Its kernel index covers your GEMV load pinning, Codex's MMQ schedules (`abuf`,
  `ringxb`, `bact`, `e682to24`), the Low2 decoder, the ISA audits and the stall attributions.

### Where the time goes (step 04f, one 2,048-row chunk, both cards)
| Stage | ms at 2K visible | ms at 53K visible |
|---|---:|---:|
| Dense projections (+ packing, router, shared/latent, FFN activation) | 535 | 555 |
| Routed MoE (selection → local expert sum) | 365 | 374 |
| GDP scan | 203 | 203 |
| Exchange (push + fused finish) | 196 | 196 |
| MQA + indexer | 118 | 642 |
Start with the biggest: dense, then MoE, then MQA at long context, GDP, exchange.

### Rules
1. **Bit-identical, always.** An optimization may change scheduling, loads, LDS layout,
   unrolling, register use, instruction selection — never the arithmetic order or precision.
   Every summation order is fixed in `m5_order.h` and mirrored by R1 and two CPU oracles; an
   order change would invalidate them. If an order change would give a big gain, do not do it:
   write it in the report as a proposal with numbers.
2. **Check each change:** the kernel's outputs before vs after, byte for byte, on real inputs
   (the 04f qa0 and boundary chunks), plus the ISA audit (VGPRs, SGPRs, LDS, scratch must stay 0,
   occupancy). Then the full 04f prefill check (all 358 qa0 taps and the boundary taps equal) and
   cold prefill tok/s at 2,048 / 4,096.
3. **GPUs:** Codex uses **both** MI50s (buses 43 and 63) for whole-model tests that need ~27 GB
   per card. Your microbenchmarks must stay small (< 1.5 GB VRAM) and run on **one** card.
   Before every timing run, check both MI50s are idle (`rocm-smi --showuse --showpids`); if
   another process is on them, do correctness work and time later. Never load the whole model
   while another process uses the cards. Both cards stay capped at 110 W. Leave the cards empty
   when you finish. The RX 6800 XT (bus 03) is gfx1030 and is not a target.
4. **Tests ≤ 5 minutes each**, scoped to the kernel you changed. No long sweeps.
5. **Git:** commit each accepted optimization separately on `mistral5-isa`, locally, with its
   before/after numbers in the message. **Never push**, no PRs, no remote branches, no
   Co-Authored-By or AI attribution lines.
6. Do not modify `/home/iacopo/projects/mxfp4-mi50` (read only).

### When to stop
Iterate until three attempts in a row on the remaining biggest stage give < 2% each, or after
about 4 hours, whichever comes first.

### Report (append below and commit)
For each accepted change: kernel, what changed in the ISA, before/after time, the bit-identity
check. Then the new stage table and cold prefill tok/s at 2,048 / 4,096 (and 54,588 if the cards
are free for one minute). Finally the proposals that would need an order or precision change,
with their measured or estimated gains.

## Report

_(Codex appends here.)_

### Round 2 results

Four changes raised cold prefill throughput by **8.63% at 2,048 tokens**
and **8.05% at 4,096**. The 54,588-token run reached **1,696.05 tok/s**.
All 716 reference files matched byte for byte on every accepted build.
Most of the gain came from eliminating spills and repeated shuffles in
the full-width exchange finish.

Starting at `174f267` on `mistral5-isa2`, I re-profiled the merged 06d
engine before changing dispatch. The 2,048-row chunk spent 373 ms in
dense projections, 278 ms in routed MoE and 196 ms in exchange. I tested
the unfinished exchange work in `4bd16f7` first, then the largest stage,
dense projections. No summation order, precision, transport protocol,
page mapping, GDP checkpoint or workspace allocation changed.

### Checks and timings

The local harness in `build/isa/r2/` uses the 06d loader, arena and page
pool. Rebinding the old harness at 640,000 positions ran out of memory
on the second case. I fixed it to reuse one context, discard prefix state
and assert zero cached tokens on each timed request. Each test process
had a 250 s timeout. Before launching I checked both MI50s with
`rocm-smi --showuse --showpids`, the VRAM counters and both 110 W caps.
Single-card tests used bus 43 and less than 1 GB. The full passes used
TP2 on 43 and 63 with MTP off.

I captured the block 3 exchange operands, streams, norms and router
input, plus the block 0 dense input and weights, during baseline qa0
and boundary prefills. The old and new kernels ran on the same data.
The isolated times below are medians of six alternating HIP-event
measurements on 2,046 rows, scaled to the call count per trunk pass.
They exclude TP2 synchronization. Each accepted build also matched
**358/358 qa0 and 358/358 boundary R1 files** byte for byte, including
all logits, with IDs 34 and 2352. Cold rates per build are the medians
of two unprofiled requests per length, in 2K, 4K, 4K, 2K order.

| Local commit | Kernel and byte comparison on 29 and 2,046 rows | Isolated ms, before → after | Cold 2K / 4K tok/s |
|---|---|---:|---:|
| `174f267` | Starting build | — | 1,954 / 1,836 |
| `a972532` | 72 full-width finishes, three streams, normalized input and optional update | 88.68 → 28.53 | 2,075 / 1,944 |
| `389cdaa` | 28 routed finishes, every normalized latent value | 5.19 → 1.74 | 2,076 / 1,942 |
| `132b03d` | 28 shortcut reads and norms, every router input | 26.08 → 6.87 | 2,109 / 1,974 |
| `56ec1e7` | 28 router projections, every FP32 score | 46.14 → 42.58 | 2,122 / 1,984 |

### Generated code

- The original 3,072-wide finish used 208 bytes of scratch per thread.
  The kernel in `4bd16f7` still used 8. Loading the HC coefficients
  before the in-place stores and keeping the read vector in registers
  eliminated scratch. Four waves handle four rows with 128-bit buffer
  loads and stores. The first four lanes of wave zero each accumulate
  one row's rounded FP32 squares in FP64, in order, six batches of 512.
  This removes the repeated 64-lane shuffle loop. The 2K finish stage,
  including the latent path, fell from 99.12 to 37.65 ms.
- A half-wave handles each 768-wide latent. All four rows in the group
  fit in one LDS pass. Total finish time fell again to 32.58 ms.
- The shortcut specialization skips the mix and TP2 update, keeps the
  HC read on chip and writes the normalized vector directly. The profiler
  charges it to Other, which fell from 29.73 to 9.96 ms.
- The router keeps the stride-32 FMA chains and 16, 8, 4, 1, 2 tree.
  A DS swizzle crosses the 16-lane boundary. DPP supplies the remaining
  partners needed by lane zero of each half-wave. In the kernel body,
  160 `ds_bpermute` instructions became 32 `ds_swizzle` instructions,
  96 DPP adds and 32 DPP moves. Static waits fell from 176 to 48.
  Storing four scores at a time replaced 32 scalar stores with eight
  vector stores.

Resource counts use `build/isa/audit.py` on the production translation
unit compiled for gfx906 with `-O2 -fno-strict-aliasing`. Registers are
the AMDHSA next-free indices. LDS is bytes per workgroup, scratch is
bytes per thread and waves are the compiler's occupancy per SIMD.
These are static limits. For example, only five two-wave latent groups
fit in 64 KiB of LDS per CU.

| Kernel | VGPR | SGPR | LDS | Scratch | Waves |
|---|---:|---:|---:|---:|---:|
| Full finish before | 64 | 25 | 0 | 208 | 4 |
| Full finish after | 83 | 77 | 8,272 | 0 | 3 |
| Latent before | 62 | 12 | 0 | 0 | 4 |
| Latent after | 65 | 98 | 12,368 | 0 | 3 |
| Shortcut before, read / norm | 16 / 62 | 11 / 22 | 0 | 0 | 10 / 4 |
| Shortcut after | 81 | 77 | 8,272 | 0 | 3 |
| Router, both | 56 | 61 | 16,384 | 0 | 4 |
| Q8 GEMM, both store schedules | 127 | 98 | 28,544 | 0 | 2 |
| Q8 pack, plain / activation before | 20 / 26 | 18 / 36 | 0 | 0 | 10 / 9 |
| Q8 pack trial, plain / activation | 13 / 19 | 12 / 22 | 0 | 0 | 10 / 10 |

### Dense trials and stopping rule

The largest stage was still dense. I tested all three trials in one
loaded engine, with four cold 2,048-row profiles per configuration.
Each run order was followed by its reverse. The two follow-ups each used the
accepted router as their control. Each of the three consecutive
attempts saved **less than 2% of the stage**, so iteration stopped here.

| Attempt | Median dense ms | Time saved | Decision |
|---|---:|---:|---|
| Router swizzle, DPP and vector stores | 381.623 → 378.368 | 0.85% | Kept. All four dense pairs improved and isolated router time fell 7.7%. |
| Q8 direct stores | 378.368 → 377.127 | 0.33% | Rejected. The isolated gain was 0.10–0.17% with the general tail and cold rates did not improve consistently. |
| Q8 pack by eight rows | 378.368 → 378.498 | −0.03% | Rejected. The common plain pack was faster in isolation but the full stage was flat. |

Both rejected changes also passed all 716 file comparisons. Reordering
weight rows and scales gave each GEMM lane four adjacent outputs and cut static barriers
from eight to four. Up, multi-projection, down and down with an addend
matched bytewise, as did a 103-column tail and its guard. The first
four-wide-only build reached 2,130 / 1,990 tok/s. Keeping the general
tail gave 2,119 / 1,977. The dense diagnostic checked 444 panels and
1,796,617,152 values **per card** on boundary.

The pack trial replaced three lane permutes with a swizzle and two DPP
steps. All packed codes and widened scales matched, including padded rows,
on four plain widths and two activation widths. At width 3,072, 100 calls
fell from 6.56 to 5.63 ms. Four width-6,144 activation packs rose from
1.06 to 1.08 ms. Cold rates were 2,121 / 1,979 tok/s.

### Final stage profile and cold prefill

The table gives milliseconds per chunk in one separate 54,588-token
`QZ_M5_PROFILE=1` run of `56ec1e7`. The first four columns cover 2,048
new rows apiece. The last column covers the 1,340-row tail. Push and
finish are the two components of exchange. MQA includes the indexer.

| Stage / visible tokens | 2,048 | 4,096 | 32,768 | 53,248 | 54,588 |
|---|---:|---:|---:|---:|---:|
| Dense | 374.30 | 384.36 | 388.06 | 389.15 | 269.57 |
| Routed MoE | 282.89 | 282.95 | 285.59 | 289.83 | 218.11 |
| MQA | 63.14 | 190.96 | 311.10 | 423.65 | 290.48 |
| GDP | 105.31 | 107.46 | 109.08 | 106.75 | 71.05 |
| Exchange push | 96.87 | 101.78 | 100.55 | 99.97 | 68.25 |
| Exchange finish | 34.11 | 34.49 | 32.90 | 33.77 | 24.16 |
| Other | 11.10 | 9.42 | 9.59 | 9.50 | 9.60 |
| **Total** | **967.72** | **1,111.42** | **1,236.88** | **1,352.62** | **951.23** |

Exchange fell from 195.57 to 130.98 ms at 2K. Dense dominated the
whole prompt at 10.36 s over 27 chunks, followed by MQA at 7.66 s and
MoE at 7.64 s. MQA overtook dense in the last three chunks.

The unprofiled requests used the same 32,768 corpus IDs as 04f, repeated
and truncated to length. Times exclude model loading. The two short
baselines were remeasured on `174f267` in this session. The long run
was a single unpaired measurement. [Step 06d](step-06d.md) recorded
1,574.90 tok/s at that length.

| Tokens | Cold runs | Final ms | Baseline tok/s | Final tok/s | Change | Last ID |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 | 2 | 964.984 | 1,953.70 | **2,122.32** | +8.63% | 4091 |
| 4,096 | 2 | 2,064.635 | 1,836.06 | **1,983.89** | +8.05% | 1476 |
| 54,588 | 1 | 32,185.373 | — | **1,696.05** | — | 1110 |

The release library rebuilt successfully. At 640,000 positions each
card still used a 540,370,176-byte arena with 601,882,624 bytes free.
The final dense check matched 444 qa0 panels (25,465,248 values) per
card. The delayed-reader push test had zero overwrites in 12 trials.
Both peer-to-peer and forced `QZ_LINK=host` runs matched all 716 R1
files. Each also matched all 358 qa0 files with a seven-row chunk
limit, including the single-row tail in the fifth chunk.

### Proposals requiring a new arithmetic policy

These are estimates only. Neither change ran in the engine.

- FP16 TP2 payloads would halve the 1,988,100,096 bytes sent per card
  per full chunk. At unchanged bandwidth, halving a roughly 98 ms push
  would save at most about 49 ms before conversion and synchronization
  costs. Rounding each partial before summing changes the residuals.
- A Q8 router could reuse the packed shortcut already needed for
  latent-down. A 26-tile Q8 projection at K = 3,072 took about 1.02 ms
  in isolation. Scaling by eight tiles for 512 experts gives roughly
  9 ms for 28 calls, against 42.58 ms FP32, or about 34 ms of potential
  savings. This assumes proportional tile throughput. Quantizing the
  router weights and inputs and replacing the FP32 reduction tree can
  change expert selection, particularly near the cutoff.
