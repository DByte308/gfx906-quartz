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
