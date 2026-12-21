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
