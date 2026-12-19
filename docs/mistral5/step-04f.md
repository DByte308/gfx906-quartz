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
