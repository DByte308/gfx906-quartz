# Step 05b: decode megakernel, fast

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 5. Depends on step 05a.

## Brief

### Goal
Bring the decode megakernel to the lab's speed or beyond, staying bit-identical to R1 (decode
orders).

### Reuse
SYNC, `/home/iacopo/projects/mxfp4-mi50` (port, don't include):
- **Low2 MXFP4 GEMV with pinned loads:** `gemv_mxfp4.hip`, `nemo/encoding/pin.inc`. Each
  32-weight block costs 9 vector instructions in Low2, against 11 in perm16. Load pinning took
  gate/up at T=1 to 88.9% of the HBM2 streaming peak.
- **Single-token MoE dispatch by router rank:** `nemo/route/one.h`, `single.h`. Each router rank
  names its own output slot; filter by owner, no readback and no sort. 107 µs per layer against
  142 µs for individual launches. Here every expert is split across the cards (TP), so each card
  runs all 10 experts on its half. Retune for the 2,048 × 768 / 768 × 2,048 shapes. The 64-block
  down kernel suits TP2; PR #48's note about LDS sized for 1,024 values per expert does not apply
  to TP2.
- **Native Q8_0 dense GEMV:** the lab's FDOT2 path (`results/nemo/model/q8/native.patch`), or the
  codebase's own `quartz/kernels/gemv.h`. Pick by measurement.
- **P0's decode exchange:** the single-row fused HC sum (`results/nemo/model/p0/README.md`).
- Decode-side mixed MMVQ choices are allowed: one row per step makes the choice fixed.

### Decisions already taken
- Orders follow the fastest kernels; R1 decode and the CPU tools adopt them (decode entries).
- No precision changes without the maintainer: FP32 accumulations, FP16 K/V.

### Gate (each ≤ 5 min; one process)
1. **Bitwise vs R1** (`QZ_M5_MSCHK=1`): the same set as 05a (qa0, qa1, code with 32 steps; the
   boundary across 2,048 → 2,060).
2. **R1 = CPU** with the new decode orders: `cpu_tp2` on qa0's decode steps.
3. **Speed** (unprofiled, steps/s), against the lab's P0 graph decode with MTP off:
   - the short code prompt plus 39 steps: lab 65.7;
   - 64 steps after a cold 54,588-token prefill: lab 37.0.
   This is the phase B performance check for decode. If it is missed, report the largest phase
   with a proposal.
4. **Time per phase** for one decode step (profiling build): GDP, MQA (dense and sparse), MoE,
   dense, head, barriers and exchange.

### Out of scope
MTP (stage 7), sampling, batching, the page pool.

### Rules
GPU use: free MI50s, leave empty. Exchange rule; writes only. Local commits only, no
attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the kernels chosen with numbers, the gate outputs, and the per-phase breakdown.

## Report

_(Codex appends here.)_
