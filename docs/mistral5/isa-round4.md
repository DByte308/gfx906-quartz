# Mistral5 ISA round 4: verify round, within-card split-KV, two follow-ups

For Antigravity, worktree `gfx906-quartz-agy`, branch `mistral5-decode` (from `mistral5-isa3`). Directions and
measurements: [optimization-directions.md](optimization-directions.md).

## Where round 3b stands (checked 2026-12-19, 21:10)

`a4921b0` … `0712087` (D6, D5/D2, P1, D1, D4) were checked by Claude on a separate build of
`0712087`. Everything passed:
- 716 taps = R1 over P2P and `QZ_LINK=host`.
- GEMM check: 444 panels per card bit-exact.
- `exchange_race push` 0/12.
- Decode = R1 with `QZ_M5_MSCHK=1` at 29 and 4,200 tokens, MTP off and on.
- Greedy 32 IDs at 29 / 2,048 / 4,096 / 20,000 identical to `main` (MTP off, MTP on, host = P2P).
- `make lib` and `make tp4` build.

Two things to fix first (rule: regressions before new work):

1. **P1 slows 2K and 4K prefill.** Cold MTP off, gate corpus, same session as `main`:
   2,048 = 2,176 tok/s (`main` 2,236, −2.7%), 4,096 = 2,100 (2,126, −1.2%). The 54,588 case
   gains: 1,939 (1,882, +3.0%). Swapping the 16 MB of IDs costs more than it saves while the
   indexer is cheap. Split the query rows only above a measured length threshold, and leave
   prefill below it exactly as `main` has it.
2. **D4 doesn't free the memory.** The ledger still reports `F32=182574652` per card and
   `fit=695296`. Allocate the router as BF16 (91 MB per card), free the FP32 copy before the
   cache is sized, and let preflight see the smaller number. Expected about +7,900 positions of
   context per card (default and maximum). Check: the ledger, `fit`, and the last-slot test at
   the new maximum, MTP on and off.

## Round 4 work, in this order

### A. The verify round (MTP is on by default)
After round 3b, MTP adds only +9% at short context (98.2 → 107.4 tok/s in your numbers; it was
+28% at step 07b). The one-token cycle got the exchange, latent RMS and barrier changes; the
verify round got only part of them. Go phase by phase with `QZ_M5_CYCLE_PROFILE`:
- Bring every T = 1 change to `m5_verify<2>` where it applies: the parallel exchange, the
  redundant latent RMS, `route()` overlapped with the pack, the batched router loads.
- Get the remaining verify spills (7 stores / 27 reloads, 64 B scratch) to zero if it's cheap.
- Target: verify round ≤ 1.35× the cycle at short context. Report the per-phase table before
  and after.

### B. Within-card split-KV decode attention and index scoring (rest of D1)
At 54K: verify MQA 7.26 ms, cycle MQA 5.06 ms after the cross-card split. Llaminar's MI50 decode
loses only about 3 ms per token from 2K to 62K by splitting the KV range over 16 waves per head
and keeping the decode top-k in L2.
- Split the scoring and the 2,048-key attention over many workgroups per card, and combine the
  partials in a **fixed** order. If the attention sum order changes, R1 (and `cpu_tp2` if it
  covers decode) must adopt the same order in the same commit, and `m5_order.h` must say so.
  That's an order change, allowed; no precision change.
- The selected set must stay exact, including ties at the cutoff (lower position wins, as now).
  Test a position where zero-score ties straddle the cutoff, like the 07c control at 2,079.
- Report MQA ms at 4K / 20K / 54K for the cycle and verify, and decode tok/s MTP off and on at 54K.

### C. Spill and scratch check (D8)
`build/isa/spill_check.py` (or a test script in the repo): compile `m5_model.cpp` to assembly and
list VGPRs, scratch bytes, spill stores and reloads per kernel. Save a baseline file, and exit
non-zero when any listed kernel exceeds it. CPU only, under two minutes. Run it before every commit.

## Rules (unchanged)
- Bit-exact only: taps = R1, decode = R1 (`QZ_M5_MSCHK=1`), MTP on = MTP off, host = P2P.
  Order changes need R1 and the CPU tools to adopt them in the same commit. No precision changes.
- **GPU use:** check both MI50s are idle and take the shared lock
  (`flock /tmp/quartz-gpu.lock <command>`) for every GPU run, so you don't collide with the
  other sessions. Keep both cards at 110 W and leave them empty.
- Every test under 5 minutes. Local commits only, no attribution lines.
- One commit per item, with its checks and numbers in the message.

## Report back
Append to this file: per item, what changed, the checks with results, and before/after numbers
(prefill 2,048 / 4,096 / 54,588; decode short and 54K, MTP off and on; context default and maximum).
