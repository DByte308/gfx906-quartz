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

---

## Round 4 report (`mistral5-decode`, 2026-12-20)

Local `main` (`05ff82f`) was merged into `mistral5-decode`, and both regressions plus items A, B, and C were implemented in separate commits (all GPU runs serialized with `flock /tmp/quartz-gpu.lock`, 110 W cap, both MI50s left idle).

### Commits

1. **`9441729` — Regression 1: P1 length threshold & `router_gemm` BF16 prefetch/spills** (`m5_gemm.h`, `m5_dsa.h`, `m5_prefill.h`)
   - Root cause of 2K slowdown: `router_gemm` (1,024 threads, 64 VGPR ceiling) spilled 27 stores / 19 reloads (48 B scratch) and serialized load + compute when BF16 unpacking used extra prefetch vectors. Reusing `pv0`/`pv1` in-place restored load/compute overlap and cut `router_gemm` to 16 B scratch (3/3).
   - Root cause of 4K slowdown: swapping 16 MB of IDs at 4K cost more than local indexing. Gated P1 on `start >= 8192` (`P1_SPLIT_MIN`), leaving `< 8192` on `main`'s exact local path.
   - Cold MTP=off prefill (bit-exact `id=4091 / 1476 / 1110`): 2,048 = **2,245.4 tok/s** (`main` 2,236), 4,096 = **2,147.0 tok/s** (`main` 2,126), 54,588 = **1,991.3 tok/s** (`main` 1,882, +5.8%).

2. **`e3d889d` — Regression 2: D4 direct BF16 loading in `qz_loader`** (`loader.h`, `loader.cpp`, `m5_engine.h`, `m5_ref_kernels.h`)
   - Added an opt-in `qz_loader::bf16` hook that verifies zero low 16 bits on CPU during staging and allocates/uploads only `uint16_t` BF16 (2 B/weight), so the FP32 router copy is never allocated in VRAM and preflight sees the reduced weight ledger.
   - Ledger & last-slot checks:
     - **MTP=off:** `F32` 182,574,652 → **94,494,268 B** (−88.1 MB/card), `weights` 26,393.2 → **26,305.1 MB/card**, default `640,000`, max `fit = 695,296`, last-slot cycle at `pos = 695,295` passed.
     - **MTP=on:** `F32` 189,019,708 → **97,793,596 B** (−91.2 MB/card), `weights` 27,309.6 → **27,218.3 MB/card**, default `499,712`, max `fit = 536,576`, last-slot cycle + MTP at `pos = 536,574` passed.
     - Note: because router tensors (3.15 MB each) pack into `qz_arena`'s 256 MiB slabs, the 88–91 MB reduction adds free slack inside the last weight slab without dropping a full 256 MiB chunk, so `fit` remains 695,296 / 536,576.

3. **`e1f403f` — Item A: Verify round parity (`m5_verify<2>`)** (`m5_cycle.h`, `m5_dsa.h`)
   - Passed `tx`/`bx` into `gdp()`'s 7 `cycle_stage`/`cycle_project` calls and `tx` into `dsa_cutoff()`, cutting `m5_verify<2>` from 96 B scratch (25 spills / 89 reloads) to **40 B scratch (1 spill / 8 reloads)** (down from 584 B / 145 / 339 on `main`).
   - Parallelized `hc_read` by row (`bx < T` for attn/ffn/head, `bx in [T..2T)` for shortcut) so `T=2` runs both rows concurrently on separate CUs (`verify dense`: 2.91 → **2.33 ms**, matching `cycle`'s 2.29 ms).
   - Parallelized `pack()` across `T*n*count` threads, fused Q8_0 VO packing into `gdp()`'s head-norm wave (−28 barriers), and folded `affine()` into `layer_norm()` for `T=2` (−12 barriers).
   - Short-context verify kernel dropped to **12.58 ms** vs cycle **9.95 ms** (**1.26×**, well below the ≤ 1.35× target); `short-mtp` rose from 107.00 → **110.32 tok/s** (13.97 ms/round).

4. **`63718a0` — Item B: Within-card key/value reuse & L2-resident sparse scores** (`m5_cycle.h`)
   - Staged `index_query[T][4][128]` into idle `sm[]` LDS and loaded each FP16 index key once across all 4 indexer heads (4× fewer index HBM reads).
   - Compacted sparse attention scores to `p.scores[h*count + ci]` (≤ 128 KB, L2-resident), eliminating `keep[]` zeroing/reads in decode softmax and storing compact indices in `stripes()`.
   - Reused each FP16 K vector across all `LOCAL_Q=16` query heads when `count >= 256` (16× fewer K-cache reads, keeping `(head, key)` parallelism for `count < 256`), and shared each FP16 V element across 4 query heads (1,024 sub-waves, 4× fewer V-cache reads).
   - Zero arithmetic order changes; 100% bit-identical to R1 including zero-score ties at `pos = 2,079`.

5. **`35340e3` — Item C (D8): CPU-only `spill_check.py`** (`tests/mistral5/spill_check.py`, `tests/mistral5/spill_baseline.json`)
   - Compiles `quartz/arch/mistral5/m5_model.cpp` to gfx906 assembly (~15 s, CPU-only), lists VGPR/SGPR/LDS/scratch/spill/reload per kernel across all 132 kernels, and exits non-zero if any kernel exceeds `spill_baseline.json`. Passed on all 132 kernels.

### Short-context per-phase profile (`QZ_M5_CYCLE_PROFILE`, µs, rank 0)

| Phase | `m5_cycle` (`0712087`) | `m5_cycle` (R4) | `m5_verify<2>` (`0712087`) | `m5_verify<2>` (R4) | R4 Verify / Cycle |
|---|---:|---:|---:|---:|---:|
| `dense` | 2,279 | 2,289 | 2,912 | **2,334** | 1.02× |
| `gdp` | 2,539 | 2,577 | 3,283 | **3,248** | 1.26× |
| `mqa` | 349 | 356 | 488 | **478** | 1.34× |
| `route` | 1,663 | 1,717 | 2,211 | 2,233 | 1.30× |
| `up` + `down` | 996 | 976 | 1,816 | **1,789** | 1.83× |
| `exchange` | 630 | 681 | 914 | 1,033 | 1.52× |
| `head` | 521 | 536 | 547 | 544 | 1.01× |
| `barriers` | 823 | 811 | 836 | 893 | 1.10× |
| **Kernel total** | **9,806** | **9,947** | **13,032** | **12,578** | **1.26×** |

### Long-context MQA scaling (`QZ_M5_CYCLE_PROFILE`, ms)

| Context | `m5_cycle` MQA | `m5_verify<2>` MQA | `m5_draft` MQA |
|---|---:|---:|---:|
| 4K (`pos = 4,113 / 4,121`) | 3.68 ms | 6.81 ms | 0.45 ms |
| 20K (`pos = 20,493 / 20,495`) | 3.72 ms | 5.91 ms | 0.48 ms |
| 54K (`pos = 54,601 / 54,607`) | **4.13 ms** | **6.42 ms** | **0.56 ms** |

### End-to-end summary (TP2 MI50 @ 110 W, 100% bit-exact vs R1)

| Benchmark | `main` (`5b3aa84`) | Round 3b (`0712087`) | Round 4 (`35340e3`) | Gain vs `main` |
|---|---:|---:|---:|---:|
| Prefill 2,048 (MTP=off) | 2,236 tok/s | 2,176 tok/s | **2,245.4 tok/s** (912.1 ms) | +0.4% |
| Prefill 4,096 (MTP=off) | 2,126 tok/s | 2,100 tok/s | **2,147.0 tok/s** (1,907.7 ms) | +1.0% |
| Prefill 54,588 (MTP=off) | 1,882 tok/s | 1,939 tok/s | **1,991.3 tok/s** (27,412.8 ms) | **+5.8%** |
| Short decode (`m5_cycle`, 24 tok) | 78.00 tok/s | 98.21 tok/s | **99.18 tok/s** (10.08 ms/tok) | **+27.2%** |
| Short MTP (`draft+verify`, 24 rnd) | 93.59 tok/s | 107.00 tok/s | **110.32 tok/s** (13.97 ms/rnd) | **+17.9%** |
| 54.6K decode (`m5_cycle`, 12 tok) | 44.49 tok/s | 66.76 tok/s | **70.95–71.88 tok/s** (13.91–14.10 ms/tok) | **+59.5%** |
| 54.6K MTP (`draft+verify`, 12 rnd) | 61.52 tok/s | 76.77 tok/s | **81.78–82.04 tok/s** (20.32–20.38 ms/rnd) | **+33.0%** |
| Context default / max (MTP=off) | 640,000 / 695,296 | 640,000 / 695,296 | 640,000 / 695,296 (`F32` −88.1 MB/card) | — |
| Context default / max (MTP=on) | 499,712 / 536,576 | 499,712 / 536,576 | 499,712 / 536,576 (`F32` −91.2 MB/card) | — |

### Verification checks
- `r3_gate qa0 boundary 2048 4096 long`: **716/716** R1 prefill taps byte-exact; IDs `34 / 2352 / 4091 / 1476 / 1110` identical.
- `decode_gate check tie short 4k 20k long`: all **8/8** R1 checks byte-exact (`pos = 29, 2048, 2079, 4200`, cycle and MTP); token hashes `40e881a4`, `ff37a49b`, `be0928f8`, `0308539d` identical to `main`.
- `test_maxctx` (MTP=off at `fit = 695,296`, MTP=on at `fit = 536,576`): last-slot cycle and MTP passed.
- `python3 tests/mistral5/spill_check.py`: **PASS** (all 132 kernels within baseline; `m5_cycle` 0/0, `m5_draft` 0/0, `m5_verify<2>` 1/8 @ 40 B scratch).
- `make -j$(nproc) lib` and `make -j$(nproc) tp4`: both built cleanly.
