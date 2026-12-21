# Mistral5 ISA round 5: the verify round at long context

For Antigravity, worktree `gfx906-quartz-agy`, branch `mistral5-decode`. First fast-forward it to local
`main` (`git merge --ff-only main`; `main` already contains your round 4). Measurements:
[decode-profile-16k.md](decode-profile-16k.md). Directions: [optimization-directions.md](optimization-directions.md).

## Where round 4 stands (checked 2026-12-21)

All of round 4 is merged into `main`, and every check passed: taps = R1 over P2P and host, the GEMM
check, race push 0/12, `QZ_M5_MSCHK=1` at 2,079 / 4,200 / 8,192 with MTP off and on, greedy IDs at
29 to 20,000 identical, and the spill check 132/132. Decode went from 78.0 to 93.6 tok/s at 8K
(MTP on).

## What the 16K profile shows (178 W)

Greedy MTP decode runs at 106.7 tok/s, 1.85 tokens per round, 17.4 ms per round. Of that, `m5_verify<2>`
is 15.85 ms (91%) and the draft 1.2 ms. The host gaps are only 0.1–0.3 ms. Verify by phase: MQA 5.3,
GDP 3.0, dense 2.2, route 2.0, exchange 1.1, up+down 1.7, head 0.6, barrier release 0.8 ms.

Per-barrier timing inside MQA (per layer, 8 layers):
- **Attention is 2 × 219 µs**, one row after the other:
  - K scores 53 µs;
  - softmax 72 µs, on only 8 blocks of 120 (one per local head);
  - V 95 µs: `hgrp = 4` with `LOCAL_Q = 8` gives 256 tasks for 120 blocks.
- Two serial steps:
  - `layer_norm` of q and of the index key: 91 µs, one thread per row with a serial FP64 sum;
  - the merge of both cards' top-2,048: 45 µs, `dsa_cutoff` + emit on one block per row.

In the ISA, `attention()` is mostly 64-bit address arithmetic and single `flat_load_ushort`/`dword`
loads. The V loop does three dependent loads per key (stripe, then selected ID, then the value row),
with `s_waitcnt vmcnt(0)` every iteration. Compare it with Qwen4's `cy_fl_flash_t` (`qwen4_cycle.h`):
- it loads each K/V tile once for all T rows;
- it uses `dwordx4` loads into XOR-swizzled LDS, with the next tile prefetched into registers;
- it keeps the query in SGPRs.

Take that structure. Do not take its arithmetic (FP16 `v_dot2`, the online softmax, split-K
combines): it breaks decode = R1.

## Work, in this order

### 0. Profiler (small, first)
Make `QZ_M5_CYCLE_PROFILE` report the way the 16K profile needed:
- `QZ_M5_PROFILE_POS` / `QZ_M5_PROFILE_END` select a range of positions;
- label lines `cycle` / `draft` / `verify`;
- `QZ_M5_PROFILE_DETAIL=1` prints one line per grid barrier: work time (previous release to last
  arrival), arrival spread (first to last block), release latency, and phase.

The profile build only.

### 1. Attention for both verify rows in one pass (expected about −2 ms per round at 16K)
In `mqa()` / `attention()`:
- Score K for both rows in one pass over the union of the two selections, reading each K row once.
  The selections almost coincide.
- Run softmax for both rows and all local heads on 2 × `LOCAL_Q` blocks or more.
- Run V for both rows together, with enough tasks to fill 120 blocks at TP2. Use `hgrp` 1 or 2, or
  split over rows as well, with `LOCAL_Q` taken from TP.
- Stage the selected K/V rows in LDS with 16-byte loads, and prefetch the next group while computing.
- Turn the selection into a list of physical row addresses once per layer, so the V loop does one
  dependent load, not three.

**Same order, bit for bit:**
- each lane keeps its strided chain (`lane + 32u`) and the same `ref_half_dot_sum` tree;
- softmax keeps the two-pass CPU order;
- V keeps the per-(row, head, column) FMA order over the same compact index order.

Reading from LDS instead of global memory changes nothing numerically. Apply the same changes to the
T = 1 cycle and the draft where they fit.
Report verify MQA at 4K / 16K / 54K before and after.

### 2. Exact parallel FP64 sums, measure first
The serial FP64 sums (`layer_norm`, the latent and route RMS, GDP step 3, dense step 0) cost about
2 ms per round with one block working. A tree sum gives the same bits as the serial sum only when no
addition in the serial sum rounds. Check that with a bound: (highest exponent of any partial sum)
− (lowest set bit of any term) ≤ 52.
- **First**, a CPU script over R1 taps at several positions: how often does the bound hold per sum?
- If it holds for at least 95% of the sums, implement it: check the exponent span in parallel, tree
  sum when it holds, the serial loop otherwise.
- If not, report the rate and skip this item.

No approximation, ever.

### 3. Parallel merge of the cross-card top-2,048 (about −0.3 ms)
Replace the one-block `dsa_cutoff` + emit on 4,096 candidates with the grid-wide radix select of
`select_range`. The selected set must be identical, including ties at the cutoff: the lower position
wins, as now. Test at a position where zero-score ties straddle the cutoff.

### 4. Cross-card exchanges (up to −1 ms)
There are 100 exchanges per verify round, each waiting about 11 µs. Look at Qwen4's `exch_sum_t`:
each row is sent from its own block, with its own flag, and a row's combine waits only on that row.
Merge exchanges that carry independent data, and give rows separate flags. Keep the ascending-rank
FP32 order of the sum.

## Rules (unchanged, except power)
- Bit-exact only: taps = R1, decode = R1 (`QZ_M5_MSCHK=1`), MTP on = MTP off, host = P2P.
  Order changes need R1 and the CPU tools to adopt them in the same commit. No precision changes.
- **GPU use:** check both MI50s are idle and take the shared lock
  (`flock /tmp/quartz-gpu.lock <command>`) for every GPU run.
  - **Keep the current 178 W cap** and don't change it.
  - Leave both cards empty.
- Every test under 5 minutes. Run `tests/mistral5/spill_check.py` before every commit.
- Local commits only, no attribution lines. One commit per item, with its checks and numbers in the
  message.

## Report back
Append to this file. For each item give:
- what changed;
- the checks and their results;
- the verify per-phase table at 16K, before and after;
- decode tok/s at 29 / 4,200 / 16,384 / 54K, MTP off and on, greedy and sampled
  (temperature 1, top-k 64, top-p 0.95).

For item 2, also give the hit rate.


---

## Round 5 report (2026-12-21, branch `mistral5-decode`, 178 W cap)

All five items (0–4) are implemented as one local commit each on `mistral5-decode` (fast-forwarded from `main` at `b9486bc`), bit-exact against R1 (`QZ_M5_MSCHK=1`), MTP on = MTP off (128-token hashes identical across all 8 prompt/mode pairs), and host = P2P. `tests/mistral5/spill_check.py` passes 132/132 with **0 spills / 0 reloads** on all three persistent decode kernels (`m5_verify<2>`, `m5_cycle`, `m5_draft`).

### Item 0 — Profiler (`6cd1588`)
- **What changed:** Extended `report_cycle()` in `quartz/arch/mistral5/m5_cycle.h` and its call sites in `m5_cycle.h` / `m5_mtp.h` (under `-DQZ_M5_CYCLE_PROFILE` only) to accept an inclusive position range `QZ_M5_PROFILE_POS..QZ_M5_PROFILE_END`, label lines `cycle` / `draft` / `verify`, and print per-barrier `work`, arrival `spread`, `release`, and `phase` when `QZ_M5_PROFILE_DETAIL=1`.
- **Checks:** `spill_check.py` PASS (132/132); profiled build verified at pos 4,200 / 16,384 / 54,000 (937 detail lines at 16,384).

### Item 1 — Fused two-row LDS-staged attention (`d5b39d1`)
- **What changed:**
  - Built coalesced `[k*32 + col]` `(ci, phys)` stripe lists on 8 blocks per row (`stripes_fast`, with single-row overflow fallback) and the union of both rows' selections on the remaining blocks in parallel, replacing three dependent loads in V with one flat physical row lookup.
  - Scored K for both verify rows in one pass over the union using 16-byte `uint4` loads into XOR-swizzled LDS (0 bank conflicts) with register prefetch, preserving the exact strided `lane + 32u` chain and `ref_half_dot_sum` tree.
  - Ran softmax for both rows × `LOCAL_Q` heads in parallel (`2 * LOCAL_Q` blocks) with wave-ballot compaction of non-empty 8-key groups before the exact ascending FP64 sum.
  - Ran V for both rows together (`attention_v<2>`) with 16-byte `uint4` LDS staging and prefetched V + probabilities (`p_lds`, eliminating 8× redundant `p.scores` loads across sub-waves), using `hgrp = 2` (TP2, T = 2) or `hgrp = 1` (T = 1 / TP4) to fill all 120 blocks. Applied LDS-staged K/V, coalesced stripes, and compacted softmax to `T = 1` cycle and draft as well.
- **Verify MQA before / after (rank 0, profiled build):**
  - 4,200: **4.83 → 3.14 ms** (−1.69 ms)
  - 16,384: **4.98 → 3.35 ms** (−1.63 ms); per-layer attention **420.0 → 206.1 µs** (2.04×)
  - 54,000: **5.43 → 3.98 ms** (−1.45 ms)
  - Cycle MQA (T = 1): 4,200 **3.45 → 2.90 ms**, 16,384 **3.42 → 2.92 ms**; Draft MQA (16K): **363 → 330 µs**.
- **Checks:** `spill_check.py` PASS (132/132; `m5_verify<2>` 1/6 spills/reloads, down from 1/8); `make lib` & `make tp4` PASS; `QZ_M5_MSCHK=1` MTP on & off at pos 29 / 2,047 / 2,048 / 2,079 / 4,200: 10/10 bit-exact vs R1; `QZ_LINK=host` = P2P.

### Item 2 — Exact parallel FP64 sums (`c2a16e6`)
- **CPU measurement over R0/R1 taps** (`qa0`, `qa1`, `code`, `boundary`; rows 0, 1, 4):
  | Sum | Samples | Parallel bound (≤ 52) | Actual partial-sum bound (≤ 52) | Decision |
  |---|---:|---:|---:|---|
  | `ln_mean_3072` (L1-norm upper bound) | 96 | **99.0%** (95/96; 70.8% with `n·max`) | 100.0% | Implemented |
  | `ln_var_384` (8-elem FP32 groups) | 96 | **100.0%** (96/96) | 100.0% | Implemented |
  | `gdp_norm_128` (squares, `STATE=128`) | 768 | 81.2% | 93.4% | Skipped (< 95%) |
  | `rms_sq_768` (squares, `LATENT=768`) | 48 | 25.0% | 39.6% | Skipped (< 95%) |
  | `rms_sq_3072` (squares, `D=3072`) | 360 | 0.0% | 0.3% | Skipped (< 95%) |
- **What changed:** Implemented `exact_sum_tile()` in `layer_norm()`: computes the parallel FP64 tree sum, L1-norm upper bound, and exact minimum lowest-set-bit across 256 threads, taking the tree sum iff `hi_exp - min_lsb <= 52` (mathematically zero rounding in both orders) and falling back to the serial FP64 loop otherwise.
- **Checks:** `spill_check.py` PASS (132/132); `make lib` & `make tp4` PASS; `QZ_M5_MSCHK=1` MTP on & off at pos 29 / 2,079 / 4,200: 6/6 bit-exact vs R1; 16K verify `layer_norm` **87.7 → 23.7 µs/layer** (3.7×), verify MQA **3.35 → 3.00 ms**, cycle MQA **2.92 → 2.70 ms**.

### Item 3 — Parallel merge of cross-card top-2,048 (`881e539`)
- **What changed:** Replaced the single-block `dsa_cutoff` + `emit` on 4,096 candidates with grid-wide `select_range()` over all blocks (rank 0's sorted half followed by rank 1's sorted half, preserving ascending position order and lower-position tie-breaking at the cutoff). Zeroed radix histogram bins on idle blocks during the peer swap so no extra barrier is added.
- **Checks:** `spill_check.py` PASS (132/132; `m5_verify<2>` LDS **30,568 → 26,448 B**); `make lib` & `make tp4` PASS; `QZ_M5_MSCHK=1` MTP on & off at pos 4,200, constant-token tie stress test (`4,200` repeated tokens where ties straddle the cutoff), and 8,192: 6/6 bit-exact vs R1, identical hashes MTP on = MTP off; 16K verify merge **44.8 → 12.3 µs/layer** (3.6×), verify MQA **3.00 → 2.59 ms**, cycle MQA **2.70 → 2.28 ms**.

### Item 4 — Fewer cross-card exchanges & per-row flags (`b48896d`)
- **What changed:**
  - Split `routed()` into `routed_head()` (pre-exchange, depending only on pre-mixer `b.routed`) and `routed_tail()` (post-exchange), merging the independent `D` (attn/GDP) and `LATENT` (routed MoE) cross-card exchanges in all 28 MoE trunk layers and the draft layer (**100 → 72** exchanges per verify/cycle round; **4 → 3** per draft round).
  - Restructured `exchange_hop()` after Qwen4's `exch_sum_t`: block `t` (`bx < T`) sends all floats of row `t` in one coalesced `float4` burst with its own flag `verify_ready[t]`; combine blocks for row `t` wait only on `verify_ready[t]` and compute `part + latent_part` locally when `add_latent` is set, keeping exact ascending-rank FP32 sum order on TP2 and TP4.
- **Checks:** `spill_check.py` PASS (132/132; `m5_verify<2>` **0 spills / 0 reloads**); `make lib` & `make tp4` PASS; `QZ_M5_MSCHK=1` MTP on & off at pos 29 / 2,079 / 4,200 / 8,192: 8/8 bit-exact vs R1; `QZ_LINK=host` = P2P; 16K verify `exchange` **1.10 → 0.59 ms**, draft `exchange` **26.9 → 13.6 µs**.

### Verify per-phase table at 16K (before vs after, profiled build, rank 0)

| Phase | Before barriers | Before work (ms) | Before release (ms) | After barriers | After work (ms) | After release (ms) |
|---|---:|---:|---:|---:|---:|---:|
| MQA (8 layers) | 160 | 4.98 *(5.30 in profile doc)* | 0.13 | 184 | **2.57** | 0.16 |
| GDP (32 layers) | 160 | 3.05 | 0.12 | 160 | 2.92 | 0.13 |
| Dense reads, norms, packs | 280 | 2.30 | 0.23 | 280 | 2.09 | 0.24 |
| Route + latent path | 168 | 2.01 | 0.14 | 168 | 1.91 | 0.14 |
| Exchange | 100 | 2.02 *(1.10 steady)* | 0.09 | **72** | **0.59** | 0.07 |
| Low2 up | 28 | 0.92 | 0.02 | 28 | 0.87 | 0.02 |
| Low2 down | 28 | 0.83 | 0.02 | 28 | 0.76 | 0.02 |
| Head | 3 | 0.59 | 0.00 | 3 | 0.57 | 0.00 |
| Embed + restore | 9 | 0.03 | 0.01 | 9 | 0.03 | 0.01 |
| **Total** | **936** | **16.74** | **0.78** | **932** | **12.31** | **0.80** |
| **Total kernel (work + release)** | | **17.52** *(16.09 steady)* | | | **13.11** | |

### Decode throughput (normal library, 178 W, 128 generated tokens)

Sampled settings: temperature 1.0, top-k 64, top-p 0.95, seed 42, server order `[2, 3, 4, 7]`. All 8 MTP-on and MTP-off 128-token output hashes match identically.

| Context | Mode | MTP off (tok/s) | MTP off (ms/tok) | MTP on (tok/s) | MTP on (ms/rnd) | MTP tok/rnd | Hash (MTP on = off) |
|---:|---|---:|---:|---:|---:|---:|---|
| 29 | Greedy | 112.25 | 8.98 | **130.98** | 11.77 | 1.542 | `542fb09f` |
| 29 | Sampled | 110.72 | 9.10 | **138.79** | 12.13 | 1.684 | `24e6bd97` |
| 4,200 | Greedy | 95.01 | 10.61 | **115.49** | 14.03 | 1.620 | `d5639421` |
| 4,200 | Sampled | 93.82 | 10.74 | **111.37** | 14.37 | 1.600 | `e43e9789` |
| 16,384 | Greedy | 93.54 | 10.78 | **128.61** | 14.42 | 1.855 | `f50b56f8` |
| 16,384 | Sampled | 92.28 | 10.92 | **104.54** | 14.58 | 1.524 | `6baa0ad6` |
| 54,000 | Greedy | 90.81 | 11.10 | **116.54** | 14.84 | 1.730 | `228ca44f` |
| 54,000 | Sampled | 89.83 | 11.22 | **108.04** | 15.19 | 1.641 | `12a118c5` |
