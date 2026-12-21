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
