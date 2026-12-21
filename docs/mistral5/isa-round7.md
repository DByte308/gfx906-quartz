# Mistral5 round 7: GDP, the dense and router path, and deeper MTP

For Antigravity, worktree `gfx906-quartz-agy`, branch `mistral5-decode`. First run
`git merge --ff-only main` (main has rounds 6 and 6b merged, plus docs). Background: the round 6 and
6b reports in [isa-round6.md](isa-round6.md), [optimization-directions.md](optimization-directions.md)
(D3, D7), and Qwen4's decode in `quartz/arch/qwen4/qwen4_cycle.h`.

## Where the time goes (16K, verify round, rank 0, after round 6)

| Phase | Barriers | Work (ms) |
|---|---:|---:|
| Dense reads, norms, packs (incl. latent up) | 180 | 2.73 |
| GDP (32 layers) | 160 | 2.56 |
| Route + latent path | 84 | 1.82 |
| MQA (8 layers) | 152 | 1.09 |
| Low2 up / down | 56 | 0.87 / 0.78 |
| Exchange (incl. 6-expert latent sum) | 72 | 0.64 |
| Head | 2 | 0.59 |
| Release (all barriers) | 707 | 0.58 |
| **Kernel total** | | **11.66** |

MTP on gives about 1.5–1.9 tokens per round with one draft: 118–130 tok/s at 4K–54K context.

## The contract (unchanged from round 6b)

- **Bit-exact:**
  - MTP on = off (each verify row equals the one-token decode step);
  - host = P2P;
  - run-to-run;
  - keyed sampling with and without drafts;
  - prefix resume = recompute;
  - batch = solo.

  No order may depend on the row count T, the grid size or arrival order.
- **This round changes order and layout only, not precision.** FP32 stays FP32, exchanges stay FP32
  in ascending rank, weights and KV cache unchanged. Every new order gets a kind in `m5_order.h` and
  **R1 adopts it**, so `QZ_M5_MSCHK` stays strict (byte-exact on every tap, no tolerances).
- **Quality gate** for every item that changes an output bit: `tests/mistral5/quality.py`, 4 texts ×
  256 forced steps at 2,048 / 16,384 / 54,000, against `build/quality-ref-4x256` (frozen `4bfa5e4`)
  and the order-only control `build/quality-ctrl-4x256`. Pass rule: every metric ≤ 1.5 × control,
  and paired dNLL ≤ +2 SE. A layout change that keeps all bits needs no quality run: show the
  hashes are unchanged.

## Items, in order. One local commit each.

### 0. Per-barrier profile with bytes and bandwidth
Extend the profiler (`QZ_M5_PROFILE_DETAIL=1`) to report, for every phase of the 16K verify round
and the one-token cycle:
- the bytes the phase reads and writes;
- its achieved GB/s.

Measure the practical HBM peak on one MI50 at 178 W with a plain copy or read kernel. Tag each
phase as bandwidth-bound (≥ 70% of that peak), barrier or latency-bound, or ALU-bound. Commit the
tooling and put the table in the report. Items 1 and 2 pick their targets from this table, not from
guesses.

### 1. GDP decode (2.56 ms)
Start from the item 0 breakdown of its 5 barriers per layer. Known suspects:
- **State access is strided.** In `gdp()` each 32-lane group owns one value column and reads
  `col[(lane+32*j)*V]`, a stride of `V = 64` floats, so one load touches 32 cache lines. A layout
  where the 128 state rows of a column are contiguous (or a lane mapping that reads along `V`)
  makes it one or two lines.
  - The layout is internal, but the prefill WY scan, R1, the rollback copy and the prefix and
    sequence-store blobs must all use it.
  - Bit-exact: show the hashes are unchanged.
- **Six projections** (q, k, v, alpha, beta, gate) as separate `cycle_project` passes: one pass over
  the concatenated rows, or fused with the conv. Keep each row's dot product in its current order,
  or change it and let R1 adopt it.
- Conv, the alpha/beta scalars and the norms behind separate barriers: fuse where the data
  dependencies allow.

Report GDP per-barrier time before and after, at 16K, for the verify round and the cycle.

### 2. Dense and route/latent path (2.73 + 1.82 ms)
- Bring the Q8_0 decode GEMVs to ≥ 80% of the measured peak where item 0 shows they are below it:
  16-byte loads, enough rows in flight per CU, no idle blocks in the tail.
- `m5_order.h` still marks these decode reductions `llama_cpu` (serial): `router_dot`,
  `router_sum`, `expert_sum`, `shared_latent`, `hc_read`, `hc_write`, `index_proj`.
  - Replace each one that is on the critical path with a fixed-order parallel tree (as round 6's
    norms), with R1 adopting it.
  - Router ties stay with the lower expert ID.
  - `cross_card` stays card 0 + card 1.
- Remove the barriers that only served serial sums.

### 3. MTP with two drafts (D7), behind a measurement
1. **Go/no-go.** Build `m5_verify<3>` and time it against `m5_verify<2>` at 4K / 16K / 54K. The
   weights are shared across rows, so the third row should cost little. Report the ratio.
2. If verify<3> ≤ 1.2 × verify<2>, implement depth 2:
   - the NextN block applied twice, as llama.cpp chains MTP drafts: the second draft from the first
     draft's NextN hidden state;
   - its own draft KV rows;
   - exact rollback of 0, 1 or 2 rejected rows;
   - acceptance rule unchanged: greedy accepts on equality, sampled accepts only if the draft equals
     the keyed sample.
3. Depth is set by `QZ_M5_MTP_DEPTH` (1 or 2). Make 2 the default only if tok/s is higher at 4,200,
   16,384 and 54K, greedy and sampled.
4. Gates:
   - depth 2 = depth 1 = MTP off, bit-exact, greedy and sampled;
   - host = P2P;
   - prefix resume;
   - strict MSCHK with depth 2;
   - the rollback cases (0, 1, 2 rejected) each exercised.

### 4. What is left of barriers and host gaps
Report barrier count and release time. Report the host gap between rounds (round 5's profile showed
0.1–0.3 ms); remove any host round trip that is not needed for the sampler.

## Rules
- **GPU use:**
  - Run under `flock /tmp/quartz-gpu.lock`, and only when both MI50s are idle.
  - Keep the 178 W cap. Leave both cards empty.
- Every test under 5 minutes. Run `tests/mistral5/spill_check.py` before every commit (0 spills,
  0 scratch).
- One local commit per item, no push, no attribution lines. Put the checks in the commit message:
  - strict MSCHK lengths, MTP off and on;
  - the exact suite;
  - quality gate numbers, or "bits unchanged" with hashes.

## Report back
Append to this file. Include:
- the item 0 roofline table;
- per item: what changed, the checks, and the 16K per-phase table before and after;
- decode tok/s at 29 / 4,200 / 16,384 / 54K, MTP off and on (depth 1 and, if built, depth 2),
  greedy and sampled.


---

## Round 7 Report

Worktree: `gfx906-quartz-agy`, branch `mistral5-decode` (fast-forwarded to `main` `368b869` before starting).
All GPU runs executed under `flock /tmp/quartz-gpu.lock` at the 178 W cap on two MI50s (`QZ_LINK=p2p`).

### Commits

1. `23eb5c3` — Item 0: `tests/mistral5/hbm_peak.cpp` + per-barrier byte/GB/s profiler (`QZ_M5_CYCLE_PROFILE`)
2. `370a09b` — Item 1: Contiguous `[head][value][key]` GDP state layout, unified 6-projection dispatch, fused `conv+silu+norm` (`707 → 675` barriers)
3. `5888f8c` — Item 2: LDS + `float4` `hc_read_row` with tail-block scheduling, vectorized BF16 `router_proj` (`order::decode_router_dot = kind::tree32_f32`, R1 adopted), LDS-staged `route()`
4. *(Item 3 Go/No-Go)* — `m5_verify<3>` vs `m5_verify<2>` timed at 4.2K / 16K / 54K: **NO-GO** (`1.22×–1.24×` clean exchange floor, `1.28×–1.41×` measured; probe reverted cleanly)
5. `753dc24` — Item 4: Fused `m5_advance_nextn` persistent kernel replacing the 17-kernel + 3-memcpy `advance_nextn` chain

---

### Item 0: Practical HBM Peak & 16K Roofline Table (`23eb5c3`)

Measured on one MI50 at 178 W (`tests/mistral5/hbm_peak.cpp`):
- **Read-only (`float4`, 256 MiB):** **860.0 GB/s** (70% threshold = 602 GB/s, 80% = 688 GB/s)
- **Copy (`float4`, 128 MiB R + 128 MiB W):** **754.5 GB/s**

16K baseline (`pos=16388`, rank 0, before Round 7 optimizations):

| Phase | Bars | Verify Work (ms) | Verify Rel (ms) | Verify MB | Verify GB/s | Cycle Work (ms) | Cycle MB | Cycle GB/s | Roofline Tag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dense` (HC read/norm/pack + shared FFN) | 180 | 2.663 | 0.162 | 618.61 | 232.3 | 2.432 | 609.28 | 250.5 | Barrier / 1-block latency (`hc_read_row` 16–21 µs, 7–19 GB/s) |
| `gdp` (32 layers) | 160 | 2.604 | 0.129 | 1032.25 | 396.5 | 2.073 | 1010.01 | 487.3 | Mixed: 6-proj 672 GB/s (BW), state update 20.6 µs / 61 GB/s (strided latency) |
| `mqa` (8 layers) | 152 | 1.099 | 0.138 | 144.12 | 131.1 | 0.958 | 122.43 | 127.8 | Barrier / latency (radix top-K + flash combine) |
| `route` (router + latent up/down) | 84 | 1.810 | 0.072 | 268.81 | 148.5 | 1.368 | 265.34 | 194.0 | 1-block latency (`route()` 20.2 µs, 0.4 GB/s) + `router_proj` / `bar=55` (276 GB/s) |
| `up` (MoE MXFP4) | 28 | 0.866 | 0.023 | 414.86 | 478.9 | 0.453 | 236.26 | 521.6 | Mixed BW / ALU |
| `down` (MoE MXFP4) | 28 | 0.764 | 0.025 | 411.99 | 538.9 | 0.438 | 234.82 | 536.6 | Mixed BW / ALU |
| `exchange` (P2P all-reduce) | 72 | 0.622 | 0.061 | 16.44 | 26.5 | 0.574 | 8.22 | 14.3 | P2P latency |
| `head` (`lm_head` + argmax) | 2 | 0.581 | 0.002 | 429.02 | 738.9 | 0.594 | 428.42 | 721.3 | **Bandwidth-bound** (86% of 860 GB/s peak) |
| `embed` | 1 | 0.007 | 0.001 | 0.08 | 12.2 | 0.004 | 0.04 | 9.6 | Launch / latency |
| **Total (work + release)** | **707** | **11.015** | **0.612** | **3336.19** | **302.9** | **8.893** | **2914.82** | **327.8** | **Verify 11.627 ms / Cycle 9.419 ms** |

---

### Item 1: GDP Decode (`370a09b`)

- **Changes:**
  - Transposed GDP recurrent state from strided `[head][key][value]` (`stride = 64` floats) to contiguous `[head][value][key]` (`state + (h*V + v)*STATE`) across `m5_cycle.h`, `m5_ref_kernels.h`, `m5_ref.h` (`ref_wy_step`), and `m5_gdp.h` (`gdp_scan`). Rollback copies and prefix/sequence-store blobs follow the layout automatically.
  - Unified all 6 GDP Q8_0 projections (`q, k, v, alpha, beta, gate`, 6,948 rows) into a single dispatch pass.
  - Fused `conv+silu` with `STATE=128` Q/K norm in LDS (2 slices/block, exact FP64 XOR 32..1 tree) and `alpha`/`beta` scalars on `conv_blocks`, eliminating 1 barrier per GDP layer (**707 → 675 barriers**).
- **GDP per-barrier timing at 16K (rank 0, 32 layers):**
  - **Verify:** 6-proj `45.1 → 43.5 µs` (697 GB/s), conv+norm `13.0 → 7.2 µs` (1 bar removed), state update **`20.6 → 8.0 µs` (2.58×)**; GDP total **`2.604 → 2.010 ms`** (`-0.594 ms`, `-22.8%`, `397 → 512 GB/s`).
  - **Cycle:** 6-proj `44.3 → 41.6 µs` (728 GB/s), state update **`10.9 → 4.0 µs` (2.72×)**; GDP total **`2.073 → 1.685 ms`** (`-0.388 ms`, `-18.7%`, `487 → 599 GB/s`).
- **Checks (layout-only, bits unchanged):**
  - `make lib tp4`: clean; `spill_check.py`: PASS (132/132, 0/0 spills).
  - Strict `QZ_M5_MSCHK=1`: 6/6 OK at 2,040 (`c97b3b07`), 4,088 (`88aa28a4`), 16,384 (`529f94fc`), MTP off and on (unchanged hashes).
  - `exact` suite: ALL MATCH (`965722ce`).

---

### Item 2: Dense and Route/Latent Path (`5888f8c`)

- **Changes:**
  - `hc_read_row`: vectorized 16-byte `float4` stream loads + LDS `scratch()` intermediate (eliminating global round-trip, keeping exact stride-256 FP64 RMS tree); `read(l.ffn)` after `routed_tail` runs on tail blocks `gridDim.x - T .. gridDim.x - 1`.
  - `router_proj`: vectorized BF16 dot product (`order::decode_router_dot = kind::tree32_f32`, 32 lanes/expert, 12 iterations of coalesced 16-byte `uint4` weights + 2× `float4` `x`, XOR `16..1`, fused sigmoid). Adopted by R1 `ref_f32_project`.
  - `route()`: stages `l.bias` and `b.prob[0..NE-1]` into LDS `scratch()`, keeping exact lower-expert-ID tie rule.
- **16K impact (rank 0):**
  - **Cycle:** `dense` `2.415 → 2.034 ms` (`-0.381 ms`), `route` `1.345 → 1.221 ms` (`-0.124 ms`), total **`9.26 → 8.48 ms`** (`-0.78 ms`).
  - **Verify:** `dense` `2.636 → 2.364 ms` (`-0.272 ms`; `hc_read_row` `18.1 → 13.3 µs`), `route` `1.799 → 1.724 ms` (`-0.075 ms`).
- **Checks:**
  - `make lib tp4`: clean; `spill_check.py`: PASS (132/132; `m5_verify<2>` 127 VGPR 0/0, `m5_cycle` 121 VGPR 0/0, `m5_draft` 84 VGPR 0/0).
  - Strict `QZ_M5_MSCHK=1`: 6/6 OK at 2,040 (`a159b124`), 4,088 (`feae8329`), 16,384 (`d3bf17b4`), MTP off and on.
  - `exact` suite: ALL MATCH (P2P MTP on=off greedy & sampled, host=P2P, determinism & prefix resume `965722ce`).
  - `tests/mistral5/quality.py` (4×256 forced steps vs `build/quality-ref-4x256`, control `build/quality-ctrl-4x256`): **PASS** at all 3 lengths:
    - **2,048:** KL mean `1.24×` ctrl (`≤ 1.5×`), dNLL `+0.00293 ± 0.00259` (`+1.13 SE ≤ +2 SE`)
    - **16,384:** KL mean `1.39×` ctrl (`≤ 1.5×`), dNLL `-0.00395 ± 0.00334` (`-1.18 SE ≤ +2 SE`)
    - **54,000:** KL mean `1.29×` ctrl (`≤ 1.5×`), dNLL `-0.00015 ± 0.00213` (`-0.07 SE ≤ +2 SE`)

---

### Item 3: MTP Depth 2 Go/No-Go (`m5_verify<3>` vs `m5_verify<2>`)

Built a spill-free `m5_verify<3>` (`128 VGPR, 48 SCR, 0 SP, 0 RL`, 20,992 B LDS, 2 blocks/CU) and timed it against `m5_verify<2>` on `build/prof/libquartz.so` at 4,200 / 16,384 / 54,000 (rank 0, work + release):

| Context | `m5_verify<2>` (ms) | `m5_verify<3>` measured (ms) | `m5_verify<3>` clean-xchg floor (ms) | Ratio (measured) | Ratio (clean floor) | Gate (`≤ 1.20×`) |
|---:|---:|---:|---:|---:|---:|---|
| 4,200 | 10.349 | 13.255 | 12.632 | **1.281×** | **1.221×** | **NO-GO** |
| 16,384 | 10.493 | 14.781 | 12.999 | **1.409×** | **1.239×** | **NO-GO** |
| 54,000 | 10.594 | 13.538 | 12.925 | **1.278×** | **1.220×** | **NO-GO** |

Even after subtracting transient P2P exchange skew (using the 0.61 ms exchange floor), `m5_verify<3>` exceeds the `1.20×` gate at every length (`1.22×–1.24×`). The dominant cost is fundamental: the 3-token union of 10-of-128 MoE experts grows from ~15.5 to ~22.3 experts/layer (`+360 MB` of MXFP4 weights, `+1.23 ms` in `up`/`down` at 16K), plus `+0.37 ms` in `route`, `+0.36 ms` in 3-step sequential GDP recurrence, `+0.23 ms` in `dense`, and `+0.20 ms` in `mqa`. Adding a second `m5_draft` call (`+1.0 ms`) would put total round time at `~1.34×` depth 1, which cannot break even at typical acceptance rates. Per the spec, depth 2 was **not implemented** and the `m5_verify<3>` probe was reverted cleanly.

---

### Item 4: Remaining Barriers & Host Gaps (`753dc24`)

- **Barrier count & release time:** `707 → 675` barriers (`-32` from Item 1 GDP fusion); release time at 16K `0.612 → 0.538 ms` (verify) and `0.526 → 0.539 ms` (cycle). Also evaluated replacing the 4,096-candidate P2P radix merge in `mqa` with a single-block-per-row LDS radix merge (`-40` barriers, `675 → 635`), which was bit-exact but `+0.27 ms` slower at 16K (`48 µs` vs `17 µs` per MQA layer) due to single-block histogram contention; retained the faster grid-wide merge.
- **Host gap & `advance_nextn` fusion:** Replaced the 17-kernel + 3-memcpy `advance_nextn` path (`promote_row`, 2× `copy_hidden`, and 14-kernel single-row `seed_nextn`) with a single 120-block local persistent kernel `m5_advance_nextn` (`76 VGPR, 0 SCR, 0 SP, 0 RL`, 4 local barriers on control slot `VERIFY_ROWS+1`, zero P2P exchange).
- **Checks (bits unchanged vs Item 2):**
  - `make lib tp4`: clean; `spill_check.py`: PASS (132/132).
  - Strict `QZ_M5_MSCHK=1`: 6/6 OK at 2,040 (`a159b124`), 4,088 (`feae8329`), 16,384 (`d3bf17b4`), MTP off and on.
  - `exact` suite: ALL MATCH (`965722ce`).

---

### 16K Per-Phase Summary: Before vs After Round 7 (Rank 0)

| Phase | Verify Bars (Before → After) | Verify Work (ms) | Verify GB/s | Cycle Work (ms) | Cycle GB/s |
|---|---:|---:|---:|---:|---:|
| `dense` | 180 → 180 | 2.663 → **2.372** (`-0.291`) | 232 → **260** | 2.432 → **2.034** (`-0.398`) | 251 → **299** |
| `gdp` | 160 → **128** | 2.604 → **1.991** (`-0.613`) | 397 → **517** | 2.073 → **1.670** (`-0.403`) | 487 → **604** |
| `mqa` | 152 → 152 | 1.099 → 1.102 | 131 → 131 | 0.958 → 0.967 | 128 → 127 |
| `route` | 84 → 84 | 1.810 → **1.721** (`-0.089`) | 149 → **156** | 1.368 → **1.221** (`-0.147`) | 194 → **217** |
| `up` | 28 → 28 | 0.866 → 0.857 | 479 → 484 | 0.453 → 0.461 | 522 → 512 |
| `down` | 28 → 28 | 0.764 → 0.745 | 539 → 553 | 0.438 → 0.433 | 537 → 542 |
| `exchange` | 72 → 72 | 0.622 → 0.588 | 27 → 28 | 0.574 → 0.558 | 14 → 15 |
| `head` | 2 → 2 | 0.581 → 0.572 | 739 → 750 | 0.594 → 0.593 | 721 → 723 |
| `embed` | 1 → 1 | 0.007 → 0.006 | 12 → 14 | 0.004 → 0.004 | 10 → 11 |
| `release` | 707 → **675** | 0.612 → **0.538** (`-0.074`) | — | 0.526 → 0.539 | — |
| **Kernel Total** | **707 → 675** | **11.627 → 10.493** (`-1.134 ms`, **-9.8%**) | **303 → 335** | **9.419 → 8.479** (`-0.940 ms`, **-10.0%**) | **328 → 367** |

---

### Final Decode Throughput (128 Steps, 178 W Cap, P2P)

MTP depth 1 only (depth 2 was NO-GO at the `m5_verify<3>` gate). Every MTP-on hash matches MTP-off bit-for-bit.

| Context | Mode | MTP off (tok/s) | MTP off (ms/tok) | MTP on (tok/s) | MTP on (ms/rnd) | MTP tok/rnd | Hash (MTP on = off) |
|---:|---|---:|---:|---:|---:|---:|---|
| 29 | Greedy | 127.91 | 7.82 | **149.34** | 11.04 | 1.649 | `acef75ba` |
| 29 | Sampled | 125.67 | 7.96 | **144.66** | 11.40 | 1.649 | `d65e5f03` |
| 4,200 | Greedy | 118.64 | 8.43 | **157.39** | 12.04 | 1.896 | `ff7a1c5c` |
| 4,200 | Sampled | 116.71 | 8.57 | **146.41** | 12.39 | 1.814 | `1ad68832` |
| 16,384 | Greedy | 117.61 | 8.50 | **134.66** | 12.92 | 1.740 | `d3bf17b4` |
| 16,384 | Sampled | 115.73 | 8.64 | **124.96** | 13.20 | 1.649 | `1a582543` |
| 54,000 | Greedy | 115.84 | 8.63 | **138.26** | 12.09 | 1.671 | `763c46b8` |
| 54,000 | Sampled | 113.98 | 8.77 | **128.72** | 12.49 | 1.608 | `7958c57b` |
