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
