# Step 04d: fast MQA and indexer prefill

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.3. Depends on step 04c.

## Brief

### Goal
The 8 MQA mixers process a chunk in parallel:
- the K/V and index keys stored as FP16;
- dense causal attention while the context is ≤ 2,048;
- above 2,048: indexer scores for the chunk's queries against every visible key, a
  deterministic top-2,048 per query, and attention over the selected positions only.

### Work in
The `mistral5` worktree: `m5_dsa.h` (new), `m5_prefill.h`, `m5_order.h`, R1, and the CPU tools.

### Reuse
- **Radix select:** P0's `mxfp4-mi50/nemo/p0/select.hip` and `radix.inc`. Four byte histograms
  on the signed-float key; strict winners first, then ties, both in ascending position; byte-exact
  against a CPU order statistic. It took the select from 115 to 34 µs at 4,096 keys. R1's 03c
  selection already uses this order.
- **Score tiles:** SYNC's "size the score stride and row count from the visible prefix through
  the last query in each tile". No `M_MAX × capacity` scratch: the lab's tiled scratch was
  16 MiB at 33K positions, against 258 MiB untiled.
- PR #48's MQA prefill and its sparse QSA kernels (`refs/pr/48`) as a design reference only.
- qwen4's `qwen4_qsa.h` for the structure of a sparse-attention prefill on this codebase.

### Decisions already taken
- K/V and index keys FP16 (as R1); scores, softmax and accumulation FP32.
- The selection order is fixed (ascending position for winners and ties) and is the only path.
  No atomics decide order.
- **Online (flash-style) softmax is allowed:** it is the same mathematics in FP32 with a
  different rounding, like the chunked scan. R1 adopts it through `m5_order.h`, the CPU tools
  emulate it, and an equivalence check against R1's two-pass softmax is part of the gate.
- Score scratch is sized by the visible prefix and a query tile. Record the bytes per tile in
  the ledger.

### Gate (each ≤ 5 min)
1. **Fast = R1:** qa0 (dense) and the boundary prompt's chunks around 2,048 (dense and sparse
   rows): every MQA block's output, the stored K/V and index keys, the indexer scores and the
   selected indices (same order) are bit-identical.
2. **R1 = CPU:** block replay on qa0 and on the boundary rows 2,046–2,054 (MQA blocks), bit
   for bit, with the new orders.
3. **Online equals two-pass**, per block with identical inputs (not across whole forward passes,
   which drift chaotically: see the 04c log entry): R1 online against R1 two-pass on the boundary
   rows, attention output cosine ≥ 0.999999 per block, same selected indices.
4. **Speed:** MQA + indexer time per 2,048-row chunk at 4,096 and at 32,768 visible positions,
   and whole-chunk prefill tokens/s. Peak score scratch per card.

### Out of scope
MoE (04e), exchange (04f), decode, KV paging, FP8/Q8 caches.

### Rules
GPU protocol as before: stop `nemochonk-hold`, wait for VRAM to clear, always restore with
`bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50` and confirm loaded.
110 W. Exchange rule. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the kernel design and tile sizes with numbers, the gate outputs with timings, and
the restore confirmation.

## Report

_(Codex appends here.)_

### Implementation

Merged local main in `7afc9f8`. `ab7c5be` adds the storage ledger,
arithmetic policy, R1 and CPU replay. `46fc48b` adds the fast kernels,
chunk dispatch and diagnostics. All commits are local to `mistral5`.

Each card writes its replicated K, V and normalized index key as FP16
before attention. Batched LayerNorm retains R1's reduction. Lengths
through 2,048 use the dense causal prefix. A chunk crossing the boundary
runs its dense rows first, then tiles the sparse queries. All new buffers
are local to the card. Both queues still finish producing the output
partials before peer reads, and finish all peer reads before reuse.

* **Scores.** A 256-thread group covers 16 queries × 64 keys. LDS holds
  transposed panels of depth 16. Each thread accumulates four index
  heads for four keys. Each dot is one increasing-dimension FP32 FMA
  chain. Accumulate the four weighted ReLUs in head order, with separate
  multiply and add. Only visible entries are written or considered.
* **Selection.** P0's signed-float key and four descending byte passes
  use four wave histograms per query. Atomics only count. The last rank
  gives the number of ties to take. Two ballot scans emit strict winners
  then ties, each in ascending position. Sparse attention reads just
  these 2,048 positions in that order.
* **Attention.** One wave per local head and query. Four groups of
  16 lanes read FP16 key pairs and update FP32 dot products. The 32
  stride-32 chains reduce at XOR distances 1, 16, 8, 4, 2 before scaling
  by 1/16. Online steps cover four keys. Use ggml vector exp, sum
  probabilities as (0+2)+(1+3), FMA the rescaled denominator into that
  sum, rescale the numerator, FMA values in list order, then normalize
  once in FP32. R1 uses four separate 32-lane dots and a scalar online
  recurrence. The CPU tools use the pinned ggml vector exp and emulate
  both orders from `m5_order.h`. Decode keeps the previous arithmetic.

The MI50 tile probes used 128 queries, one warmup and five timed
iterations. At 4,096 / 32,768 keys the 16×64×16 score kernel took
107.6 / 883.6 µs, versus 196.5 / 1,540.1 µs at depth 32.
Radix took 44.6 / 438.1 µs. The 16-lane attention groups took
2,196 / 2,483 µs versus 3,230 / 3,590 for eight lanes and 2,471 /
2,677 for 32. A second probe also favored four keys per online step
over eight or sixteen. Probe wall times were 1.025 and 1.020 s.

### Exactness and per-block equivalence

`QZ_M5_DSA_MODE=check` compares the two cards separately against R1.
It checks all stored half bits, every visible index score, every ordered
ID and every local head component before projection. The independent
R1 selection also supplies the mask to the original two-pass kernels,
including their original QK and value dot trees on the time axis.
`QZ_M5_DSA_TAP=1` with `QZ_M5_TAP` captures the last chunk's MQA blocks,
including the two head panels on identical queries and caches.

| Input | Chunk lengths | FP32 head values/card | FP16 cache values/card | Scores/card | IDs/card | Wall with load |
|---|---|---:|---:|---:|---:|---:|
| qa0 | 29 | 475,136 | 148,480 | 0 | 0 | 22.764 s |
| boundary + first eight forced IDs | 2,045 + 9 | 33,652,736 | 10,516,480 | 98,472 | 98,304 | 143.955 s |

All eight MQA blocks passed on both cards. The last chunk used
`QZ_M5_TEST_CHUNK=2045` to exercise three dense and six sparse rows
together. **The boundary generation call failed after the MQA checks.**
The existing MoE guard reported a router score tie in layer 18 at the
final head. The test driver asserted on that return. Its exit trap
restored the service and confirmed loaded PID 1312401. Layer 18 is
outside the eight MQA blocks. I left routing and the guard unchanged.

I then ran just the eight MQA blocks from their saved inputs, reseeding
the 2,045-position cache prefix for the mixed chunk. Independent
`r1`, `check` and `fast` runs matched **both** the post-mixer residual
and the complete block output on both cards for 29/29 qa0 and 9/9
boundary rows per block. Both sets of complete block outputs also matched the
captured full-pass outputs. The checks covered the three FP16 stores, heads, scores
and ordered IDs again. No router tie occurred in any of these blocks.
This took 2.038 s, 22.861 s with load.

The P0 CPU build ran `r1_replay MODEL build/step04d/gates --mqa`.
It regenerated the current cache row from the GGUF and used only the
saved prefix and block input. It verified the index scores, CPU
`nth_element` selection in emission order, joined heads, router taps
and full block outputs byte for byte. All 304 block rows passed in
10.058 s (10.098 s wall). The minimum cosine below is over individual
4,096-component attention outputs at lengths 2,046 through 2,054,
before output projection. All 48 sparse lists matched exactly.

| Block | Minimum cosine | Block | Minimum cosine |
|---:|---:|---:|---:|
| 3 | 0.9999999999996 | 22 | 0.9999999999996 |
| 7 | 0.9999999999997 | 27 | 0.9999999999998 |
| 12 | 0.9999999999998 | 32 | 0.9999999999998 |
| 17 | 0.9999999999999 | 36 | 0.9999999999996 |

Standalone R1 with both prompt modes set to `r1` took 24.885 s with
load and taps for qa0 and 20 forced inputs. The first logit row
matched the checked C API run. From IDs, `cpu_tp2 qa0 --chunk` matched
R1 at the prefill/decode transition and throughout all 21 decisions,
5,505,024/5,505,024 logit values bit-exact in 16.373 s.

A synthetic selector test matched the CPU order statistic for mixed
signs, repeated values and signed zeros at 2,049, 2,054, 4,096, 32,768,
32,771, 131,072 and 536,576 keys. A separate 129-query test ending at
33,024 positions exercised score tile reuse (127 + 2 queries). All
scores, ordered IDs and sparse heads matched R1 in 2.754 s wall.

### Speed and scratch

Each measurement ran one full 2,048-row TP2 prefill chunk, with all
40 blocks and the vocabulary head. The standalone HIP probe used
`-O3`, `QZ_M5_DSA_PROFILE=1`, the boundary input plus two forced IDs,
and a 65,536-position allocation. It seeded each layer's FP16 cache
with the captured 2,048-row prefix, repeated 15 times for the longer
case. GDP started at reset. These are timings at a given visible
length, with model load and seeding excluded from throughput. They do
not measure a cold prefill of 32,768 tokens. The core column includes
index key normalization, cache writes, scoring, selection and attention.
Full mixers include the HC reads, projections, TP2 reductions and writes.
Both columns are synchronized wall time for all eight blocks together.

| Visible | Core | Full mixers | Chunk | Tokens/s | Wall with load | Peak live scores/card |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 303.226 ms | 8,927.373 ms | 119.848 s | 17.088 | 140.643 s | 2,097,152 B |
| 32,768 | 487.424 ms | 9,116.841 ms | 120.026 s | 17.063 | 144.857 s | 16,777,216 B |

The first row includes the final decision. At 32,768 the first timing
attempt hit the existing router tie guard in layer 4 at the final head
(141.546 s wall, service restored and loaded PID 1319316). I measured
the same inputs as a non-final chunk with synchronization after the
vocabulary projection. This omits the last logit copy and argmax.
Both cards still flagged layer 4. The second row measures prefill
only and makes no claim about a successful generation at that length.

The typed preflight and allocation ledger charges `dsa-score-tile`
for up to 128 FP32 rows, capped at 4,194,304 floats (16 MiB) for the
model's context range. It charges `dsa-id-tile` separately for 1 MiB.
Neither tile is allocated at capacities through 2,048. Each tile uses
a stride equal to the prefix through its last query. The row count
shrinks for longer prefixes to stay within budget. The old single-row
decode and reference buffers remain separate. No dense attention
matrix or chunk-by-capacity score array is allocated.

### GPU protocol

All five sessions stopped the user unit, waited for both MI50s to clear
before testing and before restoring, then ran
`bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50`
on exit, including both failures. Each restore reported loaded.
Each test had its own timeout under five minutes, including model load.
Final verification showed `nemochonk-hold` active, PID 1324263 matching
the loaded record (context 33,024, 24.51 s), and both caps at
110,000,000 µW. No subsequent step was started.
