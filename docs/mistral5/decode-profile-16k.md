# Mistral5 decode profile with MTP at 16K

2026-12-21, `main` at `3cf755f` (ISA rounds 3b and 4), TP2, both MI50s at **178 W** (cap left at the
post-reboot default). Prompt of 16,384 tokens, then 192 decoded tokens. Greedy: no sampler. Sampled:
temperature 1, top-k 64, top-p 0.95, seed 42, the server's order.

Three runs, one process each:
1. The normal library, for the real speed.
2. The normal library under `rocprofv3 --kernel-trace`, for kernel time vs host gaps.
3. A scratch build with `-DQZ_M5_CYCLE_PROFILE`. Its reporter was patched to cover a position
   range, label draft/verify, and print every grid barrier: work time, block-arrival spread and
   release latency. The timer adds host-side readback between rounds only. Verify measures 16.09 ms
   with it and 15.85 ms without, so the phase numbers below are accurate.

## Speed

| Mode | Decode | Tokens per round | ms per round |
|---|---:|---:|---:|
| Greedy | 106.7 tok/s | 1.85 | 17.30 |
| Sampled | 97.6 tok/s | 1.71 | 17.57 |

## One round, wall clock (rocprofv3, per card)

| | Greedy | Sampled |
|---|---:|---:|
| Round period | 17.40 ms | 17.70 ms |
| `m5_verify<2>` | 15.85 ms (91%) | 15.79 ms (89%) |
| `m5_draft` | 1.21–1.27 ms | 1.20–1.26 ms |
| `qz_topk_rows` (sampling) | — | 0.25 ms |
| Small kernels (`ref_decode_norm`, `promote_row`, `ref_decode_q8`, `nextn_inputs`, copy) | 0.21 ms | 0.18 ms |
| Host gaps between kernels | 0.07–0.13 ms | 0.22–0.27 ms |

The host is not the problem. The verify kernel is.

## Inside the verify kernel (936 grid barriers per round)

| Phase | Barriers | Work ms | Release ms |
|---|---:|---:|---:|
| MQA (8 layers) | 160 | **5.30** | 0.14 |
| GDP (32 layers) | 160 | 2.97 | 0.13 |
| Dense reads, norms, packs | 280 | 2.20 | 0.24 |
| Route + latent path | 168 | 1.98 | 0.15 |
| Exchange (100 cross-card sums) | 100 | 1.10 | 0.09 |
| Low2 up | 28 | 0.89 | 0.02 |
| Low2 down | 28 | 0.80 | 0.02 |
| Head | 3 | 0.59 | — |
| Total release latency | | | **0.77** |

The one-token `m5_cycle` at the same length (one sample) is 12.3–12.5 ms: MQA 3.27, GDP 2.45,
dense 2.2, route 1.46. Verify is 1.29× the cycle.

### MQA, per layer (verify, both rows, cross-card split on)

| # | Step | Work µs | Spread µs |
|---|---|---:|---:|
| 0 | q/k/v/index-key projections | 19 | 6 |
| 1 | `layer_norm` of q (3,072) and of the index key: one thread per row, serial FP64 sums | **91** | 90 |
| 2–3 | KV store, pack, index-q projection, index weights | 22 | 17 |
| 4 | index scoring, 8K keys per card | 23 | 3 |
| 5–10 | radix select (4 passes + counts), swap of the local top-2,048 | 12 | — |
| 11 | signal and wait for the peer | 12 | 12 |
| 12 | merge of both cards' top-2,048: `dsa_cutoff` + emit on **one block per row** | **45** | 44 |
| 13 / 16 | attention K scores + `stripes()`, row 0 / row 1 | 53 / 54 | 22 / 16 |
| 14 / 17 | softmax, row 0 / row 1: 8 blocks (one per head) of 120 | **72 / 72** | 72 |
| 15 / 18 | V accumulation, row 0 / row 1: only 256 tasks of 32 lanes | **95 / 93** | 94 |
| 19–20 | KV restore, pack heads | 4 | — |
| | **Per layer** | **≈ 663** | |

"Spread" is the time between the first and the last block reaching the barrier. When spread is
about equal to work, one block or a few blocks did the work while the rest of the 120 waited.

The attention over the 2,048 selected keys is two thirds of MQA: 2 × 219 µs per layer, 3.5 ms per round.
It costs about the same at any length above 2,048. That is why decode MQA is nearly flat from 4K to 54K
(Antigravity's round 4 table): the cost is the sparse-attention machinery, not the indexer.

### Other single-block or waiting steps

| Step | Per layer | Count | Per round |
|---|---:|---:|---:|
| Exchange: waiting on the peer card | 11 µs | 100 | 1.10 ms |
| Route steps 0 and 2 (latent RMS and the like) | 20 + 21 µs | 28 | 1.15 ms |
| GDP step 3 | 21 µs | 32 | 0.67 ms |
| Dense step 0 of the GDP-layer run | 14 µs | 32 | 0.45 ms |

Including MQA's steps 1 and 12, about **4.5 ms of the 15.9 ms verify** is spent with one block
working, or with the card waiting on its peer, while the rest of the GPU idles.

### Draft kernel (1.2–1.5 ms)

Head 0.57–0.60 ms (the full-vocabulary draft head; D3 would cut it to about 0.1 ms), MQA 0.41–0.59 ms
(rank 1 slower than rank 0), norm + eh 0.1 ms.

## What to do, in order (all exact)

1. **Attention for both verify rows at once, with full parallelism: about −2 ms per round (≈ +12%).**
   `mqa()` runs `attention(l, t)` for t = 0, 1 one after the other, with 3 barriers each.
   - Score K for both rows in one pass: the two selections overlap almost entirely.
   - Run softmax for both rows at once on 16 blocks.
   - Run V for both rows together.
   - At TP2 `LOCAL_Q` is 8, not 16: with `hgrp = 4` the V loop has only 256 tasks for 120 blocks.
     Use `hgrp = 1` (1,024 tasks) or split by row too. V traffic is small (0.5 MB per row per layer).

   Each (row, head, column) chain stays as it is, so the arithmetic is unchanged. The same applies
   to the one-token cycle's single-row path (V parallelism) and to the draft.
2. **Exact parallel FP64 sums where provable: up to about −2 ms per round.** The serial FP64 sums
   (layer norms, RMS, latent norm) give the same result in any order whenever no rounding can occur.
   That holds if all values fit inside a 53-bit window: (max exponent − min significant bit) + log2(n) ≤ 53.
   - Check the exponent span in parallel (a max/min reduction).
   - If it holds, sum with a tree over all threads.
   - If not, fall back to the serial loop.

   Bit-identical by construction. Measure how often the fast path applies on real activations
   first: a CPU check over R1 taps is enough. Targets: MQA step 1 (0.73 ms), the route steps
   (1.15 ms), GDP step 3 (0.67 ms), dense step 0 (0.45 ms).
3. **Parallel merge of the two cards' top-2,048: about −0.3 ms.** Reuse the grid-wide radix in
   `select_range` on the 4,096 candidates instead of `dsa_cutoff` on one block per row.
4. **Fewer cross-card exchanges: up to about −1 ms.** Each of the 100 per round waits about 11 µs.
   Merge exchanges that carry independent data in the same layer.
5. **Draft head: −0.5 ms (D3).** The draft vocabulary only; the verify is unchanged.
6. **Sampling: −0.25 ms.** `qz_topk_rows` runs as its own kernel after the draft. Fold the top-64
   into the draft's head.

Items 1–4 also cut the one-token cycle (MTP off). Item 1 alone should bring verify MQA at 16K from
5.3 ms to about 3 ms.
