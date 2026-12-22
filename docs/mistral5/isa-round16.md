# ISA round 16: routed experts in prefill, same arithmetic

At 4,096 rows per chunk the routed experts take 488 ms of 1,808 ms (27%), 460 ms of it in the MXFP4
products. This round saves about 28 ms per chunk and gives 1.6 to 2.0% on prefill. Every output bit is
the same. TP2, P2P, 110 W.

## Where the time went

Real expert loads, 280 layer passes at 4,096 rows: 538 tiles of 64 rows per layer (98.5% full), 81 of 48,
103 of 32, 188 of 16. All tiles together are 92% full, so other tile sizes have little to win.

| Kernel | ms per chunk | Useful TMAC/s |
|---|---:|---:|
| up, 64 rows | 185.7 | 8.05 |
| down, 64 rows | 147.1 | 10.16 |
| up, 48 / 32 / 16 rows | 22.7 / 20.7 / 19.6 | 6.3 / 5.3 / 2.9 |
| down, 48 / 32 / 16 rows | 20.1 / 19.7 / 24.9 | 7.1 / 5.6 / 2.3 |

The dot loop runs at 10.7 TMAC/s in both directions, the same as the dense GEMM, and was left alone. The
up kernel lost the difference after the loop: 1.45 of 6.39 ms went to activation and Q8 packing.

## What changed

- **New epilogue for up.** Each wave compacts its own positive values (about 13% of the outputs are nonzero
  after packing), with one barrier and no atomics. Block maxima and byte packing stay in registers through DPP.
- **Shorter activation math, same bits.** One polynomial path, `v_madak_f32` for the Horner steps and a
  4-instruction division. `v_mad_f32` flushes denormals, so this was checked on every float input.
- **One launch for the 64, 48 and 32 row tiles**, largest first, from one job list.
- **16 rows by 128 columns** for the last tile of an expert also in the down direction (it was 16 by 64).
- The job splitter reads its counters eight at a time.

| Per chunk of 4,096 rows, ms | Before | After |
|---|---:|---:|
| up, 64 + 48 + 32 rows | 229.1 | 205.9 |
| down, 64 + 48 + 32 rows | 186.9 | 186.3 |
| up, 16 rows | 19.6 | 20.8 |
| down, 16 rows | 24.9 | 21.4 |
| Job splitter | 2.8 | 1.9 |
| Routed experts, total | 487.7 | 459.3 |

One trace each. Merging the launches did nothing for down in the engine, although it gained 2% in isolation.

| Cold prefill, tok/s | Before | After |
|---|---:|---:|
| 2,048 | 2,144-2,153 | 2,190-2,194 |
| 4,096 | 2,236-2,248 | 2,277 |
| 16,384 | 2,188-2,196 | 2,226-2,227 |

Order main, new, new, main; medians of four prompts per run, the same prompts for both builds.

## What is left in these kernels

The up epilogue still costs 0.77 ms per layer: stores 0.20, activation 0.26, the rest packing and the queue.

## Checks

- `tests/mistral5/moe_act.cpp` (new, one card, no model, 1 s): activation, `127/m` and the FP16 scale equal
  the plain forms on every float input in range, with a one-bit negative control.
- Isolated kernels on real loads: every byte of the down panel and the expert outputs equal the old kernels
  at five input scales, including saturation.
- `QZ_M5_MOE_MODE=check`, 599 rows: 28 layers per card bit-exact against R1.
- 24 forced steps of full logits, router and indexer IDs byte-equal to `main` after 4,083 / 9,001 / 16,384.
- IDs equal `main` at 29 / 300 / 4,096 / 9,001 / 16,384, greedy and sampled, MTP on. Resume = recompute at
  16,384. `spill_check.py` (baseline updated), `make lib`, `make tp4`.

Not run: TP4 with the model. The quality gate was not repeated, as the arithmetic is unchanged.
