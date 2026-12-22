# ISA round 11: verify Q8 walker and GDP state update

Decode only, 16K context, MTP on, TP2, both cards capped at 110 W. Work done on the three
largest decode kernels: `m5_verify<2>` (90% of a round), `m5_draft` (8%), `m5_advance_nextn` (0.6%).

## What changed

- **Two verify rows per lane pair** (`cycle_pair` in `m5_decode_gemv.h`). Both
  lanes of a pair already end up with the block's full integer dot. Even lanes now carry row zero
  and odd lanes row one through one scale chain and one XOR 32..2 tree, instead of two. Inputs stay
  in registers. Used for the GDP and MQA projections, shared expert, outputs and the verify head.
- **GDP state update loads first.** Two rows times four updates form one dependent chain. The
  vector loads sat inside it, behind stores the compiler could not move them across, so each step
  waited for memory. All inputs are now issued before the first update.
- The arithmetic, `m5_order.h` and R1 are unchanged.

## Result

| 16K | Round 10 | Round 11 |
|---|---:|---:|
| GDP projections, ms per round | 1.364 | 1.264 |
| GDP state update | 0.283 | 0.197 |
| `m5_verify<2>`, traced | 9.840 | 9.386 |
| `m5_draft`, traced | 0.853 | 0.835 (code unchanged) |
| `m5_advance_nextn`, traced per call | 0.098 | 0.097 (code unchanged) |
| Round (greedy / sampled) | 10.94 / 11.00 | 10.39 / 10.46 |
| Decode tok/s (greedy / sampled) | 168.8 / 149.2 | 177.7 / 156.9 |

## Tried and dropped

| Idea | Outcome |
|---|---|
| Two weight rows per walk, or a prefetched next row | Slower or equal at K=3072, both row counts |
| Index top-k with three 11-bit digits instead of four bytes | No change in the round |
| Held-input walker for the 6,144-wide NextN projection | 17-19% faster alone, no change in the engine |
| GDP convolution inputs loaded first | No change in the stage |

## Limits found

- The draft head runs at up to 845 GB/s and is about 60% of `m5_draft`. It is memory bound.
- **Draft stage times from the profiling build are too high.** That build idles for milliseconds
  between rounds. A standalone test shows a transient drop to about a third of the bandwidth after
  a 2 ms idle, and none after gaps up to 400 us. The cause is probably a memory clock change, which
  was not observed directly. The normal build idles about 65 us, and its traced draft time agrees
  with the first, undisturbed draft of the profile.

## Checks

- `tests/mistral5/q8_gemv.cpp` (new, seconds, no model): shared against held-input walker, 52 cases
  byte-identical. A one-ulp change fails 52 of 52. The same cases passed on the TP4 slices.
- 48 tokens, greedy and sampled, at 29 / 2,040 / 4,080 / 16,384: MTP on, MTP off and host link all
  equal round 10. Strict `QZ_M5_MSCHK` at 2,040 and 16,384 with MTP.
- `make lib tp4` without warnings, spill check 136/136.
- Not run: a TP4 model, 54,000 tokens, strict checks without MTP, speed at 178 W.
