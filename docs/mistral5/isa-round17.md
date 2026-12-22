# ISA round 17: attention index stages in decode, same arithmetic

2026-12-22, branch `decode-attn`, from the openings in [decode-profile-r16.md](decode-profile-r16.md).
TP2, both MI50s at 110 W, MTP depth 1. Code: `m5_index.h`, `m5_cycle.h`.

## Result

| ms per round | main `18df645` | This branch | Decode speed |
|---|---:|---:|---:|
| 16K greedy | 10.62 / 10.62 | 10.53 / 10.54 | +0.8% |
| 16K sampled | 10.77 / 10.72 | 10.60 / 10.61 | +1.3% |
| 100K greedy | 11.16 | 10.82 | +3.1% |
| 100K sampled | 11.32 | 10.90 | +3.9% |

16K: two runs each, order main, new, new, main, 256 tokens. 100K: one run each, 160 tokens.
The profiling build saves 0.28 ms at 16K, normal runs only 0.08 to 0.17. The likely reason is the power cap
(removing waits does not raise the clock); this was not tested.

## Changes

| Stage, us per layer at 16K | Before | After |
|---|---:|---:|
| Index scores | 14.1 | 11.4 |
| Attention norm, next to the router | 24.8 | 15.0 |
| Merge of both cards' top-k (six stages, now one) | 13.5 + 6 barriers | 13.3 + 1 barrier |

- **Scan.** Four keys per group and page lookup, queries in registers. After XOR 8 both halves of a group agree,
  so XOR 4 writes the four head sums into one register with DPP bank masks. Instructions stopped being the limit
  at that point: one 4-byte store per key and row was. One 16-byte store per batch fixed it.
  Alone, 50,000 keys: 43.5 -> 25.5 us.
- **Norm.** Two workgroups held up the grid. Issuing the loads first did not help. Four workgroups per row now
  repeat the trees and write a quarter each: 5.9 -> 3.2 us alone. The router is now the limit of this stage.
- **Merge.** One workgroup per row keeps the 4,096 keys in registers. After the first digit it hands the few
  undecided keys out, one per lane. Prefix sums use DPP and SGPRs instead of `__shfl_up`, whose six LDS round
  trips cost more than the additions. The card-local top-k uses the same prefix sum.

## Cold code

The merge took 10.6 us alone and 19.9 in the megakernel. Clearing only the L1 instruction cache costs under 1 us, but a
first pass, with code and data out of L2, costs 7 to 8 more. The weights of each layer evict the code
from L2. `cycle_warm_code` lets blocks that are idle in the stage before read the next 12 KB of code as data:
19.9 -> 13.3 us with no other change.

This may apply to many of the other 600 stages, since all of them run once per layer. Not tested yet.

`tests/mistral5/spill_check.py` now links the kernels and checks that this range ends inside the code section
(at least 70 KB follow each place).

## Checks

- `tests/mistral5/decode_index.cpp`: scan bit-identical on four ranges for one and two rows; merge equal to a
  stable sort in 14 cases, with heavy ties, all equal and all zero.
- Logits, router and index choices byte-identical to main at 4,083, 9,001 and 16,384 tokens, 24 forced steps, MTP off.
- Token IDs equal to main with MTP on: greedy at 29, 2,100, 4,095, 9,001, greedy and sampled at 16,384 and 100,000.
- `m5_verify<2>` spills 3 registers instead of 1 (scratch 40 -> 48 bytes); baseline updated. It is at the limit of
  128 VGPRs.
- TP4 compiles, not run.

The profiling build now also prints, for each stage, the four latest blocks and the time without them.
