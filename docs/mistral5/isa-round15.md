# ISA round 15: GDP state scan, same arithmetic

`gdp_scan` carries each GDP head's state through the prompt, one WY block of 8 tokens after another. It
takes about 50 ms of each 2,048-row chunk at every prompt length. The new layout is 20% faster alone and
gives 0.5% on a long prompt. Every output bit is the same. TP2, P2P, 110 W.

- **State and innovations stay in registers.** They went through LDS for each block. Now a wave owns two
  value columns, and lanes share values with `ds_swizzle_b32` (4 lanes to 32) and DPP (1 lane to 4). LDS
  holds only the two matrices, and a block needs two barriers instead of four.
- **DPP in inline assembly.** LLVM does not fold the DPP move into `v_fmac_f32`, which doubled the vector
  instructions. The two wait states between a VALU write and a DPP read are inside the assembly block.

71 VGPRs (76 before), 29,440 bytes of LDS (26,912), no spills.

| | Before | After |
|---|---:|---:|
| Kernel alone, 2,048 rows | 1,550 us | 1,243 us |
| Prompt of 102,400 | 2,030 tok/s | 2,041 tok/s |
| Prompt of 2,048 | 2,139-2,160 | 2,149-2,160 |

Single runs. The change at 2,048 is within noise.

## Tried and dropped

| Variant | us per launch |
|---|---:|
| Final layout (round's measurements) | 1,218-1,243 |
| Four columns per wave, half the threads | 1,354 |
| Next block staged in a second LDS buffer, one barrier per block | 1,266 |
| Reads 2, 3 or 4 groups ahead instead of 1 | 1,210-1,239 |

With phases switched off, of 1,197 us: dots about 400, state update 210, HBM loads 210, outputs 155, the
rest staging and barriers. No single phase dominates. 48 groups on 60 CUs leave 12 idle, but another
split does not shorten the longest chain, which is two columns per wave and two waves per SIMD.

## Checks

- `tests/mistral5/gdp_scan.cpp` (new, one card, no model): eight cases with partial blocks, skipped rows,
  checkpoints and staged state equal R1 (`ref_wy_step`) bit for bit.
- IDs equal `main` at 29 / 2,045 / 16,384 (greedy, sampled, MTP on), 2,048 and 102,400. Strict
  `QZ_M5_MSCHK=1` at 4,083. `make lib`, `make tp4`, `spill_check.py` (baseline updated).

Not run: TP4 with the model. The quality gate was not repeated, as the arithmetic is unchanged.
