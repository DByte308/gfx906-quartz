# Mistral5 ISA round 10: routed MXFP4 experts in decode

2026-12-22, from `a2498f7`, TP2, both MI50s at **110 W**. Target: `cycle_expert` (MoE up and down),
18% of `m5_verify<2>` and the furthest below the bandwidth the head reaches. Bits unchanged.

## What limited it

At 110 W the core ran at about 1,070–1,170 MHz in the standalone test, and the loop was bound by
instructions more than by HBM. Loads alone took 23.0 µs (up) and 18.9 µs (down) for 15 experts,
against 32–35 and 28–31 µs for the kernel.

| Tried | Up x2 | Down x2 | |
|---|---:|---:|---|
| Next tile prefetched into a second register bank | −10 to −13% | +76% | 128 VGPRs, spills on the way down |
| Rolling ring of rows, consecutive rows per block | −5% | −11% | x1 9–23% slower, poor channel spread |
| Rolling ring of rows, rows interleaved over blocks | +16% | +23% | scalar bookkeeping per row |
| **One tile, fewer instructions** | **−23%** | **−18%** | kept |
| Fewer instructions + second bank | −29% | −11% | 120–128 VGPRs, not worth it |

## What changed

- The exponent byte goes straight into `ldexp`. The activation scale carries 2^-60 and the reduced
  sum is multiplied by 2^-68, which together give the original 2^(e-128). Experts in the model use
  e = 61..126 (scan of all 58 tensors), where no product or partial sum can overflow or become
  subnormal for any binary16 scale, so every rounding is the same.
- Four rows are reduced in one register. The first two XOR steps each halve the lanes a row
  occupies. Pairs and their order are those of the four separate trees.
- Idle lanes get zero activations instead of a select per row. One buffer descriptor spans all
  experts. Job codes sit in vector lanes and are read with `v_readlane`. Activations use global
  loads, and on the way up they are loaded once instead of once per tile.
- `m5_order.h` and R1 are unchanged.

## Result

| 16K | Round 9 | Round 10 |
|---|---:|---:|
| MoE up, ms per round | 0.899 | 0.675 |
| MoE down | 0.772 | 0.696 |
| Round (greedy / sampled) | 11.26 / 11.30 | 10.94 / 11.02 |
| Decode tok/s (greedy / sampled) | 163.9 / 145.3 | 168.7 / 148.9 |

VGPRs: verify 124, cycle 121, draft 84. No new spills.

## Checks

- `tests/mistral5/expert_gemv.cpp` (new, seconds, no model): old against new kernel, 112 cases each
  on the TP2 and TP4 slices, exponents 61..126, zero to maximum half scales, 0 to 10 shared experts.
  All byte-identical. With two XOR steps swapped it fails 112 of 112.
- 48 tokens, greedy and sampled, at 29 / 2,040 (+ resume) / 4,080 / 16,384 / 54,000: MTP on (twice)
  and off equal round 9. Host link equal at 2,040 / 4,080 / 16,384.
- Strict `QZ_M5_MSCHK`: 2,040 and 16,384 with MTP, 2,040 without.
- `make lib tp4` without warnings, spill check 136/136.
- Not run: a TP4 model, strict checks at 54,000, speed at 178 W. The prefill kernels are untouched,
  so the prefill tap gate was skipped.
