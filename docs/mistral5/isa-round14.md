# ISA round 14: FP16 dot2 in sparse prefill attention

The QK product of `dsa_attn_sparse` (prefill rows with more than 2,048 visible positions) moves from
`v_fma_mix_f32` to `v_dot2_f32_f16`, two products per lane and instruction. TP2, P2P, 110 W.

- **New order** `online_dot2` (`order::mqa_sparse`): the query is rounded to FP16. Lane l of 8 runs one
  chain of 16 dot2 over the pairs of dimensions 64r+8l to 64r+8l+7, r ascending, then XOR 4, 2, 1. R1
  (`ref_online`) and the CPU replay (`cpu_tp2.h`) follow. The softmax, the values and the first 2,048
  rows (`dsa_attn_dense`) keep `online_f32`.
- **Three groups per CU.** FP16 queries halve their LDS (18,624 bytes per group, before 26,560) and the
  kernel fits 84 VGPRs, so three groups run where two did. At 85 VGPRs the third is lost: 3.6 us per
  row instead of 3.3. `spill_check.py` pins 84. The layout without a split cache stays at two.

| | Round 12 | Round 13 | Round 14 |
|---|---:|---:|---:|
| Kernel alone, per row | 5.71 us | 4.38 us | 3.26 us |
| Prompt of 102,400 | 1,941 tok/s | 1,982-1,991 | 2,027 |

Single runs. A 2,048-token prompt does not use the kernel and is unchanged.

## Checks

- `tests/mistral5/attn_sparse.cpp`: 512 rows on both ranks equal R1 bit for bit.
- MTP on = off = host link, and prefix resume = recompute, greedy and sampled (4,080 and 16,384).
  Strict `QZ_M5_MSCHK=1` at 16,384.
- `make lib`, `make tp4`, `spill_check.py` with no spills.

**Quality: the gate fails at 16K, as in round 12.** Against the frozen build, relative to the control
that also reorders prefill:

| Length | Mean KL | p99 KL | Top-1 miss | dNLL |
|---:|---:|---:|---:|---:|
| 2,048 | 1.00× | 0.99× | 0.96× | +0.0029 ± 0.0030 |
| 16,384 | **2.92×** | 1.15× | 0.75× | +0.0030 ± 0.0035 |
| 54,000 | 1.14× | 0.90× | 1.18× | -0.0023 ± 0.0030 |

The same token (text 3, step 230, KL 3.35) causes it. Without it the 16K mean is 1.51e-3 (round 12:
1.85e-3), below the limit of 2.46e-3. Against the saved decode-only control all three lengths fail (1.77× / 4.79× / 2.40×).

Not run: TP4 with the model, the CPU replay in `cpu_tp2.h` (edited, not compiled), prompts beyond
102,400, quality beyond 54K.
