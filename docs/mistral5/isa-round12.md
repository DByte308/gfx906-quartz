# ISA round 12: prefill index scan and top-k at long context

TP2, P2P, both cards capped at 110 W, MTP on. A kernel trace of a 102,400-token prompt, split by
chunk, showed that only two prefill kernels grow with context: `dsa_index_fast` (every query row
against every visible index key) and `dsa_select_wide` (top 2,048 of those scores). Dense
projections, MoE, GDP and attention are flat.

## What changed

- **FP16 scan** (`dsa_index_fast`). The old inner loop widened the FP16 keys and ran `v_fmac_f32`, one
  product per lane and cycle. Both sides now stay FP16 pairs and `v_dot2_f32_f16` takes two. A step
  covers 32 dimensions instead of 16, so there are half as many barriers and LDS reads. Each thread
  loads 64 contiguous bytes of one query head and 32 of one key. LDS rows are 512 bytes, so
  `ds_write2st64` needs one base register: 126 VGPRs, no spills, still two groups per CU.
- **New order** `serial_dot2`: one chain of 64 dot2 over ascending pairs, each rounding its three-term
  sum once. R1 (`ref_prefill_index`) and the CPU replay (`cpu_tp2.h`) follow it. Decode's scan keeps its
  own order.
- **More rows per launch.** Scores had a 16 MiB tile, so a launch held 64 rows at 64K visible, 32 at 98K
  and 13 at 320K. The select has one block per row (60 CUs), and below 32 rows the scan throws away
  part of each 32-row block. Scores now run over `dsa_own_rows`, `kv_part` and free space in the
  arena, up to 91 MB. The arena did not grow. `kv_inbox` moved clear of the scores, since the peer may
  write it early. After the first tile of a chunk the limit is `kv_part`, which holds earlier rows.

## Result

| Per chunk (2,048 rows), card 0 | Before | After |
|---|---:|---:|
| Scan, 50K visible | 66.2 ms | 36.9 ms |
| Select, 50K | 18.2 | 10.0 |
| Scan, 98K | 131.9 | 76.3 |
| Select, 98K | 45.7 | 20.3 |
| Whole chunk, 98K | 1,191 | 1,112 |

| Prompt | Before | After |
|---:|---:|---:|
| 2,048 | 2,162 tok/s | 2,134 tok/s (scan not used, run-to-run noise) |
| 102,400 | 1,881 | 1,937 |
| 319,188 | 1,406 | 1,734 |

## Checks

- `tests/mistral5/index_scan.cpp` (new, one card, no model): 36 rows from 2K to 320K equal R1 bit for bit.
- Buffer change alone: same IDs as `main` at 2,048 and 102,400.
- MTP on = off = host link, and prefix resume = recompute, greedy and sampled, at 29 / 2,040 / 4,080 /
  16,384. Strict `QZ_M5_MSCHK` at 16,384; `QZ_M5_DSA_MODE=check` at 4,080.
- `workspace` 24,576 layouts, `spill_check.py` with no spills (baseline updated), `make lib`, `make tp4`.
- Recall at 319K tokens: 21 of 22 answers right, every answer equal to `main`'s.

**Quality: the gate fails at 16K.** Mean KL against the frozen build, relative to the control that also
reorders prefill (`nemochonk-kv-split.md`):

| Length | Mean KL | p99 KL | Top-1 miss | dNLL |
|---:|---:|---:|---:|---:|
| 2,048 | 1.00× | 0.99× | 0.96× | +0.0029 ± 0.0030 |
| 16,384 | **3.08×** | 1.19× | 0.82× | +0.0028 ± 0.0038 |
| 54,000 | 1.03× | 0.66× | 0.77× | +0.0005 ± 0.0027 |

One token of 1,024 causes it (text 3, step 230, KL 3.27), the one that also fails on `main` (2.81). There
the model guesses digits of a byte count: the frozen build gives a wrong number 50%, this build and
`main` spread out, and none has the right one first. Without it the 16K mean is 1.85e-3, below the limit of 2.46e-3.
Against the saved decode-only control all three lengths fail (1.77× / 5.05× / 2.19×), as `main` does.

Not run: TP4 with the model, strict R1 beyond 16K, quality beyond 54K.
