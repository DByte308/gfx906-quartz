# ISA round 13: sparse prefill attention, same arithmetic

`dsa_attn_sparse` runs for every prefill row beyond 2,048 visible positions and took about 105 ms of
each 2,048-row chunk, independent of context. This step changes only its layout: every output bit is
the same. TP2, P2P, both cards capped at 110 W.

- **One block per row.** With a split cache a row had two blocks of 8 heads, and both loaded the same
  keys and values. One block now holds 16 heads x 16 keys (before 8 x 32), so each is loaded once.
- **Parallel softmax.** 32 of 256 threads walked the 8 steps of a tile in series. The running maximum
  is now a prefix maximum over the tile, with one thread per head and key, so the exponentials are
  independent. The sum keeps its order and is accumulated in the PV loop.
- **Weights stay in registers.** A PV wave handles the heads whose weights it computed and reads them
  with `v_readlane_b32`. Before, 64 lanes read one LDS word at a time.

114 VGPRs (109 before), 26,560 bytes of LDS, no spills, still two groups per CU.

| | Before | After |
|---|---:|---:|
| Kernel alone, per row | 5.71 us | 4.38 us |
| Prompt of 102,400 | 1,941 tok/s | 1,982 tok/s |
| Prompt of 2,048 (kernel not used) | 2,141-2,155 | 2,134-2,142 |

Single runs. Checks: `tests/mistral5/attn_sparse.cpp` (new, one card, no model), 512 rows on both
ranks, including empty and partial selections, equals R1 bit for bit. With the model, IDs equal
round 12 at 2,040 / 4,080 / 16,384 (greedy, sampled, MTP on) and at 102,400. `make lib`, `make tp4`,
`spill_check.py` (baseline updated).

Not run: the layout without a split cache (TP4, 8 heads x 32 keys) only compiles. The quality gate was
not repeated, as the arithmetic is unchanged.

Next: `v_dot2_f32_f16` for the QK product. It changes the arithmetic, so R1 has to follow and the
quality gate has to run again.
