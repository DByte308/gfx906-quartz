# Step 02: weights on two cards, TP2 split, memory ledger

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 2.
Depends on step 01.

## Brief

### Goal
`qz_create` loads every weight of the NemoChonk GGUF onto the two MI50s with the TP2 split. It
prints the per-card memory ledger and stops with "engine not implemented (step 02)". Every
loaded byte can be traced back to the GGUF. No kernels run except the loader's copies.

### Work in
The `mistral5` worktree only. Local commits; never push.

**Shared change first**, in its own commit: MXFP4 in `quartz/loader.cpp` and `quartz/repack.h`.
- Two planes per tensor, as SYNC's Low2 layout: a payload plane of 16 bytes per 32-weight block
  and an E8M0 plane of 1 byte per block.
- Row-major, compact stride: G = K/32 blocks per row, no padding.
- The payload keeps the GGUF byte pairing (low nibble j, high nibble j+16), remapped through
  the **Low2** code table. Positive-zero padding, where a row needs it, is `0x33`.
- Slicing: rows (expert FF rows), or contraction columns in whole 32-element blocks.
- Every other arch is unchanged: the loader's Q8_0/F32 paths keep their bytes, and qwen4's
  `plan()` ledger is byte-identical before and after (plan only, no GPU).

**Then the arch** (`quartz/arch/mistral5/`):
- `m5_tp.h`: the slice spec for `QZ_NC` cards, written for 2 now. It must be correct at 4 later,
  but the TP4 gate is stage 9.
- `m5_preflight.h`: per-card need from `plan()` plus the context reservation. It refuses with
  the largest `--max-ctx` that fits. The per-position cost is a function in one place
  (FP16 K/V + index keys, MTP cache only when MTP is loaded).
- `m5_model.cpp`: loader callbacks (`slice`, `host`, `skip`), the load, the ledger.

### Reuse
- Low2 code table and pack/unpack: `mxfp4-mi50/nemo/encoding/code.h`
  (`recode::low2`, `pack<Low2>`, `unpack<Low2>`). Port the table; don't include lab files.
- The split: PR #48's TP2 slicing in `nc_engine.h` (`refs/pr/48`). The lab's
  `results/nemo/model/q8/native.patch` and `import-q8.patch` show where PR #48 broke on Q8_0
  column slicing. Main's loader already slices Q8_0 in 32-column blocks, so dense weights stay
  native.
- Pattern: `qwen4_tp.h` (spec function), `qwen4_preflight.h`, and qwen4's host-pinned
  `token_embd` in `qwen4_model.cpp`.
- Memory replay for comparison: `mxfp4-mi50/nemo/route/tp2_memory.py`.

### Decisions already taken
- **Dense weights:** native Q8_0 planes (main's loader). No FP16 copies, no BF16 staging.
- **Embeddings:** Q8_0 `token_embd` in pinned host memory, **one copy serving both cards**
  (the loader's `host` callback). Rows are dequantized to FP32 at lookup (step 3). Claude
  (autonomous): this saves about 0.84 GiB per card versus a VRAM copy, about 76K positions of
  context, and a lookup reads only a few KiB per token.
- **Split (TP2):**
  - MQA: Q heads 8 per card. The single KV head and its K/V projections are replicated.
    `attn_output` is split by contraction blocks of the local heads.
  - Indexer: replicated (KV split is a later decision).
  - GDP: the 24 heads/groups split 12 per card, with their conv channels, dt/a entries and the
    output contraction blocks.
  - MoE: every expert split across cards: up rows 4,096 → 2,048 per card, down contraction
    blocks to match (per card up 2,048 × 768, down 768 × 2,048, as SYNC measured). The shared
    expert and the dense FFNs (12,288) are split the same way.
  - Router, latent down/up (768), norms and hyper-connection tensors: replicated.
  - Output head: vocabulary rows split in halves.
  - Where PR #48's split differs from this, stop and report before choosing.
- **MTP block (`blk.40`):** loaded only when MTP is enabled (`QZ_M5_MTP=1`), off by default
  until stage 7. Claude (autonomous): this follows the lab, where it costs about 0.9 GiB per
  card.

### GPUs
Both MI50s (buses 43 and 63) are held by the user unit `nemochonk-hold` (the lab's idle
instance). Before a GPU test, run `systemctl --user stop nemochonk-hold`. After the step's
tests, restore it with `bash build/nemo/model/restore.sh`, run from
`/home/iacopo/projects/mxfp4-mi50`, and check that it reports loaded. Keep both cards at 110 W.
Never leave the cards unheld at the end of the step.

### Gate (each ≤ 5 min)
1. **Ledger by plan (no GPU, seconds).** For each card, `plan()` bytes per tensor class
   (dense Q8_0, MXFP4 payload, E8M0, norms/F32, host) equal an independent Python sum from the
   GGUF header and the split table, to the byte. Report both cards' totals next to the lab's
   24.58 GiB (native Q8_0, embeddings excluded).
2. **Shared change, other archs:** qwen4's `plan()` ledger is byte-identical before and after.
   Device ISA of all existing TUs is unchanged.
3. **Real load (two MI50s).** Wall time, the per-card ledger, free VRAM after load, host pinned
   bytes. It must finish in < 5 min.
4. **Round trip.** After the load, copy back and invert (planes → Low2 inverse → GGUF block
   bytes; Q8_0 planes → GGUF blocks) every tensor of blocks 0 (GDP, dense), 3 (MQA, MoE) and 38
   (dense). Also `output.weight` (both halves) and `token_embd` (host). For **every** MoE layer,
   check experts 0, 255 and 511 in full. Compare them against the sliced GGUF bytes: byte for
   byte, zero differences.
5. **Preflight:** a `--max-ctx` that is too large is refused with a suggestion that then loads.

### Out of scope
Any forward computation, the R1 reference path (step 03), MTP behaviour, TP4 runs and
performance.

### Report back (append below)
The commits (shared one first), the split table as implemented, the gate output with timings,
any difference from PR #48, and confirmation that `nemochonk-hold` was restored (its log line
and both cards' free MiB).

## Report

_(Codex appends here.)_

### 2026-12-19 — Stopped for a TP2 split decision

Merged local `main` into `mistral5` in `5014309`. The split comparison triggered
the stop condition in the brief before implementation. No split was selected.
There are no loader or architecture changes, and the five gates have not run.

Two tensor families differ. Both revisions of PR #48 agree with the lab's
`nemo/route/tp2_memory.py` split sets. Line numbers below refer to
`quartz/arch/nemochonk/nc_engine.h` in the PR.

| Tensor | Brief, per card | PR #48, per card | Source lines at `8fa8013` / `576d6fd` |
|---|---|---|---|
| `ffn_latent_up.weight` | Replicate 768 input columns | Split the contraction into 384 columns, equivalent to 12 native Q8_0 blocks per row | 518–523 / 476–481 |
| GDP `ssm_norm.weight` | Replicate all 1,536 F32 values | Split with the local groups, 12 × 64 = 768 values | 470–474 / 428–432 |

`ffn_latent_down.weight` stays replicated in both. The latent-up difference
is about which columns each card owns, independent of the known Q8_0
element-to-block index conversion. The norm difference is specific to GDP.

From `results/nemo/model/inventory.csv`, replicating both adds **35,192,832
bytes per card** with MTP off (28 × 1,253,376 bytes for latent up plus
32 × 3,072 bytes for GDP norms). With MTP on the difference is 36,446,208
bytes per card. These are raw weight deltas before allocation overhead.
The maintainer needs to choose replication or the PR split for each family.

No GPU test started. The original `nemochonk-hold` unit stayed active and
running with PID 741239. No stop or restore was needed. The restore script
creates a new unit under that same name. The live PID matched the loaded
record in `build/nemo/model/hold.log`.

```text
{"status": "loaded", "pid": 741239, "context": 33024, "seconds": 23.9}
43 free MiB 171   power cap 110 W
63 free MiB 171   power cap 110 W
```
