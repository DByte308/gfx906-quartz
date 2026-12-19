# Step 04d: fast MQA and indexer prefill

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.3. Depends on step 04c.

## Brief

### Goal
The 8 MQA mixers process a chunk in parallel:
- the K/V and index keys stored as FP16;
- dense causal attention while the context is ≤ 2,048;
- above 2,048: indexer scores for the chunk's queries against every visible key, a
  deterministic top-2,048 per query, and attention over the selected positions only.

### Work in
The `mistral5` worktree: `m5_dsa.h` (new), `m5_prefill.h`, `m5_order.h`, R1, and the CPU tools.

### Reuse
- **Radix select:** P0's `mxfp4-mi50/nemo/p0/select.hip` and `radix.inc`. Four byte histograms
  on the signed-float key; strict winners first, then ties, both in ascending position; byte-exact
  against a CPU order statistic. It took the select from 115 to 34 µs at 4,096 keys. R1's 03c
  selection already uses this order.
- **Score tiles:** SYNC's "size the score stride and row count from the visible prefix through
  the last query in each tile". No `M_MAX × capacity` scratch: the lab's tiled scratch was
  16 MiB at 33K positions, against 258 MiB untiled.
- PR #48's MQA prefill and its sparse QSA kernels (`refs/pr/48`) as a design reference only.
- qwen4's `qwen4_qsa.h` for the structure of a sparse-attention prefill on this codebase.

### Decisions already taken
- K/V and index keys FP16 (as R1); scores, softmax and accumulation FP32.
- The selection order is fixed (ascending position for winners and ties) and is the only path.
  No atomics decide order.
- **Online (flash-style) softmax is allowed:** it is the same mathematics in FP32 with a
  different rounding, like the chunked scan. R1 adopts it through `m5_order.h`, the CPU tools
  emulate it, and an equivalence check against R1's two-pass softmax is part of the gate.
- Score scratch is sized by the visible prefix and a query tile. Record the bytes per tile in
  the ledger.

### Gate (each ≤ 5 min)
1. **Fast = R1:** qa0 (dense) and the boundary prompt's chunks around 2,048 (dense and sparse
   rows): every MQA block's output, the stored K/V and index keys, the indexer scores and the
   selected indices (same order) are bit-identical.
2. **R1 = CPU:** block replay on qa0 and on the boundary rows 2,046–2,054 (MQA blocks), bit
   for bit, with the new orders.
3. **Online equals two-pass**, per block with identical inputs (not across whole forward passes,
   which drift chaotically: see the 04c log entry): R1 online against R1 two-pass on the boundary
   rows, attention output cosine ≥ 0.999999 per block, same selected indices.
4. **Speed:** MQA + indexer time per 2,048-row chunk at 4,096 and at 32,768 visible positions,
   and whole-chunk prefill tokens/s. Peak score scratch per card.

### Out of scope
MoE (04e), exchange (04f), decode, KV paging, FP8/Q8 caches.

### Rules
GPU protocol as before: stop `nemochonk-hold`, wait for VRAM to clear, always restore with
`bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50` and confirm loaded.
110 W. Exchange rule. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the kernel design and tile sizes with numbers, the gate outputs with timings, and
the restore confirmation.

## Report

_(Codex appends here.)_
