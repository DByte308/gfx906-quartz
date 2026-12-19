# Step 06b: page pool, prefix cache, sequence store

Phase C, stage 6. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 6. Depends on step 06a.

## Brief

### Goal
Mistral5 gets the same session memory as the other models: K/V and index keys in core's
page pool, the prefix cache for the fixed-size state, and the sequence store that parks and
resumes conversations. All through the shared core code, wired the way qwen4 does it.

### Reuse (core, do not fork)
- `quartz/core/seq_store.h`: 64-position pages behind a page table, refcounts, `ensure`,
  paging out to host.
- `quartz/core/prefix_cache.h`: snapshots of the fixed-size state at prompt positions, in
  pinned host memory, named as blobs per card.
- `quartz/core/seq_swap.h`, `seq_rows.h`: the swap policy and the request glue (write window,
  resident swap-out, swap-in, yield).
- **The wiring to copy:** `quartz/arch/qwen4/qwen4_model.cpp` and `qwen4_prelude.h` (the hooks,
  the blobs, the commit tail). qwen35 and inkling2 are second examples.

### Mistral5 specifics
- **Paged:** the 8 MQA layers' FP16 K, V and index keys (and the ninth layer's when MTP is
  loaded). The dense window (≤ 2,048) and the sparse path (indexer + radix select) both read
  through the page table: prefill tiles, decode megakernel, and R1.
- **Blobs (fixed-size state):** GDP recurrent state and conv history for the 32 GDP layers,
  the 3 hyper-connection streams if they carry across positions, and the MTP hidden when MTP
  lands (leave a named slot). Snapshot points as qwen4's (chunk ends and the decode end).
- **Pages per card:** each card holds its own copy of the replicated KV head (the split
  doesn't change). Both cards' page tables must stay identical: check it.
- 06a's capacity must hold: the pool sized from the preflight, with no new per-position cost.

### Gates (each ≤ 5 min; one process)
1. **Bits unchanged** with the page pool: 05c checks 1 and 2 (qa0, boundary across 2,048 →
   2,060, chunk limits 2,048 / 512 / 7), bitwise as before, R1 reading through the same pages.
2. **Prefix restore:** the boundary prompt, then the same prompt again: the second request
   restores from the cache, reports the cached-row count, and gives identical logits and IDs.
   Also a prompt that shares only a prefix (diverging inside a page and on a page boundary).
3. **Park and resume:** conversation A, then B takes the engine (A parks), then A continues:
   A's continuation bit-identical to an unparked run. Once with A's pages kept in VRAM and once
   forced to page out to host (a small pool).
4. **Speed unchanged:** cold prefill 2,048 / 4,096 and short decode, paired against the 06a
   binary in the same process (paired, as 06a did), within 1%.
5. **Capacity unchanged:** 06a's maxima, MTP off and on.

### Out of scope
Batching (stage 10). The server (stage 8). MTP forward (stage 7).

### Rules
GPU sharing: check both MI50s are idle first (`rocm-smi --showuse --showpids`); Antigravity may
run single-card benchmarks. Wait, never kill. Leave the cards empty. Exchange rule, writes only.
Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The hooks and blobs (names and sizes per card), where the page table is read in each path, the
gate outputs with timings, and anything in core that needed a change (kept minimal, its own
commit, other archs unaffected: build them).

## Report

_(Codex appends here.)_
