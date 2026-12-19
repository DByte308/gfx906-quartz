# Step 06d: merge the prefill ISA work; default context

Phase C. Plan: [mistral5-plan.md](../mistral5-plan.md). Depends on step 06c.

## Brief

### Goal
Bring Antigravity's prefill kernel work into `mistral5`, verified, and set the default context.

### 1. Merge `mistral5-isa`
Branch `mistral5-isa` (worktree `/home/iacopo/projects/gfx906-quartz-agy`, read only for you)
has six committed optimizations on top of `67a7562`, each tested by Antigravity against the
04f R1 taps (358/358 byte-exact):
| Commit | What | Stage gain per 2,048-row chunk |
|---|---|---|
| `3851b25` | tiled FP32 router GEMM in LDS | dense −85 ms |
| `2fdaafb` | hand-scheduled 128×64 Q8 GEMM, fused GDP 6-way / MQA 4-way projections, `moe_join` in the down epilogue | dense −62 ms |
| `eaff3a4` | vectorized `pack_q8`, fused dense activation, LayerNorm + pack, tiled index weight | dense −11 ms |
| `c53d42a` | 4-bucket MXFP4 MoE MMQ, fused Up activation + pack | MoE −81 ms |
| `ffc4c6e` | shared-KV 8-head DSA attention, tiled indexer, wide radix select | MQA −55 ms (2K), −121 ms (4K) |
| `631ff5e` | GDP conv, WY prepare, pipelined scan, finish | GDP −103 ms |
Its last measurement: cold prefill **1,964 / 1,841 tok/s** at 2,048 / 4,096 (from 1,432 / 1,331).
Its worktree also has uncommitted work on `finish_sum` in `m5_prefill.h`: **do not take it**
(merge the branch's commits only: `git merge mistral5-isa`).

Steps:
- `git merge --no-edit mistral5-isa`. Resolve conflicts with 06a (workspace arena), 06b (paged
  K/V: the DSA kernels must read through the page table) and 06c (in-chunk GDP checkpoints:
  the new scan must write the stage copy). Keep both sides' behaviour.
- **Review** each kernel against the rule "no order or precision change": every `m5_order.h`
  entry unchanged, or changed consistently in R1 and both CPU tools with a note. Report anything
  that changes an order.
- Check the new workspace needs (the MoE buckets' buffers, LDS sizes) are charged in the arena
  and the preflight.

### 2. Default context
The maintainer decided: without `--max-ctx`, **640,000 positions with MTP off** and **499,712 with
MTP on** (capped to the preflight maximum if a card has less memory).

### Gates (each ≤ 5 min; one process)
1. **Bits:** 06c's gate 3 (qa0 and boundary, chunk limits 2,048 / 512 / 7, park/resume once) and
   the 04f taps, bitwise equal to R1. Plus `cpu_tp2` on qa0's prompt.
2. **Paged and checkpointed paths** with the new kernels: the 06b prefix restore across a page
   boundary and 06c's mid-group checkpoint restore, exact.
3. **Speed:** cold prefill 2,048 / 4,096 / 54,588 and short decode, against 06c (paired). Per-
   stage profile of one 2,048-row chunk.
4. **Capacity:** the preflight maxima unchanged (or report the change), and the default used
   when `--max-ctx` is absent.

### Rules
GPU: the MI50s are free (Antigravity is paused); leave them empty. Local commits only, no
attribution lines, every test under 5 minutes. Never modify the `gfx906-quartz-agy` worktree.

### Report back (append below)
The conflicts and how each was resolved, the order review, the gates with timings, the stage
profile before/after and the new prefill numbers.

## Report

_(Codex appends here.)_
