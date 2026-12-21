# NemoChonk: splitting the KV cache across tensor-parallel cards

Status: **not implemented.** Steps 1 and 2 below are done in quartz's own engine
(`quartz/arch/mistral5/`); the split itself (steps 3 and 4) is still open and listed in stage 10
of [mistral5-plan.md](mistral5-plan.md). These notes began as a review of PR #48 (`refs/pr/48`,
`576d6fd`), revised after a read-only review by the Codex session from the mxfp4-mi50 work. The
PR #48 line references are kept as history: quartz did not adopt the PR's engine.

## The model's attention, in brief

- The `nemochonk` GGUF has 40 trunk blocks: **32 GDP** (linear recurrent) and **8 MQA** at
  blocks 3, 7, 12, 17, 22, 27, 32, 36, plus the MTP block at `blk.40`. Only the 8 MQA blocks and
  the MTP block have a cache that grows with context. (An older `mistral5` fixture with 44 blocks
  and attention at 5, 9, 14, … is obsolete.)
- Attention: 16 Q heads, **1 KV head** (MQA), head dimension 256 for K and V.
- Indexer (sparse attention selection): 4 heads, dimension 128, with its own key cache, 1 key per
  token per layer. It picks the **top 2,048** positions per query; attention reads only those.
  While the context is at most 2,048, attention is dense and the indexer is skipped.
- Cache per position per card, FP16: 8 × (256 K + 256 V) × 2 B = 8 KiB of K/V and
  8 × 128 × 2 B = 2 KiB of index keys, 10 KiB in all; **11.25 KiB with the MTP layer**.

## Where quartz stands

- **Every card holds the whole cache.** K, V and index keys for all positions live in core's page
  pool (64-row pages, identical page tables on both cards). Only the Q heads are split.
- **Capacity:** 536,576 positions with MTP (default 499,712), 695,296 without (default 640,000).
  With MTP the cache is 11.25 KiB per position per card, about 5.4 GiB at 499,712 positions.
- **Score scratch is tiled** (step 1): 16 MiB per card (step 04d).
- **Top-k is deterministic** (step 2): full-key radix select, ties go to the lower position
  (step 04d). Decode merges the two cards' candidates with a grid-wide radix merge (ISA round 5).
- **Index scoring is already split between the cards, but the keys are not.** In decode from
  4,096 positions, and in prefill above 8,192, each card scores half of the positions and the
  top-2,048 candidates are merged exactly (ISA round 4). Both cards still store every index key.
- **Exactness rule now:** since 2026-12-21 decode follows Qwen4's contract (see the plan). A
  cross-card softmax merge is allowed if its order is fixed and does not depend on the row count,
  the grid size or arrival order. Its quality is judged against the frozen reference build, not
  bit for bit.

## Plan

### Step 1: tile the score scratch. **Done** (step 04d)
PR #48 sized `dsa_scores` for all 2,048 prefill queries × full context (2 GiB per card at 256 Ki).
Scoring in query tiles brings it to tens of MiB with no change to the arithmetic; quartz uses
16 MiB per card.

### Step 2: deterministic top-k. **Done** (step 04d)
Every card must reach the same selection before any split. PR #48's selectors resolved only the
upper 24 bits of the key and filled ties with atomics, so tie order varied between runs. Quartz
selects on the full key, and the lower position wins ties.

### Step 3: split K/V by page; keep index keys on every card. Open
Recommended intermediate design:
- **K/V split by page**, round-robin (page p → card p % TP). Pages keep memory access
  contiguous; round-robin keeps the cards balanced as the context grows. Quartz's pages are 64
  rows already.
- **Index keys stay on every card** for now. Every card computes the same global top-2,048 as
  today, filters the selected positions down to the pages it owns, and attends over those.
- **Partial-softmax merge across cards** (flash-decoding): `m = max_c m_c`,
  `o = Σ exp(m_c − m)·o_c / Σ exp(m_c − m)·l_c`. Round 6's split-K attention already produces
  `(max, sum, numerator[256])` partials per split; the merge extends its fixed-order combine across
  the two cards.
- **Writes:** the K/V projections are small. Every card computes K/V for the new rows and only
  the owner stores them. MTP rollback stays a position reset, because the owner is a function of
  the position.
- **Q heads:** each card needs all 16 for its pages. Replicate `wq` or all-gather q
  (16 × 256 floats per token).
- **Traffic:** decode partials are tiny. Prefill is about 34 MB per layer per 2,048-row chunk;
  measure over P2P.
- **Balance:** the selected positions are not spread evenly across cards. This is bounded in
  decode (at most 2,048); watch long-context prefill.
- **Gain:** K/V is 9 of the 11.25 KiB, so a TP2 split saves about 4.5 KiB per position per card,
  about 2.1 GiB at 499,712 positions: the same cache memory would hold about 1.67× the positions.

### Step 4 (later): split the index keys too. Open
Only if the remaining copy matters (2.25 KiB per position per card with MTP). Scoring is already
split by key range, so the change is mainly ownership: each card keeps only the keys it scores.
The decode and prefill candidate merges exist (ISA rounds 4 and 5).

## Alternatives considered

- **Split by head dimension: rejected.** Every Q·K needs a cross-card sum. For the indexer,
  partial scores of `4 heads × context` per query per layer would be all-reduced: about 4 MB per
  decoded token per layer at 256 Ki.
- **Whole attention layers per card: fallback.** Simple, and the cache is divided by TP, but the
  O(context) indexer scan runs on one card per layer while the other idles, and the projection
  order changes.

## Other constraints

- **MTP cache:** quartz's draft layer has its own K/V and index cache (the 9th, step 07a). The
  split must cover it too.
- **Prefix cache and sequence store:** snapshots hold the recurrent state, conv state, WY pending
  rows and the MTP slot; K/V stays in the page pool. Fixed ownership by page keeps that model.
- **Q8_0 cache:** halves K/V and index bytes. Independent of the split. Opt-in only, with indexer
  overlap, logit drift and long-range retrieval measured first (SYNC "KV cache capacity").

## Resolved since the PR #48 review

- **GGUF:** quartz loads sh0wie's Q8_0/MXFP4 `nemochonk` GGUF with its own loader (steps 01–02);
  it does not use the PR's engine.
- **Activation:** `relu(16·tanh(x/16))²`, as llama.cpp's `build_relu_clamp` (decided in stage 0).
- **MXFP4:** compact Low2 layout with reversible nibble remap and `0x33` padding (step 02);
  decode MoE by router rank with SYNC's Low2 GEMV (step 05b); prefill MoE with ordered MMQ for
  every expert load, for chunk invariance (step 04e).
- **Expert placement:** each expert is still split across the cards. Tensor split vs whole
  experts per card vs a hybrid is a stage 10 measurement (SYNC P1).

## Open questions

1. Replicate `wq` or all-gather q?
2. Is about 1.67× the context worth the cross-card merge per attention layer in decode? Measure the
   exchange cost against round 6's attention time first.
3. FP16 or opt-in Q8_0 cache?
