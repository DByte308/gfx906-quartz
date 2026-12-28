# NemoChonk: splitting the KV cache across tensor-parallel cards

Status: **steps 1 to 3 done** in quartz's own engine (`quartz/arch/mistral5/`), on two and four
cards (four checked on virtual cards only). Step 4 (index keys) is open. These notes began as a review of PR #48
(`refs/pr/48`, `576d6fd`); its line references are history, since quartz did not adopt its engine.

## The model's attention, in brief

- The `nemochonk` GGUF has 40 trunk blocks: **32 GDP** (linear recurrent) and **8 MQA** at
  blocks 3, 7, 12, 17, 22, 27, 32, 36, plus the MTP block at `blk.40`. Only the 8 MQA blocks and
  the MTP block have a cache that grows with context. (An older `mistral5` fixture with 44 blocks
  and attention at 5, 9, 14, … is obsolete.)
- Attention: 16 Q heads, **1 KV head** (MQA), head dimension 256 for K and V.
- Indexer (sparse attention selection): 4 heads, dimension 128, with its own key cache, 1 key per
  token per layer. It picks the **top 2,048** positions per query; attention reads only those.
  While the context is at most 2,048, attention is dense and the indexer is skipped.
- Cache per position, FP16: 8 × (256 K + 256 V) × 2 B = 8 KiB of K/V and
  8 × 128 × 2 B = 2 KiB of index keys, 10 KiB in all; **11.25 KiB with the MTP layer**.

## Where quartz stands

- **K/V are split, index keys are not.** Position p's K/V row is on card `p % TP`; index keys are on
  every card. Everything lives in core's page pool (64-row pages, identical page tables on all cards).
- **Capacity:** 867,328 positions with MTP (default 805,888; before the split 536,576), and the full
  1,048,576 without (before: 695,296). A position costs 6,912 bytes per card with MTP, 6,144 without; on four cards
  4,608 and 4,096.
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

### Step 3: split K/V, keep index keys on every card. **Done** (2026-12-22)

- **Ownership by row, not page.** The first plan was page p → card p % TP. With `position % 2`, every
  64-row page has 32 K/V rows on each card, so page tables, copy-on-write, host parking and the
  prefix store did not change, and a cluster of selected neighbours is shared evenly.
- **Query heads:** `attn_q.weight` of the MQA layers is on both cards (57 MiB more per card). Each card
  scores all 16 heads against its own rows and keeps the projection order it had for the output.
- **Merge:** each head gives `(maximum, sum, numerator[256])` per card, not normalized. The card that
  owns the head joins the two with rank 0 first. A card without visible rows has weight zero.
- **Decode** (`cycle_grid::attention`): each block compacts the ascending selection to its own rows in
  LDS, and splits of 64 keys cut that list. Splits depend on the row alone, not on the verify width
  or grid. The peer's heads go out with one flag per head, so there is no extra grid barrier, only
  one more exchange ticket per MQA layer.
- **Prefill:** `dsa_own_rows` compacts the selection, the attention kernels write the peer's heads
  straight into its inbox, and `dsa_join` merges once per chunk (about 17 MB per layer per direction).
- **R1** follows the same split and merge. The two-pass diagnostic tap needs all keys on one card, so
  it is not written.
- **Four cards** use the same functions. A page has 16 K/V rows on each card. The join takes two hops
  with one peer each: hop 1 (`rank^1`) carries the partial heads of two cards, hop 2 (`rank^2`) the
  pair's merged heads, still not normalized. The order is always (0, 1), then (2, 3), then the two pairs.

**Cost at 16K, 110 W, MTP on:**

| | Before | Split |
|---|---:|---:|
| Greedy round | 10.41 ms | 10.62 ms |
| Sampled round | 10.48 ms | 10.65 ms |
| Prefill | 2,064 tok/s | 2,027 tok/s |

**Exactness:** MTP on = off, host = P2P and prefix resume = recompute, greedy and sampled, at 29 / 2,040 /
4,080 / 16,384. Strict `QZ_M5_MSCHK` at 29, 2,040 (across the dense switch) and 16,384.
`QZ_M5_DSA_MODE=check` at 4,080. NextN seed 72/72.

**Quality.** Output is not bit-equal to the previous build, since sums run in another order. The gate
as saved (control: one decode-only sum reversed) **fails**: mean KL 1.77× / 4.36× / 2.39× control at
2K / 16K / 54K. That control never changes prefill, so it leaves every cached row and GDP state
untouched. A second control, the frozen build with the same expert sum reversed in prefill as well,
fails the saved gate too (1.77× / 1.64× / 2.11×). Against that control:

| Length | Mean KL | p99 KL | Top-1 miss | Router miss | Index miss | dNLL |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 1.00× | 0.99× | 0.96× | 1.06× | 1.04× | +0.0029 ± 0.0030 |
| 16,384 | **2.66×** | 1.06× | 0.95× | 1.00× | 1.00× | +0.0042 ± 0.0038 |
| 54,000 | 1.13× | 0.79× | 1.36× | 1.05× | 1.03× | −0.0009 ± 0.0036 |

The 16K mean is over the 1.5× limit because of one token of 1,024 (text 3, step 230, KL 2.8), where the
frozen build itself gives its first choice 50%. Without it the mean is 1.61e-3, against 1.52e-3 and
1.56e-3 for two prefill controls. The split build with one more harmless reordering gives 1.70e-3 with
all tokens. On the first attention layer, keys, selection and the last row's output equal the old build's.

**Against exact attention.** Layer 3 (the first MQA layer), one text, 16,384 prompt rows and 64 forced
decode steps, MTP off. Queries, K, V and selected positions are byte-identical to the previous build. Each
head's output was compared with the same attention computed in FP64 on the CPU (relative L2 error):

| Rows | Previous, median / max | Split, median / max | Split vs previous, max |
|---|---:|---:|---:|
| Prefill, dense (2,048) | 4.9e-7 / 3.2e-6 | 2.8e-7 / 1.9e-6 | 2.7e-6 |
| Prefill, sparse (14,336) | 6.5e-7 / 4.4e-6 | 3.5e-7 / 2.3e-6 | 2.9e-6 |
| Decode, sparse (64) | 6.9e-5 / 4.7e-4 | 6.8e-5 / 4.8e-4 | 6.9e-5 |

A build that drops one selected key per row on card 1 reaches 1.1 in sparse prefill and 0.86 in decode, so
the test sees such a bug there. The dense path had no broken control. Not covered: the other MQA layers,
the MTP verify and draft kernels, and dense decode.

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
  split covers it too.
- **Prefix cache and sequence store:** snapshots hold the recurrent state, conv state, WY pending
  rows and the MTP slot; K/V stays in the page pool. Fixed ownership by position keeps that model.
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

1. FP16 or opt-in Q8_0 cache?
