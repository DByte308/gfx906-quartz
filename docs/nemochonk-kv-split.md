# NemoChonk: splitting the KV cache across tensor-parallel cards

Status: **discussion notes, nothing implemented.** Based on PR #48 (`refs/pr/48`, `576d6fd`).
Revised after a read-only review by the Codex session from the mxfp4-mi50 work (fork of
`01a28601`), which reviewed the PR and the first version of these notes.

## The model's attention, in brief

- Our `mistral5` GGUF: 44 trunk blocks = **32 GDP** (linear recurrent) + **8 attention**
  (5, 9, 14, 19, 24, 29, 34, 38) + **4 standalone dense FFN** blocks, plus 1 MTP block.
  Only the 8 attention blocks have a cache that grows with context.
- Attention: 16 Q heads, **1 KV head** (MQA), head_dim 256 for K and V.
- Indexer (sparse attention selection): 4 heads, dim 128, with its own key cache, 1 key per
  token per layer. It picks the **top 2048** tokens per query; attention reads only those.
  When the context is ≤ 2048 the PR skips the indexer and attends densely
  (`need_sparse = p0 + len > idx_top_k`, nc_engine.h:2183).
- Cache per token, FP16: 8 × (256 K + 256 V + 128 idx) × 2 B = **10,240 B**
  (+1,280 B for the MTP layer).

## What PR #48 does today

Each card allocates **full** K, V and indexer-key caches for every attention layer
(nc_engine.h:604-606). Only the Q heads are split (`h_att_loc = n_head / TP`), so every card
keeps a full copy of the same cache.

Per card at 256 Ki context (FP16):

| Allocation | Per card today |
|---|---:|
| Trunk KV + indexer keys | 2.50 GiB |
| MTP KV + indexer keys | 320 MiB |
| `dsa_scores` (`M_MAX(2048) × capacity × 4 B`, line 666) | **2 GiB** |

## Plan (order as revised by Codex)

### Step 1: tile the DSA score scratch (no change to the arithmetic)
`dsa_scores` is sized for all 2048 prefill queries × full context. Score in **64-query tiles**
instead: 2 GiB → **64 MiB** per card at 256k, saving **1.94 GiB/card**. That is more than
splitting the trunk cache saves at TP2, with no distributed softmax and no change to the
arithmetic. Do this first.

### Step 2: make top-k selection deterministic
Required before any split, because every card must reach the same selection.
- The graph-decode histogram selector (nc_decode_graph.h:1758-1801) only resolves the **upper
  24 bits** of the score key. Within the last bin it inserts with atomics, discarding the low 8
  bits, so ties are resolved in a nondeterministic order.
- Prefill also fills ties with atomics (nc_kernels.h:2527-2540).
- Target: full-key selection with a fixed tie-break (lower position wins).

### Step 3: split K/V by token page; keep indexer keys copied on every card (for now)
Recommended intermediate design:
- **K/V split by 64-token pages**, round-robin (page p → card p % TP). Pages keep the kernels'
  memory access contiguous; round-robin keeps the cards balanced as the context grows.
- **Indexer keys stay copied on every card** for now (512 MiB/card at 256k). Every card then
  computes the **same deterministic global top-k** locally. No top-k communication across cards,
  and validation is simpler.
- Each card filters the selected positions down to the pages it owns and attends over those.
- **Partial-softmax merge across cards** (as in flash-decoding):
  `m = max_c m_c`, `o = Σ exp(m_c − m)·o_c / Σ exp(m_c − m)·l_c`.
  The PR already has the `(max, sum, numerator[256])` partial representation in
  nc_decode_graph.h:1805-1895. Reuse it and extend the reduction across cards.
- **Writes:** wk / wv / idx_wk are small. Replicate them; every card computes K/V for the new
  token(s) and only the owner stores them. No communication. MTP rollback stays a position
  reset (the owner is a pure function of the position).
- **Q heads:** each card needs all 16 for its pages. Replicate wq (≈100 MB Q8 total) or
  all-gather q (16 × 256 floats/token). Leaning towards replicating.
- **Merge traffic:** decode is tiny. Prefill is ≈34 MB per layer per 2048 chunk (all-gather of
  partials); to measure over P2P.
- **Balance:** selected tokens are not evenly spread across cards. Bounded at decode
  (≤2048 tokens); watch long-context prefill.

### Step 4 (later): split the indexer keys too
Only if the 512 MiB/card copy matters. Then the top-k has to be chosen across cards:
- **Decode:** all-gather each card's local top-2048 (score + position): 32 KB at TP2. Cheap.
- **Prefill:** a candidate all-gather is ~64 MB per layer per chunk at TP2.
  **Correction:** the histogram/threshold alternative is not as cheap as first assumed:
  4096 bins × 2048 queries × 4 B = **32 MiB per pass**. It only pays off with carefully chosen
  radix widths and query tiling.

## Alternatives considered

- **Split by head dimension: rejected.** Every Q·K needs a cross-card sum. For the indexer,
  partial scores of `4 heads × context` per query per layer must be all-reduced: ~4 MB per
  decoded token per layer at 256k.
- **Assign whole attention layers to cards: fallback.** Simple; the cache is divided by TP.
  But the O(context) indexer scan runs on one card per layer, and other cards idle.
  **Correction:** don't assume bit-identity with the current TP path. The projection and
  reduction order may differ, so verify it.

## Other corrections and constraints

- **MTP cache:** MTP prefill currently fills K/V **without indexer keys** (nc_engine.h:1663-1665),
  and speculation is disabled near the sparse-attention boundary (nc_model.cpp:165-168).
  Don't allocate full-context MTP caches until long-context speculation exists.
- **Prefix cache:** `qz_pcache` snapshots only the recurrent state and the MTP hidden state
  (nc_model.cpp:22-36). The KV cache stays where it is in memory
  (core/prefix_cache.h:1-4). Fixed ownership by page keeps that model; no KV copying in
  snapshots.
- **Exactness:** the PR claims bit-exact against `EAGER_REF`. The cross-card softmax merge
  changes the summation order, so the checks need a tolerance or a reference with the same
  ordering.
- **FP8 / Q8 cache:** halves the KV numbers. Independent of the split; check indexer accuracy.

## Prerequisites outside the KV work (from the same review)

- **GGUF compatibility:** the PR cannot load our `mistral5` Q8_0-dense GGUF.
  - The arch is registered as `nemochonk` (capi.cpp:15-20).
  - Its metadata keys and tensor names / layer layout differ (nc_hparams.h:90-131,
    nc_engine.h:562-629).
  - The Q8 loader slices columns in 32-element block units (loader.cpp:48), but several PR
    dense slices use individual column indices.
  - The dense GEMM dispatcher has no direct Q8_0 path (nc_engine.h:1015-1105).
  - Settle this before drawing conclusions about VRAM use or whether TP2 is viable.
- **Activation-function mismatch:** check against the reference model.
  The PR computes `(16·tanh(ReLU(x)/16))²`; the mxfp4-mi50 fixture used `16·tanh(ReLU(x)²/16)`
  (nc_kernels.h:31-35 vs mxfp4-mi50/nemo/fixture.py:58-59).
- **TP2 graph decode:** nc_decode_graph.h:980-981 and nc_mtp.h:995-996 hardcode LDS for 1024
  values per expert. TP2 needs 2048. Currently that path only runs on four cards; fix it before
  enabling TP2 graphs.

## MXFP4 kernel work that applies to this PR (summary of the Codex review)

- **Weight layout: keep it.** Separate value and scale arrays, 4.25 bits per weight
  (repack.h:22-34, loader.cpp:394-430), the same layout the mxfp4-mi50 work arrived at.
- **Low2 decoder:** replace `nc_pack4_fp4_lo()` / `nc_mxfp4_unpack32()` (nc_kernels.h:911-959).
  - Low2 takes 9 instructions vs 11 for perm16. The PR's own decoder count is still to be
    disassembled.
  - Needs a reversible nibble remap in `qz_repack_mxfp4_block()`: no extra VRAM, no GGUF change.
  - Change the synthetic zero padding to `0x33` (loader.cpp:414-416).
  - Keep the special handling of exponents 0 and 1 in `nc_e8m0_to_fp32_half()`.
- **Prefill MoE: pick the kernel by expert population.** Above 16 tokens every expert gets a
  16-token tile; at 512 experts the mean is 0.3–20 tokens/expert.
  - Keep `k_nc_moe_group_sort` and classify each expert's token count.
  - Dispatch MMVQ (≤8 up / ≤28 down) or MMQ (`q16x`/`q32x`/`bact`) per bucket.
  - Estimated 10–25% at medium expert loads, more when experts get few tokens.
  - Keep the fused epilogues.
- **Decode:** port the pinAll load scheduling. Try the undispatched
  `k_nc_dec_moe_dn_mxfp4_v2` variants (nc_decode_graph.h:1624-1680). Specialise the down kernel
  for the per-card K: 32 blocks at TP4, 64 at TP2. Estimated 2–10%.
- **Expert placement:** keep each expert sliced across cards. Assigning whole experts is
  unbalanced: 10 experts on 4 cards is at best 3/3/2/2. Later: TP2 × EP2 on four cards, where
  each card filters the routed IDs to its own experts and adds into the existing latent
  reduction.

## Overall order

1. GGUF compatibility + activation-function check.
2. Low2 decoder port.
3. Benchmarks at the real TP2/TP4 per-card sizes.
4. Choosing the prefill MoE kernel by expert population.
5. **DSA score tiling + deterministic top-k** (KV steps 1–2).
6. **Page-split K/V with indexer keys still copied** (KV step 3).
7. Grouping repeated experts in MTP verify; TP2 × EP2; splitting the indexer keys (KV step 4).

## Open questions

1. Page size: 64 tokens (Codex's suggestion) or larger?
2. Replicate wq or all-gather q?
3. FP16 or FP8 cache?
4. Which GGUF do we target: theirs (`nemochonk`, BF16 dense) or ours (`mistral5`, Q8_0),
   or a converter between them?
5. Which activation formula is right?
