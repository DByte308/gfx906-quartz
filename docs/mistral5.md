# NemoChonk-Nano-95B-A7B (`nemochonk`): the forward pass

The spec that quartz's `mistral5` engine (`quartz/arch/mistral5/`) is built from.
The source is llama.cpp `src/models/nemochonk.cpp` at `574eca8`, the reference
quartz is checked against. Names in `code` are GGUF tensor names without the
`blk.N.` prefix or the `.weight` suffix. The build plan, with every decision
and step report, is in [mistral5-plan.md](mistral5-plan.md) and
[mistral5/](mistral5/).

## Constants (GGUF keys `nemochonk.*`)

| | Value |
|---|---|
| d | 3072 |
| Trunk blocks | 40, plus the MTP block at `blk.40` |
| Mixers | 32 GDP (gated delta product, recurrent) and 8 MQA, at blocks 3, 7, 12, 17, 22, 27, 32, 36 |
| FFN | 28 MoE; dense at 0, 1, 38, 39; none at 2, 6, 11, 16, 21, 26, 31, 35 |
| MQA | 16 Q heads, 1 K/V head, head dim 256, scale 1/16, no RoPE |
| Indexer | 4 heads × 128; top 2,048 keys, attention dense while there are at most 2,048 |
| GDP | 24 heads, state 128 × 128, value 64 per head, short conv of 4 taps, 3 Householder steps (fixed in llama.cpp, not a GGUF key) |
| MoE | 512 experts, top 10, sigmoid gating with the bias added in score space, weights normalized and scaled by 3.16; latent 768; expert FF 4,096; one shared expert |
| Hyper-connections | 3 residual streams |
| Activation | `relu(16·tanh(x/16))²` (llama.cpp's `RELU_SQR` with `relu_clamp` 16) |
| Vocabulary | 262,144, tokenizer `tekken` with the `tekken-num3` pre-tokenizer |
| Training context | 1,048,576 |

Weights: dense Q8_0, experts MXFP4 (E8M0 block scales), token embedding Q8_0.

## Trunk

The embedding is copied into the 3 streams. Each block:

1. **Mixer read.** `attn_norm(hc_attn_read · streams)`: a weighted sum of the 3
   streams, then RMS norm.
2. On MoE blocks, the **router shortcut** is read from the same incoming streams:
   `ffn_pre_exp_norm(hc_moe_read · streams)`.
3. **Mixer:** GDP or MQA (below) on the normalized read.
4. **Mixer write.** `streams = hc_attn_mix · streams + hc_attn_write ⊗ out`: the
   3 × 3 mix of the streams plus the update weighted per stream.
5. **FFN read**, on blocks with an FFN: `ffn_norm(hc_ffn_read · streams)`.
6. **FFN:** dense `ffn_down(act(ffn_up x))`, or MoE (below), with the router fed
   the shortcut from step 2 and the shared expert fed the FFN read.
7. **FFN write** with `hc_ffn_mix` and `hc_ffn_write`.

The head is `output(output_norm(hc_head_read · streams))`.

### GDP

From the read x: `wq`, `wk` (3 keys) and `wv` (3 values) projections are
concatenated, run through the causal conv of 4 taps (`ssm_conv1d`) and SiLU.
q and k are L2-normalized. Then β = σ(`ssm_beta` x) (one per step) and the
decay g = softplus(`ssm_alpha` x + `ssm_dt.bias`) · `ssm_a`, clamped to
`decay_min` if the GGUF sets it. Each token runs 3 delta-rule updates on the
128 × 128 state of each head: the decay applies on the first update, and the
output is read after the last. The 64-wide output per head is gated by
SiLU(`wg` x), RMS-normalized per head, scaled by `ssm_norm` and projected by `wo`.

### MQA and the indexer

Q, K and V come from plain projections, with no RoPE. The indexer key is
`indexer_attn_k` x, layer-normalized (`indexer_k_norm` with bias), and is cached
at every position. Once more than 2,048 keys are visible, the indexer scores
every key and attention keeps the top 2,048:
- the query is `indexer_attn_q_b(indexer_q_norm(x))`, 4 heads;
- the per-head weights are `indexer_proj` x / √512;
- the score of a key is the sum over the heads of the weight times ReLU(q · k).

### MoE

The router logits are `ffn_gate_inp` applied to the shortcut. The top 10 are
picked by σ(logit) + `exp_probs_b`. Their σ values are normalized and scaled by
3.16. The shortcut also goes through `ffn_latent_down` to 768. Each picked
expert computes `down(act(up(latent)))` in that latent space. The weighted sum is
normalized by `ffn_routed_norm` and projected back by `ffn_latent_up`. The shared
expert (`ffn_up_shexp`, `ffn_down_shexp`, same activation) runs on the FFN read,
and the two are added.

**Ties.** llama.cpp picks the top 10 with an unstable sort, so it does not define
which expert wins on equal scores. Quartz makes the lower expert ID win.

### MTP (`blk.40`)

The draft for token t + 1, as llama.cpp builds it:
1. `x = eh_proj(enorm(embed(t)) ‖ hnorm(h))`, where h is the trunk's normalized
   final vector at the previous position.
2. `x + MQA(attn_norm x)`. The block has its own cache layer and no
   hyper-connections.
3. The MoE: the router reads `ffn_pre_exp_norm(x)`, the shared expert reads
   `ffn_norm` of the residual.
4. `shared_head_norm`, then the trunk's `output` head.

## How quartz runs it

- **Two cards (TP2).** Each card holds:
  - every other position's K/V row (position p is on card p % 2). Each card scores all
    16 Q heads against its own rows, then the two partial softmaxes of a head are merged
    on the card that owns it, 8 heads per card ([K/V split](nemochonk-kv-split.md));
  - the whole indexer, with the index keys of every position;
  - 12 GDP heads, with their part of `ssm_norm`;
  - half of every expert's rows (up 2,048 × 768, down 768 × 2,048);
  - half of `ffn_latent_up`'s contraction (384 values), summed with the shared
    expert's partial;
  - half of the vocabulary head.

  Every sum across cards is card 0 + card 1 in FP32. A card only ever writes
  into the other's memory, never reads it. The Q8_0 embedding is one copy in
  pinned host memory for both cards. Four cards (`make tp4`) split the
  weights four ways and keep all K/V rows on every card, with `(p0 + p1) + (p2 + p3)` sums in two hops.
- **Prefill:** 4,096-row chunks, or 2,048 when the context needs the VRAM (`QZ_M5_CHUNK`).
  - Dense weights: hand-scheduled int8 GEMMs.
  - Experts: grouped Low2-MXFP4 GEMMs, sorted and packed on the GPU without a
    host read.
  - GDP: a WY scan in groups of 8 tokens.
  - Attention: tiled indexer scores, a deterministic radix top-2,048 and an
    online-softmax sparse attention.
- **Decode:** one persistent kernel per card per token runs all 40 blocks and the
  head, with grid barriers between phases and the cross-card sums inside. With
  MTP, the draft launch and a 2-row verify launch follow each other on the same
  stream. The verify reads every weight once for both rows. A rejected draft
  rolls the recurrent state, conv history, K/V and index keys back exactly.
- **Memory:** K/V and index keys live in 64-row pages
  ([concurrent serving](concurrent-serving.md)), and one workspace arena per card
  is shared by the prefill stages and decode. The start computes the largest
  context that fits and the exact bytes per card
  ([requirements](requirements.md#memory)).

## How it is checked

- **A reference path.** `m5_ref.h` is slow and simple, one token at a time. Every
  fast kernel must match it **bit for bit**: every block's output and state, and
  the logits. `QZ_M5_MSCHK=1` runs that check during decode.
- **The summation order of each contraction** is chosen by its fast kernel and
  recorded in `m5_order.h`. The reference path and the CPU tools follow it.
- **The reference path against llama.cpp.**
  - `tests/mistral5/r1_replay` recomputes single blocks with llama.cpp's CPU
    primitives, with the card split emulated, and must match bit for bit.
  - `cpu_tp2` (and `cpu_tp4`) runs the whole model on the CPU from the token IDs
    with the same split sums, and its logits must match bit for bit.
  - Against single-device llama.cpp the agreement is reported: median logit
    cosine 0.99984 on the fixed prompt set. On the 2,046-token boundary prompt the
    split sums alone flip two decisions.
- **Chunk size changes no bits** (2,048, 512 or 7 rows per chunk), and MTP on or
  off gives the same tokens.
