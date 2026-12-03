# Qwen4 (transformers PR #51678) — research and support plan for quartz

Status: research only, nothing built. No Qwen4 open weights exist yet (as of 2026-12-03);
everything below the PR facts is config-level and provisional until the checkpoint ships.
Scope of this plan: the **dense** Qwen4 (`qwen4`) on two MI50s. The MoE family (`qwen4_moe`,
Qwen4-Exp/Qwen3.8-Flash-Next) is assessed and ruled out for this hardware (§6).

Progress: **phase 1 (skeleton) built on `qwen4-dev`** — `quartz/arch/qwen4/` registers the
`qwen4` architecture in `qz_archs[]` with the `Qwen` server dialect; `create()` probes the
GGUF (every `qwen4.*` metadata key, and the layer tensor families — backbone vs GR vs QSA
vs MTP vs MoE-only, each with a sample shape) and then refuses: the engine is phases 2-3.
The hparams parser was deliberately **not** written against guessed key names — the probe
output is what it will be written against once llama.cpp pins the GGUF spec.
`scripts/fake_qwen4_gguf.py` writes a minimal fake `qwen4` GGUF to exercise the probe.

## 1. What PR 51678 is

[Add qwen4](https://github.com/huggingface/transformers/pull/51678) · huggingface/transformers
· author vasqu (collaborator) · opened and **merged 2026-12-03** (commit `e5f7ee3`, branch
`add-qwen4` deleted) · 20 commits, 24 files, +6977 −0 · label `New model`.

Commit subjects tell the shape: *Add Qwen4 dense and MoE model support*, *simplify qwen4
init*, *simplify decode forward*, *just del ple_layer_index*, *add sequence classification
for qwen4 dense*, *to skip due to indexer nature* (QSA tests skipped — data-dependent
token selection defeats torch.compile; generation compilation is disabled upstream for the
same reason).

Docs pages added: `en/model_doc/qwen4.md`, `en/model_doc/qwen4_moe.md`. The toctree already
carried `qwen4_exp.md` — **Qwen4-Exp is a separate, earlier architecture** (contributed
2026-08-26); this PR adds `qwen4` and `qwen4_moe` next to it.

Related upstream: optimum-intel#2173 (OpenVINO: Qwen3.8-Flash-Next + Qwen4),
ggml-org/llama.cpp#31072 (*Get ready for qwen4*, §4), analytics-zoo/vllm-xpu-kernels#22
(Intel XPU kernels for "Qwen4-27B dense", TP1/TP2, FP8/INT4 — the most concrete public
config evidence so far).

## 2. The architectures

| GGUF arch to be | transformers `model_type` | Heads | What it is |
|---|---|---|---|
| `qwen4` | `qwen4` (+ `qwen4_text`, `qwen4_vision`) | `Qwen4ForCausalLM`, `Qwen4ForConditionalGeneration` (image+video), `Qwen4ForSequenceClassification` | Dense hybrid: Gated DeltaNet + Qwen Sparse Attention with GatedResidual, dense SwiGLU FFN |
| `qwen4_moe` | `qwen4_moe` (+ `qwen4_moe_text`, `qwen4_moe_vision`) | `Qwen4MoeForCausalLM`, `Qwen4MoeForConditionalGeneration` | Same hybrid skeleton, MoE FFN + Per-Layer Embedding (PLE) — "the architecture described in Qwen4-Exp" |
| `qwen4_exp` | `qwen4_exp` | `Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration` | Predecessor (Aug 2026), open-weights preview is **Qwen3.8-Flash-Next**; MoE + PLE + MTP |

Shared building blocks (from the PR's configs and docs):

- **Hybrid layers.** `layer_types ∈ {linear_attention, indexed_attention}`, default pattern
  `"linear_attention" if (i+1) % 4 else "indexed_attention"` (`full_attention_interval=4`,
  3:1 linear:full). Same interval pattern quartz's qwen35 already uses.
- **Gated DeltaNet** (`linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}`):
  conv kernel 4, 16 key heads / 32 value heads (dense defaults), key/value head dim 128.
- **Qwen Sparse Attention (QSA)** on `indexed_attention` layers:
  `self_attn.indexer.index_qk_proj`, `indexer_n_heads` (16 dense default), `indexer_kv_heads=1`
  (enforced), `indexer_head_dim=256`, `indexer_budget=2048` (tokens), `indexer_compress_ratio=4`
  (budget % ratio == 0 enforced). Per the Qwen4-Exp doc: query heads score **compressed key
  blocks**, select the most relevant **contiguous token blocks**, trailing incomplete block
  stays uncompressed. Rotary dim must fit `indexer_head_dim`.
- **GatedResidual (GR)**: `hc_count=4` residual streams (hyper-connection), `hc_lowrank=320`
  learned input mixer rank, per-block `attn_hyper_connection` / `mlp_hyper_connection`
  (`input_mix_weight_down`, `rowwise_split_input` at TP2), GatedNorm, requires `hc_count > 1`.
- **Attention**: GQA, `head_dim=256`, `attention_bias=False`, `max_position_embeddings=32768`,
  vocab 248320 (same as Qwen3.8-27B).
- **Vision** (`qwen4_vision` / `qwen4_moe_vision`): 27-depth ViT, hidden 1152, patch 16,
  spatial merge 2, out hidden 2048, axial RoPE; `image_token_id=248056`, `video_token_id=248057`,
  vision start/end 248053/248054.

Dense-only extras: `Qwen4ForSequenceClassification`; MoE-only extras (PLE): `ple_layer_ids`
(one-based, linear-attention layers only, `eos_token_id` required), `ple_embed_dim`,
`ple_conv_kernel_size=4`, `ngram_size=3`, `heads_per_ngram=8`, `ngram_vocab_size_base=20M`
(sharded into `split_ngram_parts=512` files, concatenated at runtime) — hashed token n-grams
plus a dilated depthwise conv, with its own cache state. MoE FFN: 512 experts, top-10,
`moe_intermediate_size=512`, shared expert 512, `norm_topk_prob`, grouped-GEMM EP plan.

⚠️ The transformers config *defaults* are small placeholders (dense: hidden 1152, 40 layers,
16Q/2KV; moe: hidden 2048). The real **Qwen4-27B** is dense, hidden 5120 — see §3.

## 3. Qwen4-27B vs Qwen3.8-27B — what actually changes for quartz

From llama.cpp#31072 (config evidence: analytics-zoo/vllm-xpu-kernels#22 kernel shapes),
which tracks our target model:

| | Qwen3.8-27B (today's `qwen35`) | Qwen4-27B | quartz impact |
|---|---|---|---|
| Type | dense | dense | none |
| Hidden | 5120 | 5120 | none |
| Gated DeltaNet | 48 V / 16 K heads, dim 128, conv 4 | same (QKVZ 8192, BA 48/rank at TP2) | **reuse as-is** |
| Full attention | 24 Q / 4 KV, head dim 256 | same (local Q12/KV2 at TP2) | **reuse as-is** |
| Layer layout | (i+1) % interval attention, 3:1 | expected same; layer count unconfirmed | hparams table only |
| Attention output gate | swish (`attn_gate`) | **sigmoid** (fp8 gated linear, K3072→N5120) | one epilogue change |
| Hyper-connections | none | **4 streams [M, 20480], low-rank 320** | new: state, prefill, kernels |
| QSA / indexer | none | **kernels exist; no QSA weights seen yet** | new: biggest item |
| FFN | 17408 | likely 14336 (inferred, unconfirmed) | hparams |
| MTP | 1 block | present (tested with 4 draft tokens) | reuse, layout to confirm |
| PLE | none | not in the dense config — dense should have none | none |

## 3a. Reference math — pinned from merged upstream (input to phases 2-3)

Read out of the merged transformers `modeling_qwen4.py` (PR 51678) and sglang's
`hyperconnection.py`/qwen4_exp wiring, which spell out what the transformers file's
truncated tail does. Everything here is from code, not docs.

**GatedResidual (GR)** — two instances per layer (`attn_hyper_connection`,
`mlp_hyper_connection`), stateless. With hc streams of width hs (4 × 5120), low rank r
(hc_lowrank = 320):

```
norm:   hn = GemmaRMSNorm_per_branch(R)        # x_norm * (1 + w), zero-init w, eps 1e-6
mix:    t  = silu(W_down · hn / hc)           # [hc*hs] -> [r]
        g  = sigmoid(W_up · t)                # [r] -> [hc*hs], unflattened [hc, hs]
        y  = mean_over_streams(g * hn)        # the block's input, [hs]
combine:q  = 2 * sigmoid(W_inject · hn / hc)   # [hc*hs] -> [hc], per-stream gates
        R' = R + q ⊗ y                        # inject the block output into every stream
```

TP2: `W_down` splits rowwise along hc*hs (partial sums), `W_up`/`W_inject` columnwise per
stream. The **final mixer** after the last block is a mix-only GR (no injection): the
final hidden state is `mix(R)`, then the final RMSNorm and the lm_head.

**QSA** — on every `indexed_attention` layer. `index_qk_proj`: hidden → (n_idx_heads + 1)
× 256. Query side RMSNorm'd + RoPE'd; key side packs each token's index key **with its
rope cos/sin** into 4-token groups; the incomplete tail is carried across decode steps by
the cache. Compressed key = RMSNorm(mean of group) re-roped at the **group-start**
position, appended to a per-layer side cache. Scores: `relu(q·k).sum over the chunk's
query positions / sqrt(256)`; selection takes the top `budget/4 = 512` **complete** groups
(incomplete groups never compete), expands them to physical KV indices, and always appends
the trailing partial group outside the budget. Attention then runs only over the gathered
KV. At seq ≤ budget every group is selected — full attention, scores irrelevant — which
is the phase-2 validation ladder.

**Attention layer** — `q_proj` outputs **2× heads·head_dim, chunked into query + gate**
(the same 2× q pattern qwen35's `attn_qkv` carries today), per-head RMSNorm (`q_norm`,
`k_norm`) on head_dim, RoPE, GQA KV, and `attn_output *= sigmoid(gate)`. So vs Qwen3.8:
the gate path already exists in quartz; the change is the activation (swish → sigmoid) and
the indexer. This settles §3's gate unknown: the checkpoint's `output_gate_type` is
sigmoid in code; `attn_gate` GGUF tensors may fold into `attn_qkv` (the probe will say).

**Gated DeltaNet** — same family as quartz's `ssm_*`: in_proj_qkv/z/b/a, out_proj, causal
conv1d (kernel 4), l2norm q/k, UT-transform chunked delta rule, value heads interleaved
from key heads. Reuse as-is; read head counts from the GGUF.

Still unknown until weights ship: layer count, FFN size, whether the checkpoint ships the
QSA indexer weights at all, MTP head layout, and the GGUF-side names for all of the above
(the probe prints them).

## 4. Release and ecosystem status (2026-12-03)

- **Qwen4-Max**: out 2026-11-16 as a closed API model (2.4T total, 71B active, 1M ctx).
  No open weights.
- **Qwen4-27B**: **no weights, no model card yet** — it surfaced only through kernels pushed
  to acceleration repos. Docs already point at `Qwen/Qwen4-27B`.
- **Qwen3.8-Flash-Next**: Qwen's own open-weights preview of the Qwen4 architecture
  (`model_type: qwen4_exp`): 177B MoE, PLE + MTP, 262k ctx. GGUFs exist (unsloth); runs on
  unsloth's llama.cpp branch `qwen4exp/mtp` (`--spec-type draft-mtp`, plus an n-gram drafter
  `ngram-mod`); **official llama.cpp support still in review** — so GGUF tensor names and
  metadata keys for Qwen4 are not pinned anywhere yet.
- Consequence: quartz cannot load, convert against, or A/B validate any Qwen4 GGUF today.
  This plan's Phase 0 is a watching brief.

## 5. What quartz already has that maps onto `qwen4`

`quartz/arch/qwen35/` is already a hybrid GDN/full-attention engine for the same backbone:

- Gated DeltaNet: 48 recurrent layers, ssm conv 4, 16 K / 48 V heads, dim 128 — the Qwen4
  dense defaults are the same family (value head count differs in placeholder config only;
  read from GGUF, as `qz_hparams::load` already does).
- Full attention: flash9/9c kernels, GQA 24/4, head_dim 256, KV pages (64-position pages,
  34 subpages incl. MTP), ptab indirection.
- Attention output gate: `attn_gate` already in the tensor set (swish today; Qwen4 wants
  sigmoid — configurable epilogue).
- MTP drafter: nextn block + speculative sampling (Leviathan) over cross-card top-16;
  drafter switching (`stop` 4), trigger table, DSpine path as a model.
- Prefill: 2048-token chunked, batched GEMM/quant; prefix cache blobs; concurrent serving
  with parked sequences (seq_store supplies state copies).
- Vision: `qwen3vl` image support (Qwen4 vision is the same 27-depth/1152/merge-2 family —
  new `clip.projector_type` encoder, per `docs/adding-a-model.md`).
- MoE experience exists in the repo (inkling2 grouped expert GEMMs) — not needed for dense.

## 6. Feasibility on two MI50s (Q8_0, quartz's only format)

- **`qwen4` dense 27B — feasible.** ≈27 B params ≈ 28–29 GB of Q8_0 weights ≈ 14.5 GB/card
  at TP2, same class as Qwen3.8-27B which quartz already serves at 262k ctx. KV cost is the
  attention layers only, same shape as today. QSA adds a compressed-block KV side cache
  (1 KV head × 256, one entry per 4-token block): ~64 MB/layer at 262k — noise. GR's four
  residual streams add ~40 KB f16 per parked sequence (vs ~48 MB/layer-seq GDN state that
  seq_store already parks) — noise for state, but they widen every prefill activation row
  4× and change the residual math everywhere (§8 phase 2).
- **`qwen4_moe` / Qwen4-Exp — not feasible here.** The open-weights member (Qwen3.8-Flash-Next)
  is 177 B: ≈190 GB at Q8_0, ~3× the total VRAM of two MI50s. Even the small placeholder MoE
  config (512 experts × 512 × 2048 × 40 layers ≈ 64 B experts) overflows 64 GB at Q8_0.
  Serving it needs CPU expert offload (`--n-cpu-moe`-style), a fundamentally different engine
  from quartz's GPU-persistent kernel. **Out of scope; document and stop.** Revisit only if
  Qwen ships an open MoE small enough to fit (≈<50 B total, top-k active ≈ dense-27B class).

## 7. Plan (dense `qwen4` only)

Follows the nine steps of `docs/adding-a-model.md`. Order is chosen so each phase is
A/B-checkable before the next.

**Phase 0 — watching brief (no code).** Blockers to clear, in order:
1. Qwen4-27B open weights (HF `Qwen/Qwen4-27B`, config.json settles §3 unknowns).
2. llama.cpp Qwen4 GGUF support merged (tensor names, `qwen4.*` hparam keys, MTP block
   layout, mmproj) — quartz validates against llama.cpp and follows its GGUF naming.
3. A Q8_0 GGUF with the MTP block kept (unsloth or equivalent), later a DSpine-style drafter.
Meanwhile: nothing in quartz to change. Optional: pre-read the merged transformers
modeling code (`models/qwen4/`) against this doc and correct §2/§3 — a day of reading,
no engine risk.

**Phase 1 — skeleton (`quartz/arch/qwen4/`).** Copy the qwen35 layout: prelude, namespace,
`qz_ctx`, `qz_qwen4_create`, `qz_archs[]` row, dialect class, README/docs rows. Hparams from
the GGUF (hparam keys and tensor names as merged in llama.cpp), memory preflight, TP slice
(new FFN width, gate, GR mixers; the slice callback pattern from `qwen35_tp.h` stands).
Tokenizer: expect the same BPE/pre as qwen35 (vocab is identical); verify with llama.cpp's
`test-tokenizer-0` — add a `TOK_PRES[]` row only if the pre changed.
*Built (2026-12-03, `qwen4-dev`): prelude, namespace `q40`, `qz_qwen4_create`, the
`qz_archs[]` row and the `Qwen` dialect alias; `create()` probes the file and refuses.
Hparams, preflight and TP slice wait inside phase 2, written against the probe's output —
parsing keys or slicing tensors that no real GGUF has pinned yet would just be rewritten.*

**Phase 2 — GatedResidual.** The residual stream becomes 4 streams mixed by a low-rank
(320) learned input mixer before each block, block output injected back into each stream
with learned per-stream gating (GatedNorm), replicated low-rank output mixer at TP2.
Concretely: persistent-decode state layout (4×5120 f16 + norm state), prefill row state
(4× wider activation rows — recheck prefill GEMM tiling and the exchange buffers), snapshot
blob definition for the prefix cache, parked-sequence copies for seq_store. Verify first
against llama.cpp on prompts ≤ 2048 tokens with QSA not yet active (next phase).

*Engine mapping (read off `qwen35_cycle.hip`'s phases; equations verified numerically,
`scripts/qwen4_gr_check.py`: f64 reference vs f32 engine-style loops, max diff 1.1e-6):*
- **State**: the trunk's one-stream `h` (`y_core`/`xprev`, QZ_D=5120 f16) becomes 4
  streams [4][5120]; the parked blob (`dn`, `cs` staging in `qz_pcache`/seq_store) grows
  by 3×QZ_D ≈ 30 KB/seq — noise next to the GDN state it already carries.
- **Phase A** (norm of h + prev ffn out / embedding) becomes: per-branch Gemma norm, then
  **mix** for the attention block's input — a K=20480→N=320 GEMV, silu(/hc), a
  K=320→N=20480 GEMV, sigmoid, weighted mean over the 4 streams. GR is stateless, so the
  conv/GDN state plumbing is untouched.
- **Phase G** (`h = x + core out`, post norm) and **Phase J** (ffn down + fused residual
  into `xprev`) become **combine**: `q = 2·sigmoid(W_inject·hn/hc)` (K=20480→N=4), inject
  `y` into every stream; the FFN block then takes its own mix.
- **Per token**: 2 mixes + 2 combines per layer × ~64 layers — 256 small GEMV pairs
  riding the existing phase structure, no new synchronisation; `h_nextn` (the MTP
  catch-up input) becomes the **final mix-only mixer**'s output (§3a), then the last norm.
- **Weights ledger**: per GR instance W_down + W_up are 20480×320 each → ~13.2 M params;
  2 instances per layer + the final mixer ≈ **1.7-1.8 GB extra Q8_0** across the trunk,
  ~0.9 GB/card at TP2 — preflight and `docs/requirements.md` must carry it.
- **Prefill** (`qwen35_prefill.h`): activation rows widen 4× ([M, 20480]); the chunk GEMMs
  gain mix/combine epilogues; the mix down-proj is the only new large-K GEMM.
- **TP slice**: down splits rowwise over streams (partial sums), up columnwise per
  stream, inject replicated — finalise against the probe's real shapes (the transformers
  tp_plan pins `input_mix_weight_down` rowwise_split_input; the rest of its plan was in
  the truncated part of the config and re-checks against the GGUF).

**Phase 3 — QSA indexer + sparse attention.** Key property for bring-up: with
`indexer_budget=2048`, any sequence ≤ 2048 tokens selects **every** block, so QSA output
equals plain full attention — phases 1–2 validate without any selection logic. Then:
- maintain the compressed-block KV side cache (1 KV head, 256 dim, 4-token blocks) in
  prefill chunks and decode;
- score blocks with `index_qk_proj` (indexer heads × q heads), top-k blocks
  (512 = budget/ratio) with `quartz/kernels/topk.h`, contiguous-block gather;
- a gather-attention variant of flash9c reading selected pages only, trailing partial
  block uncompressed;
- data-dependent state: compressed-block KV joins the snapshot/park blobs; per-request
  selection state for concurrent serving (each parked sequence keeps its own block cache —
  rows are never shared);
- MTP/verify interaction: every draft token carries its own selection (spec-verify rounds
  over QSA layers need per-draft-token indices; upstream disabled torch.compile for exactly
  this reason — expect the persistent-kernel round to need an indices buffer per slot).
Validate long-context (> 2048, then ≫ budget) against llama.cpp: greedy tokens, then
per-layer hidden states at the first divergence.

**Phase 4 — MTP + drafter.** Reuse the qwen35 MTP machinery (nextn block, Leviathan
speculative sampling, drafter switch, trigger table) against the confirmed MTP layout.
DSpine-style drafters trained on Qwen3.8-27B hidden states will not transfer — GR changes
the residual stream (flagged in llama.cpp#31072); a Qwen4 drafter must be trained or a
fine-tune that keeps the MTP block used as-is. Until one exists, ship target + MTP only.

**Phase 5 — vision + polish.** mmproj encoder under its `clip.projector_type` (expect a
`qwen4`-family projector next to `qwen3vl`), `img_pad` = image token id, video token
handling if the projector exposes it, requirements/docs/README rows, bench graphs.

**Phase 6 — explicitly not done.** `qwen4_moe` (§6): no CPU-offload engine in quartz.
Reassess only against a fitting checkpoint; the PLE n-gram tables (20M-entry) and grouped
experts would additionally need the inkling2 prefill GEMM path, not the dense one.

## 8. Risks and unknowns

- **Everything is provisional until weights + merged GGUF support exist.** §3 numbers come
  from kernel-repo inference; layer count, FFN width, gate activation and MTP layout are
  unconfirmed upstream.
- **QSA weights might not ship** in the release checkpoint (the XPU PR had none to test).
  If the checkpoint ships without indexer weights, `indexed_attention` layers run as plain
  full attention and phase 3 collapses to a side-cache-free simplification — cheaper for us.
- QSA's data-dependent selection is the one genuinely new runtime mechanism for quartz:
  it touches prefill, the persistent kernel, spec-verify, the prefix cache and parked
  sequences all at once. Phase 3 is the plan's critical path; everything else is plumbing
  sized like qwen35.
- Speculative decode under QSA: acceptance-rate measurement will tell whether the verify
  round's extra indices offset the win; the fallback (one token per step) already exists.
- Tokenizer: assume qwen35-identical until the GGUF says otherwise.

## 9. Sources

- PR: https://github.com/huggingface/transformers/pull/51678 (merged 2026-12-03, `e5f7ee3`)
- Configs read at merge: `src/transformers/models/qwen4/configuration_qwen4.py`,
  `.../qwen4_moe/configuration_qwen4_moe.py`; docs `model_doc/{qwen4,qwen4_moe,qwen4_exp}.md`
- llama.cpp tracking: https://github.com/ggml-org/llama.cpp/issues/31072 (+ linked
  analytics-zoo/vllm-xpu-kernels#22, optimum-intel#2173)
- Release status: Qwen4-Max (2026-11-16, closed), Qwen4-27B unreleased as of 2026-12-03;
  Qwen3.8-Flash-Next GGUFs (unsloth branch `qwen4exp/mtp`, official support in review)
