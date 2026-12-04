# Qwen4 (transformers PR #51678) — research and support plan for quartz

Status: phase 1 skeleton built, engine not started. No Qwen4 open weights exist yet (as of
2026-12-03); the GGUF spec is merged (§4), but layer counts, FFN widths and the QSA/PLE
question stay provisional until the checkpoint ships.
Scope of this plan: the `qwen4exp` GGUF family on two MI50s, built **MoE-first** — the first
file will be the Qwen4-35B-A3B (fits at TP2, §6); dense Qwen4-27B is the `n_expert == 0`
variant of the same engine. Qwen3.8-Flash-Next (177B) is ruled out for this hardware (§6).

Progress: **phase 1 (skeleton) built on `qwen4-dev`** — `quartz/arch/qwen4/` registers the
GGUF architecture in `qz_archs[]` (as **`qwen4exp`**, the one arch llama.cpp's merged
converter writes for every Qwen4 model, dense and MoE) with the `Qwen` server dialect;
`create()` probes the GGUF (every `qwen4exp.*` metadata key, and the layer tensor families
— backbone vs GR vs QSA vs MTP vs MoE-only, each with a sample shape) and then refuses:
the engine is phases 2-3. After the llama.cpp merge (#33626) the GGUF key and tensor
names are pinned (§4), so the hparams parser of phase 2 is written against §4 and the
probe, not against guesses. `scripts/fake_qwen4_gguf.py` writes a minimal dense qwen4exp
GGUF (768 tensors, merged weight pairs, the MTP block as a full layer) to exercise the probe.
The implementation inventory — what qwen35 and inkling2 already provide per phase, what
is new, what waits on the first file, and the validation ladder — lives in
**PLAN_QWEN4_ENGINE.md** (written after the second adversarial review round, `1f761dd`).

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

| GGUF arch | transformers `model_type` | Heads | What it is |
|---|---|---|---|
| `qwen4exp` | `qwen4` (+ `qwen4_text`, `qwen4_vision`) | `Qwen4ForCausalLM`, `Qwen4ForConditionalGeneration` (image+video), `Qwen4ForSequenceClassification` | Dense hybrid: Gated DeltaNet + Qwen Sparse Attention with GatedResidual, dense SwiGLU FFN |
| `qwen4exp` | `qwen4_moe` (+ `qwen4_moe_text`, `qwen4_moe_vision`) | `Qwen4MoeForCausalLM`, `Qwen4MoeForConditionalGeneration` | Same hybrid skeleton, MoE FFN + Per-Layer Embedding (PLE) — "the architecture described in Qwen4-Exp" |
| `qwen4exp` | `qwen4_exp` | `Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration` | Predecessor (Aug 2026), open-weights preview is **Qwen3.8-Flash-Next**; MoE + PLE + MTP |

**One GGUF arch carries the whole family**: llama.cpp's converter maps every Qwen4
`ForCausalLM`/`ForConditionalGeneration` to `general.architecture = qwen4exp` — dense is
the `n_expert == 0` path with plain `ffn_gate/up/down` ("model: qwen4", #33626, §4). The
first Qwen4 model is **Qwen4-35B-A3B** (40 layers, MoE, 3B active; its chat template
landed with #33626).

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
| Attention output gate | sigmoid (`attn_gate`) | sigmoid, unchanged (`attn_q` holds [q\|gate] interleaved per head) | **reuse as-is** |
| GDN output gate | silu (`y_gate silu`) | **sigmoid** — "the one numerical difference from Qwen3.5's GDN" | one epilogue change |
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
norm:   hn = RMSNorm_per_stream(R) * w         # w [hc, hs] per stream; HF's Gemma (1 + w) is
                                              # folded by the converter: the GGUF stores 1 + w
mix:    t  = silu(W_down · hn / hc)           # [hc*hs] -> [r]
        g  = sigmoid(W_up · t)                # [r] -> [hc*hs], unflattened [hc, hs]
        y  = mean_over_streams(g * hn)        # the block's input, [hs]
combine:q  = 2 * sigmoid(W_inject · hn / hc)   # [hc*hs] -> [hc], per-stream gates
        R' = R + q ⊗ y                        # inject the block output into every stream
```

TP2: `W_down` splits rowwise along hc*hs (partial sums), `W_up`/`W_inject` columnwise per
stream. The **final mixer** after the last block is a mix-only GR (no injection): the final
hidden state is `mix(R)` fed straight to the lm_head — the mixer's own grouped norm *is*
the output norm, there is no separate final RMSNorm (llama.cpp: "the final mixer is the
output norm: there is no separate one").

**QSA** — on every `indexed_attention` layer, and on the MTP block. `indexer.q_proj` +
`indexer.k_proj` (the HF `index_qk_proj` split): hidden → (n_idx_heads + 1) × 256. Query
side RMSNorm'd + RoPE'd. Key side: the side cache stores **two rows per 4-token group —
raw key | pooled key** (`indexer_kpool_row = 2`); the incomplete tail is carried across
decode steps by the cache, and the raw row is what re-pooling reads. Compressed key =
RMSNorm(mean of the group's **raw** keys), then roped once at the **group-start**
position — mean-then-rope, the raw keys get no per-token rope. Scores are **per query
token**: `relu(q·k)` summed unweighted over the indexer heads, scaled 1/√256; selection
takes the top `budget/4 = 512` **complete** groups **per token** (incomplete groups never
compete; `top_k` counts tokens, enforced % kpool == 0), expands them to physical KV
indices, and always appends the trailing partial group outside the budget. At seq ≤
budget every group is selected — full attention, scores irrelevant — which is the
phase-2 validation ladder. Reference note: llama.cpp implements the selection as a -inf
mask over a full scan (`ggml_top_k_mask` replaces the kq mask), not a gather — a flash9c
gather variant is a legitimate optimisation with identical semantics, but A/B debugging
must remember llama.cpp always scans full length.

**Attention layer** — `attn_q` holds **[q|gate] interleaved per head** (2× head_dim per
head, stride-interleaved — not two concatenated halves; the epilogue kernel indexes the
gate at a head-stride offset), per-head RMSNorm (`attn_q_norm`, `attn_k_norm`) on
head_dim, RoPE, GQA KV, and `attn_output *= sigmoid(gate)` before `attn_output`. The
attention gate is sigmoid in qwen35 too — nothing changes there. The `attn_qkv` /
`attn_gate` / merged `attn_qkv_gate` tensors belong to the **GDN layers' input
projection**, not to attention.

**Gated DeltaNet** — same family as quartz's `ssm_*`: in_proj_qkv/z/b/a (GGUF:
`attn_qkv[_gate]` input pair, `ssm_*`, merged `ssm_beta_alpha`), out_proj, causal conv1d
(kernel 4), l2norm q/k, UT-transform chunked delta rule, value heads interleaved from key
heads. One numerical change from qwen35: **the GDN output gate is sigmoid, not silu**
(llama.cpp: "the one numerical difference from Qwen3.5's GDN"). `ssm.inner_size` is the
value width (v_head_dim × v_heads), not the conv width.

Still unknown until weights ship: layer count and FFN size of the actual release
checkpoints, and whether they ship the QSA indexer weights at all (§3's other unknowns
are settled above; the MTP head layout is now pinned — §7 phase 6). The probe prints
all of them on the first file.

## 4. Release and ecosystem status (updated 2026-12-03, after the llama.cpp merge)

- **llama.cpp: merged.** PR [#33626](https://github.com/ggml-org/llama.cpp/pull/33626)
  "model: qwen4" (ngxson, merged 2026-12-03 18:18Z, `74e7f44`) extends the existing
  `qwen4exp` arch: the converter registers `Qwen4ForCausalLM` / `Qwen4MoeForCausalLM`
  (+ ConditionalGeneration) → `qwen4exp`; dense layers take `ffn_gate/up/down` when
  `n_expert == 0`; `case 40: LLM_TYPE_35B_A3B`. The graph keeps one shared
  implementation for dense and MoE.
- **GGUF spec pinned** (from the merged tree at `74e7f44`; note the local clone
  `~/projects/llama.cpp` is still at 2026-09-12 and must be fetched and rebuilt before it
  can serve as the oracle):
  - keys: `qwen4exp.{embedding_length, block_count (= n_layer_all, MTP included),
    nextn_predict_layers, feed_forward_length, attention.head_count[_kv],
    attention.key_length, attention.layer_norm_rms_epsilon, attention.recurrent_layers
    (the linear-attention layer ids), attention.compress_ratios (per-layer array, ratio
    on the indexed/full-attention layers, 0 on linear, plus one MTP entry), rope.
    dimension_sections (4-section M-RoPE, required), ssm.{conv_kernel, inner_size (the
    value width, v_dim × v_heads), state_size, time_step_rank (= v_heads),
    group_count (= k_heads)}, hyper_connection.{count, low_rank},
    attention.indexer.{head_count, key_length, top_k (= the token budget)},
    expert_count / expert_used_count / expert_feed_forward_length /
    expert_shared_feed_forward_length (MoE only; the latter two may be per-layer
    arrays), ple.layers / ple.ngram_size / ple.heads_per_ngram / ple.conv_kernel /
    ple.eos_token_id / ple.image_token_id / ple.layer_multipliers / ple.head_offsets /
    ple.head_vocab_sizes / embedding_length_per_layer_input (all MoE only; dense writes
    no PLE keys at all — `ple.layers` is 0-based in the GGUF, 1-based in HF; the
    multipliers/offsets/vocab-sizes are int64 hash constants straight from the
    checkpoint)}. `compress_rope_freq_base` is a DeepSeek-V4 key, not ours. QSA layers
    must share one compress ratio; `top_k` counts tokens, % ratio == 0.
  - tensors: GR per layer `blk.N.hc_{attn,ffn}_{norm,down,up,inject}.weight` plus the
    merged `hc_*_down_inject` pair (one matmul for the low-rank rows then the inject
    rows, both scaled 1/hc); final mixer `output_hc_{norm,down,up}` (**no output_norm**:
    the final HC mixer carries it); QSA `blk.N.indexer.{q,k}_proj.weight` + `indexer.{q,k}_norm`;
    full-attention layers `attn_q` (holds [q|gate] **interleaved per head**, 2× head_dim)
    + `attn_{q,k}_norm` + `attn_k`/`attn_v` + `attn_output`; GDN input `attn_qkv` +
    `attn_gate` or the merged `attn_qkv_gate`, with `ssm_{conv1d,a,dt,norm,out}` +
    `ssm_beta` + `ssm_alpha` or merged `ssm_beta_alpha`; MTP `blk.N.nextn.{eh_proj, enorm,
    hc_head_norm, hc_head_down, hc_head_up}` (MTP has its own HC mixer); MoE adds
    `ffn_gate_inp[_shexp]`, `ffn_{gate,up,down}_shexp`, `ffn_{gate_up,down}_exps`; PLE
    adds `per_layer_token_embd` + `blk.N.ple_{key,value,norm_key,norm_query,norm_conv,
    conv1d}`.
  - tokenizer: pre **`qwen4`** — tiktoken-encoded (`ignore_merges`), hashes like qwen35;
    llama.cpp maps it to the qwen35 pre-type with ignore_merges on, clean_spaces off.
    quartz `tokapi.cpp` needs a `TOK_PRES[]` row for it (phase 1's tokenizer step).
- **Qwen3.8-Flash-Next** (177B, open weights since Aug): same GGUF arch, MoE + PLE +
  MTP; unsloth GGUFs exist — a real qwen4exp file the probe can be pointed at, at
  177B too big to be more than a probe target on this hardware. The local
  `UD-Q3_K_XL` copy has been probed (§4a); it has no MTP block.
- **Qwen4-35B-A3B: released 2026-12-04** (`Qwen/Qwen4-35B-A3B`, GGUFs at
  `unsloth/Qwen4-35B-A3B-GGUF`, Q8_0 included) — config in §4b. **Qwen4-27B**: still
  unreleased, so there is no file for the *dense* path (n_expert 0) yet.
- **Qwen4-Max**: closed API since 2026-11-16 (2.4T total, 71B active); never open.

## 4a. First real file — the on-disk Qwen3.8-Flash-Next probe (2026-12-03)

The probe (now split-aware: it opens every `-0000N-of-0000M.gguf` shard for its tensor
map) was run host-only on `Qwen3.8-Flash-Next-UD-Q3_K_XL` (unsloth, 4 shards, 67 keys,
1224 tensors), cross-checked with llama.cpp's gguf-py at `8c9895f1b` (includes #33626).
What it settles or changes for phases 2-6 — sizes are this model's (hidden 2560), the
35B-A3B will differ, but the key/tensor shapes and forms carry over:

- **Layer layout key**: no `attention.recurrent_layers`; the file has
  `full_attention_interval = 4` instead. llama.cpp reads `recurrent_layers` and falls back
  to the interval (`(i+1) % interval != 0` → linear) — the phase-2 parser must do both.
- **No MTP in this file**: `block_count = 48` = trunk layers, no `nextn_predict_layers`,
  `compress_ratios` has 48 entries (no MTP entry), no `nextn.*` tensors. Phase 6 still
  waits on a file that keeps the block.
- **QSA indexer weights ship** (12 layers, blk 3, 7, …, 47): `indexer.q_proj` [2560 → 512]
  = 4 heads × 128, `indexer.k_proj` [2560 → 128] (1 key head), `indexer.{q,k}_norm` [128],
  **BF16**. Head count and dim are 4 × 128 here, not the 16 × 256 transformers defaults —
  read both from the GGUF. §8's "QSA weights might not ship" is answered for this family.
  BF16 is a type quartz does not load today: convert to Q8_0/f16 at load, or require it in
  the Q8_0 conversion.
- **Partial RoPE**: `rope.dimension_count = 64` of head_dim 256, M-RoPE sections
  `[11, 11, 10, 0]` (pairs, ×2 = 64); freq_base 1e7. Same shape of rope as qwen35.
- **Split tensor forms, no merged pairs**: `attn_qkv` [2560 → 10240 = 2·16·128 + 48·128]
  + `attn_gate` [→ 6144], `ssm_alpha` + `ssm_beta` (F32), `hc_*_down` + `hc_*_inject`
  separate, `ffn_gate_exps` + `ffn_up_exps` separate. The loader must accept both the
  split and the merged (#33626) forms.
- **GR tensors**: `hc_{attn,ffn}_norm` F32 [10240 = 4 × 2560], `_down` Q8_0 [10240 → 320],
  `_up` Q8_0 [320 → 10240], `_inject` **F32** [10240 → 4]; final `output_hc_{norm,down,up}`,
  no `output_norm`, untied `output.weight`. Matches §3a.
- **Full attention**: `attn_q` [2560 → 12288 = 24 × 2 × 256] ([q|gate]), `attn_k/v` [→ 512 =
  2 KV × 256], `attn_output` [6144 → 2560], q/k norms [256].
- **MoE**: 512 experts, top-10, expert FFN 640, shared expert 640 with a sigmoid gate
  `ffn_gate_inp_shexp` [2560] (F32), router `ffn_gate_inp` F32 [2560 → 512].
- **Tokenizer pre is `qwen35`** in this file (it predates the `qwen4` pre of #33626):
  quartz must accept both names for the same tokenizer.
- **PLE is one layer (blk.1) and its table is huge**: `per_layer_token_embd` [160 ×
  320,001,536] = 16 n-gram heads × ~20 M rows × 160 dims. Here IQ4_NL ≈ 29 GB; at Q8_0 it
  would be ≈ 54 GB — it cannot sit in 2 × 32 GB VRAM next to the model. llama.cpp loads it
  `TENSOR_READ_LAZY` (mmap + prefetch, rows gathered on demand); per token the lookup is
  16 rows × 160 = 2560 values, so **host-resident (mmap'd) table, CPU gather per token /
  prefill chunk, upload 2560 values** is the plan for phase 5, and the table can stay in
  the file's own quant (a gather, not a matmul). The rest of PLE is small: `ple_key`
  Q8_0 [2560 → 10240], `ple_value` Q8_0 [2560 → 2560], `ple_conv1d` [4 × 10240],
  `ple_norm_{key,query,conv}` [10240]. Whether the 35B-A3B carries PLE (and a table this
  size) is still open.

## 4b. Qwen4-35B-A3B — released (2026-12-04), the real config

Sources: `Qwen/Qwen4-35B-A3B` config.json and `unsloth/Qwen4-35B-A3B-GGUF` (README, the
`engram/` README, the file list). Supersedes the Flash-Next sizes of §4a for this model;
the GGUF itself is still to be probed.

- **Trunk**: hidden 2048, 40 layers (30 linear + 10 full, `full_attention_interval` 4),
  vocab 248320, untied output, context 1,048,576 native.
- **Attention**: 16 Q / 2 KV heads, head_dim 256, sigmoid output gate, partial rotary 0.25
  (64 dims), interleaved M-RoPE sections [11, 11, 10], theta 1e7.
- **GDN**: 16 K / 32 V heads, dim 128 (inner 4096), conv 4.
- **GR**: hc_count 4, **hc_lowrank 256** (not 320 as in Flash-Next — read it from the GGUF).
- **QSA**: 4 indexer heads × 128, 1 KV head, budget 2048, ratio 4.
- **MoE**: **256 experts, top-8**, expert FFN 512, shared expert 512.
- **PLE ("engram")**: one layer (HF `ple_layer_ids` [2] → GGUF 0-based 1), ngram 3,
  8 heads per n-gram, `ngram_vocab_size_base` 10 M → table **128 × 160,003,584 = 20.5 B
  values**: BF16 41.0 GB, **Q8_0 21.8 GB**, Q5_1 15.4 GB, IQ4_NL 11.5 GB (rows are 128
  wide, so no K-quants). unsloth ships it as the **second split file of every quant**
  (`-00002-of-00002.gguf` holds only the table) and swappable files in `engram/`;
  llama.cpp loads an alternative with `--ple <file>` and keeps it in RAM with
  `-ot per_layer_token_embd=CPU`.
- **MTP**: 1 full-attention layer, trained multi-step, built into every quant; also
  shipped alone as `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB).
- **Sizes** (unsloth Q8_0): model file 38.2 GB + table file 21.8 GB. Vision: mmproj
  F16/BF16 0.9 GB, the 27-depth/1152 ViT of §2.

What it means for quartz on two MI50s: the Q8_0 model is ≈ 19 GB/card at TP2, leaving
≈ 12 GB/card for KV (10 attention layers + MTP, ~20 KB/token at f16 across both cards —
262k context is ≈ 5 GB) and the QSA pools. The **Q8_0 table stays host-resident** (21.8 GB
of the 62 GB RAM, gathered per token, §7 phase 5); the IQ4_NL table (5.8 GB/card) would fit
in VRAM if a host gather ever proves too slow, at 0.076 relative RMSE vs 0.005. quartz
must accept the table in its own split file and a table in a type other than Q8_0.

## 5. What quartz already has that maps onto `qwen4`

`quartz/arch/qwen35/` is already a hybrid GDN/full-attention engine for the same backbone:

- Gated DeltaNet: 48 recurrent layers, ssm conv 4, 16 K / 48 V heads, dim 128 — the Qwen4
  dense defaults are the same family (value head count differs in placeholder config only;
  read from GGUF, as `qz_hparams::load` already does).
- Full attention: flash9/9c kernels, GQA 24/4, head_dim 256, KV pages (64-position pages,
  34 subpages incl. MTP), ptab indirection.
- Attention output gate: `attn_gate` already in the tensor set, **sigmoid in both** —
  no change; the one activation change is the GDN output gate (silu → sigmoid, §3a).
- MTP drafter: nextn block + speculative sampling (Leviathan) over cross-card top-16;
  drafter switching (`stop` 4), trigger table, DSpine path as a model.
- Prefill: 2048-token chunked, batched GEMM/quant; prefix cache blobs; concurrent serving
  with parked sequences (seq_store supplies state copies).
- Vision: `qwen3vl` image support (Qwen4 vision is the same 27-depth/1152/merge-2 family —
  new `clip.projector_type` encoder, per `docs/adding-a-model.md`).
- MoE: inkling2's in-kernel router + grouped expert GEMVs/GEMMs and per-card expert banks —
  the base for phase 4, since the first file (35B-A3B) is MoE.

## 6. Feasibility on two MI50s (Q8_0, quartz's only format)

- **`qwen4` dense 27B — feasible.** ≈27 B params ≈ 28–29 GB of Q8_0 weights ≈ 14.5 GB/card
  at TP2, same class as Qwen3.8-27B which quartz already serves at 262k ctx. KV cost is the
  attention layers only, same shape as today. QSA adds a compressed-block KV side cache
  (2 rows per 4-token group — raw key | pooled key — at 1 KV head × 256, so ~67 MB/layer
  at 262k, and the MTP layer has one too): still noise. GR's four
  residual streams add ~40 KB f16 per parked sequence (vs ~48 MB/layer-seq GDN state that
  seq_store already parks) — noise for state, but they widen every prefill activation row
  4× and change the residual math everywhere (§8 phase 2).
- **`qwen4_moe` / Qwen4-Exp — split verdict, revised after #33626.** The open-weights
  member (Qwen3.8-Flash-Next, 177 B) stays out: ≈190 GB at Q8_0, ~3× the VRAM of two
  MI50s, and serving it needs CPU expert offload, a different engine class. But the
  **Qwen4-35B-A3B** (the first Qwen4 model, 40 layers, template already in llama.cpp)
  is a different animal: ~35 B total ≈ 37 GB Q8_0 ≈ 18.5 GB/card at TP2 — **fits on two
  MI50s**, the exact class inkling2 already serves (grouped expert GEMMs, shared expert,
  top-k router). PLE adds the n-gram table (`per_layer_token_embd`, ~20M entries) and a
  per-layer hashed-n-gram + conv state to the cache, which is the real new work.
  Plan: the engine is built qwen4exp-first — the MoE FFN is phase 4 and PLE phase 5 of
  §7 (dense is the trivial variant inside phase 4), not a later add-on.

## 7. Plan (`qwen4exp`, MoE-first; dense is the `n_expert == 0` path)

Follows the nine steps of `docs/adding-a-model.md`. Order is chosen so each phase is
A/B-checkable before the next.

**Phase 0 — watching brief (one blocker left).** The GGUF spec is merged (#33626, §4);
what remains is the weights themselves:
1. Qwen4 open weights (Qwen4-27B or the 35B-A3B; the 35B-A3B template in llama.cpp says
   release is close). Config.json settles §3 unknowns; a Q8_0 GGUF converted with the
   merged converter gives the dense path a file to A/B against.
2. A Q8_0 GGUF with the MTP block kept (unsloth or equivalent), later a DSpine-style drafter.
Meanwhile: the weight-independent work (oracle build, probing the on-disk Flash-Next
qwen4exp file, standalone GR/QSA kernels) is listed in PLAN_QWEN4_ENGINE.md. The probe
output on the first real file corrects any residual §4 mismatch in one run.

**Phase 1 — skeleton (`quartz/arch/qwen4/`).** Copy the qwen35 layout: prelude, namespace,
`qz_ctx`, `qz_qwen4_create`, `qz_archs[]` row, dialect class, README/docs rows. Hparams from
the GGUF (hparam keys and tensor names as merged in llama.cpp), memory preflight, TP slice
(new FFN width, gate, GR mixers; the slice callback pattern from `qwen35_tp.h` stands).
Tokenizer: same vocab as qwen35, but the pre is the new `qwen4` (qwen35 regexes +
tiktoken `ignore_merges`, §4) — add its `TOK_PRES[]` row and verify with llama.cpp's
`test-tokenizer-0`.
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
- **Per token**: 2 mixes + 2 combines per layer × ~40 layers — the small GEMV pairs ride
  the existing phase structure, no new synchronisation. `h_nextn` (the MTP catch-up
  input) changes shape and semantics: it is the **raw hc-wide residual *before* the final
  mixer** (`n_embd * hc` wide, un-normed — llama.cpp: "the MTP head reads the hc-wide
  residual, before the final mixer"), reshaped per stream inside the block where
  `nextn.hnorm` [n_embd, hc] applies the per-stream norm. Not the mixed, normed final
  hidden that qwen35's `A.h_nextn` carries — phase 2's state layout must widen it 4× and
  move the norm into the MTP block.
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
- maintain the compressed-block KV side cache (2 rows per 4-token block — raw key |
  pooled key — 1 KV head, 256 dim) in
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

**Phase 4 — MoE FFN (the 35B-A3B path; dense FFN is the trivial variant).** The first
real file is the MoE 35B-A3B, so the engine's FFN block is built for experts from the
start, with `n_expert == 0` as the plain-SwiGLU fallback that shares the same epilogues:
- router `ffn_gate_inp` → top-k softmax (`norm_topk_prob`), shared expert
  (`ffn_*_shexp`) always on, grouped expert GEMVs in the persistent decode kernel and
  grouped GEMMs in the chunked prefill — the pattern inkling2 already runs
  (`ink2_engine.h`/`ink2_prefill.h`); merged `ffn_gate_up_exps` pairs where the GGUF
  carries them (one read, two GEMMs, as llama.cpp's merged-pair tensors do).
- TP2 split of experts follows inkling2's (per-card expert banks; the router is
  replicated, the top-k gather crosses the link only when the chosen experts do).
- Memory: 35B-A3B ≈ 37 GB Q8_0 ≈ 18.5 GB/card at TP2, plus KV for the attention layers
  and the GR state — preflight against the real config's layer mix.
- Dense (`ffn_gate/up/down`, the #33626 path) rides the same block with one expert list
  and no router, so a Qwen4-27B dense, if it ships, needs no new engine work here.

**Phase 5 — PLE, if the 35B-A3B config carries it (the one genuinely new subsystem).**
The converter writes PLE only when `ple_layer_ids` is present (dense writes none);
until the 35B-A3B config.json lands this phase is provisional:
- `per_layer_token_embd`: the hashed n-gram table — on the 35B-A3B 160 M × 128, 21.8 GB
  at Q8_0, in its own split file (§4b); on Flash-Next ~320 M × 160, ≈ 54 GB (§4a). So **host-resident and mmap'd, never VRAM** (llama.cpp: lazy read +
  prefetch); the 16 rows per token are gathered on the CPU and uploaded (2560 values),
  then go through the `ple_{key,value}` projections; the `ple_{norm_key,norm_query,
  norm_conv}` norms and `ple_conv1d` dilated conv.
- Cache state: the hashed n-gram context and the conv state join the snapshot/park
  blobs per PLE layer; `ple_eos_token_id` / `ple_image_token_id` handling at message
  boundaries (the prefix cache's `restored` hook) — the same slot the GDN conv state
  already occupies, new contents.
- PLE adds into the **raw residual streams before the attention GR mix** (llama.cpp:
  `res_hc = build_ple(...)` sits ahead of `build_hc_mix`, and returns `hidden + gated +
  conv_out`), not into the mixed block input — wiring it at the mix output would
  double-count through the mix norm and break the `ple_norm_query` per-stream grouping.

**Phase 6 — MTP + drafter.** Reuse the qwen35 MTP machinery (nextn block, Leviathan
speculative sampling, drafter switch, trigger table) against the confirmed MTP layout.
The nextn block is a **full layer**, not an add-on: the loader runs the same
`load_block` with MTP flags — GR ×2, full attention **with the QSA indexer** (the
converter appends its compress ratio), the FFN (dense, or for MoE its **own expert bank**:
`ffn_gate_inp` + `ffn_down_exps` + `ffn_gate_up_exps` + its own shared expert, model-wide
`n_expert`), plus the six `nextn.*` head tensors — and its HC mixer
(`nextn.hc_head_{norm,down,up}`) with `nextn.hnorm` [n_embd, hc] replacing qwen35's
`nextn.shared_head_norm` (the QWEN4EXP tensor list drops NEXTN_SHARED_HEAD; quartz's
qwen35 MTP loads it — do not assume it exists). The head input is the raw hc-wide
residual (§7 phase 2's corrected `h_nextn`): `enorm(e)` repeated ×hc concatenated with
`hnorm(h)` per stream, projected per stream by `eh_proj`. Memory: the MTP block's own
expert bank ≈ 2.8 GB Q8_0 at Flash-Next scale — preflight must carry it. DSpine-style
drafters trained on Qwen3.8-27B hidden states will not transfer — GR changes the residual
stream; a Qwen4 drafter must be trained, or a fine-tune that keeps the MTP block used
as-is.

**Phase 7 — vision, dialect, polish.** mmproj encoder under its `clip.projector_type`
(expect a qwen4-family projector next to `qwen3vl`); the server dialect is **not** the
qwen35 one — #33626 ships a new Qwen4-35B-A3B jinja (media parts, tool calls, reasoning
blocks), so `dialects.py` gets its own class against that template, and the `qwen4`
tokenizer pre gets its `TOK_PRES[]` row (tiktoken `ignore_merges`, §4);
requirements/docs/README rows, bench graphs.

## 8. Risks and unknowns

- **Sizes are provisional until weights exist.** The GGUF spec is merged (§4) and the gate
  activations and MTP layout are pinned (§3a, phase 6); layer count, FFN/expert widths and
  the PLE table size still come from inference until a config.json ships.
- **QSA weights might not ship** in the release checkpoint (the XPU PR had none to test).
  If the checkpoint ships without indexer weights, `indexed_attention` layers run as plain
  full attention and phase 3 collapses to a side-cache-free simplification — cheaper for us.
- QSA's data-dependent selection is the one genuinely new runtime mechanism for quartz:
  it touches prefill, the persistent kernel, spec-verify, the prefix cache and parked
  sequences all at once. Phase 3 is the plan's critical path; everything else is plumbing
  sized like qwen35.
- Speculative decode under QSA: acceptance-rate measurement will tell whether the verify
  round's extra indices offset the win; the fallback (one token per step) already exists.
- Tokenizer: vocab qwen35-identical, pre `qwen4` with `ignore_merges` (§4) — tokapi's
  handling of `ignore_merges` is the one thing to test.

## 9. Sources

- PR: https://github.com/huggingface/transformers/pull/51678 (merged 2026-12-03, `e5f7ee3`)
- Configs read at merge: `src/transformers/models/qwen4/configuration_qwen4.py`,
  `.../qwen4_moe/configuration_qwen4_moe.py`; docs `model_doc/{qwen4,qwen4_moe,qwen4_exp}.md`
- llama.cpp tracking: https://github.com/ggml-org/llama.cpp/issues/31072 (+ linked
  analytics-zoo/vllm-xpu-kernels#22, optimum-intel#2173)
- Release status: Qwen4-Max (2026-11-16, closed), Qwen4-27B unreleased as of 2026-12-03;
  Qwen3.8-Flash-Next GGUFs (unsloth branch `qwen4exp/mtp`, official support in review)
