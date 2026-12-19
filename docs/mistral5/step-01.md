# Step 01: skeleton, metadata, tensor check, tokenizer

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 1.
Depends on step 00 (branch `mistral5`).

## Brief

### Goal
`qz_create` on the NemoChonk GGUF reaches `quartz/arch/mistral5/`. It reads every hparam,
checks every tensor, and then stops with a clear "engine not implemented yet" error, without
loading any weights. The tokenizer for `tekken-num3` gives the same IDs as llama.cpp.

### Work in
The `mistral5` worktree only. Commits are local; never push.

**Shared changes first**, each in its own commit, each leaving every other arch unchanged:
1. `quartz/gguf.h`: `qz_type_name` knows `MXFP4` (PR #48 has this line).
2. `Makefile`: `-fno-strict-aliasing` for `quartz/arch/mistral5/` objects, the same rule qwen4
   has.
3. `quartz/tokapi.cpp`: a `TOK_PRES[]` row for `tekken-num3` (see "Tokenizer").

**Then the arch**, all new files under `quartz/arch/mistral5/`, namespace `m5`:
- `m5_prelude.h`: system and shared headers at global scope (pattern: `qwen4_prelude.h`).
- `m5_hparams.h`: reads the metadata into a struct; fills the per-layer layout from the arrays.
- `m5_model.cpp`: the `qz_ctx` subclass and the `qz_mistral5_create` forwarder.
- Registration: one declaration in `quartz/arch.h` and one row in `qz_archs[]` in
  `quartz/capi.cpp`: `{ "nemochonk", qz_mistral5_create }`.

### Reuse
- Structure: `quartz/arch/qwen4/qwen4_prelude.h`, `qwen4_hparams.h`, top of `qwen4_model.cpp`.
- The tensor check pattern: `quartz/arch/inkling2/ink2_hparams.h` (`g.shape(name, {dims}, type)`
  over every tensor, refuse unknown ones).
- Names and shapes: PR #48 `nc_hparams.h` (`refs/pr/48`), cross-checked against llama.cpp's
  `src/models/nemochonk.cpp` (`mxfp4-mi50/build/nemo/model/p0/llama/`). Where they disagree,
  the GGUF and llama.cpp win. Report every disagreement.
- Tokenizer regex: PR #48's `TEKKEN_NUM3_RE` in `quartz/tokapi.cpp`.

### Decisions already taken
- **Arch:** folder `mistral5`, namespace `m5`, registered for `general.architecture =
  nemochonk`.
- **Tensor check:** strict. Check the shape and type of every tensor; refuse any tensor we don't
  know, naming it. `blk.40` (MTP) is optional: if present, check it and record
  `has_mtp = true`; if absent, the file loads with MTP off.
- **Hparams to read and validate** (from the GGUF): block_count 41 (40 trunk + MTP),
  embedding 3,072, head_count 16, per-layer `head_count_kv` (1 on the 8 MQA layers, 0 on GDP),
  key/value length 256, per-layer `feed_forward_length` and `expert_feed_forward_length`,
  expert_count 512, used 10, shared 1, `expert_weights_scale` 3.16, `expert_weights_norm`,
  `expert_gating_func` 2, `moe_latent_size` 768, indexer heads 4 × 128 and top_k 2,048, both
  norm epsilons, `ssm.*` (conv 4, groups 24, state 128, dt rank 24, inner 1,536),
  `router_bias_space = score`, `hyper_connection.count` 3, `nextn_predict_layers` 1,
  rope base, vocab 262,144. A value we don't support is refused with its name and value.
  The derived layer map must equal `mxfp4-mi50/results/nemo/model/blocks.csv`: mixer and FFN
  kind per block.
- **Tokenizer: test, then decide.** Add PR #48's regex row. Compare against llama.cpp
  (`libllama.so` from the P0 CPU build, vocab only, via a small C++ or Python program) on:
  1. a mixed-script text (Latin, CJK, Arabic, digits of 1–7 length, code, spaces and newlines);
  2. the 32K corpus behind `mxfp4-mi50/data/nemo/route/32768/tokens.i32`, if its text is
     available. Otherwise use the README and docs of this repo concatenated.
  Pass means identical IDs and the 32K text tokenized in under 1 s. If it fails or is slow, stop
  and report: we then decide on an iterative splitter.
- **`generate`:** follows the contract in `quartz/capi.h`, but `qz_create` already refuses with
  "mistral5: engine not implemented (step 01)" after the checks, so no engine object exists.
  `info()` and `max_ctx()` are filled from the hparams.

### Gate (each check ≤ 5 min; whole step about 3 min of tests)
1. **Build:** `make -j16` builds. `nm` shows the qwen35, qwen4 and inkling2 symbols unchanged.
   The device code of the existing arch TUs is unchanged: same `hipcc --cuda-device-only -S`
   per function, as in `adding-a-model.md` (only host files changed).
2. **Real file:** `qz_create` on `~/Downloads/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`
   prints the hparams, the layer map (it equals `blocks.csv`), the tensor count with
   `has_mtp = true`, and then the not-implemented error. It reads no weight data: it must
   finish in a few seconds.
3. **Refusals:** a tiny synthetic GGUF (gguf-py from the llama.cpp tree), with arch `nemochonk`,
   built three times: one tensor with a wrong shape, one unknown tensor, one unsupported hparam.
   Each must be refused, naming the culprit.
4. **Tokenizer:** the comparison above.

### Out of scope
Weights, the TP slicing, the memory check, the GPU (no kernel launches), the server dialect,
the chat template, MTP.

### Report back (append below)
The commits (shared ones first), the gate output with timings, every disagreement between
PR #48, llama.cpp and the GGUF, and the tokenizer result. If the tokenizer fails, report the
first differing token and stop.

## Report

_(Codex appends here.)_

### 2026-12-19 — Step 01 passed

Local `mistral5` merged `main` at `4439663` in `452d9c8`. All comparisons use
that merge as the baseline. Commits in order of application follow.

| Commit | Change |
|---|---|
| `6a61ae1` | Name MXFP4 in GGUF tensor diagnostics |
| `81b7d87` | Apply `-fno-strict-aliasing` to Mistral5 objects only |
| `595b004` | Register PR #48's `tekken-num3` regex after checking token IDs |
| `39c5a41` | Register `nemochonk`, validate the header and tensor map, and stop before engine creation |

#### Build and existing architectures

| Check | Wall time | Result |
|---|---:|---|
| `make -j16` | 92.660 s | PASS, `libquartz.so` exports `qz_mistral5_create` |
| `nm` comparison | 0.699 s | PASS, same names and types for the three existing create functions, 1,215 matching architecture-related dynamic symbols and unchanged external definitions across seven existing architecture objects |
| `hipcc --cuda-device-only -S` for gfx906 | 78.215 s + 1.127 s comparison | PASS, all 556 function bodies byte-identical, including labels and comments |

The baseline build took 92.216 s and its device assembly took 78.556 s.
The first whole-file comparison flagged a different compiler-generated
`__hip_cuid_*` object name. Normalizing only that identifier made all seven
files identical. The per-function comparison needed no normalization.
Inkling2 contributed 136 functions, Qwen3.8 135 and Qwen4 285.
The existing make commands also matched before and after the new object rule.

#### Real GGUF

`qz_create` returned null in **0.123103 s** (0.226 s including library load).
The existing dispatcher enumerated HIP devices with `QZ_LINK=host`. No kernel
launched and no weights were loaded. A separate file-position probe took
0.270 s. Both GGUF opens closed at logical offset 19,248,407, before the
first tensor at 19,248,416.

```text
mistral5: Nano Official blocks=41 nextn=1 context=1048576 embedding=3072 vocab=262144 streams=3
mistral5: heads=16 key=256 value=256 rope_base=10000 rms_eps=1e-05 ln_eps=1e-06 indexer=4x128 top_k=2048
mistral5: ssm conv=4 groups=24 state=128 dt_rank=24 inner=1536 decay_min=0
mistral5: experts=512 used=10 shared=1 scale=3.16 norm=1 gating=2 latent=768 bias=score
mistral5: checked 1075 tensors, has_mtp = true
mistral5: engine not implemented (step 01)
PASS qz_create 0.123103 s, 41/41 blocks match blocks.csv, null context
```

Compared every printed block number, role, mixer and FFN with `blocks.csv`.
The trunk has 32 GDP and eight MQA blocks. MQA occurs at 3, 7, 12, 17, 22,
27, 32 and 36. Dense FFNs occur at 0, 1, 38 and 39. Blocks 2, 6, 11, 16,
21, 26, 31 and 35 omit the FFN. The other 28 use MoE. Block 40 is MQA/MoE.
The file contains 612 F32, 405 Q8_0 and 58 MXFP4 tensors.

#### Refusals and the optional block

P0's gguf-py wrote small header-only fixtures with the real tensor descriptors.
All eight cases passed in 0.179 s total. The first call includes device selection.

```text
PASS shape 0.024182 s quartz: tensor blk.3.ffn_up_exps.weight is MXFP4 [800, 4096, 512, 1], expected [768, 4096, 512] MXFP4
PASS unknown 0.001819 s mistral5: unknown tensor blk.3.unexpected.weight
PASS hparam 0.000271 s mistral5: nemochonk.ssm.time_step_rank is 23, expected 24
PASS type 0.001786 s quartz: tensor blk.3.ffn_down_exps.weight is Q8_0 [4096, 768, 512, 1], expected [4096, 768, 512] MXFP4
PASS array 0.000277 s mistral5: nemochonk.attention.head_count_kv[3] is 0, expected 1
PASS partial-mtp 0.001807 s mistral5: missing tensor blk.40.nextn.enorm.weight
PASS no-mtp 0.001771 s mistral5: checked 1048 tensors, has_mtp = false
PASS trunk 0.001790 s mistral5: checked 1048 tensors, has_mtp = false
```

Both complete trunk-only fixtures reached the intended step 01 stop. One
retained 41 metadata entries and the other declared 40 blocks and zero NextN
layers. Both matched all 40 trunk rows. A direct stub check (0.026 s) verified
`info`, `max_ctx`, argument-check order, return code and failure statistics.

#### Tokenizer decision

**Keep the regex.** Compared the built library against P0's CPU `libllama.so`
at `574eca8` with `vocab_only=true`, no added or parsed special tokens, and
separate Unicode implementations. The mixed input covered Latin, CJK, Arabic,
digit runs of lengths 1–7, code, tabs, spaces and newlines.

| Text | Matched IDs | llama.cpp | Quartz |
|---|---:|---:|---:|
| Mixed, 182 bytes | 62/62 | 0.000581 s | 0.001096 s |
| Full `data/nemo/route/32768/prompt.txt`, 97,678 bytes | 28,359/28,359 | 0.030247 s | 0.085903 s |

The final probe took 1.129 s including both vocabulary loads. The earlier
isolated tokenizer check also passed (0.086870 s for the corpus). The lab's
`trace.py` restricted its vocabulary to the first 8,192 rows, prepended two
IDs and truncated the sequence. The full vocabulary gives 28,359 IDs for the
same text on both sides. No splitter was added.

#### Source cross-check

- PR #48's `nc_hparams.h` and tokenizer row are identical at `576d6fd` and
  local `refs/pr/48` (`8fa8013`). The tensor names and dimensions used by
  PR #48 agree with the GGUF and llama.cpp's `src/models/nemochonk.cpp`.
  The PR binds tensors in `nc_engine.h` and lacks a complete schema check.
- PR #48 takes the head width from the key length and omits separate checks
  for value length, SSM time-step rank, expert gating function and RoPE base.
  The GGUF gives 256, 24, 2 (sigmoid) and 10,000 respectively. The PR defaults
  missing values and accepts scalar or short layer arrays. This probe checks
  the complete arrays and supported values. The file omits `ssm.decay_min`,
  which defaults to zero in both implementations. Both vocabulary counts agree.
- llama.cpp accepts either `score` or `logit` router bias. PR #48 maps any
  non-`logit` value to score space. The file and this probe use `score`.
- PR #48 permits missing draft indexer tensors. llama.cpp requires them
  for a loaded draft, and both allow an absent draft `ffn_pre_exp_norm`.
  The GGUF has all 27 draft tensors. Under the strict whole-block rule the
  probe requires all 27 if any appear. Here `has_mtp` means the block is
  present. PR #48's runtime `has_mtp()` also tests TP4 and execution support.
- PR #48's BF16 embedding path and element-based dense column maps differ
  from this GGUF's Q8_0 storage and the loader's 32-element block units.
  The probe checks the stored types only. It does no slicing or conversion.
- llama.cpp enables whole-piece lookup before BPE merges for `tekken-num3`.
  Quartz uses its existing BPE path. The two required inputs showed no ID
  differences. PR #48 also adds plain `tekken` as a fallback, while this
  GGUF explicitly declares `tekken-num3`. Only that row was added.
