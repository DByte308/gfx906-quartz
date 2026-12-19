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
