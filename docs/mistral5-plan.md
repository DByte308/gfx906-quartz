# Mistral5 (NemoChonk Nano 95B A7B): build plan

Status: **stages 0–9 done, phases A–D closed; on `main`.** The engine is
`quartz/arch/mistral5/`, documented for users in [mistral5.md](mistral5.md). MTP is on by default
(805,888 positions; 1,048,576 with `QZ_M5_MTP=0`). Work now is speed (ISA rounds, see the log) and
the stage 10 items. Since 2026-12-21, decode follows Qwen4's correctness contract (below).
Built on `main` from scratch, one stage at a time. Each stage ended with a decision written here,
a gate that passed, and a commit.

Sources:
- **PR #48** (`refs/pr/48`, `576d6fd`): the guide to the model and to TP4. We read it; we do not
  copy it wholesale.
- **`mxfp4-mi50/SYNC.md`**: the kernels and memory results we build with (Low2 MXFP4, MMVQ/MMQ
  dispatch by expert load, native Q8_0 dense, TP2 memory layout, TP2 MTP).
- **`qwen4`** (`quartz/arch/qwen4/`): the structure to follow (files, `qz_ctx` hooks, page pool,
  prefix cache, batching).

## Roles

- **Codex** (the mxfp4-mi50 session) implements each step and produces the llama.cpp reference
  (SYNC P0).
- **Claude** writes a scoped brief for each step, after it has asked the maintainer about every
  open choice. Claude keeps this plan, the decision log and the model docs up to date.
- **Maintainer** takes each decision. No step starts before its brief has been agreed.

Briefs live in `docs/mistral5/step-NN.md`, one per step. Codex works in a separate git worktree
on branch `mistral5` off `main` and appends its report (results, numbers, commit) to the step's
file. Each step's brief states: the goal, the files it may touch, what it reuses (PR #48 lines, lab
patch, SYNC kernel), the decisions already made, the gate (the test, the reference and the
pass criterion), what is out of scope, and what to report back.

## The model, as the GGUF has it

- File: sh0wie `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP`, `general.architecture = nemochonk`.
- 40 trunk blocks + MTP at `blk.40`. Mixers: **32 GDP** (recurrent), **8 MQA** at
  3, 7, 12, 17, 22, 27, 32, 36. FFN: **28 MoE** (512 experts, top 10, plus shared expert),
  dense at 0, 1, 38, 39, none at 2, 6, 11, 16, 21, 26, 31, 35 (`mxfp4-mi50/results/nemo/model/blocks.csv`).
- MQA: 16 Q heads, 1 KV head, head dim 256. Indexer: 4 heads × 128, top 2,048, dense below 2,048.
- Dense weights Q8_0, experts MXFP4 (E8M0 61..126), no vision tensors.
- Cache per position per card at TP2, FP16, with MTP: 9 KiB K/V + 2.25 KiB index = 11.25 KiB.

The older `mistral5` fixture (44 blocks, first MoE at 5) is obsolete; `nemochonk-kv-split.md`
still describes it.

## Targets to beat (lab, TP2, 110 W per MI50)

| Measure | Lab result | Lab build |
|---|---:|---|
| Prefill 2,048 / 4,096 / 54,588 | 1,289 / 1,199 / 723 tok/s (**ours: 2,236 / 2,126 / 1,882**, ISA round 3) | P0 final (`p0-final.patch`) |
| Decode short code prompt, MTP off / 1 draft | 65.7 / 77.1 steps/s (**ours: 81.3 / 104.3**, step 07b) | P0 final |
| Decode at 54K cached, MTP off / 1 draft | 37.0 / 48.5 steps/s (**ours: 45.0 / 59.8**, step 07b) | P0 final |
| Weights per card | 24.58 GiB (+1.5 GiB pinned host embeddings) | native Q8_0 |
| Max positions, MTP off / on | 622,592 / 536,576 (499,712 recommended) | native / P0 final |
| Routed layer, isolated | 187K layer tok/s at 32K | SYNC route bench |

## Phases

General checks run only at the end of a phase (see the test rules).

| Phase | Stages | Done when |
|---|---|---|
| A: correct model | 0–3 | R1 agrees with R0 on the fixed prompt set |
| B: fast prefill and decode | 4–5 | fast paths bitwise = R1, at or above the lab targets |
| C: memory and MTP | 6–7 | prefix cache, sequence store, capacity, MTP all pass |
| D: server and TP4 | 8–9 | chat/tool round trip; TP4 differs from TP2 only at near-ties |

## How every stage runs

1. **Read** the PR #48 piece, the lab patch and the SYNC numbers for that stage.
2. **Decide** with options and a short measurement; write the decision in the log below.
3. **Implement** in `quartz/arch/mistral5/` only. Shared-code changes go first, in their own
   commit/PR, with every other arch bit-identical (`docs/prs.md`).
4. **Gate:** short, decisive tests (rules below). Correctness before speed. A failing gate is
   fixed before the next stage.
5. **Record** numbers and the commit here.

## Git

Everything stays local: commits on local branches only. **No `git push`, no PRs, no remote
branches**, for Claude and Codex alike.

## Cross-card exchange rule (from step 03d)

Publish a partial only after its producer has finished. Keep that generation of the source
buffer live until every peer has signalled completion of its last read. Neither a copy
submission nor the local rank's own completion releases the source for reuse. (R1's first
exchange broke this: card 0 overwrote its mixer partial before card 1 had read it.)

## Test rules

- **5 minutes at most per test, in the worst case**, including build-free startup and model load.
  A test that could run longer is cut down before it runs.
- **Scoped to the step.** A test checks what the step changed and nothing else: the kernel, the
  layer or the path it touched, on the smallest input that exercises it (one layer, one chunk,
  the boundary rows). It names the question it answers and gives a pass/fail or one number.
- **No general checks inside a step.** Full-model sweeps, all-prompt A/Bs, capacity limits and
  audits across every depth run **only at the end of a phase**, and are themselves short: the
  same 5-minute cap, a small fixed prompt set.
- Rare bugs are amplified until they fail every time, not chased with long repeated runs.
- Each brief states its test, its expected duration and its pass criterion.

Correctness ladder, used by every gate:
- **R0 llama.cpp** (CPU, `574eca8`, from SYNC P0): layer readouts, router IDs, logits on fixed
  token IDs. Numerical agreement, first divergence only at near-ties.
- **R1 our reference path** (`m5_ref.h`, like `qwen4_ref.h`): slow, simple, same arithmetic order
  as the fast path. Fast kernels must match it **bitwise**. R1 is validated against llama.cpp in
  two ways (decided after step 03b):
  - **Block replay, exact:** each block, fed R1's own inputs, is recomputed with llama.cpp's CPU
    primitives in llama.cpp's graph order, with only the TP2 split contractions emulated (two
    halves summed card 0 + card 1). The output must be bit-identical to R1's.
  - **Order follows speed:** the summation order of each contraction is chosen by its fast
    kernel (the fastest on gfx906: SYNC's lane trees for decode, ordered MMQ for prefill). R1 then
    adopts that order for that operation, and the replay emulates it. R1 copies llama.cpp's CPU
    order only until a fast kernel replaces it. Where batch-size invariance matters, the
    order must not depend on the row count (ordered MMQ); each such choice is logged with its
    cost.
  - **End to end, exact (decided after step 03c):** R1's logits equal, bit for bit, an
    independent llama.cpp CPU run from the token IDs with the same TP2 split sums. The comparison
    with R0 (single-device llama.cpp) is reported, with a sanity floor of median logit cosine
    ≥ 0.9998. Argmax against R0 is no longer gated: on the 2,046-token prompt the split-sum
    rounding alone flips two decisions (gaps 0.24 and 0.40), and the CPU TP2 run flips the same
    two.
  - Earlier rule, kept for the record: same argmax as R0 except where the R0 top-2 gap < 0.1, and
    median logit cosine ≥ 0.9998. A TP2 engine cannot reach the earlier 0.99995: the split sums change
    rounding at block 0 (≈1e−6), and 40 layers and router flips amplify it (step 03b: 0.99985,
    53/53 argmax, 2,481/2,520 router picks equal).
- **Contract change (2026-12-21, maintainer): Qwen4's contract.** Decode no longer has to equal llama.cpp's CPU arithmetic. Still bit-exact: MTP on = off (verify row = decode step), host = P2P, run-to-run, keyed sampling with and without drafts, prefix-cache resume = recompute, batch = solo; no order may depend on the row count, the grid size or arrival order. Allowed: any fixed reduction order, FP32 sums, FP16 dot products in attention and the indexer, online softmax with hardware exp, split attention with a fixed combine. R1 adopts order-only changes and stays bit-exact there; precision changes get per-tap error bounds. The proof of quality is a teacher-forced gate against the frozen `4bfa5e4` build (bit-equal to llama.cpp CPU with TP2 split sums) at 2K / 16K / 54K: mean KL ≤ 1e-3, p99 ≤ 1e-2, top-1 ≥ 99%, perplexity within 0.2%, indexer top-2,048 overlap ≥ 99.5%. The rules above describe the arithmetic up to `4bfa5e4`. Brief: [isa-round6.md](mistral5/isa-round6.md)
- **R2 lab ordered library** (`native-ordered`, `mtp`): performance targets only. Not a bitwise
  reference, because our embeddings follow llama.cpp (Q8_0 → FP32) and the lab's use BF16.

P0 baseline (lab vs llama.cpp, `mxfp4-mi50/results/nemo/model/p0/`): 60 of 62 argmax IDs agree
(misses at the 2,046/2,047 boundary), median logit cosine 0.999840, worst 0.914986. The first
drift is the BF16 embedding staging; FP32 dequantization reproduces llama.cpp to 4.6e−7.

Known open issue from the lab: the synthetic last-slot test has a historical discrepancy that
is still unexplained (`mxfp4-mi50/results/nemo/model/p0/README.md`). Stage 6's capacity gate
must check the last slot, and not inherit it.

## Files (following qwen4)

| File | Role | qwen4 counterpart |
|---|---|---|
| `m5_prelude.h` | system and shared includes at global scope | `qwen4_prelude.h` |
| `m5_hparams.h` | metadata + full tensor shape/type check, refuse unknown tensors | `qwen4_hparams.h` |
| `m5_tp.h` | TP slice specs for `QZ_NC` = 2 and 4 | `qwen4_tp.h` |
| `m5_preflight.h` | per-card need from GGUF + context, largest `--max-ctx` that fits | `qwen4_preflight.h` |
| `m5_mxfp4.h` | Low2 MXFP4 layout, MMVQ and ordered MMQ, dispatch by expert load | — (SYNC kernels) |
| `m5_gemm.h` | native Q8_0 dense GEMV + prefill GEMM | `qwen4_gemm.h` |
| `m5_ref.h`, `m5_ref_kernels.h` | R1 reference forward | `qwen4_ref*.h` |
| `m5_gdp.h` | GDP recurrent chunk scan and step | GDN parts of prefill/cycle |
| `m5_dsa.h` | MQA + indexer, tiled scores, deterministic top-k | `qwen4_qsa.h` |
| `m5_engine.h` | buffers, KV page pool, state blobs | `qwen4_engine.h` |
| `m5_prefill.h` | chunked prefill | `qwen4_prefill.h` |
| `m5_cycle.h` | decode: persistent megakernel per card | `qwen4_cycle.h` |
| `m5_nextn.h`, `m5_mtp.h`, `m5_mtp_check.h` | NextN draft, 2–4 row verify (persistent), rollback, its check mode (planned as one `m5_verify.h`) | `qwen4_cycle.h` MTP + `q4_verify`, `qwen4_verify_graph.h` |
| `m5_decode_gemv.h` | decode GEMV/MMVQ (SYNC Low2, Q8) used by the megakernel | parts of `qwen4_cycle.h` |
| `m5_xchg.h` | TP2 inboxes, writes only | parts of `qwen4_cycle.h` / `qwen4_prefill.h` |
| `m5_workspace.h` | the shared workspace arena (step 06a) | — (in `qwen4_engine.h`) |
| `m5_session.h` | seq_store / prefix cache hooks and blobs (step 06b) | — (in `qwen4_model.cpp`, `qwen4_prelude.h`) |
| `m5_batch.h` | continuous batching (later) | `qwen4_batch.h` |
| `m5_model.cpp` | `qz_ctx`: generate, prefix cache, seq store, scheduler hooks | `qwen4_model.cpp` |

## Stages

### 0. Ground truth and harness
- Collect from SYNC P0: llama.cpp reference dumps for a fixed prompt set (short QA, 2,048, 4,096,
  crossing 2,048 for sparse, one long prompt).
- Activation **settled**: llama.cpp computes `relu(16·tanh(x/16))²` (`build_relu_clamp`,
  `relu_clamp = 16`), the same as PR #48's `(16·tanh(relu(x)/16))²`. The fixture was wrong.
- Test script skeleton under `tests/` (greedy IDs + logit hash + readouts), runs in ~1 min.
- **Gate:** reference files exist and are reproducible.

### 1. Skeleton and loading metadata
- Directory, namespace, registration (`arch.h`, `capi.cpp`), `m5_hparams.h` with a shape check over
  every tensor (Inkling style), tokenizer `pre` row if new (checked against llama.cpp ids).
- `info()`, `max_ctx()`, `generate()` returning a clear "not implemented" through the contract.
- **Gate:** loads the GGUF header, refuses a wrong file; all other archs build unchanged.

### 2. Weights, TP2 slicing, memory ledger
- Dense Q8_0 kept **native** (no FP16 expansion), sliced on 32-column block boundaries.
- Experts MXFP4 in **Low2** (one copy for MMVQ and MMQ, `0x33` padding), each expert split across
  cards (TP), as SYNC recommends for now.
- Embeddings stay packed as Q8_0; the looked-up row is dequantized to FP32 (as llama.cpp).
  Still open: keep the table in pinned host memory or in VRAM.
- Preflight from the GGUF; ledger printed by `mem.h`.
- **Gate:** every sliced tensor round-trips byte for byte to the GGUF; ledger within 1% of
  `tp2_memory.py`; ≤ 24.6 GiB weights per card.

### 3. Reference forward (R1)
- One token at a time and one chunk, simple kernels, fixed order: GDP, MQA + indexer, MoE, head.
- **Gate:** per-layer readouts and logits agree with llama.cpp (R0); greedy continuation matches
  except at near-ties. This is the correctness anchor for everything after.

### 4. Prefill
Steps: **04a** engine skeleton (R1 kernels behind the real `qz_ctx`, chunked driver) → **04b**
dense GEMM → **04c** GDP chunk scan → **04d** MQA + indexer → **04e** MoE → **04f** exchange.
Each fast kernel is gated bitwise against R1 running the same order (R1 adopts the fast
kernel's order; the CPU replay emulates it).
Sub-stages, each gated bitwise against R1:
1. Dense GEMM: native Q8_0, **int8 `pf_gemm` class** (Claude, autonomous): llama.cpp itself
   quantizes activations to Q8_0 for Q8_0 weights (step 03a), so int8 GEMM keeps llama.cpp's
   semantics; FP16 staging would not. Its quantizer must round like R1 (FP16 scale, RNE with the
   original max). The accumulation order is the GEMM's own; R1 adopts it.
2. GDP chunk scan (2,048 rows).
3. MQA + indexer: score tiles sized to the visible prefix (no `M_MAX × capacity` scratch),
   **deterministic top-k** as the only path: P0's radix select (four byte histograms on the
   signed-float key, strict winners then ties, both by ascending position; 115 → 34 µs at 4,096
   keys, byte-exact vs a CPU order statistic, `mxfp4-mi50/nemo/p0/select.hip`).
4. MoE: GPU sort, quantize latent once, dispatch MMVQ/MMQ by per-expert load (thresholds retuned
   for TP2 shapes), ordered MMQ for batch invariance, fused activation + down packing.
5. TP exchange on the GPU, no host waits. P0: duplex FP32 P2P with two alternating inboxes for
   small sums and event barriers for large copies took 2,048-row prefill from 1,142 to
   1,293 tok/s, with identical logits and state.
- **Gate:** bitwise vs R1; ≥ 1,289 tok/s at 2,048; separate measure of an MoE batch > 2,048.

### 5. Decode
- **Structure as the other models:** one persistent megakernel per card per token, phases
  separated by grid barriers (`qwen4_cycle.h`, `qwen35_cycle.hip`). HIP graphs only where a round
  is many small launches on few rows: wide verify (stage 7, as qwen4's `v8_graph`/`w_graph`).
  Prefill stays direct launches per chunk, as `qwen4_prefill.h`. The lab's graph-replay decode
  (65.7 / 77.1 steps/s) is the bar the megakernel must reach.
- Single-token MoE dispatch by router rank (SYNC: 107 µs/layer vs 142 µs individual).
- GPU-side all-reduce, fused with residual + norm where the order allows. P0 on a short code
  prompt: host 50.4 → duplex P2P 63.0 → fused single-row 63.6 → graph replay **65.7 steps/s**.
- **Gate:** greedy IDs = R1 over 64+ steps incl. crossing 2,048; ≥ 65 steps/s short mix.

### 6. Memory: KV pages, prefix cache, sequence store
- K/V and index keys in the `seq_store` page pool (64-row pages), as qwen4.
- Prefix cache blobs: GDP recurrent state + conv history (+ MTP hidden).
- Workspace reuse (one shared allocation for serial stages, as the lab did).
- MTP cache allocated only when MTP is loaded.
- **Gate:** repeated prompt restores with identical logits and cached-row counts; capacity
  ≥ 622K positions MTP off; parked conversation resumes bit-identical.

### 7. MTP (blk.40)
- 1 draft per round as default (lab winner), 2–4 verify rows sharing dequantized weights,
  exact rollback of recurrent state and conv history.
- **Decided (maintainer):** llama.cpp's NextN input. llama.cpp RMS-normalizes the final hidden (`hnorm`) and starts from
  a zero state; the lab shifts KV positions and reads the raw HC output. Teacher-forced proposal
  agreement: 43/58 llama.cpp vs 40/58 lab. Decide at this stage.
- **Gate:** output IDs identical to MTP off; ≥ 77 steps/s short mix (P0 graph + depth 1);
  capacity ≥ 536K.

### 8. Server
- Dialect: `[THINK]`, `[TOOL_CALLS]`, role normalisation (from PR #48, reviewed piece by piece).
- **Gate:** chat, reasoning and tool-call round trip through `quartz_server.py`.

### 9. TP4
- `m5_tp.h` for `QZ_NC=4`, using PR #48 as the guide; two-hop sums (`docs/architecture.md`).
- **Gate:** `make tp4` builds; greedy differs from TP2 only at near-ties.

### 10. After a working model (each its own decision)
- Continuous batching on the step loop (batching plan, qwen4 first).
- KV split across cards: K/V done (`nemochonk-kv-split.md` step 3), index keys open. Q8_0 cache as opt-in.
- Expert placement: TP vs EP vs hybrid (SYNC P1).
- Vision: the Pixtral encoder runs on the two cards inside the prompt workspace, weights streamed from host RAM (`m5_vision.h`); the CPU encoder (`make mtmd`, `QZ_IMG_CPU=1`) is the fallback.
- MTP depth scheduler (SYNC P2).

## Open decisions

2. ~~Decode engine~~ decided: persistent megakernel (as qwen4); graphs for wide verify only.
3. ~~Embedding table location~~ decided: pinned host, one copy.
4. ~~MTP NextN input semantics~~ decided (stage 7): llama.cpp's, the RMS-normalized final hidden with a zero start state.

## Decision log

| Date | Stage | Decision | Evidence | Commit |
|---|---|---|---|---|
| 2026-12-21 | all | Qwen4's correctness contract replaces "= llama.cpp CPU": mode invariance stays bit-exact, arithmetic may change, quality gated by KL/top-1/perplexity/indexer overlap against the frozen `4bfa5e4` build | maintainer; 16K profile and Qwen4 ISA comparison | — |
| 2026-12-19 | all | Codex implements, Claude writes briefs and docs; briefs in `docs/mistral5/step-NN.md` | maintainer | — |
| 2026-12-19 | 1 | `quartz/arch/mistral5/`, namespace `m5`, registered for `general.architecture = nemochonk` | maintainer | — |
| 2026-12-19 | all | Work in a separate worktree on branch `mistral5` off `main` | maintainer | — |
| 2026-12-19 | 0 | Briefs wait for the SYNC P0 llama.cpp reference | maintainer | — |
| 2026-12-19 | 0 | Activation is `relu(16·tanh(x/16))²` | llama.cpp `build_relu_clamp` | — |
| 2026-12-19 | 2 | Embeddings packed Q8_0, row dequantized to FP32 | P0: matches llama.cpp to 4.6e−7 | — |
| 2026-12-19 | all | Gates: fast = R1 bitwise, R1 ≈ R0 (argmax except near-ties, cosine floor); lab = perf targets | maintainer | — |
| 2026-12-19 | all | Four phases A–D; general checks only at phase end | maintainer | — |
| 2026-12-19 | all | Tests ≤ 5 min worst case, scoped to the step | maintainer | — |
| 2026-12-19 | 0 | R0 prompt set = P0's (qa0, qa1, code, boundary 2,046–2,050) | maintainer | — |
| 2026-12-19 | 0 | Strict tolerance: median logit cosine ≥ 0.99995; argmax equal except R0 top-2 gap < 0.1 | maintainer | — |
| 2026-12-19 | 1 | Tokenizer: PR #48 regex row, kept only if IDs equal llama.cpp and 32K text < 1 s; else iterative splitter | maintainer | — |
| 2026-12-19 | 1 | Strict tensor check, refuse unknown tensors; `blk.40` optional (MTP off without it) | maintainer | — |
| 2026-12-19 | 0 | **Step 00 passed**: R0 set (3,616 files) + `r0_compare.py`; self 62/62, lab fails as expected at `attn_norm-0`; 4 s total | step-00 report | `6f1dd74` (mistral5) |
| 2026-12-19 | 2 | Embeddings: Q8_0 in pinned host memory, one copy for both cards (~0.84 GiB/card VRAM saved) | Claude (autonomous) | — |
| 2026-12-19 | 2 | MXFP4 loader: payload + E8M0 planes, compact stride, Low2 remap, `0x33` padding (shared change first) | SYNC | — |
| 2026-12-19 | 2 | `blk.40` loaded only with `QZ_M5_MTP=1` until stage 7 | Claude (autonomous) | — |
| 2026-12-19 | all | ~~GPU tests stop `nemochonk-hold` and restore it after~~ superseded below | lab practice | — |
| 2026-12-19 | 1 | **Step 01 passed**: 1,075 tensors checked, layer map = `blocks.csv`, 8/8 refusals, 556 device functions of other archs identical, tokenizer 28,359/28,359 IDs in 0.09 s (regex kept). Watch: llama.cpp does whole-piece lookup before BPE for `tekken-num3`, which we don't; no difference seen yet | step-01 report | `39c5a41` (mistral5) |
| 2026-12-19 | 2 | Follow PR #48: `ssm_norm` split with its GDP heads (768/card); `ffn_latent_up` split by contraction (384 cols/card), its partial summed in the same reduction as the shared expert. Saves 33.56 MiB/card | Claude (autonomous), step-02 report `acfc2ad` | — |
| 2026-12-19 | 2 | **Step 02 passed**: 24.5806 GiB weights/card (= lab native), embeddings 0.80 GiB in host once; TP2 load 20.5 s; round trip 4.08 GB, 0 differences; qwen4 ledger + 578 device functions unchanged. Preflight counts weights + cache only (752,025 positions max): workspaces come in phase B | step-02 report | `fbdcbaa`, `9b0f1b4`, `2474fd3` (mistral5) |
| 2026-12-19 | 3a | **Step 03a passed**: blocks 0–2, 36/36 readouts ≥ 0.9999978 vs R0, `attn_norm-0` byte-identical, cards and reruns byte-identical, 267 tok/s. R1 follows llama.cpp CPU order (Q8 activations × Q8_0 weights, FMA trees) | step-03a report | `f9fc510` (mistral5) |
| 2026-12-19 | 4.1 | Note for the int8-vs-FP16 prefill decision: the reference (llama.cpp CPU) multiplies Q8_0 weights with Q8-quantized activations, so int8 `pf_gemm` matches its arithmetic class | step-03a | — |
| 2026-12-19 | 3b | Step 03b: kernels bit-exact vs llama.cpp CPU, logits 0.99985 (53/53 argmax) — drift from TP2 split sums, not a bug. **R1 gate = per-block replay bit-exact (TP2 split emulated) + argmax except near-ties + median cosine ≥ 0.9998** (replaces 0.99995) | maintainer | `5c58c1d` (mistral5) |
| 2026-12-19 | 3b2 | **Step 03b2 passed**: block replay 360/360 blocks + 9/9 heads bit-identical (13 s); deliberate split error caught (2,291 values at block 0); `--gate tp2` 53/53, median 0.9998826. Replay found and fixed scalar rounding in R1's sigmoid, decay and tanh | step-03b2 report | `0174905`, `cd331b9` (mistral5) |
| 2026-12-19 | B | No speed sacrificed for exactness: fast kernels choose their order, R1 and the replay follow it | maintainer question, Claude | — |
| 2026-12-19 | 3c | Step 03c: sparse path exact (720 blocks, 18 heads replay; 99.9817% indexer overlap; deterministic). R0 argmax 59/62: the 2,046/2,047 misses are reproduced bit for bit by CPU TP2 from token IDs. **End-to-end gate = R1 bitwise = llama.cpp CPU with TP2 sums; R0 reported, floor 0.9998** | maintainer | `8c8c7cb`, `4583eb6` (mistral5) |
| 2026-12-19 | 3d | Find the cause of the old R1 exchange's intermittent card disagreement before phase B (short amplified test) | maintainer | — |
| 2026-12-19 | 3d | **Phase A closed.** CPU TP2 from token IDs = R1 bit for bit: 16,252,928 logits, 62/62 argmax; R0 median 0.9998538. Race = premature buffer reuse (card 0 overwrote its mixer partial before card 1 read it), reproduced 6/6, fixed exchange 0/6; rule written above | step-03d report | `1855171`, `5e1218d` (mistral5) |
| 2026-12-19 | 4b | Dense prefill GEMM is int8 (`pf_gemm` class), quantizer rounding as R1 | Claude (autonomous): keeps llama.cpp semantics | — |
| 2026-12-19 | 4a | **Step 04a passed**: greedy through the C API = R1 (53/53), 7-row chunks bit-identical (1,092 taps), contract incl. aborts, ledger named; 5,664 MiB free/card at 65,536 (lab native 5,796). `m5_order.h` has 20 entries, all llama.cpp CPU. Note: without `--max-ctx` the preflight takes the largest fit; set a default in stage 6 | step-04a report | `bfdd937`, `391c4b6` (mistral5) |
| 2026-12-19 | all | Order changes follow speed freely; **precision changes** (e.g. FP16 operands where llama.cpp uses FP32) are proposals with measured speed and drift, decided by the maintainer | Claude (autonomous), from PR #48's FP16 WY scan | — |
| 2026-12-19 | 4b | **Step 04b passed**: dense prefill on shared `pf_gemm`/`pf_gemm_sm` and qwen4's `p4_gemm` tiles, chosen per shape by measurement; order `block32_fma` (exact int32 per block, one FP32 FMA per block, ascending K, independent of token count) adopted by R1 and both CPU tools; all bit-exact (5,505,024 logits); dense now 0.4% of chunk time; prefill 9.7 → 14.6 tok/s (rest still R1) | step-04b report | `4a49857`, `5bfe4b6` (mistral5) |
| 2026-12-19 | 4e | Prefill MoE uses ordered MMQ for every expert load (chunk invariance; SYNC: no slower at 4,096); mixed MMVQ/MMQ only for decode | Claude (autonomous) | — |
| 2026-12-19 | 4c | **Step 04c passed (gate corrected)**: FP32 compact WY scan in 8-token groups, GDP 14,835 → 179 ms per chunk (83×), prefill 14.7 → 16.4 tok/s; fast = R1 = CPU (32/32 blocks, 5,505,024 logits), chunk boundaries exact. Gate 3 as written compared two whole forward passes, which drift chaotically (Q8, routing) like the TP2 split: replaced by the per-block equivalence with identical inputs, state cosine ≥ 0.99999 — measured > 0.99999999996 on all 32 blocks. Rule for later gates: algorithm-equivalence checks are per block with identical inputs | Claude (autonomous) | `6fa94b5`, `bdeb26b` (mistral5) |
| 2026-12-19 | all | **GPU use:** `nemochonk-hold` is stopped for good. Tests use the MI50s when needed and leave them empty; nothing is restored. One test process per step loads the model once and runs all of that step's GPU gates | maintainer | — |
| 2026-12-19 | 4d | **Step 04d passed**: MQA + indexer tiled, radix select, sparse online attention; fast = R1 on both cards, CPU replay 304 block rows exact, online vs two-pass ≥ 0.9999999999996 per block; score scratch 16 MiB/card; MQA + indexer 303 ms (4K visible) / 487 ms (32K) per 2,048-row chunk; prefill 17.1 tok/s (MoE still R1). Found: R1's router tie guard fires (layer 18 at 2,045 rows; layer 4 at 32K): routing has no defined tie-break — fixed first in 04e | step-04d report | `ab7c5be`, `46fc48b` (mistral5) |
| 2026-12-19 | 4e | **Step 04e passed**: router ties → lower expert ID wins (llama.cpp's sort is unstable, so this is our rule); ordered Low2 MMQ MoE, GPU sort/pack, no host reads; fast = R1 = CPU (28 layers, 5,505,024 logits), chunk invariance kept; routed core 0.32 s per 2,048-row chunk. Prefill 50.5 tok/s: 40.6 s per chunk, of which ≈39 s is R1's row-by-row exchange and other row-wise code — 04f widened to remove all of it | step-04e report | `cbc1507`, `aaae0c0` (mistral5) |
| 2026-12-19 | 5, 7 | Structure as the other models: decode = persistent megakernel per card; HIP graphs only for wide verify rounds; prefill = direct launches per chunk | maintainer question, Claude | — |
| 2026-12-19 | 4f | **Step 04f passed — stage 4 done.** Whole-chunk prefill, write-only inbox exchange with event barriers, TP sums fused with the next HC read + RMS. Cold prefill **1,432.5 / 1,330.9 / 1,134.0 tok/s** at 2,048 / 4,096 / 54,588 (lab 1,289 / 1,199 / 723; IDs 4091 / 1476 / 1110, the last two equal to the lab's ordered runs). 716 taps = R1; 0/12 overwrites under forced delays; host link = P2P. Per 2,048-row chunk at 2K: dense 535 ms, MoE 365, GDP 203, MQA 118 (642 at 53K visible), exchange 196 | step-04f report | `6f50c71`, `28fa585`, `3370dde` (mistral5) |
| 2026-12-19 | 5a | **Step 05a passed**: decode = one persistent megakernel per card per token (40 blocks + head), writes-only exchange, no graphs; `QZ_M5_MSCHK=1` 110/110 steps, 4,400 blocks = R1; exact through the 2,048 → 2,060 sparse switch; `cpu_tp2` 8,650,752 logits exact; block replay 80/80 + heads; 1 launch per card per token. Untuned 18.84 steps/s on the code prompt | step-05a report | `67a7562`, `972194f` (mistral5) |
| 2026-12-19 | side | Antigravity (Gemini Neon XHigh) iterates on prefill kernel ISA in worktree `gfx906-quartz-agy`, branch `mistral5-isa`, bit-identical only; brief `docs/mistral5/isa-prefill.md` there. Shares the MI50s with Codex: timings only when the other agent is idle | maintainer | — |
| 2026-12-19 | 5b | **Step 05b passed**: SYNC Low2 GEMV, MoE by router rank, P0 exchange in the megakernel; 4,400 blocks = R1, `cpu_tp2` 8,650,752 logits exact. Decode **79.87 steps/s** short code (lab 65.7), **46.86** after cold 54,588 prefill (lab 37.0). One step at 32 keys: 12.8 ms (MoE 4.0, GDP 2.5, dense 2.4, exchange 2.2, barriers 0.8, head 0.5, embedding 0.005); at 54K MQA + indexer grows to 9.0 ms. Some register spills remain | step-05b report | `72226c1` (mistral5) |
| 2026-12-19 | B | Phase B targets met. Phase B check = step 05c (short, one process) before stage 6 | Claude (autonomous) | — |
| 2026-12-19 | 5c | **Phase B closed** (step 05c, 124 s, one load): fast prefill + decode through the C API = R1 (5,120 blocks); chunk limits 2,048/512/7 identical; `cpu_tp2` exact; repeated requests identical; R0 median cosine 0.999835. Memory per card at 65,536: identical ledgers, 5,486 MiB free; workspace 1.09 GB (+220 MB since 04a, mostly GDP). Max context **627,200 MTP off** (lab 622,592); MTP on ≈ **487,879** (lab 536,576) — preflight omits the 9th cache layer: fixed in 06a | step-05c report | `d6ec5e3` (mistral5) |
| 2026-12-19 | 6 | Stage 6 split: 06a workspace arena + honest preflight + last slot; 06b page pool, prefix cache, sequence store | Claude (autonomous) | — |
| 2026-12-19 | 6a | **Step 06a passed**: one workspace arena per card, workspace −50.7%; preflight exact (0-byte error) and counts the MTP layer; MTP cache only when loaded; last slot passes. Max context **695,296 MTP off** (lab 622,592), **536,576 MTP on** (= lab). Bits unchanged; prefill 1,458 / 1,356 tok/s; decode paired vs the 05b binary within 0.08% (both 76.5 now: the earlier 79.87 doesn't reproduce on either, so it is run-to-run, not a regression). 2,048-row chunk kept. Proposed default context 640,000 off / 499,712 on: maintainer to decide | step-06a report | `8f4ca39` (mistral5) |
| 2026-12-19 | side | Antigravity, first 3 commits on `mistral5-isa`: tiled router GEMM (131.9 → 47.1 ms isolated), hand-scheduled 128×64 Q8 GEMM + fused GDP/MQA projections + fused moe_join, vectorized pack_q8; dense 533 → 375 ms per chunk, prefill ≈ 1,466–1,597 tok/s at 4K/2K, 358/358 taps exact. Merge into `mistral5` after it stops (conflicts likely in `m5_prefill.h` with 06a) | agy commits | `3851b25`, `2fdaafb`, `eaff3a4` (mistral5-isa) |
| 2026-12-19 | 6b | **Step 06b passed** (171 s, one load): K/V + index keys in core's page pool (64-row pages, both cards' tables identical), prefix cache blobs (GDP state 12.6 MB, conv 3.2 MB, WY pending 7.6 MB, MTP slot reserved; 6 slots = 141 MB/card), sequence store park/resume. Paged = R1 (2,560 blocks); prefix restore 2,045/2,046 rows exact; resume exact from VRAM and from host; speed within 1%; capacity unchanged. Side effect: message-start checkpoints cut the chunk (29-token prefill 82 → 128 ms) — fixed in 06c with in-chunk copies (core's `stage`) | step-06b report | `6bcf51e` (core), `a55e855` (mistral5) |
| 2026-12-19 | 6c | **Step 06c passed**: message checkpoints taken inside the GDP chunk (core `stage` copies); 29-token prefill back to one chunk, 127 → 84 ms; restores at rows 8 / 13 / 15 (group start, mid, end) exact; 06b gates hold | step-06c report | `beee8d6` (mistral5) |
| 2026-12-19 | 7 | **MTP NextN input = llama.cpp's** (RMS-normalized final hidden, zero start state; teacher-forced agreement 43/58 vs lab 40/58); R1 and CPU tools can check it exactly | maintainer | — |
| 2026-12-19 | 6 | **Default context** without `--max-ctx`: 640,000 MTP off / 499,712 MTP on, capped to the preflight maximum | maintainer | — |
| 2026-12-19 | side | Antigravity stopped on its quota (resets ≈ 2h40m later) after 6 commits on `mistral5-isa`: router, Q8 GEMM + fusions, pack, MoE 4-bucket MMQ, DSA attention + indexer + select, GDP kernels; cold prefill 1,964 / 1,841 tok/s at 2K / 4K, 358/358 taps exact. Uncommitted `finish_sum` work left in its worktree. Merged by Codex in 06d | agy | `3851b25`…`631ff5e` (mistral5-isa) |
| 2026-12-19 | 6d | **Step 06d passed — stage 6 done.** Antigravity's six commits merged (conflicts with paging, arena, in-chunk checkpoints resolved), no order change, 716 taps = R1. Cold prefill **1,935 / 1,818 / 1,575 tok/s** at 2,048 / 4,096 / 54,588 (lab 1,289 / 1,199 / 723); decode 79.4. Default context 640,000 / 499,712; shared change: `qz_create_default` + server uses the arch default when `--max-ctx` is omitted (other archs keep 262,144) | step-06d report | `1b5903c`, `0a29cfd`, `823d4ae` (mistral5) |
| 2026-12-19 | side | Prefill ISA round 2 handed to a **second Codex session** (maintainer), not Antigravity: worktree `gfx906-quartz-agy`, branch `mistral5-isa2` from `c031566` (merged 06d); starts from Antigravity's unverified `finish_sum_3072` (`4bd16f7` on `mistral5-isa`), then re-profiles. Same rules: bit-identical only, shares the MI50s with the stage-7 session | maintainer | `174f267` (mistral5-isa2) |
| 2026-12-19 | 7a | **Step 07a passed** (88 s, one load): NextN per llama.cpp (enorm(emb) ‖ hnorm(prev normalized target) → eh_proj → block 40 → shared_head_norm → trunk head; 9th cache at t); resident `m5_draft` + `m5_verify<2>` back to back, no host wait, no graph; exact rollback (state, conv, K/V, index, ties). MTP = MTP off on 114 IDs / 29.9 M logits; 5,280 verified blocks = R1; NextN = R1 = CPU. 64.5 steps/s (acceptance 13/18) < 79.4 MTP off: verify rows run sequentially — 07b shares weight reads | step-07a report | `bd55ab9` (mistral5) |
| 2026-12-19 | side | **Prefill ISA round 2 done** (second Codex session, `mistral5-isa2`): vectorized TP2 finish (88.7 → 28.5 ms per chunk), routed latent sum, fused shortcut HC read + norm, DPP router reduction; 716 taps exact. Cold prefill **2,122 / 1,984 / 1,696 tok/s** at 2K / 4K / 54K (from 1,954 / 1,836 / 1,575). Stopped on the rule (three dense attempts < 2%). Stage per 2,048 chunk at 2K: dense 374, MoE 283, GDP 105, MQA 63 ms. Proposals needing a precision decision: FP16 TP2 payloads (≤ ≈49 ms/chunk), Q8 router (≈34 ms/chunk, may change expert picks near the cutoff). To merge into `mistral5` after 07b | isa-prefill.md report | `a972532`…`56ec1e7` (mistral5-isa2) |
| 2026-12-19 | 7b | **Step 07b passed — stage 7 done.** Verifier shares Q8, MXFP4 expert and head reads across the 2 rows; outputs = MTP off (114 IDs, 29.9 M logits), 5,280 verified blocks = R1, rollback exact. Decode **104.3 steps/s** short code with MTP (81.3 off; lab 77.1), **59.8** after 54,588 (45.0 off; lab 48.5). Depth stays 1: deeper drafts need more speculative state, not measured | step-07b report | `bee0357` (mistral5) |
| 2026-12-19 | C | Step 07c merges prefill round 2 and runs the phase C check | Claude (autonomous) | — |
| 2026-12-19 | 7c | **Phase C closed** (step 07c, 208 s, one load): round 2 merged without conflicts, orders unchanged; MTP off = on on all prompts, decode = R1, chunking exact, sessions exact with MTP, last slot at 536,576 with MTP. Final: prefill 2,112 / 1,968 / 1,689 tok/s (MTP on: 1,925 / 1,809 / 1,567); decode 81.1 / 103.4 short, 44.9 / 60.0 at 54K (off / on); context 695,296 / 536,576 max, 640,000 / 499,712 default. R0 median cosine 0.999835 | step-07c report | `a8b909e`, `74cc006` (mistral5) |
| 2026-12-19 | 8 | Stage 8 split: 08a sampling (core sampler + keyed + MTP acceptance, as qwen4 — Mistral5 refused the sampler chain), 08b dialect + server from PR #48 reviewed piece by piece; vision stays stage 10 | Claude (autonomous) | — |
| 2026-12-19 | 8a | **Step 08a passed** (104 s, one load): keyed sampling by default (core sampler over both cards' top-K), MTP accepts a draft only if it equals the sample; greedy unchanged bitwise; candidates and picks = host reference; same seed / MTP off vs on / park-resume identical. Sampled decode 79.9 (off) / 101.5 (on) steps/s | step-08a report | `a05041b` (mistral5) |
| 2026-12-19 | 8b | **Step 08b passed — stage 8 done.** `Mistral` dialect (`[THINK]`, `[TOOL_CALLS]`), role normalization per template rule, effort names from the template (no off level: `none` → `low`); rendered prompts = llama.cpp token for token at every effort; streamed = non-streamed; reasoning, single and double tool-call round trips pass; 15 regression renders of Qwen4 / Qwen3.8 / Inkling unchanged. Shared change: chat templates keep control-tag spelling and allow verbatim tool arguments. No vision | step-08b report | `8bdafa0` (shared), `1fb230d` (mistral5) |
| 2026-12-19 | 9 | TP4: only two MI50s here. **Build + CPU four-way check here**, run as four virtual cards (`QZ_TP=4 QZ_VIRT=2`); the four-GPU run later on another machine. Tensor split with two-hop sums as qwen35/inkling2 (not qwen4's pipeline), FP32 partials (not PR #48's FP16) | maintainer (TP4 here), Claude (design) | — |
| 2026-12-19 | 9a | **Step 09a passed — stage 9 done (virtual cards).** Four-way tensor split (4 Q heads, 6 GDP heads, experts 1,024 × 768, latent-up 192, vocab 65,536 per card), two-hop FP32 sums; `make tp4` builds; TP2 bits unchanged; virtual TP4 (`QZ_VIRT=2`) = `cpu_tp4` on 2,359,296 logits, decode = R1 at 4 cards (440 blocks + 11 heads on the boundary replay), XCHECK clean, MTP = MTP off. TP4 vs TP2: two flips on identical histories, qa0 row 30 (gap 0.052) and boundary row 10 at position 2,056 (gap 0.371); accepted under the 03c rule (exact against the CPU run with the same split; argmax against another split is report-only; the same boundary already flips TP2 vs single-device at 0.24/0.40). TP4 weights 13.3 GiB per card; with four real cards the maximum context reaches 1,048,576 (training limit). Four-GPU run still to do: peer access and the `me ^ 2` hop, full-CU grids, speed | step-09a report | `3e29953` (mistral5) |
| 2026-12-19 | 9b | **Phase D closed** (step 09b): clean TP2/TP4 builds, no warnings; default server (640,000, MTP off) passes chat sampled/greedy, reasoning, tool round trip, prefix hits (TTFT 45–57 ms cached), A/B/A resume from the sequence store; 34.6 M logits = 07c, decode = R1 MTP off/on; shared-file audit: every change checked against other archs (object hashes, renders, Qwen4 greedy). Dead counters removed; 21 `QZ_M5_*` variables listed for the docs | step-09b report | `ff6e842`, `4bf3b2e` (mistral5) |
| 2026-12-19 | 9c | **MTP on by default** (`QZ_M5_MTP=0` for maximum context); default context 499,712 with it, 640,000 without. Not merged into `main` yet: docs written on the branch for review first | maintainer | — |
| 2026-12-19 | 9c | **Step 09c passed**: MTP on by default when `blk.40` is present (499,712 default context), `QZ_M5_MTP=0` off (640,000), a GGUF without `blk.40` loads with MTP off and one notice; outputs equal between modes and to 07c; server reports the mode at start | step-09c report | `90bf579`, `56c2688` (mistral5) |
| 2026-12-19 | docs | User docs on `mistral5` for review before the merge into `main`: README model section, `adding-a-model.md` row, `requirements.md` (model, host RAM, memory), `configuration.md` (`QZ_M5_*`), `docs/mistral5.md` (forward pass from llama.cpp `574eca8`, how quartz runs it, how it is checked) | Claude | docs commit on `mistral5` |
| 2026-12-19 | side | **Prefill ISA round 3 merged into `main`** (Antigravity, `mistral5-isa3` through `fd1724b`, 8 commits: wide select + sparse batching, router BK=128, peer push fused into GEMM/MoE epilogues, exact register-tiled FlashAttention dense and sparse, MoE Up16 16×128 tail kernel, Q8 pack fused into `gdp_finish`, L2-tiled indexer above 32K). Clean merge; `m5_order.h`, R1, CPU tools and the decode/MTP kernels unchanged. Checks (Claude, one lock, each < 1 min): qa0 + boundary 716 taps = R1 over P2P and `QZ_LINK=host`; GEMM check 444 panels per card bit-exact on qa0 and boundary; `exchange_race push` 0/12 overwrites; greedy 32 IDs at 29 / 2,048 / 4,096 / 20,000 identical to `a245952`, MTP off = on, host = P2P; `make lib` and `make tp4` build. Cold prefill MTP off **2,236 / 2,126 / 1,882 tok/s** at 2,048 / 4,096 / 54,588 (07c: 2,112 / 1,968 / 1,689); MTP on not remeasured with the reference corpus (README column kept from 07c). Decode untouched. Optimization directions: `docs/mistral5/optimization-directions.md` | Claude | `e91b517` (main) |
| 2026-12-21 | side | **ISA rounds 3b + 4 merged into `main`** (Antigravity, `mistral5-decode` through `6d36a73`, fast-forward): verify-round spills (D6), decode exchange and barrier fusions (D5/D2), indexer split across cards in prefill above 8,192 (P1) and decode (D1), exact BF16 router loaded as BF16 (D4, −88 MB/card; context unchanged, the saving sits inside a 256 MiB arena slab), verify-round parity (1.26× the cycle), within-card K/V and index-key reuse with L2-resident compact scores, `tests/mistral5/spill_check.py` + baseline. `m5_order.h`, `cpu_tp2`, `r1_replay` unchanged; R1 only reads the router through the exact BF16 widening; shared change: opt-in `qz_loader::bf16` hook. Checks (Claude, one lock, **cards at 178 W after a reboot, kept by the maintainer**): 716 taps = R1 over P2P and host; GEMM check 444 panels/card; `exchange_race push` 0/12; decode = R1 (`QZ_M5_MSCHK=1`) at 2,079 (tie control) / 4,200 / 8,192, MTP off and on; greedy 64 IDs at 29 / 2,079 / 4,200 / 8,192 / 20,000 = previous `main` (`fd1724b`), MTP off = on, host = P2P; spill check 132/132; `make lib`, `make tp4`. Same-session A/B at 178 W, decode tok/s previous → now: MTP off 86.5 → 113.7 (29), 70.5 → 89.0 (2K), 69.1 → 85.7 (4K), 66.9 → 85.4 (8K), 60.9 → 84.5 (20K); MTP on 117.7 → 149.7, 85.1 → 103.7, 92.1 → 109.8, 78.0 → 93.6, 68.7 → 86.8. Cold prefill 2,048 / 4,096 / 54,588 at 178 W: 2,719 / 2,604 / 2,435 tok/s. Pi session (21 requests, context to 125K, MTP on, sampled): decode 90.3 tok/s, new prompt 2,087 tok/s. README figures stay at 110 W (07c / round 3) until remeasured there | Claude | `6d36a73` (main) |
| 2026-12-21 | side | **ISA round 5 merged into `main`** (Antigravity, `mistral5-decode` through `b663f6e`, fast-forward), from the 16K MTP decode profile ([decode-profile-16k.md](mistral5/decode-profile-16k.md), brief [isa-round5.md](mistral5/isa-round5.md)): profiler position range, labels and per-barrier detail; both verify rows' attention in one pass with LDS-staged 16-byte K/V loads, flat physical stripes, softmax and V over the whole grid (also T = 1 and draft); exact parallel FP64 sums in `layer_norm` taken only under a proven no-rounding bound, serial fallback otherwise (RMS sums measured below 95% and left serial); grid-wide radix merge of the cross-card top-2,048; attention and routed exchanges merged (100 → 72 per round) with per-row flags. Summation orders unchanged. Checks (Claude, own build, one lock, 178 W): spill check 132/132; `make lib`, `make tp4`; 716 taps = R1 over P2P and host; prefill 2,048 / 4,096 / 54,588 = 2,730 / 2,614 / 2,447 tok/s; `exchange_race push` 0/12; decode = R1 (`QZ_M5_MSCHK=1`) at 2,079 / 4,200 / 8,192 / 16,384, MTP off and on; greedy 64 IDs at 29 / 2,079 / 4,200 / 8,192 / 16,384 / 20,000 = previous `main`, MTP off = on, host = P2P; 16K 192 tokens greedy and sampled = previous `main`, MTP off = on. Same-session A/B, decode tok/s previous → now: MTP off 113.8 → 113.6 (29), 88.2 → 98.5 (2K), 85.7 → 96.4 (4K), 85.2 → 96.0 (8K), 84.5 → 94.8 (16K), 84.4 → 94.8 (20K); MTP on 126.8 → 130.5, 89.5 → 105.5, 94.9 → 114.3, 99.2 → 119.1, 100.7 → 120.1, 90.2 → 108.3. 16K profile prompt with MTP: greedy 106.4 → 127.8, sampled 97.3 → 116.2 tok/s (17.4 → 14.45 ms per round; verify kernel 16.1 → 13.1 ms) | Claude | `b663f6e` (main) |
| 2026-12-21 | side | **ISA round 6** (Antigravity, `mistral5-decode` through `e4a6209`, merged with 6b below, brief [isa-round6.md](mistral5/isa-round6.md)), the first round under Qwen4's contract: quality tool `tests/mistral5/quality.py` against the frozen `4bfa5e4` build; fixed-order parallel FP64 norm and RMS trees, adopted by R1 (KL 0); Qwen4-style split-K FP16 attention for cycle, verify and draft (MQA at 16K 2.57 → 1.09 ms per verify round); FP16 indexer scoring; verify barriers 932 → 707. Checks (Claude, own build, 178 W): spill check 132/132; 716 prefill taps = R1 over P2P and host; `exchange_race push` 0/12; MTP off = on, host = P2P, run-to-run and prefix resume = recompute, greedy and sampled, at 29 / 2,040 / 4,080 / 16,384 / 54,000 (across the 2,048 and 4,096 switches). Quality: KL about 1e-3 against the frozen build, the same floor as a build with only one FP32 sum reversed; a near-FP32 query does not lower it; paired per-token NLL differences within about 2 standard errors of 0. 16K decode with MTP: about 128–134 tok/s greedy, 120–128 sampled (from 120). Round 6 as committed loosened `QZ_M5_MSCHK` to cosine bounds (0.90 on streams) and dropped the winner, rollback-KV and tie checks; 6b makes R1 copy the new arithmetic so the checker is bit-exact again, and moves the quality gate to a noise-floor control with paired NLL | Claude | — |
| 2026-12-21 | side | **ISA rounds 6 and 6b merged into `main`** (merge commit, `mistral5-decode` through `d2e6c2b`). 6b: attention's hardware `exp2` replaced by a degree-6 FMA polynomial (0.80 ULP, no measurable cost) so R1 reproduces attention and the indexer bit for bit; `v_dot2_f32_f16` pinned as one rounding of the 3-term sum (`tests/mistral5/fdot2_test.cpp`); `QZ_M5_MSCHK` strict again on every tap, with the winner, rollback-KV and tie checks restored; `quality.py` runs 4 texts × 256 tokens per length against an order-only control (the `4bfa5e4` tree with one 10-expert FP32 sum reversed), pass = every metric ≤ 1.5 × control and paired dNLL ≤ +2 SE. Checks (Claude, own build, 178 W): fdot2 and exp2 0/200,000 differences; spill check 132/132; 716 prefill taps = R1 over P2P and host; `exchange_race push` 0/12; MTP off = on, host = P2P, prefix resume = recompute, greedy and sampled, at 29 / 2,040 / 4,080 / 16,384 / 54,000; strict MSCHK at 2,040 / 4,088 / 16,384 MTP off and on and 54,000 MTP on; a build with the attention combine reversed is caught (block 22, byte 0); new reference = frozen build bit for bit on its first text; quality gate PASS (mean KL 1.25× / 0.94× / 1.45× control at 2K / 16K / 54K, dNLL +0.0040 ± 0.0026 / +0.0013 ± 0.0013 / +0.0019 ± 0.0028). Merged library byte-identical to the tested build | Claude | `8bfdea5` (main) |
| 2026-12-21 | side | **ISA round 7 merged into `main`** (fast-forward, `mistral5-decode` through `0180c2d`, brief [isa-round7.md](mistral5/isa-round7.md)): GDP state stored `[head][value][key]` (contiguous, state update 2.6× faster), six GDP projections in one pass, conv + q/k norm fused (verify barriers 707 → 675), float4/LDS HC read, decode router as a 32-lane BF16 tree (`order::decode_router_dot`, adopted by R1), LDS-staged route select, one fused `m5_advance_nextn` kernel replacing 17 kernels and 3 copies. MTP depth 2 measured and dropped (`verify<3>` ≥ 1.22× `verify<2>`). Not done: parallel trees for router_sum, expert_sum, shared_latent, hc_read, hc_write, index_proj. Checks (Claude, own build, 178 W): spill check 132/132; `exchange_race push` 0/12; 716 prefill taps = R1 over P2P and host once the stored references are transposed to the new state layout (the stored `build/isa/r2/ref-*` taps in the agy worktree are still in the old layout); MTP off = on, host = P2P, prefix resume = recompute, greedy and sampled, at 29 / 2,040 / 4,080 / 16,384 / 54,000; strict MSCHK at 2,040 / 4,088 / 16,384 MTP off and on and 54,000 MTP on; a build with the router reduction reversed is caught (pos 2,048, block 7) and one with a 2⁻¹⁸ router scale (block 33); fused NextN kernel bit-identical to the item 2 build (same tokens and tokens per round everywhere); quality gate PASS (mean KL 1.24× / 1.39× / 1.29× control, dNLL within +2 SE). Same-prompt decode with MTP vs round 6b: +10–11% at 16K (same tokens), +8–20% elsewhere. Profile: [decode-profile-r7.md](mistral5/decode-profile-r7.md) | Claude | `0180c2d` (main) |
| 2026-12-21 | side | **ISA round 8 merged into `main`** (Codex, fast-forward, `mistral5` through `5502a39`, brief and report [isa-round8.md](mistral5/isa-round8.md)), driven by [decode-profile-r7.md](mistral5/decode-profile-r7.md). Five commits: router and latent_down overlapped with independent GDP/MQA work (output-projection group 1.18 → 0.55 ms per verify round); HC reads, route select, norms and latent_up spread over more blocks; output projection and expert selection share one barrier (verify barriers 675 → 647); NextN embedding fused into its first norm; `m5_advance_nextn` vectorized (138 → 97 µs); Mistral5's own `m5_topk_rows` (97 → 13 µs) with ties at the cutoff resolved by lower token ID (the shared `qz_topk_rows` used by other models can pick tied tokens in arrival order). No arithmetic order changed. Draft head at 0.56 ms against a 0.50 ms bandwidth floor (full 428 MB head per card). Checks (Claude, own build, 178 W): spill check 132/132; 716 prefill taps byte-exact over P2P and host; `exchange_race push` 0/12; `tests/mistral5/topk.cpp` TP2 and TP4; generated IDs identical to round 7 at 29 / 2,040 (+ prefix resume) / 4,080 / 16,384 / 54,000, greedy and sampled, MTP off and on, host link, and a repeat run; strict MSCHK at 2,040 / 4,088 / 16,384 MTP off and on and 54,000; a build with the latent_up reduction reordered is caught (pos 2,040, block 40); quality gate identical to round 7. Same-prompt decode with MTP vs round 7: +17–20% (16K 147 → 173 greedy, 130 → 155 sampled; 54K 147 → 174 / 146 → 175). Merged library byte-identical to the tested build | Claude | `5502a39` (main) |
| 2026-12-22 | 10 | **K/V cache split across the two cards** (branch `kv-split`, report [nemochonk-kv-split.md](nemochonk-kv-split.md)): ownership by position parity, partial softmaxes merged in rank order, index keys still on both cards. Max context 536,576 → 867,328 with MTP, 695,296 → 1,048,576 without. 16K at 110 W: 10.41 → 10.62 ms per round, prefill 2,064 → 2,027 tok/s. Mode invariance and strict R1 exact. Quality: see the report, the saved decode-only control understates the noise of a prefill order change | Claude | — |
| 2026-12-22 | side | **ISA round 12** (branch `prefill-index`, [isa-round12.md](mistral5/isa-round12.md)): FP16 dot2 prefill index scan (new order `serial_dot2`, adopted by R1) and a score tile that uses idle arena space. Prefill 1,881 → 1,937 tok/s at 102,400, 1,406 → 1,734 at 319,188. Mode invariance and strict R1 exact; the quality gate fails at 16K on the same single token as `main` | Claude | — |
| 2026-12-22 | side | **ISA round 13** (branch `prefill-attn`, [isa-round13.md](mistral5/isa-round13.md)): sparse prefill attention with 16 heads per block, parallel softmax and weights kept in registers. Bit-identical. Kernel 5.71 → 4.38 us per row, prefill 1,941 → 1,982 tok/s at 102,400 | Claude | — |
| 2026-12-22 | side | **ISA round 14** (branch `prefill-dot2`, [isa-round14.md](mistral5/isa-round14.md)): FP16 dot2 QK in sparse prefill attention (new order `online_dot2`, adopted by R1) and three groups per CU. Kernel 4.38 → 3.26 us per row, prefill 1,991 → 2,027 tok/s at 102,400. Mode invariance and strict R1 exact; the quality gate fails at 16K on the same single token as `main` | Claude | — |
| 2026-12-22 | side | **ISA round 15** (branch `prefill-gdp`, [isa-round15.md](mistral5/isa-round15.md)): GDP state scan with state in registers, shared by swizzle and DPP. Bit-identical. Kernel 1,550 → 1,243 us per 2,048 rows, prefill 2,030 → 2,041 tok/s at 102,400 | Claude | — |
| 2026-12-22 | side | **4,096-row prefill chunks** (idea from DByte308's PR 48). `QZ_M5_CHUNK` = `auto` / `2048` / `4096`; `auto` takes 4,096 only when the requested or default context still fits. Cold prefill at 110 W: 4K 2,151-2,168 → 2,239-2,242, 16K 2,140-2,147 → 2,240-2,246, 32K 2,088 → 2,186 tok/s; 528 MB more per card, largest context with MTP 867,328 → 787,456. Checks: 24 forced steps of full logits, router and indexer IDs byte-equal between main, 2,048 and 4,096 rows after 4,083 / 9,001 / 16,384; IDs = main with MTP, greedy and sampled, at 29 / 4,096 / 6,001 / 16,384; prefix resume = recompute; strict MSCHK at 4,083 / 6,001; the memory plan equals the free VRAM after create at 867,328 and 780,000. TP4 built only | Claude | `prefill-chunk` |
| 2026-12-22 | side | **ISA round 16** (branch `moe-prefill`, [isa-round16.md](mistral5/isa-round16.md)): routed experts in prefill, new activation and pack epilogue, one launch for the 64/48/32 row tiles. Bit-identical. Routed experts 488 → 459 ms per 4,096-row chunk; cold prefill 2K 2,144-2,153 → 2,190-2,194, 4K 2,236-2,248 → 2,277, 16K 2,188-2,196 → 2,226-2,227 tok/s | Claude | — |
| 2026-12-22 | side | **ISA round 17** (branch `decode-attn`, [isa-round17.md](mistral5/isa-round17.md)): attention index scan, index query norm and top-k merge in decode, plus reading the next stage's code into L2 early. Bit-identical. Decode +0.8-1.3% at 16K, +3.1-3.9% at 100K | Claude | — |
