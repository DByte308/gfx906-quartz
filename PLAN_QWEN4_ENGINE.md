# Qwen4-35B-A3B in quartz — implementation plan

Status: plan, 2026-12-04. Target: **`unsloth/Qwen4-35B-A3B-GGUF` Q8_0** (two files: the
model 38.2 GB, the engram table 21.8 GB) on two MI50s, TP2. The first Qwen4 quartz serves;
dense Qwen4-27B, other quants and TP4 come after. Spec and math: PLAN_QWEN4.md (§3a GR/QSA,
§4b config). This file replaces the earlier MoE-first inventory: it is the build order.

## 1. The file, as quartz will hard-code it

Read off the Q8_0 header (2026-12-04, both split files; 911 + 1 tensors, pre `qwen4`).
quartz arches are model-hardcoded by design (`qwen35_device.hip` `#define`s, inkling2's
`constexpr`s): `parse()` checks every key against these, `check_tensors()` every tensor.

| | value | notes |
|---|---|---|
| D (hidden) | 2048 | HC = 4 streams → residual 8192 |
| layers | 40 trunk + 1 MTP (blk.40) | `recurrent_layers` [41 bool], interval 4: 30 GDN, 10 attention (3, 7, …, 39) |
| GDN | HK 16, HV 32, S 128, conv 4 | `attn_qkv_gate` [2048 → 12288 = qkv 8192 + z 4096], `ssm_beta_alpha` [→ 64] Q8_0, `ssm_out` [4096 → 2048]; output gate **sigmoid** |
| attention | HQ 16, HKV 2, HD 256 | `attn_q` [→ 8192 = 16 × (q\|gate) 512], `attn_k/v` [→ 512], `attn_output` [4096 → 2048]; rope 64 of 256, M-RoPE [11,11,10] interleaved, θ 1e7 |
| QSA | 4 idx heads × 128, 1 key head, top_k 2048, ratio 4 | `indexer.{q,k}_proj` **BF16** [2048 → 512 / 128], norms [128] |
| GR | HC 4, rank 256 | merged `hc_{attn,ffn}_down_inject` [8192 → 260 = 256 + 4], `_up` [256 → 8192], `_norm` [8192]; final `output_hc_{norm,down,up}`, no output_norm |
| MoE | 256 experts, top-8, FFE 512, shared 512 | `ffn_{gate,up}_exps` split (not merged), `ffn_down_exps`, `ffn_gate_inp` F32, `ffn_gate_inp_shexp` [2048] F32 (sigmoid gate on the shared expert) |
| PLE | layer 1 only | table `per_layer_token_embd` [128 × 160,003,584] Q8_0 in file 2; `ple_key` [2048 → 8192], `ple_value` [2048 → 2048], `ple_conv1d` [4 × 8192] **F16**, 3 norms [8192] |
| MTP | blk.40: full attention + QSA + **its own 256 experts** + GR ×2 | `nextn.{eh_proj [4096 → 2048], enorm, hnorm [8192], hc_head_{norm,down,up}}` |
| vocab | 248320, untied | `token_embd`, `output` Q8_0 |

Everything is Q8_0 or F32 except the indexer projections (BF16, 14 M values) and the PLE
conv (F16, 32 K values). 56.3 G Q8_0 values: 35.8 G model + 20.5 G table.

## 2. What we have

The base is **qwen35** (the same GDN + gated-attention hybrid, MTP, Qwen tokenizer/dialect
family, the whole serving stack); **inkling2** donates the MoE.

| Piece | Source | Verdict |
|---|---|---|
| Persistent decode cycle, phases A–J, T ≤ 4 rows (`qwen35_cycle.hip`, `qwen35_engine.h`) | qwen35 | **copy, re-dimension**: every `QZ_*` define changes (D 5120→2048, HV 48→32, CCH 10240→8192, G 6144→4096, AQ 12288→8192, AKV 1024→512, HQ 24→16, HKV 4→2); phase J's dense FFN is replaced by MoE |
| GDN decode + prefill scan, conv windows, `qz_dn_commit`, snapshots (`qwen35_prefill.h`) | qwen35 | **copy**, y-gate silu → sigmoid, 16 v heads/card |
| Attention fl9 / fl9c split-K, gate epilogue, KV pages + ptab (`qwen35_flash9*.h`) | qwen35 | **copy**; HKV 1/card means one KV head per card, GQA 8:1 |
| MTP verify, Leviathan sampling, cross-card top-16, drafter switch, batched verify (`mvs_*.h`) | qwen35 | **copy the machinery**; the nextn block content is new (§3.5) |
| MoE in the persistent kernel: router (`c_router`), top-N in LDS, expert gate\|up GEMV, quad downs (`ink2_cycle.h`) | inkling2 | **port**: NE 128→256, top 8, FFE 1152→512, gate/up as two tensors; add the shared expert + its sigmoid gate; inkling2 uses an expert bias (`exp_probs_b`) and route scale — Qwen4 is softmax over 256, top-8, weights renormalised (llama.cpp `build_moe_ffn(..., norm_w = true, SOFTMAX)`), no bias |
| Grouped expert prefill GEMMs (`ink2_prefill.h`) | inkling2 | **port**, or replace with the mx-llama.cpp MoE path below if it measures faster |
| Q8_0 repacked-weight MoE GEMMs (`~/projects/mx-llama.cpp/ggml/src/ggml-cuda/q8_repack/`: `mul-mat-id.cu`, `repack-kernels.cuh`) | mx-llama.cpp | **inspiration for M3**: the dense `pf_gemm` already follows its repacked tiles; its `HAS_IDS` variants are the MoE half — token routing + per-expert tile prefix-sum, O(1) tile → (expert, row base) via `tile_meta`, 64-wide and 32-wide (`_w32`) tiles picked by assignments per expert, scatter through `ids_dst`, fused gate\|up GLU, per-expert stride over concatenated planes |
| TP split of experts: every expert's FF split 1/nc per card (`ink2_tp.h`) | inkling2 | **reuse the pattern**: 256 rows/card per expert, router replicated, one all-reduce after the down as today |
| Loader: Q8_0 repack into planes, slices, pinned-host placement (`qz_host_once`), plan-only mode | core | **as-is**, plus split files and BF16/F16 (§3.6) |
| Chunked prefill GEMMs (`pf_gemm*.h`), device prims (`dev.h`, `gemv.h`, `topk.h`, `xchg.h`) | core | **as-is**; `topk.h` is the QSA picker |
| Prefix cache blobs, seq_store parking, scheduler, time slicing (`core/`) | core | **as-is** (arch-neutral); we supply the blob list |
| Tokenizer (`tokapi.cpp`) | core | one `TOK_PRES[]` row for pre `qwen4` (qwen35 regexes, `ignore_merges`) |
| Server dialect (`dialects.py`) | server | `Qwen` alias today; needs a subclass for the new template (`reasoning_effort` levels) |
| Probe, fake GGUF, GR numeric check (`qwen4_model.cpp`, `scripts/`) | qwen4-dev | in place; the GR check needs re-running at rank 256, D 2048 |
| Reference: llama.cpp `8c9895f1b` built for gfx906 (`~/projects/llama.cpp-qwen4`) | — | ready; `llama-eval-callback` gives per-layer tensors |

## 3. What is missing

1. **GatedResidual** — the 4-stream residual everywhere in the cycle and prefill.
   Per layer: mix (norm 8192, `down_inject` GEMV 8192→260 giving the 256 low-rank rows and
   the 4 inject logits in one pass, silu(/HC), `up` GEMV 256→8192, sigmoid, weighted mean)
   before each block, combine (`2·sigmoid(inject/HC)`, add y into every stream) after it.
   **Replicated on both cards** (all `hc_*` ≈ 41 × 2 × 4.3 MB ≈ 350 MB/card): the streams
   live on both cards already after each all-reduce, so GR adds GEMVs but **no new
   synchronisation**. Final mix-only mixer before the head; `h_nextn` becomes the raw
   8192-wide streams.
2. **MoE FFN** in decode and prefill (port, above), the MTP block included.
3. **PLE on layer 1** (llama.cpp `build_ple`, read 2026-12-04):
   - row ids: per token, n-gram context [tok, prev1, prev2] (an EOS or a missing
     predecessor cuts the context to EOS; an image position hashes as the image token),
     hashed with `ple.layer_multipliers` per n ∈ {2, 3} × 8 heads into the 16
     `head_offsets`/`head_vocab_sizes` ranges → 16 rows × 128 = the 2048-wide `emb`;
   - `key = norm_key(ple_key·emb)` [8192, grouped per stream], `query = norm_query(streams)`,
     per-stream gate `sigmoid(sign(s)·sqrt(|s|))`, `s = Σ key·query / sqrt(2048)`;
     `gated = gate · (ple_value·emb)` broadcast over the 4 streams;
   - `conv_out = silu(depthwise causal conv(norm_conv(gated)))`, kernel 4 **dilated by 3**
     → 9 positions × 8192 channels of conv history per sequence;
   - `streams += gated + conv_out`, before the attention-block mix of layer 1.
   Table placement: **pinned host, read by the GPU directly** (the `qz_host_once` path the
   token embedding already uses), 21.8 GB pinned of 62 GB RAM. Per token the gather is
   16 × 136 B. The table never enters VRAM (a VRAM table would leave ~2 GB/card).
   Needs the previous 2 token ids on device (decode: the sampled/drafted tokens; prefill:
   the chunk plus 2 carried tokens).
4. **QSA** on the 10 attention layers + MTP: indexer q/k GEMVs (BF16 → f32 at load),
   the side pool (2 rows × 128 per 4-token group per layer: raw | pooled), per-token scores
   `relu(q·k)` summed over 4 heads / sqrt(128), top 512 complete groups + the partial tail.
   Exact equivalence to dense attention at ≤ 2048 tokens; first implementation is
   llama.cpp's (−inf mask over the full fl9 scan), a gather variant is a later optimisation.
5. **MTP head**: blk.40 is a full layer (GR, attention + QSA, own experts) behind
   `eh_proj` over [enorm(emb) ‖ hnorm(streams)] per stream, with its own HC head mixer.
   ~0.9 GB of experts.
6. **Loader**: tensors from two files (`raw_off` is per-file today; the table file holds
   one tensor), BF16 and F16 conversion, a check of `split.count`. Later: a table file
   in another type (IQ4_NL / Q5_1 from `engram/`) via a gather that dequantises.
7. **State**: GDN 30 layers × 16 heads/card × 128² f32, conv windows, PLE conv history
   (9 × 8192) + 2 n-gram tokens, QSA pools, KV pages — into the prefix-cache blobs and
   seq_store parks. Page table grows past 262144 positions for long context.
8. **hparams / tensor check / TP spec / preflight** for all of the above.
9. **Vision**: `qwen4_moe_vision` mmproj (27-depth ViT, like qwen3vl). Last.

## 4. Memory per card (TP2, Q8_0)

| | GB/card |
|---|---|
| trunk + MTP weights, split (attention, GDN, experts, shared, head) | ≈ 18.6 |
| replicated: GR ≈ 0.35, routers + norms ≈ 0.1, indexer f32 ≈ 0.06 | ≈ 0.5 |
| token embedding + PLE table | 0 (pinned host: 0.54 + 21.8 GB RAM) |
| KV: 11 layers × 1 kv head × 256 × K,V f16 = 11 KB/token/card | 2.95 at 262k, 11.8 at 1M |
| QSA pools: 11 × 2 rows × 128 × f16 per 4 tokens = 1.4 KB/token, on each card | 0.37 at 262k |
| GDN state + workspaces + prefill buffers | ≈ 1.5 |

≈ 24 GB/card at 262k: fits with room for parked sequences. 1M fits only alone and tight —
262k is the first target, 1M a preflight-gated stretch.

## 5. Build order — each milestone ends in a check against llama.cpp

GPU runs (the reference and quartz) are done on the MI50s by the user; everything else
(host-only probes, numpy references, compile checks) runs anywhere.

**M0 — load (host-checkable).** `parse()` + `check_tensors()` against §1, split-file
loader, BF16/F16 conversion, TP spec, preflight + ledger. `create()` loads to VRAM and
refuses at "engine not built". *Check*: plan-only mode on the CPU prints the §4 ledger;
on GPU, the load completes and free VRAM matches the ledger.
*Built 2026-12-04* (`qwen4_hparams.h`, `qwen4_tp.h`, `qwen4_preflight.h`; split GGUFs
in `gguf_lite.h` / `qz_gguf::open` / `qz_loader`, one file handle and map per shard).
BF16 / F16 need no conversion at load: both tensors are replicated and copied raw, the
kernels read them as they are. Host-checked on the Q8_0 header: 912 tensors in 2 files
match, the ledger is 19.10 GB weights/card, 24.2 GB/card at 262k, 22.3 GB pinned host;
the 471 sliced tensors partition exactly over the two cards; Flash-Next and a lone
shard 2 are refused with the reason. `QZ_QWEN4_PLAN=1` stops after the ledger (the arch
makes no GPU call; the C API's device selection still runs first); `QZ_QWEN4_LOAD=1` adds the test load (weights + pinned table, reported against
the ledger, then freed).
*GPU run 2026-12-04*:
`QZ_QWEN4_LOAD=1 python3 quartz/server/quartz_server.py --model <…-00001-of-00002.gguf> --max-ctx 32768`
loads card 0 in 40 s and card 1 in 25 s. Each card uses 19.35 GB of VRAM against the ledger's
19.10 GB; the 0.25 GB difference is the HIP context and the allocator. The server then refuses.
The tokenizer needed `qwen4` in `tokapi.cpp`: llama.cpp maps it to the qwen35 pre-type, and
`qz_tok` now matches `llama-tokenize` on all six prompts (20,393 tokens).

**M1 — references.** Fixed prompt set (short chat, code, an EOS mid-context, a 3k and a
16k document). On GPU: llama.cpp greedy tokens and `llama-eval-callback` dumps of
`ple_*`, per-layer streams after each combine, `hc` mix outputs, router top-8, final
logits — stored as files. On CPU: numpy references for the pieces quartz implements
alone (GR at 2048/256 via `qwen4_gr_check.py`, the PLE hash vs llama.cpp's row ids,
the MoE router). *Check*: the numpy PLE row ids equal llama.cpp's on the prompt set.
*Tooling built 2026-12-04* (`scripts/qwen4_ref/`):
- `ref_dump.cpp` links libllama and dumps through `cb_eval`. It writes
  `<name>__c<chunk>__o<occ>.npy`, where o0 is a layer's attention GR and o1 its FFN GR.
  It also writes tokens, last logits and the greedy tokens. `--ids` takes raw token ids.
  `build.sh` builds it into `build-cpu/` or `build/`.
- `make_prompts.py` renders the six prompts through the GGUF's own chat template.
  `run.sh` runs them on the HIP build on the MI50s, with `HIP_VISIBLE_DEVICES=0,1`. Without
  that, llama.cpp would also place layers on the gfx1030.
- `quartz/arch/qwen4/qwen4_ple.h` is the PLE row hash, for both host and device. It matches
  `check.py ple-selftest` on all 25,600 rows across 4 context cases.
- `check.py ple|router|gr|diff` compares the dumps with numpy recomputed from the GGUF's
  own weights.
- `qwen4_gr_check.py` was redone at 2048/256 with the per-stream folded norm weight:
  mix 7.5e-7, combine 8.1e-7.

Converter's tiny test GGUF: not usable with llama.cpp #33626, whose PLE shapes differ
from it (`ple_key` is 8×128 in the fixture, llama.cpp expects 32×128).

*Checked 2026-12-04*. The dumps were made on the MI50s and live in `~/projects/qwen4-ref-gpu/`.
The greedy output is coherent; for example, chat_short answers "The capital of Italy is Rome."

`check.py`, on chat_short and eos_mid (eos_mid has an `<|endoftext|>` mid-prompt):

| Check | Result |
|---|---|
| `ple` | The rows match llama.cpp's `ple_embd` exactly (max abs 0). |
| `router` | Softmax, top-8 and renorm: 0 tokens with a different expert set; max weight difference 1.7e-7. |
| `gr` | The norm, mix and combine are elementwise and come out at fp32 rounding (≤ 1.5e-7) on all 78–80 instances. Inject (≤ 1.5e-3) and gate (≤ 2e-2) come from Q8_0 matmuls whose activations llama.cpp also rounds to Q8. `q8_act` reproduces that rounding; without it the errors are 3–5× larger. |

Points the GR check had to learn about llama.cpp's graph:
- The FFN combine is renamed `l_last`.
- The GDN layers' block output is `linear_attn_out`.
- The last layer keeps only the output token after its attention.

The engine's bring-up compares against these dumps with `check.py diff` and per-tensor loads.

**M2 — decode trunk, ≤ 2048 tokens, no MTP.** The cycle copied from qwen35, re-dimensioned;
GR mix/combine in phases A/G/J; GDN sigmoid gate; MoE in phase J; PLE ahead of layer 1's
attention mix; dense attention (QSA = full at this length); final mixer + head; prefill
temporarily as T-row decode. Bring-up layer by layer against the M1 dumps: layer 0
(GDN + MoE + GR), layer 1 (+ PLE), layer 3 (attention), then all 40.
*Check*: per-layer streams within tolerance, then greedy tokens identical to llama.cpp
on the short prompts.
*M2a, the bring-up engine, built 2026-12-04*:
- Code: `qwen4_ref_kernels.h` and `qwen4_ref.h`.
- Design: one plain kernel per operation of llama.cpp's graph, single token, on the
  TP2 slices. Both cards run the replicated steps (GR, router, PLE), and block outputs are
  summed through a peer copy. Activations are rounded to Q8 before every Q8_0 GEMV, as
  llama.cpp does.
- Why first: checking against the dumps one operation at a time is direct. The fused cycle
  (M2b) is then checked against this engine bit for bit, op by op.
- Running it: `qz_qwen4_m2_run` (libquartz) is driven by `scripts/qwen4_ref/m2_run.cpp`
  (`m2_run <model> <ref dir> <out dir>`). It writes the same tensor names as `ref_dump`,
  and `check.py cmp <ref dir> <out dir>` compares them in graph order.

Results on the MI50s:

| Prompt | Greedy tokens equal to llama.cpp |
|---|---|
| chat_short | 8 / 8 |
| code | 64 / 64 |
| chat_think | 64 / 64 |
| eos_mid | 3, then a near-tie |

- **eos_mid**: after "lazy dog." the choice is `\n` vs `\n\n`. llama.cpp itself picks
  `\n` on that context batched (by 0.45 logits) and `\n\n` token by token. quartz picks
  `\n`.
- **PLE**: the gathered rows are exact. Gate, gated value and conv are within 5e-3.
- **Drift**: per-layer error grows with depth, to about 10% on the final logits. llama.cpp
  run token by token (`ref_dump -c 1`) drifts from its batched run by the same amount at
  every layer (layers 0–6 identical to 2 digits; logits 0.087 vs quartz's 0.11).
  - Against that token-by-token run, quartz's layer 0 is within 0.2%, with no
    different expert choices.
  - The GR gate amplifies rounding and the top-8 choice flips on near-ties, so neither
    engine is closer to exact. No single operation adds a step.
- **Speed**: about 20 tok/s. Each token makes about 2000 launches and 80 host syncs.
  It's a reference, not a server path.

*M2b, the persistent decode cycle, built 2026-12-04*:
- Code: `qwen4_cycle.h`: kernel `q4_cycle`, engine `q4c_engine`, entry `qz_qwen4_m2b_run`.
  `QWEN4_ENGINE=cycle m2_run ...` selects it.
- Design: one launch per card per token, one block per CU (60 × 512 threads), separated
  by `qz_grid_barrier`.
  - Every block recomputes the replicated small work into its own LDS: stream norms,
    each activation's Q8 rounding, the softmax top-8, the PLE gates. That costs no
    barrier.
  - GEMV rows are spread over every wave of the grid.
  - TP2 partials are pushed into the peer's uncached inbox (`qz_xalloc`) as they are
    made. Then one system-scope flag per exchange, a monotonic sequence with parity
    double-buffering, and the sum is taken in card order.
  - The host only passes the token, the position and the 16 PLE rows, and reads back
    the per-card argmax.
  - Per layer: GR mix 2 barriers + block 2–4 + exchange 2, twice. About 14 barriers
    and 2 exchanges per layer.
- Against M2a, op by op (`check.py cmp`, chat_short): bit-identical or within 1e-6
  until the first Q8 rounding flip (layer 0, token 26: one 32-block of the GR `lo`).
  From there it drifts like M2a vs llama.cpp: the cycle's GEMV sums run in another
  order.
- Greedy vs llama.cpp:

| Prompt | Greedy tokens equal to llama.cpp |
|---|---|
| chat_short | 8 / 8 |
| eos_mid | 16 / 16 |
| code | 37, then a near-tie |
| chat_think | 10, then a near-tie |

  - Teacher-forced to the divergence point, M2a's top-2 margins there are 0.22
    (`code`) and 0.52 logits (`chat_think`). The cycle flips both.
  - eos_mid now takes llama.cpp's own `\n` vs `\n\n` choice.
- **Speed**: 68 tok/s decode and 43 tok/s prompt (one token per launch), vs M2a's 20.
  Not yet profiled. Candidates:
  - The GDN step runs on 16 blocks with a serial 128-wide state row per thread.
  - Attention runs on 8 blocks.
  - Barrier count.
  - The weights alone (about 1.6 GB per card per token) would allow several times this.

*M2c, following llama.cpp's single-token path bit for bit (closed 2026-12-04 after the GEMVs)*. The batched and
token-by-token runs of llama.cpp disagree with each other: on `code` `-c 1` leaves the batched
generation after 8 tokens, and its logits differ from the batched run's by 0.087, as much as
quartz's. So the reachable target for decode is the token-by-token path, mirrored operation
by operation, checked against `ref_dump -c 1` dumps:
- **Q8_0 GEMVs** (`qr_mmvq`, used by M2a and the cycle): mmvq's float order on GCN —
  per-thread FMA chains over blocks t/4 + 32 i, wave 1 added to wave 0, a pairwise tree
  over 64 lanes; FMA contraction off elsewhere (the compiler otherwise fuses a leaf into
  the tree). GR down/inject and up are now bit-identical to llama.cpp on every token whose
  input is (layer 0: 30/35 and 32/35, the others follow 1-ulp RMS-norm differences).
  Cost: 68 → 63 tok/s.
- Greedy after this step: chat_think 64/64 (was 10), eos_mid 64/64 vs `-c 1`; code still
  splits at 37 (batched) / 8 (`-c 1`).
- Closed here by decision: the remaining differences are rounding, not error — llama.cpp's
  two paths disagree by as much — and full bit-exactness would cost a TP change and speed.
  Acceptance stays statistical (rounding-level per-layer `cmp`, greedy on the short
  prompts, near-tie margins checked by teacher forcing). What full exactness would take:
  RMS norm (vec path, block 512, `rsqrtf`), GDN conv / l2 norm / delta-net / gated
  norm, attention (f16 KV, flash-attention vec kernel), softmax / top-k / renorm, the f32
  GEMVs (router, shared gate), the fused hc_pre / hc_post kernels, PLE. Two need a TP
  change: ssm_out and attn_output are split over K, and llama.cpp's per-thread chains cross
  the cut, so bit-exactness needs them row-split with the input gathered (one more
  exchange per block); the MoE needs per-expert partials exchanged before the weighting.

**M3 — chunked prefill (built 2026-12-04, `qwen4_prefill.h`).** Chunks of up to 2048
rows through the 40 layers one operation at a time on both cards; the last prompt token
is stepped by the cycle (its logits). `QWEN4_ENGINE=prefill m2_run …` (`qz_qwen4_m3_run`).
- Dense projections: `pf_gemm`; the shared expert's gate | up in one SWI `pf_gemm`.
- Experts: inkling2's grouped GEMM (counting sort, tile lists A / B / C), copied with
  separate gate / up tensors and a SwiGLU epilogue writing the down GEMM's planes.
- GR, GDN conv / l2 norm / gated norm, attention prep, PLE gates: one block per row, the
  cycle's arithmetic. GDN scan: a block per v head, state row in registers, rows in
  decode order. Attention: causal, one block per (row, head), f32 KV (bring-up).
- TP2 sums: `qz_xcopy` of the partials, added in card order, double-buffered.
- Results: chat_short per layer vs M2a at rounding level (layer 0 0.4–1.6 %, last-token
  logits 0.088), greedy 8 / 8. 2050 tokens (chunks 2048 + 1, then the step): equal to
  llama.cpp for 6 tokens (M2a: 7). Last-token logit drift vs M2a (max rel): cycle
  0.126 / 0.093 / 0.398, prefill 0.105 / 0.049 / 0.345 at 128 / 512 / 1024 tokens; at
  1024 the prefill keeps M2a's top token, the cycle does not. Open: whether the 1024 jump
  is a near-tie prompt or real accumulation — check with teacher forcing over several
  long prompts and llama.cpp's own batched-vs-`-c1` spread at 1024 (first item of M3b).
- Speed: 140 tok/s at 2049 rows — not tuned (M3b).

**M4 — QSA beyond 2048.** Side pools in prefill and decode, indexer, top-512 selection
(`topk.h`), −inf mask over the fl9 scan. *Check*: greedy equality vs llama.cpp at 3k and
16k, then 64k; first-divergence dumps at the attention layers if not.

**M5 — MTP.** blk.40 with its experts and HC head; reuse `mvs_verify`/Leviathan with a
per-draft-token selection for its QSA (indices per verify row). *Check*: greedy output
with MTP equals without; seeded sampling distribution checks; acceptance rate and tok/s.

**M6 — serving.** Blobs for prefix cache and seq_store (§3.7), the scheduler's yield
points, batched verify (`mvs_batch`) once single-stream MTP is right. *Check*: the KV
sessions gates already used for qwen35 (cached rows, identical tokens on a repeat,
park/restore under concurrency).

**M7 — tokenizer, dialect, docs.** `TOK_PRES` row for `qwen4` (+ `test-tokenizer-0`
compare), the dialect subclass from the shipped template, README / requirements /
adding-a-model rows, bench numbers vs llama.cpp.

**M8 — later.** Vision mmproj; engram tables in other types; long-context page table
(1M); the QSA gather variant; dense Qwen4-27B when it ships (`n_expert` 0: same engine,
dense FFN); TP4 (HKV 2 does not split over 4 cards — replicate KV or skip).

## 5b. Remaining steps (as of 2026-12-04)

Where things stand: decode (M2b, 63 tok/s at short context) and prefill (M3, 140 tok/s)
both run and agree with M2a and llama.cpp to rounding level up to 2048 tokens. Next, in
order; 1 and 2 are independent of each other.

1. **M3b — prefill speed** (target: thousands of tok/s at 2048-row chunks).
   - First: settle the 1024-token drift noted under M3 (llama.cpp's own spread at the
     same length is the yardstick).
   - Profile a 2049-row prefill with `rocprofv3 --kernel-trace --stats`; record the
     per-kernel split here.
   - Attention: port qwen35's `pf_flash2` (HD 256, register-tiled, f16 K / V) for 8 local
     q heads and 1 KV head. Move the KV cache to f16 (as llama.cpp keeps it) in the cycle,
     M2a and the prefill together; it also halves KV memory.
   - GDN scan: split each head's 128 value rows over more blocks (qwen35's `pf_dn_scan`
     layout: 8 blocks of 16 columns per head, band sums), so the scan uses ~all CUs.
   - Launch count: fuse per-row kernels (mixnorm / lo / mixed, combine + next mixnorm),
     batch the small GEMMs (ba, k, v) into one launch (ink2's `k_pf_dgemm` jobs).
   - MoE: measure the grouped GEMM against mx-llama.cpp's Q8_0 repacked MoE path; adopt
     its tiling if it wins.
   - *Check*: per-layer `cmp` vs M2a unchanged; chunk boundaries 2047 / 2048 / 2049 /
     2050; tok/s logged.
2. **M2d — decode speed** (target: >100 tok/s at short context, flat to 16k).
   - Attention in the cycle: split the positions over all blocks (flash-decoding:
     per-block partial max / sum / output, one combine phase); today 8 blocks serial
     → 7 tok/s at 2k context.
   - GDN step: more blocks per head, state rows coalesced.
   - Barriers: count per layer, merge phases that only need a block-local sync.
   - *Check*: greedy on the short prompts, `cmp` vs M2a, tok/s at 128 / 2k / 16k context.
3. **M4 — QSA beyond 2048** (below). Needed before any prompt over 2048 tokens can match
   llama.cpp; doc_3k / doc_16k are the checks.
4. **M5 — MTP** (below).
5. **M6 — serving**: `create()` stops refusing; the engine behind `qz_ctx`, prefix cache /
   seq_store blobs, scheduler (below).
6. **M7 — tokenizer, dialect, docs** (below).
7. **Cleanup along the way**: commit the M2a / cycle / prefill entry points behind one
   driver; retire `m2_run`'s env switches once serving runs; keep M2a as the reference.

## 6. Risks

- **M2 is the schedule.** GR touches every residual op of a ~2500-line persistent kernel,
  and MoE replaces its FFN in the same pass. Keep qwen35 untouched (separate copy in
  `arch/qwen4/`, ISA-identical `libquartz.so` check for qwen35/inkling2 per
  docs/adding-a-model.md).
- **Pinned 21.8 GB** may be refused or slow to register on this box; fallback is a
  host-side gather into a small pinned staging buffer per round (rows are known one
  step ahead only for decode, so that costs a CPU round trip — measure first).
- **PLE needs token ids on device ahead of the layer-1 mix**, including MTP drafts and
  verify rows; the n-gram window must follow accepted, not drafted, tokens after a reject.
- **QSA under MTP verify**: selection per verify row; upstream disabled compilation for
  the same data-dependence. Fallback: MTP off beyond 2048 until verified.
- **Speed**: 3B active means decode is bound by the per-layer sync and GEMV latency, not
  bandwidth; GR's extra GEMVs (≈ 4 per layer) are on that path. Measure after M2.
