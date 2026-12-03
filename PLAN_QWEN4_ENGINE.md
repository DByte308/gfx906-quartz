# Qwen4 engine plan — what qwen35 and inkling2 already give us

Status: plan only; the phase 1 skeleton (probe) is built, no engine code yet. Companion to PLAN_QWEN4.md (the spec, the math, the
phases); this one is the implementation inventory: what to copy, what to port, what is
genuinely new, what is blocked on the first real file, and how each piece gets tested.
Written after a code-grounded pass over `quartz/arch/qwen35/` (the fast hybrid engine
this project is built around) and `quartz/arch/inkling2/` (the MoE engine).

## 1. Reuse inventory

| Component (file) | What it gives | Phase | Verdict |
|---|---|---|---|
| GDN cycle math (`qwen35_cycle.hip` phases A/B/F, `qz_dn_commit`, conv windows) | the recurrent layers end-to-end: conv1d(4), l2norm, chunked delta-rule state, commit | 2 | **copy, one activation change**: y_gate silu → sigmoid (§3a) |
| GDN prefill (`qwen35_prefill.h`: `pf_conv_prep`, the DN scan, `pf_conv_snap`/`commit`) | batched recurrent prefill + mid-chunk snapshot staging | 2 | **copy**, widths from GGUF |
| Full attention (`qwen35_flash9.h/9c.h`) | fl9 split-K attention with per-(row, head) partials, replay, sigmoid output gate epilogue | 2-3 | **copy as-is** (gate already sigmoid); QSA adds a selection mask/gather in front |
| KV arena + 64-position pages + ptab (`qwen35_hparams.h` row layout, engine) | page tables, restore-by-position, the whole paged KV discipline | 2 | **copy**, new subpage count (~22 for 40 layers+MTP); 64 % 4 == 0 keeps QSA groups inside pages |
| MTP verify + sampling (`mvs_fl9.h`, `mvs_verify.h`, `mvs_batch.h`, cross-card top-16 in `qwen35_engine.h`) | multi-stream verify, Leviathan speculative sampling, batched decode of 2-3 requests | 6 | **copy the machinery**, new nextn block content (full layer, own expert bank, raw hc-wide head input) |
| Drafter switch + triggers (`qwen35_triggers.h`, `sw` in `qwen35_model.cpp`) | MTP/DSpine switching by content regions | 6 | **pattern reuse**; DSpine weights do not transfer (GR changed the residual) |
| Prefix cache blobs (`core/prefix_cache.h` + the dn/cs staging pattern) | snapshot slots, `reset/restored/chunk/sync` hooks, message-boundary reuse | 2 | **copy the machinery**, new blob contents (below) |
| Parked sequences / time slicing / scheduler (`core/seq_store.h`, `core/sched.h`) | concurrent serving, batch slices, park/restore | 2 | **as-is** (arch-neutral; we supply state copies) |
| Chunked prefill GEMMs (`kernels/pf_gemm.h`, `pf_gemm_sm.h`) | batched Q8 GEMM/quant for 2048-token chunks | 2 | **as-is**; GR widens activation rows 4× |
| MoE decode inside the persistent kernel (`ink2_cycle.h`: `c_router`, top-N rank in LDS, expert gate\|up GEMV with LDS staging, expert-pair quad downs) | experts served without leaving the persistent kernel — the inkling2 trick | 4 | **port**: retune widths (35B expert count/used), add shared expert + merged `ffn_gate_up_exps` pairs |
| Grouped expert prefill (`ink2_prefill.h`) | grouped GEMM over experts per chunk | 4 | **port** |
| Expert bank TP split (`ink2_tp.h`) | per-card expert banks, replicated router | 4 | **port**; MTP block gets its own bank (phase 6) |
| Device primitives (`kernels/dev.h`, `gemv.h`, `topk.h`, `xchg.h`) | DPP/wave sums/int8 dot, small-K GEMVs, **top-k selection (the QSA block picker)**, peer exchange | 2-3 | **as-is**; `topk.h` is the QSA selection kernel we already own |
| Vision (`vision/qwen3vl.h`) | the Qwen-family ViT encoder + resize | 7 | likely **near-copy** behind a new `clip.projector_type` |
| Tokenizer (`tokapi.cpp` TOK_PRES) | byte BPE; qwen4 pre = qwen35 regexes + `ignore_merges`, clean_spaces off | 7 | one new `TOK_PRES[]` row |
| Server dialect (`server/dialects.py` `Qwen` class) | reasoning/content/tool-call parsing | 7 | **subclass** against the merged Qwen4-35B-A3B jinja |
| Preflight + mem ledger (`mem.h`, `preflight.h`, `qwen35_preflight.h`) | per-card estimate + refuse with the largest fitting ctx | 2 | **copy shape**, new terms (GR weights, MTP expert bank, PLE table, QSA pools) |

## 2. To build (genuinely new — the delta no arch in the tree has)

1. **GR state and kernels** (phase 2, critical path, math verified in PLAN §3a + `qwen4_gr_check.py`):
   - 4-stream residual state in the cycle: phase A (norm+mix for the attention block),
     phase G and J (combine inject), phase-J's `xprev` becomes the stream set.
   - mix = K 20480→320 GEMV + silu(/hc) + K 320→20480 GEMV + sigmoid + weighted mean;
     combine = K 20480→4 GEMV + 2·sigmoid(/hc) + inject; per-branch Gemma norm with the
     converter's (1+w) fold; the merged `hc_*_down_inject` tensor runs both GEMV's rows
     in one pass (20480×324) — the same trick llama.cpp's graph uses.
   - prefill: rows widen to [M, 4×D]; the mix down-proj is the only new large-K GEMM.
   - the **final mix-only mixer** (`output_hc_*`) replaces output_norm.
   - `h_nextn`: the raw hc-wide residual *before* the final mixer, 4×D wide, un-normed.
2. **QSA** (phase 3):
   - indexer q/k GEMVs (`indexer.{q,k}_proj`, per-head norms);
   - the side pool: 2 rows (raw | pooled) per 4-token group per attention layer, plus the
     MTP layer; maintained in prefill chunks and decode; joins the snapshot/park blobs;
   - per-token scores (relu, summed over indexer heads, 1/√256) and top-512-complete-group
     selection with `topk.h`; trailing partial group always appended;
   - attention over the selection — **start with llama.cpp's approach** (a -inf mask over
     the existing full scan, semantically identical, zero new flash9 surface), add the
     gather variant as a measured optimisation.
3. **MoE widths** (phase 4): inkling2 machinery retuned to the 35B config once known;
   shared expert + router (`ffn_gate_inp[_shexp]`), merged gate|up expert pairs.
4. **PLE** (phase 5, provisional): the hashed n-gram table (load, row-shard across cards,
   VRAM-or-host decision from its real size), `ple_{key,value}` projections, dilated conv,
   n-gram + conv state in the blobs, `ple_eos/image_token_id` at message boundaries;
   applied to the raw streams *before* the attention GR mix.
5. **nextn MTP head** (phase 6): `enorm(e)`×hc ‖ `hnorm(h)` per stream → `eh_proj` per
   stream; the block's own HC mixer (`nextn.hc_head_*`); own expert bank on MoE.
6. **hparams + TP slice + preflight** for the new tensor families (pinned names, PLAN §4).
7. Vision encoder, dialect subclass, tokenizer pre row, docs/bench (phase 7).

## 3. To discover (blocked on the first real GGUF; the probe answers in one run)

Partly answered by the Flash-Next probe (PLAN_QWEN4.md §4a): QSA weights ship in this
family (4 × 128 indexer heads, BF16); the layer layout may come as
`full_attention_interval` instead of `recurrent_layers`; tensors may come split or merged;
the tokenizer pre may be `qwen35` or `qwen4`; the PLE table is ~320 M × 160 (host-resident,
lazy gather — never VRAM). Still open for the 35B-A3B itself:

- The 35B-A3B config: layer count (40 in llama.cpp's type table, but confirm), hidden,
  heads, GDN dims, expert count/used, FFN widths, indexer head count / budget / ratio,
  PLE present? (community reporting says a large PLE table), hc params (4/320 expected).
- Whether the checkpoint ships QSA indexer weights at all (issue #31072's open question).
- PLE table size (pins the VRAM-vs-host decision), MTP expert bank size at 35B scale.
- Q8_0 GGUF availability with the MTP block kept; mmproj projector type; video support.
- Tokenizer: pre `qwen4` and vocab on the real file; `ignore_merges` behavior in tokapi.
- The released HF chat template vs llama.cpp's compatibility jinja (dialect details).
- Whether attention layers are the (i+1) % 4 == 0 pattern or `recurrent_layers` differs.

## 4. To test (the validation ladder, in order)

1. **Oracle first**: fetch the local llama.cpp clone to 74e7f446+ (it is at 2026-09-12,
   without qwen4exp) and rebuild —
   `llama-cli` greedy tokens + per-layer hidden dumps are the reference for every step.
2. GR-only bring-up at ctx ≤ 2048, where QSA degenerates to full attention: greedy tokens
   and first-divergence hidden states vs llama.cpp on the same GGUF.
3. MoE FFN on: same ladder (dense FFN if a dense file lands first — same block).
4. Long context: QSA active (> 2048), first at ctx ~4k, then ≫ budget 2048; compare
   against llama.cpp's masked-full-scan output (identical semantics, so mismatches are
   our bugs, not tolerance).
5. MTP: greedy equivalence of drafted vs plain decode; Leviathan distribution checks
   with seeded sampling; acceptance-rate curves (the go/no-go for shipping spec decode).
6. Prefix cache: snapshot/restore equality (cached row counts + identical tokens on a
   repeated prompt); park/restore under concurrent serving.
7. Shared-code discipline (docs/adding-a-model.md): ISA-identical `libquartz.so` builds
   for qwen35/inkling2 across the port — `hipcc --cuda-device-only -S` per TU, normalised.
8. Bench on 2×MI50: decode tok/s vs llama.cpp (plain, MTP, MoE), prefill MB/s, VRAM
   ledger vs preflight; README + requirements rows from the measured numbers.

## 5. Risks worth writing down now

- **Phase 2 is the schedule**: GR touches every residual op in a 2500-line persistent
  kernel; everything after it is additive. Budget it like the qwen35 port itself.
- The 4× prefill row widening may hit the exchange-buffer sizing (`qz_xbufs`) and the
  prefill GEMM tiling — measure early, in phase 2 not phase 4.
- MTP with its own expert bank makes the draft head expensive at MoE scale (Flash-Next:
  ~2.8 GB Q8_0); acceptance rate must justify it, and preflight must refuse gracefully.
- PLE is the only subsystem with no in-tree precedent; prototype its state cost against
  a synthetic table before wiring it into blobs.
- No weights yet: every number above the merged spec is a placeholder until §3 resolves.
