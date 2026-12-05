# DFlash2 for Qwen4-35B-A3B on gfx906

Implement an optional external DFlash2 drafter for the existing Qwen4 Q8_0 TP2 engine. Use the existing `--drafter` entry point and keep the first implementation focused on solo greedy decode. Establish equivalence to plain Qwen4, then measure whether it beats the current default T=2 MTP on two MI50s. The branch starts from local `main` at `99be81c`.

## Checkpoint and reference contract

The local [dzannotti Q8_0 GGUF](https://huggingface.co/dzannotti/Qwen4-35B-A3B-DFlash2-GGUF) is at `build/models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf`. It is 431,124,128 bytes, with SHA-256 `7a6e254e55add62e4b346d1ba40b6c87f0fdeafe2183fe22cfa4b929e36f81a9`. The header contains 81 tensors and declares `general.architecture=dflash`, which Inkling DSpark also uses. Identify DFlash2 using its metadata and tensor families together with the target architecture. [Inkling loader](quartz/arch/inkling2/ink2_dspark.h#L962)

| Property | Local GGUF and upstream contract |
|---|---|
| Draft model | Five causal sliding-attention layers with a 2,048-token window. Hidden size 2,048, FFN size 6,144, 16 Q heads, 2 KV heads, head size 128, RoPE base 10 million. |
| Block | One anchor and seven mask rows. The published mask ID is 248077. Verify the ID and token mapping against the target, including the selector vocabulary of 248,320 entries. |
| Target features | Source config lists `[19,23,27,31,35]`. The GGUF lists `[20,24,28,32,36]` under the converter's input-layer convention. The Qwen4 llama.cpp patch captures `attn_mix.cur` at those input sites. Verify the mapping with tensor dumps before enabling the drafter. |
| Context projection | Concatenate five 2,048-wide feature vectors in checkpoint order, project with `fc.weight` (GGUF dimensions 10,240 × 2,048), then apply `enc.output_norm.weight`. Prepare each draft layer's context K/V with its own weights and positional rules. |
| DFlash2 additions | Dynamic grouped convolutions in the attention and FFN inputs, kernel size 2 and group size 16. The selector uses rank 256 and top 16 candidates per proposal row. Q8_0 matrices include `selector_hidden.weight`, `selector_predecessor.weight`, and `selector_successor.weight`. |

Use the publisher's config for the checkpoint contract, the Qwen4 llama.cpp patch for conversion and capture, and the pinned DFlash2 implementation for the convolution stencil, K/V and query positional conventions, and selector traversal. Record the exact reference revision with fixtures. Compare against the same Q8_0 draft where possible. Measure acceptance separately from correctness because differences in target quantization change acceptance. [RadixArk model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [RadixArk config at cb9d9b2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b2/config.json) · [llama.cpp Qwen4 DFlash2 patch](https://github.com/ggml-org/llama.cpp/pull/33695/files) · [SpecForge DFlash2 description](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/concepts/DFlash2.md)

## Repository layout and implementation precedents

| Decision | Quartz precedent | Qwen4 implementation |
|---|---|---|
| Load and select by target | DSpine and DSpark read `QZ_DRAFTER` in their model constructors and include the draft in preflight. | In [qwen4_model.cpp](quartz/arch/qwen4/qwen4_model.cpp) select the decode mode, validate the external file, and attach its runtime. Extend [qwen4_preflight.h](quartz/arch/qwen4/qwen4_preflight.h) and update the CLI help and mode reporting in [quartz_server.py](quartz/server/quartz_server.py). Keep dispatch in [capi.cpp](quartz/capi.cpp) keyed by the target. |
| Separate draft kernels from the round driver | DSpine splits context, block kernels and run loop across [dspine.h](quartz/arch/qwen35/dspine.h), [dspine_block.h](quartz/arch/qwen35/dspine_block.h) and [dspine_run.h](quartz/arch/qwen35/dspine_run.h). DSpark keeps its draft code together and drives it from the model. | Add `arch/qwen4/qwen4_dflash2.h` for the runtime, loader, context cache and launch code. Split GPU block kernels into `qwen4_dflash2_kernels.h` as they grow. Keep target capture and verification with [qwen4_cycle.h](quartz/arch/qwen4/qwen4_cycle.h) and [qwen4_prefill.h](quartz/arch/qwen4/qwen4_prefill.h). |
| Capture committed target features | DSpine projects five tap planes in prefill and decode. DSpark wires chunk features into its own KV cache and fills it after acceptance. | Capture the exact post-GatedResidual-mix vector used as the attention input. Use the prefill `MIX` and decode/verify `mixed` paths as candidate capture sites. A batched projection consumes chunk taps, and a short projection consumes the anchor and accepted verify rows. |
| Keep target verification architecture-specific | DSpine runs Qwen3.8's trunk verifier, also used in MTP batches. Inkling uses active-row verify tiers, then a different wide verifier for larger batches. | Extend Qwen4's target-only verify path. Reuse its PLE, GDN and QSA code, with small compiled row widths and resource measurements at each width. |
| Keep draft computation close to its weights | Both drafters use Q8 multi-row kernels, rank-local weights, FP accumulation, peer reductions and per-card graph replay. | Build the initial fast path from Quartz's Q8 primitives. Compare TP2 and replicated draft placement only after measuring draft GEMV, KV attention, head and peer exchange costs. |

[DSpine model integration](quartz/arch/qwen35/qwen35_model.cpp#L952) · [DSpark model integration](quartz/arch/inkling2/ink2_model.cpp#L941) · [DSpark kernels](quartz/arch/inkling2/ink2_dspark.h) · [Inkling verifier](quartz/arch/inkling2/ink2_verify.h) · [HIP graph precedents](docs/hip-graphs.md#implementation-and-verification)

## 1. Load and validate the draft

- Parse the companion GGUF on the host before GPU allocations. Validate the variant, tap order, shapes, tensor types and byte extents, causal/window flags, RoPE parameters, mask ID and vocabulary alignment. Reuse [loader.h](quartz/loader.h), [gguf.h](quartz/gguf.h) and [repack.h](quartz/repack.h). Require known compatible formats and report which metadata or tensor failed validation. Include the target tensor names and shapes used by the draft in the load check.
- Follow DSpine and DSpark in borrowing target tensors. Use the target token embedding for the anchor and mask rows and the target output matrix on normalized DFlash2 rows. The target's own four-stream head mixing and MTP projections belong to their respective target paths. Verify embedding scaling, token padding, head ordering and logit handling against the reference on real tokens.
- Extend the Qwen4 per-card memory ledger with draft weights, selector placement, feature staging, draft KV, additional verify rows, and graph buffers. The logical FP16/BF16 draft K/V payload for a 2,048-position cache is 10 MiB total, or 5 MiB per card with one KV head each. Budget extra ring guard rows, padding and any contiguous staging separately. Measure peak and steady-state VRAM at the largest supported target context.
- An explicit valid drafter selects DFlash2 for supported requests. `QZ_PLAIN=1` forces plain decode, and `QZ_QWEN4_MTP=0` controls MTP independently. Start with greedy requests on batched prefill and use the existing MTP or plain path for sampled requests, with an explicit mode in request logs. Document the behavior when `QWEN4_PREFILL=0`. Use the existing ABI for this stage and check both startup and request reporting. The current legacy `dspine` flag represents speculation and by itself cannot distinguish Qwen4 MTP from DFlash2. [Mode reporting](quartz/server/quartz_server.py#L199)

## 2. Capture and maintain draft context

1. Make a deterministic dump of all five feature planes from the reference at a few known positions. Match layer IDs and the mixed 2,048-wide values across Qwen4 chunk prefill, final prompt-token step, single-token decode and verify. Check the attention sites explicitly because the target's four-stream residual has width 8,192 and the GGUF's capture indices use an input-layer convention.
2. Use DSpine's chunk pattern to project tap planes with grouped Q8 GEMM. Keep tap buffers on device. Store the resulting K/V for each draft layer in a bounded window with absolute positions. Pin the reference's position and mask conventions before choosing the ring layout, including the oldest key at block boundaries and the relationship between context and current anchor. Track the committed range and add guard slots if staging or overlap requires them. [DSpine context fill](quartz/arch/qwen35/dspine_run.h) · [Grouped Q8 GEMM](quartz/kernels/pf_gemm.h)
3. Keep verify taps staged per row. Advance committed DFlash2 state only through the accepted target rows, including the anchor under the reference's convention. Rejected rows are scratch. The correction or bonus token becomes the next anchor. Test that accepted rows remain durable across repeated rejection, wraparound, stop, abort and callback refusal.
4. For the correctness milestone, run DFlash2 requests with cold target prefill. Enable prefix reuse after proving that a restored target checkpoint also has the draft's complete required context window. Prefer resident draft-ring range and prefix-lineage checks, with an earlier usable checkpoint or cold prefill when the window was overwritten. Test repeat prompts, divergent suffixes inside the window, long suffixes and full ring wraps. Keep the existing Qwen4 prefix machinery as the owner of target checkpoints. [Qwen4 prefix restore and final token](quartz/arch/qwen4/qwen4_model.cpp#L442)

### Feature comparison workflow

Build the [reference dumper](scripts/qwen4_ref/build.sh) against a pinned Qwen4 llama.cpp with a CPU build. Record the revision and use the same target GGUF on both sides. The reference captures the first `hc_mixed` node at each tap layer, which is the `attn_mix.cur` used in the Qwen4 DFlash2 patch. Both dumpers write the five attention features and the original token IDs. The reference runs the last prompt token in its own step.

```bash
mkdir -p "$REF" "$QUARTZ_TAPS"
"$REF_DUMP" -m "$MODEL" -p "$PROMPT" -o "$REF" -c 2048 -n 0 -ngl 0 --dflash2-taps
QWEN4_DFLASH2_TAPS=1 QWEN4_ENGINE=prefill "$M2_RUN" "$MODEL" "$REF" "$QUARTZ_TAPS" 0
python3 scripts/qwen4_ref/check.py dflash2-taps "$REF" "$QUARTZ_TAPS"
```

Build [m2_run](scripts/qwen4_ref/m2_run.cpp) against the Quartz library being tested. The Quartz runner uses the GPUs. Use a fresh dump directory for `QWEN4_ENGINE=cycle` if checking the single-token path across the whole prompt. The comparator checks row counts and token IDs, then reports worst per-row error separately for the prefill positions and the final token. Its initial relative tolerance is 0.02, matching the existing Qwen4 dump comparator. Calibrate the tolerance on real Quartz dumps before relying on it as a regression gate.

The first TP2 probe used the seven-token prompt `def add(a, b):\n` and CPU llama.cpp at `8c9895f1b`, matching the batch split for each runner. In each mode all 35 Quartz vectors were closest by cosine similarity to the intended reference attention input when compared with adjacent layers and the corresponding FFN inputs. The provisional numerical gate remains open. Worst relative errors were 10.2% for Quartz prefill rows and 11.0% for the final token, and 15.0% and 13.0% for the all-single-token run. CPU llama.cpp itself differed by up to 15.5% between those chunkings on this prompt. The run establishes the tap mapping on this fixture. Establishing numerical tolerances needs a wider set of prompts and a comparison against earlier target intermediates.

Run the CPU DFlash2 oracle on each pair of feature dumps to measure the effect on proposals. It feeds the token-major concatenation of the five feature planes into the same Q8_0 draft context, resets between inputs, and uses the same greedy target anchor and continuation for scoring. Accepted tokens count only the contiguous matching prefix of the seven proposals. This isolates the feature source for one round at the end of each prompt. Quartz target parity, sustained acceptance, and throughput require their own checks.

```bash
OUT="$PROBE" BUILD=build-cpu bash scripts/qwen4_ref/build.sh dflash2_probe
python3 scripts/qwen4_ref/check.py dflash2-probe "$PROBE" "$MODEL" "$DRAFT" "$REF" "$QUARTZ_TAPS"
```

In the first fixed-context run, the paired feature sources produced identical seven-token proposals in all four cases. The CPU target accepted 5/7 for the code prompt with either Quartz capture path, 0/7 for the prose prompt, and 4/7 for the tool-call prompt. These fixtures support continuing with Quartz's mixed attention inputs. They leave the draft's longer-context behavior and speedup open.

### Context projection oracle

Set `QWEN4_DFLASH2_CONTEXT_DUMP` on the CPU probe to dump `inp_g_embeddings` and the five K/V pairs before cache storage. Each case writes separate `llama` and `quartz` subdirectories. Compare a dump with the independent NumPy implementation using the same input features. On the code and tool-call fixtures, with both feature sources, the worst observed normalized error was 0.075% across the 44 tensors. The comparator defaults to 0.2%. [CPU projection](scripts/qwen4_ref/dflash2_context.py)

```bash
QWEN4_DFLASH2_CONTEXT_DUMP="$ORACLE" python3 scripts/qwen4_ref/check.py dflash2-probe "$PROBE" "$MODEL" "$DRAFT" "$REF" "$QUARTZ_TAPS"
python3 scripts/qwen4_ref/check.py dflash2-context "$DRAFT" "$QUARTZ_TAPS" "$ORACLE/1/quartz"
```

For the GPU port, first reproduce the projected context and F32 K/V with a stand-alone HIP probe. Then validate FP16 rounding and address calculation in the TP2 ring, including window wrap. Wire those verified kernels into prompt chunks and accepted target rows after that. Each of these changes can be reviewed and timed with the same fixtures.

The [standalone MI50 probe](scripts/qwen4_ref/dflash2_hip.cpp) reuses the Quartz Q8_0 loader, activation quantizer, and GEMV primitives. It passed 22 tensor comparisons directly against llama.cpp on the code and tool-call fixtures, with a worst relative error of 0.000024%. It passed all 44 comparisons against NumPy with a worst relative error of 0.0055%, including positions near 262,144 and 1,048,576. The initial FP32 RoPE phase exceeded tolerance at 262K. The probe now uses double-precision frequencies and phase while keeping the projected tensors in FP32.

```bash
OUT="$HIP_PROBE" bash scripts/qwen4_ref/build.sh dflash2_hip
flock --exclusive /tmp/quartz-gpu.lock python3 scripts/qwen4_ref/check.py dflash2-hip "$HIP_PROBE" "$DRAFT" "$QUARTZ_TAPS" "$HIP_OUT" 0
```

The [FP16 ring probe](scripts/qwen4_ref/dflash2_ring.cpp) uses those F32 outputs to check one KV head per MI50 across all five draft layers. It compares every K and V element as raw binary16 after each operation, including untouched slots, partial and full rejection, and window wrap. It also checks ties-to-even and subnormal rounding. The writer takes a committed contiguous prefix. The model will own the validity range and prefix lineage when the writer is connected to prefill and verification.

```bash
OUT="$RING_PROBE" bash scripts/qwen4_ref/build.sh dflash2_ring
flock --exclusive /tmp/quartz-gpu.lock env QZ_TP=2 QZ_VIRT=1 "$RING_PROBE" "$HIP_OUT"
```

All eight cases passed bit for bit on both MI50s under the lock. The wrap cases exercised a full window written from an unaligned start, partial commits near 262K and 1M, and a commit ending at the last signed 32-bit position.

### Qwen4 prefill integration

The experimental `QZ_QWEN4_DFLASH2_CONTEXT=1` mode with `--drafter` captures the attention inputs on both cards during each prefill chunk and the final prompt token. It projects tiled rows into one local draft K/V head per card and keeps the prompt's final 2,048 positions resident in FP16. Decode still uses the configured MTP or plain path.

Reuse a target prefix snapshot only when its matching token prefix and the draft's contiguous resident range cover every old row needed in the new prompt's final window. Newly prefetched rows supply the rest of that window. Reject snapshots that would need overwritten draft rows, and truncate the resident range when a matching prefix is restored.

```bash
flock --exclusive /tmp/quartz-gpu.lock python3 scripts/qwen4_ref/dflash2_prefill.py "$QUARTZ_LIB" "$MODEL" "$DRAFT" "$QUARTZ_TAPS" "$HIP_OUT"
```

In the locked TP2 integration run, the 23-token prompt cache matched the standalone HIP output. Warm and cold caches matched bit for bit for an identical short prompt, a changed final token, and a 2,057-token prompt spanning a ring wrap. The warm wrapped request reused 2,056 target rows. A shortened 2,049-token request needed draft rows overwritten by the longer prompt and restarted cold. Its cache matched a fresh cold run. The short warm and cold requests also emitted identical greedy MTP continuations.

## 3. Implement a reference round, then extend the target verifier

### Standalone draft block

The [single-MI50 probe](scripts/qwen4_ref/dflash2_block.cpp) runs the anchor and seven mask rows through the five-layer draft, then projects only the seven proposal rows through the shared target vocabulary head. The [host selector](scripts/qwen4_ref/dflash2_block.py) orders each row's top-16 candidates and applies the low-rank conditional scores using the actual preceding proposal. The attention baseline uses the causal 2,048-position mask and cache-equivalent FP16 K/V. Target verification and TP2 draft placement follow this bring-up.

On the code, tool-call and prose fixtures, all seven proposal IDs matched llama.cpp. Final logits and aligned selector scores differed by at most 0.826% and 0.825%, respectively. The worst chained intermediate differed by 2.538%, while same-input grouped-convolution checks stayed below 0.018%. The checker uses distinct provisional limits of 3% for chained intermediates, 2% for logits and scores, and 0.2% for same-input convolution, with exact proposal IDs required.

A separate 2,048-context-row check changed the first masked value row and got bit-identical output across all 49 tensors. Changing the first visible value row affected attention.

```bash
OUT="$BLOCK_PROBE" bash scripts/qwen4_ref/build.sh dflash2_block
QWEN4_DFLASH2_CONTEXT_DUMP="$ORACLE" QWEN4_DFLASH2_BLOCK_DUMP=1 python3 scripts/qwen4_ref/check.py dflash2-probe "$PROBE" "$MODEL" "$DRAFT" "$REF" "$QUARTZ_TAPS"
flock --exclusive /tmp/quartz-gpu.lock "$BLOCK_PROBE" "$MODEL" "$DRAFT" "$ORACLE/1/quartz" "$BLOCK_OUT" "$ANCHOR" "$PROMPT_ROWS"
python3 scripts/qwen4_ref/check.py dflash2-block "$DRAFT" "$BLOCK_OUT" "$ORACLE/1/quartz" "$ANCHOR"
```

### Fixed-proposal target verification

The [verification probe](quartz/arch/qwen4/qwen4_verify_probe.h) feeds all eight fixed tokens through plain Quartz target steps, then compares the first two or three rows with the existing target-only fused verifier. The direct comparison inspects logits and token picks even after a candidate row that greedy decoding would reject. A separate forced acceptance schedule exercises the device argmax path and lazy replay at zero, partial, and full acceptance. It compares committed GDN convolution history, GDN state, and PLE history with plain steps at the same anchor.

```bash
flock --exclusive /tmp/quartz-gpu.lock python3 scripts/qwen4_ref/dflash2_verify.py "$QUARTZ_LIB" "$MODEL" "$FIXTURES"
```

The TP2 run compared 30 fixed-row picks and 72 picks across consecutive lazy-replay rounds. The three real draft blocks matched the target anchor and accepted 5/7 code, 4/7 tool-call, and 0/7 prose proposals in the serial oracle. All replay picks matched on this schedule, but the committed GDN and PLE buffers differed numerically. Worst normalized maximum error was 11.01% for logits and 14.62% for recurrent buffers across both widths, with the largest recurrent drift in GDN convolution history.

Both fused widths failed the fixed-row gate with MTP drafting bypassed. T=3 picked token 15 instead of 18 at prose position 8, after the first rejection. On the synthetic 2,051-token prompt, both widths picked 460 instead of 687 on the first fully sparse row when fed the same external anchor. The synthetic rows test verifier arithmetic with fixed inputs rather than acceptance on a greedy continuation. Keep serial target steps as the correctness path for draft integration until the fused target verifier passes this gate. Reuse the exact-verifier work when it is ready, then replay these fixtures before widening.

1. Run the fixed eight-row draft block on known context. Validate Q/K normalization, RoPE, sliding causal attention, both grouped convolutions, FFN, final norm and masked-row logits independently. Sweep prompt lengths 1, 2, 2,047, 2,048 and 2,049, then a wrapped window at high absolute positions. Use the same target/tensor seeds for both runners.
2. Implement the selector on the host for initial comparison. Take the global top 16 from the shared target vocabulary projection for each proposed position. Combine the logit with the low-rank predecessor/successor interaction conditioned on the position's hidden state. The first predecessor is the real anchor ID. Follow the pinned reference's greedy conditional path and use a deterministic tie order. Dump candidate IDs, scores, predecessor indices and final draft IDs. Verify quantized near-ties with scores as well as IDs. Treat a whole-lattice search as a separate proposal-policy experiment.
3. Use serial target steps on all proposed rows until first rejection as the bring-up oracle. Then feed external token IDs to the existing Qwen4 target-only `verify()`, starting at T=2 for fused parity. Qwen4's verifier currently supports T=2/3 and sizes several activation planes, mailboxes and replay buffers from `Q4_TMAX=3`. Separate target verification capacity from MTP proposal/catch-up capacity so widening DFlash2 does not widen MTP scratch or compile in larger MTP bodies. Keep verifier allocations available when DFlash2 is active with MTP disabled. [Current verifier](quartz/arch/qwen4/qwen4_cycle.h#L4450)
4. Bring up T=4 and T=8 as explicit tiers, testing partial rounds or smaller dispatches near context or output limits. A T-row verify processes an anchor and T−1 candidates. Keep the contiguous accepted prefix and choose the next token from the first rejecting row or final verify row. Preserve normal C API emission, stop, abort and callback semantics. Preserve exact lazy replay/commit behavior for GDN convolution and recurrence, PLE history and positional attention/QSA rows. Include n-gram lookup at row boundaries, a half-filled QSA group, the dense-to-sparse transition and resumed decode after either full acceptance or first-row rejection.
5. Treat T=2, 4 and 8 as independently gated. The existing experimental Qwen4 T=3 MTP has a documented greedy mismatch, so first isolate verifier versus proposer/state effects with external fixed candidates and consecutive rounds. Compare verified row picks and recurrent state to serial target replay even when an accepted token happens to match. Enable only tiers that pass parity. [MTP settings](docs/configuration.md#environment) · [Qwen4 MTP round](quartz/arch/qwen4/qwen4_model.cpp#L314)

### Live draft with serial target steps

`QZ_QWEN4_DFLASH2_SERIAL=1` enables the experimental greedy path with `--drafter`. The live and standalone paths share the eight-row block kernel sequence. The live path reconstructs the chronological FP16 draft context on rank 0, uses the target's two existing vocabulary shards, and scores the global top 16 on the host. Draft K/V advances with each target step over committed tokens. At rejection, the next anchor is the target's pick and the unaccepted draft suffix is discarded.

The mode is a correctness reference. Draft attention uses host staging and each emitted token still requires one plain target step when the request continues. The production throughput work remains TP2 draft placement, device selection, and a fused verifier that passes serial parity.

```bash
flock --exclusive /tmp/quartz-gpu.lock python3 scripts/qwen4_ref/dflash2_serial.py "$QUARTZ_LIB" "$MODEL" "$DRAFT" "$FIXTURES"
```

On two MI50s, the live first-round proposal IDs matched all seven standalone IDs on code, tool-call, and prose. The standalone code fixture also reproduced all 49 tensors bit for bit after the block extraction. The C API run matched 12 plain-greedy output tokens on each of the three real prompts and on the wrapped and shortened synthetic prompts. The wrapped run accepted all seven candidates in one round and continued into the next. The shortened prompt exercised a cold restart after ring eviction, then reused 2,048 rows after reseeding. Output limits, a stop ID on an accepted candidate, callback refusal, abort, and retry all passed.

## 4. Optimize for MI50

The [TP2 draft block](quartz/arch/qwen4/qwen4_dflash2_fast.h) reads each rank's FP16 ring directly and merges the vocabulary top 16 on-device. Its split-window attention follows DSpine's tiled reduction. Its DPP reductions and vectorized Q8 weight loads follow DSpark. The standalone benchmark measured 1.19–1.23 ms median per draft block with graphs on the three short fixtures, and 1.36–1.41 ms with direct launches. The seven proposals matched the standalone reference in both launch modes. Serial decode uses this block by default. Set `QZ_QWEN4_DFLASH2_REF=1` with serial mode to recover the original draft implementation.

The initial warmed 100-token coding run measured 153.0 tok/s plain, 217.2 tok/s MTP T=2, 226.2 tok/s DFlash2 T=4, and 137.2 tok/s DFlash2 T=8. T=4 and T=8 disagreed with plain at output tokens 32 and 7 respectively, so their speeds describe experimental runs. In the initial fused binary, gfx906 metadata reported 59 dense and 117 sparse VGPR spills for T=4, rising to 411 and 510 for T=8. The wider attention schedule also had more tasks than its 60 resident blocks, leaving some work unassigned. The corrected schedule strides the remaining split-K reductions and assigns QSA work to resident blocks. Fused mode stays opt-in and its default width is four.

After the scheduling fix, T=4 reached 230.8 tok/s with 70 of 87 proposals accepted. T=8 reached 114.0 tok/s after running the missing attention work. The first divergences from plain remained at tokens 32 and 7. The corrected gfx906 build still has 407 dense and 464 sparse VGPR spills at T=8, versus 55 and 110 at T=4.

An isolated build adapted the exact arithmetic from `4f3799b` to the wider verifier. The wider shared-expert gate reads each row's global mixed activations because only the short tiers stage them in LDS. On the coding benchmark, exact T=4 matched its own plain build for all 100 tokens and reached 212.2 tok/s versus 152.7 tok/s plain. Its plain build changed the existing branch's output starting at token 2. That arithmetic change stays isolated from the branch and the existing plain decoder remains the parity oracle.

```bash
OUT="$DRAFT_BENCH" bash scripts/qwen4_ref/build.sh dflash2_bench
flock --exclusive /tmp/quartz-gpu.lock python3 scripts/qwen4_ref/dflash2_coding_bench.py "$QUARTZ_LIB" "$MODEL" "$DRAFT" dflash2_t4
```

| Work | Pattern to follow | What to measure |
|---|---|---|
| Draft dense projections | Start with eight-row Q8 GEMVs that stream each weight tile once, fusing activation quantization and compatible Q/K/V or gate/up work when profiling supports it. Reuse existing gfx906 dot and DPP reductions. Keep small norm and convolution tensors in the precision indicated by the GGUF/reference. | GPU time per layer, effective bandwidth, VGPR/LDS pressure, spills and occupancy. [DSpine block](quartz/arch/qwen35/dspine_block.h) · [DSpark block](quartz/arch/inkling2/ink2_dspark.h) · [Shared GEMV](quartz/kernels/gemv.h) |
| Draft attention and placement | Use one KV head and eight Q heads per card initially. Shard Q/K/V, output and FFN as in DSpark. Reuse stable split-window softmax and reduce output/down partials through Quartz's link primitives. Qwen4's target QSA serves target verification; this checkpoint uses its own dense sliding GQA. | TP2 resident memory, split-window attention cost, peer latency, and whether a replicated-backbone alternative can pay for the extra weight traffic. [DSpark TP and attention](quartz/arch/inkling2/ink2_dspark.h) · [Link](quartz/core/link.h) · [Exchange](quartz/kernels/xchg.h) |
| Vocabulary and selector | Stream the two target vocabulary shards across proposal rows, skip anchor-row projection once parity is confirmed, and emit the local top 16 for a global merge. Gather selector rows by global token ID after the merge. Prototype replicating the selector tables for simple random gathers, then compare against owner-sharded gathers if memory or bandwidth dominates. Score transitions on device and traverse the small conditional chain there. | Head and top-k time separately from selector gathers and scores. Compare transferred bytes and placement cost. [Qwen4 MTP vocabulary kernel](quartz/arch/qwen4/qwen4_cycle.h#L3201) · [Top-k kernels](quartz/kernels/topk.h) |
| Verify width | Follow Inkling's short/long verify tiers. Profile wider Qwen4 weight reuse against pressure in dense and QSA bodies. If an eight-row specialization spills or loses to the four-row tier, measure tiled/split-row execution before adopting it. Keep the DFlash2 proposal block at its trained width until comparing a shortened block against the relevant reference semantics. | Verified rows/ms, emitted tokens per round, end-to-end tok/s and occupancy at short/long contexts. [Inkling target tiers](quartz/arch/inkling2/ink2_verify.h#L1177) · [Qwen4 verifier](quartz/arch/qwen4/qwen4_cycle.h#L2077) |
| Launch overhead | After direct-launch parity, use the DSpine/DSpark capture pattern. Keep pointers stable and put anchor, position, lengths and round token in per-card metadata. Use monotonic peer flags for P2P graph replay and the existing direct-launch path for host-staged links, failed graph checks or `QZ_NO_GRAPHS=1`. Baseline with one draft-to-verify handoff, then eliminate host synchronization only where the PLE row preparation and peer dependencies are preserved. | Direct versus captured GPU and host time, graph replay parity, and launch count. [HIP graph notes](docs/hip-graphs.md#implementation-and-verification) · [Graph check](quartz/core/graph_check.h) · [Qwen4 MTP handoff](quartz/arch/qwen4/qwen4_cycle.h#L4487) |

Keep fixed DFlash2 selection for the initial benchmark. If the measured split between code and prose justifies an automatic policy, reuse [core/switch.h](quartz/core/switch.h) for rolling rate windows, probes and logging. Use DSpine's handoff checks as a reference and test MTP catch-up plus DFlash2 context maintenance in both directions. Compare against always-MTP and always-DFlash2 before enabling a switch. Leave trigger choices and state transitions with Qwen4. [DSpine switch](quartz/arch/qwen35/qwen35_model.cpp#L306) · [Inkling rate switching](quartz/arch/inkling2/ink2_model.cpp#L625)

## Shared code worth considering

- **Use existing shared primitives directly.** The Q8 loader and GEMV/GEMM, link and exchange, top-k kernels, graph capability check, round logging and switch timing already have meaningful boundaries. Reuse the common sampler and [spec_accept.h](quartz/core/spec_accept.h) if sampled DFlash2 lands.
- **Consider a shared top-k shard merge.** DSpine's device merge already sorts a handful of per-card top-16 candidates and breaks ties by lower token ID. Extract the merge body near [kernels/topk.h](quartz/kernels/topk.h) if DFlash2 can consume the same rows. DFlash2 needs both IDs and scores. Keep peer waits and the selector at their call sites. Check ties, rank-local ID translation and padded vocabulary before changing callers. [DSpine global merge](quartz/arch/qwen35/dspine_block.h#L806)
- **Consider a small per-device graph lifecycle helper.** DSpine uses one chain with its own split logic, and DSpark caches distinct shapes and modes. If both and DFlash2 need the same HIP handle ownership and instantiate/reset sequence, extract only that lifecycle in a separate change with direct/graph parity across architectures. Leave capture bodies, metadata, widths, stream rotation and peer flag protocols at their call sites.
- Keep target tap selection, draft cache validity, TP tensor maps, verifier replay and mode policy in their architecture directories. Revisit sharing a range check for a resident sliding window only if DSpine, DSpark and Qwen4 implement the same absolute-position and lineage rules.

## Validation and release gates

| Gate | Evidence |
|---|---|
| File and reference | Valid file and deliberate invalid or mismatched files. Pin the tuning build and hashes. Match mixed tap tensors, context K/V, per-layer draft outputs, logits, top 16 and selector decisions against the reference within measured precision tolerances. |
| Target correctness | Same greedy token IDs as Quartz plain decode at each enabled verify width. Include zero, partial and full acceptance, callback refusal, stop tokens, abort and retry, output/context limits, QSA group boundaries, long-context recurrence, cold and warm prefix paths, and an unrelated request after prefill cancellation. Check default Qwen4 MTP and plain baselines and smoke-test DSpine and DSpark if shared helpers move. |
| Performance | A/B against plain and default T=2 MTP on two MI50s with identical target, prompts and settings. Use code/tools, prose and mixed prompts at short context, the QSA transition, roughly 36K/71K, and 262K where memory permits. Record prefill/TTFT, per-phase decode timings, acceptance histogram, emitted tokens per round, decode tok/s and peak VRAM. Separate cold and prefix-reuse runs and use [round_log.h](quartz/core/round_log.h) for round-level comparisons. Report host-staged results only for the path actually exercised. |
| Serving | Confirm CLI load/error precedence and reported decode mode, then document command, supported configurations and measured performance in [requirements.md](docs/requirements.md), [configuration.md](docs/configuration.md), [server.md](docs/server.md) and [architecture.md](docs/architecture.md). |

Sampled DFlash2 follows greedy parity and a measured speedup. It requires the exact conditional top-16 proposal distribution for each actual predecessor, including zeros outside the candidate set, independent proposal RNG, and target acceptance/residual sampling over the same token IDs. Reference DSpark's per-step proposal retention and Qwen4's target sampler. Test distributional agreement with plain decoding and seed repeatability within the new mode. Batch integration follows separately with per-stream draft state and the Qwen4 sequence-store work. [DSpark sampled acceptance](quartz/arch/inkling2/ink2_model.cpp#L248) · [Qwen4 acceptance](quartz/arch/qwen4/qwen4_model.cpp#L513)
