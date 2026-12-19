# Mistral5: optimization directions

Written 2026-12-19, after prefill ISA round 3 (`mistral5-isa3` at `9fd2947`, not merged yet).
Ranked by expected gain over risk. Each item says which class of change it is:

- **Exact:** bits unchanged. Only scheduling, layout, transport or work placement changes.
- **Order:** the summation order changes. `m5_order.h`, R1 and both CPU oracles must follow.
- **Precision:** the arithmetic changes. It needs a maintainer decision with measured speed and drift
  (plan decision log, 2026-12-19, "precision changes are proposals").

## Where the time goes now

**Prefill.** One 2,048-row chunk, card 0, `rocprofv3` kernel trace, MTP off, before round 3:

| Stage | ms | Notes |
|---|---:|---|
| Dense Q8 GEMM | 321 | 10.9 T MAC/s; dot4 ceiling 20.7 measured at 110 W |
| MoE MMQ | 270 | 6.7 T MAC/s; the ≤16-token tail kernel alone is 59 ms |
| Exchange, HC, norms | 121 | push 81 ms, now fused into the GEMM epilogues (round 3) |
| GDP | 105 | scan 54, prepare 32, conv 15 |
| MQA + indexer | 62 | dense path; round 3 retiled it (2K MQA 63 → 52 ms) |
| Router, routing | 47 | FP32 `router_gemm` 37 ms |
| Q8 packs | 14 | partly fused into `finish_sum` in round 3 |
| GPU idle between kernels | 46–70 | cross-card sync points |

After round 3, measured by me end to end with greedy tokens equal to before:
2,224 / 2,104 / 1,996 tok/s at 2,048 / 4,096 / 20,000 tokens (before: 2,139 / 1,973 / 1,827).

**Decode, MTP round.** Step 07b profile, µs, card 0:

| Phase | Short prompt | After 54K |
|---|---:|---:|
| Draft head and winner | 1,258 | 523 |
| Draft total | 1,650 | 2,009 |
| GDP | 3,021 | 3,001 |
| MQA and indexer | 443 | **9,524** |
| Dense and HC reads | 2,820 | 2,798 |
| Router and latent path | **3,796** | 3,922 |
| Low2 up + down | 1,800 | 1,872 |
| Exchange and HC write | 2,187 | 1,025 |
| Verify grid barriers | 860 | 929 |
| Verify total | 15,499 | 23,655 |

## Prefill directions

### P1. Stop replicating the indexer across the two cards. Exact.
Both cards score every key for every query row, and only the selected index lists are used.
Split the query rows between the cards, then swap the index lists (2,048 rows × 2,048 int32 =
16 MB per layer, about 0.6 ms over P2P). Each row's scores and selection stay bit-identical.
- Gain: about half the indexer time. At 53K that is roughly −90 ms per chunk.
- Risk: low. It only changes placement and transport. Watch the order of the swap against the
  `available`/`delivered` barriers.
- The same split applies to **decode** (D1).

### P2. Low-precision first pass with exact rescoring. Exact selection.
Score all keys with `v_dot4_i32_i8`: quantize the query once per row, and give the keys a
per-position INT8 copy or quantize them per tile. Compute a rigorous per-score error bound
(Σ|q_i||k_i| times the quantization step). Discard keys whose upper bound is below the
cutoff's lower bound. Rescore the remaining band in exact FP32 and run the existing radix
select on the exact scores.
- The selected set equals today's, so R1 and the oracles are untouched.
- Gain: depends on the width of the ambiguous band, which must be measured per layer at
  4K / 32K / 53K before building the kernel.
- The plain INT8 or FP16 indexer is the **precision** variant. It flips keys near the cutoff
  (FP16 query: a few per row; INT8: possibly tens to hundreds of 2,048). It also leaves llama.cpp's
  arithmetic: this llama.cpp's CPU F16 dot keeps the query in FP32 (`vec_dot_type = F32`). Only
  as a flagged proposal, with flips per row, R0 cosine (≥ 0.9998) and long greedy agreement measured.

### P3. Exact FP32 attention closer to peak. Exact.
The round 3 kernels run at about 3 TFLOPS, about 30% of the FP32 FMA ceiling at 110 W
(about 10.4 TFLOPS). There is room for about 1.5–2× without touching precision, which matches
the FP16-QK proposal's gain.
- FP16 QK (`v_dot2_f32_f16`) is **not recommended**. It is a precision and order change in
  one: `v_dot2` pairs adjacent elements, which breaks the stride-32 chains. It is only checkable if
  the instruction's rounding is emulated bit for bit on the CPU. And the exact route reaches the
  same 20–30 ms per sparse chunk.

### P4. MoE tail bucket. Exact, as long as the per-expert order stays tile-independent.
`moe_mmq_16x64` takes 59 ms per chunk (22% of MoE GEMM time). Its inner loop is 42% math,
with 41 waits per loop.
- First measure the routing histogram per layer: how many jobs land in each of the 64/48/32/16
  buckets, and how many padded rows each bucket wastes.
- Then try moving the thresholds, so tails of 9–16 tokens run in the 32 kernel, or give the
  16-token kernel more output rows per block.

### P5. Idle gaps. Exact.
Before round 3, 46–70 ms per chunk passed with no kernel running on a card, against 7–31 ms
for Qwen4. Re-measure after the fused push, which removed 100 launches. Then go through the
remaining host-side syncs and event barriers one by one.

### P6. Dense GEMM. Exact.
- Both `m5_gemm_128x64` and Qwen4's `p4_gemm` run at 9–11 T MAC/s, and their outputs are
  bit-identical. `block32_fma` costs 3 extra VALU instructions per 8 dot4, which caps any
  kernel at about 73% of the dot4 ceiling (about 15 T MAC/s). Today's kernels are at about
  70% of that.
- Cheap fix: choose the kernel per shape. `p4_gemm` is 11% faster at 3072×768 (GDP out) and
  4% faster at 2048×3072. Saves about 4 ms per chunk.
- Deeper fix: both kernels use 127–128 VGPRs and get only 2 waves per SIMD. A tile that fits
  ≤ 84 VGPRs (3 waves) is the remaining structural lever. It is hard; expect +5–15% on the
  stage if it works.
- Qwen4 gets the reverse for free: `m5_gemm_128x64` on its qkv_gate is 8.7% faster and
  bit-identical, about −7 ms per Qwen4 chunk.

### P7. GDP prepare and scan. Exact.
`gdp_prepare` takes 32 ms; its inner loop is 5% math, with 82 branches and mostly integer
work. `gdp_scan` takes 54 ms; its loop is 13% math, with 26 waits and 4 barriers.
- Both are latency-bound. The 8-token WY grouping is fixed by order, but staging, branching
  and LDS traffic are not.
- Round 3 has bench files for this (`bench_gdp_bw`, `bench_gdp_scan2`) but no commit yet.

### P9. Precision proposals already open (maintainer)
- **Q8 router:** about −34 ms per chunk. It may change expert picks near the cutoff.
- **FP16 exchange payloads:** less valuable now that the push is fused. Only the out
  projection, which is shorter than its own transfer, still waits on the link. Re-measure before
  deciding.

## Decode directions

### D1. Split the decode indexer across cards. Exact.
At 54K, MQA plus indexer is 9.5 ms of a 23.7 ms verify round, the largest decode phase at long
context. The indexer is replicated. Splitting the key range between the cards and merging the
top-2,048 candidates exactly halves the scoring. The merge must reproduce the radix select and
its tie rule. Expected −3 to −4 ms per round at 54K, about +15%.

**Within each card as well: split-KV decode and an L2-resident top-k.** Llaminar's NemoChonk
PR ([Llaminar/llaminar#119](https://github.com/Llaminar/llaminar/pull/119), open, unreviewed,
self-reported numbers) loses only about 3 ms per token going from 2K to 62K on 4× MI50
(9.18 → 12.18 ms, no MTP). Our verify round loses about 8 ms by 54K. Its decode attention splits
the KV range over 16 waves per head (flash-decoding style) and keeps the decode top-k in L2. It
is the same silicon, so that gap is ours to close.
- Split the index scoring and the 2,048-key attention over many workgroups per card, then
  combine partials in a fixed order. The selected set and the attention sums stay exact if the
  combine order is fixed and R1 follows it (an **order** change for the attention sums, free).
- Keep the per-step score buffer and radix histogram L2-sized: at 54K the scores are 216 KB per
  query row.
- With the cross-card split, expected to take most of the 9.5 ms phase at 54K, so long-context
  decode could gain +25–35%, not just +15%. Measure the phase before and after.

### D2. Router and latent path. Exact.
3.8 ms of a 15.5 ms short round, more than the Low2 expert GEMVs themselves (1.8 ms).
Reading the FP32 router (174 MiB per card) costs only about 0.2 ms of that. Profile this
phase by kernel section first: latent down, top-10, normalization, latent up, shared
expert, sums.

### D3. Smaller draft vocabulary for MTP. Draft-only.
From the Basalt comparison: repack the output head so that each card's first rows hold the
most frequent token IDs. The draft reads only that region; the verifier reads the whole head.
- Measured cost of today's draft head: 1.26 ms of a 17.4 ms short round (0.52 ms of 25.9 ms at
  54K). A 16K-ID region cuts it to about 0.08 ms, so +4–7% short and +2% long, minus any lost
  acceptance. Offline sample: the draft was unchanged on 57/58 tokens at 16K.
- Correctness: final output cannot change, because the verifier decides. But:
  - The 07a check "NextN = R1 = CPU" needs a matching restricted-vocabulary mode in R1 and
    the CPU tool.
  - Ties, keyed sampling and the winner reduction must keep using the **original** token IDs
    after the row permutation. Lower ID wins on ties.
  - The head and the embedding are separate tensors (both 816 MiB Q8_0), so the permutation
    touches only `output.weight` and its row-to-ID map.
- Measure acceptance over a real session (Pi corpus), not 58 tokens, before deciding the region size.

### D4. BF16 storage for the router. Exact.
Verified on our GGUF: all 29 router tensors (45,613,056 weights) have zero low 16 bits, so
BF16 storage plus a 16-bit shift rebuilds the exact FP32 values.
- Saves 87 MiB per card, about 7,900 more context positions at 11.25 KiB each.
- Decode reads 87 MiB less per round: about −0.1 ms.
- The prefill router is compute-bound (about 5 TFLOPS), so widen in the LDS staging and check
  that `router_gemm` doesn't slow down.
- Low risk, small gain. Worth doing for the memory.

### D5. Exchange, HC write and grid barriers. Exact.
2.2 ms plus 0.9 ms per short round. Fusing in the round-3 style (writing from the producing
phase) is worth trying in the megakernel as well.

## Decode ISA: Mistral5 megakernels against Qwen4

This is static analysis only, with no new timings. Both builds were compiled from `mistral5` at
`a245952` (round 3 doesn't touch decode) with `-O2 --offload-arch=gfx906 -gline-tables-only`.
Instructions were mapped to source through the line tables. Kernels compared: `m5_cycle` (one
token), `m5_verify<2>` (the MTP verify round) and `m5_draft` (the NextN draft), against
`q4_cycle<1,false>`, `q4_verify<2,false,false>` and `q4_mtp_cycle<2,false>`.

| Kernel | VGPR | LDS | Scratch | Static instrs | Spill stores / reloads | dot4 | FP32 FMA |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m5_cycle` | 128 | 23.5 KB | 376 B | 16.8K | 92 / 127 | 280 | 615 |
| `q4_cycle<1>` | 128 | 34.1 KB | 284 B | 18.3K | 70 / 122 | 276 | 848 |
| `m5_verify<2>` | 128 | 26.4 KB | **592 B** | 25.0K | **145 / 339** | 624 | 1,138 |
| `q4_verify<2>` | 128 | 36.2 KB | 52 B | 23.4K | 16 / 37 | 624 | 1,258 |
| `m5_draft` | 85 | 23.5 KB | 40 B | 12.8K | 0 / 0 | 204 | 310 |
| `q4_mtp_cycle<2>` | 128 | 50.7 KB | 44 B | 22.4K | 14 / 10 | 348 | 985 |

All of these are persistent megakernels at 2 waves per SIMD. They're latency-bound: the
hottest inner loops are only 5–20% math in both models. Kernel count and launch shape match
between the two models. The differences that matter:

**1. The verify round spills ten times more than Qwen4's.** `m5_verify<2>` has 339 reloads and
592 B of scratch per thread, against 37 and 52 B for `q4_verify<2>`. The one-token
`m5_cycle` is on par with `q4_cycle`, so the problem is specific to T = 2.
- Where the spills land: 125 at the layer loop (`m5_mtp.h:92`, `for i < NL: g.block(i)`), so
  values held live across all 40 inlined layers. Then 44 in the `cycle_stage` K loop
  (`m5_decode_gemv.h:27`), 36 + 26 in `exchange_hop` and `pack` (`m5_cycle.h:165`, `:267`),
  16 + 11 in the router top-10 (`m5_cycle.h:805`, `m5_ref_kernels.h:595`).
- Qwen4 hit the same wall and solved it: per-token arrays moved to LDS, and the layer loop
  carries only pointers. Mistral5 uses 26 KB of LDS against Qwen4's 36–48 KB, so there is room.
- Fix (D6 below): stop the 40-layer loop from keeping per-token state in registers. Re-derive
  layer pointers from `a.layers[i]` inside the body, mark `block()` `noinline` on the per-layer
  boundary or split the MQA and GDP bodies, and put T = 2 arrays (`bias`, `scores`, top-10
  state) in LDS. Exact: these are only register and address changes. Check: spill count in the
  ISA, then the round time and the 07a checks.
- Expected gain: unknown until measured. The reloads sit inside the GEMV and exchange loops,
  which make up most of the verify round, so a few percent of decode is plausible.

**2. The MXFP4 expert loop is integer-bound.** In `mx_four` (`m5_mxfp4.h:178`) each 32 `v_dot4`
come with about 160 shift, mask and permute instructions for the FP4 → INT8 unpack, plus about
30 cross-lane ops. In verify the ratio is 96 dot4 to 310 integer ops. Qwen4's Q8_0 expert loops
(`pk4`, `cy_dot_2k_2row`) have 16–32 dot4 with only 0–4 integer ops.
- In the T = 1 cycle the loop is bandwidth-bound, so this doesn't matter. In verify, with up
  to 20 experts and two tokens per byte, the 3:1 integer overhead may cap it. The measured Low2
  time (1.8 ms per round) is about 1.5× the bandwidth floor for 20 experts.
- Ideas, all exact: a 16-entry LUT in registers through `v_perm_b32` (one perm per 4 nibbles
  instead of shift, mask and select), or unpack once per 16-byte load and reuse it for both
  tokens if not done already. Only worth it if a per-phase timing shows Low2 verify above the
  bandwidth floor.

**3. Exchange and HC are plain loads with FP32 sums.** `exchange_hop` (`m5_cycle.h:189`) is 4–6 of
the top 10 loops in every Mistral5 kernel. Each is about 50 loads (mostly 4-byte, few 16-byte)
with 36–72 FMAs and 30–60 waits. `hc_read` adds 340 loads per verify. Qwen4's equivalent
(`exch_sum_t`, `push`) uses more 16-byte loads and folds the sum into the producer.
- Wider loads (16-byte for the peer buffer) and a push-from-producer layout like round 3's
  prefill epilogue are the exact options. This is D5.

**4. More grid barriers.** The Mistral5 kernels inline 43–45 `qz_grid_barrier` sleep loops
against 20–21 in Qwen4 (static count; the dynamic count per token wasn't measured). The router
phase alone (`routed`) crosses 6 barriers: router, top-10, up, down, latent exchange, RMS.
Of these, the latent RMS runs on block 0 only and then a full barrier publishes it.
- Exact options: compute the latent RMS redundantly in every block from the exchanged sum
  (it's 768 values), which removes one barrier per MoE layer (28 per token). Look for the same
  kind of merge in the MQA phase (13 barriers per layer).

**5. The draft kernel is lean.** `m5_draft` uses 85 VGPRs with no spills. Its hottest work is
the same `mx_four` and `qz_coal16_grp` loops. Nothing structural to fix; its time is the draft
head (D3).

### D6. Remove the verify-round spills. Exact.
See point 1 above. It's a compile-level fix that is checkable in the ISA before any GPU run.
Target: `m5_verify<2>` at ≤ 40 reloads and ≤ 100 B scratch, as in `q4_verify<2>`.

### D7. Deeper MTP drafting (2–3 drafts per round). Output unchanged.
We draft one token per round (`m5_verify<2>`); Qwen4 verifies up to 8 rows. Llaminar's PR reports
235 vs 109 tok/s on 4× MI50 with 3 drafts. Treat that with care:
- Its acceptance is exactly 92.2% in every cell (MI50 at 2K and 62K, a BF16 head, RTX 3090), which
  points to one very predictable greedy prompt. Its RTX 32K row drops to 85.2%. It also reports
  0 rollbacks next to 7.8% rejected drafts.
- NemoChonk has one NextN block, so drafts 2 and 3 reuse it on its own output, and accuracy drops
  with each step.

What we'd need:
- The real per-depth acceptance on Pi sessions first: run the NextN block recursively offline
  (R1 or the CPU tool) and record acceptance at depth 1, 2 and 3. Go ahead only if the expected
  tokens per round beat the cost of the wider verify.
- `m5_verify<3>` / `<4>`, rollback of GDP state and conv history to any accepted prefix (the
  Qwen4 verify already does this for its recurrent layers), and the 07a/08a checks at each
  depth: MTP output = MTP off, bit for bit.
- D6 first: `m5_verify<2>` already spills, and T = 3–4 will spill more.

### D8. A spill and scratch check on every build. Tooling.
Llaminar checks every kernel for 0 spill bytes and a code-size limit on each build. Ours had
`m5_verify<2>` at 592 B scratch and 339 reloads without anyone noticing. Add a script that
compiles the device code to assembly and records, per kernel, VGPRs, scratch bytes and spill
counts. It fails when a listed kernel grows past its recorded baseline. It needs no GPU, takes
about two minutes, and fits the end-of-step checks.

## From the Basalt comparison: not worth doing

- **Keep MXFP4 Low2.** The expert data is byte-identical to Basalt's (checked by SHA-256 over
  46.22 GiB). Only the layout differs, and Basalt's per-expert layout serves host offload,
  which a resident TP2 engine doesn't need.
- **No MXFP8.** gfx906 has no block-scaled FP8 matrix instructions, and re-quantizing our Q8_0
  to MXFP8 is lossy (cosine 0.99963–0.99998 on the decoded tensors). It saves 2.9% of bytes
  at best.
- **Q8_0 scale lookup table: skip.** The 137-value set covers only the report's 112 matrices.
  Across all 271 dense Q8_0 matrices there are 1,102 distinct scales, too many for a 1-byte
  index. It saves 20 MiB per card and about 3% of the bytes of those matrices, and it puts a
  table lookup into the hottest loops.
- **2-bit draft screening: skip after D3.** A 16K Q8_0 region is about 25 MiB per card, about
  30 µs of reading. Screening would save microseconds and add a second head copy and a
  rescoring kernel.

## Order of work

1. ~~Merge round 3~~ Done: merged into `main` in `e91b517` through `fd1724b`, all checks passed
   (plan log row of 2026-12-19). Later Antigravity commits need the same checks.
2. **P1 + D1:** the indexer split across cards, plus split-KV decode and L2-resident top-k within each card. The largest long-context gain.
3. **D8, then D6:** the spill check, then the verify-round spills. Cheap, and checkable without a GPU.
4. **D3 and D7:** measure per-depth acceptance on real sessions, then decide the draft vocabulary and the draft depth together.
5. **P4:** the routing histogram, then the MoE tail buckets.
6. **P5, D2, D5:** profiling passes. Fix what they show.
7. **D4:** the BF16 router, mostly for memory.
8. **P2, P3, P7, P6, MXFP4 unpack:** kernel work, by measured share at the time.
9. Precision proposals (P8, plain INT8/FP16 indexer): only with measured flips, R0 cosine and
   long greedy agreement, and the maintainer's decision.
