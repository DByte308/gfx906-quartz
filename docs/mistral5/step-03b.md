# Step 03b: reference path R1, part 2: MQA (dense), MoE, the remaining blocks, the head

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 3.
Depends on step 03a.

## Brief

### Goal
R1 runs the whole trunk (blocks 0–39) and the head on short prompts (≤ 2,048 positions,
dense attention), with greedy and forced continuations. Its logits agree with R0 under the
strict tolerance.

### Work in
The `mistral5` worktree: `m5_ref_kernels.h`, `m5_ref.h` and `scripts/mistral5_ref/r1_run.cpp`.
Local commits; never push.

### Reuse
llama.cpp `nemochonk.cpp` at `574eca8`:
- `build_mqa`: 16 Q heads (8 per card), 1 KV head, head dim 256, scale 1/√256. Note RoPE
  (base 10,000): confirm from llama.cpp whether and where it is applied.
- `build_moe`:
  - router logits from `routed` (the `ffn_pre_exp_norm` read); sigmoid gating (func 2) with
    `exp_probs_b` bias in score space (selection only); top 10 of 512; weights normalized and
    scaled by 3.16;
  - latent down (3,072 → 768); experts MXFP4 up (768 → 4,096, split in 2,048 per card) →
    clamp-relu² → down; weighted sum in router rank order; `ffn_routed_norm`; latent up;
  - plus the shared expert on `x`.
- The head: `hc_head_read`, `output_norm`, `output` with vocabulary halves; argmax merge (max,
  lower ID on ties).
- MXFP4 decode from the Low2 planes (step 02's layout), E8M0 → FP32 scale exactly as llama.cpp
  (keep the special handling of exponents 0 and 1).

### Decisions already taken
- K/V cache in **FP16**, written and read as FP16 (the planned fast path). The indexer keys are
  not needed yet.
- MoE in R1: the activation is quantized as llama.cpp's CPU path does for MXFP4 (check
  `ggml-cpu`: Q8 activation or FP32). If it differs from the planned fast path (Q8 activations,
  ordered MMQ), R1 follows **llama.cpp** now. Write the difference down; phase B decides how
  the fast path matches it.
- Expert sum order: the 10 weighted FMAs in router rank order, then the cross-card sum.

### GPUs
Same protocol: stop `nemochonk-hold`, always restore and confirm at the end, 110 W.

### Gate (each ≤ 5 min)
1. **qa0, qa1, code** with their forced IDs: `r0_compare.py` strict gate on these three prompts.
   Median logit cosine ≥ 0.99995; argmax equal except where the R0 top-2 gap < 0.1. Report every
   per-layer readout and its first drift. Router top-10 overlap and weight cosine are reported.
2. **Both cards agree** on the replicated readouts and on the merged argmax.
3. **Speed** of R1, whole model, tokens/s.

### Out of scope
The indexer and sparse attention (03c), positions above 2,048, MTP and the fast path.

### Report back (append below)
The commits, the gate output with timings, the MoE activation precision llama.cpp uses and
what R1 does, RoPE findings, and the `nemochonk-hold` restore confirmation.

## Report

_(Codex appends here.)_

### 2026-12-19 — R1 dense trunk and head

**Strict gate failed.** All 53 target IDs matched, with zero near-tie
exceptions. The median logit cosine was **0.9998536839**, below the
required 0.99995. The lowest was 0.9841587462 on `code.0`. Both cards
agreed on every checked replica and merged argmax. Whole-model speed
without tap I/O was **10.74 tokens/s**.

Local merge `4926edb` brought in `main` at `c08d4ff`. Implementation
`5c58c1d` extends the standalone driver to blocks 0–39, dense contexts
of up to 2,048 positions and the vocabulary head. It accepts a forced
file or `--greedy N` for N decisions starting with the prompt's prediction.
It skips indexer and draft weights. The production entry point is unchanged.
Step 03c has not started.

#### Reference and arithmetic

I used the P0 llama.cpp CPU source and library at `574eca8`. The graph
and CPU type traits resolved the model semantics. The numerical issue
is still open.

- **MQA.** In `src/models/nemochonk.cpp`, `build_mqa` reshapes the
  Q/K/V projections and passes them straight to `build_attn`. There is
  **no RoPE** on Q or K despite the 10,000 base in metadata. At these
  lengths `build_indexer_mask` returns a null override. R1 attends to
  positions 0 through the current position, with eight Q heads per card
  and a replicated single KV head. K and V are rounded to FP16 on write
  and widened on read. Q, probabilities and dot accumulators stay FP32.
- **Activation precision.** In `ggml-cpu.c`, both Q8_0 and MXFP4 use
  `GGML_TYPE_Q8_0` as their activation dot type. R1 uses the x86
  `quantize_row_q8_0` rule for both, including the projected 768-value
  latent and each selected expert's post-activation row. Per 32 values,
  store the FP16-rounded scale maxabs/127 and round x × (127/maxabs)
  to nearest even using the original maximum. Zero blocks produce zeros.
  The embedding is dequantized directly to FP32. The router uses FP32.
  The lab's `nemo/route/pipeline.h` also uses Q8, but takes the reciprocal
  of the FP32 step and calls `roundf` (ties away from zero). Phase B
  still needs to reconcile rounding and accumulation order.
- **Routing.** Read `hc_moe_read` and `ffn_pre_exp_norm` from the incoming
  streams before the mixer write. Use that read for router and latent
  down. Read the shared expert's input after the mixer write. Select
  by sigmoid plus `exp_probs_b`, then normalize the original probabilities
  and scale by 3.16. The CPU sort provides no secondary key. The probe
  flags ties among the selected ranks or at the cutoff. None occurred.
- **TP2.** Each card processes 2,048 intermediate features per expert.
  Each runs ten weighted FMAs in router order before the 768-value
  reduction. Normalize the resulting latent, project 384 contraction
  columns per card, add the shared partial locally and reduce once.
  All peer sums are FP32 card 0 + card 1 on both cards. R0 uses whole
  dots and a separate weighting and summation graph. The mandated TP2
  order changes where rounding occurs.

Each kernel has its order in the header. The following are the additions
and changes to the step 03a order. Contraction is off outside explicit FMA.

| Kernel | Arithmetic order |
|---|---|
| `ref_norm` | Square in FP32, accumulate in element order in FP64 as in CPU RMS, round the mean to FP32, add epsilon, take inverse square root, then scale and weight. |
| `ref_quantize`, `ref_matvec` | Independent rows, 32-value conversion above. Eight lanes each sum four exact products per block, FMA the product of scales with each lane sum in increasing block order, XOR-add 4, 2, 1. |
| `ref_silu`, `ref_beta`, `ref_decay` | SiLU uses the CPU AVX2 exponential polynomial before add and divide. For scalar sigmoid and decay, evaluate exp in double and round to FP32 before the next operation. The bias, softplus, clamp and decay order is unchanged. |
| `ref_store_kv` | Round current K and V to binary16, nearest even, before attention. |
| `ref_scores` | FMA widened K with Q in 32 stride-32 partials, combine offsets 8, 16, 4, 2, 1 per CPU `ggml_vec_dot_f16_f32`, multiply by 1/16. |
| `ref_softmax` | Subtract max, evaluate the AVX2 exponential polynomial, sum groups of eight by 4, 2, 1, accumulate group sums in time order in FP64, multiply by the FP32-rounded reciprocal. |
| `ref_attend` | FMA widened V with probability in time order, stride 32, same reduction as scores. Masked positions contribute zero. |
| `ref_router`, `ref_sigmoid` | FP32 FMA dots in 32 stride-32 partials, combine 16, 8, 4, 1, 2, then negate, exp, add one, reciprocal. |
| `ref_select`, `ref_weights` | Scan IDs 0–511, insert by descending biased score. Sum the ten unbiased probabilities in rank order in FP64, round to FP32, clamp denominator to at least 2⁻¹⁴, divide, then scale. |
| `ref_expert` | Decode Low2 to doubled signed E2M1, low nibble for positions 0–15. E8M0 half-scale bits are `0x00200000 << e` for e = 0, 1 and `(e-1) << 23` otherwise. Eight lanes each sum four exact products per block. FMA into separate even/odd block sums, add the two, XOR-add 4, 2, 1. |
| `ref_dense_activation` | Dense, shared and routed rows use the positive half of tanh(x/16) via the CPU's expm1 forms, multiply by 16, square. Nonpositive values give zero. |
| `ref_expert_sum`, `ref_sum` | Ten ordered FMAs on each card, then the two reductions and local addition described above. |
| `ref_argmax`, `ref_merge` | After the three-stream head read, RMS and Q8_0 projection, scan each 131,072-token half at stride 64, XOR-reduce 32 through 1, compare card 0 with card 1. Prefer the lower global ID on every tie. |

#### Gate and timings

The standalone build took 7.957 s. Each prompt started from clean
state in a separate process with `QZ_TP=2 QZ_DEVICES=0,1 QZ_LINK=p2p`.
For the forced runs `QZ_M5_TAP` pointed to one common dump directory.
Row 0 follows the prompt. Row r > 0 consumes `force[r-1]`, with 13
decisions for code as in P0. The greedy run used `qa0.i32 --greedy 21`
with taps disabled. Its 21 target IDs matched the forced run.

| Run | Prompt + continuation inputs | Decisions | Taps | Load | Trunk + head | Tokens/s | Process wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| qa0 forced | 29 + 20 | 21 | 708 | 20.670 s | 4.941758 s | 9.92 | 25.720 s |
| qa1 forced | 28 + 18 | 19 | 706 | 20.687 s | 4.638573 s | 9.92 | 25.433 s |
| code forced | 29 + 12 | 13 | 700 | 20.738 s | 4.129919 s | 9.93 | 24.971 s |
| qa0 greedy | 29 + 20 | 21 | 0 | 20.776 s | 4.563169 s | 10.74 | 25.445 s |

The three-prompt check verified SHA-256 against `r0_manifest.json` for
all six input files and all 2,114 canonical reference tensors in scope.
It required every corresponding R1 tap. I called the unmodified
`tests/mistral5/r0_compare.py` module's `compare` with `CASES` restricted
to qa0, qa1 and code, with details enabled. The CLI default also expects
the boundary logits. The comparison took 1.311 s and returned 1.
No threshold or scoring rule changed.

```text
qa0       argmax 21/21
qa1       argmax 19/19
code      argmax 13/13
Target argmax 53/53  outside near-ties 0  median logit cosine 0.999854
First drifting readout: l_out-0  qa0.0 cosine=1.000000000
First readout below 0.99999: attn_norm-4  qa0.0 cosine=0.999968764
Cosine or ID overlap           rows        min     median       mean        max
logits                        53/53  0.9841587  0.9998537  0.9993915  0.9999703
attn_norm                   360/360  0.9620908  0.9997540  0.9988666  1.0000000
l_out                       360/360  0.9580226  0.9997672  0.9990168  1.0000000
new_state                   288/288  0.9981455  0.9998994  0.9998430  1.0000000
conv_input                  288/288  0.9980350  0.9999590  0.9998578  1.0000000
attn_norm-0                     9/9  1.0000000  1.0000000  1.0000000  1.0000000
l_out-0                         9/9  1.0000000  1.0000000  1.0000000  1.0000000
new_state-0                     9/9  1.0000000  1.0000000  1.0000000  1.0000000
conv_input-0                    9/9  1.0000000  1.0000000  1.0000000  1.0000000
ffn_moe_topk                252/252  0.8000000  1.0000000  0.9845238  1.0000000
ffn_moe_weights_scaled      252/252  0.9940572  0.9999734  0.9998298  0.9999999
result_norm                     9/9  0.9653415  0.9995299  0.9955905  0.9997509
ffn_moe_weights_norm        252/252  0.9940572  0.9999734  0.9998298  0.9999999
Strict gate FAIL  (median >= 0.99995, all argmax equal unless R0 gap < 0.1)
```

The median logit cosines were 0.9997615348 (qa0), 0.9999163559 (qa1)
and 0.9998006543 (code). Router sets agreed on 2,481/2,520 selections.
Of 252 sets, 215 had all ten in common, 35 had nine and two had eight.

**Card agreement passed.** All 5,440 stream pairs matched byte for byte
(1,960 + 1,840 + 1,640). The traced rows also matched on all 360
normalized mixer inputs, 252 ordered ID lists, 504 router weight arrays
and nine final normalized reads. Both cards produced identical merged
scores and IDs on 136 forced-run and 49 greedy-run positions. All 53
dumped decisions also passed the host argmax check on the joined logits.

#### Diagnosis

- All nine block-0 `attn_norm` and `conv_input` taps matched R0 exactly.
  The comparator's first difference was `qa0.0.l_out-0`, with 4,553 of
  9,216 values unequal, maximum absolute error 7.15e−7 and cosine
  0.999999999999973. On that same row eight active block-0 state values
  differed by at most 1.17e−10. The first cosine below 0.99999 was
  `attn_norm-4` on all nine traced rows.
- I replayed the end of block 0 from the saved R0 state, convolution
  histories and normalized input with the P0 CPU library. Whole-width
  attention-output and dense-down dots reproduced R0 exactly on rows
  1 and 4 of all three prompts. Splitting only those two contractions
  in half and adding their FP32 results reproduced R1 exactly on five
  of six rows. On `qa0.1` the split alone changed 4,548 entries by up to
  1.91e−6. On `qa0.4` the split replay still differed from R1 by up to
  1.55e−4. This isolates one early source of drift without establishing
  that it accounts for the entire logit gap. Replay took 0.19 s.
- Recomputing routing with the CPU library from each run's own incoming
  streams matched all 2,520 ranked IDs in each run, with no ties.
  Both weight arrays matched R1 exactly. The maximum absolute errors
  against R0's own normalized and scaled arrays were 8.94e−8 and
  3.58e−7. Replay took 0.35 s.
- Replaying the vocabulary projection from each saved `result_norm`
  with the P0 CPU Q8_0 quantizer and dot routine took 0.90 s. It
  reproduced all 262,144 logits exactly for each of the nine traced
  decisions in each run (4,718,592 values across R0 and R1). On those
  rows the discrepancy is already present at the input to the projection.
- An isolated 0.179 s two-card check used block-3 weights and controlled
  inputs including zero blocks and halfway rounding cases. All 1,520
  Q8 activation blocks, 1,024 FP32 router dots, 1,536 Q8_0 latent-down
  dots and 5,120 MXFP4 up/down dots matched the x86 CPU library exactly.
  Both devices passed all 256 E8M0 bit patterns and within-half and
  cross-half argmax ties.
- The first full run scored 0.9998835 median. Matching CPU RMS accumulation
  and the AVX2 exponential in SiLU and softmax gave 0.9998609. The
  isolated check found that the CPU tanh evaluation order and widening
  scalar exp reduced individual math discrepancies. I kept that order
  in the final run above. All three runs scored 53/53 on IDs. The
  required card reductions and router-rank FMAs remain in place.
  The strict cosine failure is unresolved.

#### GPU handback

Each GPU session stopped the user unit and waited for both MI50s to
clear. The exit handler waited again before running
`bash build/nemo/model/restore.sh` from
`/home/iacopo/projects/mxfp4-mi50`. Both cards had 32,741 MiB free before
the final restoration. The matching loaded record and active PID were
confirmed. Both caps stayed at 110 W.

```text
{"status": "loaded", "pid": 847771, "context": 33024, "seconds": 23.89}
MainPID=847771
ActiveState=active
43 free MiB 171
110000000
63 free MiB 171
110000000
```

#### First drift by traced row

The layer numbers give the first unequal arrays in each family after
layout conversion. Rank compares the ordered IDs and set ignores their
order. The last column uses the four layer readouts in comparator order.
A dash means there was no difference or the operation was absent.

| Row | attn_norm | l_out | new_state | conv_input | Rank | Set | Normalized | Scaled | First below 0.99999 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qa0.0 | 1 | 0 | 0 | 1 | 7 | 8 | 3 | 3 | `attn_norm-4` 0.9999687644 |
| qa0.1 | 1 | 0 | 0 | 1 | 17 | – | 3 | 3 | `attn_norm-4` 0.9999711716 |
| qa0.4 | 1 | 0 | 0 | 1 | 5 | 22 | 3 | 3 | `attn_norm-4` 0.9999769440 |
| qa1.0 | 1 | 0 | 0 | 2 | 13 | 24 | 3 | 3 | `attn_norm-4` 0.9999726576 |
| qa1.1 | 1 | 0 | 0 | 2 | 18 | 22 | 3 | 3 | `attn_norm-4` 0.9999739465 |
| qa1.4 | 1 | 0 | 0 | 1 | 4 | 30 | 3 | 3 | `attn_norm-4` 0.9999791288 |
| code.0 | 1 | 0 | 0 | 2 | 7 | 7 | 3 | 3 | `attn_norm-4` 0.9999662330 |
| code.1 | 1 | 0 | 0 | 2 | 7 | 7 | 3 | 3 | `attn_norm-4` 0.9999688452 |
| code.4 | 1 | 0 | 0 | 2 | 10 | 20 | 3 | 3 | `attn_norm-4` 0.9999772845 |

<details>
<summary>All 53 logit cosines and 2,061 layer, router and final readouts</summary>

Each group identifies the prompt and zero-based decision row. L is
the trunk block. Top10 counts common expert IDs. Normalized and scaled
are weight cosines aligned on common expert IDs. Other entries are
cosines in the comparator's active layout, rounded to ten decimals.
A displayed 1.0000000000 can still include a rounding difference.

```text
row          qa0          qa1         code
  0 0.9964790358 0.9996136674 0.9841587462
  1 0.9997330202 0.9996853457 0.9985753163
  2 0.9996820601 0.9991069622 0.9997391411
  3 0.9994419750 0.9997686857 0.9999625904
  4 0.9999429818 0.9999300453 0.9999113718
  5 0.9999242674 0.9999688370 0.9996002737
  6 0.9999220705 0.9999173684 0.9998006543
  7 0.9999408486 0.9999525034 0.9998911385
  8 0.9999399864 0.9999376732 0.9999497043
  9 0.9999530383 0.9998710513 0.9999444595
 10 0.9997465230 0.9999163559 0.9992000373
 11 0.9997107397 0.9999375429 0.9990093449
 12 0.9999374248 0.9999414982 0.9999551807
 13 0.9998945216 0.9999382504            -
 14 0.9997615348 0.9998923774            -
 15 0.9997397382 0.9999702700            -
 16 0.9997707828 0.9997466990            -
 17 0.9992505924 0.9998324358            -
 18 0.9998536839 0.9993580353            -
 19 0.9996703268            -            -
 20 0.9994714352            -            -

qa0.0    result_norm 0.9983301132
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 1.0000000000 1.0000000000 1.0000000000     -            -            -
 1 1.0000000000 0.9999990403 0.9999999853 0.9999999972     -            -            -
 2 0.9999979288 0.9999990125 0.9999994238 0.9999997897     -            -            -
 3 0.9999913379 0.9999989060            -            - 10/10 0.9999994305 0.9999994305
 4 0.9999687644 0.9999781334 0.9999833821 0.9999927672 10/10 0.9999993594 0.9999993594
 5 0.9999691616 0.9999728701 0.9999880021 0.9999958176 10/10 0.9999973989 0.9999973989
 6 0.9999572282 0.9999728326 0.9999838663 0.9999931539     -            -            -
 7 0.9999655509 0.9999718380            -            - 10/10 0.9999994528 0.9999994528
 8 0.9998905252 0.9999160027 0.9999717169 0.9999877163  9/10 0.9999878976 0.9999878976
 9 0.9997754777 0.9999119275 0.9999604405 0.9999856463 10/10 0.9999912284 0.9999912284
10 0.9998618242 0.9997242996 0.9999792181 0.9999888379  9/10 0.9999671357 0.9999671356
11 0.9950696707 0.9997389581 0.9998516547 0.9998154102     -            -            -
12 0.9981628504 0.9996628743            -            - 10/10 0.9999534763 0.9999534763
13 0.9977375809 0.9984487258 0.9998282498 0.9998891943  9/10 0.9996545966 0.9996545966
14 0.9960588788 0.9985869731 0.9998193194 0.9998750744  9/10 0.9997797364 0.9997797367
15 0.9978431603 0.9988515494 0.9999157427 0.9999300278 10/10 0.9996796878 0.9996796884
16 0.9987642549 0.9993412746 0.9999721025 0.9999437200     -            -            -
17 0.9993619001 0.9992653158            -            - 10/10 0.9998859681 0.9998859680
18 0.9993022331 0.9994282921 0.9998998341 0.9999680724 10/10 0.9998691828 0.9998691827
19 0.9994212336 0.9995239515 0.9997200776 0.9999612810 10/10 0.9998569174 0.9998569175
20 0.9994988157 0.9996754714 0.9997216285 0.9999740916 10/10 0.9999160844 0.9999160843
21 0.9996015320 0.9996904354 0.9998785107 0.9999676550     -            -            -
22 0.9997055541 0.9996194349            -            - 10/10 0.9999240389 0.9999240390
23 0.9995859033 0.9991047569 0.9999370652 0.9999715949  9/10 0.9999543098 0.9999543099
24 0.9989509871 0.9993067227 0.9999073313 0.9999553051 10/10 0.9999539538 0.9999539539
25 0.9992746840 0.9996968493 0.9998882353 0.9999702992 10/10 0.9998663634 0.9998663637
26 0.9995646926 0.9997294611 0.9999091474 0.9998465103     -            -            -
27 0.9996018653 0.9996777611            -            - 10/10 0.9998606219 0.9998606220
28 0.9995002406 0.9996569912 0.9998705897 0.9998679396 10/10 0.9991936502 0.9991936505
29 0.9994563207 0.9996533253 0.9998117342 0.9998519109 10/10 0.9999655902 0.9999655902
30 0.9995626053 0.9997223367 0.9998834337 0.9998340388 10/10 0.9999018755 0.9999018754
31 0.9996539344 0.9997442381 0.9998692341 0.9997305173     -            -            -
32 0.9996440896 0.9997212104            -            - 10/10 0.9997849623 0.9997849624
33 0.9996314930 0.9997246355 0.9998226715 0.9997085390 10/10 0.9999427345 0.9999427344
34 0.9996623351 0.9997298354 0.9997679012 0.9996787813 10/10 0.9999806462 0.9999806463
35 0.9997431309 0.9996801574 0.9997652854 0.9995566814     -            -            -
36 0.9995850831 0.9997025410            -            - 10/10 0.9999021077 0.9999021079
37 0.9997272879 0.9986698648 0.9999027055 0.9996494314  9/10 0.9999076461 0.9999076461
38 0.9991712020 0.9994535892 0.9997564593 0.9994422031     -            -            -
39 0.9991388718 0.9992527649 0.9998631091 0.9994854922     -            -            -

qa0.1    result_norm 0.9997508956
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 1.0000000000 1.0000000000 1.0000000000     -            -            -
 1 1.0000000000 0.9999995824 0.9999999855 0.9999999971     -            -            -
 2 0.9999980156 0.9999995746 0.9999992943 0.9999996483     -            -            -
 3 0.9999904726 0.9999995526            -            - 10/10 0.9999990368 0.9999990368
 4 0.9999711716 0.9999877590 0.9999828972 0.9999917624 10/10 0.9999991193 0.9999991193
 5 0.9999712184 0.9999817382 0.9999917973 0.9999953099 10/10 0.9999979064 0.9999979064
 6 0.9999608071 0.9999815916 0.9999831047 0.9999924435     -            -            -
 7 0.9999568637 0.9999813320            -            - 10/10 0.9999948284 0.9999948284
 8 0.9999495761 0.9999795341 0.9999706388 0.9999876035 10/10 0.9999939680 0.9999939680
 9 0.9999529878 0.9999759541 0.9999641788 0.9999849202 10/10 0.9999990216 0.9999990216
10 0.9999587543 0.9999755754 0.9999768659 0.9999882154 10/10 0.9999917540 0.9999917540
11 0.9999437323 0.9999737664 0.9998816617 0.9998130220     -            -            -
12 0.9999368702 0.9999704627            -            - 10/10 0.9999917739 0.9999917740
13 0.9999149518 0.9999586770 0.9998085366 0.9998902640 10/10 0.9999854258 0.9999854258
14 0.9999025200 0.9999319497 0.9998003158 0.9998754201 10/10 0.9999820772 0.9999820772
15 0.9998602734 0.9999219074 0.9999135780 0.9999287800 10/10 0.9999948178 0.9999948178
16 0.9998891985 0.9999419958 0.9999767504 0.9999424234     -            -            -
17 0.9999134269 0.9998730742            -            - 10/10 0.9999933030 0.9999933030
18 0.9998386839 0.9998375763 0.9999089972 0.9999667265 10/10 0.9999885040 0.9999885040
19 0.9998434364 0.9997710768 0.9997452387 0.9999601809 10/10 0.9999868900 0.9999868900
20 0.9997969654 0.9998232972 0.9997355790 0.9999705554 10/10 0.9999798067 0.9999798066
21 0.9998641708 0.9998269932 0.9998796684 0.9999657638     -            -            -
22 0.9998425245 0.9998005597            -            - 10/10 0.9999644976 0.9999644976
23 0.9997910846 0.9997628459 0.9999412438 0.9999689423 10/10 0.9999925741 0.9999925742
24 0.9997912290 0.9997600921 0.9998343950 0.9999517853 10/10 0.9999687691 0.9999687691
25 0.9997791089 0.9998154051 0.9999011767 0.9999661490 10/10 0.9999873685 0.9999873685
26 0.9998230025 0.9998186776 0.9999449176 0.9998425826     -            -            -
27 0.9998190684 0.9997929338            -            - 10/10 0.9999599628 0.9999599629
28 0.9997206494 0.9997900805 0.9999191938 0.9998571750 10/10 0.9998945231 0.9998945230
29 0.9997511835 0.9997985259 0.9998977702 0.9998425700 10/10 0.9999757162 0.9999757164
30 0.9997996100 0.9998107589 0.9999270707 0.9998251677 10/10 0.9999528753 0.9999528754
31 0.9997416477 0.9998185439 0.9999329647 0.9997265560     -            -            -
32 0.9997884237 0.9998008566            -            - 10/10 0.9999707465 0.9999707466
33 0.9997353671 0.9997575338 0.9998956488 0.9996867766 10/10 0.9998848783 0.9998848782
34 0.9997180118 0.9997038091 0.9998562805 0.9996614896 10/10 0.9999407879 0.9999407879
35 0.9996377011 0.9997011455 0.9998621078 0.9995272537     -            -            -
36 0.9997710193 0.9996726639            -            - 10/10 0.9998624782 0.9998624783
37 0.9996705003 0.9996029932 0.9999183461 0.9996266112 10/10 0.9999821647 0.9999821647
38 0.9995941424 0.9997227062 0.9998263261 0.9994362857     -            -            -
39 0.9996209804 0.9997194177 0.9999036406 0.9994495504     -            -            -

qa0.4    result_norm 0.9996572420
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 0.9999999994 1.0000000000 1.0000000000     -            -            -
 1 0.9999999994 0.9999996310 0.9999999846 0.9999999974     -            -            -
 2 0.9999984901 0.9999996212 0.9999988970 0.9999996188     -            -            -
 3 0.9999937439 0.9999995885            -            - 10/10 0.9999996442 0.9999996442
 4 0.9999769440 0.9999878680 0.9999815857 0.9999932649 10/10 0.9999998477 0.9999998477
 5 0.9999746172 0.9999829919 0.9999908343 0.9999954689 10/10 0.9999977424 0.9999977424
 6 0.9999656702 0.9999829442 0.9999815428 0.9999927819     -            -            -
 7 0.9999682858 0.9999824759            -            - 10/10 0.9999985626 0.9999985626
 8 0.9999321781 0.9999600962 0.9999691637 0.9999877017 10/10 0.9999915295 0.9999915296
 9 0.9998712387 0.9999458779 0.9999619617 0.9999847824 10/10 0.9999802435 0.9999802435
10 0.9998948945 0.9999456308 0.9999735705 0.9999878903 10/10 0.9999678463 0.9999678465
11 0.9998960175 0.9999436675 0.9999148110 0.9999740845     -            -            -
12 0.9998856238 0.9999388806            -            - 10/10 0.9999860034 0.9999860034
13 0.9998735082 0.9999152673 0.9998404871 0.9999622350 10/10 0.9999693744 0.9999693743
14 0.9998502580 0.9998851126 0.9998727592 0.9999783093 10/10 0.9999666176 0.9999666176
15 0.9998113712 0.9998703638 0.9999319641 0.9999811197 10/10 0.9999935868 0.9999935869
16 0.9998163337 0.9998968836 0.9999760752 0.9999767445     -            -            -
17 0.9998458710 0.9998076609            -            - 10/10 0.9999859216 0.9999859215
18 0.9997656357 0.9997571063 0.9999051049 0.9999638358 10/10 0.9999892247 0.9999892247
19 0.9997548937 0.9997189228 0.9997076666 0.9999484491 10/10 0.9999618718 0.9999618717
20 0.9997356140 0.9997091610 0.9997315170 0.9999608064 10/10 0.9999900172 0.9999900173
21 0.9997434035 0.9997162422 0.9998822693 0.9999492688     -            -            -
22 0.9997342295 0.9994512009            -            -  9/10 0.9999718904 0.9999718902
23 0.9989471618 0.9993893082 0.9999425734 0.9999350633 10/10 0.9999622115 0.9999622117
24 0.9993226256 0.9994348225 0.9998540690 0.9999304761 10/10 0.9996974000 0.9996974004
25 0.9994446676 0.9997185709 0.9998913243 0.9999424204 10/10 0.9999792714 0.9999792714
26 0.9996666583 0.9997218914 0.9999373333 0.9999430050     -            -            -
27 0.9996686443 0.9997088959            -            - 10/10 0.9999754403 0.9999754403
28 0.9996236420 0.9997120580 0.9999073078 0.9999422527 10/10 0.9999754825 0.9999754825
29 0.9996671578 0.9997154850 0.9999017950 0.9999309884 10/10 0.9999887197 0.9999887198
30 0.9997127687 0.9997507674 0.9999143958 0.9999383248 10/10 0.9999868275 0.9999868275
31 0.9997268276 0.9997561178 0.9999228149 0.9998585357     -            -            -
32 0.9997483577 0.9995009827            -            -  9/10 0.9999819520 0.9999819521
33 0.9992802490 0.9995503377 0.9998689845 0.9998575000 10/10 0.9999362762 0.9999362759
34 0.9995298502 0.9995317706 0.9998300120 0.9998737895 10/10 0.9999514025 0.9999514024
35 0.9994406601 0.9995282498 0.9998341896 0.9998509678     -            -            -
36 0.9996905786 0.9995572346            -            - 10/10 0.9999714554 0.9999714555
37 0.9995637873 0.9996376207 0.9999072661 0.9998786016 10/10 0.9999541586 0.9999541586
38 0.9994780112 0.9997048497 0.9997767610 0.9998412265     -            -            -
39 0.9994871987 0.9997228588 0.9998715438 0.9998176163     -            -            -

qa1.0    result_norm 0.9993896538
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 1.0000000000 1.0000000000 1.0000000000     -            -            -
 1 1.0000000000 0.9999996725 0.9999999834 1.0000000000     -            -            -
 2 0.9999992899 0.9999996571 0.9999993455 0.9999998152     -            -            -
 3 0.9999956720 0.9999995665            -            - 10/10 0.9999985846 0.9999985846
 4 0.9999726576 0.9999795655 0.9999832545 0.9999936117 10/10 0.9999983270 0.9999983270
 5 0.9999715209 0.9999736133 0.9999920150 0.9999960972 10/10 0.9999948565 0.9999948565
 6 0.9999568428 0.9999736246 0.9999819964 0.9999934615     -            -            -
 7 0.9999694051 0.9999728255            -            - 10/10 0.9999975032 0.9999975032
 8 0.9999167322 0.9999693032 0.9999715524 0.9999888012 10/10 0.9999963178 0.9999963178
 9 0.9999304122 0.9999580335 0.9999697783 0.9999915186 10/10 0.9999891014 0.9999891015
10 0.9999298362 0.9999579087 0.9999808686 0.9999909165 10/10 0.9999945701 0.9999945701
11 0.9998882183 0.9999576610 0.9999750279 0.9999880853     -            -            -
12 0.9999234592 0.9999466983            -            - 10/10 0.9999941182 0.9999941182
13 0.9998317799 0.9999167186 0.9998175326 0.9998054590 10/10 0.9999428587 0.9999428588
14 0.9997905487 0.9998731390 0.9998643658 0.9999149140 10/10 0.9999496948 0.9999496950
15 0.9997516461 0.9998313961 0.9999066454 0.9999466433 10/10 0.9999755209 0.9999755208
16 0.9997117004 0.9998482158 0.9999616025 0.9999509232     -            -            -
17 0.9997689249 0.9996531611            -            - 10/10 0.9999642196 0.9999642196
18 0.9995444237 0.9996069971 0.9998683218 0.9999613078 10/10 0.9999109722 0.9999109722
19 0.9995278170 0.9996209665 0.9997018187 0.9998785096 10/10 0.9999510211 0.9999510211
20 0.9996249262 0.9997067367 0.9997949745 0.9999394438 10/10 0.9998774503 0.9998774503
21 0.9996634711 0.9997163347 0.9998970022 0.9998976260     -            -            -
22 0.9997180325 0.9996615118            -            - 10/10 0.9998800869 0.9998800866
23 0.9996503120 0.9996803570 0.9999658218 0.9999387710 10/10 0.9999729292 0.9999729291
24 0.9996749896 0.9994491271 0.9999410465 0.9999468453  9/10 0.9999370543 0.9999370544
25 0.9994183953 0.9997652511 0.9999242356 0.9999516183 10/10 0.9999763459 0.9999763458
26 0.9995633130 0.9997874557 0.9999652222 0.9999614080     -            -            -
27 0.9996175705 0.9997661854            -            - 10/10 0.9999557216 0.9999557216
28 0.9995642805 0.9997693113 0.9999247354 0.9999577961 10/10 0.9999569000 0.9999569001
29 0.9996120459 0.9997657682 0.9999244428 0.9999535966 10/10 0.9999360716 0.9999360715
30 0.9996915184 0.9993423755 0.9999539230 0.9999653342  9/10 0.9999813672 0.9999813671
31 0.9982953380 0.9993699939 0.9999061902 0.9998309735     -            -            -
32 0.9991649994 0.9994333592            -            - 10/10 0.9997142694 0.9997142698
33 0.9989186006 0.9994733163 0.9998990123 0.9998679861 10/10 0.9998693441 0.9998693442
34 0.9991578984 0.9995782172 0.9998969916 0.9998974804 10/10 0.9999032265 0.9999032264
35 0.9994477021 0.9995165313 0.9999026746 0.9998946067     -            -            -
36 0.9993964550 0.9995413600            -            - 10/10 0.9999274009 0.9999274007
37 0.9994887283 0.9995499280 0.9999427453 0.9999126404 10/10 0.9998170092 0.9998170092
38 0.9994950646 0.9998435112 0.9998627533 0.9999011343     -            -            -
39 0.9996746605 0.9997917870 0.9999311600 0.9999176231     -            -            -

qa1.1    result_norm 0.9997479243
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 1.0000000000 1.0000000000 1.0000000000     -            -            -
 1 1.0000000000 0.9999997982 0.9999999833 1.0000000000     -            -            -
 2 0.9999989081 0.9999997942 0.9999993321 0.9999997797     -            -            -
 3 0.9999955736 0.9999997742            -            - 10/10 0.9999996554 0.9999996554
 4 0.9999739465 0.9999894121 0.9999835835 0.9999932662 10/10 0.9999993863 0.9999993863
 5 0.9999747353 0.9999841580 0.9999918114 0.9999960633 10/10 0.9999991926 0.9999991926
 6 0.9999687627 0.9999840534 0.9999823664 0.9999935052     -            -            -
 7 0.9999664599 0.9999837919            -            - 10/10 0.9999954059 0.9999954060
 8 0.9999548916 0.9999838253 0.9999718156 0.9999893910 10/10 0.9999934911 0.9999934910
 9 0.9999640186 0.9999810360 0.9999711571 0.9999918530 10/10 0.9999993318 0.9999993318
10 0.9999666444 0.9999810117 0.9999787485 0.9999907815 10/10 0.9999970574 0.9999970574
11 0.9999554181 0.9999797985 0.9999747756 0.9999884958     -            -            -
12 0.9999541552 0.9999760577            -            - 10/10 0.9999978597 0.9999978597
13 0.9999171724 0.9999611729 0.9998414738 0.9999800525 10/10 0.9999751079 0.9999751079
14 0.9998985268 0.9999369574 0.9998854493 0.9999781181 10/10 0.9999903174 0.9999903175
15 0.9998679007 0.9999175381 0.9999220055 0.9999742414 10/10 0.9999858448 0.9999858448
16 0.9998681650 0.9999262491 0.9999666012 0.9999624073     -            -            -
17 0.9998786217 0.9998373486            -            - 10/10 0.9999940844 0.9999940845
18 0.9997870727 0.9998126157 0.9998827633 0.9999642879 10/10 0.9999780547 0.9999780545
19 0.9998188716 0.9997347790 0.9997539314 0.9999542891 10/10 0.9999555150 0.9999555148
20 0.9997653045 0.9997521826 0.9998038674 0.9999600804 10/10 0.9999714453 0.9999714453
21 0.9998037000 0.9997597367 0.9998971169 0.9999088868     -            -            -
22 0.9998041928 0.9993847410            -            -  9/10 0.9999937939 0.9999937939
23 0.9988043825 0.9991930983 0.9999635041 0.9999160281 10/10 0.9994873530 0.9994873536
24 0.9991678287 0.9991223948 0.9998732767 0.9999313219 10/10 0.9998554991 0.9998554987
25 0.9991542624 0.9995846653 0.9999118319 0.9999348039 10/10 0.9999420110 0.9999420111
26 0.9994439579 0.9995961497 0.9999628875 0.9999446428     -            -            -
27 0.9994642223 0.9994950602            -            -  9/10 0.9999698308 0.9999698310
28 0.9991122500 0.9994862953 0.9999072755 0.9999312018 10/10 0.9998195597 0.9998195594
29 0.9992719548 0.9994912340 0.9999215600 0.9999286370 10/10 0.9998459882 0.9998459880
30 0.9994477541 0.9995947265 0.9999430701 0.9999473053 10/10 0.9998956962 0.9998956962
31 0.9993215502 0.9996112392 0.9999271560 0.9999122573     -            -            -
32 0.9995582385 0.9995642234            -            - 10/10 0.9998820745 0.9998820748
33 0.9993297124 0.9995265083 0.9999041151 0.9999166834 10/10 0.9998188894 0.9998188895
34 0.9994056553 0.9994581121 0.9999059254 0.9999195145 10/10 0.9998916812 0.9998916812
35 0.9992856679 0.9995051297 0.9999287740 0.9999176403     -            -            -
36 0.9995933661 0.9995604911            -            - 10/10 0.9998915711 0.9998915710
37 0.9995111913 0.9995385001 0.9999428768 0.9999289748 10/10 0.9999242916 0.9999242915
38 0.9994750823 0.9997045458 0.9998675115 0.9999367444     -            -            -
39 0.9995124317 0.9997134672 0.9999257327 0.9999343264     -            -            -

qa1.4    result_norm 0.9995298608
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 1.0000000000 1.0000000000 1.0000000000     -            -            -
 1 1.0000000000 0.9999997849 0.9999999845 1.0000000000     -            -            -
 2 0.9999991850 0.9999997753 0.9999993281 0.9999998501     -            -            -
 3 0.9999940961 0.9999997464            -            - 10/10 0.9999993001 0.9999993001
 4 0.9999791288 0.9999885860 0.9999829949 0.9999944151 10/10 0.9999999217 0.9999999217
 5 0.9999754936 0.9999849398 0.9999923938 0.9999961167 10/10 0.9999992424 0.9999992424
 6 0.9999718219 0.9999848120 0.9999819780 0.9999930379     -            -            -
 7 0.9999697424 0.9999843883            -            - 10/10 0.9999988382 0.9999988382
 8 0.9999500378 0.9999761631 0.9999752741 0.9999898226 10/10 0.9999968363 0.9999968363
 9 0.9999374124 0.9999704432 0.9999718253 0.9999905063 10/10 0.9999967018 0.9999967018
10 0.9999462323 0.9999688168 0.9999784558 0.9999923667 10/10 0.9999884867 0.9999884867
11 0.9999264513 0.9999674883 0.9999722169 0.9999900311     -            -            -
12 0.9999260897 0.9999627885            -            - 10/10 0.9999890888 0.9999890888
13 0.9998974145 0.9999342439 0.9997917343 0.9998988201 10/10 0.9999841326 0.9999841326
14 0.9998575025 0.9999029701 0.9998720308 0.9999522338 10/10 0.9999617843 0.9999617845
15 0.9998347274 0.9998697019 0.9999161023 0.9999679251 10/10 0.9999718140 0.9999718139
16 0.9997915646 0.9998962039 0.9999669953 0.9999645567     -            -            -
17 0.9998248664 0.9997757694            -            - 10/10 0.9999923250 0.9999923250
18 0.9997018670 0.9996929136 0.9998856790 0.9999717707 10/10 0.9999781200 0.9999781199
19 0.9996653240 0.9996813407 0.9997628496 0.9999591654 10/10 0.9999371075 0.9999371077
20 0.9996932147 0.9996983456 0.9998082455 0.9999674811 10/10 0.9999855056 0.9999855055
21 0.9997025213 0.9997056442 0.9999037467 0.9999572058     -            -            -
22 0.9997124860 0.9996828827            -            - 10/10 0.9999687538 0.9999687536
23 0.9996967803 0.9996957407 0.9999490731 0.9999248619 10/10 0.9999723729 0.9999723728
24 0.9997199684 0.9997280459 0.9998642206 0.9999443177 10/10 0.9999642074 0.9999642073
25 0.9997475789 0.9997845759 0.9998333208 0.9997779952 10/10 0.9999738464 0.9999738463
26 0.9997927572 0.9997885405 0.9998480613 0.9997963283     -            -            -
27 0.9997565298 0.9997681829            -            - 10/10 0.9999468005 0.9999468006
28 0.9997034448 0.9997562184 0.9997726083 0.9997775831 10/10 0.9999801545 0.9999801544
29 0.9997058467 0.9997613775 0.9997713276 0.9996959160 10/10 0.9999659975 0.9999659975
30 0.9997531742 0.9992246679 0.9997894676 0.9997983821  9/10 0.9999548620 0.9999548621
31 0.9982617034 0.9992727522 0.9998469047 0.9997239653     -            -            -
32 0.9992904447 0.9990877927            -            -  9/10 0.9998051685 0.9998051685
33 0.9983674544 0.9990972326 0.9997674808 0.9997571147  9/10 0.9998021739 0.9998021744
34 0.9988407104 0.9990776440 0.9997078553 0.9997287596 10/10 0.9999178765 0.9999178766
35 0.9987974372 0.9991417928 0.9998045608 0.9997351968     -            -            -
36 0.9994480457 0.9992540325            -            - 10/10 0.9999481520 0.9999481519
37 0.9991817052 0.9994225225 0.9998455140 0.9997605673 10/10 0.9998025051 0.9998025052
38 0.9991588938 0.9996371028 0.9996917502 0.9997761108     -            -            -
39 0.9992663934 0.9996530595 0.9998820379 0.9998060092     -            -            -

code.0    result_norm 0.9653414821
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 1.0000000000 1.0000000000 1.0000000000     -            -            -
 1 1.0000000000 0.9999995033 0.9999999823 1.0000000000     -            -            -
 2 0.9999988540 0.9999994839 0.9999991895 0.9999997459     -            -            -
 3 0.9999950029 0.9999993615            -            - 10/10 0.9999987529 0.9999987529
 4 0.9999662330 0.9999734372 0.9999834748 0.9999921257 10/10 0.9999988434 0.9999988434
 5 0.9999636858 0.9999671180 0.9999911271 0.9999958491 10/10 0.9999887614 0.9999887614
 6 0.9999503333 0.9999671593 0.9999829780 0.9999932690     -            -            -
 7 0.9999675618 0.9999616057            -            -  9/10 0.9999970459 0.9999970459
 8 0.9993590738 0.9999396677 0.9999424873 0.9999618578 10/10 0.9999878005 0.9999878005
 9 0.9996508683 0.9999187566 0.9999652624 0.9999813095 10/10 0.9999429712 0.9999429713
10 0.9997992922 0.9999216479 0.9999769972 0.9999858922 10/10 0.9999798105 0.9999798105
11 0.9998352303 0.9999188247 0.9998590449 0.9999876061     -            -            -
12 0.9998510448 0.9998959070            -            - 10/10 0.9999869478 0.9999869479
13 0.9996981000 0.9998769122 0.9996998697 0.9999707089 10/10 0.9999899638 0.9999899637
14 0.9997100623 0.9995819966 0.9997899106 0.9999788133  9/10 0.9999727242 0.9999727243
15 0.9990274025 0.9995982360 0.9997992675 0.9999625558 10/10 0.9999563820 0.9999563819
16 0.9993377949 0.9997031094 0.9998512612 0.9999636707     -            -            -
17 0.9995223591 0.9993584119            -            - 10/10 0.9999133514 0.9999133512
18 0.9992079160 0.9993126461 0.9996629205 0.9999615369 10/10 0.9998090923 0.9998090921
19 0.9992424067 0.9993226480 0.9995166283 0.9999480273 10/10 0.9998279259 0.9998279256
20 0.9993405062 0.9995235447 0.9995820418 0.9999624986 10/10 0.9999085321 0.9999085321
21 0.9995065664 0.9995380295 0.9997942377 0.9999170987     -            -            -
22 0.9995083112 0.9986556871            -            -  9/10 0.9998542718 0.9998542718
23 0.9972569460 0.9960234552 0.9998004968 0.9998719050  9/10 0.9992268943 0.9992268938
24 0.9958092363 0.9956375891 0.9998563907 0.9998295732  9/10 0.9990177687 0.9990177690
25 0.9959437688 0.9974362532 0.9996866271 0.9998678681 10/10 0.9992921843 0.9992921844
26 0.9967210079 0.9976458246 0.9998576713 0.9998696452     -            -            -
27 0.9961923483 0.9969318091            -            -  9/10 0.9993971626 0.9993971631
28 0.9951125189 0.9950826986 0.9996969201 0.9997931379  8/10 0.9961523434 0.9961523431
29 0.9904269144 0.9939844273 0.9995657618 0.9996074228  9/10 0.9974268989 0.9974268989
30 0.9913084931 0.9904942308 0.9998336708 0.9997041698  8/10 0.9955412883 0.9955412887
31 0.9808724148 0.9901373335 0.9993696117 0.9991875666     -            -            -
32 0.9861776414 0.9838734126            -            -  9/10 0.9990111358 0.9990111356
33 0.9727074985 0.9805335096 0.9985577897 0.9987022483  9/10 0.9963437374 0.9963437382
34 0.9743699634 0.9731103746 0.9994297809 0.9989580677  9/10 0.9961987879 0.9961987876
35 0.9709456967 0.9688908609 0.9994619648 0.9986407703     -            -            -
36 0.9747586558 0.9619628805            -            -  9/10 0.9940571810 0.9940571805
37 0.9681493680 0.9580226234 0.9983005887 0.9981594627  9/10 0.9984467439 0.9984467439
38 0.9620907675 0.9805269263 0.9981455391 0.9982882673     -            -            -
39 0.9663219419 0.9786911443 0.9993604157 0.9987005019     -            -            -

code.1    result_norm 0.9990183479
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 1.0000000000 1.0000000000 1.0000000000     -            -            -
 1 1.0000000000 0.9999999919 0.9999999820 1.0000000000     -            -            -
 2 0.9999999603 0.9999999866 0.9999993119 0.9999998609     -            -            -
 3 0.9999960446 0.9999999618            -            - 10/10 0.9999997111 0.9999997110
 4 0.9999688452 0.9999885202 0.9999834151 0.9999917709 10/10 0.9999989865 0.9999989865
 5 0.9999707964 0.9999809037 0.9999911123 0.9999954846 10/10 0.9999979831 0.9999979831
 6 0.9999586427 0.9999809094 0.9999828938 0.9999924039     -            -            -
 7 0.9999619833 0.9999785047            -            -  9/10 0.9999942051 0.9999942051
 8 0.9994641398 0.9999711050 0.9998843384 0.9999307912 10/10 0.9999548301 0.9999548301
 9 0.9998013044 0.9999630615 0.9999636361 0.9999747888 10/10 0.9999975530 0.9999975530
10 0.9998880580 0.9999637600 0.9999723877 0.9999835590 10/10 0.9999972274 0.9999972274
11 0.9999176093 0.9999616821 0.9998641123 0.9999860592     -            -            -
12 0.9999108282 0.9999576822            -            - 10/10 0.9999815925 0.9999815926
13 0.9998904021 0.9999437613 0.9997118452 0.9999715632 10/10 0.9999854698 0.9999854698
14 0.9998592302 0.9999226042 0.9997971934 0.9999787875 10/10 0.9999892217 0.9999892219
15 0.9998471563 0.9999098561 0.9998067065 0.9999622139 10/10 0.9999889872 0.9999889872
16 0.9998786502 0.9999174865 0.9998699555 0.9999629602     -            -            -
17 0.9998737036 0.9998237948            -            - 10/10 0.9999830410 0.9999830410
18 0.9997767864 0.9997888433 0.9996860072 0.9999600438 10/10 0.9999676526 0.9999676525
19 0.9998090771 0.9997344882 0.9995274906 0.9999477797 10/10 0.9999846465 0.9999846465
20 0.9997702264 0.9998083305 0.9996118474 0.9999599733 10/10 0.9999916906 0.9999916906
21 0.9998525564 0.9998134545 0.9998171824 0.9999581824     -            -            -
22 0.9998235917 0.9997852895            -            - 10/10 0.9999915287 0.9999915287
23 0.9997830702 0.9997828675 0.9998140605 0.9998928625 10/10 0.9999805309 0.9999805309
24 0.9998153043 0.9987167325 0.9997891155 0.9998500569  9/10 0.9999602750 0.9999602751
25 0.9987375582 0.9995566799 0.9997269436 0.9998449755 10/10 0.9999804164 0.9999804163
26 0.9991724937 0.9995740157 0.9998803424 0.9998542548     -            -            -
27 0.9992224701 0.9995619458            -            - 10/10 0.9999702437 0.9999702438
28 0.9992896676 0.9995174875 0.9997380196 0.9997775692 10/10 0.9999184435 0.9999184436
29 0.9993149804 0.9995276771 0.9996698433 0.9995790819  9/10 0.9998720001 0.9998720003
30 0.9995902278 0.9995060625 0.9998549775 0.9996892816 10/10 0.9999342130 0.9999342131
31 0.9992243422 0.9995344958 0.9997747542 0.9991692035     -            -            -
32 0.9995456421 0.9994184344            -            - 10/10 0.9999404991 0.9999404990
33 0.9991946994 0.9993373150 0.9990059416 0.9986142759 10/10 0.9998211566 0.9998211570
34 0.9992840837 0.9987315198 0.9995254152 0.9988770913  9/10 0.9999747020 0.9999747020
35 0.9983683088 0.9987978499 0.9994517653 0.9985494802     -            -            -
36 0.9992942525 0.9989235853            -            - 10/10 0.9997273478 0.9997273478
37 0.9987619043 0.9986993163 0.9990362683 0.9980349619 10/10 0.9999448755 0.9999448752
38 0.9985037182 0.9991456875 0.9989476137 0.9982309161     -            -            -
39 0.9985393564 0.9991306117 0.9996866045 0.9985847862     -            -            -

code.4    result_norm 0.9995485985
 L    attn_norm        l_out    new_state   conv_input top10   normalized       scaled
 0 1.0000000000 1.0000000000 1.0000000000 1.0000000000     -            -            -
 1 1.0000000000 0.9999999805 0.9999999826 1.0000000000     -            -            -
 2 0.9999999065 0.9999999785 0.9999995998 0.9999999500     -            -            -
 3 0.9999983670 0.9999999524            -            - 10/10 0.9999998860 0.9999998860
 4 0.9999772845 0.9999917300 0.9999840490 0.9999940787 10/10 0.9999999227 0.9999999227
 5 0.9999774772 0.9999891865 0.9999919490 0.9999962401 10/10 0.9999991147 0.9999991147
 6 0.9999738991 0.9999890986 0.9999803022 0.9999923997     -            -            -
 7 0.9999673474 0.9999887374            -            - 10/10 0.9999996512 0.9999996512
 8 0.9999600089 0.9999865442 0.9999315399 0.9999874344 10/10 0.9999988419 0.9999988419
 9 0.9999557124 0.9999808095 0.9999655148 0.9999882736 10/10 0.9999957841 0.9999957840
10 0.9999533930 0.9999805869 0.9999762512 0.9999915810 10/10 0.9999990347 0.9999990347
11 0.9999550127 0.9999796304 0.9998726488 0.9999901054     -            -            -
12 0.9999494622 0.9999741435            -            - 10/10 0.9999903108 0.9999903109
13 0.9998944339 0.9999651499 0.9997515540 0.9999853607 10/10 0.9999944755 0.9999944755
14 0.9999021705 0.9999550484 0.9998291179 0.9999887132 10/10 0.9999919758 0.9999919759
15 0.9998990645 0.9999399932 0.9998425337 0.9999895670 10/10 0.9999952144 0.9999952144
16 0.9998970151 0.9999465382 0.9998853194 0.9999861193     -            -            -
17 0.9999075264 0.9998484638            -            - 10/10 0.9999868189 0.9999868188
18 0.9997779143 0.9998201850 0.9997179372 0.9999808601 10/10 0.9999816544 0.9999816544
19 0.9998086337 0.9998247016 0.9995634063 0.9999760493 10/10 0.9999918363 0.9999918364
20 0.9998352447 0.9988438929 0.9996739273 0.9999834635  9/10 0.9999819338 0.9999819339
21 0.9989835890 0.9989247638 0.9998275137 0.9999377032     -            -            -
22 0.9993578106 0.9988759355            -            - 10/10 0.9999838174 0.9999838174
23 0.9992620014 0.9991589623 0.9998279360 0.9999589802 10/10 0.9999817342 0.9999817344
24 0.9994141760 0.9994569029 0.9998666212 0.9999637703 10/10 0.9999651673 0.9999651672
25 0.9995990558 0.9998849382 0.9997945035 0.9999733367 10/10 0.9999951032 0.9999951032
26 0.9998291722 0.9998915357 0.9999120477 0.9999799087     -            -            -
27 0.9998236567 0.9997849153            -            -  9/10 0.9999771046 0.9999771045
28 0.9992676955 0.9997640449 0.9998045548 0.9999590457 10/10 0.9999634132 0.9999634134
29 0.9993982908 0.9996849717 0.9998159440 0.9999531058  9/10 0.9998895707 0.9998895709
30 0.9995437000 0.9997422549 0.9998783726 0.9999687395 10/10 0.9998995934 0.9998995934
31 0.9993597292 0.9997592640 0.9998648731 0.9999646823     -            -            -
32 0.9997511969 0.9995403966            -            -  9/10 0.9998558837 0.9998558835
33 0.9990620538 0.9995419696 0.9993162136 0.9999522546 10/10 0.9997040119 0.9997040123
34 0.9994195670 0.9995222391 0.9996745596 0.9999564637 10/10 0.9998367798 0.9998367796
35 0.9993735070 0.9995430471 0.9995696410 0.9999581017     -            -            -
36 0.9997751498 0.9995662033            -            - 10/10 0.9999666469 0.9999666470
37 0.9995377855 0.9995418019 0.9991300989 0.9999587154 10/10 0.9999359390 0.9999359390
38 0.9993778710 0.9997370355 0.9991212040 0.9999577334     -            -            -
39 0.9994321328 0.9997338855 0.9997996771 0.9999588324     -            -            -
```

</details>
