# Step 04e: fast routed MoE prefill (Low2 MXFP4, ordered MMQ)

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.4. Depends on step 04d.

## Brief

### Goal
The 28 MoE layers run the whole chunk on the GPU:
- router top-10 selection;
- a GPU sort of the assignments by expert;
- the latent (768) quantized once per token;
- the expert up projections, clamp-relu², quantized for down, then the down projections, all on
  the Low2 planes from step 02;
- the weighted sum in router rank order, `ffn_routed_norm`, latent up (split, 04b) and the shared
  expert.

### First: define the router's tie-break (a bug fix, before any MoE kernel)
Step 04d hit R1's router tie guard: equal biased scores at the top-10 cutoff (layer 18 at 2,045
rows; layer 4 at 32K). Routing currently has no defined order for ties, so R1 stops.
- Find what llama.cpp does: `ggml_top_k` / argsort in `ggml-cpu` at `574eca8`. Is its order on
  equal keys defined and deterministic, and which expert wins?
- If it is deterministic, R1, the fast path and both CPU tools follow it exactly. If it is not
  (an unstable sort), use **lower expert ID wins** everywhere and document that this is our
  rule, not llama.cpp's.
- Replace the guard's abort with that rule. Keep a counter of ties seen, for the report.
- **Gate:** a constructed router input with ties at the cutoff and inside the top 10 gives the
  same IDs and weights in R1, the fast kernel and the CPU tool. The 2,045-row boundary run and
  the 32K timing run from 04d now complete.

### Work in
The `mistral5` worktree: `m5_mxfp4.h` (new), `m5_prefill.h`, `m5_order.h`, R1, and the CPU tools.

### Reuse
SYNC's kernels in `/home/iacopo/projects/mxfp4-mi50` (port them; don't include lab files):
- the GPU sort and Q8 pack: `nemo/route_ag/kernels.h`;
- the shared quantization and fused down packing: `nemo/route/packed.h` (`once`, `expand`,
  `act4`);
- the planner and dispatch: `nemo/route/pipeline.h`;
- the MMQ kernels and schedules: `kernels.h`, `schedule.h`, `mmq.hip`;
- Low2 decode: `nemo/encoding/code.h`, `nemo/encoding/pin.inc`.

SYNC's measured gains at 4,096 rows (whole experts per card): grouping 43.8 → 35.9 ms, fused
activation 34.5, shared quantization and vector packing 31.4, paired MMQ tiles 25.2 ms.

### Decisions already taken
- **Ordered MMQ for every expert load, in prefill** (Claude, autonomous):
  - Mixed MMVQ/MMQ dispatch picks the reduction order from the per-expert load, which depends on
    how the prompt is chunked. That would break 04a's chunk-boundary invariance.
  - SYNC measured ordered MMQ at least as fast at 4,096 (24.99 vs 25.30 ms contiguous).
  - Mixed dispatch stays a decode-side tool (stage 5), where one row per step makes it a fixed
    choice.
- **TP shapes:** every expert is split across the cards, so per card up is 2,048 × 768 and down
  768 × 2,048. Retune the MMQ schedules for these shapes; SYNC measured whole-expert shapes.
- The expert sum is the 10 weighted contributions in router rank order on each card, then the
  cross-card sum (R1's order). If a faster order is measured, R1 and the tools adopt it as
  usual.
- The activation quantizer rounds as R1 does: FP16 scale, RNE with the original max. The lab's
  `pipeline.h` uses `roundf` (ties away from zero). Do not copy that.
- MoE batches larger than the 2,048-row chunk (SYNC's 16K candidate) are a later decision
  (SYNC P1). Out of scope here.

### Gate (each ≤ 5 min)
1. **Fast = R1:** qa0 and one 2,048-row boundary chunk: every MoE layer's selected IDs, weights,
   latent and output bit-identical.
2. **R1 = CPU:** block replay on qa0 and `cpu_tp2` on qa0, bit for bit.
3. **Chunk invariance:** the 7-row chunk test from 04a still passes.
4. **Speed:** MoE time per 2,048-row chunk and whole-chunk prefill tokens/s at 2,048 and 4,096.
   Reference points: the lab's full model reached 1,289 tok/s at 2,048 after P0; that bar is
   gated in 04f.

### Out of scope
The exchange kernels (04f), decode dispatch, MoE batches > 2,048, expert placement.

### Rules
GPU use: the MI50s are free (no `nemochonk-hold` any more). Use them when needed, leave them
empty after; restore nothing. Load the model once per step and run all GPU gates in that process.
110 W. Exchange rule. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the dispatch, tiles and schedules with numbers, the gate outputs with timings, and
the restore confirmation.

## Report

_(Codex appends here.)_

### Router decision and first gate

Local merge `fa03620` brought in the brief. I committed the tie fix as
`cbc1507` and ran the three router checks before working on grouped
experts. Commit `aaae0c0` adds ordered prefill, the R1 order and both
CPU checks. All work is local to `mistral5`.

At P0 `574eca8`, `src/llama-graph.cpp:2552` selects experts with
`ggml_argsort_top_k`. In `ggml.c` this takes a view of a descending
argsort. In `ggml-cpu/ops.cpp:8802–8845` the comparator only compares
scores and the implementation calls `std::sort`. The separate
`ggml_top_k` path at lines 8873–8907 uses `std::partial_sort`, also
with a score-only comparator. Both are unstable. A given binary can
repeat a choice, but llama.cpp specifies no winning expert on a tie.

**Lower expert ID wins** is the Mistral5 rule. It applies to R1's
insertion sort (including displaced candidates), the wave reduction
and both CPU tools. Rank by sigmoid plus bias. Sum the ten original
sigmoids in rank order in double, round to FP32, clamp the denominator
to at least 2⁻¹⁴, divide and multiply by 3.16. Per-layer counters record
equal adjacent ranks inside the ten and equality at ranks 10/11
separately. Check mode counts each tie once per card.

The 512-way fixture used logits `e % 7 - 3` and a bias of −10 except
for the twelve candidates below. Subtracting each candidate's own
sigmoid from its target score made equal biased scores with different
raw probabilities.

```text
candidate     504  200    2  119  300    7    9   57  451    6   31  502
target score   12   11   10   10    8    7    6    5    4    3    3    3
selected      504  200    2  119  300    7    9   57  451    6
```

R1 and the fast router on both cards matched the CPU IDs and both
sets of ten FP32 weights byte for byte (0.030 s GPU test). Each path
counted one internal tie and one cutoff tie per card.

Both 04d cases then completed with the original expert arithmetic.
The 2,046-token boundary input plus eight forced IDs, split 2,045 + 9,
returned rc 0, stop 0 and one decision in 129.414 s (129.423 s test).
The final 2,048 rows at 32,768 visible took 129.621 s (129.741 s test),
including the head and merged ID 1907. As in 04d, this used the saved
2,048-row KV/index prefix repeated 15 times and reset GDP state.
The counters located **one internal tie and zero cutoff ties** per card
in each case, respectively at layers 18 and 4. The old guard reported
either kind of equality.

### Ordered prefill

Each card handles all 512 experts with 2,048 × 768 up and 768 × 2,048
down projections per expert. A wave selects ten ranks and examines the
first excluded score. The GPU counts 256-slot partitions, scans the
counts and job ranges, then scatters slots by expert using wave masks
to preserve token/rank order. No host read of loads or work counts is
needed. The local `moe-plan` allocation is 313,348 bytes per card.
The packed up and down inputs reuse the GDP preparation storage after
any pending WY rows have been saved.

The fast path packs each 768-value latent once and expands the packed
groups into sorted slots. Down packing fuses the positive clamped tanh
square with Q8 conversion. Both use the FP16-rounded scale and round
values to nearest even using 127 divided by the original maximum.
Low2 unpacking preserves the GGUF pairing of positions j and j+16.
The CPU reads the original 17-byte GGUF blocks and uses the P0 Q8_0
activation quantizer.

`m5_order.h` selects `expert_prefill = block32_fma` for both directions.
Each 32-weight signed dot is exact. Multiply E8M0/2 by the widened Q8
scale and apply one FP32 FMA per block, in ascending K order. R1 combines eight four-term integer-valued partials before
scaling. MMQ uses eight signed dot4 instructions. All loads use MMQ,
including singletons. Sequential decode retains its original CPU trees.

Down writes back to router rank slots. Each card performs ten weighted
FMAs in rank order before the card 0 + card 1 latent sum. Routed RMS
normalization and the 384-column latent-up split follow. The shared
expert reads the post-mixer streams, while the router shortcut reads
the pre-mixer streams. The local shared and latent-up partials combine
before the second card 0 + card 1 sum. The existing reductions wait for
both producers before peer reads and for both readers before reuse.
All new workspaces are local. Exchange kernels and decode dispatch
are unchanged.

### Schedule measurements

On layer 3 of the boundary input, card 0 HIP events timed the local
projections after one warmup. Times are means in microseconds, excluding
the sort and packing. The first probe used four repeats for large
inputs and seven for short ones (7.275 s total). The second used three
above 100 rows and five otherwise (11.904 s total). Each tile stages
four consecutive K blocks in LDS and prefetches the next four into
registers. The table gives the selected tile, per-thread output counts
and measured job counts.

| Rows | Tile | Thread up / down | Jobs | Up µs | Down µs |
|---:|---:|---:|---:|---:|---:|
| 7 | 4 × 64 | 1 × 2 / 1 × 2 | 58 | 97.3 | 184.6 |
| 29 | 4 × 64 | 1 × 2 / 1 × 2 | 179 | 304.0 | 436.1 |
| 128 | 4 × 64 | 1 × 2 / 1 × 2 | 500 | 955.6 | 1,180.9 |
| 512 | 16 × 64 | 2 × 4 / 4 × 2 | 596 | 2,720.4 | 2,567.4 |
| 1,024 | 16 × 64 | 2 × 4 / 4 × 2 | 887 | 3,972.3 | 3,704.0 |
| 2,048 | 32 × 64 | 4 × 4 / 4 × 4 | 880 | 6,015.6 | 5,548.8 |

Dispatch uses the **chunk** row count, with cutoffs at 256 and 1,280.
At 512 rows the 8 × 64 alternative took 2,708.8 + 2,614.4 µs.
At 1,024 the 32 × 64 tile took 4,185.6 + 3,848.5 µs. At 2,048
the 16 × 64 schedule took 6,597.6 + 6,181.2 µs. On a 32 × 32 tile
with 2 × 4 outputs, plain dot4 took 6,836.2 + 6,199.3 µs, paired
dot4 took 9,733.1 + 9,218.1 µs and pairing with alternating LDS
buffers took 10,922.7 + 10,152.3 µs. The shipped schedules use plain
dot4 and a single LDS buffer.

### Exact gates

**Fast versus R1 passed.** `QZ_M5_MOE_MODE=check` checks identical
inputs on both cards. It saves the incoming streams, runs R1, restores
those streams and runs the fast path. It compares the shortcut, latent
projection, IDs, normalized and scaled weights, weighted card partials,
their sum, normalized latent, combined update and all three outgoing
streams by bit pattern. Both cards matched on every row of all 28
layers. The middle size exercises a partial final partition and the
16 × 64 dispatch. None of the three inputs produced a tie.

| Input | Rows | Layer rows per card | Next ID | Test time |
|---|---:|---:|---:|---:|
| qa0 | 29 | 812 | 34 | 1.891 s |
| Boundary prefix | 513 | 14,364 | 1052 | 29.798 s |
| Boundary plus two forced IDs | 2,048 | 57,344 | 1907 | 118.670 s |

**R1 versus CPU passed.** A fresh qa0 run with GDP, DSA and MoE modes
set to `r1`, `QZ_M5_MOE_TAP=1` and 20 forced inputs took 4.485 s.
The 280 MoE taps and first logit row matched the checked fast run
byte for byte (0.080 s comparison). `r1_replay MODEL TAPS --moe`
reconstructed each shortcut and shared expert input from the two
incoming residuals, using GGML and the original GGUF. It verified
both latent stages, IDs, both weight arrays, updates and residuals
for 28/28 blocks × 29 rows in 3.819 s (4.012 s wall).
`cpu_tp2 MODEL R0 TAPS qa0 --chunk` started from token IDs and matched
**5,505,024/5,505,024 logits**, 21/21 rows and 21/21 argmax IDs in
9.809 s (9.818 s wall).

**Chunk invariance passed.** Greedy qa0 generation matched all 21 R1
decisions for one chunk and for five chunks of 7 + 7 + 7 + 7 + 1.
The two fast runs produced 1,092/1,092 identical files
(`diff -qr`, 0.111 s). Prefill/decode times with taps were
682.905/2,308.226 ms at the default and 838.326/2,309.154 ms at seven.
The combined greedy test including the R1 run took 9.811 s.

### Speed

The timing input was the boundary prompt plus two forced IDs, repeated
once for 4,096. Each request started with fresh state. The two chunks
of the longer request shared the live KV, index and GDP state. The
profile used `QZ_M5_MOE_PROFILE=1` with a synchronized head at each
boundary (81.344 s test). The core time covers selection through the
weighted local contribution, including sorting, packing and both MMQs.
Full MoE also includes the shortcut, router and latent projections,
normalization, shared expert, both existing TP2 reductions and residual
write. Both columns are wall times across both cards for 28 layers.

| Visible | Chunk rows | Routed core | Full MoE | Whole chunk | Chunk tok/s |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 2,048 | 319.238 ms | 7,962.486 ms | 40.565 s | 50.487 |
| 4,096 | 2,048 | 319.354 ms | 7,963.194 ms | 40.769 s | 50.234 |

With profiling and taps disabled, `context::generate` ran the standard
prefill driver with `max_new=1`. Both requests returned rc 0, stop 0,
one ID and zero ties. These throughputs include all 40 blocks and the
head, excluding load.

| Prompt | Chunks | Prefill | Tokens/s | ID | Test time |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 1 | 40,573.162 ms | 50.477 | 1907 | 40.583 s |
| 4,096 | 2 | 81,353.894 ms | 50.348 | 1046 | 81.363 s |

This remains below the lab's 1,289 tok/s reference. The 04e speed gate
asks for measurements only. The current driver still launches each
exchange row separately and waits on both cards.

Both former guard cases also passed on the final ordered path. The
2,045 + 9 split returned rc 0, stop 0 and one decision in 40.738 s
(40.747 s test). With the new contraction order it had zero ties.
The seeded 32K final chunk retained the internal tie in layer 4
and zero cutoff ties on each card. It returned ID 1907 in 40.956 s
(41.077 s test), with 320.845 ms in the core and 7,964.245 ms in full
MoE. Only the last chunk was timed at 32K visible.

### GPU protocol and result

**All 04e gates passed.** One local HIP process loaded the TP2 model
once (20.567 s) and retained the immutable weights. It loaded each
newly built test module in-process, binding fresh engine buffers to
the same weights. GPU timings above exclude that shared load. Each
case had a 255 s watchdog, with the load budgeted separately inside
five minutes. The longest case took 129.741 s, or 150.308 s with load.
The library, standalone R1 and both CPU tools built successfully.

The process exited cleanly. The exit check and a second live check
confirmed that both MI50s returned to idle VRAM usage, 10,911,744
bytes at 43:00.0 and 10,891,264 bytes at 63:00.0, with 0% busy and
both caps at 110,000,000 µW. `nemochonk-hold` stayed inactive.
No restore was run under the updated protocol. Work ended at 04e.
