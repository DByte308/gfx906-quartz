# Step 04c: fast GDP prefill: chunked delta-product scan

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.2. Depends on step 04b.

## Brief

### Goal
The 32 GDP mixers process a prefill chunk in parallel over tokens: the conv over the chunk, then
a chunkwise (WY-style) delta-product scan with 3 Householder steps per token, then the output
gate, the per-head RMS norm and `ssm_norm`. The dense projections around them are 04b's GEMMs.

### The arithmetic question this step must settle
llama.cpp's recurrence is sequential: one token, then its 3 Householder updates, then the next
token. A chunkwise scan is the same mathematics with a different rounding. Under the plan's rule
("the order follows speed"), R1 adopts the chunk algorithm and the CPU replay emulates it. The
replay then shows that our chunk code is exactly what we say it is. A second check is needed to
show that the chunk algorithm equals the recurrence: compare R1-chunk with R1-sequential
numerically.

Decode (one token per step, stage 5) stays sequential. A prompt that is prefilled and the same
prompt decoded token by token will therefore differ in the last bits. That is expected; the
prefix cache must restore from states made the same way it will continue.

### Work in
The `mistral5` worktree: `m5_gdp.h` (new), `m5_prefill.h`, `m5_order.h`, R1 (adds a chunk mode
for GDP selected by `m5_order.h`), and the CPU replay and `cpu_tp2`.

### Reuse
- PR #48's `k_nc_gdp_wy_prep16` and its scan (`nc_kernels.h` from line ~2205, `refs/pr/48`):
  16-token chunks give 48 Householder steps per chunk. Read it as a design reference, not code to
  copy.
- SYNC's candidates for the GDP token count: 512, 1,024, 2,048, 4,096 (layer batch sizes).

### Decisions already taken
- **Precision stays FP32** for the state, the WY factors and the scan accumulations. PR #48 keeps
  keys and WQT in FP16 (`__half2`). That is a semantic change, not an order. Do not adopt it in
  this step. If FP16 operands give a large measured speed-up, report the number as a proposal
  with its state and logit drift; the maintainer decides.
- The sub-chunk size (16 or another) is chosen by measurement, and recorded with its numbers.
- Conv history and the final state hand over between chunks exactly. The 04a chunk-boundary
  test still applies.

### Gate (each ≤ 5 min)
1. **Fast = R1 (chunk mode):** on qa0 and one 2,048-row chunk of the boundary prompt, every GDP
   block's output and final state are bit-identical.
2. **R1 = CPU, chunk mode:** block replay of all 32 GDP blocks on qa0, bit-identical.
3. **Chunk equals recurrence:** R1-chunk against R1-sequential on the 2,046-token boundary
   prefix: report the cosine and max relative error of every GDP block's final state and of the
   last row's logits. Gate on state cosine ≥ 0.99999 per block, and the same argmax.
4. **Speed:** GDP time per 2,048-row chunk before and after, and whole-chunk prefill tokens/s.

### Out of scope
Attention, MoE, exchange kernels; decode; FP16 operands (proposal only).

### Rules
GPU protocol as before: stop `nemochonk-hold`, wait for VRAM to clear, always restore with
`bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50` and confirm loaded.
110 W. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the chunk algorithm and sub-chunk size with numbers, the gate outputs with timings,
any FP16 proposal with its numbers, and the restore confirmation.

## Report

_(Codex appends here.)_

### Gate status

**Gate 3 failed on both criteria.** With independent 2,046-token
prefills, only blocks 0, 1 and 2 reached the 0.99999 state-cosine floor.
The first miss was block 4 (0.999971281236), the minimum was block 38
(0.994121580671) and the argmax changed from 1335 to 7532. Fast versus
R1 chunk, CPU replay and the 04a chunk-boundary check all passed.
The original thresholds stand. No work beyond 04c was started.

### Implementation

Local merge `48dafe1` brought in the brief and the precision decision.
`6fa94b5` adds the FP32 order, R1 chunk path, engine storage and CPU
oracles. `bdeb26b` adds the fast scan, chunk driver and standalone probe
mode. No shared Quartz kernel, attention, MoE, exchange or decode kernel
changed. All scan operands, factors, state and accumulators are FP32.
There is no FP16 variant or proposal.

**Eight tokens, 24 Householder steps, 16 value columns per workgroup.**
The convolution reads raw projections and the previous three rows in
time order. A separate launch advances history after every reader has
finished. SiLU, Q/K normalization, beta, decay, output gating, per-head
RMS and `ssm_norm` retain R1's arithmetic. The 04b GEMMs on each side
stay in place.

For each head and group, let P(t) be the product of decays through t,
and A(j,t) the product strictly after step j's token through t. The
coefficient of an earlier step j in step i is
`-beta_i * (dot(k_i,k_j) * A(j,token(i)))`. Forward substitution with
this strictly lower matrix solves for W and U, starting each row with
`(beta_i * P(token(i))) * k_i` and `beta_i * v_i`. Given incoming state
S, the innovations are `D = U - W S`. Queries use the decayed incoming
state and only innovations through that token's third update. The new
state is the decayed S plus the sum of decayed key × innovation outer
products. Products run in time order without dividing by prefix decays.
Dots add the even and odd FP32 FMA chains once. All triangular solves,
query corrections and state updates accumulate by FMA in step order.

Fast preparation spans groups. The scan keeps state columns in registers
and stages factors in shared memory. R1 instead reuses the original row
kernels around a separate triangular solve and writes the state after
each group. The CPU implementation works from GGML projections and
the original GGUF. `m5_order.h` selects `wy_f32` for prefill and keeps
the sequential `state_dot` for decode.

Group boundaries are absolute prompt positions. If a driver chunk
ends inside a group, the engine keeps its prepared rows and the state
at the last completed group. It replays that short prefix with the next
rows, discarding already emitted outputs. The last prompt chunk commits
even a partial group before decode. The ledger in `m5_engine.h` covers
these tails, inputs, factors and a state/history snapshot. All are
card-local. The two-device waits before peer reads and before reuse
of partials, and the winner publication and completion waits, remain
in place.

### Measurements behind the order

A single-layer HIP-event probe on one 110 W MI50 used synthetic FP32
inputs, one warmup and medians of five. The initial 2,048-row preparation
plus scan times at eight value columns were

| Tokens/group | 4 | 7 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|
| ms | 10.332 | 7.245 | 7.200 | 7.693 | 12.663 |

At eight tokens and 16 columns the same probe took 1.515, 3.018, 5.902
and 11.856 ms for the four SYNC layer sizes 512, 1,024, 2,048 and 4,096.
The driver remains capped at 2,048. Vector loads and staging the causal
query–key products in shared memory reduced the 2,048-row time further.
With that layout the warmed scan medians for 2, 4, 8 and 16 interleaved
FMA chains were 2.648, 2.735, 2.734 and 2.686 ms. The winning two-chain
preparation plus scan measured 4.100, 4.102 and 4.102 ms across three
rounds. R1 and both CPU tools adopted that order.

An earlier four-chain 2,048-row check reached R1's existing router tie
guard at layer 23. The C test failed after 152.714 s and the exit
handler restored the service. No tie handling changed.

### Exact checks

The standalone probe used `QZ_M5_GDP_MODE=r1` and `QZ_M5_GDP_TAP=1`
on qa0 with the 20 forced inputs after the prompt. Its 21 predictions
equaled the forced IDs. It took 4.261 s after load and 25.050 s wall.
`r1_replay --gdp` independently replayed every row of each GDP block.
`cpu_tp2 qa0 --chunk` started at the token IDs, passed the prompt's WY
state to sequential decode and compared every decision.

```text
PASS 32 GDP blocks, 29 rows, all heads, histories, states and residuals bit-exact in 9.471 s
PASS qa0: exact 21/21 rows, argmax 21/21, 5505024 logits in 12.668 s
```

With `QZ_M5_GDP_MODE=check`, each card ran fast and R1 from the same
raw projections and separate state and history. The comparison checks
FP32 bits after the learned norm, before the output GEMM, plus every
final state and history element. The 2,048-row chunk uses the 2,046
boundary IDs and the first two IDs from `boundary.force`.

| Prompt | Outputs/card | State/card | History/card | Wall with load |
|---|---:|---:|---:|---:|
| qa0 | 712,704 | 3,145,728 | 811,008 | 29.708 s |
| boundary | 50,331,648 | 3,145,728 | 811,008 | 150.555 s |

Every value on both cards was bit-exact. The final order completed
the 2,048-row gate with the existing router guard active. Checked
prefill took 129.878 s, with one cycle, return 0 and stop 0.

The qa0 run matched all 358 first-decision taps from standalone R1.
The 04a boundary check returned the same 21/21 greedy IDs with the
default chunk limit and with `QZ_M5_TEST_CHUNK=7` (7+7+7+7+1).
All 1,092 files compared byte for byte in 0.111 s. The checked single
chunk took 1,883.666 ms for prefill and 2,096.133 ms for decode. The
five chunks took 1,869.871 ms and 2,095.218 ms, 24.835 s wall with load.

### Recurrence comparison

Both runs start at zero, consume exactly `boundary.i32` (2,046 IDs)
and use the 04b projections. The sequential baseline took 139.781 s
for prefill and 160.631 s including load.
R1 chunk took 128.308 s for prefill and 149.007 s including load.
On the last row, sequential R1 scored IDs 1335 and 7532 at 12.354473
and 11.877588. R1 chunk scored them at 10.701762 and 12.066342. Both
runs returned 0 with stop 0.

The state comparison joins both cards' 24 × 128 × 64 active elements.
For sequential reference x and chunk result y, max relative is
`max_i |y_i−x_i|/|x_i|` with equal zeros counted as zero. Small
reference components can make this large. The scaled column gives
`max |y−x| / max |x|` for the whole tensor. Cosines use FP64. The first four measurements
compare the independent passes. The final two columns hold each
block's inputs fixed as described below.

| Block | Cosine | Max relative | Scaled | Max absolute | Same-input cosine | Same-input max relative |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.999999999997 | 0.102442 | 3.63123e-06 | 5.36442e-06 | 0.999999999997249 | 0.10244209 |
| 1 | 0.999999947737 | 204.785 | 0.000171917 | 0.00208372 | 0.999999999998281 | 0.047911532 |
| 2 | 0.999999044163 | 2608.52 | 0.000611381 | 0.00136733 | 0.999999999996965 | 0.093853547 |
| 4 | 0.999971281236 | 1809.66 | 0.00327688 | 0.00603428 | 0.999999999998389 | 0.074423713 |
| 5 | 0.999989270792 | 1228.16 | 0.00253239 | 0.00503017 | 0.999999999999027 | 0.02423407 |
| 6 | 0.999971090952 | 361.706 | 0.00334915 | 0.00334078 | 0.999999999997328 | 0.14022934 |
| 8 | 0.999928367454 | 1063.66 | 0.00625605 | 0.00740702 | 0.999999999998856 | 0.10560017 |
| 9 | 0.999918688938 | 1110.49 | 0.00523623 | 0.00999382 | 0.999999999997499 | 0.097562574 |
| 10 | 0.999931490339 | 6805.24 | 0.00618639 | 0.00946721 | 0.999999999998088 | 0.12173312 |
| 11 | 0.999875633463 | 3875.43 | 0.0119121 | 0.0201021 | 0.999999999997682 | 0.27688935 |
| 13 | 0.999714858253 | 4505.77 | 0.00882067 | 0.0107994 | 0.999999999998769 | 0.058644046 |
| 14 | 0.999836100751 | 10849.5 | 0.00383564 | 0.00660142 | 0.999999999998664 | 0.069524051 |
| 15 | 0.999819635348 | 5418.51 | 0.00844954 | 0.0178842 | 0.999999999997933 | 0.014278916 |
| 16 | 0.999623796771 | 7721.81 | 0.0458604 | 0.0780934 | 0.999999999996849 | 0.035905643 |
| 18 | 0.998771734926 | 34188 | 0.00802403 | 0.0189889 | 0.999999999998954 | 0.02534107 |
| 19 | 0.998382747338 | 54253.2 | 0.0242025 | 0.0200788 | 0.999999999998878 | 0.053278829 |
| 20 | 0.998332584074 | 2544.93 | 0.0206406 | 0.0275728 | 0.999999999997850 | 0.7463595 |
| 21 | 0.998691648070 | 522856 | 0.0436551 | 0.0816488 | 0.999999999998369 | 0.44270526 |
| 23 | 0.999126926441 | 32479.3 | 0.0223455 | 0.0333575 | 0.999999999998735 | 0.051435242 |
| 24 | 0.999288250550 | 14302.6 | 0.00954648 | 0.0412404 | 0.999999999999735 | 0.043905608 |
| 25 | 0.998918700655 | 17668.5 | 0.0138553 | 0.0406118 | 0.999999999998428 | 14.897206 |
| 26 | 0.999659041919 | 3551.48 | 0.00424532 | 0.0366848 | 0.999999999996103 | 0.43919676 |
| 28 | 0.999185609863 | 14143.3 | 0.0126036 | 0.0477549 | 0.999999999998154 | 0.060291345 |
| 29 | 0.999041587569 | 23944.9 | 0.0314834 | 0.148915 | 0.999999999991188 | 0.040631 |
| 30 | 0.999482567289 | 3736.02 | 0.0343316 | 0.167478 | 0.999999999997398 | 1.7604225 |
| 31 | 0.999008928229 | 12752.5 | 0.0235111 | 0.132784 | 0.999999999998053 | 0.042792745 |
| 33 | 0.998386547282 | 20272.9 | 0.0438547 | 0.125791 | 0.999999999997222 | 0.65581161 |
| 34 | 0.998473924951 | 7261.33 | 0.0344604 | 0.123633 | 0.999999999997000 | 0.13313063 |
| 35 | 0.997122066480 | 6537.38 | 0.0677371 | 0.58636 | 0.999999999960032 | 0.39035501 |
| 37 | 0.996381498655 | 11983 | 0.0586813 | 1.13979 | 0.999999999997474 | 0.44092284 |
| 38 | 0.994121580671 | 95517.7 | 0.101521 | 0.867517 | 0.999999999992911 | 0.071306172 |
| 39 | 0.999137454774 | 23491.3 | 0.0122627 | 0.138611 | 0.999999999997883 | 0.30239655 |
| logits | 0.963676698720 | 9.06404e+06 | 0.375027 | 4.63326 | — | — |

### Isolating the drift

The table above compares two complete forward passes. A second
diagnostic (`QZ_M5_GDP_MODE=local`) evaluated the original sequential
GDP on each WY block's actual incoming projections with a separate
state and history. It kept the WY outputs for the rest of the model.
This removes earlier layers' differences from each individual scan
comparison.

All 358 ordinary taps from this diagnostic matched the independent R1
chunk run byte for byte, including logits. It took 154.913 s for prefill
and 175.635 s with load. With inputs held fixed, **32/32 states exceed
0.99999**. The minimum was 0.999999999960032 at block 35. The largest
relative L2 error was 9.055e−6 and the largest absolute difference was
3.0041e−4. This check isolates the effect of the FP32 scan order. It
does not satisfy the failed end-to-end gate.

The first block already shows how the trajectories separate. Its
post-norm head outputs differ by at most 3.385544e−5. Repacking those
two saved panels with 04b's quantizer rules changes **33 of 3,142,656
Q8 codes and 39 of 98,208 scales**, spread across 71 of 2,046 rows.
For example, at zero-based row 198, channel 32, −0.33891520 and
−0.33891505 quantize to −71 and −70 respectively. The last row's
block-0 residual is still identical. At block 1 the final-row input
to the mixer still matches, but the recurrent state incorporates the
earlier changed rows and the outgoing residual already differs.
By block 4 the last-row normalized mixer inputs have cosine 0.99995044.
On the last row, seven of the 28 routed blocks have different top-ten
expert sets (19, 27, 28, 29, 32, 36, 37).

These results point to propagation through the Q8 projections and
later layers after the initial FP32 rounding change. The individual
scans agree closely on identical inputs, and the fast and replay
implementations agree exactly on the chosen order. The independent
runs still produce different predictions. I kept the measured order
and the stated gate and stopped at 04c.

### Speed

Both builds used `QZ_M5_GDP_PROFILE=1`, the same 2,048 input IDs, TP2
P2P, context 65,536 and `max_new=1`. The timer synchronizes both devices
around each GDP block, from convolution through the learned norm,
excluding the surrounding projections. No taps or comparison kernels
were enabled. The C API prefill counter excludes model load.

| Mode | GDP, 32 blocks | Whole prefill | Tokens/s | Wall with load |
|---|---:|---:|---:|---:|
| 04b sequential | 14,834.910 ms | 139.748 s | 14.65492 | 160.765 s |
| 04c FP32 WY | 179.128 ms | 125.219 s | 16.35531 | 145.975 s |

GDP was 82.8× faster and accounted for 0.143% of the new prefill time.
Throughput rose 11.6% in this before-and-after measurement.

### GPU protocol

All six GPU sessions stopped the `nemochonk-hold` user unit, waited for
both cards to clear before testing and again before restoring, then
ran `bash build/nemo/model/restore.sh` from
`/home/iacopo/projects/mxfp4-mi50` in an exit handler. This included
the failed four-chain run. The GPU timeout was 283 s with a 3 s kill
grace per process. The service reported loaded with the active MainPID
after every session. The first five PIDs were 1269830, 1270784, 1276899,
1278596 and 1280007.
The longest test took 175.635 s including load. Both cards showed
32,741 MiB free before the last restore. The final restore and live
unit and power-cap checks gave

```text
{"status": "loaded", "pid": 1295771, "context": 33024, "seconds": 23.4}
MainPID=1295771
ActiveState=active
43 power1_cap=110000000 µW (110 W)
63 power1_cap=110000000 µW (110 W)
```
