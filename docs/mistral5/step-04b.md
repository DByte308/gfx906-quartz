# Step 04b: fast dense prefill GEMM (Q8_0 × Q8 activations)

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.1. Depends on step 04a.

## Brief

### Goal
Every dense Q8_0 projection in prefill (GDP q/k/v/gate/beta/alpha/out, MQA q/k/v/o, indexer
projections, dense and shared FFN, latent down/up, router, head) runs as a fast int8 GEMM over
the chunk. The rest of the chunk still uses R1 kernels.

### Work in
The `mistral5` worktree: `m5_gemm.h` (new), `m5_prefill.h`, `m5_order.h`, R1's matvec and
quantizer, and the CPU replay (`tests/mistral5/r1_replay.*`, `cpu_tp2.*`).

### Reuse
- `quartz/kernels/pf_gemm.h` (int8 row tiles with per-32 scales) and `pf_gemm_sm.h`; qwen4's
  `qwen4_gemm.h` for the dispatch. Use them as they are if their order fits. If a change is
  needed, put it in `m5_gemm.h`, not in the shared header: the shared kernels must stay
  bit-identical for the other archs.
- The router is FP32 in llama.cpp (03b). Keep it FP32: a small GEMM of its own, or the R1
  kernel if it is not measurable.

### Decisions already taken
- Int8 class (plan, stage 4.1). The activation quantizer rounds as R1 does: FP16-rounded scale
  maxabs/127, round to nearest even using the original max, zero blocks give zeros.
- **The order follows the GEMM.** Write the fast kernel's accumulation order into `m5_order.h`
  (dense entry). R1's dense matvec and both CPU tools switch to it. Then fast = R1 bitwise, and
  R1 = CPU replay bitwise, both with the new order.
- No speed is traded for an order. If the fastest kernel has an order that the CPU replay cannot
  express, stop and report.

### Gate (each ≤ 5 min)
1. **Fast = R1:** for one chunk of qa0 and one 2,048-row chunk of the boundary prompt, every
   dense projection output is bit-identical between the fast GEMM and R1 (with the new order).
2. **R1 = CPU, after the order change:** block replay on qa0 (9 rows × 40 blocks + head) and
   `cpu_tp2` on qa0, both bit-identical.
3. **Speed:** prefill tokens/s at 2,048 rows, before and after, and the share of chunk time now
   in dense projections versus the R1 parts. The total stays far below target until 04e.
4. **Other archs:** if any shared file changed, the device ISA of the existing TUs is unchanged.

### Out of scope
GDP, attention, MoE and exchange kernels; decode.

### Rules
Same as 04a.

### Report back (append below)
The commits, the chosen kernel(s) and their order, the gate outputs with timings, and the
restore confirmation.

## Report

_(Codex appends here.)_

### Result and arithmetic

**PASS.** Local merge `e93ad31` brought in the updated plan. Commit
`4a49857` sets the dense order in `m5_order.h` and implements it in R1
and the graph shared by `r1_replay` and `cpu_tp2`. Commit `5bfe4b6`
runs the prefill projections over the chunk.

The fastest measured tiles all use the same order. For each output,
`dense = block32_fma` walks K in ascending blocks of 32. Form one exact
signed int32 dot per block, multiply the two expanded FP16 scales in
FP32 and accumulate with one FP32 FMA. There is no floating-point
reduction across lanes or dependence on the token count. R1 uses eight
lanes per output with integer XOR sums at 4, 2, 1. The CPU tools use the
original GGUF blocks and TP2 view strides, GGML's Q8_0 conversion and
`std::fma`. Packing rounds maxabs/127 to FP16 and rounds the codes to
nearest even using 127/maxabs from the original maximum. Zero blocks
produce all zeros.

The other 19 orders stay at `llama_cpu`. The router uses a 4-token by
4-output FP32 tile with 32 strided FMA chains and the R1 shuffle sums
at 16, 8, 4, 1, 2. The FP32 index weights use the same R1 dot across a
two-dimensional grid. GDP, attention, routed experts and the peer sums
still use the R1 row kernels. Both cards finish producing a chunk's
partials before peer reads begin and finish all reads before reuse.
The final argmax retains both publication and completion waits.

### Tile choice

A 1.797 s HIP-event comparison on one 110 W MI50 covered 16 TP2 shapes
at 29 and 2,048 rows. Times below are warmed medians of three batches,
in µs per launch. K is the contraction width and N the output width.

| Rows | K × N | Selected tile | µs | Alternative | µs |
|---:|---:|---|---:|---|---:|
| 29 | 3072 × 6144 | pf_gemm_sm | 124.4 | p4 64 × 64 | 189.5 |
| 2048 | 3072 × 12 | pf_gemm_sm 32 × 16 | 39.7 | pf_gemm | 142.7 |
| 2048 | 3072 × 256 | p4 128 × 32 | 219.2 | pf_gemm | 260.1 |
| 2048 | 3072 × 4608 | pf_gemm | 2697.9 | p4 128 × 64 | 2706.0 |
| 2048 | 384 × 3072 | p4 128 × 64 | 260.6 | pf_gemm | 338.3 |

Short chunks use the shared small-M dispatch, with a local exception
for K = 384 at eight rows or fewer. Its 12 blocks require groups of four
to avoid a final read past K. At 2,048 rows the GDP K/V projections use
`pf_gemm` and alpha uses the 32 × 16 tile. Remaining projections use
Qwen4's `p4_gemm` with coalesced FP32 stores, 128 × 32 through N = 512
and 128 × 64 for wider outputs. The head computes all
rows in 16 vocabulary tiles per card, reusing the completed expert-up
scratch. Only the final row needs a full set of logits. The quantizer
storage in `m5_engine.h` includes ledger entries for the packed input
and check results, padded rows and 16-byte alignment for vector stores.

### Bitwise gates

`QZ_M5_GEMM_CHECK=1` re-quantizes the same FP32 inputs with the R1
quantizer, then compares each output's raw bits against the R1 matvec
before the next operation. It also checks the FP32 router and index
weights and exercises the otherwise skipped index queries and weights
on dense prefixes without changing the mask. The C API ran one chunk
with `max_new=1`, TP2 over P2P and context 65,536. The 2,048 inputs are
the 2,046 IDs from `boundary.i32` followed by the first two IDs from
`boundary.force`. Both calls returned 0 with stop 0.

| Input | Panels per card | Exact FP32 values per card | Checked prefill | Wall with load |
|---|---:|---:|---:|---:|
| qa0, 29 rows | 444 | 25,465,248 | 2.288 s | 22.932 s |
| boundary, 2,048 rows | 444 | 1,798,373,376 | 160.445 s | 181.399 s |

Both cards passed every panel, including every head tile. All 358 qa0
first-decision tap files (68,109,600 bytes) also matched standalone R1.
A separate 30-position context with `QZ_M5_TEST_CHUNK=7` passed the same
checks and all 358 taps across four seven-row chunks and a one-row tail
(2.428 s prefill, 23.404 s with load).

Standalone R1 ran qa0 with 29 prompt IDs and 20 forced inputs in 5.335 s
including taps (26.000 s with load). All 1,960 stream pairs and 49
argmax pairs agreed. With the new order the two CPU checks reported

```text
r1_replay --qa0   PASS 360 blocks, 9 heads bit-exact in 18.533 s
cpu_tp2 qa0       PASS exact 21/21 rows, argmax 21/21, 5505024 logits in 13.029 s
```

Replay covers decisions 0–8, each with 40 blocks and the head.
`cpu_tp2` runs from token IDs. The final standalone R1 build after
factoring out the shared row launches reproduced all 3,234 tap files
from the CPU-validated run byte for byte (26.249 s with load, 0.288 s
to compare).

### Throughput and isolation

With checks, taps and profiling disabled, the same 2,048-row C API
request measured the following. The prefill counter excludes model load.

| Build | Prefill | Tokens/s | Wall with load |
|---|---:|---:|---:|
| 04a baseline | 210.674 s | 9.721 | 231.524 s |
| 04b | 139.823 s | 14.647 | 160.682 s |

That is 50.7% more tokens per second and 70.850 s less prefill time in
this single before-and-after measurement.

A separate `QZ_M5_GEMM_PROFILE=1` run synchronized both cards around
each dense group. Of 139,730.305 ms inside the chunk, packing and dense
projections including router and head took **565.679 ms (0.405%)**.
R1 and remaining driver work took **139,164.626 ms (99.595%)**.
The profiled run took 160.628 s with load.

`git diff --exit-code e93ad31..5bfe4b6 -- quartz/kernels quartz/arch/qwen4`
was empty. Only the Mistral5 translation unit rebuilt for `make -j12 lib`
(6.395 s including relink). No shared file changed, so the conditional
ISA comparison did not apply.

### GPU protocol

All four sessions stopped the user unit `nemochonk-hold`, waited for
both MI50s to clear before testing and again before restoring, and ran
`bash build/nemo/model/restore.sh` from
`/home/iacopo/projects/mxfp4-mi50` on exit. Both cards showed 32,741 MiB
free before each restore. Every GPU process had a 283 s timeout and a
3 s kill grace. The longest test including load took 231.524 s. Each
restore reported loaded with the active unit's PID. The first three
were 1241179, 1242600 and 1254600. The final restore and live check gave

```text
{"status": "loaded", "pid": 1259673, "context": 33024, "seconds": 23.53}
MainPID=1259673
ActiveState=active
43 power1_cap=110000000 µW (110 W)
63 power1_cap=110000000 µW (110 W)
```
