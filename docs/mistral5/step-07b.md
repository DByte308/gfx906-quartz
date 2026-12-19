# Step 07b: MTP fast

Phase C, stage 7. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 7. Depends on step 07a.

## Brief

### Goal
Make MTP pay. In 07a the verifier runs its target rows **one after another** inside the grid, so a
2-row round costs about two decode steps plus the draft: 64.5 steps/s with MTP against 79.4
without. The verify rows must share each weight read.

### Work
1. **Multi-row verify:** every weight (Q8 GEMV, Low2 MXFP4 experts, head) is read once per round
   and applied to all verify rows: T-row GEMV as qwen4's verify (`qwen4_cycle.h` `q4_verify`,
   `quartz/kernels/gemv.h` is already T-row) and SYNC's multi-row MoE (`nemo/route/`, the lab's
   `mtp` build). Each row's arithmetic stays exactly its decode order, so a verified row still
   equals a decoded row bitwise (the GEMV lanes compute the rows independently).
   - The sequential parts stay sequential per row where the math needs it: GDP recurrence
     (row 2 needs row 1's state), the MQA attention of row 2 sees row 1's K/V. Do those per row
     inside the fused kernel; batch everything that only reads weights.
   - MoE: the two rows' expert sets overlap partly; read each needed expert once.
2. **Draft cost:** profile `m5_draft` (embedding, norms, `eh_proj`, the block, the head) and
   fuse it into the verifier's launch if that removes a barrier set, as qwen4's fused MTP +
   verify pair does.
3. **Depth:** measure 1 draft (2 rows) and, if the structure allows cheaply, 2 and 3 drafts
   (3–4 rows) with acceptance and steps/s; the lab found depth 1 best. Default stays 1 unless
   a deeper one is faster on both test prompts.

### Gates (each ≤ 5 min; one process; `QZ_M5_MTP=1`)
1. **Same output as MTP off** (07a gate 1 set) and **verify rows = decode rows** with
   `QZ_M5_MSCHK=1` (07a gate 2), bitwise.
2. **Rollback** forced-accept / forced-reject, as 07a gate 4.
3. **Speed** (unprofiled, paired with MTP off in the same process):
   - short code prompt + 39 steps: lab 77.1 with depth 1; ours must beat both 77.1 and our MTP
     off by ≥ 15%;
   - 64 steps after a cold 54,588-token prefill: lab 48.5.
   If missed, the per-phase profile of one round and a proposal.
4. **Per-phase time of one round** (profiling build): draft, verify by phase, rollback/commit.

### Rules
GPU sharing: a second Codex session works on prefill kernels in another worktree
(`gfx906-quartz-agy`) with single-card benchmarks and occasional whole-model runs. Check both
MI50s with `rocm-smi --showuse --showpids` before timing or loading; wait, never kill. Leave the
cards empty. Exchange rule, writes only. Local commits only, no attribution lines, every test
under 5 minutes.

### Report back (append below)
The verify kernel structure (what is shared, what stays per row), the depth measurements, the
gates with timings and the per-phase table.

## Report

_(Codex appends here.)_

**All four gates passed.** One draft and two target rows reached
**104.33 steps/s** on code and **59.84 steps/s** after 54,588 tokens.
All checked outputs and rollback snapshots matched bitwise.

### What changed

Implementation `bee0357`. The default remains one draft. The verifier
runs one layer loop over **both rows** on each card, using one grid
barrier timeline. The two resident grids each launch 120 workgroups
of 256 threads per card. The verifier uses 26,352 bytes LDS per group
and 128 VGPRs. It still spills (552 private bytes per thread).

- Q8 projections, including index queries, shared experts and the full
  vocabulary head, stage both packed activations. The T-row walker
  loads each weight vector and scale once and feeds separate integer
  dots and FP32 accumulators. K = 6,144 uses two groups of three
  chunks. The gfx906 disassembly of the head loop shows three vector
  and three scale loads feeding 24 DOT4s, with both activation rows
  using the same weight registers. The FP32 router and index projections
  also share weights. No arithmetic order or precision changed.
- Two waves pick the top ten independently using one staged bias.
  A ballot compacts their union, retaining both original ranks. Up
  and Down each visit one tile per distinct expert and output range.
  A common expert shares both the Low2/E8M0 loads and unpacking. The
  results scatter to each row's original ranks before its ordered sum.
- GDP advances the convolution window and each state column in token
  order in registers. Row zero writes live state and row one writes
  candidate state directly. MQA stores both K/V and index rows, shares
  the index dot inputs, then selects each causal prefix separately.
  The grid reduces integer radix counts and prefixes the counts above
  and at the cutoff in chronological order. Each row runs its original
  attention reduction on its own prefix. The speculative cache bytes
  are restored after the last reader. Rejection then needs no kernel.
- Each exchange sends both rows with one generation. Twelve workgroups
  handle 256 columns each (three groups for latent sums). Each pushes
  its own slices, fences the writers, publishes to the peer and waits
  on a local flag before the card-ordered sum. A grid barrier ends
  consumption before the next send. Receipt of that next generation
  proves the peer finished with the old alternating slot. Draft data,
  flags and winner are separate. There are four draft and 101 target
  tickets per round, with no peer reads.
- Draft and verify stay back to back on each stream. A single launch
  would still need the two-card draft winner before the second embedding
  and a grid barrier to publish it. There is no host wait or barrier set
  to eliminate. Depths two and three would require chaining extra NextN
  forwards, retaining speculative predictor cache rows and supporting
  partial promotion of several candidates. They were not cheap variants
  of this pair and were not measured.

### Correctness and rollback

The four cold comparisons took 22.927 s. All **114 IDs and 29,884,416
FP32 logits** matched MTP off bit for bit. With `QZ_M5_MSCHK=1`, 66
rounds checked **132 target rows and 5,280 block outputs** on each
card against serial R1, including rejected candidates. The check also
compared hidden rows, logits, state, history, ties, live and candidate
cache rows and the real draft.

| Prompt | IDs | Accepted / proposed | Off s | Checked s |
|---|---:|---:|---:|---:|
| qa0 | 33 | 11 / 20 | 1.316 | 5.576 |
| qa1 | 33 | 13 / 18 | 0.535 | 4.437 |
| code | 33 | 13 / 18 | 0.539 | 4.278 |
| 2,046 → 2,060 | 15 | 3 / 10 | 1.269 | 3.910 |

Forced tests now take the proposed ID from R1 before starting the
paired grid. The real draft still runs and the target decides acceptance.
Forced accept (16/16, 4.334 s) and reject (0/31 plus one plain step,
7.813 s) passed on qa0. At every callback the IDs, logits, GDP state,
history, router counters, page table and all 64 positions of trunk K/V
and index data matched MTP off, including untouched sentinel bytes.
Predictor hidden and cache matched serial advancement. The two runs'
114,610,194 checkpoint bytes matched. Total rollback gate 13.640 s.

Both cards also matched stable CPU sorting for the paired top-2,048
IDs and masks at 2,049, 54,590 and 54,591 keys, including ties across
workgroups and an all-equal prefix (0.159 s). The host layout test
passed 24,576 cases. The two live verifier activations reuse the cycle
arena. The workspace remains 541,992,192 bytes per card.

### Paired throughput at depth one

These are unprofiled C API decode wall times. Each case started cold
with zero cached tokens, with the same loaded TP2 model and fresh state.
The control disabled MTP execution on that model. Prefill produces the
first ID, followed by the counted decode steps. All 40 short and 65 long
IDs matched their controls. The long input repeats and truncates
`data/nemo/route/32768/tokens.i32` as in 05b.

| Prompt | MTP | Prefill ms | Steps | Decode ms | Steps/s | Accepted / proposed |
|---|---|---:|---:|---:|---:|---:|
| Code, 29 | Off | 81.575 | 39 | 479.963 | 81.2563 | — |
| Code, 29 | On | 83.238 | 39 | 373.800 | **104.3338** | 16 / 22 (72.7%) |
| 54,588 | Off | 34,507.927 | 64 | 1,422.261 | 44.9988 | — |
| 54,588 | On | 37,119.001 | 64 | 1,069.512 | **59.8404** | 24 / 39 (61.5%) |

Short figures are medians of three alternating pairs. Off measured
81.4254, 81.1975 and 81.2563 steps/s. On measured 104.0433, 104.3338
and 104.3605. The median beats off by **28.4%** and 77.1 by **35.3%**.
The long pair beats off by **33.0%** and 48.5 by **23.4%**. Both MTP
cases ended with one ordinary tail step. Cold long requests took
35.932 s off and 38.190 s on. The long prefill cost outweighed the
decode savings over these 64 steps.

### Per-phase profile

The instrumented build used the same loaded weights after timing.
These are accepted rounds at zero-based positions 71 and 54,654,
after a warm-up round on each prefix. The columns show concurrent
card timelines. The 25 MHz device clock charges work through the last
workgroup arrival to the phase, then release latency to grid barriers.
The extra profiling barrier per MQA block isolates KV rollback.
Promotion uses HIP events and includes the predictor cache update.

| Phase (µs) | Short 0 | Short 1 | Long 0 | Long 1 |
|---|---:|---:|---:|---:|
| Draft embedding | 4.16 | 5.76 | 4.32 | 4.32 |
| Draft RMS norms | 55.68 | 81.60 | 55.84 | 56.16 |
| Draft `eh_proj` and pack | 27.84 | 97.44 | 27.04 | 26.56 |
| Block 40 compute | 166.88 | 167.84 | 1,330.24 | 1,334.40 |
| Draft exchange | 101.92 | 24.96 | 31.52 | 24.64 |
| Draft head and winner | 1,257.92 | 1,258.08 | 523.36 | 523.20 |
| Draft grid barriers | 35.20 | 32.80 | 36.96 | 37.44 |
| **Draft total** | 1,649.60 | 1,668.48 | 2,009.28 | 2,006.72 |
| Verify embedding | 5.60 | 5.60 | 6.08 | 6.24 |
| GDP | 3,021.12 | 2,966.40 | 3,001.28 | 2,963.52 |
| MQA and indexer | 443.36 | 427.04 | 9,524.16 | 9,256.16 |
| Dense and HC reads | 2,819.68 | 2,826.88 | 2,798.08 | 2,801.92 |
| Router and latent path | 3,795.84 | 3,730.40 | 3,921.76 | 3,899.20 |
| Low2 Up | 926.40 | 895.20 | 985.44 | 960.00 |
| Low2 Down | 874.08 | 851.36 | 886.08 | 876.64 |
| Exchange and HC write | 2,186.72 | 2,387.52 | 1,024.80 | 1,394.24 |
| Head and winners | 548.00 | 549.92 | 557.28 | 558.72 |
| KV rollback | 17.28 | 15.84 | 21.76 | 20.80 |
| Verify grid barriers | 860.48 | 842.72 | 928.64 | 917.44 |
| **Verify total** | 15,498.56 | 15,498.88 | 23,655.36 | 23,654.88 |
| Promotion and NextN seed | 261.60 | 415.84 | 256.80 | 273.28 |

The synchronized host times for promotion were 449.45 and 353.67 µs.
The preceding short round at position 70 rejected. Its draft took
840.48 / 838.56 µs and verification 14,002.88 / 14,002.56 µs,
including 16.16 / 16.80 µs of KV rollback, with no promotion. Single
profiles include peer wait and can vary, particularly at the draft
head. Throughput above excludes instrumentation and trace readback.

### Run record

The first shared-weight build passed the bit checks but measured only
85.5084 steps/s short and 47.3868 long. Its long verifier spent
12.54–12.63 ms on MQA and 4.05–4.21 ms on exchange and HC writes.
That profile led to the distributed selection and sliced exchange
above, concurrent router selections and overlapping the shortcut read
with the mixer input read. The revised long verifier spent 9.26–9.52 ms
and 1.02–1.39 ms on those two phases.

The initial process exited before the revision. Each build used a
single load for its entire suite, including the profiling kernels.
The initial run took 141.045 s and the final one 137.311 s, both under
a 287 s timeout. The final load took 21.369 s with `QZ_M5_MTP=1` and
499,712 positions. `make -j6 lib` passed. Both MI50s stayed at 110 W.
The harness checked `rocm-smi --showuse --showpids` before each load
and request or profile, waiting for other jobs. The final process
released all allocations. Both cards then showed zero use, no KFD
processes and 10,911,744 / 10,891,264 bytes of baseline VRAM.
