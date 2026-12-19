# Step 05b: decode megakernel, fast

Phase B. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 5. Depends on step 05a.

## Brief

### Goal
Bring the decode megakernel to the lab's speed or beyond, staying bit-identical to R1 (decode
orders).

### Reuse
SYNC, `/home/iacopo/projects/mxfp4-mi50` (port, don't include):
- **Low2 MXFP4 GEMV with pinned loads:** `gemv_mxfp4.hip`, `nemo/encoding/pin.inc`. Each
  32-weight block costs 9 vector instructions in Low2, against 11 in perm16. Load pinning took
  gate/up at T=1 to 88.9% of the HBM2 streaming peak.
- **Single-token MoE dispatch by router rank:** `nemo/route/one.h`, `single.h`. Each router rank
  names its own output slot; filter by owner, no readback and no sort. 107 µs per layer against
  142 µs for individual launches. Here every expert is split across the cards (TP), so each card
  runs all 10 experts on its half. Retune for the 2,048 × 768 / 768 × 2,048 shapes. The 64-block
  down kernel suits TP2; PR #48's note about LDS sized for 1,024 values per expert does not apply
  to TP2.
- **Native Q8_0 dense GEMV:** the lab's FDOT2 path (`results/nemo/model/q8/native.patch`), or the
  codebase's own `quartz/kernels/gemv.h`. Pick by measurement.
- **P0's decode exchange:** the single-row fused HC sum (`results/nemo/model/p0/README.md`).
- Decode-side mixed MMVQ choices are allowed: one row per step makes the choice fixed.

### Decisions already taken
- Orders follow the fastest kernels; R1 decode and the CPU tools adopt them (decode entries).
- No precision changes without the maintainer: FP32 accumulations, FP16 K/V.

### Gate (each ≤ 5 min; one process)
1. **Bitwise vs R1** (`QZ_M5_MSCHK=1`): the same set as 05a (qa0, qa1, code with 32 steps; the
   boundary across 2,048 → 2,060).
2. **R1 = CPU** with the new decode orders: `cpu_tp2` on qa0's decode steps.
3. **Speed** (unprofiled, steps/s), against the lab's P0 graph decode with MTP off:
   - the short code prompt plus 39 steps: lab 65.7;
   - 64 steps after a cold 54,588-token prefill: lab 37.0.
   This is the phase B performance check for decode. If it is missed, report the largest phase
   with a proposal.
4. **Time per phase** for one decode step (profiling build): GDP, MQA (dense and sparse), MoE,
   dense, head, barriers and exchange.

### Out of scope
MTP (stage 7), sampling, batching, the page pool.

### Rules
GPU use: free MI50s, leave empty. Exchange rule; writes only. Local commits only, no
attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the kernels chosen with numbers, the gate outputs, and the per-phase breakdown.

## Report

_(Codex appends here.)_

### Implementation and kernel choices

Local merge `04cea8e` brought in the brief. Commit `72226c1` implements
the fast cycle, the two decode order changes, R1 and CPU replay, and
opt-in profiling. Shared kernel headers and other architectures are
unchanged. One persistent grid per card runs all 40 blocks and the head
per token. No graph, MTP, sampling or batching is involved.

The isolated tests used real TP2 weights and fixed inputs on each MI50.
Times below are µs per call, median of five HIP event batches of 20,
after two warmups, with 480 workgroups of 256 threads. Each pair gives
card 0 / card 1.

| Q8_0 rows × K | Lab FDOT2 port | Quartz coal16 |
|---|---:|---:|
| 4,608 × 3,072 | 39.709 / 39.885 | 18.622 / 18.534 |
| 131,072 × 3,072 | 1,488.422 / 1,563.462 | 707.350 / 741.154 |
| 3,072 × 768 | 14.655 / 14.703 | 9.287 / 9.263 |
| 3,072 × 384 | 9.007 / 9.047 | 6.112 / 6.095 |

- **Dense.** Chose `qz_gemv_coal16_t1` with one wave per row. The
  6,144-wide case uses two groups of three shared 1,024-byte chunks.
  Stage the packed input once in LDS across projections. The table
  excludes input quantization. The FDOT2 operand conversions stayed
  in the timing harness. Production retains Q8_0 activations, FP32
  accumulations and FP16 K/V. Each wave saves its head winner as it
  writes logits, leaving only 480 candidates per card. This reduced
  the short profiled head from about 1.05 ms to 0.53 ms.
- **MoE.** Both cards run all ten router ranks on their local slices.
  Each tile addresses its rank directly, with no sort or host readback.
  The Low2 kernel pins payload, exponent and activation loads before
  expansion. The 24-block up dot uses 32 lanes and the 64-block down
  dot uses 64. Each tested tile matched R1 for every output on both
  cards at block 7 with ten distinct experts.

| Rows per tile | Up 2,048 × 768 | Down 768 × 2,048 |
|---|---:|---:|
| 2, unpinned | 18.206 / 18.318 | 15.799 / 15.751 |
| 2, pinned | 14.375 / 14.351 | 13.143 / 13.111 |
| 4, unpinned | 16.511 / 16.519 | 15.655 / 15.703 |
| 4, pinned | 14.895 / 14.959 | 14.383 / 12.879 |
| 8, pinned | 13.903 / 14.231 | 14.927 / 16.063 |

In the resident cycle, pinned up/down tiles of 2/2, 8/2, 4/2 and **4/4**
gave 74.68, 72.16, 74.07 and **74.81 steps/s** respectively in short
12-step profiling trials. On card 1 the up/down phases took 541/479 µs
for 4/4 versus 623/497 µs for 2/2. Use 4/4 and two workgroups per CU
(120 × 256, checked against HIP occupancy). One per CU gave 67.53
steps/s. The chosen unprofiled build uses 128 VGPRs, 23,488 bytes LDS
per workgroup and 384 bytes private storage per thread. It still spills.

### Arithmetic and exchange

- `m5_order.h` records both changed orders. Q8 decode adds the two
  16-byte integer dots exactly, then rounds each FP32 multiplication
  separately, weight scale first and activation scale second. Block
  `b` goes to lane `b % 64` in ascending order, followed by XOR
  32, 16, 8, 4, 2, 1. R1 uses scalar bytes and the CPU reads GGUF
  blocks. HC and routed latent RMS sum rounded FP32 squares in double
  at stride 256, then reduce each wave by the same XOR offsets and add
  `(0+2)+(1+3)`. R1 emulates four waves with one. Both CPU tools use
  the prompt boundary to choose the order. Prefill orders are unchanged.
- Sparse MQA shares the prefill radix cutoff, emits ties in time order
  and compacts keys into the idle ID buffers. Softmax keeps the original
  groups of eight. Each of 32 value lanes visits its own retained times
  in ascending order, updating four adjacent FP32 columns per weight.
- A grid barrier publishes the local partial. Block zero pushes groups
  of four FP32 values to the peer's alternating inbox. Every writer
  fences before the ready signal. Waits and reads are local. The
  card 0 + card 1 sum feeds the HC mix/write directly, or the routed
  latent update. Sending generation i+2 requires the peer's i+1 signal,
  which follows consumption of i. The head pushes its winner and uses
  the same ticket protocol. There are 100 data exchanges and one head
  exchange per token, with no peer reads.

### Exactness gates

`QZ_M5_MSCHK=1` compared both cards with R1 from identical incoming
states. Decision zero came from prefill. Each short case emitted 33
predictions and ran 32 actual decode cycles. The boundary started at
2,046 prompt tokens and covered 2,047 through 2,060 visible keys.

| Input | Exact steps | Exact blocks | First / last ID | Checked decode ms | Test s |
|---|---:|---:|---:|---:|---:|
| qa0 | 32/32 | 1,280/1,280 | 34 / 36096 | 4,964.436 | 5.128 |
| qa1 | 32/32 | 1,280/1,280 | 34 / 67951 | 4,726.574 | 4.818 |
| code | 32/32 | 1,280/1,280 | 34 / 2093 | 4,626.133 | 4.717 |
| boundary | 14/14 | 560/560 | 2352 / 2261 | 3,020.597 | 4.458 |

All **4,400 blocks**, **28,835,840 decode logits** and **110 greedy
IDs** matched bitwise, including the three streams, GDP state and
history, live K/V and index keys, and router tie counters.
`cpu_tp2 ... qa0 --greedy` reproduced **33/33 rows, 33/33 argmax
IDs and 8,650,752 logits** with zero differences in 21.400 s, checking
the prompt prediction and all 32 feedback steps from the GGUF and IDs.

### Phase B decode performance

Both unprofiled gates passed with MTP, checking and taps off. Rates use
the C API's decode wall time, excluding prefill and model load. The
prefill prediction is separate from the counted steps. Both cases
started with fresh state, zero cached tokens and a 65,536-position
reservation. The long input repeats and truncates the lab's
`data/nemo/route/32768/tokens.i32` as in 04f.

| Prompt | Cold prefill ms | Steps | Decode ms | Steps/s | P0 | Gain | Test s |
|---|---:|---:|---:|---:|---:|---:|---:|
| code, 29 | 79.528 | 39 | 488.298 | **79.8692** | 65.7 | +21.6% | 0.581 |
| 54,588 | 47,979.101 | 64 | 1,365.807 | **46.8587** | 37.0 | +26.6% | 49.356 |

Short decode took 12.520 ms/step, **4.24×** the 05a throughput. All
33 predictions overlapping the checked code run agreed, and prediction
40 was 1041. Long decode took 21.341 ms/step after 27 prefill chunks,
with first/last IDs 1110 / 3150. The launch counters were 39/39 and
64/64 on the two cards.

### One-step phase profile

Build with `-DQZ_M5_CYCLE_PROFILE` and set `QZ_M5_PROFILE_POS` to the
zero-based position of interest. These are device µs on the third
decode step of each fresh run, at 32 and 54,591 visible keys. Each
column is one card's full timeline. The cards run concurrently.
The 25 MHz realtime clock measures work through the last workgroup
arrival, then barrier time through release observed by block zero.
The instrumented build and host trace readback are excluded from the
speed measurements.

| Phase (µs) | Dense 0 | Dense 1 | Sparse 0 | Sparse 1 |
|---|---:|---:|---:|---:|
| GDP | 2,510.40 | 2,530.40 | 2,446.72 | 2,463.20 |
| MQA and indexer | 335.20 | 336.32 | 9,018.72 | 9,206.08 |
| MoE | 3,960.48 | 3,986.24 | 3,823.84 | 3,858.24 |
| Dense | 2,358.24 | 2,377.76 | 2,297.12 | 2,332.16 |
| Head and winner | 523.20 | 524.80 | 521.92 | 521.76 |
| Grid barriers | 830.08 | 831.68 | 827.84 | 834.08 |
| Exchange and HC write | 2,246.24 | 2,178.56 | 3,021.12 | 2,136.32 |
| Embedding | 4.64 | 4.64 | 4.32 | 4.96 |
| Total | 12,768.48 | 12,770.40 | 21,961.60 | 21,356.80 |

GDP and MQA include their input projections and output packing.
Dense includes the mixer output projections, main HC reads and norms,
and the dense and shared FFNs. MoE includes the shortcut read, routing,
latent projections, expert GEMVs, activation, packing and weighted sum.
On card 1 the up/down kernels accounted for 514.88/490.72 µs in the
short step and 505.44/473.28 µs in the long step. Exchange includes
waiting for the other card. Each clock starts at that card's kernel
entry, so skew can show up in exchange and the two totals can differ.
There were 968 dense and 1,000 sparse grid barriers per card. MoE was
largest on the short step. MQA and indexing were largest at 54K.

### Test environment

The library, standalone R1 probe and both CPU tools built successfully.
One GPU process loaded the TP2 weights once in 20.460 s and bound fresh
state for each test. Short tuning probes also used repeated saved
cache rows to isolate sparse phases. Both long results above used
actual cold prefill. The two profile cases took 0.150 s and 48.403 s.
Each GPU case had a 255 s watchdog and the CPU check a 270 s timeout.
The longest GPU case took 69.816 s including the one-time load.

`rocm-smi --showuse --showpids` ran before loading and before each
test case. No check found another process holding either card. The
driver exited successfully. The final check showed no KFD processes,
both MI50s at 0% busy and idle VRAM of 10,911,744 / 10,891,264 bytes
at 43:00.0 / 63:00.0. Both power caps remained 110 W. Nothing was
restored. Work stopped at 05b.
