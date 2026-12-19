# Step 06d: merge the prefill ISA work; default context

Phase C. Plan: [mistral5-plan.md](../mistral5-plan.md). Depends on step 06c.

## Brief

### Goal
Bring Antigravity's prefill kernel work into `mistral5`, verified, and set the default context.

### 1. Merge `mistral5-isa`
Branch `mistral5-isa` (worktree `/home/iacopo/projects/gfx906-quartz-agy`, read only for you)
has six committed optimizations on top of `67a7562`, each tested by Antigravity against the
04f R1 taps (358/358 byte-exact):
| Commit | What | Stage gain per 2,048-row chunk |
|---|---|---|
| `3851b25` | tiled FP32 router GEMM in LDS | dense −85 ms |
| `2fdaafb` | hand-scheduled 128×64 Q8 GEMM, fused GDP 6-way / MQA 4-way projections, `moe_join` in the down epilogue | dense −62 ms |
| `eaff3a4` | vectorized `pack_q8`, fused dense activation, LayerNorm + pack, tiled index weight | dense −11 ms |
| `c53d42a` | 4-bucket MXFP4 MoE MMQ, fused Up activation + pack | MoE −81 ms |
| `ffc4c6e` | shared-KV 8-head DSA attention, tiled indexer, wide radix select | MQA −55 ms (2K), −121 ms (4K) |
| `631ff5e` | GDP conv, WY prepare, pipelined scan, finish | GDP −103 ms |
Its last measurement: cold prefill **1,964 / 1,841 tok/s** at 2,048 / 4,096 (from 1,432 / 1,331).
Its worktree also has uncommitted work on `finish_sum` in `m5_prefill.h`: **do not take it**
(merge the branch's commits only: `git merge mistral5-isa`).

Steps:
- `git merge --no-edit mistral5-isa`. Resolve conflicts with 06a (workspace arena), 06b (paged
  K/V: the DSA kernels must read through the page table) and 06c (in-chunk GDP checkpoints:
  the new scan must write the stage copy). Keep both sides' behaviour.
- **Review** each kernel against the rule "no order or precision change": every `m5_order.h`
  entry unchanged, or changed consistently in R1 and both CPU tools with a note. Report anything
  that changes an order.
- Check the new workspace needs (the MoE buckets' buffers, LDS sizes) are charged in the arena
  and the preflight.

### 2. Default context
The maintainer decided: without `--max-ctx`, **640,000 positions with MTP off** and **499,712 with
MTP on** (capped to the preflight maximum if a card has less memory).

### Gates (each ≤ 5 min; one process)
1. **Bits:** 06c's gate 3 (qa0 and boundary, chunk limits 2,048 / 512 / 7, park/resume once) and
   the 04f taps, bitwise equal to R1. Plus `cpu_tp2` on qa0's prompt.
2. **Paged and checkpointed paths** with the new kernels: the 06b prefix restore across a page
   boundary and 06c's mid-group checkpoint restore, exact.
3. **Speed:** cold prefill 2,048 / 4,096 / 54,588 and short decode, against 06c (paired). Per-
   stage profile of one 2,048-row chunk.
4. **Capacity:** the preflight maxima unchanged (or report the change), and the default used
   when `--max-ctx` is absent.

### Rules
GPU: the MI50s are free (Antigravity is paused); leave them empty. Local commits only, no
attribution lines, every test under 5 minutes. Never modify the `gfx906-quartz-agy` worktree.

### Report back (append below)
The conflicts and how each was resolved, the order review, the gates with timings, the stage
profile before/after and the new prefill numbers.

## Report

_(Codex appends here.)_

### Result

**All four gates passed.** Cold prefill reached **1,934.58 / 1,817.50 /
1,574.90 tok/s** at 2,048 / 4,096 / 54,588 tokens, up 34.45% / 36.44% /
38.61% over the paired 06c binary. Short decode held at 79.43 tok/s.
Both default contexts fit without changing the preflight maxima.

### Integration

Local merge `7000e66` brought in the brief. Merge `1b5903c` took the
committed `mistral5-isa` tip `631ff5e`, including all six optimizations.
I used the branch ref only. The other worktree was untouched and the
uncommitted `finish_sum` change is absent. The exchange protocol is
unchanged.

Four files conflicted.

- **Engine and MXFP4.** Kept 06a's pointer-backed `moe_plan` in
  `m5_engine.h`. The new kernels in `m5_mxfp4.h` take the small descriptor
  by value and use the existing activation union. The fused Up epilogue
  needs to write Down inputs while the Up panel is still live. Using
  GDP scratch for both would overlap the arena's MoE plan. Both panels
  now live in `k.mx` above 256 rows. Smaller chunks reuse one panel.
- **DSA.** Kept 06b's paged stores, reference checks and decode selector.
  The tiled indexer maps both 64-row pages of a 128-key tile. Dense
  attention translates aligned eight-key groups, and sparse attention
  translates selected logical IDs before sharing K/V across heads.
  Buffer descriptors span the physical pool, since a short logical prefix
  can occupy high page numbers. Wide selection also handles score rows
  without 16-byte alignment.
- **GDP.** The pipelined scan writes the incoming FP32 state of the
  checkpoint's WY group to 06c's stage buffer, including partial groups.
  It preserves the separate live last-group input and final output.
  Convolution saves the checkpoint history as well as the live history.
  The existing pending rows and count complete the staged checkpoint.

### Arithmetic review

No order or precision changes. `m5_order.h`, R1 and both CPU tools are
unchanged from 06c.

- Router and index-weight tiles preserve stride-32 FP32 FMA chains and
  the 16, 8, 4, 1, 2 reduction. Q8 packing keeps the block maximum,
  127/maximum scaling, nearest-even rounding and half-scale storage.
  Fused LayerNorm keeps the serial double mean, the variance tree
  followed by double accumulation, and separate gain and bias operations.
- Q8 GEMM computes exact signed 32-element integer dots and a single
  ascending FP32 block FMA chain. Multi-projection launches combine
  independent outputs. The Down epilogue still adds the shared and
  latent partials before the fixed card 0 + card 1 reduction.
- All four MXFP4 buckets use exact Low2 dots, E8M0/2 times the widened
  activation scale and ascending FP32 block FMAs. Up preserves the
  positive tanh approximation and saturation before packing. The ten
  weighted experts accumulate in router order.
- Index scoring traverses dimensions in order, then applies the four
  weighted ReLUs without contraction. Radix selection preserves logical
  order above the cutoff and among the required ties. QK keeps XOR
  1, 16, 8, 4, 2. Eight keys still make two four-key online updates,
  each with (0+2)+(1+3) probability sums and ordered value FMAs.
- GDP preserves the convolution order, FP32 squares and double RMS sum,
  forward decay products, the two FP32 parity chains joined once,
  and increasing solve, innovation and state-update steps within WY8.

### Workspace and capacity

The preflight and the allocator use the same layout. At 2,048 rows per
card the panel takes 64,880,640 bytes. Offsets, slots, four counts and
5,632 job records take 163,840, 81,920, 16 and 67,584 bytes respectively.
The 64/48/32 buckets need at most one job per 49/33/17 slots and the
16 bucket needs at most one per expert. Their disjoint ranges fit the
existing job bound. MMQ live bytes reached 538,359,864, below GDP's
539,845,312. The expanded layout test passed all 24,576 cases.

The gfx906 code object reports the following maximum LDS use in bytes
per workgroup. LDS is on-chip and adds no VRAM allocation. The changed
kernels use zero private scratch.

| Kernels | LDS bytes |
|---|---:|
| Router / index weights / LayerNorm + pack | 16,384 / 5,120 / 13,832 |
| Q8 128×64, including multi-projection | 28,544 |
| MoE 64 / 48 / 32 / 16 / bucket scan | 28,800 / 26,496 / 24,192 / 12,160 / 160 |
| Index / wide select / dense attention / sparse attention | 16,896 / 25,692 / 16,896 / 16,960 |
| GDP conv / prepare / scan / finish | 11,840 / 21,792 / 26,912 / 4,416 |

**Gate 4 passed.** The workspace sizes and preflight maxima are unchanged.
Both cards had 34,321,989,632 bytes available at preflight. Figures below
are per card, with the 32 MiB dispatch reserve retained.

| MTP storage | Arena bytes | Default | Predicted free at default | Maximum | Free at maximum |
|---|---:|---:|---:|---:|---:|
| Off | 540,370,176 | 640,000 | 601,882,624 | 695,296 | 35,651,584 |
| On | 541,992,192 | 499,712 | 448,790,528 | 536,576 | 33,554,432 |

Both plans accepted 65,536 and the maximum, and refused maximum + 1.
Simulating less free memory on card 1 capped the defaults at 574,464
and 434,176 respectively. Both capped limits also rejected one more
position. The single real load used MTP off with no explicit limit,
allocated 10,000 pages and left exactly 601,882,624 bytes free on each
card. MTP on was a preflight check only.

The CLI used to supply 262,144 even with no flag. Shared commit
`0a29cfd` sends omission through `qz_create_default`. Other architectures
and older libraries retain the 262,144 default. Explicit limits still
use `qz_create`. Commit `823d4ae` applies the two Mistral5 preferences,
capped to the smaller fit. Five CLI routing and validation cases passed.
The TP2, TP4, TP4-TP and both KV-Q8 builds passed. All seven TP2 object
files for the other architectures matched their previous hashes.

### Bitwise checks and restore paths

**Gate 1 passed.** On qa0 and boundary, the fast prefill and 32 checked
decode steps matched the saved 05c checked run for every ID and logit.
Fresh R1 prefills matched the same prompt rows. All 716 files from the
04f R1 tap sets matched byte for byte. The independent `cpu_tp2` qa0
prompt run took 11.324 s and agreed on ID 34 and all 262,144 logits.

| Prompt | Fast / R1 prefill ms | Checked decode ms | Exact IDs / logits | Exact 04f taps / bytes |
|---|---:|---:|---:|---:|
| qa0 | 97.641 / 698.617 | 4,827.646 | 33 / 8,650,752 | 358 / 68,109,600 |
| boundary | 1,039.110 / 44,082.946 | 7,120.773 | 33 / 8,650,752 | 358 / 88,763,680 |

The 2,046-row boundary prompt took 1,039.110 / 1,381.058 / 16,012.278 ms
at limits 2,048 / 512 / 7 (1 / 4 / 293 chunks). All three matched ID 2352,
the full logit row and all 58 state files, including gathered K/V and
index keys. The exact repeat reused 2,045 rows and reproduced all 33
predictions and logits.

With 34 pages, sequence A used 33, then B forced A out to host in 73.9 ms.
Reload took 48.4 ms. Resume reused 2,053 rows and took 74.028 ms to the
next prediction. The first eight and remaining 25 predictions matched
the uninterrupted run, including every logit.

**Gate 2 passed.** For each hit below, the four IDs and 1,048,576 logits
matched a cold request. Both card tables matched the host map. Prefix
divergence occurred three rows before a page boundary and exactly on it.

| Case | Reused rows | Hit / cold prefill ms | WY carry | Exact staged bytes across both cards |
|---|---:|---:|---:|---:|
| Diverge at 1,661 | 1,533 | 443.038 / 1,054.082 | — | — |
| Diverge at 1,664 | 1,536 | 368.347 / 1,054.695 | — | — |
| Group start | 8 | 63.869 / 76.323 | 0 | 31,653,890 |
| qa0 → qa1 | 13 | 61.877 / 81.017 | 5 | 42,528,770 |
| Before group end | 15 | 61.438 / 80.753 | 7 | 46,878,722 |

Each staged payload matched a chunk ending at that position, including
all valid pending rows. Uncut qa0 took one chunk and 81.562 ms. An extra
2,097-row test remapped all 33 pages. The 2,048 dense and 49 sparse
queries matched R1 in all eight MQA blocks per card, including FP16
caches, scores, ordered IDs and heads. Fast 06c and 06d both matched
the checked final logits and ID 1327. The wide selector also matched the
256-thread selector on both cards for ties and unique scores at odd
stride 8,291.

### Paired performance

**Gate 3 passed.** The harness called the saved 06c binary and the merged
implementation in one process, using the same weights, 640,000-position reservation
and 2,048-row chunk limit. Every timed request started with an empty
cache. The 04f inputs use the lab's 32,768 IDs, repeated and truncated
for the long prompt. The short decode used the 29-token code prompt
and counted 39 decode steps after its prefill prediction. The paired
runs matched bitwise on all generated IDs and the final 262,144 logits.

Unprofiled wall times exclude loading. The table uses medians, reversing
the run order on successive pairs. The 54,588-token measurement is one
pair, 06c first.

| Work | Pairs | 06c / 06d ms | 06c tok/s | 06d tok/s | Change | Last ID |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 2,048 | 2 | 1,423.309 / 1,058.627 | 1,438.90 | **1,934.58** | +34.45% | 4091 |
| Prefill 4,096 | 2 | 3,074.841 / 2,253.645 | 1,332.10 | **1,817.50** | +36.44% | 1476 |
| Prefill 54,588 | 1 | 48,043.358 / 34,661.188 | 1,136.22 | **1,574.90** | +38.61% | 1110 |
| Short decode | 3 | 491.451 / 490.989 | 79.36 | **79.43** | +0.09% | 1041 |

The 06d prefill times ranged from 1,057.508 to 1,059.745 ms at 2,048
rows and from 2,250.354 to 2,256.935 ms at 4,096 rows. Short decode ranged
from 490.844 to 493.586 ms on 06c and 490.059 to 492.212 ms on 06d.
The small decode difference is within that spread.

**One profiled 2,048-row chunk**, in ms, with stage synchronization.
The exchange rows in parentheses are included in the exchange total.

| Stage | 06c | 06d | 06d minus 06c |
|---|---:|---:|---:|
| Dense | 505.012 | 379.516 | −125.496 |
| GDP | 208.903 | 105.930 | −102.973 |
| MQA and indexer | 123.210 | 63.468 | −59.742 |
| MoE | 369.548 | 284.118 | −85.430 |
| Exchange | 194.781 | 196.373 | +1.592 |
| (Push) | 97.213 | 96.476 | −0.737 |
| (Finish) | 97.568 | 99.897 | +2.329 |
| Other | 31.900 | 32.574 | +0.674 |
| **Total** | **1,433.354** | **1,061.980** | **−371.374** |

The one-process suite took **235.949 s** wall time under a 289 s timeout,
including a single 20.633 s load and the CPU check. Both MI50s stayed
capped at 110 W. Destruction emptied the allocation ledger. After exit,
both cards showed zero use, no KFD processes and their initial VRAM usage
of 10,911,744 and 10,891,264 bytes.
