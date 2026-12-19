# Step 07c: merge prefill round 2; phase C check

Phase C, end. Plan: [mistral5-plan.md](../mistral5-plan.md). Depends on step 07b.

## Brief

### 1. Merge `mistral5-isa2`
Local branch `mistral5-isa2` (worktree `/home/iacopo/projects/gfx906-quartz-agy`, read only for
you) has four prefill commits on top of `c031566`, each checked against the 716 R1 taps:
`a972532` vectorized TP2 finish, `389cdaa` routed latent sum, `132b03d` fused shortcut HC read +
norm, `56ec1e7` DPP router reduction (report in its `docs/mistral5/isa-prefill.md`).
- `git merge --no-edit mistral5-isa2`, resolve conflicts with 07a/07b (MTP prompt seeding of
  the ninth cache runs in prefill), keep both behaviours.
- Order review as in 06d: `m5_order.h`, R1 and the CPU tools unchanged, or report.

### 2. Phase C check (one process, one load where possible, ≤ 5 min per test)
The general check at the end of phase C, short, on the fixed prompt set:
1. **Bits:** qa0, qa1, code, boundary through the C API, MTP off and MTP on: identical IDs
   between the two, decode blocks = R1 (`QZ_M5_MSCHK=1`), chunk limits 2,048 / 512 / 7 identical.
   `cpu_tp2` on qa0 (prompt + 8 steps, MTP on).
2. **Sessions with MTP on:** prefix restore (page boundary and in-chunk checkpoint), park and
   resume from VRAM and from host: exact.
3. **Capacity:** the default context and the maxima, MTP off and on; create at the MTP-on
   maximum and run the last-slot check with MTP on (06a did it MTP off).
4. **Speed table** (unprofiled, paired where possible): cold prefill 2,048 / 4,096 / 54,588;
   decode short code and after 54,588, MTP off and on.
5. **R0 report:** median and worst logit cosine vs llama.cpp on the P0 set.

### Rules
The MI50s are free (no other session running); leave them empty. Exchange rule, writes only.
Local commits only, no attribution lines, every test under 5 minutes. Never modify the
`gfx906-quartz-agy` worktree.

### Report back (append below)
The merge and its conflicts, the order review, each check with timings, the final phase C table
(prefill, decode MTP off/on, capacity) next to the lab's targets.

## Report

_(Codex appends here.)_

### Merge and arithmetic review

Merged local `main` in `3f2a1dc`, then local `mistral5-isa2` through
`c9721fd` in `a8b909e`. Both merges were clean. Git combined the
prefill changes with 07a/07b in `m5_prefill.h`. After the head,
`seed_nextn` still uses the normalized trunk rows to seed the ninth
cache, including the preceding hidden row and the in-chunk checkpoint.

- `a972532` and `389cdaa` vectorize the 3,072-wide finish and 768-wide
  routed latent sum. Both keep FP32 card 0 + card 1. Each rank reads
  its own partial and the delivered copy in local memory. Cross-card
  traffic remains writes only, with the same publication and reuse
  fences.
- `132b03d` reuses the finish kernel for the shortcut read and norm
  before the mixer changes the streams. HC keeps the three ordered
  FMAs and the separate write product and addition. RMS still sums
  FP32 squares serially in FP64, in element order across all six
  512-element groups or the one 768-element group.
- `56ec1e7` uses a swizzle and DPP for the router. The stored lane
  still combines partners in XOR order 16, 8, 4, 1, 2. Grouping four
  outputs per store does not change any dot product.

No order or precision changes. `m5_order.h`, R1, both CPU tools and
the decode and MTP kernels are unchanged from `3f2a1dc`.

### Capacity and final position — PASS

Preflight took 0.343 s. Both ranks accepted each default and maximum
and refused maximum + 1. Free space per card at the default was 574 MiB
off and 428 MiB on, and at the maximum 34 MiB off and 32 MiB on.
The one real `qz_create` at **536,576** with MTP on took 21.335 s.
Both cards had exactly the predicted 33,554,432 bytes free.

With reset state and zero earlier cache, the last-slot test took
15.439 s. Distinct tags for all 27 K/V/index planes per rank at
position 536,575 left rows 0 and 536,574 intact. The short control
at 2,079 preserves lane alignment and the top-2,048 zero-score ties.
Input 100 selected the final row on both ranks, with R1 index score
0.52712095. R1 (4.849 s) and persistent decode (0.125 s) predicted
1104 and matched the control in all 35,699,904 bytes, including the
40 block outputs, recurrent state, hidden row, all nine cache rows,
attention weights and logits.

A second test forced acceptance from the penultimate position. R1
checked the real draft (2246) and both target rows (1104, 1035).
Promotion into the last slot matched the candidate state and the
independently computed final predictor cache. The long and short
runs (9.915 s and 0.422 s) matched in all 73,520,768 bytes, including
both traces, both positions of all nine caches and the final NextN
logits (winner 16906).

### C API and CPU checks — PASS

Each fixed-prompt `qz_generate` request emitted the prefill prediction
and 32 more IDs. With `QZ_M5_MSCHK=1` at limit 2,048, all 40 target
blocks matched R1 on both ranks, including both rows of each pair and
the discarded candidates. The draft, hidden vectors, logits, recurrent state,
history, ties and cache writes passed the reference checks. Off and
on agreed on **132/132 IDs and 34,603,008/34,603,008 logits**, with
identical trunk snapshots after prefill and at the end (41.430 s).

Request seconds below are off / on. The last two columns repeat the
full generations without MSCHK, comparing directly with the checked
output in the same mode. The acceptance counts are for MTP on.

| Prompt | Accepted / proposed | 2,048 checked | 512 | 7 |
|---|---:|---:|---:|---:|
| qa0 | 11 / 20 | 4.242 / 4.696 | 0.552 / 0.484 | 0.648 / 0.597 |
| qa1 | 13 / 18 | 4.167 / 4.198 | 0.540 / 0.451 | 0.625 / 0.538 |
| code | 13 / 18 | 4.158 / 4.200 | 0.542 / 0.454 | 0.649 / 0.563 |
| boundary | 11 / 20 | 7.811 / 6.599 | 2.009 / 2.074 | 11.845 / 11.947 |

All 16 comparisons were byte-exact for IDs, full logits and both
snapshots, including the predictor hidden row and ninth cache with
MTP on. Boundary used 1, 4 and 293 chunks respectively. Chunk checks
took 37.901 s.

In parallel with the chunk checks, the in-process `cpu_tp2` oracle
started from qa0 IDs with MTP on. The prompt plus eight steps matched
9/9 argmax IDs and all 2,359,296 target logits (14.271 s). Its
`--mtp` path independently reconstructed the predictor history and
matched all eight tapped NextN hidden and logit rows (18.853 s).

### MTP sessions — PASS in 9.720 s

The table gives request wall times including test readbacks. Restores
matched the cold or uninterrupted control byte for byte on every ID
and logit, final GDP state, history, predictor hidden row and all nine
layers of logical K/V/index data. Page references, free counts and both
device maps agreed with the host after each request.

| Restore | Cached rows | IDs compared after restore | Request s | Control |
|---|---:|---:|---:|---|
| In-chunk message start, qa0 → qa1 | 13 | 33 | 0.420 | Cold qa1 |
| Page checkpoint, fork at 1,664 | 1,536 | 5 | 0.551 | Cold fork, 1.227 s |
| VRAM | 2,053 | 25 | 0.465 | Uninterrupted boundary |
| Host | 2,053 | 25 | 0.487 | Uninterrupted boundary |

The page case used 512-row chunks before restore and a 2,048-row
cold control. For parking, boundary generated eight IDs, an unrelated
800-token request displaced it, then it resumed for 25 IDs. With
112 logical pages all 33 parked pages remained resident. Limiting
the same pool to 34 pages forced all 33 out to host. The resident
bind took 4.3 ms and the host reload 59.2 ms.

### P0 comparison with llama.cpp — PASS

Verified all 3,616 R0 files and matched the forced input prefixes.
The TP2 gate in `r0_compare.py` took 0.652 s including verification.
Across 62 decisions the median logit cosine was **0.9998351535**
(floor 0.9998) and the worst **0.9007224844** at boundary length
2,046. Argmax agreed on 59/62. The same three boundary differences
as in 05c occurred at lengths 2,046, 2,047 and 2,054.

### Phase C results at TP2, 110 W per MI50

Unprofiled C API timings used the same loaded model. Each pair
started with zero cached rows and fresh state. The off control
disabled MTP execution while keeping its allocations. The lab gives
one cold prefill baseline for each length. Capacity is in positions.

| Measure | Lab off / on | 07c off | 07c on |
|---|---:|---:|---:|
| Cold prefill at 2,048 (tok/s) | 1,289 | 2,111.6 | 1,925.2 |
| Cold prefill at 4,096 (tok/s) | 1,199 | 1,967.7 | 1,808.9 |
| Cold prefill at 54,588 (tok/s) | 723 | 1,688.7 | 1,567.0 |
| Code decode, steps/s | 65.7 / 77.1 | 81.05 | 103.41 |
| Decode after 54,588, steps/s | 37.0 / 48.5 | 44.93 | 59.96 |
| Default context | — / 499,712 recommended | 640,000 | 499,712 |
| Maximum context | 622,592 / 536,576 | 695,296 | 536,576 |

The speed check took 80.465 s. Cold prefill times in ms, off / on,
were 969.876 / 1,063.761 at 2,048, 2,081.646 / 2,264.415 at 4,096
and 32,326.197 / 34,835.014 at 54,588. The long prompt repeats and
truncates `data/nemo/route/32768/tokens.i32` as in 07b. All paired
IDs matched, including all 40 short and 65 long predictions.

- Code used 29 prompt tokens and 39 decode steps. Median decode time
  over three alternating pairs was 481.213 / 377.137 ms. MTP accepted
  16/22 and raised throughput by **27.6%**.
- After 54,588 tokens, 64 decode steps took 1,424.403 / 1,067.463 ms.
  MTP accepted 24/39 and raised decode throughput by **33.4%**.
  Seeding the predictor cost more than those 64 steps saved. Combined
  prefill and decode took 33.751 s off and 35.902 s on.

### Run record

The merged library built successfully. One process ran all checks
including 47 C API requests, the CPU comparisons and one GPU model
load in **208.163 s wall** under a 287 s timeout. All gates passed
on the first run. No corrective code change was needed. Destruction
took 0.165 s and left the allocation ledger empty. Both MI50s returned
to their initial VRAM use (10,911,744 and 10,891,264 bytes) at 110 W
with no KFD processes.
