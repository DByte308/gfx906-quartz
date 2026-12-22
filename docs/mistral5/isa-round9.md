# Mistral5 round 9: batched NextN prompt seeding

For Codex, in `gfx906-quartz-mistral5`, branch `mistral5`. First `git merge --ff-only main`
(`main` holds round 8, the shared top-k tie fix, the full profile and this brief). Never push.

## Where we are

Read [profile-r8.md](profile-r8.md). Prefill runs at 2,421 tok/s at 4K and 2,145 at 128K. Of a
131,072-token prompt (63.0 s under rocprofv3, kernels busy 96%), **4.00 s (6.4%)** is the NextN
prompt seed, and 3.76 s of that is one kernel:

| Kernel | 128K total | Calls | Each |
|---|---:|---:|---:|
| `ref_decode_q8` | 3.76 s | 256 | 14.7 ms |
| `ref_quantize`, `ref_decode_norm`, `ref_layer_norm`, `nextn_inputs`, `dsa_store`, … | 0.24 s | — | — |

At 16K the seed is 7.3% of the busy time. It is the same share at every length because it is
per-token work.

`seed_nextn` (`quartz/arch/mistral5/m5_nextn.h`, called from `m5_prefill.h:902` once per prefill
chunk per card) builds the NextN block's attention cache for every prompt row: embedding + the
target's previous `xn`, two decode norms, quantize, **eh** (2D → D), attn norm, quantize, then
**k**, **v** and **index_k**, the index-key layer norm and `dsa_store`. The four projections use
`ref_decode_q8<<<dim3(w.rows, n), WAVE>>>`, the scalar decode oracle: one wave per output element
per row, so each weight row is read from HBM once per prompt token, with byte-by-byte integer
products. That is why it costs about as much as a full transformer block.

## The job

Replace the four `ref_decode_q8` launches (and, where it pays, the small kernels around them)
with a batched kernel that **produces exactly the same bits** and reads each weight tile once per
group of rows.

The bits are fixed by `order::mtp_eh` / `order::mtp_dense` = `kind::lane64` (`m5_order.h`): for
each output, lane `b % 64` adds K-blocks `b` in increasing order (the int32 dot of the 32-byte
block, times the weight scale, then times the activation scale, two separate FP32 roundings),
then the XOR tree 32, 16, 8, 4, 2, 1. The prompt keys must stay identical to what the one-token
NextN step (`m5_advance_nextn`, decode) writes, because "all keys, including those before a
checkpoint, use decode order": prefix resume must equal recompute, and MTP on must equal off.

Suggested shape, measure before settling:
1. A tile of rows × outputs per workgroup: stage the activation Q8 rows for 16–64 tokens in LDS,
   stream each weight row once with `global_load_dwordx4`, keep one lane64 accumulator chain per
   (row, output), and use `v_dot4_i32_i8` / `v_dot2` only where the integer sum of a 32-byte
   block is unchanged (integer dots are exact, so the int32 block dot can be computed any way).
   The FP32 part (scale multiplies, lane order, XOR tree) must match lane64 exactly.
2. Fuse k, v and index_k (same input) into one launch over their concatenated rows.
3. Then, if worth it, fold the norms / quantize / `dsa_store` around them so the chain is a few
   launches instead of 14.

Target: the seed from 4.0 s to ≤ 0.4 s at 128K (projections at a few hundred GB/s, which is
compute-light at 2,048 rows a chunk), so prefill gains about 6% at every length. Keep the
one-token path (`m5_advance_nextn`) untouched unless you find a bug.

## Proving the bits

- A standalone test (`tests/mistral5/`) that runs the old and new seed on the same chunk and
  compares the NextN K, V and index-key caches byte for byte, at chunk sizes 1, 7, 512 and 2,048,
  at start positions 0 and a nonzero, unaligned one, and for the `stage` / `mid` variants
  `m5_prefill.h` passes.
- Decode hashes and **tok/round** unchanged with MTP on (the drafts see the seeded keys, so any
  key difference shows up as an acceptance change before it shows up anywhere else), greedy and
  sampled, at 2,040 / 16,384 / 54,000.
- Prefix resume = recompute with MTP on (`dec6.py` repeats hit the prefix cache).

## Contract (unchanged)

- Bit-exact: MTP on = off, host = P2P, run to run, keyed sampling, prefix resume = recompute.
  No order may depend on T, the grid size, the chunk size or arrival order.
- This round is meant to change **no** arithmetic order. If you find you must, stop and report
  instead; R1 would have to adopt it and the quality gate would apply.

## Checks for every commit

Tools in `/home/iacopo/projects/gfx906-quartz/build/m5-check/` (read-only; copy what you need):
`dec6.py`, `run7.sh`, `r3_gate.cpp` + `gate/build/isa/r2/` (prefill tap gate, references in the
round 7 GDP layout), `drive.py`. The full profile scripts are in
`/tmp/claude-1000/s/356975643340/scratchpad/prof8r/` (`run.sh`, `anc.py` prefill groups,
`an2.py`, `an4.py` verify stages for round 8's barrier layout).

Per commit: `make lib tp4` clean; `tests/mistral5/spill_check.py` passes (list new kernels with
VGPR, scratch, spills; update the baseline only for kernels you changed or added); the new
seed test; the tap gate P2P and host; the invariance suite at 29 / 2,040 / 4,080 / 16,384 /
54,000, greedy and sampled, MTP off and on; strict `QZ_M5_MSCHK=1` at 2,040 / 4,088 / 16,384
with MTP on, and 54,000 with MTP on.

## Rules

- Every GPU run under `flock /tmp/quartz-gpu.lock`, only when both MI50s are idle
  (`rocm-smi --showpids`). Keep the 178 W cap. Leave both cards empty.
- Every test under 5 minutes.
- One local commit per step, with its checks and before/after times in the message.
  No push, no attribution lines.
- Fix any bug you find before moving on.

## Report

Append to this file: what the ISA of the old and new seed shows, the kernel design, the seed time
and prefill tok/s before and after at 4,096 / 16,384 / 65,536 / 131,072 (`drive.py`, as in
profile-r8.md: 2,421 / 2,363 / 2,272 / 2,145), decode tok/s and tok/round unchanged, and every
check with its result.

### Round 9 results

TP2, two MI50s at 178 W, starting from `adc7368`. **0.246 s for 131,072
tokens** in the five seed kernels on rank 0, down from 3.911 s in the
original chain. 2,289 tok/s cold prefill. No arithmetic order, precision,
weight layout, R1, CPU replay or single-token decode changes.

#### Design and generated gfx906 ISA

- The old wave computed just one scalar. Clang already formed eight
  `v_dot4_i32_i8` per block of 32, but also emitted 32 `v_perm_b32`, four
  `global_load_dwordx4` and a final six `ds_bpermute_b32` shuffles. Each token
  reread the weights. In projection trials a 16×16 tile with eight lanes per
  4×2 microtile beat larger tiles and the 16-lane version. Full unrolling
  was slower. The isolated trials compared all 2,048 × 3,072 FP32 EH outputs
  to `ref_decode_q8`.
- `nextn_project` stages each input and weight block once per tile, using
  two `buffer_load_dwordx4` and one `buffer_load_ushort` per loader lane.
  Two waves load inputs, two load weights. Double-buffered LDS feeds
  `ds_read_b128` and 64 DOT4s per inner step (128 in the two-way unrolled
  ISA), with no byte permutations. Both `v_fma_mix_f32` scale multiplies
  have a zero addend. The accumulator gets a separate FP32 add.
- Each physical lane covers eight logical lanes, taking increasing steps of
  64 blocks within each. Group bases 0, 32, 16, 48, 8, 40, 24, 56 give the
  XOR 32, 16, 8 tree by pairwise addition. A swizzle and two DPP steps
  finish XOR 4, 2, 1. The second projection covers concatenated K, V and
  index K. The two packs run the four stride-256 FP64 norm partials and
  Q8 conversion together. The store fuses index LayerNorm with paged FP16
  writes. Prompt IDs sit after the compact Q8 panel, avoiding possible
  aliasing with the assignment plan at custom chunk capacities.
- On P2P TP2, chunks of at least 32 rows split on a 16-row boundary.
  Each rank has the full target output. The second slice reads the
  preceding target hidden row locally at the split. It writes the finished rows locally
  and to its peer using only its local page map. An availability barrier
  precedes the writes. System fences and a delivery barrier precede reuse.
  Both ranks still snapshot the full chunk. Host links, TP4 and shorter
  chunks compute all rows locally.

#### Measurements

The profile uses `drive.py` with a 140,000-token context and 192 generated
tokens per request, greedy then keyed
sampling (T=1, k=64, p=0.95, seed 42). Before values come from the round 8
logs and raw traces. I pinned the docs input to `692c13f` for the comparison.
An initial 128K run on the current docs had different hashes. Tokenizing
both corpora found the first changed input at zero-based offset 129,565,
where the new brief enters the prompt. The other three prompts matched
in full. With the pinned corpus, all four lengths reproduced the round 8
hashes and exact cycle counts in both plain and traced runs. Prefill rates use the unprofiled cold request. Times
are rank 0 kernel sums in seconds from separate rocprofv3 runs. The
round 8 `anc.py` group includes all prefill `ref_*` and `dsa_store` calls,
including trunk work. The group column retains that definition and includes
the new seed kernels. The seed-only column counts just the 13 original or
five replacement launches per chunk in dispatch order.

| Tokens | Profile group before → after | Seed only before → after | Prefill tok/s before → after | Gain |
|---:|---:|---:|---:|---:|
| 4,096 | 0.1259 → 0.0125 | 0.1211 → 0.0078 | 2,421 → 2,578 | +6.5% |
| 16,384 | 0.4991 → 0.0430 | 0.4864 → 0.0304 | 2,363 → 2,517 | +6.5% |
| 65,536 | 1.9965 → 0.1689 | 1.9528 → 0.1233 | 2,272 → 2,422 | +6.6% |
| 131,072 | 4.0039 → 0.3349 | 3.9112 → 0.2462 | 2,145 → 2,289 | +6.7% |

At 128K the profile group ran 12.0× faster and the seed alone ran 15.9× faster.
Rank 0 spent 200.79 ms in EH, 26.90 ms in the three-way projection,
11.31 and 5.13 ms in the packs, and 2.09 ms in the final store, including
peer writes. Rank 1 spent 242.52 ms total. Each rank issued 320 seed
launches instead of 832. The rank 0 sum of first-to-last seed kernel spans
was 247.05 ms. The end-to-end cold prefill rates include synchronization
and host work.

| Tokens | Greedy tok/s before → after | Sampled tok/s before → after | Unchanged tok/round G / S | Unchanged ID hashes G / S |
|---:|---:|---:|---:|:---|
| 4,096 | 173.30 → 173.17 | 163.66 → 164.30 | 1.68 / 1.61 | `2c48d049` / `b071d990` |
| 16,384 | 186.98 → 187.52 | 164.86 → 166.03 | 1.85 / 1.64 | `30088eda` / `af4f0f2d` |
| 65,536 | 162.01 → 162.87 | 150.37 → 151.17 | 1.64 / 1.54 | `5b578aa0` / `52c2a0df` |
| 131,072 | 155.14 → 156.08 | 145.19 → 146.62 | 1.63 / 1.54 | `514dcbc0` / `c03ba090` |

#### Checks

- `make -j20 lib tp4` built cleanly. `spill_check.py` passed all 136 tracked
  kernels. Only the retired `nextn_inputs` and its five replacements changed
  in the baseline. All five have **0 scratch bytes, 0 spills and 0 reloads**.

| Kernel | VGPR | SGPR | LDS bytes |
|:---|---:|---:|---:|
| `nextn_pack<true>` | 36 | 25 | 32 |
| `nextn_project<6144>` | 113 | 98 | 18,432 |
| `nextn_pack<false>` | 24 | 14 | 32 |
| `nextn_project<3072>` | 113 | 98 | 18,432 |
| `nextn_store` | 20 | 26 | 32 |

- `tests/mistral5/nextn_seed.cpp` passed 72 cases per link, both cards,
  with the real MTP weights and reversed physical page order. Compared
  every byte of K, V, index K (including untouched pages) and all four
  hidden slots to the old seed. Sizes 1, 7, 33 (uneven split), 512 and
  2,048, starts 0 and 37, both `stage` values and distinct `mid` values
  among −1, 0, half and last.
- The tap gate passed on P2P and host. All 358 qa0 and 358 boundary taps
  per link matched R1 byte for byte. P2P also passed checkqa0 and
  checkboundary (444 panels per card each) and the 2,048, 4,096 and
  54,588-token ID checks.
- The greedy and keyed sampled suite passed at 29, 2,040 (twice), 4,080,
  16,384 and 54,000. All 576 IDs per run matched across P2P MTP off, P2P
  MTP on and host MTP on. Both MTP links matched the old cycle counts.
  Repeating with 2,039 cached tokens gave the cold IDs and rounds, including
  a separate sampled-first run at `QZ_M5_TEST_CHUNK=320`.
- Strict `QZ_M5_MSCHK=1` passed with MTP on for greedy and sampled decode
  at 2,040, 4,088 and 16,384 (8 IDs each) and 54,000 (4 each). The fresh
  MTP-on run before the change and the final run matched all 632 IDs,
  cache-hit lengths and cycle counts including strict checks. No order
  change or quality gate was needed.
- GPU tests ran individually under `flock /tmp/quartz-gpu.lock` after
  checking for no KFD processes, idle cards and 178 W caps. The longest
  final run took 83.8 s including load. Both MI50s were empty at exit.

The 48-token invariance runs used the current `dec6.py` corpus offsets.
These are the first eight hex digits of the ID-list MD5 and the acceptance
results before and after.

| Prompt | Greedy hash | Sampled hash | Greedy / sampled rounds for 48 IDs | Greedy / sampled tok/round |
|---:|:---|:---|---:|---:|
| 2,040 | `3f005a4d` | `8b65fff9` | 26 / 31 | 1.85 / 1.55 |
| 16,384 | `88d52c10` | `88d52c10` | 25 / 26 | 1.92 / 1.85 |
| 54,000 | `dab13a60` | `de34bd24` | 28 / 29 | 1.71 / 1.66 |

## Independent check before merge (2026-12-22)

Rebuilt at `4108206` in a separate worktree. `make lib tp4` gave 0 warnings
and the spill check passed for 136 kernels. GPU runs used the lock and idle
checks. The first steps ran at 178 W. The user lowered both caps to 110 W
partway through, from `mschk_54k` on, so every prefill figure below is at
110 W.

- **Seed byte test:** 72 cases on both cards, P2P and host.
- **Tap gate:** passed on P2P and host.
- **Decode invariance (`dec6.py`, 48 tokens, greedy and keyed sampling, at
  29/2,040/4,080/16,384/54,000):** MTP on = MTP off = host. Cached repeats
  match fresh runs. All 12 hashes and tok/round match the round 8 library on
  the same prompts.
- **Prefix extension (fixed offset):** extending a cached 4,092-token prefix
  to 9,001 tokens matches a fresh 9,001-token prefill and the round 8 library,
  on P2P and host. The resume starts at an unaligned position.
- **Strict MSCHK with MTP on:** rc 0 at 2,040/4,088/16,384/54,000.
- **Kernel review:** the bit-reversed group order reproduces the lane64 tree
  (XOR 32, 16, 8 across groups, then 4/2/1 by swizzle and DPP). The old path
  also wrote `rows[].read` and the normalized `routed` values. Nothing reads
  them after the seed step, which now runs last in the chunk.

Cold prefill, alternating libraries, 110 W:

| Prompt | Round 8 | Round 9 | Gain |
|---:|---:|---:|---:|
| 4,096 | 1,945 | 2,124 | +9.2% |
| 16,384 | 1,889 | 2,050 | +8.5% |
| 131,072 | 1,717 | 1,847 | +7.6% |

Decode tokens and tok/round are identical in these runs. Merged into main
as a fast-forward.
