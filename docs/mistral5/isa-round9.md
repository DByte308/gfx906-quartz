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
