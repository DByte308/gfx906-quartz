# Step 06c: checkpoints without cutting chunks

Phase C, stage 6. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 6. Depends on step 06b.

## Brief

### Goal
Fix the side effect of 06b: a checkpoint at a message start cuts the prefill chunk, so a
29-token prompt went from 82 to 128 ms (a second chunk at row 13). Every prompt with a system
message pays it. Take the checkpoint **inside** the chunk instead, the way the other models do,
and remove the cut.

### Reuse
- `quartz/core/prefix_cache.h`: each blob has a per-card `stage` buffer, "the prefill's
  mid-chunk copy". The snapshot copies from `stage` when the checkpoint lies inside a chunk.
- How the others fill it: `quartz/arch/qwen4/qwen4_engine.h` and qwen4's GDN prefill (the scan
  writes a copy of the state at the checkpoint row while it runs), `qwen35_model.cpp`,
  `ink2_model.cpp`.

### Mistral5 specifics
- The GDP scan runs in 8-token WY groups, and 06b found that restoring mid-group needs the
  incoming WY state plus the prepared rows (`wy_pending`, `wy_count`). So the in-chunk copy is
  the state at the start of the checkpoint's group, plus that group's prepared rows up to the
  checkpoint, plus the conv history at the checkpoint row. Exactly what 06b's blobs hold.
- The scan's arithmetic and group boundaries stay as they are: the copy is a side write, the
  result of the chunk doesn't change (bitwise, chunk invariance holds).
- K/V pages need nothing: they are positional.

### Gates (each ≤ 5 min; one process)
1. **No cut:** the 29-token qa0 prompt prefills in one chunk again; its prefill time back to
   ~82 ms (paired against the 06b binary).
2. **Restore from an in-chunk checkpoint:** a prompt whose system-message checkpoint lies inside
   a chunk, then a second prompt sharing exactly that system message: restores from the
   checkpoint, same logits and IDs as cold. Cases: checkpoint at a group start, mid-group, and
   one row before a group end.
3. **Bits unchanged:** 06b gates 1–3, short form (qa0 and boundary, chunk limits, park/resume
   once), bitwise as before.

### Rules
GPU sharing: check both MI50s are idle first; Antigravity may run single-card benchmarks.
Wait, never kill. Leave the cards empty. Local commits only, no attribution lines, every test
under 5 minutes.

### Report back (append below)
How the stage copy is written in the scan, the restore cases, the timings and the gate outputs.

## Report

_(Codex appends here.)_

### Result

**All three gates passed.** The 29-token qa0 prefill returned to **one
chunk**. Its paired median fell from **127.365 to 84.365 ms** (33.76%
less time), including the message checkpoint. Local merge `984f91a`
brought in the brief. Implementation and workspace regression are in
`beee8d6`. No shared code or context defaults changed.

### In-chunk copy

The prefix cache now gets four device `stage` pointers per card alongside
the live GDP state, convolution history, pending WY rows and count.
`h.shrink` keeps only the absolute chunk grid. Passing `[INST]` as core's
boundary would still force a split at the first message, so the arch uses
the `tail` argument to request the checkpoint. Core supplies the chunk-local
`mid` offset and queues `take_staged` before copying the live chunk end.
A marker on a chunk end already gets the live copy.

Core selects one interior position per prefill. The first nontrivial
`[INST]` (after the system prompt) takes priority. Once that prefix is
cached, the newest subsequent turn is eligible. The initial BOS–`[INST]`
pair needs no checkpoint. A replayed decode claim consumes one row before
the chunk and shifts the offset back by one.

For a checkpoint after `mid` new rows and `skip` carried rows, let
`p = skip + mid`. Each GDP layer saves the following on its own card.

- At entry to group `p / 8`, the scan writes its incoming FP32 registers
  to the stage plane. All eight-row boundaries and scan operations stay
  unchanged.
- The prepared prefix of that group is copied from row `p - p % 8`
  before the layer scratch is reused. The count is `p % 8`.
- The history kernel writes the three taps preceding the checkpoint
  before advancing live history. For a checkpoint near the chunk start,
  those taps can include incoming history.

The positional K/V and index pages, the write-only TP exchange and its
barriers are unchanged. The stage planes occupy 23,439,361 bytes per card
in the loader pool. The fused prediction's separate final-state plane now
uses workspace beyond the live prefill panels, overlapping the MoE
comparison scratch. That diagnostic runs the prediction separately.
The 2,048-row workspace costs 2 MiB more per card after allocation rounding.
The host allocation plan still fits 695,296 positions with MTP off and
536,576 with it on. At 65,536 with MTP off, both cards reported exactly
the predicted 6,484,393,984 bytes free. The host regression passed all
24,576 layouts, including the new checks for final-state overlap.

### 1. No cut — PASS

The saved 06b binary (`build/step06b/probe.so`, its `context::generate`
entry point) ran alongside 06c in the same process with separate engine
buffers and the same loaded weights. Both used a 65,536-position context,
a 2,048-row limit, prefix caching on, zero cached rows, one prediction
and no MSCHK. After one warm-up pair, seven cold pairs alternated order.

| Version | Chunks on every run | Median ms | Range ms | ID |
|---|---:|---:|---:|---:|
| 06b | 2 | 127.365 | 125.816–129.341 | 34 |
| 06c | 1 | 84.365 | 83.814–85.759 | 34 |

### 2. Restore — PASS

The row-13 pair used qa0 then qa1. Shortening or extending only the
system content placed the same marker at rows 8 and 15. Each pair shared
the system message and the `[INST]` anchor, then diverged immediately.
All three original prompts ran as one cold chunk at the 2,048 limit.
For each checkpoint we also forced a natural chunk end at the same
position and compared both cards' state, history, counts and all valid
pending rows byte for byte.

| Position | Cached rows | WY count | Exact checkpoint bytes, both cards | Hit / cold prefill ms | Exact IDs / logits vs cold |
|---|---:|---:|---:|---:|---:|
| Group start | 8 | 0 | 31,653,890 | 63.580 / 79.510 | 4 / 1,048,576 |
| Mid-group | 13 | 5 | 42,528,770 | 66.168 / 84.423 | 4 / 1,048,576 |
| One before end | 15 | 7 | 46,878,722 | 66.455 / 84.533 | 4 / 1,048,576 |

The original predictions and 262,144 logits also matched the explicit
chunk-end runs in every case. With a seven-row limit, row 15 used six
carried rows, one new row and two incoming history taps. Its checkpoint
and restored predictions matched again. Both R1 and differential prefill
produced the same row-13 checkpoint and exact four-prediction restores.

### 3. Short 06b regression — PASS

Fast qa0 and boundary each ran a cold prefill and 32 checked decode
steps. MSCHK matched R1 on all 2,560 blocks. The two runs matched the
saved 05c results on all 66 IDs and 17,301,504 FP32 logits, including
the switch to sparse attention. The separate R1 prefills on remapped
pages matched the first ID and all 262,144 logits of each prompt.

| Prompt | Fast prefill ms | Checked decode ms | R1 prefill ms | First / last ID |
|---|---:|---:|---:|---:|
| qa0 | 83.781 | 4,098.312 | 701.998 | 34 / 36096 |
| boundary | 1,408.067 | 6,805.034 | 44,327.159 | 2352 / 1056 |

- The 2,046-row boundary prompt ran in 1, 4 and 293 chunks at limits
  2,048, 512 and 7. Prefill took 1,408.067, 1,747.975 and 17,050.225 ms.
  The first logits and 58 state files matched at every limit (74,703,488
  bytes, including both cards' GDP, history, K/V and index keys).
- An exact repeat reused 2,045 rows and took 58.469 ms to prefill.
  All 33 IDs and 8,650,752 logits matched. Forks at 1,661 and 1,664
  reused 1,533 and 1,536 rows. Each matched four cold IDs and 1,048,576
  logits. Hit / cold prefill times were 543.212 / 1,423.428 ms and
  467.974 / 1,416.560 ms.
- For the single park/resume test, a 34-page pool forced A to host
  after eight predictions while B ran 800 input rows. A parked in
  7.3 ms, paged out in 76.4 ms and loaded in 52.8 ms. Resume reused
  2,053 rows and took 77.120 ms through the next prediction. All 25
  continuation IDs and 6,553,600 logits matched uninterrupted A.

### Run and cleanup

`make -j6 lib` passed. The GPU suite took 121.666 s under a 289 s
timeout with 3 s grace, including one model load (20.773 s for create)
and teardown (0.153 s). The startup check and 56 in-process
`rocm-smi --showuse --showpids` checks found no competing process.
The device and pinned-host ledgers cleared on destroy. Both MI50s
returned to 0% use with no KFD PIDs, 110 W caps and their initial
10,911,744 / 10,891,264 bytes of idle VRAM.
