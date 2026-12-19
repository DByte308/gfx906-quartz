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
