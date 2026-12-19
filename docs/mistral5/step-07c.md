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
