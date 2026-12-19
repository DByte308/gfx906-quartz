# Step 09c: MTP on by default

Phase D, follow-up. Plan: [mistral5-plan.md](../mistral5-plan.md). Depends on step 09b.

## Brief

### Goal
The maintainer decided: **MTP on by default** for Mistral5. `QZ_M5_MTP=0` turns it off. With
it on the default context is 499,712 (06d rule, capped to the preflight maximum); off, 640,000.
If the GGUF has no `blk.40`, run without MTP and say so once at load.

### Work
- The default in `m5_model.cpp` / preflight; the server reports MTP on/off and the context at
  start, as it does for the other models.
- Any place that assumed MTP off by default (tests, `tests/mistral5/README.md`, the env table).

### Gates (≤ 5 min each; one process where possible)
1. No variable set: MTP on, context 499,712; `QZ_M5_MTP=0`: MTP off, 640,000.
2. qa0 + boundary: IDs equal between the two, decode = R1 (`QZ_M5_MSCHK=1`), = 07c outputs.
3. Server default start: reports MTP on and 499,712; one chat request and one tool round trip.
4. A GGUF view without `blk.40` (the existing optional-MTP preflight path): loads with MTP off
   and a one-line notice.

### Rules
The MI50s are free; leave them empty. Server on 127.0.0.1 only. Local commits only, no
attribution lines, every test under 5 minutes.

### Report back (append below)
The change, the gates with timings, and the updated env table row.

## Report

_(Codex appends here.)_
