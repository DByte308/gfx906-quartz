# Step 09b: phase D check

Phase D, end. Plan: [mistral5-plan.md](../mistral5-plan.md). Depends on step 09a.

## Brief

### Goal
The last general check, short: the whole Mistral5 path as a user runs it, TP2 on the two MI50s,
through the server. Nothing new is built; if a check fails, fix the cause here.

### Checks (one server start or one process each; ≤ 5 min per check)
1. **Build from clean:** `make clean && make` and `make tp4` succeed with no new warnings in
   Mistral5 files.
2. **Server, TP2, default settings** (no `--max-ctx`, MTP as the server's default for this
   model; state which): start, report the context it chose, then:
   - a chat request (sampled, default temperature) and the same with `temperature: 0`, streamed;
   - a reasoning request (effort high) and a tool-call round trip;
   - a second request sharing the first's system prompt: prefix cache hit (cached rows reported);
   - two conversations alternating (A, B, A): A resumes from the sequence store.
   Report time to first token and tokens/s for each.
3. **Bits, one last time:** qa0 and boundary through the C API, MTP off and on, = R1 decode
   blocks (`QZ_M5_MSCHK=1`), = the 07c outputs.
4. **Other models unaffected:** the shared files this work changed (`git diff main --stat` outside
   `quartz/arch/mistral5`, `tests/mistral5`, `scripts/mistral5_ref`, `docs/mistral5*`): list them,
   and for each say how other archs were checked (build, render tests, bit checks run in the
   step that changed it). Run the cheapest existing check for each other arch that can run here
   in ≤ 5 min (build all; Qwen4 render test; a short Qwen4 greedy run only if its model file is
   present locally).
5. **Leftovers:** debug env switches, test-only code paths, TODOs and dead code in
   `quartz/arch/mistral5`: list them; remove what is dead; keep check modes documented.

### Rules
The MI50s are free; leave them empty. Server on 127.0.0.1 only. Local commits only, no
attribution lines, every test under 5 minutes.

### Report back (append below)
Each check with timings, the server log excerpts, the shared-file list with how each was
checked, and the leftovers list with what was removed. Also a short list of every `QZ_M5_*`
environment variable with its purpose and default, for the documentation.

## Report

_(Codex appends here.)_
