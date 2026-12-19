# Step 04a: engine skeleton: R1 behind the real `qz_ctx`, chunked prefill driver

Phase B (fast prefill and decode). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 4.
Depends on step 03d (phase A closed).

## Brief

### Goal
`qz_create` returns a working Mistral5 context. `generate` runs greedy decoding through the C
API on R1's kernels: slow, but already shaped like the final engine. Every later phase B step
swaps one kernel class for a fast one inside this skeleton, without touching the structure.

### Work in
The `mistral5` worktree. Local commits; never push.
- `m5_engine.h`: the engine object. It owns all device buffers, sized from the preflight and
  `--max-ctx`: activations for a chunk of up to 2,048 rows, K/V and index-key caches (FP16,
  contiguous for now; the page pool is stage 6), recurrent state, conv history, and the exchange
  buffers. Every allocation goes through the `mem.h` ledger with a clear role name.
- `m5_prefill.h`: the chunked driver. The prompt is cut into chunks of ≤ 2,048 rows. For now
  each chunk runs R1 row by row, with the same numbers as the `r1_run` driver. The chunk boundary
  must not change results; that is part of the gate.
- `m5_model.cpp`: the `qz_ctx` subclass: `info`, `max_ctx`, `generate` (greedy, plus `max_new`
  and the stop rules in the `quartz/capi.h` contract: argument checks first, in order, `*out`
  written on every return, -1 exactly when `stop` is -1), `abort`, `clear_abort`. No sampling,
  prefix cache, batching, MTP or vision yet: say so in `info` and refuse what isn't supported
  through the contract.
- **An order table** (`m5_order.h`): one named entry per contraction class (dense GEMV/GEMM,
  expert up/down, attention dot, softmax sum, cross-card sum, ...). R1 reads its order from it,
  so that when a fast kernel lands, R1 and the CPU replay switch to that kernel's order in one
  place. Today every entry is "llama.cpp CPU" (the 03b2 orders).
- Keep `r1_run` working; it is still the tool that dumps taps.

### Reuse
qwen4's split between `qwen4_engine.h` (buffers, state), `qwen4_prefill.h` (chunk driver) and
`qwen4_model.cpp` (`qz_ctx`, `generate`, contract), and the R1 code from 03a–03d.

### Gate (each ≤ 5 min)
1. **Same tokens through the C API.** `generate` on qa0, qa1 and code (greedy, `max_new` =
   their decision counts) returns exactly R1's IDs from `r1_run --greedy`.
2. **Chunk boundary.** With the chunk size forced to 7 rows (a test override), qa0's taps are
   bit-identical to the 2,048-row run.
3. **Contract.** The `capi.h` argument checks and stop codes: a short C test covering each rule,
   including abort during prefill.
4. **Ledger.** Every allocation is named. Free VRAM after create at 65,536 positions is printed.

### Out of scope
Fast kernels (04b onward), the page pool, the prefix cache, the server, MTP and sampling.

### Rules
GPU protocol as before: stop `nemochonk-hold`, wait for VRAM to clear, always restore with
`bash build/nemo/model/restore.sh` from `/home/iacopo/projects/mxfp4-mi50` and confirm loaded.
110 W. Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The commits, the gate output with timings, the order table's entries, and the restore
confirmation.

## Report

_(Codex appends here.)_
