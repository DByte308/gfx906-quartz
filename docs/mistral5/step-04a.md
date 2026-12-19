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

### Result

**PASS, all four gates.** Local merge `c1ebc4a` brought in the brief. The
implementation commits on `mistral5` are `bfdd937` (shared order table),
`391c4b6` (engine, chunk driver, C API and standalone R1), and `3d64de4`
(C gate in `tests/mistral5/capi.c`). No shared Quartz code changed.

The engine uses a single typed buffer list for preflight, allocation and
cleanup. A positive `max_ctx` must fit both cards. With no explicit limit,
preflight selects the largest context it estimates will fit, capped by the
training context. The measured C API runs all requested 65,536. The driver
resets GDP state and convolution history once per request. Chunk slots
restart at zero, while absolute KV positions and decision numbers continue.
R1 still runs one row at a time. The standalone probe retains its 2,054
position input limit and the original tap names.

`info` returns the GGUF architecture and name, vocabulary and actual context,
with image pad −1 and zero vision, image cache and DSpine flags. The ABI has
no flags for sampling, prefix caching or batching. Creation logs the
limitations. Requests run singly and greedily, with no prefix reuse.
Sampling chains, images and explicit MTP enablement are refused.

### Greedy IDs and chunk boundaries

Fresh `r1_run --greedy N` outputs supplied the expected IDs to the C test.
All **53/53** callback IDs matched in order. Times are seconds except for
the two C API columns in milliseconds. R1 wall time includes startup and load.

| Prompt | Prompt rows | IDs matched | R1 load | R1 forward | R1 wall | C prefill ms | C decode ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| qa0 | 29 | 21/21 | 20.826 | 4.904 | 25.834 | 2911.259 | 2008.807 |
| qa1 | 28 | 19/19 | 20.705 | 4.620 | 25.432 | 2820.189 | 1808.156 |
| code | 29 | 13/13 | 20.677 | 4.117 | 24.896 | 2916.210 | 1204.831 |

The C test reused one context for the contract, qa1 and code (30.281 s
wall). After tightening the zero-decode timing check, the expanded contract
and qa0 ran in 26.594 s wall. Both times include model load and destruction.

With `QZ_M5_TAP` set to separate empty directories, the default 2,048-row
limit gave one qa0 chunk and `QZ_M5_TEST_CHUNK=7` gave five (7+7+7+7+1).
Both returned 21/21 IDs. With taps, prefill/decode took 3167.680/2250.272 ms
and 3180.003/2244.765 ms respectively (26.185 and 26.129 s wall).
`diff -qr` passed in 0.104 s for **1,092/1,092 files, 223,254,368 bytes**.
The default run also matched the saved phase A qa0 taps byte for byte after
mapping the C API's `generate.` prefix to `qa0.` (0.162 s).

### C contract and ledger

The C test checked each failing call's single stderr diagnostic, precedence
with overlapping errors, `n_prompt`, `stop`, zero work counters and return
code. It covered both context bounds, invalid token and stop arguments,
the exact context limit, zero output, stop ID suppression, callback refusal,
abort during prefill and decode, the next request after abort, and null
callback and stats pointers. The final run reported

```text
PASS prefill abort after 200.131 ms, no emissions
PASS argument precedence, context limit, stops -1/0/1/2/3, decode abort, abort clear, null callback and stats
mistral5: card 0 free after create=5939134464 bytes
mistral5: card 1 free after create=5939134464 bytes
PASS ledger 3020 device and 2 host allocations, 16 roles per card, 27951414864 bytes/card 855638016 host
PASS ledger empty after destroy
```

A local test wrapper inspected `qz_mem()` immediately after create and
destroy. Both cards had identical role totals. Each had 5,664 MiB free,
26,393,173,564 bytes of weights, 671,088,640 bytes of contiguous FP16
K/V and index keys, and 887,152,660 bytes of state and workspace. This
includes 818,036,736 bytes of chunk activations and 50,331,648 bytes for
partial sums and updates. The pinned Q8_0 embedding is counted once on the
host. Attention scratch holds one query's scores across the prefix.

### Arithmetic and peer lifetimes

All 20 entries in `m5_order.h` select `llama_cpu`. R1 and the CPU replay
both check the selection at compile time. The entries are

- `dense` (Q8_0 GEMV/GEMM and head), `expert_up`, `expert_down`, `expert_sum`,
  `router_dot`, `router_sum`
- `hc_read`, `hc_write`, `rms_sum`, `conv`, `state_dot`
- `layer_norm`, `index_proj`, `index_dot`, `index_sum`
- `attention_dot`, `softmax_sum`, `attention_value`, `shared_latent`, `cross_card`

Both devices finish writing before either reads peer partials. Both sums
finish before either source slot can be reused. The local shared and latent
partials combine first, then each device adds card 0 and card 1 in order.
Both local argmax winners are ready before the merges. Blocking host reads
of both merged results complete before either winner is reused. The shared
embedding stays immutable. Teardown drains both devices before releasing
any buffers, including on an exception.

### GPU protocol

Both test sessions stopped the user unit `nemochonk-hold` and waited for
both MI50s to clear before testing and again before restoring. Both cards
showed 32,741 MiB free before each restore. Each GPU test process had a
165 s timeout plus a 3 s kill grace. The longest measured process took
30.281 s including load. Both exit handlers ran `bash build/nemo/model/restore.sh`
from `/home/iacopo/projects/mxfp4-mi50` and matched the loaded PID to the
active service. The first restore loaded PID 1231147 in 23.41 s. The final
restore and subsequent live check confirmed

```text
{"status": "loaded", "pid": 1232628, "context": 33024, "seconds": 23.39}
MainPID=1232628
ActiveState=active
43 free MiB 171 cap 110000000
63 free MiB 171 cap 110000000
```
