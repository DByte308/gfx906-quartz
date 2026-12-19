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

### 2026-12-19 — Phase D check passed

Local `main` merged in `150ea02`. Cleanup is `ff6e842`. Both builds,
the default server, the 07c comparison and the other-model checks
passed. No shared source changed in 09b.

### Clean builds

I set aside the ignored results from previous steps before `make clean`
and returned them after cleaning. Both build directories were regenerated
from source. The final `make clean && make` took 0.025 + 92.542 s and
`make tp4` took 95.248 s with 20 parallel jobs. Each built all four
architectures with zero warnings. The initial builds before cleanup also
passed in 91.844 and 95.692 s. Each build and each runtime test had its
own timeout below five minutes.

### Default TP2 server

Started `quartz/server/quartz_server.py` once with only `--model`,
`--host 127.0.0.1` and `--port 47937`. No `QZ_*` overrides and no
`--max-ctx`. The server chose **640,000 positions, MTP off**.
It reported 18.266 s for weights and 19.5 s to ready. The client saw
`/v1/models` at 19.737 s. Startup, all nine requests and shutdown took
24.961 s. I verified that the loopback port closed.

All requests streamed through `/v1/chat/completions` to `[DONE]`.
TTFT is client wall time from issuing the POST to the first nonempty
reasoning, content or tool delta, excluding the role event. Decode
rates use the server's `predicted_per_second`. Prompt and cached rows
came from the final SSE event and agreed with its usage details.

| Request | Prompt | Cached | Generated | TTFT ms | Decode tok/s | Result |
|---|---:|---:|---:|---:|---:|---|
| Default sampling | 45 | 0 | 22 | 117.7 | 74.9 | ORANGE |
| Same prompt, temperature 0 | 45 | 44 | 40 | 45.3 | 77.9 | ORANGE |
| Same system, new question | 43 | 35 | 47 | 56.5 | 78.4 | BLUE |
| High reasoning, 17 × 23 | 29 | 0 | 32 | 79.1 | 77.9 | Separate reasoning field and answer 391 |
| Tool request | 88 | 0 | 36 | 122.6 | 77.8 | One `weather` call for Paris |
| Tool result | 129 | 124 | 29 | 62.6 | 77.1 | 17 °C, no further call |
| Conversation A | 465 | 0 | 46 | 304.1 | 77.6 | ORCHID |
| Conversation B | 464 | 0 | 39 | 341.0 | 77.2 | CEDAR |
| A follow-up | 527 | 511 | 13 | 119.0 | 73.2 | ORCHID |

The first request omitted temperature and seed, using temperature 1,
top-k 20, top-p 0.95 and min-p 0. The others used greedy decoding.
The tool result was a local fixture, `17 C`, sent with the returned
call ID. A and B used distinct session IDs and histories past the
256-row parking threshold. The same owner was parked and rebound
after B. The resident match at that point was −1.

Server log excerpts

```text
mistral5: Nano Official, TP2, context=640000, MTP storage=off
16:51:32 quartz: sequence store on: 16 GB host pool, 2 x 64 MiB staging per card
16:51:32 ready in 19.5 s | ctx 640000 | plain | 127.0.0.1:47937 | no key
16:51:34 #3 done 47 tok 78.4 t/s 1.02/rnd plain | prompt 43, 35 cached, 0.0 s, 198 t/s
16:51:35 #5 done 36 tok 77.8 t/s 1.03/rnd plain | prompt 88, 0 cached, 0.1 s, 821 t/s | stop 1 tool_calls
16:51:36 kv: park 3a50b9 rows 0..511 in VRAM (own from 8), blobs 141 MB 38.8 ms, 9984 pages free
16:51:37 kv: park 3a4ba0 rows 0..503 in VRAM (own from 8), blobs 141 MB 38.4 ms, 9976 pages free
16:51:37 kv: bind 3a50b9 rows 8..511 47 MB 5.2 ms (resident match was -1)
16:51:37 #9 done 13 tok 73.2 t/s 1.08/rnd plain | prompt 527, 511 cached, 0.1 s, 155 t/s
```

### Final C API bits

Passed in 46.356 s wall time, including 21.374 s to open the model.
The 07c-style probe linked the new `build/bin/libquartz.so`, verified
the loaded vtable and used `qz_create`, `qz_generate` and `qz_destroy`.
The probe compiled in 18.128 s. A single 8,192-position MTP-capable
load served all four requests. Each request started with empty prefix
and page state. I selected off/on in the probe with the engine flag
and `QZ_M5_MTP` together. The default server above separately exercised
creation without MTP storage.

| Prompt | MTP | Request s | Predictions | Target cycles | Proposals / accepted | Checked head merges |
|---|---|---:|---:|---:|---:|---:|
| qa0 | off | 4.328 | 33 | 32 | 0 / 0 | 33 |
| qa0 | on | 4.871 | 33 | 21 | 20 / 11 | 62 |
| boundary | off | 8.070 | 33 | 32 | 0 / 0 | 33 |
| boundary | on | 6.755 | 33 | 21 | 20 / 11 | 62 |

`QZ_M5_MSCHK=1` checked all 40 target blocks against R1 on both
cards at each decode row, including both rows of every verification
and the discarded candidates. Draft hidden state, logits and cache
also passed. Compared with `build/step07c/gates`, all **132 IDs and
34,603,008 FP32 logits** matched byte for byte. So did the initial
and final trunk snapshots and, when enabled, the NextN snapshots,
including the live cache rows. Destruction left the allocation ledger
empty.

### Shared-file audit against local `main`

`git diff main --stat` excluding the four brief paths listed 12 files,
432 insertions and 45 deletions. The checks identified as 01, 02,
06b, 06d and 08b below are the recorded checks from those steps.
The clean builds, object comparisons, render comparisons, dialect
tests and Qwen4 generation in this report are fresh 09b checks.

| Path | Change and other-architecture evidence |
|---|---|
| `Makefile` | 01 scoped `-fno-strict-aliasing` to Mistral5. The existing compile commands and all 556 device function bodies in seven architecture objects matched the baseline. |
| `quartz/arch.h` | 01 declared the new factory. The three existing factory symbols, 1,215 architecture-related dynamic symbols and existing device functions matched. |
| `quartz/capi.cpp` | 01 registered `nemochonk` with the same symbol and ISA checks. 06d added default-context routing. Five CLI cases passed and all seven other architecture objects retained their hashes. |
| `quartz/capi.h` | 06d added `qz_create_default` while preserving the explicit-context entry point. TP2, TP4, TP4-TP and both KV-Q8 builds passed. |
| `quartz/core/seq_store.h` | 06b added opt-in `close()` for staging, events and host mappings. The Qwen4, qwen35 and Inkling2 model objects were byte-identical after rebuilding. |
| `quartz/gguf.h` | 01 named MXFP4 in diagnostics. Existing type names stayed intact. The 01 builds, symbol and device-body checks covered all three other architectures. |
| `quartz/loader.cpp` | 02 added MXFP4 loading. The two-card Qwen4 plan with 912 tensors per card matched bytewise. All 578 device function bodies across 16 translation units matched. |
| `quartz/repack.h` | 02 added Low2 payload and E8M0 packing. Same plan and ISA comparisons, plus a staging check for payload bytes, signed zeros, exponents, slicing and padding. |
| `quartz/server/dialects.py` | 08b added the Mistral dialect. Five real GGUF render cases apiece matched the previous server for all three other dialects. |
| `quartz/server/quartz_server.py` | 06d preserved 262,144 on omitted limits for the other architectures and the old-library fallback. 08b preserved control spellings and scoped verbatim arguments, effort mapping and draft reporting to Mistral. Five CLI checks in 06d and 15 text and ID comparisons in 08b. |
| `quartz/tokapi.cpp` | 01 registered `tekken-num3` separately. Existing pre-tokenizers were unchanged. The 08b and 09b render checks compare token IDs as well as text. |
| `tests/python/test_mistral_dialect.py` | 08b added five tests for normalization, controls, efforts, parsing and stream boundaries. All passed then and in 09b. This file has no runtime callers. |

**09b regression results**

- The final TP2 and TP4 builds each reproduced all seven non-Mistral
  architecture object files from the accepted 09a build byte for
  byte. Comparisons took 0.039 and 0.043 s. This checks the cleanup
  separately from the earlier comparisons against pre-change implementations.
- Repeated the 08b checks against the saved `20c0fbf` server fixtures.
  High, none, low, a tool exchange and quoted controls all matched
  in rendered text and token IDs. Qwen4 had 56/57/56/222/33 IDs
  (0.593 s), Qwen3.8 had 84/48/72/363/62 and Inkling2 had
  42/42/42/147/35 (1.006 s combined). All five Python dialect
  tests passed in 0.096 s.
- Both local `Qwen4-35B-A3B-Q8_0` GGUF shards were present. Using
  the clean TP2 library via `Engine.generate`, a 37-token chat
  prompt asked for the capital of France with thinking disabled.
  Greedy decoding with the default MTP path returned `Paris`
  (ID 57590) and stopped normally. The 8,192-context check took
  32.551 s including 31.235 s initialization and 0.720 s generation.

### Leftovers and controls

No TODO, FIXME, XXX or disabled implementation block was left in
`quartz/arch/mistral5`. I checked declarations against callers in
the architecture, the checked-in tests and `scripts/mistral5_ref`,
then ran HIP syntax checks with unused and unreachable-code warnings.
The standalone R1 runner reads the tap, checked-stream, checked-head
and launch counters. They stay. The verifier still uses the draft
winner and acceptance decision for MSCHK and promotion.

I removed the write-only per-context acceptance count and the
per-context proposal count. Only the first eight MTP tap indices need
counting, so the index is now local to a request and advances only
when capturing. I also removed the two unused diagnostic arguments
from the fused `project_add` path. Full GEMM checking already takes
the unfused path. The XCHECK and cycle profile parameters are marked
as conditional uses. The clock timeout and MoE job bound now compare
like-signed values. No arithmetic orders or precisions changed.

Runtime switches read by the architecture follow. A directory value
enables each tap destination. Checks, taps and profiles can synchronize
the cards and allocate scratch or write files. Leave them off for timing.

| Variable | Default | Purpose |
|---|---|---|
| `QZ_M5_MTP` | on with `blk.40` (09c) | Run NextN draft and paired target verification. Set `0` for plain decode. Default context is 499,712 with MTP and 640,000 without, capped by preflight. A missing block selects plain decode with one notice. |
| `QZ_M5_KEYED` | 1 | Key sampling by seed and position. Zero selects stateful target and draft RNGs. |
| `QZ_M5_PREFIX` | 1 | Enable prefix snapshots and the sequence store. Ordinary R1 file taps bypass this path. |
| `QZ_M5_MSCHK` | off | Replay decode against R1, including both verify rows and draft with MTP. Check sampled top-k candidates and picks against full logits. |
| `QZ_M5_GEMM_CHECK` | off | Compare dense prefill projections, router and head with R1. |
| `QZ_M5_GDP_MODE` | `fast` | WY scan. `r1` selects reference WY, `check` compares both, `seq` selects sequential updates and `local` compares on matched inputs in one tapped chunk. |
| `QZ_M5_DSA_MODE` | `fast` | Sparse attention and indexer. `r1` uses the reference path and `check` runs both. |
| `QZ_M5_MOE_MODE` | `fast` | Routed experts. `r1` uses reference execution and `check` compares stage outputs. |
| `QZ_M5_TAP` | unset | Directory for layer, state, cache and logit files. Also enables checked single-token decode. |
| `QZ_M5_MTP_TAP` | unset | With MTP, check the rounds and save the first eight draft decisions for replay. |
| `QZ_M5_GDP_TAP` | off | Add full single-chunk GDP block inputs and outputs to `QZ_M5_TAP`. |
| `QZ_M5_DSA_TAP` | off | Capture final-chunk MQA and indexer details with `QZ_M5_TAP` and DSA `r1` or `check`. |
| `QZ_M5_MOE_TAP` | off | Capture single-chunk expert inputs and outputs for the CPU replay with `QZ_M5_TAP`. |
| `QZ_M5_TEST_CHUNK` | 2,048 | Test prefill splits by limiting chunk size to 1–2,048 rows. |
| `QZ_M5_TEST_DRAFT` | 0 | Greedy MTP only. Positive forces the first target ID, negative forces its successor modulo vocabulary for rollback checks. |
| `QZ_M5_PROFILE` | off | Time all prefill stages, including exchange, per chunk. |
| `QZ_M5_GEMM_PROFILE` | off | Report dense projection time. |
| `QZ_M5_GDP_PROFILE` | off | Report GDP scan time. |
| `QZ_M5_DSA_PROFILE` | off | Report MQA, indexer and full mixer time. |
| `QZ_M5_MOE_PROFILE` | off | Report routed expert stage times. |
| `QZ_M5_PROFILE_POS` | −1 | Zero-based decode position to print in a cycle profiling build. |

`QZ_M5_CYCLE_PROFILE` is a **compile-time** define, off by default.
It records workgroup arrival and release timestamps for decode, draft
and verify. `QZ_XCHECK` is the separate shared build check for peer
fan-out. The shared KV pool, page limit and host store controls retain
their core defaults.

The optional warning scans used `-Wall -Wextra`, unused and
unreachable-code diagnostics. The initial 4.671 s pass identified
unused parameters and two signedness comparisons. After cleanup,
the ordinary TP2 scan took 4.596 s and TP4 with XCHECK and cycle
profiling took 4.650 s. Neither reported a warning in a Mistral5
source file. Extra diagnostics in included shared and Qwen4 headers
were outside the cleanup. The normal clean builds had none.

**Shutdown.** I checked GPU activity and power before each load.
Both MI50s stayed capped at 110 W. The final check showed 0% activity,
no KFD processes and baseline VRAM use of 10,911,744 and 10,891,264
bytes. No server or hold service was left running.
