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

All four gates passed on TP2. Local merge `5dc8dbc` brought in the brief.
Shared commit `56c2688` makes server startup use the loaded Mistral5
mode from model info. Commit `90bf579` enables NextN by default and
resolves block availability before weight placement, preflight and cache
allocation. The existing 06d preflight caps the selected default to fit.
An incomplete draft block still fails validation.

The cold C API checks and single-row R1 probe now request plain decode
explicitly. Rebuilding the latter exposed a stale call to `decode_token`.
It now passes a null sampler for greedy decode. The TP2 library and both
standalone probes compiled. All five Python dialect tests passed. The
test README and 09b environment table are updated.

| Variable | Default | Purpose |
|---|---|---|
| `QZ_M5_MTP` | on with `blk.40` (09c) | Run NextN draft and paired target verification. Set `0` for plain decode. Default context is 499,712 with MTP and 640,000 without, capped by preflight. A missing block selects plain decode with one notice. |

### Engine checks (gates 1, 2 and 4)

One process took 89.937 s including three `qz_create_default` loads,
checks, comparisons and teardown. Each load used its own preflight and
allocations. The engine, `qz_model_info_get` and request statistics agreed
on the mode, and `qz_max_ctx` matched model info. Times below are wall
seconds with R1 checking enabled during generation.

| GGUF | `QZ_M5_MTP` | MTP | Context | Load | qa0 | boundary |
|---|---|---|---:|---:|---:|---:|
| Full | unset | on | 499,712 | 21.608 | 4.955 | 6.451 |
| Full | 0 | off | 640,000 | 20.422 | 4.060 | 6.705 |
| Without block 40 | unset | off | 640,000 | 18.617 | 4.007 | — |

- Cold qa0 (29 tokens) and boundary (2,046) each produced 33 greedy
  predictions. All 66 IDs and all FP32 logits matched byte for byte
  between modes and against `build/step07c/gates`. Trunk state and
  cache after prefill and at the end matched too, as did the NextN
  snapshots against 07c with MTP on.
- `QZ_M5_MSCHK=1` passed every decode comparison with R1. For each
  prompt, MTP accepted 11 of 20 drafts in 21 cycles with 62 checked
  head merges. Plain decode took 32 cycles with 33 checked merges.
- The temporary GGUF retained the original metadata and 1,048 trunk
  tensors, omitting all 27 draft tensors. Creating the view took
  50.743 s. It emitted exactly one `mistral5: GGUF has no blk.40, running without MTP`
  notice. Its qa0 IDs, logits and trunk snapshots matched both the
  opt-out run and 07c. The temporary model was removed.
- An immediate reopen on the first attempt failed preflight after
  teardown. Quartz's allocation ledger was empty, but HIP still reported
  only 6.55 GB free on card 0 just after destruction in the instrumented
  run. Both cards reported 34.09 GB free after 0.50 s. The harness polled
  for release between loads. Production preflight is unchanged.

### Loopback server (gate 3)

With no `QZ_*` overrides or context argument, startup logged
`ready in 16.8 s | ctx 499712 | mtp | 127.0.0.1:54091`. The full server
check took 18.561 s. Default sampled chat returned `ORANGE` in 0.413 s.
The model requested `weather({"city":"Paris"})` in 0.446 s. Returning
`17 C` under the emitted call ID produced a 17°C answer in 0.302 s,
reusing 124 of 129 prompt tokens. All three streams finished with
`[DONE]`. The server stopped and the port closed.

Both MI50s remained at 110 W. No KFD processes remained, and VRAM
returned to the initial 10,911,744 and 10,891,264 bytes.
