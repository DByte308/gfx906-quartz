# Step 08a: sampling

Phase D, stage 8. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 8. Depends on step 07c.

## Brief

### Goal
Mistral5 refuses the sampler chain today (`m5_model.cpp`: "the sampler chain is not supported"),
but the server samples by default (temperature 1.0). Add sampled decode the way qwen4 does it,
with MTP on and off.

### Reuse (core, as qwen4)
- `quartz/core/sampler.h`: llama.cpp's sampler chain (top-k, top-p, min-p, temperature) over the
  exact per-row top-K candidates of both cards (`quartz/kernels/topk.h`), and keyed sampling
  (a token at index i depends only on its seed and i: reproducible across MTP on/off and
  parking).
- `quartz/core/spec_accept.h`: speculative acceptance with drafts.
- **The wiring:** `qwen4_model.cpp` (`keyed_sampling`, `qz_sampling_from_c`, the top-K head
  instead of the argmax winner, the draft acceptance rule).
- The head today returns one winner per card (vocab split in two). Sampling needs the top-K
  candidates of each card's half, merged exactly as qwen4 does.

### Decided
- Keyed sampling on by default, as qwen4.
- With MTP, a draft is accepted only if it equals the sample (the rule in `core/sampler.h`),
  so the output distribution is exactly the sampler's.
- Greedy stays bitwise as it is (the top-K path must not change greedy IDs or logits).

### Gates (each ≤ 5 min; one process)
1. **Greedy unchanged:** 07c's bits check, short form (qa0 and boundary, MTP off and on).
2. **Sampler = core reference:** for 32 sampled steps on qa0 at temperature 1.0 / top-k 20 /
   top-p 0.95, the candidate lists per row equal a host computation from the full logits
   (R1's logits), and the chosen IDs equal core's sampler run on the host from those candidates.
3. **Keyed reproducibility:** same seed → same output, three times; MTP off vs MTP on → same
   output (keyed); park/resume mid-generation → same output.
4. **Speed:** short code decode sampled, MTP off and on, against greedy.

### Out of scope
The dialect and server (08b).

### Rules
The MI50s are free; leave them empty. Exchange rule, writes only. Local commits only, no
attribution lines, every test under 5 minutes.

### Report back (append below)
The top-K head and merge, the acceptance path with MTP, the gates with timings, the speeds.

## Report

_(Codex appends here.)_

### Sampling path

Merged local `main` in `6a07d84`. Implementation `a05041b` stays
under `quartz/arch/mistral5/`. PR #48 ignores the sampler argument,
so the wiring follows Qwen4 and uses the existing core implementation.

- `qz_sampling_from_c` validates the chain before prefill. The scheduler
  sees `keyed_sampling()` enabled by default. The first pick is keyed
  at the full prompt length, then the target key is the input position
  plus one, including restored rows. A replayed decode-end token uses
  the same key. Replaying a token inside a longer prompt takes no draw.
- Each sampled head projects its usual FP32 logits. In place of the
  greedy winner exchange, each rank runs `qz_topk_rows` on its 131,072
  logits using the rank's global ID offset. Its 16 groups of 64
  (logit, ID) pairs reuse the idle 8 KiB indexer tile. Both device
  launches precede the host reads. Core merges both lists by descending
  logit then ascending ID and applies the requested chain to the best
  64. No extra VRAM allocation, peer reads or new cross-card buffers.
- The sampled draft and first target share the seed and absolute key.
  The host picks from the real NextN logits and supplies that ID to
  the two-row verifier. As in Qwen4's keyed path, the `qz_spec_out`
  decision always emits the target sample and accepts exactly on
  equality. Only a match draws from the second row at the following
  key. Promotion still waits for the first callback, stop, length,
  abort and yield checks. Greedy keeps the device-side handoff.
- `QZ_M5_KEYED=0` selects core's stateful RNG with a separate draft
  stream. Acceptance still requires equality. The gates below use
  the default keyed path.

### Greedy — PASS in 56.950 s

Each request produced 33 IDs (prompt prediction plus 32 steps).
All 12 matched the saved 07c IDs, all 8,650,752 logits per request,
and the initial and final state snapshots byte for byte. This includes
NextN hidden and cache rows with MTP on. At limit 2,048,
`QZ_M5_MSCHK=1` also verified all decode blocks against R1 on both
ranks, including rejected verifier rows. The other limits ran without
MSCHK. Times below include diagnostic readbacks and are off / on.

| Prompt | 2,048 checked (s) | 512 (s) | 7 (s) |
|---|---:|---:|---:|
| qa0 | 4.316 / 4.706 | 0.554 / 0.517 | 0.670 / 0.624 |
| boundary | 7.898 / 6.800 | 2.049 / 2.089 | 11.862 / 11.971 |

### Core sampler and reproducibility — PASS

For qa0, seed `0x51a71e`, temperature 1, top-k 20, top-p 0.95,
min-p 0 and min-keep 1, the chain ran in order 2, 3, 4, 7. The
checked pair took 9.311 s (4.222 s off, 4.804 s on, plus comparison
and device checks).

- MSCHK compared the merged top 64 and core's pick with a host sort
  of all 262,144 logits. The persistent kernels' full logits matched
  R1 byte for byte. A separate callback computed each half's top 64
  on the CPU and ran core at the absolute output index. All 33 target
  lists and picks per mode and all 20 draft lists and picks matched.
  Four target and five draft picks differed from their argmax.
- The two modes agreed on all 33 IDs, logits and trunk state. The
  verifier accepted precisely the **12/20** matching drafts. R1 used
  its own sampled draft as the second input and checked both rows.
- Each mode reproduced the entire sequence three times including the
  checked run. Extra runs took 0.595 / 0.594 s off and 0.535 / 0.536 s
  on. Changing the seed changed the output. A top-k 1 run matched 07c
  greedy exactly (0.532 s). An eight-output check with top-k 64,
  min-p 0.12, min-keep 2 and temperature 0.6 also passed (0.999 s).
  Four unsupported chains failed validation before prefill.
- The scheduler yielded after 15 IDs, just after the draft matched at
  index 43 and before promotion with MTP on. Between slices an
  unrelated 90-token request displaced qa0. The probe confirmed that
  the parked page was resident with a 112-page pool and paged out
  with a two-page pool. All four resumes restored 43 rows, kept the
  seed, generated the remaining 18 IDs and matched uninterrupted IDs,
  logits and final state exactly. VRAM runs took 0.804 / 0.653 s off /
  on and host runs 0.686 / 0.686 s (3.468 s overall).

### Short code speed — PASS in 7.412 s

Unprofiled C API medians of three interleaved runs per configuration,
29 cold prompt tokens and 39 timed decode steps. The first ID came
from prefill. All 40 IDs matched across the three repeats and between
MTP off and on for each policy. Sampling used the qa0 settings above.

| Policy | MTP | Decode ms | Steps/s | Accepted / proposed |
|---|---|---:|---:|---:|
| Greedy | Off | 485.358 | 80.35 | — |
| Sampled | Off | 488.439 | 79.85 | — |
| Greedy | On | 376.113 | 103.69 | 16 / 22 |
| Sampled | On | 384.100 | 101.54 | 16 / 22 |

Sampled throughput was 0.63% below greedy off and 2.08% below greedy
on. MTP raised sampled throughput by **27.16%**.

### Run record

`make -j6 lib` and the standalone exchange probe's syntax check passed.
One process loaded the MTP model once at context 8,192 (20.690 s).
As in 07c the off controls disabled MTP execution on that allocation.
The full run took **103.838 s wall** under a 287 s timeout, including
load, all gates and teardown. The allocation ledger was empty at exit.
Both MI50s returned to their initial VRAM use at 110 W with no KFD
processes. No dialect or server changes.
