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
