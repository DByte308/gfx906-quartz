# Testing

quartz has no test suite. A change is checked by comparing the new build with
the previous one on the same prompts.

## The server's HTTP surface

The server's own paths — the access key, the static UI route, `/stats`, the stream
format, the monitor's shaping — are checked by the engine-free gates in
[`tests/`](../tests/README.md): a stub engine, a fake sysfs, a fake `/proc`, recorded
answers. They run on a laptop and they fail on shapes a greedy A/B cannot see.
Anything that computes still goes through the comparison below.

## Greedy A/B

Greedy decoding is deterministic: two builds that compute the same thing
produce the same token ids. For Inkling a greedy answer is the same with the
DSpark rounds, at any width, and as single steps. For Qwen, pin the drafter
first: `QZ_NO_SWITCH=1` keeps DSpine for the whole answer. Without it the trigger
table moves decode at the same text every time, but the speed rule and the blind
probe follow the measured tok/s (kept across requests), and with them which
positions fall in 12-row rounds (see below).

1. Build the old version and keep its library:
   `cp build/bin/libquartz.so /tmp/libquartz-old.so`.
2. Build the new version.
3. Start the server once per build and send the same prompts with
   `temperature 0` and `"return_tokens": true`:

```bash
export QZ_NO_SWITCH=1
python3 quartz/server/quartz_server.py --model <target.gguf> --lib /tmp/libquartz-old.so
python3 quartz/server/quartz_server.py --model <target.gguf>
```

4. Compare the `tokens` arrays. They must be identical.

Use a few prompts (one short, one of 1-2k tokens, and the same one again to hit
the prefix cache), about 32 generated tokens each. Run each model the change
touches, without and with `--drafter`; for Inkling, a greedy run gives the same
tokens with the DSpark rounds and as single steps, so both runs must match each
other too. A sampled run keeps the sampler's distribution rather than the token
sequence, so the two runs of it are not comparable token for token.

Qwen DSpine's 12-row rounds can differ from the 8-row ones at near-ties, where
two tokens have almost the same score. A difference that starts at such a
token is not a bug.

Qwen4 greedy output is bit-identical with MTP 2 (the default), MTP 3 and
`QZ_QWEN4_MTP=0`, and with `QZ_QWEN4_YIELD=1` under forced slices
(`QZ_SCHED_QUANTUM_ROUNDS=4` with a second request): run them and compare them
with each other as well as across builds. `QZ_Q4_FAST=1` is the exception: it
can differ at near-ties. Most of its long-context switches are bit-identical
and can be A/B'd the same way: `QZ_QWEN4_TILESKIP=0`, `QZ_QWEN4_SCOREGEMM=0`
(and `QZ_QWEN4_SCORECHK=1`, which counts the indexer scores that differ). The
decode gather (`QZ_QWEN4_GATHER`) is not: past position 2,051 it can take the
other token at a near tie, so check a change there by recall on a long prompt
(a fact placed early in 30-70K tokens of text) rather than token for token.

## Concurrent requests

Send the prompts concurrently (each from its own client): a request that has to
wait behind another is sliced, and from its second slice on it can be batched.
To get a solo reference, send the same prompts again one after the other, each
once the previous has finished. A batched greedy stream gives
exactly the tokens of a solo run on the DSpine verify, so start the server with
`QZ_NO_SWITCH=1`: with the switch, solo decode can also run on the MTP cycle,
which may take the other token at a near tie. With time-based slices, the
batches follow timing. To compare two builds with concurrent requests, fix the
slice boundaries with `QZ_SCHED_QUANTUM_ROUNDS=16` (and a large
`QZ_SCHED_QUANTUM_MS`): the same requests then batch the same way on every run,
and the two builds must give the same tokens.

On Inkling the switch does not matter: its decode step and its verify rows are
bit-identical, so a batched greedy stream gives its solo tokens either way. The
multi-stream verify has a unit test, `QZ_INK_MSCHK=1` ([configuration](configuration.md#testing-and-logs)), and `QZ_INK_MSCHK=2` checks the wide verify against it with a tolerance. Compare batched greedy output with solo under `QZ_INK_WMAX=8`: wide rounds are not bit-equal to solo.

## Changes to shared code

A change in `quartz/core`, `quartz/kernels` or the loader must leave every
architecture bit-identical. See [Adding a model](adding-a-model.md#validation).

## Four cards on two GPUs

`QZ_TP=4 QZ_VIRT=2` with the `make tp4` library runs the 4-card path on two GPUs
(two cards per GPU). It checks correctness, not speed: cards on one GPU write to
each other through local memory, so the PCIe link between four real GPUs is not
exercised.

On some hosts, one GPU writing to several peers at once drops P2P to a fraction of a GB/s.
The exchanges therefore write to one peer per step: two hops for the decode and
verify sums and the head merges of both models, and one copy stream per card for
the prefill partials. `make tp4 XCHECK=1`
builds `build/tp4chk`, which checks this rule under emulation
(`core/xcheck.h`). After each request it prints, per code site and card, every
store to a second peer within one step (between system fences, or after the
thread's own flag), and every copy that started while the same card's copy to
another peer was still running on another stream. Normal builds compile none of
it.

Send the server a few requests: the counts print at the end of each generate.

```bash
make tp4 XCHECK=1
QZ_VIRT=2 python3 quartz/server/quartz_server.py --tp 4 \
  --lib build/tp4chk/libquartz.so --model <target.gguf> 2>&1 | grep XCHECK
```
