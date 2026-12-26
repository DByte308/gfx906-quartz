# Testing

quartz has no test suite. A change is checked by comparing the new build with
the previous one on the same prompts.

## The server's HTTP surface

The server's own paths — the access key, the static UI route, `/stats`, the stream
format, the monitor's shaping — are checked by the engine-free gates in
[`tests/`](../tests/README.md): a stub engine, a fake sysfs, a fake `/proc`, recorded
answers. They run on a laptop and they fail on shapes a greedy A/B cannot see.
Anything that computes still goes through the comparison below.

## Qwen4 Pi kernel profile

Run `make lib` first, then `python3 tests/python/profile_qwen4_pi.py` with both MI50s free.
The benchmark takes the Quartz GPU lock and starts its own loopback server on a free port.
It needs Pi, Node 24, rocprofv3 and the full model files. Set `MODEL`, `DRAFTER` and
`MMPROJ` to override the paths listed in the script. Allow several GB for the raw trace.

Eight isolated Pi sessions review repository files using the read tool and one attached
chart. The server uses 524288 context, vision, sampling, DFlash2, solo MTP switching,
the KV pool and store, and adaptive wide batches. Check the >16 row count in the report
to see whether the workload qualified for wider verification.

The default `--seconds 300` targets about five minutes including model load and reserves
17% for trace output and processing. `--tokens 1024` caps each completion, including
tool turns. The deadline can interrupt a final turn. Timing varies with the host and
trace size. The script applies these limits only to the benchmark server.

Open `profile.html` in the reported `build/pi-profile/<run>` directory. The kernel share
is the fraction of summed dispatch durations across the selected agents. Concurrent
dispatches overlap in wall time. The overview includes kernel launches from the first
Pi request through the last response. The raw profiler CSV also includes startup.
Use `python3 tests/python/profile_qwen4_pi.py --summarize build/pi-profile/<run>` to
regenerate the report without using the GPUs. The run directory contains Pi transcripts
and request traces, including code and image data.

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
sequence, so the two runs of it are not comparable token for token, except on
Qwen4, whose seeded runs must match (keyed sampling).

Qwen DSpine's 12-row rounds can differ from the 8-row ones at near-ties, where
two tokens have almost the same score. A difference that starts at such a
token is not a bug.

Qwen4 greedy output is bit-identical with MTP and `QZ_QWEN4_MTP=0`
(prefill both with `QZ_Q4_PF_WIDE=0`), with the DFlash2 drafter, and solo against any batch (8 streams,
twice). Seeded sampled output is too (`QZ_Q4_KEYED`, on): solo, in a batch, after a
yield and on a retry. Run them and compare them with each other as well as across builds. The
decode gather (`QZ_QWEN4_GATHER`) is the exception: past position 2,051 it can take the
other token at a near tie, so check a change there by recall on a long prompt
(a fact placed early in 30-70K tokens of text) rather than token for token.

A greedy answer must not depend on the request before it. `tests/python/resume_check.py
[port]` asks a running server the same prompts after different ones, resuming from a shared
prefix, and compares the tokens (any model, a few seconds).

## NemoChonk

Greedy output, and sampled output with a seed, is the same with MTP on and
`QZ_M5_MTP=0`, over P2P and `QZ_LINK=host`, with any `QZ_M5_CHUNK`, and when a
request resumes from a stored prompt instead of prefilling it again. Resuming over tokens
the model generated can give other tokens than a cold prefill of the same text. Past that,
from the fastest check:

- `python3 tests/mistral5/spill_check.py` compiles the kernels (no GPU) and fails when one
  uses more registers or spills more than `spill_baseline.json` records, or when a kernel
  is missing or new in TP2. It also checks that the TP4 latent projection, decode cycle,
  draft and verifier use no scratch.
  After an intended change, review the baseline diff carefully. `--update` accepts all
  current TP2 counts.
- `tests/mistral5/workspace.cpp` checks the memory layout on the host. The build command is
  at the top of the file.
- `tests/mistral5/prefill_overlap.cpp` compares the two prefill schedules on the same
  MTP model, byte for byte, including logits, recurrent state, history, KV, index keys
  and the NextN hidden row. Run it for TP2 with both links and for TP4 with P2P.
  Build and run commands are at the top of the file.
- `python3 tests/mistral5/images.py MODEL` checks the image path without a projector: a
  stand-in encoder returns token embeddings, so an image prompt must give the tokens of the
  same text prompt. It also covers cache reuse and an encoder that dies.
- `python3 tests/mistral5/vision.py PROJECTOR IMAGE...` compares the encoder on the cards with
  an FP32 forward in NumPy, at 560 pixels or up to `--edge 1540`. Build `build/m5_vision`
  as shown in `vision.cpp`. For TP4, add `-DQZ_NC=4`, name the tool `build/m5_vision4`
  and pass `--tool build/m5_vision4`. Set `QZ_TP=4` and, on two GPUs, `QZ_VIRT=2`.
  The tool uses the 2,048-row prefill workspace by default. A 1540 × 1540 image should
  produce 3,079 rows, identical to a run with `M5_VISION_MB=1050` at the same card count.
- `python3 tests/mistral5/image_pause.py MODEL --save FILE` records a few answers without images;
  `MODEL --against FILE --mmproj PROJECTOR IMAGE...` repeats them with images encoded in the
  middle of an answer and of a long prompt. The tokens must be the same.
- `QZ_M5_MSCHK=1` replays every decode step on the reference path and compares it bit for
  bit; `QZ_M5_GDP_MODE`, `QZ_M5_DSA_MODE` and `QZ_M5_MOE_MODE` set to `check` do it for
  prefill ([configuration](configuration.md#testing-and-logs)).
- `tests/mistral5/quality.py` is for a change that alters the arithmetic: it compares logits
  with a saved reference build on fixed tokens.

The comparison with llama.cpp is in [tests/mistral5](../tests/mistral5/README.md).

## Concurrent requests

Send the prompts concurrently (each from its own client): they batch, a new one
joining the running ones between rounds. To get a solo reference, send the same
prompts again one after the other, each once the previous has finished. A
batched greedy stream gives exactly the tokens of a solo run on the DSpine
verify, so start the server with `QZ_NO_SWITCH=1`: with the switch, solo decode
can also run on the MTP cycle, which may take the other token at a near tie.
Where a request moves between solo and a batch follows the arrival times; send
the requests with fixed delays between them to compare two builds.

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
