<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/brand/logo-dark.svg">
  <img src="docs/images/brand/logo-light.svg" alt="gfx906-quartz" width="560">
</picture>

<h3>built for AMD MI50 GPUs</h3>

<p>
<a href="#models">MODELS</a> &nbsp;·&nbsp;
<a href="#install"><b>INSTALL</b></a> &nbsp;·&nbsp;
<a href="#api">API</a> &nbsp;·&nbsp;
<a href="#documentation">DOCS</a>
</p>

<p>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-8b5cf6?style=for-the-badge" alt="License: MIT"></a>
<a href="https://discord.gg/sKjBBtNmJ"><img src="https://img.shields.io/badge/discord-gfx906%20server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="gfx906"></a>
</p>

quartz is a small inference engine for gfx906 (MI50/MI60 32 GB) systems.<br>
It runs a short list of models as **Q8_0** GGUF files (NemoChonk: Q8_0 with **MXFP4** experts); other quantisations are not supported.<br>
It needs **two cards** (a 4-card mode, `make tp4` and `--tp 4`, is experimental).

</div>

## Models

<details open>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/models/qwen3.8-27b-dark.svg"><img src="docs/images/models/qwen3.8-27b-light.svg" alt="Qwen3.8-27B · Q8_0" height="25" align="middle"></picture></summary>

<br>

| Role | Model |
|:---|:---|
| **Target** | [Qwen3.8-27B Q8_0](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF?show_file_info=Qwen3.8-27B-Q8_0.gguf), or any fine-tune quantised to Q8_0 that keeps the MTP block |
| **DSpine drafter** *(optional)* | [Qwen3.8-27B DSpine draft](https://huggingface.co/aj9o9/Qwen3.8-27B-DSpine-b16-GGUF?show_file_info=Qwen3.8-27B-DSpine-b16-Q8_0.gguf) |
| **Vision projector** *(optional)* | [Qwen3.8-27B mmproj](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/mmproj-F16.gguf) |

| Feature | Details |
|:---|:---|
| **Speculative decode** | Drafted tokens are verified by the target in one pass. **MTP** drafts with the target's own MTP block, **DSpine** with a separate draft model. With DSpine loaded, decode runs DSpine inside code blocks and file writes (a trigger table) and MTP elsewhere |
| **Persistent decode** | One kernel per card runs the whole model for each round |
| **Batched prefill** | 2048-token chunks |
| **Prefix cache** | Recurrent state snapshots in host memory |
| **Concurrent requests** | Continuous batching: 2-3 decoding requests share one verify round and a new one joins between rounds; each conversation's KV pages and state stay parked between turns ([concurrent serving](docs/concurrent-serving.md)) |
| **Vision** | Image input through the projector |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench/qwen3.8-27b-dark.svg">
  <img src="docs/images/bench/qwen3.8-27b-light.svg" alt="Qwen3.8-27B Q8_0 on 2x MI50: prefill and decode against llama.cpp, VRAM per card, perplexity" width="880">
</picture>

</details>

<br>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/models/inkling-2-mini-dark.svg"><img src="docs/images/models/inkling-2-mini-light.svg" alt="Inkling-2-Mini · Q8_0" height="25" align="middle"></picture></summary>

<br>

| Role | Model |
|:---|:---|
| **Target** | [Inkling-2-Mini Q8_0](https://huggingface.co/bartowski/thinkingmachines_Inkling-2-Mini-GGUF) (`inkling2_loop`) |
| **DSpark drafter** *(optional)* | An Inkling-2-Mini DSpark draft as Q8_0 GGUF, passed with `--drafter` |
| **Vision projector** *(optional)* | The Inkling-2-Mini `inkling2v` mmproj (F16), passed with `--mmproj` |

| Feature | Details |
|:---|:---|
| **Speculative decode** | Each DSpark round drafts up to 7 tokens and verifies them with the anchor in one pass, its width set by the recent acceptance. Greedy output equals plain decoding (in a batch of streams too, unless its round runs in the wide verify: [concurrent serving](docs/concurrent-serving.md#output)); sampled output keeps the sampler's distribution (speculative sampling). Decode runs one token per step while that is faster than the rounds |
| **Persistent decode** | One kernel per card runs the 48 layer applications (24 layers, 12 of them looped 3 times) |
| **Batched prefill** | 2048-token chunks, grouped expert GEMMs |
| **Prefix cache** | Conv history snapshots in host memory; a snapshot is used while its sliding-window rows are still on the cards |
| **Vision** | Image input at the image's own resolution, up to 4096 tokens |
| **Concurrent requests** | Continuous batching: up to 8 decoding requests share one verify round of up to 48 rows, each with its own DSpark drafts, and a new one joins between rounds; each conversation's KV pages, conv history and sliding window stay parked between turns ([concurrent serving](docs/concurrent-serving.md)) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench/inkling-2-mini-dark.svg">
  <img src="docs/images/bench/inkling-2-mini-light.svg" alt="Inkling-2-Mini Q8_0 on 2x MI50: prefill, decode in the three modes, VRAM per card" width="880">
</picture>

The forward pass quartz implements is in [docs/inkling2.md](docs/inkling2.md).

</details>

<br>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/models/qwen4-35b-a3b-dark.svg"><img src="docs/images/models/qwen4-35b-a3b-light.svg" alt="Qwen4-35B-A3B · Q8_0" height="25" align="middle"></picture></summary>

<br>

| Role | Model |
|:---|:---|
| **Target** | [Qwen4-35B-A3B Q8_0](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/Q8_0) (`qwen4exp`): the 2-file split GGUF, the model and its engram table. Pass the first file (`…-00001-of-00002.gguf`) |
| **DFlash2 drafter** *(optional)* | A Qwen4-35B-A3B DFlash2 draft GGUF, passed with `--drafter` |
| **Vision projector** *(optional)* | The Qwen4-35B-A3B `qwen3vl_merger` mmproj (F16, ~0.9 GB), passed with `--mmproj` |

| Feature | Details |
|:---|:---|
| **Speculative decode** | **MTP** is on by default (`QZ_QWEN4_MTP=0` turns it off): the model's own MTP block drafts one token per round and verifies it with the anchor in one 2-row pass. With a **DFlash2** `--drafter`, decode runs up to 8-row verify rounds (`QZ_QWEN4_DFLASH2_T`) with the width picked per round from the drafter's confidence, and dynamically switches between MTP and DFlash2 on MTP saturation and measured wall-time throughput (`QZ_QWEN4_SWITCH=0` or `QZ_NO_SWITCH=1` keeps DFlash2 for the whole answer). **Prompt lookup** (`QZ_QWEN4_PL`) drafts up to 7 tokens copied from earlier context when the output repeats it (code edits, quoting). All modes keep greedy output bit-identical to plain decoding and preserve the sampler's distribution. Sampling is keyed by position (`QZ_Q4_KEYED`): a seeded request gives the same tokens whatever drafts it got |
| **Sparse attention** | Past the first 2,051 positions the model's indexer keeps the best 2,048 keys for each query (QSA). Prefill skips the key tiles no query sees, and decode reads only the kept positions |
| **Engram table** | The 21.8 GB n-gram embedding table stays in pinned host RAM; each token reads its 16 rows from there |
| **Persistent decode** | One kernel per card runs the whole model for each token, or each MTP round |
| **Batched prefill** | 4096-token chunks, grouped expert GEMMs |
| **Prefix cache** | Up to six recurrent-state checkpoints in host memory; a prompt that extends one reuses its KV rows on the cards |
| **Context** | Default 262,144 tokens (engine supports up to 1M as VRAM allows) |
| **Images** | With `--mmproj`: the qwen3vl_merger encoder, images in chat as on Qwen3.8 (8..4096 tokens each) |
| **Four cards** | Experimental (`make tp4`): two TP2 pairs in a pipeline, plain or MTP only; not yet validated on four physical GPUs |
| **Concurrent serving** | A sequence store and continuous batching of up to 8 requests, greedy or sampled, with or without images; a new request joins a running batch between rounds. DFlash2 verifies up to 24 rows when acceptance is high; optional batch MTP gives each stream one proposal, all picked in one shared vocabulary pass. Without drafting each stream gets one row per round. Every stream gives exactly its solo tokens, greedy and seeded sampled. 2 / 4 / 8 streams with the drafter: about 300 / 378 / 478 tok/s in total ([concurrent serving](docs/concurrent-serving.md)) |

<img src="docs/images/bench/qwen4-35b-a3b.jpg" alt="Qwen4-35B-A3B Q8_0 on 2x MI50: session prompt processing, token generation, and context up to 264K tokens" width="880">

<img src="docs/images/bench/qwen4-35b-a3b-switch.png" alt="Qwen4-35B-A3B Q8_0 on 2x MI50: 128K Pi session comparing MTP, DFlash2, and dynamic Switch" width="880">

<img src="docs/images/bench/qwen4-35b-a3b-batch.png" alt="Qwen4-35B-A3B Q8_0 on 2x MI50: nine Pi agent sessions at once, prompt processing, aggregate decode over all streams, concurrent streams and context per request" width="880">

Speculative and batched decoding on the three models:

| | Qwen3.8 | Inkling | Qwen4 |
|:---|:---|:---|:---|
| Streams per batch | 2-3 | up to 8 | up to 8 |
| Rows per stream | 4 (the anchor and 3 drafts) | 1-8, set by each stream's acceptance | 1-8, set by each stream's acceptance (1 without the drafter) |
| Rows per round | 8-12 | up to 8 exact, up to 48 in the wide verify | up to 16 with drafts, else one per stream |
| Drafter in the batch | MTP (DSpine drafts only for a request decoding alone) | DSpark, each stream with its own context | DFlash2, each stream with its own context (none without `--drafter`) |
| Batched drafting | one kernel for the greedy streams | one DSpark pass for all streams | one DFlash2 pass for all streams |
| Accept | greedy on the GPU, sampled on the host (p / q) | greedy and sampled, the solo rules per stream | a draft is kept when it equals its row's pick (greedy, or keyed sampled with the stream's own chain and seed) |
| Sampled requests batch | yes | yes | yes |
| Spare rows go to drafts | no (fixed width) | yes, the row budget split by expected tokens per round | yes, to the likeliest drafts first |
| New request joins a running batch | no (a solo slice first) | no | yes, between rounds |
| Batched output equals solo | greedy: yes (the DSpine path) | greedy: yes in rounds of up to 8 rows | greedy and seeded sampled: yes, every batch size |

Without the drafter a batched Qwen4 stream gets one token per round (MTP does not draft
in a batch), where a request alone gets about 1.8 with MTP.

The forward pass is described in [docs/architecture.md](docs/architecture.md#qwen4-35b-a3b).

</details>

<br>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/models/nemochonk-nano-95b-a7b-dark.svg"><img src="docs/images/models/nemochonk-nano-95b-a7b-light.svg" alt="NemoChonk-Nano-95B-A7B · Q8_0 + MXFP4" height="25" align="middle"></picture></summary>

<br>

| Role | Model |
|:---|:---|
| **Target** | [NemoChonk-Nano-95B-A7B-Preview Q8_0/MXFP4/MTP](https://huggingface.co/sh0wie/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP-GGUF) (`nemochonk`, 55.2 GB): dense weights Q8_0, the 512 experts per layer MXFP4, with the MTP block |
| **Vision projector** *(optional)* | [NemoChonk mmproj](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-F16.gguf) (F16, 3.3 GB, in host RAM), passed with `--mmproj` |

| Feature | Details |
|:---|:---|
| **Speculative decode** | **MTP** is on by default (`QZ_M5_MTP=0` turns it off): the model's MTP block drafts one token per round and the target verifies it with the anchor in one 2-row pass that reads each weight once. Greedy output is bit-identical to plain decoding; sampling is keyed by seed and position, so a seeded request gives the same tokens with or without MTP |
| **Persistent decode** | One kernel per card runs all 40 blocks and the head per token; the expert GEMVs use the Low2 MXFP4 layout |
| **Batched prefill** | 4096-token chunks, or 2048 when the context needs the VRAM, as the default one does (`QZ_M5_CHUNK`): int8 GEMMs for the dense weights, grouped MXFP4 expert GEMMs, a chunked delta-product scan for the 32 recurrent layers |
| **Long context** | The 8 attention layers have one K/V head and an indexer: attention is dense up to 2048 keys, then over the 2048 the indexer selects. Each card stores the K/V rows of every other position. Default context 805,888 positions with MTP, 1,048,576 (the training length) without; the most that fits on two 32 GB cards is 867,328 / 1,048,576 (787,456 with MTP and 4096-token chunks) |
| **Prefix cache and sessions** | Recurrent-state checkpoints at chunk ends, message starts and answer ends in pinned host memory; K/V in 64-row pages; a displaced conversation parks and resumes exactly |
| **Chat** | The GGUF's template, `[THINK]` reasoning (`reasoning_effort` low / high / max) and `[TOOL_CALLS]` tool calls |
| **Images** | With `--mmproj`, the Pixtral encoder runs on two or four cards. It streams weights from host RAM and reuses the prompt workspace. Images keep their size up to 1540 pixels on the longest side (`QZ_IMG_MAX_TOKENS` sets a lower limit). On two cards, encoding takes about 0.5 s for 640x488, 1.0 s for 900x600 and 7 s for 1540x1540 (431, 747 and 3,079 tokens). A CPU encoder is the fallback (`make mtmd`) |
| **Not yet** | Continuous batching. Four cards (`make tp4`) are checked on emulated cards only |

Speeds in one Pi coding session on 2x MI50 at 178 W (40 requests, sampled, MTP on, 4096-token
chunks), by the context each request reached:

| Context | Requests | Prefill | Decode |
|:---|---:|---:|---:|
| up to 50K | 5 | 2,889 tok/s | 188 tok/s |
| 50K-100K | 3 | 2,857 tok/s | 189 tok/s |
| 100K-150K | 4 | 2,647 tok/s | 184 tok/s |
| 150K-200K | 5 | 2,545 tok/s | 176 tok/s |
| 200K-250K | 10 | 2,665 tok/s | 174 tok/s |
| 250K-300K | 1 | 2,409 tok/s | 160 tok/s |
| 300K-350K | 7 | 2,240 tok/s | 165 tok/s |
| 350K-400K | 3 | 2,208 tok/s | 165 tok/s |
| 400K-450K | 2 | 2,141 tok/s | 160 tok/s |

Each speed is total tokens over total time. Prefill counts only the tokens the prefix cache
did not have, in requests with at least 512 of them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/bench/nemochonk-nano-95b-a7b-dark.svg">
  <img src="docs/images/bench/nemochonk-nano-95b-a7b-light.svg" alt="NemoChonk-Nano-95B-A7B on 2x MI50 at 178 W: prefill and decode speed of each request in a Pi session, up to 416K tokens of context" width="880">
</picture>

Cold prompts at 110 W: 2,190 tok/s at 2,048 tokens, 2,277 at 4,096 and 2,226 at 16,384
([how it was measured](docs/mistral5/isa-round16.md)).

The forward pass is described in [docs/mistral5.md](docs/mistral5.md).

</details>

## Install

### Requirements

- Two AMD MI50/MI60 32 GB cards, and ROCm. PCIe peer access (P2P) between them is
  recommended: without it quartz runs through pinned host memory, roughly 5-20 % slower
- A C++17 compiler, Python 3 with `jinja2`
- The target model GGUF; optionally the draft and the vision projector
- For Qwen4, about 25 GB of free host RAM: its engram table is pinned there
- For images on NemoChonk, 3.3 GB of free host RAM: its projector is pinned there

Memory per model and context is in the [requirements guide](docs/requirements.md).

### 1. Build

```bash
make
```

This produces `build/bin/libquartz.so`. To enforce JSON schemas on any of the
four models, build with `make -j24 XGRAMMAR=1`. The first enabled build fetches
the pinned dependency into `build/`. See [structured output](docs/server.md#structured-output).

### 2. Run

```bash
# target only
python3 quartz/server/quartz_server.py --model <target.gguf>
```

```bash
# Qwen4: the first file of the split GGUF
python3 quartz/server/quartz_server.py --model Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

```bash
# with drafter and vision
python3 quartz/server/quartz_server.py \
  --model  <target.gguf> \
  --drafter <draft.gguf> \
  --mmproj <projector.gguf>
```

The server listens on `127.0.0.1:8090` (`--host 0.0.0.0` exposes it). With no key
set it answers every request, so keep it behind a firewall or a reverse proxy, or
set an access key (`QZ_API_KEY_FILE`; [server](docs/server.md)). It also serves a
web UI (chat and a monitor) at `/`, and the monitor's numbers at `GET /stats`. Concurrent
requests decode together in batches, a new one joining between rounds
([concurrent serving](docs/concurrent-serving.md)).

If it does not start, see [Troubleshooting](docs/troubleshooting.md).

<details>
<summary><b>Logs and per-request traces</b></summary>

<br>

The server logs to stderr. `QZ_TRACE` writes one JSON file per request:

```bash
mkdir -p logs && QZ_TRACE=logs/trace python3 quartz/server/quartz_server.py \
  --model <target.gguf> --drafter <draft.gguf> 2>&1 | tee logs/server.log
```

`python3 quartz/server/quartz_trace.py logs/trace` lists the requests;
pass one file to see its prompt, raw output and tool calls.

</details>

## API

OpenAI-compatible chat completions:

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Write a haiku about GPUs"}],
    "stream": true
  }'
```

Images (needs `--mmproj`) use OpenAI content parts:

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": [
      {"type": "text", "text": "What is in this image?"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}}
    ]}]
  }'
```

`tools` are rendered through the model's chat template and tool calls come back
as OpenAI `tool_calls`. The [server reference](docs/server.md) lists the
endpoints and request fields.

## Documentation

- [Requirements](docs/requirements.md): hardware, model files, memory, toolchain
- [Configuration](docs/configuration.md): flags and environment variables
- [Troubleshooting](docs/troubleshooting.md): start-up failures
- [Architecture](docs/architecture.md): how a request becomes tokens on two cards
- [Server](docs/server.md): endpoints, request fields, responses, traces
- [Concurrent serving](docs/concurrent-serving.md): the request queue, parked sequences, continuous batching
- [Testing](docs/testing.md): checking a change
- [Adding a model](docs/adding-a-model.md): the per-architecture layout
- [Inkling-2-Mini](docs/inkling2.md): the forward pass quartz implements
- [NemoChonk-Nano-95B-A7B](docs/mistral5.md): the forward pass quartz implements, and how it was checked
- [HIP graphs](docs/hip-graphs.md): the start-up graph check and the captured drafter rounds

## Credits

Credits to the gfx906 discord server community and to the mothership [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
