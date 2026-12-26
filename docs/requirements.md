# Requirements

What quartz needs from the machine and the model files. Build and start
commands are in the [README](../README.md), flags and environment variables in
[configuration.md](configuration.md).

## What you supply

| | Item | Needed for |
|---|---|---|
| GPU | 2× AMD MI50/MI60 (gfx906) 32 GB, PCIe peer access recommended; or 4× with peer access on every pair (experimental, `--tp 4`) | all |
| Toolchain | ROCm (`hipcc`, HIP runtime, rocBLAS, rocPRIM headers), a C++17 compiler. Tested on TheRock HIP 7.14 | build, run |
| Model (`--model`) | Qwen3.8-27B or a fine-tune as Q8_0 GGUF with the nextn (MTP) block, ~28 GB; Inkling-2-Mini as Q8_0 GGUF, ~28 GB; Qwen4-35B-A3B Q8_0 as a 2-file split GGUF (model 38.2 GB + engram table 21.8 GB), passed as its first file; NemoChonk-Nano-95B-A7B-Preview as the Q8_0/MXFP4/MTP GGUF, 55.2 GB | all |
| Drafter (`--drafter`) | Qwen3.8: DSpine draft GGUF, ~2.1 GB. Inkling: DSpark draft GGUF, ~0.4 GB. Qwen4: DFlash2 draft GGUF (or omit to use the built-in MTP block) | speculative decode |
| Projector (`--mmproj`) | Qwen3.8: `qwen3vl_merger` GGUF, ~0.9 GB. Inkling: `inkling2v` GGUF, ~0.6 GB. Qwen4: the Qwen4-35B-A3B `qwen3vl_merger` GGUF, ~0.9 GB. NemoChonk: `pixtral` GGUF, 3.3 GB | images |
| Host RAM | Qwen4: about 25 GB free, for the 22.7 GB it pins. NemoChonk: about 1 GB pinned (token embedding and prefix checkpoints) | Qwen4, NemoChonk |
| Runtime | Python 3 with `jinja2` | server |

## Hardware

- **Two gfx906 cards, 32 GB each, or four.** Every layer is split across the
  cards and they write into each other's memory, so there is no single-card
  mode. By default quartz runs on one pair (`QZ_DEVICES` picks it when more cards
  are visible).
- **Four cards (experimental).** `make tp4` builds `build/tp4/libquartz.so`, and
  `--tp 4` (or `QZ_TP=4`) splits every layer four ways. Each card holds a quarter
  of the weights, which leaves room for more context. Every pair of the four must
  have peer access: the host-memory link is two cards only, and a pair without P2P
  refuses the start. The start checks each pair and prints a matrix of write
  bandwidth and flag round trip; the exchange is only as fast as the slowest
  pair. Quartz has run on four physical MI50s with P2P on every pair. Only NemoChonk
  supports images (`--mmproj`) on four cards. Testing for NemoChonk, including its
  image encoder, has used two GPUs emulating four cards (`QZ_VIRT=2`,
  [configuration](configuration.md#environment)).
- **P2P is recommended, not required.** With peer access the cards write into
  each other's VRAM. Without it they exchange through pinned host memory, with the
  same arithmetic and the same greedy output, only slower: roughly 5-20 %. `QZ_LINK=auto` (the default)
  takes a peer pair when there is one and host memory otherwise; `p2p` and
  `host` force a mode ([configuration](configuration.md)). Peer access only has
  to carry writes: quartz never reads the other card's memory, so boards whose
  root ports forward peer writes but not peer reads (Intel desktop boards with
  each card on its own CPU port) run the fast path.
- **gfx906 only.** The kernels use gfx906 instructions and need every block of
  a 60-block grid resident at once; the load fails on a card where they do not fit.
- **P2P setup.** The server sets `HSA_FORCE_FINE_GRAIN_PCIE=1` and
  `GPU_MAX_HW_QUEUES=8` unless already set; the host link does not need either.
  If you expect peer access and the start says `link host (no P2P)`, see
  [Troubleshooting](troubleshooting.md#cards).

## Memory

The server checks before the load that the requested context fits on every
card, and prints a per-card ledger after it (one line per GPU).

**Qwen3.8-27B** at the default context (262144) with DSpine: about 54 GB of the
~69 GB the two cards report (weights 27.7, KV cache 18.2, DSpine 5.4, buffers
3.1). Without DSpine, about 49 GB. With `--tp 4`, about 14.6 GB per card with
DSpine and 12.7 GB without. A smaller `--max-ctx` shrinks the KV cache.
The token embedding (1.35 GB) and the DSpine codebook (0.27 GB) are one copy in
pinned host RAM that every card reads (`QZ_EMB_VRAM=1` keeps them on each card
instead). The prefix cache takes about 1.2 GB of pinned host RAM. If less than 256 MB is
free after the load, batched prefill is off, and with it DSpine and image input.

**Inkling-2-Mini**, per card: the weights take about half of the file. The KV
page pool holds the 8 full-attention slots' K/V (16 KB per token) and the DSpark
context cache (6 KB per token, reserved with or without the drafter): 5.9 GB at
262144. The 40 sliding-window rings take a fixed 0.7 GB, and the 8 batch slots for
concurrent requests (`QZ_INK_SLOTS`) 1.3 GB more; the slots are allocated after the
load from what is left, fewer when it runs short. The DSpark drafter's weights are
split over both cards. At the default context: 23.6 GB per card, with DSpark
24.1 GB on card 0 and 23.9 GB on card 1. The vision encoder adds up
to 1.8 GB on card 0. The prefix cache takes
about 0.1 GB of pinned host RAM.

**Qwen4-35B-A3B**, per card: 19.1 GB of weights, 1.9 GB of state and buffers,
and the KV cache with the indexer keys: 0.35 GB at 16384, about 4.6 GB at 262144
(25.6 GB per card in all, the default). The token embedding and
the engram table are one copy in pinned host RAM, 22.3 GB, and the prefix
checkpoints 0.4 GB more. The start refuses when the pinned total is over 90 % of
the available host memory. With `--mmproj` the ledger adds the projector's file
size plus 1 GB per card, so a 262,144-token start may need a smaller context.

**NemoChonk-Nano-95B-A7B**, per card: 26.4 GB of weights (27.3 GB with the MTP
block, the default), the K/V and indexer keys of the 8 attention layers (and the
MTP block's), and one
workspace that the prefill stages and decode share: 0.54 GB with 2,048-row prefill
chunks, 1.07 GB with 4,096 (`QZ_M5_CHUNK`). The two cards hold the same
amounts. K/V rows alternate between the two cards by position and the indexer keys
are on both: 6,144 bytes per position per card without MTP, 6,912 with it (4,096 and 4,608 on
four cards), so
5.6 GB at the default 805,888 positions (6.4 GB at 1,048,576 without MTP). The
token embedding (0.86 GB, Q8_0) is one copy in pinned host RAM for both cards, and the prefix checkpoints take about 0.14 GB per card more. The
start computes the largest context that fits (the full 1,048,576 positions
without MTP, 867,328 with it on 32 GB cards, 787,456 with 4,096-row chunks) and refuses a larger `--max-ctx`.

With four cards each card holds about a quarter of the weights (Qwen 8.3 GB,
Inkling 7.4 GB) plus its own share of the KV cache and the buffers, which do not
shrink: about 1.8 GB per card.

Without P2P none of the above changes, but the exchange takes a stretch of
pinned host RAM: a few MB for the exchange itself, a few hundred MB once
prefill has run (the bulk copies are staged through it), and about 0.3 GB more
with `--mmproj` on Qwen.

## Build

- `make` builds `build/bin/libquartz.so` with `hipcc`; `make tp4` builds the
  4-card library into `build/tp4`. A library runs one card count only. rocBLAS serves the
  vision encoders and Qwen4's prefill indexer. These builds use no cmake, no submodule and no llama.cpp tree.
- `make mtmd` builds `build/mtmd/quartz-mtmd`, an optional CPU image encoder for NemoChonk. It
  serves when the encoder on the cards cannot take the projector or when you set
  `QZ_IMG_CPU=1`. The build fetches one pinned llama.cpp commit into `build/llama.cpp` (or takes
  a checkout of it: `make mtmd LLAMA_CPP=<dir>`) and needs cmake and a C++ compiler, no ROCm.
- Use `make -j"$(nproc)"` or `make -j"$(nproc)" tp4` to compile source files in
  parallel. Each build directory caches its own objects, and editing a header
  rebuilds the objects that include it.
- `hipcc` comes from `PATH`, else `$(ROCM_PATH)/bin/hipcc` (`ROCM_PATH`
  defaults to `/opt/rocm`). With only a versioned install and no `hipcc` on
  `PATH`, point the build at it: `make ROCM_PATH=/opt/rocm-<version>`. At run time
  `libamdhip64` and `librocblas` must resolve through the system loader.

## Models

See the [model matrix](adding-a-model.md#supported-architectures) for supported GGUF files.
Use Q8_0 target and draft files and F16 projectors. Qwen4 checks its split GGUF tensor
shapes and types, including the BF16 indexer and Q8_0 engram table. Inkling also checks
each tensor's shape and type. Qwen3.8's loader rejects tensors it cannot slice.

- Qwen3.8: the target must have the MTP block. Decode drafts with MTP or DSpine;
  the plain token-by-token path (`QZ_PLAIN=1`) is a reference for A/B tests.
- Qwen3.8: the DSpine draft must come from the same base model; it reads the
  target's embeddings.
- Qwen3.8: images are resized to 8..4096 tokens and decode on MTP.
- Qwen4: pass the first file of the split GGUF; the loader opens the second
  (the engram table) next to it. Decode drafts with MTP unless `QZ_QWEN4_MTP=0`,
  or with DFlash2 when `--drafter` is passed. The default `--max-ctx` is 262,144
  (the engine supports up to 1M as VRAM allows). Images use the qwen3vl_merger mmproj
  (the same encoder as Qwen3.8's), resized to 8..4096 tokens, and need the
  batched prefill (`QWEN4_PREFILL=0` refuses `--mmproj`).
- Inkling: `general.architecture` must be `inkling2_loop` and the tensors must
  match [inkling2.md](inkling2.md); both are checked at load. Without a
  drafter, decode runs one token per step. The DSpark draft reads the target's
  embeddings and features, so it must match the target.
- Inkling: images keep their size, padded to a multiple of 40 px, and are
  scaled down only above 4096 tokens.
- NemoChonk encodes images on two or four cards. The projector (`mmproj-F16.gguf`) stays in 3.3 GB of pinned
  host RAM and its layers pass one by one through the memory that prompts use, so it takes no
  VRAM of its own. On two cards, encoding takes 0.5 s for 431 tokens, 1.0 s for 747, 1.4 s for 987,
  2.3 s for 1,484 and 6.9 s for 3,079. A running answer pauses for that time. With `QZ_IMG_CPU=1`
  (after `make mtmd`) a CPU process encodes the first two sizes in 7 s and 14 s on a 12-core
  Threadripper 5945WX without pausing the running answer. On the cards, images keep their size
  up to 1540 pixels on the longest side when the prompt workspace permits. The CPU default
  is 1,000 tokens. Use `QZ_IMG_MAX_TOKENS` to set a different limit. The chat template accepts
  images in user messages only.

## Licensing

quartz is MIT licensed ([LICENSE](../LICENSE)). `third_party/llama-unicode` is
MIT with its notice kept; `third_party/stb/stb_image.h` is public domain.
