# Adding a model

quartz runs one model per process. Each architecture has its own engine written
for that model on two MI50s: a persistent decode kernel, a batched prefill and
the speculative decoding that fits the model. There is no generic graph. The
architectures share the plumbing around the engine, so a new model adds a
directory and a few table entries and leaves the others alone.

## Supported architectures

| `general.architecture` | Directory | Model | Features |
|---|---|---|---|
| `qwen35` | `quartz/arch/qwen35/` | Qwen3.8-27B Q8_0 or a fine-tune, with the nextn block | TP2 (TP4 with `make tp4`), MTP and DSpine, prefix cache, `qwen3vl` images |
| `inkling2_loop` | `quartz/arch/inkling2/` | Inkling-2-Mini Q8_0 | TP2 (TP4 with `make tp4`), DSpark, prefix cache, `inkling2v` images |
| `qwen4exp` | `quartz/arch/qwen4/` | Qwen4-35B-A3B Q8_0 (unsloth, model + engram table as a 2-file split GGUF) | TP2 serving, greedy and seeded sampling, QSA in prefill and decode (up to 1M context as VRAM allows, default 262,144), prefix cache, MTP speculative decode (2-row verify, on by default; `QZ_QWEN4_MTP=0` off, `=3` 3 rows, experimental), DFlash2 speculative decode (`--drafter`, up to 8-row verify), `qwen3vl` images (`--mmproj`), continuous batching of up to 8 requests |
| `nemochonk` | `quartz/arch/mistral5/` | NemoChonk-Nano-95B-A7B-Preview (Mistral 5), Q8_0 dense + MXFP4 experts with the MTP block (sh0wie GGUF) | TP2 serving (TP4 with `make tp4`, checked on virtual cards only), greedy and seeded sampling, sparse MQA with the indexer (default context 805,888 with MTP, 1,048,576 without; up to 867,328 / 1,048,576), prefix cache and sequence store, MTP speculative decode (2-row verify, on by default; `QZ_M5_MTP=0` off), `[THINK]` reasoning and `[TOOL_CALLS]` tools, `pixtral` images on two or four cards. No batching yet |

## Layout

| Path | What | Changed per arch |
|---|---|---|
| `quartz/capi.h`, `quartz/capi.cpp` | The C API. `qz_create` reads `general.architecture` and calls the arch's create function from `qz_archs[]` | one table entry |
| `quartz/arch.h` | `qz_ctx`, the interface an arch implements, and `qz_create_opts` | one create declaration |
| `quartz/arch/<arch>/` | The arch: engine, kernels, prefill, TP split, drafter, memory check, `qz_ctx` subclass | the arch only |
| `quartz/core/` | Host code with no arch knowledge: `devices.h` (pair selection), `cards.h` (peer access, exchange buffers, residency check), `link.h` (the two link modes), `sampler.h` (host sampling), `prefix_cache.h` (snapshot slots, chunked prefill driver), `sched.h` (the FIFO request queue, a solo request's stop for a joiner, batches; an arch opts in with `supports_yield()`, `max_batch()`, `batchable()` and `decode_batch()` on `qz_ctx`; `keyed_sampling()` keeps a request's seed across its stops), `seq_store.h` (parked sequences: VRAM pages and host pool; the arch supplies its state copies), `batch.h` (the batch slice's driver: enter, rounds, leave; the arch supplies its slots and the round) | — |
| `quartz/kernels/` | Device building blocks templated on the arch's widths: `dev.h` (address hints, int8 dot, DPP, wave sums, Q8 rounding), `gemv.h`, `xchg.h` (inbox exchange), `pf_gemm.h` (prefill GEMM and quant), `topk.h` | — |
| `quartz/loader.{h,cpp}`, `quartz/gguf.h`, `quartz/gguf_lite.h`, `quartz/repack.h` | GGUF reading and the Q8_0 repack; the arch supplies the TP slice callback | — |
| `quartz/mem.h`, `quartz/preflight.h` | Per-card memory ledger; the link check before the load | — |
| `quartz/tokapi.cpp` | Byte-level BPE. `TOK_PRES[]` maps `tokenizer.ggml.pre` to its regexes, or to its own splitter | one row per new pre-tokenizer |
| `quartz/vision/` | Image encoders, one namespace per `clip.projector_type`; `common.h` and `resize.h` are shared. `mtmd_client.h` runs an encoder on the CPU instead, in a separate process (`helpers/mtmd`) | one encoder per projector |
| `quartz/server/quartz_server.py` | The OpenAI server, arch-neutral | — |
| `quartz/server/dialects.py` | Per-arch chat dialect: reasoning, content and tool-call parsing | one class per arch |

## Steps

1. **Directory and namespace.** Create `quartz/arch/<arch>/` with a prelude
   header (see `qwen35/qwen35_prelude.h`) that includes every system and shared
   header at global scope. Each `.cpp` of the arch includes the prelude, opens
   `namespace <ns> {`, then includes the arch's own headers. Shared headers
   are never included inside the namespace. Two arches can then both define
   `qz_engine`, `qz_cycle` and so on in one `libquartz.so`. Non-template
   `__global__` kernels in `quartz/kernels/` are `static` for the same reason.
2. **`qz_ctx`.** Derive from `qz_ctx` and implement `info`, `max_ctx`,
   `generate` and `abort`; the vision calls are optional. `info` fills every
   field of `qz_model_info`: `arch` (the GGUF string), `name`, `n_vocab`,
   `max_ctx`, `img_pad` (the image placeholder id, or -1), `vision` and `dspine`.
   `generate` follows the contract block in `quartz/capi.h`: it writes `*out` on
   every return, returns -1 exactly when `stop` is -1 (stops 0, 1, 2 and 3 return
   0), runs the argument checks first, in the listed order and before it touches
   a cache or the engine state, and keeps a drafter switch inside the call
   (`stop` 4).
3. **Register.** Declare `qz_ctx * qz_<arch>_create(const char *, const qz_create_opts &)`
   in `quartz/arch.h`, define it outside the namespace as a forwarder, and add
   it to `qz_archs[]` in `quartz/capi.cpp`. The Makefile picks up
   `quartz/arch/*/*.cpp` and `*.h`.
4. **Weights.** Load with `qz_loader` and a `slice` callback for the arch's TP
   split (`qwen35_tp.h`, `ink2_tp.h`), and read the hparams with
   `qz_gguf::u32`, `f32`, `flag` and `ints` (`qwen35_hparams.cpp`). Checking the
   tensors is the arch's own: `ink2_hparams.h` runs `qz_gguf::shape(name,
   {ne0, ne1, ...}, type)` (ggml order) over every tensor and refuses a file
   with a tensor it does not know, while Qwen checks no tensor, so there a
   wrong quantisation is caught only where the loader has to slice one
   (`cannot slice <name> (type)`).
5. **Memory check.** Estimate the per-card need from the GGUF and the context
   before the load, and refuse with the largest `--max-ctx` that fits (see
   `qwen35_preflight.h`). Call `qz_link_check()` after it.
6. **Prefix cache.** Name the arch's fixed-size state as `qz_blob`s (a live
   buffer and a mid-chunk staging buffer per card). Call `qz_pcache::prefill`
   with the message-boundary token and the hooks: `reset` (fresh state),
   `restored` (what else to clear after a restore), `chunk` (prefill rows
   `a .. b-1`, stage at `mid`), `sync`, and optionally `valid` (reject a
   snapshot). Positional K/V is never copied: rows below a restored position
   are still valid. A ring-buffer KV (sliding window) must be a blob, or
   `valid` must reject snapshots whose rows the ring has overwritten.
7. **Tokenizer.** For a new `tokenizer.ggml.pre`, add a `TOK_PRES[]` row: its
   regex list, copied from llama.cpp's `llama-vocab.cpp`, and the `no_bos` and
   `gpt4o` flags. A lookahead regex that `std::regex` would recurse on needs an
   iterative splitter of its own, the way `gpt4o_split()` is written. Check it
   against llama.cpp's `test-tokenizer-0` on a mixed-script text: the ids must
   match.
8. **Server dialect.** Add a `Dialect` subclass to `quartz/server/dialects.py`
   and register it in `DIALECTS` under the GGUF arch string. Set
   `special_pieces = True` when the model's structure tokens are CONTROL
   tokens, which otherwise decode to nothing.
9. **Docs.** Add a row to the table above, the model to the README, and its
   files and memory to `docs/requirements.md`.

## Validation

- **New arch.** Compare greedy tokens and per-layer hidden states with
  llama.cpp on the same GGUF. The first divergences should come only at
  near-tied logits.
- **Shared code.** A change must leave every arch bit-identical:
  - The device ISA of every kernel TU is unchanged: `hipcc --cuda-device-only -S`,
    compared per function after normalising labels, comments and name prefixes.
  - A token A/B of the two `libquartz.so` builds gives identical output:
    greedy and seeded sampling, each drafter, short and long prompts, and a
    repeated prompt for the prefix cache, comparing cached row counts too.
