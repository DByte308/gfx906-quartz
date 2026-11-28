# Configuration

Every flag and environment variable, with its default.

## Build

| Variable | Default | Effect |
|---|---|---|
| `BIN` | `build/bin` | Output directory |
| `ROCM_PATH` | `/opt/rocm` | Where to look for `hipcc` when it is not on `PATH` |
| `HIPCC` | `hipcc` from `PATH` | Compiler |

`make tp4` builds the 4-card library into `build/tp4` (the arch code with `-DQZ_NC=4`).

## Server

| Flag | Default | Effect |
|---|---|---|
| `--model` | required | Target GGUF |
| `--dspine` | unset | Draft GGUF: DSpine for Qwen, DSpark for Inkling |
| `--mmproj` | unset | Vision projector (`qwen3vl_merger` for Qwen, `inkling2v` for Inkling); enables image input |
| `--lib` | `build/bin/libquartz.so` | Engine library; with `--tp 4`, `build/tp4/libquartz.so` |
| `--tp` | `2` (or `QZ_TP`) | Cards in tensor parallel: `2`, or `4` (experimental; needs `make tp4` and P2P on every pair, no `--mmproj`) |
| `--host`, `--port` | `127.0.0.1`, `8090` | Bind address; no authentication |
| `--max-ctx` | `262144` | Context length, at least 1024. Memory per context is in [requirements](requirements.md#memory) |
| `--slot-t` | `0` | Qwen MTP rows per round: 3, 4, or 0 for adaptive |
| `--slack` | `1` | Qwen adaptive depth slack |
| `--temp` | `1.0` | Default temperature; 0 is greedy |
| `--top-k`, `--top-p`, `--min-p` | `20`, `0.95`, `0` | Default sampling; top-k 1..64 |
| `--reasoning-effort` | `medium` | Default reasoning effort: `xhigh`, `medium`, `low`, `none` (thinking off: the answer opens directly), or `template` for the template's own default |
| `--progress` | `0` | Log decode progress every N seconds |

## Environment

| Variable | Default | Effect |
|---|---|---|
| `QZ_DEVICES` | `0,1` | The cards to use, as HIP ordinals: two, or four with `QZ_TP=4` (`0,1,2,3`). On a machine with other GPUs the server first hides the non-gfx906 cards, so ordinals count gfx906 cards only |
| `QZ_TP` | `2` | Card count, `2` or `4`; the library must be built for it (`make tp4` for 4). The server's `--tp` sets it |
| `QZ_VIRT` | `1` | Testing: `2` runs two cards per GPU, each on alternate CUs (CU-masked streams), so `QZ_TP=4` runs on two GPUs. Correct, not fast. Needs P2P |
| `QZ_LINK` | `auto` | How the two cards reach each other (four cards: P2P only): `auto` takes a peer pair when there is one and pinned host memory otherwise; `p2p` refuses unless the pair has peer access; `host` forces host memory and never enables peer access. Same kernels and same greedy output either way, slower over host memory |
| `QZ_NO_PREFLIGHT` | unset | Load even when the memory check says the context does not fit. Checked for presence: any value, `0` included, is on |
| `QZ_EMB_VRAM` | unset | Qwen: set, the token embedding and the DSpine codebook are kept on every card (any value, `0` included). Unset, they are one copy in pinned host memory that the cards read over PCIe (a few rows per step), which saves 1.6 GB per card |
| `QZ_TRACE` | unset | Directory for one JSON file per request, read with `quartz/server/quartz_trace.py` |
| `QZ_SW_LOG` | unset | Anything but `0` logs one `sw_seg:` line per drafter segment while the switch is on: drafter, first position, tokens, rounds, ms, tok/s and why the segment ended. Both models |
| `QZ_ROUND_LOG` | unset | Path of a JSONL file: a line per request, per decode round (drafter, rows, accepted, ms, tokens) and per answer end, for requests that run through the batched prefill (`quartz/core/round_log.h`). Nothing is written while it is unset |
| `QZ_NO_SWITCH` | unset | Set to any value but `0`, it keeps the drafter for the whole answer (unset, empty and `0` leave the switch on). By default, with `--dspine`, Qwen switches between DSpine and MTP by its trigger table (`QZ_SW_TRIGGERS`), and Inkling between DSpark rounds and single steps on measured speed |
| `QZ_PLAIN` | unset | Qwen: set to any value but `0`, decode runs plain autoregressive (one target forward per token via `qz_cycle<1>`, no MTP head and no DSpine draft/verify) for the whole answer; with `--dspine`, still keeps DSpine's feature context rings filled |
| `QZ_SW_TRIGGERS` | on | Qwen: `0` turns the trigger table off. On, decode starts on MTP and moves to DSpine when the emitted text ends with an `open` string from `quartz/arch/qwen35/qwen35_triggers.h` (a written file, an edit, a fenced code block); DSpine then stays while its tok/s over `QZ_SW_WIN` tokens is at least `QZ_SW_MARGIN` times MTP's last measured rate, and goes back to MTP at once on the entry's `close` string (an empty close leaves it to the rate). Edit that file and rebuild to add or remove triggers |
| `QZ_SW_DSPROBE` | `1024` | Qwen, with the triggers: MTP tokens before a blind DSpine probe outside them; doubled up to 8192 each time DSpine is left by rate within 4 windows, reset after a longer DSpine stretch. `0`: no blind probes |
| `QZ_SW_PRIMARY` | `mtp` | Qwen, with `QZ_SW_TRIGGERS=0`: the drafter the rate rule starts on and returns to, `mtp` or `dspine` |
| `QZ_SW_MARGIN`, `QZ_SW_PROBE`, `QZ_SW_WIN` | Qwen: `0.95`, `384`, `128`; Inkling: `0.82`, `64`, `24` | Qwen, with `QZ_SW_TRIGGERS=0`: leave the primary drafter when its tok/s over the last `win` tokens drops below `margin` times the other's (the last measured, kept across requests; before any, the other is run once to measure it). Back to the primary after `probe` tokens, doubled up to 2048 when it is left again soon after | Inkling: leave DSpark when its tok/s over `win` tokens drops below `margin` times the single step's (timed at the start and whenever the context has moved 2048 positions); back after `probe` single steps, same back-off |
| `QZ_DS_ROWS` | unset | Inkling: `2`..`8` fixes the DSpark round's rows, the anchor and its drafts. Unset, each round picks its width from the recent acceptance and the measured round times |
| `QZ_IMG_MIN_TOKENS`, `QZ_IMG_MAX_TOKENS` | `8`, `4096` | Fewest and most tokens an image resizes to; each token takes a context row. Inkling reads only the maximum |
| `QZ_START_RETRIES` | `3` | Start attempts when the server crashes or hangs before it is ready; `0` runs without the supervisor. A peer check that hangs is its own case: one restart with `QZ_LINK=host`, in the default mode only |
| `QZ_RUN_RESTARTS` | `5` | Restarts after the server dies once it is ready: a device error ends the process. Each wait is 5 s, doubled per consecutive quick death up to 60 s; a run of 10 minutes clears the count. `0` never restarts |
| `QZ_START_TIMEOUT` | `180` | Seconds to wait for each start attempt |

The server sets `QZ_DSPINE` and `QZ_MMPROJ` from `--dspine` and `--mmproj`, and
`HSA_FORCE_FINE_GRAIN_PCIE=1` and `GPU_MAX_HW_QUEUES=8` unless they are set. The
host link does not depend on them (its mailboxes ask for coherent pinned memory
themselves); they are kept for the peer link.

## Log

One line per finished request:

```
17:44:55 1402 tok 103.5 t/s 5.90/rnd dspine | prompt 28055, 26324 cached, 3.4 s
```

Output tokens, decode speed, tokens per round, decode mode (`mtp`, `dspine`, or
`plain` for Qwen, `plain` or `dspark` for Inkling), prompt tokens, tokens taken from the
prefix cache, prefill time, and the finish reason when it is not `stop`.

On a machine with GPUs other than gfx906, a `devices:` line at start names the
gfx906 cards the server kept.
