# Configuration

Every flag and environment variable, with its default.

## Build

| Variable | Default | Effect |
|---|---|---|
| `BIN` | `build/bin` | Output directory |
| `ROCM_PATH` | `/opt/rocm` | Where to look for `hipcc` when it is not on `PATH` |
| `HIPCC` | `hipcc` from `PATH` | Compiler |

`make tp4` builds the 4-card library into `build/tp4` (the arch code with `-DQZ_NC=4`).
`make tp4 XCHECK=1` builds the 4-card fan-out check into `build/tp4chk` ([testing](testing.md#four-cards-on-two-gpus)).
`make kvq8` (and `make tp4-kvq8`) builds Qwen4 with a Q8_0 attention KV cache into `build/kvq8`
(`build/tp4-kvq8`), started with `--lib build/kvq8/libquartz.so`: each K and V row as 256 int8
values with a f16 scale per 32 (272 bytes against 512 in f16), so about 47% less KV memory on
the cards and in the host prefix store, and a longer context in the same VRAM. Prefill attention
also rounds Q to int8 for `v_dot4`. Greedy output differs from the f16 build; the decode paths
stay bit-equal to each other. A build rather than a switch so the f16 build's kernels carry no Q8 code.

## Server

| Flag | Default | Effect |
|---|---|---|
| `--model` | required | Target GGUF |
| `--drafter` | unset | Draft GGUF: DSpine for Qwen3.8, DSpark for Inkling, DFlash2 for Qwen4 (`--dspine` is an alias) |
| `--check-drafter` | off | Validate the Qwen4 target and DFlash2 draft GGUF from `--model` and `--drafter`, then exit before GPU setup. Exit code 0 means the files passed preflight. |
| `--mmproj` | unset | Vision projector (`qwen3vl_merger` for Qwen, `inkling2v` for Inkling, `pixtral` for NemoChonk); enables image input |
| `--lib` | `build/bin/libquartz.so` | Engine library; with `--tp 4`, `build/tp4/libquartz.so` |
| `--tp` | `2` (or `QZ_TP`) | Cards in tensor parallel: `2`, or `4` (experimental; needs `make tp4` and P2P on every pair). Only NemoChonk supports `--mmproj` on four cards. Qwen4 runs 4 cards as two TP2 pairs in a pipeline (cards 0,1 layers 0-19, cards 2,3 layers 20-39 + head + MTP), plain or MTP only (no `--drafter`); not yet validated on four physical GPUs |
| `--host`, `--port` | `127.0.0.1`, `8090` | Bind address; with a key set (`QZ_API_KEY_FILE` below) every endpoint but `/health` asks for it |
| `--max-ctx` | `262144` (NemoChonk: `805888`, or `1048576` without MTP, less if it does not fit) | Context length, at least 1024. Memory per context is in [requirements](requirements.md#memory) |
| `--temp` | `1.0` (Inkling: `0.6`) | Default temperature; 0 is greedy |
| `--top-k`, `--top-p`, `--min-p` | `20`, `0.95` (Inkling: `1.0`), `0` | Default sampling; top-k 1..64 |
| `--reasoning-effort` | `medium` | Default reasoning effort: `max`, `xhigh`, `high`, `medium`, `low`, `none` (thinking off: the answer opens directly; NemoChonk: `low`), or `template` for the template's own default |
| `--default-max-tokens` | `4096` | Default chat output token cap when a request omits `max_tokens` and `max_completion_tokens` (or sets them to `null`), at least 1 |
| `--thinking-budget`, `--reasoning-budget` | `-1` | Default max thinking tokens before closing thinking and continuing the answer (`-1` disables; overridable per request with `thinking_budget_tokens` or `reasoning_budget`) |
| `--progress` | `0` | Log decode progress every N seconds |

## Environment

Every variable reads the same way: unset or empty is the default, and an on/off
variable is on for any value but `0`.

| Variable | Default | Effect |
|---|---|---|
| `QZ_API_KEY_FILE` | unset | Path of a file holding one access key (`chmod 600`). Once a key is set, every endpoint but `/health` and `/v1/health` answers 401 unless the request carries `Authorization: Bearer <key>` (or `X-API-Key`). The file is the shape a key on a shared machine should take: it can be readable by no one else, while an environment is readable through `/proc` by whoever can read the process |
| `QZ_API_KEY` | unset | The key itself, for a test; `QZ_API_KEY_FILE` wins when both are set. Neither set: the server answers unauthenticated, as it always did, and the start-up line says `no key` |
| `QZ_FORCE_GREEDY` | off | The server decodes every request greedily, ignoring its sampling fields (for A/B runs of clients that always sample) |
| `QZ_DEVICES` | `0,1` | The cards to use, as HIP ordinals: two, or four with `QZ_TP=4` (`0,1,2,3`). On a machine with other GPUs the server first hides the non-gfx906 cards, so ordinals count gfx906 cards only |
| `QZ_TP` | `2` | Card count, `2` or `4`; the library must be built for it (`make tp4` for 4). The server's `--tp` sets it |
| `QZ_LINK` | `auto` | How the two cards reach each other (four cards: P2P only): `auto` takes a peer pair when there is one and pinned host memory otherwise; `p2p` refuses unless the pair has peer access; `host` forces host memory and never enables peer access. Same kernels and same greedy output either way, slower over host memory |
| `QZ_NO_PREFLIGHT` | off | Load even when the memory check says the context does not fit |
| `QZ_NO_GRAPHS` | off | Keep the drafter (Qwen DSpine / Inkling DSpark) on direct launches even when the graph check passed and the link is p2p; the captured round's fallback path |
| `QZ_EMB_VRAM` | off | Qwen: keep the token embedding and the DSpine codebook on every card. Off, they are one copy in pinned host memory that the cards read over PCIe (a few rows per step), which saves 1.6 GB per card |
| `QZ_QWEN4_MTP` | on | Qwen4: decode with the model's own MTP head when no `--drafter` is given, drafting one token per round and verifying it with the next in one pass. `0` decodes one token per step. Greedy output equals plain decoding. `QZ_PLAIN=1` also turns it off. Prompt lookup (`QZ_QWEN4_PL`) adds wider rounds |
| `QZ_QWEN4_PL` | `8` | Qwen4 MTP decode (alone and in the switch's MTP stretches): when the last tokens repeat earlier context, propose the continuation found there as up to `QZ_QWEN4_PL` - 1 drafts, verified in one round (`3`, `4` or `8` rows; `4` max with 4 cards). Greedy output is unchanged; a sampled request keeps a lookup draft when it equals the row's keyed pick (`QZ_Q4_KEYED`; with `0`, the drafts are point-mass proposals), so the output keeps the sampler's distribution. `0` off |
| `QZ_QWEN4_DFLASH2` | on | Qwen4: `0` ignores `--drafter` (the drafter is not loaded) and decodes with MTP, for A/B runs against the same server command |
| `QZ_QWEN4_DFLASH2_T` | `8` | Qwen4 with a DFlash2 `--drafter`: the widest verify (`2`, `4`, or `8` rows including the anchor). With `QZ_QWEN4_DFLASH2_DYN` on (default) each round picks T in {2, 3, 4, 8} up to it from the drafter's confidences and the measured round times; `0` always verifies at the widest T. Passing `--drafter` enables DFlash2 automatically unless `QZ_PLAIN=1`. Supports both bit-exact greedy decode and lossless speculative sampling (`temp`, `top_k`, `top_p`, `min_p`). |
| `QZ_QWEN4_SWITCH` | on | Qwen4 with a DFlash2 `--drafter`: dynamic MTP $\leftrightarrow$ DFlash2 switch (`0` or `QZ_NO_SWITCH=1` keeps DFlash2 for the whole answer). Starts in MTP, promotes to DFlash2 after `QZ_Q4SW_PROMOTE` (`2`) consecutive full-accept MTP rounds, and demotes back to MTP when DFlash2's sliding-window rate (`QZ_Q4SW_WIN` = `32` tokens, after `QZ_Q4SW_MIN_RNDS` = `3` rounds) drops below `QZ_Q4SW_MARGIN` (`0.95`) times MTP's reference speed (judged only once the stretch holds `QZ_Q4SW_WIN` tokens), with exponential relapse backoff (`QZ_Q4SW_COOLDOWN` = `4` up to `QZ_Q4SW_COOLDOWN_CAP` = `128` rounds; a stretch that exits within 2 x `QZ_Q4SW_WIN` tokens doubles it). |
| `QZ_Q4SW_MIN_CTX` | `128` | Qwen4 with a DFlash2 `--drafter`: a request that continues alone after a batch (or after a store restore) decodes on MTP until the drafter's context holds this many rows again, then returns to DFlash2 |
| `QZ_NO_SWITCH` | off | Keep the drafter for the whole answer. Without it, with `--drafter`, Qwen switches between DSpine and MTP by its trigger table, and Inkling between DSpark rounds and single steps on measured speed (below) |
| `QZ_SW_MARGIN`, `QZ_SW_WIN` | Qwen: `0.95`, `128`; Inkling: `0.82`, `24` | The speed rule. Qwen: DSpine leaves when its tok/s over the last `win` tokens drops below `margin` times MTP's last measured rate (kept across requests). Inkling: DSpark leaves when its tok/s over `win` tokens drops below `margin` times the single step's (timed at the start and whenever the context has moved 2048 positions) |
| `QZ_SW_DSPROBE` | `1024` | Qwen: MTP tokens before a blind DSpine probe outside the triggers; doubled up to 8192 each time DSpine is left by rate within 4 windows, reset after a longer DSpine stretch. `0`: no blind probes |
| `QZ_SW_PROBE` | `64` | Inkling: single steps before DSpark is tried again, doubled up to 2048 when it is left again soon after |
| `QZ_IMG_CACHE` | `128` | Encoded images the engine keeps (least recently used out), and so the most images one request can carry. Host memory: 4 x hidden bytes per image token, 8 KB on Qwen4 (about 11 MB for a 1,365-token screenshot, 32 MB for a 4,096-token image) |
| `QZ_IMG_MIN_TOKENS`, `QZ_IMG_MAX_TOKENS` | `8`, `4096` | Fewest and most tokens an image resizes to; each token takes a context row. Inkling reads only the maximum. NemoChonk too; its default is the projector's full size on the cards (3,025 plus a break per line of patches) and `1000` on the CPU |
| `QZ_IMG_CPU` | off | NemoChonk: `1` encodes images in a CPU process instead of on the cards. Needs `make mtmd` |
| `QZ_IMG_THREADS` | half the hardware threads | NemoChonk: threads of the CPU image encoder |
| `QZ_MTMD` | `../mtmd/quartz-mtmd` from the library | NemoChonk: path of the CPU image encoder |
| `QZ_START_RETRIES` | `3` | Start attempts when the server crashes or hangs before it is ready; `0` runs without the supervisor. A peer check that hangs is its own case: one restart with `QZ_LINK=host`, in the default mode only |
| `QZ_RUN_RESTARTS` | `5` | Restarts after the server dies once it is ready: a device error ends the process. Each wait is 5 s, doubled per consecutive quick death up to 60 s; a run of 10 minutes clears the count. `0` never restarts |
| `QZ_START_TIMEOUT` | `180` | Seconds to wait for each start attempt |
| `QZ_KEEP_PAGECACHE` | off | Keep the weights file in the page cache. Off, the loader drops it every 2 GB as it streams, so the load does not fill the cache; a full cache makes the kernel reclaim and migrate pages later, which stalls decode for 100+ ms at a time ([troubleshooting](troubleshooting.md#while-running)). Card 1 then reads the file from disk again |

Qwen's switch starts each answer on MTP and moves to DSpine when the emitted text
ends with an `open` string of `quartz/arch/qwen35/qwen35_triggers.h` (a written file,
an edit, a fenced code block). DSpine stays while the speed rule holds and goes back
to MTP at once on the entry's `close` string (an empty close leaves it to the rate).
Edit that file and rebuild to add or remove triggers.

### Sessions and concurrent requests

The three models keep several conversations on the cards at once and serve concurrent
requests by continuous batching ([concurrent serving](concurrent-serving.md)).

| Variable | Default | Effect |
|---|---|---|
| `QZ_QWEN4_PREFIX` | on | Store up to six Qwen4 recurrent-state checkpoints in pinned host memory and reuse the matching KV and QSA rows already on the cards. `0` disables the cache for A/B tests |
| `QZ_KV_STORE` | on | The sequence store. A sequence another prompt is about to overwrite parks its KV pages and recurrent state, and comes back when a later prompt extends it. `0` keeps one resident sequence (the prefix cache alone) and turns off batched decode |
| `QZ_PROMPT_REUSE` | on | Server: a chat prompt whose text extends a recent turn (its prompt and the answer the model generated) keeps that turn's token ids up to the last control token both share, and tokenizes only the rest. A sampled answer sometimes splits a word into other tokens than the tokenizer would (`od`+`emode` for `odem`+`ode`); re-tokenized, the next turn left the stored sequence inside the answer and, past the store's restore points, prefilled again from row 0. `0` re-tokenizes every prompt whole |
| `QZ_KV_POOL` | `1` | Parked sequences keep their KV pages in VRAM (a refcounted page pool) until the space is needed. `0` moves every parked sequence to host memory and turns off batched decode |
| `QZ_KV_HOST_GB` | `16` | Host memory for sequences paged out of VRAM; when it is full, stored entries are dropped to make room. `0` turns the sequence store off |
| `QZ_SCHED_BATCH` | `1` | Continuous batching: requests that are decoding share one verify round (Qwen 2-3, Inkling up to 8 requests in rounds of up to `QZ_INK_WMAX` rows, Qwen4 up to 8 requests, each drafting with DFlash2 in wide rounds of up to 24 rows when the drafter is loaded), and a new request joins a running batch between its rounds. `0` turns batching off: requests run one at a time, FIFO |
| `QZ_Q4_KEYED` | on | Qwen4 sampling keyed by position: the token at index i is the Gumbel-max pick over the sampler chain's candidates, with noise hashed from (seed, i, token), so a seeded request gives the same tokens solo, in any batch, with any drafts and after a yield (the same distribution as before). MTP and DFlash2 drafts are picked with the same noise and accepted when they equal the pick. Solo sampled decode ~2-8% slower than with `0` (the RNG sampler and speculative sampling, whose tokens depend on the schedule) |
| `QZ_Q4_PF_WIDE` | `32` | Qwen4 with the 8-row verifier (the drafter): a prompt chunk of 2 to this many text rows (a follow-up turn, a tool result, the tail after a cache hit) runs as verify rounds of 8 / 4 / 3 / 2 rows, every row committed, instead of the prefill kernels. The rule reads only the chunk's length, so solo, batch joiners and resumes compute it the same way. 2x MI50, pos 4116: 8 rows 16 ms against 81, 16 rows 30 against 85, 32 rows 59 against 90 (48 rows: 87 against 94, but 90 against 67 at pos 276). Outputs of prompts with such chunks differ from the prefill kernels' (other GEMMs and attention); `0` turns it off |
| `QZ_Q4_PF_SUB` | `1024` | Qwen4: a request entering a running batch prefills in pieces of this many rows (a multiple of 64) while another stream decodes, with one batch round before each piece, so the running streams wait one piece at a time instead of the whole prompt. Smaller: smoother decode for the others, slower prefill for the joiner (8k-token joiner: 512 = 0.3 s largest gap, 1.55x the prefill time; 1024 = 0.45 s, 1.25x; 2048 = 0.8 s, 1.1x) |
| `QZ_Q35_PF_SUB` | `1024` | Qwen3.8: the same for a request entering a running batch. Its prefill runs about 700 t/s, so a 1024-row piece is about 1.3 s between the running streams' rounds; `256` makes it 0.44 s at about 1.3x the prefill time |
| `QZ_INK_PF_SUB` | `1024` | Inkling: the same for a request entering a running batch |
| `QZ_Q35_GHOST` | `1` | Qwen3.8: a lone stream decodes during a joiner's prefill through the 2-stream verify with a ghost copy of itself (its outputs dropped). `0`: it waits for the prefill |
| `QZ_INK_SLOTS` | `8` | Inkling: batch slots allocated at start (2048-row SWA rings, 160 MB per slot and card), the most requests one batch takes; the start-up memory check counts them. `0` or `1`: no batching, and that memory left to the context |
| `QZ_M5_MTP` | on (when the GGUF has `blk.40`) | NemoChonk: the MTP block drafts one token per round and the target verifies it in one 2-row pass; greedy output is bit-identical to `0`, sampled output keeps the sampler's distribution. `0` turns it off, which frees the MTP weights and cache: default context 1,048,576 instead of 805,888 |
| `QZ_M5_CHUNK` | `auto` | NemoChonk: prompt rows per prefill step. `4096` prefills 3-5% faster on prompts over 2,048 tokens and takes 0.5 GB more VRAM per card, about 80,000 tokens of context. `auto` uses it only when the requested (or default) context still fits, otherwise `2048`; the choice and both context limits are printed at startup. Any size from 1 to `4096` works, for the chunk-invariance tests; the output is the same |
| `QZ_M5_PREFILL_OVERLAP` | `1` | On NemoChonk, overlap FP32 transfers with the next group of mixer and FFN output rows on TP2 and TP4. Chunks below 2,048 rows, tensor taps, GEMM and MoE checks, and stage profiling keep the original schedule. Set to `0` to compare the two schedules |
| `QZ_M5_PREFIX` | `1` | NemoChonk: prefix checkpoints and the sequence store. `0` off |

### Testing and logs

| Variable | Default | Effect |
|---|---|---|
| `QZ_TRACE` | unset | Directory for one JSON file per request, read with `quartz/server/quartz_trace.py` |
| `QZ_RUN` | unset | The run label `GET /stats` answers as `run`: which run produced these traces. Unset, the `QZ_TRACE` directory's name stands in |
| `QZ_SW_LOG` | off | One `sw_seg:` line per drafter segment while the switch is on: drafter, first position, tokens, rounds, ms, tok/s, tokens per round, why it ended and the numbers behind it. Qwen adds an `sw_ev:` line for a trigger edge that moves nothing and an `sw_out:` line with the DSpine-to-MTP hand-off times. Both models |
| `QZ_ROUND_LOG` | unset | Path of a JSONL file: a line per request, per decode round (drafter, rows, accepted, ms, tokens) and per answer end, for requests that run through the batched prefill (`quartz/core/round_log.h`) |
| `QZ_QWEN4_GATHER` | on | Qwen4: past the first 2,051 positions, decode, MTP verify and MTP draft attend only to the positions QSA selected (512 groups of 4 plus the unfinished last group) instead of scanning every position under a mask. Same math, rounding-level differences. `0` scans with the mask |
| `QZ_RLOG` | off | Qwen4: one line per request with the drafts proposed and accepted (MTP, prompt lookup, DFlash2 widths) |
| `QZ_Q4_MSCHK` | off | Qwen4: the batched and verify kernels' unit test. Each request's first decode row also runs through every verify shape (T1..T4, T8, batches of 2..8 streams, mixed batches) from the same state and prints whether every row is bit-equal to the solo step (`q4 mschk` lines). `2` adds each shape's median ms (`Bd` rows: a different token per stream); `3` adds the per-section profile of the 2..8-stream rounds; `4` checks the wide verify's attention (`qwen4_wide.h`) and MoE against the graph verifier's (`q4 wide attn`, `q4 wide moe` lines); `5` profiles the graph verifier's T4 and T8 rounds per step (`q4 vgprof`, with `QZ_NO_GRAPHS=1`); `7` runs the whole wide round over several streams (slots holding copies of the live sequence, two rounds, the second at each stream's own accepted count) against the graph verifier per stream. It times each replay shape and the first round of each shape with at least 16 rows, including 17 and 24 rows (`q4 wide round`). Slow; a test, not for serving |
| `QZ_Q4_WIDE` | off | Qwen4: a batch round of this many streams or more runs as one wide round (`qwen4_wide.h`: the graph verifier's kernels over up to 24 rows from several streams, a HIP graph per shape) in place of the batch megakernel; same tokens. Measured at 4116 context: faster from 6 streams (8 streams 16.3 ms against 19.2), slower below (2 streams 11.6 against 8.3) |
| `QZ_Q4_WIDE_R` | `24` | Adaptive expansion at eight streams with batch DFlash2. Set to `16` to disable it. DFlash2 adds a second draft to every stream when all eight can draft twice, each stream’s estimated acceptance is at least 85%, and the second drafts clear `QZ_Q4_DF_MIN`. Other rounds keep the 16-row limit. `QZ_SCHED_LOG=1` reports how many rounds exceeded 16 rows. |
| `QZ_Q4_WIDE_MTP` | off | On two cards with MTP enabled, use the built-in MTP head in continuous batches. Overrides batch DFlash2. Each eligible stream proposes one token, so a round holds at most 16 rows. Each head card runs one grid for the drafting streams, then one vocabulary pass picks every stream's proposal (`QZ_Q4_MTP_HEAD`), then up to eight streams verify together. Greedy and sampled streams may mix. Sampled proposals share the target pick’s keyed noise or uniform draw. `QZ_SCHED_LOG=1` reports proposal time and acceptance. |
| `QZ_Q4_MTP_FUSE` | 1 | With the shared MTP head enabled, run the proposal blocks together in one launch per card. Each stream gets its own group of blocks. Falls back to serial launches below four blocks per stream. Set to `0` to time serial proposals with the same shared vocabulary pass. |
| `QZ_Q4_MTP_HEAD` | 1 | Batch MTP with two or more proposing streams: each stream's MTP block stops before the vocabulary head and one head pass per card picks every stream's proposal, reading the head weights once. `0` runs each stream's full MTP launch. `2` also runs the full launch and reports any differing pick in the `QZ_SCHED_LOG` batch summary. |
| `QZ_Q4_WIDE_DF` | on (with the drafter) | Qwen4 with the DFlash2 drafter: batch streams draft with DFlash2 from their slot's own drafter ring, all streams proposed in one drafter pass. A round with drafts runs wide (up to 24 rows, shared by each stream's acceptance); other rounds (nothing to draft) run the batch megakernel. Sampled streams draft too, keyed as solo; a round with a sampled stream drafts only when a time model (megakernel round, wide round, drafter pass, scaled by the batch's measured rounds) gives more tokens per ms. `0` turns it off. Steady state: 2 streams 251 t/s against 234 off, 4 streams 331 against 306, 8 streams 411 against 361 |
| `QZ_Q4_DF_FILL_GRAPH` | off | `1` enables HIP graph replay for the batched DFlash2 drafter KV-cache fill, keyed by the wide round's row count. This toggle controls only the cache fill. Batch logs report direct fills, captures, and replays per GPU |
| `QZ_DF_BCHK` | off | With `QZ_Q4_WIDE_DF`: also runs every stream's solo drafter proposal and compares it with the batched one, and checks each sampled wide row's best candidate against that row's argmax (the scheduler log line says equal or differ) |
| `QZ_Q4_DF_MIN` | 0.3 | With `QZ_Q4_WIDE_DF`: a stream's next draft gets a row only while its estimated acceptance (the stream's rate to the power of the draft's index) is this or more; the first 16 rows go to the likeliest drafts first |
| `QZ_DF_PROF` | off | With `QZ_Q4_WIDE_DF`: times the batched drafter pass's layers, vocab head and selection on card 0 (direct launches, every 20 passes) |
| `QZ_Q4_WPROF` | off | Times the wide round's host prep, graph captures and run (every 100 rounds) |
| `QZ_QWEN4_PLAN` | off | Qwen4: stop after the load plan and its memory ledger, before any GPU call |
| `QZ_QWEN4_LOAD` | off | Qwen4: load every card's weights, report, free them and stop: a load test without a run |
| `QWEN4_NODUMP` | unset | Qwen4 reference runner: run without writing the tensor dumps its dump directory asks for |
| `QZ_LOAD_TIMING` | off | Print the weight loader's allocation and upload times |
| `QZ_LOAD_THREADS` | CPU threads, at most 16 | Threads the weight loader uses, 1 to 64 |
| `QZ_PLAIN` | off | Qwen: decode plain autoregressive (one target forward per token, no MTP head and no DSpine draft/verify) for the whole answer, a reference for A/B runs; with `--drafter`, DSpine's feature context rings are still kept filled |
| `QZ_DS_ROWS` | unset | Inkling: `2`..`8` fixes the DSpark round's rows, the anchor and its drafts. Unset, each round picks its width from the recent acceptance and the measured round times |
| `QZ_INK_BROWS` | unset | Inkling: `2`..`8` fixes each batched stream's rows (within the round's row cap, `QZ_INK_WMAX`). Unset, they follow each stream's acceptance and the measured round times |
| `QZ_INK_WMAX` | `48` | Inkling: the most rows one batched round verifies (at most 64). Rounds over 8 rows run in the wide verify, faster with many streams; its greedy output is not bit-equal to solo ([concurrent serving](concurrent-serving.md#output)). `8`: every round in the verify megakernel, batched greedy equal to solo |
| `QZ_INK_NOGRAPH` | off | Inkling: the wide verify launches its kernels directly instead of through its HIP graphs |
| `QZ_INK_BPROF` | off | Inkling: after each batch, the round's ms per part (drafts, verify, picks, commit, drafter fill, page growth); syncs between parts |
| `QZ_INK_MSCHK` | off | Inkling: the multi-stream verify's unit test. The first request is copied into batch slot 1 after 8 tokens; every round of later requests also runs a 2-stream verify and checks its rows bit-equal to the solo verify's and slot 1's picks against its own run. No batching. `2`: the same through the wide verify (slot 1 adds 8 rows), checked with a tolerance: per row the largest logit difference, and every top-1 flip against the solo row's margin (a flip whose margin is over twice the row's difference is reported as a clear flip, not rounding) |
| `QZ_Q4_PFPROF` | off | Qwen4: per prefill chunk, the first card's time per section kind summed over the layers (PLE, GDN, attention, exchanges, MoE, and inside them the mix, GDN projections / conv / scan, router, MoE sort, experts gate+up and down), from events between kernels (no syncs) |
| `QZ_M5_MSCHK` | off | NemoChonk: every decode step (and with MTP both verify rows and the draft) is replayed by the reference path and compared bit for bit, block by block; sampled steps also check the top-k candidates and the pick against the full logits. Slow; a test |
| `QZ_M5_GDP_MODE`, `QZ_M5_DSA_MODE`, `QZ_M5_MOE_MODE` | `fast` | NemoChonk prefill: `r1` runs the reference GDP scan / sparse attention and indexer / routed experts, `check` runs both and compares. |
| `QZ_M5_GEMM_CHECK` | off | NemoChonk: compares the dense prefill projections, router and head with the reference |
| `QZ_M5_TAP` | unset | NemoChonk: directory for per-layer, state, cache and logit dumps (with `QZ_M5_GDP_TAP`, `QZ_M5_DSA_TAP`, `QZ_M5_MOE_TAP`, `QZ_M5_MTP_TAP` for more) used by the CPU replays in `tests/mistral5` |
| `QZ_M5_TEST_DRAFT` | `0` | NemoChonk greedy MTP: a positive value forces every draft to be accepted, a negative one forces it to be rejected (rollback tests) |
| `QZ_M5_FORCE_TOKENS` | unset | NemoChonk with `QZ_M5_MTP=0`: a file of raw int32 token IDs that decode is fed instead of its own picks. With `QZ_M5_QUALITY_DUMP`, a directory, each step's logits, router and indexer choices are written there. Used by `tests/mistral5/quality.py` |
| `QZ_M5_PROFILE` | off | NemoChonk: per prefill chunk, the time of each stage (dense, GDP, MQA + indexer, MoE, exchange) with a sync between them. Decode phases: build with `-DQZ_M5_CYCLE_PROFILE` and set `QZ_M5_PROFILE_POS` to a token position, `QZ_M5_PROFILE_END` for a range up to that position, and `QZ_M5_PROFILE_DETAIL=1` for every grid barrier |
| `QZ_SCHED_LOG` | off | One `qz_sched:` line per prefill, stop for a joiner (`yield`), `resume`, batch, hand-off and finished request, with ids, positions and times |
| `QZ_KV_POOL_PAGES` | all | Cap the VRAM pages the pool hands out, to test the page-out path |
| `QZ_VIRT` | `1` | `2` runs two cards per GPU, each on alternate CUs (CU-masked streams), so `QZ_TP=4` runs on two GPUs. Correct, not fast. Needs P2P. Not for Qwen4: its decode kernels give wrong output on the 30-CU halves |

The server sets `QZ_DRAFTER` and `QZ_MMPROJ` from `--drafter` and `--mmproj`, and
`HSA_FORCE_FINE_GRAIN_PCIE=1` and `GPU_MAX_HW_QUEUES=8` unless they are set. The
host link does not depend on them (its mailboxes ask for coherent pinned memory
themselves); they are kept for the peer link.

## Log

One line per finished request:

```
17:44:55 1402 tok 103.5 t/s 5.90/rnd dspine | prompt 28055, 26324 cached, 3.4 s
```

Output tokens, decode speed, tokens per round, decode mode (`mtp`, `dspine`, `dflash2-serial`, `dflash2-fused`,
or `plain` for Qwen, `plain` or `dspark` for Inkling), prompt tokens, tokens taken from the
prefix cache, prefill time, and the finish reason when it is not `stop`.

A batch adds one line when `QZ_SCHED_LOG` is set:

```
qz_sched: batch S=3 (mtp, 2 sampled) ids 4 2 3: enter 77.3 ms, 360 rounds (0 in enters), tokens 1201(3.34/rnd, stop 5) 1149(3.33/rnd, stop 1) 1231(3.42/rnd, stop 5), run 20939.6 ms (171.0 t/s over the slice; 58.16 ms/rnd, 57.90 in round), leave 101.9 ms
```

Streams (`+N joined`: requests that joined between rounds), how many are sampled, the
request ids, the time to bring them in, the rounds and how many of them ran while a
request was entering (Qwen4: during a joiner's prefill), each stream's tokens, tokens per
round and stop (5: it left the batch and continues alone), the decode time, the batch's total
speed over the whole batch, the time per round, and the time to park them again.

On a machine with GPUs other than gfx906, a `devices:` line at start names the
gfx906 cards the server kept.
