# Step 06b: page pool, prefix cache, sequence store

Phase C, stage 6. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 6. Depends on step 06a.

## Brief

### Goal
Mistral5 gets the same session memory as the other models: K/V and index keys in core's
page pool, the prefix cache for the fixed-size state, and the sequence store that parks and
resumes conversations. All through the shared core code, wired the way qwen4 does it.

### Reuse (core, do not fork)
- `quartz/core/seq_store.h`: 64-position pages behind a page table, refcounts, `ensure`,
  paging out to host.
- `quartz/core/prefix_cache.h`: snapshots of the fixed-size state at prompt positions, in
  pinned host memory, named as blobs per card.
- `quartz/core/seq_swap.h`, `seq_rows.h`: the swap policy and the request glue (write window,
  resident swap-out, swap-in, yield).
- **The wiring to copy:** `quartz/arch/qwen4/qwen4_model.cpp` and `qwen4_prelude.h` (the hooks,
  the blobs, the commit tail). qwen35 and inkling2 are second examples.

### Mistral5 specifics
- **Paged:** the 8 MQA layers' FP16 K, V and index keys (and the ninth layer's when MTP is
  loaded). The dense window (≤ 2,048) and the sparse path (indexer + radix select) both read
  through the page table: prefill tiles, decode megakernel, and R1.
- **Blobs (fixed-size state):** GDP recurrent state and conv history for the 32 GDP layers,
  the 3 hyper-connection streams if they carry across positions, and the MTP hidden when MTP
  lands (leave a named slot). Snapshot points as qwen4's (chunk ends and the decode end).
- **Pages per card:** each card holds its own copy of the replicated KV head (the split
  doesn't change). Both cards' page tables must stay identical: check it.
- 06a's capacity must hold: the pool sized from the preflight, with no new per-position cost.

### Gates (each ≤ 5 min; one process)
1. **Bits unchanged** with the page pool: 05c checks 1 and 2 (qa0, boundary across 2,048 →
   2,060, chunk limits 2,048 / 512 / 7), bitwise as before, R1 reading through the same pages.
2. **Prefix restore:** the boundary prompt, then the same prompt again: the second request
   restores from the cache, reports the cached-row count, and gives identical logits and IDs.
   Also a prompt that shares only a prefix (diverging inside a page and on a page boundary).
3. **Park and resume:** conversation A, then B takes the engine (A parks), then A continues:
   A's continuation bit-identical to an unparked run. Once with A's pages kept in VRAM and once
   forced to page out to host (a small pool).
4. **Speed unchanged:** cold prefill 2,048 / 4,096 and short decode, paired against the 06a
   binary in the same process (paired, as 06a did), within 1%.
5. **Capacity unchanged:** 06a's maxima, MTP off and on.

### Out of scope
Batching (stage 10). The server (stage 8). MTP forward (stage 7).

### Rules
GPU sharing: check both MI50s are idle first (`rocm-smi --showuse --showpids`); Antigravity may
run single-card benchmarks. Wait, never kill. Leave the cards empty. Exchange rule, writes only.
Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The hooks and blobs (names and sizes per card), where the page table is read in each path, the
gate outputs with timings, and anything in core that needed a change (kept minimal, its own
commit, other archs unaffected: build them).

## Report

_(Codex appends here.)_

### Result

**All five gates passed in one process with one model load.** The suite took
170.989 s including preflights, creation (20.461 s, of which 19.971 s for
weights), comparisons and teardown. Local merge `bc686ff` brought in the brief.
Core cleanup is `6bcf51e`. Mistral5 and its regression tests are `a55e855`.
Context defaults and the TP2 split are unchanged.

### Page pool and hooks

`m5_session.h` connects the existing `qz_seq_store`, `qz_pcache`, swap hooks,
resident and write window. Each card keeps its own FP16 planes. The pool has
`ceil(max_ctx / 64)` pages, with the final partial page backed in full.
`kv_page_bytes`, `kv_buffers` and `kv_copy` describe one gathered host page.
Consecutive physical pages use strided transfers per plane. `page_dup` copies
the same slices on the local card for a split inside a page. These walks
include the ninth K/V layer and its separately allocated index when loaded.
All transfers use the owning device's stream. The write-only TP exchange and
its producer, delivery and reuse barriers are unchanged.

`bind` uploads one logical map and reads each device table back against it
before use, including unmapped entries. The harness also checked both tables,
physical refcounts, free counts and `qz_kv_stats`. For correctness runs it
allocated pages in reverse order. All 33 live pages of the checked boundary
decode were away from their identity positions. No device map disagreed.

- `m5_dsa.h` translates prefill stores, the aligned 64-key index tile base
  and the four positions per online attention iteration. The physical
  positions also address V. Radix selection and tie order stay in logical time.
- `m5_cycle.h` translates the new row, index dots, dense or selected K
  dots and the V loads in each reduction lane. R1 translates stores, index
  scores, K and V in `m5_ref_kernels.h` and the prefill oracle in `m5_ref.h`.
  Taps and MSCHK gather logical runs and poison the physical new row.
- `qz_seq_begin` parks the outgoing resident. The live table releases the
  obsolete suffix before `qz_seq_enter` can load another history. Window
  `map` and `grow` make writes private before prefill or decode.
  `blob_copy` and `restore_blob` use the same order as the prefix slots.
  The commit tail records generated IDs including a stop ID, snapshots
  the state before the last emitted row and uses `qz_seq_yield` on a yield.

### Fixed state

Six pinned prefix slots as in Qwen4. Sizes are per slot per card.

| Blob | Bytes | Contents |
|---|---:|---|
| `gdp_state` | 12,582,912 | 32 FP32 recurrent planes |
| `conv_history` | 3,244,032 | Three convolution rows per GDP layer |
| `wy_pending` | 7,612,416 | Up to seven prepared rows per GDP layer |
| `wy_count` | 1 | Pending row count, or 255 for a decode claim |
| `mtp_hidden` | 0 | Reserved name for stage 7 |
| **Total** | **23,439,361** | **140,636,166 bytes per card for six slots** |

The three HC streams start at each token's embedding and never carry across
positions. Checkpoints follow absolute chunk ends, message starts (`[INST]`
from the GGUF, excluding the initial one after BOS), prompt position P−1
and the decode end. A mid-group restore needs the incoming WY state and
prepared rows, since committing a shortened group would change the FP32
arithmetic. When the final prompt row fits in the chunk, the scan and
history kernels stage its completed state while leaving P−1 live for the
snapshot. The two staging planes fit the existing weight arena slack.
The stream commits them after the snapshot copy. An exact prompt hit
recomputes one prefill row. A decode claim instead feeds the last emitted
token through the sequential megakernel before continuing.

### 1. Paged bits and chunk limits — PASS

The 65,536-position C API context ran fast prefill and 32 decode steps
with `QZ_M5_MSCHK=1` on each requested prompt. Both R1 chunk prefills
also ran cold on remapped pages. Timings in ms include validation where
enabled.

| Prompt | Fast prefill | Checked decode | R1 prefill | First / last ID | Exact blocks |
|---|---:|---:|---:|---|---:|
| qa0, 29 | 139.069 | 4,670.682 | 744.320 | 34 / 36096 | 1,280/1,280 |
| boundary, 2,046 | 1,400.378 | 6,633.930 | 44,326.270 | 2352 / 1056 | 1,280/1,280 |

All 66 IDs and 17,301,504 logits matched the saved 05c outputs bitwise.
The boundary decode covered 2,047 through 2,078 visible keys. The R1
prefill predictions and full logits matched too. At chunk limits 2,048 /
512 / 7 the boundary ran in 1 / 4 / 293 chunks and took 1,400.378 /
1,733.387 / 17,020.320 ms of prefill. The first callback matched all 59
files (74,703,488 bytes) at every limit, including both ranks' GDP state,
history, K/V/index, HC streams, normalized head inputs, ties and logits.

### 2. Prefix restore — PASS

| Boundary case | Rows cached | Restored prefill ms | Cold prefill ms | Exact IDs / logits |
|---|---:|---:|---:|---:|
| Same prompt again | 2,045 | 59.106 | 1,400.378 | 33 / 8,650,752 |
| First difference at 1,661, inside page | 1,533 | 541.669 | 1,407.634 | 4 / 1,048,576 |
| First difference at 1,664, page start | 1,536 | 467.369 | 1,406.812 | 4 / 1,048,576 |

The two forks changed five tokens and used original chunk limits 511 and
512 to put the deepest matching snapshot inside a page and at its start.
Each fork matched a fresh 2,048-limit run of the changed prompt.

### 3. Park, resume and yield — PASS

A emitted eight predictions from the boundary prompt. B took the engine
with 800 different input tokens. A resumed from its 2,054-token history
with **2,053 cached rows**. In both cases all 25 continuation IDs and
6,553,600 logits were identical to uninterrupted predictions 8–32.

| Pool | Park A ms | Page out A ms | Bind or load A ms | Resume through first prediction ms | Remaining 24 steps ms |
|---|---:|---:|---:|---:|---:|
| 112 pages, VRAM | 6.8 | — | 4.4 | 49.439 | 382.350 |
| 34 pages, host | 7.3 | 72.8 | 59.6 | 83.794 | 383.562 |

The small pool had one free page after A. Core transferred all 33 pages
of A to host, then paged B out while loading A. The harness checked the
entry's residency before each resume. A separate scheduler yield forced
after prediction eight resumed in one additional slice and matched all
33 IDs and logits in 1.931 s.

### 4. Paired speed — PASS

Five alternating pairs per workload against the saved 06a
`build/step06a/probe.so` generate function, with separate engine buffers
and the same loaded weights in this process. Both used 65,536 positions,
limit 2,048, zero cached rows and no MSCHK. Median rates use prefill
tokens/s for the lab route corpus and steps/s for 39 decode steps after
the code prompt. Every pair returned the same IDs.

| Workload | 06a ms | 06b ms | 06a rate | 06b rate | Change |
|---|---:|---:|---:|---:|---:|
| Cold 2,048, ID 4091 | 1,418.981 | 1,424.573 | 1,443.29 | 1,437.62 | −0.39% |
| Cold 4,096, ID 1476 | 3,052.778 | 3,068.920 | 1,341.73 | 1,334.67 | −0.53% |
| Short decode, 40 IDs | 512.188 | 508.752 | 76.14 | 76.66 | +0.68% |

All three rates are within 1%. The separate cold **29-token prefill**
in the decode test grew from 82.401 to 128.275 ms. It now cuts a second
chunk for the system-message checkpoint at row 13. The decode timing
starts after that prompt.

### 5. Capacity — PASS

The real GGUF preflight on both idle MI50s accepted both 06a maxima
and refused each maximum plus one. The table consumes one int per page.
At 65,536 with MTP off, predicted and measured free memory after create
were both 6,486,491,136 bytes per card. The maximum tests used the
preflight, without loading a second weight set or running an MTP forward.

| MTP | Bytes/position/card | Bytes/page/card | Pages | Max positions | Predicted free bytes/card |
|---|---:|---:|---:|---:|---:|
| Off | 10,240 | 655,360 | 10,864 | 695,296 | 37,748,736 |
| On | 11,520 | 737,280 | 8,384 | 536,576 | 35,651,584 |

### Cleanup and additional checks

The only core addition is opt-in `qz_seq_store::close()` to free private
pinned staging, events and host mappings after both devices drain, including
partial initialization. The arch frees its prefix slots. `make -j6 lib`
rebuilt Qwen4, Qwen3.5 and Inkling2. All three model object files compared
byte-identical to their pre-change copies. The legacy C ABI probe builds
and requests cold execution explicitly for its chunk-count assertions.

After the GPU suite a two-page host regression exposed a full-pool corner.
If every page is live, evicting the last parked holder can make the final
page private while the allocation for a duplicate still fails. Mistral5
now checks the refcount and lets core map that private page again.
The regression went from `mapped=0` to `mapped=1`, with one reference and
the original table intact. Core still prints its allocation diagnostic
in this forced case. The normal GPU suite had zero such failures.
`tests/mistral5/session.cpp` covers the recovery and gathered page slices.
`workspace.cpp` passed 24,576 layouts plus the new page rounding and
noncontiguous gather checks. The final host fallback was tested without
another model load. The rebuilt gfx906 device binary compared byte-identical
to the one used for the gates.

The suite ran under a 289 s timeout with 3 s grace. Both MI50s were idle
before startup. The 55 in-process `rocm-smi --showuse --showpids` checks
covered whole-model calls and timings and found no competing PID. Destruction
took 0.166 s and cleared the device and pinned-host ledgers. Both MI50s
returned to 0% use at 110 W caps, with 10,911,744 / 10,891,264 bytes of
idle VRAM and no KFD PIDs. No service was started.
