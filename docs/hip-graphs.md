# HIP graphs and the DSpine draft

The trials behind the start-up graph check (`core/graph_check.h`), run on
gfx906 under ROCm 7.14. They answer one question: can the DSpine draft round
be captured into a replayable HIP graph, and what does a minimal capture
implementation have to respect?

The background: decode is already persistent — the target runs as one
`qz_cycle` launch per card and MTP as one `qz_mtp` launch — but the DSpine
drafter is a chain of small kernels. `qz_ds_block_round2` issues ~140
launches per card per round (embed, 5 draft layers of norm/gemv/attention/
spine kernels, the exchange, the top-16 head), all on grids of 8–12 rows,
so each launch costs more than the kernel it launches. A captured graph
replays the chain as one launch; the per-round arguments (the anchor, `p0`,
`wbase`, the ring parity) then go in through
`hipGraphExecKernelNodeSetParams`. The check verifies every piece of that
before the implementation is written.

## The check

`qz_graph_check()` runs once per physical GPU when a drafter loads (Qwen's
`qz_dsrun::init`, Inkling's DSpark init). The drafter's rounds run as captured
graphs only when every check passed and the link is p2p (`QZ_NO_GRAPHS=1` keeps
them on direct launches). It takes ~0.25 s. Per device
it verifies:

- **capture**: stream capture of kernels, a memset and a device copy;
  instantiate; launch.
- **replay**: three replays, each bit-identical to the same chain launched
  directly (and to the host-computed reference).
- **update**: `hipGraphExecKernelNodeSetParams` changing one kernel's
  argument between replays, verified against the recomputed reference.
- **h2d**: a pinned-host copy node re-reading the host buffer at every
  launch (the sampled-uniforms path).
- **event nodes**: record and wait of one event on the captured stream.
- **setdevice**: what `hipSetDevice` inside a capture returns.
- **peer wait / peer copy**: cross-device — a wait on the peer's pending
  event, and a `hipMemcpyPeerAsync` as a copy node (p2p only).
- **cross-stream**: a producer and a consumer on two captured streams of
  one device, one event each way, on throwaway streams (see below).

`QZ_GRAPH_BENCH=1` additionally times a draft-shaped chain of 134 tiny
kernels, direct launches against a replayed graph ([configuration]
(configuration.md#server)).

## Trial 1: capture, replay, update, h2d — all hold

On both gfx906 devices the load-bearing four pass:

| Capability | Result |
|:---|:---|
| capture / instantiate / launch | yes |
| replay bit-identity (3 replays) | yes, exact match with the direct chain |
| exec node update | yes, the changed argument is what the replay computes |
| pinned H2D node re-reads at launch | yes |

Two API notes for this ROCm. `hipGraphInstantiate` takes the CUDA 11 five
argument form (`pErrorNode`, log buffer, size); `hipGraphInstantiateWithFlags`
is the three argument one that works. And a captured pinned copy node copies
the host buffer's *content at launch time*, not at capture time — exactly what
the uniforms path needs.

## Trial 2: same-stream event nodes hold

A record and a wait of one event on the captured stream itself capture as
event nodes, instantiate, run, and order the chain correctly. So a per-card
graph can carry explicit event dependencies on its own stream.

## Trial 3: a cross-stream capture does not compose

The first attempt captured a producer on stream A, recorded an event,
waited it on stream B, ran the consumer there, and ended the capture on B —
the CUDA pattern. `hipStreamEndCapture` refused it:

```
capturing stream has unjoined work
```

Adding the join back (an event recorded on B and waited on A) did not help.
The reason is that this ROCm **ends capture per stream**: `EndCapture(A)`
returns a graph holding only A's work and leaves B still capturing;
`EndCapture(B)` then fails, because B's captured work waits on an event that
lives in another stream's capture. Two streams of one device therefore cannot
compose into one graph the way CUDA's global capture does.

The failure also poisons the stream: after the refused end, B reports
`operation not permitted when stream is capturing` to new work, and the
poisoning survives the failed `EndCapture`. The recovery is to end each
capturing stream again — the second, also failed, end clears the capture
state — after which the stream is usable and destroyable. The check runs
this trial on streams it creates and destroys for the purpose, so the
refusal cannot contaminate anything.

Consequence for the design: **each card's graph is captured from a single
stream**, and any ordering that crosses streams stays outside the graphs.

## Trial 4: cross-device nodes and the `hipMemcpyPeerAsync` caveat

Two results that shape the exchange:

- A wait on the **peer device's pending event** captures cleanly, and the
  instantiated graph runs and waits correctly in isolation — **but not across
  replayed rounds**: a wait node latches the peer's most recent record at
  launch, so a card launched ahead of its peer passes on the previous round's
  signal and reads a stale inbox. The draft exchange therefore uses per-site
  monotonic token flags in uncached memory (`ds_xaddn` / `ds_xflag` /
  `ds_top16_m`), with the round token riding the pinned `ids_h` H2D node.
- **`hipMemcpyPeerAsync` is not captured** by ROCm 7.14's stream capture: it
  executes eagerly during capture and adds no node to the graph, so replays
  never copy. With peer access enabled, **`hipMemcpyAsync` with
  `hipMemcpyDeviceToDevice`** takes the same P2P path, captures as a copy
  node, and re-executes on every replay. `qz_xcopy` (`core/link.h`) uses
  `hipMemcpyAsync(..., hipMemcpyDeviceToDevice, ...)` under P2P, and
  `core/graph_check.h` verifies both that the node is captured (`nn == 1`)
  and that rewriting the source buffer after capture arrives on replay.

`hipSetDevice` inside a capture is *allowed* on this ROCm (CUDA refuses it).
The implementation still captures per card — one graph per device — because
a graph is instantiated against one device's context.

## Trial 5: the payoff, measured

`QZ_GRAPH_BENCH=1`, a chain of 134 dependent tiny kernels (the size of one
card's draft chain), 50 repetitions, medians:

| | direct launches | graph replay |
|:---|:---|:---|
| host enqueue | 171 µs (1.27 µs/launch) | 5.6 µs |
| end to end | 1236 µs | 1067 µs |

Both components matter. The host stops paying ~170 µs of enqueue per card
per draft round — and the enqueue is on the critical path, because
`qz_dsrun::draft` ends with a sync that hands the drafts to the target's
verify. The GPU side also runs the chain ~14% faster: the per-node
scheduling gap is smaller than the per-launch one, worth another ~1.3 µs
per kernel. The real draft chain's kernels are a little heavier than the
probe's, so the absolute saving scales down slightly; against a ~20 ms
verify round the expected win is in the low single digits of percent, with
the host-side part the larger share.

## Implementation and verification

`qz_ds_graph_capture` / `qz_ds_graph_replay` (`arch/qwen35/dspine_block.h`)
capture one graph per card and `nt` variant (`nt = 8` and `nt = DS_T`) at
`qz_dsrun::init` time, gated on `qz_graph_check() == 0`, `qz_link == QZ_LINK_P2P`,
and `!QZ_NO_GRAPHS`:

1. One warm-up round per variant runs directly on zeroed state (this also
   sets `ds_gemvR`'s 64 KB dynamic shared-memory attribute, which cannot run
   inside capture).
2. All per-round scalars (`anchor`, `tok`, `p0`, `S`, `wbase`, `aps`, `nsp`)
   ride the pinned `ids_h` → `ids_d` H2D copy node at the start of every
   round and are read on device (`ds_norm_rope`, `ds_attn_split3`,
   `ds_attn_comb3`, `ds_code_b`, `ds_rows_l`).
3. Each card captures `qz_ds_block_round2_card` on its own stream and
   records only the `DS_FL` (5) `ds_attn_split3` nodes so their `gridDim.x`
   can be updated via `hipGraphExecKernelNodeSetParams` on the rare round
   where `nsp` changes.
4. Steady-state replay writes the pinned `ids_h` metadata block and issues
   one `hipGraphLaunch` per card (~3.5 µs, zero `SetParams` calls).
5. `QZ_NO_GRAPHS=1` keeps the draft on direct launches for A/B comparison.

Greedy A/B (Qwen 27B + DSpine, `QZ_NO_SWITCH=1`, short, 1984-token prefill,
prefix-cache hit, and 256-token code generation — covering both `rows=8` and
`rows=12` variants) produces bit-identical token sequences between captured
replay and `QZ_NO_GRAPHS=1`, with median round time moving from 40.98 ms to
40.64 ms (min 39.76 ms → 39.43 ms).

### Inkling DSpark (`arch/inkling2/ink2_dspark.h`)

The same zero-`SetParams` pattern is applied to Inkling's DSpark drafter
(`ink2_dspark::draft`), which otherwise launches ~40–60 small kernels per
card per round (3 DFlash layers + 1–7 Markov steps + D2H outputs):

- The 6 DFlash `exchange()` sites use fused token flags in `k_ds_add_quant` /
  `k_ds_hidden` under P2P (keeping the layer-by-layer event path for
  `QZ_LINK_HOST`); the Markov loop already uses monotonic `seq` flags.
- Per-round scalars (`tok`, `a`, `lo`/`nsp`/`cks`, `xtok`, `seq0`, and
  sampling parameters `invTq`, `seed`, `rnd`, `cap`) ride a per-card pinned
  `ds_rmeta` H2D copy node at the start of every round and are read on device.
- `ink2_dspark::load` captures all 7 adaptive widths (`nd = 1..7`) for both
  greedy and sampled modes (14 graphs per card), tracking only the 3
  `k_ds_attn` nodes so their `gridDim.y` updates when `nsp[l]` changes.
- Greedy A/B (Inkling-2-Mini + DSpark, `QZ_NO_SWITCH=1`, short, 2126-token
  prefill, prefix-cache hit, and 256-token code generation) is bit-identical
  between captured replay and `QZ_NO_GRAPHS=1`, with mean round time moving
  from 17.15 ms to 16.96 ms (and `rows=2` median from 13.22 ms to 13.06 ms,
  min 12.49 ms → 12.32 ms).

The check's summary line at load time tells a host what it can rely on:

```
quartz: graph check HIP 0: ok (capture yes, replay yes, update yes, h2d yes,
event nodes yes, external wait yes, peer wait yes, peer copy yes)
```

`external wait` is the one capability not discussed above: a wait on an
event that signalled *before* the capture began (a previous round's event).
It is accepted too, so a graph may wait events that were never part of any
capture, as long as they are already complete or recorded by the peer.
