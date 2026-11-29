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

`qz_graph_check()` runs from `qz_dsrun::init`, once per physical GPU, and
reports only — it does not gate anything yet. It takes ~0.25 s. Per device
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

## Trial 4: cross-device nodes are accepted

Two results that shape the exchange:

- A wait on the **peer device's pending event** captures cleanly, and the
  instantiated graph runs and waits correctly.
- A **`hipMemcpyPeerAsync`** captures as a copy node, runs, and the words
  arrive intact (verified against a fill pattern).

So the per-card graphs do not have to be launch-isolated islands: card A's
graph can record the "partials ready" event that card B's graph waits, and
the outbound peer copies can sit inside the source card's graph. The
exchange can stay event-based — it just cannot cross streams *within* a
card's graph.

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

## Design consequences

What the trials leave for the capture implementation:

1. One graph per card, captured from one stream (per-device, single stream).
2. The per-round scalars go in through `hipGraphExecKernelNodeSetParams`,
   on cached argument arrays — the node handles are found once, by kernel
   function pointer, right after capture.
3. The exchange keeps its events and copies: within a card's stream as
   nodes, across cards as event nodes the peer's graph waits — or as
   regular ops between graph segment launches, whichever measures better.
4. The sampled-uniforms H2D stays a pinned copy node; the host buffer is
   rewritten between rounds and re-read at launch.
5. Replay does not change the arithmetic — same kernels, same arguments,
   same order — so the greedy A/B ([testing](testing.md#greedy-ab)) is the
   acceptance test: the captured draft must produce identical token ids.

The check's summary line at load time tells a host what it can rely on:

```
quartz: graph check HIP 0: ok (capture yes, replay yes, update yes, h2d yes,
event nodes yes, external wait yes, peer wait yes, peer copy yes)
```

`external wait` is the one capability not discussed above: a wait on an
event that signalled *before* the capture began (a previous round's event).
It is accepted too, so a graph may wait events that were never part of any
capture, as long as they are already complete or recorded by the peer.
