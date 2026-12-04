# Architecture

How quartz turns a request into tokens. Paths are relative to `quartz/`: each
model's engine is in `arch/<arch>/`, the shared parts in `core/`, `kernels/` and
the top level (see [Adding a model](adding-a-model.md)).

## Qwen3.8-27B

64 layers: 16 full-attention layers and 48 recurrent (DeltaNet) layers, plus
one MTP layer that drafts the next tokens.

### Two cards

The weights are split in half across the cards (`arch/qwen35/qwen35_tp.h`):
each card holds half the attention heads, half the FFN rows and half the
vocabulary head. After each layer the cards write their partial results
straight into each other's memory over PCIe. `core/devices.h` picks the pair.

Without peer access (`QZ_LINK=host`, or `auto` on a pair that has none) the
mailboxes the cards hand each other — the exchange buffers, DSpine's verify
slots, DSpark's handshake — live in pinned host memory instead, and bulk copies
are staged through it (`core/link.h`). Both cards reach a mailbox through the
same pointer, so the exchange kernels run unchanged: same arithmetic, same
greedy output, and the extra cost is the PCIe trip.

Either way, a card only ever writes to the other card's memory: no kernel loads
or read-modify-writes across the link. Some boards (Intel client root ports)
forward peer writes but not peer reads, and a peer read there takes both cards
down until a reboot. Partials go into the reader's own memory by a store or a
peer copy, and every wait polls a local flag.

### Four cards (experimental)

The card count is a compile-time constant of the arch code, `QZ_NC` (`core/nc.h`):
`make` builds 2, `make tp4` builds 4. The slice specs (`qwen35_tp.h`, `ink2_tp.h`)
take the count. Shared code reads the runtime count and sizes its arrays for up to
four. Each card has one inbox slot per other card: card `me`'s peer `k` is
`(me + k) % NC`, `me` writes its partial into that card's slot `NC - 1 - k` and
reads peer `k` from its own slot `k - 1` (`kernels/xchg.h`). At two cards that is
the single slot of before, with the same bits. At four, a sum is
`(p0 + p1) + (p2 + p3)` in card order on every card, so all cards hold the same
values. Both models' decode and verify sums take two hops at four cards, so that no
GPU writes to two peers at once (on some hosts that drops P2P to a fraction of a
GB/s): the partials go to the pair partner `me ^ 1`, then the pair sums to the cross
partner `me ^ 2`, with the same bits as the one-hop sum. The vocabulary head's merge (`qz_xfold`: max, lower id on ties) does not
depend on order. Greedy output at four cards differs from two only where the
reordered sums break a near-tie.

`QZ_VIRT=2` runs two cards per GPU on CU-masked streams over alternate CUs
(`qz_card_stream`, `core/devices.h`). The persistent grids are sized to the
masked CU count, so the 4-card path can run on a 2-GPU machine. A contiguous
half mask leaves the barrier short of a CU and hangs; the alternating one does not.

### A request

1. **Template.** The server renders the chat with the template from the GGUF
   and tokenizes it (`server/quartz_server.py`, `tokapi.cpp`).
2. **Queue.** The request joins the engine's queue (`core/sched.h`). One engine
   thread runs requests in turns of 2 s, and 2-3 decoding requests can share a
   round ([concurrent serving](concurrent-serving.md)).
3. **Prefix cache and sequence store.** If the prompt starts like a recent one,
   decoding resumes from the deepest saved point (`core/prefix_cache.h`). The
   recurrent state is saved in up to 12 snapshots in host memory, at chunk ends,
   message boundaries and answer ends. K/V live in a pool of 64-row pages
   addressed through a page table; a conversation that another prompt displaces
   is parked with its pages and state (`core/seq_store.h`) and bound again when
   its next turn arrives, in VRAM while there is room, then in host memory.
4. **Prefill.** The rest of the prompt runs as int8 GEMMs in 2048-token chunks
   (`arch/qwen35/qwen35_prefill.h`). Text prompts under 16 tokens go straight to decode.
5. **Decode.** One persistent kernel per card runs the whole model for a few
   rows per round and checks the drafted tokens on the device
   (`arch/qwen35/qwen35_cycle.hip`, `arch/qwen35/qwen35_engine.h`). Its blocks
   synchronize through a grid barrier, so all of them must be resident at once.
6. **Images.** With `--mmproj`, images are encoded on both cards
   (`vision/qwen3vl.cpp`) and their rows replace the image placeholder tokens.

### Drafters

By default decode drafts: the target verifies several proposed tokens in one pass
and keeps those it agrees with, so the output equals plain decoding (exactly
for greedy, in distribution for sampling). A plain autoregressive path
(`qz_engine::decode_plain` / `qz_plain_run`, enabled with `QZ_PLAIN=1`) is also
available: it runs `qz_cycle<1>` with no MTP launch, picking one token per step
with the request's sampler while keeping DSpine's feature context filled when
DSpine is loaded.

| Drafter | What it is | Rows per round |
|:---|:---|:---|
| **MTP** | The target's own MTP layer | 3 or 4, chosen adaptively |
| **DSpine** | A separate draft model that reads the target's features from 5 layers | 8, or 12 after a run of good rounds |

DSpine is faster on code and structured text, MTP on prose. With `--drafter`,
the drafter switch starts on MTP and moves to DSpine on the open strings of a
trigger table (`arch/qwen35/qwen35_triggers.h`), such as a tool call's file content
or a fenced code block. DSpine stays while its measured tok/s keeps up with MTP's,
and goes back on the entry's close string; outside the triggers MTP probes DSpine
rarely ([configuration](configuration.md)). Image prompts decode on MTP.

When 2-3 requests decode at the same time, they share one verify round of 4 rows
each (8 or 12 rows in all, `arch/qwen35/mvs_batch.h`), drafted by MTP; DSpine is
used only while a request decodes alone.

### Memory

Before the load, quartz checks that the context fits on both cards and that the
link between them carries the exchange (`arch/qwen35/qwen35_preflight.h`,
`preflight.h`). After it, it prints a per-card ledger of what it allocated
(`mem.h`). Numbers are in [requirements](requirements.md#memory).

## Inkling-2-Mini

`arch/inkling2/` follows the same request path with its own engine. The
forward pass is in [inkling2.md](inkling2.md).

- **Two cards.** Each card holds half the query and KV heads, half of every
  expert's FFN rows and half the vocabulary head (`ink2_tp.h`). Partial sums
  cross over PCIe twice per layer application.
- **Prefill** runs in 2048-token chunks with a grouped GEMM over the selected
  experts (`ink2_prefill.h`).
- **Prefix cache.** Snapshots hold the conv histories. The sliding-window K/V
  rings are 8192 rows, longer than the 1024-row window, and a snapshot is used
  only while its window rows are still in the ring.
- **Decode** is one persistent kernel per card per token (`ink2_cycle.h`).
  With a DSpark draft, each round drafts up to 7 tokens and a second persistent
  kernel verifies them with the anchor as up to 8 rows (`ink2_verify.h`). The
  round's width follows the recent acceptance and the measured round times.
  A row's token is picked as a single step would pick it. Greedy keeps a draft
  only when it equals the row's pick. Under a sampler with a temperature the
  drafter draws its drafts from its own distribution and a row accepts with
  probability `min(1, p / q)` or takes a draw from the residual `max(0, p - q)`,
  so the output keeps the sampler's distribution. The plain step and the verify
  share the attention body (`ink2_flash.h`). The drafter (`ink2_dspark.h`) is
  split over both cards like the target. The switch runs single steps while
  they are faster than the rounds.
- **Images** are encoded on card 0 (`vision/inkling2v.cpp`). Their rows
  replace the image placeholder in the prefill, without the embedding norm.
  Image prompts decode like text, DSpark included.
- **Memory** is checked before the load by `ink2_preflight.h`.
- **Concurrent requests** take 2 s slices, park in the sequence store between
  slices and turns, and up to 8 decoding requests share one multi-stream
  verify, each with its own DSpark drafts, drafted together (`ink2_dsbatch.h`).
  A round of up to 8 rows runs in the verify kernel; 9 to 48 rows
  (`QZ_INK_WMAX`) run in the wide verify (`ink2_wide.h`: prefill-style GEMMs and
  grouped MoE, not bit-equal to the verify kernel). The driver is `ink2_batch.h`
  on `core/batch.h` ([concurrent serving](concurrent-serving.md)).
