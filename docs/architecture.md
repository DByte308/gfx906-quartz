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
- **Concurrent requests** batch continuously (a new one joins between rounds), park
  in the sequence store between turns, and up to 8 decoding requests share one multi-stream
  verify, each with its own DSpark drafts, drafted together (`ink2_dsbatch.h`).
  A round of up to 8 rows runs in the verify kernel; 9 to 48 rows
  (`QZ_INK_WMAX`) run in the wide verify (`ink2_wide.h`: prefill-style GEMMs and
  grouped MoE, not bit-equal to the verify kernel). The driver is `ink2_batch.h`
  on `core/batch.h` ([concurrent serving](concurrent-serving.md)).

## Qwen4-35B-A3B

`arch/qwen4/` (`qwen4exp`) has its own engine on the same request path. It is
model-hardcoded: the start checks every GGUF key and tensor it depends on
against `qwen4_hparams.h` and prints what the file carries when they differ.

- **The model.** 40 layers and an MTP block (`blk.40`). Every fourth layer is
  full attention (16 query heads, 2 KV heads, head dim 256, gated output); the
  other 30 are Gated DeltaNet recurrent layers. The residual is four streams
  mixed by GatedResidual hyper-connections. Each layer's FFN is 256 experts,
  top 8, plus a shared expert. Layer 1 also adds a per-token n-gram embedding:
  16 rows of a 160M-row table (the engram table), picked by hashes of the
  token's 2- and 3-gram context (`qwen4_ple.h`).
- **Two cards only** (`qwen4_tp.h`). Each card holds 8 of the 16 GDN key heads
  with their value heads, 8 query heads and one of the two KV heads, half of
  every expert's FFN rows, and half the vocabulary head. The GatedResidual
  mixers, routers, norms and the indexer are on both cards. Its two KV heads do
  not split four ways, so there is no `--tp 4`.
- **Host memory.** The token embedding and the engram table (22.3 GB) are one
  copy in pinned host RAM that both cards read row by row.
- **Sparse attention (QSA,** `qwen4_qsa.h`**).** The indexer (4 heads of 128,
  BF16) scores the past keys in pools of 4. Past the first 2,051 positions a
  query sees only its best 512 pools (2,048 keys) and the open pool at the end.
  Prefill scores 8 rows per block (`qsa_score_gemm`), and its attention
  (`p4_flash2`) skips 16-key tiles that no row of a 64-row query tile can see.
  Decode compacts the kept pools into a position list and attends over that
  list only. The prefill tile skip is bit-identical to scanning every tile; the
  decode gather is not, and can pick the other token at a near tie
  ([configuration](configuration.md)).
- **Prefill** runs in chunks of up to 4096 rows, one operation at a time over
  all rows on both cards (`qwen4_prefill.h`): `pf_gemm` for the dense
  projections, Inkling's grouped expert GEMM for the MoE, and one block per row
  for the GatedResidual, GDN and attention prep. The last prompt token is left
  to decode, which gives its logits.
- **Prefix cache.** Up to six checkpoints of the recurrent state (GDN states,
  conv windows, the engram conv ring) in pinned host memory, taken at message
  starts and every 4096 positions. A prompt that extends one restores it and
  reuses the KV and indexer rows still on the cards, so it resumes from the
  last checkpoint before the prompts differ, not from the exact token.
- **Decode** is one persistent kernel per card per token (`qwen4_cycle.h`): one
  block per CU, phases separated by grid barriers, the TP2 partial sums pushed
  into the peer's inbox and summed in card order. Attention is split-K over 60
  splits of 64 positions.
- **MTP** (on by default, `QZ_QWEN4_MTP=0` off). A draft kernel (`q4_mtp_cycle`)
  runs the MTP block to draft one token; the verify kernel (`q4_verify`) runs
  the anchor and the draft as two rows through the trunk. A rejected draft costs
  no rollback copy: the GDN state of the accepted rows is replayed lazily at the
  start of the next round. Greedy keeps the draft only when it equals the
  row's pick. Under a sampler the draft is the MTP head's keyed pick and is kept when it
  equals the row's keyed pick (below). The head is trained for one step, so it drafts one token per round: a chained second draft was accepted about half the time and was removed.
- **Prompt lookup** (`QZ_QWEN4_PL`, on). Before a round, the last few tokens are
  matched against the earlier context (prompt and output); a match proposes its
  continuation as up to 7 drafts, verified as one wider round (4 or 8 rows)
  instead of the MTP round. A round after a wide one runs the head's own pick at
  T=2, since the MTP head's state then trails. It runs in MTP-only decode and in
  the switch's MTP stretches. Greedy keeps drafts while they equal the row's
  pick, sampled or not (keyed sampling), so the output distribution is unchanged.
- **Keyed sampling** (`QZ_Q4_KEYED`, on). The token at index i is the Gumbel-max
  pick over the sampler chain's candidates, with noise hashed from (seed, i,
  token): a draw from the chain's distribution that depends only on the seed and
  the position. MTP, prompt-lookup and DFlash2 drafts are picked with the same
  noise and kept when they equal the row's pick, so a seeded request gives the
  same tokens solo, in a batch, with any drafts and after a stop for a joiner
  (the scheduler keeps a keyed arch's seed, `keyed_sampling()`). `0` brings back
  the RNG sampler and speculative sampling (`min(1, p / q)`).
- **Verify rows equal the decode step bit for bit**, so greedy output is the
  same with plain decoding and MTP. The arch compiles without FP
  contraction (`qwen4_prelude.h`), because the compiler fused different mul+add
  pairs in the two kernels; and every verify row runs the step's own orders:
  its experts summed in its own slot order, its own QSA selection list and
  attention pass, the step's shared-expert gate and cross-card tie rule. A 1-ulp
  difference would not stay small: int8 activation rounding and MoE router
  near-ties turn it into a different token within tens of tokens.
  The prompt must be prefilled the same way too: with prompt lookup or a drafter on,
  chunks of 2 to 32 rows go through verify rounds (`QZ_Q4_PF_WIDE`), which plain decoding
  cannot use, so compare against plain with `QZ_Q4_PF_WIDE=0`.
- **Dynamic MTP $\leftrightarrow$ DFlash2 switch** (on by default with `--drafter`; `QZ_QWEN4_SWITCH=0` or `QZ_NO_SWITCH=1` off).
  Decode starts in MTP, promotes to DFlash2 when MTP saturates (`QZ_Q4SW_PROMOTE`
  consecutive full-accept rounds), and demotes back to MTP when DFlash2's
  sliding-window tok/s drops below MTP's measured reference rate, with
  exponential cooldown backoff on quick probe relapses. DFlash2's KV ring stays
  live on every MTP round, while target hidden states during DFlash2 stretches
  are staged into the unused prefill buffer (`P[c].R`) and batch-filled into the
  MTP KV cache only on DFlash2-to-MTP hand-offs. Each DFlash2 round picks its
  verify width T in {2, 3, 4, 8} for the most expected tokens per ms, from the
  drafter's confidences and the measured round times (`QZ_QWEN4_DFLASH2_DYN`).
  A DFlash2 stretch is judged only once it holds `QZ_Q4SW_WIN` tokens, so short
  T=2 rounds cannot end it early.
- **Sequence store and continuous batching**, with the DFlash2 drafter too
  ([concurrent serving](concurrent-serving.md)). `QZ_SCHED_BATCH=0` runs requests one
  at a time.
- **Images** (`--mmproj`) use the `qwen3vl_merger` encoder split over both cards,
  with M-RoPE positions in prefill and a per-request RoPE shift in decode. In a batch
  each slot keeps its request's shift and prompt positions, and every row ropes at its
  own request's shift. Image requests yield, park and batch like text ones.
- **Four cards** (`make tp4`, experimental): two TP2 pairs in a pipeline, cards
  0,1 run layers 0-19 and cards 2,3 run layers 20-39, the head and MTP. In decode
  the first pair pushes the residual into a mailbox on the second pair and sets a
  flag; in prefill two residual slots let the first pair start chunk k+1 while
  the second runs chunk k. Plain and MTP only (no DFlash2, no images), verify up
  to 4 rows. Not yet validated on four physical GPUs: the `QZ_VIRT=2` test setup
  gives each card 30 CUs, and the decode kernels give wrong output on 30-block grids.
- **Memory** is checked before the load by `qwen4_preflight.h`: VRAM per card,
  and the pinned host memory, which must be under 90 % of what is available.

## NemoChonk-Nano-95B-A7B

`arch/mistral5/` (`nemochonk`) has its own engine on the same request path: 32 recurrent
layers, 8 sparse attention layers and an MTP block, with Q8_0 dense weights and MXFP4
experts. Like Qwen4 it decodes with one persistent kernel per card, drafts one token per
round with MTP and keeps conversations in the sequence store. It does not batch requests.
With `--mmproj`, the encoder (`m5_vision.h`) splits attention heads and feed-forward columns
evenly across two or four cards. It combines partial sums after attention and again after the
feed-forward step, sending to one peer at a time. The projector stays in pinned
host memory and passes layer by layer through the prompt workspace, which holds nothing between
two prefill chunks or decode steps but a small region that is saved around the encode. So an
image pauses the running request and leaves its tokens unchanged. A CPU process (`helpers/mtmd`,
over llama.cpp's libmtmd) is the fallback. The engine keeps the image rows in pinned host
memory, and the prefill and the MTP block read them there in place of the token embedding. The
forward pass, the split over the cards, the image encoder and the checks are in
[NemoChonk-Nano-95B-A7B](mistral5.md).
