# Concurrent serving

An agent and its subagents send several requests at once. quartz serves them together on
Qwen3.8, Inkling and Qwen4:

- **Continuous batching.** Requests that are decoding share one verify round: 2-3 on
  Qwen3.8, up to 8 on Inkling, up to 8 on Qwen4. A new request joins a running batch
  between its rounds, and its prefill runs in pieces between those rounds, so the running
  streams keep decoding. Image requests batch too.
- **Sequence store.** Each conversation keeps its KV pages and recurrent state between
  turns, so its next turn does not prefill again. NemoChonk has the store but no batching:
  its requests run one at a time.
- **No time slices.** Requests run FIFO: a request keeps running until it ends. With all
  batch slots busy, a new request waits for one to free.

## The queue

`core/sched.h` is model agnostic. One engine thread per model owns both cards and runs
the requests. The C API submits a request and waits for it (`qz_submit`, `qz_wait`,
`qz_abort_id` in `capi.h`); the old blocking calls are a submit plus a wait. The server
runs one thread per HTTP request, each blocked in its own wait, and a client that
disconnects aborts only its own request (a request entering a batch stops its prefill).

The emit callback runs on the engine thread.

## Scheduling

The queue is FIFO. When the head of the queue is batchable and the next request is too,
up to `max_batch()` of them, contiguous from the head, start as one batch; otherwise the
head runs alone. A request that cannot batch (an unsupported sampler chain, a prompt that
fills the context, `QZ_SCHED_BATCH=0`) is never passed over: requests behind it wait.

A request decoding alone **stops for a joiner**: when a batchable request reaches the head
of the queue, or an image encode is queued, the running request ends its generate at its
next decode round or prefill chunk, as if it had reached `max_tokens` (its pending rows
committed, a snapshot taken). It goes back to the front of the queue and continues as a
continuation: its prompt plus every token it has emitted, and the rest of its
`max_tokens`. The sequence store binds the parked sequence, so only the last row is
computed again. The client sees one uninterrupted answer, and the stats are summed. An
arch opts in with `supports_yield()`; the three models stop from every decode loop and
between prefill chunks, image requests included (the continuation rebuilds the image rows
and RoPE positions; an image row is keyed by its image's content).

On Qwen4 a yield always parks the decode-end state, so the continuation gives exactly the
tokens the request would have given alone. In an MTP stretch the pending round is carried
over, and the continuation re-enters the MTP loop at that round. When it decodes alone, it
stays on MTP for the rest of the request. In a DFlash2 stretch the request first leaves as
a switch to MTP would (pending rows committed, MTP rows caught up), and the continuation
computes only the last row again.

A batch runs as a step loop: no clock ends it. Between rounds it takes
queued batchable requests while it has free slots, and runs queued exclusive work (an image
encode) without ending. When one stream is left, it **continues alone from its batch slot**:
the slot's pages and state become the live sequence on the cards, with no trip through host
memory (`qz_pcache::hooks::adopt`). If another request
needs the engine first, the slot is parked as any leaving stream's.

## Sequence store

`core/seq_store.h`. K/V live in a pool of 64-row pages per card, addressed through a page
table. When a prompt is about to replace the resident sequence, that sequence is
**parked**: its pages keep a reference, and its recurrent state goes to host memory. When
a later prompt extends a parked history, it is **bound** again: its page table comes back
and its state is copied in. Parked sequences stay in VRAM while there are free pages, and
move to a host pool (`QZ_KV_HOST_GB`) when the pages are needed.

What a sequence carries differs per model:

| | On pages (VRAM, refcounted) | Blob (host) |
|---|---|---|
| Qwen3.8 | full-attention K/V | the DeltaNet and conv states |
| Qwen4 | full-attention K/V and the QSA indexer keys | the GDN and conv states, the PLE history, the MTP rows |
| Inkling | the 8 full-attention slots' K/V and the DSpark drafter's context K/V (22 buffers per page) | the conv history, and the SWA window: the 40 SWA slots' last 1023 rows |
| NemoChonk | the attention layers' K/V and indexer keys, the MTP block's too | the GDP and conv states, the last unfinished group of prompt rows, the MTP hidden state |

- **Keys.** An entry is keyed by its whole token history, so a later turn of the same
  conversation replaces it.
- **Owner tags.** These come from `x-session-id`, or from the start of the prompt. They
  keep sessions from evicting each other's snapshots.
- **Siblings.** A new subagent that shares its siblings' system prompt binds a parked
  sibling's pages up to where they diverge.
- **Eviction.** When space runs out, entries of finished requests that have been idle for
  a minute go first, then the least recently used. A request that stopped for a joiner is
  always saved, however few rows it has of its own, because it will resume.
- **Prefill progress.** A request that stops mid-prefill is saved at its last chunk
  even when the next prompt extends every row of it (a sibling with the same head).
  The entry of any request that will resume (a yield in decode or mid-prefill) is
  replaced by a later save that extends it only when that save comes from the same
  request: a sibling with the same prompt, decoding greedily, writes the same history
  and would otherwise take it.
- **Restore points.** Besides its claim (the whole history), an entry can restore at
  the end of its prompt, for a regenerate or a template that drops old reasoning, and at
  the end of the messages it shares with its siblings. An entry that replaces another
  keeps the old one's points where it has none of its own: a stream that leaves a batch
  has no prefix-cache snapshots to take them from, so without this a regenerate of a
  request that ended in a batch prefilled its whole prompt again.

## Batched decode

The scheduler hands 2 or more requests (up to the arch's `max_batch()`) to the arch as one
**batch**. Its driver is model agnostic (`core/batch.h`): each request enters through the
arch's own generate, which restores its sequence (or prefills it) and stops before
decoding; a round runs every stream; a stream that ends leaves at once, parked, and its
request completes; queued batchable requests join between rounds while slots are free.
Requests that continue enter before new ones, so they are already decoding when a new
prompt prefills.

A joiner's prefill does not stop the batch. While a stream decodes, each prefill chunk
runs in pieces (`QZ_Q4_PF_SUB`, `QZ_Q35_PF_SUB`, `QZ_INK_PF_SUB`: 1024 rows) with one batch
round before each piece, so the running streams wait for one piece at a time (about 0.45 s
for an 8k-token joiner on Qwen4, about 1.3 s per piece on Qwen3.8, whose prefill runs
about 700 t/s). A single running stream decodes there too. A stream that ends during an
enter completes at once; its sequence is parked after the enter. The pieces cost the
joiner some prefill speed (about 1.25x its prefill time at 1024 rows on Qwen4).

Image requests batch like text ones on the three models. A batch slot keeps its request's
image RoPE shift (and on Qwen4 the prompt rows' (t, y, x) positions, which the decode's QSA
pools read), and every row of the batched verify ropes at its own request's shift. Each
stream emits with the solo rules (`max_tokens`, stop ids, a refused callback). The arch
supplies the round and the moves into and out of its batch slots.

### Qwen3.8

`arch/qwen35/mvs_batch.h`. 2-3 requests batch when:

- the link is P2P, the target has an MTP layer, the page pool is on, and decode is not
  plain (`QZ_PLAIN`);
- each request is greedy, or uses a sampler chain the host sampler supports, has a prompt
  of at least 32 tokens, and has no images unless the projector is loaded;
- `QZ_SCHED_BATCH` is not `0`.

A batch runs in three steps:

1. **Enter.** Each request binds its sequence and computes its last prompt row, then
   moves into a batch slot: its page table, its recurrent state and its anchor token.
2. **Rounds.** Each round verifies 4 rows per stream (an 8-row verify for 2 streams, 12
   rows for 3) through the multi-stream verify (`mvs_verify.h`, `mvs_fl9.h`): one GEMV
   pass over the weights for all streams, with attention and the recurrent layers per
   stream.
   - **Greedy streams** accept on the device.
   - **Sampled streams** accept on the host: the verify rows' top-K go through the
     stream's own sampler, and the MTP drafts are kept with probability `min(1, p / q)`,
     the solo rule.
   - **Drafts** come from MTP. Greedy streams draft together in one batched kernel;
     sampled streams draft one at a time with their own random numbers.
   - **Growth.** A stream's KV pages grow from the pool as it advances.
3. **Leave.** A stream that ends (a stop, `max_tokens`, an abort, a refused callback)
   leaves between rounds. Its pending rows are committed, it is parked, and its request
   completes at once: it does not wait for the others.

The verify takes 2 or 3 streams. A lone stream (one left while a joiner prefills) runs the
2-stream verify with a **ghost**: a fresh copy of its state, replay ring and page table in
a spare slot, with private copies of the pages the round writes; the ghost's outputs are
dropped (`QZ_Q35_GHOST=0` turns it off, and the stream then waits for the prefill).

DSpine does not draft in batches: with 4 rows per stream it cut DSpine's deep drafts
short, and MTP accepted more per round. DSpine still drafts for a request that decodes
alone. Its rings do not see the rows decoded in a batch, which costs it some acceptance
afterwards but never changes the output.

### Inkling

`arch/inkling2/ink2_batch.h`. Up to 8 requests batch (`QZ_INK_SLOTS`, 8 batch slots
allocated at start) when the page pool is on and each request is greedy or uses a
supported sampler chain, and has no images unless the projector is loaded. The link may be
P2P or host memory. The round takes any stream count, one included.

1. **Enter.** The request restores its sequence and prefills up to its last prompt row,
   then moves into a batch slot: its conv history and SWA window are copied into the
   slot's own (each slot has 2048-row SWA rings, 160 MB per card), and its page table
   takes a reference on the live table's pages.
2. **Rounds.** One multi-stream verify runs every stream's rows in one pass over the
   weights, with attention per stream through its own page table and rings. Each stream's
   rows are its anchor plus its own DSpark drafts, up to 8 per stream.
   - **Up to 8 rows** in all (7 on a `QZ_VIRT=2` card, whose 30 blocks hold 7 rows' chain
     groups) run in the verify megakernel (`ink2_verify.h`).
   - **9 to 48 rows** (`QZ_INK_WMAX`, at most 64; `8` turns this off) run in the wide verify
     (`ink2_wide.h`): prefill's small-M GEMMs and grouped MoE, with per-stream conv, head
     post and attention. Its launches are captured as HIP graphs, one per row count, stream
     count and tap. More rows per round share each expert's weights among more tokens, so
     8 streams can still draft. Its sums run in another order than the verify's, so its
     greedy output is not bit-equal to solo ([Output](#output)).
   - **Rows per stream** follow each stream's acceptance over its last 32 rounds: the extra
     rows go to the streams whose next draft is most likely to be accepted, and the total
     is the one with the most expected tokens per round time (measured per row count, plus
     a draft per drafting stream). A stream's first round takes one row.
   - **Drafts** use each stream's own drafter context and Markov state. The greedy
     streams' drafts run together in one batched DSpark pass (`ink2_dsbatch.h`), which
     reads the drafter's weights once for all of them. Every verified row is written into its stream's drafter context, so a stream that
     returns to solo drafts with its whole history.
   - **Greedy streams** accept their leading drafts that match their rows' picks.
     **Sampled streams** draw their drafts from the drafter's distribution q, as solo
     does, and run the solo path's speculative sampling on their rows with their own
     chain and random numbers. Each one's q is saved right after its draft, because the
     next stream's draft overwrites the drafter's buffers.
   - **Growth.** A stream's pages grow from the pool as it advances.
3. **Leave.** Every accepted row is committed in its round, so a stream that ends is
   parked as it is: the slot's conv history and SWA window become the entry's blob, and
   its page references move into the entry.

### Qwen4

`arch/qwen4/qwen4_batch.h`. Up to 8 requests batch when the page pool is on and each
request is greedy or uses a supported sampler chain, and has no images unless the projector
is loaded. The round takes any stream count, one included.

1. **Enter.** The request restores its sequence (or prefills it, a joiner in pieces between
   the batch's rounds) through its second-last prompt row, then moves into a batch slot:
   its GDN and conv state, PLE history and MTP rows are copied into the slot's own, and its
   page table takes a reference on the live table's pages.
2. **Rounds.** Without batch drafting every stream verifies one row a round, all of
   them in one pass over the weights (the batch megakernel, `q4_verify<S>`).
   With the drafter (`QZ_Q4_WIDE_DF`) each stream drafts from its slot's own drafter
   context, all streams in one drafter pass, and a round with drafts runs as one **wide
   round** (`qwen4_wide.h`, a HIP graph per shape) with a base budget of 16 rows. Each stream gets an anchor,
   then each drafting stream gets a first draft. Remaining rows go to the likeliest
   next drafts (`QZ_Q4_DF_MIN`). With eight streams and high acceptance, the verifier
   can expand to 24 rows (`QZ_Q4_WIDE_R=16` disables expansion). Batch MTP
   (`QZ_Q4_WIDE_MTP=1`) gives each eligible stream one MTP proposal. Each head
   card runs the streams together in one grid (`QZ_Q4_MTP_FUSE`), then one vocabulary pass picks all
   their proposals (`QZ_Q4_MTP_HEAD`). See [configuration](configuration.md).
   A DFlash2 round with a sampled stream drafts
   only when a time model gives more tokens per ms. A stream whose
   drafter context is short (a fresh joiner) takes one row until it fills.
   - **Accept.** A draft is kept when it equals its row's pick, greedy or keyed sampled
     (see [Output](#output)).
   - **Growth.** A stream's pages grow from the pool as it advances.
3. **Leave.** The stream's pending MTP rows are filled in one batched pass, then it is
   parked: its pages move into the store entry, its recurrent state into the entry's blob.
   The last stream continues alone from its slot; it decodes on MTP until its drafter
   context holds `QZ_Q4SW_MIN_CTX` rows, then returns to DFlash2.

### Output

On Qwen3.8 each row of the multi-stream verify does the same arithmetic, in the same order, as the
solo DSpine verify. A batched greedy stream gives exactly its solo DSpine tokens, whatever
the batch size or its slot. Every row's top logit is bit-equal to the solo run's.

Solo decode has two kernel paths: the DSpine verify and the MTP cycle megakernel, which
the drafter switch uses when MTP is faster. These differ in summation order, so at a near
tie between the two top logits, a solo run can give different text depending on which
path decoded that token. A batched stream matches the DSpine path.

To compare batched with solo, start the server with `QZ_NO_SWITCH=1`. Where a request
moves between solo and the batch depends on when the others arrive.

On Qwen4 a batched stream gives exactly its solo tokens at every batch size, greedy or
sampled, with the DFlash2 drafter or MTP, and whatever the other streams are. Every row's
logits are bit-equal to the solo row's, and sampling is keyed (`QZ_Q4_KEYED`, on): the
token at index i is the Gumbel-max pick over the sampler chain's candidates with noise
hashed from (seed, i, token), a draw from the same distribution as the plain sampler's.
Drafts (MTP's, DFlash2's) are picked with the same noise and accepted when they equal the
pick, so they change only the speed. A seeded request repeats on a retry and across
yields (the scheduler keeps its seed for a keyed arch). With `QZ_Q4_KEYED=0` sampled
streams use speculative sampling, whose tokens depend on the rows a stream gets.

On Inkling, in rounds of up to 8 rows, a row's arithmetic depends neither on the round's
row count nor on the other streams, and the decode step is bit-identical to a verify row.
With `QZ_INK_WMAX=8` a batched greedy stream gives exactly its solo tokens, with or
without the drafter switch.

By default rounds go up to 48 rows, and the wide verify that runs them is the exception: its GEMMs and grouped MoE sum
in another order and quantize activations as `v * (1/d)`. Its logits differ from the
verify's by about 0.5-1 at the largest per row, up to 7 (`QZ_INK_MSCHK=2`, on code and
essays), and 1-7% of rows pick another top token, each time where the solo row's top two
logits were within 0.21. Greedy text then continues as a different, plausible answer.
This is the model's own sensitivity, not an error of the wide path: moving every
activation of the verify by one ulp before quantization gives the same picture (row
maxima 0.5-1, flips at margins under 0.2). Q8 activations and the experts' routing turn
last-bit differences into discrete steps, so a row either matches exactly or moves by a
few tenths.

### Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/bench/concurrent-dark.svg">
  <img src="images/bench/concurrent-light.svg" alt="Total tok/s against decoding streams on 2x MI50: Qwen3.8-27B 1-3 streams, Inkling-2-Mini 1-8 streams" width="880">
</picture>

Qwen, measured on two MI50s, Qwen3.8-27B Q8_0, at about 17-20k context:

| | ms per round | Tokens per round per stream | Total |
|---|---|---|---|
| Solo, MTP | — | 3.2-3.6 | 90-100 t/s |
| S=2 | 45.5 | 3.2 | 130-160 t/s |
| S=3 | 58 | 3.3 | 165-171 t/s |

Qwen4-35B-A3B Q8_0 with the DFlash2 drafter, greedy, short prompts, 256 tokens per stream
(`q4_dfbench`): 2 streams 300 t/s, 4 streams 378, 8 streams 478 in total. A 16-row wide
round takes 17.2 ms at position 276, 18.6 ms at 4116. Without the drafter (one row a stream): 1 / 4 / 6 / 8
streams about 200 / 322 / 348 / 376 t/s.

Inkling-2-Mini Q8_0 with DSpark, long answers (1400 tokens), total tokens per second, with
the default wide rounds and with 8-row rounds (`QZ_INK_WMAX=8`):

| Streams | Code, 8-row | Essays, 8-row | Code, wide | Essays, wide |
|---|---|---|---|---|
| 1 (solo) | 180 | 114 | 181 | 114 |
| 2 | 232 | 154 | 235 | 154 |
| 4 | 237 | 190 | 312 | 197 |
| 8 | 250 | 245 | 409 | 247 |

With 8-row rounds the round is almost all verify: about 24-28 ms for 3-4 streams with
drafts, 33 ms for 8 single rows, plus 2-4 ms of drafting, and with 8 streams no rows are
left for drafts. Wide rounds give each of 8 streams about 6 rows, which pays on code,
where drafts are accepted; essays accept few drafts, so they gain little.

## Logs

`QZ_SCHED_LOG=1` prints one `qz_sched:` line per prefill, stop for a joiner, resume, batch,
hand-off and finished request ([configuration](configuration.md#log)).

## Limits

- With all batch slots busy, or a request that cannot batch at the head of the queue, new
  requests wait: there is no time sharing beyond the slot count.
- A request that stops for a joiner right after a drafter switch may not leave a snapshot
  at its last position, so its resume recomputes a few hundred rows.
- On Qwen3.8 and Inkling a sampled request with a seed repeats when it runs the same way,
  but its draws depend on where it moved between solo and a batch and on its drafts. On
  Qwen4 it repeats anywhere (keyed sampling).
- Qwen3.8's verify gives each stream 4 rows. A stream in a long run of accepted drafts would go
  faster alone on DSpine.
- Inkling's sampled streams draft one at a time.
- NemoChonk does not batch: concurrent requests wait their turn.
