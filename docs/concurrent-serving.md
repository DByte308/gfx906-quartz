# Concurrent serving

An agent and its subagents send several requests at once. On Qwen, quartz serves them
together:

- **Time slicing.** Requests take turns in 2 s slices, so one long prefill or answer does
  not hold the others for its whole length.
- **Sequence store.** Each conversation keeps its KV pages and recurrent state between
  turns and between slices, so a resumed request does not prefill again.
- **Batched decode.** When 2-3 requests are decoding, they share one verify round.

Inkling queues its requests and runs each one to completion.

## The queue

`core/sched.h` is model agnostic. One engine thread per model owns both cards and runs
the requests. The C API submits a request and waits for it (`qz_submit`, `qz_wait`,
`qz_abort_id` in `capi.h`); the old blocking calls are a submit plus a wait. The server
runs one thread per HTTP request, each blocked in its own wait, and a client that
disconnects aborts only its own request.

The emit callback runs on the engine thread.

## Time slicing

A running request that has used its quantum (`QZ_SCHED_QUANTUM_MS`, 2000) while another
request waits **yields**:

1. The arch ends the generate at the next decode round or prefill chunk, as if it had
   reached `max_tokens`: the pending rows are committed and a snapshot is taken.
2. The request goes to the back of the queue.
3. When its turn comes, it resumes as a continuation: its prompt plus every token it has
   emitted, and the rest of its `max_tokens`. The sequence store binds the parked
   sequence, so only the last row is computed again.

The client sees one uninterrupted answer, and the stats are summed over the slices. A
greedy request gives the same tokens as an unsliced run. A sampled request keeps its
sampler's distribution, but each slice reseeds it, so its draws differ from an unsliced
run with the same seed.

An arch opts in with `supports_yield()`. Qwen yields from every decode loop (MTP, DSpine,
the switch, plain) and between prefill chunks. Image requests never yield.

## Sequence store

`core/seq_store.h`. K/V live in a pool of 64-row pages per card, addressed through a page
table. When a prompt is about to replace the resident sequence, that sequence is
**parked**: its pages keep a reference, and its recurrent state goes to host memory. When
a later prompt extends a parked history, it is **bound** again: its page table comes back
and its state is copied in. Parked sequences stay in VRAM while there are free pages, and
move to a host pool (`QZ_KV_HOST_GB`) when the pages are needed.

- **Keys.** An entry is keyed by its whole token history, so a later turn of the same
  conversation replaces it.
- **Owner tags.** These come from `x-session-id`, or from the start of the prompt. They
  keep sessions from evicting each other's snapshots.
- **Siblings.** A new subagent that shares its siblings' system prompt binds a parked
  sibling's pages up to where they diverge.
- **Eviction.** When space runs out, entries of finished requests that have been idle for
  a minute go first, then the least recently used. A yielded request is always saved,
  however few rows it has of its own, because it will resume.
- **Prefill progress.** A request that yields mid-prefill is saved at its last chunk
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

`arch/qwen35/mvs_batch.h`. The scheduler hands 2-3 requests to the arch as one **batch
slice** when:

- the requests are past their first slice (a new request always gets a solo slice first,
  which carries its prefill);
- the link is P2P, the target has an MTP layer, the page pool is on, and decode is not
  plain (`QZ_PLAIN`);
- each request is greedy, or uses a sampler chain the host sampler supports, has no
  images, and has a prompt of at least 32 tokens;
- `QZ_SCHED_BATCH` is not `0`.

A batch slice runs in three steps:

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
   completes at once: it does not wait for the others. The slice ends on the quantum,
   or when fewer than 2 streams remain; the streams still running continue later as
   continuations.

DSpine does not draft in batches: with 4 rows per stream it cut DSpine's deep drafts
short, and MTP accepted more per round. DSpine still drafts for a request that decodes
alone. Its rings do not see the rows decoded in a batch, which costs it some acceptance
afterwards but never changes the output.

### Output

Each row of the multi-stream verify does the same arithmetic, in the same order, as the
solo DSpine verify. A batched greedy stream gives exactly its solo DSpine tokens, whatever
the batch size, its slot or where the slices fall. Every row's top logit is bit-equal to
the solo run's.

Solo decode has two kernel paths: the DSpine verify and the MTP cycle megakernel, which
the drafter switch uses when MTP is faster. These differ in summation order, so at a near
tie between the two top logits, a solo run can give different text depending on which
path decoded that token. A batched stream matches the DSpine path.

To compare batched with solo, start the server with `QZ_NO_SWITCH=1`, and use
`QZ_SCHED_QUANTUM_ROUNDS` so the slice boundaries don't depend on timing.

### Speed

Measured on two MI50s, Qwen3.8-27B Q8_0, at about 17-20k context:

| | ms per round | Tokens per round per stream | Total |
|---|---|---|---|
| Solo, MTP | — | 3.2-3.6 | 90-100 t/s |
| S=2 | 45.5 | 3.2 | 130-160 t/s |
| S=3 | 58 | 3.3 | 165-171 t/s |

## Logs

`QZ_SCHED_LOG=1` prints one `qz_sched:` line per prefill, yield, resume, batch slice and
finished request ([configuration](configuration.md#log)).

## Limits

- A request that yields right after a drafter switch may not leave a snapshot at its last
  position, so its resume recomputes a few hundred rows.
- Prefill slices take turns like decode slices, so a short request's first token can wait
  behind other requests' prefill chunks.
- The verify gives each stream 4 rows. A stream in a long run of accepted drafts would go
  faster alone on DSpine.
- Inkling has no time slicing, sequence store or batched decode yet. Its arch has to yield
  (`supports_yield()`) before the scheduler can batch it.
