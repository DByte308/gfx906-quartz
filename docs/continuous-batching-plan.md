# Continuous batching everywhere: plan

Goal: (1) no time slices: no quantum, no yield, no requeue; (2) continuous batching for
every request on every model; (3) image requests in batches.

**Status (2026-12-11): done on all three models; Qwen4's performance track through piece 11.**
- Steps A-E: no time slices; every model runs the step loop (Qwen4, Qwen3.8, Inkling),
  with interleaved prefill and images in Qwen4 batches.
- Qwen4 performance track: up to 8 streams; wide rounds of up to 16 rows (24 built, off:
  piece 8); DFlash2 drafts for greedy and sampled streams in one drafter pass; the
  sequence store keeps parked streams' rows for the next turn.
- Qwen4 output is the same solo and in any batch, greedy and seeded sampled (keyed
  sampling, 2026-12-11). Known differences, near-ties, not bugs: the store's second turn
  against a recomputed prefill (a word), and prompt chunks through the verify rounds
  (`QZ_Q4_PF_WIDE`) against the prefill kernels.

## Target design: the step loop

One engine thread runs a loop of steps over a fixed set of slots (Qwen4: 8).

- **Admit.** A queued request takes a free slot when one is free and the page pool has
  room for it. Otherwise it waits in the queue (FIFO). Nothing is preempted: a request
  keeps its slot until it ends.
- **Prefill.** At most one slot prefills at a time, one chunk per step (a row budget, e.g.
  512-2048 rows). The decoding slots wait at most one chunk, never a whole prompt.
- **Decode.** One round for every decoding slot: S = 1 runs the solo fast path (MTP,
  DFlash2, switch); S >= 2 runs the batched verify.
- **Emit / end.** Tokens go out per stream with the solo rules. A stream that ends parks its
  sequence in the store (for the next turn of its conversation) and frees its slot.
- **Exclusive work** (image encode, vision attach) runs between steps, never blocked by a
  batch.

What stays: the sequence store and prefix cache (between turns of a conversation), page
pool, per-slot state. What goes: the quantum, the watchdog's yields, `yield_flag`,
`supports_yield`, stop 5 requeues, `QZ_SCHED_QUANTUM_MS` / `_ROUNDS`, `QZ_QWEN4_YIELD`,
the "solo first slice" rule, park/resume on solo <-> batch transitions.

Trade-off accepted: with all slots busy, a new request waits for a slot to free (no time
sharing beyond the slot count).

## Phases

Qwen4 first, then Qwen3.8, then Inkling. Phases 3 and 4 are merged (below). Each phase ends with a short GPU gate (one server
start, 1-2 min).

### Phase 1 - Qwen4: interleaved prefill

A joiner's prefill runs in chunks between batch rounds instead of all at once in its enter.
Today the prefilling request works on the live state (`C.recurrent`, the live page table)
and the batch on slot state (`slot_recr`, `slot_ptab`), so the two can alternate: one
prefill chunk on live, one batch round on the slots, until the prompt is done; then
`take_slot` moves it into the batch.

Gate: greedy batch == solo with a long joiner; the running streams' largest gap between
tokens is about one chunk, not the whole prefill.

Status (2026-12-10): done. `qz_ctx::batch_tick` (core/batch.h) runs one round of the
running streams during an enter and says whether one ran; Qwen4's chunk hook splits a
chunk into `QZ_Q4_PF_SUB` rows (default 1024) only while a stream decodes; `batch_step`
runs S = 1 on the 1-row cycle; continuations enter before new requests; a stream that
ends during an enter completes at once (`batch_left` hold) and parks after it. Gates
passed, all exact: 1 and 4 decoding streams plus an 8k joiner, a stream ending during an
enter, a joiner or a running stream whose client leaves, a joiner with a partial prefix
hit, yields cutting enters (`QZ_SCHED_QUANTUM_ROUNDS=24`).

| Piece | Joiner's enter | Running stream's largest gap |
|---|---|---|
| none (before) | ~2.7 s | 4.1 s |
| 512 | 4.2 s | 0.29 s |
| 1024 | 3.4 s | 0.45 s |
| 2048 | 2.95 s | 0.77 s |

Left: the pieces cost prefill speed (a sync per piece, smaller GEMMs); with slices still
on, rounds in enters move slice boundaries and with them a seeded sampled stream's
reseeds (phase 4 removes both).

### Phase 2 - Qwen4: images in the batch

- Per-slot `rope_shift` and `rope3` (the image positions) in the batch rows, instead of the
  engine-wide `set_mm`; `rope3` lives with the sequence (slot, park blob).
- Image rows held on the cards for the request's whole prefill, so an image request
  prefills in chunks and no longer needs `req_img` (never yield).
- `batchable()` accepts images.

Gate: an image request decoding in a batch gives its solo greedy tokens; text streams
beside it unchanged.

Status (2026-12-10): done. Per-slot `rope_shift` / `rope3` (copied at `take_slot`, bound
at the rows' rebind); the batched verify ropes each row at its own request's shift (it
used row 0's for every row, so a text stream behind an image one roped wrong); the batch
enter passes the request's images; image requests yield (the resume's generate rebuilds
the image rows and rope); the store keeps image sequences (`qz_seq_swap_hooks::images`,
Qwen4 only) and a batch stream parks under its image-aware row keys; a queued image
encode yields the running slice at once. Gates passed with yields every 24 rounds: an
image joiner with two text streams, a text request arriving while an image one decodes
alone, two image + two text streams; all equal their solo runs. Phase 1's edge cases
still pass.

Left for phase 3: the batch's MTP catch-up (`flush_slot_mtp`, the prefill's `mtp_fill`)
ropes an image stream's MTP keys without its shift, which only lowers its draft
acceptance once it is back to solo decode.

### Phase 3+4 - Qwen4: the step loop (merged)

Phase 3 alone (solo <-> batch without parking, on the slice path) would build glue through
`generate()`, the store and the slice resume that phases 4 and 7 delete, for 50-80 ms per
transition (a leave ~28 ms, an enter ~18 ms; the pages stay in VRAM, the recurrent blob
goes through the host). The slices cost more: every 2 s a batch leaves and re-enters all
its streams (~75 ms, ~4%). So the two are one phase, built in pieces on the batch driver:

1. A batch is the loop: no quantum ends it (a queued batchable request joins between
   rounds or waits for a slot; only a request that cannot join ends it on the quantum),
   and exclusive work (an image encode) runs between its rounds. The arch opts in
   (`batch_steps`, core/sched.h `run_fns`).
2. The last stream: slot -> live in VRAM, it continues on the solo fast path (MTP,
   DFlash2, switch) - the batch decodes 1 token per stream per round, no drafts, so a lone
   stream must go back to solo for its speed.
3. A solo stream: live -> slot in VRAM when a second request arrives (its yield takes no
   park), so the two decode together at once.
4. DFlash2: batching allowed with the drafter (`max_batch()` is 1 with `fast_draft`
   today); a stream back to solo rebuilds its drafter context.

Gate per piece: one short run, greedy exact against solo refs on the same server.

Status (2026-12-10): piece 1 done. Two 300-token streams and an image request arriving at
1 s: one batch for the whole 2.6 s (past the 2 s quantum), the encode between rounds,
the streams' largest gap 0.09 s, all equal their solo runs.

Piece 4 done (pieces 2-3 wait for the loop to replace `generate()`: a resume always
restores a host snapshot today, so an in-VRAM hand-off needs a new live-resident path in
the prefix cache and the carried round, for 50-80 ms a transition). With the DFlash2
drafter loaded, Qwen4 batches (it did not at all before: `use_batch`, `max_batch()` and the
page pool were off with the drafter). With batching on every prefill takes the store's
path; the drafter's context window restarts at the restored row and refills from the
chunks and the MTP rounds, and the switch promotes to DFlash2 only once it holds
`QZ_Q4SW_MIN_CTX` rows (128). The switch loop yields at its round boundary. Gates: two
streams + an image joiner, one batch, largest gap 0.18 s; a stream alone after the batch
resumes on MTP and is back on DFlash2 128 rows later. Exactness: the batch gives the MTP
path's tokens; with the drafter, solo also runs wider rounds (DFlash2, prompt lookup) whose
rows differ in the last bits, so a batched stream can differ from its solo run at a near
tie, as on Qwen3.8.

Batching is on by default since `bf09d9a` (`QZ_QWEN4_YIELD=0`, since removed with the
slices, turned slicing and batching off). A batch stream decodes 1 token a round (no drafts), so per-stream speed in a batch is
well below solo DFlash2: that is the performance track below, not this plan's goals.

## Remaining, in order (realigned 2026-12-10)

Goal 1 (no slices) is blocked on one thing: every solo <-> batch move still parks through
the host and needs a yield. The steps:

### A - Qwen4: solo <-> batch without parking

- **Batch -> solo.** The last stream leaves its slot as the live state in VRAM (its slot's
  recurrent state, MTP hidden and page table become the live ones, nothing to the host);
  its continuation's generate takes it as is and starts at the decode (the last row as the
  prefill tail computes it). If another request runs first, the hand-off is parked then.
- **Solo -> batch.** A solo stream that stops for a joiner leaves its live state resident;
  its batch enter takes the slot from live with no restore.
- Gate: one short run, greedy exact against solo refs, no park and no host snapshot in the
  log at either transition.

Status (2026-12-10): batch -> solo done. The batch's last stream (`qz_bstream::hand`) keeps
its slot instead of parking (its MTP rows flushed as the park does); its continuation's
store-path prefill adopts it (`adopt_hand`: the slot's pages become the live table, its
recurrent state and MTP hidden copied on the cards, then `prefill_tail` as any resume);
any other request or batch first parks it (`park_hand`). Gate: A 300 + B 100 greedy, A
continues alone from its slot at 186, both equal their solo runs; with the drafter the
same hand-off runs clean.

Solo -> batch, measured: the yield's snapshot is ~70 MB (35 MB a card), ~5 ms down and back;
the 69 ms batch enter is mostly the joiner's prefill and first round. The host trip is not
worth a live-resident path in the prefix cache; what goal 1 needs there is structural (the
solo generate stopped for the joiner without a requeue), which is step B.

### B - Qwen4: the loop's own rules (phase 4's gate)

Admission by slots and pages, abort per stream, no quantum anywhere for Qwen4 (a solo
request no longer yields on the quantum either: a new request joins it as in A). Gate:
greedy batch == solo, seeded sampled repeat, abort during prefill and decode, 9 requests
on 8 slots.

Status (2026-12-10): done, except the seeded sampled repeat.
- A solo Qwen4 request no longer yields on the quantum for a request that can join it (the
  arrival makes it yield at once); only a request that cannot batch still ends a slice.
- A joiner's own abort reaches its prefill (`qz_ctx::enter_abort`; `qz_abort_id` only flags
  a batch member).
- Fixed: a stream that ended in a joiner's prefill ticks (completed there, its caller
  possibly gone) ran one more round after the join and called its freed emit callback (a
  segfault when a client disconnected during another request's join). The loop drops ended
  streams again after the join.
- Gate (`q4_rules.py`, one start, no drafter): 9 greedy requests on 8 slots, the 9th joins
  when one ends, all equal their solo runs; a decode abort and a joiner abort mid-prefill
  beside a running stream, which equals its solo run.
- Open: a seeded sampled request is not reproducible across schedules. Its draws depend on
  where its slices fall (each slice reseeds) and on solo speculative vs batch decode. A fix
  needs draws keyed by (seed, position); it belongs with E, when slices go.

### C - Qwen3.8 onto the loop (was phase 5)

Status (2026-12-10): done.
- `batch_steps`: no quantum ends a Qwen3.8 batch; an image encode runs between its rounds; a
  4th batchable request waits for one of the 3 slots.
- A joiner's own abort reaches its prefill (`enter_aborted`, also between its pieces).
- The last stream keeps its slot and its continuation adopts it (`qz_pcache::hooks::adopt`, a
  core hook: the cache starts at P - 1 as a restore there would; Qwen3.8 binds the slot's
  pages as the live table and copies its GDN state on the cards). Any other run parks it
  first. `QZ_BATCH_HAND=0` turns the hand-off off (every arch).
- Gate (`q35_steps.py`, one start): A 300 + B 100: A continues alone from its slot, and its
  text equals the park path's (`QZ_BATCH_HAND=0`) for both streams. Both differ from the
  all-solo run at a near tie (solo DSpine's wide rounds vs the batch's MTP, as Qwen4 with
  its drafter). Z beside a decode abort and a joiner abort mid-prefill equals its solo run.
  An image request arriving during a 2-stream batch: encoded between rounds, joins, answers.
- Fixed: a long joiner arriving while one stream decodes alone stalled it for the whole
  prefill (the verify takes 2+ streams). A lone stream's round now runs the 2-stream verify
  with a ghost (`qz_mvb_ghost`): slot 1, a fresh copy of the stream's GDN state, replay ring
  (set 3) and page table, with private copies of the pages the round writes (a row's
  arithmetic depends on its slot: on shared pages the ghost's K/V raced the stream's reads).
  Its outputs drop. `QZ_Q35_GHOST=0` turns it off. Gate (`q35_lone.py`): a 10k joiner
  beside a lone stream, 12 rounds during the 15 s prefill, no ghost mismatch.
  Qwen3.8's prefill runs ~700 t/s, so a 1024-row piece is a ~1.3 s gap between the lone
  stream's rounds; `QZ_Q35_PF_SUB=256` makes it 0.44 s at +30% prefill time.

### D - Inkling onto the loop (was phase 6)

### D status (2026-12-10): done

- `batch_steps`: no quantum ends an Inkling batch; an image encode runs between its rounds.
- A joiner's own abort reaches its prefill (`enter_aborted`, between its pieces too).
- The last stream keeps its slot and its continuation adopts it (`hooks::adopt`): the
  slot's pages become the live table, its conv history and SWA window (rows f - 1023 ..
  f - 1) are copied to the live ones and marked, then the last-row step rebuilds the
  drafter's g as on any resume. Any other run parks it first. Inkling's round takes any
  stream count, so a lone stream decodes during a joiner's prefill without a ghost.
- Gate (`ink_steps.py` = `q35_steps.py` on `scripts/inkling-server.sh`, `QZ_INK_WMAX=8`, one
  start): A 300 + B 100: A continues alone from its slot, both equal their solo runs; Z
  beside a decode abort and a joiner abort mid-prefill equals its solo run; an image request
  arriving during a 2-stream batch is encoded between rounds and joins.

### E - remove the slice machinery (was phase 7)

### E status (2026-12-10): time slicing removed

- Gone: the quantum and its watchdog thread, round-robin requeues, `QZ_SCHED_QUANTUM_MS`,
  `QZ_SCHED_QUANTUM_ROUNDS`, `QZ_QWEN4_YIELD` (and Qwen4's one-at-a-time fallback).
- FIFO: a batch and its joiners take only the batchable requests contiguous from the head;
  a request that cannot batch is never passed over. No clock preempts anything.
- What stays, as an event: a solo request stops at its next round when a batchable request
  reaches the head (it goes back to the front and the two batch) or an encode is queued.
  The solo decode is still each arch's generate loop, so moving solo -> batch needs that
  stop (stop 5, the continuation, its park/restore ~5 ms on Qwen4). Removing it means
  rewriting the three solo decode loops as steps of the batch loop (not planned).
- Fixed on the way: a park with the vision projector loaded took up to 1 s (a fresh
  `MADV_HUGEPAGE` mapping per park, and THP defrag "madvise" compacted on its faults); the
  store no longer asks for huge pages and keeps up to 4 freed blocks of the same length.
  9 on 8 slots with vision: 4.9 -> 2.7 s, the slowest park 1070 -> 28 ms.
- Seeded sampling: repeatable when the requests arrive the same way (now that FIFO fixes
  the order). Across different arrivals it differs: solo samples speculatively and the
  batch one token a round. Making both the same draws needs a sampler redesign
  (position-keyed noise shared by drafter and target).
- Gates: Qwen4 (`q4_rules.py`, vision on: 9 on 8 slots, aborts, seeded repeat, an image
  arriving while a request decodes alone), Qwen3.8 (`q35_steps.py`: only the known batch
  vs solo near ties), Inkling (`ink_steps.py`, `QZ_INK_WMAX=8`: all equal solo).

## Performance track: drafts in Qwen4 batches

After A-E: DFlash2 (or MTP first) drafts per stream inside the batch rounds, as Qwen3.8
(MTP, 4 rows a stream) and Inkling (DSpark per stream) already do. Today a batched stream
gets 1 token a round against ~2.5 solo with DFlash2 (sampled, 400 tokens: 2 streams 117 t/s
each, 4 streams 64-76 each, solo 210).

Priced 2026-12-10 (`QZ_Q4_MSCHK=2`, pos 4116, ms per round; Bd = distinct streams):
solo T2 7.98, T4 10.46, T8 15.04, one MTP draft 0.71; batch Bd2 8.26, Bd4 11.60, Bd6 15.07,
Bd8 19.07 (8 rows is the megakernel's cap). Solo MTP takes ~1.95 tokens a round (the
draft almost always accepted); DFlash2 3.0-3.4 at ~16.7 ms a round, so its drafter is
~2 ms a stream, and the solo switch often goes back to MTP.

| streams | plain rows (t/s) | + 1 MTP draft each (t/s) | + DFlash2, T4 each (t/s) |
|---|---|---|---|
| 2 | 8.26 ms (242) | 11.6 + ~1 ms (~310, +28%) | ~18 + 4 ms (~245, +0%) |
| 3 | 9.98 ms (300) | 15.1 + ~1 ms (~365, +21%) | no rows |
| 4 | 11.60 ms (345) | 19.1 + ~1 ms (~390, +12%) | no rows |
| 5-8 | | no rows left | |

A draft row costs about what a stream row costs (~1.7 ms), so the draft that pays is the
one accepted almost every time: MTP's first. DFlash2's deeper rows give ~0.3-0.5 tokens
each for the same row cost plus its drafter. Both need the batched verify to take several
rows per stream (each slot's rows causal in its own block, its GDN state staged per row
and rolled back to the accepted row, as the solo T2 verify does), bit-equal to solo T2.

Why Inkling's drafts pay in a batch and this pricing says Qwen4's would not: the table
assumes the 8-row megakernel (~1.7 ms a row). Inkling runs rounds over 8 rows in a wide
verify built from its prefill kernels (`ink2_wide.h`: small-M GEMMs, grouped MoE, its own
split flash attention, a small-M router, HIP graphs per shape), where a row costs far less,
so 8 streams can each draft ~6 rows; it also drafts every stream in one DSpark pass
(`ink2_dsbatch.h`), keeps each slot's drafter context in the page pool, and gives rows to
the streams whose drafts are accepted. With 8-row rounds only, Inkling's drafts gain
little too (4 streams 237 t/s vs 232 at 2).

Qwen4's prefill chunk at small M (`QZ_Q4_MSCHK=2` P shapes, `QZ_Q4_PFPROF`), ms:

| rows | at pos 276 | at pos 4116 | PLE | GDN (30 layers) | attention (10) | exchanges | MoE (40) |
|---|---|---|---|---|---|---|---|
| 8 | 53.9 | 84.1 | 0.6 | 15.1 | 40.6 | 3.0 | 23.6 |
| 64 | 74.3 | 104.4 | 0.6 | 18.3 | 43.0 (12.0 at 276) | 3.0 | 38.0 |

A row costs ~0.36 ms (0.26 of it MoE), a fifth of the megakernel's, but the fixed cost is
4x a whole 8-row batch round (19 ms): attention runs `p4_flash2` on (m + 63) / 64 x 8 = 8
blocks, each scanning the whole context (it grows with the position); MoE ~0.6 ms a layer
at 8 rows (~5x its weight traffic: single-block sort and tile kernels, a long launch chain);
GDN ~0.5 ms a layer. A Qwen4 wide verify (as Inkling's) needs those fixed costs near the
megakernel's: split-K small-M attention (with the QSA indexer), a short small-M MoE chain,
GDN with per-row states kept for the rollback, the whole round in a HIP graph. Then a slot
drafter context for DFlash2 (its ring is the live sequence's only), a batched propose
across streams, and rows given by acceptance.

Wide verify, piece 1 (attention, 2026-12-10): not from the prefill kernels but from the
graph verifier's (`qwen4_verify_graph.h`), which already run small rounds split-K. The
wide kernels (`qwen4_wide.h`, `q4w_attn`) take each row's own position and args (its
slot's page table, rope shift, buffers), rows grouped by stream (at most 8 a stream: the
indexer scoring shares a stream's key tiles), and call the same device functions.
`QZ_Q4_MSCHK=4` reruns the last attention layer of a T8 round through them with the rows
as 1, 2 and 8 streams on separate page tables: every row's output bit-equal to the graph
verifier's, at pos 276 (dense) and 4116 (indexed). 8 rows: 0.04 ms a layer at 276, 0.14-0.18
at 4116 (the prefill path: ~3.5 ms a layer).

Profiles for the rest of the round (2026-12-10). Prefill chunk at 4116, ms over the round
(`QZ_Q4_PFPROF`): rows 8 / 64: hyper-connection mix 15.6 / 17.6, GDN projections 5.7 / 6.0,
GDN output 2.9 / 3.2, router 3.3 / 3.8, MoE sort and tiles 1.9 / 2.1, experts gate+up
7.2 / 15.8, down 2.8 / 6.1. The graph verifier, T4 / T8 at 4116 (`QZ_Q4_MSCHK=5` with
`QZ_NO_GRAPHS=1`, run directly): total 13.5 / 17.8; mix 2.7 / 3.7, GDN qkvz 0.7 / 0.9, GDN
step 1.2 / 1.7, GDN out 0.5 / 0.6, attention 1.8 / 2.2, router 0.9 / 1.4, top-k 0.6 / 0.6,
experts gate+up 1.5 / 2.2, down 1.5 / 2.4, exchanges 1.1 / 1.3, head 0.4, PLE 0.4.

So the wide verify is the graph verifier's kernels made multi-stream (as the attention),
not the prefill's: at 8 rows the prefill GEMMs are 3-6x slower on every dense step, and its
experts only reach their floor at 64 rows. The graph verifier's marginal row is ~1.07 ms:
experts 0.39 (more rows touch more experts: weight reads, inherent), mix 0.24, GDN step
0.125 (one stream's rows in sequence; separate streams run in parallel), router 0.11.
Its kernels hold at most 8 rows (a wave per row, the expert dedup in one wave, 8 rows of
activations in LDS); past 8 they need the dedup over up to 256 (row, expert) pairs and
gate/up in row groups (32 rows of activations do not fit in LDS).

Projection from those numbers (fixed ~7.7 ms + ~0.55 ms a row + experts by their union):
16 rows ~24 ms, 32 rows ~38 ms (the 8-row batch round today: 19 ms). With DFlash2 (a
stream's tokens a round guessed at 2.6 with 4 rows, 3.3 with 8) and a batched drafter
(~3-4 ms): 8 streams x 4 rows ~495 t/s vs 420 plain (+18%); 8 x 2 ~500 (+19%); 4 x 4
~385 vs 345 (+12%); 2 x 8 ~250 vs 242 (+3%). Inkling gains more from its wide verify
because its 8-row kernel costs ~4 ms a row against Qwen4's ~2.4.

Wide verify, piece 2 (MoE, 2026-12-10): the graph verifier's MoE kernels templated on the
rows a launch holds (`q4_vws<NT>`, up to 16) with a runtime row count, the expert dedup
block-wide past 8 rows (`q4w_moe`). `QZ_Q4_MSCHK=4`: 16 and 12 rows (two input sets in one
launch) bit-equal per row to the 8-row kernels. Measured, 40 layers, card 0 (ms):

| rows | router | top-k | experts gate/up | quant | experts down | total |
|---|---|---|---|---|---|---|
| 8 | 1.28 | 0.54 | 2.8 | 0.4 | 2.6 | 7.6 |
| 16 | 2.5-3.1 | 1.3 | 5.8-6.7 | 0.5 | 9.5 | 20.2 |

16 rows in one launch cost more than two 8-row launches (15.2): down holds the 16 rows'
activations in LDS (35 KB, one 4-wave block per CU against three at 8 rows), the router is
per-row compute, gate/up follows the experts the rows touch (~2x). Even at its floor
(~2x the weight reads, ~10.5 ms for 16 rows) a 16-row round lands near 26 ms, and as
measured near 31 ms: 8 streams x 2 rows with DFlash2 ~390-465 t/s against 420 plain, 4 x 4
~300-360 against 345. The projection above (24 ms) assumed the experts' cost grows only
with their union; on these kernels a row's compute grows with it too.

Wide verify, piece 2b (16-row MoE scaling, 2026-12-10): optimized the `VT > 8` MoE path
(`k_v8_moe_topk_dedup`, `k_v8_moe_geue_wide`, `k_v8_moe_down_wide`) while keeping the 8-row
path untouched and all per-row outputs bit-exact (`QZ_Q4_MSCHK=4`: `R16:= R12:=` and
`q4 mschk ok` at pos 276 and 4116):
- `k_v8_moe_topk_dedup` (`VT > 8`): replaced the O(128^2) dedup loop with O(1) per-pair
  `atomicMin` into `s_first[NE]` + parallel `uslot`/`umask` scatter (1.30 -> 0.69 ms).
- `k_v8_moe_geue_wide`: dropped `s_as` (4 KB) from LDS (read from L1/L2) so `s_aq` (32,768 B)
  fits 2 blocks/CU (16 waves/CU vs 8), reaching 638-646 GB/s (5.83 -> 5.28 ms at pos 4116).
- `k_v8_moe_down_wide`: split 16 rows into two 8-row halves (`dim3(128, 2)` x 256, compacting
  `nu` per half) so `s_aq` + `s_as` + metadata fit in 19.25 KB LDS -> 3 blocks/CU (12 waves/CU)
  with 0 spills and 2-ahead `ld_exp` prefetch intact (9.52 -> 4.55 ms at pos 4116).

Before / after (40 layers, card 0, ms):

| pos | rows | state | nu | router | topk | gu | quant | down | total |
|---|---|---|---|---|---|---|---|---|---|
| 276 | 8 | before | 40.2 | 1.28 | 0.54 | 2.90 | 0.43 | 2.61 | 7.75 |
| 276 | 8 | after | 40.2 | 1.92 | 0.55 | 2.90 | 0.42 | 2.59 | 8.38 |
| 276 | 16 | before | 79.2 | 2.48 | 1.29 | 5.95 | 0.48 | 9.62 | 19.82 |
| 276 | 16 | after | 79.2 | 2.74 | 0.70 | 5.46 | 0.51 | 4.66 | 14.06 |
| 4116 | 8 | before | 37.9 | 1.28 | 0.54 | 2.80 | 0.43 | 2.57 | 7.62 |
| 4116 | 8 | after | 37.9 | 1.27 | 0.55 | 2.78 | 0.42 | 3.18 | 8.20 |
| 4116 | 16 | before | 75.6 | 2.49 | 1.30 | 5.83 | 0.48 | 9.52 | 19.62 |
| 4116 | 16 | after | 75.6 | 2.71 | 0.69 | 5.28 | 0.51 | 4.55 | 13.74 |

Weight bytes and achieved bandwidth (40 layers, 1 card, pos 4116):
- `router` (`gs` + `us` + `router` + `sgw` = 128.8 MB): 100.6 GB/s at 8 rows (1.28 ms),
  47.5 GB/s at 16 rows (2.71 ms; bound by per-row compute at 136 VGPRs and `mixed` L1 misses).
- `gu` (`ge` + `ue` = 1.114 MB/expert): 1,689 MB / 2.80 ms = 603 GB/s at 8 rows (`nu = 37.9`);
  3,369 MB / 5.28 ms = 638 GB/s at 16 rows (`nu = 75.6`, HBM2 bandwidth-bound).
- `down` (`de` + `ds` = 557 KB/expert): 867 MB / 2.57 ms = 337 GB/s at 8 rows; 1,707 MB logical /
  4.55 ms = 375 GB/s at 16 rows (bound by 2-half weight reads + 256-block tail on 60 CUs).
- 16 rows is now 13.74 ms vs 15.24 ms for two 8-row launches (-10%), but 1.74 ms above the 12.0 ms
  target because `gu` (3.37 GB at 638 GB/s) and `down` (1.71 GB at 375 GB/s) alone take 9.83 ms,
  and bit-exactness forbids split-K.

Wide verify, piece 2c (ISA-driven router and down optimization, 2026-12-10): reworked the
16-row `router` (`k_v8_moe_gsus_router_wide`) and `down` (`k_v8_moe_down_wide`) kernels via
gfx906 ISA inspection (`llvm-objdump` / `llvm-readelf` on `qwen4_model.o`), reaching
**11.58–11.68 ms** at pos 4116 (below the 12.0 ms must target; -2.16 ms / -15.7% vs piece 2b).
All bit checks (`q4 wide moe ... ok R16:= R12:=`, `q4 mschk ... ok`, `q4 wide attn ... ok`)
pass at pos 276 and 4116, and all five 8-row MoE kernels (`VT = 8`) compile to 100%
instruction-for-instruction identical ISA and metadata.

Per-kernel timings before / after (40 layers, card 0, ms; two runs each):

| pos | rows | state (run) | nu | router | topk | gu | quant | down | total |
|---|---|---|---|---|---|---|---|---|---|
| 276 | 8 | before (r1 / r2) | 40.2 | 1.28 / 1.28 | 0.55 / 0.55 | 2.90 / 2.90 | 0.43 / 0.43 | 2.60 / 2.60 | 7.76 / 7.75 |
| 276 | 8 | after (r1 / r2) | 40.2 | 1.27 / 1.28 | 0.55 / 0.55 | 2.90 / 2.89 | 0.42 / 0.42 | 2.60 / 2.60 | 7.75 / 7.74 |
| 276 | 16 | before (r1 / r2) | 79.2 | 2.69 / 2.69 | 0.69 / 0.69 | 6.06 / 5.44 | 0.51 / 0.51 | 4.60 / 4.62 | 14.54 / 13.95 |
| 276 | 16 | after (r1 / r2) | 79.2 | 1.29 / 1.94 | 0.69 / 0.70 | 5.48 / 5.74 | 0.46 / 0.46 | 4.45 / 3.92 | 12.37 / 12.76 |
| 4116 | 8 | before (r1 / r2) | 37.9 | 1.28 / 1.28 | 0.55 / 0.55 | 2.79 / 2.80 | 0.43 / 0.43 | 2.57 / 2.57 | 7.62 / 7.63 |
| 4116 | 8 | after (r1 / r2) | 37.9 | 1.28 / 1.29 | 0.55 / 0.56 | 2.80 / 2.80 | 0.42 / 0.43 | 2.58 / 2.58 | 7.63 / 7.66 |
| 4116 | 16 | before (r1 / r2) | 75.6 | 2.72 / 2.71 | 0.70 / 0.70 | 5.29 / 5.30 | 0.51 / 0.52 | 4.56 / 4.57 | 13.78 / 13.79 |
| 4116 | 16 | after (r1 / r2) | 75.6 | 1.30 / 1.33 | 0.70 / 0.71 | 5.35 / 5.37 | 0.47 / 0.47 | 3.76 / 3.80 | 11.58 / 11.68 |

ISA metadata and achieved bandwidth (pos 4116, 16 rows, 40 layers, card 0):

| kernel | state | grid × block | VGPRs | SGPRs | LDS (B) | waves/SIMD | spills | unique bytes | ms (r1/r2) | GB/s |
|---|---|---|---|---|---|---|---|---|---|---|
| router | before | 97 × 256 | 136 | 84 | 0 | 1 | 0 | 128.8 MB | 2.72 / 2.71 | 47.4 |
| router | after (`_wide`) | 97 × 512 | 64 | 84 | 18,432 | 4 | 0 | 128.8 MB | 1.30 / 1.33 | 98.0 |
| down | before (`_wide`) | (128,2) × 256 | 46 | 42 | 19,720 | 5 (3 blk/CU) | 0 | 1,707 MB | 4.56 / 4.57 | 374 |
| down | after (`_wide`) | (64,2) × 512 | 37 | 46 | 19,720 | 6 (3 blk/CU) | 0 | 1,707 MB | 3.76 / 3.80 | 452 |

Iteration log (pos 4116, 16 rows; all iterations `ok R16:= R12:=`):
- `D1`: single-pass `512 × 64`, 2 KB LDS (`s_down`), `aq`/`as` global — 27 VGPRs, 2 KB LDS, 8 w/SIMD; `qz_sptr` on `ws->` emitted 16 `flat_load`s + serialized `vmcnt(0)` stalls -> 9.04 ms (reverted).
- `D2`: `512 × 64`, 5.6 KB LDS (metadata + `s_down`), `buffer_load` for `aq`/`as` — 32 VGPRs, 5.6 KB LDS, 3 w/SIMD; 1 `flat_load`, `if (do_pf)` branch still forced `vmcnt(0)` -> 6.56 ms (reverted).
- `D3`: D2 + 4-expert batched `buffer_load_dwordx4` — 35 VGPRs, 5.6 KB LDS; 4× loads issued back-to-back, but 65k `aq`/`as` VMEM loads/layer (3.35 GB L1/L2 traffic) stalled `while (m)` -> 6.62 ms (reverted).
- `D4`: single-pass `128 × 256`, 32,768 B LDS (`s_aq` only), `r_down[16]`, 4-batch — 53 VGPRs, 32 KB LDS (2 blk/CU = 8 w/CU); `ws->umask`/`uslot`/`wts` compiled to serialized `global_load`s + 8-block tail -> 11.89 ms (reverted).
- `D5`: `(64,2) × 512` (128 blocks), 19.25 KB LDS (all acts + metadata in LDS), 4-batch — 44 VGPRs (5 w/SIMD = 2 blk/CU = 120 cap + 8-block 2nd-wave tail) -> 4.73 ms (reverted).
- `D6`: `(64,2) × 512`, 19.25 KB LDS, 2-batch + `__launch_bounds__(512, 3)` — 34 VGPRs (7 w/SIMD = 3 blk/CU = 180 cap ≥ 128, zero 2nd-wave tail) -> 3.83 ms (kept).
- `D7`: `(86,2) × 384` (172 blocks) to reduce CU imbalance — 34 VGPRs, 19.25 KB LDS; 6 waves/block uneven on 4 SIMDs + 34% more prologue LDS copies -> 4.89 ms (reverted).
- `D8` (final `down`): D6 + unconditional ping-pong 1-ahead prefetch (`k+2 < nu` peeled) — 37 VGPRs, 46 SGPRs, 19,720 B LDS, 0 spills; true `s_waitcnt vmcnt(2)` overlaps HBM loads with `ds_read`+`v_dot4`+DPP -> **3.69–3.80 ms** (kept).
- `R1`: `k_v8_moe_gsus_router_wide`, `193 × 256` (2×8 row halves on adjacent waves), hoisted `xbuf[8]` — 64 VGPRs, 0 LDS, but 14 VGPR spills + 16 waterfall loops (`s_cbranch_execnz`) from non-scalarized `Ap[idx].mixed` -> 3.25 ms (reverted).
- `R2`: R1 + `qz_sptr` on `xbuf[8]` + cache hint 0 — 61 VGPRs, 84 SGPRs, 0 spills, 0 waterfall loops, 4 w/SIMD; `mixed` (16 KB/k-step × 2 waves/CU = 32 KB) still thrashed 16 KB L1 -> 2.26 ms (kept).
- `R3`: homogeneous `193 × 256` blocks + 18 KB LDS union (`s_aq`+`s_as` for `gs`/`us`, `s_x[8][128]` per k-step for `router`) — 84 VGPRs, 18.4 KB LDS, 10 spills -> 1.72 ms (kept; total 11.98 ms).
- `R4` (final `router`): `97 × 512` blocks (`32 gs/us + 64 router + 1 sgw` ≤ 120 cap at 2 blk/CU, zero 2nd-wave tail), 18.4 KB LDS union (16× reuse in `gs`/`us`, 8× in `router`), `asm` barrier per row in `gs`/`us` -> 64 VGPRs, 84 SGPRs, 0 spills, 4 w/SIMD -> **1.29–1.33 ms** (kept; total **11.58–11.68 ms**).

What bounds each kernel at the end:
- `router` (1.30 ms, 98 GB/s): now matches 8-row `router` (1.28 ms). Bound by per-layer kernel launch/sync and cooperative LDS staging + fp32 FMA compute across 97 blocks (weights are 3.2 MB/layer, fitting in the 4 MB L2 across the two 8-row halves).
- `down` (3.76–3.80 ms, 452 GB/s): on `QZ_Q4_MSCHK=4`, Set A (`nu = 37.9`) and Set B (`nu = 37.9`) are nearly disjoint (`nu = 75.6` union), so unique weight traffic is 1,707 MB (2.67 ms at 640 GB/s). During the 60-CU phase D8 runs at ~635 GB/s; the remaining 1.406× factor (`2.67 × 1.406 = 3.75 ms`) is the geometric load imbalance of 128 blocks on 60 CUs (52 CUs get 2 blocks, 8 CUs get 3 blocks) under the non-split-K bit-exactness constraint.
- `gu` (5.35 ms, 630 GB/s): HBM2 bandwidth-bound (3,369 MB unique). Together `gu` + `down` + `topk` + `quant` + `router` = 11.58–11.68 ms (vs 15.26 ms for two 8-row launches, -24%).

#### Wide verify, piece 3: dense kernels and multi-stream GDN at 16 rows

Status (2026-12-10): Part A (every remaining non-attention, non-MoE kernel of the verify round at `VT = 16`, runtime `nr` in 9..16) and Part B (multi-stream GDN with per-slot recurrent state, per-slot replay buffers, and per-stream `n_rep` for any stream split `T = 1..8` including 1-row streams) implemented in `qwen4_wide.h` and `qwen4_engine.h`, checked with `QZ_Q4_MSCHK=6` in `qwen4_batch.h`.

- **Bit checks:** `QZ_Q4_MSCHK=6` is `ok` at both pos 276 and pos 4116 across all 7 Part A groups (`embed`, `mix`, `gdn_proj`, `attn_proj`, `exch`, `ple`, `head`, at 16 and 12 rows vs two 8-row launches) and all 4 Part B GDN stream shapes (`8x2`, `4x4`, `2x8`, `1+3+4+8`, Round 1 `n_rep = 0` and Round 2 per-stream `n_rep` vs solo verifier, comparing `fo`, `aq`, `as`, and slot recurrent state, with live state restored). `QZ_Q4_MSCHK=4` (`q4 wide attn ok`, `q4 wide moe ok R16:= R12:=` at 11.72 ms, `q4 mschk ok`) and `QZ_Q4_MSCHK=2` (`q4 mschk ok`) remain `ok`.
- **8-row ISA invariance:** All 64 `k_v8_*` kernels in `qwen4_model.o` have 0 metadata diffs and 0 instruction diffs against `055fda4`.

Per-group dense + GDN timings (full round, card 0, ms; two runs `r1 / r2`):

| pos | rows | embed | ple | mix | gdn_proj | attn_proj | exch | head | dense | gdn (8x2) | dense+gdn | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 276 | 8 | 0.01 / 0.01 | 0.10 / 0.10 | 2.97 / 2.98 | 1.20 / 1.98* | 0.54 / 0.68 | 1.03 / 1.13 | 0.42 / 0.74 | 6.28 / 7.61* | 1.05 / 1.06 | 7.33 / 8.67* | — |
| 276 | 16 | 0.01 / 0.01 | 0.11 / 0.11 | 4.29 / 4.32 | 1.94 / 1.92 | 1.00 / 1.01 | 1.53 / 1.57 | 0.62 / 0.62 | 9.50 / 9.56 | 1.50 / 1.50 | 11.00 / 11.06 | 1.50× / 1.28× |
| 4116 | 8 | 0.01 / 0.01 | 0.10 / 0.10 | 2.98 / 2.97 | 1.22 / 1.22 | 0.71 / 0.72 | 1.14 / 1.13 | 0.44 / 0.49 | 6.60 / 6.65 | 1.10 / 1.07 | 7.70 / 7.71 | — |
| 4116 | 16 | 0.02 / 0.01 | 0.11 / 0.12 | 4.28 / 4.23 | 2.52* / 1.86 | 1.42 / 1.34 | 1.56 / 1.62 | 0.62 / 0.62 | 10.54* / 9.81 | 1.50 / 1.50 | 12.03* / 11.31 | 1.56×* / 1.47× |

(*Single-run clock/PCIe jitter spikes on `gdn_proj` in 276 r2 8-row and 4116 r1 16-row; clean steady-state at pos 4116 is 7.71 ms vs 11.31 ms = **1.47×**, and 11.12 ms = **1.45×** in P3-v15.)

Multi-stream GDN timings across 30 GDN layers (card 0, ms; `r1 / r2`):

| pos | 8-row solo | 8x2 | 4x4 | 2x8 | 1+3+4+8 |
|---|---|---|---|---|---|
| 276 | 1.05 / 1.06 | 1.50 / 1.50 | 1.49 / 1.47 | 1.59 / 1.59 | 1.69 / 1.68 |
| 4116 | 1.10 / 1.07 | 1.50 / 1.50 | 1.47 / 1.49 | 1.59 / 2.23* | 1.68 / 1.65 |

ISA metadata and achieved bandwidth for the wide kernels (pos 4116, 16 rows, card 0):

| group / kernel | grid × block | VGPRs | SGPRs | LDS (B) | waves/SIMD | spills | unique weight bytes | ms (clean) | GB/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `embed` (`k_w_embed`) | (8,16) × 256 | 18 | 18 | 0 | 8 | 0 | 0.13 MB | 0.01 | 13 |
| `ple` (`k_w_ple_*` + `gemv_2k<3,4>`) | 120 × 512 | 5–63 | 14–33 | 0–18,496 | 4 | 0 | 21.0 MB | 0.12 | 175 |
| `mix` (`k_w_hc_di`) | 120 × 512 | 62 | 36 | 576 | 4 | 0 | 172.5 MB | 1.60 | 108 |
| `mix` (`k_w_quant_hcr`) | 2 × 512 | 21 | 14 | 0 | 8 | 0 | — | 0.18 | — |
| `mix` (`k_w_hc_up`) | 128 × 256 | 77 | 44 | 3,520 | 3 | 0 | 170.0 MB | 2.19 | 78 |
| `gdn_proj` (`k_w_gemv_2k<0,1>`) | 120 × 512 | 63 | 33 | 18,496 | 4 | 0 | 692.1 MB | 1.61 | 430 |
| `gdn_proj` (`k_w_ba`) | 32 × 256 | 59 | 24 | 0 | 4 | 0 | 7.9 MB | 0.25 | 32 |
| `attn_proj` (`k_w_gemv_2k<1,2>`) | 120 × 512 | 63 | 33 | 18,496 | 4 | 0 | 125.8 MB | 0.49 | 257 |
| `attn_proj` (`k_w_wkv_idx<true>`) | 656 × 256 | 64 | 86 | 0 | 4 | 0 | 178.3 MB | 0.70 | 255 |
| `exch` (`k_w_exch_sum`) | 64 × 512 | 19 | 40 | 36 | 8 | 0 | 10.5 MB PCIe | 1.56 | 6.7 (PCIe) |
| `head` (`k_w_vocab` + `argmax`) | 120 × 512 | 64 | 49 | 19,456 | 4 | 0 | 254.3 MB | 0.62 | 410 |
| `gdn` (`k_w_gdn_step`, 8x2) | (32,2) × 512 | 61 | 48 | 14,200 | 4 | 0 | 31.5 MB state | 1.50 | — |

Iteration log (pos 4116, 16 rows dense + GDN `8x2`, all kept iterations `ok`):
- `P3-v1`: initial bring-up — `k_w_hc_up` spilled 338 VGPRs (`mix` 14.23 ms), `k_w_hc_di` 126 VGPRs, `k_w_gemv_2k` 66 VGPRs -> 23.47 ms (3.05×).
- `P3-v2`: `k_w_hc_up` split into 2×8 halves (48 VGPRs, 0 spills), `k_w_hc_di` 64 VGPRs (pointer chases inside `r` loop) -> 17.26 ms (2.27×).
- `P3-v3`: `k_w_hc_di` interleaved 2×8 halves caching `qat[8]` (63 VGPRs, 0 spills, `mix` 4.44 ms), `k_w_gemv_2k` 4-pass `w_isa_dot4x2_2k` (58 VGPRs, strided VMEM scale loads) -> 12.71 ms (1.66×).
- `P3-v4`: `k_w_gemv_2k` & `k_w_vocab` moved to `60 × 1024` (36.9 KB LDS with transposed `s_as`, `ds_read_b128` scales, 60 VGPRs, 0 spills on `gemv_2k`; `head` 0.97 -> 0.73 ms) -> 12.50 ms (1.62×).
- `P3-v5`: `60 × 1024` 2-pass `v8_isa_dot8x2_2k` + `s_dst[16]` in LDS spilled 7/15 VGPRs (`gdn_proj` 2.67 ms, `head` 0.79 ms) -> reverted.
- `P3-v6`: `k_w_gemv_2k` & `k_w_vocab` switched to same-CU paired `120 × 512` (`half = blockIdx.x & 1`, 63–64 VGPRs, 0 spills, 16 waves/CU, `s_dst[8]` in LDS) -> `gdn_proj` 2.57 -> 1.93 ms, `head` 0.73 -> 0.62 ms -> **11.53 ms (1.50×)** (kept).
- `P3-v7/v8`: single-pass `k_w_hc_up` (110 VGPRs, lost 2-stream ILP) and naive 16-row `k_w_wkv_idx` (serialized 32 `flat_load_dword`s) regressed -> reverted `hc_up`, fixed `wkv_idx` in `P3-v9`.
- `P3-v9`: `k_w_wkv_idx` single-pass with `qz_sptr` `mx[16]` in SGPRs and two parallel 8-row load batches (64 VGPRs, 0 spills, 16 waves/CU) -> `attn_proj` 1.36 -> **1.33 ms** (kept). Single-pass `k_w_hc_di` hit 126 VGPRs -> reverted.
- `P3-v10..v14`, `P3-v17`: tested non-persistent `k_w_gemv_2k` grids, single-pass `16×1` (`60 × 1024`, 54 VGPRs, 0 spills, 4× LDS traffic -> 2.19 ms), `blockIdx.x >= 60` pairing (broke same-CU locality -> 2.23 ms), `60 × 512` 8 waves/CU (74 VGPRs, 0 spills -> 2.19 ms), and `60 × 1024` 2-pass with 4-VGPR reused scale reg (2 spills -> 2.38 ms) — all slower than P3-v6's `120 × 512` 16 waves/CU.
- `P3-v15/v16` (final): P3-v6 `120 × 512` `k_w_gemv_2k`/`k_w_vocab` with `glc=1` (L1-bypass, L2-cached), `k_w_quant_hcr` at `2 × 512` (2 CUs in parallel), `k_w_hc_di` with `s_li[8]` in LDS + `glc=1`, `k_w_hc_up` with `glc=1` + parallel `r0/r1` loads -> `mix` 4.46 -> **4.23 ms**, total **11.12–11.31 ms (1.45–1.47×)** (kept).

What bounds each group at the end:
- `mix` (4.23 ms, 1.42×): 81 sublayers × 3 kernels (243 launches) + 342.5 MB of small per-sublayer weights (`2.1 MB` each) and 128-block vs 64-block tail on 60 CUs in `k_w_hc_up`.
- `gdn_proj` (1.86 ms, 1.52×) and `head` (0.62 ms, 1.27–1.44×): both achieve ~410–430 GB/s unique weight bandwidth at 16 waves/CU (`120 × 512`, 0 spills). All single-HBM-read `60 × *` designs were slower (2.19–2.57 ms) because 16-row `K = 2048` GEMV at 16 waves/CU is bounded by VALU + LDS + L2 throughput when doubling rows.
- `attn_proj` (1.34 ms, 1.86×): `wq` + `wo` scale cleanly (0.49 ms), while sparse `k_w_wkv_idx` (`L.index.wq`, 168 MB FP32 + 2× `mx[0..15]` L2 reads) takes 0.70 ms vs 0.42 ms.
- `exch` (1.56–1.62 ms, 1.37–1.43×): 80 TP2 PCIe Gen3 ×16 exchanges transferring 2× payload (128 KB vs 64 KB per sublayer = 10.5 MB/round).
- `gdn` (`8x2` 1.50 ms, 1.40×; `4x4` 1.47 ms, 1.37×): `8x2` launches 64 blocks on 60 CUs (4 CUs run 2 blocks at 16 waves/CU while 56 CUs run 1 block).

Updated 16-row round projection (pos 4116, sparse, card 0):
- Dense + GDN (`8x2`, piece 3): **11.31 ms** (8-row: 7.71 ms)
- Sparse attention (10 layers, piece 1 `NS2`): **~1.50 ms** (0.15 ms/layer × 10)
- MoE (40 layers, piece 2c): **11.68 ms** (8-row: 7.65 ms)
- **Projected 16-row round total: ~24.5 ms** (under the ~26 ms target needed for the 2×8 DFlash2 throughput gain, vs 2 × 15.0 ms = 30.0 ms for two sequential 8-row rounds). Note: standalone dense + GDN is 1.45–1.47× (0.4–0.5 ms above the 1.40× piece-3 target) due to the `120 × 512` VALU/LDS floor on `qkvz` and 2× `mx` traffic on sparse `wkv_idx`, while the full 16-row round stays comfortably below 26 ms.

#### Wide verify, piece 4: the round (2026-12-10)

`q4w_enqueue` (`qwen4_wide.h`) chains the pieces in the graph verifier's order (embedding,
PLE, per sublayer the mix, GDN or attention, MoE, the exchange, then the head) over R <= 16
rows from NS streams. `q4c_engine::wide_round` binds each row to its stream's slot (page
table, rope, recurrent state, replay buffers), fills the meta (positions, tokens, PLE rows,
n_rep per stream, flash splits per row: the stream's own, 33 once indexed or 60), and
launches one HIP graph per card per shape (R, NS, indexed), or the kernels directly
sublayer by sublayer across the cards. Each row's flash splits follow its stream's choice
in the graph verifier (`q4w_meta.nsr`).

`QZ_Q4_MSCHK=7`: streams are slots holding copies of the live sequence at the anchor, with
private tail pages and their own tokens. Two rounds, the second at each stream's own
accepted count (rows replayed). Every row's final residual and picked token equal to the
graph verifier's T8 round on that stream's tokens: `ok` for 2x8, 4x4, 8x2, 1+3+4+8, 8x1,
2x1, 4x1, 6x1, at pos 276 and 4116 (two runs). Modes 1 and 2 still `ok`.

Measured round (graph, ms, wall clock with the host side):

| rows (streams x rows) | pos 276 | pos 4116 | batch megakernel, same streams (4116) | solo T8 (4116) |
|---|---|---|---|---|
| 2 x 1 | 10.65 | 11.55 | Bd2 8.27 | |
| 4 x 1 | 12.32 | 13.34 | Bd4 11.62 | |
| 6 x 1 | 13.79 | 14.77 | Bd6 15.22 | |
| 8 x 1 | 15.26 | 16.26 | Bd8 19.20 | |
| 16 (2x8, 4x4, 8x2, 1+3+4+8) | 20.3-20.7 | 21.9-22.2 | | 14.98 |

The 16-row round is ~22 ms, under the ~25 ms projection. A row costs ~0.7-0.8 ms (the
megakernel ~1.7), on a fixed ~10 ms. Without drafts it already beats the megakernel from
6 streams (8 streams: 492 t/s against 417). With DFlash2 at 8 streams x 2 rows (~1.85
tokens a stream, the drafter ~3-4 ms): ~8 x 1.85 / 25.5 ms ~ 580 t/s, against 417 today.

Serving: `QZ_Q4_WIDE=k` runs batch rounds of k streams or more as wide rounds (one row a
stream until DFlash2). The batch gate (9 greedy requests at once against their solo
outputs, aborts, seeded sampling twice) passes with `QZ_Q4_WIDE=2`. Off by default; 6 is
where it starts paying without drafts.

Next, piece 5 (DFlash2 in batches): the drafter's context per slot (its taps: the wide
`k_w_hc_up` takes a tap index, unused so far), one drafter pass for all streams, rows per
stream by acceptance within 16, and the accept / rollback per stream (n_rep, pos).

#### Piece 5a: DFlash2 drafts in wide rounds (2026-12-10)

`QZ_Q4_WIDE_DF=1` (needs the drafter) runs every batch round wide, each greedy stream with
its anchor and up to `16 / S` DFlash2 drafts (8 at most):
- Each batch slot has its own drafter ring (`q4_df_cache::slot_k/slot_v`, 5.2 MB a card,
  allocated on first use), copied from the live ring when the slot is taken. `q4_bslot`
  keeps its rows (`dfb`, `dfe`).
- The wide round writes the drafter taps (`q4w_launch::taps`, its own graph key bit) into
  `w_taps`. After the round, `fill_streams` projects the accepted rows of every stream
  into its slot's ring.
- The drafter's graphs bake in the ring: `q4_df_fast::graph_of` keeps graphs per ring.
- The accepted drafts replay in the stream's next round (`n_rep`). A stream that leaves
  commits them first (`commit_slot`, the `q4_commit` kernel on the slot's state).
- MSCHK 7 now also replays more rows than the next round has (odd streams: all 8 accepted,
  then 1 row): bit-equal.
- A stream drafts when its ring ends at its position with 16 rows behind it; otherwise
  its row is plain. A sampled stream in the round makes it one row a stream.

Gate (`q4_rules` with the drafter): the greedy streams equal the batch path without drafts.
Both differ from the solo DFlash2 run at the same characters (the documented near tie).

Speed (9 greedy streams on 8 slots, 80 tokens each):

| | t/s | ms/rnd | in round | wide/batch step |
|---|---|---|---|---|
| batch megakernel (no drafts) | 305 | 24.6 | 18.1 | 17.9 |
| wide + DFlash2 (8 x 2 rows, 0.71 accepted) | 275 | 43.2 | 31.1 | 22.5 |

2 streams: 124 t/s (2.1 accepted of 7, 25 ms/rnd) against 131. The drafts were proposed
one stream at a time, 1.4 ms each: 11 ms of an 8-stream round. (These gate runs are short
and include the graphs' captures; the steady-state numbers are below.)

#### Piece 5b: one drafter pass for all the streams (2026-12-10)

`q4_df_fast::propose_streams` runs the drafter once over up to 8 streams' 8-row blocks:
- Every drafter kernel takes a stream index: `blockIdx.z`, or for the GEMVs and the vocab
  head an interleaved block index (`z = blockIdx.x % NS`). Stream z works on its own
  buffers at z times a fixed stride (`DFF_SX`, `DFF_SG`, ...), with its own meta and peer
  flags. Its drafter ring comes from a table (`ring_tab`), so one graph per stream count
  serves every set of slots. The attention grid is the full `DFF_NSPL`: each stream keeps
  its own split count.
- With one stream at z = 0 the kernels are the solo ones; `enqueue_card` is now
  `enqueue_bufs` over the solo buffers.
- `QZ_DF_BCHK=1` also runs every stream's solo proposal and compares: all 328 batched
  proposals in the gate equal their solo ones. The gate's greedy outputs differ from solo
  at the same characters as the batch path without drafts (the near tie).

A pass costs 1.3 ms for one stream, 2.0 for 2, 3.4 for 4, 6.1 for 8 (11 one at a time).
`QZ_DF_PROF=1` times its phases on card 0 (direct launches): 8 streams, layers 2.7 ms and
vocab head 3.2 (2 streams: 1.2, 0.8). The vocab head costs 0.4 ms a stream whatever the
batch: each stream's blocks read the 254 MB head again. Loading those rows into L2 for
the other streams (no streaming hint) changed nothing.

Steady state (`q4_dfbench`: warm graphs, S greedy streams x 256 tokens, wall clock):

| streams | batch megakernel | wide + DFlash2 | accepted a stream |
|---|---|---|---|
| 2 | 233 t/s | 226 | 1.9 of 7 |
| 4 | 310 | 349 (+13%) | 1.56 of 3 |
| 8 | 364 | 408 (+12%) | 0.76 of 1 |

An 8-stream round: wide verify 22.1 ms (16 rows), drafter 6.1, ring fill 0.65.
`QZ_Q4_WPROF=1` splits the wide round: host prep 0.04 ms and the graph's run 20-22 ms.
MSCHK 7's timings were labelled with round 1's rows but timed round 2's (fewer rows since
5a); the label is fixed. The 16-row round is ~20-22 ms, as piece 4 measured.

Where the rest is (next):
- the vocab head over several streams per block: logits from a multi-row GEMV (the same
  dot order, so the same values), then a per-chunk top-32. About 2 ms of an 8-stream
  round.
- the drafter layers' GEMVs, the same way (2.7 ms at 8 streams, direct).

#### Piece 5c: rows by acceptance (2026-12-10)

A stream keeps its drafts' acceptance (`dacc_s / dacc_t`: accepted and tried drafts,
decayed by 0.9 a round, with a prior of 0.6 over two drafts). Each round, every drafting
stream gets its first draft. The rest of the 16 rows then go one at a time to the stream
whose next draft is likeliest accepted (its rate to the power of the draft's index).
Allocation stops when that falls under `QZ_Q4_DF_MIN` (0.3), so a round can have fewer
than 16 rows.

Steady state (`q4_dfbench`, t/s):

| streams | batch megakernel | 5b (16 / S rows) | 5c greedy only, 0.3 | 5c greedy, 0.15 | 5c greedy, 0.45 | 5c first draft first, 0.3 |
|---|---|---|---|---|---|---|
| 2 | 233 | 226 | 250 | 249 | 232 | 247 |
| 4 | 310 | 349 | 343 | 345 | 296 | 339 |
| 8 | 364 | 408 | 394 | 400 | 356 | 401 (414 vs 418 in the batch's own rate) |

- 2 streams now beat the megakernel: rounds of ~8 rows in place of 16.
- 4 streams are within noise of 5b, and the threshold at 0.3 is the best of the three.
- Without the first-draft floor, 8 streams lost ~3%: a stream with two drafts outbid
  another's first, and accepted rates are not geometric (a first draft is accepted more
  often than the stream's average).

Gate (drafter on, `QZ_DF_BCHK=1`): the proposals are equal, with the same three near-tie
differences from solo as before.

#### Piece 5d: a multi-stream vocab head for the drafter (2026-12-10, off by default)

(Later always on for two or more streams; the `QZ_DF_VMS`, `QZ_DF_GMS`, `QZ_DF_VZB`,
`QZ_DF_VBLK` and `QZ_DF_SOLO` switches below were removed on 2026-12-11.)

`QZ_DF_VMS=1` splits the batched pass's vocab head:
- `dff_vocab_gemv_ms<ZB>` computes ZB streams' logits on each weight load, with the fused
  kernel's dot sequence (`dff_isa_dot7x2`, `dff_tsum_even`), so the values are the same.
  The selector gate runs through it too.
- `dff_logit_top32` then takes each 696-row chunk's exact top-32, in the fused kernel's
  layout for `dff_top16_b`.

`QZ_DF_BCHK=1`: every proposal equals the solo one.

It is not faster. Card 0, direct launches, 8 streams (`QZ_DF_PROF`):

| | vocab head | of which top-32 |
|---|---|---|
| fused, a block per stream (default) | 3.29 ms | |
| ZB 2 | 3.33 | 0.85 |
| ZB 4 | 4.20 | 0.70 |

The grid size (`QZ_DF_VBLK` 120, 240, 480) changes nothing. The GEMV part costs ~0.31 ms
a stream at ZB 2 and ~0.44 at ZB 4, against ~0.4 for the fused kernel. Each stream's own
work bounds the head (its 7-row dots from LDS and the cross-lane reductions per row
pair); halving the weight reads does not help. The same likely holds for the drafter
layers (0.27 ms a stream).

For the ISA round: the drafter's vocab head and layer GEMVs at 2+ streams. Amortize the
reductions and LDS reads across streams (for example, each lane accumulating several
streams before one reduction), and make the chunk top-32 prune the way the fused kernel
does. The check is `QZ_DF_BCHK=1` (equal proposals).

#### Piece 5e: wide and megakernel rounds mixed; on by default (2026-12-10)

- A round with a drafting stream runs wide; any other round runs the batch megakernel.
  That includes rounds with a sampled stream, where every stream gets one row.
- The megakernel writes the rows' drafter taps into `w_taps` (row 0's args, `df_taps`),
  in the wide round's layout. After either kind of round, the accepted rows fill the
  slots' rings, so a stream keeps drafting after megakernel rounds.
- A stream with replay rows staged by a wide round commits them (`commit_slot`) before a
  megakernel round.
- `QZ_Q4_WIDE_DF` is on by default with the drafter (0 turns it off). Without the drafter
  nothing changes.

Checks:
- MSCHK 7 and 1: `ok`.
- MTP gate (no drafter): PASS.
- Drafter gate (`QZ_DF_BCHK=1`): equal proposals, and the same near-tie differences from
  solo as the batch without drafts.
- The scheduler log line counts the wide rounds (e.g. 50 of 58).
- Sampled 3-stream batches run on the megakernel again: 232-239 t/s on the batch's own
  rate, against ~195 when every round was wide.

Steady state (`q4_dfbench`, defaults against `QZ_Q4_WIDE_DF=0`):

| streams | off | on |
|---|---|---|
| 2 | 234 t/s | 251 (+7%) |
| 4 | 306 | 331 (+8%) |
| 8 | 361 | 411 (+14%) |

#### Piece 6: ISA round (2026-12-10)

The batched drafter uses lane-paired GEMVs and a buffered chunk top-32 for two or
more streams (`5082cb7`). The wide verifier stages the sparse indexer's
activations in LDS, pairs rows across even and odd lanes in the mix and dense
projections, and reads the vocabulary weights once per block for all 16 rows.
The wide MoE down grid distributes its 512 output tiles over 60 blocks per row
half, with nine tiles in 32 blocks and eight in the rest (`6765144`).

##### Serving and full-round measurements

Both benchmarks use two gfx906 cards and warm graphs. Serving throughput is
client wall-clock throughput from `q4_dfbench.py`.

| Streams | Brief baseline (t/s) | Baseline rerun (t/s) | Drafter change alone (t/s) | Both changes, two runs (t/s) |
|---:|---:|---:|---:|---:|
| 2 | 251 | 250 | 263 | 262 / 261 |
| 4 | 331 | 338 | 347 | 354 / 356 |
| 8 | 411 | 408 | 431 | 431 / 438 |

| Drafting streams | Baseline graph pass (ms) | Final graph pass (ms) | Final direct layers / vocab / select (ms) | Top-32 within vocab (ms) |
|---:|---:|---:|---:|---:|
| 1 | ~1.3 | ~1.3 | 0.83 / 0.42 / 0.07 | fused |
| 2 | ~1.9 | ~1.75 | 1.17 / 0.57 / 0.08 | 0.07 |
| 4 | ~3.3 | ~2.7 | 1.68 / 0.97 / 0.08 | 0.13 |
| 8 | 6.10–6.22 | 4.48–4.51 | 2.35 / 2.04 / 0.09 | 0.28 |

MSCHK 7 originally timed the replay only. The `2x8(R9)` replay contains nine
rows because one stream switches to a single row. The diagnostic now also
times warm first rounds from restored slot state with private KV tail pages.
These are medians of five launches, with setup and graph capture outside
the timed interval. The paired scratch builds for this table differ in the
wide changes. Both contain the same drafter kernels, and MSCHK disables the
drafter.

| MSCHK 7 shape | Pos 276 before (ms) | Pos 276 after (ms) | Pos 4116 before (ms) | Pos 4116 after (ms) |
|---|---:|---:|---:|---:|
| `2x8(R16)` | 20.26 / 20.31 | 19.55 / 19.57 | 21.93 / 21.98 | 21.03 / 21.19 |
| `4x4(R16)` | 20.29 / 20.28 | 19.69 / 19.62 | 22.11 / 22.11 | 21.27 / 21.26 |
| `8x2(R16)` | 19.55 / 19.53 | 19.00 / 19.09 | 21.59 / 21.60 | 20.78 / 21.05 |
| `1+3+4+8(R16)` | 20.47 / 20.58 | 19.88 / 19.79 | 22.46 / 22.56 | 21.59 / 21.57 |
| `2x8(R9)` replay | 16.77 / 16.83 | 16.08 / 16.18 | 18.08 / 18.08 | 17.31 / 17.27 |

The best measured 8-stream graph pass was 4.48 ms (goal 3.5 ms), the
`2x8(R16)` round at pos 4116 took 21.03 ms (goal 18 ms), and 8-stream serving
reached 438 t/s (goal 460 t/s). At eight streams the serving run still spends
about 21 ms per wide step, about 4.5 ms per draft pass, and about 0.65 ms
per round on ring fill.

##### Wide kernel timings and ISA

Times are card 0 totals for 16 rows at pos 4116. Each dense projection is
bracketed by HIP events in the MSCHK 6 direct-launch loop. Event insertion
affects group totals, so these kernel times are reported separately from
the graph timings. MoE uses the unmodified MSCHK 4 timing at the same position.
Weight payload includes the stored Q8 scales and counts a matrix once, so
GB/s is effective weight bandwidth. It excludes activations and cache rereads.
ISA counts apply to the listed kernels, with zero VGPR and SGPR spills in
each wide variant. Waves are the approximate resident waves per SIMD at the
launch configurations, with the 576-thread MoE down group averaging 6.75
waves/SIMD at three resident blocks before the short-block mask.

| Kernel | VGPR / SGPR before → after | LDS bytes before → after | Waves/SIMD before → after | Weight MB | ms before → after | GB/s before → after |
|---|---|---|---|---:|---|---|
| `k_w_hc_di` | 62 / 36 → 63 / 41 | 576 → 576 | 4 → 4 | 183 | 1.941 → 2.003 | 94 → 91 |
| `k_w_hc_up` | 77 / 44 → 64 / 44 | 3,520 → 3,520 | 3 → 4 | 180 | 2.603 → 2.467 | 69 → 73 |
| `k_w_gemv_2k<0>` (QKVZ) | 63 / 33 → 53 / 33 | 18,496 → 18,496 | 4 → 4 | 401 | 1.963 → 1.083 | 204 → 370 |
| `k_w_gemv_2k<1>` (SSM out) | 63 / 33 → 53 / 33 | 18,496 → 18,496 | 4 → 4 | 134 | 0.690 → 0.602 | 194 → 222 |
| `k_w_gemv_2k<1>` (attention out) | 63 / 33 → 53 / 33 | 18,496 → 18,496 | 4 → 4 | 44.6 | 0.231 → 0.208 | 193 → 214 |
| `k_w_gemv_2k<2>` (query) | 63 / 33 → 53 / 33 | 18,496 → 18,496 | 4 → 4 | 89.1 | 0.340 → 0.296 | 262 → 301 |
| `k_w_gemv_2k<3>` (PLE key) | 63 / 33 → 53 / 33 | 18,496 → 18,496 | 4 → 4 | 17.8 | 0.050 → 0.044 | 356 → 405 |
| `k_w_gemv_2k<4>` (PLE value) | 63 / 33 → 53 / 33 | 18,496 → 18,496 | 4 → 4 | 4.5 | 0.023 → 0.021 | 194 → 212 |
| `k_w_wkv_idx<true>` | 64 / 86 → 60 / 28 | 0 → 8,320 | 4 → 4 | 63.6 | 0.790 → 0.632 | 80 → 101 |
| `k_w_wkv_idx<false>` (pos 276) | 64 / 84 → 61 / 28 | 0 → 8,320 | 4 → 4 | 21.6 | 0.468 → 1.159 | 46 → 19 |
| `k_w_vocab` | 64 / 49 → 64 / 50 | 19,456 → 38,912 | 4 → 4 | 270 | 0.521 → 0.424 | 519 → 637 |
| `k_v8_moe_geue_wide<16>` | 46 / 44 → 46 / 44 | 32,768 → 32,768 | 4 → 4 | ~3,369 | 5.40 → 5.42 | 624 → 622 |
| `k_v8_moe_down_wide<16>` | 37 / 46 → 36 / 46 | 19,720 → 19,720 | 6 → 6.75 | ~1,707 | 3.80 → 3.42 | 449 → 499 |

MSCHK 4 gave 11.94 → 11.58 ms for MoE at pos 276 and 11.70 → 11.36 ms
at pos 4116. The down kernel fell from 3.91 to 3.49 ms at pos 276. The
wide MoE activation, expert deduplication and sum order are the same in
both builds.

The mix reductions use fewer `ds_bpermute` instructions (8 → 4 static
sites for down, 35 → 19 for up). Up still reads per-row residuals and applies
the gates, and its 128 blocks leave a tail on 60 CUs. Dense projections halve
the permute sites (8 → 4 in QKVZ) and still issue LDS reads and dot products
per output pair. Sparse index projection exchanges per-wave activation
loads for LDS tiles and two barriers per tile. The dense-context key-only
index projection has just 16 index blocks across 60 CUs, so the staging
cost shows up there. The vocabulary head reaches about 637 GB/s of nominal
weight payload and still computes all per-row dots. MoE gate/up and down
account for 8.84 ms of the isolated 11.36 ms sparse MoE timing. Gate/up
already streams ~3.4 GB at ~620 GB/s. Down still stages activations per
block and waits on prefetched weights in the expert loop. The grid change
reduces its tail with the same 24 static dot instruction sites. TP2 exchange
and sparse attention also remain on the round's critical path.

##### Batched drafter kernel timings and ISA

Eight active streams, direct launches on card 0. Each layer entry sums five
launches. Per-kernel times are medians across passes sampled by HIP events.
The baseline selects the fused vocab and per-stream layer kernels with
`QZ_DF_VMS=0 QZ_DF_GMS=0`. Those kernel bodies and metadata match the original
build. Payload includes Q8 scales and counts a matrix once, even when
several blocks load it. Top-32 payload is the FP32 logits it scans.

| Projection | VGPR / SGPR before → after | LDS bytes before → after | Waves/SIMD before → after | VGPR spills before → after | Payload MB | ms before → after | GB/s before → after |
|---|---|---|---|---|---:|---|---|
| Attention conv | 68 / 52 → 72 / 50 | 18,432 → 65,536 | 3 → 2 | 0 → 0 | 5.6 | 0.155 → 0.203 | 36 → 27 |
| Q/K/V | 68 / 52 → 72 / 50 | 18,432 → 65,536 | 3 → 3 | 0 → 0 | 13.9 | 0.316 → 0.234 | 44 → 60 |
| Attention out | 52 / 52 → 58 / 48 | 9,216 → 36,864 | 4 → 4 | 0 → 0 | 11.1 | 0.268 → 0.187 | 42 → 60 |
| FFN conv | 68 / 52 → 72 / 50 | 18,432 → 65,536 | 3 → 2 | 0 → 0 | 5.6 | 0.148 → 0.196 | 38 → 28 |
| FFN gate/up | 68 / 52 → 72 / 50 | 18,432 → 65,536 | 3 → 3 | 0 → 0 | 66.8 | 0.778 → 0.709 | 86 → 94 |
| FFN down | 60 / 52 → 64 / 52 | 27,648 → 55,296 | 4 → 4 | 0 → 0 | 33.4 | 0.495 → 0.316 | 68 → 106 |
| Vocabulary | 78 / 91 → 64 / 48 | 20,060 → 65,536 | 3 → 4 | 0 → 2 | 270.2 | 3.274 → 1.690 | 83 → 160 |
| Chunk top-32 | fused → 25 / 76 | fused → 1,024 | fused → 9 | fused → 0 | 27.8 | fused → 0.272 | fused → 102 |

The four-stream vocabulary GEMV drops from 72 to 32 static LDS-read sites
and from 32 to 8 permute sites compared with the earlier four-stream
prototype. A full eight-stream pass still needs two groups of four, each
streaming the vocab weights. The GEMV is limited by the per-output dots,
LDS traffic and four waves/SIMD. The ISA also emits scratch stores for
the two reported VGPR spills. Buffered top-32 uses about 0.27 ms over
27.8 MB of logits, with its remaining time spent in comparisons and
selection. For the layers, the four-stream gate/up and Q/K/V variants fill
64 KiB of LDS and fit one 12-wave block per CU. The two conv projections
use the eight-wave variant with the same LDS footprint, dropping to two
waves/SIMD and taking about 0.05 ms longer each. The two-stream down variant
uses 54 KiB and one 16-wave block per CU, so it processes four groups
for eight streams. Layer times also include attention scanning, quantization
and TP2 exchanges. The measured layer and vocab stages together account
for about 4.4 ms of the direct eight-stream pass.

##### Iterations and checks

- Drafter V1 used a low-register multi-stream head with the old top-32, about
  3.03 ms for the 8-stream vocab stage. V2 used 16-wave GEMVs and buffered top-32,
  bringing the stage to about 2.49 ms (0.27 ms for top-32). V3's first batched
  layer GEMVs left layers at ~2.7 ms and were replaced by the lane-paired version.
- Drafter V4 reduced the vocab stage to ~2.11 ms with lane pairing, but failed
  proposal equality due to a scale vector clobber. V5 fixed the clobber and
  paired the layer GEMVs (about 2.4 ms layers and 2.05 ms vocab). V6 packs the
  second-half weights' FP16 scales and enables both batched variants by default.
  The compiled four-stream vocab variant still reports two VGPR spills.
- Wide W1 paired mix lanes and staged index activations, with projection
  timings still sensitive to the launch geometry. W2 tried the 60 × 1024
  single-pass layout for dense projections and vocab. W3 packed the remaining
  scales after a VGPR spill. W4 kept the single-pass vocabulary head and
  returned the dense projections to 120 × 512 with lane pairing (53 VGPRs,
  zero spills), reducing the projection tail. The MoE down grid change is
  included in W4.
- MSCHK 1, 2, 4, 6 and 7 passed at positions 276 and 4116. All eight MSCHK 7
  shapes matched the graph verifier in the first round and after replay.
  The MTP serving gate passed. With `QZ_DF_BCHK=1`, every checked batched
  proposal matched solo. The serving comparison reported differences for the
  same three requests with wide drafting on and off (`greedy 0`,
  `Z beside aborts` and `Z beside an image arrival`). Sampled repeats matched.
  The gate and throughput logs contained no GPU faults.
- The fused fallback gate also passed with profiling enabled after gating
  the split-head top-32 timer on the launch that records it. Before the fix,
  querying the unrecorded event left an invalid-resource error for the next
  HIP graph capture.
- Comparing the gfx906 disassembly and code-object metadata against
  `133bbf5` gave zero ISA and metadata differences for all 15 solo drafter,
  70 verifier and 21 megakernel entry points. Nested-template names from the
  disassembler and demangler were normalized, and each named entry point
  had an instruction body in both dumps.

#### Piece 7: sampled streams draft in batches (2026-12-10)

A pi coding bench (8 agents at once, temperature 1) ran every batched round as the plain
megakernel: only greedy streams drafted in batches. Now a sampled stream drafts too
(`QZ_Q4_WIDE_DFS`, on):

- **Proposals:** `propose_streams` takes each stream's sampling chain (`df_samp_cfg`, its
  uniforms drawn from the stream's RNG, as solo) and returns each stream's draft
  distribution (`df_draft_dist`, a mapped host buffer on card 0). With `QZ_DF_BCHK=1` the
  batched proposals and distributions equal the solo ones.
- **Verify:** the wide round writes every row's logits (`q4w_meta::write_logits`) and
  still exchanges every row's argmax for the greedy streams beside it.
- **Acceptance:** each sampled stream's rows' top-k candidates (`read_topk_wide`) and
  speculative sampling against its draft distribution (`qz_spec_row`), as the solo DFlash2
  path does; all drafts accepted: a token sampled from the next row.
- **Rows:** as for greedy streams (by acceptance). A round with a sampled stream drafts
  only when a time model (megakernel round of S streams, wide round of R rows, drafter
  pass of n streams, each scaled by this batch's measured rounds within 0.7x..1.5x) gives
  more tokens a ms (`QZ_Q4_DF_COST`). A first model that also trimmed rows and learned each
  round kind's overhead locked onto plain rounds after slow rounds (MTP flushes) and lost
  greedy throughput (8 streams 388 t/s against 403); greedy rounds now keep the earlier
  allocation.

Checks: a temperature-1 request with `min_p=1` (one-hot) equals its greedy run except
where two greedy runs of the same batch differ too (the known schedule near ties:
B-trees at char 399, lithium batteries at char 384). Outputs read coherently. The drafter
gate shows only the known near ties (`Z beside aborts`, `Z beside an image arrival`;
greedy rounds run the same code). No faults.

Steady state (256 tokens, best of two, `QZ_Q4_WIDE_DFS=0 QZ_Q4_DF_COST=0` as off):

| Streams | Temp 1 off (t/s) | Temp 1 on (t/s) | Greedy off (t/s) | Greedy on (t/s) |
|---:|---:|---:|---:|---:|
| 2 | 218 | 219 | 265 | 269 |
| 4 | 282 | 286 | 353 | 348 |
| 8 | 325 | 369 | 403 | 436 |

At 8 sampled streams a round takes ~31 ms for ~1.7 tokens a stream (plain: ~21 ms for
one): the wide step ~21 ms, the drafter pass ~4.4 ms, the sampled rows' candidates and
host sampling ~3-4 ms, the ring fill ~0.6 ms. Below 8 streams the wide round's base cost
(~12 ms at any row count) is about what the extra accepted drafts save. Left: the
candidates' read (one top-k launch per row and card, then a host sync), and a cheaper wide
round for a few rows.

Then the candidates' read went to one top-k launch a card for all sampled rows
(`qz_topk_rows_tab`, the rows' logits by a pointer table, same kernel body) and one copy to
a pinned buffer: 0.26 ms for candidates and 0.23 ms of host sampling per round, where it had
been ~3-4 ms. A batch megakernel round's sampled streams read theirs the same way (it had
been one launch and one sync per stream, ~2.3 ms at 8 streams); the tokens are the same
candidates and draws. With `QZ_DF_BCHK=1` each sampled wide row's best candidate equals
that row's argmax (no row mixed up).

| Streams | Temp 1 off (t/s) | Temp 1 on (t/s) | Greedy on (t/s) |
|---:|---:|---:|---:|
| 2 | 221 | 222 | 271 |
| 4 | 270 | 297 | 342 |
| 8 | 335 | 402 | 436 |

At 8 sampled streams a round now takes ~27.5 ms (wide step ~21 ms, drafter pass ~4.4 ms).

#### Agent serving fixes from the pi bench (2026-12-10)

A second pi bench (8 agents, temperature 1) reported 48 of 60 requests with 0 cached
rows, though each agent's turn extends its previous prompt and reply exactly:

- **Stats (core, all archs):** a batch stream's stats never carried the store's cached
  rows (`n_cached` was 0) and gave every stream the batch's mean enter time as its
  prefill. `qz_bstream` now carries `n_cached` (the arch's enter sets it) and its own
  enter time.
- **Parks (qwen4):** a stream whose stop id came before the end of its accepted drafts
  moved its position past the stop id's row, so its park was refused (`not parked
  (claim f, pos f + 1)`) and its next turn restored only the shared system-prompt
  snapshot (819 rows). Since drafting in batches, most agent turns ended this way. The
  round now emits first and keeps only the rows through the last key's token (as
  Inkling's round does), so the accepted count, the MTP history, the drafter ring and
  the replay stop there.

Pi bench after both: 0 refused parks (15 before), 92% of prompt tokens cached (28%),
batch decode at 8 streams ~525 t/s (360 in the first bench, before batched sampled
drafting), all 8 programs' tests pass. A conversation's second turn restored from such a
park gives coherent answers. Against a server without the store (`QZ_KV_STORE=0`, the
first turn recomputed in prefill) 4 of 6 differ by a word: the first turn's rows come
from batch decode there, not prefill.

#### Sampled acceptance (2026-12-10)

The scheduler log line now gives sampled drafts' acceptance by draft index and, at each
rejection, where the target's token ranked among the drafter's candidates. 8 streams at
temperature 1 (prose, 256 tokens, three runs per setting):

| `QZ_DF_QSCALE` | t/s | First-draft acceptance | Rejected token: drafter's #1 / #2 / #3 / #4 / #5+ / none |
|---|---|---|---|
| 1.0 | 404 / 408 / 396 | 0.72-0.74 | 0.16-0.20 / 0.29-0.31 / 0.14-0.15 / 0.09 / 0.10-0.13 / 0.17 |
| 0.8 | 340 / 410 / 351 | 0.71-0.75 | 0.15-0.17 / 0.29-0.32 / 0.12-0.15 / 0.06-0.07 / 0.13-0.16 / 0.17-0.21 |
| 1.25 | 404 / 365 / 392 | 0.71 | 0.22-0.25 / 0.21-0.25 / 0.12-0.13 / 0.08 / 0.10-0.14 / 0.19-0.23 |

- **Calibration:** the drafter's distribution is about as close to the target's at 1.0
  as at 0.8 or 1.25; no gain.
- **Branching** (a sibling row with the drafter's next candidate at the first draft):
  it would recover a rejected first draft about 0.28 x 0.3 = 0.08 tokens a row, while
  the same row as a stream's next chained draft gives about 0.72 x 0.6 = 0.43. At 8
  streams the 16 rows are the limit (about one draft a stream), so chains beat branches.
- **The lever is rows:** cheaper wide-round rows, or more than 16 a round. A 24-row round
  at ~0.45 ms a row would cost ~+13% for ~+23% tokens at 8 streams (estimated).

The rejected-token rank counter and `QZ_DF_QSCALE` were removed after this study (the
drafter samples at the stream's temperature).

#### Piece 8: 24-row wide rounds (2026-12-11, built, off by default)

`QW_G` is 24. A round of 17-24 rows runs every row-group kernel over three groups of 8
rows: the dense GEMVs, `hc_di`, `hc_up` and `ba` take the group count as a template (`NG`
2 or 3, grid `NG` x blocks, adjacent blocks on the same weights); `k_w_quant_hcr` a block
a group; `k_w_wkv_idx` stages the extra rows (`G` = 24); the vocab head a second launch
for rows 16-23; the argmax and the MoE top-k loop rows over at most 16 waves; the MoE
router, dedup and down count waves and groups from `VT`; `geue_wide<24>` runs 16-wave
blocks (its 48 KB LDS fits one block a CU). Rounds of up to 16 rows run the kernels and
launch sizes they did. `QZ_Q4_MSCHK=7` adds `8x3`, `3x8`, `2+8+6+8`, `8+8+1`: all
bit-equal to the graph verifier at pos 276 and 4116.

The estimate above was wrong. Round ms (`QZ_Q4_MSCHK=7`, first round):

| Rows | pos 276 | pos 4116 |
|---|---|---|
| 16 | 19.4 | 20.9 |
| 17 | 22.9 | 24.6 |
| 24 | 27.1 | 29.7 |

The third group costs ~3.5 ms with one row in it. Per layer, 16 -> 24 rows (rocprofv3,
before the 16-wave `geue`): the dense kernels 1.4-1.7x (`gemv_2k` qkvz 31.7 -> 47.5 us,
`hc_di` 17 -> 27, `wkv_idx` 37 -> 70), MoE gate/up 65 -> 158 us (one block a CU), down
49 -> 94 (180 blocks over 120 resident: two block waves), router 24 -> 37. The wide
kernels are issue-bound per group of 8, not weight-bandwidth bound, so their cost
follows groups rather than rows; the MoE also reads more unique experts (~+33% expected
at independent routing, 16 -> 24 rows).

Serving (one build, `QZ_Q4_WIDE_R` 16 / 24): 8 streams temperature 1 380 and 408 (two
runs) / 351 t/s, greedy 434 / 419; 4 streams greedy 366 / 353. Below 16 rows of demand
nothing changes. At current acceptance even a perfect third group (~0.5 ms a row) would
only break even, so `QZ_Q4_WIDE_R` defaults to 16. Worth another look with a better
drafter, a down kernel without the block tail, and dense kernels that reuse weights
across all 24 rows in registers.

#### Piece 9: 8-row back-ports (2026-12-11)

The 8-row graph verifier (`q4_vg_enqueue`, every solo DFlash2 T8 round) now runs the MoE
router and down through faster kernels; T4 and smaller rounds keep theirs (the new ones
were no faster at 4 rows). Every output is bit-identical to before.

- **Router:** `k_v8_moe_gsus_router_wide<8>` (the wide round's, one row group) in place of
  `k_v8_moe_gsus_router<8>`: ~0.3 ms a T8 round.
- **Down:** `k_v8_moe_down_pairs<8, .., 4>`. The block lists its 64 (expert, row, slot)
  pairs sorted by expert; each wave runs them in groups of 4, the next group's weights in
  flight, with each group's LDS reads, dots, swizzles and writes issued together. The dots
  go to LDS and the end sums `wts * dot` over the slots in order, then the shared expert,
  as `k_v8_moe_down`.

The parked note's model (down bandwidth-bound at 337 GB/s, ~1.5 ms to gain) was wrong.
The measurements that settled it, in-graph (`QZ_Q4_MSCHK=2`):
- down launched twice per layer: +1.47 ms a T8 round; an empty kernel node: +0.07 ms;
- every expert read pointed at expert 0 (all L2 hits): only 0.3 ms less;
- prefetch 3, 4 or 6 experts deep, or the experts split over 2 or 4 waves: all slower.

So the down kernel was latency-bound, not bandwidth-bound. In the ISA:
- every loop wait was `s_waitcnt vmcnt(0)`. A FLAT load in flight through the loop stops
  the waitcnt pass from counting (the old kernel hoists `Ap[t].sg[0]`, a pointer chase,
  before its loop). A loop that reads a register with a load in flight gets `vmcnt(0)` in
  its preheader. A 16-bit scale load is packed into a register with `v_perm`, which waits
  on it at once;
- each (row, slot) pair is a serial chain of LDS round trips (activation read, swizzle,
  store), one pair after the other; `v8_dot256_16lane`'s volatile asm keeps the compiler
  from interleaving them.

The fixes, in order: the gates staged in LDS in the prologue, each weight group passed
through an empty asm before use, the scales loaded as aligned dwords, the pair list, and
the staged groups. `vmcnt(8..14)` in the loop after.

The wide mix kernels (`k_w_hc_di<1>`, `k_w_quant_hcr`, `k_w_hc_up<1>`) at 8 rows: no
faster (+0.05 ms), not kept.

| ms (MSCHK 2, graph) | T2 | T3 | T4 | T8 pos 276 | T8 pos 4116 |
|---|---|---|---|---|---|
| before (two runs) | 6.63 / 6.65 | 8.31 / 8.31 | 9.42 / 9.43 | 13.20 / 13.20 | 14.14 / 14.17 |
| after (two runs) | 6.67 / 6.68 | 8.33 / 8.34 | 9.43 / 9.42 | 12.79 / 12.82 | 13.76 / 13.76 |

T8: -0.40 ms (-3%). Down alone ~1.4 -> ~1.1 ms a round.
- **End to end:** solo DFlash2 (`QZ_QWEN4_SWITCH=0`, 256 tokens) 216.0 -> 217.1 t/s;
  `q4_dfbench` S = 2/4/8 285/374/467 (base) vs 276/386/465 t/s, within noise (batch rounds
  are wide or megakernel rounds).
- **Checks:** MSCHK 1/2/4/6/7 all `ok`; greedy solo and batch outputs identical to the
  base build (DFlash2 only, and with the switch); `q4_gate_mtp` PASS; `q4_gate_df` with
  `QZ_DF_BCHK=1`: the same near ties as the base build (`greedy 0` at char 399,
  `Z beside an image arrival` at char 690, `Z beside aborts` some runs), proposals equal.
- **Other kernels:** unchanged; only PC-relative constant offsets differ.

Not done:
- the dense 8-row kernels: the wide ones gain from pairing 16 rows, which 8 rows lack;
- the megakernel / cycle `cy_*` MoE audit. Its MoE code may have the same `vmcnt(0)`
  causes (flat loads in flight, loop preheaders).
- **Next step for down:** the same pair-list kernel for the wide round's two halves.

#### Piece 9b: the 8-row mix (2026-12-11)

The GatedResidual mix of the graph verifier (81 sublayers x `prequant` + `hc_di` +
`quant_hcr` + `hc_up`) cost ~2.7 ms of a T8 round, measured in-graph by launching each kernel
twice: `hc_di` 0.91, `quant_hcr` 0.26, `hc_up` 1.50 ms. Its weights are 2.1 MB a sublayer, so
at the HBM ceiling the whole mix would take ~0.45 ms. Every kernel was latency-bound, not
bandwidth-bound: `hc_up` took ~18 us a call to read 2 MB.

Two changes, both bit-identical:
- **`k_v8_hc_di`:** 60 blocks (one a CU); a block loads all its rows (at most `HD_R = 5`,
  N = 260) at once and reduces them under one barrier, instead of one row and one barrier at a
  time over 120 blocks. Same per-row sums. A host check aborts if a matrix has N > 300.
- **`k_v8_hc_upq`** replaces `quant_hcr` + `hc_up` in the graph verifier (the wide checks keep
  the two as their reference). It runs as 32 blocks x 1024 threads, 64 dims (two Q8 groups) a
  block:
  1. Every weight, scale, R and norm load is issued first; waves 0 .. VT-1 then quantize one
     row's `li` each (the `quant_hcr` sums) into LDS.
  2. One barrier, then 16 waves do the dots: wave w takes 8 dims x 2 of the 4 streams. The
     lane^4 partner sum is a DPP `row_ror:12` instead of `ds_bpermute` (lane 0 of each 8-lane
     group gets lane 4's value, the same sum). Gate inputs go to LDS.
  3. A second barrier, then wave t finishes row t dense, a dim a lane: the sigmoid, `R * inv
     * norm` (`R` and norm loaded at the start, `inv` by scalar loads), the sum in stream order,
     `mixed`, the taps and the Q8 quant in-wave.

| ms (MSCHK 2, graph) | T4 pos 276 | T4 pos 4116 | T8 pos 276 | T8 pos 4116 |
|---|---|---|---|---|
| after piece 9 | 9.43 | 10.22 | 12.79 | 13.76 |
| `hc_di` only | 9.45 | 10.23 | 12.66 | 13.69 |
| + `hc_upq` | 8.80 | 9.54 | 11.60 | 12.56 |

The mix kernels now cost ~0.92 (`hc_di`) + ~0.97 (`hc_upq`) ms of a T8 round.
- **Checks:** MSCHK 2 (twice; T8 11.61 / 12.60 ms at pos 276 / 4116), 4, 6 and 7 all `ok`;
  greedy solo and batch outputs identical to the base build, DFlash2 only and with the switch.
- **End to end:** solo DFlash2 (`QZ_QWEN4_SWITCH=0`, 256 tokens) 216.0 -> 227.0 t/s; with the
  switch 210.9 -> 216.0 t/s.

What was slow, in order found (each in the ISA):
- **The second block tail.** At 154 VGPRs (VT = 8, all four streams a wave) only one 4-wave
  block fit a CU; the 64-block grid put a second block on 4 CUs, after the first. VT = 4 at
  106 VGPRs fit two, so only T8 slowed down.
- **The per-wave quant.** Every wave re-quantizing all rows' `li` (32 SiLUs a lane with
  precise divides) is serial VALU on a one-wave-a-SIMD kernel.
- **A vector global load per (row, stream).** `Ap[t].inv[c]` with `c` from the wave index (a
  VGPR to the compiler) compiled to a global load with `vmcnt(0)` per use: 16 memory round
  trips a call. Staged in LDS (or scalar-indexed), no wait in the loop.
- **Sparse sigmoids.** The sigmoid and the terms ran per (row, stream) in every wave with 1 of
  8 lanes useful. Moving them after the barrier, a dim a lane, took `hc_upq` from ~1.6 to
  ~0.97 ms.
- **A race (found by the check):** per-half LDS staging indexed by the half's local stream
  `j` instead of `c = 2 * ch + j`.

Dead ends:
- `hc_di` with 120 blocks x 3 rows: slower (T8 +0.3 ms);
- `hc_di` with two 8-wave halves on alternate rows (1024 threads): 11 spills at VT = 8, T8
  +0.75 ms; VT = 4 unchanged;
- one 256-thread `hc_upq` block per Q8 group (64 blocks): the tail and VALU above.

#### Piece 10: short prefill through the verify rounds (2026-12-11)

A prompt chunk of 2 to 32 text rows (`QZ_Q4_PF_WIDE`, default 32, 0 = off) runs as
verify rounds of the 8-row graph verifier on the live state instead of the prefill
kernels: rounds of 8, then 4 / 3 / 2 rows (an exact split, no padded rows, no 1-row
round), every row accepted. Each round's row 0 commits in the round, the next round
replays the others (`n_rep`), and `commit_pending` the last round's. Code:
`q4p_engine::chunk_verify_on` / `chunk_verify` in `qwen4_prefill.h`.

Design decisions (the brief's points):
1. **Rows per stream:** the 8-row graph verifier (`verify`), not the wide round. A solo
   chunk is one stream, so the wide round's per-stream cap (`Q4_TMAX = 8`) would split it
   anyway, and the graph verifier is the cheaper 8-row round (piece 9).
2. **Commit all rows:** the DFlash2 round's mechanism, unchanged: `n_rep` replay between
   rounds, `commit_pending` at the end of the chunk. Rounds mix T = 8 and smaller (as the
   adaptive DFlash2 width does).
3. **The live state:** every Qwen4 prefill runs on the live state. Solo requests do, and so
   does a batch joiner (`take_slot` copies the live state into its slot after the prefill)
   and a resume (the store restores into the live state, then the chunks). So one path covers all
   three, with no slot view or copy. A joiner's chunk of 32 rows or fewer is one piece
   (`QZ_Q4_PF_SUB` >= 64), so no batch round runs between its verify rounds.
4. **What prefill also writes:**
   - the drafter's ring: each round's taps (`fill_df` / `commit_df`, as the DFlash2 round),
     also for rows below the request's drafter floor (the prefill kernels skip them only
     to save work);
   - the MTP entries: the rows' hidden (`rows[r].R`) is copied to the prefill buffer, and one
     `mtp_fill` runs over the chunk after its last round, which also sets `mtp_hidden` for
     `prefill_tail`;
   - the PLE n-gram rows and the history: `toks` per round, the verifier's own PLE rows;
   - the prefix cache's take points: unchanged (chunk boundaries do not move);
   - images: a request with images keeps the prefill kernels for all of its chunks.
5. **Where it pays:** the timing grid below. The routed path wins up to 32 rows at every
   position, and loses from 48 rows at short positions. The rule reads only the chunk's
   length.

Timing grid, MSCHK 2 (`P`: `engine.chunk` with the prefill kernels, `V`: `chunk_verify`;
no drafter, 2x MI50, ms):

| rows | P / V pos 276 | P / V pos 4116 | P / V pos 16916 |
|---|---|---|---|
| 2 | 49.5 / 8.9 | 74.9 / 9.9 | 64.4 / 10.6 |
| 4 | 51.3 / 11.2 | 78.2 / 11.9 | 67.6 / 12.2 |
| 8 | 53.2 / 14.6 | 81.3 / 15.9 | 70.1 / 16.0 |
| 16 | 59.0 / 29.5 | 84.9 / 31.8 | 74.3 / 31.6 |
| 32 | 62.7 / 60.1 | 90.0 / 64.7 | 78.7 / 64.5 |
| 48 | 66.5 / 90.0 | 94.4 / 96.5 | 82.7 / 96.7 |
| 64 | 70.2 / 119.5 | 97.8 / 127.6 | 88.9 / 127.8 |

V above is with one MTP fill per round. With one per chunk (kept), pos 4116: V16 29.9,
V32 58.9, V48 87.2, V64 114.2 ms.

Follow-up turn, time to first token (a ~4k / ~16k-token conversation, the follow-up's
assistant message and user turn as separate chunks):

| context | off | on |
|---|---|---|
| ~4k | 0.281 s | 0.083 s (3.4x) |
| ~16k | 0.260 s | 0.103 s (2.5x) |

Checks:
- **Shape checks:** MSCHK 2 `ok` at pos 276, 4116 and 16916 (`MSCHK_NS="20 300 1200"` in
  `docs/tasks/scripts/mschk.py`).
- **Same output solo, repeated and in a batch:** with the knob on, the same follow-up gives
  the same greedy output solo, again through the prefix cache, and as a joiner while another
  request decodes, at 4k and 16k.
- **Output vs the prefill kernels:** the answers differ in wording past the first sentence.
  Coherence probe: a question on a note's day and building is answered correctly either way.
- **Gates:** `q4_gate_mtp` PASS and `q4_gate_df` (`QZ_DF_BCHK=1`) PASS with the knob on.
- **Knob off:** the code path is the old one (`chunk_verify_on` is false).


#### Piece 11: wide leftovers (2026-12-11)

Method: each kernel launched twice in the round (an env bit per kernel, local only); the
round's growth is its in-graph cost. MSCHK 7 `2x8(R16)`, ms at pos 276 / 4116:

| kernel | cost |
|---|---|
| `k_v8_moe_geue_wide` (gate/up) | 3.71 / 3.82 |
| `k_v8_moe_down_wide` | 2.58 / 2.60 |
| `k_w_hc_up` (before) | 1.83 / 1.76 |
| `k_w_hc_di` | 1.50 / 1.41 |
| `k_w_gemv_2k<0>` (GDN QKVZ) | 1.05 / 1.08 |
| `k_v8_moe_gsus_router_wide` | 0.84 / 0.88 |
| `k_w_gdn_step` | 0.81 / 0.71 |
| `k_w_quant_hcr` (before) | 0.25 / 0.27 |

Kept (54be64a): the 16-row mix through `k_v8_hc_upq<16, q4w_ws>` (quant_hcr + hc_up in
one launch, 49 VGPRs, no spills; `QZ_WUPQ=0` the old pair, also used by 24-row rounds),
and `k_w_hc_di` under one barrier per block with the activations through scalar buffer
loads. `2x8(R16)` 17.93 / 19.40 -> 17.21 / 18.60 ms, every row bit-exact (MSCHK 7) and
the 8-row path unchanged (MSCHK 2).

Tried, reverted (R16 ms at pos 276 / 4116, base 17.21 / 18.60):
- `k_v8_moe_down_pairs` for the halves: 17.42 / 18.94 (a weight tile read per pair).
- down's row groups adjacent in the grid (L2 sharing): 17.13 / 18.67 (noise).
- `k_w_hc_di` two rows a step: 74 VGPRs, 17.30 / 19.74.
- `k_v8_hc_di<8>` per row group (60 x 2): 79 VGPRs, 17.49 / 18.94.
- QKVZ pipelined with dword scales and global stores: 81 VGPRs, 17.37 / 18.90.

Goal: R16 at pos 4116 <= 18 ms not met (18.60; the must, <= 20, met). `q4_dfbench` after
54be64a, S = 2/4/8: 300/378/478 t/s (the 8-stream goal, >= 460, met).

#### Wide verifier ISA tuning (2026-12-12)

Compared with `a12f198` on two gfx906 cards. In `k_w_hc_di` each block now holds four
activation rows and reuses them over up to nine output rows. Keeping 120 blocks and
using two, three or four groups through R8, R12 and R16 gives shorter batches more
blocks per group. R17–24 uses six groups in 180 blocks.

Start each integer dot with `DOT4Z`. Each lane sends its neighbour the partial dot
that neighbour needs. One DPP swap completes the pair. `v8_tsum_even<2>` selects the
row pair at XOR 32 and preserves the tree of floating-point additions. This takes
39 VGPRs and 48 SGPRs per thread/wave respectively, down from 62 and 62, with no spills.

Isolated HIP event timings in ms for 81 launches with synthetic Q8 inputs. The harness
alternated the two builds' code objects and checked the outputs bit for bit. At R16
the table gives the median of three runs.

| Rows | Before | After |
|---|---:|---:|
| 4 | 0.810 | 0.611 |
| 8 | 0.852 | 0.731 |
| 12 | 1.054 | 0.900 |
| 16 | 1.152 | 1.037 |
| 24 | 1.639 | 1.441 |

Rejected in isolation: contiguous activation storage removed scalar waits but slowed
R16. Deeper weight prefetch increased register use. Staggering QKVZ's two 1024-byte
loads and sharing its weights across 16 rows in a 1024-thread block both lost to the
existing paired eight-row kernel.

Full wide round on Qwen4-35B-A3B Q8_0 with `QZ_Q4_MSCHK=7` and batch MTP
enabled. Times are medians in ms over three prompts per position. All twelve
shapes matched the graph verifier on both rounds, including replay.

| Shape | Position | Before | After |
|---|---:|---:|---:|
| 8x2 | 196 | 16.28 | 16.03 |
| 8x2 | 4116 | 18.16 | 17.84 |
| 2x8 | 196 | 16.80 | 16.46 |
| 2x8 | 4116 | 18.05 | 17.85 |

The last median meets the 18 ms target on this workload. The three tuned
measurements were 17.68, 17.85 and 18.96 ms.

#### Full-round MoE down projection at R16 (2026-12-12)

At R16, gate/up already reads each routed expert once. Down used two independent
eight-row lists. In eight-stream greedy MTP traces, 19.2 experts per layer on
short prompts and 14.1 on the long prompt appeared in both lists. Counting the
shared expert too, one list cuts the requested Q8 weight bytes by 24% and 18%.
These estimates count logical loads. Some repeated loads can hit in cache.

`k_v8_moe_down_full16` uses one block per CU and keeps all 16 rows in LDS.
Nine waves handle up to 36 output dimensions per block. Each wave prefetches
two experts ahead and reads two packed words of slot indices per expert.
Lane zero of each 16-lane group writes weighted dots into LDS. After a wave
barrier, each lane owns one row and sums its eight slots in order, then adds
the shared expert. The gfx906 build uses 64,960 bytes LDS, 32 VGPRs and
no spills. Other row counts keep the two-half kernel.

The first full-list version slowed down at nine waves per CU. Splitting
the expert list between waves also lost. The improvements came from staging
the shared activations, packing slots and parallelizing the final sums.

Against `94a7687` on Qwen4-35B-A3B Q8_0, `QZ_Q4_MSCHK=7` at position 196
gave a median 8x2 verify time of 16.145 → 15.885 ms across four prompts.
All 12 shapes matched on both rounds. `QZ_Q4_MSCHK=4` matched the individual
MoE outputs at R16 and R12 on both cards.

In rocprofv3, grouping dispatches by `k_w_embed` and keeping only R16,
the 40 down kernels took the following mean ms on Agent 1. The same
eight-stream greedy MTP workload ran for 160 generated tokens per stream.
The 16000 setting of `rounds.py` gave about 14,690 actual prompt tokens.
The round counts differ because streams join and leave at different times.

| Prompt | R16 rounds before / after | Before | After |
|---|---:|---:|---:|
| Short | 77 / 75 | 2.994 | 2.670 |
| Long | 60 / 59 | 3.019 | 2.728 |

An isolated comparison with synthetic Q8 weights and activations matched
all output bits across 40 layers for 77 short and 65 long routing masks
and for each distinct expert count from 8 to 128.

#### Later optimizations (parked 2026-12-10; after the wide round and DFlash2 work)

Not on the critical path; each needs its own bit check and before/after timing.

Back-ports from the wide kernels to the non-wide paths. Start these only once the wide
pieces stop using the `VT = 8` kernels as their reference, since the wide checks compare
against those kernels' compiled code.
- (Done for T8 in piece 9, with a smaller gain than estimated here.) **Experts down at 8 rows** (`k_v8_moe_down<8>`, the solo graph verifier, so solo DFlash2
  too). Round 2 found in the shared design:
  - a register copy in the prefetch (`w1 = w2`) that forces `s_waitcnt vmcnt(0)` on every
    weight load;
  - workspace reads (`ws->umask / uslot / wts`) compiled to `flat_load`.

  The 8-row kernel reads 867 MB in 2.57 ms (337 GB/s), while gate/up reaches ~630. Apply
  the ping-pong prefetch, the metadata in LDS and the grid sizing of `k_v8_moe_down_wide`.
  Expected ~1.5 ms over 40 layers, ~1 ms off a T8 round.
- **Router at 8 rows** (`k_v8_moe_gsus_router<8>`, 1.28 ms at ~100 GB/s). Apply what
  `k_v8_moe_gsus_router_wide` does (16 rows in 1.30 ms): activations staged in LDS, the
  rows' `mixed` pointers hoisted to SGPRs, fewer VGPRs, a grid with no second-wave tail.
  Expected ~0.7-0.9 ms, ~0.5 ms off a T8 round.

  These two together: ~1.5 ms off the 17.8 ms T8 round (~8%), for solo DFlash2 and for any
  8-row round.
- **The same patterns elsewhere:** the batch megakernel (`q4_verify`) and the decode
  cycle (`q4_cycle`) run their own `cy_*` MoE code, not these kernels. Read their ISA for
  the same defects (generic `flat_load` of workspace fields, `vmcnt(0)` after each
  prefetch, per-row pointer chases in the inner loop).
- **The other 8-row graph-verifier kernels:** piece 3's fixes (`glc=1` weight loads,
  same-CU paired `120 x 512` GEMV grids, `qz_sptr` row pointers in SGPRs) may apply to
  `k_v8_gemv_2k`, `k_v8_hc_di / hc_up`, `k_v8_vocab` at 8 rows.

New uses of the wide round:
- (Done in piece 10, through the 8-row verifier rounds.) **Short prefill chunks.** A stream's rows in the wide round are consecutive positions,
  i.e. a prefill chunk. Prefill at small M costs 84 ms for 8 tokens at pos 4116 (half of
  it attention scanning the context); a 16-row wide round is ~25 ms. Route chunks of at
  most 16 tokens (a follow-up turn or a tool result on a long conversation) through it,
  every row committed (n_rep = all rows). Needs piece 4's round.

Left over in the wide kernels (after piece 11, which measured each one; see there):
- **MoE gate/up and down:** in-graph ~3.8 and ~2.6 ms a round for ~3.37 and ~1.71 GB:
  at the bandwidth ceiling. Only fewer bytes would help; the two row halves share few
  experts (an L2-sharing grid order gave nothing).
- **GDN QKVZ** (`k_w_gemv_2k<0>`): ~1.08 ms, ~350 GB/s. A pipelined loop needs ~80 VGPRs
  (one block a CU) and was slower; a 16-row variant would need 32 KB LDS a block.
- **hc_di:** ~1.4 ms for ~2.1 MB a launch (latency-bound, 81 launches). Batching the
  barriers was neutral; the 8-row layout (all rows' weights first) needs 79 VGPRs and
  was slower at 16 rows.
- **Exchange:** 80 TP2 exchanges, ~1.6 ms; the fp32 payload is fixed by bit-exactness
  (the graph verifier's sums), so only overlap with the producing kernel remains, a
  cross-card protocol change.
- **Indexer projection** (`k_w_wkv_idx`) and **GDN at 8x2**: not measured further.

## Earlier phase notes (Qwen3.8 and Inkling, slice path)

### Qwen3.8 (now step C)

Joiners, interleaved prefill, images, S = 1 on DSpine/MTP without parking.

Status (2026-12-10): joiners, interleaved prefill and images done on the slice path
(`03dcaf6`), ahead of phases 3-4. New requests join a running batch (no solo first
slice); a joiner's prefill chunk runs in `QZ_Q35_PF_SUB` pieces (1024) with a round before
each, only while 2+ streams decode (the multi-stream verify takes 2 or 3: `ops.min_round`);
per-stream rope shift in the verify, the MTP catch-up and the MTP drafts; image requests
yield, park under their content keys and batch. Gates: image joiners and text joiners give
their solo tokens. Known, not from this work: 3-stream text batches diverge from solo
(on the commit before it too).

Left: onto the loop; S = 1 has no batched verify, so the last stream must move slot ->
live and continue on DSpine/MTP.

### Inkling (now step D)

The same, with DSpark per stream and the wide verify.

Status (2026-12-10): joiners, interleaved prefill (`QZ_INK_PF_SUB`, 1024; any stream
count) and images done on the slice path (`03dcaf6`). With batching on, a request's last
prompt row goes through the decode step, as a joiner's first round computes it (this
changes short-prompt solo text; it stays greedy). Gates with `QZ_INK_WMAX=8`: an 8k joiner
(the streams' largest gap 1.59 s -> 0.56 s), early completion, an image joiner, a text
request joining an image one: all give their solo tokens.

Left: onto the loop; S = 1 without parking.

### Slice machinery removal (now step E)

Delete everything listed under "what goes", rewrite docs/concurrent-serving.md and the
configuration entries (joiners on every model, `QZ_Q35_PF_SUB`, `QZ_INK_PF_SUB`, image
batching on Qwen3.8 and Inkling are not in them yet).

## Open choices

- Prefill chunk per step: smaller = smoother decode for the others, slower first token.
- Admission when the page pool is short: wait, or admit with a smaller context reserve.
