# Troubleshooting

Start-up problems, in the order the server meets them. Messages go to stderr
with a time stamp; the lines before an `error:` line give the engine's reason.

## Before the load

The server checks these first and exits with code 2.

| Message | Cause and fix |
|---|---|
| ``… libquartz.so not found: run `make` first`` | The library is not built, or `--lib` points elsewhere. |
| `--model … No such file or directory` | Wrong path to the GGUF (same for `--drafter`, `--mmproj`). |
| `… is not a GGUF file (is the download complete?)` | A partial or wrong download. Compare the size with the model page. |
| `cannot listen on 127.0.0.1:8090 … Address already in use` | Another server is running. Stop it or pass `--port`. |

## During the load

| Message | Cause and fix |
|---|---|
| `error: engine load failed …` | The engine refused the setup; the lines above say why. Usually a Qwen3.8 target without the MTP block, an unsupported model, or not enough free memory. |
| `RuntimeError: projector load failed: <path>` | `--mmproj` is not the model's projector (`qwen3vl_merger` for Qwen3.8 and Qwen4, `inkling2v` for Inkling, `pixtral` for NemoChonk), or there is no memory left for it. For NemoChonk the line above it says why the cards did not take the projector; the CPU encoder it then tries needs `make mtmd`. |
| `qwen4: … is not the Qwen4-35B-A3B Q8_0 GGUF quartz supports` | A different conversion or quantisation of Qwen4. The lines after it list what the file carries. Pass the first file of unsloth's Q8_0 split. |
| `qwen4: the model and prefix checkpoints need X GB of pinned host memory, Y GB is available` | Qwen4 pins its engram table in host RAM (22.7 GB with the checkpoints) and wants it under 90 % of the available memory. Close other programs or add RAM. |
| `qwen4: TP2 only: …` | `--tp 4` or a TP4 library with Qwen4. It runs on two cards only. |
| `card N (HIP n) has X of 34.3 GB free and this start needs about Y GB` | Not enough free VRAM. The next line gives the largest `--max-ctx` that fits and says whether another process holds memory. Lower `--max-ctx` or drop `--drafter`. `QZ_NO_PREFLIGHT=1` loads anyway. |
| `HIP 0 and HIP 1 are not a usable pair (…); usable pairs: …` | With `QZ_LINK=p2p`: the two cards are not both gfx906 or have no peer access. Drop `QZ_LINK`, so the exchange goes through host memory, or pick a listed pair with `QZ_DEVICES=a,b`. |
| `peer check: … did not finish` | Nothing was written across the link in 10 s, so the kernel may still be stuck and quartz stops. With `QZ_LINK` unset or `auto` the server restarts once with `QZ_LINK=host`; with `QZ_LINK=p2p` this is the end. Check the PCIe topology and the IOMMU. |
| `peer check: … words arrived wrong` | Data written by one card into the other did not arrive intact. With `auto` the engine moves the exchange to host memory by itself and says so; `QZ_LINK=p2p` refuses. Check the PCIe topology, the IOMMU and peer-to-peer settings. |
| `link check: … did not finish` or `… arrived wrong` | The same two failures for the host link, when there is no peer access: the cards reach pinned host memory badly. A platform problem: look for IOMMU faults in `dmesg`. |
| `host mailbox (card N, …): HIP a maps it at …; HIP b at …` | `qz_xalloc` cannot give both cards one address for a pinned host mailbox, which the exchange needs. Same platform problem as the row above; `QZ_LINK=p2p` never asks for it. |

These lines are normal: `memory per card: …` (the memory check's estimate),
`peer link ok: …` or `link host (no P2P): …` (which link the engine took), and
`devices: N of M are gfx906, using HIP …`.

## Cards

- quartz runs on two gfx906 cards with 32 GB each, or on four (experimental:
  `make tp4`, `--tp 4`). With two cards peer access makes it faster but is not
  required; with four every pair must have peer access, and `QZ_LINK=host` is
  two cards only. 16 GB cards, a single card and three cards are not supported.
- If peer access is expected but the start takes the host link, check the BIOS
  (Above 4G decoding / large BAR), the IOMMU (off, or `iommu=pt` on the kernel
  command line), and the slots (both cards on the same CPU).
  `rocm-smi --showtopo` shows whether the cards reach each other.

## The link

`QZ_LINK` picks how the cards reach each other: `auto` (the default) takes a peer
pair when there is one and pinned host memory otherwise, `p2p` and `host` force
one of the two ([configuration](configuration.md)). The start log says which was
taken and the start-up summary repeats it (`… | link host (no P2P) | …`):

- `peer link ok: HIP 0 -> 1 … GB/s` — peer access, the fast path.
- `link host (no P2P): … GB/s, flag round trip … us` — pinned host memory. The
  same arithmetic and the same greedy output, roughly 5-20 % slower.
- `start: the peer check hung, so the peer link cannot be used: restarting once
  with QZ_LINK=host, …` — the server's own line, after a start that gave up on a
  hanging peer check in `auto` mode. One restart, never a loop.

## After ready

The engine calls `exit(1)` on a device error, so the server's own supervisor
starts the process again:

- `run: the server died after ready: code 1 after 312 s, restarting in 5 s (1/5)`
  — how it ended (`code N`, or `signal SIGSEGV`), how long it ran after ready,
  and the wait before the next start. The wait doubles on each quick death, to
  60 s; a run of 10 minutes clears it.
- `run: the server died 6 times in a row after ready, giving up` — the restarts
  ran out (`QZ_RUN_RESTARTS`, [configuration](configuration.md)): the supervisor
  exits with code 1.

## While running

| Symptom | Cause and fix |
|---|---|
| Decode stalls for 100 ms or more, now and then | KFD evicted the process's queues: the kernel migrated a host page the GPUs map (`evicted_ms` in `/sys/class/kfd/kfd/proc/<pid>/stats_*` grows). It follows memory pressure, such as a full page cache. The loader keeps the weights out of the cache (`QZ_KEEP_PAGECACHE` unset); leave free memory, and check other heavy readers. |
| A short request waits while a long one runs | Requests run FIFO with no time slices. A batchable request joins the running ones between rounds (it waits only for a free batch slot); one that cannot batch, or any request while every slot is busy, waits for a running request to end. `QZ_SCHED_LOG=1` shows the joins and stops. |
| Image requests fail | Images need `--mmproj` and must be base64 `data:` URLs. |
| The drafter is not used | `--drafter` is missing, or (Qwen) batched prefill is off for lack of memory; the start log says so. |
| Decode on prose is slower with the drafter | Drafts are accepted less on prose. The drafter switch, on by default, avoids that (Qwen runs DSpine only inside its triggers, and both models leave the drafter when it falls behind); check that `QZ_NO_SWITCH` is not set. |
| Two runs of the same request and seed differ | The drafters follow measured timing. Sampled, on both models: the round width and the switch move the sampler's draws onto other rows; `QZ_NO_SWITCH=1` (Qwen) and `QZ_DS_ROWS=8 QZ_NO_SWITCH=1` (Inkling) pin them. Greedy: Inkling gives the same tokens with or without its drafter; Qwen's switch points (the triggers are fixed by the text, but the speed rule and the blind probe follow measured tok/s, kept across requests) move which positions land in 12-row DSpine rounds, which can differ from 8-row ones at a near tie, and `QZ_NO_SWITCH=1` pins it. No link mode changes any of this. Qwen4 samples keyed by position: a seeded request gives the same tokens with any drafter, batch or switch point (unless `QZ_Q4_KEYED=0`). |
