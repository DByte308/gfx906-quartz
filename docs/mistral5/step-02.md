# Step 02: weights on two cards, TP2 split, memory ledger

Phase A (correct model). Plan: [mistral5-plan.md](../mistral5-plan.md), stage 2.
Depends on step 01.

## Brief

### Goal
`qz_create` loads every weight of the NemoChonk GGUF onto the two MI50s with the TP2 split. It
prints the per-card memory ledger and stops with "engine not implemented (step 02)". Every
loaded byte can be traced back to the GGUF. No kernels run except the loader's copies.

### Work in
The `mistral5` worktree only. Local commits; never push.

**Shared change first**, in its own commit: MXFP4 in `quartz/loader.cpp` and `quartz/repack.h`.
- Two planes per tensor, as SYNC's Low2 layout: a payload plane of 16 bytes per 32-weight block
  and an E8M0 plane of 1 byte per block.
- Row-major, compact stride: G = K/32 blocks per row, no padding.
- The payload keeps the GGUF byte pairing (low nibble j, high nibble j+16), remapped through
  the **Low2** code table. Positive-zero padding, where a row needs it, is `0x33`.
- Slicing: rows (expert FF rows), or contraction columns in whole 32-element blocks.
- Every other arch is unchanged: the loader's Q8_0/F32 paths keep their bytes, and qwen4's
  `plan()` ledger is byte-identical before and after (plan only, no GPU).

**Then the arch** (`quartz/arch/mistral5/`):
- `m5_tp.h`: the slice spec for `QZ_NC` cards, written for 2 now. It must be correct at 4 later,
  but the TP4 gate is stage 9.
- `m5_preflight.h`: per-card need from `plan()` plus the context reservation. It refuses with
  the largest `--max-ctx` that fits. The per-position cost is a function in one place
  (FP16 K/V + index keys, MTP cache only when MTP is loaded).
- `m5_model.cpp`: loader callbacks (`slice`, `host`, `skip`), the load, the ledger.

### Reuse
- Low2 code table and pack/unpack: `mxfp4-mi50/nemo/encoding/code.h`
  (`recode::low2`, `pack<Low2>`, `unpack<Low2>`). Port the table; don't include lab files.
- The split: PR #48's TP2 slicing in `nc_engine.h` (`refs/pr/48`). The lab's
  `results/nemo/model/q8/native.patch` and `import-q8.patch` show where PR #48 broke on Q8_0
  column slicing. Main's loader already slices Q8_0 in 32-column blocks, so dense weights stay
  native.
- Pattern: `qwen4_tp.h` (spec function), `qwen4_preflight.h`, and qwen4's host-pinned
  `token_embd` in `qwen4_model.cpp`.
- Memory replay for comparison: `mxfp4-mi50/nemo/route/tp2_memory.py`.

### Decisions already taken
- **Dense weights:** native Q8_0 planes (main's loader). No FP16 copies, no BF16 staging.
- **Embeddings:** Q8_0 `token_embd` in pinned host memory, **one copy serving both cards**
  (the loader's `host` callback). Rows are dequantized to FP32 at lookup (step 3). Claude
  (autonomous): this saves about 0.84 GiB per card versus a VRAM copy, about 76K positions of
  context, and a lookup reads only a few KiB per token.
- **Split (TP2):**
  - MQA: Q heads 8 per card. The single KV head and its K/V projections are replicated.
    `attn_output` is split by contraction blocks of the local heads.
  - Indexer: replicated (KV split is a later decision).
  - GDP: the 24 heads/groups split 12 per card, with their conv channels, dt/a entries and the
    output contraction blocks.
  - MoE: every expert split across cards: up rows 4,096 → 2,048 per card, down contraction
    blocks to match (per card up 2,048 × 768, down 768 × 2,048, as SYNC measured). The shared
    expert and the dense FFNs (12,288) are split the same way.
  - Router, latent down/up (768), norms and hyper-connection tensors: replicated.
  - Output head: vocabulary rows split in halves.
  - Where PR #48's split differs from this, stop and report before choosing.
- **MTP block (`blk.40`):** loaded only when MTP is enabled (`QZ_M5_MTP=1`), off by default
  until stage 7. Claude (autonomous): this follows the lab, where it costs about 0.9 GiB per
  card.

### GPUs
Both MI50s (buses 43 and 63) are held by the user unit `nemochonk-hold` (the lab's idle
instance). Before a GPU test, run `systemctl --user stop nemochonk-hold`. After the step's
tests, restore it with `bash build/nemo/model/restore.sh`, run from
`/home/iacopo/projects/mxfp4-mi50`, and check that it reports loaded. Keep both cards at 110 W.
Never leave the cards unheld at the end of the step.

### Gate (each ≤ 5 min)
1. **Ledger by plan (no GPU, seconds).** For each card, `plan()` bytes per tensor class
   (dense Q8_0, MXFP4 payload, E8M0, norms/F32, host) equal an independent Python sum from the
   GGUF header and the split table, to the byte. Report both cards' totals next to the lab's
   24.58 GiB (native Q8_0, embeddings excluded).
2. **Shared change, other archs:** qwen4's `plan()` ledger is byte-identical before and after.
   Device ISA of all existing TUs is unchanged.
3. **Real load (two MI50s).** Wall time, the per-card ledger, free VRAM after load, host pinned
   bytes. It must finish in < 5 min.
4. **Round trip.** After the load, copy back and invert (planes → Low2 inverse → GGUF block
   bytes; Q8_0 planes → GGUF blocks) every tensor of blocks 0 (GDP, dense), 3 (MQA, MoE) and 38
   (dense). Also `output.weight` (both halves) and `token_embd` (host). For **every** MoE layer,
   check experts 0, 255 and 511 in full. Compare them against the sliced GGUF bytes: byte for
   byte, zero differences.
5. **Preflight:** a `--max-ctx` that is too large is refused with a suggestion that then loads.

### Out of scope
Any forward computation, the R1 reference path (step 03), MTP behaviour, TP4 runs and
performance.

### Report back (append below)
The commits (shared one first), the split table as implemented, the gate output with timings,
any difference from PR #48, and confirmation that `nemochonk-hold` was restored (its log line
and both cards' free MiB).

## Report

_(Codex appends here.)_

### 2026-12-19 — Stopped for a TP2 split decision

Merged local `main` into `mistral5` in `5014309`. The split comparison triggered
the stop condition in the brief before implementation. No split was selected.
There are no loader or architecture changes, and the five gates have not run.

Two tensor families differ. Both revisions of PR #48 agree with the lab's
`nemo/route/tp2_memory.py` split sets. Line numbers below refer to
`quartz/arch/nemochonk/nc_engine.h` in the PR.

| Tensor | Brief, per card | PR #48, per card | Source lines at `8fa8013` / `576d6fd` |
|---|---|---|---|
| `ffn_latent_up.weight` | Replicate 768 input columns | Split the contraction into 384 columns, equivalent to 12 native Q8_0 blocks per row | 518–523 / 476–481 |
| GDP `ssm_norm.weight` | Replicate all 1,536 F32 values | Split with the local groups, 12 × 64 = 768 values | 470–474 / 428–432 |

`ffn_latent_down.weight` stays replicated in both. The latent-up difference
is about which columns each card owns, independent of the known Q8_0
element-to-block index conversion. The norm difference is specific to GDP.

From `results/nemo/model/inventory.csv`, replicating both adds **35,192,832
bytes per card** with MTP off (28 × 1,253,376 bytes for latent up plus
32 × 3,072 bytes for GDP norms). With MTP on the difference is 36,446,208
bytes per card. These are raw weight deltas before allocation overhead.
The maintainer needs to choose replication or the PR split for each family.

No GPU test started. The original `nemochonk-hold` unit stayed active and
running with PID 741239. No stop or restore was needed. The restore script
creates a new unit under that same name. The live PID matched the loaded
record in `build/nemo/model/hold.log`.

```text
{"status": "loaded", "pid": 741239, "context": 33024, "seconds": 23.9}
43 free MiB 171   power cap 110 W
63 free MiB 171   power cap 110 W
```

### 2026-12-19 — Step 02 complete

All five gates passed on the sh0wie Q8_0/MXFP4/MTP GGUF. With MTP off,
each MI50 holds **24.580558 GiB** of weights. The readback covered
**4,076,704,872 bytes with zero differences**. No forward or link-test
kernel ran. The context numbers below cover weights and the FP16 cache
reservation only. They do not establish a serving capacity.

#### Local implementation commits

Local `main` merged in `4c6ba4f`. The implementation on `mistral5` followed
in this order.

1. `fbdcbaa` — Shared loader and repacker. Compact, row-major MXFP4 planes
   carry 16 Low2 bytes and one unchanged E8M0 byte per 32 weights. The
   nibble pair stays at positions j and j+16. A padded row uses `0x33`.
2. `9b0f1b4` — Mistral5 split, placement hooks, context ledger, load and
   cleanup. The embedding stays native Q8_0 in one mapped host allocation
   per plane. Block 40 loads only if present and `QZ_M5_MTP=1`.
3. `2474fd3` — Corrected preflight for the measured MI50 allocation
   granularity and upload queue cost.

#### TP2 placement

The maintainer resolved both differences in the earlier stop report in
favor of PR #48. **GDP `ssm_norm.weight` follows its local heads.
`ffn_latent_up.weight` contracts 384 columns per card.** The latent-up
partial and the shared expert partial will use the same cross-card sum
in fixed card order, card 0 then card 1. The reduction belongs to the
forward pass and was not run here.

| Family | Placement on each card |
|---|---|
| GDP Q, K, V and gate | 12 of 24 groups. Q has 1,536 rows. Each of three updates has 1,536 K and 768 V rows. Gate has 768 rows. |
| GDP conv, alpha, beta, A, dt, norm, output | 8,448 conv channels in Q, K0–2, V0–2 order. Alpha, A and dt have 12 entries each, beta has 3 × 12 rows. Norm has 768 F32 values. Output contracts 24 Q8_0 blocks. |
| MQA and indexer | 8 Q heads (2,048 rows) and 64 output contraction blocks. Replicate the single KV head, both projections and the entire indexer. |
| Dense FFN | 6,144 up rows and 192 down contraction blocks. |
| Routed experts | Split every one of the 512 experts. Up is 2,048 × 768 and down is 768 × 2,048 (64 contraction blocks), in rows × columns. |
| Shared expert and latent projections | 2,048 up rows, 64 down blocks. Replicate latent down. Latent up gets 12 Q8_0 blocks. |
| Other tensors | Replicate router and bias, remaining norms, hyper-connections and NextN-specific projections. The optional block 40 follows the MQA/MoE rules. |
| Vocabulary | 131,072 output rows. Card 0 owns both pinned embedding planes and card 1 shares their addresses. |

The logical split agrees with PR #48 (`8fa8013`). The native Q8_0
contractions use 32-column block indices throughout, correcting the
PR's element indices. Experts use the lab's Low2 encoding. Dense weights
and the shared embedding keep the GGUF Q8_0 bytes without FP16 expansion
or BF16 staging.

#### 1. Plan versus independent GGUF sum

The CPU probe used the real hooks and `plan()` in 0.402 s. An independent
Python pass used the lab's read-only `meta.py` header parser, GGUF shapes,
KV-head array and a separate split table in 0.580 s. All 1,075 tensor
entries per card and mode agreed on shape, stride, ownership and byte
count, including skipped tensors. All class deltas were zero.

| MTP | Card | Q8_0 VRAM | Low2 payload | E8M0 | F32 | VRAM total (bytes) | GiB | Host bytes owned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Off | 0 | 2,252,734,464 | 22,548,578,304 | 1,409,286,144 | 182,574,652 | 26,393,173,564 | 24.580558 | 855,638,016 |
| Off | 1 | 2,252,734,464 | 22,548,578,304 | 1,409,286,144 | 182,574,652 | 26,393,173,564 | 24.580558 | 0 |
| On | 0 | 2,307,047,424 | 23,353,884,672 | 1,459,617,792 | 189,019,708 | 27,309,569,596 | 25.434019 | 855,638,016 |
| On | 1 | 2,307,047,424 | 23,353,884,672 | 1,459,617,792 | 189,019,708 | 27,309,569,596 | 25.434019 | 0 |

The lab's `tp2_memory.py` native replay excludes embeddings and block 40.
Both default totals round to its 24.58 GiB and fall below 24.6 GiB.
Loading block 40 adds 916,396,032 weight bytes per card.

#### 2. Shared loader regression checks

- Qwen4-35B-A3B Q8_0, two shards, CPU only. The serialized `plan()`
  ledgers for 912 tensors on each card matched by `cmp` before and after
  (0.173 s and 0.145 s). Each card planned 19,103,973,120 VRAM bytes.
  Host ownership was 22,300,831,744 and 0 bytes. Both files had SHA-256
  `60c03e386a6c512ea66347728693a47d9fd001c12b9242ec19fe045ed2f5dede`.
- All 16 library translation units matched the merge baseline in gfx906
  device assembly. All 578 function bodies were byte-identical. The file
  comparison normalized only the compiler-generated `__hip_cuid_` suffix.
  The two builds took 78.676 s and 79.153 s. Rebuilding the changed
  Mistral5 unit after the preflight fix took 1.302 s and the final
  comparison took 1.129 s.
- A 0.083 s host staging check passed all 256 payload bytes, signed zeros,
  exponent preservation, compact rows, noncontiguous columns, positive-zero
  padding and inversion.

#### 3. Two-card load

Both MI50s started with 34,321,989,632 bytes free according to HIP.
The pinned Q8_0 embedding used 855,638,016 bytes (816 MiB) total. The
measured VRAM decrease matched the allocation replay on both cards in
both modes. The figures below include allocation overhead and the upload
queue. Context is budgeted only.

| Run | Loader | Wall time | VRAM decrease per card | Card 0 free | Card 1 free |
|---|---:|---:|---:|---:|---:|
| Default `qz_create`, suggested context | 20.520 s | 20.804 s in API, 20.946 s process | 26,621,247,488 B | 7,344 MiB | 7,344 MiB |
| MTP on, context 33,024, same loader with readback probe | 21.117 s | 21.350 s to load, 23.667 s process including readback | 27,697,086,464 B | 6,318 MiB | 6,318 MiB |

The default call printed `mistral5: engine not implemented (step 02)`
and returned null as required. Both runs left zero tracked weights, host
allocations or registered mappings after cleanup.

#### 4. Inverse readback

The MTP-enabled probe used the architecture's load and sharing code. It
copied the device planes to the CPU, inverted Low2, reassembled each
GGUF block with its original scale, and compared F32 directly. Expected
offsets came from the independent Python manifest and source coordinates
were derived without using the loader's slice maps. Both cards pointed at
the same host planes. The comparison took 2.142 s.

| Checked bytes | Card 0 | Card 1 |
|---|---:|---:|
| All 72 tensors in blocks 0, 3 and 38, including all 512 experts in block 3 | 1,042,336,308 | 1,042,336,308 |
| Output halves | 427,819,008 | 427,819,008 |
| Shared host embedding, checked once | 855,638,016 | 0 |
| Full up and down for experts 0, 255 and 511 in the other 28 MoE layers, including block 40 | 140,378,112 | 140,378,112 |

All 29 MoE layers were covered. **Zero differing bytes.**

#### 5. Context refusal and retry

The first weight-only replay overestimated available context by 171.1875 MiB
per card. A 0.299 s allocation probe measured 146 MiB for the first upload
stream and 258 MiB per guarded arena chunk on both MI50s. Creating a
temporary stream in preflight consumed another 2 MiB on the subsequent
load. The final estimate uses the measured startup cost and 2 MiB
allocation rounding without creating a probe stream. These are MI50
runtime assumptions.

FP16 K, V and index keys cost 10,240 bytes per position per card for
eight MQA layers, or 11,520 with the ninth layer loaded. The final
`qz_create` refusal took 0.267 s (0.385 s process) before loading weights.

```text
mistral5: requested context 1048576 is too large, --max-ctx 752025 fits
```

The suggested value loaded in gate 3. Each card had 7,700,742,144 bytes
free after loading weights. Reserving 7,700,736,000 bytes for 752,025
positions leaves 6,144 bytes, less than one additional position.

#### GPU handback

The user unit was stopped before GPU work. The first restore attempt
raced asynchronous VRAM release and failed the lab's idle check. Retrying
after release succeeded. Subsequent runs waited for both cards to clear
before restoring, including after the failed fit check. The final
`bash build/nemo/model/restore.sh` ran from `/home/iacopo/projects/mxfp4-mi50`.
The loaded PID matched the active unit. Both caps stayed at 110 W.

```text
{"status": "loaded", "pid": 813537, "context": 33024, "seconds": 23.23}
MainPID=813537
ActiveState=active
43 free MiB 171   power cap 110 W
63 free MiB 171   power cap 110 W
```
