# Step 09a: TP4

Phase D, stage 9. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 9. Depends on step 08b.

## Brief

### Goal
Mistral5 at four cards: `make tp4` builds it, it runs correctly as four virtual cards on our two
MI50s (`QZ_TP=4 QZ_VIRT=2`), and a CPU four-way run checks its arithmetic. This machine has only
two MI50s (maintainer decision: build and check here; the four-GPU run comes later elsewhere).
Speed is not measured: the virtual cards share each GPU.

### Design: tensor split across four, as the codebase does it
`docs/architecture.md`, "Four cards": `QZ_NC` from `core/nc.h`, one inbox slot per peer
(`kernels/xchg.h`), sums `(p0 + p1) + (p2 + p3)` in card order on every card, **two hops**
(pair partner `me ^ 1`, then cross partner `me ^ 2`) so no GPU writes to two peers at once, head
merge with `qz_xfold` (max, lower ID on ties). qwen35 and inkling2 are the examples
(`qwen35_tp.h`, `ink2_tp.h`). (Qwen4's four cards are a two-pair pipeline instead; we follow the
tensor split, as PR #48 did.)

The four-way split (`m5_tp.h` for `QZ_NC=4`), following the TP2 decisions:
- MQA: 4 Q heads per card; the KV head and the indexer replicated.
- GDP: 6 heads per card, `ssm_norm` split with its heads.
- Experts: rows split, 1,024 × 768 up and 768 × 1,024 down per card. PR #48's note on LDS sized
  for 1,024 values per expert applies here: check the MoE kernels at the new shapes.
- `ffn_latent_up` split by contraction (192 per card), joined with the shared expert's sum.
- Output head split by vocabulary (65,536 rows per card). The host embedding: one copy for all.
- **Precision as TP2:** FP32 partials (PR #48 uses FP16 all-reduce: not taken).

### Orders
Every split contraction at four cards sums `(p0 + p1) + (p2 + p3)`. R1 at `QZ_NC=4` and a CPU
`cpu_tp4` (generalize `cpu_tp2` and `r1_replay` to N splits) follow it. Within a card each
kernel keeps its TP2 order on its smaller slice where the slice shape allows; where a kernel needs
a different tile at the new shape, record the order in `m5_order.h` per card count.

### Gates (each ≤ 5 min)
1. **Builds:** `make` and `make tp4` both build; `make tp4 XCHECK=1` builds.
2. **TP2 unchanged:** the TP2 library's 07c bits check, short form (qa0 + boundary), bitwise.
3. **Memory:** the TP4 preflight per card (weights, cache, workspace), the maximum context at four
   cards with MTP off and on, and the per-GPU total under `QZ_VIRT=2` (two cards per MI50).
4. **TP4 = CPU:** with `QZ_TP=4 QZ_VIRT=2`, qa0 prompt + 8 greedy steps: logits bitwise equal to
   `cpu_tp4`; decode blocks = R1 at `QZ_NC=4` (`QZ_M5_MSCHK=1`).
5. **TP4 vs TP2:** qa0, qa1, code (32 steps), boundary: greedy IDs equal except where a near-tie
   breaks (report each divergence with its top-2 gap).
6. **XCHECK:** `build/tp4chk` on qa0: zero stores to a second peer within one step, zero
   overlapping copies to two peers.
7. **MTP at four cards:** qa0 with `QZ_M5_MTP=1`: same IDs as TP4 MTP off.

### Rules
The MI50s are free; leave them empty. Exchange rule, writes only, two hops. Local commits only,
no attribution lines, every test under 5 minutes (a virtual-card run is slow: cut the prompts
and step counts to fit).

### Report back (append below)
The split table with per-card shapes, the order entries added, the gates with timings, the
TP4-vs-TP2 divergences with gaps, the memory numbers, and what the four-GPU run must check later.

## Report

_(Codex appends here.)_
