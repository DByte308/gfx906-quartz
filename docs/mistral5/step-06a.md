# Step 06a: workspace reuse and honest preflight

Phase C, stage 6. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 6. Depends on step 05c.

## Brief

### Goal
Get back the VRAM that the workspaces hold and make the preflight count exactly what will be
allocated, MTP included. Target: **≥ 640K positions with MTP off** (lab 622,592; we are at
627,200) and **≥ 536,576 with MTP on** (lab; our estimate is 487,879). Speed and bits unchanged.

### Where we are (step 05c, per card at 65,536 positions)
Workspace 1,091.5 MB, of which:
- `chunk-activations` 818 MB, sized for a 2,048-row chunk;
- the four GDP workspaces 188 MB (`gdp-input` 70, `gdp-wy` 110, `gdp-tail` 7.6, snapshot);
- `dsa-score-tile` 16.8 MB, `gemm-q8` 14.2 MB, `exchange` 50 MB.
Prefill and decode never run at the same time, and within a prefill layer the GDP, MQA, MoE and
dense stages run one after another.

### Work
1. **One shared workspace arena per card,** as the lab did (`mxfp4-mi50`, P0 memory notes) and as
   qwen4 does for serial stages. Measure the live set of each prefill stage and of decode. Lay
   the workspaces out so that buffers never alive at the same time share bytes. The ledger
   keeps one role per logical buffer and also reports the arena's size and its peak live set.
   No buffer may be read after another stage reuses its bytes: list each alias and the stage
   boundary that makes it safe.
2. **Size by the work:** buffers that scale with chunk rows follow the configured chunk limit;
   check whether a smaller default chunk costs prefill speed (measure 2,048 vs 1,024 on one
   2,048-token prompt). Report, don't change the default unless speed is unchanged.
3. **Preflight with MTP:** count the ninth cache layer and the MTP weights and workspaces when
   `QZ_M5_MTP=1` (the 05c report found the ninth layer missing). Allocate MTP's cache only when
   MTP is loaded.
4. **A default context** when `--max-ctx` is not given (the 04a note): the lab recommends
   499,712 with MTP on. Propose a default in the report; the maintainer decides.
5. **The last slot:** at the maximum accepted context, write and read the final position's K,
   V and index key, and run one decode step that reads it. The lab has a historical last-slot
   discrepancy (`mxfp4-mi50/results/nemo/model/p0/README.md`): check we don't inherit it.

### Gates (each ≤ 5 min; one process where possible)
1. **Bits unchanged:** the 05c checks 1 and 2 (qa0, boundary, three chunk limits) bitwise equal
   to before.
2. **Speed unchanged:** cold prefill at 2,048 / 4,096 and short-code decode within 1% of 04f
   and 05b.
3. **Capacity:** the preflight's maximum with MTP off and on, then create at that maximum and
   check free VRAM matches the preflight's estimate within 64 MiB per card. Both cards equal.
4. **Last slot** as above, MTP off.

### Out of scope
The page pool, prefix cache and sequence store (06b). MTP's forward (stage 7). Precision changes
(a Q8_0 cache stays a stage-10 option).

### Rules
GPU sharing: check both MI50s are idle first (`rocm-smi --showuse --showpids`); Antigravity may
run single-card benchmarks. Wait, never kill. Leave the cards empty. Exchange rule, writes only.
Local commits only, no attribution lines, every test under 5 minutes.

### Report back (append below)
The arena layout with each alias and its safety boundary, the memory table before/after,
both maximum contexts, the chunk-size measurement, the default-context proposal, the last-slot
result and the gate timings.

## Report

_(Codex appends here.)_
