# Mistral5 full profile after ISA round 8 (prefill + decode with MTP)

2026-12-21, `main` at `692c13f` (round 8 + shared top-k tie fix), TP2, both MI50s at **178 W**.
Prompts of 4,096 / 16,384 / 65,536 / 131,072 tokens from the docs corpus, then 192 decoded tokens,
greedy and sampled (temperature 1, top-k 64, top-p 0.95, seed 42). MTP depth 1. Same method as
`decode-profile-r7.md`: normal library for speed, the same under `rocprofv3 --kernel-trace`, and a
`-DQZ_M5_CYCLE_PROFILE` build with `QZ_M5_PROFILE_DETAIL=1` for the stages inside `m5_verify<2>`
(36–39 positions, rank 0). Round 8 moved stages between barriers (648 now, was 676), so the stage
labeller was rewritten from `cycle_grid::block`: MoE blocks run out proj + select + pack, routed
up, pack, routed down, then one merged exchange; latent_up rides the FFN HC read; the router hides in
GDP conv / MQA norm and latent_down in the GDP output norm / attention combine.

## Speed

| Context | Prefill | Greedy decode | Sampled decode | ms per round (greedy / sampled) |
|---:|---:|---:|---:|---:|
| 4,096 | 2,421 tok/s | 173.3 tok/s (1.68 tok/round) | 163.7 (1.61) | 9.72 / 9.86 |
| 16,384 | 2,363 | 187.0 (1.85) | 164.9 (1.64) | 9.87 / 9.95 |
| 65,536 | 2,272 | 162.0 (1.64) | 150.4 (1.54) | 10.13 / 10.21 |
| 131,072 | 2,145 | 155.1 (1.63) | 145.2 (1.54) | 10.49 / 10.58 |

Round 7 → round 8 at 16K: 11.58 → 9.87 ms per round. From 4K to 128K the round grows by only
0.8 ms (+8%); speed differences between lengths are mostly acceptance.

## Decode: kernels per round (rocprofv3, card 0)

| Kernel | 4K µs | 16K µs | 64K µs | 128K µs | Share (16K) |
|---|---:|---:|---:|---:|---:|
| `m5_verify<2>` | 8,725 | 8,820 | 9,091 | 9,428 | 88.9% |
| `m5_draft` | 867 | 865 | 873 | 903 | 8.7% |
| `m5_advance_nextn` (0.6–0.7 calls) | 61 | 69 | 55 | 55 | 0.7% |
| `m5_topk_rows` (sampled rounds) | 17 | 24 | 17 | 17 | 0.2% |
| copies | 8 | 8 | 8 | 8 | 0.1% |
| host gaps | 145 | 142 | 155 | 204 | 1.4% |
| **Round** | **9,824** | **9,927** | **10,200** | **10,615** | |

## Inside `m5_verify<2>` at 16K (648 barriers; 9.33 ms profiled vs 8.82 ms unprofiled)

| Stage | ms | Share | Count | µs each | GB/s |
|---|---:|---:|---:|---:|---:|
| GDP: 6 projections (q, k, v, α, β, gate) | 1.423 | 15.3% | 32 | 44.5 | 681 |
| MoE routed up (MXFP4) | 0.895 | 9.6% | 28 | 32.0 | 501 |
| MoE routed down (MXFP4) | 0.792 | 8.5% | 28 | 28.3 | 563 |
| barrier release (all 648) | 0.609 | 6.5% | 648 | 0.9 | — |
| head (norm + lm_head + argmax) | 0.580 | 6.2% | 3 | 193 | 740 |
| MoE: out proj + select + pack latent | 0.379 | 4.1% | 28 | 13.6 | 275 |
| shared expert up | 0.369 | 4.0% | 28 | 13.2 | 509 |
| exchange ffn | 0.364 | 3.9% | 32 | 11.4 | 19 |
| HC read attn (+ shortcut) | 0.348 | 3.7% | 40 | 8.7 | 27 |
| GDP: conv + SiLU + q/k norm (+ router) | 0.336 | 3.6% | 32 | 10.5 | 242 |
| exchange attn + routed | 0.335 | 3.6% | 28 | 12.0 | 20 |
| shared expert down | 0.328 | 3.5% | 28 | 11.7 | 573 |
| HC read ffn + latent_up | 0.322 | 3.5% | 28 | 11.5 | 123 |
| GDP: state update | 0.274 | 2.9% | 32 | 8.6 | 147 |
| MQA: index top-k select (13 barriers a layer) | 0.270 | 2.9% | 104 | 2.6 | — |
| MQA: attention (split-K flash) | 0.254 | 2.7% | 8 | 31.7 | 149 |
| MQA: k/q norm (+ router) | 0.196 | 2.1% | 8 | 24.5 | 131 |
| GDP: output norm + gate (+ latent_down) | 0.192 | 2.1% | 32 | 6.0 | 264 |
| MQA: qkv + index_k projection | 0.162 | 1.7% | 8 | 20.3 | 436 |
| dense FFN down / up (4 blocks) | 0.247 | 2.6% | 8 | 30.9 | 650 |
| attn out proj (non-MoE blocks) | 0.117 | 1.3% | 12 | 9.8 | 260 |
| MQA: index scores | 0.106 | 1.1% | 8 | 13.2 | 163 |
| exchange attn (non-MoE blocks) | 0.093 | 1.0% | 12 | 7.7 | 29 |
| MoE pack up | 0.084 | 0.9% | 28 | 3.0 | — |
| MQA: attention combine (+ latent_down) | 0.081 | 0.9% | 8 | 10.1 | 304 |
| MQA: KV store + index_q / proj | 0.069 | 0.7% | 8 | 8.6 | 195 |
| pack shared / pack dense / HC read ffn / embed | 0.105 | 1.1% | — | — | — |

Grouped: weight streaming (GDP projections, MoE up/down, shared, dense, head, MQA projection) is
≈ 5.0 ms (54%), mostly at 500–740 GB/s; the two exchanges per block are 0.79 ms (8.5%); barrier
release 0.61 ms (6.5%); HC reads 0.67 ms (7%).

**What grows with context** (4K → 128K, per verify): MQA index scores 0.05 → 0.55 ms and index
top-k select 0.27 → 0.36 ms. Everything else is flat: attention itself stays at 0.25 ms because
it reads 2,048 selected keys. The DSA indexer is the only context-dependent cost left in decode.

**Draft** (`m5_draft`, 0.86–0.90 ms): about two thirds is its head, which reads the whole
428 MB lm_head on each card (0.56 ms in the round 8 report, floor 0.497 ms). The detailed draft
timer added too much overhead in this run to quote its stages.

## Prefill: kernels (rocprofv3, card 0, the greedy prompt)

At 131,072 tokens the prompt takes 63.0 s (2,080 tok/s under the tracer), and kernels are busy
95.9% of it. At 16K the shares are the same within a few points except attention.

| Group | 128K s | Share | 16K share | Largest kernels (128K s) |
|---|---:|---:|---:|---|
| Dense GEMMs (`m5_gemm_128x64*`) | 20.26 | 32.2% | 36.6% | `_multi<4>` 9.20 (the GDP six projections), `<4,false,true>` 4.42, `<4,false,false>` 3.79, `<4,true,true>` 2.85 |
| MoE | 16.47 | 26.1% | 29.8% | `moe_mmq_128<false,64>` 4.03, `<true,64>` 3.27, `router_gemm` 1.76, `moe_mmq_16x64<true>` 1.38, `moe_mmq_128<true,32>` 1.16, `moe_mmq_16x128_up` 1.09 |
| MQA / DSA | 11.04 | 17.5% | 10.8% | `dsa_attn_sparse` 5.04, `dsa_index_fast` 4.35, `dsa_select_wide` 1.46 |
| GDP recurrence | 5.25 | 8.3% | 9.6% | `gdp_scan` 2.70, `gdp_prepare` 1.62, `gdp_conv` 0.80 |
| **NextN prompt seed** | **4.00** | **6.4%** | 7.3% | `ref_decode_q8` 3.76 (256 calls, 14.7 ms each) |
| Other | 3.42 | 5.4% | 6.1% | `finish_sum_3072` 2.31, `layer_norm_pack_q8` 0.36, `pack_q8_vec4` 0.56 |

Prefill speed falls from 2,421 tok/s at 4K to 2,145 at 128K, all in the DSA indexer and sparse
attention (17.5% of the 128K prompt vs 10.8% at 16K).

## Where the next time is

1. **NextN prompt seeding, 6–7% of every prefill.** `seed_nextn` (`m5_nextn.h`) projects eh, k,
   v and index_k for every prompt row with `ref_decode_q8`, the scalar decode oracle: one
   workgroup per output row and token, so the weights are read once per token. A batched kernel
   that keeps each output's exact decode-order dot product (the same lanes, the same tree) but
   reuses each weight tile across many rows would give the same bits and remove almost all of it.
   Expected: prefill +6–7% at every length.
2. **Verify weight streams, 54% of decode.** The GDP six projections (1.42 ms at 681 GB/s) and
   the routed MoE up/down (1.69 ms at 500–560 GB/s) are the largest single items. The routed
   experts are the furthest below the ~740 GB/s the head reaches.
3. **Exchanges + barrier release, 15% of decode.** 1.40 ms a round goes to the 60 P2P exchanges
   and 648 barrier releases. Fewer barriers (round 8 removed 28) is still the cheapest lever.
4. **DSA indexer at long context.** In decode: index scores 0.55 ms + top-k select 0.36 ms
   at 128K. In prefill: `dsa_index_fast` + `dsa_select_wide` 5.8 s of the 128K prompt.
5. **Draft head.** 0.56 ms of 0.87 ms is the full-vocabulary head read on each card; only a
   smaller draft vocabulary or a shared head pass would cut it.

Raw data: scratchpad `prof8r/` (run.log, traces, `an2.py` decode kernels, `an4.py` verify
stages, `anc.py` prefill groups).
