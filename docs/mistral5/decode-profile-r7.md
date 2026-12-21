# Mistral5 decode profile with MTP after ISA round 7

2026-12-21, `main` at `0180c2d` (round 7 merged), TP2, both MI50s at **178 W**. Prompts of
4,096 / 16,384 / 54,000 tokens from the docs corpus, then 192 decoded tokens, greedy and sampled
(temperature 1, top-k 64, top-p 0.95, seed 42). MTP depth 1 (the default).

Method, one process per run:
1. The normal library, for speed.
2. The normal library under `rocprofv3 --kernel-trace`: kernel time per round, host gaps.
3. A scratch build with `-DQZ_M5_CYCLE_PROFILE`, `QZ_M5_PROFILE_DETAIL=1`: every grid barrier of
   the verify kernel, averaged over 36–40 positions (rank 0). The timer adds about 6% (verify
   11.12 ms with it, 10.45 ms without), so treat the shares, not the absolute µs, as exact.
   Stages are labelled from the barrier sequence in `cycle_grid::block`.

## Speed

| Context | Greedy | Sampled | ms per round (greedy / sampled) |
|---:|---:|---:|---:|
| 4,096 | 147.4 tok/s (1.68 tok/round) | 137.0 (1.61) | 11.43 / 11.78 |
| 16,384 | 159.4 (1.85) | 137.8 (1.64) | 11.58 / 11.91 |
| 54,000 | 139.2 (1.64) | 136.4 (1.66) | 11.79 / 12.13 |

Round time is almost independent of context now: 11.6 → 11.8 → 12.0 ms. Speed differences
between lengths are acceptance, not kernels. Before rounds 6 and 7 the 16K round was 17.4 ms.

## Kernels per round (rocprofv3, card 0, 16K, greedy + sampled, 219 rounds)

| Kernel | µs per round | Share of round | Calls per round |
|---|---:|---:|---:|
| `m5_verify<2>` | 10,455 | 88.7% | 1 |
| `m5_draft` | 920 | 7.8% | 1 |
| `qz_topk_rows` (sampled rounds only) | 143 | 1.2% | 1.39 |
| `m5_advance_nextn` | 94 | 0.8% | 0.73 |
| copies | 8 | 0.1% | 2.4 |
| host gaps | 168 | 1.4% | — |
| **Round** | **11,788** | | |

4K and 54K: same list, verify 10.34 / 10.64 ms, draft 0.91 / 0.96 ms.

## Inside `m5_verify<2>` at 16K (676 barriers, 11.12 ms profiled)

| Stage | ms | Share | Count | µs each | GB/s |
|---|---:|---:|---:|---:|---:|
| GDP: 6 projections (q, k, v, α, β, gate) | 1.425 | 12.8% | 32 | 44.5 | 681 |
| attn out proj + router (BF16) + latent_down | 1.200 | 10.8% | 28 | 42.9 | 219 |
| MoE up (MXFP4) | 0.877 | 7.9% | 28 | 31.3 | 511 |
| MoE down (MXFP4) | 0.772 | 6.9% | 28 | 27.6 | 577 |
| HC read ffn + latent_up | 0.751 | 6.8% | 28 | 26.8 | 53 |
| barrier release (all 676) | 0.605 | 5.4% | 676 | 0.9 | — |
| head (lm_head + argmax) | 0.595 | 5.4% | 1 | 595 | 721 |
| HC read attn (+ shortcut read) | 0.555 | 5.0% | 40 | 13.9 | 17 |
| route select + pack latent | 0.525 | 4.7% | 28 | 18.8 | — |
| shared expert up | 0.341 | 3.1% | 28 | 12.2 | 551 |
| exchange attn (+ routed) | 0.329 | 3.0% | 28 | 11.8 | 20 |
| shared expert down | 0.316 | 2.8% | 28 | 11.3 | 594 |
| exchange ffn | 0.287 | 2.6% | 32 | 9.0 | 25 |
| GDP: state update | 0.262 | 2.4% | 32 | 8.2 | 154 |
| MQA: attention (split-K flash) | 0.259 | 2.3% | 8 | 32.4 | 146 |
| MQA: index top-k select (13 barriers per layer) | 0.249 | 2.2% | 104 | 2.4 | — |
| GDP: conv + SiLU + q/k norm | 0.230 | 2.1% | 32 | 7.2 | 80 |
| MQA: KV store + index_q + index_proj | 0.164 | 1.5% | 8 | 20.4 | 85 |
| GDP: output norm + gate | 0.154 | 1.4% | 32 | 4.8 | — |
| MQA: qkv + index_k projections | 0.149 | 1.3% | 8 | 18.7 | 471 |
| exchange attn (non-MoE blocks) | 0.131 | 1.2% | 12 | 10.9 | 20 |
| MQA: k/q layer norm | 0.126 | 1.1% | 8 | 15.7 | — |
| dense FFN down / up (the 4 non-MoE blocks with an FFN) | 0.250 | 2.2% | 4 + 4 | 31 | 640 |
| attn out proj (non-MoE blocks) | 0.118 | 1.1% | 12 | 9.8 | 258 |
| MQA: attention combine | 0.113 | 1.0% | 8 | 14.2 | — |
| MQA: index scores | 0.110 | 1.0% | 8 | 13.8 | 157 |
| packs, embed, remaining | 0.23 | 2.1% | | | |

All MQA stages together: 1.17 ms (10.5%) at 16K. At 54K the index select grows from 0.25 to
0.34 ms and verify from 11.12 to 11.28 ms, so long context is no longer a problem.

## Inside `m5_draft` at 16K (1.24 ms profiled)

| Phase | ms |
|---|---:|
| head (full lm_head + argmax) | 0.633 |
| MQA (NextN layer) | 0.261 |
| eh projection | 0.091 |
| route, norm, exchange, dense, up, down, embed | 0.31 |

Half of the draft is reading the whole output head for a token that only decides acceptance.

## Where the time is

1. **Bandwidth-bound and already near peak (≈ 860 GB/s measured):** GDP projections, head, shared
   and dense FFN, MoE up/down. Together about 5.3 ms. Only fewer bytes helps here.
2. **Badly under bandwidth:** `attn out proj + router + latent_down` moves 12.4 MB in 43 µs
   (219 GB/s); at 650 GB/s it would take 19 µs, saving about 0.67 ms per round.
3. **Latency-bound, one or a few blocks working:** HC reads (attn 13.9 µs, ffn + latent_up
   26.8 µs), route select 18.8 µs, exchanges 9–12 µs, GDP output norm, MQA norms and the index
   select. Together about 3.0 ms per round.
4. **Draft head:** 0.63 ms per round for a full-vocabulary argmax.
