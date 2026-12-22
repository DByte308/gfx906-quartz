# Decode profile after ISA round 16

2026-12-22, `main` at `18df645`, TP2, both MI50s at **110 W**, MTP depth 1. Same method as `profile-r8.md`:
normal library for speed, the same under `rocprofv3 --kernel-trace`, and a `-DQZ_M5_CYCLE_PROFILE` build
with `QZ_M5_PROFILE_DETAIL=1` for the stages (39 positions at 16,384, 34 at 100,000, rank 0).

| Context | Greedy tok/s | Sampled tok/s | ms per round (greedy / sampled) |
|---:|---:|---:|---:|
| 16,384 | 171.9 | 158.4 | 10.54 / 10.64 |
| 100,000 | 145.7 | 151.8 | 11.16 / 11.29 |

One run each. The tok/s differences between lengths are partly acceptance.

Kernels per round at 16K: `m5_verify<2>` 9.57 ms (89.7%), `m5_draft` 0.86 (8.0%), `m5_advance_nextn` 0.07,
top-k and copies 0.03, host gaps 0.15.

## Inside `m5_verify<2>`

The stages add up to 8.89 ms at 16K, 7% less than the traced kernel. The profiling build idles between
rounds, so the cards probably run at higher clocks. Use the table for shares, not for absolute time.

| Stage | ms at 16K | ms at 100K | Count | GB/s at 16K |
|---|---:|---:|---:|---:|
| GDP: 6 projections | 1.286 | 1.297 | 32 | 754 |
| MoE up (MXFP4) | 0.686 | 0.691 | 28 | 623 |
| MoE down (MXFP4) | 0.676 | 0.683 | 28 | 628 |
| head (norm + lm_head + argmax) | 0.559 | 0.578 | 3 | 768 |
| exchange attn+routed | 0.387 | 0.444 | 28 | 17 |
| HC read attn (+shortcut) | 0.363 | 0.368 | 40 | 26 |
| MoE: out proj + select + pack latent | 0.357 | 0.364 | 28 | 293 |
| GDP: conv+SiLU+q/k norm (+router) | 0.340 | 0.346 | 32 | 239 |
| HC read ffn + latent_up | 0.337 | 0.343 | 28 | 117 |
| exchange ffn | 0.334 | 0.326 | 32 | 21 |
| shared up | 0.331 | 0.336 | 28 | 566 |
| shared down | 0.307 | 0.310 | 28 | 612 |
| MQA: attention (split-K flash) | 0.305 | 0.312 | 8 | 70 |
| MQA: index top-k select | 0.293 | 0.362 | 104 | — |
| MQA: qkv+index_k proj | 0.200 | 0.202 | 8 | 622 |
| MQA: k/q norm (+router) | 0.195 | 0.196 | 8 | 131 |
| GDP: state update | 0.192 | 0.193 | 32 | 210 |
| GDP: output norm+gate (+latent_down) | 0.172 | 0.173 | 32 | 295 |
| dense FFN down | 0.118 | 0.120 | 4 | 680 |
| dense FFN up | 0.112 | 0.113 | 4 | 716 |
| exchange attn | 0.111 | 0.115 | 12 | 24 |
| MQA: index scores | 0.110 | 0.441 | 8 | 157 |
| attn out proj | 0.110 | 0.112 | 12 | 277 |
| MQA: attention combine (+latent_down) | 0.097 | 0.109 | 8 | 254 |
| MoE pack up | 0.089 | 0.090 | 28 | 64 |
| pack shared | 0.076 | 0.076 | 28 | 8 |
| MQA: KV store + index_q/proj | 0.066 | 0.067 | 8 | 204 |
| HC read ffn | 0.028 | 0.029 | 4 | 18 |
| pack dense | 0.009 | 0.009 | 4 | 27 |
| embed | 0.006 | 0.006 | 1 | 13 |
| barrier release (all 648) | 0.637 | 0.645 | 648 | — |

- Weight streams take about half of the kernel. The largest run at 680 to 770 GB/s, near the most the head
  has reached (845). The MoE experts (625) are bound by instructions and were reworked in round 10.
- The 8 attention layers take 1.27 ms at 16K and 1.69 at 100K, without their exchanges and barriers.
  They hold most of what is still slow for a reason other than bandwidth.

## Openings, with estimated savings per round

| | Target | 16K | 100K | Evidence |
|---|---|---:|---:|---|
| 1 | Index scan | 0.05 | 0.2 | 194 instructions per key for 32 `v_dot2`, with 32 `ds_bpermute` and 37 waits. Eight sums can share registers and DPP |
| 2 | Attention norm of 3,072 values | 0.1 | 0.1 | One workgroup per row; the stage takes 25 us against 11 for the GDP stage with the same router |
| 3 | Merge of both cards' top-k | 0.1 | 0.1 | 4,096 candidates go through six grid barriers, 20 us per layer. One workgroup per row can do it with local barriers |
| 4 | MoE up + pack | 0.1 | 0.1 | A tile already writes the 32 consecutive values of one Q8 block, then a barrier and a second stage pack them |
| 5 | Exchange with routed experts | 0.05-0.1 | 0.05-0.1 | 4.5 us longer than the plain exchange; the expert sum runs before the send and again in the receiver |

Together 0.4 to 0.6 ms, 4 to 5% of a round. These are estimates from the profile, nothing was built yet.
All five can keep the arithmetic and its order. The scan grows with context (0.11 ms at 16K, 0.44 at 100K).

Not worth another round now: GDP projections, dense, shared experts and the head (bandwidth), GDP state update
(round 11). The draft kernel is about 60% head, also bandwidth.
