# Recurrent ISA techniques in Quartz

This is a snippet notebook for the **NemoChonk GDP recurrent path** in
quartz's gfx906 backend. The main sources are:

- quartz/arch/mistral5/m5_gdp.h — prefill convolution, WY preparation and scan
- quartz/arch/mistral5/m5_cycle.h — decode GDP projections and state updates
- docs/mistral5/isa-round15.md — the register/DPP scan redesign
- tests/mistral5/spill_check.py — register and spill regression gate

It is the worked example for the general [MI50 kernel guide](../mi50-isa-guide.md),
which has the rules, limits and measurements that apply to any kernel.

The snippets below are shortened excerpts, not standalone programs. The source
files are the authority; inline assembly in particular depends on its full
register constraints and surrounding loop structure.

## 1. Keep recurrent state in VGPRs; share it with DPP and swizzles

gdp_scan keeps each wave's value columns and innovations in registers. Lanes
share those values with hardware lane-permutation instructions instead of
round-tripping them through LDS.

~~~cpp
// Within 32 lanes: lane i receives lane (i & And) | Or.
template<int And, int Or>
__device__ __forceinline__ float gdp_cast(float x) {
    return __uint_as_float(
        __builtin_amdgcn_ds_swizzle(__float_as_uint(x), Or << 5 | And));
}
~~~

The scan also uses an XOR-32 exchange for the two halves of a dot:

~~~cpp
dot[c] += __uint_as_float(
    __builtin_amdgcn_ds_bpermute((lane ^ 32) * 4,
                                 __float_as_uint(dot[c])));
~~~

Why this matters: the state went through LDS for every block of 8 tokens, with
four barriers. In registers it needs two, and the kernel alone went from 1,550
to 1,243 us (round 15).

Only DPP stays entirely in the VALU. ds_swizzle and ds_bpermute store nothing,
but they still use the LDS queue and lgkmcnt, so they need a wait and compete
with LDS reads. Use DPP within 16 lanes and the other two only beyond that.

Source: m5_gdp.h, gdp_cast and gdp_scan.

## 2. Software-pipeline LDS loads into DPP FMAs

gdp_scan issues the next LDS reads before consuming the current ones. The
full implementation uses GDP_RD_WQ, GDP_KTA, GDP_KTB, GDP_FMA2 and GDP_FMA_X
macros to keep the instruction schedule explicit.

~~~cpp
// Shortened schedule from gdp_dot_pipe2 / gdp_upd_pipe2:
"ds_read2st64_b32 v[w0:w1], ...\n\t"
"ds_swizzle_b32 ...\n\t"
"s_waitcnt lgkmcnt(4)\n\t"
"v_fmac_f32_dpp ... quad_perm:[0,0,0,0] "
"row_mask:0xf bank_mask:0xf\n\t"
// Issue the next pair while the current DPP FMAs execute.
~~~

The important ideas are:

- use ds_read2st64/ds_read_b128 for wider LDS transactions;
- overlap the next load with the current dot/update chain;
- wait only for the required lgkmcnt, rather than serializing every load.
  lgkmcnt(4) means "at most 4 still outstanding", here the next group's two
  reads and two swizzles;
- issue no scalar or flat load after those reads. They share the counter and
  can finish out of order;
- keep the DPP quad permutation and bank masks explicit.

Pipelining these three helpers and transposing qk took the kernel from 2,122 to
1,789 us on 4,096 rows (083f149). Reading further ahead did not help (round 15).

Source: m5_gdp.h, gdp_dot_pipe2, gdp_upd_pipe2 and gdp_out_pipe1.

## 3. Use inline assembly for DPP-FMA scheduling

LLVM folds a DPP move into v_add_f32 but not into v_fmac_f32, which doubles the
vector instructions. Inline assembly avoids the extra move.

A DPP instruction needs two wait states after a VALU instruction writes its
permuted input. The compiler adds none inside the block or in front of it:

~~~cpp
// s0 may come from a VALU instruction, so the block starts with the wait.
asm("s_nop 1\n\t"
    "v_fmac_f32_dpp %[d0], %[s0], %[w0] "
    "quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf"
    : [d0] "+v"(d[0])
    : [s0] "v"(s[0]), [w0] "v"(w[0]));
~~~

The current scan helpers have no s_nop because their permuted input always
comes from ds_swizzle, where the s_waitcnt is enough. Keep that in mind when
reusing them with a computed value. They also clobber a fixed scratch window
(v59..v70), which sets the kernel's register count to 71.

A related trick in gdp_out_pipe1 is to mask off inactive quarters and use
direct DPP reads when all four lanes are active, avoiding a separate
v_mov_b32_dpp in those cases.

Source: m5_gdp.h; docs/mistral5/isa-round15.md.

## 4. Pad and transpose LDS tiles for vector loads

The scan stores matrices in a layout chosen for the instruction stream, not
for the mathematical array's natural shape.

~~~cpp
__shared__ alignas(16) float wq[STATE][T];
__shared__ alignas(16) float kt[L][2][2][32];
__shared__ alignas(16) float qk[B][L + 4]; // transposed and padded
~~~

The rows are 16-byte aligned with or without the extra four elements in qk. The
padding spreads the banks: eight lanes read eight rows at the same column, and
with 24 floats per row pairs of them hit the same banks. With 28 none do.

The kt layout separates step, dimension half and parity so the update can
consume the values in the required order.

The convolution path uses the same idea with a STATE + 4 padded stride and a
union for the input and square tiles.

Source: m5_gdp.h, gdp_scan and gdp_conv.

## 5. Share one loaded operand across two ordered dots

gdp_prepare pairs independent dots without swapping FMA operands. One LDS
vector can therefore feed two accumulators while the original summation order
stays unchanged.

~~~cpp
const float4 v0 = *(const float4 *)&sm.xk[r0][d];
const float4 v1 = Col ? *(const float4 *)&sm.xk[r1][d] : v0;
const float4 x0 = *(const float4 *)&sm.xk[j0][d];
const float4 x1 = Col ? x0 : *(const float4 *)&sm.xk[j1][d];
// a0/a1 and b0/b1 continue in the original FMA order.
~~~

GDP_PAIR_TABLE chooses the pairs, including the odd-row cases. This reduces
LDS traffic without changing the arithmetic policy.

Source: m5_gdp.h, GDP_PAIR_TABLE and gdp_prepare<8>.

## 6. Decode GDP: preload first, then use a fixed DPP reduction tree

The decode state update in m5_cycle.h issues all state and projection loads
before starting the dependent update chain. Its dot reduction uses a swizzle
plus DPP operations in the same order as the reference path.

~~~cpp
// Issue every load first. The updates form one dependent chain.
#pragma unroll
for (int j = 0; j < 4; ++j)
    z[j] = qz_gp(col)[lane + 32*j];     // qz_gp: global loads, not flat
// ... the loads for every row and projection ...
asm volatile("" ::: "memory");          // keeps them ahead of the stores

// After the stride-32 FMA chain:
dot += __uint_as_float(
    __builtin_amdgcn_ds_swizzle(__float_as_uint(dot), 0x401F));
dot += qz_dpp<0x128>(dot);
dot += qz_dpp<0x124>(dot);              // row_ror:4, equals XOR 4 only after XOR 8
dot += qz_dpp<0xB1>(dot);
dot += qz_dpp<0x4E>(dot);
~~~

Without the memory barrier the compiler leaves loads between the stores and the
chain waits for each one. Fixing that took the stage from 0.283 to 0.197 ms per
round (round 11). The swizzle and DPP tree then saved another 201 to 163 us
(9c93a14). The order here is 16, 8, 4, 1, 2. qz_wsum_dpp ends in 2, 1, so it is
not a bit-exact replacement.

The largest gain came from the layout: contiguous 128-float columns instead of a
64-float stride made this stage 2.6 times faster (round 7).

The decode path also unifies the six GDP projections so waves do not idle on
individual matrix tails, and fuses convolution/SiLU with Q/K normalization
where that schedule is beneficial.

Source: m5_cycle.h, cycle_grid::gdp.

## 7. Treat register pressure as part of the kernel design

The scan fixes the group size and a minimum of two waves per SIMD:

~~~cpp
__global__ void __launch_bounds__(512, 2)
gdp_scan(const wy_tile<B> (*tiles)[HEADS], ...);
~~~

The second argument is waves per SIMD (amdgpu_waves_per_eu in the HIP header),
not groups per CU. Two waves cap the kernel at 128 VGPRs. The scan uses 71, so a
SIMD could hold three waves, but a group has eight and only one fits on a CU.
Another group per CU would need 64 VGPRs or fewer.

The scan has no spills. m5_verify<2> is at the 128 limit and has 1 store and 1
reload in the current baseline. After changing an ISA schedule, run:

~~~sh
python3 tests/mistral5/spill_check.py
~~~

Do not assume that a mathematically equivalent rewrite is free: extra live
values can become scratch stores and reloads inside the persistent decode
kernel.

## 8. Bit-exact special-function shortcuts

gdp_silu has a fast reciprocal/FMA path for its normal range and a fallback
for the tail. The source comment says the fast path was verified with zero
difference over all 2^32 floats.

~~~cpp
const float i = __builtin_amdgcn_rcpf(d);
const float q = v * i;
return fmaf(fmaf(-d, q, v), i, q);
~~~

This is a specialized numerical kernel, not a general recommendation to
replace division or exp with approximations.

Source: m5_gdp.h, gdp_silu.

## Validation rules for new snippets

- Preserve the order recorded in m5_order.h unless an arithmetic change is
  intentional and the reference/oracles are updated with it.
- Check both prefill and decode paths; they use different schedules.
- Run tests/mistral5/gdp_scan.cpp after a scan change. It compares eight cases
  with R1 bit for bit and needs one card and no model.
- Run tests/mistral5/spill_check.py after ISA or register-allocation changes.
- Use the R1/CPU checks and the relevant QZ_M5_* checks before claiming an
  optimization is correct.
- Record whether a technique is bit-exact, order-only, or a precision change.

## Useful history

- 083f149 — pipeline gdp_scan<8> dot/out/update and transpose qk
- b8eccbe — 192-thread register-solve gdp_prepare<8>
- c02bc8f — fast bit-exact gdp_silu and bank-conflict-free LDS in gdp_conv
- 588f713 — share a dot operand across GDP preparation waves
- 9c93a14 — swizzle and DPP for decode GDP state dots
