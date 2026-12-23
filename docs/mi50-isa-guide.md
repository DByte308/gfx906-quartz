# MI50 (gfx906) kernel guide

How to make a kernel fast on this card, for any workload. The evidence comes from quartz's Qwen, Inkling
and NemoChonk kernels, and each rule names the measurement or source behind it.

Tags:

- **[M]** measured in this repo or in the `mxfp4-mi50` lab, source linked
- **[C]** checked in the compiler's output (ROCm 7.14, clang 23, `-O2`). Recheck after a ROCm update.
- **[A]** arithmetic from the hardware's structure, not a timing
- **[S]** AMD specification or ISA rule, not tested here

Timings were taken at different power caps (110 W and 178 W), so compare ratios, not absolute numbers.

## 1. The machine

| | Value | |
|---|---|---|
| Compute | 60 CUs, 4 SIMDs each, 64-lane waves, up to 10 waves per SIMD | [S] |
| VALU issue | one wave instruction per SIMD every 4 cycles: 3,840 lane instructions per clock | [S] |
| Registers | 256 VGPRs per lane slot, shared by the waves on a SIMD | [S] |
| LDS | 64 KB per CU, 32 banks of 4 bytes, 128 bytes per clock | [S] |
| Vector L1 / L2 | 16 KB per CU / 4 MB, 64-byte lines | [S] |
| HBM read, 178 W | 860 GB/s (copy 754) | [M] [`hbm_peak.cpp`](../tests/mistral5/hbm_peak.cpp), [round 7](mistral5/isa-round7.md) |
| Clock under load, 110 W | 1,090 to 1,170 MHz | [M] lab `SYNC.md` |
| Raw DOT4, 110 W sustained | 36.4 TOPS | [M] lab `SYNC.md` |
| Grid barrier | about 0.9 us | [M] [round 8](mistral5/isa-round8.md) |

Present: `v_dot4_i32_i8`, `v_dot8_i32_i4`, `v_dot2_f32_f16`, `v_dot2_i32_i16`, `v_fma_mix_f32`, `v_fmac_f32`,
`v_perm_b32`, `v_lshl_add_u32`, `v_madak_f32`, `v_fma_f64`, SDWA and DPP. **[C]**

Absent, although nearby chips have them: `v_dot4c_i32_i8`, `v_fmac_f64`, `v_pk_fma_f32`, `v_fmaak_f32`,
`v_mov_b64` and the accumulation (MFMA) registers. Code copied from MI100 or MI200 kernels often needs these. **[C]**

## 2. Find the limit before touching the ISA

A kernel is limited by HBM, by instructions, or by waiting. The remedies are different and sometimes opposite.

**Instruction budget.** At 860 GB/s and 1,162 MHz the card can execute 83 VALU instructions per lane for every
16-byte load, and 121 at 1,700 MHz. **[A]** Count the VALU instructions in the inner loop:

- below the budget, it should reach HBM speed. If it does not, it is waiting (sections 4 and 7)
- above the budget, prefetching cannot help. Remove instructions or reuse each load for more rows

The routed-expert GEMV was over budget at 110 W. A second prefetch bank made one direction 76% slower.
Fewer instructions made both faster, by 23% and 18%. **[M]** [round 10](mistral5/isa-round10.md)

**Waiting** looks like low GB/s and low VALU use. Usual causes, in the order worth checking:

1. Only a few workgroups have work while the grid waits for them
2. Chains of loads where each address comes from the previous load
3. A wait after every load, because the compiler sank the loads (section 4)
4. LDS bank conflicts (section 5)
5. Too many barriers (section 11)

The first cause was a large one in decode: a row read on one block took 16 to 21 us at 7 to 19 GB/s. **[M]** [round 7](mistral5/isa-round7.md)

## 3. Registers decide occupancy

Waves per SIMD at each VGPR count, from `llc`: **[C]**

| VGPRs up to | 24 | 28 | 32 | 36 | 40 | 48 | 64 | 84 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Waves per SIMD | 10 | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 |

Only these edges matter. Going from 120 to 90 registers gains nothing, and going from 85 to 84 gains a wave.
Sparse attention took 3.6 us per row at 85 VGPRs and 3.3 at 84. **[M]** [round 14](mistral5/isa-round14.md)

Workgroups per CU is the smaller of these two:

- `floor(4 * waves_per_SIMD / waves_per_group)`
- `floor(64 KB / LDS per group)`

**The second argument of `__launch_bounds__` is waves per SIMD.** HIP documents it as blocks per CU, but the
header maps it to `amdgpu_waves_per_eu`. **[C]** So `(512, 2)` caps the kernel at 128 VGPRs, `(192, 3)` at 84 and
`(256, 4)` at 64. The compiler spills to stay under the cap, so check for spills after setting it.

More waves is not always better. Two waves with a large register tile win when the tile cuts LDS reads.
The fastest MMQ kernels here use 123 to 127 VGPRs. **[M]** lab `SYNC.md`

**Stop hoisting from spilling.** In a long kernel with a layer loop, LLVM moves per-thread offsets out of the loop
and keeps them all live. Making the thread index opaque at the top of the loop body prevents it:

```cpp
__device__ __forceinline__ void mi50_opaque(int & tx, int & bx) {
    asm volatile("" : "+v"(tx), "+s"(bx));   // bx must be the same in all lanes
}
```

This took the NemoChonk cycle kernel from 92 spills and 127 reloads to zero. **[M]** `a4921b0`

Also avoid indexing a register array with a runtime value, which can force it into scratch. Select between values instead.

## 4. Global memory

**Load 16 bytes per lane, contiguous across the wave.** One `dwordx4` then covers 1,024 bytes, 16 whole cache lines.
Changing a recurrent state from a 64-float stride to contiguous columns made its update 2.6 times faster with
the same arithmetic. **[M]** [round 7](mistral5/isa-round7.md) Stores matter too: in the index scan, one 4-byte store per key
became the limit once the reads were fixed. **[M]** [round 17](mistral5/isa-round17.md)

**Avoid `flat_*`.** A pointer read from a table or struct has no known address space, so the compiler emits flat
loads. They count in both `vmcnt` and `lgkmcnt`, so LDS waits also wait for HBM. Mark the pointer with `qz_gp` (`dev.h`): **[C]**

```cpp
template<class T> __device__ __forceinline__ T * mi50_global(T * p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (T *)(__attribute__((address_space(1))) T *)(unsigned long long)p;   // never an LDS or stack pointer
#else
    return p;
#endif
}
```

- The round trip through an integer is needed. LLVM folds a plain cast to address space 1 and back, and it ignores
  `__builtin_assume(!is_shared && !is_private)`, which `qz_gp` used before.
- The result is a normal `T *`, so it can be stored in a struct or passed to an inlined function.
- Pointers passed directly as kernel arguments, or inside a struct passed by value, are already known to be global.
- A global address can be hoisted out of a layer loop where the flat one was not. In a kernel at its register limit this
  spills: one store raised `m5_verify<2>` from 5 to 25 reloads. Making its index opaque (section 3) left 1.

The change removed 307 of the 1,283 flat operations in the NemoChonk module. The rest go through pointers that are not marked. **[C]**
Decode speed stayed within 1% on NemoChonk and Qwen4, one run per build. **[M]**

**Use a buffer descriptor for weight streams.** The base sits in SGPRs, the lane offset is 32-bit and the row offset is
a scalar, so no 64-bit vector additions are needed. Three details:

- The base must be uniform, so pass it through `readfirstlane`. A descriptor built just before its load costs
  a `s_nop 3`. **[C]** Build it outside the loop.
- Loads beyond `num_records` return zero. Idle lanes can use an out-of-range offset instead of a branch, as `cycle_expert` does.
- The last builtin argument sets the cache policy. `3` (GLC and SLC) streams past the cache. It gained 20% on an
  8.8 MB matrix read once, and lost on tiles that were reused. **[M]** lab `SYNC.md`

**Pin a group of loads ahead of the first use.** LLVM may sink each load to its use and wait for each one:

```cpp
typedef unsigned mi50_u4 __attribute__((ext_vector_type(4)));

template<int N> __device__ __forceinline__ void mi50_load_group(
        const void * base, unsigned bytes, unsigned offset, mi50_u4 (&w)[N]) {
    const unsigned long long a = (unsigned long long)base;
    const unsigned lo = __builtin_amdgcn_readfirstlane((unsigned)a);
    const unsigned hi = __builtin_amdgcn_readfirstlane((unsigned)(a >> 32));
    const auto r = __builtin_amdgcn_make_buffer_rsrc((void *)((unsigned long long)hi << 32 | lo), (short)0, bytes, 0x27000);
    #pragma unroll
    for (int i = 0; i < N; ++i)
        w[i] = __builtin_bit_cast(mi50_u4, __builtin_amdgcn_raw_buffer_load_b128(r, offset, i * 1024, 3));
    asm volatile("" : "+v"(w[0]) : "v"(w[N - 1]));   // no use of w[0] before the last load is issued
}
```

- It took a cold GEMV from five waits per chunk to one, and up to 29% more bandwidth. **[M]** lab `SYNC.md`
- The empty statement makes the wave wait for the pinned values, so pin only what you are about to use.
- **Do not pin a prefetch.** In a double-buffered GEMM, pinning right after issue lost 4 to 10%. **[M]** lab `SYNC.md`
- For stores inside a dependent chain, issue all the loads first and then use `asm volatile("" ::: "memory")`.
  This took the state update from 0.283 to 0.197 ms. **[M]** [round 11](mistral5/isa-round11.md)
- `__builtin_amdgcn_sched_barrier(0)` keeps the order without forcing a wait. It suits double-buffered loops (`dspine_block.h`).

## 5. LDS

A conflict-free `ds_read_b128` needs 8 bank cycles per wave. If all lanes hit the same four banks, it needs 64. **[A]**
Lanes that read different rows at the same column conflict when the row stride is a multiple of 128 bytes.
Three fixes, all used here:

| Fix | Example | Bank cycles, before and after [A] |
|---|---|---:|
| Pad the row by one 16-byte vector | stride 256 to 272 bytes | 64 → 8 |
| Pad each block of a row | 8 lanes on 16-float blocks, padded to 20 (`ink2_dspark.h`) | 32 → 8 |
| XOR the 16-byte chunk index with `row & 7` | flash attention tiles | 64 → 8 |

The XOR form needs no extra space, but costs an address computation. Padding keeps offsets as immediates.
For single-word reads that walk down a column, one extra float per row is the ideal pad, and four still leaves a
4-way conflict. **[A]**

Other rules:

- `ds_read_b128` needs 16-byte alignment. Declare the array `alignas(16)`.
- `ds_read2_b32` reaches 255 elements and `ds_read2st64_b32` reaches 255 x 64. Choose strides that fit, so that one base register is enough.
- Transpose while staging. A tile that the inner loop reads 16 times should have the inner loop's layout.
- Keep small, reused state in registers and send it between lanes (section 6). This also removes barriers:
  the recurrent scan went from four to two per block and ran 20% faster. **[M]** [round 15](mistral5/isa-round15.md)
- A hot histogram bin serializes. Four padded copies of the histogram were the best of 4, 8 and 16. **[M]** [round 8](mistral5/isa-round8.md)

## 6. Moving data between lanes

| Need | Use | Unit |
|---|---|---|
| Any permutation within 4 lanes | DPP `quad_perm` | VALU |
| Rotate, shift or mirror within 16 lanes | DPP `row_ror`, `row_shr`, `row_mirror`, `row_half_mirror` | VALU |
| AND / OR / XOR of the lane index within 32 lanes | `ds_swizzle_b32` | LDS path |
| Anything across 64 lanes | `ds_bpermute_b32` | LDS path |
| One lane to all, or one job per lane | `v_readlane_b32` | SGPR |

`ds_swizzle` and `ds_bpermute` store nothing in LDS, but they still use the LDS queue and `lgkmcnt`. Only DPP avoids
it. `__shfl_xor` always becomes `ds_bpermute`, with extra index arithmetic when the lane is not already known. **[C]**

**Full-wave sum.** One `bpermute`, one swizzle and four DPP additions replace six `bpermute`:

```cpp
#pragma clang fp contract(off)
template<int C> __device__ __forceinline__ float mi50_dpp(float x) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), C, 0xF, 0xF, true));
}
__device__ __forceinline__ float mi50_wave_sum(float x) {   // same bits as XOR 32, 16, 8, 4, 2, 1
    x += __shfl_xor(x, 32, 64);
    x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F));   // XOR 16
    x += mi50_dpp<0x128>(x);   // row_ror:8 is XOR 8
    x += mi50_dpp<0x124>(x);   // row_ror:4, equal to XOR 4 only after the XOR 8 step
    x += mi50_dpp<0x4E>(x);    // XOR 2
    x += mi50_dpp<0xB1>(x);    // XOR 1
    return x;
}
```

Rotation by 4 is not XOR 4. It gives the same value here because lanes `i` and `i ^ 8` already agree.
If the steps are reordered, that no longer holds.

Control codes: `0x00`-`0xFF` quad_perm, `0x101`-`0x10F` row_shl, `0x111`-`0x11F` row_shr, `0x121`-`0x12F` row_ror,
`0x140` row_mirror, `0x141` row_half_mirror.

**Reduce several values together.** After each XOR step half of the lanes are redundant. Put another accumulator there
instead of repeating the tree. `v8_tsum_even` does this for up to 32 values, and `cycle_pair` runs two rows in one
tree (projections 1.364 to 1.264 ms). **[M]** [round 11](mistral5/isa-round11.md)

**Bank masks limit the lanes written, not the lanes read.** Four `row_ror:4` additions with bank masks 1, 2, 4 and 8
collect four sums into one register (`cycle_index_sums`).

**Prefix sums.** DPP `row_shr` by 1, 2, 4 and 8 scans each row of 16. Three `v_readlane` carry the row totals (`cycle_scan`).

**What the compiler folds** **[C]**

| Source | Result |
|---|---|
| `x + update_dpp(0, x, ...)` | one `v_add_f32_dpp` |
| `x + mov_dpp(x)` | `v_mov_b32_dpp` and an add |
| `fmaf(update_dpp(x), y, z)` | `v_mov_b32_dpp` and `v_fmac_f32`, so use inline assembly |
| `fmaxf(x, update_dpp(x))` | move, extra canonicalize, max |
| unsigned max of the same bits | one `v_max_u32_dpp`, valid for non-negative floats |

DPP permutes only `src0`, which must be a VGPR. `v_dot4_i32_i8` has no DPP form. **[C]**

## 7. Waits and software pipelining

`s_waitcnt lgkmcnt(N)` continues once at most N operations are outstanding. It does not mean "wait for N". The maximum
is 15 for `lgkmcnt` and 63 for `vmcnt`. **[C]**

LDS operations finish in order, so a non-zero wait identifies which reads are ready. Pattern for a dot loop:

```asm
ds_read_b128 v[40:43], v0 offset:0      // step 0, operand A
ds_read_b128 v[44:47], v1 offset:0      // step 0, operand B
ds_read_b128 v[48:51], v0 offset:272    // step 1, already in flight
ds_read_b128 v[52:55], v1 offset:272
s_waitcnt lgkmcnt(2)                    // step 0 is ready, step 1 may not be
v_dot4_i32_i8 v60, v40, v44, v60
v_dot4_i32_i8 v60, v41, v45, v60
v_dot4_i32_i8 v60, v42, v46, v60
v_dot4_i32_i8 v60, v43, v47, v60
ds_read_b128 v[40:43], v0 offset:544    // step 2 reuses the registers of step 0
ds_read_b128 v[44:47], v1 offset:544
s_waitcnt lgkmcnt(2)
```

- Scalar loads share `lgkmcnt` and can finish out of order. **[S]** Do not issue `s_load` or flat operations after the LDS
  reads that a non-zero wait refers to.
- At the start of a loop, use descending waits (11, 9, 7, 5, 2) so work begins with the first pair. Together with
  ping-pong code for the two buffers, this gave 7 to 8% over the best compiler version. **[M]** lab `SYNC.md`
- One step ahead is usually enough. In the recurrent scan, 2, 3 or 4 steps ahead stayed within noise. **[M]** [round 15](mistral5/isa-round15.md)
- LLVM often ignores an unroll hint on a double-buffered loop. Write both halves explicitly.

**`__syncthreads()` waits for every outstanding load**, including unrelated HBM prefetches. **[C]** Issue the next
prefetch right after a barrier, so that it has the whole phase to arrive. If only LDS must be ordered:

```cpp
__device__ __forceinline__ void mi50_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");   // vmcnt stays outstanding
}
```

This does not order global stores. Use it only when no other lane reads global data written before it. `dsa_select_wide` is the example.

## 8. Rules for inline assembly

1. **Wait states are your job.** The compiler inserts none inside an `asm` block, and none between its own code and
   the block's first instruction. **[C]** It does insert `s_waitcnt` for pending loads used as inputs.

   | Writer, then reader | Wait states |
   |---|---:|
   | VALU writes a VGPR, DPP reads it | 2 |
   | VALU writes an SGPR (`readfirstlane`), buffer or global op reads it | 5 |
   | VALU writes EXEC, any DPP op | 5 |
   | VALU writes an SGPR, `v_readlane` uses it as the lane | 4 |

   These are **[S]**; the compiler's own output confirms the first two. `s_nop N` provides N + 1 states, and any
   independent instruction counts as one.

2. **A DPP block needs `s_nop 1` first** if its permuted input can come from a VALU instruction:

   ```cpp
   __device__ __forceinline__ void mi50_fmac_quad0(float & acc, float shared, float w) {
       asm("s_nop 1\n\t"
           "v_fmac_f32_dpp %0, %1, %2 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf"
           : "+v"(acc) : "v"(shared), "v"(w));
   }
   ```

   Values from `ds_swizzle` or an LDS read need the `s_waitcnt` instead. LLVM also waits on the non-permuted operands.
   The hand-written GDP kernels chain the accumulator with no wait and match the reference bit for bit, so only
   `src0` appears to need it. That is an observation, not a documented guarantee.

3. **Mark outputs early-clobber (`"+&v"`, `"=&v"`)** if they are written before all inputs have been read.
4. **Fixed registers must be in the clobber list**, and they set the register count: clobbering `v127` makes it a
   128-VGPR kernel. Pick the window just above the live values (`v59`-`v70` in `gdp_scan`, 71 in total).
5. **List `vcc`, `scc` and `memory`** when used. Without `volatile`, a block with unused outputs can be deleted.
6. **Prefer C++ until the output shows a specific failure.** The good reasons so far: DPP into FMA, non-zero LDS waits,
   DOT4 chains with an SGPR start value, and the LDS-only barrier.

## 9. Integer and FP16 arithmetic

- **DOT4 chains.** Pass 0 as the third operand of the first DOT4 instead of clearing a register.
- **Skip the integer-to-float conversion.** Start the chain at the bits of 12582912.0 (`0x4b400000`, held in an SGPR), then
  subtract 12582912.0 as a float. One subtraction replaces `v_cvt_f32_i32`, and the result is exact while the absolute sum stays
  below 2^22. Eight DOT4s reach at most 2^19. Part of the best MMQ schedule. **[M]** lab `SYNC.md`
- **Combine half blocks as integers.** Integer addition is exact, so any lane split of a block's dot is free of rounding.
- **`v_dot2_f32_f16` rounds once**, to nearest even, after the exact sum `a0*b0 + a1*b1 + c`. It differs from two FMAs.
  **[M]** [`fdot2_test.cpp`](../tests/mistral5/fdot2_test.cpp) It halves the instructions against FP32: the 98K index scan went
  from 131.9 to 76.3 ms per chunk. **[M]** [round 12](mistral5/isa-round12.md)
- **`v_perm_b32` is a small lookup table.** Selectors 8 to 11 broadcast sign bits, so one PERM and one XOR expand four
  MXFP4 codes (`mx_four`).
- **`v_ldexp_f32` applies a power-of-two scale** straight from an exponent byte. Check the exponent range first.
- **Uniform operands belong in SGPRs.** `s_load_dwordx16` reads 64 bytes of query for the whole wave (`fl9_sload16`).
  A VALU instruction can read only one SGPR on gfx906. **[C]**

## 10. Floating-point traps

- **HIP fuses `a * b + c` by default**, even across statements. **[C]** Put `#pragma clang fp contract(off)` in files with
  bit-exact kernels, and write `fmaf` where a fused result is intended.
- **`v_mad_f32`, `v_mac_f32` and `v_madak_f32` flush denormals.** **[S]** `v_madak` is still useful for Horner steps, since it
  holds a 32-bit constant and `v_fma_f32` cannot. **[C]** Test every input in range, as [`moe_act.cpp`](../tests/mistral5/moe_act.cpp) does.
- **Division takes about 11 instructions.** **[C]** `rcp`, one multiplication and two FMAs can give the same bits on a limited range.
  Prove the range exhaustively, since 2^32 floats take about a second on the card.
- **FP64 runs at half the FP32 rate, which is often cheap enough.** Parallel FP64 sums fixed a quality loss that FP32 sums caused. **[M]** [round 6](mistral5/isa-round6.md)
- **Fix the reduction order independently of grid size, batch and arrival.** Otherwise results change with the launch shape.
- **Compile with `-fno-strict-aliasing`** if a buffer is accessed both as `uint4` and as `float`. Without it, one Qwen4
  kernel computed wrong rows in some layouts (see the `Makefile`).

## 11. Barriers and long-running kernels

- A persistent kernel avoids launch gaps, but every stage costs a grid barrier. NemoChonk's verify kernel has about 650,
  0.6 ms per round.
- Fuse stages whose inputs are already ready, and run a latency-limited stage on a few blocks beside a bandwidth-limited one.
  This took one projection group from 1.18 to 0.55 ms. **[M]** [round 8](mistral5/isa-round8.md)
- Do not fuse if it reduces the active blocks. Two such attempts cost 75 and 396 us. **[M]** [round 6](mistral5/isa-round6.md)
- Implement the barrier on the scalar unit (`s_atomic_add`, `s_load_dword glc`, `s_sleep`), then invalidate L1 with
  `buffer_wbinvl1`. Polling with vector loads competes with the real traffic (`qz_grid_barrier`).
- Every block must be resident at once. A grid larger than the occupancy allows will hang.
- **Cold code.** Weight streams evict the kernel's own code from L2. A stage that ran in 10.6 us alone took 19.9 in the full
  kernel. Letting idle blocks read the next 12 KB of code first gave 13.3. **[M]** [round 17](mistral5/isa-round17.md)

## 12. What did not work

| Idea | Result |
|---|---|
| Second prefetch bank in an instruction-limited GEMV | up to 76% slower, spills |
| Pinning prefetches in a GEMM | 4 to 10% slower |
| Four columns per wave with half the threads, recurrent scan | 1,354 us against 1,218 to 1,243 |
| Full unrolling of a 16 x 16 projection tile | slower |
| More publishers per exchanged row | 0.738 ms against 0.709 |
| Single-block merge to save 40 barriers | 0.27 ms slower |
| `s_setprio` around the compute body | about 1% |
| Removing LDS waits alone | waits 9.4 to 2.6%, but barrier waits 3.5 to 10.3% and no gain |

The last row is the general lesson: stall percentages overlap and cannot be added up. Judge by the time of the whole kernel.

## 13. Working method

1. Write down the limit: bytes, VALU instructions per load, blocks with work, barriers.
2. Build a standalone test with real shapes and a bit-exact reference. It should run in seconds.
3. Dump the ISA and check that it does what you meant:

   ```bash
   hipcc -O2 -S --cuda-device-only -std=c++17 --offload-arch=gfx906 kernel.cpp -o kernel.s
   ```

4. Read, in this order: `.amdhsa_next_free_vgpr`, `Spill` and `Reload` comments, `flat_`, load widths, the position
   of every `s_waitcnt` in the inner loop, `ds_bpermute`, `s_nop`.
5. Change one thing. Confirm that the ISA changed, then time it.
6. Time it warm and at the real power cap. After 250 ms idle, a GEMM ran above 28.5 TOPS and then settled at about 21. **[M]** lab `SYNC.md`
7. Measure in the full program too. A 2% gain alone often disappears there.
8. Pin VGPRs, scratch and spills in a regression check. [`spill_check.py`](../tests/mistral5/spill_check.py) does it for NemoChonk without a GPU.
9. Record whether the change keeps the bits, changes the order, or changes the precision.

## 14. Where to find each pattern

| Pattern | Symbol | File |
|---|---|---|
| Wave sum, max, scalar barrier, global pointers | `qz_wsum_dpp`, `qz_amax32`, `qz_grid_barrier`, `qz_gp` | `quartz/kernels/dev.h` |
| Bandwidth-limited Q8 GEMV | `qz_gemv_coal16_t` | `quartz/kernels/gemv.h` |
| Two rows in one reduction | `cycle_pair` | `quartz/arch/mistral5/m5_decode_gemv.h` |
| Instruction-limited MXFP4 GEMV | `cycle_expert` | `quartz/arch/mistral5/m5_decode_gemv.h` |
| Hand-scheduled Q8 GEMM | `m5_q8_micro_ch2` | `quartz/arch/mistral5/m5_gemm.h` |
| State in registers, DPP into FMA | `gdp_scan` | `quartz/arch/mistral5/m5_gdp.h` |
| Packed sums, prefix scan, code warming | `cycle_index_sums`, `cycle_scan`, `cycle_warm_code` | `quartz/arch/mistral5/m5_index.h` |
| LDS-only barrier, radix select | `dsa_select_wide` | `quartz/arch/mistral5/m5_dsa.h` |
| XOR-swizzled attention tile, query in SGPRs | `fl9_sload16` | `quartz/arch/qwen35/qwen35_flash9.h` |
| Many accumulators in one tree | `v8_tsum_even` | `quartz/arch/qwen4/qwen4_verify_graph.h` |
| Block padding against bank conflicts | `DS_TPAD` | `quartz/arch/inkling2/ink2_dspark.h` |

[recurrent-isa-tricks.md](mistral5/recurrent-isa-tricks.md) works through one kernel family in detail.

## 15. Not measured yet

- Latency and throughput of `ds_swizzle`, `ds_bpermute` and DPP, one by one
- The real cost of the bank conflicts in section 5, which is arithmetic so far
- Whether DPP needs the two wait states on operands other than `src0`
- Whether code warming helps the other stages that run once per layer
- How the two power caps move the instruction budget
- What the flat loads that remain in the NemoChonk kernels cost (section 4)
