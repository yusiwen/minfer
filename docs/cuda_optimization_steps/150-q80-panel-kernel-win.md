# 150 · #955 P2 — the q8_0 panel kernel on the padded plane: **attn_q cycles −53.8 %, `pp2048` ×1.419**

> **Result**: the q8_0 weight GEMM moved onto the wide panel kernel reading the 48-byte padded plane — and it is
> the campaign's first structural win: **`attn_q` 1 771 129 → 818 425 cycles (−53.8 %)**,
> **`ffn_down` 2 487 919 → 1 240 033 (−50.2 %)**, and **`pp2048` 10 807 → 15 335 tok/s = 1.419×** (5 alternating
> rounds, same binary), **bit-identical** (parity across the eight-shape sweep and 40 greedy tokens on the real
> 0.6B model). Against llama.cpp's same-session 23 295 tok/s the engine gap moves **2.17× → 1.52×**.
> **Date**: 2026-12-14. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What changed

The wide raw kernel (`mmq_raw_wide_nt_kernel`, 128-token × 128-row tile, `ldmatrix.x4` for both fragments,
XOR-swizzled shared memory; this is the structure that carried q4_K/q6_K to 1.06–1.13×) gained a **`Q80` arm**
that reads the padded plane:

- its **48-byte slot layout is the padded block's payload**, so the B staging is **two 16-byte copies per
  (row, chunk)**: no nibble math, no repack, no misalignment;
- the scale pair is `(d, 0)`, from the padded block's offset 32;
- the A side, the swizzle, the `ldmatrix` reads and the rescale are untouched.

That is exactly the transport that record [147](./147-q80-raw-arm-geometry.md) proved the 34-byte block could
not have, made available by P1's plane (record [149](./149-pad48-plane-p1.md)).

## 2. The measurement that mattered twice

The first P2 attempt measured **0.9975×** and looked like another null. It was not: the dispatch gate had been
placed inside the **q4_K-only** raw block, so the panel kernel **never launched**. `ncu` said
*"No kernels were profiled"*, and the A/B had compared the native path with itself. Moving the gate to the
q8_0-reachable point in front of `launch_mmq_nt` made the kernel appear
(`mmq_raw_wide_nt_kernel<4, 1>`), and the numbers changed by a factor of two.

**Lesson for the record**: a null on an opt-in arm must be preceded by a *launch* proof (`ncu --kernel-name`
showing the kernel, or a counter), because "the flag was set" is not "the code ran".

## 3. Results

| metric | before | panel arm | |
|---|---:|---:|---:|
| `attn_q` elapsed cycles | 1 771 129 | **818 425** | **−53.8 %** |
| `ffn_down` elapsed cycles | 2 487 919 | **1 240 033** | **−50.2 %** |
| `pp2048` (5 alternating rounds, same binary) | 10 807 tok/s | **15 335** | **1.419×** |
| engine ratio vs llama (same session, 23 295) | 2.17× | **1.52×** | — |

Both P2 bars are cleared by an order of magnitude (the bar was −5 % cycles and ≥3 % wall).

Bit identity: `cuda_prefill_mmq_parity` green with the arm enabled across its **eight-shape sweep** (including
`3584 × 3584 × 70`), and the real 0.6B model's **40-token greedy output byte-identical**.

## 4. What this says about the campaign's model

The 4.22× sector gap was a **tile-and-transport** fact, not a tuning one. The same machine and the same
arithmetic, with a 128-row panel read as whole aligned blocks, halves the per-launch cycles. It does so at
**1 block/SM** (73 728 B of smem at `KDR=4`), so for *this* structure occupancy was never the lever the campaign
measured it to be on the native kernel.

The remaining 1.52× is now the next question. For the first time, it is the *same* shape of work llama.cpp
already finished: per-class tuning of a kernel that is finally the right shape.

<- [149 · #955 P1: the padded plane is live and bit-identical](./149-pad48-plane-p1.md) · [Index](./index.md)
