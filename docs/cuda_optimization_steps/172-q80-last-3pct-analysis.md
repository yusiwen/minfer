# 172 · #977 — the last ~3 %: the same issue rate, 16 % more instructions, and **24 % of them in the staging block**

> **Result**: same-cell (`attn_q`, 0.6B Q8_0) counters after records 167/169/171: **ours 281.9 µs / 23 967 744
> instructions / issue-active 22.96 % / 15.5 warps per SM (2 blocks, 128 registers)**; **llama 265.3 µs /
> 20 615 168 instructions / issue-active 22.60 % / 9 warps per SM (1 block, 255 registers)**. The issue rates are
> **equal** (and ours issues slightly more) — the 6.3 % time gap on this launch is **16.3 % more instructions**.
> Per-frequency decomposition: 67.8 % of our instructions are the per-chunk body (248 SASS instructions, of which
> 192 are the identical rescale), **24.1 % are the per-k-tile staging block (403 SASS instructions)**, 5.1 % the
> prologue. llama has a single much larger unrolled body (2 256 instructions, 85.4 % of its total). The staging
> block is the remaining target: the A qs staging is **16 four-byte loads and 16 swizzled four-byte stores per
> thread per k-tile** with per-word index arithmetic.
> **Date**: 2026-12-16. **Box**: `dgxspark`, llama.cpp build `ca3d5a3e1`.

## 1. Same-cell comparison (ncu, one launch each, back to back)

| metric | ours (panel, 4-slot) | llama (`mul_mat_q<8,128,0>`) | ratio |
|---|---:|---:|---:|
| `gpu__time_duration.sum` | **281.9 µs** | **265.3 µs** | **1.063×** |
| `smsp__inst_executed.sum` | **23 967 744** | **20 615 168** | **1.163×** |
| `smsp__issue_active` | 22.96 % | 22.60 % | ≈ equal |
| warps active per SM | 15.5 (2 blocks) | 9.0 (1 block) | — |
| registers / thread | 128 | 255 | — |
| occupancy limits (reg/shared) | 2 / 2 blocks | 1 / 1 block | — |

**Reading**: the issue rate is the same, so time ∝ instructions. Ours has 16.3 % more, which is the whole
remaining per-launch gap (the wall gap is 3 % because other kernels in the layer are closer).

## 2. Where the 23.97 M instructions are (by execution frequency)

| band (times executed) | × instructions | total | share |
|---:|---:|---:|---:|
| 65 536 (per chunk per warp) | 248 | 16 252 928 | **67.8 %** |
| 14 336 (per k-tile per warp, `kt > 0` staging) | **403** | **5 777 408** | **24.1 %** |
| 2 048 (prologue, k-tile-0 staging) | 594 | 1 216 512 | 5.1 % |
| 16 384 (per k-tile, small loop) | 32 | 524 288 | 2.2 % |
| 4 096 | 48 | 196 608 | 0.8 % |

The per-chunk body (248 instructions) is **192 rescale** (I2FP + FMUL + FFMA, 64 each, identical in llama),
16 IMMA, 12 LDS (scales), 9 LDSM, 4 LOP3, 2 each UISETP/BRA/USHF/MOV/IMAD, 1 ULEA, 1 S2R. It is **lean, and equal
in content to llama's**.

The **staging block (403 SASS instructions per k-tile per warp, 5.78 M total)** is the extra:
- A qs staging: `KDR*4 = 16` iterations of `4-byte load + swizzled 4-byte store`. Each iteration has its own
  `(u, r, kd)` decomposition, `(tok·nb32 + c)·ASTR` address, and XOR-swizzle store address;
- A scale staging: 2 iterations (f16 load, f32 convert, packed store);
- B staging (4 slots): 2 iterations of `2 × uint4` loads and stores.

## 3. Instruction delta vs llama (opcode)

| opcode | ours | llama | delta |
|---|---:|---:|---:|
| IMAD | 1 656 832 | 578 560 | **+1 078 272** |
| LOP3 | 1 226 752 | 47 360 | **+1 179 392** |
| IADD3 | 849 920 | 258 560 | +591 360 |
| ISETP | 681 984 | 61 440 | +620 544 |
| MOV | 692 224 | 361 344 | +330 880 |
| LDSM | 589 824 | 131 072 | +458 752 |
| SHF / BRA / CS2R / S2R / USHF / ULEA / LDC | | | +~0.6 M |
| LDS | 786 432 | 1 509 376 | −722 944 |
| LDG | 407 552 | 851 968 | −444 416 |
| LEA | 251 904 | 705 920 | −454 016 |
| IADD | 202 752 | 621 184 | −418 432 |
| STS | 440 320 | 590 208 | −149 888 |

The excess is **address arithmetic for the 4-byte-granule A staging** (IMAD/LOP3/ISETP) and the swizzle
computation. It is not the math, not the MMA, and not the memory bytes (we use fewer LDG/LDS/STS than llama).

## 4. Why the staging is 4-byte granular — and the levers

The activation block is 36 bytes for `Q80` (record 162: `d` f16 @0, pad, payload @4), so the 32-byte payload
starts at offset 4: only **4-byte aligned**. The A staging therefore cannot use 16-byte loads, and every
4-byte word carries its own address math and XOR-swizzled store address.

| lever | mechanism | expected | effort |
|---|---|---|---:|
| **A — 16-byte-aligned activation payload** (48-byte A block with payload @16, or a split payload/scale pair) | the A qs staging becomes `4 × uint4` loads and stores per thread per k-tile instead of 16 × 4-byte: removes ~12 of 16 iterations and their address math | **≈ −1.9 M instructions (−8 %)** | moderate (quantizer + staging) |
| **B — pre-swizzled A prepass** (the `q8_1_mmq` idea; the q4_K NB path already does a transposed-A prepass) | the prepass computes the swizzle once per (token, chunk); the kernel's staging becomes a bulk copy (`LDG.128 → STS.128`) with no per-word index math, and the swizzle is amortized over the `od/128` output tiles | **≈ −2.5 M instructions (−10 %)** | larger (new prepass kernel + dispatch) |
| C — remove the staging bounds checks (`c < nchunk` is dead by the `(id/32) % 8 == 0` gate; `tok < nt` only matters for non-128-multiple nt) | fewer ISETP/branches per iteration | ~0.3 M | small — but record 168 showed such codegen changes can backfire |

## 5. Recommendation

Take **lever A** first: it follows directly from the instruction attribution, and it is bit-identical by
construction (the plane is a permutation of the same payload bytes). Then take lever B only if A's measured
saving leaves a meaningful gap. Do **not** start P3/stream-K: the issue rates are equal, and its premise
(traffic) was falsified in record 165.

<- [171 · #993: the q4_K wide arm at 4 slots + 2 blocks/SM](./171-q4k-wide-4slots.md) · [Index](./index.md)
