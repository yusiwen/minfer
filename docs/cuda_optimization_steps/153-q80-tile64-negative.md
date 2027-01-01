# 153 · #966 candidate 1 — the 64-row B tile: **two blocks/SM achieved, wall 0.9866×** (reverted)

> **Result**: making the wide kernel's od-row tile a template parameter (128 → 64) halves the B slot array
> (49 152 → 24 576 B), raises the shared-memory occupancy limit from **1 to 2 blocks/SM**, and raises issue-active
> from 18.95 % to 21.62 % — and the wall goes **down 1.3 %**: `pp2048` **15 784 → 15 573 tok/s = 0.9866×**
> (5 alternating rounds, same binary). The pre-registered bar was `attn_q` cycles ≤ 777 504 **and** wall ≥ +3 %,
> so the change is **reverted**. Bit-identical at both tile sizes (`cuda_prefill_mmq_parity`, 8-shape sweep).
> **Date**: 2026-12-14. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. Why it was worth trying

At `KDR=4`, the panel kernel needs **73 728 B** of dynamic smem; the eight 48-byte B slots take
**49 152 B** of that. `ncu` confirmed the shape of that limit and the opportunity behind it:

| metric (tile 128) | value |
|---|---:|
| `launch__occupancy_limit_shared_mem` | **1 block** |
| `launch__occupancy_limit_registers` | 2 blocks |
| `smsp__issue_active` | **18.95 %** of peak |
| top stall | scoreboard dependency on **shared memory**, 34.2 % of stall cycles |

A kernel running at 19 % issue with a shared-memory scoreboard stall is the textbook case for adding resident
warps, and the campaign's only proven lever was occupancy (records 129/131, 145). A 64-row tile would fit two
blocks (47 KB).

## 2. What the measurement said

| | tile 128 | tile 64 |
|---|---:|---:|
| smem per block | 73 728 B | **47 104 B** |
| occupancy limit (shared) | 1 block | **2 blocks** |
| `smsp__issue_active` | 18.95 % | **21.62 %** |
| `pp2048` (5 alternating rounds) | **15 784 tok/s** | 15 573 |
| ratio | — | **0.9866×** |

**More warps, lower wall.** The issue-active number went *up* (the extra warps did fill the pipeline better) and
the kernel still finished later. So the tile's cost grew faster than its latency hiding.

## 3. The mechanism, from the arithmetic

The B tile is not the only panel. Each 128-token A panel is staged **per output-row tile**. At 128 rows, a 2 048
token pass stages the A panel `od/128` times; at 64 rows, it stages it `od/64` times — **twice as many A panel
reads for the same result**. The od=1 024 classes are the worst case: 16 A stagings instead of 8.

So the candidate traded **occupancy** for **duplicate activation traffic**, and at this shape the traffic is the
more expensive side. Record [144](./144-gemm-instruction-mix.md)'s bytes-per-output arithmetic says the
activation panel is the larger term for the long-K classes.

## 4. Verdict

**Reverted** per the pre-registered rule. The `WBJ_T` template parameter and the `MINFER_MMQ_Q80_TILE` knob were
on a probe branch only; the default path is unchanged.

What remains from #966: **candidate 2** (the B payload's `cp.async`, which does not change the tile) and
**candidate 3** (per-class tile selection for small `nt`). Candidate 3 is the one case where the tile *should*
change: when the grid is too small to fill the GPU, not when it is too large for the register file.

<- [152 · #955 P4: the padded plane + panel kernel become the default](./152-q80-panel-default.md) · [Index](./index.md)
