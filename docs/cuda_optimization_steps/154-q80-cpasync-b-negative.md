# 154 · #966 candidate 2 — `cp.async` for the B payload: **flat (0.9964×)**, reverted

> **Result**: replacing the B staging's register round-trip with two 16-byte `cp.async` copies (and a
> commit/wait before the tile barrier) is bit-identical and **flat**: `pp2048` **15 884 → 15 827 tok/s =
> 0.9964×** (5 alternating rounds, two binaries). The pre-registered bar was `attn_q` cycles ≤ 777 504 **and**
> wall ≥ +3 %; the wall is within noise of zero, so the change is **reverted**.
> **Date**: 2026-12-14. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What was built

`mmq_raw_wide_nt_kernel`'s `Q80` B staging moved the two 16-byte granules per (row, chunk) through
`gemm_cp16(..., live)` — the src-size operand zero-fills the tail exactly as the narrow kernel's staging does —
plus `gemm_cp_commit(); gemm_cp_wait0();` before the tile barrier (and after `RAW_STAGE(0)`).

Parity: `cuda_prefill_mmq_parity` green across the eight-shape sweep.

## 2. What it measured

| build | `pp2048` tok/s (5 alternating rounds) |
|---|---:|
| base (register round-trip) | **15 884** |
| `cp.async` B payload | 15 827 |
| ratio | **0.9964×** |

**Flat.** The bar wanted +3 %; the measurement is −0.4 % within noise.

## 3. Why it is flat — the same reason the async experiments of #894 were flat

The B staging was never the part of the kernel that waits alone: the **A staging is still synchronous** (plain
`LDG`→`STS` loads with a split-phase schedule), and the tile barrier that follows is the same barrier. Moving
half of a staging that is already overlapped with the *previous* tile's mma — at **1 block/SM**, where there is no
second block to hide behind — changes the instruction mix, not the critical path. It is the record
[142](./142-loop-async-a-partial.md)/[143](./143-loop-b-async-verdict.md) lesson one tile up: overlap buys cycles
only where the other half is already asynchronous.

## 4. Verdict

**Reverted** on its bar. The `WBJ_T` template and the `MINFER_MMQ_Q80_TILE` knob from candidate 1 were already
reverted (record [153](./153-q80-tile64-negative.md)); nothing from #966 lands.

What remains from #966 is **candidate 3** (per-class tile selection for the small-`nt` classes), which is the one
case where the *grid*, not the register file or the staging, is the problem: `pp512` has 32 blocks on 48 SMs.

<- [153 · #966 candidate 1: the 64-row B tile — two blocks/SM, wall 0.9866×, reverted](./153-q80-tile64-negative.md) · [Index](./index.md)
