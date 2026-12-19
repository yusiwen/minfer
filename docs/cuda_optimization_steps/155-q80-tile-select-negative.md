# 155 · #966 candidate 3 — per-class tile selection for small `nt`: **flat** in both cases, reverted

> **Result**: choosing the od-row tile from how full the grid is (128 rows when the grid is ≥96 blocks, 64 rows
> below that — e.g. `pp512`, `od=1024`: 32 blocks on 48 SMs) is bit-identical and **flat**:
> `pp512` **15 634 → 15 735 tok/s = 1.0065×**, and the `pp2048` control moved by the same amount
> (**1.0069×**) although it keeps the 128-row tile — i.e. **±0.7 % is the measurement's noise floor here**, and
> neither number clears the +3 % bar. Reverted.
> **Date**: 2026-12-15. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. The hypothesis

`pp512` with `od = 1024` launches `ceil(512/128) · ceil(1024/128) = 4 · 8 = 32` blocks on 48 SMs — less than one
wave. A 64-row tile doubles the grid to 64 blocks. Unlike candidate 1 (record
[153](./153-q80-tile64-negative.md)) the A-panel duplication is cheap for a small `nt`, so the trade should pay
— but only on the shapes where the grid, not the register file, is the constraint.

## 2. Measurement

| prompt | build | median tok/s (5 alternating rounds) | ratio |
|---|---:|---:|---:|
| `pp512` | base (always 128 rows) | 15 634.1 | — |
| `pp512` | selection (64 rows here) | **15 735.4** | **1.0065×** |
| `pp2048` | base | 15 683.9 | — |
| `pp2048` | selection (**128 rows here**, control) | 15 792.1 | **1.0069×** |

The control is the point: `pp2048` does not change tile and yet moved by the same +0.7 %, so the `pp512` delta
is **within the noise floor** of this box (the two-binary protocol has produced ±0.7 % before). Neither reaches
the +3 % bar; 32 blocks vs 48 SMs was not the binding constraint.

Parity: `cuda_prefill_mmq_parity` green across the eight-shape sweep.

## 3. Why the grid did not matter

The panel kernel runs at **1 block/SM** and 19 % issue-active: a block is latency-bound internally, so a
partly-filled machine is not idle *per block*, it is idle *per SM*. Doubling the block count to 64 on 48 SMs
gives 1.33 waves instead of 0.67 — the second wave is short and the duplicated A panel adds traffic — so the
two effects cancel within noise.

## 4. Verdict

**Reverted** on its bar. #966's remaining candidate is **stream-K** (record 154's ticket comment), which is the
last untried lever and the only one that changes *how* the K dimension is split rather than the tile or the
transport; the evidence so far (candidates 1–3 flat or negative, the panel kernel already 53.8 % fewer cycles
than the native path) says it should be tried only if there is a specific K-shape class where the tail waves
are the cost.

<- [154 · #966 candidate 2: `cp.async` for the B payload — flat 0.9964×, reverted](./154-q80-cpasync-b-negative.md) · [Index](./index.md)
