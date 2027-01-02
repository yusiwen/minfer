# 151 · #955 P3 — the q8_0 rescale drops the `dmin` term: **panel arm 1.419× → 1.481×, gap 1.47×**

> **Result**: q8_0 has no `dmin` scale, so the `dmv` correction the wide kernel applies per C value is exactly
> zero — and the `Q80` arm was still computing it. Skipping it (`if constexpr (!Q80)` around the second FMA) is
> bit-identical and moves `pp2048` from **15 335 → 15 810 tok/s**, i.e. the panel arm's gain grows from **1.419×
> to 1.481×** over the native path, and the engine-to-llama ratio reaches **1.47×** (was 2.17× at the start of
> #955, 1.52× after P2).
> **Date**: 2026-12-14. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. The change

In the wide kernel's rescale the second term is the q4_K/q6_K correction

```cpp
sum[idx] += dma[l >> 1] * dmv[nh][l & 1];
```

with `dmv` staged as `dmin·m`. For q8_0 the staging writes `(d, 0)`, so the term is a multiply-add of zero —
64 FMAs per warp per chunk, dead. Under `Q80`:

```cpp
if constexpr (!Q80)
    sum[idx] += dma[l >> 1] * dmv[nh][l & 1];
```

Bit-identity holds because adding an exact zero to a finite float changes nothing (the campaign's parity gate
confirms it across the eight-shape sweep).

## 2. Measurement

| build | `pp2048` tok/s (5 alternating rounds) | vs base |
|---|---:|---:|
| native path (base) | 10 676.3 | — |
| panel kernel, with `dmv` | 15 335.4 | 1.419× |
| **panel kernel, `dmv` skipped** | **15 809.7** | **1.481×** |

The 1.419× in the table is record 150's figure against its own 10 807 tok/s base; against this table's
10 676.3 base the panel arm with `dmv` is 1.436×.

The skip is worth **+3.1 %** over the same kernel with the term and **+48.1 %** over the native path. Against
llama.cpp's same-session **23 295** tok/s the engine gap is now **1.47×**; the campaign opened at 2.17×.

Parity: `cuda_prefill_mmq_parity` green with `MINFER_MMQ_Q80_PAD48=1 MINFER_MMQ_Q80_PANEL=1` across the
eight-shape sweep (including `3584 × 3584 × 70`).

## 3. Where this leaves #955's phases

| phase | target | status |
|---|---|---|
| P0 layout + budget | bijection + measured GiB | done |
| P1 plane + consumer | parity, no perf claim | done (record [149](./149-pad48-plane-p1.md)) |
| P2 panel kernel | cycles −5 %, wall ≥3 % | done, −53.8 % / +41.9 % (record [150](./150-q80-panel-kernel-win.md)) |
| **P3 close the ratio** | `pp2048` ≥ 16 000 tok/s (≤1.5×) | **`pp2048` 15 810 = 1.47×** — the ratio target is met; the absolute 16 000 is 1.2 % away |
| P4 default + docs | flip, retire the chunk-major plane | not started |

The remaining levers on this kernel are the ones llama.cpp also tuned: a smaller B tile for occupancy (the
current arm runs at 1 block/SM because the eight 48-byte slots are 49 152 B on their own), `cp.async` for the B
payload, and per-class tile selection for the small-`nt` classes.

<- [150 · #955 P2: the q8_0 panel kernel — attn_q cycles −53.8 %, pp2048 ×1.419](./150-q80-panel-kernel-win.md) · [Index](./index.md)
