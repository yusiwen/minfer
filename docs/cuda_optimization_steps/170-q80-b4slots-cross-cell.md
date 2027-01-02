# 170 · #977 — cross-cell check of the 4-slot B layout: wins at pp512–pp2048, flat at pp256, other paths unchanged

> **Result**: the 4-slot B layout (record [169](./169-q80-b4slots.md)) was confirmed across shapes and paths:
> `pp512` **1.085×**, `pp1024` **1.157×**, `pp2048` **1.074×**, `pp256` **1.006×** (flat — the grid is only
> 16 blocks there); the **K-quant 7B path unchanged** (0.993×, Q4_K_M pp512), the **native panel-off path**
> unchanged (1.015×, noise), **decode** unchanged (190.3 → 190.5 tg/s). No regression at any cell.
> **Date**: 2026-12-16. **Box**: `dgxspark`, idle.

## 1. Qwen3-0.6B Q8_0, prompt length sweep (3 alternating rounds, 2 reps each)

| prompt | base (pre-169) | 4-slot | ratio | grid (blocks) |
|---|---:|---:|---:|---:|
| `pp256` | 14 453 | 14 541 | 1.0061× | 16 |
| `pp512` | 20 287 | **22 018** | **1.0853×** | 32 |
| `pp1024` | 21 028 | **24 332** | **1.1571×** | 64 |
| `pp2048` | 20 886 | **22 422** | **1.0735×** | 128 |

The **pp256 flatness** is expected: the `od = 1 024` classes launch `ceil(256/128) × (1024/128) = 2 × 8 = 16`
blocks, and even the wider classes stay at or below the 48 streaming multiprocessors (SMs) (`attn_q` 32 blocks,
`ffn_gate`/`ffn_up` 48), so the second resident block per SM has nothing to hide behind. At `pp512` the wider
classes' grids exceed the SM count (`attn_q` 64 blocks, `ffn_gate`/`ffn_up` 96) and the win appears; it persists
through `pp2048`.

## 2. Other paths (unchanged by construction, measured)

| cell | base | 4-slot | ratio |
|---|---:|---:|---:|
| Qwen2.5-7B Q4_K_M `pp512` (K-quant arms, 8 slots) | 4 146 | 4 119 | 0.993× (noise) |
| Qwen3-0.6B Q8_0 `pp512`, `MINFER_MMQ_Q80_PANEL=0` (native q8_0 path) | 10 632 | 10 792 | 1.015× (noise) |
| Qwen3-0.6B Q8_0 decode `tg128` | 190.3 | 190.5 | 1.001× |

The 4-slot path exists only for the `Q80 && KDR == 4` instantiation; the K-quant arms, `KDR = 8` and the native
fallback keep the 8-slot layout, and decode never enters these kernels.

## 3. Gates already passed on the merged change

`cuda_prefill_mmq_parity` green (8-shape sweep incl. the non-multiple-of-8 fallback shapes), full CUDA lib suite
**664 passed / 0 failed / 21 ignored**, and every pp/7B/panel-off/decode cell above runs clean on both binaries.

<- [169 · #977: the 4-slot B layout — 2 blocks/SM, wall +8.7 %](./169-q80-b4slots.md) · [Index](./index.md)
