# 169 · #977 — the **4-slot B layout**: occupancy 1 → 2 blocks/SM, cycles −16 %, wall **+8.7 %**, bit-identical

> **Result**: with `KDR = 8` unused (the device picks `kd = 2` → the wide launcher's `KDR = 4`), the `Q80` arm
> only needs the **four** chunks of its current k-tile in the B slots, not the whole 8-chunk super-block. Halving
> the slots (8 × 128 × 48 = 49 152 B → 4 × 128 × 48 = 24 576 B) brings the block's smem from **73 728 B to
> 49 152 B** and the occupancy limit from **1 to 2 blocks/SM**: `attn_q` cycles **603 669** against master's
> 717 718 (**−15.9 %**), issue-active **24.29 %** (was 18.95 %), `pp2048`
> **20 738 → 22 536 tok/s = 1.0867×** (5 alternating rounds, two binaries), bit-identical.
> **Date**: 2026-12-16. **Box**: `dgxspark`, default configuration, idle.

## 1. What changed

- `constexpr int NSLOT = (Q80 && KDR == 4) ? 4 : 8;` — the `Q80` `KDR = 4` instantiation holds one k-tile's
  chunks; every other instantiation keeps the 8-slot super-block layout.
- The Q80 B staging now runs **every k-tile** (it used to restage only at super-block boundaries), copies
  `WBJ × NSLOT` blocks, and writes chunk `c = kt·KDR + sg` into slot `sg`. The shared-memory (smem) `sds`
  pointer follows `NSLOT`.
- The launcher's smem formula takes the slot count: `KDR = 4` + Q80 = 49 152 B, everything else unchanged.

## 2. Measurements (`attn_q`, same session)

| metric | master | 4-slot |
|---|---:|---:|
| smem per block | 73 728 B | **49 152 B** |
| — of which B slots | 49 152 B | **24 576 B** |
| occupancy limit (shared) | 1 block | **2 blocks** |
| warps active | — | 33.87 % |
| issue active | 18.95 % | **24.29 %** |
| **`Elapsed Cycles`** | **717 718** | **603 669** |
| instructions | 23 808 000 | 23 859 200 |
| wall `pp2048` | **20 738** tok/s | **22 536 = 1.0867×** |

Bit-identical: `cuda_prefill_mmq_parity` green; full CUDA lib suite **664 passed / 0 failed / 21 ignored**.

## 3. Why this works where record 153 failed

Record [153](./153-q80-tile64-negative.md) reached two blocks per streaming multiprocessor (SM) by halving the
**od-row tile**, and lost 1.3 % because each output-row tile re-stages its own A panel (duplicate activation
traffic). This halves the **B slots** instead: the 128-row tile is unchanged, the A panel is read once, and the
extra cost is one more B staging pass per k-tile (instructions +0.2 %). The occupancy doubles — the only lever
that keeps paying in this line.

## 4. What else was tried in the same session

- `MINFER_MMQ_KD=8` (`KDR = 8`, llama's `K_vram = 256`): instructions −14 %, but cycles and wall stayed **within
  noise** (`attn_q` 711 136 vs 717 718, pp2048 20 648 vs 20 894). It was not kept; the current device default
  stays.
- The chunk-loop bound-check removal and the `qat` pointer walk (records
  [168](./168-q80-kd-hoist-negative.md) and #977 notes): both were reverted (ptxas codegen regression).
- A `#pragma unroll` of the chunk loop gave instructions **−11.5 %** but wall **0.9885×** (code bloat /
  scheduling); it was reverted — a second data point that the kernel does not track instruction count linearly.

## 5. State

`pp2048` **22 536 tok/s** against llama's same-session **23 295** → **1.034×** (the campaign started at 2.41×;
after #955 it was 1.47×).

<- [168 · #977: hoisting the chunk-loop bound check regresses ptxas codegen (reverted)](./168-q80-kd-hoist-negative.md) · [Index](./index.md)
