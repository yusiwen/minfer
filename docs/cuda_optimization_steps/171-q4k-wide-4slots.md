# 171 · #993 — the q4_K wide arm at 4 slots + 2 blocks/SM: **forced-wide pp512 +11.9 %**, default path untouched

> **Result**: the q4_K arm of the wide raw kernel (`mmq_raw_wide_nt_kernel<KDR, false>`) was **register-bound at
> 129 registers/thread** (occupancy limit 1 block even before the smem check). With `NSLOT = 4` for every
> `KDR = 4` instantiation and `__launch_bounds__(256, KDR == 4 ? 2 : 1)` the arm reaches **128 registers** and
> **2 blocks/SM**: forced-wide (Qwen2.5-7B Q4_K_M, `pp512`) **2 535 → 2 837 tok/s = 1.119×**.
> The **default q4_K path is unchanged** (NB-BT, 4 120 tok/s) and the q8_0 arm is unchanged (22 565 at `pp2048`).
> **Date**: 2026-12-16. **Box**: `dgxspark`, idle.

## 1. Baseline and the surprise

Forcing the wide q4_K arm (`MINFER_MMQ_RAW_WIDE=1 MINFER_MMQ_RAW_NB=0 MINFER_MMQ_RAW_KD=4`) on the 7B Q4_K_M
model:

| `attn_q`-class launch (q4_K arm, KDR=4) | before |
|---|---:|
| smem | 73 728 B (8 slots) |
| `launch__registers_per_thread` | **129** |
| occupancy limit (registers) | **1 block** ← the real cap |
| occupancy limit (shared mem) | 1 block |
| forced-wide `pp512` | **2 535 tok/s** |

So unlike the q8_0 arm (record [169](./169-q80-b4slots.md), where the register file already allowed 2 blocks),
the q4_K arm needed **both** the shared-memory (smem) halving and a register cap.

## 2. What changed

- `constexpr int NSLOT = (KDR == 4) ? 4 : 8;` — both arms at `KDR = 4` hold only their current k-tile's chunks.
- The q4_K B staging now expands the current k-tile's two **pairs** (chunks `(kt·4 + 0..3)` ↔ super-block
  halves `p0 = (kt & 1)·2`, slots 0..3) instead of the whole 8-chunk super-block. The unpack doubling the
  ticket warned about is there, but the occupancy win outweighs it.
- `__launch_bounds__(256, KDR == 4 ? 2 : 1)` forces ptxas to 128 registers at `KDR = 4`, the register cap that
  was blocking 2 blocks per streaming multiprocessor (SM); `KDR = 8` keeps the old bound.
- The launcher's smem formula takes `slots = 4` for the q4_K `KDR = 4` instantiation too (73 728 → 49 152 B).

## 3. Measurements

| cell | before | after | ratio |
|---|---:|---:|---:|
| 7B Q4_K_M forced-wide `pp512` (KDR=4) | 2 535 | **2 837** | **1.119×** |
| — occupancy (registers / shared) | 1 / 1 block | **2 / 2 blocks** | — |
| — cycles (per launch) | 1 247 839 | **1 143 304** | −8.4 % |
| 7B Q4_K_M **default** `pp512` (NB-BT) | 4 127 | 4 120 | 0.998× (untouched) |
| 0.6B Q8_0 default `pp2048` (q8_0 arm) | 22 536 | 22 565 | 1.001× (untouched) |

Bit-identical: `cuda_prefill_mmq_parity` green; full CUDA lib suite **664 passed / 0 failed / 21 ignored**.

## 4. Verdict against the ticket's bar (#993)

- forced-wide `pp512` ≥ +3 % → **+11.9 %** ✓;
- default unchanged → 4 120 vs 4 127 ✓;
- bit-identical ✓.

**Honest scope**: the wide arm is still **opt-in** (`MINFER_MMQ_RAW_WIDE`, default off) and still **31 % slower**
than the default NB-BT path (2 837 vs 4 120), so this has **no user-visible effect today** — the ticket's premise
held. The value is that the "4-slot/occupancy" idea is now shown to transfer to the other arm of the same kernel
(and that the register cap was the missing piece), which is a prerequisite if the wide arm is ever promoted.

<- [170 · #977 cross-cell check of the 4-slot B layout](./170-q80-b4slots-cross-cell.md) · [Index](./index.md)
