# 175 · #977 lever B — scope confirmation: the pre-swizzle prepass is **q8_0 panel-arm only**; other arms/shapes verified

> **Result**: the record [174](./174-q80-a-swz-prepass.md) change touches only the `Q80` wide instantiation
> (`if constexpr (Q80)` A staging + the panel-arm quantize). Its scope was re-verified: **parity green at
> `KDR = 4` and `KDR = 8`**; Qwen2.5-7B **Q8_0** `pp512` **3 006 → 3 403 tok/s (+13 %)**; Qwen2.5-7B **Q4_K_M**
> unchanged (4 100 ↔ 4 100); the panel-off native q8_0 path unchanged (10 629 → 10 720, noise); decode `tg128`
> unchanged (190.1 → 190.8).
> **Date**: 2026-12-16. **Box**: `dgxspark`, idle.

## 1. What the change can reach — and what it cannot

| code path | uses the new staging? | verified |
|---|---|---|
| q8_0 panel arm (`type_id == 0`, pad48 plane, `(id/32) % 8 == 0`, `KDR = 4`) | **yes** | record 174 (0.6B) + 7B Q8_0 below |
| q8_0 panel arm at `KDR = 8` (`MINFER_MMQ_KD=8`) | **yes** | parity green (copy loop is `KDR/4` iterations) |
| q8_0 **native** path (panel off, `id % 256 != 0`, no pad48 plane) | no (pad40 word staging) | panel-off measurement below |
| q4_K/q6_K **wide raw** arm (`Q80 = false`) | no (pad40 word staging, untouched) | record 171 unchanged |
| q4_K/q6_K **NB-BT** default path | no (its own `quantize_q8_0_pad40_t` prepass already) | record 164/171 measurements |
| decode (`mmvq`), attention, f16 GEMMs | no | `tg128` below |

## 2. Measurements

| cell | before | after | notes |
|---|---:|---:|---|
| 0.6B Q8_0 `pp256` / `pp512` / `pp1024` / `pp2048` | 14 150 / 21 354 / 24 084 / 22 361 | **15 597 / 23 615 / 25 662 / 24 216** | record 174, +6.6 % … +10.6 % |
| **7B Q8_0 `pp512`** | **3 006** | **3 403** | **+13.2 %** (2 alternating rounds) |
| 7B Q4_K_M `pp512` | 4 100 | 4 100 | K-quant arms untouched |
| 0.6B Q8_0 `pp512` panel-off | 10 629 | 10 720 | native path, within noise |
| 0.6B Q8_0 decode `tg128` | 190.1 | 190.8 | within noise |

Parity: `cuda_prefill_mmq_parity` is green at both `KDR = 4` and `KDR = 8`.

## 3. Is there value in extending the idea to other arms?

| arm / path | already has a pre-transposed A? | value of extending |
|---|---|---|
| q4_K/q6_K **NB-BT** (default q4_K prefill) | **yes** — `quantize_q8_0_pad40_t` is exactly this idea (llama's `quantize_mmq_q8_1` layout), staged via bulk copies | **none** — this is where the idea came from |
| q4_K/q6_K **raw wide** arm (`MINFER_MMQ_RAW_WIDE`) | no | low — the arm is **opt-in** and 31 % slower than NB-BT at the 7B cell (record 171: 2 837 vs 4 120) |
| q8_0 **native** path (`mmq_nt_kernel`) | no (pad40 word staging, `TYPE` templates) | possible but narrow: only shapes where `(id/32) % 8 != 0` (e.g. hidden 896, 1536) or panel off; would need a new pre-swizzled layout for that kernel's smem |
| other quant types (q4_0/q4_1/q5_0/q5_1…) | no (same native kernel) | a larger change for the same reason; no q8_0-panel-equivalent structure exists there |
| **B side** (weights) | the weight plane is already chunk-major; the B staging is 2 `uint4` iterations per k-tile | **none** — the B staging is not the cost (its share of the staging block is ~10 %) |

**Conclusion**: the lever is home in the q8_0 panel arm (done). The default q4_K path already has the same idea in
its prepass. The remaining arms are opt-in, or a different kernel where the change is bigger and the expected gain
smaller. No follow-up ticket is proposed from this scope check.

<- [174 · #977 lever B: pre-swizzled activation prepass](./174-q80-a-swz-prepass.md) · [Index](./index.md)
