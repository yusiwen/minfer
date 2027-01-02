# 164 · #977 P2 — the raw 34-byte weight blocks in the panel arm: **0.941×**, L1 sector requests 3.4× (reverted)

> **Result**: teaching the panel arm to read the **raw 34-byte chunk-major GGUF plane** (the loader's
> `q80_kmajor` plane, payload at offset 2, two `u16` per word — llama's `get_int_b2` shape) is bit-identical and
> **slower**: `pp2048` **20 285 → 19 080 tok/s = 0.9406×** (5 alternating rounds, same binary), `attn_q` L1 sector
> requests **6 160 384 → 20 840 448 (3.4×)**, cycles **720 596 → 817 478 (+13 %)**, L2 reads −7 %.
> Reverted. P2's gate (L2 ≤ 3.2 M, wall ≥ +3 %) is not met by this variant.
> **Date**: 2026-12-15. **Box**: `dgxspark`, default configuration, idle.

## 1. What was built

- `mmq_raw_wide_nt_kernel` gained a `wraw` argument. When `wpad == nullptr`, the `Q80` B staging reads the raw
  34-byte block (`(c*od + j)*34`, payload at +2) as **two `u16` loads per 32-bit word** (16 per block), and
  reads its scale from offset 0.
- The dispatch falls back to the raw plane when the padded plane is not registered
  (`MINFER_MMQ_Q80_PAD48=0`; the loader then registers the 34-byte chunk-major plane).
- Bit-identical: the 40-token greedy text matches the padded arm's.

## 2. Measurements

| `attn_q` | padded panel (P1, current default) | raw-34 panel |
|---|---:|---:|
| L1 load requests | 393 216 | (inflation) |
| **L1 sectors** | **6 160 384** | **20 840 448** |
| L2 read sectors | 4 371 024 | 4 063 482 |
| instructions | 24 829 952 | 25 903 104 |
| `Elapsed Cycles` | **720 596** | **817 478** |

**Wall** (5 alternating rounds, same binary, `MINFER_MMQ_Q80_PAD48` toggled): padded **20 285** tok/s, raw **19 080**
= **0.9406×**.

## 3. Why it loses

- The 32-byte payload of a 34-byte block is **2-byte aligned**, so every 32-bit word costs **two `u16` loads**
  (`get_int_b2`). The L1 sector-request counter counts each load, which gives 3.4× the requests for 1.4× fewer
  bytes. Cycles rise 13 % even though the L2 reads fall 7 %.
- The padded plane's **16-byte copies** (2 per block) remain the cheapest way to move the same payload into the
  `ldmatrix` slots. The plane's 48 bytes are not "waste"; they are the price of the aligned copy.
- This repeats records [147](./147-q80-raw-arm-geometry.md) and [157](./157-q80-raw-arm-read.md) with a different
  structure each time: the raw 34-byte block loses to an aligned plane in this kernel family.

## 4. State of P2 / #977

**None** of the variants tried met the P2 gate (L2 ≤ 3.2 M, wall ≥ +3 %): the raw 34-byte reads lose (record 157,
this one), the padded plane stays, and the earlier trials (records 153–155) showed the tile levers flat. What
remains untried is the **schedule** — the `K_vram = 256` tiling that record 160 places in P2, and P3's stream-K
(llama's `mul_mat_q` shape). On the weight side, what remains untried is a **smaller aligned plane** (40 B with
8-byte copies, 36 B with 4-byte copies); it trades bytes for copy instructions exactly as the raw read does,
only less extremely.

<- [163 · #977 P2 pre-step: the q8_0 prefill quantized its activation twice per GEMM](./163-q80-single-a-quantize.md) · [Index](./index.md)
