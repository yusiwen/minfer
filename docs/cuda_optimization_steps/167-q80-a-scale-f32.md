# 167 · #977 — pre-converting the A scale to f32 in the staging: **−4.1 % instructions, wall +1.4 %**, bit-identical

> **Result**: the wide kernel's staging now writes the A scale as **f32** for the `Q80` arm (converting the f16
> once per (token, chunk) in the staging instead of per g per chunk in the inner loop): `attn_q` instructions
> **24 829 952 → 23 808 000 (−4.1 %)**, cycles **720 596 → 706 287 (−2.0 %)**, `pp2048`
> **20 286 → 20 565 tok/s = 1.0137×** (5 alternating rounds, two binaries), bit-identical.
> **Date**: 2026-12-15. **Box**: `dgxspark`, default configuration, idle.

## 1. What changed

- `src/cuda/kernels/mmq_raw.cu`, the `Q80` A-scale staging: the packed `(d f16 | ssum i16)` word is replaced by
  the **f32 bits of `h2f(d)`** for `Q80` (the K-quant arms keep the packed f16|i16 layout — they need the sum).
- The inner chunk loop for `Q80` reads `__uint_as_float(pk2.x/y)` directly: **no `h2f`, no shift/mask** — the
  16 `HADD2` per chunk per warp that record [166](./166-q80-instruction-attribution.md) counted are gone.
- The shared-memory (smem) layout (`KDR` × 128 × 8 B, one `LDS.64` for a token pair) is unchanged; the conversion
  now runs where the scale is loaded, once per (token, chunk) per k-tile.

## 2. Measurements

| metric (`attn_q`) | baseline (master) | this change | delta |
|---|---:|---:|---:|
| instructions | **24 829 952** | **23 808 000** | **−4.1 %** |
| fma pipe | 11 458 560 | 10 442 752 | −8.9 % (the HADD2s) |
| alu pipe | 9 121 792 | 9 115 648 | — |
| lsu pipe | 2 390 016 | 2 390 016 | — |
| cycles | **720 596** | **706 287** | **−2.0 %** |

Wall (5 alternating rounds, two binaries, same session): **20 286 → 20 565 tok/s = 1.0137×**.

Bit-identical: `cuda_prefill_mmq_parity` green; full CUDA lib suite **664 passed / 0 failed / 21 ignored** (35.9 s).

## 3. Reading

The instruction reduction (−1.02 M, close to the 16 HADD2/chunk/warp × 65 536 chunk-iterations = 1.05 M) lands
almost entirely in the fma pipe and buys +1.4 % wall. That is consistent with record 166's finding that the gap
is bookkeeping, and with the fact that the kernel is not throughput-limited on a single pipe: a 4 % instruction
cut is a 2 % cycle cut.

## 4. What remains

The second reduction target of record 166 — the per-chunk swizzle/loop arithmetic (IMAD +1.39 M, LOP3 +1.22 M,
IADD3, ISETP) — is still open. It is the larger of the two.

<- [166 · #977: the 1.15× gap is +4.2 M non-rescale instructions](./166-q80-instruction-attribution.md) · [Index](./index.md)
