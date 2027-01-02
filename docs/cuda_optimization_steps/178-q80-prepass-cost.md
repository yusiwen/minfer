# 178 · #977 follow-up — the activation prepass costs **≈12 ms per prefill (14 %)**, 4 launches per layer

> **Result**: summing every `quantize_q8_0_a_swz` launch of one `pp2048` prefill (0.6B Q8_0, 3 profiled passes,
> `gpu__time_duration.sum`): **36.18 ms / 3 = 12.06 ms per pass** against a `pp2048` wall of **84.6 ms**
> (24 216 tok/s) → the prepass is **14.3 %** of the prefill. Per launch it is 54 µs (`id = 1024`, grid 256),
> 135 µs (`id = 2048`, grid 512), 197 µs (`id = 3072`, grid 768); **4 launches per layer** (the fused QKV /
> FFN consumption pattern: 256, 512, 256, 768). It is memory-bound on the **f32 activation read**
> (4 bytes/value in, 1 byte/value out plus the 16-byte swizzled write).
> **Date**: 2026-12-16. **Box**: `dgxspark`, idle.

## 1. Measurements

| grid (blocks) | `id` | launches (3 passes) | mean µs | total ms |
|---:|---:|---:|---:|---:|
| 256 | 1 024 | 165 | 53.9 | 8.90 |
| 512 | 2 048 | 84 | 135.1 | 11.35 |
| 768 | 3 072 | 81 | 196.7 | 15.93 |
| **all** | | **330** | 109.6 | **36.18** |

Sequence per layer: `256, 512, 256, 768` (q/k/v & gate/up share an `id = 1024` input; `attn_o` is `id = 2048`;
`down` is `id = 3072`).

The 330 launches over 3 passes are 110 per pass, two short of 4 × 28: the last layer's FFN runs on the single
output row (the G3 tail reduction), so its pre-FFN RMSNorm and SwiGLU prepasses fall below the producers'
`n >= 16` token-row gate.

Per pass: **12.06 ms** of a **84.6 ms** `pp2048` wall → **14.3 %**.

## 2. Why it costs that much

- The kernel reads the f32 activations (4 B per value) and writes the swizzled q8 payload (1 B) plus the f32
  scales (4 B per 32 values), so the input is 4× the output.
- It runs **once per (token, chunk)** per consuming matmul. The norm/attention/swiglu producer has already
  written the f32 tensor to memory, the prepass reads it back, and the GEMM then reads the q8 plane.
- So the f32 activation is written and read **for the quantization alone**. The fusion opportunity is to have the
  producer write the swizzled q8 plane directly.

## 3. Fusion sketch (for the follow-up ticket)

- Producers: the RMSNorm (for q/k/v/gate/up inputs), attention output (`attn_o` input), and SwiGLU output (`down`
  input). The decode path already has fused `rms_norm_quant_*` / `swiglu_quant_*` kernels, so the pattern exists;
  the prefill path needs the swizzled q8×32 + f32-scale output of `quantize_q8_0_a_swz`.
- Expected: removes the producer's f32 write, the prepass's f32 read, and one kernel launch per matmul. The
  prepass's 12.06 ms is the upper bound of the gain; the fused producer's extra work is the lower bound.
- Risks: the producers are shared by other consumers (the f32 tensor may be needed elsewhere, e.g. decode reuse
  and residual paths); a fused output adds a second output to the producer.

<- [177 · #977: what is left — GEMM at parity in instructions](./177-q80-remaining-room.md) · [Index](./index.md) · [179 · #1002: the prepass fuses into RMSNorm/SwiGLU](./179-q80-a-fuse-producers.md) ->
