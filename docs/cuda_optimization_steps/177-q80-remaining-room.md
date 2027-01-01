# 177 · #977 — what is left: the GEMM is at parity in instructions and 1.9 % behind in cycles; the rest is stalls

> **Result**: after record [174](./174-q80-a-swz-prepass.md) the panel kernel runs **20 234 240 instructions**
> for `attn_q` against llama's **20 615 168** (we are 1.8 % *fewer*) and **562 887 cycles** against 552 276
> (+1.9 %). The residual is **issue efficiency**: 20.97 % active against llama's 22.6 %. The stall profile shows
> where: **long-scoreboard 39.4 % vs 23.5 %** and **barrier 10.7 % vs 3.5 %**. The rescale — 62 % of our
> instructions — is at its scalar minimum (I2FP + FMUL + FFMA per element, no reuse of the products, and sm_121
> has no packed FP32: `fma.rn.f32x2` lowers to two scalar FFMAs). The staging band is down to 11.8 % of the
> kernel (record 172: 24.1 %). `KDR = 8` (fewer barriers) loses to 2 blocks/SM: 22 053 vs 24 495 tok/s.
> **Date**: 2026-12-16. **Box**: `dgxspark`, llama.cpp build `ca3d5a3e1`.

## 1. Same-cell state (`attn_q`, 0.6B Q8_0)

| metric | ours (panel, pre-swizzled) | llama | ratio |
|---|---:|---:|---:|
| instructions | **20 234 240** | 20 615 168 | **0.982×** |
| `Elapsed Cycles` | 562 887 | 552 276 | 1.019× |
| issue active | 20.97 % | 22.6 % | 0.93× |
| warps / SM | 15.5 (2 blocks) | 9.0 (1 block) | — |
| registers | 128 | 255 | — |

The wall is already **0.962×** (record 174). The layer's other kernels are ahead of llama's even where this one
is 2 % behind in cycles.

## 2. Where the remaining cycles are (stall shares, per warp active)

| stall | ours | llama |
|---|---:|---:|
| **long scoreboard** (global-load latency) | **39.40 %** | 23.53 % |
| **barrier** | **10.71 %** | 3.49 % |
| mio throttle | 5.23 % | 2.66 % |
| wait | 5.14 % | 8.91 % |
| math pipe throttle | 4.99 % | 5.62 % |
| not selected | 4.01 % | 3.52 % |
| short scoreboard | 2.17 % | 4.73 % |
| dispatch stall | 2.19 % | 1.97 % |

## 3. Instruction structure (what could still be cut)

| band | × instrs | total | share |
|---|---:|---:|---:|
| per chunk per warp (65 536) | **248** | 16 252 928 | **80.3 %** |
| per k-tile staging (14 336) | **167** | 2 394 112 | 11.8 % |
| prologue (2 048) | 415 | 849 920 | 4.2 % |
| others | | 737 280 | 3.6 % |

- The per-chunk 248: **192 rescale** (I2FP 64, FMUL 64, FFMA 64, identical in llama), 16 IMMA, 12 LDS,
  9 LDSM, and ~19 control. The rescale needs three scalar ops per element (`sum += da·dsv·clow`): the product
  `da·dsv` has no reuse across the 64 elements, because both factors change per element. sm_121 offers **no packed
  FP32**: a probe with `fma.rn.f32x2` compiles, but ptxas emits two scalar `FFMA`s.
- The staging band fell from **403 instructions (24.1 %)** in record 172 to **167 (11.8 %)**. The remaining
  part is the B-slot copy (2 × 2 `uint4` per thread per k-tile), the `sds` weight-scale loop, and control.

## 4. Candidate levers and why they are blocked

| lever | why it is blocked |
|---|---|
| double-buffer the staging (to cut long-scoreboard + barrier) | the A copy + B slots are already 49 152 B at 2 blocks/SM; double-buffering pushes smem past the half-cap → 1 block/SM |
| `KDR = 8` (half the k-tiles → half the barriers) | 98 304 B smem → 1 block/SM: measured **22 053 vs 24 495 tok/s** today |
| drop the end-of-k-tile `__syncthreads()` | needed by single-buffering (each k-tile overwrites the staging) |
| cut the rescale (62 % of instructions) | scalar minimum; no packed FP32 on sm_121; numerics change otherwise |
| pre-swizzle the **weight** plane (B side) | B staging is 2 `uint4` per thread per k-tile with guards; reordering the (already 48 B/block) plane into the slot order would remove the guards (~2 % of instructions) — small |
| the **prepass** itself | 110 283 cycles / 51.3 µs per `attn_q` launch, vs the old pad36 quantize's 147 977 / 68.9 µs (25 % cheaper than what it replaced); ~9 % of the prefill wall — fusing it into the producer (RMSNorm) is the one larger remaining item, and it is outside the GEMM |

## 5. Verdict

The GEMM kernel is **at parity**: the same instructions per launch (1.8 % fewer than llama), with 1.9 % more
cycles from latency and barrier stalls that the 2-blocks/SM smem budget prevents hiding. Further gains on #977
would come from (a) fusing the activation prepass into its producer or (b) the other kernels of the layer, not
from the GEMM's arithmetic. No lever inside the GEMM kernel is proposed.

<- [176 · #977 lever B portability — not GB10-specific](./176-q80-a-swz-portability.md) · [Index](./index.md)
