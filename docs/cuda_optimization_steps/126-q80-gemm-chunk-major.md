# 126 · #871 step 4 — the chunk-major q8_0 weight plane: −10.9% sectors, +4.4% wall (LANDED, opt-in)

> **Result**: a q8_0 weight registered in **chunk-major** order — the blocks of one 32-k chunk for
> every row laid out contiguously — makes the prefill GEMM's B staging read each chunk as **one
> coalesced run** instead of 64 blocks at a `nb·34`-byte stride. Measured: global-load sectors per
> launch **−10.9%** on every class, and the `pp2048` wall **8 758.6 → 9 139.9 tok/s (1.0435×)** over
> three alternating rounds, and **8 797.2 → 9 264.1 tok/s (1.0531x)** on a quiet box after the
> co-tenant was stopped (§3.5), with the GEMM family total −3.0%). Bit-identical (a parity arm compares
> the two orders bit for bit, and 65/65 model dump files match with the flag on). Landed **opt-in**
> (`MINFER_MMQ_Q80_KMAJOR=1`) because the plane costs **+100% of the q8_0 weight bytes**.
> **Date**: 2026-12-01. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0).

## 1. Why chunk-major, from the measured sector counts

Record 123 put the Q8_0 GEMM at 4.07-5.44× llama's per-shape µs/GMAC; record 125 showed that the
*aligned payload plane* does not help and diagnosed why. The decisive counters (record 125 §3,
re-measured here for `ffn_down`) are:

| | minfer | llama | |
|---|---:|---:|---|
| tensor (mma) instructions | 1 572 864 | 1 572 864 | **identical** — the math is the same |
| total instructions | 64.2 M | 28.9 M | 2.22× |
| LSU instructions | 15.5 M | 4.6 M | 3.37× |
| **global-load sectors** | **22.0 M** | **7.3 M** | **3.03×** |

Ideal traffic for that launch (weights 3.3 MB × 32 token-tiles + A 7.9 MB × 16 od-tiles ≈ 231 MB)
is 7.2 M sectors, which is exactly what llama reads (7.3 M). Ours reads **3× that**. The cause is the
*read pattern*: for one 32-k chunk, the blocks of the 64 rows sit `nb·34` bytes apart, so each row's
34 bytes costs 2 sectors and the 64 rows cost ~128 sectors per chunk even though the *bytes* are only
2 176.

**Chunk-major fixes the pattern without changing the bytes or the instructions**: with
`W'[c][j] = block(j, c)`, a chunk's 2 176 bytes are contiguous → ~68 sectors (2 176/32) instead of
~128. It needs no padding (unlike the 48-byte idea, which would add 41% of bytes), no second stream
(unlike the p32 plane) and no extra instructions.

## 2. Implementation

- `CudaState::register_weight_q80_kmajor(name, data, od, id)` builds the plane at load (a pure
  permutation of the 34-byte blocks) behind the `plane_budget_ok` cost gate, and records
  `raw ptr → plane ptr`. The raw registration stays for every other consumer (decode MMVQ, f16
  fallback, key-value (KV) store).
- `mmq_stage_b`'s `TYPE == 0` branch takes a third pointer. When the plane exists, the block address
  is `plane + (c·od + j)·34`; otherwise it is the old `W + j·(nb32·34) + c·34`. **The loads are
  unchanged** (two 2-byte halves + or), so the change is purely in which addresses the staging
  touches.
- The dispatch passes the plane for `type_id == 0`. `MINFER_MMQ_Q80_KMAJOR=1` turns the registration
  on; it is off by default because the plane doubles the q8_0 weight footprint.

## 3. Measurements

**Sectors** (ncu, layer 0, per launch): −10.9% on every class — e.g. `attn_q` 24 117 248 → 21 495 808,
`ffn_down` 36 175 872 → 32 243 712.

**Wall** (`bench -p 2048 -n 8 -r 3`, f16 cache, three alternating rounds, medians):

| | base | chunk-major | |
|---|---:|---:|---|
| `pp2048` | 8 758.6 tok/s | **9 139.9 tok/s** | **1.0435×** |

**Bit identity**: the MMQ parity gate gains an arm that registers the same bytes in both orders and
asserts that the outputs agree bit for bit (green). The model dump comparison on Qwen3-0.6B Q8_0 is
65/65 files identical with the flag on.

**Per-launch ncu A/B was abandoned as noise**: a co-tenant (`sglang::scheduler`, 46 GB) held the GPU
during those runs, and single-launch medians moved ±30% between identical shapes (`attn_k` and
`attn_v` are the same shape and read −4.3% / +31.8% in the same pass). The wall number is the robust
one: it sums 28 layers × 7 GEMMs and was taken as alternating rounds.

## 3.5 Quiet-box re-measurement (the co-tenant stopped)

Re-run with the GPU idle (0% utilisation, no compute apps, same binary, flag off vs on):

| | flag off | flag on | |
|---|---:|---:|---|
| `pp2048` f16 wall, 3 alternating rounds | 8 797.2 tok/s | **9 264.1 tok/s** | **1.0531×** (ranges 8 710-8 902 vs 9 223-9 335, no overlap) |
| `mmq_nt_kernel` family total (nsys, 10 passes × 193 launches) | 1 744.6 ms | 1 692.7 ms | **−3.0%** |
| `mmq_nt_kernel` per-launch median | 844.7 µs | 826.0 µs | −2.2% |
| all-kernel GPU total | 2 290.5 ms | 2 235.2 ms | −2.4% |
| global-load sectors / launch | 24.1 M (`attn_q`) | 21.5 M | **−10.9%** |

So the loaded-box reading (+4.35%) was a lower bound: on a quiet device the same change reads **+5.3%
wall** with the GEMM family at **−3.0%**. The gap between −3% on the family and +5.3% on the wall is
the host-gap denominator. With every kernel faster, the same host-side gaps take a larger share of the
wall, so the wall case is the honest one to quote for a prefill user.

## 4. What is left, now with a mechanism

The sector arithmetic says the remaining traffic is the **A side**: 64 tokens × 40 bytes (the pad40
q8_0 activation scratch) = 128 sectors per chunk, against 68 for the now-contiguous B side. The A
scratch is *ours*, produced by our own quantize kernel, so a **chunk-major A layout** would put a
chunk's 64 token blocks contiguously (~80 sectors at 40 B/row) and take another ~15-20% of the total.
That is the next increment: the same idea applied to the operand we control.

The `ffn_down` bar (1 600 → ≤ 730 µs) is still not met. At +4.4% wall this step moves it to
~1 533 µs (1 600 / 1.0435) of a needed 730, so the structural gap (llama's 2.22× fewer total
instructions, 3.03× fewer global-load sectors) remains the bigger half.

<- [125 · #871 step 3: the aligned p32 payload plane](./125-q80-gemm-p32-plane.md) · [Index](./index.md)
