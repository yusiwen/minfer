# 135 · #882 phase 2c — a 128-token block (`BI=128`): correct, **39% slower** (REVERTED)

> **Result**: the q8_0/native kernel's token tile was doubled to 128 tokens per block (four warps in the
> token direction, 512 threads) to halve the number of `bx` panels that re-read the same weight slice —
> the remaining redundancy record 134's census pointed at. It is **bit-exact** and **0.61× the wall**:
> 10 806.8 → 6 642.4 tok/s over a clean 5-round A/B on two binaries. Reverted and recorded.
> **Date**: 2026-12-04. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. The hypothesis and the change

Record 134: the wide shapes (`ffn_gate`/`ffn_up` at `od=3072`, `attn_q` at `od=2048`) carry 78% of the
family's time. With 48 and 32 `bx` blocks, every one of them re-reads its weight panel. Doubling the
token tile should halve that re-read count while keeping threads per streaming multiprocessor (SM) at
1 024 (2 × 512 instead of 4 × 256).

Implemented: `MMQ_BIN = 128` (kept separate from `MMQ_BI = 64`, which the raw K-quant kernels still use);
`MMQ_NTHREADS = 512`; the warp mapping re-split as `wm = warp & 3` (row quarter) / `wn = warp >> 2` (token
half); a `r >= MMQ_BJ` guard in the q8_0 B staging, because 512 threads cover 128 rows while the tile has
64; and the launcher's block size taken from the constant.

## 2. Measurement (two binaries, 5 alternating rounds, medians)

| build | `pp2048` tok/s |
|---|---:|
| `BI=64` (baseline) | **10 806.8** (10 689.4 / 10 784.8 / 10 806.8 / 10 873.5 / 10 897.3) |
| `BI=128` | 6 642.4 (6 357.8 / 6 584.0 / 6 642.4 / 6 644.6 / 6 673.1) |
| ratio | **0.6147×** |

## 3. Why it lost (measured, not guessed)

`ncu` on the new binary, same launch index:

| metric | value | reading |
|---|---:|---|
| block size | 512 | as designed |
| registers per thread | 62 | **no spill**, so not a register-capacity failure |
| dynamic shared memory | 37.89 KB | two blocks/SM fit |
| theoretical occupancy | 66.67% | **the same** as four 256-thread blocks (32 of 48 warps) |
| global-load sectors (the profiled launch) | 30.67 M | **3× the `BI=64` figure for the same class** |

So the loss is neither occupancy nor spilling: **the traffic went the wrong way.** The A panel per block
doubles with the tile (tokens × K), and for the long-K classes that panel is the larger term. `ffn_down`
reads `128 × 3 072/32 × 40 B = 491 KB` of A per block against `64 × 96 × 34 B = 209 KB` of B. Halving the
`bx` count halves the B re-reads, but the A bytes per block already dominate, and the sector count shows
the net effect is worse.

**The lesson**: the redundancy hypothesis was right about *where* the bytes are, but wrong about *which*
side pays. For these shapes the activation panel, not the weight panel, is the term a bigger tile inflates.

## 4. What is left (and whether it is worth it)

- **Cluster multicast** (sm_90+ thread-block clusters sharing one B tile via `cluster.map_shared_rank`)
  is the only remaining idea that *shares* instead of *growing*, so it does not repeat this mistake. It
  needs `cudaLaunchKernelEx` in the executor and a cluster-aware staging, and its ceiling is bounded by
  the B fraction of the bytes (≈30% for the long-K classes).
- Anything that reduces the **A** bytes per block is the same mechanism from the other side and is
  equally a cluster-sized change: a narrower K staging plane, or re-using A across `bx` blocks (the mirror
  of multicast, sharing A across the row of blocks).

Both are cluster-sized changes with a bounded ceiling, while the campaign's measured gains so far
(+26.4 %: ≈13 % from the layout planes of records 126/127 and ≈12 % from the occupancy of records
129–131) came from layout and occupancy. **Recommendation: pause the general
matrix-multiply (GEMM) micro-optimization here** and spend the next effort on the open tracker items with
known payoff (#849's key-value (KV) default decision, #856's Metal correctness bug). Return to cluster
multicast only if the prefill GEMM becomes the priority again.

<- [134 · #882: the census and the attribution](./134-prefill-geMM-attribution.md) · [Index](./index.md)
