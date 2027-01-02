# 124 · #871 step 2 — deeper staging and wider loads: two negative results, and the constraint behind them (CLOSED, no change)

> **Result**: `MMQ_KD` 8 → 16 **cannot launch** — the tile's dynamic shared memory goes 94,208 →
> **188,416 B** against this device's 101,376 B per-block opt-in cap, and even `KD = 9` needs
> 105,984 B. The current config is already at the ceiling. The fallback idea (widen the q8_0 B-staging
> from two 2-byte loads plus a shift/or to one 4-byte load) was then tried and **the parity gate
> rejected it**: a q8_0 block is 34 bytes, so the payload start `blk + 2` is 4-byte aligned only when
> `(j·nb32 + c)` is odd — half the rows are misaligned, and the q8_0 arm read zeros
> (`mmq_w80: max diff 29.696 at 2072 (got 0, want -29.696)`). Reverted; the tree is unchanged and
> `cuda_prefill_mmq_parity`, `cuda_q4_0_prefill_q8_0_gemm_parity` and `cuda_matmul_parity` pass.
> **Conclusion**: both cheap levers are blocked by the 34-byte block layout, and that is the real
> finding — the Q8_0 GEMM can only be vectorized or `cp.async`'d after a **repacked weight layout**.
> **Date**: 2026-11-30. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0).

## 1. Why deeper staging is impossible

`mmq_dynamic_smem_bytes()` is a single formula over `MMQ_BI = 64`, `MMQ_BJ = 64`, `MMQ_WS = 9`,
`MMQ_KD`:

```
(2·KD·BI·WS + 2·KD·BJ·WS + 2·KD·BI + 4·2·KD·BI) · 4 bytes
```

| KD | dynamic smem | fits the 101,376 B opt-in cap |
|---:|---:|---|
| 8 (current) | 94,208 B | yes |
| 9 | 105,984 B | **no** |
| 10 | 117,760 B | no |
| 12 | 141,312 B | no |
| 16 (proposed) | **188,416 B** | **no** |

The comment above `MMQ_KD` already records the reason: 8 chunks per buffer was chosen as the
llama.cpp-`ITER_K`-style depth that still leaves one block per SM affordable, and the campaign measured
it faster than `KD = 4`. There is no room to go deeper at this tile. The only way to buy depth is to
shrink `BI`/`BJ` (less reuse per staged byte) or drop the double buffer (no overlap); both are known
losses from the r38-r41 record.

## 2. Why the load cannot be widened either

The q8_0 B-staging copies one 32-byte payload per (row, 32-k chunk) into an 8-word smem row with four
threads per row; each thread assembles two words, each from two 2-byte loads combined with a shift/or:

```
qb[r*WS + w] = (int)*(u16*)(blk + 2 + 4w) | ((int)*(u16*)(blk + 4 + 4w) << 16);
```

The four payload bytes of a word *are* contiguous, so one 4-byte load looks equivalent — and it is, in
bits. It is not in **alignment**: `blk = W + j·34·nb32 + c·34`, so `blk + 2 ≡ 2·(j·nb32 + c) + 2
(mod 4)`, which is 0 only when `j·nb32 + c` is odd. For a 1 024-wide GEMM (`nb32 = 32`, even) every
even `j` is misaligned. CUDA global loads must be naturally aligned; the misaligned ones returned
garbage and the q8_0 MMQ parity arm read zeros.

The same constraint blocks **`cp.async`** (4-byte granularity, so it cannot start at a 2-byte offset)
and thus the "stage the raw payload without touching it" shortcut, which is otherwise perfect for
q8_0: its payload needs no unpacking at all.

## 3. What that leaves

The 34-byte block is the binding constraint, and it is a *layout* problem, not a kernel-knob problem.
The campaign has the template: the q6_K line solved the same thing with a **repacked, padded stride**
(`q6_stride`: 210 raw → 224 bytes, records 20-28 era), which makes wide loads and aligned staging
possible. For q8_0 the equivalent is a load-time repack to a 36-byte block (or a split
scale-plane/payload-plane layout) and a `bstride` that the kernel already accepts as a parameter:

- A 36-byte block with the current scale-first layout does not align the payload either (`36·x + 2`
  is still 2 mod 4), so the repack should put the **scale last** (32-byte payload first, then the f16
  scale). The payload then starts at `36·x`, which is 4-byte aligned: `uint4` loads and `cp.async`
  are both legal, and the A-side staging style already in the kernel (`mmq_stage_a` uses 4-byte
  loads);
- That is a weight-registration change (one repack pass at load, like the q6_K raw path); the kernel
  gains a `TYPE == 0` raw branch, and the parity gates compare it against the existing reference.

## 4. Candidates ranked for the next step

| option | cost | expected | evidence |
|---|---|---|---|
| **repacked q8_0 (32-byte payload first), `uint4`/`cp.async` staging** | a load-time repack + one kernel branch | attacks the measured L1TEX saturation (`uint4` + `cp.async` instead of 2-byte load pairs) | this record §2-§3; q6_K precedent |
| `KD = 9` with `WS = 8` (no conflict pad) | one-line constants | 96,768 B fits, but trades bank-conflict padding for one chunk of depth | §1 arithmetic; unpadded strides measured 2.9× worse in record 121 |
| smaller `BI`/`BJ` with more buffers | constant change | less reuse per staged byte; r24/P5-neg already measured wider tiles worse at 1 block/SM | records 11/49 |
| stream-K (llama's split) | new kernel path + fixup | llama's long-K advantage (45.6 vs our 248 µs/GMAC on `ffn_down`) | record 123 |

<- [123 · the Q8_0 prefill GEMM per shape](./123-q80-gemm-decomposition.md) · [Index](./index.md)
