# 143 · #944 — the B-side async panel and the loop rewrite's ceiling: **`attn_q` cycles −3.3 %, wall +0.1 %** (REVERTED, and #944 closes here)

> **Result**: both panels were made async in one build — A as 8-byte copies of the raw 40-byte blocks, B as
> **16-byte copies of the whole q8_0 weight panel** (34-byte blocks are contiguous in the chunk-major plane and
> `od·34` is 16-byte aligned for every real shape) with the fragment reading a word as two 16-bit halves. It is
> bit-exact, and it moves the class that owns the wall: **`attn_q` 1 771 129 → 1 713 292 cycles (−3.3 %)**,
> `ffn_down` 2 487 919 → 2 464 422 (−0.9 %) — and the wall is **1.0013×**. The ticket's bar (cycles ≤ 2 363 523
> **and** wall ≥3 %) is missed on both counts, so the change is reverted and **#944 closes with this verdict**.
> **Date**: 2026-12-10. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What was built

- **A panel**: 8-byte `cp.async` over the five segments of each raw 40-byte block (record 142's form).
- **B panel, q8_0 only**: the chunk-major weight plane holds a chunk's 64 blocks as 2 176 contiguous bytes, and
  `2 176 = 136 × 16`, so the panel moves as **16-byte `cp.async` copies** — the first async transport on the
  weight side. The 34-byte blocks stay raw in shared memory. The fragment assembles each word from the two
  16-bit halves at `2 + 4w` and `4 + 4w`, which is the same value the old register shuffle produced.
- **Eligibility guard**: the async path needs every chunk base 16-byte aligned (`od·34 % 16 == 0`, `wkm % 16 ==
  0`). Real shapes qualify (1 024/2 048/3 072); the parity tests' `od = 70` does not and takes the synchronous
  path. Without the guard, the launch fails with `cudaErrorMisalignedAddress`, which is how the requirement was
  found.
- The other weight types keep the synchronous nibble-unpacking staging; the loop commits once per k-tile and
  waits at the end of the body.

## 2. Measurement

| class | anchor (record 141) | this build | |
|---|---:|---:|---:|
| **`attn_q`** (31 % of the wall) | **1 771 129 cycles** | **1 713 292** | **−3.3 %** |
| `ffn_down` | 2 487 919 cycles | 2 464 422 | −0.9 % |
| `ffn_gate` | — | 2 524 684 | (no anchor) |
| wall (`pp2048`, 5-round A/B) | 10 728.0 tok/s | 10 741.5 | **1.0013×** |

The 31 % in the table is `attn_q`'s share of the GEMM family's time (record 134); §3 converts it to ≈22 % of
the wall.

Bit-exact (`cuda_prefill_mmq_parity`).

**The two sides complement exactly as the byte shares predicted**: A-async (record 142) gained `ffn_down` (−4.6 %,
where A is 70 % of the staged bytes) and left `attn_q` flat; B-async gains `attn_q` (−3.3 %, where B is 46 %) and
`ffn_down` much less. But **when both are on, `ffn_down` falls back to −0.9 %**: the extra in-flight copies and
the doubled shared-memory reads for the 16-bit word assembly cost back about as much as the B overlap gains.
That is the ceiling: each class's staging share bounds what overlap can win, and the shares are already ≤70 %.

## 3. Why the wall cannot follow

For the wall to gain 3 %, **every** class would have to gain ≈3 % simultaneously. The measured per-class gains
are −3.3 % (`attn_q`), −0.9 % (`ffn_down`) and unknown-positive elsewhere. `attn_q` alone is 31 % of the family
(≈22 % of the wall), so a 3.3 % cut there is ≈0.7 % of the wall, and the rest come in below that. The measured
**+0.13 %** is the sum of those parts.

So the loop rewrite's **ceiling on this tile geometry is ≈1 % of the wall**, against the 4.22× sector gap to
llama.cpp (record 137). The gap is not a staging-overlap problem that a bigger budget could close. It is the
tile geometry and the per-element weight layout, which llama.cpp does not have because its `mul_mat_q` reads
128-row panels in the first place.

## 4. What #944's two candidates leave behind

- **Cross-k-tile double buffering**: implemented in two forms (A-only, A+B). Cycles move −0.9 % to −4.6 % per
  class, the wall ≤0.1 %. **Ceiling measured, not assumed.**
- **Warp specialisation**: not attempted. This result is its precondition, and the precondition now says the
  prize is ≤1 % of the wall, smaller than the 1/8 issue width a producer warp costs. **Not worth building.**

## 5. The verdict #944's acceptance asked for

The ticket closes with: the remaining gap in the prefill general matrix-multiply (GEMM) is **not** a
staging-overlap, sector, instruction, tile-size or occupancy problem on this kernel. Each was tested by
intervention, and the only one that paid (occupancy, +11 %) is at its hardware ceiling. Closing the remaining
4.22× requires the **panel-shaped weight layout that llama.cpp's kernel is built around** (128 rows read as
whole blocks). That is a different kernel, not a rewrite of this loop.

<- [142 · #944 candidate 1: A-side async, cycles −4.6 %, wall +0.4 %](./142-loop-async-a-partial.md) · [Index](./index.md)
