# 173 · #977 lever A — the 16-byte-aligned activation payload: **−11.9 % instructions, issue rate −2.5 pp, wall 0.980×** (reverted)

> **Result**: the a48 activation block (48 B: `d` f16 @0, payload **16-byte aligned at +16**) let the Q80 A
> staging use **4 × `uint4`** loads and stores per thread per k-tile instead of **16 × 4-byte** word pairs — the
> kernel's instruction count fell **23 967 744 → 21 114 880 (−11.9 %)**, exactly the direction record
> [172](./172-q80-last-3pct-analysis.md) predicted — and the wall went **down**: issue-active **22.14 % →
> 19.62 %**, cycles **598 605 → 634 620 (+6.0 %)**, `pp2048` **22 443 → 21 996 tok/s = 0.9801×**. Bit-identical;
> reverted.
> **Date**: 2026-12-16. **Box**: `dgxspark`, default configuration, idle.

## 1. What was built

- `quantize_q8_0_a48` (48-byte activation block, payload at +16, zeros in the gap) + launcher + FFI;
  `MmqCache.a48` flag; `mmq_quantize_native(..., a48)`; the panel arm requests it.
- `mmq_raw.cu`: `ASTR = Q80 ? 48 : 40`; the Q80 qs staging becomes per k-tile `KDR` × `uint4` loads
  (`q8x + (tok·nb32 + c)·48 + 16 + h·16`, h = threadIdx.x & 1) and `KDR` × `uint4` swizzled stores to `qa8`.
- The K-quant arms keep the 40-byte word staging.

## 2. Measurements (`attn_q`, same session)

| metric | master (4-slot) | a48 |
|---|---:|---:|
| instructions | **23 967 744** | **21 114 880 (−11.9 %)** |
| issue active | 22.14 % | **19.62 %** |
| cycles | 598 605 | **634 620 (+6.0 %)** |
| occupancy (reg / shared) | 2 / 2 blocks | 2 / 2 blocks |
| registers | 128 | 128 |
| long-scoreboard stall | 32.01 % | 31.75 % |
| short-scoreboard stall | 4.64 % | **5.77 %** |
| wait stall | 6.02 % | 4.65 % |
| shared-store wavefronts | 1 508 696 | 1 518 535 |

**Wall** (5 alternating rounds, two binaries): **22 443 → 21 996 tok/s = 0.9801×**.

## 3. Why the instruction cut lost

The instruction count is what record 172 identified as the gap, but the **issue efficiency** fell with it: the
staging's memory-level parallelism went from **16 independent 4-byte loads** per thread per k-tile to **4
`uint4` loads**, and the 16-byte smem-store pattern kept the same wavefront count (1.51 M). The result is the
mirror image of record 168 (unroll: instructions −11.5 %, wall 0.9885×): instruction count alone is **not** a
monotone predictor on this kernel — the scheduling/MLP of the staging loop matters more than its instruction
count.

## 4. Verdict

**Reverted.** Lever A as specified (bigger aligned block, fewer wider ops) trades instruction count for memory
latency and loses. The remaining options for the last 3 % — if any — would need to keep the staging's MLP
(e.g. split-phase many small loads) while cutting its *address arithmetic* only (lever B: pre-swizzled A prepass,
where the staging is a pure bulk copy). Neither is attempted here.

<- [172 · #977: the last ~3 % — same issue rate, 16 % more instructions](./172-q80-last-3pct-analysis.md) · [Index](./index.md)
