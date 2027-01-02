# 125 · #871 step 3 — the aligned p32 payload plane in the prefill GEMM: implemented, measured, rejected (CLOSED, no change)

> **Result**: the prefill MMQ's q8_0 B-staging was re-pointed at the already-registered **p32 planes**
> (32 B of payload per block, 16-byte aligned, plus a 2-byte scale plane — built for the decode MMVQ
> path), so the staging replaces two 2-byte loads and a shift/or with one aligned 8-byte load. It is
> **bit-identical** (a parity arm asserts the two paths agree to the bit) and **slower**: `attn_o`
> **+15.1%** and `ffn_down` +0.6% with the scale plane, and **+13.1% / +11.3%** when the scale is read
> back from the raw block instead. Reverted. The diagnosis is in §4 and it changes the plan: for Q8_0
> the staging is **sector-bound, not instruction-bound** — the 34-byte block is already compact, and
> every "wider" alternative either splits the stream or pads the bytes.
> **Date**: 2026-11-30. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0, ncu
> counters as root per record 120).

## 1. What was built

- `mmq_stage_b` gained the two plane pointers; the `TYPE == 0` branch, when `pp != nullptr`, reads the
  payload as `uint2` from `pp + (j·nb32 + c)·32 + 8·half` (8-byte aligned by construction) and the
  scale from `pd` (variant A) or from the raw block (variant B).
- The dispatch asked `q80_p32_planes(wptr)` for the pair (the map the decode path already fills), so
  no registration change was needed. The planes exist for `id >= 2048`, i.e. `attn_o` and `ffn_down` in
  this model — exactly the record-123 gate cell `ffn_down` plus `attn_o`.
- A new parity arm (`mmq_w80p`, the same bytes registered with planes) asserts **bit identity** against
  the raw path and correctness against the CPU reference. Both are green, so the numbers below are a
  pure performance comparison, not a correctness question.

## 2. The measurements (ncu, layer 0, locked clocks, µs/launch)

| class | plane? | baseline | variant A (scale plane) | variant B (raw scale) |
|---|---|---:|---:|---:|
| attn_q | no | 1 040-1 050 | 1 040 | 1 140 |
| attn_k | no | 581-645 | 562 | 650 |
| attn_v | no | 581-591 | 570 | 602 |
| **attn_o** | **yes** | 1 060-1 070 | **1 220 (+15.1%)** | **1 210 (+13.1%)** |
| ffn_gate | no | 1 540-1 550 | 1 530 | 1 600 |
| ffn_up | no | 1 540-1 560 | 1 520 | 1 600 |
| **ffn_down** | **yes** | 1 560-1 600 | 1 570 (+0.6%) | **1 780 (+11.3%)** |
| layer | | 7 901-8 066 | 8 011 (+1.4%) | 8 582 (+6.4%) |

The no-plane rows are the **noise control**: their code path did not change, yet they moved up to ±8.6%
between runs, so the ±3% rows are not evidence of anything. The plane rows are the ones that changed,
and they are worse in **both** variants: `attn_o` by 13-15% (well outside the control band), and
`ffn_down` by +0.6% in variant A (inside the band — no gain) and +11.3% in variant B (outside it — a
regression).

## 3. Why the aligned load does not pay — the sector arithmetic

Per block tile and per 32-k chunk, the raw path reads one 34-byte block per row: 2 176 B in **~128
32-byte sectors** (64 rows × 2 sectors, the second carrying 2 bytes of scale). The p32 path reads 32 B
of payload (1 sector per row = 64) **plus** 2 B of scale from a second allocation (1 sector per row =
64) → **the same ~128 sectors**, with an extra stream and an extra pointer-following load. The wider
load saved instructions that were not the bottleneck, and the split stream removed the per-row locality
the raw block had.

The alternative that *would* make one wide load per row is to pad the block to 48 B (payload + scale +
12 B of pad, 16-byte aligned). That makes the weight stream **41% larger** (34 → 48 B/block), and this
GEMM streams the whole weight matrix per launch. On a 273 GB/s device that is a guaranteed loss, so it
was not built.

## 4. What this changes for #871

Record 123's SOL reading (memory 64-73% / compute 18-21%) is still true, but this experiment locates the
memory side precisely: **the staging is bound by sectors/bytes, not by load-instruction count**. That
is *not* the q6_K story (r13/r38-r41 measured an instruction-stream ratio there; q6_K's 210-byte blocks
and nibble unpacking are a different regime). For Q8_0 the levers that survive are the ones that reduce
bytes or raise reuse:

| lever | mechanism | status |
|---|---|---|
| **larger staged panel per output** (`BI`/`BJ`), so one staged weight panel serves more output tiles | fewer bytes per MAC | blocked by the 94,208 B smem ceiling at `BI=BJ=64` (record 124) |
| **stream-K** (llama's split) | llama's long-K advantage: 45.6 vs our 248 µs/GMAC on `ffn_down` | not tried; llama pays 209 µs/layer of fixups and still wins 4.2× |
| **keep the weight panel resident across the k-loop** (persistent-CTA, one row of blocks per SM) | the panel is re-read per launch today | speculative; needs a design |
| wider loads without a second stream | ✗ | **this record**: no sector win, extra stream |
| padded 48-byte blocks | ✗ | +41% weight bytes |

`ffn_down`'s bar (1 600 → ≤ 730 µs) carries over again, now with the knowledge that a *load-widening*
answer does not exist.

<- [124 · #871 step 2: deeper staging and wider loads are both blocked](./124-q80-gemm-staging-depth.md) · [Index](./index.md)
