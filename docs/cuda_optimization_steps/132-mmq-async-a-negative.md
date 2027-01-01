# 132 · #882 phase 2a — 4-byte `cp.async` for the A staging: correct, and no measurable gain (REVERTED)

> **Result**: the A-side staging was rewritten to move its bytes with 4-byte
> `cp.async` (payload words + the block header, into the final tile layout, with the pipeline
> restructured around `cp.async.commit_group` / `cp.async.wait_group 0`). It is **bit-exact** — the
> MMQ parity gate passes against the CPU reference — and it is **not faster**: the async build reads
> 10 642.3 / 10 530.7 / 10 504.6 tok/s against the synchronous build's 10 591.1 / 10 560.1 / 10 590.8,
> and the reverted tree re-measures 10 635.6 — four overlapping ranges, **all within ±0.9%**. Reverted and
> recorded, per the campaign's rule that a miss is evidence too.
> **Date**: 2026-12-03. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What was implemented

- `mmq_cp_async4` (`cp.async.ca.shared.global [dst], [src], 4`), `commit_group`, `wait_group 0`.
- `mmq_stage_a_async`: per token row, 8× 4-byte copies for the 32-byte payload and 2 for the header
  (the f16 scale with its pad, then the int sum). The scale plane became a raw `uint32_t` plane, and the
  mma path converts with `h2f((uint16_t)…)` at the point of use, so the bytes stay verbatim and the
  conversion moves instead of the copy.
- The pipeline issues the next tile's copies *before* the current tile's mma and waits at the end of the
  loop body (`wait_group 0` then `__syncthreads()`), which is the overlap the change was for.

## 2. Why it does not help

- **4-byte `cp.async` has no wide-load advantage.** The payload is 32 B per token, so at 4-byte
  granularity it is eight transactions: the same count as the `LDG.32`/`STS.32` pair it replaces, just
  without the register round-trip. `cp.async` pays off at 16 B (and, on Hopper-class parts, with
  `cp.async.bulk` / TMA), not at 4 B.
- **The layout forbids 16 B.** `pad40` blocks are 40 bytes, so a payload starts at `blk + 4`, whose
  address alternates between `8 mod 16` and `0 mod 16` across blocks. 16-byte copies are therefore not
  legal without a layout change.
- **The stall the change targeted is on the weight side.** The profile (record 131) attributes 49.4% of
  issue cycles to the L1TEX scoreboard. The dominant bytes there are the weight tile (up to 34 B per row,
  two threads per row already coalesced), not the 40 B activation block.

## 3. What would move it, and what it costs

| option | what it buys | what it costs |
|---|---|---|
| **48-byte padded A blocks** (payload at a 16-B-aligned offset) | legal 16-byte `cp.async` for the payload | +20% of the A scratch bytes; the quantize kernel and every reader of the pad40 layout change |
| **Two-stage raw buffer** (async raw bytes, unpack from shared) | 16-byte copies without touching the layout | ~9.5 KB per block at depth 2, so four resident blocks no longer fit (record 131 §5) |
| **B-side `cp.async`** for the q8_0 weight path | the larger byte share | the staging converts (nibble/scale math), so it needs the same "store raw, convert at use" rework — and the same 16-B alignment question for the weight blocks (34 B) |

None of these is a drop-in; each is its own measured step.

## 4. Bar and verdict

The phase-2 bar was "LSU instructions down ≥ 40% and the wall ≥ 5%". The wall is flat (±0.9%), so the step
is **reverted**; the code is not kept. What it establishes is the constraint the next attempt must respect:
**the transport change needs 16-byte-aligned blocks, which means a layout change first**. That is a
separate, measurable decision, not an optimization detail.

<- [131 · #882: the occupancy curve — four resident blocks win](./131-mmq-kd2-four-blocks.md) · [Index](./index.md)
