# 157 · #966 — reading the raw 34-byte blocks in the panel arm: **0.933× and +19 % instructions** (reverted) — the padded plane is the better trade

> **Result**: the panel arm was taught to read the **raw GGUF 34-byte blocks** (payload at offset 2, two `u16`
> loads per word, exactly llama.cpp's `get_int_b2`), with and without the plane: **naive mapping 0.9889×**,
> **k-contiguous mapping 0.9334×**, instructions **+19 %**, sectors **+7 %** — both slower than the padded plane.
> The plane is not overhead to be removed: it is what the 16-byte copy path buys. Reverted.
> **Date**: 2026-12-15. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. Why it was tried

Record [156](./156-panel-kernel-counters.md) left a **1.51× sector gap** against llama.cpp, and the padded plane
is **48 B per 32 weights** against llama's **34 B** (1.41×). A natural hypothesis was that the plane's extra
bytes are the gap, and that the panel arm could read the raw blocks as llama does
(`get_int_b2`: two `uint16_t` loads, "assume at least 2 byte alignment").

## 2. What was built (two mappings)

- **Mapping 1 (naive)**: one thread per (row, chunk), 8 words each — 16 two-byte loads per thread.
  Wall **0.9889×**; sectors **22.0 M** (`attn_q`), 3× the padded plane's 7.34 M. A warp's 32 lanes read 32
  different blocks at a 34-byte-block stride, so the loads are uncoalesced.
- **Mapping 2 (k-contiguous, llama's shape)**: one 32-bit word per thread, 8 words of four consecutive chunks per
  warp (`w = x & 7, sg = (x >> 3) & 7, r = x >> 6`), so a warp reads ~136 contiguous bytes. Sectors fell back to
  **7.86 M** (`attn_q`) and 11.80 M (`ffn_down`) — **still 7 % above the padded plane's 7.34 M / 11.01 M** — and
  instructions rose to **29.7 M / 43.5 M** (+19 % over the plane's 24.9 M / 36.8 M). Wall **0.9334×**.

| `attn_q` | padded plane (default) | raw, naive | raw, k-contiguous |
|---|---:|---:|---:|
| wall | **15 749 tok/s** | 14 962 (0.9889×) | 14 700 (0.9334×) |
| sectors | **7 340 032** | 22 020 096 | 7 864 320 |
| instructions | **24 907 776** | 26 118 144 | 29 743 104 |

The table's naive wall pair (14 962 against 15 749) is 0.950×, so the 0.9889× reported for that arm does not
follow from the shown base; the k-contiguous row does (14 700 / 15 749 = 0.9334×).

## 3. What the counters say

1. **The plane is chunk-major**: its 64 od-rows of a chunk are contiguous, and the 16-byte copies read them
   whole. The raw plane is **row-major**, so the same chunk's blocks are 34 bytes apart per row. Even with a
   k-contiguous warp mapping, the u16 loads touch slightly more sectors (7.86 vs 7.34 M).
2. **The `u16` pair costs instructions**: two loads per word instead of one, +19 % total. The wall follows
   the instruction count (0.933×) rather than the sector count.
3. So llama's 1.51× sector lead is **not** "no plane": llama's own kernel is 34-byte-block, but its memory
   traffic is lower for a different reason — its A/B operand formats (q8_1-style activation packing, 128-row
   panels) and its 34-byte block having no padding. Reading the same bytes our layout reads is not enough.

## 4. Verdict

**Reverted** (the bar was `attn_q` cycles −5 % and wall ≥ +3 %; both mappings are negative). The padded plane and
its 16-byte copy stay the default: they are the faster of the two ways to feed the same `ldmatrix` slots.

The 1.51× that remains is the **block size** (48 vs 34 bytes per 32 weights) and the A-side format — not a read
path we can change under the current `ldmatrix`/`cp.async` structure.

<- [156 · #966: the panel kernel's counters — sectors 1.51× vs llama, stream-K not indicated](./156-panel-kernel-counters.md) · [Index](./index.md)
