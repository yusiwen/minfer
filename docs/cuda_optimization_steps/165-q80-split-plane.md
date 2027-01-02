# 165 · #977 P2 — the split weight plane: **L2 −30 %, wall flat (1.004×)** — reverted, and the memory premise falsified

> **Result**: a split weight plane (32-byte payload array + 2-byte scale array, chunk-major, 34 bytes per
> block — the raw GGUF size with no padding) is bit-identical, cuts `attn_q` **L1 sectors 6 160 384 → 5 177 344
> (−16 %)** and **L2 read sectors 4 371 024 → 3 062 352 (−30 %, under the 3.2 M gate)** — and leaves the wall
> **flat: `pp2048` 20 291 → 20 370 tok/s = 1.0039×**. The gate wanted ≥ +3 %; **reverted**. More important: a
> 30 % L2 reduction that buys **nothing** falsifies the premise the P2/P3 plan was built on — the wall is not
> L2-traffic bound at this point.
> **Date**: 2026-12-15. **Box**: `dgxspark`, default configuration, idle.

## 1. What was built

- `src/cuda/q80_split.rs` (+ tests): pack/unpack a chunk-major split plane — `payload[c][j]` 32 B (16-byte
  aligned, 2 × `uint4` copies, unchanged instruction count) and `scales[c][j]` 2 B f16, **34 B per block total**.
- `register_weight_q80_split` / `q80_split_planes`, `mmq_q80_split` config flag (`MINFER_MMQ_Q80_SPLIT`, default
  off), kernel/launcher `wpay`/`wscl` pointers, a parity arm `mmq_w80spl` (bit-identical).
- The staging geometry was hoisted to `wbase/wstride` and `sclbase/sclstride` so both planes run one branch-free
  loop.

## 2. Measurements

First version (branchy): **0.9789×**. After hoisting the plane geometry out of the loops:

| `attn_q` | padded plane (default) | split plane |
|---|---:|---:|
| L1 sectors | 6 160 384 | **5 177 344** |
| **L2 read sectors** | 4 371 024 | **3 062 352** |
| instructions | 24 829 952 | 26 122 240 |
| `Elapsed Cycles` | 720 596 | 804 405 |
| wall `pp2048` | **20 291** tok/s | 20 370 = **1.0039×** |

(The cycles row is the earlier counter capture; the wall is the five-round A/B.)

## 3. Why this matters more than the negative

The campaign's plan for the remaining 1.15× gap assumed the **memory traffic** was the limiter: records 158/159
put llama at 0.5× our sector count and 0.56× our L2 reads, and P2/P3 were designed to close those. This plane
closes **30 % of the L2 reads**, yet the wall does not move. So the remaining gap is **not** DRAM/L2 bandwidth:
the per-launch instruction count (24.8 M against llama's 20.6 M, 1.20×) and per-instruction latency track the
cycle ratio (720 596 against 552 276) much more closely than traffic does.

## 4. Verdict and what is left

**Reverted** on the +3 % wall bar. P2 has now tried and rejected the raw 34-byte reads (record 164), the split
plane (this record), the raw read in the earlier structure (157), and small-tile/transport variants (153–155).
The remaining #977 work is the `K_vram` tiling of P2 (record 160) and **P3's stream-K schedule** — but note that
stream-K attacks *wave/tail* and *L2 reuse*, not instruction count. With the memory premise now falsified, a P3
rewrite would need a new justification (e.g. a measured per-instruction or occupancy gap against llama's
kernel), not the sector ratio.

<- [164 · #977 P2: the raw 34-byte weight blocks in the panel arm — 0.941×](./164-q80-panel-raw34-negative.md) · [Index](./index.md)
