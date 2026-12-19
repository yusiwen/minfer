# 156 · #966 — the panel kernel's counters: **sectors 2.79× fewer, instr/sector 3.39**, and stream-K is not indicated

> **Result**: the default panel kernel now reads **7 340 032 sectors** for `attn_q` and **11 010 048** for
> `ffn_down` where the native kernel read 20 447 232 and 30 670 848 — **2.79× fewer** on both, i.e. the campaigns's
> **4.22× sector gap is now 1.51×** against llama.cpp. Instructions fell too (44.3 → 24.9 M and 65.7 → 36.8 M,
> −44 %), and the instruction-per-sector ratio rose from 2.17 to **3.39** against llama's 4.25. The remaining gap
> is **per-block traffic**, not tail waves — so **stream-K (#966 candidate 4) is not indicated**.
> **Date**: 2026-12-15. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. The counters (default configuration, panel kernel)

| class | | native (record 141) | **panel kernel** | ratio |
|---|---|---:|---:|---:|
| `attn_q` | cycles | 1 771 129 | **823 593** | 0.465× |
| | instructions | 44 302 336 | **24 907 776** | 0.562× |
| | sectors | 20 447 232 | **7 340 032** | **0.359×** |
| | instr/sector | 2.17 | **3.39** | — |
| `ffn_down` | cycles | 2 487 919 | **1 179 675** | 0.474× |
| | instructions | 65 667 072 | **36 816 896** | 0.561× |
| | sectors | 30 670 848 | **11 010 048** | **0.359×** |
| | instr/sector | 2.14 | **3.34** | — |

Same command shape as record 141 (`--launch-skip 0` / `6`, `--section SpeedOfLight`, one launch each).

## 2. Against llama.cpp

Record [137](./137-llama-vs-minfer-sectors.md) measured llama's `mul_mat_q<8,128>` at **4.22× fewer sectors** than
our native `ffn_down` (30 670 848 → ≈ **7.27 M**) and **4.25 instructions per sector** (≈ **30.9 M** instructions).

| `ffn_down` | llama (record 137) | panel kernel (this record) | gap |
|---|---:|---:|---:|
| sectors | ≈ 7.27 M | **11.01 M** | **1.51×** |
| instructions | ≈ 30.9 M | 36.82 M | 1.19× |
| instr/sector | 4.25 | 3.34 | — |

So the campaign closed **4.22× → 1.51×** in sectors and **2.12× → 1.19×** in instructions. The instruction
efficiency is now close; the sector gap is the remaining one.

## 3. Where the remaining 1.51× sectors come from — and why stream-K does not address it

The padded plane is **48 bytes per 32-output-weights** (payload 32 B + scale + pad), against llama's 34-byte
block layout. That alone is **48/34 = 1.41×** of the weight traffic — and the measured 1.51× gap is almost
exactly that plus the A-panel re-reads. In other words:

- the *tile*, the *transport* and the *instruction count* have been brought to llama's structure (records
  150–152);
- what is left is the **block size itself** — a padded plane we chose for alignment.

**stream-K changes how K is split across blocks; it does not change how many bytes a block reads.** With the
remaining gap being a per-block byte count (1.41× from the 48-to-34 padding alone), stream-K's benefit would be
wave balancing — and the wave analysis in candidate 3 (record [155](./155-q80-tile-select-negative.md)) showed the
grid is not the binding constraint: the kernel is latency-bound per block at ~19 % issue. So **candidate 4 is not
worth implementing**, and #966 closes with the three measured candidates.

The only lever that would move the remaining gap is a **34-byte-block panel kernel** — i.e. reading the raw
GGUF block directly with the misaligned payload accepted — which record
[147](./147-q80-raw-arm-geometry.md) established is not possible with `cp.async`/`ldmatrix` at that alignment.
That is the end of this line, and it is a **negative** conclusion with numbers behind it.

<- [155 · #966 candidate 3: per-class tile selection for small `nt` — flat, reverted](./155-q80-tile-select-negative.md) · [Index](./index.md)
