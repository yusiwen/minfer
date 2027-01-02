# 131 · #882 — the occupancy curve: four resident blocks win, depth 2 is the default (LANDS)

> **Result**: `MMQ_KD=2` is instantiated alongside 4 and 8, the selector's rule becomes "maximise resident
> blocks (up to four), then the largest depth at that count", and on GB10 that is **depth 2 with four
> blocks per SM** (23 552 B of the 101 376 B cap). `pp2048` on Qwen3-0.6B Q8_0 reads **10 590.8 tok/s**
> (median of 10 591.1 / 10 560.1 / 10 590.8), **1.0219×** the depth-4 configuration and **1.11×** depth 8;
> bit-identical to depth 4 and to depth 8, suite **872/0/62**.
> **Date**: 2026-12-02. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. Why depth 2 was even tried

The `ffn_down` profile at depth 4 (this round, `ncu`, quiet box, 32×16 grid) says the kernel is
**memory-latency bound, not instruction bound**, and that the lever is more resident warps:

| | value |
|---|---:|
| Memory throughput | **76.9%** |
| Compute (SM) throughput | 27.5% |
| Active warps per scheduler | **3.88** (of 12) |
| Eligible warps per scheduler | 0.19 |
| Warp cycles per issued instruction | 28.67 |
| **Stall: L1TEX scoreboard** | **14.2 cycles = 49.4%** of the 28.67 |

Depth 4 gives two blocks per SM; depth 2 halves the tile again (23 552 B) and fits **four**.

## 2. The curve (one binary, `MINFER_MMQ_KD` on each arm, `pp2048`, 3 alternation-ordered rounds)

| depth | blocks/SM | tok/s (medians of three rounds) |
|---|---:|---:|
| 8 | 1 | 9 539.6 |
| 4 | 2 | 10 340.5 |
| **2** | **4** | **10 567.2** |

Clean 5-round A/B for the last step: depth 2 **10 567.2** vs depth 4 **10 340.5** = **1.0219×** (depth 2's
four non-outlier rounds: 10 360.8 / 10 567.2 / 10 582.3 / 10 610.3 — three above depth 4's maximum
10 370.1, the fourth 9.3 below it). The Result line's 10 590.8 tok/s is the three-round default
measurement (10 591.1 / 10 560.1 / 10 590.8); the 1.0219× ratio is the five-round pair above, and
10 590.8 / 10 340.5 would read 1.0242×.

The curve flattens: one→two blocks is +8.5% (record 129), two→four is +2.2%. Four is the last step worth
taking at this tile size, which is why the rule caps the target there.

## 3. What changed

- `src/cuda/kernels/mmq_int8.cu`: depth **2** added to the instantiation set and the supported-depth query.
- `src/cuda/mmq_config.rs`: `pick_kd` now tries block targets `[4, 2, 1]` and takes the largest depth that
  fits the first achievable count. The unit tests cover GB10 (→ depth 2, four blocks), a 200 KB cap
  (→ depth 4, four), 48 KB (→ depth 2, two), 30 KB (→ depth 2, one) and 10 KB (→ none).
- `src/cuda/methods/init.rs`: the log line names the block count it predicts:
  `minfer/cuda: MMQ staging depth kd=2 (23552 B of 101376 B per-block cap, 4 block(s)/SM)`.

## 4. Gates

- `cuda_prefill_mmq_parity` green at **2, 4 and 8**.
- `kd2` vs `kd4` dumps **65/65 identical** (depth is staging only; the k-accumulation order does not move).
- `scripts/cuda_test.sh` **872 / 0 / 62**.

## 5. What this says about #882 phase 2

The stall is still the **L1TEX scoreboard on the staging loads** (49.4%), so `cp.async` remains the right
lever. The naive two-stage form (raw bytes into a new smem buffer, then unpack) does **not** fit: at
depth 2 the tile is 23 552 B, and the raw buffers would add ~9.5 KB per block (2 × (2 560 B A + 2 176 B B)
per chunk pair), so four resident blocks no longer fit either (4 × 33 KB = 132 KB > 101 KB). The workable
shape is to **keep the existing buffers and store raw bytes in them**, converting at use. That needs the
scale/sum handling to move into the mma path (the f16 scale becomes a read-time conversion, the int sum a
plain copy). That is the next increment, and this record's profile is its justification.

<- [130 · #884 step 2: the staging depth is chosen by the device](./130-mmq-kd-runtime-selection.md) · [Index](./index.md)
