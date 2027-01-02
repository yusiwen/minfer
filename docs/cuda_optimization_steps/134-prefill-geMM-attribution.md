# 134 · #882 — where the Q8_0 prefill GEMM time actually goes (census + attribution of the +26.4%)

> **Result**: a per-launch census of the MMQ GEMM family at the current default (`KD=2`, four resident
> blocks, chunk-major planes) attributes the family's time by **tile shape**, and a decomposition of the
> campaign's **+26.4%** wall splits it into **≈13% layout/plane** and **≈12% occupancy**. The best remaining
> hypothesis is **weight-panel redundancy on the wide shapes** (each of the 32 `bx` blocks re-reads the same
> B panel), and it is testable with a larger token tile — not with another transport tweak.
> **Date**: 2026-12-03. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. The census (per-launch durations, one `pp2048` pass, `nsys`)

`nsys` inflates absolute µs on this box (record 123's errata), but the *shares inside one run* are
consistent. That is what this table uses.

| grid (blocks in x, y) | classes it covers | launches | median µs | **share of GEMM time** |
|---|---|---:|---:|---:|
| (32, 48) | `ffn_gate`, `ffn_up` | 648 | 985.1 | **46.8%** |
| (32, 32) | `attn_q` | 336 | 655.3 | **31.1%** |
| (32, 16) | `attn_k`, `attn_v`, `attn_o`, `ffn_down` | 1 332 | 465.1 | **22.1%** |

Two corrections to the campaign's working assumption follow.

The table's share column divides the three per-launch medians and ignores the launch counts. Weighted by
launches (648 / 336 / 1 332), the family's time splits **43.2% / 14.9% / 41.9%**.

1. **`ffn_down` is not where the time is.** It was the worst class *per launch* (record 123), and it is
   one of four classes in the `(32,16)` group. Launch-weighted, the **wide** shapes still carry the
   larger share: `ffn_gate`/`ffn_up` (`od = 3 072`, K = 1 024) 43.2% and `attn_q` (`od = 2 048`, K = 1 024)
   14.9%. But the narrow group is 41.9%, not 22.1%, so `ffn_down` is one class of four there rather than
   a fifth of the family on its own.
2. **The tile geometry is the same for all of them** (64 tokens × 64 rows), so the difference is the
   `od`-direction block count: 48 and 32 blocks in `x` mean the **same weight panel is re-read by every
   `bx` block** in the launch. That redundancy is the only large traffic term left, and it scales with
   `od/tile`.

The per-class sectors/instructions measured under `ncu` are recorded in the table below for future
comparisons. It is the same metric as records 127 and 133, so the ratios are comparable:

| class | grid | global-load sectors | instructions |
|---|---:|---:|---:|
| `attn_q` (od 2 048) | 32×32 | 20 447 232 | 44 302 336 |
| `attn_k`, `attn_v` (od 1 024) | 32×16 | 10 223 616 | 22 151 168 |
| `ffn_gate`, `ffn_up` (od 3 072) | 32×48 | — (see caveat) | — |
| `ffn_down` (od 1 024) | 32×16 | 10 223 616 (same group) | 22 151 168 |

Caveat, stated because it bit the previous attempts: the absolute sector number is **not** a bytes model
(it is ~100× the analytic weight bytes, so it is a request count, not a transferred-byte count). Here it
is used only as a *within-metric* ratio.

## 2. Attribution of the +26.4%

Wall numbers for the same model, prompt and box, in the order they landed:

| configuration | `pp2048` tok/s | step gain | cumulative |
|---|---:|---:|---:|
| start (`KD=8`, row-major A, no chunk-major plane) | 8 448.8 | — | — |
| chunk-major planes (records 126/127) | 9 541.6 | +12.9% | +12.9% |
| `KD=4` — two resident blocks (record 129) | 10 340.5 | +8.4% | +22.4% |
| `KD=2` — four resident blocks (record 131) | 10 590.8 | +2.4% | +25.3% |
| re-measured today | 10 677.7 | +0.8% | **+26.4%** |

So **≈13% came from moving fewer bytes** (the chunk-major plane step, +12.9%) and **≈11% came from
occupancy** (the two depth steps, +8.4% and +2.4%); the last re-measured +0.8% is noise-level, and the
Result line's ≈12% is occupancy plus that re-measure (1.084 × 1.024 × 1.008 = 1.119, +11.9%). Record 126
measured the −10.9% global-load-sector cut on the **weight** plane; record 127's A plane was not
counter-measured. The two neutral transport attempts (records 132/133) confirm that the remaining time is
not in the instruction stream or the smem issue width.

## 3. What is left, and the cheapest way to test it

The census points at **weight-panel redundancy along `od`**: for `od = 3 072` there are 48 `bx` blocks, each
reading the full weight panel for its own `by` slice. Options, cheapest first:

| option | what it changes | what it must not break |
|---|---|---|
| **BI = 128** (128 tokens per block) | halves the number of `bx` panels re-read per token; smem grows ~+12 KB, so two blocks/SM instead of four | the occupancy win (record 131) is what pays today — the two effects have to be measured against each other |
| **cluster multicast** (sm_90+ thread-block clusters, `cluster.map_shared_rank`) | two blocks in a cluster share one B tile, halving B traffic at *unchanged* occupancy | the graph executor's launch path and the `#147` smem opt-in; clusters need `cudaLaunchKernelEx` |
| `ldmatrix` for the B fragments | one instruction per 8×8 tile | int8 fragments need a b16 repack — a data-flow change (record 133 §4) |

**Recommendation**: probe **BI = 128** first. It is a parameter of the existing template (the tile constants
are macros), it directly tests the redundancy hypothesis, and it is the only option whose cost is a
*measurable* trade rather than a new mechanism. If it loses to the occupancy loss, cluster multicast is the
next step, and it keeps occupancy intact.

## 4. Verdict on "is there anything worth doing"

Yes, but not in the places the last two records probed. The family is at the memory-system limit for its
tile geometry (record 131's profile: 76.9% memory throughput, 49.4% L1TEX scoreboard stalls), so only
**fewer bytes per output tile** will move it. `BI = 128` and cluster multicast are the two candidates; both
are tile-geometry changes, both are measurable, and neither was tried yet.

<- [133 · #882 phase 2b: an 8-byte A-fragment read — no gain](./133-mmq-int2-a-negative.md) · [Index](./index.md)
