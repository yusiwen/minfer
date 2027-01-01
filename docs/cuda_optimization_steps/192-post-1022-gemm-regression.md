# 192 · #1064 post-#1022 CUDA GEMM regression on GB10 — baseline 962cd67 vs current e7f7ec6

> **Result**: **no material CUDA GEMM regression** from the changes after #1022: 10 of 11
> default prefill paths stay within **0.9968–1.0068×** of the #1022 phase-2 merge (`962cd67`),
> with overlapping round ranges. One cell is flagged by the pre-registered range criterion:
> **7B Q4_0 legacy raw-NB** is **0.9935×** (3,974.4 → 3,948.6 tok/s; ranges
> 3,957.4–3,985.8 vs 3,940.3–3,951.1, no overlap), still above its 0.98 bar. A three-arm
> attribution A/B ties that shift to **#1039's centered-nibble arithmetic**:
> `current/pre-#1039` is **0.9940×** on 7B Q4_0 and **1.0071×** on 0.6B Q4_0, while
> `pre-#1039/baseline` is 1.0022× / 0.9947×; the effect is shape-dependent, small, and the
> attribution ranges overlap. Follow-up [#1065](https://github.com/yusiwen/minfer/issues/1065)
> tracks accept-or-optimize for that cell. **Bar** (named before measuring): current/baseline
> ≥0.98 per cell and round-range overlap; all 11 cells clear the bar, 7B Q4_0 is the one range
> flag. **Date**: 2026-12-19. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver
> 580.196.07, idle). **Baseline**: `962cd67` (last #1022 commit); **current**: `e7f7ec6`.
> **Fixture**: `scripts/bench_cells/1022-regression-gb10.toml` and
> `1022-regression-q40-attrib.toml` on the 2026-12-18 `bench_matrix.py` harness.
>
> **Update 2026-12-20 (#1065)**: the 7B Q4_0 centering cost is recovered by record
> [196](./196-7b-q40-centering-full-staging.md) — exact SWAR centering plus a whole-tile Q4_0
> `FULL` staging specialization. In the five-round three-arm rerun, candidate/pre-#1039 is
> **1.0008×** on 7B Q4_0 (4,008.0 vs 4,005.0 tok/s) and candidate/master is **1.0142×**
> (3,951.9); the tables above remain the 2026-12-19 measurement.

## 1. What changed after #1022

The baseline is the last #1022 commit (`962cd67`, record 185's measured tree, which includes
record 184's Q5_K raw-NB arm). The range under test contains:

- #1033 (`2f8e680`) — AVX2 Q8_0 quantizer step order: CPU-only.
- #1034 (`2ae4e0c`) — one explicit `minfer_rope_rotate` fused multiply-add (FMA) order for fused
  and unfused rotary position embeddings (RoPE): `common.cuh`, `kv_store.cu`,
  `ops_elementwise.cu`.
- #1035/#1040 (`4eabdf0`) — stream-ordered oversized host-to-device (H2D) fills: `copy.rs`;
  mixed-offload only.
- #1036/#1037 — test context/gating only.
- #1038 (e.g. `4b1b3ff`, `6c9ffee`, `e09e232`) — E4 memory accounting and optional-plane budget:
  `alloc.rs`, `allocplan.rs`, `weights.rs`; load-time accounting, with no general matrix-multiply
  (GEMM) kernel change. On GB10 every optional plane still fits, so the default plane set is
  unchanged.
- #1039 (`6ba90b2`) — Q4_0/Q5_0 legacy raw-NB nibbles centered with `__vsubss4`, rank-1 term
  dropped: only `mmq_nb.cu` (LEG=1/3).
- #1031 (`da00f6b`) — Q5_K `W_dsc` admission on the consumer side and the MMQ device gate;
  default remains opt-in and the default Q5_K path adds no plane.
- #1032/#1048/#1050/#1058 docs/scripts; #1031 fixtures/docs.

Everything else is docs/tests. The cells below cover every default GEMM path those changes can
reach: Q8_0 pad48, Q4_K/Q6_K raw-NB, Q5_K raw-NB, and the four legacy raw-NB types.

## 2. Protocol and main matrix

- **Harness**: `scripts/bench_matrix.py` (the reusable fixture introduced 2026-12-18), new config
  `scripts/bench_cells/1022-regression-gb10.toml`. Arms: `baseline` / `current`; 5 strict
  alternating rounds per cell; `order = "alternate"`; `reps = 3`; `n_ctx = 4096`; `pp2048`.
- **Commands**: Q8_0/K-quant cells `minfer bench -p 2048 -n 8 -r 3 --n-ctx 4096` (record-184/186
  protocol); legacy cells `minfer bench -p 2048 -n 0 -r 3 --n-ctx 4096` (record-185/191 protocol).
- **Binaries** (CUDA 13.0, same build): baseline `77d6053e…` built from `962cd67`, current
  `bd2274b7…` built from `e7f7ec6`. The model hashes are the fixture's (same cells as records
  183/184/185/186; all `sha256_match: true`). No llama arm: this is a binary A/B.
- **Decision rule** (pre-registered in #1064): a cell is flagged when `current/baseline < 0.98`
  or the round ranges do not overlap; bars in the fixture encode the `>= 0.98` half.

| cell | baseline rounds (tok/s) | baseline med | current rounds (tok/s) | current med | current/base | ranges overlap |
|---|---|---:|---|---:|---:|---|
| 0.6B Q8_0 | 27,587.5, 27,457.9, 27,565.5, 27,494.7, 27,473.9 | 27,494.7 | 27,521.2, 27,734.3, 27,451.7, 27,280.1, 27,516.7 | 27,516.7 | **1.0008×** | yes |
| 0.6B Q4_K_M | 27,132.2, 27,180.4, 27,134.0, 27,050.6, 27,104.3 | 27,132.2 | 27,095.7, 27,175.7, 27,075.5, 27,098.9, 26,922.4 | 27,095.7 | **0.9987×** | yes |
| 0.6B Q6_K | 25,748.7, 25,902.8, 25,611.0, 25,738.3, 25,481.6 | 25,738.3 | 25,578.0, 25,645.6, 25,696.4, 25,701.8, 25,702.6 | 25,696.4 | **0.9984×** | yes |
| 0.6B Q5_K_M | 22,561.8, 22,511.5, 22,639.7, 22,475.7, 22,542.1 | 22,542.1 | 22,507.2, 22,671.1, 22,738.4, 22,632.8, 22,514.3 | 22,632.8 | **1.0040×** | yes |
| 0.6B Q4_0 | 26,891.9, 27,020.6, 26,998.2, 27,093.7, 26,897.3 | 26,998.2 | 27,168.2, 27,254.2, 27,181.9, 27,069.6, 27,262.7 | 27,181.9 | **1.0068×** | yes |
| 0.6B Q4_1 | 26,508.5, 26,637.6, 26,713.4, 26,660.2, 26,946.6 | 26,660.2 | 26,997.6, 26,697.3, 26,571.0, 26,760.8, 26,597.7 | 26,697.3 | **1.0014×** | yes |
| 0.6B Q5_0 | 25,579.3, 25,620.8, 25,651.1, 25,860.8, 25,757.8 | 25,651.1 | 25,695.1, 25,582.3, 25,682.2, 25,555.4, 25,597.5 | 25,597.5 | **0.9979×** | yes |
| 0.6B Q5_1 | 25,621.6, 25,661.8, 25,599.5, 25,649.0, 25,558.9 | 25,621.6 | 25,620.2, 25,492.6, 25,540.2, 25,683.5, 25,425.8 | 25,540.2 | **0.9968×** | yes |
| 7B Q4_K_M | 4,030.9, 4,039.3, 4,041.0, 4,031.4, 4,028.1 | 4,031.4 | 4,043.8, 4,030.4, 4,056.4, 4,048.9, 4,039.0 | 4,043.8 | **1.0031×** | yes |
| 7B Q5_K_M | 3,381.0, 3,378.7, 3,383.1, 3,382.8, 3,381.1 | 3,381.1 | 3,378.7, 3,385.5, 3,377.2, 3,383.1, 3,385.4 | 3,383.1 | **1.0006×** | yes |
| **7B Q4_0** | 3,957.4, 3,974.4, 3,985.8, 3,976.3, 3,971.7 | 3,974.4 | 3,940.3, 3,946.7, 3,951.1, 3,948.6, 3,949.4 | 3,948.6 | **0.9935×** | **no** |

All 11 bar verdicts are **pass** (`min_ratio = 0.98`, `bar_misses = 0`; `summary.json` reports
command/provenance failures 0, 110 round records). Ten cells overlap and sit within ±0.7 %. The
7B Q4_0 cell is the single range flag: `current` stayed 13–19 tok/s below the baseline median
throughout the alternating rounds, even though the −0.65 % is below the 2 % bar.

## 3. 7B Q4_0 attribution

`scripts/bench_cells/1022-regression-q40-attrib.toml` adds a third arm built at **pre-#1039**
`2c1a41c` (`a8836a73…`; includes #1033/#1034/#1035/#1038/#1040, excludes the #1039 centering),
with 0.6B Q4_0 as the opposite-shape control. Five alternating rounds, same protocol:

| cell | arm | rounds (tok/s) | median | range |
|---|---|---:|---:|---|
| 7B Q4_0 | baseline `962cd67` | 4,015.7, 3,992.8, 3,989.4, 3,982.4, 3,974.1 | 3,989.4 | 3,974.1–4,015.7 |
| | pre-#1039 `2c1a41c` | 4,007.0, 3,998.2, 3,995.5, 4,002.3, 3,973.3 | 3,998.2 | 3,973.3–4,007.0 |
| | current `e7f7ec6` | 3,974.4, 3,984.8, 3,978.4, 3,968.3, 3,955.9 | 3,974.4 | 3,955.9–3,984.8 |
| 0.6B Q4_0 | baseline `962cd67` | 26,981.1, 26,896.0, 27,169.8, 27,367.5, 27,153.2 | 27,153.2 | 26,896.0–27,367.5 |
| | pre-#1039 `2c1a41c` | 26,990.3, 26,859.4, 27,010.5, 27,297.6, 27,228.0 | 27,010.5 | 26,859.4–27,297.6 |
| | current `e7f7ec6` | 26,943.2, 27,201.7, 27,332.9, 27,029.7, 27,295.7 | 27,201.7 | 26,943.2–27,332.9 |

- **7B Q4_0**: `current/pre1039` **0.9940×**, `pre1039/baseline` 1.0022×, `current/baseline`
  0.9962×. The range gap in the main run does not repeat at strict separation here (baseline and
  current ranges overlap), but the direction is consistent: the centering change costs the large
  Q4_0 shape about 0.4–0.65 %.
- **0.6B Q4_0**: `current/pre1039` **1.0071×**, `pre1039/baseline` 0.9947×. The same change gains
  the small shape ~0.7 %, so the effect is **shape-dependent** (hidden 1024 vs 3584), not a
  uniform kernel regression.
- **Mechanism**: #1039 replaced the rank-1 `(d, −8d)` epilogue FMA with one `__vsubss4` per B
  fragment (`mmq_nb.cu` LEG=1/3). On GB10/CUDA 13.0 the instruction-mix balance flips sign between
  the 0.6B and 7B geometries. Q4_1/Q5_1 (LEG=2/4, unchanged arithmetic) stay at 1.0014× /
  0.9968×, and the pre-#1039 arm matches the baseline within 0.5 % on both Q4_0 cells. #1034
  (RoPE), #1038 (memory/plane accounting), #1035/#1040 (H2D), #1033 (CPU) and #1031 (opt-in
  Q5_K registration) show no measurable default-GEMM effect.
- The effect is below the pre-registered 2 % bar and well below 1 %. Whether to accept it as the
  price of #1039's bitwise raw==generic parity or optimize the LEG=1/3 bias path is tracked in
  **#1065**.

## 4. Verification, artifacts and scope

- **Bar mutation**: a one-cell copy with `min_ratio = 1.5` and `--strict-bars` exited 1 with
  `bar_misses = 1` (`current/baseline = 1.0004` vs `ratio >= 1.5`), proving the bar can fail.
  The real run's 11 bars all pass. `bench_matrix.py --selftest` parses both new configs and
  reports 0 failures.
- **Artifacts**: `/tmp/bench-1022-regress/` (main summary/rounds/logs, baseline and current
  binaries), `/tmp/bench-1022-attrib/` (attribution summary/rounds/logs, pre-#1039 binary),
  `/tmp/bench-1022-mut/` (bar mutation), `/tmp/a845/1022-*.log`. Worktrees used to build the
  baseline/pre-#1039 binaries were reaped before the PR.
- **Model cells**: same hashes as records 184/185/186; all `sha256_match: true` in `env.json`.
  The 0.6B Q4_1/Q5_1 cells were regenerated from the cached Q8_0 on `dgxspark` and hash-checked
  (`de32bd65…` / `65245c9d…`).
- **No code, default, gate, kernel, layout or format changed**; no test count moved. This is a
  measurement-only record plus the two benchmark fixtures and the `bench_matrix.py` selftest
  entries. GB10 only; A2000/Turing and the 0.5B non-256 cell were not part of this regression.
- **Follow-up**: [#1065](https://github.com/yusiwen/minfer/issues/1065) tracks the 7B Q4_0
  centering cost (accept or optimize). #1064 closes with this record.

<- [191 · #1039 legacy raw-NB centering](./191-legacy-raw-centered-nibbles.md) ·
[Index](./index.md) · [#1022](https://github.com/yusiwen/minfer/issues/1022) ·
[#1064](https://github.com/yusiwen/minfer/issues/1064)
