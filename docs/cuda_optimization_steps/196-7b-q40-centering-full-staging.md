# 196 · #1065 — 7B Q4_0 centering recovery: exact SWAR centering + whole-tile FULL staging

> **Result**: recovered. In the five-round three-arm GB10 fixture, 7B Q4_0 is **4,005.0 tok/s** at
> pre-#1039 `2c1a41c`, **3,951.9** at current master `d06cb8f` (**0.9867×**, a 1.33 % gap), and
> **4,008.0** at the candidate (**1.0008× pre-#1039**, **1.0142× master**; the candidate/master
> ranges separate, candidate/pre-#1039 ranges overlap). The two levers are orthogonal: (A) an
> **exact SWAR** replacement for `__vsubss4` on the Q4_0/Q5_0 nibble centering (same bytes, so the
> #1039 raw==generic bitwise parity holds, but ~160 fewer pre-MMA SASS instructions), and (B) a
> **`FULL` staging specialization for whole-tile Q4_0** that removes #1068/#1074's runtime
> tail/walign branches from the 7B path. Q5_0 keeps SWAR only: the same `FULL` specialization
> measured **−1.8 %** on 0.6B Q5_0 (25.7k vs 26.3k) and is excluded. Shape controls: 0.6B Q4_0
> 27,157.8 → **27,242.2** (1.0031×), 0.6B Q5_0 26,113.2 → **26,134.5** (1.0008×), 0.5B Q4_0
> f16-KV 31,038.8 → **31,388.0** (1.0112×). Validation: `cuda_prefill_mmq_parity` passes with the
> full/tail shapes; greedy identity base==candidate==generic; the GB10 11-cell regression matrix
> clears every 0.98 bar; the full GB10 suite is **687 / 0 / 22 (901 / 0 / 63)**; the mutation
> evidence is in §5.
> **Date**: 2026-12-20. **Box**: `dgxspark` (aarch64, GB10 `sm_121`, CUDA 13.0, driver
> 580.196.07, idle). **Trees**: pre-#1039 `2c1a41c`, master/base `d06cb8f`, candidate this PR's
> branch (GB10 binary `d48ccc5a…`).
> **Fixture**: `scripts/bench_cells/1065-q40-centering-gb10.toml` (plus the existing
> `1022-regression-gb10.toml`); outputs `/tmp/bench-1065`, `/tmp/bench-1065-reg`, `/tmp/bench-1065-suite`.

## 1. Why 7B Q4_0 was slow after #1039

Record [192](./192-post-1022-gemm-regression.md) flagged 7B Q4_0 at 0.9935× after #1022 and tied it
to #1039's centered-nibble arithmetic (record [191](./191-legacy-raw-centered-nibbles.md)):
pre-#1039 carried the Q4_0 `-8` / Q5_0 `-16` offset as a rank-1 `(d, -8d)` epilogue term *after*
the IMMA; #1039 moved it into the B fragment with `__vsubss4`, matching generic bit for bit.

Two costs appeared on `sm_121`:

1. **`__vsubss4` is emulated.** It is not a single SASS instruction in the CUDA 13.0 GB10
   compilation: ptxas expands each 4-byte saturating subtract into a `IADD3`/`LOP3`/`PRMT`
   sequence (~8 instructions per 32-bit word), and it sits **before** the IMMA. Pre-#1039's
   `FFMA`s ran after the IMMA and could overlap memory/other work. The SASS count of the LEG=1
   kernel rose from **2,840** (pre-#1039) to **3,192** (master) before any staging difference.
2. **The full-256 path kept the tail machinery.** #1068/#1074 added `nchunk_pad`, `walign`,
   `kt_tail` and `live` branches to `RAW_STAGE_LEGACY`; #1074's `TAIL8` specialized the 8-mod-16
   tail shapes but left the whole-256 path with the runtime branches. A three-arm run shows the
   combined gap at **0.9867×** pre-#1039 (larger than record 192's 0.9940× attribution run):
   SWAR alone recovers roughly half, `FULL` the rest.

| LEG=1 kernel | instructions | REG | notes |
|---|---:|---:|---|
| pre-#1039 `2c1a41c` | 2,840 | 111 | rank-1 `FFMA` after IMMA |
| master `d06cb8f` | 3,192 | 102 | emulated `__vsubss4` + runtime tail branches |
| candidate `FULL` | **2,496** | 98 | SWAR centering + pre-#1068 staging body |

LEG=3 (Q5_0) moves 3,560 → 3,440 with SWAR; `FULL` was **not** applied there (§2.3).

## 2. Implementation (`src/cuda/kernels/mmq_nb.cu`)

### 2.1 A — exact SWAR centering

The staged Q4_0/Q5_0 B bytes hold only the nibble / 5-bit value (0..15 / 0..31). On those ranges
the exact signed two's-complement byte can be produced without a saturating vector subtract:

```
Q4_0:  t = v ^ 0x08080808;  v = t + (t & 0x08080808) * 0x1E
Q5_0:  t = v ^ 0x10101010;  v = t + (t & 0x10101010) * 0x0E
```

The XOR flips the sign bit, the AND isolates it per byte, and the IMAD sign-extends it into the
upper bits; the fields are disjoint, so the add cannot carry across bytes. It is **byte-identical
to `__vsubss4` on every legal input**, which preserves #1039's raw==generic bitwise contract
without any tolerance change. An exhaustive CPU check over all 65,536 Q4_0 words and 1,048,576
Q5_0 words found zero mismatches; `mmq_legacy_center<LEG>` carries a `static_assert` restricting
it to LEG 1/3, and the call site is `if constexpr` so other LEGs never instantiate it.

### 2.2 B — whole-tile Q4_0 `FULL` staging specialization

A new template parameter `bool FULL = false` selects a compile-time fast body in
`mmq_raw_nb_bt_kernel`: `nchunk_pad = nchunk`, `walign = 16`, the original single `uint4` copy loop
over `kt * RAW_TILE`, and `live = j < od` (no `kt_tail`/`walign` branches). The launcher selects
`mmq_raw_nb_bt_kernel<8,false,false,1,false,true>` when `leg == 1 && nchunk % 8 == 0`, which is
exactly the whole-tile case where every k-tile is full and the row stride is 16-B aligned. Tail
shapes keep the existing `TAIL8` / generic tail instantiations; LEG 2/4 are untouched.

### 2.3 Rejected variants (measured, not shipped)

- **Integer post-correction** (keep B uncentered, subtract `8/16 * ssum` from the int32 MMA result
  before the f32 scale): bit-exact in principle, but 7B Q4_0 fell to **3,855.1 tok/s (0.9632×
  pre-#1039)** — the 32 per-kd integer corrections cost more than the pre-MMA centering saved.
- **`FULL` on Q5_0 (LEG=3)**: `FULL` + SWAR measured **25,657.5 / 25,725.5 tok/s** on 0.6B Q5_0
  against **26,298.6 / 26,326.5** for SWAR-only (two independent five-round runs; binary
  `f862e715…` in `/tmp/1065-bin/minfer-full`). Q5_0 keeps SWAR only; the queued tail body is
  still used for Q5_0's whole-tile shapes.

## 3. GB10 results

`scripts/bench_cells/1065-q40-centering-gb10.toml`, 5 strict alternating `pp2048` rounds,
`minfer_n=0`, GB10 idle; 55 cell runs + 9 identity runs, 0 command/provenance failures, 0 bar
misses (`--strict-bars`). Binaries: pre-#1039 `26ed27c8…` (`2c1a41c`), base `48449329…` (`d06cb8f`),
candidate `d48ccc5a…`.

| cell | pre-#1039 | master base | **candidate** | cand/base | cand/pre | separated vs base |
|---|---:|---:|---:|---:|---:|---|
| **7B Q4_0** | 4,005.0 | 3,951.9 | **4,008.0** | **1.0142×** | **1.0008×** | yes |
| 0.6B Q4_0 | 27,095.8 | 27,157.8 | **27,242.2** | 1.0031× | 1.0054× | no (overlap) |
| 0.6B Q5_0 | 25,621.7 | 26,113.2 | **26,134.5** | 1.0008× | 1.0200× | no (overlap) |
| 0.5B Q4_0 f16-KV | — | 31,038.8 | **31,388.0** | 1.0112× | — | yes |

Round detail — 7B Q4_0: pre-#1039 4,009.8, 4,005.8, 4,000.7, 4,005.0, 3,988.2; base 3,952.3,
3,959.7, 3,951.9, 3,938.2, 3,947.3; candidate 4,017.6, 4,008.0, 3,994.6, 3,990.7, 4,011.6.
0.6B Q4_0 candidate 27,228.5, 27,339.3, 27,242.2, 27,391.8, 27,062.8; Q5_0 candidate 26,134.5,
26,225.0, 26,085.5, 26,225.9, 26,061.9; 0.5B f16-KV base 31,089.4, 30,964.1, 31,009.7, 31,205.6,
31,038.8 vs candidate 31,379.2, 31,388.0, 31,522.9, 31,331.4, 31,891.8.

The pre-registered bars (7B: candidate/pre ≥0.995 and candidate/base ≥1.0; 0.6B: candidate/pre
and candidate/base ≥0.995; 0.5B: candidate/base ≥0.995) all pass. The candidate's 7B range
overlaps pre-#1039's, so the claim is recovery to parity within run spacing, not a
regression-free margin over pre-#1039.

## 4. GB10 11-cell regression matrix

`scripts/bench_cells/1022-regression-gb10.toml`, baseline master `d06cb8f` (`48449329…`) vs
candidate `d48ccc5a…`, same 5 alternating rounds, `--strict-bars`; all 11 bars pass (0 misses):

| cell | baseline (tok/s) | candidate (tok/s) | cand/base | separated |
|---|---:|---:|---:|---|
| 0.6B Q8_0 | 26,912.9 | 27,002.5 | 1.0033× | no |
| 0.6B Q4_K_M | 26,968.2 | 26,983.8 | 1.0006× | no |
| 0.6B Q6_K | 25,637.7 | 25,659.2 | 1.0008× | no |
| 0.6B Q5_K_M | 22,330.6 | 22,376.8 | 1.0021× | no |
| 0.6B Q4_0 | 26,843.0 | 26,996.0 | 1.0057× | no |
| 0.6B Q4_1 | 26,765.2 | 26,688.9 | 0.9971× | no |
| 0.6B Q5_0 | 25,842.3 | 26,185.3 | 1.0133× | no |
| 0.6B Q5_1 | 25,352.4 | 25,255.0 | 0.9962× | no |
| 7B Q4_K_M | 4,038.1 | 4,034.5 | 0.9991× | no |
| 7B Q5_K_M | 3,375.8 | 3,376.9 | 1.0003× | no |
| **7B Q4_0** | 3,932.8 | **3,990.9** | **1.0148×** | **yes** |

The non-legacy K/Q8 cells sit within ±0.35 %, the untouched Q4_1/Q5_1 cells within ±0.4 % (ranges
overlap; no default/gate change), and 7B Q4_0 is the one separated gain (+1.48 %); 0.6B Q5_0 gains
1.33 % from SWAR alone.

## 5. Validation

- **Parity** (`cuda_prefill_mmq_parity`, GB10): PASS on the full/tail shape set (256/512/1024/2048/
  3584 full plus 896/288/640 tails; raw vs generic bitwise equality for all four legacy types).
  The FULL path is exercised by the whole-256 shapes, the SWAR path by both full and tail shapes.
- **Greedy identity** (134-token prompt, 20 tokens): base == candidate == generic for 0.5B Q4_0
  f16-KV (`c2d974c5…`), 0.6B Q4_0 (`6124dbcb…`) and 0.6B Q5_0 (`66570cd2…`).
- **Mutations** (each caught by `cuda_prefill_mmq_parity`, rc=101): (1) Q4_0 SWAR multiplier
  `0x1E` → `0x1D` fails at `mmq_w40_raw_nb_legacy: max diff 8.884048 at 1952`; (2) FULL staging
  reads the previous k-tile (`kt == 0 ? 0 : kt - 1`) → fails at `mmq_w40_raw_nb_legacy: max diff
  11.0166 at 4443`. The second mutation is on the FULL branch only, so it also proves the parity
  gate's whole-256 shapes execute the FULL kernel. Restored code passes the full suite above.
- **Full suite**: `scripts/cuda_test.sh` on GB10 — **687 / 0 / 22** engine lib, **901 / 0 / 63**
  across all targets (15 targets; CLI bin 168 / 35, integration 46 / 0 / 6). No test count moved.
- **Doc/audit gates**: `bench_matrix.py --selftest` 0 failures (new fixture parses),
  `check_cuda_launch_returns` 168 sites (+1 FULL site), `check_docs_links`, line anchors, counts,
  hashes, anchor drift, status, baselines, support matrix, ADR, env vars, dead-code annotations all
  pass; mdBook builds 357 pages and book links/coverage pass.
- **A2000**: `nuc11btmi7` was unreachable (`no route to host` on both 192.168.2.45 and .245) during
  this measurement window, so A2000 parity/identity/regression were not re-run. The change is
  arithmetic-identical on paper and in the GB10 bitwise parity gate; #1065's acceptance names the
  GB10 regression matrix and parity/identity, both green here. A2000's post-#1039 parity and
  greedy identity remain the record-191 measurement; a cross-GPU re-run can be done when the box
  is next reachable.
- **No default, gate, format or tolerance changed**; `MINFER_MMQ_LEGACY_NB` / mode-1/mode-2
  policy, launch site token (`launch:mmq_raw_nb_bt`), and memory footprint are unchanged.

## 6. Scope, artifacts, follow-up

- Files: `src/cuda/kernels/mmq_nb.cu` (SWAR helper + `FULL` branch + launcher selection),
  `scripts/bench_cells/1065-q40-centering-gb10.toml`, `scripts/bench_matrix.py` (selftest),
  `tests/fixtures/cuda_launch_sites.tsv` (168 sites, +1 FULL launch), and the docs record/index/
  campaign/design/tutorial anchor updates.
- Artifacts: `/tmp/1065-bin/` (`minfer-{base,pre1039,1065,intcorr,full}`), `/tmp/bench-1065/`
  (fixture summary/rounds/identity logs), `/tmp/bench-1065-reg/` (regression summary/rounds),
  `/tmp/1065-final.patch`, and the per-variant summaries `/tmp/1065-{full,final-cells,confirm,
  intcorr,identity}/`.
- Follow-up: none opened. Q5_0's `FULL` regression is a rejected experiment, not a defect; its
  SWAR result is +1.0–2.0 % over pre-#1039 in these cells. #1065 closes with this record;
  #1069–#1072 remain as previously scoped.

<- [195 · 0.5B tail residual](./195-05b-tail-p3-fusion-staging.md) ·
[Index](./index.md) · [#1065](https://github.com/yusiwen/minfer/issues/1065) ·
[#1039](https://github.com/yusiwen/minfer/issues/1039) ·
[#1064](https://github.com/yusiwen/minfer/issues/1064)
