# 220 · #1143 — Q4_K decode geometry at `od = 1024`: microbenchmark and negative result (CLOSED, no repo change)

> **Result**: every geometry and load-shape direction for Q4_K decode was measured on the 130-forward
> node trace and none beats the existing kernels on the `od = 1024` group as a whole. The baseline
> `od = 1024` group runs **357–360 µs/token = 183–185 GB/s** (decimal bytes; **193–194 GB/s** on
> record 215's MiB-style accounting) and Q4_K total **1074–1080 µs/token = 199–200 GB/s** (209–210).
> The only shape with geometry headroom is `k` (68.8 → 56.0 µs/token, 1.23×); taking it leaves the
> group at ~191 GB/s and Q4_K total at ~202 GB/s, and a projected end-to-end gain of ~0.5 %
> (bar ≥ 1.02). No code, test, default or launch site changed; the existing path is kept, and the
> remaining lever is a Q4_K decode dense split layout filed as
> [#1151](https://github.com/yusiwen/minfer/issues/1151).
> **Bar** (pre-registered in [#1143](https://github.com/yusiwen/minfer/issues/1143), 2026-12-28):
> kernel-level Q4_K `od = 1024` group ≥ **220 GB/s** (from ~191) and/or Q4_K total ≥ **220 GB/s**
> (from ~199); end-to-end Qwen3-0.6B Q4_K_M `tg128` candidate/baseline ≥ **1.02**; controls
> (Qwen3 Q8_0, 0.5B, 7B Q4_K_M, 14B Q4_K_M, prefill) ≥ 0.99; bitwise if accumulation order is
> preserved. Verdict: **MISSED** (do not land; record the negative result and keep the existing path).
> **Commit**: no repo change (this docs record only). **Date**: 2026-12-28.
> **Box**: `dgxspark` (aarch64, GB10 sm_121, 48 SMs, driver 580.196.07, CUDA 13.0, Rust 1.100.1),
> Qwen3-0.6B Q4_K_M (`b172ec24…`), f16 KV, `n_ctx = 4096`, default env.

## 1. Background — where things stood

After #1108 (record 215) and #1109 (record 216), Qwen3-0.6B Q4_K_M decode streams 112 Q4_K matmuls
and 29 Q6_K matmuls per token. The Q6_K side reaches ~235 GB/s (29 launches, 175.8 MB/token,
including the tied `lm_head` at ~241 GB/s), while the Q4_K side runs ~199 GB/s over 214.70 MB:
56 of its launches are the `od = 1024` group (`k` 14 × 1024×1024, `o` 28 × 1024×2048, mixed-layer
`ffn_down` 14 × 1024×3072; **66.06 MB/token**), and the other 56 are the `r8` group
(`q` 14 × 2048×1024, fused `qkv` 14 × 4096×1024, fused gate+up 28 × 6144×1024; 148.64 MB/token).

#1108's half-warp `q4_k_q8_mmvq_r8` (16 rows per 256-thread block, 16 lanes per row) wins the
`r8` group by 1.26–1.29×, but at `od = 1024` it produces only `1024/16 = 64` blocks on 48 SMs and
loses to the one-row 1024-block launch (`q4_k_q8_mmvq_v2`); the recorded `r8` gate is therefore
`id % 256 == 0 && id <= 1024 && od >= 2048` (`CudaState::q4k_r8_eligible`). Record 215's block-128
one-row variant was also slower on the group. #1143 asked whether a middle geometry (more blocks
than `r8`, more active lanes than one-row), split-K, or a decode dense split layout could close the
gap.

**Byte-accounting correction.** Record 215's weight table printed decimal MB as "MiB" (66.0 for
66.06 MB, 214.6 for 214.70 MB), and #1143 multiplied those figures by 1.0486 when quoting GB/s.
The issue's "191 / 208 / 199 GB/s" are the true rates 182.6 / 198.3 / 190.2 GB/s × 1.0486 under
record 215's own window (0.3618 / 0.7495 / 1.129 ms). This record reports **decimal GB/s** (bytes
from the GGUF layout: 144 B per 256-weight Q4_K super-block) and adds the record-215 accounting in
parentheses where it helps compare with the issue text.

## 2. Principle — the GPU mechanism

The baseline kernel set already sits near the streaming rate this access pattern can reach. Fitting
`t_launch = a + bytes / BW` to the one-row `o` (1.18 MB, 6.12 µs/launch) and `r8` gate+up
(3.54 MB, 16.63 µs/launch) points in the final window gives **BW ≈ 225 GB/s** and **a ≈ 0.86 µs**;
`qkv` (11.58 vs 11.37 µs predicted) and `down` (8.46 vs 8.74) fit within a few percent. The measured
pure streaming ceiling on this GB10 is 249.4 GB/s (record 215 §1.3), so the remaining headroom in
the marginal rate is ~10 %, and the 56 small launches of the `od = 1024` group pay 56 × ~0.8 µs
≈ 45 µs/token of fixed cost — 12 % of the group's 357 µs.

Geometry can only change occupancy and block balance:
- one-row `q4_k_q8_mmvq_v2` launches 256 threads per block but only `npair = id/64` lanes are active
  (`id = 1024`: 16 lanes; `id = 2048`: 32; `id = 3072`: 48 across two warps), and 40 registers/thread
  allow 6 blocks/SM — so at `id = 1024/2048` just 6 active warps per SM run;
- `r8` packs 16 rows per block, 16 lanes per row (all lanes active) and reaches 48 active warps/SM
  on `r8`-group shapes, which is why it wins at `od >= 2048`;
- a middle geometry (16 lanes per row with `R` rows/block, or 32 lanes per row with rows packed
  into warps) must therefore keep the **same accumulation order** as one-row v2 to stay bitwise.
  The one-row v2 block reduction is a full-warp xor tree (16,8,4,2,1) per 32-pair group, followed
  by an ascending sum of warp sums; a 16-lane half-warp kernel groups by 32-pair chunks and reduces
  with 8,4,2,1, which reproduces that tree, and a warp-per-row kernel reproduces it directly.

The measured result is that these re-packings do **not** beat the baseline on `o`/`down`: the
kernel is not short of active warps there (the one-row path already launches 1024 blocks), and
changing the row/lane mapping changes nvcc's load scheduling enough to cost more than the extra
occupancy gains. The load-instruction experiments point the same way: removing the q8 activation
loads, or merging the eight header/scale loads into one `uint4` (28 → 21 LDG), both made the
kernel **slower**, because the compiler delayed the remaining loads behind a dependency branch
(§3.3).

## 3. Implementation — prototypes measured, none landed

The measurement harness is record 215's: `nsys profile -t cuda --cuda-graph-trace=node` over
`MINFER_BENCH_WARMUP_MS=0` `bench -p 0 -n 64 -r 1` (130 decode forwards), `nsys export --type sqlite`,
then grouping the 112 Q4_K launches per forward by the GGUF layer pattern (homogeneous layers 3, 4,
6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22 launch qkv-concat, o, gate+up, down; mixed layers launch
q, k, o, gate+up). `k` is the only shape whose geometry is not already the best of those measured.

### 3.1 Design choices (the prototypes and why each was rejected)

| candidate | geometry / mechanism | best measured result | verdict |
|---|---|---|---|
| one-row v2 (baseline) | grid = `od`, 256 thr, `npair` active lanes, block reduce | `o` 6.12 µs, `down` 8.46 µs, `k` 4.91 µs | kept |
| half-warp `r8` (baseline, `od >= 2048`) | 16 rows/block, 16 lanes/row | `q/qkv/gu` 6.49 / 11.58 / 16.63 µs | kept |
| rows-per-block 16-lane (`rpb` 1–16) | `16·R` threads, half-warp rows, grouped 32-pair reduction | `k` 4.12–4.25 µs (**1.16–1.19×**), `o` 7.19–7.34 (+18–20 %), `down` 10.34–10.55 (+22–25 %) | rejected: half the active lanes on `id >= 2048` |
| warp-per-row packed (`R` 1–8) | 32 lanes/row, `ceil(npair/32)` warps, rows/block | `o` 7.08–7.30 (+16–19 %), `down` 10.10–10.36 (+19–22 %), `gu` 494–506 vs 466 (+6–9 %) | rejected |
| block-parametric one-row (32/64/128/256 thr, dynamic warp reduce) | same mapping, `blockDim.x` stride | gu 491–689 µs vs 466 (+5–48 %); dynamic reduce unrolled into a long epilogue | rejected |
| shared-memory-staged q8 activation | pair-packed x in smem, warp-per-row `R` 1–8 | all-Q4_K 1251–1548 µs vs 1066–1079 (+16–45 %) | rejected: staging loop + `div 10` overhead |
| compile-time-`npair` templated (NP 16/32/48, 16 or 32 lanes/row, `R` 1–8) | unrolled 32-pair groups, no loop / no barrier | `k` 3.91–4.00 µs (**1.23–1.26×**), `o` 6.96–7.25 (+14–18 %), `down` 9.9–10.5 (+17–24 %), `gu` 486–511 vs 466 | rejected except `k` |
| packed 16 B block header | one `uint4` for d/dmin/scales; LDG 28 → 21 | all-Q4_K 1277 vs 1075–1080 (+18.7 %); `k` +34 %, `o` +36 % | rejected (dependency chain, §3.3) |
| no-x probe (weights only) | v2 body with pseudo x (timing only) | 48 regs → 5 blocks/SM; +12–14 % slower | diagnostic only |
| split-K over `id` (2 blocks + reduce) | more blocks for o/down, deterministic reduce | not implemented | rejected by analysis: the one-row path already has 1024 blocks; the extra reduction launch costs about as much as the ~0.8 µs/launch fixed term, and the accumulation-order change would trade bitwise for a tolerance class |

The **only** shape that gains from geometry is `k`: the templated NP = 16, 16 lanes/row, one row per
16-thread block (`R = 1`) runs 3.91 µs/launch (56.0 µs/token) against 4.91 µs (68.8 µs/token), and
rows-per-block `R = 2` gives 58.6 µs/token. Combining that with the unchanged baseline kernels for
the other five shapes projects Q4_K total at **1064 µs (201.7 GB/s)** and the od=1024 group at
**345.9 µs (191.0 GB/s)** — still below every #1143 bar, and worth ~13 µs/token ≈ 0.5 % end-to-end.
That is below the pre-registered ≥ 1.02 and does not justify a new kernel/launch site.

### 3.2 Key code — measurement grouping (the only "implementation" that survived)

The prototype kernels were bitwise by construction (same per-pair dp4a work, same group order), which
lets the measurement be a pure performance comparison. The grouping script reproduces the GGUF layer
pattern and checks every launch's `gridX`/`blockX` against the expected geometry:

```python
HOM = {3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22}   # attn_v and ffn_down are Q4_K
GROUPS = []
for i in range(28):
    if i in HOM:  GROUPS += [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072)]
    else:         GROUPS += [(2048, 1024), (1024, 1024), (1024, 2048), (6144, 1024)]
assert len(GROUPS) == 112
# per forward: zip(frame's q4_K launches, GROUPS); bytes = od * (id // 256) * 144
```

The prototype source was not committed; its diff (prototype kernels, env probes, parity tests) is
kept at `/tmp/1143/proto-final.diff` and the nsys captures at `/tmp/1143/nsys/`.

### 3.3 Pitfalls (compiler behaviour dominated the measurements)

- **LOAD count is not the lever.** Merging the 16-byte header (`d`, `dmin`, 12 scale bytes) into one
  aligned `uint4` reduced `q4_k_q8_mmvq_v2` from 28 to 21 LDG (232 → 240 SASS instructions, still
  40 regs) and made it **34 % slower** on `k` and 18 % slower overall. The SASS shows why: the
  header `LDG.128` sits at the loop head behind a branchy `c < 2` extraction block, so the 18 q8
  loads and 2 weight `LDG.128` were issued only after the header load returned. The baseline's
  predicated byte loads kept all loads straight-line and independent.
- **Register count changes occupancy.** The no-x probe reached 48 regs (5 blocks/SM instead of 6) and
  was 12–14 % slower — a warning that the 39–40-register budget is load-bearing.
- **Dynamic reductions bloat the epilogue.** `mmvq_block_reduce_dyn`'s runtime warp count made nvcc
  unroll a 16-way shared-memory combine (29 LDS, 480 instructions for a warp-per-row kernel), which
  cost 5–48 % on one-row-shape launches.
- **Window noise is ±3 %.** The first capture of a session ran the group at 366 µs and Q4_K at
  1109.8 µs; later clean windows measured 357–360 and 1074–1080 µs for the identical binary. Every
  comparison here used a baseline capture in the same window, twice.
- **MB vs MiB.** Record 215's "MiB" weights were decimal MB; the issue's GB/s figures inherited a
  1.0486× inflation. The acceptance thresholds are unaffected, but the "from ~191" baseline was
  really 182.6 GB/s.

## 4. Verification

- **Method check**: the grouping script asserts 112 Q4_K launches/forward and checks `gridX`/`blockX`
  per shape; all captures had 130 forwards and zero anomalies. Baseline `k/o/down` times reproduce
  record 215's per-shape table within ~1 % after clock normalisation.
- **Bitwise**: each prototype kernel was compared to the baseline by `MINFER_GRAPH_DUMP` on
  Qwen3-0.6B Q4_K_M (`--greedy`, 24–128 tokens): 1677/1677 files (warp-per-row, 128 steps),
  429/429 (templated, 32 steps) and 325/325 (packed header, 24 steps) were **byte-identical**,
  including all logits and all 28 layers' KV. So the numbers above are performance-only; no
  tolerance class was needed for the geometry candidates.
- **Baseline/reference**: baseline is the unmodified `minfer-base` binary built from master
  `26dcc07` (sha256 `368a392e…`); all candidates link the default environment.
- **No source change landed**: `scripts/cuda_test.sh`, `real_model_gates.sh`, sanitizer and issue162
  runs are unchanged from the last landed state (GB10 **937 / 0 / 64**, A2000 **939 / 0 / 65**;
  launch sites 190) and were not re-run for a docs-only record. Doc gates (`build_book.sh`,
  links/anchors/pins/hashes/counts/coverage) are the PR's CI job.
- **A2000**: not measured (no kernel to verify); the recorded Q4_K floor stays 2048 and the
  follow-up #1151 requires the A2000 smoke run if a plane lands.

## 5. Results

Final microbench window (two baseline and two candidate captures; per-token means):

| Q4_K shape (launches/token) | bytes/token | baseline µs/token | baseline GB/s (true / record-215) | best geometry µs/token |
|---|---:|---:|---:|---:|
| k 1024×1024 (14) | 8.26 MB | **68.8** | 120.0 / 125.9 | **56.0** (templated NP16, R1) — 1.23× |
| o 1024×2048 (28) | 33.03 MB | **171.4** | 192.7 / 202.1 | 197.6 (templated) — baseline wins |
| down 1024×3072 (14) | 24.77 MB | **118.5** | 209.1 / 219.2 | 144.9 (templated) — baseline wins |
| **od = 1024 group (56)** | **66.06 MB** | **357.2–360.2** | **183.4–184.9 / 192.3–193.9** | 345.9 (k only) → 191.0 / 200.3 |
| q 2048×1024 (14) | 16.52 MB | **90.8** | 181.9 / 190.7 | 93.2 (rows) — baseline wins |
| qkv 4096×1024 (14) | 33.03 MB | **162.1** | 203.8 / 213.7 | 166.3 (rows) — baseline wins |
| gate+up 6144×1024 (28) | 99.09 MB | **465.6** | 212.8 / 223.1 | 472.7 (rows) — baseline wins |
| **r8 group (56)** | **148.64 MB** | **716.6–720.3** | **206.4–207.4 / 216.4–217.5** | baseline wins |
| **Q4_K total (112)** | **214.70 MB** | **1073.8–1080.4** | **198.7–199.9 / 208.4–209.6** | 1064–1067 (k only) → 201.2–201.7 / 211.0–211.5 |

Bars, same-window accounting: `od = 1024` group reaches 191 GB/s (bar ≥ 220; true or record-215
accounting both missed), Q4_K total 202 GB/s (bar ≥ 220; missed), and the end-to-end projection is
≈ 1.005× (bar ≥ 1.02; missed). The existing path is therefore kept unchanged: no regression on the
`r8` group or on 7B/14B/0.5B, which never enter these kernels.

**What would change the answer.** The baseline's marginal rate is ~225 GB/s against a 249.4 GB/s
ceiling, and the gap is the weight access pattern: each 32-lane `LDG.128` touches 16-byte halves of
32-byte sectors spread over eight 144-byte blocks. A decode dense split layout — per-row
`[qs: nbe·128 B][sc: nbe·16 B]`, 32-byte-aligned qs chunks — lets one `LDG.256` (verified
`LDG.E.ENL2.256` on sm_121) fetch a whole 64-element pair per lane with 1024 contiguous bytes per
warp, and one `LDG.128` fetch the shared header. That is the Q6_K `dpl` lever (record 76: +5.5 % on
14B, +7.7 % on 7B) and is filed as **#1151**.

## 6. Lessons

1. **Measure the baseline in the same window** — the same binary moved 1066–1109 µs/token between
   sessions, enough to flip a 2 % bar; two baseline captures and two candidate captures per window,
   with SASS/geometry assertions, made the comparisons trustworthy.
2. **Load count and occupancy are not predictors on this kernel** — 21 LDG was 19 % slower than 28
   LDG, and a 48-register probe lost 13 % to one block of occupancy; nvcc's scheduling and the
   dependency graph decided the outcome.
3. **Check the byte accounting before quoting bandwidth** — "MiB" labels on decimal MB inflated the
   issue's baseline by 4.9 %; the true rates are 182.6 / 198.3 / 190.2 GB/s under record 215's window.
4. **A layout change is the next lever, not another geometry** — geometry is exhausted for `o`/`down`
   at `od = 1024`; the remaining 10 % to the streaming ceiling needs the weight access pattern to
   change, and the plane's memory cost (± one Q4_K weight copy) must be budget-gated and measured
   before wiring.
