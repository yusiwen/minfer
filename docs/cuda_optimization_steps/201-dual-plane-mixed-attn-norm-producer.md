# 201 · #1090 — dual-plane mixed attention-norm producer (MEASURED NO-GO, not merged)

> **Status**: ⚫ measured no-go (2026-12-21). The dual-plane mixed producer was
> implemented, tested and measured in full; the launch census improved exactly
> (`quantize_q8_0_a_swz` **24 → 0**, total launches **1188 → 1164 / 1186 →
> 1162**) and the kernel-time account saved **1.5–1.7 ms** per two passes on
> GB10 and **1.9–2.1 ms** on A2000, but the net wall gain stayed at **0.55–0.84 %**
> on the clean A2000 box (Q4_K_M 1.0084×, Q5_K_M 1.0055×) — below the
> pre-registered ≥1.010 mixed-cell target. The `--strict-bars` 0.995 floor also
> missed on the two GB10 0.5B legacy controls in the clean cells rerun (Q4_0
> 0.99371×, Q5_0 0.99010×; GB10 same-binary self-noise spans
> 0.99387–1.00940×). Per the pre-registered decision rule, the candidate
> kernel/map is **not merged** and #1090 is closed with this record as the
> durable measurement. The unmerged trial branch is
> `feat/1090-dual-plane-mixed-attn-norm` (pushed to origin for provenance; not
> merged); baseline is master `70305ac`.
>
> **Bar**: pre-registered in issue [#1090](https://github.com/yusiwen/minfer/issues/1090)
> (created 2026-12-21; plan comment before any candidate build/run): 5 strict
> alternating `pp2048` rounds on GB10 and A2000, `--strict-bars` no-regression
> floor `>= 0.995` on every cell, and **≥1.010 (≥1.0 %)** on **at least one
> mixed cell per box**. Decision rule: land only if both boxes meet the primary
> target with `bar_misses = 0`; otherwise record measured no-go and close.
> **MISSED** on A2000: Q4_K_M 1.0084×, Q5_K_M 1.0055×, so no mixed cell reaches
> 1.010. GB10's clean cells rerun reached 1.0137× on Q5_K_M and 1.0084× on
> Q4_K_M, but its 0.995 floor missed on Q4_0/Q5_0 and its same-binary noise is
> ±0.6–0.9 %, so GB10 cannot rescue the both-box condition.
>
> **Date**: 2026-12-21. **Boxes**: `nuc11btmi7` (RTX A2000 12 GB, CUDA 12.8.93)
> and `dgxspark` (DGX Spark GB10, CUDA 13.0). **Fixtures (trial branch)**:
> `scripts/bench_cells/1090-a2000.toml`, `1090-gb10.toml`. Both binaries were
> built with the pinned Rust 1.97.1.
>
> **Baseline / candidate binaries**: A2000 `fb63e7c8…` → `3a6e4cdf…` (copy of
> the #1087 candidate, source-identical to master `70305ac`); GB10 `d7bc3639…`
> → `8fb8e620…`.

## 1. Background — the residual #1087 could not reach

#1087 (record [200](./200-mixed-attn-norm-producer-fusion.md)) fused the mixed
legacy+Q8_0 `attn_norm` group for the 12 mixed layers of Qwen2.5-0.5B Hugging
Face (HF) `q4_k_m`/`q5_k_m` into a **mode-1** producer that writes f32 + `pad40_t`.
`quantize_q8_0_pad40_t` dropped 24 → 0, but `quantize_q8_0_a_swz` still ran for
the Q8_0 `attn_v` panel (24 launches), and the producer still wrote the f32
output read by v. The net wall gain was only 0–0.35 % (bar MISSED, accepted on
the launch-count/low-risk basis). #1090 asked whether one **dual-plane**
producer could remove the remaining 24 `q8a_swz` launches plus the f32
write/read and clear 1.0 % on at least one mixed cell per box. That producer
would write the transposed `pad40_t` plane and the Q8_0 panel swz plane in the
same RMSNorm pass, and skip f32 when every consumer reads a plane.

## 2. Principle — one pass, two layouts, a two-entry cache

The two consumers want different layouts of the **same** q8_0 chunks:

- legacy q/k raw-NB general matrix-multiply (GEMM) kernels read the transposed
  `pad40_t` plane (`[ntb64][nchunk_pad][2048]` qs + `[ntb64][nchunk_pad][256]`
  packed d|ssum);
- the Q8_0 panel v GEMM reads the pre-swizzled panel plane
  (`[ntb128][nktile][kdr][128][32]` qs + f32-bits scale plane).

Both planes quantize each 32-value chunk identically (same amax/127, same
rounding/clamp, same q bytes); only the store swizzle and the pad40 `ssum`/half
scale differ. The candidate therefore computes the normalized values once per
row, quantizes each 32-value chunk once in an 8-lane group, and writes both
layouts (plus the f32 row in mode 1). It zero-fills every padded row and chunk
exactly like the two standalone prepasses.

The single-entry `MmqCache` was extended with a dedicated swz plane
(`buf_swz_qa8`/`buf_swz_sda` plus `swz_*` cache fields) so one producer record
serves both q/k (transposed hit) and v (swz hit). Mode 2 (skip f32) is gated by
the q8_0 panel skip helper (`mmq_q80_swz_skip_f32_enabled`: mode 2 requested,
panel fusion enabled, no legacy prefill, no dump/trace/live reader) instead of
the K-quant `nb_bt_only` proof, because the strict mixed map itself proves every
consumer reads a plane. It does **not** require `nb_bt_only` (a mixed model
cannot satisfy it). A mode-2 request with a reader degrades to mode 1.
Panel-off, missing pad48 or `MINFER_MMQ_Q80_PANEL=0` falls back to the #1087
legacy mode-1 producer (f32 + pad40) and the Q8_0 native path.

## 3. What was built (candidate branch, not merged)

- **Kernel** (`src/cuda/kernels/mmvq_aquant.cu`): new
  `rms_norm_quant_dual_f32_t<SKIP_F32>`: one warp per row, with RMSNorm phase 1
  identical to `rms_norm_quant_swz`; phase 2 writes both planes with one
  quantization per chunk. Template instantiations mode 1 (`<false>`, f32
  written) and mode 2 (`<true>`, f32 skipped). It zero-fills pad40 tail chunks
  to `nchunk_pad` and swz padded chunks to `nktile*kdr`, and guards pad40 writes for
  rows outside `ntb64*64`. New launch sites `rms_norm_quant_dual_f32_t` and
  `rms_norm_quant_dual_nw_f32_t`; launch-site fixture 180 → 182.
- **Host / cache** (`src/cuda/methods/mmq_quant.rs`, `src/cuda/methods.rs`,
  `src/cuda.rs`): `rms_norm_quant_dual` / `rms_norm_quant_dual_nw`,
  `record_mmq_cache_dual`, two dedicated `StreamScratch` planes, and the
  `mmq_quantize_a_swz` hit path validating either the dedicated or the legacy
  `buf_qa8_t` swz buffers. Mode-2 dead-write guards are unchanged.
- **Graph** (`src/graph/cuda_backend.rs`): new `fused_a_dual` map (RmsNorm only).
  It requires the #1087 legacy-before-Q8_0 window plus `d % 128 == 0`, every
  Q8_0 consumer panel-ready (`in_dim % 32 == 0`, registered pad48 plane), panel
  fusion enabled, and the producer not a graph output. `dual_producer_mode`
  selects 2 / 1 / 0 using the q8_0 skip gate. Host RmsNorm dispatch tries dual
  first and falls back to the mode-1 legacy producer on plane OOM. SwiGLU is
  unchanged: no mixed SwiGLU group exists in the measured cells, and no dual
  SwiGLU kernel was written.
- **Tests/fixtures**: kernel byte-identity (896/640/512 × KDR 4/8, partial
  64/128-token tiles, both modes) vs both standalone prepasses; two-entry cache
  hit/refusal test; map strictness + reader-gate test; dual-aware dispatch
  (mode 0/1/2, reader degradation, panel-off legacy fallback); updated
  `scripts/bench_cells/1090-{gb10,a2000}.toml` and `bench_matrix.py` selftests.

No env default, quantization format, weight-registration gate,
`kquant_skip_consumer_ready`, or `Q8OUT` change was made.

## 4. Pre-registered bars and decision

Registered in [#1090](https://github.com/yusiwen/minfer/issues/1090) before any
candidate build/run (2026-12-21): 10 cells, 5 strict alternating `pp2048`
rounds, f16 key-value (KV). Per-cell floor `>= 0.995`; primary target `>= 1.010`
on at least one mixed cell per box. Land only if both boxes meet the primary
target with `bar_misses = 0`; otherwise record a measured no-go with attribution
and close. Fixtures encode the 0.995 floor; the `>= 1.010` target is checked from
the summary ratios and this record, exactly as #1087 did.

## 5. Measurements

### 5.1 Primary A/B (`pp2048`, 5 rounds, medians in tok/s)

**A2000** (clean run; `/home/yusiwen/nuc11-1090/bench-1090-a2000`):

| cell | baseline | candidate | ratio | bar 0.995 |
|---|---:|---:|---:|---|
| Q4_0 | 16,511.7 | 16,499.3 | 0.9992× | pass |
| Q5_0 | 15,383.7 | 15,383.4 | 1.0000× | pass |
| Q5_1 (f6 ref) | 14,937.9 | 14,938.8 | 1.0001× | pass |
| **Q4_K_M** | 15,305.1 | 15,433.2 | **1.0084× (+0.84 %)** | pass (separated) |
| **Q5_K_M** | 14,980.1 | 15,062.6 | **1.0055× (+0.55 %)** | pass |
| 0.6B Q4_0 | 12,955.3 | 12,947.4 | 0.9994× | pass |
| 0.6B Q5_1 | 11,887.0 | 11,854.5 | 0.9973× | pass |
| 0.6B Q5_K_M | 12,085.3 | 12,064.3 | 0.9983× | pass |
| 0.6B Q8_0 | 13,688.9 | 13,665.8 | 0.9983× | pass |
| 7B Q4_0 | 1,447.8 | 1,447.4 | 0.9997× | pass |

`bar_misses = 0` at the 0.995 floor. **Primary target MISSED**: neither mixed
cell reaches 1.010. Q4_K_M's +0.84 % is separated (range non-overlap, and
above the 0.9966–1.0006× same-binary noise). Q5_K_M's +0.55 % is not separated.

**GB10** (clean cells-only rerun after two host-interference-contaminated
attempts; `/tmp/bench-1090-gb10-clean2`):

| cell | baseline | candidate | ratio | bar 0.995 |
|---|---:|---:|---:|---|
| Q4_0 | 32,351.0 | 32,147.5 | 0.9937× | **FAIL** |
| Q5_0 | 30,332.9 | 30,032.6 | 0.9901× | **FAIL** |
| Q5_1 (f6 ref) | 32,871.9 | 32,905.0 | 1.0010× | pass |
| **Q4_K_M** | 30,265.2 | 30,518.9 | **1.0084× (+0.84 %)** | pass |
| **Q5_K_M** | 32,609.0 | 33,054.5 | **1.0137× (+1.37 %)** | pass |
| 0.6B Q4_0 | 28,299.7 | 28,339.7 | 1.0014× | pass |
| 0.6B Q5_1 | 26,299.2 | 26,476.9 | 1.0068× | pass |
| 0.6B Q5_K_M | 25,256.5 | 25,381.8 | 1.0050× | pass |
| 0.6B Q8_0 | 26,915.7 | 27,044.8 | 1.0048× | pass |
| 7B Q4_0 | 4,026.8 | 4,030.4 | 1.0009× | pass |

GB10's primary target is met in ratio terms by Q5_K_M (1.0137×), but the 0.995
floor fails on two 0.5B legacy controls, and the host's self-noise spans
0.9939–1.0094× (see §6.1). No GB10 claim is therefore separated. The prior full run
(`/tmp/bench-1090-gb10-clean`) showed 13k–22k tok/s rounds on both arms from
external host load; those rounds are recorded as contaminated and not used for
the table above. The first full run was also discarded because the operator's
own SASS dump overlapped it.

### 5.2 Launch census (two passes, `MINFER_BENCH_WARMUP_MS=0`, both boxes)

| family | Q4_K_M baseline | Q4_K_M candidate | Q5_K_M baseline | Q5_K_M candidate |
|---|---:|---:|---:|---:|
| `quantize_q8_0_a_swz` | 24 | **0** | 24 | **0** |
| `rms_norm_quant_f32_t` | 94 | **70** | 94 | **70** |
| `rms_norm_quant_dual_f32_t` | 0 | **24** | 0 | **24** |
| `quantize_q8_0_pad40_t` | 0 | 0 | 0 | 0 |
| `rms_norm_f32` | 0 | 0 | 0 | 0 |
| `fa_prefill_kv` | 48 | 48 | 48 | 48 |
| **total launches** | **1188** | **1164** | **1186** | **1162** |

All four nsys cases per box matched the fixture expectations (`expect=PASS`).

### 5.3 Why the launch win is only ~0.7–0.8 % on A2000

Kernel time (ms, two passes, same nsys runs):

| box / cell | baseline mixed producer | baseline `q8_a_swz` | candidate dual | net kernel saving |
|---|---:|---:|---:|---:|
| A2000 Q4_K_M | 2.951 | 0.973 | 1.819 | **2.105 ms** |
| A2000 Q5_K_M | 2.789 | 0.975 | 1.827 | **1.937 ms** |
| GB10 Q4_K_M | 1.679 | 0.516 | 0.688 | **1.507 ms** |
| GB10 Q5_K_M | 1.947 | 0.450 | 0.681 | **1.716 ms** |

A2000 two-pass prefill is ~268 ms (Q4_K_M) / ~273 ms (Q5_K_M), so the kernel
saving is only **0.79 % / 0.71 %**: real, but below 1.0 %. The dual kernel
itself still costs 1.82 ms for 24 launches (~76 µs each). It reads 7.3 MB of
x and writes 5.2 MB of planes per layer, so even eliminating the f32 write and
the `q8_a_swz` pass leaves a large memory-bound floor. Other A2000 kernels also
drifted upward in the candidate nsys runs (`mmq_raw_nb_bt` +2.4 ms Q4_K_M,
+6.9 ms Q5_K_M; `fa_prefill_kv` +0.7–1.4 ms; `q6k` +0.6–1.5 ms), which is why
Q5_K_M's wall gain (+0.55 %) is below its kernel saving (+0.71 %). GB10's
two-pass prefill is ~125–135 ms, so its 1.5–1.7 ms kernel saving is 1.1–1.4 %,
consistent with the GB10 ratios. GB10's noise floor makes that unseparable.

This is the honest limit of the lever: **the launch-count/bytes win is exact,
but the fused producer cannot make the remaining q8_0 panel work cheap enough
for a ≥1 % wall gain on the clean A2000 box**. Pushing A2000 from +0.84 % to
+1.0 % would require the dual kernel to cost ≤1.2 ms (from 1.82 ms) or another
independent saving in the mixed group. The former is close to the memory-bound
floor, and the latter is not in this issue.

## 6. Supporting evidence

### 6.1 Same-binary self-noise (candidate vs candidate, 5 rounds)

- **A2000** (`/home/yusiwen/nuc11-1090/noise-1090-a2000`): 0.99656–1.00064×;
  mixed Q4_K_M 0.99988×, Q5_K_M 1.00047×; all `separation=false`. This makes
  Q4_K_M's +0.84 % and Q5_K_M's +0.55 % real effects on A2000, and all control
  deltas (0.9973–1.0001×) noise.
- **GB10** (`/tmp/noise-1090-gb10`): 0.99387–1.00940×; mixed Q4_K_M 1.00024×,
  Q5_K_M 1.00940×; all `separation=false`. GB10's noise floor is wide enough
  to swallow ~±1 % on controls. The primary-run Q4_0/Q5_0 dips and the
  Q5_K_M mixed ratio are within/at its edge and not separated.

### 6.2 Regression matrices (5 strict alternating rounds, separate fixtures)

- **A2000** 5-cell (`1074-regression-nuc11.toml`): **0.99861–1.00041×**,
  `bar_misses = 0` (0.99 bars).
- **GB10** 11-cell (`1022-regression-gb10.toml`): **0.99450–1.00592×**,
  `bar_misses = 0` (0.98 bars); within the GB10 self-noise span.

### 6.3 Identity

All four arms (baseline / candidate / `MINFER_MMQ_A_FUSE=1` / `=0`), both
boxes, 155-token prompt, 20 greedy tokens, seed 42: Q4_0
`c2d974c5…`; Q5_0 / f6 Q5_1 / Q4_K_M / Q5_K_M all `581f1aff…`; every arm
matches its baseline on both boxes. `identity_failures = 0`.

### 6.4 SASS / codegen

- **Existing producers/functions unchanged**: every `mmvq_aquant.cu` function
  (13 producer/kernel functions: `rms_norm_quant_*`, `swiglu_quant_*`,
  `quantize_q8_0_pad40*`, `quantize_q8_0_a_swz`) is byte-identical between
  baseline `d7bc3639…` and candidate `8fb8e620…` on both **sm_121** and
  **sm_86**. On sm_121 all 219 common functions are identical. On sm_86 four
  unrelated `mmq_nt_kernel` instances differ (not touched by this change,
  likely ptxas codegen/layout drift, with no producer function differing).
- **New kernel**: `rms_norm_quant_dual_f32_t<true>` / `<false>` — sm_121
  REG 38/44, sm_86 REG 42/42; STACK 0, LOCAL 0, SHARED 0 on both; two new
  launch sites with `minfer_launch_ok` coverage (fixture 182 sites).
- No existing kernel source, launch-site error handling or env default changed.

### 6.5 Tests and mutation evidence

- New kernel byte-identity test: 896/640/512 × KDR 4/8, partial 64/128-token
  tiles, modes 1/2; full padded planes + guard bytes compared against both
  standalone prepasses remain byte-identical; mode 2 leaves the f32 buffer at
  its sentinel.
- New cache test: one dual pass records both entries; q/k and v hits return
  the recorded planes without overwriting sentinels; mode-2 misses and native
  fallback refuse loudly (`dead_write` guards).
- New map/reader-gate test: pad48-missing, panel-env-off, width-800 and
  producer-as-output excluded from `fused_a_dual`; mode 2 selected without
  `nb_bt_only`, degraded to mode 1 by `graph_dump` / `no_prefill_gemm`.
- Dispatch test covers mode 0/1/2, reader degradation, panel-off legacy
  fallback (`fused_rms` mode 1 + native v) and bit-identical q/k/v/f32 outputs.
- **Five mutations, each caught** (logs `/tmp/mut-1090-m{1..5}.log`):
  1. zero the dedicated swz pointers in `record_mmq_cache_dual` →
     `dual_producer_records_both_cache_entries_and_serves_both_paths` fails
     (`assert_ne!(c.swz_qa8, 0)`), and the dispatch test fails with
     `nt=16: dual mode 1 must remove the standalone swz prepass`;
  2. stop zero-filling pad40 tail chunks (`c < nb` instead of `c < nchunk_pad`)
     → kernel byte-identity fails with `d=896 n=130 kdr=4: mode-1 pad40 qs:
     first difference at 57344: 0xa5 vs 0x00`;
  3. stop zero-filling swz padded chunks (`c < nb` instead of `c < chunks`) →
     kernel byte-identity fails with `d=896 n=130 kdr=8: mode-1 swz qs: first
     difference at 114688: 0xa5 vs 0x00`;
  4. drop the graph-output filter from `fused_a_dual` → map test fails with
     `producer-as-output must be excluded from the dual window`;
  5. let dual mode 2 ignore `mmq_q80_swz_skip_f32_enabled` (`2 => 2`) →
     map test fails with `graph_dump reader must degrade dual mode 2 to mode 1`
     and dispatch fails with `nt=16: dump reader degrades dual mode 2 to mode 1`.

### 6.6 CUDA suites (release, Rust 1.97.1)

- **A2000** (`CUDA_VISIBLE_DEVICES=GPU-486e000f-774b-addd-049c-d4543516f352`):
  lib **703 / 0 / 23**, all targets **917 / 0 / 64**.
- **GB10**: lib **701 / 0 / 22**, all targets **915 / 0 / 63**.
- The candidate adds three tests over the #1087 baseline (GB10 698→701,
  A2000 700→703 lib); no test was removed or ignored.

## 7. Verdict and hand-off

- **Measured no-go, not merged.** The candidate branch
  `feat/1090-dual-plane-mixed-attn-norm` remains unmerged on origin for
  provenance/reproduction; master stays at `70305ac` (plus this record).
- The launch census and kernel attribution are durable: `q8_a_swz` 24 → 0,
  total launches 1188 → 1164 / 1186 → 1162; A2000 net kernel saving 1.94–2.11 ms
  / 0.71–0.79 % of two-pass prefill; GB10 1.51–1.72 ms (unseparable in GB10
  noise). The residual is the kernel's own 1.82 ms A2000 cost plus other-kernel
  drift, not a correctness or launch-count failure.
- No env default, quantization format, weight-registration gate,
  `kquant_skip_consumer_ready`, `Q8OUT` or SwiGLU behavior changed. Non-256
  Q8_0 attention output (`Q8OUT`) remains whole-256-only as in record 200.
- **Follow-up**: none opened. A further push would need a cheaper dual kernel
  (near the 1.2 ms A2000 floor) or an independent mixed-group saving; neither is
  justified from this measurement. #1090 is closed as measured no-go.
- **Artifacts**:
  - GB10: `/tmp/bench-1090-gb10-clean2`, `/tmp/bench-1090-gb10-clean`
    (contaminated full run), `/tmp/noise-1090-gb10`, `/tmp/reg-1090-gb10`,
    `/tmp/1090-bin`, `/tmp/nsys-1090-gb10-check`, `/tmp/sass-cmp-sm_121.txt`.
  - A2000: `nuc11:~/nuc11-1090/{bench-1090-a2000,noise-1090-a2000,reg-1090-a2000,bin}/`;
    local `/tmp/a2000-1090-summary.{json,md}`, `/tmp/noise-1090-a2000-summary.json`,
    `/tmp/reg-1090-a2000-summary.json`.
  - Mutation logs: `/tmp/mut-1090-m{1..5}.log`.
