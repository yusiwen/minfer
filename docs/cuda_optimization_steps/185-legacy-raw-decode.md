# 185 · #1022 phase 2 — legacy prefill (Q4_0/Q4_1/Q5_0/Q5_1): raw-NB decode + mode-2 skip, default-on

> **Result**: all four legacy formats now run a default-on raw-decode B arm on the tuned raw-NB
> skeleton, and every claimed format clears parity in 5 strict alternating `pp2048` rounds:
> **Q4_0 0.6B 27 186.0 vs 23 221.7 = 1.1707×**, **Q4_1 26 790.3 vs 22 661.2 = 1.1822×**,
> **Q5_0 25 667.1 vs 22 611.3 = 1.1351×**, **Q5_1 25 364.3 vs 22 362.9 = 1.1342×**, and the native
> **7B Q4_0 3 987.9 vs 3 818.3 = 1.0444×**. Record-183 generic baselines were 0.397× / 0.249× /
> 0.404× / 0.249× (0.6B) and 0.209× (7B Q4_0). Greedy output is identical to generic; Q8_0/Q4_K/
> Q5_K/Q6_K are unchanged.
> **Bar**: intermediate ≥0.75× to keep an arm; parity ≥1.00× same-cell over 5 strict alternating
> rounds for each claimed format, including 7B Q4_0; unclaimed formats get a dated retire verdict.
> All four cleared it, so none is retired. The post-parity gain is produced by the existing mode-2
> producer skip-write window extended to eligible legacy consumer groups.
> **Commit**: `962cd67`. **Date**: 2026-12-17. **Box**: `dgxspark` (aarch64, GB10, sm_121), idle.
>
> **Update 2026-12-19 (record 191)**: #1039 aligned Q4_0/Q5_0 raw-NB with generic's centered-nibble
> arithmetic, so the two arms are bit-identical on A2000 as well; the "greedy identical to generic"
> claim now holds on both nuc11 and GB10, and the parity gate asserts it bitwise. The GB10 `pp2048`
> refresh after #1039 (#1058) is in [record 191 §3.5](./191-legacy-raw-centered-nibbles.md):
> Q4_0 raw/generic **27 444.0 / 9 335.4 = 2.94×**, Q5_0 **25 597.0 / 9 254.6 = 2.77×**, raw/llama
> **1.1676× / 1.1158×**, 0.5B f16-KV raw/generic **1.2948×**; no regression beyond run-to-run
> spacing. The §2 numbers above stay the pre-#1039 measurement.
>
> **Update 2026-12-19 (#1068)**: legacy raw-NB now accepts whole 32-value block K (`id % 32 == 0`),
> with the A plane padded to 8-chunk tiles and a tail-safe staged last k-tile (record
> [194](./194-05b-tail-raw-nb.md)). 0.5B f16-KV now reads GB10 Q4_0 **0.9834×** (28,745.8 vs 29,230.9),
> Q4_K_M **0.9571×**, Q5_K_M **1.1439×** (the last two are mixed q5_0/q5_1 files); A2000 0.8792× /
> 0.8753× / 0.9269× (#1074). The §2 0.524× number stays the pre-#1068 measurement.

## 1. Design

The phase-1 Q5_K template mechanism was generalised with `LEG = 1..4` on
`mmq_raw_nb_bt_kernel<KDR, DSC, Q5K, LEG>` for the 32-value legacy blocks:

- **Block layout**: Q4_0 18 B (`d`, 16 B nibbles), Q4_1 20 B (`d`, `m`, nibbles), Q5_0 22 B
  (`d`, 32-bit `qh`, nibbles), Q5_1 24 B (`d`, `m`, `qh`, nibbles). The B fragment takes the low
  nibbles as k = 0..15 and the high nibbles as k = 16..31; Q5_x folds the 32-bit `qh` word into both
  halves (the same m16n8k32 layout the K-quant arm uses). `sds` carries the rank-1 terms: Q4_0
  `(d, −8d)`, Q4_1 `(d, +m)`, Q5_0 `(d, −16d)`, Q5_1 `(d, +m)`.
- **Staging**: the row's whole 8-block raw k-tile (144/160/176/192 B, always a 16-B multiple) is
  copied with coalesced `uint4` loads into shared memory; `sds` is then derived from the staged
  headers. The first implementation staged per-block payloads with `u16` loads and was correct but
  sector-amplified: 7B Q4_0 read **97.1 M** global-load sectors (vs 15.5 M after the raw-tile copy)
  and took 898 µs for the first launch instead of 263 µs-scale work. Two staging variants were tried
  and rejected: extracting the header from the load register inside the copy loop (7B 3 718 → 3 175
  tok/s, divergence/latency) and keeping the smem header read dependency; the separate sds pass
  after the staging barrier is the fast form.
- **Q5_1 occupancy**: Q5_1's dynamic smem was 51.2 KiB, so the 100 KiB SM shared-memory budget
  admitted only **1 block/SM**. Since Q5_1's `(d, m)` are exact f16 values, its sds entry is stored
  as the raw 32-bit `(d, m)` f16 pair (4 KiB instead of 8 KiB), cutting allocated smem from 52.2 to
  48.1 KiB and restoring 2 blocks/SM. `ncu` on the first Q5_1 launch: **327.20 → 274.69 µs**,
  warps active **15.95 % → 31.99 %**, SM throughput 28.23 % → 34.68 %.
- **Dispatch**: `MINFER_MMQ_LEGACY_NB` is on unless `0` (no env required after promotion); the arm
  requires the existing raw/raw-NB/transposed-A/`mmq_raw_kd == 8` gate and `(id/32) % 8 == 0`, so
  whole 256-k rows. Otherwise the generic `mmq_nt` path remains the fallback. Legacy is single
  buffered (raw-tile smem 44–48 KiB; no extra resident weight plane).
- **Producer fusion and mode-2 skip**: `legacy_raw_group_ready` widens the mode-1 transposed-A map
  to producers whose consumers are all eligible legacy CUDA MatMuls, so the following GEMMs hit the
  producer-written q8_0 plane and skip their own prepass. `kquant_skip_consumer_ready` and the
  `nb_bt_only` registration rule admit the same eligible consumer groups to the existing mode-2
  skip-write window: the strict direct/contiguous consumer map still decides per node, so mixed,
  non-256 or flag-off groups fall back to mode 1 (which writes the f32 output). On 7B Q4_0 this is
  visible in `nsys` as `swiglu_quant_nw_f32_t` 7.8 % and `rms_norm_quant_nw_f32_t` 2.5 %, with no
  standalone `quantize_q8_0_pad40_t` in the top kernels (it was 9.2 % before fusion).

## 2. Results

Protocol: 5 strict alternating rounds, default binary (no `MINFER_MMQ_LEGACY_NB` env); llama.cpp
build `ca3d5a3e10d53f7ea672cb9b6178faca3e2807bc`, `llama-bench -p 2048 -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on`;
minfer `bench -p 2048 -n 0 -r 3 --n-ctx 4096`; 0.6B models are the same-cell Q5_K_M-style synthetic
variants from record 183; 7B Q4_0 is the native cached split model (first part passed to both
engines).

| cell | path | llama tok/s | minfer tok/s | ratio | record-183 generic |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4_0 | default legacy raw | 23 221.7 | **27 186.0** | **1.1707×** | 0.397× |
| Qwen3-0.6B Q4_1 | default legacy raw | 22 661.2 | **26 790.3** | **1.1822×** | 0.249× |
| Qwen3-0.6B Q5_0 | default legacy raw | 22 611.3 | **25 667.1** | **1.1351×** | 0.404× |
| Qwen3-0.6B Q5_1 | default legacy raw | 22 362.9 | **25 364.3** | **1.1342×** | 0.249× |
| Qwen2.5-7B Q4_0 (native) | default legacy raw | 3 818.3 | **3 987.9** | **1.0444×** | 0.209× |

Ranges: Q4_0 llama 23 157.0–23 353.0, minfer 26 837.3–27 326.4; Q4_1 22 583.9–22 852.4 /
26 571.5–26 799.4; Q5_0 22 566.7–22 816.3 / 25 490.9–25 701.8; Q5_1 22 256.5–22 601.5 /
25 053.3–25 817.4; 7B Q4_0 3 816.2–3 844.1 / 3 976.9–3 993.6. The same measurements with
`MINFER_MMQ_LEGACY_NB=1` before promotion (5 rounds) were 1.1732× / 1.1814× / 1.1300× / 1.1412× /
1.0449×.

These are the pre-#1039 measurements; the post-#1039 GB10 raw/generic/llama medians and round
ranges are in [record 191 §3.5](./191-legacy-raw-centered-nibbles.md).

**0.5B f16-KV cross-cell**: Qwen2.5-0.5B Q4_0 with `MINFER_CACHE_TYPE=f16` reads **15 440.8 vs
29 449.5 = 0.524×**, against the generic control **11 913.2 = 0.405×** (1.30× over generic). The
0.5B hidden dim is 896, not a multiple of 256, so only its eligible rows take the raw-NB path; it is
recorded, not a parity bar (same limitation as Q5_K in record 184).

**Regression guard** (3 alternating rounds, default binary): 0.6B Q8_0 **1.1888×** (record-183
1.192×), Q4_K_M **1.2192×** (1.204×), Q6_K **1.2495×** (1.275×), Q5_K_M **1.0152×** (1.0177×);
7B Q4_K_M **1.1763×** (1.178×), 7B Q5_K_M **1.0031×** (1.0030×). No default path regressed.

## 3. Attribution and correctness

`nsys` on the final default 7B Q4_0 pass: raw legacy kernel **77.7 %** of GPU time,
`swiglu_quant_nw_f32_t` 7.8 %, `add_f32` 3.6 %, FA prefill 3.3 %, `rms_norm_quant_nw_f32_t` 2.5 %,
RoPE 1.6 %. On the final default 0.6B Q5_1 pass: raw kernel **50.5 %**, FA 13.8 %, `swiglu_quant_nw`
7.7 %, `rms_norm_f32` 7.3 %, RoPE 6.1 %, `add_f32` 5.1 %.

`ncu` on the first matching raw launch (structural, not shape-matched — same caveat as records
183/184; the 7B Q4_0 first launch is the 3584×3584 Q4_0 shape, llama `mul_mat_q<2,128,0>`):

| | duration | instructions | load sectors | SM throughput | warps active |
|---|---:|---:|---:|---:|---:|
| minfer `mmq_raw_nb_bt_kernel<8,0,0,1>` | 899.04 µs | 182 583 296 | 15 454 208 | 49.78 % | 32.17 % |
| llama `mul_mat_q<2,128,0>` | 898.40 µs | 136 840 704 | 18 866 176 | 37.15 % | 13.73 % |

The raw kernel's first launch is at parity with llama's; the total-cell gain over the pre-fusion
3 702 tok/s comes from the mode-1/mode-2 producer path (removing the A prepass and f32 writes) and
the coalesced raw-tile staging. Q5_1's occupancy change is recorded in §1.

Correctness: `cuda_prefill_mmq_parity` now runs each legacy type through the generic arm
(`mmq_legacy_nb=false`) and the raw-NB arm against the same host reference and asserts the
`cuda_mmq_raw_nb_bt_legacy` liveness counter. The new
`legacy_skip_map_and_mode2_execution_match_mode1` test checks the legacy mode-1/mode-2 map, that
mode 2 leaves the producer f32 output untouched, that the legacy raw kernel runs, that its output
is bit-identical to the mode-1 control, and that flag-off / `id=128` shapes are rejected. Greedy
20-token output is identical to generic on all five cells (measured on GB10 here; A2000 identity
was restored and made bitwise by #1039, record 191).

### 3.1 Gates and mutations

- Full CUDA suite: engine lib **683 / 0 / 22**, all targets **897 / 0 / 63**; config tests 6/6;
  launch audit **165** sites; dead-code oracles (cuda/cpu), feature-matrix checks, CUDA examples,
  `cargo fmt --check`, source layout and all doc/env-var gates green.
- Mutation 1 — make the legacy raw dispatch condition false: parity fails with
  `legacy raw-NB path did not run`.
- Mutation 2 — disable `legacy_raw_group_ready` (mode-1 fusion map): the new skip test fails at
  `legacy raw-NB consumer group is mode-1 fused`.
- Mutation 3 — copy the low nibble into the high-nibble B fragment (`v1 = raw & 0x0F0F0F0F`):
  parity fails with `mmq_w40_raw_nb_legacy: max diff 7.8343077 at 1347`.
- All three were restored before the final full suite.

## 4. Promotion, limits, follow-ups

- **Default-on**: `MINFER_MMQ_LEGACY_NB` is on unless `0`; no env is needed for the measured paths.
  All four formats are claimed; none is retired.
- **No new resident plane**: Q4_0/Q4_1/Q5_0/Q5_1 decode the raw file bytes; Q5_1's compact sds lives
  only in staging shared memory.
- **Not covered at phase 2**: shapes with `(id/32) % 8 != 0` (e.g. the 0.5B hidden dim 896) stayed
  generic; **#1068 (record [194](./194-05b-tail-raw-nb.md))** added the tail path for whole 32-value
  blocks (Q4_0/Q4_1/Q5_0/Q5_1); Q5_K/Q4_K/Q6_K non-256 tails remain generic;
  cross-GPU validation is [#1010](https://github.com/yusiwen/minfer/issues/1010); phase 2 closes
  [#1025](https://github.com/yusiwen/minfer/issues/1025) and completes the
  [#1022](https://github.com/yusiwen/minfer/issues/1022) campaign.
- **GB10 refresh**: the post-#1039 GB10 Q4_0/Q5_0 `pp2048` cells were re-measured under
  [#1058](https://github.com/yusiwen/minfer/issues/1058); see
  [record 191 §3.5](./191-legacy-raw-centered-nibbles.md).

<- [184 · #1022 phase 1: Q5_K raw-decode prefill](./184-q5k-raw-decode.md) ·
[Index](./index.md) · [#1022](https://github.com/yusiwen/minfer/issues/1022) ·
[#1025](https://github.com/yusiwen/minfer/issues/1025)
