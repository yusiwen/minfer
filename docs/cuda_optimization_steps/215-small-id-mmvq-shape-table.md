# 215 · #1108 — Small-id MMVQ shape table: Q4_K half-warp at `od >= 2048`, Q6_K block sizes, and the Q8_0 expected limit

> **Result**: Qwen3-0.6B Q4_K_M `tg128` **313.86 → 355.30 tok/s** (+13.2 %) on GB10
> (5 strict alternating rounds × 3 reps, f16 KV, `n_ctx=4096`, default env) =
> **1.132×** the registered baseline and **0.962×** same-window llama.cpp (369.44),
> clearing the pre-registered **≥ 1.08× baseline** and **≥ 0.95× llama** bars. The
> 130-forward `nsys --cuda-graph-trace=node` decomposition puts the decode MMVQ
> kernel time at **2.358 → 1.886 ms/token** (−20.0 %, **1.250×**): Q4_K id 1024 at
> `od >= 2048` **1.281×** (q 1.258×, qkv concat 1.271×, ffn gate+up 1.289×),
> Q6_K dense split-plane id 1024 **1.426×** (attn_v 1.453×, tied `lm_head`
> 1.423×), Q4_K `od = 1024` flat (0.990×), Q6_K ffn_down 1.057×. **Q8_0 is
> unchanged** (candidate 282.17 vs baseline 281.77 tok/s, 1.0014×): its small-id
> weight kernels already run at **235.7 GB/s = 95 % of the measured 249 GB/s**
> streaming ceiling and every alternative geometry measured slower; the
> Q8_0 ≥ 1.00× llama target is deferred to follow-up
> [#1135](https://github.com/yusiwen/minfer/issues/1135), whose lever is the
> homogeneous `FusedQkvNorm` epilogue (#1109's kernel), not the MMVQ row shape.
> 0.5B **0.9995×** (0.9916× llama), controls **1.000–1.006×**; **8/8 bars pass**
> under `--strict-bars` (exit 0).
> **Bar** (pre-registered in `scripts/bench_cells/1108-gb10.toml` by commit
> `8e03d3d`; amended twice on issue #1108 **before** the formal A/B — original
> r8-for-all registration → block-size table → the final per-`(od, id)` shape
> table, with the Q8_0 bar relaxed to a no-regression guard and #1135 filed):
> Qwen3-0.6B Q4_K_M `tg128` candidate/baseline **≥ 1.08**, candidate/llama
> **≥ 0.95**; Qwen3-0.6B Q8_0 candidate/baseline **≥ 0.99** (path unchanged;
> candidate/llama reported, ≥ 1.00× deferred to #1135); 0.5B candidate/baseline
> **≥ 0.99** and candidate/llama **≥ 0.95**; controls **≥ 0.99**; kernel-level
> Q4_K id 1024 **≥ 1.20×**, Q6_K dpl id 1024 **≥ 1.25×**,
> Q4_K id 2048/3072 and Q6_K id 3072 **≥ 0.98×**, aggregate MMVQ **≥ 1.05×**
> — **MET: 8/8 bars and 5/5 kernel checks** (primary 1.132× / 0.9617×).
> **Commit**: `713ee45` (code + tests + fixture); docs/record commit `b13cac4` on top.
> **Date**: 2026-12-27. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0,
> driver 580.196.07, Rust 1.100.1). **Base**: `0f9654c` (master after #1134).
> **Issue**: [#1108](https://github.com/yusiwen/minfer/issues/1108).
> **Follow-ups**: [#1135](https://github.com/yusiwen/minfer/issues/1135) (Qwen3
> Q8_0 decode epilogue), [#1109](https://github.com/yusiwen/minfer/issues/1109)
> (mixed-quant QKV fusion — the paired PR; the README Performance window is
> refreshed there as record 216, see §5).

## 1. Background — what the decode files actually run, and why "r8 for everything" failed

Issue #1108 started from the active-lane table: at Qwen3-0.6B's hidden 1024 the
one-row decode MMVQ kernels leave most of a 256-thread block idle. The ticket
proposed one-warp-per-row / rows-per-block kernels for Q4_K, Q6_K and Q8_0 and a
pre-registered bar of **kernel-level ≥ 1.5×** plus end-to-end Q4_K_M ≥ 0.95×,
Q8_0 ≥ 1.00× and 0.5B ≥ 0.95×. Two measurements changed the design.

### 1.1 The Qwen3-0.6B decode census

The cached `qwen3-0.6b-q4_k_m.gguf` is 14 mixed layers (q/k are Q4_K, attn_v and
ffn_down are Q6_K) + 14 homogeneous Q4_K layers (qkv concat, o, ffn gate+up,
ffn_down all Q4_K); the tied `token_embd` is Q6_K. The decode matmuls per token
are therefore **112 Q4_K + 29 Q6_K**:

| shape (`od × id`, launches/token) | weight bytes/token | kernels |
|---|---:|---|
| q 2048 × 1024 (14) | 16.5 MiB | Q4_K |
| qkv concat 4096 × 1024 (14) | 33.0 MiB | Q4_K |
| ffn gate+up concat 6144 × 1024 (28) | 99.1 MiB | Q4_K |
| k 1024 × 1024 (14), o 1024 × 2048 (28), ffn_down 1024 × 3072 (14) | 66.0 MiB | Q4_K |
| attn_v 1024 × 1024 (14), tied `lm_head` 151936 × 1024 (1) | 141.0 MiB | Q6_K |
| mixed-layer ffn_down 1024 × 3072 (14) | 36.2 MiB | Q6_K |

Totals per token: Q4_K 214.6 MiB, Q6_K 177.2 MiB.

### 1.2 Measurement method: the default `nsys` kernel table is the un-graphed warmup only

A default `nsys profile -t cuda -o <out> -- minfer bench -p 0 -n 128 -r 1` capture
reports only **2 decode tokens** of kernel activity (`cuda_gpu_kern_sum`:
114 `q8_0_q8_mmvq` at 2 tokens × 57/token in the Q8_0 example), even though
`cuda_api_sum` shows all ~1,900 `cudaGraphLaunch` calls: the default graph-level
trace does not expand the kernels inside CUDA Graph replays, only the un-graphed
warmup steps. Record 214's 2-token kernel shares were therefore a warmup sample,
and the first #1108 prototype looked *faster* in that table while the clean A/B
showed a regression. The steady-state numbers in this record come from
`nsys profile -t cuda --cuda-graph-trace=node` with
`MINFER_BENCH_WARMUP_MS=0 -n 64 -r 1` (130 decode forwards, 633 kernels/token),
and `nsys export --type sqlite` to split by kernel, `gridX` and `blockX`.

### 1.3 Q8_0: the old kernel is already at the memory ceiling

A realistic per-token kernel microbenchmark (28 distinct layer weight buffers
plus the tied lm_head, 477.3 MB raw Q8_0 + 156.0 MB p32 per-token working set,
24 MB L2) measured a pure streaming ceiling of **249.4 GB/s** on this GB10. The
existing one-row 256-thread kernels already run at:

| Q8_0 kernel set (per token) | one-row 256 thr | best alternative | ceiling |
|---|---:|---:|---:|
| raw (`q8_0_q8_mmvq`; 477 MB, 57 launches) | **2.025 ms** (235.7 GB/s) | 2.048 ms (128 thr), 2.082 ms (smem staging), 2.149 ms (row-per-warp 8) | 249.4 GB/s |
| p32 (`q8_0_p32_q8_mmvq`; 156 MB, 56 launches) | 0.788 ms | **0.773 ms** (128 thr), 0.814 ms (row-per-warp 8) | 249.4 GB/s |

The row-per-warp r8 form was prototyped for Q8_0 raw + p32 and measured slower
on the real graphed path: node trace 130 forwards gave `q8_0_q8_mmvq_r8` 36.34 µs
vs 35.16 µs and `q8_0_p32_q8_mmvq_r8` 12.62 µs vs 12.02 µs; end-to-end Qwen3-0.6B
Q8_0 went **282.7 → 272.3 tok/s (−2.7 %)**. The Q8_0 r8 kernels were removed;
Q8_0 stays bit-for-bit on its #1107 path, and the remaining Qwen3 Q8_0 gap
(0.964× llama in this window) is the per-head Q/K RMSNorm + RoPE/store launch
chain (56 `rms_norm_f32` + 28 `attn_rope_store_f32` per token at id 1024), which
is not a weight-kernel lever — filed as [#1135](https://github.com/yusiwen/minfer/issues/1135).

### 1.4 Q4_K: the same r8 idea, but only when the row count fills the GPU

A half-warp row-per-warp kernel (`q4_k_q8_mmvq_r8`: 16 rows per 256-thread block,
16 lanes per row, one 64-element v2 sub-pair per lane) was then measured against
the one-row v2 kernel and a 128-thread one-row block, per shape, with the node
trace (Qwen3-0.6B Q4_K_M, ms/token over 130 forwards):

| Q4_K shape (launches/token) | one-row v2, 256 thr | block-128 one-row | half-warp r8 |
|---|---:|---:|---:|
| q 2048 × 1024 (14) | 0.1172 | 0.0971 | **0.0932** |
| qkv concat 4096 × 1024 (14) | 0.2143 | 0.1756 | **0.1686** |
| ffn gate+up concat 6144 × 1024 (28) | 0.6287 | 0.5060 | **0.4877** |
| k + o + down, all `od = 1024` (56) | **0.3618** | 0.4002 | (not used) |

The half-warp grid has `od/16` blocks; at `od = 1024` that is 64 blocks, too few
to fill 48 SMs, so the one-row launch's 1024 blocks win; at `od = 2048/4096/6144`
the 128/256/384 half-warp blocks win by 1.26–1.29×. The block-128 launch is never
best for Q4_K and was dropped. (A "row-per-warp" shape table is exactly what
issue #1108 asked for; the data says it is an `(od, id)` rule, not an `id` rule.)

### 1.5 Q6_K: the dense split-plane one-row kernel wants fewer threads per block

The Q6_K dpl kernel at fixed 256 threads is slow at small `id` because only
`npair = id/32` lanes are active (32 at id 1024, 96 at id 3072) while 8 blocks per
SM stay resident. Launching the same kernel with 64 threads (`id <= 1024`) or 128
(`id <= 3072`) raises the resident blocks per SM to 32 / 16 with the same active
lanes and the same `warp_sums` addition order (bitwise-equal):

| Q6_K set (launches/token) | baseline 256 thr | candidate block |
|---|---:|---:|
| attn_v 1024 × 1024 (14) | 0.1033 ms | **0.0711 ms** @ 64 (1.45×) |
| tied `lm_head` 151936 × 1024 (1) | 0.7521 ms | **0.5286 ms** @ 64 (1.42×) |
| ffn_down 1024 × 3072 (14) | 0.1809 ms | **0.1712 ms** @ 128 (1.06×) |

(The baseline attn_v number is the `gridX=1024` bucket minus the r8-prototype's
down-only launch; the candidate split is direct from `blockX`.)

A second, independent effect fell out of the block-parametric form: at a fixed
256 threads the `blockDim`-driven loop changed the kernel's SASS scheduling and
measured **~16 % faster** than the baseline 256-thread kernel (tied `lm_head`
0.6233 vs 0.7521 ms/token; attn_v+down 0.2483 vs 0.2842 ms/token). The
`MINFER_NO_SMALL_ID_MMVQ=1` control therefore restores the baseline *geometry*
(one-row Q4_K v2, 256-thread Q6_K dpl) and still measures 330.0 vs 313.4 tok/s
(+5.3 %) on Qwen3-0.6B Q4_K_M; the separately built master binary remains the
A/B baseline arm so the reported 1.132× is against baseline code.

## 2. Design — the `(od, id)` shape table

Two pure functions in `src/cuda/methods/dispatch.rs` (unit-tested, and the only
place dispatch reads):

- `CudaState::q4k_r8_eligible(od, id)` → `id % 256 == 0 && id <= 1024 && od >= 2048`
  (`Q4K_R8_MAX_ID = 1024`, `Q4K_R8_MIN_OD = 2048`). The `id <= 1024` guard means
  `npair = id/64 <= 16`, so the half-warp's 16-lane shuffle (offsets 8..1)
  reproduces the one-row launch's warp reduce (offset 16 adds the zero lanes,
  then 8..1) and the output is **bitwise-equal**; `od >= 2048` is the measured
  crossover. The `id % 256 == 0` guard keeps partial tails on the v1 kernel.
  Shapes routed: Qwen3-0.6B Q4_K_M q / qkv concat / ffn gate+up concat (and any
  small-id large-`od` Q4_K weight). 7B/14B (`id >= 3584`), 0.5B (`id 896/4864`)
  and Qwen3 `od = 1024` shapes (k / o / down) keep the existing kernels.
- `CudaState::q6k_dpl_block_threads(id)` → 64 at `id <= 1024`, 128 at
  `id <= 3072`, 256 above (the dpl plane exists only for `id % 256 == 0`). Every
  routed shape has `npair <= blockDim`, so the active lanes and the ascending
  `warp_sums` order are unchanged; `mmvq_block_reduce_dyn` sums only
  `blockDim.x / 32` entries, which reproduces the 256-thread sum (trailing
  zero terms) bitwise.
- Q8_0: no kernel, dispatch or gate change.
- `MINFER_NO_SMALL_ID_MMVQ=1` (`EngineConfig::no_small_id_mmvq`) forces the
  one-row Q4_K v2 and 256-thread Q6_K dpl launches; documented in README and
  `scripts/env-vars.toml`.

Rejected alternatives: one r8 kernel for every Q4_K/Q6_K/Q8_0 small shape (slower
at `od = 1024` and on Q8_0), a block-128 one-row launch for Q4_K (never best),
Q8_0 p32 planes at `id 1024` (same bandwidth, +100 % memory for the affected
weights), and shared-memory staging for Q8_0 raw (2.082 ms vs 2.025 ms).

## 3. Implementation

| file | change |
|---|---|
| `src/cuda/kernels/mmvq_skipwrite.cu` | new `q4_k_q8_mmvq_r8` (half-warp, 16 rows/block) + `launch_q4_k_q8_mmvq_r8`; one-row v2 kernel unchanged |
| `src/cuda/kernels/mmvq_q6k.cu` | `q6_k_q8_mmvq_v2_dpl` takes its loop stride from `blockDim.x`; launcher takes `block` |
| `src/cuda/kernels/common.cuh` | new `mmvq_block_reduce_dyn` (dynamic warp count; same shuffle/order) |
| `src/cuda/methods/dispatch.rs` | constants + `q4k_r8_eligible` + `q6k_dpl_block_threads`; Q4_K/Q6_K arms |
| `src/cuda/methods/mmvq.rs` | `q4_k_decode_mmvq_r8` wrapper + `q6_k_decode_mmvq(..., block)`; externs |
| `src/cuda/methods.rs`, `src/config.rs` | `no_small_id_mmvq` opt-out + helper |
| `src/graph/cuda_backend/tests/mmvq_small_id.rs` | new: shape-table pins + direct kernel bitwise parity (Q4_K r8 vs one-row incl. a tail-`od` clamp; Q6_K block vs 256) |
| `src/graph/cuda_backend/tests/mmvq.rs`, `mmvq_gate.rs`, `tests.rs` | call-site updates, constant pins, module declaration |
| `src/cuda/issue162_tests/sites.rs`, `tests/fixtures/cuda_launch_sites.tsv` | `launch:q4_k_q8_mmvq_r8` added and driven; 188 → 189 sites |
| `scripts/bench_cells/1108-gb10.toml` | pre-registration amendments (two, before the formal A/B) |
| `scripts/env-vars.toml`, `README.md` | env-var mapping (107 reads / 92 documented) and the decode paragraph |

No optional plane, weight layout, memory footprint, default, KV format or op
topology change; the launch-site count is the only structural surface (189).

## 4. Verification

### 4.1 Correctness gates

- `cuda_small_id_mmvq_shape_table`: 27 edge pins for `q4k_r8_eligible` (including
  `od=1024`, `id>1024`, 7B/14B/0.5B shapes) and 13 for `q6k_dpl_block_threads`.
- `cuda_small_id_mmvq_is_bitwise_equal_to_the_one_row_launch`: direct device calls
  on generated Q4_K weights at (2048, 1024), (4096, 1024), (6144, 1024) and a
  tail-clamped `od=2050` shape → `q4_k_q8_mmvq_r8` output **bitwise-equal** to
  `q4_k_q8_mmvq_v2`; Q6_K dpl at ids 1024/2048/3072 → block 64/128 output
  **bitwise-equal** to the 256-thread launch.
- `cuda_decode_mmvq_shape_gates` (pins `Q4K_R8_MAX_ID=1024`, `Q4K_R8_MIN_OD=2048`,
  `Q6K_BLOCK64_MAX_ID=1024`, `Q6K_BLOCK128_MAX_ID=3072`; gate numerics unchanged),
  `cuda_q6k_decode_mmvq_parity` (exercises id 2560 at the new 128-thread block
  against the f32 reference), `cuda_multi_token_matmul_bitwise` (single-vs-multi
  identity at q4_K id 3584 and q6_K padded/raw id 2048 still bitwise).
- #162 launch-site gate with `MINFER_TEST_ISSUE162=1`: **189/189 sites** pass;
  source audit `check_cuda_launch_returns.py --check-fixture` clean
  (`--list` size 189, `q6_k_q8_mmvq_v2_dpl` and `q4_k_q8_mmvq_v2` names kept).
- `FEATURES=cuda scripts/real_model_gates.sh` with the Qwen3-0.6B Q8_0 batch
  model: **35 passed / 0 failed / 0 ignored** (128.61 s).
- Full CUDA suite `scripts/cuda_test.sh --no-fail-fast`: engine lib **710 passed
  / 0 failed / 23 ignored** (51.54 s), all targets **924 passed / 0 failed /
  64 ignored** (CLI bin 168/0/35, integration 46/0/6; `EXIT=0`).
- Cross-GPU on nuc11 (x86_64, RTX A2000 12 GB sm_86, CUDA 12.8, Rust 1.97.1):
  `cargo test --release --features cuda --lib cuda_small_id_mmvq` → **2 passed
  / 0 failed** (0.38 s): both new tests build and pass on sm_86 (the Q4_K r8
  vs one-row and Q6_K block vs 256 bitwise parity holds on the A2000).
  Release build: baseline `3a332d9e…` (master) vs candidate `c08a1664…`;
  `bench -p 0 -n 64 -r 3` with the A2000 pinned
  (`CUDA_VISIBLE_DEVICES=GPU-486e000f-…`): Qwen3-0.6B Q4_K_M **223.59 →
  252.85 tok/s (+13.1 %)** — the A2000 Q4_K floor is 2048, so the r8 kernel
  does not run there; the gain is the Q6_K dpl block table (plus the SASS
  change) over 177 MiB of Q6_K weights. Qwen3-0.6B Q8_0 216.8 → 215.6 (−0.5 %,
  interleaved recheck; unchanged path, code-layout/clock class) and 0.5B
  Q4_K_M 330.9 → 329.5 (−0.4 %). A2000 is a cross-GPU correctness/sanity
  check, not a pre-registered bar; the full-suite A2000 row is derived +2 in
  `docs/TEST-BASELINES.md` (the two new tests were measured directly; the rest
  of the suite was not re-run on nuc11 for this PR).
- `cargo test --release --features cuda --lib cuda_small_id_mmvq` reproduces the
  parity output above (the two tests run in 0.33 s on GB10).
- `scripts/bench_matrix.py --selftest`: 0 failures; `check_env_vars.py` clean;
  `check_source_layout.py` clean; `rustfmt --check` clean via the pre-commit hook.

### 4.2 A/B fixture (`scripts/bench_cells/1108-gb10.toml`, output `/tmp/bench-1108-gb10-final`)

Protocol: 5 strict alternating rounds × 3 reps, f16 KV, `n_ctx=4096`, default
env; `minfer -p 0 -n 128` / `llama-bench -p 0 -n 128`; prefill control
`minfer -p 2048 -n 0`; medians of the 5 round medians. Baselines: master
`0f9654c` binary `43401a8e…`; candidate `713ee45` binary `726d21e0…`; llama.cpp
`ca3d5a3e1` (`llama-bench ba18aeb9…`). Page-cache hygiene: model files evicted
before the run (free 50 GiB vs 23 GiB cached); **0** `optional weight plane`
skip lines across all 85 arm logs.

| cell | baseline | candidate | llama | candidate/baseline | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B Q4_K_M `tg128` | 313.86 | **355.30** | 369.44 | **1.1320×** ✅ (≥1.08) | **0.9617×** ✅ (≥0.95) | 2/2 pass |
| Qwen3-0.6B Q8_0 `tg128` | 281.77 | 282.17 | 292.73 | **1.0014×** ✅ (≥0.99) | 0.9640× (reported, #1135) | 1/1 pass |
| Qwen2.5-0.5B Q4_K_M `tg128` | 396.10 | 395.90 | 399.26 | **0.9995×** ✅ (≥0.99) | **0.9916×** ✅ (≥0.95) | 2/2 pass |
| Qwen2.5-7B Q4_K_M `tg128` | 53.78 | 53.80 | — | **1.0004×** ✅ (≥0.99) | — | 1/1 pass |
| Qwen2.5-14B Q4_K_M `tg128` | 25.52 | 25.52 | — | **1.0000×** ✅ (≥0.99) | — | 1/1 pass |
| Qwen2.5-7B Q4_0 `tg128` | 57.40 | 57.41 | — | **1.0002×** ✅ (≥0.99) | — | 1/1 pass |
| Qwen3-0.6B Q4_K_M `pp2048` | 29,026.1 | 29,192.8 | — | **1.0057×** ✅ (≥0.99) | — | 1/1 pass |

`--strict-bars` exited 0; `checks.bar_misses = 0`, `errors = []`,
`command_failures = 0`, `provenance_failures = 0`.
The A/B baseline median 313.86 is +0.8 % over record 214's 311.4 (window drift);
the prior README row read 0.844× llama from the record-214 window, and this
window's same-window llama reads 369.44 for a candidate ratio of **0.9617×**.

### 4.3 Kernel decomposition (node trace, Qwen3-0.6B Q4_K_M, 130 forwards)

Command per capture: `nsys profile --force-overwrite true -t cuda
--cuda-graph-trace=node -o <out> -- env MINFER_CACHE_TYPE=f16
MINFER_BENCH_WARMUP_MS=0 <binary> bench -p 0 -n 64 -r 1 --n-ctx 4096
<qwen3-0.6b-q4_k_m.gguf>`, then `nsys export --type sqlite` and SQL
`GROUP BY shortName, gridX, blockX` on `CUPTI_ACTIVITY_KIND_KERNEL`; the
wall-clock `ts_mean` from the same run is shown for orientation.

| arm | ts_mean (in-nsys) | all kernels | decode MMVQ | q4_K | q6_K dpl |
|---|---:|---:|---:|---:|---:|
| baseline `43401a8e…` | 278.21 tok/s | 3.0422 ms/tok | 2.3583 | 1.3220 | 1.0363 |
| candidate + `MINFER_NO_SMALL_ID_MMVQ=1` | 290.26 tok/s | 2.8721 ms/tok | 2.1881 | 1.3165 | 0.8716 |
| candidate `726d21e0…` | 314.35 tok/s | **2.5816 ms/tok** | **1.8858** | 1.1149 | 0.7709 |

Per-shape candidate vs baseline (`gridX` = `od`; 633 kernels/token in every arm):

| kernel / shape group | baseline | candidate | speedup |
|---|---:|---:|---:|
| Q4_K r8: q 2048 × 1024 (14) | 0.1172 | 0.0932 | **1.258×** |
| Q4_K r8: qkv concat 4096 × 1024 (14) | 0.2143 | 0.1686 | **1.271×** |
| Q4_K r8: ffn gate+up 6144 × 1024 (28) | 0.6287 | 0.4877 | **1.289×** |
| Q4_K one-row: k/o/down `od=1024` (56) | 0.3618 | 0.3654 | 0.990× |
| Q4_K id 1024 at `od >= 2048` group | 0.9602 | 0.7495 | **1.281×** |
| Q6_K dpl: attn_v 1024 × 1024 (14) | 0.1033 | 0.0711 | **1.453×** |
| Q6_K dpl: tied `lm_head` 151936 × 1024 (1) | 0.7521 | 0.5286 | **1.423×** |
| Q6_K dpl: ffn_down 1024 × 3072 (14) | 0.1809 | 0.1712 | **1.057×** |
| Q6_K dpl id 1024 group | 0.8554 | 0.5997 | **1.426×** |
| **decode MMVQ total** | **2.3583** | **1.8858** | **1.250×** |

Kernel-level pre-registered bar verdict: Q4_K id 1024 **1.281× ≥ 1.20×** ✅;
Q6_K dpl id 1024 **1.426× ≥ 1.25×** ✅; Q4_K id 2048/3072 **0.990× ≥ 0.98×** ✅;
Q6_K id 3072 **1.057× ≥ 0.98×** ✅; aggregate MMVQ **1.250× ≥ 1.05×** ✅.
The unchanged kernel count (633/token) and identical Q8_0 cells confirm no op
topology change.

### 4.4 Evidence that the table is load-bearing

No build-time mutation was run for the shape table (a CUDA test rebuild is
~4.5 min on this box); the evidence that the dispatch is live is (a) the
`MINFER_NO_SMALL_ID_MMVQ=1` control: its node trace shows `blockX=256` on every
Q4_K/Q6_K launch and no `q4_k_q8_mmvq_r8` kernel, and its real A/B median is
330.0 vs 355.30 tok/s for the table (355.30/330.0 = 1.077, and the control itself
is 1.053× over baseline from the q6_K dpl SASS change; see §1.5); and (b) the
parity test's `assert!(CudaState::q4k_r8_eligible(od, id))` plus the 27
`shape_table` pins, which would reject a wrong edge (e.g. routing `od=1024` to
the half-warp kernel). The #162 launch-site gate keeps its own injection
mechanism and was re-run over all 189 sites.

## 5. README Performance window

The README Performance table and SVG are refreshed from a single 8-row
`readme-perf-gb10.toml` window in the paired PR **#1109** (record 216), after
both changes land, so the table reflects #1108's Q4_K/Q6_K shape table **and**
#1109's mixed-quant QKV fusion in one window rather than mixing binaries. This
PR updates the README decode paragraph and the env-var table only (no
Performance row yet); the pre-#1108 table remains the record-214 window until
#1109's window replaces it. The formal bar verdicts are §4.2 here and will be
§4 in record 216; nothing in the table above is a README claim.

## 6. Scope, memory and follow-ups

- **No memory change**: no new optional plane or packed layout; the `r8` kernel
  reads the same raw Q4_K weights and the `q6_K dpl` plane as before. Qwen3-0.6B
  Q4_K_M resident weights are unchanged (record 214: 1.00 GiB).
- **Bitwise**: the shape table is bitwise-equal to the baseline launches by
  construction (same lane mapping and `warp_sums` order; `npair <= 16` for Q4_K
  r8, `npair <= blockDim` for Q6_K), pinned by the new device parity test; the
  only observable difference is the `blockDim` and the `q6_K dpl` SASS schedule at
  fixed 256 threads.
- **Q8_0 gap → [#1135](https://github.com/yusiwen/minfer/issues/1135)**: fold the
  homogeneous `FusedQkvNorm` epilogue (per-head Q/K RMSNorm + no-bias RoPE + store
  — #1109's `attn_norm_rope_store_f32`) and preserve `MmqCache` for the concat
  descriptor; the target is Qwen3-0.6B Q8_0 `tg128` ≥ 1.00× llama.
- **nsys harness → [#1109](https://github.com/yusiwen/minfer/issues/1109)**: the
  paired PR adds decode-mode `[[nsys]]` cases with `graph_trace = "node"` to
  `bench_matrix.py`, so future decode kernel evidence is produced by the fixture
  rather than by a hand-run capture.
- **Existing follow-up**: [#1133](https://github.com/yusiwen/minfer/issues/1133)
  (surface optional-plane skips / page-cache precondition) — this window evicted
  the model files to 50 GiB free and observed zero skips.
