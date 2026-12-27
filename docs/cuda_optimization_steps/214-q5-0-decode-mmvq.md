# 214 · #1111 — Q5_0 decode joins the MMVQ family (raw 22-B, one-warp-per-row small-id geometry)

> **Result**: Qwen2.5-0.5B Q4_K_M `tg128` **361.7 → 400.8 tok/s** (+10.8 %) and
> **0.895× → 0.992×** same-window llama.cpp (404.1), clearing the pre-registered
> **≥ 0.95×** bar. The separately registered baseline arm measured 362.4 tok/s =
> **0.896×** llama (404.3), reproducing the ~0.896× gap of the previous README
> window. The same change lifts the uniform-Q5_0 controls Qwen2.5-0.5B
> Q5_0 **+21.4 %** and Qwen3-0.6B Q5_0 **+20.2 %**; the prefill and non-Q5_0
> controls are flat (1.004× and 1.000×). The Q5_0 kernel time share falls
> **42.7 % → 35.2 %** (nsys; 168 Q5_0 matmul launches/two tokens; 2.27 → 1.72 ms),
> and the r8 kernel streams Q5_0's 165.1 MiB/token at about **202 GB/s**
> (measured target ≥ 180 GB/s). No optional plane, layout, format, default or
> prefill change.
> **Bar** (pre-registered 2026-12-27 in `scripts/bench_cells/1111-gb10.toml`,
> before any candidate measurement, issue #1111): 0.5B Q4_K_M `tg128`
> candidate/llama **≥ 0.95**, candidate/baseline **≥ 1.03**; prefill and
> Q5_0/Q4_0 controls candidate/baseline **≥ 0.99** — **MET, 5/5 bars, no bar
> miss** (primary 0.9919× / 1.1081×; controls 1.0038×, 1.2138×, 1.2024×,
> 1.0004×).
> **Commit**: `d065ff3` (code + tests + fixture); docs/record commit on top.
> **Date**: 2026-12-27. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0,
> driver 580.196.07, Rust 1.100.1). **Base**: `22f5fe7` (master after #1132).
> **Issue**: [#1111](https://github.com/yusiwen/minfer/issues/1111).

## 1. Background — what the 0.5B `q4_k_m` file actually runs

Issue #1111 correctly identified the remaining 0.5B decode gap: `q5_0_f32_matmul`
was the only quantized decode type used by the README models without an MMVQ
path. Two details from the
current tree sharpen the ticket:

- **The mix is Q5_0 + Q8_0 + Q6_K + Q4_K, not only Q5_0/Q8_0/Q6_K.** A direct GGUF
  census of the cached file shows 24 layers: 12 layers carry five Q5_0 matmul
  tensors + one Q8_0 (`attn_v`) + one Q6_K (`ffn_down`), and 12 carry six Q5_0
  (adding `attn_v`) + one Q4_K (`ffn_down`); `token_embd` is Q5_0 and `output`
  is Q8_0. The Q5_0 matmul weights are **165.1 MiB/token** (Q8_0 139.3, Q6_K
  40.9, Q4_K 28.1 MiB).
- **At the issue's writing the bar was against a pre-#1107 probe.** On the
  current master (after #1107 and #1100) the registered same-window baseline is
  **362.4 tok/s = 0.896× llama (404.3)**, so the ≥ 0.95× bar means **≥ 384.1
  tok/s** (+6.0 % over baseline), not the 355.59/384.44 pair quoted in the
  original text.

A baseline nsys capture of `tg128` (2-token window including warmup; fixed
command in §5) gives the per-token composition:

| kernel | baseline total (2 tokens) | share | per token |
|---|---:|---:|---:|
| `q5_0_f32_matmul` | 2.273 ms | **42.7 %** | 1.137 ms |
| `q8_0_q8_mmvq` | 1.379 ms | 25.9 % | 0.690 ms |
| `q6_k_q8_mmvq_v2_dpl` | 0.412 ms | 7.7 % | 0.206 ms |
| `rms_norm_quant_pad40` | 0.349 ms | 6.6 % | 0.175 ms |
| `q4_k_q8_mmvq_v2` | 0.290 ms | 5.5 % | 0.145 ms |
| other (attention/norms/rope/store/add) | 0.623 ms | 11.6 % | 0.312 ms |

The Q5_0 tensors all have **id = 896** (`ffn_gate/up` od 4864, `attn_q/output`
od 896, `attn_k`/`attn_v` od 128). `q5_0_f32_matmul` streams their 165.1 MiB/token at
about **152 GB/s** — below the ~200 GB/s the Q8_0 raw MMVQ kernel sustains at
the same id — while doing f32 dequant arithmetic and no dp4a.

## 2. Design

### 2.1 Direct raw-22B Q5_0 MMVQ (no plane)

The Q5_0 block is 22 B: `d` f16, `qh` u32, 16 nibble bytes. Element `j` (0..15)
is `(qs[j] & 0xF) + 16*((qh >> j) & 1) - 16`; element `j+16` is the high nibble
plus `qh` bit `j+16`. The kernel keeps the raw layout (no registration-time
plane, no extra memory or map lifecycle):

- `d`, `qh` and the 16 payload bytes use 2-byte-half loads (the 22-B stride is
  only 2-aligned; a misaligned `u32` is the known GB10 err 716);
- the `qh` high bit (the value's 5th bit) is folded into the dp4a byte as
  `nibble | (bit << 4)` (0..31, no cross-byte carry) via the bit-spread
  `n * 0x00204081 & 0x01010101`; the
  **−16** center is one `16*sx` subtraction per block (`sx = Σq8`);
- the per-block math is the q4_0 structure: `d8 * d4 * (dot - 16*sx)`, q8
  pad40 activation from `decode_quantize_native`, and `mmvq_block_reduce`
  (the r8 kernel uses the warp-only part of the same shuffle tree).

The multi-token kernel (`q5_0_q8_mmvq_multi`, nt 2–8) mirrors the q4_0 multi
structure so existing `matmul.rs` single-vs-batched bitwise identity tests keep
both arms on the same arithmetic.

### 2.2 Small-id geometry is the load-bearing part

The first candidate used the existing **one-row-per-block** geometry and the
same 256/2048 floors as Q8_0. It passed the parity gates but missed the bar:
**376.7 tok/s = 0.933× llama (+4.1 %)** on the primary, while the uniform-Q5_0
controls gained **+13.7 % / +16.4 %**. The reason is visible in nsys: the
one-row Q5_0 kernel took 2.214 ms/2 tokens (vs 2.273 ms f32; only 2.6 % faster)
because at id 896 only **28 of 256 lanes** are active and the block reduction
runs on mostly idle warps. The uniform-Q5_0 models also include `ffn_down`
(id 4864) whose 152/256 active lanes hid the problem; 0.5B Q4_K_M's Q5_0
tensors are all id 896.

The landed `q5_0_q8_mmvq_r8` maps **one warp per output row, eight rows per
256-thread block**, each lane owning one 32-element block (`nb <= 32` at
id <= 1024): 224/256 lanes active at id 896 (all 256 at id 1024), no
shared-memory block reduction, and the warp-only shuffle tree matches the
one-row kernel's warp part. Dispatch
selects:

- `nt == 1`, `id % 32 == 0`, `id >= 256`: r8 for `id <= 1024`, one-row for
  `id > 1024`;
- `nt 2..8`, `id % 32 == 0`, `id >= 2048`: one-row multi;
- otherwise the existing f32 kernel (and `MINFER_NO_Q50_MMVQ=1` forces f32).

Q5_0 **prefill** is untouched (the `nt >= 9` GEMM branch is above this arm),
and no producer fusion is changed: Q5_0 models clear `nb_bt_only`, so the
decode inputs are f32 and `decode_quantize_native` quantizes them (the
standalone launches it adds are counted in §5). The Q4_0/Q8_0/Q4_K/Q5_K/Q6_K
gates and kernels are untouched; no optional plane is registered, so
`Weights+planes` is unchanged.

## 3. Implementation

`src/cuda/kernels/mmvq_multi.cu` adds `q5_0_q8_mmvq`, `q5_0_q8_mmvq_multi` and
`q5_0_q8_mmvq_r8`; the core block of the r8 variant is:

```cpp
for (int u = lane; u < nb; u += 32) {
    // d, qh and the 16 nibble bytes: 2-byte-half loads (22-B stride)
    const uint32_t bit_lo = (((qh >> (4 * v)) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t lo = (w & 0x0F0F0F0Fu) | (bit_lo << 4);
    dot = __dp4a((int)lo, (int)xw[v], dot);
    sx  = __dp4a(0x01010101, (int)xw[v], sx);
    // ... hi half ...
    acc += d8 * d4 * (float)(dot - 16 * sx);
}
```

`src/cuda/methods/mmvq.rs` wraps the three launchers (`q5_0_decode_mmvq(_r8|_multi)`),
`src/cuda/methods/dispatch.rs` owns the `Q50_DECODE_MIN_ID = 256`,
`Q50_R8_MAX_ID = 1024`, `Q50_MULTI_DECODE_MIN_ID = 2048` constants and the
Q5_0 arm, and `src/config.rs` + `scripts/env-vars.toml` add the
`MINFER_NO_Q50_MMVQ=1` opt-out. The three new launch sites (`q5_0_q8_mmvq`,
`_r8`, `_multi`) are in
`tests/fixtures/cuda_launch_sites.tsv` and the #162 driver
(`src/cuda/issue162_tests/sites.rs`), taking the audit from 185 to 188 sites.

## 4. Verification

### 4.1 Correctness gates

- `cuda_q5_0_decode_mmvq_parity` (new, device, 0.5B shapes
  `od/id = 128/896, 896/896, 4864/896`): MMVQ vs an independent q5_0 dequant +
  the same q8 activation reference: relative error **6.30e-8..6.56e-8**;
  f32-arm vs MMVQ at 896×896: `max|Δ| = 0.1730`, row scale 52.96, relative
  0.0033, argmax mm = argmax f32 = 722. nt=1 vs nt=3 at id 2048 is
  **bitwise-identical**.
- `cuda_decode_mmvq_shape_gates` (extended): Q5_0 gate edges — id 128 f32 /
  id 256 MMVQ; r8 edge id 1024 MMVQ; `nt=3` id 1024 f32 / id 2048 MMVQ;
  f32-vs-q8 separation is 2.3e-3..3.9e-3 on every arm, so the arm is
  identifiable.
- `cuda_q5_0_decode_mmvq_real_model_tolerance` (new, loads the cached
  0.5B Q4_K_M; skips if absent): prefill unchanged; default vs
  `no_q50_mmvq` decode over 16 greedy steps: **max|Δlogit| = 0.4816** (max
  |logit| 22.83, step 15), **greedy agreement 16/16**; first token identical
  (unchanged prefill). Named tolerance class 1.0 and ≥ steps−2 agreement.
- Mutation (host-side, no kernel rebuild): setting `Q50_DECODE_MIN_ID = 2048`
  makes `cuda_q5_0_decode_mmvq_parity` fail **1 passed / 1 failed** (MMVQ arm
  expected, f32 obtained at id 896) and the gate test fail **0 / 1** at the
  256-floor assertion; restoring 256 returns **2 / 0** and **1 / 0**.
- `scripts/cuda_test.sh --no-fail-fast` on GB10: engine lib **708 / 0 / 23**,
  CLI bin **168 / 0 / 35**, integration **46 / 0 / 6** — all targets
  **922 / 0 / 64** (the two new tests are the +2 over 706/0/23 and 920/0/64).
- `compute-sanitizer --tool memcheck` on `cuda_q5_0_decode_mmvq`: **2 / 0,
  0 errors**; `MINFER_TEST_ISSUE162=1` on the launch-site union: **1 / 0**
  (188 sites, includes `q5_0_q8_mmvq_r8` and `_multi`).
- `FEATURES=cuda scripts/real_model_gates.sh`: **35 / 0** for the 0.5B config
  and **35 / 0** for the Qwen3-0.6B Q8_0 config; `MINFER_NO_Q50_MMVQ=1`
  remains the f32 A/B escape hatch.

### 4.2 A/B fixture

`scripts/bench_cells/1111-gb10.toml` (5 strict alternating rounds × 3 reps,
f16 KV, n_ctx 4096, same-window llama `ca3d5a3e1`; baseline binary
`8a9b53c4…` = the current-master `22f5fe7` build, candidate `43401a8e…`):

| cell | baseline | candidate | llama | candidate / baseline | candidate / llama | bar |
|---|---:|---:|---:|---:|---:|---|
| 0.5B Q4_K_M tg128 | 361.7 | **400.8** | 404.1 | **1.1081×** (+10.8 %) | **0.9919×** | ≥0.95 ✓ / ≥1.03 ✓ |
| 0.5B Q4_K_M pp2048 | 31,198 | 31,317 | — | **1.0038×** | — | ≥0.99 ✓ |
| 0.5B Q5_0 tg128 | 335.5 | **407.3** | — | **1.2138×** (+21.4 %) | — | ≥0.99 ✓ |
| Qwen3-0.6B Q5_0 tg128 | 282.3 | **339.5** | — | **1.2024×** (+20.2 %) | — | ≥0.99 ✓ |
| Qwen3-0.6B Q4_0 tg128 | 340.6 | 340.8 | — | **1.0004×** | — | ≥0.99 ✓ |

All 5 bars pass, `bar_misses = []`, `--strict-bars` exit 0. The baseline
registration (same fixture, candidate arm pointed at the baseline binary)
recorded the baseline arm **362.4 tok/s vs llama 404.3 = 0.896×** (its
identical-binary second arm read 363.0 = 0.898×), and the first one-row
attempt recorded **376.7 = 0.9326×**; both are kept in the record as the
iteration that motivated r8.

The fixture header, written when the bar was pre-registered, describes the
0.5B file as Q5_0/Q8_0/Q6_K (the issue's premise). The §1 census found the 12
Q4_K `ffn_down` layers as well; the cells, arms and bar values did not change.

### 4.3 nsys kernel decomposition (same 0.5B tg128 command)

`nsys profile -t cuda -o <out> -- <binary> bench -p 0 -n 128 -r 1 --n-ctx 4096
<model>`; `nsys stats --report cuda_gpu_kern_sum --format csv`. The capture
contains two tokens. The file holds 132 Q5_0 matmul tensors per token; FusedFFN
folds the 24 gate+up pairs and FusedQKV folds the 12 all-Q5_0 q/k/v triples, so
the 168 Q5_0 launches are 84/token; 98 `rms_norm_quant_pad40` = 49/token.

| kernel | baseline | first one-row | final r8 |
|---|---:|---:|---:|
| Q5_0 decode | 2.273 ms (42.7 %) `q5_0_f32_matmul` | 2.214 ms (41.1 %) `q5_0_q8_mmvq` | **1.716 ms (35.2 %) `q5_0_q8_mmvq_r8`** |
| `q8_0_q8_mmvq` | 1.379 ms | 1.395 ms | 1.382 ms |
| `q6_k_q8_mmvq_v2_dpl` | 0.412 ms | 0.412 ms | 0.408 ms |
| `q4_k_q8_mmvq_v2` | 0.290 ms | 0.296 ms | 0.296 ms |
| `quantize_q8_0_pad40` (Q5_0 consumers) | none | 0.092 ms (1.7 %, 72×) | 0.100 ms (2.1 %, 72×) |
| all kernels | 5.326 ms | 5.382 ms | **4.878 ms** |

Per token the Q5_0 kernel drops from ~1.137 ms (152 GB/s) to ~0.858 ms
(**~202 GB/s** over 165.1 MiB/token), meeting the ≥180 GB/s kernel target;
the remaining standalone activation quantize is 0.050 ms/token and is the
main residual optimisation candidate (see §6).

## 5. README Performance window

The README Performance table and `docs/assets/readme-performance.svg` were refreshed in a new
window of `scripts/bench_cells/readme-perf-gb10.toml` (8 models / 16 cells, `pp2048` + `tg128`,
5 strict alternating rounds × 3 reps, f16 KV, `n_ctx=4096`, default env, same-window llama.cpp
`ca3d5a3e1`), using the same candidate binary as the A/B window (`43401a8e…`; llama-bench binary
`ba18aeb9…`). The README window is report-only — its fixture has no bars — and the formal bar
verdicts remain §4.2.

- **0.5B Q4_K_M**: decode **360.0 → 396.9 tok/s** (+10.2 %) = **0.891× → 0.993×** llama (399.9);
  prefill 31,302 tok/s (1.124×; window drift from 1.115×). The A/B fixture measured 361.7 → 400.8
  = 0.992×, so the two windows agree to 0.1 %.
- **Controls**: prefill is ahead on every row **1.056–1.316×**; decode is ahead on 7B Q4_K_M
  (**1.112×**), 7B Q4_0 (**1.029×**), 14B Q4_K_M (**1.043×**), at parity on 0.5B Q4_K_M (0.993×),
  and behind on Qwen3-0.6B Q8_0 (0.962×), Qwen3-0.6B Q4_K_M (0.844×), 7B Q5_K_M (0.946×) and
  7B Q8_0 (0.970×). Non-target rows moved by window drift only (≤ 2.3 % vs record 209; Qwen3 Q8_0
  decode 0.990× → 0.962× is llama 282.9 → 292.1 with minfer 280.1 → 280.9, and the q8_0 path is
  untouched by #1111).
- **Memory**: `Weights+planes` is unchanged (0.5B 0.90, Qwen3 Q8_0 1.86, Qwen3 Q4_K_M 1.00,
  7B Q4_K_M 8.91, 7B Q5_K_M 8.23, 7B Q4_0 5.44, 7B Q8_0 24.87, 14B Q4_K_M 20.37 GiB); #1111 adds
  no plane, registration or lifecycle change.
- **Window hygiene — page-cache pressure.** The first pass loaded the 14B and 7B Q8_0 cells with
  only ~14–19 GiB free of 124 GiB because model files had filled the page cache. `cudaMemGetInfo`
  reports that free, so the 14B load's optional-plane budget was zero (`raw weights 12819 MiB`,
  `reserve 3960 MiB`, `load started with 15842 MiB free`) and its four planes were skipped; 7B Q8_0
  skipped two q80 planes. In that state 14B prefill read 1,622 tok/s (0.955× llama). Evicting the
  model files from page cache (`POSIX_FADV_DONTNEED`, free 52 GiB) and re-running those four cells
  restored zero skips, 14B prefill **2,034 tok/s (1.198×)** and 7B Q8_0 prefill **4,077 tok/s
  (1.085×)**. The table below uses those four re-run cells and the first-pass cells for the other
  12. The record-209 (`977384ef…`) and current-master (`8a9b53c4…`) binaries reproduce ~1,629
  tok/s for 14B prefill in the low-memory state, confirming it is the memory state and not #1111.
  The admission rule is
  documented in [MEMORY-POLICY-DESIGN.md §1.1](../MEMORY-POLICY-DESIGN.md); surfacing the skips and
  the benchmark precondition is follow-up [#1133](https://github.com/yusiwen/minfer/issues/1133).
- **Tolerance class**: the README prose keeps the #1107 tolerance note and adds the 0.5B Q4_K_M /
  #1111 Q5_0 clause; formal bar verdicts remain in §4.2 (5/5) and record 209 §4 (three ratio
  misses, not reclassified).
- **SVG**: regenerated from the same medians with the source footer pointing at this record; checked
  in headless Chromium in light and dark mode at 1120×760 (`/tmp/1111/svg-light.png`,
  `/tmp/1111/svg-dark.png`): all eight rows, prefill 1.056–1.316× and decode 0.844–1.112× visible,
  no clipping or label overlap.

**Raw README-window medians and ranges** (5 rounds × 3 reps; 8 models / 16 cells; candidate
`43401a8e…`, llama `ca3d5a3e1` `17a3e3ee…`; ranges are min–max over the 5 round medians; 7B Q8_0
and 14B Q4_K_M are the clean-memory re-run cells):

| Model | Prefill minfer (median, range) | Prefill llama (median, range) | ratio | Decode minfer (median, range) | Decode llama (median, range) | ratio | Weights+planes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct Q4_K_M | 31,302 (30,916–31,428) | 27,857 (27,587–28,080) | 1.124× | 396.9 (395.5–397.3) | 399.9 (398.0–400.2) | 0.993× | 0.90 GiB |
| Qwen3-0.6B Q8_0 | 28,011 (27,622–28,108) | 22,612 (22,427–22,685) | 1.239× | 280.9 (280.4–281.3) | 292.1 (291.2–292.3) | 0.962× | 1.86 GiB |
| Qwen3-0.6B Q4_K_M | 29,082 (28,587–29,191) | 22,103 (21,868–22,173) | 1.316× | 311.4 (310.5–311.6) | 368.9 (367.9–369.7) | 0.844× | 1.00 GiB |
| Qwen2.5-7B-Instruct Q4_K_M | 4,121 (4,110–4,135) | 3,453 (3,442–3,462) | 1.193× | 53.8 (53.5–53.9) | 48.4 (48.3–48.4) | 1.112× | 8.91 GiB |
| Qwen2.5-7B-Instruct Q5_K_M | 3,724 (3,664–3,734) | 3,377 (3,371–3,389) | 1.103× | 39.8 (39.7–39.9) | 42.0 (42.0–42.0) | 0.946× | 8.23 GiB |
| Qwen2.5-7B-Instruct Q4_0 | 4,019 (4,016–4,028) | 3,806 (3,797–3,811) | 1.056× | 57.5 (57.4–57.5) | 55.9 (55.9–55.9) | 1.029× | 5.44 GiB |
| Qwen2.5-7B-Instruct Q8_0 | 4,077 (4,060–4,101) | 3,759 (3,740–3,764) | 1.085× | 30.4 (30.1–30.7) | 31.3 (31.2–31.4) | 0.970× | 24.87 GiB |
| Qwen2.5-14B-Instruct Q4_K_M | 2,034 (2,025–2,041) | 1,697 (1,693–1,709) | 1.198× | 25.6 (25.4–25.6) | 24.5 (24.5–24.5) | 1.043× | 20.37 GiB |

Commands (GB10, repository root; output `/tmp/bench-readme-1111/` for the 12 first-pass cells and
`/tmp/bench-readme-1111-rerun/` for the 7B Q8_0 / 14B cells; each has `summary.json`,
`rounds.jsonl` and `logs/`):

```bash
python3 scripts/bench_matrix.py preflight \
  --config scripts/bench_cells/readme-perf-gb10.toml --out /tmp/bench-readme-1111 \
  --gpu GPU-2645914f-0407-40bb-f9ad-589aa581df2c \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary minfer_current=/tmp/1111/bin/minfer-cand-r8 \
  --binary llama=$HOME/git/reading/llama.cpp/build/bin/llama-bench \
  --cuda-home /usr/local/cuda-13.0
# the same flags with `run` for the 12 first-pass cells; then, after evicting model files
# from page cache, one `run` into /tmp/bench-readme-1111-rerun with:
#   --cell gb10-7b-q80-pp2048 --cell gb10-7b-q80-tg128 \
#   --cell gb10-14b-q4km-pp2048 --cell gb10-14b-q4km-tg128
```

The README-window ratios are report-only and differ from the formal A/B window (0.5B Q4_K_M
0.993× here vs 0.992× A/B); the pre-registered bar verdicts remain §4.2.

## 6. Scope, memory and follow-ups

- **No optional plane / memory change**: the raw Q5_0 registration is the only
  buffer; `Weights+planes` stays the window's value (0.90 GiB for 0.5B
  Q4_K_M). A split plane (~+55 % of Q5_0 bytes) was rejected up front: the
  kernel target was met without it, and it would add registration, budget and
  release-lifecycle surface.
- **Prefill unchanged**: no Q5_0 prefill kernel/registration change; the
  fixture's pp2048 control is 1.0038× and the new kernel is not reachable for
  `nt >= 9`.
- **A2000 not re-measured**: the work ran on the idle spark; the A2000 row is
  derived **+2** (710 / 0 / 24, all targets 924 / 0 / 65). No tier-specific
  Q5_0 gate was introduced; if a future A2000 check shows the id≥256 r8 gate
  regresses there, that is a small follow-up rather than a blocker for this
  GB10 bar.
- **Follow-ups**: [#1108](https://github.com/yusiwen/minfer/issues/1108)
  remains the general small/medium-id geometry for Q8_0/Q4_K/Q6_K (and the
  q8_0 output + 12 `attn_v` at id 896, now 28.3 % of kernel time); fusing the
  remaining Q5_0-consumer `quantize_q8_0_pad40` launches (72×, 2.1 %) into
  producers is a candidate follow-up. #851 (f16 hd64) and #1117 (Turing q80
  admission) are untouched. [#1133](https://github.com/yusiwen/minfer/issues/1133)
  tracks surfacing optional-plane skips and the page-cache/free-memory
  precondition observed in the README window (§5).
- **Tolerance class**: Q5_0 decode is now q8-activation MMVQ; greedy output
  may differ from the f32 arm on near-ties. The README tolerance note and the
  real-model gate carry that statement; prefill and all non-Q5_0 paths keep
  their existing numerics.

<- [213 · #1118 q80 plane map lifecycle](./213-q80-plane-lifecycle.md) ·
[Index](./index.md) · [#1111](https://github.com/yusiwen/minfer/issues/1111)
