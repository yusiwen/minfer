# 226 · #1167 — Qwen3-4B/8B README rows: the Qwen3 decode epilogues transfer to hidden 2560/4096

> **Result**: four Qwen3-4B/8B rows measured in one clean GB10 window (minfer at master `386551a` /
> binary `d23dc2cc…` vs `llama-bench` at `ca3d5a3e1` / binary `ecbf4d5b…`, f16 KV, `n_ctx=4096`,
> 3 reps × 5 strict alternating rounds, zero optional-plane skips). Prefill pp2048 is ahead on every
> row: **Qwen3-4B Q4_K_M 6,304.7 tok/s = 1.235× llama (5,104.9)**, **Qwen3-4B Q8_0 6,122.0 = 1.134×
> (5,396.8)**, **Qwen3-8B Q4_K_M 3,752.8 = 1.169× (3,210.8)**, **Qwen3-8B Q8_0 3,569.2 = 1.036×
> (3,445.4)**. Decode tg128: 4B Q4_K_M **89.68 tok/s = 1.095× (81.91)**, 8B Q4_K_M **50.53 = 1.097×
> (46.06)**, 4B Q8_0 **55.49 = 1.039× (53.43)**, 8B Q8_0 **28.94 = 0.981× (29.50)** — every ratio is
> range-separated. The Qwen3 epilogues transfer: both Q4_K_M files run **18 mixed-quant (#1109) + 18
> concat (#1135)** layers and both Q8_0 files **36 concat** layers at hidden width 2560/4096, exactly
> the paths Qwen3-0.6B (hidden 896) runs; no new gate or engine change was needed. `Weights+planes`
> **5.89 / 15.91 / 11.52 / 30.65 GiB** (4B Q4_K_M / 4B Q8_0 / 8B Q4_K_M / 8B Q8_0; 327 / 506 / 328 /
> 506 optional planes admitted, 0 skipped). README Performance, the 12-row SVG and the tolerance note
> updated; fixture 8 → 12 models and 16 → 24 cells; `bench_matrix.py --selftest` 92 PASS / 0 FAIL.
> **Commit**: fixture `cf50fa2`; no engine change — minfer is master `386551a` (binary
> `d23dc2cc…`); this record, README and SVG follow in the docs commit. **llama.cpp**: `ca3d5a3e1`
> (binary `ecbf4d5b…`). **Date**: 2026-12-29. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0,
> driver 580.196.11, Rust 1.100.1). **Issue**: [#1167](https://github.com/yusiwen/minfer/issues/1167).

## 1. Background — the Qwen3 rows were 0.6B only

The README Performance table carried two Qwen3 rows, both Qwen3-0.6B (Q8_0 / Q4_K_M, hidden 896,
feed-forward network (FFN) 3072, 28 blocks). The Qwen3 decode epilogues — #1109's mixed-quant
`FusedQkvNorm` and #1135's homogeneous concat epilogue — had therefore only ever been measured on
those shapes. Plan item **D8** asks the transfer question: do they still apply, and still pay, when
the hidden width grows to 2560 (Qwen3-4B) / 4096 (Qwen3-8B), the block count is 36, and `attn_v` /
`ffn_down` stay Q6_K in a Q4_K_M mix?

Four GGUFs were downloaded to `~/.cache/minfer/models/hf/Qwen/` on 2026-12-29 and pinned by hash in
the fixture:

| file | size (B) | sha256 |
|---|---:|---|
| `Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf` | 2,497,280,256 | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` |
| `Qwen3-4B-GGUF/Qwen3-4B-Q8_0.gguf` | 4,280,404,704 | `8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300` |
| `Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf` | 5,027,783,488 | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| `Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf` | 8,709,518,112 | `408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6` |

## 2. Census — metadata, tensor mix, and which epilogue each layer takes

`minfer info` and an independent GGUF header parse agree on the metadata: `general.architecture =
qwen3`, 36 blocks, 32 query / 8 KV heads, `key_length = value_length = 128` (hd 128 decoupled),
key-value (KV) dim 1024, context 40960, `rope.freq_base = 1e6`; hidden 2560 (4B) / 4096 (8B) and
FFN 9728 / 12288.

| model | F32 | Q4_K | Q6_K | Q8_0 | output head |
|---|---:|---:|---:|---:|---|
| Qwen3-4B Q4_K_M | 145 | 216 | 37 | — | tied (`token_embd` Q6_K) |
| Qwen3-4B Q8_0 | 145 | — | — | 253 | tied (`token_embd` Q8_0) |
| Qwen3-8B Q4_K_M | 145 | 217 | 37 | — | separate `output.weight` Q6_K; `token_embd` Q4_K, embedding-only |
| Qwen3-8B Q8_0 | 145 | — | — | 254 | separate `output.weight` Q8_0; `token_embd` Q8_0, embedding-only |

The 145 F32 tensors are the norms (`output_norm`, and per block `attn_norm`, `ffn_norm`,
`attn_q_norm`, `attn_k_norm`). The Q4_K_M recipe is **mixed per layer**, and both 4B and 8B carry
the same pattern. Layers `0,1,2,3,6,9,12,15,18,21,24,27,30,31,32,33,34,35` (18) have `attn_v` Q6_K
and `ffn_down` Q6_K while `q`/`k` are Q4_K; layers `4,5,7,8,10,11,13,14,16,17,19,20,22,23,25,26,28,29`
(18) are all-Q4_K. So the three QKV inputs have **two** quant types (q4_K, q4_K, q6_K) in 18
layers, which take the #1109 mixed epilogue, and **one** type (q4_K, q4_K, q4_K) in 18 layers,
which take the #1135 concat epilogue. The two Q8_0 files are homogeneous Q8_0 on all 36 layers, so
they take concat on all 36. The mixed layers are exactly the Q6_K `ffn_down` layers. The fused FFN
(`fused_ffn`, gate+up concat) is independent of the QKV epilogue and runs on all 36 layers in both
files.

**Decode graph (trace evidence).** `MINFER_TRACE=… ./target/release/minfer --greedy -n 2 --n-ctx 256
<model> hi` on the master `386551a` binary; the four traces were compared node by node:

| model | decode nodes | `fused_qkv_norm` | Mixed (#1109) | Concat (#1135) | `fused_ffn` | `matmul` | prefill nodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B Q4_K_M | 368 | 36 | **18** | **18** | 36 | 73 | 731 |
| Qwen3-4B Q8_0 | 368 | 36 | 0 | **36** | 36 | 73 | 731 |
| Qwen3-8B Q4_K_M | 368 | 36 | **18** | **18** | 36 | 73 | 731 |
| Qwen3-8B Q8_0 | 368 | 36 | 0 | **36** | 36 | 73 | 731 |

The decode graph is identical in size and op mix for all four files (368 nodes: `rms_norm` 73,
`matmul` 73, `add` 72, `fused_qkv_norm` 36, `kvcache_load` 36, `attn` 36, `fused_ffn` 36, `input` 5,
`get_rows` 1). What changes is the **epilogue inside each `fused_qkv_norm`**, which the trace exposes
via `meta.mixed_qkv` (q/k q4_K, v q6_K) or via a single `weight` + `wtype` concat descriptor. The mixed
epilogue's `FusedQkvNormMeta` carries `mixed_qkv { q_weight, k_weight, v_weight, q_ttype, k_ttype,
v_ttype }` and `nh 32 / nk 8 / nqt 4096 / nkt 1024 / hd 128`; the concat descriptor carries the
fused `weight` name and `wtype`. Both gates are generic over the Qwen3 shape: f16/f32 KV, hd 128,
non-packed, ≥2 quant types for mixed, homogeneous types for concat. No shape threshold blocked the
medium hidden widths.

The **prefill** graph is 731 nodes for every file — `matmul` 253, `rms_norm` 73, `qk_norm` 72, `rope`
72, `add` 72, `kvcache_store` 36, `kvcache_load` 36, `attn` 36, `silu` 36, `swiglu` 36, `input` 6,
`get_rows` 3 — with **no** fused epilogue: the QKV/FFN decode epilogues are decode-only by design, as
on Qwen3-0.6B. The prefill numbers in §4 therefore measure the unfused chain, not the epilogue.

**Optional planes (consumer-aware admission, #1116).** The 4B/8B files land the same plane families
as the small Qwen3 files, and every tensor that asks for a plane gets one:

- 4B Q4_K_M: **327** = `q4k_dsc` 216 + `q6k_dpl` 37 + `q6k_dsc` 37 + `q6k_exp` 37 (tied
  `token_embd` is Q6_K).
- 4B Q8_0: **506** = `q80_p32` 253 + `q80_pad48` 253 (all 253 Q8_0 tensors, tied head included).
- 8B Q4_K_M: **328** = `q4k_dsc` 217 + `q6k_*` 37 each; the extra `q4k_dsc` is the separate Q4_K
  `token_embd`.
- 8B Q8_0: **506** = `q80_p32` 253 + `q80_pad48` 253; the file has 254 Q8_0 tensors, but the
  embedding-only `token_embd` gets no Q8_0 planes while the separate `output.weight` keeps them
  (#1116), so the count is 253 × 2 like the tied 4B file.

## 3. Fixture and window protocol

- `scripts/bench_cells/readme-perf-gb10.toml` (`cf50fa2`): four models (paths + sha256 above) and
  eight cells — `gb10-4b-q4km-pp2048`, `gb10-4b-q4km-tg128`, `gb10-4b-q80-pp2048`,
  `gb10-4b-q80-tg128`, `gb10-8b-q4km-pp2048`, `gb10-8b-q4km-tg128`, `gb10-8b-q80-pp2048`,
  `gb10-8b-q80-tg128` — under the unchanged protocol: f16 KV (`MINFER_CACHE_TYPE=f16`), `n_ctx 4096`,
  `minfer_n = 0` prefill / `128` decode, 3 reps × 5 strict alternating rounds. Fixture is 12 models /
  24 cells; `require_zero_plane_skips = true` is kept and the `bench_matrix.py` selftest's cell count
  goes 16 → 24.
- **Binaries**: minfer built from master `386551a` in the D8 worktree (binary
  `d23dc2cca4932a14b03a558c1df77dde9c620b9e1fd8bb7a2ed5888cfca7df56`); `llama-bench` built from
  `ca3d5a3e1` (binary `ecbf4d5bddd998422f62366f298ed3c9d836338bcc3fca35169b85397d8cc640`); every
  run JSON's `build_commit` was `ca3d5a3e1` (`checks.llama_build_commits_seen = ['ca3d5a3e1']`).
- **Preconditions**: model files evicted from page cache before the run (30 GGUFs, 64.1 GiB;
  `free -g` 112 GiB); the four loads started with 94.2–94.8 GiB free of 124.5 GiB and admitted
  every plane (the page-cache effect is record 214/216 and #1133).
- **Window**:
  `python3 scripts/bench_matrix.py run --config scripts/bench_cells/readme-perf-gb10.toml --out
  ~/.cache/minfer/d8/bench-qwen3-medium --gpu GPU-2645914f-0407-40bb-f9ad-589aa581df2c
  --models-root ~/.cache/minfer/models/hf/Qwen --binary minfer_current=./target/release/minfer
  --binary llama=~/.cache/minfer/d8/llama-ca3d5a3e1/build/bin/llama-bench --cuda-home
  /usr/local/cuda-13.0 --only cells --cell …` (the eight cells above). The README fixture has **no
  pass/fail bars and no identity/nsys cells**: it is a reported window, not a gated A/B
  (`strict_bars = false`, `bar_misses = 0`; `identity_failures = 0` is vacuous here).

## 4. Results — medians, ranges, ratios

Raw medians and ranges from `summary.json` (five rounds of 3 reps each; ranges are round medians):

| row | prefill minfer (median, range) | prefill llama (median, range) | pp ratio | decode minfer (median, range) | decode llama (median, range) | tg ratio | Weights+planes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B Q4_K_M | 6,304.72 (6,265.52–6,386.34) | 5,104.94 (5,076.91–5,111.86) | **1.2350×** | 89.68 (89.62–89.79) | 81.91 (81.60–81.95) | **1.0948×** | 5.89 GiB |
| Qwen3-4B Q8_0 | 6,122.02 (6,069.93–6,145.76) | 5,396.80 (5,380.30–5,406.81) | **1.1344×** | 55.49 (55.43–55.51) | 53.43 (53.25–53.46) | **1.0385×** | 15.91 GiB |
| Qwen3-8B Q4_K_M | 3,752.80 (3,739.95–3,771.32) | 3,210.78 (3,196.00–3,215.46) | **1.1688×** | 50.53 (50.37–50.63) | 46.06 (45.99–46.07) | **1.0972×** | 11.52 GiB |
| Qwen3-8B Q8_0 | 3,569.17 (3,558.97–3,582.11) | 3,445.40 (3,437.14–3,459.80) | **1.0359×** | 28.94 (28.82–29.16) | 29.50 (29.47–29.57) | **0.9810×** | 30.65 GiB |

**Every one of the eight ratios is range-separated** (no minfer round crosses a llama round in the
opposite direction). Prefill is ahead on all four rows (**1.036–1.235×**); decode is ahead on three
(4B Q4_K_M **1.095×**, 8B Q4_K_M **1.097×**, 4B Q8_0 **1.039×**) and behind on one (8B Q8_0
**0.981×**, minfer max 29.16 < llama min 29.47).

**Transfer verdict.** The Qwen3 decode epilogues transfer to the medium hidden widths:

- The **Q4_K_M** rows behave like Qwen3-0.6B Q4_K_M (1.020× decode) and better: 4B **1.095×**, 8B
  **1.097×** decode, with the largest prefill ratios in the window (4B **1.235×**, 8B **1.169×**).
  The 18 mixed layers run #1109 and the 18 concat layers run #1135. A single mixed file therefore
  exercises both epilogues, per layer, with no shape-specific fallback.
- The **Q8_0** rows keep the known Q8_0 ordering: 0.6B Q8_0 0.990× (record 218), 7B Q8_0 0.975×
  (record 216), 4B Q8_0 **1.039×**, 8B Q8_0 **0.981×**. The Q8_0 decode path is launch/epilogue-bound
  rather than weight-bandwidth-bound (record 205/#1105), and the residual is tracked by the open
  Qwen3 Q8_0 concat work (#1135); the 8B row is an additional measurement for it. No medium-shape
  regression is visible, and no new medium-shape lever is proposed: the two Q4_K_M rows already clear
  llama decode, and the only behind row is the familiar Q8_0 ordering.
- Prefill stayed ahead on all four rows with the unfused prefill graph; the 4B/8B prefill rows are
  consistent with Qwen3-0.6B (1.234× Q8_0 / 1.324× Q4_K_M, record 218).

The visible ordering inside a file is also consistent with bandwidth: 4B Q4_K_M (5.89 GiB) decodes
at 89.7 tok/s vs 4B Q8_0 (15.91 GiB) at 55.5 tok/s; 8B Q4_K_M (11.52 GiB) at 50.5 vs 8B Q8_0
(30.65 GiB) at 28.9.

## 5. `Weights+planes` accounting

`Weights+planes` is `memory_report.weights_bytes` (`minfer_memory_weights_bytes` after one tiny
request, `MINFER_CACHE_TYPE=f16`, `--n-ctx 4096`), excluding KV, the activation pool, scratch and
runtime overhead (record 204 §4; GB10 does not expose peak VRAM through `nvidia-smi`). The load's own
plan in `rounds.jsonl` (`optional_planes.load`) splits that number **exactly** into `raw_bytes` and
`used_bytes`:

- `raw_bytes` are the base registrations: raw tensors + Q6_K 224-byte padding + fused concat copies
  (QKV copies on the 18 concat layers, gate+up copies on all 36).
- `used_bytes` are the admitted optional planes.

The startup `offload:` line reports the raw **tensor** bytes (no padding/copies), which is the
"offload raw" column earlier records use:

| model | startup offload raw (MiB) | plan raw (MiB) | admitted planes (MiB) | `weights_bytes` (B) | GiB | planes admitted |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-4B Q4_K_M | 2,375.9 | 3,535.8 | 2,496.4 | 6,325,237,760 | 5.89 | 327 (q4k_dsc 216; q6k_dpl/dsc/exp 37 each) |
| Qwen3-4B Q8_0 | 4,076.4 | 6,467.0 | 9,829.5 | 17,088,272,384 | 15.91 | 506 (q80_p32 253; q80_pad48 253) |
| Qwen3-8B Q4_K_M | 4,789.2 | 7,059.8 | 4,736.8 | 12,369,788,928 | 11.52 | 328 (q4k_dsc 217; q6k_dpl/dsc/exp 37 each) |
| Qwen3-8B Q8_0 | 8,300.4 | 12,890.3 | 18,494.4 | 32,909,774,848 | 30.65 | 506 (q80_p32 253; q80_pad48 253) |

For comparison with record 204's table, `planes = weights+planes − startup offload raw`:
**3,656.3 / 12,220.2 / 7,007.6 / 23,084.8 MiB** (4B Q4_K_M / 4B Q8_0 / 8B Q4_K_M / 8B Q8_0). That
remainder is larger than the plan's `used_bytes` because it also carries the concat copies and Q6_K
padding counted in plan raw (~1.13 GiB on 4B Q4_K_M); the plan split above is the exact one.

Measured with `minfer serve --n-ctx 4096 --n-slots 1` + one `max_tokens: 1` chat request and a
`/metrics` scrape per model, default env (all four loads: "all 36 blocks + embed/output on cuda",
zero skipped planes).

## 6. Tolerance note and what these rows claim

There is **no engine change** in this window: the measured binary is master `386551a`. The rows
inherit the tolerance picture already documented for Qwen3:

- the Q4_K_M rows' 18 mixed layers run the #1109 mixed-quant epilogue, a q8-activation tolerance
  class (same as Qwen3-0.6B Q4_K_M; no bitwise claim against an f32 arm);
- their 18 concat layers, and all 36 layers of the Q8_0 rows, run the #1135 concat epilogue, which is
  bitwise by construction (its parity gate asserts it);
- the README window is reported, not gated: no bar, no identity dump and no nsys cell are declared
  by the fixture, and this record makes no new bitwise or identity claim. The median ratios are the
  claim; the ranges above show the separation.

README Performance's tolerance-class note gains one paragraph: the four Qwen3-4B/8B rows inherit
that picture (mixed layers → q8-activation tolerance class; concat layers → bitwise by construction).

## 7. Verification

- **Fixture/selftest**: `python3 scripts/bench_matrix.py --selftest` — **92 PASS / 0 FAIL**; the
  README config parses as 12 models / 24 cells with `require_zero_plane_skips = true`.
- **Window**: exit 0, 80 logs (8 cells × 2 arms × 5 rounds); `checks`: `command_failures` 0,
  `provenance_failures` 0, `identity_failures` 0, `nsys_expected_failures` 0, `bar_misses` 0,
  `llama_build_commits_seen = ['ca3d5a3e1']`, `plane_skip_rounds` 0, `plane_skip_failures` 0,
  `strict_planes = true`, `plane_skips = []`; `grep -c "optional weight plane .* skipped" logs/*.log`
  summed over the 80 logs is **0**; admitted per model 327 / 506 / 328 / 506, skipped 0.
- **Traces**: four `MINFER_TRACE` files (9-token prefill + 2-step decode); decode 368 nodes with
  `fused_qkv_norm` 36 = 18 Mixed + 18 Concat (Q4_K_M) / 36 Concat (Q8_0); prefill 731 nodes with no
  fused epilogue. `minfer info` matched the independent GGUF parse on metadata and tensor types.
- **Memory**: four `minfer serve` runs + `/metrics` scalps; plan raw + used = `weights_bytes` exactly
  for each model; zero skipped planes.
- **README and SVG**: table gains four rows (4B after 0.6B, 8B after 7B), window note now names four
  GB10 windows and record 226, narrative (prefill 1.036–1.324×; ahead/behind lists; transfer
  sentence) and tolerance note updated; `docs/assets/readme-performance.svg` regenerated with 12 rows
  (viewBox 900×786, axes unchanged at prefill 0.95–1.35 / decode 0.70–1.15), computed from these
  medians, aria label + footer naming record 226; rendered in headless Chromium at 1120×1000 in
  light and dark (all rows, value labels, parity lines, grid and the two footer lines fit; dark
  background `#0d1117`); `scripts/check_figures.py --root . --strict` — 52 figures / 401 pages, 0
  errors / 0 warnings; `scripts/check_figures_tests.py` — OK.
- **Doc gates** (run on the branch): links, line anchors, pins 16/16, anchor drift, hashes (0
  unexcused), includes, counts, code copies, citations, status, baselines, support matrix, env vars,
  build_book, book links/coverage, figures, dead-code annotations, `git diff --check` — all green;
  see the PR's CI for the complete run.
- **No device suite or A/B mutation evidence is claimed**: no Rust source, kernel, launch site, op,
  plane family, default or environment variable changed; CUDA suite counts and `TEST-BASELINES.md`
  are unchanged.

## 8. Scope, follow-ups, lessons

- **Scope**: two scripts/fixture files (`scripts/bench_cells/readme-perf-gb10.toml`,
  `scripts/bench_matrix.py` selftest) and docs (README, SVG, record 226, SUMMARY, index, campaign)
  only. The fixture gains four models / eight cells; no engine code, no gate, no new persistent
  state.
- **Follow-ups**:
  - Qwen3-8B Q8_0 decode **0.981×** (separated) is the only new row behind llama; it is the same
    Q8_0 decode ordering as 0.6B Q8_0 (0.990×) and 7B Q8_0 (0.975×), and #1135 (open) owns the
    Qwen3 Q8_0 residual; the 4B Q8_0 1.039× and 8B Q8_0 0.981× rows are now recorded measurements
    for it. No new issue was filed for a known ordering; a future Q8_0 decode lever should treat the
    8B Q8_0 row as a target.
  - Plan **D8**'s remaining items are separate: Metal Qwen3 mixed-quant epilogue (needs a real Mac
    verification record) and #856 (Metal Qwen3-0.6B packed-vs-f32 gate); A2000/Turing per-card
    validation (#1069, #1071). None of them is measured here.
- **Lessons**:
  1. **A "mixed" Q4_K_M file is mixed per layer, not per model.** 18 layers carry q6_K `attn_v`/
     `ffn_down` and run the #1109 mixed epilogue; 18 are all-Q4_K and run the #1135 concat epilogue.
     Read the layer mix from the tensor index and confirm it in the trace (`meta.mixed_qkv`), not
     from the file name or layer 0 alone.
  2. **Generic epilogue gates transfer unchanged.** The #1109/#1135 gates never mention hidden width
     or block count; hidden 2560/4096 and 36 blocks fused all 36 layers in every file with no new
     gate. That is the transfer result: the shape predicates that matter are hd 128, f16/f32 KV and
     non-packed, all already true at 0.6B.
  3. **`weights_bytes` is plan raw + admitted planes, not "file + planes".** Plan raw includes the
     fused concat copies and Q6_K 224-byte padding (the startup `offload:` line does not); Q6_K
     padding and fused concat copies are why plan raw exceeds the startup raw by 1.13 / 2.33 / 2.22 /
     4.48 GiB on these files (4B Q4_K_M / 4B Q8_0 / 8B Q4_K_M / 8B Q8_0; §5). Report the plan split
     when comparing memory across records.
  4. **A README window is reported, not gated.** With no bars, no identity cell and no nsys cell,
     `checks.identity_failures = 0` proves nothing; the evidence for a README row is the fixture
     hash, the binary hashes, the zero-skip assertion and the range separation.

← [225 · #1140 + #1163: one pin grammar for the checker and the Repoint-pins bot](./225-repoint-pin-grammar.md) ·
[Index](./index.md) · [#1167](https://github.com/yusiwen/minfer/issues/1167)
