# 203 · #1099 — README CUDA Performance refresh: GB10 pp2048/tg128, llama.cpp `ca3d5a3e1`, SVG summary

> **Extended:** the full 8-row Qwen2.5 + Qwen3 table, re-measured in one later window, is
> [record 204](./204-qwen3-readme-performance.md); the six-row Qwen2.5 numbers below remain
> this record's window and the historical reference.

> **Result**: the README Performance section is refreshed to one current protocol and one
> window: GB10, **pp2048 prefill + tg128 decode**, f16 KV, `n_ctx=4096`, default env,
> 3 reps × 5 strict alternating rounds (medians), against llama.cpp `ca3d5a3e1`. Six models
> are covered (0.5B Q4_K_M; 7B Q4_K_M/Q5_K_M/Q4_0/Q8_0; 14B Q4_K_M); prefill is ahead on
> every row (**1.056–1.207×**) and decode is ahead on 7B Q4_K_M (**1.139×**), 7B Q4_0
> (**1.048×**) and 14B Q4_K_M (**1.065×**), at 0.982× on 7B Q8_0, and behind on 0.5B
> Q4_K_M (0.883×) and 7B Q5_K_M (0.867×). A self-contained SVG ratio chart is added to the
> README; the memory column is defined as resident **weights + optional planes**
> (`memory_report.weights_bytes`). The fix for the decode regression found while measuring
> is record 202 (#1100); all numbers here are post-fix.
> **Date**: 2026-12-22. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver
> 580.196.07). **Base**: `e004e97` + #1100. **Fixture**:
> `scripts/bench_cells/readme-perf-gb10.toml`. **Artifacts**: `/tmp/bench-readme-fix/`.
> **Issue**: [#1099](https://github.com/yusiwen/minfer/issues/1099).

## 1. Protocol and fixture

`scripts/bench_cells/readme-perf-gb10.toml` pins six models (multi-part hashes included),
12 cells, and the protocol:

- one minfer binary for every row: the fix branch on `e004e97` (`aaff5d26…`, Rust 1.97.1,
  CUDA 13.0, `cargo build --release --features cuda`); the pre-fix tree is `3c8e0066…`.
  The merged-tree rebuild (`3e89b3a`, binary `639cb0a0…`, built in the README worktree) was
  spot-checked at 0.5B `tg128` 341.9, 7B Q4_K_M `tg128` 53.6 and 7B `pp2048` 4,168 tok/s
  (1 rep), matching the recorded medians. The binary hash differs from the fix-worktree
  build because the build path differs.
- one llama.cpp reference: `llama-bench` at **`ca3d5a3e1`** (same build for all rows);
- prefill = `pp2048` (minfer `-p 2048 -n 0`, llama-bench `-p 2048 -n 0`);
- decode = `tg128` (minfer `-p 0 -n 128`, llama-bench `-p 0 -n 128`);
- **f16 key-value (KV)** (`MINFER_CACHE_TYPE=f16` on every minfer arm; llama-bench's f16
  default is recorded per log), `n_ctx=4096`, default env, 3 reps, 5 strict alternating
  rounds, median;
- no pass/fail bars: these cells are reported, not gated.

Run from the repository root:

```bash
python3 scripts/bench_matrix.py preflight \
  --config scripts/bench_cells/readme-perf-gb10.toml --out /tmp/bench-readme-fix \
  --gpu GPU-2645914f-0407-40bb-f9ad-589aa581df2c \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary llama=/tmp/llama-ca3d5a3e1/build/bin/llama-bench \
  --cuda-home /usr/local/cuda-13.0
python3 scripts/bench_matrix.py run \
  --config scripts/bench_cells/readme-perf-gb10.toml --out /tmp/bench-readme-fix \
  --gpu GPU-2645914f-0407-40bb-f9ad-589aa581df2c \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary llama=/tmp/llama-ca3d5a3e1/build/bin/llama-bench \
  --binary minfer_current=./target/release/minfer \
  --cuda-home /usr/local/cuda-13.0
```

## 2. Measured table (post-fix)

GB10, default env, f16 KV, `n_ctx=4096`; medians and per-round ranges; llama.cpp
`ca3d5a3e1` same window. `Weights+planes` is the resident weight memory defined in §3.

| cell | minfer pp2048 | range | llama pp2048 | range | ratio | weights+planes |
|---|---:|---|---:|---|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 31,284.1 | 31,256.4–31,315.8 | 28,053.6 | 27,889.9–28,108.0 | 1.115× | 0.90 GiB |
| Qwen2.5-7B Q4_K_M | 4,128.0 | 4,122.9–4,137.3 | 3,455.3 | 3,429.8–3,458.2 | 1.195× | 8.91 GiB |
| Qwen2.5-7B Q5_K_M | 3,722.4 | 3,714.9–3,733.1 | 3,371.1 | 3,362.4–3,376.3 | 1.104× | 8.23 GiB |
| Qwen2.5-7B Q4_0 | 4,013.6 | 4,011.1–4,038.4 | 3,802.1 | 3,800.4–3,817.5 | 1.056× | 5.44 GiB |
| Qwen2.5-7B Q8_0 | 4,118.3 | 4,101.7–4,125.3 | 3,740.4 | 3,732.0–3,748.4 | 1.101× | 26.17 GiB |
| Qwen2.5-14B Q4_K_M | 2,059.0 | 2,055.9–2,061.2 | 1,706.5 | 1,698.9–1,707.5 | 1.207× | 20.37 GiB |

| cell | minfer tg128 | range | llama tg128 | range | ratio | weights+planes |
|---|---:|---|---:|---|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 339.6 | 339.3–340.8 | 384.4 | 383.8–385.4 | 0.883× | 0.90 GiB |
| Qwen2.5-7B Q4_K_M | 53.24 | 53.15–53.28 | 46.76 | 46.64–46.91 | **1.139×** | 8.91 GiB |
| Qwen2.5-7B Q5_K_M | 35.39 | 35.32–35.44 | 40.82 | 40.80–40.85 | 0.867× | 8.23 GiB |
| Qwen2.5-7B Q4_0 | 56.99 | 56.96–57.06 | 54.39 | 54.31–54.40 | 1.048× | 5.44 GiB |
| Qwen2.5-7B Q8_0 | 30.08 | 29.93–30.12 | 30.64 | 30.62–30.70 | 0.982× | 26.17 GiB |
| Qwen2.5-14B Q4_K_M | 25.48 | 25.38–25.62 | 23.92 | 23.83–23.94 | 1.065× | 20.37 GiB |

`summary.json` checks: `command_failures=0`, `provenance_failures=0`,
`llama_build_commits_seen=[ca3d5a3e1]`, `llama_build_commit_expected=ca3d5a3e1`,
`bar_misses=0`, `errors=[]`, 120 round records.

Prefill rose 0.3–3.0 % over the pre-fix run (e.g. 0.5B 30,364→31,284; 7B Q4_K_M
4,101→4,128) because `minfer bench` reuses one graph across its reps and the #1100 fix
stopped the per-rep re-map. Decode recovered as recorded in record 202.

## 3. Memory accounting

GB10 does not expose per-process VRAM through `nvidia-smi` (N/A), so the README column is
**resident weights + optional planes**, read from the server's accounting surface after
one tiny request (`minfer_memory_weights_bytes` = `memory_report.weights_bytes`; the
optional-plane classes and their sizes are in `MEMORY-POLICY-DESIGN.md` §1.1). It excludes
KV, the activation pool, scratch and runtime overhead; it is not a peak-VRAM measurement.
Measured with the fixed binary (`MINFER_CACHE_TYPE=f16`, `--n-ctx 4096`):

| model | offload raw (MiB) | weights+planes (MiB) | weights+planes (GiB) | planes (MiB) |
|---|---:|---:|---:|---:|
| 0.5B Q4_K_M | 463.0 | 923.6 | 0.90 | 460.6 |
| 7B Q4_K_M | 4,460.4 | 9,121.9 | 8.91 | 4,661.5 |
| 7B Q5_K_M | 5,186.9 | 8,423.0 | 8.23 | 3,236.1 |
| 7B Q4_0 | 4,220.4 | 5,574.0 | 5.44 | 1,353.6 |
| 7B Q8_0 | 7,717.7 | 26,796.9 | 26.17 | 19,079.2 |
| 14B Q4_K_M | 8,566.0 | 20,862.5 | 20.37 | 12,296.5 |

The 7B Q8_0 total is dominated by its p32 + pad48 planes; GB10's 124 GiB admits every
plane class (no skip was logged for any row). The README explains that the optional
planes are performance copies with a raw fallback and links §1.1 for the opt-outs.

## 4. SVG figure

`docs/assets/readme-performance.svg` is generated from `summary.json` + the memory table
above and is self-contained (literal colours behind `prefers-color-scheme`, like
`docs/assets/architecture.svg`, because GitHub strips inline SVG and CSS variables do not
cross an `<img>` boundary). Two panels share the six rows:

- **Prefill pp2048** and **Decode tg128**, each plotting `minfer ÷ llama.cpp` around the
  `1.00×` parity line (prefill axis 0.95–1.25; decode 0.80–1.15); green = ahead, red =
  behind, with the three-decimal ratio printed on each lollipop and the full ratio echoed
  in the `aria-label`;
- the footer names record 203, the protocol and the absolute-values-in-table rule.

Visual checks: rendered in headless Chromium at 900×520 (2× DPR) in light and dark modes
(`/tmp/readme-perf-light.png`, `/tmp/readme-perf-dark.png`). All six rows, labels, parity
line and footers fit, and no text crosses the card. The README's alt text carries the same
ratio range (prefill 1.06–1.21×, decode 0.87–1.14×).

## 5. README and live-doc changes

- `README.md`: top CUDA feature bullet, Performance protocol, the six-row table, SVG +
  caption, memory/decode notes. Old pp3314/long-KV/speculative claims are demoted to
  dated campaign references (record 76; records 94/101/104) instead of current numbers.
  Metal and CPU sections are unchanged (out of scope).
- `docs/FEATURES.md`, `docs/CUDA-BACKEND-DESIGN.md` (performance row + §4.7 memory prose),
  `docs/ARCHITECTURE-ROADMAP.md` (opening summary) and
  `docs/inference_e2e_walkthrough/15-cuda-backend.md` (the 7B decode/bandwidth/14B
  memory illustrations) now quote the current numbers or point at record 203.
- `docs/CUDA_OPTIMIZATION.md` §1.1 gets a "current defaults" pointer. Its table stays the
  2026-09 campaign snapshot.
- `scripts/bench_cells/readme-perf-gb10.toml` is the durable fixture; record 203 is
  indexed in `cuda_optimization_steps/index.md` and `docs/SUMMARY.md`.

## 6. Verification and scope

- Preflight validated every model hash. The run reported 0 command/provenance failures
  and the expected llama commit. No `--strict-bars` (report-only).
- `python3 scripts/bench_matrix.py --selftest` green; doc gates (`check_docs_links`,
  `check_doc_line_anchors`, `check_doc_counts`, `check_doc_hashes`,
  `check_doc_code_copies`, `check_doc_includes`, `check_doc_citations`,
  `check_book_coverage`, `check_baselines --check`, `check_status --check`,
  `check_adr`, `check_agents_size`, `check_figures --strict`) and `git diff --check`.
- No engine code changes in this PR: the fix is record 202 (#1100). No A2000 table, no
  Metal/CPU refresh, no long-context or speculative re-measurement. Those remain
  explicit historical links. The memory column is weights+planes, not peak VRAM.
- 7B Q5_K_M decode (0.867×), 0.5B Q4_K_M decode (0.883×) and 7B Q8_0 decode (0.982×)
  are below/at parity in this window and are shown as measured. They are not hidden or
  averaged away.

[Index](./index.md) · [#1099](https://github.com/yusiwen/minfer/issues/1099) ·
[#1100](https://github.com/yusiwen/minfer/issues/1100) · [record 202](./202-decode-remap-memgetinfo.md)
