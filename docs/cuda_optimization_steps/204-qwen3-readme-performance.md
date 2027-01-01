# 204 · #1103 — Qwen3-0.6B rows in README Performance: full 8-row table and SVG (GB10, pp2048/tg128, llama.cpp `ca3d5a3e1`)

> **Extended:** the same 8-model / 16-cell table was re-measured in the #1107 refresh window
> ([record 209](./209-decode-mmvq-shape-gates.md), 2026-12-24) after the decode shape gates landed;
> the numbers below remain this record's window and the historical reference for the
> record-204-implied ratios cited in record 209.

> **Result**: README Performance gains two **Qwen3-0.6B** rows and is re-measured as one
> 8-model / 16-cell window on 2026-12-22 (GB10, `pp2048` + `tg128`, f16 KV, `n_ctx=4096`,
> default env, 3 reps × 5 alternating rounds, llama.cpp `ca3d5a3e1`). Qwen3-0.6B prefill is
> ahead of llama.cpp on both rows (**1.224×** Q8_0, **1.312×** Q4_K_M); decode is behind
> (**0.891×** Q8_0, **0.764×** Q4_K_M). The Qwen2.5 rows are refreshed from the same window
> (they differ from the six-row window of record 203 only by window drift). The SVG now has
> eight rows, and the memory column covers all eight models (weights + optional planes).
> **Date**: 2026-12-22. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver
> 580.196.07). **Base**: `d67c2bc` (includes #1100). **Fixture**:
> `scripts/bench_cells/readme-perf-gb10.toml`. **Artifacts**: `/tmp/bench-readme-qwen3/`.
> **Issue**: [#1103](https://github.com/yusiwen/minfer/issues/1103).

## 1. Protocol and fixture

The durable fixture now pins **8 models** and **16 cells** (Qwen2.5 six rows + Qwen3-0.6B
Q8_0 and Q4_K_M). The two Qwen3 files are cached and already pinned in earlier fixtures:

| model alias | file | sha256 |
|---|---|---|
| `qwen3-0.6b-q8_0` | `Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf` | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| `qwen3-0.6b-q4_k_m` | `Qwen3-0.6B-GGUF/qwen3-0.6b-q4_k_m.gguf` | `b172ec24bfbc98eb63b89afc4935071eb46b23a9c83238080f9054beb33cfa0f` |

- one minfer binary for every row: current master `d67c2bc` built in the README worktree
  (`610b0bbc…`, Rust 1.97.1, CUDA 13.0, `cargo build --release --features cuda`); the
  six-row window's binary was `aaff5d26…`/`639cb0a0…` (record 203);
- one llama.cpp reference: `llama-bench` at **`ca3d5a3e1`** (`17a3e3ee…`, same build for all rows);
- prefill = `pp2048` (`minfer -p 2048 -n 0`, llama-bench `-p 2048 -n 0`);
- decode = `tg128` (`minfer -p 0 -n 128`, llama-bench `-p 0 -n 128`);
- **f16 key-value (KV)** (`MINFER_CACHE_TYPE=f16` on every minfer arm; llama-bench f16
  default recorded per log), `n_ctx=4096`, default env, 3 reps, 5 strict alternating rounds,
  median;
- no pass/fail bars: these cells are reported, not gated.

Run from the repository root:

```bash
python3 scripts/bench_matrix.py preflight \
  --config scripts/bench_cells/readme-perf-gb10.toml --out /tmp/bench-readme-qwen3 \
  --gpu GPU-2645914f-0407-40bb-f9ad-589aa581df2c \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary llama=/tmp/llama-ca3d5a3e1/build/bin/llama-bench \
  --cuda-home /usr/local/cuda-13.0
python3 scripts/bench_matrix.py run \
  --config scripts/bench_cells/readme-perf-gb10.toml --out /tmp/bench-readme-qwen3 \
  --gpu GPU-2645914f-0407-40bb-f9ad-589aa581df2c \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary llama=/tmp/llama-ca3d5a3e1/build/bin/llama-bench \
  --binary minfer_current=./target/release/minfer \
  --cuda-home /usr/local/cuda-13.0
```

## 2. Measured tables (one window, post-#1100)

GB10, default env, f16 KV, `n_ctx=4096`; medians and per-round ranges; llama.cpp
`ca3d5a3e1` same window. `Weights+planes` is defined in §4.

**Prefill `pp2048`**

| model | minfer | range | llama | range | ratio | weights+planes |
|---|---:|---|---:|---|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 31,209.6 | 30,905.9–31,290.3 | 28,061.6 | 27,642.3–28,162.3 | 1.112× | 0.90 GiB |
| Qwen3-0.6B Q8_0 | 27,690.1 | 27,589.9–27,861.2 | 22,624.6 | 22,543.7–22,782.4 | **1.224×** | 1.86 GiB |
| Qwen3-0.6B Q4_K_M | 28,843.4 | 28,773.8–29,059.9 | 21,989.8 | 21,830.8–22,186.4 | **1.312×** | 1.00 GiB |
| Qwen2.5-7B Q4_K_M | 4,099.1 | 4,095.4–4,125.3 | 3,432.0 | 3,422.2–3,455.9 | 1.194× | 8.91 GiB |
| Qwen2.5-7B Q5_K_M | 3,707.9 | 3,698.1–3,720.5 | 3,360.0 | 3,347.2–3,375.9 | 1.104× | 8.23 GiB |
| Qwen2.5-7B Q4_0 | 3,996.4 | 3,983.9–4,007.1 | 3,787.9 | 3,783.0–3,796.2 | 1.055× | 5.44 GiB |
| Qwen2.5-7B Q8_0 | 4,100.9 | 4,092.2–4,109.7 | 3,715.6 | 3,701.1–3,727.6 | 1.104× | 26.17 GiB |
| Qwen2.5-14B Q4_K_M | 2,044.3 | 2,019.2–2,052.7 | 1,696.1 | 1,692.7–1,703.6 | 1.205× | 20.37 GiB |

**Decode `tg128`**

| model | minfer | range | llama | range | ratio | weights+planes |
|---|---:|---|---:|---|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 338.92 | 338.51–339.45 | 384.44 | 382.85–385.69 | 0.882× | 0.90 GiB |
| Qwen3-0.6B Q8_0 | 253.67 | 253.57–254.39 | 284.81 | 284.47–285.15 | **0.891×** | 1.86 GiB |
| Qwen3-0.6B Q4_K_M | 273.35 | 272.33–274.13 | 357.81 | 357.28–358.36 | **0.764×** | 1.00 GiB |
| Qwen2.5-7B Q4_K_M | 52.97 | 52.94–53.00 | 46.57 | 46.51–46.61 | 1.137× | 8.91 GiB |
| Qwen2.5-7B Q5_K_M | 35.20 | 35.19–35.21 | 40.58 | 40.54–40.61 | 0.867× | 8.23 GiB |
| Qwen2.5-7B Q4_0 | 56.72 | 56.56–56.78 | 54.17 | 54.15–54.22 | 1.047× | 5.44 GiB |
| Qwen2.5-7B Q8_0 | 30.09 | 29.80–30.59 | 30.50 | 30.26–30.55 | 0.986× | 26.17 GiB |
| Qwen2.5-14B Q4_K_M | 25.32 | 25.18–25.36 | 23.76 | 23.71–23.77 | 1.066× | 20.37 GiB |

`summary.json` checks: `command_failures=0`, `provenance_failures=0`,
`llama_build_commits_seen=[ca3d5a3e1]`, `llama_build_commit_expected=ca3d5a3e1`,
`bar_misses=0`, `errors=[]`, 160 round records; preflight models=8.

## 3. Qwen3-0.6B observations

- **Prefill is strong**: 27,690.1 tok/s (Q8_0, 1.224× llama) and 28,843.4 tok/s (Q4_K_M,
  1.312× llama). Q4_K_M is the highest prefill ratio in the 8-row table.
- **Decode is behind**: 253.67 tok/s (Q8_0, 0.891×) and 273.35 tok/s (Q4_K_M, 0.764×).
  This is a real gap in this window, not hidden or averaged away. It is **not attributed or
  fixed here**: Qwen3's small hidden width and per-head Q/K norm make the 0.6B decode
  shape different from the 7B Qwen2.5 cells. Follow-up:
  [#1105](https://github.com/yusiwen/minfer/issues/1105).
- Qwen3-0.6B Q8_0 keeps the canonical Qwen3 parity model in the table (QK-norm, decoupled
  head dim, tied embeddings), and its 1,903.1 MiB weights+planes is 604.1 MiB raw weights + 1,299.0 MiB
  of planes (p32 + pad48; no skip).
- The Qwen2.5 numbers in §2 are a fresh window, so they differ slightly from record 203
  (e.g. 7B Q4_K_M 4,128.0→4,099.1 prefill, 53.24→52.97 decode). Both windows agree within
  their ranges and the ratio conclusions are unchanged.

## 4. Memory accounting

`Weights+planes` is resident CUDA weight memory from `memory_report.weights_bytes`
(`minfer_memory_weights_bytes` after one tiny request), excluding KV, the activation pool,
scratch and runtime overhead. GB10 does not expose peak VRAM via `nvidia-smi`. Measured
with the same binary (`MINFER_CACHE_TYPE=f16`, `--n-ctx 4096`):

| model | offload raw (MiB) | weights+planes (MiB) | weights+planes (GiB) | planes (MiB) |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B Q4_K_M | 463.0 | 923.6 | 0.90 | 460.6 |
| Qwen3-0.6B Q8_0 | 604.1 | 1,903.1 | 1.86 | 1,299.0 |
| Qwen3-0.6B Q4_K_M | 372.7 | 1,025.4 | 1.00 | 652.7 |
| Qwen2.5-7B Q4_K_M | 4,460.4 | 9,121.9 | 8.91 | 4,661.5 |
| Qwen2.5-7B Q5_K_M | 5,186.9 | 8,423.0 | 8.23 | 3,236.1 |
| Qwen2.5-7B Q4_0 | 4,220.4 | 5,574.0 | 5.44 | 1,353.6 |
| Qwen2.5-7B Q8_0 | 7,717.7 | 26,796.9 | 26.17 | 19,079.2 |
| Qwen2.5-14B Q4_K_M | 8,566.0 | 20,862.5 | 20.37 | 12,296.5 |

No optional-plane skip was logged on any row. Q8_0's totals are dominated by p32 + pad48
planes (7B 26.17 GiB; Qwen3-0.6B 1.86 GiB). Plane classes and opt-outs are in
`MEMORY-POLICY-DESIGN.md` §1.1.

## 5. SVG update (eight rows)

`docs/assets/readme-performance.svg` is regenerated from this `summary.json` + memory table:
eight rows (Qwen2.5-0.5B, Qwen3-0.6B Q8_0, Qwen3-0.6B Q4_K_M, four Qwen2.5-7B rows,
Qwen2.5-14B), viewBox 900×602. Prefill axis 0.95–1.35 (ticks 1.00–1.30, aligned so parity
is labelled); decode axis 0.70–1.15 (ticks 0.70–1.10). Ratio range: prefill 1.055–1.312×,
decode 0.764–1.137×. Rendered in headless Chromium at 900×602 / 2× DPR in light and dark
(`/tmp/readme-perf8-light.png`, `/tmp/readme-perf8-dark.png`). All eight rows, labels,
parity line and footers fit, and the README alt text carries the ratio range. The footer
names record 204; record 203 remains the six-row window.

## 6. README and live-doc changes

- `README.md`: eight-row table, Qwen3 note, updated top feature bullet (4,099 tok/s /
  1.194× prefill, 53.0 tok/s / 1.137× decode), SVG alt text, record 204 link.
- Live CUDA summaries refreshed to the same window: `docs/FEATURES.md`,
  `docs/CUDA-BACKEND-DESIGN.md` (performance row + §4.7), `docs/ARCHITECTURE-ROADMAP.md`,
  `docs/inference_e2e_walkthrough/15-cuda-backend.md`. `docs/CUDA_OPTIMIZATION.md` §1.1
  points at record 204 (six-row window = record 203), and record 203 carries an "Extended"
  note.
- `docs/cuda_optimization_steps/index.md` and `docs/SUMMARY.md` list record 204.

## 7. Verification and scope

- Preflight/run clean: models=8, 160 rounds, 0 command/provenance/identity failures, expected
  llama commit, no bar misses. `bench_matrix.py --selftest` green.
- Doc gates (`check_docs_links`, `check_doc_line_anchors`, `check_anchor_drift origin/master`,
  `check_doc_pins`, `check_doc_counts`, `check_doc_hashes`, `check_doc_code_copies`,
  `check_doc_includes`, `check_doc_citations`, `check_book_coverage`, `check_baselines --check`,
  `check_status --check`, `check_adr`, `check_agents_size`, `check_figures --strict`,
  `git diff --check`) pass. CI reported on PR #1106.
- No engine code changes: this is a measurement/docs/SVG/fixture update. Only Qwen3-0.6B is
  cached on this box; Qwen3-4B/8B are not measured. A2000, Metal, CPU, long-context and
  speculative decode remain out of scope. The Qwen3 decode gap is recorded as follow-up
  [#1105](https://github.com/yusiwen/minfer/issues/1105).

> **Decode analysis:** the decode campaign capstone and the 2026-12-22 shape-gate probe are
> [`CUDA-DECODE-CAMPAIGN.md`](../CUDA-DECODE-CAMPAIGN.md) and [record 205](./205-decode-gate-probe.md).

[Index](./index.md) · [#1103](https://github.com/yusiwen/minfer/issues/1103) ·
[#1105](https://github.com/yusiwen/minfer/issues/1105) ·
[record 203](./203-readme-performance-refresh.md) · [record 202](./202-decode-remap-memgetinfo.md)
