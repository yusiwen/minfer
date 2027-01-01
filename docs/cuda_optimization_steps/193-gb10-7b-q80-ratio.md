# 193 · #1067 GB10 7B Q8_0 vs llama.cpp — same-session pp512 and pp2048

> **Result**: the missing GB10 7B Q8_0 reference row is filled and it is **ahead of llama.cpp**, not
> behind: `pp512` **3,662.9 vs 3,158.3 tok/s = 1.1598×** and `pp2048` **4,184.7 vs 3,749.0 =
> 1.1162×**, 5 strict alternating rounds each, ranges separated, both pre-registered `minfer/llama
> >= 1.00` bars pass (`bar_misses = 0`). This closes the evidence gap behind `#871`'s `1.19×`
> claim (which was 0.6B `pp2048` only) and shows the GB10 Q8_0 advantage carries to 7B. By contrast,
> 7B Q8_0 remains far behind on A2000 (**0.2923×**) and 2080 Ti (**0.1912×**, records 186/187);
> those are separate tickets (#1069/#1070/#1071). **Date**: 2026-12-19. **Box**: `dgxspark`
> (aarch64, GB10 sm_121, CUDA 13.0, driver 580.196.07, idle). **Code**: current master `1e41fba`
> (binary `bd2274b7…`). **Fixture**: `scripts/bench_cells/1067-gb10-7b-q80.toml` on
> `bench_matrix.py`. **Artifacts**: `/tmp/bench-1067/`.

## 1. Context

- `#871`'s campaign ended with Q8_0 prefill at **1.19× faster than llama.cpp** on the 0.6B
  `pp2048` cell (`27,491.5` vs `23,053.3`, records 181/192/campaign §6), and record 177 found
  the panel kernel at instruction parity with no remaining general matrix-multiply (GEMM) lever.
- The GB10 7B Q8_0 cell had only an absolute number: **3,615.99 tok/s** at `pp512` (record 187,
  one round; later 3,657.61), with no same-session llama arm. The cross-GPU matrix had 7B Q8_0
  rows for A2000 (0.2923×) and 2080 Ti (0.1912×), so the reference row was missing and `#871` was
  left open for the owner's closure decision.
- A 2026-12-19 review split the remaining work into this measurement (#1067) plus follow-up
  tickets #1068 (0.5B non-256 tail), #1069/#1070 (A2000), #1071 (Turing decision) and #1072
  (A2000 0.6B low-priority residual).

## 2. Protocol

- Fixture `scripts/bench_cells/1067-gb10-7b-q80.toml`; arms `llama` / `minfer`; cells
  `gb10-7b-q8_0-pp512` and `gb10-7b-q8_0-pp2048`; **5 strict alternating rounds**; `reps = 3`.
- `minfer bench -p N -n 8 -r 3 --n-ctx 4096`; `llama-bench -p N -n 0 -r 3 -ngl 99 -t 20 -ub 2048
  -fa on`.
- Model: cached 3-part `qwen2.5-7b-instruct-q8_0` (`26e30cb4…`, `e93856ce…`, `8f29c0e4…`); all
  fixture hashes matched in `env.json`. llama.cpp build `ca3d5a3e1` (`ba18aeb9…`), expected and
  seen in run JSON; minfer binary `bd2274b7…` built from `1e41fba`. Model load: all 28 blocks
  plus embed/output on CUDA, 7,717.7 MiB offload line; no optional-plane skip logged.
- Pre-registered evidence bar: `minfer/llama >= 1.00` per cell (run without `--strict-bars`, so
  a miss would be recorded rather than aborting the run). The bar-miss path was mutation-checked
  separately (§4).

## 3. Results

| cell | arm | rounds (tok/s) | median | range | ratio |
|---|---|---:|---:|---:|---:|
| 7B Q8_0 pp512 | llama | 3,194.8, 3,139.8, 3,158.3, 3,166.9, 3,149.4 | 3,158.3 | 3,139.8–3,194.8 | 1.0000× |
| | **minfer** | 3,716.7, 3,717.1, 3,656.2, 3,647.8, 3,662.9 | **3,662.9** | 3,647.8–3,717.1 | **1.1598×** (+15.98 %) |
| 7B Q8_0 pp2048 | llama | 3,770.5, 3,744.8, 3,760.3, 3,749.0, 3,746.1 | 3,749.0 | 3,744.8–3,770.5 | 1.0000× |
| | **minfer** | 4,184.7, 4,200.4, 4,184.3, 4,207.4, 4,184.6 | **4,184.7** | 4,184.3–4,207.4 | **1.1162×** (+11.62 %) |

- Both bars pass; ranges are separated in both cells; `summary.json` reports
  `command_failures=0`, `provenance_failures=0`, `bar_misses=0`, 20 round records.
- `pp512` minfer 3,662.9 is **+1.3 %** above record 187's 3,615.99 (which was a one-round cell on
  the pre-#1031/#1034/#1039 tree), so the absolute number reproduces and is slightly higher in
  this session. The ratio is the new information: GB10 7B Q8_0 leads by **16.0 % at pp512** and
  **11.6 % at pp2048**, narrowing with prompt length but staying above 1.0.
- This matches the 0.6B `pp2048` lead (1.193×) and confirms that the GB10 Q8_0 result is not
  specific to the 0.6B model or to `pp2048`. It does **not** generalize to A2000 (`0.2923×`) or
  2080 Ti (`0.1912×`), whose different mechanisms are in records 186/187.

## 4. Verification, artifacts and scope

- **Bar mutation**: a one-cell copy with `min_ratio = 1.5`, `rounds = 1`, `reps = 1` and
  `--strict-bars` exited 1 with `bar_misses = 1` (`ratio = 1.191` vs `ratio >= 1.5`). The real
  fixture reports 0 misses. `bench_matrix.py --selftest` parses the new config and reports 0
  failures.
- **No code, default, gate, kernel, layout or format changed** (only the fixture and the
  selftest; no cargo test count moved). Both cells use the default configuration (no
  `MINFER_*` overrides).
- **Scope**: GB10 only; 7B Q8_0 only; `pp512`/`pp2048`; llama.cpp build `ca3d5a3e1`; A2000,
  2080 Ti and other formats were not re-run here. The result closes the missing GB10 7B Q8_0
  row; it does not alter #1031, the Q8_0 default or any gate.
- **Artifacts**: `/tmp/bench-1067/` (`summary.md`, `summary.json`, `rounds.jsonl`, logs,
  binaries), `/tmp/bench-1067-mut/` (bar mutation), `/tmp/a845/1067-*.log`.
- **Follow-ups**: #1067 closes; `#871` can close citing record 193 plus the handoff tickets:
  #1068 (0.5B non-256 tail), #1069 (A2000 7B default), #1070 (A2000 12 GB 7B Q8_0),
  #1071 (Turing path decision), #1072 (A2000 0.6B residual, low priority).

<- [192 · #1064 post-#1022 GEMM regression](./192-post-1022-gemm-regression.md) ·
[Index](./index.md) · [#871](https://github.com/yusiwen/minfer/issues/871) ·
[#1067](https://github.com/yusiwen/minfer/issues/1067)
