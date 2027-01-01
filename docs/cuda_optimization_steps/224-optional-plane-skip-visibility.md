# 224 · #1133 — optional-plane skips become structured bench output, and the README window requires zero

> **Result**: a low-memory load is now distinguishable from a clean one without reading per-load
> logs. `minfer bench -o json` carries the load's optional-plane plan and admission tally on every
> row as `optional_planes` (admitted/skipped counts, per-family counts, the first skipped tensor /
> need / reason, and the load-start free/total/raw/reserve/cap/used bytes);
> `scripts/bench_matrix.py` copies it into `rounds.jsonl`, summarises it per arm, lists every
> skipped cell round under `plane_skips` in `summary.json` / `summary.md`, and fails under
> `[run].require_zero_plane_skips` or `--strict-planes`, with `--allow-plane-skips` as the explicit
> override. The README fixture `scripts/bench_cells/readme-perf-gb10.toml` sets the requirement and
> `docs/BENCHMARK-HARNESS.md` names the page-cache precondition and the eviction recipe. The #1133
> incident (records [214](./214-q5-0-decode-mmvq.md) §5, [216](./216-qwen3-mixed-qkv-epilogue.md) §5):
> 14B prefill **2,034 → 1,622 tok/s** and 7B Q8_0 **4,077 → 3,973 tok/s** when 14–19 GiB free skipped
> 2–4 optional planes.
> **Commit**: code `dd3e0c3`; harness + fixture `67a2a20`. **Date**: 2026-12-28. **Box**:
> `dgxspark` (aarch64, GB10 sm_121, 48 SMs, CUDA 13.0, Rust 1.100.1).

## 1. Background — why a visible skip was missing

The eight optional weight planes (q6_K `dpl`/`exp`/`dsc`, q4_K/q5_K `dsc`, q8_0
`p32`/`kmajor`/`pad48`) are admitted at load against the #1038 per-load budget, sized from the free
device memory at load start (`docs/MEMORY-POLICY-DESIGN.md` §1.1). Every consumer has a raw
fallback, so a skip is silent in the numbers: the run simply measures a slower raw path. The only
record of a skip was a `CUDA: optional weight plane '…' skipped` line on stderr, printed once per
family per process. **Nothing in `minfer bench -o json` or the bench-matrix summary said it
happened.** During the #1111 README refresh, the first pass ran the 14B Q4_K_M and 7B Q8_0 cells at
~14–19 GiB free of 124 GiB. It skipped four and two planes and read 14B prefill 1,622 tok/s
(0.955× llama) and 7B Q8_0 3,973 tok/s. After evicting the model files from page cache
(`POSIX_FADV_DONTNEED`, free 52 GiB), the same binaries read 2,034 tok/s and 4,077 tok/s with zero
skips (record 214 §5; record 216 §5 reproduced it on a second window at 51 GiB free). That turned
#1133 into three work items: structured fields, a fixture-level check, and the page-cache
precondition in the protocol.

## 2. What changed

### 2.1 Engine — a per-load optional-plane tally

- `src/cuda.rs`: `OptionalPlaneTally` (admitted/skipped totals, per-family admitted counts, a
  first-skip record per family), and the public snapshot types `OptionalPlaneReport` /
  `OptionalPlaneLoad` / `OptionalPlaneSkip` with `CudaState::optional_plane_report()` and the
  process-wide `optional_plane_report()` (which returns `None` when there is no CUDA state or the
  load never reached the optional-plane path, so a CPU/Metal run reports nothing).
- `src/cuda/methods/weights.rs`: `plane_budget_ok` records every request. It admits on the plan and
  fallback branches and skips on the budget/query-failure branches. The once-per-family skip line is
  now derived from the load's tally instead of a process-static set, so a reload under memory
  pressure prints again. `begin_model` / `begin_optional_plane_plan` reset the tally with the plan.
- No admission rule, size, default, env var or kernel changes. The same planes are admitted and
  skipped exactly as before; only their visibility is new.

### 2.2 CLI — `minfer bench -o json` carries `optional_planes`

Every `-o json` row gains an `optional_planes` object (`null` for a non-CUDA run):

```json
"optional_planes": {
  "admitted": 61,
  "skipped": 0,
  "admitted_families": {"q4k_dsc": 12, "q6k_dpl": 12, "q6k_dsc": 12, "q6k_exp": 12, "q80_pad48": 13},
  "skipped_families": [],
  "load": {"free_start_bytes": 104851095552, "total_bytes": 130593996800,
           "raw_bytes": 640646656, "reserve_bytes": 26212773888,
           "cap_bytes": 77997675008, "used_bytes": 327720960}
}
```

(That is the real 0.5B Q4_K_M row below.) The load's summary is also printed once on stderr
(`optional planes: admitted N, skipped M; load started with … MiB free of …`), so `-o md`/`-o csv`
users see it in the log next to the skip lines, while JSON consumers get the fields.
`skipped_families` carries `family`, `count`, and the first skip's `tensor` / `need_bytes` /
`reason`; `load` is `null` when no plan was set.

### 2.3 Harness — record, summarise, and fail

- `scripts/bench_matrix.py`:
  - `parse_minfer_output` keeps the report; `rounds.jsonl` records it as `optional_planes` (absent
    on older binaries / non-CUDA arms);
  - `summarize_cell` reports per arm `optional_plane_skips` (max over rounds),
    `optional_plane_admitted`, `optional_plane_skipped_families` and the first round's report;
  - `build_summary` lists every skipped cell round under `plane_skips` (with `admitted`,
    `families`), counts `checks.plane_skip_rounds`, and — when strict — puts one message per
    round in `plane_skip_failures` (`checks.plane_skip_failures`, exit 1);
  - `[run].require_zero_plane_skips = true` or `--strict-planes` asks for zero skips;
    `--allow-plane-skips` is the explicit override and wins over both; `report --strict-planes`
    re-evaluates the recorded cells;
  - `summary.md` gains an `optional planes` column on the arm table and an `Optional-plane skips` /
    `Plane-skip failures (strict)` section; the Environment block records the strict/allowed flags;
  - selftests grow from 71 to 92 checks: the report parser, `_plane_totals`, the config-bool
    validation, the strict/allow policy, a clean no-skip run, a skipped run recorded in
    `summary.json`/`summary.md`, strict failure, `--allow-plane-skips` override, the config-level
    `require_zero_plane_skips`, `report --strict-planes`, and both fixtures' requirements.
- `scripts/bench_cells/readme-perf-gb10.toml`: `require_zero_plane_skips = true`, with the protocol
  note (evict the model files; the clean windows held ≥ 50 GiB free; the low-memory pass at
  14–19 GiB free skipped planes).
- New `scripts/bench_cells/1133-plane-report.toml`: the small, fast reproduction (0.5B and 7B
  Q4_K_M prefill cells) under the same zero-skip requirement.
- `docs/BENCHMARK-HARNESS.md`: new "Optional planes and the page-cache precondition (README
  window)" section covering the incident and its measured impact, the JSON shape, the summary
  fields, the strict/allow switches, and the eviction recipe; config/output/exit-status/selftest
  notes updated.
- `docs/MEMORY-POLICY-DESIGN.md` §1.1: the skip-visibility paragraph with the measured impact.
- `docs/CUDA-DECODE-CAMPAIGN.md`: the two page-cache witnesses point at this record.

## 3. Verification

- **New tests (CUDA-gated, `src/cuda/plane_report_tests.rs`)**:
  - `the_optional_plane_tally_aggregates_families_and_keeps_the_first_skip` — pure: family
    aggregation, first-skip metadata, admitted counts, plan mapping;
  - `the_optional_plane_report_tracks_admissions_and_skips` — drives the real `plane_budget_ok`
    through a zero cap (three skips over two families, then a fresh load that admits one), and
    checks `optional_plane_report()` returns `None` before any optional request. Device-gated:
    skips without a device.
  `cargo test --release --features cuda --lib plane_report -- --test-threads=1`: **2 passed /
  0 failed** (747 filtered out) on GB10.
- **Real `minfer bench -o json`** (new GB10 binary, `-p 8 -n 8 -r 1 --n-ctx 256`):
  - Qwen2.5-0.5B Q4_K_M: `admitted 61, skipped 0` (`q4k_dsc` 12, `q6k_dpl` 12, `q6k_dsc` 12,
    `q6k_exp` 12, `q80_pad48` 13); load: 99,993 MiB free of 124,544, raw 610 MiB, reserve 24,998
    MiB, cap 74,384 MiB, used 312 MiB — the JSON row is quoted in §2.2.
  - Qwen2.5-14B Q4_K_M clean against a **92 GiB co-tenant** that holds free memory down:
    - clean: `admitted 436, skipped 0` (q4k_dsc 289, q6k_dpl/dsc/exp 49 each), load 103,221 MiB
      free, raw 12,819 MiB, reserve 25,805 MiB, cap 64,597 MiB, used 8,041 MiB; pp8 112.92 tok/s;
    - low-memory: `admitted 0, skipped 436`, load 12,207 MiB free, raw 12,819 MiB, reserve 3,051
      MiB, **cap 0 MiB**, used 0; the four `skipped_families` carry the first tensor (`token_embd`
      for `q4k_dsc`, `output` for the q6_K planes), need and reason; pp8 110.57 tok/s.
    This reproduces the #1133 incident shape (low free → cap 0 → planes skipped) and makes it
    visible in one JSON row. pp8 is not the README pp2048 cell, so the impact numbers stay those of
    records 214/216.
- **Real `bench_matrix.py` run** (`1133-plane-report.toml`, GB10, `--only cells`):
  - clean: **exit 0**, `strict_planes: true`, `plane_skip_rounds: 0`, `plane_skip_failures: 0`;
    0.5B pp8 842.17 tok/s (admits 61), 7B pp8 206.92 tok/s (admits 256); `summary.md` shows
    `0 skipped / 61 admitted` and `0 skipped / 256 admitted`;
  - low-memory (92 GiB co-tenant, `--allow-busy`, recorded `gpu_idle: false`): 7B cell reported
    `skipped: 256, admitted: 0` (families `q4k_dsc, q6k_dpl, q6k_dsc, q6k_exp`); **exit 1**,
    `plane_skip_failures: 1`, `summary.md` carries the "Optional-plane skips" table and the
    strict failure line;
  - the same low-memory cell with `--allow-plane-skips`: **exit 0**, `strict_planes: false`,
    `plane_skips_allowed: true`, `plane_skip_rounds: 1`, skips still recorded (237 skipped / 19
    admitted); 198.98 / 203.63 tok/s in the two co-tenanted attempts.
- **`bench_matrix.py --selftest`**: **92 PASS / 0 FAIL** (was 71/0; 21 new checks above).
- **CUDA suite** (GB10, `scripts/cuda_test.sh --no-fail-fast`): **940 / 0 / 64** (lib **726 / 0 / 23**).
  The A2000 row is derived +2 from the measured row, because the new module is device-gated and
  skips without a device; see `docs/TEST-BASELINES.md` and `scripts/test-baselines.toml`.
- **Doc gates** on the final tree: links 2588 in 405 files, line anchors, pins 16/16, anchor drift 0 stale, hashes 1347 tokens / 1125 resolve / 0 unexcused, includes, counts 81, code copies, citations, baselines, support matrix, env vars 107, build_book, book links/coverage 384 chapters / 15 ledgered, figures 52 / 0 warnings, doc_impact, `git diff --check`.
- `git diff --check` clean; `rustfmt --check` (1.97.1) on the edited Rust files.

## 4. Honest scope

- **No new measurement of the README impact.** The 14B/7B impact numbers come from records 214/216;
  this record is about visibility and the assertion. The GB10 runs above confirm the structured
  report and the strict check end to end (clean against a low-memory co-tenant on pp8 cells), not a
  new benchmark.
- **A skip is data, not always a failure.** Non-strict runs succeed and record `plane_skips`;
  strict runs fail unless overridden. Non-CUDA arms and pre-#1133 binaries report nothing and are
  never flagged.
- **The per-family log line is now per load** (it was process-static): a long-lived server that
  reloads a model under pressure prints the skip again, and the bench report matches the log.
- **The guard is the README window (and this fixture), not every fixture**: existing fixtures that
  intentionally run on constrained cards keep their behaviour unless they opt into
  `require_zero_plane_skips` or `--strict-planes`.
- **The low-memory window is a simulated one**: a co-tenant process holds 92 GiB of device memory;
  the harness records it (`gpu_idle: false`, the holder in `env.json`) and the run needs
  `--allow-busy`. The clean window is undisturbed.
- **No admission change**: sizes, gates, defaults, env vars and kernel paths are untouched.

## 5. Lessons

1. **A silent fallback is a measurement bug.** The raw path was correct; not knowing which path ran
   made two windows incomparable. Record the admission decision in the structured output, not only
   in a log line.
2. **State the precondition next to the assertion.** The protocol names ≥ 50 GiB free (after
   evicting the model files) and the fixture fails on skips; a reader does not need the incident
   history to run a comparable window.
3. **Derive the log from the structured state.** The tally is the single source for the log line
   and the JSON field, so they cannot disagree.

← [223 · #849: q8_0 KV stays opt-in](./223-q8-0-kv-stays-opt-in.md) · [Index](./index.md)
