# 241 · #1179 — the MacBook-gate trigger narrows to the documented `src/models/*/graph.rs` list (model-graph test files are not triggers)

> **Result**: `scripts/classify_changes.py`'s `METAL_MODEL_GRAPH` matched
> `src/models/*/graph.rs` **or** anything under `src/models/*/graph/`, so a change to a
> model-graph **test** file (`src/models/qwen2/graph/tests/cuda_kv.rs`,
> `src/models/qwen3/graph/tests.rs`, …) classified `metal=true` and
> `scripts/check_pr_body.py --metal true` demanded a MacBook record — while #678 and
> `docs/GATE-CONTRACT.md` name `src/models/*/graph.rs` only, because that is where the fused
> nodes and their Metal execution arms are decided. Decision (#1179 option 1): **narrow the
> trigger to the documented list** —
> `METAL_MODEL_GRAPH = re.compile(r"\Asrc/models/[^/]+/graph\.rs\Z")` — and document/test the
> boundary explicitly: model-graph test files are **not** triggers; `build-macos`
> compile-checks them, and a test-only edit that changes a Metal expectation (e.g.
> `qwen3/graph/tests.rs`'s `graph_metal_matches_llama_reference` /
> `metal_prefill_determinism`) is the author's/reviewer's call to run `scripts/mac_gate.sh`.
> Measured effect: `classify_changes.py --base origin/master --head
> origin/fix/1157-c4-pre-divergence` now reports **`metal=false`** (was `true`), unblocking the
> #1157 PR (a CUDA-only test change); `scripts/classify_changes.py --selftest` **54/54** and
> `scripts/check_pr_body.py --selftest` **31/31** pass, with the `graph/tests*` negatives and
> both `graph.rs` positives pinned. No engine, kernel, workflow, gate shape or baseline
> change (`metal=false` for this PR itself); docs now name exactly the paths the classifier
> matches. **Commit**: PR [#1212](https://github.com/yusiwen/minfer/pull/1212) merged as `1a2fcfb2` (rebase): code + tests `88506760`, docs `1a2fcfb2`. **ADR**: none — a CI
> classifier trigger list brought into line with its documented contract (#678 /
> `docs/GATE-CONTRACT.md`); no format, op, default, gate rule or engine change. **Date**:
> 2026-12-30. **Issues**: [#1179](https://github.com/yusiwen/minfer/issues/1179),
> [#1157](https://github.com/yusiwen/minfer/issues/1157),
> [#678](https://github.com/yusiwen/minfer/issues/678),
> [#674](https://github.com/yusiwen/minfer/issues/674); filed from record
> [230](230-fixture-comment-hash-gate.md).

## 1. Background

#678 made a MacBook run mandatory for a Metal-path PR. Its trigger list, and the contract
paragraph in `docs/GATE-CONTRACT.md` §"Mac verification", name exactly:

- `src/metal/**`
- `src/graph/metal_backend.rs`, `src/graph/metal_backend/**`
- `build.rs`
- `src/models/*/graph.rs` — "because that is where the fused nodes and their Metal execution
  arms are decided".

The classifier's regex was `\Asrc/models/[^/]+/graph(?:\.rs|/)`; the `|/` branch also matched
everything under the test-only directories beside the builder. #1179 recorded the discrepancy
and two options: (1) narrow the trigger to the documented list, or (2) keep the broad trigger
and change #678/GATE-CONTRACT to `src/models/*/graph/**`, accepting that any model-graph test
change needs a MacBook run. The discrepancy blocked #1157 — a fix to the comparison window of
`a_packed_kv_cache_answers_like_the_f32_one` in `src/models/qwen2/graph/tests/cuda_kv.rs` (a
CUDA-only test module; no engine, kernel, Metal or macOS-only code) — whose 7-path range
classified `metal=true` only because of that one path, so `check_pr_body` demanded a MacBook
record while the MacBook is unreachable (#678 was reopened for that reason; #1179 was filed
from #1155 / record 230).

## 2. Decision and change

**Option 1 — narrow the trigger to the documented list.** The gate's rationale is that a
mistake in a path only a Metal device can validate is invisible to every job CI runs. Model-
graph **test** files do not decide the Metal path; they are compiled by `build-macos` (the
test target since #303), and a test-only edit that changes a Metal expectation is a review
call, not a silent gap in the production path. Keeping the broad trigger (option 2) would
keep the gate wider than its contract and leave #1157 parked indefinitely.

- **`scripts/classify_changes.py`** — `METAL_MODEL_GRAPH` becomes
  `re.compile(r"\Asrc/models/[^/]+/graph\.rs\Z")` (only the builder file, exactly as the
  contract names). The comment above it states the #1179 boundary, and the `--selftest`
  `metal trigger` cases now pin:
  - **True**: `src/models/qwen2/graph.rs`, `src/models/qwen3/graph.rs` (new), plus the
    existing `src/metal/**`, `src/graph/metal_backend*`, `build.rs` positives;
  - **False** (new): `src/models/qwen2/graph/tests/cuda_kv.rs`,
    `src/models/qwen2/graph/tests.rs`, `src/models/qwen2/graph/tail_tests.rs`,
    `src/models/qwen3/graph/tests.rs`, `src/models/qwen3/graph/tests/cuda_fused.rs`;
    the existing `src/graph/alloc.rs`, `src/models/qwen2/loader.rs`, `docs/USAGE.md`
    negatives stay.
- **`docs/GATE-CONTRACT.md`** — the trigger paragraph keeps the documented list and now says
  explicitly that model-graph **test** files (`src/models/*/graph/tests*/**`, e.g.
  `src/models/qwen2/graph/tests/cuda_kv.rs`) are **not** triggers: `build-macos` compile-checks
  them, and a test-only edit that changes a Metal expectation (e.g.
  `src/models/qwen3/graph/tests.rs`'s `metal_prefill_determinism`) is the
  author's/reviewer's call to run `scripts/mac_gate.sh` ([#1179]).
- **`.github/PULL_REQUEST_TEMPLATE.md`** — the `Mac verification` comment names the same
  boundary (test files are not triggers; a Metal-expectation test edit is the author's call).
- **`docs/COMPUTE-GRAPH-DESIGN.md`** — the note that a rule in `graph/add_rms.rs` keeps a
  CUDA-only change out of the `src/models/*/graph.rs` trigger list gains "(model-graph test
  files are not triggers since #1179)".
- **No change** to `scripts/check_pr_body.py` (the `--metal true` shape enforcement is
  unchanged), to any workflow, gate, engine source, test count or baseline row.

## 3. Verification

- **`scripts/classify_changes.py --selftest`**: 54/54 cases pass (the `metal trigger` group
  now carries the `graph/tests*` negatives and both `graph.rs` positives).
- **`scripts/check_pr_body.py --selftest`**: 31/31 cases pass (the `--metal true` shape
  enforcement is untouched).
- **Measured on the blocked range**: on the #1157 branch (7 changed paths: docs=5,
  baselines=1, rust=1 — `src/models/qwen2/graph/tests/cuda_kv.rs` is the only source path),
  `classify_changes.py --base origin/master --head origin/fix/1157-c4-pre-divergence`
  reports `rust=true baselines=true decision_surface=false doc_cited=false metal=false`
  (before the change the same range reported `metal=true`). Direct calls:
  `touches_metal(["src/models/qwen2/graph.rs"])` True;
  `touches_metal(["src/models/qwen2/graph/tests/cuda_kv.rs"])` False;
  `touches_metal(["src/models/qwen3/graph/tests.rs"])` False;
  `touches_metal(["src/models/qwen2/graph/tail_tests.rs"])` False.
- **Doc gates**: all 54 pass on the branch (links, hashes, line anchors, counts, includes,
  copies, citations, pins, anchor drift, status, baselines, book build/links/coverage, figures
  `--strict`, ADR, env vars, support matrix, dead-code oracle, source layout,
  `git diff --check`).
- **No engine change / no device work**: no CUDA, Metal or CPU source, no test count, no
  baseline row, no plane, no workflow; this PR itself classifies `metal=false` (the checker
  and the contract now agree).

## 4. Honest scope

- **The Mandatory MacBook gate is now exactly the documented list.** A change to a model-graph
  **test** file no longer triggers it by classifier — including files that do contain
  macOS/Metal tests (`src/models/qwen3/graph/tests.rs` has `graph_metal_matches_llama_reference`
  and `metal_prefill_determinism`; `src/models/qwen2/graph/tests/offload_copy.rs` and
  `real_model.rs` carry macOS arms). Those files are compile-checked by `build-macos`; a
  test-only edit that changes a Metal expectation should still get a `scripts/mac_gate.sh` run
  at the author's/reviewer's call — now stated in GATE-CONTRACT and the PR template instead of
  being silently enforced for every test edit. The alternative (option 2: broaden the contract
  to `graph/**`) was rejected because it leaves #1157 parked until a MacBook is reachable and
  widens the gate beyond what #678's rationale documents.
- **#1179 is a CI tooling/contract alignment, not a decode optimization**: no engine
  performance, correctness or format claim. It is recorded here because it was filed from this
  campaign (#230/#1155) and unblocks #1157 (the x86_64 packed-KV tolerance-gate fix, whose
  record is 242 on its branch).
- **The #1157 PR still has to land on its own**: the branch `fix/1157-c4-pre-divergence` is
  rebased onto this change, its fix re-verified on GB10 + nuc11, and its PR opened with
  `metal=false` (record 242). This record does not claim #1157 is merged.
- **#1193 stays a Metal-path PR**: it touches `src/models/qwen2/graph.rs` (the builder), which
  remains a trigger; #1179 does not unblock it, and the #678 MacBook gate still applies there.
- **#1197** (Repoint-pins checkout gap) is untouched and stays open.

## 5. Follow-ups and lessons

- **#1179 closes** with this record; **#1157** is unblocked (next PR, record 242);
  **#1197** and **#1193** as above; **#1209** (Ampere raw-NB BT kernel campaign, from record
  240) is unrelated.
- **A documented trigger list and a regex drift silently for months.** The classifier's test
  enshrined the broadened behaviour (`graph/tests.rs -> True`) while the contract said
  `graph.rs`; the fix pins both directions in the selftest so the next reader sees the
  boundary on both sides. When a contract names a path list, its checker's selftest should
  carry the near-miss paths (the ones *not* in the list) as negatives too.
- **The MacBook gate is a mandate, not the only way to get a Mac run.** Narrowing it does not
  forbid `scripts/mac_gate.sh` for a test-only change; it moves that decision from the
  classifier to the reviewer, which is where a test expectation belongs.

<- [240 · #1170 A2000 7B default prefill: wide 128×128 kernel measured negative, accept/redirect to #1209](./240-a2000-prefill-bt-wide-negative.md) · [Index](./index.md) · [CUDA optimization ledger](../CUDA_OPTIMIZATION.md)
