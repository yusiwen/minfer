# Benchmark harness — one fixture for engine-vs-engine measurements

**Rule for agents and maintainers.** Comparable performance measurements (minfer vs llama.cpp,
current vs baseline binary, or an env-switch A/B) use the repo-owned fixture
[`scripts/bench_matrix.py`](../scripts/bench_matrix.py), driven by a cell config such as
[`scripts/bench_cells/1010-nuc11.toml`](../scripts/bench_cells/1010-nuc11.toml). If it lacks a case,
extend the fixture **and its selftests**; do not add another one-off benchmark, `nsys` census or
greedy-identity script. Throwaway probes may exist outside the repo for exploration, but they are
not evidence and do not go into commits or records.

The rule exists because the #1010 / #1022 measurements were driven by session-local scripts
(`bench_cell.py`, `identity_compare.py`, `nsys_census.py`, per-device runner scripts) that were
rebuilt for nuc11 and would be rebuilt again on the next card. The durable output was
[record 186](cuda_optimization_steps/186-cross-gpu-matrix.md) and the bug issues, but the measurement
infrastructure was not reusable. The first config here is that matrix; the fixture turns its
protocol into something a later agent can run without re-deriving it.

`minfer bench` and `llama-bench` remain the measurement authorities, and the suite wrappers remain
the suite authorities. This fixture only owns what was missing: the matrix, alternation, provenance,
greedy identity, the `nsys` kernel census, and machine-readable capture.

## Quick start

Run from the repository root. The config's binaries and models are resolved from labels and a
models root; no host path is baked into the fixture.

```bash
# 1) Validate the environment, hashes, GPU UUID and idle state.
python3 scripts/bench_matrix.py preflight \
  --config scripts/bench_cells/1010-nuc11.toml \
  --out /tmp/bench-186 \
  --gpu GPU-<uuid> \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary llama=/path/to/llama-bench \
  --binary minfer_pre1005=/path/to/minfer-pre1005-73947b8

# 2) Run cells, identity and nsys; writes env.json, rounds.jsonl, logs/, identity/, nsys/, summary.*
python3 scripts/bench_matrix.py run \
  --config scripts/bench_cells/1010-nuc11.toml \
  --out /tmp/bench-186 \
  --gpu GPU-<uuid> \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary llama=/path/to/llama-bench \
  --binary minfer_pre1005=/path/to/minfer-pre1005-73947b8 \
  --nsys /path/to/nsys

# Narrow a run while iterating (preflight still validates what the selection needs).
python3 scripts/bench_matrix.py run ... --only identity --identity-case a2000-06b-q80-134x40

# Regenerate summary.md / summary.json from an existing output directory (no re-run).
python3 scripts/bench_matrix.py report --out /tmp/bench-186
```

`--binary LABEL=PATH` overrides or supplies a binary label from the config; `minfer_pre1005` has no
host-neutral default. `--models-root` overrides `[run].models_root`. `--cuda-home` sets `CUDA_HOME`
and prepends its `bin/` to the child `PATH`; when omitted the current environment's `CUDA_HOME` is
recorded. `--no-gpu-probe` exists for offline selftests/CI only.

## Config

One TOML file describes one campaign or matrix. The shipped example is the nuc11 first user.

- `[run]`: `name`, `models_root`, optional `cuda_home`, `llama_build_commit`, and defaults for
  `minfer_reps`, `n_ctx`, `rounds`, `timeout`.
- `[binaries]`: binary label → path or PATH name. Labels are referenced by arms; the values can be
  overridden on the command line. A label may be used only as one kind (minfer or llama).
- `[models."alias"]`: either `path` + `sha256`, or `parts = [{ file, sha256 }, ...]` for split GGUFs.
  Files are relative to the models root; every listed part is hashed and checked when an expected
  hash is supplied. The first part is passed to the engines.
- `[[cell]]`: a benchmark cell: `name`, `model`, `mode = "prefill"|"decode"`, `pp` (positive for
  prefill; 0 for decode), `minfer_n` (defaults 8 for prefill / 128 for decode), `rounds`, `order =
  "alternate"|"fixed"`, `reps`, `n_ctx`, optional `bars`, optional `peak_vram = true` (default
  false). Arms are `[[cell.arm]]` with `label`, `kind = "minfer"|"llama"`, `binary`, optional
  `env` table and `args`. `prefill` passes `-n 8` to minfer and `-p P -n 0` to llama-bench;
  `decode` passes `-p 0 -n N` to both. The default llama flags are the campaign protocol (full
  GPU offload, 20 threads, 2048 batch/ubatch, flash attention, JSON output) and are recorded per
  record. A `peak_vram` cell runs each invocation with stdout+stderr on a file and polls
  `nvidia-smi -i <GPU UUID> --query-gpu=memory.used` while it runs; each round records
  `peak_vram_mib` and `vram_samples`, and the summary reports the maximum per arm. Leave it off
  for timing cells: the sampler is for memory campaigns such as
  [`scripts/bench_cells/1038-memory.toml`](../scripts/bench_cells/1038-memory.toml), whose raw
  logs also keep the load's offload and optional-plane lines.
- `bars` is a list of pre-registered comparisons: `arm`, `base`, exactly one of `min_pct` or
  `min_ratio`, optional `issue` and `require_separation`. The verdict is always written to the
  summary; a miss does **not** fail the process unless `--strict-bars` is passed.
- `[[identity]]`: a greedy-identity case: `name`, `model`, `prompt` (path), optional
  `prompt_sha256`, `expected_prompt_tokens`, `tokens`, `n_ctx`, `seed`, and `[[identity.arm]]`
  entries. The prompt is read byte-for-byte; the implemented prompt fixture is
  [`tests/fixtures/bench/identity-134.txt`](../tests/fixtures/bench/identity-134.txt) (sha256
  `fea438e6…`, 134 Qwen3 tokens, 155 Qwen2.5 tokens). Each arm runs
  `minfer --greedy --seed S -n N --n-ctx C <model> <prompt>`; observed prompt tokens are checked
  when `expected_prompt_tokens` is set, empty output fails, and all arms must produce the same
  output hash.
- `[[nsys]]`: an `nsys` census case: `name`, `model`, `binary`, `n_ctx`, optional `env`,
  optional `families` regex overrides, and `expect` counts keyed by the built-in family names (or
  `total_kernel_launches`). `mode` defaults to `prefill` (`pp = P`, profiling `bench -p P -n 0 -r 1`,
  the engine's warmup plus one measured prefill); `mode = "decode"` needs a positive `n` and profiles
  `bench -p 0 -n N -r 1` (the same warmup + measured pass over `N` decode tokens — each pass also
  runs the seed token, so with `MINFER_BENCH_WARMUP_MS=0` the census is `2 * (N + 1)` decode forwards;
  without that env the engine's default 2 s warmup budget runs additional passes, so a decode census
  must set it. `pp` must be omitted or 0).
  Optional `graph_trace = "node"` adds `--cuda-graph-trace=node`: a decode run that executes a
  captured CUDA Graph needs it, because the default graph-level trace only reports the un-graphed
  warmup steps and not the kernels inside graph replay (prefill cases never reach graph capture and
  keep the default). The case keeps the `.nsys-rep` plus raw `cuda_gpu_kern_sum` CSV and compares
  the census; the summary records `graph_trace` and the exact `profile_command`. Expected counts
  are assertions; no `expect` means report-only.

A cell, identity case or nsys case can be selected with `--cell`, `--identity-case`,
`--nsys-case`; `--only preflight,cells,identity,nsys` restricts sections. Selecting a case does not
implicitly disable the other sections: run one cell with `--only cells --cell NAME`.

## Adding a case

Edit the config: a new model, cell, identity case, `nsys` case or pre-registered bar. If the fixture
is missing a field, parser shape or subcommand, add it to `scripts/bench_matrix.py` **and** its
selftest, then use it here. Do not fork a one-off measurement script: comparable evidence comes from
this fixture, and a missing capability is a fixture change, not a new `/tmp` tool.

## Alternation, statistics and verdicts

`order = "alternate"` (the default) reverses the arm order on every second round. That is the
interleaving gate described in [the verification methodology](cuda_optimization_steps/77-verification-methodology.md)
§2.3; fixed order is available only for a deliberate reason and is recorded as such. Every round is
one invocation of each arm's engine; the inner `-r` rep count stays the engine's own warmup/repeat
mechanism and is recorded separately from the outer rounds.

Each cell summary reports every per-round value, median, min and max, ratio vs the first arm, plus
for each bar its ratio, percent delta, and `min(arm) > max(base)` separation. Headline claims still
need the campaign's own distribution check; the fixture exposes it instead of hiding it in a
one-off parser.

## Provenance

`env.json` records:

- host, kernel/platform, Python version and working directory;
- every GPU the probe saw, the selected UUID, whether nvidia-smi reported it idle, and compute apps;
- `CUDA_HOME`, resolved `nvcc`, and its version;
- for each binary: path, kind, size, sha256, and `minfer --version` when applicable;
- for each model: every part's path, sha256 and hash-match status;
- for each prompt: path and sha256;
- the expected `llama_build_commit` (or `[run].llama_build_commit`).

The llama build commit is read from **the run's JSON output** (`build_commit`), not from a source
tree's `HEAD`. If the config sets an expected commit, a missing or mismatching value is a run
failure; this is the correction from #1032. The fixture also handles the ca3d5a3e1-era JSON rows that
carry `n_prompt`/`n_gen` but no `test` field. The record/PR still states the binary provenance; the
summary records binary sha256 beside the build commit so a stale binary and a stale source tree
cannot be confused.

## Output directory

`run` creates, under `--out`:

- `env.json` — preflight/provenance snapshot;
- `config.toml` — the exact config snapshot used (enables `report`);
- `rounds.jsonl` — one record per cell × round × arm: value, samples, exit, seconds, log path,
  exact argv, arm env, GPU, timestamp, llama build commit when present, and for `peak_vram` cells
  `peak_vram_mib` / `vram_samples`;
- `logs/` — raw stdout+stderr for every cell invocation;
- `identity/` — per-case JSON and per-arm logs;
- `nsys/` — per-case `.nsys-rep`, `.log`, `.kernels.csv`, `.summary.json`;
- `summary.json` and `summary.md` — the regenerated tables, bars, identity/nsys results, errors and
  check counts.

`--resume` skips cell arm-rounds already recorded with exit 0 and a value; failed or missing records
are re-run. Identity and nsys are re-run when selected. `report` rebuilds the summary from the
captured files (it does not re-execute anything).

Exit status: a failed command, missing parsed value, identity divergence/empty output/token-count
mismatch, an unmet nsys `expect`, or a llama build-commit mismatch exits non-zero. Bar misses are
data unless `--strict-bars` is given. Preflight errors (missing binary/model, hash mismatch, busy GPU
without `--allow-busy`, unknown GPU at the probe) fail before any timed work.

## Offline tests and CI

```bash
python3 scripts/bench_matrix.py --selftest
```

The selftest needs no GPU, model or network. It covers the JSON/table parsers (including the
ca3d5a3e1-era llama JSON and template-bearing `nsys` names), identity extraction/token checks,
bar/separation logic, an end-to-end fake `minfer`/`llama-bench`/`nsys` run (alternation, resume,
`--strict-bars`), and parse/validation of the shipped record-186 config and prompt hash. The
`check-docs` CI job runs it. If you add a parser shape or a subcommand, add its case here.

## What stays outside

- Suite counts stay in [TEST-BASELINES.md](TEST-BASELINES.md) and `scripts/cuda_test.sh` /
  `scripts/real_model_gates.sh`; this fixture does not run cargo test.
- Kernel-level references stay in `scripts/verify_*.py` and `scripts/compare_layers.py`.
- `ncu` counters (and their root/platform rules) are not wrapped; use the campaign recipe.
- No automatic record prose, no default/gate change, no remote SSH orchestration, no concurrent
  multi-GPU scheduling. One run is one GPU; the GPU UUID and idle state are recorded.
- Results are not committed wholesale; keep raw output on the measurement host, write the reviewed
  conclusion into a record, and link the cell config/issue. The config and parser/tests are the
  part that must be committed.

## Migration note

The nuc11 temporary scripts are archived on the measurement host (`nuc11-1010/scripts/`) with the
result index in `nuc11-1010/results/README.md`; they are superseded by this fixture. Their lessons
are encoded above and in the record-186 config. `scripts/bench.sh` (Metal MPS health) and
`scripts/identity_battery.sh` (spec-vs-sequential identity) remain in their narrow roles; the new
fixture does not replace them.
