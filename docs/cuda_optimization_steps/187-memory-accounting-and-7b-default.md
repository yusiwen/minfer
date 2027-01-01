# 187 · #1038/#1036 memory accounting + bounded Qwen3 tests · 7B default on nuc11 (A2000 sm_86 / 2080 Ti sm_75) + GB10 A/B

> **Result**: both blockers are fixed. **#1038** — CUDA's `cudaMemGetInfo` reports bytes
> *remaining* after resident weights, persistent KV and pooled buffers, but E4 treated it like
> Metal's working-set cap and charged those weights a second time; the optional weight planes were
> also admitted by a per-tensor race that could exhaust VRAM before the raw weights finished
> loading. The E4 envelope now counts resident weights once (`weights + 3/4 * (free + pooled)`),
> and the loader sizes a per-load optional-plane cap from `free_at_load_start − raw_device_bytes −
> free_at_load_start/4`. **#1036** — the three Qwen3 real-model tests no longer build two
> 40960-token caches; the non-macOS test build caps the loaded model's context to 4096 tokens
> (production and macOS are unchanged), and the tests now pass on both nuc11 cards.
>
> - **A2000 12 GB**: 7B default cells now run — Q4_K_M **1 442.3** vs llama **1 569.9** =
>   **0.9187×** (peak **10 193 MiB**), Q5_K_M 1 273.2 (0.8453×), Q4_0 1 417.1 (0.8392×), Q8_0
>   **470.2** (0.2923×, peak **9 805 MiB**, a memory-limited fit with 552 of 662 MiB optional-plane
>   budget). The 0.6B pp2048 control is **14 131.5 vs 12 690.6 = 1.1135×** (record 186: 1.1068×).
> - **2080 Ti 22 GB**: Q4_K_M **650.7** vs llama **2 863.2 = 0.2273×** (peak **18 648 MiB**),
>   Q5_K_M 658.3 (0.2381×), Q4_0 694.0 (0.2189×), Q8_0 **575.9** (0.1912×, peak **18 654 MiB**);
>   the 0.6B pp2048 control is **648.7** vs record 186's 649.1 (−0.1 %), so the existing 2080 Ti
>   cells are unchanged. Record 186's fallback-only cells were 570.7 / 565.8 / 567.0 / 567.8 for
>   Q4_K_M / Q8_0 / Q5_K_M / Q4_0; the default runs now beat them all.
> - **GB10 non-regression**: 0.6B pp2048 baseline vs current **27 236.4 → 27 100.9** (0.9950×,
>   overlapping ranges) and 7B Q4_K_M pp512 **4 061.4 → 4 071.9** (1.0026×). 7B Q8_0 pp512
>   **failed on the pre-fix binary with a false OOM** (26 796 MiB of weights vs an 11 478 MiB
>   budget) and now runs at **3 615.99 tok/s**; the reserve is a quarter of *free* memory, so
>   GB10's page-cache-limited free (~42 GiB at load start) still admits all 7B planes.
> - **Suites** (engine lib passed / failed / ignored; all targets in parentheses): A2000
>   **683 / 3 / 23** (897 / 3 / 64), failures only #1033/#1034/#1035; 2080 Ti **676 / 10 / 23**
>   (890 / 10 / 64), failures #1033/#1034 + the eight #1037 Turing gates; GB10 **685 / 0 / 22**
>   (899 / 0 / 63). #1036's three OOMs are gone from both nuc11 counts.
> - **#1010 remains open at this record.** Update 2026-12-19: #1037 landed in PR #1051; #1035/#1040
>   are fixed by record [188](188-stream-ordered-h2d-fill.md), #1033 by record
>   [189](189-avx2-q8-quant-parity.md), #1034 by record
>   [190](190-fused-rope-contraction-parity.md), and #1039 by record
>   [191](191-legacy-raw-centered-nibbles.md); all blockers are closed. No kernel, default or gate
>   changed; this record moves memory accounting and test contexts only.
> **Date**: 2026-12-18. **Boxes**: `nuc11btmi7` (x86_64, 16 cores, 62 GiB RAM; A2000 12 GB + 2080 Ti
> 22 GB; driver 595.112.07; CUDA 12.8.93) and `dgxspark` (aarch64, GB10 sm_121; driver 580.196.07;
> CUDA 13.0.88). Code: `009526d` is the shared pre-fix base (the last master before this work; its
> production code is identical to `f5718c9`), and every nuc11/GB10 measurement ran the tree built
> from the fix branch. Binary/model/prompt sha256s are in each run's `env.json`.

## 1. What changed

### 1.1 E4 on CUDA: count resident weights and KV once

- `Backend::reported_free_is_remaining()` (`true` for CUDA, default `false` for Metal/CPU)
  selects how the E4 gate reads `DeviceMemory::Reported`. The pure
  `allocplan::budget_decision_accounted` computes the envelope, while `budget_decision` keeps
  its pre-#1038 two-argument shape for the Metal tests and callers without resident weights.
- The E4 check remains `weights + pooled + request <= budget`. For a remaining-free answer the
  budget is `resident_weights + 3/4 * (free + pooled)`: the resident weights are added back once,
  the pool is added back because it has already reduced `free`, and the persistent KV is never
  added back, because it is already inside `free`'s deduction. Metal `Reported`, explicit budgets
  and the failed-query/zero-free fallbacks keep their pre-existing rules.
- `MemoryReport::headroom_bytes` and the refusal text are unchanged. The numbers they show now
  include the weights once instead of twice. Pure tests:
  `a_remaining_free_read_charges_resident_weights_once`,
  `optional_weight_planes_keep_a_device_quarter_reserve` (+2 unit tests).

### 1.2 Optional weight planes: a loader cap, not a per-tensor race

The optional planes (q6_K `dpl`/`exp`/`dsc`, q4_K/q5_K `dsc`, q8_0 `p32`/`kmajor`/`pad48`) are
caching or pre-expansion copies. Every consumer has a raw fallback. Before this change they were
admitted by `free > extra + extra/4` per tensor, and q6_K `dpl` was not gated at all. On a
constrained card an early plane could consume the room a later **raw** weight needed: A2000 Q8_0
filled 11 905 MiB, failed `blk.17+` allocations, and fell back to CPU after 81 s. 2080 Ti Q8_0 did
the same at 22 000 MiB after 88 s.

- `weight_reg::cuda_registered_weight_bytes` computes the raw/padded bytes the loader will register
  (every on-device tensor at its registered size, including q6_K's 224-byte padding and the fused
  QKV/FFN concat copies).
- `CudaState::begin_optional_plane_plan(raw)` sets
  `cap = free_at_load_start − raw − free_at_load_start/4`, and `plane_budget_ok` charges every plane
  against that cap. The reserve denominator is **free**, not total: GB10's unified memory reports
  only a fraction of total free under page-cache pressure (an earlier sample in this run logged
  43 366 MiB free of 124 544 MiB; the baseline error below implies ~42.1 GiB at load start), and
  a quarter of total (31 136 MiB) would have rejected planes the device can hold.
- Direct registrations without a loader plan keep the per-plane fallback
  `free > extra + extra/4 + free/4` (`allocplan::optional_plane_admitted`). The first skip per
  family prints the tensor, need, used/cap, raw bytes, reserve and current free, and the raw path
  serves that tensor. q6_K `dpl` is now gated like the others.

### 1.3 #1036: bounded Qwen3 real-model test context

`graph_cpu_self_consistency_real_model`, `forward_cached_isolates_kv_between_caches` and
`cuda_fused::fused_qkv_norm_matches_unfused_decode_on_cuda` build two `GraphCache`s at
`q3.hparams.max_seq_len` (40960). Two f32 KV caches at 40960 need about 18.8 GiB for Qwen3-0.6B
alone, which cannot fit on 12 GB/22 GB cards. The allocator's double-counted weights turned that
into an OOM before the real memory limit. The Qwen3 loader now caps the **test-loaded** metadata
for non-macOS builds (`#[cfg(all(test, not(target_os = "macos")))]`: `max_seq_len = min(value,
4096)`). Production builds always keep the GGUF value, and macOS tests keep the full context and
are byte-identical to the base tree. 4096 still crosses 128-token blocks and covers prefill plus
decode while leaving room for weights and the activation pool on 12 GB. The consistency and
KV-isolation properties do not depend on `max_seq_len`; full-context KV sizing stays covered by
dedicated graph/KV tests and larger devices. Keeping the cap in the loader rather than in the
test files is also what lets this PR avoid touching the Metal-path test modules (#678).

### 1.4 Measurement fixture (#1044 extension)

`scripts/bench_matrix.py` gains an opt-in `peak_vram = true` cell. It runs with stdout/stderr on
the log file and polls `nvidia-smi -i <UUID> --query-gpu=memory.used` while the invocation runs,
recording `peak_vram_mib`/`vram_samples` per round and the maximum per arm in `summary.json`/`md`.
Timing cells stay unsampled. The selftest gained a fake `nvidia-smi` and a peak cell; all **26**
cases pass. Two configs are committed: `scripts/bench_cells/1038-memory.toml` (A2000/2080 Ti 7B
defaults, peak cells, and record-186 0.6B controls) and `scripts/bench_cells/1038-gb10.toml`
(pre-fix vs fix A/B on GB10). No one-off benchmark, identity or nsys scripts were added.

## 2. A2000 (`sm_86`, 12 GB) — 7B default and controls

`scripts/bench_cells/1038-memory.toml`, A2000 UUID `GPU-486e000f-774b-addd-049c-d4543516f352`;
current binary sha256 `6c356a7b…`, llama-bench sha256 `034cb5b0…` (build commit `ca3d5a3e1`).
3 strict alternating rounds for Q4_K_M/Q8_0 and the control; 1 round for Q5_K_M/Q4_0; peak cells
run 1 rep with sampling.

| cell | llama rounds → med | default rounds → med | ratio | peak VRAM |
|---|---:|---:|---:|---:|
| 0.6B Q8_0 pp2048 control | 12 774.3, 12 689.2, 12 690.6 → **12 690.6** | 14 146.5, 14 131.5, 14 055.0 → **14 131.5** | **1.1135×** | — |
| 7B Q4_K_M pp512 | 1 584.1, 1 569.5, 1 569.9 → **1 569.9** | 1 445.0, 1 442.3, 1 437.9 → **1 442.3** | **0.9187×** | **10 193 MiB** |
| 7B Q5_K_M pp512 | 1 506.3 | 1 273.2 | 0.8453× | — |
| 7B Q4_0 pp512 | 1 688.7 | 1 417.1 | 0.8392× | — |
| 7B Q8_0 pp512 | 1 624.9, 1 608.6, 1 608.1 → **1 608.6** | 471.4, 470.2, 467.7 → **470.2** | **0.2923×** | **9 805 MiB** |

The 0.6B control matches record 186 (13 863.8 vs 12 526.3 = 1.1068×; this session's llama is
164 tok/s faster and minfer 268 tok/s faster). Before #1038 the A2000 could run no default 7B cell.
The only fallback in record 186 was Q4_K_M partial offload at 130.07 tok/s (0.0843×). The default
Q4_K_M cell is now **11× faster than that fallback** and 0.92× of llama.

Optional-plane evidence from the peak-cell logs (`raw` is `cuda_registered_weight_bytes`, which
includes fused concat copies and q6_K padding; the offload line below is the GGUF-only raw count):

| model | load-start free / total | raw | reserve | cap | used | peak VRAM | skips (first tensor per family) |
|---|---:|---:|---:|---:|---:|---:|---|
| 7B Q4_K_M | 11 798 / 11 905 MiB | 4 663 | 2 949 | 4 185 | 4 173 | 10 193 | `q6k_dpl` blk.26, `q6k_exp` blk.26, `q4k_dsc` blk.27, `q6k_dsc` blk.27 |
| 7B Q8_0 | 11 798 / 11 905 MiB | 8 186 | 2 949 | 662 | 552 | 9 805 | `q80_pad48` `token_embd.weight`, `q80_p32` `output.weight` |

Q5_K_M (5 186.9 MiB raw) and Q4_0 (4 220.4 MiB raw) logged no skip, so all applicable planes fit.
The Q4_K_M offload line is 4 460.4 MiB raw; Q8_0 is 7 717.7 MiB raw. With fused concat/padding, the
loader registers 4 663 / 8 186 MiB, counted once in the cap. Q8_0 fits on 12 GB and runs, but with
only 552 MiB of optional planes and 0.29× of llama; a 12 GB user should prefer Q4_K_M (0.92×) or
Q5_K_M (0.85×). No allocation failed and no CPU fallback occurred in either run.

## 3. 2080 Ti (`sm_75`, 22 GB) — defaults and unchanged controls

2080 Ti UUID `GPU-5e8c7119-74b3-d529-3205-2c8f1ce0a66f`; same binaries; 3 rounds for
Q4_K_M/Q8_0/control, 1 round for Q5_K_M/Q4_0.

| cell | llama / default | ratio | peak VRAM | record-186 fallback |
|---|---:|---:|---:|---:|
| 0.6B Q8_0 pp2048 control | 22 393.6 / **648.7** | 0.0290× | — | record 186 default 649.1 (**−0.1 %**) |
| 7B Q4_K_M pp512 | 2 863.2 / **650.7** | **0.2273×** | 18 648 MiB | 570.7 = 0.1999× |
| 7B Q5_K_M pp512 | 2 765.3 / 658.3 | 0.2381× | — | 567.0 = 0.2055× |
| 7B Q4_0 pp512 | 3 169.7 / 694.0 | 0.2189× | — | 567.8 = 0.1803× |
| 7B Q8_0 pp512 | 3 012.2 / **575.9** | **0.1912×** | 18 654 MiB | 565.8 = 0.1885× |

The three-round values for the controls: 0.6B baseline rounds 648.0, 648.7, 649.0 → 648.7; llama
22 767.2, 22 340.7, 22 393.6 → 22 393.6. Q4_K_M rounds 650.7, 650.8, 650.1 → 650.7; Q8_0 rounds
576.5, 575.1, 575.9 → 575.9. The 2080 Ti 0.6B control is unchanged within 0.4 tok/s from record 186
(649.1), and all four default 7B cells now beat the explicit planes-off + no-w16cache fallbacks
with no failed weight allocations. Optional-plane evidence: Q4_K_M, Q5_K_M and Q4_0 logged no
skips. Q8_0's cap is 8 194 MiB (raw 8 186, reserve 5 460, load-start free 21 841 / 22 001), used
8 193, and skipped `q80_p32`/`q80_pad48` from `blk.9.ffn_down.weight`; peak 18 654 MiB.

## 4. GB10 (`sm_121`) — non-regression A/B and suite

`scripts/bench_cells/1038-gb10.toml`, GB10 UUID `GPU-2645914f-0407-40bb-f9ad-589aa581df2c`;
baseline binary is built from `009526d` (`0e37c2e9…`), current from the fix branch (`2c3273c4…`).
Both are minfer binaries (no llama arm); 3 alternating rounds.

| cell | baseline rounds → med | current rounds → med | current / baseline |
|---|---:|---:|---:|
| 0.6B Q8_0 pp2048 | 27 236.4, 26 868.3, 27 259.8 → **27 236.4** | 27 073.0, 27 100.9, 27 213.3 → **27 100.9** | **0.9950×** |
| 7B Q4_K_M pp512 | 4 061.4, 4 034.0, 4 089.5 → **4 061.4** | 4 071.9, 4 035.9, 4 084.4 → **4 071.9** | **1.0026×** |
| 7B Q8_0 pp512 | **exit 101** — false OOM: 26 796 MiB weights vs 11 478 MiB budget | **3 615.99** (no plane skips) | n/a (was red) |

The 0.6B and Q4_K_M ranges overlap and both ratios are within 1 %; no regression. The 7B Q8_0
baseline cell is the pre-fix E4 bug on GB10: under page-cache pressure `cudaMemGetInfo` left
15 304 MiB after the 26 796 MiB of weights, so `3/4 * free = 11 478 MiB` was compared against the
already-resident weights. With the fix and the free-based plane reserve, the current binary keeps
all 7B planes and runs at 3 615.99 tok/s. The full A/B run exits 1 **only** because the baseline
arm fails that cell; the clean 0.6B + Q4_K_M run exits 0, and the pre-fix and fix binaries are
archived with the results. GB10 `nvidia-smi` does not report memory usage (N/A), so no peak VRAM
is claimed there.

GB10 suite (`CARGO_TARGET_DIR=target cargo +1.97.1 test --release --features cuda --lib --bins
--tests -- --test-threads=1`): engine lib **685 / 0 / 22**, CLI bin 168 / 0 / 35, integration
46 / 0 / 6 — **899 passed / 0 failed / 63 ignored**, green.

## 5. Qwen3 tests and full suites

`models::qwen3::graph::tests` on both nuc11 cards: **6 passed / 0 failed** each (the three formerly
OOMing tests included; `cuda_fused::fused_qkv_norm_matches_unfused_decode_on_cuda` is bit-identical
on both). Full suite, `--no-fail-fast --lib --bins --tests -- --test-threads=1`, final tree:

| device | engine lib (passed / failed / ignored) | all targets | failing tests | `cuda_prefill_mmq_parity` |
|---|---:|---:|---|---|
| A2000 | **683 / 3 / 23** | **897 / 3 / 64** | #1033, #1034, #1035 | pass |
| 2080 Ti | **676 / 10 / 23** | **890 / 10 / 64** | #1033, #1034, #1037 ×8 | pass |
| GB10 | **685 / 0 / 22** | **899 / 0 / 63** | — | pass |

Between record 186 and this run, each nuc11 engine lib moved +5 passed and −3 failed: the three
#1036 OOM tests now pass, and the two new allocator-plan tests were added (`678+5=683`,
`671+5=676`). The remaining failure sets are exactly the open blockers outside this work:
A2000 has #1033/#1034/#1035 and 2080 Ti adds the eight #1037 Turing-gating tests. No failure is caused
by the memory accounting or the bounded test context. GB10 is fully green; `scripts/test-baselines.toml`
and `docs/TEST-BASELINES.md` are updated for the +2 tests and the measured GB10 run.

## 6. Acceptance and follow-ups

**#1038 acceptance**

- 7B Q4_K_M pp512 runs on A2000 12 GB with the default configuration: **1 442.3 tok/s (0.9187×
  llama)**, peak 10 193 MiB, all 28 layers + embed/output on the device, optional planes recorded
  (4 173 of 4 185 MiB used; four late families skipped with reasons). ✔
- 7B Q8_0 on 12 GB: fits and runs at **470.2 tok/s (0.2923× llama)**, peak 9 805 MiB, 552 of 662
  MiB optional budget; no hang, no failed weight allocation. The memory requirement and the
  slower-than-Q4_K_M trade-off are recorded. ✔
- 2080 Ti and GB10 are unchanged where they were already measured: 2080 Ti 0.6B control 648.7 vs
  649.1; GB10 0.6B 0.9950× and 7B Q4_K_M 1.0026× (ranges overlap). The one GB10 change is a
  false OOM fixed: 7B Q8_0 now runs instead of failing at 26 796 MiB vs 11 478 MiB. ✔
- Weights + persistent KV + activations counted once: the E4 envelope adds weights once and KV not
  at all (it lives in `free`). The optional-plane cap subtracts raw weights before admitting
  planes. The A2000 Q4_K_M log shows raw 4 663 + used planes 4 173 + reserve 2 949 = 11 785 MiB
  against 11 798 MiB free at load start, and peak 10 193 MiB includes KV, activation pool and
  runtime overhead. ✔
- Linked from #1010; related to #1036. ✔

**#1036 acceptance**

- The three tests pass at a bounded context on both 12 GB and 22 GB cards; no surprise OOM
  remains. The full-suite counts above are recorded for #1010. ✔
- If allocator accounting changed, evidence weights + persistent KV + activations are counted
  once and legitimate OOMs still fail loudly: pure tests cover explicit budgets, failed queries,
  zero free, weights-once and the plane reserve; legitimate OOM paths (explicit budget, true
  device exhaustion) are unchanged. ✔

**Open blockers at this record's measurement:** #1033 (q8_0 KV bytes vs CPU quantizer), #1034
(fused QKV epilogue bitwise), #1035 (A2000 14B split decode), #1037 (eight Turing suite gates),
#1039 (Q4_0 raw-NB greedy on A2000), #1040 (partial-offload long-prompt corruption; the default
full-GPU path measured here does not take that route), #1032 (docs citation audit), #1031 (W_dsc
promotion). **Update 2026-12-19:** #1032/#1037 landed in PR #1049/#1051, and #1035/#1040 are fixed
by record [188](188-stream-ordered-h2d-fill.md), #1033 by record
[189](189-avx2-q8-quant-parity.md), #1034 by record
[190](190-fused-rope-contraction-parity.md), and #1039 by record
[191](191-legacy-raw-centered-nibbles.md); all blockers are closed. **#1010's validation is
complete**; no default or gate was changed.

## 7. Reproduction and artifacts

- Fixture configs: [`scripts/bench_cells/1038-memory.toml`](../../scripts/bench_cells/1038-memory.toml),
  [`scripts/bench_cells/1038-gb10.toml`](../../scripts/bench_cells/1038-gb10.toml); harness
  [`scripts/bench_matrix.py`](../../scripts/bench_matrix.py), guide
  [`docs/BENCHMARK-HARNESS.md`](../BENCHMARK-HARNESS.md).
- nuc11 results: `/home/yusiwen/nuc11-1010/results/bench-1038-a2000/`,
  `.../bench-1038-2080ti/` (summary.md/json, rounds.jsonl, full logs, env.json with binary/model
  sha256s). GB10 results: `/home/yusiwen/nuc11-1010/results/gb10-1038/` (bench-1038-gb10 full run,
  bench-1038-gb10-clean A/B, and both binaries).
- nuc11 binaries: `bin/minfer-1038-f02159e` (the measured fix build) and
  `bin/llama-bench-ca3d5a3e1/`; earlier fix-branch builds are retained as `minfer-1038-*`. The
  pre-fix base binary is `results/gb10-1038/minfer-gb10-base-009526d`. nuc11 pre-fix controls are
  record 186's `bin/minfer-current-f5718c9`.
- Suite logs: nuc11 `logs/` and GB10 suite output archived with the artifacts; counts are also in
  `docs/TEST-BASELINES.md` / `scripts/test-baselines.toml`.
- No nsys or identity run was required for #1038/#1036 acceptance; the 7B default probes are the
  fixture's peak cells and the Qwen3 tests are the suite gates.
- Related records: [186 — #1010 cross-GPU matrix](./186-cross-gpu-matrix.md),
  [185 — #1022 phase 2](./185-legacy-raw-decode.md).

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
