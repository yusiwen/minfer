# 207 · #1070 — A2000 7B Q8_0 raw-panel fallback: 0.29× → 0.87× llama (bar ≥0.80 met)

> **Result**: when no `q80_pad48` plane was admitted, the Q8_0 prefill panel arm
> now reads the **raw row-major 34-byte GGUF blocks** (payload at +2, two
> `uint16_t` loads per word — llama's `get_int_b2` shape) through a `RAW`
> template specialization, instead of falling to native `mmq_nt`. On the 12 GB
> A2000, 7B Q8_0 `pp512` (662 MiB plane cap; only block 0/1 attention planes
> fit): baseline current master **474.0 tok/s** (0.2916× llama) → candidate
> **1,413.4 tok/s = 0.8696× llama** (llama 1,625.3) = **2.98× baseline**; the
> pre-registered candidate/llama ≥ 0.80 bar **passes**. Controls: 7B Q4_K_M
> **1.0037×**, 7B Q5_K_M **1.0037×**, 0.6B Q8_0 `pp2048` **1.0056×**; greedy
> identity `a1cacc4a…`. GB10: the first runtime-branch version regressed 7B Q8_0
> `pp2048` to **0.9724×** (bar miss); the `RAW` template split restores
> **0.9996×**, controls 0.9978–1.0035×, all bars pass. No new plane, allocation,
> environment default or format; `MINFER_MMQ_Q80_PANEL=0` opts out. The padded
> instantiation is the pre-#1070 code (`RAW=false` compiles the raw branch out);
> **no GEMM schedule or admission policy changed**, only the B read path.
> **Date**: 2026-12-23. **Box**: `nuc11btmi7` (x86_64, A2000 12 GB, CUDA 12.8.93)
> and `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0). **Code**: `d1be9eb`
> (base `576ee5c`). **Fixtures**: `scripts/bench_cells/1070-a2000.toml`;
> `1116-gb10.toml` for the GB10 regression. **Artifacts**:
> `/tmp/bench-1070-a2000-v4`, `/tmp/bench-1070-gb10-v2` (plus the first-attempt
> `/tmp/bench-1070-gb10`). **Issue**:
> [#1070](https://github.com/yusiwen/minfer/issues/1070).

## 1. The A2000 gap was the no-plane fallback

The #1116 measurement ([record 206 §5.1](./206-q80-plane-consumer.md)) settled the
A2000 census: 7B Q8_0 raw is 8,186.25 MiB, the optional-plane cap is 662 MiB, and
the 552.23 MiB `output.weight` p32 plus the block p32/pad48 planes occupy
661.72 MiB. Only blocks 0/1 (attention pieces) have a padded plane; all 28 FFN
matmuls and `output.weight` prefill have **no** `q80_pad48` and fell to the native
Q8_0 `mmq_nt` arm, the 0.29× prefill. The A2000 caps make full plane coverage
impossible (records 186/187, 206), so the fix is to let the **panel schedule read
the raw blocks** when the plane is absent, not to admit more planes.

Record [157](./157-q80-raw-arm-read.md) already measured this read path (the
naive one-thread-per-row/chunk mapping: 0.9889× padded on GB10 0.6B, bit-identical)
and reverted it because the padded plane was faster when it existed. On A2000 the
alternative is not the padded plane but the native path. The raw read is the
contract that closes the gap.

## 2. Change

- `src/cuda/kernels/mmq_raw.cu`: `mmq_raw_wide_nt_kernel<KDR, Q80, RAW>` gains a
  third compile-time parameter. For `Q80 && RAW`, B staging reads the raw
  row-major block `W + (j * nb32 + c) * 34`: scale at +0, payload at +2 as 16
  `uint16_t` loads assembled into two `uint4` stores. The sds reads the same scale.
  The launcher selects `<KDR,true,true>` when `wpad == nullptr` and keeps
  `<KDR,true,false>` (compile-time identical to the old padded instantiation)
  otherwise. New literal site tokens:
  `launch:mmq_raw_wide_{4,8}_q8_raw` / `attr:mmq_raw_wide_{4,8}_q8_raw`.
- `src/cuda/methods/prefill_mmq.rs`: the Q8_0 panel branch no longer requires a
  non-null `wpad`; a missing plane takes the raw fallback. The branch is still
  gated by `mmq_q80_pad48`, `MINFER_MMQ_Q80_PANEL != 0`, `id % 32 == 0`, and the
  existing MMQ dispatch; `MINFER_MMQ_Q80_PANEL=0` remains the opt-out, and
  `MINFER_MMQ_Q80_PAD48=0` keeps the existing kmajor/native path.
- `src/cuda/issue162_tests/sites.rs`: the two raw launch sites are driven through
  the failure-injection gate. `tests/fixtures/cuda_launch_sites.tsv` is
  regenerated: **182** sites (+4 raw Q8_0 sites).
- `src/graph/cuda_backend/tests/prefill.rs`: the parity test asserts that the
  planeless `mmq_w80` weight actually took the panel fallback
  (`cuda_mmq_q80_panel > 0`); its raw/padded/kmajor outputs and the non-256 tail
  cases remain bit-identical.
- `scripts/bench_cells/1070-a2000.toml` and its `bench_matrix.py` selftest: 7B
  Q8_0 `pp512` (baseline/candidate/llama, bar ≥ 0.80), Q4_K_M/Q5_K_M/0.6B Q8_0
  controls (bar ≥ 0.99), and the 155-token/20-token identity case.
- **Why the template split**: the first implementation used a runtime
  `wpad != nullptr` branch inside the padded kernel. It passed A2000, but GB10's
  all-padded 7B Q8_0 `pp2048` dropped to **0.9724×** (4152.96 → 4038.26) and
  missed the ≥ 0.99 bar, because the extra branch/register pressure changed the padded
  instantiation's codegen. Compiling the raw branch out of the padded
  specialization restores **0.9996×**. The first attempt is kept in the table
  below because it is the reason for the template parameter.

## 3. A2000 A/B (bar met)

`nuc11btmi7`, A2000 12 GB, CUDA 12.8.93; `bench_matrix.py`, 3 strict alternating rounds,
f16 key-value (KV), `n_ctx=4096`; baseline `5640815` (`#1116`; `576ee5c` differs only in docs),
candidate this branch; llama `ca3d5a3e1` (build commit verified).

| cell | arm | rounds (tok/s) | median | ratio |
|---|---|---:|---:|---:|
| 7B Q8_0 pp512 | llama | 1,639.98, 1,620.27, 1,625.33 | 1,625.33 | 1.0000× |
| | baseline | 475.07, 473.98, 471.39 | 473.98 | 0.2916× llama |
| | candidate | 1,419.75, 1,413.43, 1,412.59 | **1,413.43** | **0.8696× llama**; **2.98× baseline** |
| 7B Q4_K_M pp512 | baseline → candidate | 1,435.85 → 1,441.11 | | **1.0037×** (bar ≥ 0.99) |
| 7B Q5_K_M pp512 | baseline → candidate | 1,329.25 → 1,334.17 | | **1.0037×** (bar ≥ 0.99) |
| 0.6B Q8_0 pp2048 | baseline → candidate | 13,838.91 → 13,916.69 | | **1.0056×** (bar ≥ 0.99) |

`bar_misses=0`, `command_failures=0`, `provenance_failures=0`,
`identity_failures=0`; all bars pass. Greedy identity (155 prompt tokens, 20
tokens, seed 42): both arms `a1cacc4ace9fc64e664ba7d1b13b5fa9ac2002c243b157be25f48134252db7a6`.

No plane or allocation was added: A2000 weights+planes remain the #1116 value
**8,847.96 MiB** (record 206 §5.1). The raw fallback reads the already-resident raw
weights. The context/peak was not re-sampled in this run.

## 4. GB10 regression (template split)

`dgxspark` GB10, `1116-gb10.toml`, 3 strict alternating rounds; baseline
`/tmp/1116/bin/minfer-cand` (5640815; same code as `576ee5c`), candidate this
branch (sha `cd8fe925…`).

| cell | baseline (tok/s) | candidate (tok/s) | ratio | verdict |
|---|---:|---:|---:|---|
| 7B Q8_0 pp2048 | 4,155.47 | **4,153.87** | **0.9996×** | pass |
| 7B Q8_0 tg128 | 31.28 | 31.39 | 1.0035× | pass |
| 0.6B Q8_0 pp2048 | 28,365.84 | 28,302.75 | 0.9978× | pass |
| 0.6B Q8_0 tg128 | 265.47 | 265.69 | 1.0008× | pass |
| 7B Q4_K_M pp2048 | 4,133.26 | 4,139.54 | 1.0015× | pass |

`bar_misses=0`; identity identical (`a1cacc4a…`). The first runtime-branch attempt
(the reason for `RAW`) measured 7B Q8_0 pp2048 4152.96 → 4038.26 = **0.9724×**
(bar miss), 0.6B Q8_0 pp2048 0.9927×, and other controls 0.9991–0.9994×. The template
split removes that regression.

## 5. Correctness, tests, mutation

- `graph::cuda_backend::tests::prefill::cuda_prefill_mmq_parity` exercises
  `mmq_w80` (no plane → raw-panel fallback), `mmq_w80km` (raw fallback, 34-byte
  row-major), and `mmq_w80pad` (padded panel), plus the 896/288/640 non-256
  tails; all outputs are bit-identical (`got.to_bits()`) and match the host
  reference. The new assertion fails if a planeless Q8_0 weight is not routed to
  the panel fallback.
- `python3 scripts/check_cuda_launch_returns.py`: 182 sites, all read their error;
  `--check-fixture` green, and issue162's device gate includes the two raw launch
  tokens.
- Full CUDA suite on GB10 (`scripts/cuda_test.sh`, 2026-12-23): engine lib
  **700 / 0 / 23**, CLI bin 168 / 0 / 35, integration 46 / 0 / 6 — **914 / 0 / 64**
  all targets; `cuda_prefill_mmq_parity` and
  `cuda_issue162_every_launch_site_names_itself_and_leaves_no_latch` both pass.
  The suite counts match `scripts/test-baselines.toml` (no new test function; the
  fallback assertion lives inside the existing parity test).
- **Mutation evidence**: (1) adding a `wpad != null` guard back before the raw
  launch makes `cuda_prefill_mmq_parity` fail at the new assertion
  (`planeless Q8_0 did not take the raw-panel fallback`; log
  `/tmp/1070-raw-mut-fallback.log`); (2) changing the raw payload offset from +2
  to +0 makes the same parity test fail against the host reference
  (`mmq_w80: max diff 33.952534 at 568`; log `/tmp/1070-raw-mut-kernel.log`).
  Both mutations were reverted before the code commit.

## 6. Scope, limits, follow-ups, artifacts

- The A2000 7B Q8_0 prefill is now **0.8696× llama** (from 0.2916×); the remaining
  ~13 % is the raw read path and the panel schedule, not admission. The
  k-contiguous mapping (record 157) was slower on GB10. Further gains would need
  profiling of this path or skip-f32/stream-K work, not more planes.
- Raw-fallback layers still do **not** take the `fused_a_q80_panel` skip-f32
  producer fusion (it requires a pad48 plane); the measured 0.8696× is without
  that fusion. A residual follow-up is [#1121](https://github.com/yusiwen/minfer/issues/1121).
- Turing (`mmq=false`) does not take this path (`#1117` remains the dead block
  pad48 gate on 2080 Ti); `#1118` is unchanged. No new plane, env var, config
  field or format; `MINFER_MMQ_Q80_PANEL=0` opts out; `MINFER_MMQ_Q80_PAD48=0`
  keeps the pre-existing kmajor/native route.
- **Artifacts**: `/tmp/bench-1070-a2000-v4` (summary/rounds/logs/identity),
  `/tmp/bench-1070-gb10-v2` (GB10 regression), `/tmp/1070-rawpanel-v3` (A2000
  candidate), `/tmp/1116-a2000-cand` (A2000 baseline), `/tmp/1070-suite-gb10.log`
  (suite), `/tmp/1070-raw-mut-*.log` (mutations).

<- [206 · #1116 Q8_0 plane consumers](./206-q80-plane-consumer.md) · [Index](./index.md) ·
[#1070](https://github.com/yusiwen/minfer/issues/1070)
