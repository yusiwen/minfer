# 210 · #1125/#1126 — A2000 test failures: CUDA's current device is per host thread

> **Result**: the A2000 test-health failures were a **multi-GPU, per-thread CUDA
> state bug**, not an A2000 kernel defect. On `nuc11btmi7` CUDA enumerates the 2080 Ti
> as ordinal 0 and the RTX A2000 as ordinal 1; `CudaState::try_new` auto-selected the
> higher-compute A2000 and called `cudaSetDevice(1)` only on the thread that initialised
> the singleton. Every other host thread kept CUDA's default device 0 (2080 Ti) while
> using the stream, weight pointers and opt-in-limit cache of device 1. After binding
> the selected ordinal on every thread: the `d35` pair is **2/0** (was 1/1),
> `template_e2e` is **14/0** (was 3/11 with `cudaErrorIllegalAddress`), the unpinned
> full suite is **704 / 0 / 24** lib and **918 / 0 / 65** across all targets (was
> 671/32/24 lib), and both unpinned real-model sets are **35/0** (was 32/3).
> No kernel, format, default or gate changed.
> **Date**: 2026-12-25. **Box**: `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86 + RTX
> 2080 Ti 22 GB sm_75, CUDA 12.8.93, driver 595.112.07, Rust 1.97.1); GB10 not
> re-run (the box was running a DPO training job), so the GB10 baseline row is
> derived +1 and labelled below.
> **Base**: `0fcd8bb` (master after #1127). **Code**: `c51ffc8` on
> `fix/1125-1126-cuda-thread-device`. **Issues**:
> [#1125](https://github.com/yusiwen/minfer/issues/1125) (order failure + fresh rmg),
> [#1126](https://github.com/yusiwen/minfer/issues/1126) (`template_e2e`). Both were
> pre-existing and baseline-verified in record 209; #1124 was paused for this round.

## 1. Symptom and the common shape

All three failures were order- or thread-dependent and disappeared when the process
had only one GPU visible:

| Surface | Before (unpinned, both GPUs visible) | Isolation / pinned |
|---|---|---|
| `cuda::d35_probe_tests` | decode test passes, `cuda_embed_rows_q4_1_reference` fails with `cudaErrorInvalidResourceHandle (400)` at `launch:embed_rows__q4_1` | each test alone: 1 passed |
| `template_e2e` | 11/14 server-backed tests fail; server returns 500 with `cudaErrorIllegalAddress (700)` in `rms_norm_f32` | same test individually also fails; non-server tests 3/3 pass |
| `real_model_gates.sh` (fresh process) | 32 passed / 3 failed on both 0.5B and 0.6B Q8_0 | each of the three alone: 1 passed |
| full `scripts/cuda_test.sh` | lib 671/32/24 (baseline `ea7b714` and candidate `64720b5` identical) | targeted A2000 runs in #1107 passed in isolation |

Record 184 had already noted the unpinned A2000 run's toy `template_e2e` failing at
`launch:rms_norm_f32`; the campaign pinned `CUDA_VISIBLE_DEVICES=$A2000_UUID` and
did not root-cause it. #1125/#1126 turned that workaround into two issues.

## 2. Root cause: CUDA's current device is per host thread

`CudaState::try_new` probes devices, auto-selects the highest compute capability,
and calls `cudaSetDevice(best_device)` once. CUDA's current device is **per host
thread**; a new thread starts at device 0. A small probe on the A2000 host:

```text
count=2
cuda ordinal 0: NVIDIA GeForce RTX 2080 Ti sm_75
cuda ordinal 1: NVIDIA RTX A2000 12GB sm_86
best=1 score=806
main default current=0
main after set current=1
new thread default current=0
```

`nvidia-smi` lists the A2000 first (PCI order), but the CUDA runtime order is
fastest-first: 2080 Ti = 0, A2000 = 1. Auto-select therefore picks ordinal **1**,
while every later thread defaults to ordinal **0**. With `CUDA_VISIBLE_DEVICES` set
to the A2000 UUID both become 0 and the symptoms vanish.

What those threads then use is all device-1 state owned by `CudaState`:

- the context stream and each `CudaBackend`'s non-blocking stream (created in the
  device-1 context),
- weight and activation pointers allocated on device 1,
- `minfer_optin_limit()`, a process-wide static cached from the first thread's
  current device.

That explains the error signatures:

- A thread whose current device is 0 launching on a device-1 stream gets
  `cudaErrorInvalidResourceHandle (400)` (`embed_rows_q4_1` in the second test).
- The server initialises CUDA on its startup path; request handlers run on tokio
  worker threads. A handler on device 0 driving device-1 state produces the
  `cudaErrorInvalidValue` on 87,040 B `fa_prefill_kv` opt-in (87,040 B fits the
  queried A2000 limit 101,376 B but not the 2080 Ti's 65,536 B) and the
  `cudaErrorIllegalAddress (700)` at `rms_norm_f32`.
- The fresh RMG set's first CUDA-using test leaves later test threads on device 0;
  the three multi-engine / long-prefill / server-adjacent tests then produce wrong
  output or fail, while each passes on a thread that initialised the state.

## 3. Fix

The selected ordinal is now explicit and rebound on demand:

- `CudaState` stores `device: i32`; `try_new` publishes it in `SELECTED_DEVICE`
  once init succeeds.
- `bind_device_to(device)` keeps a thread-local `BOUND_DEVICE` cache and calls
  `cudaSetDevice` only when the thread is not yet bound (one call per host thread,
  not per launch). `ensure_selected_device()` is the static entry;
  `CudaState::ensure_device()` is the instance entry.
- The binding is applied at every host thread that can touch the device:

  | Surface | Entry points |
  |---|---|
  | stream/capture/launch | `CudaState::stream()`, `context_stream()`, `create_stream`/`destroy_stream`, `bind_stream()` (every `CudaBackend` op starts with `bind()`) |
  | initialization/test entry | `CudaState::get()` and `init_with_gpu()` |
  | raw allocations/scratches | `cuda_malloc`, `cuda_free`, `get_or_grow` |
  | copies, events, graph objects | `copy_to_device`, `write_input_async`, `copy_from_device{,_pinned}`, event methods, `graph_destroy` |
  | queries and pre-warm | `device_memory`, `begin_optional_plane_plan`, `plane_budget_ok`, `w16_get`, `prewarm_prefill`, `optin_smem_limit` |

No kernel, launch site, format, env default, dispatch gate or tolerance changed.
The full-suite launch-site count stays at 182; the only new Rust test is
`cuda::device_bind_tests::cuda_worker_threads_bind_the_selected_device`.

**The new gate.** It records a fresh thread's default device (0), then checks that
`CudaState::get()`, `cuda_malloc` and `bind_stream()` all leave the thread on the
selected ordinal. On a single-GPU host every value is 0 and it passes trivially; on
the A2000 host with both GPUs visible it fails before this fix (selected 1, fresh
thread 0) and passes after. The gate is the regression proof; the existing device
suites are the end-to-end proof.

## 4. Verification

Commands ran on `nuc11btmi7` with `CUDA_VISIBLE_DEVICES` **unset** unless stated,
Rust 1.97.1, CUDA 12.8.93; logs are archived in `/tmp/1125/` on the session host.

**Before the fix (reproduction):**

- `cargo test --release --features cuda --lib cuda::d35_probe_tests -- --test-threads=1`:
  `1 passed; 1 failed` (400 at `launch:embed_rows__q4_1`).
- `MINFER_CACHE_TYPE=f16 cargo test --release --features cuda --test template_e2e serve_renders_from_the_override_at_request_time -- --exact --test-threads=1`:
  `0 passed; 1 failed` (700 in `rms_norm_f32`).
- `scripts/cuda_test.sh --no-fail-fast`: lib `671 passed; 32 failed; 24 ignored`.

**After the fix:**

| Run | Result |
|---|---|
| `cuda::device_bind_tests` | **1 passed / 0 failed** |
| `cuda::d35_probe_tests` | **2 passed / 0 failed** |
| `template_e2e` (all 14) | **14 passed / 0 failed** |
| `scripts/cuda_test.sh --no-fail-fast`, unpinned | lib **704 / 0 / 24**; CLI bin **168 / 0 / 35**; integration **46 / 0 / 6**; all targets **918 / 0 / 65** (60.20 s lib) |
| same, `CUDA_VISIBLE_DEVICES=GPU-486e000f…` | lib **704 / 0 / 24**; all targets **918 / 0 / 65** (50.19 s lib) |
| `FEATURES=cuda MINFER_CACHE_TYPE=f16 scripts/real_model_gates.sh`, unpinned | **35 / 0** (17.44 s) |
| same, `MINFER_BATCH_TEST_MODEL=…Qwen3-0.6B-Q8_0.gguf`, unpinned | **35 / 0** (28.88 s) |

The +1 over the previous test inventory is the new binding test: the pre-fix total
was 727 lib tests (671 passed + 32 failed + 24 ignored); the fixed total is 728
(704 passed + 0 failed + 24 ignored). A2000's build has three more lib tests than
GB10's 701+23 (x86_64-only tests), which is why the fixed A2000 lib row is 704/24.

**Mutation.** Making `bind_device_to` a no-op on the A2000 host (the pre-fix
behaviour) fails the new gate at `CudaState::get()` with `left: 0`, `right: 1`
(fresh thread default vs selected ordinal); restoring it passes 1/0. The pre-fix
rows above are the same failure in the existing suites.

**Baselines.** `docs/TEST-BASELINES.md` and `scripts/test-baselines.toml` gain an
A2000 `cuda-unit` row measured from the unpinned run above. The GB10 CUDA row moves
701→702 passed / all targets 915→916 because the new binding test is CUDA-gated;
it is **derived**, not re-measured, because the GB10 was occupied by DPO training.
The sanitizer row and real-model rows are unchanged (no kernel or real-model gate
was added).

## 5. Scope and follow-ups

- The engine remains a single-GPU engine; this is device selection on a multi-GPU
  host, not tensor split. `--gpu N` and `CUDA_VISIBLE_DEVICES` keep working: the
  selected ordinal is whatever `try_new` resolves.
- `minfer_optin_limit()` stays a process-wide static; every thread now binds the
  same selected device before querying it. A future multi-device process would need
  a per-device cache, which is outside the single-GPU contract.
- No `compute-sanitizer` run was made for this change: it adds no kernel and no new
  launch site, and the existing sanitizer coverage is unchanged. The new binding
  test and the full unpinned/pinned suites are the evidence.
- `#1124` (q4_K/q6_K f32 partial-superblock tail masks) was paused while the user's
  DPO job occupied GB10; its worktree has a draft tail-sibling implementation and is
  resumed after this A2000 round.
