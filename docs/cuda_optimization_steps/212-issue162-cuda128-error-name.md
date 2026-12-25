# 212 · #1129 — the #162 launch-failure gates accept CUDA 12.8's `cudaErrorInvalidConfiguration`

> **Result**: the env-gated #162 gates no longer hard-code `cudaErrorInvalidValue` for the
> injected 4096-thread launch failure. CUDA 13.0/GB10 still returns `cudaErrorInvalidValue` (1);
> CUDA 12.8/sm_86 returns `cudaErrorInvalidConfiguration` (9). `issue162_tests.rs::run` and
> `severity.rs` now derive the expected error name from the launch's actual return code and
> accept **exactly** those two names/codes; an unknown code still fails. The site name,
> instantiation fragment, `#162/<site>` tag and no-latch assertions are unchanged.
> On `nuc11btmi7`, `MINFER_TEST_ISSUE162=1` goes from **3 passed / 2 failed** to
> **5 passed / 0 failed**; the default (env-unset) run is 5/0 and `compute-sanitizer` reports
> 5/0 with **0 API errors**. No production code changed.
> **Date**: 2026-12-25. **Box**: `nuc11btmi7` (x86_64, RTX A2000 12GB sm_86, CUDA 12.8.93,
> driver 595.112.07, Rust 1.97.1). **Base**: `e40f573` (master after #1130). **Code**:
> `a33ba1d`. **Issue**: [#1129](https://github.com/yusiwen/minfer/issues/1129).

## 1. Problem

The #162 launch-return gates deliberately inject a real launch failure: when
`MINFER_TEST_ISSUE162=1` names a site, `minfer_launch_block` returns 4096 threads (over the
1024/block device limit), so `<<<>>>` is refused and the kernel never runs. The tests then
assert that each site reports the failure, names its site and kernel instantiation, carries
its `#162/<site>` tag, names the error via `cudaGetErrorName`, and leaves no latch.

The error name was hard-coded in two places as `cudaErrorInvalidValue`:

- `src/cuda/issue162_tests.rs::run` asserted both the message text and
  `minfer_site_fail_code() == 1`;
- `src/cuda/issue162_tests/severity.rs` asserted the sticky message contained
  `cudaErrorInvalidValue`.

On CUDA 13.0/sm_121 (GB10) the 4096-thread launch is rejected with
`cudaErrorInvalidValue (1)`; on CUDA 12.8/sm_86 (A2000) the same injection returns
`cudaErrorInvalidConfiguration (9)`. The launches were refused loudly and named correctly in
both cases, so the A2000 failure was an **error-name expectation**, not a gate defect:

```text
$ MINFER_TEST_ISSUE162=1 cargo test --release --features cuda --lib \
    cuda::issue162_tests -- --test-threads=1
# before, on A2000: 3 passed; 2 failed; 0 ignored
#   severity: "the sticky must name the site and the error: kernel launch add_f32 failed:
#              cudaErrorInvalidConfiguration (9) at site launch:add_f32"
#   sites:    "[launch:gqa_attn_split_batched_kv__partial_map] must name the error with
#              cudaGetErrorName: ... cudaErrorInvalidConfiguration (9) ..."
```

The default suite (`MINFER_TEST_ISSUE162` unset) skips these deliberate-failure tests and was
green; the mismatch was surfaced while validating #1124 on the A2000 host.

## 2. Fix

- `src/cuda/issue162_tests.rs` — add `ERR_INVALID_CONFIGURATION = 9` and
  `expected_injected_launch_error_name(code)`, which maps `1 -> cudaErrorInvalidValue` and
  `9 -> cudaErrorInvalidConfiguration` and returns `None` for anything else. `run()` reads
  `minfer_site_fail_code()` once after the armed call, panics on an unknown code, and
  asserts each report's message contains that exact error name. The old
  `code == ERR_INVALID_VALUE` assertion is replaced by the derived-name check.
- `src/cuda/issue162_tests/severity.rs` — derive the expected name from
  `minfer_site_fail_code()` the same way and assert the sticky message carries it.
- `src/cuda/kernels/guard.cu` — comment only: record that the 4096-thread lever yields
  `cudaErrorInvalidValue` on GB10/CUDA 13.0 and `cudaErrorInvalidConfiguration` on
  A2000/CUDA 12.8, and that the Rust gates accept both exact codes/names.

The gate still requires a real launch rejection, its own site/tag/instantiation, the actual
error name, and no surviving latch; it accepts two exact injected-launch error codes, never
an arbitrary non-zero code. No launcher, guard logic, kernel or default path changed; the
gate stays env-gated, so the default suite and `compute-sanitizer` are unaffected.

## 3. Verification

All device runs on `nuc11btmi7` (RTX A2000 12GB + RTX 2080 Ti, CUDA 12.8.93, Rust 1.97.1),
`CUDA_VISIBLE_DEVICES` unset, on code `a33ba1d` (base `e40f573`):

- **Before** (master + #1124, same A2000): `MINFER_TEST_ISSUE162=1 cargo test --release
  --features cuda --lib cuda::issue162_tests -- --test-threads=1` → **3 passed / 2 failed**
  (the two error-name panics above).
- **After**: same command → **5 passed / 0 failed**.
- **Default (env unset)**: same filter → **5 passed / 0 failed** (the deliberate-failure tests
  skip); full unpinned `scripts/cuda_test.sh --no-fail-fast` → lib **706 / 0 / 24**, CLI bin
  168 / 0 / 35, integration 46 / 0 / 6 — all targets **920 / 0 / 65** (same as before this
  change; no test count moved).
- **Sanitizer**: `compute-sanitizer --tool memcheck` over the env-unset
  `cuda::issue162_tests` run → **5 passed / 0 failed**, **0 API errors** (the gate is
  deliberately off under the sanitizer).
- **Mutation**: disabling the injection lever (`minfer_launch_block` returning the normal
  block) makes the env-gated set **1 passed / 4 failed**; `sites` fails with
  `the injected geometry must return cudaErrorInvalidValue (1) or
  cudaErrorInvalidConfiguration (9) after arming ...; got code 0`, and `severity`/`node`
  fail because no sticky was recorded. Restoring the lever passes **5 / 0**.
- **GB10/CUDA 13.0**: not re-run in this round because the user's GRPO training occupied the
  box. The CUDA 13 path is the existing `cudaErrorInvalidValue (1)` behavior the old
  assertions already required; the new helper still accepts it, and the CUDA 12.8 path is
  the measured one above.

## 4. Scope and follow-ups

- Test/comment-only change: no production CUDA code, launch geometry, error handling, env
  var, default or format changed.
- The A2000 and GB10 CUDA-unit baseline rows do not move (no new tests; the #162 failure
  tests are env-gated and already in the inventory).
- No follow-up: #1129 is closed by this change; the GB10 re-run is a standard
  `MINFER_TEST_ISSUE162=1` pass check for the next free GB10 window.

<- [211 · #1124 f32 K-quant tail masks](./211-kq-f32-tail-masks.md) · [Index](./index.md) · [#1129](https://github.com/yusiwen/minfer/issues/1129)
