# 213 · #1118 — q80_pad48 / q80_kmajor plane maps follow model release; q80_kmajor gets a shape check

> **Result**: `CudaState::forget_released` now drops `q80_pad48` and `q80_kmajor`
> companion-plane entries when either the raw q8_0 key allocation or the plane
> allocation was released, and `q80_kmajor` now stores `(plane, od, id)` and
> validates the shape in `q80_kmajor_plane` like `q80_pad48_plane`. New device gates
> `cuda::q80_plane_lifecycle_tests` cover immediate release, kmajor shape refusal,
> and same-pointer reloads whose second plane registration was skipped (pad48 by
> the optional-plane budget, kmajor by the #1116 consumer gate). The run with the
> new test module and API plumbing only (no cleanup or shape filter) gives
> **0 passed / 2 failed**; the fix gives **2 passed / 0 failed**, and three
> mutations (no cleanup **0/2**, no shape filter **1/2**, key-only retain **1/2**)
> all fail the intended gate. GB10 full CUDA suite **706 / 0 / 23** engine lib,
> all targets **920 / 0 / 64**; `compute-sanitizer --tool memcheck` on the new
> module is **2 / 0** with **0 errors**; the `q80_kmajor` opt-in path
> (`MINFER_MMQ_Q80_PAD48=0`) passes `cuda_prefill_mmq_parity` **1 / 0**. The GB10
> no-regression fixture `1118-gb10.toml` passes every pre-registered bar and the
> 7B Q8_0 greedy identity is identical; no kernel, default or format changed.
> **Bar** (registered before the run, in `scripts/bench_cells/1118-gb10.toml` on
> 2026-12-27, issue #1118): candidate/baseline >= 0.99 on every cell — **MET**
> (minimum **0.9976×**, 5/5 bars pass, `--strict-bars` exit 0).
> **Commit**: `b4abcb7` (code + tests); docs commit on
> top. **Date**: 2026-12-27. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0,
> driver 580.196.07, Rust 1.100.1). **Base**: `bdbba3d` (master after #1131).
> **Issue**: [#1118](https://github.com/yusiwen/minfer/issues/1118).

## 1. Problem

`CudaState` registers optional weight planes at load time and keys them by the
main weight's device pointer. `q80_p32`, `q80_pad48` and `q80_kmajor` are the Q8_0
families; the prefill planes (`q80_pad48`, `q80_kmajor`) are lookups in
`prefill_mmq.rs` keyed by the raw q8_0 weight pointer. The ownership ledger frees
those allocations with the model registration (`#758`), and `forget_released`
removes the name entries and the q6_K/q4_K/q80_p32/w16 companion maps. But it had
never listed `q80_pad48` or `q80_kmajor`.

That leaves a stale pointer behind in two ways:

- **Same-shape reload with a skipped registration.** Drop model A (raw weight and
  plane allocation released), then load model B: the CUDA allocator commonly returns
  the same raw weight address. If B's plane registration is skipped — optional-plane
  budget (`#1038`, the 12 GB A2000 budget case) or the consumer gate (`#1116`, an
  embedding-only `token_embd`) — the old map entry is still keyed by that raw
  pointer and names A's freed plane. `q80_pad48_plane` validates `(od, id)`, but a
  same-shape reload passes that check and gets the freed plane.
- **Recycled pointer with another shape.** `q80_kmajor` stored only
  `HashMap<usize, usize>` and `q80_kmajor_plane(wptr)` did no shape validation at
  all, so any tensor reusing the address would be served the old plane.

#1116's consumer/type gate changed admission but not this map lifecycle; the gap
was found in its review and filed as #1118.

## 2. Implementation

All changes are host-side; no kernel, layout, format, or default changed.

### 2.1 Release cleanup

`src/cuda/methods/weights.rs::forget_released` now retains the two Q8_0 prefill
maps only while both pointers are live:

```rust
self.q80_kmajor
    .lock()
    .unwrap()
    .retain(|k, v| !ptrs.contains(k) && !ptrs.contains(&v.0));
self.q80_pad48
    .lock()
    .unwrap()
    .retain(|k, v| !ptrs.contains(k) && !ptrs.contains(&v.0));
```

The value check is essential. A reload that reuses the same raw allocation adds a
second owner to the raw buffer but skips the new plane registration. Releasing the
first registration frees only the old plane, so the raw key is still live while the
mapped plane is dead. A key-only filter would keep exactly the stale entry this
fix is about. `release_registration` and `reap_retired` both call `forget_released`,
so immediate release and the deferred capture-retire path are both covered.

### 2.2 `q80_kmajor` shape validation

`src/cuda.rs` changes the field to
`Mutex<HashMap<usize, (usize, usize, usize)>>` (plane, `od`, `id`);
`register_weight_q80_kmajor` stores the tuple, and the one lookup caller
(`src/cuda/methods/prefill_mmq.rs`) now passes `od, id`:

```rust
m.get(&wptr)
    .filter(|(_, pod, pid)| *pod == od && *pid == id)
    .map(|(p, _, _)| *p as *const u8)
```

The issue text says "update its two call sites", but the current tree has a single
`q80_kmajor_plane` lookup call site (`git grep` finds the definition plus that one
caller). All callers were updated. `q80_pad48_plane` already had the same filter.

### 2.3 Tests

New module `src/cuda/q80_plane_lifecycle_tests.rs` (registered in `src/cuda.rs`;
no model file, skip without a CUDA device):

1. `q80_plane_maps_drop_on_model_release_and_kmajor_validates_shape`: registers a
   raw q8_0 weight plus both prefill planes; asserts positive lookups, rejects
   mismatched `od`, mismatched `id`, and swapped `(od, id)` for `q80_kmajor`,
   controls `q80_pad48`'s existing refusal, then drops the registration and
   asserts both maps and all three name entries are gone.
2. `q80_plane_maps_drop_on_a_skipped_reload`: two arms share the raw weight
   pointer through a same-fingerprint second registration.
   - `q80_pad48`: the optional-plane plan is forced to a zero cap, so the second
     pad48 registration is skipped. `weights_bytes()` is asserted unchanged to
     prove the skip. Then A is released while B still owns the raw buffer and the
     lookup must be `None`. A `Drop` guard clears the per-load plan so a panic
     cannot contaminate later direct-registration tests.
   - `q80_kmajor`: the second model registers only the raw weight (the #1116
     consumer-skip shape). Then the first model is released; the lookup by the
     still-live raw pointer must be `None`.

The tests deliberately use the production `begin_model`, `release_registration`,
`begin_optional_plane_plan`, and registration APIs; the budget skip is real (the
log records the skipped `q80_pad48`), not a simulated map edit.

## 3. Verification

### 3.1 Red → green and mutations

The first run had the new API plumbing and tests but deliberately no cleanup/shape
filter: **0 passed / 2 failed** — `q80_kmajor_plane must refuse a mismatched od`
and `releasing A must drop its pad48 map entry even though the raw key is still
live`. With the fix: **2 passed / 0 failed** (0.30 s). Three targeted mutations:

| mutation | result | failing assertion |
|---|---|---|
| remove both `q80_kmajor`/`q80_pad48` retains | 0 / 2 | release lookups (pad48 arm fails first; test 1 also fails on the freed pad48 plane) |
| remove only `q80_kmajor`'s shape filter | 1 / 2 | `q80_kmajor_plane must refuse a mismatched od` |
| keep only the key check (`!ptrs.contains(k)`) | 1 / 2 | `releasing A must drop its pad48 map entry even though the raw key is still live` |

Restoring the fix returns **2 passed / 0 failed**; logs are in `/tmp/1118/`.

### 3.2 Suite and opt-in path

On `dgxspark` (GB10, CUDA 13.0):

- `scripts/cuda_test.sh --no-fail-fast`: engine lib **706 / 0 / 23**, CLI bin
  **168 / 0 / 35**, integration **46 / 0 / 6** — all targets **920 / 0 / 64**
  (the two new tests are the +2 over the 704 / 0 / 23 and 918 / 0 / 64 rows; the
  bin and integration targets are unchanged).
- `compute-sanitizer --tool memcheck` on the new module's test executable:
  **2 passed / 0 failed**, **0 errors**.
- `MINFER_MMQ_Q80_PAD48=0 cargo test --release --features cuda --lib
  cuda_prefill_mmq_parity -- --test-threads=1`: **1 passed / 0 failed** (7.06 s),
  covering the `q80_kmajor` plane path with `q80_pad48` disabled.
- The A2000 row was not re-measured on `nuc11btmi7`; the GB10 run is measured and
  the A2000 ledger row is derived **+2** (708 / 0 / 24, all targets 922 / 0 / 65),
  as noted in both ledgers.

### 3.3 Performance regression fixture

`scripts/bench_cells/1118-gb10.toml` reuses the #1116 model set and protocol
(same session, 3 strict alternating rounds, 3 reps, f16 KV, n_ctx 4096): 7B Q8_0
pp2048 and tg128, Qwen3-0.6B Q8_0 pp2048 and tg128, 7B Q4_K_M pp2048, plus the
7B Q8_0 20-token greedy identity. The pre-registered bar is candidate/baseline
>= 0.99 on every cell.

| cell | baseline median (tok/s) | candidate median (tok/s) | ratio | bar | verdict |
|---|---:|---:|---:|---|---|
| 7B Q8_0 pp2048 | 4,005.8 | 4,013.8 | 1.0020× (+0.20 %) | >= 0.99 | pass |
| 7B Q8_0 tg128 | 31.1 | 31.1 | 0.9994× (−0.06 %) | >= 0.99 | pass |
| 0.6B Q8_0 pp2048 | 27,886.0 | 28,001.9 | 1.0042× (+0.42 %) | >= 0.99 | pass |
| 0.6B Q8_0 tg128 | 283.4 | 283.1 | 0.9992× (−0.08 %) | >= 0.99 | pass |
| 7B Q4_K_M pp2048 | 4,123.5 | 4,113.7 | 0.9976× (−0.24 %) | >= 0.99 | pass |

All five bars pass; the minimum ratio is the 7B Q4_K_M control at **0.9976×**
(−0.24 %), inside the ±1 % noise window, and no cell is separated
(`min(candidate) > max(baseline)` is false everywhere). The 7B Q8_0 20-token
greedy identity is byte-identical across the two binaries
(`a1cacc4ace9fc64e664ba7d1b13b5fa9ac2002c243b157be25f48134252db7a6`, 155 prompt
tokens, exit 0 both arms). Baseline binary `49205c02…` is the `bdbba3d` build;
candidate `8a9b53c4…` is the fix build. Raw artifacts are in
`/tmp/bench-1118/` (`summary.md`, `summary.json`, `rounds.jsonl`, `logs/`,
`identity/`); the regression conclusion is **no measurable performance
impact**.

## 4. Docs and ledgers

- `docs/CUDA-BACKEND-DESIGN.md`: companion-plane cleanup paragraph now states
  that a map entry is dropped on either key or plane release and names the
  `(od, id)` validation; the new map-lifecycle gate is named.
- `docs/TEST-BASELINES.md` + `scripts/test-baselines.toml`: GB10 CUDA-unit row
  measured **706 / 0 / 23** (all targets 920 / 0 / 64); A2000 row derived **+2**
  (708 / 0 / 24; all targets 922 / 0 / 65), not re-measured.
- New record 213, index row and `docs/SUMMARY.md` entry; fixture
  `scripts/bench_cells/1118-gb10.toml`.
- **Code commit**: `b4abcb7`; docs/fixture commit on top.

## 5. Residual risk and follow-ups

- **A2000 not re-run**: the fix is host-side map lifecycle code shared by all
  devices, and the synthetic budget-skip arm forces the same branch a 12 GB load
  hits. The A2000 row is explicitly derived. The user's spark box was idle, so no
  nuc11 run was needed; `#1117` (Turing / `MINFER_MMQ=0` admission) remains a
  separate issue and is not addressed here.
- **Real large-model pointer recycling** is not reproduced directly: the budget
  arm shares the live raw allocation and skips the second plane registration,
  which is the same stale-map condition without relying on allocator address
  reuse. The immediate-release arm also checks lookup by the released pointer.
- **Retained/capture path**: `forget_released` is called from both
  `release_registration` and `reap_retired`; the existing #758 capture gates stay
  green, and the new tests exercise the immediate path.
- **No kernel or layout change**; the single lookup caller was updated and the
  `q80_kmajor` opt-in parity/identity path passes.

<- [212 · #1129 CUDA 12.8 InvalidConfiguration in the #162 gates](./212-issue162-cuda128-error-name.md) ·
[Index](./index.md) · [#1118](https://github.com/yusiwen/minfer/issues/1118)
