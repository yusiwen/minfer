# 202 · #1100 — skip the no-op decode remap: one `cudaMemGetInfo` per node per step

> **Result**: the decode regression found while refreshing the README is a per-step
> `GraphCache::try_reuse` re-map. A hit on the graph that is already current now returns
> without calling `alloc_graph`, which stops `alloc_in_pool` → `memory_budget` →
> `cudaMemGetInfo` from running once per node on every decode step. On GB10, default
> `tg128`: **7B Q4_K_M 47.83 → 53.24 tok/s** (vs llama 46.76 = **1.139×**), **0.5B Q4_K_M
> 227.98 → 339.63**, **7B Q4_0 51.49 → 56.99**, **7B Q8_0 28.32 → 30.08**, **14B Q4_K_M
> 23.39 → 25.48**; `nsys` `cudaMemGetInfo` calls in a 0.5B decode run fall **111,721 → 427**
> (531 ms → 2.5 ms of API time). Prefill also rises slightly (0.5B Q4_K_M pp2048
> 30,364 → 31,284) because `minfer bench` repeats the same graph. No kernel, default,
> gate or format changed.
> **Date**: 2026-12-22. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver
> 580.196.07). **Base**: `e004e97`. **Issue**: [#1100](https://github.com/yusiwen/minfer/issues/1100).
> **Next**: the README refresh (#1099) uses the post-fix numbers in record 203.

## 1. Symptom

The README refresh measured GB10 `pp2048`/`tg128` against llama.cpp `ca3d5a3e1` and found
decode well below the 2026-09 campaign the old README quoted, while prefill matched or
beat it. Building the Sep-14 README binary (`a77fa01`) in the current tree and running it
on the same box, driver and protocol isolated the drop to code:

| decode `tg128`, GB10 f16 KV, n_ctx 4096 | `a77fa01` (built now) | current master `e004e97` |
|---|---:|---:|
| 0.5B Q4_K_M | 352.7 | 228.0 |
| 7B Q4_K_M | 53.79 | 47.83 |
| 7B Q5_K_M | 35.6 | 32.94 |
| 7B Q4_0 | 57.75 | 51.49 |
| 7B Q8_0 | 31.0 | 28.32 |
| 14B Q4_K_M | 25.47 | 23.39 |

Prefill did not regress: 7B Q4_K_M pp2048 was 4,018.8 on `a77fa01` and 4,101.4 on
`e004e97`.

## 2. Root cause

`GraphCache::try_reuse` (`src/graph/cache.rs`) always re-ran the allocator re-map, even
when the requested params already matched `graphs[0]`, the current graph:

```rust
let (_, graph) = self.graphs.remove(pos);
self.alloc.alloc_graph(&graph)?;
```

`alloc_graph` calls `alloc_in_pool` for every node. `alloc_in_pool` checks the E4 budget
through `memory_budget` → `models::device_memory()` → `cudaMemGetInfo`. A decode step
re-maps ~239 allocations, so every token issued ~239 `cudaMemGetInfo` calls (≈4.76 µs
each on GB10). The old Sep-14 binary predates the E4 per-allocation gate, so it had no
such query.

`nsys` on 0.5B Q4_K_M `bench -p 0 -n 8 -r 1 --n-ctx 4096` (2 s default warmup):

| | `a77fa01` | pre-fix `e004e97` | fixed |
|---|---:|---:|---:|
| `cudaMemGetInfo` calls | 1 | 111,721 | 427 |
| `cudaMemGetInfo` time | 20 µs | 531.5 ms (20.4 % of API time) | 2.5 ms (0.1 %) |

With `MINFER_BENCH_WARMUP_MS=0` the pre-fix run drops to 1,156 calls, so the marginal
cost is per decode step (~239 calls/token, ≈1.1 ms/token at 4.76 µs per call on the
0.5B). The per-token drops from the table above are ~1.55 ms (0.5B), ~2.32 ms (7B
Q4_K_M) and ~3.49 ms (14B Q4_K_M); scaling the 0.5B's drop with the layer count
(24 → 28 and 48) gives ~1.8 ms and ~3.1 ms, the same magnitude as the regression.

## 3. Fix

In `GraphCache::try_reuse`, a hit on the current graph (`pos == 0`) is a no-op: MRU
order and the allocator mapping are already correct, so return `Ok(true)` without
re-mapping:

```rust
if pos == 0 {
    // Already current: MRU order and the allocator mapping are unchanged.
    self.reuses += 1;
    return Ok(true);
}
```

A hit on another cached shape still re-maps as before (and a failed switch still fails
the same way). The existing `switching_between_cached_graphs_re_maps_instead_of_rebuilding`
test now also counts actual re-maps through a `#[cfg(any(test, feature = "test-hooks"))]`
`remaps` counter: the four switches re-map four times, and a hit on the current graph
must leave the count at four. Reverting the early return (`if false && pos == 0`) makes
that assertion fail (`left: 5, right: 4`); restoring it passes.

## 4. Measurements

Same protocol as the README refresh (#1099): GB10, default env, f16 key-value (KV),
n_ctx 4096, 3 reps × 5 strict alternating rounds, medians; llama.cpp `ca3d5a3e1` same window.
Fixed binary: `aaff5d26…` (branch `fix/1100-decode-remap` on `e004e97`, Rust 1.97.1,
CUDA 13.0); llama binary `17a3e3ee…`; pre-fix binary `3c8e0066…`. Artifacts:
`/tmp/bench-readme-fix/` (fixture, logs, `summary.json`).

| cell | pre-fix minfer | fixed minfer | old `a77fa01` (1 rep) | llama | fixed / llama |
|---|---:|---:|---:|---:|---:|
| 0.5B Q4_K_M pp2048 | 30,364.4 | **31,284.1** | — | 28,053.6 | 1.115× |
| 7B Q4_K_M pp2048 | 4,101.4 | **4,128.0** | 4,018.8 | 3,455.3 | 1.195× |
| 7B Q5_K_M pp2048 | 3,708.1 | **3,722.4** | — | 3,371.1 | 1.104× |
| 7B Q4_0 pp2048 | 3,989.0 | **4,013.6** | — | 3,802.1 | 1.056× |
| 7B Q8_0 pp2048 | 4,100.6 | **4,118.3** | — | 3,740.4 | 1.101× |
| 14B Q4_K_M pp2048 | 2,049.2 | **2,059.0** | — | 1,706.5 | 1.207× |
| 0.5B Q4_K_M tg128 | 228.0 | **339.6** | 352.7 | 384.4 | 0.884× |
| 7B Q4_K_M tg128 | 47.83 | **53.24** | 53.79 | 46.76 | **1.139×** |
| 7B Q5_K_M tg128 | 32.94 | **35.39** | 35.6 | 40.82 | 0.867× |
| 7B Q4_0 tg128 | 51.49 | **56.99** | 57.75 | 54.39 | 1.048× |
| 7B Q8_0 tg128 | 28.32 | **30.08** | 31.0 | 30.64 | 0.982× |
| 14B Q4_K_M tg128 | 23.39 | **25.48** | 25.47 | 23.92 | 1.065× |

The issue's pre-fix acceptance was 7B Q4_K_M ≥ 53, 0.5B ≥ 340, 7B Q4_0 ≥ 57, 14B ≥ 25.
7B Q4_K_M and 14B pass clearly. 7B Q4_0 is 56.99 (0.02 % under the bar) and 0.5B is
339.6 (0.1 % under, 96 % of `a77fa01`'s 352.7); 7B Q8_0 reads 30.08 tok/s, 6.2 % above
its pre-fix 28.32 and 2.97 % below `a77fa01`'s 31.0. The residual 0.5B gap is not a
per-step query: post-fix `nsys` shows 427 `cudaMemGetInfo` calls for the whole 0.5B run,
not per token. What remains is other post-September work and ambient variation (not
attributed here).

## 5. Verification and scope

- Targeted tests: `cargo test --release --lib graph::cache::tests` → **5 passed, 0 failed**
  (the extended switch test included). No test count changed, and no baseline row was
  edited.
- Mutation: `if false && pos == 0` → the extended switch test fails `remaps` 5 vs 4;
  restored and re-run green.
- `cargo fmt --check` clean.
- No kernel, launch, default env, config, gate, format or cache format changed. Only the
  cache reuse decision and its test/observability counter changed.
- README refresh (#1099, record 203) uses the fixed numbers and adds the SVG summary;
  full CI for this PR is the code gate (test-linux-cpu, build-linux-cuda, feature-matrix,
  build-macos).

[Index](./index.md) · [#1100](https://github.com/yusiwen/minfer/issues/1100) ·
[#1099](https://github.com/yusiwen/minfer/issues/1099)
