# 244 · #1225 — Q8_0 fused concat decode weights get the p32 split plane

> **Result**: Qwen3-8B Q8_0 `tg128` **28.90 → 29.37 tok/s = 1.0163× baseline / 1.0128× llama**
> (29.00, `ca3d5a3e1`), flipping the README's only behind decode row to ahead. The 36
> `blk.{i}.attn_qkv` and 36 `blk.{i}.ffn_gu` Q8_0 concat weights (4.53 B of the 7.57 B streamed
> parameters, 60 %) had no `q80_p32` decode plane: `register_cuda_concat_weight` gave planes only
> to Q6_K and Q4_K, while the 180 shadowed source tensors still built their p32 planes (253 p32
> planes admitted in all, only 73 of them read). The concat now gets the p32 pair and the
> shadowed source planes are skipped: **p32 planes 253 → 145**
> (admitted plane bytes **19,393,249,280 B** unchanged), pad48 253, zero skips; `nsys` raw q8_0
> **72 → 0** launches/token and p32 **73 → 145**, q8 family **34.10 → 33.59 ms/token**, total kernel
> **34.75 → 34.23 ms/token**; identity identical (134 prompt tokens, 20 greedy tokens); no arithmetic
> change (the p32 pair is a layout sibling, byte-equal to the raw block).
> **Bar**: issue [#1225](https://github.com/yusiwen/minfer/issues/1225) (2026-12-30, before any
> candidate run): primary Qwen3-8B Q8_0 `tg128` candidate/baseline **≥ 1.01** and candidate/llama
> **≥ 1.00**; controls (8B Q4_K_M, 8B Q8_0 `pp2048`, 4B/7B/0.6B Q8_0) candidate/baseline **≥ 0.995**;
> identity and nsys census; zero plane skips; p32 253 → 145 with the same plane bytes. Verdict:
> **7/7 bars MET**, primary 1.0163× / 1.0128×, controls 0.9980–1.0007×, identity identical, nsys
> `expect=PASS` both cases, zero skips.
> **Commit**: PR [#1226](https://github.com/yusiwen/minfer/pull/1226) merged as `d8ac92ac` (rebase):
> code + tests `308e2092`, bench fixture `ce82c711` + identity correction `fd880ba8`, docs
> `d8ac92ac` (record `e82dc2b2`, anchors `1b83b449`, repin `da2ede26`, wording `d8ac92ac`); the
> Repoint-pins bot repointed the Metal walkthrough pin at `f8a2e264`. **ADR**: none — a registration/shadow-rule fix for
> an existing optional weight plane; no format, op, kernel arithmetic, default or gate change.
> **Date**: 2026-12-31. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver 580.196.11).
> **llama.cpp**: `ca3d5a3e1` (binary `ba18aeb9…`). **Issue**:
> [#1225](https://github.com/yusiwen/minfer/issues/1225).

## 1. Background — the one README decode row behind llama.cpp

The record-234 README window left exactly one decode cell behind: **Qwen3-8B Q8_0 28.9 tok/s vs
llama.cpp 29.0 (`0.994×`)**. Its prefill was ahead (3,569 = 1.036×) and every other decode row was
at or above parity. The row is not a kernel-geometry outlier: a profile of the same binary shows
`q8_0_q8_mmvq` + `q8_0_p32_q8_mmvq` at **98.1 % of the 34-forward kernel time**. It also streams
7.57 B of parameters per token (~8.0 GB/token), so at 29 tok/s the row sits at the same memory
roofline as llama.cpp. The gap had to be in which Q8_0 kernel the bytes went through.

Qwen3's decode graph does not read the source QKV / FFN tensors. `FusedQkvNorm` reads one concat
copy (`blk.{i}.attn_qkv` = wq|wk|wv) and `FusedFFN` reads one concat copy (`blk.{i}.ffn_gu` =
gate|up); both are built by the loaders and registered through `register_cuda_concat_weight`.
That function special-cased Q6_K (padded repack) and Q4_K (`q4k_dpl`), but for Q8_0 it registered
the raw 34-byte-block copy only. The source tensors still went through
`register_weight_q80_p32` (id ≥ 2048), so the model paid for **253** p32 planes, 180 of them on
the shadowed QKV/FFN sources, while the decode graph's own matmul weights had none. `q80_p32_planes(wptr)` is keyed by the matmul weight's device
pointer, so the concat matmul did not find a plane and fell back to the raw kernel.

The issue was isolated from the other Q8_0 rows by arithmetic:

- 7B Q8_0's `n_ff = 18944` exceeds the FFN fusion gate (`nf <= 16384`), so only its QKV concat is
  raw (~11 % of the row's bytes);
- the 0.6B width is below the p32 emission floor (`id = 1024`), so it never had p32 planes;
- 4B Q8_0 has the same 60 % share, but its decode was already ahead and the exploratory window
  showed no measurable gain.

Only 8B Q8_0 combined a large FFN concat with a roofline-bound stream.

## 2. Principle — a decode plane belongs to the tensor the decode graph reads

A Q8_0 block is 34 bytes: an f16 scale `d` and 32 int8 payload bytes. The Q8_0 MMVQ kernel uses one
output row per 256-thread block and round-robins the row's 32-element units over the lanes. The raw
plane reads each block's payload through two 2-byte halves per 32-bit word; the **p32 split plane**
stores the same 32 payload bytes in a dense `uint4`-addressable plane and the 2-byte `d` in a
separate dense plane (`q80_p32_planes` returns `(pp, pd)`). The arithmetic, the `dp4a` order and the
block reduction are unchanged: record 104's kernel is byte-equal to the raw kernel. Only the
load pattern changes. The concat weight's rows are the exact byte-level concatenation of the source
rows, so the raw concat buffer is a legal input to `register_weight_q80_p32`; there is no new
layout to build.

The plane count is a memory accounting identity, not a new allocation. Before: 253 source p32
planes, of which the 180 QKV/FFN sources (108 QKV + 72 FFN) were shadowed by the concat and never
read. After: the same 180 sources skip their planes and the 72 concat weights take 72 planes whose
aggregate rows are the sum of the sources. The total Q8_0 plane bytes are therefore unchanged;
`used_bytes` in the load report is identical (19,393,249,280 B), and the README's
`Weights+planes` row stays at 30.65 GiB. `q80_pad48` is a prefill plane and stays on the source
tensors (prefill never reads the concat copies), so the prefill control is unaffected.

## 3. Implementation

### 3.1 One shadow rule, two decode planes

The Q4_K dense split-plane already had a shadow rule (`q4k_dpl_shadowed_names`, #1151): a source
whose `nt == 1` decode matmul is served by a concat gets no dense plane, because the concat owns
that matmul. The Q8_0 p32 plane needed the same rule. Rather than copy it, the loaders now build
one shadow set from a shared helper whose eligibility predicate is the plane's own admission floor:
`Q4_K && id % 256 == 0` for `q4k_dpl`, `Q8_0 && id >= 2048 && id % 32 == 0` for `q80_p32`.

```rust
// src/models/weight_reg.rs — shared concat-shadow rule (#1151/#1225)
fn concat_shadowed_names(
    tensor_map: &std::collections::HashMap<String, (usize, &crate::gguf::GgufTensorInfo)>,
    n_layer: usize,
    plan: crate::graph::offload::OffloadPlan,
    fuse_qkv: bool,
    fuse_ffn: bool,
    eligible: impl Fn(&crate::gguf::GgufTensorInfo) -> bool,
) -> std::collections::HashSet<String> {
    // ... same q/k/v and gate/up checks as the loaders' concat creation ...
    // id == k_id == v_id, gate_id == up_id, FFN g_od <= 16384
}
```

The wrappers are two lines each (`q4k_dpl_shadowed_names`, `q80_p32_shadowed_names`); the loaders
compute the Q4_K set and `extend` it with the Q8_0 set, then pass `!decode_plane_shadowed.contains`
through the existing `decode_plane_consumer` flag:

```rust
// src/models/qwen3/loader.rs (qwen2 mirrors it)
let mut decode_plane_shadowed = crate::models::weight_reg::q4k_dpl_shadowed_names(
    &tensor_map, hparams.n_layer as usize, plan,
    crate::config::get().fuse_qkv, crate::config::get().fuse_ffn,
);
decode_plane_shadowed.extend(crate::models::weight_reg::q80_p32_shadowed_names(
    &tensor_map, hparams.n_layer as usize, plan,
    crate::config::get().fuse_qkv, crate::config::get().fuse_ffn,
));
```

### 3.2 The concat weight takes its own p32 pair

`register_cuda_concat_weight` is the one place a fused concat is registered, so it is the one place
the concat's decode plane belongs:

```rust
// src/models/weight_reg.rs — register_cuda_concat_weight (#1151/#1225)
cuda.register_weight(name, data);
if ttype == TensorType::Q4_K {
    cuda.register_weight_q4k_dpl(name, data, od, id);
}
if ttype == TensorType::Q8_0 {
    cuda.register_weight_q80_p32(name, data, od, id);
}
```

The source's own p32 registration is now gated by the same consumer flag:

```rust
// src/models/weight_reg.rs — register_cuda_weight
if q80_planes && decode_plane_consumer {
    cuda.register_weight_q80_p32(reg_name, data, od, id);
}
```

`q80_pad48`/`q80_kmajor` stay outside that gate: they are read by the MMQ prefill path, which uses
the source tensors. `MINFER_NO_FUSE_QKV=1` / `MINFER_NO_FUSE_FFN=1` remove the concat from the
shadow set (the loader passes the same flags), so the unfused A/B control still builds the source
planes it reads.

### 3.3 Pitfalls

- **The shadow set must be the plane's own eligibility set.** The p32 registration gate is
  `id >= 2048 && id % 32 == 0`, the Q4_K dense gate is `id % 256 == 0`; a shared rule without the
  per-plane predicate would drop the plane for a small-id Q8_0 tensor that had none, or miss a
  large-id Q4_K tensor. The wrappers carry those predicates; the unit test pins both floors.
- **The concat copy is not a GGUF tensor.** The plane map is keyed by device pointer, and the
  concat's raw registration happens just before the plane call in `register_cuda_concat_weight`.
  The plane is built from the concat bytes, not from the source tensor's content; that is why the
  FFN/QKV source planes can be skipped without touching the concat plane.
- **Prefill is a different consumer.** The source tensors' `q80_pad48` planes remain; the prefill
  control in §4 measures the source path.
- **Memory is neutral only if the shadow set is applied.** Registering the concat p32 without
  skipping the source would add 4.59 GiB of planes and trip the optional-plane budget on the
  longer rows; the A/B includes zero-skip checks for every cell.

## 4. Verification

### 4.1 Formal GB10 window

Fixture [`scripts/bench_cells/1225-q80-concat-p32-gb10.toml`](../../scripts/bench_cells/1225-q80-concat-p32-gb10.toml),
protocol unchanged: GB10, f16 KV, `n_ctx = 4096`, `tg128` from an empty KV context, 3 reps × 5
strict alternating rounds, page cache evicted before the window. Baseline = master `bf3fa27f`
(binary `/tmp/minfer-base-bf3fa27f`, sha256 `07094b23…`), candidate = this branch (binary
`387520ce…`), same-window llama.cpp `ca3d5a3e1` (`ba18aeb9…`). Every cell reports **zero**
optional-plane skips.

| cell | baseline tok/s | candidate tok/s | candidate/baseline | llama tok/s | candidate/llama | bar |
|---|---:|---:|---:|---:|---:|---|
| **Qwen3-8B Q8_0** `tg128` (primary) | 28.90 | **29.37** | **1.0163×** | 29.00 | **1.0128×** | ≥1.01 / ≥1.00 **PASS** |
| Qwen3-8B Q4_K_M `tg128` | 51.55 | 51.56 | 1.0002× | — | — | ≥0.995 **PASS** |
| Qwen3-8B Q8_0 `pp2048` | 3,579.0 | 3,571.7 | 0.9980× | — | — | ≥0.995 **PASS** |
| Qwen3-4B Q8_0 `tg128` | 55.45 | 55.49 | 1.0007× | — | — | ≥0.995 **PASS** |
| Qwen2.5-7B Q8_0 `tg128` | 30.89 | 30.83 | 0.9981× | — | — | ≥0.995 **PASS** |
| Qwen3-0.6B Q8_0 `tg128` | 304.31 | 304.36 | 1.0002× | — | — | ≥0.995 **PASS** |

The primary's per-round candidate range is 29.27–29.41 vs baseline 28.76–28.96: the two arms
separate (min(candidate) > max(baseline)). The controls sit in their measurement noise, as expected
for a plane swap that changes no arithmetic. The 4B/7B/0.6B cells show no measurable gain, which is
why the row was the only visible target.

Memory: every cell reports `skipped = 0`. Qwen3-8B Q8_0 admits 506 planes on the baseline
(253 `q80_p32` + 253 `q80_pad48`) and 398 on the candidate (145 p32 + 253 pad48). The load's
`used_bytes` is identical at **19,393,249,280 B** (and `raw_bytes` 13,516,525,568 B both arms), so
the README `Weights+planes` cell is unchanged at 30.65 GiB.

### 4.2 nsys census

`--cuda-graph-trace=node`, `bench -p 0 -n 16 -r 1`, `MINFER_BENCH_WARMUP_MS=0`, 34 forwards, both
binaries pinned (fixture `[[nsys]]` cases):

| family | baseline launches | candidate launches |
|---|---:|---:|
| `q8_0_q8_mmvq` (raw) | 2,448 (72/token) | **0** |
| `q8_0_p32_q8_mmvq` | 2,482 (73/token) | **4,930 (145/token)** |
| total kernel launches | 12,478 | 12,478 |

The total is unchanged; the raw family disappeared and the p32 family took its launches. Kernel
time over the same 34 forwards: q8 raw + p32 **34.10 → 33.59 ms/token**, all kernels
**34.75 → 34.23 ms/token** (−1.50 %), matching the wall-clock primary. Both `expect` sets pass.

### 4.3 Identity

Qwen3-8B Q8_0, `tests/fixtures/bench/identity-134.txt`, 20 greedy tokens, seed 42: baseline and
candidate both produce output sha256
`72f2d28b62ed5c28a7bc71507b174da12fcaab98d4f3fff8eaddb40129b99393` (134 prompt tokens; the
summary reported the same hash for both arms). The fixture initially copied the 7B fixture's
`expected_prompt_tokens = 155`, which the Qwen3-8B tokenizer reads as 134 tokens; the harness
recorded that metadata error while the two arms were identical. The expectation was corrected to
134 and the identity case re-run cleanly in `~/.cache/minfer/1225/identity-clean/` (`identical: True`,
no errors, same output hash).

### 4.4 Tests, mutations and suites

- **New unit test** `models::weight_reg::tests::q80_p32_skips_tensors_shadowed_by_a_fused_concat`:
  1/0, pins the Q8_0 shadow set (both fusions, the `id >= 2048` floor, mixed QKV, `nf > 16384`,
  off-device layers).
- **New CUDA tests** `cuda::q80_plane_lifecycle_tests::q80_concat_weights_get_the_p32_plane_not_the_shadowed_source`
  (1/0) and `cuda::d35_probe_tests::cuda_q8_0_p32_is_bitwise_equal_to_raw` (1/0, id 4096/12288
  byte equality of the p32 and raw kernels).
- **Mutation M1** (removed the `register_weight_q80_p32` call from `register_cuda_concat_weight`): `q80_concat_weights_get_the_p32_plane_not_the_shadowed_source` **FAILED 0/1** at the concat p32 assertion (`src/cuda/q80_plane_lifecycle_tests.rs:474`); source restored and the `q80` filter re-run green (25/0/1).
- **Mutation M2** (replaced the Q8_0 shadow predicate with `|_info| false` (the wrapper then shadows nothing)): `q80_p32_skips_tensors_shadowed_by_a_fused_concat` **FAILED 0/1** at the shadow-set assertion (`src/models/weight_reg/tests.rs:464`); source restored and the `q80` filter re-run green (25/0/1); logs `~/.cache/minfer/1225/logs/{mut1,mut2,mut-restore}.log`.
- **GB10 CUDA suite** (`scripts/cuda_test.sh --no-fail-fast`): engine lib **754 / 0 / 23**, all targets **968 / 0 / 64** (CLI bin 168/0/35, integration 46/0/6 unchanged; +3 tests), exit 0.
- **CPU suite** (`cargo test --release`): **744 passed / 0 failed / 49 ignored** unit (lib 576 + CLI bin 168) + **46 / 0 / 6** integration, exit 0.
- **Real-model gates** (`FEATURES=cuda PARALLEL=0 scripts/real_model_gates.sh`):
  **35 / 0** on the default 0.5B config and **35 / 0** with the Qwen3-0.6B Q8_0 override (logs `/tmp/rmg-default-1225.log`, `/tmp/rmg-qwen3-1225.log`).
- **A2000**: no A2000 is reachable from this host; the new tests are platform-neutral/device-gated
  and the A2000 row is **derived +3** (engine lib 753/0/24 -> **756 / 0 / 24**, all targets 967/0/65 -> **970 / 0 / 65**) from the GB10 run, not re-measured.
- Formatting: `cargo fmt --all -- --check` clean; `rustfmt` 1.100.1.

## 5. Results and README refresh

The README row moves from **28.9 tok/s / 0.994× (llama 29.0)** to **29.4 tok/s / 1.013× (llama
29.0)**; the same-window primary median is 29.37 vs 28.999 = 1.0128×. The prefill column,
`Weights+planes` (30.65 GiB) and the other eleven rows are untouched. The figure's Qwen3-8B Q8_0
decode marker moves from 0.994× to 1.013× (aria-label and footer updated); the README decode range
becomes **1.007–1.165×** (all twelve rows at or above parity), and the prose no longer names a
behind decode row.

## 6. Lessons

1. **Register a decode plane on the tensor the decode graph's matmul pointer names.** The concat
   weight, not the source tensor, is the matmul operand; a plane that exists only for the source is
   dead weight and a kernel-class regression at the same time.
2. **A shadow rule must be updated when a new plane class lands.** The Q4_K rule landed with #1151;
   the Q8_0 p32 plane predated the concat fusion, so its shadow gap survived unnoticed for two
   months.
3. **Account for the share before chasing a kernel.** 60 % of the 8B Q8_0 stream on the raw kernel
   was the whole row; the 4B/7B/0.6B controls showed no gain, which confirmed the target rather
   than a broad kernel change.
4. **On the roofline, a 1.5 % stream change is the result.** Both engines are ~95 % of the measured
   streaming ceiling at this width; further gains would need a different load geometry, not a new
   fusion.
