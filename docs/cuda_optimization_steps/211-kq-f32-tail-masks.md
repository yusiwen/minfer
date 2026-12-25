# 211 · #1124 — Partial-superblock tail masks for the f32-activation Q4_K / Q6_K matmuls

> **Result**: the three CUDA f32-activation K-quant matmuls no longer read
> activations past a partial `id`. `q4_k_f32_matmul`, `q6_k_f32_matmul` and
> `q6_k_f32_matmul_padded` keep their original full-superblock code paths; the
> launchers branch on `id % 256 != 0` to new `*_tail` sibling kernels that mask
> whole 32-element sub-blocks on the partial last super-block (Q6_K's 16-element
> groups pair into 32-element sub-blocks). The full kernels are left byte-for-byte
> identical in SASS: ptxas reports the same register counts (sm_121 56/64/72;
> sm_86 52/64/64) and the same instruction sequences as the pre-change build.
> New device tests (`kq_tail.rs`) cover ids **192, 224, 288, 1984** for Q4_K and
> Q6_K raw + padded, over exact-size and sentinel-padded activation buffers,
> against an independent f64 reference (plus a full-superblock `id = 256`
> control); graph-dispatch arms cover the below-gate f32 path on shapes where it
> is actually selected (Q4_K below the device-tier floor; Q6_K at `od = 32` with
> `od * id < 100_000`). `compute-sanitizer --tool memcheck` is clean on the new
> tests. On `nuc11btmi7` (A2000) on top of #1128: `kq_tail` 2/0, sanitizer
> 2/0 (0 API errors), combined suite lib **706 / 0 / 24** and all targets
> **920 / 0 / 65**. The GB10 rows are derived `+2` (704 / 0 / 23; all targets
> 918 / 0 / 64) because the box is running a DPO training job. No layout, gate,
> env, default or format change.
> **Date**: 2026-12-25. **Boxes**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0)
> and `nuc11btmi7` (x86_64, RTX A2000 12GB sm_86, CUDA 12.8.93, Rust 1.97.1).
> **Base**: `0fcd8bb` (master after #1127); includes #1128 (`741a00d`,
> per-host-thread CUDA device binding, code `c51ffc8`) as the rebase base.
> **Code**: `84a59f8` on `fix/1124-kq-f32-tail-masks` (code + tests; docs
> commit on top). **Issue**:
> [#1124](https://github.com/yusiwen/minfer/issues/1124).

## 1. Problem and scope

Dispatch accepts `id % 32 == 0` for the K-quant f32 arms, but the three kernels
loop over whole 256-element super-blocks:

- `matmul_f32act.cu::q4_k_f32_matmul` loads all four 64-element chunks of the
  last block (`yb + j * 64`; low/high 32-element halves per `j`).
- `mmvq_q6k.cu::q6_k_f32_matmul` (raw 210-byte layout) and
  `ops_misc.cu::q6_k_f32_matmul_padded` (224-byte-slot layout) load the full
  256-element block (`yb + n * 128 + g * 16`, `ys* + 32/64/96`).

For `id = 192, 224, 288, 1984` the last block is partial: the unmasked kernels
read up to 224 activations past `id` (and, at `nt > 1`, into the next token).
Weights are full-size blocks and stay in-bounds, so only activation reads and
accumulation need masking. Q5_K already had this 32-element mask; Q4_K/Q6_K did
not.

Checked the cached Qwen2.5-0.5B Q4_K_M GGUF: its Q4_K/Q6_K tensors are
`ffn_down` with tensor dims `[4864, 896]` (input `id = 4864`, a multiple of 256;
896 is the output dimension). The benchmark model set therefore does not hit a
partial K-quant f32 super-block today; this is an edge correctness fix, with the
full-superblock path protected for performance.

## 2. Kernel design

### 2.1 Host branch and tail siblings

Each launcher branches once before any launch:

```c
if ((id & 255) != 0) {
    const char* site = "launch:q4_k_f32_matmul__tail";
    const char* kn = "q4_k_f32_matmul_tail";
    minfer_launch_prelude(site, kn);
    q4_k_f32_matmul_tail<<<grid, minfer_launch_block(site, block), 0, stream>>>(...);
    minfer_launch_ok(site, kn);
    return;
}
// original full-superblock launch unchanged
```

The three new tail kernels are appended after the existing kernels:
`q4_k_f32_matmul_tail`, `q6_k_f32_matmul_tail`,
`q6_k_f32_matmul_padded_tail`. Forward declarations sit immediately before the
launchers; the pre-existing kernel definitions and full-superblock launch lines
are untouched (the diff is purely additive besides the launcher branch). All
kernel math, mapping and grid geometry for full super-blocks remain the original
code, so `id % 256 == 0` never enters a tail kernel.

The new launch sites are covered by the #162 audit and device driver:

- `tests/fixtures/cuda_launch_sites.tsv` regenerated (182 → 185 `<<<` sites).
- `src/cuda/issue162_tests/sites.rs`: the full-site arms now call with `id = 256`
  (multiple of 256), and new arms call with `id = 192` for the three tail sites
  (`launch:q4_k_f32_matmul__tail`, `launch:q6_k_f32_matmul__tail`,
  `launch:q6_k_f32_matmul_padded__tail`).

### 2.2 Mask rule (32-element sub-blocks)

For the last super-block `ib = nbe - 1` the valid sub-block count is

```c
valid = (id - ib * 256 + 31) / 32   // 1..7; dispatch guarantees id % 32 == 0
```

Earlier blocks use `valid = 8`. The formula is exact for every `id % 32 == 0`
(the `+ 31` makes it the ceiling for the general case; no partial 32-element
sub-block is ever half-read).

- **Q4_K (`q4_k_f32_matmul_tail`)**: `j` in `0..4` owns the low nibble half
  (sub-block `2*j`, elements `64j..64j+31`) and the high nibble half
  (sub-block `2*j+1`, elements `64j+32..64j+63`). The loop skips `2*j >= valid`
  and only loads the high half when `2*j + 1 < valid`; the low half is always
  valid when its `j` is visited. Full 32-element sub-blocks keep the float4
  activation loads and the original accumulation expression.
- **Q6_K (`q6_k_f32_matmul_tail` and `q6_k_f32_matmul_padded_tail`)**: each
  `(n, g, term)` activation group corresponds to sub-block `n*4 + term`
  (`n` = 128-element chunk, `term` = 32-element term `ys{0..3}`). The tail
  kernels compute `t0..t3 = (n*4 + term) < valid` and load each `float4` only
  when its term is valid, so invalid terms contribute zero (weights/scales are
  read from the full in-bounds block and multiplied by the zeroed values).
  Raw and padded share this mapping; the padded variant keeps its 224-byte block
  stride and `uint4` weight loads.

### 2.3 Full-superblock codegen and bandwidth

The full kernels were compiled with the same flags as `build.rs` and compared
against the base tree (`0fcd8bb`). `cuobjdump -sass` instruction streams are
identical for all three full kernels on both targets:

| kernel (full) | sm_121 base | sm_121 new | sm_86 base | sm_86 new |
|---|---:|---:|---:|---:|
| `q4_k_f32_matmul` | 56 regs, 3360 insns | 56 regs, 3360 insns | 52 regs, 3344 insns | 52 regs, 3344 insns |
| `q6_k_f32_matmul` | 64 regs, 3888 insns | 64 regs, 3888 insns | 64 regs, 4048 insns | 64 regs, 4048 insns |
| `q6_k_f32_matmul_padded` | 72 regs, 3920 insns | 72 regs, 3920 insns | 64 regs, 4096 insns | 64 regs, 4096 insns |

Tail siblings: `q4_k_f32_matmul_tail` 56 regs sm_121 / 64 sm_86;
`q6_k_f32_matmul_tail` 70 / 64; `q6_k_f32_matmul_padded_tail` 72 / 72; no stack
frames. The full kernels' launch sites, grid and block shape are unchanged.

An initial single-kernel runtime-mask variant was rejected before landing: on
sm_121 it raised `q4_k_f32_matmul` from 56 registers/no stack to 59 registers +
16 B stack and changed its SASS, which would risk the full-superblock
occupancy/bandwidth that the acceptance requires unchanged. Branching to
sibling kernels keeps the fast path bit-identical in codegen.

## 3. Tests and verification

### 3.1 New device tests

`src/graph/cuda_backend/tests/kq_tail.rs` (declared `mod kq_tail;` in
`src/graph/cuda_backend/tests.rs`):

1. `cuda_kq_f32_tail_masks_match_f64_reference` — direct launcher calls for
   Q4_K raw, Q6_K raw and Q6_K padded at ids `192, 224, 288, 1984` plus the
   full-superblock control `id = 256`; `od = 8`; `nt = 1` and `nt = 3`. Each
   case runs twice:
   - **exact-size activation buffer** (`id * nt * 4` bytes; what
     `compute-sanitizer --tool memcheck` checks for out-of-bounds reads);
   - **sentinel-padded buffer** (`+32` elements of alternating `±1234.5` past
     the valid activations; an unmasked read produces a value far outside
     tolerance and also exposes cross-token reads at `nt > 1`).
   The reference is an independent f64 accumulation over dequantized weights
   (`dequant_q4k` / `dequant_q6k` in `mmvq_gate.rs`, reusing its generators and
   Q8 reference helpers which are now `pub(super)`). Tolerance: `TAIL_TOL`
   relative max error.
2. `cuda_kq_f32_tail_graph_dispatch_below_gate` — graph dispatch through the
   real backend:
   - Q4_K `nt = 1` at ids `192, 224, 288, 1984` where `id <
     q4k_decode_min_id()`: GB10 floor 256 → 192/224 run; A2000/other tiers floor
     2048 → all four run. Shapes at/above the floor are reported and skipped.
   - Q6_K raw + padded at `od = 32`, all four ids: `od * id` is 6144..63488
     `< 100_000`, so the f32 arm is selected on every tier.
   Each arm asserts closeness to the f32 reference and prints the q8-reference
   separation (`rel_errors`); a selection of the q8-activation arm is therefore
   visible in the log/fails the f32 tolerance.

### 3.2 Commands and results

The GB10 host was running the user's DPO training job throughout this
verification, so no build, test or sanitizer run was performed there; the
measured run is on `nuc11btmi7` (A2000, CUDA 12.8.93, Rust 1.97.1) on top of
#1128 (`741a00d`):

- `graph::cuda_backend::tests::kq_tail`: **2 passed / 0 failed**. Direct cases
  worst relative error **1.818e-7** against the f64 reference; graph arms for
  Q4_K ids 192/224/288/1984 (A2000 floor 2048, so all four take the f32 arm) and
  Q6_K raw + padded all pass (f32 error ~1e-7; q8-reference separation
  1.6e-4..4.5e-3).
- `compute-sanitizer --tool memcheck` on `kq_tail`: **2 passed / 0 failed**,
  **0 API errors** (exact-size activation buffers exercise the no-OOB claim).
- Combined `scripts/cuda_test.sh --no-fail-fast` unpinned on A2000: engine lib
  **706 / 0 / 24**, CLI bin 168 / 0 / 35, integration 46 / 0 / 6 — all targets
  **920 / 0 / 65**.
- GB10 rows in the ledgers are derived `+2` from #1128's 702 / 0 / 23 row and
  its all-targets 916 / 0 / 64 (704 / 0 / 23; 918 / 0 / 64), not re-measured
  while the DPO job owns the device.
- `MINFER_TEST_ISSUE162=1` on A2000 is **not claimed green**: it fails on the
  existing `add_f32`/`gqa` sites because CUDA 12.8 returns
  `cudaErrorInvalidConfiguration` where the test asserts
  `cudaErrorInvalidValue`; filed as pre-existing
  [#1129](https://github.com/yusiwen/minfer/issues/1129). The static launch
  audit and fixture check pass with **185 sites**; the new tail driver arms are
  present in `src/cuda/issue162_tests/sites.rs`, but the env-gated device gate
  was not run to completion on A2000 and was not run on GB10.

**Mutation.** Setting the Q4_K tail kernel's `valid` to `8` (i.e. unmasking the
partial last super-block) on A2000 fails
`cuda_kq_f32_tail_masks_match_f64_reference` at
`q4_K raw id=192 nt=1 acts=exact`: `max_abs=8.938e2 rel=2.695e-1`
(`FAILED. 1 passed; 1 failed`); restoring the mask passes `2 passed / 0 failed`.
The direct exact/sentinel arms are the mask gate; the graph-dispatch arm checks
which kernel arm is selected and its output against the f32 reference.

## 4. Docs and ledgers

- Rebased onto `origin/fix/1125-1126-cuda-thread-device` (`741a00d`), which
  lands #1128 on master; #1128's record 210 is kept unchanged and this record is
  **211**.
- `docs/TEST-BASELINES.md` + `scripts/test-baselines.toml`: GB10 CUDA-unit
  row 702 → **704** passed (derived +2; all targets 916 → **918 / 0 / 64**);
  A2000 CUDA-unit row 704 → **706** passed and all targets 918 → **920 / 0 / 65**
  (measured on `nuc11btmi7`), with the A2000 `kq_tail` / sanitizer / suite /
  #1129 evidence in both ledgers.
- Record `211`, `docs/cuda_optimization_steps/index.md` and `docs/SUMMARY.md`
  updated; shifted kernel line anchors in
  `docs/LLAMA-CPP-MMQ-ANALYSIS.md`, `docs/cuda_tutorial/03-kernels-elementwise.md`
  and `docs/cuda_tutorial/04-kernels-matmul.md` re-pointed, and launch-site
  fixture + #162 driver regenerated (182 → 185 sites).
- **Code commit**: `84a59f8` (kernel, test, fixture and #162 driver changes);
  **docs commit**: this record/ledger/pin commit on the rebased branch.

## 5. Residual risk and follow-ups

- `id % 32 != 0` remains unsupported by design (the dispatch guard is unchanged);
  the tail kernels assume the 32-element sub-block granularity. No new gate.
- Full-superblock codegen is identical and source-identical, so no full-shape
  performance change is expected; no real-model benchmark was run for this fix
  (the tail path is not hit by any current benchmark K-quant shape).
- A2000 was validated by the lead on `nuc11btmi7` on top of #1128 (see §3.2);
  GB10 was not re-run because the DPO job owns the device, so its ledger rows
  are derived `+2`. The direct/graph tests are device-agnostic and cover the
  A2000-floor Q4_K ids 192/224/288/1984 as well as GB10's below-floor 192/224.
- `MINFER_TEST_ISSUE162=1` on A2000 fails on pre-existing `add_f32`/`gqa` sites
  (`#1129`); the new tail site arms are covered by the static audit/fixture and
  the union driver code, not by a green A2000 issue162 run.
- No new env, config, layout, plane or dispatch gate; the only new objects are
  the three tail kernels, forward declarations, three launch sites, their #162
  driver arms and the regenerated launch-site fixture.

<- [210 · #1125/#1126 A2000 per-host-thread CUDA device binding](./210-a2000-multigpu-thread-device.md) ·
[Index](./index.md) · [#1124](https://github.com/yusiwen/minfer/issues/1124) ·
[#1129](https://github.com/yusiwen/minfer/issues/1129)
