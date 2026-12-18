# 189 · #1033 — AVX2 Q8_0 quantizer byte parity: one round-ties-even byte on x86_64

> **Result**: fixed. The A2000/2080 Ti `cuda_q8_0_store_matches_the_cpu_quantizer` failure was
> **not** in the CUDA kernel: `store_kv_q8_0` and the CPU scalar quantizer both compute
> `d = amax/127` then `id = 1/d`, but the x86_64 AVX2 quantizer computed `id = 127/amax`. Those
> differ by one ULP for some block scales. On the fixture's first row, `amax = 2.4752476`,
> `d = 0.0194901396`, `1/d = 51.3079948`, and element 15 is `1.2376238`: scalar/CUDA
> `x * id = 63.499996` rounds (ties-even) to **63**, while AVX2 `127/amax = 51.3079987` gives
> `63.5` and rounds to **64**. That single byte (offset 17 in cell 0) failed the byte-for-byte gate.
> The AVX2 path now computes `id = 1/d` from the same rounded `d` as scalar and CUDA.
>
> - **A2000 (`sm_86`, 12 GB) / 2080 Ti (`sm_75`, 22 GB)**: targeted
>   `cuda_q8_0_store_matches_the_cpu_quantizer` passes on both (pre-fix: both fail at `nkt=64 row
>   0 (cell 0)`); `cuda_prefill_mmq_parity` stays green (full suite).
> - **Suites** (engine lib passed / failed / ignored; all targets in parentheses): A2000
>   **687 / 1 / 23** (901 / 1 / 64; only **#1034**), 2080 Ti **687 / 1 / 23** (901 / 1 / 64; only
>   **#1034**), GB10 **686 / 0 / 22** (900 / 0 / 63). The +2 over the previous 685/2/23 rows is
>   #1033 now passing plus the new x86_64-only AVX2-vs-scalar test; GB10 is unchanged because the
>   x86_64-only test does not compile there and its scalar quantizer already matched CUDA.
> - **x86_64 CI CPU unit row**: 735 → **736** (the new `cfg(all(test, target_arch = "x86_64"))`
>   gate); aarch64 CPU, macOS, GPU and sanitizer rows are unchanged.
> - **#1010 remains open** for #1034 and #1039 at this record's measurement (see the 2026-12-19
>   update below). No CUDA kernel, layout, default, gate or format changed; this is a
>   one-operation numeric-order fix in the x86_64 CPU quantizer.
> **Date**: 2026-12-19. **Boxes**: `nuc11btmi7` (x86_64, 16 cores, 62 GiB RAM; A2000 12 GB + 2080 Ti
> 22 GB; driver 595.112.07; CUDA 12.8.93) and `dgxspark` (aarch64, GB10 sm_121; driver 580.196.07;
> CUDA 13.0.88). **Code**: pre-fix production tree `374ea32`; the PR carries the test and fix
> commits. **Issues**: #1033, #1010.
>
> **Update 2026-12-19 (records 190, 191)**: #1034 is fixed (fused/unfused RoPE FMA contraction)
> and #1039 by record [191](191-legacy-raw-centered-nibbles.md); **all #1010 blockers are closed**.
> Current rows: A2000 **688 / 0 / 23**, 2080 Ti **688 / 0 / 23**, GB10 **686 / 0 / 22**.

## 1. Root cause and first-difference evidence

The gate compares the CUDA `store_kv_q8_0` bytes with `pack_q8_0_cell` / `quantize_row_q8_0_into`
for the same rows. On both nuc11 cards it failed identically at `nkt=64 row 0 (cell 0)`; on GB10
(aarch64) it passed. Adding a diagnostic to the comparison showed one word differs:

```
#1033 DIFF nkt=64 t=0 cell=0 word=4 got=0x1d6e3f11 exp=0x1d6e4011
            got_bytes=[11, 3f, 6e, 1d] exp_bytes=[11, 40, 6e, 1d]
```

Word 4 starts at byte 16, so the differing byte is cell offset **17**: block 0's quant element 15
(offset 2 + 15). Device byte `0x3f` = 63, CPU-expected byte `0x40` = 64. It persists with
`MINFER_NO_AVX2=1` on the command line (see §1.1).

The fixture row (`rows[t*nkt..]` from the test) has block 0 values `amax = 2.4752476` (bits
`0x401e6a75`), `d = amax / 127.0 = 0.0194901396` (`0x3c9fa9c9`), and `x[15] = 1.2376238`. The
two mathematically equivalent scale reciprocals round differently:

| expression | f32 value | bits | `x[15] * id` | `rintf` / `round_ties_even` |
|---|---:|---|---:|---:|
| `1 / d` (scalar CPU + CUDA) | 51.3079948425293 | `0x424d3b63` | 63.499996185302734 | **63** |
| `127 / amax` (old AVX2) | 51.30799865722656 | `0x424d3b64` | 63.5 | **64** |

CUDA `q8_0_quantize_block` (`src/cuda/kernels/kv_store.cu`) computes `d = amax / 127.0f` and
`id = 1.0f / d`, matching CPU `quantize_scalar` (`src/quants/avx2.rs`), and GB10's aarch64 CPU has
no AVX2 so it also uses scalar. Only the x86_64 AVX2 path used `127.0f / ms`, so only x86_64 CUDA
tests with a reproduced tie failed. The scale bytes and all other 31 quants of block 0 match; a
full-row comparison after the fix is exact.

### 1.1 Why `MINFER_NO_AVX2=1` did not explain the failure away

The issue noted the test still failed with `MINFER_NO_AVX2=1`. That env var is read by
`EngineConfig::from_env`, which the CLI installs; a unit test that installs no config gets
`EngineConfig::default()` (`avx2 = true`) from `config::get()`. Running the targeted test with
`MINFER_NO_AVX2=1` still produced the same expected byte `0x40` in the first-difference
diagnostic, confirming the test process stayed on the AVX2 path. The new regression exercises
`quantize_avx2` and `quantize_scalar` directly, so it does not depend on the env/config install.

## 2. What changed

- `src/quants/avx2.rs::quantize_avx2`: compute `d = ms / 127.0f32` (already there) and then
  `id = if d != 0.0 { 1.0f32 / d } else { 0.0f32 }` instead of `127.0f32 / ms`. The zero-block
  guard now keys on `d`, matching `quantize_scalar`'s exact condition. Doc comment records the
  three-way parity contract (scalar / AVX2 / CUDA).
- `src/quants/avx2_correctness.rs`: new x86_64-only gate
  `q8_0_avx2_quantizer_matches_scalar_bitwise` compares AVX2 vs scalar byte-for-byte over the
  #1033 fixture rows plus an LCG sweep, and pins the tie byte to 63.
- `src/cuda/kernels/kv_store.cu`: comment only, documenting that the AVX2 path also uses
  `1/d` so all CPU and CUDA paths agree. No kernel arithmetic, layout, row stride, launch or
  format changed.
- No change to `quantize_scalar`, `quantize_row_q8_0_into`, the CUDA kernel, or aarch64/macOS.

## 3. Verification

### 3.1 Targeted

| check | pre-fix (test-only tree on `374ea32`) | fix tree |
|---|---|---|
| new `q8_0_avx2_quantizer_matches_scalar_bitwise` (x86_64) | **FAIL** — byte 17: `avx=0x40`, `scalar=0x3f` | **PASS** |
| `cuda_q8_0_store_matches_the_cpu_quantizer` A2000 | **FAIL** — `nkt=64 row 0 (cell 0)` | **PASS** |
| `cuda_q8_0_store_matches_the_cpu_quantizer` 2080 Ti | **FAIL** — `nkt=64 row 0 (cell 0)` | **PASS** |
| `cuda_prefill_mmq_parity` A2000 / 2080 Ti | pass | pass (full suite) |
| GB10 `cuda_q8_0_store...` | pass | pass (full suite) |

### 3.2 Suites (final tree, `--no-fail-fast --lib --bins --tests -- --test-threads=1`)

| device | engine lib | all targets | failing tests |
|---|---:|---:|---|
| A2000 `sm_86` | **687 / 1 / 23** | **901 / 1 / 64** | #1034 |
| 2080 Ti `sm_75` | **687 / 1 / 23** | **901 / 1 / 64** | #1034 |
| GB10 `sm_121` | **686 / 0 / 22** | **900 / 0 / 63** | — |

The nuc11 rows gain +2: `#1033` now passes (the previous suite had it as one of two failures) and
the new x86_64-only test passes. GB10 stays 686/0/22. CPU-only x86_64 CI is expected to move
735/0/49 → 736/0/49 from the new test; the live row is checked by `test-linux-cpu`.

### 3.3 Cross-path scope

- The fix changes only `x86_64 + AVX2` activation quantization; A2000 and 2080 Ti suites now
  have one failure left (#1034).
- GB10 and aarch64 scalar behavior is byte-identical before and after (no code path change).
- macOS/Metal is untouched; `quantize_avx2` is `#[cfg(target_arch = "x86_64")]`.
- No buffer layout, scale rounding, or clamp semantics changed; only the order of the reciprocal
  computation, matching the existing scalar/CUDA contract.

## 4. Mutation evidence

- The test-only commit on `374ea32`: the new parity gate fails exactly at byte 17
  (`avx=0x40 scalar=0x3f`), and `cuda_q8_0_store_matches_the_cpu_quantizer` fails on both nuc11
  GPUs at `nkt=64 row 0 (cell 0)`.
- The fix commit: both pass; A2000/2080 Ti full suites retain every other pass and leave only
  #1034.
- The witness assertion (`avx[2 + 15] == 63`) is the tie-specific mutation: reverting `id` to
  `127/ms` makes both the parity comparison and the witness fail.

## 5. Honest scope and follow-ups

- **Not fixed at this record**: #1034 (fixed after this record by
  [190](190-fused-rope-contraction-parity.md)), #1039 (Q4_0 raw-NB greedy). #1010 stays open for
  #1039.
- The change can move an x86_64 CPU activation quant by one step **only** at exact round-ties-even
  boundaries where `127/amax` and `1/(amax/127)` straddle a tie; it now agrees with scalar and
  CUDA, which is the documented contract. No benchmark was taken: this is a one-operation order
  fix in a CPU helper, with no change to the number of operations or memory traffic.
- The new regression is x86_64-only (AVX2) and therefore does not move the GB10 or macOS counts.
- Files: `src/quants/avx2.rs`, `src/quants/avx2_correctness.rs`, `src/cuda/kernels/kv_store.cu`
  (comment), record 189 and the blocker/baseline updates.
- Artifacts: `/home/yusiwen/nuc11-1010/logs/1033-*`; `/tmp/a845/gb10-1033-suite.log`.

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
