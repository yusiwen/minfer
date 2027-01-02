# 231 · #1115 — MXFP4/NVFP4 GGUF type sizes match llama.cpp's block layout

> **Result**: `src/gguf.rs` carried `MXFP4 (39) => type_size 72 / blck_size 32` and `NVFP4 (40) =>
> 80 / 32`, values from the initial port that match neither llama.cpp's block structs nor its
> `ggml_type_traits`. Corrected to the llama.cpp layout: **MXFP4 = 17 B per 32 elements**
> (`block_mxfp4`: 1 B E8M0 scale + 16 B packed E2M1, QK_MXFP4 = 32) and **NVFP4 = 36 B per 64
> elements** (`block_nvfp4`: 4 B UE4M3 scales + 32 B packed E2M1, QK_NVFP4 = 64). Three new
> platform-neutral unit tests pin the rows and the arithmetic: the layout table (both new rows plus
> the whole supported set, none of which moved), a synthetic two-tensor GGUF whose MXFP4 `[64, 4]`
> (136 B; `nb[0]=17`, `nb[1]=34`) and NVFP4 `[128, 2]` (144 B; `nb[0]=36`, `nb[1]=72`) tensors now
> parse with their true byte spans in a 512-byte data section — the old 72/80 sizes demanded 576 B
> and 640 B and refused it — and a truncated MXFP4 tensor refused **by name** with its true
> `0..136` span. Restoring the old sizes fails all three tests (`0 passed; 3 failed`). **No
> execution support was added or claimed**: MXFP4/NVFP4 remain Not Yet Supported
> (`docs/SUPPORT-MATRIX.md §Not Yet Supported`); a valid tensor now has a correct index span and a
> truncated one is refused by name instead of being mis-sized. Suites: GB10 CPU unit
> **743 / 0 / 49** (+3; integration 46 / 0 / 6; 791 / 0 / 55 in all); GB10 CUDA **735 / 0 / 23**
> engine lib (**949 / 0 / 64** all targets); A2000 (nuc11) **737 / 0 / 24** (**951 / 0 / 65**).
> **Commit**: PR [#1180](https://github.com/yusiwen/minfer/pull/1180) merged as `18623751` (rebase):
> code + tests `ad20b0b4`, docs `18623751`. **ADR**: none — the GGUF type table
> already mirrors `ggml-common.h` as a metadata contract; these two rows were wrong, and no
> supported type, runtime path, format or default changes. **Date**: 2026-12-29. **Box**:
> `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver 580.196.11) and `nuc11btmi7` (x86_64, RTX
> A2000 12 GB sm_86, CUDA 12.8.93, driver 595.112.13). **Issue**:
> [#1115](https://github.com/yusiwen/minfer/issues/1115) (filed from the Blackwell FP4/FP6
> evaluation; model search comment 2026-12-22 found no official small Qwen MXFP4/NVFP4 GGUF, so
> the fix is metadata + synthetic-index arithmetic, not a real-model run).

## 1. Background — a block layout is a contract even for an unsupported type

The GGUF parser computes every tensor's byte span from two table rows:
`GgmlType::type_size()` (bytes per block) and `GgmlType::blck_size()` (elements per block), then

```
nbytes    = (nelements / blck_size) * type_size
nb[0]     = type_size
nb[1]     = nb[0] * (ne[0] / blck_size)
```

and `data_section_size()` checks every `offset..offset + nbytes` against the part's data section.
`MXFP4` (id 39) and `NVFP4` (id 40) were in the enum and in `from_i32`, so a file carrying them
parsed, but with **wrong** rows (72/32 and 80/32). The initial port's numbers match no llama.cpp
layout:

| type | minfer before | llama.cpp `ggml-common.h` | type_size | blck_size |
|---|---|---:|---:|---:|
| MXFP4 (39) | 72 / 32 | `block_mxfp4`: 1 B E8M0 scale + 16 B packed E2M1, `QK_MXFP4 = 32` | **17** | **32** |
| NVFP4 (40) | 80 / 32 | `block_nvfp4`: 4 B UE4M3 scales + 32 B packed E2M1, `QK_NVFP4 = 64` | **36** | **64** |

Checked against the CUDA reference `ca3d5a3e1` and the local `184f65360` (`ggml-common.h`; the
matching `ggml_type_traits` rows in `ggml.c`). MXFP4/NVFP4 are **Not Yet Supported** for execution
(`docs/SUPPORT-MATRIX.md §Not Yet Supported`; `docs/ARCHITECTURE-ROADMAP.md` §2.7), so no kernel or
real-model gate exercises these ids today. Any tensor-length/offset arithmetic that reaches them
(the index, the offload fit's `nbytes`, a future loader or converter) was wrong by 4.2× on MXFP4
and 2.2× on NVFP4, and blocked later FP4 work.

## 2. What changed

- **`src/gguf.rs`**: `GgmlType::MXFP4 => 17` and `NVFP4 => 36` in `type_size()`; `MXFP4 => 32` and
  `NVFP4 => 64` in `blck_size()`, each with a comment naming the llama.cpp block struct and both
  QK constants. No other row, enum value, `type_name()`, parser branch or kernel changed.
- **`src/gguf/tests.rs`** (three platform-neutral tests, `#[test]`):
  1. `mxfp4_and_nvfp4_type_sizes_match_the_llama_cpp_block_layout` — `(17, 32)` and `(36, 64)`, the
     two names, and a pinned table of the whole supported set (F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/
     Q8_0/Q8_1, Q4_K/Q5_K/Q6_K) proving none of them moved.
  2. `an_mxfp4_or_nvfp4_tensor_parses_with_its_true_byte_span` — a synthetic GGUF built with the
     existing `gguf_header`/`tensor_entry` helpers: MXFP4 `[in=64, out=4]` at offset 0 (2 blocks ×
     17 B × 4 rows = **136 B**, `nb[0] = 17`, `nb[1] = 34`) and NVFP4 `[in=128, out=2]` at offset
     256 (2 blocks × 36 B × 2 rows = **144 B**, `nb[0] = 36`, `nb[1] = 72`) inside a 512-byte data
     section; `GgufContext::init_from_data` succeeds and the index reports those numbers.
  3. `a_truncated_mxfp4_tensor_is_refused_by_name` — the same MXFP4 tensor with only 16 bytes of
     data: the refusal names the tensor, the true `0..136` span and `only 16 bytes` (the old size
     would have said 576).
- **Docs / ledgers**: record 231 + SUMMARY/index; `docs/TEST-BASELINES.md` +
  `scripts/test-baselines.toml` updated for the three new unit tests; the walkthrough's `src/gguf.rs`
  anchors shifted by the +5 lines (14 anchors in chapter 02 re-pointed and the shorthand
  `gguf.rs:1730 -> 1735` in chapter 01, 15 in all; both chapters' verification pins moved to the
  code commit `ad20b0b4`). The MXFP4/NVFP4 names and the "Not Yet Supported" row in `SUPPORT-MATRIX.md` are
  unchanged.

## 3. Verification

- **Focused**: `cargo test --release --lib mxfp4 -- --test-threads=1` — **3 passed / 0 failed**;
  `cargo test --release --lib gguf` — 32 passed / 0 failed / 2 ignored.
- **Mutation**: restoring the old rows (`72`/`80` type_size, `32` NVFP4 block size) fails **all
  three** new tests (`0 passed; 3 failed`): the layout table at `MXFP4 … 17 B per 32`, the synthetic
  parse at the 512-byte data-section check, and the truncated case at its expected `0..136` span;
  restored → 3/0.
- **CPU suite (GB10 aarch64)**: `cargo test --release` — unit **743 / 0 / 49** (lib 575 + CLI bin
  168), integration **46 / 0 / 6**, **789 / 0 / 55** in all (+3 tests; the x86_64 row moves 742 → 745
  by derivation, macOS 777 → 780). The Result blockquote's 791 / 0 / 55 does not follow from these
  rows: 743 + 46 = 789.
- **CUDA suite (GB10)**: `scripts/cuda_test.sh --no-fail-fast` — engine lib **735 / 0 / 23**, all
  targets **949 / 0 / 64** (CLI bin 168 / 0 / 35, integration 46 / 0 / 6); the +3 is the same
  platform-neutral tests.
- **CUDA suite (A2000, nuc11)**: same wrapper with the A2000 UUID pinned — engine lib
  **737 / 0 / 24**, all targets **951 / 0 / 65**.
- **Formatting / docs**: `rustfmt` 1.97.1 clean on the changed files; `check_anchor_drift.py
  origin/master` 0 stale, `check_doc_pins.py` 16/16, links/line anchors/hashes/counts/includes/
  copies/citations/status/baselines/support matrix/env vars/ADR/dead-code/source layout, `build_book`
  + book links/coverage, `git diff --check` — green on the branch; CI `check-docs` runs the same set.
- **No benchmark window, no README/SVG, no fixture, no launch site**: nothing measured runs on these
  types; the claim is index metadata and its arithmetic.

## 4. Scope, boundary and lessons

- **Scope**: two rows in `src/gguf.rs` (+ comments), three unit tests in `src/gguf/tests.rs`, the
  walkthrough anchors/pins the change shifts, record 231, SUMMARY/index, TEST-BASELINES + toml.
  No execution path, kernel, loader, converter, plane, config, env var or support-matrix row
  changed; MXFP4/NVFP4 stay Not Yet Supported and no model of that type was run (none official is
  cached; the 2026-12-22 model search found no small Qwen MXFP4/NVFP4 GGUF).
- **Why the parser accepts them while execution does not**: `GgmlType` mirrors the full ggml type
  list so the on-disk discriminator and byte span are right. `TensorType::from_ggml_type` maps an
  unexecuted type to `Raw`, and the execution side still refuses it: a model whose weight is `Raw`
  is not a supported model. That split is unchanged; #1115 only fixes the index metadata.
- **Lessons**:
  1. **A type's byte layout is a contract even before its kernel exists.** The two rows were
     unused by any test. That is exactly why they drifted: the layout table is the first thing a
     future MXFP4/NVFP4 loader will read, and it was off by 4.2× / 2.2×.
  2. **A synthetic index test is cheap and catches both directions.** The 512-byte data section
     fails under the old sizes (576 B / 640 B spans) and passes under the new ones; the truncated
     arm pins the refusal wording to the true span rather than a stale one. No model file is
     needed.
  3. **Pin the supported set beside the unsupported rows.** A corrected row can accidentally move a
     neighbour; the table asserts every supported type's `(type_size, blck_size)` in the same test
     as the two new values.

← [230 · #1155: the hash gate reads bench-fixture comments](./230-fixture-comment-hash-gate.md) ·
[Index](./index.md) · [#1115](https://github.com/yusiwen/minfer/issues/1115)
