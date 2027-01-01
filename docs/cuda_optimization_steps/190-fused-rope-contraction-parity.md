# 190 · #1034 — fused QKV epilogue RoPE contraction parity on A2000 / 2080 Ti

> **Result**: fixed. The A2000/2080 Ti `cuda_fused_qkv_epilogue_bitwise` failure was a
> **cross-translation-unit FMA-contraction difference**, not a fused-kernel indexing bug. The fused
> epilogue (`minfer_rope_pair` in `kv_store.cu`) and the standalone `rope_f32` /
> `rope_f32_interleaved` kernels (`ops_elementwise.cu`) wrote the same C expression
> (`x0 * cs - x1 * sn`, `x0 * sn + x1 * cs`), but nvcc 12.8 on `sm_75`/`sm_86` contracted the two
> TUs differently: q and k differed on 1–6 ULP of ~15 % of elements, identically on both nuc11
> cards, while V (bias + store only, no RoPE) matched bit-for-bit and CUDA 13.0 / sm_121 matched.
> Both paths now call one `minfer_rope_rotate` helper in `common.cuh` with explicit
> `__fmaf_rn`/`__fmul_rn` order, so the compiler cannot choose different contractions; the
> existing bitwise probe passes all four shapes (14B/7B × f32/f16 KV × both pointer forms) on
> A2000 and 2080 Ti, and the probe now reports first differing index/bits/delta on failure.
>
> - **A2000 (`sm_86`, 12 GB) / 2080 Ti (`sm_75`, 22 GB)**: 14B f16=false q went from 752/5120
>   differing (first index 65: `-4.3833256` vs `-4.383325`, 1 ULP) and k 145/1024 (first index 64:
>   `-0.45497668` vs `-0.45497674`, 2 ULP); 7B q 553/3584 and k 81/512; every f32/f16 KV row and
>   both pointer forms mirrored the q/k sections. After the fix: all four `(14B, 7B) × (f32, f16)`
>   cases print `epilogue bitwise OK (both pointer forms)` on both GPUs.
> - **Suites** (engine lib passed / failed / ignored; all targets in parentheses): A2000
>   **688 / 0 / 23** (902 / 0 / 64), 2080 Ti **688 / 0 / 23** (902 / 0 / 64), GB10
>   **686 / 0 / 22** (900 / 0 / 63). Only **#1039** remains under #1010.
> - **No tolerance was widened**, no new test was added (the existing probe gained diagnostics, so
>   the baseline counts did not move from #1033's rows), and no GPU layout/default/gate changed.
>   CUDA RoPE results now use one explicit FMA order on every path; full-suite real-model and
>   RoPE parity tests stay green.
> **Date**: 2026-12-19. **Boxes**: `nuc11btmi7` (x86_64, A2000 12 GB + 2080 Ti 22 GB; driver
> 595.112.07; CUDA 12.8.93) and `dgxspark` (aarch64, GB10 sm_121; driver 580.196.07; CUDA 13.0.88).
> **Issues**: #1034, #1010. Pre-fix production tree `374ea32` plus the diagnostic test; the PR
> carries the fix commit (rebased over #1033's master).
>
> **Update 2026-12-19 (record 191)**: #1039 is fixed (Q4_0/Q5_0 raw-NB centered like generic);
> all #1010 blockers are closed.

## 1. First-difference evidence

The old probe stopped at the first mismatching section and reported no index or delta. The
diagnostic test collects every failing section and KV region across the shape sweep, and reports
the first index, both bit patterns, the delta and the count. On both nuc11 cards it reported
**20 failures**; the first entries:

| case | section | differing elements | first index | fused | unfused | delta |
|---|---|---|---:|---:|---:|---:|
| 14B f32 KV | q | 752 / 5120 | 65 (head 0, d 65) | −4.3833256 `0xc08c4434` | −4.383325 `0xc08c4433` | −4.768e-7 |
| 14B f32 KV | k | 145 / 1024 | 64 (head 0, d 64) | −0.45497668 `0xbee8f2b4` | −0.45497674 `0xbee8f2b6` | +5.960e-8 |
| 14B f32 KV | v | 0 / 1024 | — | — | — | — |
| 7B f32 KV | q | 553 / 3584 | 64 (head 0, d 64) | 0.19018796 `0x3e42c0a2` | 0.19018787 `0x3e42c09c` | +8.941e-8 |
| 7B f32 KV | k | 81 / 512 | 64 | −0.62513703 `0xbf2008fb` | −0.625137 `0xbf2008fa` | −5.960e-8 |

The f16 key-value (KV) cases mirrored the f32 ones, the three-separate-buffer form matched the
concat form, and the KV regions mirrored the k section exactly. A2000 and 2080 Ti produced the same
first differences. Differences land on the second element of a rotary position embedding (RoPE)
pair (indices 64/65) and in q/k only. V has no RoPE and matched bit-for-bit.

## 2. Cause and fix

- `rope_f32` / `rope_f32_interleaved` (`src/cuda/kernels/ops_elementwise.cu`) and
  `minfer_rope_pair` (`src/cuda/kernels/kv_store.cu`) computed the rotation inline. The source
  expression was the same, but the translation units (TUs) were separate: nvcc 12.8 contracted one
  or both products into fused multiply-add (FMA) differently per TU on `sm_75`/`sm_86`. CUDA 13.0
  on `sm_121` happened to agree, which is why GB10 passed. This is the arithmetic-order class the
  probe exists to catch, not an addressing error.
- The new `minfer_rope_rotate(x0, x1, cs, sn)` in `src/cuda/kernels/common.cuh` returns
  `(__fmaf_rn(x0, cs, -__fmul_rn(x1, sn)), __fmaf_rn(x0, sn, __fmul_rn(x1, cs)))`. Both standalone
  kernels and `minfer_rope_pair` call it. Every fused epilogue (`attn_bias_rope_store_f32`,
  `attn_bias_rope_store_q8_0`, `attn_rope_store_f32`, `attn_rope_store_q8_0`) reaches it through
  `minfer_rope_pair`, so fused and unfused RoPE now use one instruction order on all supported
  architectures and toolkits.
- `src/cuda/d38_probe_tests.rs`: no contract change, only diagnostics (`first_f32_diff` /
  `check_f32` / `check_bytes`; it collects all failures and asserts once, with counts and first
  index). The f16/f32 KV, both pointer forms and both shapes remain checked.

## 3. Verification

### 3.1 Targeted

- Pre-fix diagnostic tree (`374ea32` + test): **20 failures** on A2000 and 2080 Ti; first entries
  above (logs `1034-prefix-{a2000,2080ti}.log`).
- Fix tree: `cuda::d38_probe_tests::cuda_fused_qkv_epilogue_bitwise` passes on A2000,
  2080 Ti and GB10; all four shape/KV cases report `epilogue bitwise OK (both pointer forms)`.
- `cuda_rope_matches_the_scalar_reference_in_both_layouts` and
  `cuda_fused_qkv_norm_matches_unfused_decode_on_cuda` pass in the full suites on all three boxes.

### 3.2 Suites (final tree, `--no-fail-fast --lib --bins --tests -- --test-threads=1`)

| device | engine lib | all targets | failing tests |
|---|---:|---:|---|
| A2000 `sm_86` | **688 / 0 / 23** | **902 / 0 / 64** | — |
| 2080 Ti `sm_75` | **688 / 0 / 23** | **902 / 0 / 64** | — |
| GB10 `sm_121` | **686 / 0 / 22** | **900 / 0 / 63** | — |

A2000/2080 Ti gain #1034's pass over #1033's 687/1/23 rows, while GB10 is unchanged. No test
count moved (the probe already existed; the diagnostic changed its body, not its count), so
`cuda-unit`, x86_64 CPU, macOS, sanitizer and real-model baselines are untouched.

### 3.3 Scope of the arithmetic change

- Only CUDA RoPE rotation arithmetic changes: fused epilogues and standalone `rope_f32` /
  `rope_f32_interleaved` now share the explicit FMA order. Position 0 remains the identity, and
  the scalar RoPE oracle test keeps its 1e-5 tolerance (the explicit order is a legitimate
  rounding choice, not a model-math change).
- CPU/Metal RoPE is untouched. Qwen3's fused `Op::FusedQkvNorm` uses the same
  `minfer_rope_pair` and stays bit-identical between the fused and unfused arms.
- No benchmark was required by the issue; the change replaces potentially differing contractions
  with one FMA + one mul per rotation component, the same instruction class as before.

## 4. Mutation evidence

- The diagnostic test commit on `374ea32` (and the same commit rebased on `5caafbd`) fails the
  probe with 20 entries; the fix commit makes every entry disappear. The original pre-fix failure
  is the mutation: `14B f16=false: concat q section diverged`, now expanded to first-index, bit
  and delta evidence.
- Reverting any of the three call sites to the inline `x0 * cs - x1 * sn` expression reopens the
  q/k ULP gap on nvcc 12.8, and the probe would report it again.
- No tolerance was changed to make the gate pass; the probe is `bits_eq` / byte equality throughout.

## 5. Honest scope and follow-ups

- **Not fixed here**: #1039 (Q4_0 raw-NB greedy divergence on A2000). #1010 remains open for it.
- The exact per-TU FMA contraction pattern nvcc 12.8 chose is not asserted; the fix pins one
  explicit order rather than relying on compiler behavior. Therefore CUDA RoPE results may differ
  in the last bit from the pre-fix GB10 output (where the compiler happened to agree). Real-model
  logits/greedy gates in the full suites remain green on all three boxes, and the bitwise probe
  is now independent of the toolkit.
- No macOS/Metal run: only `src/cuda/**` and a CUDA-only test changed; `classify_changes.py`
  reports `metal=false`; `build-macos` compiles the unchanged shared tree.
- Walkthrough 07 cites `ops_elementwise.cu`, so its verification pin moves to the fix commit; the
  post-merge pin follow-up handles the rebase-merge rewrite.
- Artifacts: `/home/yusiwen/nuc11-1010/logs/1034-*`, `/tmp/a845/gb10-1034-suite*.log`.

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
