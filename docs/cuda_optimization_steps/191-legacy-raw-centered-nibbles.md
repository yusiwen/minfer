# 191 · #1039 — legacy raw-NB Q4_0/Q5_0 centering: bitwise parity with generic and A2000 greedy identity

> **Result**: fixed. The A2000 Q4_0 raw-NB greedy divergence was a **numerical-order difference** in
> the legacy raw-NB kernel, not a nibble/addressing bug. The generic `mmq_nt` arm centers Q4_0/Q5_0
> nibbles in the int8 B fragment (`__vsubss4` by 8/16, `HAS_OFF=false`), while the raw-NB kernel
> carried the same offset as a separate rank-1 term `(d, -8d)` / `(d, -16d)`. The two forms are
> mathematically equal but round differently — 1 ULP per matmul — and on the 134-token prompt that
> ULP moved a near-tie (0.5B f16-KV: token 2 candidates 330/24708 within 0.05 logits; 0.6B:
> `provided`/`wants` within 0.004 logits on the pre-#1034 build). Q4_1/Q5_1 already used the rank-1
> `+m` form in both arms, which is why they matched bit-for-bit; Q5_0 also differed at the logit
> level but happened to keep its greedy output.
>
> The raw-NB arm now centers Q4_0/Q5_0 in the B fragment and drops their rank-1 term, so **raw-NB
> and generic are bit-identical for all four legacy types**. The existing prefill parity gate now
> asserts that bitwise equality (no tolerance), the 0.6B and 0.5B Q4_0 f16-KV greedy outputs match
> generic, and Q4_1/Q5_1/Q5_K_M remain identical. The raw path keeps its speed advantage: A2000
> `pp2048` is **12 795 vs 4 861 tok/s (2.63×)** for Q4_0 and **11 696 vs 4 723 tok/s (2.48×)** for
> Q5_0.
>
> - **Suites** (engine lib passed / failed / ignored; all targets in parentheses): A2000
>   **688 / 0 / 23** (902 / 0 / 64), 2080 Ti **688 / 0 / 23** (902 / 0 / 64), GB10
>   **686 / 0 / 22** (900 / 0 / 63) — **all three boxes green; no failures remain**.
> - **#1010**: every correctness blocker it tracked (#1032–#1040) is now closed; validation
>   complete with #1031 (default promotion), #1048/#1050 (audit follow-ups) remaining as separate
>   follow-ups.
> - No default, gate, layout or format changed; no tolerance was widened; no test count moved
>   (the assertion was added to the existing parity gate).
> **Date**: 2026-12-19. **Boxes**: `nuc11btmi7` (A2000 12 GB + 2080 Ti 22 GB, CUDA 12.8.93, driver
> 595.112.07), `dgxspark` (GB10 sm_121, CUDA 13.0.88). **Issues**: #1039, #1010; pre-fix base
> `5caafbd` plus the test commit; the PR carries the fix commit.

## 1. First-divergence and logit evidence (A2000)

### 1.1 Q4_0 / Q5_0 raw vs generic at the matmul level

The pre-fix `cuda_prefill_mmq_parity` compared each arm to the host reference at 1e-3 but never to
each other. Adding the bitwise check produced, on A2000 (sm_86):

```
mmq_w40_raw_nb_legacy differs from generic at 0: raw -3.5881357 (0xc065a404) vs generic -3.5881355 (0xc065a403)
```

A 1-ULP difference at output element 0. Q4_1 and Q5_1 pass that check unchanged; Q5_0 behaves like
Q4_0. Prefill top-8 logits on the 134-token prompt (0.6B, f16 KV) showed:

| model | raw vs generic max abs logit delta (top-8) |
|---|---:|
| Q4_0 | 0.1407 |
| Q4_1 | 0.0000 |
| Q5_0 | 0.2098 |
| Q5_1 | 0.0000 |
| Q5_K_M | 0.0000 |

So the difference is specific to the types whose generic arm centers nibbles (`HAS_OFF=false`):
Q4_0/Q5_0. Q4_1/Q5_1 share the rank-1 `(d, +m)` arithmetic in both arms, and Q5_K's arm matched.

### 1.2 Real-model greedy divergence

- **0.5B Q4_0, f16 KV, 134-token prompt, 20 greedy tokens** (on the #1034 tree, before this fix):
  first token difference at generated step 3 — default `330` (` "`) vs generic `24708` (` Alpha`).
  Both arms agreed on tokens 0–2 and on top-1 token 315 (`The`: default 18.6807, generic 18.7721).
  At step 2 the next-token logits were:
  - default: 330 = **17.6390**, 24708 = 17.5884 (margin for 330 **+0.0507**)
  - generic: 24708 = **17.5930**, 330 = 17.5714 (margin for 24708 **+0.0217**)
  - raw−generic logit delta: 330 **+0.0676**, 24708 **−0.0046** (a **0.0722** swing across a 0.07-logit gap).
  The outputs diverged after `"The sequence "`: default chose `"the quick brown fox..."`, generic
  `Alpha, Beta, Gamma, Delta...`.
- **0.6B Q4_0, 134-token prompt, 20 greedy tokens**: on the pre-#1034 binary the first token
  difference was generated step 16 (`3897` ` provided` vs `6801` ` wants`); at step 15 the
  probabilities were default 3897=0.48774 / 6801=0.48590 versus generic 6801=0.521954 /
  3897=0.454387. After #1034 fixed the fused/unfused RoPE contraction, the 0.6B case already
  matched generic (both chose 6801; raw-logit margins 0.148 vs 0.015), so the remaining #1039
  reproduction was the 0.5B f16-KV case above. The fix makes the 0.6B case bit-identical as well
  (below), not merely lucky on the tie.
- Q4_1/Q5_0/Q5_1/Q5_K_M 20-token outputs were identical to their generic controls before and after
  this change (Q5_0's logits were not identical before, but its margins were wide enough not to
  flip; it is now bit-identical too).

## 2. Cause and fix

- Generic `mmq_nt_kernel<TYPE=1/3>` uses `HAS_OFF=false`: `mmq_stage_b` subtracts 8/16 from each
  nibble (`__vsubss4`) and the accumulation is one `sum += da * d * dot`.
- Raw-NB `mmq_raw_nb_bt_kernel` staged `sds=(d, -8d)` / `(d, -16d)` and accumulated
  `sum += da * d * dot_u; sum += da * sa * (-8d or -16d)` — the same dot with a second f32 add and
  a different rounding path. `#1022`'s parity gate only checked each arm against the reference at
  1e-3, so this passed there.
- `src/cuda/kernels/mmq_nb.cu`: for `LEG == 1` (Q4_0) and `LEG == 3` (Q5_0), center the B fragment
  with `__vsubss4(..., 0x08080808 / 0x10101010)`, set their `sds` `m` to 0, and skip the rank-1
  add (`if (LEG != 1 && LEG != 3)`); Q4_1/Q5_1/Q5_K/Q6_K paths are untouched.
- `src/graph/cuda_backend/tests/prefill.rs`: `cuda_prefill_mmq_parity` now asserts the legacy
  raw-NB output is bit-identical to the generic output for every legacy type, in addition to the
  existing reference tolerance and liveness check. No new test and no baseline move.

## 3. Verification

### 3.1 Targeted gates

| check | pre-fix (test commit on `5caafbd`) | fix tree |
|---|---|---|
| `cuda_prefill_mmq_parity` A2000 (new bitwise assertion) | **FAIL** — `mmq_w40_raw_nb_legacy differs from generic at 0: raw -3.5881357 vs generic -3.5881355` | **PASS** (12.02 s) |
| `cuda_prefill_mmq_parity` 2080 Ti | skip (sm_75 has no raw-NB/MMQ path), suite green | same |
| `cuda_prefill_mmq_parity` GB10 | pass (Q4_0/Q5_0 centers now match there too) | **PASS** |
| `legacy_skip_map_and_mode2_execution_match_mode1` | pass | pass (mode-1/mode-2 raw still bit-identical) |

### 3.2 CLI A/B (A2000, 134-token prompt, `--greedy --seed 42 -n 20 --n-ctx 4096`, f16 KV)

| model | default vs `MINFER_MMQ_LEGACY_NB=0` | first divergence before fix |
|---|---|---|
| Qwen3-0.6B Q4_0 | **identical** (`… The user wants me to analyze the`) | step 16 on pre-#1034 build; matched after #1034; now bit-identical |
| Qwen3-0.6B Q4_1 | identical | none (already exact) |
| Qwen3-0.6B Q5_0 | identical | none in output; logits differed by ≤0.21 before, now bit-identical |
| Qwen3-0.6B Q5_1 | identical | none (already exact) |
| Qwen3-0.6B Q5_K_M | identical | none (already exact) |
| Qwen2.5-0.5B Q4_0 | **identical** (`The sequence Alpha, Beta, Gamma, Delta describes…`) | step 3 (` "` vs ` Alpha`; margin 0.05/0.02) |

A raw-logit trace over the same two Q4_0 cases also showed every step's top-5 equal between the
arms after the fix (before the fix they differed at prefill and at the tie).

### 3.3 Suites (final tree, rebased over #1033/#1034; `--no-fail-fast --lib --bins --tests`)

| device | engine lib | all targets | failures |
|---|---:|---:|---|
| A2000 `sm_86` | **688 / 0 / 23** | **902 / 0 / 64** | — |
| 2080 Ti `sm_75` | **688 / 0 / 23** | **902 / 0 / 64** | — |
| GB10 `sm_121` | **686 / 0 / 22** | **900 / 0 / 63** | — |

No test count or baseline moved: the assertion lives inside `cuda_prefill_mmq_parity`.

### 3.4 Throughput (A2000, `bench -p 2048 -n 0 -r 3 --n-ctx 4096`)

| model | pre-fix raw | fixed raw | generic | fixed raw / generic |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4_0 | 12 582 | **12 795** | 4 861 | **2.63×** |
| Qwen3-0.6B Q5_0 | 11 805 | **11 696** | 4 723 | **2.48×** |

The alignment replaced the extra rank-1 FMA with one `__vsubss4` per B fragment; Q4_0 is slightly
faster and Q5_0 ~0.9 % slower, both within run-to-run spacing. The raw arm keeps its ~2.5×
advantage over generic on A2000. Record 185's GB10 throughput numbers predate this arithmetic
alignment; `dgxspark` has only Qwen3-0.6B-Q8_0 cached, so no Q4_0/Q5_0 benchmark could be taken
there in this record. The GB10 correctness suite — including the new bitwise raw==generic
assertion — is green (686/0/22); a GB10 re-benchmark is possible once the legacy models are cached.

## 4. Mutation evidence

- The test-only commit on `5caafbd`: the new assertion fails on `mmq_w40_raw_nb_legacy` (1 ULP at
  element 0), and the real-model trace diverges on 0.5B Q4_0 at step 3.
- The fix commit: parity passes, raw/generic CLI outputs are identical on all six model cells
  and 0.5B Q4_0, and all suites are green on A2000, 2080 Ti and GB10.
- Reverting the centering or restoring the rank-1 `m` reopens the ULP gap; the parity gate and
  the model near-tie catch it without any tolerance.

## 5. Honest scope and follow-ups

- **All #1010 correctness blockers are closed** with this record: #1032, #1033, #1034, #1035,
  #1036, #1037, #1038, #1039, #1040. #1010's validation record (186) plus records 187–191 carry
  the matrix, fixes and suite rows; #1010 can close. **#1031** (W_dsc default promotion),
  **#1048/#1050** (audit follow-ups) remain separate.
- No default or gate changed. Q4_0/Q5_0 raw-NB is still default-on via `MINFER_MMQ_LEGACY_NB`;
  only its rounding path now matches generic bit for bit.
- Q4_0/Q5_0 raw arithmetic change is the same instruction class (centered int8 + FMA); no new memory,
  plane or launch. The A2000 benchmark is recorded above; GB10 throughput was not re-run because
  the Q4_0/Q5_0 models are not cached on `dgxspark` (its correctness suite is green).
- 2080 Ti (sm_75) never runs the raw-NB/MMQ path; its suite is green and the parity test skips by
  design. No macOS/Metal code touched (`classify_changes.py` `metal=false`).
- Artifacts: `/home/yusiwen/nuc11-1010/logs/1039-*`, `/home/yusiwen/nuc11-1010/results/1039-*`,
  `/tmp/a845/gb10-1039-suite*.log`.

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
