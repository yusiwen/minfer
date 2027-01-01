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
> Q5_0. The GB10 refresh (#1058, §3.5) reads raw/generic **27 444.0 / 9 335.4 = 2.94×** (Q4_0)
> and **25 597.0 / 9 254.6 = 2.77×** (Q5_0), raw/llama **1.1676× / 1.1158×**; the 0.5B f16-KV
> cross-cell is **15 496.8 / 11 968.8 = 1.29×** at 0.5231× llama. No regression beyond run-to-run
> spacing; no default or gate changed.
>
> - **Suites** (engine lib passed / failed / ignored; all targets in parentheses): A2000
>   **688 / 0 / 23** (902 / 0 / 64), 2080 Ti **688 / 0 / 23** (902 / 0 / 64), GB10
>   **686 / 0 / 22** (900 / 0 / 63) — **all three boxes green; no failures remain**.
> - **#1010**: every correctness blocker it tracked (#1032–#1040) is now closed; validation
>   complete with #1031 (default promotion) remaining open and #1048/#1050 (audit follow-ups)
>   closed; #1058 is the GB10 refresh in §3.5.
> - No default, gate, layout or format changed; no tolerance was widened; no cargo test count moved
>   (the assertion was added to the existing parity gate).
> **Date**: 2026-12-19. **Boxes**: `nuc11btmi7` (A2000 12 GB + 2080 Ti 22 GB, CUDA 12.8.93, driver
> 595.112.07), `dgxspark` (GB10 sm_121, CUDA 13.0.88). **Issues**: #1039, #1010, #1058; pre-fix base
> `5caafbd` plus the test commit; the PR carries the fix commit.

> **Update 2026-12-19 (#1068)**: the 0.5B f16-KV cross-cell now takes the extended legacy raw-NB
> tail path (record [194](./194-05b-tail-raw-nb.md)): GB10 Q4_0 **28,745.8 (0.9834× llama)**,
> Q4_K_M 26,930.7 (0.9571×), Q5_K_M 31,672.9 (1.1439×); A2000 0.8792× / 0.8753× / 0.9269× (#1074).
> Greedy identity current == generic (`c2d974c5…` Q4_0; `581f1aff…` Q4_K_M/Q5_K_M); the §3.5 0.5231×
> number stays the pre-#1068 measurement.
>
> **Update 2026-12-20 (#1065)**: the `__vsubss4` centering arithmetic is kept bit-for-bit but
> replaced by an exact SWAR sequence, and whole-tile Q4_0 shapes use a `FULL` staging
> specialization; record [196](./196-7b-q40-centering-full-staging.md) recovers 7B Q4_0 to
> 1.0008× pre-#1039 (and 1.0142× master) with identity unchanged.

## 1. First-divergence and logit evidence (A2000)

### 1.1 Q4_0 / Q5_0 raw vs generic at the matmul level

The pre-fix `cuda_prefill_mmq_parity` compared each arm to the host reference at 1e-3, but never
compared the arms to each other. Adding the bitwise check produced, on A2000 (sm_86):

```
mmq_w40_raw_nb_legacy differs from generic at 0: raw -3.5881357 (0xc065a404) vs generic -3.5881355 (0xc065a403)
```

A 1-ULP difference at output element 0. Q4_1 and Q5_1 pass that check unchanged, and Q5_0 behaves
like Q4_0. For the 0.6B model with an f16 key-value (KV) cache, prefill top-8 logits on the
134-token prompt showed:

| model | raw vs generic max abs logit delta (top-8) |
|---|---:|
| Q4_0 | 0.1407 |
| Q4_1 | 0.0000 |
| Q5_0 | 0.2098 |
| Q5_1 | 0.0000 |
| Q5_K_M | 0.0000 |

So the difference is specific to the types whose generic arm centers nibbles (`HAS_OFF=false`):
Q4_0 and Q5_0. Q4_1 and Q5_1 share the rank-1 `(d, +m)` arithmetic in both arms, and Q5_K's arm
matched.

### 1.2 Real-model greedy divergence

- **0.5B Q4_0, f16 KV, 134-token prompt, 20 greedy tokens** (on the #1034 tree, before this fix):
  the first token difference came at generated step 3 — default `330` (` "`) vs generic `24708`
  (` Alpha`). Both arms agreed on tokens 0–2 and on top-1 token 315 (`The`: default 18.6807,
  generic 18.7721). At step 2 the next-token logits were:
  - default: 330 = **17.6390**, 24708 = 17.5884 (margin for 330 **+0.0507**)
  - generic: 24708 = **17.5930**, 330 = 17.5714 (margin for 24708 **+0.0217**)
  - raw−generic logit delta: 330 **+0.0676**, 24708 **−0.0046** (a **0.0722** swing across a 0.07-logit gap).
  The outputs diverged after `"The sequence "`: default chose `"the quick brown fox..."`, and
  generic chose `Alpha, Beta, Gamma, Delta...`.
- **0.6B Q4_0, 134-token prompt, 20 greedy tokens**: on the pre-#1034 binary the first token
  difference came at generated step 16 (`3897` ` provided` vs `6801` ` wants`). At step 15 the
  probabilities were default 3897=0.48774 / 6801=0.48590, versus generic 6801=0.521954 /
  3897=0.454387. After #1034 fixed the fused/unfused rotary position embedding (RoPE)
  contraction, the 0.6B case already matched generic (both chose 6801; raw-logit margins 0.148 vs
  0.015), so the remaining #1039 reproduction was the 0.5B f16-KV case above. The fix makes the
  0.6B case bit-identical as well (below), not merely lucky on the tie.
- Q4_1/Q5_0/Q5_1/Q5_K_M 20-token outputs matched their generic controls before and after this
  change. Q5_0's logits were not identical before, but its margins were wide enough that it did
  not flip; it is now bit-identical too.

## 2. Cause and fix

- Generic `mmq_nt_kernel<TYPE=1/3>` uses `HAS_OFF=false`: `mmq_stage_b` subtracts 8/16 from each
  nibble (`__vsubss4`) and the accumulation is one `sum += da * d * dot`.
- Raw-NB `mmq_raw_nb_bt_kernel` staged `sds=(d, -8d)` / `(d, -16d)` and accumulated
  `sum += da * d * dot_u; sum += da * sa * (-8d or -16d)`. That is the same dot with a second f32
  add and a different rounding path. `#1022`'s parity gate only checked each arm against the
  reference at 1e-3, so this passed there.
- `src/cuda/kernels/mmq_nb.cu`: for `LEG == 1` (Q4_0) and `LEG == 3` (Q5_0), center the B fragment
  with `__vsubss4(..., 0x08080808 / 0x10101010)`, set their `sds` `m` to 0, and skip the rank-1
  add (`if (LEG != 1 && LEG != 3)`). The Q4_1/Q5_1/Q5_K/Q6_K paths are untouched.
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
arms after the fix; before the fix they differed at prefill and at the tie.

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

The alignment replaced the extra rank-1 fused multiply-add (FMA) with one `__vsubss4` per B
fragment. Q4_0 is slightly faster and Q5_0 ~0.9 % slower, both within run-to-run spacing, and the
raw arm keeps its ~2.5× advantage over generic on A2000. Record 185's GB10 throughput numbers
predate this arithmetic alignment; §3.5 records the GB10 refresh after the legacy Q4_0/Q5_0 cells
were cached there. The GB10 correctness suite, including the new bitwise raw==generic assertion,
is green (686/0/22).

### 3.5 GB10 refresh (#1058, 2026-12-19)

Record 185's GB10 `pp2048` numbers predated #1039. The same cells were re-run on the current
tree (`bc6314d`, no Rust change in this refresh; CUDA 13.0, driver 580.196.07, `dgxspark`, idle;
minfer binary SHA-256 `64a5f94f…`, llama.cpp binary SHA-256 `ba18aeb9…` with build commit
`ca3d5a3e1`). The protocol is record 185's: 5 strict alternating rounds; llama.cpp
`llama-bench -p 2048 -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on`; minfer
`bench -p 2048 -n 0 -r 3 --n-ctx 4096`. The Qwen3-0.6B Q4_0/Q5_0 cells are the record-183
same-cell variants (SHA-256 `6f4e8cf4…` / `c1e8ed1b…`). They were generated on `dgxspark` from
the cached Qwen3-0.6B-Q8_0 (`9465e63a…`) with `llama-quantize --allow-requantize`; the 0.5B cell
sets `MINFER_CACHE_TYPE=f16` on both minfer arms. Arms: `raw` (default, no env), `generic`
(`MINFER_MMQ_LEGACY_NB=0`), `llama`. Fixture: `scripts/bench_cells/1058-gb10.toml`; outputs:
`/tmp/bench-1058` (`summary.md`, `rounds.jsonl`, logs).

| cell | arm | rounds (tok/s) | median | min–max |
|---|---|---:|---:|---|
| Qwen3-0.6B Q4_0 | llama | 23 465.1, 23 491.2, 23 555.2, 23 539.0, 23 504.8 | 23 504.8 | 23 465.1–23 555.2 |
| Qwen3-0.6B Q4_0 | raw | 27 437.8, 27 045.8, 27 457.2, 27 609.1, 27 444.0 | 27 444.0 | 27 045.8–27 609.1 |
| Qwen3-0.6B Q4_0 | generic | 9 335.4, 9 134.8, 9 332.6, 9 337.0, 9 336.5 | 9 335.4 | 9 134.8–9 337.0 |
| Qwen3-0.6B Q5_0 | llama | 22 940.8, 22 825.3, 23 147.4, 23 011.3, 22 797.6 | 22 940.8 | 22 797.6–23 147.4 |
| Qwen3-0.6B Q5_0 | raw | 25 597.0, 25 678.2, 25 486.8, 25 508.8, 25 691.9 | 25 597.0 | 25 486.8–25 691.9 |
| Qwen3-0.6B Q5_0 | generic | 9 181.2, 9 277.8, 9 343.3, 9 252.5, 9 254.6 | 9 254.6 | 9 181.2–9 343.3 |
| Qwen2.5-0.5B Q4_0, f16 KV | llama | 29 849.2, 29 861.7, 29 537.2, 29 611.3, 29 623.3 | 29 623.3 | 29 537.2–29 861.7 |
| Qwen2.5-0.5B Q4_0, f16 KV | raw | 15 450.3, 15 574.3, 15 243.8, 15 509.6, 15 496.8 | 15 496.8 | 15 243.8–15 574.3 |
| Qwen2.5-0.5B Q4_0, f16 KV | generic | 11 939.7, 12 053.5, 11 967.3, 11 968.8, 12 062.3 | 11 968.8 | 11 939.7–12 062.3 |

- **Q4_0**: raw/generic **2.94×** (2.9398×), raw/llama **1.1676×**, generic/llama 0.3972×.
  Against record 185, raw is **27 444.0 vs 27 186.0 (+0.95 %)** and llama **23 504.8 vs 23 221.7
  (+1.22 %)**, with the ratio at 1.1676× vs 1.1707×. Both engines moved together, so there is no
  regression.
- **Q5_0**: raw/generic **2.77×** (2.7659×), raw/llama **1.1158×**, generic/llama 0.4034×.
  Against record 185, raw is **25 597.0 vs 25 667.1 (−0.27 %)**, inside the old 25 490.9–25 701.8
  range, and llama is **22 940.8 vs 22 611.3 (+1.46 %)**. The raw/llama ratio therefore moved
  1.1351× → 1.1158× because the llama baseline read faster in this session, not because the raw
  arm fell.
- **0.5B Q4_0 f16-KV**: raw/generic **1.29×** (1.2948×), raw/llama **0.5231×**, generic/llama
  0.4040×. Record 185 read 0.524× and 0.405×, so the cross-cell is flat. As in record 185, this
  cell is recorded and not a parity bar (hidden dim 896 is not a multiple of 256).
- **A2000 rows unchanged**: §3.4's post-#1039 rows stay as measured on `nuc11btmi7`; record 186
  §4.2's A2000 table is the pre-#1039 measurement and stays historical. Current master also
  contains #1034 (record 190), which landed after record 185 and before #1039.
- **Greedy identity on GB10** (134-token prompt, 20 tokens, `--greedy --seed 42`): raw and generic
  both produce Q4_0 `6124dbcb0330d946fe60d6f5c79b5f2fb867e7995f7b027e43c84286dbb8f5ca` and Q5_0
  `66570cd22f0f728c5970234c3d856913a193507b61ac6dcc156bcdbedad4380c` (both arms rc=0, 134 prompt
  tokens).

No cell regressed beyond run-to-run spacing. A2000's Q4_0 +1.7 % / Q5_0 −0.9 % and GB10's flat
raw medians come from the same instruction-mix change: one `__vsubss4` per B fragment replacing
the rank-1 FMA. No Rust code, default, gate, layout or format changed; no cargo test count moved;
#1058 closes with this refresh.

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
  the matrix, fixes and suite rows; #1010 can close. **#1031** (W_dsc default promotion) remains
  open; **#1048/#1050** (audit follow-ups) are closed; **#1058** is recorded in §3.5.
- No default or gate changed. Q4_0/Q5_0 raw-NB is still default-on via `MINFER_MMQ_LEGACY_NB`;
  only its rounding path now matches generic bit for bit.
- The Q4_0/Q5_0 raw arithmetic change uses the same instruction class (centered int8 + FMA) and
  adds no new memory, plane or launch. The A2000 benchmark is recorded above and the GB10 refresh
  in §3.5; the record-183 legacy cells were generated from the cached Qwen3-0.6B-Q8_0 and
  hash-checked.
- 2080 Ti (sm_75) never runs the raw-NB/MMQ path; its suite is green and the parity test skips by
  design. No macOS/Metal code touched (`classify_changes.py` `metal=false`).
- Artifacts: `/home/yusiwen/nuc11-1010/logs/1039-*`, `/home/yusiwen/nuc11-1010/results/1039-*`,
  `/tmp/a845/gb10-1039-suite*.log`, `/tmp/bench-1058/`, and the cached
  `~/.cache/minfer/models/hf/Qwen/Qwen3-0.6B-GGUF/qwen3-0.6b-{q4_0,q5_0}.gguf` cells.

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
