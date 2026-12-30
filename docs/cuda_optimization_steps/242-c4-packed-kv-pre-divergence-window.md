# 242 · #1157 — the packed-KV tolerance gate compares pre-divergence logits, not cross-context tails

> **Result**: `a_packed_kv_cache_answers_like_the_f32_one` asserted the C4 named logit class
> (`|Δ| at the f32 argmax ≤ 1.0`, `max |Δlogit| ≤ 4.0`) over **all** nine logit vectors of the
> 0.5B/Qwen3 prompt + 8 greedy steps. The two engines generate greedily from their **own** logits:
> once their continuations differ, the later vectors are computed from different contexts, so the
> whole-vector bound is undefined by construction. On `nuc11btmi7` (x86_64) with
> `MINFER_C4_MODEL=Qwen3-0.6B Q8_0` the **CPU** arm flips at step 2 — tokens agree 1/9, the two
> same-context vectors read `max |Δlogit|` **1.0006 / 0.9846** with `|Δ|` at the f32 argmax
> **0.1489 / 0.0089**, and the cross-context tail reads **18.956** — so the pre-fix gate failed
> `rc=101` at the argmax assert, while the same source on `dgxspark` (aarch64, GB10) agreed 9/9
> (CPU 1.450 / 0.412, CUDA 1.521 / 0.481) and passed. The gate now evaluates both bounds over the
> **pre-divergence window** — the logit vectors computed from the same context,
> `in_class = min(agreeing greedy tokens + 1, steps + 1)` — and reports the divergence point and
> the cross-context tail as diagnostics (never asserted). **Both boxes pass for both
> configurations**: GB10 1/0 ×2 (0.5B and Qwen3), nuc11 1/0 ×2, each with both arms; the Qwen3
> nuc11 CPU arm shows `in_class = 2` (matched 1/9) with the tail reported. No engine, kernel, KV
> format, config or launch changed, and the pre-divergence steps are in class on both boxes: the
> recorded flip is a near-tie continuation difference, not a CPU packed-KV discrepancy (the issue's
> decision rule first arm).
> **Commit**: PR [#1214](https://github.com/yusiwen/minfer/pull/1214) merged as `cdda39fb` (rebase):
> code + tests `871679d3`, docs `cdda39fb` (rebased onto master `55309193`; initial verification ran
> on base `abdc650f`). **ADR**: none — a
> test-gate comparison window; no contract, format, default or kernel change. **Date**: 2026-12-29,
> re-verified 2026-12-30 on master `55309193`. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0,
> driver 580.196.11) and `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86 visible; the CPU arm is the one
> that flips, the CUDA arm is run on both boxes; CUDA 12.8.93, driver 595.112.13).
> **Issue**: [#1157](https://github.com/yusiwen/minfer/issues/1157) (filed from record
> [222](./222-hd128-packed-hybrid.md) §"Packed tolerance gate"); unblocked for a PR by
> [record 241](./241-metal-trigger-model-graph-tests.md) (#1179 narrowed the MacBook-gate trigger to
> `src/models/*/graph.rs`, so this test-only range now classifies `metal=false`).

## 1. Background — the gate's whole-vector bound across a continuation flip

The C4 packed-KV real-model gate compares two engines loaded from the same GGUF, one resolved for
`f32` and one for `q8_0`, over a 5-token prompt and 8 greedy steps (9 logit vectors each, both arms:
CPU with `--gpu-layers 0` and, on a CUDA build, the device). It asserts two named bounds, meant to be
a gross-error detector for the packing (a wrong row width or byte order is off by orders of
magnitude):

- `|Δ|` at the **f32** reference's argmax ≤ 1.0 (the decoding-relevant error);
- over the whole logit vector, `max |Δlogit|` ≤ 4.0 (the tail).

The two runs do not share a generated sequence: each step feeds its own argmax. The bound is only
meaningful while the two continuations agree — `logits[j]` is computed from the prompt plus the
first `j` generated tokens, so once a token differs at index `i`, every vector from `j = i + 1` on is
a comparison of two different contexts. The original comment also said the class had been measured
"on the 0.5B Q4_0 and on Qwen3-0.6B Q8_0", implying the whole-vector bound held on both.

Record 222 recorded the failure on nuc11: with the Qwen3-0.6B Q8_0 override, the **CPU** arm fails
while GB10 passed the same source; the CUDA arm on nuc11 was never reached because the CPU arm
aborted first. The #1157 ticket asked to decide whether this is a real x86_64 CPU discrepancy or a
gate that evaluates its bound across a continuation flip, and its acceptance allowed either (a) the
gate passing on both boxes with a named, pre-registered reason and the pre-divergence class asserted,
or (b) failing for that named reason. The pre-registration on the issue wrote the in-class rule, the
expectations for both boxes, the mutation, and the decision rule before any change: if the
pre-divergence window passes on both boxes while the whole-vector mutation reproduces the nuc11 red,
the issue closes as "gate corrected; no CPU discrepancy"; if any pre-divergence step on nuc11 itself
exceeded the bounds, it is a real discrepancy and the issue stays open.

The branch then sat parked for a day: its 7-path range touches `src/models/qwen2/graph/tests/cuda_kv.rs`,
which the MacBook-gate classifier treated as a Metal trigger (`metal=true`, #678), so
`check_pr_body` demanded a MacBook record while the MacBook is unreachable. [#1179](https://github.com/yusiwen/minfer/issues/1179)
(record [241](./241-metal-trigger-model-graph-tests.md)) narrowed the trigger to the documented
`src/models/*/graph.rs` list; this range now classifies `metal=false` and the PR opens.

## 2. What changed — one test file, no engine code

`src/models/qwen2/graph/tests/cuda_kv.rs` only (one commit `871679d3`, the branch's original two
commits rebased onto master `55309193` and squashed):

- `in_class = (matched + 1).min(l_ref.len())` where `matched` is the leading greedy-continuation
  agreement (`t_ref[i] == t_q8[i]`). With `matched = 1` (nuc11 Qwen3 CPU) that is the prompt vector
  plus the first decode vector; with all tokens agreeing it is every vector; with the first token
  flipping it is the prompt vector alone.
- Both class bounds are asserted over `0..in_class` only: `at_argmax_in_class ≤ 1.0` and
  `worst_in_class ≤ 4.0`. The per-step deltas and argmax deltas are still printed for all steps, and
  the cross-context range is named with its max (`worst_cross`, e.g. 18.956 on nuc11 Qwen3), reported
  and never asserted.
- The test's doc comment now states the pre-divergence rule and the x86_64 Qwen3 step-2 flip
  (#1157) instead of implying the whole-vector bound holds on Qwen3 everywhere; the inline assertion
  comments record the same and keep the `S2` query-quantization delta (`MINFER_NO_FUSED_Q8_KV=1`).
- The shift arm is unchanged: it already asserts only the **first** decode step after the `kv_rm`
  shift (later steps are a different generated sequence) with its own bounds (argmax ≤ 2.0,
  tail ≤ 8.0). No new test, no ignored-count change, no new file, no `allow(dead_code)`, no launch
  site, no config, no env var, no kernel or KV-format change. The 0.5B default gate keeps every
  bound it had (all 9 vectors are same-context and all are asserted).

## 3. Device runs — before and after

Run command on both boxes (the ignored lib gate):
`MINFER_C4_MODEL=~/.cache/minfer/models/hf/Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf cargo test --release --features cuda --lib a_packed_kv_cache_answers_like_the_f32_one -- --ignored --test-threads=1 --nocapture`
(with `CUDA_VISIBLE_DEVICES` pinned to a GPU UUID).

**Initial verification (2026-12-29)**: pre-fix master `abdc650f`; post-fix the branch's original
head (rebased as `871679d3`).

| box / config | arm | pre-fix | post-fix (in-class vectors, matched, max Δlogit, argmax) |
|---|---|---|---|---|
| GB10, 0.5B default | CPU | pass (9/9) | **pass**: 9 vectors, 9/9, 3.029 / 0.646 |
| GB10, 0.5B default | CUDA | pass (9/9) | **pass**: 9 vectors, 9/9, 2.475 / 0.396 |
| GB10, Qwen3-0.6B Q8_0 | CPU | pass (9/9) | **pass**: 9 vectors, 9/9, 1.450 / 0.412 |
| GB10, Qwen3-0.6B Q8_0 | CUDA | pass (9/9) | **pass**: 9 vectors, 9/9, 1.521 / 0.481 |
| nuc11, 0.5B default | CPU | pass (9/9) | **pass**: 9 vectors, 9/9, 3.100 / 0.486 |
| nuc11, 0.5B default | CUDA | pass (9/9) | **pass**: 9 vectors, 9/9, 2.509 / 0.466 |
| nuc11, Qwen3-0.6B Q8_0 | **CPU** | **FAIL** `rc=101` at the argmax assert: per-step argmax `[0.149, 0.009, 11.490, …]`, tokens 1/9, max 18.956 | **pass**: 2 vectors, 1/9, **1.001 / 0.149** (steps 1.001 and 0.985; argmax 0.149 and 0.009)
| nuc11, Qwen3-0.6B Q8_0 | CUDA | not reached before the CPU abort | **pass**: 9 vectors, 9/9, 1.481 / 0.409 |

### 3.1 Re-verification on master `55309193` (2026-12-30)

The fix was re-run after the #1179 rebase on the current master, same command and pinned UUIDs,
source `871679d3`:

| box / config | arm | result (in-class vectors, matched, max Δlogit, argmax) |
|---|---|---|
| GB10, 0.5B default | CPU | **pass**: 9 vectors, 9/9, 3.0289202 / 0.64604187 |
| GB10, 0.5B default | CUDA | **pass**: 9 vectors, 9/9, 2.4747934 / 0.39645767 |
| GB10, Qwen3-0.6B Q8_0 | CPU | **pass**: 9 vectors, 9/9, 1.4504385 / 0.4115429 |
| GB10, Qwen3-0.6B Q8_0 | CUDA | **pass**: 9 vectors, 9/9, 1.5208993 / 0.48078728 |
| nuc11, 0.5B default | CPU | **pass**: 9 vectors, 9/9, 3.1003125 / 0.48594093 |
| nuc11, 0.5B default | CUDA | **pass**: 9 vectors, 9/9, 2.5090828 / 0.46619225 |
| nuc11, Qwen3-0.6B Q8_0 | **CPU** | **pass**: 2 vectors, 1/9, **1.0006194 / 0.14891434** (in-class steps 1.0006194 and 0.98463774; argmax 0.14891434 and 0.008918762); cross-context vectors 2..9 max \|Δ\| **18.956339**, reported, not asserted |
| nuc11, Qwen3-0.6B Q8_0 | CUDA | **pass**: 9 vectors, 9/9, 1.4808788 / 0.40873718 |

The `1/9` token agreement is the recorded near-tie: on nuc11's CPU arm the two engines' greedy
argmax flips at generated token index 1 (logit vector 2), so the gate now asserts the two vectors
that share the prompt context (1.001 / 0.985 — inside the 1.0 argmax and 4.0 tail bounds) and names
the cross-context tail (18.956) without letting it fail a valid comparison. The CUDA arm on nuc11
(measured for the first time on 2026-12-29, since the CPU arm used to abort first) agrees 9/9 and is
inside both bounds; GB10 passes both arms and both configs as before.

The shift arm was also re-run on all four configs (reported, first step asserted as before):
GB10 0.5B CPU 2.466 / 0.064, CUDA 2.859 / 0.646; GB10 Qwen3 CPU 3.613 / 0.253, CUDA 2.979 / 0.168;
nuc11 0.5B CPU 2.901 / 0.323, CUDA 2.461 / 0.042; nuc11 Qwen3 CPU 3.404 / 0.224, CUDA 3.094 / 0.224
— all inside the shift bounds (argmax ≤ 2.0, tail ≤ 8.0) on both boxes.

**Verdict on the issue's decision rule**: all four configurations pass 1/0 on both boxes, the
pre-divergence steps on nuc11 are inside the class, and the whole-vector assertion (mutation 1
below) still reproduces the pre-fix nuc11 red. The issue closes as "gate corrected; no CPU
discrepancy"; the x86_64/aarch64 difference is a near-tie greedy flip, not a packed-KV defect.

## 4. Mutation evidence

Mutations re-run on master `55309193` + `871679d3`:

- **Mutation 1 — remove the pre-divergence window** (`in_class = l_ref.len()`, i.e. the pre-fix
  whole-vector comparison) on nuc11: the Qwen3-0.6B Q8_0 gate **FAILED** `rc=101` at the argmax
  assert, `[cpu] packed vs f32 at the argmax over the 9 same-context step(s): 13.777618 (all steps:
  [0.14891434, 0.008918762, 11.490274, 10.341377, 7.9565544, 13.777618, 11.264929, 12.992781,
  10.250655]; matched 1/9 tokens)` — `0 passed; 1 failed`; source restored, the suite rebuilt it and
  the Qwen3 gate returned to 1/0 (`in_class = 2`, 1.0006194 / 0.14891434). GB10 is insensitive to
  this mutation (9/9 agreement) — which is why a GB10-only run could never have caught the gate's
  window bug.
- **Mutation 2 — tighten the pre-divergence tail bound** (`worst_in_class <= 4.0` → `<= 1.0`) on
  GB10: the 0.5B default gate **FAILED** at `[cpu] packed vs f32 logits over the 9 same-context
  step(s): max |Δ| = 3.0289202 of a 37.786037 spread (cross-context tail 0, reported; matched 9/9
  tokens)` (rc=101); restored to 1/0. The in-class assertions are live and still enforce the class.
- The pre-fix red on nuc11 is itself the before/after witness: the old test binary on the old source
  fails exactly as mutation 1 does.

## 5. Verification

- **Focused runs** (`871679d3`, 2026-12-30): GB10 0.5B 1/0, GB10 Qwen3 1/0, nuc11 0.5B 1/0, nuc11
  Qwen3 1/0; both arms (CPU + CUDA) in each run; logs in `~/.cache/minfer/1157/logs/r29-*.log` and
  `~/.cache/minfer/1157/logs/nuc11/` (`~/.cache/minfer/1157/logs/pre-*` hold the 2026-12-29
  pre-fix evidence).
- **CUDA suite (GB10)**: `scripts/cuda_test.sh --no-fail-fast` → engine lib **751 / 0 / 23**, all
  targets **965 / 0 / 64** (CLI bin 168 / 0 / 35, integration 46 / 0 / 6) — unchanged, as no test
  was added and the ignored gate is outside the wrapper's default run.
- **CUDA suite (nuc11)**: `scripts/cuda_test.sh --no-fail-fast` → engine lib **753 / 0 / 24**, all
  targets **967 / 0 / 65** (CLI bin 168 / 0 / 35, integration 46 / 0 / 6) — unchanged.
- **CPU suite (GB10 aarch64)**: `cargo test --release` → unit **743 / 0 / 49** (lib 575 + bin 168),
  integration **46 / 0 / 6**, total 789 / 0 / 55 — unchanged (separate `cpu-target` dir).
- **Formatting**: `rustfmt` 1.97.1/1.100.1 clean on the changed file; `git diff --check` clean.
- **Docs**: record 242, SUMMARY/index, `docs/TEST-BASELINES.md` + `scripts/test-baselines.toml`
  device-run notes (no count move), record 222's `#1157` pointer now names record 242; the full doc
  gate set (links, anchors, pins, hashes, counts, includes, copies, citations, status, baselines,
  build_book + links/coverage, figures, ADR, env vars, support matrix, dead-code annotations) runs in
  the PR's `check-docs`.
- **No benchmark window**: no throughput or memory claim; no `README`/SVG/tolerance-note change; no
  fixture, no launch-site fixture change, no ADR.
- **Classifier**: `classify_changes.py --base origin/master` on this range → `metal=false` (was
  `metal=true` before #1179); `decision_surface=false`; `doc_cited` false (no live doc anchors a
  changed file).

## 6. Scope and lessons

- **Scope**: one ignored test file (`src/models/qwen2/graph/tests/cuda_kv.rs`), record 242,
  SUMMARY/index, TEST-BASELINES + toml notes, one pointer in record 222. No engine, kernel,
  KV-format, allocator, loader, config or env change; no new test or count move.
- **Lessons**:
  1. **A two-continuation tolerance gate needs a comparison window.** Asserting a whole-vector bound
     after the two greedy arms have picked different tokens is a bound on nothing: a near-tie flip
     turns a 1.0-class difference into an 18.96 "gross error". The window is `min(agreeing tokens +
     1, steps + 1)`; the prompt vector is always in it, so a first-token flip still checks the class
     on the prompt.
  2. **A gate that passes on one architecture can hide a context bug on another.** GB10 agreed 9/9
     and never exercised the divergence path; the mutation that removes the window is invisible
     there. The x86_64 box caught it, the pre-registered decision rule then separated "packed-KV
     defect" from "greedy near-tie" cleanly (pre-divergence steps in class), and the CUDA arm — never
     reached before — passes on nuc11.
  3. **Keep the diagnostics loud.** The cross-context tail (18.956) and the divergence step stay in
     the log, so the gate still shows the flip without failing; the doc comment now names the x86_64
     Qwen3 flip so a later reader does not read the class as holding across divergence.
  4. **Pre-registering the decision rule made the closure defensible.** The issue allowed "pass on
     both boxes" or "fail with a named reason"; writing the in-class rule and the mutation before
     touching the test is what makes the first arm a measurement instead of a loosened bound.
  5. **A gate's trigger list is part of the gate.** This test-only fix sat parked from 2026-12-29 to
     2026-12-30 for a MacBook record it never needed: the classifier matched the *test* file as a
     Metal trigger. #1179 (record 241) narrowed the trigger to the documented `src/models/*/graph.rs`
     list; the range now classifies `metal=false` and re-verification on the new master reproduced
     every number. Check that a gate's evidence requirement targets the paths it was written for.

← [229 · #1117: Q8_0 prefill-plane device gate](./229-q80-prefill-plane-device-gate.md) ·
[Index](./index.md) · [#1157](https://github.com/yusiwen/minfer/issues/1157)
