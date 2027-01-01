# 229 · #1117 — the Q8_0 prefill planes are built only where the MMQ prefill path can read them

> **Result**: `q80_pad48` and `q80_kmajor` are read only by the Q8_0 **prefill** MMQ path
> (`prefill_mmq`, `q80_panel_consumer_ready`). On a non-MMQ tier (Turing/sm_75, `tier_mmq = false`)
> and under `MINFER_MMQ=0`, prefill runs `prefill_gemm_f16` instead, so those two planes were dead
> weight inside the same per-load optional-plane cap the decode `q80_p32` planes need. A pure
> predicate `q80_prefill_planes_admitted(q80_planes, mmq_active) = q80_planes && mmq_active` now
> gates the pair at registration on `cuda.mmq_active()`; the decode `q80_p32` plane keeps its
> #1116 type/consumer rule on every tier because the Q8_0 decode MMVQ arm still runs on Turing and
> under `MINFER_MMQ=0`. **Plane census on three cards** (`scripts/bench_cells/1117-q80-prefill-planes.toml`,
> baseline master `04eb0b4c` vs candidate, each load's structured `optional_planes`):
> - **GB10 (MMQ tier, default env)**: unchanged — 7B Q8_0 **394** admitted (`q80_p32` 197 +
>   `q80_pad48` 197), 0.6B **253** (`q80_p32` 56 + `q80_pad48` 197), 0 skipped both arms;
>   `MINFER_MMQ=0`: baseline 394 / 253 → candidate **197 / 56 `q80_p32`**, both prefill families
>   dropped; the `MINFER_MMQ_Q80_PAD48=0` (kmajor) arm is gated too.
> - **A2000 (sm_86, 662.9 MiB cap)**: default identical (7B **14** = `q80_p32` 8 + `q80_pad48` 6,
>   380 skipped; 0.6B 253 / 0 skipped); `MINFER_MMQ=0`: 7B **14 → 12** (`q80_p32` 8 → **12**, pad48
>   6 → 0, skipped 380 → 185), kmajor arm **18 → 12**, 0.6B **253 → 56**.
> - **2080 Ti (Turing sm_75, 8,192.9 MiB cap — the issue's target)**: 7B default **178 → 197**
>   `q80_p32`, **skipped 216 → 0**; baseline admitted 90 `q80_p32` + 88 `q80_pad48` and its first
>   `q80_p32` skip was `blk.12.attn_output.weight` (first `q80_pad48` skip
>   `blk.12.attn_q.weight`), confirming the issue's derived `blk.12` prediction; the candidate
>   holds all 197 decode planes in **7,164.2 MiB** of the 8,192.9 MiB cap vs the baseline's
>   8,192.6 MiB (−1,030.2 MiB). 0.6B: **253 → 56** `q80_p32`; kmajor arm **215 → 197**, 0 skipped.
> **No kernel, layout, config default or throughput claim changed** — the only new runtime behaviour
> is which planes are registered at load, so README / SVG and the tolerance note are unchanged.
> **Commit**: PR [#1175](https://github.com/yusiwen/minfer/pull/1175) merged as `e52c06f8` (rebase):
> fixture `8d2ff607` (pre-registered census), code + tests `641eb60e`, rustfmt `14fbe679`, docs
> `d09fb9e2`, dead-code baseline `e52c06f8`. **ADR**: none —
> this is the existing device/consumer-aware optional-plane admission rule
> ([ADR-0035](../adr/0035-the-q4k-dsc-plane-admission-is-two-gates.md),
> [ADR-0038](../adr/0038-the-per-tensor-registration-dispatch-is-one-shared-rule.md),
> [ADR-0085](../adr/0085-the-q5k-dsc-plane-is-matmul-only-and-stays-opt-in.md),
> [ADR-0086](../adr/0086-the-q4k-decode-dense-split-plane-is-built-on-the-measured-gb10-tier-only.md))
> applied to the two Q8_0 prefill planes; no new contract, format, default or rejection.
> **Date**: 2026-12-29. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver 580.196.11) and
> `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86 and RTX 2080 Ti 22 GB sm_75, CUDA 12.8.93, driver
> 595.112.13). **Issue**: [#1117](https://github.com/yusiwen/minfer/issues/1117) (follow-up to
> [#1116](https://github.com/yusiwen/minfer/issues/1116), record [206](./206-q80-plane-consumer.md);
> the sibling lifecycle bug #1118 is record [213](./213-q80-plane-lifecycle.md)).

## 1. Background — two prefill planes with a device-only consumer

#1116 (record 206) made the Q8_0 optional planes type- and MatMul-consumer-aware but left the
device axis open. The three Q8_0 planes do not share a consumer set:

| plane | lookup | consumer | runs on a non-MMQ tier / `MINFER_MMQ=0`? |
|---|---|---|---|
| `q80_p32` | `CudaState::q80_p32_planes(wptr)` | Q8_0 **decode** MMVQ, `nt = 1` and `2..8` | **yes** — the decode MMVQ arm is used on Turing and under `MINFER_MMQ=0` |
| `q80_pad48` | `CudaState::q80_pad48_plane(wptr, od, id)` | Q8_0 **prefill** panel/wide (`prefill_mmq.rs`) and `q80_panel_consumer_ready` | **no** — prefill runs `prefill_gemm_f16` |
| `q80_kmajor` | `CudaState::q80_kmajor_plane(wptr)` | Q8_0 generic prefill MMQ when pad48 is absent | **no** — same |

`register_cuda_weight` called `register_weight_q80_pad48` / `register_weight_q80_kmajor` for every
Q8_0 MatMul weight whenever the config permitted, regardless of `cuda.mmq_active()`. The
`q80_pad48` / `q80_kmajor` pair therefore consumed the per-load optional-plane budget
(`plane_budget_ok`, `docs/MEMORY-POLICY-DESIGN.md` §1.1) on loads where no prefill kernel could
read them.

The issue carried the derived admission replay for Qwen2.5-7B Q8_0 on the 2080 Ti: after #1116 the
freed budget went into useful block `q80_p32` (+561.5 MiB) **and dead block `q80_pad48`
(+771.5 MiB)**, moving the first skips to `blk.12`. The baseline arm of this window reproduces that
prediction exactly: the first `q80_p32` skip is `blk.12.attn_output.weight` and the first
`q80_pad48` skip is `blk.12.attn_q.weight` (§3.3).

## 2. Change, tests and mutation

- **`src/models/weight_reg.rs`**: a pure predicate
  `q80_prefill_planes_admitted(q80_planes: bool, mmq_active: bool) -> bool { q80_planes && mmq_active }`
  (CPU-testable, like `q4k_dsc_plane_admitted` / `q5k_dsc_plane_admitted`). In
  `register_cuda_weight` the `q80_p32` registration stays under `if q80_planes` (the #1116
  type/consumer decision); the `q80_pad48` / `q80_kmajor` pair moves under
  `if q80_prefill_planes_admitted(q80_planes, cuda.mmq_active())`. `cuda.mmq_active()` is the
  resolved tier MMQ flag × `MINFER_MMQ`, so the gate covers both the Turing tier and the
  `MINFER_MMQ=0` opt-out on an MMQ card without a second switch. No new env var.
- **`src/models/weight_reg/tests.rs`**: pure test
  `q80_prefill_planes_require_an_mmq_prefill_device` pins the truth table (Q8_0 MatMul + MMQ →
  admitted; Q8_0 MatMul + non-MMQ / `MINFER_MMQ=0` → not; embedding-only or non-Q8_0 → not even on
  an MMQ device, the #1116 part unchanged).
- **`src/cuda/q80_plane_lifecycle_tests.rs`**: device test
  `q80_prefill_planes_are_mmq_device_gated_at_registration` drives the real
  `register_cuda_weight` with a synthetic Q8_0 weight and checks the registered sibling names
  (`{name}\x01p32`, `\x01pad48`, `\x01kmaj`) in six arms: default, `MINFER_MMQ=0`,
  `MINFER_MMQ=0 + MINFER_MMQ_Q80_PAD48=0` (the kmajor fall-through), the MMQ-on kmajor positive
  control, `MINFER_NO_Q80_P32=1` with MMQ on, and both switches off. Expectations are written
  against the device's resolved `tier_mmq`, so the same test runs on an MMQ card (GB10, A2000) and
  on a non-MMQ card (2080 Ti); the nuc11 runs in §4 are the non-MMQ branch's real-device evidence.
- **`scripts/bench_cells/1117-q80-prefill-planes.toml`**: a plane-admission census, not a
  throughput window: five cells × baseline/candidate, 1 rep × 1 round, decode `minfer_n=1`, f16
  key-value (KV), recording each load's `optional_planes` (admitted/skipped, families, first
  skipped tensor, load bytes). No bars, no identity hash, no nsys expects and no
  `require_zero_plane_skips`: a constrained card legitimately skips planes under its cap. Committed
  as `8d2ff607` before the candidate binary and the census; expectations posted on #1117.
- **Docs**: `docs/MEMORY-POLICY-DESIGN.md` (consumer/type-aware paragraph, the three Q8_0 rows, the
  post-table note), `docs/CUDA-BACKEND-DESIGN.md` (registration list: p32 on every tier, the
  prefill pair only where `cuda.mmq_active()`), and three `CUDA-BACKEND-DESIGN.md` line anchors
  shifted by the +2-line edit in `docs/ARCHITECTURE-ROADMAP.md` (§4).
- **Mutation 1** — making `q80_prefill_planes_admitted` ignore `mmq_active` (`q80_planes` only)
  fails **both** tests: `q80_prefill_planes_require_an_mmq_prefill_device` and the device test at
  "MINFER_MMQ=0 keeps q80_p32 and builds no prefill plane" (`0 passed; 2 failed`); restored.
- **Mutation 2** — bypassing the call-site gate (`if q80_planes` for the prefill pair) leaves the
  pure test green and fails the device test at the same assertion (`1 passed; 1 failed`); restored,
  focused tests back to `2 passed; 0 failed`.

## 3. Plane census — three cards, before/after

Baseline binary = master `04eb0b4c`; candidate = this branch's `641eb60e`. One `minfer bench -o json`
load per arm; the table reports the load's `optional_planes` snapshot. No throughput bar is claimed:
the cells ran a single 1-token decode as a load smoke check, and the 1-token timings in the cell
logs are not compared.

### 3.1 GB10 (sm_121, MMQ tier) — the control

All five cells are 0 skipped both arms (cap ≈ 20–27 GB depending on free memory; the census records
each arm's `cap_bytes`). Default env must be identical (the MMQ prefill path still reads both
planes); `MINFER_MMQ=0` must drop the pair.

| cell | env | baseline admitted | candidate admitted |
|---|---|---|---|
| `1117-7b-q80-default` | default | 394 (`q80_p32` 197, `q80_pad48` 197), 0 skipped | **394 (197 + 197), 0 skipped** |
| `1117-7b-q80-mmmq0` | `MINFER_MMQ=0` | 394 (197 + 197), 0 skipped | **197 (`q80_p32` 197), 0 skipped** |
| `1117-7b-q80-mmmq0-kmajor` | `MINFER_MMQ=0`, `MINFER_MMQ_Q80_PAD48=0` | 394 (`q80_kmajor` 197, `q80_p32` 197), 0 skipped | **197 (`q80_p32` 197), 0 skipped** |
| `1117-06b-q80-default` | default | 253 (`q80_p32` 56, `q80_pad48` 197), 0 skipped | **253 (56 + 197), 0 skipped** |
| `1117-06b-q80-mmmq0` | `MINFER_MMQ=0` | 253 (56 + 197), 0 skipped | **56 (`q80_p32` 56), 0 skipped** |

Plane bytes from the same snapshots: 7B `MINFER_MMQ=0` `used_bytes` **18,117,607,424 → 7,512,178,688**
(−10,605,428,736 B = −10,114.1 MiB); 0.6B `MINFER_MMQ=0` **1,049,952,256 → 155,975,680**
(−893,976,576 B = −852.6 MiB); default arms unchanged. The Q8_0 prefill path on GB10 still has
both planes in the default configuration, so no consumed plane disappeared on an MMQ card.

### 3.2 A2000 (sm_86, MMQ tier, cap 695,117,824 B = 662.9 MiB)

The A2000 resolves `mmq = true`, so its default arms must be identical; only the `MINFER_MMQ=0`
opt-out exposes the gate. With pad48 gone the same cap carries more block `q80_p32` planes.

| cell | env | baseline admitted | candidate admitted | baseline skipped | candidate skipped |
|---|---|---|---:|---:|---:|
| `1117-7b-q80-default` | default | 14 (`q80_p32` 8, `q80_pad48` 6) | **14 (8 + 6)** | 380 (`q80_p32` 189, `q80_pad48` 191) | **380** |
| `1117-7b-q80-mmmq0` | `MINFER_MMQ=0` | 14 (8 + 6) | **12 (`q80_p32` 12)** | 380 | **185 (`q80_p32` 185)** |
| `1117-7b-q80-mmmq0-kmajor` | `MINFER_MMQ=0`, `MINFER_MMQ_Q80_PAD48=0` | 18 (`q80_p32` 10, `q80_kmajor` 8) | **12 (`q80_p32` 12)** | 376 | **185** |
| `1117-06b-q80-default` | default | 253 (56 + 197), 0 skipped | **253 (56 + 197), 0 skipped** | 0 | **0** |
| `1117-06b-q80-mmmq0` | `MINFER_MMQ=0` | 253 (56 + 197), 0 skipped | **56 (`q80_p32` 56), 0 skipped** | 0 | **0** |

On the 7B `MINFER_MMQ=0` arm the useful decode family grows **8 → 12** and the first `q80_p32` skip
moves from `blk.0.ffn_gate.weight` (baseline) to `blk.0.ffn_up.weight` (candidate); the kmajor arm
does the same (10 → 12). `used_bytes` stays at the cap: 693,862,400 (or 694,091,776 with kmajor)
baseline, 694,091,776 candidate; the change buys decode planes, not headroom. A2000 default is
untouched because its tier reads the prefill planes.

### 3.3 2080 Ti (Turing sm_75, non-MMQ tier, cap 8,592,812,032 B = 8,192.9 MiB) — the issue's target

Turing resolves `mmq = false` (`cuda.mmq_active()` is false in the default env too), so default and
`MINFER_MMQ=0` cells behave the same. This is the card where the dead `q80_pad48` admission was
displacing decode planes.

| cell | env | baseline admitted | candidate admitted |
|---|---|---|---|
| `1117-7b-q80-default` | default | 178 (`q80_p32` 90, `q80_pad48` 88), 216 skipped | **197 (`q80_p32` 197), 0 skipped** |
| `1117-7b-q80-mmmq0` | `MINFER_MMQ=0` | 178 (90 + 88), 216 skipped | **197 (`q80_p32` 197), 0 skipped** |
| `1117-7b-q80-mmmq0-kmajor` | `MINFER_MMQ=0`, `MINFER_MMQ_Q80_PAD48=0` | 215 (`q80_p32` 108, `q80_kmajor` 107), 179 skipped | **197 (`q80_p32` 197), 0 skipped** |
| `1117-06b-q80-default` | default | 253 (`q80_p32` 56, `q80_pad48` 197), 0 skipped | **56 (`q80_p32` 56), 0 skipped** |
| `1117-06b-q80-mmmq0` | `MINFER_MMQ=0` | 253 (56 + 197), 0 skipped | **56 (`q80_p32` 56), 0 skipped** |

The 7B default baseline records **first `q80_p32` skip `blk.12.attn_output.weight`** and **first
`q80_pad48` skip `blk.12.attn_q.weight`** — the `blk.12` position the issue predicted from the
#1038 replay; the kmajor arm's first skips are `blk.15.attn_q.weight` for both families. The
candidate admits **all 197** Q8_0 MatMul tensors' `q80_p32` planes (28 layers × 7 + `output.weight`)
and records **zero** skips. The dead prefill pair did not merely let a few more p32 blocks in; it
was enough to keep the last 19 p32 blocks out. Plane bytes: `used_bytes` **8,592,424,960 →
7,512,178,688** (−1,080,246,272 B = −1,030.2 MiB; kmajor arm 8,592,310,272 → 7,512,178,688) against
the 8,192.9 MiB cap, so the candidate still has ~1,028.7 MiB of headroom instead of sitting at the
cap. The 0.6B (tied embeddings, 253 planes) fits either way; the gate halves its plane count to 56.

## 4. Verification

- **Focused tests (GB10)**: `cargo test --release --features cuda --lib q80_prefill_planes -- --nocapture
  --test-threads=1` — **2 passed / 0 failed** (the pure predicate and the device-registration gate);
  all `q80_` tests 23 passed / 0 failed / 1 ignored.
- **Non-MMQ and second-MMQ device runs (nuc11)**: the same focused test on the A2000 (`CUDA_VISIBLE_DEVICES`
  = its UUID; tier Ampere, `mmq true`) reading **2 / 0**, and on the 2080 Ti (UUID; tier Turing,
  `mmq false`) reading **2 / 0** — the latter exercises the non-MMQ expectation branch end to end.
- **CUDA suite (GB10)**: `scripts/cuda_test.sh --no-fail-fast` — engine lib **732 / 0 / 23**, all
  targets **946 / 0 / 64** (CLI bin 168 / 0 / 35, integration 46 / 0 / 6); +2 tests over record 228.
- **CUDA suite (A2000)**: same wrapper on nuc11 — engine lib **734 / 0 / 24**, all targets
  **948 / 0 / 65** (CLI bin 168 / 0 / 35, integration 46 / 0 / 6); measured, not derived.
- **CPU suite**: `cargo test --release` — unit **740 / 0 / 49** (lib 572 + CLI bin 168), integration
  **46 / 0 / 6**; the one platform-neutral test is the pure predicate.
- **Real-model gates**: `FEATURES=cuda scripts/real_model_gates.sh` — **35 / 0** on the 0.5B
  configuration and **35 / 0** on the Qwen3-0.6B Q8_0 configuration (f16 KV).
- **issue162**: `MINFER_TEST_ISSUE162=1 cargo test --release --features cuda --lib cuda_issue162` —
  **5 / 0**, launch-site audit **201 / 201** (no launcher changed).
- **compute-sanitizer**: `--tool memcheck` on the `q80_prefill_planes` tests — **2 / 0**, **0 errors**.
- **Fixture/selftest**: `python3 scripts/bench_matrix.py --selftest` — **92 PASS / 0 FAIL**; the new
  `1117-q80-prefill-planes.toml` parses as 5 cells and ran on all three cards.
- **Doc gates** (run on the branch): links, line anchors, pins 16/16, anchor drift (three
  `CUDA-BACKEND-DESIGN.md` anchors in `ARCHITECTURE-ROADMAP.md` re-pointed by the +2-line shift),
  hashes, counts, includes, code copies, citations/status, baselines, support matrix, env vars,
  build_book + book links/coverage, figures, dead-code annotations, `git diff --check` — all green;
  see the PR CI. `check_doc_pins` pins 06/14/15 were re-pointed to the branch commit because
  `src/models/weight_reg.rs` and `src/cuda/q80_plane_lifecycle_tests.rs` changed.

## 5. Scope, follow-ups, lessons

- **Scope**: one pure predicate + one call-site gate in `src/models/weight_reg.rs`; two tests (one
  platform-neutral, one CUDA-gated device test); one census fixture; docs (MEMORY-POLICY rows +
  note, CUDA-BACKEND registration list, three anchors, SUMMARY/index, baselines); record 229. **No
  kernel, layout, launch condition, config default or env var changed; no README/SVG/tolerance-note
  change** because no throughput or memory headline moved (the plane census is the claim, the
  default-MMQ arms are the control). No ADR: the admission rule already exists (#1031/#1116,
  ADR-0035/0038/0085/0086); this extends it with the device axis.
- **Follow-ups**: the remaining Q8_0 decode gap is tracked on **#1135** and **#1142**; **#1170** is
  the A2000 7B default prefill BT kernel gap; **#1151** stays open for the `od=1024` residual
  (record 228); **#1157**, **#1155**, **#1153**, **#856**, **#1112**, **#1115** are unchanged. The
  other prefill-only optional planes already carry the device gate (#1031's Q5_K `W_dsc` checks
  `cuda.mmq_active()`; `q4k_dsc` is prefill raw-NB, see record 62); `q80_p32` is decode and must
  stay ungated on non-MMQ tiers. A future change that adds a decode Q8_0 consumer on another card
  extends that rule, not this gate.
- **Lessons**:
  1. **The consumer axis has two halves.** #1116 fixed "which tensor type/role may build a plane";
     #1117 is the "which device can read it" half. A plane with a device-conditional consumer is
     dead weight on the other devices, and a shared per-load cap turns that dead weight into a
     measured loss of useful decode planes: the 2080 Ti did not just waste ~1 GiB, it skipped the
     last 19 `q80_p32` blocks.
  2. **The derived replay from the previous record was right — and the fix beat it.** Record 206
     predicted `blk.12`; the baseline census read exactly `blk.12.attn_output` /
     `blk.12.attn_q`. Once the dead pair was gone all 197 `p32` planes fit, so the prediction of
     "a few more blocks" undersold the effect.
  3. **A plane-admission change wants a census, not a bar.** The five cells are deterministic
     admissions; a throughput bar would have been noise (the decode path is unchanged). The
     default-env cells are the control that proves MMQ-tier plane sets did not regress, and the
     non-MMQ 2080 Ti is the only card where the fix changes the set.
  4. **Write the device test against the tier, not against GB10.** The six-arm test asserts
     `tier_mmq` for the device it runs on, which is why the same test passes on GB10/A2000 and
     provides the only non-MMQ branch evidence on the 2080 Ti.

← [228 · D3b (#1151): Q4_K decode dense split plane](./228-q4k-decode-dense-split-plane.md) ·
[Index](./index.md) · [#1117](https://github.com/yusiwen/minfer/issues/1117)
