# 209 · #1107 — Re-evaluate the `nt == 1` decode MMVQ shape gates (GB10 + A2000): per-type floors, tier-aware Q4_K

> **Result**: the four `nt == 1` decode MMVQ shape gates are re-measured per type on the current kernels
> and landed where they win. **Q8_0** (`id >= 256`), **Q5_K** and **Q6_K** (`od*id >= 100_000`) are
> global; the **Q4_K** floor is device-tier aware (GB10 256; every other tier keeps the 8e 2048) because
> A2000 measured **−8.2 %** for the lowered gate at id 1024 while GB10 measured **+6.2 %** alone and
> **+11.1 %** with Q6_K. GB10 formal decode gains: Qwen3-0.6B Q8_0 **+7.1 %**, Qwen3-0.6B Q4_K_M
> **+11.5 %**, 0.5B **+3.2 %**, 7B Q5_K_M **+11.9 %**; extra Qwen3 Q5_K_M / Q6_K
> **+20.8 % / +8.1 %**; decode controls 0.9965–1.0037×; prefill controls: 7B Q4_K_M pp2048
> clean null **0.9989×**, 0.6B Q8_0 pp2048 formal **0.9943×** (a ≥0.995 bar miss by 0.07 %; same-cell
> recheck **1.0004×**, not reproducible, ranges overlap — recorded as a formal miss, not a pass).
> A2000 formal gains: 0.6B Q8_0 **+19.7 %**, 0.6B Q4_K_M **+7.5 %** (Q6_K gate only),
> 0.5B **+6.5 %**, 7B Q5_K_M **+58.1 %**, Qwen3 Q5_K_M **+75.7 %**;
> controls ≥0.99×; prefill controls ≥0.99×. The issue's same-window ratio bars need the measured llama
> caveat: the llama binary is byte-identical to record 204's (`17a3e3ee…`), and same-window ratios
> move with window drift: Qwen3 Q8_0 **0.952×** passes while Qwen3 Q4_K_M **0.831×** (calibration
> 0.859×; same-window llama 366.0→379.4), 0.5B **0.894×** (calibration 0.895×; llama flat) and
> 7B Q5_K_M **0.937×** (calibration 0.931×; llama flat) miss the 0.85/0.90/0.95 ratio bars. Each
> miss's cause is separated in §4/§7; the pre-registered gain bars all pass and the misses are
> recorded, not reclassified.
> Correctness: gate-edge arms separated (f32 ref ~1e-7 vs q8 arm ~4e-3), max|Δlogit|/argmax/greedy
> calibration at the affected shapes, real-model gates, GB10 full CUDA suite + both real-model sets,
> and README/SVG refreshed from a new window. Seven model-boxes flip a greedy token at a near-tie
> (4 GB10: Qwen3 Q8_0 0.0232, Qwen3 Q5_K_M 0.0715, 0.5B 0.0868, 7B Q4_K_M 0.0071; 3 A2000: Qwen3 Q8_0
> 0.1082, 0.5B 0.1457, 7B Q4_K_M 0.00059). Two A2000 flips exceed ref margin 0.1, so **D3a's margin>0.1
> HARD rule is not protective for this q8-activation rounding class and is not met at the A2000 flips**;
> every flip still has ref margin < local Δ; true controls (7B Q4_0/Q8_0/14B) are bitwise. Root accepts
> this as an explicit **tolerance-class exception**, not a D3a HARD-gate pass. No new env, config,
> default, format or plane; `nt 2–8`, `nt >= 9` and the Q4_0 `nt == 1` gate are unchanged.
> **Date**: 2026-12-24. **Boxes**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0) and `nuc11btmi7`
> (x86_64, RTX A2000 12 GB, CUDA 12.8.93). **Base**: `ea7b714`. **Code**: `90cf4005` (gates) + `c750840`/`64720b5` (test-only: sound gate-edge arms,
> arm-aware fused-FFN reference, separation/literal pins) + `3c75504` (comment-only `common.cuh` gate-floor
> note); gate code unchanged. **Docs commits**: `ca51cd3` (record 209/README/docs batch), `423089c`
> (SHA fill), `a3ba098` (anchor re-points), plus the final doc-fix commit at the PR head.
> **Artifacts** (worktree-specific: independent clean builds of `64720b5` differ from these binaries by
> 32 B with identical toolchain metadata, so source commits + functional/performance replication are
> the audit basis): GB10 formal/README `13b61e14…` base / `977384ef…` candidate; A2000 formal
> `498cd684…` base / `8a80c7f4…` candidate; archived under `/tmp/1107/formal-bin/` (nuc11
> `/tmp/1107/bin/minfer-cand` was overwritten at 18:31:40 with `d3914714…` and is not a formal artifact).
> **Fixtures**: `scripts/bench_cells/1107-gates-{gb10,a2000}.toml` (calibration),
> `1107-{gb10,a2000}.toml` (formal), `readme-perf-gb10.toml` (README window). **Issues**:
> [#1107](https://github.com/yusiwen/minfer/issues/1107), follow-ups
> [#1108](https://github.com/yusiwen/minfer/issues/1108), [#1109](https://github.com/yusiwen/minfer/issues/1109),
> [#1110](https://github.com/yusiwen/minfer/issues/1110), [#1111](https://github.com/yusiwen/minfer/issues/1111),
> [#1124](https://github.com/yusiwen/minfer/issues/1124) (q4_K/q6_K f32 tail-mask gap, not touched here),
> [#1125](https://github.com/yusiwen/minfer/issues/1125) (A2000 full-suite/fresh-rmg order failures, pre-existing),
> [#1126](https://github.com/yusiwen/minfer/issues/1126) (A2000 template_e2e cudaErrorIllegalAddress, pre-existing),
> umbrella [#1105](https://github.com/yusiwen/minfer/issues/1105). **Pre-registration**:
> [#1107 comment](https://github.com/yusiwen/minfer/issues/1107#issuecomment-8027719093).

## 1. Protocol, fixtures and the window caveat

Baseline is master `ea7b714`; candidate is branch `exp/1107-mmvq-gates` at `90cf4005` (gates) plus
`c750840` and `64720b5` (test-only: sound gate-edge/partial-tail arms, arm-aware fused-FFN reference,
separation/literal pins) + `3c75504` (comment-only `common.cuh` gate-floor note); docs commits
`ca51cd3` (record 209/README/docs batch), `423089c` (SHA fill), `a3ba098` (anchor re-points) and the
final doc-fix commit at the PR head (record/README/docs only). Both boxes
built the baseline and the candidate from the same source trees (`cargo build --release --features cuda`,
Rust 1.97.1; GB10 CUDA 13.0, nuc11 CUDA 12.8.93). **Binary hashes are artifact-specific**: independent
clean builds of `64720b5` in separate worktrees differ from these artifacts by 32 bytes
(candidate `d494aea3…` vs `8a80c7f4…`; baseline `87c82040…` vs `498cd684…`, same rustc/CUDA targets/nvcc
metadata), so the source commits plus functional/performance replication are the audit basis. Formal
artifacts are archived in `/tmp/1107/formal-bin/` (GB10 `minfer-{base,cand}` `13b61e14…`/`977384ef…`,
A2000 `minfer-{base,cand}-a2000` `498cd684…`/`8a80c7f4…`), summaries/logs in
`/tmp/1107/formal-archive/`. The README window used the same GB10 candidate artifact `977384ef…`; nuc11
`/tmp/1107/bin/minfer-cand` was overwritten at 18:31:40 (`d3914714…`) and is not a formal artifact.
Reference: `llama-bench` at `ca3d5a3e1` — GB10 `/tmp/llama-ca3d5a3e1/build/bin/llama-bench` sha256
`17a3e3ee4d66…` (byte-identical to record 204's binary), nuc11
`/home/yusiwen/nuc11-1010/bin/llama-bench-ca3d5a3e1/llama-bench` sha256 `034cb5b0…`; every run
records `llama_build_commits_seen=[ca3d5a3e1]`.

Protocol (pre-registered): 5 strict alternating rounds × 3 reps, f16 KV (`MINFER_CACHE_TYPE=f16`),
`n_ctx=4096`, default env; decode = `tg128` (`minfer bench -p 0 -n 128`, `llama-bench -p 0 -n 128`),
prefill controls = `pp2048` (`minfer -p 2048 -n 0`); one minfer binary per arm per window; medians.
The formal fixtures are `scripts/bench_cells/1107-gb10.toml` and `1107-a2000.toml`; calibration
(one gate at a time) is `1107-gates-gb10.toml` / `1107-gates-a2000.toml` (3 rounds × 3 reps).

**Window caveat (important for ratio bars).** `llama-bench`'s binary is byte-identical to record 204's
(`17a3e3ee…`), but the same-window reference was 2–6 % faster than record 204's window on several
cells (Qwen3-0.6B Q4_K_M 379.4 vs 357.8; 0.5B 407.2 vs 384.4; Qwen3-0.6B Q8_0 299.5 vs 284.8), while
the minfer baseline moved less (Qwen3 Q8_0 266.0 vs 253.7; 0.5B 352.5 vs 338.9). The issue's ratio
bars are therefore evaluated on the same-window llama and reported as measured. The same window's
`candidate/baseline` gains are the primary landing bars (pre-registered in the issue comment).

## 2. Per-gate calibration (one gate at a time, medians tok/s)

Each variant changes **one** gate constant against `ea7b714` (`minfer-g8/g4/g5/g6`); `all` = all four
lowered. Calibration rounds: 3 × 3 reps, same-session llama. A2000 `all` quick checks are 3-rep single
runs after the calibration window.

### GB10 (dgxspark)

| cell | base | llama | single-gate effect | all gates (3-rep quick) |
|---|---:|---:|---|---:|
| Qwen3-0.6B Q8_0 | 267.6 | 301.3 | Q8_0: 287.0 (+7.2 %) | 284.6 (same gate) |
| Qwen3-0.6B Q4_K_M | 283.0 | 366.0 | Q4_K: 300.6 (+6.2 %); Q6_K: 288.9 (+2.1 %) | 314.3 (+11.1 %, 0.859×) |
| Qwen2.5-0.5B Q4_K_M | 353.1 | 408.7 | Q8_0: 365.6 (+3.5 %) | 361.8 (+2.5 %) |
| Qwen2.5-7B Q5_K_M | 35.9 | 42.9 | Q5_K: 40.0 (+11.4 %); Q6_K: 36.0 (0 %) | 39.9 (+11.2 %, 0.931×) |
| Qwen3-0.6B Q5_K_M (extra) | 221.9 | 352.7 | Q5_K: 255.1 (+15.0 %); Q6_K: 230.6 (+3.9 %) | 265.3 (+19.6 %) |
| Qwen3-0.6B Q6_K (extra) | 253.7 | 333.6 | Q6_K: 273.5 (+7.8 %) | 272.0 (+7.2 %) |
| control 7B Q4_K_M | 54.0 | 49.3 | Q6_K: 54.2 (+0.2 %) | 54.2 (+0.3 %) |
| control 7B Q4_0 | 57.9 | 56.8 | — | 57.9 (−0.1 %) |
| control 7B Q8_0 | 31.3 | 32.0 | — | 31.3 (+0.2 %) |
| control 14B Q4_K_M | 26.0 | 25.1 | — | 25.9 (−0.3 %) |

### A2000 (nuc11)

| cell | base | llama | single-gate effect | all gates (3-rep quick) |
|---|---:|---:|---|---:|
| Qwen3-0.6B Q8_0 | 180.0 | 249.6 | Q8_0: 215.3 (+19.6 %) | 210.8 (same gate) |
| Qwen3-0.6B Q4_K_M | 204.1 | 278.3 | **Q4_K: 187.4 (−8.2 %)**; Q6_K: 217.6 (+6.7 %) | 197.8 with Q4_K (−3.1 %) |
| Qwen3-0.6B Q5_K_M (extra) | 109.2 | 246.7 | Q5_K: 179.6 (+64.4 %); Q6_K: 113.5 (+3.9 %) | 191.0 (+75.0 %) |
| Qwen2.5-0.5B Q4_K_M | 211.0 | 334.4 | Q8_0: 224.9 (+6.6 %) | 225.4 (+6.8 %) |
| Qwen2.5-7B Q5_K_M | 25.1 | 40.2 | Q5_K: 39.7 (+58.2 %); Q6_K: 25.1 (0 %) | 40.2 (+59.8 %, 0.99×) |
| control 7B Q4_K_M | 41.2 | 44.3 | Q6_K: 41.5 (+0.7 %) | 41.6 (+0.9 %) |
| control 7B Q4_0 | 47.3 | 54.5 | — | 47.7 (+1.0 %) |
| control 7B Q8_0 | 32.8 | 33.2 | — | 32.8 (+0.1 %) |

**Attribution.** Qwen3-0.6B Q8_0 and 0.5B change only the Q8_0 gate (their tensors have no Q5_K/Q6_K
shape below the old gates). Qwen3 Q4_K_M is the only measured cell the Q4_K gate touches. Qwen3 Q5_K_M
changes Q5_K + Q6_K. 7B Q5_K_M changes Q5_K (attn_q/o 12.85M, attn_k 1.84M) + Q6_K (attn_v 1.84M).
7B Q4_K_M changes only Q6_K attn_v (1.84M, neutral). 7B Q4_0 / Q8_0 and 14B Q4_K_M have no affected
tensor and are pure controls. The **Q4_K gate cross-GPU split** is the reason for the tier rule: on
A2000 the lowered gate loses 8.2 % at id 1024 and even the `od*id >= 2M` (`184.9`) and `>= 3M`
(`180.2`) subsets lost to base (~201 in that window). No shape floor within id 1024 fixes A2000; GB10
needs the gate for the headline. `Q4_0`'s `nt == 1` gate (doc 103) and the `nt 2–8` / `nt >= 9`
branches are unchanged. The only prefill coupling is the G3 tail-row reduction (last-layer FFN/output
rows run at `nt == 1`), measured in §4 (0.6B Q8_0 pp2048; 7B Q4_K_M is the clean null).

## 3. Change

- `src/device_tier.rs`: new pure `decode_q4k_min_id(tier)`: the GB10 row (cap key 1210) gets 256,
  every other tier 2048. The GB10-vs-non-GB10 assertions live in
  `device_tier::tests::resolves_exact_rows`.
- `src/cuda.rs` / `src/cuda/methods/init.rs`: `CudaState` resolves that floor once at init from the
  selected tier (`decode_q4k_min_id` field). The existing banner prints the selected tier.
- `src/cuda/methods/dispatch.rs`: `Q80_DECODE_MIN_ID = 256`; `Q5K_DECODE_MIN_ODID = Q6K_DECODE_MIN_ODID
  = 100_000`; Q4_K reads `q4k_decode_min_id()`; comments carry the measured floors; the `nt 2–8` Q8_0
  floor and the `nt >= 9` prefill branch stay as they were (prefill's G3 tail rows run at `nt == 1`;
  see §4).
- No new env, config, default, format, plane or kernel; `MINFER_NO_Q80_MMVQ=1` / `MINFER_NO_KQ_MMVQ=1`
  keep their semantics. Q8_0's p32 planes remain registered only for `id >= 2048`, so the newly
  admitted small Q8_0 shapes use the raw doc-103 MMVQ (no memory change).
- Tests: `src/graph/cuda_backend/tests/mmvq_gate.rs` (new) pins both sides of every floor, the
  partial 32-tail above-floor arms and the unchanged `nt 2–8` paths. Test-only follow-ups `c750840`
  and `64720b5` made the Q4_K below-floor probe sound (#1124: no partial-superblock f32 probe; A2000
  uses 1792, GB10 asserts the 256 floor via the pure helper plus the above/partial arms), built the
  `cuda_fused_ffn_parity` reference for the arm the gate selects (pad40 q8 on GB10, f32 on A2000) at
  the same 1e-3 tolerance, and calibrated/pinned the separation floor and measured floor literals.
  These are test-only and leave the gate code unchanged (artifact hashes are worktree-specific; §1).
  `3c75504` also replaces the stale `common.cuh` "gates on id >= 2048" comment with the per-type floor
  summary (comment only). The Q6_K real-weight cases now route through dispatch; comments in `mmvq.rs` /
  `attention.rs` / `cuda/methods/mmvq.rs` are updated. Fixtures and `bench_matrix.py --selftest` are
  updated.

## 4. Formal 5-round A/B

### GB10 — `scripts/bench_cells/1107-gb10.toml`

Decode tg128 (5 rounds × 3 reps; median tok/s, range in parentheses):

| cell | model | llama | baseline | candidate | cand/base | cand/llama | bars |
|---|---|---:|---:|---:|---:|---:|---|
| gb10-06b-q80-tg128 | qwen3-0.6b-q8_0 | 299.49 (298.97–299.54) | 266.04 (265.37–266.32) | 285.03 (284.58–285.50) | 1.0714× | 0.9517× | PASS candidate/baseline 1.0714× (ratio >= 1.05); PASS candidate/llama 0.9517× (ratio >= 0.95) |
| gb10-06b-q4km-tg128 | qwen3-0.6b-q4_k_m | 379.37 (378.45–380.30) | 282.67 (281.62–283.54) | 315.17 (313.24–315.45) | 1.1150× | 0.8308× | PASS candidate/baseline 1.1150× (ratio >= 1.1); MISS candidate/llama 0.8308× (ratio >= 0.85) |
| gb10-05b-q4km-tg128 | qwen2.5-0.5b-q4_k_m | 407.15 (406.73–407.97) | 352.50 (351.90–352.92) | 363.89 (363.33–363.97) | 1.0323× | 0.8938× | PASS candidate/baseline 1.0323× (ratio >= 1.02); MISS candidate/llama 0.8938× (ratio >= 0.9) |
| gb10-7b-q5km-tg128 | qwen2.5-7b-q5_k_m | 42.61 (42.18–42.65) | 35.71 (35.61–35.77) | 39.94 (39.91–39.97) | 1.1185× | 0.9373× | PASS candidate/baseline 1.1185× (ratio >= 1.1); MISS candidate/llama 0.9373× (ratio >= 0.95) |
| gb10-06b-q5km-tg128 | qwen3-0.6b-q5_k_m | 348.55 (346.99–349.01) | 219.16 (218.99–220.04) | 264.68 (264.44–264.81) | 1.2077× | 0.7594× | PASS candidate/baseline 1.2077× (ratio >= 1.1) |
| gb10-06b-q6k-tg128 | qwen3-0.6b-q6_k | 330.48 (329.83–332.12) | 250.71 (250.29–250.81) | 271.00 (270.68–271.41) | 1.0809× | 0.8200× | PASS candidate/baseline 1.0809× (ratio >= 1.05) |
| gb10-7b-q4km-tg128 | qwen2.5-7b-q4_k_m | 49.14 (49.04–49.20) | 53.85 (53.62–53.91) | 54.05 (53.99–54.10) | 1.0037× | 1.0999× | PASS candidate/baseline 1.0037× (ratio >= 0.99) |
| gb10-7b-q40-tg128 | qwen2.5-7b-q4_0 | 56.66 (56.61–56.67) | 57.81 (57.72–57.83) | 57.77 (57.54–57.83) | 0.9993× | 1.0196× | PASS candidate/baseline 0.9993× (ratio >= 0.99) |
| gb10-7b-q80-tg128 | qwen2.5-7b-q8_0 | 31.94 (31.90–31.99) | 31.31 (31.14–31.75) | 31.20 (31.06–31.27) | 0.9965× | 0.9767× | PASS candidate/baseline 0.9965× (ratio >= 0.99) |
| gb10-14b-q4km-tg128 | qwen2.5-14b-q4_k_m | 24.99 (24.94–25.04) | 26.01 (25.98–26.02) | 25.94 (25.74–26.00) | 0.9973× | 1.0380× | PASS candidate/baseline 0.9973× (ratio >= 0.99) |

Prefill controls (median tok/s, range):

| cell | model | baseline | candidate | cand/base | bars |
|---|---|---:|---:|---:|---|
| gb10-06b-q80-pp2048 | qwen3-0.6b-q8_0 | 28196.01 (27986.49–28243.90) | 28035.29 (27962.29–28088.33) | 0.9943× | MISS 0.9943× (ratio >= 0.995) |
| gb10-7b-q4km-pp2048 | qwen2.5-7b-q4_k_m | 4083.49 (3998.28–4098.96) | 4079.11 (4075.13–4099.71) | 0.9989× | PASS 0.9989× (ratio >= 0.995) |

Identity `gb10-7b-q40-134x20` (20 output tokens): identical=True (baseline and candidate output sha equal; prompt tokens 155).
Checks: `{"command_failures": 0, "provenance_failures": 0, "identity_failures": 0, "nsys_expected_failures": 0, "bar_misses": 4, "llama_build_commits_seen": ["ca3d5a3e1"], "llama_build_commit_expected": "ca3d5a3e1", "strict_bars": true}`; errors: `[]`; bar_misses: `[{'cell': 'gb10-06b-q4km-tg128', 'arm': 'candidate', 'base': 'llama', 'issue': '#1107', 'verdict': 'fail', 'ratio': 0.8307680335675307, 'pct': -16.92319664324693, 'separation': False, 'arm_median': 315.17, 'base_median': 379.371843, 'criterion': 'ratio >= 0.85'}, {'cell': 'gb10-05b-q4km-tg128', 'arm': 'candidate', 'base': 'llama', 'issue': '#1107', 'verdict': 'fail', 'ratio': 0.8937573040540513, 'pct': -10.624269594594871, 'separation': False, 'arm_median': 363.89, 'base_median': 407.146323, 'criterion': 'ratio >= 0.9'}, {'cell': 'gb10-7b-q5km-tg128', 'arm': 'candidate', 'base': 'llama', 'issue': '#1107', 'verdict': 'fail', 'ratio': 0.9373117720022205, 'pct': -6.268822799777951, 'separation': False, 'arm_median': 39.94, 'base_median': 42.611222, 'criterion': 'ratio >= 0.95'}, {'cell': 'gb10-06b-q80-pp2048', 'arm': 'candidate', 'base': 'baseline', 'issue': '#1107', 'verdict': 'fail', 'ratio': 0.994299902716732, 'pct': -0.5700097283268035, 'separation': False, 'arm_median': 28035.29, 'base_median': 28196.01, 'criterion': 'ratio >= 0.995'}]`.

### A2000 — `scripts/bench_cells/1107-a2000.toml`

Decode tg128 (5 rounds × 3 reps; median tok/s, range in parentheses):

| cell | model | llama | baseline | candidate | cand/base | cand/llama | bars |
|---|---|---:|---:|---:|---:|---:|---|
| a2000-06b-q80-tg128 | qwen3-0.6b-q8_0 | 247.84 (247.47–249.43) | 178.64 (177.16–180.88) | 213.80 (212.18–215.34) | 1.1968× | 0.8627× | PASS candidate/baseline 1.1968× (ratio >= 1.1) |
| a2000-06b-q4km-tg128 | qwen3-0.6b-q4_k_m | 275.23 (274.33–276.47) | 201.33 (200.89–202.39) | 216.47 (215.70–216.78) | 1.0752× | 0.7865× | PASS candidate/baseline 1.0752× (ratio >= 1.03) |
| a2000-05b-q4km-tg128 | qwen2.5-0.5b-q4_k_m | 333.84 (333.55–335.18) | 211.21 (210.51–211.94) | 225.00 (224.18–225.74) | 1.0653× | 0.6740× | PASS candidate/baseline 1.0653× (ratio >= 1.03) |
| a2000-7b-q5km-tg128 | qwen2.5-7b-q5_k_m | 40.14 (40.10–40.34) | 25.04 (25.00–25.11) | 39.58 (39.57–39.79) | 1.5807× | 0.9861× | PASS candidate/baseline 1.5807× (ratio >= 1.3) |
| a2000-06b-q5km-tg128 | qwen3-0.6b-q5_k_m | 243.27 (242.66–243.34) | 107.03 (107.01–107.17) | 188.05 (187.76–188.10) | 1.7570× | 0.7730× | PASS candidate/baseline 1.7570× (ratio >= 1.3) |
| a2000-7b-q4km-tg128 | qwen2.5-7b-q4_k_m | 44.27 (44.12–44.34) | 41.21 (41.17–41.25) | 41.42 (41.40–41.45) | 1.0051× | 0.9356× | PASS candidate/baseline 1.0051× (ratio >= 0.99) |
| a2000-7b-q40-tg128 | qwen2.5-7b-q4_0 | 54.45 (54.43–54.50) | 47.22 (47.17–47.24) | 47.22 (47.21–47.24) | 1.0000× | 0.8672× | PASS candidate/baseline 1.0000× (ratio >= 0.99) |
| a2000-7b-q80-tg128 | qwen2.5-7b-q8_0 | 33.17 (33.16–33.17) | 32.73 (32.71–32.74) | 32.73 (32.73–32.74) | 1.0000× | 0.9869× | PASS candidate/baseline 1.0000× (ratio >= 0.99) |

Prefill controls (median tok/s, range):

| cell | model | baseline | candidate | cand/base | bars |
|---|---|---:|---:|---:|---|
| a2000-06b-q80-pp2048 | qwen3-0.6b-q8_0 | 13793.75 (13785.43–13806.66) | 13848.45 (13839.19–13866.97) | 1.0040× | PASS 1.0040× (ratio >= 0.99) |
| a2000-7b-q4km-pp512 | qwen2.5-7b-q4_k_m | 1434.46 (1425.03–1438.19) | 1436.24 (1429.46–1437.06) | 1.0012× | PASS 1.0012× (ratio >= 0.99) |

Identity `a2000-7b-q40-134x20` (20 output tokens): identical=True (baseline and candidate output sha equal; prompt tokens 155).
Checks: `{"command_failures": 0, "provenance_failures": 0, "identity_failures": 0, "nsys_expected_failures": 0, "bar_misses": 0, "llama_build_commits_seen": ["ca3d5a3e1"], "llama_build_commit_expected": "ca3d5a3e1", "strict_bars": true}`; errors: `[]`; bar_misses: `[]`.



**Bar verdicts (honest):**

- **Gain bars (pre-registered primary):** every decode target passes on both boxes (GB10 6/6; A2000 5/5). All decode/prefill controls pass except the GB10 0.6B pp2048 prefill control below.
- **GB10 ratio misses (recorded as misses; no goalpost change):**
  - **Qwen3-0.6B Q4_K_M — 0.8308× vs bar 0.85.** This is the only miss whose ratio moved materially from calibration. Calibration ratio was **0.859×** (candidate 314.28 / llama 366.03); formal is **0.831×** because the same-window llama ran 379.37 tok/s (+3.7 % vs calibration) while candidate/baseline were flat (315.17/282.67 vs 314.28/283.03). The calibration ratio already missed the 0.85 bar; both are recorded as misses.
  - **Qwen2.5-0.5B Q4_K_M — 0.8938× vs bar 0.90.** Calibration ratio was already **0.895×** (candidate 365.60 / llama 408.7); formal llama is essentially unchanged (407.15 vs 408.7) and candidate 363.89. The miss follows from the calibration ratio, not from a formal-window llama move. The same-window llama is ~6 % faster than record 204's window (record-204-implied ratio ≈ 0.947×, context only, not a bar).
  - **Qwen2.5-7B Q5_K_M — 0.9373× vs bar 0.95.** Calibration ratio was already **0.931×** (all-gates candidate 39.9 / llama 42.86); formal llama is essentially unchanged (42.61 vs 42.86) and candidate 39.94. The miss follows from the calibration ratio; the same-window llama is ~5 % faster than record 204's (record-204-implied ratio ≈ 0.984×, context only).
  - **Qwen3-0.6B Q8_0 — 0.9517×**, passes the ≥0.95 bar. The llama binary is byte-identical to record 204's (`17a3e3ee…`); the calibration-vs-formal and record-204 differences are window/drift, not binary change. Record-204-implied ratios appear only as labelled context.
- **GB10 0.6B Q8_0 pp2048 prefill control:** formal median 28035.29 vs baseline 28196.01 = **0.9943×**, a **MISS** of the ≥0.995 bar by 0.07 %. A same-cell post-formal recheck (5 rounds × 3 reps, same binaries) measured candidate 28188.17 vs baseline 28177.15 = **1.0004×** with overlapping ranges (candidate 27918.90–28332.93, baseline 27963.98–28451.97) and mixed paired signs (−0.02 %, −0.93 %, −1.82 %, +1.04 %, +1.19 %). The formal miss is **not reproducible on recheck** and is recorded as a formal miss, not as a pass. This cell is the only prefill cell coupled to #1107 (G3 tail-row reduction runs the last-layer FFN/output rows at `nt == 1`, here the 0.6B Q8_0 output/attn_v shapes); the 7B Q4_K_M pp2048 clean null passed at 0.9989× (GB10) and 7B Q4_K_M pp512 at 1.0012× (A2000), and A2000's 0.6B pp2048 measured 1.0040×.
- **Identity controls:** `7b-q40-134x20` identical on both boxes (155 prompt tokens, 20 output tokens).


## 5. Correctness package

### 5.1 Gate-edge and partial-tail pins

`cuda_decode_mmvq_shape_gates` (`src/graph/cuda_backend/tests/mmvq_gate.rs`) pins every floor from
both sides by matching the kernel output against an f64 f32-activation reference and an f64
`quantize_q8_0_pad40` reference. A shape below the floor must match f32 (within 20 % of the
separation), and a shape above it must match q8 (within 20 %), with the two references separated by
≥1e-4 relative. The separation floor was calibrated to 1e-4 in the final test commit because the
large-id Q4_K arm on A2000 separates by 1.8e-4 (q8-arm error 1.1e-7); every other arm separates by
2.9e-4–4.2e-3. Measured on **GB10** (`q4k_decode_min_id=256`) and **A2000** (`q4k_decode_min_id=2048`):

| arm | GB10 | A2000 |
|---|---|---|
| Q8_0 below (id 224) f32; above (id 256) mmvq | sep 3.51e-3; 3.88e-3 | same |
| Q8_0 nt=3 id 1024 (nt 2–8 floor unchanged 2048) | f32, sep 3.77e-3 | same |
| Q4_K below | — (floor 256 = smallest full super-block; no sound partial-id f32 probe, #1124) | id 1792 f32, sep 2.56e-4 |
| Q4_K above | id 256 mmvq, sep 5.38e-4 | id 2048 mmvq, sep 1.81e-4 |
| Q4_K partial 32-tail above | id 288 (256+32) mmvq, sep 4.23e-4 | id 2080 (2048+32) mmvq, sep 2.90e-4 |
| Q4_K nt=3 id 1024 (unchanged) | mmvq, sep 2.91e-4 | same |
| Q5_K below od=390 id=256 (99 840) f32 | sep 8.09e-4 | same |
| Q5_K above od=391 id=256 (100 096) mmvq | sep 4.48e-4 | same |
| Q5_K partial 32-tail od=384 id=288 (110 592) mmvq | sep 4.07e-4 | same |
| Q6_K below od=390 id=256 (99 840) f32 | sep 3.34e-3 | same |
| Q6_K above od=391 id=256 (100 096) mmvq | sep 4.20e-3 | same |
| Q6_K partial 32-tail od=384 id=288 (110 592) mmvq | sep 4.01e-3 | same |
| Q6_K nt=3 od=32 id=256 (nt 2–8 has no floor) | mmvq, sep 2.31e-3 | same |

The partial-tail arms answer the reviewer's `id%32==0` question: Q4_K, Q5_K and Q6_K MMVQ
all match the q8 reference on a 32-element tail above the floor on **both** boxes, so no gate
tightening was needed (every real benchmark shape is a multiple of 256 anyway). The **f32** q4_K/q6_K
kernels do lack a partial-superblock tail mask (#1124, not touched here). The test deliberately does
not send a partial id to that kernel, and the GB10 Q4_K below-floor decision is pinned by the pure
`device_tier::decode_q4k_min_id` assertion (in `resolves_exact_rows`) plus the above/partial arms.

### 5.2 End-to-end logit / argmax / greedy calibration

Method: `tests/fixtures/bench/identity-134.txt` (155 prompt tokens on Qwen2.5, 134 on Qwen3), greedy,
`--repeat-penalty 1.0`, `--seed 42`, `-n 128`, f16 KV. Per-step logits are dumped for 16 decode steps
(`MINFER_GRAPH_DUMP`) and per-step argmax/margins compared against the `ea7b714` base. Clean greedy
texts are compared after stripping the timing trailer (same filter as `scripts/identity_battery.sh`),
and 128-token token divergence is counted from 129 dumped steps (prefill + 128 decode) of base vs
candidate. All numbers below are against **base (`ea7b714`, the f32 arms)**; candidate is the final
code (`90cf4005` gates + `c750840`/`64720b5` test fixes; artifacts `977384ef…` on GB10 / `8a80c7f4…`
on A2000, worktree-specific — §1).

**Prefill logit Δ** (G3 tail-row coupling): affected, nonzero: GB10 0.5B **0.256**, Q3 Q8_0 **0.245**,
Q3 Q4KM **0.208**, Q3 Q5KM **0.221**, Q3 Q6K **0.284**; A2000 0.5B **0.263**, Q3 Q8_0 **0.250**,
Q3 Q4KM **0.173**, Q3 Q5KM **0.296**. Clean nulls (bitwise 0.0): 7B Q4_K_M and 7B Q5_K_M on both
boxes; controls 7B Q4_0/Q8_0. This matches the G3 tail-row mechanism: last-layer FFN/output rows run
at `nt == 1` during prefill, so small-model tail shapes under a lowered floor move. 7B's tail shapes
were already above the old floors.

**Decode logits before any argmax divergence (max|Δ| over the 129-step dump, or the whole run when
0/129), argmax agreement in the 16-step dump, and 128-token greedy results** (ref/cand top-2 margins at the first divergent token; `delta` = that step's
max|Δlogit|; `preMax` = max|Δlogit| over steps before divergence; `text` = shared prefix chars):

| box | model | max\|Δ\| before first div. (0/129: whole run) | argmax 16 | first div. token | ref/cand margin | delta at div. | 128-tok token div | greedy text |
|---|---|---|---:|---:|---:|---:|---:|---|
| GB10 | Qwen3 Q8_0 | 0.739 | 16/17 | 8 | 0.0232 / 0.0659 | 0.419 | **93/129** | differs from char 35 (578→589) |
| GB10 | Qwen3 Q4_K_M | 0.965 | 17/17 | — | — | — | 0/129 | identical (626 chars) |
| GB10 | Qwen3 Q5_K_M | 0.781 | 17/17 | 59 | 0.0715 / 0.1005 | 0.472 | **69/129** | differs from char 282 (573→570) |
| GB10 | Qwen3 Q6_K | 0.749 | 17/17 | — | — | — | 0/129 | identical (584 chars) |
| GB10 | Qwen2.5-0.5B | 0.353 | 17/17 | 83 | 0.0868 / 0.0305 | 0.272 | **43/129** | differs from char 352 (527→526) |
| GB10 | Qwen2.5-7B Q4_K_M | 0.422 | 17/17 | 85 | 0.0071 / 0.1081 | 0.291 | **43/129** | differs from char 377 (578→596) |
| GB10 | Qwen2.5-7B Q5_K_M | 0.510 | 17/17 | — | — | — | 0/129 | identical (624 chars) |
| GB10 | 7B Q4_0 / Q8_0 controls | **0** | 17/17 | — | — | — | 0/129 | identical |
| GB10 | 14B Q4_K_M control | **0** | 17/17 | — | — | — | not dumped (16-step 0/16; text identical) | identical (621 chars) |
| A2000 | Qwen3 Q8_0 | 0.725 | 16/17 | 8 | 0.1082 / 0.0517 | 0.480 | **53/129** | differs from char 35 (578→597) |
| A2000 | Qwen3 Q4_K_M | 0.719 | 17/17 | — | — | — | 0/129 | identical (626 chars) |
| A2000 | Qwen3 Q5_K_M | 0.667 | 17/17 | — | — | — | 0/129 | identical (575 chars) |
| A2000 | Qwen2.5-0.5B | 0.328 | 17/17 | 83 | 0.1457 / 0.0322 | 0.298 | **44/129** | differs from char 352 (529→534) |
| A2000 | Qwen2.5-7B Q4_K_M | 0.424 | 17/17 | 85 | 0.00059 / 0.1091 | 0.255 | **43/129** | differs from char 377 (578→596) |
| A2000 | Qwen2.5-7B Q5_K_M | 0.464 | 17/17 | — | — | — | 0/129 | identical (624 chars) |
| A2000 | 7B Q4_0 / Q8_0 controls | **0** | 17/17 | — | — | — | 0/129 | identical |

*Window note:* the `max|Δ| before first div.` column uses the 129-step dumps uniformly: for a flipped row, the max before the first flip; for a 0/129 row, the whole run. The earlier 16-step dump reported lower maxima only where the maximum fell later — GB10 Qwen2.5-7B Q5_K_M 0.399 vs 0.510; A2000 Qwen3 Q5_K_M 0.612 vs 0.667; A2000 Qwen2.5-7B Q5_K_M 0.379 vs 0.464 (GB10 Qwen3 Q4_K_M 0.965 and Q3 Q6_K 0.749 already occurred within 16 steps). **Affected controls:** 7B Q4_K_M is an *affected* control (Q6_K attn_v moved, 1.84M) and is in the flip list; the true bitwise controls are 7B Q4_0, 7B Q8_0 and 14B Q4_K_M (14B: 16-step dumps Δ=0, 17/17 argmax, 128-token greedy text identical; a 129-step dump was not run for it).

**Classification (tolerance class, not a regression):** pre-divergence `max|Δlogit|` spans
**0.33–0.97** over the 129-step dumps (max GB10 Qwen3 Q4_K_M 0.965; local Δ at a flip up to 0.480).
All **seven** flipped model-boxes have reference top-2 margin below the local Δ:
GB10 — Qwen3 Q8_0 token 8 (0.0232 < 0.419), Qwen3 Q5_K_M token 59 (0.0715 < 0.472), Qwen2.5-0.5B
token 83 (0.0868 < 0.272), Qwen2.5-7B Q4_K_M token 85 (0.0071 < 0.291); A2000 — Qwen3 Q8_0 token 8
(0.1082 < 0.480), Qwen2.5-0.5B token 83 (0.1457 < 0.298), Qwen2.5-7B Q4_K_M token 85
(0.00059 < 0.255). No argmax flip occurs where the reference margin exceeds the local Δ. **The D3a
"margin > 0.1" HARD rule is not protective for this q8-activation rounding class and is not met at
the two A2000 flips** (Qwen3 Q8_0 ref margin 0.1082; 0.5B 0.1457); all GB10 flips are below 0.1
(0.0232, 0.0715, 0.0868, 0.0071), while pre-divergence logit movement reaches 0.97. It was
calibrated for accumulation-order rewrites whose noisy steps had margins > 4.9, and a q8-activation
change is a different error class. This is reported, not claimed as a pass: root accepts it as an
explicit **tolerance-class exception**, NOT a D3a HARD-gate pass. The evidence is that every flip has
ref margin < local Δ, true controls are bitwise, and the GB10 CUDA/real-model/spec suites are green
(A2000 suite/rmg scope is §5.3: targeted set green, pre-existing #1125/#1126). The
token-divergence counts after the first flip are inflated by subword re-segmentation (e.g. 7B
Q4_K_M's 43/129 indices differ while the text shares 377 characters and differs by one near-tie
branch; the 0.5B branch re-words from char 352). README Performance qualifies the affected decode
rows as tolerance-class (greedy may differ on near-ties vs the f32 arm; no bitwise claim). Every
other exact-greedy test in the CUDA suite is green on GB10; the A2000 scope is §5.3.

### 5.3 Real-model gates, batch/spec identity and suites

- **GB10 suites green:** full `scripts/cuda_test.sh` **701 passed / 0 failed / 23 ignored** lib
  (`cuda_decode_mmvq_shape_gates` is the +1); CLI bin 168/0/35; integration 46/0/6; **all targets
  915 / 0 / 64**; wall 54.4 s lib after compile. Both `real_model_gates.sh` sets are green (35/0,
  35/0). The A2000 scope is targeted tests only, with the pre-existing order failure #1125 below.
- **GB10 `real_model_gates.sh`** (`FEATURES=cuda MINFER_CACHE_TYPE=f16`): **35 / 0** on the 0.5B
  config (105.64 s) and **35 / 0** on the Qwen3-0.6B Q8_0 config (122.50 s), serial. This includes
  `cuda_fused_qkv_norm_matches_unfused_decode_on_cuda`, `mixed_offload_long_prefill_matches_full_gpu_greedy`,
  `graph_logits_match_forward_real_model`, the cross-shape batching/KV-reuse tests, and
  `server_batch_matches_serial_and_is_faster` (0.6B config: batched slots match serial tokens; 9/9
  timing rounds faster, median 1.205×).
- **Spec identity:** `scripts/identity_battery.sh` (4 prompts, greedy, target 7B Q8_0, draft 0.5B,
  adaptive depth) → **4/4 identical, 0 diverged** (exit 0). The 7B Q5_K_M-target variant (target
  exercises the new Q5_K/Q6_K nt==1 floors, 0.5B draft exercises the new Q8_0 floor) → **4/4
  identical, 0 diverged** (exit 0). Batch-vs-serial: `server_batch_matches_serial_and_is_faster`
  (Qwen3-0.6B Q8_0) passes in the 0.6B rmg set. On A2000, fresh-process `real_model_gates.sh` runs
  fail the same three tests on both the 0.5B and 0.6B configs (32/3) on **both** baseline `ea7b714`
  and candidate `64720b5`; each passes in isolation (#1125), so A2000 rmg is not claimed green.
- **A2000 (pre-existing test-health issues; #1125, #1126):** full `scripts/cuda_test.sh` is not green:
  lib **671/32/24** (#1125), CLI bin 168/0/35, integration `template_e2e` **3/11** with
  `cudaErrorIllegalAddress (700)` in `rms_norm_f32` (#1126); fresh-process `real_model_gates.sh`
  **32/3** on both the 0.5B and 0.6B Q8_0 configs (#1125; same three tests:
  `kv_sharing::a_store_inside_a_shared_prefix_takes_a_private_row`,
  `prefill::a_chunked_prefill_answers_like_an_unchunked_one`,
  `chat::real_model_json_schema_generation_parses`). All failing tests pass individually on **both**
  baseline `ea7b714` and candidate `64720b5` (verifier: the d35 pair is 1 passed/1 failed on both;
  deltas ~29, not nt==1 asymmetry), so these are pre-existing A2000 issues and A2000 rmg is not
  claimed green. The A2000 targeted #1107 set is green in isolation: gate-edge test,
  `cuda_fused_ffn_parity`, q4k/q5k/q6k parity, kquant parity, multi-token bitwise, pad40 mode
  fusion, qwen2 two-sequence batch / prefix reuse / kv-rm, `fused_qkv_norm_matches_unfused_decode_on_cuda`,
  `graph_logits_match_forward_real_model`, `mixed_offload_long_prefill_matches_full_gpu_greedy`,
  `server_batch_matches_serial_and_is_faster` (0.6B Q8_0), and the three rmg tests above. The
  independent verifier's 3-round A2000 A/B confirms all 10 bars (gains within 1.2 pp; ratios within
  0.012×; identity identical).
- **Forced-tier caveat:** no forced-tier GPU run is claimed. Bare `cargo test` does not call
  `config::from_env`, so `MINFER_DEVICE_TIER=1210` is ignored in lib tests (a forced-1210 gate-test
  still resolves Ampere/2048); the CLI honors the override, and the pure `device_tier::tests` pin
  `select_forced(1210) → 256`. The A2000 and GB10 runs above use each box's auto-selected tier.
- **`cuda_fused_ffn_parity`:** fixed to build the reference for the arm the gate selects (pad40 q8
  activations for Q4_K id 512 on GB10, f32 on A2000), shape kept at 512 two full super-blocks;
  **passes on A2000** (and in the GB10 full suite).
- **Mutation evidence** (GB10; each mutation applied to the final tree, test rebuilt, then reverted):
  - `decode_q4k_min_id` GB10 256 → 2048: `device_tier::tests::resolves_exact_rows` fails —
    `assertion left == right failed: GB10 sm_121, left: 2048, right: 256` (`/tmp/1107/mutation-a.log`).
  - `Q6K_DECODE_MIN_ODID` 100 000 → 200 000: `cuda_decode_mmvq_shape_gates` fails at the partial-tail
    fixed shape — `q6_K nt=1 od=384 id=288 (partial 32-tail, od*id=110592): expected the MMVQ arm`
    (`/tmp/1107/mutation-b.log`).
  - `Q5K_DECODE_MIN_ODID` 100 000 → 200 000: same shape class fails —
    `q5_K nt=1 od=384 id=288 (partial 32-tail, od*id=110592): expected the MMVQ arm`
    (`/tmp/1107/mutation-d.log`).
  - `Q80_DECODE_MIN_ID` 256 → 2048: the literal pin fails —
    `assertion left == right failed, left: 2048, right: 256` (`/tmp/1107/mutation-c.log`); the Q8_0
    arms themselves read the constant, which is why the explicit `assert_eq!` pins were added in
    `64720b5`.


## 6. README, SVG, docs and CI

### README Performance + SVG (one window)

The README table and `docs/assets/readme-performance.svg` were re-measured in one new window
(`scripts/bench_cells/readme-perf-gb10.toml`, 5 strict alternating rounds × 3 reps, f16 KV,
`n_ctx=4096`, default env, llama `ca3d5a3e1`) using **the same GB10 candidate artifact as the formal
A/B** (`977384ef…`; binary hashes are worktree-specific — §1). All 8 models / 16 cells were refreshed.
The affected decode rows are the #1107 gate arms and carry the tolerance-class qualification in the
README prose:

- Window: candidate artifact `977384ef…` (= the formal A/B GB10 binary; §1), llama `ca3d5a3e1`, 5 strict alternating rounds × 3 reps, f16 KV, `n_ctx=4096`; 8 models / 16 cells in one session.
- **Prefill:** ahead on every row **1.060–1.318×** (7B Q4_K_M 1.195×, 14B Q4_K_M 1.201×; Qwen3 Q8_0 1.217× / Q4_K_M 1.318×). Prefill is a fresh window: no gate attribution except the G3 tail row (0.6B Q8_0 pp2048 is the only coupled cell, §4); the non-affected prefill moves are window drift.
- **Decode:** ahead on 7B Q4_K_M (1.104×), 7B Q4_0 (1.021×), 14B Q4_K_M (1.041×); parity on Qwen3-0.6B Q8_0 (0.990×); behind on 0.5B Q4_K_M (0.891×), Qwen3-0.6B Q4_K_M (0.819×), 7B Q5_K_M (0.941×), 7B Q8_0 (0.978×). The affected rows vs record 204 (previous window): 0.5B Q4_K_M 0.882× → **0.891×** (llama 384.4 → 404.0); Qwen3 Q8_0 0.891× → **0.990×** (llama 284.8 → 282.9); Qwen3 Q4_K_M 0.764× → **0.819×** (llama 357.8 → 374.6); 7B Q5_K_M 0.867× → **0.941×** (llama 40.6 → 42.4). Non-target decode rows moved by window drift: 7B Q4_K_M 1.137× → 1.104× (llama 46.6 → 48.9); 7B Q4_0 1.047× → 1.021× (llama 54.2 → 56.4); 7B Q8_0 0.986× → 0.978× (llama 30.5 → 31.8); 14B Q4_K_M 1.066× → 1.041× (llama 23.8 → 24.9). README ratios are report-only; the formal bar verdicts are §4 (three ratio misses retained, not reclassified; the README-window ratios are a different window).
- Feature bullet: **4,122 tok/s / 54.0 tok/s = 1.195× / 1.104×** on 7B Q4_K_M; SVG rows use the same 16 medians; alt/title range prefill 1.060–1.318×, decode 0.819–1.104×.
- SVG regenerated from the same rows (`docs/assets/readme-performance.svg`, source footer points at record 209) and verified in headless Chromium (light and dark, 1120×760 `<img>` embedding and top-level SVG) at `/tmp/1107/svg-light.png` / `/tmp/1107/svg-dark.png`: all 8 rows, 14B row and footer visible, no clipping/overlap, parity line and labels legible in both modes.
- The README prose carries the tolerance-class note for the affected rows and points at record 209 for the formal bar verdicts (three ratio misses; the 0.6B pp2048 formal miss + recheck).

**Raw README-window medians and ranges** (5 rounds × 3 reps; 8 models / 16 cells; candidate `977384ef…`, llama `ca3d5a3e1` `17a3e3ee…`; ranges are min–max over the 5 round medians; commands below):

| Model | Prefill minfer (median, range) | Prefill llama (median, range) | ratio | Decode minfer (median, range) | Decode llama (median, range) | ratio | Weights+planes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct Q4_K_M | 31,375 (31,119–31,476) | 28,138 (27,961–28,160) | 1.115× | 360.0 (359.2–361.1) | 404.0 (403.0–404.9) | 0.891× | 0.90 GiB |
| Qwen3-0.6B Q8_0 | 27,860 (27,680–28,228) | 22,885 (22,568–22,976) | 1.217× | 280.1 (268.8–281.4) | 282.9 (282.2–296.0) | 0.990× | 1.86 GiB |
| Qwen3-0.6B Q4_K_M | 29,152 (29,131–29,230) | 22,120 (22,025–22,207) | 1.318× | 307.0 (301.7–312.4) | 374.6 (359.0–376.4) | 0.819× | 1.00 GiB |
| Qwen2.5-7B-Instruct Q4_K_M | 4,122 (4,108–4,130) | 3,450 (3,446–3,460) | 1.195× | 54.0 (53.9–54.0) | 48.9 (48.9–48.9) | 1.104× | 8.91 GiB |
| Qwen2.5-7B-Instruct Q5_K_M | 3,712 (3,652–3,716) | 3,368 (3,364–3,375) | 1.102× | 39.9 (39.8–39.9) | 42.4 (42.3–42.4) | 0.941× | 8.23 GiB |
| Qwen2.5-7B-Instruct Q4_0 | 4,031 (4,019–4,042) | 3,802 (3,783–3,812) | 1.060× | 57.6 (57.3–57.7) | 56.4 (56.4–56.5) | 1.021× | 5.44 GiB |
| Qwen2.5-7B-Instruct Q8_0 | 4,083 (4,067–4,106) | 3,740 (3,730–3,746) | 1.092× | 31.1 (31.0–31.4) | 31.8 (31.7–31.9) | 0.978× | 24.87 GiB |
| Qwen2.5-14B-Instruct Q4_K_M | 2,041 (2,012–2,043) | 1,700 (1,697–1,703) | 1.201× | 25.9 (25.9–26.0) | 24.9 (24.9–24.9) | 1.041× | 20.37 GiB |

Commands (GB10, repository root; output `/tmp/bench-readme-1107/` = `summary.json`, `summary.md`, `rounds.jsonl`, `logs/`):

```bash
python3 scripts/bench_matrix.py preflight \
  --config scripts/bench_cells/readme-perf-gb10.toml --out /tmp/bench-readme-1107 \
  --gpu GPU-2645914f-0407-40bb-f9ad-589aa581df2c \
  --models-root ~/.cache/minfer/models/hf/Qwen \
  --binary minfer_current=/tmp/1107/bin/minfer-cand \
  --binary llama=/tmp/llama-ca3d5a3e1/build/bin/llama-bench \
  --cuda-home /usr/local/cuda-13.0
# same flags with `run` (preflight was followed by run in the same window)
```

`minfer-cand` is the GB10 formal A/B artifact (`977384ef…`, archived as `/tmp/1107/formal-bin/minfer-cand`); `llama-bench` is the `ca3d5a3e1` binary (`17a3e3ee…`). The memory column is record 204/206's measurement (unchanged by #1107; 7B Q8_0 total is #1116/record 206). README-window ratios are report-only and differ slightly from the formal A/B window (e.g. Qwen3 Q8_0 0.990× here vs 0.9517× formal); the pre-registered formal bar verdicts remain §4.

### Live docs, records and stale prose

- Refreshed to record 209 / the new window: `docs/FEATURES.md`, `docs/CUDA-BACKEND-DESIGN.md`
  (performance row + weights/planes pointer), `docs/ARCHITECTURE-ROADMAP.md`,
  `docs/inference_e2e_walkthrough/15-cuda-backend.md` (numbers + stale gate prose + verification pin),
  `docs/CUDA_OPTIMIZATION.md` §1.1, `docs/CUDA-DECODE-CAMPAIGN.md` (measurement stamp, §1 pre-gate
  snapshot note + record-209 update, ledger rows, §4 landing note, §6 ticket line, §7 ledger/refs, §8).
- New record 209 + `docs/cuda_optimization_steps/index.md` row + `docs/SUMMARY.md` entry; record 204 and
  record 205 carry **Extended** / **Landed–superseded** notes (their numbers stay historical).
- Stale old-gate prose cleaned: `src/cuda/kernels/common.cuh` (MMVQ floor comment), docs tutorial
  `04-kernels-matmul.md` (§3.3 gates, §4.1 floors, opt-out list), walkthrough `15-cuda-backend.md`
  (shape-gate paragraph + dispatch table). Stale line anchors fixed earlier in the branch
  (`dispatch.rs:162→206`, `mmvq.rs:719→720`, `dispatch.rs:190→234`, walkthrough `189→233`).
- Verification pins: walkthrough 15 repointed from `a1a45392…` (2026-12-23) to `3c75504…` (the
  comment-only `common.cuh` commit, 2026-12-24) after re-reading the chapter; `check_doc_pins` 16/16
  pass. No forced-tier GPU run is claimed (§5.3); `common.cuh` and test-only commits are comment/test
  changes. Artifact hashes are worktree-specific, and no byte-reproducibility claim is made.
- `docs/TEST-BASELINES.md` + `scripts/test-baselines.toml`: CUDA unit 700/0/23 → **701/0/23**, all
  targets 914/0/64 → **915/0/64**; `check_baselines.py --check` passes.

### Doc gates and CI

All local doc/source gates run clean after the final edits (log `/tmp/1107/doc-gates.log`):
`check_docs_links` (2,402 links / 391 md files), `check_status --check` + `--selftest`,
`check_baselines --check` + `--selftest`, `bench_matrix --selftest`, `check_source_layout` (both roots),
`check_agents_size`, `check_adr`, `check_support_matrix`, `check_env_vars`, `check_dead_code_annotations`,
`check_doc_line_anchors`, `check_doc_counts`, `check_doc_hashes` (0 unexcused), `check_doc_code_copies`,
`check_doc_includes`, `check_doc_pins` (16/16), `check_doc_citations`, `check_f6_fixtures --check`,
`check_cuda_launch_returns` + fixture, `build_book.sh` + `check_book_links` + `check_book_coverage`,
`check_figures --strict` (52 figures, 0 errors/warnings), `check_anchor_drift origin/master`, and
`git diff --check` — all exit 0 (or their documented policy-only unused-freeze notes).

## 7. Rejected, limits and follow-ups

### Rejected / not landed

- **Lowering the A2000 Q4_K floor.** The global `id >= 256` Q4_K gate was rejected by measurement:
  on A2000 Qwen3-0.6B Q4_K_M it measured **−8.2 %** alone (204.1 → 187.4 tok/s) and **−3.1 %** with
  all gates (204.1 → 197.8); shape subsets did not rescue it either (`od*id >= 2M` 184.9, `>= 3M`
  180.2 vs base 201.4 in that window). The tier-aware `decode_q4k_min_id` keeps the 8e 2048 floor on
  A2000 and every non-GB10 tier.
- **`nt 2–8` / prefill floor changes.** Only the `nt == 1` gates were re-calibrated. `nt 2–8` keeps
  its Q8_0 `id >= 2048` floor and no Q4_K/Q5_K/Q6_K floor; `nt >= 9` prefill is unchanged. Q4_0's
  `nt == 1` gate (`id >= 2048`, doc 103) is untouched. The Q8_0 `nt == 1` (256) vs `nt 2–8` (2048)
  asymmetry is deliberate: for `id ∈ [256, 2048)` decode uses q8-activation MMVQ while batch/verify
  keeps f32, so batch-vs-serial/spec identity there is a tolerance class, not bitwise. This is why
  the correctness package includes batch-vs-serial (`server_batch_matches_serial_and_is_faster`),
  spec identity (`identity_battery.sh`) and real-model gates, not only decode-vs-f32.
- **f32 partial-superblock tail masks (#1124).** The f32 q4_K/q6_K kernels have no tail mask; #1107
  does not touch kernels and the gate-edge test never sends a partial super-block id to a f32 kernel
  on Q4_K (below-floor arm only where a full 256-superblock id exists; GB10's floor is 256). The
  MMVQ arms do handle a 32-element tail above the floor, verified on both boxes. Any real shape
  hitting the f32 tail gap is a separate bug; none of the benchmarked model shapes does.
- **No env/config/default/format/plane change.** `MINFER_NO_Q80_MMVQ`, `MINFER_NO_KQ_MMVQ`,
  `MINFER_NO_Q80_P32`, `MINFER_MMVQ_V1` keep their semantics; Q8_0's p32 planes remain registered
  only for `id >= 2048`; Q4_K has no env opt-out.

### Bar verdicts and misses (honest record)

- **Gain bars (primary) all pass**: GB10 6/6 (Qwen3 Q8_0 +7.1 %, Qwen3 Q4_K_M +11.5 %, 0.5B +3.2 %,
  7B Q5_K_M +11.9 %, Qwen3 Q5_K_M +20.8 %, Qwen3 Q6_K +8.1 %); A2000 5/5 (Qwen3 Q8_0 +19.7 %,
  Qwen3 Q4_K_M +7.5 %, 0.5B +6.5 %, 7B Q5_K_M +58.1 %, Qwen3 Q5_K_M +75.7 %).
- **Decode controls**: GB10 7B Q4_K_M 1.0037×, Q4_0 0.9993×, Q8_0 0.9965×, 14B Q4_K_M 0.9973×;
  A2000 7B Q4_K_M 1.0051×, Q4_0 1.0000×, Q8_0 1.0000× — all pass ≥0.99.
- **GB10 decode ratio bars: 3 misses, 1 pass, kept as misses:**
  - **Qwen3-0.6B Q4_K_M — 0.8308× vs bar 0.85.** This is the only miss whose ratio moved materially
    from calibration: calibration ratio **0.859×** (candidate 314.28 / llama 366.03) → formal
    **0.831×** because the same-window llama ran 379.37 tok/s (+3.7 % vs calibration) while
    candidate/baseline were flat (315.17/282.67 vs 314.28/283.03). The calibration ratio also
    missed the 0.85 bar; both formal and calibration are recorded, and the ratio bar is not
    reclassified.
  - **Qwen2.5-0.5B Q4_K_M — 0.8938× vs bar 0.90.** Calibration ratio was already **0.895×**
    (candidate 365.60 / llama 408.7); formal llama is essentially unchanged (407.15), candidate
    363.89. The miss follows from the calibration ratio, not from a formal-window move. The
    same-window llama is ~6 % faster than record 204's window (record-204-implied ratio ≈ 0.947×,
    context only, not a bar).
  - **Qwen2.5-7B Q5_K_M — 0.9373× vs bar 0.95.** Calibration ratio was already **0.931×**
    (all-gates 39.9 / llama 42.86); the formal llama is essentially unchanged (42.61), candidate
    39.94. The miss follows from the calibration ratio; the same-window llama is ~5 % faster than
    record 204's (record-204-implied ratio ≈ 0.984× — context only).
  - **Qwen3-0.6B Q8_0 — 0.9517×**, passes the ≥0.95 bar.
  - The llama binary is byte-identical to record 204's (`17a3e3ee…`); calibration and record 204
    ratios differ only by window/drift. Record-204-implied ratios are shown as context, never as
    verdicts; no goalpost was moved.
- **GB10 prefill controls:** 7B Q4_K_M pp2048 clean null **0.9989×** (pass); 0.6B Q8_0 pp2048
  formal **0.9943×** — a **MISS** of the ≥0.995 bar by 0.07 %. Same-cell post-formal recheck:
  candidate 28188.17 vs baseline 28177.15 = **1.0004×**, ranges overlap
  (27918.90–28332.93 vs 27963.98–28451.97), paired signs mixed (−0.02 %, −0.93 %, −1.82 %,
  +1.04 %, +1.19 %). Recorded as "formal miss, not reproducible on recheck; ranges overlap", not
  as a pass. The 0.6B pp2048 cell is the only prefill cell coupled to #1107 (G3 tail rows); 7B
  Q4_K_M is the clean null, and A2000's 0.6B pp2048 measured 1.0040×.
- **A2000 prefill controls:** 0.6B Q8_0 pp2048 1.0040×, 7B Q4_K_M pp512 1.0012× — pass.
- **Identity controls:** both boxes identical (baseline and candidate output sha equal; 155 prompt tokens, 20 outputs). This is the 7B Q4_0 perf control; 7B Q4_K_M is an *affected* control (Q6_K attn_v moved) and is not claimed bitwise.

### Limits

- No kernel code changed, so `compute-sanitizer` was not re-run; no new nsys profile — gate
  attribution is single-gate A/B calibration (`1107-gates-*.toml`), not a profiler decomposition.
- End-to-end numeric change is the q8-activation rounding class; the record reports measured
  Δlogit/argmax/greedy calibration and the near-tie classification, not a bitwise-identity claim.
  Seven model-boxes flip at near-ties; two A2000 flips (Qwen3 Q8_0 ref margin 0.1082; Qwen2.5-0.5B
  0.1457) exceed D3a's 0.1 margin rule, so that HARD rule is **not protective** for this class and is
  **not met** at those flips. All flips still have ref margin < local Δ (pre-divergence `max|Δ|` up to
  0.97), the true controls (7B Q4_0/Q8_0/14B) are bitwise, and root accepts this as an explicit
  tolerance-class exception, not a HARD-gate pass.
- A2000 full-suite and fresh-process rmg runs fail because of pre-existing A2000 test-health issues
  (#1125, #1126): lib full-order 671/32/24, CLI bin 168/0/35, integration `template_e2e` 3/11
  (`cudaErrorIllegalAddress (700)` in `rms_norm_f32`), fresh rmg 32/3 on 0.5B and 0.6B. All failing
  tests pass individually on both baseline `ea7b714` and candidate `64720b5`; A2000 rmg is not
  claimed green, and A2000 evidence is the targeted #1107 set run in isolation plus the verifier's
  independent 3-round A/B. There is still no A2000 baseline row in `docs/TEST-BASELINES.md`.
- No forced-tier GPU run is claimed: bare `cargo test` does not call `config::from_env`, so
  `MINFER_DEVICE_TIER=1210` is ignored in lib tests (a forced-1210 gate-test still resolves
  Ampere/2048); the CLI honors it and the pure `device_tier::tests` pin `select_forced(1210) → 256`.
- Binary hashes are worktree-specific (independent clean builds of `64720b5` differ by 32 B:
  candidate `d494aea3…` vs `8a80c7f4…`; baseline `87c82040…` vs `498cd684…`, same rustc/CUDA
  targets/nvcc metadata); source commits + functional/performance replication are the audit basis.
  Formal artifacts are archived in `/tmp/1107/formal-bin/`; nuc11 `/tmp/1107/bin/minfer-cand` was
  overwritten at 18:31:40 (`d3914714…`) and is not a formal artifact.
- The A2000 tier keeps the Q4_K floor at 2048, so A2000's Qwen3 Q4_K_M gain is only the Q6_K arm
  (+7.5 %); the Q4_K shape-gate win remains GB10-only.
- README/SVG refresh is a new window (record 209); non-affected rows may move within window drift,
  and the memory column stays record 204/206's measurement (memory accounting unchanged by #1107).

### Follow-ups

- [#1124](https://github.com/yusiwen/minfer/issues/1124) — q4_K/q6_K f32 kernels lack a
  partial-superblock tail mask; found by the independent review, not hit by any real benchmark
  shape, kernel fix kept out of #1107.
- [#1125](https://github.com/yusiwen/minfer/issues/1125) — A2000 full-suite order failure
  (`cuda_decode_a_quant_fuse_bitwise` → `cuda_embed_rows_q4_1_reference`) and fresh-process rmg
  32/3 (same three tests); pre-existing (baseline-verified); needs state reset/order independence
  and an A2000 baseline row.
- [#1126](https://github.com/yusiwen/minfer/issues/1126) — A2000 `template_e2e` 3/11 with
  `cudaErrorIllegalAddress (700)` in `rms_norm_f32`; baseline fails identically; pre-existing.
- [#1108](https://github.com/yusiwen/minfer/issues/1108) — remaining small-model / Q5_K decode gap
  (lane occupancy, q5_K kernel, Q5_0/Q8_0 mix); #1107 closed the gate part.
- [#1109](https://github.com/yusiwen/minfer/issues/1109), [#1110](https://github.com/yusiwen/minfer/issues/1110),
  [#1111](https://github.com/yusiwen/minfer/issues/1111) — the remaining decode fronts (Q5_0 kernel,
  lane occupancy, small-id) under umbrella [#1105](https://github.com/yusiwen/minfer/issues/1105).

