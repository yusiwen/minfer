# 240 · #1170 — A2000 7B default prefill: current-master control, the wide 128×128 kernel measured negative, and the accept/redirect decision

> **Result**: #1170 carried #1069's A2000 7B default-prefill bar into a contained campaign. On current
> master `7401e798` (binary `8396ae9b…`) the RTX A2000 12 GB (`sm_86`) 7B `pp512` cells read
> **Q4_K_M 1,452.06 vs 1,565.53 = 0.9275× llama**, **Q5_K_M 1,330.75 vs 1,497.93 = 0.8884×**,
> **Q4_0 1,486.86 vs 1,661.83 = 0.8947×**, with the Qwen3-0.6B Q8_0 `pp2048` control at
> **13,926.23 vs 12,357.57 = 1.1269×** (bar ≥ 0.99 **PASS**). The three 7B rows reproduce record 227's
> 0.9252× / 0.8890× / 0.8943× within 0.3 points, so the recent decode work did not move them. The
> pre-registered candidate lever — the existing **wide 128×128 Q4_K kernel**
> (`mmq_raw_wide_nt_kernel`, KDR=8 and KDR=4, selected by `MINFER_MMQ_RAW_NB=0 MINFER_MMQ_RAW_WIDE=1
> [MINFER_MMQ_RAW_KD=4]`) — measured **negative**: **1,008.19 tok/s = 0.6440× llama** (wide8) and
> **917.07 = 0.5858×** (wide4), i.e. 0.69× / 0.63× of the BT arm, with **identical** greedy identity
> across the three arms (`03791cfc…`). Per-class nsys (7B Q4_K_M pp512, 2 passes averaged): minfer's
> raw-NB BT GEMM is **323.34 ms/pass vs llama 265.47 = 1.218×** (`attn_q` 1.299×, `attn_k` 1.509×,
> `attn_v` 1.579×, `attn_output` 1.294×, `ffn_gate` 1.180×, `ffn_up` 1.182×, `ffn_down` 1.236×);
> the wide arm's GEMM is **462.09 / 514.99 ms/pass = 1.741× / 1.940× llama** — its kernel alone is
> 1.43× / 1.59× slower than BT, and selecting it also drops the mode-2 fused A producers (+248
> launches/pass) and the `W_dsc` plane. Per the pre-registered decision rule — issue acceptance (b) —
> **accept the residual** for A2000 7B default prefill (A2000 stays a validation/transfer card: its
> decode rows and the 0.6B prefill control are ahead; the plan does not commit 7B prefill on Ampere)
> and **redirect the kernel campaign** to [#1209](https://github.com/yusiwen/minfer/issues/1209) (an
> Ampere 128-token raw-NB BT kernel that keeps the BT decode + mode-2 fusion window); #1170 closes as
> accepted/redirected. **Commit**: PR [#1210](https://github.com/yusiwen/minfer/pull/1210) merged as `75e8e660` (rebase): fixture `1d6b8dd5`, docs `75e8e660`; no engine change — minfer is
> master `7401e798` (binary `8396ae9b…`). **llama.cpp**:
> `ca3d5a3e1` (binary `034cb5b0…`). **Date**: 2026-12-30. **Box**: `nuc11btmi7` (x86_64; RTX A2000
> 12 GB `sm_86`; CUDA 12.8.93, driver 595.112.13, Rust 1.97.1). **Issues**:
> [#1170](https://github.com/yusiwen/minfer/issues/1170), [#1069](https://github.com/yusiwen/minfer/issues/1069),
> [#1071](https://github.com/yusiwen/minfer/issues/1071), follow-up
> [#1209](https://github.com/yusiwen/minfer/issues/1209); previous record
> [227](227-a2000-turing-closure.md).

## 1. Background and pre-registration

#1069's A2000/Turing closure (record 227) measured the A2000 7B default cells at 0.9252× / 0.8890× /
0.8943× llama (Q4_K_M / Q5_K_M / Q4_0 `pp512`, 0.6B Q8_0 `pp2048` control 1.1288×). It put the gap in
the **raw-NB BT prefill GEMM** (`mmq_raw_nb_bt_kernel<8,…>`, 64-token × 128-od tile; 1.19–1.48× llama's
instructions, 1.3–1.6× its L2 sectors at 2 blocks/SM vs llama's 1 `mul_mat_q<12,128,0>` block/SM) and
redirected to #1170 with the bar carried over.

The plan pre-registered on #1170 (2026-12-30, before any candidate run):

- **Fixture**: `scripts/bench_cells/1170-a2000.toml`, committed at `1d6b8dd5`. It has 4 cells: 3 nsys
  `pp512` cases (to identify which Q4_K kernel ran per arm) and one greedy identity. The window runs 5
  strict alternating rounds × 3 reps, with f16 KV, `n_ctx` 4096, default env + arm envs.
- **Candidate levers** (the existing kernels, no code change): the **wide 128×128 Q4_K kernel**
  (`mmq_raw_wide_nt_kernel`, 16-chain mma layout, llama's accumulator depth) at **KDR=8** and
  **KDR=4**, against the default raw-NB BT 64×128 kernel. The Q5_K and Q4_0 cells have no wide arm
  (the wide kernel is Q4_K/q8_0 only), so they are re-measured as the current control.
- **Bars** (carried from #1069): 7B Q4_K_M `pp512` ≥ 1.00× llama for a candidate arm; 7B Q5_K_M and
  Q4_0 ≥ 0.95×; 0.6B Q8_0 `pp2048` control ≥ 0.99×; identity identical across default/wide8/wide4.
- **Decision rule**: if neither wide arm separates above the default BT arm **and** reaches 1.00×
  llama, record the dated accept/redirect decision with the measured residual (issue acceptance (b)).
  If one does, implement the tier-gated selection and run the GB10/A2000/2080 Ti non-regression
  window before landing.

## 2. Current-master A2000 control

Window `~/1170/bench-a2000` on `nuc11` (preflight 15:49:03, run 15:49:29–15:56:31 local; GPU idle at
start; A2000 UUID pinned). The baseline is a clean build of current master `7401e798` on nuc11
(`8396ae9b3f81476d6751e24a2264db6aa9b34d051e99525d2ec9e7ae73dc5713`); llama-bench in the same
session is `ca3d5a3e1` (`034cb5b0…`). The window runs 5 alternating rounds × 3 reps, with f16 KV
and `n_ctx` 4096.

| cell | minfer (tok/s) | range | llama (tok/s) | range | ratio | optional planes (minfer) |
|---|---:|---|---:|---|---:|---|
| 7B Q4_K_M `pp512` | 1,452.06 | 1,445.57–1,479.94 | 1,565.53 | 1,561.13–1,609.29 | **0.9275×** | 249 admitted / 7 skipped |
| 7B Q5_K_M `pp512` | 1,330.75 | 1,325.13–1,335.33 | 1,497.93 | 1,496.51–1,503.59 | **0.8884×** | 87 / 0 |
| 7B Q4_0 `pp512` | 1,486.86 | 1,485.33–1,487.86 | 1,661.83 | 1,658.64–1,668.94 | **0.8947×** | 3 / 0 |
| 0.6B Q8_0 `pp2048` (control) | 13,926.23 | 13,876.50–13,969.24 | 12,357.57 | 12,325.64–12,386.36 | **1.1269×** | 253 / 0 |

All ranges separated. The control bar (≥ 0.99×) is **PASS**, and the three 7B cells **MISS** their
bars because no candidate lever reached them. `checks`: command/provenance/identity/nsys-expected
failures 0, `plane_skip_rounds` 5 (the Q4_K_M 7-skip rounds; allowed, not strict), plane-skip failures
0, `llama_build_commits_seen = ca3d5a3e1`.

## 3. The candidate lever — wide 128×128, measured negative

The existing wide kernel is a 128-token × 128-od tile with a 16-chain mma layout. Each warp owns a
private 16-od slice and reads the full 128-token tile, with pre-expanded int8 B slots in shared
memory. That gives it llama's accumulator depth and half the weight-tile re-reads of the BT 64×128
kernel. Selecting it on the Q4_K path needs `MINFER_MMQ_RAW_NB=0` (it is a fallback behind the raw-NB
BT arm) plus `MINFER_MMQ_RAW_WIDE=1`. KDR is picked from `MINFER_MMQ_RAW_KD`.

| 7B Q4_K_M `pp512` arm | minfer (tok/s) | range | ratio vs llama | vs BT arm |
|---|---:|---|---:|---:|
| default raw-NB BT (64×128) | 1,452.06 | 1,445.57–1,479.94 | 0.9275× | — |
| wide 128×128, KDR=8 | 1,008.19 | 1,002.71–1,022.93 | **0.6440×** | 0.694× |
| wide 128×128, KDR=4 | 917.07 | 905.27–927.32 | **0.5858×** | 0.632× |

Both pre-registered wide bars **fail**. The greedy identity `a2000-7b-q4km-134x20` (134-token prompt →
155 tokens, 20 greedy tokens, seed 42) is **identical** across default/wide8/wide4
(sha256 `03791cfc0a76fe3e222bcb86e6b854e32aac11d04227582e40bea4b6ab9740bc`), so the wide path is
numerically sound; the loss is performance only.

The nsys census (`a2000-nsys-7b-q4km-pp512-{bt,wide8,wide4}`, 2 prefill passes each) names the
kernels actually run and the extra work the wide arm picks up:

| arm | total launches | Q4_K kernel | Q4_K instances | Q4_K kernel time | notes |
|---|---:|---|---:|---:|---|
| bt | 1,139 | `mmq_raw_nb_bt_kernel<8,…>` | 332 | 545.06 ms (2 passes) | + `mmq_raw_nb_bt_q6k` 54; `swiglu_quant_nw_f32_t` 54; `rms_norm_quant_nw_f32_t` 110 |
| wide8 | 1,387 | `mmq_raw_wide_nt_kernel<8,…>` | 332 | 836.50 ms (2 passes) | + `quantize_q8_0_pad40` 194, `swiglu_f32` 54, `rms_norm_f32` 110 (+248 launches) |
| wide4 | 1,387 | `mmq_raw_wide_nt_kernel<4,…>` | 332 | 927.91 ms (2 passes) | same extra 248 launches |

Three separable causes:

- (a) the wide Q4_K kernel is **1.43× (KDR=8) / 1.59× (KDR=4) slower** than the BT kernel at the same
  shapes;
- (b) selecting it **drops the mode-2 fused A producers**: the `nb_bt_only` window proof assumes raw-NB
  BT consumers, so the generators fall back to `swiglu_f32` + `quantize_q8_0_pad40` and `rms_norm_f32`
  instead of `swiglu_quant_nw_f32_t` / `rms_norm_quant_nw_f32_t` (+248 launches/pass, ~30 ms/pass of
  extra non-GEMM work);
- (c) it bypasses the `W_dsc` plane (the wide arm admits 87 optional planes vs 249, and decodes scales
  from the raw block itself).

A bigger tile without the BT decode and fusion window is therefore not a drop-in.

## 4. Per-class GEMM decomposition

`perclass.py` maps every GEMM launch, in `cuda_gpu_trace` order, to the 197 matmul nodes of the
`MINFER_TRACE` prefill graph (28 layers × 7 + output; the output tail is excluded from the GEMM sum).
Minfer traces are this window's nsys cases (2 passes averaged). The llama trace is record 227's
`a2000-llama-7b-q4km-pp512.trace.csv`, taken with the same llama binary `034cb5b0…` and the same
harness protocol `-ngl 99 -t 20 -ub 2048 -fa on`; an ad-hoc `llama-bench -p 512 -n 0 -r 1` without
those flags measured 2,309.87 tok/s and is not comparable. Record 227's 1-pass llama trace reproduces
its table (265.47 ms/pass), and the bt arm reproduces record 227's 324.57 ms/pass at 323.34 ms/pass.

| class | llama ms/pass | bt ms/pass | bt ratio | wide8 ms/pass | wide8 ratio | wide4 ms/pass | wide4 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `attn_q` | 15.19 | 19.73 | **1.299×** | 30.38 | 2.000× | 33.87 | 2.229× |
| `attn_k` | 2.56 | 3.87 | **1.509×** | 6.08 | 2.371× | 8.58 | 3.350× |
| `attn_v` | 2.78 | 4.39 | **1.579×** | 5.16 | 1.857× | 6.78 | 2.439× |
| `attn_output` | 15.25 | 19.73 | **1.294×** | 30.42 | 1.994× | 33.86 | 2.220× |
| `ffn_gate` | 75.20 | 88.76 | **1.180×** | 135.39 | 1.800× | 147.80 | 1.965× |
| `ffn_up` | 75.09 | 88.78 | **1.182×** | 135.74 | 1.808× | 147.58 | 1.965× |
| `ffn_down` | 79.39 | 98.09 | **1.236×** | 118.93 | 1.498× | 136.52 | 1.720× |
| **GEMM total** | **265.47** | **323.34** | **1.218×** | **462.09** | **1.741×** | **514.99** | **1.940×** |

The bt arm's per-class profile (1.18–1.58× llama, largest on `attn_k`/`attn_v`, smallest on
`ffn_gate`/`ffn_up`) is record 227's ncu attribution unchanged. The gap is the 64×128 raw-NB BT
kernel's per-instruction/L2 efficiency (1.19–1.48× instructions, 1.3–1.6× L2 sectors at higher
occupancy), not planes, occupancy or non-GEMM work. The wide arm is worse in every class. Its
small-out classes (`attn_k`/`attn_v`) collapse furthest because the 128-token tile leaves fewer
blocks for the small-od grids (at `pp512`, grid x = 4 M-tiles instead of 8).

## 5. Decision — accept the residual, redirect the kernel campaign

The pre-registered rule fires: neither wide arm separates above the default BT arm, and neither
reaches 1.00× llama. **Decision (issue acceptance (b)):**

- **Accept the residual** for the A2000 7B default-prefill cells. A2000 remains a **validation/transfer
  card** in the plan: its decode rows are ahead (e.g. 7B Q4_K_M tg128 smoke 0.9983× with the tier-gated
  Q4_K plane absent, records 228/239), and its 0.6B Q8_0 `pp2048` prefill control is **1.1269×** ahead.
  7B default prefill is **not** a committed performance target on Ampere. The measured envelope is
  the table in §2 (0.9275× / 0.8884× / 0.8947×).
- **Redirect the remaining kernel work** to [#1209](https://github.com/yusiwen/minfer/issues/1209) —
  *Ampere (sm_86) 7B default prefill: 128-token raw-NB BT kernel campaign* — which inherits this
  window's baseline, the wide-tile negative, and the bar carried from #1069. Candidate directions
  recorded there:
  - an Ampere-tuned 128-token **BT** kernel that keeps the BT decode + mode-2 fusion window (the only
    lever large enough for the 1.22× GEMM gap);
  - KDR=4/2 BT instantiations (untested; 43,008 → ~29 KB smem, expected modest because occupancy is
    not the measured cause);
  - a small-shape path/K-split for `attn_k`/`attn_v`/`attn_q`/`attn_output` (1.5–1.6× but ~2.5 % of
    GEMM);
  - instruction/L2 parity against llama's `mul_mat_q<12,128,0>`.
- **#1170 closes** with this decision and the #1209 redirect; the decode campaign's "what remains"
  list no longer carries it.

Also closed out with this round's evidence: **#1135** and **#1142** were held open only for the
Qwen3-0.6B Q8_0 gap; record 239's clean window reads Qwen3-0.6B Q8_0 tg128 (f16 KV)
**304.94 vs 290.84 = 1.0485× llama** and Q4_K_M **413.21 vs 364.48 = 1.1337×**, so records 232–239
close the gap those tickets tracked (closing comments posted).

## 6. Verification

- **Fixture**: `scripts/bench_cells/1170-a2000.toml` committed `1d6b8dd5` before the window;
  `bench_matrix.py --selftest` passes; preflight on nuc11 passes (host, GPU UUID, idle, CUDA 12.8,
  binaries, 4 model hashes, 1 prompt).
- **Window** (`~/1170/bench-a2000`, copied to `~/.cache/minfer/1170/bench-a2000/`): `run` rc=0;
  20 cells/arms × 5 rounds + identity + 3 nsys cases; `checks` all 0; `errors` empty; two expected
  bar misses (wide8/wide4 vs llama), one bar pass (control).
- **Identity**: `a2000-7b-q4km-134x20` identical across bt/wide8/wide4, sha `03791cfc…`, 155 prompt
  tokens, 20 greedy tokens.
- **Per-class**: `~/.cache/minfer/1170/perclass.py`, `perclass-rec227.txt`; traces in
  `bench-a2000/nsys/*.trace.csv`; llama reference in `llama-7b-q4km-pp512.trace.csv` (record 227).
- **No engine change**: master `7401e798` binary `8396ae9b…`; no kernel, launcher, config, op,
  format, default or Metal change (`metal=false`); no launch site, test count or baseline row moves.
- **Docs**: new record 240; SUMMARY/index; `CUDA-DECODE-CAMPAIGN.md` (§0 cross-GPU closure, §5 what
  remains, §6 tickets); all doc gates green (links, hashes, line anchors, counts, includes, copies,
  citations, pins, anchor drift, status, baselines, book, figures, ADR, env vars, support matrix,
  dead code, source layout, `git diff --check`).
- **Record numbering**: the #1157 branch record was renumbered **240 → 242** (branch
  `fix/1157-c4-pre-divergence`, record 242; record 241 is #1179) before this record took 240.

## 7. Follow-ups and lessons

- **#1170 closed** (accepted/redirected to **#1209**); **#1209** owns the Ampere raw-NB BT kernel
  campaign with the carried bar and this baseline; **#1069/#1071** stay closed (record 227).
- **The decode campaign has no open committed front after record 240**: the Qwen3-0.6B Q8_0 gap
  (#1135/#1142) is closed by records 232–239 (record 239 window: 1.0485× llama), and the cross-GPU
  7B prefill residual is accepted/redirected here. Open non-decode items: #1179 (classifier
  Metal-trigger scope), #1157 (fix verified on branch, record 242, held for the MacBook record),
  #1197 (Repoint-pins), #1193 (Qwen2 `cells` precreate, blocked by #678), #1151's `od = 1024`
  residual, #1149 (RoPE cos/sin candidate), #1153/#856 (Metal), #1112 (TMA).
- **A bigger M-tile is not a drop-in when the fusion window is coupled to the kernel family.** The
  wide 128×128 kernel has the right tile shape on paper (half the weight-tile re-reads) and identical
  output, yet loses 30–40 % e2e: its Q4_K arm is untuned for the raw block, it loses the mode-2
  fused A producers by construction (the consumers must be raw-NB BT), and it bypasses the `W_dsc`
  plane. A future Ampere campaign has to raise the tile **inside** the BT family (keeping the raw
  decode and the pad40_t producer window), not switch families.
- **Measure the existing lever before writing a kernel.** The wide kernel was already in the tree
  behind an env knob. One 7-minute window both falsified it and re-anchored the current-master
  control, without touching the engine.
- Open items unchanged: #1193 (Qwen2 `cells` precreate — blocked by the #678 MacBook gate),
  #1151 (`od = 1024` residual), #1170 → #1209, #1157/#1179 (MacBook-gate classifier), #1153/#856
  (Metal), #1112 (TMA), #1197 (Repoint-pins tooling).

<- [239 · host nkv regime on the packed q8_0-KV decode split attention](./239-packed-hybrid-regime.md) · [Index](./index.md) · [CUDA optimization ledger](../CUDA_OPTIMIZATION.md)
