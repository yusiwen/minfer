# 186 · #1010 cross-GPU validation + #1022 non-raw prefill on nuc11 (A2000 sm_86 · 2080 Ti sm_75)

> **Result**: the first foreign-device matrix is measured. On the **RTX A2000 12 GB (`sm_86`,
> CUDA 12.8)** Qwen3-0.6B Q8_0 default beats the aligned llama.cpp build at every cell:
> **pp512 13 126.9 vs 12 153.2 = 1.0801×**, **pp1024 13 907.5 vs 12 680.4 = 1.0968×**,
> **pp2048 13 863.8 vs 12 526.3 = 1.1068×**. The same-session A2000 controls read: #1002 isolated
> (`pre-#1005 / A_FUSE=0`) **+2.03 %** (below the +3 % GB10 bar), #1005 (`A_FUSE=1 / pre-#1005`)
> **+0.87 %** (below the +1 % bar), #1006 (`default / A_FUSE=1`) **+3.46 %** (**above** the +1.5 %
> bar), combined `default / A_FUSE=0` **+6.48 %**. The **RTX 2080 Ti 22 GB (`sm_75`)** resolves the
> Turing tier (`mmq=false`) and uses no q8_0 panel / #1002 fusion; its f16 fallback is far behind
> llama at prefill (**0.0947× / 0.0480× / 0.0295×** at pp512/1024/2048) and at decode
> (**tg128 150.8 vs 350.4 = 0.4304×**). On A2000, #1022 default-on cells are **Q5_K_M 0.9550×**
> (W_dsc opt-in 0.9763×, +2.23 % over default), **Q4_0 0.9899×, Q4_1 1.0250×, Q5_0 0.9556×,
> Q5_1 0.9626×**, 0.5B f16-KV Q4_0 **0.4701×** / Q5_K_M **0.3022×** — measured only, no default
> change.
> **Correctness is not green**: the matrix found eight blockers, each with its own issue — #1033
> (q8_0 KV bytes vs CPU quantizer), #1034 (fused QKV epilogue bitwise), #1035 (14B GQA split
> decode at nkv=4095, A2000 only), #1036 (Qwen3 real-model tests OOM at 40960-token full context),
> #1037 (Turing suite: eight sm80+/smem-gated tests do not skip), #1038 (A2000/2080 Ti 7B false
> OOM; no default 7B cell could run), #1039 (Q4_0 raw-NB greedy diverges from generic on A2000)
> and #1040 (Qwen2.5-7B partial offload corrupts a 155-token prompt; a 93-token prompt is
> coherent). **#1010 is therefore not closed as a green validation**; this record is the full matrix
> and the evidence for those blockers.
> **Update 2026-12-19 (records 187–191)**: #1032/#1037 landed in PR #1049/#1051; #1036/#1038 are fixed by
> record [187](187-memory-accounting-and-7b-default.md); #1035/#1040 by record
> [188](188-stream-ordered-h2d-fill.md); #1033 by record
> [189](189-avx2-q8-quant-parity.md); #1034 by record
> [190](190-fused-rope-contraction-parity.md); and #1039 by record
> [191](191-legacy-raw-centered-nibbles.md). **All eight blockers are closed; #1010's validation
> is complete.** Current rows are A2000 688/0/23, 2080 Ti 688/0/23, GB10 686/0/22 (record 191);
> the §5 rows stay the 2026-12-17 pre-fix measurement. The post-#1039 GB10 Q4_0/Q5_0 legacy
> refresh is in record 191 §3.5 (#1058).
> **Update 2026-12-19 (#1068)**: A2000 0.5B cells improved from this record's 0.4701×/0.3022×
> (Q4_0/Q5_K_M) to **0.8792× / 0.8753× / 0.9269×** (Q4_0/Q4_K_M/Q5_K_M) after the tail paths; GB10
> reads 0.9834×/0.9571×/1.1439×. The 0.95 bar is missed on A2000 → #1074; record
> [194](./194-05b-tail-raw-nb.md). The §4.2 rows stay the pre-#1068 measurement.
> **Update 2026-12-19 (#1074, record [195](./195-05b-tail-p3-fusion-staging.md))**: with mode-1
> tail producer fusion and TAIL8 staging, A2000 0.5B reads **0.9279× / 0.9320× / 0.9319×**
> (Q4_0/Q4_K_M/Q5_K_M), up from #1068's 0.875/0.880/0.927; the 0.95 bar still misses and is
> accepted with the residual attributed (record 195 §4).
> **Update 2026-12-20 (#1072, record [197](./197-a2000-06b-q5k-mode2.md))**: the current-master
> A2000 0.6B control reads **Q5_K_M 0.9567×** (11,349.0 vs llama 11,863.1), **Q5_1 0.9702×**,
> **Q5_0 1.0022×** (already at parity via #1065's SWAR center), with Q4_0/Q4_1/Q8_0 controls
> 1.0162×/1.0239×/1.1060×. Extending K-quant mode-2 skip-write to Q5_K (gated by
> `MINFER_MMQ_Q5K_NB`) moves Q5_K_M to **0.9926× llama / +3.75 % over baseline** (separated);
> the Q5_1 `FULL` LEG4 experiment was rejected at 0.9920× and Q5_1 remains the accepted residual
> at 0.9713×. The §4.3 rows stay the 2026-12-17 measurement.
> **Update 2026-12-20 (#1081, record [198](./198-pad40-attn-output-fusion.md))**: the shared
> standalone attention-output `quantize_q8_0_pad40_t` prepass (56 launches / two passes) is now
> fused into the FA prefill epilogue; A2000 0.6B gains Q5_K_M **+2.69 %**, Q5_1 **+2.82 %**
> (0.9963× llama), Q5_0 +2.54 %, Q4_0 +2.67 %, Q4_1 +2.79 %, Q8_0 +0.08 %; GB10 Q5_K_M +3.46 %,
> Q4_0 +4.05 % with all controls flat-to-better. The §4.3 prepass rows stay the historical census.
> **Baseline correction**: the originally planned "pre-#1005 `40d3038^`" is **not** pre-#1005 —
> `41b189c1` and `40d3038` are the two #1005 fusion commits. The correct pre-#1005 baseline is
> **`73947b8`** (the #1002 commit, record-179 era); all control/identity/nsys runs were redone
> against it. `41b189c1` was kept only as `minfer-post1005-partial-41b189c1`.
> **llama.cpp**: aligned to the **actual spark binary build commit `ca3d5a3e1`**
> (`ca3d5a3e10d53f7ea672cb9b6178faca3e2807bc`), not the later source HEAD `184f65360`; the older
> campaign records' measured-reference citations were corrected to this build in #1032.
> **Date**: 2026-12-17. **Box**: `nuc11btmi7` (x86_64, 16 cores, 62 GiB RAM; A2000 12 GB + 2080 Ti
> 22 GB; driver 595.112.07; CUDA 12.8.93), idle. Code: `f5718c9` (minfer current), `73947b8`
> (pre-#1005 baseline), `ca3d5a3e1` (llama.cpp build).

## 1. Matrix and device facts

| family / target | device | status | key facts |
|---|---|---|---|
| Turing `sm_75` | RTX 2080 Ti 22 GB | **measured** | cc 7.5; 22 001 MiB; tier **Turing** (`mmq=false`, Adopted); no KDR line (MMQ off); batch 8 is the tier-table value (no independent runtime log captured); no q8_0 panel / #1002 fusion; 64 KB SMEM opt-in |
| Ampere `sm_86` | RTX A2000 12 GB | **measured** | cc 8.6; 11 906 MiB; tier **Ampere** (`mmq=true`, Adopted); **KDR = 2** (23 552 B of 101 376 B cap, 4 blocks/SM) — the issue's "4 or 8" assumption does not hold here; q8_0 pad48/p32 optional planes resident |
| Volta `sm_70/72` | — | `not available — no hardware` | — |
| Orin `sm_87` | — | `not available — no hardware` | no unified-memory device on nuc11 |
| Ada `sm_89` / Hopper `sm_90` / Blackwell `sm_100/120` | — | `not available — no hardware` | — |
| GB10 `sm_121` | `dgxspark` | **reference only, not re-run** | spark was training; previous records reused |

Per-device build target: both GPUs are covered by the same CUDA 12.8 build (`minfer` targets
`sm_70,72,75,80,86,87,89,90,100,120` + PTX `compute_120`; `llama-bench` targets `sm_75` + `sm_86`).
Driver/CUDA/toolkit are identical on both nuc11 devices. Memory totals above are `cudaMemGetInfo`
totals.

**llama-bench alignment.** spark's `build/bin/llama-bench` (mtime 2026-08-29) embeds build commit
`ca3d5a3e1`, although its source checkout later moved to `184f65360`. nuc11 was built from
`ca3d5a3e10d53f7ea672cb9b6178faca3e2807bc` with the spark CMake options
(`Release`, `GGML_CUDA=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`,
`GGML_CUDA_COMPRESSION_MODE=size`, `GGML_NATIVE=ON`, `GGML_OPENMP=ON`, `BUILD_SHARED_LIBS=ON`,
GCC 13.3.0). The #1032 audit corrected the earlier campaign records' measured-reference citations
to this build commit. `184f65360` remains only the later source-checkout HEAD, not the measured
binary. Unavoidable differences: CUDA 13.0 vs 12.8; target `sm_121a` vs `sm_75+sm_86`;
`GGML_CUDA_NCCL=ON` vs `OFF` (no libnccl on nuc11, not installed); driver 580.196.07 vs
595.112.07; GB10 aarch64 vs x86_64. Benchmark flags were identical on both engines:
`llama-bench -p N -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on`; `minfer bench -p N -n 8 -r 3
--n-ctx 4096 -o json`. The 134-token identity prompt is a newly constructed deterministic prompt
(sha256 `fea438e6…`; full text in §8). The original spark prompt text was not recoverable, so the
A2000/2080 Ti identity checks compare current/baseline/controls on this same prompt.

## 2. #1010 — RTX A2000 (`sm_86`, non-GB10 sm_80+ row)

### 2.1 Qwen3-0.6B Q8_0 cells (`pp512 / pp1024 / pp2048`)

5 strict alternating rounds; `pp2048` and controls share one session (`ctrl-pre1005`); pp512/1024
are their own 5-round sessions. Rounds are tok/s in run order.

| cell | llama rounds | llama med | minfer rounds | minfer med | ratio |
|---|---|---:|---|---:|---:|
| pp512 | 12,134.5, 12,153.2, 12,251.0, 11,870.0, 12,274.7 | 12,153.2 | 13,088.6, 13,152.0, 13,166.9, 13,050.2, 13,126.9 | 13,126.9 | **1.0801×** |
| pp1024 | 12,680.4, 12,691.9, 12,742.4, 12,496.2, 12,635.5 | 12,680.4 | 13,931.6, 13,909.1, 13,907.5, 13,866.6, 13,830.0 | 13,907.5 | **1.0968×** |
| pp2048 | 12,778.1, 12,542.0, 12,438.8, 12,526.3, 12,399.8 | 12,526.3 | 14,112.1, 13,939.0, 13,783.9, 13,863.8, 13,750.5 | 13,863.8 | **1.1068×** |

The A2000 flips the GB10 pp2048 result (GB10 default was 0.962× in record 174): here the aligned
llama build is the slower side. Absolute A2000 throughput is lower than GB10 (13.9k vs ~25k tok/s),
so the cross-GPU claim is about the same-cell ratio and the launch/mechanism proof, not absolute
speed.

### 2.2 Same-session controls and pre-registered bars (`pp2048`, 5 rounds)

| arm | rounds | median tok/s | vs llama | vs A_FUSE=0 |
|---|---|---:|---:|---:|
| llama | 12,778.1, 12,542.0, 12,438.8, 12,526.3, 12,399.8 | 12,526.3 | 1.0000× | — |
| current default | 14,112.1, 13,939.0, 13,783.9, 13,863.8, 13,750.5 | 13,863.8 | **1.1068×** | 1.0648× (+6.48 %) |
| current `MINFER_MMQ_A_FUSE=0` | 13,159.2, 13,020.7, 13,024.4, 12,965.9, 12,858.5 | 13,020.7 | 1.0395× | 1.0000× |
| current `MINFER_MMQ_A_FUSE=1` | 13,565.8, 13,400.2, 13,426.3, 13,301.2, 13,222.9 | 13,400.2 | 1.0698× | 1.0291× (+2.91 %) |
| pre-#1005 `73947b8` | 13,342.2, 13,284.6, 13,315.6, 13,180.9, 13,147.1 | 13,284.6 | 1.0605× | 1.0203× (+2.03 %) |

Derived checks on the A2000 (same session; `A_FUSE=2` is default, `1` = fused producers + f32
written, `0` = producers off):

| change | comparison | A2000 result | GB10 pre-registered bar | verdict on A2000 |
|---|---|---:|---:|---|
| #1002 producer fusion | `pre-#1005 / A_FUSE=0` | **+2.03 %** | ≥ +3 % | **miss** (below bar) |
| #1005 attention-output fusion | `A_FUSE=1 / pre-#1005` | **+0.87 %** | ≥ +1 % | **miss** (threshold flat) |
| #1006 skip f32 write | `default / A_FUSE=1` | **+3.46 %** | ≥ +1.5 % | **pass** |
| #1005 + #1006 combined | `default / pre-#1005` | **+4.36 %** | — | recorded |
| all fusion vs off | `default / A_FUSE=0` | **+6.48 %** | — | recorded |

So on A2000 the pure #1002 producer effect is smaller than on GB10 (+2.03 % vs +5.75 %), the #1005
attention-output fusion is nearly flat (+0.87 %), and #1006 carries most of the remaining gain
(+3.46 %). These are recorded performance misses (no gate/default change in this issue). The
launch-count proof still holds.

### 2.3 `nsys` launch census (A2000, two prefill passes, 0.6B Q8_0 pp2048)

Profiles are `bench -p 2048 -n 0 -r 1` (one warm-up + one measured pass), `nsys profile -t cuda`.

| profile | `quantize_q8_0_a_swz` | fused norm | fused SwiGLU | `fa_prefill_kv` | total kernel launches |
|---|---:|---:|---:|---:|---:|
| pre-#1005 `73947b8` | **56** | 110 `rms_norm_quant_swz` | 54 `swiglu_quant_swz` | 56 ordinary | 1 356 |
| current `A_FUSE=0` | **220** | 0 | 0 (56 `swiglu_f32`) | 56 ordinary | 1 520 |
| current `A_FUSE=1` | **0** | 110 `rms_norm_quant_swz` | 54 `swiglu_quant_swz` | 56 Q8OUT, no skip | 1 300 |
| current default (`A_FUSE=2`) | **0** | **110 `rms_norm_quant_swz_nw`** | **54 `swiglu_quant_swz_nw`** | **56 Q8OUT** | 1 300 |

The expected sm_80+ outcome holds: the standalone prepass disappears (220 → 0; #1002 alone takes
it 220 → 56, #1005 takes the last 56 → 0) and the prepass work moves into the `_nw` producers. The
A2000 panel path is `mmq_raw_wide_nt_kernel<(int)4,(bool)1>` (386 launches in the default profile).

### 2.4 Memory-constrained row: 7B and plane admission

The A2000 is the required small-VRAM row. 0.6B runs, but **no default 7B cell could run**; all fail
in `GraphAllocator::memory_budget` (#1038). Observed (default configuration, n_ctx 4096):

| model | raw weights (offload line) | allocator `weights` | budget at failure | outcome |
|---|---:|---:|---:|---|
| Qwen2.5-7B Q4_K_M | 4 460.4 MiB | 9 121 MiB | 1 532 MiB | OOM panic (`pp512`, 5/5 rounds) |
| Qwen2.5-7B Q5_K_M | 5 186.9 MiB | 8 423 MiB | 2 150 MiB | OOM panic (`pp2048`) |
| Qwen2.5-7B Q4_0 | 4 220.4 MiB | 5 574 MiB | 4 467 MiB | OOM panic (`pp2048`) |
| Qwen2.5-7B Q8_0 | 7 717.7 MiB | 8 186 MiB (planes off) | 2 556 MiB | default did not finish loading (~3 min, 11.9/11.9 GiB VRAM, killed); planes-off failed quickly |

The allocator counts already-resident weights (raw + optional planes) against three quarters of the
*remaining* free memory after persistent KV, so a physically fitting 7B load is refused. Optional
planes are admitted by a registration-time free-memory race. `MINFER_MMQ_Q4K_DSC=0` etc. lowered
Q4_K_M `weights` to 4 664 MiB but still failed by 8 MiB (4 664 + 134 pooled + 37 activation vs
4 827 budget); `MINFER_GPU_LAYERS=24` alone failed (5 878 vs 4 019). The only A2000 default/fallback
cell that ran was **Q4_K_M pp512 with planes disabled and `MINFER_GPU_LAYERS=24`**: **130.07 tok/s**
vs llama **1 543.27 tok/s = 0.0843×** (one round; 24 GPU + 4 CPU layers). Its long-prompt output is
corrupt (#1040); full 28-layer GPU fallback (`planes off`, f16 KV, n_ctx 512) and full CPU are
coherent on a 155-token prompt. For 0.6B Q8_0 plane accounting, the allocator reads 1 903 MiB vs
604 MiB raw in the Qwen3 test, with the pad48 panel kernel taken; no plane-skip warning was logged.

### 2.5 Identity and suite (A2000)

- `cuda_prefill_mmq_parity`: **passed**.
- 134-token / 40-greedy identity (prompt §8): current, pre-#1005 `73947b8`, `A_FUSE=0`, `A_FUSE=1`
  all produced the same output (sha256 `28e4be1603115ad35beccce72da84e01f405da7bce286a2f932cd1806ac3c47b`).
- Full CUDA suite: engine lib **678 passed / 6 failed / 23 ignored**; all targets **892 passed /
  6 failed / 64 ignored** (9 integration test binaries + CLI unit tests; 64 ignored = 23 lib + 35
  CLI + 6 conversation). Failures: #1033, #1034, #1035, #1036 (three Qwen3 tests).

## 3. #1010 — RTX 2080 Ti (`sm_75`, pre-sm_80 row)

### 3.1 Qwen3-0.6B Q8_0 cells and decode

5 strict alternating rounds (controls 2 rounds); 64 KB shared-memory opt-in refused the large f16
GEMM prewarm tiles and the hd-128 FA prefill. The fallback is the generic f16 GEMM path.

| cell | llama rounds | llama med | minfer rounds | minfer med | ratio |
|---|---|---:|---|---:|---:|
| pp512 | 20,024.7, 20,158.3, 20,158.8, 20,029.1, 20,016.7 | 20,029.1 | 1,897.4, 1,889.5, 1,896.0, 1,896.0, 1,896.4 | 1,896.0 | **0.0947×** |
| pp1024 | 24,625.4, 24,505.3, 24,541.9, 24,388.0, 24,235.0 | 24,505.3 | 1,176.5, 1,176.5, 1,176.8, 1,176.9, 1,176.8 | 1,176.8 | **0.0480×** |
| pp2048 | 22,179.8, 22,113.9, 21,996.0, 22,009.1, 21,932.1 | 22,009.1 | 648.7, 649.0, 649.3, 649.1, 649.5 | 649.1 | **0.0295×** |
| `tg128` decode (3 rounds) | 350.0, 350.7, 350.4 | 350.4 | 150.1, 150.8, 150.9 | 150.8 | **0.4304×** |
| pp2048 control-pre1005 (2 rounds) | 22,657.0, 22,321.5 | 22,489.2 | 648.0, 648.8 | 648.4 | **0.0288×** |

Controls: `default` vs `pre-#1005 73947b8` read **648.38 vs 649.03** (2 rounds), i.e. flat; the
earlier 3-round cell also had `A_FUSE=0` 649.75 / `A_FUSE=1` 649.72 vs default 649.70 (within noise).
No fusion path exists on this tier; `A_FUSE` is a no-op. The huge prefill gap is the expected
mechanism (no MMQ / panel; f16 fallback with 64 KB SMEM), but its size (0.0295× at pp2048, worsening
with N) is the §9.1 decision input. No gate change was made here.

### 3.2 `nsys` census (2080 Ti, 2 passes, 0.6B cells)

| profile | total launches | q8_0 panel | fused producers | `fa_prefill_kv` | top kernels |
|---|---:|---:|---:|---:|---|
| Q8_0 default | 2 072 | **0** `quantize_q8_0_a_swz` | **0** `_nw` | **0** | `gemm_f16_nt_kernel_t<128,32,false>` 386; `dequant_q8_0_f16` 386; `convert_f32_f16_kernel` 386; `gqa_attn_f32_f16kv` 56; `rms_norm_f32` 222; `swiglu_f32` 56; `store_kv_f16` 112; `quantize_q8_0_pad40` 2 |
| Q5_K_M default | 2 070 | 0 | 0 | 0 | `gemm_f16_nt_kernel_t<128,32,false>` 386; `dequant_q5_k_f16` 332; `dequant_q6_k_f16` 54; `gqa_attn_f32_f16kv` 56; `rms_norm_f32` 222; `swiglu_f32` 56 |
| Q4_0 default | 2 072 | 0 | 0 | 0 | `gemm_f16_nt_kernel_t<128,32,false>` 386; `dequant_q4_0_f16` 386; `dequant_q6_k_f16` 54; `gqa_attn_f32_f16kv` 56; `rms_norm_f32` 222; `swiglu_f32` 56 |

Pre-#1005 and current are identical (2 072 launches, same top kernels). The expected pre-sm_80
outcome holds: no q8_0 panel, no fused producer, no FA prefill. Decode uses 2 `q8_0_p32_q8_mmvq`
launches, so the p32 optional plane is registered/used on this card even though the panel is off.

### 3.3 7B and #1022 fallback on 2080 Ti

Default 7B cells all fail the same budget check (#1038): Q4_K_M `weights 16 996 MiB` / budget
3 075 MiB; Q5_K_M 17 110 / 3 074; Q4_0 17 243 / 3 134. The high counts include optional planes and
the f16 fallback's `w16_cache`. Q8_0 default did not finish loading (22.0/22.0 GiB VRAM after
~69 s, killed). With both planes and `w16_cache` disabled (`MINFER_NO_W16CACHE=1`), the 7B fallback
runs (pp512; llama against each):

| model (fallback) | llama rounds | llama med | minfer rounds | minfer med | ratio |
|---|---|---:|---|---:|---:|
| 7B Q4_K_M, planes off + no w16 | 2,865.1, 2,854.5, 2,842.3 | 2,854.5 | 571.3, 570.7, 569.8 | 570.7 | **0.1999×** |
| 7B Q8_0, planes off + no w16 | 3,000.7, 3,009.2, 3,001.1 | 3,001.1 | 566.5, 565.8, 565.6 | 565.8 | **0.1885×** |
| 7B Q5_K_M, planes off + no w16 (2 r) | 2,761.5, 2,757.4 | 2,759.4 | 567.5, 566.5 | 567.0 | **0.2055×** |
| 7B Q4_0, planes off + no w16 (2 r) | 3,158.9, 3,138.7 | 3,148.8 | 568.1, 567.5 | 567.8 | **0.1803×** |

The 7B fallback outputs are coherent on simple prompts and match the `MINFER_MMQ=0` generic control
(20-greedy identity: Q4_K_M sha `816ca99a…`, Q8_0 sha `a1cacc4a…`). Default 7B remains blocked.

**#1022 fallback (0.6B, pp2048, default = generic fallback; raw-NB/W_dsc unavailable on Turing):**

| model | rounds (llama / minfer) | llama med | minfer med | ratio |
|---|---|---:|---:|---:|
| Q5_K_M (3 rounds) | 20,428.0, 20,257.1, 20,187.9 / 649.4, 649.6, 649.9 | 20,257.1 | 649.6 | 0.0321× |
| Q4_0 (3 rounds) | 21,582.2, 21,430.0, 21,417.0 / 649.8, 649.6, 649.8 | 21,430.0 | 649.8 | 0.0303× |
| Q4_1 (2 rounds) | 20,443.2, 20,477.4 / 649.8, 650.1 | 20,460.3 | 649.9 | 0.0318× |
| Q5_0 (2 rounds) | 20,653.1, 20,693.3 / 650.5, 650.6 | 20,673.2 | 650.5 | 0.0315× |
| Q5_1 (2 rounds) | 19,734.1, 19,728.1 / 650.7, 650.8 | 19,731.1 | 650.7 | 0.0330× |

All five #1022 0.6B models produce greedy output identical to `MINFER_MMQ=0` (no raw-NB path is
selected). The fallback is uniform ~650 tok/s, dominated by the f16 prefill. No parity claim is
made on this row.

### 3.4 Identity and suite (2080 Ti)

- `cuda_prefill_mmq_parity`: **passed**.
- 134-token / 40-greedy identity: current, pre-#1005 `73947b8`, `A_FUSE=0`, `A_FUSE=1` all match
  (sha256 `2cf741976b875d80d54c8bf9382bf59aced3378fdc4e9f5e5b91800af2d63b05`). The device's own
  fallback output differs from the A2000 output, as expected for a different compute path, and is
  only compared within the 2080 Ti.
- Full CUDA suite: engine lib **671 passed / 13 failed / 23 ignored**; all targets **885 passed /
  13 failed / 64 ignored**. Of the 13 failures, 5 are generic (#1033, #1034, #1036 ×3) and 8 are
  Turing capability-gating gaps (#1037).

## 4. #1022 — RTX A2000 (non-raw prefill, measured only)

### 4.1 Q5_K_M default and W_dsc opt-in (0.6B, pp2048, 5 rounds)

| arm | rounds | median tok/s | vs llama | vs default |
|---|---|---:|---:|---:|
| llama | 11,819.2, 11,891.2, 11,845.6, 11,808.5, 11,784.3 | 11,819.2 | 1.0000× | — |
| default raw-NB | 11,304.4, 11,287.6, 11,314.2, 11,282.5, 11,223.5 | 11,287.6 | **0.9550×** | 1.0000× |
| `MINFER_MMQ_Q5K_DSC=1` | 11,539.1, 11,536.0, 11,543.4, 11,548.4, 11,474.8 | 11,539.1 | **0.9763×** | **1.0223× (+2.23 %)** |

On A2000, default Q5_K_M does not reach llama parity (0.9550×); the opt-in W_dsc plane gains
+2.23 % but still ends below llama (0.9763×). On GB10 the same cells were 1.0177× / 1.0813×
(record 184). 7B Q5_K_M could not run on A2000 (#1038). The W_dsc default-promotion decision stays
in #1031; this row is measurement only.

**Update 2026-12-19 (#1031)**: the decision is to keep `MINFER_MMQ_Q5K_DSC` opt-in. The opt-in
plane is now MatMul-only and MMQ-device-gated (7B Q5_K_M plane 1,452.94 → 1,323.00 MiB). Re-run
on A2000 with the current tree: 0.6B pp2048 default 11,473.3 vs opt-in 11,660.5 tok/s
(0.9582× / 0.9739× llama, +1.63 % over default); 7B pp512 default 1,285.5 (0.8453×) vs opt-in
1,275.4 (0.8387×). The opt-in 7B load skips `q5k_dsc` and then `q6k_*` planes against the
3,431 MiB cap, raising peak VRAM 9,663 → 10,201 MiB. See record 184 §5.

### 4.2 Legacy cells (0.6B and 0.5B f16-KV, pp2048, 5 rounds)

| cell | llama rounds | llama med | minfer rounds | minfer med | ratio |
|---|---|---:|---|---:|---:|
| Q4_0 | 12,309.9, 12,361.5, 12,284.8, 12,315.2, 12,276.8 | 12,309.9 | 12,225.4, 12,185.3, 12,171.1, 12,209.4, 12,169.8 | 12,185.3 | **0.9899×** |
| Q4_1 | 12,001.1, 11,984.6, 11,942.3, 12,006.1, 11,970.4 | 11,984.6 | 12,289.0, 12,286.6, 12,283.8, 12,258.7, 12,277.3 | 12,283.8 | **1.0250×** |
| Q5_0 | 11,891.0, 11,904.8, 11,912.2, 11,886.3, 11,911.3 | 11,904.8 | 11,392.1, 11,395.5, 11,351.4, 11,375.9, 11,348.4 | 11,375.9 | **0.9556×** |
| Q5_1 | 11,758.5, 11,733.3, 11,733.3, 11,760.1, 11,751.0 | 11,751.0 | 11,322.3, 11,311.3, 11,303.3, 11,337.8, 11,287.1 | 11,311.3 | **0.9626×** |
| 0.5B Q4_0, f16 KV | 16,717.0, 16,721.7, 16,754.0, 16,642.9, 16,761.6 | 16,721.7 | 7,835.6, 7,842.2, 7,871.3, 7,873.1, 7,861.6 | 7,861.6 | **0.4701×** |
| 0.5B Q5_K_M, f16 KV | 15,557.2, 15,519.3, 15,617.5, 15,579.8, 15,574.7 | 15,574.7 | 4,707.4, 4,711.9, 4,703.3, 4,710.7, 4,703.1 | 4,707.4 | **0.3022×** |

Only Q4_1 clears 1.00× on A2000; the GB10 claims were 1.17–1.18× (Q4_0/Q4_1) and 1.13×
(Q5_0/Q5_1), so the cross-GPU **performance** misses are recorded, not treated as gate failures
(no default change requested; #1022 is measurement-only on nuc11). The post-#1039 GB10 refresh
reads raw-vs-llama **1.1676× / 1.1158×** for Q4_0/Q5_0 (record 191 §3.5). The 0.5B cells reproduce
the known non-256 tail limitation (record 185: 0.524× / 0.340× on GB10; post-#1039 Q4_0 refresh
0.5231×); A2000 reads 0.4701× / 0.3022×. **Update #1068 (record
[194](./194-05b-tail-raw-nb.md))**: with the legacy raw-NB / Q8_0 panel tail, A2000 0.5B now reads
0.8792× / 0.8753× / 0.9269× (Q4_0/Q4_K_M/Q5_K_M), still below the 0.95 bar (#1074). The rows above
stay the pre-#1068 measurement.

### 4.3 `nsys` census (A2000, 0.6B Q5_K_M and Q4_0, 2 passes)

| profile | standalone `quantize_q8_0_a_*` | raw-NB kernels | fused producers | FA prefill | total launches |
|---|---:|---|---:|---:|---:|
| Q5_K_M default | 56 `quantize_q8_0_pad40_t` (not swz) | 332 `mmq_raw_nb_bt_kernel<8,0,1,0>` + 54 `mmq_raw_nb_bt_q6k_kernel<2,1>` | 110 `rms_norm_quant_f32_t` + 54 `swiglu_quant_f32_t` (non-`_nw` producers) | 56 | 1 354 |
| Q5_K_M `Q5K_DSC=1` | same | 332 `mmq_raw_nb_bt_kernel<8,1,1,0>` + 54 q6k | same | 56 | 1 354 |
| Q4_0 default | 56 `quantize_q8_0_pad40_t` | 386 `mmq_raw_nb_bt_kernel<8,0,0,1>` | 110 `rms_norm_quant_nw_f32_t` + 54 `swiglu_quant_nw_f32_t` | 56 | 1 356 |

The raw-NB kernels are active on A2000 (`<8,0,1,0>` Q5_K, `<8,0,0,1>` Q4_0); the DSC toggle switches
`<8,0,1,0>` → `<8,1,1,0>` with identical launch counts. The q8_0 prepass has no `_swz` kernel in
these non-raw cells. Q4_0 mode-2 producer skip is visible as `_nw` producers.

### 4.4 Greedy identity and the Q4_0 divergence (A2000, 20 greedy tokens, 134-token prompt)

- Q5_K_M: default == `MINFER_MMQ_Q5K_NB=0` == `MINFER_MMQ_Q5K_DSC=1`
  (sha `7083802f…`).
- Q4_1: default == `MINFER_MMQ_LEGACY_NB=0`; Q5_0: equal; Q5_1: equal.
- **Q4_0 0.6B: default != `MINFER_MMQ_LEGACY_NB=0`**; default == `A_FUSE=0` == `A_FUSE=1`;
  `LEGACY_NB=0` == `RAW_NB=0` == `MMQ=0` (isolation table in #1039). The first 20 tokens differ
  after a shared prefix. 0.5B Q4_0 f16-KV repeats the divergence; 0.5B Q5_K_M matches.
- 2080 Ti fallback: all five 0.6B models match `MINFER_MMQ=0` (no raw-NB path). 7B fallback matches
  generic on simple prompts (20-greedy identity for Q4_K_M/Q8_0). 7B partial offload long-prompt
  degeneration is tracked in #1040.

## 5. Correctness, suite counts and blockers

| device | engine lib | all targets | `cuda_prefill_mmq_parity` | failing tests |
|---|---:|---:|---|---|
| A2000 `sm_86` | **678 / 6 / 23** | **892 / 6 / 64** | pass | #1033, #1034, #1035, #1036 ×3 |
| 2080 Ti `sm_75` | **671 / 13 / 23** | **885 / 13 / 64** | pass | #1033, #1034, #1036 ×3, #1037 ×8 |

`all targets` = engine lib + CLI unit tests (168/0/35) + 9 integration test binaries (46/0/6). "passed
/ failed / ignored". Both runs used `--no-fail-fast`; the engine-lib failure counts are the same as
the first full run.

| issue | finding | status / next |
|---|---|---|
| #1033 | q8_0 KV store bytes != CPU quantizer on x86_64 A2000 + 2080 Ti (`cuda_q8_0_store_matches_the_cpu_quantizer`) | **fixed** — AVX2 `127/amax` vs `1/d` tie; record [189](189-avx2-q8-quant-parity.md) |
| #1034 | fused QKV epilogue bitwise probe fails on both (`cuda_fused_qkv_epilogue_bitwise`, 14B f16=false q section) | **fixed** — RoPE FMA contraction across TUs; record [190](190-fused-rope-contraction-parity.md) |
| #1035 | 14B GQA split-decode parity fails at `nkv=4095` on A2000 only (deterministic; 2080 Ti passes) | **fixed** — same oversized-H2D race; record [188](188-stream-ordered-h2d-fill.md) |
| #1036 | Qwen3 real-model tests OOM at full 40960 context on A2000 (12 GB) and 2080 Ti (22 GB) | **fixed** — bounded test context; record [187](187-memory-accounting-and-7b-default.md) |
| #1037 | Turing suite: 8 sm80+/smem-gated tests fail instead of skipping | **fixed** — PR #1051 / `78cce67` |
| #1038 | A2000/2080 Ti 7B default false OOM: resident weights (+ optional planes / w16_cache) re-checked against 3/4 of remaining free; all default 7B cells blocked | **fixed** — E4 accounting + plane cap; record [187](187-memory-accounting-and-7b-default.md) |
| #1039 | Q4_0 raw-NB greedy output diverges from generic on A2000 (0.6B, 0.5B f16-KV); Q4_1/Q5_0/Q5_1/Q5_K_M match | **fixed** — center Q4_0/Q5_0 nibbles like generic; record [191](191-legacy-raw-centered-nibbles.md) |
| #1040 | Qwen2.5-7B partial offload corrupts a 155-token prompt on A2000 (24/27 layers; 93-token prompt coherent; threshold not bisected); full GPU/CPU coherent | **fixed** — threshold is the 2 MiB H2D fill; record [188](188-stream-ordered-h2d-fill.md) |

Consequences for #1010 acceptance:
- pre-sm_80 row: **no** q8_0 panel/fusion/FA path was used (nsys), and the tier is Turing. The
  fallback performance is measured. The correctness suite has 13 failures, 8 of them test-gating
  and 5 generic blockers, so the pre-sm_80 correctness claim is **not clean**.
- sm_80+ row: A2000 launch census shows the expected prepass removal (220 → 0; `_nw` producers).
  Bit-identity of the full suite is **blocked** by #1033/#1034/#1035/#1036, so "bit-identical
  correctness" cannot be claimed as green.
- low-memory row: 0.6B runs; default 7B is blocked by #1038; the one fallback run measures.
  Partial-offload long-prompt correctness is blocked by #1040. Optional-plane admission was
  observed to differ by card (A2000 vs 2080 Ti `weights` for the same 7B model), a direct finding
  for #1038.
- #1002 control: present and same-session on A2000; result +2.03 % isolated #1002 / +6.48 % combined.
- #1005/#1006 bars checked; no gate change. Unmeasured families are marked.

## 6. Device-tier provenance and follow-ups

- **A2000**: tier `Ampere` (`mmq=true`) is confirmed; KDR resolves to **2** (not 4/8) with 4
  blocks/SM; optional q8_0 pad48/p32 planes were resident at 0.6B; the panel and `_nw` producers
  are active. No tier/provenance change is proposed.
- **2080 Ti**: tier `Turing` (`mmq=false`) is confirmed; the §9.1 field measurements are filled
  (prefill 0.0295–0.0947×, tg128 0.4304×; full suite not clean, so "everything passes" is false).
  The large prefill gap is the decision input for the §9.1 remedy (Turing MMA vs cuBLAS fallback).
  This record does **not** change `mmq_available` or promote provenance while correctness blockers
  are open. See `docs/DEVICE-ADAPTATION-PLAN.md` §9.1.
- **#1022**: A2000 raw-NB defaults are measured only; they do not change defaults or #1031. Q4_0
  raw-NB greedy divergence (#1039) and 7B blockers mean no cross-GPU promotion claim.
- **#1032**: audit complete. The measured-reference citations in records 158, 159, 166, 172, 177
  and 183–185, `CUDA-PREFILL-GEMM-CAMPAIGN.md` and `LLAMA-CPP-MMQ-ANALYSIS.md` now name the
  measured spark binary build `ca3d5a3e1` (`ca3d5a3e10d53f7ea672cb9b6178faca3e2807bc`), not
  `184f65360`. `184f65360` remains only where the source tree is meant: record 161's source
  reading, this record's source-checkout HEAD, and ADR-0074's separate 2026-11-05 measurement
  against the later b11829 build. No measured number changed.

## 7. Reproduction and artifacts

All commands ran on nuc11 with `PATH=/usr/local/cuda-12.8/bin:$PATH`,
`CUDA_HOME=/usr/local/cuda-12.8`, `cargo +1.97.1`, and GPU selection by UUID
(`CUDA_VISIBLE_DEVICES=GPU-486e000f-774b-addd-049c-d4543516f352` for A2000,
`GPU-5e8c7119-74b3-d529-3205-2c8f1ce0a66f` for 2080 Ti). Paths on nuc11:
`/home/yusiwen/nuc11-1010/{bin,logs,results,ENV-PREP.md,RUNBOOK.md,env.sh,models-runbook.tsv}`.
`bin/` holds `minfer-current-f5718c9`, `minfer-pre1005-73947b8`,
`minfer-post1005-partial-41b189c1`, and `llama-bench-ca3d5a3e1/`. Raw per-round JSONL, logs,
`nsys` reports, and the prompt are under `results/`; summary tables are under
`results/summary-*.txt`. The machine-readable suite counts came from
`CARGO_TARGET_DIR=.../target-current cargo +1.97.1 test --release --features cuda --no-fail-fast
--lib --bins --tests -- --test-threads=1` on each GPU.

## 8. Appendix — the 134-token identity prompt

Newly constructed for this run (the original spark prompt text was not recoverable; `minfer`
reported `Prompt: 134 tokens` on Qwen3-0.6B; Qwen2.5 tokenizes the same text to 155 tokens).
sha256: `fea438e661a1b70001adbbe2f6de65046c6cb915622bef594281043a42cbd77f`.

```
The quick brown fox jumps over the lazy dog. The dog barks twice, the fox runs across the field toward the river, and the cat watches carefully from the wooden fence. A scientist records these events as Alpha, Beta, Gamma, and Delta. Please analyze the sequence in detail: compare the actions of each animal, explain how the dog, fox, and cat interact, and say which event is most important and why. Use a clear, structured answer with one short paragraph for each of the four labels and finish with a two-sentence summary. Keep the explanation concise and make sure every claim is supported by the text.
```

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
