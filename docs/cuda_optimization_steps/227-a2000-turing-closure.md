# 227 · #1069 + #1071 — A2000 and Turing (sm_75) closure: current-master controls, decomposition and path decisions

> **Result**: the last D8 validation item is measured and decided. On the **RTX A2000 12 GB (`sm_86`)**
> the current-master control (minfer `1a30479` / binary `bae1366c…` vs same-session `llama-bench`
> `ca3d5a3e1` / binary `034cb5b0…`, 5 alternating rounds × 3 reps, f16 KV, `n_ctx 4096`) reads
> **7B Q4_K_M 1,469.03 vs 1,587.72 = 0.9252×**, **Q5_K_M 1,335.77 vs 1,502.53 = 0.8890×**,
> **Q4_0 1,487.41 vs 1,663.26 = 0.8943×**, with the **0.6B Q8_0 pp2048 control at 13,976.43 vs
> 12,382.14 = 1.1288×**. The pre-registered bars (Q4_K_M ≥ 1.00×, Q5_K_M/Q4_0 ≥ 0.95×, control
> ≥ 0.99×) are **MISSED on all three 7B rows**; the decomposition puts the gap in the raw-NB BT MMQ
> kernels — GEMM is 90.9–91.5 % of minfer's kernel time, per class **1.18–1.59× slower** than llama's
> `mul_mat_q`, with **1.19–1.48× more instructions** and **1.3–1.6× more L2 sectors** at *higher*
> occupancy (2 blocks/SM vs llama's 1); non-GEMM work is faster in minfer; planes disabled drops the
> same cell to **0.4603×** of default. No contained fix exists in this validation item → **#1069 is
> redirected** to [#1170](https://github.com/yusiwen/minfer/issues/1170) with the bar carried over.
> On the **RTX 2080 Ti 22 GB (`sm_75`)** the control reads **0.6B Q8_0 pp512/1024/2048 = 0.0958× /
> 0.0483× / 0.0295×**, **tg128 = 0.8888×** (310.21 vs 349.04 tok/s — up from record 186's 0.4304×),
> **7B Q8_0 pp512 0.1918×**, **Q4_K_M 0.2283×**, **Q5_K_M 0.2387×**, **Q4_0 0.2205×**. The prefill
> gap is **dominated by the non-FA attention fallback**: `gqa_attn_f32_f16kv` is **96.1 %** of the
> 0.6B pp2048 kernel time and **43.6 % / 46.4 %** of 7B Q8_0 / Q4_K_M pp512 (per layer 1.28 G
> instructions and 6.0 G L1 sectors vs llama `flash_attn_ext_f16`'s 6.1 M / 2.6 M); the f16 GEMM +
> dequant is 2.2–2.4× llama on 7B. So options (a) Turing int8/MMA prefill and (b) a cuBLAS fallback
> cannot reach the pre-registered prefill targets (they leave the dominant term untouched) →
> **decision (c): accept the f16 fallback** — Turing is **correctness-supported, performance-not-
> committed**; the 75 tier row's provenance is promoted from Adopted / provisional to **Measured**
> (batch 8 generic, `mmq=false` confirmed); no default, gate or `mmq_available` change. The decode
> residual (0.8888×, kernel-level 2.98 vs 2.71 ms/token, MMVQ-bound) is documented; no separate
> decode ticket is needed. Two pre-registered fixtures, record 227, the §9.1/tier-table update and
> the issue decisions; **no engine change**.
> **Commit**: fixture `62a6a10`; no engine change — minfer is master `1a30479` (binary
> `bae1366c…`); this record and the docs updates follow in the docs commit. **llama.cpp**: `ca3d5a3e1`
> (binary `034cb5b0…`). **Date**: 2026-12-29. **Box**: `nuc11btmi7` (x86_64, 16 cores, 62 GiB; RTX
> A2000 12 GB `sm_86` + RTX 2080 Ti 22 GB `sm_75`; driver 595.112.13, CUDA 12.8.93, Rust 1.97.1).
> **Issues**: [#1069](https://github.com/yusiwen/minfer/issues/1069),
> [#1071](https://github.com/yusiwen/minfer/issues/1071); follow-up
> [#1170](https://github.com/yusiwen/minfer/issues/1170).

## 1. Background — the two open foreign-card tickets

D8's item 3 is the A2000/Turing closure. The only foreign-device data in the repo was records
[186](186-cross-gpu-matrix.md)/[187](187-memory-accounting-and-7b-default.md) (2026-12-17/18), and
both tickets were still open:

- **#1069** — on the 12 GB A2000, the 7B default cells were below llama: Q4_K_M 0.9187×, Q5_K_M
  0.8453×, Q4_0 0.8392× at pp512, with optional-plane skips on Q4_K_M. The ticket asks for a
  current-master control, a per-class decomposition (planes vs kernel), a pre-registered bar, and
  either a landed fix meeting it or a recorded accept/redirect decision.
- **#1071** — on the 2080 Ti, prefill was 0.0295–0.0947× (0.6B) and decode 0.4304×; the ticket is a
  path decision between (a) a Turing int8/MMA prefill path, (b) a cuBLAS/cuBLASLt fallback for
  `cc < 800`, and (c) accepting the f16 fallback with the 75 tier row's provenance finalised. It
  asks for a measured decomposition first, and notes a possible separate Turing decode ticket.

Both are validation/decision items: **no engine, kernel, default, gate or test change is made here**.

## 2. Fixtures, pre-registration and host state

Two new fixtures were committed **before** any measurement (`62a6a10`), and the bars/targets were
posted on the issues before the windows:

- `scripts/bench_cells/1069-a2000.toml` — A2000 `7B Q4_K_M/Q5_K_M/Q4_0 pp512` + `0.6B Q8_0 pp2048`
  control (llama + minfer arms), **plus** `a2000-7b-q4km-pp512-noplanes` (minfer vs minfer with
  `MINFER_MMQ_Q4K_DSC=0 MINFER_Q6K_DPL=0 MINFER_MMQ_Q6K_NB=0 MINFER_MMQ_Q6K_EXP=0`), plus four nsys
  prefill cases. **Pre-registered bar** (from #1069): any fix must reach Q4_K_M pp512 ≥ 1.00× llama,
  Q5_K_M and Q4_0 pp512 ≥ 0.95× llama, 0.6B control ≥ 0.99× llama, with no GB10/2080 Ti regression;
  otherwise an accept/redirect decision with the decomposition.
- `scripts/bench_cells/1071-turing.toml` — the eight cells of #1071's "current truth" table
  (`0.6B Q8_0 pp512/1024/2048/tg128`, `7B Q8_0 pp512`, `7B Q4_K_M/Q5_K_M/Q4_0 pp512`) + four nsys
  cases (three prefill, one decode with node-level graph trace). **Pre-registered targets**: (a)
  int8/MMA prefill ≥ 0.80× llama on `0.6B pp2048` and `7B Q8_0 pp512`; (b) cuBLAS fallback ≥ 1.00× /
  0.90×; (c) accept with the support statement and the 75-row provenance promoted; a decode ticket,
  if needed, against `tg128 ≥ 0.80×`.
- Protocol for both: 5 strict alternating rounds × 3 reps, f16 key-value (KV) cache, `n_ctx 4096`,
  default env, same-session llama arm; no `bars` attached to the control cells (`--strict-bars` not
  used).
- **Host**: `nuc11btmi7` was upgraded from driver 595.112.07 to 595.112.13 by an `apt full-upgrade`
  at 09:25 and rebooted at 10:47 before the windows. After the upgrade and before the reboot,
  `nvidia-smi`/NVML reported `Driver/library version mismatch` while `cuInit` still enumerated both
  cards; the reboot loaded the matching 595.112.13 kernel module and NVML worked. `env.json` in both
  windows records driver **595.112.13**, CUDA 12.8.93; `minfer --version` = v0.0.9, Rust 1.97.1.
- minfer binary: built from master `1a30479` in a nuc11 worktree (`bae1366c65c9c177…`); llama-bench:
  `~/nuc11-1010/bin/llama-bench-ca3d5a3e1/llama-bench` (`034cb5b0…`, every run JSON's `build_commit`
  = `ca3d5a3e1`). Model hashes matched the cache-pinned values on both cards.

## 3. A2000 — current-master control

Both windows exited 0 with `command_failures` 0, `provenance_failures` 0, `identity_failures` 0
(vacuous — no identity cells), `nsys_expected_failures` 0 and `llama_build_commits_seen =
['ca3d5a3e1']`. Medians and round ranges:

| cell | minfer (median, range) | llama (median, range) | ratio | optional planes |
|---|---:|---:|---:|---|
| 7B Q4_K_M pp512 | 1,469.03 (1,455.98–1,481.16) | 1,587.72 (1,574.73–1,603.65) | **0.9252×** | 249 admitted / 7 skipped |
| 7B Q5_K_M pp512 | 1,335.77 (1,326.14–1,339.69) | 1,502.53 (1,494.23–1,504.86) | **0.8890×** | 87 admitted / 0 skipped |
| 7B Q4_0 pp512 | 1,487.41 (1,487.37–1,490.13) | 1,663.26 (1,660.35–1,665.37) | **0.8943×** | 3 admitted / 0 skipped |
| 0.6B Q8_0 pp2048 (control) | 13,976.43 (13,964.14–14,006.13) | 12,382.14 (12,326.21–12,411.05) | **1.1288×** | 253 admitted / 0 skipped |

All four ranges are separated. Record 187 read 0.9187× / 0.8453× / 0.8392×; current master improved
Q5_K_M (+5.2 %) and Q4_0 (+6.6 %) and left Q4_K_M flat (+0.7 %), still below the bar.

**Plane accounting on the 12 GB card** (`rounds.jsonl` `optional_planes.load`):
Q4_K_M — total 11,905.1 MiB, `free_start` 11,798.9 MiB, plan raw 4,663.8 MiB, reserve 2,949.7 MiB,
cap 4,185.3 MiB, planes used 4,173.2 MiB → 7 of 256 skipped (`q4k_dsc` 167 admitted, `q6k_dpl` 27,
`q6k_dsc` 28, `q6k_exp` 27; skipped families `q4k_dsc`, `q6k_dpl`, `q6k_dsc`, `q6k_exp`). The
no-planes decomposition arm on the same cell reads 1454.39 vs **669.47 tok/s = 0.4603×**: the plane
machinery is worth 2.17× on this card, while the 7 skipped planes are a small fraction of the 256.
Q5_K_M/Q4_0/0.6B skip nothing.

## 4. A2000 — decomposition (why the 7B default rows are behind)

**nsys per-class general matrix-multiply (GEMM)** — per pass (`bench -p 512 -n 0 -r 1` = 1 warmup +
1 measured pass, averaged; 7B Q4_K_M): the prefill graph has 197 matmul nodes. Per pass, 193 run the
raw-NB BT kernels (layers 0–26 fully, layer 27 q/k/v/o) and the last 4 (layer 27 gate/up/down +
output at `nt=1`) run MMVQ. Mapping the 193 launches in order to the graph nodes gives minfer's
per-class time. llama's 193 `mul_mat_q` launches map by the GGUF layer recipe (order
`q, v, k, o, gate, up, down`, matched 193/193 against the observed `(ggml_type)` sequence; its 3
tail `mul_mat_vec_q` launches excluded from both sides). Output/tail ~3 ms on each side.

| class | minfer ms/pass | llama ms/pass | ratio (minfer/llama) |
|---|---:|---:|---:|
| attn_q | 19.75 | 15.19 | **1.300×** |
| attn_k | 3.86 | 2.56 | **1.508×** |
| attn_v | 4.41 | 2.78 | **1.586×** |
| attn_output | 19.75 | 15.25 | **1.295×** |
| ffn_gate | 88.84 | 75.20 | **1.181×** |
| ffn_up | 89.54 | 75.09 | **1.192×** |
| ffn_down | 98.42 | 79.39 | **1.240×** |
| **GEMM total** | **324.57** | **265.47** | **1.223×** |

Plus ~3.0 ms tail (minfer MMVQ) vs ~2.6 ms (llama vec). **Non-GEMM is faster in minfer**: minfer
~29.4 ms (swiglu 9.37, flash-attention (FA) prefill 6.32, add 4.50, rms_norm_quant_nw 3.73, add_bias
2.53, rope 2.37, store_kv 0.35, embeds 0.2, prepass 0.1) vs llama ~48 ms (unary_gated 12.17,
quantize_mmq_q8_1 11.78, k_bin_bcast add 6.83, flash_attn 6.38, rms_norm 5.44, rope 2.76, fixup 2.9,
set_rows 0.29, …). Attention itself is ~equal (minfer FA prefill 6.32 vs llama
`flash_attn_ext_f16` 6.38 ms). So the gap is **inside the GEMM kernels**, largest on the small-out
projections and smallest on the large feed-forward network (FFN) ones.

**ncu (clocks locked; first layer's 7 GEMM launches; minfer `mmq_raw_nb_bt_kernel` / `_q6k` vs
llama `mul_mat_q`):**

| class (shape) | minfer µs | llama µs | inst (M) m/l | L1 sectors (M) m/l | L2 sectors (M) m/l |
|---|---:|---:|---:|---:|---:|
| q (3584×3584) | 1,421.4 | 1,213.8 | 45.15 / 37.71 | 4.87 / 3.83 | 4.77 / 3.08 |
| k (3584×512) | 317.2 | 198.9 | 6.45 / 5.44 | 0.70 / 0.59 | 0.69 / 0.49 |
| v (3584×512) | 382.1 | 227.0 | 9.10 / 6.25 | 0.90 / 0.91 | 0.89 / 0.56 |
| o (3584×3584) | 1,418.5 | 1,211.1 | 45.15 / 37.71 | 4.87 / 3.83 | 4.76 / 3.09 |
| gate (18944×3584) | 7,004.4 | 6,268.6 | 238.66 / 199.48 | 25.76 / 19.99 | 25.32 / 15.98 |
| up (18944×3584) | 7,010.3 | 6,261.8 | 238.66 / 199.48 | 25.76 / 19.99 | 25.31 / 15.98 |
| down (3584×18944) | 8,044.2 | 7,265.3 | 335.16 / 227.03 | 31.22 / 30.80 | 31.13 / 17.28 |

**Occupancy is not the cause**: minfer's BT kernel runs **2 blocks per streaming multiprocessor (SM)**,
with 43,008 B dynamic shared memory (smem), 115 registers, grid `(8, 28)` / `(8, 148)`; llama's
`mul_mat_q` runs **1 block/SM** (57,856 B, 221 registers, grid `(26, 1)` / `(592, 1)`), and both
`waves=1` on the small shapes. What differs is **instructions executed (1.19–1.48×)** and
**L1/L2 sectors (L1 1.27–1.59×; L2 1.30–1.80× more per launch)**: the sm_86 raw-NB BT kernel does
more work per weight byte and re-reads more from L2 than llama's tile does. The 7B W4A8 prefill
path is simply less efficient per instruction on Ampere than llama's `mul_mat_q`, and the gap is not
explained by planes (excluded above), occupancy (measured above), or non-GEMM overhead (minfer is
faster there).

## 5. A2000 — decision: redirect (#1069 → #1170)

The pre-registered bar is missed (0.9252× / 0.8890× / 0.8943× vs ≥1.00× / ≥0.95×). No contained
change in this validation item addresses per-instruction/L2 efficiency of the raw-NB BT kernel, and
a kernel/geometry change would need its own pre-registration, A2000 + GB10 + 2080 Ti non-regression
and parity/tolerance gates. **Decision: redirect.** Filed
[#1170](https://github.com/yusiwen/minfer/issues/1170) — *A2000 7B default prefill: raw-NB BT MMQ
1.18–1.59× slower than llama — instructions and L2 traffic, not planes or occupancy* — carrying the
pre-registered bar (Q4_K_M ≥ 1.00×, Q5_K_M/Q4_0 ≥ 0.95×, 0.6B control ≥ 0.99×, no GB10/2080 Ti
regression) and the decomposition above; #1069 is closed as redirected. The A2000 is validated on
the paths that are ahead (0.6B Q8_0 control 1.1288×; records 186–198) and its 7B default gap is
tracked in #1170, not left as an unowned finding.

## 6. Turing (2080 Ti) — current-master control

Same protocol; medians and round ranges:

| cell | minfer (median, range) | llama (median, range) | ratio | planes (adm/skip) |
|---|---:|---:|---:|---:|
| 0.6B Q8_0 pp512 | 1,925.98 (1,925.64–1,926.74) | 20,099.64 (19,974.57–20,174.96) | **0.0958×** | 253 / 0 |
| 0.6B Q8_0 pp1024 | 1,182.21 (1,182.12–1,182.43) | 24,457.70 (24,413.63–24,575.71) | **0.0483×** | 253 / 0 |
| 0.6B Q8_0 pp2048 | 649.89 (649.78–650.25) | 22,045.73 (21,987.31–22,209.78) | **0.0295×** | 253 / 0 |
| 0.6B Q8_0 tg128 | 310.21 (309.82–310.96) | 349.04 (346.75–349.63) | **0.8888×** | 253 / 0 |
| 7B Q8_0 pp512 | 576.79 (576.06–576.96) | 3,007.01 (2,993.38–3,011.47) | **0.1918×** | 178 / 216 |
| 7B Q4_K_M pp512 | 650.70 (650.53–650.87) | 2,849.67 (2,840.26–2,853.32) | **0.2283×** | 256 / 0 |
| 7B Q5_K_M pp512 | 658.83 (658.56–659.53) | 2,760.05 (2,757.64–2,763.21) | **0.2387×** | 87 / 0 |
| 7B Q4_0 pp512 | 694.77 (694.40–695.03) | 3,150.93 (3,149.94–3,158.78) | **0.2205×** | 3 / 0 |

All ranges are separated. Prefill matches record 186/187 within a few percent (0.6B pp512 0.0947× →
0.0958×, pp1024 0.0480× → 0.0483×, pp2048 0.0295× → 0.0295×; 7B Q4_K_M 0.2269× → 0.2283×, Q5_K_M
0.2374× → 0.2387×, Q4_0 0.2184× → 0.2205×, Q8_0 0.1913× → 0.1918×). **Decode is the exception**:
`tg128` is **0.8888×** today versus **0.4304×** in record 186 (150.8 tok/s, 2026-12-17). The
decode-campaign work since then (#1074 tail paths, #1100 remap removal, #1107/#1108 shape gates,
#1116 planes, #1142 positions memo) more than doubled Turing decode. The 7B Q8_0 row still skips
216 of 394 optional planes (22 GB card, 8 GB-class weight + large plane families); Q4_K_M admits
all 256.

## 7. Turing — decomposition

**nsys kernel-time breakdown** (`bench -p pp -n 0 -r 1`, minfer 2 passes averaged; llama-bench
`-p pp -n 0 -r 1`, kernel totals scaled by the measured wall to passes: 2 passes for 0.6B pp2048,
1 for 7B pp512):

| cell | side | total/pass | attention prefill | GEMM | dequant + convert | other |
|---|---|---:|---:|---:|---:|---:|
| 0.6B Q8_0 pp2048 | minfer | 3,149.9 ms | **3,028.6 ms (96.1 %)** | 85.3 ms (2.7 %) | 20.0 ms | ~16 ms |
| 0.6B Q8_0 pp2048 | llama | 94.7 ms | **15.9 ms (16.8 %)** | 56.6 ms (59.7 %) | 0 | ~22 ms |
| 7B Q8_0 pp512 | minfer | 891.4 ms | **388.4 ms (43.6 %)** | 319.7 ms (35.9 %) | 169.3 ms (19.0 %) | ~14 ms |
| 7B Q8_0 pp512 | llama | 158.8 ms | 3.75 ms (2.4 %) | 135.6 ms (85.4 %) | 0 | ~19 ms |
| 7B Q4_K_M pp512 | minfer | 837.1 ms | **388.1 ms (46.4 %)** | 319.3 ms (38.1 %) | 116.2 ms (13.9 %) | ~13.5 ms |
| 7B Q4_K_M pp512 | llama | 168.7 ms | 3.78 ms (2.2 %) | 145.3 ms (86.1 %) | 0 | ~19.6 ms |

(For minfer, GEMM = `gemm_f16_nt_kernel_t`; dequant = `dequant_*_f16` + `convert_f32_f16`;
attention = `gqa_attn_f32_f16kv`; other = rms/rope/swiglu/add/store_kv/embed. For llama, GEMM =
`mul_mat_q` + `mul_mat_q_stream_k_fixup`; attention = `flash_attn_ext_f16`; dequant is fused into
the MMQ kernels.)

**ncu on the dominant kernels (locked clocks):**

- minfer `gqa_attn_f32_f16kv<1,0>` (0.6B pp2048): **112.9 ms/launch** (nsys 54 ms; ncu replay
  inflates), grid `(2048, 16)`, 32 threads, 55 regs, 16 blocks/SM, waves 30.1, **1.278 G
  instructions**, **5.996 G L1 sectors**, **2.333 G L2 sectors** per layer.
- llama `flash_attn_ext_f16` (0.6B pp2048): **102 µs/launch**, grid `(256, 1)`, 128 threads,
  198 regs, 3 blocks/SM, **6.12 M instructions**, **2.56 M L1 sectors**, **2.18 M L2 sectors** per
  layer. → minfer's fallback attention is ~**1100× the instructions** and ~**2300× the L1 traffic**
  of llama's flash-attention tile per layer.
- minfer `gemm_f16_nt_kernel_t<128,32,0>` (7B Q4_K_M pp512): gate 4,248 µs, 218.2 M instructions,
  51.7 M L1 sectors, 52.1 M L2 sectors, 32 KB smem, 2 blocks/SM; llama `mul_mat_q<12,128,0>`:
  1,899 µs, 226.1 M instructions, 21.0 M L1 sectors, 17.6 M L2 sectors. The f16 path executes about
  the same instructions as llama's int8 kernel but moves **~3× the L2 sectors** (f16 weights plus a
  separate dequant pass) → **2.2×** slower per launch; dequant (`dequant_q4_k_f16` gate 488 µs,
  19.5 M L1 sectors) is a second minfer-only pass over the same weights.
- decode (0.6B Q8_0): minfer `q8_0_q8_mmvq` 30.3 µs / `q8_0_p32_q8_mmvq` 9.7 µs launches vs llama
  `mul_mat_vec_q` 5.6–9.3 µs.

Why the 0.6B prefill ratio degrades with prompt length (0.0958× → 0.0295×) is now explained: the
quadratic non-FA attention dominates at pp2048, while llama's FA tile stays cheap.

## 8. Turing — decode (0.4304× → 0.8888×)

`tg128` on the 0.6B Q8_0 file: **310.21 vs 349.04 tok/s = 0.8888×** (separated ranges). Node-level
nsys on both engines shows that per token, minfer's kernel time is 2.98 ms (32 token-steps) vs
llama's 2.71 ms (16 token-steps + graph replays). The MMVQ kernels are **2.20 ms/token** in minfer
(`q8_0_q8_mmvq` 1.75 + `q8_0_p32_q8_mmvq` 0.45) against llama's `mul_mat_vec_q` **1.67 ms/token**
(1.31×); attention is comparable (minfer split partial+combine+hybrid ~0.22 ms vs llama
`flash_attn_ext_f16` 0.27 ms), and quantize/norm/rope are comparable. The window's 0.8888× residual
is therefore the Q8_0 MMVQ kernel efficiency (not graph/launch overhead). The issue's proposed
"separate Turing decode ticket" (against the stale 0.4304× baseline) is **not needed**: decode is at
0.889×, with the residual documented here. No `mmq_available`, default or gate change.

## 9. Turing — decision: (c) accept the f16 fallback

**Options against the measured decomposition:**

- **(a) Turing int8/MMA prefill path** and **(b) cuBLAS/cuBLASLt prefill fallback** both replace the
  f16 GEMM (and, for (b), overlap the dequant). But attention prefill is **96.1 %** of the 0.6B
  pp2048 kernel time and **44–46 %** of 7B pp512. Even a perfect GEMM would leave 0.6B pp2048 at
  ~1/0.03× and 7B pp512 at ~0.5×. The pre-registered targets (0.80× on both cells, 1.00×/0.90× for
  (b)) are **unreachable without a Turing attention-prefill kernel**, which is outside both options
  as scoped on #1071. (a) is also a full kernel campaign; (b) adds a dependency/build/packaging
  decision and an ADR for a legacy card that would still miss the bar.
- **(c) accept the f16 fallback**: Turing (`sm_75`) is **correctness-supported, performance-not-
  committed** — the f16 prefill fallback (`gemm_f16_nt` + dequant/convert + `gqa_attn_f32_f16kv`)
  is bitwise/tolerance-clean and the suites are green on the tier (records 186–191, 195), but its
  prefill is not performance-competitive with llama.cpp's Turing int8/FA path and no performance
  bar is claimed. Decode is 0.889× and near parity. A future performance campaign (if the owner
  wants one) must target **attention prefill first**, then the f16 GEMM/dequant; it would be a new
  owner decision, not a continuation of #1071.

**Decision: (c).** Concretely:

- `docs/DEVICE-ADAPTATION-PLAN.md` §9.1: the 2026-12-29 field result is appended (current-master
  control, decomposition, decode 0.8888×, decision (c)); Phase B's remedy choice is closed as
  "accepted f16 fallback; attention-prefill is the dominant term if performance is ever committed".
- The **75 tier row** provenance is promoted from `Adopted / provisional` to **`Measured`**
  (`mmvq_batch = 8` generic — no Turing batch specialization in llama.cpp, and the tier resolves
  `mmq = false`, logged as `CUDA: device tier Turing (RTX 2080/2060) (Adopted, mmq false)` and
  confirmed by nsys showing no BT/q8_0 panel/FA-prefill kernels). Ruling #4 (keep `cc ≥ 800`) is
  final for the tier's `mmq = false`: the conservative choice is confirmed by measurement, not just
  by wrapper compatibility.
- No default, gate, `mmq_available`, provenance of any other row, or kernel changes. `#1071` is
  closed with the decision comment; the 0.4304× → 0.8888× decode correction and the attention-
  dominant prefill attribution are recorded there and here.

## 10. Documentation updates

- `docs/DEVICE-ADAPTATION-PLAN.md`: tier-75 row → provenance `Measured` with the source citing this
  record; ruling #4 reworded from "provisional … still open" to the measured final; §9.1 field
  result appended with the 2026-12-29 control/decomposition/decision.
- `docs/CUDA-DECODE-CAMPAIGN.md`: cross-GPU status (#1069 → #1170, #1071 → closed decision) in the
  status line, the open-tickets table and the ranked list.
- `docs/CUDA_OPTIMIZATION.md`: the T1 tier-table row now says GB10 and Turing rows are Measured.
- `docs/SUMMARY.md` and `docs/cuda_optimization_steps/index.md`: record 227.
- Record 227 (this file); fixtures `1069-a2000.toml` and `1071-turing.toml`; issues #1069/#1071
  comments and closing decisions; child issue #1170.

## 11. Verification

- **Fixtures**: `python3 scripts/bench_matrix.py --selftest` — 92 PASS / 0 FAIL; both fixtures
  preflight on `nuc11btmi7` (GPU idle, CUDA 12.8, binaries, model hashes).
- **A2000 window** (`~/d8-nuc11/bench-1069`): exit 0, 50 cell logs, 4 nsys cases (1,141 / 1,141 /
  1,141 / 1,085 launches); `checks`: command 0, provenance 0, identity 0, nsys 0, bar 0, llama build
  commit `ca3d5a3e1`, `plane_skip_rounds` 10 (the 7-skip rounds; allowed, not strict), no failures.
- **Turing window** (`~/d8-nuc11/bench-1071`): exit 0, 80 cell logs, 4 nsys cases (1,857 / 1,880 /
  1,767 / 13,566 launches); `checks` all 0, `plane_skip_rounds` 5 (7B Q8_0, 216 skipped; allowed),
  llama build commit `ca3d5a3e1`.
- **Decomposition**: nsys kernel sums for the nine minfer and eight llama profiles; granular
  `cuda_gpu_trace` ordering mapped against `MINFER_TRACE` (7B Q4_K_M prefill graph 197 matmuls; llama
  layer-type sequence matched 193/193); ncu (sudo, `--kernel-name-base demangled`) for the eleven
  cases with `gpu__time_duration.sum`, `smsp__inst_executed.sum`, L1/L2 sectors, dynamic smem,
  registers, occupancy limits, waves, grid/block; clock-locked ncu numbers are used only for
  same-metric comparisons.
- **Doc gates** on the branch: links, line anchors, pins 16/16, anchor drift, hashes (0 unexcused),
  includes, counts, code copies, citations, status, baselines, support matrix, env vars, build_book,
  book links/coverage, figures, dead-code annotations, `git diff --check` — all green; see the PR CI.
- **No engine, kernel, launch-site, test or baseline change**: no CUDA suite run is claimed here;
  `TEST-BASELINES.md` and the test counts are unchanged.

## 12. Scope, follow-ups, lessons

- **Scope**: two TOML fixtures, record 227, one live-doc decision update (`DEVICE-ADAPTATION-PLAN`),
  two campaign-doc status lines, SUMMARY/index; no engine code. The two windows are reported, not
  bar-gated (the pre-registered bars/targets are on the issues and in the fixture headers); the
  A2000 bar miss is recorded and redirected, the Turing decision is (c).
- **Follow-ups**: **#1070** was already closed; **#1069** closes as redirected to **#1170** (A2000
  7B default prefill raw-NB BT efficiency, carried bar); **#1071** closes with **(c)** (Turing
  correctness-supported, performance-not-committed; a future prefill campaign would have to start
  from attention prefill, per §9); the Turing decode residual (0.8888×, MMVQ-bound) is documented
  and needs no ticket. The other open decode items (#1135/#1142 Qwen3 Q8_0, #1151 Q4_K layout,
  #1153 Metal, #1157) are unchanged. D8's remaining item is Metal Qwen3 (#856 + a Mac run).
- **Lessons**:
  1. **Decompose before choosing a remedy.** #1071's premise was "our f16 GEMM vs their int8 MMQ",
     but nsys/ncu show the dominant Turing prefill term is the non-FA attention fallback (96 % of
     0.6B pp2048; ~1100× llama's instructions), so (a) and (b) could not reach the pre-registered
     targets. The decision changed because of the decomposition, not because of a prior.
  2. **Re-measure stale baselines before opening tickets.** Turing decode moved from 0.4304× (record
     186) to 0.8888× on current master; the "separate decode ticket" the issue suggested is
     unnecessary, and the residual is now attributed (MMVQ kernels 2.20 vs 1.67 ms/token).
  3. **Planes and occupancy were not the A2000 cause — instructions and L2 traffic were.** Planes
     disabled drops Q4_K_M to 0.4603× (they are essential); minfer's BT kernel has *higher*
     occupancy than llama's `mul_mat_q`; the gap is 1.19–1.48× instructions and 1.3–1.6× L2 sectors.
     Redirect with numbers beats a guessed fix.
  4. **A driver upgrade without a reboot poisons NVML but not CUDA.** nuc11 ran `cuInit` on both
     cards while `nvidia-smi` reported `Driver/library version mismatch`; the reboot loaded the
     matching module. Record the driver version from `env.json` and check NVML before trusting a
     window's GPU probe.
  5. **Pre-register on the issue and in the fixture before the window**, and keep a no-planes arm:
     the 0.4603× decomposition arm is what separates "plane availability" from "kernel speed" in one
     window.

← [226 · #1167: Qwen3-4B/8B README rows](./226-qwen3-4b-8b-rows.md) ·
[Index](./index.md) · [#1069](https://github.com/yusiwen/minfer/issues/1069) ·
[#1071](https://github.com/yusiwen/minfer/issues/1071) · [#1170](https://github.com/yusiwen/minfer/issues/1170)
