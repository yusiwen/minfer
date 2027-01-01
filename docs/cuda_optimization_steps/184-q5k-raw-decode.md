# 184 · #1022 phase 1 — Q5_K raw-NB prefill: parity default-on, W_dsc opt-in exceed

> **Result**: Q5_K now has a default-on raw-decode B arm on the tuned raw-NB/tile skeleton. The
> same-cell `pp2048` median (5 strict alternating rounds) is **0.6B Q5_K_M 22 648.9 vs llama 22 255.7
> tok/s = 1.0177×**, and **7B Q5_K_M 3 374.4 vs 3 364.3 = 1.0030×** — parity, up from the record-183
> generic baseline 0.266× / 0.136×. With the optional `MINFER_MMQ_Q5K_DSC=1` W_dsc f32-pair plane
> the same cells read **1.0813×** (24 022.4 vs 22 216.4) and **1.0317×** (3 489.1 vs 3 382.0); the
> plane cost **91.00 MiB** (0.6B) / **1.42 GiB** (7B including a ~130 MiB Q5_K token-embedding
> plane) before #1031; after the consumer-aware skip it is **91.00 MiB** / **1.292 GiB** (the
> 129.94 MiB embedding plane is no longer built) and remains **opt-in**. Greedy output is identical
> across generic, default raw and W_dsc; Q8_0/Q4_K/Q6_K are unchanged.
> **Bar**: first gate was parity with llama.cpp (≥1.00× same-cell over 5 strict alternating rounds;
> Q5_K_M + 7B Q5_K_M cross-cell), intermediate ≥0.75×. Met by raw-only default; W_dsc is a
> post-parity candidate with a registered memory trade, measured after parity. Q8_0/Q4_K/Q6_K must
> not regress — they do not.
> **Commit**: `04ec6fb`. **Date**: 2026-12-17. **Box**: `dgxspark` (aarch64, GB10, sm_121), idle.
>
> **Update 2026-12-19 (#1031)**: the W_dsc admission is now consumer-aware and MMQ-device-gated.
> 7B Q5_K_M's Q5_K `token_embd.weight` is embedding-only (a separate `output.weight` is Q6_K) and
> gets no plane, cutting the 7B plane **1,452.94 → 1,323.00 MiB**; 0.6B stays **91.00 MiB**. The
> default remains **opt-in** after the #1031 evaluation: the 7B +1.29 GiB does not clear the 12 GB
> A2000 optional-plane cap and displaces Q6_K planes there, while GB10 confirms the gain at
> +6.8 % (0.6B) / +2.7 % (7B) over default. Refreshed table, exact accounting, f16-pair check,
> A2000 evidence and the decision are in §5; ADR-0085 records the admission rule.
>
> **Update 2026-12-19 (#1068)**: the 0.5B hidden-896 tail is covered for legacy raw-NB and the Q8_0
> panel (record [194](./194-05b-tail-raw-nb.md)): GB10 Q4_0 0.9834×, Q4_K_M 0.9571×, Q5_K_M 1.1439×
> vs llama; A2000 0.8792×/0.8753×/0.9269× (#1074). The cached 0.5B "Q5_K_M" 896-wide tensors are
> q5_1/q8_0, and Q5_K/Q6_K appear only on `ffn_down` K=4864 (already raw); the §2 0.340× number
> remains the pre-#1068 measurement. Q5_K half-block tail stays out of scope.

## 1. Design

Q5_K is 176 B per 256 values: 8 sub-blocks of 32, 5-bit quants (`qs` low nibbles + `qh` high bit per
value), 6-bit scales/mins in the same 12-byte header as Q4_K (`d`/`dmin` at bytes 0..4, scales 4..16,
`qh` 16..48, `qs` 48..176). The record-183 route was implemented as a **Q5K template arm on
`mmq_raw_nb_bt_kernel`**, not a resident plane:

- `mmq_raw_nb_bt_kernel<KDR, DSC, Q5K>` uses `BBLK=176`, `QSOFF=48`, stages the raw 128 B/row `qs`
  exactly as Q4_K does, and adds a 32 B/row `qh` staging plane (+4 KiB smem; both single and
  double-buffered regimes size it correctly). The `qh` byte `l` holds the high bit for sub-block
  `sg` at bit `sg`. The B-fragment decode folds it into the per-byte int8 q
  (`nibble | ((qh >> sg) & 0x01010101) << 4`) before the same m16n8k32 MMA.
- The scalar `sds` staging is hoisted for Q5_K. 256 threads cover 128 od-rows × 8 chunks; each thread
  owns one row (and 4 chunks), loads the super-block `d`/`dmin` and 12-byte scale header once, then
  writes the four `(d·sc, −dmin·m)` pairs. This is what moved raw-only from the first 0.999×/0.969×
  measurement to 1.018×/1.003× without a resident plane.
- `launch_mmq_raw_nb_bt_nt` dispatches `type_id == 6` to the Q5K instantiations; Q4_K (`type_id == 5`)
  keeps its original DSC true/false arms. The launcher's smem formula adds the qh plane. It is
  called only when `mmq_raw`, `mmq_raw_nb`, `mmq_a_transpose`, `mmq_raw_kd == 8` and
  `(id/32) % 8 == 0`; otherwise Q5_K falls through to the generic `mmq_nt` path.
- **W_dsc option**: `register_weight_q5k_dsc` builds the same chunk-major `(d·sc, −dmin·m)` plane as
  the Q4_K r59 mechanism (shared `expand_kquant_dsc` helper, 176-byte block) into the same
  `q4k_dsc` pointer map. `MINFER_MMQ_Q5K_DSC=1` enables registration and the `DSC=true` Q5K
  instantiation. It is an explicit opt-in, default off, so the default path adds no resident
  weight plane. Since #1031 the admission is consumer-aware and MMQ-device-gated
  (`q5k_dsc_plane_admitted` in `src/models/weight_reg.rs`): only a MatMul Q5_K weight on a device
  whose raw-NB kernel can run gets a plane. A separate `output.weight` makes `token_embd.weight`
  embedding-only, while tied embeddings keep its plane for lm_head. This is not the full `W_exp`
  expansion rejected as a default in record 183.
- The Q5_K path is default-on: `MINFER_MMQ_Q5K_NB` is on unless `0`; `MINFER_MMQ_Q5K_NB=0` restores
  the generic path. Q5_K_M / Q5_K models do not satisfy `nb_bt_only`, so mode 2 remains off for
  them; the raw consumer uses the mode-1 transposed cache exactly as Q4_K does.

## 2. Results

Protocol: same-session, 5 strict alternating rounds; llama.cpp build
`ca3d5a3e10d53f7ea672cb9b6178faca3e2807bc`, `llama-bench -p 2048 -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on`;
minfer `bench -p 2048 -n 8 -r 3 --n-ctx 4096`; code `04ec6fb`; `Q5_K_M` (0.6B same-cell variant from
record 183; 7B generated from Qwen2.5-7B Q8_0, SHA-256
`c2b8b90068b5167c220fce60e20402ca5a3b51b443053e472338ed890f60e732`).

| cell | path | llama tok/s | minfer tok/s | ratio |
|---|---|---:|---:|---:|
| Qwen3-0.6B Q5_K_M | record-183 generic | 21 994.6 | 5 847.5 | 0.266× |
| Qwen3-0.6B Q5_K_M | **default raw-decode** | 22 255.7 | **22 648.9** | **1.0177×** |
| Qwen3-0.6B Q5_K_M | optional W_dsc | 22 216.4 | **24 022.4** | **1.0813×** |
| Qwen2.5-7B Q5_K_M | record-183 generic | 3 392.1 | 461.2 | 0.136× |
| Qwen2.5-7B Q5_K_M | **default raw-decode** | 3 364.3 | **3 374.4** | **1.0030×** |
| Qwen2.5-7B Q5_K_M | optional W_dsc | 3 382.0 | **3 489.1** | **1.0317×** |

5-round ranges: 0.6B default llama 22 197.9–22 403.9, minfer 22 571.3–22 731.6; 7B default
llama 3 351.2–3 388.0, minfer 3 353.1–3 384.7. The W_dsc runs were measured after the default
parity result (same binary, `MINFER_MMQ_Q5K_DSC=1`): 0.6B llama 22 022.9–22 389.6, minfer
23 842.9–24 401.0; 7B llama 3 376.6–3 392.7, minfer 3 474.4–3 504.3. The W_dsc plane bytes are
`(id/32)·od·8` per Q5_K tensor: 91 MiB on the 0.6B variant; 1.42 GiB on the 7B variant including
the Q5_K `token_embd` plane (≈1.29 GiB for the MatMul weights).

Cross-cell: Qwen2.5-0.5B Q5_K_M with the required f16 KV reads **9 368.1 vs 27 531.8 = 0.340×**
(3 rounds; record-183 generic 0.287×). The 0.5B hidden dim is 896, not a multiple of 256, so its
attention/FFN input shapes do not satisfy the raw-NB `(id/32) % 8 == 0` gate. It stays on the
generic fallback and is not a Q5_K parity bar. Q8_0/Q4_K_M/Q6_K remain at their record-183
same-cell ratios.

## 3. Attribution and correctness

`nsys` on the 0.6B Q5_K_M `pp2048` (one prefill pass, `bench -p 2048 -n 0 -r 1`): the Q5_K kernel's
GPU-time share falls from **83.8 %** (generic `mmq_nt_kernel<2,6,1,1>`) to **43.4 %**
(`mmq_raw_nb_bt_kernel<8,0,1>`) default, and **39.9 %** (`<8,1,1>`) with W_dsc. `ncu` on the
first matching Q5_K launch (structural, not shape-matched; same caveat as record 183):

| | duration | instructions | load sectors | store sectors | SM throughput |
|---|---:|---:|---:|---:|---:|
| generic `mmq_nt_kernel<2,6,1,1>` | 1.93 ms | 63 479 808 | 45 088 768 | 1 048 576 | 15.54 % |
| **raw `mmq_raw_nb_bt_kernel<8,0,1>`** | **294.88 µs** | **33 914 880** | **9 043 968** | 1 048 576 | **28.19 %** |
| llama `mul_mat_q<13,128,0>` | 264.16 µs | 28 105 472 | 2 621 440 | 589 824 | 26.04 % |

The raw arm removes 6.5× of the generic kernel duration, 1.9× of the instructions and 5× of the
global-load sectors. The residual against llama is the raw 176-byte layout / 64-token tile and the
qh handling, which the W_dsc plane then partly buys back.

Correctness: `cuda_prefill_mmq_parity` now runs Q5_K **three ways**: generic (`mmq_q5k_nb=false`),
default raw, and W_dsc (`register_weight_q5k_dsc` + `mmq_q5k_dsc=true`). Each runs against the same
CPU q8_0-activation reference at the existing 1e-3 tolerance, and the test asserts the two liveness
counters.
Greedy 20-token 0.6B/7B output is identical across generic, default raw and W_dsc. Config tests
cover the on-unless-0 `Q5K_NB` gate and the opt-in `Q5K_DSC` gate.

### 3.1 Gates and mutations

- Full CUDA suite: engine lib **682 / 0 / 22**, all targets **896 / 0 / 63**; config tests 6/6;
  launch audit **161** sites; dead-code oracles (cuda/cpu), feature-matrix checks, CUDA examples,
  `cargo fmt --check`, source layout and all doc gates green.
- Mutation 1: make the Q5_K raw dispatch condition false. Parity fails at
  `Q5_K raw-NB path did not run` (the liveness counter is the observable).
- Mutation 2: zero the `qh` high-bit mask in the kernel. Parity fails with
  `mmq_w5k_raw_nb: max diff 144.24591 at 1487`.
- Mutation 3: make `register_weight_q5k_dsc` a no-op. The W_dsc parity/liveness arm fails.
  All three were restored before the final full suite.

## 4. Promotion, limits, follow-ups

- **Default-on**: `MINFER_MMQ_Q5K_NB` (on unless `0`) brings Q5_K/Q5_K_M to parity with no
  additional resident plane. No env flag is required for the default path.
- **Exceed stays opt-in (#1031 decision)**: `MINFER_MMQ_Q5K_DSC=1` adds the W_dsc plane and raises
  the same cells to 1.081×/1.032×. #1031 measured the trade on the post-skip plane (91.00 MiB on
  0.6B, 1.292 GiB on 7B) and kept the default memory-neutral: on the 12 GB A2000 the 7B plane does
  not fit alongside the default Q6_K planes (3,431 MiB cap; peak 9,663 → 10,201 MiB; 0.8453× →
  0.8387× llama), while GB10 gains +6.8 %/+2.7 % over default. See §5 and
  [#1031](https://github.com/yusiwen/minfer/issues/1031).
- Not covered at phase 1: 0.5B (id 896) remained generic. **#1068 (record
  [194](./194-05b-tail-raw-nb.md))** added the legacy raw-NB and Q8_0 panel tail, so the cached 0.5B
  896-wide weights now use fast paths. Q5_K non-256 half-block tail remains out of scope. Phase 2
  legacy formats landed in [record 185](./185-legacy-raw-decode.md) (all four formats + 7B Q4_0 at
  parity default-on). Cross-GPU validation is
  [#1010](https://github.com/yusiwen/minfer/issues/1010).

## 5. #1031 follow-up — consumer-aware W_dsc, memory accounting and default decision (2026-12-19)

**Result**: the plane stays **opt-in** (Option B). Admission is now consumer-aware and
MMQ-device-gated: 7B Q5_K_M no longer builds the 129.94 MiB `token_embd` plane, and its total plane
drops **1,452.94 → 1,323.00 MiB** (0.6B stays **91.00 MiB**). On GB10 the refreshed 5-round cells
confirm the opt-in gain: 0.6B **1.0820×** vs default **1.0131×** (+6.8 % over default), 7B
**1.0307×** vs default **1.0035×** (+2.7 %). On the 12 GB A2000, the 7B opt-in plane does not fit
beside the default Q6_K planes (3,431 MiB cap; peak 9,663 → 10,201 MiB; 0.8453× → 0.8387×), so the
default remains memory-neutral. `MINFER_MMQ_Q5K_DSC` default is unchanged (`false`).

### 5.1 Exact plane accounting

The Q5_K `W_dsc` payload is `(id / 32) * od * 8` bytes (`id = ne[0]`, `od = ne[1]`). Summing it
over the `Q5_K` tensors of the cached cells (a GGUF index walk of tensor name/type/`ne`, the same
names/shapes/types `minfer info <model>` reports) gives:

| model | Q5_K tensors | total plane | `token_embd.weight` | `blk.*` MatMul | after #1031 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q5_K_M | 168 | 95,420,416 B = **91.00 MiB** | 0 (token_embd is Q6_K) | 95,420,416 B | **91.00 MiB** |
| Qwen2.5-7B Q5_K_M | 169 | 1,523,515,392 B = **1,452.94 MiB** | 136,249,344 B = **129.94 MiB** | 1,387,266,048 B = **1,323.00 MiB** | **1,323.00 MiB (1.292 GiB)** |

`output.weight` is Q6_K on 7B, so its Q5_K `token_embd` is embedding-only; the previous predicate
had no consumer input and registered the plane anyway. 0.6B's `token_embd` is Q6_K. A
tied-embedding Q5_K model (no `output.weight`) uses `token_embd.weight` as the lm_head MatMul
input and keeps its plane. That case is covered by the pure tests, not by the two cells above.

### 5.2 Admission change, tests and gates

- `q5k_matmul_consumer` / `q5k_dsc_plane_admitted` in `src/models/weight_reg.rs` are the pure
  consumer-aware admission. Both loaders pass the consumer role, and `register_cuda_weight` adds
  `cuda.mmq_active()` to the Q5_K gates. The type gate is load-bearing: Q5_0 is also 176 B per 256
  values. The q4_K / q6_K admissions are untouched.
- New CPU test `q5k_dsc_plane_requires_a_matmul_consumer_exact_payload_and_mmq_gates`: MatMul
  admit, non-MatMul refusal, tied/untied consumer mapping, config/MMQ gate, exact payload,
  `id % 256 == 0`, `od % 2 == 0`, and the Q5_0 same-length refusal.
- Mutation: replacing `matmul_consumer` with `true` in the predicate makes the test fail at
  `a non-MatMul Q5_K (e.g. untied token_embd) must not get a plane` (`0 passed; 1 failed`).
  Restored, it passes. The pre-existing Q5_K parity mutations (dispatch off / qh mask zeroed /
  `register_weight_q5k_dsc` no-op) are unchanged.
- `cuda_prefill_mmq_parity` still runs Q5_K generic/default-raw/W_dsc with both liveness counters
  and passed on GB10 and A2000. Greedy identity (below) is byte-identical for default vs DSC.
- **GB10 full CUDA suite** (`scripts/cuda_test.sh --no-fail-fast`): engine lib **687 / 0 / 22**,
  all targets **901 / 0 / 63** (CLI bin 168/35, integration 46/0/6), one new platform-neutral
  test over record 191's 686 / 900.
- **A2000 full CUDA suite** (`CUDA_VISIBLE_DEVICES=$A2000_UUID`, the campaign's UUID selection):
  engine lib **689 / 0 / 23**, all targets **903 / 0 / 64**. Without UUID selection both nuc11
  cards were visible and the toy `template_e2e` path failed 11 tests at `launch:rms_norm_f32`
  (`cudaErrorIllegalAddress`); the single-card run is green. 2080 Ti was not re-run (no raw-NB
  path; the MMQ gate keeps its plane off). Its record-191 row plus the platform-neutral test
  would derive 689 / 0 / 23.

### 5.3 GB10 5-round table and regression guards

Protocol as §2: same-session, 5 strict alternating rounds; llama.cpp build `ca3d5a3e1`
(`llama-bench -p 2048 -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on`); minfer
`bench -p 2048 -n 8 -r 3 --n-ctx 4096`; `dgxspark` (GB10, CUDA 13.0, driver 580.196.07, idle);
binary SHA-256 `bd2274b7…` built from `da00f6b`; fixture `scripts/bench_cells/1031-gb10.toml`;
outputs `/tmp/bench-1031` (`summary.json` checks all zero, 66 cell rounds + 2 identities).

| cell | arm | rounds (tok/s) | median | min–max | vs llama |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B Q5_K_M | llama | 22 356.4, 22 429.4, 22 598.7, 22 300.6, 22 456.1 | 22 429.4 | 22 300.6–22 598.7 | 1.0000× |
| | default | 22 744.0, 22 858.4, 22 632.4, 22 600.5, 22 722.4 | 22 722.4 | 22 600.5–22 858.4 | **1.0131×** |
| | `MINFER_MMQ_Q5K_DSC=1` | 24 371.4, 24 268.8, 24 362.3, 24 266.4, 24 034.5 | 24 268.8 | 24 034.5–24 371.4 | **1.0820×** |
| Qwen2.5-7B Q5_K_M | llama | 3 404.6, 3 382.8, 3 390.4, 3 372.3, 3 384.6 | 3 384.6 | 3 372.3–3 404.6 | 1.0000× |
| | default | 3 408.4, 3 398.2, 3 396.3, 3 387.3, 3 379.8 | 3 396.3 | 3 379.8–3 408.4 | **1.0035×** |
| | `MINFER_MMQ_Q5K_DSC=1` | 3 499.1, 3 488.5, 3 479.2, 3 500.3, 3 467.6 | 3 488.5 | 3 467.6–3 500.3 | **1.0307×** |

DSC-over-default: **+6.81 %** (0.6B), **+2.71 %** (7B). Record 184's earlier runs read 1.0177× /
1.0813× and 1.0030× / 1.0317×; raw parity and the DSC gain are confirmed. Guard cells (3 rounds,
same session) against record 184/185 references:

| guard cell | llama med | default med | ratio | reference |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 22 951.9 | 27 294.0 | 1.1892× | 1.1888× |
| Qwen3-0.6B Q4_K_M | 22 413.2 | 26 915.5 | 1.2009× | 1.2192× (−1.5 % relative, session spread) |
| Qwen3-0.6B Q6_K | 20 458.6 | 25 609.8 | 1.2518× | 1.2495× |
| Qwen2.5-7B Q4_K_M | 3 441.8 | 4 043.3 | 1.1748× | 1.1763× |
| Qwen3-0.6B Q4_0 (`-n 0`) | 23 042.6 | 27 126.5 | 1.1772× | 1.1707× |
| Qwen3-0.6B Q5_0 (`-n 0`) | 22 578.8 | 25 487.0 | 1.1288× | 1.1351× |

All guard code paths are untouched by the change. The Q4_K_M cell is the only one outside ~0.8 %
of its reference and stays above 1.20×. Greedy identity (134/155-token prompt, 20 tokens,
`--greedy --seed 42`): default and DSC both produce Q5_K_M output SHA-256 `7083802f…` (0.6B;
134 prompt tokens) and `a1cacc4a…` (7B; 155 prompt tokens); both arms `rc=0`.

### 5.4 A2000 12 GB evidence, f16 check and decision

A2000 (`nuc11btmi7`, CUDA 12.8, binary `0e70b295…` from `da00f6b`; fixture
`scripts/bench_cells/1031-memory-nuc11.toml`; outputs `/tmp/bench-1031-a2000`, logs kept):

- **Optional-plane cap**: load-start free 11,798 MiB of 11,905; raw device weights **5,417 MiB**;
  reserve 2,949 MiB; cap **3,431 MiB**. Default 7B Q5_K_M logged **no optional-plane skip** (peak
  **9,663 MiB**). Opt-in logged `q5k_dsc blk.22.ffn_down` (16 MiB), then skipped `q6k_exp`
  `blk.23.attn_v` (1 MiB) and `q6k_dpl`/`q6k_dsc` `blk.23.ffn_down` (53/16 MiB), with peak
  **10,201 MiB (+538 MiB)**. Opt-in therefore displaces existing default planes, not just its
  own late Q5_K ones.
- **7B pp512, 3 rounds**: llama 1,520.7; default **1,285.5** (0.8453×); opt-in **1,275.4**
  (0.8387×, −0.8 % vs default). **0.6B pp2048, 3 rounds**: llama 11,973.4; default 11,473.3
  (0.9582×); opt-in 11,660.5 (0.9739×, +1.63 %), consistent with record 186's 0.9550×/0.9763×.
- **Load time**: benchmark invocation medians (includes model load, 2 s warmup and 3 reps) were
  0.6B default 6.229 s vs DSC 6.156 s, 7B default 20.066 s vs DSC 19.853 s; a dedicated
  `bench -p 1 -n 0 -r 1` with `MINFER_BENCH_WARMUP_MS=0` (3 runs) read 0.6B 1.40–1.46 s vs
  1.44–1.48 s and 7B 10.58–11.12 s vs 11.33–11.60 s (medians 11.11 vs 11.37 s, ~0.3 s). The
  one-time host expansion/H2D is therefore bounded well under a second and is a load-time cost,
  not a prefill cost.
- **f16 pair rejected**: `d*sc` / `-dmin*m` are not f16-exact. A scan of the first rows found
  18,337 of 20,096 pairs mismatching on 0.6B and 17,207 of 20,160 on 7B. For example, 0.6B
  `blk.0.attn_k` row 0 first pair is f32 `0.004952967166900635` vs f16 round-trip
  `0.00495147705078125`, and 7B `token_embd` row 0 first pair is `0.0017739534378051758` vs
  `0.001773834228515625`. The f32 pair is kept.

**Decision (owner, 2026-12-19, #1031)**: keep `MINFER_MMQ_Q5K_DSC` **opt-in**. The default path
remains memory-neutral. The 0.6B/7B GB10 gain is documented and available by opt-in, and the
A2000 12 GB cap interaction makes a global default-on a regression risk. A fit-gated or
per-model default would be a separate decision (new ADR); f16 storage is refused. ADR-0085
records the admission rule and this default decision; #1031 closes with this follow-up.

Artifacts: `/tmp/bench-1031/` (summary, rounds, logs, binary) and `/tmp/bench-1031-a2000/`
(copied summary/peak logs; full logs on `nuc11btmi7` at `/tmp/bench-1031-a2000`); cached
`qwen3-0.6b-q5_k_m.gguf` and `qwen2.5-7b-q5_k_m.gguf` on `dgxspark`.

<- [183 · #1022 phase 0: baseline, attribution and route](./183-nonraw-prefill-baseline.md) ·
[Index](./index.md) · [#1022](https://github.com/yusiwen/minfer/issues/1022) ·
[#1024](https://github.com/yusiwen/minfer/issues/1024)
