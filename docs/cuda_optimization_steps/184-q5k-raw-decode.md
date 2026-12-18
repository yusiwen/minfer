# 184 · #1022 phase 1 — Q5_K raw-NB prefill: parity default-on, W_dsc opt-in exceed

> **Result**: Q5_K now has a default-on raw-decode B arm on the tuned raw-NB/tile skeleton. The
> same-cell `pp2048` median (5 strict alternating rounds) is **0.6B Q5_K_M 22 648.9 vs llama 22 255.7
> tok/s = 1.0177×**, and **7B Q5_K_M 3 374.4 vs 3 364.3 = 1.0030×** — parity, up from the record-183
> generic baseline 0.266× / 0.136×. With the optional `MINFER_MMQ_Q5K_DSC=1` W_dsc f32-pair plane
> the same cells read **1.0813×** (24 022.4 vs 22 216.4) and **1.0317×** (3 489.1 vs 3 382.0); the
> plane costs **91 MiB** (0.6B) / **1.42 GiB** (7B, including a ~130 MiB Q5_K token-embedding plane;
> the matmul weights are ~1.29 GiB) and remains opt-in. Greedy output is identical across generic,
> default raw and W_dsc; Q8_0/Q4_K/Q6_K are unchanged.
> **Bar**: first gate was parity with llama.cpp (≥1.00× same-cell over 5 strict alternating rounds;
> Q5_K_M + 7B Q5_K_M cross-cell), intermediate ≥0.75×. Met by raw-only default; W_dsc is a
> post-parity candidate with a registered memory trade, measured after parity. Q8_0/Q4_K/Q6_K must
> not regress — they do not.
> **Commit**: `04ec6fb`. **Date**: 2026-12-17. **Box**: `dgxspark` (aarch64, GB10, sm_121), idle.

## 1. Design

Q5_K is 176 B per 256 values: 8 sub-blocks of 32, 5-bit quants (`qs` low nibbles + `qh` high bit per
value), 6-bit scales/mins in the same 12-byte header as Q4_K (`d`/`dmin` at bytes 0..4, scales 4..16,
`qh` 16..48, `qs` 48..176). The record-183 route was implemented as a **Q5K template arm on
`mmq_raw_nb_bt_kernel`**, not a resident plane:

- `mmq_raw_nb_bt_kernel<KDR, DSC, Q5K>` uses `BBLK=176`, `QSOFF=48`, stages the raw 128 B/row `qs`
  exactly as Q4_K does, and adds a 32 B/row `qh` staging plane (+4 KiB smem; both single and
  double-buffered regimes size it correctly). The `qh` byte `l` holds the high bit for sub-block
  `sg` at bit `sg`; the B-fragment decode folds it into the per-byte int8 q
  (`nibble | ((qh >> sg) & 0x01010101) << 4`) before the same m16n8k32 MMA.
- The scalar `sds` staging is hoisted for Q5_K: 256 threads cover 128 od-rows × 8 chunks; each thread
  owns one row (and 4 chunks), loads the super-block `d`/`dmin` and 12-byte scale header once, then
  writes the four `(d·sc, −dmin·m)` pairs. This is what moved raw-only from the first 0.999×/0.969×
  measurement to 1.018×/1.003× without a resident plane.
- `launch_mmq_raw_nb_bt_nt` dispatches `type_id == 6` to the Q5K instantiations; Q4_K (`type_id == 5`)
  keeps its original DSC true/false arms. The launcher's smem formula adds the qh plane. It is
  called only when `mmq_raw`, `mmq_raw_nb`, `mmq_a_transpose`, `mmq_raw_kd == 8` and
  `(id/32) % 8 == 0`; otherwise Q5_K falls through to the generic `mmq_nt` path.
- **W_dsc option**: `register_weight_q5k_dsc` builds the same chunk-major `(d·sc, −dmin·m)` plane as
  the Q4_K r59 mechanism (shared `expand_kquant_dsc` helper, 176-byte block) into the same
  `q4k_dsc` pointer map; `MINFER_MMQ_Q5K_DSC=1` enables registration and the `DSC=true` Q5K
  instantiation. It is an explicit opt-in, default off, so the default path adds no resident
  weight plane. This is not the full `W_exp` expansion rejected as a default in record 183.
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
attention/FFN input shapes do not satisfy the raw-NB `(id/32) % 8 == 0` gate; it stays on the
generic fallback and is not a Q5_K parity bar. Q8_0/Q4_K_M/Q6_K remain at their record-183
same-cell ratios.

## 3. Attribution and correctness

`nsys` on the 0.6B Q5_K_M `pp2048` (one prefill pass, `bench -p 2048 -n 0 -r 1`): the Q5_K kernel's
GPU-time share falls from **83.8 %** (generic `mmq_nt_kernel<2,6,1,1>`) to **43.4 %**
(`mmq_raw_nb_bt_kernel<8,0,1>`) default, and **39.9 %** (`<8,1,1>`) with W_dsc. `ncu` on the
first matching Q5_K launch (structural, not shape-matched — same caveat as record 183):

| | duration | instructions | load sectors | store sectors | SM throughput |
|---|---:|---:|---:|---:|---:|
| generic `mmq_nt_kernel<2,6,1,1>` | 1.93 ms | 63 479 808 | 45 088 768 | 1 048 576 | 15.54 % |
| **raw `mmq_raw_nb_bt_kernel<8,0,1>`** | **294.88 µs** | **33 914 880** | **9 043 968** | 1 048 576 | **28.19 %** |
| llama `mul_mat_q<13,128,0>` | 264.16 µs | 28 105 472 | 2 621 440 | 589 824 | 26.04 % |

The raw arm removes 6.5× of the generic kernel duration, 1.9× of the instructions and 5× of the
global-load sectors. The residual against llama is the raw 176-byte layout / 64-token tile and the
qh handling, which the W_dsc plane then partly buys back.

Correctness: `cuda_prefill_mmq_parity` now runs Q5_K **three ways** — generic (`mmq_q5k_nb=false`),
default raw, and W_dsc (`register_weight_q5k_dsc` + `mmq_q5k_dsc=true`) — against the same CPU
q8_0-activation reference at the existing 1e-3 tolerance, and asserts the two liveness counters.
Greedy 20-token 0.6B/7B output is identical across generic, default raw and W_dsc. Config tests
cover the on-unless-0 `Q5K_NB` gate and the opt-in `Q5K_DSC` gate.

### 3.1 Gates and mutations

- Full CUDA suite: engine lib **682 / 0 / 22**, all targets **896 / 0 / 63**; config tests 6/6;
  launch audit **161** sites; dead-code oracles (cuda/cpu), feature-matrix checks, CUDA examples,
  `cargo fmt --check`, source layout and all doc gates green.
- Mutation 1 — make the Q5_K raw dispatch condition false: parity fails at
  `Q5_K raw-NB path did not run` (the liveness counter is the observable).
- Mutation 2 — zero the `qh` high-bit mask in the kernel: parity fails with
  `mmq_w5k_raw_nb: max diff 144.24591 at 1487`.
- Mutation 3 — make `register_weight_q5k_dsc` a no-op: the W_dsc parity/liveness arm fails.
  All three were restored before the final full suite.

## 4. Promotion, limits, follow-ups

- **Default-on**: `MINFER_MMQ_Q5K_NB` (on unless `0`) brings Q5_K/Q5_K_M to parity with no
  additional resident plane; no env flag is required for the default path.
- **Exceed is opt-in**: `MINFER_MMQ_Q5K_DSC=1` adds the W_dsc plane and raises the same cells to
  1.081×/1.032×. The memory trade (91 MiB on 0.6B, ~1.29 GiB of matmul weights on 7B, plus the
  token-embedding plane if not skipped) is why it is not default-on; if we want it as default, the
  next step is to skip non-MatMul embeddings and re-measure the budget. This is the "继续优化的方向"
  after parity.
- Not covered: 0.5B (id 896) remains generic; phase 2 legacy formats landed in
  [record 185](./185-legacy-raw-decode.md) (all four formats + 7B Q4_0 at parity default-on);
  cross-GPU validation is
  [#1010](https://github.com/yusiwen/minfer/issues/1010).

<- [183 · #1022 phase 0: baseline, attribution and route](./183-nonraw-prefill-baseline.md) ·
[Index](./index.md) · [#1022](https://github.com/yusiwen/minfer/issues/1022) ·
[#1024](https://github.com/yusiwen/minfer/issues/1024)
