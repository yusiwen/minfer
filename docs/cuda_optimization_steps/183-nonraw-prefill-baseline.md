# 183 · #1022 phase 0 — non-raw prefill baseline, attribution and route

> **Result**: the non-raw formats are frozen at **Q5_K_M 0.266×, Q4_0 0.397×, Q5_0 0.404×,
> Q4_1/Q5_1 0.249×** llama.cpp on the same-cell Qwen3-0.6B `pp2048` matrix (Q8_0/Q4_K_M/Q6_K are
> 1.192×/1.204×/1.275× and stay out of scope). The generic `mmq_nt_kernel` is **77–86 % of GPU time**
> on the non-raw cells; `ncu` on a representative Q5_K launch reads 5.0× the load sectors and 2.3× the
> instructions of llama's 128-row `mul_mat_q`. Native 7B Q5_K_M is **0.136×**. Route: extend the tuned
> raw-NB/tile skeleton with a **shared raw-decode B arm** — Q5_K first, then the 32-value legacy blocks;
> no new resident weight plane by default, with a pre-expanded plane only as a measured fallback.
> **Bar**: first gate is **parity with llama.cpp** (≥1.00× same-cell over 5 strict alternating rounds):
> Q5_K_M / Q4_0 / Q5_0 and 7B Q4_0, Q4_1/Q5_1 only if claimed; intermediate ≥0.75×; Q8_0/Q4_K/Q6_K
> must not regress. Post-parity targets are registered after attribution.
> **Commit**: phase-0 docs (measured code tree `8a3577f`; master `bd059b7`). **Date**: 2026-12-17.
> **Box**: `dgxspark` (aarch64, GB10, sm_121), idle.

## 1. Frozen baseline

Protocol: same-session, 3 strict alternating rounds; llama.cpp build
`ca3d5a3e10d53f7ea672cb9b6178faca3e2807bc`, `llama-bench -p 2048 -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on`;
minfer code `8a3577f`, `bench -p 2048 -n 8 -r 3 --n-ctx 4096`. Same-cell Qwen3-0.6B variants are
requantized from the cached `Qwen3-0.6B-Q8_0.gguf` with `llama-quantize --allow-requantize` (same file
for both engines). KV is the auto f16 for this cell. Final campaign gates use 5 rounds (see §4).

### 1.1 Same-cell Qwen3-0.6B (`pp2048`, 3-round medians)

| quant | llama.cpp tok/s | minfer tok/s | minfer/llama |
|---|---:|---:|---:|
| Q8_0 | 23 136.4 | 27 586.5 | **1.192×** |
| Q4_K_M | 22 383.4 | 26 951.5 | **1.204×** |
| Q6_K | 20 457.9 | 26 090.7 | **1.275×** |
| Q4_0 | 23 068.1 | 9 147.7 | **0.397×** |
| Q5_0 | 22 634.3 | 9 146.9 | **0.404×** |
| Q5_K_M | 21 994.6 | 5 847.5 | **0.266×** |
| Q4_1 | 22 776.9 | 5 673.7 | **0.249×** |
| Q5_1 | 22 412.1 | 5 579.6 | **0.249×** |

### 1.2 Native cross-cells

| model / quant | llama.cpp tok/s | minfer tok/s | minfer/llama |
|---|---:|---:|---:|
| Qwen2.5-7B Q4_0 | 3 803.0 | 793.4 | **0.209×** |
| Qwen2.5-7B Q4_K_M | 3 438.3 | 4 050.0 | **1.178×** |
| Qwen2.5-7B Q8_0 | 3 731.6 | 4 196.8 | **1.125×** |
| Qwen2.5-7B Q5_K_M (requantized) | 3 392.1 | 461.2 | **0.136×** |
| Qwen2.5-0.5B Q4_0 (f16 KV) | 29 429.3 | 12 009.6 | **0.408×** |
| Qwen2.5-0.5B Q4_K_M (f16 KV) | 28 133.8 | 14 907.0 | **0.530×** |
| Qwen2.5-0.5B Q5_K_M (f16 KV) | 27 766.9 | 7 970.1 | **0.287×** |

The 0.5B rows use `MINFER_CACHE_TYPE=f16`. Their auto-selected f32 KV falls back to `gqa_attn_f32` and
makes the whole prefill attention-bound; that policy is out of scope here. The 7B Q5_K_M file was made
for this campaign by `llama-quantize --allow-requantize <Qwen2.5-7B Q8_0> qwen2.5-7b-q5_k_m.gguf Q5_K_M`
(5.71 bpw, SHA-256 `c2b8b90068b5167c220fce60e20402ca5a3b51b443053e472338ed890f60e732`). The 0.6B
variants were generated from the same cached Qwen3-0.6B Q8_0 source
(`9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`) with the same quantize command.
Their SHA-256s are: Q4_0 `6f4e8cf4…`, Q4_1 `de32bd65…`, Q4_K_M `b172ec24…`, Q5_0 `c1e8ed1b…`,
Q5_1 `65245c9d…`, Q5_K_M `8d10e536…`, Q6_K `d42b4178…`. Campaign logs are under `/tmp/a845/1022-*`
and `/tmp/a845/871d-*` (temporary scratch, not tracked).

## 2. Where the time goes

`nsys` kernel-time census on one prefill pass (`bench -p 2048 -n 0 -r 1`, `llama-bench ... -r 1`); shares
are within-profile GPU kernel time. Harness launch counts differ (minfer's `bench` includes its warm-up
structure), so only shares and kernel identities are compared.

| cell | minfer dominant kernel | share | llama dominant kernel | share |
|---|---|---:|---|---:|
| Q5_K_M | `mmq_nt_kernel<2,6,1,true>` (Q5_K) | **83.8 %** | `mul_mat_q<13,128,0>` (Q5_K; + `type 14` Q6_K 5.5 %) | **33.8 %** |
| Q4_0 | `mmq_nt_kernel<2,1,1,false>` (Q4_0) | **77.3 %** | `mul_mat_q<2,128,0>` (Q4_0) | **36.7 %** |
| Q4_1 | `mmq_nt_kernel<2,2,1,true>` (Q4_1) | **86.3 %** | `mul_mat_q<3,128,0>` (Q4_1) | **38.5 %** |

The template's last bool is the min-term path: Q4_0/Q5_0 are `false`, Q4_1/Q5_1/Q5_K are `true`. The
non-min cells are ~0.40× while the min cells are ~0.25×, but both are dominated by the same generic
64×64 kernel. Q5_K's Q6_K tensors already use the raw kernel, which is why llama's Q5_K_M profile also
shows the `type 14` arm.

### 2.1 Counter check (`ncu`, first matching launch per engine)

Metrics: `gpu__time_duration.sum`, `smsp__inst_executed.sum`,
`l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`, `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum`,
`sm__throughput.avg.pct_of_peak_sustained_elapsed`; run with the privileged loader because this box
denies counters to an unprivileged process. These are first matching launches, not a shape-matched pair,
so use them as structural evidence. The matched evidence is §1 and §2.

| cell | engine / kernel | duration | instructions | load sectors | store sectors | SM throughput |
|---|---|---:|---:|---:|---:|---:|
| Q5_K_M | minfer `mmq_nt_kernel<2,6,1,1>` (32×32 grid, 256 thr) | 1.93 ms | 63 479 808 | 45 088 768 | 1 048 576 | 15.54 % |
| Q5_K_M | llama `mul_mat_q<13,128,0>` (48-block stream-K grid) | 264.16 µs | 28 105 472 | 2 621 440 | 589 824 | 26.04 % |
| Q4_0 | minfer `mmq_nt_kernel<2,1,1,0>` (32×32 grid, 256 thr) | 1.02 ms | 49 119 232 | 29 360 128 | 1 048 576 | 20.82 % |
| Q4_0 | llama `mul_mat_q<2,128,0>` (48-block stream-K grid) | 249.92 µs | 23 807 360 | 3 080 192 | 589 824 | 23.36 % |

The generic kernel is not math-bound: it executes 2.1–2.3× the instructions and issues an order of
magnitude more global-load sectors than llama's 128-row stream-K kernel, at lower SM throughput. The
gap is the 64×64 tile and its raw-block staging, not the int8 arithmetic.

## 3. Route decision

**Adopt one shared raw-decode B arm on the tuned raw-NB/tile skeleton.**

- **Q5_K (phase 1, [#1024](https://github.com/yusiwen/minfer/issues/1024))**: Q5_K is 176 B per 256 values
  with 8×32 sub-blocks, 5-bit quants (`qs` low nibbles + `qh` high bit) and 6-bit scales/mins. Decode it
  as raw blocks into the same per-32 int8 B fragments + `(d·sc, dmin·m)` scale/min pair the Q4_K raw-NB
  kernel already consumes. Reuse the transposed-A quantize prepass, MMA and 128-token tile. No full
  weight expansion by default. Start from the Q4_K raw-NB arm. If a Q5_K-specific decode template is
  cleaner, keep the same A/MMA skeleton and add it as a sibling kernel (as Q6_K does).
- **Legacy (phase 2, [#1025](https://github.com/yusiwen/minfer/issues/1025))**: 32-value blocks; group eight
  per 256-k tile and decode Q4_0/Q4_1/Q5_0/Q5_1 raw blocks into the same int8 B + scale/min form. Q4_0
  first (no min), then Q5_0. Q4_1/Q5_1 carry if the shared template reaches the gate, otherwise retire
  explicitly.
- **Fallback only if raw decode misses the gate**: a load-time pre-expanded int8 B plane (the Q6_K
  `W_exp` pattern) with its memory cost measured before it can be proposed as default-on. The primary
  route is memory-neutral; the user constraint is no new multi-GB resident plane by default.
- **Shape boundary**: the raw-NB path required `id % 256 == 0` (8 chunks per tile) at phase 0. The 0.6B Qwen3
  and 7B Qwen2.5 cells satisfy it. Qwen2.5-0.5B (hidden 896) stayed on the generic fallback at measure
  time, which is why 0.5B Q4_K_M was not the K-quant reference. **Update 2026-12-19 (#1068, record
  [194](./194-05b-tail-raw-nb.md))**: legacy raw-NB and the Q8_0 panel now accept whole 32-value block K
  (`id % 32 == 0`) with zero-padded tail k-tiles. The 0.5B Q4_0/Q4_K_M/Q5_K_M cells now reach
  0.9834×/0.9571×/1.1439× llama on GB10 (A2000 0.879/0.875/0.927; #1074). Q5_K/Q4_K/Q6_K non-256 tails
  remain generic.

Why not tune the generic kernel first: its schedule is the measured bottleneck (64×64 tile, no raw
staging path), and llama's 128-row stream-K kernel is the structural reference. Why not start with a
pre-expanded plane: it is easier to prototype but adds weight memory to every model by default. The
raw-decode arm matches Q4_K/Q6_K's existing design and is the user-preferred direction.

## 4. Phase bars and gates

- **Parity first**: same-cell `pp2048` median **≥1.00×** over **5 strict alternating rounds** (each engine
  `-r 3`) for Q5_K_M, Q4_0 and Q5_0; **7B Q4_0 ≥1.00×**; native 7B Q5_K_M and 0.5B f16-KV recorded. The
  current baseline is 0.266× / 0.397× / 0.404× / 0.209×.
- **Intermediate gate**: first correct prototype must reach ≥0.75× same-cell or show ≥1.5× over the old
  generic path. Below that, stop and record the measured ceiling/retire instead of carrying on.
- **Post-parity**: after parity, attribute the residual and register the next target before measuring
  (e.g. ≥1.05×) if a candidate exists. If it misses, record the parity result and ceiling.
- **Regression guard**: Q8_0/Q4_K_M/Q6_K stay at or above current same-session ratios; all tests and
  parity/identity gates remain green.
- **Correctness**: `cuda_prefill_mmq_parity` for every type/shape (including Q5_K and legacy), a liveness
  counter/debug label proving the new kernel actually ran, bit-identical output where the accumulation
  order is preserved (otherwise a pre-registered tolerance + greedy identity before timing), and the full
  CUDA suite + static gates.

## 5. Scope and limits

- No functional code change in phase 0. The 0.5B default auto-f32 KV behavior is a measurement caveat and
  an independent policy question, not part of this prefill-GEMM campaign.
- Cross-GPU validation remains [#1010](https://github.com/yusiwen/minfer/issues/1010); all numbers here are
  GB10, one box, one llama.cpp build.
- The same-cell 0.6B variants are requantized from Q8_0 rather than native downloads; the native 7B and
  0.5B cells are the cross-checks. The 7B Q5_K_M cross-cell is itself generated from Qwen2.5-7B Q8_0 and
  recorded with its hash.

**Phase 1 outcome**: record [184](./184-q5k-raw-decode.md) implemented the Q5_K raw-decode arm and
reached the parity gate default-on (0.6B 1.0177×, 7B 1.0030×). The optional W_dsc plane exceeds
(1.0813× / 1.0317×). **Phase 2 outcome**: record [185](./185-legacy-raw-decode.md) implemented the
legacy raw-NB arm plus producer fusion/mode-2 skip. All four formats and 7B Q4_0 clear parity
default-on (1.1707× / 1.1822× / 1.1351× / 1.1342× on 0.6B, 1.0444× on 7B Q4_0), closing
[#1025](https://github.com/yusiwen/minfer/issues/1025).

<- [182 · #1013: K-quant mode-2 skip-write window](./182-kquant-skip-window.md) · [Index](./index.md) ·
[#1022](https://github.com/yusiwen/minfer/issues/1022) · [#1023](https://github.com/yusiwen/minfer/issues/1023)
· [#1024](https://github.com/yusiwen/minfer/issues/1024) · [#1025](https://github.com/yusiwen/minfer/issues/1025)
