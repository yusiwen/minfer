# 136 · #871/#894 — the counter baseline the campaign is now judged on, and why instructions are not an independent lever

> **Result**: a single `ncu` capture identifies **all seven** prefill GEMM classes by (grid, sectors,
> instructions) and shows that on this kernel **time and instruction count are both functions of the sector
> count** — `time ≈ 40 µs per 1 M sectors` and `instructions ≈ 2.17 per sector` within one run. That is the
> quantitative reason the two instruction-cutting probes (records 132, 133) could not move the wall: they
> changed instructions *without* changing sectors. The campaign's bar is therefore restated on
> **sectors per launch + instructions per launch + the `pp2048` wall**, replacing record 123's
> per-class absolute µs, which its erratum retired.
> **Date**: 2026-12-04. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle
> (0 % utilisation, 208 MHz before the run).

## 1. The capture

`ncu --kernel-name regex:mmq_nt_kernel --launch-skip 0 --launch-count 7 --metrics
gpu__time_duration.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,smsp__inst_executed.sum`, one
`pp2048` pass on Qwen3-0.6B Q8_0 at the current default (`KD=2`, chunk-major planes, consumer-gated
fusion), layer 0 in graph order:

| # | class | grid | in (K) | global-load sectors | instructions | duration (µs) |
|---|---|---|---:|---:|---:|---:|
| 0 | `attn_q` | 32×32 | 1 024 | 20 447 232 | 44 302 336 | 807.3 |
| 1 | `attn_k` | 32×16 | 1 024 | 10 223 616 | 22 151 168 | 444.0 |
| 2 | `attn_v` | 32×16 | 1 024 | 10 223 616 | 22 151 168 | 423.5 |
| 3 | `attn_o` | 32×16 | 2 048 | 20 447 232 | 43 909 120 | 787.2 |
| 4 | `ffn_gate` | 32×48 | 1 024 | 30 670 848 | 66 453 504 | n/a |
| 5 | `ffn_up` | 32×48 | 1 024 | 30 670 848 | 66 453 504 | n/a |
| 6 | **`ffn_down`** | 32×16 | 3 072 | **30 670 848** | **65 667 072** | n/a |

`ncu` reported no duration for the last three launches (a replay-limit artefact, not a kernel difference);
the earlier four are enough for the fits below. **The µs column is within-run only** — record 123's erratum
showed these absolute numbers inflate ~3.5× against a different lock, so nothing here is compared to
llama.cpp.

> **Erratum (2026-12-09, record 139):** the rule derived below ("only fewer sectors moves the wall") was
> **falsified by intervention**. Cutting the A half's global-load sectors **33 %** on every class (record
> 139, bit-exact) moved the wall **0.2 %** (0.9982×), so the two fits here are *cross-class correlations*,
> not causal coefficients: the wide classes both read more sectors and do more mma work. The capture below
> remains the reference for the counter *counts*; the inference from them does not stand.

## 2. The two fits

| relation | fit | residual over the four measured points |
|---|---|---|
| time vs sectors | **≈ 40 µs per 1 M sectors** | 807/20.4 = 39.5; 444/10.2 = 43.5; 424/10.2 = 41.5; 787/20.4 = 38.5 |
| instructions vs sectors | **≈ 2.17 per sector** | 44.3/20.4 = 2.17; 22.2/10.2 = 2.17; 43.9/20.4 = 2.15; 66.5/30.7 = 2.17 |

Both are tight. The second one is the important one: **the instruction count is not an independent
variable** on this kernel — it is 2.17 × the sector count, i.e. the staging loop issues a roughly fixed
number of instructions per global sector it reads. So:

- the 2.22× instruction gap and the 3.03× sector gap are **one phenomenon**, not two;
- cutting instructions while holding sectors (records 132, 133) *cannot* help — and it did not;
- only **fewer sectors** moves both numbers, which is exactly what the two chunk-major planes did
  (10.9% per launch each, +12.9% wall in total).

## 3. The restated bar

Retired (record 123 erratum): per-class absolute µs, because the same command shape reproduces 1.6–3.3×
different numbers on this box.

Adopted, for #871 and #894:

1. **`ffn_down` global-load sectors per launch** — reference point **30 670 848** (this capture).
2. **`ffn_down` instructions per launch** — reference point **65 667 072**.
3. **`pp2048` wall** — reference point **10 677.7 tok/s** (record 134's re-measure, the same box/model).

A candidate step must move (1) *and* the wall; a step that moves only (2) is, by the fit above, expected to
do nothing and should be rejected before it is implemented. This is the rule the two negative probes
established and the fit explains.

## 4. What this means for #894

`ffn_down` reads **30.67 M sectors per launch**. Record 123 measured llama.cpp's `mul_mat_q` at **7.3 M** for
the same shape (its own capture, pre-plane on our side), so the ratio today is ≈4.2× on this class — worse
than the 3.03× quoted before the chunk-major planes, which is a reminder that the per-class sector figure
must be re-taken on the *same* protocol before it is compared. That re-take is the first task of #894; the
two structural candidates (cluster-shared B panel, panel-wide staging) must be judged against these
numbers, not against the retired µs bar.

<- [135 · #882 phase 2c: a 128-token block — 39% slower](./135-mmq-bi128-negative.md) · [Index](./index.md)
