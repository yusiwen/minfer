# 129 · #882 phase 1 — `KD=4`: two resident blocks beat one (LANDS, +8.5% wall)

> **Result**: the int8 MMQ (matrix-multiply-accumulate quantized) tile stages **4** 32-k chunks per
> buffer instead of 8. The block's dynamic shared memory drops from **94 208 B to 47 104 B**, so two
> blocks fit per SM (Streaming Multiprocessor) instead of one (cap 101 376 B) and they hide the staging
> latency for each other. `pp2048` on Qwen3-0.6B Q8_0 reads **9 541.6 → 10 352.0 tok/s (1.0850×)**,
> bit-identical.
> **Date**: 2026-12-02. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle
> (0 % utilisation, 208 MHz, no compute processes).

## 1. This was a pre-registered lead, and the earlier reading was taken under load

The kernel carried its own contradiction for months:

```
// ~94KB smem/block, llama.cpp ITER_K-style; measured faster than
// KD=4 (2 blocks/SM) under load — revisit on a quiet GPU
```

`KD=8` was chosen on a loaded device, where a second resident block competes for the same SMs and memory
bandwidth. On a quiet device the trade flips: the second block's staging overlaps the first block's mma
instead of contending with a co-tenant.

## 2. Measurement

`bench -p 2048 -n 8 -r 3`, medians, same binary except `MMQ_KD`:

| | `KD=8` (before) | `KD=4` (after) | |
|---|---:|---:|---|
| `pp2048`, 0.6B Q8_0, f16 KV | 9 541.6 tok/s | **10 352.0 tok/s** | **1.0850×** |

KD=4 rounds: 10 265.9 / 10 518.0 / 10 352.0 (median 10 352.0). Against the pre-chunk-major baseline
(8 448.8) the campaign is now **1.2253×**.

## 3. Gates

- **Bit identity**: `KD=4` vs `KD=8` dumps are **65/65 identical** — the k-accumulation order is
  ascending in both, so the change is a staging-depth change, not a sum-order change.
- `cuda_prefill_mmq_parity` green (the CPU-reference gate).
- `scripts/cuda_test.sh`: **869 / 0 / 62**.

## 4. What is left of #882

`KD=4` was the cheap structural lever; the phase list continues with `cp.async` staging (the transport
was synchronous because it has to unpack quantized bytes — the *load* can still be asynchronous) and then
the address-math reduction. The `ffn_down` bar (record 123's normalized 1 600 → ≤ 730) is still open;
this step moves the whole family, so the per-class table must be re-taken before the bar is judged.

<- [128 · #878 step 4: the fused-A producer is consumer-gated](./128-q80-gemm-fuse-policy.md) · [Index](./index.md)
