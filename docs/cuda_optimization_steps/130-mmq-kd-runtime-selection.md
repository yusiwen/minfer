# 130 · #884 step 2 — the MMQ staging depth is chosen by the device (LANDS)

> **Result**: `mmq_nt_kernel` is templated on the staging depth `KD`, two depths are instantiated
> (**4** and **8**), and the depth is chosen **once per device at init** from the shared-memory cap — the
> rule [#885](https://github.com/yusiwen/minfer/pull/885) landed and this PR makes it choose. The old
> compile-time constant is gone from the decision path (it remains only as the fallback for a device the
> selector cannot classify). Both arms are reproducible **through one binary**: `pp2048` on Qwen3-0.6B
> Q8_0 reads **10 282.9 (kd=4) vs 9 564.9 (kd=8) tok/s = 1.0751×**, bit-identical, suite **872/0/62**.
> **Date**: 2026-12-02. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What changed

- `src/cuda/kernels/mmq_int8.cu`: `template <int KD, int TYPE, int KSPLIT, bool HAS_OFF>` and
  `mmq_dynamic_smem_bytes(int kd)`. The launcher dispatches a two-way outer switch (kd 4 / 8) over the
  existing per-type one, with the instantiation name carrying the depth
  (`mmq_nt_kernel<4,0,1,false>`). An un-instantiated depth is **refused by name** at the site and never
  silently mapped to another.
- `src/cuda/kernels/common.cuh`: `MMQ_KD` is now only the fallback default, documented as such.
- `src/cuda/methods/init.rs`: the depth is chosen at init, in this order:
  `MINFER_MMQ_KD=4|8` (explicit override, logged) → else `mmq_config::pick_kd(cap, &[4, 8])` → else the
  fallback. The feasibility check and the pre-warm use the chosen depth; one line names it:
  `minfer/cuda: MMQ staging depth kd=4 (47104 B of 101376 B per-block cap, two blocks/SM: yes)`.
- `src/cuda/methods/prefill_mmq.rs`, `src/cuda.rs`: the choice is cached on `CudaState` and passed to
  every launch.

## 2. Measurements (quiet box, `bench -p 2048 -n 8 -r 3`, 3 alternating rounds, medians, one binary)

| | `MINFER_MMQ_KD=8` | default (selector → 4) | |
|---|---:|---:|---|
| `pp2048`, 0.6B Q8_0, f16 KV | 9 564.9 tok/s | **10 282.9 tok/s** | **1.0751×** |

Rounds: kd=4 → 9 596.0 / 10 425.9 / 10 282.9; kd=8 → 9 564.9 / 8 838.1 / 9 633.3 (one dip, so the ratio
is a lower bound relative to record 129's cross-binary 1.0850×).

## 3. Gates

- **Bit identity**: kd=4 vs kd=8 dumps are **65/65 identical**; the staging depth does not change the
  k-accumulation order.
- `cuda_prefill_mmq_parity` green at **both** depths (the CPU reference; `MINFER_MMQ_KD=8` included).
- `scripts/cuda_test.sh`: **872 / 0 / 62**.
- The init log names the depth and the block count, so a later measurement can be attributed.

## 4. What this closes and what it does not

Closes: "the constant was tuned on one box". The device now answers, and a device that cannot host two
blocks (a smaller opt-in cap) gets depth 4 with one block, or the largest depth that fits.

Does not close: the **`ffn_down` bar**, whose per-class basis record 123's errata (record 123 §5) declared
unjudgeable; and the staging **transport**, still synchronous LDG→STS — #882 phase 2's `cp.async` is the
next lever on the instruction stream.

<- [129 · #882 phase 1: `MMQ_KD=4`](./129-mmq-kd4-occupancy.md) · [Index](./index.md)
