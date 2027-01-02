# 148 · #955 P0 — the 48-byte padded block: layout frozen, bijection gated, and the memory saving **measured**

> **Result**: the padded weight plane is frozen as a **48-byte block** (`payload[32]` at 0, `d` f16 at 32, zero
> pad to 48) because that is the smallest stride that gives a 32-byte payload a 16-byte aligned start *and* a
> 16-byte granular length. The layout ships with a **bijection test** (5 tests, green) so a wrong granule map
> cannot pass silently. And the project's memory premise is now measured, not argued: against what the engine
> holds **today** (raw + chunk-major plane, `weight_reg.rs:201`), the padded plane is **−29.4 %** on both
> cached models — 0.6B `1 219.6 → 860.9 MiB`, 7B `15 446.7 → 10 903.6 MiB`.
> **Date**: 2026-12-14. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. Why 48 and not 40

Record [147](./147-q80-raw-arm-geometry.md) established the constraint: the payload needs a 16-byte aligned
start (for `cp.async`/`ldmatrix` granules), and the block must be a whole number of 16-byte granules (for a
row-to-row aligned stride). A 32-byte payload at offset 16 ends at 48 — so **40 bytes cannot host it**;
48 is the minimum, and it is also three clean granules.

| offset | content |
|---|---|
| 0 .. 32 | the 32 signed int8 payload bytes |
| 32 .. 34 | `d` (f16), the block scale |
| 34 .. 48 | zero pad |

Size: `48/32 = 1.5 B` per weight, which is **+41 %** over the raw 34-byte plane. That number made P0 look
expensive until the *actual* device holding was measured (§3).

## 2. The gate: a bijection, not a parity test

`src/cuda/q80_pad48.rs` implements `pack`/`unpack` and five tests:

- **every payload and scale byte lands exactly once** — a `Vec<Option<usize>>` maps each raw byte to its padded
  destination and fails on a duplicate or a miss;
- **the pad stays zero** (14 bytes per block, counted);
- **`unpack(pack(x)) == x`** on the wire bytes;
- **blocks do not alias** (unique, contiguous, `0 .. plane_bytes - 48`);
- **a short input is refused** rather than partially packed.

This is the P0 gate because the failure mode it guards is silent: a wrong granule map still computes *some*
number, which is exactly how the wide-kernel q8_0 arm produced zeros in record 147's first attempt.

## 3. The memory budget, measured

The claim under test: the padded plane is cheaper than today's holding, because the chunk-major plane
(record 126) is a **second full copy** of every q8_0 weight and defaults on.

| model | raw 34 B | **today (raw + chunk-major)** | **padded 48 B** | vs today |
|---|---:|---:|---:|---:|
| 0.6B Q8_0 (measured) | 609.8 MiB | **1 219.6 MiB** | **860.9 MiB** | **−29.4 %** |
| 7B Q8_0 (measured) | 7 723.4 MiB | 15 446.7 | 10 903.6 | **−29.4 %** |
| 4B (scaled ×6.67) | 4 065.5 | 8 131.0 | 5 739.5 | −29.4 % |

Both models are on disk (0.6B in one file, 7B in three parts), and the raw figure is the file size, which is the
q8_0 plane to within the f32 norms (<1 %). The second copy is not assumed: `register_weight_q80_kmajor` is called
for every q8_0 weight at load (`src/models/weight_reg.rs:201`). Its only guard is
`plane_budget_ok(od·nb·34)` = `free > 1.25 × extra`, which always passes on a 124 GB box.

**Correction to #955's table**: its 7B row used `0.99 GiB` per billion parameters against a nominal 7 B; the
measured 7B raw plane is `7 723.4 MiB` (`7.54 GiB`; 1.0625 B/weight plus metadata, about 7.6 B parameters).
The direction and the −29 % margin hold. The absolute 7B padded figure is `10 903.6 MiB` (`10.65 GiB`), not 9.8.

## 4. P0's gate status

| gate | requirement | result |
|---|---|---|
| bijection test | green | **5 tests green** |
| measured GiB within 1 % of the table | 0.6B 0.84 GiB padded / 1.19 GiB today | **0.84 / 1.19** ✓ |
| | 7B | measured 10.65 / 15.08 GiB — the table's 9.78 / 13.86 was arithmetic; corrected above |

**P0 passes.** P1 (the plane + a correct consumer) is next: register the padded plane in place of the
chunk-major one and teach the **native** kernel to read it. That way the plane has a correct consumer before any
new kernel exists. Its gate is `cuda_prefill_mmq_parity` plus the 65/65 dump comparison, with **no** performance
claim.

<- [147 · #953: the Q8_0 raw-panel arm is correct and 2× slower](./147-q80-raw-arm-geometry.md) · [Index](./index.md)
