# 147 · #953 — the Q8_0 raw-panel arm: **correct and 2× slower**, because a 34-byte block cannot use aligned transport

> **Result**: the q8_0 weight arm was implemented on the **narrow raw kernel** — the default raw path, and the
> one that carried q4_K/q6_K to 1.06–1.13× — and it passes `cuda_prefill_mmq_parity`. It is also **2× slower**:
> `pp2048` **10 626 → 5 242 tok/s = 0.4933×**, unchanged when the staging depth drops to `KDR=2`, so the deficit
> is the arm's transport, not its occupancy. The reason is structural: q8_0's block is **34 B with the payload
> at offset 2**, so the 16-byte `cp.async` / `ldmatrix` route the q4_K arm depends on is unavailable without a
> new padded weight plane, which the campaign has already rejected on byte cost.
> **Date**: 2026-12-13. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What was built (and what it proves)

`mmq_raw_nt_kernel` gained `template <int KDR, bool Q80>`:

- the B staging copies each **34-byte block** per (kd, row) into `[2][KDR][BI][34]`, inside the q4_K arm's
  18 432 B B-area, using **u16 pairs** (offset 2 is where the payload starts);
- the mma reads that payload as **two u16 halves** per word, the same value the native kernel's two 16-bit
  loads assemble;
- the scale pair is `(d, 0)`, so the `dmv` correction vanishes without touching the rescale;
- the launcher picks the Q80 instantiation from `type_id == 0` for `KDR` 2 and 4. The smem formula is
  unchanged, and the native kernel stays the default and the fallback.

`cuda_prefill_mmq_parity` is **green with the arm enabled** — the first correct q8_0 raw arm, and the first
evidence that the raw path's numerics fit q8_0 at all.

## 2. And it is twice as slow

```
base (native kernel)   10 626 tok/s   (10 846 / 10 626 / 10 605)
q8_0 raw arm            5 242 tok/s   (5 295 / 5 220 / 5 242)
ratio                   0.4933×
```

`KDR=2` — which gives the arm more resident blocks — reads **0.4933×** against `KDR=4`'s 0.4958×, so the
deficit is not occupancy. It is the transport:

| | q4_K arm (wins) | q8_0 arm (loses) |
|---|---|---|
| B unit | 144-byte super-block | 34-byte block |
| staging per row | **9 × 16-B `cp.async`** per super-block | **17 × u16 copies** per (row, chunk) |
| fragment read | `uint32` | **two `u16` + shift** per word |

## 3. Why no amount of tuning fixes it

The q4_K arm's advantage is a property of its block: **144 B = 16-byte aligned and 16-byte granular**. A
super-block therefore moves wholesale through `cp.async` and a fragment reads as a `uint32`. q8_0's block is
**34 B with the payload at offset 2**:

- every `cp.async` size (4/8/16 B) needs an alignment the payload does not have. `34·j` is 2-mod-4 for odd
  `j`, so even a 4-byte copy would be illegal half the time;
- a 32-bit shared-memory read at `2 + 4w` is illegal, which forces two 16-bit loads and a shift in the hot loop;
- the only aligned transport is the **whole chunk-major panel** (64 blocks = 2 176 B, aligned when
  `od·34 % 16 == 0`), which record [143](./143-loop-b-async-verdict.md) measured as **neutral** on the
  native kernel: −33 % sectors, no wall change.

The alternative is a **new padded weight plane** (40-byte blocks, payload at a 16-byte offset), costing **+20 %**
weight bytes over the 40-byte activation plane and **+41 %** over the raw 34-byte layout. Record
[144](./144-gemm-instruction-mix.md)'s path list already rejected that trade. This measurement is the first
direct evidence for the rejection: the arm that would consume such a plane is exactly this one, and its deficit
lies entirely in the transport the padded plane would fix.

## 4. Verdict

**The q8_0 weight GEMM cannot be moved onto the raw-panel kernel at its own block geometry.** The arm lives on
`feat/q80-raw-wide` as an opt-in (`MINFER_MMQ_Q80_RAW=1`), parity-green and documented as slower, so that a
future padded-plane experiment has a working consumer to start from; the default path is untouched.

This closes the last cheap idea in the campaign line. The remaining **2.17×** needs a kernel designed around a
128-row panel layout (llama.cpp's `mul_mat_q`). That is the "panel-wide data-flow rewrite" the campaign page
already named: a rewrite, not an adaptation.

<- [146 · #871 path C: TMA is feasible, contained, and not worth building](./146-tma-feasibility.md) · [Index](./index.md)
