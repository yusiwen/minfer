# 146 · #871 path C — TMA feasibility: **feasible, contained, and not worth building** (its two mechanisms are already measured)

> **Result**: TMA (`cp.async.bulk` / `cp.async.bulk.tensor`) is the only transport mechanism left that the campaign
> has not tried, and it is **technically feasible and contained** — in-kernel PTX, an arch guard, no launch
> mechanism change (unlike clusters, record 138), and the panel bases are 16-byte aligned for every real shape.
> But its two mechanisms are **already measured as irrelevant**: the L1-caching bypass (this record's experiment:
> `-Xptxas -dlcm=cg` reads **0.9995×**) and the instruction-count reduction (four interventions, all flat). Its
> third property — mbarrier-based completion — is worth what the `cp.async` overlap was worth, ≤0.4 % of the wall.
> **Recommendation: do not build it.** The only path left that can move the ratio is a panel-shaped kernel.
> **Date**: 2026-12-12. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What TMA would buy, and which parts are testable cheaply

A TMA/bulk copy moves a whole contiguous panel with **one instruction**, through the **bulk async engine**,
completing on an **mbarrier**. The kernel today uses per-element scatter, or the `cp.async` panel of records
142/143. Compared with that, TMA changes three things:

| property | testable without TMA? | result |
|---|---|---|
| **L1 caching is bypassed** | yes — `-Xptxas -dlcm=cg` makes every global load L2-only | **0.9995×** (this record) |
| **fewer copy instructions** | yes — the async panel already cut the copy count | flat (records 132/133/139/140) |
| **mbarrier completion instead of commit/wait groups** | no, but the overlap it enables is the same one | ≤0.4 % wall (records 142/143) |

## 2. The L1 experiment

Compiled the same kernel with `-Xptxas -dlcm=cg` (all global loads `.cg`, no L1 allocation) and ran the
standard 5-round two-binary A/B:

| build | `pp2048` tok/s |
|---|---:|
| baseline | **10 718.1** (10 700.1 / 10 716.6 / 10 718.1 / 10 780.8 / 10 826.9) |
| `-dlcm=cg` | 10 713.2 (10 555.2 / 10 619.2 / 10 713.2 / 10 731.3 / 10 732.2) |
| ratio | **0.9995×** |

So the 49.4 % L1TEX scoreboard stall (record 131) is **not** an L1-capacity or thrashing effect: removing L1 from
the path entirely changes nothing. Whatever produces that stall, it is not "the working set does not fit in L1".

## 3. Feasibility details (for the record, since the answer is no)

- **Alignment**: a bulk copy needs the source and destination 16-byte aligned with a size that is a multiple of
  16. Both panels qualify on real shapes: A is `2 560 B` per chunk from a base of `40 · nt · c` (81 920 for
  `nt = 2 048`), B is `2 176 B` from `34 · od · c` (34 816 / 69 632 / 104 448 for `od` 1 024 / 2 048 / 3 072).
  The parity tests' `od = 70` does not qualify, and it would need the same synchronous fallback the `cp.async`
  path already carries (record 143 found that requirement via `cudaErrorMisalignedAddress`).
- **Build**: like clusters, the bulk instructions are sm_90+ only and the build targets twelve architectures, so
  the path must sit behind `#if __CUDA_ARCH__ >= 900` with the synchronous path as the fallback. **Unlike**
  clusters, no launch mechanism change is needed, because the copy is issued in-kernel. That is why this one is
  "contained" where record 138's candidate was not.
- **New failure surface**: mbarrier initialisation and wait bugs **hang** the kernel, and a hung kernel is a
  worse failure than a slow one. `docs/GPU_SAFETY.md`'s bounded-wait rule applies to every new wait.

## 4. The ceiling, and the decision

The bound on any transport change here is the **staging share**. The async series measured that per class:
`ffn_down` −4.6 % cycles for a 70 % A share, `attn_q` −3.3 % for a 46 % B share, and the family total ≈ +0.1–0.4 %
wall. TMA moves the same bytes through a different engine, so it inherits the same bound with a higher
implementation cost and a new hang risk. **Expected ceiling ≤1 % of the wall; cost ≈2–3 days plus mbarrier
plumbing.**

**Decision: path C is not taken.** A (occupancy, exhausted at four), B (addressing, which the compiler already
CSEs per record 871's SASS comment) and C (this record) are all closed. The only remaining path is **D, a
panel-shaped kernel** in the shape of llama.cpp's `mul_mat_q` (128-row tiles read as whole blocks). That is a
project rather than a patch, and it is the one thing the evidence says can close the **4.22×** sector ratio.

<- [145 · #871: a fifth resident block is possible and loses](./145-occupancy-five-blocks.md) · [Index](./index.md)
