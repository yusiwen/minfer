# 145 · #871 — a fifth resident block is possible and **loses**: the occupancy lever is exhausted at four

> **Result**: `__launch_bounds__(256, 5)` makes ptxas fit **48 registers** (from 62) with no spill, so the
> register limit moves to five blocks — and shared memory then binds at four. Reaching five blocks needs the
> staging depth cut to 1, and **depth 1 is 1.5 % slower**: `pp2048` **10 598.5 vs 10 755.5 tok/s (0.9854×)**
> on the same binary, five alternating rounds. The occupancy curve that paid +11 % (records 129/131) is
> **flat to negative between four and five blocks**, so that lever is exhausted at four.
> What lands from this probe is a diagnostic: the init log now reports the **runtime's own occupancy answer**
> instead of a mirrored formula that had to be hand-fixed four times.
> **Date**: 2026-12-12. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. The probe

Record 144's occupancy table said both registers (62/thread) and shared memory (23 552 B) bind at four blocks.
Two coupled changes should have bought a fifth:

1. `__launch_bounds__(256, 5)` — asks ptxas for ≤51 registers. **It delivered 48**, and `ncu` confirmed
   `launch__occupancy_limit_registers` moved 4 → 5 and `launch__local_mem_total` stayed empty (no spill).
2. Depth 1 instead of 2 — halves the tile to **11 776 B**, so five blocks fit shared memory
   (5 × 11 776 = 58 880 ≤ 101 376) even though the register limit is 5.

Both worked mechanically: the init log reports `kd=1 … 5 block(s)/SM`.

## 2. And it loses

| configuration | `pp2048` tok/s (5 alternating rounds, one binary) |
|---|---:|
| depth 2, **four** blocks | **10 755.5** (10 621.7 / 10 633.6 / 10 755.5 / 10 768.3 / 10 778.9) |
| depth 1, **five** blocks | 10 598.5 (10 574.2 / 10 586.1 / 10 598.5 / 10 654.3 / 10 803.4) |
| ratio | **0.9854×** |

The cause is the same trade that produced the earlier gains, run in reverse. Halving the depth **doubles the
number of k-tiles**: the staging calls, the `__syncthreads()` pairs and the loop overhead. The extra resident
block does not pay for that. The depth curve was 8 → 4 (+8.5 %), 4 → 2 (+2.2 %), 2 → 1 (−1.5 %), so
**depth 2 is the minimum of that curve** and the five-block configuration cannot reach it.

`__launch_bounds__(256, 5)` **alone** (four blocks, 48 registers) is neutral: 10 755.5 against the same-session
master baseline of ≈10 728–10 809. The register reduction by itself therefore buys nothing either.

## 3. What lands, and why it is worth landing

The kernel and the depth stay as they are. The changes kept and reverted around them are:

- **kept**: `cuda_mmq_occupancy(kd)` — the runtime occupancy calculator, exposed to the host, now used for the
  init log line, so the reported block count is the driver's answer rather than the Rust mirror of the smem
  formula. That mirror had to be hand-corrected in records 139, 140, 142 and 143, and a stale mirror is a silent
  out-of-bounds smem bug. That happened: the `kd=2 (23552 B)` log against a kernel that needed 24 576 B in
  record 140's first build.
- **reverted**: `__launch_bounds__(256, 5)` (neutral at four blocks, and it constrains ptxas for nothing) and
  the depth-1 instantiation (1.5 % slower).

## 4. Where that leaves the lever list

| lever | status |
|---|---|
| instructions | tested, flat (132/133) |
| global-load sectors | tested, flat (139) |
| A-side smem pattern | tested, flat (139/140) |
| tile size (`BI`) | tested, −39 % (135) |
| cluster-shared B | costed out (138) |
| cross-k-tile async | tested, ≤0.4 % wall (142/143) |
| **occupancy** | **1 → 2 → 4 paid +11 %; 4 → 5 loses 1.5 % (this record) — exhausted at four** |
| TMA transport | untried (sm_90+ guard + host tensor maps) |
| panel-shaped kernel | untried (the only closing path for the 4.22× ratio) |

Record 144's other two paths remain: **TMA** (a mechanism change with bounded upside) and the **panel-shaped
kernel** (a project). Everything cheaper has now been measured.

<- [144 · #871: the prefill GEMM is 63 % scalar + 2.4 % mma](./144-gemm-instruction-mix.md) · [Index](./index.md)
