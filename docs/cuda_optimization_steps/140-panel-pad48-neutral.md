# 140 · #894 — the 48-byte-padded panel is also flat: the counter-based levers on this GEMM are exhausted

> **Result**: the padded variant of record 139's panel staging (raw 48-byte rows, i.e. conflict-free bank
> stride, still four resident blocks) is bit-exact and **still flat**: a clean 5-round A/B on two binaries
> reads **10 770.3 (baseline) vs 10 730.0 (padded) = 0.9963×**. With record 139's 40-byte version at
> **0.9982×** despite a **33 % sector cut**, the bank-conflict hypothesis is **not supported** and, more
> importantly, **no lever we can count has moved this kernel**: instructions (records 132/133), sector count
> (139) and the A-side shared-memory pattern (this) all leave the wall where it is.
> **Date**: 2026-12-09. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. What this added over record 139

Record 139's raw 40-byte rows put the fragment reads on a 10-word bank stride (`bank = 10·row + 1 + q`),
and the old `MMQ_WS = 9` layout was chosen to avoid exactly that. This variant pads each staged row to
**48 bytes** — a 12-word stride, distinct across the eight rows a warp touches, i.e. conflict-free — at
12 288 B instead of 10 240 B. The total is 24 576 B, so four blocks still fit (98 304 ≤ 101 376). Everything
else is record 139's implementation: 8-byte panel loads, raw blocks in shared memory, scale and sum read
from offsets 0 and 36.

## 2. Measurement (two binaries, 5 alternating rounds, medians)

| build | `pp2048` tok/s |
|---|---:|
| baseline (scatter staging, `WS = 9`) | **10 770.3** (10 554.9 / 10 650.4 / 10 770.3 / 10 812.7 / 10 817.8) |
| padded panel (48-byte rows) | 10 730.0 (10 489.9 / 10 578.5 / 10 730.0 / 10 760.1 / 10 789.5) |
| ratio | **0.9963×** |

Bit-exact (`cuda_prefill_mmq_parity`), and the init log confirms the new budget
(`kd=2 (24576 B of 101376 B, 4 block(s)/SM)`).

## 3. What is now excluded, by intervention rather than by argument

| lever | intervention | wall |
|---|---|---|
| instruction count | shared-memory instructions **−20 %** (record 133); 4-byte `cp.async` (132) | flat |
| global-load sectors | **−33 % on every class** (record 139) | flat |
| A-side shared-memory pattern | raw 40-B rows (139) → conflict-free 48-B rows (this) | flat |
| tile geometry | `BI=128` (135): −39 %; `BJ` candidate unverified | worse |
| occupancy | `KD` 8 → 4 → 2 (records 129/131) | **+11 %** — the only thing that moved it |

So the one intervention that paid is **more resident blocks**, and it is already at its ceiling (four
blocks, register-limited at 62 regs/thread). The kernel's profile (record 131) puts it at **27.5 % SM
throughput** with **76.9 % memory throughput**, and yet removing a third of the memory *requests* and a
fifth of the *instructions* changes nothing. The limiting resource is therefore **latency that these
removals do not reduce**: the dependency chain from load to shared memory (smem) to mma, not the work in it.

**That is a different class of fix**: a software pipeline with real double-buffering (the current staging
is issued and immediately waited on inside the same k-tile; `cp.async` alone did not change that because the
wait was still in the loop), or a warp-specialised producer/consumer split. Both are rewrites of the loop
structure, not of a layout, a count, or a tile size.

## 4. Verdict for #894

The ticket's two candidates are now both answered: **cluster** was costed out (record 138, build-level), and
**panel staging** was implemented twice and is neutral (139, this). The remaining gap is **4.22× in sectors
and 3.4–4× in time** (record 137). The only untried mechanism is the **loop structure** (pipelining / warp
specialisation), which this ticket's acceptance already says belongs in a new ticket rather than staying
open as a wish.

<- [139 · #894 candidate 2: A-side panel staging — sectors −33 %, wall flat](./139-panel-a-staging-neutral.md) · [Index](./index.md)
