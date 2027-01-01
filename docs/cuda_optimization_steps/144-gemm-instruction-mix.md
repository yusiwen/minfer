# 144 · #871 — where the Q8_0 prefill GEMM's cycles actually go: **63 % scalar FP + integer, 2.4 % mma**

> **Result**: the first instruction-*pipe* breakdown of `attn_q` (the class that owns 31 % of the family) shows
> the kernel is **not** an mma or a memory kernel: 44.3 M instructions split **FMA 32.7 %**, **ALU 30.5 %**,
> LSU 25.5 %, **tensor (mma) 2.4 %**, branches 2.4 %, address-unit 1.8 %. The occupancy limits are **registers
> 4 blocks** and **shared memory 4 blocks** (warps 6, blocks 24), so the four resident blocks are register-bound
> — and `__launch_bounds__(256, 5)` is a one-line experiment against the only lever that ever paid.
> **Date**: 2026-12-12. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. The mix (`attn_q`, one launch, `ncu --metrics smsp__inst_executed_pipe_*`)

| pipe | instructions | share of 44.30 M |
|---|---:|---:|
| **fma** (scalar FP — the int→float rescale) | **14 491 648** | **32.7 %** |
| **alu** (integer — addressing, fragment assembly) | **13 524 992** | **30.5 %** |
| lsu (loads/stores, global + shared) | 11 288 576 | 25.5 % |
| **tensor (mma)** | **1 048 576** | **2.4 %** |
| cbu (branches) | 1 064 960 | 2.4 % |
| adu (address unit) | 819 200 | 1.8 % |
| uniform | 335 872 | 0.8 % |

Per warp per k-chunk (4 096 warps × 96 chunks = 393 216 warp-chunks): **36.9 FMA + 34.4 ALU + 28.7 LSU + 2.7
tensor**. The mma is a rounding error in the instruction stream. The kernel spends *seven times* more
instructions turning int32 accumulators into floats and computing addresses than doing the multiply-accumulate
the tensor core exists for.

## 2. What that explains, retroactively

- **Records 132/133 (cut instructions, flat)** — those cuts removed *shared-memory* instructions, i.e. the LSU
  quarter. The LSU is not the dominant pipe and never was: −20 % of 25 % is −5 % of the stream.
- **Record 133 also raised the total 4.8 %** — its `int2` addressing added ALU work to a pipe that is already at
  30 %.
- **Records 139/140 (cut sectors 33 %, flat)** — the LSU consumes the sectors, so a third fewer of them is at best
  an 8 % cut of the instruction stream.
- **The loop rewrite (142/143, −4.6 % cycles on one class)** — it overlapped the LSU quarter with the mma. That is
  why it moved *some* cycles but could not move the wall.

**The kernel is a scalar-rescale-plus-addressing machine that happens to use tensor cores.** That is the honest
reading of the profile. It is a different diagnosis from the campaign's earlier "instruction stream" and
"sector" framings.

## 3. Occupancy — the lever that worked, and its actual limit

| limit | blocks per SM |
|---|---:|
| `launch__occupancy_limit_registers` (62 regs/thread) | **4** |
| `launch__occupancy_limit_shared_mem` (22 528 B) | **4** |
| `launch__occupancy_limit_warps` | 6 |
| `launch__occupancy_limit_blocks` (hardware) | 24 |

The campaign tuned to four blocks (records 129/131: `KD=8→4→2`, +11 % wall), and four blocks is
**register-bound**: 5 blocks would need ≤51 registers/thread (5 × 256 × 51 = 65 280 ≤ 65 536).
`__launch_bounds__(256, 5)` forces ptxas to try, at the risk of spills. It is a one-line experiment on the only
lever that has ever paid.

> **Erratum (2026-12-13, [#953](https://github.com/yusiwen/minfer/issues/953)):** the table below calls
> `ldmatrix` and 128-row tiles "untried". They are **not**: `mmq_raw_wide_nt_kernel` (`mmq_raw.cu`) has a
> **128 × 128** tile, `ldmatrix.sync.aligned.m8n8.x4` for both fragments, XOR-swizzled shared memory and
> `cp.async` staging — for **q4_K/q6_K**, where that structure closed the lines to **1.06–1.13× llama.cpp**.
> The q8_0 path simply never received it (`(void)type_id; // q4_K only in the first cut`). So the remaining work
> is a **port of q8_0 onto the wide raw kernel**, not a new kernel; paths C (TMA) and D in this record should be
> read with that correction.

## 4. The remaining paths, with their ceilings

| # | path | what it changes | cost | ceiling |
|---|---|---|---|---|
| **A** | `__launch_bounds__(256, 5)` (and 6) | forces ptxas to fit more blocks; occupancy 4 → 5/6 (+25/+50 % warps) | one line; risk = spills to local memory | if the 1→2→4 curve continues flattening, +1–3 % wall; a spill would *cost* |
| **B** | hoist the k-chunk-invariant addressing | the 30.5 % ALU quarter: `r0`/`r1`/`rb` are recomputed per chunk although only the buffer offset changes | ~30 lines, bit-identical | −15 % instructions; wall effect uncertain (no pipe is saturated) |
| **C** | TMA (`cp.async.bulk.tensor`) for the panel transport | the *engine*: one instruction per tile, bypasses L1 and the register file | sm_90+ guard + host-side tensor maps per weight; the same arch-list problem as clusters | the only transport change that can hit the 49 % L1TEX stall *and* the LSU quarter together |
| **D** | a panel-shaped weight kernel (llama's `mul_mat_q` structure) | 128-row tiles read as whole blocks; the 4.22× sector gap | a new kernel, weeks | the only path that closes the ratio; records 135–143 measured that no rewrite of *this* loop can |

## 5. Recommendation

Do **A first** (minutes, one line, targets the proven lever), then **B** (a day, bit-identical, removes the
largest scalar block), then decide between **C** and **D**. C is a mechanism change with bounded upside; D is the
only closing path, and it is a project.

The 2.17× `pp2048` ratio (record 871's comment, same-session pair) is not an artifact of a bad tile or a missing
counter. It is what a 2.4 %-tensor / 63 %-scalar kernel looks like next to one whose tile is built for the
transport.

<- [143 · #944: both panels async — the loop rewrite's ceiling](./143-loop-b-async-verdict.md) · [Index](./index.md)
