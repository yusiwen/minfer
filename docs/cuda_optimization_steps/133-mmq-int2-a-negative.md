# 133 · #882 phase 2b — an 8-byte A-fragment read (`int2` pairs): correct, no gain (REVERTED)

> **Result**: the A plane's shared-memory layout was interleaved so each thread's two payload words
> become an adjacent pair and come back in one 8-byte `LDS.64` instead of two `LDS.32`. Correct
> (bit-exact against the CPU reference) and **flat**: a clean 5-round A/B on two binaries reads **10 677.7
> (baseline) vs 10 655.5 (int2) = 0.9979×**. The shared-load instruction count *did* drop 20%
> (7 864 320 → 6 291 456 per `ffn_down` launch) — and the wall did not move, which is the finding: the MIO
> stall is **bandwidth**, not instruction issue. Reverted and recorded.
> **Date**: 2026-12-03. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. Why this was the next thing to try

PC sampling of `ffn_down` at depth 2 put **31.6%** of issue cycles on `mio_throttle` (the shared
memory/SFU instruction queue), beside 32.2% on `long_scoreboard`. Record 132 does not report these
figures; they are recorded here. The instruction census agreed: per launch, **10.6 M shared-memory
instructions against 3.5 M global loads**. The obvious reading was that the mma loop's
one-word-at-a-time shared reads are the MIO pressure, so widen them.

## 2. What was implemented

- `MMQ_WSA = 10` (A rows become 8 payload words + 2 pad words, 40 B, so every pair is 8-byte aligned; the
  B plane keeps `MMQ_WS = 9`), plus a static assert on the evenness.
- The staging writes `(w0, w1)` as `qa[r*MMQ_WSA + 2q]`, `+1`; the mma reads one `int2` per row group:
  `a[h][0] = p0.x; a[h][2] = p0.y; a[h][1] = p1.x; a[h][3] = p1.y`.
- Shared-memory bytes: 23 552 → 24 576 at depth 2, so **four resident blocks still fit** (98 304 ≤ 101 376).
  The occupancy win of record 131 is preserved, which is why this probe was worth running.

## 3. Measurement (two binaries, 5 alternating rounds, medians)

| build | `pp2048` tok/s (5 rounds) |
|---|---:|
| baseline (`WS=9`, two `LDS.32`) | **10 677.7** (10 620.9 / 10 639.6 / 10 677.7 / 10 708.9 / 10 811.0) |
| `int2` pairs (`WSA=10`, one `LDS.64`) | 10 655.5 (10 319.1 / 10 634.5 / 10 655.5 / 10 692.6 / 10 816.8) |
| ratio | **0.9979×** |

Counters on the same launch (`ffn_down`, depth 2):

| metric | before | after | |
|---|---:|---:|---|
| `smsp__inst_executed_op_shared_ld` | 7 864 320 | **6 291 456** | −20% |
| `smsp__inst_executed_op_shared_st` | 2 752 512 | 2 359 296 | −14% |
| `smsp__inst_executed` (total) | 65 667 072 | 68 841 472 | +4.8% (address math) |
| `pcsamp … mio_throttle` samples | 36 847 | 33 771 | −8%, with the sample count differing |

## 4. What this establishes

Cutting shared-memory *instructions* by 20% did not move the wall. The 31.6% MIO stall is therefore
**bandwidth** (64 words per warp access, whatever the instruction width), not issue pressure. Two
consequences follow:

- Widening smem accesses is not a lever; only *moving fewer bytes* through shared memory, or using the
  hardware's native matrix-load path, can be.
- The one remaining smem-side mechanism is **`ldmatrix`** (one instruction per 8×8 tile of 16-bit
  elements), which does not fit int8 fragments directly: it needs a b16 repack or a different fragment
  source (registers from global, that is, dropping the smem staging for A entirely). That is a data-flow
  change, not a tuning change, and it has to be scoped and measured as such.

## 5. Where the campaign stands

Two transport attempts in a row are neutral (records 132, 133), while the structural steps paid (records
129–131: `pp2048` 8 448.8 → 10 677.7, **+26.4%** on the 0.6B Q8_0). The remaining levers on this GEMM are
data-flow changes (`ldmatrix`/no-smem staging for A) or a tile redesign with an uncertain payoff. Both are
bigger than anything measured so far, and both are worth scoping before spending on them.

<- [132 · #882 phase 2a: 4-byte `cp.async` — correct, no gain](./132-mmq-async-a-negative.md) · [Index](./index.md)
