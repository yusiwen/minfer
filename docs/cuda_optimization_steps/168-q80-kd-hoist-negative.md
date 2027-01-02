# 168 · #977 — hoisting the chunk-loop bound check: **ptxas codegen regresses (+4.6 % instructions)** — reverted

> **Result**: the second reduction target of record [166](./166-q80-instruction-attribution.md) — the per-chunk
> loop bookkeeping — was attacked two ways and **both regressed**: guarding the chunk bound check with
> `if constexpr (Q80)` (dead by the launch invariant `(id/32) % 8 == 0`) took instructions **23 808 000 →
> 24 905 728 (+4.6 %)** and cycles **700 034 → 713 247**; walking the A-fragment base pointer per chunk was worse
> still (25 139 200 instructions, 719 319 cycles). **Reverted.** The "obvious" dead check is not free to remove:
> `ptxas` re-scheduled the whole loop body differently.
> **Date**: 2026-12-16. **Box**: `dgxspark`, default configuration, idle.

## 1. What was tried

1. `if constexpr (!Q80) { if (c >= nchunk) break; }` — the panel arm only launches when `(id/32) % 8 == 0`
   and `KDR` divides 8, so the bound check never triggers; removing it should drop the `ISETP.GE` + branch per
   chunk. The Result prints the guard as `if constexpr (Q80)`, its inverse: `!Q80` keeps the check for the
   non-Q80 arms and removes it only for `Q80`, where the launch invariant makes it dead.
2. additionally use `const uint8_t* qat = qa8;` with `qat += MMQ_WBI*32` per iteration (a pointer walk instead
   of `qa8 + kd*4096`).

## 2. Measurements (`attn_q`, same binary shape)

| variant | instructions | cycles |
|---|---:|---:|
| **master (record 167)** | **23 808 000** | **700 034** |
| bound-check guard only | 24 905 728 | 713 247 |
| guard + pointer walk | 25 139 200 | 719 319 |

The master row is this record's capture of the record-167 build: the instructions match record 167 exactly
(23 808 000), while the cycles read 700 034 here against 706 287 in record 167.

Both variants are bit-identical (parity green) — the regression is pure codegen.

## 3. Why it regresses

The bound check is dead at runtime, but the compiler used its **control-flow structure**
(`for kd … { if (c >= nchunk) break; … }`) to treat the body as a reconverging loop with a predictable trip count.
Replacing it with `if constexpr` turns the loop into a plain counted loop whose body ptxas schedules differently:
the instruction count rose 4.6 % and the cycle count 1.9 % — more than the 2 instructions per chunk the check
itself cost.

## 4. Verdict

**Reverted both.** The record-166 bookkeeping gap (IMAD +1.39 M, LOP3 +1.22 M, IADD3 +0.86 M, ISETP +0.80 M) is
real but **not** reachable by deleting the check or by a pointer walk. Any further attempt must be judged on the
`smsp__inst_executed.sum` counter, not on the source-level instruction count — this experiment proves the two can
move in opposite directions.

<- [167 · #977: pre-converting the A scale to f32](./167-q80-a-scale-f32.md) · [Index](./index.md)
