# 121 · #865: the tile-shape study — occupancy is reachable and still loses (CLOSED, no change)

> **Result**: with counters working (record 120) the last open question was whether the FA prefill
> should trade pipeline depth for occupancy. It was measured on five shapes at hd 128, `pp2048`:
> **the shipped shape wins** (128 query rows, three tile buffers, stride `hd + 8`: **372.6 µs** per
> launch), and the best 2-resident-block shape (112 rows, single buffer, **13.1 warps/SM** against the
> shipped 8) is **429.0 µs — 15% slower**. Unpadded stride (128 halves) reaches 8.1 warps with
> **1 077.9 µs** because 87% of its shared-load wavefronts are bank-conflict replays. **No code change
> is proposed**; this record is the evidence behind keeping the current shape, and it corrects the
> occupancy threshold record 120 stated.
> **Bar**: #865's acceptance (per-launch `nsys` median on the f16 arm, both head dims, bit identity) —
> here used as the *decision* rule: a shape change must beat 372.6 µs by more than run-to-run spread.
> **Date**: 2026-11-29. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0,
> ncu 2025.3.1, counters via root + the system-loader launch).

## 1. What was measured

All cells: `fa_prefill_kv<1,0,1,128>` (causal, f16, hd 128), f16 cache, `bench -p 2048 -r 1`, nsys
per-launch medians; ncu for the occupancy/conflict/stall columns (one launch, locked clocks, so the
ncu duration column is not comparable to the nsys one). `NBUF` is the number of K/V tile buffers;
`stride` is the shared-memory row stride in halves.

| shape | rows | NBUF | stride | smem/block | blocks/SM | warps/SM | nsys median | ncu duration |
|---|---|---|---|---|---|---|---|---|
| **shipped (A)** | 128 | **3** | **136** | 69,632 B | 1 | 8.0 | **372.6 µs** | 491.1 µs |
| record 119 shape | 128 | 2 | 136 | 52,224 B | 1 | 8.0 | 382.9 µs | 539.2 µs |
| prefetch off (B0) | 128 | 1 | 136 | 52,224 B | 1 | 8.0 | 444.5 µs | — |
| unpadded stride (Cp) | 128 | 1 | **128** | 49,152 B | 1 | 8.1 | 1 077.9 µs | 1 390 µs |
| **2 blocks (Dp)** | 112 | 1 | 136 | 47,872 B | **2** | **13.1** | 429.0 µs | 545.0 µs |
| 2 blocks, 96 rows (Ep) | 96 | 1 | 136 | 43,520 B | **2** | 11.3 | 499.7 µs | 612.8 µs |

## 2. What it says

1. **Pipeline depth is the lever, and it is monotone.** With the same tile and stride: 1 buffer 444.5,
   2 buffers 382.9, 3 buffers 372.6 µs. The first added tile of prefetch buys ~13.9% of the launch
   (444.5 → 382.9), the second only ~2.7% (382.9 → 372.6), and 3 is the ceiling — a fourth buffer is
   104,448 B, over the 102,400 B per-SM budget.
2. **Occupancy is reachable and does not pay.** A 112-row shape fits two blocks (47,872 B; 13.12
   achieved warps/SM, 27.3% occupancy) and still loses by 15%. The stall arithmetic says why: with one
   buffer the barrier stall rises **0.64 → 1.95** and the L1TEX scoreboard **1.66 → 4.13** per issued
   instruction — the extra warps cover only part of a pipeline that now stalls for its copy every tile.
3. **The padding is not optional.** Unpadded rows (`stride = hd`) put every `ldmatrix` row on the same
   bank group: **77.99 M of 89.13 M** shared-load wavefronts are conflict replays (87%), and the launch
   is 2.9× slower even though it is the *cheapest* shape in shared memory.
4. **Smaller tiles are strictly worse at fixed pipeline depth** (96 rows 499.7 vs 112 rows 429.0):
   fixed per-block costs (barrier, q-tile load, tail store, block scheduling) grow per query row.

## 3. Correction to record 120

Record 120 originally said two resident blocks would need "≤ 51.2 KB shared memory and ≤ 128
registers, and this tile's minimum is 52,224 B — 1,024 B over"; record 120 now carries this
correction in place, so the quoted wording is its pre-correction text. The registers half was right.
The shared-memory threshold was not: **47,872 B does give two blocks** (Dp) while **52,224 B gives
one**, so the 2-block limit lies in that interval, not at 51.2 KB. The conclusion still holds (the
shipped shape's smem cannot get 2 blocks at 128 rows), but with less headroom than stated. The
corrected sentence: *at 128 query rows the smallest block is 52,224 B, which is one block; the
boundary is between 47,872 and 52,224 B.*

## 4. Why nothing is proposed

Every alternative measured here is worse than the shipped shape, and the two that are *shapes* rather
than defects (Dp, Ep) lose on the stall mix the counters name. The only remaining direction the
counters support is the one the record-120 profile already flagged and this study bounds: the kernel
runs at 8 warps/SM, and the pipeline is at its shared-memory ceiling. A shape that wants both more
warps and more prefetch needs a *smaller Q tile in shared memory* (keep Q in registers, or use a
lower row count with an extra buffer). The arithmetic for those is in §1-§2; the candidates are cheap
to falsify with this harness.

## 5. Reproducing

- The variant harness: set `FA_TQ`, `FA_NBUF_F16_HD128` and `FA_SSTR(HD)` in
  `src/cuda/kernels/attention_prefill.cu`, rebuild, run the two parity gates, then `nsys` on
  `bench -p 2048 -r 1` and `ncu` on the same for the occupancy/conflict columns. The stride argument
  is the **total** stride in halves (128 + 8), not the delta — the first pass of this study got that
  wrong and produced six meaningless cells; the table above is the corrected run.
- Counters: as root, launched through the system loader (record 120 §1). `sudo ncu` leaves a
  root-owned `/tmp/nvidia` that breaks the next `nsys`; remove it.

<- [120 · #865: the FA launch under counters](./120-c4-fa-profile-counters.md) · [Index](./index.md)
