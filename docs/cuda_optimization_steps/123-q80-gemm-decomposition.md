# 123 · #871 step 1 — the Q8_0 prefill GEMM decomposed per shape: a uniform ~4.7×, worst on `ffn_down` (MEAS-ONLY)

> **Result**: the 193-launch GEMM family was split by shape (one layer's seven GEMMs, same order on both
> engines, `ncu` locked clocks) and compared per GMAC against llama.cpp's `mul_mat_q` at the same shapes.
> The deficit is **uniform, not shape-specific**: our 240.6-271.9 µs/GMAC against llama's 45.6-65.0 on
> every class, **4.07×-5.44×**. The worst *ratio* is **`ffn_down` (5.44×)** — the `(od 1024, K 3072)`
> shape; the largest *absolute* loss is the FFN trio (`gate` + `up` + `down` = **4.70 ms of our 8.00 ms
> per layer, 59%**). The mechanism is in the SOL split: ours runs **memory-side 64-73% / compute 18-21%**
> (the shared-memory staging path is saturated and the tensor pipe idles), while llama runs 25/25 — i.e.
> the per-MAC staging instruction stream, exactly the r13 diagnosis, not DRAM and not the tile count.
> **Bar for the follow-up**: `ffn_down`'s 1 600 µs → ≤ 730 µs (2.2×, i.e. 1.5× llama) with the wall
> moving by the slice.
> **Date**: 2026-11-30. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0, ncu
> 2025.3.1, counters as root + the system-loader launch per record 120).

## 1. Protocol

- `ncu --section LaunchStats --section SpeedOfLight --kernel-name regex:mmq_nt_kernel / mul_mat_q`,
  first launches of the prefill, `bench -p 2048 -r 1` (minfer) and `llama-bench -p 2048 -n 0 -r 1 -ub
  2048 -fa on -ctk f16 -ctv f16` (llama, `ca3d5a3e1`).
- Shape order is the graph order on both sides and was **confirmed by our kernel's grid**: `gridDim =
  (nt/64, od/64)` reads `od` straight off the launch — `(32,32)`, `(32,16)`, `(32,16)`, `(32,16)`,
  `(32,48)`, `(32,48)`, `(32,16)` for q, k, v, o, gate, up, down.
- llama's launches carry the same order and its `stream-K` split shows as `gridDim.x` 48 (narrow
  shapes) or 384 (`gate`/`up`); the stream-K fixup launches between them are counted separately below.
- GMAC = `nt × od × K / 1e9` with `nt = 2048`; K from the GGUF (`attn_q` 1024, `attn_k` 1024,
  `attn_v` 1024, `attn_output` 2048, `ffn_gate` 1024, `ffn_up` 1024, `ffn_down` 3072).

## 2. The table (layer 0, `ncu` locked clocks)

| class | od | K | GMAC | minfer µs | µs/GMAC | llama µs | µs/GMAC | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| attn_q | 2048 | 1024 | 4.29 | 1 060.0 | 246.8 | 260.7 | 60.7 | **4.07×** |
| attn_k | 1024 | 1024 | 2.15 | 583.8 | 271.9 | 129.5 | 60.3 | 4.51× |
| attn_v | 1024 | 1024 | 2.15 | 583.9 | 271.9 | 139.7 | 65.0 | 4.18× |
| attn_o | 1024 | 2048 | 4.29 | 1 070.0 | 249.1 | 224.0 | 52.2 | 4.78× |
| ffn_gate | 3072 | 1024 | 6.44 | 1 550.0 | 240.6 | 329.5 | 51.2 | 4.70× |
| ffn_up | 3072 | 1024 | 6.44 | 1 550.0 | 240.6 | 332.1 | 51.6 | 4.67× |
| **ffn_down** | 1024 | 3072 | 6.44 | **1 600.0** | 248.4 | 293.9 | **45.6** | **5.44×** |
| **per layer** | | | **32.2** | **7 997.7** | 248.3 | 1 709.4 (+208.7 fixup) | 53.1 | **4.68×** |

llama pays **208.7 µs per layer** (11% of its GEMM family time) in `mul_mat_q_stream_k_fixup` and still
wins by 4.2× per layer. Ours has no fixup because it does not split K.

## 3. What the SOL split says

| | memory throughput | compute (SM) throughput |
|---|---:|---:|
| minfer (7 launches) | 63.9-73.2% | 18.5-20.9% |
| llama (same shapes) | ~25% | ~25% |

Our kernel saturates the **L1TEX/shared-memory** path while the tensor pipe (int8 `mma.m16n8k32`) idles
at a fifth; llama's is balanced at 25/25. That is the same diagnosis r13 recorded for the q6_K line
("the 3× gap is the per-MAC warp-instruction stream, not bytes"), and it predicts where the lever is
*not*: not DRAM (a 0.6 GB model at 2 048 tokens is weight-light per launch), not the grid (we launch
1 536 blocks for `gate` against llama's 384), and not occupancy alone (both use a 256-thread block
with 2 resident blocks).

## 4. Which kernel to change, and the bar

- **Same kernel, whole family**: the deficit is uniform, so the change is `mmq_nt_kernel<0,1,false>`'s
  staging/instruction stream (the `MMQ_STAGE_TILE` structure: two buffers × `MMQ_KD = 8` chunks of
  32-k), not a per-shape special case.
- **Gate on `ffn_down`**: it is the worst ratio (5.44×) *and* a large slice (1.6 ms of 8.0 ms), so a
  change that moves `ffn_down` moves the family. Bar: **≤ 730 µs (2.2×)**, i.e. ~2.5× llama's
  293.9 (730 / 293.9 = 2.48; the Result line's "1.5× llama" does not follow from these numbers).
- **Wall arithmetic for context**: 8.00 ms/layer × 28 = 224 ms of our 252 ms prefill. Closing the
  family to llama's 1.71 ms/layer (47.9 ms) would take the prefill to roughly **25 000 tok/s** from
  8 123 — the largest single lever left on this model (the attention slice is already at parity, record
  122).
- **First experiment** (cheapest, no numerics): deepen the staging (`MMQ_KD` 8 → 16, or double-buffer
  two 8-chunk groups), measured on `ffn_down` first. K = 3 072 gives 96 chunks = 12 tiles at
  `MMQ_KD = 8`, and the K-side latency is what the L1TEX saturation points at.

## 5. Caveats

> **Errata (2026-12-02, [#882](https://github.com/yusiwen/minfer/issues/882)):** the absolute µs in §2
> are **not reproducible** on this box. Re-taking the same four classes with the same command shape gives
> **1.6×–3.3× larger** numbers (`attn_q` 246.8 → 848.6 µs, `attn_k` 271.9 → 486.2), and the factor is
> **shape-dependent**, so it is not a single global lock. Ruled out by runs, not by reasoning: the warmup
> pass (`--launch-skip 193` reproduces the numbers), clock control (`--clock-control none` reproduces
> them), and device throttling (the SM clock reaches 2 509 MHz under load against a 3 003 MHz maximum).
> The traffic and instruction counts *do* reproduce (`attn_q`: 20.4 M sectors / 43.3 M instructions
> against record 127's 21.5 M / 42.7 M at the same shape), and the wall improved in the same period.
>
> Consequence: **per-class absolute µs are within-record comparisons only.** The campaign's measurable
> bar is **global-load sectors per launch + `smsp__inst_executed` per launch + the `pp2048` wall**; a
> per-class take must record its exact `ncu` command line and the observed SM clock beside the numbers.
> `ffn_down`'s bar as written in §"Bar for the follow-up" (1 600 → ≤ 730 normalized, i.e. 248.4 → ≤ 113.4
> µs per launch) therefore **cannot be judged**; the data-driven targets are the counts plus the wall.

- `ncu` locks clocks, so absolute µs here are not the runtime numbers (nsys per pass: ours 177.8 ms of
  GEMM against llama's 31.3 ms = 5.7×; the ratio differs from the table's 4.68× because the medians
  weight the seven shapes differently). The per-class *ratios* are the comparable quantity, measured
  under the same lock — **with the errata above: the lock does not reproduce on this box.**
- One layer (layer 0) on our side, assumed representative of all 28 (the graph is uniform; record 122
  showed 193 launches/pass on both engines).
- llama's `ffn_down` (45.6 µs/GMAC) is its best class — its stream-K split pays off most on the long-K
  shape, which is exactly where ours is worst. That asymmetry is the lead worth following.

<- [122 · the same cell against llama.cpp](./122-c4-vs-llama-same-cell.md) · [Index](./index.md)
