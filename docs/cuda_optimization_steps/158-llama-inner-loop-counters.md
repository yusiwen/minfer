# 158 · #973 — llama.cpp's q8_0 MMQ inner loop: **stream-K, 48 blocks, and 34-byte blocks at 4.25 instr/sector**

> **Result**: llama.cpp's q8_0 MMQ on this GPU is `mul_mat_q<8, 128, 0>` with a **48-block grid (one block per
> SM — stream-K)** plus a `mul_mat_q_stream_k_fixup<8, 128, 0>` kernel after every matmul. Per-class counters at
> our cell: `attn_q` **552 276 cycles / 20.6 M instructions / 4 849 664 sectors** against our panel kernel's
> **823 593 / 24.9 M / 7 340 032** (1.49× / 1.21× / 1.51×); `ffn_down` **7 274 496 sectors / 28.9 M
> instructions** against ours **11 010 048 / 36.8 M** (1.51× / 1.27×). The sector ratio matches the block-size
> ratio: 48/34 = 1.41× on the weight side and 40/36 = 1.11× on the activation side. **stream-K is what llama
> chose here** — record 156's "not indicated" was a conclusion about *our* grid, not about the schedule.
> **Date**: 2026-12-15. **Box**: `dgxspark` (aarch64, GB10 sm_121), llama.cpp build `ca3d5a3e1`, idle.

## 1. How llama launches this (the structural finding)

```
mul_mat_q<8, 128, 0>                grid (48, 1, 1)  block (32, 8, 1)   ← one block per SM: 48 SMs
mul_mat_q_stream_k_fixup<8, 128, 0>  grid (48, 4, 1)  block (32, 4, 1)   ← after every matmul
```

- **stream-K**: a persistent 48-block kernel with a fixup kernel per launch (`mmq.cuh:1430/1461/1473`:
  `block_nums_stream_k`, `block_nums_fixup`). Our panel kernel launches
  `(nt/128) × (od/128)` blocks instead.
- 256 threads (8 warps) per block. The `fixup` runs 128 threads and costs ≈344 K instructions / 131 K sectors per
  matmul — small against the main kernel.
- **No `cp.async`** in `mmq*` (confirmed: `grep cp.async` empty). Staging is synchronous `LDG → STS` with
  `get_int_b2` (two `u16` loads per 32-bit word) into a shared-memory tile with `sram_stride % 8 == 4` padding.
- `ldmatrix` **is** used (`mma.cuh:809`, `mmq-vec-dot.cuh`); the "no ldmatrix" hypothesis was wrong.

## 2. Per-class counters (Qwen3-0.6B Q8_0, pp2048, same session)

llama (`mul_mat_q<8,128,0>`, main kernel only; `ncu --kernel-name regex:mul_mat_q`):

| launch (layer 0 order) | instructions | sectors | instr/sector | duration (µs) |
|---|---:|---:|---:|---:|
| `attn_q` (od 2 048, K 1 024) | 20 615 168 | 4 849 664 | 4.25 | 249.5 |
| `attn_k` (1 024 × 1 024) | 10 395 648 | 2 424 832 | 4.29 | — |
| `attn_v` (1 024 × 1 024) | 10 395 648 | 2 424 832 | 4.29 | — |
| `attn_output` (1 024 × 2 048) | 19 652 096 | 4 849 664 | 4.05 | — |
| `ffn_gate` (3 072 × 1 024) | 31 183 872 | 7 274 496 | 4.29 | 334.0 |
| `ffn_up` (3 072 × 1 024) | 31 183 872 | 7 274 496 | 4.29 | 331.8 |
| `ffn_down` (1 024 × 3 072) | 28 912 512 | 7 274 496 | **3.97** | 286.4 |

Ours (panel kernel, record 156): `attn_q` 24 907 776 instructions / **7 340 032 sectors** (instr/sector 3.39) at
823 593 cycles; `ffn_down` 36 816 896 / **11 010 048** (3.34) at 1 179 675 cycles.

| | llama | ours | ratio |
|---|---:|---:|---:|
| `attn_q` cycles | 552 276 | 823 593 | **1.49×** |
| `attn_q` sectors | 4 849 664 | 7 340 032 | **1.51×** |
| `attn_q` instructions | 20 615 168 | 24 907 776 | 1.21× |
| `ffn_down` sectors | 7 274 496 | 11 010 048 | **1.51×** |
| `ffn_down` instructions | 28 912 512 | 36 816 896 | 1.27× |

## 3. Where the sector ratio comes from

- **weight block**: 48 B (our padded plane) against 34 B (llama's raw GGUF) = **1.41×**;
- **activation block**: 40 B (pad40) against 36 B (`block_q8_1`) = **1.11×**;
- 1.41 × 1.11 ≈ 1.56 — the measured 1.51×. **The sector gap is the block sizes.**
- llama pays for its smaller blocks with a **higher instr/sector** (3.97–4.29 against our 3.34–3.39, from the `u16`
  pairs) and still ends with **fewer total instructions** (20.6 M vs 24.9 M), because it reads 1.51× fewer
  sectors.

This also explains why our raw-read attempt (record [157](./157-q80-raw-arm-read.md)) did not win. It removed
the 48-byte padding but kept everything else, and its `u16` reads landed at **7.86 M sectors** for `attn_q` —
**1.62× above llama's 4.85 M from the same 34-byte blocks**. So a second factor, not the block size, sits in the
read pattern or the loop.

## 4. What this changes (and what is still open)

**Corrects record 156**: llama uses **stream-K** for q8_0 on this GPU (`48` blocks = one per SM + a fixup
kernel), so "stream-K is not indicated" was wrong as a statement about the *engine*. It was true only about the
grid-shape argument we made. A persistent schedule is part of what llama does.

**Still unexplained**: our 34-byte read at 7.86 M sectors against llama's 4.85 M on the identical block layout
(1.62×). That is the next measurement: SASS/PC-level counters of llama's staging against ours for the same class —
which of `get_int_b2`'s two loads touches which sector, and how the `sram_stride` layout and the stream-K
k-loop change the per-block traffic.

**Decision this record supports**: matching llama needs *both* the smaller blocks **and** its schedule, which
means a kernel rewrite (stream-K + 34-byte blocks + `block_q8_1` activations), not a layout swap. The pieces
listed here now bound the size of that project.

<- [157 · reading the raw 34-byte blocks in the panel arm — 0.933×, reverted](./157-q80-raw-arm-read.md) · [Index](./index.md)
