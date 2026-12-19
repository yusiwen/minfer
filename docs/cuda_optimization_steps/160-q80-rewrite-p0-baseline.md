# 160 · #977 P0 — the reference for the stream-K rewrite: **frozen counters**, and why cycles moved since record 156

> **Result**: the phase-0 reference for the rewrite project, captured on the default configuration (padded plane
> + panel kernel, `MINFER_MMQ_Q80_PAD48`/`Q80_PANEL` on): `pp2048` **15 723 / 15 850 / 15 880 tok/s**;
> `attn_q` **795 217 cycles, 425 984 load requests, 7 340 032 L1 sectors, 4 981 034 L2 read sectors, 93.57 % L2
> hit, 22 773 760 instructions**; `ffn_down` **1 123 202 cycles, 638 976 requests, 11 010 048 sectors,
> 7 411 845 L2, 93.76 %, 32 948 224 instructions**. The sectors reproduce record 156 **exactly** (bit-identical
> counters); cycles and instructions are 3–10 % lower because record 151's `dmin` skip landed *after* 156's
> capture.
> **Date**: 2026-12-15. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0), idle.

## 1. The frozen reference (#977 P0)

| metric (default config) | `attn_q` | `ffn_down` |
|---|---:|---:|
| `Elapsed Cycles` | **795 217** | **1 123 202** |
| SM frequency | 2.14 GHz | 2.15 GHz |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld` | **425 984** | **638 976** |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld` | **7 340 032** | **11 010 048** |
| `lts__t_sectors_op_read` | **4 981 034** | **7 411 845** |
| `lts__t_sector_hit_rate` | 93.57 % | 93.76 % |
| `smsp__inst_executed` | **22 773 760** | **32 948 224** |
| wall `pp2048` (3 runs) | 15 723 / 15 850 / 15 880 tok/s | — |

Capture: `ncu --kernel-name regex:mmq_raw_wide --launch-skip 0|6 --launch-count 1 --section SpeedOfLight
--metrics <the five columns above>`, one `pp2048` pass, under `sudo -n` (no env needed at the default
configuration).

## 2. Reproducibility check — what matches and what moved

| | record 156 | this capture | delta |
|---|---:|---:|---:|
| `attn_q` sectors | 7 340 032 | 7 340 032 | **0** |
| `ffn_down` sectors | 11 010 048 | 11 010 048 | **0** |
| `attn_q` instructions | 24 907 776 | 22 773 760 | **−8.6 %** |
| `attn_q` cycles | 823 593 | 795 217 | **−3.4 %** |
| `ffn_down` cycles | 1 179 675 | 1 123 202 | **−4.8 %** |
| `attn_q` L2 read sectors | 4 973 723 (record 159) | 4 981 034 | +0.15 % |

- **Sectors are identical** — the counter is deterministic for the same launch shape, which is what makes it the
  right anchor for P1/P2 (a change must move it, and a re-capture must reproduce it).
- **Instructions and cycles are lower than record 156** because that capture predates record
  [151](./151-q80-rescale-dmv-free.md) (the `dmin` term skip): −8.6 % instructions is that phase's own effect.
  The reference for the rewrite is therefore **this** capture, not 156's.
- L2 read sectors reproduce record 159 within 0.15 % — the near-2× gap against llama (2 459 258) is stable.

## 3. What the gates will read

- **P1** (activation format `block_q8_1`): `l1tex__t_sectors` must fall ≥ 5 % on `attn_q` (7.34 M → ≤ 6.97 M),
  wall non-regressing.
- **P2** (raw 34-byte blocks in llama's `K_vram` tiling): `lts__t_sectors_op_read` ≤ **3.2 M** for `attn_q`
  (from 4.98 M) and wall ≥ +3 % over P1.
- **P3** (stream-K + fixup): `pp2048` **≥ 18 000 tok/s**.
- Every phase: bit-identical (`cuda_prefill_mmq_parity` + the 40-token greedy check).

## 4. Baseline for reference

`pp2048` is **15 723–15 880 tok/s** across three runs — the ±0.7 % noise band the project's wall bars must clear.
The llama comparison stays record 158's: 23 295 tok/s same-session, 1.47×.

<- [159 · #973: the 1.62× explained — half the requests, 2× the L2 reads](./159-llama-memory-profile.md) · [Index](./index.md)
